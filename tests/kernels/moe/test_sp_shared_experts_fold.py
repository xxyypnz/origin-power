# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""TP-sharded shared experts under sequence parallel
(VLLM_SP_SHARD_SHARED_EXPERTS): the all-gather MoE dispatch feeds them every
token and the reduce-scatter combine sums their partial outputs."""

from types import SimpleNamespace

import pytest
import torch

from vllm.model_executor.layers.fused_moe.prepare_finalize import naive_dp_ep
from vllm.model_executor.layers.fused_moe.topk_weight_and_reduce import (
    TopKWeightAndReduceNoOP,
)

WORLD, SHARD, HIDDEN, TOPK = 4, 3, 6, 2


class _FakeEPGroup:
    """Every rank contributes the same shard, so a gather is a repeat."""

    def __init__(self):
        self.dispatched: torch.Tensor | None = None
        self.combined: torch.Tensor | None = None

    def dispatch(
        self,
        hidden_states,
        topk_weights,
        topk_ids,
        is_sequence_parallel=False,
        extra_tensors=None,
    ):
        self.dispatched = hidden_states
        gather = lambda t: torch.cat([t] * WORLD)  # noqa: E731
        out = (gather(hidden_states), gather(topk_weights), gather(topk_ids))
        if extra_tensors is None:
            return out
        return (*out, [gather(t) for t in extra_tensors])

    def allocate_combine_input(self, *args, **kwargs):
        return None

    def combine_into_output(self, hidden_states, output, is_sequence_parallel=False):
        self.combined = hidden_states.clone()
        output.copy_(hidden_states[: output.shape[0]])


class _FakeSharedExperts(torch.nn.Module):
    def __init__(self, accepts_dispatch_quant: bool = False):
        super().__init__()
        self._accepts_dispatch_quant = accepts_dispatch_quant
        self.seen: torch.Tensor | None = None
        self.seen_scale: torch.Tensor | None = None

    def accepts_dispatch_quant(self, quant_dtype, per_act_token_quant, block_shape):
        return self._accepts_dispatch_quant

    def forward_partial(self, x):
        self.seen = x
        return x * 10

    def forward_partial_quantized(self, x_q, x_scale):
        self.seen, self.seen_scale = x_q, x_scale
        return x_q * 100


@pytest.fixture
def ep_group(monkeypatch):
    group = _FakeEPGroup()
    monkeypatch.setattr(naive_dp_ep, "get_ep_group", lambda: group)
    return group


@pytest.fixture
def quant_calls(monkeypatch):
    calls = []

    def fake_quantize(A, A_scale, **kwargs):
        calls.append((A, kwargs))
        return A * 2, torch.ones(A.shape[0], 1)

    monkeypatch.setattr(naive_dp_ep, "moe_kernel_quantize_input", fake_quantize)
    return calls


def _quant_config():
    # W4A8-style: dynamic per-token activation quantization.
    return SimpleNamespace(
        quant_dtype=torch.float8_e4m3fn,
        per_act_token_quant=True,
        block_shape=None,
        a1_scale=None,
        a1_gscale=None,
        use_nvfp4_w4a4=False,
        is_scale_swizzled=True,
        mx_alignment=0,
    )


def _inputs():
    a1 = torch.randn(SHARD, HIDDEN)
    topk_weights = torch.rand(SHARD, TOPK)
    topk_ids = torch.randint(0, 8, (SHARD, TOPK))
    return a1, topk_weights, topk_ids


def _prepare(pf, a1, topk_weights, topk_ids, **kwargs):
    return pf.prepare(
        a1,
        topk_weights,
        topk_ids,
        num_experts=8,
        expert_map=None,
        apply_router_weight_on_input=kwargs.pop("apply_router_weight_on_input", False),
        quant_config=_quant_config(),
        **kwargs,
    )


def _finalize(pf, fused_out, topk_weights, topk_ids):
    output = torch.empty(SHARD, HIDDEN)
    pf.finalize(
        output, fused_out, topk_weights, topk_ids, False, TopKWeightAndReduceNoOP()
    )
    return output


def test_folded_shared_experts_ride_dispatch_and_combine(ep_group, quant_calls):
    pf = naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular(is_sequence_parallel=True)
    shared = _FakeSharedExperts()
    assert pf.fold_shared_experts(shared)

    a1, topk_weights, topk_ids = _inputs()
    gathered = torch.cat([a1] * WORLD)
    a1q, a1q_scale, _, ids, weights = _prepare(pf, a1, topk_weights, topk_ids)

    # The dispatch carries the unquantized activations: the shared experts
    # read them, and the routed experts' quantization follows on all tokens.
    assert ep_group.dispatched is a1
    assert torch.equal(shared.seen, gathered)
    assert len(quant_calls) == 1
    assert torch.equal(quant_calls[0][0], gathered)
    assert quant_calls[0][1]["per_act_token_quant"] is True
    assert torch.equal(a1q, gathered * 2)
    assert a1q_scale.shape == (WORLD * SHARD, 1)

    fused_out = torch.randn(WORLD * SHARD, HIDDEN)
    expected = fused_out + gathered * 10
    _finalize(pf, fused_out, weights, ids)
    # The combine reduces routed + shared partials in one collective.
    assert torch.equal(ep_group.combined, expected)


def test_folded_shared_experts_with_experts_that_quantize_themselves(
    ep_group, quant_calls
):
    pf = naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular(is_sequence_parallel=True)
    shared = _FakeSharedExperts()
    pf.fold_shared_experts(shared)

    a1, topk_weights, topk_ids = _inputs()
    a1q, a1q_scale, _, _, _ = _prepare(
        pf, a1, topk_weights, topk_ids, defer_input_quant=True
    )
    # Nothing changes on the wire: the dispatch was unquantized already.
    assert not quant_calls
    assert torch.equal(a1q, torch.cat([a1] * WORLD))
    assert a1q_scale is None
    assert shared.seen is a1q


def test_folded_shared_experts_can_read_the_quantized_dispatch(ep_group, quant_calls):
    pf = naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular(is_sequence_parallel=True)
    shared = _FakeSharedExperts(accepts_dispatch_quant=True)
    pf.fold_shared_experts(shared)

    a1, topk_weights, topk_ids = _inputs()
    a1q, a1q_scale, _, ids, weights = _prepare(pf, a1, topk_weights, topk_ids)

    # Quantized once, on this rank's shard, before the dispatch: as without
    # the fold. The shared experts get the gathered fp8 rows and their scales.
    assert len(quant_calls) == 1 and quant_calls[0][0] is a1
    assert torch.equal(ep_group.dispatched, a1 * 2)
    gathered_q = torch.cat([a1 * 2] * WORLD)
    assert torch.equal(a1q, gathered_q)
    assert shared.seen is a1q and shared.seen_scale is a1q_scale
    assert a1q_scale.shape == (WORLD * SHARD, 1)

    fused_out = torch.randn(WORLD * SHARD, HIDDEN)
    expected = fused_out + gathered_q * 100
    _finalize(pf, fused_out, weights, ids)
    assert torch.equal(ep_group.combined, expected)


def test_without_fold_quantization_stays_before_the_dispatch(ep_group, quant_calls):
    pf = naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular(is_sequence_parallel=True)
    a1, topk_weights, topk_ids = _inputs()
    a1q, _, _, ids, weights = _prepare(pf, a1, topk_weights, topk_ids)

    assert len(quant_calls) == 1 and quant_calls[0][0] is a1
    assert torch.equal(ep_group.dispatched, a1 * 2)
    assert torch.equal(a1q, torch.cat([a1 * 2] * WORLD))

    fused_out = torch.randn(WORLD * SHARD, HIDDEN)
    expected = fused_out.clone()
    _finalize(pf, fused_out, weights, ids)
    assert torch.equal(ep_group.combined, expected)


def test_fold_needs_sequence_parallel_and_unweighted_inputs(ep_group, quant_calls):
    shared = _FakeSharedExperts()
    # DP-only dispatch gathers across DP ranks, not across the TP ranks that
    # hold the shared experts' weight shards.
    assert not naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular().fold_shared_experts(
        shared
    )

    pf = naive_dp_ep.MoEPrepareAndFinalizeNaiveDPEPModular(is_sequence_parallel=True)
    pf.fold_shared_experts(shared)
    with pytest.raises(NotImplementedError):
        _prepare(pf, *_inputs(), apply_router_weight_on_input=True)


def _runner(**overrides):
    prepare_finalize = SimpleNamespace(fold_shared_experts=lambda layer: True)
    fields = dict(
        _shared_experts=None,
        moe_config=SimpleNamespace(is_sequence_parallel=True, hidden_dim=HIDDEN),
        routed_input_transform=None,
        routed_output_transform=None,
        routed_scaling_factor=1.0,
        _quant_method=SimpleNamespace(
            moe_kernel=SimpleNamespace(prepare_finalize=prepare_finalize)
        ),
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def _fold(runner):
    from vllm.model_executor.layers.fused_moe.runner.moe_runner import MoERunner

    shared = SimpleNamespace(gate_up_proj=SimpleNamespace(input_size=HIDDEN))
    return MoERunner.fold_shared_experts_into_combine(runner, shared)


def test_runner_hands_shared_experts_to_a_folding_kernel():
    assert _fold(_runner())


@pytest.mark.parametrize(
    "overrides",
    [
        dict(_shared_experts=object()),
        dict(moe_config=SimpleNamespace(is_sequence_parallel=False, hidden_dim=HIDDEN)),
        # The routed output is rescaled or transformed after the combine.
        dict(routed_scaling_factor=2.5),
        dict(routed_output_transform=object()),
        # Latent or padded routed input: not what the shared experts read.
        dict(routed_input_transform=object()),
        dict(
            moe_config=SimpleNamespace(is_sequence_parallel=True, hidden_dim=HIDDEN + 2)
        ),
        # No modular kernel, or one whose dispatch does not gather all tokens.
        dict(_quant_method=SimpleNamespace(moe_kernel=None)),
        dict(
            _quant_method=SimpleNamespace(
                moe_kernel=SimpleNamespace(prepare_finalize=SimpleNamespace())
            )
        ),
    ],
    ids=[
        "runner-owned",
        "not-sp",
        "scale-on-output",
        "output-transform",
        "input-transform",
        "padded-hidden",
        "no-kernel",
        "other-backend",
    ],
)
def test_runner_leaves_shared_experts_to_the_caller(overrides):
    assert not _fold(_runner(**overrides))


def test_tp_sharded_mlp_gathers_tokens_and_reduce_scatters(monkeypatch):
    deepseek_v2 = pytest.importorskip("vllm.model_executor.models.deepseek_v2")
    calls = []

    def fake_all_gather(x):
        calls.append("all_gather")
        return torch.cat([x] * WORLD)

    def fake_reduce_scatter(x):
        calls.append("reduce_scatter")
        return x.view(WORLD, -1, x.shape[-1]).sum(0)

    monkeypatch.setattr(deepseek_v2, "sp_all_gather", fake_all_gather)
    monkeypatch.setattr(deepseek_v2, "sp_reduce_scatter", fake_reduce_scatter)

    mlp = deepseek_v2.DeepseekV2MLP.__new__(deepseek_v2.DeepseekV2MLP)
    torch.nn.Module.__init__(mlp)
    # This rank's weight slice contributes 1/WORLD of the full output.
    mlp.gate_up_proj = lambda x: (x, None)
    mlp.act_fn = lambda x: x + 1
    mlp.down_proj = lambda x: (x / WORLD, None)
    x = torch.randn(SHARD, HIDDEN)

    mlp.shard_sequence_parallel = True
    assert torch.allclose(mlp(x), x + 1, atol=1e-6)
    assert calls == ["all_gather", "reduce_scatter"]

    # Replicated weights (or no sequence parallel): no collective.
    calls.clear()
    mlp.shard_sequence_parallel = False
    assert torch.equal(mlp(x), (x + 1) / WORLD)
    assert not calls


@pytest.mark.parametrize(
    ("column_major", "tma_aligned"), [(False, False), (True, False), (True, True)]
)
def test_token_scales_expand_to_every_group(column_major, tma_aligned):
    from vllm.model_executor.layers.quantization.utils.fp8_utils import (
        expand_token_scales_to_groups,
    )

    num_tokens, num_groups = 5, 3
    scales = torch.arange(1, num_tokens + 1, dtype=torch.float32).view(-1, 1)
    out = expand_token_scales_to_groups(
        scales,
        num_groups,
        column_major_scales=column_major,
        tma_aligned_scales=tma_aligned,
    )
    assert out.shape == (num_tokens, num_groups)
    assert torch.equal(out, scales.expand(num_tokens, num_groups))
    # The layouts per_token_group_quant_fp8 hands the block-scaled GEMMs.
    expected_stride = (
        (1, 8) if tma_aligned else (1, num_tokens) if column_major else (num_groups, 1)
    )
    assert out.stride() == expected_stride


def _mlp_with_gate_up_kernel(deepseek_v2, kernel, reuse_dispatch_quant=True):
    mlp = deepseek_v2.DeepseekV2MLP.__new__(deepseek_v2.DeepseekV2MLP)
    torch.nn.Module.__init__(mlp)
    mlp.reuse_dispatch_quant = reuse_dispatch_quant
    mlp.gate_up_proj = SimpleNamespace(
        scheme=None, quant_method=SimpleNamespace(fp8_linear=kernel)
    )
    return mlp


def _block_fp8_kernel(deepseek_v2, **quant_overrides):
    kernel_cls = deepseek_v2.Fp8BlockScaledMMLinearKernel

    class _Kernel(kernel_cls):
        apply_block_scaled_mm = None

    # Only the kernel's type and its quant_fp8 are read; skip the rest.
    _Kernel.__abstractmethods__ = frozenset()
    kernel = _Kernel.__new__(_Kernel)
    quant = dict(
        is_group_quant=True,
        static=False,
        use_ue8m0=False,
        num_token_padding=None,
        group_size=2,
        column_major_scales=False,
        tma_aligned_scales=False,
    )
    quant.update(quant_overrides)
    kernel.quant_fp8 = SimpleNamespace(**quant)
    return kernel


def test_shared_experts_accept_per_token_fp8_from_the_dispatch(monkeypatch):
    deepseek_v2 = pytest.importorskip("vllm.model_executor.models.deepseek_v2")
    fp8 = deepseek_v2.current_platform.fp8_dtype()
    is_sm90 = [False]
    monkeypatch.setattr(
        deepseek_v2.current_platform,
        "is_device_capability",
        lambda capability: is_sm90[0] and capability == 90,
        raising=False,
    )
    accepts = lambda mlp, *args: mlp.accepts_dispatch_quant(*args)  # noqa: E731

    mlp = _mlp_with_gate_up_kernel(deepseek_v2, _block_fp8_kernel(deepseek_v2))
    assert accepts(mlp, fp8, True, None)
    # Other dispatch formats: per-tensor fp8, block fp8, int8.
    assert not accepts(mlp, fp8, False, None)
    assert not accepts(mlp, fp8, True, [128, 128])
    assert not accepts(mlp, torch.int8, True, None)
    # Not opted in.
    off = _mlp_with_gate_up_kernel(deepseek_v2, _block_fp8_kernel(deepseek_v2), False)
    assert not accepts(off, fp8, True, None)
    # UE8M0 scales must be powers of two, except on SM90 where DeepGEMM reads
    # the float scales as they are.
    ue8m0 = _mlp_with_gate_up_kernel(
        deepseek_v2, _block_fp8_kernel(deepseek_v2, use_ue8m0=True)
    )
    is_sm90[0] = True
    assert accepts(ue8m0, fp8, True, None)
    is_sm90[0] = False
    # gate_up_proj kernels that cannot read plain per-token float scales.
    for overrides in (
        dict(use_ue8m0=True),
        dict(static=True),
        dict(num_token_padding=4),
    ):
        other = _mlp_with_gate_up_kernel(
            deepseek_v2, _block_fp8_kernel(deepseek_v2, **overrides)
        )
        assert not accepts(other, fp8, True, None)
    assert not accepts(_mlp_with_gate_up_kernel(deepseek_v2, object()), fp8, True, None)
    # A dynamic FlashInfer/DeepGEMM kernel quantizes inside; its DeepGEMM half
    # is the one that reads fp8.
    dynamic = SimpleNamespace(fallback=_block_fp8_kernel(deepseek_v2))
    assert accepts(_mlp_with_gate_up_kernel(deepseek_v2, dynamic), fp8, True, None)


def test_shared_experts_run_gate_up_on_the_dispatched_fp8():
    deepseek_v2 = pytest.importorskip("vllm.model_executor.models.deepseek_v2")
    kernel = _block_fp8_kernel(deepseek_v2)
    seen = {}

    def apply_block_scaled_mm(A, B, As, Bs):
        seen.update(A=A, B=B, As=As, Bs=Bs)
        return torch.ones(A.shape[0], 4)

    kernel.apply_block_scaled_mm = apply_block_scaled_mm
    kernel._get_layer_params = lambda layer: SimpleNamespace(
        weight="weight", block_scale="block_scale"
    )
    kernel.config = SimpleNamespace(out_dtype=torch.float32)
    mlp = _mlp_with_gate_up_kernel(deepseek_v2, kernel)
    mlp.act_fn = lambda x: x + 1
    mlp.down_proj = lambda x: (x * 3, None)

    x_q = torch.randn(SHARD, HIDDEN)
    x_scale = torch.arange(1, SHARD + 1, dtype=torch.float32).view(-1, 1)
    out = mlp.forward_partial_quantized(x_q, x_scale)

    assert seen["A"] is x_q and seen["B"] == "weight" and seen["Bs"] == "block_scale"
    # One scale per 2-wide group, each the token's own.
    assert torch.equal(seen["As"], x_scale.expand(SHARD, HIDDEN // 2))
    assert torch.equal(out, torch.full((SHARD, 4), 6.0))
