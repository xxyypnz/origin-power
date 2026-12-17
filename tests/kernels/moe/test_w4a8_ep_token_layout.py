# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""W4A8 MoE behind an all2all backend that dispatches only the routed rows
(DeepEP): the local-routes path must stay off, and the receiver must quantize
the dispatched bf16 rows with one scale per row."""

from types import SimpleNamespace

import pytest
import torch

NUM_EXPERTS, NUM_LOCAL, HIDDEN = 8, 2, 16


@pytest.mark.parametrize(
    ("use_all2all", "use_ag_rs", "expected"),
    [
        # Naive EP (TP-only): every rank holds every token.
        (False, False, True),
        # The all-gather dispatch hands every rank every token as well.
        (True, True, True),
        # DeepEP and the other dispatching backends send a rank its routes only.
        (True, False, False),
    ],
    ids=["naive-ep", "allgather-reducescatter", "dispatching-backend"],
)
def test_w4a8_local_routes_need_every_token_on_every_rank(
    use_all2all, use_ag_rs, expected
):
    cutlass_moe = pytest.importorskip(
        "vllm.model_executor.layers.fused_moe.experts.cutlass_moe"
    )
    experts = SimpleNamespace(
        moe_config=SimpleNamespace(
            moe_parallel_config=SimpleNamespace(
                use_all2all_kernels=use_all2all,
                use_ag_rs_all2all_kernels=use_ag_rs,
            )
        )
    )
    replicated = cutlass_moe.CutlassExpertsW4A8Fp8._tokens_replicated_across_ep
    assert replicated(experts) is expected


def _quant_config(per_act_token_quant: bool):
    return SimpleNamespace(
        is_block_quantized=False,
        quant_dtype=torch.float8_e4m3fn,
        per_act_token_quant=per_act_token_quant,
        block_shape=None,
        is_scale_swizzled=True,
    )


@pytest.fixture
def quant_calls(monkeypatch):
    def patch(module):
        calls = []

        def fake_quantize(A, A_scale, **kwargs):
            calls.append(kwargs)
            return A, torch.ones(A.shape[0], 1)

        monkeypatch.setattr(module, "moe_kernel_quantize_input", fake_quantize)
        return calls

    return patch


@pytest.mark.parametrize("per_act_token_quant", [True, False])
def test_deepep_ht_receiver_quantizes_as_the_experts_expect(
    quant_calls, per_act_token_quant
):
    pytest.importorskip("deep_ep")
    from vllm.model_executor.layers.fused_moe.prepare_finalize import deepep_ht

    calls = quant_calls(deepep_ht)
    num_rows = 5
    receiver = deepep_ht.DeepEPHTPrepareAndFinalize._receiver
    expert_x, expert_x_scale, _, _, _ = receiver(
        SimpleNamespace(rank_expert_offset=0),
        SimpleNamespace(event=None),
        False,
        torch.randn(num_rows, HIDDEN, dtype=torch.bfloat16),
        torch.zeros(num_rows, 1, dtype=torch.int64),
        NUM_EXPERTS,
        [num_rows, 0],
        torch.ones(num_rows, 1),
        None,
        _quant_config(per_act_token_quant),
        False,
    )
    assert [c["per_act_token_quant"] for c in calls] == [per_act_token_quant]
    assert expert_x_scale.shape == (num_rows, 1)


@pytest.mark.parametrize("per_act_token_quant", [True, False])
def test_deepep_v2_receiver_quantizes_as_the_experts_expect(
    quant_calls, per_act_token_quant
):
    pytest.importorskip("deep_ep")
    from vllm.model_executor.layers.fused_moe.prepare_finalize import deepep_v2

    calls = quant_calls(deepep_v2)
    num_rows = 5
    pf = SimpleNamespace(
        use_cudagraph=False,
        defer_globalize=False,
        rank_expert_offset=0,
        num_experts=NUM_EXPERTS,
        _global_expert_ids=lambda n, device: torch.arange(n, device=device),
    )
    receiver = deepep_v2.DeepEPV2PrepareAndFinalize._receiver
    expert_x, expert_x_scale, _, _, _ = receiver(
        pf,
        SimpleNamespace(event=None),
        False,
        torch.randn(num_rows, HIDDEN, dtype=torch.bfloat16),
        None,
        NUM_EXPERTS,
        [num_rows, 0],
        torch.ones(num_rows),
        torch.tensor([num_rows]),
        None,
        _quant_config(per_act_token_quant),
        False,
    )
    assert [c["per_act_token_quant"] for c in calls] == [per_act_token_quant]
    assert expert_x_scale.shape == (num_rows, 1)
