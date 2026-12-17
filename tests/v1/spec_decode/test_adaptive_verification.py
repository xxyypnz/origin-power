# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from vllm.config.compilation import CUDAGraphMode
from vllm.v1.attention.backend import AttentionCGSupport, AttentionMetadataBuilder
from vllm.v1.worker.gpu.async_utils import StepTimingSample
from vllm.v1.worker.gpu.spec_decode import adaptive_verification as adaptive_module
from vllm.v1.worker.gpu.spec_decode.adaptive_verification import (
    AdaptiveVerificationManager,
    assign_draft_token_budget,
    maybe_create_adaptive_verification_manager,
    resolve_adaptive_cudagraph_mode,
)
from vllm.v1.worker.gpu.spec_decode.dspark import speculator as dspark_module


def make_manager(
    confidences: np.ndarray,
    verify_cost_ms: np.ndarray,
    req_id_to_index: dict[str, int] | None = None,
    prefill_len: np.ndarray | None = None,
) -> AdaptiveVerificationManager:
    num_reqs, num_steps = confidences.shape
    manager = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    manager.num_speculative_steps = num_steps
    manager._stale_confidences = [SimpleNamespace(np=confidences)]  # type: ignore[list-item]  # CPU-only confidence buffer.
    manager._stale_idx = 0
    if prefill_len is None:
        prefill_len = np.ones(num_reqs, dtype=np.int32)
    manager.req_states = SimpleNamespace(
        req_id_to_index=req_id_to_index or {"low": 0, "high": 1},
        num_computed_tokens_np=np.ones(num_reqs, dtype=np.int32),
        prefill_len=SimpleNamespace(np=prefill_len),
    )
    manager.cost_tables = (np.zeros(num_reqs + 1), verify_cost_ms)
    manager._max_total_logits = 1 << 30
    manager.num_bonus_tokens = 1
    return manager


@pytest.mark.parametrize(
    ("mode", "piecewise_capture_available", "expected"),
    [
        ("FULL_DECODE_ONLY", True, "FULL_DECODE_ONLY"),
        ("FULL_DECODE_ONLY", False, "FULL_DECODE_ONLY"),
        ("FULL", True, "FULL_AND_PIECEWISE"),
        ("FULL", False, "FULL_DECODE_ONLY"),
        ("FULL_AND_PIECEWISE", True, "FULL_AND_PIECEWISE"),
        ("FULL_AND_PIECEWISE", False, "FULL_DECODE_ONLY"),
    ],
)
def test_resolve_adaptive_cudagraph_mode(mode, piecewise_capture_available, expected):
    assert (
        resolve_adaptive_cudagraph_mode(
            CUDAGraphMode[mode], piecewise_capture_available=piecewise_capture_available
        )
        == CUDAGraphMode[expected]
    )


@pytest.mark.parametrize(
    "target_support,target_bound,device_offsets,additional,error",
    [
        pytest.param(AttentionCGSupport.ALWAYS, None, True, None, None, id="always"),
        pytest.param(
            AttentionCGSupport.UNIFORM_BATCH, 8, True, None, None, id="bounded"
        ),
        pytest.param(
            AttentionCGSupport.UNIFORM_BATCH,
            None,
            True,
            None,
            "TargetBackend allows none",
            id="unsupported",
        ),
        pytest.param(
            AttentionCGSupport.UNIFORM_BATCH,
            7,
            True,
            None,
            "up to 8, but TargetBackend allows at most 7",
            id="too-narrow",
        ),
        pytest.param(
            AttentionCGSupport.UNIFORM_BATCH,
            8,
            False,
            None,
            "trims verification requests",
            id="host-query-lens",
        ),
        pytest.param(
            AttentionCGSupport.ALWAYS,
            None,
            True,
            (AttentionCGSupport.UNIFORM_BATCH, "EncoderBackend"),
            "EncoderBackend allows none",
            id="additional-group",
        ),
    ],
)
def test_manager_checks_target_varlen_cudagraph_bound(
    monkeypatch, target_support, target_bound, device_offsets, additional, error
):
    """Target builders must replay varlen decode graphs of the verification
    width; draft-only groups are not checked."""

    def group(backend_name, layer_name, support, bound=None, mismatch=True):
        class Builder(AttentionMetadataBuilder):
            _cudagraph_support = support

            def __init__(self):
                pass

            def build(self, common_prefix_len, common_attn_metadata, fast_build=False):
                raise NotImplementedError

            if bound is not None:

                @classmethod
                def get_varlen_cudagraph_max_query_len(cls, *_args):
                    return bound

        backend = type(
            backend_name,
            (),
            {"supports_device_cpu_query_lens_mismatch": staticmethod(lambda: mismatch)},
        )
        builder = Builder()
        return SimpleNamespace(
            layer_names=[layer_name],
            backend=backend,
            kv_cache_spec=None,
            get_metadata_builder=lambda _index: builder,
        )

    groups = [
        [
            group(
                "TargetBackend", "target", target_support, target_bound, device_offsets
            ),
            group("DraftBackend", "draft", AttentionCGSupport.UNIFORM_BATCH),
        ]
    ]
    created = object()
    monkeypatch.setattr(
        adaptive_module,
        "AdaptiveVerificationManager",
        lambda *_args, **_kwargs: created,
    )

    warnings: list[str] = []
    monkeypatch.setattr(
        adaptive_module.logger,
        "warning",
        lambda msg, *args: warnings.append(msg % args),
    )

    manager = maybe_create_adaptive_verification_manager(
        enable_adaptive_verification=True,
        attn_groups=groups,
        req_states=SimpleNamespace(num_speculative_steps=7),
        query_start_loc=object(),
        num_bonus_tokens=1,
        max_total_logits=1,
        vllm_config=None,
        target_layer_names={"target"},
        additional_attn_cg_support=additional,
    )
    if error:
        # Unsupported deployments degrade to full-block verification (warn and
        # return no manager) instead of refusing to start.
        assert manager is None
        assert any(error in w for w in warnings), warnings
    else:
        assert manager is created


@pytest.mark.parametrize(
    ("drafter_model", "uses_head"),
    [
        (SimpleNamespace(), False),
        (SimpleNamespace(confidence_head=None), False),
        (SimpleNamespace(confidence_head=torch.nn.Identity()), True),
    ],
    ids=["no-attribute", "no-head", "head"],
)
def test_dspark_scores_adaptive_verification_with_head_or_estimator(
    monkeypatch, drafter_model, uses_head
):
    """DSpark scores adaptive verification with the checkpoint's confidence head
    when it has one, and with the online acceptance estimator otherwise, as
    upstream does; adaptive verification stays on either way. A drafter that
    never defines ``confidence_head`` (e.g. the XPU DeepSeek V4 one) must not
    raise AttributeError."""
    drafter = SimpleNamespace(model=drafter_model, draft_id_to_target_id=None)
    monkeypatch.setattr(dspark_module, "load_dspark_model", lambda *_args: drafter)
    speculator = dspark_module.DSparkSpeculator.__new__(dspark_module.DSparkSpeculator)
    speculator.vllm_config = None
    speculator.use_draft_logits = False
    speculator.enable_adaptive_verification = True
    speculator.use_acceptance_estimator = True
    speculator.use_confidence_head = False

    assert speculator.load_draft_model(torch.nn.Identity(), set()) is drafter
    assert speculator.enable_adaptive_verification
    assert speculator.use_confidence_head is uses_head
    assert speculator.use_acceptance_estimator is not uses_head


def test_budget_stops_where_marginal_drafts_stop_paying_for_themselves():
    # Verification is cheap up to two extra tokens, then jumps 100x; only the
    # highest-confidence draft is worth the cheap slot.
    manager = make_manager(
        np.array([[0.1, 0.1], [0.9, 0.9]], dtype=np.float32),
        np.array([1.0, 1.0, 1.0, 1.0, 100.0, 100.0, 100.0]),
    )

    manager.get_num_tokens(
        {"low": 3, "high": 3},
        {"low": [1, 2], "high": [3, 4]},
    )
    assert manager._batch_budget is not None
    valid_drafts, num_non_draft_tokens, draft_budget = manager._batch_budget

    assert draft_budget == 1
    assert valid_drafts == {"low": 2, "high": 2}
    assert num_non_draft_tokens == {"low": 1, "high": 1}


def _decode_pair_confidences() -> np.ndarray:
    # Survival scores sorted descending: [0.9, 0.6, 0.6, 0.2]. With
    # verify_cost_ms = 20 + 3*t the decode-shape rate peaks at budget 3
    # (the 0.2-score slot loses to the marginal 3 ms) - an interior optimum,
    # so saturation is distinguishable from the correct answer.
    return np.array([[0.6, 1.0 / 3.0], [0.9, 2.0 / 3.0]], dtype=np.float32)


def test_budget_is_ratio_argmax_on_pure_decode_steps():
    manager = make_manager(
        _decode_pair_confidences(), 20.0 + 3.0 * np.arange(600, dtype=np.float64)
    )
    manager.get_num_tokens({"low": 3, "high": 3}, {"low": [1, 2], "high": [3, 4]})
    _, _, draft_budget = manager._batch_budget
    assert draft_budget == 3


def test_prefill_chunk_does_not_saturate_budget():
    """A co-scheduled prefill chunk must not change how many drafts to verify.

    Its tokens inflate the step's cost base, and dividing this step's expected
    accepted tokens by that inflated cost collapses the average rate; a ratio
    argmax then admits every draft (here: 4, including the 0.2-score slot)
    precisely when compute is scarcest. The budget must stay at the
    decode-shape optimum (3) because prefill cost is sunk and additive.
    """
    manager = make_manager(
        np.vstack([_decode_pair_confidences(), [[0.5, 0.5]]]).astype(np.float32),
        20.0 + 3.0 * np.arange(600, dtype=np.float64),
        req_id_to_index={"low": 0, "high": 1, "prefill": 2},
        prefill_len=np.array([1, 1, 1000], dtype=np.int32),
    )
    manager.get_num_tokens(
        {"low": 3, "high": 3, "prefill": 500},
        {"low": [1, 2], "high": [3, 4]},
    )
    valid_drafts, num_non_draft_tokens, draft_budget = manager._batch_budget
    assert draft_budget == 3
    assert valid_drafts == {"low": 2, "high": 2, "prefill": 0}
    assert num_non_draft_tokens == {"low": 1, "high": 1, "prefill": 500}


def test_profiled_batches_seed_cost_curves_via_consumer(monkeypatch):
    manager = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    manager.req_states = SimpleNamespace(max_num_batched_tokens=4096, max_num_reqs=64)
    manager.num_speculative_steps = 7
    manager.num_bonus_tokens = 1
    curves: dict[str, list[tuple[int, float]]] = {}
    monkeypatch.setattr(
        manager,
        "set_cost_curves",
        lambda draft, verify: curves.update(draft=draft, verify=verify),
    )

    timings = [
        StepTimingSample(
            forward_ms=float(batch["num_tokens"]),
            drafter_ms=1.0,
            num_target_tokens=batch["num_tokens"],
            num_reqs=batch["num_tokens"] // 8,
            # Only the captured sizes replay a graph; the tail sizes run eager.
            full_cudagraph=batch["num_tokens"] <= 1024,
        )
        for batch in manager.batches_to_profile([8, 1024])
    ]
    manager.set_initial_cost_curves(timings)

    # Tail beyond the last capture size: 1.5x then doubling to the max.
    assert curves["verify"] == [
        (8, 8.0),
        (1024, 1024.0),
        (1536, 1536.0),
        (2048, 2048.0),
        (4096, 4096.0),
    ]
    # Eager batches must not contribute to the draft curve: keyed by request
    # count they would land inside the captured range and, once made monotonic,
    # smear that eager cost across every larger request count.
    assert curves["draft"] == [(1, 1.0), (128, 1.0)]


def test_compact_batch_preserves_totals_and_bounds():
    # The CPU placeholder layout must keep the batch total equal to the GPU
    # total and every verification row within decode_query_len, or downstream
    # CPU metadata desyncs from the reallocated GPU boundaries.
    manager = make_manager(
        np.array([[0.9, 0.9], [0.9, 0.9], [1.0, 1.0]], dtype=np.float32),
        np.array([1.0] * 44 + [100.0] * 3),
    )
    manager.req_states.req_id_to_index["prefill"] = 2
    manager.req_states.num_computed_tokens_np = np.zeros(3, dtype=np.int32)
    manager.req_states.prefill_len.np = np.array([0, 0, 60], dtype=np.int32)
    num_tokens = manager.get_num_tokens(
        {"low": 3, "high": 3, "prefill": 40},
        {"low": [1, 2], "high": [3, 4]},
    )
    scheduled = np.array([3, 3, 40], dtype=np.int32)
    drafts = np.array([2, 2, 0], dtype=np.int32)
    cu_num_logits_np = np.array([0, 3, 6, 7], dtype=np.int32)
    compacted, _ = manager.compact_batch(drafts, scheduled, cu_num_logits_np)

    assert int(compacted.sum()) == num_tokens
    num_steps = manager.num_speculative_steps
    assert (compacted[:2] <= 1 + num_steps).all()
    assert compacted[2] == 40


def test_budget_caps_at_one_rejection_sampler_chunk():
    # The chunked verification path cannot address the compacted logits
    # layout, so the budget must keep total logits within a single chunk.
    manager = make_manager(
        np.array([[0.9, 0.9], [0.9, 0.9]], dtype=np.float32),
        np.ones(7),
    )
    manager._max_total_logits = 3  # 2 bonus logits + at most 1 draft
    manager.get_num_tokens(
        {"low": 3, "high": 3},
        {"low": [1, 2], "high": [3, 4]},
    )
    assert manager._batch_budget is not None
    _, _, draft_budget = manager._batch_budget
    assert draft_budget <= 1


def test_zero_budget_rebuilds_cpu_cu_num_logits():
    # When one bonus row per request already overflows a verification chunk, the
    # budget clamps to zero but the batch still needs chunking. Every capacity is
    # zeroed on device, so the CPU can name that layout exactly -- and must, since
    # _iter_request_chunks slices the compacted logits with these offsets.
    #
    # The third request is a chunked prefill (no drafts, still mid-prompt). The
    # runner gives *every* request num_bonus_tokens logits rows regardless
    # (num_logits = num_draft_tokens_per_req + num_bonus_tokens), so the rebuilt
    # offsets stay uniform rather than skipping non-verification rows.
    manager = make_manager(
        np.array([[0.9, 0.9], [0.9, 0.9], [1.0, 1.0]], dtype=np.float32),
        np.ones(64),
    )
    manager.req_states.req_id_to_index["prefill"] = 2
    manager.req_states.num_computed_tokens_np = np.zeros(3, dtype=np.int32)
    manager.req_states.prefill_len.np = np.array([0, 0, 60], dtype=np.int32)
    manager._max_total_logits = 2  # < 3 requests * 1 bonus token

    manager.get_num_tokens(
        {"low": 3, "high": 3, "prefill": 40},
        {"low": [1, 2], "high": [3, 4]},
    )
    assert manager._batch_budget is not None
    _, _, draft_budget = manager._batch_budget
    assert draft_budget == 0

    scheduled = np.array([3, 3, 40], dtype=np.int32)
    drafts = np.array([2, 2, 0], dtype=np.int32)
    scheduled_cu_num_logits = np.array([0, 3, 6, 7], dtype=np.int32)
    compacted, cu_num_logits_np = manager.compact_batch(
        drafts, scheduled, scheduled_cu_num_logits
    )

    # One bonus row per request, matching cumsum(capacities + num_bonus_tokens)
    # with every capacity zeroed -- the prefill row included.
    expected = np.arange(4, dtype=np.int32) * manager.num_bonus_tokens
    assert np.array_equal(cu_num_logits_np, expected)
    assert cu_num_logits_np.dtype == scheduled_cu_num_logits.dtype
    # The prefill keeps its scheduled tokens; only drafts are dropped.
    assert np.array_equal(compacted, np.array([1, 1, 40], dtype=np.int32))


def global_topk_budget(
    confidence_probs: torch.Tensor,
    idx_mapping: torch.Tensor,
    capacities: torch.Tensor,
    draft_budget: int,
) -> torch.Tensor:
    survival = confidence_probs[idx_mapping].cumprod(dim=1)
    steps = torch.arange(survival.shape[1], device=survival.device)
    survival = survival.masked_fill(steps >= capacities[:, None], -float("inf"))
    admitted = torch.zeros(survival.numel(), dtype=torch.bool, device=survival.device)
    admitted[survival.flatten().topk(draft_budget).indices] = True
    return admitted.view_as(survival).sum(dim=1, dtype=torch.int32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("num_steps", [3, 8])
@pytest.mark.parametrize("num_reqs", [1, 2, 300])
def test_draft_budget_kernel_matches_global_topk(num_steps, num_reqs):
    """With distinct survivals the per-request admits equal a global top-k."""
    max_num_reqs = 512
    gen = torch.Generator(device="cuda").manual_seed(num_reqs * num_steps)
    confidence_probs = torch.rand(max_num_reqs, num_steps, device="cuda", generator=gen)
    idx_mapping = torch.randperm(max_num_reqs, device="cuda", generator=gen)
    idx_mapping = idx_mapping[:num_reqs]
    scheduled = torch.randint(
        1, num_steps + 1, (num_reqs,), dtype=torch.int32, device="cuda", generator=gen
    )
    scheduled[0] = num_steps
    survival = torch.empty(max_num_reqs * num_steps, dtype=torch.int32, device="cuda")
    num_scheduled = int(scheduled.sum())
    # The caller only invokes the kernel when the budget binds.
    budgets = {1, num_scheduled // 2, num_scheduled - 1}
    for draft_budget in sorted(b for b in budgets if 0 < b < num_scheduled):
        capacities = scheduled.clone()
        assign_draft_token_budget(
            confidence_probs, idx_mapping, capacities, draft_budget, survival
        )
        expected = global_topk_budget(
            confidence_probs, idx_mapping, scheduled, draft_budget
        )
        assert torch.equal(capacities, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_draft_budget_kernel_admits_exact_budget_on_ties():
    """Tied survivals are handed out in request order, across request blocks."""
    num_reqs, num_steps = 300, 3
    confidence_probs = torch.ones(num_reqs, num_steps, device="cuda")
    idx_mapping = torch.arange(num_reqs, device="cuda")
    capacities = torch.full((num_reqs,), num_steps, dtype=torch.int32, device="cuda")
    survival = torch.empty(num_reqs * num_steps, dtype=torch.int32, device="cuda")
    assign_draft_token_budget(confidence_probs, idx_mapping, capacities, 800, survival)
    assert capacities.tolist() == [3] * 266 + [2] + [0] * 33


@pytest.mark.parametrize("has_batch_sharder", [False, True])
def test_refused_manager_turns_adaptive_verification_off_everywhere(
    has_batch_sharder: bool,
):
    """Degrading to full-block verification must reach the samplers too.

    Without a manager nothing caps the verification logits, and
    RejectionSampler asserts adaptive verification is off whenever they exceed
    one chunk.
    """
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    runner = object.__new__(GPUModelRunner)
    runner.speculator = SimpleNamespace(enable_adaptive_verification=True)
    runner.rejection_sampler = SimpleNamespace(enable_adaptive_verification=True)
    runner.batch_sharder = (
        SimpleNamespace(adaptive_verification_enabled=True)
        if has_batch_sharder
        else None
    )

    runner._turn_off_adaptive_verification()

    assert runner.speculator.enable_adaptive_verification is False
    assert runner.rejection_sampler.enable_adaptive_verification is False
    if has_batch_sharder:
        assert runner.batch_sharder.adaptive_verification_enabled is False


def test_profiled_curves_ignore_transient_spikes(monkeypatch):
    manager = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    manager.req_states = SimpleNamespace(max_num_batched_tokens=1024, max_num_reqs=64)
    manager.num_speculative_steps = 5
    manager.num_bonus_tokens = 1
    curves: dict[str, list[tuple[int, float]]] = {}
    monkeypatch.setattr(
        manager,
        "set_cost_curves",
        lambda draft, verify: curves.update(draft=draft, verify=verify),
    )

    batches = list(manager.batches_to_profile([64]))
    timings = []
    # Inject a cold-replay spike on index 0 and another outlier later.
    per_batch_idx = 0
    for batch in batches:
        spike = 100.0 if per_batch_idx in (0, 5) else 0.0
        timings.append(
            StepTimingSample(
                forward_ms=2.0 + spike,
                drafter_ms=1.0 + spike,
                num_target_tokens=batch["num_tokens"],
                num_reqs=batch["num_tokens"] // 6 or 1,
                full_cudagraph=batch["num_tokens"] <= 64,
            )
        )
        per_batch_idx += 1

    manager.set_initial_cost_curves(timings)
    assert dict(curves["verify"])[64] == pytest.approx(2.0)
    assert dict(curves["draft"])[10] == pytest.approx(1.0)


def test_kv_cost_calibration_and_extrapolation(monkeypatch):
    monkeypatch.setattr(
        adaptive_module,
        "get_tp_group",
        lambda: SimpleNamespace(broadcast_object=lambda obj, src=0: obj),
    )
    confidences = np.array([[0.9, 0.9, 0.9, 0.9, 0.9]] * 16, dtype=np.float32)
    req_id_to_index = {f"r{i}": i for i in range(16)}
    manager = make_manager(
        confidences,
        np.full(200, 1.0, dtype=np.float64),
        req_id_to_index=req_id_to_index,
        prefill_len=np.ones(16, dtype=np.int32),
    )
    manager.req_states.max_num_batched_tokens = 1024
    manager.req_states.max_num_reqs = 64
    manager.req_states.max_model_len = 65536
    manager._profile_context_len = 512

    probes = list(manager.kv_probe_batches_to_profile([16, 96, 128]))
    assert probes
    assert probes[0]["num_reqs_override"] == 16
    assert sorted({p["context_len"] for p in probes}) == [
        64,
        512,
        1024,
        4096,
        16384,
        32768,
    ]

    # Construct synthetic forward + drafter latency scaling linearly with context
    # past base_ctx=512: per-4k delta of 0.8ms sunk + 0.01ms/tok marginal.
    samples = []
    for batch in probes:
        ctx = batch["context_len"]
        q = batch["num_tokens"] // batch["num_reqs_override"]
        excess_ctx = max(0, ctx - 512)
        sunk = 1.0 + 0.2 * (excess_ctx / 1024.0)
        beta = 0.002 + 0.001 * (excess_ctx / 1024.0)
        total_ms = sunk + (q - 1) * batch["num_reqs_override"] * beta
        samples.append(
            StepTimingSample(
                forward_ms=total_ms * 0.75,
                drafter_ms=total_ms * 0.25,
                num_target_tokens=batch["num_tokens"],
                num_reqs=batch["num_reqs_override"],
                full_cudagraph=True,
            )
        )

    manager.set_kv_cost_calibration(probes, samples)
    assert manager._kv_cost_points is not None
    # Baseline <= 512 adds 0 KV delta.
    assert manager._interpolate_kv_cost(512.0) == (0.0, 0.0)
    s_4k, b_4k = manager._interpolate_kv_cost(4096.0)
    assert s_4k > 0.0 and b_4k > 0.0
    # 32K (> 16384 max probe) extrapolates linearly rather than flat-clamping.
    s_16k, b_16k = manager._interpolate_kv_cost(16384.0)
    s_32k, b_32k = manager._interpolate_kv_cost(32768.0)
    assert s_32k > s_16k
    assert b_32k > b_16k


def test_nonblocking_fresh_confidence_promotion():
    high = np.array([[0.9, 0.9], [0.9, 0.9]], dtype=np.float32)
    low = np.array([[0.1, 0.1], [0.1, 0.1]], dtype=np.float32)
    manager = make_manager(high, np.array([10.0, 11.0, 12.0, 13.0, 20.0, 21.0, 22.0]))
    manager._stale_confidences = [SimpleNamespace(np=high), SimpleNamespace(np=low)]  # type: ignore[list-item]
    manager._stale_idx = 0
    manager._latest_write_idx = 1
    manager._has_pending_copy = True
    manager._pending_resets = [0]
    manager._copy_events = [
        SimpleNamespace(query=lambda: False),
        SimpleNamespace(query=lambda: True),
    ]

    manager.get_num_tokens(
        {"low": 3, "high": 3},
        {"low": [1, 2], "high": [3, 4]},
    )
    assert manager._stale_idx == 1
    assert manager._has_pending_copy is False
    # Pending reset was applied to slot 0 (`low`) before reading slot 1 (`high`).
    assert np.all(manager._stale_confidences[1].np[0] == 1.0)
    assert np.allclose(manager._stale_confidences[1].np[1], 0.1)


def test_dp_median_sync_converges_cost_curves_and_kv_calibration(monkeypatch):
    """EP/DP ranks with noisy per-rank calibration converge to identical medians."""
    monkeypatch.setattr(
        adaptive_module,
        "get_tp_group",
        lambda: SimpleNamespace(broadcast_object=lambda obj, src=0: obj),
    )

    # 1. Cost curves: 3 DP ranks, rank 2 has a severe timing outlier.
    per_rank_curves = [
        ([(1, 1.0), (16, 2.0)], [(1, 5.0), (96, 15.0)]),
        ([(1, 1.2), (16, 2.2)], [(1, 5.2), (96, 15.4)]),
        ([(1, 9.0), (16, 12.0)], [(1, 40.0), (96, 95.0)]),
    ]
    monkeypatch.setattr(
        adaptive_module,
        "_all_gather_dp_object",
        lambda _obj: per_rank_curves,
    )
    manager = AdaptiveVerificationManager.__new__(AdaptiveVerificationManager)
    manager.req_states = SimpleNamespace(max_num_batched_tokens=128, max_num_reqs=32)
    manager._cudagraph_limit = 96
    # Even the outlier rank calls set_cost_curves with its own bad curves and
    # must land on the exact DP median (rank 1's values).
    manager.set_cost_curves(per_rank_curves[2][0], per_rank_curves[2][1])
    assert manager.cost_tables is not None
    draft_tbl, verify_tbl = manager.cost_tables
    assert draft_tbl[1] == pytest.approx(1.2)
    assert draft_tbl[16] == pytest.approx(2.2)
    assert verify_tbl[1] == pytest.approx(5.2)
    assert verify_tbl[96] == pytest.approx(15.4)

    # 2. 2D KV calibration: 3 DP ranks, rank 2 has a huge noisy beta spike.
    per_rank_kv_points = [
        [(64, 0.0, 0.0), (512, 0.0, 0.0), (4096, 1.0, 0.002), (16384, 3.0, 0.006)],
        [(64, 0.0, 0.0), (512, 0.0, 0.0), (4096, 1.2, 0.003), (16384, 3.4, 0.008)],
        [(64, 0.0, 0.0), (512, 0.0, 0.0), (4096, 8.0, 0.090), (16384, 25.0, 0.250)],
    ]
    monkeypatch.setattr(
        adaptive_module,
        "_all_gather_dp_object",
        lambda _obj: per_rank_kv_points,
    )
    manager.num_speculative_steps = 5
    manager._profile_context_len = 512
    probes = [
        {"num_tokens": 16, "num_reqs_override": 16, "context_len": 512},
        {"num_tokens": 96, "num_reqs_override": 16, "context_len": 512},
        {"num_tokens": 16, "num_reqs_override": 16, "context_len": 16384},
        {"num_tokens": 96, "num_reqs_override": 16, "context_len": 16384},
    ]
    samples = [
        StepTimingSample(10.0, 1.0, 16, 16, True),
        StepTimingSample(12.0, 1.0, 96, 16, True),
        StepTimingSample(35.0, 1.0, 16, 16, True),
        StepTimingSample(55.0, 1.0, 96, 16, True),
    ]
    manager.set_kv_cost_calibration(probes, samples)
    assert manager._kv_cost_points == (
        (64, 0.0, 0.0),
        (512, 0.0, 0.0),
        (4096, 1.2, 0.003),
        (16384, 3.4, 0.008),
    )


def test_online_sunk_overhead_ema_lifts_budget_and_ignores_gaps(monkeypatch):
    """Online sunk-overhead EMA lifts draft budget under real step overhead and filters gaps/prefills."""
    num_reqs = 16
    # Survival probabilities per request: step 0 = 0.85, step 1 = 0.425 (0.85*0.5),
    # step 2 = 0.255 (0.425*0.6).
    confidences = np.tile(np.array([[0.85, 0.5, 0.6]], dtype=np.float32), (num_reqs, 1))
    # Pure-GPU verify curve: base=10ms, linear slope=0.5ms/token.
    # At sunk=0: B=16, b=0 -> 16/18=0.889 tok/ms; b=16 -> 29.6/26=1.138 tok/ms
    # (marginal 0.85/0.5=1.7 > 1.138); step 1 marginal 0.425/0.5=0.85 < 1.138 -> b=16!
    # At sunk=+30ms: b=16 -> 29.6/56=0.529 tok/ms; step 1 marginal 0.425/0.5=0.85 > 0.529
    # -> admits all 16 step-1 drafts (b=32)!
    verify_cost_ms = 10.0 + 0.5 * np.arange(1024, dtype=np.float64)
    req_ids = [f"r{i}" for i in range(num_reqs)]
    manager = make_manager(
        confidences,
        verify_cost_ms,
        req_id_to_index={rid: i for i, rid in enumerate(req_ids)},
        prefill_len=np.ones(num_reqs, dtype=np.int32),
    )

    clock = [100.0]
    monkeypatch.setattr(adaptive_module.time, "perf_counter", lambda: clock[0])

    num_tokens_per_req = {rid: 4 for rid in req_ids}
    draft_tokens = {rid: [1, 2, 3] for rid in req_ids}

    # First pure-decode step: sunk_offset=0 -> selects only step-0 drafts (b=16).
    manager.get_num_tokens(num_tokens_per_req, draft_tokens)
    assert manager._batch_budget is not None
    assert manager._batch_budget[2] == 16
    assert manager._online_sunk_ms == 0.0

    # Feed 25 consecutive pure-decode steps taking 65ms wall-clock each (~31-39ms sunk).
    for _ in range(25):
        clock[0] += 0.065
        manager.get_num_tokens(num_tokens_per_req, draft_tokens)

    assert 15.0 < manager._online_sunk_ms <= 45.0
    assert manager._batch_budget[2] == 32

    # Idle gap (> 250ms) must be ignored and leave EMA untouched.
    ema_before_gap = manager._online_sunk_ms
    clock[0] += 1.0
    manager.get_num_tokens(num_tokens_per_req, draft_tokens)
    assert manager._online_sunk_ms == pytest.approx(ema_before_gap)

    # Co-scheduled prefill step clears _prev_decode_step_ts so prefill time
    # does not leak into the decode sunk-overhead EMA.
    manager.req_states.prefill_len.np[0] = 500
    clock[0] += 0.050
    prefill_tokens = {**num_tokens_per_req, "r0": 128}
    prefill_drafts = {rid: [1, 2, 3] for rid in req_ids[1:]}
    manager.get_num_tokens(prefill_tokens, prefill_drafts)
    assert manager._prev_decode_step_ts is None
    ema_after_prefill = manager._online_sunk_ms
    manager.req_states.prefill_len.np[0] = 1
    clock[0] += 0.180  # slow prefill step elapsed time
    manager.get_num_tokens(num_tokens_per_req, draft_tokens)
    assert manager._online_sunk_ms == pytest.approx(ema_after_prefill)


