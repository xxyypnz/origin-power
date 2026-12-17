# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for the eager-step memory profile of GPUModelRunner (V2).

``profile_run`` skips attention, so ``determine_available_memory`` also runs the
largest eager steps against a minimal KV cache and keeps their peak outside the
KV cache. These tests cover, on CPU, the steps that run, the reservation-based
measurement (with a fake allocator), the dummy verification batch, and how the
worker folds the result into its memory accounting.
"""

import contextlib
import logging
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

from vllm.v1.worker import gpu_worker
from vllm.v1.worker.gpu import eager_step_profiling as esp

GiB = 1 << 30
MiB = 1 << 20


class _FakeAllocator:
    """Reservation bookkeeping of a caching allocator: blocks stay reserved
    after they are freed until empty_cache(); live memory never is released."""

    def __init__(self, free: int) -> None:
        self.live = 0
        self.cached = 0
        self.peak = 0
        self.free = free

    @property
    def reserved(self) -> int:
        return self.live + self.cached

    def transient(self, nbytes: int) -> None:
        """Allocate and free ``nbytes``: it stays cached."""
        if self.cached < nbytes:
            self.free -= nbytes - self.cached
            self.cached = nbytes
        self.peak = max(self.peak, self.reserved)

    def persistent(self, nbytes: int) -> None:
        self.live += nbytes
        self.free -= nbytes
        self.peak = max(self.peak, self.reserved)

    def install(self, monkeypatch) -> None:
        accel = esp.torch.accelerator

        def empty_cache() -> None:
            self.free += self.cached
            self.cached = 0

        def reset_peak(device=None) -> None:
            self.peak = self.reserved

        def memory_stats(device=None) -> dict[str, int]:
            return {
                "reserved_bytes.all.current": self.reserved,
                "reserved_bytes.all.peak": self.peak,
            }

        monkeypatch.setattr(accel, "empty_cache", empty_cache)
        monkeypatch.setattr(accel, "synchronize", lambda *a, **k: None)
        monkeypatch.setattr(accel, "reset_peak_memory_stats", reset_peak)
        monkeypatch.setattr(accel, "memory_stats", memory_stats)
        monkeypatch.setattr(
            accel, "get_memory_info", lambda device=None: (self.free, 80 * GiB)
        )


class _FakeSampler:
    def __init__(self, log: list) -> None:
        self.log = log
        self.added: list[int] = []

    def add_request(self, req_idx: int, params) -> None:
        self.added.append(req_idx)

    def apply_staged_writes(self) -> None:
        self.log.append(("staged", len(self.added)))


def _make_runner(
    alloc: _FakeAllocator,
    *,
    decode_query_len: int = 6,
    max_num_reqs: int = 256,
    max_num_tokens: int = 4096,
    encoder_only: bool = False,
    decode_bytes: int = 2 * GiB,
    sample_bytes: int = 3 * GiB,
    mixed_bytes: int = 1 * GiB,
    mixed_workspace_bytes: int = 256 * MiB,
    fail_mixed: bool = False,
) -> Any:
    log: list = []
    rejection_sampler = SimpleNamespace(enable_adaptive_verification=True)
    adaptive_verification = object()
    runner: Any = SimpleNamespace(
        device=torch.device("cpu"),
        is_pooling_model=False,
        is_dsv41_encoder_only_prefill=encoder_only,
        decode_query_len=decode_query_len,
        max_num_reqs=max_num_reqs,
        max_num_tokens=max_num_tokens,
        vllm_config=SimpleNamespace(),
        rejection_sampler=rejection_sampler,
        adaptive_verification=adaptive_verification,
        pooling_runner=None,
        log=log,
    )
    runner.sampler = _FakeSampler(log)

    def _dummy_run(num_tokens, *, uniform_decode=False, context_len=0, **kwargs):
        # Drafts are verified in full while profiling.
        assert runner.adaptive_verification is None
        assert not rejection_sampler.enable_adaptive_verification
        log.append(("dummy_run", num_tokens, uniform_decode, context_len, kwargs))
        if uniform_decode:
            alloc.transient(decode_bytes)
        else:
            if fail_mixed:
                raise RuntimeError("mixed step failed")
            alloc.persistent(mixed_workspace_bytes)
            alloc.transient(mixed_bytes)
        return torch.zeros(num_tokens, 1), None

    def sample(hidden_states, input_batch, grammar_output):
        log.append(("sample", hidden_states.shape[0], input_batch))
        alloc.transient(sample_bytes)

    runner._dummy_run = _dummy_run
    runner.sample = sample
    return runner


@pytest.fixture
def profiling_env(monkeypatch):
    @contextlib.contextmanager
    def _no_config(_cfg):
        yield

    alloc = _FakeAllocator(free=40 * GiB)
    alloc.install(monkeypatch)
    monkeypatch.setattr(esp, "current_platform", SimpleNamespace(is_cuda=lambda: True))
    monkeypatch.setattr(esp, "set_current_vllm_config", _no_config)
    monkeypatch.setattr(
        esp,
        "_init_minimal_kv_cache_for_profiling",
        lambda r: (r.log.append("init"), alloc.persistent(64 * MiB)),
    )

    def _teardown(r):
        r.log.append("teardown")
        alloc.live -= 64 * MiB
        alloc.free += 64 * MiB

    monkeypatch.setattr(esp, "_teardown_profiling_state", _teardown)
    monkeypatch.setattr(
        esp, "verify_batch", lambda r, n, q: SimpleNamespace(num_reqs=n, query_len=q)
    )
    return alloc


def test_profiles_largest_decode_and_mixed_steps(profiling_env):
    runner = _make_runner(profiling_env)

    profile = esp.profile_eager_step_memory(runner)

    steps = [e for e in runner.log if isinstance(e, tuple) and e[0] == "dummy_run"]
    # 256 requests of 6 tokens fit the 4096-token budget; then the full budget.
    assert [s[1:4] for s in steps] == [(1536, True, 8192), (4096, False, 8192)]
    assert all(s[4] == {"is_profile": True} for s in steps)
    sample = next(e for e in runner.log if isinstance(e, tuple) and e[0] == "sample")
    # Every query row of the decode step is sampled.
    assert sample[1] == 1536
    assert (sample[2].num_reqs, sample[2].query_len) == (256, 6)
    assert runner.sampler.added == list(range(256))
    assert runner.log[0] == "init" and runner.log[-1] == "teardown"

    # The decode step's peak is its sampling; the mixed step's workspace stays.
    assert profile == esp.EagerStepProfile(
        decode_transient=3 * GiB, mixed_transient=1 * GiB, persistent=256 * MiB
    )
    assert profile.transient == 3 * GiB
    # Adaptive verification is restored for capture and serving.
    assert runner.adaptive_verification is not None
    assert runner.rejection_sampler.enable_adaptive_verification


def test_decode_step_capped_by_token_budget(profiling_env):
    runner = _make_runner(profiling_env, max_num_reqs=1024, max_num_tokens=2048)

    esp.profile_eager_step_memory(runner)

    decode = next(e for e in runner.log if isinstance(e, tuple) and e[2] is True)
    # 2048 // 6 = 341 requests: the largest uniform decode step the budget allows.
    assert decode[1] == 341 * 6


def test_encoder_only_prefill_profiles_no_decode_step(profiling_env):
    runner = _make_runner(profiling_env, encoder_only=True)

    profile = esp.profile_eager_step_memory(runner)

    assert [
        e[2] for e in runner.log if isinstance(e, tuple) and e[0] == "dummy_run"
    ] == [False]
    assert not any(isinstance(e, tuple) and e[0] == "sample" for e in runner.log)
    assert profile is not None and profile.decode_transient == 0


def test_teardown_and_restore_when_a_step_fails(profiling_env):
    runner = _make_runner(profiling_env, fail_mixed=True)

    with pytest.raises(RuntimeError, match="mixed step failed"):
        esp.profile_eager_step_memory(runner)

    assert runner.log[-1] == "teardown"
    assert runner.adaptive_verification is not None
    assert runner.rejection_sampler.enable_adaptive_verification


def test_skipped_off_cuda(monkeypatch):
    monkeypatch.setattr(esp, "current_platform", SimpleNamespace(is_cuda=lambda: False))
    runner = SimpleNamespace(is_pooling_model=False)

    assert esp.profile_eager_step_memory(runner) is None


def test_measure_transient_counts_new_reservations_only(monkeypatch):
    alloc = _FakeAllocator(free=10 * GiB)
    alloc.install(monkeypatch)
    alloc.transient(512 * MiB)  # cached before the run: not the run's need

    def run():
        alloc.persistent(100 * MiB)
        alloc.transient(300 * MiB)

    # The cache is emptied first, so the 300 MiB is newly reserved; the 100 MiB
    # stays allocated and is not transient.
    assert esp.measure_transient(torch.device("cpu"), run) == 300 * MiB


def _input_buffers(max_num_reqs: int, max_num_tokens: int) -> Any:
    return SimpleNamespace(
        device=torch.device("cpu"),
        seq_lens=torch.zeros(max_num_reqs, dtype=torch.int32),
        query_start_loc=torch.zeros(max_num_reqs + 1, dtype=torch.int32),
        input_ids=torch.zeros(max_num_tokens, dtype=torch.int32),
        positions=torch.zeros(max_num_tokens, dtype=torch.int64),
        is_padding=torch.zeros(max_num_tokens, dtype=torch.bool),
    )


def test_verify_batch_samples_every_query_row():
    runner = SimpleNamespace(input_buffers=_input_buffers(8, 64))

    batch = esp.verify_batch(runner, num_reqs=4, query_len=3)

    assert batch.num_reqs == 4 and batch.num_tokens == 12
    assert batch.num_draft_tokens == 8
    np.testing.assert_array_equal(batch.num_draft_tokens_per_req, [2, 2, 2, 2])
    assert batch.logits_indices.tolist() == list(range(12))
    assert batch.cu_num_logits.tolist() == [0, 3, 6, 9, 12]
    np.testing.assert_array_equal(batch.cu_num_logits_np, [0, 3, 6, 9, 12])
    assert batch.expanded_idx_mapping.tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3]
    assert batch.expanded_local_pos.tolist() == [0, 1, 2] * 4
    assert batch.query_start_loc.tolist() == [0, 3, 6, 9, 12]
    assert batch.cu_num_logits.dtype == torch.int32
    assert batch.expanded_local_pos.dtype == torch.int32


def test_verify_batch_without_drafts_is_the_plain_dummy():
    runner = SimpleNamespace(input_buffers=_input_buffers(8, 64))

    batch = esp.verify_batch(runner, num_reqs=5, query_len=1)

    assert batch.num_draft_tokens == 0
    assert batch.logits_indices.tolist() == list(range(5))


def _profile_result(consumed: int, headroom: int) -> Any:
    return SimpleNamespace(
        total_consumed=consumed,
        transient_peak_headroom=headroom,
        non_kv_cache_memory=consumed + headroom,
    )


def test_worker_reserves_the_larger_peak_and_the_runs_leftovers():
    result = _profile_result(consumed=45 * GiB, headroom=1 * GiB)
    eager = esp.EagerStepProfile(
        decode_transient=3 * GiB, mixed_transient=2 * GiB, persistent=256 * MiB
    )

    gpu_worker.apply_eager_step_profile(result, eager)

    assert result.total_consumed == 45 * GiB + 256 * MiB
    assert result.transient_peak_headroom == 3 * GiB
    assert result.non_kv_cache_memory == 48 * GiB + 256 * MiB


def test_worker_keeps_a_larger_forward_peak():
    result = _profile_result(consumed=45 * GiB, headroom=4 * GiB)
    eager = esp.EagerStepProfile(
        decode_transient=3 * GiB, mixed_transient=2 * GiB, persistent=0
    )

    assert gpu_worker.apply_eager_step_profile(result, eager) == 0

    assert result.transient_peak_headroom == 4 * GiB
    assert result.non_kv_cache_memory == 49 * GiB


def test_worker_reports_only_the_transient_as_releasable():
    result = _profile_result(consumed=45 * GiB, headroom=1 * GiB)
    eager = esp.EagerStepProfile(
        decode_transient=3 * GiB, mixed_transient=2 * GiB, persistent=256 * MiB
    )

    assert gpu_worker.apply_eager_step_profile(result, eager) == 2 * GiB


def _worker_with_reservation(reserved: int, budget: int) -> Any:
    worker = object.__new__(gpu_worker.Worker)
    worker._eager_step_reservation = reserved
    worker.available_kv_cache_memory_bytes = budget
    worker.peak_activation_memory = 9 * GiB
    worker.init_snapshot = SimpleNamespace(total_memory=80 * GiB, free_memory=77 * GiB)
    worker.cache_config = SimpleNamespace(resolved_gpu_memory_utilization=0.9)
    worker.model_config = SimpleNamespace(multimodal_config=None)
    worker.parallel_config = SimpleNamespace()
    return worker


def test_worker_gives_the_reservation_back_once():
    worker = _worker_with_reservation(reserved=4 * GiB, budget=-1 * GiB)

    assert worker.release_eager_step_reservation() == 3 * GiB
    assert worker.available_kv_cache_memory_bytes == 3 * GiB
    assert worker.peak_activation_memory == 5 * GiB

    assert worker.release_eager_step_reservation() is None
    assert worker.available_kv_cache_memory_bytes == 3 * GiB


def test_worker_without_a_reservation_has_nothing_to_give_back():
    worker = _worker_with_reservation(reserved=0, budget=2 * GiB)

    assert worker.release_eager_step_reservation() is None
    assert worker.available_kv_cache_memory_bytes == 2 * GiB
    assert worker.peak_activation_memory == 9 * GiB


def test_worker_suggests_a_utilization_within_free_memory(caplog_vllm):
    worker = _worker_with_reservation(reserved=8 * GiB, budget=-1 * GiB)

    with caplog_vllm.at_level(logging.WARNING, logger="vllm"):
        worker.release_eager_step_reservation()

    # 0.9 + 8/80 would ask for more than the 77/80 the device has free.
    assert "from 0.9000 to about 0.9625" in caplog_vllm.text
