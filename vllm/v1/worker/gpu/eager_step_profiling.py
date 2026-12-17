# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Memory profile of the largest eager steps, taken before the KV cache is sized.

``profile_run`` measures the forward pass without attention, since no KV cache
exists yet, and samples one logits row per request. Serving steps beyond the
CUDA graph sizes run eagerly and need more: attention allocates its outputs and
the indexer's buffers, and spec decoding verifies ``decode_query_len`` logits
rows per request. The KV cache then claims the device up to the smaller peak,
and once it fills, the largest eager steps die with CUDA OOM.

``profile_eager_step_memory`` runs those steps with attention against a minimal
KV cache (the one CUDA graph memory estimation bootstraps) and reports the
device memory they need above persistent memory, so the KV cache leaves it free:

- the largest uniform decode step, ``max_num_seqs`` requests (capped by the
  token budget) of ``decode_query_len`` tokens, its draft proposal, and its
  sampling of every query row;
- the largest step of short prefills, ``max_num_batched_tokens`` tokens, the
  shape adaptive verification times after the KV cache is allocated.

Each request has ``PROFILE_CONTEXT_LEN`` tokens of context, so attention selects
and reads full-sized sets. Memory left allocated by the runs (workspaces grown
for these shapes) is reported too: it would otherwise first be allocated after
the KV cache took the device.
"""

import contextlib
import gc
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import torch

import vllm.envs as envs
from vllm.config import set_current_vllm_config
from vllm.platforms import current_platform
from vllm.sampling_params import SamplingParams
from vllm.v1.worker.gpu.cudagraph_utils import (
    _init_minimal_kv_cache_for_profiling,
    _teardown_profiling_state,
)
from vllm.v1.worker.gpu.input_batch import InputBatch

if TYPE_CHECKING:
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

# Context of every dummy request: past the sparse top-k and the sliding windows,
# as on long requests. Adaptive verification may time its steps with more.
PROFILE_CONTEXT_LEN = 8192


@dataclass(frozen=True)
class EagerStepProfile:
    """Device memory (bytes) of the largest eager steps."""

    # Peak above persistent memory of the largest uniform decode step,
    # verification sampling included; 0 where the engine never decodes.
    decode_transient: int
    # Peak above persistent memory of the max_num_batched_tokens step.
    mixed_transient: int
    # Device memory the runs left allocated.
    persistent: int

    @property
    def transient(self) -> int:
        return max(self.decode_transient, self.mixed_transient)


def profile_eager_step_memory(runner: "GPUModelRunner") -> EagerStepProfile | None:
    """Profile the largest eager steps; None where they are not profiled."""
    # Reservation stats are the CUDA caching allocator's.
    if not current_platform.is_cuda() or runner.is_pooling_model:
        return None

    device = runner.device
    context_len = max(
        PROFILE_CONTEXT_LEN, envs.VLLM_ADAPTIVE_VERIFICATION_PROFILE_CONTEXT_LEN
    )
    gc.collect()
    torch.accelerator.empty_cache()
    free_before = torch.accelerator.get_memory_info(device)[0]
    decode_transient = mixed_transient = 0
    try:
        with set_current_vllm_config(runner.vllm_config):
            _init_minimal_kv_cache_for_profiling(runner)
            with _full_drafts(runner):
                if not getattr(runner, "is_dsv41_encoder_only_prefill", False):
                    decode_transient = measure_transient(
                        device, lambda: _run_decode_step(runner, context_len)
                    )
                mixed_transient = measure_transient(
                    device,
                    lambda: runner._dummy_run(
                        runner.max_num_tokens,
                        context_len=context_len,
                        is_profile=True,
                    ),
                )
    finally:
        _teardown_profiling_state(runner)
    free_after = torch.accelerator.get_memory_info(device)[0]
    return EagerStepProfile(
        decode_transient=decode_transient,
        mixed_transient=mixed_transient,
        persistent=max(free_before - free_after, 0),
    )


def measure_transient(device: torch.device, run: Callable[[], object]) -> int:
    """Peak allocator reservation during ``run`` above what stays reserved after.

    Reservations rather than allocations: a private pool (the indexer logits
    pool) keeps its block reserved across the run, so what it serves adds
    nothing, while every allocation that needs new device memory counts. The
    cache is emptied first, so cached blocks hide nothing the run needs."""
    torch.accelerator.synchronize()
    gc.collect()
    torch.accelerator.empty_cache()
    torch.accelerator.reset_peak_memory_stats(device)
    run()
    torch.accelerator.synchronize()
    peak = torch.accelerator.memory_stats(device).get("reserved_bytes.all.peak", 0)
    gc.collect()
    torch.accelerator.empty_cache()
    after = torch.accelerator.memory_stats(device).get("reserved_bytes.all.current", 0)
    return max(peak - after, 0)


@contextlib.contextmanager
def _full_drafts(runner: "GPUModelRunner") -> Iterator[None]:
    """Run steps with every draft verified: adaptive verification would verify
    fewer. Warmup turns it off the same way."""
    adaptive_verification = runner.adaptive_verification
    rejection_sampler = runner.rejection_sampler
    adaptive_sampling = (
        rejection_sampler is not None and rejection_sampler.enable_adaptive_verification
    )
    runner.adaptive_verification = None
    if adaptive_sampling:
        assert rejection_sampler is not None
        rejection_sampler.enable_adaptive_verification = False
    try:
        yield
    finally:
        runner.adaptive_verification = adaptive_verification
        if adaptive_sampling:
            assert rejection_sampler is not None
            rejection_sampler.enable_adaptive_verification = True


def _run_decode_step(runner: "GPUModelRunner", context_len: int) -> None:
    """The largest uniform decode step: forward and draft proposal, then the
    sampling of its logits rows."""
    query_len = runner.decode_query_len
    num_reqs = min(runner.max_num_reqs, runner.max_num_tokens // query_len)
    hidden_states, _ = runner._dummy_run(
        num_reqs * query_len,
        uniform_decode=True,
        context_len=context_len,
        is_profile=True,
    )
    if (
        hidden_states is None
        or runner.sampler is None
        or getattr(runner, "pooling_runner", None) is not None
    ):
        return
    # The sampling parameters _dummy_sampler_run profiles: the fp32 logits
    # pipeline with every per-request feature on.
    warmup_params = SamplingParams.for_sampler_warmup()
    for req_idx in range(num_reqs):
        runner.sampler.add_request(req_idx, warmup_params)
    runner.sampler.apply_staged_writes()
    runner.sample(hidden_states, verify_batch(runner, num_reqs, query_len), None)


def verify_batch(runner: "GPUModelRunner", num_reqs: int, query_len: int) -> InputBatch:
    """A dummy uniform decode batch that samples every query row, as spec decode
    verification does: ``query_len - 1`` drafts and the bonus token per request."""
    batch = InputBatch.make_dummy(num_reqs, num_reqs * query_len, runner.input_buffers)
    if query_len == 1:
        return batch
    device = batch.idx_mapping.device
    num_logits = num_reqs * query_len
    cu_num_logits_np = np.arange(0, num_logits + 1, query_len, dtype=np.int32)
    return replace(
        batch,
        num_draft_tokens=num_reqs * (query_len - 1),
        num_draft_tokens_per_req=np.full(num_reqs, query_len - 1, dtype=np.int32),
        logits_indices=torch.arange(
            num_logits, dtype=batch.logits_indices.dtype, device=device
        ),
        cu_num_logits=torch.from_numpy(cu_num_logits_np).to(device),
        cu_num_logits_np=cu_num_logits_np,
        expanded_idx_mapping=batch.idx_mapping.repeat_interleave(query_len),
        expanded_local_pos=torch.arange(
            query_len, dtype=batch.expanded_local_pos.dtype, device=device
        ).repeat(num_reqs),
    )
