# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from vllm.v1.worker.gpu.model_runner import (
    GPUModelRunner,
    _drain_dummy_steps,
    _pace_dummy_step,
    _record_dummy_step,
)

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


class _FakeEvent:
    def __init__(self, name: str, log: list[str]) -> None:
        self.name = name
        self.log = log

    def record(self, stream=None) -> None:
        self.log.append(f"record:{self.name}")

    def synchronize(self) -> None:
        self.log.append(f"sync:{self.name}")


def _make_stub(depth: int, log: list[str]) -> SimpleNamespace:
    return SimpleNamespace(
        _dummy_step_events=[_FakeEvent(f"e{i}", log) for i in range(depth)],
        _dummy_step_event_idx=0,
        _pending_dummy_steps=0,
        main_stream="main",
    )


def test_dummy_step_ring_paces_burst_and_drains_latest_on_real_step():
    """A burst of dummy steps must pace at UvaBufferPool depth, and the next
    real step must retire the most recent dummy event regardless of phase."""
    log: list[str] = []
    stub = _make_stub(depth=2, log=log)

    # First two dummy steps fill the ring without syncing.
    _pace_dummy_step(stub)
    _record_dummy_step(stub)
    _pace_dummy_step(stub)
    _record_dummy_step(stub)
    assert log == ["record:e0", "record:e1"]
    assert stub._pending_dummy_steps == 2

    # Subsequent dummy steps wait on the oldest slot before reusing it.
    _pace_dummy_step(stub)
    _record_dummy_step(stub)
    _pace_dummy_step(stub)
    _record_dummy_step(stub)
    _pace_dummy_step(stub)
    _record_dummy_step(stub)
    assert log == [
        "record:e0",
        "record:e1",
        "sync:e0",
        "record:e0",
        "sync:e1",
        "record:e1",
        "sync:e0",
        "record:e0",
    ]
    assert stub._pending_dummy_steps == 2

    # Transitioning to a real step retires the most recently recorded event
    # (e0) and clears pending count so subsequent real steps do zero work.
    _drain_dummy_steps(stub)
    assert log[-1] == "sync:e0"
    assert stub._pending_dummy_steps == 0

    before = len(log)
    _drain_dummy_steps(stub)
    assert len(log) == before


def test_dummy_run_wires_pacing_and_recording():
    log: list[str] = []
    stub = _make_stub(depth=2, log=log)
    stub.max_num_reqs = 4
    stub.max_num_tokens = 16
    stub.decode_query_len = 1
    stub.speculator = None
    stub.speculative_config = None
    stub.kv_connector = SimpleNamespace(set_disabled=lambda disabled: None)
    stub.is_first_pp_rank = True
    stub.is_last_pp_rank = True
    stub.lora_config = None
    stub.maybe_dummy_run_with_lora = lambda *a, **k: nullcontext()
    stub.step_timing = SimpleNamespace(forward_end=lambda: None)
    stub.eplb = SimpleNamespace(step=lambda **kw: None)

    def _exec(scheduler_output, **kwargs):
        log.append("exec")
        stub.execute_model_state = SimpleNamespace(
            input_batch=SimpleNamespace(logits_indices=torch.tensor([0])),
            attn_metadata=None,
            slot_mappings_by_layer=None,
            hidden_states=torch.zeros(1, 2),
            aux_hidden_states=None,
            dp_sync_state=None,
        )

    stub.execute_model = _exec

    for _ in range(3):
        GPUModelRunner._dummy_run(stub, num_tokens=1, uniform_decode=True)

    assert log == [
        "exec",
        "record:e0",
        "exec",
        "record:e1",
        "sync:e0",
        "exec",
        "record:e0",
    ]


def test_helpers_noop_on_stubs_without_event_ring():
    bare = SimpleNamespace()
    _pace_dummy_step(bare)
    _record_dummy_step(bare)
    _drain_dummy_steps(bare)
