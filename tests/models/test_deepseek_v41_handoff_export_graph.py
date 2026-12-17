# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The encoder-only P exports each window's boundary state through persistent
buffers when CUDA graphs are on: a graph captured on the dummy inputs replays
the export on the step's rows, which plain per-step tensors cannot give it."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.config import CUDAGraphMode
from vllm.models.common import dsv41_handoff
from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")

DEVICE = torch.device("cuda")
HC, HIDDEN = 2, 3
LAYOUT = SimpleNamespace(window=4, swa_block_tokens=2, hc_mult=HC, hidden_size=HIDDEN)
GRAPH_SIZES = [1, 2, 4, 8, 16]


def _state(monkeypatch, cudagraph_mode=CUDAGraphMode.FULL_AND_PIECEWISE, pool=True):
    cfg = MagicMock()
    cfg.is_dsv41_encoder_only_prefill = True
    cfg.is_dsv41_handoff_consumer = False
    cfg.model_config.enable_prompt_embeds = False
    cfg.model_config.uses_mrope = False
    cfg.model_config.is_multimodal_model = False
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.scheduler_config.max_num_seqs = 8
    cfg.scheduler_config.max_num_batched_tokens = 64
    graphs = cudagraph_mode != CUDAGraphMode.NONE
    cfg.compilation_config.cudagraph_mode = cudagraph_mode
    cfg.compilation_config.cudagraph_capture_sizes = GRAPH_SIZES if graphs else []
    cfg.compilation_config.max_cudagraph_capture_size = 16 if graphs else 0
    monkeypatch.setattr(dsv41_handoff, "set_layout_provider", lambda provider: None)
    fake_pool = SimpleNamespace(layout=LAYOUT) if pool else None
    monkeypatch.setattr(dsv41_handoff, "get_pool", lambda: fake_pool)
    model = SimpleNamespace(
        token_lookback_depth=0,
        layers=[],
        encoder_only_boundary_layer=1,
        decoder_replay_layers=None,
    )
    state = DeepseekV41ModelState(cfg, model, None, DEVICE)
    monkeypatch.setattr(state, "_ensure_handoff_layout", lambda: LAYOUT)
    return state


def _batch(query_lens, seq_lens, idx_mapping, num_tokens_after_padding):
    return SimpleNamespace(
        num_reqs=len(query_lens),
        query_start_loc_np=np.array([0, *np.cumsum(query_lens)], dtype=np.int32),
        seq_lens_cpu_upper_bound=torch.tensor(seq_lens, dtype=torch.int32),
        idx_mapping_np=np.array(idx_mapping, dtype=np.int64),
        num_tokens_after_padding=num_tokens_after_padding,
    )


def _two_requests(state, num_tokens_after_padding):
    """Request 3 runs prompt tokens 5-8 of 10 (window 6-9: rows 1-3), request 5
    runs all 6 of its prompt (window 2-5: rows 6-9, the window's end)."""
    state._handoff_slots[3], state._handoff_num_prompt[3] = 0, 10
    state._handoff_slots[5], state._handoff_num_prompt[5] = 1, 6
    return _batch([4, 6], [9, 6], [3, 5], num_tokens_after_padding)


EXPECTED_ENTRIES = [(3, 0, 0, 3, False), (5, 1, 0, 4, True)]
EXPECTED_ROWS = [1, 2, 3, 6, 7, 8, 9]


def test_graph_replay_exports_the_steps_rows(monkeypatch):
    state = _state(monkeypatch)
    # Capture as the runner does: the model's export on the dummy inputs.
    rows, stream_out, pre_mix_out = state.prepare_dummy_inputs(2, 16)[
        "dsv41_handoff_export"
    ]
    stream = torch.zeros(16, HC, HIDDEN, dtype=torch.bfloat16, device=DEVICE)
    pre_mix = torch.zeros(16, HC, dtype=torch.float32, device=DEVICE)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        torch.index_select(stream, 0, rows, out=stream_out)
        torch.index_select(pre_mix, 0, rows, out=pre_mix_out)

    model_inputs: dict = {}
    state._prepare_handoff_export(_two_requests(state, 16), model_inputs)
    export = model_inputs["dsv41_handoff_export"]
    assert [t.data_ptr() for t in export] == [
        t.data_ptr() for t in (rows, stream_out, pre_mix_out)
    ]
    stream.copy_(torch.randn_like(stream))
    pre_mix.copy_(torch.randn_like(pre_mix))
    graph.replay()
    torch.cuda.synchronize()

    entries, plan_stream, plan_pre_mix = state._handoff_export_plan
    assert entries == EXPECTED_ENTRIES
    expected = torch.tensor(EXPECTED_ROWS, device=DEVICE)
    n = len(EXPECTED_ROWS)
    torch.testing.assert_close(plan_stream[:n], stream[expected], rtol=0, atol=0)
    torch.testing.assert_close(plan_pre_mix[:n], pre_mix[expected], rtol=0, atol=0)
    # Padding rows read row 0.
    assert torch.equal(plan_stream[n:], stream[0].expand(16 - n, HC, HIDDEN))


def test_every_graph_sized_step_refills_the_rows(monkeypatch):
    state = _state(monkeypatch)
    state._prepare_handoff_export(_two_requests(state, 16), {})
    # The next step has no window rows: a replay must not read stale ones.
    state._handoff_slots[:] = -1
    model_inputs: dict = {}
    state._prepare_handoff_export(_batch([3], [3], [3], 8), model_inputs)
    torch.cuda.synchronize()
    assert state._handoff_export_plan is None
    rows = model_inputs["dsv41_handoff_export"][0]
    assert rows.numel() == 8 and not rows.any()


def test_steps_wider_than_every_graph_use_their_own_tensors(monkeypatch):
    state = _state(monkeypatch)
    model_inputs: dict = {}
    state._prepare_handoff_export(_two_requests(state, 32), model_inputs)
    rows, stream_out, pre_mix_out = model_inputs["dsv41_handoff_export"]
    assert rows.tolist() == EXPECTED_ROWS
    assert stream_out.shape == (len(EXPECTED_ROWS), HC, HIDDEN)
    assert pre_mix_out.shape == (len(EXPECTED_ROWS), HC)
    persistent = state._export_rows
    assert persistent is None or rows.data_ptr() != persistent.data_ptr()
    assert state._handoff_export_plan[0] == EXPECTED_ENTRIES


@pytest.mark.parametrize(
    "cudagraph_mode,pool",
    [(CUDAGraphMode.NONE, True), (CUDAGraphMode.FULL_AND_PIECEWISE, False)],
    ids=["eager", "before-pool"],
)
def test_no_persistent_buffers_without_graphs_or_pool(
    monkeypatch, cudagraph_mode, pool
):
    state = _state(monkeypatch, cudagraph_mode, pool=pool)
    assert "dsv41_handoff_export" not in state.prepare_dummy_inputs(2, 16)
    assert state._export_rows is None
    if pool:
        model_inputs: dict = {}
        state._prepare_handoff_export(_two_requests(state, 16), model_inputs)
        assert model_inputs["dsv41_handoff_export"][0].tolist() == EXPECTED_ROWS
        assert state._handoff_export_plan[0] == EXPECTED_ENTRIES


def test_dummy_and_empty_exports_zero_on_device_without_uva_staging(monkeypatch):
    """Dummy batches and non-window chunks must zero row_ids on device without
    touching the UvaBufferPool, and dummy batches must not match slot 0."""
    state = _state(monkeypatch)
    # Seed non-zero export rows from a real step and keep a live slot at index 0.
    state._prepare_handoff_export(_two_requests(state, 16), {})
    state._handoff_slots[0], state._handoff_num_prompt[0] = 2, 4

    def _forbid_uva(*args, **kwargs):
        raise AssertionError("UvaBufferPool should not be touched without entries")

    monkeypatch.setattr(state._export_rows_staging, "copy_to_gpu", _forbid_uva)

    # Dummy batch (has_prefill=False, idx_mapping=[0]) must ignore slot 0 and
    # zero row_ids[0] on device without touching UVA staging.
    dummy_batch = _batch([1], [1], [0], 1)
    dummy_batch.has_prefill = False
    dummy_batch.is_prefilling_np = np.array([False], dtype=np.bool_)
    dummy_inputs: dict = {}
    state._prepare_handoff_export(dummy_batch, dummy_inputs)
    torch.cuda.synchronize()
    assert state._handoff_export_plan is None
    assert dummy_inputs["dsv41_handoff_export"][0].tolist() == [0]

    # Real batch with no active handoff slots also zeroes on device.
    state._handoff_slots[:] = -1
    empty_inputs: dict = {}
    state._prepare_handoff_export(_batch([3], [3], [3], 8), empty_inputs)
    torch.cuda.synchronize()
    assert state._handoff_export_plan is None
    rows = empty_inputs["dsv41_handoff_export"][0]
    assert rows.numel() == 8 and not rows.any()
