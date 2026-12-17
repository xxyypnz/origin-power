# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The encoder-only handoff record: layout, window spans and block copies."""

from types import SimpleNamespace

import pytest
import torch

from vllm.models.common import dsv41_handoff as handoff

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]

WINDOW = 128
BLOCK = 32
NUM_BLOCKS = 40
HC, HIDDEN = 4, 16
RING_LAYERS = (2, 8, 14)


def _model(seed: int, boundary: int = 20) -> SimpleNamespace:
    """A DeepseekV4Model stand-in: SWA caches on every layer below the
    boundary, compressor rings on the ratio-2 kv sources."""
    gen = torch.Generator().manual_seed(seed)
    layers = []
    for layer_id in range(boundary + 1):
        swa = SimpleNamespace(
            kv_cache=torch.randint(
                0, 255, (NUM_BLOCKS, BLOCK, 584), dtype=torch.uint8, generator=gen
            ),
            block_size=BLOCK,
            prefix=f"model.layers.{layer_id}.attn.swa_cache",
        )
        compressor = None
        if layer_id in RING_LAYERS:
            compressor = SimpleNamespace(
                state_cache=SimpleNamespace(
                    kv_cache=torch.randn(NUM_BLOCKS, 8, 6, generator=gen),
                    prefix=f"model.layers.{layer_id}.attn.compressor.state_cache",
                )
            )
        layers.append(
            SimpleNamespace(
                attn=SimpleNamespace(swa_cache_layer=swa, compressor=compressor)
            )
        )
    return SimpleNamespace(
        start_layer=0,
        layers=layers,
        hc_mult=HC,
        config=SimpleNamespace(sliding_window=WINDOW, hidden_size=HIDDEN),
    )


def test_layout_covers_the_layers_below_the_boundary():
    layout = handoff.build_layout(_model(0), 20)
    assert layout is not None
    assert layout.swa_layer_ids == tuple(range(20))
    assert layout.ring_layer_ids == RING_LAYERS
    assert layout.max_swa_blocks == WINDOW // BLOCK + 1
    offsets = [
        layout.stream_offset,
        layout.pre_mix_offset,
        layout.swa_offset,
        layout.ring_offset,
        layout.num_bytes,
    ]
    assert offsets == sorted(offsets)
    assert all(offset % 256 == 0 for offset in offsets)
    assert layout.signature == handoff.build_layout(_model(1), 20).signature


def test_unbound_caches_give_no_layout():
    model = _model(0)
    model.layers[3].attn.swa_cache_layer.kv_cache = torch.tensor([])
    assert handoff.build_layout(model, 20) is None


@pytest.mark.parametrize(
    ("num_prompt", "start", "first_block", "num_blocks"),
    [
        (1000, 872, 27, 5),  # window starts mid-block: one block more
        (1024, 896, 28, 4),  # window on a block boundary
        (100, 0, 0, 4),  # shorter than the window: the whole prompt
        (1, 0, 0, 1),
    ],
)
def test_window_span(num_prompt, start, first_block, num_blocks):
    layout = handoff.build_layout(_model(0), 20)
    span = handoff.window_span(num_prompt, layout)
    assert (span.start, span.end) == (start, num_prompt)
    assert (span.first_block, span.num_blocks) == (first_block, num_blocks)
    assert span.length <= WINDOW
    assert span.num_blocks <= layout.max_swa_blocks


def test_blocks_move_from_p_to_d_by_position():
    """P and D hold the window in different blocks; a position's record moves
    to the D block of the same index within the window."""
    layout = handoff.build_layout(_model(0), 20)
    p_model, d_model = _model(1), _model(2)
    span = handoff.window_span(1000, layout)
    p_ids = [
        torch.tensor([3, 9, 1, 7, 12], dtype=torch.int32) + layer for layer in range(20)
    ]
    d_ids = [
        torch.tensor([20, 22, 24, 26, 28], dtype=torch.int32) + layer % 3
        for layer in range(20)
    ]
    p_rings, d_rings = [5, 6, 7], [30, 31, 32]
    record = torch.zeros(layout.num_bytes, dtype=torch.uint8)
    handoff.pack_caches(layout, p_model, 20, record, p_ids, p_rings)
    handoff.unpack_caches(layout, d_model, 20, record, d_ids, d_rings)
    for layer in range(20):
        p_cache = p_model.layers[layer].attn.swa_cache_layer.kv_cache
        d_cache = d_model.layers[layer].attn.swa_cache_layer.kv_cache
        for k in range(span.num_blocks):
            assert torch.equal(
                d_cache[int(d_ids[layer][k])], p_cache[int(p_ids[layer][k])]
            )
    for j, layer in enumerate(RING_LAYERS):
        p_ring = p_model.layers[layer].attn.compressor.state_cache.kv_cache
        d_ring = d_model.layers[layer].attn.compressor.state_cache.kv_cache
        assert torch.equal(d_ring[d_rings[j]], p_ring[p_rings[j]])


def test_boundary_state_round_trips():
    layout = handoff.build_layout(_model(0), 20)
    record = torch.zeros(layout.num_bytes, dtype=torch.uint8)
    stream = torch.randn(WINDOW, HC, HIDDEN).to(torch.bfloat16)
    pre_mix = torch.randn(WINDOW, HC)
    layout.stream(record).copy_(stream)
    layout.pre_mix(record).copy_(pre_mix)
    assert torch.equal(layout.stream(record), stream)
    assert torch.equal(layout.pre_mix(record), pre_mix)


def test_header_names_the_request_and_layout():
    layout = handoff.build_layout(_model(0), 20)
    span = handoff.window_span(1000, layout)
    pool = handoff.HandoffPool(layout, num_slots=3, pin_memory=False)
    assert pool.slot_bytes % 4096 == 0 and pool.slot_bytes >= layout.num_bytes
    record = pool.record(1)
    handoff.write_header(layout, record, span, "cmpl-a")
    assert handoff.check_header(layout, record) == span
    assert handoff.record_matches(layout, record, "cmpl-a")
    # A slot's stale record is not another request's.
    assert not handoff.record_matches(layout, record, "cmpl-b")
    # Nor is one being exported.
    handoff.clear_header(layout, record)
    assert not handoff.record_matches(layout, record, "cmpl-a")

    handoff.write_header(layout, record, span, "cmpl-a")
    other = handoff.build_layout(_model(0, boundary=19), 19)
    with pytest.raises(RuntimeError, match="another layout"):
        handoff.check_header(other, record[: other.num_bytes].clone())
    assert not handoff.record_matches(other, record, "cmpl-a")


def test_pool_slots_and_descriptors():
    layout = handoff.build_layout(_model(0), 20)
    pool = handoff.HandoffPool(layout, num_slots=4, pin_memory=False)
    assert pool.num_bytes == 4 * pool.slot_bytes
    # Slots do not overlap.
    pool.buffer.zero_()
    pool.record(2).fill_(7)
    assert pool.record(2).eq(7).all()
    assert not pool.buffer[[0, 1, 3]].any()
    base, length, device, stride, count = pool.strided_descs()[0].tolist()
    assert (base, length, device, stride, count) == (
        pool.base_address,
        pool.slot_bytes,
        0,
        pool.slot_bytes,
        4,
    )
    assert pool.strided_descs(1 << 20)[0, 0] == 1 << 20


def test_slot_allocator():
    slots = handoff.SlotAllocator(3)
    taken = [slots.allocate() for _ in range(3)]
    assert sorted(taken) == [0, 1, 2]
    assert slots.allocate() is None and slots.num_free == 0
    slots.free(taken[1])
    assert slots.allocate() == taken[1]
    slots.free(taken[0])
    with pytest.raises(AssertionError):
        slots.free(taken[0])


def test_decoder_replay_capture_sizes():
    def config(max_capture: int, sizes: list[int]) -> SimpleNamespace:
        return SimpleNamespace(
            compilation_config=SimpleNamespace(
                decoder_replay_cudagraph_capture_sizes=sizes,
                max_cudagraph_capture_size=max_capture,
            ),
            scheduler_config=SimpleNamespace(max_num_seqs=256),
        )

    # The H100 manifest's D (capture list to 512): four windows a step at most.
    assert handoff.decoder_replay_capture_sizes(config(512, []), 128) == [
        128,
        256,
        384,
        512,
    ]
    # The H200 manifest's D (capture list to 1024).
    assert handoff.decoder_replay_capture_sizes(config(1024, []), 128) == [
        128 * k for k in range(1, 9)
    ]
    # Configured sizes win, sorted and deduplicated.
    assert handoff.decoder_replay_capture_sizes(config(512, [256, 128, 256]), 128) == [
        128,
        256,
    ]
