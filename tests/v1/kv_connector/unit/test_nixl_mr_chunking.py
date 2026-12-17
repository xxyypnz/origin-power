# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for <= 2 GiB NIXL MR chunking (CVE-2026-53133 workaround)."""

import msgspec
import numpy as np
import pytest

from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    _DEFAULT_MAX_MR_BYTES,
    _aligned_chunk_step,
    _get_max_mr_bytes,
    _split_registration_range,
    _split_strided_descs_by_ranges,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlAgentMetadata,
)


def _expand(descs: np.ndarray) -> np.ndarray:
    rows = []
    for addr, blen, dev, stride, count in descs:
        a, l, d, s, c = int(addr), int(blen), int(dev), int(stride), int(count)
        for k in range(c):
            rows.append((a + k * s, l, d))
    return np.array(rows, dtype=np.uint64).reshape(-1, 3)


def test_dsv41_decode_and_prefill_chunking():
    """Exact DeepSeek-V4.1-Flash D (10.64 GiB) and P (18.22 GiB) geometries."""
    block_stride = 69696
    max_mr = _DEFAULT_MAX_MR_BYTES  # 2 GiB

    for base, num_blocks, expected_chunks in [
        (0xAA1E000000, 152706, 5),  # Decode: 9.91 GiB
        (0x20DE0000000, 261451, 9),  # Prefill: 16.97 GiB
    ]:
        total_bytes = num_blocks * block_stride
        end = base + total_bytes
        chunks = _split_registration_range(
            base,
            end,
            [(base, block_stride, block_stride, num_blocks)],
            max_mr,
        )
        assert len(chunks) == expected_chunks
        assert chunks[0][0] == base
        assert chunks[-1][1] == end
        for i, (s, e) in enumerate(chunks):
            assert 0 < e - s <= max_mr
            if i > 0:
                assert s == chunks[i - 1][1]
                # Every interior cut is both block-aligned and 64 KiB aligned.
                assert (s - base) % block_stride == 0
                assert (s - base) % 65536 == 0

        # Split strided descriptor list and verify flat block indexing is exact.
        orig = np.array(
            [[base, block_stride, 0, block_stride, num_blocks]], dtype=np.uint64
        )
        split = _split_strided_descs_by_ranges(orig, chunks)
        assert len(split) == expected_chunks
        assert int(split[:, 4].sum()) == num_blocks

        # Every sub-row lies strictly inside a single registered MR.
        for row in split:
            addr, blen, _, stride, count = [int(x) for x in row]
            row_end = addr + (count - 1) * stride + blen
            assert any(s <= addr and row_end <= e for s, e in chunks)

        # Spot-check boundary block indices match original indexing exactly.
        offsets = np.cumsum(split[:, 4]) - split[:, 4]
        for row_idx, row in enumerate(split):
            start_blk = int(offsets[row_idx])
            addr, blen, _, stride, count = [int(x) for x in row]
            assert addr == base + start_blk * block_stride
            assert (
                addr + (count - 1) * stride
                == base + (start_blk + count - 1) * block_stride
            )


def test_split_with_tail_padding_and_head_sharded_tp():
    """Tail padding (< block_stride) and rank_offset > 0 with block_len < stride."""
    base = 0xAA1E000000
    stride = 69696
    num_blocks = 152706
    tail = 4096
    end = base + num_blocks * stride + tail
    chunks = _split_registration_range(
        base,
        end,
        [(base, stride, stride, num_blocks)],
        _DEFAULT_MAX_MR_BYTES,
    )
    assert chunks[0][0] == base
    assert chunks[-1][1] == end
    assert all(0 < e - s <= _DEFAULT_MAX_MR_BYTES for s, e in chunks)

    # Simulate hetero-TP head-sharded read: rank_offset=16384, block_len=16384.
    orig = np.array([[base + 16384, 16384, 3, stride, num_blocks]], dtype=np.uint64)
    split = _split_strided_descs_by_ranges(orig, chunks)
    assert int(split[:, 4].sum()) == num_blocks
    for row in split:
        addr, blen, dev, st, cnt = [int(x) for x in row]
        assert dev == 3 and blen == 16384 and st == stride
        row_end = addr + (cnt - 1) * st + blen
        assert any(s <= addr and row_end <= e for s, e in chunks)


def test_multi_region_layer_outermost_and_exact_expansion():
    """Layer-outermost: 40 disjoint layers sharing one 10 GiB backing buffer."""
    base = 0x1000000000
    num_layers = 40
    num_blocks = 1024
    block_stride = 262144  # 256 KiB -> 256 MiB/layer -> 10 GiB total
    layer_bytes = num_blocks * block_stride
    end = base + num_layers * layer_bytes
    regions = [
        (base + l * layer_bytes, block_stride, block_stride, num_blocks)
        for l in range(num_layers)
    ]
    chunks = _split_registration_range(base, end, regions, _DEFAULT_MAX_MR_BYTES)
    # 8 layers * 256 MiB = 2 GiB per MR -> exactly 5 MRs.
    assert len(chunks) == 5
    assert all(e - s == _DEFAULT_MAX_MR_BYTES for s, e in chunks)

    orig = np.array(
        [
            [base + l * layer_bytes, block_stride, 0, block_stride, num_blocks]
            for l in range(num_layers)
        ],
        dtype=np.uint64,
    )
    split = _split_strided_descs_by_ranges(orig, chunks)
    # Each layer fits cleanly inside one MR, so no layer row is split.
    assert np.array_equal(split, orig)


def test_small_scale_exact_expansion_matches():
    """Verify full element-by-element expansion equality on small buffer."""
    base = 0x20000000
    stride = 4096
    num_blocks = 100
    max_mr = 128 * 1024  # 128 KiB -> 32 blocks/chunk -> 4 chunks
    chunks = _split_registration_range(
        base, base + num_blocks * stride, [(base, stride, stride, num_blocks)], max_mr
    )
    assert len(chunks) == 4
    orig = np.array([[base, stride, 2, stride, num_blocks]], dtype=np.uint64)
    split = _split_strided_descs_by_ranges(orig, chunks)
    assert len(split) == 4
    assert np.array_equal(_expand(split), _expand(orig))


def test_mamba_logical_block_alignment():
    """Mamba conv/SSM sub-projections never straddle MR boundaries."""
    base = 0x30000000
    phys_stride = 4096
    phys_per_logical = 4
    logical_stride = phys_stride * phys_per_logical  # 16 KiB
    logical_blocks = 64
    end = base + logical_blocks * logical_stride  # 1 MiB
    max_mr = 256 * 1024  # 256 KiB -> 16 logical blocks/chunk -> 4 chunks
    chunks = _split_registration_range(
        base,
        end,
        [(base, phys_stride, logical_stride, logical_blocks)],
        max_mr,
    )
    assert len(chunks) == 4
    # Conv sub-projection at +512 (len 1024) + SSM at +4096 (len 12288)
    mamba_orig = np.array(
        [
            [base + 512, 1024, 0, logical_stride, logical_blocks],
            [base + 4096, 12288, 0, logical_stride, logical_blocks],
        ],
        dtype=np.uint64,
    )
    mamba_split = _split_strided_descs_by_ranges(mamba_orig, chunks)
    assert np.array_equal(_expand(mamba_split), _expand(mamba_orig))
    for row in mamba_split:
        addr, blen, _, st, cnt = [int(x) for x in row]
        row_end = addr + (cnt - 1) * st + blen
        assert any(s <= addr and row_end <= e for s, e in chunks)


def test_env_disable_and_metadata_roundtrip(monkeypatch):
    monkeypatch.setenv("VLLM_NIXL_MAX_MR_BYTES", "0")
    assert _get_max_mr_bytes() == 0
    assert _split_registration_range(0, 10 << 30, [(0, 69696, 69696, 152706)], 0) == [
        (0, 10 << 30)
    ]

    meta = NixlAgentMetadata(
        engine_id="e0",
        agent_metadata=b"abc",
        kv_caches_base_addr=[0xAA1E000000],
        device_id=0,
        num_blocks=152706,
        block_lens=[69696],
        block_strides=[69696],
        kv_cache_layout="BLHNC",
        block_size=64,
        ssm_sizes=(0, 0),
        attn_backend_name="FLASHMLA",
        physical_blocks_per_logical_kv_block=1,
        registered_mem_ranges=[(0xAA1E000000, 0xAA9D9E0000)],
    )
    enc = msgspec.msgpack.Encoder().encode(meta)
    dec = msgspec.msgpack.Decoder(NixlAgentMetadata).decode(enc)
    assert dec.registered_mem_ranges == [(0xAA1E000000, 0xAA9D9E0000)]

    # Verify older metadata without registered_mem_ranges decodes to None.
    meta_none = NixlAgentMetadata(
        engine_id="e0",
        agent_metadata=b"abc",
        kv_caches_base_addr=[0xAA1E000000],
        device_id=0,
        num_blocks=152706,
        block_lens=[69696],
        block_strides=[69696],
        kv_cache_layout="BLHNC",
        block_size=64,
        ssm_sizes=(0, 0),
        attn_backend_name="FLASHMLA",
        physical_blocks_per_logical_kv_block=1,
    )
    assert meta_none.registered_mem_ranges is None
    assert _aligned_chunk_step(69696, _DEFAULT_MAX_MR_BYTES) == 30720 * 69696
