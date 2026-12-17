# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Device-side request mapping and sparse indexer metadata."""

import torch

from vllm.triton_utils import tl, triton


@triton.jit
def _token_request(query_start_loc, token, num_reqs):
    lo = tl.full(token.shape, 0, tl.int32)
    hi = tl.full(token.shape, num_reqs, tl.int32)
    while tl.sum((lo < hi).to(tl.int32), 0) > 0:
        mid = (lo + hi) // 2
        end = tl.load(query_start_loc + mid + 1, mid < num_reqs, other=0x7FFFFFFF)
        right = (lo < hi) & (end <= token)
        lo = tl.where(right, mid + 1, lo)
        hi = tl.where((lo < hi) & ~right, mid, hi)
    return tl.minimum(lo, num_reqs - 1)


@triton.jit(do_not_specialize=["num_reqs", "num_mapped", "num_tokens"])
def _token_request_mapping_kernel(
    query_start_loc, output, num_reqs, num_mapped, num_tokens
):
    token = tl.program_id(0) * 256 + tl.arange(0, 256)
    req = _token_request(query_start_loc, token, num_reqs)
    tl.store(output + token, tl.where(token < num_mapped, req, 0), token < num_tokens)


def compute_token_to_req_indices(
    query_start_loc: torch.Tensor,
    out: torch.Tensor,
    num_mapped_tokens: int,
    num_tokens: int,
) -> torch.Tensor:
    """Map each of the first ``num_tokens`` tokens to its request index.

    Reads only the device ``query_start_loc``, so it is safe to record in a
    CUDA graph. Tokens at or past ``num_mapped_tokens`` are mapped to 0.
    """
    _token_request_mapping_kernel[((num_tokens + 255) // 256,)](
        query_start_loc,
        out,
        query_start_loc.shape[0] - 1,
        num_mapped_tokens,
        num_tokens,
        num_warps=4,
    )
    return out[:num_tokens]


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "num_tokens",
        "capacity",
        "input_stride",
        "output_stride",
    ]
)
def _indexer_decode_metadata_kernel(
    query_start_loc,
    seq_lens,
    block_table,
    output_seq_lens,
    output_block_table,
    decode_lens,
    indices,
    per_req_lens,
    num_reqs,
    num_tokens,
    capacity,
    input_stride,
    output_stride,
    BLOCK_COLS: tl.constexpr,
):
    token = tl.program_id(0)
    cols = tl.arange(0, triton.next_power_of_2(BLOCK_COLS))
    actual_tokens = tl.load(query_start_loc + num_reqs)
    if token < num_tokens:
        req = _token_request(query_start_loc, tl.full((1,), token, tl.int32), num_reqs)
        req = tl.sum(req, 0)
        valid = token < actual_tokens
        start = tl.load(query_start_loc + req)
        end = tl.load(query_start_loc + req + 1)
        seq = tl.load(seq_lens + req)
        length = tl.where(valid, seq - (end - start) + token - start + 1, 0)
        tl.store(output_seq_lens + token, length)
        tl.store(decode_lens + token, 1)
        tl.store(
            indices + token, tl.where(valid, req, num_reqs + token - actual_tokens)
        )
        blocks = tl.load(
            block_table + req.to(tl.int64) * input_stride + cols,
            valid & (cols < BLOCK_COLS),
            other=0,
        )
        tl.store(
            output_block_table + token.to(tl.int64) * output_stride + cols,
            blocks,
            cols < BLOCK_COLS,
        )
    else:
        tail = num_tokens + (token - num_tokens) * 256 + tl.arange(0, 256)
        tl.store(output_seq_lens + tail, 0, tail < capacity)
    if token < num_reqs:
        start = tl.load(query_start_loc + token)
        end = tl.load(query_start_loc + token + 1)
        tl.store(per_req_lens + token, end - start)


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "num_tokens",
        "capacity",
        "num_cols",
        "input_stride",
        "output_stride",
    ]
)
def _indexer_flatten_decode_metadata_kernel(
    query_start_loc,
    seq_lens,
    block_table,
    output_seq_lens,
    output_block_table,
    decode_lens,
    num_reqs,
    num_tokens,
    capacity,
    num_cols,
    input_stride,
    output_stride,
    BLOCK_COLS: tl.constexpr,
):
    """Flatten variable-length decode requests into per-token indexer metadata
    without host syncs or repeat_interleave allocations (tiled for wide tables)."""
    token = tl.program_id(0)
    actual_tokens = tl.load(query_start_loc + num_reqs)
    if token < num_tokens:
        req = _token_request(query_start_loc, tl.full((1,), token, tl.int32), num_reqs)
        req = tl.sum(req, 0)
        valid = token < actual_tokens
        start = tl.load(query_start_loc + req)
        end = tl.load(query_start_loc + req + 1)
        seq = tl.load(seq_lens + req)
        length = tl.where(valid, seq - (end - start) + token - start + 1, 0)
        tl.store(output_seq_lens + token, length)
        tl.store(decode_lens + token, 1)
        req_i64 = req.to(tl.int64)
        token_i64 = token.to(tl.int64)
        for col_start in range(0, num_cols, BLOCK_COLS):
            cols = col_start + tl.arange(0, BLOCK_COLS)
            col_mask = cols < num_cols
            blocks = tl.load(
                block_table + req_i64 * input_stride + cols,
                mask=valid & col_mask,
                other=0,
            )
            tl.store(
                output_block_table + token_i64 * output_stride + cols,
                blocks,
                mask=col_mask,
            )
    else:
        tail = num_tokens + (token - num_tokens) * 256 + tl.arange(0, 256)
        tl.store(output_seq_lens + tail, 0, tail < capacity)


@triton.jit(do_not_specialize=["num_reqs"])
def _indexer_pack4_prefix_kernel(
    query_start_loc,
    group_offsets,
    num_reqs,
    BLOCK_R: tl.constexpr,
):
    """Compute exclusive per-request next_n=4 group offsets and total groups."""
    r = tl.arange(0, BLOCK_R)
    valid = r < num_reqs
    start = tl.load(query_start_loc + r, mask=valid, other=0)
    end = tl.load(query_start_loc + r + 1, mask=valid, other=0)
    q_len = tl.maximum(end - start, 0)
    g_cnt = (q_len + 3) // 4
    inc = tl.cumsum(g_cnt, axis=0)
    if tl.program_id(0) == 0:
        tl.store(group_offsets, tl.zeros((), dtype=tl.int32))
        tl.store(group_offsets + r + 1, inc, mask=valid)


@triton.jit(
    do_not_specialize=[
        "num_reqs",
        "g_cap",
        "compress_ratio",
        "num_cols",
        "in_bt_stride",
        "out_bt_stride",
    ]
)
def _indexer_pack4_metadata_kernel(
    query_start_loc,
    seq_lens,
    block_table,
    group_offsets,
    packed_seq_lens,
    packed_token_idx,
    packed_block_table,
    num_reqs,
    g_cap,
    compress_ratio,
    num_cols,
    in_bt_stride,
    out_bt_stride,
    BLOCK_COLS: tl.constexpr,
):
    """Pack variable-length decode requests into next_n=4 groups with leading
    zero padding so slot 3 always carries the group's max effective length."""
    g = tl.program_id(0)
    if g >= g_cap:
        return
    total_groups = tl.load(group_offsets + num_reqs)
    active = g < total_groups
    req_vec = _token_request(group_offsets, tl.full((1,), g, tl.int32), num_reqs)
    req = tl.sum(req_vec, 0)
    req_g_start = tl.load(group_offsets + req, mask=active, other=0)
    local_g = g - req_g_start
    q_start = tl.load(query_start_loc + req, mask=active, other=0)
    q_end = tl.load(query_start_loc + req + 1, mask=active, other=0)
    q_len = tl.maximum(q_end - q_start, 0)
    req_seq = tl.load(seq_lens + req, mask=active, other=0)

    local_tok_start = local_g * 4
    k = tl.minimum(4, tl.maximum(q_len - local_tok_start, 0))
    pad = 4 - k
    s = tl.arange(0, 4)
    slot_valid = active & (s >= pad)
    tok_in_req = local_tok_start + (s - pad)
    tok_idx = tl.where(slot_valid, q_start + tok_in_req, -1)
    raw_len = req_seq - q_len + tok_in_req + 1
    comp_len = tl.where(slot_valid, tl.maximum(raw_len, 0) // compress_ratio, 0)

    g_i64 = g.to(tl.int64)
    tl.store(packed_token_idx + g_i64 * 4 + s, tok_idx)
    tl.store(packed_seq_lens + g_i64 * 4 + s, comp_len)

    req_i64 = req.to(tl.int64)
    for col_start in range(0, num_cols, BLOCK_COLS):
        cols = col_start + tl.arange(0, BLOCK_COLS)
        col_mask = cols < num_cols
        blocks = tl.load(
            block_table + req_i64 * in_bt_stride + cols,
            mask=active & col_mask,
            other=0,
        )
        tl.store(
            packed_block_table + g_i64 * out_bt_stride + cols,
            blocks,
            mask=col_mask,
        )


def pack4_indexer_decode_metadata(
    query_start_loc: torch.Tensor,
    seq_lens: torch.Tensor,
    block_table: torch.Tensor,
    group_offsets_buf: torch.Tensor,
    packed_seq_lens_buf: torch.Tensor,
    packed_token_idx_buf: torch.Tensor,
    packed_block_table_buf: torch.Tensor,
    num_reqs: int,
    g_cap: int,
    compress_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build next_n=4 leading-zero packed decode metadata without host syncs."""
    offsets = group_offsets_buf[: num_reqs + 1]
    if num_reqs <= 1024:
        block_r = triton.next_power_of_2(max(1, num_reqs))
        _indexer_pack4_prefix_kernel[(1,)](
            query_start_loc,
            offsets,
            num_reqs,
            BLOCK_R=block_r,
            num_warps=4,
        )
    else:
        q_lens = (
            query_start_loc[1 : num_reqs + 1] - query_start_loc[:num_reqs]
        ).clamp_min(0)
        offsets[:1].zero_()
        torch.cumsum((q_lens + 3) // 4, dim=0, out=offsets[1:])

    num_cols = block_table.shape[1]
    block_cols = min(1024, triton.next_power_of_2(max(1, num_cols)))
    packed_seq_lens = packed_seq_lens_buf[:g_cap]
    packed_token_idx = packed_token_idx_buf[:g_cap]
    packed_block_table = packed_block_table_buf[:g_cap]
    if g_cap > 0:
        _indexer_pack4_metadata_kernel[(g_cap,)](
            query_start_loc,
            seq_lens,
            block_table,
            offsets,
            packed_seq_lens,
            packed_token_idx,
            packed_block_table,
            num_reqs,
            g_cap,
            compress_ratio,
            num_cols,
            block_table.stride(0),
            packed_block_table.stride(0),
            BLOCK_COLS=block_cols,
            num_warps=4,
        )
    return packed_seq_lens, packed_token_idx, packed_block_table


@triton.jit(
    do_not_specialize=[
        "q_stride_0",
        "w_stride_0",
        "out_q_stride_0",
        "out_w_stride_0",
        "q_row_bytes",
        "w_row_elems",
    ]
)
def _indexer_pack4_q_weights_kernel(
    q_bytes_ptr,
    w_ptr,
    token_idx_ptr,
    out_q_bytes_ptr,
    out_w_ptr,
    q_stride_0,
    w_stride_0,
    out_q_stride_0,
    out_w_stride_0,
    q_row_bytes,
    w_row_elems,
    BLOCK_Q: tl.constexpr,
    BLOCK_W: tl.constexpr,
):
    """Gather Q (as raw uint8 bytes; 0x00 == +0.0 in FP8 E4M3FN) and indexer
    head weights into next_n=4 packed order, zeroing padded slots."""
    p = tl.program_id(0).to(tl.int64)
    tok = tl.load(token_idx_ptr + p).to(tl.int64)
    valid = tok >= 0

    for off in range(0, q_row_bytes, BLOCK_Q):
        cols = off + tl.arange(0, BLOCK_Q)
        mask = cols < q_row_bytes
        vals = tl.load(
            q_bytes_ptr + tok * q_stride_0 + cols,
            mask=valid & mask,
            other=0,
        )
        tl.store(out_q_bytes_ptr + p * out_q_stride_0 + cols, vals, mask=mask)

    w_cols = tl.arange(0, BLOCK_W)
    w_mask = w_cols < w_row_elems
    w_vals = tl.load(
        w_ptr + tok * w_stride_0 + w_cols,
        mask=valid & w_mask,
        other=0.0,
    )
    tl.store(out_w_ptr + p * out_w_stride_0 + w_cols, w_vals, mask=w_mask)


def pack4_indexer_q_weights(
    q: torch.Tensor,
    weights: torch.Tensor,
    chunk_token_idx: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``q`` ([T, H, D]) and ``weights`` ([T, H]) for one next_n=4 chunk."""
    chunk_g = chunk_token_idx.shape[0]
    chunk_rows = chunk_g * 4
    num_heads, head_dim = q.shape[1], q.shape[2]
    assert q.element_size() == 1 and q.stride(-1) == 1 and weights.stride(1) == 1
    q_row_bytes = num_heads * head_dim
    out_q = torch.empty(
        (chunk_g, 4, num_heads, head_dim), dtype=q.dtype, device=q.device
    )
    out_w = torch.empty(
        (chunk_rows, num_heads), dtype=weights.dtype, device=weights.device
    )
    if chunk_rows == 0:
        return out_q, out_w
    # Pack as int32 words when 4-byte aligned (always true for head_dim=128)
    # so Triton emits 128-bit vectorized loads/stores in a single pass.
    if q_row_bytes % 4 == 0 and q.stride(0) % 4 == 0 and q.data_ptr() % 4 == 0:
        q_row_elems = q_row_bytes // 4
        q_2d = q.reshape(q.shape[0], q_row_bytes).view(torch.int32)
        out_q_2d = out_q.view(chunk_rows, q_row_bytes).view(torch.int32)
    else:
        q_row_elems = q_row_bytes
        q_2d = q.reshape(q.shape[0], q_row_bytes).view(torch.uint8)
        out_q_2d = out_q.view(chunk_rows, q_row_bytes).view(torch.uint8)
    _indexer_pack4_q_weights_kernel[(chunk_rows,)](
        q_2d,
        weights,
        chunk_token_idx.reshape(-1),
        out_q_2d,
        out_w,
        q_2d.stride(0),
        weights.stride(0),
        out_q_2d.stride(0),
        out_w.stride(0),
        q_row_elems,
        num_heads,
        BLOCK_Q=min(1024, triton.next_power_of_2(max(1, q_row_elems))),
        BLOCK_W=triton.next_power_of_2(max(1, num_heads)),
        num_warps=4,
    )
    return out_q, out_w


@triton.jit(do_not_specialize=["src_stride_0", "dst_stride_0", "width"])
def _indexer_pack4_scatter_rows_kernel(
    src_ptr,
    dst_ptr,
    token_idx_ptr,
    src_stride_0,
    dst_stride_0,
    width,
    BLOCK_W: tl.constexpr,
):
    p = tl.program_id(0).to(tl.int64)
    tok = tl.load(token_idx_ptr + p).to(tl.int64)
    if tok < 0:
        return
    for off in range(0, width, BLOCK_W):
        cols = off + tl.arange(0, BLOCK_W)
        mask = cols < width
        vals = tl.load(src_ptr + p * src_stride_0 + cols, mask=mask)
        tl.store(dst_ptr + tok * dst_stride_0 + cols, vals, mask=mask)


def scatter_packed4_rows(
    src: torch.Tensor,
    dst: torch.Tensor,
    chunk_token_idx: torch.Tensor,
) -> None:
    """Scatter valid packed rows ``src[p]`` into ``dst[token_idx[p]]``."""
    chunk_rows, width = src.shape
    if chunk_rows == 0 or width == 0:
        return
    assert src.stride(1) == 1 and dst.stride(1) == 1
    _indexer_pack4_scatter_rows_kernel[(chunk_rows,)](
        src,
        dst,
        chunk_token_idx.reshape(-1),
        src.stride(0),
        dst.stride(0),
        width,
        BLOCK_W=min(1024, triton.next_power_of_2(width)),
        num_warps=4,
    )


@triton.jit(do_not_specialize=["src_stride_0", "dst_stride_0", "width", "pad_value"])
def _indexer_pack4_gather_rows_kernel(
    src_ptr,
    dst_ptr,
    token_idx_ptr,
    src_stride_0,
    dst_stride_0,
    width,
    pad_value,
    BLOCK_W: tl.constexpr,
):
    p = tl.program_id(0).to(tl.int64)
    tok = tl.load(token_idx_ptr + p).to(tl.int64)
    valid = tok >= 0
    for off in range(0, width, BLOCK_W):
        cols = off + tl.arange(0, BLOCK_W)
        mask = cols < width
        vals = tl.load(
            src_ptr + tok * src_stride_0 + cols,
            mask=valid & mask,
            other=pad_value,
        )
        tl.store(dst_ptr + p * dst_stride_0 + cols, vals, mask=mask)


def gather_packed4_rows(
    src: torch.Tensor,
    dst: torch.Tensor,
    chunk_token_idx: torch.Tensor,
    pad_value: int = -1,
) -> None:
    """Gather ``src[token_idx[p]]`` into ``dst[p]`` (padding invalid slots)."""
    chunk_rows, width = dst.shape
    if chunk_rows == 0 or width == 0:
        return
    assert src.stride(1) == 1 and dst.stride(1) == 1
    _indexer_pack4_gather_rows_kernel[(chunk_rows,)](
        src,
        dst,
        chunk_token_idx.reshape(-1),
        src.stride(0),
        dst.stride(0),
        width,
        pad_value,
        BLOCK_W=min(1024, triton.next_power_of_2(width)),
        num_warps=4,
    )
