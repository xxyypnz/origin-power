# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Permutation and activation over the local routes of an EP rank.

Under expert parallelism most of a rank's top-k slots belong to experts on other
ranks. moe_permute, the activation and the FP8 quant of the intermediate run over
all num_tokens * top_k rows; these kernels count, place and process only the
routes whose expert is local, in three launches for the permutation.
"""

import torch

from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units

FP8_MAX = tl.constexpr(448.0)
# lower bound on the dynamic per-token scale, as in scaled_fp8_quant
FP8_MIN_SCALE = tl.constexpr(1.0 / (448.0 * 512.0))


@triton.jit
def _count_local_routes(
    topk_ids_ptr, expert_map_ptr, counts_ptr, num_routes, BLOCK: tl.constexpr
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = offs < num_routes
    gid = tl.load(topk_ids_ptr + offs, mask=in_range, other=-1)
    e = tl.load(expert_map_ptr + gid, mask=in_range & (gid >= 0), other=-1)
    tl.atomic_add(counts_ptr + e, 1, mask=e >= 0)


@triton.jit
def _local_route_offsets(
    counts_ptr, offsets_ptr, cursor_ptr, num_experts, BLOCK_E: tl.constexpr
):
    offs = tl.arange(0, BLOCK_E)
    in_range = offs < num_experts
    counts = tl.load(counts_ptr + offs, mask=in_range, other=0)
    incl = tl.cumsum(counts, axis=0)
    tl.store(offsets_ptr + 1 + offs, incl.to(tl.int64), mask=in_range)
    tl.store(offsets_ptr + offs, tl.zeros_like(incl).to(tl.int64), mask=offs == 0)
    tl.store(cursor_ptr + offs, incl - counts, mask=in_range)


@triton.jit
def _scatter_local_routes(
    x_ptr,
    x_scale_ptr,
    topk_ids_ptr,
    expert_map_ptr,
    cursor_ptr,
    inv_ptr,
    out_ptr,
    out_scale_ptr,
    num_routes,
    K: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Token t: each local route r = t * TOPK + j takes slot p = cursor[e]++ of its
    expert's segment, gets inv[r] = p and a copy of row t and its scale; routes to
    other ranks get inv[r] = num_routes, which moe_unpermute skips."""
    t = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, BLOCK_K)
    row = tl.load(x_ptr + t * K + offs, mask=offs < K)
    scale = tl.load(x_scale_ptr + t)
    for j in tl.static_range(TOPK):
        r = t * TOPK + j
        gid = tl.load(topk_ids_ptr + r)
        e = tl.load(expert_map_ptr + tl.maximum(gid, 0))
        e = tl.where(gid >= 0, e, -1)
        if e < 0:
            tl.store(inv_ptr + r, num_routes)
        else:
            p = tl.atomic_add(cursor_ptr + e, 1)
            tl.store(inv_ptr + r, p)
            tl.store(out_ptr + p.to(tl.int64) * K + offs, row, mask=offs < K)
            tl.store(out_scale_ptr + p, scale)


@triton.jit
def _silu_and_mul_fp8_local_rows(
    src_ptr,
    offsets_ptr,
    num_experts,
    dst_ptr,
    dst_scale_ptr,
    N: tl.constexpr,
    BLOCK_N: tl.constexpr,
):
    """Rows r < offsets[num_experts], grid-stride: silu_and_mul's rounding,
    y = bf16(bf16(silu(gate)) * up), then scaled_fp8_quant's dynamic per-row FP8
    (scale = max(amax / 448, min scale), q = y / scale)."""
    num_rows = tl.load(offsets_ptr + num_experts)
    offs = tl.arange(0, BLOCK_N)
    in_range = offs < N
    for r in range(tl.program_id(0), num_rows, tl.num_programs(0)):
        r64 = r.to(tl.int64)
        gate = tl.load(src_ptr + r64 * (2 * N) + offs, mask=in_range, other=0.0)
        up = tl.load(src_ptr + r64 * (2 * N) + N + offs, mask=in_range, other=0.0)
        gate = gate.to(tl.float32)
        silu = (gate / (1.0 + tl.exp(-gate))).to(tl.bfloat16).to(tl.float32)
        y = (silu * up.to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(y), axis=0) / FP8_MAX, FP8_MIN_SCALE)
        q = tl.clamp(y / scale, -FP8_MAX, FP8_MAX)
        tl.store(dst_ptr + r64 * N + offs, q.to(tl.float8e4nv), mask=in_range)
        tl.store(dst_scale_ptr + r, scale)


def moe_local_route_permute(
    hidden_states: torch.Tensor,
    hidden_states_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor,
    num_local_experts: int,
    permuted_hidden_states: torch.Tensor,
    permuted_scale: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Groups the local routes of quantized rows by local expert.

    Args:
        hidden_states: (num_tokens, K) quantized rows.
        hidden_states_scale: (num_tokens, 1) per-token scales.
        topk_ids: (num_tokens, top_k) global expert ids, < 0 for empty slots.
        expert_map: global expert id -> local id, < 0 for other ranks' experts.
        num_local_experts: number of experts on this rank.
        permuted_hidden_states: (num_tokens * top_k, K) output; the first
            expert_first_token_offset[-1] rows are written, expert by expert.
        permuted_scale: (num_tokens * top_k, 1) output scales for those rows.

    Returns:
        expert_first_token_offset: (num_local_experts + 1,) int64 segment bounds.
        inv_permuted_idx: (num_tokens * top_k,) int32 slot of each route, or
            num_tokens * top_k for routes to other ranks (for moe_unpermute).

    """
    num_tokens, top_k = topk_ids.shape
    num_routes = num_tokens * top_k
    K = hidden_states.size(1)
    device = hidden_states.device
    counts = torch.zeros(num_local_experts, dtype=torch.int32, device=device)
    cursor = torch.empty(num_local_experts, dtype=torch.int32, device=device)
    expert_first_token_offset = torch.empty(
        num_local_experts + 1, dtype=torch.int64, device=device
    )
    inv_permuted_idx = torch.empty(num_routes, dtype=torch.int32, device=device)
    if num_routes == 0:
        expert_first_token_offset.zero_()
        return expert_first_token_offset, inv_permuted_idx
    _count_local_routes[(triton.cdiv(num_routes, 1024),)](
        topk_ids, expert_map, counts, num_routes, BLOCK=1024
    )
    _local_route_offsets[(1,)](
        counts,
        expert_first_token_offset,
        cursor,
        num_local_experts,
        BLOCK_E=triton.next_power_of_2(num_local_experts),
    )
    _scatter_local_routes[(num_tokens,)](
        hidden_states,
        hidden_states_scale,
        topk_ids,
        expert_map,
        cursor,
        inv_permuted_idx,
        permuted_hidden_states,
        permuted_scale,
        num_routes,
        K,
        top_k,
        BLOCK_K=triton.next_power_of_2(K),
        num_warps=8,
    )
    return expert_first_token_offset, inv_permuted_idx


def silu_and_mul_fp8_local_rows(
    gate_up: torch.Tensor,
    expert_first_token_offset: torch.Tensor,
    out: torch.Tensor,
    out_scale: torch.Tensor,
) -> None:
    """SiLU-and-mul of the first expert_first_token_offset[-1] rows of gate_up
    (rows, 2 * N) into FP8 rows of out (rows, N) with per-row scales."""
    N = out.size(1)
    num_sms = num_compute_units(gate_up.get_device())
    grid = (max(1, min(gate_up.size(0), num_sms * 8)),)
    _silu_and_mul_fp8_local_rows[grid](
        gate_up,
        expert_first_token_offset,
        expert_first_token_offset.size(0) - 1,
        out,
        out_scale,
        N,
        BLOCK_N=triton.next_power_of_2(N),
        num_warps=4,
    )
