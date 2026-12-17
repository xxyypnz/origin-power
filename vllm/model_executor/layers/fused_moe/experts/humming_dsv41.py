# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Humming MXFP4 MoE experts for DeepSeek-V4.1 on SM90 (VLLM_DSV41_HUMMING_MOE).

Both keep the production humming weights, quant config and block-FP8 input quant (done
in prepare), and replace HummingIndexedExperts.apply:

- ``shape_class``: indexed humming GEMMs while the estimated local routes are at most
  GROUPED_MIN_ROWS (decode), grouped-contiguous above (prefill), over the same weights;
  measured tile schedules per shape class laid over humming's heuristic tables; an own
  clamped-SwiGLU + FP8 quant over local routes only and an own top-k reduce (the same
  FP8 bytes and outputs as the production kernels); the decode path runs two expert
  halves on two streams.
- ``fused_epilogue``: indexed humming GEMMs with patched epilogues
  (humming_dsv41_epilogue): w13 writes the clamped SwiGLU as group-128 FP8 (w13 rows
  interleaved at load), w2 adds the router-weighted route rows into the token output
  with bf16 atomics (not bitwise reproducible run to run); tile schedules per batch
  band, all of them built at the first forward (the startup profile run)."""

import json
import math
import time
from typing import Any

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm import envs
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import FusedMoEConfig
from vllm.model_executor.layers.fused_moe.experts.fused_humming_moe import (
    HummingGroupedExperts,
    HummingIndexedExperts,
)
from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.model_executor.layers.fused_moe.moe_permute_unpermute import (
    moe_permute,
    moe_unpermute,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton
from vllm.utils.platform_utils import num_compute_units

logger = init_logger(__name__)

# ----------------------------------------------------------------------------- kernels


@triton.jit
def _act_quant_rows_kernel(
    g_ptr,
    q_ptr,
    s_ptr,
    nv_ptr,
    ids_ptr,
    rows,
    stride_g,
    stride_q,
    stride_s,
    limit,
    e_lo,
    e_hi,
    MASKED: tl.constexpr,
    INTER: tl.constexpr,
    GS: tl.constexpr,
    NG: tl.constexpr,
    NGP: tl.constexpr,
):
    """Clamped SwiGLU, then block-GS E4M3: act = SiLU(min(gate, L)) * clamp(up, -L, L),
    scale = absmax / 448.

    MASKED: route-row layout, row r is processed iff e_lo <= ids[r] < e_hi; otherwise
    the first nv rows (expert-contiguous layout). Other rows are not touched."""
    pid = tl.program_id(0)
    nprog = tl.num_programs(0)
    n = rows if MASKED else tl.load(nv_ptr)
    grp = tl.arange(0, NGP)
    col = tl.arange(0, GS)
    offs = grp[:, None] * GS + col[None, :]
    mask = (grp < NG)[:, None]
    for row in range(pid, n, nprog):
        take = True
        if MASKED:
            e = tl.load(ids_ptr + row)
            take = (e >= e_lo) & (e < e_hi)
        if take:
            base = g_ptr + row.to(tl.int64) * stride_g
            gate = tl.load(base + offs, mask=mask, other=0.0).to(tl.float32)
            up = tl.load(base + INTER + offs, mask=mask, other=0.0).to(tl.float32)
            gate = tl.minimum(gate, limit)
            up = tl.minimum(tl.maximum(up, -limit), limit)
            y = gate / (1.0 + tl.exp(-gate)) * up
            scale = tl.max(tl.abs(y), axis=1) / 448.0
            safe = tl.where(scale > 0, scale, 1.0)
            q = (y / safe[:, None]).to(tl.float8e4nv)
            tl.store(q_ptr + row.to(tl.int64) * stride_q + offs, q, mask=mask)
            tl.store(s_ptr + row.to(tl.int64) * stride_s + grp, scale, mask=grp < NG)


def _act_quant(
    gate_up: torch.Tensor,
    out: torch.Tensor,
    scales: torch.Tensor,
    limit: float,
    num_valid: torch.Tensor | None = None,
    local_ids: torch.Tensor | None = None,
    e_lo: int = 0,
    e_hi: int = 0,
) -> None:
    rows, two_i = gate_up.shape
    inter = two_i // 2
    ng = inter // 128
    masked = local_ids is not None
    grid = (max(1, min(rows, num_compute_units(gate_up.get_device()) * 8)),)
    _act_quant_rows_kernel[grid](
        gate_up,
        out,
        scales,
        num_valid if num_valid is not None else scales,
        local_ids if masked else scales,
        rows,
        gate_up.stride(0),
        out.stride(0),
        scales.stride(0),
        float(limit),
        e_lo,
        e_hi,
        MASKED=masked,
        INTER=inter,
        GS=128,
        NG=ng,
        NGP=triton.next_power_of_2(ng),
        num_warps=8,
    )


@triton.jit
def _topk_reduce_kernel(
    y_ptr,
    ids_ptr,
    w_ptr,
    out_ptr,
    H: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Top-k sum: out[t] = sum_k [ids[t, k] >= 0] * w[t, k] * y[t * TOP_K + k] in fp32;
    rows without a local route are written as zeros."""
    t = tl.program_id(0)
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    cmask = offs < H
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in tl.static_range(TOP_K):
        e = tl.load(ids_ptr + t * TOP_K + k)
        wk = tl.load(w_ptr + t * TOP_K + k)
        row = y_ptr + (t * TOP_K + k).to(tl.int64) * H
        v = tl.load(row + offs, mask=cmask & (e >= 0), other=0.0)
        acc += v.to(tl.float32) * tl.where(e >= 0, wk, 0.0)
    tl.store(
        out_ptr + t.to(tl.int64) * H + offs,
        acc.to(out_ptr.dtype.element_ty),
        mask=cmask,
    )


def _topk_reduce(
    y: torch.Tensor, local_ids: torch.Tensor, weights: torch.Tensor, out: torch.Tensor
) -> None:
    M, top_k = local_ids.shape
    H = out.shape[1]
    _topk_reduce_kernel[(M, triton.cdiv(H, 1024))](
        y, local_ids, weights, out, H=H, TOP_K=top_k, BLOCK=1024, num_warps=4
    )


@triton.jit
def _local_ids_kernel(ids_ptr, map_ptr, out_ptr, n, BLOCK: tl.constexpr):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_range = offs < n
    gid = tl.load(ids_ptr + offs, mask=in_range, other=-1)
    local = tl.load(map_ptr + gid, mask=in_range & (gid >= 0), other=-1)
    tl.store(out_ptr + offs, local.to(tl.int32), mask=in_range)


def _local_ids(topk_ids: torch.Tensor, expert_map: torch.Tensor | None) -> torch.Tensor:
    """Local expert id per route, -1 for routes to other ranks' experts (one launch)."""
    if expert_map is None:
        return topk_ids if topk_ids.dtype == torch.int32 else topk_ids.to(torch.int32)
    out = torch.empty(topk_ids.shape, dtype=torch.int32, device=topk_ids.device)
    n = topk_ids.numel()
    _local_ids_kernel[(triton.cdiv(n, 1024),)](topk_ids, expert_map, out, n, BLOCK=1024)
    return out


def _route_buffers(
    num_routes: int, num_local_experts: int, block_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    max_padded = num_routes + num_local_experts * (block_size - 1)
    if num_routes < num_local_experts:
        max_padded = min(num_routes * block_size, max_padded)
    return (
        torch.empty((max_padded,), dtype=torch.int32, device=device),
        torch.empty(
            (triton.cdiv(max_padded, block_size),), dtype=torch.int32, device=device
        ),
        torch.empty((1,), dtype=torch.int32, device=device),
    )


def _align_routes(
    topk_ids: torch.Tensor,
    expert_map: torch.Tensor | None,
    metadata: mk.ExpertTokensMetadata | None,
    num_local_experts: int,
    global_num_experts: int,
    block_size: int,
    buffers: tuple[torch.Tensor, torch.Tensor, torch.Tensor],
) -> None:
    from vllm import _custom_ops as ops

    if metadata is not None and metadata.psum_recv_per_rank is not None:
        # DeepEP v2 leaves the receive tail uninitialized. The fused op masks
        # it using the device-side token count and globalizes the IDs in place.
        assert metadata.rank_expert_offset is not None
        ops.fused_globalize_align_block_size(
            topk_ids,
            metadata.psum_recv_per_rank,
            metadata.rank_expert_offset,
            global_num_experts,
            num_local_experts,
            block_size,
            *buffers,
        )
    else:
        ops.moe_align_block_size(
            _local_ids(topk_ids, expert_map), num_local_experts, block_size, *buffers
        )


@triton.jit
def _zero_and_seed_kernel(
    out_ptr,
    w_ptr,
    seed_ptr,
    num_valid_ptr,
    M,
    H: tl.constexpr,
    TOPK: tl.constexpr,
    TOPK_P2: tl.constexpr,
    SG: tl.constexpr,
    SG_P2: tl.constexpr,
    BLOCK: tl.constexpr,
    HAS_NUM_VALID: tl.constexpr,
):
    """Zeroes out[t] and, in chunk 0, writes w[t, k] into all SG scale slots of route
    t * TOPK + k. Uses a persistent row loop bounded on-device by *num_valid_ptr so
    uninitialized DeepEP receive-tail rows incur neither HBM writes nor CTA launches."""
    pid0 = tl.program_id(0).to(tl.int64)
    nprog0 = tl.num_programs(0).to(tl.int64)
    limit = tl.load(num_valid_ptr).to(tl.int64) if HAS_NUM_VALID else M.to(tl.int64)
    limit = tl.minimum(limit, M.to(tl.int64))
    chunk = tl.program_id(1)
    offs = chunk * BLOCK + tl.arange(0, BLOCK)
    cmask = offs < H
    zeros = tl.zeros((BLOCK,), dtype=out_ptr.dtype.element_ty)
    k = tl.arange(0, TOPK_P2)[:, None]
    j = tl.arange(0, SG_P2)[None, :]
    kj_mask = (k < TOPK) & (j < SG)
    z_seed = tl.zeros((TOPK_P2, SG_P2), dtype=tl.float32)
    for t in range(pid0, limit, nprog0):
        tl.store(out_ptr + t * H + offs, zeros, mask=cmask)
        if chunk == 0:
            wk = tl.load(w_ptr + t * TOPK + k, mask=k < TOPK, other=0.0).to(tl.float32)
            dst = seed_ptr + (t * TOPK + k) * SG + j
            tl.store(dst, wk + z_seed, mask=kj_mask)


def _zero_and_seed(
    out: torch.Tensor,
    weights: torch.Tensor,
    seed: torch.Tensor,
    num_valid: torch.Tensor | None = None,
) -> None:
    M, H = out.shape
    if M == 0:
        return
    top_k, sg = weights.shape[1], seed.shape[1]
    has_num_valid = num_valid is not None
    num_chunks = triton.cdiv(H, 1024)
    max_row_ctas = num_compute_units(out.get_device()) * 4
    grid_m = min(M, max_row_ctas) if has_num_valid else M
    _zero_and_seed_kernel[(grid_m, num_chunks)](
        out,
        weights,
        seed,
        num_valid if num_valid is not None else weights,
        M,
        H=H,
        TOPK=top_k,
        TOPK_P2=triton.next_power_of_2(top_k),
        SG=sg,
        SG_P2=triton.next_power_of_2(sg),
        BLOCK=1024,
        HAS_NUM_VALID=has_num_valid,
        num_warps=4,
    )


def _block_size(tuning: list, valid_shape_m: int, default: int = 64) -> int:
    for lo, hi, cfg in tuning:
        if lo < valid_shape_m <= hi:
            return cfg["block_shape"][0]
    return default


def _entry(tuning: list, valid_shape_m: int) -> dict:
    for lo, hi, cfg in tuning:
        if lo < valid_shape_m <= hi:
            return cfg
    return tuning[-1][2]


def _activation_limit(experts: HummingIndexedExperts) -> float | None:
    """The SwiGLU clamp limit; None when the activation is not a clamped SwiGLU."""
    cfg = experts.activation_config
    if (
        cfg.alpha != 1.0
        or cfg.beta != 0.0
        or cfg.activation_situ_beta is not None
        or cfg.activation_situ_linear_beta is not None
    ):
        return None
    return float(cfg.clamp_limit) if cfg.clamp_limit is not None else math.inf


def _uses_block_fp8_inputs(experts: HummingIndexedExperts) -> bool:
    cfg13, cfg2 = experts.humming_configs["w13"], experts.humming_configs["w2"]
    qc = experts.quant_config
    return (
        qc.quant_dtype == torch.float8_e4m3fn
        and list(qc.block_shape or []) == [1, 128]
        and cfg13.input_scale_group_size == 128
        and cfg2.input_quant_mode.value == "dynamic_group"
        and cfg2.input_scale_group_size == 128
        and qc.w1_bias is None
        and qc.w2_bias is None
    )


def _covered(
    activation: MoEActivation,
    hidden_states: torch.Tensor,
    a1q_scale: torch.Tensor | None,
    expert_tokens_meta: mk.ExpertTokensMetadata | None,
    *,
    supports_deferred_globalize: bool = False,
) -> bool:
    return (
        activation == MoEActivation.SILU
        and hidden_states.dtype == torch.float8_e4m3fn
        and a1q_scale is not None
        and a1q_scale.dim() == 2
        and a1q_scale.size(1) * 128 == hidden_states.size(1)
        and (
            expert_tokens_meta is None
            or expert_tokens_meta.psum_recv_per_rank is None
            or (
                supports_deferred_globalize
                and expert_tokens_meta.rank_expert_offset is not None
            )
        )
    )


def _humming_forward(
    experts, sublayer: str, locks: torch.Tensor, **kwargs: Any
) -> None:
    """HummingExpertsBase.humming_forward with explicit stream-K locks."""
    from vllm.utils.humming import humming_forward

    i = 1 if sublayer == "w13" else 2
    qc = experts.quant_config
    humming_forward(
        experts.humming_configs[sublayer],
        weight_scale=getattr(qc, f"w{i}_scale"),
        zero_point=getattr(qc, f"w{i}_zp"),
        bias=getattr(qc, f"w{i}_bias"),
        weight_scale_2=getattr(qc, f"g{i}_alphas"),
        locks=locks,
        **kwargs,
    )


# ------------------------------------------------------------------ shape_class (g18)

# Indexed (route-row) layout while the estimated local routes are at most this, grouped-
# contiguous above: grouped wins once the remote-row overhead of the indexed layout
# dominates
# (measured crossover: indexed +1.5-2.3% at 4200-4500 rows, grouped +2.4-6% from ~5250).
GROUPED_MIN_ROWS = 5120

_DECODE_TILE = {
    "mma_type": "wgmma",
    "num_ctas_per_sm": 2,
    "use_warp_spec": True,
    "use_tma": True,
    "smem_reuse_mode": "none",
    "wgmma_split_issue_wait": True,
    "wgmma_use_late_as": True,
    "raster_group_m": 1,
    "use_tma_a": False,
    "use_tma_c": False,
    "use_tma_as": False,
    "use_tma_as2": False,
}


def _decode_tile(bm: int, **kw: Any) -> dict:
    cfg = dict(_DECODE_TILE, block_shape=[bm, 256, 128], warp_shape=[bm, 32, 128])
    cfg.update(kw)
    return cfg


# Measured tile schedules per shape class (estimated local rows), laid over humming's
# heuristic
# tables: every table entry overlapping (lo, hi] is split at the bounds and updated
# inside.
_SHAPE_CLASS_RULES = {
    "w13_indexed": [
        (
            1024,
            2048,
            _decode_tile(
                32,
                num_stages=4,
                num_ctas_per_sm=1,
                use_stream_k=False,
                producer_stage_unroll=1,
                wgmma_use_late_as=False,
            ),
        ),
        # with two concurrent expert-half GEMMs, stream-K fixups no longer pay off
        (256, 1024, {"use_stream_k": False}),
    ],
    "w2_indexed": [
        (
            128,
            256,
            _decode_tile(8, num_stages=3, use_stream_k=False, producer_stage_unroll=2),
        ),
        (
            256,
            512,
            _decode_tile(8, num_stages=4, use_stream_k=False, producer_stage_unroll=2),
        ),
        (
            512,
            1024,
            _decode_tile(16, num_stages=4, use_stream_k=False, producer_stage_unroll=1),
        ),
        (
            1024,
            2048,
            _decode_tile(32, num_stages=4, use_stream_k=False, producer_stage_unroll=1),
        ),
    ],
    # grouped rasterization: 4 M-tiles share each weight N-tile while it is L2-resident
    "w13_grouped": [
        (GROUPED_MIN_ROWS, 1 << 30, {"producer_stage_unroll": 2, "raster_group_m": 4})
    ],
    "w2_grouped": [
        (
            GROUPED_MIN_ROWS,
            1 << 30,
            {
                "block_shape": [128, 128, 128],
                "warp_shape": [128, 16, 128],
                "num_stages": 6,
            },
        )
    ],
}


def _overlay_rules(table: list, rules: list) -> list:
    out = []
    for lo, hi, cfg in table:
        cuts = sorted({lo, hi, *[b for r in rules for b in r[:2] if lo < b < hi]})
        for a, b in zip(cuts, cuts[1:]):
            c = dict(cfg)
            for rlo, rhi, upd in rules:
                if rlo <= a and b <= rhi:
                    c.update(upd)
            out.append([a, b, c])
    return out


def _set_tuning(experts, rules13: list, rules2: list) -> None:
    experts.w13_tuning_config = _overlay_rules(experts.w13_tuning_config, rules13)
    experts.w2_tuning_config = _overlay_rules(experts.w2_tuning_config, rules2)
    experts.w13_tuning_config_str = json.dumps(experts.w13_tuning_config)
    experts.w2_tuning_config_str = json.dumps(experts.w2_tuning_config)


class HummingDsv41ShapeClassExperts(HummingIndexedExperts):
    """Indexed humming GEMMs for decode-sized batches, grouped for prefill."""

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        super().__init__(moe_config, quant_config, max_num_tokens, num_dispatchers)
        self._grouped = HummingGroupedExperts(
            moe_config=moe_config, quant_config=quant_config
        )
        _set_tuning(
            self, _SHAPE_CLASS_RULES["w13_indexed"], _SHAPE_CLASS_RULES["w2_indexed"]
        )
        _set_tuning(
            self._grouped,
            _SHAPE_CLASS_RULES["w13_grouped"],
            _SHAPE_CLASS_RULES["w2_grouped"],
        )
        self._limit = _activation_limit(self)
        self._fast = self._limit is not None and _uses_block_fp8_inputs(self)
        self._halves: list | None = None
        self._side_stream: torch.cuda.Stream | None = None

    @staticmethod
    def is_supported_config(
        cls, moe_config, weight_key, activation_key, activation_format
    ):
        # runs both humming topologies, so there is no preferred gemm type to match
        return mk.FusedMoEExpertsModular.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        args = (
            M,
            N,
            K,
            topk,
            global_num_experts,
            local_num_experts,
            expert_tokens_meta,
        )
        a = super().workspace_shapes(*args, activation)
        b = self._grouped.workspace_shapes(*args, activation)
        return (max(a[0][0], b[0][0]),), (max(a[1][0], b[1][0]),), a[2]

    def _expert_halves(self, device: torch.device) -> list:
        if self._halves is None:
            from vllm.utils.humming import create_humming_locks

            E = self.num_experts
            split = (E + 1) // 2
            halves = []
            for lo, hi in ((0, split), (split, E)):
                emap = torch.full((E,), -1, dtype=torch.int32, device=device)
                emap[lo:hi] = torch.arange(lo, hi, dtype=torch.int32, device=device)
                halves.append((lo, hi, emap, create_humming_locks(device)))
            self._halves = halves
            self._side_stream = torch.cuda.Stream(device=device)
        return self._halves

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        if not (
            self._fast
            and not apply_router_weight_on_input
            and _covered(activation, hidden_states, a1q_scale, expert_tokens_meta)
        ):
            return super().apply(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                a2_scale,
                workspace13,
                workspace2,
                expert_tokens_meta,
                apply_router_weight_on_input,
            )
        assert a1q_scale is not None and self._limit is not None
        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)
        if valid_shape_m > GROUPED_MIN_ROWS:
            self._apply_grouped(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                activation,
                global_num_experts,
                expert_map,
                a1q_scale,
                workspace13,
                workspace2,
                valid_shape_m,
            )
        else:
            self._apply_indexed(
                output,
                hidden_states,
                w1,
                w2,
                topk_weights,
                topk_ids,
                expert_map,
                a1q_scale,
                valid_shape_m,
            )

    def _apply_indexed(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor,
        valid_shape_m: int,
    ) -> None:
        """Two expert halves, each a full w13 -> act-quant -> w2 pipeline on its own
        stream, so one half's small kernels and GEMM tails overlap the other's weight
        streaming. Disjoint experts write disjoint route rows; each concurrent GEMM has
        its own stream-K locks. The intermediates are not taken from the workspaces,
        which the production buffer plan aliases across this chain."""
        M, top_k = topk_ids.shape
        R = M * top_k
        E = self.num_experts
        device = hidden_states.device
        cfg13, cfg2 = self.humming_configs["w13"], self.humming_configs["w2"]
        inter = cfg2.shape_k - cfg2.pad_shape_k
        local_ids = _local_ids(topk_ids, expert_map)
        bs13 = _block_size(self.w13_tuning_config, valid_shape_m)
        bs2 = _block_size(self.w2_tuning_config, valid_shape_m)
        gate_up = torch.empty(
            (R, cfg13.shape_n - cfg13.pad_shape_n), dtype=torch.bfloat16, device=device
        )
        down_in = torch.empty((R, inter), dtype=torch.float8_e4m3fn, device=device)
        down_scale = torch.empty((R, inter // 128), dtype=torch.float32, device=device)
        down_out = torch.empty((R, output.size(1)), dtype=torch.bfloat16, device=device)
        limit = self._limit
        assert limit is not None

        def half(lo: int, hi: int, emap: torch.Tensor, locks: torch.Tensor) -> None:
            sorted1, experts1, padded1 = moe_align_block_size(
                topk_ids=local_ids,
                block_size=bs13,
                num_experts=E,
                expert_map=emap,
                ignore_invalid_experts=True,
            )
            if bs2 != bs13:
                sorted2, experts2, padded2 = moe_align_block_size(
                    topk_ids=local_ids,
                    block_size=bs2,
                    num_experts=E,
                    expert_map=emap,
                    ignore_invalid_experts=True,
                )
            else:
                sorted2, experts2, padded2 = sorted1, experts1, padded1
            _humming_forward(
                self,
                "w13",
                locks,
                inputs=hidden_states,
                weight=w1,
                input_scale=a1q_scale,
                outputs=gate_up,
                sorted_ids=sorted1,
                expert_ids=experts1,
                num_tokens_padded=padded1,
                compute_config=self.compute_config_str,
                valid_shape_m=valid_shape_m,
                top_k=top_k,
                tuning_config=self.w13_tuning_config_str,
            )
            _act_quant(
                gate_up,
                down_in,
                down_scale,
                limit,
                local_ids=local_ids.view(-1),
                e_lo=lo,
                e_hi=hi,
            )
            _humming_forward(
                self,
                "w2",
                locks,
                inputs=down_in,
                weight=w2,
                input_scale=down_scale,
                input_scale_2=None,
                outputs=down_out,
                sorted_ids=sorted2,
                expert_ids=experts2,
                num_tokens_padded=padded2,
                compute_config=self.compute_config_str,
                valid_shape_m=valid_shape_m,
                top_k=1,
                tuning_config=self.w2_tuning_config_str,
            )

        halves = self._expert_halves(device)
        side = self._side_stream
        assert side is not None
        main = torch.cuda.current_stream()
        side.wait_stream(main)
        with torch.cuda.stream(side):
            half(*halves[1])
        half(*halves[0])
        main.wait_stream(side)
        _topk_reduce(down_out, local_ids, topk_weights, output)

    def _apply_grouped(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        valid_shape_m: int,
    ) -> None:
        """HummingGroupedExperts.apply (prequantized inputs) with the shape-class
        schedules and the own act-quant over the valid (local) rows only."""
        grouped = self._grouped
        M, top_k = topk_ids.shape
        buffers = grouped.prepare_buffers(workspace13, workspace2, M, top_k, activation)
        permuted = buffers["quanted_gate_up_input"]
        assert permuted.dtype == hidden_states.dtype
        inputs, input_scale, offsets, inv_perm, _ = moe_permute(
            hidden_states=hidden_states,
            a1q_scale=a1q_scale,
            topk_ids=topk_ids,
            n_expert=global_num_experts,
            n_local_expert=self.num_experts,
            expert_map=expert_map,
            permuted_hidden_states=permuted,
            scratch=grouped._get_permute_scratch(),
        )
        _humming_forward(
            grouped,
            "w13",
            grouped.locks,
            inputs=inputs,
            weight=w1,
            input_scale=input_scale,
            outputs=buffers["gate_up_output"],
            valid_shape_m=valid_shape_m,
            expert_layout=offsets,
            compute_config=grouped.compute_config_str,
            tuning_config=grouped.w13_tuning_config_str,
        )
        cfg2 = grouped.humming_configs["w2"]
        inter = cfg2.shape_k - cfg2.pad_shape_k
        down_scale = torch.empty(
            (M * top_k, inter // 128), dtype=torch.float32, device=hidden_states.device
        )
        assert self._limit is not None
        _act_quant(
            buffers["gate_up_output"],
            buffers["quanted_down_input"],
            down_scale,
            self._limit,
            num_valid=offsets[-1:],
        )
        _humming_forward(
            grouped,
            "w2",
            grouped.locks,
            inputs=buffers["quanted_down_input"],
            weight=w2,
            input_scale=down_scale,
            input_scale_2=None,
            outputs=buffers["down_output"],
            valid_shape_m=valid_shape_m,
            expert_layout=offsets,
            compute_config=grouped.compute_config_str,
            tuning_config=grouped.w2_tuning_config_str,
        )
        moe_unpermute(
            out=output,
            permuted_hidden_states=buffers["down_output"].view(*topk_ids.shape, -1),
            topk_weights=topk_weights,
            inv_permuted_idx=inv_perm,
            expert_first_token_offset=offsets,
        )


# --------------------------------------------------------------- fused_epilogue (c021)


def interleave_w13_rows(
    layer: torch.nn.Module, intermediate: int, block: int = 128
) -> None:
    """[E, 2I, ...] gate-then-up rows -> [gate_0 | up_0 | gate_1 | up_1 | ...] in
    `block`-row blocks, in place, for w13_weight and w13_weight_scale (checkpoint
    layout)."""
    for name in ("w13_weight", "w13_weight_scale"):
        t = getattr(layer, name).data
        E, rest = t.shape[0], t.shape[2:]
        gate = t[:, :intermediate].reshape(E, intermediate // block, block, *rest)
        up = t[:, intermediate:].reshape(E, intermediate // block, block, *rest)
        t.copy_(torch.stack([gate, up], dim=2).reshape(t.shape))


class HummingDsv41FusedEpilogueExperts(HummingIndexedExperts):
    """Indexed humming GEMMs with the activation and top-k sum in their epilogues."""

    # Mxfp4MoEMethod interleaves the checkpoint w13 rows before the humming conversion
    interleaves_w13_rows = True

    # kernel sets whose tile-config variants are built in this process
    _prepared: set[tuple] = set()

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config,
        max_num_tokens: int | None = None,
        num_dispatchers: int | None = None,
    ):
        super().__init__(moe_config, quant_config, max_num_tokens, num_dispatchers)
        self._limit = _activation_limit(self)
        if self._limit is None or not _uses_block_fp8_inputs(self):
            # the interleaved w13 layout cannot fall back to the production apply
            raise ValueError(
                "VLLM_DSV41_HUMMING_MOE=fused_epilogue needs a clamped-SwiGLU MoE with "
                "block-FP8 inputs and no biases"
            )
        if moe_config.intermediate_size_per_partition % 128:
            raise ValueError(
                "fused_epilogue needs the intermediate size in 128-row blocks"
            )
        self._side_stream: torch.cuda.Stream | None = None
        # most tokens one forward brings to the layer (the batches of all DP ranks),
        # which bounds the tile-config variants built at startup
        from vllm.config import get_current_vllm_config_or_none

        vllm_config = get_current_vllm_config_or_none()
        self._max_tokens: int | None = None
        if vllm_config is not None:
            self._max_tokens = (
                vllm_config.scheduler_config.max_num_batched_tokens
                * vllm_config.parallel_config.data_parallel_size
            )
        self._variants_ready = False

    def _variant_shape_ms(self, top_k: int) -> list[int]:
        """One valid_shape_m per distinct _schedules() result the layer can reach: the
        schedules only change at the tuning-table bounds and the prefill band bounds."""
        bounds = {0, 7000, 16000}
        for table in (self.w13_tuning_config, self.w2_tuning_config):
            for lo, hi, _ in table:
                bounds.update((lo, hi))
        if self._max_tokens is not None:
            limit = math.ceil(
                self._max_tokens * top_k * self.num_experts / self.global_num_experts
            )
        else:  # no config: up to the last finite table bound
            limit = max(b for b in bounds if b < (1 << 30)) + 1
        return sorted(b + 1 for b in bounds if b + 1 <= limit)

    def _prepare_all_variants(self, top_k: int, device: torch.device) -> None:
        """Builds every tile-config variant of the two kernels once per process, so no
        batch has to compile one while serving (a humming build takes 1.5-4 s, and
        with data or expert parallelism all ranks wait for it). Each process starts
        at a different variant; the others then load it from humming's disk cache."""
        from vllm.model_executor.layers.fused_moe.experts import (
            humming_dsv41_epilogue as epilogue,
        )

        cfg13 = self.humming_configs["w13"].to_str()
        cfg2 = self.humming_configs["w2"].to_str()
        key = (cfg13, cfg2, self.compute_config_str, self._limit, top_k, device.index)
        if key in HummingDsv41FusedEpilogueExperts._prepared:
            return
        variants: dict[str, tuple[dict, dict]] = {}
        for m in self._variant_shape_ms(top_k):
            c13, c2, _ = self._schedules(m)
            variants.setdefault(json.dumps([c13, c2], sort_keys=True), (c13, c2))
        todo = list(variants.values())
        index = device.index or 0
        start = index * len(todo) // max(1, torch.cuda.device_count())
        t0 = time.perf_counter()
        for c13, c2 in todo[start:] + todo[:start]:
            epilogue.prepare_fused_kernel(
                cfg13,
                self.compute_config_str,
                c13,
                epilogue.w13_defines(self._limit),
                device.index,
            )
            epilogue.prepare_fused_kernel(
                cfg2,
                self.compute_config_str,
                c2,
                epilogue.w2_defines(top_k),
                device.index,
            )
        HummingDsv41FusedEpilogueExperts._prepared.add(key)
        logger.info(
            "fused_epilogue: built %d tile-config variants on cuda:%d in %.1f s",
            len(todo),
            index,
            time.perf_counter() - t0,
        )

    @staticmethod
    def is_supported_config(
        cls, moe_config, weight_key, activation_key, activation_format
    ):
        # indexed GEMMs whether or not the layer is expert-parallel
        return mk.FusedMoEExpertsModular.is_supported_config(
            cls, moe_config, weight_key, activation_key, activation_format
        )

    def workspace_shapes(
        self,
        M: int,
        N: int,
        K: int,
        topk: int,
        global_num_experts: int,
        local_num_experts: int,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        activation: MoEActivation,
    ) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
        w13_config = self.humming_configs["w13"]
        w2_config = self.humming_configs["w2"]
        inter = w2_config.shape_k - w2_config.pad_shape_k
        hidden = w13_config.shape_k - w13_config.pad_shape_k
        assert isinstance(inter, int) and isinstance(hidden, int)
        # Fused w13 epilogue packs a2q [R, inter] (fp8) followed by
        # a2s [R, inter // 128] (fp32) into workspace2; w2 atomically
        # accumulates directly into output [M, hidden], so workspace13 is unused.
        bytes_per_route = inter + (inter // 128) * 4
        elem_size = self.moe_config.in_dtype.itemsize
        elems_per_route = (bytes_per_route + elem_size - 1) // elem_size
        return (0,), (M, topk * elems_per_route), (M, hidden)

    def _schedules(self, valid_shape_m: int) -> tuple[dict, dict, int]:
        """Tile configs of the fused w13 and atomic w2 GEMMs, and their block_m."""
        t13, t2 = self.w13_tuning_config, self.w2_tuning_config
        bs13 = _block_size(t13, valid_shape_m)
        bs2 = _block_size(t2, valid_shape_m)
        if bs13 <= 64:
            # decode: one block_m (the smaller production one) for both GEMMs, no
            # stream-K
            bm = min(bs13, bs2)
            c13, c2 = dict(_entry(t13, valid_shape_m)), dict(_entry(t2, valid_shape_m))
            for c in (c13, c2):
                c["block_shape"] = [bm] + list(c["block_shape"][1:])
                c["warp_shape"] = [bm] + list(c["warp_shape"][1:])
                c["use_stream_k"] = False
                # weight scales without TMA, no split WGMMA issue/wait (1.5-2% faster
                # GEMMs)
                c.update(use_tma_bs=False, wgmma_split_issue_wait=False)
        else:
            # prefill: 256-column tiles, block_m by estimated routed rows
            if valid_shape_m <= 7000:
                bm, st13, st2 = 80, 4, 4
            elif valid_shape_m <= 16000:
                bm, st13, st2 = 96, 4, 4
            else:
                bm, st13, st2 = 112, 3, 4
            c13, c2 = dict(_entry(t13, valid_shape_m)), dict(_entry(t2, valid_shape_m))
            for c, stages in ((c13, st13), (c2, st2)):
                c["block_shape"] = [bm, 256, c["block_shape"][2]]
                c["warp_shape"] = [bm, 32, c["warp_shape"][2]]
                c["num_stages"] = stages
                c["use_stream_k"] = False
            if (
                bm >= 112
            ):  # largest band: w13 consumer stage unroll 1, w2 scales without TMA
                c13.update(consumer_stage_unroll=1)
                c2.update(use_tma_bs=False)
        c13.update(
            block_shape=[bm, 256, c13["block_shape"][2]],
            warp_shape=[bm, 32, c13["warp_shape"][2]],
            use_stream_k=False,
            use_tma_c=False,
        )
        c2["use_tma_c"] = False  # both epilogues write C from shared memory themselves
        return c13, c2, bm

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ) -> None:
        if apply_router_weight_on_input or not _covered(
            activation,
            hidden_states,
            a1q_scale,
            expert_tokens_meta,
            supports_deferred_globalize=True,
        ):
            raise NotImplementedError(
                "VLLM_DSV41_HUMMING_MOE=fused_epilogue covers block-FP8 SiLU inputs"
            )
        from humming.ops.utils import init_humming_launcher

        from vllm.model_executor.layers.fused_moe.experts import (
            humming_dsv41_epilogue as epilogue,
        )

        assert a1q_scale is not None and self._limit is not None
        M, top_k = topk_ids.shape
        R = M * top_k
        E = self.num_experts
        device = hidden_states.device
        qc = self.quant_config
        cfg13, cfg2 = self.humming_configs["w13"], self.humming_configs["w2"]
        inter = cfg2.shape_k - cfg2.pad_shape_k
        if not self._variants_ready:
            self._prepare_all_variants(top_k, device)
            self._variants_ready = True
        valid_shape_m = self.estimate_local_valid_shape_m(topk_ids)
        c13, c2, bm = self._schedules(valid_shape_m)
        configs13 = epilogue.prepare_fused_kernel(
            cfg13.to_str(),
            self.compute_config_str,
            c13,
            epilogue.w13_defines(self._limit),
            device.index,
        )
        configs2 = epilogue.prepare_fused_kernel(
            cfg2.to_str(),
            self.compute_config_str,
            c2,
            epilogue.w2_defines(top_k),
            device.index,
        )
        init_humming_launcher()

        # the fused w13 epilogue writes q [R, I] e4m3, then scales [R, I/128] fp32, at
        # the start of workspace2 (disjoint from output/workspace13); the scales are
        # seeded with the router weights first
        fused_nbytes = R * (inter + (inter // 128) * 4)
        if not (workspace2.is_contiguous() and workspace2.nbytes >= fused_nbytes):
            raise ValueError(
                f"workspace2 must be contiguous with at least {fused_nbytes} bytes "
                f"(got shape={tuple(workspace2.shape)}, dtype={workspace2.dtype}, "
                f"contiguous={workspace2.is_contiguous()})"
            )
        raw = workspace2.view(-1).view(torch.uint8)[:fused_nbytes]
        a2q = raw[: R * inter].view(torch.float8_e4m3fn).view(R, inter)
        a2s = raw[R * inter :].view(torch.float32).view(R, inter // 128)

        sorted_ids, expert_ids, padded = _route_buffers(R, E, bm, device)

        # the routing alignment runs on a side stream, concurrent with zeroing and
        # seeding
        if self._side_stream is None:
            self._side_stream = torch.cuda.Stream(device=device)
        side = self._side_stream
        main = torch.cuda.current_stream()
        side.wait_stream(main)
        with torch.cuda.stream(side):
            _align_routes(
                topk_ids,
                expert_map,
                expert_tokens_meta,
                E,
                self.global_num_experts,
                bm,
                (sorted_ids, expert_ids, padded),
            )
        # the w2 epilogue accumulates into output (rows without a local route stay 0)
        # and the
        # w13 epilogue multiplies its group scales into the seeded router weights
        num_valid = (
            expert_tokens_meta.psum_recv_per_rank[-1:]
            if (
                expert_tokens_meta is not None
                and expert_tokens_meta.psum_recv_per_rank is not None
            )
            else None
        )
        _zero_and_seed(output, topk_weights, a2s, num_valid=num_valid)
        main.wait_stream(side)

        # raw packs a2q [R, I] e4m3 + a2s [R, I/128] fp32 in workspace2 instead of
        # [R, 2 * I] bf16, so call the op directly to bypass the launcher's output
        # shape check (as w2 does below).
        torch.ops.humming.launch_kernel.out(
            configs13,
            hidden_states,
            w1,
            qc.w1_scale,
            qc.g1_alphas,
            a1q_scale,
            None,
            qc.w1_zp,
            None,
            raw,
            sorted_ids,
            expert_ids,
            padded,
            None,
            self.locks,
            top_k,
            valid_shape_m,
            False,
        )
        # output is [M, H], not the [R, H] the launcher's indexed shape check expects,
        # so the
        # op is called directly with the arguments humming_forward would pass
        torch.ops.humming.launch_kernel.out(
            configs2,
            a2q,
            w2,
            qc.w2_scale,
            qc.g2_alphas,
            a2s,
            None,
            qc.w2_zp,
            None,
            output,
            sorted_ids,
            expert_ids,
            padded,
            None,
            self.locks,
            1,
            valid_shape_m,
            False,
        )


# ------------------------------------------------------------------------- selection

_IMPLS = {
    "shape_class": HummingDsv41ShapeClassExperts,
    "fused_epilogue": HummingDsv41FusedEpilogueExperts,
}


def maybe_dsv41_humming_experts(
    experts_cls: type[mk.FusedMoEExperts] | None, moe_config: FusedMoEConfig
) -> type[mk.FusedMoEExperts] | None:
    """The VLLM_DSV41_HUMMING_MOE experts class instead of the production one."""
    impl = envs.VLLM_DSV41_HUMMING_MOE
    if not impl:
        return experts_cls
    if impl not in _IMPLS:
        raise ValueError(
            f"VLLM_DSV41_HUMMING_MOE={impl!r}: expected one of {list(_IMPLS)}"
        )
    if not (
        current_platform.is_device_capability(90)
        and experts_cls in (HummingIndexedExperts, HummingGroupedExperts)
        and moe_config.activation == MoEActivation.SILU
    ):
        logger.warning_once(
            "VLLM_DSV41_HUMMING_MOE=%s ignored: needs SM90, the standard-format "
            "humming "
            "experts and a SiLU MoE (got %s)",
            impl,
            getattr(experts_cls, "__name__", None),
        )
        return experts_cls
    logger.info_once("Using %s for the DeepSeek-V4.1 MXFP4 MoE", _IMPLS[impl].__name__)
    return _IMPLS[impl]
