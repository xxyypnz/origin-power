# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F
from torch import Tensor

from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8Dynamic128Sym
from vllm.model_executor.warmup.jit_warmup import kernel_launcher
from vllm.model_executor.warmup.jit_warmup_triton_helper import (
    LaunchSpec,
    TritonWarmupTensor,
    VllmTritonJitKernel,
)
from vllm.triton_utils import tl, triton
from vllm.utils.deep_gemm import get_tma_aligned_size
from vllm.utils.math_utils import next_power_of_2
from vllm.utils.torch_utils import direct_register_custom_op


@triton.jit
def _rmsnorm_nw_kernel(
    x_ptr,
    out_ptr,
    stride_row,
    D,
    eps,
    RBLOCK: tl.constexpr,
):
    """Weight-free RMSNorm Triton kernel: out = x * rsqrt(mean(x², -1) + eps)."""
    row = tl.program_id(0)
    cols = tl.arange(0, RBLOCK)
    mask = cols < D

    x = tl.load(
        x_ptr + row * stride_row + cols,
        mask=mask,
        other=0.0,
        eviction_policy="evict_first",
    ).to(tl.float32)

    var = tl.sum(x * x, 0) / D
    rstd = tl.rsqrt(var + eps)

    out = (x * rstd).to(out_ptr.dtype.element_ty)
    tl.store(out_ptr + row * D + cols, out, mask=mask, eviction_policy="evict_first")


def rmsnorm_nw(x: Tensor, eps: float) -> Tensor:
    """Weight-free RMSNorm over the last dimension.

    Treats *x* as ``[num_rows, D]`` where ``num_rows = product(shape[:-1])``.
    Returns a contiguous tensor with the same shape and dtype as *x*.
    """
    orig_shape = x.shape
    D = orig_shape[-1]
    x_2d = x.reshape(-1, D)
    num_rows = x_2d.shape[0]

    out = torch.empty_like(x_2d)
    RBLOCK = triton.next_power_of_2(D)

    _rmsnorm_nw_kernel[(num_rows,)](
        x_2d,
        out,
        x_2d.stride(0),
        D,
        eps,
        RBLOCK=RBLOCK,
        num_warps=1 if RBLOCK <= 512 else (4 if RBLOCK <= 4096 else 8),
    )
    return out.view(orig_shape)


@triton.jit
def _hc_head_reduce_store_kernel(
    pre_ptr,
    x_ptr,
    out_ptr,
    hidden_size: tl.constexpr,
    hc_mult: tl.constexpr,
    pre_stride_t: tl.constexpr,
    pre_stride_m: tl.constexpr,
    x_stride_t: tl.constexpr,
    x_stride_m: tl.constexpr,
    x_stride_h: tl.constexpr,
    out_stride_t: tl.constexpr,
    out_stride_h: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    token_idx = tl.program_id(0).to(tl.int64)
    block_idx = tl.program_id(1)
    offsets = block_idx * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = offsets < hidden_size

    acc = tl.zeros((BLOCK_H,), dtype=tl.float32)
    for mix_idx in tl.static_range(0, hc_mult):
        pre = tl.load(pre_ptr + token_idx * pre_stride_t + mix_idx * pre_stride_m).to(
            tl.float32
        )
        x = tl.load(
            x_ptr
            + token_idx * x_stride_t
            + mix_idx * x_stride_m
            + offsets * x_stride_h,
            mask=mask,
            other=0.0,
        ).to(tl.float32)
        acc += pre * x

    tl.store(
        out_ptr + token_idx * out_stride_t + offsets * out_stride_h,
        acc,
        mask=mask,
    )


def hc_collapse_triton(x: Tensor, pre_mix: Tensor) -> Tensor:
    """Collapse BF16 residual streams with FP32 pre-mix coefficients."""
    assert x.ndim == 3 and x.dtype == torch.bfloat16
    num_tokens, hc_mult, hidden_size = x.shape
    assert pre_mix.shape == (num_tokens, hc_mult)
    assert pre_mix.dtype == torch.float32
    out = torch.empty(num_tokens, hidden_size, dtype=x.dtype, device=x.device)
    if num_tokens == 0:
        return out

    block_h = 1024
    _hc_head_reduce_store_kernel[(num_tokens, triton.cdiv(hidden_size, block_h))](
        pre_mix,
        x,
        out,
        hidden_size,
        hc_mult,
        pre_mix.stride(0),
        pre_mix.stride(1),
        x.stride(0),
        x.stride(1),
        x.stride(2),
        out.stride(0),
        out.stride(1),
        BLOCK_H=block_h,
        num_warps=4,
        # Preserve the separate FP32 multiply and sum in the Torch reference.
        enable_fp_fusion=False,
    )
    return out


def _hc_collapse_triton_fake(x: Tensor, pre_mix: Tensor) -> Tensor:
    return torch.empty(x.shape[0], x.shape[2], dtype=x.dtype, device=x.device)


@triton.jit
def _mhc_post_stream(post_mix_ptr, comb_mix_ptr, t, j, xt, f0, f1, f2, f3):
    comb = comb_mix_ptr + t * 16 + j  # comb is [source h, destination j]
    return (
        tl.load(post_mix_ptr + t * 4 + j) * xt
        + tl.load(comb) * f0
        + tl.load(comb + 4) * f1
        + tl.load(comb + 8) * f2
        + tl.load(comb + 12) * f3
    ).to(tl.bfloat16)


@triton.jit
def _mhc_tile_post_collapse(
    res_t,
    out_res_t,
    x_t,
    cols,
    H: tl.constexpr,
    EXACT: tl.constexpr,
    p0,
    p1,
    p2,
    p3,
    c00,
    c10,
    c20,
    c30,
    c01,
    c11,
    c21,
    c31,
    c02,
    c12,
    c22,
    c32,
    c03,
    c13,
    c23,
    c33,
    pre0,
    pre1,
    pre2,
    pre3,
):
    if EXACT:
        f0 = tl.load(res_t + cols, eviction_policy="evict_first").to(tl.float32)
        f1 = tl.load(res_t + H + cols, eviction_policy="evict_first").to(tl.float32)
        f2 = tl.load(res_t + 2 * H + cols, eviction_policy="evict_first").to(tl.float32)
        f3 = tl.load(res_t + 3 * H + cols, eviction_policy="evict_first").to(tl.float32)
        xt = tl.load(x_t + cols, eviction_policy="evict_first").to(tl.float32)
    else:
        m = cols < H
        f0 = tl.load(res_t + cols, mask=m, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )
        f1 = tl.load(
            res_t + H + cols, mask=m, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        f2 = tl.load(
            res_t + 2 * H + cols, mask=m, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        f3 = tl.load(
            res_t + 3 * H + cols, mask=m, other=0.0, eviction_policy="evict_first"
        ).to(tl.float32)
        xt = tl.load(x_t + cols, mask=m, other=0.0, eviction_policy="evict_first").to(
            tl.float32
        )

    g0 = (p0 * xt + c00 * f0 + c10 * f1 + c20 * f2 + c30 * f3).to(tl.bfloat16)
    if EXACT:
        tl.store(out_res_t + cols, g0, eviction_policy="evict_first")
    else:
        tl.store(out_res_t + cols, g0, mask=m, eviction_policy="evict_first")
    x1 = pre0 * g0.to(tl.float32)

    g1 = (p1 * xt + c01 * f0 + c11 * f1 + c21 * f2 + c31 * f3).to(tl.bfloat16)
    if EXACT:
        tl.store(out_res_t + H + cols, g1, eviction_policy="evict_first")
    else:
        tl.store(out_res_t + H + cols, g1, mask=m, eviction_policy="evict_first")
    x1 = x1 + pre1 * g1.to(tl.float32)

    g2 = (p2 * xt + c02 * f0 + c12 * f1 + c22 * f2 + c32 * f3).to(tl.bfloat16)
    if EXACT:
        tl.store(out_res_t + 2 * H + cols, g2, eviction_policy="evict_first")
    else:
        tl.store(out_res_t + 2 * H + cols, g2, mask=m, eviction_policy="evict_first")
    x1 = x1 + pre2 * g2.to(tl.float32)

    g3 = (p3 * xt + c03 * f0 + c13 * f1 + c23 * f2 + c33 * f3).to(tl.bfloat16)
    if EXACT:
        tl.store(out_res_t + 3 * H + cols, g3, eviction_policy="evict_first")
    else:
        tl.store(out_res_t + 3 * H + cols, g3, mask=m, eviction_policy="evict_first")
    x1 = x1 + pre3 * g3.to(tl.float32)

    return x1.to(tl.bfloat16)


@triton.jit
def _mhc_post_collapse_rms_norm_kernel(
    residual_ptr,
    x_ptr,
    post_mix_ptr,
    comb_mix_ptr,
    pre_mix_ptr,
    weight_ptr,
    residual_out_ptr,
    out_ptr,
    norm_eps,
    H: tl.constexpr,
    CHUNK_H: tl.constexpr,
):
    """Tiled zero-spill fused mHC post-mix + collapse + RMSNorm.

    Avoids the 37.5% dead-lane waste and register spill of BLOCK_H=8192 for
    H=5120 by tiling into 5 exact 1024-wide chunks held in registers (~2x faster
    on SM90 with identical FP32 math and BF16 rounding).
    """
    t = tl.program_id(0).to(tl.int64)
    p0 = tl.load(post_mix_ptr + t * 4 + 0)
    p1 = tl.load(post_mix_ptr + t * 4 + 1)
    p2 = tl.load(post_mix_ptr + t * 4 + 2)
    p3 = tl.load(post_mix_ptr + t * 4 + 3)

    comb_base = comb_mix_ptr + t * 16
    c00 = tl.load(comb_base + 0)
    c10 = tl.load(comb_base + 4)
    c20 = tl.load(comb_base + 8)
    c30 = tl.load(comb_base + 12)
    c01 = tl.load(comb_base + 1)
    c11 = tl.load(comb_base + 5)
    c21 = tl.load(comb_base + 9)
    c31 = tl.load(comb_base + 13)
    c02 = tl.load(comb_base + 2)
    c12 = tl.load(comb_base + 6)
    c22 = tl.load(comb_base + 10)
    c32 = tl.load(comb_base + 14)
    c03 = tl.load(comb_base + 3)
    c13 = tl.load(comb_base + 7)
    c23 = tl.load(comb_base + 11)
    c33 = tl.load(comb_base + 15)

    pre_base = pre_mix_ptr + t * 4
    pre0 = tl.load(pre_base + 0)
    pre1 = tl.load(pre_base + 1)
    pre2 = tl.load(pre_base + 2)
    pre3 = tl.load(pre_base + 3)

    res_t = residual_ptr + t * 4 * H
    out_res_t = residual_out_ptr + t * 4 * H
    x_t = x_ptr + t * H
    out_t = out_ptr + t * H

    offs = tl.arange(0, CHUNK_H)
    if H == 5120 and CHUNK_H == 1024:
        # Single-pass HBM fast path: keep all 5 collapsed BF16 chunks in regs.
        x0 = _mhc_tile_post_collapse(
            res_t, out_res_t, x_t, offs, H, True,
            p0, p1, p2, p3,
            c00, c10, c20, c30, c01, c11, c21, c31,
            c02, c12, c22, c32, c03, c13, c23, c33,
            pre0, pre1, pre2, pre3,
        )
        x1 = _mhc_tile_post_collapse(
            res_t, out_res_t, x_t, 1024 + offs, H, True,
            p0, p1, p2, p3,
            c00, c10, c20, c30, c01, c11, c21, c31,
            c02, c12, c22, c32, c03, c13, c23, c33,
            pre0, pre1, pre2, pre3,
        )
        x2 = _mhc_tile_post_collapse(
            res_t, out_res_t, x_t, 2048 + offs, H, True,
            p0, p1, p2, p3,
            c00, c10, c20, c30, c01, c11, c21, c31,
            c02, c12, c22, c32, c03, c13, c23, c33,
            pre0, pre1, pre2, pre3,
        )
        x3 = _mhc_tile_post_collapse(
            res_t, out_res_t, x_t, 3072 + offs, H, True,
            p0, p1, p2, p3,
            c00, c10, c20, c30, c01, c11, c21, c31,
            c02, c12, c22, c32, c03, c13, c23, c33,
            pre0, pre1, pre2, pre3,
        )
        x4 = _mhc_tile_post_collapse(
            res_t, out_res_t, x_t, 4096 + offs, H, True,
            p0, p1, p2, p3,
            c00, c10, c20, c30, c01, c11, c21, c31,
            c02, c12, c22, c32, c03, c13, c23, c33,
            pre0, pre1, pre2, pre3,
        )
        x0f = x0.to(tl.float32)
        x1f = x1.to(tl.float32)
        x2f = x2.to(tl.float32)
        x3f = x3.to(tl.float32)
        x4f = x4.to(tl.float32)
        ss = (
            tl.sum(x0f * x0f, 0)
            + tl.sum(x1f * x1f, 0)
            + tl.sum(x2f * x2f, 0)
            + tl.sum(x3f * x3f, 0)
            + tl.sum(x4f * x4f, 0)
        )
        rstd = tl.math.rsqrt(ss * (1.0 / H) + norm_eps)
        tl.store(
            out_t + offs,
            ((x0f * rstd) * tl.load(weight_ptr + offs).to(tl.float32)).to(tl.bfloat16),
        )
        tl.store(
            out_t + 1024 + offs,
            ((x1f * rstd) * tl.load(weight_ptr + 1024 + offs).to(tl.float32)).to(
                tl.bfloat16
            ),
        )
        tl.store(
            out_t + 2048 + offs,
            ((x2f * rstd) * tl.load(weight_ptr + 2048 + offs).to(tl.float32)).to(
                tl.bfloat16
            ),
        )
        tl.store(
            out_t + 3072 + offs,
            ((x3f * rstd) * tl.load(weight_ptr + 3072 + offs).to(tl.float32)).to(
                tl.bfloat16
            ),
        )
        tl.store(
            out_t + 4096 + offs,
            ((x4f * rstd) * tl.load(weight_ptr + 4096 + offs).to(tl.float32)).to(
                tl.bfloat16
            ),
        )
        return

    # General tiled fallback for arbitrary hidden sizes H.
    NUM_CHUNKS: tl.constexpr = (H + CHUNK_H - 1) // CHUNK_H
    EXACT: tl.constexpr = (H % CHUNK_H) == 0
    sum_sq = 0.0
    for ci in tl.static_range(NUM_CHUNKS):
        cols = ci * CHUNK_H + offs
        x1_bf16 = _mhc_tile_post_collapse(
            res_t, out_res_t, x_t, cols, H, EXACT,
            p0, p1, p2, p3,
            c00, c10, c20, c30, c01, c11, c21, c31,
            c02, c12, c22, c32, c03, c13, c23, c33,
            pre0, pre1, pre2, pre3,
        )
        if EXACT:
            tl.store(out_t + cols, x1_bf16)
            x1f = x1_bf16.to(tl.float32)
        else:
            m = cols < H
            tl.store(out_t + cols, x1_bf16, mask=m)
            x1f = tl.where(m, x1_bf16.to(tl.float32), 0.0)
        sum_sq += tl.sum(x1f * x1f, 0)

    rstd = tl.math.rsqrt(sum_sq * (1.0 / H) + norm_eps)
    for ci in tl.static_range(NUM_CHUNKS):
        cols = ci * CHUNK_H + offs
        if EXACT:
            x1f = tl.load(out_t + cols).to(tl.float32)
            w = tl.load(weight_ptr + cols).to(tl.float32)
            tl.store(out_t + cols, ((x1f * rstd) * w).to(tl.bfloat16))
        else:
            m = cols < H
            x1f = tl.load(out_t + cols, mask=m, other=0.0).to(tl.float32)
            w = tl.load(weight_ptr + cols, mask=m, other=0.0).to(tl.float32)
            tl.store(out_t + cols, ((x1f * rstd) * w).to(tl.bfloat16), mask=m)


def _mhc_post_collapse_chunk_h(hidden_size: int) -> int:
    return min(1024, next_power_of_2(hidden_size))


class MHCPostCollapseRMSNormKernel(
    VllmTritonJitKernel["MHCPostCollapseRMSNormKernel.CompileKey"]
):
    @dataclass(frozen=True)
    class CompileKey:
        hidden_size: int
        chunk_h: int
        weight_dtype: torch.dtype

    kernel = staticmethod(_mhc_post_collapse_rms_norm_kernel)

    def dispatch(  # type: ignore[override]
        self, *, hidden_size: int, weight_dtype: torch.dtype
    ) -> CompileKey:
        return self.CompileKey(
            hidden_size=hidden_size,
            chunk_h=_mhc_post_collapse_chunk_h(hidden_size),
            weight_dtype=weight_dtype,
        )

    def get_warmup_keys(
        self, *, hidden_size: int, weight_dtype: torch.dtype
    ) -> list[CompileKey]:
        return self._trace_dispatch(self.dispatch)(
            hidden_size=hidden_size, weight_dtype=weight_dtype
        )

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        H = compile_key.hidden_size
        return dict(
            residual=TritonWarmupTensor(torch.bfloat16, shape=(1, 4, H)),
            x=TritonWarmupTensor(torch.bfloat16, shape=(1, H)),
            post_mix=TritonWarmupTensor(torch.float32, shape=(1, 4, 1)),
            comb_mix=TritonWarmupTensor(torch.float32, shape=(1, 4, 4)),
            pre_mix=TritonWarmupTensor(torch.float32, shape=(1, 4)),
            weight=TritonWarmupTensor(compile_key.weight_dtype, shape=(H,)),
            residual_out=TritonWarmupTensor(torch.bfloat16, shape=(1, 4, H)),
            out=TritonWarmupTensor(torch.bfloat16, shape=(1, H)),
            norm_eps=1e-6,
        )

    @kernel_launcher
    def __call__(
        self,
        residual: Tensor,
        x: Tensor,
        post_mix: Tensor,
        comb_mix: Tensor,
        pre_mix: Tensor,
        weight: Tensor,
        residual_out: Tensor,
        out: Tensor,
        norm_eps: float,
    ) -> LaunchSpec:
        H = residual.shape[2]
        chunk_h = _mhc_post_collapse_chunk_h(H)
        num_warps = 8 if H == 5120 else (4 if chunk_h >= 512 else 2)
        return (residual.shape[0],), dict(H=H, CHUNK_H=chunk_h, num_warps=num_warps)


MHC_POST_COLLAPSE_RMS_NORM_KERNEL = MHCPostCollapseRMSNormKernel()


def mhc_post_collapse_rms_norm_triton(
    residual: Tensor,
    sublayer_out: Tensor,
    post_layer_mix: Tensor,
    comb_res_mix: Tensor,
    pre_mix: Tensor,
    norm_weight: Tensor,
    norm_eps: float,
) -> tuple[Tensor, Tensor]:
    """The layer-input half of a delayed mHC seam, without the gate projection.

    Applies the post block and returns the new residual and the RMSNorm of its
    collapse with the carried ``pre_mix``, which is what
    ``mhc_fused_post_pre_delayed_rms_norm_aiter`` returns besides the gates.

    Args:
        residual: [T, 4, H] bf16 residual streams entering the seam.
        sublayer_out: [T, H] bf16 output of the sublayer before the seam.
        post_layer_mix: [T, 4, 1] fp32 post gate of the previous seam.
        comb_res_mix: [T, 4, 4] fp32 residual comb of the previous seam.
        pre_mix: [T, 4] fp32 pre gate carried from the previous seam.
        norm_weight: [H] RMSNorm weight.
        norm_eps: RMSNorm epsilon.

    Returns:
        The [T, 4, H] bf16 new residual and the [T, H] bf16 layer input.

    """
    T, hc_mult, H = residual.shape
    assert hc_mult == 4 and residual.dtype == torch.bfloat16
    residual_out = torch.empty_like(residual)
    out = torch.empty(T, H, dtype=residual.dtype, device=residual.device)
    if T:
        MHC_POST_COLLAPSE_RMS_NORM_KERNEL(
            residual.contiguous(),
            sublayer_out.contiguous(),
            post_layer_mix.contiguous(),
            comb_res_mix.contiguous(),
            pre_mix.contiguous(),
            norm_weight,
            residual_out,
            out,
            norm_eps,
        )
    return residual_out, out


@triton.jit
def _quant_k128_ue8m0_chunk(
    y_bf16,
    q_ptr,
    s_ptr,
    s_row_ptr,
    row,
    group_base,
    m_aligned,
    NUM_GROUPS: tl.constexpr,
    CHUNK_H: tl.constexpr,
    WRITE_ROW_SCALE: tl.constexpr,
):
    """Bit-exact SM90 DeepGEMM K128 FLOAT32_CEIL_UE8M0 quant of a BF16 chunk."""
    NUM_G: tl.constexpr = CHUNK_H // 128
    y_f32 = y_bf16.to(tl.float32)
    grouped = tl.reshape(y_f32, (NUM_G, 128))
    eps_f32 = tl.full((1,), 1e-10, tl.float32)
    max_f32 = tl.full((1,), 448.0, tl.float32)
    amax = tl.maximum(tl.max(tl.abs(grouped), axis=1), eps_f32)
    y_s = tl.maximum(tl.abs(amax / max_f32), eps_f32).to(tl.float32)
    bits = y_s.to(tl.uint32, bitcast=True)
    exp_bits = (bits >> 23) & 0xFF
    mant_bits = bits & 0x7FFFFF
    bump = tl.where(mant_bits != 0, 1, 0).to(tl.uint32)
    y_s = (((exp_bits + bump) << 23).to(tl.uint32)).to(tl.float32, bitcast=True)
    inv_y = (tl.full((1,), 1.0, tl.float32) / y_s).to(tl.float32)
    q = tl.reshape(
        tl.clamp(grouped * inv_y[:, None], -448.0, 448.0), (CHUNK_H,)
    ).to(tl.float8e4nv)
    tl.store(q_ptr + tl.arange(0, CHUNK_H), q)
    g_offs = tl.arange(0, NUM_G)
    tl.store(s_ptr + (group_base + g_offs).to(tl.int64) * m_aligned + row, y_s)
    if WRITE_ROW_SCALE:
        tl.store(s_row_ptr + row * NUM_GROUPS + group_base + g_offs, y_s)


@triton.jit(do_not_specialize=["m_aligned"])
def _mhc_post_collapse_rms_norm_quant_fp8_kernel(
    residual_ptr,
    x_ptr,
    post_mix_ptr,
    comb_mix_ptr,
    pre_mix_ptr,
    weight_ptr,
    residual_out_ptr,
    out_ptr,
    q_out_ptr,
    s_out_ptr,
    s_row_out_ptr,
    m_aligned,
    norm_eps,
    H: tl.constexpr,
    CHUNK_H: tl.constexpr,
    WRITE_BF16: tl.constexpr,
    WRITE_ROW_SCALE: tl.constexpr,
):
    """Tiled zero-spill fused mHC post-mix + collapse + RMSNorm + K128 FP8 quant.

    Emits SM90 DeepGEMM column-major TMA-aligned FLOAT32_CEIL_UE8M0 scales
    directly from registers (and optionally matching row-major scales for MoE
    dispatch), eliminating standalone per_token_group_quant launches and (when
    WRITE_BF16=False) the [T, H] BF16 HBM round-trip.
    """
    t = tl.program_id(0).to(tl.int64)
    m_aligned_i64 = m_aligned.to(tl.int64)
    NUM_GROUPS: tl.constexpr = H // 128
    p0 = tl.load(post_mix_ptr + t * 4 + 0)
    p1 = tl.load(post_mix_ptr + t * 4 + 1)
    p2 = tl.load(post_mix_ptr + t * 4 + 2)
    p3 = tl.load(post_mix_ptr + t * 4 + 3)

    comb_base = comb_mix_ptr + t * 16
    c00 = tl.load(comb_base + 0)
    c10 = tl.load(comb_base + 4)
    c20 = tl.load(comb_base + 8)
    c30 = tl.load(comb_base + 12)
    c01 = tl.load(comb_base + 1)
    c11 = tl.load(comb_base + 5)
    c21 = tl.load(comb_base + 9)
    c31 = tl.load(comb_base + 13)
    c02 = tl.load(comb_base + 2)
    c12 = tl.load(comb_base + 6)
    c22 = tl.load(comb_base + 10)
    c32 = tl.load(comb_base + 14)
    c03 = tl.load(comb_base + 3)
    c13 = tl.load(comb_base + 7)
    c23 = tl.load(comb_base + 11)
    c33 = tl.load(comb_base + 15)

    pre_base = pre_mix_ptr + t * 4
    pre0 = tl.load(pre_base + 0)
    pre1 = tl.load(pre_base + 1)
    pre2 = tl.load(pre_base + 2)
    pre3 = tl.load(pre_base + 3)

    res_t = residual_ptr + t * 4 * H
    out_res_t = residual_out_ptr + t * 4 * H
    x_t = x_ptr + t * H
    out_t = out_ptr + t * H
    q_t = q_out_ptr + t * H

    offs = tl.arange(0, CHUNK_H)
    if H == 5120 and CHUNK_H == 1024:
        x0 = _mhc_tile_post_collapse(
            res_t, out_res_t, x_t, offs, H, True,
            p0, p1, p2, p3,
            c00, c10, c20, c30, c01, c11, c21, c31,
            c02, c12, c22, c32, c03, c13, c23, c33,
            pre0, pre1, pre2, pre3,
        )
        x1 = _mhc_tile_post_collapse(
            res_t, out_res_t, x_t, 1024 + offs, H, True,
            p0, p1, p2, p3,
            c00, c10, c20, c30, c01, c11, c21, c31,
            c02, c12, c22, c32, c03, c13, c23, c33,
            pre0, pre1, pre2, pre3,
        )
        x2 = _mhc_tile_post_collapse(
            res_t, out_res_t, x_t, 2048 + offs, H, True,
            p0, p1, p2, p3,
            c00, c10, c20, c30, c01, c11, c21, c31,
            c02, c12, c22, c32, c03, c13, c23, c33,
            pre0, pre1, pre2, pre3,
        )
        x3 = _mhc_tile_post_collapse(
            res_t, out_res_t, x_t, 3072 + offs, H, True,
            p0, p1, p2, p3,
            c00, c10, c20, c30, c01, c11, c21, c31,
            c02, c12, c22, c32, c03, c13, c23, c33,
            pre0, pre1, pre2, pre3,
        )
        x4 = _mhc_tile_post_collapse(
            res_t, out_res_t, x_t, 4096 + offs, H, True,
            p0, p1, p2, p3,
            c00, c10, c20, c30, c01, c11, c21, c31,
            c02, c12, c22, c32, c03, c13, c23, c33,
            pre0, pre1, pre2, pre3,
        )
        x0f = x0.to(tl.float32)
        x1f = x1.to(tl.float32)
        x2f = x2.to(tl.float32)
        x3f = x3.to(tl.float32)
        x4f = x4.to(tl.float32)
        ss = (
            tl.sum(x0f * x0f, 0)
            + tl.sum(x1f * x1f, 0)
            + tl.sum(x2f * x2f, 0)
            + tl.sum(x3f * x3f, 0)
            + tl.sum(x4f * x4f, 0)
        )
        rstd = tl.math.rsqrt(ss * (1.0 / H) + norm_eps)

        y0 = ((x0f * rstd) * tl.load(weight_ptr + offs).to(tl.float32)).to(tl.bfloat16)
        if WRITE_BF16:
            tl.store(out_t + offs, y0)
        _quant_k128_ue8m0_chunk(
            y0,
            q_t,
            s_out_ptr,
            s_row_out_ptr,
            t,
            0,
            m_aligned_i64,
            NUM_GROUPS,
            CHUNK_H,
            WRITE_ROW_SCALE,
        )

        y1 = ((x1f * rstd) * tl.load(weight_ptr + 1024 + offs).to(tl.float32)).to(
            tl.bfloat16
        )
        if WRITE_BF16:
            tl.store(out_t + 1024 + offs, y1)
        _quant_k128_ue8m0_chunk(
            y1,
            q_t + 1024,
            s_out_ptr,
            s_row_out_ptr,
            t,
            8,
            m_aligned_i64,
            NUM_GROUPS,
            CHUNK_H,
            WRITE_ROW_SCALE,
        )

        y2 = ((x2f * rstd) * tl.load(weight_ptr + 2048 + offs).to(tl.float32)).to(
            tl.bfloat16
        )
        if WRITE_BF16:
            tl.store(out_t + 2048 + offs, y2)
        _quant_k128_ue8m0_chunk(
            y2,
            q_t + 2048,
            s_out_ptr,
            s_row_out_ptr,
            t,
            16,
            m_aligned_i64,
            NUM_GROUPS,
            CHUNK_H,
            WRITE_ROW_SCALE,
        )

        y3 = ((x3f * rstd) * tl.load(weight_ptr + 3072 + offs).to(tl.float32)).to(
            tl.bfloat16
        )
        if WRITE_BF16:
            tl.store(out_t + 3072 + offs, y3)
        _quant_k128_ue8m0_chunk(
            y3,
            q_t + 3072,
            s_out_ptr,
            s_row_out_ptr,
            t,
            24,
            m_aligned_i64,
            NUM_GROUPS,
            CHUNK_H,
            WRITE_ROW_SCALE,
        )

        y4 = ((x4f * rstd) * tl.load(weight_ptr + 4096 + offs).to(tl.float32)).to(
            tl.bfloat16
        )
        if WRITE_BF16:
            tl.store(out_t + 4096 + offs, y4)
        _quant_k128_ue8m0_chunk(
            y4,
            q_t + 4096,
            s_out_ptr,
            s_row_out_ptr,
            t,
            32,
            m_aligned_i64,
            NUM_GROUPS,
            CHUNK_H,
            WRITE_ROW_SCALE,
        )
        return

    # General tiled fallback for H % CHUNK_H == 0 and CHUNK_H % 128 == 0.
    NUM_CHUNKS: tl.constexpr = H // CHUNK_H
    GROUPS_PER_CHUNK: tl.constexpr = CHUNK_H // 128
    sum_sq = 0.0
    for ci in tl.static_range(NUM_CHUNKS):
        cols = ci * CHUNK_H + offs
        x1_bf16 = _mhc_tile_post_collapse(
            res_t, out_res_t, x_t, cols, H, True,
            p0, p1, p2, p3,
            c00, c10, c20, c30, c01, c11, c21, c31,
            c02, c12, c22, c32, c03, c13, c23, c33,
            pre0, pre1, pre2, pre3,
        )
        tl.store(out_t + cols, x1_bf16)
        x1f = x1_bf16.to(tl.float32)
        sum_sq += tl.sum(x1f * x1f, 0)

    rstd = tl.math.rsqrt(sum_sq * (1.0 / H) + norm_eps)
    for ci in tl.static_range(NUM_CHUNKS):
        cols = ci * CHUNK_H + offs
        x1f = tl.load(out_t + cols).to(tl.float32)
        w = tl.load(weight_ptr + cols).to(tl.float32)
        y_bf16 = ((x1f * rstd) * w).to(tl.bfloat16)
        if WRITE_BF16:
            tl.store(out_t + cols, y_bf16)
        _quant_k128_ue8m0_chunk(
            y_bf16,
            q_t + ci * CHUNK_H,
            s_out_ptr,
            s_row_out_ptr,
            t,
            ci * GROUPS_PER_CHUNK,
            m_aligned_i64,
            NUM_GROUPS,
            CHUNK_H,
            WRITE_ROW_SCALE,
        )


def _mhc_post_collapse_quant_chunk_h(hidden_size: int) -> int:
    if hidden_size == 5120:
        return 1024
    for candidate in (1024, 512, 256, 128):
        if hidden_size % candidate == 0:
            return candidate
    raise ValueError(f"hidden_size={hidden_size} must be a multiple of 128")


class MHCPostCollapseRMSNormQuantFp8Kernel(
    VllmTritonJitKernel["MHCPostCollapseRMSNormQuantFp8Kernel.CompileKey"]
):
    @dataclass(frozen=True)
    class CompileKey:
        hidden_size: int
        chunk_h: int
        weight_dtype: torch.dtype
        write_bf16: bool
        write_row_scale: bool = False

    kernel = staticmethod(_mhc_post_collapse_rms_norm_quant_fp8_kernel)

    def dispatch(  # type: ignore[override]
        self,
        *,
        hidden_size: int,
        weight_dtype: torch.dtype,
        write_bf16: bool,
        write_row_scale: bool = False,
    ) -> CompileKey:
        return self.CompileKey(
            hidden_size=hidden_size,
            chunk_h=_mhc_post_collapse_quant_chunk_h(hidden_size),
            weight_dtype=weight_dtype,
            write_bf16=write_bf16,
            write_row_scale=write_row_scale,
        )

    def get_warmup_keys(
        self,
        *,
        hidden_size: int,
        weight_dtype: torch.dtype,
        write_bf16: bool,
        write_row_scale: bool = False,
    ) -> list[CompileKey]:
        return self._trace_dispatch(self.dispatch)(
            hidden_size=hidden_size,
            weight_dtype=weight_dtype,
            write_bf16=write_bf16,
            write_row_scale=write_row_scale,
        )

    def warmup_inputs(self, compile_key: CompileKey) -> dict[str, Any]:
        H = compile_key.hidden_size
        return dict(
            residual=TritonWarmupTensor(torch.bfloat16, shape=(32, 4, H)),
            x=TritonWarmupTensor(torch.bfloat16, shape=(32, H)),
            post_mix=TritonWarmupTensor(torch.float32, shape=(32, 4, 1)),
            comb_mix=TritonWarmupTensor(torch.float32, shape=(32, 4, 4)),
            pre_mix=TritonWarmupTensor(torch.float32, shape=(32, 4)),
            weight=TritonWarmupTensor(compile_key.weight_dtype, shape=(H,)),
            residual_out=TritonWarmupTensor(torch.bfloat16, shape=(32, 4, H)),
            out=TritonWarmupTensor(torch.bfloat16, shape=(32, H)),
            q_out=TritonWarmupTensor(torch.float8_e4m3fn, shape=(32, H)),
            s_out=TritonWarmupTensor(
                torch.float32, shape=(32, H // 128), strides=(1, 32)
            ),
            s_row_out=TritonWarmupTensor(torch.float32, shape=(32, H // 128)),
            m_aligned=32,
            norm_eps=1e-6,
            write_bf16=compile_key.write_bf16,
            write_row_scale=compile_key.write_row_scale,
        )

    @kernel_launcher
    def __call__(
        self,
        residual: Tensor,
        x: Tensor,
        post_mix: Tensor,
        comb_mix: Tensor,
        pre_mix: Tensor,
        weight: Tensor,
        residual_out: Tensor,
        out: Tensor,
        q_out: Tensor,
        s_out: Tensor,
        s_row_out: Tensor,
        m_aligned: int,
        norm_eps: float,
        *,
        write_bf16: bool,
        write_row_scale: bool = False,
    ) -> LaunchSpec:
        H = residual.shape[2]
        chunk_h = _mhc_post_collapse_quant_chunk_h(H)
        num_warps = 8 if H == 5120 else (4 if chunk_h >= 512 else 2)
        return (residual.shape[0],), dict(
            H=H,
            CHUNK_H=chunk_h,
            WRITE_BF16=write_bf16,
            WRITE_ROW_SCALE=write_row_scale,
            num_warps=num_warps,
        )


MHC_POST_COLLAPSE_RMS_NORM_QUANT_FP8_KERNEL = MHCPostCollapseRMSNormQuantFp8Kernel()


def _mhc_post_collapse_rms_norm_quant_fp8_impl(
    residual: Tensor,
    sublayer_out: Tensor,
    post_layer_mix: Tensor,
    comb_res_mix: Tensor,
    pre_mix: Tensor,
    norm_weight: Tensor,
    norm_eps: float,
    *,
    write_bf16: bool = True,
    write_row_scale: bool = False,
) -> tuple[Tensor, Tensor, QuantizedActivation, Tensor | None]:
    """Fused mHC post+collapse+RMSNorm with SM90 DeepGEMM K128 UE8M0 FP8 output."""
    T, hc_mult, H = residual.shape
    assert hc_mult == 4 and residual.dtype == torch.bfloat16 and H % 128 == 0
    residual_out = torch.empty_like(residual)
    # General fallback (H != 5120) uses `out` as scratch before norm pass.
    need_bf16_buf = write_bf16 or H != 5120
    out = (
        torch.empty(T, H, dtype=residual.dtype, device=residual.device)
        if need_bf16_buf
        else residual_out.view(T * hc_mult, H)[:T]
    )
    q_out = torch.empty((T, H), dtype=torch.float8_e4m3fn, device=residual.device)
    m_aligned = get_tma_aligned_size(T, 4) if T else 0
    s_out = torch.empty_strided(
        (T, H // 128), (1, m_aligned), dtype=torch.float32, device=residual.device
    )
    s_row_out = (
        torch.empty((T, H // 128), dtype=torch.float32, device=residual.device)
        if write_row_scale
        else None
    )
    if T:
        MHC_POST_COLLAPSE_RMS_NORM_QUANT_FP8_KERNEL(
            residual.contiguous(),
            sublayer_out.contiguous(),
            post_layer_mix.contiguous(),
            comb_res_mix.contiguous(),
            pre_mix.contiguous(),
            norm_weight,
            residual_out,
            out,
            q_out,
            s_out,
            s_row_out if s_row_out is not None else s_out,
            m_aligned,
            norm_eps,
            write_bf16=write_bf16,
            write_row_scale=write_row_scale,
        )
    qa = QuantizedActivation(
        q_out,
        s_out,
        residual.dtype,
        torch.Size((T, H)),
        kFp8Dynamic128Sym,
    )
    return residual_out, out, qa, s_row_out


def mhc_post_collapse_rms_norm_quant_fp8_triton(
    residual: Tensor,
    sublayer_out: Tensor,
    post_layer_mix: Tensor,
    comb_res_mix: Tensor,
    pre_mix: Tensor,
    norm_weight: Tensor,
    norm_eps: float,
    *,
    write_bf16: bool = True,
) -> tuple[Tensor, Tensor, QuantizedActivation]:
    """Fused mHC post+collapse+RMSNorm with SM90 DeepGEMM K128 UE8M0 FP8 output."""
    residual_out, out, qa, _ = _mhc_post_collapse_rms_norm_quant_fp8_impl(
        residual,
        sublayer_out,
        post_layer_mix,
        comb_res_mix,
        pre_mix,
        norm_weight,
        norm_eps,
        write_bf16=write_bf16,
        write_row_scale=False,
    )
    return residual_out, out, qa


def mhc_post_collapse_rms_norm_quant_fp8_dual_triton(
    residual: Tensor,
    sublayer_out: Tensor,
    post_layer_mix: Tensor,
    comb_res_mix: Tensor,
    pre_mix: Tensor,
    norm_weight: Tensor,
    norm_eps: float,
    *,
    write_bf16: bool = True,
) -> tuple[Tensor, Tensor, QuantizedActivation, Tensor]:
    """Fused mHC post+collapse+RMSNorm emitting both col-major TMA-aligned and
    row-major K128 UE8M0 FP8 scales from the same register quant pass."""
    residual_out, out, qa, s_row = _mhc_post_collapse_rms_norm_quant_fp8_impl(
        residual,
        sublayer_out,
        post_layer_mix,
        comb_res_mix,
        pre_mix,
        norm_weight,
        norm_eps,
        write_bf16=write_bf16,
        write_row_scale=True,
    )
    assert s_row is not None
    return residual_out, out, qa, s_row


@triton.jit
def _mhc_pre_mix_kernel(
    gemm_ptr,
    sqrsum_ptr,
    hc_scale_ptr,
    hc_base_ptr,
    out_ptr,
    splitk,
    hc_mult: tl.constexpr,
    gemm_stride_k,
    gemm_stride_t,
    gemm_stride_j,
    sqrsum_stride_k,
    sqrsum_stride_t,
    out_stride_t,
    out_stride_j,
    inv_hc_hidden,
    rms_eps,
    hc_pre_eps,
    SPLITK_BLOCK: tl.constexpr,
    HC_BLOCK: tl.constexpr,
):
    """Recover the pre-mix gate from a split-k mHC pre GEMM output."""
    token_idx = tl.program_id(0).to(tl.int64)
    ks = tl.arange(0, SPLITK_BLOCK)
    js = tl.arange(0, HC_BLOCK)
    kmask = ks < splitk
    jmask = js < hc_mult

    # Only the first hc_mult GEMM columns feed the pre gate.
    gemm = tl.load(
        gemm_ptr
        + ks[:, None] * gemm_stride_k
        + token_idx * gemm_stride_t
        + js[None, :] * gemm_stride_j,
        mask=kmask[:, None] & jmask[None, :],
        other=0.0,
    ).to(tl.float32)
    mixes = tl.sum(gemm, 0)

    sqrsum = tl.load(
        sqrsum_ptr + ks * sqrsum_stride_k + token_idx * sqrsum_stride_t,
        mask=kmask,
        other=0.0,
    ).to(tl.float32)
    rstd = tl.rsqrt(tl.sum(sqrsum, 0) * inv_hc_hidden + rms_eps)

    scale = tl.load(hc_scale_ptr).to(tl.float32)
    base = tl.load(hc_base_ptr + js, mask=jmask, other=0.0).to(tl.float32)

    pre = tl.sigmoid(mixes * rstd * scale + base) + hc_pre_eps
    tl.store(out_ptr + token_idx * out_stride_t + js * out_stride_j, pre, mask=jmask)


def mhc_pre_mix_triton(
    gemm_out: Tensor,
    sqrsum: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    hc_mult: int,
    hc_hidden_size: int,
    rms_eps: float,
    hc_pre_eps: float,
) -> Tensor:
    """Pre-mix gate for the delayed mHC pre, from AITER's split-k GEMM output.

    AITER's ``mhc_pre_big_fuse`` consumes the unreduced ``[splitk, tokens,
    hc_mult3]`` GEMM output and the matching row square-sums, but only returns
    the post and comb gates. The delayed formulation also needs the pre gate,
    to carry into the next sublayer seam. It is the same slice of the same
    numbers, so recover it here rather than repeating the projection.
    """
    assert gemm_out.ndim == 3 and gemm_out.dtype == torch.float32
    assert sqrsum.ndim == 2 and sqrsum.dtype == torch.float32
    splitk, num_tokens = gemm_out.shape[0], gemm_out.shape[1]
    assert sqrsum.shape == (splitk, num_tokens)

    out = torch.empty(num_tokens, hc_mult, dtype=torch.float32, device=gemm_out.device)
    if num_tokens == 0:
        return out

    _mhc_pre_mix_kernel[(num_tokens,)](
        gemm_out,
        sqrsum,
        hc_scale,
        hc_base,
        out,
        splitk,
        hc_mult,
        gemm_out.stride(0),
        gemm_out.stride(1),
        gemm_out.stride(2),
        sqrsum.stride(0),
        sqrsum.stride(1),
        out.stride(0),
        out.stride(1),
        1.0 / hc_hidden_size,
        rms_eps,
        hc_pre_eps,
        SPLITK_BLOCK=triton.next_power_of_2(splitk),
        HC_BLOCK=triton.next_power_of_2(hc_mult),
        num_warps=1,
        # Match the separate FP32 multiply and add in the Torch reference.
        enable_fp_fusion=False,
    )
    return out


def _mhc_pre_mix_triton_fake(
    gemm_out: Tensor,
    sqrsum: Tensor,
    hc_scale: Tensor,
    hc_base: Tensor,
    hc_mult: int,
    hc_hidden_size: int,
    rms_eps: float,
    hc_pre_eps: float,
) -> Tensor:
    return torch.empty(
        gemm_out.shape[1], hc_mult, dtype=torch.float32, device=gemm_out.device
    )


def hc_head_reduce_triton_kernel(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    out: torch.Tensor,
    norm_eps: float,
    hc_eps: float,
) -> None:
    x_flat = x.flatten(-2)
    x_normed = rmsnorm_nw(x_flat, norm_eps)
    mixes = F.linear(x_normed.float(), hc_fn)
    pre = torch.sigmoid(mixes * hc_scale + hc_base) + hc_eps

    hidden_size = x.shape[-1]
    hc_mult = x.shape[-2]
    block_h = 1024
    _hc_head_reduce_store_kernel[(x.shape[0], (hidden_size + block_h - 1) // block_h)](
        pre,
        x,
        out,
        hidden_size,
        hc_mult,
        pre.stride(0),
        pre.stride(1),
        x.stride(0),
        x.stride(1),
        x.stride(2),
        out.stride(0),
        out.stride(1),
        BLOCK_H=block_h,
        num_warps=4,
    )


def _hc_head_triton(
    hs_flat: torch.Tensor,
    fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    out: torch.Tensor,
    hidden_size: int,
    rms_eps: float,
    hc_eps: float,
    hc_mult: int,
) -> None:
    """Fill pre-allocated `out` (T, H) in-place with the hc_head result."""
    if hs_flat.shape[0] == 0:
        return

    hc_head_reduce_triton_kernel(
        hs_flat,
        fn,
        hc_scale,
        hc_base,
        out,
        rms_eps,
        hc_eps,
    )
    return


direct_register_custom_op(
    op_name="hc_head_triton",
    op_func=_hc_head_triton,
    mutates_args=["out"],
)


direct_register_custom_op(
    op_name="hc_collapse_triton",
    op_func=hc_collapse_triton,
    mutates_args=[],
    fake_impl=_hc_collapse_triton_fake,
)


direct_register_custom_op(
    op_name="mhc_pre_mix_triton",
    op_func=mhc_pre_mix_triton,
    mutates_args=[],
    fake_impl=_mhc_pre_mix_triton_fake,
)
