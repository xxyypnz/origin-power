# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Hopper H64 attention with BF16 or per-128-channel E4M3 output."""

import ctypes as ct
from functools import cache

import torch

from vllm.utils.platform_utils import num_compute_units

_LIBRARY = "/opt/origin/sm90-megaattn/libmegaattn_sm90.so"


@cache
def load_sm90_megaattn(fp8_cast: bool = False):
    # Resolve the library before capture. No runtime builds or per-step dlopen.
    try:
        lib = ct.CDLL(_LIBRARY)
        fn = lib.decode_head_major if fp8_cast else lib.h64_decode
    except (OSError, AttributeError) as exc:
        raise RuntimeError(
            f"SM90 compact KV requires {_LIBRARY}. Build the SM90 library and "
            "place it at /opt/origin/sm90-megaattn."
        ) from exc
    fn.argtypes = [ct.POINTER(ct.c_int), ct.POINTER(ct.c_void_p), ct.c_void_p]
    fn.restype = ct.c_int
    return fn


def _partitions(rows: int, dual: bool, blocks: int, sms: int) -> int:
    """Use the fewest splits achieving the best tile count in one SM wave."""
    if not dual or blocks <= 2 or rows <= 0 or sms <= 0:
        return 1
    cap = min(10, blocks, max(1, sms // rows))
    longest = (blocks + cap - 1) // cap
    return (blocks + longest - 1) // longest


def _check_fp8_output(
    q: torch.Tensor, data: torch.Tensor, scales: torch.Tensor
) -> None:
    rows = q.shape[0]
    if not (
        q.device == data.device == scales.device
        and data.dtype == torch.float8_e4m3fn
        and data.shape == (rows, 8, 4096)
        and data.is_contiguous()
        and data.data_ptr() % 32 == 0
        and scales.dtype == torch.float32
        and scales.shape == (rows, 8, 32)
        and scales.stride(0) == 1
        and scales.stride(2) >= rows
        and 32 * scales.stride(2) <= scales.stride(1) < 2**31
    ):
        raise ValueError(
            "K128 requires contiguous E4M3 [T,8,4096] and non-overlapping "
            "FP32 scales [T,8,32] with unit token stride on the Q device"
        )


def _check_pool(
    pool: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor,
    rows: int,
    width: int,
) -> None:
    # Physical pages may share a larger stride with other cache groups.
    if not (
        pool.dtype == torch.uint8
        and pool.ndim == 3
        and min(pool.shape[:2]) > 0
        and pool.shape[2] == width
        and pool.stride()[1:] == (width, 1)
        and pool.stride(0) >= pool.shape[1] * width
        and pool.stride(0) % 16 == pool.data_ptr() % 16 == 0
    ):
        raise ValueError(f"Expected paged, 16-byte aligned {width} B KV records")
    if not (
        indices.ndim == 2
        and indices.shape[0] == rows
        and indices.shape[1] > 0
        and indices.shape[1] % 64 == 0
        and indices.stride(1) == 1
        and indices.stride(0) >= indices.shape[1]
        and indices.stride(0) % 2 == indices.data_ptr() % 8 == 0
        and indices.dtype == lengths.dtype == torch.int32
        and lengths.is_contiguous()
        and lengths.numel() == rows
    ):
        raise ValueError(
            "Expected int32 candidate lists padded to 64 and per-row lengths"
        )


def sm90_decode(
    q: torch.Tensor,
    swa: torch.Tensor,
    window_indices: torch.Tensor,
    window_lens: torch.Tensor,
    extra: torch.Tensor | None,
    topk_indices: torch.Tensor | None,
    topk_lens: torch.Tensor | None,
    sink: torch.Tensor,
    positions: torch.Tensor,
    rope: torch.Tensor,
    out: torch.Tensor,
    *,
    fuse_rope: bool,
    out_scale: torch.Tensor | None = None,
    num_splits: int = 0,
) -> None:
    """Read physical KV slots on the caller's stream, with optional Q/O RoPE."""
    rows = q.shape[0]
    if rows == 0:
        return
    if not (
        q.is_cuda
        and q.shape == (rows, 64, 512)
        and q.is_contiguous()
        and out.is_contiguous()
        and q.data_ptr() % 16 == out.data_ptr() % 16 == 0
        and q.dtype == torch.bfloat16
        and sink.shape == (64,)
        and sink.dtype == rope.dtype == torch.float32
        and sink.is_contiguous()
        and rope.ndim == 2
        and rope.shape[0] > 0
        and rope.shape[1] == 64
        and rope.stride() == (64, 1)
        and positions.dtype == torch.int64
        and positions.ndim == 1
        and positions.is_contiguous()
        and positions.numel() >= rows
    ):
        raise ValueError(
            "SM90 MegaAttn needs BF16 [T,64,512], FP32 sink/RoPE and int64 positions"
        )

    if out_scale is not None:
        if not fuse_rope:
            raise ValueError("K128 decode requires fused Q and inverse O RoPE")
        _check_fp8_output(q, out, out_scale)
    elif out.shape != q.shape or out.dtype != q.dtype:
        raise ValueError("BF16 decode output must match Q")

    dual = extra is not None
    if (topk_indices is not None) != dual or (topk_lens is not None) != dual:
        raise ValueError(
            "Compressed cache, indices and lengths must be supplied together"
        )
    _check_pool(swa, window_indices, window_lens, rows, 528)
    if extra is not None:
        assert topk_indices is not None and topk_lens is not None
        _check_pool(extra, topk_indices, topk_lens, rows, 288)

    width = window_indices.shape[1]
    topk = topk_indices.shape[1] if topk_indices is not None else 0
    blocks = (width + topk) // 64
    if not 0 <= num_splits <= min(blocks, 10):
        raise ValueError("Invalid SM90 compact decode split count")
    splits = num_splits or _partitions(
        rows, dual, blocks, num_compute_units(q.get_device())
    )
    # Keep this descriptor in sync with h64_decode in ci/sm90-megaattn.patch.
    shape: tuple[int, ...] = (
        rows,
        swa.shape[1],
        swa.stride(0),
        width,
        extra.shape[1] if extra is not None else 1,
        extra.stride(0) if extra is not None else 0,
        topk,
        splits,
        fuse_rope,
        fuse_rope,
        window_indices.stride(0),
        topk_indices.stride(0) if topk_indices is not None else 0,
        swa.shape[0],
        extra.shape[0] if extra is not None else 0,
        rope.shape[0],
    )
    if out_scale is not None:
        shape += (out_scale.stride(1), out_scale.stride(2))
    if max(shape) >= 2**31 or rows * splits > 65535:
        raise ValueError("SM90 MegaAttn shape exceeds launch limits")

    work = rows * splits if splits > 1 else 0
    lse = torch.empty((rows, 64), device=q.device, dtype=torch.float32)
    stats = torch.empty((work, 64), device=q.device, dtype=torch.float32)
    partials = torch.empty((work, 64, 512), device=q.device, dtype=torch.float32)
    tensors = (
        q,
        swa,
        window_indices,
        window_lens,
        extra,
        topk_indices,
        topk_lens,
        sink,
        positions,
        rope,
        out,
        lse,
        stats,
        partials,
        out_scale,
    )
    if any(x is not None and x.device != q.device for x in tensors):
        raise ValueError("All SM90 MegaAttn tensors must share the CUDA device")
    ptrs = (ct.c_void_p * len(tensors))(
        *(x.data_ptr() if x is not None else 0 for x in tensors)
    )
    with torch.accelerator.device_index(q.device.index):
        status = load_sm90_megaattn(out_scale is not None)(
            (ct.c_int * len(shape))(*shape),
            ptrs,
            torch.cuda.current_stream().cuda_stream,
        )
    if status:
        raise RuntimeError(f"SM90 H64 decode launch failed with status {status}")


@cache
def load_sm90_prefill(fp8_cast: bool = False):
    path = "/opt/origin/sm90-megaattn/libmegaattn_prefill_sm90.so"
    try:
        lib = ct.CDLL(path)
        fn = lib.prefill_head_major if fp8_cast else lib.prefill_h64
    except (OSError, AttributeError) as exc:
        raise RuntimeError(f"TMA0 prefill requires {path} from the fork image") from exc
    fn.argtypes = [ct.c_int] * (5 if fp8_cast else 4) + [
        ct.POINTER(ct.c_void_p),
        ct.c_void_p,
    ]
    fn.restype = ct.c_int
    return fn


def sm90_prefill(
    q: torch.Tensor,
    kv: torch.Tensor,
    indices: torch.Tensor,
    lengths: torch.Tensor | None,
    sink: torch.Tensor,
    positions: torch.Tensor,
    rope: torch.Tensor,
    grouped_out: torch.Tensor,
    *,
    out_scale: torch.Tensor | None = None,
) -> None:
    """Write a chunk of grouped BF16 or a token slice of K128 data and scales."""
    rows = q.shape[0]
    if not (
        q.is_cuda
        and q.shape == (rows, 64, 512)
        and q.dtype == kv.dtype == torch.bfloat16
        and kv.ndim == 3
        and kv.shape[1:] == (1, 512)
        and kv.shape[0] > 0
        and indices.ndim == 2
        and indices.shape[0] == rows
        and indices.shape[1] in (128, 640)
        and indices.dtype == torch.int32
        and (
            lengths is None
            or (lengths.shape == (rows,) and lengths.dtype == torch.int32)
        )
        and positions.shape == (rows,)
        and positions.dtype == torch.int64
        and rope.ndim == 2
        and rope.shape[1] == 64
        and rope.shape[0] > 0
        and sink.shape == (64,)
        and sink.dtype == rope.dtype == torch.float32
    ):
        raise ValueError(
            "Invalid H64 TMA0 prefill shape, dtype or grouped output stride"
        )
    if rows == 0:
        return
    strides: tuple[int, ...]
    if out_scale is not None:
        _check_fp8_output(q, grouped_out, out_scale)
        strides = (out_scale.stride(1), out_scale.stride(2))
    else:
        if not (
            grouped_out.dtype == torch.bfloat16
            and grouped_out.shape == (8, rows, 4096)
            and grouped_out.stride()[1:] == (4096, 1)
            and grouped_out.stride(0) % 4096 == 0
            and rows * 4096 <= grouped_out.stride(0) < 2**39
        ):
            raise ValueError("Expected BF16 [8,T,4096] with full-batch group stride")
        strides = (grouped_out.stride(0) // 4096,)
    args = (q, kv, indices, lengths, sink, positions, rope)
    if any(
        t is not None and (t.device != q.device or not t.is_contiguous()) for t in args
    ) or (
        grouped_out.device != q.device
        or any(t.data_ptr() % 16 for t in (q, kv, grouped_out))
    ):
        raise ValueError(
            "TMA0 needs contiguous inputs and aligned Q, KV and output on one GPU"
        )
    width = indices.shape[1]
    if max(rows * width, kv.shape[0], *strides) >= 2**31:
        raise ValueError("TMA0 prefill shape exceeds launch limits")
    high = q.new_empty((rows, 64), dtype=torch.float32)
    lse = torch.empty_like(high)
    tensors = (*args, grouped_out, high, lse, out_scale)
    ptrs = (ct.c_void_p * len(tensors))(
        *(t.data_ptr() if t is not None else 0 for t in tensors)
    )
    with torch.accelerator.device_index(q.device.index):
        status = load_sm90_prefill(out_scale is not None)(
            rows,
            kv.shape[0],
            width,
            *strides,
            ptrs,
            torch.cuda.current_stream().cuda_stream,
        )
    if status:
        raise RuntimeError(f"SM90 TMA0 prefill launch failed with status {status}")
