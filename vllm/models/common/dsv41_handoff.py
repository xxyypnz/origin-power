# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 encoder-only P/D: hand the window's encoder state to D.

Under ``dsv41_encoder_only_prefill`` the producer (P) runs layers 0..19 and the
L20 global-cache writer on the prompt but its last token; the consumer (D)
runs the decoder part, L20 onwards, on each request's trailing window plus that
token -- the split a single instance makes too, where the layers past the last
KV source run on the last ``sliding_window`` rows only. Besides the Main KV /
Indexer K that the connector transfers, D needs the window's encoder-side
state, which P sends as one record per request (the window: the last
``sliding_window`` tokens P computed):

- the L20 boundary state of the window rows: the residual stream after layer
  19's post-mix (bf16 ``[hc_mult, hidden]``) and the pre-mix it carries into
  L20 (fp32 ``[hc_mult]``) -- the pair a pipeline stage hands the next one;
- the sliding-window KV blocks of the layers below the boundary that cover the
  window, whole and byte for byte: both sides use the same kernel block size,
  so a position sits at the same block offset on both;
- each ratio>1 compressor's state ring (one block per request).

D thus never computes layers 0..19 of the window rows and never needs their
input embeddings: images are encoded once, on P, and D builds no vision tower.
D runs the window rows before its step's forward, in a pass of their own over
layers 20..39 that enters at L20 with P's state (in CUDA graphs of its own
when one fits); the pass also stores the drafter's context for those rows.
The prompt's last token joins the step like a decode, its layers 0..19 reading
the window's sliding-window KV and
compressor state from the record, so the step keeps the decode CUDA graph and
the other requests' rows never run a layer twice. Every data-parallel rank
joins the window pass of a step that has one -- a rank without windows runs a
one-row placeholder -- so the MoE collectives line up and D may run any DP.

Transport: every worker process keeps a pool of record slots in pinned host
memory, registered with its NIXL agent; P advertises its pool in the NIXL
handshake. P's scheduler gives each request a slot when it first schedules it,
P's worker exports the record into it, and the slot travels to D in the
request's kv_transfer_params. D's scheduler gives the load a slot of D's pool;
D's connector reads P's slot into it next to the KV blocks, and notifies P only
once both reads are done, so P frees the slot with the blocks. D's worker
imports the record when the window runs, and D frees its slot after that step.
"""

from __future__ import annotations

import hashlib
import os
from collections.abc import Callable
from dataclasses import dataclass
from math import prod
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from vllm.config import VllmConfig

# kv_transfer_params key under which P names the pool slot of a request's record.
HANDOFF_SLOT_KEY = "dsv41_handoff_slot"
# Slots in each worker's record pool; defaults to max_num_seqs.
HANDOFF_SLOTS_ENV = "VLLM_DSV41_HANDOFF_SLOTS"
_SLOT_ALIGN = 4096

_MAGIC = 0x44535634_31484F46  # "DSV41HOF"
_VERSION = 1
_HEADER_FIELDS = 8
_HEADER_BYTES = _HEADER_FIELDS * 8
_ALIGN = 256


def _round_up(value: int, multiple: int) -> int:
    return (value + multiple - 1) // multiple * multiple


def _element_size(dtype: torch.dtype) -> int:
    return torch.empty((), dtype=dtype).element_size()


@dataclass(frozen=True)
class HandoffLayout:
    """Where each part of a request's record sits; identical on P and D."""

    window: int
    hc_mult: int
    hidden_size: int
    swa_layer_ids: tuple[int, ...]
    swa_block_tokens: int
    swa_block_shape: tuple[int, ...]
    swa_dtype: torch.dtype
    ring_layer_ids: tuple[int, ...]
    ring_block_shape: tuple[int, ...]
    ring_dtype: torch.dtype

    @property
    def max_swa_blocks(self) -> int:
        # A window that does not start on a block boundary spans one more block.
        return self.window // self.swa_block_tokens + 1

    @property
    def stream_bytes(self) -> int:
        return self.window * self.hc_mult * self.hidden_size * 2

    @property
    def pre_mix_bytes(self) -> int:
        return self.window * self.hc_mult * 4

    @property
    def swa_block_bytes(self) -> int:
        return prod(self.swa_block_shape) * _element_size(self.swa_dtype)

    @property
    def ring_block_bytes(self) -> int:
        return prod(self.ring_block_shape) * _element_size(self.ring_dtype)

    @property
    def stream_offset(self) -> int:
        return _round_up(_HEADER_BYTES, _ALIGN)

    @property
    def pre_mix_offset(self) -> int:
        return _round_up(self.stream_offset + self.stream_bytes, _ALIGN)

    @property
    def swa_offset(self) -> int:
        return _round_up(self.pre_mix_offset + self.pre_mix_bytes, _ALIGN)

    @property
    def ring_offset(self) -> int:
        swa_bytes = len(self.swa_layer_ids) * self.max_swa_blocks * self.swa_block_bytes
        return _round_up(self.swa_offset + swa_bytes, _ALIGN)

    @property
    def num_bytes(self) -> int:
        ring_bytes = len(self.ring_layer_ids) * self.ring_block_bytes
        return _round_up(self.ring_offset + ring_bytes, _ALIGN)

    @property
    def signature(self) -> int:
        """A stable fingerprint; P and D refuse records of another layout."""
        text = repr(
            (
                self.window,
                self.hc_mult,
                self.hidden_size,
                self.swa_layer_ids,
                self.swa_block_tokens,
                self.swa_block_shape,
                str(self.swa_dtype),
                self.ring_layer_ids,
                self.ring_block_shape,
                str(self.ring_dtype),
            )
        )
        return int.from_bytes(hashlib.sha256(text.encode()).digest()[:7], "little")

    # Views into one record (a uint8 tensor of ``num_bytes``).
    def header(self, record: torch.Tensor) -> torch.Tensor:
        return record[:_HEADER_BYTES].view(torch.int64)

    def stream(self, record: torch.Tensor) -> torch.Tensor:
        start = self.stream_offset
        return (
            record[start : start + self.stream_bytes]
            .view(torch.bfloat16)
            .view(self.window, self.hc_mult, self.hidden_size)
        )

    def pre_mix(self, record: torch.Tensor) -> torch.Tensor:
        start = self.pre_mix_offset
        return (
            record[start : start + self.pre_mix_bytes]
            .view(torch.float32)
            .view(self.window, self.hc_mult)
        )

    def swa_blocks(self, record: torch.Tensor) -> torch.Tensor:
        start = self.swa_offset
        size = len(self.swa_layer_ids) * self.max_swa_blocks * self.swa_block_bytes
        return record[start : start + size].view(
            len(self.swa_layer_ids), self.max_swa_blocks, self.swa_block_bytes
        )

    def ring_blocks(self, record: torch.Tensor) -> torch.Tensor:
        start = self.ring_offset
        size = len(self.ring_layer_ids) * self.ring_block_bytes
        return record[start : start + size].view(
            len(self.ring_layer_ids), self.ring_block_bytes
        )


@dataclass(frozen=True)
class WindowSpan:
    """A request's handed-off window: prompt positions [start, end)."""

    start: int
    end: int
    first_block: int
    num_blocks: int

    @property
    def length(self) -> int:
        return self.end - self.start


def window_span(num_prompt_tokens: int, layout: HandoffLayout) -> WindowSpan:
    start = max(0, num_prompt_tokens - layout.window)
    end = num_prompt_tokens
    first_block = start // layout.swa_block_tokens
    last_block = (end - 1) // layout.swa_block_tokens
    return WindowSpan(start, end, first_block, last_block - first_block + 1)


def request_tag(request_id: str) -> int:
    """A fingerprint of P's request id: a slot's record is that request's only."""
    return int.from_bytes(hashlib.sha256(request_id.encode()).digest()[:7], "little")


def write_header(
    layout: HandoffLayout, record: torch.Tensor, span: WindowSpan, request_id: str
) -> None:
    """Complete a record (host memory); written last, after its contents."""
    header = layout.header(record)
    values = [
        _MAGIC,
        _VERSION,
        layout.signature,
        span.start,
        span.end,
        span.first_block,
        span.num_blocks,
        request_tag(request_id),
    ]
    header.copy_(torch.tensor(values, dtype=torch.int64))


def clear_header(layout: HandoffLayout, record: torch.Tensor) -> None:
    """Mark a slot's record incomplete while a request's window is exported."""
    layout.header(record).zero_()


def check_header(layout: HandoffLayout, record: torch.Tensor) -> WindowSpan:
    magic, version, signature, start, end, first_block, num_blocks, _ = (
        int(v) for v in layout.header(record).tolist()
    )
    if magic != _MAGIC or version != _VERSION:
        raise RuntimeError("Not a DeepSeek-V4.1 handoff record.")
    if signature != layout.signature:
        raise RuntimeError(
            "The handoff record was written with another layout (window, "
            "hc/hidden, SWA/compressor block shapes or layers differ between "
            "P and D)."
        )
    return WindowSpan(start, end, first_block, num_blocks)


def record_matches(
    layout: HandoffLayout, record: torch.Tensor, request_id: str
) -> bool:
    """Whether ``record`` (host memory) is a complete record of P's request
    ``request_id`` in this layout."""
    try:
        check_header(layout, record)
    except RuntimeError:
        return False
    return int(layout.header(record)[7]) == request_tag(request_id)


def _cache_layers(model: torch.nn.Module, boundary: int):
    """The bound sliding-window and compressor-ring caches below ``boundary``."""
    swa: list[tuple[int, torch.Tensor, int]] = []
    rings: list[tuple[int, torch.Tensor]] = []
    for layer_id in range(model.start_layer, boundary):
        attn = model.layers[layer_id].attn
        swa_layer = attn.swa_cache_layer
        swa.append((layer_id, swa_layer.kv_cache, swa_layer.block_size))
        compressor = getattr(attn, "compressor", None)
        state_cache = getattr(compressor, "state_cache", None)
        if state_cache is not None:
            rings.append((layer_id, state_cache.kv_cache))
    return swa, rings


def build_layout(model: torch.nn.Module, boundary: int) -> HandoffLayout | None:
    """Describe the record for ``model`` (a DeepseekV4Model), or None while its
    KV caches are not bound yet (profiling). P and D derive the same layout from
    the same checkpoint and cache settings; ``signature`` catches any
    difference."""
    if model.start_layer != 0:
        raise NotImplementedError("The DeepSeek-V4.1 handoff requires PP=1.")
    swa, rings = _cache_layers(model, boundary)
    if any(cache.numel() == 0 for _, cache, _ in swa) or any(
        cache.numel() == 0 for _, cache in rings
    ):
        return None
    block_tokens = {tokens for _, _, tokens in swa}
    block_shapes = {tuple(cache.shape[1:]) for _, cache, _ in swa}
    dtypes = {cache.dtype for _, cache, _ in swa}
    if len(block_tokens) != 1 or len(block_shapes) != 1 or len(dtypes) != 1:
        raise NotImplementedError(
            "The handoff needs one sliding-window block layout below the boundary."
        )
    ring_shapes = {tuple(cache.shape[1:]) for _, cache in rings}
    ring_dtypes = {cache.dtype for _, cache in rings}
    if len(ring_shapes) > 1 or len(ring_dtypes) > 1:
        raise NotImplementedError("The handoff needs one compressor ring layout.")
    config = model.config
    return HandoffLayout(
        window=config.sliding_window,
        hc_mult=model.hc_mult,
        hidden_size=config.hidden_size,
        swa_layer_ids=tuple(layer_id for layer_id, _, _ in swa),
        swa_block_tokens=block_tokens.pop(),
        swa_block_shape=block_shapes.pop(),
        swa_dtype=dtypes.pop(),
        ring_layer_ids=tuple(layer_id for layer_id, _ in rings),
        ring_block_shape=ring_shapes.pop() if rings else (0,),
        ring_dtype=ring_dtypes.pop() if rings else torch.float32,
    )


def pack_caches(
    layout: HandoffLayout,
    model: torch.nn.Module,
    boundary: int,
    record: torch.Tensor,
    swa_block_ids: list[torch.Tensor],
    ring_block_ids: list[int],
) -> None:
    """Copy one request's window blocks into ``record`` (on the cache device).

    ``swa_block_ids[i]`` holds the kernel block ids of the window's blocks in the
    KV cache group of ``layout.swa_layer_ids[i]``; ``ring_block_ids[j]`` the ring
    block of ``layout.ring_layer_ids[j]``."""
    swa, rings = _cache_layers(model, boundary)
    dst = layout.swa_blocks(record)
    for i, (_, cache, _) in enumerate(swa):
        ids = swa_block_ids[i].long()
        blocks = cache.index_select(0, ids).contiguous()
        dst[i, : ids.numel()].copy_(blocks.view(torch.uint8).view(ids.numel(), -1))
    if rings:
        dst_rings = layout.ring_blocks(record)
        for j, (_, cache) in enumerate(rings):
            block = cache[ring_block_ids[j]].contiguous()
            dst_rings[j].copy_(block.view(torch.uint8).view(-1))


def unpack_caches(
    layout: HandoffLayout,
    model: torch.nn.Module,
    boundary: int,
    record: torch.Tensor,
    swa_block_ids: list[torch.Tensor],
    ring_block_ids: list[int],
) -> None:
    """Write one request's window blocks from ``record`` into D's caches."""
    swa, rings = _cache_layers(model, boundary)
    src = layout.swa_blocks(record)
    for i, (_, cache, _) in enumerate(swa):
        ids = swa_block_ids[i].long()
        blocks = (
            src[i, : ids.numel()]
            .contiguous()
            .view(cache.dtype)
            .view(ids.numel(), *cache.shape[1:])
        )
        cache.index_copy_(0, ids, blocks)
    if rings:
        src_rings = layout.ring_blocks(record)
        for j, (_, cache) in enumerate(rings):
            block = src_rings[j].contiguous().view(cache.dtype).view(cache.shape[1:])
            cache[ring_block_ids[j]].copy_(block)


_UNPACK_CACHE_META: dict[
    tuple[int, int],
    tuple[
        bool,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        int,
        int,
    ],
] = {}


def _get_unpack_cache_meta(
    model: torch.nn.Module, boundary: int, layout: HandoffLayout, device: torch.device
):
    key = (id(model), boundary)
    cached = _UNPACK_CACHE_META.get(key)
    if cached is not None:
        return cached
    swa, rings = _cache_layers(model, boundary)
    swa_ok = (
        layout.swa_block_bytes % 4 == 0
        and all(
            c.is_cuda
            and c.numel() > 0
            and c[0].is_contiguous()
            and (c.stride(0) * c.element_size()) % 4 == 0
            for _, c, _ in swa
        )
    )
    ring_ok = (
        not rings
        or (
            layout.ring_block_bytes % 4 == 0
            and all(
                c.is_cuda
                and c.numel() > 0
                and c[0].is_contiguous()
                and (c.stride(0) * c.element_size()) % 4 == 0
                for _, c in rings
            )
        )
    )
    if not (swa_ok and ring_ok):
        empty = torch.empty(0, dtype=torch.int64, device=device)
        meta = (False, empty, empty, empty, empty, len(swa), len(rings))
        _UNPACK_CACHE_META[key] = meta
        return meta
    swa_ptrs = torch.tensor(
        [c.data_ptr() for _, c, _ in swa], dtype=torch.int64, device=device
    )
    swa_row_words = torch.tensor(
        [(c.stride(0) * c.element_size()) // 4 for _, c, _ in swa],
        dtype=torch.int64,
        device=device,
    )
    ring_ptrs = torch.tensor(
        [c.data_ptr() for _, c in rings], dtype=torch.int64, device=device
    )
    ring_row_words = torch.tensor(
        [(c.stride(0) * c.element_size()) // 4 for _, c in rings],
        dtype=torch.int64,
        device=device,
    )
    meta = (True, swa_ptrs, swa_row_words, ring_ptrs, ring_row_words, len(swa), len(rings))
    if len(_UNPACK_CACHE_META) >= 16:
        _UNPACK_CACHE_META.clear()
    _UNPACK_CACHE_META[key] = meta
    return meta


def unpack_caches_from_tables(
    layout: HandoffLayout,
    model: torch.nn.Module,
    boundary: int,
    record: torch.Tensor,
    tables: tuple[torch.Tensor, ...],
    batch_index: int,
    first_block: int,
    num_blocks: int,
    swa_groups: list[int],
    ring_groups: list[int],
    bt_meta: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Unpack one request's SWA + ring blocks from ``record`` directly into D's
    caches in a single Triton launch, with zero GPU->CPU syncs."""
    if record.is_cuda:
        from vllm.triton_utils import tl, triton
        from vllm.v1.worker.gpu.buffer_utils import _load_ptr

        ok, swa_ptrs, swa_row_words, ring_ptrs, ring_row_words, n_swa, n_ring = (
            _get_unpack_cache_meta(model, boundary, layout, record.device)
        )
        if ok:
            if bt_meta is None:
                swa_bt_ptrs = torch.tensor(
                    [tables[g].data_ptr() for g in swa_groups],
                    dtype=torch.int64,
                    device=record.device,
                )
                swa_bt_strides = torch.tensor(
                    [tables[g].stride(0) for g in swa_groups],
                    dtype=torch.int64,
                    device=record.device,
                )
                ring_bt_ptrs = torch.tensor(
                    [tables[g].data_ptr() for g in ring_groups],
                    dtype=torch.int64,
                    device=record.device,
                )
                ring_bt_strides = torch.tensor(
                    [tables[g].stride(0) for g in ring_groups],
                    dtype=torch.int64,
                    device=record.device,
                )
            else:
                swa_bt_ptrs, swa_bt_strides, ring_bt_ptrs, ring_bt_strides = bt_meta

            swa_bytes = n_swa * layout.max_swa_blocks * layout.swa_block_bytes
            src_swa = (
                record[layout.swa_offset : layout.swa_offset + swa_bytes].view(
                    torch.int32
                )
                if swa_bytes > 0
                else record[:4].view(torch.int32)
            )
            ring_bytes = n_ring * layout.ring_block_bytes
            src_ring = (
                record[layout.ring_offset : layout.ring_offset + ring_bytes].view(
                    torch.int32
                )
                if ring_bytes > 0
                else src_swa
            )
            total_tasks = n_swa * num_blocks + n_ring
            if total_tasks > 0:
                _get_unpack_handoff_kernel(tl, triton, _load_ptr)[(total_tasks,)](
                    src_swa,
                    src_ring,
                    swa_ptrs,
                    swa_row_words,
                    swa_bt_ptrs,
                    swa_bt_strides,
                    ring_ptrs,
                    ring_row_words,
                    ring_bt_ptrs,
                    ring_bt_strides,
                    batch_index,
                    first_block,
                    num_blocks,
                    n_swa,
                    layout.max_swa_blocks,
                    layout.swa_block_bytes // 4,
                    layout.ring_block_bytes // 4,
                    BLOCK_WORDS=1024,
                    num_warps=8,
                )
            return

    # Fallback (CPU or unaligned test caches).
    swa_ids = [
        tables[group][batch_index, first_block : first_block + num_blocks]
        for group in swa_groups
    ]
    ring_ids = [int(tables[group][batch_index, 0]) for group in ring_groups]
    unpack_caches(layout, model, boundary, record, swa_ids, ring_ids)


_UNPACK_KERNEL_CACHE: dict[int, object] = {}
_PACK_KERNEL_CACHE: dict[int, object] = {}


def pack_caches_from_tables(
    layout: HandoffLayout,
    model: torch.nn.Module,
    boundary: int,
    record: torch.Tensor,
    tables: tuple[torch.Tensor, ...],
    batch_index: int,
    first_block: int,
    num_blocks: int,
    swa_groups: list[int],
    ring_groups: list[int],
    bt_meta: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
) -> None:
    """Pack one request's SWA + ring blocks from P's caches into ``record`` in
    a single Triton launch, with zero GPU->CPU syncs."""
    if record.is_cuda:
        from vllm.triton_utils import tl, triton
        from vllm.v1.worker.gpu.buffer_utils import _load_ptr

        ok, swa_ptrs, swa_row_words, ring_ptrs, ring_row_words, n_swa, n_ring = (
            _get_unpack_cache_meta(model, boundary, layout, record.device)
        )
        if ok:
            if bt_meta is None:
                swa_bt_ptrs = torch.tensor(
                    [tables[g].data_ptr() for g in swa_groups],
                    dtype=torch.int64,
                    device=record.device,
                )
                swa_bt_strides = torch.tensor(
                    [tables[g].stride(0) for g in swa_groups],
                    dtype=torch.int64,
                    device=record.device,
                )
                ring_bt_ptrs = torch.tensor(
                    [tables[g].data_ptr() for g in ring_groups],
                    dtype=torch.int64,
                    device=record.device,
                )
                ring_bt_strides = torch.tensor(
                    [tables[g].stride(0) for g in ring_groups],
                    dtype=torch.int64,
                    device=record.device,
                )
            else:
                swa_bt_ptrs, swa_bt_strides, ring_bt_ptrs, ring_bt_strides = bt_meta

            swa_bytes = n_swa * layout.max_swa_blocks * layout.swa_block_bytes
            dst_swa = (
                record[layout.swa_offset : layout.swa_offset + swa_bytes].view(
                    torch.int32
                )
                if swa_bytes > 0
                else record[:4].view(torch.int32)
            )
            ring_bytes = n_ring * layout.ring_block_bytes
            dst_ring = (
                record[layout.ring_offset : layout.ring_offset + ring_bytes].view(
                    torch.int32
                )
                if ring_bytes > 0
                else dst_swa
            )
            total_tasks = n_swa * num_blocks + n_ring
            if total_tasks > 0:
                _get_pack_handoff_kernel(tl, triton, _load_ptr)[(total_tasks,)](
                    dst_swa,
                    dst_ring,
                    swa_ptrs,
                    swa_row_words,
                    swa_bt_ptrs,
                    swa_bt_strides,
                    ring_ptrs,
                    ring_row_words,
                    ring_bt_ptrs,
                    ring_bt_strides,
                    batch_index,
                    first_block,
                    num_blocks,
                    n_swa,
                    layout.max_swa_blocks,
                    layout.swa_block_bytes // 4,
                    layout.ring_block_bytes // 4,
                    BLOCK_WORDS=1024,
                    num_warps=8,
                )
            return

    # Fallback (CPU or unaligned test caches).
    swa_ids = [
        tables[group][batch_index, first_block : first_block + num_blocks]
        for group in swa_groups
    ]
    ring_ids = [int(tables[group][batch_index, 0]) for group in ring_groups]
    pack_caches(layout, model, boundary, record, swa_ids, ring_ids)


def _get_pack_handoff_kernel(tl, triton, _load_ptr):
    key = id(triton)
    kernel = _PACK_KERNEL_CACHE.get(key)
    if kernel is not None:
        return kernel

    @triton.jit(
        do_not_specialize=[
            "batch_index",
            "first_block",
            "num_blocks",
            "n_swa",
            "max_swa_blocks",
            "swa_block_words",
            "ring_block_words",
        ]
    )
    def _pack_handoff_caches_kernel(
        dst_swa_ptr,
        dst_ring_ptr,
        swa_cache_ptrs,
        swa_cache_row_words,
        swa_bt_ptrs,
        swa_bt_strides,
        ring_cache_ptrs,
        ring_cache_row_words,
        ring_bt_ptrs,
        ring_bt_strides,
        batch_index,
        first_block,
        num_blocks,
        n_swa,
        max_swa_blocks,
        swa_block_words,
        ring_block_words,
        BLOCK_WORDS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        swa_tasks = n_swa * num_blocks
        if pid < swa_tasks:
            layer_i = pid // num_blocks
            blk_b = pid % num_blocks
            bt_base = _load_ptr(swa_bt_ptrs + layer_i, tl.int32)
            bt_stride = tl.load(swa_bt_strides + layer_i)
            src_blk = tl.load(
                bt_base + batch_index * bt_stride + first_block + blk_b
            ).to(tl.int64)
            src_base = _load_ptr(swa_cache_ptrs + layer_i, tl.int32)
            src_row_words = tl.load(swa_cache_row_words + layer_i)
            dst_off = (
                layer_i.to(tl.int64) * max_swa_blocks + blk_b
            ) * swa_block_words
            src_off = src_blk * src_row_words
            for i in range(0, swa_block_words, BLOCK_WORDS):
                off = i + tl.arange(0, BLOCK_WORDS)
                mask = off < swa_block_words
                vals = tl.load(src_base + src_off + off, mask=mask)
                tl.store(dst_swa_ptr + dst_off + off, vals, mask=mask)
        else:
            ring_j = pid - swa_tasks
            bt_base = _load_ptr(ring_bt_ptrs + ring_j, tl.int32)
            bt_stride = tl.load(ring_bt_strides + ring_j)
            src_blk = tl.load(bt_base + batch_index * bt_stride).to(tl.int64)
            src_base = _load_ptr(ring_cache_ptrs + ring_j, tl.int32)
            src_row_words = tl.load(ring_cache_row_words + ring_j)
            dst_off = ring_j.to(tl.int64) * ring_block_words
            src_off = src_blk * src_row_words
            for i in range(0, ring_block_words, BLOCK_WORDS):
                off = i + tl.arange(0, BLOCK_WORDS)
                mask = off < ring_block_words
                vals = tl.load(src_base + src_off + off, mask=mask)
                tl.store(dst_ring_ptr + dst_off + off, vals, mask=mask)

    _PACK_KERNEL_CACHE[key] = _pack_handoff_caches_kernel
    return _pack_handoff_caches_kernel


def _get_unpack_handoff_kernel(tl, triton, _load_ptr):
    key = id(triton)
    kernel = _UNPACK_KERNEL_CACHE.get(key)
    if kernel is not None:
        return kernel

    @triton.jit(
        do_not_specialize=[
            "batch_index",
            "first_block",
            "num_blocks",
            "n_swa",
            "max_swa_blocks",
            "swa_block_words",
            "ring_block_words",
        ]
    )
    def _unpack_handoff_caches_kernel(
        src_swa_ptr,
        src_ring_ptr,
        swa_cache_ptrs,
        swa_cache_row_words,
        swa_bt_ptrs,
        swa_bt_strides,
        ring_cache_ptrs,
        ring_cache_row_words,
        ring_bt_ptrs,
        ring_bt_strides,
        batch_index,
        first_block,
        num_blocks,
        n_swa,
        max_swa_blocks,
        swa_block_words,
        ring_block_words,
        BLOCK_WORDS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        swa_tasks = n_swa * num_blocks
        if pid < swa_tasks:
            layer_i = pid // num_blocks
            blk_b = pid % num_blocks
            bt_base = _load_ptr(swa_bt_ptrs + layer_i, tl.int32)
            bt_stride = tl.load(swa_bt_strides + layer_i)
            dst_blk = tl.load(
                bt_base + batch_index * bt_stride + first_block + blk_b
            ).to(tl.int64)
            dst_base = _load_ptr(swa_cache_ptrs + layer_i, tl.int32)
            dst_row_words = tl.load(swa_cache_row_words + layer_i)
            src_off = (
                layer_i.to(tl.int64) * max_swa_blocks + blk_b
            ) * swa_block_words
            dst_off = dst_blk * dst_row_words
            for i in range(0, swa_block_words, BLOCK_WORDS):
                off = i + tl.arange(0, BLOCK_WORDS)
                mask = off < swa_block_words
                vals = tl.load(src_swa_ptr + src_off + off, mask=mask)
                tl.store(dst_base + dst_off + off, vals, mask=mask)
        else:
            ring_j = pid - swa_tasks
            bt_base = _load_ptr(ring_bt_ptrs + ring_j, tl.int32)
            bt_stride = tl.load(ring_bt_strides + ring_j)
            dst_blk = tl.load(bt_base + batch_index * bt_stride).to(tl.int64)
            dst_base = _load_ptr(ring_cache_ptrs + ring_j, tl.int32)
            dst_row_words = tl.load(ring_cache_row_words + ring_j)
            src_off = ring_j.to(tl.int64) * ring_block_words
            dst_off = dst_blk * dst_row_words
            for i in range(0, ring_block_words, BLOCK_WORDS):
                off = i + tl.arange(0, BLOCK_WORDS)
                mask = off < ring_block_words
                vals = tl.load(src_ring_ptr + src_off + off, mask=mask)
                tl.store(dst_base + dst_off + off, vals, mask=mask)

    _UNPACK_KERNEL_CACHE[key] = _unpack_handoff_caches_kernel
    return _unpack_handoff_caches_kernel


def decoder_replay_capture_sizes(vllm_config: VllmConfig, window: int) -> list[int]:
    """Row counts of the decoder replay CUDA graphs (decoder_replay_cudagraph.py),
    which D's window pass runs in too: ``decoder_replay_cudagraph_capture_sizes``,
    or by default multiples of ``window`` up to min(max_cudagraph_capture_size,
    max_num_seqs * window), coarser past 16 * window. D's scheduler keeps a
    step's window rows within the largest."""
    compilation = vllm_config.compilation_config
    sizes = list(compilation.decoder_replay_cudagraph_capture_sizes)
    if not sizes:
        bound = min(
            compilation.max_cudagraph_capture_size,
            vllm_config.scheduler_config.max_num_seqs * window,
        )
        # Replay batches hold at least `window` rows: step by window, or by 1/8
        # of the power-of-two interval once wider (256 in [2048, 4096)).
        sizes, s = [bound], window
        while s < bound:
            sizes.append(s)
            s += max(window, 1 << max(s.bit_length() - 4, 0))
    return sorted(set(sizes))


def num_handoff_slots(vllm_config: VllmConfig) -> int:
    """Record slots per pool: P holds one per request from its first step until
    D has read it, D one per load until its window has run."""
    value = os.environ.get(HANDOFF_SLOTS_ENV)
    num_slots = int(value) if value else vllm_config.scheduler_config.max_num_seqs
    if num_slots <= 0:
        raise ValueError(f"{HANDOFF_SLOTS_ENV} must be positive, got {num_slots}.")
    return num_slots


class HandoffPool:
    """One worker's record slots, in pinned host memory for NIXL to read (P) or
    write (D) and for the worker's own async copies."""

    def __init__(
        self, layout: HandoffLayout, num_slots: int, pin_memory: bool = True
    ) -> None:
        self.layout = layout
        self.num_slots = num_slots
        self.slot_bytes = _round_up(layout.num_bytes, _SLOT_ALIGN)
        self.buffer = torch.empty(
            (num_slots, self.slot_bytes), dtype=torch.uint8, pin_memory=pin_memory
        )

    @property
    def base_address(self) -> int:
        return self.buffer.data_ptr()

    @property
    def num_bytes(self) -> int:
        return self.buffer.numel()

    def record(self, slot: int) -> torch.Tensor:
        return self.buffer[slot, : self.layout.num_bytes]

    def strided_descs(self, base_address: int | None = None) -> np.ndarray:
        """NIXL descriptors of the slots (one strided row, device 0 = DRAM);
        the descriptor index of a slot is the slot."""
        base = self.base_address if base_address is None else base_address
        return np.array(
            [[base, self.slot_bytes, 0, self.slot_bytes, self.num_slots]],
            dtype=np.uint64,
        )


# The worker process's pool. The model state provides the record layout, which
# needs the bound KV caches; the NIXL connector creates and registers the pool
# when the caches are registered with it, before its handshake is published.
_layout_provider: Callable[[], HandoffLayout | None] | None = None
_pool: HandoffPool | None = None


def set_layout_provider(provider: Callable[[], HandoffLayout | None]) -> None:
    global _layout_provider
    _layout_provider = provider


def create_pool(num_slots: int) -> HandoffPool | None:
    """This worker's pool, created on first use; None without a handoff model."""
    global _pool
    if _pool is None and _layout_provider is not None:
        layout = _layout_provider()
        if layout is not None:
            _pool = HandoffPool(layout, num_slots)
    return _pool


def get_pool() -> HandoffPool | None:
    return _pool


class SlotAllocator:
    """The scheduler's free list of its instance's pool slots (the same in every
    worker of the instance)."""

    def __init__(self, num_slots: int) -> None:
        self._free = list(range(num_slots - 1, -1, -1))
        self.num_slots = num_slots

    def allocate(self) -> int | None:
        return self._free.pop() if self._free else None

    def free(self, slot: int) -> None:
        assert 0 <= slot < self.num_slots and slot not in self._free, slot
        self._free.append(slot)

    @property
    def num_free(self) -> int:
        return len(self._free)
