# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DeepSeek-V4.1 Prefill SWA Window Checkpoint Cache.

Under ``dsv41_encoder_only_prefill`` with ``swa_bounded_replay=True``,
sliding-window (SWA) KV blocks are excluded from both the GPU prefix cache and
L2 KV offloading, so every prefix-cache hit must rewind and recompute the
trailing 128 tokens (``sliding_window``) of the hit through encoder layers
L0..L19 to rebuild SWA state. On high hit-rate multi-turn workloads (~97% hit,
~1.5K new tokens/req), that hidden 128-token replay burns ~8-15% of Prefill
compute.

This module adds an opportunistic, decoupled SWA window checkpoint cache on the
Prefill producer (zero changes to Decode, ``KVCacheManager``, ``BlockPool``,
``hash_block_size``, ``OffloadingConnector``, or ``NixlConnector``):

- **Scheduler side** (:class:`SWACheckpointIndex`): lightweight O(1) LRU index
  mapping ``BlockHash`` (the existing full-attention prefix hash at an aligned
  boundary ``P >= window``) -> ``slot_id``, with lazy grow-on-demand slot
  allocation up to ``capacity``, per-slot pin counts (for requests waiting
  between async KV completion and admission), a 2-step eviction fence (for
  async scheduling safety), single-use multi-turn parent demotion, and
  immediate invalidation on KV cache eviction.
- **Worker side** (:class:`SWACheckpointPool`): lazily-grown segmented pinned
  host slab pool (``0 B`` upfront; allocates compact 20-layer x 4-block
  ~1.29 MiB/slot windows in fixed-size slabs on demand up to ``max_slots``),
  plus a single-launch Triton pack/unpack path via a 1.29 MiB GPU staging
  buffer (~97 us combined save+load on PCIe Gen5, stream-ordered on the
  default stream).

Two pinning triggers cover both multi-turn and shared-prefix traffic:
1. **Prompt-end checkpoint**: when a Prefill request crosses its final
   block-aligned boundary ``P_end = (P_len // hash_block_size) * hash_block_size``,
   save the 4 aligned SWA blocks ``[P_end - 128, P_end)`` keyed by
   ``block_hashes[P_end // hash_block_size - 1]``.
2. **Shared-prefix junction pinning**: when a prefix hit at ``P >= 128`` misses
   this cache and falls back to 128-token bounded replay, save ``[P - 128, P)``
   right after the replay crosses ``P`` so all subsequent requests hitting ``P``
   skip the replay.

Controlled via ``VLLM_DSV41_SWA_CKPT_SLOTS`` / ``VLLM_DSV41_SWA_CKPT_SLAB_SLOTS``:
- unset: lazy slab pool starting at 0 B and growing on demand up to 16384
  slots/rank (capped at 10% of per-rank host RAM)
- ``0``: disabled (pure 128-token bounded replay fallback, for A/B testing)
- ``> 0``: exact max slot ceiling per worker rank.
"""

from __future__ import annotations

import os
from collections import OrderedDict, deque
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.models.common import dsv41_handoff
from vllm.v1.core.kv_cache_utils import ExternalBlockHash, maybe_convert_block_hash

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.core.kv_cache_utils import BlockHash

logger = init_logger(__name__)

SWA_CKPT_SLOTS_ENV = "VLLM_DSV41_SWA_CKPT_SLOTS"
SWA_CKPT_SLAB_SLOTS_ENV = "VLLM_DSV41_SWA_CKPT_SLAB_SLOTS"
_DEFAULT_MAX_SLOTS = 16384
_DEFAULT_SLAB_SLOTS = 256
# Conservative per-slot estimate (~1.29 MiB nvfp4 / ~1.45 MiB fp8) for
# auto-sizing before KV caches are allocated so Scheduler and Worker agree.
_ESTIMATED_SLOT_BYTES = 2 * 1024 * 1024
# Eviction fence in scheduler steps so an evicted slot never races with an
# in-flight worker copy under async scheduling.
_EVICT_STEP_FENCE = 2
SWA_CKPT_SIDECAR_NAMESPACE = "dsv41_swa_ckpt"


def resolve_swa_ckpt_slab_slots(max_slots: int) -> int:
    """Resolve the number of slots per lazily-allocated pinned host slab."""
    if max_slots <= 0:
        return 0
    raw = os.environ.get(SWA_CKPT_SLAB_SLOTS_ENV)
    if raw is not None and raw.strip() != "":
        slab_slots = int(raw)
        if slab_slots <= 0:
            raise ValueError(
                f"{SWA_CKPT_SLAB_SLOTS_ENV} must be > 0, got {slab_slots}."
            )
    else:
        slab_slots = _DEFAULT_SLAB_SLOTS
    return min(slab_slots, max_slots)


def resolve_swa_ckpt_num_slots(vllm_config: VllmConfig) -> int:
    """Deterministically resolve the max SWA checkpoint slot ceiling per rank.

    Both the Scheduler (EngineCore) and Worker call this function with the same
    ``VllmConfig`` and environment so both sides agree on ``capacity``. Host
    memory is NOT pre-allocated up to this ceiling: slabs grow lazily on demand.
    """
    if not getattr(vllm_config, "is_dsv41_encoder_only_prefill", False):
        return 0
    cache_cfg = getattr(vllm_config, "cache_config", None)
    if cache_cfg is None or not cache_cfg.enable_prefix_caching:
        return 0
    if not getattr(cache_cfg, "swa_bounded_replay", True):
        return 0

    raw = os.environ.get(SWA_CKPT_SLOTS_ENV)
    if raw is not None and raw.strip() != "":
        slots = int(raw)
        if slots < 0:
            raise ValueError(f"{SWA_CKPT_SLOTS_ENV} must be >= 0, got {slots}.")
        return slots

    try:
        total_ram = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 0

    parallel_cfg = getattr(vllm_config, "parallel_config", None)
    local_ranks = 1
    if parallel_cfg is not None:
        dp_local = getattr(parallel_cfg, "data_parallel_size_local", 1) or 1
        tp = getattr(parallel_cfg, "tensor_parallel_size", 1) or 1
        local_ranks = max(1, dp_local * tp)

    # Cap auto-sized pinned host memory ceiling at 10% of per-rank host RAM.
    budget_bytes = int(total_ram * 0.10) // local_ranks
    auto_slots = budget_bytes // _ESTIMATED_SLOT_BYTES
    return min(_DEFAULT_MAX_SLOTS, max(0, auto_slots))


def compute_swa_ckpt_rewind(
    window: int, num_hit_tokens: int, num_prompt_tokens: int
) -> int:
    """Compute how many tokens before ``num_hit_tokens`` must be recomputed on
    Prefill when the SWA window ``[num_hit_tokens - window, num_hit_tokens)``
    is loaded from a checkpoint.

    - If ``remaining = num_prompt_tokens - num_hit_tokens >= window``, P
      computes at least ``window`` fresh tokens, which already produces all
      ``window`` rows of L19->L20 handoff stream/pre_mix -> **0 replay**.
    - If ``0 < remaining < window``, P needs ``window - remaining`` rows before
      ``num_hit_tokens`` solely to populate the leading rows of the handoff
      stream/pre_mix. Rounding up to even guarantees ``num_hit_tokens - rewind``
      is even (since ``num_hit_tokens`` is block-aligned and even), so CR=2
      compressors never read an uninitialized ring buffer.
    """
    remaining = num_prompt_tokens - num_hit_tokens
    if remaining >= window:
        return 0
    if remaining <= 0:
        return min(window, num_hit_tokens)
    need = window - remaining
    # Round up to even for CR=2 compressor alignment.
    rewind = ((need + 1) // 2) * 2
    return min(num_hit_tokens, rewind)


@dataclass(frozen=True, slots=True)
class SWACheckpointOp:
    """One-step Worker instruction to load or save a 4-block SWA window."""

    req_id: str
    slot_id: int
    first_swa_block: int


class SWACheckpointIndex:
    """Scheduler-side O(1) LRU index for Prefill SWA window checkpoints.

    Tracks ``BlockHash -> slot_id`` with zero tensor state, lazy grow-on-demand
    slot ids (so the Worker allocates pinned slabs only as slots are needed),
    reference pins for in-flight waiting requests, a step fence to prevent
    eviction races, single-use parent-turn demotion, and immediate eviction
    invalidation via external block hashes.
    """

    def __init__(self, capacity: int) -> None:
        if capacity <= 0:
            raise ValueError(f"capacity must be positive, got {capacity}")
        self.capacity = capacity
        self._hash_to_slot: OrderedDict[BlockHash, int] = OrderedDict()
        self._ext_hash_to_hash: dict[ExternalBlockHash, BlockHash] = {}
        self._slot_to_hash: list[BlockHash | None] = []
        self._free_slots: deque[int] = deque()
        self._slot_pins: list[int] = []
        self._slot_hit_counts: list[int] = []
        # Step seq of the last worker load/save referencing each slot.
        self._slot_last_step: list[int] = []

        # Counters for observability.
        self.hits: int = 0
        self.misses: int = 0
        self.saves: int = 0
        self.evictions: int = 0
        self.invalidations: int = 0
        self.demotions: int = 0
        self.tokens_saved: int = 0
        self.ext_loads_submitted: int = 0
        self.ext_load_hits: int = 0
        self.ext_load_misses: int = 0

    def __len__(self) -> int:
        return len(self._hash_to_slot)

    @property
    def allocated_slots(self) -> int:
        """High-water mark of slot IDs handed out (upper bound on worker slabs)."""
        return len(self._slot_to_hash)

    def contains(self, block_hash: BlockHash) -> bool:
        return block_hash in self._hash_to_slot

    def peek(self, block_hash: BlockHash) -> int | None:
        return self._hash_to_slot.get(block_hash)

    def _register_ext_hash(self, block_hash: BlockHash) -> None:
        ext = maybe_convert_block_hash(block_hash)
        self._ext_hash_to_hash[ext] = block_hash

    def _unregister_ext_hash(self, block_hash: BlockHash) -> None:
        ext = maybe_convert_block_hash(block_hash)
        if self._ext_hash_to_hash.get(ext) == block_hash:
            del self._ext_hash_to_hash[ext]

    def resolve_external_hash(
        self, ext_hash: ExternalBlockHash
    ) -> BlockHash | None:
        """Map an external KV-event block hash back to a live checkpoint hash."""
        return self._ext_hash_to_hash.get(ext_hash)

    def acquire_for_load(
        self, block_hash: BlockHash, step_seq: int
    ) -> int | None:
        """Look up ``block_hash`` and pin its slot until the load is emitted or
        released. Updates LRU order on hit."""
        slot_id = self._hash_to_slot.get(block_hash)
        if slot_id is None:
            self.misses += 1
            return None
        self._hash_to_slot.move_to_end(block_hash)
        self._slot_pins[slot_id] += 1
        self._slot_hit_counts[slot_id] += 1
        self._slot_last_step[slot_id] = step_seq
        self.hits += 1
        return slot_id

    def mark_load_emitted(self, slot_id: int, step_seq: int) -> None:
        """Release the waiting pin once the load op is emitted in step_seq."""
        assert self._slot_pins[slot_id] > 0
        self._slot_pins[slot_id] -= 1
        self._slot_last_step[slot_id] = step_seq
        if self._slot_pins[slot_id] == 0 and self._slot_to_hash[slot_id] is None:
            self._free_slots.append(slot_id)

    def release_load_pin(self, slot_id: int) -> None:
        """Release a waiting pin without emitting a load (abort/preempt)."""
        assert self._slot_pins[slot_id] > 0
        self._slot_pins[slot_id] -= 1
        if self._slot_pins[slot_id] == 0 and self._slot_to_hash[slot_id] is None:
            self._free_slots.append(slot_id)

    def touch_for_sync_load(
        self, block_hash: BlockHash, step_seq: int
    ) -> int | None:
        """Look up and mark ``block_hash`` as loaded in ``step_seq`` (no
        cross-step waiting pin needed because the op is emitted immediately)."""
        slot_id = self._hash_to_slot.get(block_hash)
        if slot_id is None:
            self.misses += 1
            return None
        self._hash_to_slot.move_to_end(block_hash)
        self._slot_hit_counts[slot_id] += 1
        self._slot_last_step[slot_id] = step_seq
        self.hits += 1
        return slot_id

    def demote_if_single_use(self, block_hash: BlockHash) -> bool:
        """Move a single-use parent-turn checkpoint to the LRU eviction head.

        In linear multi-turn conversations, once turn k+1 consumes turn k's
        checkpoint and saves a deeper prompt-end checkpoint, turn k is rarely
        reused while shared-prefix junctions (hit_count >= 2) stay hot. Moving
        single-use parents to the LRU front preserves them for retries/branches
        when spare capacity exists, while evicting them first before any active
        session's latest checkpoint.
        """
        slot_id = self._hash_to_slot.get(block_hash)
        if slot_id is None or self._slot_hit_counts[slot_id] != 1:
            return False
        self._hash_to_slot.move_to_end(block_hash, last=False)
        self.demotions += 1
        return True

    def invalidate(self, block_hash: BlockHash) -> bool:
        """Invalidate a dead/evicted prefix hash and recycle its slot."""
        slot_id = self._hash_to_slot.pop(block_hash, None)
        if slot_id is None:
            return False
        self._unregister_ext_hash(block_hash)
        self._slot_to_hash[slot_id] = None
        self._slot_hit_counts[slot_id] = 0
        if self._slot_pins[slot_id] == 0:
            self._free_slots.append(slot_id)
        self.invalidations += 1
        return True

    def _allocate_slot(self, step_seq: int) -> int | None:
        """Obtain a free, lazily-grown, or LRU-evicted unpinned slot id."""
        slot_id: int | None = None
        if self._free_slots:
            for _ in range(len(self._free_slots)):
                cand = self._free_slots.popleft()
                if (
                    self._slot_pins[cand] == 0
                    and step_seq - self._slot_last_step[cand] > _EVICT_STEP_FENCE
                ):
                    slot_id = cand
                    break
                self._free_slots.append(cand)

        if slot_id is None and len(self._slot_to_hash) < self.capacity:
            slot_id = len(self._slot_to_hash)
            self._slot_to_hash.append(None)
            self._slot_pins.append(0)
            self._slot_hit_counts.append(0)
            self._slot_last_step.append(-(_EVICT_STEP_FENCE + 1))

        if slot_id is None:
            evict_hash: BlockHash | None = None
            for cand_hash, cand_slot in self._hash_to_slot.items():
                if (
                    self._slot_pins[cand_slot] == 0
                    and step_seq - self._slot_last_step[cand_slot]
                    > _EVICT_STEP_FENCE
                ):
                    evict_hash = cand_hash
                    slot_id = cand_slot
                    break
            if evict_hash is None or slot_id is None:
                return None
            del self._hash_to_slot[evict_hash]
            self._unregister_ext_hash(evict_hash)
            self._slot_to_hash[slot_id] = None
            self.evictions += 1
        return slot_id

    def allocate_for_save(
        self, block_hash: BlockHash, step_seq: int
    ) -> int | None:
        """Allocate a slot to save ``block_hash`` in ``step_seq``.

        Priority:
        1. Already cached -> touch LRU and skip redundant D2H.
        2. Reuse a recycled free slot that is unpinned and past the step fence.
        3. Lazily grow a fresh slot id up to ``capacity`` (triggering on-demand
           slab allocation on the Worker only when needed).
        4. O(1) LRU eviction from the oldest unpinned, past-fence entry.
        """
        existing = self._hash_to_slot.get(block_hash)
        if existing is not None:
            self._hash_to_slot.move_to_end(block_hash)
            return None

        slot_id = self._allocate_slot(step_seq)
        if slot_id is None:
            return None

        self._hash_to_slot[block_hash] = slot_id
        self._register_ext_hash(block_hash)
        self._slot_to_hash[slot_id] = block_hash
        self._slot_hit_counts[slot_id] = 0
        self._slot_last_step[slot_id] = step_seq
        self.saves += 1
        return slot_id

    def reserve_for_external_load(self, step_seq: int) -> int | None:
        """Reserve and pin an unpublished slot as the target for an async
        L2/L3 sidecar load. Must later be finalized via
        ``commit_external_load`` or ``abort_external_load``."""
        slot_id = self._allocate_slot(step_seq)
        if slot_id is None:
            return None
        self._slot_to_hash[slot_id] = None
        self._slot_pins[slot_id] = 1
        self._slot_hit_counts[slot_id] = 0
        self._slot_last_step[slot_id] = step_seq
        self.ext_loads_submitted += 1
        return slot_id

    def commit_external_load(
        self, slot_id: int, block_hash: BlockHash, step_seq: int
    ) -> int:
        """Publish a completed L2/L3 sidecar load into the local cache and
        return the pinned slot_id ready for worker GPU unpack.

        If another request already populated ``block_hash`` while this load was
        in flight, recycle ``slot_id`` and pin the existing cached slot instead.
        """
        assert self._slot_pins[slot_id] > 0
        assert self._slot_to_hash[slot_id] is None
        existing = self._hash_to_slot.get(block_hash)
        if existing is not None:
            self._slot_pins[slot_id] -= 1
            self._slot_last_step[slot_id] = step_seq
            if self._slot_pins[slot_id] == 0:
                self._free_slots.append(slot_id)
            self._hash_to_slot.move_to_end(block_hash)
            self._slot_pins[existing] += 1
            self._slot_hit_counts[existing] += 1
            self._slot_last_step[existing] = step_seq
            self.hits += 1
            self.ext_load_hits += 1
            return existing

        self._hash_to_slot[block_hash] = slot_id
        self._register_ext_hash(block_hash)
        self._slot_to_hash[slot_id] = block_hash
        self._slot_hit_counts[slot_id] = 1
        self._slot_last_step[slot_id] = step_seq
        self.hits += 1
        self.ext_load_hits += 1
        return slot_id

    def abort_external_load(
        self, slot_id: int, step_seq: int | None = None, count_miss: bool = True
    ) -> None:
        """Release a reserved external-load slot after miss, error, or abort."""
        assert self._slot_pins[slot_id] > 0
        self._slot_pins[slot_id] -= 1
        if step_seq is not None:
            self._slot_last_step[slot_id] = step_seq
        if self._slot_pins[slot_id] == 0 and self._slot_to_hash[slot_id] is None:
            self._free_slots.append(slot_id)
        if count_miss:
            self.ext_load_misses += 1

    def clear(self) -> None:
        """Invalidate all cached hashes (called on ``reset_prefix_cache``).

        Unpinned slots return to the free list immediately; any currently
        pinned slot is detached from the hash map and will naturally re-enter
        on eviction or remain unused until cleared.
        """
        for h, slot_id in list(self._hash_to_slot.items()):
            del self._hash_to_slot[h]
            self._unregister_ext_hash(h)
            self._slot_to_hash[slot_id] = None
            self._slot_hit_counts[slot_id] = 0
            if self._slot_pins[slot_id] == 0:
                self._free_slots.append(slot_id)


# ---------------------------------------------------------------------------
# Worker-side pinned-host pool + fast single-launch Triton pack/unpack
# ---------------------------------------------------------------------------

_SWA_CKPT_KERNEL_CACHE: dict[int, tuple[object, object]] = {}


def _get_swa_ckpt_kernels(tl, triton, _load_ptr):
    key = id(triton)
    cached = _SWA_CKPT_KERNEL_CACHE.get(key)
    if cached is not None:
        return cached

    @triton.jit(
        do_not_specialize=[
            "batch_index",
            "first_block",
            "num_blocks",
            "swa_block_words",
        ]
    )
    def _pack_swa_ckpt_kernel(
        dst_staging_ptr,  # [n_swa, num_blocks, swa_block_words] int32
        swa_cache_ptrs,  # [n_swa] int64
        swa_cache_row_words,  # [n_swa] int64
        swa_bt_ptrs,  # [n_swa] int64
        swa_bt_strides,  # [n_swa] int64
        batch_index,
        first_block,
        num_blocks,
        swa_block_words,
        BLOCK_WORDS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        layer_i = pid // num_blocks
        blk_b = pid % num_blocks
        bt_base = _load_ptr(swa_bt_ptrs + layer_i, tl.int32)
        bt_stride = tl.load(swa_bt_strides + layer_i)
        src_blk = tl.load(
            bt_base + batch_index * bt_stride + first_block + blk_b
        ).to(tl.int64)
        if src_blk <= 0:
            return
        src_base = _load_ptr(swa_cache_ptrs + layer_i, tl.int32)
        src_row_words = tl.load(swa_cache_row_words + layer_i)
        src_off = src_blk * src_row_words
        dst_off = (layer_i.to(tl.int64) * num_blocks + blk_b) * swa_block_words
        for i in range(0, swa_block_words, BLOCK_WORDS):
            off = i + tl.arange(0, BLOCK_WORDS)
            mask = off < swa_block_words
            vals = tl.load(src_base + src_off + off, mask=mask)
            tl.store(dst_staging_ptr + dst_off + off, vals, mask=mask)

    @triton.jit(
        do_not_specialize=[
            "batch_index",
            "first_block",
            "num_blocks",
            "swa_block_words",
        ]
    )
    def _unpack_swa_ckpt_kernel(
        src_staging_ptr,  # [n_swa, num_blocks, swa_block_words] int32
        swa_cache_ptrs,  # [n_swa] int64
        swa_cache_row_words,  # [n_swa] int64
        swa_bt_ptrs,  # [n_swa] int64
        swa_bt_strides,  # [n_swa] int64
        batch_index,
        first_block,
        num_blocks,
        swa_block_words,
        BLOCK_WORDS: tl.constexpr,
    ):
        pid = tl.program_id(0)
        layer_i = pid // num_blocks
        blk_b = pid % num_blocks
        bt_base = _load_ptr(swa_bt_ptrs + layer_i, tl.int32)
        bt_stride = tl.load(swa_bt_strides + layer_i)
        dst_blk = tl.load(
            bt_base + batch_index * bt_stride + first_block + blk_b
        ).to(tl.int64)
        if dst_blk <= 0:
            return
        dst_base = _load_ptr(swa_cache_ptrs + layer_i, tl.int32)
        dst_row_words = tl.load(swa_cache_row_words + layer_i)
        src_off = (layer_i.to(tl.int64) * num_blocks + blk_b) * swa_block_words
        dst_off = dst_blk * dst_row_words
        for i in range(0, swa_block_words, BLOCK_WORDS):
            off = i + tl.arange(0, BLOCK_WORDS)
            mask = off < swa_block_words
            vals = tl.load(src_staging_ptr + src_off + off, mask=mask)
            tl.store(dst_base + dst_off + off, vals, mask=mask)

    kernels = (_pack_swa_ckpt_kernel, _unpack_swa_ckpt_kernel)
    _SWA_CKPT_KERNEL_CACHE[key] = kernels
    return kernels


class SWACheckpointPool:
    """Worker-side dynamically-grown pinned-host slab pool for SWA windows.

    Allocates ``0 B`` of pinned host memory at startup and lazily grows in
    fixed-size slabs (default 256 slots ≈ 322 MiB/slab) as ``slot_id`` expands
    up to ``num_slots``.
    """

    def __init__(
        self,
        layout: dsv41_handoff.HandoffLayout,
        num_slots: int,
        device: torch.device,
        slab_slots: int | None = None,
    ) -> None:
        if layout.window % layout.swa_block_tokens != 0:
            raise ValueError(
                f"SWA window ({layout.window}) must be divisible by "
                f"swa_block_tokens ({layout.swa_block_tokens})."
            )
        self.layout = layout
        self.num_slots = num_slots
        self.slab_slots = (
            min(slab_slots, num_slots)
            if slab_slots is not None and slab_slots > 0
            else resolve_swa_ckpt_slab_slots(num_slots)
        )
        self.num_swa_layers = len(layout.swa_layer_ids)
        self.num_blocks = layout.window // layout.swa_block_tokens
        self.block_bytes = layout.swa_block_bytes
        self.slot_bytes = self.num_swa_layers * self.num_blocks * self.block_bytes
        layer_tag = (
            f"{layout.swa_layer_ids[0]}-{layout.swa_layer_ids[-1]}"
            if layout.swa_layer_ids
            else "0"
        )
        self.layout_sig = (
            f"dsv41_L{self.num_swa_layers}_{layer_tag}"
            f"_B{self.num_blocks}_N{self.slot_bytes}"
        )
        self.device = device
        self._use_pinned = device.type == "cuda"

        # Lazy slab storage: slot_id -> (_slabs[slot_id // slab_slots])[offset].
        self._slabs: list[torch.Tensor | None] = []
        self.staging = torch.empty(
            (self.num_swa_layers, self.num_blocks, self.block_bytes),
            dtype=torch.uint8,
            device=device,
        )
        self._bt_cache: (
            tuple[tuple[int, ...], tuple[torch.Tensor, torch.Tensor]] | None
        ) = None
        logger.info_once(
            "DeepSeek-V4.1 Prefill SWA checkpoint cache enabled (dynamic slabs): "
            "max=%d slots, slab=%d slots (%.0f MiB/slab), %d layers x %d blocks "
            "(%.2f MiB/slot, 0 B upfront, max %.2f GiB pinned host).",
            num_slots,
            self.slab_slots,
            (self.slab_slots * self.slot_bytes) / 2**20,
            self.num_swa_layers,
            self.num_blocks,
            self.slot_bytes / 2**20,
            (num_slots * self.slot_bytes) / 2**30,
        )

    @property
    def num_allocated_slabs(self) -> int:
        return sum(1 for slab in self._slabs if slab is not None)

    @property
    def allocated_slots(self) -> int:
        return sum(slab.shape[0] for slab in self._slabs if slab is not None)

    @property
    def allocated_bytes(self) -> int:
        return self.allocated_slots * self.slot_bytes

    def _slot_view(self, slot_id: int) -> torch.Tensor:
        if slot_id < 0 or slot_id >= self.num_slots:
            raise IndexError(
                f"SWA checkpoint slot_id {slot_id} out of range [0, {self.num_slots})"
            )
        slab_idx, offset = divmod(slot_id, self.slab_slots)
        if slab_idx >= len(self._slabs):
            self._slabs.extend([None] * (slab_idx + 1 - len(self._slabs)))
        slab = self._slabs[slab_idx]
        if slab is None:
            slab_len = min(self.slab_slots, self.num_slots - slab_idx * self.slab_slots)
            slab = torch.empty(
                (slab_len, self.num_swa_layers, self.num_blocks, self.block_bytes),
                dtype=torch.uint8,
                pin_memory=self._use_pinned,
            )
            self._slabs[slab_idx] = slab
            logger.debug(
                "DSV41 SWA checkpoint pool grew slab %d (%d slots, total=%.2f GiB).",
                slab_idx,
                slab_len,
                self.allocated_bytes / 2**30,
            )
        return slab[offset]

    def slot_tensor(self, slot_id: int) -> torch.Tensor:
        """Return the contiguous CPU uint8 tensor backing ``slot_id``
        (lazily allocating its pinned slab if needed)."""
        return self._slot_view(slot_id)

    def release_slabs(self) -> None:
        """Drop all allocated host slabs back to the OS."""
        self._slabs.clear()

    def _get_bt_meta(
        self, tables: tuple[torch.Tensor, ...], swa_groups: list[int]
    ) -> tuple[torch.Tensor, torch.Tensor]:
        key = tuple(tables[g].data_ptr() for g in swa_groups)
        cached = self._bt_cache
        if cached is not None and cached[0] == key:
            return cached[1]
        swa_bt_ptrs = torch.tensor(key, dtype=torch.int64, device=self.device)
        swa_bt_strides = torch.tensor(
            [tables[g].stride(0) for g in swa_groups],
            dtype=torch.int64,
            device=self.device,
        )
        meta = (swa_bt_ptrs, swa_bt_strides)
        self._bt_cache = (key, meta)
        return meta

    def save_from_tables(
        self,
        slot_id: int,
        model: torch.nn.Module,
        boundary: int,
        tables: tuple[torch.Tensor, ...],
        batch_index: int,
        first_block: int,
        swa_groups: list[int],
    ) -> None:
        """Pack 4 aligned SWA blocks from GPU caches into ``slot_id``."""
        dst_slot = self._slot_view(slot_id)
        if self.staging.is_cuda:
            from vllm.triton_utils import tl, triton
            from vllm.v1.worker.gpu.buffer_utils import _load_ptr

            ok, swa_ptrs, swa_row_words, _, _, n_swa, _ = (
                dsv41_handoff._get_unpack_cache_meta(
                    model, boundary, self.layout, self.device
                )
            )
            if ok and n_swa == self.num_swa_layers:
                swa_bt_ptrs, swa_bt_strides = self._get_bt_meta(tables, swa_groups)
                pack_kernel, _ = _get_swa_ckpt_kernels(tl, triton, _load_ptr)
                pack_kernel[(self.num_swa_layers * self.num_blocks,)](
                    self.staging.view(torch.int32),
                    swa_ptrs,
                    swa_row_words,
                    swa_bt_ptrs,
                    swa_bt_strides,
                    batch_index,
                    first_block,
                    self.num_blocks,
                    self.block_bytes // 4,
                    BLOCK_WORDS=1024,
                    num_warps=8,
                )
                dst_slot.copy_(self.staging, non_blocking=True)
                return

        # Fallback (CPU unit tests or unaligned caches).
        swa, _ = dsv41_handoff._cache_layers(model, boundary)
        for i, (_, cache, _) in enumerate(swa):
            ids = tables[swa_groups[i]][
                batch_index, first_block : first_block + self.num_blocks
            ].long()
            blocks = cache.index_select(0, ids).contiguous()
            dst_slot[i].copy_(
                blocks.view(torch.uint8).view(self.num_blocks, -1),
                non_blocking=self.staging.is_cuda,
            )

    def load_into_tables(
        self,
        slot_id: int,
        model: torch.nn.Module,
        boundary: int,
        tables: tuple[torch.Tensor, ...],
        batch_index: int,
        first_block: int,
        swa_groups: list[int],
    ) -> None:
        """Unpack 4 aligned SWA blocks from ``slot_id`` into GPU caches."""
        src_slot = self._slot_view(slot_id)
        if self.staging.is_cuda:
            from vllm.triton_utils import tl, triton
            from vllm.v1.worker.gpu.buffer_utils import _load_ptr

            ok, swa_ptrs, swa_row_words, _, _, n_swa, _ = (
                dsv41_handoff._get_unpack_cache_meta(
                    model, boundary, self.layout, self.device
                )
            )
            if ok and n_swa == self.num_swa_layers:
                self.staging.copy_(src_slot, non_blocking=True)
                swa_bt_ptrs, swa_bt_strides = self._get_bt_meta(tables, swa_groups)
                _, unpack_kernel = _get_swa_ckpt_kernels(tl, triton, _load_ptr)
                unpack_kernel[(self.num_swa_layers * self.num_blocks,)](
                    self.staging.view(torch.int32),
                    swa_ptrs,
                    swa_row_words,
                    swa_bt_ptrs,
                    swa_bt_strides,
                    batch_index,
                    first_block,
                    self.num_blocks,
                    self.block_bytes // 4,
                    BLOCK_WORDS=1024,
                    num_warps=8,
                )
                return

        # Fallback (CPU unit tests or unaligned caches).
        swa, _ = dsv41_handoff._cache_layers(model, boundary)
        for i, (_, cache, _) in enumerate(swa):
            ids = tables[swa_groups[i]][
                batch_index, first_block : first_block + self.num_blocks
            ].long()
            blocks = (
                src_slot[i]
                .to(device=cache.device, non_blocking=cache.is_cuda)
                .contiguous()
                .view(cache.dtype)
                .view(self.num_blocks, *cache.shape[1:])
            )
            cache.index_copy_(0, ids, blocks)
