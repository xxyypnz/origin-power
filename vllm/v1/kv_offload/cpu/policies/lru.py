# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from typing_extensions import override

from vllm.v1.kv_offload.base import OffloadKey, ReqContext
from vllm.v1.kv_offload.cpu.policies.base import (
    CachePolicy,
    ChunkStatus,
    order_request_keys,
)

_HeapEntry = tuple[tuple[int, int], OffloadKey]


@dataclass(slots=True)
class _RequestRank:
    owner: object
    cache_generation: int
    rank: int


class LRUCachePolicy(CachePolicy):
    """LRU caching policy with logical recency independent of transfer pinning.

    Evictable chunks live in an in-place indexed binary min-heap keyed by
    ``(rank, key)``. A chunk's recency can therefore be updated while it is
    pinned; when it later becomes evictable, it enters the heap with the order
    assigned by the request rather than its transfer-completion time. Because
    every evictable key occupies at most one slot in the heap, pin/unpin and
    recency updates stay O(log N) (O(1) average for hot leaves) without stale
    entry accumulation or O(N) compaction pauses.

    Active requests share a provisional rank across batches, ordered by token
    position so tails precede heads. Finalization commits the request's recency.

    A use is indicated by,
     - First time the key is added (store).
     - A request-scoped access.
    """

    def __init__(self, cache_capacity: int):
        super().__init__(cache_capacity)
        self.chunks: dict[OffloadKey, ChunkStatus] = {}
        self._ranks: dict[OffloadKey, tuple[int, int]] = {}
        self._pos: dict[OffloadKey, int] = {}
        self._heap: list[_HeapEntry] = []
        self._next_rank = 0
        self._cache_generation = 0

    def _get_request_rank(self, req_context: ReqContext) -> int:
        state = req_context.get_state(_RequestRank)
        if (
            state is None
            or state.owner is not self
            or state.cache_generation != self._cache_generation
        ):
            self._next_rank += 1
            state = _RequestRank(self, self._cache_generation, self._next_rank)
            req_context.set_state(state)
        return state.rank

    def _siftup(self, idx: int) -> None:
        heap = self._heap
        pos = self._pos
        item = heap[idx]
        while idx > 0:
            parent = (idx - 1) >> 1
            pitem = heap[parent]
            if item < pitem:
                heap[idx] = pitem
                pos[pitem[1]] = idx
                idx = parent
            else:
                break
        heap[idx] = item
        pos[item[1]] = idx

    def _siftdown(self, idx: int) -> None:
        heap = self._heap
        pos = self._pos
        n = len(heap)
        item = heap[idx]
        while True:
            child = (idx << 1) + 1
            if child >= n:
                break
            right = child + 1
            if right < n and heap[right] < heap[child]:
                child = right
            citem = heap[child]
            if citem < item:
                heap[idx] = citem
                pos[citem[1]] = idx
                idx = child
            else:
                break
        heap[idx] = item
        pos[item[1]] = idx

    def _push_evictable(self, key: OffloadKey) -> None:
        entry = (self._ranks[key], key)
        idx = self._pos.get(key)
        if idx is not None:
            old = self._heap[idx]
            self._heap[idx] = entry
            if entry < old:
                self._siftup(idx)
            elif entry > old:
                self._siftdown(idx)
            return
        idx = len(self._heap)
        self._heap.append(entry)
        self._pos[key] = idx
        self._siftup(idx)

    def _push_entry(self, entry: _HeapEntry) -> None:
        idx = len(self._heap)
        self._heap.append(entry)
        self._pos[entry[1]] = idx
        self._siftup(idx)

    def _remove_evictable(self, key: OffloadKey) -> None:
        idx = self._pos.pop(key, None)
        if idx is None:
            return
        heap = self._heap
        last = heap.pop()
        if idx < len(heap):
            heap[idx] = last
            self._pos[last[1]] = idx
            if idx > 0 and last < heap[(idx - 1) >> 1]:
                self._siftup(idx)
            else:
                self._siftdown(idx)

    def _pop_min(self) -> _HeapEntry:
        heap = self._heap
        root = heap[0]
        del self._pos[root[1]]
        last = heap.pop()
        if heap:
            heap[0] = last
            self._pos[last[1]] = 0
            self._siftdown(0)
        return root

    def _update_recency(self, keys: Iterable[OffloadKey]) -> None:
        chunks = self.chunks
        ranks = self._ranks
        pos = self._pos
        heap = self._heap
        siftdown = self._siftdown
        next_rank = self._next_rank
        for key in keys:
            if key not in chunks:
                continue
            next_rank += 1
            rank = (next_rank, 0)
            ranks[key] = rank
            idx = pos.get(key)
            if idx is not None:
                heap[idx] = (rank, key)
                siftdown(idx)
        self._next_rank = next_rank

    @override
    def get(self, key: OffloadKey) -> ChunkStatus | None:
        return self.chunks.get(key)

    @override
    def insert(
        self, key: OffloadKey, chunk: ChunkStatus, req_context: ReqContext
    ) -> None:
        self.chunks[key] = chunk
        position = req_context.get_offload_key_position(key)
        if position is None:
            self._next_rank += 1
            self._ranks[key] = (self._next_rank, 0)
        else:
            self._ranks[key] = (self._get_request_rank(req_context), -position)
        if chunk.ref_cnt == 0:
            self._push_evictable(key)

    @override
    def remove(self, key: OffloadKey) -> None:
        del self.chunks[key]
        self._ranks.pop(key, None)
        self._remove_evictable(key)

    @override
    def on_request_access(
        self,
        keys: Iterable[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        request_rank = self._get_request_rank(req_context)
        chunks = self.chunks
        ranks = self._ranks
        pos = self._pos
        heap = self._heap
        siftdown = self._siftdown
        get_position = req_context.get_offload_key_position
        for key in keys:
            position = get_position(key)
            if position is None or key not in chunks:
                continue
            # All batches share one request rank; later positions precede
            # earlier ones without revisiting the already observed prefix.
            rank = (request_rank, -position)
            if ranks[key] >= rank:
                continue
            ranks[key] = rank
            idx = pos.get(key)
            if idx is not None:
                heap[idx] = (rank, key)
                siftdown(idx)

    @override
    def on_request_finished(
        self,
        key_groups: Sequence[Sequence[OffloadKey]],
        insertion_only_keys: set[OffloadKey],
        reused_keys: set[OffloadKey],
        req_context: ReqContext,
    ) -> None:
        del insertion_only_keys, reused_keys
        self._update_recency(reversed(order_request_keys(key_groups, req_context)))

    @override
    def clear(self) -> None:
        self.chunks.clear()
        self._ranks.clear()
        self._pos.clear()
        self._heap.clear()
        self._next_rank = 0
        self._cache_generation += 1

    @override
    def evict(
        self, n: int, protected: set[OffloadKey]
    ) -> list[tuple[OffloadKey, ChunkStatus]] | None:
        if n == 0:
            return []

        selected: list[tuple[_HeapEntry, ChunkStatus]] = []
        deferred: list[_HeapEntry] = []
        while self._heap and len(selected) < n:
            entry = self._pop_min()
            key = entry[1]
            if key in protected:
                deferred.append(entry)
                continue
            chunk = self.chunks[key]
            assert chunk.ref_cnt == 0
            selected.append((entry, chunk))

        if len(selected) < n:
            for entry, _ in selected:
                self._push_entry(entry)
            for entry in deferred:
                self._push_entry(entry)
            return None

        for entry in deferred:
            self._push_entry(entry)

        candidates: list[tuple[OffloadKey, ChunkStatus]] = []
        for entry, chunk in selected:
            key = entry[1]
            del self.chunks[key]
            del self._ranks[key]
            candidates.append((key, chunk))
        return candidates

    @override
    def mark_evictable(self, key: OffloadKey) -> None:
        # chunks can become evictable when,
        # store completes - i.e. ref_cnt -1 -> 0 # not in evictable heap
        # all loads complete - i.e ref_cnt 1 -> 0  # not in evictable heap
        self._push_evictable(key)

    @override
    def mark_evictable_batch(self, keys: Iterable[OffloadKey]) -> None:
        ranks = self._ranks
        pos = self._pos
        heap = self._heap
        siftup = self._siftup
        siftdown = self._siftdown
        for key in keys:
            entry = (ranks[key], key)
            idx = pos.get(key)
            if idx is not None:
                old = heap[idx]
                heap[idx] = entry
                if entry < old:
                    siftup(idx)
                elif entry > old:
                    siftdown(idx)
            else:
                idx = len(heap)
                heap.append(entry)
                pos[key] = idx
                siftup(idx)

    @override
    def mark_non_evictable(self, key: OffloadKey) -> None:
        # key must have been evictable before it was pinned.
        self._remove_evictable(key)
