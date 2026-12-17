# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Intra-node lock-free /dev/shm SUM all-reduce for small CPU tensors.

Replaces multi-hop Gloo TCP recursive doubling in ``cpu_all_reduce_`` when all
ranks of a ``ProcessGroup`` share the same ``/dev/shm`` mount (e.g. single-node
DP8 / 4x2 hybrid-LB / EP8). Automatically falls back to Gloo on multi-node
topologies, isolated IPC namespaces, unsupported dtypes, or payloads larger
than ``MAX_PAYLOAD_BYTES``.
"""

from __future__ import annotations

import ctypes
import mmap
import os
import secrets
import threading
import time
import uuid
import weakref
from datetime import timedelta
from typing import Any, Callable

import numpy as np
import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from vllm.logger import init_logger

logger = init_logger(__name__)

# Maximum payload per rank in bytes (4 KiB = up to 1024 int32 elements).
MAX_PAYLOAD_BYTES = 4096
# 64-byte cache-line header per (slot, rank) record to eliminate false sharing.
_RECORD_HEADER_BYTES = 64
_RECORD_STRIDE = _RECORD_HEADER_BYTES + MAX_PAYLOAD_BYTES
_GLOBAL_HEADER_BYTES = 64
_NUM_SLOTS = 2
_MAGIC_LEN = 16

# Adaptive wait thresholds: tight spin -> sched_yield -> 100us sleep.
_SPIN_ITERS = 64
_YIELD_DURATION_S = 0.002
_SLEEP_INTERVAL_S = 0.0001

_DTYPE_TO_CODE_NP: dict[torch.dtype, tuple[int, Any]] = {
    torch.int32: (1, np.int32),
    torch.int64: (2, np.int64),
    torch.float32: (3, np.float32),
    torch.float64: (4, np.float64),
}

# ProcessGroup -> ShmCpuAllReduce. WeakKeyDictionary ensures replaced/destroyed
# process groups (e.g. fault tolerance or elastic EP) never retain stale SHM.
_REGISTRY: weakref.WeakKeyDictionary[ProcessGroup, ShmCpuAllReduce] = (
    weakref.WeakKeyDictionary()
)
_REGISTRY_LOCK = threading.Lock()

# Full sequential memory barrier via an uncontended pthread mutex (~20 ns).
_FENCE_LOCK = threading.Lock()


def _memory_fence() -> None:
    with _FENCE_LOCK:
        pass


def _is_enabled() -> bool:
    return os.environ.get("VLLM_USE_SHM_CPU_ALL_REDUCE", "1") != "0"


def _sched_yield() -> None:
    try:
        os.sched_yield()
    except (AttributeError, OSError):
        time.sleep(0)


class ShmCpuAllReduce:
    """Lock-free 2-slot ping-pong SUM all-reduce over an unlinked /dev/shm mmap.

    Correctness (single-barrier, zero-ABA proof):
      * Generations ``g = 1, 2, ...`` alternate between ``slot = g & 1``.
      * Rank ``r`` only writes ``slot = g & 1`` for generation ``g`` after
        completing generation ``g - 1``.
      * Completing generation ``g - 1`` required observing every peer ``j``
        publish ``ready_gen[(g - 1) & 1][j] == g - 1``.
      * Peer ``j`` only published ``g - 1`` after finishing all reads from
        generation ``g - 2`` (the previous use of ``slot = g & 1``).
      * Hence no rank can still be reading ``slot = g & 1`` when any rank
        writes generation ``g`` into it.
    """

    def __init__(
        self,
        mm: mmap.mmap,
        fd: int,
        rank: int,
        world_size: int,
        name: str = "",
    ) -> None:
        self._mm: mmap.mmap | None = mm
        self._fd: int = fd
        self._rank = rank
        self._world_size = world_size
        self._name = name
        self._gen = 1
        self._closed = False
        self._op_lock = threading.Lock()

        # Pre-bind ctypes header views and raw payload buffer slices per slot.
        # Every view is dropped in close() before mm.close() to avoid BufferError.
        self._gen_fields: list[list[ctypes.c_uint64]] = []
        self._meta_fields: list[list[ctypes.c_uint64]] = []
        self._peer_indices: tuple[int, ...] = tuple(
            r for r in range(world_size) if r != rank
        )
        self._peer_gen_fields: list[tuple[ctypes.c_uint64, ...]] = []
        self._peer_meta_fields: list[tuple[ctypes.c_uint64, ...]] = []
        self._payload_2d: dict[int, list[np.ndarray]] = {}

        for slot in range(_NUM_SLOTS):
            g_list: list[ctypes.c_uint64] = []
            m_list: list[ctypes.c_uint64] = []
            for r in range(world_size):
                base = _GLOBAL_HEADER_BYTES + (slot * world_size + r) * _RECORD_STRIDE
                g_list.append(ctypes.c_uint64.from_buffer(mm, base))
                m_list.append(ctypes.c_uint64.from_buffer(mm, base + 8))
            self._gen_fields.append(g_list)
            self._meta_fields.append(m_list)
            self._peer_gen_fields.append(tuple(g_list[r] for r in self._peer_indices))
            self._peer_meta_fields.append(tuple(m_list[r] for r in self._peer_indices))

        for dtype_code, np_dtype in _DTYPE_TO_CODE_NP.values():
            elem_size = np.dtype(np_dtype).itemsize
            max_elems = MAX_PAYLOAD_BYTES // elem_size
            per_slot_2d: list[np.ndarray] = []
            for slot in range(_NUM_SLOTS):
                slot_payload_off = (
                    _GLOBAL_HEADER_BYTES
                    + slot * world_size * _RECORD_STRIDE
                    + _RECORD_HEADER_BYTES
                )
                per_slot_2d.append(
                    np.ndarray(
                        shape=(world_size, max_elems),
                        dtype=np_dtype,
                        buffer=mm,
                        offset=slot_payload_off,
                        strides=(_RECORD_STRIDE, elem_size),
                    )
                )
            self._payload_2d[dtype_code] = per_slot_2d

    def can_handle(self, tensor: torch.Tensor) -> bool:
        if self._closed:
            return False
        if tensor.device.type != "cpu" or not tensor.is_contiguous():
            return False
        if tensor.dtype not in _DTYPE_TO_CODE_NP:
            return False
        nbytes = tensor.numel() * tensor.element_size()
        return 0 < nbytes <= MAX_PAYLOAD_BYTES

    def all_reduce_sum_(
        self,
        tensor: torch.Tensor,
        timeout: timedelta | None = None,
    ) -> torch.Tensor:
        """In-place deterministic SUM all-reduce across all local ranks."""
        dtype_code, _ = _DTYPE_TO_CODE_NP[tensor.dtype]
        numel = tensor.numel()
        nbytes = numel * tensor.element_size()
        meta_sig = (nbytes << 8) | dtype_code
        timeout_s = timeout.total_seconds() if timeout is not None else 0.0

        with self._op_lock:
            if self._closed:
                raise RuntimeError("ShmCpuAllReduce has been closed")

            gen = self._gen
            slot = gen & 1
            rank = self._rank
            world_size = self._world_size

            # 1. Write local payload and metadata signature into our cache line.
            slot_2d = self._payload_2d[dtype_code][slot]
            flat_np = tensor.numpy().reshape(-1)
            slot_2d[rank, :numel] = flat_np
            self._meta_fields[slot][rank].value = meta_sig

            # 2. Release barrier, then publish generation to peers.
            _memory_fence()
            self._gen_fields[slot][rank].value = gen

            # 3. Adaptive 3-tier wait for all peers to reach `gen`.
            peer_gens = self._peer_gen_fields[slot]
            deadline = (time.monotonic() + timeout_s) if timeout_s > 0.0 else 0.0
            start_t = 0.0
            iters = 0
            while True:
                all_ready = True
                for pg in peer_gens:
                    if pg.value != gen:
                        all_ready = False
                        break
                if all_ready:
                    break

                iters += 1
                if iters <= _SPIN_ITERS:
                    continue

                if start_t == 0.0:
                    start_t = time.monotonic()
                now = time.monotonic()
                if deadline > 0.0 and now >= deadline:
                    raise dist.DistBackendError(
                        f"ShmCpuAllReduce({self._name}) timed out after "
                        f"{timeout_s:.3f}s at gen={gen} "
                        f"(rank {rank}/{world_size})"
                    )
                if now - start_t < _YIELD_DURATION_S:
                    _sched_yield()
                else:
                    time.sleep(_SLEEP_INTERVAL_S)

            # 4. Acquire barrier before reading peer metadata and payloads.
            _memory_fence()
            for pm in self._peer_meta_fields[slot]:
                if pm.value != meta_sig:
                    raise RuntimeError(
                        f"ShmCpuAllReduce({self._name}) shape/dtype mismatch "
                        f"at gen={gen}: expected sig={meta_sig}, got {pm.value}"
                    )

            # 5. Sum in deterministic rank order 0..W-1 in a single C-level call.
            np.add.reduce(slot_2d[:, :numel], axis=0, out=flat_np)

            self._gen = gen + 1
            return tensor

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        # Release all exported buffer views before closing mmap.
        self._gen_fields.clear()
        self._meta_fields.clear()
        self._peer_gen_fields.clear()
        self._peer_meta_fields.clear()
        self._payload_2d.clear()
        mm = self._mm
        self._mm = None
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
        fd = self._fd
        self._fd = -1
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass

    def __del__(self) -> None:
        self.close()


def get_shm_all_reduce(group: ProcessGroup | None) -> ShmCpuAllReduce | None:
    if group is None:
        return None
    return _REGISTRY.get(group)


def unregister_shm_all_reduce(group: ProcessGroup | None) -> None:
    if group is None:
        return
    with _REGISTRY_LOCK:
        comm = _REGISTRY.pop(group, None)
    if comm is not None:
        comm.close()


def maybe_register_shm_all_reduce(
    group: ProcessGroup | None,
    *,
    store: Any | None = None,
    store_key: str | None = None,
    global_src_rank: int | None = None,
    timeout: timedelta | None = None,
    name: str = "",
    raw_all_reduce_fn: Callable[[torch.Tensor, ProcessGroup, timedelta | None], torch.Tensor]
    | None = None,
) -> ShmCpuAllReduce | None:
    """Attempt to attach an intra-node /dev/shm fast path to ``group``.

    All ranks in ``group`` must call this collectively during initialization.
    Rank 0 creates a unique file under ``/dev/shm`` with a 16-byte random magic
    cookie, exchanges ``(filename, magic)`` via ``store`` (for stateless groups)
    or ``broadcast_object_list`` (for registered groups), verifies via one Gloo
    all-reduce that every rank opened and validated the exact same inode, and
    immediately ``os.unlink``s the path so crashes can never leak ``/dev/shm``
    files. On multi-node groups or any error, returns ``None`` and ``group``
    continues using Gloo transparently.
    """
    if not _is_enabled() or group is None:
        return None
    world_size = group.size()
    if world_size <= 1:
        return None
    if not os.path.isdir("/dev/shm"):
        return None

    with _REGISTRY_LOCK:
        existing = _REGISTRY.get(group)
        if existing is not None:
            return existing

    if raw_all_reduce_fn is None:
        from vllm.distributed.utils import _gloo_cpu_all_reduce_

        raw_all_reduce_fn = _gloo_cpu_all_reduce_

    rank = group.rank()
    total_bytes = _GLOBAL_HEADER_BYTES + _NUM_SLOTS * world_size * _RECORD_STRIDE

    shm_path: str | None = None
    fd = -1
    mm: mmap.mmap | None = None
    local_ok = 0

    try:
        if rank == 0:
            filename = f"vllm_shm_ar_{os.getpid()}_{uuid.uuid4().hex[:12]}"
            shm_path = os.path.join("/dev/shm", filename)
            magic = secrets.token_bytes(_MAGIC_LEN)
            fd = os.open(shm_path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
            os.ftruncate(fd, total_bytes)
            mm = mmap.mmap(fd, total_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
            mm[:_MAGIC_LEN] = magic
            payload = f"{filename}:{magic.hex()}"
            local_ok = 1
        else:
            payload = ""

        # Exchange (filename, magic) across all ranks in the group.
        if store is not None:
            assert store_key, "store_key must be non-empty when store is provided"
            if rank == 0:
                store.set(store_key, payload)
            else:
                raw = store.get(store_key)
                payload = raw.decode("utf-8") if isinstance(raw, bytes) else str(raw)
        else:
            assert global_src_rank is not None, (
                "Either store or global_src_rank must be provided"
            )
            obj_list = [payload if rank == 0 else None]
            dist.broadcast_object_list(obj_list, src=global_src_rank, group=group)
            payload = str(obj_list[0] or "")

        if rank != 0 and ":" in payload:
            filename, magic_hex = payload.split(":", 1)
            expected_magic = bytes.fromhex(magic_hex)
            peer_path = os.path.join("/dev/shm", filename)
            try:
                fd = os.open(peer_path, os.O_RDWR)
                st = os.fstat(fd)
                if st.st_size == total_bytes:
                    mm = mmap.mmap(
                        fd, total_bytes, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE
                    )
                    if mm[:_MAGIC_LEN] == expected_magic:
                        local_ok = 1
            except OSError:
                local_ok = 0
    except Exception as exc:
        logger.debug("ShmCpuAllReduce(%s) setup error on rank %d: %s", name, rank, exc)
        local_ok = 0

    # Collective confirmation: all ranks must validate the exact same /dev/shm inode.
    vote = torch.tensor([local_ok], dtype=torch.int32, device="cpu")
    try:
        raw_all_reduce_fn(vote, group, timeout)
    finally:
        # Unlink immediately after every rank has had a chance to mmap (or fail).
        # Open mmaps keep the anonymous tmpfs inode alive until all processes exit.
        if rank == 0 and shm_path is not None:
            try:
                os.unlink(shm_path)
            except FileNotFoundError:
                pass
            except OSError:
                pass

    if int(vote.item()) != world_size or mm is None:
        if mm is not None:
            try:
                mm.close()
            except Exception:
                pass
        if fd >= 0:
            try:
                os.close(fd)
            except OSError:
                pass
        logger.info(
            "ShmCpuAllReduce(%s): disabled (local_ok=%d, sum=%d/%d); using Gloo.",
            name,
            local_ok,
            int(vote.item()),
            world_size,
        )
        return None

    comm = ShmCpuAllReduce(mm=mm, fd=fd, rank=rank, world_size=world_size, name=name)
    with _REGISTRY_LOCK:
        _REGISTRY[group] = comm
    logger.info(
        "ShmCpuAllReduce(%s): enabled lock-free /dev/shm all-reduce for %d local ranks (%d KB).",
        name,
        world_size,
        total_bytes // 1024,
    )
    return comm
