# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import os
import threading
from collections import OrderedDict, defaultdict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from typing import Any

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer.kv_connector.v1.base import SidecarBlobKey
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.canonical_mapping import (
    derive_canonical_mappings,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.common import (
    OffloadingConnectorMetadata,
    OffloadingWorkerMetadata,
    ReqId,
)
from vllm.distributed.kv_transfer.kv_connector.v1.offloading.config import (
    get_offloading_group_ids,
)
from vllm.logger import init_logger
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheConfig,
    MambaSpec,
    UniformTypeKVCacheSpecs,
    group_kernel_blocks,
)
from vllm.v1.kv_offload.base import (
    CanonicalKVCacheRef,
    CanonicalKVCaches,
    CanonicalKVCacheTensor,
    GPULoadStoreSpec,
    LoadStoreSpec,
    OffloadingSpec,
    OffloadingWorker,
)
from vllm.v1.kv_offload.pointer_utils import resolve_device_pointers

logger = init_logger(__name__)


def resolve_offloading_sidecar_config(
    extra_config: dict[str, Any],
) -> tuple[str | None, int, int, int]:
    """Resolve L2/L3 sidecar blob storage settings from OffloadingConnector
    ``kv_connector_extra_config``.

    Returns ``(disk_dir, cpu_bytes, max_disk_bytes, io_threads)``.
    Auto-enables FS/SSD sidecar storage whenever a ``secondary_tiers`` entry
    with ``type == "fs"`` provides a ``root_dir``, or when ``sidecar_disk_dir``
    / ``sidecar_dir`` / ``sidecar_cpu_bytes`` is explicitly configured.
    """
    if extra_config.get("sidecar_enabled") is False:
        return None, 0, 0, 0

    disk_dir: str | None = extra_config.get("sidecar_disk_dir") or extra_config.get(
        "sidecar_dir"
    )
    if not disk_dir:
        secondary_tiers = extra_config.get("secondary_tiers")
        if isinstance(secondary_tiers, list):
            for tier_cfg in secondary_tiers:
                if (
                    isinstance(tier_cfg, dict)
                    and tier_cfg.get("type") == "fs"
                    and tier_cfg.get("root_dir")
                ):
                    disk_dir = os.path.join(str(tier_cfg["root_dir"]), "sidecar_blobs")
                    break

    cpu_bytes = max(0, int(extra_config.get("sidecar_cpu_bytes", 0)))
    max_disk_bytes = max(0, int(extra_config.get("sidecar_max_disk_bytes", 0)))
    io_threads = max(1, int(extra_config.get("sidecar_io_threads", 4)))
    return disk_dir, cpu_bytes, max_disk_bytes, io_threads


def _sanitize_path_component(text: str) -> str:
    safe = "".join(c if (c.isalnum() or c in "-_.") else "_" for c in text)
    return safe or "default"


class OffloadingSidecarStore:
    """Async L2 (optional RAM) + L3 (FS / NVMe SSD / 3FS) sidecar blob store
    for ``OffloadingConnector``.

    Persists content-addressed opaque blobs (e.g. 1.29 MiB DeepSeek-V4.1 SWA
    window checkpoints) using 2-level hash-sharded directories and atomic
    temp-file + ``os.replace`` writes so multiple DP/TP ranks and Prefill
    nodes sharing a PVC / 3FS mount can safely share checkpoints.
    """

    MAX_INFLIGHT_SAVES = 64

    def __init__(
        self,
        disk_dir: str | None,
        cpu_bytes: int = 0,
        max_disk_bytes: int = 0,
        io_threads: int = 4,
    ) -> None:
        self.disk_dir = disk_dir
        self.cpu_bytes = cpu_bytes
        self.max_disk_bytes = max_disk_bytes
        self._lock = threading.Lock()
        self._cpu_cache: OrderedDict[str, torch.Tensor] = OrderedDict()
        self._cpu_used_bytes: int = 0
        self._disk_lru: OrderedDict[str, int] = OrderedDict()
        self._disk_used_bytes: int = 0
        self._inflight_save_keys: set[str] = set()
        self._inflight_loads: dict[str, Future[None]] = {}
        self._cancelled_loads: set[str] = set()
        self._finished_loads: set[str] = set()
        self._failed_loads: set[str] = set()
        self._executor = ThreadPoolExecutor(
            max_workers=io_threads, thread_name_prefix="OffloadSidecarIO"
        )
        self._closed = False
        if self.disk_dir:
            os.makedirs(self.disk_dir, exist_ok=True)
        logger.info_once(
            "OffloadingConnector sidecar blob store enabled: "
            "disk_dir=%s, cpu_bytes=%d, max_disk_bytes=%d, io_threads=%d",
            self.disk_dir,
            self.cpu_bytes,
            self.max_disk_bytes,
            io_threads,
        )

    def _blob_path(self, key: SidecarBlobKey, layout_sig: str) -> str:
        assert self.disk_dir is not None
        h = key.block_hash.hex()
        ns = _sanitize_path_component(key.namespace)
        lsig = _sanitize_path_component(layout_sig)
        return os.path.join(self.disk_dir, ns, lsig, h[:3], h[3:5], f"{h}.bin")

    def _cpu_put(self, cache_key: str, data: torch.Tensor) -> None:
        nbytes = data.numel()
        if self.cpu_bytes <= 0 or nbytes > self.cpu_bytes:
            return
        with self._lock:
            old = self._cpu_cache.pop(cache_key, None)
            if old is not None:
                self._cpu_used_bytes -= old.numel()
            while (
                self._cpu_used_bytes + nbytes > self.cpu_bytes and self._cpu_cache
            ):
                _, evicted = self._cpu_cache.popitem(last=False)
                self._cpu_used_bytes -= evicted.numel()
            self._cpu_cache[cache_key] = data
            self._cpu_used_bytes += nbytes

    def _cpu_get(self, cache_key: str) -> torch.Tensor | None:
        if self.cpu_bytes <= 0:
            return None
        with self._lock:
            data = self._cpu_cache.get(cache_key)
            if data is not None:
                self._cpu_cache.move_to_end(cache_key)
            return data

    def _record_disk_file(self, path: str, size: int) -> None:
        if self.max_disk_bytes <= 0:
            return
        to_unlink: list[str] = []
        with self._lock:
            old = self._disk_lru.pop(path, None)
            if old is not None:
                self._disk_used_bytes -= old
            self._disk_lru[path] = size
            self._disk_used_bytes += size
            while (
                self._disk_used_bytes > self.max_disk_bytes and len(self._disk_lru) > 1
            ):
                evict_path, evict_size = self._disk_lru.popitem(last=False)
                self._disk_used_bytes -= evict_size
                to_unlink.append(evict_path)
        for evict_path in to_unlink:
            try:
                os.unlink(evict_path)
            except OSError:
                pass

    def save_async(
        self,
        key: SidecarBlobKey,
        host_tensor: torch.Tensor,
        ready_event: torch.Event | None = None,
        layout_sig: str = "",
    ) -> bool:
        cache_key = key.storage_key(layout_sig=layout_sig)
        with self._lock:
            if self._closed:
                return False
            if (
                cache_key in self._inflight_save_keys
                or len(self._inflight_save_keys) >= self.MAX_INFLIGHT_SAVES
            ):
                return False
            self._inflight_save_keys.add(cache_key)

        def _do_save() -> None:
            try:
                if ready_event is not None:
                    ready_event.synchronize()
                if self.cpu_bytes <= 0 and self.disk_dir is None:
                    return
                flat = host_tensor.contiguous().view(torch.uint8).view(-1)
                # Clone into a regular CPU uint8 tensor in C++ with the GIL
                # released (unlike bytes(memoryview(...)) which holds the GIL
                # across the entire ~1.3 MiB copy and stalls the worker main
                # thread by 4-13 ms when multiple saves wake up together).
                data = flat.clone()
                nbytes = data.numel()
                if self.cpu_bytes > 0:
                    self._cpu_put(cache_key, data)
                if self.disk_dir is not None:
                    final_path = self._blob_path(key, layout_sig)
                    if not os.path.exists(final_path):
                        os.makedirs(os.path.dirname(final_path), exist_ok=True)
                        tmp_path = (
                            f"{final_path}.tmp.{os.getpid()}.{threading.get_ident()}"
                        )
                        try:
                            fd = os.open(
                                tmp_path,
                                os.O_WRONLY | os.O_CREAT | os.O_TRUNC,
                                0o644,
                            )
                            try:
                                view = memoryview(data.numpy())
                                written = 0
                                while written < len(view):
                                    n = os.write(fd, view[written:])
                                    if n <= 0:
                                        raise OSError("short write")
                                    written += n
                            finally:
                                os.close(fd)
                            os.replace(tmp_path, final_path)
                            self._record_disk_file(final_path, nbytes)
                        except OSError as e:
                            logger.warning(
                                "OffloadingSidecarStore write failed for %s: %s",
                                final_path,
                                e,
                            )
                            try:
                                os.unlink(tmp_path)
                            except OSError:
                                pass
            except Exception as e:
                logger.warning("OffloadingSidecarStore save error: %s", e)
            finally:
                with self._lock:
                    self._inflight_save_keys.discard(cache_key)

        try:
            self._executor.submit(_do_save)
            return True
        except RuntimeError:
            with self._lock:
                self._inflight_save_keys.discard(cache_key)
            return False

    def start_load_async(
        self,
        req_id: str,
        key: SidecarBlobKey,
        dst_tensor: torch.Tensor,
        layout_sig: str = "",
    ) -> bool:
        cache_key = key.storage_key(layout_sig=layout_sig)
        with self._lock:
            if self._closed:
                return False
            self._cancelled_loads.discard(req_id)

        def _do_load() -> None:
            ok = False
            try:
                flat = dst_tensor.contiguous().view(torch.uint8).view(-1)
                expected_bytes = flat.numel()
                data = self._cpu_get(cache_key)
                if data is not None and data.numel() == expected_bytes:
                    flat.copy_(data)
                    ok = True
                elif self.disk_dir is not None:
                    final_path = self._blob_path(key, layout_sig)
                    try:
                        fd = os.open(final_path, os.O_RDONLY)
                        try:
                            dst_mv = memoryview(flat.numpy()).cast("B")
                            total = 0
                            while total < expected_bytes:
                                chunk = os.read(fd, expected_bytes - total)
                                if not chunk:
                                    break
                                dst_mv[total : total + len(chunk)] = chunk
                                total += len(chunk)
                            # Verify exact size (no trailing bytes).
                            if total == expected_bytes and not os.read(fd, 1):
                                ok = True
                                if self.cpu_bytes > 0:
                                    self._cpu_put(cache_key, flat.clone())
                        finally:
                            os.close(fd)
                    except FileNotFoundError:
                        ok = False
                    except OSError as e:
                        logger.warning(
                            "OffloadingSidecarStore read failed for %s: %s",
                            final_path,
                            e,
                        )
                        ok = False
            except Exception as e:
                logger.warning(
                    "OffloadingSidecarStore load error for req %s: %s", req_id, e
                )
                ok = False
            finally:
                with self._lock:
                    self._inflight_loads.pop(req_id, None)
                    if req_id in self._cancelled_loads:
                        self._cancelled_loads.discard(req_id)
                    else:
                        self._finished_loads.add(req_id)
                        if not ok:
                            self._failed_loads.add(req_id)

        try:
            fut = self._executor.submit(_do_load)
            with self._lock:
                self._inflight_loads[req_id] = fut
            return True
        except RuntimeError:
            return False

    def poll_loads(self) -> tuple[set[str], set[str]]:
        with self._lock:
            if not self._finished_loads:
                return set(), set()
            done, self._finished_loads = self._finished_loads, set()
            failed, self._failed_loads = self._failed_loads, set()
            return done, failed

    def cancel_load(self, req_id: str) -> None:
        with self._lock:
            self._cancelled_loads.add(req_id)
            self._finished_loads.discard(req_id)
            self._failed_loads.discard(req_id)
            fut = self._inflight_loads.pop(req_id, None)
        if fut is not None:
            fut.cancel()

    def shutdown(self) -> None:
        with self._lock:
            self._closed = True
            self._cancelled_loads.clear()
            self._finished_loads.clear()
            self._failed_loads.clear()
            self._inflight_loads.clear()
        self._executor.shutdown(wait=True, cancel_futures=True)


class OffloadingConnectorWorker:
    """Implementation of Worker side methods."""

    def __init__(
        self,
        spec: OffloadingSpec,
        vllm_config: "VllmConfig",
        kv_cache_config: KVCacheConfig,
    ):
        self.spec = spec
        self.vllm_config = vllm_config
        self.kv_cache_config = kv_cache_config
        self.worker: OffloadingWorker | None = None
        # Non-writers still ack: pending_count waits for world_size per job.
        self._is_store_writer = (
            not self.spec.replicated_layout
            or self.spec.config.canonical_layout
            or self.spec.config.parallel.rank % self.spec.config.parallel.tp_size == 0
        )

        # job_id -> req_id for in-flight loads (None for sync loads).
        self._load_jobs: dict[int, ReqId | None] = {}
        self._failed_recving: set[ReqId] = set()
        self._unsubmitted_store_jobs: list[
            tuple[int, GPULoadStoreSpec, LoadStoreSpec]
        ] = []
        self._connector_worker_meta = OffloadingWorkerMetadata()
        disk_dir, cpu_bytes, max_disk_bytes, io_threads = (
            resolve_offloading_sidecar_config(self.spec.extra_config)
        )
        self._sidecar_store: OffloadingSidecarStore | None = (
            OffloadingSidecarStore(
                disk_dir=disk_dir,
                cpu_bytes=cpu_bytes,
                max_disk_bytes=max_disk_bytes,
                io_threads=io_threads,
            )
            if (disk_dir is not None or cpu_bytes > 0)
            else None
        )

    def _init_worker(self, kv_caches: CanonicalKVCaches) -> None:
        self._kv_caches = kv_caches
        self.worker = self.spec.get_worker(kv_caches)

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        kv_cache_config = self.kv_cache_config
        selected_group_ids = get_offloading_group_ids(kv_cache_config)
        selected_groups = tuple(
            kv_cache_config.kv_cache_groups[group_id] for group_id in selected_group_ids
        )
        mappings = derive_canonical_mappings(
            self.vllm_config, kv_cache_config, kv_caches
        )

        # layer_name -> (num_blocks, page_size_bytes) tensor
        tensors_per_block: dict[str, tuple[torch.Tensor, ...]] = {}
        # layer_name -> size of (un-padded) page in bytes
        unpadded_page_size_bytes: dict[str, int] = {}
        # layer_name -> size of page in bytes
        page_size_bytes: dict[str, int] = {}
        for kv_cache_group in selected_groups:
            assert not kv_cache_group.host_resident
            num_blocks = kv_cache_config.num_blocks
            group_layer_names = kv_cache_group.layer_names
            group_kv_cache_spec = kv_cache_group.kv_cache_spec
            if isinstance(group_kv_cache_spec, UniformTypeKVCacheSpecs):
                per_layer_specs = group_kv_cache_spec.kv_cache_specs
            else:
                per_layer_specs = {}
            for layer_name in group_layer_names:
                layer_kv_cache_spec = per_layer_specs.get(
                    layer_name, group_kv_cache_spec
                )
                ref = group_kernel_blocks(kv_caches[layer_name], num_blocks)
                page = layer_kv_cache_spec.page_size_bytes
                elem_size = ref.element_size()
                byte_offset = ref.storage_offset() * elem_size
                # Packed layouts (e.g. DSv4) interleave layers per block, so the
                # attention tensor's stride(0) (the manager-block stride) exceeds
                # page_size_bytes; other layouts have stride(0) == page_size_bytes.
                block_stride_bytes = (
                    ref.stride(0) * elem_size
                    if isinstance(layer_kv_cache_spec, AttentionSpec)
                    else page
                )
                tensors_per_block[layer_name] = (
                    torch.tensor([], dtype=torch.int8, device=ref.device).set_(
                        ref.untyped_storage(),
                        byte_offset,
                        (num_blocks, page),
                        (block_stride_bytes, 1),
                    ),
                )
                page_size_bytes[layer_name] = page

                if isinstance(layer_kv_cache_spec, AttentionSpec):
                    unpadded_page_size_bytes[layer_name] = (
                        layer_kv_cache_spec.unpadded_page_size_bytes
                    )
                elif isinstance(layer_kv_cache_spec, MambaSpec):
                    unpadded_page_size_bytes[layer_name] = replace(
                        layer_kv_cache_spec, page_size_padded=None
                    ).page_size_bytes
                else:
                    raise NotImplementedError

        # Packed layouts (e.g. DSv4) interleave all layers within each manager
        # block: a layer view's block stride exceeds its page size. Offload the
        # whole packed block as a single transfer region.
        packed_layer_name = next(
            (
                layer_name
                for layer_name, (tensor,) in tensors_per_block.items()
                if tensor.stride(0) != tensor.shape[1]
            ),
            None,
        )
        if (
            packed_layer_name is not None
            and kv_cache_config.hisparse_host_num_blocks is None
        ):
            (tensor,) = tensors_per_block[packed_layer_name]
            num_blocks = tensor.shape[0]
            block_stride = tensor.stride(0)
            packed_tensor = tensor.as_strided(
                (num_blocks, block_stride),
                (block_stride, 1),
                storage_offset=0,
            )
            self._init_worker(
                CanonicalKVCaches(
                    [CanonicalKVCacheTensor(packed_tensor, block_stride)],
                    [[CanonicalKVCacheRef(0, block_stride)] for _ in selected_groups],
                )
            )
            return

        block_tensors: list[CanonicalKVCacheTensor] = []
        block_data_refs: dict[str, list[CanonicalKVCacheRef]] = defaultdict(list)
        # Layers that alias the same bytes (cache groups overlay each other) share
        # one transfer region: exactly the views with equal address and strides.
        aliased_layers: dict[tuple[int, tuple[int, ...]], list[str]] = defaultdict(list)
        for layer_name, layer_tensors in tensors_per_block.items():
            view = layer_tensors[0]
            aliased_layers[(view.data_ptr(), view.stride())].append(layer_name)

        for tensor_layer_names in aliased_layers.values():
            assert len({len(tensors_per_block[n]) for n in tensor_layer_names}) == 1

            first_layer_name = tensor_layer_names[0]
            for tensor in tensors_per_block[first_layer_name]:
                block_tensors.append(
                    CanonicalKVCacheTensor(
                        tensor=tensor,
                        page_size_bytes=page_size_bytes[first_layer_name],
                    )
                )

                curr_tensor_idx = len(block_tensors) - 1
                for layer_name in tensor_layer_names:
                    mapping = (
                        mappings.get(layer_name)
                        if len(tensors_per_block[first_layer_name]) == 1
                        else None
                    )
                    assert (
                        mapping is None
                        or mapping.local_page_size_bytes
                        == unpadded_page_size_bytes[layer_name]
                    )
                    block_data_refs[layer_name].append(
                        CanonicalKVCacheRef(
                            tensor_idx=curr_tensor_idx,
                            page_size_bytes=(unpadded_page_size_bytes[layer_name]),
                            mapping=mapping,
                        )
                    )

        group_data_refs: list[list[CanonicalKVCacheRef]] = []
        for kv_cache_group in selected_groups:
            group_refs: list[CanonicalKVCacheRef] = []
            for layer_name in kv_cache_group.layer_names:
                group_refs += block_data_refs[layer_name]
            group_data_refs.append(group_refs)

        canonical_kv_caches = CanonicalKVCaches(
            tensors=block_tensors,
            group_data_refs=group_data_refs,
        )

        self._init_worker(canonical_kv_caches)

    def handle_preemptions(self, kv_connector_metadata: OffloadingConnectorMetadata):
        assert self.worker is not None

        # Pop jobs_to_flush from store_jobs into _unsubmitted_store_jobs
        # so the existing submission loop below submits them before wait().
        if kv_connector_metadata.jobs_to_flush:
            for job_id in kv_connector_metadata.jobs_to_flush:
                entry = kv_connector_metadata.store_jobs.pop(job_id, None)
                if entry is not None:
                    if not self._is_store_writer:
                        self._connector_worker_meta.mark_completed(job_id)
                        continue
                    assert isinstance(entry.src_spec, GPULoadStoreSpec)
                    self._unsubmitted_store_jobs.append(
                        (job_id, entry.src_spec, entry.dst_spec)
                    )

        # Submit deferred stores from previous step (and jobs_to_flush above).
        for job_id, src_spec, dst_spec in self._unsubmitted_store_jobs:
            assert isinstance(src_spec, GPULoadStoreSpec)
            device_ptrs = resolve_device_pointers(src_spec, self._kv_caches)
            success = self.worker.submit_store(job_id, device_ptrs, dst_spec)
            assert success
        self._unsubmitted_store_jobs.clear()

        if kv_connector_metadata.jobs_to_flush:
            self.worker.wait(kv_connector_metadata.jobs_to_flush)

    def start_kv_transfers(
        self,
        metadata: OffloadingConnectorMetadata,
        load_wait_event: torch.Event | None = None,
    ):
        assert self.worker is not None
        for job_id, src_spec, dst_spec in self._unsubmitted_store_jobs:
            assert isinstance(src_spec, GPULoadStoreSpec)
            device_ptrs = resolve_device_pointers(src_spec, self._kv_caches)
            success = self.worker.submit_store(job_id, device_ptrs, dst_spec)
            assert success
        self._unsubmitted_store_jobs.clear()

        sync_job_ids: set[int] = set()
        for job_id, entry in metadata.load_jobs.items():
            assert isinstance(entry.dst_spec, GPULoadStoreSpec)
            device_ptrs = resolve_device_pointers(entry.dst_spec, self._kv_caches)
            load_kw: dict[str, Any] = (
                {"wait_event": load_wait_event}
                if load_wait_event is not None
                else {}
            )
            if entry.sync:
                # Its request already runs this step: no finished_recving.
                sync_job_ids.add(job_id)
                self._load_jobs[job_id] = None
                success = self.worker.submit_load(
                    job_id,
                    entry.src_spec,
                    device_ptrs,
                    expedited=True,
                    **load_kw,
                )
            else:
                self._load_jobs[job_id] = entry.req_id
                success = self.worker.submit_load(
                    job_id,
                    entry.src_spec,
                    device_ptrs,
                    **load_kw,
                )
            assert success
        if sync_job_ids:
            self.worker.wait(sync_job_ids)

    def prepare_store_kv(self, metadata: OffloadingConnectorMetadata):
        for job_id, entry in metadata.store_jobs.items():
            if not self._is_store_writer:
                # Gate before queueing: no _unsubmitted_store_jobs entry.
                self._connector_worker_meta.mark_completed(job_id)
                continue
            # NOTE(orozery): defer the store to the beginning of the next
            # engine step, so that offloading starts AFTER transfers related
            # to token sampling, thereby avoiding delays to token generation.
            assert isinstance(entry.src_spec, GPULoadStoreSpec)
            self._unsubmitted_store_jobs.append(
                (job_id, entry.src_spec, entry.dst_spec)
            )

    def get_finished(self, finished_req_ids: set[str]) -> tuple[set[str], set[str]]:
        """Returns:
        tuple of (finished_sending, finished_recving). Stores never
        emit finished_sending — the scheduler tracks store completion
        via kv_connector_worker_meta.completed_jobs and fences any
        block reuse via jobs_to_flush. Loads still emit
        finished_recving so the base scheduler can resume requests
        blocked on remote KV (and free aborted-during-load reqs).

        """
        assert self.worker is not None
        finished_recving: set[str] = set()
        for transfer_result in self.worker.get_finished():
            job_id = transfer_result.job_id
            is_load = job_id in self._load_jobs
            if not transfer_result.success:
                self._connector_worker_meta.mark_completed(job_id, success=False)
                req_id = self._load_jobs.pop(job_id, None)
                if is_load and req_id is None:
                    # Its request already ran this step on the unloaded KV,
                    # which failed_recving cannot undo.
                    raise RuntimeError(f"KV offload sync load job {job_id} failed")
                if req_id is not None:
                    self._failed_recving.add(req_id)
                    finished_recving.add(req_id)
                continue
            if (
                transfer_result.transfer_time is not None
                and transfer_result.transfer_size is not None
            ):
                if is_load:
                    stats = self._connector_worker_meta.transfer_stats.load
                else:
                    stats = self._connector_worker_meta.transfer_stats.store
                stats.record(
                    transfer_result.transfer_size,
                    transfer_result.transfer_time,
                )

            self._connector_worker_meta.mark_completed(job_id)
            req_id = self._load_jobs.pop(job_id, None)
            if req_id is not None:
                finished_recving.add(req_id)

        return set(), finished_recving

    def take_failed_recving(self) -> set[ReqId]:
        """Drain the requests whose load failed since the last call."""
        failed_recving, self._failed_recving = self._failed_recving, set()
        return failed_recving

    def build_connector_worker_meta(self) -> OffloadingWorkerMetadata | None:
        """Return completed transfer job IDs since the last call."""
        if not self._connector_worker_meta.completed_jobs:
            return None
        meta = self._connector_worker_meta
        self._connector_worker_meta = OffloadingWorkerMetadata()
        return meta

    def shutdown(self) -> None:
        self._unsubmitted_store_jobs.clear()
        self._load_jobs.clear()
        self._failed_recving.clear()
        self._connector_worker_meta = OffloadingWorkerMetadata()
        if self._sidecar_store is not None:
            self._sidecar_store.shutdown()
        if self.worker is not None:
            self.worker.shutdown()

    @property
    def supports_sidecar_blobs(self) -> bool:
        return self._sidecar_store is not None

    def save_sidecar_blob_async(
        self,
        key: SidecarBlobKey,
        host_tensor: torch.Tensor,
        ready_event: torch.Event | None = None,
        layout_sig: str = "",
    ) -> bool:
        if self._sidecar_store is None:
            return False
        if not self._is_store_writer:
            return True
        return self._sidecar_store.save_async(
            key, host_tensor, ready_event=ready_event, layout_sig=layout_sig
        )

    def start_load_sidecar_blob_async(
        self,
        req_id: str,
        key: SidecarBlobKey,
        dst_tensor: torch.Tensor,
        layout_sig: str = "",
    ) -> bool:
        if self._sidecar_store is None:
            return False
        return self._sidecar_store.start_load_async(
            req_id, key, dst_tensor, layout_sig=layout_sig
        )

    def poll_sidecar_blob_loads(self) -> tuple[set[str], set[str]]:
        if self._sidecar_store is None:
            return set(), set()
        return self._sidecar_store.poll_loads()

    def cancel_sidecar_blob_load(self, req_id: str) -> None:
        if self._sidecar_store is not None:
            self._sidecar_store.cancel_load(req_id)
