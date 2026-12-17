# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Pull-specific (READ) worker-side logic for the NIXL connector."""

import os
import queue
import threading
import time
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import numpy as np

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds, EngineId
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlConnectorMetadata,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import (
    ReadSpec,
    _is_attention_spec,
)
from vllm.logger import init_logger
from vllm.utils.math_utils import cdiv

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

# Slack (seconds) subtracted from D's exported block-expiry deadline on the turn-2
# readback, absorbing clock-offset error and read latency.
_KV_BLOCKS_EXPIRY_SAFETY_MARGIN = 5.0


class NixlPullConnectorWorker(NixlBaseConnectorWorker):
    """Pull-specific (READ) worker logic."""

    def __init__(
        self,
        vllm_config: "VllmConfig",
        engine_id: str,
        kv_cache_config: "KVCacheConfig",
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)
        # Registration generation of each remote engine's loaded agent.
        self._remote_registration_generations: dict[EngineId, int] = {}
        # Single-thread background I/O actor for kv_consumer pull workers.
        # Offloads blocking make_prepped_xfer/transfer/check_xfer_state calls
        # (which release the GIL in nixl_cu13/_bindings.so) off the GPU worker
        # main thread while preserving strict single-threaded nixl_wrapper
        # access (100% compatible with num_threads=0 UCX workaround).
        kv_role = (
            vllm_config.kv_transfer_config.kv_role
            if vllm_config.kv_transfer_config is not None
            else None
        )
        self._async_io_enabled: bool = (
            kv_role == "kv_consumer"
            and not self._bidirectional_kv_xfer_enabled
            and os.environ.get("VLLM_NIXL_ASYNC_CONSUMER_IO", "1") == "1"
        )
        self._io_cmd_queue: queue.Queue[Any] = queue.Queue()
        self._io_done_queue: queue.Queue[tuple[str, ReqMeta, bool]] = queue.Queue()
        self._io_stats_queue: queue.Queue[KVConnectorStats] = queue.Queue()
        self._io_stop_event = threading.Event()
        self._io_thread: threading.Thread | None = None
        if self._async_io_enabled:
            logger.info(
                "NixlPullConnectorWorker async single-thread consumer I/O enabled "
                "(engine_id=%s).",
                engine_id,
            )

    def _ensure_io_thread(self) -> None:
        if self._io_thread is not None and self._io_thread.is_alive():
            return
        self._io_stop_event.clear()
        self._io_thread = threading.Thread(
            target=self._nixl_io_loop,
            name=f"nixl-pull-io-{self.engine_id[:8]}",
            daemon=True,
        )
        self._io_thread.start()

    def _process_recv_batch(
        self,
        reqs_to_recv: list[tuple[str, ReqMeta]],
        heartbeat_by_engine: dict[EngineId, Any],
    ) -> None:
        for req_id, meta in reqs_to_recv:
            meta.local_physical_block_ids = self._logical_to_kernel_block_ids(
                meta.local_block_ids,
                getattr(self, "_group_physical_blocks_per_logical", None)
                or self._physical_blocks_per_logical_kv_block,
            )
            assert meta.remote is not None
            remote_engine_id = meta.remote.engine_id
            logger.debug(
                "start_load_kv for request %s from remote engine %s. "
                "Num local_block_ids: %s. Num remote_block_ids: %s. ",
                req_id,
                remote_engine_id,
                len(meta.local_physical_block_ids),
                len(meta.remote.block_ids),
            )
            if meta.awaiting_kvs or any(meta.local_block_ids):
                self._recving_metadata[req_id] = meta
            self._read_blocks_for_req(req_id, meta)

        while not self._ready_requests.empty():
            try:
                req_id, meta = self._ready_requests.get_nowait()
            except queue.Empty:
                break
            if (
                meta.remote is not None
                and meta.remote.engine_id in self._evicted_engines
            ):
                logger.warning(
                    "Dropping queued read for %s: remote engine %s was TTL-evicted.",
                    req_id,
                    meta.remote.engine_id,
                )
                self._handle_failed_transfer(
                    req_id, None, self._recv_failures, record_failed_transfer=False
                )
                continue
            self._read_blocks_for_req(req_id, meta)

        if heartbeat_by_engine:
            self._send_heartbeats(
                SimpleNamespace(heartbeat_by_engine=heartbeat_by_engine)  # type: ignore[arg-type]
            )

    def _poll_recv_completions_io(self) -> None:
        if (
            not self._recving_transfers
            and not self._recv_failures
            and self._failed_recv_reqs.empty()
        ):
            return
        done_recving, newly_failed = self._pop_done_transfers(self._recving_transfers)
        if newly_failed:
            self._recv_failures.update(newly_failed)

        while not self._failed_recv_reqs.empty():
            try:
                req_id = self._failed_recv_reqs.get_nowait()
            except queue.Empty:
                break
            self._handle_failed_transfer(
                req_id, None, self._recv_failures, record_failed_transfer=False
            )

        failed_recv_reqs: set[str] = set()
        if self._recv_failures:
            for req_id in tuple(self._recv_failures):
                if req_id not in self._recving_metadata:
                    self._recv_failures.remove(req_id)
                elif req_id not in self._recving_transfers:
                    self._recv_failures.remove(req_id)
                    failed_recv_reqs.add(req_id)
            done_recving.update(failed_recv_reqs)

        if done_recving:
            self._check_dsv41_handoff_records(done_recving, failed_recv_reqs)
            for req_id in done_recving:
                meta = self._recving_metadata.pop(req_id, None)
                if meta is None:
                    logger.warning(
                        "Async NIXL I/O: %s missing from _recving_metadata", req_id
                    )
                    continue
                is_failed = req_id in failed_recv_reqs
                if is_failed:
                    self._pending_recv_notifs.pop(req_id, None)
                else:
                    assert meta.remote is not None
                    self._send_pending_recv_notifs(req_id, meta.remote.engine_id)
                self._io_done_queue.put((req_id, meta, is_failed))

        if not self.xfer_stats.is_empty():
            self._io_stats_queue.put(self.xfer_stats.clone_and_reset())

    def _nixl_io_loop(self) -> None:
        last_cleanup = time.perf_counter()
        while not self._io_stop_event.is_set():
            has_inflight = bool(
                self._recving_transfers
                or self._recv_failures
                or not self._ready_requests.empty()
                or not self._failed_recv_reqs.empty()
            )
            timeout = 0.001 if has_inflight else 0.005
            cmds: list[Any] = []
            try:
                item = self._io_cmd_queue.get(timeout=timeout)
                cmds.append(item)
                while True:
                    cmds.append(self._io_cmd_queue.get_nowait())
            except queue.Empty:
                pass

            stop_requested = False
            try:
                for cmd in cmds:
                    if cmd is None or cmd[0] == "stop":
                        stop_requested = True
                        break
                    if cmd[0] == "load":
                        self._process_recv_batch(cmd[1], cmd[2])
                if stop_requested:
                    break
                # Drain any newly ready handshakes even if no new load command arrived.
                if not self._ready_requests.empty():
                    self._process_recv_batch([], {})
                self._poll_recv_completions_io()
                now = time.perf_counter()
                if now - last_cleanup >= 0.1:
                    self._cleanup_remote_engines()
                    last_cleanup = now
            except Exception:
                logger.exception("Unhandled error in NixlPullConnectorWorker I/O loop")

    def get_transfer_results(self) -> KVConnectorTransferResults:
        if not self._async_io_enabled:
            return super().get_transfer_results()

        done_recving: set[str] = set()
        failed_recv_reqs: set[str] = set()
        completed_ok: list[tuple[str, ReqMeta]] = []
        while True:
            try:
                req_id, meta, is_failed = self._io_done_queue.get_nowait()
            except queue.Empty:
                break
            done_recving.add(req_id)
            if is_failed:
                failed_recv_reqs.add(req_id)
                if not self._is_hma_required and not self._has_multiple_kv_cache_groups:
                    self._invalid_block_ids.put(set(meta.local_block_ids[0]))
                logger.warning(
                    "Skipping KV post-processing for failed request %s",
                    req_id,
                )
            else:
                completed_ok.append((req_id, meta))

        if completed_ok:
            self._post_process_received_requests(completed_ok)

        return KVConnectorTransferResults(
            finished_sending=set(),
            finished_recving=done_recving,
            failed_recving=failed_recv_reqs,
        )

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        if not self._async_io_enabled:
            return super().get_kv_connector_stats()
        agg: KVConnectorStats | None = None
        while True:
            try:
                snap = self._io_stats_queue.get_nowait()
            except queue.Empty:
                break
            if agg is None:
                agg = snap
            else:
                agg.aggregate(snap)
        return agg

    def shutdown(self) -> None:
        if self._io_thread is not None and self._io_thread.is_alive():
            self._io_stop_event.set()
            self._io_cmd_queue.put(("stop",))
            self._io_thread.join(timeout=5.0)
        super().shutdown()

    def start_load_kv(self, metadata: NixlConnectorMetadata):
        """Start loading by triggering non-blocking nixl_xfer.
        We check for these trnxs to complete in each step().
        """
        if (
            self._async_io_enabled
            and not metadata.reqs_to_send
            and not metadata.reqs_in_batch
            and not metadata.reqs_not_processed
        ):
            self._ensure_io_thread()
            reqs_to_recv = list(metadata.reqs_to_recv.items())
            hb_by_engine = dict(metadata.heartbeat_by_engine)
            if reqs_to_recv or hb_by_engine:
                self._io_cmd_queue.put(("load", reqs_to_recv, hb_by_engine))
            return

        for req_id, meta in metadata.reqs_to_recv.items():
            meta.local_physical_block_ids = self._logical_to_kernel_block_ids(
                meta.local_block_ids,
                getattr(self, "_group_physical_blocks_per_logical", None)
                or self._physical_blocks_per_logical_kv_block,
            )
            assert meta.remote is not None
            # Remote block IDs are kept logical here; expanded in
            # _read_blocks_for_req using the remote engine's phys ratio.
            remote_engine_id = meta.remote.engine_id
            logger.debug(
                "start_load_kv for request %s from remote engine %s. "
                "Num local_block_ids: %s. Num remote_block_ids: %s. ",
                req_id,
                remote_engine_id,
                len(meta.local_physical_block_ids),
                len(meta.remote.block_ids),
            )
            # Full local hits and aborted cleanup only notify P; no recv is awaited.
            # On a full local hit:
            # - Notification failure must not fail the request: its KV is local.
            # - Receive completion must not be reported: num_external_tokens == 0,
            #   so the scheduler never entered WAITING_FOR_REMOTE_KVS to begin with.
            # Aborted cleanup requests have already been removed from the scheduler.
            if meta.awaiting_kvs or any(meta.local_block_ids):
                self._recving_metadata[req_id] = meta
            self._read_blocks_for_req(req_id, meta)

        # Start transfers for requests whose handshakes have now finished.
        while not self._ready_requests.empty():
            req_id, meta = self._ready_requests.get_nowait()
            if (
                meta.remote is not None
                and meta.remote.engine_id in self._evicted_engines
            ):
                # A queued read can outlive TTL eviction. A new handshake for
                # this stale entry could write into reused destination blocks.
                logger.warning(
                    "Dropping queued read for %s: remote engine %s was TTL-evicted.",
                    req_id,
                    meta.remote.engine_id,
                )
                self._handle_failed_transfer(
                    req_id, None, self._recv_failures, record_failed_transfer=False
                )
                continue
            self._read_blocks_for_req(req_id, meta)

        if self.pcp_rank > 0 and not self.pcp_dcp_sharded:
            # Replicated-KV PCP: only PCP rank 0 serves the KV, so this rank
            # has nothing to send. Report the requests as sent right away so
            # the scheduler-side aggregation (world_size workers, and any
            # sibling connector inside a MultiConnector) still completes.
            self._replicated_pcp_done_sending.update(metadata.reqs_to_send)
            return

        # Keep around the requests that have been part of a batch. This is
        # needed because async scheduling pushes the misalignment between the
        # moment in which requests expiration is set (P side) and the moment in
        # which blocks are read from D. As P can now more easily lag behind D
        # while processing the next batch, we make sure to only set an
        # expiration for requests that have not been read from D yet.
        for req_id in metadata.reqs_in_batch:
            self._reqs_to_process.add(req_id)

        # Remove all requests that are not to be processed (eg aborted).
        for req_id in metadata.reqs_not_processed:
            self._reqs_to_process.discard(req_id)
            # We should never get an abort after setting an expiry timer
            assert req_id not in self._reqs_to_send

        # Add to requests that are waiting to be read and track expiration.
        # Deadlines are stamped with the scheduler process's perf_counter,
        # which is not comparable to ours when the worker runs in another
        # process on another node (perf_counter epochs differ by boot time).
        # Rebase the remaining TTL onto our clock; broadcast latency only
        # lengthens the lease, which is the safe direction. A cross-node
        # epoch gap larger than the TTL otherwise expires the lease on
        # arrival and the blocks are freed before D reads them.
        now_local = time.perf_counter()
        for req_id, expiration_time in metadata.reqs_to_send.items():
            if req_id in self._reqs_to_process:
                if metadata.scheduler_clock:
                    expiration_time = now_local + (
                        expiration_time - metadata.scheduler_clock
                    )
                self._reqs_to_send[req_id] = expiration_time

        # Send heartbeats to P-side engines to keep KV blocks alive while
        # requests sit in the D scheduler WAITING queue.
        self._send_heartbeats(metadata)

    def _is_turn2_read_expired(self, meta: ReqMeta) -> bool:
        """Whether D's cached blocks for this turn-2 readback have (nearly) expired."""
        assert meta.remote is not None
        blocks_expiry_time = meta.remote.blocks_expiry_time
        # Deadline may be absent (router may not forward it) -> read as usual.
        if blocks_expiry_time is None or not meta.local_physical_block_ids:
            return False
        clock_offset = self._engine_clock_offset[meta.remote.engine_id]
        deadline = blocks_expiry_time - clock_offset
        return time.perf_counter() + _KV_BLOCKS_EXPIRY_SAFETY_MARGIN >= deadline

    def _read_blocks_for_req(self, req_id: str, meta: ReqMeta):
        assert meta.remote is not None and self.transfer_topo is not None
        engine_id = meta.remote.engine_id
        if engine_id in self._invalid_remote_engines:
            self._handle_failed_transfer(
                req_id, None, self._recv_failures, record_failed_transfer=False
            )
            return
        generation = meta.remote.registration_generation
        if self._remote_registration_generations.get(engine_id, 0) < generation:
            # The remote registered its KV cache again, eg after a sleep.
            if engine_id in self._remote_agents:
                self._cleanup_remote_engine(engine_id, log_eviction=False)
            self._remote_registration_generations[engine_id] = generation
        if engine_id not in self._remote_agents:
            # Also re-handshakes queued requests that outlived invalid-peer cleanup.
            self._background_nixl_handshake(req_id, engine_id, meta)
            return
        # Update last activity from this remote. Mind that cleanup is done on main
        # thread (this one), so we don't race on this structure.
        self._engine_last_active[engine_id] = time.perf_counter()

        if self._bidirectional_kv_xfer_enabled and self._is_turn2_read_expired(meta):
            logger.warning(
                "Declining expired remote read for %s from engine %s.",
                req_id,
                engine_id,
            )
            self.xfer_stats.record_kv_expired_req()
            # KV expiry is reported separately from transport failures, so only
            # the state cleanup side of _handle_failed_transfer runs here.
            self._handle_failed_transfer(
                req_id, None, self._recv_failures, record_failed_transfer=False
            )
            return

        plan = self.tp_mappings[engine_id]
        remote_info = self.transfer_topo.get_engine_info(engine_id)
        tp_ratio = self.transfer_topo.tp_ratio(remote_info.remote_tp_size)

        dcp_active = self.dcp_size > 1 or remote_info.remote_dcp_size > 1
        different_block_sizes = (
            self.block_size != remote_info.remote_block_size
            or remote_info.remote_physical_blocks_per_logical
            != self._physical_blocks_per_logical_kv_block
        )
        block_size_ratio = self.transfer_topo.block_size_ratio(
            remote_info.remote_block_size
        )
        local_block_ids = meta.local_physical_block_ids
        encoder_only = (
            getattr(
                getattr(self, "vllm_config", None),
                "uses_dsv41_encoder_only_handoff",
                False,
            )
            and not dcp_active
        )
        if encoder_only and different_block_sizes:
            raise NotImplementedError(
                "Encoder-only NIXL pulls require matching producer and "
                "consumer KV block geometry."
            )
        if (
            local_block_ids
            and different_block_sizes
            and not dcp_active
            and meta.remote.num_tokens is None
        ):
            # P's block size is only known after the handshake, so this is the
            # earliest point to reject a pull the blocks can't be paired for.
            logger.error_once(
                "Declining remote reads from engine %s: different P/D block "
                "sizes require remote_num_tokens in kv_transfer_params. Make "
                "the proxy forward it.",
                engine_id,
            )
            self._handle_failed_transfer(
                req_id, None, self._recv_failures, record_failed_transfer=False
            )
            return

        if any(len(group) > 0 for group in meta.local_block_ids):
            # The scheduler waits for finished_recving from *every* worker.
            # Under DCP a rank's slice can legitimately come out empty when its
            # interleaved positions fall past the end of the sequence. _read_blocks
            # then takes the notify-only path without registering a transfer.
            # Seed the entry so this rank still reports completion.
            self._recving_transfers.setdefault(req_id, [])

        remote_region_groups = self.dst_region_group_ids[engine_id]
        local_region_groups = self.region_group_ids or remote_region_groups
        pairs = self._dst_pairs[engine_id]
        num_groups = len(meta.local_block_ids)

        def group_ids(block_ids: BlockIds, rank: int) -> list[list[int]]:
            return [
                list(block_ids[g]) if rank in plan.source_ranks_per_group[g] else []
                for g in range(num_groups)
            ]

        if not local_block_ids:
            # Region expansion cannot index empty groups. Pass empty specs to
            # _read_blocks so its existing cache-hit notification path runs.
            read_specs = [
                ReadSpec(remote_rank=rank, local_block_ids=[], remote_block_ids=[])
                for rank in plan.all_source_ranks
            ]
        elif not pairs.groups_match:
            # The two sides put some layer in different cache groups: read each
            # region at its own blocks. Regions may appear in different orders
            # (e.g. remote packed BLHNC rows expanded ahead of unpacked indexer
            # regions), as long as local and remote regions form a 1:1 pairing.
            if (
                len(pairs.local) != self.num_regions
                or len(pairs.remote) != self.num_regions
                or len(set(pairs.local)) != self.num_regions
                or len(set(pairs.remote)) != self.num_regions
                or any(r < 0 or r >= len(remote_region_groups) for r in pairs.remote)
            ):
                raise NotImplementedError(
                    "Different NIXL cache-group layouts need the same KV regions "
                    "on both sides"
                )
            if not self.use_mla or self._has_mamba:
                raise NotImplementedError(
                    "Different NIXL cache-group layouts are only supported for "
                    "pure MLA models"
                )
            if dcp_active and self._dcp_replicated_groups:
                raise NotImplementedError(
                    "Region-mapped NIXL pulls with DCP do not support "
                    "DCP-replicated MLA draft groups"
                )
            if self.block_size != remote_info.remote_block_size:
                raise NotImplementedError(
                    "Region-mapped NIXL transfers require matching physical block sizes"
                )
            remote_physical_block_ids = self._logical_to_kernel_block_ids(
                meta.remote.block_ids,
                remote_info.remote_physical_blocks_per_logical,
            )
            remote_by_region = self._block_ids_by_region(
                remote_physical_block_ids, remote_region_groups
            )
            local_by_region = self._block_ids_by_region(
                local_block_ids, local_region_groups
            )
            remote_for_local = [0] * self.num_regions
            for remote_r, local_r in zip(pairs.remote, pairs.local, strict=True):
                remote_for_local[local_r] = remote_r
            remote_by_local_region = [
                remote_by_region[remote_for_local[local_r]]
                for local_r in range(self.num_regions)
            ]
            num_computed_blocks = None
            num_remote_blocks = None
            if (
                (meta.remote.num_tokens is not None or encoder_only)
                and meta.local_num_computed_blocks
                and all(group >= 0 for group in local_region_groups)
                and all(
                    remote_region_groups[remote_for_local[local_r]] >= 0
                    for local_r in range(self.num_regions)
                )
            ):
                transfer_groups = self.kv_cache_config.transfer_group_ids
                group_ratios = getattr(
                    self, "_group_physical_blocks_per_logical", ()
                )
                num_computed_blocks = [
                    meta.local_num_computed_blocks[transfer_groups[group]]
                    * (
                        group_ratios[group]
                        if group < len(group_ratios)
                        else self._physical_blocks_per_logical_kv_block
                    )
                    for group in local_region_groups
                ]
                if meta.remote.num_tokens is not None:
                    num_remote_blocks = cdiv(
                        meta.remote.num_tokens, remote_info.remote_block_size
                    )
                else:
                    non_empty = [len(r) for r in remote_by_local_region if r]
                    num_remote_blocks = min(non_empty) if non_empty else 0
            elif any(local_by_region) and (
                dcp_active
                or remote_info.remote_physical_blocks_per_logical
                != self._physical_blocks_per_logical_kv_block
            ):
                raise NotImplementedError(
                    "Region-mapped pulls with DCP or different logical block sizes "
                    "require remote_num_tokens, per-group prefix counts "
                    "and unshared regions"
                )
            read_specs = []
            for rank in plan.all_source_ranks:
                matched_local, matched_remote_in_local = (
                    self._apply_prefix_caching_by_region(
                        local_by_region,
                        remote_by_local_region,
                        num_computed_blocks=num_computed_blocks,
                        num_remote_blocks=num_remote_blocks,
                        remote_rank=rank,
                        remote_dcp_size=remote_info.remote_dcp_size,
                    )
                )
                matched_remote: list[list[int]] = [[] for _ in remote_region_groups]
                for local_r, blocks in enumerate(matched_remote_in_local):
                    matched_remote[remote_for_local[local_r]] = blocks
                read_specs.append(
                    ReadSpec(
                        rank,
                        matched_local,
                        matched_remote,
                        block_ids_by_region=True,
                    )
                )
            meta.region_blocks_to_zero = [
                list(blocks[sum(len(spec.local_block_ids[r]) for spec in read_specs) :])
                for r, blocks in enumerate(local_by_region)
            ]
        elif not dcp_active and different_block_sizes:
            assert meta.remote.num_tokens is not None
            meta.remote.block_ids = self._logical_to_kernel_block_ids(
                meta.remote.block_ids,
                remote_info.remote_physical_blocks_per_logical,
            )
            local_ids, remote_ids, meta.covered_sub_blocks = (
                self._pair_blocks_by_last_token(
                    meta.local_physical_block_ids,
                    meta.remote.block_ids,
                    meta.remote.num_tokens,
                    block_size_ratio,
                    remote_info.remote_physical_blocks_per_logical,
                )
            )
            read_specs = [
                ReadSpec(
                    remote_rank=rank,
                    local_block_ids=group_ids(local_ids, rank),
                    remote_block_ids=group_ids(remote_ids, rank),
                )
                for rank in plan.all_source_ranks
            ]
        else:
            remote_logical_block_ids = meta.remote.block_ids
            if encoder_only:
                transfer_groups = self.kv_cache_config.transfer_group_ids
                if (
                    len(remote_logical_block_ids) != len(transfer_groups)
                    or len(meta.local_block_ids) != len(transfer_groups)
                    or len(meta.local_num_computed_blocks)
                    != len(self.kv_cache_config.kv_cache_groups)
                ):
                    raise ValueError("Encoder-only NIXL transfer groups do not match.")
                aligned_remote: list[list[int]] = []
                for group_index, (remote_group, local_group) in enumerate(
                    zip(remote_logical_block_ids, meta.local_block_ids, strict=True)
                ):
                    if not local_group:
                        aligned_remote.append([])
                        continue
                    cached = meta.local_num_computed_blocks[
                        transfer_groups[group_index]
                    ]
                    end = cached + len(local_group)
                    if end > len(remote_group):
                        raise ValueError(
                            "Encoder-only NIXL producer blocks do not cover "
                            "the consumer's uncached range."
                        )
                    # The producer may hold a partial final block that D
                    # discarded before bounded replay. Match positions using
                    # D's actual local hit, not the difference in list lengths.
                    aligned_remote.append(list(remote_group[cached:end]))
                remote_logical_block_ids = aligned_remote
            meta.remote.block_ids = self._logical_to_kernel_block_ids(
                remote_logical_block_ids,
                remote_info.remote_physical_blocks_per_logical,
            )

            read_specs = []
            for rank in plan.all_source_ranks:
                if dcp_active:
                    local_ids = group_ids(meta.local_block_ids, rank)
                    remote_ids = group_ids(remote_logical_block_ids, rank)
                    for g in range(num_groups):
                        if not local_ids[g] or not _is_attention_spec(
                            self._group_spec_types[g]
                        ):
                            continue
                        if g in self._dcp_replicated_groups:
                            # Every remote rank holds the whole group: read it
                            # from one rank, paired as a non-DCP read (end-trim
                            # the remote to the blocks D still needs).
                            ranks = plan.source_ranks_per_group[g]
                            if rank != ranks[self.tp_rank % len(ranks)]:
                                local_ids[g] = remote_ids[g] = []
                                continue
                            num_local = len(local_ids[g])
                            assert num_local <= len(remote_ids[g]), (
                                f"Group {g}: decode needs {num_local} blocks, "
                                f"prefill sent {len(remote_ids[g])}"
                            )
                            remote_ids[g] = remote_ids[g][-num_local:]
                            continue
                        local_ids[g], remote_ids[g] = self._apply_dcp_prefix_caching(
                            local_ids[g],
                            remote_ids[g],
                            remote_rank=rank,
                            local_dcp_size=self.dcp_size,
                            local_dcp_rank=self.dcp_rank,
                            remote_dcp_size=remote_info.remote_dcp_size,
                            local_num_computed_blocks=(
                                meta.local_num_computed_blocks[g]
                            ),
                        )
                    local_physical_ids = self._logical_to_kernel_block_ids(
                        local_ids, self._physical_blocks_per_logical_kv_block
                    )
                    remote_physical_ids = self._logical_to_kernel_block_ids(
                        remote_ids,
                        remote_info.remote_physical_blocks_per_logical,
                    )
                    # DCP requires equal logical block sizes, so the lists start
                    # and end at the same token and pair by position.
                    if block_size_ratio > 1:
                        local_physical_ids, remote_physical_ids = (
                            self._map_block_ids_for_block_size_ratio(
                                local_physical_ids,
                                remote_physical_ids,
                                block_size_ratio,
                            )
                        )
                else:
                    local_physical_ids = group_ids(meta.local_physical_block_ids, rank)
                    remote_physical_ids = group_ids(meta.remote.block_ids, rank)
                read_specs.append(
                    ReadSpec(
                        remote_rank=rank,
                        local_block_ids=local_physical_ids,
                        remote_block_ids=remote_physical_ids,
                    )
                )

        # D may have to perform multiple reads from different remote ranks.
        # Pure MLA reads once because its cache is replicated. Hybrid
        # MLA+SSM still needs one read per SSM source rank. With DCP, pure
        # MLA may also read from multiple ranks (disjoint token slices).
        if self.use_mla and tp_ratio < 0 and not self._has_mamba and not dcp_active:
            assert len(read_specs) == 1

        for i, spec in enumerate(read_specs):
            remote_block_size = remote_info.remote_block_size
            logger.debug(
                "Remote agent %s available, calling _read_blocks"
                " on remote rank %s with remote block size %s for req %s",
                meta.remote.engine_id,
                spec.remote_rank,
                remote_block_size,
                req_id,
            )
            # Get side handles.
            if tp_ratio < 0 and (not self.use_mla or len(read_specs) > 1):
                # Remote tp_size > local tp_size: we must perform multiple
                # reads. Get the memory chunk onto which we will write to.
                split_key = (tp_ratio, remote_block_size)
                local_xfer_side_handle = self.src_xfer_handles_by_tp_ratio[split_key][i]
                local_dram_handle = (
                    self._dram_src_handles_by_tp_ratio[split_key][i]
                    if self._mixed_mem_types
                    else None
                )
            else:
                # Single read from remote, we write to the whole memory region.
                # Also handle remote block size different from local block size.
                local_xfer_side_handle = self.src_xfer_handles_by_block_size[
                    remote_block_size
                ]
                local_dram_handle = (
                    self._dram_src_handles_by_block_size[remote_block_size]
                    if self._mixed_mem_types
                    else None
                )

            # Destination handle: remote_engine_id -> remote_rank -> handle.
            remote_xfer_side_handle = self.dst_xfer_side_handles[meta.remote.engine_id][
                spec.remote_rank
            ]

            # Once a read routes the request to failure reporting, the
            # scheduler may free and reuse its blocks, so no sibling READs
            # may be posted (and P must not be notified).
            if not self._read_blocks(
                read_spec=spec,
                request_id=req_id,
                dst_engine_id=meta.remote.engine_id,
                remote_request_id=meta.remote.request_id,
                local_xfer_side_handle=local_xfer_side_handle,
                local_dram_handle=local_dram_handle,
                remote_xfer_side_handle=remote_xfer_side_handle,
                expected_consumers=plan.local_consumers,
                awaiting_kvs=meta.awaiting_kvs,
                # One read of the (replicated) handoff record per request.
                dsv41_handoff=meta.dsv41_handoff if i == 0 else None,
                use_resident_vram=meta.hisparse_use_resident_vram,
            ):
                return

        if self.use_mla and tp_ratio < 0 and len(read_specs) == 1:
            # ..but we still need to notify the other remote ranks that we
            # have the blocks we need so they can update the request state.
            # Same thing for DCP (tp_size == dcp_size), so the raw tp_ratio already
            # reflects whether any remote replica is left unchosen.
            notif_id = f"{meta.remote.request_id}:{plan.local_consumers}".encode()
            remote_agents = self._remote_agents[meta.remote.engine_id]
            for rank_to_notify, agent in remote_agents.items():
                if rank_to_notify != (0, read_specs[0].remote_rank):
                    try:
                        self.nixl_wrapper.send_notif(agent, notif_msg=notif_id)
                    except Exception as e:
                        self._record_remote_disconnect(meta.remote.engine_id, e)
                        self._log_failure(
                            failure_type="notification_failed",
                            msg="Remote rank will not update request state. "
                            "This may indicate network issues.",
                            req_id=req_id,
                            error=e,
                            dst_engine_id=meta.remote.engine_id,
                            remote_rank=rank_to_notify[1],
                            remote_agent_name=agent,
                        )
                        self.xfer_stats.record_failed_notification()

    def _read_blocks(
        self,
        read_spec: ReadSpec,
        dst_engine_id: str,
        request_id: str,
        remote_request_id: str,
        local_xfer_side_handle: int,
        local_dram_handle: int | None,
        remote_xfer_side_handle: int,
        expected_consumers: int,
        awaiting_kvs: bool,
        dsv41_handoff: tuple[int, int] | None = None,
        use_resident_vram: bool = False,
    ) -> bool:
        """Post a READ point-to-point xfer request from a single local worker to
        a single remote worker.

        ``dsv41_handoff`` (local slot, remote slot) also reads the request's
        DeepSeek-V4.1 handoff record; P is notified once both reads are done,
        since it frees the blocks and the record slot on that notification.

        Returns True when the read was posted (or was unnecessary), False
        when the request was routed to failure reporting — the caller must
        not post further transfers for it.
        """
        assert self.transfer_topo is not None
        remote_rank = read_spec.remote_rank
        local_block_ids = read_spec.local_block_ids
        remote_block_ids = read_spec.remote_block_ids

        remote_info = self.transfer_topo.get_engine_info(dst_engine_id)
        block_size_ratio = self.transfer_topo.block_size_ratio(
            remote_info.remote_block_size
        )
        # NOTE(rob): having the staging blocks be on the READER side is
        # not going to work well (since we will have to call rearrange tensors).
        # after we detect the txn is complete (which means we cannot make the
        # read trxn async easily). If we want to make "READ" happen cleanly,
        # then we will need to have the staging blocks on the remote side.

        # NOTE(rob): according to nvidia the staging blocks are used to
        # saturate IB with heterogeneous TP sizes.

        # Number of local workers that will notify this producer worker.
        # Propagate on notification so dst worker can wait before freeing.
        notif_id = f"{remote_request_id}:{expected_consumers}".encode()

        # Full prefix cache hit: do not need to read remote blocks,
        # just notify P worker that we have the blocks we need.
        if not any(len(group) > 0 for group in local_block_ids):
            # A full prefix cache hit is indicated with an empty list.
            agent_name = self._remote_agents[dst_engine_id][(0, remote_rank)]
            try:
                self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_id)
            except Exception as e:
                self._record_remote_disconnect(dst_engine_id, e)
                self._log_failure(
                    failure_type="notification_failed",
                    msg="P worker blocks will be freed after timeout. "
                    "This may indicate network issues.",
                    req_id=request_id,
                    error=e,
                    dst_engine_id=dst_engine_id,
                    remote_rank=remote_rank,
                    remote_agent_name=agent_name,
                )
                self.xfer_stats.record_failed_notification()
            # Report even on notification failure: the KV is already local, and
            # an unreported parked request would hold its blocks forever.
            # Notify-only recvs must stay unreported (scheduler asserts).
            if awaiting_kvs:
                self._recving_transfers.setdefault(request_id, [])
            return True

        if not read_spec.block_ids_by_region:
            assert (
                len(remote_block_ids)
                == len(local_block_ids)
                == len(self.kv_cache_config.transfer_groups)
            )
            if not (self.dcp_size > 1 or remote_info.remote_dcp_size > 1):
                local_block_ids, remote_block_ids = self._apply_prefix_caching(
                    decode_block_ids=local_block_ids,
                    prefill_block_ids=remote_block_ids,
                    decode_physical_per_logical=(
                        self._physical_blocks_per_logical_kv_block
                    ),
                    prefill_physical_per_logical=(
                        remote_info.remote_physical_blocks_per_logical
                    ),
                )

        # NOTE (nicolo) With homogeneous TP, each TP worker loads KV from
        # corresponding rank. With heterogeneous TP, fixing D>P, the D tp
        # workers will issue xfers to parts of the P worker remote kv caches.

        # Get descs ids. Pair k reads remote region pairs.remote[k] into local
        # region pairs.local[k], at its cache group's blocks (its own regions'
        # blocks for region-mapped reads).
        pairs = self._dst_pairs[dst_engine_id]
        by_region = read_spec.block_ids_by_region
        direct_resident_vram = (
            use_resident_vram
            and self._mixed_mem_types
            and by_region
            and block_size_ratio == 1
            and getattr(self, "_hisparse_resident_src_handle", None) is not None
        )
        remote_block_descs_ids: np.ndarray | None = None
        local_block_descs_ids: np.ndarray | None = None
        if not direct_resident_vram:
            remote_block_descs_ids = self._compute_desc_ids(
                block_ids=remote_block_ids,
                dst_num_blocks=self.dst_num_blocks[dst_engine_id],
                block_size_ratio=None,
                physical_blocks_per_logical=(
                    remote_info.remote_physical_blocks_per_logical
                ),
                region_num_blocks=(
                    self.dst_region_num_blocks.get(dst_engine_id) or None
                ),
                pairs=(pairs.remote, pairs.remote if by_region else pairs.group),
                ssm_regions=pairs.remote_ssm_regions,
            )
            local_block_descs_ids = self._compute_desc_ids(
                block_ids=local_block_ids,
                dst_num_blocks=self.dst_num_blocks[self.engine_id],
                block_size_ratio=block_size_ratio,
                physical_blocks_per_logical=self._physical_blocks_per_logical_kv_block,
                region_num_blocks=(
                    self.dst_region_num_blocks.get(self.engine_id) or None
                ),
                pairs=(pairs.local, pairs.local if by_region else pairs.group),
            )
            assert len(local_block_descs_ids) == len(remote_block_descs_ids)

        handoff_dlists: tuple[int, int] | None = None
        if dsv41_handoff is not None:
            handoff_dlists = self._dsv41_handoff_dlists(dst_engine_id, remote_rank)
            if handoff_dlists is None:
                logger.warning(
                    "Request %s: engine %s advertised no compatible handoff "
                    "record pool; failing its load.",
                    request_id,
                    dst_engine_id,
                )
                self._handle_failed_transfer(
                    request_id, None, self._recv_failures, record_failed_transfer=False
                )
                return False

        # Prepare transfer with Nixl.
        handle = None
        try:
            if direct_resident_vram:
                self._read_blocks_resident_vram(
                    request_id=request_id,
                    dst_engine_id=dst_engine_id,
                    local_block_size_key=remote_info.remote_block_size,
                    local_device_handle=local_xfer_side_handle,
                    remote_xfer_side_handle=remote_xfer_side_handle,
                    local_block_ids=local_block_ids,
                    remote_block_ids=remote_block_ids,
                    notif_agent=self._remote_agents[dst_engine_id][(0, remote_rank)],
                    notif_id=notif_id,
                )
            elif self._mixed_mem_types:
                assert local_block_descs_ids is not None
                assert remote_block_descs_ids is not None
                self._read_blocks_mixed(
                    request_id=request_id,
                    local_block_size_key=remote_info.remote_block_size,
                    local_device_handle=local_xfer_side_handle,
                    local_dram_handle=local_dram_handle,
                    remote_xfer_side_handle=remote_xfer_side_handle,
                    local_block_descs_ids=local_block_descs_ids,
                    remote_block_descs_ids=remote_block_descs_ids,
                    notif_agent=self._remote_agents[dst_engine_id][(0, remote_rank)],
                    notif_id=notif_id,
                )
            elif handoff_dlists is not None:
                assert local_block_descs_ids is not None
                assert remote_block_descs_ids is not None
                # Notify P only once the handoff record is read too.
                handle = self.nixl_wrapper.make_prepped_xfer(
                    "READ",
                    local_xfer_side_handle,
                    local_block_descs_ids,
                    remote_xfer_side_handle,
                    remote_block_descs_ids,
                )
                self._pending_recv_notifs.setdefault(request_id, []).append(
                    (self._remote_agents[dst_engine_id][(0, remote_rank)], notif_id)
                )
                self.nixl_wrapper.transfer(handle)
                self._recving_transfers[request_id].append(handle)
            else:
                assert local_block_descs_ids is not None
                assert remote_block_descs_ids is not None
                handle = self.nixl_wrapper.make_prepped_xfer(
                    "READ",
                    local_xfer_side_handle,
                    local_block_descs_ids,
                    remote_xfer_side_handle,
                    remote_block_descs_ids,
                    notif_msg=notif_id,
                )

                # Begin async xfer.
                self.nixl_wrapper.transfer(handle)

                # Use handle to check completion in future step().
                self._recving_transfers[request_id].append(handle)
            if handoff_dlists is not None:
                assert dsv41_handoff is not None
                handle = None
                local_slot, remote_slot = dsv41_handoff
                handle = self.nixl_wrapper.make_prepped_xfer(
                    "READ",
                    handoff_dlists[0],
                    [local_slot],
                    handoff_dlists[1],
                    [remote_slot],
                )
                self.nixl_wrapper.transfer(handle)
                self._recving_transfers[request_id].append(handle)
            return True
        except Exception as e:
            self._log_failure(
                failure_type="transfer_setup_failed",
                req_id=request_id,
                msg="Deferring failure reporting until outstanding transfers finish",
                error=e,
                dst_engine_id=dst_engine_id,
                remote_rank=remote_rank,
            )
            if not self._handle_failed_transfer(
                request_id,
                handle,
                self._recv_failures,
                error=e,
                remote_engine_id=dst_engine_id,
            ):
                assert handle is not None
                self._recving_transfers[request_id].append(handle)
            return False

    def _read_blocks_resident_vram(
        self,
        request_id: str,
        dst_engine_id: str,
        local_block_size_key: int,
        local_device_handle: int,
        remote_xfer_side_handle: int,
        local_block_ids: BlockIds,
        remote_block_ids: BlockIds,
        notif_agent: str,
        notif_id: bytes,
    ) -> None:
        """Issue GPUDirect VRAM READs into HiSparse resident + indexer regions."""
        assert self._hisparse_resident_src_handle is not None
        pairs = self._dst_pairs[dst_engine_id]
        remote_region_counts = (
            self.dst_region_num_blocks.get(dst_engine_id)
            or [self.dst_num_blocks[dst_engine_id]] * len(pairs.remote)
        )
        remote_offsets = np.cumsum([0, *remote_region_counts[:-1]])
        local_offsets = np.cumsum([0, *self.region_num_blocks[:-1]])
        desc_pos = self._desc_pos_by_block_size[local_block_size_key]

        res_local_parts: list[np.ndarray] = []
        res_remote_parts: list[np.ndarray] = []
        vram_local_parts: list[np.ndarray] = []
        vram_remote_parts: list[np.ndarray] = []
        for remote_r, local_r in zip(pairs.remote, pairs.local, strict=True):
            l_blocks = np.asarray(local_block_ids[local_r], dtype=np.int64)
            r_blocks = np.asarray(remote_block_ids[remote_r], dtype=np.int64)
            assert l_blocks.size == r_blocks.size
            if l_blocks.size == 0:
                continue
            rem_ids = remote_offsets[remote_r] + r_blocks
            if local_r in self._hisparse_resident_region_offsets:
                res_local_parts.append(
                    self._hisparse_resident_region_offsets[local_r] + l_blocks
                )
                res_remote_parts.append(rem_ids)
            else:
                vram_local_parts.append(desc_pos[local_offsets[local_r] + l_blocks])
                vram_remote_parts.append(rem_ids)

        reads: list[tuple[int, np.ndarray, np.ndarray]] = []
        if res_local_parts:
            reads.append(
                (
                    self._hisparse_resident_src_handle,
                    np.concatenate(res_local_parts),
                    np.concatenate(res_remote_parts),
                )
            )
        if vram_local_parts:
            reads.append(
                (
                    local_device_handle,
                    np.concatenate(vram_local_parts),
                    np.concatenate(vram_remote_parts),
                )
            )

        handles: list[int] = []
        try:
            for local_handle, l_ids, r_ids in reads:
                handles.append(
                    self.nixl_wrapper.make_prepped_xfer(
                        "READ",
                        local_handle,
                        l_ids,
                        remote_xfer_side_handle,
                        r_ids,
                    )
                )
        except Exception:
            for handle in handles:
                if not self._try_release_xfer_handle(request_id, handle):
                    self._recving_transfers[request_id].append(handle)
            raise

        self._pending_recv_notifs.setdefault(request_id, []).append(
            (notif_agent, notif_id)
        )
        for i, handle in enumerate(handles):
            try:
                self.nixl_wrapper.transfer(handle)
            except Exception:
                for unstarted in handles[i:]:
                    if not self._try_release_xfer_handle(request_id, unstarted):
                        self._recving_transfers[request_id].append(unstarted)
                raise
            self._recving_transfers[request_id].append(handle)

    def _read_blocks_mixed(
        self,
        request_id: str,
        local_block_size_key: int,
        local_device_handle: int,
        local_dram_handle: int | None,
        remote_xfer_side_handle: int,
        local_block_descs_ids: np.ndarray,
        remote_block_descs_ids: np.ndarray,
        notif_agent: str,
        notif_id: bytes,
    ) -> None:
        """Split a READ across the local DRAM and device descriptor lists."""
        desc_is_dram = self._desc_is_dram_by_block_size[local_block_size_key]
        desc_pos = self._desc_pos_by_block_size[local_block_size_key]
        local_ids = np.asarray(local_block_descs_ids)
        remote_ids = np.asarray(remote_block_descs_ids)
        is_dram = desc_is_dram[local_ids]

        if self._skip_dram_xfer:
            # TP rank 0 reads the DRAM (shared host pool) part for every
            # local rank; keep only the device part. Register the request
            # even if nothing is left, so it still completes and notifies.
            keep = ~is_dram
            local_ids = local_ids[keep]
            remote_ids = remote_ids[keep]
            is_dram = is_dram[keep]
            self._recving_transfers.setdefault(request_id, [])
        assert local_dram_handle is not None or not is_dram.any()
        reads = (
            (is_dram, local_dram_handle),
            (~is_dram, local_device_handle),
        )
        handles: list[int] = []
        try:
            for mask, local_handle in reads:
                if mask.any():
                    handles.append(
                        self.nixl_wrapper.make_prepped_xfer(
                            "READ",
                            local_handle,
                            desc_pos[local_ids[mask]],
                            remote_xfer_side_handle,
                            remote_ids[mask],
                        )
                    )
        except Exception:
            for handle in handles:
                if not self._try_release_xfer_handle(request_id, handle):
                    self._recving_transfers[request_id].append(handle)
            raise

        self._pending_recv_notifs.setdefault(request_id, []).append(
            (notif_agent, notif_id)
        )
        for i, handle in enumerate(handles):
            try:
                self.nixl_wrapper.transfer(handle)
            except Exception:
                for unstarted in handles[i:]:
                    if not self._try_release_xfer_handle(request_id, unstarted):
                        self._recving_transfers[request_id].append(unstarted)
                raise
            self._recving_transfers[request_id].append(handle)

    def _dsv41_handoff_dlists(
        self, engine_id: str, remote_rank: int
    ) -> tuple[int, int] | None:
        """(local, remote) descriptor lists of the handoff record pools."""
        local = self._dsv41_handoff_local_dlist
        remote = self._dsv41_handoff_remote_dlists.get((engine_id, remote_rank))
        if local is None or remote is None:
            return None
        return local, remote

    def _get_new_notifs(self) -> set[str]:
        """Get req_ids which got a remote xfer message. When multiple consumers
        are reading from the same producer (heterogeneous TP or DCP
        scenario), wait for all consumers to be done pulling.

        Also handles heartbeat notifications ("HB:req1,req2,...") by
        extending the lease on the referenced requests.
        """
        assert self.transfer_topo is not None
        notified_req_ids: set[str] = set()
        for notifs in self.nixl_wrapper.get_new_notifs().values():
            for notif in notifs:
                msg = notif.decode("utf-8")

                # Handle heartbeat messages from D-side.
                if msg.startswith("HB:"):
                    self._handle_heartbeat(msg[3:])
                    continue

                req_id, expected_consumers = msg.rsplit(":", 1)
                if (
                    req_id not in self._reqs_to_send
                    and req_id not in self._reqs_to_process
                ):
                    self.xfer_stats.record_notification_after_expiry()
                    logger.error(
                        "Potentially invalid KV blocks for "
                        "unrecognized request %s were retrieved by "
                        "a decode worker. They may have expired.",
                        req_id,
                    )
                    continue

                # Every reader of this req_id reports the same count (it's
                # derived from aggregate topology, not the specific rank),
                # so repeated notifications never disagree on it.
                self.expected_consumer_notifications_by_req[req_id] = int(
                    expected_consumers
                )

                self.consumer_notification_counts_by_req[req_id] += 1
                # Wait all consumers (D) to be done reading before freeing.
                if (
                    self.consumer_notification_counts_by_req[req_id]
                    == self.expected_consumer_notifications_by_req[req_id]
                ):
                    notified_req_ids.add(req_id)
                    del self.consumer_notification_counts_by_req[req_id]
                    del self.expected_consumer_notifications_by_req[req_id]
                    self._reqs_to_process.remove(req_id)
                    self._reqs_to_send.pop(req_id, None)
        return notified_req_ids
