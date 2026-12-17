# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Push-specific (WRITE) worker-side logic for the NIXL connector.

A dedicated ``nixl-push-writer`` thread owns ALL push-mode NIXL data-plane
ops (``get_new_notifs``, ``send_notif``, ``make_prepped_xfer``, ``transfer``,
``check_xfer_state``, ``release_xfer_handle``) so the worker stays strictly
single-threaded on ``nixl_wrapper`` (100% safe with ``num_threads=0`` UCX)
and never stalls the GPU engine main thread.

Supports:
* Standard homogeneous and heterogeneous P/D KV layouts (including region-
  mapped mixed-memory HiSparse consumers with GPU-resident VRAM & Host DRAM).
* DeepSeek-V4.1 encoder-only handoff record (``dsv41_handoff``) push and
  D-side integrity verification.
* Overlapped 3-stage WRITE-push on the producer:
  1. Cached prefix blocks pushed immediately at ``start_load_kv`` (before L0).
  2. Newly computed blocks pushed per KV-source layer via ``save_kv_layer``
     (non-blocking ``cuda.Event.query()`` on writer thread).
  3. Final layer + ``dsv41_handoff`` record pushed immediately at
     ``wait_for_save`` (right after L20 + ``_finish_handoff_export``), with
     fallback catch-up on late ``PUSH_REG`` arrival or ``request_finished``.
"""

from __future__ import annotations

import queue
import re
import threading
import time
from collections import defaultdict
from collections.abc import Sequence
from concurrent.futures import Future
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import msgspec
import numpy as np
import torch

from vllm.distributed.kv_transfer.kv_connector.utils import BlockIds, EngineId
from vllm.distributed.kv_transfer.kv_connector.v1.base import (
    KVConnectorTransferResults,
)
from vllm.distributed.kv_transfer.kv_connector.v1.metrics import KVConnectorStats
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
    NixlBaseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    PUSH_REG_NOTIF_PREFIX,
    NixlAgentMetadata,
    NixlConnectorMetadata,
    ReqId,
    TransferHandle,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.utils import get_base_request_id
from vllm.logger import init_logger

if TYPE_CHECKING:
    from vllm.config import VllmConfig
    from vllm.v1.kv_cache_interface import KVCacheConfig

logger = init_logger(__name__)

# Fast writer-thread poll cadence while there is active push/recv/CUDA-event
# state. When completely idle, the writer parks on ``_push_writer_wake``.
_PUSH_WRITER_POLL_INTERVAL_MS = 0.2
_PUSH_DONE_PREFIX = "PUSH_DONE:"
_LAYER_IDX_RE = re.compile(r"\.layers\.(\d+)\.")


def _extract_layer_idx(name: str) -> int | None:
    m = _LAYER_IDX_RE.search(name)
    return int(m.group(1)) if m is not None else None


@dataclass
class _PushReqState:
    """Writer-thread-owned push state for one P-side request."""

    req_id: ReqId
    match_id: str
    # P physical block IDs per local region (len == self.num_regions).
    p_blocks_by_region: list[list[int]] | None = None
    total_p_blocks: int = 0
    # Per-local-region highest block index whose GPU write is guaranteed done.
    ready_up_to: dict[int, int] = field(default_factory=dict)
    # Per-local-region highest block index already submitted via NIXL WRITE.
    pushed_up_to: dict[int, int] = field(default_factory=dict)
    # True once final step (L20 + dsv41_handoff export) is complete on GPU.
    final_ready: bool = False
    p_handoff_slot: int | None = None
    handoff_submitted: bool = False
    # Matched D registration (populated once PUSH_REG arrives).
    reg_data: dict[str, Any] | None = None
    # Cached D physical block IDs & computed-prefix starts per remote region.
    d_blocks_by_region: list[list[int]] | None = None
    d_start_by_region: list[int] | None = None
    handshake_pending: bool = False
    # In-flight NIXL WRITE handles for this request (owned by writer thread).
    inflight_handles: list[TransferHandle] = field(default_factory=list)
    failed: bool = False
    notif_sent: bool = False


class NixlPushConnectorWorker(NixlBaseConnectorWorker):
    """Push-specific (WRITE) worker logic. See module docstring."""

    _TRANSFER_MODE: str = "push"
    _supports_pp_hma = True

    def __init__(
        self,
        vllm_config: VllmConfig,
        engine_id: str,
        kv_cache_config: KVCacheConfig,
    ):
        super().__init__(vllm_config, engine_id, kv_cache_config)

        # Heartbeat handshakes to a PP-sharded producer must be notif-only,
        # like the PUSH_REG path.
        self._hb_handshake_notif_only = True

        # Local layer-index -> local region indices (populated in
        # register_kv_caches on P). Used by save_kv_layer() for O(1) lookup.
        self._layer_idx_to_regions: dict[int, list[int]] = {}
        self._layer_name_to_idx: dict[str, int | None] = {}

        # Main-thread active-step tracking for save_kv_layer / wait_for_save.
        self._active_step_id: int = 0
        self._active_step_has_push_reqs: bool = False

        # P-side requests that finished pushing before request_finished added
        # them to _reqs_to_send (held until req_id enters _reqs_to_send so
        # MultiConnector._extra_async_saves stays aligned).
        self._early_done_pushing: set[ReqId] = set()
        self._early_failed_pushing: set[ReqId] = set()

        # Writer-thread-owned P-side push state (indexed by P req_id, plus
        # match_id -> P req_id lookup for O(1) PUSH_REG matching).
        self._push_states: dict[ReqId, _PushReqState] = {}
        self._match_id_to_req_id: dict[str, ReqId] = {}
        # Writer-thread-owned unmatched D registrations (keyed by match_id).
        self._pending_d_registrations: dict[str, dict[str, Any]] = {}
        # Writer-thread-owned step_id -> list[(req_id, step_end_blocks, is_final)].
        self._step_req_entries: dict[int, list[tuple[ReqId, int, bool]]] = {}
        # Writer-thread-owned pending non-blocking CUDA events:
        # (event, kind, step_id, layer_idx_or_none).
        self._pending_cuda_events: list[
            tuple[torch.cuda.Event, str, int, int | None]
        ] = []
        # Counter of active D-side receives (read by writer to stay awake).
        self._d_active_recv_count: int = 0

        # Cross-thread channels (main thread <-> nixl-push-writer).
        self._reg_send_inbox: queue.Queue[tuple[str, dict[str, Any]]] = queue.Queue()
        self._active_step_inbox: queue.Queue[tuple[int, dict[ReqId, dict[str, Any]]]] = (
            queue.Queue()
        )
        self._layer_ready_inbox: queue.Queue[tuple[int, int, torch.cuda.Event]] = (
            queue.Queue()
        )
        self._step_done_inbox: queue.Queue[tuple[int, torch.cuda.Event]] = queue.Queue()
        self._finished_blocks_inbox: queue.Queue[
            tuple[ReqId, BlockIds, dict[str, Any]]
        ] = queue.Queue()
        self._hb_inbox: queue.Queue[dict[EngineId, Any]] = queue.Queue()
        self._evict_finished_inbox: queue.Queue[ReqId] = queue.Queue()
        self._deferred_push_inbox: queue.Queue[ReqId] = queue.Queue()

        # Writer -> main thread channels.
        self._pending_completion_notifs: queue.Queue[bytes] = queue.Queue()
        self._done_push_outbox: queue.Queue[tuple[ReqId, bool]] = queue.Queue()
        self._writer_stats_outbox: queue.Queue[KVConnectorStats] = queue.Queue()

        self._push_writer_wake = threading.Event()
        self._push_writer_stop = threading.Event()
        self._push_writer_thread: threading.Thread | None = None

    def _validate_remote_parallel_config(
        self, agent_metadata: NixlAgentMetadata
    ) -> None:
        super()._validate_remote_parallel_config(agent_metadata)
        local = (self.block_size, self._physical_blocks_per_logical_kv_block)
        remote = (
            agent_metadata.block_size,
            agent_metadata.physical_blocks_per_logical_kv_block,
        )
        if local != remote:
            raise NotImplementedError(
                "NixlPushConnector requires identical P/D block sizes. Kernel "
                "block size and kernel blocks per logical block: local "
                f"{local}, remote engine {agent_metadata.engine_id} {remote}."
            )

    # --- Lifecycle ----------------------------------------------------- #

    def register_kv_caches(self, kv_caches: dict[str, torch.Tensor]):
        super().register_kv_caches(kv_caches)

        # Map transformer layer index -> local region indices so save_kv_layer()
        # can trigger per-layer pushes of both Main-KV and Indexer-K regions.
        by_layer: dict[int, list[int]] = defaultdict(list)
        for r, rname in enumerate(self.region_names):
            lidx = _extract_layer_idx(rname)
            if lidx is not None:
                by_layer[lidx].append(r)
        self._layer_idx_to_regions = dict(by_layer)
        if self._layer_idx_to_regions:
            logger.info(
                "NixlPushConnector layer->regions map: %s",
                {k: len(v) for k, v in sorted(self._layer_idx_to_regions.items())},
            )

        if self._push_writer_thread is None:
            self._push_writer_thread = threading.Thread(
                target=self._push_writer_loop,
                daemon=True,
                name="nixl-push-writer",
            )
            self._push_writer_thread.start()
            logger.info("nixl-push-writer thread started (rank=%d)", self.tp_rank)

    def _validate_remote_agent_handshake(
        self,
        nixl_agent_meta: NixlAgentMetadata,
        remote_tp_size: int,
        remote_dcp_size: int = 1,
        local_region_ids: Sequence[int] | None = None,
    ) -> None:
        super()._validate_remote_agent_handshake(
            nixl_agent_meta, remote_tp_size, remote_dcp_size, local_region_ids
        )
        assert self.transfer_topo is not None
        if (
            self._head_sharded_draft_regions
            and self.transfer_topo.tp_size != remote_tp_size
        ):
            raise NotImplementedError(
                "NIXL push mode does not support a head-sharded draft's KV "
                "under an MLA target with heterogeneous TP. Use pull mode."
            )

    def shutdown(self) -> None:
        self._push_writer_stop.set()
        self._push_writer_wake.set()
        if self._push_writer_thread is not None:
            self._push_writer_thread.join(timeout=3)
            self._push_writer_thread = None
        for st in self._push_states.values():
            for handle in st.inflight_handles:
                self.nixl_wrapper.release_xfer_handle(handle)
            st.inflight_handles.clear()
        self._push_states.clear()
        super().shutdown()

    # --- Engine-main-thread entry points ------------------------------- #

    def start_load_kv(self, metadata: NixlConnectorMetadata):
        """Pre-process metadata; defer all NIXL I/O to ``nixl-push-writer``."""
        if self.pcp_rank > 0 and not self.pcp_dcp_sharded:
            return

        group_phys_ratios = (
            getattr(self, "_group_physical_blocks_per_logical", None)
            or self._physical_blocks_per_logical_kv_block
        )

        # D-side: track reqs waiting for P to push.
        for req_id, meta in metadata.reqs_to_recv.items():
            meta.local_physical_block_ids = self._logical_to_kernel_block_ids(
                meta.local_block_ids, group_phys_ratios
            )
            assert meta.remote is not None
            remote_engine_id = meta.remote.engine_id
            if remote_engine_id in self._remote_agents:
                self._engine_last_active[remote_engine_id] = time.perf_counter()
            self._recving_metadata[req_id] = meta
        self._d_active_recv_count = len(self._recving_metadata)

        # D-side: convert registration block IDs to physical kernel block IDs
        # (accounting for per-group sub_blocks_per_block, e.g. HiSparse indexer)
        # and enqueue for writer thread to send PUSH_REG.
        if metadata.push_registrations:
            transfer_groups = self.kv_cache_config.transfer_group_ids
            group_ratios = getattr(self, "_group_physical_blocks_per_logical", ())
            for req_id, reg_data in metadata.push_registrations.items():
                rd = dict(reg_data)
                logical_local = self._as_grouped_block_ids(rd["local_block_ids"])
                rd["local_block_ids"] = self._logical_to_kernel_block_ids(
                    logical_local, group_phys_ratios
                )
                rd["blocks_are_physical"] = True
                # Expand per-group local_num_computed_blocks into per-region
                # physical computed block counts so P can slice directly.
                lncb = rd.get("local_num_computed_blocks") or ()
                if lncb and all(g >= 0 for g in self.region_group_ids):
                    rd["region_num_computed_blocks"] = [
                        int(lncb[transfer_groups[g]])
                        * (
                            int(group_ratios[g])
                            if g < len(group_ratios)
                            else self._physical_blocks_per_logical_kv_block
                        )
                        for g in self.region_group_ids
                    ]
                else:
                    rd["region_num_computed_blocks"] = [0] * self.num_regions
                self._reg_send_inbox.put((req_id, rd))
            self._push_writer_wake.set()

        # P-side: active scheduled requests for this forward step (enables
        # prefix-at-L0, per-layer save_kv_layer, and immediate wait_for_save).
        self._active_step_id += 1
        if metadata.push_active_reqs:
            self._active_step_has_push_reqs = True
            self._active_step_inbox.put(
                (self._active_step_id, metadata.push_active_reqs)
            )
            self._push_writer_wake.set()
        else:
            self._active_step_has_push_reqs = False

        # P-side: newly finished requests (fallback if PUSH_REG arrives late).
        if metadata.push_finished_blocks:
            fin_info = getattr(metadata, "push_finished_info", None) or {}
            for req_id, block_ids in metadata.push_finished_blocks.items():
                self._finished_blocks_inbox.put(
                    (req_id, block_ids, fin_info.get(req_id) or {})
                )
            self._push_writer_wake.set()

        # Batch + lease tracking (same as pull).
        for req_id in metadata.reqs_in_batch:
            self._reqs_to_process.add(req_id)
        for req_id in metadata.reqs_not_processed:
            self._reqs_to_process.discard(req_id)
            assert req_id not in self._reqs_to_send
            self._evict_finished_inbox.put(req_id)
            self._push_writer_wake.set()
        now_local = time.perf_counter()
        for req_id, expiration_time in metadata.reqs_to_send.items():
            if req_id in self._reqs_to_process:
                if metadata.scheduler_clock:
                    expiration_time = now_local + (
                        expiration_time - metadata.scheduler_clock
                    )
                self._reqs_to_send[req_id] = expiration_time

        # Route heartbeats through writer thread to keep nixl_wrapper single-threaded.
        if metadata.heartbeat_by_engine:
            self._hb_inbox.put(dict(metadata.heartbeat_by_engine))
            self._push_writer_wake.set()

    def save_kv_layer(self, layer_name: str) -> None:
        """P-side hook called right after a KV-source layer writes its caches."""
        if not self._active_step_has_push_reqs or not self._layer_idx_to_regions:
            return
        lidx = self._layer_name_to_idx.get(layer_name, -1)
        if lidx == -1:
            lidx = _extract_layer_idx(layer_name)
            self._layer_name_to_idx[layer_name] = lidx
        if lidx is None or lidx not in self._layer_idx_to_regions:
            return
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        self._layer_ready_inbox.put((self._active_step_id, lidx, ev))
        self._push_writer_wake.set()

    def wait_for_save(self) -> None:
        """P-side hook called in post_forward right after L20 + handoff export."""
        if not self._active_step_has_push_reqs:
            return
        self._active_step_has_push_reqs = False
        ev = torch.cuda.Event()
        ev.record(torch.cuda.current_stream())
        self._step_done_inbox.put((self._active_step_id, ev))
        self._push_writer_wake.set()

    # --- Writer thread ------------------------------------------------- #

    def _push_writer_loop(self) -> None:
        sleep_s = _PUSH_WRITER_POLL_INTERVAL_MS / 1000.0
        # Ensure writer thread has a valid CUDA context for Event.query() / UCX.
        if not self.use_host_buffer and self.device_type == "cuda":
            try:
                torch.cuda.set_device(self.device_id)
            except Exception:
                pass

        while not self._push_writer_stop.is_set():
            did_work = False
            try:
                # 1. D-side registrations to send to P.
                while True:
                    try:
                        rid, rd = self._reg_send_inbox.get_nowait()
                    except queue.Empty:
                        break
                    did_work = True
                    self._send_registration_to_p(rid, rd)

                # 2. Heartbeats (D -> P).
                while True:
                    try:
                        hb_map = self._hb_inbox.get_nowait()
                    except queue.Empty:
                        break
                    did_work = True
                    self._send_heartbeats(
                        SimpleNamespace(heartbeat_by_engine=hb_map)  # type: ignore[arg-type]
                    )

                # 3. P-side active step entries (start_load_kv -> prefix push!).
                while True:
                    try:
                        step_id, active_reqs = self._active_step_inbox.get_nowait()
                    except queue.Empty:
                        break
                    did_work = True
                    self._handle_active_step(step_id, active_reqs)

                # 4. P-side per-layer & step-done CUDA events (non-blocking).
                while True:
                    try:
                        step_id, lidx, ev = self._layer_ready_inbox.get_nowait()
                    except queue.Empty:
                        break
                    did_work = True
                    self._pending_cuda_events.append((ev, "layer", step_id, lidx))
                while True:
                    try:
                        step_id, ev = self._step_done_inbox.get_nowait()
                    except queue.Empty:
                        break
                    did_work = True
                    self._pending_cuda_events.append((ev, "step_done", step_id, None))

                if self._pending_cuda_events:
                    if self._poll_cuda_events():
                        did_work = True

                # 5. P-side finished blocks (fallback / late registration).
                while True:
                    try:
                        rid, blocks, info = self._finished_blocks_inbox.get_nowait()
                    except queue.Empty:
                        break
                    did_work = True
                    self._handle_finished_blocks(rid, blocks, info)

                # 6. Deferred P->D pushes whose handshake just completed.
                while True:
                    try:
                        rid = self._deferred_push_inbox.get_nowait()
                    except queue.Empty:
                        break
                    did_work = True
                    st = self._push_states.get(rid)
                    if st is not None:
                        st.handshake_pending = False
                        self._advance_push_req(st)

                # 7. Evict completed / expired / aborted requests.
                while True:
                    try:
                        rid = self._evict_finished_inbox.get_nowait()
                    except queue.Empty:
                        break
                    did_work = True
                    self._evict_push_req(rid)

                # 8. Drain incoming NIXL notifications (PUSH_REG + PUSH_DONE + HB).
                for notifs in self.nixl_wrapper.get_new_notifs().values():
                    for notif in notifs:
                        did_work = True
                        if notif.startswith(PUSH_REG_NOTIF_PREFIX):
                            self._handle_push_reg_notif(notif)
                        else:
                            self._pending_completion_notifs.put(notif)

                # 9. Poll in-flight WRITE handles & send PUSH_DONE when complete.
                if self._poll_inflight_pushes():
                    did_work = True

                # 10. Publish writer-side xfer stats snapshot to main thread.
                if not self.xfer_stats.is_empty():
                    self._writer_stats_outbox.put(self.xfer_stats.clone_and_reset())
            except Exception:
                logger.exception("nixl-push-writer error; continuing")

            if did_work:
                continue

            has_active_work = bool(
                self._push_states
                or self._pending_cuda_events
                or self._d_active_recv_count > 0
                or self._pending_d_registrations
            )
            if has_active_work:
                self._push_writer_wake.wait(timeout=sleep_s)
                self._push_writer_wake.clear()
            else:
                self._push_writer_wake.wait()
                self._push_writer_wake.clear()

    # --- P-side state machine handlers (writer thread) ----------------- #

    def _p_expand_blocks_by_region(self, block_ids: BlockIds) -> list[list[int]]:
        logical = self._as_grouped_block_ids(block_ids)
        phys = self._logical_to_kernel_block_ids(
            logical,
            getattr(self, "_group_physical_blocks_per_logical", None)
            or self._physical_blocks_per_logical_kv_block,
        )
        return [list(r) for r in self._block_ids_by_region(phys, self.region_group_ids)]

    def _get_or_create_push_state(
        self, req_id: ReqId, match_id: str | None = None
    ) -> _PushReqState:
        st = self._push_states.get(req_id)
        if st is None:
            mid = match_id or req_id
            st = _PushReqState(req_id=req_id, match_id=mid)
            self._push_states[req_id] = st
            self._match_id_to_req_id[mid] = req_id
            self._match_id_to_req_id[req_id] = req_id
            # Match against any D registration that already arrived.
            reg = self._pop_matching_registration(req_id, mid)
            if reg is not None:
                st.reg_data = reg
        elif match_id and match_id != st.match_id:
            st.match_id = match_id
            self._match_id_to_req_id[match_id] = req_id
            if st.reg_data is None:
                reg = self._pop_matching_registration(req_id, match_id)
                if reg is not None:
                    st.reg_data = reg
        return st

    def _handle_active_step(
        self, step_id: int, active_reqs: dict[ReqId, dict[str, Any]]
    ) -> None:
        entries: list[tuple[ReqId, int, bool]] = []
        for req_id, info in active_reqs.items():
            st = self._get_or_create_push_state(req_id, info.get("push_match_id"))
            p_by_reg = self._p_expand_blocks_by_region(info["block_ids"])
            st.p_blocks_by_region = p_by_reg
            non_empty = [len(b) for b in p_by_reg if b]
            st.total_p_blocks = min(non_empty) if non_empty else 0
            if info.get("dsv41_handoff_slot") is not None:
                st.p_handoff_slot = int(info["dsv41_handoff_slot"])

            safe_prefix = int(info.get("safe_prefix_blocks", 0))
            if safe_prefix > 0:
                # Cached prefix blocks are already quiescent in GPU HBM!
                for r in range(self.num_regions):
                    prev = st.ready_up_to.get(r, 0)
                    if safe_prefix > prev:
                        st.ready_up_to[r] = safe_prefix
                self._advance_push_req(st)

            entries.append(
                (
                    req_id,
                    int(info.get("step_end_blocks", -1)),
                    bool(info.get("is_final_chunk", False)),
                )
            )
        self._step_req_entries[step_id] = entries

    def _poll_cuda_events(self) -> bool:
        progressed = False
        remaining: list[tuple[torch.cuda.Event, str, int, int | None]] = []
        for ev, kind, step_id, lidx in self._pending_cuda_events:
            if not ev.query():
                remaining.append((ev, kind, step_id, lidx))
                continue
            progressed = True
            entries = self._step_req_entries.get(step_id)
            if not entries:
                continue
            if kind == "layer" and lidx is not None:
                regions = self._layer_idx_to_regions.get(lidx, ())
                for req_id, step_end, _ in entries:
                    st = self._push_states.get(req_id)
                    if st is None or st.p_blocks_by_region is None:
                        continue
                    for r in regions:
                        target = (
                            len(st.p_blocks_by_region[r])
                            if step_end < 0
                            else min(step_end, len(st.p_blocks_by_region[r]))
                        )
                        if target > st.ready_up_to.get(r, 0):
                            st.ready_up_to[r] = target
                    self._advance_push_req(st)
            elif kind == "step_done":
                self._step_req_entries.pop(step_id, None)
                for req_id, step_end, is_final in entries:
                    st = self._push_states.get(req_id)
                    if st is None or st.p_blocks_by_region is None:
                        continue
                    for r in range(self.num_regions):
                        target = (
                            len(st.p_blocks_by_region[r])
                            if step_end < 0 or is_final
                            else min(step_end, len(st.p_blocks_by_region[r]))
                        )
                        if target > st.ready_up_to.get(r, 0):
                            st.ready_up_to[r] = target
                    if is_final:
                        st.final_ready = True
                    self._advance_push_req(st)
        self._pending_cuda_events = remaining
        return progressed

    def _handle_finished_blocks(
        self, req_id: ReqId, block_ids: BlockIds, info: dict[str, Any]
    ) -> None:
        st = self._get_or_create_push_state(req_id, info.get("push_match_id"))
        if st.notif_sent:
            return
        if st.p_blocks_by_region is None or not st.final_ready:
            p_by_reg = self._p_expand_blocks_by_region(block_ids)
            st.p_blocks_by_region = p_by_reg
            non_empty = [len(b) for b in p_by_reg if b]
            st.total_p_blocks = min(non_empty) if non_empty else 0
            for r in range(self.num_regions):
                st.ready_up_to[r] = len(p_by_reg[r])
            if info.get("dsv41_handoff_slot") is not None:
                st.p_handoff_slot = int(info["dsv41_handoff_slot"])
            st.final_ready = True
        self._advance_push_req(st)

    def _evict_push_req(self, req_id: ReqId) -> None:
        st = self._push_states.pop(req_id, None)
        if st is not None:
            self._match_id_to_req_id.pop(st.match_id, None)
            self._match_id_to_req_id.pop(st.req_id, None)
            self._pending_d_registrations.pop(st.match_id, None)
            self._pending_d_registrations.pop(st.req_id, None)
            for h in st.inflight_handles:
                try:
                    self.nixl_wrapper.release_xfer_handle(h)
                except Exception:
                    pass
            st.inflight_handles.clear()
        else:
            self._pending_d_registrations.pop(req_id, None)

    def _handle_push_reg_notif(self, notif: bytes) -> None:
        try:
            reg_data = msgspec.msgpack.decode(notif[len(PUSH_REG_NOTIF_PREFIX) :])
        except Exception:
            logger.exception("Failed to decode PUSH_REG notification payload")
            return
        if not isinstance(reg_data, dict):
            logger.warning("PUSH_REG notif payload is not a dict; dropping")
            return
        rid = reg_data.get("request_id")
        match_id = reg_data.get("push_match_id") or rid
        if not isinstance(rid, str) or not isinstance(match_id, str):
            logger.warning("PUSH_REG notif missing request_id; dropping")
            return

        p_req_id = self._find_state_for_reg(rid, match_id)
        if p_req_id is not None:
            st = self._push_states[p_req_id]
            if st.reg_data is None:
                st.reg_data = reg_data
                self._advance_push_req(st)
        else:
            self._pending_d_registrations[match_id] = reg_data

    def _find_state_for_reg(self, d_rid: str, match_id: str) -> ReqId | None:
        p_id = self._match_id_to_req_id.get(match_id) or self._match_id_to_req_id.get(
            d_rid
        )
        if p_id is not None and p_id in self._push_states:
            return p_id
        base_mid = get_base_request_id(match_id)
        for cand_p_id, st in self._push_states.items():
            if st.reg_data is not None:
                continue
            if (
                get_base_request_id(st.match_id) == base_mid
                or get_base_request_id(cand_p_id) == base_mid
            ):
                return cand_p_id
        return None

    def _pop_matching_registration(
        self, req_id: str, match_id: str
    ) -> dict[str, Any] | None:
        data = self._pending_d_registrations.pop(match_id, None)
        if data is not None:
            return data
        data = self._pending_d_registrations.pop(req_id, None)
        if data is not None:
            return data
        base_id = get_base_request_id(match_id)
        for key in list(self._pending_d_registrations):
            if get_base_request_id(key) == base_id:
                return self._pending_d_registrations.pop(key)
        return None

    # --- D-side registration send (writer thread) ---------------------- #

    def _send_registration_to_p(
        self,
        req_id: str,
        reg_data: dict[str, Any],
    ) -> None:
        remote_pp_size = reg_data.get("remote_pp_size", 1)
        fut = self._ensure_handshake(
            reg_data["remote_engine_id"],
            reg_data["remote_host"],
            reg_data["remote_port"],
            reg_data["remote_tp_size"],
            pp_size=remote_pp_size,
            notif_agents_only=True,
        )
        if fut is None:
            self._do_send_reg_notif(req_id, reg_data)
            return

        def _on_handshake(
            f: Future[tuple[dict[tuple[int, int], str], float]],
            rid: str = req_id,
            rd: dict[str, Any] = reg_data,
        ) -> None:
            try:
                f.result()
            except Exception as e:
                self._log_failure(
                    failure_type="push_reg_handshake_failed", req_id=rid, error=e
                )
                self._failed_recv_reqs.put(rid)
                return
            self._reg_send_inbox.put((rid, rd))
            self._push_writer_wake.set()

        fut.add_done_callback(_on_handshake)

    def _do_send_reg_notif(self, req_id: str, reg_data: dict[str, Any]) -> None:
        engine_id = reg_data["remote_engine_id"]
        notif_msg = PUSH_REG_NOTIF_PREFIX + msgspec.msgpack.encode(reg_data)
        with self._handshake_lock:
            agents = dict(self._remote_agents.get(engine_id) or {})
        if not agents:
            logger.error(
                "No remote agents for engine %s; cannot send registration for %s",
                engine_id,
                req_id,
            )
            self.xfer_stats.record_failed_notification()
            self._failed_recv_reqs.put(req_id)
            return
        for rank, agent_name in agents.items():
            try:
                self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_msg)
            except Exception as e:
                self._log_failure(
                    failure_type="push_reg_notif_failed",
                    req_id=req_id,
                    error=e,
                    remote_rank=rank,
                )
                self.xfer_stats.record_failed_notification()
        logger.debug(
            "Sent PUSH_REG for %s to engine %s (%dB)", req_id, engine_id, len(notif_msg)
        )

    # --- WRITE transfer submission & completion (writer thread) -------- #

    @staticmethod
    def _as_grouped_block_ids(block_ids: BlockIds) -> BlockIds:
        if block_ids and not isinstance(block_ids[0], (list, tuple)):
            return (list(block_ids),)
        return block_ids

    def _advance_push_req(self, st: _PushReqState) -> None:
        """Advance any newly ready KV regions (and handoff record) for *st*."""
        if (
            st.notif_sent
            or st.failed
            or st.reg_data is None
            or st.p_blocks_by_region is None
            or st.handshake_pending
        ):
            return

        rd = st.reg_data
        decode_engine_id = rd["decode_engine_id"]

        fut = self._ensure_handshake(
            decode_engine_id,
            rd["decode_host"],
            rd["decode_port"],
            rd["decode_tp_size"],
        )
        if fut is not None:
            st.handshake_pending = True

            def _on_handshake(
                f: Future[tuple[dict[tuple[int, int], str], float]],
                rid: str = st.req_id,
            ) -> None:
                if (e := f.exception()) is not None:
                    self._log_failure(
                        failure_type="push_handshake_failed", req_id=rid, error=e
                    )
                    self._done_push_outbox.put((rid, True))
                    return
                self._deferred_push_inbox.put(rid)
                self._push_writer_wake.set()

            fut.add_done_callback(_on_handshake)
            return

        self._engine_last_active[decode_engine_id] = time.perf_counter()

        # Lazily expand D's block IDs per remote region once per request.
        if st.d_blocks_by_region is None:
            assert self.transfer_topo is not None
            remote_info = self.transfer_topo.get_engine_info(decode_engine_id)
            raw_d_blocks = self._as_grouped_block_ids(rd["local_block_ids"])
            if not rd.get("blocks_are_physical", False):
                raw_d_blocks = self._logical_to_kernel_block_ids(
                    raw_d_blocks,
                    remote_info.remote_physical_blocks_per_logical,
                )
            remote_region_groups = self.dst_region_group_ids[decode_engine_id]
            st.d_blocks_by_region = [
                list(r)
                for r in self._block_ids_by_region(raw_d_blocks, remote_region_groups)
            ]
            reg_computed = rd.get("region_num_computed_blocks")
            if reg_computed and len(reg_computed) == len(remote_region_groups):
                st.d_start_by_region = [int(x) for x in reg_computed]
            else:
                # Backward-compatible suffix alignment if D didn't send counts.
                pairs = self._dst_pairs[decode_engine_id]
                starts = [0] * len(remote_region_groups)
                for remote_r, local_r in zip(pairs.remote, pairs.local, strict=True):
                    n_p = len(st.p_blocks_by_region[local_r])
                    n_d = len(st.d_blocks_by_region[remote_r])
                    starts[remote_r] = max(0, n_p - n_d)
                st.d_start_by_region = starts

        assert st.d_blocks_by_region is not None
        assert st.d_start_by_region is not None
        pairs = self._dst_pairs[decode_engine_id]

        # Gather newly ready [lo, hi) slices across paired (local_r, remote_r).
        slices: list[tuple[int, int, list[int], list[int]]] = []
        for remote_r, local_r in zip(pairs.remote, pairs.local, strict=True):
            p_blks = st.p_blocks_by_region[local_r]
            n_p = len(p_blks)
            ready_hi = min(st.ready_up_to.get(local_r, 0), n_p)
            pushed_lo = st.pushed_up_to.get(local_r, 0)
            if ready_hi <= pushed_lo:
                continue
            d_blks = st.d_blocks_by_region[remote_r]
            d_start = st.d_start_by_region[remote_r]
            n_xfer = min(len(d_blks), max(0, n_p - d_start))
            s = max(pushed_lo, d_start)
            e = min(ready_hi, d_start + n_xfer)
            if s < e:
                slices.append(
                    (local_r, remote_r, p_blks[s:e], d_blks[s - d_start : e - d_start])
                )
            st.pushed_up_to[local_r] = ready_hi

        if slices:
            self._submit_kv_slices(st, decode_engine_id, slices)

        if st.final_ready and not st.handoff_submitted and not st.failed:
            st.handoff_submitted = True
            d_slot = rd.get("decode_handoff_slot")
            if st.p_handoff_slot is not None and d_slot is not None:
                self._submit_handoff_write(
                    st, decode_engine_id, st.p_handoff_slot, int(d_slot)
                )

        # If everything is already submitted and no handles are in flight
        # (e.g. full local hit on D or zero-byte tail), complete immediately.
        if (
            st.final_ready
            and st.handoff_submitted
            and not st.inflight_handles
            and not st.notif_sent
        ):
            self._finish_push_req(st)

    def _submit_kv_slices(
        self,
        st: _PushReqState,
        dst_engine_id: EngineId,
        slices: list[tuple[int, int, list[int], list[int]]],
    ) -> None:
        """Issue NIXL WRITE(s) for ready (local_r, remote_r, p_ids, d_ids) slices."""
        assert self.transfer_topo is not None
        plan = self.tp_mappings[dst_engine_id]
        remote_info = self.transfer_topo.get_engine_info(dst_engine_id)
        tp_ratio = self.transfer_topo.tp_ratio(remote_info.remote_tp_size)

        replicate_attn = self.use_mla and tp_ratio < 0
        if replicate_attn and not self._has_mamba:
            write_ranks = sorted(self.dst_xfer_side_handles[dst_engine_id])
        else:
            write_ranks = list(plan.all_source_ranks)

        local_offsets = np.cumsum([0, *self.region_num_blocks[:-1]])
        remote_mtypes = self.dst_region_mem_types[dst_engine_id]
        is_mixed_remote = len(set(remote_mtypes)) > 1
        use_resident = bool(
            st.reg_data and st.reg_data.get("hisparse_use_resident_vram", False)
        )
        remote_vram_offsets = self._dst_vram_region_offsets.get(dst_engine_id, {})
        remote_dram_offsets = self._dst_dram_region_offsets.get(dst_engine_id, {})
        remote_res_offsets = self._dst_hisparse_resident_offsets.get(dst_engine_id, {})
        remote_region_counts = (
            self.dst_region_num_blocks.get(dst_engine_id)
            or [self.dst_num_blocks[dst_engine_id]] * len(remote_mtypes)
        )
        remote_flat_offsets = np.cumsum([0, *remote_region_counts[:-1]])

        vram_l_parts: list[np.ndarray] = []
        vram_r_parts: list[np.ndarray] = []
        dram_l_parts: list[np.ndarray] = []
        dram_r_parts: list[np.ndarray] = []

        for local_r, remote_r, p_ids, d_ids in slices:
            l_arr = local_offsets[local_r] + np.asarray(p_ids, dtype=np.int64)
            d_arr = np.asarray(d_ids, dtype=np.int64)
            if not is_mixed_remote:
                vram_l_parts.append(l_arr)
                vram_r_parts.append(remote_flat_offsets[remote_r] + d_arr)
            elif remote_mtypes[remote_r] == "DRAM":
                if use_resident and remote_r in remote_res_offsets:
                    # GPUDirect VRAM -> D's HiSparse GPU-resident VRAM (same
                    # remote VRAM dlist as Indexer-K!).
                    vram_l_parts.append(l_arr)
                    vram_r_parts.append(remote_res_offsets[remote_r] + d_arr)
                else:
                    dram_l_parts.append(l_arr)
                    dram_r_parts.append(remote_dram_offsets[remote_r] + d_arr)
            else:
                vram_l_parts.append(l_arr)
                vram_r_parts.append(remote_vram_offsets[remote_r] + d_arr)

        vram_l = np.concatenate(vram_l_parts) if vram_l_parts else None
        vram_r = np.concatenate(vram_r_parts) if vram_r_parts else None
        dram_l = np.concatenate(dram_l_parts) if dram_l_parts else None
        dram_r = np.concatenate(dram_r_parts) if dram_r_parts else None

        remote_block_size = remote_info.remote_block_size
        for i, remote_rank in enumerate(write_ranks):
            if tp_ratio < 0 and (not self.use_mla or len(plan.all_source_ranks) > 1):
                split_key = (tp_ratio, remote_block_size)
                local_handle = self.src_xfer_handles_by_tp_ratio[split_key][i]
            else:
                local_handle = self.src_xfer_handles_by_block_size[remote_block_size]

            try:
                if vram_l is not None and vram_r is not None:
                    remote_vram_handle = self.dst_xfer_side_handles[dst_engine_id][
                        remote_rank
                    ]
                    h = self.nixl_wrapper.make_prepped_xfer(
                        "WRITE",
                        local_handle,
                        vram_l,
                        remote_vram_handle,
                        vram_r,
                    )
                    self.nixl_wrapper.transfer(h)
                    st.inflight_handles.append(h)

                if dram_l is not None and dram_r is not None:
                    remote_dram_handle = self._dst_dram_xfer_side_handles[
                        dst_engine_id
                    ][remote_rank]
                    h = self.nixl_wrapper.make_prepped_xfer(
                        "WRITE",
                        local_handle,
                        dram_l,
                        remote_dram_handle,
                        dram_r,
                    )
                    self.nixl_wrapper.transfer(h)
                    st.inflight_handles.append(h)
            except Exception as e:
                self._log_failure(
                    failure_type="transfer_setup_failed",
                    req_id=st.req_id,
                    msg="Push WRITE submission failed",
                    error=e,
                    dst_engine_id=dst_engine_id,
                    remote_rank=remote_rank,
                )
                st.failed = True
                return

    def _submit_handoff_write(
        self,
        st: _PushReqState,
        dst_engine_id: EngineId,
        p_slot: int,
        d_slot: int,
    ) -> None:
        local_dlist = self._dsv41_handoff_local_dlist
        plan = self.tp_mappings[dst_engine_id]
        remote_ranks = (
            sorted(self.dst_xfer_side_handles[dst_engine_id])
            if (
                self.use_mla
                and self.transfer_topo is not None
                and self.transfer_topo.tp_ratio(
                    self.transfer_topo.get_engine_info(dst_engine_id).remote_tp_size
                )
                < 0
            )
            else list(plan.all_source_ranks)
        )
        for remote_rank in remote_ranks:
            remote_dlist = self._dsv41_handoff_remote_dlists.get(
                (dst_engine_id, remote_rank)
            )
            if local_dlist is None or remote_dlist is None:
                logger.error(
                    "Push handoff record pool missing for req %s -> %s rank %d",
                    st.req_id,
                    dst_engine_id,
                    remote_rank,
                )
                st.failed = True
                return
            try:
                h = self.nixl_wrapper.make_prepped_xfer(
                    "WRITE",
                    local_dlist,
                    [p_slot],
                    remote_dlist,
                    [d_slot],
                )
                self.nixl_wrapper.transfer(h)
                st.inflight_handles.append(h)
            except Exception as e:
                self._log_failure(
                    failure_type="transfer_setup_failed",
                    req_id=st.req_id,
                    msg="Push dsv41_handoff WRITE failed",
                    error=e,
                    dst_engine_id=dst_engine_id,
                    remote_rank=remote_rank,
                )
                st.failed = True
                return

    def _poll_inflight_pushes(self) -> bool:
        progressed = False
        for st in list(self._push_states.values()):
            if st.notif_sent:
                continue
            if st.inflight_handles:
                still_pending: list[TransferHandle] = []
                for h in st.inflight_handles:
                    try:
                        status = self.nixl_wrapper.check_xfer_state(h)
                    except Exception as e:
                        logger.warning(
                            "Push check_xfer_state failed for %s: %s", st.req_id, e
                        )
                        st.failed = True
                        try:
                            self.nixl_wrapper.release_xfer_handle(h)
                        except Exception:
                            pass
                        progressed = True
                        continue
                    if status == "DONE":
                        progressed = True
                        try:
                            telem = self.nixl_wrapper.get_xfer_telemetry(h)
                            if telem is not None:
                                self.xfer_stats.record_transfer(telem)
                        except Exception:
                            pass
                        self.nixl_wrapper.release_xfer_handle(h)
                    elif status == "PROC":
                        still_pending.append(h)
                    else:
                        progressed = True
                        st.failed = True
                        self.nixl_wrapper.release_xfer_handle(h)
                st.inflight_handles = still_pending

            if (
                st.final_ready
                and st.handoff_submitted
                and not st.inflight_handles
                and not st.notif_sent
            ):
                progressed = True
                self._finish_push_req(st)
        return progressed

    def _finish_push_req(self, st: _PushReqState) -> None:
        st.notif_sent = True
        if not st.failed and st.reg_data is not None:
            dst_engine_id = st.reg_data["decode_engine_id"]
            decode_req_id = st.reg_data["request_id"]
            # Format: PUSH_DONE:<decode_req_id>|<world_size>|<p_req_id>|<total_p_blocks>
            notif_msg = (
                f"{_PUSH_DONE_PREFIX}{decode_req_id}|{self.world_size}|"
                f"{st.req_id}|{st.total_p_blocks}"
            ).encode()
            with self._handshake_lock:
                agents = dict(self._remote_agents.get(dst_engine_id) or {})
            for rank, agent_name in agents.items():
                try:
                    self.nixl_wrapper.send_notif(agent_name, notif_msg=notif_msg)
                except Exception as e:
                    self._log_failure(
                        failure_type="notification_failed",
                        req_id=st.req_id,
                        error=e,
                        dst_engine_id=dst_engine_id,
                        remote_rank=rank,
                    )
                    self.xfer_stats.record_failed_notification()
                    st.failed = True
        self._done_push_outbox.put((st.req_id, st.failed))

    # --- Notification & completion handling on engine main thread ------ #

    def _get_new_notifs(self) -> set[str]:
        """Drain HB / PUSH_DONE completion notifs forwarded by writer thread."""
        while True:
            try:
                notif = self._pending_completion_notifs.get_nowait()
            except queue.Empty:
                break

            msg = notif.decode("utf-8")
            if msg.startswith("HB:"):
                self._handle_heartbeat(msg[3:])
                continue

            p_req_id: str | None = None
            total_p_blocks: int | None = None
            if msg.startswith(_PUSH_DONE_PREFIX):
                parts = msg[len(_PUSH_DONE_PREFIX) :].split("|")
                req_id = parts[0]
                tp_size = int(parts[1])
                p_req_id = parts[2] if len(parts) > 2 else None
                total_p_blocks = int(parts[3]) if len(parts) > 3 else None
            else:
                req_id, tp_size_s = msg.rsplit(":", 1)
                tp_size = int(tp_size_s)

            if (meta := self._recving_metadata.get(req_id)) is None:
                self.xfer_stats.record_notification_after_expiry()
                logger.error(
                    "Unrecognized request %s notif (may have expired).", req_id
                )
                continue

            if p_req_id is not None and meta.remote is not None:
                # Stamp P's real request_id so _check_dsv41_handoff_records
                # verifies the record header against P's exact request_tag().
                meta.remote.request_id = p_req_id

            # If D allocated trailing sub-block padding beyond P's physical
            # block count (e.g. odd block count under HiSparse sub-block ratio),
            # mark those trailing blocks for zeroing in post-processing.
            if total_p_blocks is not None and meta.local_physical_block_ids:
                local_by_region = self._block_ids_by_region(
                    meta.local_physical_block_ids, self.region_group_ids
                )
                transfer_groups = self.kv_cache_config.transfer_group_ids
                group_ratios = getattr(self, "_group_physical_blocks_per_logical", ())
                to_zero: list[list[int]] = []
                any_zero = False
                for r, r_blocks in enumerate(local_by_region):
                    g = self.region_group_ids[r]
                    if g >= 0 and meta.local_num_computed_blocks:
                        ratio = (
                            int(group_ratios[g])
                            if g < len(group_ratios)
                            else self._physical_blocks_per_logical_kv_block
                        )
                        d_start = (
                            int(meta.local_num_computed_blocks[transfer_groups[g]])
                            * ratio
                        )
                    else:
                        d_start = 0
                    covered = max(0, total_p_blocks - d_start)
                    tail = list(r_blocks[covered:]) if covered < len(r_blocks) else []
                    if tail:
                        any_zero = True
                    to_zero.append(tail)
                if any_zero:
                    meta.region_blocks_to_zero = to_zero

            producers_per_consumer = max(1, tp_size // self.world_size)
            expected_notifs = meta.pp_size * producers_per_consumer
            self.consumer_notification_counts_by_req[req_id] += 1
            if self.consumer_notification_counts_by_req[req_id] < expected_notifs:
                continue
            del self.consumer_notification_counts_by_req[req_id]
            self._recving_transfers.setdefault(req_id, [])
        return set()

    def get_transfer_results(self) -> KVConnectorTransferResults:
        self._push_writer_wake.set()

        results = super().get_transfer_results()
        self._d_active_recv_count = len(self._recving_metadata)
        done_sending = results.finished_sending

        # Drain completed P-side pushes from writer thread.
        while True:
            try:
                req_id, failed = self._done_push_outbox.get_nowait()
            except queue.Empty:
                break
            if failed:
                self._early_failed_pushing.add(req_id)
            else:
                self._early_done_pushing.add(req_id)

        # Release P-side blocks ONLY once req_id has entered _reqs_to_send
        # (from request_finished) so MultiConnector._extra_async_saves aligns.
        ready_to_report = {
            rid for rid in self._early_done_pushing if rid in self._reqs_to_send
        }
        for rid in ready_to_report:
            self._early_done_pushing.discard(rid)
            self._reqs_to_send.pop(rid, None)
            self._reqs_to_process.discard(rid)
            done_sending.add(rid)

        # Clean up any failed pushes once their lease enters or expires.
        for rid in list(self._early_failed_pushing):
            if rid not in self._reqs_to_send and rid not in self._reqs_to_process:
                self._early_failed_pushing.discard(rid)

        for req_id in done_sending:
            self._early_done_pushing.discard(req_id)
            self._early_failed_pushing.discard(req_id)
            self._evict_finished_inbox.put(req_id)
        if done_sending:
            self._push_writer_wake.set()

        return results

    def get_kv_connector_stats(self) -> KVConnectorStats | None:
        agg: KVConnectorStats | None = super().get_kv_connector_stats()
        while True:
            try:
                snap = self._writer_stats_outbox.get_nowait()
            except queue.Empty:
                break
            if agg is None:
                agg = snap
            else:
                agg.aggregate(snap)
        return agg
