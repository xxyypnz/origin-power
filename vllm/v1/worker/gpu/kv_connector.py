# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from typing import TYPE_CHECKING, Any

import torch

from vllm.config import VllmConfig
from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
    kv_transfer_state,
)
from vllm.distributed.kv_transfer.kv_connector.utils import copy_kv_blocks
from vllm.forward_context import (
    get_forward_context,
    is_forward_context_available,
    set_forward_context,
)
from vllm.platforms import current_platform
from vllm.v1.outputs import (
    EMPTY_MODEL_RUNNER_OUTPUT,
    KVConnectorOutput,
    ModelRunnerOutput,
)

if TYPE_CHECKING:
    from vllm.v1.core.sched.output import SchedulerOutput
    from vllm.v1.worker.gpu.input_batch import InputBatch


class KVConnector:
    """KVConnector interface used by GPUModelRunner."""

    def pre_forward(
        self,
        scheduler_output: "SchedulerOutput",
        input_batch: "InputBatch | None" = None,
        attn_metadata: dict[str, Any] | None = None,
    ) -> None:
        pass

    def finish_forward(self) -> None:
        pass

    def post_forward(
        self, finished_req_ids: set[str], defer_finalize: bool = False
    ) -> KVConnectorOutput | None:
        return None

    def finalize_step(self) -> None:
        pass

    def no_forward(self, scheduler_output: "SchedulerOutput") -> ModelRunnerOutput:
        return EMPTY_MODEL_RUNNER_OUTPUT

    def set_disabled(self, disabled: bool) -> None:
        pass

    def reset_capture_state(self) -> None:
        pass

    def record_failed_sidecar_loads(self, req_ids: set[str]) -> None:
        pass


class ActiveKVConnector(KVConnector):
    def __init__(
        self, vllm_config: VllmConfig, kv_caches_dict: dict[str, torch.Tensor]
    ):
        self.vllm_config = vllm_config
        self.kv_connector = get_kv_transfer_group()
        # Register kv caches with KV Connector if applicable.
        self.kv_connector.register_kv_caches(kv_caches_dict)
        self.kv_connector.set_host_xfer_buffer_ops(copy_kv_blocks)

        self._pending_load_kwargs: dict[str, Any] | None = None
        self._pending_async_load_only: bool = False
        self._disabled = False
        self._immediate_failed_sidecar_loads: set[str] = set()
        # Recorded before model forward (after kv_block_zeroer) so async
        # CPU->GPU loads submitted in post_forward() only wait on pre-forward
        # work and overlap 100% with step t GPU compute.
        self._pre_forward_event: torch.Event | None = (
            torch.Event(enable_timing=False)
            if current_platform.is_cuda_alike()
            else None
        )

    def pre_forward(
        self,
        scheduler_output: "SchedulerOutput",
        input_batch: "InputBatch | None" = None,
        attn_metadata: dict[str, Any] | None = None,
    ) -> None:
        if self._disabled:
            return

        kv_connector_metadata = scheduler_output.kv_connector_metadata
        assert kv_connector_metadata is not None
        self.kv_connector.handle_preemptions(kv_connector_metadata)
        self.kv_connector.bind_connector_metadata(kv_connector_metadata)
        self._pending_load_kwargs = self._build_load_kwargs(
            scheduler_output, input_batch, attn_metadata
        )
        if self._pre_forward_event is not None:
            self._pre_forward_event.record(current_platform.current_stream())
            self._pending_load_kwargs["pre_forward_event"] = self._pre_forward_event
        self._pending_async_load_only = False

        if scheduler_output.has_sync_kv_loads:
            # Sync loads need to run before this step's forward.
            # When wrapping both sync and async sub-connectors (e.g. HiSparse
            # + Nixl in MultiConnector), run only the sync sub-connectors here
            # and keep async submission deferred to post_forward() so CPU
            # transfer posting overlaps with GPU compute.
            if (
                getattr(self.kv_connector, "supports_split_sync_async_loads", False)
                and self.kv_connector.has_async_kv_loads()
            ):
                self._start_load_kv(sync_only=True, keep_pending=True)
                self._pending_async_load_only = True
            else:
                self._start_load_kv()
        # Otherwise start the async load after forward to keep submission
        # off the critical path.

    @staticmethod
    def _build_load_kwargs(
        scheduler_output: "SchedulerOutput",
        input_batch: "InputBatch | None",
        attn_metadata: dict[str, Any] | None,
    ) -> dict[str, Any]:
        """Keyword args for the connector's start_load_kv()."""
        if input_batch is None:
            # No forward this step.
            return {}
        load_kwargs: dict[str, Any] = dict(
            scheduler_output=scheduler_output,
            request_state_indices=input_batch.idx_mapping,
            request_ids=input_batch.req_ids,
            num_tokens=input_batch.num_tokens,
        )
        if attn_metadata is not None:
            load_kwargs["attn_metadata"] = attn_metadata
        return load_kwargs

    def _start_load_kv(
        self,
        *,
        sync_only: bool = False,
        async_only: bool = False,
        keep_pending: bool = False,
    ) -> None:
        load_kwargs = self._pending_load_kwargs
        assert load_kwargs is not None
        if not keep_pending:
            self._pending_load_kwargs = None
            self._pending_async_load_only = False
        call_kwargs = load_kwargs
        if sync_only or async_only:
            call_kwargs = {
                **load_kwargs,
                "sync_only": sync_only,
                "async_only": async_only,
            }
        # TODO: sort out KV Connectors' use of forward_context
        if is_forward_context_available():
            self.kv_connector.start_load_kv(get_forward_context(), **call_kwargs)
        else:
            with set_forward_context(None, self.vllm_config):
                self.kv_connector.start_load_kv(get_forward_context(), **call_kwargs)

    def finish_forward(self) -> None:
        if not self._disabled:
            self.kv_connector.finish_forward()

    def reset_capture_state(self) -> None:
        self.kv_connector.reset_capture_state()

    def record_failed_sidecar_loads(self, req_ids: set[str]) -> None:
        if req_ids:
            self._immediate_failed_sidecar_loads.update(req_ids)

    def post_forward(
        self, finished_req_ids: set[str], defer_finalize: bool = False
    ) -> KVConnectorOutput | None:
        if self._disabled:
            return None

        if self._pending_load_kwargs is not None:
            self._start_load_kv(async_only=self._pending_async_load_only)

        output = KVConnectorOutput()
        if not defer_finalize:
            self.kv_connector.wait_for_save()
        transfer_results = self.kv_connector.get_transfer_results(finished_req_ids)
        output.finished_sending = transfer_results.finished_sending or None
        output.finished_recving = transfer_results.finished_recving or None
        output.failed_recving = transfer_results.failed_recving
        if self.kv_connector.supports_sidecar_blobs:
            sc_done, sc_failed = self.kv_connector.poll_sidecar_blob_loads()
        else:
            sc_done, sc_failed = set(), set()
        if self._immediate_failed_sidecar_loads:
            imm = self._immediate_failed_sidecar_loads
            self._immediate_failed_sidecar_loads = set()
            sc_done |= imm
            sc_failed |= imm
        if sc_done:
            output.finished_sidecar_loads = sc_done
            output.failed_sidecar_loads = sc_failed
        output.invalid_block_ids = self.kv_connector.get_block_ids_with_load_errors()
        output.kv_connector_stats = self.kv_connector.get_kv_connector_stats()
        output.kv_cache_events = self.kv_connector.get_kv_connector_kv_cache_events()
        output.kv_connector_worker_meta = (
            self.kv_connector.build_connector_worker_meta()
        )
        if not defer_finalize:
            self.kv_connector.clear_connector_metadata()
        return output

    def finalize_step(self) -> None:
        if self._disabled:
            return
        self.kv_connector.wait_for_save()
        self.kv_connector.clear_connector_metadata()

    def no_forward(self, scheduler_output: "SchedulerOutput") -> ModelRunnerOutput:
        if self._disabled:
            return EMPTY_MODEL_RUNNER_OUTPUT

        self.pre_forward(scheduler_output)
        self.finish_forward()
        finished_req_ids = scheduler_output.finished_req_ids
        kv_connector_output = self.post_forward(finished_req_ids)
        return ModelRunnerOutput.with_kv_conn_output_only(kv_connector_output)

    def set_disabled(self, disabled: bool) -> None:
        # Ensure that layer-wise connector hooks aren't called when disabled.
        kv_transfer_state._KV_CONNECTOR_AGENT = None if disabled else self.kv_connector
        self._disabled = disabled


NO_OP_KV_CONNECTOR = KVConnector()


def get_kv_connector(
    vllm_config: VllmConfig, kv_caches_dict: dict[str, torch.Tensor]
) -> KVConnector:
    if not has_kv_transfer_group():
        # No-op connector.
        return NO_OP_KV_CONNECTOR

    return ActiveKVConnector(vllm_config, kv_caches_dict)
