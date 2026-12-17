# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The async worker that transfers experts in the background."""

import threading
import time
from typing import TYPE_CHECKING

import torch

from vllm.distributed.parallel_state import get_eplb_group
from vllm.logger import init_logger

from .eplb_communicator import EplbTransferError
from .eplb_utils import CpuGpuEvent, device_stream
from .migration_scheduler import schedule_migration_batches_for_layers
from .rebalance_execute import AsyncEplbLayerResult, transfer_layer

if TYPE_CHECKING:
    from .eplb_state import EplbModelState, EplbState

logger = init_logger(__name__)


def start_async_worker(
    state: "EplbState",
    is_profile: bool = False,
) -> threading.Thread:
    rank = get_eplb_group().device_group.rank()
    device_index = state.device_index
    assert state.is_async

    def thread_target() -> None:
        assert device_index is not None
        torch.accelerator.set_device_index(device_index)
        stream = torch.Stream(device=torch.accelerator.current_accelerator())
        try:
            transfer_run_periodically(
                state=state,
                stream=stream,
                is_profile=is_profile,
            )
        except Exception as exc:
            state.async_worker_error = exc
            logger.exception("async loop error (Rank %d): %s", rank, str(exc))

    thread = threading.Thread(target=thread_target, daemon=True)
    thread.start()
    return thread


def _wait_stream_nonbusy(stream: torch.Stream) -> None:
    """Wait for ``stream`` on the async thread without holding CUDA sync locks
    or spinning CPU cores behind an active 75ms main-stream decode step."""
    ev = torch.Event()
    ev.record(stream)
    while not ev.query():
        time.sleep(0.001)


def _ensure_pinned_host_buf(
    buf: torch.Tensor | None, src: torch.Tensor
) -> torch.Tensor:
    if (
        buf is not None
        and buf.shape == src.shape
        and buf.dtype == src.dtype
        and buf.is_pinned()
    ):
        return buf
    return torch.empty(src.shape, dtype=src.dtype, pin_memory=(src.device.type != "cpu"))


def run_rebalance_experts(
    model_state: "EplbModelState",
    eplb_state: "EplbState",
    physical_to_logical_map_cpu: torch.Tensor,
    stream: torch.Stream,
    global_expert_load_window_cpu: torch.Tensor | None = None,
) -> torch.Tensor:
    assert model_state.eplb_stats is not None
    eplb_stats = model_state.eplb_stats

    if global_expert_load_window_cpu is None:
        src_load = eplb_stats.global_expert_load_window
        if src_load.device.type == "cpu":
            global_expert_load_window = src_load
        else:
            buf = _ensure_pinned_host_buf(model_state._async_load_host, src_load)
            model_state._async_load_host = buf
            with device_stream(stream):
                buf.copy_(src_load, non_blocking=True)
            _wait_stream_nonbusy(stream)
            global_expert_load_window = buf
    else:
        global_expert_load_window = global_expert_load_window_cpu
    # Compute new expert mappings for the model
    new_physical_to_logical_map = eplb_state.policy.rebalance_experts(
        global_expert_load_window,
        eplb_stats.num_replicas,
        eplb_stats.num_groups,
        eplb_stats.num_nodes,
        eplb_stats.num_gpus,
        physical_to_logical_map_cpu,
    )
    assert new_physical_to_logical_map.device == torch.device("cpu")

    return new_physical_to_logical_map


def transfer_run_periodically(
    state: "EplbState",
    stream: torch.Stream,
    is_profile: bool = False,
) -> None:
    rank = get_eplb_group().device_group.rank()
    while True:
        try:
            state.rearrange_event.wait(stream=stream)
            _transfer_cycle(state, stream, is_profile)
        except Exception:
            if not state.parallel_config.enable_fault_tolerance:
                raise
            # FT keeps the thread alive so EPLB can resume after a retry.
            logger.exception(
                "async loop error (Rank %d); continuing under fault tolerance",
                rank,
            )


def _transfer_cycle(
    state: "EplbState",
    stream: torch.Stream,
    is_profile: bool,
) -> None:
    """Run one rebalance pass over all model states and layers."""
    # Snapshot the FT reset epoch. A change in this value means a fault
    # recovery happened, and the in-flight rebalance must be abandoned.
    reset_epoch = state.ft_reset_epoch

    eplb_group = get_eplb_group().device_group
    eplb_cpu_group = get_eplb_group().cpu_group
    ep_rank = eplb_group.rank()

    assert state.is_async
    for model_state in state.model_states.values():
        layer_idx = 0
        # Set the async worker's CUDA stream on the communicator
        model_state.communicator.set_stream(stream)
        num_layers = model_state.model.num_moe_layers

        # Snapshot both physical_to_logical_map and global_expert_load_window
        # via persistent pinned host buffers with non_blocking D2H + non-busy
        # event wait (eliminates 68ms Device->Pageable DMA/driver lock stall).
        assert model_state.eplb_stats is not None
        src_phy = model_state.physical_to_logical_map
        src_load = model_state.eplb_stats.global_expert_load_window
        if src_phy.device.type == "cpu":
            physical_to_logical_map_cpu = src_phy
            load_cpu = src_load.cpu()
        else:
            phy_buf = _ensure_pinned_host_buf(model_state._async_phy2log_host, src_phy)
            load_buf = _ensure_pinned_host_buf(model_state._async_load_host, src_load)
            model_state._async_phy2log_host = phy_buf
            model_state._async_load_host = load_buf
            with device_stream(stream):
                phy_buf.copy_(src_phy, non_blocking=True)
                load_buf.copy_(src_load, non_blocking=True)
            _wait_stream_nonbusy(stream)
            physical_to_logical_map_cpu = phy_buf.clone()
            load_cpu = load_buf

        t_start = time.perf_counter()
        new_physical_to_logical_map = run_rebalance_experts(
            model_state,
            state,
            physical_to_logical_map_cpu,
            stream,
            global_expert_load_window_cpu=load_cpu,
        )
        # Precompute logical maps off the main worker thread.
        from .eplb_state import compute_logical_maps

        num_logical_experts = model_state.logical_to_physical_map.shape[1]
        new_logical_all, new_replica_count_all = compute_logical_maps(
            new_physical_to_logical_map, num_logical_experts
        )

        migration_batches_by_layer = None
        if state.parallel_config.eplb_config.migration_batching_enabled:
            profile_name = "eplb: schedule migration batches"
            num_local_experts = model_state.model.expert_weights[0][0].shape[0]
            # The placement snapshots stay fixed for this rebalance cycle.
            # Precompute all layer schedules once, but execute transfers one
            # layer at a time below to preserve the migration lifecycle. This
            # profiling range therefore covers scheduling for every MoE layer.
            with torch.profiler.record_function(profile_name):
                migration_batches_by_layer = schedule_migration_batches_for_layers(
                    num_local_experts,
                    physical_to_logical_map_cpu.numpy(),
                    new_physical_to_logical_map.numpy(),
                )

        # Execute one EPLB layer transfer per model forward pass. Each iteration
        # of this loop will copy the new set of expert weights into
        # model_state.expert_buffer, which will be consumed by the main thread in
        # move_to_workspace.
        # We sync the rebalanced flag across ranks before each iteration so
        # all ranks make a coordinated decision to continue or stop.
        aborted = False
        while layer_idx < num_layers:
            flag = torch.tensor(
                [int(model_state.rebalanced)],
                dtype=torch.int32,
                device="cpu",
            )
            torch.distributed.all_reduce(flag, group=eplb_cpu_group)
            if int(flag.item()) != eplb_cpu_group.size():
                logger.warning(
                    "async worker (rank=%d): layer %d coordinated stop "
                    "(flag_sum=%d, group_size=%d)",
                    ep_rank,
                    layer_idx,
                    int(flag.item()),
                    eplb_cpu_group.size(),
                )
                model_state.rebalanced = False
                break

            try:
                transfer_metadata = transfer_layer(
                    old_layer_indices=physical_to_logical_map_cpu[layer_idx],
                    new_layer_indices=new_physical_to_logical_map[layer_idx],
                    expert_weights=model_state.model.expert_weights[layer_idx],
                    expert_weights_buffer=model_state.expert_buffer,
                    communicator=model_state.communicator,
                    ep_group=eplb_group,
                    is_profile=is_profile,
                    stream=stream,
                    layer_idx=layer_idx,
                    enable_migration_batching=(
                        state.parallel_config.eplb_config.migration_batching_enabled
                    ),
                    migration_batches=(
                        # This is only the current layer's schedule; it does not
                        # combine transfers from different layers.
                        migration_batches_by_layer[layer_idx]
                        if migration_batches_by_layer is not None
                        else None
                    ),
                )
            except EplbTransferError as exc:
                logger.warning(
                    "async worker (rank=%d): aborting EPLB rebalance for %s "
                    "at layer %d/%d due to communicator error: %s",
                    ep_rank,
                    model_state.model_name,
                    layer_idx,
                    num_layers,
                    exc,
                )
                if state.ft_reset_epoch != reset_epoch:
                    return
                aborted = True
                # Set rebalance_aborted last so main threads only observe it
                # after this worker is done touching model_state for this cycle.
                model_state.rebalance_aborted = True
                break

            # Wait until all writes to expert_buffer have finished before making the
            # AsyncEplbLayerResult visible to the main thread.
            _wait_stream_nonbusy(stream)

            # This event guarantees that expert_buffer will not be overwritten by
            # subsequent iterations of this loop until the main thread has consumed
            # it. Record is called by the main thread after move_from_buffer().
            consumed_event = CpuGpuEvent()

            model_state.pending_result = AsyncEplbLayerResult(
                layer_idx=layer_idx,
                new_physical_to_logical_map=new_physical_to_logical_map[layer_idx],
                transfer_metadata=transfer_metadata,
                consumed_event=consumed_event,
                new_logical_to_physical_map=new_logical_all[layer_idx],
                new_logical_replica_count=new_replica_count_all[layer_idx],
            )
            # A fault recovery happened during the transfer, so the main
            # thread will never consume this result. Drop it and abandon
            # the rebalance.
            if state.ft_reset_epoch != reset_epoch:
                model_state.pending_result = None
                return

            # Block this thread until the main thread and main stream
            # finish copying model_state.expert_buffer into
            # model_state.model.expert_weights[layer_idx]
            consumed_event.wait(stream=stream)
            # Host-issued writes into expert_buffer (e.g. NIXL RDMA reads) are not
            # stream-ordered, so wait until move_from_buffer has run on the GPU.
            _wait_stream_nonbusy(stream)
            assert model_state.pending_result is None
            # Woken by an FT reset's record, not a normal consume.
            if state.ft_reset_epoch != reset_epoch:
                return
            layer_idx += 1
        if ep_rank == 0 and not aborted:
            logger.info(
                "Async EPLB rearranged %d/%d layers of %s in %.2f s.",
                layer_idx,
                num_layers,
                model_state.model_name,
                time.perf_counter() - t_start,
            )
