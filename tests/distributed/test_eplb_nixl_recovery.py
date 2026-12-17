# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Unit tests for NIXL EPLB disconnect recovery and graceful rebalance abort."""

from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import vllm.distributed.eplb.async_worker as async_worker_mod
import vllm.distributed.eplb.eplb_communicator as eplb_comm
import vllm.distributed.eplb.eplb_state as eplb_state_mod
import vllm.distributed.nixl_utils as nixl_utils
from vllm.distributed.eplb.eplb_communicator import (
    EplbTransferError,
    NixlEplbCommunicator,
)
from vllm.distributed.eplb.eplb_state import EplbModelState, EplbState
from vllm.distributed.eplb.rebalance_execute import (
    move_from_buffer,
    move_to_buffer,
    rearrange_expert_weights_inplace,
)


class FakeRemoteDisconnectError(RuntimeError):
    """Mimics nixlRemoteDisconnectError: NIXL_ERR_REMOTE_DISCONNECT."""


class _FakeWork:
    def wait(self, timeout: Any = None) -> bool:
        return True


class FakeCpuGroupCluster:
    """In-process multi-rank collective simulator for torch.distributed."""

    def __init__(self, world_size: int) -> None:
        self.world_size = world_size
        self._lock = threading.Lock()
        self._gather_barrier = threading.Barrier(world_size)
        self._gather_slots: list[Any] = [None] * world_size
        self._reduce_barrier = threading.Barrier(world_size)
        self._reduce_values: list[torch.Tensor | None] = [None] * world_size
        self.groups = [_FakeRankGroup(self, r) for r in range(world_size)]

    def all_gather_object(self, output_list: list[Any], obj: Any, rank: int) -> None:
        self._gather_slots[rank] = obj
        self._gather_barrier.wait(timeout=10.0)
        snapshot = list(self._gather_slots)
        self._gather_barrier.wait(timeout=10.0)
        for i, v in enumerate(snapshot):
            output_list[i] = v

    def all_reduce(self, tensor: torch.Tensor, rank: int) -> _FakeWork:
        self._reduce_values[rank] = tensor.clone()
        self._reduce_barrier.wait(timeout=10.0)
        total = sum(v for v in self._reduce_values if v is not None)
        assert isinstance(total, torch.Tensor)
        self._reduce_barrier.wait(timeout=10.0)
        tensor.copy_(total)
        return _FakeWork()


class _FakeRankGroup:
    def __init__(self, cluster: FakeCpuGroupCluster, rank: int) -> None:
        self._cluster = cluster
        self._rank = rank

    def size(self) -> int:
        return self._cluster.world_size

    def rank(self) -> int:
        return self._rank


class FakeNixlFabric:
    """Simulated multi-rank NIXL fabric backed by real CPU tensor storage."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        # agent_name -> FakeNixlWrapper
        self.agents: dict[str, FakeNixlWrapper] = {}
        # (addr, nbytes) -> tensor slice owner map via registered tensors
        self.registered_tensors: dict[str, list[torch.Tensor]] = {}
        # Failure injection controls (consumed or persistent):
        # map generation -> set of ranks that fail on transfer()
        self.fail_transfer_ranks_by_gen: dict[int, set[int]] = {}
        # map (gen, rank) -> 0-based call index to fail on transfer()
        self.fail_transfer_on_call: dict[tuple[int, int], set[int]] = {}
        # map (gen, rank) -> exception or state string on check_xfer_state()
        self.fail_check_by_gen_rank: dict[tuple[int, int], Exception | str] = {}
        # map (gen, rank) -> number of PROC polls before DONE/error
        self.proc_polls_before_settle: dict[tuple[int, int], int] = {}
        # map (gen, rank) -> raise during wrapper creation / register_memory
        self.fail_create_by_gen_rank: set[tuple[int, int]] = set()
        # map (gen, rank) -> raise during add_remote_agent
        self.fail_add_remote_by_gen_rank: set[tuple[int, int]] = set()
        self.created_wrappers: list[FakeNixlWrapper] = []
        self._rank_gen: dict[int, int] = {}

    def next_gen_for_rank(self, rank: int) -> int:
        with self.lock:
            gen = self._rank_gen.get(rank, 0)
            self._rank_gen[rank] = gen + 1
            return gen

    def find_bytes(self, agent_name: str, addr: int, nbytes: int) -> bytes:
        for t in self.registered_tensors.get(agent_name, ()):
            base = t.data_ptr()
            if base <= addr and addr + nbytes <= base + t.nbytes:
                offset = addr - base
                raw = t.contiguous().view(torch.uint8).reshape(-1)
                return bytes(raw[offset : offset + nbytes].tolist())
        raise KeyError(
            f"Address {addr} (+{nbytes}) not registered on agent {agent_name}"
        )

    def write_bytes(self, agent_name: str, addr: int, payload: bytes) -> None:
        nbytes = len(payload)
        for t in self.registered_tensors.get(agent_name, ()):
            base = t.data_ptr()
            if base <= addr and addr + nbytes <= base + t.nbytes:
                offset = addr - base
                raw = t.contiguous().view(torch.uint8).reshape(-1)
                raw[offset : offset + nbytes] = torch.tensor(
                    list(payload), dtype=torch.uint8
                )
                return
        raise KeyError(
            f"Address {addr} (+{nbytes}) not registered on agent {agent_name}"
        )


class FakeNixlWrapper:
    """Fake nixl_agent matching the subset of APIs used by NixlEplbCommunicator."""

    fabric: FakeNixlFabric | None = None

    def __init__(self, agent_name: str, config: Any = None) -> None:
        assert self.fabric is not None
        self._fabric = self.fabric
        self.agent_name = agent_name
        # Parse rank from eplb-{rank}-...
        self.rank = int(agent_name.split("-")[1])
        self.gen = self._fabric.next_gen_for_rank(self.rank)
        if (self.gen, self.rank) in self._fabric.fail_create_by_gen_rank:
            raise RuntimeError(
                f"Simulated NIXL create failure rank={self.rank} gen={self.gen}"
            )
        self.config = config
        self._next_handle = 1
        self.dlists: dict[int, tuple[str, list[tuple[int, int, int]]]] = {}
        self.xfers: dict[int, tuple[int, int]] = {}
        self.xfer_polls: dict[int, int] = {}
        self.xfer_executed: set[int] = set()
        self.released_dlists: set[int] = set()
        self.released_xfers: set[int] = set()
        self.registered_descs: list[list[torch.Tensor]] = []
        self.deregistered = False
        self.remote_agents: set[str] = set()
        self.removed_remote_agents: set[str] = set()
        self.transfer_calls = 0
        with self._fabric.lock:
            self._fabric.agents[agent_name] = self
            self._fabric.created_wrappers.append(self)

    def get_reg_descs(self, tensors: list[torch.Tensor]) -> list[torch.Tensor]:
        return list(tensors)

    def register_memory(self, descs: list[torch.Tensor]) -> None:
        self.registered_descs.append(descs)
        with self._fabric.lock:
            self._fabric.registered_tensors[self.agent_name] = list(descs)

    def deregister_memory(self, descs: list[torch.Tensor]) -> None:
        self.deregistered = True
        with self._fabric.lock:
            self._fabric.registered_tensors.pop(self.agent_name, None)

    def get_agent_metadata(self) -> bytes:
        return self.agent_name.encode("utf-8")

    def add_remote_agent(self, metadata: bytes) -> str:
        if (self.gen, self.rank) in self._fabric.fail_add_remote_by_gen_rank:
            raise RuntimeError(
                f"Simulated add_remote_agent failure rank={self.rank} gen={self.gen}"
            )
        peer_name = metadata.decode("utf-8")
        self.remote_agents.add(peer_name)
        return peer_name

    def remove_remote_agent(self, agent_name: str) -> None:
        self.remote_agents.discard(agent_name)
        self.removed_remote_agents.add(agent_name)

    def get_xfer_descs(
        self, descs: list[tuple[int, int, int]], mem_type: str
    ) -> list[tuple[int, int, int]]:
        return list(descs)

    def prep_xfer_dlist(
        self, agent_name: str, descs: list[tuple[int, int, int]]
    ) -> int:
        handle = self._next_handle
        self._next_handle += 1
        target = self.agent_name if agent_name == "NIXL_INIT_AGENT" else agent_name
        self.dlists[handle] = (target, descs)
        return handle

    def make_prepped_xfer(
        self,
        op: str,
        local_handle: int,
        local_indices: np.ndarray,
        remote_handle: int,
        remote_indices: np.ndarray,
    ) -> int:
        assert op == "READ"
        handle = self._next_handle
        self._next_handle += 1
        self.xfers[handle] = (local_handle, remote_handle)
        self.xfer_polls[handle] = 0
        return handle

    def transfer(self, xfer_handle: int) -> None:
        call_idx = self.transfer_calls
        self.transfer_calls += 1
        if self.rank in self._fabric.fail_transfer_ranks_by_gen.get(self.gen, set()):
            raise FakeRemoteDisconnectError("NIXL_ERR_REMOTE_DISCONNECT")
        if call_idx in self._fabric.fail_transfer_on_call.get(
            (self.gen, self.rank), set()
        ):
            raise FakeRemoteDisconnectError("NIXL_ERR_REMOTE_DISCONNECT")
        # Copy data on poll completion (or immediately if no PROC delay).
        if self._fabric.proc_polls_before_settle.get((self.gen, self.rank), 0) == 0:
            self._perform_copy(xfer_handle)

    def _perform_copy(self, xfer_handle: int) -> None:
        if xfer_handle in self.xfer_executed:
            return
        local_h, remote_h = self.xfers[xfer_handle]
        local_agent, local_descs = self.dlists[local_h]
        remote_agent, remote_descs = self.dlists[remote_h]
        for (l_addr, l_size, _), (r_addr, r_size, _) in zip(local_descs, remote_descs):
            assert l_size == r_size
            payload = self._fabric.find_bytes(remote_agent, r_addr, r_size)
            self._fabric.write_bytes(local_agent, l_addr, payload)
        self.xfer_executed.add(xfer_handle)

    def check_xfer_state(self, xfer_handle: int) -> str:
        polls = self.xfer_polls[xfer_handle]
        self.xfer_polls[xfer_handle] = polls + 1
        needed = self._fabric.proc_polls_before_settle.get((self.gen, self.rank), 0)
        if polls < needed:
            return "PROC"
        injected = self._fabric.fail_check_by_gen_rank.get((self.gen, self.rank))
        if isinstance(injected, Exception):
            raise injected
        if isinstance(injected, str):
            return injected
        self._perform_copy(xfer_handle)
        return "DONE"

    def release_xfer_handle(self, handle: int) -> None:
        self.released_xfers.add(handle)

    def release_dlist_handle(self, handle: int) -> None:
        self.released_dlists.add(handle)


def _patch_distributed_and_nixl(
    monkeypatch: pytest.MonkeyPatch,
    cluster: FakeCpuGroupCluster,
    fabric: FakeNixlFabric,
) -> None:
    FakeNixlWrapper.fabric = fabric
    monkeypatch.setattr(nixl_utils, "NixlWrapper", FakeNixlWrapper)
    monkeypatch.setattr(nixl_utils, "nixl_agent_config", lambda **kw: kw)
    monkeypatch.setattr(
        eplb_comm,
        "get_pp_group",
        lambda: SimpleNamespace(world_size=1, rank_in_group=0),
    )
    monkeypatch.setattr(eplb_comm, "is_local_first_rank", lambda: False)
    monkeypatch.setattr(
        eplb_comm.current_platform,
        "is_rocm",
        lambda: False,
    )

    def _all_gather_object(
        output_list: list[Any], obj: Any, group: _FakeRankGroup
    ) -> None:
        cluster.all_gather_object(output_list, obj, group.rank())

    def _all_reduce(
        tensor: torch.Tensor, group: _FakeRankGroup, async_op: bool = False
    ) -> _FakeWork | None:
        work = cluster.all_reduce(tensor, group.rank())
        return work if async_op else None

    monkeypatch.setattr(torch.distributed, "all_gather_object", _all_gather_object)
    monkeypatch.setattr(torch.distributed, "all_reduce", _all_reduce)


def _make_rank_weights(
    num_layers: int,
    num_local_experts: int,
    hidden_size: int,
    old_indices: np.ndarray,
    rank: int,
) -> tuple[list[list[torch.Tensor]], list[torch.Tensor]]:
    weights: list[list[torch.Tensor]] = []
    for layer in range(num_layers):
        w = torch.zeros(num_local_experts, hidden_size, dtype=torch.float32)
        for local_row in range(num_local_experts):
            expert_id = int(old_indices[layer, rank * num_local_experts + local_row])
            w[local_row].fill_(float(layer * 100 + expert_id + 1))
        weights.append([w])
    buf = [torch.zeros_like(weights[0][0])]
    return weights, buf


def _assert_layer_weights_match(
    layer_weights: list[torch.Tensor],
    layer_idx: int,
    expected_indices: np.ndarray,
    rank: int,
    num_local_experts: int,
) -> None:
    w = layer_weights[0]
    for local_row in range(num_local_experts):
        expert_id = int(expected_indices[rank * num_local_experts + local_row])
        expected_val = float(layer_idx * 100 + expert_id + 1)
        torch.testing.assert_close(
            w[local_row], torch.full_like(w[local_row], expected_val)
        )


def _run_on_ranks(world_size: int, fn):
    with ThreadPoolExecutor(max_workers=world_size) as pool:
        futures = [pool.submit(fn, r) for r in range(world_size)]
        return [f.result(timeout=15.0) for f in futures]


def test_nixl_disconnect_in_add_recv_rebuilds_and_recovers(monkeypatch):
    """All ranks hit NIXL_ERR_REMOTE_DISCONNECT on first transfer; rebuilding
    the NIXL agent refreshes endpoints and completes the rebalance cleanly."""
    world_size = 2
    num_layers = 2
    num_local_experts = 2
    cluster = FakeCpuGroupCluster(world_size)
    fabric = FakeNixlFabric()
    fabric.fail_transfer_ranks_by_gen[0] = {0, 1}
    _patch_distributed_and_nixl(monkeypatch, cluster, fabric)

    old_indices = np.array([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=np.int64)
    new_indices = np.array([[2, 3, 0, 1], [3, 0, 1, 2]], dtype=np.int64)

    def worker(rank: int):
        weights, buf = _make_rank_weights(
            num_layers, num_local_experts, 8, old_indices, rank
        )
        comm = NixlEplbCommunicator(cluster.groups[rank], weights, buf)
        initial_wrapper = comm._nixl_wrapper
        assert initial_wrapper is not None

        for layer_idx in range(num_layers):
            meta = move_to_buffer(
                num_local_experts=num_local_experts,
                old_indices=old_indices[layer_idx],
                new_indices=new_indices[layer_idx],
                expert_weights=weights[layer_idx],
                expert_weights_buffers=buf,
                stream=None,
                ep_rank=rank,
                communicator=comm,
                layer_idx=layer_idx,
            )
            move_from_buffer(
                expert_weights=weights[layer_idx],
                expert_weights_buffers=buf,
                transfer_metadata=meta,
                new_indices=new_indices[layer_idx],
                ep_rank=rank,
            )
            _assert_layer_weights_match(
                weights[layer_idx],
                layer_idx,
                new_indices[layer_idx],
                rank,
                num_local_experts,
            )

        assert comm._nixl_wrapper is not initial_wrapper
        assert initial_wrapper.deregistered is True
        assert not initial_wrapper.remote_agents
        # Every xfer/dlist created on initial_wrapper before failure was released.
        assert set(initial_wrapper.xfers.keys()) == initial_wrapper.released_xfers
        assert set(initial_wrapper.dlists.keys()) == initial_wrapper.released_dlists
        assert comm._needs_rebuild is False

    _run_on_ranks(world_size, worker)
    # 2 initial wrappers + 2 rebuilt wrappers (rebuilt on layer 0, reused on layer 1).
    assert len(fabric.created_wrappers) == 4


def test_asymmetric_disconnect_and_partial_layer_drain(monkeypatch):
    """Only rank 1 fails on its second add_recv while its first add_recv is
    still PROC, and rank 0 has zero remote receives. Must not deadlock, must
    drain rank 1's first handle before deregistering, and must recover."""
    world_size = 2
    num_local_experts = 2
    cluster = FakeCpuGroupCluster(world_size)
    fabric = FakeNixlFabric()
    # Rank 1's first add_recv stays PROC for 2 polls; its second add_recv fails.
    fabric.proc_polls_before_settle[(0, 1)] = 2
    fabric.fail_transfer_on_call[(0, 1)] = {1}
    _patch_distributed_and_nixl(monkeypatch, cluster, fabric)

    # Rank 0 keeps [0, 1] (0 remote recvs); Rank 1 receives both 0 and 1 from rank 0.
    old_indices = np.array([[0, 1, 2, 3]], dtype=np.int64)
    new_indices = np.array([[0, 1, 0, 1]], dtype=np.int64)

    def worker(rank: int):
        weights, buf = _make_rank_weights(1, num_local_experts, 8, old_indices, rank)
        comm = NixlEplbCommunicator(cluster.groups[rank], weights, buf)
        initial_wrapper = comm._nixl_wrapper
        assert initial_wrapper is not None

        meta = move_to_buffer(
            num_local_experts=num_local_experts,
            old_indices=old_indices[0],
            new_indices=new_indices[0],
            expert_weights=weights[0],
            expert_weights_buffers=buf,
            stream=None,
            ep_rank=rank,
            communicator=comm,
            layer_idx=0,
        )
        move_from_buffer(
            expert_weights=weights[0],
            expert_weights_buffers=buf,
            transfer_metadata=meta,
            new_indices=new_indices[0],
            ep_rank=rank,
        )
        _assert_layer_weights_match(
            weights[0], 0, new_indices[0], rank, num_local_experts
        )

        # Both ranks rebuilt together despite rank 0 having 0 recvs.
        assert comm._nixl_wrapper is not initial_wrapper
        assert initial_wrapper.deregistered is True
        assert set(initial_wrapper.xfers.keys()) == initial_wrapper.released_xfers
        assert set(initial_wrapper.dlists.keys()) == initial_wrapper.released_dlists
        if rank == 1:
            # First handle (in-flight when second add_recv failed) was drained to DONE.
            first_xfer = min(initial_wrapper.xfers.keys())
            assert initial_wrapper.xfer_polls[first_xfer] >= 3

    _run_on_ranks(world_size, worker)


def test_disconnect_in_check_xfer_state_rebuilds_and_recovers(monkeypatch):
    """Failure raised during check_xfer_state() (or non-DONE/PROC state)
    triggers collective rebuild and retry."""
    world_size = 2
    num_local_experts = 2
    cluster = FakeCpuGroupCluster(world_size)
    fabric = FakeNixlFabric()
    fabric.fail_check_by_gen_rank[(0, 0)] = FakeRemoteDisconnectError(
        "NIXL_ERR_REMOTE_DISCONNECT"
    )
    fabric.fail_check_by_gen_rank[(0, 1)] = "ERR"
    _patch_distributed_and_nixl(monkeypatch, cluster, fabric)

    old_indices = np.array([[0, 1, 2, 3]], dtype=np.int64)
    new_indices = np.array([[2, 3, 0, 1]], dtype=np.int64)

    def worker(rank: int):
        weights, buf = _make_rank_weights(1, num_local_experts, 8, old_indices, rank)
        comm = NixlEplbCommunicator(cluster.groups[rank], weights, buf)
        meta = move_to_buffer(
            num_local_experts=num_local_experts,
            old_indices=old_indices[0],
            new_indices=new_indices[0],
            expert_weights=weights[0],
            expert_weights_buffers=buf,
            stream=None,
            ep_rank=rank,
            communicator=comm,
            layer_idx=0,
        )
        move_from_buffer(
            expert_weights=weights[0],
            expert_weights_buffers=buf,
            transfer_metadata=meta,
            new_indices=new_indices[0],
            ep_rank=rank,
        )
        _assert_layer_weights_match(
            weights[0], 0, new_indices[0], rank, num_local_experts
        )

    _run_on_ranks(world_size, worker)


def test_persistent_failure_raises_transfer_error_then_next_cycle_self_heals(
    monkeypatch,
):
    """When both initial attempt and post-rebuild retry fail, all ranks raise
    EplbTransferError and mark _needs_rebuild; once transport recovers, the
    next cycle automatically rebuilds and succeeds."""
    world_size = 2
    num_local_experts = 2
    cluster = FakeCpuGroupCluster(world_size)
    fabric = FakeNixlFabric()
    # Gen 0 (initial) and Gen 1 (retry during outage) both fail; Gen 2 recovers.
    fabric.fail_transfer_ranks_by_gen[0] = {0, 1}
    fabric.fail_transfer_ranks_by_gen[1] = {1}
    _patch_distributed_and_nixl(monkeypatch, cluster, fabric)

    old_indices = np.array([[0, 1, 2, 3]], dtype=np.int64)
    new_indices = np.array([[2, 3, 0, 1]], dtype=np.int64)

    def worker(rank: int):
        weights, buf = _make_rank_weights(1, num_local_experts, 8, old_indices, rank)
        orig_weights = weights[0][0].clone()
        comm = NixlEplbCommunicator(cluster.groups[rank], weights, buf)

        # Cycle 1 fails even after rebuild.
        with pytest.raises(EplbTransferError):
            move_to_buffer(
                num_local_experts=num_local_experts,
                old_indices=old_indices[0],
                new_indices=new_indices[0],
                expert_weights=weights[0],
                expert_weights_buffers=buf,
                stream=None,
                ep_rank=rank,
                communicator=comm,
                layer_idx=0,
            )
        assert comm._needs_rebuild is True
        assert not comm._xfer_entries
        assert not comm._pending_recvs
        torch.testing.assert_close(weights[0][0], orig_weights)

        # Cycle 2: transport is healthy again; communicator self-heals on execute().
        meta = move_to_buffer(
            num_local_experts=num_local_experts,
            old_indices=old_indices[0],
            new_indices=new_indices[0],
            expert_weights=weights[0],
            expert_weights_buffers=buf,
            stream=None,
            ep_rank=rank,
            communicator=comm,
            layer_idx=0,
        )
        move_from_buffer(
            expert_weights=weights[0],
            expert_weights_buffers=buf,
            transfer_metadata=meta,
            new_indices=new_indices[0],
            ep_rank=rank,
        )
        assert comm._needs_rebuild is False
        _assert_layer_weights_match(
            weights[0], 0, new_indices[0], rank, num_local_experts
        )

    _run_on_ranks(world_size, worker)


@pytest.mark.parametrize("failure_phase", ["local_init", "add_remote"])
def test_rebuild_failure_on_single_rank_does_not_deadlock(
    monkeypatch, failure_phase: str
):
    """If rebuilding the NIXL agent fails on only rank 1 (either during local
    agent creation or during add_remote_agent), both ranks still complete the
    collectives cleanly, raise EplbTransferError, and recover on the next cycle."""
    world_size = 2
    num_local_experts = 2
    cluster = FakeCpuGroupCluster(world_size)
    fabric = FakeNixlFabric()
    fabric.fail_transfer_ranks_by_gen[0] = {0}
    if failure_phase == "local_init":
        fabric.fail_create_by_gen_rank.add((1, 1))
    else:
        fabric.fail_add_remote_by_gen_rank.add((1, 1))
    _patch_distributed_and_nixl(monkeypatch, cluster, fabric)

    old_indices = np.array([[0, 1, 2, 3]], dtype=np.int64)
    new_indices = np.array([[2, 3, 0, 1]], dtype=np.int64)

    def worker(rank: int):
        weights, buf = _make_rank_weights(1, num_local_experts, 8, old_indices, rank)
        comm = NixlEplbCommunicator(cluster.groups[rank], weights, buf)

        with pytest.raises(EplbTransferError):
            move_to_buffer(
                num_local_experts=num_local_experts,
                old_indices=old_indices[0],
                new_indices=new_indices[0],
                expert_weights=weights[0],
                expert_weights_buffers=buf,
                stream=None,
                ep_rank=rank,
                communicator=comm,
                layer_idx=0,
            )
        assert comm._needs_rebuild is True
        assert comm._nixl_wrapper is None

        # Next cycle succeeds on both ranks.
        meta = move_to_buffer(
            num_local_experts=num_local_experts,
            old_indices=old_indices[0],
            new_indices=new_indices[0],
            expert_weights=weights[0],
            expert_weights_buffers=buf,
            stream=None,
            ep_rank=rank,
            communicator=comm,
            layer_idx=0,
        )
        move_from_buffer(
            expert_weights=weights[0],
            expert_weights_buffers=buf,
            transfer_metadata=meta,
            new_indices=new_indices[0],
            ep_rank=rank,
        )
        assert comm._needs_rebuild is False
        _assert_layer_weights_match(
            weights[0], 0, new_indices[0], rank, num_local_experts
        )

    _run_on_ranks(world_size, worker)


def test_migration_batching_recovers_mid_layer(monkeypatch):
    """With migration batching enabled, a disconnect on a batch rebuilds and
    retries without losing experts transferred by earlier batches."""
    world_size = 2
    num_local_experts = 2
    cluster = FakeCpuGroupCluster(world_size)
    fabric = FakeNixlFabric()
    fabric.fail_transfer_ranks_by_gen[0] = {0, 1}
    _patch_distributed_and_nixl(monkeypatch, cluster, fabric)

    old_indices = np.array([[0, 1, 2, 3]], dtype=np.int64)
    new_indices = np.array([[2, 3, 0, 1]], dtype=np.int64)

    def worker(rank: int):
        weights, buf = _make_rank_weights(1, num_local_experts, 8, old_indices, rank)
        comm = NixlEplbCommunicator(cluster.groups[rank], weights, buf)
        meta = move_to_buffer(
            num_local_experts=num_local_experts,
            old_indices=old_indices[0],
            new_indices=new_indices[0],
            expert_weights=weights[0],
            expert_weights_buffers=buf,
            stream=None,
            ep_rank=rank,
            communicator=comm,
            layer_idx=0,
            enable_migration_batching=True,
        )
        move_from_buffer(
            expert_weights=weights[0],
            expert_weights_buffers=buf,
            transfer_metadata=meta,
            new_indices=new_indices[0],
            ep_rank=rank,
        )
        _assert_layer_weights_match(
            weights[0], 0, new_indices[0], rank, num_local_experts
        )

    _run_on_ranks(world_size, worker)


class _DummyStream:
    def synchronize(self) -> None:
        pass


class _FakeCpuGpuEvent:
    def __init__(self) -> None:
        self._recorded = threading.Event()

    def wait(self, stream: Any = None) -> None:
        self._recorded.wait(timeout=10.0)
        self._recorded.clear()

    def record(self, stream: Any = None) -> None:
        assert not self._recorded.is_set()
        self._recorded.set()


class _StubModel:
    def __init__(self, weights: list[list[torch.Tensor]], num_logical: int) -> None:
        self.expert_weights = weights
        self.num_moe_layers = len(weights)
        self.num_logical_experts = num_logical
        self.num_routed_experts = num_logical
        self.num_physical_experts = weights[0][0].shape[0] * 2
        self.num_redundant_experts = self.num_physical_experts - num_logical
        self.num_expert_groups = 1
        self.moe_layers: list[Any] = []


class _FakeCoordinator:
    def __init__(self, cluster: FakeCpuGroupCluster, rank: int) -> None:
        self._cluster = cluster
        self.world_size = cluster.world_size
        self.rank_in_group = rank
        self.cpu_group = cluster.groups[rank]
        self.device_group = cluster.groups[rank]

    def cpu_all_reduce_(self, tensor: torch.Tensor) -> torch.Tensor:
        self._cluster.all_reduce(tensor, self.rank_in_group)
        return tensor


def _make_eplb_state_for_rank(
    coordinator: _FakeCoordinator,
    comm: Any,
    old_indices: torch.Tensor,
    weights: list[list[torch.Tensor]],
    buf: list[torch.Tensor],
    *,
    is_async: bool,
) -> tuple[EplbState, EplbModelState]:
    parallel_config = SimpleNamespace(
        enable_eplb=True,
        enable_elastic_ep=False,
        enable_fault_tolerance=False,
        num_ubatches=0,
        eplb_config=SimpleNamespace(
            use_async=is_async,
            window_size=2,
            step_interval=10,
            policy="default",
            communicator="nixl",
            log_balancedness=False,
            log_balancedness_interval=100,
            migration_batching_enabled=False,
        ),
    )
    state = EplbState(parallel_config=parallel_config, device=torch.device("cpu"))
    state.is_async = is_async
    state.expert_load_window_size = 2
    state.expert_rearrangement_step_interval = 10

    num_layers, num_phys = old_indices.shape
    num_logical = num_phys
    logical_to_phys, replica_count = eplb_state_mod.compute_logical_maps(
        old_indices, num_logical
    )
    ms = EplbModelState(
        physical_to_logical_map=old_indices.clone(),
        physical_to_logical_map_buffer=old_indices.clone(),
        logical_to_physical_map=logical_to_phys.clone(),
        logical_replica_count=replica_count.clone(),
        expert_load_pass=torch.zeros((num_layers, num_phys), dtype=torch.int32),
        expert_load_pass_buffer=torch.zeros((num_layers, num_phys), dtype=torch.int32),
        expert_load_window=torch.zeros((2, num_layers, num_phys), dtype=torch.int32),
        last_expert_load=torch.ones((num_layers, num_logical), dtype=torch.int64),
        model_name="test-moe",
        model=_StubModel(weights, num_logical),
        expert_buffer=buf,
        rebalanced=False,
        eplb_stats=None,
        device_index=None,
        communicator=comm,
    )
    state.model_states["test"] = ms
    return state, ms


def test_async_eplb_aborts_gracefully_mid_cycle_and_resumes(monkeypatch):
    """When layer 0 commits and layer 1 hits persistent EplbTransferError in
    async EPLB, the worker thread stays alive, layer 0 keeps its new placement,
    layer 1 keeps its old placement, main threads clear rebalanced in lockstep,
    and the next rebalance cycle succeeds."""
    world_size = 2
    num_layers = 2
    num_local_experts = 2
    ep_cluster = FakeCpuGroupCluster(world_size)
    eplb_cluster = FakeCpuGroupCluster(world_size)

    old_indices = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.int64)
    new_indices = torch.tensor([[2, 3, 0, 1], [3, 2, 1, 0]], dtype=torch.int64)

    class _AbortLayer1OnceComm:
        def __init__(self, rank: int, all_weights: list[list[list[torch.Tensor]]]):
            self._rank = rank
            self._all_weights = all_weights
            self._layer_idx = 0
            self._recvs: list[tuple[list[torch.Tensor], int, int]] = []
            self._old_indices: np.ndarray | None = None
            self.fail_layer1 = True

        def set_stream(self, stream: Any) -> None:
            pass

        def set_transfer_context(
            self, old_idx: np.ndarray, layer_idx: int, recv_rows: Any = None
        ) -> None:
            self._old_indices = old_idx
            self._layer_idx = layer_idx
            self._recvs.clear()

        def add_send(self, tensors: Any, dst_rank: int, expert_id: int) -> None:
            pass

        def add_recv(
            self, tensors: list[torch.Tensor], src_rank: int, expert_id: int
        ) -> None:
            self._recvs.append((tensors, src_rank, expert_id))

        @property
        def needs_recv_rows(self) -> bool:
            return False

        def execute(self) -> None:
            eplb_cluster.all_reduce(torch.zeros(1, dtype=torch.int32), self._rank)
            if self._layer_idx == 1 and self.fail_layer1:
                raise EplbTransferError("simulated persistent disconnect at layer 1")
            assert self._old_indices is not None
            n = num_local_experts
            for dst_tensors, src_rank, expert_id in self._recvs:
                src_slice = self._old_indices[src_rank * n : (src_rank + 1) * n]
                src_row = int(np.where(src_slice == expert_id)[0][0])
                src_w = self._all_weights[src_rank][self._layer_idx][0][src_row]
                dst_tensors[0].copy_(src_w)
            eplb_cluster.all_reduce(torch.zeros(1, dtype=torch.int32), self._rank)

    all_weights: list[list[list[torch.Tensor]]] = []
    all_bufs: list[list[torch.Tensor]] = []
    for r in range(world_size):
        w, b = _make_rank_weights(
            num_layers, num_local_experts, 8, old_indices.numpy(), r
        )
        all_weights.append(w)
        all_bufs.append(b)

    coordinators_ep = [_FakeCoordinator(ep_cluster, r) for r in range(world_size)]
    coordinators_eplb = [_FakeCoordinator(eplb_cluster, r) for r in range(world_size)]

    tls = threading.local()

    monkeypatch.setattr(eplb_state_mod, "PIN_MEMORY", False)
    monkeypatch.setattr(eplb_state_mod, "get_ep_group", lambda: tls.ep_coord)
    monkeypatch.setattr(async_worker_mod, "get_eplb_group", lambda: tls.eplb_coord)
    monkeypatch.setattr(async_worker_mod, "CpuGpuEvent", _FakeCpuGpuEvent)
    monkeypatch.setattr(async_worker_mod, "device_stream", lambda stream: _NoopCtx())
    monkeypatch.setattr(
        async_worker_mod,
        "run_rebalance_experts",
        lambda model_state, state, phys_cpu, stream: new_indices.clone(),
    )

    def _all_reduce(
        tensor: torch.Tensor, group: _FakeRankGroup, async_op: bool = False
    ) -> _FakeWork | None:
        work = group._cluster.all_reduce(tensor, group.rank())
        return work if async_op else None

    monkeypatch.setattr(torch.distributed, "all_reduce", _all_reduce)

    def run_rank(rank: int):
        tls.ep_coord = coordinators_ep[rank]
        tls.eplb_coord = coordinators_eplb[rank]
        comm = _AbortLayer1OnceComm(rank, all_weights)
        state, ms = _make_eplb_state_for_rank(
            coordinators_ep[rank],
            comm,
            old_indices,
            all_weights[rank],
            all_bufs[rank],
            is_async=True,
        )
        state.rearrange_event = _FakeCpuGpuEvent()

        # Run _transfer_cycle on a background thread mimicking async_worker.
        stop_bg = threading.Event()
        bg_errors: list[Exception] = []

        def bg_loop() -> None:
            tls.ep_coord = coordinators_ep[rank]
            tls.eplb_coord = coordinators_eplb[rank]
            stream = _DummyStream()
            for _ in range(2):
                try:
                    state.rearrange_event.wait(stream=stream)
                    async_worker_mod._transfer_cycle(state, stream, is_profile=False)
                except Exception as exc:
                    state.async_worker_error = exc
                    bg_errors.append(exc)
                    break
            stop_bg.set()

        t = threading.Thread(target=bg_loop, daemon=True)
        t.start()

        # Cycle 1: layer 0 succeeds, layer 1 aborts via EplbTransferError.
        ms.rebalance_aborted = False
        ms.rebalanced = True
        state.expert_rearrangement_step = 99
        state.rearrange_event.record()

        deadline = time.monotonic() + 10.0
        while ms.rebalanced:
            assert time.monotonic() < deadline
            if state._all_ranks_result_ready(ms):
                eplb_state_mod._move_to_workspace(ms, ep_rank=rank)
            else:
                time.sleep(0.002)

        assert state.async_worker_error is None
        assert not bg_errors
        assert ms.rebalance_aborted is False
        assert state.expert_rearrangement_step == 0
        # Layer 0 committed new placement; layer 1 preserved old placement.
        torch.testing.assert_close(ms.physical_to_logical_map[0], new_indices[0])
        torch.testing.assert_close(ms.physical_to_logical_map[1], old_indices[1])
        _assert_layer_weights_match(
            all_weights[rank][0], 0, new_indices[0].numpy(), rank, num_local_experts
        )
        _assert_layer_weights_match(
            all_weights[rank][1], 1, old_indices[1].numpy(), rank, num_local_experts
        )

        # Cycle 2: transport recovers; layer 1 now completes cleanly.
        comm.fail_layer1 = False
        ms.rebalance_aborted = False
        ms.rebalanced = True
        state.rearrange_event.record()

        deadline = time.monotonic() + 10.0
        while ms.rebalanced:
            assert time.monotonic() < deadline
            if state._all_ranks_result_ready(ms):
                eplb_state_mod._move_to_workspace(ms, ep_rank=rank)
            else:
                time.sleep(0.002)

        t.join(timeout=10.0)
        assert stop_bg.is_set()
        assert state.async_worker_error is None
        torch.testing.assert_close(ms.physical_to_logical_map, new_indices)
        _assert_layer_weights_match(
            all_weights[rank][1], 1, new_indices[1].numpy(), rank, num_local_experts
        )

    _run_on_ranks(world_size, run_rank)


def test_drain_async_exits_cleanly_on_rebalance_abort(monkeypatch):
    """drain_async() must not spin forever if the in-flight async cycle aborts."""
    world_size = 2
    ep_cluster = FakeCpuGroupCluster(world_size)
    old_indices = torch.tensor([[0, 1, 2, 3]], dtype=torch.int64)
    coordinators = [_FakeCoordinator(ep_cluster, r) for r in range(world_size)]
    tls = threading.local()
    monkeypatch.setattr(eplb_state_mod, "get_ep_group", lambda: tls.ep_coord)

    def run_rank(rank: int):
        tls.ep_coord = coordinators[rank]
        w, b = _make_rank_weights(1, 2, 4, old_indices.numpy(), rank)
        state, ms = _make_eplb_state_for_rank(
            coordinators[rank], None, old_indices, w, b, is_async=True
        )
        ms.rebalanced = True

        def mark_aborted() -> None:
            time.sleep(0.01 * (rank + 1))
            ms.rebalance_aborted = True

        t = threading.Thread(target=mark_aborted, daemon=True)
        t.start()
        state.drain_async()
        t.join(timeout=5.0)
        assert ms.rebalanced is False
        assert ms.rebalance_aborted is False

    _run_on_ranks(world_size, run_rank)


def test_non_recoverable_async_error_still_fails_loudly(monkeypatch):
    """Unexpected non-EplbTransferError exceptions in async_worker must still
    propagate to _all_ranks_result_ready instead of being silently swallowed."""
    ep_cluster = FakeCpuGroupCluster(1)
    coord = _FakeCoordinator(ep_cluster, 0)
    monkeypatch.setattr(eplb_state_mod, "get_ep_group", lambda: coord)
    old_indices = torch.tensor([[0, 1]], dtype=torch.int64)
    w = [[torch.zeros(2, 4)]]
    b = [torch.zeros(2, 4)]
    state, ms = _make_eplb_state_for_rank(coord, None, old_indices, w, b, is_async=True)
    ms.rebalanced = True
    state.async_worker_error = ValueError("unexpected bug")

    with pytest.raises(RuntimeError, match="Async EPLB worker failed"):
        state._all_ranks_result_ready(ms)


def test_sync_eplb_rearrange_commits_completed_layers_on_abort(monkeypatch):
    """In sync mode, if layer 0 moves and layer 1 raises EplbTransferError,
    layer 0's maps are committed to stay consistent with moved weights while
    layer 1's weights and maps stay untouched. Elastic EP (rank_mapping) still
    raises."""
    world_size = 2
    num_layers = 2
    num_local_experts = 2
    ep_cluster = FakeCpuGroupCluster(world_size)
    old_indices = torch.tensor([[0, 1, 2, 3], [0, 1, 2, 3]], dtype=torch.int64)
    new_indices = torch.tensor([[2, 3, 0, 1], [3, 2, 1, 0]], dtype=torch.int64)

    all_weights: list[list[list[torch.Tensor]]] = []
    all_bufs: list[list[torch.Tensor]] = []
    for r in range(world_size):
        w, b = _make_rank_weights(
            num_layers, num_local_experts, 8, old_indices.numpy(), r
        )
        all_weights.append(w)
        all_bufs.append(b)

    class _SyncFailLayer1Comm:
        def __init__(self, rank: int):
            self._rank = rank
            self._layer_idx = 0
            self._old_indices: np.ndarray | None = None
            self._recvs: list[tuple[list[torch.Tensor], int, int]] = []

        @property
        def needs_recv_rows(self) -> bool:
            return False

        def set_transfer_context(
            self, old_idx: np.ndarray, layer_idx: int, recv_rows: Any = None
        ) -> None:
            self._old_indices = old_idx
            self._layer_idx = layer_idx
            self._recvs.clear()

        def add_send(self, tensors: Any, dst_rank: int, expert_id: int) -> None:
            pass

        def add_recv(
            self, tensors: list[torch.Tensor], src_rank: int, expert_id: int
        ) -> None:
            self._recvs.append((tensors, src_rank, expert_id))

        def execute(self) -> None:
            ep_cluster.all_reduce(torch.zeros(1, dtype=torch.int32), self._rank)
            if self._layer_idx == 1:
                raise EplbTransferError("sync disconnect at layer 1")
            assert self._old_indices is not None
            n = num_local_experts
            for dst_tensors, src_rank, expert_id in self._recvs:
                src_slice = self._old_indices[src_rank * n : (src_rank + 1) * n]
                src_row = int(np.where(src_slice == expert_id)[0][0])
                src_w = all_weights[src_rank][self._layer_idx][0][src_row]
                dst_tensors[0].copy_(src_w)
            ep_cluster.all_reduce(torch.zeros(1, dtype=torch.int32), self._rank)

    coordinators = [_FakeCoordinator(ep_cluster, r) for r in range(world_size)]
    tls = threading.local()

    class _FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            pass

        def record(self) -> None:
            pass

        def synchronize(self) -> None:
            pass

        def elapsed_time(self, other: Any) -> float:
            return 0.0

    monkeypatch.setattr(eplb_state_mod, "PIN_MEMORY", False)
    monkeypatch.setattr(eplb_state_mod, "get_ep_group", lambda: tls.ep_coord)
    monkeypatch.setattr(eplb_state_mod, "get_node_count", lambda: 1)
    monkeypatch.setattr(eplb_state_mod, "all_reduce", lambda t, group: None)
    monkeypatch.setattr(eplb_state_mod.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(torch, "Event", _FakeEvent)

    def run_rank(rank: int):
        tls.ep_coord = coordinators[rank]
        comm = _SyncFailLayer1Comm(rank)
        state, ms = _make_eplb_state_for_rank(
            coordinators[rank],
            comm,
            old_indices,
            all_weights[rank],
            all_bufs[rank],
            is_async=False,
        )
        state.policy = SimpleNamespace(
            rebalance_experts=lambda *args, **kwargs: new_indices.clone()
        )

        # Normal periodic sync rearrange aborts gracefully at layer 1.
        state.rearrange(is_profile=False)
        torch.testing.assert_close(ms.physical_to_logical_map[0], new_indices[0])
        torch.testing.assert_close(ms.physical_to_logical_map[1], old_indices[1])
        _assert_layer_weights_match(
            all_weights[rank][0], 0, new_indices[0].numpy(), rank, num_local_experts
        )
        _assert_layer_weights_match(
            all_weights[rank][1], 1, old_indices[1].numpy(), rank, num_local_experts
        )

        # Direct rearrange_expert_weights_inplace attaches completed_layers=1.
        with pytest.raises(EplbTransferError) as exc_info:
            rearrange_expert_weights_inplace(
                old_indices,
                new_indices,
                all_weights[rank],
                all_bufs[rank],
                coordinators[rank].device_group,
                comm,
            )
        assert exc_info.value.completed_layers == 1

    _run_on_ranks(world_size, run_rank)


def test_wait_timeout_triggers_rebuild_and_recovers(monkeypatch):
    """A stuck transfer (forever PROC) times out before the barrier deadline,
    triggers collective rebuild, and succeeds on retry."""
    world_size = 2
    num_local_experts = 2
    cluster = FakeCpuGroupCluster(world_size)
    fabric = FakeNixlFabric()
    # Gen 0 on rank 1 stays PROC indefinitely; Gen 1 completes immediately.
    fabric.proc_polls_before_settle[(0, 1)] = 10**9
    _patch_distributed_and_nixl(monkeypatch, cluster, fabric)
    monkeypatch.setattr(NixlEplbCommunicator, "_XFER_WAIT_TIMEOUT_S", 0.02)

    old_indices = np.array([[0, 1, 2, 3]], dtype=np.int64)
    new_indices = np.array([[2, 3, 0, 1]], dtype=np.int64)

    def worker(rank: int):
        weights, buf = _make_rank_weights(1, num_local_experts, 8, old_indices, rank)
        comm = NixlEplbCommunicator(cluster.groups[rank], weights, buf)
        meta = move_to_buffer(
            num_local_experts=num_local_experts,
            old_indices=old_indices[0],
            new_indices=new_indices[0],
            expert_weights=weights[0],
            expert_weights_buffers=buf,
            stream=None,
            ep_rank=rank,
            communicator=comm,
            layer_idx=0,
        )
        move_from_buffer(
            expert_weights=weights[0],
            expert_weights_buffers=buf,
            transfer_metadata=meta,
            new_indices=new_indices[0],
            ep_rank=rank,
        )
        _assert_layer_weights_match(
            weights[0], 0, new_indices[0], rank, num_local_experts
        )

    _run_on_ranks(world_size, worker)


def test_sync_eplb_reraises_transfer_error_for_elastic_ep(monkeypatch):
    """Elastic EP scale rearrangements (rank_mapping is not None) must not
    silently swallow EplbTransferError."""
    ep_cluster = FakeCpuGroupCluster(1)
    coord = _FakeCoordinator(ep_cluster, 0)
    old_indices = torch.tensor([[0, 1]], dtype=torch.int64)
    w = [[torch.zeros(2, 4)]]
    b = [torch.zeros(2, 4)]
    state, _ = _make_eplb_state_for_rank(coord, None, old_indices, w, b, is_async=False)
    state.policy = SimpleNamespace(
        rebalance_experts=lambda *args, **kwargs: old_indices.clone()
    )

    class _FakeEvent:
        def __init__(self, enable_timing: bool = False) -> None:
            pass

        def record(self) -> None:
            pass

        def synchronize(self) -> None:
            pass

        def elapsed_time(self, other: Any) -> float:
            return 0.0

    monkeypatch.setattr(eplb_state_mod, "PIN_MEMORY", False)
    monkeypatch.setattr(eplb_state_mod, "get_ep_group", lambda: coord)
    monkeypatch.setattr(eplb_state_mod, "get_node_count", lambda: 1)
    monkeypatch.setattr(eplb_state_mod, "all_reduce", lambda t, group: None)
    monkeypatch.setattr(eplb_state_mod.current_platform, "is_rocm", lambda: False)
    monkeypatch.setattr(torch, "Event", _FakeEvent)

    def _raise_transfer_error(*args, **kwargs):
        raise EplbTransferError("elastic scale failure", completed_layers=0)

    monkeypatch.setattr(
        eplb_state_mod, "rearrange_expert_weights_inplace", _raise_transfer_error
    )

    # Scale-up path (len(rank_mapping) != ep_group.size()) still propagates.
    with pytest.raises(EplbTransferError, match="elastic scale failure"):
        state.rearrange(is_profile=False, rank_mapping={0: 0, 1: 1})


class _NoopCtx:
    def __enter__(self) -> None:
        return None

    def __exit__(self, *args: Any) -> bool:
        return False
