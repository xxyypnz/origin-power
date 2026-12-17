# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Multi-process correctness, fallback, timeout, and leak tests for ShmCpuAllReduce."""

from __future__ import annotations

import glob
import multiprocessing as mp
import os
import socket
import time
from datetime import timedelta

import pytest
import torch

from vllm.config.parallel import ParallelConfig
from vllm.distributed.shm_all_reduce import (
    MAX_PAYLOAD_BYTES,
    get_shm_all_reduce,
    maybe_register_shm_all_reduce,
    unregister_shm_all_reduce,
)
from vllm.distributed.utils import (
    cpu_all_reduce_,
    stateless_destroy_torch_distributed_process_group,
    stateless_init_torch_distributed_process_group,
)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _worker_shm_correctness(rank: int, world_size: int, port: int, iters: int, q):
    group, store = stateless_init_torch_distributed_process_group(
        host="127.0.0.1",
        port=port,
        rank=rank,
        world_size=world_size,
        backend="gloo",
        group_name="test_shm_ar",
        return_store=True,
    )
    try:
        comm = maybe_register_shm_all_reduce(
            group,
            store=store,
            store_key="test_shm_key",
            name=f"test_{world_size}",
        )
        assert comm is not None, "Expected ShmCpuAllReduce to activate on local /dev/shm"
        assert get_shm_all_reduce(group) is comm

        # Verify all supported dtypes & shapes match exact analytical sum.
        for dtype in (torch.int32, torch.int64, torch.float32, torch.float64):
            t = torch.arange(16, dtype=dtype) + (rank + 1) * 10
            expected = sum(
                torch.arange(16, dtype=dtype) + (r + 1) * 10 for r in range(world_size)
            )
            cpu_all_reduce_(t, group, timeout=timedelta(seconds=10))
            assert torch.equal(t, expected), f"Mismatch for {dtype}: {t} != {expected}"

        # Oversized payload (> MAX_PAYLOAD_BYTES) transparently falls back to Gloo.
        big = torch.full(
            (MAX_PAYLOAD_BYTES // 4 + 32,), rank + 1, dtype=torch.int32, device="cpu"
        )
        cpu_all_reduce_(big, group, timeout=timedelta(seconds=10))
        expected_sum = world_size * (world_size + 1) // 2
        assert int(big[0].item()) == expected_sum and int(big[-1].item()) == expected_sum

        # High-frequency back-to-back stress test (proves 2-slot ping-pong zero-ABA).
        t0 = time.perf_counter()
        for step in range(iters):
            buf = torch.zeros(8, world_size, dtype=torch.int32)
            for row in range(8):
                buf[row, rank] = step * 100 + rank * 7 + row
            cpu_all_reduce_(buf, group, timeout=timedelta(seconds=10))
            for r in range(world_size):
                for row in range(8):
                    exp = step * 100 + r * 7 + row
                    if int(buf[row, r].item()) != exp:
                        raise AssertionError(
                            f"step={step} rank={rank} buf[{row},{r}]={buf[row,r]} != {exp}"
                        )
        dt_us = (time.perf_counter() - t0) * 1e6 / iters

        # Test sync_dp_handoff_replay_gate 6-int quorum logic over SHM.
        pc = ParallelConfig(data_parallel_size=world_size, data_parallel_rank=rank)
        # Case A: 0 ready -> False
        assert not pc.sync_dp_handoff_replay_gate(
            group,
            has_running_decode=True,
            wait_expired=False,
            cap_full=False,
            has_ready_window=False,
            hard_wait_expired=False,
            has_inflight_nixl_only=False,
        )
        # Case B: idle + 1 ready -> True (0 extra TTFT)
        assert pc.sync_dp_handoff_replay_gate(
            group,
            has_running_decode=False,
            wait_expired=False,
            cap_full=False,
            has_ready_window=(rank == 0),
            hard_wait_expired=False,
            has_inflight_nixl_only=False,
        )
        # Case C: soft_expired on rank 0 ONLY, while rank 1 has inflight NIXL -> HOLD (False)
        if world_size >= 2:
            assert not pc.sync_dp_handoff_replay_gate(
                group,
                has_running_decode=True,
                wait_expired=(rank == 0),
                cap_full=False,
                has_ready_window=(rank == 0),
                hard_wait_expired=False,
                has_inflight_nixl_only=(rank == 1),
            )
            # Case D: soft_expired on rank 0, NO peer inflight NIXL -> OPEN (True)
            assert pc.sync_dp_handoff_replay_gate(
                group,
                has_running_decode=True,
                wait_expired=(rank == 0),
                cap_full=False,
                has_ready_window=(rank == 0),
                hard_wait_expired=False,
                has_inflight_nixl_only=False,
            )
            # Case E: soft_expired on rank 0 + rank 1 also ready (quorum >= 2) -> OPEN (True)
            assert pc.sync_dp_handoff_replay_gate(
                group,
                has_running_decode=True,
                wait_expired=(rank == 0),
                cap_full=False,
                has_ready_window=(rank in (0, 1)),
                hard_wait_expired=False,
                has_inflight_nixl_only=(rank == 2 if world_size > 2 else False),
            )
            # Case F: hard_wait_expired on rank 0 even with peer inflight -> OPEN (True)
            assert pc.sync_dp_handoff_replay_gate(
                group,
                has_running_decode=True,
                wait_expired=(rank == 0),
                cap_full=False,
                has_ready_window=(rank == 0),
                hard_wait_expired=(rank == 0),
                has_inflight_nixl_only=(rank == 1),
            )

        unregister_shm_all_reduce(group)
        assert get_shm_all_reduce(group) is None
        q.put((rank, "ok", dt_us))
    except BaseException as exc:
        q.put((rank, f"err: {exc!r}", 0.0))
        raise
    finally:
        stateless_destroy_torch_distributed_process_group(group)


@pytest.mark.skipif(not os.path.isdir("/dev/shm"), reason="/dev/shm unavailable")
@pytest.mark.parametrize("world_size", [2, 4])
def test_shm_cpu_all_reduce_multiprocess(world_size: int):
    before_files = set(glob.glob("/dev/shm/vllm_shm_ar_*"))
    port = _free_port()
    ctx = mp.get_context("spawn")
    q = ctx.Queue()
    procs = [
        ctx.Process(
            target=_worker_shm_correctness, args=(r, world_size, port, 500, q)
        )
        for r in range(world_size)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=30)
        assert p.exitcode == 0, f"Worker exited with {p.exitcode}"

    results = [q.get(timeout=5) for _ in range(world_size)]
    for rank, status, _ in results:
        assert status == "ok", f"Rank {rank} failed: {status}"

    after_files = set(glob.glob("/dev/shm/vllm_shm_ar_*"))
    assert after_files == before_files, (
        f"Leaked /dev/shm files: {after_files - before_files}"
    )
