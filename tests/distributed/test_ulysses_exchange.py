# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the Ulysses head <-> token exchange of sparse-MLA prefill."""

import multiprocess as mp
import pytest
import torch
import torch.distributed as dist

from vllm.utils.network_utils import get_open_port
from vllm.utils.system_utils import update_environment_variables
from vllm.v1.attention.ops.ulysses import UlyssesSplit, UlyssesWorkspace

mp.set_start_method("spawn", force=True)


@pytest.mark.parametrize("world_size", [2, 4, 8])
@pytest.mark.parametrize("num_tokens", [0, 1, 3, 8, 9, 8191, 8192, 8193])
def test_split_covers_tokens_in_order(world_size: int, num_tokens: int):
    split = UlyssesSplit(num_tokens, world_size)
    ranges = [split.range(rank) for rank in range(world_size)]
    assert ranges[0][0] == 0 and ranges[-1][1] == num_tokens
    for (_, hi), (lo, _) in zip(ranges, ranges[1:]):
        assert hi == lo
    rows = [split.rows(rank) for rank in range(world_size)]
    assert max(rows) - min(rows) <= 1
    assert max(rows) == split.max_rows
    assert rows == sorted(rows, reverse=True)


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


def _full(
    n: int, num_heads: int, dim: int, dtype: torch.dtype, seed: int, device
) -> torch.Tensor:
    # Identical on every rank: the whole [n, num_heads, dim] tensor.
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    return torch.randn(n, num_heads, dim, generator=generator, device=device).to(dtype)


def _attend(q: torch.Tensor, out_dim: int, layer: int) -> torch.Tensor:
    # Stand-in for the attention kernel: reads every q row the owner holds.
    return (q[..., :out_dim].float() * 2 + layer).to(q.dtype)


def _distributed_run(fn, world_size: int) -> None:
    port = str(get_open_port())
    processes: list[mp.Process] = []
    for rank in range(world_size):
        env = {
            "RANK": str(rank),
            "LOCAL_RANK": str(rank),
            "WORLD_SIZE": str(world_size),
            "LOCAL_WORLD_SIZE": str(world_size),
            "MASTER_ADDR": "localhost",
            "MASTER_PORT": port,
        }
        process = mp.Process(target=fn, args=(env,))
        processes.append(process)
        process.start()
    for process in processes:
        process.join(timeout=300)
    for process in processes:
        if process.is_alive():
            process.kill()
            process.join()
        assert process.exitcode == 0


def _exchange_worker(env: dict[str, str]) -> None:
    update_environment_variables(env)
    local_rank = int(env["LOCAL_RANK"])
    device = torch.device(f"cuda:{local_rank}")
    torch.accelerator.set_device_index(local_rank)
    dist.init_process_group(backend="nccl")
    try:
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        max_num_tokens = 67
        # (heads per rank, q dim, output dim, dtype): DeepSeek-V4 sparse prefill
        # and rows that are not a multiple of the copy block.
        cases = (
            (8, 512, 512, torch.bfloat16),
            (3, 96, 80, torch.float16),
            (4, 64, 32, torch.float8_e4m3fn),
        )
        for case, (heads_per_rank, q_dim, out_dim, dtype) in enumerate(cases):
            ws = UlyssesWorkspace(
                dist.group.WORLD,
                device,
                max_num_tokens,
                heads_per_rank,
                q_dim,
                out_dim,
                dtype,
                dtype,
            )
            ws.self_test()
            num_heads = world_size * heads_per_rank
            heads = slice(rank * heads_per_rank, (rank + 1) * heads_per_rank)
            # Back-to-back exchanges on one stream with no host synchronization
            # in between, as consecutive layers issue them.
            token_counts = (0, 1, world_size - 1, world_size, 37, max_num_tokens, 5)
            outputs = []
            for layer, n in enumerate(token_counts):
                split = ws.split(n)
                q_full = _full(n, num_heads, q_dim, dtype, 1000 * case + layer, device)
                # Strided rows: this rank's heads are a view of the full tensor.
                ws.push_q(q_full[:, heads], split)
                ws.wait_q()
                lo, hi = split.range(rank)
                ws.owned_out(split).copy_(_attend(ws.owned_q(split), out_dim, layer))
                out = torch.empty(
                    n, heads_per_rank, out_dim, dtype=dtype, device=device
                )
                ws.pull_out(out, split)
                outputs.append((layer, n, q_full, out))
            torch.accelerator.synchronize()
            for layer, n, q_full, out in outputs:
                expected = _attend(q_full, out_dim, layer)[:, heads]
                assert _same(out, expected), (case, layer, n, rank)

            # The exchange can be captured into a CUDA graph and replayed.
            n = 37
            split = ws.split(n)
            static_q = torch.zeros(n, heads_per_rank, q_dim, dtype=dtype, device=device)
            static_out = torch.zeros(
                n, heads_per_rank, out_dim, dtype=dtype, device=device
            )
            stream = torch.cuda.Stream(device)
            stream.wait_stream(torch.cuda.current_stream(device))
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.stream(stream), torch.cuda.graph(graph, stream=stream):
                ws.push_q(static_q, split)
                ws.wait_q()
                ws.owned_out(split).copy_(_attend(ws.owned_q(split), out_dim, 0))
                ws.pull_out(static_out, split)
            torch.accelerator.synchronize()
            dist.barrier()
            for replay in range(3):
                q_full = _full(
                    n, num_heads, q_dim, dtype, 5000 + 10 * case + replay, device
                )
                static_q.copy_(q_full[:, heads])
                torch.accelerator.synchronize()
                dist.barrier()
                graph.replay()
                torch.accelerator.synchronize()
                expected = _attend(q_full, out_dim, 0)[:, heads]
                assert _same(static_out, expected), (case, "graph", replay, rank)
            dist.barrier()
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [2, 4])
def test_ulysses_exchange(world_size: int):
    if torch.cuda.device_count() < world_size:
        pytest.skip(f"Need at least {world_size} GPUs")
    _distributed_run(_exchange_worker, world_size)
