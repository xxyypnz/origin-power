# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DSA indexer logits come from a private CUDA memory pool and at most one
chunk of them is alive at a time, matching the single block the profiling run
reserves (VLLM_SPARSE_INDEXER_MAX_LOGITS_MB). A block freed to the shared
caching allocator gets split while serving, and a later budget-sized chunk
then OOMs with the KV cache filling the rest of the device. The pool serves
only the stream it was reserved on: blocks are reused per stream, and graph
capture warms up on streams of its own."""

import contextlib
import gc
import weakref
from types import SimpleNamespace

import pytest
import torch

import vllm.model_executor.layers.sparse_attn_indexer as sparse_indexer
from vllm.config import CUDAGraphMode
from vllm.v1.attention.backends.mla.indexer import (
    DeepSeekV32IndexerDecodeMetadata,
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerPrefillChunkMetadata,
    DeepseekV32IndexerPrefillMetadata,
)

MiB = 1024 * 1024
MAX_MODEL_LEN = 256
BLOCK_SIZE = 16
NUM_SMS = 4
TOPK = 8
HEAD_DIM = 8


def test_logits_pool_serves_its_reservation_stream(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The profiling run reserves one block per device on its stream and holds
    it until the first use there; other streams (graph capture warm-up),
    captured graphs, unreserved devices and non-CUDA keep the default
    allocator."""
    pools: list[object] = []
    entered: list[tuple[object, int]] = []
    held_bytes: list[int] = []
    state = SimpleNamespace(stream=7, capturing=False)
    real_empty = torch.empty

    class FakePool:
        def __init__(self) -> None:
            pools.append(self)

    def use_mem_pool(pool, device=None):
        entered.append((pool, device))
        return contextlib.nullcontext()

    def empty(*shape, **kwargs):
        held_bytes.append(shape[0])
        return real_empty(1, dtype=kwargs.get("dtype"))

    monkeypatch.setattr(sparse_indexer, "_LOGITS_POOLS", {})
    monkeypatch.setattr(sparse_indexer.current_platform, "is_cuda", lambda: True)
    monkeypatch.setattr(torch.cuda, "MemPool", FakePool)
    monkeypatch.setattr(torch.cuda, "use_mem_pool", use_mem_pool)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 1)
    monkeypatch.setattr(
        torch.cuda, "is_current_stream_capturing", lambda: state.capturing
    )
    monkeypatch.setattr(
        torch.cuda,
        "current_stream",
        lambda device=None: SimpleNamespace(cuda_stream=state.stream),
    )
    monkeypatch.setattr(torch, "empty", empty)

    cuda1, cuda2 = torch.device("cuda:1"), torch.device("cuda:2")
    for _ in range(3):  # every indexer layer of the profiling run
        assert sparse_indexer._reserve_logits_pool(cuda1, 4 * MiB)
    assert len(pools) == 1
    assert held_bytes == [4 * MiB + sparse_indexer._LOGITS_POOL_SLACK_BYTES]
    assert sparse_indexer._LOGITS_POOLS[1][2] is not None  # held through profiling
    entered.clear()

    state.stream = 9  # a graph capture stream
    with sparse_indexer._logits_pool(cuda1):
        pass
    state.capturing = True
    with sparse_indexer._logits_pool(cuda1):
        pass
    state.stream, state.capturing = 7, False
    for device in (cuda2, torch.device("cpu")):
        with sparse_indexer._logits_pool(device):
            pass
    assert entered == []
    assert sparse_indexer._LOGITS_POOLS[1][2] is not None

    for _ in range(2):  # steps on the reservation stream
        with sparse_indexer._logits_pool(torch.device("cuda")):
            pass
    assert entered == [(pools[0], 1), (pools[0], 1)]
    assert sparse_indexer._LOGITS_POOLS[1][2] is None  # hold released
    assert not sparse_indexer._reserve_logits_pool(torch.device("cpu"), MiB)


def _mixed_batch() -> SimpleNamespace:
    """40 decode requests x 2 rows, then two prefill chunks of 24 rows."""
    torch.manual_seed(0)
    requests, next_n = 40, 2
    num_decode_tokens = requests * next_n
    seq_lens = torch.randint(
        1, MAX_MODEL_LEN + 1, (requests, next_n), dtype=torch.int32
    )
    decode = DeepSeekV32IndexerDecodeMetadata(
        block_table=torch.randint(0, 64, (requests, 4), dtype=torch.int32),
        seq_lens=seq_lens,
        decode_lens=torch.full((requests,), next_n, dtype=torch.int32),
        requires_padding=False,
        schedule_metadata=torch.zeros(NUM_SMS + 1, 2, dtype=torch.int32),
    )
    chunk_rows, kv_len = 24, 48
    chunks = []
    for i in range(2):
        start = num_decode_tokens + i * chunk_rows
        chunks.append(
            DeepseekV32IndexerPrefillChunkMetadata(
                block_table=torch.zeros(1, 4, dtype=torch.int32),
                cu_seqlen_ks=torch.zeros(chunk_rows, dtype=torch.int32),
                cu_seqlen_ke=torch.arange(
                    kv_len - chunk_rows + 1, kv_len + 1, dtype=torch.int32
                ),
                cu_seq_lens=torch.tensor([0, kv_len], dtype=torch.int32),
                token_to_seq=torch.zeros(chunk_rows, dtype=torch.int32),
                total_seq_lens=kv_len,
                max_seqlen_k=kv_len,
                token_start=start,
                token_end=start + chunk_rows,
                num_reqs=1,
                skip_kv_gather=True,
                local_cu_seq_lens=torch.tensor([0, kv_len], dtype=torch.int32),
                local_total_seq_lens=kv_len,
                max_local_total_seq_lens=kv_len,
            )
        )
    rows = num_decode_tokens + 2 * chunk_rows
    return SimpleNamespace(
        rows=rows,
        num_decode_rows=num_decode_tokens,
        metadata=DeepseekV32IndexerMetadata(
            seq_lens=seq_lens[:, -1],
            max_seq_len=MAX_MODEL_LEN,
            slot_mapping=torch.zeros(rows, dtype=torch.int64),
            num_decodes=requests,
            num_decode_tokens=num_decode_tokens,
            num_prefills=2,
            num_prefill_tokens=2 * chunk_rows,
            decode=decode,
            prefill=DeepseekV32IndexerPrefillMetadata(chunks=chunks),
        ),
        q=torch.randn(rows, 4, HEAD_DIM),
        weights=torch.randn(rows, 4),
    )


def test_one_logits_chunk_alive_and_in_pool(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every logits allocation, prefill and eager decode alike, happens inside
    the pool context and after the previous chunk's logits were released:
    prefill chunks no longer pile up, nor carry into the decode rows."""
    case = _mixed_batch()
    alive: list[weakref.ref] = []
    calls: list[str] = []
    in_pool = False

    @contextlib.contextmanager
    def logits_pool(device):
        nonlocal in_pool
        in_pool = True
        try:
            yield
        finally:
            in_pool = False

    def allocate(kind: str, rows: int, cols: int) -> torch.Tensor:
        gc.collect()
        assert in_pool, f"{kind} logits allocated outside the logits pool"
        assert all(ref() is None for ref in alive), (
            f"{kind} logits allocated while an earlier chunk's are alive"
        )
        logits = torch.randn(rows, cols)
        alive.append(weakref.ref(logits))
        calls.append(kind)
        return logits

    def prefill_logits(q, kv, weights, ks, ke, max_seqlen_k, *, logits_dtype):
        return allocate("prefill", q[0].shape[0], max_seqlen_k)

    def decode_logits(
        q,
        kv_cache,
        weights,
        context_lens,
        block_tables,
        schedule,
        max_model_len,
        indices=None,
        *,
        logits_dtype,
    ):
        values, _ = q
        return allocate("decode", values.shape[0] * values.shape[1], max_model_len)

    def top_k_prefill(logits, starts, ends, topk, num_rows, s0, s1, k):
        topk.copy_(logits.topk(k, dim=-1).indices.int())

    workspace = SimpleNamespace(
        get_simultaneous=lambda *specs: [torch.empty(s, dtype=d) for s, d in specs]
    )
    topk_buffer = torch.empty(case.rows, TOPK, dtype=torch.int32)
    with monkeypatch.context() as m:
        m.setattr(sparse_indexer, "_logits_pool", logits_pool)
        m.setattr(sparse_indexer, "fp8_fp4_mqa_logits", prefill_logits)
        m.setattr(sparse_indexer, "fp8_fp4_paged_mqa_logits", decode_logits)
        m.setattr(sparse_indexer, "current_workspace_manager", lambda: workspace)
        m.setattr(sparse_indexer.ops, "top_k_per_row_prefill", top_k_prefill)
        m.setattr(sparse_indexer, "_merge_dcp_topk_global", lambda *a, **k: None)
        m.setattr(sparse_indexer, "get_paged_mqa_logits_metadata", lambda *a, **k: None)
        m.setattr(sparse_indexer, "num_compute_units", lambda *_: NUM_SMS)
        # 1 MiB of 64 KiB rows: 16 decode rows (8 requests) per chunk.
        m.setattr(sparse_indexer, "_decode_logits_row_bytes", lambda *_: 64 * 1024)
        m.setattr(sparse_indexer.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", 1)
        m.setattr(sparse_indexer.current_platform, "is_cuda", lambda: True)
        m.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
        m.setattr(
            sparse_indexer,
            "get_forward_context",
            lambda: SimpleNamespace(
                attn_metadata={"k": case.metadata},
                cudagraph_runtime_mode=CUDAGraphMode.NONE,
            ),
        )
        sparse_indexer.sparse_attn_indexer(
            hidden_states=torch.empty(case.rows, 16),
            k_cache_prefix="k",
            kv_cache=torch.zeros(8, BLOCK_SIZE, HEAD_DIM + 4, dtype=torch.uint8),
            q_quant=case.q,
            q_scale=None,
            k=None,
            weights=case.weights,
            quant_block_size=128,
            scale_fmt=None,
            topk_tokens=TOPK,
            head_dim=HEAD_DIM,
            max_model_len=MAX_MODEL_LEN,
            total_seq_lens=64,
            topk_indices_buffer=topk_buffer,
            skip_k_cache_insert=True,
            use_pcp=False,
            pcp_shard_decode_requests=False,
            dense_mha_metadata_layer_name="",
            topk_backend="torch",
        )
    assert calls == ["prefill"] * 2 + ["decode"] * (case.num_decode_rows // 16)
    assert (topk_buffer >= 0).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_logits_pool_block_survives_fragmentation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The reserved block stays in the pool through empty_cache() and serves
    budget-sized chunks on its stream after the shared allocator is
    fragmented, without reserving more memory; a side stream, like graph
    capture warm-up, keeps the default allocator and adds no block."""
    monkeypatch.setattr(sparse_indexer, "_LOGITS_POOLS", {})
    device = torch.device("cuda", torch.cuda.current_device())
    budget = 64 * MiB
    assert sparse_indexer._reserve_logits_pool(device, budget)
    pool = sparse_indexer._LOGITS_POOLS[device.index][0]

    def pool_bytes() -> int:
        return sum(s["total_size"] for s in pool.snapshot())

    reserved = pool_bytes()
    assert reserved >= budget + sparse_indexer._LOGITS_POOL_SLACK_BYTES
    torch.cuda.empty_cache()
    # Interleave allocations in the shared pool and free every other one.
    held = [torch.empty(8 * MiB, dtype=torch.uint8, device=device) for _ in range(16)]
    del held[::2]
    before = torch.cuda.memory_reserved(device)
    for _ in range(3):
        with sparse_indexer._logits_pool(device):
            # A budget-sized fp32 logits chunk: [rows, 1024] x 4 bytes.
            logits = torch.empty(
                budget // 4096, 1024, dtype=torch.float32, device=device
            )
        del logits
    assert torch.cuda.memory_reserved(device) == before
    assert pool_bytes() == reserved

    side = torch.cuda.Stream(device)
    with torch.cuda.stream(side), sparse_indexer._logits_pool(device):
        other = torch.empty(budget, dtype=torch.uint8, device=device)
    assert pool_bytes() == reserved
    assert torch.cuda.memory_reserved(device) > before
    del other, held
