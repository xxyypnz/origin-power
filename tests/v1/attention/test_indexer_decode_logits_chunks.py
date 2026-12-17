# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Eager DSA indexer decode scores whole-request chunks whose logits fit the
budget the profiling run reserves (VLLM_SPARSE_INDEXER_MAX_LOGITS_MB); at a
1M context the unchunked ``[rows, max_model_len]`` logits outgrow it by GiBs."""

from types import SimpleNamespace

import pytest
import torch

import vllm.model_executor.layers.sparse_attn_indexer as sparse_indexer
from vllm.config import CUDAGraphMode
from vllm.v1.attention.backends.mla.indexer import (
    DeepSeekV32IndexerDecodeMetadata,
    DeepseekV32IndexerMetadata,
)

MiB = 1024 * 1024
MAX_MODEL_LEN = 256
BLOCK_SIZE = 16
NUM_SMS = 4
TOPK = 8
# A 1 MiB budget of 64 KiB rows holds 16 rows per chunk.
ROW_BYTES = 64 * 1024
CHUNK_ROWS = 16


@pytest.mark.parametrize(
    ("batch", "next_n", "row_bytes", "expected"),
    [
        (10, 6, 4 * MiB, 10),  # fits whole
        (768, 1, 4 * MiB, 128),  # flattened decode rows at a 1M context
        (256, 6, 4 * MiB, 16),  # 21 requests fit, aligned down
        (64, 6, 64 * MiB, 8),  # none fit: the alignment floor
        (5, 6, 64 * MiB, 5),  # never more than the batch
    ],
)
def test_chunk_requests(batch: int, next_n: int, row_bytes: int, expected: int):
    chunk = sparse_indexer._decode_logits_chunk_requests(
        batch, next_n, row_bytes, 512 * MiB
    )
    assert chunk == expected


def _case(layout: str) -> SimpleNamespace:
    torch.manual_seed(0)
    if layout == "native":
        requests, next_n, indices = 40, 2, None
    else:  # varlen: one row per decode token
        requests, next_n = 80, 1
        indices = torch.arange(requests, dtype=torch.int32)
    rows = requests * next_n
    seq_lens = torch.randint(
        1, MAX_MODEL_LEN + 1, (requests, next_n), dtype=torch.int32
    )
    decode = DeepSeekV32IndexerDecodeMetadata(
        block_table=torch.randint(0, 64, (requests, 4), dtype=torch.int32),
        seq_lens=seq_lens,
        decode_lens=torch.full((requests,), next_n, dtype=torch.int32),
        requires_padding=False,
        schedule_metadata=torch.zeros(NUM_SMS + 1, 2, dtype=torch.int32),
        indices=indices,
    )
    return SimpleNamespace(
        rows=rows,
        next_n=next_n,
        decode=decode,
        metadata=DeepseekV32IndexerMetadata(
            seq_lens=seq_lens[:, -1],
            max_seq_len=MAX_MODEL_LEN,
            slot_mapping=torch.zeros(rows, dtype=torch.int64),
            num_decodes=requests,
            num_decode_tokens=rows,
            num_prefills=0,
            num_prefill_tokens=0,
            decode=decode,
        ),
        q=torch.randn(rows, 4, 8),
        weights=torch.randn(rows, 4),
        candidates=torch.randint(
            0, MAX_MODEL_LEN // BLOCK_SIZE, (rows, 4), dtype=torch.int32
        ),
    )


def _paged_logits(calls: list[SimpleNamespace]):
    def fn(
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
        requests, next_n = values.shape[:2]
        rows = requests * next_n
        calls.append(
            SimpleNamespace(
                rows=rows,
                context_lens=context_lens.clone(),
                block_tables=block_tables.clone(),
                schedule=schedule,
                indices=None if indices is None else indices.clone(),
            )
        )
        # Each row's scores depend on its own query, weights and block table,
        # so a misaligned slice selects different indices.
        row_tables = block_tables[:, 0].repeat_interleave(next_n)
        key = values.reshape(rows, -1).sum(-1) * weights.sum(-1) + row_tables
        cols = torch.arange(max_model_len, dtype=torch.float32)
        return torch.sin(key[:, None] * 0.37 + cols * 0.11)

    return fn


def _schedule(context_lens, block_size, num_sms, indices=None):
    assert (block_size, num_sms) == (BLOCK_SIZE, NUM_SMS)
    # Tag the schedule with the request count it was built for.
    return torch.full((num_sms + 1, 2), context_lens.shape[0], dtype=torch.int32)


def _select_blocks(
    logits,
    row_ks,
    row_ke,
    topk_blocks,
    block_size,
    out,
    row_repeat=1,
    *,
    score_dtype=None,
):
    scores = logits.view(logits.shape[0], -1, block_size).amax(-1)
    out.copy_(scores.topk(topk_blocks, dim=-1).indices.int())


def _mask_blocks(logits, row_ks, row_ke, candidates, block_size, row_repeat=1):
    blocks = torch.arange(logits.shape[1]) // block_size
    keep = (blocks[None, :, None] == candidates[:, None, :]).any(-1)
    logits.masked_fill_(~keep, float("-inf"))


def _run(
    monkeypatch: pytest.MonkeyPatch,
    case: SimpleNamespace,
    budget_mb: int,
    candidate_mode: str | None = None,
    capturing: bool = False,
    dcp: bool = False,
) -> SimpleNamespace:
    out = SimpleNamespace(calls=[], merges=[])
    out.topk = torch.empty(case.rows, TOPK, dtype=torch.int32)
    out.candidates = None
    if candidate_mode is not None:
        out.candidates = case.candidates.clone()
    case.decode.global_seq_lens = case.decode.seq_lens.clone() if dcp else None
    with monkeypatch.context() as m:
        m.setattr(sparse_indexer, "fp8_fp4_paged_mqa_logits", _paged_logits(out.calls))
        m.setattr(sparse_indexer, "get_paged_mqa_logits_metadata", _schedule)
        m.setattr(sparse_indexer, "num_compute_units", lambda *_: NUM_SMS)
        m.setattr(sparse_indexer, "_decode_logits_row_bytes", lambda *_: ROW_BYTES)
        m.setattr(sparse_indexer, "_select_candidate_blocks", _select_blocks)
        m.setattr(sparse_indexer, "_apply_candidate_mask", _mask_blocks)
        m.setattr(
            sparse_indexer,
            "_merge_dcp_topk_global",
            lambda logits, topk, *_, **__: out.merges.append(topk.shape[0]),
        )
        m.setattr(sparse_indexer.envs, "VLLM_SPARSE_INDEXER_MAX_LOGITS_MB", budget_mb)
        m.setattr(sparse_indexer.current_platform, "is_cuda", lambda: True)
        m.setattr(torch.cuda, "is_current_stream_capturing", lambda: capturing)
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
            kv_cache=torch.zeros(8, BLOCK_SIZE, 12, dtype=torch.uint8),
            q_quant=case.q,
            q_scale=None,
            k=None,
            weights=case.weights,
            quant_block_size=128,
            scale_fmt=None,
            topk_tokens=TOPK,
            head_dim=8,
            max_model_len=MAX_MODEL_LEN,
            total_seq_lens=0,
            topk_indices_buffer=out.topk,
            skip_k_cache_insert=True,
            use_pcp=False,
            pcp_shard_decode_requests=False,
            dense_mha_metadata_layer_name="",
            dcp_world_size=2 if dcp else 1,
            candidate_blocks=out.candidates,
            candidate_block_size=BLOCK_SIZE,
            candidate_write=candidate_mode == "write",
            topk_backend="torch",
        )
    return out


@pytest.mark.parametrize("layout", ["native", "varlen"])
@pytest.mark.parametrize("candidate_mode", [None, "write", "mask"])
def test_eager_decode_chunks_match_whole_batch(
    monkeypatch: pytest.MonkeyPatch, layout: str, candidate_mode: str | None
) -> None:
    """Chunking only bounds memory: every chunk scores its own requests with
    their own context lengths, block tables, varlen indices and schedule, and
    the selected indices match scoring the whole batch at once."""
    case = _case(layout)
    whole = _run(monkeypatch, case, budget_mb=1024, candidate_mode=candidate_mode)
    chunked = _run(monkeypatch, case, budget_mb=1, candidate_mode=candidate_mode)

    assert [c.rows for c in whole.calls] == [case.rows]
    assert [c.rows for c in chunked.calls] == [CHUNK_ROWS] * (case.rows // CHUNK_ROWS)
    assert torch.equal(chunked.topk, whole.topk)
    assert (chunked.topk >= 0).any()
    if candidate_mode is not None:
        assert torch.equal(chunked.candidates, whole.candidates)

    decode = case.decode
    start = 0
    for call in chunked.calls:
        end = start + call.rows // case.next_n
        assert torch.equal(call.context_lens, decode.seq_lens[start:end])
        assert torch.equal(call.block_tables, decode.block_table[start:end])
        assert int(call.schedule[0, 0]) == end - start
        if decode.indices is not None:
            assert torch.equal(call.indices, decode.indices[start:end])
        start = end


@pytest.mark.parametrize("reason", ["capture", "dcp"])
def test_captured_or_dcp_decode_stays_whole(
    monkeypatch: pytest.MonkeyPatch, reason: str
) -> None:
    """A captured FULL graph keeps its logits in the graph pool, which the
    CUDA graph memory profile counts, and the DCP merge needs every row."""
    case = _case("native")
    dcp = reason == "dcp"
    out = _run(monkeypatch, case, budget_mb=1, capturing=not dcp, dcp=dcp)
    assert [c.rows for c in out.calls] == [case.rows]
    assert out.merges == ([case.rows] if dcp else [])
