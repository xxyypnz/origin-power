# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Row-restricted prefill scoring of the sparse-attention indexer, which the
Ulysses prefill exchange uses so that every rank scores only its own tokens."""

from types import SimpleNamespace

import pytest
import torch

import vllm.model_executor.layers.sparse_attn_indexer as sparse_indexer
from vllm.config import CUDAGraphMode
from vllm.v1.attention.backends.mla.indexer import (
    DeepseekV32IndexerMetadata,
    DeepseekV32IndexerPrefillChunkMetadata,
    DeepseekV32IndexerPrefillMetadata,
)

PREFIX = "model.layers.0.self_attn.indexer.k_cache"
TOPK = 4
HEAD_DIM = 8
# Token ranges of the prefill chunks of one step.
CHUNKS = ((0, 10), (10, 25), (25, 37))
NUM_TOKENS = CHUNKS[-1][1]


def _metadata() -> DeepseekV32IndexerMetadata:
    chunks = []
    for start, end in CHUNKS:
        rows = torch.arange(start, end, dtype=torch.int32)
        chunks.append(
            DeepseekV32IndexerPrefillChunkMetadata(
                block_table=torch.zeros(1, 1, dtype=torch.int32),
                # Row bounds tag each row with its token id (ke = token + 1).
                cu_seqlen_ks=torch.zeros_like(rows),
                cu_seqlen_ke=rows + 1,
                cu_seq_lens=torch.tensor([0, end], dtype=torch.int32),
                token_to_seq=torch.zeros_like(rows),
                total_seq_lens=end,
                max_seqlen_k=end,
                token_start=start,
                token_end=end,
                num_reqs=1,
                local_cu_seq_lens=torch.tensor([0, end], dtype=torch.int32),
                local_total_seq_lens=end,
                max_local_total_seq_lens=end,
            )
        )
    return DeepseekV32IndexerMetadata(
        seq_lens=torch.tensor([NUM_TOKENS]),
        max_seq_len=NUM_TOKENS,
        slot_mapping=torch.arange(NUM_TOKENS),
        num_decodes=0,
        num_decode_tokens=0,
        num_prefills=1,
        num_prefill_tokens=NUM_TOKENS,
        prefill=DeepseekV32IndexerPrefillMetadata(chunks=chunks),
    )


@pytest.fixture
def gathers(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    """Replace the kernels with stand-ins that check row alignment: q, weights
    and the row bounds passed for one row must all belong to the same token,
    and the top-k row written for it records that token id."""
    calls: list[int] = []
    forward_context = SimpleNamespace(
        attn_metadata={PREFIX: _metadata()},
        cudagraph_runtime_mode=CUDAGraphMode.NONE,
    )
    monkeypatch.setattr(sparse_indexer, "get_forward_context", lambda: forward_context)
    monkeypatch.setattr(
        sparse_indexer,
        "current_workspace_manager",
        lambda: SimpleNamespace(
            get_simultaneous=lambda *specs: [torch.zeros(s, dtype=d) for s, d in specs]
        ),
    )

    def mqa_logits(q, k, weights, ks, ke, max_seqlen_k, *, logits_dtype):
        token = q[0][:, 0, 0]
        assert torch.equal(token, weights[:, 0])
        assert torch.equal(token.to(torch.int32) + 1, ke)
        return token.view(-1, 1).float()

    def top_k_per_row_prefill(logits, ks, ke, topk, num_rows, s0, s1, topk_tokens):
        assert num_rows == logits.shape[0] == topk.shape[0]
        topk.copy_(logits[:, :1].to(torch.int32).expand_as(topk))

    monkeypatch.setattr(sparse_indexer, "fp8_fp4_mqa_logits", mqa_logits)
    monkeypatch.setattr(
        sparse_indexer.ops,
        "cp_gather_indexer_k_quant_cache",
        lambda kv_cache, k_quant, k_scale, block_table, cu: calls.append(1),
    )
    monkeypatch.setattr(
        sparse_indexer.ops, "top_k_per_row_prefill", top_k_per_row_prefill
    )
    return calls


def _run(rows: tuple[int, int] | None) -> torch.Tensor:
    lo, hi = rows if rows is not None else (0, NUM_TOKENS)
    token = torch.arange(lo, hi, dtype=torch.float32)
    q_quant = token.view(-1, 1, 1).expand(-1, 2, HEAD_DIM).contiguous()
    weights = token.view(-1, 1).expand(-1, 2).contiguous()
    topk_buffer = torch.full((NUM_TOKENS, TOPK), 7, dtype=torch.int32)
    sparse_indexer.sparse_attn_indexer(
        torch.empty(NUM_TOKENS, 16),
        PREFIX,
        torch.empty(1),
        q_quant,
        None,
        None,
        weights,
        128,
        "ue8m0",
        TOPK,
        HEAD_DIM,
        NUM_TOKENS,
        NUM_TOKENS,
        topk_buffer,
        skip_k_cache_insert=True,
        use_pcp=False,
        pcp_shard_decode_requests=False,
        dense_mha_metadata_layer_name="",
        prefill_row_start=lo,
        prefill_row_end=hi if rows is not None else -1,
    )
    return topk_buffer


@pytest.mark.parametrize("rows", [(8, 30), (0, 10), (12, 13), (36, 37), (0, 37)])
def test_restricted_rows_match_full_scoring(gathers, rows):
    full = _run(None)
    assert torch.equal(full[:, 0], torch.arange(NUM_TOKENS, dtype=torch.int32))
    gathers.clear()

    restricted = _run(rows)
    lo, hi = rows
    assert torch.equal(restricted[lo:hi], full[lo:hi])
    # Rows of other ranks keep the -1 the buffer was cleared to.
    assert (restricted[:lo] == -1).all() and (restricted[hi:] == -1).all()
    # The indexer K is gathered for every chunk, including chunks without an
    # owned row (a later chunk of the same request may reuse the gather).
    assert len(gathers) == len(CHUNKS)


def test_restricted_rows_reject_mismatched_q(gathers):
    with pytest.raises(AssertionError):
        sparse_indexer.sparse_attn_indexer(
            torch.empty(NUM_TOKENS, 16),
            PREFIX,
            torch.empty(1),
            torch.zeros(5, 2, HEAD_DIM),
            None,
            None,
            torch.zeros(5, 2),
            128,
            "ue8m0",
            TOPK,
            HEAD_DIM,
            NUM_TOKENS,
            NUM_TOKENS,
            torch.empty(NUM_TOKENS, TOPK, dtype=torch.int32),
            skip_k_cache_insert=True,
            use_pcp=False,
            pcp_shard_decode_requests=False,
            dense_mha_metadata_layer_name="",
            prefill_row_start=8,
            prefill_row_end=30,
        )
