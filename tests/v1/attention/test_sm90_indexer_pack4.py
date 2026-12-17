# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90 varlen next_n=4 packed decode indexer bit-exactness and graph tests."""

import math

import pytest
import torch

from vllm.platforms import current_platform
from vllm.utils.deep_gemm import (
    fp8_fp4_paged_mqa_logits,
    get_paged_mqa_logits_metadata,
    has_deep_gemm,
    native_next_n_supported,
)
from vllm.v1.attention.backends.mla.indexer import (
    _SM90_PACKED4_MAX_GROUPS_PER_CHUNK,
    DeepSeekV32IndexerDecodeMetadata,
    _sm90_packed4_group_capacity,
)
from vllm.v1.attention.ops.metadata import (
    gather_packed4_rows,
    pack4_indexer_decode_metadata,
    pack4_indexer_q_weights,
    scatter_packed4_rows,
)


def _needs_sm90_deepgemm() -> bool:
    return not (
        current_platform.is_cuda()
        and current_platform.is_device_capability_family(90)
        and has_deep_gemm()
        and native_next_n_supported(4)
    )


@pytest.fixture(autouse=True)
def _init_cuda_workspace():
    if current_platform.is_cuda():
        from vllm.v1.worker.workspace import init_workspace_manager

        init_workspace_manager(torch.device("cuda"))


def test_packed4_group_capacity_tight_bound():
    gen = torch.Generator().manual_seed(42)
    for max_reqs in (1, 16, 64, 224):
        for num_tokens in (1, 15, 32, 128, 256, 512, 640, 960, 1024):
            g_cap = _sm90_packed4_group_capacity(num_tokens, max_reqs)
            assert 0 < g_cap <= num_tokens
            # Stress random partitions of <= num_tokens across <= max_reqs
            for _ in range(20):
                n_reqs = int(torch.randint(1, min(max_reqs, num_tokens) + 1, (1,), generator=gen))
                q_lens = torch.randint(0, 7, (n_reqs,), generator=gen)
                while int(q_lens.sum()) > num_tokens:
                    idx = int(torch.argmax(q_lens))
                    q_lens[idx] -= 1
                groups = int(((q_lens + 3) // 4).sum())
                assert groups <= g_cap, (
                    f"groups={groups} > g_cap={g_cap} for T={num_tokens}, R={max_reqs}"
                )


def _build_reference_flat_decode(
    q_quant: torch.Tensor,
    weights: torch.Tensor,
    kv_cache: torch.Tensor,
    query_start_loc: torch.Tensor,
    req_seq_lens: torch.Tensor,
    req_block_table: torch.Tensor,
    num_decode_tokens: int,
    compress_ratio: int,
    max_model_len: int,
    topk_tokens: int,
    candidate_blocks_in: torch.Tensor | None = None,
    candidate_block_size: int = 8,
    candidate_write: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Reference flattened next_n=1 path matching Wave 4A behavior."""
    from vllm.model_executor.kernels.attention.dsa.candidate_blocks import (
        apply_candidate_mask,
        select_candidate_blocks,
    )
    from vllm.model_executor.layers.indexer_topk import get_indexer_topk
    from vllm.utils.platform_utils import num_compute_units

    device = q_quant.device
    num_reqs = req_seq_lens.shape[0]
    flat_seq_lens = torch.zeros(num_decode_tokens, dtype=torch.int32, device=device)
    flat_bt = torch.zeros(
        (num_decode_tokens, req_block_table.shape[1]), dtype=torch.int32, device=device
    )
    qsl = query_start_loc.tolist()
    rsl = req_seq_lens.tolist()
    for r in range(num_reqs):
        s, e = qsl[r], qsl[r + 1]
        ql = e - s
        for j in range(ql):
            tok = s + j
            flat_seq_lens[tok] = max(0, rsl[r] - ql + j + 1) // compress_ratio
            flat_bt[tok] = req_block_table[r]

    sm_count = num_compute_units(device.index)
    sched = get_paged_mqa_logits_metadata(
        flat_seq_lens.unsqueeze(-1), kv_cache.shape[1], sm_count
    )
    logits = fp8_fp4_paged_mqa_logits(
        (q_quant[:num_decode_tokens].unsqueeze(1), None),
        kv_cache,
        weights[:num_decode_tokens],
        flat_seq_lens.unsqueeze(-1),
        flat_bt,
        sched,
        max_model_len=max_model_len,
        logits_dtype=torch.float32,
        indices=None,
    )
    cand_out = None
    if candidate_blocks_in is not None:
        if candidate_write:
            cand_out = torch.full_like(candidate_blocks_in, -1)
            select_candidate_blocks(
                logits,
                None,
                flat_seq_lens,
                cand_out.shape[1],
                candidate_block_size,
                cand_out[:num_decode_tokens],
                1,
                score_dtype=torch.float32,
            )
        else:
            apply_candidate_mask(
                logits,
                None,
                flat_seq_lens,
                candidate_blocks_in[:num_decode_tokens],
                candidate_block_size,
                1,
            )
            cand_out = candidate_blocks_in
    topk_out = torch.full(
        (num_decode_tokens, topk_tokens), -1, dtype=torch.int32, device=device
    )
    selector = get_indexer_topk("auto")
    selector(
        logits,
        flat_seq_lens,
        1,
        topk_out,
        topk_tokens,
        int(flat_seq_lens.max().item()) if num_decode_tokens else 0,
    )
    return topk_out, cand_out


@pytest.mark.skipif(_needs_sm90_deepgemm(), reason="Requires SM90 + DeepGEMM next_n=4")
@pytest.mark.parametrize(
    "num_tokens,num_reqs,max_reqs,compress_ratio,block_size",
    [
        # 2-chunk case where chunk 1 is 100% empty (D3 steady state: R=160, T=512)
        (512, 160, 224, 1, 64),
        # 2-chunk case where chunk 1 has active groups (R=224, T=512)
        (512, 224, 224, 1, 64),
        # Ratio-2 compressed indexer (L2/8/14: block_size=32)
        (512, 160, 224, 2, 32),
        # Single-chunk small/medium batch with zero-len reqs and trailing pad
        (96, 40, 64, 1, 64),
    ],
)
def test_sm90_packed4_bit_exact_with_candidates(
    num_tokens: int,
    num_reqs: int,
    max_reqs: int,
    compress_ratio: int,
    block_size: int,
):
    from vllm.model_executor.layers.sparse_attn_indexer import _sm90_packed4_decode
    from vllm.utils.platform_utils import num_compute_units

    device = torch.device("cuda")
    torch.manual_seed(1234 + num_reqs + compress_ratio)
    num_heads, head_dim = 32, 128
    topk_tokens = 512
    cand_topk_blocks = 2048
    cand_block_size = 8
    max_model_len = 8192

    # Build variable q_lens in [0..6] with total <= num_tokens (leaves trailing pad)
    q_lens = torch.randint(1, 7, (num_reqs,), dtype=torch.int32)
    q_lens[0] = 1
    q_lens[1] = 2
    q_lens[2] = 3
    q_lens[3] = 4
    q_lens[4] = 5
    q_lens[5] = 6
    if num_reqs > 10:
        q_lens[6] = 0  # zero-length padding request in the middle
    # Trim to fit <= num_tokens - 7 (leave explicit trailing padding tokens)
    target_toks = num_tokens - 7
    while int(q_lens.sum()) > target_toks:
        over = int(q_lens.sum()) - target_toks
        idx = int(torch.argmax(q_lens))
        dec = min(over, int(q_lens[idx]) - (1 if idx < 6 else 0))
        if dec <= 0:
            idx = int((q_lens > 0).nonzero()[-1].item())
            dec = min(over, int(q_lens[idx]))
        q_lens[idx] -= dec

    query_start_loc = torch.zeros(num_reqs + 1, dtype=torch.int32, device=device)
    query_start_loc[1:] = torch.cumsum(q_lens.to(device), dim=0)
    actual_tokens = int(query_start_loc[-1].item())

    # Diverse context lengths including short (< topk), zero after compress, and long
    req_seq_lens = torch.randint(
        600 * compress_ratio,
        4096 * compress_ratio,
        (num_reqs,),
        dtype=torch.int32,
        device=device,
    )
    req_seq_lens[0] = 1  # compress_ratio=2 -> 0 compressed tokens!
    req_seq_lens[1] = 100 * compress_ratio  # < topk
    req_seq_lens = torch.maximum(req_seq_lens, q_lens.to(device))

    max_blocks = max_model_len // block_size
    num_kv_blocks = max(max_blocks, 128)
    # Real paged KV cache assigns distinct physical blocks within each request.
    req_block_table = torch.stack(
        [torch.randperm(num_kv_blocks, dtype=torch.int32, device=device)[:max_blocks] for _ in range(num_reqs)]
    )

    # Indexer KV cache layout: [num_blocks, block_size, 1, 132] uint8
    # (128 fp8 bytes + 4 fp32 scale bytes per token, matching DeepGEMM SM90)
    kv_cache_raw = torch.empty(
        (num_kv_blocks, block_size, 1, head_dim + 4), dtype=torch.uint8, device=device
    )
    kv_vals = (
        torch.randn((num_kv_blocks, block_size, 1, head_dim), device=device) * 0.5
    ).to(torch.float8_e4m3fn)
    kv_scales = torch.full(
        (num_kv_blocks, block_size, 1, 1), 0.25, dtype=torch.float32, device=device
    )
    kv_cache_raw[..., :head_dim] = kv_vals.view(torch.uint8)
    kv_cache_raw[..., head_dim:] = kv_scales.view(torch.uint8)

    q_quant = (torch.randn((num_tokens, num_heads, head_dim), device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    weights = torch.randn(
        (num_tokens, num_heads), dtype=torch.float32, device=device
    ) * 0.25

    g_cap = _sm90_packed4_group_capacity(num_tokens, max_reqs)
    group_offsets_buf = torch.zeros(max_reqs + 1, dtype=torch.int32, device=device)
    packed_seq_lens_buf = torch.zeros((g_cap, 4), dtype=torch.int32, device=device)
    packed_token_idx_buf = torch.full((g_cap, 4), -1, dtype=torch.int32, device=device)
    packed_bt_buf = torch.zeros((g_cap, max_blocks), dtype=torch.int32, device=device)

    packed_seq_lens, packed_token_idx, packed_bt = pack4_indexer_decode_metadata(
        query_start_loc,
        req_seq_lens,
        req_block_table,
        group_offsets_buf,
        packed_seq_lens_buf,
        packed_token_idx_buf,
        packed_bt_buf,
        num_reqs,
        g_cap,
        compress_ratio,
    )

    sm_count = num_compute_units(device.index)
    chunk_schedules = []
    for start_g in range(0, g_cap, _SM90_PACKED4_MAX_GROUPS_PER_CHUNK):
        end_g = min(start_g + _SM90_PACKED4_MAX_GROUPS_PER_CHUNK, g_cap)
        sched = get_paged_mqa_logits_metadata(
            packed_seq_lens[start_g:end_g], block_size, sm_count
        )
        chunk_schedules.append((start_g, end_g, sched))

    decode_meta = DeepSeekV32IndexerDecodeMetadata(
        block_table=packed_bt,
        seq_lens=packed_seq_lens,
        decode_lens=torch.ones(num_tokens, dtype=torch.int32, device=device),
        requires_padding=False,
        schedule_metadata=chunk_schedules[0][2],
        packed_token_idx=packed_token_idx,
        packed_chunk_schedules=tuple(chunk_schedules),
    )

    # 1. Test L20 (candidate_write=True) if compress_ratio == 1, else plain topk
    cand_buf_pack = (
        torch.full((num_tokens, cand_topk_blocks), -1, dtype=torch.int32, device=device)
        if compress_ratio == 1
        else None
    )
    topk_pack = torch.full(
        (num_tokens, topk_tokens), -1, dtype=torch.int32, device=device
    )
    _sm90_packed4_decode(
        q_quant=q_quant,
        weights=weights,
        kv_cache=kv_cache_raw,
        decode=decode_meta,
        num_decode_tokens=num_tokens,
        max_model_len=max_model_len,
        max_seq_len=int(packed_seq_lens.max().item()),
        topk_backend="auto",
        topk_tokens=topk_tokens,
        topk_indices_buffer=topk_pack,
        candidate_blocks=cand_buf_pack,
        candidate_block_size=cand_block_size,
        candidate_write=(compress_ratio == 1),
        logits_dtype=torch.float32,
        request_chunk_decode=False,
        decode_row_bytes=max_model_len * 4,
        prefill_budget=0,
    )

    topk_ref, cand_ref = _build_reference_flat_decode(
        q_quant,
        weights,
        kv_cache_raw,
        query_start_loc,
        req_seq_lens,
        req_block_table,
        num_tokens,
        compress_ratio,
        max_model_len,
        topk_tokens,
        candidate_blocks_in=cand_buf_pack,
        candidate_block_size=cand_block_size,
        candidate_write=(compress_ratio == 1),
    )

    # Compare sorted top-k index sets per active token (exact match!) and -1 pad
    for t in range(actual_tokens):
        a = torch.sort(topk_pack[t]).values
        b = torch.sort(topk_ref[t]).values
        assert torch.equal(a, b), f"topk mismatch at token {t}"
    assert (topk_pack[actual_tokens:] == -1).all()

    if compress_ratio == 1:
        assert cand_buf_pack is not None and cand_ref is not None
        for t in range(actual_tokens):
            a = torch.sort(cand_buf_pack[t]).values
            b = torch.sort(cand_ref[t]).values
            assert torch.equal(a, b), f"candidate_write mismatch at token {t}"

        # 2. Test L24..36 (candidate_write=False: mask with L20's candidate blocks!)
        q_quant2 = (
            torch.randn((num_tokens, num_heads, head_dim), device=device) * 0.5
        ).to(torch.float8_e4m3fn)
        weights2 = torch.randn(
            (num_tokens, num_heads), dtype=torch.float32, device=device
        ) * 0.25
        topk_pack2 = torch.full(
            (num_tokens, topk_tokens), -1, dtype=torch.int32, device=device
        )
        _sm90_packed4_decode(
            q_quant=q_quant2,
            weights=weights2,
            kv_cache=kv_cache_raw,
            decode=decode_meta,
            num_decode_tokens=num_tokens,
            max_model_len=max_model_len,
            max_seq_len=int(packed_seq_lens.max().item()),
            topk_backend="auto",
            topk_tokens=topk_tokens,
            topk_indices_buffer=topk_pack2,
            candidate_blocks=cand_buf_pack,
            candidate_block_size=cand_block_size,
            candidate_write=False,
            logits_dtype=torch.float32,
            request_chunk_decode=False,
            decode_row_bytes=max_model_len * 4,
            prefill_budget=0,
        )
        topk_ref2, _ = _build_reference_flat_decode(
            q_quant2,
            weights2,
            kv_cache_raw,
            query_start_loc,
            req_seq_lens,
            req_block_table,
            num_tokens,
            compress_ratio,
            max_model_len,
            topk_tokens,
            candidate_blocks_in=cand_ref,
            candidate_block_size=cand_block_size,
            candidate_write=False,
        )
        for t in range(actual_tokens):
            a = torch.sort(topk_pack2[t]).values
            b = torch.sort(topk_ref2[t]).values
            assert torch.equal(a, b), f"candidate_mask topk mismatch at token {t}"
        assert (topk_pack2[actual_tokens:] == -1).all()


@pytest.mark.skipif(_needs_sm90_deepgemm(), reason="Requires SM90 + DeepGEMM next_n=4")
def test_sm90_packed4_cudagraph_varlen_replay():
    """Capture with dummy 1-token reqs, replay with ragged varlen reqs (1..6)."""
    from vllm.model_executor.layers.sparse_attn_indexer import _sm90_packed4_decode
    from vllm.utils.platform_utils import num_compute_units

    device = torch.device("cuda")
    torch.manual_seed(99)
    num_tokens = 512
    max_reqs = 224
    block_size = 64
    max_model_len = 4096
    max_blocks = max_model_len // block_size
    num_heads, head_dim = 32, 128
    topk_tokens = 512

    kv_cache_raw = torch.empty(
        (64, block_size, 1, head_dim + 4), dtype=torch.uint8, device=device
    )
    kv_cache_raw[..., :head_dim] = (
        torch.randn((64, block_size, 1, head_dim), device=device) * 0.5
    ).to(torch.float8_e4m3fn).view(torch.uint8)
    kv_cache_raw[..., head_dim:] = torch.full(
        (64, block_size, 1, 1), 0.25, dtype=torch.float32, device=device
    ).view(torch.uint8)

    g_cap = _sm90_packed4_group_capacity(num_tokens, max_reqs)
    sm_count = num_compute_units(device.index)
    group_offsets_buf = torch.zeros(max_reqs + 1, dtype=torch.int32, device=device)
    packed_seq_lens_buf = torch.zeros((g_cap, 4), dtype=torch.int32, device=device)
    packed_token_idx_buf = torch.full((g_cap, 4), -1, dtype=torch.int32, device=device)
    packed_bt_buf = torch.zeros((g_cap, max_blocks), dtype=torch.int32, device=device)
    max_chunks = math.ceil(g_cap / _SM90_PACKED4_MAX_GROUPS_PER_CHUNK)
    sched_bufs = torch.empty((max_chunks, sm_count + 1, 2), dtype=torch.int32, device=device)

    q_buf = (torch.randn((num_tokens, num_heads, head_dim), device=device) * 0.5).to(
        torch.float8_e4m3fn
    )
    w_buf = torch.randn((num_tokens, num_heads), dtype=torch.float32, device=device)
    topk_buf = torch.full((num_tokens, topk_tokens), -1, dtype=torch.int32, device=device)
    cand_buf = torch.full((num_tokens, 2048), -1, dtype=torch.int32, device=device)

    def update_meta(qsl: torch.Tensor, rsl: torch.Tensor, rbt: torch.Tensor):
        pack4_indexer_decode_metadata(
            qsl,
            rsl,
            rbt,
            group_offsets_buf,
            packed_seq_lens_buf,
            packed_token_idx_buf,
            packed_bt_buf,
            rsl.shape[0],
            g_cap,
            1,
        )
        chunks = []
        for ci, sg in enumerate(range(0, g_cap, _SM90_PACKED4_MAX_GROUPS_PER_CHUNK)):
            eg = min(sg + _SM90_PACKED4_MAX_GROUPS_PER_CHUNK, g_cap)
            m = get_paged_mqa_logits_metadata(
                packed_seq_lens_buf[sg:eg], block_size, sm_count
            )
            sb = sched_bufs[ci, : m.shape[0]]
            sb.copy_(m)
            chunks.append((sg, eg, sb))
        return tuple(chunks)

    # Capture with dummy 224 reqs (2 tokens each -> 448 tokens)
    cap_qsl = torch.arange(0, max_reqs + 1, dtype=torch.int32, device=device) * 2
    cap_rsl = torch.full((max_reqs,), 1024, dtype=torch.int32, device=device)
    cap_rbt = torch.stack(
        [torch.randperm(64, dtype=torch.int32, device=device)[:max_blocks] for _ in range(max_reqs)]
    )
    chunks = update_meta(cap_qsl, cap_rsl, cap_rbt)
    decode_meta = DeepSeekV32IndexerDecodeMetadata(
        block_table=packed_bt_buf,
        seq_lens=packed_seq_lens_buf,
        decode_lens=torch.ones(num_tokens, dtype=torch.int32, device=device),
        requires_padding=False,
        schedule_metadata=chunks[0][2],
        packed_token_idx=packed_token_idx_buf,
        packed_chunk_schedules=chunks,
    )

    def run_step():
        topk_buf.fill_(-1)
        _sm90_packed4_decode(
            q_quant=q_buf,
            weights=w_buf,
            kv_cache=kv_cache_raw,
            decode=decode_meta,
            num_decode_tokens=num_tokens,
            max_model_len=max_model_len,
            max_seq_len=max_model_len,
            topk_backend="auto",
            topk_tokens=topk_tokens,
            topk_indices_buffer=topk_buf,
            candidate_blocks=cand_buf,
            candidate_block_size=8,
            candidate_write=True,
            logits_dtype=torch.float32,
            request_chunk_decode=False,
            decode_row_bytes=max_model_len * 4,
            prefill_budget=0,
        )

    # Warmup & capture FULL CUDA Graph
    run_step()
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        run_step()
    torch.cuda.synchronize()

    # Replay with completely different ragged batch (150 reqs, q_len in 1..6)
    rep_reqs = 150
    rep_ql = torch.randint(1, 7, (rep_reqs,), dtype=torch.int32)
    while int(rep_ql.sum()) > 500:
        idx = int(torch.argmax(rep_ql))
        rep_ql[idx] -= 1
    rep_qsl = torch.zeros(rep_reqs + 1, dtype=torch.int32, device=device)
    rep_qsl[1:] = torch.cumsum(rep_ql.to(device), dim=0)
    rep_actual = int(rep_qsl[-1].item())
    rep_rsl = torch.randint(700, 3500, (rep_reqs,), dtype=torch.int32, device=device)
    rep_rbt = torch.stack(
        [torch.randperm(64, dtype=torch.int32, device=device)[:max_blocks] for _ in range(rep_reqs)]
    )
    update_meta(rep_qsl, rep_rsl, rep_rbt)

    g.replay()
    torch.cuda.synchronize()

    topk_ref, _ = _build_reference_flat_decode(
        q_buf,
        w_buf,
        kv_cache_raw,
        rep_qsl,
        rep_rsl,
        rep_rbt,
        num_tokens,
        1,
        max_model_len,
        topk_tokens,
        candidate_blocks_in=cand_buf,
        candidate_block_size=8,
        candidate_write=True,
    )
    for t in range(rep_actual):
        assert torch.equal(torch.sort(topk_buf[t]).values, torch.sort(topk_ref[t]).values), (
            f"CG replay topk mismatch at token {t}"
        )
    assert (topk_buf[rep_actual:] == -1).all()
