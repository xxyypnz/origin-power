# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import numpy as np
import pytest
import torch

from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not current_platform.is_cuda() or not torch.cuda.is_available(),
    reason="ShardQ index-query parity requires NVIDIA CUDA",
)


@pytest.mark.parametrize(
    ("backend", "quantize_mqa"),
    [
        pytest.param("triton", False, id="triton-bf16-mqa"),
        pytest.param("triton", True, id="triton-fp8-mqa"),
        pytest.param("cutedsl", False, id="cutedsl-bf16-mqa"),
        pytest.param("cutedsl", True, id="cutedsl-fp8-mqa"),
    ],
)
@pytest.mark.parametrize("index_rope_interleave", [False, True], ids=["neox", "glm"])
@pytest.mark.parametrize(
    ("num_decode_tokens", "prefill_lens", "tp_rank"),
    [
        pytest.param(0, (13, 18), 0, id="pure-prefill"),
        pytest.param(6, (9, 20, 12), 2, id="mixed-decode-prefill"),
    ],
)
def test_fused_q_shardq_compact_rows(
    backend,
    quantize_mqa,
    index_rope_interleave,
    num_decode_tokens,
    prefill_lens,
    tp_rank,
    monkeypatch,
):
    if backend == "cutedsl" and not current_platform.has_device_capability(100):
        pytest.skip("CuTeDSL fused Q is enabled on SM100")

    from vllm.models.deepseek_v32.common.kernels import fused_q
    from vllm.models.deepseek_v32.nvidia.ops import fused_q_cutedsl
    from vllm.v1.attention.ops.shardq import zigzag_split

    cutedsl_positions = []
    if backend == "triton":
        monkeypatch.setattr(
            fused_q_cutedsl,
            "is_fused_q_cutedsl_supported",
            lambda *args, **kwargs: False,
        )
    else:
        native_fused_q = fused_q_cutedsl.fused_q_cutedsl

        def track_cutedsl(*args, **kwargs):
            cutedsl_positions.append(kwargs.get("index_positions"))
            return native_fused_q(*args, **kwargs)

        monkeypatch.setattr(fused_q_cutedsl, "fused_q_cutedsl", track_cutedsl)

    tokens_by_rank, rank_sizes = zigzag_split(np.asarray(prefill_lens), world=4)
    start = rank_sizes[:tp_rank].sum()
    local_prefill = tokens_by_rank[start : start + rank_sizes[tp_rank]]
    rows = torch.tensor(
        np.r_[np.arange(num_decode_tokens), num_decode_tokens + local_prefill],
        dtype=torch.int32,
        device="cuda",
    )
    assert np.any(np.diff(local_prefill) > 1)

    num_tokens = num_decode_tokens + sum(prefill_lens)
    generator = torch.Generator(device="cuda").manual_seed(2)

    def randn(*shape, dtype=torch.bfloat16):
        return torch.randn(shape, device="cuda", dtype=dtype, generator=generator)

    positions = torch.randperm(512, device="cuda", generator=generator)[:num_tokens]
    q_pe = randn(num_tokens, 8, 256)[..., -64:]
    ql_nope = randn(num_tokens, 8, 512)
    index_q = randn(num_tokens, 32, 128)
    # The weights are a strided view of the indexer K/weights projection output.
    index_weights = randn(num_tokens, 160)[:, 128:]
    q_angles = randn(512, 32, dtype=torch.float32)
    index_angles = randn(512, 32, dtype=torch.float32)
    rope_cache = torch.cat((q_angles.cos(), q_angles.sin()), dim=-1)
    index_rope_cache = torch.cat((index_angles.cos(), index_angles.sin()), dim=-1)
    q_scale = torch.tensor([0.5], device="cuda")

    def run(index_q, index_weights, index_positions=None):
        return fused_q(
            positions,
            q_pe,
            rope_cache,
            index_q,
            index_rope_cache,
            ql_nope,
            q_scale,
            index_weights,
            0.25,
            0.5,
            index_rope_interleave=index_rope_interleave,
            quantize_mqa=quantize_mqa,
            index_positions=index_positions,
        )

    expected_q, expected_weights, expected_mqa = run(index_q, index_weights)
    compact_positions = positions.index_select(0, rows)
    compact_q, compact_weights, full_mqa = run(
        index_q.index_select(0, rows),
        index_weights.index_select(0, rows),
        compact_positions,
    )

    if backend == "cutedsl":
        assert len(cutedsl_positions) == 2
        assert cutedsl_positions[0] is None
        assert cutedsl_positions[1] is compact_positions
    assert compact_q.shape == (rows.numel(), 32, 128)
    assert compact_q.dtype == expected_q.dtype
    assert compact_weights.shape == (rows.numel(), 32)
    assert full_mqa.shape == expected_mqa.shape
    assert torch.equal(
        compact_q.view(torch.uint8),
        expected_q.view(torch.uint8).index_select(0, rows),
    )
    assert torch.equal(compact_weights, expected_weights.index_select(0, rows))
    assert torch.equal(full_mqa.view(torch.uint8), expected_mqa.view(torch.uint8))
