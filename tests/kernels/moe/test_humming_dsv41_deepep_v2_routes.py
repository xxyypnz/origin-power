# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.humming_dsv41 import _covered
from vllm.model_executor.layers.fused_moe.modular_kernel import ExpertTokensMetadata
from vllm.platforms import current_platform


def test_fused_epilogue_accepts_deferred_globalization():
    hidden_states = torch.empty((4, 256), dtype=torch.float8_e4m3fn)
    scales = torch.empty((4, 2), dtype=torch.float32)
    prefix_sums = torch.tensor([1, 3], dtype=torch.int32)
    metadata = ExpertTokensMetadata(
        expert_num_tokens=None,
        expert_num_tokens_cpu=None,
        psum_recv_per_rank=prefix_sums,
        rank_expert_offset=0,
    )

    assert _covered(
        MoEActivation.SILU,
        hidden_states,
        scales,
        metadata,
        supports_deferred_globalize=True,
    )
    assert not _covered(MoEActivation.SILU, hidden_states, scales, metadata)
    assert not _covered(
        MoEActivation.SILU,
        hidden_states,
        scales,
        ExpertTokensMetadata(None, None, psum_recv_per_rank=prefix_sums),
        supports_deferred_globalize=True,
    )
    assert _covered(MoEActivation.SILU, hidden_states, scales, None)


def _routes_by_expert(sorted_ids, expert_ids, padded, block_size, num_routes):
    routes: dict[int, list[int]] = {}
    for block in range(int(padded.item()) // block_size):
        start = block * block_size
        indices = sorted_ids[start : start + block_size]
        expert = int(expert_ids[block].item())
        routes.setdefault(expert, []).extend(indices[indices < num_routes].tolist())
    return {expert: sorted(indices) for expert, indices in routes.items()}


@pytest.mark.skipif(not current_platform.is_cuda(), reason="requires CUDA MoE ops")
@pytest.mark.parametrize("num_received", [0, 37, 64])
@pytest.mark.parametrize("rank", [0, 3])
@pytest.mark.parametrize("block_size", [80, 112])
def test_deep_ep_v2_routes_match_globalized_routes(num_received, rank, block_size):
    from vllm.model_executor.layers.fused_moe.experts.humming_dsv41 import (
        _align_routes,
        _route_buffers,
    )

    device = torch.device("cuda")
    torch.manual_seed(12)
    rows, top_k, local_experts, ep_size = 64, 6, 33, 8
    num_experts = local_experts * ep_size
    offset = rank * local_experts
    ids = torch.randint(-1, local_experts, (rows, top_k), device=device)
    ids[num_received:] = local_experts - 1  # stale padding can look like a valid ID
    ranks = torch.arange(1, ep_size + 1, device=device, dtype=torch.int32)
    metadata = ExpertTokensMetadata(
        expert_num_tokens=None,
        expert_num_tokens_cpu=None,
        psum_recv_per_rank=ranks * num_received // ep_size,
        rank_expert_offset=offset,
    )
    expected_ids = torch.where(
        (torch.arange(rows, device=device).unsqueeze(1) < num_received) & (ids >= 0),
        ids + offset,
        -1,
    )
    expert_map = torch.full((num_experts,), -1, device=device, dtype=torch.int32)
    expert_map[offset : offset + local_experts] = torch.arange(
        local_experts, device=device, dtype=torch.int32
    )
    reference = _route_buffers(ids.numel(), local_experts, block_size, device)
    _align_routes(
        expected_ids,
        expert_map,
        None,
        local_experts,
        num_experts,
        block_size,
        reference,
    )

    actual = _route_buffers(ids.numel(), local_experts, block_size, device)
    _align_routes(
        ids, expert_map, metadata, local_experts, num_experts, block_size, actual
    )

    torch.testing.assert_close(ids, expected_ids, rtol=0, atol=0)
    torch.testing.assert_close(actual[2], reference[2], rtol=0, atol=0)
    assert _routes_by_expert(*actual, block_size, ids.numel()) == _routes_by_expert(
        *reference, block_size, ids.numel()
    )
