# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for HummingDsv41FusedEpilogueExperts workspace reuse."""

from __future__ import annotations

from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.experts.humming_dsv41 import (
    HummingDsv41FusedEpilogueExperts,
)


def _make_stub_experts(inter: int = 2304, hidden: int = 5120, num_experts: int = 49):
    experts = HummingDsv41FusedEpilogueExperts.__new__(HummingDsv41FusedEpilogueExperts)
    experts.humming_configs = {
        "w13": SimpleNamespace(
            shape_k=hidden,
            pad_shape_k=0,
            shape_n=2 * inter,
            pad_shape_n=0,
            to_str=lambda: "cfg13",
        ),
        "w2": SimpleNamespace(
            shape_k=inter,
            pad_shape_k=0,
            shape_n=hidden,
            pad_shape_n=0,
            to_str=lambda: "cfg2",
        ),
    }
    experts.moe_config = SimpleNamespace(
        in_dtype=torch.bfloat16,
        intermediate_size_per_partition=inter,
        num_local_experts=num_experts,
    )
    experts.quant_config = SimpleNamespace(
        w1_scale=torch.empty(1),
        g1_alphas=torch.empty(1),
        w1_zp=None,
        w2_scale=torch.empty(1),
        g2_alphas=torch.empty(1),
        w2_zp=None,
    )
    experts.compute_config_str = "compute_cfg"
    experts.num_experts = num_experts
    experts.global_num_experts = 16
    experts._limit = 7.0
    experts._variants_ready = True
    experts._side_stream = MagicMock()
    experts.locks = torch.empty(1, dtype=torch.int32)
    tuning = [(0, 1 << 30, {"block_shape": [80, 256, 64], "warp_shape": [80, 32, 64]})]
    experts.w13_tuning_config = tuning
    experts.w2_tuning_config = tuning
    experts.estimate_local_valid_shape_m = lambda topk_ids: topk_ids.numel()
    return experts


def test_fused_epilogue_workspace_shapes_exact_packed_size():
    inter, hidden, topk, M = 2304, 5120, 6, 65536
    experts = _make_stub_experts(inter=inter, hidden=hidden)

    ws13, ws2, out = experts.workspace_shapes(
        M=M,
        N=2 * inter,
        K=hidden,
        topk=topk,
        global_num_experts=384,
        local_num_experts=49,
        expert_tokens_meta=None,
        activation=MoEActivation.SILU,
    )

    assert ws13 == (0,)
    assert out == (M, hidden)
    assert ws2[0] == M
    expected_bytes = M * topk * (inter + (inter // 128) * 4)
    assert ws2[0] * ws2[1] * torch.bfloat16.itemsize == expected_bytes


def test_fused_epilogue_apply_reuses_workspace2_without_extra_alloc():
    inter, hidden, topk, M = 256, 512, 4, 8
    R = M * topk
    experts = _make_stub_experts(inter=inter, hidden=hidden, num_experts=8)

    ws13_shape, ws2_shape, out_shape = experts.workspace_shapes(
        M=M,
        N=2 * inter,
        K=hidden,
        topk=topk,
        global_num_experts=16,
        local_num_experts=8,
        expert_tokens_meta=None,
        activation=MoEActivation.SILU,
    )
    workspace13 = torch.empty(ws13_shape, dtype=torch.bfloat16)
    workspace2 = torch.empty(ws2_shape, dtype=torch.bfloat16)
    output = torch.empty(out_shape, dtype=torch.bfloat16)
    hidden_states = torch.empty((M, hidden), dtype=torch.float8_e4m3fn)
    a1q_scale = torch.empty((M, hidden // 128), dtype=torch.float32)
    topk_weights = torch.ones((M, topk), dtype=torch.float32)
    topk_ids = torch.zeros((M, topk), dtype=torch.int32)
    w1 = torch.empty(1)
    w2 = torch.empty(1)

    launch_calls: list[tuple] = []
    seeded: dict[str, torch.Tensor] = {}

    def fake_launch_out(*args):
        launch_calls.append(args)

    def fake_zero_and_seed(out_t, weights_t, a2s_t):
        seeded["output"] = out_t
        seeded["a2s"] = a2s_t

    fake_epilogue = SimpleNamespace(
        prepare_fused_kernel=MagicMock(
            side_effect=[
                torch.tensor([1], dtype=torch.int64),
                torch.tensor([2], dtype=torch.int64),
            ]
        ),
        w13_defines=lambda limit: "w13_def",
        w2_defines=lambda k: "w2_def",
    )
    fake_humming_utils = SimpleNamespace(init_humming_launcher=MagicMock())

    with (
        patch.dict(
            "sys.modules",
            {
                "humming": SimpleNamespace(),
                "humming.ops": SimpleNamespace(),
                "humming.ops.utils": fake_humming_utils,
                "vllm.model_executor.layers.fused_moe.experts.humming_dsv41_epilogue": (
                    fake_epilogue
                ),
            },
        ),
        patch(
            "vllm.model_executor.layers.fused_moe.experts.humming_dsv41._align_routes",
            MagicMock(),
        ),
        patch(
            "vllm.model_executor.layers.fused_moe.experts.humming_dsv41._zero_and_seed",
            side_effect=fake_zero_and_seed,
        ),
        patch("torch.cuda.current_stream", return_value=MagicMock()),
        patch("torch.cuda.stream", return_value=nullcontext()),
        patch.object(
            torch.ops,
            "humming",
            SimpleNamespace(launch_kernel=SimpleNamespace(out=fake_launch_out)),
            create=True,
        ),
    ):
        experts.apply(
            output=output,
            hidden_states=hidden_states,
            w1=w1,
            w2=w2,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=16,
            expert_map=None,
            a1q_scale=a1q_scale,
            a2_scale=None,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )

    assert len(launch_calls) == 2
    w13_args, w2_args = launch_calls
    fused_nbytes = R * (inter + (inter // 128) * 4)

    # w13 writes directly into workspace2 with should_check_tensor=False
    w13_c = w13_args[9]
    assert w13_c.data_ptr() == workspace2.data_ptr()
    assert w13_c.nbytes == fused_nbytes
    assert w13_args[15] == topk
    assert w13_args[17] is False

    # w2 reads a2q and a2s directly from workspace2 and writes into output
    a2q, a2s, w2_out = w2_args[1], w2_args[5], w2_args[9]
    assert a2q.shape == (R, inter)
    assert a2q.dtype == torch.float8_e4m3fn
    assert a2q.data_ptr() == workspace2.data_ptr()
    assert a2s.shape == (R, inter // 128)
    assert a2s.dtype == torch.float32
    assert a2s.data_ptr() == workspace2.data_ptr() + R * inter
    assert seeded["a2s"].data_ptr() == a2s.data_ptr()
    assert w2_out.data_ptr() == output.data_ptr()
    assert w2_args[15] == 1
    assert w2_args[17] is False


def test_fused_epilogue_apply_rejects_undersized_workspace2():
    inter, hidden, topk, M = 256, 512, 4, 8
    experts = _make_stub_experts(inter=inter, hidden=hidden, num_experts=8)

    output = torch.empty((M, hidden), dtype=torch.bfloat16)
    hidden_states = torch.empty((M, hidden), dtype=torch.float8_e4m3fn)
    a1q_scale = torch.empty((M, hidden // 128), dtype=torch.float32)
    topk_weights = torch.ones((M, topk), dtype=torch.float32)
    topk_ids = torch.zeros((M, topk), dtype=torch.int32)
    tiny_ws2 = torch.empty((1,), dtype=torch.bfloat16)

    fake_epilogue = SimpleNamespace(
        prepare_fused_kernel=MagicMock(
            return_value=torch.tensor([1], dtype=torch.int64)
        ),
        w13_defines=lambda limit: "w13_def",
        w2_defines=lambda k: "w2_def",
    )
    fake_humming_utils = SimpleNamespace(init_humming_launcher=MagicMock())

    with (
        patch.dict(
            "sys.modules",
            {
                "humming": SimpleNamespace(),
                "humming.ops": SimpleNamespace(),
                "humming.ops.utils": fake_humming_utils,
                "vllm.model_executor.layers.fused_moe.experts.humming_dsv41_epilogue": (
                    fake_epilogue
                ),
            },
        ),
        pytest.raises(ValueError, match="workspace2 must be contiguous"),
    ):
        experts.apply(
            output=output,
            hidden_states=hidden_states,
            w1=torch.empty(1),
            w2=torch.empty(1),
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=MoEActivation.SILU,
            global_num_experts=16,
            expert_map=None,
            a1q_scale=a1q_scale,
            a2_scale=None,
            workspace13=torch.empty(0, dtype=torch.bfloat16),
            workspace2=tiny_ws2,
            expert_tokens_meta=None,
            apply_router_weight_on_input=False,
        )
