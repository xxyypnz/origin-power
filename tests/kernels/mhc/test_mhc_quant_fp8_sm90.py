# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Bit-exact tests for SM90 fused mHC / Q-KV RMSNorm + K128 UE8M0 FP8 quant."""

import pytest
import torch

from vllm.model_executor.kernels.mhc.triton import (
    mhc_post_collapse_rms_norm_quant_fp8_triton,
    mhc_post_collapse_rms_norm_triton,
)
from vllm.model_executor.layers.quantization.utils.fp8_utils import (
    per_token_group_quant_fp8,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8Dynamic128Sym
from vllm.models.common.ops.fused_qk_rmsnorm import fused_q_kv_rmsnorm
from vllm.models.deepseek_v41.common.ops.query_quant import (
    fused_q_kv_rmsnorm_quant_k128,
)
from vllm.platforms import current_platform

pytestmark = pytest.mark.skipif(
    not (
        current_platform.is_cuda() and current_platform.is_device_capability_family(90)
    ),
    reason="Requires Hopper SM90 CUDA GPU",
)


@pytest.mark.parametrize("write_bf16", [True, False])
@pytest.mark.parametrize("num_tokens", [32, 35, 128, 512])
def test_mhc_post_collapse_rms_norm_quant_fp8_bit_exact(
    write_bf16: bool, num_tokens: int
) -> None:
    torch.manual_seed(0)
    H = 5120
    device = "cuda"
    residual = torch.randn(num_tokens, 4, H, device=device, dtype=torch.bfloat16)
    sublayer_out = torch.randn(num_tokens, H, device=device, dtype=torch.bfloat16)
    post_mix = torch.rand(num_tokens, 4, 1, device=device, dtype=torch.float32) * 2.0
    comb_mix = torch.rand(num_tokens, 4, 4, device=device, dtype=torch.float32) * 0.25
    pre_mix = torch.rand(num_tokens, 4, device=device, dtype=torch.float32) * 0.5
    weight = torch.randn(H, device=device, dtype=torch.bfloat16)

    res_ref, out_ref = mhc_post_collapse_rms_norm_triton(
        residual, sublayer_out, post_mix, comb_mix, pre_mix, weight, 1e-6
    )
    q_ref, s_ref = per_token_group_quant_fp8(
        out_ref,
        group_size=128,
        column_major_scales=True,
        tma_aligned_scales=True,
        use_ue8m0=True,
    )

    res_f, out_f, qa_f = mhc_post_collapse_rms_norm_quant_fp8_triton(
        residual,
        sublayer_out,
        post_mix,
        comb_mix,
        pre_mix,
        weight,
        1e-6,
        write_bf16=write_bf16,
    )
    assert torch.equal(res_f, res_ref)
    assert out_f.is_contiguous()
    if write_bf16:
        assert torch.equal(out_f, out_ref)
    assert qa_f.quant_key == kFp8Dynamic128Sym
    assert qa_f.scale.stride() == s_ref.stride()
    assert torch.equal(qa_f.scale, s_ref)
    assert torch.equal(qa_f.data.view(torch.uint8), q_ref.view(torch.uint8))


@pytest.mark.parametrize("num_tokens", [32, 35, 128, 512])
def test_fused_q_kv_rmsnorm_quant_k128_bit_exact(num_tokens: int) -> None:
    torch.manual_seed(1)
    Q_SIZE, KV_SIZE = 1280, 512
    device = "cuda"
    qr_kv = torch.randn(num_tokens, Q_SIZE + KV_SIZE, device=device, dtype=torch.bfloat16)
    qr, kv = qr_kv.split([Q_SIZE, KV_SIZE], dim=-1)
    qw = torch.randn(Q_SIZE, device=device, dtype=torch.bfloat16)
    kvw = torch.randn(KV_SIZE, device=device, dtype=torch.bfloat16)

    qr_ref, kv_ref = fused_q_kv_rmsnorm(qr, kv, qw, kvw, 1e-6)
    q_ref, s_ref = per_token_group_quant_fp8(
        qr_ref,
        group_size=128,
        column_major_scales=True,
        tma_aligned_scales=True,
        use_ue8m0=True,
    )

    qa_f, kv_f = fused_q_kv_rmsnorm_quant_k128(qr, kv, qw, kvw, 1e-6)
    assert torch.equal(kv_f, kv_ref)
    assert qa_f.quant_key == kFp8Dynamic128Sym
    assert qa_f.scale.stride() == s_ref.stride()
    assert torch.equal(qa_f.scale, s_ref)
    assert torch.equal(qa_f.data.view(torch.uint8), q_ref.view(torch.uint8))
