# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Opt-in compact KV on Hopper with H64 prefill and decode RoPE fusion."""

from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast

import torch

from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.cache import CacheDType
from vllm.forward_context import get_forward_context
from vllm.logger import init_logger
from vllm.model_executor.layers.fusion.quant_activation import QuantizedActivation
from vllm.model_executor.layers.quantization.modelopt import ModelOptLinearMethod
from vllm.model_executor.layers.quantization.online.fp8 import (
    Fp8PerBlockOnlineLinearMethod,
)
from vllm.model_executor.layers.quantization.utils.quant_utils import kFp8Dynamic128Sym
from vllm.models.deepseek_v41.nvidia.flashmla import DeepseekV4FlashMLAAttention
from vllm.models.deepseek_v41.nvidia.ops.o_proj import dsv41_o_proj
from vllm.models.deepseek_v41.nvidia.ops.sm90_megaattn import (
    load_sm90_megaattn,
    load_sm90_prefill,
    sm90_decode,
    sm90_prefill,
)
from vllm.models.deepseek_v41.sparse_mla import DeepseekV4FlashMLABackend
from vllm.utils.deep_gemm import get_tma_aligned_size, is_deep_gemm_e8m0_used

if TYPE_CHECKING:
    from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadata

logger = init_logger(__name__)


def _configure_wo_a_requant(wo_a: torch.nn.Module) -> None:
    """Cast MXFP8 directly to DeepGEMM's final scale grid before BMM repack."""
    method = wo_a.quant_method
    if not isinstance(method, Fp8PerBlockOnlineLinearMethod):
        return
    source = method.requantization_source
    if not isinstance(source, ModelOptLinearMethod):
        return
    if source.ctx.scale_block_size == (32, 32):
        method.use_ue8m0 = is_deep_gemm_e8m0_used()


def _check_wo_a_k128(wo_a: torch.nn.Module, rank: int) -> None:
    """Check the loaded grouped weight, after the quantization backend's repack."""
    weight = wo_a.weight
    scale = getattr(wo_a, "weight_scale", getattr(wo_a, "weight_scale_inv", None))
    if not (
        getattr(wo_a, "weight_block_size", None) in ([128, 128], (128, 128))
        and rank % 128 == 0
        and weight.dtype == torch.float8_e4m3fn
        and weight.shape == (8, rank, 4096)
        and weight.is_contiguous()
        and isinstance(scale, torch.Tensor)
        and scale.dtype == torch.float32
        and scale.shape == (8, rank // 128, 32)
        and scale.device == weight.device
    ):
        raise ValueError(
            "sm90_megaattn_fp8_cast requires [128,128] FP8 E4M3 wo_a weights "
            f"with grouped FP32 scales. Got {wo_a.prefix} {weight.dtype} "
            f"{tuple(weight.shape)} with {type(wo_a.quant_method).__name__}. "
            "For a [32,32] checkpoint, target wo_a with fp8_per_block "
            "in --quantization-config."
        )


class SM90CompactBackend(DeepseekV4FlashMLABackend):
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["nvfp4_ds_mla"]

    @classmethod
    def supports_pcp(cls) -> bool:
        return False


class DeepseekV41SM90MegaAttention(DeepseekV4FlashMLAAttention):
    """Share the packed layout across P and D, including decoder replay."""

    backend_cls = SM90CompactBackend
    supports_sm90_compact_cache = True

    def __init__(self, vllm_config: VllmConfig, **kwargs: Any) -> None:
        super().__init__(vllm_config, **kwargs)
        if (
            (self.n_local_heads, self.head_dim, self.rope_head_dim) != (64, 512, 64)
            or self.window_size % 64
            or (
                self.compress_ratio
                and vllm_config.model_config.hf_config.index_topk % 64
            )
        ):
            raise ValueError(
                "SM90 MegaAttn requires H64, D512, RoPE64 and 64-wide KV tiles"
            )
        extra = vllm_config.additional_config
        target = (
            not self.global_cache_only
            and self.layer_id < vllm_config.model_config.hf_config.num_hidden_layers
        )
        wo_a_is_k128 = isinstance(
            getattr(self.wo_a, "quant_method", None), Fp8PerBlockOnlineLinearMethod
        )
        decode_fusable = not self.global_cache_only and (target or wo_a_is_k128)
        self._fuse_decode = (
            decode_fusable
            and isinstance(extra, dict)
            and extra.get("sm90_megaattn_decode") is True
        )
        self._fuse_prefill = (
            target
            and isinstance(extra, dict)
            and extra.get("sm90_megaattn_prefill") is True
            and self.n_local_groups == 8
            and self.window_size == 128
            and (
                not self.compress_ratio
                or (
                    self.topk_indices_buffer is not None
                    and self.topk_indices_buffer.shape[1] == 512
                )
            )
        )
        self._encoder_prefill = (
            self._fuse_prefill
            and vllm_config.is_dsv41_encoder_only_prefill
            and self._ulysses is None
        )
        self._piecewise_prefill = (
            self._encoder_prefill
            and is_breakable_cudagraph_enabled(vllm_config.compilation_config)
        )
        self._fp8_cast = (
            (target or (decode_fusable and self._fuse_decode))
            and isinstance(extra, dict)
            and extra.get("sm90_megaattn_fp8_cast") is True
        )
        if self._fp8_cast and not (
            self.n_local_groups == 8
            and (self._fuse_prefill or self._fuse_decode)
            and self._einsum_recipe == (1, 128, 128)
        ):
            raise ValueError(
                "sm90_megaattn_fp8_cast needs a supported H64 fusion route "
                "and eight wo_a groups"
            )
        if decode_fusable and self.n_local_groups == 8:
            _configure_wo_a_requant(self.wo_a)
        if self._fuse_prefill:
            load_sm90_prefill(self._fp8_cast)
            logger.info_once(
                "SM90 head-major prefill enabled. "
                "Encoder-only breakable PIECEWISE fusion: %s",
                self._piecewise_prefill,
            )
        load_sm90_megaattn(False)
        if self._fp8_cast:
            load_sm90_megaattn(True)
        logger.info_once(
            "SM90 MegaAttn uses 528/288 B KV records. "
            "Target decode RoPE fusion: %s, K128 FP8 cast: %s",
            self._fuse_decode,
            self._fp8_cast,
        )

    def process_weights_after_loading(self) -> None:
        if self._fp8_cast:
            _check_wo_a_k128(self.wo_a, self.o_lora_rank)

    def _alloc_attn_out(
        self, num_tokens: int, hidden_states: torch.Tensor
    ) -> torch.Tensor | QuantizedActivation:
        if self._fp8_cast and self._rope_route(num_tokens) is not None:
            # Share data and scales across every chunk and any decode prefix.
            data = hidden_states.new_empty(
                (num_tokens, 8, 4096), dtype=torch.float8_e4m3fn
            )
            pitch = get_tma_aligned_size(num_tokens, torch.float32.itemsize)
            scale = hidden_states.new_empty((8, 32, pitch), dtype=torch.float32)
            return QuantizedActivation(
                data,
                scale.permute(2, 0, 1)[:num_tokens],
                torch.bfloat16,
                data.shape,
                kFp8Dynamic128Sym,
            )
        return super()._alloc_attn_out(num_tokens, hidden_states)

    def _rope_route(self, rows: int) -> Literal["prefill", "decode"] | None:
        if not (self._fuse_decode or self._fuse_prefill):
            return None
        context = get_forward_context()
        metadata = context.attn_metadata
        if not isinstance(metadata, dict):
            return None
        swa = cast(
            "DeepseekSparseSWAMetadata | None",
            metadata.get(self.swa_cache_layer.prefix),
        )
        if swa is None or not rows:
            return None
        if not self._fp8_cast and self.wo_a.weight.dtype != torch.bfloat16:
            return None
        mode = context.cudagraph_runtime_mode
        if mode == CUDAGraphMode.PIECEWISE:
            # The two captured segments always pass raw Q and consume grouped
            # O. Only the intervening eager break sees each replay's D/P split.
            return "prefill" if self._piecewise_prefill else None
        if mode == CUDAGraphMode.NONE and self._encoder_prefill:
            # Runner V2 calls the model with NONE inside an outer FULL capture.
            return None if torch.cuda.is_current_stream_capturing() else "prefill"
        if (
            self._fuse_decode
            and swa.num_prefill_tokens == 0
            and swa.num_decode_tokens == rows
        ):
            return "decode"
        if (
            self._fuse_prefill
            and mode == CUDAGraphMode.NONE
            and swa.num_decode_tokens == 0
            and swa.num_prefill_tokens == rows
        ):
            return "prefill"
        return None

    def _output_by_token(
        self,
        output: torch.Tensor,
        positions: torch.Tensor,
        swa_metadata: "DeepseekSparseSWAMetadata",
    ) -> torch.Tensor:
        if self._rope_route(positions.shape[0]) != "prefill":
            return output
        # Build [N, 8, 4096] from the full group-major buffer *before* the
        # base class slices off D decode rows. Every chunk keeps N as its pitch.
        by_token = output.view(8, output.shape[0], 4096).transpose(0, 1)
        live = swa_metadata.num_decode_tokens + swa_metadata.num_prefill_tokens
        if live < output.shape[0]:
            by_token[live:].zero_()
        return by_token

    def _fused_qnorm_rope_kv_insert(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        positions: torch.Tensor,
        attn_metadata: Any,
    ) -> torch.Tensor:
        if self._rope_route(positions.shape[0]) is None:
            return super()._fused_qnorm_rope_kv_insert(q, kv, positions, attn_metadata)
        # Q is already normalized before wq_b. Only publish KV here, leaving
        # Q in head-major order for the SM90 kernel to rotate on load.
        swa = attn_metadata[self.swa_cache_layer.prefix]
        torch.ops._C.fused_deepseek_v4_kv_rope_insert(
            kv,
            self.swa_cache_layer.kv_cache,
            swa.slot_mapping,
            positions,
            self.rotary_emb.cos_sin_cache,
            swa.block_size,
            None,
            True,
        )
        return q

    def _decode_with_indices(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        kv_cache: torch.Tensor | None,
        swa_metadata: "DeepseekSparseSWAMetadata",
        topk_indices: torch.Tensor | None,
        topk_lens: torch.Tensor | None,
        output: torch.Tensor,
        out_scale: torch.Tensor | None = None,
    ) -> None:
        indices = swa_metadata.decode_swa_indices
        lengths = swa_metadata.decode_swa_lens
        assert indices is not None and lengths is not None
        route = self._rope_route(positions.shape[0])
        # Only grouped BF16 on P needs a transpose for single-token misses.
        reorder = route == "prefill" and out_scale is None
        decode_out = torch.empty_like(q) if reorder else output
        sm90_decode(
            q,
            self.swa_cache_layer.kv_cache,
            indices.view(q.shape[0], -1),
            lengths,
            kv_cache,
            topk_indices,
            topk_lens,
            self.attn_sink,
            positions,
            self.rotary_emb.cos_sin_cache,
            decode_out,
            fuse_rope=route is not None,
            out_scale=out_scale,
        )
        if reorder:
            output.copy_(decode_out.view(q.shape[0], 8, 4096))

    def _prefill_chunk(
        self,
        q: torch.Tensor,
        positions: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        lengths: torch.Tensor,
        output: torch.Tensor,
        chunk: slice,
        out_scale: torch.Tensor | None = None,
    ) -> None:
        if self._rope_route(positions.shape[0]) != "prefill":
            assert out_scale is None
            return super()._prefill_chunk(
                q, positions, kv, indices, lengths, output, chunk
            )
        sm90_prefill(
            q[chunk],
            kv,
            indices,
            lengths,
            self.attn_sink,
            positions[chunk],
            self.rotary_emb.cos_sin_cache,
            output[chunk] if out_scale is not None else output[chunk].transpose(0, 1),
            out_scale=out_scale[chunk] if out_scale is not None else None,
        )

    def _o_proj(
        self, attn_out: torch.Tensor | QuantizedActivation, positions: torch.Tensor
    ) -> torch.Tensor:
        if isinstance(attn_out, QuantizedActivation):
            return dsv41_o_proj(self, attn_out, positions)
        route = self._rope_route(positions.shape[0])
        if route is None:
            return super()._o_proj(attn_out, positions)
        # The final store (or split merge) already applied inverse RoPE.
        n, groups, rank = attn_out.shape[0], self.n_local_groups, self.o_lora_rank
        x = (
            attn_out.view(groups, n, -1)
            if route == "prefill"
            else attn_out.view(n, groups, -1).transpose(0, 1)
        )
        weight = self.wo_a.weight.view(groups, rank, -1)
        z = attn_out.new_empty((n, groups, rank))
        torch.bmm(x, weight.transpose(1, 2), out=z.transpose(0, 1))
        return self._wo_b_proj(z.flatten(1))
