# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SM90/SM100 GC MoE with MXFP4 routed and fused FP8 shared experts."""

import os
from pathlib import Path
from typing import Any, ClassVar

import torch
from torch import nn

import vllm.envs as envs
from vllm.config import VllmConfig
from vllm.distributed import get_ep_group
from vllm.distributed.eplb.eplb_state import EplbLayerState
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.deep_gemm_mega_moe import (
    MEGA_MOE_MXFP4,
    MEGA_MOE_MXFP4_SM90,
    DeepGemmMegaMoEExperts,
    MegaMoEWeightSpec,
    _linear_weight_scale,
)
from vllm.model_executor.layers.fused_moe.eplb_triton import eplb_map_and_record
from vllm.model_executor.layers.fused_moe.prepare_megamoe import (
    _eplb_kernel_args,
    prepare_megamoe_inputs,
)
from vllm.platforms import current_platform
from vllm.triton_utils import tl, triton

logger = init_logger(__name__)

# Bundled CUDA >= 13.2 ptxas fallback paths when /usr/local/cuda/bin/ptxas is
# older (e.g. CUDA 13.0) while CuTe DSL emits PTX 9.1.
_BUNDLED_PTXAS_CANDIDATES = (
    "/usr/local/lib/python3.12/dist-packages/nvidia/cu13/bin/ptxas",
    "/usr/local/lib/python3.12/dist-packages/tokenspeed_triton/backends/nvidia/bin/ptxas",
    "/usr/local/lib/python3.12/dist-packages/triton/backends/nvidia/bin/ptxas-blackwell",
)

# Clean SM90 token-bound buckets aligned with SM90 role tile_m regimes (8, 24,
# 32, 64). Bucketing keeps compiled role-cubin count <= 14 across all CUDA
# graph capture sizes and eager batches, and guarantees identical bounds during
# warmup and stream capture.
_GC_SM90_BOUNDS = (1, 2, 4, 8, 16, 32, 64, 96, 128, 192, 256, 384, 512)


def _ensure_gc_moe_ptxas() -> None:
    if os.environ.get("GC_MOE_PTXAS"):
        return
    for candidate in _BUNDLED_PTXAS_CANDIDATES:
        p = Path(candidate)
        if p.is_file() and os.access(p, os.X_OK):
            os.environ["GC_MOE_PTXAS"] = candidate
            logger.info_once("gc_moe: using bundled ptxas at %s", candidate)
            return


@triton.jit
def _gc_prepare_inputs_kernel(
    X,
    IDS,
    WEIGHTS,
    IS_PADDING,
    ROUTED,
    ROUTED_SF,
    SHARED,
    SHARED_SF,
    OUT_IDS,
    OUT_WEIGHTS,
    logical_to_physical,
    replica_count,
    expert_load,
    record_enabled,
    num_unpadded_tokens,
    num_logical,
    map_stride,
    num_physical,
    HIDDEN: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
    X_STRIDE: tl.constexpr,
    IDS_STRIDE: tl.constexpr,
    WEIGHTS_STRIDE: tl.constexpr,
    IDS_INNER_STRIDE: tl.constexpr,
    WEIGHTS_INNER_STRIDE: tl.constexpr,
    IS_PADDING_STRIDE: tl.constexpr,
    NATIVE_QUANT: tl.constexpr,
    GROUPS: tl.constexpr,
):
    blocks_per_row = tl.cdiv(HIDDEN // 128, GROUPS)
    block = tl.program_id(0)
    row = (block // blocks_per_row).to(tl.int64)
    column = block % blocks_per_row
    groups = column * GROUPS + tl.arange(0, GROUPS)
    shared_groups = groups[:, None] * 4 + tl.arange(0, 4)[None, :]
    offsets = shared_groups[:, :, None] * 32 + tl.arange(0, 32)[None, None, :]
    valid = offsets < HIDDEN
    values = tl.load(X + row * X_STRIDE + offsets, valid, 0).to(tl.float32)
    maxima = tl.maximum(tl.max(tl.abs(values), 2), 1e-4)
    routed_max = tl.max(maxima, 1)
    # Match the native CUDA and noncontiguous Triton quantizers' rounding.
    if NATIVE_QUANT:
        routed_scale = tl.math.div_rn(routed_max, 448.0)
        shared_scale = tl.math.div_rn(maxima, 448.0)
    else:
        routed_scale = routed_max * (1.0 / 448.0)
        shared_scale = maxima * (1.0 / 448.0)
    bits = shared_scale.to(tl.uint32, bitcast=True)
    # Round positive K32 scales up to powers of two, clamped to finite UE8M0.
    exp = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).to(tl.uint32)
    exp = tl.minimum(tl.maximum(exp, 1), 254)
    shared_scale = (exp << 23).to(tl.float32, bitcast=True)
    if NATIVE_QUANT:
        routed_values = values * tl.math.div_rn(1.0, routed_scale)[:, None, None]
        shared_values = values * tl.math.div_rn(1.0, shared_scale)[:, :, None]
    else:
        routed_values = values / routed_scale[:, None, None]
        shared_values = values / shared_scale[:, :, None]
    tl.store(ROUTED + row * HIDDEN + offsets, tl.clamp(routed_values, -448, 448), valid)
    tl.store(SHARED + row * HIDDEN + offsets, tl.clamp(shared_values, -448, 448), valid)
    tl.store(
        ROUTED_SF + row * (HIDDEN // 128) + groups,
        routed_scale,
        groups < HIDDEN // 128,
    )
    tl.store(
        SHARED_SF + row * (HIDDEN // 32) + shared_groups,
        shared_scale,
        shared_groups < HIDDEN // 32,
    )
    if column == 0:
        routes = tl.arange(0, BLOCK_TOPK)
        route_mask = routes < TOP_K
        ids = tl.load(
            IDS + row * IDS_STRIDE + routes * IDS_INNER_STRIDE,
            route_mask,
            -1,
        ).to(tl.int64)
        weights = tl.load(
            WEIGHTS + row * WEIGHTS_STRIDE + routes * WEIGHTS_INNER_STRIDE,
            route_mask,
            0.0,
        ).to(tl.float32)
        if IS_PADDING is not None:
            row_is_padding = tl.load(IS_PADDING + row * IS_PADDING_STRIDE)
            ids = tl.where(row_is_padding, -1, ids)
            weights = tl.where(row_is_padding, 0.0, weights)
        if logical_to_physical is not None:
            ids = eplb_map_and_record(
                ids,
                row,
                route_mask,
                logical_to_physical,
                replica_count,
                num_logical,
                map_stride,
                expert_load,
                num_physical,
                record_enabled,
                num_unpadded_tokens,
            )
        tl.store(OUT_IDS + row * TOP_K + routes, ids, route_mask)
        tl.store(OUT_WEIGHTS + row * TOP_K + routes, weights, route_mask)


def _prepare_gc_inputs(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    buffer: Any,
    is_padding: torch.Tensor | None = None,
    eplb_state: EplbLayerState | None = None,
) -> None:
    tokens, hidden = hidden_states.shape
    if not tokens:
        return
    assert hidden_states.stride(-1) == 1
    top_k = topk_ids.shape[1]
    groups = 4
    _gc_prepare_inputs_kernel[(tokens * triton.cdiv(hidden // 128, groups),)](
        hidden_states,
        topk_ids,
        topk_weights,
        is_padding,
        buffer.x,
        buffer.x_sf,
        buffer.shared_l1_acts,
        buffer.shared_l1_acts_sf,
        buffer.topk_idx,
        buffer.topk_weights,
        *_eplb_kernel_args(eplb_state),
        hidden,
        top_k,
        triton.next_power_of_2(top_k),
        hidden_states.stride(0),
        topk_ids.stride(0),
        topk_weights.stride(0),
        topk_ids.stride(1),
        topk_weights.stride(1),
        is_padding.stride(0) if is_padding is not None else 0,
        hidden_states.is_contiguous(),
        groups,
        num_warps=1,
    )


def _bucket_sm90_bound(tokens: int, capacity: int) -> int:
    tokens = max(1, min(capacity, tokens))
    for b in _GC_SM90_BOUNDS:
        if b >= tokens and b <= capacity:
            return b
    return capacity


def _get_num_tokens_bound(num_tokens: int, capacity: int) -> int:
    tokens = num_tokens
    if is_forward_context_available():
        metadata = get_forward_context().dp_metadata
        if metadata is not None:
            tokens = int(metadata.num_tokens_across_dp_cpu.max().item())
    return _bucket_sm90_bound(tokens, capacity)


def _prepare_gc_inputs_sm100(
    hidden_states: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    buffer: Any,
    is_padding: torch.Tensor | None = None,
    eplb_state: EplbLayerState | None = None,
) -> None:
    import gc_moe

    tokens = hidden_states.shape[0]
    block_m = gc_moe.get_block_m_for_gc_moe(
        buffer.group.size(),
        buffer.num_experts,
        buffer.num_max_tokens_per_rank,
        tokens,
        buffer.num_topk,
    )
    prepare_megamoe_inputs(
        hidden_states,
        topk_weights,
        topk_ids,
        buffer.x[:tokens],
        buffer.x_sf[:tokens],
        buffer.topk_idx[:tokens],
        buffer.topk_weights[:tokens],
        is_padding=is_padding,
        shared_x_sf=buffer.shared_l1_acts_sf,
        shared_block_m=block_m,
        eplb_state=eplb_state,
    )


def _pack_gc_sm100_weights(weights):
    """Pack original row/K32 scales before GC interleaves and tiles weights."""
    data, scales = weights
    if scales.dtype == torch.float32:
        mantissa, exponent = torch.frexp(scales)
        if not torch.all((mantissa == 0.5) & (exponent >= -126) & (exponent <= 128)):
            raise ValueError(
                "SM100 GC shared weight scales must be exact finite UE8M0 powers "
                "of two; arbitrary FP32 scales require weight requantization"
            )
        scales = (exponent + 126).to(torch.uint8)
    scales = scales.contiguous().view(torch.int32)
    packed = torch.empty(
        (*scales.shape[:-2], scales.shape[-1], scales.shape[-2]),
        dtype=torch.int32,
        device=scales.device,
    ).transpose(-1, -2)
    packed.copy_(scales)
    return data, packed


class GcMoEExperts(DeepGemmMegaMoEExperts):
    """Reuse native model/loading contracts with GC-owned layouts and launches.

    Workspaces are shared across layers on the worker's execution stream.
    Supports single-node linear EP with fused FP8 shared experts, EPLB
    (including redundant experts and in-place rebalancing), and padding skip.
    """

    _symm_buffers: ClassVar[dict[tuple, Any]] = {}
    _synchronized_ep_groups: ClassVar[set[tuple[int, int]]] = set()

    def __init__(self, vllm_config: VllmConfig, **kwargs):
        parallel = vllm_config.parallel_config
        if (
            parallel.use_ubatching
            or parallel.expert_placement_strategy != "linear"
            or parallel.nnodes != 1
            or parallel.data_parallel_size != parallel.data_parallel_size_local
        ):
            raise ValueError(
                "gc_moe requires single-node linear EP without ubatching"
            )
        if vllm_config.weight_transfer_config is not None:
            raise ValueError("gc_moe does not support runtime weight transfer")
        _ensure_gc_moe_ptxas()
        import gc_moe

        self._gc = gc_moe
        self._prepared = False
        super().__init__(vllm_config, **kwargs)
        self._is_sm90 = current_platform.is_device_capability(
            90,
            device_id=self.w13_weight.device.index
            if self.w13_weight.device.index is not None
            else torch.accelerator.current_device_index(),
        )
        if self.weight_format not in (MEGA_MOE_MXFP4, MEGA_MOE_MXFP4_SM90):
            raise ValueError("gc_moe requires MXFP4 routed weights")
        if (
            self.activation.name != "swiglu"
            or self.activation.beta != 0.0
            or self.activation.alpha <= 0.0
            or (self._is_sm90 and self.activation.alpha != 1.0)
        ):
            raise ValueError(
                "gc_moe requires swiglu with beta=0 and positive alpha; "
                "SM90 additionally requires alpha=1"
            )

    @staticmethod
    def check_supported(device, hidden_size, intermediate_size, weight_format=None):
        device_id = (
            device.index
            if device.index is not None
            else torch.accelerator.current_device_index()
        )
        if current_platform.is_device_capability(90, device_id=device_id):
            supported = (
                512 <= hidden_size <= 8192
                and hidden_size % 512 == 0
                and 256 <= intermediate_size <= 4096
                and intermediate_size % 256 == 0
            )
        elif current_platform.is_device_capability_family(100, device_id=device_id):
            supported = (
                hidden_size > 0
                and hidden_size % 256 == 0
                and 0 < intermediate_size <= 4096
                and intermediate_size % 128 == 0
            )
        else:
            raise NotImplementedError("gc_moe requires SM90 or SM100-family GPUs")
        if not supported:
            raise ValueError("Unsupported gc_moe hidden or intermediate size")

    @staticmethod
    def _sm90_fp4_shard(src: torch.Tensor, is_scale: bool) -> torch.Tensor:
        """Keep raw MXFP4 bytes/scales intact for gc_moe's post-load transform."""
        return src

    def _fusable_shared_experts(self, shared_experts):
        if shared_experts is None:
            raise ValueError("gc_moe requires fused, unsharded FP8 shared experts")
        gate, down = shared_experts.gate_up_proj, shared_experts.down_proj
        shared_size = down.weight.shape[-1]
        for linear in (gate, down):
            sf = _linear_weight_scale(linear)
            if (
                linear.weight.dtype != torch.float8_e4m3fn
                or sf is None
                or sf.ndim != 2
                or sf.dtype not in (torch.float32, torch.uint8, torch.float8_e8m0fnu)
            ):
                raise ValueError("gc_moe shared experts require block-scaled FP8")
        if (
            tuple(gate.weight.shape) != (2 * shared_size, self.hidden_size)
            or tuple(down.weight.shape) != (self.hidden_size, shared_size)
            or shared_size % self.intermediate_size
        ):
            raise ValueError("gc_moe shared expert weights must be unsharded")
        return shared_size // self.intermediate_size, MegaMoEWeightSpec(
            torch.float8_e4m3fn, scale_group_k=32, scale_dtype=torch.float32
        )

    def _register_weight(self, name, shape, spec):
        *outer, n, k = shape
        self.register_parameter(
            f"{name}_weight",
            nn.Parameter(
                torch.zeros(*outer, n, k // spec.values_per_element, dtype=spec.dtype),
                requires_grad=False,
            ),
        )
        scale_dtype = torch.float32 if name.startswith("shared_") else torch.uint8
        self.register_parameter(
            f"{name}_weight_scale",
            nn.Parameter(
                torch.zeros(*outer, n, k // 32, dtype=scale_dtype), requires_grad=False
            ),
        )

    def _load_weight(self, dst, src, shard_id, is_scale):
        if self._prepared:
            raise RuntimeError("gc_moe weights cannot be reloaded after preparation")
        if shard_id not in ("w1", "w2", "w3"):
            raise ValueError(f"Unsupported expert shard {shard_id}")
        if shard_id != "w2":
            half = dst.shape[0] // 2
            dst = dst[:half] if shard_id == "w1" else dst[half:]
        if is_scale:
            if dst.dtype == torch.float32:
                if src.dtype in (torch.uint8, torch.float8_e8m0fnu):
                    src = src.view(torch.float8_e8m0fnu).float()
                else:
                    src = src.float()
            else:
                if src.dtype not in (torch.uint8, torch.float8_e8m0fnu):
                    raise ValueError("gc_moe routed scales must be UE8M0")
                src = src.view(torch.uint8)
            if dst.shape[0] % src.shape[0] or dst.shape[1] % src.shape[1]:
                raise ValueError("Checkpoint scales do not tile gc_moe weights")
            src = src.repeat_interleave(dst.shape[0] // src.shape[0], 0)
            src = src.repeat_interleave(dst.shape[1] // src.shape[1], 1)
        else:
            src = src.view(dst.dtype)
        if src.shape != dst.shape:
            raise ValueError(f"gc_moe shard shape {src.shape} != {dst.shape}")
        dst.copy_(src)

    def get_symm_buffer(self):
        group = get_ep_group().device_group
        key = (
            self._is_sm90,
            id(group),
            torch.accelerator.current_device_index(),
            self.num_experts,
            self.max_num_tokens,
            self.top_k,
            self.hidden_size,
            self.intermediate_size,
            self.num_shared_experts,
        )
        if key not in self._symm_buffers:
            allocate = (
                self._gc.get_symm_buffer_for_gc_moe_sm90
                if self._is_sm90
                else self._gc.get_symm_buffer_for_gc_moe
            )
            self._symm_buffers[key] = allocate(
                group,
                self.num_experts,
                self.max_num_tokens,
                self.top_k,
                self.hidden_size,
                self.intermediate_size,
                num_shared_experts=self.num_shared_experts,
            )
        return self._symm_buffers[key]

    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        """Convert loaded weights once, before any graph captures their pointers."""
        if self._prepared or self.w13_weight.is_meta:
            return
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("Warm up gc_moe before CUDA Graph capture")
        shared = (self._kernel_weights("shared_l1"), self._kernel_weights("shared_l2"))
        if self._is_sm90:
            convert = self._gc.transform_weights_for_gc_moe_sm90
            routed_weights = convert(self.l1_weights, self.l2_weights)
            shared_weights = convert(*shared, shared_recipe=(1, 1, 32))
        else:
            convert = self._gc.transform_weights_for_gc_moe
            routed_weights = convert(
                _pack_gc_sm100_weights(self.l1_weights),
                _pack_gc_sm100_weights(self.l2_weights),
            )
            shared_weights = convert(*map(_pack_gc_sm100_weights, shared))
        # Replace parameter storage in-place so raw weights are freed and EPLB
        # get_expert_weights() / in-place rebalancing operates directly on the
        # transformed GC tensors at stable GPU addresses.
        for name, values in zip(
            ("w13", "w2", "shared_l1", "shared_l2"),
            (*routed_weights, *shared_weights),
        ):
            getattr(self, f"{name}_weight").data = values[0]
            getattr(self, f"{name}_weight_scale").data = values[1]
        self._routed_weights = (
            (self.w13_weight.data, self.w13_weight_scale.data),
            (self.w2_weight.data, self.w2_weight_scale.data),
        )
        self._shared_weights = (
            (self.shared_l1_weight.data, self.shared_l1_weight_scale.data),
            (self.shared_l2_weight.data, self.shared_l2_weight_scale.data),
        )
        self._new_shared_weights.clear()
        self._new_shared_scales.clear()
        self.get_symm_buffer()
        self._prepared = True
        logger.info_once(
            "gc_moe: initialized SM%s fused-SE backend (E=%d, local=%d, top_k=%d, "
            "max_tokens=%d, eplb_redundant=%d)",
            "90" if self._is_sm90 else "100",
            self.num_experts,
            self.num_local_experts,
            self.top_k,
            self.max_num_tokens,
            self.num_experts - self.num_logical_experts,
        )

    def get_expert_weights(self) -> list[torch.Tensor]:
        if not self._prepared and not self.w13_weight.is_meta:
            self.process_weights_after_loading()
        return super().get_expert_weights()

    def forward(self, hidden_states, topk_weights, topk_ids, shared_experts=None):
        if shared_experts is not None:
            raise ValueError("gc_moe owns the fused shared expert")
        if hidden_states.dtype != torch.bfloat16:
            raise ValueError("gc_moe requires BF16 hidden states")
        tokens = hidden_states.shape[0]
        if tokens > self.max_num_tokens:
            raise ValueError(
                f"gc_moe token count {tokens} exceeds workspace capacity "
                f"{self.max_num_tokens}"
            )
        self.process_weights_after_loading()
        self._synchronize_first_launch()
        buffer = self.get_symm_buffer()

        is_padding = None
        if envs.VLLM_MOE_SKIP_PADDING and is_forward_context_available():
            is_padding = get_forward_context().is_padding
            if is_padding is not None:
                is_padding = is_padding[:tokens]

        if self.capture_fn is not None:
            self.capture_fn(topk_ids)

        kwargs: dict[str, int | float]
        if self._is_sm90:
            _prepare_gc_inputs(
                hidden_states,
                topk_weights,
                topk_ids,
                buffer,
                is_padding=is_padding,
                eplb_state=self.eplb_state,
            )
            launch = self._gc.sm90_fp8_fp4_gc_moe
            kwargs = dict(
                num_tokens_bound=_get_num_tokens_bound(
                    tokens, buffer.num_max_tokens_per_rank
                )
            )
        else:
            _prepare_gc_inputs_sm100(
                hidden_states,
                topk_weights,
                topk_ids,
                buffer,
                is_padding=is_padding,
                eplb_state=self.eplb_state,
            )
            launch = self._gc.fp8_fp4_gc_moe
            kwargs = dict(activation_alpha=self.activation.alpha)
        output = torch.empty_like(hidden_states, dtype=torch.bfloat16)
        launch(
            output,
            *self._routed_weights,
            buffer,
            shared_l1_weights=self._shared_weights[0],
            shared_l2_weights=self._shared_weights[1],
            shared_recipe=(1, 1, 32),
            activation_clamp=self.activation.clamp,
            fast_math=self.fast_math,
            **kwargs,
        )
        return output
