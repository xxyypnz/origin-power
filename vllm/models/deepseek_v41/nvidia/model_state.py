# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn

from vllm.compilation.breakable_cudagraph import is_breakable_cudagraph_enabled
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.distributed.kv_transfer import (
    get_kv_transfer_group,
    has_kv_transfer_group,
)
from vllm.distributed.kv_transfer.kv_connector.v1.base import SidecarBlobKey
from vllm.distributed.parallel_state import get_dp_group, get_pcp_group, get_pp_group
from vllm.forward_context import (
    BatchDescriptor,
    DPMetadata,
    ForwardContext,
    create_forward_context,
    override_forward_context,
)
from vllm.logger import init_logger
from vllm.models.common import dsv41_handoff, dsv41_swa_ckpt
from vllm.models.deepseek_v41.decoder_replay_layers import (
    DecoderReplayLayers,
    ReplayBatch,
)
from vllm.models.deepseek_v41.nvidia.decoder_replay_cudagraph import (
    DecoderReplayCudaGraphManager,
)
from vllm.models.deepseek_v41.sparse_mla import DeepseekV4SparseMLAMetadataBuilder
from vllm.triton_utils import tl, triton
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWAMetadataBuilder
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.core.sched.output import NewRequestData
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    KVCacheConfig,
    UniformTypeKVCacheSpecs,
    is_hisparse_resident_spec,
)
from vllm.v1.worker.dp_utils import should_skip_dp_coordination
from vllm.v1.worker.gpu.attn_utils import build_slot_mappings_by_layer
from vllm.v1.worker.gpu.block_table import BlockTables
from vllm.v1.worker.gpu.buffer_utils import UvaBufferPool, _load_ptr
from vllm.v1.worker.gpu.cudagraph_utils import BatchExecutionDescriptor
from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
from vllm.v1.worker.gpu.mm.encoder_cache import EncoderCache
from vllm.v1.worker.gpu.model_states.default import DefaultModelState
from vllm.v1.worker.gpu.model_states.interface import ModelSpecificAttnMetadata
from vllm.v1.worker.gpu.states import RequestState
from vllm.v1.worker.utils import AttentionGroup


@triton.jit
def _gather_lookback_kernel(
    lookback_ptr,
    idx_mapping_ptr,
    query_start_loc_ptr,
    positions_ptr,
    all_token_ids_ptr,
    all_token_ids_stride,
    num_reqs,
    DEPTH: tl.constexpr,
    BLOCK_DEPTH: tl.constexpr,
):
    # One program per lookback row; rows past the batch are filled with -1.
    batch_idx = tl.program_id(0)
    in_batch = batch_idx < num_reqs
    req_state_idx = tl.load(idx_mapping_ptr + batch_idx, mask=in_batch, other=0)
    begin = tl.load(query_start_loc_ptr + batch_idx, mask=in_batch, other=0)
    end = tl.load(query_start_loc_ptr + batch_idx + 1, mask=in_batch, other=0)
    in_batch = in_batch & (end > begin)
    num_computed = tl.load(positions_ptr + begin, mask=in_batch, other=0)

    offs = tl.arange(0, BLOCK_DEPTH)
    pos = num_computed - 1 - offs
    valid = in_batch & (offs < DEPTH) & (pos >= 0)
    ids = tl.load(
        all_token_ids_ptr + req_state_idx.to(tl.int64) * all_token_ids_stride + pos,
        mask=valid,
        other=-1,
    )
    tl.store(lookback_ptr + batch_idx * DEPTH + offs, ids, mask=offs < DEPTH)


@triton.jit
def _pad_replayed_slots_kernel(
    slot_mappings_ptr,  # [num_groups, num_tokens_padded]
    group_stride,
    cacheable_groups_ptr,  # [NUM_GROUPS] indices of the prefix-cacheable groups
    query_start_loc_ptr,  # [num_reqs + 1]
    positions_ptr,  # [num_tokens]
    replay_start_ptr,  # [num_reqs]
    window,
    pad_slot_id,
    NUM_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    req = tl.program_id(0)
    start = tl.load(replay_start_ptr + req)
    if start == 0:
        return
    begin = tl.load(query_start_loc_ptr + req)
    end = tl.load(query_start_loc_ptr + req + 1)
    for tok in range(begin, end, BLOCK):
        offs = tok + tl.arange(0, BLOCK)
        pos = tl.load(positions_ptr + offs, mask=offs < end, other=0)
        replayed = (offs < end) & (pos >= start) & (pos < start + window)
        for i in tl.static_range(NUM_GROUPS):
            group = tl.load(cacheable_groups_ptr + i)
            tl.store(
                slot_mappings_ptr + group * group_stride + offs,
                pad_slot_id,
                mask=replayed,
            )


@triton.jit
def _gather_replay_batch_kernel(
    query_start_loc_ptr,  # [num_reqs + 1]
    dropped_before_ptr,  # [num_reqs + 1] rows trimmed before each boundary
    seq_lens_ptr,  # [num_reqs]
    replay_start_ptr,  # [num_reqs] the encoder-side replay start
    positions_ptr,
    slot_mappings_ptr,  # [num_groups, num_tokens]
    slot_mappings_stride,
    rows_ptr,  # out: [num_kept] batch row of every kept row
    kept_query_start_loc_ptr,  # out: [num_reqs + 1]
    kept_positions_ptr,  # out: [num_kept]
    kept_slot_mappings_ptr,  # out: [num_groups, num_kept]
    kept_slot_mappings_stride,
    kept_kv_start_ptr,  # out: [num_reqs]
    window,
    NUM_GROUPS: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """One program per request: its kept rows are the last ones before its
    boundary, and land at that boundary minus the rows trimmed before it."""
    req = tl.program_id(0)
    begin = tl.load(query_start_loc_ptr + req)
    end = tl.load(query_start_loc_ptr + req + 1)
    kept_begin = begin - tl.load(dropped_before_ptr + req)
    kept_end = end - tl.load(dropped_before_ptr + req + 1)
    if req == 0:
        tl.store(kept_query_start_loc_ptr, kept_begin)
    tl.store(kept_query_start_loc_ptr + req + 1, kept_end)

    # A trimmed request holds no replay-layer window KV below its kept rows.
    kv_start = tl.load(replay_start_ptr + req)
    if kept_end - kept_begin < end - begin:
        kv_start = tl.maximum(kv_start, tl.load(seq_lens_ptr + req) - window)
    tl.store(kept_kv_start_ptr + req, kv_start)

    first_row = end - (kept_end - kept_begin)
    for tok in range(kept_begin, kept_end, BLOCK):
        offs = tok + tl.arange(0, BLOCK)
        mask = offs < kept_end
        row = first_row + (offs - kept_begin)
        tl.store(rows_ptr + offs, row.to(tl.int64), mask=mask)
        tl.store(
            kept_positions_ptr + offs,
            tl.load(positions_ptr + row, mask=mask),
            mask=mask,
        )
        for g in tl.static_range(NUM_GROUPS):
            tl.store(
                kept_slot_mappings_ptr + g * kept_slot_mappings_stride + offs,
                tl.load(slot_mappings_ptr + g * slot_mappings_stride + row, mask=mask),
                mask=mask,
            )


@triton.jit(do_not_specialize=["num_windows"])
def _gather_window_tables_kernel(
    src_ptrs,
    dst_ptrs,
    strides,
    ncols_arr,
    batch_rows,
    num_windows,
    BLOCK: tl.constexpr,
):
    """Gather block-table rows for all KV-cache groups of a handoff window pass
    in a single 2D kernel launch (replaces 22x torch.index_select)."""
    g = tl.program_id(0)
    w = tl.program_id(1)
    src_base = _load_ptr(src_ptrs + g, tl.int32)
    dst_base = _load_ptr(dst_ptrs + g, tl.int32)
    stride = tl.load(strides + g)
    ncols = tl.load(ncols_arr + g)
    src_row = tl.load(batch_rows + w).to(tl.int64)
    dst_row = w.to(tl.int64)
    src_ptr = src_base + src_row * stride
    dst_ptr = dst_base + dst_row * stride
    for i in range(0, ncols, BLOCK):
        off = i + tl.arange(0, BLOCK)
        mask = off < ncols
        vals = tl.load(src_ptr + off, mask=mask)
        tl.store(dst_ptr + off, vals, mask=mask)


@triton.jit(do_not_specialize=["num_rows", "num_padded", "raw_stride", "slot_stride"])
def _compute_window_slot_mappings_kernel(
    bt_ptrs,
    bt_strides,
    block_sizes_arr,
    raw_enabled_arr,
    write_slot_arr,
    row_window_ptr,
    positions_ptr,
    raw_ptr,
    slot_ptr,
    num_rows,
    num_padded,
    raw_stride,
    slot_stride,
    PAD_ID: tl.constexpr,
    BLOCK: tl.constexpr,
):
    """Compute raw and writable window slot mappings across all KV-cache groups
    in one launch (replaces 18-group Python loop of ~126 eager ops)."""
    g = tl.program_id(0)
    blk = tl.program_id(1)
    off = blk * BLOCK + tl.arange(0, BLOCK)
    in_rows = off < num_rows
    in_padded = off < num_padded
    g64 = g.to(tl.int64)
    raw_enabled = tl.load(raw_enabled_arr + g)
    if raw_enabled == 0:
        tl.store(raw_ptr + g64 * raw_stride + off, PAD_ID, mask=in_rows)
        tl.store(slot_ptr + g64 * slot_stride + off, PAD_ID, mask=in_padded)
        return
    write_slot = tl.load(write_slot_arr + g)
    block_size = tl.load(block_sizes_arr + g)
    pos = tl.load(positions_ptr + off, mask=in_rows, other=0)
    rw = tl.load(row_window_ptr + off, mask=in_rows, other=0)
    bt_base = _load_ptr(bt_ptrs + g, tl.int32)
    bt_stride = tl.load(bt_strides + g)
    blk_idx = tl.where(in_rows, pos // block_size, 0)
    blk_id = tl.load(bt_base + rw * bt_stride + blk_idx, mask=in_rows, other=0).to(
        tl.int64
    )
    slot_val = tl.where(blk_id > 0, blk_id * block_size + (pos % block_size), PAD_ID)
    tl.store(raw_ptr + g64 * raw_stride + off, slot_val, mask=in_rows)
    sm_val = tl.where((write_slot != 0) & in_rows, slot_val, PAD_ID)
    tl.store(slot_ptr + g64 * slot_stride + off, sm_val, mask=in_padded)


@dataclass
class _WindowPass:
    """D: one step's pass of the handed-off window rows through the layers
    past the boundary (models/common/dsv41_handoff.py), planned with the step's
    attention metadata and run before its forward."""

    forward_context: ForwardContext | None
    positions: torch.Tensor
    # Per window: batch index, request state index, first window position and
    # its row in the record, and the row count. Empty for a placeholder pass
    # that only meets other data-parallel ranks' MoE collectives.
    windows: list[tuple[int, int, int, int, int]]
    # The rows' slots in every KV cache group, unpadded: the drafter's context.
    raw_slot_mappings: torch.Tensor
    # Whether the pass runs in a window graph (padded to its size).
    in_graph: bool = False
    # Non-None when empty DP rank runs a single FULL MoE-only placeholder graph.
    moe_placeholder_tokens: int | None = None


@dataclass
class _WindowBuffers:
    """D: the window pass's inputs at fixed addresses, which its graphs read."""

    positions: torch.Tensor  # [max_num_tokens]
    slot_mappings: torch.Tensor  # [num_kv_cache_groups, max_num_tokens]
    query_start_loc: torch.Tensor  # [max_num_reqs + 1]
    seq_lens: torch.Tensor  # [max_num_reqs]
    kv_start: torch.Tensor  # [max_num_reqs]
    idx_mapping: torch.Tensor  # [max_num_reqs]
    is_padding: torch.Tensor  # [max_num_tokens]
    block_tables: tuple[torch.Tensor, ...]  # per group, [max_num_reqs, blocks]


class ReplayAttnMetadata(ModelSpecificAttnMetadata):
    """Hands the batch's replay starts and HiSparse pass metadata to builders."""

    def __init__(
        self,
        replay_start: torch.Tensor,
        *,
        resident_slot_mapping: torch.Tensor | None = None,
        state_indices: torch.Tensor | None = None,
        is_handoff_window: bool = False,
        is_handoff_placeholder: bool = False,
        skip_handoff_placeholder_attn: bool = False,
    ) -> None:
        self.replay_start = replay_start
        self.resident_slot_mapping = resident_slot_mapping
        self.state_indices = state_indices
        self.is_handoff_window = is_handoff_window
        self.is_handoff_placeholder = is_handoff_placeholder
        self.skip_handoff_placeholder_attn = skip_handoff_placeholder_attn

    def get_extra_attn_kwargs(
        self, attn_metadata_builder: Any, num_reqs: int
    ) -> dict[str, Any]:
        if isinstance(attn_metadata_builder, DeepseekSparseSWAMetadataBuilder):
            kwargs: dict[str, Any] = {"replay_start": self.replay_start[:num_reqs]}
            if self.skip_handoff_placeholder_attn:
                kwargs["skip_handoff_placeholder_attn"] = True
            return kwargs
        if isinstance(attn_metadata_builder, DeepseekV4SparseMLAMetadataBuilder):
            kwargs = {}
            if self.resident_slot_mapping is not None:
                kwargs["resident_slot_mapping"] = self.resident_slot_mapping
            if self.state_indices is not None:
                kwargs["state_indices"] = self.state_indices[:num_reqs]
            if self.is_handoff_window:
                kwargs["is_handoff_window"] = True
            if self.is_handoff_placeholder:
                kwargs["is_handoff_placeholder"] = True
            return kwargs
        return {}


logger = init_logger(__name__)


def _inner_v4_model(model: nn.Module) -> nn.Module:
    """The DeepseekV4Model under the VL / causal-LM wrappers."""
    inner = model
    while not hasattr(inner, "layers"):
        nxt = getattr(inner, "language_model", None) or getattr(inner, "model", None)
        if nxt is None:
            raise RuntimeError("No DeepSeek-V4.1 decoder stack under the model.")
        inner = nxt
    return inner


class DeepseekV41ModelState(DefaultModelState):
    """DefaultModelState plus the engram lookback window and SWA bounded replay.

    The engram n-gram hash needs the ids of the ``depth`` tokens preceding
    each request's chunk start (see ``common/engram.py``). The runner keeps
    the full token history on device, so the window is gathered there every
    step: exact for prompt and generated tokens alike, whatever instance
    produced their KV.

    SWA bounded replay (``CacheConfig.swa_bounded_replay``) keeps the
    sliding-window KV out of prefix caching and rebuilds it after a prefix hit
    by recomputing the hit's last window; the scheduler tells each request the
    position from which it holds window KV (``NewRequestData.replay_start``).
    ``prepare_attn`` gathers those per batch, pads the replayed tokens' slots
    in the prefix-cacheable groups so the cached KV stays as is, and hands the
    starts to the sliding-window metadata builders, whose kernels read no
    window KV below them. With the decoder side on
    (``model.decoder_replay_layers``) it also prepares the replay layers'
    batch in eager steps: each prefill's last ``window`` rows as a sub-batch
    with metadata and a forward context of its own, like a microbatch.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: EncoderCache | None,
        device: torch.device,
    ):
        super().__init__(vllm_config, model, encoder_cache, device)
        self.pcp_size = vllm_config.parallel_config.prefill_context_parallel_size
        max_local_reqs = self.max_num_reqs * (2 if self.pcp_size > 1 else 1)
        depth = model.token_lookback_depth
        self.lookback_token_ids: torch.Tensor | None = None
        if depth > 0:
            # Persistent so a captured graph can read it on replay.
            self.lookback_token_ids = torch.full(
                (max_local_reqs, depth), -1, dtype=torch.int32, device=device
            )

        # Encoder-only handoff (models/common/dsv41_handoff.py): P exports the
        # window's encoder-side state, D imports it and runs the window from L20.
        self._handoff_export = vllm_config.is_dsv41_encoder_only_prefill
        self._handoff_import = vllm_config.is_dsv41_handoff_consumer
        self._handoff_model: nn.Module | None = None
        self._handoff_boundary = 0
        if self._handoff_export or self._handoff_import:
            inner = _inner_v4_model(model)
            self._handoff_model = inner
            self._handoff_boundary = (
                inner.encoder_only_boundary_layer
                if self._handoff_export
                else inner.decoder_replay_start
            )
            boundary = self._handoff_boundary
            # The NIXL connector creates the record pool from this layout once
            # the KV caches are bound, before it publishes its handshake.
            dsv41_handoff.set_layout_provider(
                lambda: dsv41_handoff.build_layout(inner, boundary)
            )
        self._handoff_layout: dsv41_handoff.HandoffLayout | None = None
        # KV cache group of each record SWA layer and compressor ring layer.
        self._handoff_groups: tuple[list[int], list[int]] | None = None
        self._handoff_req_ids: list[str | None] = [None] * self.max_num_reqs
        self._handoff_num_prompt = np.zeros(self.max_num_reqs, dtype=np.int64)
        # The pool slot of each request's record, -1 for none: P exports the
        # window of a cache-only request into it (warmups have none), D imports
        # the window from it in the step that runs it.
        self._handoff_slots = np.full(self.max_num_reqs, -1, dtype=np.int64)
        self._handoff_block_tables: tuple[torch.Tensor, ...] | None = None
        # P: device staging for packing a request's window blocks.
        self._handoff_staging: torch.Tensor | None = None
        self._handoff_kv_cache_config: KVCacheConfig | None = None
        self._handoff_export_plan: (
            tuple[list[tuple[int, int, int, int, bool]], torch.Tensor, torch.Tensor]
            | None
        ) = None
        # P under CUDA graphs: the export's rows and outputs as persistent
        # buffers sized to the largest graph, made on first use
        # (_handoff_export_views), and the pinned staging of the rows.
        self._export_rows: torch.Tensor | None = None
        self._export_stream: torch.Tensor | None = None
        self._export_pre_mix: torch.Tensor | None = None
        self._export_rows_staging: UvaBufferPool | None = None
        # D: this step's window pass and its attention groups; the drafter that
        # stores the windows' context (attach_speculator).
        self._window_pass: _WindowPass | None = None
        self._window_attn_groups: list[list[AttentionGroup]] | None = None
        self._speculator: Any = None
        # D: pinned staging of the window pass's small inputs, moved in one
        # copy (a copy from pageable memory can wait on the stream).
        self._window_staging: UvaBufferPool | None = None
        if self._handoff_import:
            self._window_staging = UvaBufferPool(self.max_num_tokens, torch.int64)
        # Cached DP-synced handoff window plan (piggybacked on dp_utils sync).
        self._presynced_handoff_windows: list[tuple[int, int, int, int, int]] | None = (
            None
        )
        self._synced_handoff_dp_tokens: torch.Tensor | None = None
        # Cached GPU pointer metadata for fused handoff unpack & window slots.
        self._handoff_unpack_bt_cache: tuple[
            tuple[int, ...],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] | None = None
        self._window_table_ptr_cache: tuple[
            tuple[int, ...],
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] | None = None
        self._window_slot_spec_cache: tuple[
            int,
            tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        ] | None = None
        self._replay_start_is_zero: bool = True

        # Per request state index; batches gather from it (see prepare_attn).
        self._replay_start_np = np.zeros(self.max_num_reqs, dtype=np.int32)
        self._replay_start = torch.zeros(
            max_local_reqs, dtype=torch.int32, device=device
        )
        self._replay_start_staging = UvaBufferPool(max_local_reqs, torch.int32)
        # DeepSeek-V4.1 Prefill SWA checkpoint cache state (P only).
        self._swa_ckpt_num_slots: int = (
            dsv41_swa_ckpt.resolve_swa_ckpt_num_slots(vllm_config)
            if self._handoff_export
            else 0
        )
        self._swa_ckpt_pool: dsv41_swa_ckpt.SWACheckpointPool | None = None
        self._swa_ckpt_groups: list[int] | None = None
        self._swa_ckpt_pending_loads: list[tuple[str, int, int]] | None = None
        self._swa_ckpt_pending_saves: list[tuple[str, int, int, bytes]] | None = None
        self._swa_ckpt_pending_ext_loads: list[tuple[str, int, bytes]] | None = None
        self._swa_ckpt_pending_ext_cancels: list[str] | None = None
        self._swa_ckpt_save_plan: list[tuple[int, int, int, bytes]] | None = None
        self._swa_ckpt_block_tables: tuple[torch.Tensor, ...] | None = None
        self._swa_ckpt_loaded_np = np.zeros(self.max_num_reqs, dtype=np.bool_)
        self._swa_replay_groups: torch.Tensor | None = None
        self._swa_pad_replay_start = torch.zeros(
            max_local_reqs, dtype=torch.int32, device=device
        )
        self._swa_pad_replay_start_staging = UvaBufferPool(max_local_reqs, torch.int32)
        # The replay window and the indices of the prefix-cacheable groups, from
        # the KV cache config on first use; None until then.
        self._replay: tuple[int, torch.Tensor] | None = None
        self._hisparse_resident_group_id: int | None = None

        self.decoder_replay_layers: DecoderReplayLayers | None = getattr(
            model, "decoder_replay_layers", None
        )
        if self.decoder_replay_layers is not None:
            if self.pcp_size > 1:
                assert self.decoder_replay_layers.window >= 2 * self.pcp_size, (
                    "PCP replay requires window >= 2 * PCP size so each trimmed "
                    "request is represented on every rank."
                )
                self._pcp_replay_start = UvaBufferPool(max_local_reqs, torch.int32)
            # Requests whose every prompt row is read (prompt logprobs) never trim.
            self._keeps_rows_np = np.zeros(self.max_num_reqs, dtype=np.bool_)
            self._dropped_before = UvaBufferPool(max_local_reqs + 1, torch.int32)
            # The replay batch's inputs: its rows of the batch, query offsets,
            # positions, MoE padding mask, slot mappings (sized with the KV cache
            # groups on first use) and the position from which each request holds
            # replay-layer window KV.
            self._kept_rows = torch.zeros(
                self.max_num_tokens, dtype=torch.int64, device=device
            )
            self._kept_query_start_loc = torch.zeros(
                max_local_reqs + 1, dtype=torch.int32, device=device
            )
            self._kept_positions = torch.zeros(
                self.max_num_tokens, dtype=torch.int64, device=device
            )
            self._kept_is_padding = torch.ones(
                self.max_num_tokens, dtype=torch.bool, device=device
            )
            self._kept_slot_mappings: torch.Tensor | None = None
            self._kept_kv_start = torch.zeros(
                max_local_reqs, dtype=torch.int32, device=device
            )
            # The replay layers' and the first one's SWA attention groups.
            self._replay_attn_groups: (
                tuple[list[list[AttentionGroup]], list[list[AttentionGroup]]] | None
            ) = None
        layers = self.decoder_replay_layers
        compilation_config = vllm_config.compilation_config
        self.replay_cudagraphs: DecoderReplayCudaGraphManager | None = None
        if (
            layers is not None
            and compilation_config.cudagraph_decoder_replay
            and compilation_config.cudagraph_mode.has_piecewise_cudagraphs()
            and is_breakable_cudagraph_enabled(compilation_config)
            and get_pp_group().is_first_rank
            # The graphs' fixed inputs hold no LoRA mapping and no None input ids.
            and vllm_config.lora_config is None
            and not vllm_config.model_config.enable_prompt_embeds
        ):
            threshold = compilation_config.decoder_replay_trim_threshold
            if threshold <= layers.window:
                raise ValueError(
                    "decoder_replay_trim_threshold must exceed the replay window "
                    f"of {layers.window} tokens: smaller graphs have nothing to trim"
                )
            self.replay_cudagraphs = DecoderReplayCudaGraphManager(
                vllm_config, device, layers
            )
            layers.trim_threshold = threshold
        # D: graphs of the replay layers for the handoff window pass alone, under
        # any model graph mode. They are captured on the window pass's metadata
        # builders and input buffers (a captured kernel, such as the KV insert,
        # reads the buffers it was captured with), so they are not shared with
        # the replay batch's graphs.
        self._window_cudagraphs: DecoderReplayCudaGraphManager | None = None
        self._window_buffers: _WindowBuffers | None = None
        if (
            self._handoff_import
            and layers is not None
            and compilation_config.cudagraph_decoder_replay
            and compilation_config.cudagraph_mode != CUDAGraphMode.NONE
            and is_breakable_cudagraph_enabled(compilation_config)
            and get_pp_group().is_first_rank
            and vllm_config.lora_config is None
            and not vllm_config.model_config.enable_prompt_embeds
        ):
            self._window_cudagraphs = DecoderReplayCudaGraphManager(
                vllm_config, device, layers
            )

    def add_request(self, req_index: int, new_req_data: NewRequestData) -> None:
        super().add_request(req_index, new_req_data)
        self._replay_start_np[req_index] = new_req_data.replay_start
        self._swa_ckpt_loaded_np[req_index] = bool(
            getattr(new_req_data, "dsv41_swa_ckpt_loaded", False)
        )
        if self._handoff_export or self._handoff_import:
            self._handoff_req_ids[req_index] = new_req_data.req_id
            self._handoff_num_prompt[req_index] = new_req_data.prompt_len
            slot = new_req_data.dsv41_handoff_slot
            self._handoff_slots[req_index] = -1 if slot is None else slot
        if self.decoder_replay_layers is not None:
            params = new_req_data.sampling_params
            self._keeps_rows_np[req_index] = (
                params is not None
                and (
                    params.prompt_logprobs is not None
                    or params.prompt_logprob_token_ids is not None
                )
            ) or self.vllm_config.aux_output_config.enable_return_routed_experts

    def prepare_inputs(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> dict[str, torch.Tensor | None]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        if self._handoff_export:
            self._prepare_handoff_export(input_batch, model_inputs)
        elif self._handoff_import:
            self._run_handoff_windows(input_batch, req_states)
        if self.lookback_token_ids is None:
            return model_inputs
        self._fill_lookback(input_batch, req_states)
        model_inputs["lookback_token_ids"] = self.lookback_token_ids
        return model_inputs

    def _fill_lookback(self, input_batch: InputBatch, req_states: RequestState) -> None:
        """Gather the batch's lookback windows into ``lookback_token_ids``."""
        window = self.lookback_token_ids
        assert window is not None
        all_token_ids = req_states.all_token_ids.gpu
        depth = window.shape[1]
        _gather_lookback_kernel[(window.shape[0],)](
            window,
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.positions,
            all_token_ids,
            all_token_ids.stride(0),
            input_batch.idx_mapping.shape[0],
            DEPTH=depth,
            BLOCK_DEPTH=triton.next_power_of_2(depth),
        )

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        if self.lookback_token_ids is not None:
            # The captured graph reads this buffer; replays refill it in place.
            self.lookback_token_ids.fill_(-1)
            model_inputs["lookback_token_ids"] = self.lookback_token_ids
        export = self._handoff_export_views(num_tokens)
        if export is not None:
            # Captured graphs export through these buffers; every step refills
            # the rows in place (_prepare_handoff_export). Row 0 pads.
            export[0].zero_()
            model_inputs["dsv41_handoff_export"] = export
        return model_inputs

    def prepare_attn(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        for_capture: bool = False,
        ubatch_idx: int = 0,
        model_specific_attn_metadata: ModelSpecificAttnMetadata | None = None,
    ) -> dict[str, Any]:
        if self._handoff_model is not None:
            self._handoff_block_tables = block_tables
            self._handoff_kv_cache_config = kv_cache_config
        if (
            self._handoff_export
            and self._swa_ckpt_num_slots > 0
            and self._swa_ckpt_pool is None
        ):
            # Pre-allocate the pinned host pool during warmup/capture once KV
            # caches are bound (build_layout returns None during profiling).
            self._ensure_swa_ckpt_pool(kv_cache_config)
        if self._handoff_import:
            self._plan_handoff_windows(
                input_batch, block_tables, attn_groups, kv_cache_config
            )
        if self._replay is None:
            specs = [group.kv_cache_spec for group in kv_cache_config.kv_cache_groups]
            self._hisparse_resident_group_id = next(
                (i for i, spec in enumerate(specs) if is_hisparse_resident_spec(spec)),
                None,
            )
            self._swa_replay_groups = torch.tensor(
                [i for i, spec in enumerate(specs) if spec.prefix_replay_tokens > 0],
                dtype=torch.int32,
                device=self.device,
            )
            self._replay = (
                max(spec.prefix_replay_tokens for spec in specs),
                torch.tensor(
                    [
                        i
                        for i, spec in enumerate(specs)
                        if spec.prefix_cacheable or is_hisparse_resident_spec(spec)
                    ],
                    dtype=torch.int32,
                    device=self.device,
                ),
            )
            if self.decoder_replay_layers is not None:
                self._kept_slot_mappings = torch.zeros(
                    len(specs),
                    self.max_num_tokens,
                    dtype=torch.int64,
                    device=self.device,
                )
            self._warm_up_replay_kernels(input_batch, slot_mappings)
        if (
            self.pcp_size > 1
            and self.decoder_replay_layers is not None
            and self._replay_attn_groups is None
        ):
            # Initialize replay builders even for untrimmed warmup batches.
            layers = self.decoder_replay_layers
            self._replay_attn_groups = (
                self._copy_attn_groups(attn_groups, layers.metadata_prefixes),
                self._copy_attn_groups(attn_groups, {layers.first_swa_prefix}),
            )
        window, cacheable_groups = self._replay
        replay_start: torch.Tensor | None = None
        if window or self.decoder_replay_layers is not None:
            num_reqs = input_batch.num_reqs
            if not input_batch.has_prefill:
                # Pure decode step: replay_start is identically zero; avoid
                # np.where + H2D staging copy on every pure decode step.
                if not self._replay_start_is_zero:
                    self._replay_start.zero_()
                    self._replay_start_is_zero = True
                replay_start = self._replay_start[:num_reqs]
                has_replay_start = False
            else:
                # Decode rows sit above the hit, so only prefills carry a replay
                # start; dummy batches (captures, profiling) carry none.
                replay_start_np = np.where(
                    input_batch.is_prefilling_np[:num_reqs],
                    self._replay_start_np[input_batch.idx_mapping_np[:num_reqs]],
                    0,
                ).astype(np.int32)
                has_replay_start = bool(replay_start_np.any())
                if not has_replay_start and self._replay_start_is_zero:
                    replay_start = self._replay_start[:num_reqs]
                else:
                    replay_start = self._upload_replay_start(replay_start_np, num_reqs)
                    self._replay_start_is_zero = not has_replay_start
            local_slot_mappings = slot_mappings
            if window and self.pcp_size > 1:
                local_slot_mappings = slot_mappings.chunk(self.pcp_size, dim=1)[
                    get_pcp_group().rank_in_group
                ]
            if window and has_replay_start:
                # The replayed tokens rebuild window KV only: their slots in the
                # prefix-cacheable groups are padded so the cached KV stays as is.
                _pad_replayed_slots_kernel[(num_reqs,)](
                    local_slot_mappings,
                    local_slot_mappings.stride(0),
                    cacheable_groups,
                    input_batch.query_start_loc,
                    input_batch.positions,
                    replay_start,
                    window,
                    PAD_SLOT_ID,
                    NUM_GROUPS=cacheable_groups.numel(),
                    BLOCK=1024,
                )
                if (
                    self._handoff_export
                    and self._swa_replay_groups is not None
                    and self._swa_replay_groups.numel() > 0
                ):
                    swa_loaded = self._swa_ckpt_loaded_np[
                        input_batch.idx_mapping_np[:num_reqs]
                    ]
                    if swa_loaded.any():
                        swa_pad_start_np = np.where(
                            swa_loaded, replay_start_np, 0
                        ).astype(np.int32)
                        if swa_pad_start_np.any():
                            swa_pad_start = self._swa_pad_replay_start_staging.copy_to_gpu(
                                swa_pad_start_np,
                                out=self._swa_pad_replay_start[:num_reqs],
                            )
                            _pad_replayed_slots_kernel[(num_reqs,)](
                                local_slot_mappings,
                                local_slot_mappings.stride(0),
                                self._swa_replay_groups,
                                input_batch.query_start_loc,
                                input_batch.positions,
                                swa_pad_start,
                                window,
                                PAD_SLOT_ID,
                                NUM_GROUPS=self._swa_replay_groups.numel(),
                                BLOCK=1024,
                            )
            if window and self.pcp_size > 1:
                # Peers may have no replay rows. All ranks publish their masked
                # cacheable slots in the same order as the gathered KV payload.
                slot_mappings[cacheable_groups] = get_pcp_group().all_gather(
                    local_slot_mappings[cacheable_groups], dim=1
                )
            assert model_specific_attn_metadata is None
            model_specific_attn_metadata = ReplayAttnMetadata(replay_start)
        attn_metadata = self._build_attn_metadata(
            input_batch,
            cudagraph_mode,
            block_tables,
            slot_mappings,
            attn_groups,
            kv_cache_config,
            for_capture=for_capture,
            ubatch_idx=ubatch_idx,
            model_specific_attn_metadata=model_specific_attn_metadata,
        )
        if self.decoder_replay_layers is not None:
            assert replay_start is not None
            self._prepare_replay_batch(
                input_batch,
                cudagraph_mode,
                block_tables,
                slot_mappings,
                attn_groups,
                kv_cache_config,
                replay_start,
            )
        return attn_metadata

    def _ensure_handoff_layout(self) -> dsv41_handoff.HandoffLayout | None:
        if self._handoff_layout is not None:
            return self._handoff_layout
        model = self._handoff_model
        kv_cache_config = self._handoff_kv_cache_config
        pool = dsv41_handoff.get_pool()
        if model is None or kv_cache_config is None or pool is None:
            return None
        layout = pool.layout
        group_of = {
            name: group_id
            for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
            for name in group.layer_names
        }
        swa_groups = [
            group_of[model.layers[layer_id].attn.swa_cache_layer.prefix]
            for layer_id in layout.swa_layer_ids
        ]
        ring_groups = [
            group_of[model.layers[layer_id].attn.compressor.state_cache.prefix]
            for layer_id in layout.ring_layer_ids
        ]
        self._handoff_layout = layout
        self._handoff_groups = (swa_groups, ring_groups)
        logger.info_once(
            "DeepSeek-V4.1 encoder-only handoff: %d-token window, %d SWA layers "
            "(blocks of %d tokens), %d compressor rings, %.2f MiB per record.",
            layout.window,
            len(layout.swa_layer_ids),
            layout.swa_block_tokens,
            len(layout.ring_layer_ids),
            layout.num_bytes / 2**20,
        )
        return layout

    def _handoff_block_ids(
        self, batch_index: int, span: dsv41_handoff.WindowSpan
    ) -> tuple[list[torch.Tensor], list[int]]:
        """The window's SWA blocks and the ring block of one batch request."""
        assert self._handoff_block_tables is not None
        assert self._handoff_groups is not None
        swa_groups, ring_groups = self._handoff_groups
        tables = self._handoff_block_tables
        first, count = span.first_block, span.num_blocks
        swa_ids = [
            tables[group][batch_index, first : first + count] for group in swa_groups
        ]
        ring_ids = [int(tables[group][batch_index, 0]) for group in ring_groups]
        return swa_ids, ring_ids

    def _handoff_export_views(
        self, num_tokens: int
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """P under CUDA graphs: the first ``num_tokens`` rows of the persistent
        export buffers (rows, stream, pre-mix).

        A captured graph runs the export it was captured with on the buffers it
        was captured with: a FULL replay takes no inputs, and a breakable
        PIECEWISE replay ignores the step's arguments. Every step a graph may
        serve therefore exports through these buffers. None without graphs,
        before the KV caches are bound (memory profiling) and for steps wider
        than the largest graph, which run eagerly on per-step tensors."""
        if not self._handoff_export:
            return None
        compilation_config = self.vllm_config.compilation_config
        if compilation_config.cudagraph_mode == CUDAGraphMode.NONE:
            return None
        capacity = max(
            compilation_config.max_cudagraph_capture_size or 0,
            *(compilation_config.cudagraph_capture_sizes or [0]),
        )
        if not 0 < num_tokens <= capacity:
            return None
        pool = dsv41_handoff.get_pool()
        if pool is not None:
            layout = pool.layout
        elif self._handoff_model is not None:
            # With --enable-extensible-kv-cache, capture_model() runs after
            # initialize_kv_cache() binds the caches, before extend_kv_cache()
            # creates the NIXL record pool. build_layout() still returns None
            # during memory profiling (unbound empty caches).
            layout = dsv41_handoff.build_layout(
                self._handoff_model, self._handoff_boundary
            )
            if layout is None:
                return None
        else:
            return None
        if self._export_rows is None:
            self._export_rows = torch.zeros(
                capacity, dtype=torch.int64, device=self.device
            )
            self._export_stream = torch.empty(
                capacity,
                layout.hc_mult,
                layout.hidden_size,
                dtype=torch.bfloat16,
                device=self.device,
            )
            self._export_pre_mix = torch.empty(
                capacity, layout.hc_mult, dtype=torch.float32, device=self.device
            )
            self._export_rows_staging = UvaBufferPool(capacity, torch.int64)
        assert self._export_stream is not None and self._export_pre_mix is not None
        return (
            self._export_rows[:num_tokens],
            self._export_stream[:num_tokens],
            self._export_pre_mix[:num_tokens],
        )

    def _prepare_handoff_export(
        self, input_batch: InputBatch, model_inputs: dict[str, Any]
    ) -> None:
        """P: mark this step's window rows; the model keeps their boundary state."""
        self._handoff_export_plan = None
        num_tokens = input_batch.num_tokens_after_padding
        views = self._handoff_export_views(num_tokens)
        rows, entries, layout = self._plan_handoff_export(input_batch)
        if views is not None:
            # A graph replays the export it was captured with on these buffers:
            # refill every row, padding with row 0, so none is stale.
            row_ids, stream_out, pre_mix_out = views
            if entries:
                padded = np.zeros(num_tokens, dtype=np.int64)
                flat = np.concatenate(rows)
                padded[: flat.size] = flat
                assert self._export_rows_staging is not None
                self._export_rows_staging.copy_to_gpu(padded, out=row_ids)
            else:
                # Zero directly on device to avoid consuming a UVA staging slot
                # on dummy batches or chunks outside the handoff window.
                row_ids.zero_()
            model_inputs["dsv41_handoff_export"] = views
        elif entries:
            assert layout is not None
            row_ids = torch.from_numpy(np.concatenate(rows)).to(self.device)
            stream_out = torch.empty(
                row_ids.numel(),
                layout.hc_mult,
                layout.hidden_size,
                dtype=torch.bfloat16,
                device=self.device,
            )
            pre_mix_out = torch.empty(
                row_ids.numel(), layout.hc_mult, dtype=torch.float32, device=self.device
            )
            model_inputs["dsv41_handoff_export"] = (row_ids, stream_out, pre_mix_out)
        else:
            return
        if entries:
            self._handoff_export_plan = (entries, stream_out, pre_mix_out)

    def _plan_handoff_export(
        self, input_batch: InputBatch
    ) -> tuple[
        list[np.ndarray],
        list[tuple[int, int, int, int, bool]],
        dsv41_handoff.HandoffLayout | None,
    ]:
        """P: this step's window rows, in batch order, and per request the
        record slot entry they fill."""
        rows: list[np.ndarray] = []
        entries: list[tuple[int, int, int, int, bool]] = []
        if not getattr(input_batch, "has_prefill", True):
            return rows, entries, None
        if not (self._handoff_slots >= 0).any():
            return rows, entries, None
        layout = self._ensure_handoff_layout()
        if layout is None:
            return rows, entries, None
        num_reqs = input_batch.num_reqs
        query_start = input_batch.query_start_loc_np[: num_reqs + 1]
        seq_lens = input_batch.seq_lens_cpu_upper_bound[:num_reqs].numpy()
        idx_mapping = input_batch.idx_mapping_np[:num_reqs]
        is_prefilling = getattr(input_batch, "is_prefilling_np", None)
        for i in range(num_reqs):
            if is_prefilling is not None and not is_prefilling[i]:
                continue
            if self._handoff_slots[idx_mapping[i]] < 0:
                continue
            num_prompt = int(self._handoff_num_prompt[idx_mapping[i]])
            span = dsv41_handoff.window_span(num_prompt, layout)
            end = int(seq_lens[i])
            start = end - int(query_start[i + 1] - query_start[i])
            lo, hi = max(start, span.start), min(end, span.end)
            if lo >= hi:
                continue
            row0 = int(query_start[i]) + lo - start
            rows.append(np.arange(row0, row0 + hi - lo, dtype=np.int64))
            entries.append(
                (int(idx_mapping[i]), i, lo - span.start, hi - lo, hi == span.end)
            )
        return rows, entries, layout

    def set_dsv41_swa_ckpt_ops(
        self,
        loads: list[tuple[str, int, int]] | None,
        saves: list[tuple[str, int, int, bytes]] | None,
        ext_loads: list[tuple[str, int, bytes]] | None = None,
        ext_cancels: list[str] | None = None,
    ) -> None:
        self._swa_ckpt_pending_loads = loads
        self._swa_ckpt_pending_saves = saves
        self._swa_ckpt_pending_ext_loads = ext_loads
        self._swa_ckpt_pending_ext_cancels = ext_cancels
        self._swa_ckpt_save_plan = None
        self._swa_ckpt_block_tables = None

    def dispatch_dsv41_swa_ckpt_ext_ops(
        self, kv_cache_config: KVCacheConfig
    ) -> set[str]:
        """Submit any L2/L3 connector sidecar blob loads/cancels for this step.

        Runs before the ``total_num_scheduled_tokens == 0`` early return so
        async sidecar fetches progress even on idle steps. Returns req_ids that
        could not be submitted and must be reported failed to the scheduler.
        """
        ext_loads, self._swa_ckpt_pending_ext_loads = (
            self._swa_ckpt_pending_ext_loads,
            None,
        )
        ext_cancels, self._swa_ckpt_pending_ext_cancels = (
            self._swa_ckpt_pending_ext_cancels,
            None,
        )
        if not ext_loads and not ext_cancels:
            return set()
        kv_conn = get_kv_transfer_group() if has_kv_transfer_group() else None
        if ext_cancels and kv_conn is not None and kv_conn.supports_sidecar_blobs:
            for req_id in ext_cancels:
                kv_conn.cancel_sidecar_blob_load(req_id)
        if not ext_loads:
            return set()
        rejected: set[str] = set()
        if (
            not self._handoff_export
            or self._swa_ckpt_num_slots <= 0
            or kv_conn is None
            or not kv_conn.supports_sidecar_blobs
        ):
            return {req_id for req_id, _, _ in ext_loads}
        pool = self._ensure_swa_ckpt_pool(kv_cache_config)
        if pool is None:
            return {req_id for req_id, _, _ in ext_loads}
        for req_id, dst_slot_id, block_hash in ext_loads:
            key = SidecarBlobKey(
                dsv41_swa_ckpt.SWA_CKPT_SIDECAR_NAMESPACE, block_hash
            )
            dst_tensor = pool.slot_tensor(dst_slot_id)
            if not kv_conn.start_load_sidecar_blob_async(
                req_id, key, dst_tensor, layout_sig=pool.layout_sig
            ):
                rejected.add(req_id)
        return rejected

    def _ensure_swa_ckpt_pool(
        self, kv_cache_config: KVCacheConfig
    ) -> dsv41_swa_ckpt.SWACheckpointPool | None:
        if self._swa_ckpt_pool is not None:
            return self._swa_ckpt_pool
        if self._swa_ckpt_num_slots <= 0 or self._handoff_model is None:
            return None
        layout = dsv41_handoff.build_layout(
            self._handoff_model, self._handoff_boundary
        )
        if layout is None:
            return None
        group_of = {
            name: group_id
            for group_id, group in enumerate(kv_cache_config.kv_cache_groups)
            for name in group.layer_names
        }
        self._swa_ckpt_groups = [
            group_of[self._handoff_model.layers[lid].attn.swa_cache_layer.prefix]
            for lid in layout.swa_layer_ids
        ]
        self._swa_ckpt_pool = dsv41_swa_ckpt.SWACheckpointPool(
            layout, self._swa_ckpt_num_slots, self.device
        )
        return self._swa_ckpt_pool

    def preprocess_state(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        num_computed_tokens: torch.Tensor,
    ) -> None:
        super().preprocess_state(
            input_batch, block_tables, kv_cache_config, num_computed_tokens
        )
        loads, self._swa_ckpt_pending_loads = self._swa_ckpt_pending_loads, None
        saves, self._swa_ckpt_pending_saves = self._swa_ckpt_pending_saves, None
        self._swa_ckpt_save_plan = None
        self._swa_ckpt_block_tables = None
        if not self._handoff_export or self._swa_ckpt_num_slots <= 0:
            return
        if not loads and not saves:
            return
        pool = self._ensure_swa_ckpt_pool(kv_cache_config)
        assert (
            pool is not None
            and self._swa_ckpt_groups is not None
            and self._handoff_model is not None
        )
        req_id_to_batch = {rid: idx for idx, rid in enumerate(input_batch.req_ids)}
        if loads:
            for req_id, slot_id, first_swa_block in loads:
                batch_idx = req_id_to_batch.get(req_id)
                if batch_idx is not None:
                    pool.load_into_tables(
                        slot_id,
                        self._handoff_model,
                        self._handoff_boundary,
                        block_tables,
                        batch_idx,
                        first_swa_block,
                        self._swa_ckpt_groups,
                    )
        if saves:
            plan: list[tuple[int, int, int, bytes]] = []
            for req_id, slot_id, first_swa_block, block_hash in saves:
                batch_idx = req_id_to_batch.get(req_id)
                if batch_idx is not None:
                    plan.append((batch_idx, slot_id, first_swa_block, block_hash))
            if plan:
                self._swa_ckpt_save_plan = plan
                self._swa_ckpt_block_tables = block_tables

    def _finish_swa_ckpt_saves(self) -> None:
        plan, self._swa_ckpt_save_plan = self._swa_ckpt_save_plan, None
        tables, self._swa_ckpt_block_tables = self._swa_ckpt_block_tables, None
        if not plan or tables is None:
            return
        pool = self._swa_ckpt_pool
        model = self._handoff_model
        swa_groups = self._swa_ckpt_groups
        assert pool is not None and model is not None and swa_groups is not None
        for batch_idx, slot_id, first_swa_block, _ in plan:
            pool.save_from_tables(
                slot_id,
                model,
                self._handoff_boundary,
                tables,
                batch_idx,
                first_swa_block,
                swa_groups,
            )
        kv_conn = get_kv_transfer_group() if has_kv_transfer_group() else None
        if kv_conn is not None and kv_conn.supports_sidecar_blobs:
            ready_event: torch.Event | None = None
            if self.device.type == "cuda":
                ready_event = torch.cuda.Event()
                ready_event.record()
            for _, slot_id, _, block_hash in plan:
                key = SidecarBlobKey(
                    dsv41_swa_ckpt.SWA_CKPT_SIDECAR_NAMESPACE, block_hash
                )
                kv_conn.save_sidecar_blob_async(
                    key,
                    pool.slot_tensor(slot_id),
                    ready_event=ready_event,
                    layout_sig=pool.layout_sig,
                )

    def postprocess_state(
        self,
        idx_mapping: torch.Tensor,
        num_sampled: torch.Tensor,
        num_computed_tokens: torch.Tensor | None = None,
    ) -> None:
        super().postprocess_state(idx_mapping, num_sampled, num_computed_tokens)
        if self._handoff_export_plan is not None:
            self._finish_handoff_export()
        if self._swa_ckpt_save_plan is not None:
            self._finish_swa_ckpt_saves()

    def _finish_handoff_export(self) -> None:
        """P, after the forward: copy the window rows into the requests' record
        slots; a request whose last prompt token ran also gets its blocks and
        its header. The copies are async: the step's output, which reports the
        request finished and so lets D read the slot, waits for them."""
        plan, self._handoff_export_plan = self._handoff_export_plan, None
        pool = dsv41_handoff.get_pool()
        assert plan is not None and pool is not None
        entries, stream_out, pre_mix_out = plan
        layout = pool.layout
        done: list[tuple[int, int, torch.Tensor]] = []
        offset = 0
        for req_index, batch_index, dst, count, last in entries:
            record = pool.record(int(self._handoff_slots[req_index]))
            if dst == 0:
                dsv41_handoff.clear_header(layout, record)
            layout.stream(record)[dst : dst + count].copy_(
                stream_out[offset : offset + count], non_blocking=True
            )
            layout.pre_mix(record)[dst : dst + count].copy_(
                pre_mix_out[offset : offset + count], non_blocking=True
            )
            offset += count
            if last:
                done.append((req_index, batch_index, record))
        if not done:
            return
        model = self._handoff_model
        if self._handoff_staging is None:
            self._handoff_staging = torch.empty(
                layout.num_bytes, dtype=torch.uint8, device=self.device
            )
        staging = self._handoff_staging
        assert self._handoff_block_tables is not None
        assert self._handoff_groups is not None
        swa_groups, ring_groups = self._handoff_groups
        tables = self._handoff_block_tables
        bt_meta = (
            self._get_handoff_bt_meta(tables, swa_groups, ring_groups)
            if staging.is_cuda
            else None
        )
        for req_index, batch_index, record in done:
            req_id = self._handoff_req_ids[req_index]
            assert req_id is not None
            span = dsv41_handoff.window_span(
                int(self._handoff_num_prompt[req_index]), layout
            )
            # Single-launch GPU pack with zero GPU->CPU syncs; stream-ordered
            # so the next request's pack waits for this async DtoH copy.
            dsv41_handoff.pack_caches_from_tables(
                layout,
                model,
                self._handoff_boundary,
                staging,
                tables,
                batch_index,
                span.first_block,
                span.num_blocks,
                swa_groups,
                ring_groups,
                bt_meta=bt_meta,
            )
            record[layout.swa_offset :].copy_(
                staging[layout.swa_offset :], non_blocking=True
            )
            dsv41_handoff.write_header(layout, record, span, req_id)
            self._handoff_slots[req_index] = -1

    def _get_handoff_bt_meta(
        self,
        tables: tuple[torch.Tensor, ...],
        swa_groups: list[int],
        ring_groups: list[int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bt_key = tuple(tables[g].data_ptr() for g in swa_groups) + tuple(
            tables[g].data_ptr() for g in ring_groups
        )
        if (
            self._handoff_unpack_bt_cache is None
            or self._handoff_unpack_bt_cache[0] != bt_key
        ):
            self._handoff_unpack_bt_cache = (
                bt_key,
                (
                    torch.tensor(
                        [tables[g].data_ptr() for g in swa_groups],
                        dtype=torch.int64,
                        device=self.device,
                    ),
                    torch.tensor(
                        [tables[g].stride(0) for g in swa_groups],
                        dtype=torch.int64,
                        device=self.device,
                    ),
                    torch.tensor(
                        [tables[g].data_ptr() for g in ring_groups],
                        dtype=torch.int64,
                        device=self.device,
                    ),
                    torch.tensor(
                        [tables[g].stride(0) for g in ring_groups],
                        dtype=torch.int64,
                        device=self.device,
                    ),
                ),
            )
        return self._handoff_unpack_bt_cache[1]

    def attach_speculator(self, speculator: Any) -> None:
        """The drafter, whose context the handoff windows' rows extend."""
        self._speculator = speculator

    def _compute_local_handoff_windows(
        self,
        idx_mapping_np: np.ndarray,
        is_prefilling_np: np.ndarray,
        num_reqs: int,
        layout: dsv41_handoff.HandoffLayout | None,
    ) -> list[tuple[int, int, int, int, int]]:
        idx_mapping = idx_mapping_np[:num_reqs]
        handed_off = np.flatnonzero(
            (self._handoff_slots[idx_mapping] >= 0) & is_prefilling_np[:num_reqs]
        )
        if handed_off.size and layout is None:
            raise RuntimeError(
                "A DeepSeek-V4.1 handoff record arrived without a handoff pool "
                "on this worker."
            )
        windows: list[tuple[int, int, int, int, int]] = []
        if layout is not None and handed_off.size:
            for i in handed_off.tolist():
                req_index = int(idx_mapping[i])
                num_prompt = int(self._handoff_num_prompt[req_index])
                # The record holds the window of the prompt but its last token.
                span = dsv41_handoff.window_span(num_prompt - 1, layout)
                # The rows the last token's sliding window reads.
                start = max(span.start, num_prompt - layout.window)
                if start < span.end:
                    windows.append(
                        (i, req_index, start, start - span.start, span.end - start)
                    )
        return windows

    def get_handoff_window_rows_for_dp_sync(
        self,
        idx_mapping_np: Any,
        is_prefilling_np: Any,
        num_reqs: int,
    ) -> int | None:
        self._presynced_handoff_windows = None
        if not self._handoff_import:
            return None
        layout = self._ensure_handoff_layout()
        if layout is None:
            # First step before KV cache config is bound: let _plan_handoff_windows
            # run its fallback collective once.
            return None
        if num_reqs == 0 or idx_mapping_np is None or is_prefilling_np is None:
            self._presynced_handoff_windows = []
            return 0
        windows = self._compute_local_handoff_windows(
            idx_mapping_np, is_prefilling_np, num_reqs, layout
        )
        self._presynced_handoff_windows = windows
        return sum(w[4] for w in windows)

    def set_synced_handoff_dp_tokens(
        self, handoff_dp_tokens: torch.Tensor | None
    ) -> None:
        self._synced_handoff_dp_tokens = handoff_dp_tokens

    def _plan_handoff_windows(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
    ) -> None:
        """D: plan this step's window pass. A request whose window P handed off
        computes only its last token in the step's batch; the window rows its
        sliding window reads run the layers past the boundary in a pass of
        their own, from P's record, before the step's forward.

        The pass runs MoE layers, so with data parallelism every rank joins it
        whenever any rank has windows (a rank without runs one placeholder
        row), with the ranks' row counts agreed here (or piggybacked on the
        step's DP padding sync)."""
        self._window_pass = None
        synced_dp_tokens, self._synced_handoff_dp_tokens = (
            self._synced_handoff_dp_tokens,
            None,
        )
        presynced_windows, self._presynced_handoff_windows = (
            self._presynced_handoff_windows,
            None,
        )
        parallel_config = self.vllm_config.parallel_config
        dp_tokens: torch.Tensor | None = None
        if (
            parallel_config.data_parallel_size > 1
            and synced_dp_tokens is not None
            and presynced_windows is not None
        ):
            windows = presynced_windows
            dp_tokens = synced_dp_tokens.clone()
            if not dp_tokens.any():
                return
            dp_tokens.clamp_(min=1)
        else:
            layout = self._ensure_handoff_layout()
            windows = self._compute_local_handoff_windows(
                input_batch.idx_mapping_np,
                input_batch.is_prefilling_np,
                input_batch.num_reqs,
                layout,
            )
            num_rows = sum(window[4] for window in windows)
            if parallel_config.data_parallel_size > 1:
                dp_tokens = torch.zeros(
                    parallel_config.data_parallel_size, dtype=torch.int32
                )
                dp_tokens[parallel_config.data_parallel_rank] = num_rows
                if not should_skip_dp_coordination():
                    # Fallback exchange when not piggybacked on DP padding sync.
                    get_dp_group().cpu_all_reduce_(dp_tokens)
                if not dp_tokens.any():
                    return
                # A rank without windows runs one placeholder row.
                dp_tokens.clamp_(min=1)
            elif not windows:
                return
        if self._window_attn_groups is None:
            layers = self.decoder_replay_layers
            assert layers is not None
            self._window_attn_groups = self._copy_attn_groups(
                attn_groups, layers.metadata_prefixes
            )
        self._window_pass = self._build_window_pass(
            input_batch, block_tables, kv_cache_config, windows, dp_tokens
        )

    def _ensure_window_buffers(
        self, block_tables: tuple[torch.Tensor, ...], kv_cache_config: KVCacheConfig
    ) -> _WindowBuffers:
        if self._window_buffers is None:
            num_tokens, num_reqs = self.max_num_tokens, self.max_num_reqs
            device = self.device
            self._window_buffers = _WindowBuffers(
                positions=torch.zeros(num_tokens, dtype=torch.int64, device=device),
                slot_mappings=torch.full(
                    (len(kv_cache_config.kv_cache_groups), num_tokens),
                    PAD_SLOT_ID,
                    dtype=torch.int64,
                    device=device,
                ),
                query_start_loc=torch.zeros(
                    num_reqs + 1, dtype=torch.int32, device=device
                ),
                seq_lens=torch.zeros(num_reqs, dtype=torch.int32, device=device),
                kv_start=torch.zeros(num_reqs, dtype=torch.int32, device=device),
                idx_mapping=torch.zeros(num_reqs, dtype=torch.int64, device=device),
                is_padding=torch.ones(num_tokens, dtype=torch.bool, device=device),
                block_tables=tuple(
                    torch.zeros(
                        num_reqs, table.shape[1], dtype=table.dtype, device=device
                    )
                    for table in block_tables
                ),
            )
        return self._window_buffers

    def _build_window_pass(
        self,
        input_batch: InputBatch,
        block_tables: tuple[torch.Tensor, ...],
        kv_cache_config: KVCacheConfig,
        windows: list[tuple[int, int, int, int, int]],
        dp_tokens: torch.Tensor | None,
        capture_desc: BatchExecutionDescriptor | None = None,
    ) -> _WindowPass:
        """The window rows as a batch of their own: one request per window,
        positions [start, end) with the KV up to the window's end. Without
        windows, a placeholder that reads the null block and writes nothing:
        one row (for other ranks' MoE collectives) or a capture's rows. The
        inputs go to the window buffers, which the window graphs read."""
        device = self.device
        if windows:
            counts = np.array([w[4] for w in windows], dtype=np.int32)
            starts = np.array([w[2] for w in windows], dtype=np.int64)
            batch_rows_np = np.array([w[0] for w in windows], dtype=np.int64)
            req_indices = np.array([w[1] for w in windows], dtype=np.int64)
        else:
            num_placeholder_rows = (
                1 if capture_desc is None else capture_desc.num_tokens
            )
            counts = np.full(1, num_placeholder_rows, dtype=np.int32)
            starts = np.zeros(1, dtype=np.int64)
            batch_rows_np = np.zeros(1, dtype=np.int64)
            req_indices = np.zeros(1, dtype=np.int64)
        num_windows, num_rows = counts.size, int(counts.sum())
        # A window graph when one fits the largest rank's rows; every rank then
        # runs that size.
        num_padded, cg_mode = num_rows, CUDAGraphMode.NONE
        if capture_desc is not None:
            num_padded, cg_mode = capture_desc.num_tokens, capture_desc.cg_mode
        elif self._window_cudagraphs is not None:
            max_rows = num_rows if dp_tokens is None else int(dp_tokens.max())
            desc = self._window_cudagraphs.dispatch(num_windows, max_rows, None, 0)
            if desc.cg_mode == CUDAGraphMode.PIECEWISE:
                num_padded, cg_mode = desc.num_tokens, desc.cg_mode
        if dp_tokens is not None and cg_mode == CUDAGraphMode.PIECEWISE:
            dp_tokens.fill_(num_padded)
        # Fast-path for empty DP ranks (new=0) when a single FULL MoE-only
        # placeholder graph is captured: skip all 22 table zeros, slot
        # mappings, and 17 attention-group metadata builds completely.
        if (
            not windows
            and capture_desc is None
            and cg_mode == CUDAGraphMode.PIECEWISE
            and self._window_cudagraphs is not None
            and self._window_cudagraphs.has_moe_placeholder_graph(num_padded)
        ):
            empty = torch.empty(0, dtype=torch.int64, device=device)
            return _WindowPass(
                forward_context=None,
                positions=empty,
                windows=[],
                raw_slot_mappings=empty,
                in_graph=True,
                moe_placeholder_tokens=num_padded,
            )
        bufs = self._ensure_window_buffers(block_tables, kv_cache_config)
        query_start_loc_np = np.zeros(num_windows + 1, dtype=np.int32)
        np.cumsum(counts, out=query_start_loc_np[1:])
        ends = starts + counts
        seq_lens_np = ends.astype(np.int32)
        positions_np = np.zeros(num_padded, dtype=np.int64)
        positions_np[:num_rows] = np.concatenate(
            [np.arange(s, e, dtype=np.int64) for s, e in zip(starts, ends)]
        )
        # Positions (padded), each row's window, then per window its request
        # state index, batch row, query start (one more), end and start.
        assert self._window_staging is not None
        staged = self._window_staging.copy_to_gpu(
            np.concatenate(
                (
                    positions_np,
                    np.repeat(np.arange(num_windows, dtype=np.int64), counts),
                    req_indices,
                    batch_rows_np,
                    query_start_loc_np,
                    ends,
                    starts,
                ),
                dtype=np.int64,
            )
        )
        padded_positions, row_window, idx_mapping, batch_rows, rest = staged.split(
            (num_padded, num_rows, num_windows, num_windows, 3 * num_windows + 1)
        )
        query_start_loc, seq_lens, kv_start = rest.to(torch.int32).split(
            (num_windows + 1, num_windows, num_windows)
        )
        bufs.positions[:num_padded].copy_(padded_positions)
        bufs.idx_mapping[:num_windows].copy_(idx_mapping)
        bufs.query_start_loc[: num_windows + 1].copy_(query_start_loc)
        bufs.seq_lens[:num_windows].copy_(seq_lens)
        bufs.kv_start[:num_windows].copy_(kv_start)
        tables = tuple(buf[:num_windows] for buf in bufs.block_tables)
        positions = bufs.positions[:num_rows]
        slot_mappings = bufs.slot_mappings[:, :num_padded]
        groups = kv_cache_config.kv_cache_groups
        if windows and device.type == "cuda":
            # Single 2D Triton gather across all 22 block tables.
            tbl_key = tuple(t.data_ptr() for t in block_tables) + tuple(
                t.data_ptr() for t in tables
            )
            if (
                self._window_table_ptr_cache is None
                or self._window_table_ptr_cache[0] != tbl_key
            ):
                src_ptrs = torch.tensor(
                    [src.data_ptr() for src in block_tables],
                    dtype=torch.int64,
                    device=device,
                )
                dst_ptrs = torch.tensor(
                    [dst.data_ptr() for dst in tables], dtype=torch.int64, device=device
                )
                strides = torch.tensor(
                    [src.stride(0) for src in block_tables],
                    dtype=torch.int64,
                    device=device,
                )
                ncols_arr = torch.tensor(
                    [src.shape[1] for src in block_tables],
                    dtype=torch.int32,
                    device=device,
                )
                self._window_table_ptr_cache = (
                    tbl_key,
                    (src_ptrs, dst_ptrs, strides, ncols_arr),
                )
            src_ptrs, dst_ptrs, strides, ncols_arr = self._window_table_ptr_cache[1]
            _gather_window_tables_kernel[(len(tables), num_windows)](
                src_ptrs,
                dst_ptrs,
                strides,
                ncols_arr,
                batch_rows,
                num_windows,
                BLOCK=1024,
            )

            # Single Triton launch for raw + writable window slot mappings.
            raw = torch.empty(
                (len(tables), num_rows), dtype=torch.int64, device=device
            )
            spec_key = (id(kv_cache_config), id(bufs))
            if (
                self._window_slot_spec_cache is None
                or self._window_slot_spec_cache[0] != spec_key
            ):
                bt_ptrs = torch.tensor(
                    [buf.data_ptr() for buf in bufs.block_tables],
                    dtype=torch.int64,
                    device=device,
                )
                bt_strides = torch.tensor(
                    [buf.stride(0) for buf in bufs.block_tables],
                    dtype=torch.int64,
                    device=device,
                )
                block_sizes_list: list[int] = []
                raw_enabled_list: list[int] = []
                write_slot_list: list[int] = []
                for g in range(len(tables)):
                    spec = groups[g].kv_cache_spec
                    layer_spec = (
                        spec.first_spec
                        if isinstance(spec, UniformTypeKVCacheSpecs)
                        else spec
                    )
                    enabled = (
                        not isinstance(layer_spec, CircularBufferSpec)
                        and layer_spec.uses_slot_mapping
                    )
                    block_sizes_list.append(int(spec.block_size))
                    raw_enabled_list.append(1 if enabled else 0)
                    write_slot_list.append(
                        1
                        if (
                            enabled
                            and not spec.prefix_cacheable
                            and not is_hisparse_resident_spec(spec)
                        )
                        else 0
                    )
                self._window_slot_spec_cache = (
                    spec_key,
                    (
                        bt_ptrs,
                        bt_strides,
                        torch.tensor(block_sizes_list, dtype=torch.int32, device=device),
                        torch.tensor(raw_enabled_list, dtype=torch.int8, device=device),
                        torch.tensor(write_slot_list, dtype=torch.int8, device=device),
                    ),
                )
            bt_ptrs, bt_strides, blk_sizes_t, raw_en_t, wr_slot_t = (
                self._window_slot_spec_cache[1]
            )
            _compute_window_slot_mappings_kernel[
                (len(tables), triton.cdiv(num_padded, 256))
            ](
                bt_ptrs,
                bt_strides,
                blk_sizes_t,
                raw_en_t,
                wr_slot_t,
                row_window,
                positions,
                raw,
                slot_mappings,
                num_rows,
                num_padded,
                raw.stride(0),
                slot_mappings.stride(0),
                PAD_ID=PAD_SLOT_ID,
                BLOCK=256,
            )
        else:
            for table, src in zip(tables, block_tables):
                if windows:
                    torch.index_select(src, 0, batch_rows, out=table)
                else:
                    table.zero_()

            # Slots by the window's block-table rows. Window rows write only their
            # window KV: the groups P transferred (prefix-cacheable) keep P's KV,
            # compressor rings and null blocks are never written.
            raw = torch.full(
                (len(tables), num_rows), PAD_SLOT_ID, dtype=torch.int64, device=device
            )
            slot_mappings.fill_(PAD_SLOT_ID)
            for g, table in enumerate(tables):
                spec = groups[g].kv_cache_spec
                layer_spec = (
                    spec.first_spec
                    if isinstance(spec, UniformTypeKVCacheSpecs)
                    else spec
                )
                if (
                    not windows
                    or isinstance(layer_spec, CircularBufferSpec)
                    or not layer_spec.uses_slot_mapping
                ):
                    continue
                # Block tables count blocks of the group's block size.
                block_size = spec.block_size
                blocks = table[row_window, positions // block_size].to(torch.int64)
                slots = blocks * block_size + positions % block_size
                raw[g] = torch.where(blocks > 0, slots, PAD_SLOT_ID)
                if not spec.prefix_cacheable and not is_hisparse_resident_spec(spec):
                    slot_mappings[g, :num_rows] = raw[g]

        num_real = num_rows if windows else 0
        is_padding = bufs.is_padding[:num_padded]
        is_padding[:num_real].fill_(False)
        is_padding[num_real:].fill_(True)
        window_batch = replace(
            input_batch,
            req_ids=[input_batch.req_ids[w[0]] for w in windows] or ["handoff-pad"],
            num_reqs=num_windows,
            num_reqs_after_padding=num_windows,
            idx_mapping=bufs.idx_mapping[:num_windows],
            idx_mapping_np=req_indices,
            expanded_idx_mapping=bufs.idx_mapping[:num_windows],
            expanded_local_pos=torch.zeros(
                num_windows, dtype=torch.int32, device=device
            ),
            num_scheduled_tokens=counts,
            num_tokens=num_rows,
            num_tokens_after_padding=num_padded,
            num_draft_tokens=0,
            num_draft_tokens_per_req=None,
            query_start_loc=bufs.query_start_loc[: num_windows + 1],
            query_start_loc_np=query_start_loc_np,
            seq_lens=bufs.seq_lens[:num_windows],
            seq_lens_cpu_upper_bound=torch.from_numpy(seq_lens_np.copy()),
            dcp_local_seq_lens=None,
            num_computed_tokens_np=starts.astype(np.int32),
            prefill_len_np=seq_lens_np,
            num_computed_prefill_tokens_np=starts.astype(np.int32),
            is_prefilling_np=np.ones(num_windows, dtype=np.bool_),
            has_prefill=True,
            decode_graph_eligible=False,
            max_seq_len_np=None,
            input_ids=positions.new_zeros(num_padded),
            positions=bufs.positions[:num_padded],
            is_padding=is_padding,
            prompt_lens=None,
            max_query_len=int(counts.max()),
            fast_prefill=None,
            pcp=None,
            prefill_runs_as_decode_np=None,
            num_admitted_draft_tokens=None,
        )
        assert self._window_attn_groups is not None
        res_group = next(
            (
                i
                for i, group in enumerate(kv_cache_config.kv_cache_groups)
                if is_hisparse_resident_spec(group.kv_cache_spec)
            ),
            None,
        )
        # Window rows read sliding-window KV from the window's start only.
        attn_metadata = super().prepare_attn(
            window_batch,
            CUDAGraphMode.NONE,
            tables,
            slot_mappings,
            self._window_attn_groups,
            kv_cache_config,
            model_specific_attn_metadata=ReplayAttnMetadata(
                bufs.kv_start[:num_windows],
                resident_slot_mapping=(
                    slot_mappings[res_group] if res_group is not None else None
                ),
                state_indices=bufs.idx_mapping[:num_windows],
                is_handoff_window=True,
                is_handoff_placeholder=not windows,
                skip_handoff_placeholder_attn=(not windows and capture_desc is None),
            ),
        )
        dp_metadata = None
        if dp_tokens is not None:
            dp_metadata = DPMetadata.make(
                self.vllm_config.parallel_config, num_padded, dp_tokens
            )
        forward_context = create_forward_context(
            attn_metadata,
            self.vllm_config,
            dp_metadata=dp_metadata,
            is_padding=is_padding,
            cudagraph_runtime_mode=cg_mode,
            batch_descriptor=BatchDescriptor(num_tokens=num_padded),
            slot_mapping=build_slot_mappings_by_layer(slot_mappings, kv_cache_config),
        )
        return _WindowPass(
            forward_context,
            positions,
            windows,
            raw,
            in_graph=cg_mode == CUDAGraphMode.PIECEWISE,
        )

    def _prepare_window_capture(
        self,
        desc: BatchExecutionDescriptor,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
    ) -> None:
        """Set a placeholder window pass of a window graph's size as the batch
        its capture runs on, built like a runtime pass so that the graph reads
        the window buffers and the window builders' metadata."""
        layers = self.decoder_replay_layers
        assert layers is not None
        if self._window_attn_groups is None:
            self._window_attn_groups = self._copy_attn_groups(
                attn_groups, layers.metadata_prefixes
            )
        dp_tokens = None
        parallel_config = self.vllm_config.parallel_config
        if parallel_config.data_parallel_size > 1:
            dp_tokens = torch.full(
                (parallel_config.data_parallel_size,),
                desc.num_tokens,
                dtype=torch.int32,
            )
        window_pass = self._build_window_pass(
            InputBatch.make_dummy(1, desc.num_tokens, input_buffers),
            block_tables.get_dummy_block_tables(1),
            kv_cache_config,
            [],
            dp_tokens,
            capture_desc=desc,
        )
        layers.replay_batch = ReplayBatch(
            torch.empty(0, dtype=torch.int64, device=self.device),
            window_pass.forward_context,
        )

    def _run_handoff_windows(
        self, input_batch: InputBatch, req_states: RequestState
    ) -> None:
        """D, before the step's forward: write each handed-off window's record
        blocks into the caches, then run the window pass from the records'
        boundary state and store the windows' draft context."""
        window_pass, self._window_pass = self._window_pass, None
        if window_pass is None:
            return
        model = self._handoff_model
        assert model is not None
        layout = self._handoff_layout
        if not window_pass.windows:
            if (
                window_pass.moe_placeholder_tokens is not None
                and self._window_cudagraphs is not None
            ):
                # Single FULL MoE-only CUDA graph launch for empty DP rank.
                self._window_cudagraphs.run_moe_placeholder(
                    window_pass.moe_placeholder_tokens
                )
                return
            # Fallback placeholder row, for the other ranks' MoE collectives.
            stream = torch.zeros(
                1,
                model.hc_mult,
                model.config.hidden_size,
                dtype=torch.bfloat16,
                device=self.device,
            )
            pre_mix = torch.zeros(
                1, model.hc_mult, dtype=torch.float32, device=self.device
            )
            input_ids = torch.zeros(1, dtype=torch.int32, device=self.device)
            self._run_window_layers(window_pass, stream, input_ids, pre_mix)
            return
        pool = dsv41_handoff.get_pool()
        assert layout is not None and pool is not None
        streams: list[torch.Tensor] = []
        pre_mixes: list[torch.Tensor] = []
        rows: list[torch.Tensor] = []
        all_token_ids = req_states.all_token_ids.gpu
        for i, req_index, start, first, count in window_pass.windows:
            num_prompt = int(self._handoff_num_prompt[req_index])
            span = dsv41_handoff.window_span(num_prompt - 1, layout)
            # The step computes the prompt's last token (padded like a decode).
            # Not from the CPU seq-len upper bound, which adaptive verification
            # leaves above the exact length.
            scheduled_start = int(input_batch.num_computed_tokens_np[i])
            if scheduled_start != span.end:
                raise RuntimeError(
                    f"Handoff of {self._handoff_req_ids[req_index]}: the step "
                    f"starts at {scheduled_start}, not at the last prompt token "
                    f"{span.end}."
                )
            host = pool.record(int(self._handoff_slots[req_index]))
            if dsv41_handoff.check_header(layout, host) != span:
                raise RuntimeError(
                    f"Handoff of {self._handoff_req_ids[req_index]}: the record "
                    "is for another window."
                )
            # From pinned memory, async; the scheduler reuses the slot once
            # this step has run.
            record = host.to(self.device, non_blocking=True)
            assert self._handoff_block_tables is not None
            assert self._handoff_groups is not None
            swa_groups, ring_groups = self._handoff_groups
            tables = self._handoff_block_tables
            bt_meta = (
                self._get_handoff_bt_meta(tables, swa_groups, ring_groups)
                if record.is_cuda
                else None
            )
            dsv41_handoff.unpack_caches_from_tables(
                layout,
                model,
                self._handoff_boundary,
                record,
                tables,
                i,
                span.first_block,
                span.num_blocks,
                swa_groups,
                ring_groups,
                bt_meta=bt_meta,
            )
            streams.append(layout.stream(record)[first : first + count])
            pre_mixes.append(layout.pre_mix(record)[first : first + count])
            rows.append(all_token_ids[req_index, start : start + count].to(torch.int32))
            self._handoff_slots[req_index] = -1
        aux_hidden_states = self._run_window_layers(
            window_pass, torch.cat(streams), torch.cat(rows), torch.cat(pre_mixes)
        )
        if self._speculator is not None and aux_hidden_states:
            self._speculator.store_extra_context(
                aux_hidden_states, window_pass.positions, window_pass.raw_slot_mappings
            )

    def _run_window_layers(
        self,
        window_pass: _WindowPass,
        stream: torch.Tensor,
        input_ids: torch.Tensor,
        pre_mix: torch.Tensor,
    ) -> list[torch.Tensor]:
        """The layers past the boundary on the window rows, entered with the
        boundary state; returns the aux hidden states they capture."""
        model = self._handoff_model
        assert model is not None
        assert window_pass.forward_context is not None
        with override_forward_context(window_pass.forward_context):
            if not window_pass.in_graph:
                return model.run_handoff_windows(
                    stream, window_pass.positions, input_ids, pre_mix
                )
            # A window graph takes the delayed mHC state of the layer before:
            # with an identity residual mix and no post-mix term, its post step
            # gives back the boundary stream.
            cudagraphs = self._window_cudagraphs
            assert cudagraphs is not None
            _, _, *aux_hidden_states = cudagraphs.run_window_contiguous(
                window_pass.positions, input_ids, pre_mix, stream
            )
            return aux_hidden_states

    def _upload_replay_start(self, values: np.ndarray, num_reqs: int) -> torch.Tensor:
        """Copy the batch's replay starts to their device buffer."""
        return self._replay_start_staging.copy_to_gpu(
            values, out=self._replay_start[:num_reqs]
        )

    def _build_attn_metadata(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
        """The step's attention-metadata build (``DefaultModelState.prepare_attn``)."""
        return super().prepare_attn(*args, **kwargs)

    def _warm_up_replay_kernels(
        self, input_batch: InputBatch, slot_mappings: torch.Tensor
    ) -> None:
        """Compile the replay kernels on the buffers they run on: the startup
        dummy batches never replay or trim, so they would not launch them."""
        assert self._replay is not None
        window, cacheable_groups = self._replay
        # Pad warmup is prefix-cache SWA. A zero window must not skip the gather warmup.
        if window:
            _pad_replayed_slots_kernel.warmup(
                slot_mappings,
                slot_mappings.stride(0),
                cacheable_groups,
                input_batch.query_start_loc,
                input_batch.positions,
                self._replay_start,
                window,
                PAD_SLOT_ID,
                NUM_GROUPS=cacheable_groups.numel(),
                BLOCK=1024,
                grid=(1,),
            )
            if (
                self._handoff_export
                and self._swa_ckpt_num_slots > 0
                and self._swa_replay_groups is not None
                and self._swa_replay_groups.numel() > 0
            ):
                _pad_replayed_slots_kernel.warmup(
                    slot_mappings,
                    slot_mappings.stride(0),
                    self._swa_replay_groups,
                    input_batch.query_start_loc,
                    input_batch.positions,
                    self._swa_pad_replay_start,
                    window,
                    PAD_SLOT_ID,
                    NUM_GROUPS=self._swa_replay_groups.numel(),
                    BLOCK=1024,
                    grid=(1,),
                )
        if self.decoder_replay_layers is None:
            return
        assert self._kept_slot_mappings is not None
        _gather_replay_batch_kernel.warmup(
            input_batch.query_start_loc,
            self._dropped_before.copy_to_uva(np.zeros(1, dtype=np.int32)),
            input_batch.seq_lens,
            self._replay_start,
            input_batch.positions,
            slot_mappings,
            slot_mappings.stride(0),
            self._kept_rows,
            self._kept_query_start_loc,
            self._kept_positions,
            self._kept_slot_mappings,
            self._kept_slot_mappings.stride(0),
            self._kept_kv_start,
            self.decoder_replay_layers.window,
            NUM_GROUPS=slot_mappings.shape[0],
            BLOCK=1024,
            grid=(1,),
        )

    def _prepare_replay_batch(
        self,
        input_batch: InputBatch,
        cudagraph_mode: CUDAGraphMode,
        block_tables: tuple[torch.Tensor, ...],
        slot_mappings: torch.Tensor,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        replay_start: torch.Tensor,
        capture_desc: BatchExecutionDescriptor | None = None,
    ) -> None:
        """Set the replay layers' batch for this forward, or none. Eager steps trim;
        captures and PIECEWISE graphs at the trim threshold or above break out to a
        replay batch, trimmed or not; FULL and smaller PIECEWISE graphs keep the
        whole batch. Under DP every rank replays if any does."""
        layers = self.decoder_replay_layers
        assert layers is not None
        layers.replay_batch = None
        force_replay_batch = capture_desc is not None or (
            cudagraph_mode == CUDAGraphMode.PIECEWISE
            and layers.graph_uses_replay_batch(input_batch.num_tokens_after_padding)
        )
        if cudagraph_mode != CUDAGraphMode.NONE and not force_replay_batch:
            return

        num_reqs = input_batch.num_reqs
        idx_mapping_np = input_batch.idx_mapping_np[:num_reqs]
        query_lens = np.diff(input_batch.query_start_loc_np[: num_reqs + 1])
        seq_lens = input_batch.seq_lens_cpu_upper_bound[:num_reqs].numpy()
        keeps_rows = self._keeps_rows_np[idx_mapping_np]
        pcp = input_batch.pcp
        kv_start: np.ndarray | None = None
        num_padded: int | None = None
        if pcp is not None:
            # Every trimmed request spans all ranks, so each rank can derive
            # the same global kept count from its local request segments.
            global_dropped_lens = np.where(
                keeps_rows, 0, np.maximum(pcp.global_query_lens_np - layers.window, 0)
            )
            kv_start = np.where(
                global_dropped_lens > 0,
                pcp.global_seq_lens_cpu_upper_bound_np - layers.window,
                0,
            )
            kept_lens = np.clip(seq_lens - kv_start, 0, query_lens)
            _, first_indices = np.unique(idx_mapping_np, return_index=True)
            num_dropped_tokens = int(global_dropped_lens[first_indices].sum())
            num_padded = pcp.global_num_tokens - num_dropped_tokens
            needs_replay_batch = (
                force_replay_batch or num_padded < input_batch.num_tokens_after_padding
            )
        else:
            kept_lens = np.where(
                keeps_rows, query_lens, np.minimum(query_lens, layers.window)
            )
            # Idle DP batches have stale request slots and no context; keep one row.
            is_dummy = not input_batch.is_prefilling_np[:num_reqs].any() and bool(
                (seq_lens == query_lens).all()
            )
            if is_dummy and capture_desc is None:
                kept_lens = np.zeros_like(kept_lens)
                kept_lens[0] = 1
            needs_replay_batch = force_replay_batch or bool(
                (kept_lens < query_lens)[input_batch.is_prefilling_np[:num_reqs]].any()
            )
        num_tokens = int(kept_lens.sum())
        if num_padded is None:
            num_padded = num_tokens
        dp_tokens = None
        if self.vllm_config.parallel_config.data_parallel_size > 1:
            needs_replay_batch, dp_tokens = self._agree_across_dp(
                needs_replay_batch, num_padded
            )
        if not needs_replay_batch:
            return

        kept_replay_start = replay_start
        if kv_start is not None:
            kept_replay_start = torch.maximum(
                replay_start, self._pcp_replay_start.copy_to_gpu(kv_start)
            )

        cudagraphs, run_graph = self.replay_cudagraphs, None
        cg_mode = CUDAGraphMode.NONE
        if cudagraphs is not None:
            # Every rank runs the graph that fits the largest rank's batch.
            dp_max_tokens = num_padded if dp_tokens is None else int(dp_tokens.max())
            desc = capture_desc or cudagraphs.dispatch(num_reqs, dp_max_tokens, None, 0)
            if desc.cg_mode == CUDAGraphMode.PIECEWISE:
                num_padded, cg_mode = desc.num_tokens, desc.cg_mode
                run_graph = cudagraphs.run
                if dp_tokens is not None:
                    dp_tokens.fill_(num_padded)
        dp_metadata = None
        if dp_tokens is not None:
            dp_metadata = DPMetadata.make(
                self.vllm_config.parallel_config, num_padded, dp_tokens
            )
        kept_batch, kept_slot_mappings = self._kept_input_batch(
            input_batch, slot_mappings, kept_replay_start, kept_lens, num_padded
        )
        if self._replay_attn_groups is None:
            self._replay_attn_groups = (
                self._copy_attn_groups(attn_groups, layers.metadata_prefixes),
                self._copy_attn_groups(attn_groups, {layers.first_swa_prefix}),
            )
        replay_groups, first_swa_groups = self._replay_attn_groups
        res_group = self._hisparse_resident_group_id
        attn_metadata = super().prepare_attn(
            kept_batch,
            CUDAGraphMode.NONE,
            block_tables,
            kept_slot_mappings,
            replay_groups,
            kv_cache_config,
            model_specific_attn_metadata=ReplayAttnMetadata(
                self._kept_kv_start[:num_reqs],
                resident_slot_mapping=(
                    kept_slot_mappings[res_group] if res_group is not None else None
                ),
            ),
        )
        # The first replay layer wrote every row's window KV: its window starts
        # are the batch's.
        first_swa = layers.first_swa_prefix
        attn_metadata[first_swa] = super().prepare_attn(
            kept_batch,
            CUDAGraphMode.NONE,
            block_tables,
            kept_slot_mappings,
            first_swa_groups,
            kv_cache_config,
            model_specific_attn_metadata=ReplayAttnMetadata(replay_start),
        )[first_swa]
        if self.pcp_size > 1:
            is_padding = kept_batch.is_padding
        else:
            # Dummy batches and graph-padding rows are padding, as in the outer
            # batch. Filled in place: replay graphs read the captured buffer.
            num_real = 0 if is_dummy else num_tokens
            is_padding = self._kept_is_padding[:num_padded]
            is_padding[:num_real].fill_(False)
            is_padding[num_real:].fill_(True)
        layers.replay_batch = ReplayBatch(
            self._kept_rows[:num_tokens],
            create_forward_context(
                attn_metadata,
                self.vllm_config,
                dp_metadata=dp_metadata,
                is_padding=is_padding,
                cudagraph_runtime_mode=cg_mode,
                batch_descriptor=BatchDescriptor(num_tokens=num_padded),
                slot_mapping=build_slot_mappings_by_layer(
                    kept_slot_mappings, kv_cache_config
                ),
            ),
            run_graph,
            num_padded if self.pcp_size > 1 else None,
        )

    def capture_inner_cudagraphs(
        self,
        input_buffers: InputBuffers,
        block_tables: BlockTables,
        attn_groups: list[list[AttentionGroup]],
        kv_cache_config: KVCacheConfig,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        def prepare(desc: BatchExecutionDescriptor) -> None:
            # Capture reuses the runtime path on a dummy batch, so the graph reads
            # the buffers a real step fills.
            num_reqs = min(desc.num_tokens, self.max_num_reqs)
            self._prepare_replay_batch(
                InputBatch.make_dummy(num_reqs, desc.num_tokens, input_buffers),
                CUDAGraphMode.NONE,
                block_tables.get_dummy_block_tables(num_reqs),
                block_tables.get_dummy_slot_mappings(desc.num_tokens),
                attn_groups,
                kv_cache_config,
                self._replay_start[:num_reqs].zero_(),
                capture_desc=desc,
            )

        if self.replay_cudagraphs is not None:
            # profile_only captures use pre-KV-cache groups: drop the cache.
            self._replay_attn_groups = None
            self.replay_cudagraphs.capture_replay_graphs(prepare, stream)
        if self._window_cudagraphs is not None:
            # Likewise the window pass's groups, and its buffers.
            self._window_attn_groups = None
            self._window_buffers = None
            self._window_table_ptr_cache = None
            self._window_slot_spec_cache = None
            self._window_cudagraphs.capture_replay_graphs(
                lambda desc: self._prepare_window_capture(
                    desc, input_buffers, block_tables, attn_groups, kv_cache_config
                ),
                stream,
            )
            if self._handoff_model is not None:
                self._window_cudagraphs.capture_moe_placeholder_graphs(
                    self._handoff_model, self._handoff_boundary, stream
                )

    def _kept_input_batch(
        self,
        input_batch: InputBatch,
        slot_mappings: torch.Tensor,
        replay_start: torch.Tensor,
        kept_lens: np.ndarray,
        num_padded: int,
    ) -> tuple[InputBatch, torch.Tensor]:
        """Build the sub-``InputBatch`` of each request's last ``kept_lens``
        rows, and its slot mappings.

        The kept rows follow the device boundaries minus the rows trimmed before
        them: adaptive verification resizes the decodes on the GPU alone, and
        decodes never trim. Like a microbatch's, the sub-batch describes the
        forward only; its sampling fields are carried over and must not be read.
        """
        num_reqs = input_batch.num_reqs
        num_tokens = int(kept_lens.sum())
        kept_query_start_loc_np = np.zeros(num_reqs + 1, dtype=np.int32)
        np.cumsum(kept_lens, out=kept_query_start_loc_np[1:])
        dropped_before = self._dropped_before.copy_to_uva(
            input_batch.query_start_loc_np[: num_reqs + 1] - kept_query_start_loc_np
        )
        assert self._kept_slot_mappings is not None
        if self.pcp_size > 1:
            slot_mappings = slot_mappings.chunk(self.pcp_size, dim=1)[
                get_pcp_group().rank_in_group
            ]
        kept_slot_mappings = self._kept_slot_mappings[:, :num_padded]
        kept_slot_mappings[:, num_tokens:].fill_(PAD_SLOT_ID)
        _gather_replay_batch_kernel[(num_reqs,)](
            input_batch.query_start_loc,
            dropped_before,
            input_batch.seq_lens,
            replay_start,
            input_batch.positions,
            slot_mappings,
            slot_mappings.stride(0),
            self._kept_rows,
            self._kept_query_start_loc,
            self._kept_positions,
            kept_slot_mappings,
            kept_slot_mappings.stride(0),
            self._kept_kv_start,
            self.decoder_replay_layers.window,  # type: ignore[union-attr]
            NUM_GROUPS=slot_mappings.shape[0],
            BLOCK=1024,
        )
        # Adaptive verification may lengthen the decodes on the device, up to
        # the batch's bound.
        max_query_len = max(int(kept_lens.max()), input_batch.max_query_len or 0)
        is_padding = input_batch.is_padding
        if self.pcp_size > 1:
            self._kept_positions[num_tokens:num_padded].zero_()
            is_padding = torch.arange(num_padded, device=self.device) >= num_tokens
            kept_slot_mappings = get_pcp_group().all_gather(
                kept_slot_mappings.contiguous(), dim=1
            )
            if not self.vllm_config.parallel_config.enable_expert_parallel:
                is_padding = (
                    get_pcp_group().all_gather(is_padding.to(torch.uint8), dim=0).bool()
                )
        kept_batch = replace(
            input_batch,
            num_tokens=num_tokens,
            num_tokens_after_padding=num_padded,
            query_start_loc=self._kept_query_start_loc[: num_reqs + 1],
            query_start_loc_np=kept_query_start_loc_np,
            max_query_len=max_query_len,
            positions=self._kept_positions[:num_padded],
            is_padding=is_padding,
            fast_prefill=None,
        )
        return kept_batch, kept_slot_mappings

    def _agree_across_dp(
        self, needs_replay_batch: bool, num_tokens: int
    ) -> tuple[bool, torch.Tensor | None]:
        """Whether any rank needs a replay batch and, if so, each rank's token count."""
        parallel_config = self.vllm_config.parallel_config
        agreed = torch.zeros(2, parallel_config.data_parallel_size, dtype=torch.int32)
        agreed[:, parallel_config.data_parallel_rank] = torch.tensor(
            [needs_replay_batch, num_tokens]
        )
        if not should_skip_dp_coordination():
            get_dp_group().cpu_all_reduce_(agreed)
        if not agreed[0].any():
            return False, None
        return True, agreed[1]

    def _copy_attn_groups(
        self, attn_groups: list[list[AttentionGroup]], prefixes: set[str]
    ) -> list[list[AttentionGroup]]:
        """Copies of the groups holding any of ``prefixes``, with builders of their
        own like a microbatch's: a builder keeps the metadata it built."""
        own_groups = []
        for groups in attn_groups:
            copies = []
            for group in groups:
                if prefixes.isdisjoint(group.layer_names):
                    continue
                copy = replace(group, metadata_builders=[])
                copy.create_metadata_builders(
                    self.vllm_config,
                    self.device,
                    group.kernel_block_size,
                )
                copies.append(copy)
            own_groups.append(copies)
        return own_groups
