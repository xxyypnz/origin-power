# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Unit tests for DeepSeek-V4.1 HiSparse support and KV-watermark offload."""

from __future__ import annotations

import ctypes
from types import SimpleNamespace
from unittest.mock import MagicMock

import numpy as np
import pytest
import torch

from vllm.config.attention import HiSparseConfig
from vllm.config.kv_transfer import KVTransferConfig, dsv41_encoder_only_resolve_pd_role
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
    HiSparseConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import (
    HiSparseConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
    NixlConnectorMetadata,
    ReqMeta,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_scheduler import (
    NixlPullConnectorScheduler,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
    NixlPullConnectorWorker,
)
from vllm.distributed.kv_transfer.kv_connector.v1.nixl.tp_mapping import TPMapping
from vllm.models.deepseek_v41.compressor import DeepseekCompressor
from vllm.models.deepseek_v41.nvidia.flashmla import DeepseekV4FlashMLAAttention
from vllm.models.deepseek_v41.nvidia.model_state import ReplayAttnMetadata
from vllm.models.deepseek_v41.sparse_mla import (
    DeepseekV4FlashMLAMetadata,
    DeepseekV4SparseMLAMetadataBuilder,
)
from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.mla.indexer import DeepseekV41IndexerBackend
from vllm.v1.attention.backends.mla.sparse_swa import DeepseekSparseSWABackend
from vllm.v1.attention.backends.utils import PAD_SLOT_ID
from vllm.v1.core.kv_cache_manager import KVCacheManager
from vllm.v1.core.kv_cache_planning import (
    _apply_dsv41_encoder_only_transfer_profile,
    get_kv_cache_config_from_groups,
)
from vllm.v1.core.kv_cache_utils import get_request_block_hasher, init_none_hash
from vllm.v1.hisparse import runtime as runtime_module
from vllm.v1.hisparse.binding import allocate_hisparse_kv_caches
from vllm.v1.hisparse.coordinator import get_hisparse_coordinator
from vllm.v1.hisparse.layout import (
    HISPARSE_HOT_SUFFIX,
    HISPARSE_RESIDENT_SUFFIX,
    get_hisparse_kv_cache_groups,
)
from vllm.v1.hisparse.runtime import HiSparseCacheHandle, HiSparseHostPool
from vllm.v1.hisparse.types import SparseKVPageTransfer, SparseKVRowMirror
from vllm.v1.kv_cache_interface import (
    CircularBufferSpec,
    KVCacheConfig,
    KVCacheGroupRole,
    KVCacheGroupSpec,
    KVCacheSpec,
    KVCacheTensor,
    KVQuantMode,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
    SparseCacheRole,
    UniformTypeKVCacheSpecs,
    get_kv_quant_mode,
    is_hisparse_hot_spec,
    is_hisparse_resident_spec,
)
from vllm.v1.kv_cache_layout import KVCacheLayout
from vllm.v1.request import Request
from vllm.v1.worker.utils import AttentionGroup, prepare_kernel_block_sizes
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256

from .utils import region_pairs_by_index

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def _make_dsv41_vllm_config(
    *,
    num_speculative_tokens: int = 5,
    device_buffer_size: int | None = None,
    offload_kv_usage_threshold: float | None = 0.80,
    eager_host_mirror: bool = False,
    host_pool_gib: float = 8.0,
) -> SimpleNamespace:
    hisparse_config = HiSparseConfig(
        device_buffer_size=device_buffer_size,
        eager_host_mirror=eager_host_mirror,
        offload_kv_usage_threshold=offload_kv_usage_threshold,
    )
    kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_consumer",
        dsv41_encoder_only_prefill=True,
        kv_connector_extra_config={
            "connectors": [
                {
                    "kv_connector": "NixlConnector",
                    "kv_role": "kv_consumer",
                },
                {
                    "kv_connector": "HiSparseConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"host_pool_gib": host_pool_gib},
                },
            ]
        },
    )
    hf_config = SimpleNamespace(
        num_hidden_layers=40,
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        index_topk=512,
        sliding_window=128,
        compress_ratios=[
            0, 0,
            2, 2, 2, 2, 2, 2,
            2, 2, 2, 2, 2, 2,
            2, 2, 2, 2, 2, 2,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
            1, 1, 1, 1, 1, 1, 1, 1, 1, 1,
        ],
    )
    return SimpleNamespace(
        instance_id="test-dsv41-hisparse",
        attention_config=SimpleNamespace(hisparse_config=hisparse_config),
        kv_transfer_config=kv_transfer_config,
        model_config=SimpleNamespace(
            max_model_len=131072,
            hf_config=hf_config,
            hf_text_config=hf_config,
            dtype=torch.bfloat16,
        ),
        cache_config=SimpleNamespace(
            block_size=64,
            cache_dtype="nvfp4_ds_mla",
            enable_prefix_caching=True,
            swa_bounded_replay=True,
            num_gpu_blocks_override=None,
            kv_cache_memory_bytes=None,
            prefix_cache_retention_interval=0,
            kv_sharing_fast_prefill=False,
            kv_cache_zeroing=False,
            mamba_cache_mode="none",
            get_resolved_kv_cache_layout=lambda: KVCacheLayout.BLHNC,
        ),
        scheduler_config=SimpleNamespace(
            max_num_seqs=64,
            max_num_batched_tokens=8192,
            disable_hybrid_kv_cache_manager=False,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            pipeline_parallel_size=1,
            prefill_context_parallel_size=1,
            decode_context_parallel_size=1,
            world_size=1,
            distributed_executor_backend="mp",
            nnodes_within_dp=1,
            data_parallel_index=0,
        ),
        speculative_config=(
            SimpleNamespace(
                num_speculative_tokens=num_speculative_tokens,
                max_num_new_slots_for_drafting=0,
                use_dspark=lambda: True,
            )
            if num_speculative_tokens
            else None
        ),
        compilation_config=SimpleNamespace(static_forward_context={}),
        num_speculative_tokens=num_speculative_tokens,
        num_lookahead_tokens=num_speculative_tokens,
        max_in_flight_tokens=8192,
    )


def _make_dsv41_specs() -> dict[str, KVCacheSpec]:
    specs: dict[str, KVCacheSpec] = {}
    for layer_id, cr in ((2, 2), (8, 2), (14, 2), (20, 1)):
        specs[f"model.layers.{layer_id}.attn"] = MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=512,
            dtype=torch.uint8,
            tokens_per_state=cr,
            cache_dtype_str="nvfp4_ds_mla",
            topk_buffer_width=512,
            alignment=512,
            model_version="deepseek_v4",
            cache_role=SparseCacheRole.SPARSE,
            is_index_group_leader=True,
            kv_quant_mode=get_kv_quant_mode("nvfp4_ds_mla"),
            state_content_bytes=288,
        )
        specs[f"model.layers.{layer_id}.attn.indexer.k_cache"] = MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=132,
            dtype=torch.uint8,
            tokens_per_state=cr,
            alignment=512,
            cache_role=SparseCacheRole.INDEXER,
            block_stride_alignment=256,
        )
    # 40 target + 3 DSpark draft SWA layers.
    for layer_id in range(43):
        specs[f"model.layers.{layer_id}.attn.swa_cache"] = SlidingWindowMLASpec(
            block_size=32,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=512,
            dtype=torch.uint8,
            sliding_window=128,
            cache_dtype_str="nvfp4_ds_mla",
            alignment=512,
            model_version="deepseek_v4",
            bounded_replay=True,
            kv_quant_mode=get_kv_quant_mode("fp8_ds_mla"),
            state_content_bytes=528,
            block_stride_alignment=3168,  # lcm(528, 288)
        )
    for layer_id in (2, 8, 14):
        specs[f"model.layers.{layer_id}.attn.compressor.state_cache"] = (
            CircularBufferSpec(
                block_size=8,
                num_kv_heads=1,
                max_tp_shards=1,
                head_size=1024,
                head_size_v=0,
                dtype=torch.float32,
            )
        )
    return specs


def test_dsv41_hisparse_layout_and_allocation(monkeypatch):
    """Verify 50,688B packing, 2x64 sub-block indexer, 15 SWA groups, and zero overlap."""
    monkeypatch.setattr(
        "vllm.v1.hisparse.layout.use_shared_hisparse_host_pool",
        lambda _cfg: False,
    )
    vllm_config = _make_dsv41_vllm_config(host_pool_gib=0.1)
    specs = _make_dsv41_specs()

    groups = get_hisparse_kv_cache_groups(vllm_config, specs)
    assert groups is not None

    # Apply encoder-only handoff transfer profile: only Source + Indexer transfer.
    _apply_dsv41_encoder_only_transfer_profile(
        groups,
        vllm_config.model_config.hf_config.kv_source_layer_ids,
        vllm_config.model_config.hf_config.index_source_layer_ids,
    )

    source_groups = [g for g in groups if g.role is KVCacheGroupRole.HISPARSE_SOURCE]
    indexer_groups = [g for g in groups if g.role is KVCacheGroupRole.HISPARSE_INDEXER]
    resident_groups = [g for g in groups if is_hisparse_resident_spec(g.kv_cache_spec)]
    hot_groups = [g for g in groups if is_hisparse_hot_spec(g.kv_cache_spec)]
    def _base_spec(spec):
        return (
            spec.first_spec if isinstance(spec, UniformTypeKVCacheSpecs) else spec
        )

    swa_groups = [
        g
        for g in groups
        if isinstance(_base_spec(g.kv_cache_spec), SlidingWindowMLASpec)
    ]
    ring_groups = [
        g
        for g in groups
        if isinstance(_base_spec(g.kv_cache_spec), CircularBufferSpec)
    ]

    assert len(source_groups) == 1
    assert len(indexer_groups) == 1
    assert len(resident_groups) == 1
    assert len(hot_groups) == 1
    assert len(swa_groups) == 15  # 14 x 3 + 1 x 1 = 43 layers
    assert len(ring_groups) == 3

    assert source_groups[0].host_resident is True
    assert source_groups[0].enable_kv_transfer is True
    assert indexer_groups[0].enable_kv_transfer is True
    assert indexer_groups[0].kv_cache_spec.block_size == 128  # 2 x 64
    assert resident_groups[0].enable_kv_transfer is False
    assert hot_groups[0].enable_kv_transfer is False
    assert all(not g.enable_kv_transfer for g in swa_groups + ring_groups)

    hot_spec = hot_groups[0].kv_cache_spec
    assert isinstance(hot_spec, UniformTypeKVCacheSpecs)
    # 3584 / 32 == 7168 / 64 == 112 hot blocks per request.
    assert hot_spec.first_spec.blocks_per_request == 112

    num_gpu_blocks = 8
    kv_cache_config = get_kv_cache_config_from_groups(
        vllm_config, groups, num_gpu_blocks * 50688
    )
    assert kv_cache_config.hisparse_host_num_blocks is not None
    assert kv_cache_config.hisparse_host_num_blocks > 0

    device_tensors = [
        t for t in kv_cache_config.kv_cache_tensors if not t.host_resident
    ]
    assert {t.block_stride for t in device_tensors} == {50688}
    indexer_tensors = [
        t
        for t in device_tensors
        if any(name.endswith(".indexer.k_cache") for name in t.layers)
    ]
    assert indexer_tensors
    assert all(t.sub_blocks_per_block == 2 for t in indexer_tensors)

    # prepare_kernel_block_sizes must yield 64 for the 2x64 Indexer group.
    attn_groups: list[list[AttentionGroup]] = []
    for gid, group in enumerate(kv_cache_config.kv_cache_groups):
        if group.role is KVCacheGroupRole.HISPARSE_INDEXER:
            assert isinstance(group.kv_cache_spec, UniformTypeKVCacheSpecs)
            attn_groups.append(
                [
                    AttentionGroup(
                        backend=DeepseekV41IndexerBackend,
                        layer_names=[name],
                        kv_cache_spec=spec,
                        kv_cache_group_id=gid,
                    )
                    for name, spec in group.kv_cache_spec.kv_cache_specs.items()
                ]
            )
        elif isinstance(group.kv_cache_spec, SlidingWindowMLASpec):
            attn_groups.append(
                [
                    AttentionGroup(
                        backend=DeepseekSparseSWABackend,
                        layer_names=group.layer_names,
                        kv_cache_spec=group.kv_cache_spec,
                        kv_cache_group_id=gid,
                    )
                ]
            )
        else:
            attn_groups.append([])

    # Force SM90 kernel block size (64) for the test.
    monkeypatch.setattr(
        "vllm.platforms.current_platform.is_device_capability_family",
        lambda fam: fam == 90,
    )
    kernel_block_sizes = prepare_kernel_block_sizes(kv_cache_config, attn_groups)
    indexer_gid = next(
        i
        for i, g in enumerate(kv_cache_config.kv_cache_groups)
        if g.role is KVCacheGroupRole.HISPARSE_INDEXER
    )
    assert kernel_block_sizes[indexer_gid] == 64

    # Allocate caches on CPU with mocked host pinning and check zero byte overlap.
    monkeypatch.setattr(runtime_module, "pin_tensor", lambda t: None)
    host_pool = HiSparseHostPool(vllm_config, kv_cache_config)
    kv_caches = allocate_hisparse_kv_caches(
        kv_cache_config,
        torch.device("cpu"),
        KVCacheLayout.BLHNC,
        kernel_block_sizes,
        host_pool,
    )

    # Every Indexer layer must have num_gpu_blocks * 2 kernel blocks, stride 25,344B.
    idx_names = indexer_groups[0].layer_names
    for idx_i, name in enumerate(idx_names):
        view = kv_caches[name]
        assert view.shape[0] == num_gpu_blocks * 2
        assert view.stride(0) * view.element_size() == 25344
        expected_rows = 64 if name.startswith("model.layers.20.") else 32
        assert view.shape[2] == expected_rows
        assert view.shape[3] == 132
        # Fill each sub-block with a distinct tag.
        view[2 * 3 + 0].fill_(10 + idx_i)
        view[2 * 3 + 1].fill_(50 + idx_i)

    # Verify zero overlap across all 4 indexer layers and both sub-blocks.
    for idx_i, name in enumerate(idx_names):
        view = kv_caches[name]
        assert torch.all(view[2 * 3 + 0] == 10 + idx_i)
        assert torch.all(view[2 * 3 + 1] == 50 + idx_i)


def test_hisparse_watermark_dual_target_and_lazy_spill():
    """<80% lands direct GPU Resident; >=80% lands Host DRAM + lazy D2H victim spill."""
    init_none_hash(sha256)
    block_size = 16
    hot_blocks_per_req = 4
    # Build a compact DSV4.1-like HMA config: Source(host), Indexer(2x), Resident, Hot.
    src_spec = MLAAttentionSpec(
        block_size=block_size,
        num_kv_heads=1,
        head_size=512,
        dtype=torch.uint8,
        tokens_per_state=2,
        state_content_bytes=288,
        cache_role=SparseCacheRole.SPARSE,
        is_index_group_leader=True,
    )
    idx_spec = MLAAttentionSpec(
        block_size=block_size * 2,
        num_kv_heads=1,
        head_size=132,
        dtype=torch.uint8,
        tokens_per_state=2,
        cache_role=SparseCacheRole.INDEXER,
    )
    res_spec = UniformTypeKVCacheSpecs(
        block_size=block_size,
        kv_cache_specs={
            f"l0{HISPARSE_RESIDENT_SUFFIX}": (
                __import__(
                    "vllm.v1.kv_cache_interface", fromlist=["HiSparseResidentSpec"]
                ).HiSparseResidentSpec(
                    block_size=block_size,
                    page_size=2304,
                    tokens_per_state=2,
                    use_strided_cache=True,
                )
            ),
        },
    )
    hot_spec = UniformTypeKVCacheSpecs(
        block_size=block_size,
        kv_cache_specs={
            f"l0{HISPARSE_HOT_SUFFIX}": (
                __import__(
                    "vllm.v1.kv_cache_interface", fromlist=["HiSparseHotSpec"]
                ).HiSparseHotSpec(
                    block_size=block_size,
                    page_size=2304,
                    blocks_per_request=hot_blocks_per_req,
                    tokens_per_state=2,
                    use_strided_cache=True,
                )
            ),
        },
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=100,  # 99 usable GPU blocks; 80% threshold = 79 blocks.
        hisparse_host_num_blocks=200,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["l0"],
                src_spec,
                host_resident=True,
                enable_kv_transfer=True,
                role=KVCacheGroupRole.HISPARSE_SOURCE,
            ),
            KVCacheGroupSpec(
                ["l0.idx"],
                idx_spec,
                host_resident=False,
                enable_kv_transfer=True,
                role=KVCacheGroupRole.HISPARSE_INDEXER,
            ),
            KVCacheGroupSpec(
                [f"l0{HISPARSE_RESIDENT_SUFFIX}"],
                res_spec,
                host_resident=False,
                enable_kv_transfer=False,
            ),
            KVCacheGroupSpec(
                [f"l0{HISPARSE_HOT_SUFFIX}"],
                hot_spec,
                host_resident=False,
                enable_kv_transfer=False,
            ),
        ],
    )
    manager = KVCacheManager(
        kv_cache_config=kv_cache_config,
        max_model_len=4096,
        enable_caching=True,
        hash_block_size=block_size,
        scheduler_block_size=block_size * 2,
    )
    coordinator = get_hisparse_coordinator(
        manager,
        offload_kv_usage_threshold=0.80,
        eager_host_mirror=False,
        max_spill_pages_per_step=4,
    )
    hasher = get_request_block_hasher(block_size, sha256)

    def make_req(req_id: str, n_tokens: int, base: int) -> Request:
        return Request(
            request_id=req_id,
            prompt_token_ids=list(range(base, base + n_tokens)),
            sampling_params=SamplingParams(max_tokens=16),
            pooling_params=None,
            block_hasher=hasher,
        )

    # Phase A: Below 80% -> GPU-resident direct P/D landing (0 hot blocks!).
    req_low = make_req("req-low", 20 * block_size, 1000)
    blocks_low = manager.allocate_slots(
        req_low,
        num_new_tokens=0,
        num_new_computed_tokens=0,
        num_external_computed_tokens=20 * block_size,
        delay_cache_blocks=True,
    )
    assert blocks_low is not None
    all_blocks_low = manager.get_blocks("req-low")
    assert coordinator.is_import_gpu_resident("req-low") is True
    assert len(all_blocks_low.blocks[2]) == 20  # All 20 pages allocated on GPU Resident
    assert all(b.block_id != 0 for b in all_blocks_low.blocks[2])
    assert len(all_blocks_low.blocks[3]) == 0  # Zero Hot blocks allocated below 80%!

    # Verify NixlPullConnectorScheduler routes Transfer Group 0 -> Resident GPU blocks!
    nixl_sched = object.__new__(NixlPullConnectorScheduler)
    nixl_sched._kv_cache_manager = manager
    nixl_sched.kv_cache_config = kv_cache_config
    nixl_sched._reqs_in_batch = set()
    nixl_sched._reqs_need_save = {}
    nixl_sched._reqs_need_recv = {}
    nixl_sched._reqs_use_resident_vram = set()
    nixl_sched._reqs_not_processed = set()
    nixl_sched.blocks_per_sw = [0, 0]
    nixl_sched._ssm_spec_blocks = [None, None]
    nixl_sched._has_mamba = False
    nixl_sched.use_host_buffer = False
    nixl_sched.is_bidirectional_kv_xfer_enabled = False
    nixl_sched._is_hma_required = True
    req_low.kv_transfer_params = {
        "do_remote_prefill": True,
        "remote_engine_id": "P",
        "remote_request_id": "req-low-P",
        "remote_host": "localhost",
        "remote_port": 1,
        "remote_block_ids": [list(range(1, 21)), list(range(1, 21))],
    }
    nixl_sched.update_state_after_alloc(req_low, all_blocks_low, 20 * block_size)
    recv_meta = nixl_sched._reqs_need_recv["req-low"]
    assert "req-low" in nixl_sched._reqs_use_resident_vram
    assert recv_meta[1][0] == [b.block_id for b in all_blocks_low.blocks[2]]

    # Finish import: GPU-resident import must NOT emit tail restore transfers.
    coordinator.finish_host_import("req-low", failed=False)
    assert not coordinator.build_offload_command().page_transfers
    assert coordinator.all_context_pages_resident([("req-low", 20 * block_size - 1, 1)])

    # Add a short GPU-resident request (3 pages <= hot_cost=4) that must NEVER spill.
    req_tiny = make_req("req-tiny", 3 * block_size, 2000)
    blocks_tiny = manager.allocate_slots(
        req_tiny,
        num_new_tokens=0,
        num_external_computed_tokens=3 * block_size,
        delay_cache_blocks=True,
    )
    assert blocks_tiny is not None
    assert coordinator.is_import_gpu_resident("req-tiny") is True
    coordinator.finish_host_import("req-tiny", failed=False)

    # Add a medium GPU-resident request (14 pages -> 21 GPU blocks, stays < 80%).
    req_mid = make_req("req-mid", 14 * block_size, 3000)
    blocks_mid = manager.allocate_slots(
        req_mid,
        num_new_tokens=0,
        num_external_computed_tokens=14 * block_size,
        delay_cache_blocks=True,
    )
    assert blocks_mid is not None
    assert coordinator.is_import_gpu_resident("req-mid") is True
    coordinator.finish_host_import("req-mid", failed=False)

    # Phase B: Projected post-admission usage crosses 80% -> Host DRAM landing!
    req_high = make_req("req-high", 12 * block_size, 4000)
    blocks_high = manager.allocate_slots(
        req_high,
        num_new_tokens=0,
        num_external_computed_tokens=12 * block_size,
        delay_cache_blocks=True,
    )
    assert blocks_high is not None
    all_blocks_high = manager.get_blocks("req-high")
    assert coordinator.is_import_gpu_resident("req-high") is False
    assert len(all_blocks_high.blocks[3]) == hot_blocks_per_req  # Hot buffer acquired!
    assert len(all_blocks_high.blocks[2]) == 12
    assert all(b.block_id == 0 for b in all_blocks_high.blocks[2][:-1])
    assert all_blocks_high.blocks[2][-1].block_id != 0  # Tail resident page only!

    req_high.kv_transfer_params = {
        "do_remote_prefill": True,
        "remote_engine_id": "P",
        "remote_request_id": "req-high-P",
        "remote_host": "localhost",
        "remote_port": 1,
        "remote_block_ids": [list(range(1, 13)), list(range(1, 13))],
    }
    nixl_sched.update_state_after_alloc(req_high, all_blocks_high, 12 * block_size)
    assert "req-high" not in nixl_sched._reqs_use_resident_vram  # Host DRAM!
    assert nixl_sched._reqs_need_recv["req-high"][1][0] == [
        b.block_id for b in all_blocks_high.blocks[0]
    ]

    coordinator.finish_host_import("req-high", failed=False)
    # Tail restore transfer is scheduled for Host-imported req-high.
    cmd_restore = coordinator.build_offload_command()
    assert cmd_restore is not None
    assert any(t.restore for t in cmd_restore.page_transfers)

    # Admit two more Host-backed requests so actual free GPU blocks drop <= 20 (80% used).
    for idx in (2, 3):
        r = make_req(f"req-high-{idx}", 12 * block_size, 4000 + idx * 1000)
        b = manager.allocate_slots(
            r,
            num_new_tokens=0,
            num_external_computed_tokens=12 * block_size,
            delay_cache_blocks=True,
        )
        assert b is not None
        assert coordinator.is_import_gpu_resident(r.request_id) is False
        coordinator.finish_host_import(r.request_id, failed=False)
    _ = coordinator.build_offload_command()  # drain tail restores
    assert manager.block_pool.get_num_free_blocks() <= coordinator.transition_watermark

    # Phase C: advance_scheduled above 80% -> longest GPU-resident victim (req-low,
    # 20 pages) is selected, acquires Hot buffer lazily on next alloc, and spills <= 4/step.
    coordinator.advance_scheduled(
        [
            ("req-low", 20 * block_size),
            ("req-tiny", 3 * block_size),
            ("req-mid", 14 * block_size),
            ("req-high", 12 * block_size),
        ]
    )
    cmd_spill = coordinator.build_offload_command()
    assert cmd_spill is not None
    spill_transfers = [t for t in cmd_spill.page_transfers if not t.restore]
    assert 0 < len(spill_transfers) <= 4  # Throttled by max_spill_pages_per_step=4!
    # Tiny request (3 pages <= 4 hot blocks) must NOT require or hold hot blocks.
    assert "req-tiny" not in coordinator.hot_managers[0].hot_required
    assert len(coordinator.hot_managers[0].req_to_blocks["req-tiny"]) == 0
    # Victim req-low is marked for lazy Hot buffer acquisition.
    assert "req-low" in coordinator.hot_managers[0].hot_required

    # Next scheduling step allocates req-low's Hot buffer lazily!
    req_low.num_computed_tokens = 20 * block_size
    req_low.append_output_token_ids(9999)
    alloc_low_hot = manager.allocate_slots(req_low, num_new_tokens=1)
    assert alloc_low_hot is not None
    assert len(coordinator.hot_managers[0].req_to_blocks["req-low"]) == hot_blocks_per_req

    # Complete DMA spills -> resident GPU pages are unpinned back to the free pool!
    gpu_free_before_unpin = manager.block_pool.get_num_free_blocks()
    tids = {t.transfer_id: 1 for t in spill_transfers}
    coordinator.update_spills(tids, tids)
    gpu_free_after_unpin = manager.block_pool.get_num_free_blocks()
    assert gpu_free_after_unpin == gpu_free_before_unpin + len(spill_transfers)

    # Allocating fresh GPU blocks reuses those unpinned pages -> residency updates emit 0!
    reused_blocks = manager.block_pool.get_new_blocks(gpu_free_after_unpin)
    assert len(reused_blocks) == gpu_free_after_unpin
    updates = coordinator.take_residency_updates({"req-low"})
    assert "req-low" in updates
    assert 0 in updates["req-low"].block_ids[0]


def test_multi_cr_dma_transfers_row_mirrors_and_tail_restore(monkeypatch):
    """Multi-CR (cr=2 32 rows/blk + cr=1 64 rows/blk) DMA copies exact bytes."""
    sched_block_size = 64
    row_width = 288
    block_stride = 50688
    num_res_blocks = 4
    num_host_blocks = 4

    # Single shared GPU slab matching DSV4.1 packing: L0 at off 0 (32x288), L1 at off 27648 (64x288).
    slab = torch.zeros(num_res_blocks * block_stride, dtype=torch.uint8)
    res_l0 = torch.as_strided(
        slab, size=(num_res_blocks, 32, row_width), stride=(block_stride, row_width, 1), storage_offset=0
    )
    res_l1 = torch.as_strided(
        slab, size=(num_res_blocks, 64, row_width), stride=(block_stride, row_width, 1), storage_offset=27648
    )
    host_l0 = torch.zeros(num_host_blocks * 32, row_width, dtype=torch.uint8)
    host_l1 = torch.zeros(num_host_blocks * 64, row_width, dtype=torch.uint8)

    class _DummyEvent:
        def record(self, stream=None):
            pass

        def query(self):
            return True

        def synchronize(self):
            pass

    monkeypatch.setattr(torch, "Event", _DummyEvent)
    monkeypatch.setattr(torch, "Stream", lambda *a, **k: MagicMock())
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: MagicMock())

    def fake_swap_blocks_batch(src, dst, sizes):
        for s, d, n in zip(src.tolist(), dst.tolist(), sizes.tolist()):
            ctypes.memmove(d, s, n)

    shared_state_indices = torch.zeros(2, dtype=torch.int32)
    handles = []
    for res_view, host_view, rows_per_blk in (
        (res_l0, host_l0, 32),
        (res_l1, host_l1, 64),
    ):
        rt = SimpleNamespace(
            is_group_leader=True,
            eager_host_mirror=False,
            resident_source_index=0,
            host_cache=host_view,
            request_state_indices=shared_state_indices,
            device=torch.device("cpu"),
            begin_forward=MagicMock(),
        )
        h = HiSparseCacheHandle(rt)
        h.view = SimpleNamespace(block_size=rows_per_blk, cache=res_view)
        h.slot_mapping = torch.zeros(16, dtype=torch.int64)
        handles.append(h)

    fake_backend = SimpleNamespace(
        swap_blocks_batch=fake_swap_blocks_batch,
        is_current_stream_capturing=lambda: False,
        supports_shared_host_pool=False,
        stats_dtype=torch.int64,
    )
    monkeypatch.setattr(
        "vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker.get_hisparse_backend",
        lambda: fake_backend,
    )
    worker = HiSparseConnectorWorker(
        SimpleNamespace(
            scheduler_config=SimpleNamespace(max_num_batched_tokens=64),
            num_lookahead_tokens=0,
        ),
        SimpleNamespace(
            host_group_ids=(0,),
            kv_cache_groups=[
                SimpleNamespace(kv_cache_spec=SimpleNamespace(block_size=sched_block_size))
            ],
        ),
    )
    worker.initialize(
        handles,
        ["l0_cr2", "l1_cr1"],
        max_num_reqs=2,
        host_num_blocks=num_host_blocks,
        device=torch.device("cpu"),
        pinned_host_pools=[],
    )
    assert worker.layer_rows_per_block == (32, 64)
    assert worker.layer_tokens_per_state == (2, 1)

    # 1. Full-page spill D2H (res block 2 -> host block 1).
    pattern_l0 = torch.randint(1, 250, (32, row_width), dtype=torch.uint8)
    pattern_l1 = torch.randint(1, 250, (64, row_width), dtype=torch.uint8)
    res_l0[2].copy_(pattern_l0)
    res_l1[2].copy_(pattern_l1)
    worker._enqueue_transfers([SparseKVPageTransfer(1, host_block_id=1, resident_block_ids=(2,))])
    assert torch.equal(host_l0[1 * 32 : 2 * 32], pattern_l0)
    assert torch.equal(host_l1[1 * 64 : 2 * 64], pattern_l1)
    assert torch.all(host_l0[:32] == 0)
    assert torch.all(host_l1[:64] == 0)

    # 2. Tail restore H2D (host block 1 -> res block 3).
    worker._restore_pages(
        [SparseKVPageTransfer(2, host_block_id=1, resident_block_ids=(3,), restore=True)]
    )
    assert torch.equal(res_l0[3], pattern_l0)
    assert torch.equal(res_l1[3], pattern_l1)

    # 3. Row mirror parity cases for cr=2 vs cr=1.
    for tok_off, count, expected_cr2_slice in (
        (0, 1, slice(0, 0)),  # opens pair 0, closes none
        (1, 1, slice(0, 1)),  # closes pair 0
        (2, 1, slice(1, 1)),  # opens pair 1, closes none
        (1, 3, slice(0, 2)),  # tokens 1,2,3 close pairs 0 & 1
        (0, 6, slice(0, 3)),  # tokens 0..5 close pairs 0,1,2
    ):
        host_l0[3 * 32 : 4 * 32].zero_()
        host_l1[3 * 64 : 4 * 64].zero_()
        worker._set_row_mirrors(
            (
                SparseKVRowMirror(
                    source_starts=(2 * sched_block_size + tok_off,),
                    destination_start=3 * sched_block_size + tok_off,
                    num_rows=count,
                ),
            )
        )
        worker._enqueue_row_dma([0, 1])
        # cr=1 always copies [tok_off : tok_off + count]
        assert torch.equal(
            host_l1[3 * 64 + tok_off : 3 * 64 + tok_off + count],
            pattern_l1[tok_off : tok_off + count],
        )
        # cr=2 copies only closed compressed rows!
        if expected_cr2_slice.stop > expected_cr2_slice.start:
            assert torch.equal(
                host_l0[3 * 32 + expected_cr2_slice.start : 3 * 32 + expected_cr2_slice.stop],
                pattern_l0[expected_cr2_slice],
            )
        else:
            assert torch.all(host_l0[3 * 32 : 4 * 32] == 0)


def test_nixl_dsv41_dual_target_and_subblock_trim():
    """NIXL handles [1, 2] group ratios, trims odd Indexer sub-block, and dual-routes VRAM vs DRAM."""
    worker = object.__new__(NixlPullConnectorWorker)
    worker.engine_id = "D"
    worker.tp_rank = 0
    worker.block_size = 64
    worker._physical_blocks_per_logical_kv_block = 1
    worker._group_physical_blocks_per_logical = [1, 2]
    worker.enable_permute_local_kv = False
    worker.enable_heterogeneous_attn_post_process = False
    worker._engine_last_active = {}
    worker._handshake_lock = __import__("threading").RLock()
    worker._handshake_futures = {}
    worker._bidirectional_kv_xfer_enabled = False
    worker._recving_transfers = {}
    worker._failed_remote_engines = set()
    worker._disconnected_remote_engines = set()
    worker._invalid_remote_engines = set()
    worker._remote_registration_generations = {}
    worker.use_mla, worker._has_mamba = True, False
    worker.dcp_size, worker.dcp_rank = 1, 0
    worker.vllm_config = SimpleNamespace(uses_dsv41_encoder_only_handoff=True)
    spec64 = MLAAttentionSpec(block_size=64, num_kv_heads=1, head_size=8, dtype=torch.uint8)
    spec128 = MLAAttentionSpec(block_size=128, num_kv_heads=1, head_size=8, dtype=torch.uint8)
    worker.kv_cache_config = KVCacheConfig(
        num_blocks=100,
        hisparse_host_num_blocks=200,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["l2", "l20"], spec64, host_resident=True, enable_kv_transfer=True),
            KVCacheGroupSpec(["l2.idx", "l20.idx"], spec128, enable_kv_transfer=True),
        ],
    )
    worker._group_spec_types = (MLAAttentionSpec, MLAAttentionSpec)
    worker._dcp_replicated_groups = set()
    # 4 regions: 0,1 = Source (DRAM/Host, group 0); 2,3 = Indexer (VRAM, group 1).
    worker.region_group_ids = [0, 0, 1, 1]
    worker.region_mem_types = ["DRAM", "DRAM", "VRAM", "VRAM"]
    worker.dst_region_group_ids = {"P": [0, 0, 0, 0]}
    worker._dst_pairs = {
        "P": region_pairs_by_index(4, groups=[0, 0, 1, 1], groups_match=False)
    }
    worker.num_regions = 4
    worker.block_len_per_layer = [9216, 18432, 4608, 8704]
    worker.transfer_topo = MagicMock()
    worker.transfer_topo.tp_ratio.return_value = 1
    worker.transfer_topo.block_size_ratio.return_value = 1
    worker.transfer_topo.get_engine_info.return_value = SimpleNamespace(
        remote_tp_size=1,
        remote_dcp_size=1,
        remote_block_size=64,
        remote_physical_blocks_per_logical=1,
    )
    worker.tp_mappings = {"P": TPMapping(((0,), (0,)), (0,), {0: 0}, 0)}
    worker._mixed_mem_types = True
    worker.src_xfer_handles_by_block_size = {64: 11}
    worker._dram_src_handles_by_block_size = {64: 22}
    worker._hisparse_resident_src_handle = 33
    worker._hisparse_resident_region_offsets = {0: 0, 1: 100}
    worker.dst_xfer_side_handles = {"P": {0: 44}}
    worker.dst_num_blocks = {"P": 100, "D": 100}
    worker.dst_region_num_blocks = {"P": [100, 100, 100, 100], "D": [200, 200, 200, 200]}
    worker._remote_agents = {"P": {(0, 0): "P-rank0"}}
    worker._engine_by_address = {("localhost", 1): "P"}
    worker._read_blocks_mixed = MagicMock()
    worker._read_blocks_resident_vram = MagicMock()
    worker.nixl_wrapper = MagicMock()

    # 3 blocks (192 tokens) -> P has 3 blocks, D has 3 source blocks + 2 logical
    # Indexer blocks (= 4 physical sub-blocks; trailing 4th must trim cleanly to 3!).
    for use_resident_vram in (True, False):
        worker._read_blocks_mixed.reset_mock()
        worker._read_blocks_resident_vram.reset_mock()
        meta = NixlConnectorMetadata()
        meta.add_new_req_to_recv(
            request_id="req-odd",
            local_block_ids=[[10, 11, 12], [20, 21]],
            local_num_computed_blocks=(0, 0),
            awaiting_kvs=True,
            kv_transfer_params={
                "remote_engine_id": "P",
                "remote_request_id": "req-odd-P",
                "remote_host": "localhost",
                "remote_port": 1,
                "remote_num_tokens": 192,
                "remote_block_ids": [[1, 2, 3]],
            },
            hisparse_use_resident_vram=use_resident_vram,
        )
        req_meta = meta.reqs_to_recv["req-odd"]
        req_meta.local_physical_block_ids = worker._logical_to_kernel_block_ids(
            req_meta.local_block_ids, worker._group_physical_blocks_per_logical
        )
        assert req_meta.local_physical_block_ids == [[10, 11, 12], [40, 41, 42, 43]]
        worker._read_blocks_for_req("req-odd", req_meta)
        if use_resident_vram:
            worker._read_blocks_resident_vram.assert_called_once()
            worker._read_blocks_mixed.assert_not_called()
            kwargs = worker._read_blocks_resident_vram.call_args.kwargs
            # Source regions trimmed to [10,11,12], Indexer sub-blocks trimmed from 4 -> 3!
            assert kwargs["local_block_ids"] == [[10, 11, 12], [10, 11, 12], [40, 41, 42], [40, 41, 42]]
            assert kwargs["remote_block_ids"] == [[1, 2, 3], [1, 2, 3], [1, 2, 3], [1, 2, 3]]
        else:
            worker._read_blocks_mixed.assert_called_once()
            worker._read_blocks_resident_vram.assert_not_called()


def test_dsv41_config_metadata_compressor_and_decode_wiring(monkeypatch):
    """Verify config validation, fixed-address resident slot mapping, handoff guard, and decode swap_in."""
    # 1. Config validation: consumer MultiConnector(Nixl+HiSparse) allowed; producer rejected.
    consumer_cfg = _make_dsv41_vllm_config().kv_transfer_config
    assert dsv41_encoder_only_resolve_pd_role(consumer_cfg) == "kv_consumer"
    assert consumer_cfg.kv_connector_extra_config["connectors"][0][
        "dsv41_encoder_only_prefill"
    ] is True

    bad_producer = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role="kv_producer",
        dsv41_encoder_only_prefill=True,
        kv_connector_extra_config={
            "connectors": [
                {"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
                {
                    "kv_connector": "HiSparseConnector",
                    "kv_role": "kv_both",
                    "kv_connector_extra_config": {"host_pool_gib": 8},
                },
            ]
        },
    )
    with pytest.raises(ValueError, match="kv_producer"):
        dsv41_encoder_only_resolve_pd_role(bad_producer)

    # 2. MetadataBuilder fixed-address resident_slot_mapping for cr=2 and cr=1 + handoff mask.
    vllm_config = _make_dsv41_vllm_config()
    for cr in (2, 1):
        spec = MLAAttentionSpec(
            block_size=64,
            num_kv_heads=1,
            head_size=512,
            dtype=torch.uint8,
            tokens_per_state=cr,
            state_content_bytes=288,
        )
        builder = DeepseekV4SparseMLAMetadataBuilder(
            spec, ["layer0"], vllm_config, torch.device("cpu")
        )
        # Skip Triton compressed slot mapping on CPU by mocking it.
        monkeypatch.setattr(
            "vllm.models.deepseek_v41.sparse_mla.get_compressed_slot_mapping",
            lambda num_tokens, *a, out=None, **k: out[:num_tokens].fill_(0),
        )
        src_slots = torch.tensor([64, 65, -1, 67], dtype=torch.int64)
        res_slots = torch.tensor([128, 129, 130, 131], dtype=torch.int64)
        cm = CommonAttentionMetadata(
            query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
            query_start_loc_cpu=torch.tensor([0, 4], dtype=torch.int32),
            seq_lens=torch.tensor([4], dtype=torch.int32),
            seq_lens_cpu_upper_bound=torch.tensor([4], dtype=torch.int32),
            num_reqs=1,
            num_actual_tokens=4,
            max_query_len=4,
            max_seq_len=4,
            block_table_tensor=torch.tensor([[1]], dtype=torch.int32),
            slot_mapping=src_slots,
        )
        cm._token_to_req_indices_cache = torch.zeros(4, dtype=torch.int32)
        md1 = builder.build(0, cm, resident_slot_mapping=res_slots)
        assert md1.resident_slot_mapping is not None
        ptr1 = md1.resident_slot_mapping.data_ptr()
        if cr == 1:
            assert md1.resident_slot_mapping.tolist() == [128, 129, PAD_SLOT_ID, 131]
        else:
            # pos 0 (even) -> PAD, pos 1 (odd) -> 129//2=64, pos 2 (src PAD) -> PAD, pos 3 -> 131//2=65
            assert md1.resident_slot_mapping.tolist() == [PAD_SLOT_ID, 64, PAD_SLOT_ID, 65]

        # Handoff window pass masks every resident slot to PAD_SLOT_ID at the SAME buffer address.
        md2 = builder.build(
            0, cm, resident_slot_mapping=res_slots, is_handoff_window=True
        )
        assert md2.resident_slot_mapping is not None
        assert md2.resident_slot_mapping.data_ptr() == ptr1
        assert md2.resident_slot_mapping.tolist() == [PAD_SLOT_ID] * 4
        assert md2.is_handoff_window is True

        # ReplayAttnMetadata routes kwargs to DeepseekV4SparseMLAMetadataBuilder.
        replay_md = ReplayAttnMetadata(
            torch.zeros(2, dtype=torch.int32),
            resident_slot_mapping=res_slots,
            state_indices=torch.tensor([3, 7], dtype=torch.int64),
            is_handoff_window=True,
            is_handoff_placeholder=False,
        )
        extra = replay_md.get_extra_attn_kwargs(builder, 1)
        assert extra["is_handoff_window"] is True
        assert extra["state_indices"].tolist() == [3]

    # 3. DeepseekCompressor.insert_cache skips writes & finish_kv_update on handoff window.
    rope_mock = MagicMock()
    monkeypatch.setattr("vllm.models.deepseek_v41.compressor.rope_quant_insert", rope_mock)
    handle = MagicMock()
    handle.view = SimpleNamespace(cache=torch.zeros(4, 64, 288, dtype=torch.uint8))
    comp = object.__new__(DeepseekCompressor)
    comp.k_cache_prefix = "l20"
    comp.compress_ratio = 1
    comp._static_forward_context = {"l20": SimpleNamespace(hisparse_cache=handle)}
    meta_win = SimpleNamespace(
        resident_slot_mapping=torch.full((4,), PAD_SLOT_ID, dtype=torch.int64),
        is_handoff_window=True,
    )
    monkeypatch.setattr(
        "vllm.models.deepseek_v41.compressor.get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"l20": meta_win}),
    )
    comp.insert_cache(torch.zeros(4, 512), torch.arange(4), SimpleNamespace(cos_sin_cache=None))
    rope_mock.assert_not_called()
    handle.finish_kv_update.assert_not_called()

    meta_main = SimpleNamespace(
        resident_slot_mapping=torch.tensor([64, 65, 66, 67], dtype=torch.int64),
        is_handoff_window=False,
    )
    monkeypatch.setattr(
        "vllm.models.deepseek_v41.compressor.get_forward_context",
        lambda: SimpleNamespace(attn_metadata={"l20": meta_main}),
    )
    comp.insert_cache(torch.zeros(4, 512), torch.arange(4), SimpleNamespace(cos_sin_cache=None))
    rope_mock.assert_called_once()
    assert rope_mock.call_args.args[3] is handle.view.cache
    assert torch.equal(rope_mock.call_args.args[4], meta_main.resident_slot_mapping)
    handle.finish_kv_update.assert_called_once()

    # 4. _forward_decode: L20 (kv_source+idx_source) uses reset_step=False;
    #    L21 (consumer) reuses cached topk; L24 (idx_source, not kv_source) uses reset_step=True!
    hot_cache = torch.zeros(8, 64, 288, dtype=torch.uint8)
    shared_handle = SimpleNamespace(
        view=SimpleNamespace(block_size=64, cache=hot_cache),
        runtime=SimpleNamespace(hot=SimpleNamespace(cache=hot_cache)),
        last_decode_topk_indices=None,
        last_decode_topk_lens=None,
        swap_in=MagicMock(
            return_value=(
                torch.full((2, 4), 7, dtype=torch.int32),
                torch.tensor([4, 0], dtype=torch.int32),
            )
        ),
    )
    ctx = {"l20": SimpleNamespace(hisparse_cache=shared_handle)}
    swa_md = SimpleNamespace(
        num_decodes=1,
        num_decode_tokens=2,
        is_valid_token=torch.tensor([True, False]),
        token_to_req_indices=torch.tensor([0, 0], dtype=torch.int32),
    )
    fla_md = DeepseekV4FlashMLAMetadata(
        num_reqs=1,
        max_query_len=2,
        max_seq_len=10,
        num_actual_tokens=2,
        query_start_loc=torch.tensor([0, 2], dtype=torch.int32),
        slot_mapping=torch.tensor([0, 1], dtype=torch.int64),
        block_table=torch.tensor([[1]], dtype=torch.int32),
        req_id_per_token=torch.tensor([0, 0], dtype=torch.int32),
        block_size=64,
        topk_tokens=4,
        num_decode_tokens=2,
    )

    def make_attn_stub(is_kv_source: bool, is_index_source: bool):
        layer = object.__new__(DeepseekV4FlashMLAAttention)
        layer.compress_ratio = 1
        layer.compressed_cache_prefix = "l20"
        layer.is_kv_source = is_kv_source
        layer.is_index_source = is_index_source
        layer.hisparse_cache = shared_handle if is_kv_source else None
        layer._static_forward_context = ctx
        layer.topk_indices_buffer = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 8]], dtype=torch.int32)
        layer._decode_with_indices = MagicMock()
        return layer

    l20 = make_attn_stub(True, True)
    l21 = make_attn_stub(False, False)
    l24 = make_attn_stub(False, True)
    q = torch.zeros(2, 64, 512)
    pos = torch.arange(2)
    out = torch.zeros_like(q)

    l20._forward_decode(q, pos, None, swa_md, fla_md, False, out)
    assert shared_handle.swap_in.call_count == 1
    assert shared_handle.swap_in.call_args.kwargs["reset_step"] is True
    # Invalid second token must have been masked to -1 before swap_in!
    passed_topk = shared_handle.swap_in.call_args.args[2]
    assert passed_topk[0].tolist() == [1, 2, 3, 4]
    assert passed_topk[1].tolist() == [-1, -1, -1, -1]
    assert l20._decode_with_indices.call_args.args[2] is hot_cache

    l21._forward_decode(q, pos, None, swa_md, fla_md, False, out)
    assert shared_handle.swap_in.call_count == 1  # Consumer reused cached indices!
    assert l21._decode_with_indices.call_args.args[2] is hot_cache

    l24._forward_decode(q, pos, None, swa_md, fla_md, False, out)
    assert shared_handle.swap_in.call_count == 2  # L24 index source called swap_in!
    assert shared_handle.swap_in.call_args.kwargs["reset_step"] is True


def test_dsv41_prefill_window_pass_resident_and_host_staging(monkeypatch):
    """Verify _forward_prefill handles placeholder, all-resident, and host-staged paths."""
    from vllm.models.deepseek_v41.nvidia import flashmla as flashmla_mod
    from vllm.models.deepseek_v41.nvidia.flashmla import DeepseekV4FlashMLAAttention
    from vllm.models.deepseek_v41.sparse_mla import DeepseekV4FlashMLAMetadata

    dequant_calls: list[dict] = []

    def fake_dequant(dst, cache, *, seq_lens, gather_lens, block_table, block_size, offset):
        dequant_calls.append(
            {
                "cache": cache,
                "block_table": block_table.clone(),
                "block_size": block_size,
                "offset": offset,
            }
        )

    class DummyWorkspace:
        def get_simultaneous(self, *specs):
            return tuple(torch.zeros(shape, dtype=dtype) for shape, dtype in specs)

        def get_retained(self, _key, shape, dtype):
            return torch.zeros(shape, dtype=dtype), False

    monkeypatch.setattr(flashmla_mod, "dequantize_and_gather_k_cache", fake_dequant)
    monkeypatch.setattr(flashmla_mod, "current_workspace_manager", lambda: DummyWorkspace())
    monkeypatch.setattr(
        flashmla_mod,
        "combine_topk_swa_indices",
        lambda *args, **kwargs: (args[0], torch.zeros(4, dtype=torch.int32)),
    )

    resident_cache = torch.zeros(8, 32, 288, dtype=torch.uint8)
    host_cache = torch.zeros(8, 32, 288, dtype=torch.uint8)
    staged_cache = torch.zeros(4, 32, 288, dtype=torch.uint8)
    # Request state 2 holds resident blocks [5, 6]
    res_state_table = torch.zeros(4, 4, dtype=torch.int32)
    res_state_table[2, :2] = torch.tensor([5, 6], dtype=torch.int32)

    gather_mock = MagicMock(return_value=staged_cache)
    handle = SimpleNamespace(
        view=SimpleNamespace(block_size=32, cache=resident_cache),
        block_table=res_state_table,
        all_context_pages_resident=True,
        runtime=SimpleNamespace(
            request_state_indices=torch.tensor([2], dtype=torch.int32),
            gather_prefill_cache=gather_mock,
        ),
    )

    layer = object.__new__(DeepseekV4FlashMLAAttention)
    layer.compress_ratio = 2
    layer.compressed_cache_prefix = "l2"
    layer.is_kv_source = True
    layer.is_index_source = True
    layer.hisparse_cache = handle
    layer._static_forward_context = {"l2": layer}
    layer.window_size = 128
    layer.max_num_batched_tokens = 16
    layer.PREFILL_CHUNK_SIZE = 16
    layer.scale = 1.0
    layer.attn_sink = None
    layer.use_pcp = False
    layer.topk_indices_buffer = torch.zeros((4, 8), dtype=torch.int32)
    layer._prefill_chunk = MagicMock()

    swa_md = SimpleNamespace(
        num_prefill_tokens=4,
        num_decodes=0,
        num_decode_tokens=0,
        prefill_seq_lens=torch.tensor([128], dtype=torch.int32),
        prefill_seq_lens_cpu=torch.tensor([128], dtype=torch.int32),
        prefill_gather_lens=torch.tensor([4], dtype=torch.int32),
        query_start_loc_cpu=torch.tensor([0, 4], dtype=torch.int32),
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        block_table=torch.tensor([[1, 2]], dtype=torch.int32),
        block_size=64,
        prefill_replay_start=torch.tensor([0], dtype=torch.int32),
        get_prefill_chunk_plan=lambda **_kw: [(0, 1, 64, 192)],
    )
    q = torch.zeros(4, 16, 512, dtype=torch.bfloat16)
    pos = torch.arange(4, dtype=torch.int32)
    swa_cache = torch.zeros(4, 64, 288, dtype=torch.uint8)
    out = torch.zeros_like(q)

    # 1. Placeholder pass: uses resident_cache directly with chunk_bt (null blocks).
    dequant_calls.clear()
    md_placeholder = DeepseekV4FlashMLAMetadata(
        num_reqs=1,
        max_query_len=4,
        max_seq_len=128,
        num_actual_tokens=4,
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        slot_mapping=torch.zeros(4, dtype=torch.int64),
        block_table=torch.tensor([[0, 0]], dtype=torch.int32),
        req_id_per_token=torch.zeros(4, dtype=torch.int32),
        block_size=64,
        topk_tokens=8,
        is_handoff_window=True,
        is_handoff_placeholder=True,
    )
    layer._forward_prefill(q, pos, host_cache, swa_cache, out, md_placeholder, swa_md)
    assert dequant_calls[0]["cache"] is resident_cache
    assert dequant_calls[0]["block_table"].tolist() == [[0, 0]]
    assert dequant_calls[0]["block_size"] == 32
    assert gather_mock.call_count == 0

    # 2. All-resident fast path: indexes resident_state_table by state_indices=[2] -> [5, 6].
    dequant_calls.clear()
    md_resident = DeepseekV4FlashMLAMetadata(
        num_reqs=1,
        max_query_len=4,
        max_seq_len=128,
        num_actual_tokens=4,
        query_start_loc=torch.tensor([0, 4], dtype=torch.int32),
        slot_mapping=torch.zeros(4, dtype=torch.int64),
        block_table=torch.tensor([[1, 2]], dtype=torch.int32),
        req_id_per_token=torch.zeros(4, dtype=torch.int32),
        block_size=64,
        topk_tokens=8,
        state_indices=torch.tensor([2], dtype=torch.int32),
        is_handoff_window=True,
    )
    layer._forward_prefill(q, pos, host_cache, swa_cache, out, md_resident, swa_md)
    assert dequant_calls[0]["cache"] is resident_cache
    assert dequant_calls[0]["block_table"][0, :2].tolist() == [5, 6]
    assert gather_mock.call_count == 0

    # 3. Host/mixed window pass: builds staging plan, ensures GPU sources, calls gather_prefill_cache.
    dequant_calls.clear()
    handle.all_context_pages_resident = False
    layer._forward_prefill(q, pos, host_cache, swa_cache, out, md_resident, swa_md)
    assert gather_mock.call_count == 1
    assert gather_mock.call_args.args[0] is host_cache
    assert gather_mock.call_args.kwargs["resident_cache"] is resident_cache
    assert dequant_calls[0]["cache"] is staged_cache
    assert dequant_calls[0]["block_size"] == 32


def test_hisparse_connector_skips_decode_mirrors_when_lazy():
    """Verify build_connector_meta skips row mirrors on pure decode in lazy watermark mode."""
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
        HiSparseConnectorScheduler,
    )
    from vllm.v1.hisparse.types import SparseKVOffloadCommand

    def make_sched(*, eager_host_mirror: bool, threshold: float | None):
        sched = object.__new__(HiSparseConnectorScheduler)
        sched.requests = {"r1": SimpleNamespace(num_tokens=100, num_output_placeholders=0)}
        sched.max_decode_tokens = 6
        sched.async_speculative = False
        sched.draft_kv_lookahead = 0
        coord = SimpleNamespace(
            host_group_id=0,
            eager_host_mirror=eager_host_mirror,
            offload_kv_usage_threshold=threshold,
            advance_scheduled=MagicMock(),
            build_offload_command=MagicMock(
                return_value=SparseKVOffloadCommand(page_transfers=[])
            ),
            take_host_block_copies=MagicMock(return_value=()),
            build_row_mirrors=MagicMock(return_value=(("mirror",),)),
            all_context_pages_resident=MagicMock(return_value=True),
            take_residency_updates=MagicMock(return_value={}),
        )
        sched.coordinator = coord
        return sched, coord

    sched_out_decode = SimpleNamespace(
        has_sync_kv_loads=False,
        scheduled_new_reqs=[],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["r1"], num_computed_tokens=[95], new_block_ids=[None]
        ),
        num_scheduled_tokens={"r1": 5},  # <= max_decode_tokens=6
    )

    # Lazy watermark mode: pure decode batch must skip build_row_mirrors!
    sched_lazy, coord_lazy = make_sched(eager_host_mirror=False, threshold=0.80)
    meta_lazy = sched_lazy.build_connector_meta(sched_out_decode)
    assert meta_lazy.row_mirrors == {}
    assert coord_lazy.build_row_mirrors.call_count == 0

    # Lazy watermark mode: mixed decode + 128-token P/D handoff window must
    # ALSO skip build_row_mirrors so handoffs do not force a synchronous
    # slot_mapping D2H stall on every arriving request!
    sched_lazy.requests["r_handoff"] = SimpleNamespace(
        num_tokens=4096, num_output_placeholders=0
    )
    sched_out_mixed = SimpleNamespace(
        has_sync_kv_loads=False,
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="r_handoff", num_computed_tokens=3968, block_ids=[[1, 2]]
            )
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["r1"], num_computed_tokens=[95], new_block_ids=[None]
        ),
        num_scheduled_tokens={"r_handoff": 128, "r1": 5},
    )
    meta_mixed = sched_lazy.build_connector_meta(sched_out_mixed)
    assert meta_mixed.row_mirrors == {}
    assert coord_lazy.build_row_mirrors.call_count == 0

    # Lazy watermark mode: large local chunked prefill (> 256 tokens) still
    # emits row mirrors only for that large prefill request, not decode peers.
    sched_lazy.requests["r_prefill"] = SimpleNamespace(
        num_tokens=2048, num_output_placeholders=0
    )
    sched_out_prefill = SimpleNamespace(
        has_sync_kv_loads=False,
        scheduled_new_reqs=[
            SimpleNamespace(
                req_id="r_prefill", num_computed_tokens=0, block_ids=[[3, 4]]
            )
        ],
        scheduled_cached_reqs=SimpleNamespace(
            req_ids=["r1"], num_computed_tokens=[95], new_block_ids=[None]
        ),
        num_scheduled_tokens={"r_prefill": 1024, "r1": 5},
    )
    meta_prefill = sched_lazy.build_connector_meta(sched_out_prefill)
    assert list(meta_prefill.row_mirrors.keys()) == ["r_prefill"]
    assert coord_lazy.build_row_mirrors.call_count == 1

    # Eager mode: pure decode batch must still emit row mirrors!
    sched_eager, coord_eager = make_sched(eager_host_mirror=True, threshold=0.80)
    meta_eager = sched_eager.build_connector_meta(sched_out_decode)
    assert "r1" in meta_eager.row_mirrors
    assert coord_eager.build_row_mirrors.call_count == 1


def test_dsv41_hisparse_subblock_nixl_block_size_and_packed_expand():
    """Verify sub_blocks_per_block=2 keeps NIXL physical block_size=64 and
    _expand_remote_packed_rows restores per-layer group IDs."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        NixlBaseConnectorWorker,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        NixlAgentMetadata,
    )
    from vllm.v1.hisparse.layout import get_hisparse_kv_cache_groups
    from vllm.v1.kv_cache_interface import KVCacheConfig, KVCacheGroupSpec, KVCacheTensor

    # 1. Unresolved kv_cache_layout must not crash get_hisparse_kv_cache_groups
    #    during worker get_kv_cache_spec().
    vllm_cfg = _make_dsv41_vllm_config()
    vllm_cfg.cache_config.get_resolved_kv_cache_layout = MagicMock(
        side_effect=ValueError("KV cache layout has not been resolved yet")
    )
    specs = _make_dsv41_specs()
    groups = get_hisparse_kv_cache_groups(vllm_cfg, specs)
    indexer_group = next(
        g for g in groups if "model.layers.2.attn.indexer.k_cache" in g.layer_names
    )
    assert indexer_group.kv_cache_spec.block_size == 128

    # 2. _expand_remote_packed_rows restores per-layer group IDs from layer_group_ids
    #    even if the remote packed row carried _SHARED_REGION_GROUP_ID (-1).
    meta = NixlAgentMetadata(
        engine_id="prefill-0",
        agent_metadata=b"meta",
        device_id=0,
        kv_caches_base_addr=[0x100000],
        num_blocks=64,
        block_lens=[69696],
        block_strides=[69696],
        kv_cache_layout="BLHNC",
        block_size=64,
        ssm_sizes=(0, 0),
        ple_block_len=None,
        attn_backend_name="FLASHMLA_SPARSE_DSV41",
        physical_blocks_per_logical_kv_block=1,
        region_num_blocks=[64],
        region_group_ids=[-1],
        region_names=["layers.2.attn"],
        region_mem_types=["VRAM"],
        dcp_size=1,
        pcp_size=1,
        region_members=[["layers.2.attn", "layers.2.attn.indexer.k_cache"]],
        layer_group_ids={
            "layers.2.attn": 0,
            "layers.2.attn.indexer.k_cache": 1,
        },
        packed_member_layouts={
            "layers.2.attn": (0, 9216),
            "layers.2.attn.indexer.k_cache": (9216, 4096),
        },
    )
    NixlBaseConnectorWorker._expand_remote_packed_rows(meta)
    assert meta.region_group_ids == [0, 1]
    assert meta.block_lens == [9216, 4096]
    assert meta.kv_caches_base_addr == [0x100000, 0x100000 + 9216]

    # 3. Transfer block sizes divide sub_blocks_per_block so math.lcm stays 64.
    kv_cfg = KVCacheConfig(
        num_blocks=16,
        kv_cache_tensors=[
            KVCacheTensor(
                size=1024,
                layers=["l2"],
                layer_stride=9216,
                block_stride=9216,
                host_resident=True,
            ),
            KVCacheTensor(
                size=1024,
                layers=["idx2"],
                layer_stride=4096,
                block_stride=50688,
                sub_blocks_per_block=2,
            ),
        ],
        kv_cache_groups=[
            KVCacheGroupSpec(
                layer_names=["l2"],
                kv_cache_spec=specs["model.layers.2.attn"],
                host_resident=True,
            ),
            KVCacheGroupSpec(
                layer_names=["idx2"],
                kv_cache_spec=indexer_group.kv_cache_spec,
            ),
        ],
    )
    sub_blocks_by_layer = {
        layer_name: t.sub_blocks_per_block
        for t in kv_cfg.kv_cache_tensors
        if getattr(t, "sub_blocks_per_block", 1) > 1
        for layer_name in t.layers
    }
    assert sub_blocks_by_layer == {"idx2": 2}
    transfer_sizes = [
        g.kv_cache_spec.block_size
        // next((sub_blocks_by_layer[l] for l in g.layer_names if l in sub_blocks_by_layer), 1)
        for g in kv_cfg.transfer_groups
    ]
    assert transfer_sizes == [64, 64]


def test_dsv41_hisparse_permuted_region_bijection_pull():
    """Verify pull_worker handles 1:1 permuted regions between packed BLHNC P
    and HiSparse D (e.g. remote=[L2,L8,L2.idx,L8.idx] vs local=[L2,L2.idx,L8,L8.idx])."""
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.base_worker import (
        _RegionPairs,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.metadata import (
        RemoteMeta,
        ReqMeta,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.nixl.pull_worker import (
        NixlPullConnectorWorker,
    )

    worker = object.__new__(NixlPullConnectorWorker)
    worker.use_mla = True
    worker._has_mamba = False
    worker.dcp_size = 1
    worker.dcp_rank = 0
    worker.tp_rank = 0
    worker.block_size = 64
    worker._physical_blocks_per_logical_kv_block = 1
    worker._group_physical_blocks_per_logical = [1, 2]
    worker._dcp_replicated_groups = set()
    worker.num_regions = 4
    # Local order: [L2(g0), L2.idx(g1), L8(g0), L8.idx(g1)]
    worker.region_group_ids = [0, 1, 0, 1]
    # Remote order after _expand_remote_packed_rows: [L2(g0), L8(g0), L2.idx(g0), L8.idx(g0)]
    worker.dst_region_group_ids = {"p0": [0, 0, 0, 0]}
    worker._dst_pairs = {
        "p0": _RegionPairs(
            remote=[0, 1, 2, 3],
            local=[0, 2, 1, 3],
            group=[0, 0, 1, 1],
            remote_regions=[0, 1, 2, 3],
            partner=[0, 2, 1, 3],
            groups_match=False,
        )
    }
    worker.kv_cache_config = SimpleNamespace(transfer_group_ids=[0, 1])
    worker.vllm_config = SimpleNamespace(uses_dsv41_encoder_only_handoff=True)
    worker.tp_mappings = {
        "p0": SimpleNamespace(
            all_source_ranks=[0],
            source_ranks_per_group=[[0], [0]],
            local_consumers=1,
        )
    }
    worker.transfer_topo = SimpleNamespace(
        get_engine_info=lambda _eid: SimpleNamespace(
            remote_tp_size=1,
            remote_dcp_size=1,
            remote_block_size=64,
            remote_physical_blocks_per_logical=1,
        ),
        tp_ratio=lambda _tp: 1,
        block_size_ratio=lambda _bs: 1,
    )
    worker._remote_agents = {"p0": {(0, 0): "agent-p0"}}
    worker._invalid_remote_engines = set()
    worker._remote_registration_generations = {"p0": 0}
    worker._engine_last_active = {}
    worker._bidirectional_kv_xfer_enabled = False
    worker._recving_transfers = {}
    worker._engine_clock_offset = {}
    worker._logical_to_kernel_block_ids = lambda b, _r: b
    worker._mixed_mem_types = True
    worker.src_xfer_handles_by_block_size = {64: 1}
    worker._dram_src_handles_by_block_size = {64: 2}
    worker.dst_xfer_side_handles = {"p0": {0: 3}}
    worker.engine_id = "d0"

    captured: list = []
    worker._read_blocks = lambda **kw: captured.append(kw) or True

    # Odd 3 remote 64-token blocks (192 tokens):
    # Main KV allocates 3 blocks [10, 11, 12]; Indexer 2x64 allocates 4 sub-blocks [20, 21, 22, 23].
    meta = ReqMeta(
        local_block_ids=[[10, 11, 12], [10, 11]],
        local_physical_block_ids=[[10, 11, 12], [20, 21, 22, 23]],
        local_num_computed_blocks=(0, 0),
        tp_size=1,
        remote=RemoteMeta(
            block_ids=[[100, 101, 102]],
            engine_id="p0",
            request_id="req-bijection",
            host="127.0.0.1",
            port=1234,
            num_tokens=192,
        ),
        hisparse_use_resident_vram=True,
    )
    worker._read_blocks_for_req("req-bijection", meta)
    assert len(captured) == 1
    spec = captured[0]["read_spec"]
    assert spec.block_ids_by_region is True
    # Local regions: L2(0)=[10,11,12], L2.idx(1)=[20,21,22] (23 trimmed!), L8(2)=[10,11,12], L8.idx(3)=[20,21,22]
    assert spec.local_block_ids == [
        [10, 11, 12],
        [20, 21, 22],
        [10, 11, 12],
        [20, 21, 22],
    ]
    # Remote regions: L2(0), L8(1), L2.idx(2), L8.idx(3) all matched to [100,101,102]
    assert spec.remote_block_ids == [
        [100, 101, 102],
        [100, 101, 102],
        [100, 101, 102],
        [100, 101, 102],
    ]
    # Trimmed odd Indexer sub-block 23 queued for zeroing on local regions 1 and 3 only!
    assert meta.region_blocks_to_zero == [[], [23], [], [23]]

    # Verify _compute_desc_ids preserves pair order (not sorted by np.unique)
    # so _read_blocks_mixed aligns local DRAM/VRAM with matching remote regions!
    worker.region_num_blocks = [1000, 200, 1000, 200]
    remote_descs = worker._compute_desc_ids(
        block_ids=spec.remote_block_ids,
        dst_num_blocks=500,
        block_size_ratio=None,
        physical_blocks_per_logical=1,
        region_num_blocks=[500, 500, 500, 500],
        pairs=([0, 1, 2, 3], [0, 1, 2, 3]),
    )
    local_descs = worker._compute_desc_ids(
        block_ids=spec.local_block_ids,
        dst_num_blocks=1000,
        block_size_ratio=1,
        physical_blocks_per_logical=1,
        region_num_blocks=[1000, 200, 1000, 200],
        pairs=([0, 2, 1, 3], [0, 2, 1, 3]),
    )
    # Local offsets: r0=0, r1=1000, r2=1200, r3=2200
    # Pair order [0, 2, 1, 3] => L2(0+[10,11,12]), L8(1200+[10,11,12]), L2.idx(1000+[20,21,22]), L8.idx(2200+[20,21,22])
    assert local_descs.tolist() == [
        10, 11, 12,
        1210, 1211, 1212,
        1020, 1021, 1022,
        2220, 2221, 2222,
    ]
    assert remote_descs.tolist() == [
        100, 101, 102,
        600, 601, 602,
        1100, 1101, 1102,
        1600, 1601, 1602,
    ]


def test_hisparse_dummy_resident_context_populates_and_restores():
    """Dummy profiling maps valid positive GPU blocks (>0) and restores clean state."""
    from vllm.v1.hisparse.runtime import hisparse_dummy_resident_context

    max_reqs, max_pages, num_blocks = 8, 32, 10
    rsi = torch.full((max_reqs,), -1, dtype=torch.int32)
    residency = torch.zeros((2, max_reqs, max_pages), dtype=torch.int32)
    lru_init = torch.arange(4, dtype=torch.int16)
    index_group = SimpleNamespace(
        device_global_indices=torch.full((max_reqs, 4), 7, dtype=torch.int32),
        lru_init=lru_init,
        lru_slots=torch.zeros((max_reqs, 4), dtype=torch.int16),
        swap_stats=torch.tensor([11, 22], dtype=torch.int64),
    )
    rt = SimpleNamespace(
        is_group_leader=True,
        request_state_indices=rsi,
        device=torch.device("cpu"),
        index_group=index_group,
    )
    handle = HiSparseCacheHandle(rt)
    handle.view = SimpleNamespace(cache=torch.empty((num_blocks, 64, 8), dtype=torch.uint8))
    handle.residency = residency
    handle.all_context_pages_resident = False
    fwd_ctx = {"layer0": SimpleNamespace(hisparse_cache=handle)}

    # Pre-extend 1-block pass must be a safe no-op (block 0 is host-only).
    with hisparse_dummy_resident_context(fwd_ctx, num_committed_blocks=1) as active:
        assert active is False
        assert torch.all(rsi == -1)
        assert torch.all(residency == 0)
        assert handle.all_context_pages_resident is False

    # Committed pass populates request_state_indices=0..N-1 and residency in [1, num_blocks-1].
    with hisparse_dummy_resident_context(fwd_ctx, num_committed_blocks=num_blocks) as active:
        assert active is True
        assert rsi.tolist() == list(range(max_reqs))
        assert int(residency.min().item()) >= 1
        assert int(residency.max().item()) <= num_blocks - 1
        assert handle.all_context_pages_resident is True
        # Distinct rows across requests avoid collapsing to identical blocks.
        assert not torch.equal(residency[0, 0], residency[0, 1])

    # Clean restoration after normal exit.
    assert torch.all(rsi == -1)
    assert torch.all(residency == 0)
    assert handle.all_context_pages_resident is False
    assert torch.all(index_group.device_global_indices == -1)
    assert torch.equal(index_group.lru_slots[0], lru_init)
    assert index_group.swap_stats.tolist() == [0, 0]

    # Clean restoration even when profiling raises an exception.
    with pytest.raises(RuntimeError, match="boom"):
        with hisparse_dummy_resident_context(fwd_ctx, num_committed_blocks=num_blocks):
            assert int(residency.min().item()) >= 1
            raise RuntimeError("boom")
    assert torch.all(rsi == -1)
    assert torch.all(residency == 0)
    assert handle.all_context_pages_resident is False


def test_multi_connector_splits_sync_and_async_start_load_kv(monkeypatch):
    """HiSparse sync loads run in pre_forward while Nixl async loads defer to post_forward."""
    from vllm.distributed.kv_transfer.kv_connector.v1.base import (
        KVConnectorMetadata,
        KVConnectorTransferResults,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
        MultiKVConnectorMetadata,
    )
    from vllm.v1.worker.gpu import kv_connector as gpu_kv_mod
    from vllm.v1.worker.gpu.kv_connector import ActiveKVConnector

    events: list[str] = []

    class _DummyChild:
        def __init__(self, name: str, *, sets_sync: bool = False):
            self.name = name
            self.sets_sync = sets_sync
            self.bound_meta = None

        def build_connector_meta(self, scheduler_output):
            if self.sets_sync:
                scheduler_output.has_sync_kv_loads = True
            return KVConnectorMetadata()

        def handle_preemptions(self, _meta):
            pass

        def bind_connector_metadata(self, meta):
            self.bound_meta = meta

        def clear_connector_metadata(self):
            self.bound_meta = None

        def start_load_kv(self, _ctx, **kwargs):
            assert "sync_only" not in kwargs
            assert "async_only" not in kwargs
            events.append(f"{self.name}.start_load_kv")

        def finish_forward(self):
            events.append(f"{self.name}.finish_forward")

        def wait_for_save(self):
            events.append(f"{self.name}.wait_for_save")

        def get_transfer_results(self, _finished):
            events.append(f"{self.name}.get_transfer_results")
            return KVConnectorTransferResults()

        def get_block_ids_with_load_errors(self):
            return set()

        def get_kv_connector_stats(self):
            return None

        def get_kv_connector_kv_cache_events(self):
            return None

        def build_connector_worker_meta(self):
            return None

    nixl = _DummyChild("nixl", sets_sync=False)
    hisparse = _DummyChild("hisparse", sets_sync=True)

    multi = object.__new__(MultiConnector)
    multi._connectors = [nixl, hisparse]
    multi._requests_to_connector = {}
    multi._requests_load_async = {}
    multi._pending_sync_load_connectors = set()
    multi._extra_async_saves = {}
    multi._connector_metadata = None

    sched_out = SimpleNamespace(has_sync_kv_loads=False, finished_req_ids=set())
    meta = multi.build_connector_meta(sched_out)
    assert isinstance(meta, MultiKVConnectorMetadata)
    assert meta.sync_load_mask == (False, True)
    assert sched_out.has_sync_kv_loads is True
    sched_out.kv_connector_metadata = meta

    monkeypatch.setattr(gpu_kv_mod, "is_forward_context_available", lambda: True)
    monkeypatch.setattr(gpu_kv_mod, "get_forward_context", lambda: SimpleNamespace())

    active = object.__new__(ActiveKVConnector)
    active.vllm_config = SimpleNamespace()
    active.kv_connector = multi
    active._pending_load_kwargs = None
    active._pending_async_load_only = False
    active._disabled = False

    # Normal step: pre_forward -> model forward -> finish_forward -> post_forward
    active.pre_forward(sched_out)
    assert events == ["hisparse.start_load_kv"]
    events.append("model.forward")
    active.finish_forward()
    active.post_forward(set())
    assert events == [
        "hisparse.start_load_kv",
        "model.forward",
        "nixl.finish_forward",
        "hisparse.finish_forward",
        "nixl.start_load_kv",
        "nixl.wait_for_save",
        "hisparse.wait_for_save",
        "nixl.get_transfer_results",
        "hisparse.get_transfer_results",
    ]

    # no_forward still executes both sync and async children before transfer results.
    events.clear()
    sched_out2 = SimpleNamespace(has_sync_kv_loads=False, finished_req_ids=set())
    sched_out2.kv_connector_metadata = multi.build_connector_meta(sched_out2)
    active.no_forward(sched_out2)
    assert events.index("hisparse.start_load_kv") < events.index("nixl.finish_forward")
    assert events.index("hisparse.finish_forward") < events.index("nixl.start_load_kv")
    assert events.index("nixl.start_load_kv") < events.index("nixl.get_transfer_results")

    # External sync match on child 0 (load_async=False) marks only child 0 sync.
    multi2 = object.__new__(MultiConnector)
    c0 = _DummyChild("c0", sets_sync=False)
    c1 = _DummyChild("c1", sets_sync=False)
    c0.get_num_new_matched_tokens = lambda _req, _n: (128, False)
    c1.get_num_new_matched_tokens = lambda _req, _n: (0, False)
    c0.update_state_after_alloc = lambda *_a: None
    c1.update_state_after_alloc = lambda *_a: None
    multi2._connectors = [c0, c1]
    multi2._requests_to_connector = {}
    multi2._requests_load_async = {}
    multi2._pending_sync_load_connectors = set()
    multi2._extra_async_saves = {}
    multi2._connector_metadata = None
    req = SimpleNamespace(request_id="r1")
    assert multi2.get_num_new_matched_tokens(req, 0) == (128, False)
    multi2.update_state_after_alloc(req, SimpleNamespace(), 128)
    sched_out3 = SimpleNamespace(has_sync_kv_loads=True)
    meta3 = multi2.build_connector_meta(sched_out3)
    assert meta3.sync_load_mask == (True, False)
    assert sched_out3.has_sync_kv_loads is True


def test_hisparse_worker_skips_invalidation_until_hot_buffer_populated_and_reuses_staging(
    monkeypatch,
):
    """Below watermark (never read from host), invalidate_blocks is skipped; once active, staging buffer is reused."""
    from collections import deque

    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.connector import (
        HiSparseConnectorMetadata,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.hisparse.worker import (
        HiSparseConnectorWorker,
    )

    compute_stream = MagicMock()
    monkeypatch.setattr(torch.accelerator, "current_stream", lambda: compute_stream)

    invalidated_calls: list[list[int]] = []

    class _FakeRuntime:
        device = torch.device("cpu")
        hot = SimpleNamespace(block_size=4)

        def invalidate_sorted_slots(self, sorted_slots, _state_indices):
            invalidated_calls.append(sorted_slots.tolist())

        def reset_hot_state(self):
            pass

    rt = _FakeRuntime()
    handle = SimpleNamespace(runtime=rt, all_context_pages_resident=True)
    worker = object.__new__(HiSparseConnectorWorker)
    worker.backend = SimpleNamespace(is_current_stream_capturing=lambda: False)
    worker.shared_host_region = None
    worker.host_write_events = (MagicMock(), MagicMock())
    worker.host_write_event = worker.host_write_events[1]
    worker._next_host_write_event = 0
    worker._slot_mapping_staging = None
    worker.cache_handles = [handle]
    worker.kv_sharing_handles = ()
    worker.leader_runtimes = [rt]
    worker.request_state_indices = torch.full((4,), -1, dtype=torch.int32)
    worker.residency = None
    worker._block_row_offsets_by_size = {}
    worker._pending_invalid_block_ids = []
    worker._hot_buffer_populated = False
    worker._invalidate_free_staging = []
    worker._invalidate_pending_staging = deque()
    for name in (
        "_stage_row_mirror_mapping",
        "_finish_previous_step",
        "_release_completed_dma_descriptors",
        "_set_row_mirrors",
        "_clear_forward_mirror_state",
        "_copy_host_blocks",
        "_restore_pages",
    ):
        setattr(worker, name, MagicMock())

    indices = torch.tensor([0, 1], dtype=torch.int32)

    # Step 1: all pages resident -> hot buffer never populated -> skip invalidation.
    worker.start_step(
        HiSparseConnectorMetadata(None, (), (3, 1), {}, True, {}),
        indices,
        ["r0", "r1"],
        num_tokens=2,
    )
    assert worker._hot_buffer_populated is False
    assert invalidated_calls == []
    assert worker._invalidate_free_staging == []

    # Step 2: first non-resident step -> latches _hot_buffer_populated=True and invalidates.
    worker.start_step(
        HiSparseConnectorMetadata(None, (), (2, 0), {}, False, {}),
        indices,
        ["r0", "r1"],
        num_tokens=2,
    )
    assert worker._hot_buffer_populated is True
    assert len(invalidated_calls) == 1
    assert invalidated_calls[0] == [0, 1, 2, 3, 8, 9, 10, 11]
    assert len(worker._invalidate_free_staging) == 1
    first_ptr = worker._invalidate_free_staging[0].data_ptr()

    # Step 3: resident step after latch -> still invalidates and reuses exact staging buffer.
    worker.start_step(
        HiSparseConnectorMetadata(None, (), (1,), {}, True, {}),
        indices,
        ["r0", "r1"],
        num_tokens=2,
    )
    assert len(invalidated_calls) == 2
    assert invalidated_calls[1] == [4, 5, 6, 7]
    assert len(worker._invalidate_free_staging) == 1
    assert worker._invalidate_free_staging[0].data_ptr() == first_ptr

    # Step 4: reset_hot_state clears latch -> skips invalidation again.
    worker.reset_hot_state()
    assert worker._hot_buffer_populated is False
    worker.start_step(
        HiSparseConnectorMetadata(None, (), (5,), {}, True, {}),
        indices,
        ["r0", "r1"],
        num_tokens=2,
    )
    assert len(invalidated_calls) == 2


def test_hisparse_ensure_gpu_sources_direct_index_exact():
    """ensure_gpu_sources must match legacy gather bit-for-bit without
    materializing a (num_unique, res_cols) int64 copy that OOMs on large plans."""
    from vllm.v1.hisparse.runtime import HiSparsePrefillStagingPlan

    for block_size, res_bs in [(64, 64), (64, 32)]:
        num_rows, num_cols, res_cols, num_unique = 8, 64, 128, 96
        bt = torch.randint(0, num_unique, (num_rows, num_cols), dtype=torch.int32)
        host_ids = torch.arange(num_unique, dtype=torch.int32)
        row_ids = (
            host_ids[:, None] * block_size
            + torch.arange(block_size, dtype=torch.int32)[None, :]
        ).reshape(1, -1)
        row_ids[0, :block_size] = -1
        dst_rows = torch.zeros_like(row_ids)
        miss_mask = torch.ones_like(row_ids)
        state_indices = torch.arange(num_rows, dtype=torch.int32) * 2
        res_state_rows = torch.randint(0, 5000, (32, res_cols), dtype=torch.int32)

        plan = HiSparsePrefillStagingPlan(
            block_table=bt,
            row_ids=row_ids,
            dst_rows=dst_rows,
            miss_mask=miss_mask,
            block_size=block_size,
        )
        plan.ensure_gpu_sources(res_state_rows, state_indices, res_bs)

        # Legacy gather reference
        new_bt = bt.to(torch.int64)
        rbt = res_state_rows.index_select(0, state_indices[:num_rows].clamp(min=0))
        flat_pos = torch.arange(num_rows * num_cols)
        rep = torch.full((num_unique,), num_rows * num_cols, dtype=torch.int64)
        rep.scatter_reduce_(
            0, new_bt.reshape(-1), flat_pos, reduce="amin", include_self=True
        )
        rep_row = (rep // num_cols).clamp(max=rbt.shape[0] - 1)
        rep_col = rep % num_cols
        ppb = block_size // res_bs
        res_pos = rep_col[:, None] * ppb + torch.arange(ppb)
        res_blocks_ref = torch.where(
            res_pos < res_cols,
            torch.gather(
                rbt.to(torch.int64)[rep_row], 1, res_pos.clamp(max=res_cols - 1)
            ),
            torch.zeros_like(res_pos),
        )
        offsets = torch.arange(block_size)
        per_off = res_blocks_ref[:, offsets // res_bs]
        gpu_rows = per_off * res_bs + (offsets % res_bs)[None, :]
        valid_rows = row_ids.view(num_unique, block_size) >= 0
        hids = row_ids[0].view(num_unique, block_size)[:, 0] // block_size
        hit = (per_off > 0) & (hids[:, None] > 0) & valid_rows
        ref_gpu_row_ids = torch.where(hit, gpu_rows, -1).reshape(1, -1).to(torch.int32)
        ref_miss_mask = ((ref_gpu_row_ids < 0) & valid_rows.view(1, -1)).int()

        assert torch.equal(plan.gpu_row_ids, ref_gpu_row_ids)
        assert torch.equal(plan.miss_mask, ref_miss_mask)






