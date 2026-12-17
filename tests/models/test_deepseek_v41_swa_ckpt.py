# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for DeepSeek-V4.1 Prefill SWA Window Checkpoint Cache."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from vllm.config import (
    CacheConfig,
    KVTransferConfig,
    ObservabilityConfig,
    ParallelConfig,
    SchedulerConfig,
    VllmConfig,
)
from vllm.models.common import dsv41_handoff, dsv41_swa_ckpt
from vllm.sampling_params import SamplingParams
from vllm.utils.hashing import sha256
from vllm.v1.core.kv_cache_utils import BlockHash, get_request_block_hasher, init_none_hash
from vllm.v1.core.sched.scheduler import Scheduler
from vllm.v1.core.single_type_kv_cache_manager import register_all_kvcache_specs
from vllm.v1.kv_cache_interface import (
    KVCacheConfig,
    KVCacheGroupSpec,
    MLAAttentionSpec,
    SlidingWindowMLASpec,
)
from vllm.v1.outputs import ModelRunnerOutput
from vllm.v1.request import Request, RequestStatus
from vllm.v1.structured_output import StructuredOutputManager

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


# ---------------------------------------------------------------------------
# 1. Config & Rewind Math
# ---------------------------------------------------------------------------


def test_resolve_swa_ckpt_num_slots(monkeypatch):
    def _cfg(producer=True, prefix_cache=True, bounded_replay=True):
        return SimpleNamespace(
            is_dsv41_encoder_only_prefill=producer,
            cache_config=SimpleNamespace(
                enable_prefix_caching=prefix_cache,
                swa_bounded_replay=bounded_replay,
            ),
            parallel_config=SimpleNamespace(
                data_parallel_size_local=4, tensor_parallel_size=1
            ),
        )

    monkeypatch.delenv(dsv41_swa_ckpt.SWA_CKPT_SLOTS_ENV, raising=False)
    assert dsv41_swa_ckpt.resolve_swa_ckpt_num_slots(_cfg(producer=False)) == 0
    assert dsv41_swa_ckpt.resolve_swa_ckpt_num_slots(_cfg(prefix_cache=False)) == 0
    assert dsv41_swa_ckpt.resolve_swa_ckpt_num_slots(_cfg(bounded_replay=False)) == 0
    assert dsv41_swa_ckpt.resolve_swa_ckpt_num_slots(_cfg()) > 0

    monkeypatch.setenv(dsv41_swa_ckpt.SWA_CKPT_SLOTS_ENV, "0")
    assert dsv41_swa_ckpt.resolve_swa_ckpt_num_slots(_cfg()) == 0

    monkeypatch.setenv(dsv41_swa_ckpt.SWA_CKPT_SLOTS_ENV, "256")
    assert dsv41_swa_ckpt.resolve_swa_ckpt_num_slots(_cfg()) == 256

    monkeypatch.setenv(dsv41_swa_ckpt.SWA_CKPT_SLOTS_ENV, "-5")
    with pytest.raises(ValueError, match="must be >= 0"):
        dsv41_swa_ckpt.resolve_swa_ckpt_num_slots(_cfg())


@pytest.mark.parametrize(
    ("hit", "prompt_len", "expected_rewind"),
    [
        (256, 256 + 1500, 0),  # N_P >= 128 -> 0 replay
        (256, 256 + 128, 0),  # exact boundary N_P == 128 -> 0 replay
        (256, 256 + 127, 2),  # need=1 -> round up to even=2
        (256, 256 + 126, 2),  # need=2 -> 2
        (256, 256 + 51, 78),  # need=77 -> round up to even=78
        (256, 256 + 50, 78),  # need=78 -> 78
        (256, 256 + 2, 126),  # need=126 -> 126
        (256, 256 + 1, 128),  # need=127 -> round up to even=128
        (128, 128 + 128, 0),  # hit == window, N_P == 128 -> 0 replay
        (128, 128 + 64, 64),  # hit == window, N_P == 64 -> 64
        (256, 256, 128),  # remaining == 0 -> full window
    ],
)
def test_compute_swa_ckpt_rewind(hit, prompt_len, expected_rewind):
    r = dsv41_swa_ckpt.compute_swa_ckpt_rewind(128, hit, prompt_len)
    assert r == expected_rewind
    # Hit minus rewind must always be even for CR=2 compressor alignment.
    assert (hit - r) % 2 == 0
    if prompt_len > hit:
        # Total computed tokens must cover the full 128-row handoff window.
        assert (prompt_len - (hit - r)) >= 128


# ---------------------------------------------------------------------------
# 2. SWACheckpointIndex LRU / Pins / Eviction Fence / Clear
# ---------------------------------------------------------------------------


def test_swa_ckpt_index_lru_pins_and_fence():
    idx = dsv41_swa_ckpt.SWACheckpointIndex(capacity=2)
    h1, h2, h3 = BlockHash(b"h1"), BlockHash(b"h2"), BlockHash(b"h3")

    s1 = idx.allocate_for_save(h1, step_seq=1)
    s2 = idx.allocate_for_save(h2, step_seq=1)
    assert {s1, s2} == {0, 1}
    assert idx.saves == 2
    # Duplicate save returns None and refreshes LRU.
    assert idx.allocate_for_save(h1, step_seq=2) is None
    assert idx.saves == 2

    # Within 2-step fence (step_seq=3, last_step=1 -> diff=2 <= 2): cannot evict.
    assert idx.allocate_for_save(h3, step_seq=3) is None

    # Past 2-step fence (step_seq=4): h2 is oldest LRU (h1 was touched at step 2).
    # Pin h2 first -> cannot evict h2, so evicts h1 instead.
    pinned = idx.acquire_for_load(h2, step_seq=2)
    assert pinned == s2
    s3 = idx.allocate_for_save(h3, step_seq=4)
    assert s3 == s1
    assert idx.evictions == 1
    assert not idx.contains(h1)
    assert idx.contains(h2)
    assert idx.contains(h3)

    # Clear while h2 is still pinned: detaches hashes; pinned slot returns to
    # free pool only when its pin is released.
    idx.clear()
    assert len(idx) == 0
    idx.release_load_pin(s2)
    # After fence passes, both slots are reusable.
    assert idx.allocate_for_save(h1, step_seq=10) is not None
    assert idx.allocate_for_save(h2, step_seq=10) is not None


# ---------------------------------------------------------------------------
# 3. SWACheckpointPool Pack / Unpack Bit-Exactness (Multi-Group BLHNC)
# ---------------------------------------------------------------------------


def test_swa_ckpt_pool_pack_unpack_bit_exact():
    num_layers = 20
    num_groups = 5  # 4 layers per BLHNC group
    swa_block_tokens = 32
    window = 128
    num_blocks = window // swa_block_tokens  # 4
    num_phys_blocks = 32
    bytes_per_token = 64  # compact test width (divisible by 4)

    # Create 20 independent SWA layer caches mimicking 5 BLHNC groups.
    layers = []
    swa_groups = []
    for lid in range(num_layers):
        cache = torch.zeros(
            (num_phys_blocks, swa_block_tokens, bytes_per_token), dtype=torch.uint8
        )
        swa_layer = SimpleNamespace(
            kv_cache=cache,
            block_size=swa_block_tokens,
            prefix=f"layers.{lid}.attn.swa_cache",
        )
        attn = SimpleNamespace(swa_cache_layer=swa_layer, compressor=None)
        layers.append(SimpleNamespace(attn=attn))
        swa_groups.append(lid % num_groups)

    model = SimpleNamespace(
        start_layer=0,
        layers=layers,
        config=SimpleNamespace(sliding_window=window, hidden_size=64),
        hc_mult=4,
    )
    layout = dsv41_handoff.build_layout(model, boundary=num_layers)
    assert layout is not None
    pool = dsv41_swa_ckpt.SWACheckpointPool(
        layout, num_slots=4, device=torch.device("cpu")
    )

    # Build 5 group block tables for 2 batch requests.
    # Req 0 (batch_idx=0) has source blocks at logical [4..7] (first_block=4).
    # Req 1 (batch_idx=1) has destination blocks at logical [4..7].
    tables = tuple(torch.zeros((2, 12), dtype=torch.int32) for _ in range(num_groups))
    for g in range(num_groups):
        tables[g][0, 4:8] = torch.tensor([1 + g, 6 + g, 11 + g, 16 + g], dtype=torch.int32)
        tables[g][1, 4:8] = torch.tensor([21 + g, 22 + g, 23 + g, 24 + g], dtype=torch.int32)

    # Fill Req 0's 4 SWA blocks across all 20 layers with deterministic unique bytes.
    expected = {}
    gen = torch.Generator().manual_seed(42)
    for lid in range(num_layers):
        g = swa_groups[lid]
        src_ids = tables[g][0, 4:8].long()
        data = torch.randint(
            1, 255, (num_blocks, swa_block_tokens, bytes_per_token),
            dtype=torch.uint8, generator=gen,
        )
        layers[lid].attn.swa_cache_layer.kv_cache.index_copy_(0, src_ids, data)
        expected[lid] = data.clone()

    # Save Req 0 -> slot 2.
    pool.save_from_tables(
        slot_id=2,
        model=model,
        boundary=num_layers,
        tables=tables,
        batch_index=0,
        first_block=4,
        swa_groups=swa_groups,
    )

    # Clobber Req 0 blocks to prove load comes solely from host_buffer[2].
    for lid in range(num_layers):
        g = swa_groups[lid]
        src_ids = tables[g][0, 4:8].long()
        layers[lid].attn.swa_cache_layer.kv_cache.index_fill_(0, src_ids, 0)

    # Load slot 2 -> Req 1.
    pool.load_into_tables(
        slot_id=2,
        model=model,
        boundary=num_layers,
        tables=tables,
        batch_index=1,
        first_block=4,
        swa_groups=swa_groups,
    )

    # Assert bit-exact equality on all 20 layers x 4 blocks and block 0 untouched.
    for lid in range(num_layers):
        g = swa_groups[lid]
        dst_ids = tables[g][1, 4:8].long()
        got = layers[lid].attn.swa_cache_layer.kv_cache.index_select(0, dst_ids)
        assert torch.equal(got, expected[lid]), f"Mismatch on SWA layer {lid}"
        assert int(layers[lid].attn.swa_cache_layer.kv_cache[0].sum()) == 0


# ---------------------------------------------------------------------------
# 4. End-to-End Scheduler Integration Tests (Encoder-Only Prefill + SWA Replay)
# ---------------------------------------------------------------------------


def _create_dsv41_prefill_scheduler(
    monkeypatch,
    *,
    swa_ckpt_slots: int = 16,
    max_num_batched_tokens: int = 2048,
    num_blocks: int = 256,
    mock_connector=None,
) -> Scheduler:
    monkeypatch.setenv(dsv41_swa_ckpt.SWA_CKPT_SLOTS_ENV, str(swa_ckpt_slots))
    monkeypatch.setenv(dsv41_handoff.HANDOFF_SLOTS_ENV, "32")

    init_none_hash(sha256)
    model_config = SimpleNamespace(
        model="deepseek-v4.1-mock",
        uses_mrope=False,
        is_encoder_decoder=False,
        is_multimodal_model=False,
        supports_multimodal_inputs=False,
        max_model_len=8192,
        runner_type="generate",
        is_diffusion=False,
        is_hybrid=False,
        skip_tokenizer_init=True,
        enable_prompt_embeds=False,
        has_noops=False,
        pooler_config=None,
        return_sampling_mask=False,
        get_vocab_size=lambda: 32000,
    )
    cache_config = CacheConfig(
        block_size=64,
        gpu_memory_utilization=0.9,
        cache_dtype="auto",
        enable_prefix_caching=True,
        prefix_caching_hash_algo="sha256",
        swa_bounded_replay=True,
    )
    cache_config.num_gpu_blocks = num_blocks
    scheduler_config = SchedulerConfig(
        max_num_batched_tokens=max_num_batched_tokens,
        max_num_seqs=16,
        max_model_len=8192,
        enable_chunked_prefill=True,
        is_encoder_decoder=False,
        watermark=0.0,
    )
    parallel_config = ParallelConfig(tensor_parallel_size=1, pipeline_parallel_size=1)
    kv_transfer_config = None
    if mock_connector is not None:
        kv_transfer_config = KVTransferConfig(
            kv_connector="NixlConnector", kv_role="kv_producer"
        )
    vllm_config = SimpleNamespace(
        model_config=model_config,
        cache_config=cache_config,
        scheduler_config=scheduler_config,
        parallel_config=parallel_config,
        kv_transfer_config=kv_transfer_config,
        kv_events_config=None,
        ec_transfer_config=None,
        ec_manager_config=SimpleNamespace(get_encoder_cache_manager_obj=lambda: None),
        lora_config=None,
        speculative_config=None,
        compilation_config=SimpleNamespace(
            cudagraph_mode=None, cudagraph_decoder_replay=False
        ),
        observability_config=ObservabilityConfig(),
        structured_outputs_config=SimpleNamespace(enable_in_reasoning=False),
        aux_output_config=SimpleNamespace(
            enabled=False, enable_return_routed_experts=False
        ),
        watermark_config=None,
        is_mm_encoder_only=False,
        is_dsv41_encoder_only_prefill=True,
        is_dsv41_handoff_consumer=False,
        max_concurrent_batches=1,
        max_in_flight_tokens=0,
        num_speculative_tokens=0,
        num_lookahead_tokens=0,
        num_prefill_lookahead_tokens=0,
        num_hash_lookahead_tokens=0,
    )
    register_all_kvcache_specs(vllm_config)
    if mock_connector is not None:
        monkeypatch.setattr(
            "vllm.v1.core.sched.scheduler.KVConnectorFactory.create_connector",
            lambda config, role, kv_cache_config=None: mock_connector,
        )

    main_spec = MLAAttentionSpec(
        block_size=64,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float16,
        cache_dtype_str="auto",
    )
    swa_spec = SlidingWindowMLASpec(
        block_size=32,
        num_kv_heads=1,
        head_size=576,
        dtype=torch.float16,
        sliding_window=128,
        bounded_replay=True,
    )
    kv_cache_config = KVCacheConfig(
        num_blocks=num_blocks,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(["layers.2.attn"], main_spec),
            KVCacheGroupSpec(["layers.0.attn.swa_cache"], swa_spec),
        ],
    )
    structured_output_manager = StructuredOutputManager(vllm_config)
    return Scheduler(
        vllm_config=vllm_config,
        kv_cache_config=kv_cache_config,
        structured_output_manager=structured_output_manager,
        block_size=64,
    )


def _make_req(req_id: str, token_ids: list[int], block_size: int = 64) -> Request:
    block_hasher = get_request_block_hasher(block_size, sha256)
    req = Request(
        request_id=req_id,
        prompt_token_ids=list(token_ids),
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        block_hasher=block_hasher,
    )
    req.kv_transfer_params = {"do_remote_decode": True, "cache_only": True}
    return req


def _step_cache_only(scheduler: Scheduler, output) -> None:
    req_ids = list(output.num_scheduled_tokens.keys())
    mro = ModelRunnerOutput(
        req_ids=req_ids,
        sampled_token_ids=[[] for _ in req_ids],
        logprobs=None,
        prompt_logprobs_dict={},
        pooler_output=[None for _ in req_ids],
    )
    scheduler.update_from_output(output, mro)


def test_scheduler_multiturn_zero_replay_and_short_partial_rewind(monkeypatch):
    """Turn 1 saves prompt-end SWA checkpoint at P=256.
    Turn 2 (N_P=144 >= 128) hits with ZERO replay.
    Turn 2b (N_P=50 < 128) hits with even partial rewind R=78 (saving 50 tokens)."""
    sched = _create_dsv41_prefill_scheduler(monkeypatch, swa_ckpt_slots=16)
    assert sched._dsv41_swa_ckpt is not None

    base = list(range(100, 400))  # 300 tokens -> P_end_aligned = 256
    r1 = _make_req("r1", base)
    sched.add_request(r1)
    out1 = sched.schedule()
    assert out1.num_scheduled_tokens["r1"] == 300
    assert out1.dsv41_swa_ckpt_loads is None
    assert out1.dsv41_swa_ckpt_saves is not None
    assert [(r, s, b) for r, s, b, _ in out1.dsv41_swa_ckpt_saves] == [
        ("r1", 0, 4)
    ]  # (256 - 128) // 32 == 4
    _step_cache_only(sched, out1)
    assert r1.status == RequestStatus.FINISHED_STOPPED

    # Turn 2: 400 tokens (hit=256, N_P=144 >= 128) -> 0 replay!
    turn2 = base + list(range(1000, 1100))
    r2 = _make_req("r2", turn2)
    sched.add_request(r2)
    out2 = sched.schedule()
    assert out2.num_scheduled_tokens["r2"] == 144  # 400 - 256, ZERO replay!
    assert out2.scheduled_new_reqs[0].num_computed_tokens == 256
    assert out2.scheduled_new_reqs[0].replay_start == 128  # P - 128
    assert out2.scheduled_new_reqs[0].dsv41_swa_ckpt_loaded is True
    assert out2.dsv41_swa_ckpt_loads == [("r2", 0, 4)]
    # Prompt end 384 != 256 -> saves new checkpoint at slot 1, first_blk = (384-128)//32 = 8.
    assert out2.dsv41_swa_ckpt_saves is not None
    assert [(r, s, b) for r, s, b, _ in out2.dsv41_swa_ckpt_saves] == [("r2", 1, 8)]
    assert sched._dsv41_swa_ckpt.hits == 1
    assert sched._dsv41_swa_ckpt.tokens_saved == 128
    _step_cache_only(sched, out2)

    # Turn 2b: 306 tokens (hit=256, N_P=50 < 128) -> even partial rewind R=78!
    turn2b = base[:256] + list(range(2000, 2050))
    r2b = _make_req("r2b", turn2b)
    sched.add_request(r2b)
    out2b = sched.schedule()
    assert out2b.scheduled_new_reqs[0].num_computed_tokens == 256 - 78  # 178 (even!)
    assert out2b.num_scheduled_tokens["r2b"] == 128  # 78 + 50, saved 50 vs 178!
    assert out2b.scheduled_new_reqs[0].replay_start == 128  # P - 128 (NOT 178!)
    assert out2b.scheduled_new_reqs[0].dsv41_swa_ckpt_loaded is True
    assert out2b.dsv41_swa_ckpt_loads == [("r2b", 0, 4)]
    # P_end_aligned == 256 == hit_pos -> no redundant re-save.
    assert out2b.dsv41_swa_ckpt_saves is None
    assert sched._dsv41_swa_ckpt.hits == 2
    assert sched._dsv41_swa_ckpt.tokens_saved == 128 + 50
    _step_cache_only(sched, out2b)


def test_scheduler_shared_prefix_junction_pinning(monkeypatch):
    """Trigger 2: Req 2 misses SWA ckpt at shared-prefix junction P=256, falls
    back to 128-token replay, and pins junction 256 so Req 3 hits with 0 replay."""
    sched = _create_dsv41_prefill_scheduler(monkeypatch, swa_ckpt_slots=16)

    shared = list(range(1, 257))  # 256 tokens
    r1 = _make_req("r1", shared + list(range(1000, 1144)))  # 400 tokens -> saves 384 only
    sched.add_request(r1)
    out1 = sched.schedule()
    assert out1.dsv41_swa_ckpt_saves is not None
    assert [(r, s, b) for r, s, b, _ in out1.dsv41_swa_ckpt_saves] == [
        ("r1", 0, 8)
    ]  # 384 only
    _step_cache_only(sched, out1)

    # Req 2 shares 256 tokens, diverges -> Main-KV hits 256, SWA ckpt misses 256.
    r2 = _make_req("r2", shared + list(range(2000, 2144)))  # 400 tokens
    sched.add_request(r2)
    out2 = sched.schedule()
    assert out2.scheduled_new_reqs[0].num_computed_tokens == 128  # 256 - 128 replay
    assert out2.num_scheduled_tokens["r2"] == 272  # 128 + 144
    assert out2.scheduled_new_reqs[0].dsv41_swa_ckpt_loaded is False
    assert out2.dsv41_swa_ckpt_loads is None
    # Pins BOTH junction 256 (first_blk=4) AND prompt-end 384 (first_blk=8)!
    assert out2.dsv41_swa_ckpt_saves is not None
    saved_first_blks = sorted(b for _, _, b, _ in out2.dsv41_swa_ckpt_saves)
    assert saved_first_blks == [4, 8]
    _step_cache_only(sched, out2)

    # Req 3 shares same 256 tokens -> SWA ckpt HITS junction 256 -> ZERO replay!
    r3 = _make_req("r3", shared + list(range(3000, 3144)))  # 400 tokens
    sched.add_request(r3)
    out3 = sched.schedule()
    assert out3.scheduled_new_reqs[0].num_computed_tokens == 256
    assert out3.num_scheduled_tokens["r3"] == 144  # ZERO replay!
    assert out3.scheduled_new_reqs[0].dsv41_swa_ckpt_loaded is True
    assert out3.dsv41_swa_ckpt_loads is not None
    assert out3.dsv41_swa_ckpt_loads[0][2] == 4
    _step_cache_only(sched, out3)


def test_scheduler_disabled_via_env_and_reset_prefix_cache(monkeypatch):
    # Disabled with slots=0 -> exact legacy 128-token replay.
    sched_off = _create_dsv41_prefill_scheduler(monkeypatch, swa_ckpt_slots=0)
    assert sched_off._dsv41_swa_ckpt is None
    base = list(range(100, 400))
    r1 = _make_req("r1", base)
    sched_off.add_request(r1)
    out1 = sched_off.schedule()
    assert out1.dsv41_swa_ckpt_loads is None
    assert out1.dsv41_swa_ckpt_saves is None
    _step_cache_only(sched_off, out1)

    r2 = _make_req("r2", base + list(range(1000, 1100)))
    sched_off.add_request(r2)
    out2 = sched_off.schedule()
    assert out2.scheduled_new_reqs[0].num_computed_tokens == 128
    assert out2.num_scheduled_tokens["r2"] == 272

    # Enabled + reset_prefix_cache clears SWA checkpoint index.
    sched_on = _create_dsv41_prefill_scheduler(monkeypatch, swa_ckpt_slots=8)
    r3 = _make_req("r3", base)
    sched_on.add_request(r3)
    out3 = sched_on.schedule()
    _step_cache_only(sched_on, out3)
    assert len(sched_on._dsv41_swa_ckpt) == 1
    assert sched_on.reset_prefix_cache()
    assert len(sched_on._dsv41_swa_ckpt) == 0


def test_scheduler_async_remote_kv_hit_pins_and_loads_swa_ckpt(monkeypatch):
    """Simulates CPU OffloadingConnector async KV load returning hit=256:
    slot stays pinned across waiting steps until admission emits the load."""
    from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA

    class _FakeHMAConnector(SupportsHMA):
        def __init__(self) -> None:
            self.matched = (0, False)
            self.requires_kv_delivery = False
            self.supports_divergent_local_hybrid_hits = False

        def bind_kv_cache_manager(self, kv_cache_manager):
            pass

        def on_new_request(self, request):
            pass

        def may_load_async(self, request):
            return self.matched[1]

        def get_num_new_matched_tokens(self, request, num_computed_tokens):
            return self.matched

        def get_external_cache_hit_sources(self):
            return None

        def update_state_after_alloc(self, request, blocks, num_external_tokens):
            pass

        def get_loaded_kv_cache_group_ids(self, request):
            return (0,)  # Main-KV only, no SWA

        def build_connector_meta(self, scheduler_output):
            return None

        def update_connector_output(self, connector_output):
            pass

        def request_finished_all_groups(self, request, block_ids):
            return (False, None)

        def has_pending_push_work(self):
            return False

        def has_pending_block_frees(self):
            return False

        def get_kv_connector_stats(self):
            return None

        def take_events(self):
            return []

    connector = _FakeHMAConnector()

    # Turn 1: no external hit -> saves prompt-end checkpoint at 256.
    connector.matched = (0, False)
    sched = _create_dsv41_prefill_scheduler(
        monkeypatch, swa_ckpt_slots=16, mock_connector=connector
    )
    base = list(range(100, 400))  # 300 tokens -> saves 256 at slot 0
    r1 = _make_req("r1", base)
    sched.add_request(r1)
    out1 = sched.schedule()
    assert out1.dsv41_swa_ckpt_saves is not None
    assert [(r, s, b) for r, s, b, _ in out1.dsv41_swa_ckpt_saves] == [("r1", 0, 4)]
    _step_cache_only(sched, out1)

    # Evict GPU prefix cache (simulating CPU offload hit with cold GPU cache)
    # while keeping our SWA checkpoint cache populated!
    assert sched.kv_cache_manager.reset_prefix_cache()
    assert len(sched._dsv41_swa_ckpt) == 1

    # Turn 2: CPU Offload reports async external hit of 256 tokens.
    connector.matched = (256, True)
    r2 = _make_req("r2", base + list(range(1000, 1100)))  # 400 tokens
    sched.add_request(r2)
    out_start = sched.schedule()
    assert r2.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert "r2" not in out_start.num_scheduled_tokens

    # Mark async CPU offload complete -> _update_waiting_for_remote_kv pins slot 0!
    sched.finished_recving_kv_req_ids.add("r2")
    out_admit = sched.schedule()
    assert out_admit.scheduled_new_reqs[0].num_computed_tokens == 256  # ZERO replay!
    assert out_admit.num_scheduled_tokens["r2"] == 144
    assert out_admit.scheduled_new_reqs[0].replay_start == 128
    assert out_admit.scheduled_new_reqs[0].dsv41_swa_ckpt_loaded is True
    assert out_admit.dsv41_swa_ckpt_loads == [("r2", 0, 4)]
    assert sched._dsv41_swa_ckpt._slot_pins[0] == 0
    _step_cache_only(sched, out_admit)


def test_scheduler_chunked_prefill_and_abort_releases_pins(monkeypatch):
    """Multi-chunk prefill emits the prompt-end SWA checkpoint save ONLY on the
    chunk crossing P_end_aligned, and aborting a waiting request with a pinned
    SWA checkpoint load releases its pin cleanly with zero slot leaks."""
    # 1. Chunked prefill: prompt=400 (P_end_aligned=384), chunk budget=160.
    #    Chunks: [0..160), [160..320), [320..400). Save fires ONLY on chunk 3!
    sched = _create_dsv41_prefill_scheduler(
        monkeypatch, swa_ckpt_slots=4, max_num_batched_tokens=160
    )
    prompt = list(range(10, 410))  # 400 tokens -> aligned=384 -> first_block=8
    r1 = _make_req("r1", prompt)
    sched.add_request(r1)

    c1 = sched.schedule()
    assert c1.num_scheduled_tokens["r1"] == 160
    assert c1.dsv41_swa_ckpt_saves is None
    _step_cache_only(sched, c1)

    c2 = sched.schedule()
    assert c2.num_scheduled_tokens["r1"] == 160
    assert c2.dsv41_swa_ckpt_saves is None
    _step_cache_only(sched, c2)

    c3 = sched.schedule()
    assert c3.num_scheduled_tokens["r1"] == 80
    assert c3.dsv41_swa_ckpt_saves is not None
    assert [(r, s, b) for r, s, b, _ in c3.dsv41_swa_ckpt_saves] == [
        ("r1", 0, 8)
    ]  # (384 - 128) // 32 == 8
    _step_cache_only(sched, c3)

    # 2. Follow-up request hits the checkpoint saved at 384 with 0 replay!
    r2 = _make_req("r2", prompt + list(range(1000, 1140)))  # 540 tokens (N_P=156 >= 128)
    sched.add_request(r2)
    c4 = sched.schedule()
    assert c4.scheduled_new_reqs[0].num_computed_tokens == 384
    assert c4.scheduled_new_reqs[0].replay_start == 256
    assert c4.scheduled_new_reqs[0].dsv41_swa_ckpt_loaded is True
    assert c4.dsv41_swa_ckpt_loads == [("r2", 0, 8)]
    _step_cache_only(sched, c4)

    # 3. Abort a request holding a pending SWA load pin -> pin must return to 0.
    r3 = _make_req("r3", prompt + list(range(2000, 2140)))
    sched.add_request(r3)
    block_hash = r3.block_hashes[5]  # 6th block -> pos 384
    slot = sched._dsv41_swa_ckpt.acquire_for_load(block_hash, sched.sched_step_seq)
    assert slot == 0
    assert sched._dsv41_swa_ckpt._slot_pins[0] == 1
    r3.dsv41_swa_ckpt_load = (slot, 8)
    sched.finish_requests(["r3"], RequestStatus.FINISHED_ABORTED)
    assert sched._dsv41_swa_ckpt._slot_pins[0] == 0
    assert r3.dsv41_swa_ckpt_load is None


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_swa_ckpt_pool_cuda_triton_pack_unpack_and_slot_padding(monkeypatch):
    """Verifies the single-launch Triton pack/unpack kernels on GPU (bit-exact
    across 20 SWA layers x 6 BLHNC groups with compact 528 B/tok layout) and
    verifies DeepseekV41ModelState pads SWA slots during partial replay."""
    import numpy as np

    from vllm.config import CUDAGraphMode
    from vllm.models.deepseek_v41.nvidia.model_state import DeepseekV41ModelState
    from vllm.v1.attention.backends.utils import PAD_SLOT_ID
    from vllm.v1.core.sched.output import NewRequestData
    from vllm.v1.worker.gpu.input_batch import InputBatch, InputBuffers
    from vllm.v1.worker.gpu.model_states.default import DefaultModelState

    device = torch.device("cuda")
    num_layers = 20
    num_groups = 6  # SM90 nvfp4_ds_mla [4,4,4,3,3,3]-style multi-group split
    swa_block_tokens = 32
    window = 128
    num_blocks = 4
    bytes_per_token = 528  # exact compact nvfp4_ds_mla SWA width
    num_phys_blocks = 40

    layers = []
    swa_groups = []
    for lid in range(num_layers):
        cache = torch.zeros(
            (num_phys_blocks, swa_block_tokens, bytes_per_token),
            dtype=torch.uint8,
            device=device,
        )
        swa_layer = SimpleNamespace(
            kv_cache=cache,
            block_size=swa_block_tokens,
            prefix=f"layers.{lid}.attn.swa_cache",
        )
        layers.append(SimpleNamespace(attn=SimpleNamespace(swa_cache_layer=swa_layer, compressor=None)))
        swa_groups.append(lid % num_groups)

    model = SimpleNamespace(
        start_layer=0,
        layers=layers,
        config=SimpleNamespace(sliding_window=window, hidden_size=5120),
        hc_mult=4,
    )
    layout = dsv41_handoff.build_layout(model, boundary=num_layers)
    assert layout is not None
    assert layout.swa_block_bytes == swa_block_tokens * bytes_per_token  # 16,896 B

    pool = dsv41_swa_ckpt.SWACheckpointPool(layout, num_slots=4, device=device)
    tables = tuple(
        torch.zeros((2, 12), dtype=torch.int32, device=device)
        for _ in range(num_groups)
    )
    for g in range(num_groups):
        tables[g][0, 4:8] = torch.tensor([1 + g, 7 + g, 13 + g, 19 + g], dtype=torch.int32, device=device)
        tables[g][1, 4:8] = torch.tensor([25 + g, 26 + g, 27 + g, 28 + g], dtype=torch.int32, device=device)

    expected = {}
    for lid in range(num_layers):
        g = swa_groups[lid]
        src_ids = tables[g][0, 4:8].long()
        data = torch.randint(
            1, 255, (num_blocks, swa_block_tokens, bytes_per_token),
            dtype=torch.uint8, device=device,
        )
        layers[lid].attn.swa_cache_layer.kv_cache.index_copy_(0, src_ids, data)
        expected[lid] = data.clone()

    # Pack via Triton kernel + async D2H.
    pool.save_from_tables(
        slot_id=1, model=model, boundary=num_layers,
        tables=tables, batch_index=0, first_block=4, swa_groups=swa_groups,
    )
    # Zero source blocks, then unpack via async H2D + Triton kernel into req 1.
    for lid in range(num_layers):
        g = swa_groups[lid]
        src_ids = tables[g][0, 4:8].long()
        layers[lid].attn.swa_cache_layer.kv_cache.index_fill_(0, src_ids, 0)

    pool.load_into_tables(
        slot_id=1, model=model, boundary=num_layers,
        tables=tables, batch_index=1, first_block=4, swa_groups=swa_groups,
    )
    torch.cuda.synchronize()

    for lid in range(num_layers):
        g = swa_groups[lid]
        dst_ids = tables[g][1, 4:8].long()
        got = layers[lid].attn.swa_cache_layer.kv_cache.index_select(0, dst_ids)
        assert torch.equal(got, expected[lid]), f"CUDA Triton mismatch on layer {lid}"
        assert int(layers[lid].attn.swa_cache_layer.kv_cache[0].sum()) == 0

    # Verify DeepseekV41ModelState pads SWA slots on [replay_start, replay_start+window)
    # ONLY for requests with dsv41_swa_ckpt_loaded=True, leaving pos >= P intact.
    monkeypatch.setenv(dsv41_swa_ckpt.SWA_CKPT_SLOTS_ENV, "4")
    cfg = MagicMock()
    cfg.is_dsv41_encoder_only_prefill = True
    cfg.is_dsv41_handoff_consumer = False
    cfg.cache_config.enable_prefix_caching = True
    cfg.cache_config.swa_bounded_replay = True
    cfg.model_config.enable_prompt_embeds = False
    cfg.model_config.uses_mrope = False
    cfg.model_config.is_multimodal_model = False
    cfg.parallel_config.prefill_context_parallel_size = 1
    cfg.scheduler_config.max_num_seqs = 8
    cfg.scheduler_config.max_num_batched_tokens = 256
    cfg.compilation_config.cudagraph_mode = CUDAGraphMode.NONE

    seen: dict = {}
    def _fake_prepare_attn(self, input_batch, cg_mode, bt, sm, *a, **kw):
        seen["slot_mappings"] = sm.clone()
        return {}

    monkeypatch.setattr(DefaultModelState, "prepare_attn", _fake_prepare_attn)
    state = DeepseekV41ModelState(
        cfg, SimpleNamespace(token_lookback_depth=0, encoder_only_boundary_layer=20, start_layer=0, layers=[]), None, device
    )
    # Disable lazy pool creation inside prepare_attn (dummy model has no caches).
    state._swa_ckpt_num_slots = 0

    # Req 0: swa_ckpt_loaded=True, hit P=256, replay_start=128, partial rewind R=78 -> pos [178..305]
    # Req 1: swa_ckpt_loaded=False (miss), hit P=256, replay_start=128 -> pos [128..305]
    def _nrd(rid, loaded):
        return NewRequestData(
            req_id=rid, prompt_token_ids=[1] * 306, mm_features=[],
            sampling_params=None, pooling_params=None, block_ids=([], []),
            num_computed_tokens=178 if loaded else 128, lora_request=None,
            prefill_token_ids=[1] * 306, replay_start=128,
            dsv41_swa_ckpt_loaded=loaded,
        )

    state.add_request(0, _nrd("r0", True))
    state.add_request(1, _nrd("r1", False))

    q_lens = [128, 178]
    seq_lens = [306, 306]
    from dataclasses import replace
    batch = replace(
        InputBatch.make_dummy(2, sum(q_lens), InputBuffers(8, 512, device)),
        query_start_loc=torch.tensor([0, 128, 306], dtype=torch.int32, device=device),
        idx_mapping_np=np.array([0, 1], dtype=np.intp),
        is_prefilling_np=np.array([True, True], dtype=np.bool_),
        has_prefill=True,
        positions=torch.cat([torch.arange(178, 306), torch.arange(128, 306)]).to(device),
    )
    kv_cfg = SimpleNamespace(
        kv_cache_groups=[
            SimpleNamespace(kv_cache_spec=SimpleNamespace(prefix_cacheable=True, prefix_replay_tokens=0)),
            SimpleNamespace(kv_cache_spec=SimpleNamespace(prefix_cacheable=False, prefix_replay_tokens=128)),
        ]
    )
    slot_mappings = torch.arange(2 * sum(q_lens), dtype=torch.int64, device=device).view(2, -1)
    state.prepare_attn(batch, CUDAGraphMode.NONE, (), slot_mappings, [], kv_cfg)
    sm = seen["slot_mappings"]

    # Req 0 (tokens 0..127, pos 178..305):
    #   [178..255] (first 78 tokens): BOTH group 0 (Main-KV) AND group 1 (SWA) padded!
    #   [256..305] (last 50 tokens): NEITHER padded!
    assert (sm[0, :78] == PAD_SLOT_ID).all()
    assert (sm[1, :78] == PAD_SLOT_ID).all()
    assert (sm[0, 78:128] != PAD_SLOT_ID).all()
    assert (sm[1, 78:128] != PAD_SLOT_ID).all()

    # Req 1 (tokens 128..305, pos 128..305, miss):
    #   [128..255] (first 128 tokens): ONLY group 0 padded; group 1 (SWA) NOT padded!
    #   [256..305] (last 50 tokens): NEITHER padded!
    assert (sm[0, 128:256] == PAD_SLOT_ID).all()
    assert (sm[1, 128:256] != PAD_SLOT_ID).all()
    assert (sm[0, 256:306] != PAD_SLOT_ID).all()
    assert (sm[1, 256:306] != PAD_SLOT_ID).all()


# ---------------------------------------------------------------------------
# 5. Dynamic Slab Pool, Multi-Turn Demotion & KV-Eviction Invalidation
# ---------------------------------------------------------------------------


def test_swa_ckpt_dynamic_slabs_lazy_growth_and_release():
    """SWACheckpointPool starts at 0 B and allocates slabs lazily on demand."""
    num_layers = 4
    swa_block_tokens = 32
    window = 128
    num_blocks = window // swa_block_tokens
    bytes_per_token = 64

    layers = []
    for lid in range(num_layers):
        cache = torch.zeros((16, swa_block_tokens, bytes_per_token), dtype=torch.uint8)
        swa_layer = SimpleNamespace(
            kv_cache=cache,
            block_size=swa_block_tokens,
            prefix=f"layers.{lid}.attn.swa_cache",
        )
        layers.append(
            SimpleNamespace(attn=SimpleNamespace(swa_cache_layer=swa_layer, compressor=None))
        )
    model = SimpleNamespace(
        start_layer=0,
        layers=layers,
        config=SimpleNamespace(sliding_window=window, hidden_size=64),
        hc_mult=4,
    )
    layout = dsv41_handoff.build_layout(model, boundary=num_layers)
    assert layout is not None

    # Ceiling=5 slots, slab_slots=2 -> slabs sized [2, 2, 1], starting at 0 B!
    pool = dsv41_swa_ckpt.SWACheckpointPool(
        layout, num_slots=5, device=torch.device("cpu"), slab_slots=2
    )
    assert pool.num_allocated_slabs == 0
    assert pool.allocated_slots == 0
    assert pool.allocated_bytes == 0

    tables = (torch.zeros((2, 8), dtype=torch.int32),)
    tables[0][0, 0:4] = torch.tensor([1, 2, 3, 4], dtype=torch.int32)
    tables[0][1, 0:4] = torch.tensor([5, 6, 7, 8], dtype=torch.int32)
    swa_groups = [0] * num_layers

    # Writing slot 0 allocates only slab 0 (2 slots).
    for lid in range(num_layers):
        layers[lid].attn.swa_cache_layer.kv_cache[1:5].fill_(10 + lid)
    pool.save_from_tables(0, model, num_layers, tables, 0, 0, swa_groups)
    assert pool.num_allocated_slabs == 1
    assert pool.allocated_slots == 2

    # Writing slot 4 allocates partial final slab 2 (1 slot), leaving slab 1 unallocated.
    for lid in range(num_layers):
        layers[lid].attn.swa_cache_layer.kv_cache[1:5].fill_(50 + lid)
    pool.save_from_tables(4, model, num_layers, tables, 0, 0, swa_groups)
    assert pool.num_allocated_slabs == 2
    assert pool.allocated_slots == 3  # slab 0 (2) + slab 2 (1)

    # Round-trip slot 0 and slot 4 accurately.
    pool.load_into_tables(0, model, num_layers, tables, 1, 0, swa_groups)
    for lid in range(num_layers):
        assert int(layers[lid].attn.swa_cache_layer.kv_cache[5].min()) == 10 + lid
    pool.load_into_tables(4, model, num_layers, tables, 1, 0, swa_groups)
    for lid in range(num_layers):
        assert int(layers[lid].attn.swa_cache_layer.kv_cache[5].min()) == 50 + lid

    pool.release_slabs()
    assert pool.num_allocated_slabs == 0
    assert pool.allocated_bytes == 0


def test_swa_ckpt_index_lazy_growth_invalidation_and_multiturn_demotion():
    """Index grows slot IDs lazily, reuses invalidated slots before growing,
    demotes single-use parent turns to LRU head, and keeps shared junctions MRU."""
    idx = dsv41_swa_ckpt.SWACheckpointIndex(capacity=3)
    assert idx.allocated_slots == 0

    h_a1, h_a2, h_b1, h_c1, h_shared = (
        BlockHash(b"a1_00000001"),
        BlockHash(b"a2_00000002"),
        BlockHash(b"b1_00000003"),
        BlockHash(b"c1_00000004"),
        BlockHash(b"sh_00000005"),
    )

    # Save session A turn 1 (slot 0) and session B turn 1 (slot 1).
    assert idx.allocate_for_save(h_a1, step_seq=1) == 0
    assert idx.allocate_for_save(h_b1, step_seq=2) == 1
    assert idx.allocated_slots == 2

    # Session A advances to turn 2: hits h_a1 (hit_count=1), saves h_a2 (slot 2),
    # and demotes single-use parent h_a1 to LRU head!
    assert idx.touch_for_sync_load(h_a1, step_seq=5) == 0
    assert idx.allocate_for_save(h_a2, step_seq=5) == 2
    assert idx.demote_if_single_use(h_a1) is True
    assert idx.demotions == 1

    # Now pool is full (3/3). Saving h_c1 must evict demoted h_a1 (slot 0),
    # NOT session B's active h_b1!
    evicted_slot = idx.allocate_for_save(h_c1, step_seq=10)
    assert evicted_slot == 0
    assert not idx.contains(h_a1)
    assert idx.contains(h_b1)
    assert idx.contains(h_a2)
    assert idx.contains(h_c1)

    # Shared junction hit >= 2 times must NOT be demoted.
    idx2 = dsv41_swa_ckpt.SWACheckpointIndex(capacity=3)
    assert idx2.allocate_for_save(h_shared, step_seq=1) == 0
    assert idx2.touch_for_sync_load(h_shared, step_seq=2) == 0
    assert idx2.touch_for_sync_load(h_shared, step_seq=3) == 0
    assert idx2.demote_if_single_use(h_shared) is False

    # Eviction invalidation recycles slot 0 before lazily growing slot 2.
    assert idx2.allocate_for_save(h_b1, step_seq=3) == 1
    assert idx2.allocated_slots == 2
    assert idx2.invalidate(h_shared) is True
    assert idx2.invalidations == 1
    assert not idx2.contains(h_shared)
    # Past fence -> reuses recycled slot 0 without growing slot 2!
    reused = idx2.allocate_for_save(h_c1, step_seq=10)
    assert reused == 0
    assert idx2.allocated_slots == 2


def test_scheduler_swa_ckpt_kv_eviction_invalidation(monkeypatch):
    """BlockRemoved(MEDIUM_GPU) invalidates SWA checkpoint when no L2 offload;
    under L2 offload only BlockRemoved(MEDIUM_CPU) when absent from GPU L1 does."""
    from vllm.distributed.kv_events import MEDIUM_CPU, MEDIUM_GPU, BlockRemoved
    from vllm.v1.core.kv_cache_utils import maybe_convert_block_hash

    sched = _create_dsv41_prefill_scheduler(monkeypatch, swa_ckpt_slots=8)
    base = list(range(100, 400))  # P_end_aligned = 256
    r1 = _make_req("r1", base)
    sched.add_request(r1)
    out1 = sched.schedule()
    _step_cache_only(sched, out1)
    assert len(sched._dsv41_swa_ckpt) == 1
    h256 = r1.block_hashes[3]  # 256 // 64 - 1
    ext_h256 = maybe_convert_block_hash(h256)

    # 1. Pure GPU L1 mode: MEDIUM_GPU BlockRemoved invalidates immediately.
    sched._dsv41_swa_ckpt_has_l2_offload = False
    sched._dsv41_swa_ckpt_handle_kv_events(
        [BlockRemoved(block_hashes=[ext_h256], medium=MEDIUM_GPU, group_idx=0)],
        None,
    )
    assert len(sched._dsv41_swa_ckpt) == 0
    assert sched._dsv41_swa_ckpt.invalidations == 1

    # 2. L2 offload mode: re-save checkpoint, verify MEDIUM_GPU does NOT evict,
    #    MEDIUM_CPU skips while still in GPU L1, and invalidates once GPU L1 drops it.
    sched._dsv41_swa_ckpt_has_l2_offload = True
    slot = sched._dsv41_swa_ckpt.allocate_for_save(h256, step_seq=20)
    assert slot == 0
    sched._dsv41_swa_ckpt_handle_kv_events(
        [BlockRemoved(block_hashes=[ext_h256], medium=MEDIUM_GPU, group_idx=0)],
        None,
    )
    assert sched._dsv41_swa_ckpt.contains(h256)
    # Still in GPU L1 -> MEDIUM_CPU eviction keeps SWA ckpt alive.
    sched._dsv41_swa_ckpt_handle_kv_events(
        None,
        [BlockRemoved(block_hashes=[ext_h256], medium=MEDIUM_CPU, group_idx=0)],
    )
    assert sched._dsv41_swa_ckpt.contains(h256)
    # Clear GPU L1 -> now MEDIUM_CPU eviction invalidates SWA ckpt!
    sched.kv_cache_manager.reset_prefix_cache()
    sched._dsv41_swa_ckpt_handle_kv_events(
        None,
        [BlockRemoved(block_hashes=[ext_h256], medium=MEDIUM_CPU, group_idx=0)],
    )
    assert not sched._dsv41_swa_ckpt.contains(h256)


# ---------------------------------------------------------------------------
# 6. Decode Prefix-Caching Fixes: Handoff Local-Hit Cap & HiSparse KV Events
# ---------------------------------------------------------------------------


def test_decode_handoff_local_hit_cap_preserves_handoff_load():
    """Bug A: Decode handoff consumer caps local prefix hit below actual remote
    tokens so ext_tokens >= 1 always holds for handed-off prompts."""
    sched = object.__new__(Scheduler)
    sched.dsv41_handoff_consumer = True
    sched.num_prefill_lookahead = 1

    def _req(n_tokens, kv_params, skip_ext=False):
        return SimpleNamespace(
            num_prompt_tokens=n_tokens,
            kv_transfer_params=kv_params,
            skip_reading_external_kv=skip_ext,
        )

    handoff_params = {
        "do_remote_prefill": True,
        dsv41_handoff.HANDOFF_SLOT_KEY: 3,
    }
    # Prompt=257 (actual remote=256 = 2*128): cap=255 -> forces local<=128, ext>=128!
    assert sched._dsv41_handoff_local_hit_cap(_req(257, handoff_params)) == 255
    # Prompt=260 (actual remote=259): cap=258 -> local<=256, ext>=3!
    assert sched._dsv41_handoff_local_hit_cap(_req(260, handoff_params)) == 258
    # Prompt=2 (actual remote=1): cap=0 -> local=0, ext=1!
    assert sched._dsv41_handoff_local_hit_cap(_req(2, handoff_params)) == 0
    # Prompt=1: no handoff from P -> None.
    assert sched._dsv41_handoff_local_hit_cap(_req(1, handoff_params)) is None
    # Non-handoff / already pulled / skip_reading_external_kv -> None.
    assert sched._dsv41_handoff_local_hit_cap(_req(257, {"do_remote_prefill": False, dsv41_handoff.HANDOFF_SLOT_KEY: 3})) is None
    assert sched._dsv41_handoff_local_hit_cap(_req(257, {"do_remote_prefill": True})) is None
    assert sched._dsv41_handoff_local_hit_cap(_req(257, handoff_params, skip_ext=True)) is None
    sched.dsv41_handoff_consumer = False
    assert sched._dsv41_handoff_local_hit_cap(_req(257, handoff_params)) is None


def test_hisparse_kv_events_exclude_indexer_group_and_emit_host_only():
    """Bug B: Under HiSparse, KVCacheCoordinator excludes HISPARSE_INDEXER
    (block_size=128) from GPU BlockPool KV events while HISPARSE_SOURCE's
    SharedEventQueueBlockPool emits canonical block_size=64 CPU events."""
    from vllm.distributed.kv_events import MEDIUM_CPU, BlockRemoved, BlockStored
    from vllm.v1.core.block_pool import BlockPool
    from vllm.v1.core.kv_cache_coordinator import get_kv_cache_coordinator
    from vllm.v1.hisparse.block_pool import SharedEventQueueBlockPool
    from vllm.v1.kv_cache_interface import KVCacheGroupRole, SparseCacheRole

    init_none_hash(sha256)
    req = _make_req("r_evt", list(range(1, 257)), block_size=64)  # 4 x 64 = 2 x 128

    # 1. Direct BlockPool + SharedEventQueueBlockPool test.
    gpu_pool = BlockPool(
        num_gpu_blocks=16,
        enable_caching=True,
        hash_block_size=64,
        enable_kv_cache_events=True,
        kv_event_excluded_group_ids=frozenset({1}),
    )
    host_pool = SharedEventQueueBlockPool(
        num_gpu_blocks=16,
        enable_caching=True,
        hash_block_size=64,
        enable_kv_cache_events=True,
        medium=MEDIUM_CPU,
        event_owner=gpu_pool,
    )

    # Cache 2 indexer blocks (group 1, block_size=128) -> cached in pool, 0 events!
    idx_blks = gpu_pool.get_new_blocks(2)
    gpu_pool.cache_full_blocks(req, idx_blks, 0, 2, block_size=128, kv_cache_group_id=1)
    gpu_pool.emit_cached_block_events(req, 2, block_size=128, kv_cache_group_id=1)
    assert gpu_pool.take_events() == []
    # Evicting group 1 blocks also emits 0 BlockRemoved events!
    gpu_pool.free_blocks(idx_blks)
    gpu_pool.get_new_blocks(15)
    assert gpu_pool.take_events() == []

    # Cache 4 host source blocks (group 0, block_size=64) -> emits canonical CPU events!
    host_blks = host_pool.get_new_blocks(4)
    host_pool.cache_full_blocks(req, host_blks, 0, 4, block_size=64, kv_cache_group_id=0)
    evts = gpu_pool.take_events()
    assert len(evts) == 1
    assert isinstance(evts[0], BlockStored)
    assert evts[0].block_size == 64
    assert evts[0].medium == MEDIUM_CPU
    assert evts[0].group_idx == 0
    assert len(evts[0].block_hashes) == 4

    # Evicting host blocks emits canonical BlockRemoved events!
    host_pool.free_blocks(host_blks)
    host_pool.get_new_blocks(15)
    rm_evts = gpu_pool.take_events()
    assert any(
        isinstance(e, BlockRemoved) and e.medium == MEDIUM_CPU and e.group_idx == 0
        for e in rm_evts
    )

    # 2. KVCacheCoordinator auto-excludes HISPARSE_INDEXER when HISPARSE_SOURCE exists.
    src_spec = MLAAttentionSpec(
        block_size=64, num_kv_heads=1, head_size=512, dtype=torch.uint8,
        cache_role=SparseCacheRole.SPARSE,
    )
    idx_spec = MLAAttentionSpec(
        block_size=128, num_kv_heads=1, head_size=132, dtype=torch.uint8,
        cache_role=SparseCacheRole.INDEXER,
    )
    hs_kv_cfg = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[
            KVCacheGroupSpec(
                ["layers.2.attn"], src_spec,
                role=KVCacheGroupRole.HISPARSE_SOURCE, host_resident=True,
            ),
            KVCacheGroupSpec(
                ["layers.2.attn.indexer.k_cache"], idx_spec,
                role=KVCacheGroupRole.HISPARSE_INDEXER,
            ),
        ],
        hisparse_host_num_blocks=64,
    )
    coord = get_kv_cache_coordinator(
        kv_cache_config=hs_kv_cfg,
        max_model_len=1024,
        max_in_flight_tokens=1024,
        use_eagle=False,
        enable_caching=True,
        enable_kv_cache_events=True,
        dcp_world_size=1,
        pcp_world_size=1,
        scheduler_block_size=128,
        hash_block_size=64,
    )
    assert coord.block_pool.kv_event_excluded_group_ids == frozenset({1})

    # Non-HiSparse coordinator leaves excluded groups empty.
    plain_cfg = KVCacheConfig(
        num_blocks=32,
        kv_cache_tensors=[],
        kv_cache_groups=[KVCacheGroupSpec(["layers.2.attn"], src_spec)],
    )
    plain_coord = get_kv_cache_coordinator(
        kv_cache_config=plain_cfg,
        max_model_len=1024,
        max_in_flight_tokens=1024,
        use_eagle=False,
        enable_caching=True,
        enable_kv_cache_events=True,
        dcp_world_size=1,
        pcp_world_size=1,
        scheduler_block_size=64,
        hash_block_size=64,
    )
    assert plain_coord.block_pool.kv_event_excluded_group_ids == frozenset()


# ---------------------------------------------------------------------------
# Generic KVConnectorBase_V1 Sidecar Blob (L2/L3 Offloading & MooncakeStore)
# ---------------------------------------------------------------------------


def _poll_until(poll_fn, expected_reqs: set[str], timeout_s: float = 5.0):
    import time

    done: set[str] = set()
    failed: set[str] = set()
    deadline = time.monotonic() + timeout_s
    while not expected_reqs.issubset(done) and time.monotonic() < deadline:
        d, f = poll_fn()
        done |= d
        failed |= f
        if not expected_reqs.issubset(done):
            time.sleep(0.01)
    assert expected_reqs.issubset(done), f"timed out waiting for {expected_reqs - done}"
    return done, failed


def test_offloading_sidecar_store_fs_and_cpu_roundtrip_and_auto_detect(tmp_path):
    """OffloadingConnector auto-detects TieringOffloadingSpec fs tier (and
    explicit sidecar_disk_dir / sidecar_cpu_bytes), persists 1.29 MiB blobs
    atomically across hash-sharded paths, and handles miss/corrupt/quota."""
    import os
    import time

    from vllm.distributed.kv_transfer.kv_connector.v1.base import SidecarBlobKey
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
        OffloadingSidecarStore,
        resolve_offloading_sidecar_config,
    )

    # 1. Config resolution
    assert resolve_offloading_sidecar_config({"cpu_bytes_to_use": 1 << 30}) == (
        None,
        0,
        0,
        4,
    )
    fs_root = str(tmp_path / "tier_fs")
    d, c, md, th = resolve_offloading_sidecar_config(
        {
            "cpu_bytes_to_use": 1 << 30,
            "secondary_tiers": [{"type": "fs", "root_dir": fs_root}],
        }
    )
    assert d == f"{fs_root}/sidecar_blobs" and c == 0 and md == 0 and th == 4
    assert resolve_offloading_sidecar_config(
        {
            "sidecar_enabled": False,
            "secondary_tiers": [{"type": "fs", "root_dir": fs_root}],
        }
    ) == (None, 0, 0, 0)

    # 2. FS + CPU async save & load round-trip
    disk_dir = str(tmp_path / "sidecar")
    store = OffloadingSidecarStore(
        disk_dir=disk_dir, cpu_bytes=8192, max_disk_bytes=16384, io_threads=2
    )
    try:
        key1 = SidecarBlobKey("dsv41_swa_ckpt", b"\xaa" * 32)
        key2 = SidecarBlobKey("dsv41_swa_ckpt", b"\xbb" * 32)
        key_miss = SidecarBlobKey("dsv41_swa_ckpt", b"\xcc" * 32)
        layout_sig = "dsv41_L20_0-38_B4_N4096"

        src1 = torch.randint(0, 255, (4096,), dtype=torch.uint8)
        assert store.save_async(key1, src1, layout_sig=layout_sig)

        # Wait for save to flush onto disk, then read via a fresh store (cold RAM!)
        blob_path = store._blob_path(key1, layout_sig)
        deadline = time.monotonic() + 5.0
        while not os.path.exists(blob_path) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert os.path.exists(blob_path)

        # Cross-node / post-restart reader sharing the same FS/3FS dir.
        reader = OffloadingSidecarStore(disk_dir=disk_dir, cpu_bytes=0, io_threads=2)
        try:
            dst1 = torch.zeros(4096, dtype=torch.uint8)
            assert reader.start_load_async("r_hit", key1, dst1, layout_sig=layout_sig)
            dst_miss = torch.zeros(4096, dtype=torch.uint8)
            assert reader.start_load_async(
                "r_miss", key_miss, dst_miss, layout_sig=layout_sig
            )
            done, failed = _poll_until(reader.poll_loads, {"r_hit", "r_miss"})
            assert "r_hit" in done and "r_hit" not in failed
            assert "r_miss" in done and "r_miss" in failed
            assert torch.equal(dst1, src1)

            # Truncated / corrupt file must report failure, not silent garbage.
            with open(blob_path, "wb") as f:
                f.write(b"short")
            dst_bad = torch.zeros(4096, dtype=torch.uint8)
            assert reader.start_load_async(
                "r_bad", key1, dst_bad, layout_sig=layout_sig
            )
            done2, failed2 = _poll_until(reader.poll_loads, {"r_bad"})
            assert "r_bad" in done2 and "r_bad" in failed2
        finally:
            reader.shutdown()

        # Verify save of key2 succeeds too.
        src2 = torch.randint(0, 255, (4096,), dtype=torch.uint8)
        assert store.save_async(key2, src2, layout_sig=layout_sig)
    finally:
        store.shutdown()


def test_mooncake_sidecar_store_registered_staging_roundtrip_dedup_and_close():
    """MooncakeSidecarStore registers a pinned staging ring ONCE, verifies all
    buffer addresses lie inside registered regions, dedups saves via
    batch_is_exist, serves cross-worker reads, fast-fails misses, and
    unregisters cleanly on close()."""
    import ctypes
    import time

    from vllm.distributed.kv_transfer.kv_connector.v1.base import SidecarBlobKey
    from vllm.distributed.kv_transfer.kv_connector.v1.mooncake.store.worker import (
        MooncakeSidecarStore,
    )

    class _FakeReplicateConfig:
        preferred_segment: str = ""

    class _FakeMooncakeDistributedStore:
        def __init__(self) -> None:
            self.registered: dict[int, int] = {}
            self.data: dict[str, bytes] = {}
            self.put_calls: int = 0
            self.get_calls: int = 0
            self.unregistered: list[int] = []

        def _check_registered(self, addr: int, size: int) -> None:
            for base, length in self.registered.items():
                if base <= addr and addr + size <= base + length:
                    return
            raise AssertionError(
                f"Address range [{addr:#x}, {addr + size:#x}) not registered!"
            )

        def register_buffer(self, addr: int, length: int) -> int:
            self.registered[addr] = length
            return 0

        def unregister_buffer(self, addr: int) -> int:
            self.registered.pop(addr, None)
            self.unregistered.append(addr)
            return 0

        def batch_is_exist(self, keys: list[str]) -> list[int]:
            return [1 if k in self.data else 0 for k in keys]

        def batch_put_from_multi_buffers(
            self, keys, addrs_list, sizes_list, rep_cfg
        ) -> list[int]:
            self.put_calls += 1
            out = []
            for k, addrs, sizes in zip(keys, addrs_list, sizes_list):
                buf = bytearray()
                for addr, sz in zip(addrs, sizes):
                    self._check_registered(addr, sz)
                    buf.extend(ctypes.string_at(addr, sz))
                self.data[k] = bytes(buf)
                out.append(0)
            return out

        def batch_get_into_multi_buffers(
            self, keys, addrs_list, sizes_list
        ) -> list[int]:
            self.get_calls += 1
            out = []
            for k, addrs, sizes in zip(keys, addrs_list, sizes_list):
                raw = self.data.get(k)
                if raw is None or len(raw) != sum(sizes):
                    out.append(-1)
                    continue
                off = 0
                for addr, sz in zip(addrs, sizes):
                    self._check_registered(addr, sz)
                    ctypes.memmove(addr, raw[off : off + sz], sz)
                    off += sz
                out.append(len(raw))
            return out

    fake_store = _FakeMooncakeDistributedStore()
    writer = MooncakeSidecarStore(
        store=fake_store,
        replicate_config_factory=_FakeReplicateConfig,
        key_prefix="test_cluster:dsv41",
        can_put=True,
        staging_slots=4,
        io_threads=2,
        use_pinned=False,
    )
    reader = MooncakeSidecarStore(
        store=fake_store,
        replicate_config_factory=_FakeReplicateConfig,
        key_prefix="test_cluster:dsv41",
        can_put=False,
        staging_slots=2,
        io_threads=2,
        use_pinned=False,
    )
    try:
        key1 = SidecarBlobKey("dsv41_swa_ckpt", b"\x11" * 32)
        key_miss = SidecarBlobKey("dsv41_swa_ckpt", b"\x22" * 32)
        layout_sig = "dsv41_L20_0-38_B4_N5000"
        src = torch.randint(0, 255, (5000,), dtype=torch.uint8)

        # Save once -> registers staging ring and puts into Mooncake.
        assert writer.save_async(key1, src, layout_sig=layout_sig)
        deadline = time.monotonic() + 5.0
        while fake_store.put_calls < 1 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert fake_store.put_calls == 1
        assert len(fake_store.registered) == 1

        # Second save of same key dedups via batch_is_exist (no duplicate put).
        assert writer.save_async(key1, src, layout_sig=layout_sig)
        writer._executor.submit(lambda: None).result(timeout=5.0)
        assert fake_store.put_calls == 1

        # Cross-node reader fetches bit-exact blob and fast-fails miss.
        dst = torch.zeros(5000, dtype=torch.uint8)
        dst_miss = torch.zeros(5000, dtype=torch.uint8)
        assert reader.start_load_async("r_hit", key1, dst, layout_sig=layout_sig)
        assert reader.start_load_async(
            "r_miss", key_miss, dst_miss, layout_sig=layout_sig
        )
        done, failed = _poll_until(reader.poll_loads, {"r_hit", "r_miss"})
        assert "r_hit" in done and "r_hit" not in failed
        assert "r_miss" in done and "r_miss" in failed
        assert torch.equal(dst, src)
        # Miss fast-failed via batch_is_exist without invoking batch_get!
        assert fake_store.get_calls == 1
    finally:
        writer.close()
        reader.close()

    # Both staging rings cleanly unregistered on close().
    assert len(fake_store.registered) == 0
    assert len(fake_store.unregistered) == 2


def test_multi_connector_sidecar_fanout_save_and_cascading_load(tmp_path):
    """MultiConnector fans out sidecar saves to all capable children and
    cascades async loads from L2 (miss) -> L3 (hit)."""
    import os
    import time

    from vllm.distributed.kv_transfer.kv_connector.v1.base import SidecarBlobKey
    from vllm.distributed.kv_transfer.kv_connector.v1.multi_connector import (
        MultiConnector,
    )
    from vllm.distributed.kv_transfer.kv_connector.v1.offloading.worker import (
        OffloadingSidecarStore,
    )

    class _NoSidecarChild:
        supports_sidecar_blobs = False

    class _StoreChild:
        def __init__(self, store: OffloadingSidecarStore) -> None:
            self._store = store

        @property
        def supports_sidecar_blobs(self) -> bool:
            return True

        def save_sidecar_blob_async(
            self, key, host_tensor, ready_event=None, layout_sig=""
        ):
            return self._store.save_async(key, host_tensor, ready_event, layout_sig)

        def start_load_sidecar_blob_async(
            self, req_id, key, dst_tensor, layout_sig=""
        ):
            return self._store.start_load_async(req_id, key, dst_tensor, layout_sig)

        def poll_sidecar_blob_loads(self):
            return self._store.poll_loads()

        def cancel_sidecar_blob_load(self, req_id):
            self._store.cancel_load(req_id)

    l2_store = OffloadingSidecarStore(disk_dir=str(tmp_path / "l2"), io_threads=1)
    l3_store = OffloadingSidecarStore(disk_dir=str(tmp_path / "l3"), io_threads=1)
    try:
        mc = object.__new__(MultiConnector)
        mc._connectors = [  # type: ignore[assignment]
            _NoSidecarChild(),
            _StoreChild(l2_store),
            _StoreChild(l3_store),
        ]
        mc._sidecar_load_chains = {}

        assert mc.supports_sidecar_blobs is True
        key = SidecarBlobKey("dsv41_swa_ckpt", b"\x33" * 32)
        src = torch.randint(0, 255, (2048,), dtype=torch.uint8)
        assert mc.save_sidecar_blob_async(key, src, layout_sig="sig")

        l2_path = l2_store._blob_path(key, "sig")
        l3_path = l3_store._blob_path(key, "sig")
        deadline = time.monotonic() + 5.0
        while not (os.path.exists(l2_path) and os.path.exists(l3_path)):
            assert time.monotonic() < deadline
            time.sleep(0.01)

        # Evict from L2 -> load must transparently cascade to L3!
        os.unlink(l2_path)
        dst = torch.zeros(2048, dtype=torch.uint8)
        assert mc.start_load_sidecar_blob_async(
            "r_cascade", key, dst, layout_sig="sig"
        )
        done, failed = _poll_until(mc.poll_sidecar_blob_loads, {"r_cascade"})
        assert done == {"r_cascade"} and failed == set()
        assert torch.equal(dst, src)

        # Evict from L3 too -> both miss -> reported failed!
        os.unlink(l3_path)
        dst2 = torch.zeros(2048, dtype=torch.uint8)
        assert mc.start_load_sidecar_blob_async(
            "r_both_miss", key, dst2, layout_sig="sig"
        )
        done2, failed2 = _poll_until(mc.poll_sidecar_blob_loads, {"r_both_miss"})
        assert done2 == {"r_both_miss"} and failed2 == {"r_both_miss"}
    finally:
        l2_store.shutdown()
        l3_store.shutdown()


def test_kv_output_aggregator_sidecar_quorum_across_tp_ranks():
    """KVOutputAggregator waits for all workers before emitting sidecar load
    completion and marks a request failed if ANY worker missed/failed."""
    from vllm.distributed.kv_transfer.kv_connector.utils import KVOutputAggregator
    from vllm.v1.outputs import KVConnectorOutput, ModelRunnerOutput

    agg = KVOutputAggregator(expected_finished_count=2)

    def _mro(done: set[str] | None, failed: set[str] | None = None):
        kvo = KVConnectorOutput(
            finished_sidecar_loads=done,
            failed_sidecar_loads=failed or set(),
        )
        return ModelRunnerOutput.with_kv_conn_output_only(kvo)

    # Step 1: rank 0 finishes both r_ok (success) and r_fail (success), rank 1 not yet.
    out1 = agg.aggregate([_mro({"r_ok", "r_fail"}), _mro(None)])
    assert out1 is not None and out1.kv_connector_output is not None
    assert not out1.kv_connector_output.finished_sidecar_loads

    # Step 2: rank 1 finishes r_ok (success) and r_fail (failed).
    out2 = agg.aggregate([_mro(None), _mro({"r_ok", "r_fail"}, failed={"r_fail"})])
    assert out2 is not None and out2.kv_connector_output is not None
    assert out2.kv_connector_output.finished_sidecar_loads == {"r_ok", "r_fail"}
    assert out2.kv_connector_output.failed_sidecar_loads == {"r_fail"}


def test_swa_ckpt_index_external_load_concurrent_duplicate_hash():
    """Concurrent external loads for the same hash safely share the first
    committed slot and recycle the duplicate temporary slot with zero leaks."""
    idx = dsv41_swa_ckpt.SWACheckpointIndex(capacity=4)
    h = BlockHash(b"\x77" * 32)
    s1 = idx.reserve_for_external_load(step_seq=1)
    s2 = idx.reserve_for_external_load(step_seq=1)
    assert s1 is not None and s2 is not None and s1 != s2

    c1 = idx.commit_external_load(s1, h, step_seq=2)
    assert c1 == s1
    # Second request committing same hash recycles s2 and pins s1!
    c2 = idx.commit_external_load(s2, h, step_seq=2)
    assert c2 == s1
    assert idx._slot_pins[s1] == 2
    assert idx._slot_pins[s2] == 0
    assert s2 in idx._free_slots
    idx.mark_load_emitted(c1, step_seq=3)
    idx.mark_load_emitted(c2, step_seq=3)
    assert idx._slot_pins[s1] == 0


def test_scheduler_async_l2_l3_sidecar_hit_and_miss_fallback_and_abort(monkeypatch):
    """End-to-end Scheduler test for L2/L3 sidecar SWA checkpoint loads:
    - Cold local DRAM + L3 sidecar hit -> 0-token replay & populates local cache.
    - L3 sidecar miss -> releases slot, falls back to 128-tok replay + backfill save.
    - Abort during WAITING_FOR_REMOTE_KVS -> emits ext_cancel and frees pin."""
    from vllm.distributed.kv_transfer.kv_connector.v1.base import SupportsHMA
    from vllm.v1.outputs import KVConnectorOutput

    class _FakeAsyncSidecarConnector(SupportsHMA):
        supports_sidecar_blobs = True
        supports_divergent_local_hybrid_hits = False
        requires_kv_delivery = False

        def __init__(self, ext_tokens: int) -> None:
            self.ext_tokens = ext_tokens

        def bind_kv_cache_manager(self, kv_cache_manager):
            pass

        def may_load_async(self, req):
            return True

        def on_new_request(self, req):
            pass

        def get_num_new_matched_tokens(self, req, local_tokens):
            if local_tokens < self.ext_tokens and req.num_tokens > self.ext_tokens:
                return self.ext_tokens - local_tokens, True
            return 0, False

        def update_state_after_alloc(self, req, blocks, num_ext):
            pass

        def get_loaded_kv_cache_group_ids(self, req):
            return (0,)

        def get_external_cache_hit_sources(self, req=None, num_ext=None):
            return None

        def build_connector_meta(self, sched_out):
            return None

        def update_connector_output(self, kvo):
            pass

        def has_pending_push_work(self):
            return False

        def has_pending_block_frees(self):
            return False

        def get_kv_connector_stats(self):
            return None

        def take_events(self):
            return ()

        def request_finished(self, req, block_ids):
            return False, None

        def request_finished_all_groups(self, req, block_ids):
            return False, None

    connector = _FakeAsyncSidecarConnector(ext_tokens=256)
    sched = _create_dsv41_prefill_scheduler(
        monkeypatch, swa_ckpt_slots=8, mock_connector=connector
    )

    # --- Case 1: Cold local DRAM + L3 sidecar HIT -> 0 replay! ---
    prompt_a = list(range(1, 401))  # 400 tokens (144 >= 128 new); L3 MLA hit at 256
    ra = _make_req("ra", prompt_a)
    sched.add_request(ra)

    out1 = sched.schedule()
    assert ra.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert out1.dsv41_swa_ckpt_ext_loads is not None
    assert len(out1.dsv41_swa_ckpt_ext_loads) == 1
    req_id, dst_slot, bh_bytes = out1.dsv41_swa_ckpt_ext_loads[0]
    assert req_id == "ra" and dst_slot == 0
    assert sched._dsv41_swa_ckpt.ext_loads_submitted == 1

    # MLA finishes BEFORE sidecar finishes -> must keep waiting!
    sched._update_from_kv_xfer_finished(KVConnectorOutput(finished_recving={"ra"}))
    out_wait = sched.schedule()
    assert "ra" not in out_wait.num_scheduled_tokens
    assert ra.status == RequestStatus.WAITING_FOR_REMOTE_KVS

    # Sidecar finishes successfully -> promotes with 0-token replay!
    sched._update_from_kv_xfer_finished(KVConnectorOutput(finished_sidecar_loads={"ra"}))
    out2 = sched.schedule()
    assert out2.num_scheduled_tokens["ra"] == 144  # 400 - 256 == 144 (0 replay!)
    assert out2.scheduled_new_reqs[0].dsv41_swa_ckpt_loaded is True
    assert out2.dsv41_swa_ckpt_loads == [("ra", dst_slot, 4)]
    assert sched._dsv41_swa_ckpt.ext_load_hits == 1
    assert sched._dsv41_swa_ckpt.tokens_saved == 128
    # Local DRAM cache now contains this hash!
    assert sched._dsv41_swa_ckpt.contains(BlockHash(bh_bytes))
    _step_cache_only(sched, out2)

    # --- Case 2: Cold local DRAM + L3 sidecar MISS -> 128-tok replay + backfill ---
    prompt_b = list(range(5001, 5401))  # disjoint 400 tokens; L3 MLA hit at 256
    rb = _make_req("rb", prompt_b)
    sched.add_request(rb)

    out_b1 = sched.schedule()
    assert rb.status == RequestStatus.WAITING_FOR_REMOTE_KVS
    assert out_b1.dsv41_swa_ckpt_ext_loads is not None
    _, b_slot, b_hash = out_b1.dsv41_swa_ckpt_ext_loads[0]

    sched._update_from_kv_xfer_finished(
        KVConnectorOutput(
            finished_recving={"rb"},
            finished_sidecar_loads={"rb"},
            failed_sidecar_loads={"rb"},
        )
    )
    out_b2 = sched.schedule()
    # Fell back safely to 128-token replay: 144 + 128 == 272!
    assert out_b2.num_scheduled_tokens["rb"] == 272
    assert out_b2.scheduled_new_reqs[0].dsv41_swa_ckpt_loaded is False
    assert out_b2.dsv41_swa_ckpt_loads is None
    assert sched._dsv41_swa_ckpt.ext_load_misses == 1
    assert sched._dsv41_swa_ckpt._slot_pins[b_slot] == 0
    # Backfill save emitted at junction 256 (first_blk=4)!
    assert out_b2.dsv41_swa_ckpt_saves is not None
    assert any(h == b_hash and fb == 4 for _, _, fb, h in out_b2.dsv41_swa_ckpt_saves)
    _step_cache_only(sched, out_b2)

    # --- Case 3: Abort during WAITING_FOR_REMOTE_KVS -> cancels & releases pin ---
    prompt_c = list(range(9001, 9401))
    rc = _make_req("rc", prompt_c)
    sched.add_request(rc)
    out_c1 = sched.schedule()
    assert out_c1.dsv41_swa_ckpt_ext_loads is not None
    _, c_slot, _ = out_c1.dsv41_swa_ckpt_ext_loads[0]
    assert sched._dsv41_swa_ckpt._slot_pins[c_slot] == 1

    sched.finish_requests(["rc"], RequestStatus.FINISHED_ABORTED)
    assert sched._dsv41_swa_ckpt._slot_pins[c_slot] == 0
    out_c2 = sched.schedule()
    assert out_c2.dsv41_swa_ckpt_ext_cancels == ["rc"]


