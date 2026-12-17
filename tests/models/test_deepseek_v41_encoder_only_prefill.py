# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from vllm.model_executor.models.utils import PPMissingLayer
from vllm.models.deepseek_v41.attention import (
    DeepseekV4Attention,
    DeepseekV4Indexer,
    autotune_indexer_wq_b,
)
from vllm.models.deepseek_v41.nvidia import model as dsv41_model

pytestmark = [pytest.mark.cpu_test, pytest.mark.skip_global_cleanup]


def test_official_index_sources_do_not_move_encoder_only_boundary(monkeypatch):
    """Later indexers share L20 K; they must not move the producer cut."""

    class ConstructionReached(Exception):
        pass

    def stop_after_topology_check():
        raise ConstructionReached

    monkeypatch.setattr(dsv41_model, "_use_sequence_parallel", lambda _: False)
    monkeypatch.setattr(dsv41_model.torch.cuda, "Stream", stop_after_topology_check)
    hf_config = SimpleNamespace(
        num_hidden_layers=40,
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        engram_layer_ids=[1, 14],
        vocab_size=128,
        hc_eps=1e-6,
        hc_mult=2,
        hidden_size=8,
        rms_norm_eps=1e-6,
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        quant_config=None,
        parallel_config=SimpleNamespace(
            enable_expert_parallel=False, prefill_context_parallel_size=1
        ),
        kernel_config=SimpleNamespace(moe_backend="CUTLASS"),
        is_dsv41_encoder_only_prefill=True,
    )

    with pytest.raises(ConstructionReached):
        dsv41_model.DeepseekV4Model(vllm_config=vllm_config)


class _Embedding(torch.nn.Module):
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return input_ids.to(torch.float32).unsqueeze(1).expand(-1, 2)


class _RecordingLayer(dsv41_model.DeepseekV4DecoderLayer):
    def __init__(self) -> None:
        torch.nn.Module.__init__(self)
        self.full_calls = 0
        self.cache_calls = 0
        self.global_cache: torch.Tensor | None = None

    def forward(self, x, *args, **kwargs):
        self.full_calls += 1
        x = x + 1
        state = torch.ones_like(x)
        return x, state, state, state, state, None

    def write_global_cache(self, x, *args, **kwargs):
        self.cache_calls += 1
        self.global_cache = x.clone()
        return x


# Decoder-side SWA bounded replay starts at the last KV source (L20) when on,
# at end_layer when off; the producer cut must not depend on it.
@pytest.mark.parametrize("decoder_replay_start", [20, 40])
def test_encoder_only_prefill_stops_at_global_cache_boundary(
    monkeypatch, decoder_replay_start
):
    """The 40-layer path runs 20 full layers plus the L20 producer only."""
    monkeypatch.setattr(
        dsv41_model,
        "get_pp_group",
        lambda: SimpleNamespace(is_first_rank=True, is_last_rank=True),
    )
    model = dsv41_model.DeepseekV4Model.__new__(dsv41_model.DeepseekV4Model)
    torch.nn.Module.__init__(model)
    layers = [_RecordingLayer() for _ in range(40)]
    model.embed_tokens = _Embedding()
    model.layers = torch.nn.ModuleList(layers)
    model.start_layer = 0
    model.end_layer = len(layers)
    model.use_native_mega_moe = False
    model.parallel_config = SimpleNamespace(
        prefill_context_parallel_size=1, enable_expert_parallel=False
    )
    model.engram_hash = None
    model.engram_dp_shared_memory = False
    model.use_sequence_parallel = False
    model.aux_hidden_state_layers = set()
    model.encoder_only_prefill = True
    model.encoder_only_boundary_layer = 20
    model.decoder_replay_start = decoder_replay_start
    model.decoder_replay_layers = Mock()

    input_ids = torch.tensor([2, 3])
    output = model(input_ids, torch.arange(2), None)

    expected_boundary_input = model.embed_input_ids(input_ids) + 20
    torch.testing.assert_close(output, expected_boundary_input)
    torch.testing.assert_close(layers[20].global_cache, expected_boundary_input)
    assert sum(layer.full_calls for layer in layers) == 20
    assert sum(layer.cache_calls for layer in layers) == 1
    assert all(layer.full_calls == 0 for layer in layers[20:])
    model.decoder_replay_layers.assert_not_called()


def test_global_cache_writer_publishes_same_latent_to_main_and_indexer():
    positions = torch.arange(4)
    hidden_states = torch.randn(4, 8)
    score = torch.randn(4, 8)
    latent = torch.randn(4, 8)
    compressor = Mock(return_value=latent)
    indexer = SimpleNamespace(owns_k=True, insert_cache=Mock())
    attention = SimpleNamespace(
        compressor=compressor,
        indexer=indexer,
        is_kv_source=True,
        layer_id=20,
        aux_stream_list=None,
        ln_events=[None, None],
        indexer_rotary_emb=object(),
        rotary_emb=object(),
        _compressor_kv_score=Mock(return_value=score),
    )

    DeepseekV4Attention.write_global_cache(attention, positions, hidden_states)

    attention._compressor_kv_score.assert_called_once_with(hidden_states)
    compressor.assert_called_once_with(score, positions)
    compressor.insert_cache.assert_called_once_with(
        latent, positions, attention.rotary_emb
    )
    indexer.insert_cache.assert_called_once_with(
        latent, positions, attention.indexer_rotary_emb
    )


def _producer_hf_config() -> SimpleNamespace:
    return SimpleNamespace(
        num_hidden_layers=40,
        kv_source_layer_ids=[2, 8, 14, 20],
        index_source_layer_ids=[2, 8, 14, 20, 24, 28, 32, 36],
        engram_layer_ids=[1, 14],
        vocab_size=128,
        hc_eps=1e-6,
        hc_mult=2,
        hidden_size=8,
        rms_norm_eps=1e-6,
        index_topk=4,
    )


def test_producer_builds_layers_only_through_boundary(monkeypatch):
    """P builds L0-L19 in full and L20 as a global-cache producer only."""
    built: dict[str, bool] = {}

    class _BuiltLayer(torch.nn.Module):
        def __init__(self, vllm_config, prefix, **kwargs):
            super().__init__()
            built[prefix] = kwargs["global_cache_only"]

    pp_group = SimpleNamespace(
        is_first_rank=True, is_last_rank=True, rank_in_group=0, world_size=1
    )
    monkeypatch.setattr(dsv41_model, "DeepseekV4DecoderLayer", _BuiltLayer)
    monkeypatch.setattr(dsv41_model, "_use_sequence_parallel", lambda _: False)
    monkeypatch.setattr(dsv41_model, "supports_mhc_overlap", lambda _: False)
    monkeypatch.setattr(dsv41_model.torch.cuda, "Stream", object)
    monkeypatch.setattr(
        dsv41_model, "VocabParallelEmbedding", lambda *a, **k: torch.nn.Identity()
    )
    monkeypatch.setattr(
        dsv41_model.EngramLayout, "from_config", classmethod(lambda cls, c: None)
    )
    monkeypatch.setattr(dsv41_model, "get_pp_group", lambda: pp_group)
    monkeypatch.setattr(
        "vllm.distributed.parallel_state.get_pp_group", lambda: pp_group
    )
    vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=_producer_hf_config(), dtype=torch.float32
        ),
        quant_config=None,
        parallel_config=SimpleNamespace(
            enable_expert_parallel=False, prefill_context_parallel_size=1
        ),
        kernel_config=SimpleNamespace(moe_backend="CUTLASS"),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=16),
        speculative_config=None,
        engram_config=None,
        is_dsv41_encoder_only_prefill=True,
    )

    model = dsv41_model.DeepseekV4Model(vllm_config=vllm_config, prefix="model")

    assert (model.start_layer, model.end_layer) == (0, 21)
    assert set(built) == {f"model.layers.{i}" for i in range(21)}
    assert [prefix for prefix, only in built.items() if only] == ["model.layers.20"]
    assert all(isinstance(layer, PPMissingLayer) for layer in model.layers[21:])
    assert isinstance(model.norm, PPMissingLayer)


def test_producer_loads_only_global_cache_weights(monkeypatch):
    """Checkpoint tensors P never reads are skipped instead of loaded."""
    monkeypatch.setattr(dsv41_model, "get_tensor_model_parallel_world_size", lambda: 1)

    def param(*shape: int) -> torch.nn.Parameter:
        return torch.nn.Parameter(torch.zeros(*shape), requires_grad=False)

    full_layer = torch.nn.Module()
    full_layer.attn = torch.nn.Module()
    full_layer.attn.wq_b = torch.nn.Module()
    full_layer.attn.wq_b.weight = param(2)
    # The L20 producer keeps the pre-mix, the compressor and Indexer K.
    boundary = torch.nn.Module()
    boundary.hc_attn_fn = param(2)
    boundary.attn = torch.nn.Module()
    boundary.attn.fused_wqa_wkv = PPMissingLayer()
    boundary.attn.wq_b = PPMissingLayer()
    boundary.attn.wo_a = PPMissingLayer()
    boundary.attn.compressor = torch.nn.Module()
    boundary.attn.compressor.fused_wkv_wgate = torch.nn.Module()
    fused = param(2, 2)
    fused.weight_loader = lambda p, w, shard_id: p[shard_id].copy_(w)
    boundary.attn.compressor.fused_wkv_wgate.weight = fused
    boundary.attn.indexer = torch.nn.Module()
    boundary.attn.indexer.wq_b = PPMissingLayer()
    boundary.attn.indexer.weights_proj = PPMissingLayer()
    boundary.attn.indexer.wk = torch.nn.Module()
    boundary.attn.indexer.wk.weight = param(2)
    boundary.ffn = PPMissingLayer()
    boundary.ffn_norm = PPMissingLayer()

    model = dsv41_model.DeepseekV4Model.__new__(dsv41_model.DeepseekV4Model)
    torch.nn.Module.__init__(model)
    model.config = SimpleNamespace(num_attention_heads=1)
    model.quant_config = None
    model.use_sequence_parallel = False
    model.layers = torch.nn.ModuleList(
        [full_layer]
        + [torch.nn.Module() for _ in range(19)]
        + [boundary]
        + [PPMissingLayer() for _ in range(19)]
    )
    model.norm = PPMissingLayer()
    model.get_expert_mapping = lambda: [
        ("experts.w13_weight", "experts.0.w1.weight", 0, "w1")
    ]

    one = torch.ones(2)
    loaded = model.load_weights(
        [
            ("layers.0.attn.wq_b.weight", one),
            ("layers.20.hc_attn_fn", one),
            ("layers.20.attn.compressor.wkv.weight", one),
            ("layers.20.attn.compressor.wgate.weight", one),
            ("layers.20.attn.indexer.wk.weight", one),
            ("layers.20.attn.wq_a.weight", one),
            ("layers.20.attn.wq_b.weight", one),
            ("layers.20.attn.wo_a.weight", one),
            ("layers.20.attn.indexer.wq_b.weight", one),
            ("layers.20.attn.indexer.weights_proj.weight", one),
            ("layers.20.ffn.experts.0.w1.weight", one),
            ("layers.20.ffn_norm.weight", one),
            ("layers.25.attn.wq_a.weight", one),
            ("layers.25.attn.wo_b.weight", one),
            ("norm.weight", one),
        ]
    )

    assert {name for name in loaded if not name.startswith("layers.20.ffn.")} == {
        "layers.0.attn.wq_b.weight",
        "layers.20.hc_attn_fn",
        "layers.20.attn.compressor.fused_wkv_wgate.weight",
        "layers.20.attn.indexer.wk.weight",
    }
    torch.testing.assert_close(fused.data, torch.ones(2, 2))
    torch.testing.assert_close(boundary.attn.indexer.wk.weight.data, one)


def _make_indexer_shell(wq_b, weights_proj, q_lora_rank=8):
    """Indexer shell with the projections swapped, bypassing the constructor."""
    indexer = DeepseekV4Indexer.__new__(DeepseekV4Indexer)
    torch.nn.Module.__init__(indexer)
    indexer.wq_b = wq_b
    indexer.weights_proj = weights_proj
    indexer.q_lora_rank = q_lora_rank
    indexer.vllm_config = SimpleNamespace(
        model_config=SimpleNamespace(dtype=torch.float32)
    )
    return indexer


def test_autotune_indexer_wq_b_skips_cache_only_indexers():
    """Encoder-only indexers have no wq_b/weights_proj: warmup is a no-op."""
    cache_only = _make_indexer_shell(PPMissingLayer(), PPMissingLayer())

    model = torch.nn.Module()
    model.add_module("indexer", cache_only)

    # Regression: next(PPMissingLayer().parameters()) raised StopIteration and
    # took down engine startup for every encoder-only prefill worker.
    autotune_indexer_wq_b(model, 4)


def test_autotune_indexer_wq_b_tunes_with_the_projections_device():
    """Scoring indexers are tuned on the device of the projection that runs."""
    wq_b = torch.nn.Linear(8, 8, bias=False)
    seen: list[torch.Size] = []
    wq_b.register_forward_pre_hook(lambda _module, args: seen.append(args[0].shape))

    model = torch.nn.Module()
    model.add_module("indexer", _make_indexer_shell(wq_b, PPMissingLayer()))

    autotune_indexer_wq_b(model, 4)

    assert seen == [torch.Size([4, 8])]
