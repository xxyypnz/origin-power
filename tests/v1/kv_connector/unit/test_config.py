# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Tests for KV cache offloading configuration."""

import sys
from types import SimpleNamespace
from typing import cast

import pytest

from vllm.config import (
    CacheConfig,
    KVTransferConfig,
    ParallelConfig,
    VllmConfig,
)
from vllm.distributed.kv_transfer.kv_connector.factory import KVConnectorFactory

pytestmark = pytest.mark.cpu_test


def _dsv41_handoff_config(**overrides) -> VllmConfig:
    values = {
        "connector": "NixlConnector",
        "role": "kv_producer",
        "architecture": "DeepseekV41ForCausalLM",
        "pp": 1,
        "pcp": 1,
        "ubatching": False,
        "async_scheduling": False,
        "bounded_replay": True,
        "num_layers": 40,
        "kv_sources": (2, 8, 14, 20),
        "index_sources": (2, 8, 14, 20, 24, 28, 32, 36),
        "engram_layers": (1, 14),
        "speculative_config": None,
    }
    values.update(overrides)
    return cast(
        VllmConfig,
        SimpleNamespace(
            uses_dsv41_encoder_only_handoff=True,
            kv_transfer_config=KVTransferConfig(
                kv_connector=values["connector"],
                kv_role=values["role"],
                dsv41_encoder_only_prefill=True,
            ),
            model_config=SimpleNamespace(
                architecture=values["architecture"],
                hf_text_config=SimpleNamespace(
                    sliding_window=128,
                    num_hidden_layers=values["num_layers"],
                    kv_source_layer_ids=values["kv_sources"],
                    index_source_layer_ids=values["index_sources"],
                    engram_layer_ids=values["engram_layers"],
                ),
            ),
            parallel_config=SimpleNamespace(
                pipeline_parallel_size=values["pp"],
                prefill_context_parallel_size=values["pcp"],
                use_ubatching=values["ubatching"],
            ),
            cache_config=SimpleNamespace(swa_bounded_replay=values["bounded_replay"]),
            scheduler_config=SimpleNamespace(
                async_scheduling=values["async_scheduling"]
            ),
            speculative_config=values["speculative_config"],
        ),
    )


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
@pytest.mark.skip_global_cleanup
def test_dsv41_encoder_only_handoff_accepts_initial_boundary(role):
    VllmConfig._verify_dsv41_encoder_only_handoff(_dsv41_handoff_config(role=role))


@pytest.mark.parametrize("role", ["kv_producer", "kv_consumer"])
@pytest.mark.skip_global_cleanup
def test_dsv41_encoder_only_handoff_accepts_offloading_secondary_cache(role):
    nixl = {
        "kv_connector": "NixlConnector",
        "kv_role": role,
        "kv_buffer_device": "cuda",
    }
    offload = {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {"spec_name": "CPUOffloadingSpec"},
    }
    cfg = _dsv41_handoff_config(connector="MultiConnector", role=role)
    cfg.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role=role,
        dsv41_encoder_only_prefill=True,
        kv_connector_extra_config={"connectors": [nixl, offload]},
    )
    VllmConfig._verify_dsv41_encoder_only_handoff(cfg)
    assert nixl["dsv41_encoder_only_prefill"] is True
    assert "dsv41_encoder_only_prefill" not in offload


@pytest.mark.parametrize(
    ("connectors", "role", "error"),
    [
        (
            [
                {"kv_connector": "NixlConnector", "kv_role": "kv_producer"},
                {"kv_connector": "MooncakeConnector", "kv_role": "kv_both"},
            ],
            "kv_producer",
            "OffloadingConnector secondary cache only",
        ),
        (
            [
                {"kv_connector": "NixlConnector", "kv_role": "kv_consumer"},
                {"kv_connector": "OffloadingConnector", "kv_role": "kv_both"},
            ],
            "kv_producer",
            "match its NixlConnector",
        ),
        (
            [{"kv_connector": "OffloadingConnector", "kv_role": "kv_both"}],
            "kv_producer",
            "OffloadingConnector secondary cache only",
        ),
    ],
)
@pytest.mark.skip_global_cleanup
def test_dsv41_encoder_only_handoff_rejects_bad_secondary_cache(
    connectors, role, error
):
    cfg = _dsv41_handoff_config(connector="MultiConnector", role=role)
    cfg.kv_transfer_config = KVTransferConfig(
        kv_connector="MultiConnector",
        kv_role=role,
        dsv41_encoder_only_prefill=True,
        kv_connector_extra_config={"connectors": connectors},
    )
    with pytest.raises(ValueError, match=error):
        VllmConfig._verify_dsv41_encoder_only_handoff(cfg)


# DSV4.1-Flash: 40 target layers, then the three sliding-window DSpark layers.
_DSV41_COMPRESS_RATIOS = (0, 0) + (2,) * 18 + (1,) * 20


def _dspark_speculative_config(method="dspark", draft_ratios=(0, 0, 0)):
    return SimpleNamespace(
        use_dspark=lambda: method == "dspark",
        draft_model_config=SimpleNamespace(
            hf_text_config=SimpleNamespace(
                num_hidden_layers=40,
                compress_ratios=_DSV41_COMPRESS_RATIOS + tuple(draft_ratios),
            )
        ),
    )


@pytest.mark.skip_global_cleanup
def test_dsv41_encoder_only_handoff_accepts_consumer_dspark():
    VllmConfig._verify_dsv41_encoder_only_handoff(
        _dsv41_handoff_config(
            role="kv_consumer", speculative_config=_dspark_speculative_config()
        )
    )


@pytest.mark.skip_global_cleanup
def test_dsv41_encoder_only_handoff_accepts_producer_async_scheduling():
    VllmConfig._verify_dsv41_encoder_only_handoff(
        _dsv41_handoff_config(role="kv_producer", async_scheduling=True)
    )


@pytest.mark.skip_global_cleanup
def test_dsv41_encoder_only_handoff_separates_producer_compile_factors():
    producer = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_producer",
        dsv41_encoder_only_prefill=True,
    )
    consumer = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_consumer",
        dsv41_encoder_only_prefill=True,
    )

    assert producer.compile_factors() != consumer.compile_factors()


@pytest.mark.parametrize(
    ("overrides", "error"),
    [
        ({"connector": "ExampleConnector"}, "direct NixlConnector P/D"),
        ({"role": "kv_both"}, "dedicated kv_producer or kv_consumer"),
        ({"architecture": "LlamaForCausalLM"}, "DeepseekV41ForCausalLM only"),
        ({"pp": 2}, "requires PP=1"),
        ({"pcp": 2}, "does not support prefill context parallelism"),
        ({"ubatching": True}, "does not support DBO or microbatching"),
        ({"bounded_replay": False}, "requires SWA bounded replay"),
        ({"num_layers": 39}, "requires the 40-layer"),
        ({"index_sources": (2, 8, 14)}, "complete Main-KV/Indexer-K sources"),
        ({"engram_layers": (20,)}, "boundary cannot be an Engram layer"),
        (
            {
                "role": "kv_producer",
                "speculative_config": _dspark_speculative_config(),
            },
            "producer does not sample",
        ),
        (
            {
                "role": "kv_consumer",
                "speculative_config": _dspark_speculative_config(method="mtp"),
            },
            "method='dspark' only",
        ),
        (
            {
                "role": "kv_consumer",
                "speculative_config": _dspark_speculative_config(
                    draft_ratios=(0, 0, 1)
                ),
            },
            "sliding-window-only DSpark draft layers",
        ),
    ],
)
@pytest.mark.skip_global_cleanup
def test_dsv41_encoder_only_handoff_rejects_unsupported_config(overrides, error):
    with pytest.raises(ValueError, match=error):
        VllmConfig._verify_dsv41_encoder_only_handoff(
            _dsv41_handoff_config(**overrides)
        )


class _StubLMCacheMPConnector:
    """Stand-in for LMCacheMPConnector used in config-translation tests.

    The real connector module hard-imports the optional ``lmcache`` package
    at module load time, which is not installed in the cpu_test image. This
    test only asserts on the connector *name* and the ``extra_config`` dict
    produced by ``VllmConfig``, never instantiates the connector, so a bare
    placeholder class is sufficient. Not subclassing ``SupportsHMA`` mirrors
    the real connector's HMA support (it does not support HMA either)."""


@pytest.fixture
def stub_lmcache_mp_connector(monkeypatch):
    """Replace the lazy loader so VllmConfig.__post_init__ does not import
    ``lmcache_mp_connector`` (and thus ``lmcache``) during config tests."""
    monkeypatch.setitem(
        KVConnectorFactory._registry,
        "LMCacheMPConnector",
        lambda: _StubLMCacheMPConnector,
    )


@pytest.mark.parametrize(
    "kv_offloading_backend,kv_offloading_size,tp,pp,expected_backend,expected_bytes",
    [
        ("native", 4.0, 1, 1, "OffloadingConnector", 4.0 * (1 << 30)),
        # bytes per rank: 8.0 GiB / (2 * 2) = 2.0 GiB
        ("native", 8.0, 2, 2, "OffloadingConnector", 8.0 * (1 << 30)),
        # ``lmcache`` backend now defaults to LMCacheMPConnector. The KV
        # storage capacity is owned by the standalone LMCache server, so
        # ``kv_offloading_size`` is intentionally not propagated.
        ("lmcache", 4.0, 1, 1, "LMCacheMPConnector", None),
        ("lmcache", 8.0, 2, 2, "LMCacheMPConnector", None),
        # When kv_offloading_size is None, offloading is disabled (backend is ignored)
        ("native", None, 1, 1, None, None),
    ],
)
def test_kv_connector(
    stub_lmcache_mp_connector,
    kv_offloading_backend,
    kv_offloading_size,
    tp,
    pp,
    expected_backend,
    expected_bytes,
):
    kv_transfer_config = (
        KVTransferConfig(kv_connector_extra_config={"existing_key": "existing_value"})
        if expected_backend is not None
        else None
    )

    vllm_config = VllmConfig(
        cache_config=CacheConfig(
            kv_offloading_backend=kv_offloading_backend,
            kv_offloading_size=kv_offloading_size,
        ),
        kv_transfer_config=kv_transfer_config,
        parallel_config=ParallelConfig(
            tensor_parallel_size=tp, pipeline_parallel_size=pp
        ),
    )

    # No KV transfer config expected
    if expected_backend is None:
        assert vllm_config.kv_transfer_config is expected_backend
        return

    kv_transfer_config = vllm_config.kv_transfer_config
    assert kv_transfer_config is not None
    kv_connector_extra_config = kv_transfer_config.kv_connector_extra_config

    assert kv_transfer_config.kv_connector == expected_backend
    assert kv_transfer_config.kv_role == "kv_both"

    if kv_offloading_backend == "native":
        assert kv_connector_extra_config["cpu_bytes_to_use"] == expected_bytes
        # Existing config should be preserved
        assert kv_connector_extra_config["existing_key"] == "existing_value"
    elif kv_offloading_backend == "lmcache":
        # MP mode does not push lmcache.local_cpu / max_local_cpu_size into
        # extra config (the LMCache server owns capacity). Pre-existing
        # extra config entries are preserved as-is.
        assert "lmcache.local_cpu" not in kv_connector_extra_config
        assert "lmcache.max_local_cpu_size" not in kv_connector_extra_config
        assert kv_connector_extra_config["existing_key"] == "existing_value"


def _build_config(
    *,
    kv_connector: str | None,
    kv_connector_extra_config: dict | None = None,
    enable_sleep_mode: bool = False,
    enable_cumem_allocator: bool = False,
) -> VllmConfig:
    """Build a VllmConfig that exercises _verify_kv_transfer_compat without
    requiring a real model (avoids HF downloads in CI)."""
    from types import SimpleNamespace

    kv_transfer_config = (
        KVTransferConfig(
            kv_connector=kv_connector,
            kv_role="kv_both",
            kv_connector_extra_config=kv_connector_extra_config or {},
        )
        if kv_connector is not None
        else None
    )
    cfg = VllmConfig.__new__(VllmConfig)
    cfg.kv_transfer_config = kv_transfer_config
    cfg.model_config = SimpleNamespace(
        enable_sleep_mode=enable_sleep_mode,
        enable_cumem_allocator=(enable_cumem_allocator or enable_sleep_mode),
    )
    cfg._verify_kv_transfer_compat()
    return cfg


@pytest.mark.parametrize(
    "kv_connector", ["NixlConnector", "MooncakeConnectorV1", "SomeOOTConnector"]
)
def test_kv_connector_rejects_expandable_segments(monkeypatch, kv_connector):
    """KV connectors that pin KV cache memory (e.g. via ibv_reg_mr) are
    invalidated when expandable_segments lets the CUDA VMM allocator remap
    the underlying physical pages. We can't enumerate every connector that
    does this (especially OOT ones), so reject the combination whenever any
    connector is configured."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    with pytest.raises(ValueError, match="expandable_segments"):
        _build_config(kv_connector=kv_connector)


def test_kv_connector_allows_expandable_segments_with_sleep_mode(monkeypatch):
    """Sleep mode routes KV allocations through CuMemAllocator's pool, which
    auto-disables expandable_segments (see #40812)."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _build_config(kv_connector="MooncakeConnector", enable_sleep_mode=True)


def test_kv_connector_allows_expandable_segments_with_cumem_allocator(
    monkeypatch,
):
    """Manual CuMem allocation must also bypass expandable_segments."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _build_config(kv_connector="NixlConnector", enable_cumem_allocator=True)


@pytest.mark.parametrize(
    ("kv_connector", "extra_config", "env"),
    [
        ("NixlConnector", {"backends": ["LIBFABRIC"]}, None),
        ("NixlPushConnector", {}, None),
        ("MooncakeConnector", {"mooncake_protocol": "tcp"}, None),
        ("MooncakeConnector", {}, "MC_USE_TENT"),
    ],
)
def test_sleep_mode_refuses_unsupported_kv_connector(
    monkeypatch, kv_connector, extra_config, env
):
    if env:
        monkeypatch.setenv(env, "1")
    with pytest.raises(ValueError, match=f"^{kv_connector} does not support sleep"):
        _build_config(
            kv_connector=kv_connector,
            kv_connector_extra_config=extra_config,
            enable_sleep_mode=True,
        )


def test_mooncake_store_supports_sleep_with_explicit_rdma(monkeypatch, tmp_path):
    """Disabling auto-discovery keeps explicit RDMA despite NVLink overrides."""
    monkeypatch.setitem(sys.modules, "mooncake", None)
    config_path = tmp_path / "mooncake.json"
    config_path.write_text('{"protocol": "rdma", "device_name": "mlx5_0"}')
    monkeypatch.setenv("MOONCAKE_CONFIG_PATH", str(config_path))
    monkeypatch.setenv("MC_MS_AUTO_DISC", "0")
    monkeypatch.delenv("MC_USE_TENT", raising=False)
    monkeypatch.delenv("MC_USE_TEV1", raising=False)
    monkeypatch.setenv("MC_FORCE_MNNVL", "1")
    monkeypatch.setenv("MC_INTRANODE_NVLINK", "1")
    config = KVTransferConfig(kv_connector="MooncakeStoreConnector", kv_role="kv_both")
    connector_cls = KVConnectorFactory.get_connector_class(config)
    assert connector_cls.supports_sleep_mode(config)


def test_kv_connector_allows_other_alloc_conf(monkeypatch):
    """Other PYTORCH_CUDA_ALLOC_CONF values must not be rejected."""
    monkeypatch.setenv(
        "PYTORCH_CUDA_ALLOC_CONF", "max_split_size_mb:512,expandable_segments:False"
    )
    _build_config(kv_connector="NixlConnector")


def test_no_kv_connector_ignores_expandable_segments(monkeypatch):
    """The expandable_segments check only applies when a KV connector is
    configured."""
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    _build_config(kv_connector=None)


def test_kv_offloading_size_only_uses_native_default():
    """Test that setting only kv_offloading_size enables native offloading."""
    vllm_config = VllmConfig(
        cache_config=CacheConfig(
            kv_offloading_size=4.0,
            # kv_offloading_backend not set, should default to "native"
        ),
    )

    kv_transfer_config = vllm_config.kv_transfer_config
    assert kv_transfer_config is not None
    kv_connector_extra_config = kv_transfer_config.kv_connector_extra_config
    assert kv_transfer_config.kv_connector == "OffloadingConnector"
    assert kv_transfer_config.kv_role == "kv_both"
    assert kv_connector_extra_config["cpu_bytes_to_use"] == 4.0 * (1 << 30)


@pytest.mark.parametrize(
    "mode,expected",
    [(None, "NixlPullConnector"), ("push", "NixlPushConnector"), ("Push", None)],
)
def test_nixl_connector_transfer_mode(mode, expected):
    """Frameworks that only accept "NixlConnector" select push via extra config."""
    ktc = KVTransferConfig(
        kv_connector="NixlConnector",
        kv_role="kv_both",
        kv_connector_extra_config={} if mode is None else {"transfer_mode": mode},
    )
    if expected is None:
        with pytest.raises(ValueError, match="transfer_mode"):
            KVConnectorFactory.get_connector_class(ktc)
    else:
        assert KVConnectorFactory.get_connector_class(ktc).__name__ == expected
