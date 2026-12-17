# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import enum
import uuid
from dataclasses import field
from typing import Any, Literal, get_args

from vllm.config.utils import CompileFactors, config

KVProducer = Literal["kv_producer", "kv_both"]
KVConsumer = Literal["kv_consumer", "kv_both"]
KVRole = Literal[KVProducer, KVConsumer]


def dsv41_encoder_only_boundary_layer(hf_config: Any) -> int:
    """Validate the supported V4.1 global-cache topology and return its cut."""
    kv_sources = tuple(getattr(hf_config, "kv_source_layer_ids", ()) or ())
    index_sources = tuple(getattr(hf_config, "index_source_layer_ids", ()) or ())
    if (
        getattr(hf_config, "num_hidden_layers", None) != 40
        or not kv_sources
        or max(kv_sources) != 20
        or not set(kv_sources) <= set(index_sources)
    ):
        raise ValueError(
            "dsv41_encoder_only_prefill requires the 40-layer V4.1-Flash "
            "topology with complete Main-KV/Indexer-K sources through L20."
        )
    if 20 in (getattr(hf_config, "engram_layer_ids", ()) or ()):
        raise ValueError(
            "The dsv41_encoder_only_prefill boundary cannot be an Engram layer."
        )
    return 20


def dsv41_encoder_only_resolve_pd_role(kv_config: Any) -> str:
    """Return the Nixl P/D role, allowing an OffloadingConnector L2 wrapper.

    Direct NixlConnector is unchanged. MultiConnector is accepted only when
    it wraps one NixlConnector and at least one OffloadingConnector. The
    outer ``kv_role`` must match the Nixl child, because the engine decides
    which side is the encoder-only producer from that outer role. The
    handoff flag is copied onto the Nixl child: MultiConnector builds each
    child a shallow VllmConfig copy, and Nixl reads the flag from that copy.
    """
    connector = kv_config.kv_connector
    if connector in ("NixlConnector", "NixlPushConnector"):
        return kv_config.kv_role
    if connector != "MultiConnector":
        raise ValueError(
            "dsv41_encoder_only_prefill currently supports direct "
            "NixlConnector / NixlPushConnector P/D transfer only."
        )
    children = kv_config.kv_connector_extra_config.get("connectors") or []
    nixl = [
        child
        for child in children
        if isinstance(child, dict)
        and child.get("kv_connector") in ("NixlConnector", "NixlPushConnector")
    ]
    secondary = [
        child
        for child in children
        if isinstance(child, dict)
        and child.get("kv_connector") in ("OffloadingConnector", "HiSparseConnector")
    ]
    if len(children) != len(nixl) + len(secondary) or len(nixl) != 1 or not secondary:
        raise ValueError(
            "dsv41_encoder_only_prefill MultiConnector supports one "
            "NixlConnector plus OffloadingConnector or HiSparseConnector only."
        )
    role = nixl[0].get("kv_role")
    if role != kv_config.kv_role:
        raise ValueError(
            "dsv41_encoder_only_prefill requires the MultiConnector kv_role "
            "to match its NixlConnector."
        )
    if role == "kv_producer" and any(
        child.get("kv_connector") == "HiSparseConnector" for child in secondary
    ):
        raise ValueError(
            "dsv41_encoder_only_prefill does not support HiSparseConnector "
            "on the kv_producer side."
        )
    nixl[0]["dsv41_encoder_only_prefill"] = True
    return role


def dsv41_encoder_only_verify_drafter(speculative_config: Any, kv_role: str) -> None:
    """Speculative decoding runs on the consumer only, with a D-local drafter.

    The producer never samples, so it has nothing to draft. The consumer
    rebuilds the drafter's state without P: DSpark projects its context K/V
    from the target's aux hidden states, and bounded replay recomputes those
    over the last window. Draft layers that keep compressed (global) KV would
    need state from before the replay window, which neither side has.
    """
    if kv_role == "kv_producer":
        raise ValueError(
            "The dsv41_encoder_only_prefill producer does not sample and "
            "cannot run speculative decoding."
        )
    if not speculative_config.use_dspark():
        raise ValueError(
            "The dsv41_encoder_only_prefill consumer supports speculative "
            "decoding with method='dspark' only."
        )
    draft_config = speculative_config.draft_model_config.hf_text_config
    num_target_layers = draft_config.num_hidden_layers
    ratios = tuple(getattr(draft_config, "compress_ratios", ()) or ())
    draft_ratios = list(ratios[num_target_layers:])
    if any(draft_ratios):
        raise ValueError(
            "dsv41_encoder_only_prefill requires sliding-window-only DSpark "
            f"draft layers; got compress ratios {draft_ratios}."
        )


def hisparse_host_pool_gib(
    kv_transfer_config: "KVTransferConfig | None",
) -> float | None:
    if kv_transfer_config is None:
        return None
    if kv_transfer_config.kv_connector == "MultiConnector":
        connectors = kv_transfer_config.kv_connector_extra_config.get("connectors", [])
    else:
        connectors = [
            {
                "kv_connector": kv_transfer_config.kv_connector,
                "kv_connector_extra_config": (
                    kv_transfer_config.kv_connector_extra_config
                ),
            }
        ]
    entries = [
        connector.get("kv_connector_extra_config", {})
        for connector in connectors
        if connector.get("kv_connector") == "HiSparseConnector"
    ]
    if len(entries) > 1:
        raise ValueError("Only one HiSparseConnector may be configured")
    if not entries:
        return None
    host_pool_gib = entries[0].get("host_pool_gib")
    if host_pool_gib is None:
        raise ValueError("HiSparseConnector requires host_pool_gib")
    host_pool_gib = float(host_pool_gib)
    if host_pool_gib <= 0:
        raise ValueError("HiSparseConnector host_pool_gib must be positive")
    return host_pool_gib


class KVCacheAccess(enum.IntFlag):
    """How a KV connector accesses the device KV cache, as flags of what it
    requires from the allocation; MultiConnector combines its children's."""

    IN_PROCESS = 0
    """In-process only (torch ops, copy kernels): any allocation works."""

    REGISTERS = enum.auto()
    """Registers it with UCX or RDMA: one physical allocation per segment."""

    EXPORTS_FD = enum.auto()
    """Another process imports it through POSIX file descriptors, or FABRIC
    handles alongside `EXPORTS_FABRIC`: the extensible KV cache, exportable,
    with one physical allocation per segment."""

    EXPORTS_FABRIC = enum.auto()
    """Another process on the host imports it through FABRIC handles (UCX
    cuda_ipc): one physical allocation per segment, and an IMEX channel."""

    LEGACY_IPC = enum.auto()
    """Shares it through legacy CUDA IPC: the extensible KV cache is unsupported."""

    def needs_single_chunk(self) -> bool:
        """Whether each segment must be backed by one physical allocation."""
        exports = KVCacheAccess.EXPORTS_FD | KVCacheAccess.EXPORTS_FABRIC
        return bool(self & (KVCacheAccess.REGISTERS | exports))


def kv_buffer_device_default_factory() -> str:
    from vllm.platforms import current_platform

    return current_platform.device_type


@config
class KVTransferConfig:
    """Configuration for distributed KV cache transfer."""

    kv_connector: str | None = None
    """The KV connector for vLLM to transmit KV caches between vLLM instances.
    """

    engine_id: str | None = None
    """The engine id for KV transfers."""

    kv_buffer_device: str = field(default_factory=kv_buffer_device_default_factory)
    """The device used by kv connector to buffer the KV cache. Choices are
    'cuda', 'cpu' and 'xpu'."""

    kv_role: KVRole | None = None
    """Whether this vLLM instance produces, consumes KV cache, or both. Choices
    are 'kv_producer', 'kv_consumer', and 'kv_both'. With MultiConnector, the
    roles of its connectors decide this instead."""

    kv_port: int = 14579
    """The KV connector port, used to build distributed connection."""

    kv_connector_extra_config: dict[str, Any] = field(default_factory=dict)
    """any extra config that the connector may need."""

    kv_connector_module_path: str | None = None
    """The Python module path to dynamically load the KV connector from.
    Only supported in V1."""

    enable_permute_local_kv: bool = False
    """Experiment feature flag to enable HND to NHD KV Transfer"""

    kv_load_failure_policy: Literal["recompute", "fail"] = "fail"
    """Policy for handling KV cache load failures.
    'recompute': reschedule the request to recompute failed blocks
    'fail': immediately fail the request with an error finish reason (default)"""

    dsv41_encoder_only_prefill: bool = False
    """DeepSeek-V4.1 encoder-only P/D handoff on NixlConnector.

    Both sides must enable this option on the outer KV transfer config.
    P/D transfer stays on NixlConnector, either directly or as the Nixl
    child of a MultiConnector whose other children are OffloadingConnector
    secondary caches. The producer stops after publishing the final global
    Main-KV/Indexer-K source and completes cache-only requests without
    sampling. The consumer transfers only that global state and reconstructs
    local SWA/draft state. The host cache stores the same transferable
    groups.
    """

    def compile_factors(self) -> CompileFactors:
        """Separate the cache-only producer graph from the full model graph."""
        if not self.dsv41_encoder_only_prefill:
            return {}
        return {"dsv41_encoder_only_prefill": True, "kv_role": self.kv_role}

    def __post_init__(self) -> None:
        if self.engine_id is None:
            self.engine_id = str(uuid.uuid4())

        if self.kv_role is not None and self.kv_role not in get_args(KVRole):
            raise ValueError(
                f"Unsupported kv_role: {self.kv_role}. "
                f"Supported roles are {get_args(KVRole)}"
            )

        if self.kv_connector is not None and self.kv_role is None:
            raise ValueError(
                "Please specify kv_role when kv_connector "
                f"is set, supported roles are {get_args(KVRole)}"
            )

    @property
    def is_kv_transfer_instance(self) -> bool:
        return self.kv_connector is not None and self.kv_role in get_args(KVRole)

    @property
    def is_kv_producer(self) -> bool:
        return any(role in get_args(KVProducer) for role in self._connector_roles())

    @property
    def is_kv_consumer(self) -> bool:
        return any(role in get_args(KVConsumer) for role in self._connector_roles())

    @property
    def is_prefill_only_kv_producer(self) -> bool:
        """Whether the P/D connectors only send KV to a decode worker.

        A local OffloadingConnector inside MultiConnector uses kv_both to
        cache and restore prefixes on the same engine. It does not make a
        prefill engine a P/D consumer.
        """
        roles = self._connector_roles(include_local_offloading=False)
        return bool(roles) and all(role == "kv_producer" for role in roles)

    def _connector_roles(
        self, *, include_local_offloading: bool = True
    ) -> list[str | None]:
        """The kv_role of each connector. MultiConnector does not pass its own
        kv_role to its connectors, so only theirs count."""
        if self.kv_connector is None:
            return []
        if self.kv_connector == "MultiConnector":
            return [
                child.get("kv_role")
                for child in self.kv_connector_extra_config.get("connectors", [])
                if include_local_offloading
                or child.get("kv_connector") != "OffloadingConnector"
            ]
        return [self.kv_role]

    def get_from_extra_config(self, key, default) -> Any:
        return self.kv_connector_extra_config.get(key, default)

    def uses_custom_mem_pool(self) -> bool:
        """Whether a connector allocates the KV cache from its own memory pool
        (custom_mem_pool), directly or in MultiConnector."""
        configs = [self.kv_connector_extra_config]
        if self.kv_connector == "MultiConnector":
            configs += [
                child.get("kv_connector_extra_config", {})
                for child in self.kv_connector_extra_config.get("connectors", [])
            ]
        return any(config.get("custom_mem_pool") for config in configs)

    def _connector_children(self) -> list[dict[str, Any]]:
        if self.kv_connector == "MultiConnector":
            return self.kv_connector_extra_config.get("connectors", [])
        return [{"kv_connector": self.kv_connector}]

    def kv_cache_access(self) -> KVCacheAccess:
        """How the configured connectors reach the device KV cache, directly or
        in MultiConnector. Imports the connector class to ask it, through
        `KVConnectorBase_V1.kv_cache_access`."""
        if self.kv_connector is None:
            return KVCacheAccess.IN_PROCESS
        from vllm.distributed.kv_transfer.kv_connector.factory import (
            KVConnectorFactory,
        )

        return KVConnectorFactory.kv_cache_access(self)

    def registers_kv_cache_memory(self) -> bool:
        """Whether a connector registers the device KV cache with UCX or RDMA,
        or another process imports it, directly or in MultiConnector: each
        segment must then be backed by one physical allocation."""
        return self.kv_cache_access().needs_single_chunk()

    def has_connector(self, connector_name: str) -> bool:
        """Whether ``connector_name`` is configured, directly or in MultiConnector."""
        if self.kv_connector == connector_name:
            return True
        return self.kv_connector == "MultiConnector" and any(
            child.get("kv_connector") == connector_name
            for child in self.kv_connector_extra_config.get("connectors", [])
        )
