# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Reuse rules shared by the connector-tier KV caches.

OffloadingConnector and MooncakeStoreConnector keep KV outside the GPU and
serve it back on a later prefix hit. Which sliding-window chunks they store
follows the GPU prefix cache (``reachable_block_mask`` and the engine-wide
``prefix_cache_retention_interval``). On top of that both apply the rules
below; options are read from ``kv_connector_extra_config`` under the same
names by both connectors (see ``ReuseOptions``).

``skip_closed_groups`` (option, default False)
    A sliding-window group whose ``SlidingWindowSpec.closure_period`` divides
    the hit alignment fully consumes its window at every hit boundary (e.g.
    the DeepSeek V4 C128 compressor state), so a hit needs none of it. Such a
    group is never keyed, stored, looked up or loaded, and hits are snapped
    down to a multiple of every closed group's closure period.

``retain_generation_end`` (option, default True)
    With a retention interval set, the GPU rule keeps sliding-window state only
    at its checkpoints, which do not include the end of a generated answer.
    The GPU frees a window right after decode has passed it, so the window
    before each aligned boundary in the generated region is stored as its
    chunks are produced (``generation_boundaries``); once the request
    finishes, the last of them is the end-of-answer checkpoint the next turn
    of a conversation hits. A no-op without a retention interval, where every
    boundary is kept anyway, for requests that never compute past their
    prompt, and for Mamba groups.

"""

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, fields
from typing import Any

from vllm.v1.kv_cache_interface import KVCacheSpec, SlidingWindowSpec

_TRUE_STRINGS = frozenset({"1", "true", "yes", "on"})
_FALSE_STRINGS = frozenset({"0", "false", "no", "off"})


def parse_bool_option(
    extra_config: Mapping[str, Any] | None, key: str, default: bool
) -> bool:
    """Read a boolean ``kv_connector_extra_config`` entry.

    Accepts booleans, the integers 0 and 1, and the strings ``true``/``false``,
    ``yes``/``no``, ``on``/``off`` and ``1``/``0`` (any case), since the
    config may come from a JSON string or an environment variable. A missing
    or ``None`` entry gives ``default``; anything else raises ``ValueError``.
    """
    if not extra_config:
        return default
    value = extra_config.get(key)
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    if isinstance(value, int) and value in (0, 1):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in _TRUE_STRINGS:
            return True
        if lowered in _FALSE_STRINGS:
            return False
    raise ValueError(
        f"kv_connector_extra_config[{key!r}] must be a boolean, got {value!r}"
    )


@dataclass(frozen=True)
class ReuseOptions:
    """Connector-tier reuse options (see the module docstring).

    Each field is a boolean ``kv_connector_extra_config`` entry of the same
    name; a new option only needs a field with its default here.
    """

    skip_closed_groups: bool = False
    retain_generation_end: bool = True

    @classmethod
    def from_extra_config(
        cls, extra_config: Mapping[str, Any] | None
    ) -> "ReuseOptions":
        """Parse the options from ``kv_connector_extra_config``."""
        return cls(
            **{
                option.name: parse_bool_option(
                    extra_config, option.name, option.default
                )
                for option in fields(cls)
            }
        )


def closure_period_at_alignment(
    kv_cache_spec: KVCacheSpec, alignment_tokens: int | None
) -> int | None:
    """Return the group's closure period if it is closed at every hit boundary.

    That is the case for a sliding-window spec whose ``closure_period`` divides
    ``alignment_tokens``, the granularity every hit ends on. Returns None for
    any other spec, or when there is no alignment.
    """
    if alignment_tokens is None or not isinstance(kv_cache_spec, SlidingWindowSpec):
        return None
    period = kv_cache_spec.closure_period
    if period is None or period <= 0 or alignment_tokens % period:
        return None
    return period


def closure_alignment(periods: Iterable[int | None]) -> int | None:
    """Positions every closed group is closed at: the lcm of their periods.

    A closed group stores nothing, so a hit may only end where each of them is
    closed. Returns None when there is no closed group.
    """
    alignment: int | None = None
    for period in periods:
        if period is not None:
            alignment = math.lcm(alignment or 1, period)
    return alignment


def snap_to_closure(num_tokens: int, alignment: int | None) -> int:
    """Round a hit boundary down to the previous closure point."""
    if alignment is None:
        return num_tokens
    return num_tokens // alignment * alignment


def generation_boundaries(
    num_prompt_tokens: int,
    num_tokens: int,
    alignment_tokens: int,
    *,
    include_upcoming: bool,
) -> tuple[int, ...]:
    """Aligned boundaries in the generated region whose window to store.

    Every multiple of ``alignment_tokens`` above ``num_prompt_tokens`` and at
    most ``num_tokens``, the committed length. With ``include_upcoming``,
    which a running request passes, the next multiple above ``num_tokens`` is
    added too, so the chunks before it are stored as they are produced rather
    than after the GPU has freed them.

    Empty until the request has computed past its prompt, so a request that
    never does (e.g. a P/D prefill emitting one token) stores nothing extra.
    """
    if alignment_tokens <= 0 or num_tokens <= num_prompt_tokens:
        return ()
    first = (num_prompt_tokens // alignment_tokens + 1) * alignment_tokens
    last = num_tokens // alignment_tokens * alignment_tokens
    if include_upcoming:
        last += alignment_tokens
    return tuple(range(first, last + 1, alignment_tokens))
