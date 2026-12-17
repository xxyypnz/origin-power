# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""The engine plans the KV caches without the workers' eager-step reservation only
when they do not fit with it."""

from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from vllm.v1.core.kv_cache_planning import (
    InsufficientKVCacheMemoryError,
    _check_enough_kv_cache_memory,
)
from vllm.v1.engine import core as engine_core

GiB = 1 << 30
pytestmark = pytest.mark.skip_global_cleanup


def _engine(released: list[int | None]) -> SimpleNamespace:
    executor = MagicMock()
    executor.collective_rpc.return_value = released
    return SimpleNamespace(
        model_executor=executor, available_gpu_memory_for_kv_cache=-1
    )


def _plan(engine: SimpleNamespace, plans: list, budget: list[int]) -> tuple:
    with patch.object(engine_core, "get_kv_cache_configs", side_effect=plans) as plan:
        result = engine_core.EngineCore._plan_kv_caches(
            engine, "config", "specs", budget, "groups"
        )
    return result, plan


def test_a_kv_cache_that_fits_keeps_the_reservation():
    engine = _engine(released=[3 * GiB])

    result, plan = _plan(engine, ["configs"], [1 * GiB])

    assert result == "configs"
    plan.assert_called_once_with("config", "specs", [1 * GiB], "groups")
    engine.model_executor.collective_rpc.assert_not_called()
    assert engine.available_gpu_memory_for_kv_cache == -1


def test_a_kv_cache_that_does_not_fit_is_planned_with_the_released_budget():
    engine = _engine(released=[3 * GiB, 3 * GiB])
    too_small = InsufficientKVCacheMemoryError("too small")

    result, plan = _plan(engine, [too_small, "configs"], [-1 * GiB, -1 * GiB])

    assert result == "configs"
    engine.model_executor.collective_rpc.assert_called_once_with(
        "release_eager_step_reservation"
    )
    plan.assert_called_with("config", "specs", [3 * GiB, 3 * GiB], "groups")
    assert engine.available_gpu_memory_for_kv_cache == 3 * GiB


def test_nothing_to_release_keeps_the_original_error():
    engine = _engine(released=[None])
    too_small = InsufficientKVCacheMemoryError("too small")

    with pytest.raises(InsufficientKVCacheMemoryError, match="too small"):
        _plan(engine, [too_small, "configs"], [1 * GiB])


def test_a_released_budget_that_is_still_too_small_fails():
    engine = _engine(released=[1 * GiB])
    plans = [
        InsufficientKVCacheMemoryError("with the reservation"),
        InsufficientKVCacheMemoryError("without the reservation"),
    ]

    with pytest.raises(InsufficientKVCacheMemoryError, match="without the reservation"):
        _plan(engine, plans, [-1 * GiB])


def test_other_planning_errors_do_not_release_the_reservation():
    engine = _engine(released=[3 * GiB])

    with pytest.raises(ValueError, match="bad groups"):
        _plan(engine, [ValueError("bad groups")], [1 * GiB])

    engine.model_executor.collective_rpc.assert_not_called()


@pytest.mark.parametrize(
    "available,needed,message",
    [
        (0, 1 * GiB, "No available memory"),
        (1 * GiB, 2 * GiB, "To serve at least one request"),
    ],
)
def test_both_memory_checks_raise_the_error_the_engine_handles(
    available: int, needed: int, message: str
):
    with pytest.raises(InsufficientKVCacheMemoryError, match=message):
        _check_enough_kv_cache_memory(
            available, lambda: needed, 1024, lambda memory: 0, "test hint"
        )
