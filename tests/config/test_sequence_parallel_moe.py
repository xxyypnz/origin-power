# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Sequence-parallel MoE: on by itself with DP>1, opt-in at DP=1."""

import logging

import pytest

from vllm.config import ParallelConfig
from vllm.config.utils import hash_config


def _config(**overrides) -> ParallelConfig:
    kwargs = dict(
        tensor_parallel_size=8,
        enable_expert_parallel=True,
        all2all_backend="allgather_reducescatter",
        distributed_executor_backend="mp",
    )
    kwargs.update(overrides)
    return ParallelConfig(**kwargs)


@pytest.mark.parametrize(
    "backend", ["allgather_reducescatter", "deepep_high_throughput"]
)
def test_dp1_tp_ep_is_opt_in(backend):
    config = _config(all2all_backend=backend)
    assert not config.use_sequence_parallel_moe
    assert not config.use_all2all

    config = _config(all2all_backend=backend, enable_sequence_parallel_moe=True)
    assert config.use_sequence_parallel_moe
    # The MoE then dispatches the token shards through the all2all backend.
    assert config.use_all2all


@pytest.mark.parametrize("enable", [False, True])
def test_dp_above_1_is_unchanged(enable):
    config = _config(
        tensor_parallel_size=4,
        data_parallel_size=2,
        enable_sequence_parallel_moe=enable,
    )
    assert config.use_sequence_parallel_moe
    assert config.use_all2all


@pytest.mark.parametrize(
    "overrides",
    [
        dict(enable_expert_parallel=False),
        dict(tensor_parallel_size=1),
        dict(pipeline_parallel_size=2),
        dict(all2all_backend="flashinfer_nvlink_two_sided"),
    ],
    ids=["no-ep", "tp1", "pp2", "unsupported-backend"],
)
def test_switch_without_its_prerequisites_does_nothing(overrides, caplog):
    with caplog.at_level(logging.WARNING):
        config = _config(enable_sequence_parallel_moe=True, **overrides)
    assert not config.use_sequence_parallel_moe
    assert "enable_sequence_parallel_moe has no effect" in caplog.text


def test_switch_enters_the_config_hash():
    assert hash_config(_config()) != hash_config(
        _config(enable_sequence_parallel_moe=True)
    )


@pytest.mark.parametrize(
    "module",
    ["vllm.models.deepseek_v4.nvidia.model", "vllm.models.deepseek_v41.nvidia.model"],
)
@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        (dict(), False),
        (dict(enable_sequence_parallel_moe=True), True),
        # Where ParallelConfig says the switch has no effect, the model must not
        # shard its layers either.
        (
            dict(
                enable_sequence_parallel_moe=True,
                all2all_backend="flashinfer_nvlink_two_sided",
            ),
            False,
        ),
        # DP>1 shards regardless of the switch, as before.
        (dict(tensor_parallel_size=4, data_parallel_size=2), True),
    ],
    ids=["dp1", "dp1-switch", "dp1-switch-unsupported-backend", "dp2"],
)
def test_dsv4_layers_follow_the_switch(module, overrides, expected):
    from types import SimpleNamespace

    model = pytest.importorskip(module)
    vllm_config = SimpleNamespace(
        parallel_config=_config(**overrides),
        kernel_config=SimpleNamespace(moe_backend=None),
    )
    assert model._use_sequence_parallel(vllm_config) is expected
