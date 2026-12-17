# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for the reuse rules shared by OffloadingConnector and MooncakeStore."""

import pytest
import torch

from vllm.distributed.kv_transfer.kv_connector.reuse_policy import (
    ReuseOptions,
    closure_alignment,
    closure_period_at_alignment,
    parse_bool_option,
    snap_to_closure,
)
from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, True),
        (False, False),
        (1, True),
        (0, False),
        ("true", True),
        ("False", False),
        (" yes ", True),
        ("off", False),
        ("1", True),
        ("0", False),
    ],
)
def test_parse_bool_option(value, expected):
    assert parse_bool_option({"opt": value}, "opt", not expected) is expected


@pytest.mark.parametrize("extra_config", [None, {}, {"opt": None}, {"other": True}])
@pytest.mark.parametrize("default", [False, True])
def test_parse_bool_option_default(extra_config, default):
    assert parse_bool_option(extra_config, "opt", default) is default


@pytest.mark.parametrize("value", [2, -1, 1.0, "maybe", "", [True]])
def test_parse_bool_option_rejects_other_values(value):
    with pytest.raises(ValueError, match="opt"):
        parse_bool_option({"opt": value}, "opt", False)


def test_reuse_options_from_extra_config():
    assert ReuseOptions.from_extra_config(None) == ReuseOptions()
    assert not ReuseOptions.from_extra_config({}).skip_closed_groups
    assert ReuseOptions.from_extra_config({"skip_closed_groups": "on"}) == (
        ReuseOptions(skip_closed_groups=True)
    )
    with pytest.raises(ValueError, match="skip_closed_groups"):
        ReuseOptions.from_extra_config({"skip_closed_groups": "sometimes"})


def _sliding_window_spec(closure_period: int | None) -> SlidingWindowSpec:
    return SlidingWindowSpec(
        block_size=2,
        num_kv_heads=1,
        head_size=1,
        dtype=torch.float32,
        sliding_window=4,
        closure_period=closure_period,
    )


@pytest.mark.parametrize(
    ("closure_period", "alignment_tokens", "expected"),
    [
        (8, 16, 8),
        (16, 16, 16),
        (3, 16, None),
        (32, 16, None),
        (None, 16, None),
        (8, None, None),
    ],
)
def test_closure_period_at_alignment(closure_period, alignment_tokens, expected):
    spec = _sliding_window_spec(closure_period)
    assert closure_period_at_alignment(spec, alignment_tokens) == expected


def test_closure_period_at_alignment_needs_a_sliding_window():
    spec = FullAttentionSpec(
        block_size=16, num_kv_heads=1, head_size=1, dtype=torch.float32
    )
    assert closure_period_at_alignment(spec, 16) is None


def test_closure_alignment_and_snap():
    assert closure_alignment([]) is None
    assert closure_alignment([None, None]) is None
    assert closure_alignment([None, 4, 8]) == 8
    assert closure_alignment([4, 6]) == 12
    assert snap_to_closure(30, 8) == 24
    assert snap_to_closure(24, 8) == 24
    assert snap_to_closure(30, None) == 30
