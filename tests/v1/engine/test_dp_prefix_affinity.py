# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Prefix-cache-aware DP load balancing.

Per-rank prefix caches are isolated, so the DP router decides whether a
request's cached prefix can hit at all. These tests pin the routing policy:
follow the deepest predicted prefix match while load stays within the slack,
fall back to pure load-based routing otherwise.
"""

from collections import Counter

import pytest

from vllm import SamplingParams
from vllm.v1.engine import EngineCoreRequest
from vllm.v1.engine.core_client import DPLBAsyncMPClient
from vllm.v1.engine.prefix_affinity import PrefixAffinityTable

BLOCK = 16


def _make_request(
    prompt: list[int],
    request_id: str = "req-1",
    cache_salt: str | None = None,
    data_parallel_rank: int | None = None,
) -> EngineCoreRequest:
    return EngineCoreRequest(
        request_id=request_id,
        external_req_id=request_id,
        prompt_token_ids=prompt,
        mm_features=None,
        sampling_params=SamplingParams(max_tokens=1),
        pooling_params=None,
        arrival_time=0.0,
        lora_request=None,
        cache_salt=cache_salt,
        data_parallel_rank=data_parallel_rank,
    )


@pytest.fixture
def should_do_global_cleanup_after_test() -> bool:
    """These unit tests never initialize distributed state or use a GPU."""
    return False


def _make_client(
    num_engines: int = 4,
    counts: list[list[float]] | None = None,
    affinity: PrefixAffinityTable | None = None,
) -> DPLBAsyncMPClient:
    client = object.__new__(DPLBAsyncMPClient)
    client.core_engines = [i.to_bytes(2, "little") for i in range(num_engines)]
    client.lb_engines = counts or [[0, 0, 0.0] for _ in range(num_engines)]
    client.client_count = 1
    client.client_index = 0
    client.eng_start_index = 0
    client.reqs_in_flight = {}
    client.streaming_reqs = set()
    client.engine_inflight = Counter()
    client.prefix_affinity = affinity
    return client


def _route(client: DPLBAsyncMPClient, request: EngineCoreRequest) -> int:
    return int.from_bytes(client.get_core_engine_for_request(request), "little")


def test_table_hashes_full_blocks_only_and_key_separation():
    table = PrefixAffinityTable(num_engines=2, block_size=BLOCK)
    assert table.request_hashes(list(range(BLOCK - 1)), None, None) == []
    base = table.request_hashes(list(range(BLOCK * 2 + 3)), None, None)
    assert len(base) == 2
    assert table.request_hashes(list(range(BLOCK * 2 + 3)), None, None) == base
    assert table.request_hashes(list(range(BLOCK * 2)), "salt", None) != base
    assert table.request_hashes(list(range(BLOCK * 2)), None, "lora") != base


def test_table_match_depth_and_lru_eviction():
    table = PrefixAffinityTable(num_engines=2, block_size=BLOCK, table_blocks=4)
    long_hashes = table.request_hashes(list(range(BLOCK * 3)), None, None)
    table.record(1, long_hashes)
    assert table.best_engine(long_hashes) == (1, 3)
    # A shared two-block prefix matches at depth 2.
    prefix = table.request_hashes(list(range(BLOCK * 2)) + [999] * BLOCK, None, None)
    assert table.best_engine(prefix) == (1, 2)
    # Recording two more chains overflows table_blocks=4 and evicts the
    # oldest hashes first.
    other = table.request_hashes([7] * BLOCK * 2, None, None)
    table.record(1, other)
    assert table.best_engine(long_hashes)[1] < 3
    assert table.best_engine(other) == (1, 2)


def test_routing_unchanged_when_affinity_disabled():
    counts = [[3, 3, 0.0], [1, 1, 0.0], [4, 4, 0.0], [5, 5, 0.0]]
    client = _make_client(counts=[c[:] for c in counts], affinity=None)
    assert _route(client, _make_request(list(range(BLOCK * 2)))) == 1


def test_repeat_prefix_routes_to_same_engine():
    table = PrefixAffinityTable(num_engines=4, block_size=BLOCK)
    client = _make_client(affinity=table)
    prompt = list(range(BLOCK * 2))
    first = _route(client, _make_request(prompt, "req-1"))
    # Make a different engine strictly less loaded; the repeat (longer,
    # same prefix) must still follow the affinity within the slack.
    for row in client.lb_engines:
        row[0], row[1] = 2, 2
    client.lb_engines[(first + 1) % 4][0] = 0
    client.lb_engines[(first + 1) % 4][1] = 0
    repeat = _route(client, _make_request(prompt + [7] * BLOCK, "req-2"))
    assert repeat == first


def test_affinity_gives_way_when_engine_overloaded():
    table = PrefixAffinityTable(num_engines=4, block_size=BLOCK, slack_abs=4.0)
    client = _make_client(affinity=table)
    prompt = list(range(BLOCK * 2))
    first = _route(client, _make_request(prompt, "req-1"))
    # Load the affine engine far beyond min_score + slack.
    client.lb_engines[first][0] = 50
    client.lb_engines[first][1] = 50
    routed = _route(client, _make_request(prompt, "req-2"))
    assert routed != first


def test_explicit_dp_rank_wins_and_records_affinity():
    table = PrefixAffinityTable(num_engines=4, block_size=BLOCK)
    client = _make_client(affinity=table)
    prompt = list(range(BLOCK * 2))
    pinned = _route(client, _make_request(prompt, "req-1", data_parallel_rank=2))
    assert pinned == 2
    follow = _route(client, _make_request(prompt, "req-2"))
    assert follow == 2


def test_salt_separates_identical_prompts():
    table = PrefixAffinityTable(num_engines=4, block_size=BLOCK)
    client = _make_client(affinity=table)
    prompt = list(range(BLOCK * 2))
    a = _route(client, _make_request(prompt, "req-1", cache_salt="a"))
    # Identical tokens but different salt must not follow engine `a`
    # just because of affinity: with balanced loads it takes the
    # load/rotation path. Route it while `a` is loaded so following the
    # affinity would be visible.
    client.lb_engines[a][0] = 6
    b = _route(client, _make_request(prompt, "req-2", cache_salt="b"))
    assert b != a
