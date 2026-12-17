# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Client-side prefix-affinity table for DP internal load balancing.

Each DP rank keeps a fully isolated prefix cache (its own ``BlockPool``; block
hashes never cross ranks), so the engine a request is routed to decides
whether its cached prefix can hit at all. The internal DP load balancer
historically scored engines purely by queue depth, scattering multi-turn
conversations across ranks and losing nearly all prefix reuse.

``PrefixAffinityTable`` tracks, per engine, a bounded LRU set of block-chain
hashes for the prompts this client has routed there. The hashes are
client-local and never compared with the engine's own block hashes (which are
process-local by construction), so any self-consistent hash works. Only two
properties mirror the engine's hashing so that predicted hits correspond to
real ones: the granularity (full ``block_size`` blocks; partial trailing
blocks never hit) and the distinguishing keys (``cache_salt`` and the LoRA
adapter, which the engine mixes into its block hashes).

The router prefers the engine with the deepest predicted prefix match unless
that engine's load score exceeds the minimum score by more than a slack
(``slack_abs + SLACK_FRAC * min_score``), which bounds the load imbalance a
hot prefix can cause.
"""

from collections import OrderedDict

# Fraction of min_score added on top of the absolute slack when deciding
# whether the affinity engine is "close enough" to the least-loaded engine.
SLACK_FRAC = 0.25

# Affinity is decided from at most this many leading blocks per request;
# matching this many blocks already pins the request unambiguously, and it
# bounds hashing cost for very long prompts.
MAX_BLOCKS_PER_REQ = 64


class PrefixAffinityTable:
    """Per-engine bounded LRU of routed prefix block-chain hashes."""

    def __init__(
        self,
        num_engines: int,
        block_size: int,
        table_blocks: int = 16384,
        slack_abs: float = 4.0,
        max_blocks_per_req: int = MAX_BLOCKS_PER_REQ,
    ):
        assert block_size > 0
        self.block_size = block_size
        self.table_blocks = table_blocks
        self.slack_abs = slack_abs
        self.max_blocks_per_req = max_blocks_per_req
        self._tables: list[OrderedDict[int, None]] = [
            OrderedDict() for _ in range(num_engines)
        ]

    def request_hashes(
        self,
        prompt_token_ids: list[int] | None,
        cache_salt: str | None,
        lora_name: str | None,
    ) -> list[int]:
        """Chained hashes of the request's leading full token blocks."""
        bs = self.block_size
        if not prompt_token_ids or len(prompt_token_ids) < bs:
            return []
        num_blocks = min(len(prompt_token_ids) // bs, self.max_blocks_per_req)
        h = hash((cache_salt, lora_name))
        hashes = []
        for i in range(num_blocks):
            h = hash((h, tuple(prompt_token_ids[i * bs : (i + 1) * bs])))
            hashes.append(h)
        return hashes

    def best_engine(self, hashes: list[int]) -> tuple[int, int]:
        """Return (engine_index, match_depth) of the deepest prefix match.

        Returns (-1, 0) when no engine matches the first block. Hashes are
        chained, so matching stops at the first miss.
        """
        best_index, best_depth = -1, 0
        for index, table in enumerate(self._tables):
            depth = 0
            for h in hashes:
                if h not in table:
                    break
                table.move_to_end(h)
                depth += 1
            if depth > best_depth:
                best_index, best_depth = index, depth
        return best_index, best_depth

    def within_slack(self, affinity_score: float, min_score: float) -> bool:
        return affinity_score <= min_score + self.slack_abs + SLACK_FRAC * min_score

    def record(self, engine_index: int, hashes: list[int]) -> None:
        """Record that a request with these block hashes was routed there."""
        if engine_index >= len(self._tables):
            self.resize(engine_index + 1)
        table = self._tables[engine_index]
        for h in hashes:
            if h in table:
                table.move_to_end(h)
            else:
                table[h] = None
        while len(table) > self.table_blocks:
            table.popitem(last=False)

    def resize(self, num_engines: int) -> None:
        """Grow or truncate the per-engine tables (elastic EP scaling)."""
        tables = self._tables
        if num_engines < len(tables):
            del tables[num_engines:]
        else:
            tables.extend(OrderedDict() for _ in range(num_engines - len(tables)))
