# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""External-store cache-hit coordinator for MooncakeStoreConnector."""

from collections.abc import Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, NamedTuple, cast

from vllm.distributed.kv_transfer.kv_connector.reuse_policy import (
    ReuseOptions,
    closure_alignment,
    closure_period_at_alignment,
    generation_boundaries,
    snap_to_closure,
)
from vllm.utils.math_utils import cdiv
from vllm.v1.core.block_pool import BlockPool
from vllm.v1.core.kv_cache_coordinator import replay_boundaries
from vllm.v1.core.kv_cache_utils import (
    BlockHash,
    KVCacheBlock,
    eagle_proof_margin,
    resolve_dcp_kv_cache_spec,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    SingleTypeKVCacheManager,
)
from vllm.v1.kv_cache_interface import (
    FullAttentionSpec,
    KVCacheConfig,
    KVCacheGroupSpec,
    KVCacheSpec,
    MambaSpec,
    SlidingWindowSpec,
    UniformTypeKVCacheSpecs,
)
from vllm.v1.kv_cache_spec_registry import KVCacheSpecRegistry

if TYPE_CHECKING:
    from vllm.config import VllmConfig


class StoreSpecGroup(NamedTuple):
    spec: KVCacheSpec
    group_ids: list[int]
    manager_cls: type[SingleTypeKVCacheManager]
    use_eagle: bool


class ExternalCachedBlockPool:
    """Duck-typed BlockPool backed by a ``(group_id, hash)`` exists set."""

    def __init__(
        self,
        hash_block_size: int,
        exists: set[tuple[int, bytes]] | None = None,
    ) -> None:
        # ``exists=None`` is used on the recv side where hit_length is already
        # determined and we just want each spec's manager to apply its own mask.
        self._exists = exists
        self.hash_block_size = hash_block_size
        self.null_block = KVCacheBlock(block_id=0)
        # Dummy ID 1 for present block for duck-typing.
        self._present_block = KVCacheBlock(block_id=1)

    def get_cached_block(
        self,
        block_hash: BlockHash,
        group_ids: list[int],
    ) -> list[KVCacheBlock] | None:
        # Mirrors BlockPool.get_cached_block: hit only when every group_id
        # (groups sharing a spec) has the hash cached.
        if self._exists is None:
            return [self._present_block] * len(group_ids)
        h = bytes(block_hash)
        if all((g, h) in self._exists for g in group_ids):
            return [self._present_block] * len(group_ids)
        return None

    def contains(self, group_id: int, block_hash: BlockHash) -> bool:
        """Return whether a group has a loadable key for this hash."""
        return (
            self._exists is not None and (group_id, bytes(block_hash)) in self._exists
        )


class MooncakeStoreCoordinator:
    """Mirror of ``HybridKVCacheCoordinator.find_longest_cache_hit`` over an
    ``ExternalCachedBlockPool``."""

    def __init__(
        self,
        kv_cache_groups: list[KVCacheGroupSpec],
        scheduler_block_size: int,
        hash_block_size: int,
        use_eagle: bool = False,
        retention_interval: int | None = None,
        enable_partial_hash_hits: bool = False,
        num_hash_lookahead_tokens: int = 0,
        reuse_options: ReuseOptions | None = None,
    ) -> None:
        # Match core's alignment requirements for prefix-cacheable groups.
        assert all(
            g.kv_cache_spec.block_size % hash_block_size == 0
            for g in kv_cache_groups
            if g.kv_cache_spec.prefix_cacheable
        ), "block_size must be divisible by hash_block_size"
        assert scheduler_block_size % hash_block_size == 0, (
            f"scheduler_block_size ({scheduler_block_size}) must be a multiple of "
            f"hash_block_size ({hash_block_size})"
        )
        assert all(
            scheduler_block_size % g.kv_cache_spec.block_size == 0
            for g in kv_cache_groups
            if g.kv_cache_spec.prefix_cacheable
        ), "scheduler_block_size must be a multiple of each group's block_size"
        self.kv_cache_groups = kv_cache_groups
        self.mamba_group_ids = {
            group_id
            for group_id, group in enumerate(kv_cache_groups)
            if isinstance(_unwrap_spec(group.kv_cache_spec), MambaSpec)
        }
        self.hash_block_size = hash_block_size
        self.lcm_block_size = scheduler_block_size
        # Core's decision: whether hits land on the hash unit, below the block.
        self.enable_partial_hash_hits = enable_partial_hash_hits
        # Lookahead hashes key the drafter's KV past each block, so no group
        # drops its trailing block.
        self.use_eagle = use_eagle and not num_hash_lookahead_tokens
        self.num_hash_lookahead_tokens = num_hash_lookahead_tokens
        # Mirror vLLM core's KVCacheCoordinator.retention_interval.
        self.retention_interval = retention_interval
        self.reuse_options = reuse_options or ReuseOptions()
        self._verify_and_split_kv_cache_groups()

    @classmethod
    def from_kv_cache_config(
        cls,
        kv_cache_config: KVCacheConfig,
        vllm_config: "VllmConfig",
        scheduler_block_size: int,
        hash_block_size: int,
    ) -> "MooncakeStoreCoordinator":
        """Build the coordinator the connector's scheduler and workers share.

        Specs are DCP-resolved, so a block spans the tokens of one block-table
        entry. Partial hits follow core's hit alignment, which checks every KV
        cache group and its manager, not only the groups the store transfers;
        unset (a config the engine core did not resolve) keeps hits on the
        block.
        """
        dcp_world_size = vllm_config.parallel_config.decode_context_parallel_size
        spec_config = vllm_config.speculative_config
        alignment = kv_cache_config.cache_hit_alignment_tokens
        kv_transfer_config = vllm_config.kv_transfer_config
        return cls(
            [
                replace(
                    group,
                    kv_cache_spec=resolve_dcp_kv_cache_spec(
                        group.kv_cache_spec, dcp_world_size
                    ),
                )
                for group in kv_cache_config.prefix_cacheable_groups
            ],
            scheduler_block_size,
            hash_block_size,
            use_eagle=spec_config is not None and spec_config.use_eagle_block_drop(),
            num_hash_lookahead_tokens=vllm_config.num_hash_lookahead_tokens,
            retention_interval=kv_cache_config.prefix_cache_retention_interval,
            enable_partial_hash_hits=(
                alignment is not None and alignment < scheduler_block_size
            ),
            reuse_options=ReuseOptions.from_extra_config(
                kv_transfer_config.kv_connector_extra_config
                if kv_transfer_config is not None
                else None
            ),
        )

    def align_lookup_length(self, length: int) -> int:
        alignment = (
            self.hash_block_size
            if self.enable_partial_hash_hits
            else self.lcm_block_size
        )
        return length // alignment * alignment

    def _verify_and_split_kv_cache_groups(self) -> None:
        """Group matching specs, omitting groups closed at every hit boundary."""
        prefix_cacheable = [
            i
            for i, g in enumerate(self.kv_cache_groups)
            if g.kv_cache_spec.prefix_cacheable
        ]
        closure_periods: dict[int, int] = {}
        if self.reuse_options.skip_closed_groups:
            for i in prefix_cacheable:
                period = closure_period_at_alignment(
                    _unwrap_spec(self.kv_cache_groups[i].kv_cache_spec),
                    self.lcm_block_size,
                )
                if period is not None:
                    closure_periods[i] = period
            if len(closure_periods) == len(prefix_cacheable):
                # Some group has to carry the hit.
                closure_periods = {}
        # Groups whose windowed state is consumed at every hit boundary: never
        # stored, looked up or loaded; hits snap to closure_alignment_tokens.
        self.closed_group_ids = frozenset(closure_periods)
        self.closure_alignment_tokens = closure_alignment(closure_periods.values())
        attention_groups: list[StoreSpecGroup] = []
        for i, g in enumerate(self.kv_cache_groups):
            # Skip groups that opt out of prefix caching (e.g. GLM-5.3-Flash
            # kpool tail): per-request scratch, never shareable, so they must
            # not participate in hit lookup. Mirrors core's
            # KVCacheCoordinator.verify_and_split_kv_cache_groups.
            if not g.kv_cache_spec.prefix_cacheable or i in self.closed_group_ids:
                continue
            spec = _coverage_spec(g.kv_cache_spec)
            manager_cls = KVCacheSpecRegistry.get_manager_class(spec)
            assert manager_cls is not None, (
                f"No manager registered for KVCacheSpec {spec}"
            )
            drops_eagle_block = g.is_eagle_group and not self.num_hash_lookahead_tokens
            for idx, group in enumerate(attention_groups):
                if group.spec == spec:
                    assert manager_cls is group.manager_cls
                    group.group_ids.append(i)
                    if drops_eagle_block and not group.use_eagle:
                        attention_groups[idx] = group._replace(use_eagle=True)
                    break
            else:
                attention_groups.append(
                    StoreSpecGroup(spec, [i], manager_cls, drops_eagle_block)
                )
        # Full attention first (matches upstream convergence ordering).
        attention_groups.sort(key=lambda g: not isinstance(g.spec, FullAttentionSpec))
        # Conservatively flag all groups when use_eagle is set but none is flagged.
        if self.use_eagle and not any(g.use_eagle for g in attention_groups):
            attention_groups = [g._replace(use_eagle=True) for g in attention_groups]
        self.attention_groups = attention_groups
        # Apply the merged spec group's Eagle setting to each member's masks.
        self.eagle_group_ids = {
            gid for g in attention_groups if g.use_eagle for gid in g.group_ids
        }
        self.eagle_proof_margin_by_group = {
            gid: eagle_proof_margin(
                group.spec.block_size,
                self.hash_block_size,
                self.enable_partial_hash_hits
                and group.manager_cls.supports_fine_grained_hash_lookup,
            )
            for group in attention_groups
            if group.use_eagle and not isinstance(group.spec, MambaSpec)
            for gid in group.group_ids
        }

    def find_longest_cache_hit(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        cached_block_pool: ExternalCachedBlockPool,
        *,
        apply_eagle: bool = True,
    ) -> tuple[tuple[list[bool], ...], int]:
        """Returns ``(load_mask_per_group, hit_length)``. ``mask[g][i]`` is True iff
        group ``g`` populates physical block ``i`` (e.g. SWA and Mamba tail-only);
        recv-side callers skip False slots.

        ``apply_eagle`` controls whether the per-spec ``use_eagle`` last-block
        pop is applied. Lookup callers want it (the drafter requires recomputing
        the last block); load-mask callers must not, because ``token_len``
        already reflects the eagle-pruned hit length and a second pop would
        leave the trailing block unloaded.
        """
        blocks_per_group, hit_length = self._find_hit_blocks(
            block_hashes, max_length, cached_block_pool, apply_eagle=apply_eagle
        )
        # A closed group stores nothing, so a hit may only end where every
        # closed group is closed.
        while hit_length:
            snapped = snap_to_closure(hit_length, self.closure_alignment_tokens)
            if snapped == hit_length:
                break
            blocks_per_group, hit_length = self._find_hit_blocks(
                block_hashes, snapped, cached_block_pool, apply_eagle=apply_eagle
            )
        masks = tuple(
            [blk is not cached_block_pool.null_block for blk in blocks]
            for blocks in blocks_per_group
        )
        return masks, hit_length

    def load_mask(
        self,
        block_hashes: Sequence[BlockHash],
        token_len: int,
    ) -> tuple[list[bool], ...]:
        """Per-group load masks: ``mask[g][i]`` is True iff group ``g``'s
        spec would populate physical block ``i`` at length ``token_len``
        (e.g. SWA / Mamba tail-only).
        """
        # Lookup has already applied Eagle's last-block drop.
        masks, _ = self.find_longest_cache_hit(
            block_hashes,
            token_len,
            ExternalCachedBlockPool(self.hash_block_size),
            apply_eagle=False,
        )
        return masks

    def store_mask(
        self,
        aligned_token_len: int,
        start_token: int = 0,
        num_prompt_tokens: int | None = None,
        generation_prompt_tokens: int | None = None,
    ) -> tuple[list[bool] | None, ...]:
        """Per-group store masks for the suffix starting at ``start_token``.

        ``mask[g][i]`` is True iff the i-th physical block of group ``g`` *after*
        ``start_token`` should be written to the store so a future cache hit
        can consume it. ``None`` is the all-True sentinel for the suffix.

        Reuses the engine's ``SingleTypeKVCacheManager.reachable_block_mask``
        so the store retains exactly the blocks the local prefix cache would,
        plus, given the request's prompt length as ``generation_prompt_tokens``,
        the sliding-window checkpoints of its generated region
        (``retain_generation_end``, see ``store_masks``).

        Mamba groups are all-False; checkpoint block IDs arrive through
        ``SchedulerOutput.kv_connector_block_state.boundary_state_offloads``.
        Closed groups (``skip_closed_groups``) are all-False as well.
        """
        return self.store_masks(
            [(start_token, aligned_token_len)] * len(self.kv_cache_groups),
            num_prompt_tokens=num_prompt_tokens,
            generation_prompt_tokens=generation_prompt_tokens,
        )

    def store_masks(
        self,
        ranges: Sequence[tuple[int, int]],
        num_prompt_tokens: int | None = None,
        generation_prompt_tokens: int | None = None,
    ) -> tuple[list[bool] | None, ...]:
        """Like ``store_mask``, over a ``(start_token, end_token)`` range per
        group (see ``store_start``).

        Under a retention interval and ``retain_generation_end``, a sliding-
        window group also keeps the window before each aligned boundary past
        ``generation_prompt_tokens`` up to the furthest range end, the
        request's saved length: the GPU frees a window right after decode has
        passed it. Saves end on aligned boundaries, so the part of the next
        boundary's window that a save covers lies in the window of the
        boundary it ends on, and the upcoming boundary needs no window yet.
        """
        generation_window_boundaries: tuple[int, ...] = ()
        if (
            generation_prompt_tokens is not None
            and self.retention_interval is not None
            and self.reuse_options.retain_generation_end
        ):
            generation_window_boundaries = generation_boundaries(
                generation_prompt_tokens,
                max((end for _, end in ranges), default=0),
                self.lcm_block_size,
                include_upcoming=False,
            )
        return self._reachable_masks(
            ranges,
            retention_interval=self.retention_interval,
            num_prompt_tokens=num_prompt_tokens,
            exclude_mamba=True,
            generation_window_boundaries=generation_window_boundaries,
        )

    def store_start(
        self,
        group_id: int,
        save_start: int,
        token_len: int,
        generation_prompt_tokens: int | None,
    ) -> int:
        """First token of group ``group_id`` that a save up to ``token_len``
        resuming at ``save_start`` covers.

        That is ``save_start``, except on the first save past the prompt for a
        sliding-window group under ``retain_generation_end``: the window before
        the first generation boundary may start in chunks earlier saves passed
        over, before that boundary was known, so the save starts there. The
        save reads the current block table, so a chunk the GPU has freed since
        is a null block and is skipped.
        """
        if (
            generation_prompt_tokens is None
            or self.retention_interval is None
            or not self.reuse_options.retain_generation_end
            or save_start > generation_prompt_tokens
            or group_id in self.closed_group_ids
        ):
            return save_start
        spec = _coverage_spec(self.kv_cache_groups[group_id].kv_cache_spec)
        if not isinstance(spec, SlidingWindowSpec):
            return save_start
        boundaries = generation_boundaries(
            generation_prompt_tokens,
            token_len,
            self.lcm_block_size,
            include_upcoming=False,
        )
        if not boundaries:
            return save_start
        block_size = spec.block_size
        window_start_block = max(
            0,
            boundaries[0] // block_size - cdiv(spec.sliding_window - 1, block_size),
        )
        return min(save_start, window_start_block * block_size)

    def lookup_mask(
        self,
        aligned_token_len: int,
    ) -> tuple[list[bool] | None, ...]:
        """Per-group lookup masks.

        ``mask[g][i]`` is True iff physical block ``i`` of group ``g`` should be
        looked up as an aligned hit boundary. ``None`` is the all-True
        sentinel. Closed groups are never looked up.
        """
        return self._reachable_masks(
            [(0, aligned_token_len)] * len(self.kv_cache_groups),
            retention_interval=None,
            num_prompt_tokens=None,
        )

    def _reachable_masks(
        self,
        ranges: Sequence[tuple[int, int]],
        *,
        retention_interval: int | None,
        num_prompt_tokens: int | None,
        exclude_mamba: bool = False,
        generation_window_boundaries: tuple[int, ...] = (),
    ) -> tuple[list[bool] | None, ...]:
        mask_alignment = (
            self.hash_block_size
            if self.enable_partial_hash_hits
            else self.lcm_block_size
        )
        assert len(ranges) == len(self.kv_cache_groups)
        for _, end_token in ranges:
            assert end_token % mask_alignment == 0, (
                f"aligned_token_len ({end_token}) must be a multiple of "
                f"{mask_alignment}"
            )
        reachable_boundaries = (
            ()
            if num_prompt_tokens is None
            else replay_boundaries(
                num_prompt_tokens,
                self.lcm_block_size,
                use_eagle=bool(self.eagle_group_ids),
            )
        )
        masks: list[list[bool] | None] = []
        for g_idx, (g, (start_token, end_token)) in enumerate(
            zip(self.kv_cache_groups, ranges)
        ):
            spec = _coverage_spec(g.kv_cache_spec)
            end_block = end_token // spec.block_size
            start_block = min(end_block, max(0, cdiv(start_token, spec.block_size)))
            if g_idx in self.closed_group_ids or (
                exclude_mamba and isinstance(spec, MambaSpec)
            ):
                masks.append([False] * (end_block - start_block))
                continue
            manager_cls = KVCacheSpecRegistry.get_manager_class(spec)
            assert manager_cls is not None
            use_eagle = g_idx in self.eagle_group_ids
            group_boundaries = reachable_boundaries
            if generation_window_boundaries and isinstance(spec, SlidingWindowSpec):
                group_boundaries += generation_window_boundaries
            mask = manager_cls.reachable_block_mask(
                start_block=start_block,
                end_block=end_block,
                alignment_tokens=self.lcm_block_size,
                kv_cache_spec=spec,
                use_eagle=use_eagle,
                retention_interval=retention_interval,
                reachable_boundaries=group_boundaries,
                # ``spec`` is already DCP-resolved (worker.py applies
                # resolve_dcp_kv_cache_spec) and ``end_block`` is indexed in
                # that scaled block size, so the mask must not scale again.
                dcp_world_size=1,
            )
            if mask is not None:
                assert len(mask) == end_block - start_block
            masks.append(mask)
        return tuple(masks)

    def _find_hit_blocks(
        self,
        block_hashes: Sequence[BlockHash],
        max_length: int,
        cached_block_pool: ExternalCachedBlockPool,
        *,
        apply_eagle: bool = True,
    ) -> tuple[tuple[list[KVCacheBlock], ...], int]:
        """Converge registered managers' hits as in HybridKVCacheCoordinator."""
        alignment_tokens = (
            self.hash_block_size
            if self.enable_partial_hash_hits
            else self.lcm_block_size
        )
        if len(self.attention_groups) == 1:
            spec, group_ids, manager_cls, group_eagle = self.attention_groups[0]
            hit_blocks, hit_length = manager_cls.find_longest_cache_hit(
                block_hashes=block_hashes,  # type: ignore[arg-type]
                max_length=max_length,
                kv_cache_group_ids=group_ids,
                block_pool=cast(BlockPool, cached_block_pool),
                kv_cache_spec=spec,
                drop_eagle_block=apply_eagle and group_eagle,
                alignment_tokens=alignment_tokens,
            )
            num_groups = len(self.kv_cache_groups)
            blocks_by_group: list[list[KVCacheBlock]] = [[] for _ in range(num_groups)]
            for gid, blks in zip(group_ids, hit_blocks, strict=True):
                blocks_by_group[gid] = blks
            return tuple(blocks_by_group), hit_length

        num_groups = len(self.kv_cache_groups)
        hit_length = max_length
        hit_blocks_by_group: list[list[KVCacheBlock] | None] = [None] * num_groups
        hit_length_by_group: list[int] = [0] * num_groups

        is_simple_hybrid = len(self.attention_groups) == 2 and isinstance(
            self.attention_groups[0].spec, FullAttentionSpec
        )
        eagle_verified: set[int] = set()

        while True:
            curr_hit_length = hit_length

            for idx, (spec, group_ids, manager_cls, group_eagle) in enumerate(
                self.attention_groups
            ):
                first_group_id = group_ids[0]
                cached = hit_blocks_by_group[first_group_id]
                if isinstance(spec, FullAttentionSpec) and cached is not None:
                    curr_hit_length = min(
                        curr_hit_length, hit_length_by_group[first_group_id]
                    )
                    continue

                drop_eagle_block = (
                    apply_eagle and group_eagle and idx not in eagle_verified
                )
                _max_length = curr_hit_length
                # No eagle peek margin for a recurrent (Mamba) group: its finder
                # never drops a block, so a widened bound would match past the
                # attention-verified hit and resume from speculative state (#43559).
                if drop_eagle_block and not isinstance(spec, MambaSpec):
                    eagle_margin = eagle_proof_margin(
                        spec.block_size,
                        self.hash_block_size,
                        self.enable_partial_hash_hits
                        and manager_cls.supports_fine_grained_hash_lookup,
                    )
                    _max_length = min(
                        curr_hit_length + eagle_margin,
                        len(block_hashes) * self.hash_block_size,
                    )
                hit_blocks, _new_hit_length = manager_cls.find_longest_cache_hit(
                    block_hashes=block_hashes,  # type: ignore[arg-type]
                    max_length=_max_length,
                    kv_cache_group_ids=group_ids,
                    block_pool=cast(BlockPool, cached_block_pool),
                    kv_cache_spec=spec,
                    drop_eagle_block=drop_eagle_block,
                    alignment_tokens=alignment_tokens,
                )
                if drop_eagle_block:
                    eagle_verified.add(idx)
                elif _new_hit_length < curr_hit_length:
                    eagle_verified.clear()
                curr_hit_length = _new_hit_length
                for gid, blocks in zip(group_ids, hit_blocks, strict=True):
                    hit_blocks_by_group[gid] = blocks
                    hit_length_by_group[gid] = _new_hit_length

            if curr_hit_length >= hit_length:
                break
            hit_length = curr_hit_length
            if is_simple_hybrid:
                break

        # Truncate full-attention hit_blocks to final converged length;
        # other specs already trim themselves inside their hit logic. cdiv keeps
        # the partial tail block when hit_length is not block-aligned.
        for group in self.attention_groups:
            if not isinstance(group.spec, FullAttentionSpec):
                continue
            num_blocks = cdiv(hit_length, group.spec.block_size)
            for group_id in group.group_ids:
                full_blks = hit_blocks_by_group[group_id]
                assert full_blks is not None
                del full_blks[num_blocks:]
                hit_length_by_group[group_id] = hit_length

        return (
            tuple(blks if blks is not None else [] for blks in hit_blocks_by_group),
            hit_length,
        )


def _unwrap_spec(spec: KVCacheSpec) -> KVCacheSpec:
    if isinstance(spec, UniformTypeKVCacheSpecs):
        return next(iter(spec.kv_cache_specs.values()))
    return spec


def _coverage_spec(spec: KVCacheSpec) -> KVCacheSpec:
    """The spec whose window covers every block an external hit restores.

    An external SWA hit allocates the MTP re-prefill tail
    (``extra_retained_tokens``) below the window, so lookup, load and store
    must cover it too, as the offloading connector does.
    """
    spec = _unwrap_spec(spec)
    if isinstance(spec, SlidingWindowSpec) and spec.extra_retained_tokens:
        return replace(
            spec,
            sliding_window=spec.sliding_window + spec.extra_retained_tokens,
            extra_retained_tokens=0,
        )
    return spec
