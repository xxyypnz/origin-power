# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ulysses head <-> token exchange for tensor-parallel sparse-MLA prefill.

Under tensor parallelism every rank holds ``heads_per_rank`` query heads of each
token. FlashMLA's sparse kernels put 64 (or 128) heads of one token into a CTA,
so with 8 heads per rank (TP8 of a 64-head model) 7/8 of the rows are zero
padding and every rank attends all tokens. The Ulysses exchange regroups the
work by token instead: every rank pushes its heads of q for each token to the
rank that owns the token, the owner runs the kernel with all heads on its
contiguous slice of the tokens, and every rank pulls its own heads of the
output back::

    split = ws.split(num_tokens)
    ws.push_q(q, split)  # local [T, heads_per_rank, q_dim] -> owners' rows
    ws.wait_q()  # every rank's rows have landed
    kernel(ws.owned_q(split), ..., out=ws.owned_out(split))
    ws.pull_out(out, split)  # every owner is done -> local [T, heads_per_rank, o_dim]

The four calls of one exchange must be issued in this order on the same stream,
and the next exchange (the next layer) may start on that stream right after
``pull_out`` without another barrier: a peer pushes again only after it passed
this exchange's ``pull_out`` barrier, which a rank reaches only once its kernel
has finished reading its q buffer; and a rank writes its output buffer again
only after the next ``wait_q`` barrier, which a peer reaches only once it has
finished this pull. The owner needs the KV cache of all tokens, which holds for
MLA (the latent cache is replicated across TP ranks).
"""

from __future__ import annotations

import functools
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from vllm.logger import init_logger
from vllm.triton_utils import tl, triton
from vllm.utils.math_utils import cdiv
from vllm.v1.attention.ops.cp_common import DirectCPWorkspace, direct_cp_enabled

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup

    from vllm.distributed.parallel_state import GroupCoordinator

logger = init_logger(__name__)


@dataclass(frozen=True)
class UlyssesSplit:
    """Contiguous token ownership: rank ``r`` owns the tokens
    ``[start(r), start(r) + rows(r))``; the first ``num_tokens % world_size``
    ranks own one token more than the others."""

    num_tokens: int
    world_size: int

    @property
    def base(self) -> int:
        return self.num_tokens // self.world_size

    @property
    def rem(self) -> int:
        return self.num_tokens % self.world_size

    @property
    def max_rows(self) -> int:
        return self.base + (1 if self.rem else 0)

    def start(self, rank: int) -> int:
        return rank * self.base + min(rank, self.rem)

    def rows(self, rank: int) -> int:
        return self.base + (1 if rank < self.rem else 0)

    def range(self, rank: int) -> tuple[int, int]:
        lo = self.start(rank)
        return lo, lo + self.rows(rank)


@triton.jit(do_not_specialize=["base", "rem"])
def _ulysses_push_kernel(
    src_ptr,
    src_row_stride,
    peer_ptrs,
    dst_row_stride,
    dst_col_offset,
    base,
    rem,
    WORLD: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Program p serves destination rank r = p % WORLD (interleaved so that every
    # NVLink peer is busy at once) and copies the j-th token that r owns:
    # src[start(r) + j, :ROW] -> peer_r[j, dst_col_offset : dst_col_offset + ROW].
    pid = tl.program_id(0)
    r = pid % WORLD
    j = pid // WORLD
    if j < base + (r < rem).to(tl.int32):
        t = r * base + tl.minimum(r, rem) + j
        dst = tl.load(peer_ptrs + r).to(tl.pointer_type(src_ptr.dtype.element_ty))
        src_row = src_ptr + t.to(tl.int64) * src_row_stride
        dst_row = dst + j.to(tl.int64) * dst_row_stride + dst_col_offset
        for c in tl.static_range(0, ROW, BLOCK):
            cols = c + tl.arange(0, BLOCK)
            mask = cols < ROW
            tl.store(dst_row + cols, tl.load(src_row + cols, mask=mask), mask=mask)


@triton.jit(do_not_specialize=["base", "rem"])
def _ulysses_pull_kernel(
    peer_ptrs,
    src_row_stride,
    src_col_offset,
    dst_ptr,
    dst_row_stride,
    base,
    rem,
    WORLD: tl.constexpr,
    ROW: tl.constexpr,
    BLOCK: tl.constexpr,
):
    # Program p reads from owner rank r = p % WORLD the j-th token it owns:
    # peer_r[j, src_col_offset : src_col_offset + ROW] -> dst[start(r) + j, :ROW].
    pid = tl.program_id(0)
    r = pid % WORLD
    j = pid // WORLD
    if j < base + (r < rem).to(tl.int32):
        t = r * base + tl.minimum(r, rem) + j
        src = tl.load(peer_ptrs + r).to(tl.pointer_type(dst_ptr.dtype.element_ty))
        src_row = src + j.to(tl.int64) * src_row_stride + src_col_offset
        dst_row = dst_ptr + t.to(tl.int64) * dst_row_stride
        for c in tl.static_range(0, ROW, BLOCK):
            cols = c + tl.arange(0, BLOCK)
            mask = cols < ROW
            tl.store(dst_row + cols, tl.load(src_row + cols, mask=mask), mask=mask)


def _block(row: int) -> int:
    return min(1024, triton.next_power_of_2(row))


def _same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    # torch.equal is not implemented for every dtype (e.g. fp8) on CUDA.
    return a.shape == b.shape and torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


class UlyssesWorkspace(DirectCPWorkspace):
    """Symmetric q and output buffers of the Ulysses exchange, shared by all
    layers of a model.

    ``q`` and ``out`` are ``[ceil(max_num_tokens / world), num_heads, dim]``
    views of symmetric memory; rank ``r`` writes heads
    ``[r * heads_per_rank, (r + 1) * heads_per_rank)`` of every row it pushes.
    """

    _Q_CHANNEL = 1
    _OUT_CHANNEL = 0

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        max_num_tokens: int,
        heads_per_rank: int,
        q_head_dim: int,
        out_head_dim: int,
        q_dtype: torch.dtype,
        out_dtype: torch.dtype,
    ) -> None:
        super().__init__(group, device, num_ubatches=1)
        if self.world_size < 2:
            raise ValueError("Ulysses exchange requires at least two ranks")
        if min(max_num_tokens, heads_per_rank, q_head_dim, out_head_dim) < 1:
            raise ValueError(
                "Ulysses exchange dimensions must be positive, got "
                f"T={max_num_tokens}, H={heads_per_rank}, "
                f"Dq={q_head_dim}, Do={out_head_dim}"
            )
        self.heads_per_rank = heads_per_rank
        self.num_heads = self.world_size * heads_per_rank
        self.q_head_dim = q_head_dim
        self.out_head_dim = out_head_dim
        self.max_rows = cdiv(max_num_tokens, self.world_size)

        q_storage, q_peer_ptrs = self._allocate(
            (1, self.max_rows, self.num_heads, q_head_dim), q_dtype
        )
        self._q_handle = self._allocations[-1][1]
        out_storage, out_peer_ptrs = self._allocate(
            (1, self.max_rows, self.num_heads, out_head_dim), out_dtype
        )
        self._out_handle = self._allocations[-1][1]
        self.q = q_storage[0]
        self.out = out_storage[0]
        self._q_peer_ptrs = q_peer_ptrs[0].contiguous()
        self._out_peer_ptrs = out_peer_ptrs[0].contiguous()

    def split(self, num_tokens: int) -> UlyssesSplit:
        split = UlyssesSplit(num_tokens, self.world_size)
        if split.max_rows > self.max_rows:
            raise ValueError(
                f"Ulysses exchange got {num_tokens} tokens, more than the "
                f"{self.max_rows * self.world_size} the workspace was sized for"
            )
        return split

    def owned_q(self, split: UlyssesSplit) -> torch.Tensor:
        """``[rows owned by this rank, num_heads, q_head_dim]``, valid after
        ``wait_q``."""
        return self.q[: split.rows(self.rank)]

    def owned_out(self, split: UlyssesSplit) -> torch.Tensor:
        """``[rows owned by this rank, num_heads, out_head_dim]``; the attention
        kernel writes here before ``pull_out``."""
        return self.out[: split.rows(self.rank)]

    def push_q(self, q: torch.Tensor, split: UlyssesSplit) -> None:
        """Write this rank's heads of every token into the owner's q buffer.
        Returns without waiting for the peers; ``wait_q`` does that."""
        self._check_local(q, split, self.q_head_dim, self.q.dtype)
        if split.max_rows == 0:
            return
        row = self.heads_per_rank * self.q_head_dim
        _ulysses_push_kernel[(self.world_size * split.max_rows,)](
            q,
            q.stride(0),
            self._q_peer_ptrs,
            self.num_heads * self.q_head_dim,
            self.rank * row,
            split.base,
            split.rem,
            WORLD=self.world_size,
            ROW=row,
            BLOCK=_block(row),
            num_warps=4,
        )

    def wait_q(self) -> None:
        """Barrier: the q rows of every rank have landed in ``owned_q``."""
        self._q_handle.barrier(channel=self._Q_CHANNEL)

    def pull_out(self, out: torch.Tensor, split: UlyssesSplit) -> None:
        """Barrier until every owner has written ``owned_out``, then read this
        rank's heads of every token into ``out``."""
        self._check_local(out, split, self.out_head_dim, self.out.dtype)
        self._out_handle.barrier(channel=self._OUT_CHANNEL)
        if split.max_rows == 0:
            return
        row = self.heads_per_rank * self.out_head_dim
        _ulysses_pull_kernel[(self.world_size * split.max_rows,)](
            self._out_peer_ptrs,
            self.num_heads * self.out_head_dim,
            self.rank * row,
            out,
            out.stride(0),
            split.base,
            split.rem,
            WORLD=self.world_size,
            ROW=row,
            BLOCK=_block(row),
            num_warps=4,
        )

    def _check_local(
        self, x: torch.Tensor, split: UlyssesSplit, dim: int, dtype: torch.dtype
    ) -> None:
        # Rows may be strided (e.g. the first heads of a padded tensor), but the
        # heads_per_rank * dim elements of one row must be contiguous.
        if (
            x.ndim != 3
            or x.shape[0] != split.num_tokens
            or x.shape[1] != self.heads_per_rank
            or x.shape[2] != dim
            or x.dtype != dtype
            or x.device != self.device
        ):
            raise ValueError(
                "Ulysses exchange expected a "
                f"[{split.num_tokens}, {self.heads_per_rank}, {dim}] {dtype} "
                f"tensor on {self.device}, got {tuple(x.shape)} {x.dtype} on "
                f"{x.device}"
            )
        if x.shape[0] > 0 and (x.stride(2) != 1 or x.stride(1) != dim):
            raise ValueError(
                f"Ulysses exchange needs contiguous rows, got strides {x.stride()}"
            )

    def self_test(self) -> None:
        """Compile the kernels and run one exchange through every peer, so that
        a broken peer mapping fails at startup rather than in a forward pass.
        Must be called on all ranks of the group."""
        split = self.split(self.world_size * 2 + 1)
        n = split.num_tokens
        hl, rank = self.heads_per_rank, self.rank

        def pattern(heads: torch.Tensor, dim: int, dtype: torch.dtype):
            # Small integers are exact in every float dtype down to fp8 e4m3.
            t = torch.arange(n, device=self.device).view(n, 1, 1)
            c = torch.arange(dim, device=self.device).view(1, 1, dim)
            return ((t * 7 + heads.view(1, -1, 1) * 3 + c) % 16).to(dtype)

        local_heads = torch.arange(rank * hl, (rank + 1) * hl, device=self.device)
        all_heads = torch.arange(self.num_heads, device=self.device)
        lo, hi = split.range(rank)

        self.push_q(pattern(local_heads, self.q_head_dim, self.q.dtype), split)
        self.wait_q()
        expected_q = pattern(all_heads, self.q_head_dim, self.q.dtype)[lo:hi]
        q_ok = _same_bytes(self.owned_q(split), expected_q)

        self.owned_out(split).copy_(
            pattern(all_heads, self.out_head_dim, self.out.dtype)[lo:hi]
        )
        out = torch.empty(
            (n, hl, self.out_head_dim), dtype=self.out.dtype, device=self.device
        )
        self.pull_out(out, split)
        out_ok = _same_bytes(
            out, pattern(local_heads, self.out_head_dim, self.out.dtype)
        )
        if not (q_ok and out_ok):
            raise RuntimeError(
                f"Ulysses exchange self-test failed on rank {rank} "
                f"(q rows match: {q_ok}, output rows match: {out_ok})"
            )


@functools.cache
def get_ulysses_workspace(
    group: GroupCoordinator,
    max_num_tokens: int,
    heads_per_rank: int,
    q_head_dim: int,
    out_head_dim: int,
    q_dtype: torch.dtype,
    out_dtype: torch.dtype,
) -> UlyssesWorkspace | None:
    """The workspace shared by all layers with these shapes, or ``None`` when
    the group cannot use it (a single rank, no symmetric memory, or ranks that
    neither share a node nor an NVLink multicast domain). Allocates and
    self-tests on first use, so call it on all ranks of the group, from model
    construction, so that the buffers are part of the memory profile."""
    if group.world_size < 2 or not direct_cp_enabled(group, q_dtype, None):
        return None
    device = torch.device("cuda", torch.accelerator.current_device_index())
    workspace = UlyssesWorkspace(
        group.device_group,
        device,
        max_num_tokens,
        heads_per_rank,
        q_head_dim,
        out_head_dim,
        q_dtype,
        out_dtype,
    )
    workspace.self_test()
    logger.info_once(
        "Ulysses prefill exchange: %d ranks x %d heads, q %s x %d, out %s x %d, "
        "%d rows per rank (%.1f MiB of symmetric memory)",
        group.world_size,
        heads_per_rank,
        q_dtype,
        q_head_dim,
        out_dtype,
        out_head_dim,
        workspace.max_rows,
        (
            workspace.q.numel() * workspace.q.element_size()
            + workspace.out.numel() * workspace.out.element_size()
        )
        / 2**20,
    )
    return workspace
