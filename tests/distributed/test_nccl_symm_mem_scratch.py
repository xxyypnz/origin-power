# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU-only tests for capture-safe, pooled NCCL symmetric-memory scratch.

No GPU or NCCL is needed: ``nccl_symm_mem_context`` (whose exit registers NCCL
windows) is replaced by a counter, PyNccl by a recorder that emulates the
collectives, and ``torch.cuda.is_current_stream_capturing`` by a switch that
simulates CUDA graph capture.
"""

from types import SimpleNamespace

import pytest
import torch

from vllm.distributed.device_communicators import cuda_communicator as cc
from vllm.distributed.device_communicators import pynccl, pynccl_allocator
from vllm.utils import torch_utils

WORLD_SIZE = 2
CPU = torch.device("cpu")


class FakeSymmMemContext:
    """Stands in for ``nccl_symm_mem_context`` and counts registrations.

    The real context registers new pool segments as NCCL windows on exit;
    that host-side cuMem work fails inside CUDA graph capture.
    """

    def __init__(self):
        self.registrations = 0

    def __call__(self, pynccl_comm):
        return self

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.registrations += 1


class FakePyNccl:
    """Records collectives and emulates them across ``WORLD_SIZE`` ranks."""

    def __init__(self):
        self.disabled = False
        self.world_size = WORLD_SIZE
        self.all_gathers: list[torch.Tensor] = []
        self.all_reduces: list[tuple[torch.Tensor, torch.Tensor | None]] = []

    def group_start(self):
        pass

    def group_end(self):
        pass

    def all_gather(self, output, input_):
        self.all_gathers.append(output)
        output.copy_(_gathered(input_))

    def all_reduce(self, in_tensor, out_tensor=None):
        # Every rank contributes the same input.
        self.all_reduces.append((in_tensor, out_tensor))
        if out_tensor is None:
            out_tensor = torch.empty_like(in_tensor)
        return torch.mul(in_tensor, WORLD_SIZE, out=out_tensor)


def _gathered(inp: torch.Tensor) -> torch.Tensor:
    """All-gather result when rank ``r`` contributes ``inp + 100 * r``."""
    return torch.cat([inp + 100 * rank for rank in range(WORLD_SIZE)])


def _shares_storage(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.untyped_storage().data_ptr() == b.untyped_storage().data_ptr()


@pytest.fixture(autouse=True)
def symm_ctx(monkeypatch) -> FakeSymmMemContext:
    ctx = FakeSymmMemContext()
    monkeypatch.setattr(pynccl_allocator, "nccl_symm_mem_context", ctx)
    return ctx


@pytest.fixture(autouse=True)
def capture(monkeypatch) -> SimpleNamespace:
    """Set ``capture.active`` to simulate CUDA graph capture."""
    state = SimpleNamespace(active=False)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: state.active)
    return state


def _make_communicator() -> cc.CudaCommunicator:
    communicator = object.__new__(cc.CudaCommunicator)
    communicator.world_size = WORLD_SIZE
    communicator.rank_in_group = 0
    communicator.pynccl_comm = FakePyNccl()
    communicator._can_use_aiter_ag_rs = lambda sizes: False
    return communicator


def _scratch_cache(communicator: cc.CudaCommunicator) -> dict:
    return communicator.__dict__.get("_symm_scratch_bufs", {})


def test_symm_scratch_capture_miss_returns_uncached_plain_buffer(symm_ctx, capture):
    communicator = _make_communicator()

    capture.active = True
    buf = communicator._get_symm_scratch("ag_out", (4, 3), torch.float32, CPU)
    assert buf.shape == (4, 3) and buf.dtype == torch.float32
    assert symm_ctx.registrations == 0, (
        "a scratch cache miss during CUDA graph capture must not register "
        "an NCCL window"
    )
    assert not _scratch_cache(communicator), (
        "the capture-time fallback buffer must not be cached"
    )

    # Not cached, so the next eager call still allocates and registers.
    capture.active = False
    eager = communicator._get_symm_scratch("ag_out", (4, 3), torch.float32, CPU)
    assert symm_ctx.registrations == 1
    (cached,) = _scratch_cache(communicator).values()
    assert _shares_storage(eager, cached)


def test_symm_scratch_capture_growth_keeps_registered_buffer(symm_ctx, capture):
    communicator = _make_communicator()
    communicator._get_symm_scratch("rs_in", (4, 3), torch.float32, CPU)
    (registered,) = _scratch_cache(communicator).values()
    assert symm_ctx.registrations == 1

    capture.active = True
    fits = communicator._get_symm_scratch("rs_in", (2, 3), torch.float32, CPU)
    assert _shares_storage(fits, registered), (
        "requests that fit must keep using the registered buffer during capture"
    )

    grown = communicator._get_symm_scratch("rs_in", (8, 3), torch.float32, CPU)
    assert grown.shape == (8, 3)
    assert symm_ctx.registrations == 1, (
        "growing the scratch during CUDA graph capture must not register an NCCL window"
    )
    assert not _shares_storage(grown, registered)
    (cached,) = _scratch_cache(communicator).values()
    assert cached is registered, (
        "capture-time growth must not replace the cached registered buffer"
    )
    assert not communicator.__dict__.get("_retired_symm_scratch_bufs")

    # The first eager call after capture performs the growth.
    capture.active = False
    communicator._get_symm_scratch("rs_in", (8, 3), torch.float32, CPU)
    assert symm_ctx.registrations == 2


def test_batched_all_gather_reuses_scratch_and_returns_copies(symm_ctx, monkeypatch):
    monkeypatch.setattr(cc, "should_nccl_symm_mem_ag_rs", lambda: True)
    communicator = _make_communicator()
    pynccl_comm = communicator.pynccl_comm
    # Same shape and dtype: each list position still needs its own scratch.
    first = [torch.arange(6.0).view(2, 3), torch.arange(6.0).view(2, 3) + 10]
    second = [-inp for inp in first]

    first_out = communicator.all_gatherv(first, dim=0)
    registrations = symm_ctx.registrations
    first_scratch = [out.data_ptr() for out in pynccl_comm.all_gathers]
    second_out = communicator.all_gatherv(second, dim=0)

    assert symm_ctx.registrations == registrations, (
        "batched all-gather must reuse pooled scratch instead of allocating "
        "and registering symmetric memory on every call"
    )
    scratch = list(_scratch_cache(communicator).values())
    assert len(scratch) == len(first), (
        "each tensor of a batched all-gather needs its own scratch buffer"
    )
    assert set(first_scratch) == {buf.data_ptr() for buf in scratch}
    second_scratch = pynccl_comm.all_gathers[len(first) :]
    assert [out.data_ptr() for out in second_scratch] == first_scratch
    for out, inp in zip(first_out + second_out, first + second):
        assert not any(_shares_storage(out, buf) for buf in scratch), (
            "batched all-gather must return copies, not views of the scratch"
        )
        torch.testing.assert_close(
            out,
            _gathered(inp),
            msg="a later batched all-gather overwrote an earlier result",
        )


def test_batched_all_gather_under_capture_does_not_register(
    symm_ctx, capture, monkeypatch
):
    monkeypatch.setattr(cc, "should_nccl_symm_mem_ag_rs", lambda: True)
    communicator = _make_communicator()
    inputs = [torch.arange(6.0).view(2, 3), torch.arange(4.0)]

    capture.active = True
    outputs = communicator.all_gatherv(inputs, dim=0)

    assert symm_ctx.registrations == 0, (
        "batched all-gather during CUDA graph capture must not register NCCL windows"
    )
    assert not _scratch_cache(communicator), (
        "capture-time all-gather scratch must not be cached"
    )
    for out, inp in zip(outputs, inputs):
        torch.testing.assert_close(out, _gathered(inp))


@pytest.fixture
def symm_all_reduce(monkeypatch, symm_ctx):
    """Register the symmetric all-reduce op against a ``FakePyNccl``.

    Returns the op implementation and the fake communicator.
    """
    registered = {}

    def fake_register(op_name, op_func, **kwargs):
        registered[op_name] = op_func

    monkeypatch.setattr(torch_utils, "direct_register_custom_op", fake_register)
    monkeypatch.setattr(pynccl, "_NCCL_SYMM_OPS_REGISTERED", False)
    pynccl_comm = FakePyNccl()
    pynccl.register_nccl_symmetric_ops(pynccl_comm)
    return registered["all_reduce_symmetric_with_copy"], pynccl_comm


def _ar_pool(pynccl_comm: FakePyNccl) -> dict:
    return getattr(pynccl_comm, "_symm_ar_bufs", {})


def test_symm_all_reduce_reuses_pooled_pair_and_returns_copy(
    symm_all_reduce, symm_ctx, monkeypatch
):
    monkeypatch.setenv("VLLM_SYMM_SCRATCH_MAX_LOCAL_ROWS", "16")
    all_reduce, pynccl_comm = symm_all_reduce
    x = torch.arange(12.0).view(4, 3)
    y = torch.arange(18.0).view(6, 3) + 100

    out_x = all_reduce(x)
    out_y = all_reduce(y)

    assert symm_ctx.registrations == 1, (
        "symmetric all-reduce must reuse one pooled input/output pair instead "
        "of allocating and registering symmetric memory on every call"
    )
    ((symm_in, symm_out),) = _ar_pool(pynccl_comm).values()
    assert symm_in.shape == symm_out.shape == (16, 3)
    for (inp, out), rows in zip(pynccl_comm.all_reduces, (4, 6)):
        assert out is not None
        assert inp.data_ptr() == symm_in.data_ptr() and inp.shape[0] == rows
        assert out.data_ptr() == symm_out.data_ptr() and out.shape[0] == rows
    for result, inp in ((out_x, x), (out_y, y)):
        assert not _shares_storage(result, symm_out), (
            "symmetric all-reduce must return a copy, not a view of the "
            "persistent pooled output"
        )
        torch.testing.assert_close(result, inp * WORLD_SIZE)


def test_symm_all_reduce_capture_falls_back_until_pool_exists(
    symm_all_reduce, symm_ctx, capture, monkeypatch
):
    monkeypatch.setenv("VLLM_SYMM_SCRATCH_MAX_LOCAL_ROWS", "16")
    all_reduce, pynccl_comm = symm_all_reduce
    x = torch.arange(12.0).view(4, 3)

    capture.active = True
    out = all_reduce(x)
    assert symm_ctx.registrations == 0, (
        "symmetric all-reduce must not register NCCL windows during CUDA graph capture"
    )
    assert not _ar_pool(pynccl_comm), (
        "the capture-time fallback must not create the pooled pair"
    )
    ((inp, out_arg),) = pynccl_comm.all_reduces
    assert out_arg is None, (
        "a capture-time pool miss must fall back to the plain out-of-place all-reduce"
    )
    torch.testing.assert_close(inp, x)
    torch.testing.assert_close(out, x * WORLD_SIZE)

    # Once an eager call has registered the pool, capture uses it.
    capture.active = False
    all_reduce(x)
    assert symm_ctx.registrations == 1
    ((symm_in, symm_out),) = _ar_pool(pynccl_comm).values()
    capture.active = True
    out = all_reduce(x)
    inp, out_arg = pynccl_comm.all_reduces[-1]
    assert out_arg is not None and out_arg.data_ptr() == symm_out.data_ptr(), (
        "a pool registered before capture must be used during capture"
    )
    assert inp.data_ptr() == symm_in.data_ptr()
    assert symm_ctx.registrations == 1
    torch.testing.assert_close(out, x * WORLD_SIZE)


@pytest.mark.parametrize(
    ("max_local_rows", "first_rows", "capacity"),
    [(None, 4, 8192), ("8", 4, 8), ("8", 12, 12)],
)
def test_symm_all_reduce_scratch_rows_bounded(
    symm_all_reduce, symm_ctx, monkeypatch, max_local_rows, first_rows, capacity
):
    if max_local_rows is None:
        monkeypatch.delenv("VLLM_SYMM_SCRATCH_MAX_LOCAL_ROWS", raising=False)
    else:
        monkeypatch.setenv("VLLM_SYMM_SCRATCH_MAX_LOCAL_ROWS", max_local_rows)
    all_reduce, pynccl_comm = symm_all_reduce

    # The first eager call allocates max(variable, its own rows) rows; every
    # later batch must fit in that capacity.
    try:
        all_reduce(torch.ones(first_rows, 3))
    except RuntimeError as exc:
        pytest.fail(f"the first eager batch must fit the pool it sizes: {exc}")
    ((symm_in, symm_out),) = _ar_pool(pynccl_comm).values()
    assert symm_in.shape[0] == symm_out.shape[0] == capacity, (
        "the pooled pair must hold max(VLLM_SYMM_SCRATCH_MAX_LOCAL_ROWS "
        "(default 8192), first batch rows) rows"
    )
    full = torch.ones(capacity, 3)
    torch.testing.assert_close(all_reduce(full), full * WORLD_SIZE)

    num_calls = len(pynccl_comm.all_reduces)
    with pytest.raises(RuntimeError, match="VLLM_SYMM_SCRATCH_MAX_LOCAL_ROWS"):
        all_reduce(torch.ones(capacity + 1, 3))
    assert len(pynccl_comm.all_reduces) == num_calls
    assert symm_ctx.registrations == 1, (
        "an oversized batch must raise instead of registering a larger pool"
    )
    ((still_in, still_out),) = _ar_pool(pynccl_comm).values()
    assert still_in is symm_in and still_out is symm_out


def test_symm_all_reduce_pools_one_pair_per_microbatch(
    symm_all_reduce, symm_ctx, monkeypatch
):
    """DBO runs its two microbatches on different streams, so each gets its
    own pooled pair, as the communicator's scratch pool keys by microbatch."""
    from vllm.v1.worker import ubatching

    monkeypatch.setenv("VLLM_SYMM_SCRATCH_MAX_LOCAL_ROWS", "16")
    all_reduce, pynccl_comm = symm_all_reduce
    current = {"ubatch": 0}
    monkeypatch.setattr(ubatching, "dbo_current_ubatch_id", lambda: current["ubatch"])
    x = torch.arange(12.0).view(4, 3)

    all_reduce(x)
    current["ubatch"] = 1
    all_reduce(x)

    (in0, out0), (in1, out1) = _ar_pool(pynccl_comm).values()
    assert symm_ctx.registrations == 2
    assert not _shares_storage(in0, in1) and not _shares_storage(out0, out1), (
        "the two microbatches must not share the pooled input/output pair"
    )
    used = [inp.data_ptr() for inp, _ in pynccl_comm.all_reduces]
    assert used == [in0.data_ptr(), in1.data_ptr()]
