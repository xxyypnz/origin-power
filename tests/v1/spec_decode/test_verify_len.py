# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""`num_verify_tokens`: verify a prefix of the drafted block.

Guards the contract that the scheduler schedules/places exactly
``num_verify_tokens`` spec tokens per request (while KV lookahead and the
drafter keep the full ``num_speculative_tokens``), that the model runner hands
the scheduler only that verified prefix of each request's drafts, and that the
uniform-decode query length used for CUDA graphs follows the verified length.
"""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch
from pydantic import ValidationError

import vllm.v1.worker.gpu.model_runner as model_runner_module
from tests.v1.core.utils import create_requests, create_scheduler
from vllm.config import (
    SpeculativeConfig,
)
from vllm.model_executor.warmup.jit_warmup import JitWarmupRegistry
from vllm.v1.core.sched.async_scheduler import AsyncScheduler
from vllm.v1.request import RequestStatus
from vllm.v1.worker.gpu.model_runner import ExecuteModelState, GPUModelRunner


def test_config_bounds():
    cfg = SpeculativeConfig(
        model="ngram", num_speculative_tokens=5, prompt_lookup_max=5
    )
    assert cfg.verify_len == 5
    cfg = SpeculativeConfig(
        model="ngram",
        num_speculative_tokens=5,
        num_verify_tokens=3,
        prompt_lookup_max=5,
    )
    assert cfg.verify_len == 3
    with pytest.raises(ValueError, match="num_verify_tokens must be <="):
        SpeculativeConfig(
            model="ngram",
            num_speculative_tokens=5,
            num_verify_tokens=6,
            prompt_lookup_max=5,
        )
    with pytest.raises(ValidationError):
        SpeculativeConfig(
            model="ngram",
            num_speculative_tokens=5,
            num_verify_tokens=0,
            prompt_lookup_max=5,
        )


def test_config_rejects_adaptive_verification():
    # Adaptive verification picks the verified length per step itself.
    with pytest.raises(ValueError, match="cannot be combined with"):
        SpeculativeConfig(
            model="ngram",
            num_speculative_tokens=5,
            num_verify_tokens=3,
            enable_adaptive_verification=True,
            prompt_lookup_max=5,
        )


@pytest.mark.parametrize("async_scheduling", [False, True])
def test_scheduler_schedules_verify_len(async_scheduling: bool):
    scheduler = create_scheduler(
        num_speculative_tokens=5,
        # async scheduling only supports the GPU ngram proposer
        speculative_method="ngram_gpu" if async_scheduling else "ngram",
        num_verify_tokens=3,
        async_scheduling=async_scheduling,
    )
    assert scheduler.vllm_config.num_speculative_tokens == 5
    assert scheduler.vllm_config.num_verify_tokens == 3
    assert scheduler.num_spec_tokens == 3
    if async_scheduling:
        assert isinstance(scheduler, AsyncScheduler)

    requests = create_requests(num_requests=2, num_tokens=8)
    for req in requests:
        scheduler.add_request(req)
    out = scheduler.schedule()
    assert out.num_spec_tokens_to_schedule == 3
    # Move requests into decode with placeholder spec tokens (async path sets
    # them itself; mimic the worker-returned drafts for the sync path).
    for req in requests:
        req.status = RequestStatus.RUNNING
        req.num_computed_tokens = req.num_tokens
        req.spec_token_ids = [-1] * scheduler.num_spec_tokens
    out = scheduler.schedule()
    for req in requests:
        assert len(out.scheduled_spec_decode_tokens.get(req.request_id, [])) <= 3
        assert out.num_scheduled_tokens[req.request_id] <= 1 + 3


def test_scheduler_default_verifies_all():
    scheduler = create_scheduler(num_speculative_tokens=5, speculative_method="ngram")
    assert scheduler.num_spec_tokens == 5
    assert scheduler.vllm_config.num_verify_tokens == 5


def test_runner_decode_query_len_follows_verify_len(monkeypatch):
    """The V2 runner sizes uniform-decode CUDA graphs, the sampler and DP dummy
    batches by decode_query_len, which must be 1 + num_verify_tokens rather
    than 1 + the drafted block."""

    class _DecodeQueryLenSet(Exception):
        pass

    class _StopAfterDecodeQueryLen:
        # load_model reads this right after setting decode_query_len; what
        # follows (samplers, batch sharding) needs a GPU.
        @property
        def enable_batch_sharded_sampling(self):
            raise _DecodeQueryLenSet

    class _NoMemoryProfiler:
        consumed_memory = 0

        def __enter__(self):
            return self

        def __exit__(self, *exc_info):
            return False

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.vllm_config = SimpleNamespace(num_verify_tokens=3, load_config=None)
    runner.num_speculative_steps = 5
    runner.eplb = SimpleNamespace(prepare_load=MagicMock())
    runner.jit_warmup_registry = JitWarmupRegistry(runner.vllm_config)
    runner.lora_config = None
    runner.use_aux_hidden_state_outputs = False
    runner.speculator = None
    runner.encoder_cache = None
    runner.device = torch.device("cpu")
    runner.parallel_config = _StopAfterDecodeQueryLen()
    monkeypatch.setattr(model_runner_module, "DeviceMemoryProfiler", _NoMemoryProfiler)
    monkeypatch.setattr(model_runner_module, "get_model_loader", MagicMock())
    monkeypatch.setattr(
        model_runner_module,
        "init_model_state",
        lambda *_args: SimpleNamespace(num_new_sampled_tokens_per_step=1),
    )

    with pytest.raises(_DecodeQueryLenSet):
        runner.load_model(model=torch.nn.Identity())

    assert runner.num_verify_tokens == 3
    assert runner.decode_query_len == 1 + 3, (
        "decode_query_len must be num_verify_tokens + the bonus token, not "
        "num_speculative_tokens + the bonus token"
    )


@pytest.mark.parametrize(
    ("num_spec_tokens", "num_verify_tokens", "num_handed_off"),
    [
        pytest.param(5, 3, 3, id="verify-a-prefix"),
        # Dynamic speculative decoding can draft fewer tokens this step.
        pytest.param(2, 3, 2, id="step-k-below-verify-len"),
        pytest.param(5, 5, 5, id="verify-all"),
    ],
)
def test_runner_hands_only_verified_drafts_to_scheduler(
    monkeypatch, num_spec_tokens: int, num_verify_tokens: int, num_handed_off: int
):
    """The drafter drafts this step's K tokens, but the scheduler gets only the
    first min(K, num_verify_tokens) drafts of each request."""
    num_speculative_steps = 5
    input_batch = SimpleNamespace(
        req_ids=["a", "b"],
        idx_mapping=torch.tensor([2, 0], dtype=torch.int32),
        query_start_loc=None,
    )
    proposals = torch.arange(1, 11, dtype=torch.int64).view(2, num_speculative_steps)

    runner = GPUModelRunner.__new__(GPUModelRunner)
    runner.execute_model_state = ExecuteModelState(
        input_batch=input_batch,
        attn_metadata=None,
        slot_mappings_by_layer=None,
        hidden_states=torch.zeros(2, 1),
        aux_hidden_states=None,
        dp_sync_state=None,
        finished_req_ids=set(),
        ec_connector_output=None,
        cudagraph_stats=None,
        num_spec_tokens_to_schedule=num_spec_tokens,
    )
    runner.is_last_pp_rank = True
    runner.is_dsv41_encoder_only_prefill = False
    runner.pcp_manager = None
    runner.pp_handler = None
    runner.aux_output_connector = None
    runner.adaptive_verification = None
    runner.sample = MagicMock(return_value=(MagicMock(), MagicMock(), MagicMock()))
    runner.prompt_logprobs_worker = MagicMock()
    runner.model = SimpleNamespace(compute_logits=MagicMock())
    runner.req_states = SimpleNamespace(
        all_token_ids=SimpleNamespace(gpu=None),
        num_computed_tokens=SimpleNamespace(gpu=None),
        prompt_len=SimpleNamespace(np=None),
        last_sampled_tokens=None,
        next_prefill_tokens=None,
        draft_tokens=torch.zeros(4, num_speculative_steps, dtype=torch.int64),
    )
    runner.main_stream = runner.output_copy_stream = runner.check_ep_fault = None
    runner.kv_connector = SimpleNamespace(
        post_forward=MagicMock(return_value=None), finalize_step=MagicMock()
    )
    runner.postprocess_sampled = MagicMock()
    runner.speculator = SimpleNamespace(
        supports_mm_inputs=False, propose=MagicMock(return_value=proposals.clone())
    )
    runner.sampler = SimpleNamespace(
        sampling_states=SimpleNamespace(
            temperature=SimpleNamespace(gpu=None), seeds=SimpleNamespace(gpu=None)
        )
    )
    runner._draft_workspace_lane = 1
    runner.num_speculative_steps = num_speculative_steps
    runner.num_verify_tokens = num_verify_tokens
    runner.draft_tokens_handler = MagicMock()
    runner.eplb = SimpleNamespace(step=MagicMock())
    # The async output copy needs device streams and is not under test.
    monkeypatch.setattr(model_runner_module, "AsyncOutput", MagicMock())

    runner.sample_tokens(None)

    propose_kwargs = runner.speculator.propose.call_args.kwargs
    assert propose_kwargs["num_speculative_tokens"] == num_spec_tokens
    (batch, handed_off), _ = runner.draft_tokens_handler.set_draft_tokens.call_args
    assert batch is input_batch
    assert tuple(handed_off.shape) == (2, num_handed_off), (
        "the scheduler must get only the verified prefix, min(this step's K, "
        "num_verify_tokens), of each request's drafts"
    )
    assert torch.equal(handed_off, proposals[:, :num_handed_off])


def test_decode_cudagraph_queries_follow_verify_len():
    scheduler = create_scheduler(
        num_speculative_tokens=5,
        speculative_method="ngram",
        num_verify_tokens=3,
    )
    config = scheduler.vllm_config
    assert config.uniform_decode_query_len == 4
    assert config.get_decode_cudagraph_query_lens(4) == {
        4: config.scheduler_config.max_num_seqs
    }
