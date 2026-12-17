# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""EAGLE-style aux hidden states of the DSA backbone (GLM-5.3) under pipeline
parallelism: earlier stages hand their captures to the last stage through the
PP intermediate tensors, so drafters see the same states as without PP."""

from types import SimpleNamespace

import torch
from torch import nn

from vllm.distributed import parallel_state
from vllm.models.deepseek_v32.nvidia import model as deepseek_v32_model
from vllm.v1.worker.gpu.spec_decode.eagle.eagle3_utils import (
    verify_supports_aux_hidden_states_over_pp,
)

NUM_LAYERS = 4
NUM_TOKENS = 3
HIDDEN_SIZE = 2


class _ScaleLayer(nn.Module):
    """Follows the decoder layer's (hidden_states, residual) contract."""

    def __init__(self, layer_idx: int) -> None:
        super().__init__()
        self.scale = float(layer_idx + 2)

    def forward(self, positions, hidden_states, residual, attn_in=None):
        residual = hidden_states if residual is None else hidden_states + residual
        return residual * self.scale, residual


def _pp_group(rank: int, world_size: int) -> SimpleNamespace:
    return SimpleNamespace(
        world_size=world_size,
        is_first_rank=rank == 0,
        is_last_rank=rank == world_size - 1,
    )


def _use_pp_group(monkeypatch, pp_group: SimpleNamespace) -> None:
    monkeypatch.setattr(deepseek_v32_model, "get_pp_group", lambda: pp_group)
    monkeypatch.setattr(parallel_state, "get_pp_group", lambda: pp_group)
    monkeypatch.setattr(
        deepseek_v32_model, "model_parallel_is_initialized", lambda: True
    )


def _make_causal_lm(
    monkeypatch,
    pp_group: SimpleNamespace,
    start_layer: int,
    end_layer: int,
    aux_layers: tuple[int, ...],
):
    """One PP stage, with the capture layers set the way spec decode sets
    them: on the causal LM, not on the backbone."""
    model = object.__new__(deepseek_v32_model.DeepseekV32Model)
    nn.Module.__init__(model)
    model.layers = nn.ModuleList(_ScaleLayer(i) for i in range(NUM_LAYERS))
    model.start_layer = start_layer
    model.end_layer = end_layer
    model.use_sequence_parallel = False
    model.norm = nn.Identity()
    model.replicated_embed = False
    model.pp_buffers = {}
    causal_lm = object.__new__(deepseek_v32_model.DeepseekV32ForCausalLM)
    nn.Module.__init__(causal_lm)
    causal_lm.model = model

    _use_pp_group(monkeypatch, pp_group)
    causal_lm.set_aux_hidden_state_layers(aux_layers)
    return causal_lm


def _run_stages(monkeypatch, num_stages: int, aux_layers: tuple[int, ...]):
    """Run the backbone split evenly over num_stages, passing each stage's
    intermediate tensors to the next; return the last stage's output."""
    monkeypatch.setattr(
        deepseek_v32_model,
        "fused_allreduce_rms_norm",
        lambda hidden_states, residual, norm: (hidden_states + residual, None),
    )
    monkeypatch.setattr(
        deepseek_v32_model, "tensor_model_parallel_all_reduce", lambda values: values
    )
    positions = torch.arange(NUM_TOKENS)
    inputs_embeds = torch.arange(NUM_TOKENS * HIDDEN_SIZE, dtype=torch.float32)
    inputs_embeds = inputs_embeds.view(NUM_TOKENS, HIDDEN_SIZE)
    layers_per_stage = NUM_LAYERS // num_stages
    output = None
    for rank in range(num_stages):
        pp_group = _pp_group(rank, num_stages)
        start_layer = rank * layers_per_stage
        stage = _make_causal_lm(
            monkeypatch,
            pp_group,
            start_layer,
            start_layer + layers_per_stage,
            aux_layers,
        ).model
        output = stage(
            None,
            positions,
            intermediate_tensors=output,
            inputs_embeds=inputs_embeds if pp_group.is_first_rank else None,
        )
    return output


def test_two_pp_stages_return_the_aux_hidden_states_of_one_stage(monkeypatch):
    # Cover a local capture at the PP boundary as well.
    aux_layers = (1, 2, 3)
    expected_hidden_states, expected_aux = _run_stages(monkeypatch, 1, aux_layers)

    hidden_states, aux_hidden_states = _run_stages(monkeypatch, 2, aux_layers)

    torch.testing.assert_close(hidden_states, expected_hidden_states)
    assert len(aux_hidden_states) == len(expected_aux) == len(aux_layers), (
        "the last PP stage must return the captures of every stage"
    )
    for actual, expected in zip(aux_hidden_states, expected_aux):
        torch.testing.assert_close(actual, expected)


def test_set_aux_hidden_state_layers_records_the_pp_slot_layout(monkeypatch):
    """The causal LM hands the layers to the backbone's setter, which sorts
    them and records how many captures earlier stages send to this one."""
    causal_lm = _make_causal_lm(
        monkeypatch, _pp_group(1, 2), start_layer=2, end_layer=4, aux_layers=(3, 1)
    )

    assert causal_lm.model.aux_hidden_state_layers == (1, 3)
    assert causal_lm.model._aux_upstream_total_cached == 1, (
        "the last stage must expect the capture of layer 1 from stage 0"
    )


def test_model_runner_accepts_aux_hidden_states_over_pp():
    """The V2 model runner runs EAGLE-style drafters under PP only for
    backbones that declare they hand aux hidden states across stages."""
    causal_lm = object.__new__(deepseek_v32_model.DeepseekV32ForCausalLM)
    nn.Module.__init__(causal_lm)
    causal_lm.model = object.__new__(deepseek_v32_model.DeepseekV32Model)

    verify_supports_aux_hidden_states_over_pp(causal_lm, "dflash")
