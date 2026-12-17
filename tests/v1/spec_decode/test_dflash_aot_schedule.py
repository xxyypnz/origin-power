# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""DFlashSpeculator.set_attn turns FlashAttention's AOT split schedule off
for the drafter's attention metadata builders."""

from types import SimpleNamespace

import torch
from torch import nn

from vllm.v1.kv_cache_interface import FullAttentionSpec, SlidingWindowSpec
from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
from vllm.v1.worker.gpu.spec_decode.speculator import DraftModelSpeculator


def _attn_group(builder: SimpleNamespace) -> SimpleNamespace:
    return SimpleNamespace(get_metadata_builder=lambda: builder)


def test_set_attn_disables_aot_schedule_whatever_the_draft_spec(monkeypatch):
    """A windowed draft layer can reach set_attn with its spec promoted to
    FullAttentionSpec for KV-layout reasons, so the schedule must be turned
    off on every builder, not only on those with a sliding-window spec."""
    spec_kwargs = dict(block_size=16, num_kv_heads=1, head_size=64, dtype=torch.float16)
    promoted = SimpleNamespace(
        aot_schedule=True, kv_cache_spec=FullAttentionSpec(**spec_kwargs)
    )
    windowed = SimpleNamespace(
        aot_schedule=True,
        kv_cache_spec=SlidingWindowSpec(sliding_window=128, **spec_kwargs),
    )

    def base_set_attn(self, *args):
        self.attn_groups = [[_attn_group(promoted)], [_attn_group(windowed)]]

    monkeypatch.setattr(DraftModelSpeculator, "set_attn", base_set_attn)
    speculator = DFlashSpeculator.__new__(DFlashSpeculator)
    speculator.max_num_tokens = 4
    speculator.device = torch.device("cpu")
    speculator.requires_non_causal = False
    speculator.model = nn.Module()

    speculator.set_attn(None, None, None, None, [])

    assert not promoted.aot_schedule, (
        "AOT schedule left on for a draft layer with a FullAttentionSpec"
    )
    assert not windowed.aot_schedule
    assert speculator.draft_kv_cache_group_ids == [0, 1]
