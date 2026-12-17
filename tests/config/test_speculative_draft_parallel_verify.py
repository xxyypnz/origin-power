# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Tests for SpeculativeConfig's check of the draft model against the draft
parallel config.

P/D-asymmetric deployments load the drafter on the decode engine only, while
the prefill engine still carries the speculative config under a parallel
layout the drafter cannot run with. A NotImplementedError from that check
must therefore not stop the engine from starting; real misconfigurations,
which raise other errors, must still fail.
"""

from unittest.mock import MagicMock, patch

import pytest

from vllm.config.parallel import ParallelConfig
from vllm.config.speculative import SpeculativeConfig


def _mtp_drafter(verify_error: Exception) -> MagicMock:
    """A draft ModelConfig whose parallel-config check raises verify_error."""
    draft = MagicMock()
    draft.hf_config.model_type = "deepseek_mtp"
    draft.speculator_config_class = None
    draft.architectures = ["DeepSeekMTPModel"]
    draft.hf_config.n_predict = None
    draft.hf_config.max_position_embeddings = 4096
    draft.max_model_len = 4096
    draft.verify_with_parallel_config.side_effect = verify_error
    return draft


def _make_mtp_speculative_config(draft: MagicMock) -> SpeculativeConfig:
    target = MagicMock(max_model_len=4096, quantization=None)
    target.hf_text_config.model_type = "deepseek_v3"
    target.hf_config = target.hf_text_config
    target.using_transformers_backend.return_value = False
    target.model = "test/deepseek-v3"
    target.model_weights = None
    target.hf_overrides = {}
    with patch("vllm.config.ModelConfig", return_value=draft):
        return SpeculativeConfig(
            method="mtp",
            num_speculative_tokens=1,
            target_model_config=target,
            target_parallel_config=ParallelConfig(),
        )


@pytest.mark.cpu_test
def test_unsupported_draft_parallel_layout_is_skipped():
    draft = _mtp_drafter(
        NotImplementedError("Pipeline parallelism is not supported for this model.")
    )

    try:
        config = _make_mtp_speculative_config(draft)
    except NotImplementedError as e:
        pytest.fail(f"the draft parallel-config check was not skipped: {e}")

    draft.verify_with_parallel_config.assert_called_once_with(
        config.draft_parallel_config
    )
    assert config.draft_model_config is draft


@pytest.mark.cpu_test
def test_other_draft_parallel_config_errors_still_fail():
    draft = _mtp_drafter(
        ValueError(
            "Total number of attention heads (3) must be divisible by tensor "
            "parallel size (2)."
        )
    )

    with pytest.raises(ValueError, match="must be divisible by tensor parallel"):
        _make_mtp_speculative_config(draft)
