# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Request-scoped validation for cache-only P/D prefill."""

from typing import Any

from vllm.exceptions import VLLMValidationError
from vllm.pooling_params import PoolingParams
from vllm.sampling_params import SamplingParams


def validate_dsv41_cache_only_request(
    sampling_params: SamplingParams | None,
    pooling_params: PoolingParams | None,
) -> None:
    """Reject unsupported P requests before they reach the EngineCore loop.

    Image requests are accepted. P encodes the images like any multimodal
    prefill and feeds the merged embeddings through layers 0..19 and the
    L20 global-cache writer, so the transferred Main KV / Indexer K already
    reflect them, and hands D the trailing window's layer 0..19 state
    (models/common/dsv41_handoff.py): of the window D runs only the last
    token, which P leaves out, below the boundary, so it never encodes images
    and builds no vision tower.
    """
    if pooling_params is not None or sampling_params is None:
        raise VLLMValidationError(
            "dsv41_encoder_only_prefill supports generative requests only."
        )
    extra_args = sampling_params.extra_args
    params: Any = (
        extra_args.get("kv_transfer_params") if isinstance(extra_args, dict) else None
    )
    if (
        not isinstance(params, dict)
        or not params.get("do_remote_decode")
        or params.get("do_remote_prefill")
        or not params.get("cache_only")
    ):
        raise VLLMValidationError(
            "A dsv41_encoder_only_prefill producer requires a cache-only "
            "remote decode request on NixlConnector."
        )
    if sampling_params.prompt_logprobs is not None:
        raise VLLMValidationError(
            "dsv41_encoder_only_prefill does not support prompt logprobs; use "
            "the conventional P/D path."
        )
