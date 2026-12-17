# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Ulysses prefill exchange for the FlashMLA attention of the DeepSeek-V4 family
(DeepSeek-V4 and V4.1), enabled by ``AttentionConfig.prefill_ulysses``.

On a pure-prefill step every rank pushes its query heads of each token to the
token's owner right after QNorm+RoPE, while the indexer and compressor still run
on the aux streams; the indexer scores only the owned rows; FlashMLA's sparse
prefill runs with all heads on the owned tokens; and every rank pulls its heads
of the output back. Steps with decode tokens, CUDA-graph capture (a graph
captured for N tokens is also replayed for decode batches of N tokens) and KV
caches other than fp8_ds_mla keep the padded-head path. The exchange itself is
in ``vllm/v1/attention/ops/ulysses.py``.
"""

from typing import Any

import torch
from torch import nn

from vllm.config import get_current_vllm_config
from vllm.distributed import get_tp_group
from vllm.logger import init_logger
from vllm.v1.attention.ops.flashmla import flash_mla_sparse_fwd
from vllm.v1.attention.ops.ulysses import (
    UlyssesSplit,
    UlyssesWorkspace,
    get_ulysses_workspace,
)

logger = init_logger(__name__)


class UlyssesPrefillMixin:
    """Ulysses prefill for a DeepSeek-V4-family FlashMLA attention layer.

    The layer calls ``_init_ulysses`` from its constructor, pushes q with
    ``_ulysses_push`` from ``_fused_qnorm_rope_kv_insert``, takes the pushed
    split with ``_ulysses_take_pushed`` in ``forward_mqa`` and runs every
    prefill chunk through ``_ulysses_owned_rows`` (or ``_ulysses_chunk`` when q
    was not pushed early) before ``_ulysses_pull``. The model's
    ``process_weights_after_loading`` calls ``gather_ulysses_attn_sinks``.
    """

    # Provided by the attention layer.
    n_local_heads: int
    head_dim: int
    max_num_batched_tokens: int
    scale: float
    attn_sink: torch.Tensor
    swa_cache_layer: Any

    def _init_ulysses(self, model_name: str, *, cache_only: bool = False) -> None:
        self._ulysses: UlyssesWorkspace | None = None
        # Split of the step whose q this layer pushed in
        # _fused_qnorm_rope_kv_insert, consumed by the next forward_mqa.
        self._ulysses_pushed: UlyssesSplit | None = None
        # Sinks of all heads in global head order, for the owner's kernel;
        # gathered by gather_ulysses_attn_sinks after the weights are loaded.
        self._ulysses_sink: torch.Tensor | None = None
        vllm_config = get_current_vllm_config()
        if cache_only or not vllm_config.attention_config.prefill_ulysses:
            return
        tp = get_tp_group()
        if tp.world_size == 1:
            return
        unsupported = self._ulysses_unsupported_reason()
        if unsupported is not None:
            logger.warning_once(
                "prefill_ulysses does not support %s; %s prefill keeps its own path.",
                unsupported,
                model_name,
            )
            return
        parallel_config = vllm_config.parallel_config
        num_heads = tp.world_size * self.n_local_heads
        if (
            parallel_config.decode_context_parallel_size > 1
            or parallel_config.prefill_context_parallel_size > 1
        ):
            # The owner needs the KV of all tokens of its requests.
            logger.warning_once(
                "prefill_ulysses does not support context parallelism; "
                "%s prefill keeps the padded-head path.",
                model_name,
            )
            return
        if num_heads not in (64, 128):
            logger.warning_once(
                "prefill_ulysses needs 64 or 128 query heads in total, got %d; "
                "%s prefill keeps the padded-head path.",
                num_heads,
                model_name,
            )
            return
        self._ulysses = get_ulysses_workspace(
            tp,
            self.max_num_batched_tokens,
            self.n_local_heads,
            self.head_dim,
            self.head_dim,
            torch.bfloat16,
            torch.bfloat16,
        )
        if self._ulysses is None:
            logger.warning_once(
                "prefill_ulysses is set, but the TP group has no peer-mapped "
                "symmetric memory; %s prefill keeps the padded-head path.",
                model_name,
            )

    def _ulysses_unsupported_reason(self) -> str | None:
        """What keeps this layer off the exchange although prefill_ulysses is
        set, or None. Asked once from ``_init_ulysses``; must answer the same on
        every rank."""
        return None

    def _ulysses_step_split(
        self, attn_metadata: Any, num_tokens: int
    ) -> UlyssesSplit | None:
        """The token split if this step runs the Ulysses exchange."""
        if (
            self._ulysses is None
            or not isinstance(attn_metadata, dict)
            or torch.cuda.is_current_stream_capturing()
        ):
            return None
        swa_metadata = attn_metadata.get(self.swa_cache_layer.prefix)
        if (
            swa_metadata is None
            or swa_metadata.num_decode_tokens != 0
            or swa_metadata.num_prefills == 0
            or self.swa_cache_layer.kv_cache.dtype != torch.uint8
        ):
            return None
        if self._ulysses_sink is None:
            # Raised on every rank alike: a rank failing on its own would leave
            # the others waiting at the exchange barriers.
            raise RuntimeError(
                "Ulysses prefill needs the attention sinks of all heads; call "
                "gather_ulysses_attn_sinks from process_weights_after_loading"
            )
        return self._ulysses.split(num_tokens)

    def _ulysses_indexer_rows(
        self, attn_metadata: Any, num_tokens: int
    ) -> tuple[int, int] | None:
        split = self._ulysses_step_split(attn_metadata, num_tokens)
        if split is None:
            return None
        return split.range(get_tp_group().rank_in_group)

    def _ulysses_push(self, q: torch.Tensor, split: UlyssesSplit) -> None:
        """Push this rank's heads of q (``[tokens, n_local_heads, head_dim]``)
        to the owners and wait until every rank's rows have landed."""
        assert self._ulysses is not None
        self._ulysses.push_q(q, split)
        self._ulysses.wait_q()
        self._ulysses_pushed = split

    def _ulysses_take_pushed(self) -> UlyssesSplit | None:
        pushed, self._ulysses_pushed = self._ulysses_pushed, None
        return pushed

    def _gather_ulysses_attn_sink(self) -> None:
        # Each rank holds the sinks of its n_local_heads in slots
        # [0, n_local_heads); the owner's kernel runs all heads in global order.
        if self._ulysses is None:
            return
        tp = get_tp_group()
        local = self.attn_sink[: self.n_local_heads].to(tp.device).contiguous()
        self._ulysses_sink = tp.all_gather(local, dim=0)

    def _ulysses_attn_sink(self) -> torch.Tensor:
        assert self._ulysses_sink is not None
        return self._ulysses_sink

    def _ulysses_owned_rows(
        self,
        split: UlyssesSplit,
        query_start: int,
        query_end: int,
        kv: torch.Tensor,
        indices: torch.Tensor,
        lens: torch.Tensor,
    ) -> None:
        """Kernel on the tokens of chunk [query_start, query_end) that this rank
        owns; their q rows (all heads) were pushed into the workspace."""
        assert self._ulysses is not None
        lo, hi = split.range(get_tp_group().rank_in_group)
        a, b = max(lo, query_start), min(hi, query_end)
        if b <= a:
            return
        flash_mla_sparse_fwd(
            q=self._ulysses.q[a - lo : b - lo],
            kv=kv,
            indices=indices[a - query_start : b - query_start].unsqueeze(1),
            sm_scale=self.scale,
            attn_sink=self._ulysses_attn_sink(),
            topk_length=lens[a - query_start : b - query_start],
            out=self._ulysses.out[a - lo : b - lo],
        )

    def _ulysses_chunk(
        self,
        q: torch.Tensor,
        kv: torch.Tensor,
        indices: torch.Tensor,
        lens: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        """One self-contained exchange for the tokens of a chunk whose q holds
        the padded heads of the regular path (QNorm ran inside a replayed CUDA
        graph, so q was not pushed early)."""
        ws = self._ulysses
        assert ws is not None
        hl = self.n_local_heads
        split = ws.split(q.shape[0])
        ws.push_q(q[:, :hl], split)
        ws.wait_q()
        lo, hi = split.range(get_tp_group().rank_in_group)
        if hi > lo:
            flash_mla_sparse_fwd(
                q=ws.owned_q(split),
                kv=kv,
                indices=indices[lo:hi].unsqueeze(1),
                sm_scale=self.scale,
                attn_sink=self._ulysses_attn_sink(),
                topk_length=lens[lo:hi],
                out=ws.owned_out(split),
            )
        ws.pull_out(out[:, :hl], split)

    def _ulysses_pull(self, output: torch.Tensor, split: UlyssesSplit) -> None:
        """Read this rank's heads of every token back into the padded output."""
        assert self._ulysses is not None
        self._ulysses.pull_out(output[:, : self.n_local_heads], split)


def gather_ulysses_attn_sinks(model: nn.Module) -> None:
    """Gather the attention sinks of all heads for every Ulysses prefill layer
    of ``model``, after the weights are (re)loaded.

    Every TP rank runs process_weights_after_loading over the same layers, so
    the gathers line up. Gathering on first use in the forward pass would not:
    only the ranks that own rows of a chunk reach the kernel, e.g. ranks 0 and
    1 of TP4 in a 2-token prefill, and they would wait for the others forever.
    """
    for module in model.modules():
        if isinstance(module, UlyssesPrefillMixin):
            module._gather_ulysses_attn_sink()
