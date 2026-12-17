# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CUDA graphs of the decoder replay layers on a step's replay batch."""

from collections.abc import Callable
from copy import copy
from dataclasses import replace

import torch

from vllm.compilation.breakable_cudagraph import BreakableCUDAGraphWrapper
from vllm.compilation.cudagraph_pool import capture_pool
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.config.kernel import NATIVE_MEGA_MOE_BACKENDS
from vllm.forward_context import (
    BatchDescriptor,
    DPMetadata,
    create_forward_context,
    get_forward_context,
    override_forward_context,
)
from vllm.models.common.dsv41_handoff import decoder_replay_capture_sizes
from vllm.models.deepseek_v41.decoder_replay_layers import DecoderReplayLayers
from vllm.distributed.parallel_state import graph_capture
from vllm.platforms import current_platform
from vllm.v1.worker.gpu.cudagraph_utils import (
    BatchExecutionDescriptor,
    CudaGraphManager,
)


class DecoderReplayCudaGraphManager(CudaGraphManager):
    """Breakable PIECEWISE graphs of the replay layers keyed by the replay batch's
    padded size. They read the layer inputs from static buffers."""

    def __init__(self, vllm_config: VllmConfig, device, layers: DecoderReplayLayers):
        compilation = copy(vllm_config.compilation_config)
        scheduler = vllm_config.scheduler_config
        sizes = decoder_replay_capture_sizes(vllm_config, layers.window)
        if max(sizes) > scheduler.max_num_batched_tokens:
            raise ValueError(
                "decoder_replay_cudagraph_capture_sizes must not exceed "
                "max_num_batched_tokens"
            )
        compilation.cudagraph_capture_sizes = sizes
        compilation.max_cudagraph_capture_size = max(sizes)
        compilation.prefill_cudagraph_capture_token_sizes = sizes
        replay_config = copy(vllm_config)
        replay_config.compilation_config = compilation
        super().__init__(
            replay_config, device, CUDAGraphMode.PIECEWISE, {1: scheduler.max_num_seqs}
        )
        self.layers = layers
        self.breakable_cg_runner: BreakableCUDAGraphWrapper = BreakableCUDAGraphWrapper(
            layers.run_layers, replay_config
        )
        config, act = vllm_config.model_config.hf_config, vllm_config.model_config.dtype
        assert isinstance(act, torch.dtype)
        hc, h, f32 = config.hc_mult, config.hidden_size, torch.float32
        # DeepseekV4Model.forward casts input_ids to int64 for native MegaMoE only.
        native = vllm_config.kernel_config.moe_backend in NATIVE_MEGA_MOE_BACKENDS
        ids = torch.int64 if native else torch.int32
        # hidden_states, positions, input_ids, pre_mix, post_mix, res_mix, residual
        shapes = [(h,), (), (), (hc,), (hc, 1), (hc, hc), (hc, h)]
        dtypes = [act, torch.int64, ids, f32, f32, f32, act]
        n = compilation.max_cudagraph_capture_size
        self.input_buffers = [
            torch.zeros(n, *s, dtype=d, device=device) for s, d in zip(shapes, dtypes)
        ]
        # Dedicated static zero/identity buffers for MoE-only empty-rank FULL
        # placeholder graphs and zero-alloc contiguous window launches.
        self._placeholder_graphs: dict[int, torch.cuda.CUDAGraph] = {}
        self._placeholder_x: torch.Tensor | None = None
        self._placeholder_ids: torch.Tensor | None = None
        self._placeholder_is_padding: torch.Tensor | None = None
        self._window_constants_initialized: bool = False
        self._hc_mult = hc
        self._hidden_size = h
        self._act_dtype = act
        self._ids_dtype = ids

    def capture_moe_placeholder_graphs(
        self,
        model: torch.nn.Module,
        boundary: int,
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Capture single FULL CUDA graphs running ONLY replay layers' MoE
        FFNs with all-padding zero inputs for empty DP ranks (new=0).

        Avoids 21 PIECEWISE segments, 20 eager breaks, 5 dummy indexers, and
        20 dummy attentions on empty ranks while participating identically in
        every EP All2All collective.
        """
        parallel = self.vllm_config.parallel_config
        if not (
            current_platform.is_cuda()
            and parallel.data_parallel_size > 1
            and parallel.enable_expert_parallel
            and parallel.tensor_parallel_size == 1
            and parallel.pipeline_parallel_size == 1
            and parallel.prefill_context_parallel_size == 1
            and not getattr(model, "use_sequence_parallel", False)
            and hasattr(model, "layers")
            and hasattr(model, "end_layer")
            and hasattr(model, "_mega_gate_metadata")
        ):
            return
        replay_layers = [model.layers[idx] for idx in range(boundary, model.end_layer)]
        if not replay_layers or any(
            getattr(layer, "engram", None) is not None
            or getattr(layer, "ffn", None) is None
            for layer in replay_layers
        ):
            return
        if self.layers.has_early_aux():
            stream = None
        max_n = self.compilation_config.max_cudagraph_capture_size
        self._placeholder_x = torch.zeros(
            max_n, self._hidden_size, dtype=self._act_dtype, device=self.device
        )
        self._placeholder_ids = torch.zeros(
            max_n, dtype=self._ids_dtype, device=self.device
        )
        self._placeholder_is_padding = torch.ones(
            max_n, dtype=torch.bool, device=self.device
        )
        sizes = sorted(self.compilation_config.cudagraph_capture_sizes, reverse=True)
        with graph_capture(self.device, stream) as context:
            cap_stream = context.stream
            for num_tokens in sizes:
                x = self._placeholder_x[:num_tokens]
                ids = self._placeholder_ids[:num_tokens]
                is_pad = self._placeholder_is_padding[:num_tokens]
                dp_tokens = torch.full(
                    (parallel.data_parallel_size,), num_tokens, dtype=torch.int32
                )
                dp_metadata = DPMetadata.make(parallel, num_tokens, dp_tokens)
                fc = create_forward_context(
                    {},
                    self.vllm_config,
                    dp_metadata=dp_metadata,
                    is_padding=is_pad,
                    cudagraph_runtime_mode=CUDAGraphMode.FULL,
                    batch_descriptor=BatchDescriptor(num_tokens=num_tokens),
                )

                def _run_moe_only(
                    _x=x, _ids=ids, _fc=fc, _layers=replay_layers
                ) -> None:
                    with override_forward_context(_fc):
                        mg_meta = model._mega_gate_metadata(_ids)
                        for layer in _layers:
                            layer.ffn(_x, _ids, mg_meta)

                # Warmup eagerly, then capture as a single FULL graph.
                _run_moe_only()
                graph = torch.cuda.CUDAGraph()
                with (
                    capture_pool(self.pool, self.vllm_config) as pool,
                    torch.cuda.graph(graph, pool, stream=cap_stream),
                ):
                    _run_moe_only()
                self._placeholder_graphs[num_tokens] = graph

    def has_moe_placeholder_graph(self, num_tokens: int) -> bool:
        return num_tokens in self._placeholder_graphs

    def run_moe_placeholder(self, num_tokens: int) -> None:
        self._placeholder_graphs[num_tokens].replay()

    def run_window_contiguous(
        self,
        positions: torch.Tensor,
        input_ids: torch.Tensor,
        pre_mix: torch.Tensor,
        stream: torch.Tensor,
    ) -> tuple[torch.Tensor, ...]:
        """Direct-copy launch for handoff window passes (contiguous 0..N-1).

        Avoids allocating zero hidden_states / post_mix / eye res_mix / arange
        and avoids 7x torch.index_select per replay step.
        """
        num_rows = pre_mix.shape[0]
        if not self._window_constants_initialized:
            self.input_buffers[0].zero_()
            self.input_buffers[4].zero_()
            eye = torch.eye(
                self._hc_mult,
                dtype=self.input_buffers[5].dtype,
                device=self.device,
            )
            self.input_buffers[5].copy_(eye.expand_as(self.input_buffers[5]))
            self._window_constants_initialized = True
        self.input_buffers[1][:num_rows].copy_(positions)
        if input_ids.dtype == self.input_buffers[2].dtype:
            self.input_buffers[2][:num_rows].copy_(input_ids)
        else:
            self.input_buffers[2][:num_rows].copy_(
                input_ids.to(self.input_buffers[2].dtype)
            )
        self.input_buffers[3][:num_rows].copy_(pre_mix)
        self.input_buffers[6][:num_rows].copy_(stream)
        batch_descriptor = get_forward_context().batch_descriptor
        assert batch_descriptor is not None
        num_tokens = batch_descriptor.num_tokens
        outputs = self.breakable_cg_runner(
            *(buf[:num_tokens] for buf in self.input_buffers)
        )
        return tuple(out[:num_rows] for out in outputs)

    def capture_replay_graphs(
        self,
        prepare: Callable[[BatchExecutionDescriptor], None],
        stream: torch.cuda.Stream | None = None,
    ) -> None:
        """Capture each size on the replay batch ``prepare`` sets on the layers.

        On the model graphs' ``stream`` they share its free blocks of the graph
        pool: a replay graph runs in a model graph's eager break, after it has
        gathered its inputs into ``input_buffers`` and before the model graph
        reads its outputs from the break's own buffers, so no model graph
        tensor in the pool is live while it runs. Aux hidden states captured
        before the replay layers would be, so with those it keeps its own.
        """
        if self.layers.has_early_aux():
            stream = None

        def create_forward_fn(desc: BatchExecutionDescriptor, warmup: bool):
            prepare(desc)
            assert self.layers.replay_batch is not None
            context = self.layers.replay_batch.forward_context
            inputs = [buf[: desc.num_tokens] for buf in self.input_buffers]

            def forward_fn(cg_mode: CUDAGraphMode) -> None:
                with override_forward_context(
                    replace(context, cudagraph_runtime_mode=cg_mode)
                ):
                    self.breakable_cg_runner(*inputs)

            return forward_fn

        self.capture(create_forward_fn, "Capturing decoder replay CUDA graphs", stream)
        self.layers.replay_batch = None

    def run(self, rows: torch.Tensor, inputs: tuple) -> tuple[torch.Tensor, ...]:
        """Replay the forward context's graph on ``rows`` of ``inputs``."""
        num_rows = rows.shape[0]
        for buf, t in zip(self.input_buffers, inputs):
            torch.index_select(t, 0, rows, out=buf[:num_rows])
        batch_descriptor = get_forward_context().batch_descriptor
        assert batch_descriptor is not None
        num_tokens = batch_descriptor.num_tokens
        outputs = self.breakable_cg_runner(
            *(buf[:num_tokens] for buf in self.input_buffers)
        )
        return tuple(out[:num_rows] for out in outputs)
