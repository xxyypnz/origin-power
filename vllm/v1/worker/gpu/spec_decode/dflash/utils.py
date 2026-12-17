# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import torch.nn as nn

from vllm.config import VllmConfig, replace
from vllm.distributed.parallel_state import get_pp_group
from vllm.model_executor.model_loader import get_model
from vllm.model_executor.model_loader.utils import get_draft_load_config
from vllm.model_executor.models.utils import PPMissingLayer
from vllm.v1.worker.gpu.spec_decode.eagle.utils import (
    _should_share,
    get_target_lm_head,
    maybe_share_target_embed,
)
from vllm.v1.worker.gpu.spec_decode.utils import get_pp_safe_draft_load_config


def load_dflash_model(target_model: nn.Module, vllm_config: VllmConfig) -> nn.Module:
    from vllm.compilation.backends import set_model_tag
    from vllm.model_executor.models.qwen3_dflash import (
        dflash_has_any_non_causal,
    )

    speculative_config = vllm_config.speculative_config
    assert speculative_config is not None
    draft_model_config = speculative_config.draft_model_config
    # Select an attention backend that supports the drafter's attention: mixing
    # a non-causal layer onto a causal-only backend would fail.
    draft_vllm_config = replace(
        vllm_config,
        attention_config=replace(
            vllm_config.attention_config,
            use_non_causal=dflash_has_any_non_causal(draft_model_config.hf_config),
            backend=speculative_config.attention_backend,
        ),
        cache_config=(
            replace(
                vllm_config.cache_config,
                cache_dtype=speculative_config.kv_cache_dtype,
            )
            if speculative_config.kv_cache_dtype is not None
            else vllm_config.cache_config
        ),
        load_config=get_pp_safe_draft_load_config(get_draft_load_config(vllm_config)),
    )
    with set_model_tag("dflash_head"):
        dflash_model = get_model(
            vllm_config=draft_vllm_config, model_config=draft_model_config
        )

    target_language_model = (
        target_model.get_language_model()
        if hasattr(target_model, "get_language_model")
        else target_model
    )
    # MuseGlimmerForCausalLM marks its inner MuseGlimmerModel as the language
    # model, so get_language_model() already returns the inner module and has
    # no .model of its own.
    target_inner = getattr(target_language_model, "model", target_language_model)
    draft_inner = dflash_model.model

    # Some targets, including GLM-5.3, leave a PPMissingLayer in place of the
    # embedding on the stage that runs DFlash. A drafter that needs to share
    # it can load that weight rank-locally from the target's checkpoint.
    target_embed = getattr(target_inner, "embed_tokens", None) or getattr(
        target_inner, "embedding", None
    )
    needs_checkpoint_embed = (
        target_embed is None or isinstance(target_embed, PPMissingLayer)
    ) and not getattr(dflash_model, "has_own_embed_tokens", False)
    try:
        pp = get_pp_group()
    except AssertionError:
        # No pipeline group (single-process callers such as unit tests): this
        # is the only stage.
        pp = None
    if (
        needs_checkpoint_embed
        and pp is not None
        and pp.world_size > 1
        and not pp.is_first_rank
    ):
        import glob
        import json
        import struct

        from safetensors import safe_open

        from vllm.model_executor.layers.fused_embed_norm import make_input_embedding

        cfg = vllm_config.model_config.hf_config
        _param = next(dflash_model.parameters())
        emb = make_input_embedding(
            cfg.vocab_size,
            cfg.hidden_size,
            params_dtype=_param.dtype,
            quant_config=vllm_config.quant_config,
            prefix="model.embed_tokens",
            tie_word_embeddings=getattr(cfg, "tie_word_embeddings", False),
        )
        emb = emb.to(device=_param.device)

        ckpt_dir = vllm_config.model_config.model
        target_key = "model.embed_tokens.weight"
        hit = None
        for shard in glob.glob(f"{ckpt_dir}/*.safetensors"):
            with open(shard, "rb") as fh:
                (_n,) = struct.unpack("<Q", fh.read(8))
                header = json.loads(fh.read(_n))
            if target_key in header:
                hit = shard
                break
        if hit is None:
            raise RuntimeError(
                f"[dflash-pp-embed] {target_key} not found under {ckpt_dir}"
            )
        with safe_open(hit, framework="pt", device="cpu") as f:
            loaded = f.get_tensor(target_key)
        emb.weight_loader(emb.weight, loaded)

        draft_inner.embed_tokens = emb
        dflash_model.has_own_embed_tokens = True

    maybe_share_target_embed(dflash_model, draft_inner, target_inner)

    target_lm_head = get_target_lm_head(target_model, target_language_model)
    draft_lm_head = getattr(dflash_model, "lm_head", None)
    if (
        target_lm_head is not None
        and not getattr(dflash_model.config, "has_own_lm_head", False)
        and _should_share(
            dflash_model, "has_own_lm_head", draft_lm_head, target_lm_head
        )
    ):
        if draft_lm_head is not None:
            del dflash_model.lm_head
        dflash_model.lm_head = target_lm_head

    return dflash_model
