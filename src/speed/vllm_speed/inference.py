#!/usr/bin/env python3
"""SPEED helpers for batched vLLM generation.

The native vLLM engine path lives under ``vllm/``. This module only bridges the
existing SPEED prompt encoder to vLLM's per-request ``SamplingParams.extra_args``
so callers do not have to hand-build upper-layer target masks.
"""

from __future__ import annotations

import os
import re
import json
from pathlib import Path
from typing import Any, Iterable

from ..modeling.speed_modeling_common import normalize_lower_upper_position
from ..speed_inference import (
    SpeedEncoding,
    _align_tokenizer_with_checkpoint_vocab,
    _as_batch_messages,
    _infer_checkpoint_vocab_size,
    _log_config_checkpoint_vocab_alignment,
    _log_tokenizer_checkpoint_alignment,
    encode_speed_chat,
)


_SPEED_VLLM_MODELS_REGISTERED = False


_TEXT_GENERATION_MODELINFO = {
    "is_text_generation_model": True,
    "is_pooling_model": False,
    "attn_type": "decoder",
    "default_seq_pooling_type": "LAST",
    "default_tok_pooling_type": "ALL",
    "score_type": "bi-encoder",
    "supports_multimodal": False,
    "supports_multimodal_raw_input_only": False,
    "requires_raw_input_tokens": False,
    "supports_multimodal_encoder_tp_data": False,
    "supports_pp": True,
    "has_inner_state": False,
    "is_attention_free": False,
    "is_hybrid": False,
    "has_noops": False,
    "supports_mamba_prefix_caching": False,
    "supports_transcription": False,
    "supports_transcription_only": False,
}


def register_vllm_speed_models() -> None:
    """Register SPEED vLLM model classes without subprocess inspection."""

    global _SPEED_VLLM_MODELS_REGISTERED
    if _SPEED_VLLM_MODELS_REGISTERED:
        return

    from vllm import ModelRegistry
    from vllm.model_executor.models.registry import _ModelInfo, _RegisteredModel
    from vllm.model_executor.models.speed_llama import SpeedLlamaForCausalLM
    from vllm.model_executor.models.speed_qwen3 import SpeedQwen3ForCausalLM

    models = getattr(ModelRegistry, "models", None)
    speed_models = {
        "SpeedLlamaForCausalLM": SpeedLlamaForCausalLM,
        "SpeedQwen3ForCausalLM": SpeedQwen3ForCausalLM,
    }
    if not isinstance(models, dict):
        for name, cls in speed_models.items():
            ModelRegistry.register_model(name, cls)
        _SPEED_VLLM_MODELS_REGISTERED = True
        return

    if all(
        models.get(name) is not None
        and models.get(name).__class__.__name__ == "_RegisteredModel"
        for name in speed_models
    ):
        _SPEED_VLLM_MODELS_REGISTERED = True
        return

    # Avoid vLLM's lazy registry subprocess here. On some Slurm CUDA module
    # stacks the inspection subprocess can segfault before the engine starts.
    for name, cls in speed_models.items():
        models[name] = _RegisteredModel(
            interfaces=_ModelInfo(
                architecture=name,
                is_text_generation_model=True,
                is_pooling_model=False,
                attn_type="decoder",
                default_seq_pooling_type="LAST",
                default_tok_pooling_type="ALL",
                score_type="bi-encoder",
                supports_multimodal=False,
                supports_multimodal_raw_input_only=False,
                requires_raw_input_tokens=False,
                supports_multimodal_encoder_tp_data=False,
                supports_pp=True,
                has_inner_state=False,
                is_attention_free=False,
                is_hybrid=False,
                has_noops=False,
                supports_mamba_prefix_caching=False,
                supports_transcription=False,
                supports_transcription_only=False,
            ),
            model_cls=cls,
        )
    _SPEED_VLLM_MODELS_REGISTERED = True


def seed_vllm_modelinfo_cache(architecture: str) -> None:
    """Seed vLLM model-info cache to avoid fragile registry subprocesses."""

    registry_targets = {
        "LlamaForCausalLM": ("llama", "LlamaForCausalLM"),
        "MistralForCausalLM": ("mistral", "MistralForCausalLM"),
        "Ministral3ForCausalLM": ("mistral", "MistralForCausalLM"),
        "Qwen3ForCausalLM": ("qwen3", "Qwen3ForCausalLM"),
    }
    target = registry_targets.get(str(architecture))
    if target is None:
        return

    mod_relname, cls_name = target
    try:
        from vllm import envs
        from vllm.utils.hashing import safe_hash
    except Exception:
        return

    model_path = Path(__file__).resolve().parents[3] / "vllm" / "vllm" / "model_executor" / "models" / f"{mod_relname}.py"
    if not model_path.is_file():
        return

    module_name = f"vllm.model_executor.models.{mod_relname}"
    cache_dir = Path(envs.VLLM_CACHE_ROOT) / "modelinfos"
    cache_path = cache_dir / f"{module_name}-{cls_name}".replace(".", "-")
    cache_path = cache_path.with_suffix(".json")
    module_hash = safe_hash(model_path.read_bytes(), usedforsecurity=False).hexdigest()
    payload = {
        "hash": module_hash,
        "modelinfo": {
            "architecture": str(architecture),
            **_TEXT_GENERATION_MODELINFO,
        },
    }
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_path = cache_path.with_suffix(f"{cache_path.suffix}.tmp")
        tmp_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp_path.replace(cache_path)
    except Exception:
        return


def make_vllm_hf_overrides(
    architecture: str,
    base: dict[str, Any] | None = None,
    vocab_size: int | None = None,
    lower_k: int | None = None,
) -> dict[str, Any]:
    """Return vLLM ``hf_overrides`` with local checkpoint vocab alignment."""

    overrides = dict(base or {})
    overrides["architectures"] = [str(architecture)]
    if lower_k is not None:
        overrides["speed_lower_layers"] = int(lower_k)
    if vocab_size is not None and int(vocab_size) > 0:
        overrides["vocab_size"] = int(vocab_size)
    return overrides


def make_speed_hf_overrides(
    lower_k: int,
    architecture: str = "SpeedLlamaForCausalLM",
    base: dict[str, Any] | None = None,
    vocab_size: int | None = None,
) -> dict[str, Any]:
    """Return vLLM ``hf_overrides`` for loading a SPEED model class."""

    return make_vllm_hf_overrides(
        architecture,
        base=base,
        vocab_size=vocab_size,
        lower_k=lower_k,
    )


def speed_vllm_architecture_from_config(config: Any) -> str:
    """Map a Hugging Face config to the matching SPEED vLLM architecture."""

    speed_by_architecture = {
        "LlamaForCausalLM": "SpeedLlamaForCausalLM",
        "SpeedLlamaForCausalLM": "SpeedLlamaForCausalLM",
        "Qwen3ForCausalLM": "SpeedQwen3ForCausalLM",
        "SpeedQwen3ForCausalLM": "SpeedQwen3ForCausalLM",
    }
    speed_by_model_type = {
        "llama": "SpeedLlamaForCausalLM",
        "qwen3": "SpeedQwen3ForCausalLM",
    }

    for arch in getattr(config, "architectures", None) or ():
        mapped = speed_by_architecture.get(str(arch))
        if mapped:
            return mapped

    family = str(getattr(config, "speed_modeling_family", "") or "").strip().lower()
    if family in speed_by_model_type:
        return speed_by_model_type[family]

    text_config = getattr(config, "text_config", None)
    text_model_type = str(getattr(text_config, "model_type", "") or "").strip().lower()
    if text_model_type in speed_by_model_type:
        return speed_by_model_type[text_model_type]

    model_type = str(getattr(config, "model_type", "") or "").strip().lower()
    if model_type in speed_by_model_type:
        return speed_by_model_type[model_type]

    raise RuntimeError(
        "SPEED vLLM does not support this model family yet: "
        f"architectures={list(getattr(config, 'architectures', None) or [])}, "
        f"model_type={model_type!r}"
    )


def speed_vllm_architecture(model_name_or_path: str) -> str:
    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            model_name_or_path,
            trust_remote_code=False,
        )
    except Exception as exc:
        raise RuntimeError(
            "Could not load model config to choose a SPEED vLLM architecture for "
            f"{model_name_or_path!r}."
        ) from exc
    return speed_vllm_architecture_from_config(config)


def _safe_repo_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", str(value)).strip("_") or "model"


def _resolve_checkpoint_path(model_name_or_path: str, *, allow_download: bool) -> Path | None:
    path = Path(str(model_name_or_path)).expanduser()
    if path.exists():
        return path
    if not allow_download:
        return None
    try:
        from huggingface_hub import snapshot_download
    except Exception:
        return None
    try:
        return Path(
            snapshot_download(
                str(model_name_or_path),
                allow_patterns=[
                    "config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "special_tokens_map.json",
                    "pytorch_model.bin",
                    "pytorch_model.bin.index.json",
                    "pytorch_model-*.bin",
                    "model.safetensors",
                    "model.safetensors.index.json",
                    "model-*.safetensors",
                ],
            )
        )
    except Exception:
        return None


def _default_tokenizer_output_dir(model_name_or_path: str, vocab_size: int) -> Path:
    cache_root = Path(
        os.environ.get("SPEED_CACHE_ROOT")
        or os.environ.get("XDG_CACHE_HOME")
        or (Path.home() / ".cache" / "speed")
    )
    return (
        cache_root
        / "vllm_tokenizers"
        / f"{_safe_repo_name(model_name_or_path)}-vocab{int(vocab_size)}"
    )


def prepare_vllm_tokenizer_and_hf_overrides(
    tokenizer,
    model_name_or_path: str,
    *,
    architecture: str,
    lower_k: int | None = None,
    base_hf_overrides: dict[str, Any] | None = None,
    trust_remote_code: bool = False,
    allow_download: bool = True,
    tokenizer_output_dir: str | Path | None = None,
    log_prefix: str = "[vllm-speed]",
) -> tuple[Any, str, dict[str, Any]]:
    """Align tokenizer/config vocab size for vLLM and return load settings."""

    checkpoint_path = _resolve_checkpoint_path(
        model_name_or_path, allow_download=allow_download
    )
    checkpoint_vocab_size = 0
    if checkpoint_path is not None:
        checkpoint_vocab_size = int(_infer_checkpoint_vocab_size(checkpoint_path) or 0)

    original_tokenizer_len = int(len(tokenizer))
    alignment_report = None
    if checkpoint_path is not None and checkpoint_vocab_size > original_tokenizer_len:
        alignment_report = _align_tokenizer_with_checkpoint_vocab(
            tokenizer,
            checkpoint_path,
            checkpoint_vocab_size,
        )
        _log_tokenizer_checkpoint_alignment(log_prefix, alignment_report)

    config_vocab_size = 0
    try:
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            model_name_or_path,
            trust_remote_code=trust_remote_code,
        )
        config_vocab_size = int(getattr(config, "vocab_size", 0) or 0)
    except Exception:
        config_vocab_size = 0

    if checkpoint_vocab_size > 0 and checkpoint_vocab_size != config_vocab_size:
        _log_config_checkpoint_vocab_alignment(
            log_prefix,
            config_vocab_size=config_vocab_size,
            checkpoint_vocab_size=checkpoint_vocab_size,
            tokenizer_vocab_size=int(len(tokenizer)),
            alignment_report=alignment_report,
        )

    tokenizer_name = str(model_name_or_path)
    if int(len(tokenizer)) != original_tokenizer_len:
        out_dir = (
            Path(tokenizer_output_dir)
            if tokenizer_output_dir is not None
            else _default_tokenizer_output_dir(model_name_or_path, len(tokenizer))
        )
        out_dir.mkdir(parents=True, exist_ok=True)
        tokenizer.save_pretrained(out_dir)
        tokenizer_name = str(out_dir)

    hf_overrides = make_vllm_hf_overrides(
        architecture,
        base=base_hf_overrides,
        vocab_size=checkpoint_vocab_size if checkpoint_vocab_size > 0 else None,
        lower_k=lower_k,
    )
    return tokenizer, tokenizer_name, hf_overrides


def prepare_vllm_speed_tokenizer_and_hf_overrides(
    tokenizer,
    model_name_or_path: str,
    *,
    lower_k: int,
    architecture: str | None = None,
    base_hf_overrides: dict[str, Any] | None = None,
    trust_remote_code: bool = False,
    allow_download: bool = True,
    tokenizer_output_dir: str | Path | None = None,
    log_prefix: str = "[vllm-speed]",
) -> tuple[Any, str, dict[str, Any]]:
    """Align tokenizer/config vocab size and return SPEED vLLM load settings."""

    resolved_architecture = architecture or speed_vllm_architecture(model_name_or_path)
    return prepare_vllm_tokenizer_and_hf_overrides(
        tokenizer,
        model_name_or_path,
        architecture=resolved_architecture,
        lower_k=lower_k,
        base_hf_overrides=base_hf_overrides,
        trust_remote_code=trust_remote_code,
        allow_download=allow_download,
        tokenizer_output_dir=tokenizer_output_dir,
        log_prefix=log_prefix,
    )


def make_speed_sampling_params(
    encoding: SpeedEncoding,
    *,
    lower_k: int,
    position_mode: str = "compact",
    **sampling_kwargs: Any,
):
    """Build a vLLM SamplingParams carrying SPEED metadata for one request."""

    try:
        from vllm import SamplingParams
    except ImportError:
        from vllm.sampling_params import SamplingParams

    extra_args = dict(sampling_kwargs.pop("extra_args", {}) or {})
    speed_args = dict(extra_args.get("speed", {}) or {})
    position_mode = normalize_lower_upper_position(position_mode)
    speed_args.update(
        {
            "lower_k": int(lower_k),
            "position_mode": str(position_mode),
            "upper_target_mask": [
                bool(x) for x in encoding.upper_target_mask.detach().cpu().tolist()
            ],
        }
    )
    extra_args["speed"] = speed_args
    return SamplingParams(extra_args=extra_args, **sampling_kwargs)


def build_vllm_speed_batch(
    tokenizer,
    messages: Any,
    *,
    lower_k: int,
    speed_upper_targets: Iterable[str] = ("bos", "assistant"),
    context: str | None = None,
    assistant_prefix: str | None = None,
    position_mode: str = "compact",
    **sampling_kwargs: Any,
) -> tuple[list[dict[str, Any]], list[Any], list[SpeedEncoding]]:
    """Encode a batch of chat prompts and per-row SPEED SamplingParams."""

    encodings = [
        encode_speed_chat(
            tokenizer,
            row,
            context=context,
            assistant_prefix=assistant_prefix,
            speed_upper_targets=speed_upper_targets,
        )
        for row in _as_batch_messages(messages)
    ]
    prompts = [
        {
            "prompt_token_ids": enc.input_ids.detach().cpu().tolist(),
            "prompt": enc.text,
        }
        for enc in encodings
    ]
    sampling_params = [
        make_speed_sampling_params(
            enc,
            lower_k=lower_k,
            position_mode=position_mode,
            **sampling_kwargs,
        )
        for enc in encodings
    ]
    return prompts, sampling_params, encodings


def vllm_speed_generate(
    llm,
    tokenizer,
    messages: Any,
    *,
    lower_k: int,
    speed_upper_targets: Iterable[str] = ("bos", "assistant"),
    context: str | None = None,
    assistant_prefix: str | None = None,
    position_mode: str = "compact",
    use_tqdm: bool = True,
    **sampling_kwargs: Any,
):
    """Run batched SPEED generation through a patched vLLM ``LLM`` instance."""

    prompts, sampling_params, _ = build_vllm_speed_batch(
        tokenizer,
        messages,
        lower_k=lower_k,
        speed_upper_targets=speed_upper_targets,
        context=context,
        assistant_prefix=assistant_prefix,
        position_mode=position_mode,
        **sampling_kwargs,
    )
    return llm.generate(prompts, sampling_params, use_tqdm=use_tqdm)


__all__ = [
    "build_vllm_speed_batch",
    "make_speed_hf_overrides",
    "make_speed_sampling_params",
    "make_vllm_hf_overrides",
    "prepare_vllm_tokenizer_and_hf_overrides",
    "prepare_vllm_speed_tokenizer_and_hf_overrides",
    "register_vllm_speed_models",
    "speed_vllm_architecture",
    "speed_vllm_architecture_from_config",
    "vllm_speed_generate",
]
