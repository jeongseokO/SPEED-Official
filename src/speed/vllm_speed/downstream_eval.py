"""Batched downstream eval runner for SPEED and vanilla modes on vLLM."""

from __future__ import annotations

import csv
import hashlib
import json
import os
import re
import shutil
import sys
import time
from pathlib import Path
from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES
from typing import Any

import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from ..modeling.speed_modeling_common import normalize_lower_upper_position
from ..speed_inference import _repo_has_pretrained_weights
from ..speed_utils.saving_utils import load_embedding_layer

from .inference import (
    build_vllm_speed_batch,
    prepare_vllm_tokenizer_and_hf_overrides,
    prepare_vllm_speed_tokenizer_and_hf_overrides,
    register_vllm_speed_models,
    seed_vllm_modelinfo_cache,
)


def _speed_root() -> Path:
    return Path(__file__).resolve().parents[1]


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _use_local_vllm() -> None:
    local_vllm = _repo_root() / "vllm"
    if local_vllm.is_dir() and str(local_vllm) not in sys.path:
        sys.path.insert(0, str(local_vllm))


def _version_tuple(raw: str) -> tuple[int, ...]:
    head = str(raw).split("+", 1)[0]
    parts: list[int] = []
    for item in head.split("."):
        digits = "".join(ch for ch in item if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def _check_torch_for_local_vllm() -> None:
    required = (2, 11, 0)
    found = _version_tuple(torch.__version__)
    if found < required:
        raise RuntimeError(
            "Local patched vLLM requires torch>=2.11.0, but this interpreter has "
            f"torch {torch.__version__}. Activate the SPEED environment created by "
            "scripts/setup_env.sh."
        )


def _tokenizer_kwargs(host, fn) -> dict[str, Any]:
    helper = getattr(host, "_tokenizer_kwargs", None)
    if callable(helper):
        try:
            return dict(helper(fn))
        except Exception:
            return {}
    return {}


def _load_tokenizer(host, args, model_src: str):
    tokenizer_src = str(getattr(args, "tokenizer_name", "") or "").strip()
    if not tokenizer_src:
        model_path = Path(model_src)
        if model_path.exists() and (model_path / "tokenizer.json").is_file():
            tokenizer_src = str(model_path)
        else:
            tokenizer_src = str(getattr(args, "model_name", "") or model_src)

    tokenizer = AutoTokenizer.from_pretrained(
        tokenizer_src,
        use_fast=True,
        **_tokenizer_kwargs(host, AutoTokenizer.from_pretrained),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    return tokenizer


def _metric_value(metrics, name: str):
    if metrics is None:
        return None
    if isinstance(metrics, dict):
        return metrics.get(name)
    return getattr(metrics, name, None)


def _request_timing(output, generated_tokens: int, batch_elapsed_s: float) -> dict[str, Any]:
    metrics = getattr(output, "metrics", None)
    arrival = _metric_value(metrics, "arrival_time")
    first_latency = _metric_value(metrics, "first_token_latency")
    first = _metric_value(metrics, "first_token_time")
    if first is None:
        first = _metric_value(metrics, "first_token_ts")
    finished = _metric_value(metrics, "finished_time")
    if finished is None:
        finished = _metric_value(metrics, "last_token_ts")

    latency_s = None
    ttft_s = None
    tpot_s = None
    if first_latency is not None and float(first_latency) > 0:
        ttft_s = max(0.0, float(first_latency))
    elif arrival is not None and first is not None:
        ttft_s = max(0.0, float(first) - float(arrival))
    if first is not None and finished is not None and int(generated_tokens) > 1:
        tpot_s = max(0.0, float(finished) - float(first)) / max(1, int(generated_tokens) - 1)
    if latency_s is None:
        latency_s = float(batch_elapsed_s)

    return {
        "latency_s": latency_s,
        "ttft_s": ttft_s,
        "tpot_s": tpot_s,
        "vllm_first_token_time": first,
        "vllm_finished_time": finished,
        "vllm_arrival_time": arrival,
        "vllm_first_token_latency": first_latency,
    }


def _sampling_kwargs(host, args, stop_sequences) -> dict[str, Any]:
    kwargs: dict[str, Any] = {
        "max_tokens": int(getattr(args, "max_new_tokens", 128) or 128),
        "temperature": float(getattr(args, "temperature", 0.0) or 0.0)
        if bool(getattr(args, "do_sample", False))
        else 0.0,
        "skip_special_tokens": True,
    }
    if bool(getattr(args, "do_sample", False)):
        kwargs["top_p"] = float(getattr(args, "top_p", 1.0) or 1.0)
        top_k = getattr(args, "top_k", None)
        if top_k is not None and int(top_k) > 0:
            kwargs["top_k"] = int(top_k)
    min_tokens = int(getattr(args, "min_length", 1) or 0)
    if min_tokens > 0:
        kwargs["min_tokens"] = min_tokens
    normalized_stops = list(host._normalize_stop_sequences(stop_sequences))
    if normalized_stops:
        kwargs["stop"] = normalized_stops
        kwargs["include_stop_str_in_output"] = False
    try:
        stop_ids = host._resolve_eval_eos_token_ids(getattr(args, "_vllm_tokenizer", None))
    except Exception:
        stop_ids = None
    if stop_ids:
        if isinstance(stop_ids, (list, tuple, set)):
            kwargs["stop_token_ids"] = [int(x) for x in stop_ids]
        else:
            kwargs["stop_token_ids"] = [int(stop_ids)]
    max_pattern_size = int(
        getattr(args, "vllm_repetition_detection_max_pattern_size", 0) or 0
    )
    if max_pattern_size > 0:
        from vllm.sampling_params import RepetitionDetectionParams

        kwargs["repetition_detection"] = RepetitionDetectionParams(
            max_pattern_size=max_pattern_size,
            min_pattern_size=int(
                getattr(args, "vllm_repetition_detection_min_pattern_size", 8) or 8
            ),
            min_count=int(
                getattr(args, "vllm_repetition_detection_min_count", 3) or 3
            ),
        )
    return kwargs


def _read_json_object(path: Path) -> dict[str, Any]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}
    return payload if isinstance(payload, dict) else {}


def _read_backbone_ref(model_dir: Path) -> str | None:
    payload = _read_json_object(model_dir / "backbone.json")
    for key in ("backbone", "base_model_name_or_path", "model_name_or_path"):
        value = payload.get(key)
        if value not in (None, ""):
            return str(value)
    return None


def _read_adapter_base_ref(adapter_dir: Path) -> str | None:
    payload = _read_json_object(adapter_dir / "adapter_config.json")
    value = payload.get("base_model_name_or_path")
    if value in (None, ""):
        return None
    return str(value)


def _has_peft_adapter(adapter_dir: Path) -> bool:
    if not adapter_dir.is_dir():
        return False
    if not (adapter_dir / "adapter_config.json").is_file():
        return False
    direct_files = (
        "adapter_model.safetensors",
        "adapter_model.bin",
        "adapter_model.safetensors.index.json",
        "adapter_model.bin.index.json",
    )
    if any((adapter_dir / name).is_file() for name in direct_files):
        return True
    try:
        if any(adapter_dir.glob("adapter_model-*-of-*.safetensors")):
            return True
        if any(adapter_dir.glob("adapter_model-*-of-*.bin")):
            return True
    except Exception:
        return False
    return False


def _is_empty_peft_adapter(adapter_dir: Path) -> bool:
    st = adapter_dir / "adapter_model.safetensors"
    if st.is_file():
        try:
            from safetensors import safe_open

            with safe_open(str(st), framework="pt") as f:
                keys = list(f.keys())
                if not keys:
                    return True
                for key in keys:
                    tensor = f.get_tensor(key)
                    if hasattr(tensor, "numel") and tensor.numel() > 0:
                        return False
                return True
        except Exception:
            return False
    binp = adapter_dir / "adapter_model.bin"
    if binp.is_file():
        try:
            state = torch.load(str(binp), map_location="cpu")
            if not state:
                return True
            for value in state.values():
                if hasattr(value, "numel") and value.numel() > 0:
                    return False
            return True
        except Exception:
            return False
    return False


def _adapter_lora_rank(adapter_dir: Path) -> int | None:
    payload = _read_json_object(adapter_dir / "adapter_config.json")
    rank = 0
    try:
        rank = int(payload.get("r") or 0)
    except Exception:
        rank = 0
    rank_pattern = payload.get("rank_pattern")
    if isinstance(rank_pattern, dict):
        for value in rank_pattern.values():
            try:
                rank = max(rank, int(value))
            except Exception:
                continue
    return rank if rank > 0 else None


def _vllm_supported_lora_rank(rank: int | None) -> int | None:
    if rank is None or int(rank) <= 0:
        return None
    for candidate in (1, 8, 16, 32, 64, 128, 256, 320, 512):
        if int(rank) <= candidate:
            return candidate
    return 512


def _resolve_vllm_model_source(args, best_dir: Path) -> tuple[str, Path | None, int | None]:
    if _repo_has_pretrained_weights(best_dir) or not _has_peft_adapter(best_dir):
        return str(best_dir), None, None

    base_ref = str(getattr(args, "backbone_dir", "") or "").strip()
    if not base_ref:
        base_ref = (
            _read_backbone_ref(best_dir)
            or _read_adapter_base_ref(best_dir)
            or str(getattr(args, "model_name", "") or "").strip()
        )
    if not base_ref:
        raise RuntimeError(
            f"vLLM cannot load PEFT adapter {best_dir} without a base model. "
            "Set --backbone_dir or save backbone.json/adapter_config.json with "
            "base_model_name_or_path."
        )
    return base_ref, best_dir, _adapter_lora_rank(best_dir)


def _safe_cache_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "__", str(value)).strip("_") or "model"


def _vllm_merged_model_cache_root() -> Path:
    explicit = os.environ.get("SPEED_VLLM_MERGED_MODEL_CACHE")
    if explicit:
        return Path(explicit).expanduser()
    cache_root = os.environ.get("SPEED_CACHE_ROOT")
    if not cache_root:
        hf_home = os.environ.get("HF_HOME")
        if hf_home:
            cache_root = str(Path(hf_home).expanduser().parent)
        else:
            cache_root = str(Path.home() / ".cache" / "speed")
    root = Path(cache_root).expanduser()
    if root.name != "speed_vllm_merged":
        root = root / "speed_vllm_merged"
    return root


def _set_default_hf_cache_env() -> None:
    raw = os.environ.get("SPEED_HF_CACHE_ROOT") or os.environ.get("HF_HOME")
    if raw:
        root = Path(raw).expanduser()
    else:
        cache_root = os.environ.get("SPEED_CACHE_ROOT")
        root = (
            Path(cache_root).expanduser() / "huggingface"
            if cache_root
            else Path.home() / ".cache" / "speed" / "huggingface"
        )
    os.environ.setdefault("HF_HOME", str(root))
    os.environ.setdefault("HF_HUB_CACHE", str(root / "hub"))
    os.environ.setdefault("TRANSFORMERS_CACHE", str(root / "transformers"))


def _peft_adapter_signature(base_ref: str, adapter_dir: Path) -> str:
    records: list[tuple[str, int, int]] = []
    for path in sorted(adapter_dir.glob("*")):
        if not path.is_file():
            continue
        try:
            stat = path.stat()
        except OSError:
            continue
        records.append((path.name, int(stat.st_size), int(stat.st_mtime_ns)))
    payload = {
        "format": 1,
        "base_ref": str(base_ref),
        "adapter_dir": str(adapter_dir.resolve()),
        "files": records,
    }
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()[:16]


def _merge_torch_dtype(args) -> torch.dtype:
    raw = str(
        getattr(args, "vllm_dtype", None)
        or getattr(args, "dtype", None)
        or "auto"
    ).strip().lower()
    if raw in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if raw in {"float16", "fp16", "half"}:
        return torch.float16
    if raw in {"float32", "fp32"}:
        return torch.float32
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32


def _patch_merged_config_from_adapter(merged_dir: Path, adapter_dir: Path) -> None:
    config_path = merged_dir / "config.json"
    if not config_path.is_file():
        return
    merged_config = _read_json_object(config_path)
    adapter_config = _read_json_object(adapter_dir / "config.json")
    if not merged_config or not adapter_config:
        return
    keep_keys = {
        "layer_types",
        "max_position_embeddings",
        "max_window_layers",
        "rope_parameters",
        "rope_scaling",
        "rope_theta",
        "sliding_window",
        "speed_modeling_family",
        "speed_modeling_file",
        "use_sliding_window",
    }
    for key, value in adapter_config.items():
        if key.startswith("speed_") or key in keep_keys:
            merged_config[key] = value
    config_path.write_text(
        json.dumps(merged_config, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _copy_merged_sidecars(merged_dir: Path, adapter_dir: Path) -> None:
    for name in (
        "backbone.json",
        "chat_template.jinja",
        "generation_config.json",
        "README.md",
        "speed_info.txt",
        "speed_training_config.json",
    ):
        src = adapter_dir / name
        dst = merged_dir / name
        if src.is_file() and not dst.exists():
            shutil.copy2(src, dst)


def _save_tokenizer_sidecars(args, base_ref: str, adapter_dir: Path, merged_dir: Path) -> None:
    tokenizer_src = str(getattr(args, "tokenizer_name", "") or "").strip()
    if not tokenizer_src:
        tokenizer_src = (
            str(adapter_dir)
            if (adapter_dir / "tokenizer_config.json").is_file()
            else base_ref
        )
    try:
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_src, use_fast=True)
        tokenizer.save_pretrained(merged_dir)
    except Exception as exc:
        print(
            f"[eval][vllm][warn] failed to save tokenizer sidecars for merged model "
            f"from {tokenizer_src}: {exc}"
        )


def _ensure_vllm_merged_peft_model(args, base_ref: str, adapter_dir: Path) -> str:
    cache_root = _vllm_merged_model_cache_root()
    signature = _peft_adapter_signature(base_ref, adapter_dir)
    merged_dir = cache_root / f"{_safe_cache_name(adapter_dir.name)}-{signature}"
    marker = merged_dir / ".speed_vllm_merged_complete.json"
    if marker.is_file() and _repo_has_pretrained_weights(merged_dir):
        return str(merged_dir)

    _set_default_hf_cache_env()
    cache_root.mkdir(parents=True, exist_ok=True)
    tmp_dir = cache_root / f".{merged_dir.name}.tmp-{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=False)

    print(
        f"[eval][vllm] merging PEFT adapter for vLLM: base={base_ref} "
        f"adapter={adapter_dir} -> {merged_dir}"
    )
    try:
        from peft import PeftModel

        load_kwargs: dict[str, Any] = {
            "trust_remote_code": False,
            "torch_dtype": _merge_torch_dtype(args),
            "low_cpu_mem_usage": True,
        }
        device_map = str(
            os.environ.get("SPEED_VLLM_MERGE_DEVICE_MAP", "") or ""
        ).strip()
        if device_map:
            load_kwargs["device_map"] = device_map

        base_model = AutoModelForCausalLM.from_pretrained(base_ref, **load_kwargs)
        load_embedding_layer(base_model, adapter_dir)
        peft_model = PeftModel.from_pretrained(base_model, str(adapter_dir))
        merged_model = peft_model.merge_and_unload()
        max_shard_size = str(
            os.environ.get("SPEED_VLLM_MERGED_MODEL_MAX_SHARD_SIZE", "5GB") or "5GB"
        )
        merged_model.save_pretrained(
            tmp_dir,
            safe_serialization=True,
            max_shard_size=max_shard_size,
        )
        _patch_merged_config_from_adapter(tmp_dir, adapter_dir)
        _save_tokenizer_sidecars(args, base_ref, adapter_dir, tmp_dir)
        _copy_merged_sidecars(tmp_dir, adapter_dir)
        marker_payload = {
            "base_ref": str(base_ref),
            "adapter_dir": str(adapter_dir),
            "signature": signature,
            "runtime_lora": False,
        }
        (tmp_dir / marker.name).write_text(
            json.dumps(marker_payload, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        if merged_dir.exists():
            if marker.is_file() and _repo_has_pretrained_weights(merged_dir):
                shutil.rmtree(tmp_dir)
                return str(merged_dir)
            shutil.rmtree(merged_dir)
        tmp_dir.rename(merged_dir)
        return str(merged_dir)
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    finally:
        try:
            del merged_model  # type: ignore[name-defined]
            del peft_model  # type: ignore[name-defined]
            del base_model  # type: ignore[name-defined]
        except Exception:
            pass
        if torch.cuda.is_available():
            try:
                torch.cuda.empty_cache()
            except Exception:
                pass


def _prepare_vllm_model_source(
    args,
    best_dir: Path,
) -> tuple[str, Path | None, int | None, Path | None]:
    model_src, lora_adapter_dir, _lora_rank = _resolve_vllm_model_source(args, best_dir)
    if lora_adapter_dir is None:
        return model_src, None, None, None
    if _is_empty_peft_adapter(lora_adapter_dir):
        print(
            f"[eval][vllm] PEFT adapter is empty; using base model without runtime LoRA: "
            f"{lora_adapter_dir}"
        )
        return model_src, None, None, lora_adapter_dir
    merged_src = _ensure_vllm_merged_peft_model(args, model_src, lora_adapter_dir)
    return merged_src, None, None, lora_adapter_dir


def _long_context_hf_overrides_from_config(config: Any, max_model_len: int) -> dict[str, Any]:
    target = int(max_model_len or 0)
    native = int(getattr(config, "max_position_embeddings", 0) or 0)
    if target <= 0 or native <= 0 or target <= native:
        return {}

    out: dict[str, Any] = {
        "max_position_embeddings": target,
        "model_max_length": target,
    }
    model_type = str(getattr(config, "model_type", "") or "").strip().lower()
    if model_type in {"qwen3", "llama", "mistral"}:
        rope_parameters = getattr(config, "rope_parameters", None)
        rope_scaling = getattr(config, "rope_scaling", None)
        if not rope_parameters and not rope_scaling:
            rope: dict[str, Any] = {
                "rope_type": "yarn",
                "factor": float(target) / float(native),
                "original_max_position_embeddings": native,
            }
            rope_theta = getattr(config, "rope_theta", None)
            if rope_theta is not None:
                rope["rope_theta"] = rope_theta
            out["rope_parameters"] = rope
    return out


def _with_long_context_hf_overrides(
    model_src: str,
    hf_overrides: dict[str, Any],
    max_model_len: int | None,
) -> dict[str, Any]:
    target = int(max_model_len or 0)
    if target <= 0:
        return dict(hf_overrides or {})
    try:
        config = AutoConfig.from_pretrained(model_src, trust_remote_code=False)
    except Exception:
        return dict(hf_overrides or {})

    long_context_overrides = _long_context_hf_overrides_from_config(config, target)
    if not long_context_overrides:
        return dict(hf_overrides or {})

    out = dict(hf_overrides or {})
    for key, value in long_context_overrides.items():
        out.setdefault(key, value)
    native = getattr(config, "max_position_embeddings", None)
    rope = long_context_overrides.get("rope_parameters")
    rope_msg = ""
    if isinstance(rope, dict) and "factor" in rope:
        rope_msg = f" rope=yarn factor={float(rope['factor']):.6g}"
    print(
        f"[eval][vllm] long-context override max_position_embeddings={native}->{target}{rope_msg}"
    )
    return out


def _vllm_kwargs(
    args,
    model_src: str,
    tokenizer_name: str,
    hf_overrides: dict[str, Any],
    *,
    lora_rank: int | None = None,
) -> dict[str, Any]:
    del lora_rank
    out: dict[str, Any] = {
        "model": model_src,
        "tokenizer": tokenizer_name,
        "trust_remote_code": False,
        "dtype": str(getattr(args, "vllm_dtype", "auto") or "auto"),
        "tensor_parallel_size": int(getattr(args, "vllm_tensor_parallel_size", 1) or 1),
        "gpu_memory_utilization": float(getattr(args, "vllm_gpu_memory_utilization", 0.95) or 0.95),
        "enforce_eager": bool(getattr(args, "vllm_enforce_eager", True)),
        "enable_chunked_prefill": bool(getattr(args, "vllm_enable_chunked_prefill", True)),
        "disable_log_stats": False,
    }
    if hf_overrides:
        out["hf_overrides"] = hf_overrides
    max_num_batched_tokens = getattr(args, "vllm_max_num_batched_tokens", None)
    if max_num_batched_tokens is not None and int(max_num_batched_tokens) > 0:
        out["max_num_batched_tokens"] = int(max_num_batched_tokens)
    max_model_len = getattr(args, "vllm_max_model_len", None)
    if max_model_len is not None and int(max_model_len) > 0:
        out["max_model_len"] = int(max_model_len)
    attention_backend = _vllm_attention_backend()
    if attention_backend:
        out["attention_backend"] = attention_backend
    return out


def _inference_mode(args) -> str:
    return str(getattr(args, "inference_mode", "speed") or "speed").strip().lower()


def _is_speed_mode(args) -> bool:
    return _inference_mode(args) == "speed"


def _vanilla_architecture(model_src: str) -> str:
    speed_to_vanilla = {
        "SpeedLlamaForCausalLM": "LlamaForCausalLM",
    }
    by_model_type = {
        "llama": "LlamaForCausalLM",
        "mistral": "MistralForCausalLM",
        "qwen3": "Qwen3ForCausalLM",
        "ministral3": "Ministral3ForCausalLM",
        "mistral3": MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES["mistral3"],
    }
    config = AutoConfig.from_pretrained(model_src, trust_remote_code=False)
    architectures = list(getattr(config, "architectures", None) or [])
    if architectures:
        arch = str(architectures[0])
        return speed_to_vanilla.get(arch, arch)
    model_type = str(getattr(config, "model_type", "") or "").strip().lower()
    text_config = getattr(config, "text_config", None)
    text_model_type = str(getattr(text_config, "model_type", "") or "").strip().lower()
    if text_model_type in by_model_type:
        return by_model_type[text_model_type]
    if model_type in by_model_type:
        return by_model_type[model_type]
    raise RuntimeError(
        f"Could not infer a vLLM architecture for vanilla mode from config model_type={model_type!r}."
    )


def _prepare_vllm_load_settings(args, tokenizer, model_src: str):
    if _is_speed_mode(args):
        register_vllm_speed_models()
        return prepare_vllm_speed_tokenizer_and_hf_overrides(
            tokenizer,
            model_src,
            lower_k=int(getattr(args, "prefill_layers", 0) or 0),
            trust_remote_code=False,
        )

    architecture = _vanilla_architecture(model_src)
    seed_vllm_modelinfo_cache(architecture)
    return prepare_vllm_tokenizer_and_hf_overrides(
        tokenizer,
        model_src,
        architecture=architecture,
        trust_remote_code=False,
        log_prefix="[vllm-vanilla]",
    )


def _make_sampling_params(sampling_kwargs: dict[str, Any]):
    try:
        from vllm import SamplingParams
    except ImportError:
        from vllm.sampling_params import SamplingParams

    return SamplingParams(**sampling_kwargs)


def _vanilla_prompt_token_ids(host, tokenizer, messages, assistant_prefix: str | None = None) -> list[int]:
    token_fn = getattr(host, "tokens_for_generation", None)
    if callable(token_fn):
        prompt_ids = token_fn(
            tokenizer,
            messages,
            device="cpu",
            assistant_prefix=assistant_prefix,
        )
    else:
        prompt_ids = host.tokens_from_messages(
            tokenizer,
            messages,
            device="cpu",
            add_generation_prompt=True,
        )
    if hasattr(prompt_ids, "dim") and prompt_ids.dim() == 2:
        prompt_ids = prompt_ids[0]
    return [int(x) for x in prompt_ids.tolist()]


def _vllm_attention_backend() -> str | None:
    for name in ("SPEED_VLLM_ATTENTION_BACKEND", "VLLM_ATTENTION_BACKEND"):
        requested = str(os.environ.get(name, "") or "").strip()
        if requested and requested.lower() not in {"auto", "default", "none"}:
            return requested
    if _cuda_device_major() >= 12:
        return "TRITON_ATTN"
    return None


def _cuda_device_major() -> int:
    try:
        if torch.cuda.is_available():
            major, _minor = torch.cuda.get_device_capability()
            return int(major)
    except Exception:
        return 0
    return 0


def _iter_records(host, args, tokenizer, data_iter, task: str, fewshot_pool, fixed_fewshot_signatures):
    printed_first_prompt = 0
    accepted = 0
    mode = _inference_mode(args)
    for ex in data_iter:
        if args.max_samples and accepted >= args.max_samples:
            break
        q, doc, answers, metadata = host._unpack_eval_sample(ex)
        if host._fewshot_signature(q, doc, answers) in fixed_fewshot_signatures:
            continue
        if int(args.use_docs) == 0:
            doc = ""
        if metadata.get("longbench_version") == "v1":
            doc = host.truncate_doc_middle(tokenizer, doc, args.max_doc_tokens)
        else:
            doc = host.truncate_doc(tokenizer, doc, args.max_doc_tokens)
        active_fewshot_examples = host._select_fewshot_examples(
            fewshot_pool,
            q,
            doc,
            answers,
            int(getattr(args, "num_fewshot", 0) or 0),
        )
        context_text = str(doc or "") if bool(getattr(args, "use_context_mode", False)) and doc else ""
        message_document = "" if context_text else doc
        messages = host.build_eval_messages(
            args.prompt_template_mode,
            args.system,
            message_document,
            q,
            include_query=True,
            task=task,
            fewshot_examples=active_fewshot_examples,
            fewshot_format=args.fewshot_format,
        )
        if mode == "vanilla" and context_text:
            messages = host._inject_context_into_last_user(messages, context_text)
        use_longbench_cot = False
        cot_fn = getattr(host, "longbench_uses_official_cot", None)
        if callable(cot_fn):
            use_longbench_cot = bool(cot_fn(args))
        assistant_prefix = None
        prefix_fn = getattr(host, "eval_assistant_prefix", None)
        if callable(prefix_fn) and not use_longbench_cot:
            assistant_prefix = prefix_fn(getattr(args, "dataset", None), task)
        if printed_first_prompt < 10:
            printed_first_prompt = host._maybe_print_first_prompt(
                tokenizer,
                prompt_template_mode=args.prompt_template_mode,
                system=args.system,
                document=doc,
                question=q,
                task=task,
                fewshot_examples=active_fewshot_examples,
                fewshot_format=args.fewshot_format,
                note=f"vllm/{mode}",
                printed_count=printed_first_prompt,
                max_print=10,
                assistant_prefix=assistant_prefix,
            )
        try:
            doc_tok_len = len(tokenizer(doc, add_special_tokens=False).input_ids) if doc else 0
        except Exception:
            doc_tok_len = 0
        accepted += 1
        yield {
            "question": q,
            "document": doc,
            "answers": answers,
            "metadata": metadata,
            "messages": messages,
            "context": context_text or None,
            "assistant_prefix": assistant_prefix,
            "doc_parts": host._split_docs(doc),
            "doc_count": len(host._split_docs(doc)),
            "doc_chars": len(doc) if doc else 0,
            "question_chars": len(q) if q else 0,
            "question_tok_len": host._safe_len_tokens(tokenizer, q),
            "doc_tok_len": doc_tok_len,
        }


def _score_output(host, args, dataset: str, eval_mode: str, text: str, answers, metadata):
    code_eval = None
    if eval_mode == "summary":
        pred = (text or "").strip()
        ref = (answers[0] if answers else "").strip()
        return pred, [ref], None, None, None, code_eval
    if eval_mode == "code":
        metadata = host._bigcodebench_metadata(answers)
        if int(getattr(args, "bigcodebench_run_tests", 0) or 0):
            code_eval = host.run_bigcodebench_tests(
                text,
                metadata,
                int(getattr(args, "bigcodebench_timeout", 10) or 10),
            )
            pred = str(code_eval.get("code") or "").strip()
            em = int(bool(code_eval.get("passed")))
            f1 = float(em)
        else:
            pred = host._prepare_bigcodebench_code(text, metadata)
            code_eval = {
                "passed": None,
                "skipped": True,
                "reason": "set --bigcodebench_run_tests 1 to execute raw BigCodeBench unit tests",
                "code": pred,
            }
            em = None
            f1 = None
        task_id = str(metadata.get("task_id") or "").strip()
        entry_point = str(metadata.get("entry_point") or "").strip()
        return pred, [str(answers[0] if answers else "").strip()], em, f1, f"{task_id} entry_point={entry_point}".strip(), code_eval
    if eval_mode == "math":
        pred = host.extract_boxed_only(text)
        pred_norm = host.normalize_math(pred)
        gold_answers = [host.extract_math_final(gt) for gt in answers]
        gold_norms = [host.normalize_math(gt) for gt in gold_answers if gt]
        em = int(pred_norm in gold_norms) if gold_norms else 0
        return pred, gold_answers, em, float(em), gold_answers[0] if gold_answers else "", code_eval
    if eval_mode == "choice":
        pred = host.extract_choice_answer(text)
        gold_answers = [host._normalize_choice_label(gt) for gt in answers]
        gold_answers = [gt for gt in gold_answers if gt]
        em = int(pred in gold_answers) if gold_answers else 0
        return pred, gold_answers, em, float(em), gold_answers[0] if gold_answers else "", code_eval
    if eval_mode == "longbench_v1":
        pred = (text or "").strip()
        gold_answers = [str(gt).strip() for gt in answers if str(gt).strip()]
        score, best_gt = host.score_longbench_v1(pred, gold_answers, metadata)
        return pred, gold_answers, None, score, best_gt, code_eval
    if dataset == "sniah":
        pred = host.extract_boxed_only(text)
        gold_answers = [str(gt).strip() for gt in answers if isinstance(gt, str) and gt.strip()]
        if not gold_answers:
            gold_answers = [str(gt).strip() for gt in answers if gt is not None]
        if not gold_answers:
            return pred, gold_answers, 0, 0.0, "", code_eval
        scored = [(gt, host.exact_match(pred, gt), host.f1_score(pred, gt)) for gt in gold_answers]
        best_gt, _, _ = max(scored, key=lambda t: (int(t[1]), float(t[2])))
        return pred, gold_answers, max(int(m) for _gt, m, _f in scored), max(float(f) for _gt, _m, f in scored), best_gt, code_eval

    pred = host.extract_answer(text, args.answer_extract)
    gold_answers = [host.extract_answer(gt, "boxed") for gt in answers]
    scored = [(gt, host.exact_match(pred, gt), host.f1_score(pred, gt)) for gt in gold_answers]
    best_gt, _, _ = max(scored, key=lambda t: (int(t[1]), float(t[2])))
    return pred, gold_answers, max(int(m) for _gt, m, _f in scored), max(float(f) for _gt, _m, f in scored), best_gt, code_eval


def _trim_adjacent_repeated_text(text: str) -> str:
    """Cut obvious repeated word blocks from generated text before scoring."""

    if len(text or "") < 400:
        return text
    words = list(re.finditer(r"\S+", text))
    if len(words) < 24:
        return text
    max_size = min(96, len(words) // 3)
    for size in range(8, max_size + 1):
        limit = len(words) - (size * 3) + 1
        for start in range(max(0, limit)):
            block = [m.group(0) for m in words[start : start + size]]
            if block == [m.group(0) for m in words[start + size : start + (2 * size)]]:
                if block == [m.group(0) for m in words[start + (2 * size) : start + (3 * size)]]:
                    return text[: words[start].start()].rstrip()
    return text


def _results_fields() -> list[str]:
    return [
        "idx",
        "dataset",
        "split",
        "task",
        "model_repo",
        "model_name",
        "is_backbone",
        "prefill_layers",
        "prefill_mode",
        "prefill_attn",
        "speed_upper_targets",
        "lower_upper_position",
        "use_context_mode",
        "num_specials",
        "speed_prefill",
        "no_upper_attn",
        "replay_module",
        "replay_per_layers",
        "prune_method",
        "prune_keep_layers",
        "prune_keep_strategy",
        "structured_gate_path",
        "structured_gate_threshold",
        "use_docs",
        "doc_count",
        "doc_tokens",
        "question_tokens",
        "prompt_tokens",
        "response_tokens",
        "total_tokens",
        "doc_chars",
        "question_chars",
        "response_chars",
        "longbench_subtask",
        "longbench_length",
        "em",
        "f1",
        "is_correct",
        "latency_s",
        "ttft_s",
        "tpot_s",
        "vllm_batch_elapsed_s",
        "vllm_upper_prompt_tokens",
        "gpu_peak_alloc_gb",
        "gpu_peak_reserved_gb",
    ]


def _base_row(args, rec, *, idx: int, task: str, prompt_tokens: int, response_tokens: int, text: str, timings, batch_elapsed_s, upper_prompt_tokens, gpu_alloc_gb, gpu_reserved_gb) -> dict[str, Any]:
    return {
        "idx": idx,
        "dataset": args.dataset,
        "split": args.split,
        "task": task,
        "model_repo": str(args.best_dir),
        "model_name": args.model_name,
        "is_backbone": 0,
        "prefill_layers": args.prefill_layers,
        "prefill_mode": args.prefill_mode,
        "prefill_attn": args.prefill_attn,
        "speed_upper_targets": getattr(args, "speed_upper_targets", "bos,assistant"),
        "lower_upper_position": getattr(args, "lower_upper_position", "compact"),
        "use_context_mode": int(bool(getattr(args, "use_context_mode", False))),
        "num_specials": int(getattr(args, "num_specials", 0)),
        "speed_prefill": int(bool(getattr(args, "speed_prefill", False))),
        "no_upper_attn": int(bool(getattr(args, "no_upper_attn", False))),
        "replay_module": str(getattr(args, "replay_module", "none")),
        "replay_per_layers": int(getattr(args, "replay_per_layers", -1)),
        "prune_method": str(getattr(args, "prune_method", "none")),
        "prune_keep_layers": int(getattr(args, "prune_keep_layers", 0)),
        "prune_keep_strategy": str(getattr(args, "prune_keep_strategy", "lower")),
        "structured_gate_path": str(getattr(args, "structured_gate_path", "")),
        "structured_gate_threshold": float(getattr(args, "structured_gate_threshold", 0.5)),
        "use_docs": int(args.use_docs),
        "doc_count": rec["doc_count"],
        "doc_tokens": rec["doc_tok_len"],
        "question_tokens": rec["question_tok_len"],
        "prompt_tokens": prompt_tokens,
        "response_tokens": response_tokens,
        "total_tokens": prompt_tokens + response_tokens,
        "doc_chars": rec["doc_chars"],
        "question_chars": rec["question_chars"],
        "response_chars": len(text or ""),
        "longbench_subtask": str((rec.get("metadata") or {}).get("longbench_subtask", "")),
        "longbench_length": (rec.get("metadata") or {}).get("longbench_length", ""),
        "latency_s": timings.get("latency_s"),
        "ttft_s": timings.get("ttft_s"),
        "tpot_s": timings.get("tpot_s"),
        "vllm_batch_elapsed_s": batch_elapsed_s,
        "vllm_upper_prompt_tokens": upper_prompt_tokens,
        "gpu_peak_alloc_gb": gpu_alloc_gb,
        "gpu_peak_reserved_gb": gpu_reserved_gb,
    }


def run(host, args) -> None:
    if not bool(getattr(args, "vllm_use_installed", False)):
        _use_local_vllm()
        _check_torch_for_local_vllm()

    try:
        from vllm import LLM
    except ModuleNotFoundError as exc:
        missing = getattr(exc, "name", "") or str(exc)
        repo_root = Path(__file__).resolve().parents[3]
        raise RuntimeError(
            "vLLM runtime dependency import failed while loading vllm.LLM "
            f"(missing: {missing}). Repair the SPEED environment with:\n"
            f"  bash {repo_root / 'scripts' / 'setup_env.sh'}\n"
            "Do not run eval from a partial environment that only has PYTHONPATH "
            "pointing at the local vllm tree."
        ) from exc

    best_dir = host.resolve_best_dir_path(args)
    (
        model_src,
        _runtime_lora_dir,
        lora_rank,
        merged_from_adapter_dir,
    ) = _prepare_vllm_model_source(args, best_dir)
    tokenizer = _load_tokenizer(host, args, str(best_dir))
    setattr(args, "_vllm_tokenizer", tokenizer)
    mode = _inference_mode(args)
    position_mode = normalize_lower_upper_position(getattr(args, "lower_upper_position", "compact"))
    setattr(args, "lower_upper_position", position_mode)
    tokenizer, tokenizer_name, hf_overrides = _prepare_vllm_load_settings(
        args,
        tokenizer,
        model_src,
    )
    hf_overrides = _with_long_context_hf_overrides(
        model_src,
        hf_overrides,
        getattr(args, "vllm_max_model_len", None),
    )

    data_iter, task, eval_mode = host._build_downstream_data_iter(args.dataset, args, tokenizer)
    fewshot_pool = host._build_downstream_fewshot_examples(args.dataset, args, tokenizer, task)
    fixed_fewshot_signatures = host._fixed_fewshot_signatures(
        fewshot_pool,
        int(getattr(args, "num_fewshot", 0) or 0),
    )
    if fixed_fewshot_signatures:
        print(
            f"[eval][fewshot] excluding {len(fixed_fewshot_signatures)} fixed fewshot examples "
            f"from eval samples for dataset={args.dataset}"
        )
    if eval_mode == "summary" and int(args.use_docs) == 0:
        print("[eval][warn] summary eval with use_docs=0; the passage will be ignored.")

    stop_sequences = host._resolve_eval_stop_sequences(
        dataset=args.dataset,
        task=task,
        preset=getattr(args, "stop_sequence_preset", "auto"),
        extra_sequences=getattr(args, "stop_sequences", None),
    )
    host._maybe_log_stop_sequences(
        dataset=args.dataset,
        task=task,
        preset=getattr(args, "stop_sequence_preset", "auto"),
        stop_sequences=stop_sequences,
    )

    resp_f = None
    if args.save_predictions:
        out_path = Path(args.save_predictions)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        resp_f = out_path.open("w", encoding="utf-8")

    results_f = None
    results_writer = None
    if args.save_results_csv:
        out_path = Path(args.save_results_csv)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        results_f = out_path.open("w", encoding="utf-8", newline="")
        results_writer = csv.DictWriter(results_f, fieldnames=_results_fields())
        results_writer.writeheader()

    requested_batch_size = int(getattr(args, "vllm_batch_size", 0))
    effective_batch_size = requested_batch_size
    if requested_batch_size <= 0:
        effective_batch_size = int(getattr(args, "max_samples", 0) or 0)
        if effective_batch_size <= 0:
            effective_batch_size = sys.maxsize
    batch_label = "auto" if requested_batch_size <= 0 else str(requested_batch_size)

    speed_suffix = (
        f" K={int(getattr(args, 'prefill_layers', 0) or 0)} pos={position_mode}"
        if mode == "speed"
        else ""
    )
    adapter_suffix = (
        f" merged_from={merged_from_adapter_dir}"
        if merged_from_adapter_dir is not None
        else ""
    )
    print(
        "[eval][vllm/{}] loading model={}{} tokenizer={} batch_size={}{}".format(
            mode,
            model_src,
            adapter_suffix,
            tokenizer_name,
            batch_label,
            speed_suffix,
        )
    )
    print(
        "[eval][vllm/{}] runtime profile={} enforce_eager={} chunked_prefill={} "
        "max_num_batched_tokens={} max_model_len={}".format(
            mode,
            getattr(args, "vllm_optimization_profile", "safe"),
            int(bool(getattr(args, "vllm_enforce_eager", True))),
            int(bool(getattr(args, "vllm_enable_chunked_prefill", True))),
            getattr(args, "vllm_max_num_batched_tokens", None) or "auto",
            getattr(args, "vllm_max_model_len", None) or "auto",
        )
    )
    if mode == "speed" and not bool(getattr(args, "vllm_enforce_eager", True)):
        print(
            "[eval][vllm/speed] graph profile requested; sparse SPEED batches "
            "keep internal eager guards until CUDA graph capture is validated."
        )
    try:
        llm = LLM(
            **_vllm_kwargs(
                args,
                model_src,
                tokenizer_name,
                hf_overrides,
                lora_rank=lora_rank,
            )
        )
    except Exception as exc:
        print(
            f"[eval][vllm/{mode}][error] vLLM engine initialization failed.",
            file=sys.stderr,
        )
        print(
            f"[eval][vllm/{mode}][hint] If the root cause mentions SM 12.x or "
            "`no kernel image`, reinstall with a CUDA 12.9+ torch stack "
            "(for example torch==2.11.0+cu129) and rebuild patched vLLM.",
            file=sys.stderr,
        )
        print(
            f"[eval][vllm/{mode}][hint] If the log mentions KV cache memory or "
            "max seq len, increase VLLM_GPU_MEMORY_UTILIZATION or pass "
            "VLLM_MAX_MODEL_LEN below the reported estimate.",
            file=sys.stderr,
        )
        print(
            f"[eval][vllm/{mode}][hint] For long-context downstream eval, keep "
            "MAX_DOC_TOKENS + MAX_NEW_TOKENS <= VLLM_MAX_MODEL_LEN.",
            file=sys.stderr,
        )
        raise exc

    total = 0
    scored_total = 0
    em_sum = 0.0
    f1_sum = 0.0
    latency_sum_s = 0.0
    latency_count = 0
    ttft_sum_s = 0.0
    ttft_count = 0
    tpot_sum_s = 0.0
    tpot_count = 0
    prompt_token_sum = 0
    upper_prompt_token_sum = 0
    max_prompt_tokens_seen = 0
    max_upper_prompt_tokens_seen = 0
    batch_count = 0
    summary_preds: list[str] = []
    summary_refs: list[str] = []
    longbench_v1_buckets: dict[str, list[float]] = {}

    batch_size = max(1, int(effective_batch_size))
    batch: list[dict[str, Any]] = []

    def flush_batch(rows: list[dict[str, Any]]) -> None:
        nonlocal total, scored_total, em_sum, f1_sum
        nonlocal latency_sum_s, latency_count, ttft_sum_s, ttft_count, tpot_sum_s, tpot_count
        nonlocal prompt_token_sum, upper_prompt_token_sum
        nonlocal max_prompt_tokens_seen, max_upper_prompt_tokens_seen, batch_count
        if not rows:
            return

        targets = [item for item in str(getattr(args, "speed_upper_targets", "bos,assistant")).split(",") if item.strip()]
        def make_generation_inputs(input_rows: list[dict[str, Any]], sampling_kwargs: dict[str, Any]):
            prompts = []
            sampling_params = []
            prompt_token_counts = []
            upper_prompt_token_counts = []
            for row in input_rows:
                row_sampling_kwargs = dict(sampling_kwargs)
                row_max_new_tokens = (row.get("metadata") or {}).get("max_new_tokens")
                if row_max_new_tokens:
                    row_sampling_kwargs["max_tokens"] = int(row_max_new_tokens)
                if mode == "speed":
                    row_prompts, row_params, row_encodings = build_vllm_speed_batch(
                        tokenizer,
                        [row["messages"]],
                        lower_k=int(getattr(args, "prefill_layers", 0) or 0),
                        speed_upper_targets=targets,
                        context=row.get("context"),
                        assistant_prefix=row.get("assistant_prefix"),
                        position_mode=position_mode,
                        **row_sampling_kwargs,
                    )
                    enc = row_encodings[0]
                    prompts.append(row_prompts[0])
                    sampling_params.append(row_params[0])
                    prompt_token_counts.append(int(enc.input_ids.numel()))
                    upper_prompt_token_counts.append(int(enc.upper_target_mask.sum().item()))
                else:
                    prompt_token_ids = _vanilla_prompt_token_ids(
                        host,
                        tokenizer,
                        row["messages"],
                        assistant_prefix=row.get("assistant_prefix"),
                    )
                    prompts.append({"prompt_token_ids": prompt_token_ids})
                    sampling_params.append(_make_sampling_params(row_sampling_kwargs))
                    prompt_token_counts.append(len(prompt_token_ids))
                    upper_prompt_token_counts.append(0)
            return prompts, sampling_params, prompt_token_counts, upper_prompt_token_counts

        sampling_base = _sampling_kwargs(host, args, stop_sequences)
        use_longbench_cot = False
        cot_enabled_fn = getattr(host, "longbench_uses_official_cot", None)
        if callable(cot_enabled_fn):
            use_longbench_cot = bool(cot_enabled_fn(args))
        first_sampling_base = dict(sampling_base)
        if use_longbench_cot:
            first_sampling_base["max_tokens"] = int(getattr(args, "longbench_cot_max_new_tokens", 1024) or 1024)
        prompts, sampling_params, prompt_token_counts, upper_prompt_token_counts = make_generation_inputs(
            rows,
            first_sampling_base,
        )

        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
                host._reset_cuda_peak()
            except Exception:
                pass
        batch_start = time.perf_counter()
        generate_kwargs = {"use_tqdm": False}
        outputs = llm.generate(prompts, sampling_params, **generate_kwargs)
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        batch_elapsed_s = time.perf_counter() - batch_start
        cot_texts: list[str | None] = [None] * len(rows)
        if use_longbench_cot:
            answer_rows: list[dict[str, Any]] = []
            for idx, (row, output) in enumerate(zip(rows, outputs)):
                generated = output.outputs[0] if getattr(output, "outputs", None) else None
                raw_cot = str(getattr(generated, "text", "") or "")
                cot_text = host._postprocess_eval_text(
                    raw_cot,
                    stop_sequences=stop_sequences,
                    task=task,
                    answer_extract=str(getattr(args, "answer_extract", "none") or "none"),
                )
                if bool(getattr(args, "vllm_trim_repeated_text", True)):
                    cot_text = _trim_adjacent_repeated_text(cot_text)
                cot_texts[idx] = cot_text
                answer_question = host.longbench_cot_answer_question(row["question"], cot_text)
                answer_messages = host.build_eval_messages(
                    args.prompt_template_mode,
                    args.system,
                    "",
                    answer_question,
                    include_query=True,
                    task=task,
                    fewshot_examples=[],
                    fewshot_format=args.fewshot_format,
                )
                answer_rows.append(
                    {
                        **row,
                        "messages": answer_messages,
                        "context": None,
                        "assistant_prefix": None,
                    }
                )
            answer_sampling_base = dict(sampling_base)
            prompts, sampling_params, answer_prompt_counts, answer_upper_counts = make_generation_inputs(
                answer_rows,
                answer_sampling_base,
            )
            answer_start = time.perf_counter()
            outputs = llm.generate(prompts, sampling_params, **generate_kwargs)
            if torch.cuda.is_available():
                try:
                    torch.cuda.synchronize()
                except Exception:
                    pass
            batch_elapsed_s += time.perf_counter() - answer_start
            prompt_token_counts = [
                int(first) + int(second)
                for first, second in zip(prompt_token_counts, answer_prompt_counts)
            ]
            upper_prompt_token_counts = [
                int(first) + int(second)
                for first, second in zip(upper_prompt_token_counts, answer_upper_counts)
            ]
        batch_count += 1
        prompt_token_sum += sum(prompt_token_counts)
        upper_prompt_token_sum += sum(upper_prompt_token_counts)
        max_prompt_tokens_seen = max(max_prompt_tokens_seen, max(prompt_token_counts, default=0))
        max_upper_prompt_tokens_seen = max(
            max_upper_prompt_tokens_seen,
            max(upper_prompt_token_counts, default=0),
        )
        trace = str(os.environ.get("SPEED_VLLM_TRACE", "") or "").strip().lower()
        if trace in {"1", "true", "yes", "on"}:
            ratio = (
                sum(upper_prompt_token_counts) / max(1, sum(prompt_token_counts))
                if mode == "speed"
                else 0.0
            )
            print(
                f"[eval][vllm/{mode}][batch] n={len(rows)} "
                f"prompt_tokens={sum(prompt_token_counts)} "
                f"upper_prompt_tokens={sum(upper_prompt_token_counts)} "
                f"upper_ratio={ratio:.6f}"
            )
        gpu_alloc_gb = None
        gpu_reserved_gb = None
        if resp_f or results_writer:
            try:
                gpu_alloc_gb, gpu_reserved_gb = host._read_cuda_peak_gb()
            except Exception:
                pass

        for row_idx, (row, prompt_tokens, upper_prompt_tokens, output) in enumerate(zip(rows, prompt_token_counts, upper_prompt_token_counts, outputs)):
            generated = output.outputs[0] if getattr(output, "outputs", None) else None
            raw_text = str(getattr(generated, "text", "") or "")
            text = host._postprocess_eval_text(
                raw_text,
                stop_sequences=stop_sequences,
                task=task,
                answer_extract=str(getattr(args, "answer_extract", "none") or "none"),
            )
            if bool(getattr(args, "vllm_trim_repeated_text", True)):
                text = _trim_adjacent_repeated_text(text)
            token_ids = list(getattr(generated, "token_ids", []) or [])
            response_tokens = len(token_ids) if token_ids else host._safe_len_tokens(tokenizer, text)
            cot_text = cot_texts[row_idx]
            if cot_text is not None:
                response_tokens += host._safe_len_tokens(tokenizer, cot_text)
            timings = _request_timing(output, response_tokens, batch_elapsed_s)
            pred, gold_answers, em, f1, best_gt, code_eval = _score_output(
                host,
                args,
                args.dataset,
                eval_mode,
                text,
                row["answers"],
                row.get("metadata") or {},
            )

            total += 1
            if eval_mode == "summary":
                summary_preds.append(pred)
                summary_refs.append(gold_answers[0] if gold_answers else "")
            elif eval_mode == "longbench_v1":
                f1_sum += float(f1 if f1 is not None else 0.0)
                scored_total += 1
                host.update_longbench_v1_buckets(longbench_v1_buckets, row.get("metadata") or {}, f1)
            elif em is not None:
                em_sum += float(em)
                f1_sum += float(f1 if f1 is not None else 0.0)
                scored_total += 1

            if timings.get("latency_s") is not None:
                latency_sum_s += float(timings["latency_s"])
                latency_count += 1
            if timings.get("ttft_s") is not None:
                ttft_sum_s += float(timings["ttft_s"])
                ttft_count += 1
            if timings.get("tpot_s") is not None:
                tpot_sum_s += float(timings["tpot_s"])
                tpot_count += 1

            row_base = _base_row(
                args,
                row,
                idx=total,
                task=task,
                prompt_tokens=prompt_tokens,
                response_tokens=response_tokens,
                text=text,
                timings=timings,
                batch_elapsed_s=batch_elapsed_s,
                upper_prompt_tokens=upper_prompt_tokens,
                gpu_alloc_gb=gpu_alloc_gb,
                gpu_reserved_gb=gpu_reserved_gb,
            )

            if resp_f:
                response_record = {"text": pred, "raw_text": text}
                if cot_text is not None:
                    response_record["cot_text"] = cot_text
                rec = {
                    **row_base,
                    "is_backbone": False,
                    "question": row["question"],
                    "documents": row["doc_parts"],
                    "document": row["document"],
                    "responses": [response_record],
                    "answers": gold_answers,
                    "em": em,
                    "f1": f1,
                    "is_correct": int(em) if em is not None else None,
                    "code_eval": code_eval,
                    "vllm_metrics": timings,
                }
                compact_fn = getattr(host, "_responses_jsonl_record", None)
                if callable(compact_fn):
                    rec = compact_fn(getattr(args, "dataset", None), rec)
                resp_f.write(json.dumps(rec, ensure_ascii=True) + "\n")
            if results_writer:
                csv_row = dict(row_base)
                csv_row["em"] = "" if em is None else em
                csv_row["f1"] = "" if f1 is None else f1
                csv_row["is_correct"] = "" if em is None else int(em)
                results_writer.writerow(csv_row)

            if args.log_every and total % int(args.log_every) == 0:
                if eval_mode == "summary":
                    print(
                        f"[eval] {total} | summary samples collected | "
                        f"latency={timings.get('latency_s'):.3f}s ttft={timings.get('ttft_s')}\n"
                        f"Doc tokens: {row['doc_tok_len']}\n"
                        f"Question: {row['question']}\n"
                        f"Reference: {(gold_answers[0] if gold_answers else '')[:200]}\n"
                        f"Predict: {pred[:200]}\n"
                    )
                else:
                    em_display = "NA" if em is None else str(int(em))
                    f1_display = "NA" if f1 is None else f"{float(f1):.4f}"
                    em_avg_display = "NA" if scored_total <= 0 else f"{em_sum/scored_total:.4f}"
                    f1_avg_display = "NA" if scored_total <= 0 else f"{f1_sum/scored_total:.4f}"
                    if eval_mode == "longbench_v1":
                        em_avg_display = "NA"
                    print(
                        f"[eval] {total} | em={em_display} | f1={f1_display} | "
                        f"EM={em_avg_display} | F1={f1_avg_display}\n"
                        f"latency={timings.get('latency_s'):.3f}s | ttft={timings.get('ttft_s')} | tpot={timings.get('tpot_s')}\n"
                        f"Doc tokens: {row['doc_tok_len']}\n"
                        f"Question: {row['question']}\n"
                        f"Gold: {best_gt}\n"
                        f"Predict: {pred[:1200] if eval_mode == 'code' else pred}\n"
                    )

    for record in _iter_records(
        host,
        args,
        tokenizer,
        data_iter,
        task,
        fewshot_pool,
        fixed_fewshot_signatures,
    ):
        batch.append(record)
        if len(batch) >= batch_size:
            flush_batch(batch)
            batch = []
    flush_batch(batch)

    if total == 0:
        raise RuntimeError("No eval samples found. Check dataset/split.")

    common = {
        "dataset": args.dataset,
        "split": args.split,
        "count": total,
        "avg_latency_s": (latency_sum_s / latency_count) if latency_count > 0 else None,
        "avg_ttft_s": (ttft_sum_s / ttft_count) if ttft_count > 0 else None,
        "avg_tpot_s": (tpot_sum_s / tpot_count) if tpot_count > 0 else None,
        "best_dir": str(args.best_dir),
        "lower_upper_position": getattr(args, "lower_upper_position", "compact"),
        "vllm_optimization_profile": getattr(args, "vllm_optimization_profile", "safe"),
        "vllm_enforce_eager": int(bool(getattr(args, "vllm_enforce_eager", True))),
        "vllm_batch_count": batch_count,
        "vllm_avg_prompt_tokens": (prompt_token_sum / total) if total > 0 else None,
        "vllm_avg_upper_prompt_tokens": (
            upper_prompt_token_sum / total if total > 0 else None
        ),
        "vllm_avg_upper_prompt_ratio": (
            upper_prompt_token_sum / prompt_token_sum if prompt_token_sum > 0 else None
        ),
        "vllm_max_prompt_tokens": max_prompt_tokens_seen,
        "vllm_max_upper_prompt_tokens": max_upper_prompt_tokens_seen,
    }
    if eval_mode == "summary":
        bleu = host.compute_bleu(summary_preds, summary_refs)
        bert = host.compute_bertscore(
            summary_preds,
            summary_refs,
            model_type=args.bertscore_model,
            lang=args.bertscore_lang,
            rescale_with_baseline=bool(int(args.bertscore_rescale)),
        )
        print(json.dumps({
            **common,
            "bleu": bleu,
            "bertscore_precision": bert.get("precision", 0.0),
            "bertscore_recall": bert.get("recall", 0.0),
            "bertscore_f1": bert.get("f1", 0.0),
        }, indent=2))
    else:
        payload = {
            **common,
            "scored_count": scored_total,
            "em": (em_sum / scored_total) if scored_total > 0 else None,
            "f1": (f1_sum / scored_total) if scored_total > 0 else None,
        }
        if eval_mode == "longbench_v1":
            payload["em"] = None
            payload["longbench_v1"] = host.summarize_longbench_v1_buckets(longbench_v1_buckets)
        print(json.dumps(payload, indent=2))

    if resp_f is not None:
        resp_f.close()
    if results_f is not None:
        results_f.close()
