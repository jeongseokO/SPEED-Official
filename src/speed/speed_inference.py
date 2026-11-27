#!/usr/bin/env python3
"""Compact SPEED inference.

The public surface intentionally mirrors the familiar Hugging Face generate
options while keeping the implementation SPEED-specific and small.
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import json
import os
import sys
import types
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES

try:
    from .prompt_templates import build_prompt_parts, build_user_content
except ImportError:
    from prompt_templates import build_prompt_parts, build_user_content

try:
    from .speed_utils.structured_prompt import (
        apply_chat_template as _structured_apply_chat_template,
        assistant_header_ids as _assistant_header_ids,
        lcp_len,
        render_chat_for_generation as _structured_render_chat_for_generation,
        tokens_from_messages,
    )
except ImportError:
    try:
        from speed_utils.structured_prompt import (
            apply_chat_template as _structured_apply_chat_template,
            assistant_header_ids as _assistant_header_ids,
            lcp_len,
            render_chat_for_generation as _structured_render_chat_for_generation,
            tokens_from_messages,
        )
    except ImportError:
        from structured_prompt import (
            apply_chat_template as _structured_apply_chat_template,
            assistant_header_ids as _assistant_header_ids,
            lcp_len,
            render_chat_for_generation as _structured_render_chat_for_generation,
            tokens_from_messages,
        )

try:
    from .modeling.speed_modeling_common import normalize_lower_upper_position
except ImportError:
    try:
        from .speed_modeling_common import normalize_lower_upper_position
    except ImportError:
        from speed_modeling_common import normalize_lower_upper_position


TARGET_MODULES = {
    "llama": ("transformers.models.llama.modeling_llama", ("LlamaModel", "LlamaForCausalLM")),
    "qwen3": ("transformers.models.qwen3.modeling_qwen3", ("Qwen3Model", "Qwen3ForCausalLM")),
    "mistral": ("transformers.models.mistral.modeling_mistral", ("MistralModel", "MistralForCausalLM")),
    "ministral3": ("transformers.models.ministral3.modeling_ministral3", ("Ministral3Model", "Ministral3ForCausalLM")),
    "mistral3": ("transformers.models.mistral3.modeling_mistral3", ("Mistral3Model", MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES["mistral3"])),
}

MISTRAL_ASSIST_START = "<Mistral_start>"
DEFAULT_SPEED_MODELING_PATH = str(Path(__file__).with_name("modeling") / "modeling_speed_llama.py")
DEFAULT_SPEED_MODELING_FILES = {
    "llama": "modeling_speed_llama.py",
    "qwen3": "modeling_speed_qwen3.py",
    "mistral": "modeling_speed_mistral.py",
    "ministral3": "modeling_speed_ministral3.py",
    "mistral3": "modeling_speed_mistral3.py",
}


def _set_lower_upper_position(value: Optional[str]) -> Optional[str]:
    if value is None or str(value).strip() == "":
        return None
    mode = normalize_lower_upper_position(value)
    os.environ["LOWER_UPPER_POSITION"] = mode
    os.environ["SPEED_LOWER_UPPER_POSITION"] = mode
    return mode


@dataclass
class SpeedEncoding:
    input_ids: torch.LongTensor
    upper_target_mask: torch.BoolTensor
    assistant_start: int
    text: str
    role_spans: dict[str, list[tuple[int, int]]]
    context_span: Optional[tuple[int, int]] = None


def _is_mistral_template(tokenizer) -> bool:
    tmpl = getattr(tokenizer, "chat_template", "") or ""
    name = getattr(getattr(tokenizer, "init_kwargs", {}), "get", lambda k, d=None: d)(
        "name_or_path", ""
    )
    return "[INST]" in tmpl or "mistral" in str(name).lower() or "mistral" in tmpl.lower()


def ensure_mistral_special_token(tokenizer, model=None) -> bool:
    if not _is_mistral_template(tokenizer):
        return False
    vocab = set(tokenizer.get_vocab().keys())
    if MISTRAL_ASSIST_START in vocab:
        return False
    try:
        current = tokenizer.special_tokens_map_extended.get("additional_special_tokens", []) or []
    except AttributeError:
        current = getattr(tokenizer, "additional_special_tokens", []) or []
    added = tokenizer.add_special_tokens(
        {"additional_special_tokens": list(current) + [MISTRAL_ASSIST_START]}
    )
    if added and model is not None:
        try:
            model.resize_token_embeddings(len(tokenizer))
        except Exception:
            pass
    return bool(added)


def infer_model_family(model_name: str, model_family_arg: str = "auto") -> str:
    explicit = str(model_family_arg or "auto").strip().lower()
    if explicit and explicit != "auto":
        return explicit
    name = str(model_name or "").lower()
    if "qwen3" in name or "qwen-3" in name:
        return "qwen3"
    if "ministral-3" in name or "ministral3" in name or "mistral-3" in name or "mistral3" in name:
        return "mistral3"
    if "mistral" in name or "ministral" in name:
        return "mistral"
    return "llama"


def _infer_model_family_from_config(config_data: dict[str, Any], fallback_name: str, model_family_arg: str = "auto") -> str:
    explicit = str(model_family_arg or "auto").strip().lower()
    if explicit and explicit != "auto":
        return explicit
    for key in ("speed_modeling_family", "modeling_family"):
        value = config_data.get(key)
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    model_type = str(config_data.get("model_type") or "").lower()
    text_cfg = config_data.get("text_config") if isinstance(config_data.get("text_config"), dict) else {}
    text_model_type = str(text_cfg.get("model_type") or "").lower()
    arch = " ".join(str(x) for x in config_data.get("architectures", [])).lower()
    joined = " ".join([str(fallback_name or "").lower(), model_type, text_model_type, arch])
    if "qwen3" in joined or "qwen-3" in joined:
        return "qwen3"
    if model_type == "mistral3" or "mistral3" in joined or "ministral-3" in joined:
        return "mistral3"
    if text_model_type == "ministral3" or "ministral3" in joined:
        return "ministral3"
    if "mistral" in joined or "ministral" in joined:
        return "mistral"
    return "llama"


def _read_config_data(model_name_or_path: str, revision: Optional[str] = None) -> dict[str, Any]:
    path = Path(str(model_name_or_path)).expanduser()
    if path.is_dir() and (path / "config.json").is_file():
        try:
            return json.loads((path / "config.json").read_text(encoding="utf-8"))
        except Exception:
            return {}
    try:
        from transformers.utils import cached_file

        resolved = cached_file(str(model_name_or_path), "config.json", revision=revision)
        if resolved:
            return json.loads(Path(resolved).read_text(encoding="utf-8"))
    except Exception:
        return {}
    return {}


def resolve_speed_modeling_path(speed_modeling_path: str, model_family: str, base_dir: Optional[Path] = None) -> str:
    raw = str(speed_modeling_path or "").strip()
    if raw and raw not in {"auto", "default"}:
        cand = Path(raw).expanduser()
        if cand.is_file():
            return str(cand.resolve())
        if base_dir is not None:
            for rel in (base_dir / raw, base_dir / "modeling" / raw):
                if rel.is_file():
                    return str(rel.resolve())
        return raw
    family = str(model_family or "llama").strip().lower()
    filename = DEFAULT_SPEED_MODELING_FILES.get(family, DEFAULT_SPEED_MODELING_FILES["llama"])
    base = base_dir or Path(__file__).resolve().parent
    candidates = [
        base / filename,
        base / "modeling" / filename,
        Path(__file__).resolve().parent / filename,
        Path(__file__).resolve().parent / "modeling" / filename,
    ]
    for cand in candidates:
        if cand.is_file():
            return str(cand.resolve())
    return str((base / filename).resolve())


def apply_chat_template(tokenizer, messages, add_generation_prompt: bool):
    return _structured_apply_chat_template(
        tokenizer,
        messages,
        add_generation_prompt=bool(add_generation_prompt),
    )


def build_messages(
    system: str,
    document: str,
    question: str,
    include_query: bool = True,
    task: str = "qa_doc",
):
    query = question if include_query else ""
    user = build_user_content(task, query, document) or str(query or document or "")
    messages = []
    if system:
        messages.append({"role": "system", "content": str(system)})
    messages.append({"role": "user", "content": user})
    return messages


def _build_speed_inputs(
    tokenizer,
    system: str,
    document: str,
    question: str,
    *,
    task: str = "qa_doc",
    device: str,
):
    doc_text, query_text = build_prompt_parts(task, question, document)
    msgs = build_messages(system, document, question, include_query=True, task=task)
    ids_hdr = tokens_from_messages(tokenizer, msgs, device, add_generation_prompt=True)
    if system:
        ids_sys = tokens_from_messages(
            tokenizer,
            [{"role": "system", "content": system}],
            device,
            add_generation_prompt=False,
        )
    else:
        ids_sys = ids_hdr[:, :0]
    hdr_tail = _assistant_header_ids(tokenizer, device)
    ids_sys_user = None
    if hdr_tail is not None and hdr_tail.numel() > 0:
        tail_len = hdr_tail.size(1)
        if ids_hdr.size(1) >= tail_len and (ids_hdr[:, -tail_len:] == hdr_tail).all():
            ids_sys_user = ids_hdr[:, :-tail_len]
    if ids_sys_user is None:
        ids_sys_user = tokens_from_messages(tokenizer, msgs, device, add_generation_prompt=False)
        hdr_tail = ids_hdr[:, ids_sys_user.size(1):]
    if ids_sys_user.size(1) < ids_sys.size(1):
        raise ValueError("System-only tokens longer than system+user tokens.")
    user_ids_full = ids_sys_user[:, ids_sys.size(1):]

    user_content_full = str(msgs[-1].get("content") or "")
    doc_prefix_text = f"{doc_text}\n\n" if query_text and doc_text else user_content_full
    user_doc_ids = user_ids_full[:, 0:0]
    user_q_ids = user_ids_full[:, 0:0]
    if user_ids_full.size(1) > 0:
        empty_msgs = []
        if system:
            empty_msgs.append({"role": "system", "content": system})
        empty_msgs.append({"role": "user", "content": ""})
        ids_empty = tokens_from_messages(tokenizer, empty_msgs, device, add_generation_prompt=False)
        header_prefix_len = lcp_len(ids_empty, ids_sys_user)
        user_header_len = max(0, header_prefix_len - ids_sys.size(1))
        doc_prefix_len = len(tokenizer(doc_prefix_text, add_special_tokens=False).input_ids) if doc_prefix_text else 0
        doc_end = min(user_ids_full.size(1), user_header_len + doc_prefix_len)
        user_doc_ids = user_ids_full[:, :doc_end]
        user_q_ids = user_ids_full[:, doc_end:]

    return {
        "prompt_ids": ids_hdr,
        "system_ids": ids_sys,
        "system_user_ids": ids_sys_user,
        "user_ids_full": user_ids_full,
        "user_doc_ids": user_doc_ids,
        "user_q_ids": user_q_ids,
        "hdr_tail": hdr_tail,
    }


def build_messages_for_speed(
    tokenizer,
    system: str,
    document: str,
    question: str,
    *,
    task: str = "qa_doc",
    device: str,
):
    return _build_speed_inputs(
        tokenizer,
        system=system,
        document=document,
        question=question,
        task=task,
        device=device,
    )


def _repo_has_pretrained_weights(repo_path: Path) -> bool:
    repo_path = Path(repo_path)
    names = (
        "pytorch_model.bin",
        "pytorch_model.bin.index.json",
        "model.safetensors",
        "model.safetensors.index.json",
    )
    return any((repo_path / name).is_file() for name in names) or any(
        repo_path.glob("pytorch_model-*-of-*.bin")
    ) or any(repo_path.glob("model-*-of-*.safetensors"))


def _pick_vocab_weight_key(keys) -> Optional[str]:
    key_list = list(keys)
    preferred = (
        "model.embed_tokens.weight",
        "embed_tokens.weight",
        "model.decoder.embed_tokens.weight",
        "transformer.wte.weight",
        "lm_head.weight",
        "model.lm_head.weight",
    )
    for key in preferred:
        if key in key_list:
            return key
    suffixes = (
        "embed_tokens.weight",
        "decoder.embed_tokens.weight",
        "wte.weight",
        "lm_head.weight",
    )
    for suffix in suffixes:
        for key in key_list:
            if str(key).endswith(suffix):
                return str(key)
    return None


def _load_state_dict_meta(path: Path):
    try:
        return torch.load(path, map_location="meta", weights_only=True)
    except TypeError:
        return torch.load(path, map_location="meta")


def _weight_rows_from_file(path: Path, tensor_key: Optional[str] = None) -> Optional[int]:
    path = Path(path)
    try:
        suffixes = path.suffixes
    except Exception:
        suffixes = []
    try:
        if suffixes[-1:] == [".safetensors"] or suffixes[-2:] == [".model", ".safetensors"]:
            from safetensors import safe_open

            with safe_open(str(path), framework="pt", device="cpu") as handle:
                chosen = tensor_key or _pick_vocab_weight_key(handle.keys())
                if not chosen:
                    return None
                shape = handle.get_slice(chosen).get_shape()
                return int(shape[0]) if len(shape) >= 2 else None
        state = _load_state_dict_meta(path)
        if not isinstance(state, dict):
            return None
        chosen = tensor_key if tensor_key in state else _pick_vocab_weight_key(state.keys())
        if not chosen:
            return None
        tensor = state.get(chosen)
        if isinstance(tensor, torch.Tensor) and tensor.ndim >= 2:
            return int(tensor.shape[0])
    except Exception:
        return None
    return None


def _infer_checkpoint_vocab_size(repo_path: Path) -> Optional[int]:
    repo_path = Path(repo_path)
    for index_name in ("pytorch_model.bin.index.json", "model.safetensors.index.json"):
        index_path = repo_path / index_name
        if not index_path.is_file():
            continue
        try:
            data = json.loads(index_path.read_text(encoding="utf-8"))
        except Exception:
            continue
        weight_map = data.get("weight_map")
        if not isinstance(weight_map, dict):
            continue
        tensor_key = _pick_vocab_weight_key(weight_map.keys())
        if not tensor_key:
            continue
        shard = weight_map.get(tensor_key)
        if not shard:
            continue
        rows = _weight_rows_from_file(repo_path / shard, tensor_key=tensor_key)
        if rows is not None and rows > 0:
            return rows
    for name in ("pytorch_model.bin", "model.safetensors"):
        rows = _weight_rows_from_file(repo_path / name) if (repo_path / name).is_file() else None
        if rows is not None and rows > 0:
            return rows
    for pattern in ("pytorch_model-*-of-*.bin", "model-*-of-*.safetensors"):
        for weight_path in sorted(repo_path.glob(pattern)):
            rows = _weight_rows_from_file(weight_path)
            if rows is not None and rows > 0:
                return rows
    return None


def _normalize_special_token_values(raw_value: Any) -> list[str]:
    if not isinstance(raw_value, list):
        return []
    out: list[str] = []
    for item in raw_value:
        token = ""
        if isinstance(item, str):
            token = item
        elif isinstance(item, dict):
            for key in ("content", "token", "text"):
                value = item.get(key)
                if isinstance(value, str) and value:
                    token = value
                    break
        if token:
            out.append(token)
    return out


def _checkpoint_special_token_candidates(checkpoint_repo_path: Path) -> list[str]:
    candidates: list[str] = []
    for filename in ("config.json", "tokenizer_config.json", "special_tokens_map.json"):
        path = Path(checkpoint_repo_path) / filename
        if not path.is_file():
            continue
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        candidates.extend(_normalize_special_token_values(payload.get("speed_suffix_special_tokens")))
        candidates.extend(_normalize_special_token_values(payload.get("additional_special_tokens")))
        decoder = payload.get("added_tokens_decoder")
        if isinstance(decoder, dict):
            for _, value in sorted(
                decoder.items(),
                key=lambda item: int(item[0]) if str(item[0]).isdigit() else str(item[0]),
            ):
                candidates.extend(_normalize_special_token_values([value]))
    deduped: list[str] = []
    seen: set[str] = set()
    for token in candidates:
        if token and token not in seen:
            seen.add(token)
            deduped.append(token)
    return deduped


def _expand_tokenizer_placeholders(tokenizer, target_vocab_size: int) -> int:
    try:
        current = int(len(tokenizer))
    except Exception:
        return 0
    if int(target_vocab_size) <= current:
        return 0
    missing = int(target_vocab_size) - current
    placeholders = [f"<|speed_missing_token_{idx}|>" for idx in range(missing)]
    try:
        return int(tokenizer.add_tokens(placeholders, special_tokens=True) or 0)
    except Exception:
        return 0


def _align_tokenizer_with_checkpoint_vocab(
    tokenizer,
    checkpoint_repo_path: Path,
    target_vocab_size: int,
) -> dict[str, int]:
    report = {
        "checkpoint_vocab_size": int(target_vocab_size or 0),
        "tokenizer_vocab_size_before": 0,
        "checkpoint_special_candidate_count": 0,
        "checkpoint_specials_missing_before": 0,
        "added_checkpoint_specials": 0,
        "tokenizer_vocab_size_after_specials": 0,
        "padding_gap_before_placeholders": 0,
        "added_placeholders": 0,
        "tokenizer_vocab_size_after": 0,
    }
    try:
        current = int(len(tokenizer))
    except Exception:
        return report
    report["tokenizer_vocab_size_before"] = current
    report["tokenizer_vocab_size_after_specials"] = current
    report["tokenizer_vocab_size_after"] = current
    if int(target_vocab_size) <= current:
        return report

    specials = _checkpoint_special_token_candidates(Path(checkpoint_repo_path))
    report["checkpoint_special_candidate_count"] = len(specials)
    try:
        vocab = set(tokenizer.get_vocab().keys())
    except Exception:
        vocab = set()
    missing_specials = [token for token in specials if token not in vocab]
    report["checkpoint_specials_missing_before"] = len(missing_specials)

    gap = int(target_vocab_size) - current
    tokens_to_add = missing_specials[:gap]
    added_specials = 0
    if tokens_to_add:
        try:
            current_specials = tokenizer.special_tokens_map_extended.get("additional_special_tokens", []) or []
            added_specials = int(
                tokenizer.add_special_tokens(
                    {"additional_special_tokens": list(current_specials) + tokens_to_add}
                )
                or 0
            )
        except Exception:
            try:
                added_specials = int(tokenizer.add_tokens(tokens_to_add, special_tokens=True) or 0)
            except Exception:
                added_specials = 0
    report["added_checkpoint_specials"] = added_specials
    try:
        after_specials = int(len(tokenizer))
    except Exception:
        after_specials = current + added_specials
    report["tokenizer_vocab_size_after_specials"] = after_specials
    report["padding_gap_before_placeholders"] = max(0, int(target_vocab_size) - after_specials)
    if int(target_vocab_size) > after_specials:
        report["added_placeholders"] = _expand_tokenizer_placeholders(tokenizer, int(target_vocab_size))
    try:
        report["tokenizer_vocab_size_after"] = int(len(tokenizer))
    except Exception:
        report["tokenizer_vocab_size_after"] = after_specials + report["added_placeholders"]
    return report


def _log_tokenizer_checkpoint_alignment(log_prefix: str, report: dict[str, int], *, print_fn=print) -> None:
    added_specials = int(report.get("added_checkpoint_specials", 0) or 0)
    added_placeholders = int(report.get("added_placeholders", 0) or 0)
    if added_specials <= 0 and added_placeholders <= 0:
        return
    before = int(report.get("tokenizer_vocab_size_before", 0) or 0)
    after_specials = int(report.get("tokenizer_vocab_size_after_specials", before) or before)
    after = int(report.get("tokenizer_vocab_size_after", after_specials) or after_specials)
    missing_specials = int(report.get("checkpoint_specials_missing_before", 0) or 0)
    if added_specials > 0:
        print_fn(
            f"{log_prefix}[info] tokenizer vocab is smaller than checkpoint embeddings; "
            f"recovered {added_specials} checkpoint special tokens ({before} -> {after_specials})."
        )
    if added_placeholders > 0:
        level = "warn" if missing_specials > 0 else "info"
        print_fn(
            f"{log_prefix}[{level}] checkpoint embeddings exceed tokenizer vocab; "
            f"added {added_placeholders} placeholder special tokens to preserve id alignment "
            f"({after_specials} -> {after})."
        )


def _log_config_checkpoint_vocab_alignment(
    log_prefix: str,
    *,
    config_vocab_size: int,
    checkpoint_vocab_size: int,
    tokenizer_vocab_size: int,
    alignment_report: Optional[dict[str, int]] = None,
    print_fn=print,
) -> None:
    if int(checkpoint_vocab_size or 0) <= 0 or int(checkpoint_vocab_size) == int(config_vocab_size or 0):
        return
    final_tokenizer_vocab = int(tokenizer_vocab_size or 0)
    missing_specials = 0
    if alignment_report is not None:
        final_tokenizer_vocab = int(
            alignment_report.get("tokenizer_vocab_size_after", final_tokenizer_vocab) or final_tokenizer_vocab
        )
        missing_specials = int(alignment_report.get("checkpoint_specials_missing_before", 0) or 0)
    if final_tokenizer_vocab >= int(checkpoint_vocab_size) and missing_specials <= 0:
        print_fn(
            f"{log_prefix}[info] config vocab_size ({config_vocab_size}) lags tokenizer/checkpoint "
            f"embeddings ({checkpoint_vocab_size}); using checkpoint size."
        )
        return
    padding_rows = max(0, int(checkpoint_vocab_size) - final_tokenizer_vocab)
    if padding_rows > 0 and missing_specials <= 0:
        print_fn(
            f"{log_prefix}[info] config vocab_size ({config_vocab_size}) lags checkpoint embeddings "
            f"({checkpoint_vocab_size}); using checkpoint size. tokenizer vocab is {final_tokenizer_vocab}, "
            f"so {padding_rows} rows are embedding padding/alignment."
        )
        return
    print_fn(
        f"{log_prefix}[warn] config vocab_size ({config_vocab_size}) does not match checkpoint embeddings "
        f"({checkpoint_vocab_size}); using checkpoint size."
    )


def _dtype(value: str):
    if isinstance(value, torch.dtype):
        return value
    value = str(value or "auto").lower()
    if value == "auto":
        return "auto"
    if value in {"bf16", "bfloat16", "torch.bfloat16"}:
        return torch.bfloat16
    if value in {"fp16", "float16", "half", "torch.float16"}:
        return torch.float16
    if value in {"fp32", "float32", "torch.float32"}:
        return torch.float32
    raise ValueError(f"unsupported torch_dtype={value!r}")


def load_custom_modeling(modeling_path: str, model_family: str = "llama"):
    model_family = str(model_family or "llama").strip().lower()
    if model_family not in TARGET_MODULES:
        raise ValueError(f"unsupported model_family={model_family!r}")
    target_name, expected = TARGET_MODULES[model_family]
    sys.modules.pop(target_name, None)
    raw_path = Path(str(modeling_path or "")).expanduser()
    candidates = [raw_path]
    if not raw_path.is_absolute():
        package_dir = Path(__file__).resolve().parent
        candidates.extend([package_dir / raw_path, package_dir / "modeling" / raw_path])
    path = next((cand.resolve() for cand in candidates if cand.is_file()), raw_path.resolve())
    if not path.is_file():
        raise FileNotFoundError(path)
    model_dir = str(path.parent)
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    spec = importlib.util.spec_from_file_location(target_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load modeling spec: {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[target_name] = module
    spec.loader.exec_module(module)
    for name in expected:
        if not hasattr(module, name):
            raise RuntimeError(f"{path} does not define {name}")
    return module


def load_speed_model(
    model_name_or_path: str,
    *,
    speed_modeling_path: str = "",
    model_family: str = "auto",
    torch_dtype: str = "auto",
    dtype: Optional[Any] = None,
    device_map: Optional[str] = None,
    device: Optional[str] = None,
    trust_remote_code: bool = True,
    cache_dir: Optional[str] = None,
    local_files_only: bool = False,
    revision: Optional[str] = None,
    tokenizer_name: Optional[str] = None,
    load_tokenizer: bool = True,
    speed_generate: bool = False,
    speed_layers: Optional[int] = None,
    speed_attn: str = "causal",
    speed_upper_targets: Optional[Iterable[str]] = None,
    lower_upper_position: Optional[str] = None,
    speed_no_upper_attn: bool = False,
    speed_see_past_assistant: bool = False,
    speed_seed_mode: str = "prefill_header",
    speed_replay_module: str = "none",
    speed_last_layer_module: str = "none",
    speed_replay_per_layers: int = -1,
    num_specials: int = 0,
    force_custom_modeling: bool = False,
    attn_impl: Optional[str] = None,
    attn_implementation: Optional[str] = None,
    _attn_implementation: Optional[str] = None,
):
    resolved_lower_upper_position = _set_lower_upper_position(lower_upper_position)
    config_data = _read_config_data(model_name_or_path, revision=revision)
    model_family = _infer_model_family_from_config(config_data, model_name_or_path, model_family)
    speed_modeling_path = resolve_speed_modeling_path(
        speed_modeling_path or str(config_data.get("speed_modeling_file") or ""),
        model_family,
        base_dir=Path(__file__).resolve().parent,
    )
    custom_mod = load_custom_modeling(speed_modeling_path, model_family=model_family)
    tokenizer_ref = tokenizer_name or model_name_or_path
    tokenizer = None
    if load_tokenizer or speed_generate or force_custom_modeling:
        tokenizer_kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
        if cache_dir:
            tokenizer_kwargs["cache_dir"] = cache_dir
        tokenizer_kwargs["local_files_only"] = bool(local_files_only)
        if revision:
            tokenizer_kwargs["revision"] = revision
        tokenizer = AutoTokenizer.from_pretrained(tokenizer_ref, **tokenizer_kwargs)
    kwargs: dict[str, Any] = {"trust_remote_code": trust_remote_code}
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    kwargs["local_files_only"] = bool(local_files_only)
    dtype_value = dtype if dtype is not None else torch_dtype
    resolved_dtype = _dtype(str(dtype_value or "auto"))
    if resolved_dtype != "auto":
        kwargs["torch_dtype"] = resolved_dtype
    if revision:
        kwargs["revision"] = revision
    if device_map:
        kwargs["device_map"] = device_map
    attn_value = attn_implementation or _attn_implementation or attn_impl
    if attn_value:
        kwargs["attn_implementation"] = attn_value
    if model_family == "qwen3":
        model_cls = custom_mod.Qwen3ForCausalLM
    elif model_family == "mistral":
        model_cls = custom_mod.MistralForCausalLM
    elif model_family == "ministral3":
        model_cls = custom_mod.Ministral3ForCausalLM
    elif model_family == "mistral3":
        model_cls = custom_mod.Mistral3ForConditionalGeneration
    else:
        model_cls = custom_mod.LlamaForCausalLM
    model = model_cls.from_pretrained(model_name_or_path, **kwargs)
    if tokenizer is not None:
        ensure_mistral_special_token(tokenizer, model)
    if device and not device_map:
        model.to(device)
    if tokenizer is not None and tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    if speed_generate or force_custom_modeling:
        if tokenizer is None:
            raise RuntimeError("SPEED generation requires a tokenizer; pass tokenizer_name or load_tokenizer=True")
        _attach_speed_generate(
            model,
            tokenizer,
            lower_k=int(speed_layers or 0),
            prefill_attn=str(speed_attn or "causal"),
            no_upper_attn=bool(speed_no_upper_attn),
            speed_upper_targets=speed_upper_targets,
            lower_upper_position=resolved_lower_upper_position,
        )
        setattr(model, "_speed_inference_path", "speed")
        setattr(model, "_speed_lower_upper_position", resolved_lower_upper_position or normalize_lower_upper_position())
        setattr(model, "_speed_see_past_assistant", bool(speed_see_past_assistant))
        setattr(model, "_speed_seed_mode", speed_seed_mode)
        setattr(model, "_speed_replay_module", speed_replay_module or speed_last_layer_module or "none")
        setattr(model, "_speed_replay_per_layers", int(speed_replay_per_layers or -1))
        setattr(model, "speed_num_specials", int(num_specials or 0))
    return model, tokenizer


def _common_prefix_len(a: Sequence[int], b: Sequence[int]) -> int:
    n = min(len(a), len(b))
    i = 0
    while i < n and int(a[i]) == int(b[i]):
        i += 1
    return i


def _common_suffix_len(a: Sequence[int], b: Sequence[int], prefix_limit: int) -> int:
    max_len = min(len(a), len(b)) - int(prefix_limit)
    i = 0
    while i < max_len and int(a[len(a) - 1 - i]) == int(b[len(b) - 1 - i]):
        i += 1
    return i


def _tokenize_text(tokenizer, text: str) -> list[int]:
    return list(tokenizer(text, add_special_tokens=False).input_ids)


def _render_chat(tokenizer, messages: list[dict[str, str]], *, add_generation_prompt: bool, continue_final_message: bool = False) -> str:
    return _structured_apply_chat_template(
        tokenizer,
        messages,
        add_generation_prompt=bool(add_generation_prompt),
        continue_final_message=bool(continue_final_message),
    )


def _with_context(messages: list[dict[str, str]], context: Optional[str]) -> tuple[list[dict[str, str]], Optional[str]]:
    copied = copy.deepcopy(messages)
    if not context:
        return copied, None
    for idx in range(len(copied) - 1, -1, -1):
        if copied[idx].get("role") == "user":
            prefix = f"Context: {context}\n"
            copied[idx]["content"] = prefix + str(copied[idx].get("content", ""))
            return copied, prefix
    raise ValueError("context was provided but no user message exists")


def _render_for_generation(tokenizer, messages: list[dict[str, str]], assistant_prefix: Optional[str]) -> str:
    return _structured_render_chat_for_generation(
        tokenizer,
        messages,
        assistant_prefix=assistant_prefix,
    )


def _message_prefix_ids(tokenizer, messages: list[dict[str, str]], end: int) -> list[int]:
    if end <= 0:
        return []
    return _tokenize_text(tokenizer, _render_chat(tokenizer, messages[:end], add_generation_prompt=False))


def _role_spans(tokenizer, messages: list[dict[str, str]], final_ids: list[int]) -> dict[str, list[tuple[int, int]]]:
    spans: dict[str, list[tuple[int, int]]] = {}
    prev = 0
    for idx, msg in enumerate(messages):
        cur_ids = _message_prefix_ids(tokenizer, messages, idx + 1)
        cur = _common_prefix_len(cur_ids, final_ids)
        if cur > prev:
            spans.setdefault(str(msg.get("role", "")), []).append((prev, cur))
        prev = max(prev, cur)
    return spans


def _normalize_targets(targets: Iterable[str]) -> set[str]:
    if isinstance(targets, str):
        targets = [item for item in targets.replace(";", ",").replace("+", ",").replace("|", ",").split(",")]
    aliases = {
        "": "",
        "all": "all",
        "bos": "bos",
        "system": "system",
        "user": "user",
        "assistant": "assistant",
        "assisatnt": "assistant",
        "ast": "assistant",
    }
    out = set()
    for item in targets:
        key = str(item).strip().lower()
        mapped = aliases.get(key)
        if mapped is None:
            raise ValueError(f"unknown SPEED upper target: {item!r}")
        if mapped == "all":
            out.update({"bos", "system", "user", "assistant"})
        elif mapped:
            out.add(mapped)
    return out or {"bos", "assistant"}


def encode_speed_chat(
    tokenizer,
    messages: list[dict[str, str]],
    *,
    context: Optional[str] = None,
    assistant_prefix: Optional[str] = None,
    speed_upper_targets: Iterable[str] = ("bos", "assistant"),
) -> SpeedEncoding:
    messages_with_context, _ = _with_context(messages, context)
    text = _render_for_generation(tokenizer, messages_with_context, assistant_prefix)
    ids = _tokenize_text(tokenizer, text)
    if not ids:
        raise ValueError("chat template produced no tokens")

    base_text = _render_chat(tokenizer, messages_with_context, add_generation_prompt=False)
    base_ids = _tokenize_text(tokenizer, base_text)
    assistant_start = _common_prefix_len(base_ids, ids)
    if assistant_start >= len(ids):
        raise ValueError("chat template did not produce an assistant generation seed")

    spans = _role_spans(tokenizer, messages_with_context, ids)
    targets = _normalize_targets(speed_upper_targets)
    mask = torch.zeros(len(ids), dtype=torch.bool)
    if "bos" in targets:
        mask[0] = True
    for role in ("system", "user"):
        if role in targets:
            for start, end in spans.get(role, []):
                mask[start:min(end, assistant_start)] = True
    if "assistant" in targets:
        mask[assistant_start:] = True

    context_span = None
    if context:
        no_context_text = _render_for_generation(tokenizer, copy.deepcopy(messages), assistant_prefix)
        no_context_ids = _tokenize_text(tokenizer, no_context_text)
        start = _common_prefix_len(no_context_ids, ids)
        suffix = _common_suffix_len(no_context_ids, ids, start)
        end = len(ids) - suffix
        if start < end:
            mask[start:end] = False
            context_span = (start, end)
    if not bool(mask[assistant_start:].any().item()):
        mask[assistant_start:] = True

    return SpeedEncoding(
        input_ids=torch.tensor(ids, dtype=torch.long),
        upper_target_mask=mask,
        assistant_start=int(assistant_start),
        text=text,
        role_spans=spans,
        context_span=context_span,
    )


def _as_batch_messages(messages: Any) -> list[list[dict[str, str]]]:
    if isinstance(messages, str):
        return [[{"role": "user", "content": messages}]]
    if isinstance(messages, list) and messages and isinstance(messages[0], dict):
        return [messages]
    if isinstance(messages, list) and all(isinstance(row, list) for row in messages):
        return messages
    raise ValueError("messages must be a string, a message list, or a batch of message lists")


def _logits_warp(logits: torch.Tensor, *, temperature: float = 1.0, top_k: int = 0, top_p: float = 1.0) -> torch.Tensor:
    logits = logits.float()
    if temperature is not None and float(temperature) > 0 and float(temperature) != 1.0:
        logits = logits / float(temperature)
    if int(top_k or 0) > 0:
        k = min(int(top_k), int(logits.size(-1)))
        threshold = torch.topk(logits, k, dim=-1).values[..., -1, None]
        logits = logits.masked_fill(logits < threshold, torch.finfo(logits.dtype).min)
    if float(top_p or 1.0) < 1.0:
        sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
        probs = torch.softmax(sorted_logits, dim=-1)
        remove = probs.cumsum(dim=-1) > float(top_p)
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_logits = sorted_logits.masked_fill(remove, torch.finfo(logits.dtype).min)
        logits = torch.full_like(logits, torch.finfo(logits.dtype).min).scatter(-1, sorted_idx, sorted_logits)
    return logits


def _next_token(logits: torch.Tensor, *, do_sample: bool, temperature: float, top_k: int, top_p: float) -> torch.LongTensor:
    warped = _logits_warp(logits, temperature=temperature, top_k=top_k, top_p=top_p)
    if do_sample:
        return torch.multinomial(torch.softmax(warped, dim=-1), num_samples=1)
    return torch.argmax(warped, dim=-1, keepdim=True)


def _eos_tensor(eos_token_id, device) -> Optional[torch.LongTensor]:
    if eos_token_id is None:
        return None
    if isinstance(eos_token_id, int):
        return torch.tensor([eos_token_id], device=device, dtype=torch.long)
    return torch.tensor(list(eos_token_id), device=device, dtype=torch.long)


def _contains_eos(tokens: torch.LongTensor, eos_ids: Optional[torch.LongTensor]) -> torch.BoolTensor:
    if eos_ids is None:
        return torch.zeros(tokens.size(0), device=tokens.device, dtype=torch.bool)
    return (tokens == eos_ids.view(1, -1)).any(dim=1)


def _pad_sequences(sequences: list[torch.LongTensor], pad_token_id: int) -> torch.LongTensor:
    max_len = max(int(seq.numel()) for seq in sequences)
    out = torch.full((len(sequences), max_len), int(pad_token_id), dtype=torch.long)
    for idx, seq in enumerate(sequences):
        out[idx, : seq.numel()] = seq.cpu()
    return out


def _ordered_upper_targets(speed_upper_targets: Optional[Iterable[str]]) -> tuple[str, ...]:
    normalized = _normalize_targets(speed_upper_targets or ("bos", "assistant"))
    return tuple(item for item in ("bos", "system", "user", "assistant") if item in normalized)


@torch.inference_mode()
def _speed_generate_from_encodings(
    model,
    tokenizer,
    encodings: list[SpeedEncoding],
    *,
    lower_k: int,
    max_new_tokens: int = 128,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    num_return_sequences: int = 1,
    eos_token_id=None,
    pad_token_id=None,
    prefill_attn: str = "causal",
    return_dict_in_generate: bool = False,
    output_scores: bool = False,
    no_upper_attn: bool = False,
    lower_upper_position: Optional[str] = None,
):
    if lower_upper_position is not None:
        position_mode = _set_lower_upper_position(lower_upper_position) or normalize_lower_upper_position()
    else:
        position_mode = normalize_lower_upper_position()
    device = next(model.parameters()).device
    eos_token_id = tokenizer.eos_token_id if eos_token_id is None else eos_token_id
    pad_token_id = tokenizer.pad_token_id if pad_token_id is None else pad_token_id
    if pad_token_id is None:
        pad_token_id = eos_token_id if eos_token_id is not None else 0

    expanded: list[tuple[int, SpeedEncoding]] = []
    for source_idx, enc in enumerate(encodings):
        for _ in range(int(num_return_sequences)):
            expanded.append((source_idx, enc))
    results: list[Optional[torch.LongTensor]] = [None] * len(expanded)
    all_scores: list[list[torch.Tensor]] = [[] for _ in expanded]
    groups: dict[tuple[object, ...], list[int]] = {}
    for row_idx, (_, enc) in enumerate(expanded):
        key = (
            int(enc.input_ids.numel()),
            int(enc.upper_target_mask.sum().item()),
            int(enc.assistant_start),
        )
        if position_mode == "share":
            upper_positions = tuple(int(x) for x in enc.upper_target_mask.nonzero(as_tuple=False).flatten().tolist())
            key = (*key, upper_positions)
        groups.setdefault(key, []).append(row_idx)

    eos_ids = _eos_tensor(eos_token_id, device)
    for indices in groups.values():
        batch_ids = torch.stack([expanded[i][1].input_ids for i in indices], dim=0).to(device=device)
        upper_mask = torch.stack([expanded[i][1].upper_target_mask for i in indices], dim=0).to(device=device)
        assistant_start = torch.tensor([expanded[i][1].assistant_start for i in indices], device=device, dtype=torch.long)
        prefill = model.model.speed_prefill_inputs(
            batch_ids,
            upper_mask,
            lower_k=int(lower_k),
            attention_mask=torch.ones_like(batch_ids, dtype=torch.long),
            prefill_attn=prefill_attn,
            assistant_start=assistant_start,
            return_last_hidden=True,
        )
        pkv, last_hidden = prefill
        logits = model.lm_head(last_hidden[:, -1, :]).float()
        generated: list[torch.LongTensor] = []
        unfinished = torch.ones(len(indices), device=device, dtype=torch.bool)
        for step in range(int(max_new_tokens)):
            if output_scores:
                for local_idx, score in enumerate(logits.detach().cpu()):
                    all_scores[indices[local_idx]].append(score)
            token = _next_token(
                logits,
                do_sample=bool(do_sample),
                temperature=float(temperature),
                top_k=int(top_k),
                top_p=float(top_p),
            )
            token = torch.where(unfinished.view(-1, 1), token, torch.full_like(token, int(pad_token_id)))
            generated.append(token.detach().cpu())
            unfinished &= ~_contains_eos(token.view(-1), eos_ids)
            if step + 1 >= int(max_new_tokens) or not bool(unfinished.any().item()):
                break
            out = model.speed_step_logits(
                assistant_ids=token,
                lower_k=int(lower_k),
                pkv=pkv,
                S=0,
                U=0,
                logits_to_keep=1,
                write_cache=True,
                prefill_mode="lower",
                no_upper_attn=bool(no_upper_attn),
            )
            logits = out.logits[:, -1, :].float()
        gen_ids = torch.cat(generated, dim=1) if generated else torch.empty((len(indices), 0), dtype=torch.long)
        for local_idx, row_idx in enumerate(indices):
            prompt = expanded[row_idx][1].input_ids.cpu()
            results[row_idx] = torch.cat([prompt, gen_ids[local_idx]], dim=0)

    sequences = _pad_sequences([seq for seq in results if seq is not None], int(pad_token_id))
    texts = tokenizer.batch_decode(sequences, skip_special_tokens=False)
    scores_out = None
    if output_scores:
        max_steps = max((len(row) for row in all_scores), default=0)
        template = next((row[0] for row in all_scores if row), None)
        scores_out = []
        if template is not None:
            for step in range(max_steps):
                rows = [
                    (row[step] if step < len(row) else torch.zeros_like(template))
                    for row in all_scores
                ]
                scores_out.append(torch.stack(rows, dim=0))
    if return_dict_in_generate:
        return {
            "sequences": sequences,
            "texts": texts,
            "scores": scores_out,
            "prompt_lengths": [int(enc.input_ids.numel()) for _, enc in expanded],
            "encodings": [enc for _, enc in expanded],
        }
    return sequences


@torch.inference_mode()
def speed_generate(
    model,
    tokenizer,
    messages: Any,
    *,
    lower_k: int,
    speed_upper_targets: Iterable[str] = ("bos", "assistant"),
    context: Optional[str] = None,
    assistant_prefix: Optional[str] = None,
    max_new_tokens: int = 128,
    do_sample: bool = False,
    temperature: float = 1.0,
    top_k: int = 0,
    top_p: float = 1.0,
    num_return_sequences: int = 1,
    eos_token_id=None,
    pad_token_id=None,
    prefill_attn: str = "causal",
    return_dict_in_generate: bool = False,
    output_scores: bool = False,
    no_upper_attn: bool = False,
    lower_upper_position: Optional[str] = None,
):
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
    return _speed_generate_from_encodings(
        model,
        tokenizer,
        encodings,
        lower_k=lower_k,
        max_new_tokens=max_new_tokens,
        do_sample=do_sample,
        temperature=temperature,
        top_k=top_k,
        top_p=top_p,
        num_return_sequences=num_return_sequences,
        eos_token_id=eos_token_id,
        pad_token_id=pad_token_id,
        prefill_attn=prefill_attn,
        return_dict_in_generate=return_dict_in_generate,
        output_scores=output_scores,
        no_upper_attn=no_upper_attn,
        lower_upper_position=lower_upper_position,
    )


def _encoding_from_structured_segments(tokenizer, segments: dict[str, Any], targets: Iterable[str]) -> SpeedEncoding:
    prompt_ids = segments.get("prompt_ids")
    if prompt_ids is None:
        raise ValueError("structured_prompt_segments requires prompt_ids")
    if prompt_ids.dim() == 2:
        prompt_ids = prompt_ids[0]
    input_ids = prompt_ids.detach().cpu().long()
    if input_ids.numel() == 0:
        raise ValueError("structured_prompt_segments prompt_ids is empty")

    assistant_prefill_ids = segments.get("assistant_prefill_ids")
    if assistant_prefill_ids is not None:
        assistant_len = int(assistant_prefill_ids.numel())
        assistant_start = max(0, int(input_ids.numel()) - assistant_len)
    else:
        user_ids = segments.get("user_ids")
        assistant_start = int(user_ids.numel()) if user_ids is not None else max(int(input_ids.numel()) - 1, 0)

    target_set = _normalize_targets(targets)
    mask = torch.zeros(int(input_ids.numel()), dtype=torch.bool)
    if "user" in target_set:
        mask[:assistant_start] = True
    if "bos" in target_set:
        mask[0] = True
    if "assistant" in target_set:
        mask[assistant_start:] = True
    if not bool(mask[assistant_start:].any().item()):
        mask[assistant_start:] = True
    return SpeedEncoding(
        input_ids=input_ids,
        upper_target_mask=mask,
        assistant_start=int(assistant_start),
        text="",
        role_spans={"user": [(0, int(assistant_start))], "assistant": [(int(assistant_start), int(input_ids.numel()))]},
        context_span=None,
    )


def _attach_speed_generate(
    model,
    tokenizer=None,
    *,
    lower_k: int = 0,
    prefill_attn: str = "causal",
    no_upper_attn: bool = False,
    speed_upper_targets: Optional[Iterable[str]] = None,
    lower_upper_position: Optional[str] = None,
):
    """Attach a compact SPEED generate hook used by eval scripts.

    The hook intercepts ``model.generate(speed_generate=True, prompt_messages=...)``
    and delegates to ``speed_generate``. Calls without ``speed_generate=True`` keep
    using the model's original Hugging Face generate method.
    """

    if tokenizer is not None:
        setattr(model, "_speed_tokenizer", tokenizer)
    if lower_upper_position is not None:
        setattr(model, "_speed_lower_upper_position", _set_lower_upper_position(lower_upper_position))
    if not hasattr(model, "_speed_original_generate"):
        setattr(model, "_speed_original_generate", model.generate)

    def _call_speed(self, *args, **kwargs):
        tok = kwargs.pop("tokenizer", None) or getattr(self, "_speed_tokenizer", None)
        if tok is None:
            raise ValueError("SPEED generate hook requires a tokenizer")
        segments = kwargs.pop("structured_prompt_segments", None)
        context = kwargs.pop("context", None)
        assistant_prefix = kwargs.pop("assistant_prefix", None)
        prompt_add_generation_prompt = kwargs.pop("prompt_add_generation_prompt", None)
        messages = kwargs.pop("messages", None) or kwargs.pop("prompt_messages", None)
        if messages is None:
            system = kwargs.pop("system", None)
            document = kwargs.pop("document", "")
            question = kwargs.pop("question", "")
            content = f"{document}\n\n{question}".strip()
            messages = []
            if system:
                messages.append({"role": "system", "content": str(system)})
            messages.append({"role": "user", "content": content})
        elif (
            assistant_prefix is None
            and prompt_add_generation_prompt is False
            and isinstance(messages, list)
            and messages
            and isinstance(messages[-1], dict)
            and str(messages[-1].get("role", "")).strip().lower() == "assistant"
        ):
            assistant_prefix = str(messages[-1].get("content") or "")
            messages = messages[:-1]
        k = kwargs.pop("lower_k", None)
        if k is None:
            k = kwargs.pop("K", kwargs.pop("prefill_layers", lower_k))
        targets = _ordered_upper_targets(kwargs.pop("speed_upper_targets", speed_upper_targets))
        position_value = kwargs.pop(
            "lower_upper_position",
            lower_upper_position if lower_upper_position is not None else getattr(self, "_speed_lower_upper_position", None),
        )
        max_new_arg = kwargs.pop("max_new_tokens", None)
        max_length_arg = kwargs.pop("max_length", None)
        common = dict(
            lower_k=int(k),
            max_new_tokens=int(max_new_arg or 128),
            do_sample=bool(kwargs.pop("do_sample", False)),
            temperature=float(kwargs.pop("temperature", 1.0) or 1.0),
            top_k=int(kwargs.pop("top_k", 0) or 0),
            top_p=float(kwargs.pop("top_p", 1.0) or 1.0),
            num_return_sequences=int(kwargs.pop("num_return_sequences", 1) or 1),
            eos_token_id=kwargs.pop("eos_token_id", None),
            pad_token_id=kwargs.pop("pad_token_id", None),
            prefill_attn=str(kwargs.pop("prefill_attn", prefill_attn) or prefill_attn),
            no_upper_attn=bool(kwargs.pop("no_upper_attn", no_upper_attn)),
            return_dict_in_generate=bool(kwargs.pop("return_dict_in_generate", False)),
            output_scores=bool(kwargs.pop("output_scores", False)),
        )
        if position_value is not None:
            common["lower_upper_position"] = position_value
        if segments is not None:
            segment_rows = segments if isinstance(segments, list) else [segments]
            encodings = [_encoding_from_structured_segments(tok, row, targets) for row in segment_rows]
            if max_new_arg is None and max_length_arg is not None and encodings:
                prompt_len = max(int(enc.input_ids.numel()) for enc in encodings)
                common["max_new_tokens"] = max(1, int(max_length_arg) - prompt_len)
            result = _speed_generate_from_encodings(self, tok, encodings, **common)
        else:
            if max_new_arg is None and max_length_arg is not None:
                common["max_new_tokens"] = int(max_length_arg)
            result = speed_generate(
                self,
                tok,
                messages,
                context=context,
                assistant_prefix=assistant_prefix,
                speed_upper_targets=targets,
                **common,
            )
        if kwargs.pop("return_text", False):
            seq = result["sequences"][0] if isinstance(result, dict) else result[0]
            prompt_len = result["prompt_lengths"][0] if isinstance(result, dict) else 0
            return tok.decode(seq[prompt_len:], skip_special_tokens=True)
        return result

    def _generate(self, *args, **kwargs):
        use_speed = bool(kwargs.pop("speed_generate", False))
        if use_speed or kwargs.get("prompt_messages") is not None:
            return _call_speed(self, *args, **kwargs)
        return self._speed_original_generate(*args, **kwargs)

    model.speed_generate = types.MethodType(_call_speed, model)
    model.generate = types.MethodType(_generate, model)
    setattr(model, "_structured_speed_generate_attached", True)
    return model


def _maybe_attach_speed_generate(model, tokenizer=None, **kwargs):
    if bool(getattr(model, "_structured_speed_generate_attached", False)):
        if tokenizer is not None:
            setattr(model, "_speed_tokenizer", tokenizer)
        if "lower_upper_position" in kwargs and kwargs["lower_upper_position"] is not None:
            setattr(model, "_speed_lower_upper_position", _set_lower_upper_position(kwargs["lower_upper_position"]))
        return model
    return _attach_speed_generate(model, tokenizer, **kwargs)


def _messages_from_args(args) -> Any:
    if args.messages_json:
        payload = json.loads(Path(args.messages_json).read_text(encoding="utf-8") if Path(args.messages_json).is_file() else args.messages_json)
        return payload
    messages = []
    if args.system:
        messages.append({"role": "system", "content": args.system})
    messages.append({"role": "user", "content": args.prompt})
    return messages


def main() -> int:
    parser = argparse.ArgumentParser("Compact SPEED inference")
    parser.add_argument("--model_name_or_path", required=True)
    parser.add_argument("--speed_modeling_path", default="")
    parser.add_argument("--model_family", default="auto")
    parser.add_argument("--torch_dtype", default="auto")
    parser.add_argument("--device_map", default=None)
    parser.add_argument("--prompt", default="")
    parser.add_argument("--system", default=None)
    parser.add_argument("--messages_json", default=None)
    parser.add_argument("--context", default=None)
    parser.add_argument("--assistant_prefix", default=None)
    parser.add_argument("--lower_k", type=int, required=True)
    parser.add_argument("--speed_upper_targets", default="bos,assistant")
    parser.add_argument("--prefill_attn", choices=["causal", "full"], default="causal")
    parser.add_argument("--lower_upper_position", choices=["compact", "share"], default=None)
    parser.add_argument("--max_new_tokens", type=int, default=128)
    parser.add_argument("--do_sample", action="store_true")
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--num_return_sequences", type=int, default=1)
    parser.add_argument("--return_full_text", action="store_true")
    args = parser.parse_args()

    model, tokenizer = load_speed_model(
        args.model_name_or_path,
        speed_modeling_path=args.speed_modeling_path,
        model_family=args.model_family,
        torch_dtype=args.torch_dtype,
        device_map=args.device_map,
        lower_upper_position=args.lower_upper_position,
    )
    if args.device_map is None:
        model = model.to("cuda" if torch.cuda.is_available() else "cpu")
    model.eval()
    result = speed_generate(
        model,
        tokenizer,
        _messages_from_args(args),
        lower_k=args.lower_k,
        speed_upper_targets=[x for x in args.speed_upper_targets.split(",") if x.strip()],
        context=args.context,
        assistant_prefix=args.assistant_prefix,
        max_new_tokens=args.max_new_tokens,
        do_sample=args.do_sample,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        num_return_sequences=args.num_return_sequences,
        prefill_attn=args.prefill_attn,
        lower_upper_position=args.lower_upper_position,
        return_dict_in_generate=True,
    )
    for row_idx, (text, prompt_len) in enumerate(zip(result["texts"], result["prompt_lengths"])):
        if args.return_full_text:
            print(text)
        else:
            generated = tokenizer.decode(result["sequences"][row_idx, prompt_len:], skip_special_tokens=False)
            print(generated)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
