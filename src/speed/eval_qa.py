#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import inspect
import importlib.util
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import torch
from datasets import load_dataset
from huggingface_hub import hf_hub_download, snapshot_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer
from transformers.generation.stopping_criteria import StoppingCriteria, StoppingCriteriaList
from transformers.utils import is_flash_attn_2_available

from . import speed_inference as default_speed_inference_module
from .eval_prompting import (
    DEFAULT_PROMPT_TEMPLATE_MODE,
    PROMPT_TEMPLATE_MODES,
    build_eval_speed_inputs,
    build_eval_messages,
    infer_prompt_task,
    normalize_fewshot_format,
    normalize_prompt_template_mode,
    prompt_builder_label,
)
from .speed_inference import (
    _align_tokenizer_with_checkpoint_vocab,
    _infer_checkpoint_vocab_size,
    _log_config_checkpoint_vocab_alignment,
    _log_tokenizer_checkpoint_alignment,
    _pick_vocab_weight_key,
    _repo_has_pretrained_weights,
    _weight_rows_from_file,
    apply_chat_template,
    ensure_mistral_special_token,
    infer_model_family,
    speed_generate,
    load_custom_modeling,
    resolve_speed_modeling_path,
    tokens_from_messages,
)
from .modeling.speed_modeling_common import normalize_lower_upper_position
from .speed_utils.saving_utils import load_embedding_layer, load_speed_specials, read_backbone_ref
from .speed_utils.structured_prompt import (
    assistant_header_ids,
    render_chat_for_generation,
    tokens_for_generation,
)
from .speed_utils.sniah_utils import (
    extract_user_content,
    split_sniah_user_content,
    extract_sniah_answers,
)
from .structured_pruning import (
    apply_depth_pruning,
    apply_learned_gates,
    contiguous_upper_attn_drop_start,
    load_structured_gates,
)
os.environ.setdefault("DS_BUILD_AIO", "0")


TRAIN_DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
DEFAULT_SYSTEM = TRAIN_DEFAULT_SYSTEM_PROMPT
_BEST_DIR_RESOLVE_LOGGED = False
FUSION_TOKEN_TEMPLATE = "<|FUSION{}|>"
_STOP_SEQUENCE_LOGGED = False
MATHBENCH_DEFAULT_URL = "https://github.com/open-compass/MathBench/files/15384594/mathbench_v1.zip"
LONGBENCH_V1_DEFAULT_DATASET = "THUDM/LongBench"
LONGBENCH_V1_DATASETS = [
    "narrativeqa",
    "qasper",
    "multifieldqa_en",
    "multifieldqa_zh",
    "hotpotqa",
    "2wikimqa",
    "musique",
    "dureader",
    "gov_report",
    "qmsum",
    "multi_news",
    "vcsum",
    "trec",
    "triviaqa",
    "samsum",
    "lsht",
    "passage_count",
    "passage_retrieval_en",
    "passage_retrieval_zh",
    "lcc",
    "repobench-p",
]
LONGBENCH_V1_DATASET2METRIC = {
    "narrativeqa": "qa_f1_score",
    "qasper": "qa_f1_score",
    "multifieldqa_en": "qa_f1_score",
    "multifieldqa_zh": "qa_f1_zh_score",
    "hotpotqa": "qa_f1_score",
    "2wikimqa": "qa_f1_score",
    "musique": "qa_f1_score",
    "dureader": "rouge_zh_score",
    "gov_report": "rouge_score",
    "qmsum": "rouge_score",
    "multi_news": "rouge_score",
    "vcsum": "rouge_zh_score",
    "trec": "classification_score",
    "triviaqa": "qa_f1_score",
    "samsum": "rouge_score",
    "lsht": "classification_score",
    "passage_retrieval_en": "retrieval_score",
    "passage_count": "count_score",
    "passage_retrieval_zh": "retrieval_zh_score",
    "lcc": "code_sim_score",
    "repobench-p": "code_sim_score",
}
LONGBENCH_V1_CATEGORY_GROUPS = {
    "single_doc_qa": ["narrativeqa", "qasper", "multifieldqa_en", "multifieldqa_zh"],
    "multi_doc_qa": ["hotpotqa", "2wikimqa", "musique", "dureader"],
    "summarization": ["gov_report", "qmsum", "multi_news", "vcsum"],
    "few_shot_learning": ["trec", "triviaqa", "samsum", "lsht"],
    "synthetic_tasks": ["passage_count", "passage_retrieval_en", "passage_retrieval_zh"],
    "code_completion": ["lcc", "repobench-p"],
}
_LONGBENCH_V1_CONFIG_CACHE: dict[str, dict] = {}
_LONGBENCH_V1_METRICS_MODULE = None


def _parse_cli_bool(value) -> bool:
    if isinstance(value, bool):
        return value
    s = str(value or "").strip().lower()
    return s in {"1", "true", "yes", "on"}


def _normalize_fusion_mode(raw: str | None) -> str:
    mode = str(raw or "auto").strip().lower().replace("-", "_")
    if mode in {"", "auto"}:
        return "auto"
    if mode in {"upper", "upperonly"}:
        return "upper_only"
    if mode in {"upper_only", "inband"}:
        return mode
    return "auto"


def _build_fusion_token_strings(num_suffix_specials: int) -> list[str]:
    count = max(0, int(num_suffix_specials or 0))
    return [FUSION_TOKEN_TEMPLATE.format(i) for i in range(1, count + 1)]


def _resolve_suffix_special_token_ids(tokenizer, num_suffix_specials: int) -> list[int]:
    token_ids: list[int] = []
    for token in _build_fusion_token_strings(num_suffix_specials):
        token_id = tokenizer.convert_tokens_to_ids(token)
        if token_id is None or int(token_id) < 0:
            raise ValueError(f"Failed to resolve suffix fusion token id for {token}.")
        token_ids.append(int(token_id))
    return token_ids


def _find_last_subsequence_start(full_ids: list[int], sub_ids: list[int]) -> Optional[int]:
    if not full_ids or not sub_ids or len(sub_ids) > len(full_ids):
        return None
    last = len(full_ids) - len(sub_ids)
    for start in range(last, -1, -1):
        if full_ids[start : start + len(sub_ids)] == sub_ids:
            return start
    return None


def _find_all_subsequence_starts(full_ids: list[int], sub_ids: list[int]) -> list[int]:
    if not full_ids or not sub_ids or len(sub_ids) > len(full_ids):
        return []
    last = len(full_ids) - len(sub_ids)
    starts: list[int] = []
    for start in range(last + 1):
        if full_ids[start : start + len(sub_ids)] == sub_ids:
            starts.append(start)
    return starts


def _maybe_insert_vanilla_inband_suffix_specials(
    prompt_ids: torch.Tensor,
    tokenizer,
    *,
    device: str,
    num_suffix_specials: int,
    fusion_mode: str,
) -> torch.Tensor:
    if _normalize_fusion_mode(fusion_mode) != "inband":
        return prompt_ids
    if max(0, int(num_suffix_specials or 0)) <= 0:
        return prompt_ids
    if not isinstance(prompt_ids, torch.Tensor) or prompt_ids.ndim != 2 or prompt_ids.size(0) != 1:
        return prompt_ids

    header_ids = assistant_header_ids(tokenizer, device=device)
    if header_ids is None or header_ids.numel() <= 0:
        return prompt_ids

    suffix_token_ids = _resolve_suffix_special_token_ids(tokenizer, int(num_suffix_specials))
    prompt_list = [int(v) for v in prompt_ids[0].tolist()]
    header_list = [int(v) for v in header_ids[0].tolist()]
    insert_starts = _find_all_subsequence_starts(prompt_list, header_list)
    if not insert_starts:
        return prompt_ids

    merged = list(prompt_list)
    offset = 0
    for start in insert_starts:
        insert_at = int(start) + offset
        merged[insert_at:insert_at] = list(suffix_token_ids)
        offset += len(suffix_token_ids)
    return torch.tensor([merged], device=prompt_ids.device, dtype=prompt_ids.dtype)


def resolve_best_dir_path(args) -> Path:
    global _BEST_DIR_RESOLVE_LOGGED
    cached = getattr(args, "_best_dir_path", None)
    if cached:
        return Path(cached)

    raw_best_dir = str(getattr(args, "best_dir"))
    if _parse_cli_bool(getattr(args, "best_dir_is_hf_repo", False)):
        revision = str(getattr(args, "best_dir_revision", "") or "").strip() or None
        resolved = Path(
            snapshot_download(
                repo_id=raw_best_dir,
                revision=revision,
                repo_type="model",
            )
        )
        if not _BEST_DIR_RESOLVE_LOGGED:
            rev_msg = f" @ {revision}" if revision else ""
            print(f"[eval] resolved HF best_dir repo {raw_best_dir}{rev_msg} -> {resolved}")
            _BEST_DIR_RESOLVE_LOGGED = True
    else:
        resolved = Path(raw_best_dir)

    setattr(args, "_best_dir_path", str(resolved))
    return resolved


def _split_docs(doc: str) -> List[str]:
    if not doc:
        return []
    parts = [p.strip() for p in doc.split("\n\n") if p.strip()]
    return parts


def _safe_len_tokens(tokenizer, text: str) -> int:
    if not text:
        return 0
    try:
        return len(tokenizer(text, add_special_tokens=False).input_ids)
    except Exception:
        return 0


def _resolve_eval_eos_token_ids(tokenizer, *extra_sources):
    stop_ids: list[int] = []

    def _add(tok_id) -> None:
        if tok_id is None:
            return
        try:
            val = int(tok_id)
        except Exception:
            return
        if val not in stop_ids:
            stop_ids.append(val)

    eos_token_id = getattr(tokenizer, "eos_token_id", None)
    if isinstance(eos_token_id, torch.Tensor):
        eos_token_id = eos_token_id.flatten().tolist()
    if isinstance(eos_token_id, (list, tuple, set)):
        for tok_id in eos_token_id:
            _add(tok_id)
    else:
        _add(eos_token_id)

    try:
        eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
    except Exception:
        eot_id = None
    unk_token_id = getattr(tokenizer, "unk_token_id", None)
    if eot_id is not None and eot_id != unk_token_id:
        _add(eot_id)

    for source in extra_sources:
        if source is None:
            continue
        for attr_name in ("generation_config", "config"):
            nested = getattr(source, attr_name, None)
            if nested is not None:
                nested_eos = getattr(nested, "eos_token_id", None)
                if isinstance(nested_eos, torch.Tensor):
                    nested_eos = nested_eos.flatten().tolist()
                if isinstance(nested_eos, (list, tuple, set)):
                    for tok_id in nested_eos:
                        _add(tok_id)
                else:
                    _add(nested_eos)
        direct_eos = getattr(source, "eos_token_id", None)
        if isinstance(direct_eos, torch.Tensor):
            direct_eos = direct_eos.flatten().tolist()
        if isinstance(direct_eos, (list, tuple, set)):
            for tok_id in direct_eos:
                _add(tok_id)
        else:
            _add(direct_eos)

    if not stop_ids:
        return None
    if len(stop_ids) == 1:
        return stop_ids[0]
    return stop_ids


def _normalize_stop_sequence_preset(raw: str | None) -> str:
    preset = str(raw or "auto").strip().lower().replace("-", "_")
    if preset in {"", "auto"}:
        return "auto"
    if preset in {"off", "none", "disabled"}:
        return "none"
    if preset in {"summary_only", "summary"}:
        return "summary"
    if preset in {"prompt_restart", "restart", "prompt"}:
        return "prompt_restart"
    return "auto"


def _normalize_stop_sequences(values) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        raw_values = [values]
    else:
        try:
            raw_values = list(values)
        except Exception:
            raw_values = [values]
    normalized: list[str] = []
    for raw in raw_values:
        if raw is None:
            continue
        text = str(raw)
        if not text:
            continue
        if text not in normalized:
            normalized.append(text)
    return normalized


def _resolve_eval_stop_sequences(
    *,
    dataset: str,
    task: str,
    preset: str,
    extra_sequences=None,
) -> list[str]:
    resolved: list[str] = []

    def _add(seq: str) -> None:
        if seq and seq not in resolved:
            resolved.append(seq)

    preset_norm = _normalize_stop_sequence_preset(preset)
    dataset_norm = str(dataset or "").strip().lower()
    task_norm = str(task or "").strip().lower()

    if preset_norm != "none":
        use_prompt_restart = preset_norm == "prompt_restart"
        use_summary_stops = preset_norm == "summary"

        if preset_norm == "auto":
            use_prompt_restart = task_norm in {"qa_doc", "math", "choice"} or dataset_norm in {
                "hotpotqa",
                "nq",
                "triviaqa",
                "gsm8k",
                "math",
                "sniah",
                "oolong",
                "longbench",
            }
            use_summary_stops = task_norm == "summary" or dataset_norm == "cnn_dailymail"

        if use_prompt_restart or use_summary_stops:
            for label in ("Question:", "Document:"):
                _add(f"\n\n{label}")
                _add(f"\n{label}")

        if use_summary_stops:
            _add("\n\nPassage:")
            _add("\nPassage:")

    for seq in _normalize_stop_sequences(extra_sequences):
        _add(seq)

    return resolved


def _cut_at_stop_sequences(text: str, stop_sequences) -> str:
    if not text:
        return ""
    cut_idx = None
    for stop_seq in _normalize_stop_sequences(stop_sequences):
        idx = text.find(stop_seq)
        if idx >= 0 and (cut_idx is None or idx < cut_idx):
            cut_idx = idx
    if cut_idx is None:
        return text
    return text[:cut_idx]


def _postprocess_eval_text(text: str, *, stop_sequences, task: str, answer_extract: str) -> str:
    del task, answer_extract
    return _cut_at_stop_sequences(text, stop_sequences).rstrip()


class _TextStopSequenceCriteria(StoppingCriteria):
    def __init__(self, tokenizer, *, prompt_len: int, stop_sequences) -> None:
        super().__init__()
        self.tokenizer = tokenizer
        self.prompt_len = max(0, int(prompt_len))
        self.stop_sequences = tuple(_normalize_stop_sequences(stop_sequences))

    def __call__(self, input_ids: torch.LongTensor, scores: torch.FloatTensor, **kwargs) -> torch.BoolTensor:
        batch = int(input_ids.size(0)) if isinstance(input_ids, torch.Tensor) and input_ids.ndim == 2 else 0
        if batch <= 0:
            return torch.zeros((1,), dtype=torch.bool)

        stop_mask = torch.zeros((batch,), dtype=torch.bool, device=input_ids.device)
        if not self.stop_sequences:
            return stop_mask

        seq_len = int(input_ids.size(1))
        start = min(self.prompt_len, seq_len)
        for row_idx in range(batch):
            generated_ids = input_ids[row_idx, start:]
            if generated_ids.numel() <= 0:
                continue
            try:
                decoded = self.tokenizer.decode(generated_ids.tolist(), skip_special_tokens=False)
            except Exception:
                continue
            if any(stop_seq in decoded for stop_seq in self.stop_sequences):
                stop_mask[row_idx] = True
        return stop_mask


def _build_eval_stopping_criteria(
    tokenizer,
    prompt_ids: torch.Tensor,
    stop_sequences,
    *,
    task: str = "",
    answer_extract: str = "none",
):
    criteria = []
    if not isinstance(prompt_ids, torch.Tensor) or prompt_ids.ndim != 2:
        return None

    normalized = _normalize_stop_sequences(stop_sequences)
    if normalized:
        criteria.append(_TextStopSequenceCriteria(tokenizer, prompt_len=int(prompt_ids.size(1)), stop_sequences=normalized))
    if not criteria:
        return None
    return StoppingCriteriaList(criteria)


def _maybe_log_stop_sequences(*, dataset: str, task: str, preset: str, stop_sequences) -> None:
    global _STOP_SEQUENCE_LOGGED
    if _STOP_SEQUENCE_LOGGED:
        return
    normalized = _normalize_stop_sequences(stop_sequences)
    if not normalized:
        print(f"[eval] stop_sequences disabled for dataset={dataset} task={task} preset={preset}")
    else:
        print(
            f"[eval] stop_sequences enabled for dataset={dataset} task={task} "
            f"preset={_normalize_stop_sequence_preset(preset)}: {normalized}"
        )
    _STOP_SEQUENCE_LOGGED = True


def _build_unified_prefill_lower_inputs(
    tokenizer,
    *,
    prompt_template_mode: str,
    system: str,
    document: str,
    question: str,
    task: str,
    device: str,
):
    speed_inputs = build_eval_speed_inputs(
        tokenizer,
        prompt_template_mode,
        system=system,
        document=document,
        question=question,
        task=task,
        device=device,
    )
    prompt_ids = speed_inputs["prompt_ids"]
    system_ids = speed_inputs["system_ids"]
    system_user_ids = speed_inputs.get("system_user_ids")

    assistant_header_start: Optional[int] = None
    if isinstance(system_user_ids, torch.Tensor) and system_user_ids.ndim == 2 and system_user_ids.size(0) == 1:
        assistant_header_start = int(system_user_ids.size(1))
    if assistant_header_start is None:
        hdr_tail = speed_inputs.get("hdr_tail")
        if isinstance(hdr_tail, torch.Tensor) and hdr_tail.ndim == 2 and hdr_tail.size(0) == 1 and hdr_tail.size(1) > 0:
            assistant_header_start = max(int(prompt_ids.size(1) - hdr_tail.size(1)), 0)
    if assistant_header_start is None:
        header_ids = assistant_header_ids(tokenizer, device=device)
        if isinstance(header_ids, torch.Tensor) and header_ids.ndim == 2 and header_ids.size(0) == 1:
            assistant_header_start = _find_last_subsequence_start(
                [int(v) for v in prompt_ids[0].tolist()],
                [int(v) for v in header_ids[0].tolist()],
            )
    if assistant_header_start is None:
        assistant_header_start = max(int(prompt_ids.size(1) - 1), 0)

    return {
        "prompt_ids": prompt_ids,
        "assistant_header_start": int(assistant_header_start),
        "assistant_header_starts": torch.tensor(
            [[int(assistant_header_start)]],
            device=prompt_ids.device,
            dtype=torch.long,
        ),
        "assistant_header_start_mask": torch.ones((1, 1), device=prompt_ids.device, dtype=torch.bool),
        "prefill_lower_system_len": torch.tensor(
            [int(system_ids.size(1))],
            device=prompt_ids.device,
            dtype=torch.long,
        ),
    }


def _reset_cuda_peak() -> None:
    if not torch.cuda.is_available():
        return
    try:
        for i in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(i)
    except Exception:
        pass


def _read_cuda_peak_gb() -> tuple[Optional[float], Optional[float]]:
    if not torch.cuda.is_available():
        return None, None
    max_alloc = 0
    max_res = 0
    try:
        for i in range(torch.cuda.device_count()):
            alloc = torch.cuda.max_memory_allocated(i)
            res = torch.cuda.max_memory_reserved(i)
            if alloc > max_alloc:
                max_alloc = alloc
            if res > max_res:
                max_res = res
    except Exception:
        return None, None
    gb = 1024 ** 3
    return max_alloc / gb, max_res / gb


def _maybe_empty_cache(enabled: bool) -> None:
    if not enabled or not torch.cuda.is_available():
        return
    try:
        torch.cuda.empty_cache()
    except Exception:
        pass


def _flash_attn_runtime_available() -> tuple[bool, Optional[str]]:
    if not is_flash_attn_2_available():
        return False, "transformers reports flash_attention_2 unavailable"
    try:
        # Importing these symbols forces loading the compiled extension.
        from flash_attn import flash_attn_func, flash_attn_varlen_func  # noqa: F401
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"
    return True, None


def _read_kv_file(path: Path) -> dict[str, str]:
    info: dict[str, str] = {}
    try:
        lines = path.read_text(encoding="utf-8").splitlines()
    except Exception:
        return info
    for raw in lines:
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if "=" not in line:
            continue
        k, v = line.split("=", 1)
        k = k.strip()
        v = v.strip()
        if k:
            info[k] = v
    return info


def _parse_max_memory_spec(spec: str) -> dict:
    spec = (spec or "").strip()
    if not spec:
        return {}
    if spec.startswith("{"):
        return json.loads(spec)
    out: dict = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError("expected device:limit pairs (e.g., 0:70GiB,1:70GiB)")
        key, val = part.split(":", 1)
        key = key.strip()
        val = val.strip()
        if key.isdigit():
            out[int(key)] = val
        else:
            out[key] = val
    return out


def _dtype_kwargs(from_pretrained_fn, dtype: torch.dtype) -> dict:
    try:
        params = inspect.signature(from_pretrained_fn).parameters
    except Exception:
        return {"torch_dtype": dtype}
    if "torch_dtype" in params:
        return {"torch_dtype": dtype}
    if "dtype" in params:
        return {"dtype": dtype}
    # Some transformers versions expose from_pretrained(*args, **kwargs)
    # while still honoring torch_dtype at runtime.
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return {"torch_dtype": dtype}
    return {"torch_dtype": dtype}


def _tokenizer_kwargs(from_pretrained_fn) -> dict:
    kwargs: dict = {}
    try:
        params = inspect.signature(from_pretrained_fn).parameters
        if "fix_mistral_regex" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        ):
            kwargs["fix_mistral_regex"] = True
    except Exception:
        pass
    return kwargs


def _maybe_load_train_info(best_dir: Path) -> dict[str, str]:
    info: dict[str, str] = {}
    speed_info = best_dir / "speed_info.txt"
    if speed_info.is_file():
        info.update(_read_kv_file(speed_info))

    config_path = best_dir / "config.json"
    if config_path.is_file():
        try:
            config_data = json.loads(config_path.read_text(encoding="utf-8"))
        except Exception:
            config_data = {}
        if isinstance(config_data, dict):
            fallback_pairs = (
                ("speed_lower_layers", "lower_k"),
                ("speed_prefill_mode", "prefill_mode"),
                ("speed_prefill_attn", "prefill_attn"),
                ("speed_no_upper_attn", "no_upper_attn"),
                ("speed_replay_module", "replay_module"),
                ("speed_last_layer_module", "last_layer_module"),
                ("speed_replay_per_layers", "replay_per_layers"),
            )
            for config_key, info_key in fallback_pairs:
                if info.get(info_key) not in (None, ""):
                    continue
                value = config_data.get(config_key)
                if value in (None, ""):
                    continue
                info[info_key] = str(value)

    return info


def _read_adapter_backbone_ref(best_dir: Path) -> Optional[str]:
    adapter_config_path = best_dir / "adapter_config.json"
    if not adapter_config_path.is_file():
        return None
    try:
        adapter_config = json.loads(adapter_config_path.read_text(encoding="utf-8"))
    except Exception:
        return None
    if not isinstance(adapter_config, dict):
        return None
    value = adapter_config.get("base_model_name_or_path")
    if value in (None, ""):
        return None
    return str(value)


def _infer_adapter_vocab_size(best_dir: Path) -> int:
    embeddings_path = best_dir / "embeddings.pt"
    if embeddings_path.is_file():
        try:
            payload = torch.load(embeddings_path, map_location="cpu")
        except Exception:
            payload = None
        if isinstance(payload, dict):
            weight = payload.get("input_embeddings")
            if hasattr(weight, "shape") and len(weight.shape) >= 1:
                try:
                    return int(weight.shape[0])
                except Exception:
                    pass

    adapter_path = best_dir / "adapter_model.safetensors"
    if adapter_path.is_file():
        try:
            from safetensors import safe_open
            with safe_open(str(adapter_path), framework="pt") as f:
                for key in (
                    "base_model.model.model.embed_tokens.weight",
                    "base_model.model.embed_tokens.weight",
                    "embed_tokens.weight",
                    "base_model.model.lm_head.weight",
                    "lm_head.weight",
                ):
                    if key in f.keys():
                        tensor = f.get_tensor(key)
                        if hasattr(tensor, "shape") and len(tensor.shape) >= 1:
                            return int(tensor.shape[0])
        except Exception:
            pass

    return 0


def _infer_load_source_vocab_size(load_src: str) -> int:
    if not load_src:
        return 0
    try:
        local_path = Path(load_src)
    except Exception:
        local_path = None
    if local_path is not None and local_path.exists():
        try:
            return int(_infer_checkpoint_vocab_size(local_path) or 0)
        except Exception:
            return 0

    repo_id = str(load_src)
    index_files = (
        "pytorch_model.bin.index.json",
        "model.safetensors.index.json",
    )
    single_weight_files = (
        "pytorch_model.bin",
        "model.safetensors",
    )

    for name in index_files:
        try:
            index_path = hf_hub_download(repo_id=repo_id, filename=name)
        except Exception:
            continue
        try:
            data = json.loads(Path(index_path).read_text(encoding="utf-8"))
        except Exception:
            continue
        weight_map = data.get("weight_map")
        if not isinstance(weight_map, dict):
            continue
        tensor_key = _pick_vocab_weight_key(weight_map.keys())
        if not tensor_key:
            continue
        shard_rel = weight_map.get(tensor_key)
        if not shard_rel:
            continue
        try:
            shard_path = hf_hub_download(repo_id=repo_id, filename=shard_rel)
        except Exception:
            continue
        rows = _weight_rows_from_file(Path(shard_path), tensor_key=tensor_key)
        if rows is not None and rows > 0:
            return int(rows)

    for name in single_weight_files:
        try:
            weight_path = hf_hub_download(repo_id=repo_id, filename=name)
        except Exception:
            continue
        rows = _weight_rows_from_file(Path(weight_path))
        if rows is not None and rows > 0:
            return int(rows)

    return 0


def _has_full_model_checkpoint(path: Path) -> bool:
    """Return True when path looks like a full HF checkpoint directory."""
    if not path.is_dir():
        return False
    direct_files = (
        "model.safetensors",
        "pytorch_model.bin",
        "model.safetensors.index.json",
        "pytorch_model.bin.index.json",
    )
    for name in direct_files:
        if (path / name).is_file():
            return True
    try:
        if any(path.glob("model-*-of-*.safetensors")):
            return True
        if any(path.glob("pytorch_model-*-of-*.bin")):
            return True
    except Exception:
        return False
    return False


def _norm_prefill_attn(attn: str) -> str:
    attn = (attn or "").strip().lower()
    if attn == "prefix_full":
        attn = "full"
    return attn


def _parse_bool_str(value: str) -> Optional[bool]:
    s = (value or "").strip().lower()
    if s in {"1", "true", "yes", "on"}:
        return True
    if s in {"0", "false", "no", "off"}:
        return False
    return None


def _normalize_replay_module(value: Optional[str], *, allow_empty: bool = False) -> Optional[str]:
    raw = str(value or "").strip().lower()
    if raw == "":
        return None if allow_empty else "none"
    aliases = {
        "none": "none",
        "off": "none",
        "disabled": "none",
        "cross": "cross",
        "cross-attention": "cross",
        "cross_attention": "cross",
        "crossattn": "cross",
        "cross_attn": "cross",
        "self": "self",
        "self-attention": "self",
        "self_attention": "self",
        "selfattn": "self",
        "self_attn": "self",
    }
    normalized = aliases.get(raw)
    if normalized is None:
        raise ValueError(f"unsupported replay_module={value!r}; expected one of: none, cross, self")
    return normalized


def _normalize_replay_per_layers(value, *, allow_empty: bool = False) -> Optional[int]:
    if value is None:
        return None if allow_empty else -1
    raw = str(value).strip()
    if raw == "":
        return None if allow_empty else -1
    try:
        parsed = int(raw)
    except Exception as exc:
        raise ValueError(
            f"unsupported replay_per_layers={value!r}; expected -1 or a positive integer"
        ) from exc
    if parsed != -1 and parsed <= 0:
        raise ValueError(
            f"unsupported replay_per_layers={value!r}; expected -1 or a positive integer"
        )
    return parsed


def _align_or_raise(args, train_info: dict[str, str]) -> None:
    """
    Enforce (or warn about) train/eval alignment using best_dir/speed_info.txt.
    Only applies when running SPEED mode (i.e., not --backbone).
    """
    mode = str(getattr(args, "align", "strict")).strip().lower()
    if mode not in {"off", "warn", "strict"}:
        mode = "strict"

    def _handle(msg: str) -> None:
        if mode == "off":
            return
        if mode == "warn":
            print(f"[align][warn] {msg}")
            return
        raise RuntimeError(f"[align] {msg}")

    if not train_info:
        if mode != "off":
            print("[align][warn] speed_info.txt not found; cannot verify train/eval alignment.")
        return

    # SPEED modeling file must match (or eval may silently run different behavior).
    train_modeling = (train_info.get("speed_modeling_path") or "").strip()
    if train_modeling:
        eval_modeling = Path(getattr(args, "speed_modeling_path", "")).name
        if eval_modeling and eval_modeling != train_modeling:
            _handle(f"speed_modeling_path mismatch: train={train_modeling} vs eval={eval_modeling}")

    # Prefill config must match the checkpoint's training setting.
    train_k = (train_info.get("lower_k") or "").strip()
    if train_k:
        try:
            train_k_i = int(train_k)
        except Exception:
            train_k_i = None
        if train_k_i is not None and int(getattr(args, "prefill_layers", -1)) != train_k_i:
            _handle(f"prefill_layers(lower_k) mismatch: train={train_k_i} vs eval={args.prefill_layers}")
    else:
        if mode != "off":
            print("[align][warn] speed_info.txt missing lower_k; cannot check prefill_layers.")

    train_mode = (train_info.get("prefill_mode") or "").strip().lower()
    if train_mode:
        eval_mode = str(getattr(args, "prefill_mode", "")).strip().lower()
        if eval_mode != train_mode:
            _handle(f"prefill_mode mismatch: train={train_mode} vs eval={eval_mode}")
    else:
        if mode != "off":
            print("[align][warn] speed_info.txt missing prefill_mode; cannot check prefill_mode.")

    train_prefill_attn = _norm_prefill_attn(train_info.get("prefill_attn") or "")
    if train_prefill_attn:
        eval_prefill_attn = _norm_prefill_attn(str(getattr(args, "prefill_attn", "")))
        if eval_prefill_attn != train_prefill_attn:
            _handle(f"prefill_attn mismatch: train={train_prefill_attn} vs eval={eval_prefill_attn}")
    else:
        if mode != "off":
            print("[align][warn] speed_info.txt missing prefill_attn; cannot check prefill_attn.")

    train_no_upper_attn = _parse_bool_str(train_info.get("no_upper_attn") or "")
    if train_no_upper_attn is not None:
        eval_no_upper_attn = bool(getattr(args, "no_upper_attn", False))
        if eval_no_upper_attn != train_no_upper_attn:
            _handle(f"no_upper_attn mismatch: train={int(train_no_upper_attn)} vs eval={int(eval_no_upper_attn)}")

    train_replay_module_raw = (train_info.get("replay_module") or train_info.get("last_layer_module") or "").strip()
    if train_replay_module_raw:
        try:
            train_replay_module = _normalize_replay_module(train_replay_module_raw)
        except ValueError:
            train_replay_module = None
        if train_replay_module is not None:
            try:
                eval_replay_module = _normalize_replay_module(getattr(args, "replay_module", None))
            except ValueError as exc:
                _handle(str(exc))
                eval_replay_module = None
            if eval_replay_module != train_replay_module:
                _handle(f"replay_module mismatch: train={train_replay_module} vs eval={eval_replay_module}")

    train_replay_per_layers_raw = (train_info.get("replay_per_layers") or "").strip()
    if train_replay_per_layers_raw:
        try:
            train_replay_per_layers = _normalize_replay_per_layers(train_replay_per_layers_raw)
        except ValueError:
            train_replay_per_layers = None
        if train_replay_per_layers is not None:
            eval_replay_per_layers = int(getattr(args, "replay_per_layers", -1))
            if eval_replay_per_layers != train_replay_per_layers:
                _handle(
                    f"replay_per_layers mismatch: train={train_replay_per_layers} vs eval={eval_replay_per_layers}"
                )

    # Specials config must match training if provided.
    train_num_specials = (train_info.get("num_specials") or "").strip()
    if train_num_specials:
        try:
            train_num_specials_i = int(train_num_specials)
        except Exception:
            train_num_specials_i = None
        if train_num_specials_i is not None and int(getattr(args, "num_specials", -1)) != train_num_specials_i:
            _handle(f"num_specials mismatch: train={train_num_specials_i} vs eval={args.num_specials}")
    else:
        if mode != "off":
            print("[align][warn] speed_info.txt missing num_specials; cannot check specials count.")

    train_num_lora = (train_info.get("number_of_lora") or "").strip()
    if train_num_lora:
        try:
            train_num_lora_i = int(train_num_lora)
        except Exception:
            train_num_lora_i = None
        if train_num_lora_i is not None and int(getattr(args, "number_of_lora", -1)) != train_num_lora_i:
            _handle(f"number_of_lora mismatch: train={train_num_lora_i} vs eval={args.number_of_lora}")

    # System prompt mismatch is a common hidden source of eval drift; warn by default.
    train_system = (train_info.get("system_prompt") or "").strip()
    if train_system:
        eval_system = str(getattr(args, "system", "")).strip()
        if bool(getattr(args, "strict_system_match", False)) and eval_system != train_system:
            _handle("system prompt mismatch (strict_system_match enabled).")
        elif eval_system != train_system and mode != "off":
            print("[align][warn] system prompt differs from training (set --strict_system_match to enforce).")

    # Prompt mode alignment (train speed_info vs eval builder).
    train_prompt_mode = (train_info.get("prompt_mode") or "").strip()
    if train_prompt_mode:
        eval_prompt_mode = "system+user(chat_template)"
        if train_prompt_mode != eval_prompt_mode:
            _handle(f"prompt_mode mismatch: train={train_prompt_mode} vs eval={eval_prompt_mode}")

    train_prompt_builder = (train_info.get("prompt_user_builder") or "").strip()
    if train_prompt_builder:
        eval_task = infer_prompt_task(
            dataset=getattr(args, "dataset", None),
            explicit_task=getattr(args, "prompt_template_task_hint", None),
        )
        eval_builder = prompt_builder_label(
            getattr(args, "prompt_template_mode", DEFAULT_PROMPT_TEMPLATE_MODE),
            eval_task,
        )
        if train_prompt_builder != eval_builder:
            _handle(f"prompt_user_builder mismatch: train={train_prompt_builder} vs eval={eval_builder}")

    train_fields = (train_info.get("non_teacher_fields") or "").strip()
    if train_fields:
        fields = {f.strip() for f in train_fields.split(",") if f.strip()}
        if "document" in fields and int(getattr(args, "use_docs", 1)) == 0:
            _handle("use_docs=0 but training prompt used document field.")
        if "document" not in fields and int(getattr(args, "use_docs", 1)) == 1:
            if mode != "off":
                print("[align][warn] eval uses documents but training prompt did not include document field.")

    # Attention impl mismatch can introduce subtle numeric drift; optionally enforce.
    train_attn = (train_info.get("attn_impl") or "").strip()
    if train_attn:
        if bool(getattr(args, "strict_attn_match", False)):
            if bool(getattr(args, "force_eager", False)):
                if train_attn != "eager":
                    _handle(f"attn_impl mismatch: train={train_attn} vs eval=eager (force_eager enabled).")
            else:
                eval_attn = str(getattr(args, "attn_impl", "auto") or "auto").strip()
                if eval_attn == "auto":
                    _handle(f"attn_impl unknown at eval; train used {train_attn}. Set --attn_impl {train_attn} (and --no_force_eager).")
                elif eval_attn != train_attn:
                    _handle(f"attn_impl mismatch: train={train_attn} vs eval={eval_attn}")
        else:
            if bool(getattr(args, "force_eager", False)) and train_attn != "eager":
                print(f"[align][warn] eval is forcing eager attention but train used attn_impl={train_attn} (set --strict_attn_match to enforce).")


def normalize_answer(s: str) -> str:
    s = (s or "").lower()
    s = re.sub(r"[^a-z0-9가-힣]+", " ", s)
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def f1_score(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    common = {}
    for t in pred_tokens:
        common[t] = common.get(t, 0) + 1
    num_same = 0
    for t in gold_tokens:
        if common.get(t, 0) > 0:
            common[t] -= 1
            num_same += 1
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)


def exact_match(prediction: str, ground_truth: str) -> bool:
    return normalize_answer(prediction) == normalize_answer(ground_truth)


def extract_answer(text: str, mode: str) -> str:
    s = (text or "").strip()
    if not s:
        return s
    if mode == "none":
        return s
    if mode in ("boxed", "boxed_or_last_line"):
        patterns = [
            r"\\boxed\s*\{(.*?)\}",      # \boxed{...}
            r"\\\\boxed\s*\{(.*?)\}",    # \\boxed{...} (escaped backslash in text)
            r"boxed\s*\{(.*?)\}",        # boxed{...} (missing leading backslash)
        ]
        boxed = None
        for pat in patterns:
            ms = list(re.finditer(pat, s, flags=re.DOTALL))
            if ms:
                boxed = ms[-1].group(1).strip()
                break
        if boxed is not None:
            return boxed
        if mode == "boxed":
            return s
    if mode in ("last_line", "boxed_or_last_line"):
        lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
        if lines:
            return lines[-1]
    return s


def extract_boxed_only(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    patterns = [
        r"\\boxed\s*\{(.*?)\}",
        r"\\\\boxed\s*\{(.*?)\}",
        r"boxed\s*\{(.*?)\}",
    ]
    for pat in patterns:
        ms = list(re.finditer(pat, s, flags=re.DOTALL))
        if ms:
            return ms[-1].group(1).strip()
    return ""


def normalize_math(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    s = s.replace("$", "").replace("\\,", "").replace(" ", "").replace("\n", "")
    return s.strip(".")


def extract_math_final(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    boxed = extract_boxed_only(s)
    if boxed:
        return boxed
    m = re.search(r"(?i)(final\s+answer|answer)\s*[:=]\s*(.+)", s)
    if m:
        return m.group(2).strip()
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if lines:
        return lines[-1]
    return s


def extract_gsm8k_final(text: str) -> str:
    s = (text or "").strip()
    if not s:
        return ""
    if "####" in s:
        tail = s.split("####")[-1].strip()
        return tail or s
    return extract_math_final(s)


def extract_code_candidate(text: str) -> str:
    raw = str(text or "").strip()
    if not raw:
        return ""

    blocks = re.findall(r"```(?:python|py)?\s*([\s\S]*?)```", raw, flags=re.IGNORECASE)
    if blocks:
        raw = max(blocks, key=len).strip()
    elif "```" in raw:
        parts = raw.split("```", 1)
        raw = parts[1].strip() if len(parts) > 1 else raw
        raw = re.sub(r"^(?:python|py)\s*\n", "", raw, flags=re.IGNORECASE)

    for marker in ("\nif __name__", "\ndef main(", "\nprint("):
        pos = raw.find(marker)
        if pos >= 0:
            raw = raw[:pos]
    for tok in ("<|eot_id|>", "<|endoftext|>", "</s>"):
        raw = raw.replace(tok, "")
    return raw.strip()


def _bigcodebench_metadata(answers: List[str]) -> dict:
    if len(answers) < 2:
        return {}
    try:
        data = json.loads(str(answers[1] or ""))
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def _prepare_bigcodebench_code(candidate: str, metadata: dict) -> str:
    code = extract_code_candidate(candidate)
    code_prompt = str(metadata.get("code_prompt") or "").rstrip()
    entry_point = str(metadata.get("entry_point") or "task_func").strip() or "task_func"
    if code_prompt and f"def {entry_point}" not in code:
        code = f"{code_prompt}\n{code}".strip()
    return code.strip()


def run_bigcodebench_tests(candidate: str, metadata: dict, timeout_s: int) -> dict:
    code = _prepare_bigcodebench_code(candidate, metadata)
    test = str(metadata.get("test") or "").strip()
    if not code or not test:
        return {
            "passed": False,
            "returncode": None,
            "timeout": False,
            "error": "missing generated code or test",
            "code": code,
            "stdout": "",
            "stderr": "",
        }

    script = (
        f"{code.rstrip()}\n\n"
        f"{test.rstrip()}\n\n"
        "if __name__ == '__main__':\n"
        "    unittest.main()\n"
    )
    with tempfile.TemporaryDirectory(prefix="bigcodebench_eval_", ignore_cleanup_errors=True) as tmp_dir:
        script_path = Path(tmp_dir) / "candidate_test.py"
        script_path.write_text(script, encoding="utf-8")
        env = os.environ.copy()
        env.setdefault("MPLBACKEND", "Agg")
        test_python = str(os.environ.get("BIGCODEBENCH_TEST_PYTHON_BIN") or sys.executable)
        try:
            proc = subprocess.run(
                [test_python, str(script_path)],
                cwd=tmp_dir,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                timeout=max(1, int(timeout_s)),
            )
            return {
                "passed": proc.returncode == 0,
                "returncode": proc.returncode,
                "timeout": False,
                "error": "",
                "code": code,
                "stdout": (proc.stdout or "")[-4000:],
                "stderr": (proc.stderr or "")[-4000:],
            }
        except subprocess.TimeoutExpired as exc:
            return {
                "passed": False,
                "returncode": None,
                "timeout": True,
                "error": f"timeout after {timeout_s}s",
                "code": code,
                "stdout": (exc.stdout or "")[-4000:] if isinstance(exc.stdout, str) else "",
                "stderr": (exc.stderr or "")[-4000:] if isinstance(exc.stderr, str) else "",
            }


def _question_text(val) -> str:
    if isinstance(val, dict):
        return str(val.get("text") or val.get("question") or "").strip()
    return str(val or "").strip()


def _doc_text(val) -> str:
    if isinstance(val, dict):
        body = (val.get("text") or val.get("document") or val.get("html") or "").strip()
        return body
    return str(val or "").strip()


def _answers_from_example(ex) -> List[str]:
    answers: List[str] = []
    for key in ("answer", "answers", "gold_answers"):
        val = ex.get(key)
        if isinstance(val, list):
            answers.extend([str(v).strip() for v in val if isinstance(v, str) and v.strip()])
        elif isinstance(val, str) and val.strip():
            answers.append(val.strip())
    if answers:
        return answers
    anns = ex.get("annotations")
    if isinstance(anns, list):
        for ann in anns:
            if not isinstance(ann, dict):
                continue
            sa = ann.get("short_answers")
            if isinstance(sa, list):
                for s in sa:
                    if isinstance(s, dict):
                        txt = s.get("text") or s.get("answer_text")
                        if isinstance(txt, str) and txt.strip():
                            answers.append(txt.strip())
            la = ann.get("long_answer")
            if isinstance(la, dict):
                txt = la.get("text")
                if isinstance(txt, str) and txt.strip():
                    answers.append(txt.strip())
    return answers


def _first_text(ex: dict, keys: Iterable[str]) -> str:
    for key in keys:
        if key not in ex:
            continue
        val = ex.get(key)
        if isinstance(val, str):
            s = val.strip()
            if s:
                return s
        if isinstance(val, dict):
            s = _question_text(val)
            if s:
                return s
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item.strip():
                    return item.strip()
                if isinstance(item, dict):
                    s = _question_text(item)
                    if s:
                        return s
    return ""


def _docs_from_value(val) -> List[str]:
    if val is None:
        return []
    if isinstance(val, list):
        docs: List[str] = []
        for item in val:
            if isinstance(item, dict):
                txt = _doc_text(item)
            elif isinstance(item, str):
                txt = item.strip()
            else:
                txt = str(item).strip()
            if txt:
                docs.append(txt)
        return docs
    if isinstance(val, dict):
        txt = _doc_text(val)
        return [txt] if txt else []
    if isinstance(val, str):
        s = val.strip()
        return [s] if s else []
    s = str(val).strip()
    return [s] if s else []


def _extra_answers_from_keys(ex: dict, keys: Iterable[str]) -> List[str]:
    out: List[str] = []
    for key in keys:
        if key not in ex:
            continue
        val = ex.get(key)
        if isinstance(val, list):
            for item in val:
                if isinstance(item, str) and item.strip():
                    out.append(item.strip())
                elif item is not None and not isinstance(item, (dict, list)):
                    s = str(item).strip()
                    if s:
                        out.append(s)
        elif isinstance(val, str) and val.strip():
            out.append(val.strip())
        elif val is not None and not isinstance(val, (dict, list)):
            s = str(val).strip()
            if s:
                out.append(s)
    return out


def _unique_keep_order(items: Iterable[str]) -> List[str]:
    seen = set()
    uniq: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        uniq.append(item)
    return uniq


def _trivia_answers(ex) -> List[str]:
    answers: List[str] = []
    ans = ex.get("answer")
    if isinstance(ans, dict):
        for key in ("value", "normalized_value"):
            val = ans.get(key)
            if isinstance(val, str) and val.strip():
                answers.append(val.strip())
        aliases = ans.get("aliases") or ans.get("normalized_aliases")
        if isinstance(aliases, list):
            for v in aliases:
                if isinstance(v, str) and v.strip():
                    answers.append(v.strip())
    elif isinstance(ans, list):
        for v in ans:
            if isinstance(v, str) and v.strip():
                answers.append(v.strip())
    elif isinstance(ans, str) and ans.strip():
        answers.append(ans.strip())

    extra = _answers_from_example(ex)
    if extra:
        answers.extend(extra)
    return _unique_keep_order([a for a in answers if isinstance(a, str) and a.strip()])


def iter_hotpotqa(split: str, config: str, context_mode: str) -> Iterable[Tuple[str, str, List[str]]]:
    ds = load_dataset("hotpot_qa", config, split=split)
    for ex in ds:
        q = _question_text(ex.get("question"))
        if not q:
            continue
        answer = ex.get("answer")
        answers = [answer.strip()] if isinstance(answer, str) and answer.strip() else []

        ctx = ex.get("context") or {}
        titles = ctx.get("title") or []
        sentences = ctx.get("sentences") or []
        doc_parts = []
        if context_mode == "supporting":
            supp = ex.get("supporting_facts") or {}
            supp_titles = supp.get("title") or []
            supp_ids = supp.get("sent_id") or []
            by_title = {}
            for t, sid in zip(supp_titles, supp_ids):
                by_title.setdefault(t, []).append(int(sid))
            for title, sents in zip(titles, sentences):
                keep = by_title.get(title, [])
                if not keep:
                    continue
                picked = [sents[i] for i in keep if 0 <= i < len(sents)]
                if not picked:
                    continue
                doc_parts.append(" ".join(picked))
        if not doc_parts:
            for title, sents in zip(titles, sentences):
                if not sents:
                    continue
                doc_parts.append(" ".join(sents))
        doc = _join_context_blocks(doc_parts)
        yield q, doc, answers


def _passage_docs(passages: Optional[List[dict]]) -> List[str]:
    docs: List[str] = []
    if not passages:
        return docs
    for p in passages:
        if not isinstance(p, dict):
            continue
        txt = _doc_text(p)
        if txt:
            docs.append(txt)
    return docs


def _join_context_blocks(blocks: Iterable[str], label: str = "Document") -> str:
    parts = [b.strip() for b in blocks if isinstance(b, str) and b.strip()]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    # Join with blank lines only (no "Document N:" labels).
    return "\n\n".join(parts)


def _load_tevatron_wikipedia_nq(split: str):
    split_alias = (split or "dev").strip().lower()
    if split_alias in {"validation", "valid", "val"}:
        split_alias = "dev"
    files = {
        "train": "nq-train.jsonl.gz",
        "dev": "nq-dev.jsonl.gz",
        "test": "nq-test.jsonl.gz",
    }
    if split_alias not in files:
        raise ValueError(f"Unsupported split for Tevatron/wikipedia-nq: {split}")
    data_path = hf_hub_download(
        repo_id="Tevatron/wikipedia-nq",
        repo_type="dataset",
        filename=files[split_alias],
    )
    return load_dataset("json", data_files={split_alias: data_path}, split=split_alias)


def _load_nq_dataset(dataset_name: str, config: Optional[str], split: str):
    if (dataset_name or "").strip() == "Tevatron/wikipedia-nq":
        return _load_tevatron_wikipedia_nq(split)
    try:
        return load_dataset(dataset_name, config, split=split) if config else load_dataset(dataset_name, split=split)
    except RuntimeError as exc:
        msg = str(exc)
        if "Dataset scripts are no longer supported" in msg and (dataset_name or "").strip() == "Tevatron/wikipedia-nq":
            return _load_tevatron_wikipedia_nq(split)
        raise


def iter_nq(
    split: str,
    dataset_name: str,
    config: Optional[str],
    passage_usage: str,
    shuffle_passages: bool,
    shuffle_seed: int,
) -> Iterable[Tuple[str, str, List[str]]]:
    ds = _load_nq_dataset(dataset_name, config, split)
    usage = (passage_usage or "all").strip().lower()
    rng = random.Random(int(shuffle_seed))
    for ex in ds:
        q = _question_text(ex.get("question") or ex.get("query"))
        if not q:
            continue
        doc = ""
        if "positive_passages" in ex or "negative_passages" in ex:
            pos = ex.get("positive_passages") or []
            neg = ex.get("negative_passages") or []
            if usage == "pos":
                docs = _passage_docs(pos)
            elif usage == "mix":
                docs = _passage_docs(pos[:1]) if pos else []
                docs.extend(_passage_docs(neg))
            else:
                docs = _passage_docs(pos) + _passage_docs(neg)
            if shuffle_passages and len(docs) > 1:
                rng.shuffle(docs)
            doc = _join_context_blocks(docs)
        elif "document" in ex:
            doc = _doc_text(ex.get("document"))
        elif "context" in ex:
            doc = _doc_text(ex.get("context"))
        answers = _answers_from_example(ex)
        if not answers:
            continue
        yield q, doc, answers


def _coerce_trivia_pages(pages) -> List[dict]:
    if isinstance(pages, list):
        return [p for p in pages if isinstance(p, dict)]
    if isinstance(pages, dict):
        # Some TriviaQA configs store pages as dict-of-lists.
        if any(isinstance(pages.get(k), str) for k in ("wiki_context", "search_context", "text", "document", "html")):
            return [pages]
        list_fields = {k: v for k, v in pages.items() if isinstance(v, list)}
        if not list_fields:
            return []
        max_len = max((len(v) for v in list_fields.values()), default=0)
        items: List[dict] = []
        for i in range(max_len):
            item = {}
            for k, v in list_fields.items():
                if i < len(v):
                    item[k] = v[i]
            if item:
                items.append(item)
        return items
    return []


def _trivia_docs(ex, doc_source: str, max_docs: int) -> str:
    def _docs_from_pages(pages) -> List[str]:
        docs: List[str] = []
        for page in pages:
            if not isinstance(page, dict):
                continue
            if "wiki_context" in page:
                txt = page.get("wiki_context")
            elif "search_context" in page:
                txt = page.get("search_context")
            else:
                txt = _doc_text(page)
            if not isinstance(txt, str) or not txt.strip():
                continue
            title = page.get("title")
            if isinstance(title, str) and title.strip():
                docs.append(f"{title.strip()}\n{txt.strip()}")
            else:
                docs.append(txt.strip())
            if int(max_docs) > 0 and len(docs) >= int(max_docs):
                break
        return docs

    source = (doc_source or "auto").strip().lower()
    if source in {"entity_pages", "entities"}:
        docs = _docs_from_pages(_coerce_trivia_pages(ex.get("entity_pages")))
    elif source in {"search_results", "search"}:
        docs = _docs_from_pages(_coerce_trivia_pages(ex.get("search_results")))
    else:
        docs = _docs_from_pages(_coerce_trivia_pages(ex.get("entity_pages")))
        if not docs:
            docs = _docs_from_pages(_coerce_trivia_pages(ex.get("search_results")))

    if not docs:
        for key in ("context", "document", "evidence"):
            doc = _doc_text(ex.get(key))
            if doc:
                docs.append(doc)
                break

    return _join_context_blocks(docs)


def iter_triviaqa(
    split: str,
    config: str,
    doc_source: str,
    max_docs: int,
) -> Iterable[Tuple[str, str, List[str]]]:
    ds = _safe_load_dataset("trivia_qa", config, split)
    for ex in ds:
        q = _question_text(ex.get("question"))
        if not q:
            continue
        answers = _trivia_answers(ex)
        if not answers:
            continue
        doc = _trivia_docs(ex, doc_source, max_docs)
        yield q, doc, answers


def iter_oolong(split: str, dataset_name: str, config: Optional[str]) -> Iterable[Tuple[str, str, List[str]]]:
    ds = _safe_load_dataset(dataset_name, config, split)
    for ex in ds:
        q = _first_text(ex, ("question", "query", "prompt", "instruction", "task", "problem"))
        docs: List[str] = []
        for field in ("context_window_text", "context_window", "document", "context", "passage",
                      "article", "text", "input", "documents", "passages", "contexts",
                      "paragraphs", "docs"):
            if field in ex:
                docs = _docs_from_value(ex.get(field))
                if docs:
                    break
        doc = _join_context_blocks(docs)
        if not q:
            raw = ""
            for field in ("input", "prompt", "text"):
                val = ex.get(field)
                if isinstance(val, str) and val.strip():
                    raw = val.strip()
                    break
            if raw:
                match = re.search(r"(?:^|\n)(?:question|query|q)\s*:\s*(.+)$", raw,
                                  flags=re.IGNORECASE | re.DOTALL)
                if match:
                    q = match.group(1).strip()
                    if not doc:
                        doc = raw[:match.start()].strip()
        if not q:
            continue
        answers = _answers_from_example(ex)
        if not answers:
            answers = _extra_answers_from_keys(
                ex, ("label", "labels", "target", "output", "expected", "answer_text")
            )
        if not answers:
            continue
        yield q, doc, answers


def _safe_load_dataset(path: str, name: Optional[str], split: str):
    if name:
        try:
            return _load_dataset_with_retry(path, name, split)
        except Exception as exc:
            print(f"[eval][warn] load_dataset({path}, {name}) failed: {type(exc).__name__}: {exc}")
            if str(path).strip().lower() == "thudm/longbench":
                raise
    return _load_dataset_with_retry(path, None, split)


def _load_dataset_with_retry(path: str, name: Optional[str], split: str, retries: int = 5):
    last_exc: Optional[Exception] = None
    load_kwargs = {"trust_remote_code": True} if str(path).lower() == "thudm/longbench" else {}
    for attempt in range(1, retries + 1):
        try:
            if name:
                return load_dataset(path, name, split=split, **load_kwargs)
            return load_dataset(path, split=split, **load_kwargs)
        except Exception as exc:
            last_exc = exc
            if attempt >= retries:
                break
            sleep_s = min(60.0, 2.0 * (2 ** (attempt - 1)))
            print(f"[eval][warn] load_dataset failed (attempt {attempt}/{retries}): "
                  f"{type(exc).__name__}: {exc}. Retrying in {sleep_s:.1f}s...")
            time.sleep(sleep_s)
    assert last_exc is not None
    raise last_exc


def iter_gsm8k(split: str, dataset_name: str, config: Optional[str]) -> Iterable[Tuple[str, str, List[str]]]:
    ds = _safe_load_dataset(dataset_name, config, split)
    for ex in ds:
        q = _question_text(ex.get("question"))
        if not q:
            continue
        raw = ex.get("answer")
        gold = extract_gsm8k_final(raw)
        if not gold:
            continue
        yield q, "", [gold]


def iter_math(split: str, dataset_name: str, config: Optional[str]) -> Iterable[Tuple[str, str, List[str]]]:
    ds = _safe_load_dataset(dataset_name, config, split)
    for ex in ds:
        q = _question_text(ex.get("problem") or ex.get("question"))
        if not q:
            continue
        raw_answer = ex.get("answer")
        raw_solution = ex.get("solution")
        solution = raw_solution.strip() if isinstance(raw_solution, str) and raw_solution.strip() else ""
        gold = ""
        if isinstance(raw_answer, str) and raw_answer.strip():
            gold = raw_answer.strip()
        elif solution:
            gold = extract_math_final(solution)
        if not gold:
            continue
        answers = [gold]
        if solution:
            answers.append(solution)
        yield q, "", answers


def _mathbench_cache_root() -> Path:
    raw = (
        os.environ.get("MATHBENCH_CACHE_DIR")
        or os.environ.get("HF_HOME")
        or os.environ.get("XDG_CACHE_HOME")
        or str(Path.home() / ".cache")
    )
    return Path(raw).expanduser() / "speed_mathbench"


def _mathbench_jsonl_root(data_dir: str, data_url: str) -> Path:
    candidates: list[Path] = []
    if str(data_dir or "").strip():
        base = Path(data_dir).expanduser()
        candidates.extend([base, base / "mathbench_v1"])
    cache_root = _mathbench_cache_root()
    candidates.extend([cache_root / "mathbench_v1", cache_root])

    for candidate in candidates:
        if candidate.is_dir() and list(candidate.glob("*/*.jsonl")):
            return candidate

    url = str(data_url or MATHBENCH_DEFAULT_URL).strip()
    if not url:
        raise FileNotFoundError(
            "MathBench data not found. Set --mathbench_data_dir to a directory containing mathbench_v1."
        )

    cache_root.mkdir(parents=True, exist_ok=True)
    zip_path = cache_root / "mathbench_v1.zip"
    print(f"[eval][mathbench] downloading MathBench data from {url} to {zip_path}")
    urllib.request.urlretrieve(url, zip_path)
    with zipfile.ZipFile(zip_path) as zf:
        zf.extractall(cache_root)

    root = cache_root / "mathbench_v1"
    if not root.is_dir() or not list(root.glob("*/*.jsonl")):
        raise FileNotFoundError(f"MathBench archive did not contain expected jsonl files under {root}")
    return root


def _format_mathbench_question(ex: dict) -> str:
    question = _question_text(ex.get("question"))
    if not question:
        return ""
    options = ex.get("options")
    if isinstance(options, list) and options:
        labels = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        lines = [question.strip(), "", "Options:"]
        for idx, option in enumerate(options):
            label = labels[idx] if idx < len(labels) else str(idx + 1)
            lines.append(f"{label}. {str(option).strip()}")
        lines.append(
            "\nChoose the correct option letter. After solving, put only the option letter "
            "inside \\\\boxed{} (for example, \\\\boxed{A})."
        )
        return "\n".join(lines).strip()
    return question.strip()


def _iter_mathbench_records(root: Path) -> Iterable[Tuple[str, str, List[str], str]]:
    for jsonl_path in sorted(root.glob("*/*.jsonl")):
        group = jsonl_path.relative_to(root).with_suffix("").as_posix()
        with jsonl_path.open("r", encoding="utf-8") as f:
            for line_no, line in enumerate(f, 1):
                raw = line.strip()
                if not raw:
                    continue
                try:
                    ex = json.loads(raw)
                except Exception:
                    continue
                if not isinstance(ex, dict):
                    continue
                question = _format_mathbench_question(ex)
                answer = str(ex.get("answer") or "").strip()
                if not question or not answer:
                    continue
                yield question, "", [answer], group


def iter_mathbench(
    data_dir: str,
    data_url: str,
    sample_seed: int,
) -> Iterable[Tuple[str, str, List[str]]]:
    root = _mathbench_jsonl_root(data_dir, data_url)
    groups: dict[str, list[Tuple[str, str, List[str]]]] = {}
    for question, document, answers, group in _iter_mathbench_records(root):
        groups.setdefault(group, []).append((question, document, answers))

    rng = random.Random(int(sample_seed))
    ordered_groups = sorted(groups)
    rng.shuffle(ordered_groups)
    for bucket in groups.values():
        rng.shuffle(bucket)
    total_records = sum(len(bucket) for bucket in groups.values())
    single_choice_records = sum(len(bucket) for group, bucket in groups.items() if "single_choice" in group)
    cloze_records = sum(len(bucket) for group, bucket in groups.items() if "cloze" in group)
    other_records = total_records - single_choice_records - cloze_records
    print(
        f"[eval][mathbench] loaded {total_records} samples from {len(ordered_groups)} strata "
        f"single_choice={single_choice_records} cloze={cloze_records} other={other_records} "
        f"root={root} sample_seed={int(sample_seed)}"
    )

    positions = {group: 0 for group in ordered_groups}
    while True:
        progressed = False
        for group in ordered_groups:
            idx = positions[group]
            bucket = groups[group]
            if idx >= len(bucket):
                continue
            positions[group] = idx + 1
            progressed = True
            yield bucket[idx]
        if not progressed:
            break


def _join_code_prompt_and_solution(code_prompt: str, solution: str) -> str:
    prefix = str(code_prompt or "").rstrip()
    body = str(solution or "").strip("\n")
    if not prefix:
        return body.strip()
    if not body:
        return prefix.strip()
    return f"{prefix}\n{body}".strip()


def iter_bigcodebench(
    split: str,
    dataset_name: str,
    config: Optional[str],
    prompt_variant: str,
) -> Iterable[Tuple[str, str, List[str]]]:
    ds = _safe_load_dataset(dataset_name, config, split)
    variant = str(prompt_variant or "instruct").strip().lower()
    for ex in ds:
        if variant in {"complete", "complete_prompt"}:
            question = _question_text(ex.get("complete_prompt"))
        elif variant in {"code", "code_prompt"}:
            question = _question_text(ex.get("code_prompt"))
        else:
            question = _question_text(ex.get("instruct_prompt") or ex.get("prompt"))
        if not question:
            continue

        code_prompt = str(ex.get("code_prompt") or "").strip("\n")
        canonical = str(ex.get("canonical_solution") or "").strip("\n")
        reference_code = _join_code_prompt_and_solution(code_prompt, canonical)
        metadata = {
            "task_id": str(ex.get("task_id") or ""),
            "entry_point": str(ex.get("entry_point") or "task_func"),
            "code_prompt": code_prompt,
            "test": str(ex.get("test") or ""),
        }
        yield question, "", [reference_code, json.dumps(metadata, ensure_ascii=True)]


def iter_cnndm(split: str, dataset_name: str, config: Optional[str]) -> Iterable[Tuple[str, str, List[str]]]:
    ds = _safe_load_dataset(dataset_name, config, split)
    for ex in ds:
        doc = _doc_text(ex.get("article"))
        if not doc:
            continue
        q = "Summarize the passage."
        highlights = ex.get("highlights")
        if not isinstance(highlights, str) or not highlights.strip():
            continue
        yield q, doc, [highlights.strip()]


def _match_sniah_task(category: str, ruler_task: str, task_filter: str) -> bool:
    if not task_filter or task_filter in {"all", "*"}:
        return True
    task_filter = task_filter.lower()
    category = (category or "").lower()
    ruler_task = (ruler_task or "").lower()
    return (task_filter in category) or (task_filter in ruler_task)


def _parse_sniah_context_length(category: str, info_length) -> int:
    if isinstance(info_length, int) and info_length > 0:
        return info_length
    if isinstance(info_length, str) and info_length.isdigit():
        return int(info_length)
    if category:
        parts = category.split("_")
        if parts and parts[-1].isdigit():
            return int(parts[-1])
    return 0


def iter_sniah(
    split: str,
    dataset_name: str,
    config: str,
    task_filter: str,
    context_length: int,
    shuffle: bool,
    shuffle_seed: int,
    stratify_context_length: bool,
    max_samples: int,
    tokenizer,
    max_doc_tokens_filter: int,
) -> Iterable[Tuple[str, str, List[str]]]:
    ds = load_dataset(dataset_name, config, split=split)
    if shuffle and not stratify_context_length:
        ds = ds.shuffle(seed=int(shuffle_seed))
    if not stratify_context_length:
        for ex in ds:
            category = ex.get("category") if isinstance(ex, dict) else ""
            info = ex.get("extra_info") or {}
            if not _match_sniah_task(category, info.get("ruler_task"), task_filter):
                continue

            ctx_len = _parse_sniah_context_length(category, info.get("context_length"))
            if context_length and ctx_len and int(context_length) != int(ctx_len):
                continue

            prompt = ex.get("prompt") if isinstance(ex, dict) else ""
            user = extract_user_content(prompt)
            doc, question = split_sniah_user_content(user)
            if max_doc_tokens_filter and tokenizer is not None:
                try:
                    doc_len = len(tokenizer(doc, add_special_tokens=False).input_ids) if doc else 0
                except Exception:
                    doc_len = 0
                if doc_len > int(max_doc_tokens_filter):
                    continue
            answers = extract_sniah_answers(info)
            if not answers:
                continue
            if not question:
                question = "Answer the hidden needle mentioned in the document."
            yield question, doc, answers
        return

    rng = random.Random(int(shuffle_seed))
    buckets: dict[int, List[Tuple[str, str, List[str]]]] = {}
    for ex in ds:
        category = ex.get("category") if isinstance(ex, dict) else ""
        info = ex.get("extra_info") or {}
        if not _match_sniah_task(category, info.get("ruler_task"), task_filter):
            continue

        ctx_len = _parse_sniah_context_length(category, info.get("context_length"))
        if context_length and ctx_len and int(context_length) != int(ctx_len):
            continue

        prompt = ex.get("prompt") if isinstance(ex, dict) else ""
        user = extract_user_content(prompt)
        doc, question = split_sniah_user_content(user)
        if max_doc_tokens_filter and tokenizer is not None:
            try:
                doc_len = len(tokenizer(doc, add_special_tokens=False).input_ids) if doc else 0
            except Exception:
                doc_len = 0
            if doc_len > int(max_doc_tokens_filter):
                continue
        answers = extract_sniah_answers(info)
        if not answers:
            continue
        if not question:
            question = "Answer the hidden needle mentioned in the document."
        buckets.setdefault(int(ctx_len or 0), []).append((question, doc, answers))

    keys = list(buckets.keys())
    rng.shuffle(keys)
    for items in buckets.values():
        rng.shuffle(items)

    picked: List[Tuple[str, str, List[str]]] = []
    while keys and (max_samples <= 0 or len(picked) < max_samples):
        next_keys: List[int] = []
        for k in keys:
            bucket = buckets.get(k) or []
            if bucket:
                picked.append(bucket.pop())
                if max_samples > 0 and len(picked) >= max_samples:
                    break
                if bucket:
                    next_keys.append(k)
            # drop empty buckets
        keys = next_keys

    for question, doc, answers in picked:
        yield question, doc, answers


def _normalize_choice_label(value) -> str:
    text = str(value or "").strip().upper()
    match = re.search(r"\b([A-D])\b", text)
    return match.group(1) if match else text[:1]


def extract_choice_answer(text: str) -> str:
    raw = str(text or "").strip()
    patterns = (
        r"the\s+correct\s+answer\s+is\s*\(?\s*([A-D])\s*\)?",
        r"(?:answer|option|choice)\s*(?:is|:)?\s*\(?\s*([A-D])\s*\)?",
        r"^\s*\(?\s*([A-D])\s*\)?(?:[\.\)]|\s|$)",
        r"\(([A-D])\)",
    )
    for pattern in patterns:
        match = re.search(pattern, raw, flags=re.IGNORECASE)
        if match:
            return str(match.group(1)).upper()
    return ""


def eval_assistant_prefix(dataset: str | None, task: str | None) -> Optional[str]:
    task_norm = str(task or "").strip().lower()
    if task_norm == "choice":
        return "The correct answer is"
    return None


def normalize_longbench_dataset_name(raw: str | None) -> str:
    return str(raw or LONGBENCH_V1_DEFAULT_DATASET).strip()


def longbench_version(dataset_name: str | None) -> str:
    normalized = normalize_longbench_dataset_name(dataset_name).lower()
    if normalized.endswith("longbench-v2"):
        return "v2"
    return "v1"


def _longbench_v1_root() -> Path:
    override = str(os.environ.get("SPEED_LONGBENCH_ROOT", "") or "").strip()
    if override:
        return Path(override).expanduser()
    repo_root = Path(__file__).resolve().parents[2]
    nested = repo_root / "LongBench" / "LongBench"
    if nested.is_dir():
        return nested
    return repo_root / "LongBench"


def _load_longbench_v1_json(filename: str) -> dict:
    root = _longbench_v1_root()
    key = str((root / "config" / filename).resolve())
    cached = _LONGBENCH_V1_CONFIG_CACHE.get(key)
    if cached is not None:
        return cached
    path = root / "config" / filename
    if not path.is_file():
        raise FileNotFoundError(
            f"LongBench v1 config not found: {path}. "
            "Set SPEED_LONGBENCH_ROOT to the official THUDM/LongBench/LongBench directory."
        )
    with path.open("r", encoding="utf-8") as f:
        data = json.load(f)
    _LONGBENCH_V1_CONFIG_CACHE[key] = data
    return data


def _load_longbench_v1_metrics_module():
    global _LONGBENCH_V1_METRICS_MODULE
    if _LONGBENCH_V1_METRICS_MODULE is not None:
        return _LONGBENCH_V1_METRICS_MODULE
    path = _longbench_v1_root() / "metrics.py"
    if not path.is_file():
        raise FileNotFoundError(
            f"LongBench v1 metrics.py not found: {path}. "
            "Set SPEED_LONGBENCH_ROOT to the official THUDM/LongBench/LongBench directory."
        )
    spec = importlib.util.spec_from_file_location("_speed_longbench_v1_metrics", path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load LongBench v1 metrics from {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    _LONGBENCH_V1_METRICS_MODULE = module
    return module


def _parse_longbench_v1_configs(config: Optional[str]) -> List[str]:
    raw = str(config or "").strip()
    if not raw or raw.lower() == "all":
        return list(LONGBENCH_V1_DATASETS)
    requested = [item.strip() for item in re.split(r"[,;\s]+", raw) if item.strip()]
    unknown = [item for item in requested if item not in LONGBENCH_V1_DATASETS]
    if unknown:
        raise ValueError(
            f"Unknown LongBench v1 config(s): {', '.join(unknown)}. "
            f"Known configs: {', '.join(LONGBENCH_V1_DATASETS)}"
        )
    return requested


def _longbench_v1_prompt_dataset_name(dataset_name: str) -> str:
    return normalize_longbench_dataset_name(dataset_name) or LONGBENCH_V1_DEFAULT_DATASET


def iter_longbench_v1(
    split: str,
    dataset_name: str,
    config: Optional[str],
) -> Iterable[Tuple[str, str, List[str], dict]]:
    dataset2prompt = _load_longbench_v1_json("dataset2prompt.json")
    dataset2maxlen = _load_longbench_v1_json("dataset2maxlen.json")
    hf_dataset = _longbench_v1_prompt_dataset_name(dataset_name)
    for subset in _parse_longbench_v1_configs(config):
        prompt_format = str(dataset2prompt[subset])
        max_new_tokens = int(dataset2maxlen.get(subset, 128) or 128)
        ds = _safe_load_dataset(hf_dataset, subset, split)
        for ex in ds:
            if not isinstance(ex, dict):
                continue
            try:
                prompt = prompt_format.format(**ex)
            except KeyError as exc:
                raise KeyError(f"LongBench v1 prompt field missing for {subset}: {exc}") from exc
            answers_raw = ex.get("answers") or []
            if isinstance(answers_raw, str):
                answers = [answers_raw]
            else:
                answers = [str(item) for item in answers_raw if item is not None]
            if not prompt or not answers:
                continue
            yield "", prompt, answers, {
                "longbench_version": "v1",
                "longbench_subtask": subset,
                "longbench_length": ex.get("length"),
                "all_classes": ex.get("all_classes"),
                "max_new_tokens": max_new_tokens,
            }


def score_longbench_v1(prediction: str, answers: List[str], metadata: dict) -> tuple[float, str]:
    subset = str(metadata.get("longbench_subtask") or "").strip()
    metric_name = LONGBENCH_V1_DATASET2METRIC.get(subset)
    if not metric_name:
        raise ValueError(f"Unknown LongBench v1 scoring subset: {subset}")
    prediction = str(prediction or "")
    if subset in {"trec", "triviaqa", "samsum", "lsht"}:
        prediction = prediction.lstrip("\n").split("\n")[0]
    metric = getattr(_load_longbench_v1_metrics_module(), metric_name)
    all_classes = metadata.get("all_classes")
    best_score = 0.0
    best_answer = ""
    for answer in answers:
        score = float(metric(prediction, str(answer), all_classes=all_classes))
        if score >= best_score:
            best_score = score
            best_answer = str(answer)
    return best_score, best_answer


def update_longbench_v1_buckets(buckets: dict[str, List[float]], metadata: dict, score: Optional[float]) -> None:
    if score is None:
        return
    subset = str(metadata.get("longbench_subtask") or "").strip()
    if subset:
        buckets.setdefault(subset, []).append(float(score))


def summarize_longbench_v1_buckets(buckets: dict[str, List[float]]) -> dict:
    per_dataset = {
        name: round(100.0 * sum(values) / len(values), 2)
        for name, values in buckets.items()
        if values
    }
    category_scores = {}
    for category, names in LONGBENCH_V1_CATEGORY_GROUPS.items():
        values = [per_dataset[name] for name in names if name in per_dataset]
        if values:
            category_scores[category] = round(sum(values) / len(values), 2)
    overall = round(sum(per_dataset.values()) / len(per_dataset), 2) if per_dataset else None
    return {
        "score": overall,
        "scores": per_dataset,
        "category_scores": category_scores,
    }


def normalize_longbench_prompt_style(raw: str | None) -> str:
    style = str(raw or "official").strip().lower().replace("-", "_")
    aliases = {
        "": "official",
        "direct": "official",
        "0shot": "official",
        "official_direct": "official",
        "cot": "official_cot",
        "0shot_cot": "official_cot",
    }
    style = aliases.get(style, style)
    if style not in {"official", "official_cot"}:
        raise ValueError("--longbench_prompt_style must be one of official or official_cot")
    return style


def longbench_uses_official_cot(args) -> bool:
    return (
        str(getattr(args, "dataset", "") or "").strip().lower() == "longbench"
        and longbench_version(getattr(args, "longbench_dataset", LONGBENCH_V1_DEFAULT_DATASET)) == "v2"
        and normalize_longbench_prompt_style(getattr(args, "longbench_prompt_style", "official")) == "official_cot"
    )


def _longbench_question_block(ex: dict) -> str:
    question = str(ex.get("question") or "").strip()
    choices = []
    for key in ("A", "B", "C", "D"):
        value = str(ex.get(f"choice_{key}") or "").strip()
        if value:
            choices.append(f"({key}) {value}")
    choice_text = "\n".join(choices)
    parts = []
    if question:
        parts.append(f"What is the correct answer to this question: {question}")
    if choice_text:
        parts.extend(["Choices:", choice_text])
    return "\n".join(parts).strip()


def _format_longbench_question(ex: dict, prompt_style: str = "official") -> str:
    block = _longbench_question_block(ex)
    if not block:
        return ""
    style = normalize_longbench_prompt_style(prompt_style)
    if style == "official_cot":
        return f"{block}\n\nLet’s think step by step:"
    return f'{block}\n\nFormat your response as follows: "The correct answer is (insert answer here)".'


def longbench_cot_answer_question(cot_question: str, cot: str) -> str:
    question = str(cot_question or "").strip()
    marker = "Let’s think step by step:"
    if question.endswith(marker):
        question = question[: -len(marker)].rstrip()
    cot = str(cot or "").strip()
    return (
        "Please read the following text and answer the questions below.\n\n"
        "The text is too long and omitted here.\n\n"
        f"{question}\n\n"
        f"Let’s think step by step: {cot}\n\n"
        'Based on the above, what is the single, most likely answer choice? '
        'Format your response as follows: "The correct answer is (insert answer here)".'
    )


def iter_longbench_v2(
    split: str,
    dataset_name: str,
    config: Optional[str],
    prompt_style: str = "official",
) -> Iterable[Tuple[str, str, List[str]]]:
    ds = _safe_load_dataset(dataset_name, config, split)
    for ex in ds:
        if not isinstance(ex, dict):
            continue
        doc = str(ex.get("context") or "").strip()
        question = _format_longbench_question(ex, prompt_style=prompt_style)
        answer = _normalize_choice_label(ex.get("answer"))
        if not question or not answer:
            continue
        yield question, doc, [answer]


def truncate_doc(tokenizer, doc: str, max_doc_tokens: int) -> str:
    if max_doc_tokens <= 0 or not doc:
        return doc
    ids = tokenizer(
        doc,
        add_special_tokens=False,
        truncation=True,
        max_length=int(max_doc_tokens),
    ).input_ids
    if len(ids) < max_doc_tokens:
        return doc
    return tokenizer.decode(ids[:max_doc_tokens], skip_special_tokens=True)


def truncate_doc_middle(tokenizer, doc: str, max_doc_tokens: int) -> str:
    if max_doc_tokens <= 0 or not doc:
        return doc
    ids = tokenizer(doc, add_special_tokens=False, truncation=False).input_ids
    if len(ids) <= max_doc_tokens:
        return doc
    half = max(1, int(max_doc_tokens) // 2)
    keep_left = half
    keep_right = max(0, int(max_doc_tokens) - keep_left)
    kept = list(ids[:keep_left]) + (list(ids[-keep_right:]) if keep_right else [])
    return tokenizer.decode(kept, skip_special_tokens=True)


def _build_downstream_data_iter(dataset: str, args, tokenizer):
    if dataset == "hotpotqa":
        return iter_hotpotqa(args.split, args.hotpot_config, args.hotpot_context_mode), "qa_doc", "qa"
    if dataset == "nq":
        return (
            iter_nq(
                args.split,
                args.nq_dataset,
                args.nq_config,
                args.nq_passage_usage,
                bool(args.nq_shuffle_passages),
                int(args.nq_shuffle_seed),
            ),
            "qa_doc",
            "qa",
        )
    if dataset == "triviaqa":
        return (
            iter_triviaqa(
                args.split,
                args.triviaqa_config,
                args.triviaqa_doc_source,
                int(args.triviaqa_max_docs),
            ),
            "qa_doc",
            "qa",
        )
    if dataset == "oolong":
        return (
            iter_oolong(
                args.split,
                args.oolong_dataset,
                args.oolong_config,
            ),
            "qa_doc",
            "qa",
        )
    if dataset == "gsm8k":
        return iter_gsm8k(args.split, args.gsm8k_dataset, args.gsm8k_config), "math", "math"
    if dataset == "math":
        return iter_math(args.split, args.math_dataset, args.math_config), "math", "math"
    if dataset == "omni_math":
        return iter_math(args.split, args.omni_math_dataset, args.omni_math_config), "math", "math"
    if dataset == "mathbench":
        return (
            iter_mathbench(
                args.mathbench_data_dir,
                args.mathbench_data_url,
                int(args.mathbench_sample_seed),
            ),
            "math",
            "math",
        )
    if dataset == "bigcodebench":
        return (
            iter_bigcodebench(
                args.split,
                args.bigcodebench_dataset,
                args.bigcodebench_config,
                args.bigcodebench_prompt_variant,
            ),
            "code",
            "code",
        )
    if dataset == "longbench":
        if longbench_version(args.longbench_dataset) == "v2":
            return (
                iter_longbench_v2(
                    args.split,
                    args.longbench_dataset,
                    args.longbench_config,
                    args.longbench_prompt_style,
                ),
                "choice",
                "choice",
            )
        return (
            iter_longbench_v1(
                args.split,
                args.longbench_dataset,
                args.longbench_config,
            ),
            "raw",
            "longbench_v1",
        )
    if dataset == "sniah":
        return (
            iter_sniah(
                args.split,
                args.sniah_dataset,
                args.sniah_config,
                args.sniah_task,
                int(args.sniah_context_length),
                bool(args.sniah_shuffle),
                int(args.sniah_shuffle_seed),
                bool(args.sniah_stratify_context_length),
                int(args.max_samples),
                tokenizer,
                int(getattr(args, "sniah_doc_tokens_max", 0)),
            ),
            "qa_doc",
            "qa",
        )
    return iter_cnndm(args.split, args.cnndm_dataset, args.cnndm_config), "summary", "summary"


def _normalize_eval_answer_for_fewshot(task: str, answers: List[str]) -> str:
    if not answers:
        return ""
    primary = str(answers[0] or "").strip()
    if not primary:
        return ""
    task_name = str(task or "").strip().lower()
    if task_name in {"qa_doc", "math"}:
        if task_name == "math":
            solution = str(answers[1] if len(answers) > 1 else "").strip()
            if solution:
                if extract_boxed_only(solution):
                    return solution
                boxed_primary = extract_boxed_only(primary) or extract_math_final(primary) or primary
                boxed_primary = re.sub(r"\s+", " ", str(boxed_primary or "").strip())
                if boxed_primary:
                    return f"{solution}\n\nThe final answer is \\boxed{{{boxed_primary}}}."
                return solution
        boxed_content = extract_boxed_only(primary) or primary
        boxed_content = re.sub(r"\s+", " ", str(boxed_content or "").strip())
        if not boxed_content:
            return ""
        if task_name == "math":
            return f"The final answer is \\boxed{{{boxed_content}}}."
        return f"The answer is \\boxed{{{boxed_content}}}."
    if task_name == "code":
        if primary.startswith("```"):
            return primary
        return f"```python\n{primary}\n```"
    return primary


def _unpack_eval_sample(item) -> tuple[str, str, List[str], dict]:
    if not isinstance(item, (tuple, list)) or len(item) < 3:
        raise ValueError(f"eval sample must be a tuple/list of at least 3 fields, got {type(item).__name__}")
    question = str(item[0] or "")
    document = str(item[1] or "")
    raw_answers = item[2] or []
    if isinstance(raw_answers, str):
        answers = [raw_answers]
    else:
        answers = [str(answer) for answer in raw_answers if answer is not None]
    metadata = item[3] if len(item) >= 4 and isinstance(item[3], dict) else {}
    return question, document, answers, metadata


def _claim_longbench_v1_sample_slot(counts: dict[str, int], metadata: dict, max_samples: int) -> bool:
    limit = int(max_samples or 0)
    if limit <= 0:
        return True
    subtask = str(metadata.get("longbench_subtask") or "").strip() or "<unknown>"
    count = int(counts.get(subtask, 0) or 0)
    if count >= limit:
        return False
    counts[subtask] = count + 1
    return True


def _fewshot_signature(question: str, document: str, answers: List[str]) -> tuple[str, str, str]:
    primary = str(answers[0] if answers else "").strip()
    return (str(question or "").strip(), str(document or "").strip(), primary)


def _fewshot_override_key(dataset: str, question: str) -> tuple[str, str]:
    normalized_question = re.sub(r"\s+", " ", str(question or "").strip().lower())
    return (str(dataset or "").strip().lower(), normalized_question)


def _load_fewshot_answer_overrides(path_str: str, dataset: str) -> dict[tuple[str, str], str]:
    path_str = str(path_str or "").strip()
    if not path_str:
        return {}
    path = Path(path_str).expanduser()
    if not path.exists():
        print(f"[eval][fewshot][warn] fewshot answer override file not found: {path}")
        return {}

    wanted_dataset = str(dataset or "").strip().lower()
    overrides: dict[tuple[str, str], str] = {}
    skipped = 0
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            raw = line.strip()
            if not raw or raw.startswith("#"):
                continue
            try:
                row = json.loads(raw)
            except Exception:
                skipped += 1
                continue
            row_dataset = str(row.get("dataset", "") or "").strip().lower()
            if row_dataset and row_dataset != wanted_dataset:
                continue
            question = str(row.get("question", "") or "").strip()
            answer = str(row.get("answer", "") or row.get("answer_template", "") or "").strip()
            if not question or not answer:
                skipped += 1
                continue
            overrides[_fewshot_override_key(row_dataset or wanted_dataset, question)] = answer

    if overrides:
        print(
            f"[eval][fewshot] answer_overrides={len(overrides)} dataset={wanted_dataset} "
            f"file={path} skipped={skipped}"
        )
    return overrides


def _reservoir_sample_examples(data_iter, k: int, *, seed: int) -> List[tuple[str, str, List[str]]]:
    if k <= 0:
        return []
    rng = random.Random(int(seed))
    sample: List[tuple[str, str, List[str]]] = []
    seen = 0
    for item in data_iter:
        seen += 1
        if len(sample) < k:
            sample.append(item)
            continue
        idx = rng.randrange(seen)
        if idx < k:
            sample[idx] = item
    return sample


def _last_message_content(messages, role: str) -> str:
    wanted = str(role or "").strip().lower()
    for msg in reversed(list(messages or [])):
        if str(msg.get("role", "")).strip().lower() != wanted:
            continue
        content = msg.get("content", "")
        if isinstance(content, str):
            return content.strip()
        return str(content or "").strip()
    return ""


def _train_jsonl_fewshot_example_from_row(row: dict, *, line_no: int, path: Path, task: str) -> Optional[dict]:
    row_task = str(row.get("task", "") or "").strip().lower()
    if row_task and row_task != str(task or "").strip().lower():
        return None

    messages = row.get("messages") or []
    if not isinstance(messages, list):
        return None

    user_content = _last_message_content(messages, "user")
    answer = _last_message_content(messages, "assistant")
    if not user_content or not answer:
        return None

    return {
        "question": str(row.get("question_id") or row.get("id") or f"line:{line_no}"),
        "document": "",
        "answers": [],
        "answer": answer,
        "user_content": user_content,
        "signature": ("train_jsonl", str(path), str(row.get("id") or line_no)),
    }


def _resolve_eval_runtime_path(args) -> str:
    mode = str(getattr(args, "inference_mode", "speed") or "speed").strip().lower()
    engine = str(getattr(args, "inference_engine", "hf") or "hf").strip().lower()
    if mode not in {"speed", "vanilla"}:
        raise ValueError(f"unsupported --inference_mode={mode!r}; use speed or vanilla")
    if engine not in {"hf", "vllm"}:
        raise ValueError(f"unsupported --inference_engine={engine!r}; use hf or vllm")
    args.inference_mode = mode
    args.inference_engine = engine
    if engine == "vllm":
        return f"vllm_{mode}"
    return mode


def _build_train_jsonl_fewshot_examples(args, task: str) -> List[dict]:
    num_fewshot = int(getattr(args, "num_fewshot", 0) or 0)
    if num_fewshot <= 0:
        return []

    path_str = str(getattr(args, "fewshot_file", "") or "").strip()
    if not path_str:
        print("[eval][fewshot][warn] fewshot_source=train_jsonl but --fewshot_file is empty; running zero-shot.")
        return []

    path = Path(path_str).expanduser()
    if not path.exists():
        print(f"[eval][fewshot][warn] fewshot_source=train_jsonl but file not found: {path}; running zero-shot.")
        return []

    rng = random.Random(int(getattr(args, "fewshot_seed", 1234)))
    keep = num_fewshot + 8
    sample: List[dict] = []
    seen = 0
    skipped = 0
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, 1):
            raw = line.strip()
            if not raw:
                continue
            try:
                row = json.loads(raw)
            except Exception:
                skipped += 1
                continue

            ex = _train_jsonl_fewshot_example_from_row(row, line_no=line_no, path=path, task=task)
            if ex is None:
                skipped += 1
                continue

            seen += 1
            if len(sample) < keep:
                sample.append(ex)
                continue
            idx = rng.randrange(seen)
            if idx < keep:
                sample[idx] = ex

    if not sample:
        print(
            f"[eval][fewshot][warn] no usable train-jsonl fewshot examples found in {path} "
            f"(skipped={skipped}); running zero-shot."
        )
        return []

    print(
        f"[eval][fewshot] source=train_jsonl file={path} requested={num_fewshot} pool={len(sample)} "
        f"seen={seen} skipped={skipped} seed={int(getattr(args, 'fewshot_seed', 1234))}"
    )
    return sample


def _parse_split_list(raw: str) -> list[str]:
    splits = [part.strip() for part in re.split(r"[\s,]+", str(raw or "")) if part.strip()]
    return splits or ["high_part00", "high_part01", "high_part02"]


def _ensure_math_fewshot_boxed(answer: str, expected: str) -> str:
    answer = str(answer or "").strip()
    expected = str(expected or "").strip()
    if extract_boxed_only(answer):
        return answer
    if answer and expected:
        return f"{answer}\n\nThe final answer is \\boxed{{{expected}}}."
    if expected:
        return f"The final answer is \\boxed{{{expected}}}."
    return answer


def _mathbench_option_text(question: str, label: str) -> str:
    wanted = str(label or "").strip().upper()
    if not wanted:
        return ""
    for line in str(question or "").splitlines():
        match = re.match(r"^\s*([A-Z])\.\s*(.*?)\s*$", line)
        if match and match.group(1).upper() == wanted:
            return match.group(2).strip()
    return ""


def _normalize_mathbench_fewshot_answer(question: str, answers: List[str]) -> str:
    if not answers:
        return ""
    primary = str(answers[0] or "").strip()
    if not primary:
        return ""
    boxed_content = extract_boxed_only(primary) or primary
    boxed_content = re.sub(r"\s+", " ", str(boxed_content or "").strip())
    if not boxed_content:
        return ""

    if re.fullmatch(r"[A-Z]", boxed_content):
        option = _mathbench_option_text(question, boxed_content)
        if option:
            return (
                "Step 1. Identify the result requested by the problem.\n"
                f"Step 2. Compare it with the options; the matching choice is option {boxed_content}: {option}.\n\n"
                f"The final answer is \\boxed{{{boxed_content}}}."
            )
        return (
            "Step 1. Identify the result requested by the problem.\n"
            f"Step 2. Compare it with the options; the matching choice is option {boxed_content}.\n\n"
            f"The final answer is \\boxed{{{boxed_content}}}."
        )

    return (
        "Step 1. Work through the computation requested by the problem.\n"
        f"Step 2. The resulting value is {boxed_content}.\n\n"
        f"The final answer is \\boxed{{{boxed_content}}}."
    )


def _hf_dataset_viewer_json(endpoint: str, params: dict, timeout_s: int = 30) -> dict:
    clean_params = {k: v for k, v in params.items() if v not in {None, ""}}
    url = f"https://datasets-server.huggingface.co/{endpoint}?{urllib.parse.urlencode(clean_params)}"
    with urllib.request.urlopen(url, timeout=timeout_s) as resp:
        return json.load(resp)


def _hf_dataset_viewer_split_sizes(dataset_name: str, config: str) -> dict[str, int]:
    data = _hf_dataset_viewer_json("size", {"dataset": dataset_name, "config": config})
    splits = ((data.get("size") or {}).get("splits") or [])
    out: dict[str, int] = {}
    for split_info in splits:
        split_name = str(split_info.get("split") or "").strip()
        if not split_name:
            continue
        try:
            out[split_name] = int(split_info.get("num_rows") or 0)
        except Exception:
            out[split_name] = 0
    return out


def _hf_dataset_viewer_rows(dataset_name: str, config: str, split: str, offset: int, length: int) -> list[dict]:
    data = _hf_dataset_viewer_json(
        "rows",
        {
            "dataset": dataset_name,
            "config": config,
            "split": split,
            "offset": max(0, int(offset)),
            "length": max(1, int(length)),
        },
    )
    out: list[dict] = []
    for item in data.get("rows") or []:
        row = item.get("row") or {}
        if isinstance(row, dict):
            out.append(row)
    return out


def _build_nemotron_math_fewshot_examples(args, task: str) -> List[dict]:
    num_fewshot = int(getattr(args, "num_fewshot", 0) or 0)
    if num_fewshot <= 0:
        return []

    rng = random.Random(int(getattr(args, "fewshot_seed", 1234)))
    keep = num_fewshot + 8
    sample: List[dict] = []
    seen = 0
    skipped = 0
    dataset_name = str(getattr(args, "nemotron_math_dataset", "nvidia/Nemotron-Math-v2") or "nvidia/Nemotron-Math-v2")
    config = str(getattr(args, "nemotron_math_config", "default") or "default")
    splits = _parse_split_list(getattr(args, "nemotron_math_splits", "high_part00 high_part01 high_part02"))
    try:
        split_sizes = _hf_dataset_viewer_split_sizes(dataset_name, config)
    except Exception as exc:
        print(
            f"[eval][fewshot][warn] failed to query Nemotron-Math split sizes via HF dataset viewer: "
            f"{type(exc).__name__}: {exc}; running zero-shot."
        )
        return []

    per_split_keep = max(1, (keep + max(1, len(splits)) - 1) // max(1, len(splits)) + 2)

    for split_idx, split in enumerate(splits):
        total_rows = int(split_sizes.get(split, 0) or 0)
        if total_rows <= 0:
            print(f"[eval][fewshot][warn] Nemotron-Math split={split} has no known rows; skipping.")
            continue

        split_seen = 0
        batch_attempts = 0
        while split_seen < per_split_keep and batch_attempts < 2:
            batch_attempts += 1
            max_offset = max(0, total_rows - per_split_keep)
            offset = rng.randrange(max_offset + 1) if max_offset > 0 else 0
            try:
                batch = _hf_dataset_viewer_rows(dataset_name, config, split, offset, per_split_keep)
            except Exception as exc:
                skipped += per_split_keep
                print(
                    f"[eval][fewshot][warn] failed to fetch Nemotron-Math split={split} rows via HF dataset viewer: "
                    f"{type(exc).__name__}: {exc}"
                )
                continue
            for row_offset, ex in enumerate(batch):
                if split_seen >= per_split_keep:
                    break
                question = _question_text(ex.get("problem") or ex.get("question"))
                messages = ex.get("messages")
                answer = _last_message_content(messages, "assistant") if isinstance(messages, list) else ""
                answer = _ensure_math_fewshot_boxed(answer, str(ex.get("expected_answer") or ""))
                if not question or not answer:
                    skipped += 1
                    continue

                seen += 1
                split_seen += 1
                ex_id = str(ex.get("uuid") or f"{split}:{int(offset) + int(row_offset)}")
                row = {
                    "question": question,
                    "document": "",
                    "answers": [],
                    "answer": answer,
                    "signature": ("nemotron_math_v2", split, ex_id),
                }
                sample.append(row)

    rng.shuffle(sample)
    sample = sample[:keep]

    if not sample:
        print(
            f"[eval][fewshot][warn] no usable Nemotron-Math fewshot examples found "
            f"dataset={dataset_name} splits={','.join(splits)} skipped={skipped}; running zero-shot."
        )
        return []

    print(
        f"[eval][fewshot] source=nemotron_math dataset={dataset_name} splits={','.join(splits)} "
        f"requested={num_fewshot} pool={len(sample)} seen={seen} skipped={skipped} "
        f"seed={int(getattr(args, 'fewshot_seed', 1234))} viewer_api=1"
    )
    return sample


def _build_downstream_fewshot_examples(dataset: str, args, tokenizer, task: str) -> List[dict]:
    if str(dataset or "").strip().lower() == "sniah":
        return []
    num_fewshot = int(getattr(args, "num_fewshot", 0) or 0)
    if num_fewshot <= 0:
        return []

    fewshot_source = str(getattr(args, "fewshot_source", "dataset") or "dataset").strip().lower()
    if fewshot_source in {"nemotron", "nemotron_math", "nemotron_math_v2"}:
        return _build_nemotron_math_fewshot_examples(args, task)
    if fewshot_source in {"train", "train_jsonl", "prepared_jsonl"}:
        return _build_train_jsonl_fewshot_examples(args, task)

    original_split = args.split
    requested_split = str(getattr(args, "fewshot_split", "train") or "train").strip() or "train"
    fallback_splits = [requested_split]
    if requested_split != "train":
        fallback_splits.append("train")

    same_split_fallback = [original_split] if original_split not in fallback_splits else []
    collected: List[tuple[str, str, List[str]]] = []
    used_split = ""

    for candidate_split in fallback_splits + same_split_fallback:
        if not candidate_split:
            continue
        try:
            args.split = candidate_split
            source_iter, _, _ = _build_downstream_data_iter(dataset, args, tokenizer)
            collected = _reservoir_sample_examples(
                source_iter,
                num_fewshot + 8,
                seed=int(getattr(args, "fewshot_seed", 1234)),
            )
            if collected:
                used_split = candidate_split
                break
        except Exception as exc:
            print(
                f"[eval][fewshot][warn] failed to build fewshot pool for split={candidate_split}: "
                f"{type(exc).__name__}: {exc}"
            )
        finally:
            args.split = original_split

    args.split = original_split
    if not collected:
        print(f"[eval][fewshot][warn] no fewshot examples found for dataset={dataset}; running zero-shot.")
        return []

    answer_overrides = _load_fewshot_answer_overrides(getattr(args, "fewshot_answer_file", ""), dataset)
    examples: List[dict] = []
    applied_overrides = 0
    mathbench_template_answers = 0
    for item in collected:
        question, document, answers, _metadata = _unpack_eval_sample(item)
        answer = answer_overrides.get(_fewshot_override_key(dataset, question), "")
        if not answer:
            answer = answer_overrides.get(_fewshot_override_key(dataset, "*"), "")
        if answer:
            primary = str(answers[0] if answers else "").strip()
            boxed_primary = extract_boxed_only(primary) or primary
            boxed_primary = re.sub(r"\s+", " ", str(boxed_primary or "").strip())
            if "{answer}" in answer:
                answer = answer.format(answer=boxed_primary)
            applied_overrides += 1
        elif str(dataset or "").strip().lower() == "mathbench":
            answer = _normalize_mathbench_fewshot_answer(question, answers)
            if answer:
                mathbench_template_answers += 1
        else:
            answer = _normalize_eval_answer_for_fewshot(task, answers)
        if not answer:
            continue
        examples.append(
            {
                "question": str(question or "").strip(),
                "document": str(document or "").strip(),
                "answers": list(answers or []),
                "answer": answer,
                "signature": _fewshot_signature(question, document, answers),
            }
        )
        if len(examples) >= num_fewshot + 8:
            break

    print(
        f"[eval][fewshot] source={fewshot_source} dataset={dataset} requested={num_fewshot} "
        f"pool={len(examples)} split={used_split or '<none>'} "
        f"seed={int(getattr(args, 'fewshot_seed', 1234))} "
        f"answer_overrides_applied={applied_overrides} mathbench_template_answers={mathbench_template_answers}"
    )
    return examples


def _select_fewshot_examples(pool: List[dict], question: str, document: str, answers: List[str], num_fewshot: int) -> List[dict]:
    if num_fewshot <= 0 or not pool:
        return []
    current_sig = _fewshot_signature(question, document, answers)
    selected: List[dict] = []
    for ex in pool:
        if ex.get("signature") == current_sig:
            continue
        selected.append(
            {
                "question": ex.get("question", ""),
                "document": ex.get("document", ""),
                "answer": ex.get("answer", ""),
                "user_content": ex.get("user_content", ""),
            }
        )
        if len(selected) >= num_fewshot:
            break
    return selected


def _fixed_fewshot_signatures(pool: List[dict], num_fewshot: int) -> set[tuple[str, str, str]]:
    if num_fewshot <= 0 or not pool:
        return set()
    out: set[tuple[str, str, str]] = set()
    for ex in pool:
        sig = ex.get("signature")
        if isinstance(sig, tuple) and len(sig) == 3:
            out.add(sig)
        if len(out) >= num_fewshot:
            break
    return out


_SPEED_MOD_LOGGED = False
_SPEED_INPUT_LOGGED = False


def _normalize_speed_upper_targets(raw) -> str:
    aliases = {
        "": "",
        "none": "",
        "off": "",
        "all": "all",
        "bos": "bos",
        "beginning": "bos",
        "system": "system",
        "sys": "system",
        "user": "user",
        "usr": "user",
        "prompt": "user",
        "assistant": "assistant",
        "assisatnt": "assistant",
        "ast": "assistant",
        "answer": "assistant",
    }
    raw_text = str(raw or "bos,assistant").lower()
    items = re.split(r"[,;|+\s]+", raw_text)
    selected: set[str] = set()
    for item in items:
        key = item.strip()
        if not key:
            continue
        mapped = aliases.get(key)
        if mapped is None:
            raise ValueError(f"Unknown SPEED upper target: {item}")
        if mapped == "all":
            selected.update({"bos", "system", "user", "assistant"})
        elif mapped:
            selected.add(mapped)
    if not selected:
        selected.update({"bos", "assistant"})
    return ",".join(name for name in ("bos", "system", "user", "assistant") if name in selected)


def _inject_context_into_last_user(messages, context: str):
    copied = [dict(msg) for msg in messages]
    context = str(context or "")
    if not context:
        return copied
    for idx in range(len(copied) - 1, -1, -1):
        if copied[idx].get("role") == "user":
            copied[idx]["content"] = f"Context: {context}\n{copied[idx].get('content', '')}"
            return copied
    return copied


def _load_best_speed_module(best_dir: Path):
    speed_path = best_dir / "speed_inference.py"
    if not speed_path.is_file():
        return None
    mod_name = f"_speed_inference_best_{abs(hash(str(speed_path)))}"
    spec = importlib.util.spec_from_file_location(mod_name, str(speed_path))
    if spec is None or spec.loader is None:
        return None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _structured_speed_generate_default(
    model,
    tokenizer,
    *,
    runtime_flag_name: str,
    prompt_template_mode: str = DEFAULT_PROMPT_TEMPLATE_MODE,
    system: str,
    document: str,
    question: str,
    task: str,
    device: str,
    max_new_tokens: int,
    min_length: int,
    temperature: float,
    top_p: float,
    top_k: Optional[int],
    do_sample: bool,
    prefill_layers: int,
    prefill_attn: str,
    no_upper_attn: bool,
    speed_upper_targets: str = "bos,assistant",
    lower_upper_position: str = "compact",
    use_context_mode: bool = False,
    fewshot_examples=None,
    fewshot_format: str = "multi_turn",
    log_cuda_mem: bool = False,
    log_cuda_tag: Optional[str] = None,
    stop_sequences=None,
    answer_extract: str = "none",
    assistant_prefix: Optional[str] = None,
) -> str:
    def _log_mem(tag: str) -> None:
        if not log_cuda_mem or not torch.cuda.is_available():
            return
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        alloc = torch.cuda.memory_allocated() / (1024 ** 3)
        reserved = torch.cuda.memory_reserved() / (1024 ** 3)
        max_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
        max_reserved = torch.cuda.max_memory_reserved() / (1024 ** 3)
        prefix = "[mem]"
        if log_cuda_tag:
            prefix = f"{prefix}[{log_cuda_tag}]"
        print(
            f"{prefix} {tag} | alloc={alloc:.2f}GiB reserved={reserved:.2f}GiB "
            f"max_alloc={max_alloc:.2f}GiB max_reserved={max_reserved:.2f}GiB"
        )

    if log_cuda_mem and torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
    _log_mem("start")
    context_text = str(document or "") if bool(use_context_mode) and str(document or "").strip() else ""
    message_document = "" if context_text else document
    msgs = build_eval_messages(
        prompt_template_mode,
        system,
        message_document,
        question,
        include_query=True,
        task=task,
        fewshot_examples=fewshot_examples,
        fewshot_format=fewshot_format,
    )
    prompt_msgs_for_len = _inject_context_into_last_user(msgs, context_text) if context_text else msgs
    prompt_ids = tokens_for_generation(
        tokenizer,
        prompt_msgs_for_len,
        device,
        assistant_prefix=assistant_prefix,
    )
    attn = torch.ones_like(prompt_ids, device=prompt_ids.device)
    stopping_criteria = _build_eval_stopping_criteria(
        tokenizer,
        prompt_ids,
        stop_sequences,
        task=task,
        answer_extract=answer_extract,
    )
    with torch.no_grad():
        generate_kwargs = dict(
            input_ids=prompt_ids,
            attention_mask=attn,
            prompt_messages=msgs,
            context=context_text or None,
            prompt_add_generation_prompt=assistant_prefix is None,
            assistant_prefix=assistant_prefix,
            speed_upper_targets=_normalize_speed_upper_targets(speed_upper_targets),
            lower_upper_position=lower_upper_position,
            do_sample=bool(do_sample),
            temperature=(float(temperature) if do_sample else None),
            top_p=(float(top_p) if do_sample else None),
            top_k=(int(top_k) if (do_sample and top_k is not None and int(top_k) > 0) else None),
            max_new_tokens=int(max_new_tokens),
            min_length=int(min_length),
            eos_token_id=_resolve_eval_eos_token_ids(tokenizer, model),
            pad_token_id=tokenizer.pad_token_id,
            stopping_criteria=stopping_criteria,
        )
        generate_kwargs[str(runtime_flag_name)] = True
        out = model.generate(**generate_kwargs)
    _log_mem("decode_end")
    gen_tokens = out[0][prompt_ids.size(1):]
    text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
    return _postprocess_eval_text(text, stop_sequences=stop_sequences, task=task, answer_extract=answer_extract)


def speed_generate_default(
    model,
    tokenizer,
    *,
    K: Optional[int] = None,
    prefill_mode: str = "lower",
    prompt_template_mode: str = DEFAULT_PROMPT_TEMPLATE_MODE,
    system: str,
    document: str,
    question: str,
    task: str,
    device: str,
    max_new_tokens: int,
    min_length: int,
    temperature: float,
    top_p: float,
    top_k: Optional[int],
    do_sample: bool,
    prefill_layers: int,
    prefill_attn: str,
    no_upper_attn: bool,
    speed_upper_targets: str = "bos,assistant",
    lower_upper_position: str = "compact",
    use_context_mode: bool = False,
    speed_prefill: bool = False,
    stopping_criteria=None,
    input_ids=None,
    fewshot_examples=None,
    fewshot_format: str = "multi_turn",
    log_cuda_mem: bool = False,
    log_cuda_tag: Optional[str] = None,
    stop_sequences=None,
    answer_extract: str = "none",
    assistant_prefix: Optional[str] = None,
) -> str:
    del prefill_mode, speed_prefill, stopping_criteria, input_ids
    if K is not None:
        prefill_layers = int(K)
    return _structured_speed_generate_default(
        model,
        tokenizer,
        runtime_flag_name="speed_generate",
        prompt_template_mode=prompt_template_mode,
        system=system,
        document=document,
        question=question,
        task=task,
        device=device,
        max_new_tokens=max_new_tokens,
        min_length=min_length,
        temperature=temperature,
        top_p=top_p,
        top_k=top_k,
        do_sample=do_sample,
        prefill_layers=prefill_layers,
        prefill_attn=prefill_attn,
        no_upper_attn=no_upper_attn,
        speed_upper_targets=speed_upper_targets,
        lower_upper_position=lower_upper_position,
        use_context_mode=use_context_mode,
        fewshot_examples=fewshot_examples,
        fewshot_format=fewshot_format,
        log_cuda_mem=log_cuda_mem,
        log_cuda_tag=log_cuda_tag,
        stop_sequences=stop_sequences,
        answer_extract=answer_extract,
        assistant_prefix=assistant_prefix,
    )

def _load_and_merge_single_adapter(base_model, adapter_dir: Path, *, label: str):
    from peft import PeftModel

    peft = PeftModel.from_pretrained(base_model, str(adapter_dir))
    try:
        merged = peft.merge_and_unload()
    except Exception as e:
        raise RuntimeError(
            f"Loaded {label} adapter at {adapter_dir}, but merge_and_unload failed: {e}"
        ) from e
    print(f"[LoRA] loaded+merged {label} adapter from {adapter_dir}")
    return merged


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


def _maybe_resize_model_vocab(model, target_vocab_size: int, *, label: str) -> bool:
    if target_vocab_size <= 0:
        return False
    try:
        emb = model.get_input_embeddings()
        current_vocab_size = int(emb.weight.shape[0])
    except Exception:
        return False
    if current_vocab_size >= target_vocab_size:
        return False
    try:
        model.resize_token_embeddings(int(target_vocab_size))
    except Exception as exc:
        raise RuntimeError(
            f"[eval] failed to resize model embeddings for {label}: "
            f"{current_vocab_size} -> {target_vocab_size}: {exc}"
        ) from exc
    print(f"[eval][info] resized model embeddings for {label}: {current_vocab_size} -> {target_vocab_size}")
    return True


def _model_has_lora(model) -> bool:
    try:
        from peft import PeftModel
        if isinstance(model, PeftModel):
            return True
    except Exception:
        pass
    try:
        from peft.tuners.lora.layer import LoraLayer
        for mod in model.modules():
            if isinstance(mod, LoraLayer):
                return True
    except Exception:
        pass
    # Fallback heuristic: names containing "lora_"
    try:
        for name, _ in model.named_modules():
            if "lora_" in name:
                return True
    except Exception:
        pass
    return False


def _is_empty_lora_adapter(adapter_dir: Path) -> bool:
    st = adapter_dir / "adapter_model.safetensors"
    if st.is_file():
        try:
            from safetensors import safe_open
            with safe_open(str(st), framework="pt") as f:
                keys = list(f.keys())
                if not keys:
                    return True
                for k in keys:
                    t = f.get_tensor(k)
                    if hasattr(t, "numel") and t.numel() > 0:
                        return False
                return True
        except Exception:
            return False
    binp = adapter_dir / "adapter_model.bin"
    if binp.is_file():
        try:
            import torch
            sd = torch.load(str(binp), map_location="cpu")
            if not sd:
                return True
            for v in sd.values():
                if hasattr(v, "numel") and v.numel() > 0:
                    return False
            return True
        except Exception:
            return False
    return False


def _resolve_gate_path(args, best_dir: Path) -> Optional[Path]:
    raw = str(getattr(args, "structured_gate_path", "") or "").strip()
    if raw:
        p = Path(raw)
        if not p.is_absolute():
            p = best_dir / raw
        return p
    cand = best_dir / "structured_gates.pt"
    if cand.is_file():
        return cand
    return None


def _apply_structured_pruning_preload(model, args, best_dir: Path) -> dict:
    report: dict = {}
    keep_layers = int(getattr(args, "prune_keep_layers", 0) or 0)
    if keep_layers > 0:
        depth = apply_depth_pruning(
            model,
            keep_layers=keep_layers,
            strategy=str(getattr(args, "prune_keep_strategy", "lower") or "lower"),
        )
        report["depth"] = depth
    return report


def _apply_structured_pruning_runtime(model, args, best_dir: Path) -> dict:
    report: dict = {}
    method = str(getattr(args, "prune_method", "none") or "none").strip().lower()
    if method in {"cofi_gate", "learned_gate"}:
        gate_path = _resolve_gate_path(args, best_dir)
        if gate_path is None or (not gate_path.is_file()):
            raise RuntimeError(f"prune_method={method} requires a valid gate file (got: {gate_path}).")
        gate_info = apply_learned_gates(
            model,
            gate_path=gate_path,
            threshold=float(getattr(args, "structured_gate_threshold", 0.5) or 0.5),
            hard=bool(getattr(args, "structured_gate_hard", True)),
            attn_only=bool(getattr(args, "structured_gate_attn_only", False)),
            mlp_only=bool(getattr(args, "structured_gate_mlp_only", False)),
        )
        report["gates"] = gate_info
        if bool(getattr(args, "structured_gate_auto_no_upper_attn", True)):
            try:
                gate_blob = load_structured_gates(gate_path)
                attn_keep = gate_blob.get("attn_keep_mask")
                if not isinstance(attn_keep, torch.Tensor):
                    attn_probs = gate_blob.get("attn_probs")
                    if isinstance(attn_probs, torch.Tensor):
                        th = float(getattr(args, "structured_gate_threshold", 0.5) or 0.5)
                        attn_keep = (attn_probs >= th).to(torch.int64)
                if isinstance(attn_keep, torch.Tensor):
                    drop_start = contiguous_upper_attn_drop_start(attn_keep)
                    if drop_start is not None and str(getattr(args, "prefill_mode", "lower")) == "lower":
                        args.prefill_layers = int(drop_start)
                        args.no_upper_attn = True
                        report["auto_no_upper_attn_from_gates"] = int(drop_start)
            except Exception:
                pass
    return report


def load_model_and_tokenizer(args):
    global _SPEED_MOD_LOGGED
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.dtype == "fp32":
        dtype = torch.float32
    elif args.dtype == "bf16":
        dtype = torch.bfloat16
    elif args.dtype == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.bfloat16 if (device == "cuda" and torch.cuda.is_bf16_supported()) else (
            torch.float16 if device == "cuda" else torch.float32
        )

    best_dir = resolve_best_dir_path(args)
    if getattr(args, "tokenizer_name", ""):
        tok_src = args.tokenizer_name
    else:
        tok_src = str(best_dir) if (best_dir / "tokenizer.json").is_file() else args.model_name
    tokenizer = AutoTokenizer.from_pretrained(
        tok_src,
        use_fast=True,
        **_tokenizer_kwargs(AutoTokenizer.from_pretrained),
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    # Qwen3 thinking toggle (safe no-op for other tokenizers)
    thinking_mode = str(getattr(args, "enable_thinking", "auto") or "auto").lower()
    enable_thinking = None
    if thinking_mode in ("true", "false"):
        enable_thinking = (thinking_mode == "true")
        if hasattr(tokenizer, "enable_thinking"):
            try:
                tokenizer.enable_thinking(enable_thinking)
            except Exception:
                try:
                    tokenizer.enable_thinking = enable_thinking
                except Exception:
                    pass
        elif hasattr(tokenizer, "set_enable_thinking"):
            try:
                tokenizer.set_enable_thinking(enable_thinking)
            except Exception:
                pass
    # Allow downstream template helpers to override per-call when supported.
    try:
        setattr(tokenizer, "_force_enable_thinking", enable_thinking)
    except Exception:
        pass

    use_backbone = bool(getattr(args, "backbone", False))
    runtime_path = str(getattr(args, "eval_runtime_path", "speed") or "speed").strip().lower()
    backbone_ref = None
    if getattr(args, "backbone_dir", None):
        backbone_ref = args.backbone_dir
    else:
        backbone_ref = read_backbone_ref(best_dir) or _read_adapter_backbone_ref(best_dir)
    base_path = best_dir / "base"
    has_best_full_ckpt = _has_full_model_checkpoint(best_dir)
    base_load_reason = ""
    if not use_backbone and has_best_full_ckpt:
        # no-LoRA full fine-tune checkpoints are saved directly under best_dir.
        # Prefer this over backbone_ref to avoid accidentally evaluating the raw backbone.
        base_load_src = str(best_dir)
        base_load_reason = "best_dir_full_checkpoint"
    elif backbone_ref:
        base_load_src = backbone_ref
        base_load_reason = "backbone_ref"
    elif base_path.exists() and any(base_path.iterdir()):
        base_load_src = str(base_path)
        base_load_reason = "best_dir_base_dir"
    else:
        base_load_src = args.model_name
        base_load_reason = "model_name_arg"
    print(f"[eval] model_load_src={base_load_src} | reason={base_load_reason}")

    checkpoint_repo_path = best_dir
    if not _repo_has_pretrained_weights(checkpoint_repo_path):
        try:
            base_load_path = Path(base_load_src)
        except Exception:
            base_load_path = None
        if base_load_path is not None and base_load_path.exists() and _repo_has_pretrained_weights(base_load_path):
            checkpoint_repo_path = base_load_path

    checkpoint_vocab_size = 0
    alignment_report = None
    try:
        checkpoint_vocab_size = int(_infer_checkpoint_vocab_size(checkpoint_repo_path) or 0)
    except Exception:
        checkpoint_vocab_size = 0
    try:
        checkpoint_vocab_size = max(checkpoint_vocab_size, int(_infer_adapter_vocab_size(best_dir) or 0))
    except Exception:
        pass
    try:
        base_checkpoint_vocab_size = int(_infer_load_source_vocab_size(base_load_src) or 0)
    except Exception:
        base_checkpoint_vocab_size = 0
    if checkpoint_vocab_size > 0:
        try:
            tokenizer_vocab_size = int(len(tokenizer))
        except Exception:
            tokenizer_vocab_size = 0
        if tokenizer_vocab_size > 0 and checkpoint_vocab_size > tokenizer_vocab_size:
            alignment_report = _align_tokenizer_with_checkpoint_vocab(
                tokenizer,
                checkpoint_repo_path,
                checkpoint_vocab_size,
            )
            _log_tokenizer_checkpoint_alignment("[eval]", alignment_report)

    num_specials = int(getattr(args, "num_specials", 0) or 0)
    config = None
    try:
        config = AutoConfig.from_pretrained(base_load_src)
        if checkpoint_vocab_size > 0:
            try:
                config_vocab_size = int(getattr(config, "vocab_size", 0) or 0)
            except Exception:
                config_vocab_size = 0
            if checkpoint_vocab_size != config_vocab_size:
                _log_config_checkpoint_vocab_alignment(
                    "[eval]",
                    config_vocab_size=config_vocab_size,
                    checkpoint_vocab_size=checkpoint_vocab_size,
                    tokenizer_vocab_size=int(len(tokenizer)),
                    alignment_report=alignment_report,
                )
            target_vocab_size = max(config_vocab_size, base_checkpoint_vocab_size or 0)
            if target_vocab_size <= 0:
                target_vocab_size = max(config_vocab_size, checkpoint_vocab_size)
            if target_vocab_size > 0 and target_vocab_size != config_vocab_size:
                print(
                    f"[eval][info] using load-time vocab_size={target_vocab_size} "
                    f"(config={config_vocab_size}, base_weights={base_checkpoint_vocab_size or 0}, checkpoint={checkpoint_vocab_size})."
                )
                config.vocab_size = int(target_vocab_size)
        config.speed_num_specials = int(num_specials)
    except Exception:
        config = None
    config_kwargs = {"config": config} if config is not None else {}

    device_map = None
    max_memory = None
    if getattr(args, "hf_device_map", ""):
        device_map = str(getattr(args, "hf_device_map"))
    if getattr(args, "hf_max_memory", ""):
        try:
            max_memory = _parse_max_memory_spec(str(getattr(args, "hf_max_memory")))
        except Exception as exc:
            print(f"[eval][warn] failed to parse --hf_max_memory '{args.hf_max_memory}': {exc}")
            max_memory = None
    load_kwargs = {}
    if device_map:
        load_kwargs["device_map"] = device_map
        load_kwargs["low_cpu_mem_usage"] = True
        if max_memory:
            load_kwargs["max_memory"] = max_memory
    model_family = infer_model_family(args.model_name, args.modeling_family)
    if str(getattr(args, "modeling_family", "auto") or "auto").strip().lower() == "auto" and config is not None:
        cfg_family = getattr(config, "speed_modeling_family", None)
        cfg_model_type = str(getattr(config, "model_type", "") or "").lower()
        text_cfg = getattr(config, "text_config", None)
        text_model_type = str(getattr(text_cfg, "model_type", "") or "").lower()
        if isinstance(cfg_family, str) and cfg_family.strip():
            model_family = cfg_family.strip().lower()
        elif cfg_model_type == "mistral3":
            model_family = "mistral3"
        elif text_model_type == "ministral3":
            model_family = "ministral3"
    custom_mod = None
    resolved_speed_modeling_path = resolve_speed_modeling_path(
        getattr(args, "speed_modeling_path", ""),
        model_family,
        base_dir=Path(__file__).resolve().parent,
    )
    custom_modeling_enabled = (
        (not use_backbone)
        and runtime_path != "vanilla"
        and bool(str(resolved_speed_modeling_path or "").strip())
    )
    if (not use_backbone) and runtime_path == "vanilla":
        print("[eval] inference_mode=vanilla -> using stock HF AutoModelForCausalLM (SPEED custom modeling disabled).")
    if custom_modeling_enabled:
        try:
            custom_mod = load_custom_modeling(resolved_speed_modeling_path, model_family=model_family)
        except Exception:
            custom_mod = None

    base = None
    if custom_mod is not None:
        try:
            if model_family == "qwen3":
                base = custom_mod.Qwen3ForCausalLM.from_pretrained(
                    base_load_src,
                    **_dtype_kwargs(custom_mod.Qwen3ForCausalLM.from_pretrained, dtype),
                    **config_kwargs,
                    **load_kwargs,
                )
            elif model_family == "mistral":
                base = custom_mod.MistralForCausalLM.from_pretrained(
                    base_load_src,
                    **_dtype_kwargs(custom_mod.MistralForCausalLM.from_pretrained, dtype),
                    **config_kwargs,
                    **load_kwargs,
                )
            elif model_family == "ministral3":
                base = custom_mod.Ministral3ForCausalLM.from_pretrained(
                    base_load_src,
                    **_dtype_kwargs(custom_mod.Ministral3ForCausalLM.from_pretrained, dtype),
                    **config_kwargs,
                    **load_kwargs,
                )
            elif model_family == "mistral3":
                base = custom_mod.Mistral3ForConditionalGeneration.from_pretrained(
                    base_load_src,
                    **_dtype_kwargs(custom_mod.Mistral3ForConditionalGeneration.from_pretrained, dtype),
                    **config_kwargs,
                    **load_kwargs,
                )
            else:
                base = custom_mod.LlamaForCausalLM.from_pretrained(
                    base_load_src,
                    **_dtype_kwargs(custom_mod.LlamaForCausalLM.from_pretrained, dtype),
                    **config_kwargs,
                    **load_kwargs,
                )
        except Exception:
            base = None
    if base is None:
        base = AutoModelForCausalLM.from_pretrained(
            base_load_src,
            trust_remote_code=False,
            **_dtype_kwargs(AutoModelForCausalLM.from_pretrained, dtype),
            **config_kwargs,
            **load_kwargs,
        )

    ensure_mistral_special_token(tokenizer, base)
    _maybe_resize_model_vocab(base, checkpoint_vocab_size, label="checkpoint/adapter vocab alignment")
    load_embedding_layer(base, best_dir)

    model = base
    if not use_backbone:
        lora_path = best_dir / "lora"
        lora_adapter_path = best_dir / "lora_adapter"
        root_adapter_has_files = _has_peft_adapter(best_dir)
        if lora_path.exists() and any(lora_path.iterdir()):
            num_lora = int(getattr(args, "number_of_lora", 1) or 1)
            # Always merge LoRA for eval (independent of bash flags).
            force_merge_lora = True
            merge_prefill_lora = True
            if num_lora == 2:
                gen_dir = lora_path / "gen"
                prefill_dir = lora_path / "prefill"
                if gen_dir.is_dir() and prefill_dir.is_dir():
                    try:
                        from peft import PeftModel
                        gen_empty = _is_empty_lora_adapter(gen_dir)
                        prefill_empty = _is_empty_lora_adapter(prefill_dir)

                        if gen_empty and prefill_empty:
                            print("[LoRA] gen+prefill adapters are empty; skipping LoRA merge.")
                            model = base
                        else:
                            merged_base = base
                            if not gen_empty:
                                peft_gen = PeftModel.from_pretrained(base, str(gen_dir), adapter_name="gen")
                                try:
                                    peft_gen.set_adapter("gen")
                                except Exception:
                                    pass
                                try:
                                    merged_base = peft_gen.merge_and_unload()
                                except Exception as e:
                                    if force_merge_lora:
                                        raise RuntimeError(
                                            f"[LoRA] merge_and_unload failed for gen adapter: {e}"
                                        ) from e
                                    raise
                            else:
                                print("[LoRA] gen adapter is empty; skipping gen merge.")

                            if prefill_empty:
                                print("[LoRA] prefill adapter is empty; skipping prefill merge.")
                                model = merged_base
                            else:
                                peft_prefill = PeftModel.from_pretrained(merged_base, str(prefill_dir), adapter_name="prefill")
                                if merge_prefill_lora:
                                    try:
                                        model = peft_prefill.merge_and_unload()
                                    except Exception as e:
                                        if force_merge_lora:
                                            raise RuntimeError(
                                                f"[LoRA] merge_and_unload failed for prefill adapter: {e}"
                                            ) from e
                                        model = peft_prefill
                                        setattr(model, "_prefill_adapter_only", True)
                                else:
                                    model = peft_prefill
                                    setattr(model, "_prefill_adapter_only", True)
                    except Exception as e:
                        raise RuntimeError(f"[LoRA] double_lora load/merge failed: {e}") from e
                else:
                    raise RuntimeError("[LoRA] number_of_lora=2 but gen/prefill adapters not found.")
            if model is base:
                try:
                    from peft import PeftModel
                    if _is_empty_lora_adapter(lora_path):
                        print("[LoRA] adapter is empty; skipping LoRA merge.")
                        model = base
                    else:
                        peft = PeftModel.from_pretrained(base, str(lora_path))
                        try:
                            model = peft.merge_and_unload()
                        except Exception as e:
                            if force_merge_lora:
                                raise RuntimeError(f"[LoRA] merge_and_unload failed for single adapter: {e}") from e
                            model = peft
                except Exception as e:
                    raise RuntimeError(f"[LoRA] single adapter load failed: {e}") from e
        elif lora_adapter_path.is_dir() and any(lora_adapter_path.iterdir()):
            model = _load_and_merge_single_adapter(base, lora_adapter_path, label="enc_dec lora_adapter")
        elif root_adapter_has_files and not has_best_full_ckpt:
            if _is_empty_lora_adapter(best_dir):
                print("[LoRA] root PEFT adapter is empty; skipping LoRA merge.")
            else:
                model = _load_and_merge_single_adapter(base, best_dir, label="root PEFT LoRA")
        elif root_adapter_has_files and has_best_full_ckpt:
            print("[LoRA][warn] root PEFT adapter found next to full checkpoint; skipping root adapter merge.")
        if _model_has_lora(model):
            raise RuntimeError("[LoRA] LoRA modules remain after merge; expected fully merged weights.")

    if num_specials > 0:
        if not load_speed_specials(model, best_dir):
            print("[Warn] Failed to load SPEED specials.")

    generation_eos_token_id = _resolve_eval_eos_token_ids(tokenizer, model)
    if generation_eos_token_id is not None:
        try:
            model.generation_config.eos_token_id = generation_eos_token_id
        except Exception:
            pass
        print(f"[eval] generation eos_token_id={generation_eos_token_id}")
    prune_report: dict = {}
    if device_map:
        model = model.eval()
        if str(getattr(args, "prune_method", "none")) != "none" or int(getattr(args, "prune_keep_layers", 0) or 0) > 0:
            print("[eval][warn] structured pruning skipped with hf_device_map.")
    else:
        prune_report = _apply_structured_pruning_preload(model, args, best_dir)
        model = model.to(device).eval()
        try:
            runtime_prune_report = _apply_structured_pruning_runtime(model, args, best_dir)
            if runtime_prune_report:
                prune_report.update(runtime_prune_report)
        except Exception as e:
            raise RuntimeError(f"Failed to apply structured pruning: {e}")
    impl = None
    requested_attn_impl = "eager" if bool(getattr(args, "force_eager", False)) else str(
        getattr(args, "attn_impl", "auto") or "auto"
    ).strip()
    if bool(getattr(args, "force_eager", False)):
        impl = "eager"
    else:
        attn_impl = str(getattr(args, "attn_impl", "auto") or "auto").strip()
        if attn_impl and attn_impl != "auto":
            impl = attn_impl
    flash_fallback_reason = None
    if impl == "flash_attention_2":
        flash_ok, flash_reason = _flash_attn_runtime_available()
        if not flash_ok:
            flash_fallback_reason = flash_reason
            print(f"[eval][warn] flash_attention_2 requested but unusable ({flash_reason}); falling back to sdpa.")
            impl = "sdpa"
    if impl:
        try:
            model.config._attn_implementation = impl
            if hasattr(model, "model") and hasattr(model.model, "config"):
                model.model.config._attn_implementation = impl
        except Exception:
            pass
    speed_mod = None
    if runtime_path != "vanilla":
        try:
            speed_mod = _load_best_speed_module(best_dir)
            if speed_mod is not None and hasattr(speed_mod, "_maybe_attach_speed_generate"):
                if not hasattr(model, "speed_generate"):
                    speed_mod._maybe_attach_speed_generate(model)
            if speed_mod is not None and not _SPEED_MOD_LOGGED:
                print(f"[eval] speed_inference from best_dir={best_dir}")
                _SPEED_MOD_LOGGED = True
        except Exception as e:
            if not _SPEED_MOD_LOGGED:
                print(f"[eval] speed_inference load failed: {type(e).__name__}: {e}")
                _SPEED_MOD_LOGGED = True
            speed_mod = None

    if runtime_path == "speed":
        attach_module = speed_mod if speed_mod is not None else default_speed_inference_module
        attach_fn_name = "_attach_speed_generate"
        attach_runtime = getattr(attach_module, attach_fn_name, None)
        if not callable(attach_runtime) and attach_module is not default_speed_inference_module:
            attach_runtime = getattr(default_speed_inference_module, attach_fn_name, None)
        if not callable(attach_runtime):
            raise RuntimeError(
                f"{getattr(args, 'inference_mode', 'speed')} inference requested, but {attach_fn_name} is unavailable."
            )
        attach_kwargs = dict(
            lower_k=int(getattr(args, "prefill_layers", 0) or 0),
            prefill_attn=str(getattr(args, "prefill_attn", "causal") or "causal"),
            speed_upper_targets=_normalize_speed_upper_targets(getattr(args, "speed_upper_targets", "bos,assistant")),
            lower_upper_position=str(getattr(args, "lower_upper_position", "compact") or "compact"),
            no_upper_attn=bool(getattr(args, "no_upper_attn", False)),
            see_past_assistant=bool(getattr(args, "speed_see_past_assistant", False)),
            replay_module=str(getattr(args, "replay_module", "none") or "none"),
            replay_per_layers=int(getattr(args, "replay_per_layers", -1) or -1),
        )
        attach_kwargs["seed_mode"] = "prefill_header"
        try:
            attach_params = inspect.signature(attach_runtime).parameters
        except Exception:
            attach_params = {}
        if attach_params:
            attach_kwargs = {
                key: value
                for key, value in attach_kwargs.items()
                if key in attach_params
            }
        attach_runtime(model, tokenizer, **attach_kwargs)
        # Older checkpoint-local speed_inference.py copies may accept the call but
        # fail to attach the structured generate hook internally. Fall back to the
        # current workspace implementation so notebook/debug flows remain usable.
        if not bool(getattr(model, "_structured_speed_generate_attached", False)):
            fallback_attach = getattr(default_speed_inference_module, attach_fn_name, None)
            if callable(fallback_attach) and fallback_attach is not attach_runtime:
                try:
                    fallback_params = inspect.signature(fallback_attach).parameters
                except Exception:
                    fallback_params = {}
                fallback_kwargs = attach_kwargs
                if fallback_params:
                    fallback_kwargs = {
                        key: value
                        for key, value in attach_kwargs.items()
                        if key in fallback_params
                    }
                fallback_attach(model, tokenizer, **fallback_kwargs)
        try:
            setattr(model, "_speed_inference_path", runtime_path)
        except Exception:
            pass

    try:
        p0 = next(model.parameters())
        loaded_dtype = str(p0.dtype)
        loaded_device = str(p0.device)
    except Exception:
        loaded_dtype = "unknown"
        loaded_device = "unknown"
    if device_map:
        if loaded_device == "meta":
            loaded_device = "cuda" if torch.cuda.is_available() else "cpu"
        device = loaded_device
    active_impl = None
    try:
        active_impl = getattr(model.config, "_attn_implementation", None)
        if active_impl is None and hasattr(model, "model") and hasattr(model.model, "config"):
            active_impl = getattr(model.model.config, "_attn_implementation", None)
    except Exception:
        active_impl = None
    print(
        f"[eval] dtype requested={args.dtype} resolved={dtype} loaded={loaded_dtype} device={loaded_device}"
    )
    if device_map:
        print(f"[eval] hf_device_map={device_map} max_memory={max_memory}")
    print(
        f"[eval] attn_impl requested={requested_attn_impl} active={active_impl if active_impl is not None else 'auto'}"
    )
    if flash_fallback_reason is not None:
        print(f"[eval] attn_impl fallback=flash_attention_2->sdpa reason={flash_fallback_reason}")
    if prune_report:
        print(f"[eval] structured_pruning={json.dumps(prune_report, ensure_ascii=True)}")

    setattr(args, "_speed_mod", speed_mod)
    setattr(args, "_prune_report", prune_report)
    return model, tokenizer, device


def backbone_generate(
    model,
    tokenizer,
    *,
    prompt_template_mode: str = DEFAULT_PROMPT_TEMPLATE_MODE,
    system: str,
    document: str,
    question: str,
    task: str,
    device: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: Optional[int],
    do_sample: bool,
    num_suffix_specials: int = 0,
    fusion_mode: str = "auto",
    fewshot_examples=None,
    fewshot_format: str = "multi_turn",
    log_cuda_mem: bool = False,
    log_cuda_tag: Optional[str] = None,
    stop_sequences=None,
    answer_extract: str = "none",
    assistant_prefix: Optional[str] = None,
) -> str:
    def _log_mem(tag: str) -> None:
        if not log_cuda_mem or not torch.cuda.is_available():
            return
        try:
            torch.cuda.synchronize()
        except Exception:
            pass
        alloc = torch.cuda.memory_allocated() / (1024 ** 3)
        reserved = torch.cuda.memory_reserved() / (1024 ** 3)
        max_alloc = torch.cuda.max_memory_allocated() / (1024 ** 3)
        max_reserved = torch.cuda.max_memory_reserved() / (1024 ** 3)
        prefix = "[mem]"
        if log_cuda_tag:
            prefix = f"{prefix}[{log_cuda_tag}]"
        print(f"{prefix} {tag} | alloc={alloc:.2f}GiB reserved={reserved:.2f}GiB "
              f"max_alloc={max_alloc:.2f}GiB max_reserved={max_reserved:.2f}GiB")

    if log_cuda_mem and torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass
    _log_mem("start")
    msgs = build_eval_messages(
        prompt_template_mode,
        system,
        document,
        question,
        include_query=True,
        task=task,
        fewshot_examples=fewshot_examples,
        fewshot_format=fewshot_format,
    )
    prompt_ids = tokens_for_generation(
        tokenizer,
        msgs,
        device,
        assistant_prefix=assistant_prefix,
    )
    prompt_ids = _maybe_insert_vanilla_inband_suffix_specials(
        prompt_ids,
        tokenizer,
        device=device,
        num_suffix_specials=num_suffix_specials,
        fusion_mode=fusion_mode,
    )
    attn = torch.ones_like(prompt_ids, device=prompt_ids.device)
    stopping_criteria = _build_eval_stopping_criteria(
        tokenizer,
        prompt_ids,
        stop_sequences,
        task=task,
        answer_extract=answer_extract,
    )
    generate_kwargs = {
        "input_ids": prompt_ids,
        "attention_mask": attn,
        "do_sample": bool(do_sample),
        "temperature": (float(temperature) if do_sample else None),
        "top_p": (float(top_p) if do_sample else None),
        "top_k": (int(top_k) if (do_sample and top_k is not None and int(top_k) > 0) else None),
        "max_new_tokens": int(max_new_tokens),
        "eos_token_id": _resolve_eval_eos_token_ids(tokenizer, model),
        "pad_token_id": tokenizer.pad_token_id,
        "stopping_criteria": stopping_criteria,
    }
    if bool(getattr(model, "_structured_speed_generate_attached", False)):
        generate_kwargs["prompt_messages"] = msgs
        generate_kwargs["prompt_add_generation_prompt"] = assistant_prefix is None
        generate_kwargs["assistant_prefix"] = assistant_prefix
    with torch.no_grad():
        out = model.generate(**generate_kwargs)
    _log_mem("decode_end")
    gen_tokens = out[0][prompt_ids.size(1):]
    text = tokenizer.decode(gen_tokens, skip_special_tokens=True)
    return _postprocess_eval_text(text, stop_sequences=stop_sequences, task=task, answer_extract=answer_extract)


def _generate_eval_text_hf(
    args,
    model,
    tokenizer,
    *,
    prompt_template_mode: str,
    system: str,
    document: str,
    question: str,
    task: str,
    device: str,
    max_new_tokens: int,
    stop_sequences,
    answer_extract: str,
    assistant_prefix: Optional[str],
    fewshot_examples,
    fewshot_format: str,
    log_cuda_mem: bool,
    log_cuda_tag: str,
) -> str:
    mode = str(getattr(args, "inference_mode", "speed") or "speed").strip().lower()
    if args.backbone or mode == "vanilla":
        return backbone_generate(
            model,
            tokenizer,
            prompt_template_mode=prompt_template_mode,
            system=system,
            document=document,
            question=question,
            task=task,
            device=device,
            max_new_tokens=int(max_new_tokens),
            temperature=float(args.temperature),
            top_p=float(args.top_p),
            top_k=args.top_k,
            do_sample=bool(args.do_sample),
            num_suffix_specials=int(getattr(args, "num_suffix_specials", 0) or 0),
            fusion_mode=str(getattr(args, "fusion_mode", "auto") or "auto"),
            fewshot_examples=fewshot_examples,
            fewshot_format=fewshot_format,
            log_cuda_mem=log_cuda_mem,
            log_cuda_tag=log_cuda_tag,
            stop_sequences=stop_sequences,
            answer_extract=answer_extract,
            assistant_prefix=assistant_prefix,
        )
    if mode == "speed":
        return speed_generate_default(
            model,
            tokenizer,
            prompt_template_mode=prompt_template_mode,
            system=system,
            document=document,
            question=question,
            task=task,
            device=device,
            max_new_tokens=int(max_new_tokens),
            min_length=int(args.min_length),
            temperature=float(args.temperature),
            top_p=float(args.top_p),
            top_k=args.top_k,
            do_sample=bool(args.do_sample),
            prefill_layers=int(getattr(args, "prefill_layers", 0) or 0),
            prefill_attn=str(getattr(args, "prefill_attn", "causal") or "causal"),
            speed_upper_targets=str(getattr(args, "speed_upper_targets", "bos,assistant") or "bos,assistant"),
            lower_upper_position=str(getattr(args, "lower_upper_position", "compact") or "compact"),
            use_context_mode=bool(getattr(args, "use_context_mode", False)),
            no_upper_attn=bool(getattr(args, "no_upper_attn", False)),
            fewshot_examples=fewshot_examples,
            fewshot_format=fewshot_format,
            log_cuda_mem=log_cuda_mem,
            log_cuda_tag=log_cuda_tag,
            stop_sequences=stop_sequences,
            answer_extract=answer_extract,
            assistant_prefix=assistant_prefix,
        )

    speed_inputs = None
    if bool(getattr(args, "speed_input_ids", True)):
        try:
            input_device = device
            try:
                input_device = str(next(model.parameters()).device)
            except Exception:
                pass
            speed_inputs = build_eval_speed_inputs(
                tokenizer,
                prompt_template_mode,
                system=system,
                document=document,
                question=question,
                task=task,
                device=input_device,
                fewshot_examples=fewshot_examples,
                fewshot_format=fewshot_format,
            )
        except Exception as e:
            global _SPEED_INPUT_LOGGED
            if not _SPEED_INPUT_LOGGED:
                print(f"[eval] build_eval_speed_inputs failed: {type(e).__name__}: {e}")
                _SPEED_INPUT_LOGGED = True
    return speed_generate_default(
        model,
        tokenizer,
        system=system,
        document=document,
        question=question,
        task=task,
        K=int(args.prefill_layers),
        prefill_mode=str(args.prefill_mode),
        prefill_attn=str(args.prefill_attn),
        speed_upper_targets=str(getattr(args, "speed_upper_targets", "bos,assistant") or "bos,assistant"),
        lower_upper_position=str(getattr(args, "lower_upper_position", "compact") or "compact"),
        use_context_mode=bool(getattr(args, "use_context_mode", False)),
        device=device,
        max_new_tokens=int(max_new_tokens),
        min_length=int(args.min_length),
        temperature=float(args.temperature),
        top_p=float(args.top_p),
        top_k=args.top_k,
        do_sample=bool(args.do_sample),
        log_cuda_mem=log_cuda_mem,
        log_cuda_tag=log_cuda_tag,
        speed_prefill=bool(getattr(args, "speed_prefill", False)),
        no_upper_attn=bool(getattr(args, "no_upper_attn", False)),
        assistant_prefix=assistant_prefix,
        stopping_criteria=_build_eval_stopping_criteria(
            tokenizer,
            speed_inputs,
            stop_sequences,
            task=task,
            answer_extract=answer_extract,
        )
        if isinstance(speed_inputs, torch.Tensor)
        else None,
        input_ids=speed_inputs,
    )


def _preview_long_text(text: str, *, head_chars: int = 3000, tail_chars: int = 2000) -> str:
    text = str(text or "")
    head_chars = max(0, int(head_chars))
    tail_chars = max(0, int(tail_chars))
    if len(text) <= head_chars + tail_chars:
        return text
    omitted = len(text) - head_chars - tail_chars
    return (
        text[:head_chars]
        + f"\n... [truncated {omitted} chars] ...\n"
        + (text[-tail_chars:] if tail_chars else "")
    )


def _responses_jsonl_record(dataset: str | None, record: dict) -> dict:
    if str(dataset or "").strip().lower() != "longbench":
        return record
    return {
        key: value
        for key, value in record.items()
        if key not in {"question", "documents", "document"}
    }


def _maybe_print_first_prompt(
    tokenizer,
    *,
    prompt_template_mode: str = DEFAULT_PROMPT_TEMPLATE_MODE,
    system: str,
    document: str,
    question: str,
    task: str,
    fewshot_examples=None,
    fewshot_format: str = "multi_turn",
    note: str = "",
    printed_count: int,
    max_print: int = 10,
    assistant_prefix: Optional[str] = None,
) -> int:
    if printed_count >= max_print:
        return printed_count
    msgs = build_eval_messages(
        prompt_template_mode,
        system,
        document,
        question,
        include_query=True,
        task=task,
        fewshot_examples=fewshot_examples,
        fewshot_format=fewshot_format,
    )

    render = None
    try:
        render = render_chat_for_generation(
            tokenizer,
            msgs,
            assistant_prefix=assistant_prefix,
        )
    except Exception:
        render = None

    print("===[First Sample Input Text]===")
    if note:
        print(f"note={note}")
    if render is not None:
        print("[prompt_with_assistant_header preview]")
        print(_preview_long_text(render))
    else:
        try:
            print("[system]")
            print(_preview_long_text(msgs[0].get("content", "")))
            print("[user]")
            print(_preview_long_text(msgs[1].get("content", "")))
        except Exception:
            pass
    print("=== [END First Sample] ===", flush=True)
    return printed_count + 1


def compute_bleu(preds: List[str], refs: List[str]) -> float:
    if not preds:
        return 0.0
    try:
        import sacrebleu  # type: ignore
        bleu = sacrebleu.corpus_bleu(preds, [refs])
        return float(getattr(bleu, "score", 0.0))
    except Exception:
        try:
            import evaluate  # type: ignore
            metric = evaluate.load("sacrebleu")
            result = metric.compute(predictions=preds, references=[[r] for r in refs])
            return float(result.get("score", 0.0))
        except Exception as exc:
            raise RuntimeError(
                "BLEU requires sacrebleu or evaluate (pip install sacrebleu evaluate)."
            ) from exc


def compute_bertscore(
    preds: List[str],
    refs: List[str],
    *,
    model_type: str,
    lang: str,
    rescale_with_baseline: bool,
) -> dict:
    if not preds:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    device = os.environ.get("BERTSCORE_DEVICE", "").strip()
    try:
        import evaluate  # type: ignore
        metric = evaluate.load("bertscore")
        compute_kwargs = {
            "predictions": preds,
            "references": refs,
            "model_type": model_type,
            "lang": lang,
            "rescale_with_baseline": bool(rescale_with_baseline),
        }
        if device:
            compute_kwargs["device"] = device
        result = metric.compute(**compute_kwargs)
        precision = sum(result.get("precision", []) or [0.0]) / max(1, len(preds))
        recall = sum(result.get("recall", []) or [0.0]) / max(1, len(preds))
        f1 = sum(result.get("f1", []) or [0.0]) / max(1, len(preds))
        return {"precision": float(precision), "recall": float(recall), "f1": float(f1)}
    except Exception:
        try:
            from bert_score import score as bert_score  # type: ignore
            score_kwargs = {
                "model_type": model_type,
                "lang": lang,
                "rescale_with_baseline": bool(rescale_with_baseline),
                "verbose": False,
            }
            if device:
                score_kwargs["device"] = device
            P, R, F = bert_score(preds, refs, **score_kwargs)
            return {
                "precision": float(P.mean().item()),
                "recall": float(R.mean().item()),
                "f1": float(F.mean().item()),
            }
        except Exception as exc:
            raise RuntimeError(
                "BERTScore requires evaluate or bert_score (pip install evaluate bert_score)."
            ) from exc


def main():
    global _SPEED_INPUT_LOGGED
    ap = argparse.ArgumentParser("QA/Math/Summary eval")
    ap.add_argument("--best_dir", type=str, required=True)
    ap.add_argument("--best_dir_is_hf_repo", action="store_true", default=False,
                    help="Interpret --best_dir as a Hugging Face model repo and resolve it to a local snapshot first.")
    ap.add_argument("--best_dir_revision", type=str, default="",
                    help="Optional Hugging Face revision to use when --best_dir_is_hf_repo is enabled.")
    ap.add_argument("--backbone_dir", type=str, default=None,
                    help="Optional backbone path/ID (overrides best_dir/backbone.json and --model_name).")
    ap.add_argument("--model_name", type=str, default="")
    ap.add_argument("--tokenizer_name", type=str, default="", help="Optional tokenizer name or path")
    ap.add_argument("--inference_mode", type=str, choices=["speed", "vanilla"], default="speed",
                    help="Inference mode: SPEED or full-prefill vanilla.")
    ap.add_argument("--inference_engine", type=str, choices=["hf", "vllm"], default="hf",
                    help="Inference engine. vLLM is implemented for downstream eval.")
    ap.add_argument("--vllm_batch_size", type=int, default=0,
                    help="Outer request batch size for --inference_engine vllm. 0 lets vLLM schedule all eval requests.")
    ap.add_argument("--vllm_tensor_parallel_size", type=int, default=1)
    ap.add_argument("--vllm_gpu_memory_utilization", type=float, default=0.95)
    ap.add_argument("--vllm_max_num_batched_tokens", type=int, default=None)
    ap.add_argument("--vllm_max_model_len", type=int, default=None)
    ap.add_argument("--vllm_dtype", type=str, default="auto")
    ap.add_argument("--vllm_use_installed", action="store_true", default=False,
                    help="Use the installed vLLM package instead of the patched local ../vllm tree.")
    ap.add_argument("--vllm_optimization_profile", type=str, choices=["safe", "graph"],
                    default=os.environ.get("VLLM_OPTIMIZATION_PROFILE", os.environ.get("SPEED_VLLM_OPTIMIZATION_PROFILE", "safe")),
                    help="vLLM optimization profile. safe keeps the validated eager launch; graph disables global enforce_eager for graph-capable vLLM paths while sparse SPEED batches keep internal correctness guards.")
    ap.add_argument("--vllm_enforce_eager", action="store_true", default=True,
                    help="Run vLLM in eager mode. This is the supported prototype path.")
    ap.add_argument("--no_vllm_enforce_eager", dest="vllm_enforce_eager", action="store_false")
    ap.add_argument("--vllm_enable_chunked_prefill", action="store_true", default=True,
                    help="vLLM only: enable vLLM chunked prefill scheduling.")
    ap.add_argument("--no_vllm_enable_chunked_prefill", dest="vllm_enable_chunked_prefill", action="store_false")
    ap.add_argument("--vllm_repetition_detection_max_pattern_size", type=int, default=0,
                    help="vLLM only: stop generation when an exact repeated token pattern up to this length is detected. 0 disables.")
    ap.add_argument("--vllm_repetition_detection_min_pattern_size", type=int, default=8,
                    help="vLLM only: minimum repeated token pattern length for repetition detection.")
    ap.add_argument("--vllm_repetition_detection_min_count", type=int, default=3,
                    help="vLLM only: repeated pattern count required to stop generation.")
    ap.add_argument("--vllm_trim_repeated_text", action="store_true", default=True,
                    help="vLLM only: trim obvious adjacent repeated text blocks before scoring/saving.")
    ap.add_argument("--no_vllm_trim_repeated_text", dest="vllm_trim_repeated_text", action="store_false")
    ap.add_argument(
        "--prompt_template_mode",
        type=str,
        choices=list(PROMPT_TEMPLATE_MODES),
        default=DEFAULT_PROMPT_TEMPLATE_MODE,
        help="Prompt/message builder to use before applying the tokenizer chat template.",
    )
    ap.add_argument("--speed_modeling_path", type=str, default="")
    ap.add_argument(
        "--modeling_family",
        type=str,
        choices=["auto", "llama", "mistral", "qwen3", "ministral3", "mistral3"],
        default="auto",
    )
    ap.add_argument("--prefill_layers", type=int, default=4)
    ap.add_argument("--prefill_mode", type=str, choices=["lower", "periodic"], default="lower")
    ap.add_argument("--prefill_attn", type=str, choices=["causal", "full"], default="causal")
    ap.add_argument("--speed_upper_targets", type=str, default="bos,assistant",
                    help="Comma-separated SPEED upper-layer targets: bos,system,user,assistant.")
    ap.add_argument("--lower_upper_position", type=str, choices=["compact", "share"], default="compact",
                    help="SPEED upper-layer position ids: compact or share original lower positions.")
    ap.add_argument("--use_context_mode", type=lambda x: str(x).strip().lower() in {"1", "true", "yes", "on"}, default=False,
                    help="Put long document/context text in SPEED context and keep the final user turn as the query.")
    ap.add_argument(
        "--speed_see_past_assistant",
        type=lambda x: str(x).strip().lower() in {"1", "true", "yes", "on"},
        default=False,
        help="When enabled for speed, upper layers also prefill over previous assistant turns while still excluding user turns.",
    )
    ap.add_argument(
        "--replay_module",
        type=str,
        default=None,
        help="Structured replay mode override (none/cross/self). Omit to follow checkpoint speed_info/config metadata when available.",
    )
    ap.add_argument(
        "--replay_per_layers",
        type=int,
        default=None,
        help="Structured replay schedule override (-1 or a positive integer). Omit to follow checkpoint speed_info/config metadata when available.",
    )
    ap.add_argument("--speed_prefill", action="store_true", default=False,
                    help="Use single-forward SPEED prefill cache (causal + lower only).")
    ap.add_argument("--no_upper_attn", action="store_true", default=False,
                    help="Skip upper-layer attention during decode (effective only with --speed_prefill).")
    ap.add_argument("--prune_method", type=str, choices=["none", "depth", "upper_attn_skip", "cofi_gate", "learned_gate"],
                    default="none",
                    help="Structured baseline mode. depth=layer drop, upper_attn_skip=force no_upper_attn, "
                         "cofi_gate/learned_gate=load structured_gates.pt.")
    ap.add_argument("--prune_keep_layers", type=int, default=0,
                    help="If >0, apply depth pruning and keep K layers.")
    ap.add_argument("--prune_keep_strategy", type=str, choices=["lower", "upper", "uniform"], default="lower")
    ap.add_argument("--structured_gate_path", type=str, default="",
                    help="Optional path to structured_gates.pt (defaults to best_dir/structured_gates.pt).")
    ap.add_argument("--structured_gate_threshold", type=float, default=0.5,
                    help="Threshold used when --structured_gate_hard is enabled.")
    ap.add_argument("--structured_gate_hard", action="store_true", default=True,
                    help="Use hard 0/1 masks from learned gates.")
    ap.add_argument("--no_structured_gate_hard", dest="structured_gate_hard", action="store_false")
    ap.add_argument("--structured_gate_attn_only", action="store_true", default=False)
    ap.add_argument("--structured_gate_mlp_only", action="store_true", default=False)
    ap.add_argument("--structured_gate_auto_no_upper_attn", action="store_true", default=True,
                    help="If learned attn mask is [1..1,0..0], auto-enable no_upper_attn with matching K.")
    ap.add_argument("--no_structured_gate_auto_no_upper_attn",
                    dest="structured_gate_auto_no_upper_attn", action="store_false")
    ap.add_argument("--use_train_prune", action="store_true", default=True,
                    help="Override prune settings from best_dir/speed_info.txt when available.")
    ap.add_argument("--no_use_train_prune", dest="use_train_prune", action="store_false")
    ap.add_argument("--no_speed_input_ids", dest="speed_input_ids", action="store_false",
                    help="Disable best_dir build_messages_for_speed inputs (falls back to system/document/question).")
    ap.set_defaults(speed_input_ids=True)
    ap.add_argument("--enable_thinking", type=str, choices=["auto", "true", "false"], default="auto",
                    help="Tokenizer thinking toggle (Qwen3 only). auto leaves tokenizer default.")
    ap.add_argument("--hf_device_map", type=str, default="",
                    help="HF device_map for multi-GPU (e.g., auto, balanced, balanced_low_0).")
    ap.add_argument("--hf_max_memory", type=str, default="",
                    help="Optional max_memory spec for HF device_map (e.g., 0:70GiB,1:70GiB).")
    ap.add_argument("--num_specials", type=int, default=0,
                    help="Number of latent specials (matches training if available).")
    ap.add_argument("--num_suffix_specials", type=int, default=0,
                    help="Number of suffix fusion special tokens (<|FUSION1|>...) to insert for vanilla inband eval.")
    ap.add_argument("--fusion_mode", type=str, choices=["auto", "upper_only", "inband"], default="auto",
                    help="Suffix fusion mode override. vanilla HF inband insertion only activates with --fusion_mode inband.")
    ap.add_argument("--number_of_lora", type=int, choices=[1, 2], default=1,
                    help="Number of LoRA adapters in best_dir/lora (1=single, 2=gen+prefill).")
    ap.add_argument("--use_train_lora", action="store_true", default=True,
                    help="Override --number_of_lora with value from best_dir/speed_info.txt when available.")
    ap.add_argument("--no_use_train_lora", dest="use_train_lora", action="store_false")
    ap.add_argument("--force_merge_lora", action="store_true", default=False,
                    help="(Deprecated) Fail if LoRA merge_and_unload does not succeed.")
    ap.add_argument("--merge_prefill_lora", action="store_true", default=False,
                    help="(Deprecated) When number_of_lora=2, also merge the prefill adapter.")
    ap.add_argument("--system", type=str, default=DEFAULT_SYSTEM)
    ap.add_argument("--use_train_system", action="store_true", default=True,
                    help="Override --system with the training system prompt from best_dir/speed_info.txt when available.")
    ap.add_argument("--no_use_train_system", dest="use_train_system", action="store_false")
    ap.add_argument("--use_train_prefill", action="store_true", default=True,
                    help="Override --prefill_layers/--prefill_mode/--prefill_attn/--speed_upper_targets with values from best_dir/speed_info.txt when available.")
    ap.add_argument("--no_use_train_prefill", dest="use_train_prefill", action="store_false")
    ap.add_argument("--use_train_replay", action="store_true", default=True,
                    help="Override --replay_module/--replay_per_layers with values from best_dir/speed_info.txt or config metadata when available.")
    ap.add_argument("--no_use_train_replay", dest="use_train_replay", action="store_false")
    ap.add_argument("--use_train_modeling", action="store_true", default=True,
                    help="Override --speed_modeling_path with value from best_dir/speed_info.txt when available.")
    ap.add_argument("--no_use_train_modeling", dest="use_train_modeling", action="store_false")
    ap.add_argument("--use_train_prompt", action="store_true", default=True,
                    help="Override prompt construction settings (e.g., use_docs) with values from best_dir/speed_info.txt when available.")
    ap.add_argument("--no_use_train_prompt", dest="use_train_prompt", action="store_false")
    ap.add_argument("--align", type=str, choices=["off", "warn", "strict"], default="strict",
                    help="Check train/eval alignment using best_dir/speed_info.txt (SPEED mode only).")
    ap.add_argument("--strict_system_match", action="store_true",
                    help="If set, treat system prompt mismatch as an error (requires speed_info.txt).")
    ap.add_argument("--strict_attn_match", action="store_true",
                    help="If set, require eval attention implementation to match training (requires speed_info.txt).")
    ap.add_argument(
        "--dataset",
        type=str,
        choices=["hotpotqa", "nq", "triviaqa", "gsm8k", "math", "omni_math", "mathbench", "bigcodebench", "longbench", "cnn_dailymail", "sniah", "oolong"],
        required=True,
    )
    ap.add_argument("--split", type=str, default="validation")
    ap.add_argument("--max_samples", type=int, default=200)
    ap.add_argument("--max_doc_tokens", type=int, default=2048)
    ap.add_argument("--num_fewshot", type=int, default=0,
                    help="Number of fixed downstream fewshot examples to prepend before each eval sample.")
    ap.add_argument("--fewshot_seed", type=int, default=1234,
                    help="Seed used to sample downstream fewshot examples.")
    ap.add_argument("--fewshot_split", type=str, default="train",
                    help="Preferred split for downstream fewshot examples. Falls back to eval split if needed.")
    ap.add_argument(
        "--fewshot_format",
        type=str,
        default="multi_turn",
        choices=["multi_turn", "single_user", "single_turn"],
        help="How to place downstream fewshot examples: separate user/assistant turns or a single combined user prompt.",
    )
    ap.add_argument(
        "--fewshot_source",
        type=str,
        default="dataset",
        choices=["dataset", "train", "train_jsonl", "prepared_jsonl", "nemotron", "nemotron_math", "nemotron_math_v2"],
        help="Where downstream fewshot examples come from. train_jsonl preserves explanation-style SFT answers.",
    )
    ap.add_argument(
        "--fewshot_file",
        type=str,
        default="",
        help="Prepared train JSONL used when --fewshot_source=train_jsonl.",
    )
    ap.add_argument(
        "--fewshot_answer_file",
        type=str,
        default="",
        help="Optional JSONL file that overrides dataset fewshot assistant answers by dataset/question.",
    )
    ap.add_argument("--use_docs", type=int, choices=[0, 1], default=1,
                    help="1 = include documents in the prompt (default), 0 = question only.")
    ap.add_argument("--hotpot_config", type=str, default="fullwiki")
    ap.add_argument("--hotpot_context_mode", type=str, choices=["full", "supporting"], default="full")
    ap.add_argument("--nq_dataset", type=str, default="Tevatron/wikipedia-nq")
    ap.add_argument("--nq_config", type=str, default=None)
    ap.add_argument(
        "--nq_passage_usage",
        type=str,
        choices=["all", "mix", "pos"],
        default="all",
        help="Tevatron/wikipedia-nq only: all = pos+neg, mix = 1 pos + neg, pos = pos only.",
    )
    ap.add_argument(
        "--nq_shuffle_passages",
        action="store_true",
        help="Tevatron/wikipedia-nq only: shuffle passages before concatenation.",
    )
    ap.add_argument(
        "--nq_shuffle_seed",
        type=int,
        default=0,
        help="Seed used when --nq_shuffle_passages is enabled.",
    )
    ap.add_argument("--triviaqa_config", type=str, default="rc")
    ap.add_argument(
        "--triviaqa_doc_source",
        type=str,
        choices=["auto", "entity_pages", "search_results"],
        default="auto",
    )
    ap.add_argument("--triviaqa_max_docs", type=int, default=0)
    ap.add_argument("--oolong_dataset", type=str, default="oolongbench/oolong-real")
    ap.add_argument("--oolong_config", type=str, default="dnd")
    ap.add_argument("--gsm8k_dataset", type=str, default="gsm8k")
    ap.add_argument("--gsm8k_config", type=str, default="main")
    ap.add_argument("--math_dataset", type=str, default="EleutherAI/hendrycks_math")
    ap.add_argument("--math_config", type=str, default=None)
    ap.add_argument("--omni_math_dataset", type=str, default="KbsdJames/Omni-MATH")
    ap.add_argument("--omni_math_config", type=str, default=None)
    ap.add_argument("--mathbench_data_dir", type=str, default="")
    ap.add_argument("--mathbench_data_url", type=str, default=MATHBENCH_DEFAULT_URL)
    ap.add_argument("--mathbench_sample_seed", type=int, default=1234)
    ap.add_argument("--nemotron_math_dataset", type=str, default="nvidia/Nemotron-Math-v2")
    ap.add_argument("--nemotron_math_config", type=str, default="default")
    ap.add_argument("--nemotron_math_splits", type=str, default="high_part00 high_part01 high_part02")
    ap.add_argument("--bigcodebench_dataset", type=str, default="bigcode/bigcodebench")
    ap.add_argument("--bigcodebench_config", type=str, default="default")
    ap.add_argument("--bigcodebench_prompt_variant", type=str, default="instruct",
                    choices=["instruct", "complete", "complete_prompt", "code", "code_prompt"])
    ap.add_argument("--bigcodebench_timeout", type=int, default=10)
    ap.add_argument("--bigcodebench_run_tests", type=int, default=1)
    ap.add_argument("--longbench_dataset", type=str, default=LONGBENCH_V1_DEFAULT_DATASET)
    ap.add_argument("--longbench_config", type=str, default=None)
    ap.add_argument("--longbench_prompt_style", type=str, default="official",
                    choices=["official", "official_cot"],
                    help="LongBench prompt style. v1 uses official dataset prompts; official_cot applies only to LongBench-v2.")
    ap.add_argument("--longbench_cot_max_new_tokens", type=int, default=1024,
                    help="First-stage reasoning token budget for --longbench_prompt_style=official_cot.")
    ap.add_argument("--cnndm_dataset", type=str, default="abisee/cnn_dailymail")
    ap.add_argument("--cnndm_config", type=str, default="3.0.0")
    ap.add_argument("--sniah_dataset", type=str, default="tonychenxyz/ruler-full")
    ap.add_argument("--sniah_config", type=str, default="plain")
    ap.add_argument("--sniah_task", type=str, default="niah_single",
                    help="Substring filter for RULER task/category (e.g., niah_single_1).")
    ap.add_argument("--sniah_context_length", type=int, default=0,
                    help="Optional filter on context length (0 = no filter).")
    ap.add_argument("--sniah_shuffle", action="store_true", default=False,
                    help="Shuffle S-NIAH dataset before filtering/sampling.")
    ap.add_argument("--sniah_shuffle_seed", type=int, default=42,
                    help="Seed used when --sniah_shuffle is enabled.")
    ap.add_argument("--sniah_stratify_context_length", action="store_true", default=False,
                    help="Stratify S-NIAH samples by context_length (round-robin across lengths).")
    ap.add_argument("--sniah_doc_tokens_max", type=int, default=0,
                    help="Filter S-NIAH samples by document token length <= N (0 = no filter).")
    ap.add_argument("--max_new_tokens", type=int, default=128)
    ap.add_argument("--min_length", type=int, default=1)
    ap.add_argument(
        "--stop_sequence_preset",
        type=str,
        choices=["auto", "none", "summary", "prompt_restart"],
        default="auto",
        help="Textual stop-sequence preset for downstream eval. auto enables prompt-restart stops for QA/math and summary-specific stops for cnn_dailymail.",
    )
    ap.add_argument(
        "--stop_sequence",
        dest="stop_sequences",
        action="append",
        default=[],
        help="Additional textual stop sequence. Repeat to add multiple values.",
    )
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top_p", type=float, default=1.0)
    ap.add_argument("--top_k", type=int, default=None)
    ap.add_argument("--do_sample", action="store_true")
    ap.add_argument("--dtype", type=str, choices=["auto", "bf16", "fp16", "fp32"], default="auto")
    ap.add_argument("--attn_impl", type=str, choices=["auto", "eager", "sdpa", "flash_attention_2"], default="sdpa",
                    help="Attention implementation override (ignored when --force_eager is enabled).")
    ap.add_argument("--force_eager", action="store_true", default=False)
    ap.add_argument("--no_force_eager", dest="force_eager", action="store_false")
    ap.add_argument(
        "--backbone",
        action="store_true",
        help="Use the plain base model under best_dir/base (ignore LoRA/SPEED and use all layers).",
    )
    ap.add_argument("--answer_extract", type=str,
                    choices=["none", "boxed", "last_line", "boxed_or_last_line"],
                    default="boxed_or_last_line")
    ap.add_argument(
        "--log_every",
        type=int,
        default=1,
        help="Print per-example details every N examples (1 = print all, 0 = disable).",
    )
    ap.add_argument(
        "--log_cuda_mem",
        action="store_true",
        help="Log CUDA memory usage during SPEED generation.",
    )
    ap.add_argument(
        "--log_cuda_mem_every",
        type=int,
        default=1,
        help="Log CUDA memory every N examples (1 = all, 0 = disable).",
    )
    ap.add_argument(
        "--empty_cache_each_sample",
        action="store_true",
        help="Call torch.cuda.empty_cache() after each sample.",
    )
    ap.add_argument("--bertscore_model", type=str, default="roberta-large")
    ap.add_argument("--bertscore_lang", type=str, default="en")
    ap.add_argument("--bertscore_rescale", type=int, default=1,
                    help="Use BERTScore rescale_with_baseline if set to 1.")
    ap.add_argument("--save_predictions", type=str, default=None)
    ap.add_argument("--save_results_csv", type=str, default=None)
    args = ap.parse_args()
    args.prompt_template_mode = normalize_prompt_template_mode(getattr(args, "prompt_template_mode", None))
    if (
        args.vllm_optimization_profile == "graph"
        and "--vllm_enforce_eager" not in sys.argv[1:]
        and "--no_vllm_enforce_eager" not in sys.argv[1:]
    ):
        args.vllm_enforce_eager = False
    args.fewshot_format = normalize_fewshot_format(getattr(args, "fewshot_format", None))
    args.fusion_mode = _normalize_fusion_mode(getattr(args, "fusion_mode", "auto"))
    try:
        args.eval_runtime_path = _resolve_eval_runtime_path(args)
    except ValueError as exc:
        ap.error(str(exc))
    resolve_best_dir_path(args)

    # Pre-flight: verify train/eval alignment (SPEED path only).
    if not bool(getattr(args, "backbone", False)):
        best_dir = resolve_best_dir_path(args)
        train_info = _maybe_load_train_info(best_dir)

        if bool(getattr(args, "use_train_system", True)):
            train_system = (train_info.get("system_prompt") or TRAIN_DEFAULT_SYSTEM_PROMPT).strip()
            if train_system:
                args.system = train_system

        if bool(getattr(args, "use_train_modeling", True)):
            train_modeling = (train_info.get("speed_modeling_path") or "").strip()
            if train_modeling:
                args.speed_modeling_path = train_modeling

        if bool(getattr(args, "use_train_lora", True)):
            train_lora = (train_info.get("number_of_lora") or "").strip()
            if train_lora:
                try:
                    args.number_of_lora = int(train_lora)
                except Exception:
                    pass

        if bool(getattr(args, "use_train_prefill", True)):
            train_k = (train_info.get("lower_k") or "").strip()
            if train_k:
                try:
                    args.prefill_layers = int(train_k)
                except Exception:
                    pass
            train_mode = (train_info.get("prefill_mode") or "").strip()
            if train_mode:
                args.prefill_mode = train_mode
            train_attn = _norm_prefill_attn(train_info.get("prefill_attn") or "")
            if train_attn:
                args.prefill_attn = train_attn
            train_upper_targets = (train_info.get("speed_upper_targets") or "").strip()
            if train_upper_targets:
                args.speed_upper_targets = _normalize_speed_upper_targets(train_upper_targets)
            train_no_upper_attn = _parse_bool_str(train_info.get("no_upper_attn") or "")
            if train_no_upper_attn is not None:
                args.no_upper_attn = bool(train_no_upper_attn)

        if bool(getattr(args, "use_train_replay", True)):
            train_replay_module = (train_info.get("replay_module") or train_info.get("last_layer_module") or "").strip()
            if train_replay_module:
                try:
                    args.replay_module = _normalize_replay_module(train_replay_module)
                except ValueError:
                    pass
            train_replay_per_layers = (train_info.get("replay_per_layers") or "").strip()
            if train_replay_per_layers:
                try:
                    args.replay_per_layers = _normalize_replay_per_layers(train_replay_per_layers)
                except ValueError:
                    pass

        if bool(getattr(args, "use_train_prompt", True)):
            train_fields = (train_info.get("non_teacher_fields") or "").strip()
            if train_fields:
                fields = {f.strip() for f in train_fields.split(",") if f.strip()}
                if "document" in fields:
                    args.use_docs = 1
                elif "question" in fields:
                    args.use_docs = 0

        if bool(getattr(args, "use_train_prune", True)):
            train_method = (train_info.get("train_method") or "").strip().lower()
            if train_method in {"cofi_gate"} and str(getattr(args, "prune_method", "none")) == "none":
                args.prune_method = train_method
            train_keep_layers = (train_info.get("prune_keep_layers") or "").strip()
            if train_keep_layers:
                try:
                    args.prune_keep_layers = int(train_keep_layers)
                except Exception:
                    pass
            train_keep_strategy = (train_info.get("prune_keep_strategy") or "").strip().lower()
            if train_keep_strategy in {"lower", "upper", "uniform"}:
                args.prune_keep_strategy = train_keep_strategy
            gate_file = (train_info.get("structured_gates_file") or "").strip()
            if gate_file and (not str(getattr(args, "structured_gate_path", "")).strip()):
                args.structured_gate_path = str((best_dir / gate_file))
            gate_threshold = (train_info.get("gate_threshold") or "").strip()
            if gate_threshold:
                try:
                    args.structured_gate_threshold = float(gate_threshold)
                except Exception:
                    pass

        # speed_info.txt takes precedence for specials when available.
        train_num_specials = (train_info.get("num_specials") or "").strip()
        if train_num_specials:
            try:
                args.num_specials = int(train_num_specials)
            except Exception:
                pass

        _align_or_raise(args, train_info)

    try:
        args.replay_module = _normalize_replay_module(getattr(args, "replay_module", None), allow_empty=True)
    except ValueError as exc:
        raise ValueError(f"Invalid --replay_module: {exc}") from exc
    if args.replay_module is None:
        args.replay_module = "none"

    try:
        args.replay_per_layers = _normalize_replay_per_layers(
            getattr(args, "replay_per_layers", None),
            allow_empty=True,
        )
    except ValueError as exc:
        raise ValueError(f"Invalid --replay_per_layers: {exc}") from exc
    if args.replay_per_layers is None:
        args.replay_per_layers = -1

    try:
        args.lower_upper_position = normalize_lower_upper_position(getattr(args, "lower_upper_position", "compact"))
    except ValueError as exc:
        raise ValueError(f"Invalid --lower_upper_position: {exc}") from exc
    os.environ["LOWER_UPPER_POSITION"] = args.lower_upper_position
    os.environ["SPEED_LOWER_UPPER_POSITION"] = args.lower_upper_position

    if bool(getattr(args, "no_upper_attn", False)) and args.replay_module != "none":
        raise ValueError("--replay_module=cross/self cannot be combined with --no_upper_attn.")

    if bool(getattr(args, "structured_gate_attn_only", False)) and bool(getattr(args, "structured_gate_mlp_only", False)):
        raise ValueError("--structured_gate_attn_only and --structured_gate_mlp_only cannot be set together.")
    if str(getattr(args, "prune_method", "none")) == "upper_attn_skip":
        if not bool(getattr(args, "speed_prefill", False)):
            args.speed_prefill = True
            print("[eval][prune] prune_method=upper_attn_skip -> enabling --speed_prefill.")
        args.no_upper_attn = True
    dataset = args.dataset
    if dataset in ("gsm8k", "math") and args.answer_extract == "boxed_or_last_line":
        args.answer_extract = "boxed"
    if dataset == "sniah":
        args.answer_extract = "boxed"

    if str(getattr(args, "inference_engine", "hf") or "hf").strip().lower() == "vllm":
        if (
            str(getattr(args, "eval_runtime_path", "") or "").strip().lower() == "vllm_speed"
            and args.lower_upper_position != "compact"
        ):
            raise ValueError(
                "vLLM SPEED currently supports lower_upper_position=compact only; "
                "use --inference_engine hf for lower_upper_position=share."
            )
        from .vllm_speed.downstream_eval import run as run_vllm_downstream_eval

        run_vllm_downstream_eval(sys.modules[__name__], args)
        return

    model, tokenizer, device = load_model_and_tokenizer(args)
    if (
        str(getattr(args, "eval_runtime_path", "speed") or "speed").strip().lower() == "vanilla"
        and str(getattr(args, "fusion_mode", "auto") or "auto").strip().lower() == "inband"
        and int(getattr(args, "num_suffix_specials", 0) or 0) > 0
    ):
        print(
            f"[eval] vanilla HF inband suffix insertion enabled | num_suffix_specials={int(args.num_suffix_specials)}"
        )
    data_iter, task, eval_mode = _build_downstream_data_iter(dataset, args, tokenizer)
    fewshot_pool = _build_downstream_fewshot_examples(dataset, args, tokenizer, task)
    fixed_fewshot_signatures = _fixed_fewshot_signatures(
        fewshot_pool,
        int(getattr(args, "num_fewshot", 0) or 0),
    )
    if fixed_fewshot_signatures:
        print(
            f"[eval][fewshot] excluding {len(fixed_fewshot_signatures)} fixed fewshot examples "
            f"from eval samples for dataset={dataset}"
        )

    if eval_mode == "summary" and int(args.use_docs) == 0:
        print("[eval][warn] summary eval with use_docs=0; the passage will be ignored.")

    stop_sequences = _resolve_eval_stop_sequences(
        dataset=dataset,
        task=task,
        preset=getattr(args, "stop_sequence_preset", "auto"),
        extra_sequences=getattr(args, "stop_sequences", None),
    )
    _maybe_log_stop_sequences(
        dataset=dataset,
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
        results_fields = [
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
            "gpu_peak_alloc_gb",
            "gpu_peak_reserved_gb",
        ]
        results_writer = csv.DictWriter(results_f, fieldnames=results_fields)
        results_writer.writeheader()

    total = 0
    scored_total = 0
    em_sum = 0.0
    f1_sum = 0.0
    latency_sum_s = 0.0
    latency_count = 0
    summary_preds: List[str] = []
    summary_refs: List[str] = []
    longbench_v1_buckets: dict[str, List[float]] = {}
    longbench_v1_sample_counts: dict[str, int] = {}
    printed_first_prompt = 0
    empty_cache_each_sample = bool(getattr(args, "empty_cache_each_sample", False))

    for ex in data_iter:
        if eval_mode != "longbench_v1" and args.max_samples and total >= args.max_samples:
            break
        q, doc, answers, sample_metadata = _unpack_eval_sample(ex)
        if _fewshot_signature(q, doc, answers) in fixed_fewshot_signatures:
            continue
        if eval_mode == "longbench_v1" and not _claim_longbench_v1_sample_slot(
            longbench_v1_sample_counts,
            sample_metadata,
            int(args.max_samples or 0),
        ):
            continue
        if int(args.use_docs) == 0:
            doc = ""
        if sample_metadata.get("longbench_version") == "v1":
            doc = truncate_doc_middle(tokenizer, doc, args.max_doc_tokens)
        else:
            doc = truncate_doc(tokenizer, doc, args.max_doc_tokens)
        active_fewshot_examples = _select_fewshot_examples(
            fewshot_pool,
            q,
            doc,
            answers,
            int(getattr(args, "num_fewshot", 0) or 0),
        )
        try:
            doc_tok_len = len(tokenizer(doc, add_special_tokens=False).input_ids) if doc else 0
        except Exception:
            doc_tok_len = 0
        doc_parts = _split_docs(doc)
        doc_count = len(doc_parts)
        doc_chars = len(doc) if doc else 0
        question_chars = len(q) if q else 0
        question_tok_len = _safe_len_tokens(tokenizer, q)
        assistant_prefix = None if longbench_uses_official_cot(args) else eval_assistant_prefix(getattr(args, "dataset", None), task)
        prompt_tok_len = 0
        try:
            msgs = build_eval_messages(
                args.prompt_template_mode,
                args.system,
                "" if bool(getattr(args, "use_context_mode", False)) and doc else doc,
                q,
                include_query=True,
                task=task,
                fewshot_examples=active_fewshot_examples,
                fewshot_format=args.fewshot_format,
            )
            if bool(getattr(args, "use_context_mode", False)) and doc:
                msgs = _inject_context_into_last_user(msgs, doc)
            prompt_ids = tokens_for_generation(
                tokenizer,
                msgs,
                device="cpu",
                assistant_prefix=assistant_prefix,
            )
            prompt_tok_len = int(prompt_ids.size(1))
        except Exception:
            prompt_tok_len = 0

        if printed_first_prompt < 10:
            printed_first_prompt = _maybe_print_first_prompt(
                tokenizer,
                prompt_template_mode=args.prompt_template_mode,
                system=args.system,
                document=doc,
                question=q,
                task=task,
                fewshot_examples=active_fewshot_examples,
                fewshot_format=args.fewshot_format,
                note=(
                    "backbone"
                    if args.backbone
                    else f"{getattr(args, 'inference_engine', 'hf')}/{getattr(args, 'inference_mode', 'speed')}"
                ),
                printed_count=printed_first_prompt,
                max_print=10,
                assistant_prefix=assistant_prefix,
            )

        track_metrics = bool(resp_f or results_writer)
        sample_start_t = None
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
            if track_metrics:
                _reset_cuda_peak()
        sample_start_t = time.perf_counter()

        log_mem = bool(getattr(args, "log_cuda_mem", False))
        if log_mem:
            every = int(getattr(args, "log_cuda_mem_every", 1) or 0)
            log_mem = every > 0 and ((total + 1) % every == 0)
        answer_extract = str(getattr(args, "answer_extract", "none") or "none")
        cot_text = None
        sample_max_new_tokens = int(sample_metadata.get("max_new_tokens") or int(args.max_new_tokens))
        if longbench_uses_official_cot(args):
            cot_text = _generate_eval_text_hf(
                args,
                model,
                tokenizer,
                prompt_template_mode=args.prompt_template_mode,
                system=args.system,
                document=doc,
                question=q,
                task=task,
                device=device,
                max_new_tokens=int(getattr(args, "longbench_cot_max_new_tokens", 1024) or 1024),
                stop_sequences=stop_sequences,
                answer_extract=answer_extract,
                assistant_prefix=None,
                fewshot_examples=active_fewshot_examples,
                fewshot_format=args.fewshot_format,
                log_cuda_mem=log_mem,
                log_cuda_tag=f"ex{total + 1}/cot",
            )
            answer_question = longbench_cot_answer_question(q, cot_text)
            text = _generate_eval_text_hf(
                args,
                model,
                tokenizer,
                prompt_template_mode=args.prompt_template_mode,
                system=args.system,
                document="",
                question=answer_question,
                task=task,
                device=device,
                max_new_tokens=int(args.max_new_tokens),
                stop_sequences=stop_sequences,
                answer_extract=answer_extract,
                assistant_prefix=None,
                fewshot_examples=[],
                fewshot_format=args.fewshot_format,
                log_cuda_mem=log_mem,
                log_cuda_tag=f"ex{total + 1}/answer",
            )
            try:
                answer_msgs = build_eval_messages(
                    args.prompt_template_mode,
                    args.system,
                    "",
                    answer_question,
                    include_query=True,
                    task=task,
                    fewshot_examples=[],
                    fewshot_format=args.fewshot_format,
                )
                answer_prompt_ids = tokens_for_generation(
                    tokenizer,
                    answer_msgs,
                    device="cpu",
                    assistant_prefix=None,
                )
                prompt_tok_len += int(answer_prompt_ids.size(1))
            except Exception:
                pass
        else:
            text = _generate_eval_text_hf(
                args,
                model,
                tokenizer,
                prompt_template_mode=args.prompt_template_mode,
                system=args.system,
                document=doc,
                question=q,
                task=task,
                device=device,
                max_new_tokens=sample_max_new_tokens,
                stop_sequences=stop_sequences,
                answer_extract=answer_extract,
                assistant_prefix=assistant_prefix,
                fewshot_examples=active_fewshot_examples,
                fewshot_format=args.fewshot_format,
                log_cuda_mem=log_mem,
                log_cuda_tag=f"ex{total + 1}",
            )
        text = _postprocess_eval_text(
            text,
            stop_sequences=stop_sequences,
            task=task,
            answer_extract=answer_extract,
        )
        sample_latency_s = None
        latency_s = None
        gpu_alloc_gb = None
        gpu_reserved_gb = None
        if torch.cuda.is_available():
            try:
                torch.cuda.synchronize()
            except Exception:
                pass
        if sample_start_t is not None:
            sample_latency_s = time.perf_counter() - sample_start_t
            latency_s = sample_latency_s
        if track_metrics:
            gpu_alloc_gb, gpu_reserved_gb = _read_cuda_peak_gb()
        if eval_mode == "summary":
            pred = (text or "").strip()
            ref = (answers[0] if answers else "").strip()
            summary_preds.append(pred)
            summary_refs.append(ref)
            total += 1
            if sample_latency_s is not None:
                latency_sum_s += sample_latency_s
                latency_count += 1
                print(
                    f"[eval][time] {total} | sample={sample_latency_s:.3f}s | "
                    f"avg={latency_sum_s/latency_count:.3f}s"
                )

            response_tokens = _safe_len_tokens(tokenizer, text)
            total_tokens = prompt_tok_len + response_tokens
            if resp_f:
                rec = {
                    "idx": total,
                    "dataset": args.dataset,
                    "split": args.split,
                    "task": task,
                    "model_repo": str(args.best_dir),
                    "model_name": args.model_name,
                    "is_backbone": bool(args.backbone),
                    "question": q,
                    "documents": doc_parts,
                    "document": doc,
                    "responses": [{"text": pred, "raw_text": text}],
                    "answers": [ref],
                    "em": None,
                    "f1": None,
                    "is_correct": None,
                    "replay_module": str(getattr(args, "replay_module", "none")),
                    "replay_per_layers": int(getattr(args, "replay_per_layers", -1)),
                    "prune_method": str(getattr(args, "prune_method", "none")),
                    "prune_keep_layers": int(getattr(args, "prune_keep_layers", 0)),
                    "prune_keep_strategy": str(getattr(args, "prune_keep_strategy", "lower")),
                    "structured_gate_path": str(getattr(args, "structured_gate_path", "")),
                    "structured_gate_threshold": float(getattr(args, "structured_gate_threshold", 0.5)),
                    "doc_tokens": doc_tok_len,
                    "doc_count": doc_count,
                    "question_tokens": question_tok_len,
                    "prompt_tokens": prompt_tok_len,
                    "response_tokens": response_tokens,
                    "latency_s": latency_s,
                    "gpu_peak_alloc_gb": gpu_alloc_gb,
                    "gpu_peak_reserved_gb": gpu_reserved_gb,
                }
                resp_f.write(json.dumps(_responses_jsonl_record(args.dataset, rec), ensure_ascii=True) + "\n")
            if results_writer:
                results_writer.writerow({
                    "idx": total,
                    "dataset": args.dataset,
                    "split": args.split,
                    "task": task,
                    "model_repo": str(args.best_dir),
                    "model_name": args.model_name,
                    "is_backbone": int(bool(args.backbone)),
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
                    "doc_count": doc_count,
                    "doc_tokens": doc_tok_len,
                    "question_tokens": question_tok_len,
                    "prompt_tokens": prompt_tok_len,
                    "response_tokens": response_tokens,
                    "total_tokens": total_tokens,
                    "doc_chars": doc_chars,
                    "question_chars": question_chars,
                    "response_chars": len(text or ""),
                    "em": "",
                    "f1": "",
                    "is_correct": "",
                    "latency_s": latency_s,
                    "gpu_peak_alloc_gb": gpu_alloc_gb,
                    "gpu_peak_reserved_gb": gpu_reserved_gb,
                })

            if args.log_every and total % int(args.log_every) == 0:
                print(
                    f"[eval] {total} | summary samples collected\n"
                    f"Doc tokens: {doc_tok_len}\n"
                    f"Question: {q}\n"
                    f"Reference: {ref[:200]}\n"
                    f"Predict: {pred[:200]}\n"
                )
            _maybe_empty_cache(empty_cache_each_sample)
            continue

        code_eval = None
        if eval_mode == "code":
            metadata = _bigcodebench_metadata(answers)
            if int(getattr(args, "bigcodebench_run_tests", 0) or 0):
                code_eval = run_bigcodebench_tests(
                    text,
                    metadata,
                    int(getattr(args, "bigcodebench_timeout", 10) or 10),
                )
                pred = str(code_eval.get("code") or "").strip()
                em = int(bool(code_eval.get("passed")))
                f1 = float(em)
            else:
                pred = _prepare_bigcodebench_code(text, metadata)
                code_eval = {
                    "passed": None,
                    "skipped": True,
                    "reason": "set --bigcodebench_run_tests 1 to execute raw BigCodeBench unit tests",
                    "code": pred,
                }
                em = None
                f1 = None
            gold_answers = [str(answers[0] if answers else "").strip()]
            task_id = str(metadata.get("task_id") or "").strip()
            entry_point = str(metadata.get("entry_point") or "").strip()
            best_gt = f"{task_id} entry_point={entry_point}".strip()
        elif eval_mode == "math":
            pred = extract_boxed_only(text)
            pred_norm = normalize_math(pred)
            gold_answers = [extract_math_final(gt) for gt in answers]
            gold_norms = [normalize_math(gt) for gt in gold_answers if gt]
            em = int(pred_norm in gold_norms) if gold_norms else 0
            f1 = float(em)
            best_gt = gold_answers[0] if gold_answers else ""
        elif eval_mode == "choice":
            pred = extract_choice_answer(text)
            gold_answers = [_normalize_choice_label(gt) for gt in answers]
            gold_answers = [gt for gt in gold_answers if gt]
            em = int(pred in gold_answers) if gold_answers else 0
            f1 = float(em)
            best_gt = gold_answers[0] if gold_answers else ""
        elif eval_mode == "longbench_v1":
            pred = (text or "").strip()
            gold_answers = [str(gt).strip() for gt in answers if str(gt).strip()]
            f1, best_gt = score_longbench_v1(pred, gold_answers, sample_metadata)
            em = None
        elif dataset == "sniah":
            pred = extract_boxed_only(text)
            gold_answers = [str(gt).strip() for gt in answers if isinstance(gt, str) and gt.strip()]
            if not gold_answers:
                gold_answers = [str(gt).strip() for gt in answers if gt is not None]
            if not gold_answers:
                best_gt, em, f1 = "", 0, 0.0
            else:
                scored = [(gt, exact_match(pred, gt), f1_score(pred, gt)) for gt in gold_answers]
                best_gt, best_em, best_f1 = max(scored, key=lambda t: (int(t[1]), float(t[2])))
                em = max(int(m) for _gt, m, _f in scored)
                f1 = max(float(f) for _gt, _m, f in scored)
        else:
            pred = extract_answer(text, args.answer_extract)
            gold_answers = [extract_answer(gt, "boxed") for gt in answers]
            scored = [(gt, exact_match(pred, gt), f1_score(pred, gt)) for gt in gold_answers]
            best_gt, best_em, best_f1 = max(scored, key=lambda t: (int(t[1]), float(t[2])))
            em = max(int(m) for _gt, m, _f in scored)
            f1 = max(float(f) for _gt, _m, f in scored)

        if eval_mode == "longbench_v1":
            f1_sum += float(f1 if f1 is not None else 0.0)
            scored_total += 1
            update_longbench_v1_buckets(longbench_v1_buckets, sample_metadata, f1)
        elif em is not None:
            em_sum += float(em)
            f1_sum += float(f1 if f1 is not None else 0.0)
            scored_total += 1
        total += 1
        if sample_latency_s is not None:
            latency_sum_s += sample_latency_s
            latency_count += 1
            print(
                f"[eval][time] {total} | sample={sample_latency_s:.3f}s | "
                f"avg={latency_sum_s/latency_count:.3f}s"
            )

        response_tokens = _safe_len_tokens(tokenizer, text)
        if cot_text is not None:
            response_tokens += _safe_len_tokens(tokenizer, cot_text)
        total_tokens = prompt_tok_len + response_tokens
        if resp_f:
            response_record = {"text": pred, "raw_text": text}
            if cot_text is not None:
                response_record["cot_text"] = cot_text
            rec = {
                "idx": total,
                "dataset": args.dataset,
                "split": args.split,
                "task": task,
                "model_repo": str(args.best_dir),
                "model_name": args.model_name,
                "is_backbone": bool(args.backbone),
                "question": q,
                "documents": doc_parts,
                "document": doc,
                "responses": [response_record],
                "answers": gold_answers,
                "em": em,
                "f1": f1,
                "is_correct": int(em) if em is not None else None,
                "code_eval": code_eval,
                "replay_module": str(getattr(args, "replay_module", "none")),
                "replay_per_layers": int(getattr(args, "replay_per_layers", -1)),
                "prune_method": str(getattr(args, "prune_method", "none")),
                "prune_keep_layers": int(getattr(args, "prune_keep_layers", 0)),
                "prune_keep_strategy": str(getattr(args, "prune_keep_strategy", "lower")),
                "structured_gate_path": str(getattr(args, "structured_gate_path", "")),
                "structured_gate_threshold": float(getattr(args, "structured_gate_threshold", 0.5)),
                "doc_tokens": doc_tok_len,
                "doc_count": doc_count,
                "question_tokens": question_tok_len,
                "prompt_tokens": prompt_tok_len,
                "response_tokens": response_tokens,
                "longbench_subtask": str(sample_metadata.get("longbench_subtask", "")),
                "longbench_length": sample_metadata.get("longbench_length", ""),
                "latency_s": latency_s,
                "gpu_peak_alloc_gb": gpu_alloc_gb,
                "gpu_peak_reserved_gb": gpu_reserved_gb,
            }
            resp_f.write(json.dumps(_responses_jsonl_record(args.dataset, rec), ensure_ascii=True) + "\n")
        if results_writer:
            results_writer.writerow({
                "idx": total,
                "dataset": args.dataset,
                "split": args.split,
                "task": task,
                "model_repo": str(args.best_dir),
                "model_name": args.model_name,
                "is_backbone": int(bool(args.backbone)),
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
                "doc_count": doc_count,
                "doc_tokens": doc_tok_len,
                "question_tokens": question_tok_len,
                "prompt_tokens": prompt_tok_len,
                "response_tokens": response_tokens,
                "total_tokens": total_tokens,
                "doc_chars": doc_chars,
                "question_chars": question_chars,
                "response_chars": len(text or ""),
                "longbench_subtask": str(sample_metadata.get("longbench_subtask", "")),
                "longbench_length": sample_metadata.get("longbench_length", ""),
                "em": "" if em is None else em,
                "f1": "" if f1 is None else f1,
                "is_correct": "" if em is None else int(em),
                "latency_s": latency_s,
                "gpu_peak_alloc_gb": gpu_alloc_gb,
                "gpu_peak_reserved_gb": gpu_reserved_gb,
            })

        if args.log_every and total % int(args.log_every) == 0:
            predict_text = pred
            if eval_mode == "code":
                predict_text = pred[:1200] + ("..." if len(pred) > 1200 else "")
            em_display = "NA" if em is None else str(int(em))
            f1_display = "NA" if f1 is None else f"{f1:.4f}"
            em_avg_display = "NA" if scored_total <= 0 else f"{em_sum/scored_total:.4f}"
            f1_avg_display = "NA" if scored_total <= 0 else f"{f1_sum/scored_total:.4f}"
            if eval_mode == "longbench_v1":
                em_display = "NA"
                em_avg_display = "NA"
            print(
                f"[eval] {total} | em={em_display} | f1={f1_display} | "
                f"EM={em_avg_display} | F1={f1_avg_display}\n"
                f"Doc tokens: {doc_tok_len}\n"
                f"Question: {q}\n"
                f"Gold: {best_gt}\n"
                f"Predict: {predict_text}\n"
            )
        _maybe_empty_cache(empty_cache_each_sample)

    if total == 0:
        raise RuntimeError("No eval samples found. Check dataset/split.")

    if eval_mode == "summary":
        bleu = compute_bleu(summary_preds, summary_refs)
        bert = compute_bertscore(
            summary_preds,
            summary_refs,
            model_type=args.bertscore_model,
            lang=args.bertscore_lang,
            rescale_with_baseline=bool(int(args.bertscore_rescale)),
        )
        print(json.dumps({
            "dataset": args.dataset,
            "split": args.split,
            "count": total,
            "bleu": bleu,
            "bertscore_precision": bert.get("precision", 0.0),
            "bertscore_recall": bert.get("recall", 0.0),
            "bertscore_f1": bert.get("f1", 0.0),
            "avg_latency_s": (latency_sum_s / latency_count) if latency_count > 0 else None,
            "best_dir": str(args.best_dir),
            "lower_upper_position": getattr(args, "lower_upper_position", "compact"),
        }, indent=2))
    else:
        em_avg = em_sum / scored_total if scored_total > 0 else None
        f1_avg = f1_sum / scored_total if scored_total > 0 else None
        payload = {
            "dataset": args.dataset,
            "split": args.split,
            "count": total,
            "scored_count": scored_total,
            "em": em_avg,
            "f1": f1_avg,
            "avg_latency_s": (latency_sum_s / latency_count) if latency_count > 0 else None,
            "best_dir": str(args.best_dir),
            "lower_upper_position": getattr(args, "lower_upper_position", "compact"),
        }
        if eval_mode == "longbench_v1":
            payload["em"] = None
            payload["longbench_v1"] = summarize_longbench_v1_buckets(longbench_v1_buckets)
        print(json.dumps(payload, indent=2))

    if resp_f is not None:
        resp_f.close()
    if results_f is not None:
        results_f.close()


if __name__ == "__main__":
    main()
