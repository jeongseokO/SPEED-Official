#!/usr/bin/env python
"""Benchmark TTFT, TPOT, and estimated KV memory for prefill methods.

The POP path follows arXiv:2602.03295: prune deep layers only for the
prefill tokens x_1...x_{N-1}, still materialize KV for pruned layers via
their K/V projections, and process x_N as the first full decode step.

The SwiftKV path uses the official Snowflake ArcticTraining implementation.
For speed-only benchmarking, it can instantiate the official SwiftKV
architecture with random weights and an explicit num_key_value_layers setting,
so checkpoint availability does not block TTFT/TPOT/KV-memory measurement.
Its HF benchmark path wraps generate with a greedy SwiftKV prefill loop so
prefix tokens only run through the first K full blocks, then materialize upper
layer KV from the K-layer hidden state with optional AcrossKV grouping.
"""

from __future__ import annotations

import gc
import contextlib
import csv
import importlib.util
import json
import math
import os
import statistics
import sys
import time
import types
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import torch

try:
    import pandas as pd
except Exception:  # pragma: no cover
    pd = None

try:
    import matplotlib.pyplot as plt
except Exception:  # pragma: no cover
    plt = None

from transformers import AutoConfig, AutoTokenizer
try:
    from transformers.cache_utils import DynamicCache
except Exception:  # pragma: no cover
    DynamicCache = None
try:
    from transformers.masking_utils import create_causal_mask
except Exception:  # pragma: no cover
    create_causal_mask = None

SCRIPT_DIR = Path(__file__).resolve().parent
REPO = SCRIPT_DIR.parent
SRC_DIR = REPO / "src"
PACKAGE_DIR = SRC_DIR / "speed"
for search_path in (SRC_DIR, PACKAGE_DIR, REPO):
    if str(search_path) not in sys.path:
        sys.path.insert(0, str(search_path))

from speed.speed_inference import load_speed_model
from speed.speed_utils.structured_prompt import (
    build_structured_prompt_segments,
    normalize_prompt_messages,
    tokens_from_messages,
)



def env_bool(name: str, default: bool = False) -> bool:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return bool(default)
    return raw.strip().lower() in {"1", "true", "yes", "on", "y"}


def env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return int(default)
    return int(raw)


def normalize_speed_upper_targets(raw: Any = None) -> tuple[str, ...]:
    order = ("bos", "system", "user", "assistant")
    if raw is None:
        items = ["bos", "assistant"]
    elif isinstance(raw, str):
        items = raw.replace(";", ",").replace("|", ",").replace("+", ",").replace(" ", ",").split(",")
    else:
        items = list(raw)
    selected: set[str] = set()
    for item in items:
        key = str(item or "").strip().lower()
        if key in {"", "none", "off"}:
            continue
        if key == "all":
            selected.update(order)
            continue
        aliases = {"beginning": "bos", "sys": "system", "usr": "user", "prompt": "user", "ast": "assistant"}
        key = aliases.get(key, key)
        if key not in order:
            raise ValueError("SPEED_UPPER_TARGETS must contain only bos,system,user,assistant, or all.")
        selected.add(key)
    if not selected:
        selected.update(("bos", "assistant"))
    return tuple(target for target in order if target in selected)


@contextlib.contextmanager
def temporary_env(overrides: dict[str, str]):
    old_values = {key: os.environ.get(key) for key in overrides}
    os.environ.update({key: str(value) for key, value in overrides.items()})
    try:
        yield
    finally:
        for key, old_value in old_values.items():
            if old_value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = old_value


def set_cache_defaults() -> str:
    cache_root = os.environ.get("SPEED_CACHE_ROOT") or str(Path.home() / ".cache" / "speed")
    os.environ.setdefault("SPEED_CACHE_ROOT", cache_root)
    os.environ.setdefault("SPEED_HOME", cache_root)
    hf_home = os.environ.get("HF_HOME") or f"{cache_root}/huggingface"
    os.environ.setdefault("HF_HOME", hf_home)
    hf_hub_cache = os.environ.get("HF_HUB_CACHE") or f"{hf_home}/hub"
    os.environ.setdefault("HF_HUB_CACHE", hf_hub_cache)
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", hf_hub_cache)
    os.environ.setdefault("HF_DATASETS_CACHE", f"{hf_home}/datasets")
    os.environ.setdefault("HF_MODULES_CACHE", f"{hf_home}/modules")
    os.environ.setdefault("HF_ASSETS_CACHE", f"{hf_home}/assets")
    os.environ.setdefault("HF_XET_CACHE", f"{hf_home}/xet")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    return hf_hub_cache


HF_CACHE_DIR = set_cache_defaults()
RUN_TAG = os.environ.get("BENCH_RUN_TAG", datetime.now().strftime("%Y%m%d_%H%M%S"))
OUTPUT_DIR = Path(os.environ.get("BENCH_OUTPUT_DIR", str(REPO / "benchmark_outputs" / RUN_TAG)))
PREFILL_TOKEN_COUNTS = [
    int(x)
    for x in os.environ.get("BENCH_PREFILL_TOKEN_COUNTS", "1024,2048,4096,8192,16384,32768,65536,131072").split(",")
    if x.strip()
]
GENERATE_TOKENS = env_int("BENCH_GENERATE_TOKENS", 128)
WARMUP_RUNS = env_int("BENCH_WARMUP_RUNS", 2)
WARMUP_NEW_TOKENS = env_int("BENCH_WARMUP_NEW_TOKENS", min(16, GENERATE_TOKENS))
WARMUP_EACH_PREFILL = env_bool("BENCH_WARMUP_EACH_PREFILL", False)
MEASURE_REPEATS = env_int("BENCH_MEASURE_REPEATS", 5)
SAVE_INCREMENTAL = env_bool("BENCH_SAVE_INCREMENTAL", True)
BENCH_SEED = env_int("BENCH_SEED", 0)
DEVICE = os.environ.get("BENCH_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
DTYPE = os.environ.get("BENCH_DTYPE", "auto")
ATTN_IMPL = os.environ.get("ATTN_IMPL", "sdpa")
TRUST_REMOTE_CODE = env_bool("TRUST_REMOTE_CODE", True)
LOCAL_FILES_ONLY = env_bool("LOCAL_FILES_ONLY", False)
BENCH_BACKEND = os.environ.get("BENCH_BACKEND", "hf").strip().lower()
VLLM_USE_INSTALLED = env_bool("BENCH_VLLM_USE_INSTALLED", False)
VLLM_TENSOR_PARALLEL_SIZE = env_int("BENCH_VLLM_TENSOR_PARALLEL_SIZE", 1)
VLLM_GPU_MEMORY_UTILIZATION = float(os.environ.get("BENCH_VLLM_GPU_MEMORY_UTILIZATION", "0.8"))
VLLM_DTYPE = os.environ.get("BENCH_VLLM_DTYPE", DTYPE)
VLLM_ENFORCE_EAGER = env_bool("BENCH_VLLM_ENFORCE_EAGER", True)
VLLM_ENABLE_CHUNKED_PREFILL = env_bool("BENCH_VLLM_ENABLE_CHUNKED_PREFILL", False)
VLLM_MAX_NUM_BATCHED_TOKENS = env_int("BENCH_VLLM_MAX_NUM_BATCHED_TOKENS", 0)
VLLM_MAX_NUM_SEQS = env_int("BENCH_VLLM_MAX_NUM_SEQS", 0)
VLLM_MAX_MODEL_LEN = env_int("BENCH_VLLM_MAX_MODEL_LEN", 0)
VLLM_BATCH_SIZE = env_int("BENCH_VLLM_BATCH_SIZE", 1)
VLLM_POSITION_MODE = os.environ.get("BENCH_VLLM_POSITION_MODE", "compact")
VLLM_ATTENTION_BACKEND = os.environ.get(
    "BENCH_VLLM_ATTENTION_BACKEND",
    os.environ.get("SPEED_VLLM_ATTENTION_BACKEND", ""),
).strip()

SPEED_MODEL = os.environ.get(
    "SPEED_MODEL_LOCATION",
    os.environ.get("SPEED_MODEL_LOCATION", str(REPO / "IT_models" / "base_sft_speed_k24")),
)
MODELING_PATH = os.environ.get(
    "SPEED_MODELING_PATH",
    os.environ.get("SPEED_MODELING_PATH", str(PACKAGE_DIR / "modeling" / "modeling_speed_llama.py")),
)

SPEED_KEEP_LAYERS = env_int(
    "BENCH_SPEED_KEEP_LAYERS",
    env_int("BENCH_SPEED_KEEP_LAYERS", 24),
)
BENCH_SPEED_CONTIGUOUS_KV_CACHE = env_bool("BENCH_SPEED_CONTIGUOUS_KV_CACHE", False)
BENCH_SPEED_ASSISTANT_FAST_PATH = env_bool("BENCH_SPEED_ASSISTANT_FAST_PATH", True)
POP_KEEP_LAYERS = env_int("BENCH_POP_KEEP_LAYERS", 24)
SWIFTKV_REQUIRED_KV_LAYERS = env_int("BENCH_SWIFTKV_KEY_VALUE_LAYERS", 24)
SWIFTKV_GROUP_SIZE = env_int("BENCH_SWIFTKV_GROUP_SIZE", 2)
SWIFTKV_SPEED_ONLY_RANDOM_INIT = env_bool("SWIFTKV_SPEED_ONLY_RANDOM_INIT", True)
SWIFTKV_ALLOW_LAYER_MISMATCH = env_bool("BENCH_SWIFTKV_ALLOW_LAYER_MISMATCH", False)
SWIFTKV_MODEL = os.environ.get("SWIFTKV_MODEL_LOCATION", "")
SWIFTKV_ARCTIC_PROJECT = os.environ.get("SWIFTKV_ARCTIC_PROJECT", "")

PREFILL_ATTN = os.environ.get("PREFILL_ATTN", "causal")
SPEED_UPPER_TARGETS = normalize_speed_upper_targets(os.environ.get("SPEED_UPPER_TARGETS", "bos,assistant"))
NO_UPPER_ATTN = env_bool("NO_UPPER_ATTN", False)
SEE_PAST_ASSISTANT = env_bool("SPEED_SEE_PAST_ASSISTANT", env_bool("SPEED_SEE_PAST_ASSISTANT", False))
REPLAY_MODULE = os.environ.get("REPLAY_MODULE", "none")
REPLAY_PER_LAYERS = env_int("REPLAY_PER_LAYERS", -1)
NUM_SUFFIX_SPECIALS = env_int("NUM_SUFFIX_SPECIALS", 0)

METHOD_NAMES = [
    x.strip()
    for x in os.environ.get(
        "BENCH_METHODS",
        "vanilla,speed_16,speed_20,speed_24,speed_28",
    ).split(",")
    if x.strip()
]

RESULT_CSV = OUTPUT_DIR / "prefill_methods_ttft_tpot_kvmemory.csv"
RESULT_JSONL = OUTPUT_DIR / "prefill_methods_ttft_tpot_kvmemory.jsonl"
SUMMARY_CSV = OUTPUT_DIR / "prefill_methods_ttft_tpot_kvmemory_summary.csv"
TABLE_CSV = OUTPUT_DIR / "prefill_methods_ttft_tpot_kvmemory_mean_std_table.csv"
TABLE_MD = OUTPUT_DIR / "prefill_methods_ttft_tpot_kvmemory_mean_std_table.md"
PLOT_PNG = OUTPUT_DIR / "prefill_methods_ttft_tpot_kvmemory_1x3.png"
PLOT_PDF = OUTPUT_DIR / "prefill_methods_ttft_tpot_kvmemory_1x3.pdf"
PLOT_EPS = OUTPUT_DIR / "prefill_methods_ttft_tpot_kvmemory_1x3.eps"


@dataclass(frozen=True)
class MethodSpec:
    name: str
    label: str
    kind: str
    keep_layers: Optional[int] = None


VANILLA_METHOD = MethodSpec("vanilla", "Vanilla", "speed", None)

METHODS = {
    "vanilla": VANILLA_METHOD,
    "vanilla_speed_32": VANILLA_METHOD,
    "speed_16": MethodSpec("speed_16", "SPEED-16", "speed", 16),
    "speed_20": MethodSpec("speed_20", "SPEED-20", "speed", 20),
    "speed_24": MethodSpec("speed_24", "SPEED-24", "speed", 24),
    "speed_28": MethodSpec("speed_28", "SPEED-28", "speed", 28),
    "pop_24": MethodSpec("pop_24", "POP K=24", "pop", POP_KEEP_LAYERS),
    "swiftkv_24": MethodSpec("swiftkv_24", "SwiftKV K=24", "swiftkv", SWIFTKV_REQUIRED_KV_LAYERS),
}

SINGLE_TOKEN_CANDIDATES = (
    " latency",
    " token",
    " data",
    " context",
    " answer",
    " text",
    " word",
    " unit",
    " value",
    " field",
    " signal",
    " sample",
    " record",
    " layer",
    " model",
    " compute",
)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]
    return torch.cat((-x2, x1), dim=-1)


def safe_dynamic_cache(config):
    if DynamicCache is None:
        raise RuntimeError("transformers.cache_utils.DynamicCache is unavailable in this environment.")
    try:
        return DynamicCache(config=config)
    except TypeError:
        return DynamicCache()


def resolve_attn_impl(config) -> str:
    return str(
        getattr(config, "_attn_implementation", None)
        or getattr(config, "attn_implementation", None)
        or "eager"
    )


def cuda_sync() -> None:
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def resolve_torch_dtype(dtype: str):
    norm = str(dtype or "auto").strip().lower()
    if norm in {"bf16", "bfloat16"}:
        return torch.bfloat16
    if norm in {"fp16", "float16", "half"}:
        return torch.float16
    if norm in {"fp32", "float32"}:
        return torch.float32
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if torch.cuda.is_available():
        return torch.float16
    return torch.float32


def attn_kwargs() -> dict[str, Any]:
    if str(ATTN_IMPL or "auto") == "auto":
        return {}
    return {"attn_implementation": ATTN_IMPL}


def decoder_config(obj):
    cfg = getattr(obj, "config", obj)
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is not None and int(getattr(text_cfg, "num_hidden_layers", 0) or 0) > 0:
        return text_cfg
    return cfg


def decoder_num_hidden_layers(obj) -> int:
    return int(getattr(decoder_config(obj), "num_hidden_layers", 0) or 0)


def method_keep_layers(method: MethodSpec, obj) -> int:
    if method.keep_layers is not None:
        return int(method.keep_layers)
    n_layers = decoder_num_hidden_layers(obj)
    if n_layers <= 0:
        raise RuntimeError(f"Unable to infer decoder layer count for method={method.name!r}.")
    return int(n_layers)


def method_uses_speed_prefill(method: MethodSpec, obj) -> bool:
    return method.kind == "speed" and method_keep_layers(method, obj) < decoder_num_hidden_layers(obj)


def model_input_device(model) -> torch.device:
    try:
        return model.get_input_embeddings().weight.device
    except Exception:
        return next(model.parameters()).device


def use_local_vllm() -> None:
    local_vllm = REPO / "vllm"
    if local_vllm.is_dir() and str(local_vllm) not in sys.path:
        sys.path.insert(0, str(local_vllm))


def torch_version_tuple(raw: str) -> tuple[int, ...]:
    head = str(raw).split("+", 1)[0]
    parts: list[int] = []
    for item in head.split("."):
        digits = "".join(ch for ch in item if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def check_torch_for_local_vllm() -> None:
    required = (2, 11, 0)
    found = torch_version_tuple(torch.__version__)
    if found < required:
        raise RuntimeError(
            "Local patched vLLM requires torch>=2.11.0, but this interpreter has "
            f"torch {torch.__version__}. Activate the SPEED environment created by "
            "scripts/setup_env.sh."
        )


def chat_template_input_ids(tokenizer, messages) -> torch.Tensor:
    normalized = normalize_prompt_messages(messages)
    if not normalized:
        normalized = messages
    encoded = tokens_from_messages(
        tokenizer,
        normalized,
        device="cpu",
        add_generation_prompt=True,
    )
    if isinstance(encoded, torch.Tensor):
        return encoded
    if hasattr(encoded, "input_ids"):
        return encoded.input_ids
    if isinstance(encoded, dict) and "input_ids" in encoded:
        return encoded["input_ids"]
    raise TypeError(f"Unexpected chat template output type: {type(encoded)!r}")


def encode_messages(tokenizer, messages, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    input_ids = chat_template_input_ids(tokenizer, messages)
    if input_ids.dim() == 1:
        input_ids = input_ids.unsqueeze(0)
    input_ids = input_ids.to(device=device, dtype=torch.long)
    attention_mask = torch.ones_like(input_ids, device=device)
    return input_ids, attention_mask


def prompt_len(tokenizer, messages) -> int:
    ids = chat_template_input_ids(tokenizer, messages)
    return int(ids.numel() if ids.dim() == 1 else ids.shape[-1])


def find_append_unit(tokenizer, text: str) -> str:
    base_len = prompt_len(tokenizer, [{"role": "user", "content": text}])
    for cand in SINGLE_TOKEN_CANDIDATES:
        if len(tokenizer(cand, add_special_tokens=False).input_ids) != 1:
            continue
        new_len = prompt_len(tokenizer, [{"role": "user", "content": text + cand}])
        if new_len == base_len + 1:
            return cand
    raise RuntimeError("Could not find a one-token append unit for this tokenizer/context.")


def make_messages_for_prompt_tokens(tokenizer, target_prompt_tokens: int) -> tuple[list[dict[str, str]], dict[str, int]]:
    target = int(target_prompt_tokens)
    empty_messages = [{"role": "user", "content": ""}]
    empty_len = prompt_len(tokenizer, empty_messages)
    if target <= empty_len:
        raise ValueError(f"target_prompt_tokens={target} must be larger than chat-template overhead={empty_len}")

    unit = find_append_unit(tokenizer, "")
    lo, hi = 0, max(1, target - empty_len + 8)
    while prompt_len(tokenizer, [{"role": "user", "content": unit * hi}]) < target:
        hi *= 2

    best_n = 0
    while lo <= hi:
        mid = (lo + hi) // 2
        mid_len = prompt_len(tokenizer, [{"role": "user", "content": unit * mid}])
        if mid_len <= target:
            best_n = mid
            lo = mid + 1
        else:
            hi = mid - 1

    text = unit * best_n
    cur_len = prompt_len(tokenizer, [{"role": "user", "content": text}])
    guard = 0
    while cur_len < target:
        append_unit = find_append_unit(tokenizer, text)
        text += append_unit
        next_len = prompt_len(tokenizer, [{"role": "user", "content": text}])
        if next_len <= cur_len:
            raise RuntimeError(f"Prompt length did not increase: {cur_len} -> {next_len}")
        cur_len = next_len
        guard += 1
        if guard > 128:
            break

    messages = [{"role": "user", "content": text}]
    actual = prompt_len(tokenizer, messages)
    if actual != target:
        raise RuntimeError(f"Could not synthesize exact prompt length: target={target}, actual={actual}")
    info = {
        "target_prompt_tokens": target,
        "actual_prompt_tokens": actual,
        "empty_chat_template_tokens": empty_len,
        "user_content_tokens": len(tokenizer(text, add_special_tokens=False).input_ids),
    }
    return messages, info


PREPARED_PROMPT_KEYS = {
    "messages",
    "input_ids",
    "attention_mask",
    "structured_prompt_segments",
    "speed_prompt_bundle",
}


def speed_segment_counts_from_segments(segments: dict[str, Any]) -> dict[str, int]:
    system_upper_ids, user_speed_ids = _split_prompt_for_upper_targets(
        segments["system_ids"],
        segments["user_ids"],
        SPEED_UPPER_TARGETS,
    )
    return {
        "prefill_system_tokens": int(system_upper_ids.size(1)),
        "prefill_user_tokens": int(user_speed_ids.size(1)),
        "prefill_assistant_tokens": int(segments["assistant_prefill_ids"].size(1)),
    }


def prompt_public_metadata(entry: dict[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in entry.items()
        if key not in PREPARED_PROMPT_KEYS and not isinstance(value, torch.Tensor)
    }


def _split_prompt_for_upper_targets(
    system_ids: torch.Tensor,
    user_ids: torch.Tensor,
    speed_upper_targets: Any,
) -> tuple[torch.Tensor, torch.Tensor]:
    targets = set(normalize_speed_upper_targets(speed_upper_targets))
    if "assistant" not in targets:
        raise ValueError("SPEED benchmark requires 'assistant' in SPEED_UPPER_TARGETS.")
    empty_system = system_ids[:, :0]
    empty_user = user_ids[:, :0]
    system_len = int(system_ids.size(1))
    user_len = int(user_ids.size(1))
    if "user" in targets:
        if system_len > 0 and ("bos" not in targets or "system" not in targets):
            raise ValueError("SPEED benchmark requires bos,system,user,assistant for user upper targets.")
        upper = torch.cat([system_ids, user_ids], dim=1) if user_len > 0 else system_ids
        return upper, empty_user
    if "system" in targets:
        if system_len > 0 and "bos" not in targets:
            raise ValueError("SPEED benchmark cannot select system without bos.")
        return system_ids, user_ids
    if "bos" in targets:
        if system_len <= 1:
            return system_ids, user_ids
        return system_ids[:, :1], torch.cat([system_ids[:, 1:], user_ids], dim=1)
    return empty_system, torch.cat([system_ids, user_ids], dim=1) if system_len > 0 else user_ids


def build_prompt_bank(
    tokenizer,
    *,
    device: torch.device,
    include_structured_segments: bool,
) -> dict[int, dict[str, Any]]:
    bank = {}
    for target in PREFILL_TOKEN_COUNTS:
        messages, info = make_messages_for_prompt_tokens(tokenizer, target)
        input_ids, attention_mask = encode_messages(tokenizer, messages, device)
        entry = {
            "messages": messages,
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            **info,
        }
        if include_structured_segments:
            segments = build_structured_prompt_segments(
                tokenizer,
                messages,
                prompt_add_generation_prompt=True,
                device=device,
            )
            if not torch.equal(segments["prompt_ids"].to(device=input_ids.device), input_ids):
                raise RuntimeError(
                    "Prepared structured prompt ids differ from the benchmark input_ids; "
                    "the efficiency benchmark requires identical prompts across methods."
                )
            entry["structured_prompt_segments"] = segments
            entry["speed_prompt_bundle"] = {}
            entry.update(speed_segment_counts_from_segments(segments))
        bank[int(target)] = entry
        print("prompt", target, "->", info)
    return bank


def load_speed_runtime_model():
    model, tokenizer = load_speed_model(
        SPEED_MODEL,
        speed_modeling_path=MODELING_PATH,
        dtype=DTYPE,
        device=DEVICE,
        attn_impl=ATTN_IMPL,
        attn_implementation=None if ATTN_IMPL == "auto" else ATTN_IMPL,
        _attn_implementation=None if ATTN_IMPL == "auto" else ATTN_IMPL,
        trust_remote_code=TRUST_REMOTE_CODE,
        cache_dir=HF_CACHE_DIR,
        local_files_only=LOCAL_FILES_ONLY,
        force_custom_modeling=True,
        num_specials=NUM_SUFFIX_SPECIALS,
        speed_generate=True,
        speed_layers=SPEED_KEEP_LAYERS,
        speed_attn=PREFILL_ATTN,
        speed_no_upper_attn=NO_UPPER_ATTN,
        speed_see_past_assistant=SEE_PAST_ASSISTANT,
        speed_replay_module=REPLAY_MODULE,
        speed_last_layer_module=REPLAY_MODULE,
        speed_replay_per_layers=REPLAY_PER_LAYERS,
        speed_seed_mode="prefill_header",
    )
    model.eval()
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"
    attach_pop_generate(model)
    attach_speed_bench_generate(model)
    return model, tokenizer


class ConfigOnlyModel:
    def __init__(self, config):
        self.config = config


def vllm_attention_backend() -> str | None:
    requested = str(VLLM_ATTENTION_BACKEND or "").strip()
    if requested and requested.lower() not in {"auto", "default", "none"}:
        return requested
    return None


def load_vllm_runtime_model(method: MethodSpec):
    if method.kind not in {"speed"} and method.name != "vanilla":
        raise ValueError(f"BENCH_BACKEND=vllm supports vanilla and speed_* methods, not {method.name!r}.")
    if not VLLM_USE_INSTALLED:
        use_local_vllm()
        check_torch_for_local_vllm()

    from vllm import LLM
    from vllm import SamplingParams
    from speed.vllm_speed.inference import (
        prepare_vllm_speed_tokenizer_and_hf_overrides,
        prepare_vllm_tokenizer_and_hf_overrides,
        register_vllm_speed_models,
    )

    tokenizer = AutoTokenizer.from_pretrained(
        SPEED_MODEL,
        cache_dir=HF_CACHE_DIR,
        trust_remote_code=TRUST_REMOTE_CODE,
        local_files_only=LOCAL_FILES_ONLY,
        use_fast=True,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    config = AutoConfig.from_pretrained(
        SPEED_MODEL,
        cache_dir=HF_CACHE_DIR,
        trust_remote_code=TRUST_REMOTE_CODE,
        local_files_only=LOCAL_FILES_ONLY,
    )

    if method_uses_speed_prefill(method, config):
        tokenizer, tokenizer_name, hf_overrides = prepare_vllm_speed_tokenizer_and_hf_overrides(
            tokenizer,
            SPEED_MODEL,
            lower_k=method_keep_layers(method, config),
            trust_remote_code=TRUST_REMOTE_CODE,
            allow_download=not LOCAL_FILES_ONLY,
            log_prefix="[bench-vllm-speed]",
        )
        architecture = "SpeedLlamaForCausalLM"
    else:
        tokenizer, tokenizer_name, hf_overrides = prepare_vllm_tokenizer_and_hf_overrides(
            tokenizer,
            SPEED_MODEL,
            architecture="LlamaForCausalLM",
            trust_remote_code=TRUST_REMOTE_CODE,
            allow_download=not LOCAL_FILES_ONLY,
            log_prefix="[bench-vllm-vanilla]",
        )
        architecture = "LlamaForCausalLM"

    max_model_len = VLLM_MAX_MODEL_LEN or (max(PREFILL_TOKEN_COUNTS) + int(GENERATE_TOKENS))
    # Appendix D counts prompt and continuation separately. Give the 128K prompt
    # room for its 128 generated tokens while keeping the checkpoint's RoPE scaling.
    if max_model_len > config.max_position_embeddings:
        hf_overrides["max_position_embeddings"] = int(max_model_len)
    kwargs: dict[str, Any] = {
        "model": SPEED_MODEL,
        "tokenizer": tokenizer_name,
        "trust_remote_code": False,
        "dtype": VLLM_DTYPE,
        "tensor_parallel_size": int(VLLM_TENSOR_PARALLEL_SIZE),
        "gpu_memory_utilization": float(VLLM_GPU_MEMORY_UTILIZATION),
        "enforce_eager": bool(VLLM_ENFORCE_EAGER),
        "enable_chunked_prefill": bool(VLLM_ENABLE_CHUNKED_PREFILL),
        "enable_prefix_caching": False,
        "disable_log_stats": False,
        "hf_overrides": hf_overrides,
        "max_model_len": int(max_model_len),
    }
    if int(VLLM_MAX_NUM_BATCHED_TOKENS) > 0:
        kwargs["max_num_batched_tokens"] = int(VLLM_MAX_NUM_BATCHED_TOKENS)
    if int(VLLM_MAX_NUM_SEQS) > 0:
        kwargs["max_num_seqs"] = int(VLLM_MAX_NUM_SEQS)
    attention_backend = vllm_attention_backend()
    if attention_backend:
        kwargs["attention_backend"] = attention_backend
    if architecture == "SpeedLlamaForCausalLM":
        register_vllm_speed_models()

    print(
        "[bench-vllm] loading",
        {
            "method": method.name,
            "architecture": architecture,
            "model": SPEED_MODEL,
            "tokenizer": tokenizer_name,
            "max_model_len": int(max_model_len),
        },
        flush=True,
    )
    llm = LLM(**kwargs)
    return llm, tokenizer, ConfigOnlyModel(config), SamplingParams


def _swiftkv_project_parent(path: str) -> Optional[str]:
    if not path:
        candidates = [
            "/tmp/arctictraining_swiftkv/projects",
            str(REPO / "external" / "ArcticTraining" / "projects"),
        ]
    else:
        candidates = [path]
    for cand in candidates:
        p = Path(cand).expanduser().resolve()
        if (p / "swiftkv" / "models" / "llama" / "modeling_llama_swiftkv.py").is_file():
            return str(p)
        if p.name == "swiftkv" and (p / "models" / "llama" / "modeling_llama_swiftkv.py").is_file():
            return str(p.parent)
    return None


def configure_swiftkv_speed_only(config) -> None:
    num_layers = int(getattr(config, "num_hidden_layers", 0) or 0)
    num_kv_layers = int(SWIFTKV_REQUIRED_KV_LAYERS)
    group_size = int(SWIFTKV_GROUP_SIZE)
    if not (0 < num_kv_layers <= num_layers):
        raise ValueError(f"BENCH_SWIFTKV_KEY_VALUE_LAYERS={num_kv_layers} is invalid for {num_layers} layers")
    if group_size <= 0:
        raise ValueError(f"BENCH_SWIFTKV_GROUP_SIZE must be positive, got {group_size}")
    if (num_layers - num_kv_layers) % group_size != 0:
        raise ValueError(
            f"SwiftKV requires (num_hidden_layers - num_key_value_layers) % key_value_group_size == 0; "
            f"got ({num_layers} - {num_kv_layers}) % {group_size}"
        )
    config.swiftkv = True
    config.num_key_value_layers = num_kv_layers
    config.key_value_group_size = group_size


def _load_module_from_path(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, file_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module {module_name} from {file_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def load_swiftkv_llama_classes(project_parent: str):
    llama_dir = Path(project_parent) / "swiftkv" / "models" / "llama"
    config_path = llama_dir / "configuration_llama_swiftkv.py"
    modeling_path = llama_dir / "modeling_llama_swiftkv.py"
    if not config_path.is_file() or not modeling_path.is_file():
        raise FileNotFoundError(f"Could not find SwiftKV Llama files under {llama_dir}")

    package_name = "_swiftkv_llama_direct"
    package = types.ModuleType(package_name)
    package.__path__ = [str(llama_dir)]
    sys.modules[package_name] = package

    config_module = _load_module_from_path(f"{package_name}.configuration_llama_swiftkv", config_path)
    modeling_module = _load_module_from_path(f"{package_name}.modeling_llama_swiftkv", modeling_path)
    return config_module.LlamaSwiftKVConfig, modeling_module.LlamaSwiftKVForCausalLM


def load_swiftkv_official_model():
    if not SWIFTKV_MODEL:
        raise RuntimeError("SwiftKV benchmarking requires SWIFTKV_MODEL_LOCATION to be set.")
    project_parent = _swiftkv_project_parent(SWIFTKV_ARCTIC_PROJECT)
    if project_parent is None:
        raise RuntimeError(
            "SwiftKV requires official ArcticTraining sources. "
            "Clone https://github.com/snowflakedb/ArcticTraining and set "
            "SWIFTKV_ARCTIC_PROJECT=external/ArcticTraining/projects."
        )
    print(f"[SwiftKV] loading official Llama SwiftKV classes from {project_parent}", flush=True)
    LlamaSwiftKVConfig, LlamaSwiftKVForCausalLM = load_swiftkv_llama_classes(project_parent)

    print(f"[SwiftKV] loading config: {SWIFTKV_MODEL}", flush=True)
    config = LlamaSwiftKVConfig.from_pretrained(
        SWIFTKV_MODEL,
        cache_dir=HF_CACHE_DIR,
        local_files_only=LOCAL_FILES_ONLY,
        trust_remote_code=TRUST_REMOTE_CODE,
    )
    print(f"[SwiftKV] loading tokenizer: {SWIFTKV_MODEL}", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(
        SWIFTKV_MODEL,
        cache_dir=HF_CACHE_DIR,
        trust_remote_code=TRUST_REMOTE_CODE,
        local_files_only=LOCAL_FILES_ONLY,
        use_fast=True,
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    if SWIFTKV_SPEED_ONLY_RANDOM_INIT:
        configure_swiftkv_speed_only(config)
        dtype = resolve_torch_dtype(DTYPE)
        print(
            "[SwiftKV] instantiating random-init architecture "
            f"(layers={config.num_hidden_layers}, K={config.num_key_value_layers}, "
            f"group={config.key_value_group_size}, dtype={dtype})",
            flush=True,
        )
        old_default_dtype = torch.get_default_dtype()
        torch.set_default_dtype(dtype)
        try:
            model = LlamaSwiftKVForCausalLM(config)
        finally:
            torch.set_default_dtype(old_default_dtype)
        print(f"[SwiftKV] moving model to {DEVICE}", flush=True)
        model.to(device=DEVICE, dtype=dtype).eval().swiftkv(True)
        attach_swiftkv_generate(model)
        print(
            "SwiftKV speed-only mode: using official architecture with random weights "
            f"(K={config.num_key_value_layers}, group={config.key_value_group_size}).",
            flush=True,
        )
        return model, tokenizer

    actual_kv_layers = int(getattr(config, "num_key_value_layers", config.num_hidden_layers))
    if actual_kv_layers != int(SWIFTKV_REQUIRED_KV_LAYERS) and not SWIFTKV_ALLOW_LAYER_MISMATCH:
        raise RuntimeError(
            f"SwiftKV checkpoint has num_key_value_layers={actual_kv_layers}, "
            f"but this benchmark was asked to run K={SWIFTKV_REQUIRED_KV_LAYERS}. "
            "Use the default SWIFTKV_SPEED_ONLY_RANDOM_INIT=1 for speed-only K=24 benchmarking, "
            "or set BENCH_SWIFTKV_ALLOW_LAYER_MISMATCH=1 only if you want to label the actual checkpoint honestly."
        )
    actual_group = int(getattr(config, "key_value_group_size", 1) or 1)
    if actual_group != int(SWIFTKV_GROUP_SIZE) and not SWIFTKV_ALLOW_LAYER_MISMATCH:
        raise RuntimeError(
            f"SwiftKV checkpoint has key_value_group_size={actual_group}, "
            f"but this benchmark was asked to run 2-way AcrossKV group={SWIFTKV_GROUP_SIZE}. "
            "Use SWIFTKV_SPEED_ONLY_RANDOM_INIT=1 for architecture-only group control, "
            "or set BENCH_SWIFTKV_ALLOW_LAYER_MISMATCH=1 only if you want to label the actual checkpoint honestly."
        )
    print(f"[SwiftKV] loading checkpoint weights: {SWIFTKV_MODEL}", flush=True)
    model = LlamaSwiftKVForCausalLM.from_pretrained(
        SWIFTKV_MODEL,
        config=config,
        cache_dir=HF_CACHE_DIR,
        trust_remote_code=TRUST_REMOTE_CODE,
        local_files_only=LOCAL_FILES_ONLY,
        torch_dtype=resolve_torch_dtype(DTYPE),
        **attn_kwargs(),
    )
    print(f"[SwiftKV] moving checkpoint model to {DEVICE}", flush=True)
    model.to(DEVICE).eval().swiftkv(True)
    attach_swiftkv_generate(model)
    return model, tokenizer


def release_model(*objects) -> None:
    for obj in objects:
        if obj is None:
            continue
        try:
            if isinstance(obj, dict):
                obj.clear()
                continue
            if isinstance(obj, list):
                obj.clear()
                continue
            if hasattr(obj, "to") and callable(getattr(obj, "to")):
                obj.to("cpu")
        except Exception as exc:
            print(f"[release_model] warning: failed to move object to CPU: {exc}")
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
        torch.cuda.synchronize()


def reset_benchmark_environment(device: Optional[torch.device] = None) -> None:
    torch.manual_seed(BENCH_SEED)
    gc.collect()
    if not torch.cuda.is_available():
        return
    torch.cuda.manual_seed_all(BENCH_SEED)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()
    if isinstance(device, torch.device) and device.type == "cuda":
        try:
            torch.cuda.reset_peak_memory_stats(device=device)
            torch.cuda.reset_accumulated_memory_stats(device=device)
        except Exception:
            pass
    torch.cuda.synchronize()


def kv_bytes_per_token_per_layer(model) -> int:
    cfg = decoder_config(model)
    hidden_size = int(getattr(cfg, "hidden_size", 0) or 0)
    num_heads = int(getattr(cfg, "num_attention_heads", 0) or 0)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads) or num_heads or 0)
    head_dim = int(getattr(cfg, "head_dim", 0) or 0)
    if head_dim <= 0:
        head_dim = hidden_size // max(num_heads, 1)
    dtype = None
    try:
        dtype = next(model.parameters()).dtype
    except Exception:
        pass
    dtype_bytes = torch.empty((), dtype=dtype or resolve_torch_dtype(DTYPE)).element_size()
    return int(2 * num_kv_heads * head_dim * dtype_bytes)


def estimate_prompt_kv_memory_gb(model, method: MethodSpec, prompt_entry: dict[str, Any], prompt_tokens: int) -> float:
    cfg = decoder_config(model)
    n_layers = decoder_num_hidden_layers(model)
    layer_token_bytes = kv_bytes_per_token_per_layer(model)
    if method.kind == "speed":
        keep = max(0, min(method_keep_layers(method, model), n_layers))
        if keep >= n_layers:
            total = n_layers * int(prompt_tokens) * layer_token_bytes
        else:
            segments = prompt_entry.get("structured_prompt_segments")
            if not isinstance(segments, dict):
                raise RuntimeError("SPEED benchmark requires prepared structured_prompt_segments.")
            segment_counts = speed_segment_counts_from_segments(segments)
            system_tokens = int(segment_counts.get("prefill_system_tokens", 0) or 0)
            user_tokens = int(segment_counts.get("prefill_user_tokens", 0) or 0)
            assistant_tokens = int(segment_counts.get("prefill_assistant_tokens", 0) or 0)
            specials = min(int(getattr(model, "speed_num_specials", getattr(cfg, "speed_num_specials", 0)) or 0), user_tokens)
            lower_tokens = system_tokens + user_tokens + assistant_tokens
            upper_tokens = system_tokens + assistant_tokens + specials
            total = (keep * lower_tokens + (n_layers - keep) * upper_tokens) * layer_token_bytes
    elif method.kind == "swiftkv":
        num_kv_layers = int(getattr(cfg, "num_key_value_layers", n_layers) or n_layers)
        group = max(1, int(getattr(cfg, "key_value_group_size", 1) or 1))
        unique_kv_layers = min(num_kv_layers, n_layers)
        if n_layers > num_kv_layers:
            unique_kv_layers += math.ceil((n_layers - num_kv_layers) / group)
        total = unique_kv_layers * int(prompt_tokens) * layer_token_bytes
    else:
        # POP still leaves a complete prompt KV cache for full-model decode.
        total = n_layers * int(prompt_tokens) * layer_token_bytes
    return float(total / 2**30)


def _flop_dims(model) -> dict[str, int]:
    cfg = decoder_config(model)
    hidden_size = int(getattr(cfg, "hidden_size", 0) or 0)
    num_heads = int(getattr(cfg, "num_attention_heads", 0) or 0)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads) or num_heads or 0)
    head_dim = int(getattr(cfg, "head_dim", 0) or 0)
    if head_dim <= 0 and hidden_size > 0 and num_heads > 0:
        head_dim = hidden_size // num_heads
    return {
        "num_layers": decoder_num_hidden_layers(model),
        "hidden_size": hidden_size,
        "intermediate_size": int(getattr(cfg, "intermediate_size", 4 * hidden_size) or 0),
        "vocab_size": int(getattr(cfg, "vocab_size", 0) or 0),
        "num_heads": num_heads,
        "num_kv_heads": num_kv_heads,
        "head_dim": head_dim,
    }


def _valid_flop_dims(dims: dict[str, int]) -> bool:
    return all(int(dims.get(key, 0) or 0) > 0 for key in ("num_layers", "hidden_size", "intermediate_size", "vocab_size", "num_heads", "num_kv_heads", "head_dim"))


def _attn_layer_flops(dims: dict[str, int], query_len: int, kv_len: int, *, include_kv_proj: bool = True) -> float:
    q = int(query_len)
    k = int(kv_len)
    h = int(dims["hidden_size"])
    n_heads = int(dims["num_heads"])
    n_kv_heads = int(dims["num_kv_heads"])
    head_dim = int(dims["head_dim"])
    q_dim = n_heads * head_dim
    kv_dim = n_kv_heads * head_dim
    mac = 2.0
    q_proj = mac * q * h * q_dim
    kv_proj = mac * 2 * q * h * kv_dim if include_kv_proj else 0.0
    qk = mac * n_heads * q * k * head_dim
    softmax = 4.0 * n_heads * q * k
    av = mac * n_heads * q * k * head_dim
    out_proj = mac * q * q_dim * h
    return float(q_proj + kv_proj + qk + softmax + av + out_proj)


def _mlp_layer_flops(dims: dict[str, int], seq_len: int) -> float:
    h = int(dims["hidden_size"])
    inter = int(dims["intermediate_size"])
    s = int(seq_len)
    mac = 2.0
    return float(mac * s * h * (2 * inter) + s * inter + mac * s * inter * h)


def _full_layer_flops(dims: dict[str, int], query_len: int, kv_len: int, *, include_kv_proj: bool = True) -> float:
    return _attn_layer_flops(dims, query_len, kv_len, include_kv_proj=include_kv_proj) + _mlp_layer_flops(dims, query_len)


def _kv_projection_flops(dims: dict[str, int], seq_len: int) -> float:
    h = int(dims["hidden_size"])
    kv_dim = int(dims["num_kv_heads"]) * int(dims["head_dim"])
    return float(2.0 * 2 * int(seq_len) * h * kv_dim)


def _lm_head_flops(dims: dict[str, int], tokens: int = 1) -> float:
    return float(2.0 * int(tokens) * int(dims["hidden_size"]) * int(dims["vocab_size"]))


def _swiftkv_unique_kv_layers(model, n_layers: int) -> int:
    cfg = getattr(model, "config", None)
    num_kv_layers = int(getattr(cfg, "num_key_value_layers", n_layers) or n_layers)
    group = max(1, int(getattr(cfg, "key_value_group_size", 1) or 1))
    unique = min(num_kv_layers, n_layers)
    if n_layers > num_kv_layers:
        unique += math.ceil((n_layers - num_kv_layers) / group)
    return max(0, min(int(unique), int(n_layers)))


def _swiftkv_upper_group_count(model, n_layers: int) -> int:
    cfg = getattr(model, "config", None)
    num_kv_layers = max(0, min(int(getattr(cfg, "num_key_value_layers", n_layers) or n_layers), int(n_layers)))
    group = max(1, int(getattr(cfg, "key_value_group_size", 1) or 1))
    return int(math.ceil(max(0, int(n_layers) - num_kv_layers) / group))


def _swiftkv_decode_step_flops(dims: dict[str, int], model, kv_len: int) -> float:
    n_layers = int(dims["num_layers"])
    keep = max(0, min(int(getattr(getattr(model, "config", None), "num_key_value_layers", n_layers) or n_layers), n_layers))
    upper_layers = max(0, n_layers - keep)
    upper_groups = _swiftkv_upper_group_count(model, n_layers)
    total = keep * _full_layer_flops(dims, 1, kv_len, include_kv_proj=True)
    total += upper_layers * _full_layer_flops(dims, 1, kv_len, include_kv_proj=False)
    total += upper_groups * _kv_projection_flops(dims, 1)
    return float(total)


def _speed_active_tokens(model, prompt_entry: dict[str, Any], prompt_tokens: int) -> tuple[int, int]:
    cfg = getattr(model, "config", None)
    segments = prompt_entry.get("structured_prompt_segments")
    if not isinstance(segments, dict):
        raise RuntimeError("SPEED benchmark requires prepared structured_prompt_segments.")
    segment_counts = speed_segment_counts_from_segments(segments)
    system_tokens = int(segment_counts.get("prefill_system_tokens", 0) or 0)
    user_tokens = int(segment_counts.get("prefill_user_tokens", 0) or 0)
    assistant_tokens = int(segment_counts.get("prefill_assistant_tokens", 0) or 0)
    specials = min(int(getattr(model, "speed_num_specials", getattr(cfg, "speed_num_specials", 0)) or 0), user_tokens)
    lower_tokens = system_tokens + user_tokens + assistant_tokens
    upper_tokens = system_tokens + assistant_tokens + specials
    if lower_tokens <= 0:
        lower_tokens = int(prompt_tokens)
    return max(0, int(lower_tokens)), max(0, int(upper_tokens))


def estimate_ttft_flops(model, method: MethodSpec, prompt_entry: dict[str, Any], prompt_tokens: int) -> float:
    dims = _flop_dims(model)
    if not _valid_flop_dims(dims):
        return math.nan
    n_layers = int(dims["num_layers"])
    prompt_tokens = int(prompt_tokens)
    if method.kind == "speed":
        keep = max(0, min(method_keep_layers(method, model), n_layers))
        if keep >= n_layers:
            total = n_layers * _full_layer_flops(dims, prompt_tokens, prompt_tokens)
        else:
            lower_tokens, upper_tokens = _speed_active_tokens(model, prompt_entry, prompt_tokens)
            total = keep * _full_layer_flops(dims, lower_tokens, lower_tokens)
            total += (n_layers - keep) * _full_layer_flops(dims, upper_tokens, upper_tokens)
        return float(total + _lm_head_flops(dims, 1))
    if method.kind == "pop":
        keep = max(0, min(int(method.keep_layers or 0), n_layers))
        prefix_tokens = max(0, prompt_tokens - 1)
        total = keep * _full_layer_flops(dims, prefix_tokens, prefix_tokens)
        total += (n_layers - keep) * _kv_projection_flops(dims, prefix_tokens)
        total += n_layers * _full_layer_flops(dims, 1, prompt_tokens)
        return float(total + _lm_head_flops(dims, 1))
    if method.kind == "swiftkv":
        keep = max(0, min(int(getattr(getattr(model, "config", None), "num_key_value_layers", n_layers) or n_layers), n_layers))
        prefix_tokens = max(0, prompt_tokens - 1)
        upper_groups = _swiftkv_upper_group_count(model, n_layers)
        total = keep * _full_layer_flops(dims, prefix_tokens, prefix_tokens, include_kv_proj=True)
        total += upper_groups * _kv_projection_flops(dims, prefix_tokens)
        total += _swiftkv_decode_step_flops(dims, model, prompt_tokens)
        return float(total + _lm_head_flops(dims, 1))
    return float(n_layers * _full_layer_flops(dims, prompt_tokens, prompt_tokens) + _lm_head_flops(dims, 1))


def estimate_decode_flops(
    model,
    method: MethodSpec,
    prompt_tokens: int,
    generated_tokens: int,
    prompt_entry: Optional[dict[str, Any]] = None,
) -> float:
    dims = _flop_dims(model)
    if not _valid_flop_dims(dims):
        return math.nan
    n_layers = int(dims["num_layers"])
    if generated_tokens <= 1:
        return 0.0
    lower_prompt_tokens = upper_prompt_tokens = int(prompt_tokens)
    if method.kind == "speed":
        keep = max(0, min(method_keep_layers(method, model), n_layers))
        if keep < n_layers and isinstance(prompt_entry, dict):
            lower_prompt_tokens, upper_prompt_tokens = _speed_active_tokens(model, prompt_entry, prompt_tokens)
    total = 0.0
    for generated_idx in range(1, int(generated_tokens)):
        kv_len = int(prompt_tokens) + generated_idx
        if method.kind == "swiftkv":
            total += _swiftkv_decode_step_flops(dims, model, kv_len)
        elif method.kind == "speed" and method_keep_layers(method, model) < n_layers:
            lower_kv_len = int(lower_prompt_tokens) + generated_idx
            upper_kv_len = int(upper_prompt_tokens) + generated_idx
            keep = max(0, min(method_keep_layers(method, model), n_layers))
            total += keep * _full_layer_flops(dims, 1, lower_kv_len, include_kv_proj=True)
            total += (n_layers - keep) * _full_layer_flops(dims, 1, upper_kv_len, include_kv_proj=True)
        else:
            total += n_layers * _full_layer_flops(dims, 1, kv_len, include_kv_proj=True)
        total += _lm_head_flops(dims, 1)
    return float(total)


def iter_kv_cache_tensors(past_key_values):
    if past_key_values is None:
        return
    if hasattr(past_key_values, "key_cache") and hasattr(past_key_values, "value_cache"):
        for cache_list in (past_key_values.key_cache, past_key_values.value_cache):
            for tensor in cache_list:
                if isinstance(tensor, torch.Tensor):
                    yield tensor
        return
    if hasattr(past_key_values, "layers"):
        for layer in past_key_values.layers:
            for attr in ("keys", "values", "key_cache", "value_cache", "key_states", "value_states"):
                tensor = getattr(layer, attr, None)
                if isinstance(tensor, torch.Tensor):
                    yield tensor
        return
    if isinstance(past_key_values, (tuple, list)):
        for layer in past_key_values:
            if isinstance(layer, (tuple, list)):
                for tensor in layer[:2]:
                    if isinstance(tensor, torch.Tensor):
                        yield tensor
            elif isinstance(layer, torch.Tensor):
                yield layer


def active_kv_cache_memory_gb(output) -> float:
    past_key_values = getattr(output, "past_key_values", None)
    if past_key_values is None and isinstance(output, dict):
        past_key_values = output.get("past_key_values")
    seen: set[tuple[Any, ...]] = set()
    total = 0
    for tensor in iter_kv_cache_tensors(past_key_values):
        if tensor.numel() <= 0:
            continue
        key = (
            str(tensor.device),
            str(tensor.dtype),
            int(tensor.data_ptr()),
            int(tensor.storage_offset()),
            tuple(int(x) for x in tensor.shape),
            tuple(int(x) for x in tensor.stride()),
        )
        if key in seen:
            continue
        seen.add(key)
        nbytes = int(tensor.numel() * tensor.element_size())
        total += nbytes
    return float(total / 2**30) if total > 0 else math.nan


class TTFTRecorderCriteria:
    def __init__(self, start_time: float, start_len: int):
        self.start_time = float(start_time)
        self.start_len = int(start_len)
        self.ttft_s = math.nan
        self.recorded = False

    def __call__(self, input_ids, scores, **kwargs) -> bool:
        if (not self.recorded) and input_ids is not None and int(input_ids.shape[1]) >= self.start_len + 1:
            cuda_sync()
            self.ttft_s = float(time.perf_counter() - self.start_time)
            self.recorded = True
        return False


def stopping_criteria_list(criteria):
    try:
        from transformers.generation import StoppingCriteriaList
    except Exception:
        from transformers.generation.stopping_criteria import StoppingCriteriaList
    return StoppingCriteriaList([criteria])


def extract_sequences(output):
    if isinstance(output, torch.Tensor):
        return output
    seq = getattr(output, "sequences", None)
    if seq is None and isinstance(output, dict):
        seq = output.get("sequences")
    if seq is None:
        raise TypeError(f"Could not extract sequences from generate output type {type(output)!r}")
    return seq


def _call_decoder_layer(layer, hidden_states: torch.Tensor, *layer_args, **kwargs):
    try:
        return layer(hidden_states, *layer_args, **kwargs)
    except TypeError as exc:
        if "past_key_value" not in kwargs:
            raise
        retry_kwargs = dict(kwargs)
        retry_kwargs["past_key_values"] = retry_kwargs.pop("past_key_value")
        try:
            return layer(hidden_states, *layer_args, **retry_kwargs)
        except TypeError:
            raise exc


def _alias_cache_layer(pkv, src_idx: int, dst_idx: int) -> bool:
    if src_idx == dst_idx or pkv is None:
        return False
    aliased = False
    if hasattr(pkv, "key_cache") and hasattr(pkv, "value_cache"):
        try:
            if len(pkv.key_cache) > dst_idx and len(pkv.value_cache) > dst_idx:
                pkv.key_cache[dst_idx] = pkv.key_cache[src_idx]
                pkv.value_cache[dst_idx] = pkv.value_cache[src_idx]
                aliased = True
        except Exception:
            pass
    if hasattr(pkv, "layers"):
        try:
            layers = pkv.layers
            if len(layers) > dst_idx:
                src_layer = layers[src_idx]
                dst_layer = layers[dst_idx]
                for attr in ("keys", "values", "key_cache", "value_cache", "key_states", "value_states"):
                    if hasattr(src_layer, attr) and hasattr(dst_layer, attr):
                        setattr(dst_layer, attr, getattr(src_layer, attr))
                        aliased = True
        except Exception:
            pass
    return aliased


def _swiftkv_project_to_cache(attn, raw_key_states: torch.Tensor, raw_value_states: torch.Tensor, position_embeddings):
    hidden_shape = (*raw_key_states.shape[:-1], -1, attn.head_dim)
    key_states = raw_key_states.view(hidden_shape).transpose(1, 2)
    value_states = raw_value_states.view(hidden_shape).transpose(1, 2)
    cos, sin = position_embeddings
    key_states = (key_states * cos.unsqueeze(1)) + (rotate_half(key_states) * sin.unsqueeze(1))
    return key_states, value_states


def _swiftkv_cache_update_kwargs(position_embeddings, cache_position):
    cos, sin = position_embeddings
    return {"sin": sin, "cos": cos, "cache_position": cache_position}


def attach_pop_generate(model) -> None:
    if bool(getattr(model, "_pop_generate_attached", False)):
        return
    orig_generate = model.generate

    @torch.inference_mode()
    def _pop_generate(self, *args, **kwargs):
        pop_generate = bool(kwargs.pop("pop_generate", False))
        keep_layers = int(kwargs.pop("pop_keep_layers", POP_KEEP_LAYERS))
        if not pop_generate:
            return orig_generate(*args, **kwargs)

        if args:
            if "input_ids" in kwargs:
                raise ValueError("POP generate received input_ids both positionally and by keyword.")
            input_ids = args[0]
            if len(args) > 1:
                raise ValueError("POP generate only supports input_ids as a positional argument.")
        else:
            input_ids = kwargs.get("input_ids")
        if not isinstance(input_ids, torch.Tensor):
            raise ValueError("POP generate requires input_ids.")
        if bool(kwargs.get("do_sample", False)):
            raise ValueError("POP speed benchmark generate supports greedy decoding only.")
        if kwargs.get("use_cache", True) is False:
            raise ValueError("POP generate requires use_cache=True.")

        device = model_input_device(self)
        if input_ids.device != device or input_ids.dtype != torch.long:
            input_ids = input_ids.to(device=device, dtype=torch.long)
            if args:
                args = (input_ids, *args[1:])
            else:
                kwargs["input_ids"] = input_ids
        if input_ids.size(1) < 2:
            raise ValueError("POP boundary handling requires at least two prompt tokens.")

        max_new_tokens = int(kwargs.get("max_new_tokens", 0) or 0)
        if max_new_tokens <= 0:
            max_length = kwargs.get("max_length")
            if max_length is None:
                max_new_tokens = GENERATE_TOKENS
            else:
                max_new_tokens = max(0, int(max_length) - int(input_ids.size(1)))
        return_dict = bool(kwargs.get("return_dict_in_generate", False))
        output_scores = bool(kwargs.get("output_scores", False))
        stopping_criteria = kwargs.get("stopping_criteria")

        def _should_stop(sequences_now: torch.Tensor, logits_now: torch.Tensor) -> bool:
            if stopping_criteria is None:
                return False
            try:
                result = stopping_criteria(sequences_now, logits_now)
            except TypeError:
                result = stopping_criteria(sequences_now, None)
            if isinstance(result, torch.Tensor):
                return bool(result.to(dtype=torch.bool).all().item())
            return bool(result)

        prompt_tokens = int(input_ids.shape[1])
        pkv = pop_prefill_cache(self, input_ids, keep_layers=keep_layers)
        boundary = input_ids[:, -1:]
        boundary_out = _full_decode_step(self, boundary, pkv, total_len=prompt_tokens)
        pkv = boundary_out.past_key_values
        logits = boundary_out.logits[:, -1, :]
        next_token = torch.argmax(logits, dim=-1, keepdim=True)
        generated = [next_token]
        scores = [logits.detach()] if output_scores else None
        sequences_now = torch.cat([input_ids, next_token], dim=1)
        if _should_stop(sequences_now, logits):
            sequences = sequences_now
        else:
            last_token = next_token
            for generated_count in range(1, int(max_new_tokens)):
                out = _full_decode_step(self, last_token, pkv, total_len=prompt_tokens + generated_count)
                pkv = out.past_key_values
                logits = out.logits[:, -1, :]
                last_token = torch.argmax(logits, dim=-1, keepdim=True)
                generated.append(last_token)
                if output_scores:
                    scores.append(logits.detach())
                sequences_now = torch.cat([input_ids, *generated], dim=1)
                if _should_stop(sequences_now, logits):
                    break
            sequences = sequences_now

        if not return_dict:
            return sequences
        from transformers.generation.utils import GenerateDecoderOnlyOutput

        return GenerateDecoderOnlyOutput(
            sequences=sequences,
            scores=tuple(scores) if output_scores and scores is not None else None,
            past_key_values=pkv,
        )

    model.generate = types.MethodType(_pop_generate, model)
    setattr(model, "_pop_generate_attached", True)


def attach_speed_bench_generate(model) -> None:
    if bool(getattr(model, "_speed_bench_generate_attached", False)):
        return
    orig_generate = model.generate
    with contextlib.suppress(Exception):
        core, output_head = _resolve_speed_bench_runtime(model)
        setattr(model, "_speed_bench_core", core)
        setattr(model, "_speed_bench_lm_head", output_head)

    @torch.inference_mode()
    def _speed_bench_generate(self, *args, **kwargs):
        bench_generate = bool(kwargs.pop("speed_bench_generate", False))
        keep_layers = int(kwargs.pop("speed_bench_layers", SPEED_KEEP_LAYERS))
        segments = kwargs.pop("structured_prompt_segments", None)
        prompt_bundle = kwargs.pop("speed_prompt_bundle", None)
        if not bench_generate:
            if isinstance(segments, dict):
                kwargs["structured_prompt_segments"] = segments
            if isinstance(prompt_bundle, dict):
                kwargs["speed_prompt_bundle"] = prompt_bundle
            return orig_generate(*args, **kwargs)

        if args:
            if "input_ids" in kwargs:
                raise ValueError("SPEED benchmark generate received input_ids both positionally and by keyword.")
            input_ids = args[0]
            if len(args) > 1:
                raise ValueError("SPEED benchmark generate only supports input_ids as a positional argument.")
        else:
            input_ids = kwargs.get("input_ids")
        if not isinstance(input_ids, torch.Tensor):
            raise ValueError("SPEED benchmark generate requires input_ids.")
        if not isinstance(segments, dict):
            raise ValueError("SPEED benchmark generate requires prepared structured_prompt_segments.")
        if bool(kwargs.get("do_sample", False)):
            raise ValueError("SPEED speed benchmark generate supports greedy decoding only.")
        if kwargs.get("use_cache", True) is False:
            raise ValueError("SPEED benchmark generate requires use_cache=True.")

        device = model_input_device(self)
        if input_ids.device != device or input_ids.dtype != torch.long:
            input_ids = input_ids.to(device=device, dtype=torch.long)
        if input_ids.size(1) < 2:
            raise ValueError("SPEED benchmark boundary handling requires at least two prompt tokens.")
        assistant_ids = segments.get("assistant_prefill_ids")
        if not isinstance(assistant_ids, torch.Tensor) or assistant_ids.numel() == 0:
            raise ValueError("SPEED benchmark generate requires non-empty assistant_prefill_ids.")

        max_new_tokens = int(kwargs.get("max_new_tokens", 0) or 0)
        if max_new_tokens <= 0:
            max_length = kwargs.get("max_length")
            if max_length is None:
                max_new_tokens = GENERATE_TOKENS
            else:
                max_new_tokens = max(0, int(max_length) - int(input_ids.size(1)))
        return_dict = bool(kwargs.get("return_dict_in_generate", False))
        output_scores = bool(kwargs.get("output_scores", False))
        stopping_criteria = kwargs.get("stopping_criteria")

        def _should_stop(sequences_now: torch.Tensor, logits_now: torch.Tensor) -> bool:
            if stopping_criteria is None:
                return False
            try:
                result = stopping_criteria(sequences_now, logits_now)
            except TypeError:
                result = stopping_criteria(sequences_now, None)
            if isinstance(result, torch.Tensor):
                return bool(result.to(dtype=torch.bool).all().item())
            return bool(result)

        pkv, S, U, logits = speed_bench_seed(
            self,
            segments,
            lower_k=keep_layers,
        )
        next_token = torch.argmax(logits, dim=-1, keepdim=True)
        generated = [next_token]
        scores = [logits.detach()] if output_scores else None
        sequences_now = torch.cat([input_ids, next_token], dim=1)
        if _should_stop(sequences_now, logits):
            sequences = sequences_now
        else:
            last_token = next_token
            for _generated_count in range(1, int(max_new_tokens)):
                out = speed_bench_decode_step(
                    self,
                    last_token,
                    pkv,
                    S=S,
                    U=U,
                    lower_k=keep_layers,
                )
                pkv = out.past_key_values or pkv
                logits = out.logits[:, -1, :]
                last_token = torch.argmax(logits, dim=-1, keepdim=True)
                generated.append(last_token)
                if output_scores:
                    scores.append(logits.detach())
                sequences_now = torch.cat([input_ids, *generated], dim=1)
                if _should_stop(sequences_now, logits):
                    break
            sequences = sequences_now

        if not return_dict:
            return sequences
        from transformers.generation.utils import GenerateDecoderOnlyOutput

        return GenerateDecoderOnlyOutput(
            sequences=sequences,
            scores=tuple(scores) if output_scores and scores is not None else None,
            past_key_values=pkv,
        )

    model.generate = types.MethodType(_speed_bench_generate, model)
    setattr(model, "_speed_bench_generate_attached", True)


def attach_swiftkv_generate(model) -> None:
    if bool(getattr(model, "_swiftkv_generate_attached", False)):
        return
    orig_generate = model.generate

    @torch.inference_mode()
    def _swiftkv_generate(self, *args, **kwargs):
        swiftkv_generate = bool(kwargs.pop("swiftkv_generate", False))
        keep_layers = int(kwargs.pop("swiftkv_keep_layers", getattr(self.config, "num_key_value_layers", SWIFTKV_REQUIRED_KV_LAYERS)))
        if not swiftkv_generate:
            return orig_generate(*args, **kwargs)

        if args:
            if "input_ids" in kwargs:
                raise ValueError("SwiftKV generate received input_ids both positionally and by keyword.")
            input_ids = args[0]
            if len(args) > 1:
                raise ValueError("SwiftKV generate only supports input_ids as a positional argument.")
        else:
            input_ids = kwargs.get("input_ids")
        if not isinstance(input_ids, torch.Tensor):
            raise ValueError("SwiftKV generate requires input_ids.")
        if bool(kwargs.get("do_sample", False)):
            raise ValueError("SwiftKV speed benchmark generate supports greedy decoding only.")
        if kwargs.get("use_cache", True) is False:
            raise ValueError("SwiftKV generate requires use_cache=True.")

        device = model_input_device(self)
        if input_ids.device != device or input_ids.dtype != torch.long:
            input_ids = input_ids.to(device=device, dtype=torch.long)
            if args:
                args = (input_ids, *args[1:])
            else:
                kwargs["input_ids"] = input_ids
        if input_ids.size(1) < 2:
            raise ValueError("SwiftKV boundary handling requires at least two prompt tokens.")

        max_new_tokens = int(kwargs.get("max_new_tokens", 0) or 0)
        if max_new_tokens <= 0:
            max_length = kwargs.get("max_length")
            if max_length is None:
                max_new_tokens = GENERATE_TOKENS
            else:
                max_new_tokens = max(0, int(max_length) - int(input_ids.size(1)))
        return_dict = bool(kwargs.get("return_dict_in_generate", False))
        output_scores = bool(kwargs.get("output_scores", False))
        stopping_criteria = kwargs.get("stopping_criteria")

        def _should_stop(sequences_now: torch.Tensor, logits_now: torch.Tensor) -> bool:
            if stopping_criteria is None:
                return False
            try:
                result = stopping_criteria(sequences_now, logits_now)
            except TypeError:
                result = stopping_criteria(sequences_now, None)
            if isinstance(result, torch.Tensor):
                return bool(result.to(dtype=torch.bool).all().item())
            return bool(result)

        prompt_tokens = int(input_ids.shape[1])
        pkv = swiftkv_prefill_cache(self, input_ids, keep_layers=keep_layers)
        boundary = input_ids[:, -1:]
        boundary_out = swiftkv_decode_step(self, boundary, pkv, total_len=prompt_tokens, keep_layers=keep_layers)
        pkv = boundary_out.past_key_values
        logits = boundary_out.logits[:, -1, :]
        next_token = torch.argmax(logits, dim=-1, keepdim=True)
        generated = [next_token]
        scores = [logits.detach()] if output_scores else None
        sequences_now = torch.cat([input_ids, next_token], dim=1)
        if _should_stop(sequences_now, logits):
            sequences = sequences_now
        else:
            last_token = next_token
            for generated_count in range(1, int(max_new_tokens)):
                out = swiftkv_decode_step(
                    self,
                    last_token,
                    pkv,
                    total_len=prompt_tokens + generated_count,
                    keep_layers=keep_layers,
                )
                pkv = out.past_key_values
                logits = out.logits[:, -1, :]
                last_token = torch.argmax(logits, dim=-1, keepdim=True)
                generated.append(last_token)
                if output_scores:
                    scores.append(logits.detach())
                sequences_now = torch.cat([input_ids, *generated], dim=1)
                if _should_stop(sequences_now, logits):
                    break
            sequences = sequences_now

        if not return_dict:
            return sequences
        from transformers.generation.utils import GenerateDecoderOnlyOutput

        return GenerateDecoderOnlyOutput(
            sequences=sequences,
            scores=tuple(scores) if output_scores and scores is not None else None,
            past_key_values=pkv,
        )

    model.generate = types.MethodType(_swiftkv_generate, model)
    setattr(model, "_swiftkv_generate_attached", True)


@torch.inference_mode()
def timed_generate_once(model, tokenizer, method: MethodSpec, prompt_entry: dict[str, Any], max_new_tokens: int) -> dict[str, Any]:
    device = model_input_device(model)
    input_ids = prompt_entry["input_ids"]
    attention_mask = prompt_entry["attention_mask"]
    if input_ids.device != device or attention_mask.device != device:
        raise RuntimeError("Prepared prompt tensors are not on the model input device.")
    prompt_tokens = int(input_ids.shape[1])
    ttft_rec = TTFTRecorderCriteria(start_time=0.0, start_len=prompt_tokens)

    gen_kwargs = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "max_new_tokens": int(max_new_tokens),
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id,
        "eos_token_id": -1,
        "return_dict_in_generate": True,
        "output_scores": False,
        "stopping_criteria": stopping_criteria_list(ttft_rec),
    }
    if method.kind == "speed":
        segments = prompt_entry.get("structured_prompt_segments")
        if not isinstance(segments, dict):
            raise RuntimeError("SPEED benchmark requires prepared structured_prompt_segments.")
        prompt_bundle = prompt_entry.get("speed_prompt_bundle")
        if not isinstance(prompt_bundle, dict):
            raise RuntimeError("SPEED benchmark requires a prepared prompt bundle.")
        gen_kwargs.update(
            {
                "structured_prompt_segments": segments,
                "speed_prompt_bundle": prompt_bundle,
            }
        )
        gen_kwargs.update(
            {
                "speed_bench_generate": True,
                "speed_bench_layers": method_keep_layers(method, model),
            }
        )
    elif method.kind == "pop":
        gen_kwargs.update(
            {
                "pop_generate": True,
                "pop_keep_layers": int(method.keep_layers or POP_KEEP_LAYERS),
            }
        )
    elif method.kind == "swiftkv":
        gen_kwargs.update(
            {
                "swiftkv_generate": True,
                "swiftkv_keep_layers": int(method.keep_layers or SWIFTKV_REQUIRED_KV_LAYERS),
            }
        )

    reset_benchmark_environment(device)
    start = time.perf_counter()
    ttft_rec.start_time = start
    env_overrides = {}
    if method.kind == "speed":
        env_overrides = {
            "SPEED_CONTIGUOUS_KV_CACHE": "1" if BENCH_SPEED_CONTIGUOUS_KV_CACHE else "0",
            "SPEED_ASSISTANT_FAST_PATH": "1" if BENCH_SPEED_ASSISTANT_FAST_PATH else "0",
        }
    with temporary_env(env_overrides):
        output = model.generate(**gen_kwargs)
    cuda_sync()
    total_s = float(time.perf_counter() - start)
    measured_active_kv_gb = active_kv_cache_memory_gb(output)

    sequences = extract_sequences(output)
    generated_tokens = int(sequences.shape[1] - prompt_tokens)
    total_cached_tokens = int(sequences.shape[1])
    active_kv_gb = measured_active_kv_gb
    if method.kind == "swiftkv":
        active_kv_gb = estimate_prompt_kv_memory_gb(model, method, prompt_entry, total_cached_tokens)
    ttft_s = float(ttft_rec.ttft_s) if math.isfinite(float(ttft_rec.ttft_s)) else math.nan
    decode_s = float(total_s - ttft_s) if math.isfinite(ttft_s) else math.nan
    tpot_s = float(decode_s / (generated_tokens - 1)) if decode_s > 0 and generated_tokens > 1 else math.nan
    output_throughput_tok_s = (
        float(generated_tokens / total_s) if total_s > 0 and generated_tokens > 0 else math.nan
    )
    ttft_flops = estimate_ttft_flops(model, method, prompt_entry, prompt_tokens)
    decode_flops = estimate_decode_flops(model, method, prompt_tokens, generated_tokens, prompt_entry)
    total_flops = float(ttft_flops + decode_flops) if math.isfinite(ttft_flops) and math.isfinite(decode_flops) else math.nan
    ttft_tflops_s = float(ttft_flops / ttft_s / 1e12) if ttft_s > 0 and math.isfinite(ttft_flops) else math.nan
    total_tflops_s = float(total_flops / total_s / 1e12) if total_s > 0 and math.isfinite(total_flops) else math.nan

    return {
        "backend": "hf",
        "method": method.name,
        "label": method.label,
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "requested_generate_tokens": int(max_new_tokens),
        "ttft_s": ttft_s,
        "ttft_ms": ttft_s * 1000.0 if math.isfinite(ttft_s) else math.nan,
        "total_time_s": total_s,
        "decode_time_s": decode_s,
        "tpot_s": tpot_s,
        "tpot_ms": tpot_s * 1000.0 if math.isfinite(tpot_s) else math.nan,
        "decode_throughput_tok_s": float(1.0 / tpot_s) if tpot_s > 0 else math.nan,
        "output_throughput_tok_s": output_throughput_tok_s,
        "active_kv_cache_memory_gb": active_kv_gb,
        "measured_active_kv_cache_memory_gb": measured_active_kv_gb,
        "prompt_kv_memory_gb_est": estimate_prompt_kv_memory_gb(model, method, prompt_entry, prompt_tokens),
        "ttft_flops_t": float(ttft_flops / 1e12) if math.isfinite(ttft_flops) else math.nan,
        "decode_flops_t": float(decode_flops / 1e12) if math.isfinite(decode_flops) else math.nan,
        "total_flops_t": float(total_flops / 1e12) if math.isfinite(total_flops) else math.nan,
        "ttft_tflops_s": ttft_tflops_s,
        "total_tflops_s": total_tflops_s,
    }


def metric_value(metrics, name: str):
    if metrics is None:
        return None
    if isinstance(metrics, dict):
        return metrics.get(name)
    return getattr(metrics, name, None)


def vllm_timing(output, generated_tokens: int, batch_elapsed_s: float) -> dict[str, float]:
    metrics = getattr(output, "metrics", None)
    arrival = metric_value(metrics, "arrival_time")
    first_latency = metric_value(metrics, "first_token_latency")
    first = metric_value(metrics, "first_token_time")
    if first is None:
        first = metric_value(metrics, "first_token_ts")
    finished = metric_value(metrics, "finished_time")
    if finished is None:
        finished = metric_value(metrics, "last_token_ts")

    latency_s = float(batch_elapsed_s)
    ttft_s = math.nan
    tpot_s = math.nan
    if first_latency is not None and float(first_latency) >= 0:
        ttft_s = float(first_latency)
    elif arrival is not None and metric_value(metrics, "first_token_time") is not None:
        ttft_s = max(0.0, float(first) - float(arrival))
    if arrival is not None and metric_value(metrics, "finished_time") is not None:
        latency_s = max(0.0, float(finished) - float(arrival))
    if first is not None and finished is not None and int(generated_tokens) > 1:
        tpot_s = max(0.0, float(finished) - float(first)) / max(1, int(generated_tokens) - 1)
    elif int(generated_tokens) > 1 and math.isfinite(ttft_s):
        tpot_s = max(0.0, float(latency_s) - float(ttft_s)) / max(1, int(generated_tokens) - 1)
    if (not math.isfinite(latency_s) or latency_s <= 0.0) and math.isfinite(ttft_s) and math.isfinite(tpot_s):
        latency_s = float(ttft_s + tpot_s * max(0, int(generated_tokens) - 1))
    return {"latency_s": latency_s, "ttft_s": ttft_s, "tpot_s": tpot_s}


def vllm_generated_token_count(output) -> int:
    candidates = getattr(output, "outputs", None)
    if not candidates:
        return 0
    token_ids = getattr(candidates[0], "token_ids", None)
    if token_ids is None:
        return 0
    return int(len(token_ids))


def timed_vllm_generate_once(
    llm,
    tokenizer,
    model_info,
    sampling_params_cls,
    method: MethodSpec,
    prompt_entry: dict[str, Any],
    max_new_tokens: int,
) -> dict[str, Any]:
    sampling_kwargs = {
        "max_tokens": int(max_new_tokens),
        "temperature": 0.0,
        "ignore_eos": True,
        "skip_special_tokens": True,
    }
    batch_size = max(1, int(VLLM_BATCH_SIZE))
    if method_uses_speed_prefill(method, model_info):
        from speed.vllm_speed.inference import build_vllm_speed_batch

        prompts, sampling_params, encodings = build_vllm_speed_batch(
            tokenizer,
            [prompt_entry["messages"] for _ in range(batch_size)],
            lower_k=method_keep_layers(method, model_info),
            position_mode=VLLM_POSITION_MODE,
            speed_upper_targets=SPEED_UPPER_TARGETS,
            **sampling_kwargs,
        )
        prompt_tokens = int(len(encodings[0].input_ids))
        upper_prompt_tokens = int(encodings[0].upper_target_mask.sum())
        lower_layers = method_keep_layers(method, model_info)
    else:
        input_ids = prompt_entry["input_ids"]
        prompt_token_ids = input_ids[0].detach().cpu().tolist()
        prompts = [{"prompt_token_ids": prompt_token_ids} for _ in range(batch_size)]
        sampling_params = [
            sampling_params_cls(**sampling_kwargs) for _ in range(batch_size)
        ]
        prompt_tokens = int(input_ids.shape[1])
        upper_prompt_tokens = prompt_tokens
        lower_layers = decoder_num_hidden_layers(model_info)

    reset_benchmark_environment()
    start = time.perf_counter()
    outputs = llm.generate(prompts, sampling_params, use_tqdm=False)
    cuda_sync()
    batch_elapsed_s = float(time.perf_counter() - start)
    generated_counts = [vllm_generated_token_count(output) for output in outputs]
    generated_tokens = int(generated_counts[0]) if generated_counts else 0
    total_generated_tokens = int(sum(generated_counts))
    timings = [
        vllm_timing(output, count, batch_elapsed_s)
        for output, count in zip(outputs, generated_counts)
    ]
    ttft_vals = [
        float(timing["ttft_s"])
        for timing in timings
        if math.isfinite(float(timing["ttft_s"]))
    ]
    tpot_vals = [
        float(timing["tpot_s"])
        for timing in timings
        if math.isfinite(float(timing["tpot_s"]))
    ]
    latency_vals = [
        float(timing["latency_s"])
        for timing in timings
        if math.isfinite(float(timing["latency_s"]))
    ]
    ttft_s = float(statistics.fmean(ttft_vals)) if ttft_vals else math.nan
    tpot_s = float(statistics.fmean(tpot_vals)) if tpot_vals else math.nan
    total_s = (
        float(timings[0]["latency_s"])
        if batch_size == 1 and timings
        else float(batch_elapsed_s)
    )
    decode_s = float(total_s - ttft_s) if math.isfinite(ttft_s) else math.nan
    output_throughput_tok_s = (
        float(total_generated_tokens / total_s)
        if total_s > 0 and total_generated_tokens > 0
        else math.nan
    )
    layers = decoder_num_hidden_layers(model_info)
    bytes_per_slot = kv_bytes_per_token_per_layer(model_info)
    prompt_slots = lower_layers * prompt_tokens + (layers - lower_layers) * upper_prompt_tokens
    per_request_kv_est_gb = prompt_slots * bytes_per_slot / (1024 ** 3)
    prompt_kv_est_gb = per_request_kv_est_gb * batch_size
    # Appendix D counts the logical KV footprint of the entire fixed continuation.
    continuation_kv_gib = total_generated_tokens * layers * bytes_per_slot / (1024 ** 3)
    logical_active_kv_gib = prompt_kv_est_gb + continuation_kv_gib
    ttft_flops = (
        estimate_ttft_flops(model_info, method, prompt_entry, prompt_tokens)
        * batch_size
    )
    decode_flops = (
        estimate_decode_flops(model_info, method, prompt_tokens, generated_tokens, prompt_entry)
        * batch_size
    )
    total_flops = float(ttft_flops + decode_flops) if math.isfinite(ttft_flops) and math.isfinite(decode_flops) else math.nan
    ttft_tflops_s = float(ttft_flops / ttft_s / 1e12) if ttft_s > 0 and math.isfinite(ttft_flops) else math.nan
    total_tflops_s = float(total_flops / total_s / 1e12) if total_s > 0 and math.isfinite(total_flops) else math.nan

    return {
        "backend": "vllm",
        "method": method.name,
        "label": method.label,
        "batch_size": int(batch_size),
        "prompt_tokens": prompt_tokens,
        "generated_tokens": generated_tokens,
        "total_generated_tokens": total_generated_tokens,
        "requested_generate_tokens": int(max_new_tokens),
        "ttft_s": ttft_s,
        "ttft_ms": ttft_s * 1000.0 if math.isfinite(ttft_s) else math.nan,
        "total_time_s": total_s,
        "decode_time_s": decode_s,
        "tpot_s": tpot_s,
        "tpot_ms": tpot_s * 1000.0 if math.isfinite(tpot_s) else math.nan,
        "decode_throughput_tok_s": float(1.0 / tpot_s) if tpot_s > 0 else math.nan,
        "output_throughput_tok_s": output_throughput_tok_s,
        "active_kv_cache_memory_gb": logical_active_kv_gib,
        "logical_active_kv_gib_estimate": logical_active_kv_gib,
        "upper_prompt_tokens_per_request": upper_prompt_tokens,
        "measured_active_kv_cache_memory_gb": math.nan,
        "prompt_kv_memory_gb_est": prompt_kv_est_gb,
        "prompt_kv_memory_gb_est_per_request": per_request_kv_est_gb,
        "max_request_latency_s": max(latency_vals) if latency_vals else math.nan,
        "ttft_flops_t": float(ttft_flops / 1e12) if math.isfinite(ttft_flops) else math.nan,
        "decode_flops_t": float(decode_flops / 1e12) if math.isfinite(decode_flops) else math.nan,
        "total_flops_t": float(total_flops / 1e12) if math.isfinite(total_flops) else math.nan,
        "ttft_tflops_s": ttft_tflops_s,
        "total_tflops_s": total_tflops_s,
    }


def _layer_out_hidden(layer_out):
    if isinstance(layer_out, tuple):
        return layer_out[0]
    return layer_out


def _causal_mask_for_prefill(core, hidden_states, attention_mask, cache_position, position_ids, pkv):
    attn_impl = resolve_attn_impl(core.config)
    if attn_impl == "flash_attention_2":
        return None
    if create_causal_mask is None:
        raise RuntimeError("transformers.masking_utils.create_causal_mask is unavailable.")
    return create_causal_mask(
        config=core.config,
        input_embeds=hidden_states,
        attention_mask=attention_mask,
        cache_position=cache_position,
        past_key_values=pkv,
        position_ids=position_ids,
    )


def _speed_core(model):
    candidates = [model]
    with contextlib.suppress(Exception):
        base = model.get_base_model()
        candidates.append(base)
    for cand in list(candidates):
        inner = getattr(cand, "model", None)
        if inner is not None:
            candidates.append(inner)
    for cand in candidates:
        if hasattr(cand, "tri_build_caches") and hasattr(cand, "tri_forward_assistant"):
            return cand
        if hasattr(cand, "speed_prefill_cache") and hasattr(cand, "speed_forward_assistant"):
            return cand
    raise RuntimeError(
        "SPEED benchmark could not find tri_build_caches/tri_forward_assistant "
        "or speed_prefill_cache/speed_forward_assistant."
    )


def _speed_model_attr(model, name: str):
    candidates = [model]
    with contextlib.suppress(Exception):
        candidates.append(model.get_base_model())
    for cand in list(candidates):
        inner = getattr(cand, "model", None)
        if inner is not None:
            candidates.append(inner)
    for cand in candidates:
        value = getattr(cand, name, None)
        if value is not None:
            return value
    return None


def _resolve_speed_bench_runtime(model):
    core = _speed_core(model)
    output_head = _speed_model_attr(model, "lm_head")
    if output_head is None:
        raise RuntimeError("SPEED benchmark could not find lm_head.")
    return core, output_head


def _speed_bench_runtime(model):
    core = getattr(model, "_speed_bench_core", None)
    output_head = getattr(model, "_speed_bench_lm_head", None)
    if core is None or output_head is None:
        core, output_head = _resolve_speed_bench_runtime(model)
        with contextlib.suppress(Exception):
            setattr(model, "_speed_bench_core", core)
            setattr(model, "_speed_bench_lm_head", output_head)
    return core, output_head


@torch.inference_mode()
def speed_bench_seed(model, segments: dict[str, Any], *, lower_k: int):
    if bool(NO_UPPER_ATTN):
        raise RuntimeError("SPEED benchmark fast path expects NO_UPPER_ATTN=0.")
    replay_mode = str(REPLAY_MODULE or "none").strip().lower()
    replay_mode = {
        "": "none",
        "off": "none",
        "disabled": "none",
        "disable": "none",
        "self-attention": "self",
        "self_attention": "self",
        "selfattn": "self",
        "self_attn": "self",
        "cross-attention": "cross",
        "cross_attention": "cross",
        "crossattn": "cross",
        "cross_attn": "cross",
    }.get(replay_mode, replay_mode)
    if replay_mode != "none" and int(REPLAY_PER_LAYERS) != 0:
        raise RuntimeError("Direct SPEED benchmark seed supports REPLAY_MODULE=none or REPLAY_PER_LAYERS=0.")
    required = ("system_ids", "user_ids", "assistant_prefill_ids")
    missing = [key for key in required if not isinstance(segments.get(key), torch.Tensor)]
    if missing:
        raise RuntimeError(f"SPEED benchmark missing segment tensors: {missing}")
    core, output_head = _speed_bench_runtime(model)
    system_ids = segments["system_ids"]
    user_ids = segments["user_ids"]
    assistant_ids = segments["assistant_prefill_ids"]
    system_upper_ids, user_speed_ids = _split_prompt_for_upper_targets(system_ids, user_ids, SPEED_UPPER_TARGETS)
    if hasattr(core, "tri_build_caches") and hasattr(core, "tri_forward_assistant"):
        pkv, S, U = core.tri_build_caches(
            system_ids=system_upper_ids,
            user_ids=user_speed_ids,
            lower_k=int(lower_k),
            prefill_mode="lower",
            prefill_attn=str(PREFILL_ATTN),
        )
        out = core.tri_forward_assistant(
            assistant_ids=assistant_ids,
            lower_k=int(lower_k),
            pkv=pkv,
            S=int(S),
            U=int(U),
            write_cache=True,
            prefill_mode="lower",
            no_upper_attn=False,
            align_cache_position_to_layer_past=False,
            replay_module=str(REPLAY_MODULE),
            replay_per_layers=int(REPLAY_PER_LAYERS),
        )
        pkv = out.past_key_values or pkv
        last_hidden = out.last_hidden_state
    else:
        S = int(system_upper_ids.size(1))
        U = int(user_speed_ids.size(1))
        pkv, last_hidden = core.speed_prefill_cache(
            system_ids=system_upper_ids,
            user_ids=user_speed_ids,
            assistant_ids=assistant_ids,
            lower_k=int(lower_k),
            prefill_mode="lower",
            prefill_attn=str(PREFILL_ATTN),
            return_last_assistant_hidden=True,
        )
    if not isinstance(last_hidden, torch.Tensor) or last_hidden.numel() == 0:
        raise RuntimeError("SPEED benchmark did not receive assistant last hidden state.")
    logits = output_head(last_hidden[:, -1:, :])[:, -1, :].to(torch.float32)
    return pkv, int(S), int(U), logits


@torch.inference_mode()
def speed_bench_decode_step(model, token_ids: torch.LongTensor, pkv, *, S: int, U: int, lower_k: int):
    core, output_head = _speed_bench_runtime(model)
    if hasattr(core, "tri_forward_assistant"):
        out = core.tri_forward_assistant(
            assistant_ids=token_ids,
            lower_k=int(lower_k),
            pkv=pkv,
            S=int(S),
            U=int(U),
            write_cache=True,
            prefill_mode="lower",
            no_upper_attn=bool(NO_UPPER_ATTN),
            align_cache_position_to_layer_past=False,
            replay_module=str(REPLAY_MODULE),
            replay_per_layers=int(REPLAY_PER_LAYERS),
        )
    else:
        out = core.speed_forward_assistant(
            assistant_ids=token_ids,
            lower_k=int(lower_k),
            pkv=pkv,
            S=int(S),
            U=int(U),
            write_cache=True,
            prefill_mode="lower",
            no_upper_attn=bool(NO_UPPER_ATTN),
        )
    logits = output_head(out.last_hidden_state[:, -1:, :])
    return types.SimpleNamespace(logits=logits, past_key_values=out.past_key_values)


@torch.inference_mode()
def pop_prefill_cache(model, input_ids: torch.LongTensor, keep_layers: int):
    core = getattr(model, "model", model)
    n_layers = len(core.layers)
    keep = max(0, min(int(keep_layers), n_layers))
    prefix_ids = input_ids[:, :-1]
    if prefix_ids.size(1) == 0:
        return safe_dynamic_cache(core.config)

    device = prefix_ids.device
    pkv = safe_dynamic_cache(core.config)
    hidden_states = core.embed_tokens(prefix_ids)
    attention_mask = torch.ones_like(prefix_ids, dtype=torch.long, device=device)
    cache_position = torch.arange(prefix_ids.size(1), device=device, dtype=torch.long)
    position_ids = cache_position.unsqueeze(0).expand(prefix_ids.size(0), -1)
    position_embeddings = core.rotary_emb(hidden_states, position_ids)
    causal_mask = _causal_mask_for_prefill(core, hidden_states, attention_mask, cache_position, position_ids, pkv)

    for layer_idx in range(keep):
        layer = core.layers[layer_idx]
        hidden_states = _layer_out_hidden(
            layer(
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_values=pkv,
                use_cache=True,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )
        )

    for layer_idx in range(keep, n_layers):
        layer = core.layers[layer_idx]
        attn = layer.self_attn
        normed = layer.input_layernorm(hidden_states)
        input_shape = normed.shape[:-1]
        hidden_shape = (*input_shape, -1, attn.head_dim)
        key_states = attn.k_proj(normed).view(hidden_shape).transpose(1, 2)
        value_states = attn.v_proj(normed).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        key_states = (key_states * cos.unsqueeze(1)) + (rotate_half(key_states) * sin.unsqueeze(1))
        pkv.update(
            key_states,
            value_states,
            layer_idx,
            {"sin": sin, "cos": cos, "cache_position": cache_position},
        )
        # POP prunes the full block in prefill, so x_{l+1} := x_l.
    return pkv


@torch.inference_mode()
def swiftkv_prefill_cache(model, input_ids: torch.LongTensor, keep_layers: int):
    core = getattr(model, "model", model)
    n_layers = len(core.layers)
    keep = max(0, min(int(keep_layers), n_layers))
    prefix_ids = input_ids[:, :-1]
    if prefix_ids.size(1) == 0:
        return safe_dynamic_cache(core.config)

    device = prefix_ids.device
    pkv = safe_dynamic_cache(core.config)
    hidden_states = core.embed_tokens(prefix_ids)
    attention_mask = torch.ones_like(prefix_ids, dtype=torch.long, device=device)
    cache_position = torch.arange(prefix_ids.size(1), device=device, dtype=torch.long)
    position_ids = cache_position.unsqueeze(0).expand(prefix_ids.size(0), -1)
    position_embeddings = core.rotary_emb(hidden_states, position_ids)
    causal_mask = _causal_mask_for_prefill(core, hidden_states, attention_mask, cache_position, position_ids, pkv)

    for layer_idx in range(keep):
        layer = core.layers[layer_idx]
        hidden_states = _layer_out_hidden(
            _call_decoder_layer(
                layer,
                hidden_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_value=pkv,
                use_cache=True,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )
        )

    if keep >= n_layers:
        return pkv
    if not hasattr(core, "norm_swiftkv"):
        raise RuntimeError("SwiftKV model is missing model.norm_swiftkv.")

    swiftkv_hidden_states = core.norm_swiftkv(hidden_states)
    group = max(1, int(getattr(core.config, "key_value_group_size", SWIFTKV_GROUP_SIZE) or 1))
    key_states = value_states = None
    group_base_idx = keep
    cache_kwargs = _swiftkv_cache_update_kwargs(position_embeddings, cache_position)

    for layer_idx in range(keep, n_layers):
        rel_idx = layer_idx - keep
        layer = core.layers[layer_idx]
        attn = layer.self_attn
        if rel_idx % group == 0:
            if not hasattr(attn, "k_proj_swiftkv") or not hasattr(attn, "v_proj_swiftkv"):
                raise RuntimeError(f"SwiftKV layer {layer_idx} is missing k_proj_swiftkv/v_proj_swiftkv.")
            raw_key_states = attn.k_proj_swiftkv(swiftkv_hidden_states)
            raw_value_states = attn.v_proj_swiftkv(swiftkv_hidden_states)
            key_states, value_states = _swiftkv_project_to_cache(
                attn,
                raw_key_states,
                raw_value_states,
                position_embeddings,
            )
            group_base_idx = layer_idx
        if key_states is None or value_states is None:
            raise RuntimeError("SwiftKV upper-layer KV projection was not initialized.")
        pkv.update(key_states, value_states, layer_idx, cache_kwargs)
        if layer_idx > group_base_idx:
            _alias_cache_layer(pkv, group_base_idx, layer_idx)
    return pkv


@torch.inference_mode()
def swiftkv_decode_step(model, token_ids: torch.LongTensor, pkv, total_len: int, keep_layers: int):
    core = getattr(model, "model", model)
    n_layers = len(core.layers)
    keep = max(0, min(int(keep_layers), n_layers))
    device = token_ids.device
    hidden_states = core.embed_tokens(token_ids)
    attention_mask = torch.ones((token_ids.size(0), int(total_len)), device=device, dtype=torch.long)
    cache_position = torch.arange(
        int(total_len) - int(token_ids.size(1)),
        int(total_len),
        device=device,
        dtype=torch.long,
    )
    position_ids = cache_position.unsqueeze(0).expand(token_ids.size(0), -1)
    position_embeddings = core.rotary_emb(hidden_states, position_ids)
    causal_mask = _causal_mask_for_prefill(core, hidden_states, attention_mask, cache_position, position_ids, pkv)

    group = max(1, int(getattr(core.config, "key_value_group_size", SWIFTKV_GROUP_SIZE) or 1))
    swiftkv_raw_key_states = swiftkv_raw_value_states = None
    group_base_idx = keep

    for layer_idx, layer in enumerate(core.layers):
        if layer_idx == keep:
            if not hasattr(core, "norm_swiftkv"):
                raise RuntimeError("SwiftKV model is missing model.norm_swiftkv.")
            swiftkv_hidden_states = core.norm_swiftkv(hidden_states)
        if layer_idx < keep:
            hidden_states = _layer_out_hidden(
                _call_decoder_layer(
                    layer,
                    hidden_states,
                    attention_mask=causal_mask,
                    position_ids=position_ids,
                    past_key_value=pkv,
                    use_cache=True,
                    cache_position=cache_position,
                    position_embeddings=position_embeddings,
                )
            )
            continue

        rel_idx = layer_idx - keep
        attn = layer.self_attn
        if rel_idx % group == 0:
            if not hasattr(attn, "k_proj_swiftkv") or not hasattr(attn, "v_proj_swiftkv"):
                raise RuntimeError(f"SwiftKV layer {layer_idx} is missing k_proj_swiftkv/v_proj_swiftkv.")
            swiftkv_raw_key_states = attn.k_proj_swiftkv(swiftkv_hidden_states)
            swiftkv_raw_value_states = attn.v_proj_swiftkv(swiftkv_hidden_states)
            group_base_idx = layer_idx
        if swiftkv_raw_key_states is None or swiftkv_raw_value_states is None:
            raise RuntimeError("SwiftKV upper-layer KV projection was not initialized.")
        hidden_states = _layer_out_hidden(
            _call_decoder_layer(
                layer,
                hidden_states,
                swiftkv_raw_key_states,
                swiftkv_raw_value_states,
                attention_mask=causal_mask,
                position_ids=position_ids,
                past_key_value=pkv,
                use_cache=True,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )
        )
        if layer_idx > group_base_idx:
            _alias_cache_layer(pkv, group_base_idx, layer_idx)

    hidden_states = core.norm(hidden_states)
    logits = model.lm_head(hidden_states[:, -1:, :])
    return types.SimpleNamespace(logits=logits, past_key_values=pkv)


@torch.inference_mode()
def _full_decode_step(model, token_ids: torch.LongTensor, pkv, total_len: int):
    device = token_ids.device
    attention_mask = torch.ones((token_ids.size(0), int(total_len)), device=device, dtype=torch.long)
    cache_position = torch.arange(
        int(total_len) - int(token_ids.size(1)),
        int(total_len),
        device=device,
        dtype=torch.long,
    )
    return model(
        input_ids=token_ids,
        attention_mask=attention_mask,
        past_key_values=pkv,
        use_cache=True,
        cache_position=cache_position,
        return_dict=True,
    )


def benchmark_method(model, tokenizer, method: MethodSpec, prompt_bank: dict[int, dict[str, Any]]) -> list[dict[str, Any]]:
    effective_layers = method_keep_layers(method, model) if method.kind == "speed" else method.keep_layers
    print(f"\n## method={method.name} ({method.label})")
    print(
        {
            "method": method.name,
            "runtime": "speed_generate" if method.kind == "speed" else method.kind,
            "effective_layers": int(effective_layers) if effective_layers is not None else None,
        }
    )
    warmup_target = min(PREFILL_TOKEN_COUNTS)
    if WARMUP_RUNS > 0:
        print(
            {
                "method": method.name,
                "stabilize_runs": int(WARMUP_RUNS),
                "stabilize_prefill": int(warmup_target),
                "stabilize_new_tokens": int(WARMUP_NEW_TOKENS),
            }
        )
    for warmup_idx in range(WARMUP_RUNS):
        warmup_target = min(PREFILL_TOKEN_COUNTS)
        _ = timed_generate_once(
            model,
            tokenizer,
            method,
            prompt_bank[warmup_target],
            max_new_tokens=WARMUP_NEW_TOKENS,
        )
        print({"method": method.name, "stabilize_rep": int(warmup_idx)})
    rows = []
    for target_tokens in PREFILL_TOKEN_COUNTS:
        repeat_rows = []
        prompt_entry = prompt_bank[int(target_tokens)]
        if WARMUP_EACH_PREFILL:
            for warmup_idx in range(WARMUP_RUNS):
                _ = timed_generate_once(
                    model,
                    tokenizer,
                    method,
                    prompt_entry,
                    max_new_tokens=WARMUP_NEW_TOKENS,
                )
                print({"method": method.name, "prefill": target_tokens, "prefill_warmup_rep": int(warmup_idx)})
        for rep in range(MEASURE_REPEATS):
            row = timed_generate_once(model, tokenizer, method, prompt_entry, max_new_tokens=GENERATE_TOKENS)
            row.update(
                {
                    "target_prefill_tokens": int(target_tokens),
                    "repeat_index": int(rep),
                }
            )
            row.update(prompt_public_metadata(prompt_entry))
            repeat_rows.append(row)
            print(
                {
                    "method": method.name,
                    "prefill": target_tokens,
                    "rep": rep,
                    "ttft_ms": round(row["ttft_ms"], 2),
                    "tpot_ms": round(row["tpot_ms"], 2),
                    "active_kv_gb": round(row["active_kv_cache_memory_gb"], 3),
                    "prompt_kv_est_gb": round(row["prompt_kv_memory_gb_est"], 3),
                    "ttft_flops_t": round(row["ttft_flops_t"], 3),
                    "ttft_tflops_s": round(row["ttft_tflops_s"], 2),
                }
            )
        rows.append(mean_row(repeat_rows))
    return rows


def benchmark_vllm_method(
    llm,
    tokenizer,
    model_info,
    sampling_params_cls,
    method: MethodSpec,
    prompt_bank: dict[int, dict[str, Any]],
) -> list[dict[str, Any]]:
    print(f"\n## backend=vllm method={method.name} ({method.label})")
    warmup_target = min(PREFILL_TOKEN_COUNTS)
    for warmup_idx in range(WARMUP_RUNS):
        _ = timed_vllm_generate_once(
            llm,
            tokenizer,
            model_info,
            sampling_params_cls,
            method,
            prompt_bank[warmup_target],
            max_new_tokens=WARMUP_NEW_TOKENS,
        )
        print({"backend": "vllm", "method": method.name, "stabilize_rep": int(warmup_idx)})
    rows = []
    for target_tokens in PREFILL_TOKEN_COUNTS:
        repeat_rows = []
        prompt_entry = prompt_bank[int(target_tokens)]
        if WARMUP_EACH_PREFILL:
            for warmup_idx in range(WARMUP_RUNS):
                _ = timed_vllm_generate_once(
                    llm,
                    tokenizer,
                    model_info,
                    sampling_params_cls,
                    method,
                    prompt_entry,
                    max_new_tokens=WARMUP_NEW_TOKENS,
                )
                print(
                    {
                        "backend": "vllm",
                        "method": method.name,
                        "prefill": target_tokens,
                        "prefill_warmup_rep": int(warmup_idx),
                    }
                )
        for rep in range(MEASURE_REPEATS):
            row = timed_vllm_generate_once(
                llm,
                tokenizer,
                model_info,
                sampling_params_cls,
                method,
                prompt_entry,
                max_new_tokens=GENERATE_TOKENS,
            )
            row.update(
                {
                    "target_prefill_tokens": int(target_tokens),
                    "repeat_index": int(rep),
                }
            )
            row.update(prompt_public_metadata(prompt_entry))
            repeat_rows.append(row)
            print(
                {
                    "backend": "vllm",
                    "method": method.name,
                    "prefill": target_tokens,
                    "rep": rep,
                    "ttft_ms": round(row["ttft_ms"], 2) if math.isfinite(row["ttft_ms"]) else None,
                    "tpot_ms": round(row["tpot_ms"], 2) if math.isfinite(row["tpot_ms"]) else None,
                    "kv_est_gb": round(row["prompt_kv_memory_gb_est"], 3),
                }
            )
        rows.append(mean_row(repeat_rows))
    return rows


def mean_row(rows: list[dict[str, Any]]) -> dict[str, Any]:
    out = dict(rows[-1])
    out["repeat_count"] = len(rows)
    numeric_keys = [key for key, value in rows[-1].items() if isinstance(value, (int, float))]
    for key in numeric_keys:
        vals = [float(row[key]) for row in rows if key in row and math.isfinite(float(row[key]))]
        if vals:
            out[key] = float(statistics.fmean(vals))
            out[f"{key}_std"] = float(statistics.stdev(vals)) if len(vals) > 1 else 0.0
            out[f"{key}_runs"] = vals
        else:
            out[f"{key}_std"] = math.nan
    return out


def save_outputs(rows: list[dict[str, Any]]) -> None:
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records = [
        {key: None if isinstance(value, float) and not math.isfinite(value) else value
         for key, value in row.items()}
        for row in rows
    ]
    with RESULT_JSONL.open("w", encoding="utf-8") as stream:
        for record in records:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
    if pd is None:
        with RESULT_CSV.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
            writer.writeheader()
            writer.writerows(records)
        return
    result_df = pd.DataFrame(rows)
    result_df.to_csv(RESULT_CSV, index=False)
    summary_cols = [
        "backend",
        "method",
        "label",
        "batch_size",
        "target_prefill_tokens",
        "prompt_tokens",
        "generated_tokens",
        "total_generated_tokens",
        "repeat_count",
        "ttft_s",
        "ttft_s_std",
        "ttft_ms",
        "ttft_ms_std",
        "tpot_s",
        "tpot_s_std",
        "tpot_ms",
        "tpot_ms_std",
        "decode_throughput_tok_s",
        "decode_throughput_tok_s_std",
        "output_throughput_tok_s",
        "output_throughput_tok_s_std",
        "max_request_latency_s",
        "max_request_latency_s_std",
        "active_kv_cache_memory_gb",
        "active_kv_cache_memory_gb_std",
        "prompt_kv_memory_gb_est",
        "prompt_kv_memory_gb_est_std",
        "prompt_kv_memory_gb_est_per_request",
        "prompt_kv_memory_gb_est_per_request_std",
        "ttft_flops_t",
        "ttft_flops_t_std",
        "decode_flops_t",
        "decode_flops_t_std",
        "total_flops_t",
        "total_flops_t_std",
        "ttft_tflops_s",
        "ttft_tflops_s_std",
        "total_tflops_s",
        "total_tflops_s_std",
        "total_time_s",
        "total_time_s_std",
    ]
    for col in summary_cols:
        if col not in result_df.columns:
            result_df[col] = math.nan
    summary_df = result_df[summary_cols].sort_values(["target_prefill_tokens", "backend", "method"])
    summary_df.to_csv(SUMMARY_CSV, index=False)
    save_mean_std_table(summary_df)
    print("saved jsonl:", RESULT_JSONL)
    print("saved csv:", RESULT_CSV)
    print("saved summary:", SUMMARY_CSV)
    plot_summary(summary_df)


def format_mean_std(mean: float, std: float, digits: int) -> str:
    if not math.isfinite(float(mean)) or not math.isfinite(float(std)):
        return ""
    return f"{float(mean):.{digits}f} +/- {float(std):.{digits}f}"


def markdown_table(headers: list[str], rows: list[list[str]]) -> str:
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]
    for row in rows:
        lines.append("| " + " | ".join(str(cell) for cell in row) + " |")
    return "\n".join(lines) + "\n"


def save_mean_std_table(summary_df) -> None:
    table_cols = [
        "backend",
        "target_prefill_tokens",
        "label",
        "repeat_count",
        "ttft_ms",
        "ttft_ms_std",
        "tpot_ms",
        "tpot_ms_std",
        "active_kv_cache_memory_gb",
        "active_kv_cache_memory_gb_std",
        "ttft_flops_t",
        "ttft_flops_t_std",
        "total_flops_t",
        "total_flops_t_std",
        "ttft_tflops_s",
        "ttft_tflops_s_std",
        "total_tflops_s",
        "total_tflops_s_std",
    ]
    table_df = summary_df[table_cols].rename(
        columns={
            "target_prefill_tokens": "prompt_tokens",
            "backend": "backend",
            "label": "method",
            "ttft_ms": "ttft_ms_mean",
            "tpot_ms": "tpot_ms_mean",
            "active_kv_cache_memory_gb": "active_kv_cache_memory_gb_mean",
            "ttft_flops_t": "ttft_flops_t_mean",
            "total_flops_t": "total_flops_t_mean",
            "ttft_tflops_s": "ttft_tflops_s_mean",
            "total_tflops_s": "total_tflops_s_mean",
        }
    )
    table_df.to_csv(TABLE_CSV, index=False)

    md_rows = []
    for _, row in table_df.iterrows():
        md_rows.append(
            [
                str(int(row["prompt_tokens"])),
                str(row["backend"]),
                str(row["method"]),
                str(int(row["repeat_count"])),
                format_mean_std(row["ttft_ms_mean"], row["ttft_ms_std"], 2),
                format_mean_std(row["tpot_ms_mean"], row["tpot_ms_std"], 2),
                format_mean_std(row["active_kv_cache_memory_gb_mean"], row["active_kv_cache_memory_gb_std"], 3),
                format_mean_std(row["ttft_flops_t_mean"], row["ttft_flops_t_std"], 3),
                format_mean_std(row["total_flops_t_mean"], row["total_flops_t_std"], 3),
                format_mean_std(row["ttft_tflops_s_mean"], row["ttft_tflops_s_std"], 2),
                format_mean_std(row["total_tflops_s_mean"], row["total_tflops_s_std"], 2),
            ]
        )
    TABLE_MD.write_text(
        markdown_table(
            [
                "Prompt tokens",
                "Backend",
                "Method",
                "Repeats",
                "TTFT ms",
                "TPOT ms/token",
                "Active KV GiB",
                "Est. TTFT FLOPs (T)",
                "Est. Total FLOPs (T)",
                "TTFT TFLOP/s",
                "Total TFLOP/s",
            ],
            md_rows,
        ),
        encoding="utf-8",
    )
    print("saved mean/std table:", TABLE_CSV)
    print("saved mean/std table:", TABLE_MD)


def plot_summary(summary_df) -> None:
    if pd is None or plt is None or summary_df.empty:
        return
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    method_styles = {
        "Vanilla": {"color": "#000000", "marker": "o", "linestyle": "-", "fillstyle": "none"},
        "SPEED-16": {"color": "#56B4E9", "marker": "s", "linestyle": "--", "fillstyle": "none"},
        "SPEED-20": {"color": "#0072B2", "marker": "D", "linestyle": "--", "fillstyle": "full"},
        "SPEED-24": {"color": "#009E73", "marker": "^", "linestyle": "-.", "fillstyle": "full"},
        "SPEED-28": {"color": "#CC79A7", "marker": "v", "linestyle": ":", "fillstyle": "none"},
        "POP K=24": {"color": "#D55E00", "marker": "^", "linestyle": "-.", "fillstyle": "none"},
        "SwiftKV K=24": {"color": "#E69F00", "marker": "P", "linestyle": (0, (5, 2)), "fillstyle": "full"},
    }
    fallback_styles = [
        {"color": "#CC79A7", "marker": "v", "linestyle": (0, (3, 1, 1, 1)), "fillstyle": "none"},
        {"color": "#E69F00", "marker": "P", "linestyle": (0, (5, 2)), "fillstyle": "full"},
        {"color": "#56B4E9", "marker": "X", "linestyle": (0, (1, 1)), "fillstyle": "none"},
    ]
    desired_order = ["Vanilla", "SPEED-28", "SPEED-24", "SPEED-20", "SPEED-16", "POP K=24", "SwiftKV K=24"]
    present_labels = list(summary_df["label"].drop_duplicates())
    present_set = set(present_labels)
    labels = [label for label in desired_order if label in present_set]
    ordered_set = set(labels)
    labels.extend(label for label in present_labels if label not in ordered_set)
    for idx, label in enumerate(labels):
        method_styles.setdefault(label, fallback_styles[idx % len(fallback_styles)])

    plt.rcParams.update(
        {
            "font.size": 9,
            "axes.titlesize": 10,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 7,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.35), sharex=True)
    metrics = [
        ("ttft_ms", "TTFT (ms)", axes[0]),
        ("tpot_ms", "TPOT (ms/token)", axes[1]),
        ("active_kv_cache_memory_gb", "Active KV cache (GiB)", axes[2]),
    ]
    for metric, title, ax in metrics:
        for label in labels:
            rows = summary_df[summary_df["label"] == label]
            rows = rows.sort_values("target_prefill_tokens")
            style = method_styles[label]
            markerfacecolor = "white" if style.get("fillstyle") == "none" else style["color"]
            ax.plot(
                rows["target_prefill_tokens"],
                rows[metric],
                label=label,
                color=style["color"],
                linestyle=style["linestyle"],
                linewidth=1.45,
                marker=style["marker"],
                markersize=4.6,
                markerfacecolor=markerfacecolor,
                markeredgecolor=style["color"],
                markeredgewidth=1.0,
            )
        ax.set_title(title)
        ax.set_xlabel("Prompt tokens")
        ax.set_xscale("log", base=2)
        ax.set_xticks(sorted(summary_df["target_prefill_tokens"].dropna().unique()))
        ax.set_xticklabels([f"{int(x // 1024)}K" for x in sorted(summary_df["target_prefill_tokens"].dropna().unique())], rotation=35, ha="right")
        ax.grid(True, which="major", axis="both", color="#D0D0D0", linewidth=0.55)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
    axes[0].set_ylabel("Lower is better")
    handles, legend_labels = axes[0].get_legend_handles_labels()
    legend = fig.legend(
        handles,
        legend_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.08),
        ncol=min(4, len(legend_labels)),
        frameon=False,
        handlelength=1.7,
        handletextpad=0.45,
        columnspacing=0.7,
        labelspacing=0.25,
    )
    for legend_handle in getattr(legend, "legend_handles", getattr(legend, "legendHandles", [])):
        legend_handle.set_linewidth(0.8)
        legend_handle.set_markersize(3.8)
    fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94), w_pad=1.15)
    fig.savefig(PLOT_PNG, dpi=300, bbox_inches="tight")
    fig.savefig(PLOT_PDF, bbox_inches="tight")
    fig.savefig(PLOT_EPS, bbox_inches="tight")
    print("saved plot:", PLOT_PNG)
    print("saved plot:", PLOT_PDF)
    print("saved plot:", PLOT_EPS)


def print_config() -> None:
    cfg = {
        "PREFILL_TOKEN_COUNTS": PREFILL_TOKEN_COUNTS,
        "GENERATE_TOKENS": GENERATE_TOKENS,
        "WARMUP_RUNS": WARMUP_RUNS,
        "WARMUP_NEW_TOKENS": WARMUP_NEW_TOKENS,
        "WARMUP_EACH_PREFILL": WARMUP_EACH_PREFILL,
        "MEASURE_REPEATS": MEASURE_REPEATS,
        "SAVE_INCREMENTAL": SAVE_INCREMENTAL,
        "BENCH_SEED": BENCH_SEED,
        "BENCH_BACKEND": BENCH_BACKEND,
        "METHOD_NAMES": METHOD_NAMES,
        "SPEED_MODEL": SPEED_MODEL,
        "BENCH_SPEED_CONTIGUOUS_KV_CACHE": BENCH_SPEED_CONTIGUOUS_KV_CACHE,
        "BENCH_SPEED_ASSISTANT_FAST_PATH": BENCH_SPEED_ASSISTANT_FAST_PATH,
        "SWIFTKV_MODEL": SWIFTKV_MODEL,
        "SWIFTKV_ARCTIC_PROJECT": SWIFTKV_ARCTIC_PROJECT,
        "SWIFTKV_REQUIRED_KV_LAYERS": SWIFTKV_REQUIRED_KV_LAYERS,
        "SWIFTKV_GROUP_SIZE": SWIFTKV_GROUP_SIZE,
        "SWIFTKV_SPEED_ONLY_RANDOM_INIT": SWIFTKV_SPEED_ONLY_RANDOM_INIT,
        "SWIFTKV_ALLOW_LAYER_MISMATCH": SWIFTKV_ALLOW_LAYER_MISMATCH,
        "DEVICE": DEVICE,
        "DTYPE": DTYPE,
        "ATTN_IMPL": ATTN_IMPL,
        "BENCH_VLLM_USE_INSTALLED": VLLM_USE_INSTALLED,
        "BENCH_VLLM_TENSOR_PARALLEL_SIZE": VLLM_TENSOR_PARALLEL_SIZE,
        "BENCH_VLLM_GPU_MEMORY_UTILIZATION": VLLM_GPU_MEMORY_UTILIZATION,
        "BENCH_VLLM_ENABLE_CHUNKED_PREFILL": VLLM_ENABLE_CHUNKED_PREFILL,
        "BENCH_VLLM_MAX_NUM_BATCHED_TOKENS": VLLM_MAX_NUM_BATCHED_TOKENS,
        "BENCH_VLLM_MAX_NUM_SEQS": VLLM_MAX_NUM_SEQS,
        "BENCH_VLLM_MAX_MODEL_LEN": VLLM_MAX_MODEL_LEN,
        "BENCH_VLLM_BATCH_SIZE": VLLM_BATCH_SIZE,
        "BENCH_VLLM_ATTENTION_BACKEND": vllm_attention_backend(),
        "HF_CACHE_DIR": HF_CACHE_DIR,
        "OUTPUT_DIR": str(OUTPUT_DIR),
    }
    print(json.dumps(cfg, indent=2))


def main() -> int:
    print_config()
    if BENCH_BACKEND not in {"hf", "vllm"}:
        raise ValueError("BENCH_BACKEND must be 'hf' or 'vllm'.")
    if str(DEVICE).startswith("cpu") and not env_bool("BENCH_ALLOW_CPU", False):
        raise RuntimeError(
            "Refusing to benchmark 8B models on CPU. Run in a CUDA-enabled environment "
            "or set BENCH_ALLOW_CPU=1 for an intentional CPU smoke test."
        )
    selected = []
    for name in METHOD_NAMES:
        if name not in METHODS:
            raise ValueError(f"Unknown BENCH_METHODS entry: {name}")
        selected.append(METHODS[name])

    all_rows: list[dict[str, Any]] = []
    if BENCH_BACKEND == "vllm":
        unsupported = [method.name for method in selected if method.kind not in {"speed"}]
        if unsupported:
            raise ValueError(
                "BENCH_BACKEND=vllm supports vanilla and speed_* methods only. "
                f"Unsupported entries: {unsupported}"
            )
        for method in selected:
            reset_benchmark_environment()
            print("Loading vLLM runtime model:", SPEED_MODEL, "for", method.name)
            llm = tokenizer = model_info = sampling_params_cls = prompt_bank = None
            try:
                llm, tokenizer, model_info, sampling_params_cls = load_vllm_runtime_model(method)
                prompt_bank = build_prompt_bank(
                    tokenizer,
                    device=torch.device("cpu"),
                    include_structured_segments=method_uses_speed_prefill(method, model_info),
                )
                all_rows.extend(
                    benchmark_vllm_method(llm, tokenizer, model_info, sampling_params_cls, method, prompt_bank)
                )
                if SAVE_INCREMENTAL and all_rows:
                    save_outputs(all_rows)
            finally:
                release_model(tokenizer, prompt_bank)
                del llm, tokenizer, model_info, sampling_params_cls, prompt_bank
                reset_benchmark_environment()
        if all_rows:
            save_outputs(all_rows)
        else:
            print("No rows produced.")
        return 0

    for method in selected:
        reset_benchmark_environment()
        if method.kind in {"speed", "pop"}:
            print("Loading SPEED runtime model:", SPEED_MODEL, "for", method.name)
            model = tokenizer = prompt_bank = None
            try:
                model, tokenizer = load_speed_runtime_model()
                device = model_input_device(model)
                reset_benchmark_environment(device)
                prompt_bank = build_prompt_bank(
                    tokenizer,
                    device=device,
                    include_structured_segments=(method.kind == "speed"),
                )
                all_rows.extend(benchmark_method(model, tokenizer, method, prompt_bank))
                if SAVE_INCREMENTAL and all_rows:
                    save_outputs(all_rows)
            finally:
                release_model(model, tokenizer, prompt_bank)
                del model, tokenizer, prompt_bank
                reset_benchmark_environment()
        elif method.kind == "swiftkv":
            print("Loading SwiftKV runtime:", SWIFTKV_MODEL, "for", method.name)
            model = tokenizer = prompt_bank = None
            try:
                model, tokenizer = load_swiftkv_official_model()
                actual_k = int(getattr(model.config, "num_key_value_layers", 0) or 0)
                if actual_k != int(method.keep_layers or -1):
                    method = MethodSpec(method.name, f"SwiftKV K={actual_k}", method.kind, actual_k)
                device = model_input_device(model)
                reset_benchmark_environment(device)
                prompt_bank = build_prompt_bank(
                    tokenizer,
                    device=device,
                    include_structured_segments=False,
                )
                all_rows.extend(benchmark_method(model, tokenizer, method, prompt_bank))
                if SAVE_INCREMENTAL and all_rows:
                    save_outputs(all_rows)
            finally:
                release_model(model, tokenizer, prompt_bank)
                del model, tokenizer, prompt_bank
                reset_benchmark_environment()
        else:
            raise ValueError(f"Unsupported benchmark method kind: {method.kind}")

    if all_rows:
        save_outputs(all_rows)
    else:
        print("No rows produced.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
