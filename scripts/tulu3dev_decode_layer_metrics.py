#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CATEGORY_TASKS: dict[str, list[str]] = {
    "MATH": ["gsm8k::tulu", "minerva_math::tulu"],
    "CODING": ["codex_humaneval::tulu", "codex_humanevalplus::tulu"],
    "REASONING": ["bbh:cot-v1::tulu", "drop:chat"],
    "KNOWLEDGE": ["mmlu:mc::tulu", "truthfulqa::tulu", "popqa::tulu"],
    "INSTRUCTION": ["ifeval::tulu", "alpaca_eval_v3::tulu"],
}


@dataclass
class TokenSpan:
    label: str
    start: int
    end: int


@dataclass
class PromptLayout:
    prompt_text: str
    prompt_ids: torch.Tensor
    prompt_len: int
    role_spans: list[TokenSpan]
    detail_spans: list[TokenSpan]
    prompt_end: int
    assistant_header_start: int


@dataclass
class TuluPromptSpec:
    category: str
    root_task_id: str
    leaf_task_id: str
    local_index: int
    doc_id: int
    request_type: str
    context: Any


@dataclass
class DecodeLayerMetricsResult:
    model_name: str
    model_tag: str
    sample_indices: list[int]
    layers: np.ndarray
    user_prompt_attention_mass: np.ndarray
    straightening: np.ndarray
    curvature: np.ndarray
    generated_texts: list[str]
    all_token_straightening: np.ndarray | None = None
    all_token_curvature: np.ndarray | None = None
    attention_entropy: np.ndarray | None = None
    attention_entropy_normalized: np.ndarray | None = None
    bos_attention_mass: np.ndarray | None = None
    decode_history_attention_mass: np.ndarray | None = None
    conditional_prompt_attention_entropy: np.ndarray | None = None
    conditional_prompt_attention_entropy_normalized: np.ndarray | None = None
    dataset_label: str = "Tulu3 DEV"
    csv_path: str | None = None
    combined_plot_path: str | None = None
    all_token_combined_plot_path: str | None = None
    attention_entropy_plot_path: str | None = None
    conditional_prompt_entropy_plot_path: str | None = None
    attention_bucket_plot_path: str | None = None
    straightening_entropy_plot_path: str | None = None


def is_true(value: str | None) -> bool:
    return str(value or "").strip().lower() in {"1", "true", "yes", "on"}


def slugify(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", value).strip("_") or "item"


def split_tokens(raw: str | None) -> list[str]:
    if not raw:
        return []
    return [part for part in re.split(r"[\s,]+", raw.strip()) if part]


def selected_category_tasks(raw_categories: str | None) -> dict[str, list[str]]:
    requested = [token.upper() for token in split_tokens(raw_categories)]
    if not requested:
        return dict(DEFAULT_CATEGORY_TASKS)
    unknown = [token for token in requested if token not in DEFAULT_CATEGORY_TASKS]
    if unknown:
        raise ValueError(f"Unknown categories: {', '.join(unknown)}")
    return {key: DEFAULT_CATEGORY_TASKS[key] for key in requested}


def request_glob_patterns_for_root(root_task_id: str) -> list[str]:
    if root_task_id == "mmlu:mc::tulu":
        return ["task-*-mmlu_*:mc::tulu-requests.jsonl"]
    if root_task_id == "bbh:cot-v1::tulu":
        return ["task-*-bbh_*:cot-v1::tulu-requests.jsonl"]
    if root_task_id == "minerva_math::tulu":
        return ["task-*-minerva_math_*::tulu-requests.jsonl"]
    return [f"task-*-{root_task_id}-requests.jsonl"]


def request_file_leaf_id(path: Path) -> str:
    match = re.match(r"task-\d+-(.*)-requests\.jsonl$", path.name)
    if not match:
        raise ValueError(f"Cannot parse task id from {path.name}")
    return match.group(1)


def find_request_files_for_root(
    root_task_id: str,
    *,
    requests_run_dir: Path | None,
    search_roots: Sequence[Path],
) -> list[tuple[str, Path]]:
    roots = [requests_run_dir] if requests_run_dir is not None else list(search_roots)
    matches: list[Path] = []
    for root in roots:
        if root is None or not root.exists():
            continue
        for pattern in request_glob_patterns_for_root(root_task_id):
            matches.extend(root.glob(f"**/{pattern}"))

    latest_by_leaf: dict[str, Path] = {}
    for path in matches:
        leaf_id = request_file_leaf_id(path)
        previous = latest_by_leaf.get(leaf_id)
        if previous is None or path.stat().st_mtime > previous.stat().st_mtime:
            latest_by_leaf[leaf_id] = path
    return sorted(latest_by_leaf.items(), key=lambda item: item[0])


def allocate_counts(num_items: int, total: int) -> list[int]:
    if num_items <= 0:
        return []
    base = int(total) // int(num_items)
    remainder = int(total) % int(num_items)
    return [base + (1 if idx < remainder else 0) for idx in range(num_items)]


def load_prompt_specs_from_request_file(
    *,
    category: str,
    root_task_id: str,
    leaf_task_id: str,
    request_path: Path,
    count: int,
    start_index: int,
) -> list[TuluPromptSpec]:
    specs: list[TuluPromptSpec] = []
    seen_doc_ids: set[int] = set()
    with request_path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            doc_id = int(row.get("doc_id", -1))
            if doc_id >= 1_000_000 or doc_id in seen_doc_ids:
                continue
            request = row.get("request") or {}
            if "context" not in request:
                continue
            seen_doc_ids.add(doc_id)
            specs.append(
                TuluPromptSpec(
                    category=category,
                    root_task_id=root_task_id,
                    leaf_task_id=leaf_task_id,
                    local_index=start_index + len(specs),
                    doc_id=doc_id,
                    request_type=str(row.get("request_type", "")),
                    context=request["context"],
                )
            )
            if len(specs) >= int(count):
                break
    if len(specs) < int(count):
        print(f"[warn] {leaf_task_id}: requested {count}, loaded {len(specs)} from {request_path}", flush=True)
    return specs


def collect_prompt_specs_for_root(
    *,
    category: str,
    root_task_id: str,
    samples_per_root_task: int,
    requests_run_dir: Path | None,
    search_roots: Sequence[Path],
) -> list[TuluPromptSpec]:
    request_files = find_request_files_for_root(
        root_task_id,
        requests_run_dir=requests_run_dir,
        search_roots=search_roots,
    )
    if not request_files:
        raise FileNotFoundError(
            f"No OLMES requests.jsonl found for {root_task_id}. "
            "Run scripts/eval_IT.sh for TULU_3_DEV first, or pass --requests-run-dir."
        )

    specs: list[TuluPromptSpec] = []
    counts = allocate_counts(len(request_files), int(samples_per_root_task))
    for (leaf_task_id, request_path), count in zip(request_files, counts):
        if count <= 0:
            continue
        specs.extend(
            load_prompt_specs_from_request_file(
                category=category,
                root_task_id=root_task_id,
                leaf_task_id=leaf_task_id,
                request_path=request_path,
                count=count,
                start_index=len(specs),
            )
        )
    print(f"[requests] {root_task_id}: {len(specs)} samples from {len(request_files)} request file(s)", flush=True)
    return specs[: int(samples_per_root_task)]


def charspan_to_tokens(offsets: Sequence[tuple[int, int]], char_start: int, char_end: int) -> tuple[int, int]:
    tok_s = None
    tok_e = None
    for idx, (start, end) in enumerate(offsets):
        if end <= char_start:
            continue
        if start >= char_end:
            break
        if tok_s is None:
            tok_s = idx
        tok_e = idx + 1
    if tok_s is None or tok_e is None:
        return 0, 0
    return int(tok_s), int(tok_e)


def apply_template(tokenizer, messages: list[dict[str, Any]], *, add_generation_prompt: bool) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
        )
    except TypeError:
        return tokenizer.apply_chat_template(messages, tokenize=False)


def render_context(tokenizer, context: Any, chat_template_mode: str) -> tuple[str, list[tuple[int, int]]]:
    if isinstance(context, str):
        return context, [(0, len(context))] if context else []
    if not isinstance(context, dict) or "messages" not in context:
        raise TypeError(f"Unsupported request context type: {type(context)}")

    messages = list(context["messages"])
    assistant_prefix = str(context.get("assistant_prefix") or "")
    if chat_template_mode == "hf_tokenizer":
        prompt_text = apply_template(tokenizer, messages, add_generation_prompt=True)
    else:
        olmes_dir = REPO_ROOT / "olmes"
        import sys

        if str(olmes_dir) not in sys.path:
            sys.path.insert(0, str(olmes_dir))
        from oe_eval.tasks.chat_templates import CHAT_TEMPLATES

        prompt_text = CHAT_TEMPLATES[chat_template_mode](messages, tokenizer=None)
    prompt_text += assistant_prefix

    user_char_spans: list[tuple[int, int]] = []
    cursor = 0
    for message in messages:
        content = str(message.get("content") or "")
        if not content:
            continue
        start = prompt_text.find(content, cursor)
        if start < 0:
            start = prompt_text.find(content)
        if start < 0:
            continue
        end = start + len(content)
        if message.get("role") == "user":
            user_char_spans.append((start, end))
        cursor = max(cursor, end)
    return prompt_text, user_char_spans


def build_prompt_layout(
    tokenizer,
    device: torch.device,
    spec: TuluPromptSpec,
    *,
    chat_template_mode: str,
    max_prompt_tokens: int,
) -> PromptLayout:
    prompt_text, user_char_spans = render_context(tokenizer, spec.context, chat_template_mode)
    prompt_ids = tokenizer(prompt_text, add_special_tokens=False, return_tensors="pt").input_ids.to(device)
    prompt_len = int(prompt_ids.size(1))
    offsets = tokenizer(prompt_text, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]

    detail_spans: list[TokenSpan] = []
    token_spans: list[tuple[int, int]] = []
    for span_idx, (char_start, char_end) in enumerate(user_char_spans, start=1):
        tok_s, tok_e = charspan_to_tokens(offsets, char_start, char_end)
        if tok_e > tok_s:
            token_spans.append((tok_s, tok_e))
            detail_spans.append(TokenSpan(f"Question/User {span_idx}", tok_s, tok_e))
    if not detail_spans and prompt_len > 0:
        token_spans.append((0, prompt_len))
        detail_spans.append(TokenSpan("Question/User prompt", 0, prompt_len))

    if int(max_prompt_tokens) > 0 and prompt_len > int(max_prompt_tokens):
        trim = prompt_len - int(max_prompt_tokens)
        prompt_ids = prompt_ids[:, trim:]
        adjusted_detail_spans: list[TokenSpan] = []
        adjusted_token_spans: list[tuple[int, int]] = []
        for span in detail_spans:
            start = max(0, int(span.start) - trim)
            end = max(0, int(span.end) - trim)
            if end > start:
                adjusted_detail_spans.append(TokenSpan(span.label, start, end))
                adjusted_token_spans.append((start, end))
        detail_spans = adjusted_detail_spans
        token_spans = adjusted_token_spans
        prompt_len = int(prompt_ids.size(1))
        if not detail_spans and prompt_len > 0:
            detail_spans = [TokenSpan("Question/User prompt", 0, prompt_len)]
            token_spans = [(0, prompt_len)]

    if token_spans:
        user_start = min(start for start, _ in token_spans)
        user_end = max(end for _, end in token_spans)
    else:
        user_start, user_end = 0, prompt_len

    return PromptLayout(
        prompt_text=prompt_text,
        prompt_ids=prompt_ids,
        prompt_len=prompt_len,
        role_spans=[TokenSpan("User", user_start, user_end)],
        detail_spans=detail_spans,
        prompt_end=prompt_len,
        assistant_header_start=prompt_len,
    )


def auth_kwargs(from_pretrained_fn, hf_token: str) -> dict[str, Any]:
    if not hf_token:
        return {}
    try:
        import inspect

        params = inspect.signature(from_pretrained_fn).parameters
    except Exception:
        return {"token": hf_token}
    if "token" in params:
        return {"token": hf_token}
    if "use_auth_token" in params:
        return {"use_auth_token": hf_token}
    return {"token": hf_token}


def dtype_for_device(device: str) -> torch.dtype:
    if device == "cuda":
        return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return torch.float32


def set_attn_impl_eager(model) -> None:
    for obj in (model, getattr(model, "config", None), getattr(model, "model", None), getattr(getattr(model, "model", None), "config", None)):
        if obj is None:
            continue
        for key in ("attn_implementation", "_attn_implementation"):
            if hasattr(obj, key):
                try:
                    setattr(obj, key, "eager")
                except Exception:
                    pass


def cache_dir_for_models() -> str | None:
    for name in ("MODEL_HF_HUB_CACHE", "HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE", "HF_HOME"):
        value = os.environ.get(name)
        if value:
            Path(value).mkdir(parents=True, exist_ok=True)
            return value
    return None


def load_model_and_tokenizer(args: argparse.Namespace) -> tuple[Any, Any]:
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    hf_token = os.environ.get("HF_TOKEN", "")
    cache_dir = cache_dir_for_models()

    tokenizer = AutoTokenizer.from_pretrained(
        args.model,
        use_fast=True,
        cache_dir=cache_dir,
        trust_remote_code=bool(args.trust_remote_code),
        **auth_kwargs(AutoTokenizer.from_pretrained, hf_token),
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    model_kwargs: dict[str, Any] = {
        "torch_dtype": dtype_for_device(device),
        "cache_dir": cache_dir,
        "trust_remote_code": bool(args.trust_remote_code),
        **auth_kwargs(AutoModelForCausalLM.from_pretrained, hf_token),
    }
    device_map = str(args.device_map or "none").strip().lower()
    if device_map not in {"", "none", "false", "single", "single_device"}:
        model_kwargs["device_map"] = args.device_map
    try:
        model = AutoModelForCausalLM.from_pretrained(args.model, attn_implementation="eager", **model_kwargs)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(args.model, **model_kwargs)
    set_attn_impl_eager(model)
    if not hasattr(model, "hf_device_map"):
        model = model.to(device)
    model.eval()
    return tokenizer, model


def input_device_for_model(model) -> torch.device:
    emb = getattr(model, "get_input_embeddings", lambda: None)()
    if emb is not None and hasattr(emb, "weight"):
        return emb.weight.device
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def curvature_from_trajectory(points: Sequence[torch.Tensor], eps: float = 1e-8) -> float:
    if len(points) < 3:
        return float("nan")
    x = torch.stack([p.detach().to("cpu", torch.float32) for p in points], dim=0)
    steps = x[1:] - x[:-1]
    if steps.size(0) < 2:
        return float("nan")
    left = steps[:-1]
    right = steps[1:]
    denom = left.norm(dim=-1) * right.norm(dim=-1)
    valid = denom > float(eps)
    if not bool(valid.any()):
        return float("nan")
    cosine = (left * right).sum(dim=-1)[valid] / denom[valid].clamp_min(float(eps))
    angles = torch.acos(cosine.clamp(-1.0, 1.0))
    return float(angles.mean().item())


def straightening_from_hidden_trajectories(layer_points: Sequence[Sequence[torch.Tensor]]) -> tuple[np.ndarray, np.ndarray]:
    curvature = np.array([curvature_from_trajectory(points) for points in layer_points], dtype=np.float64)
    if curvature.size and np.isfinite(curvature[0]):
        straightening = curvature[0] - curvature
    else:
        straightening = np.full_like(curvature, np.nan)
    return straightening, curvature


def user_content_key_ranges(prompt_layout: PromptLayout, prompt_len: int) -> list[tuple[int, int]]:
    ranges: list[tuple[int, int]] = []
    for span in prompt_layout.detail_spans:
        label = span.label.lower()
        if "user" not in label and "question" not in label:
            continue
        start = max(0, min(int(span.start), int(prompt_len)))
        end = max(0, min(int(span.end), int(prompt_len)))
        if end > start:
            ranges.append((start, end))
    if ranges:
        return ranges
    return [(0, int(prompt_len))]


def bos_key_ranges(prompt_layout: PromptLayout, tokenizer) -> list[tuple[int, int]]:
    if int(prompt_layout.prompt_len) <= 0:
        return []
    bos_raw = getattr(tokenizer, "bos_token_id", None)
    if bos_raw is None:
        return []
    bos_ids = {int(x) for x in bos_raw} if isinstance(bos_raw, (list, tuple, set)) else {int(bos_raw)}
    first_id = int(prompt_layout.prompt_ids[0, 0].detach().cpu().item())
    return [(0, 1)] if first_id in bos_ids else []


def sum_attention_ranges(probs: torch.Tensor, ranges: Sequence[tuple[int, int]], key_len: int) -> torch.Tensor | None:
    mass = None
    for start, end in ranges:
        if start >= key_len:
            continue
        start = max(0, int(start))
        end = min(int(end), key_len)
        if end <= start:
            continue
        chunk_mass = probs[:, :, start:end].sum(dim=-1)
        mass = chunk_mass if mass is None else mass + chunk_mass
    return mass


def conditional_attention_entropy(
    probs: torch.Tensor,
    ranges: Sequence[tuple[int, int]],
    key_len: int,
    eps: float = 1e-12,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    pieces = []
    for start, end in ranges:
        if start >= key_len:
            continue
        start = max(0, int(start))
        end = min(int(end), key_len)
        if end > start:
            pieces.append(probs[:, :, start:end])
    if not pieces:
        return None, None
    prompt_probs = torch.cat(pieces, dim=-1).float()
    prompt_key_count = int(prompt_probs.shape[-1])
    if prompt_key_count <= 1:
        return None, None
    prompt_mass = prompt_probs.sum(dim=-1, keepdim=True)
    valid = prompt_mass.squeeze(-1) > float(eps)
    if not bool(valid.any()):
        return None, None
    conditional = prompt_probs / prompt_mass.clamp_min(float(eps))
    safe = conditional.clamp_min(float(eps))
    entropy = -(safe * safe.log()).sum(dim=-1)
    entropy = entropy[valid].mean()
    return entropy, entropy / np.log(prompt_key_count)


@torch.no_grad()
def collect_all_token_straightening(model, prompt_ids: torch.Tensor, generated_ids: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    input_device = input_device_for_model(model)
    prompt_ids = prompt_ids.to(input_device)
    generated_ids = generated_ids.to(input_device)
    full_ids = torch.cat([prompt_ids, generated_ids], dim=1)
    attention_mask = torch.ones_like(full_ids, device=input_device)
    out = model(
        input_ids=full_ids,
        attention_mask=attention_mask,
        use_cache=False,
        output_hidden_states=True,
        return_dict=True,
    )
    if out.hidden_states is None:
        raise RuntimeError("forward() did not return hidden_states.")
    num_layers = int(getattr(model.config, "num_hidden_layers", 0) or (len(out.hidden_states) - 1))
    layer_points = [
        [out.hidden_states[layer_idx + 1][0, token_idx, :].detach().to("cpu", torch.float32) for token_idx in range(int(full_ids.size(1)))]
        for layer_idx in range(num_layers)
    ]
    return straightening_from_hidden_trajectories(layer_points)


@torch.no_grad()
def collect_decode_layer_metrics(
    model,
    tokenizer,
    prompt_layout: PromptLayout,
    *,
    max_new_tokens: int,
    prefill_chunk_size: int,
    include_all_token_straightening: bool,
) -> tuple[Any, ...]:
    prompt_len = int(prompt_layout.prompt_len)
    user_ranges = user_content_key_ranges(prompt_layout, prompt_len)
    bos_ranges = bos_key_ranges(prompt_layout, tokenizer)
    input_device = input_device_for_model(model)
    prompt_ids = prompt_layout.prompt_ids.to(input_device)
    full_prompt_mask = torch.ones_like(prompt_ids, device=input_device)

    past_key_values = None
    prefill_out = None
    chunk_size = max(1, int(prefill_chunk_size))
    for start in range(0, prompt_len, chunk_size):
        end = min(prompt_len, start + chunk_size)
        prefill_out = model(
            input_ids=prompt_ids[:, start:end],
            attention_mask=full_prompt_mask[:, :end],
            past_key_values=past_key_values,
            use_cache=True,
            return_dict=True,
        )
        past_key_values = prefill_out.past_key_values
    if prefill_out is None:
        raise RuntimeError("Prompt is empty; cannot collect decode layer metrics.")

    next_token = torch.argmax(prefill_out.logits[:, -1, :], dim=-1, keepdim=True)
    generated: list[int] = [int(next_token.item())]
    num_layers = int(getattr(model.config, "num_hidden_layers", 0))
    if num_layers <= 0:
        raise RuntimeError("Could not infer number of transformer layers.")

    mass_sum = np.zeros((num_layers,), dtype=np.float64)
    mass_count = np.zeros((num_layers,), dtype=np.float64)
    entropy_sum = np.zeros((num_layers,), dtype=np.float64)
    entropy_norm_sum = np.zeros((num_layers,), dtype=np.float64)
    entropy_count = np.zeros((num_layers,), dtype=np.float64)
    bos_mass_sum = np.zeros((num_layers,), dtype=np.float64)
    bos_mass_count = np.zeros((num_layers,), dtype=np.float64)
    history_mass_sum = np.zeros((num_layers,), dtype=np.float64)
    history_mass_count = np.zeros((num_layers,), dtype=np.float64)
    cond_entropy_sum = np.zeros((num_layers,), dtype=np.float64)
    cond_entropy_norm_sum = np.zeros((num_layers,), dtype=np.float64)
    cond_entropy_count = np.zeros((num_layers,), dtype=np.float64)
    layer_points: list[list[torch.Tensor]] = [[] for _ in range(num_layers)]

    eos_raw = tokenizer.eos_token_id
    if eos_raw is None:
        eos_ids: set[int] = set()
    elif isinstance(eos_raw, (list, tuple, set)):
        eos_ids = {int(x) for x in eos_raw}
    else:
        eos_ids = {int(eos_raw)}

    attention_mask = torch.cat(
        [full_prompt_mask, torch.ones((1, 1), dtype=full_prompt_mask.dtype, device=input_device)],
        dim=1,
    )
    current_token = next_token.to(input_device)

    while generated and len(generated) <= int(max_new_tokens):
        out = model(
            input_ids=current_token,
            attention_mask=attention_mask,
            past_key_values=past_key_values,
            use_cache=True,
            output_attentions=True,
            output_hidden_states=True,
            return_dict=True,
        )
        if out.attentions is None or out.hidden_states is None:
            raise RuntimeError("forward() did not return attentions/hidden_states. Use eager attention implementation.")

        for layer_idx, attn in enumerate(out.attentions[:num_layers]):
            key_len = int(attn.shape[-1])
            probs = attn.detach()[:, :, -1, :].float()
            safe_probs = probs.clamp_min(1e-12)
            entropy = -(safe_probs * safe_probs.log()).sum(dim=-1).mean()
            entropy_sum[layer_idx] += float(entropy.cpu().item())
            entropy_norm_sum[layer_idx] += float((entropy / np.log(max(2, key_len))).cpu().item())
            entropy_count[layer_idx] += 1.0

            bos_mass = sum_attention_ranges(probs, bos_ranges, key_len)
            bos_mass_sum[layer_idx] += 0.0 if bos_mass is None else float(bos_mass.mean().cpu().item())
            bos_mass_count[layer_idx] += 1.0

            history_start = int(prompt_len)
            history_end = max(history_start, key_len - 1)
            history_mass = sum_attention_ranges(probs, [(history_start, history_end)], key_len)
            history_mass_sum[layer_idx] += 0.0 if history_mass is None else float(history_mass.mean().cpu().item())
            history_mass_count[layer_idx] += 1.0

            cond_entropy, cond_entropy_norm = conditional_attention_entropy(probs, user_ranges, key_len)
            if cond_entropy is not None and cond_entropy_norm is not None:
                cond_entropy_sum[layer_idx] += float(cond_entropy.cpu().item())
                cond_entropy_norm_sum[layer_idx] += float(cond_entropy_norm.cpu().item())
                cond_entropy_count[layer_idx] += 1.0

            mass = sum_attention_ranges(probs, user_ranges, key_len)
            if mass is not None:
                mass_sum[layer_idx] += float(mass.mean().cpu().item())
                mass_count[layer_idx] += 1.0

        for layer_idx in range(num_layers):
            layer_points[layer_idx].append(out.hidden_states[layer_idx + 1][0, -1, :].detach().to("cpu", torch.float32))

        past_key_values = out.past_key_values
        current_id = int(current_token.item())
        if current_id in eos_ids or len(generated) >= int(max_new_tokens):
            break

        next_token = torch.argmax(out.logits[:, -1, :], dim=-1, keepdim=True)
        generated.append(int(next_token.item()))
        current_token = next_token.to(input_device)
        attention_mask = torch.cat(
            [attention_mask, torch.ones((1, 1), dtype=attention_mask.dtype, device=input_device)],
            dim=1,
        )

    user_mass = mass_sum / np.clip(mass_count, 1.0, None)
    entropy = entropy_sum / np.clip(entropy_count, 1.0, None)
    entropy_norm = entropy_norm_sum / np.clip(entropy_count, 1.0, None)
    bos_mass = bos_mass_sum / np.clip(bos_mass_count, 1.0, None)
    history_mass = history_mass_sum / np.clip(history_mass_count, 1.0, None)
    cond_entropy = np.full((num_layers,), np.nan, dtype=np.float64)
    cond_entropy_norm = np.full((num_layers,), np.nan, dtype=np.float64)
    valid = cond_entropy_count > 0
    cond_entropy[valid] = cond_entropy_sum[valid] / cond_entropy_count[valid]
    cond_entropy_norm[valid] = cond_entropy_norm_sum[valid] / cond_entropy_count[valid]
    generated_ids = torch.tensor([generated], dtype=torch.long)
    straightening, curvature = straightening_from_hidden_trajectories(layer_points)
    all_token_straightening = None
    all_token_curvature = None
    if include_all_token_straightening:
        all_token_straightening, all_token_curvature = collect_all_token_straightening(model, prompt_ids, generated_ids)
    generated_text = tokenizer.decode(generated, skip_special_tokens=True)
    return (
        user_mass,
        straightening,
        curvature,
        all_token_straightening,
        all_token_curvature,
        entropy,
        entropy_norm,
        bos_mass,
        history_mass,
        cond_entropy,
        cond_entropy_norm,
        generated_ids,
        generated_text,
    )


def collect_metrics_for_prompt_specs(
    specs: Sequence[TuluPromptSpec],
    *,
    tokenizer,
    model,
    args: argparse.Namespace,
    dataset_label: str,
) -> DecodeLayerMetricsResult:
    if not specs:
        raise ValueError("No prompt specs to analyze")

    build_device = input_device_for_model(model)
    rows: dict[str, list[np.ndarray]] = {
        "user": [],
        "straight": [],
        "curvature": [],
        "all_straight": [],
        "all_curvature": [],
        "entropy": [],
        "entropy_norm": [],
        "bos": [],
        "history": [],
        "cond_entropy": [],
        "cond_entropy_norm": [],
    }
    generated_texts: list[str] = []
    layers = None

    for row_idx, spec in enumerate(specs, start=1):
        layout = build_prompt_layout(
            tokenizer,
            build_device,
            spec,
            chat_template_mode=args.chat_template_mode,
            max_prompt_tokens=args.max_prompt_tokens,
        )
        result = collect_decode_layer_metrics(
            model,
            tokenizer,
            layout,
            max_new_tokens=args.max_new_tokens,
            prefill_chunk_size=args.prefill_chunk_size,
            include_all_token_straightening=args.include_all_token_straightening,
        )
        (
            user_mass,
            straightening,
            curvature,
            all_token_straightening,
            all_token_curvature,
            entropy,
            entropy_norm,
            bos_mass,
            history_mass,
            cond_entropy,
            cond_entropy_norm,
            _generated_ids,
            generated_text,
        ) = result
        if layers is None:
            layers = np.arange(1, int(user_mass.shape[0]) + 1, dtype=np.int32)
        rows["user"].append(user_mass)
        rows["straight"].append(straightening)
        rows["curvature"].append(curvature)
        rows["entropy"].append(entropy)
        rows["entropy_norm"].append(entropy_norm)
        rows["bos"].append(bos_mass)
        rows["history"].append(history_mass)
        rows["cond_entropy"].append(cond_entropy)
        rows["cond_entropy_norm"].append(cond_entropy_norm)
        if args.include_all_token_straightening:
            if all_token_straightening is None or all_token_curvature is None:
                raise RuntimeError("all-token straightening was requested but not returned")
            rows["all_straight"].append(all_token_straightening)
            rows["all_curvature"].append(all_token_curvature)
        generated_texts.append(generated_text)

        if row_idx == 1 or row_idx % int(args.progress_every) == 0 or row_idx == len(specs):
            print(f"[{dataset_label}] {row_idx}/{len(specs)} {spec.leaf_task_id} doc_id={spec.doc_id} prompt_tokens={layout.prompt_len}", flush=True)
        del layout
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if layers is None:
        raise RuntimeError("No metrics were collected")
    return DecodeLayerMetricsResult(
        model_name=args.model,
        model_tag=args.model_tag,
        sample_indices=list(range(len(specs))),
        layers=layers,
        user_prompt_attention_mass=np.stack(rows["user"], axis=0),
        straightening=np.stack(rows["straight"], axis=0),
        curvature=np.stack(rows["curvature"], axis=0),
        generated_texts=generated_texts,
        all_token_straightening=np.stack(rows["all_straight"], axis=0) if args.include_all_token_straightening else None,
        all_token_curvature=np.stack(rows["all_curvature"], axis=0) if args.include_all_token_straightening else None,
        attention_entropy=np.stack(rows["entropy"], axis=0),
        attention_entropy_normalized=np.stack(rows["entropy_norm"], axis=0),
        bos_attention_mass=np.stack(rows["bos"], axis=0),
        decode_history_attention_mass=np.stack(rows["history"], axis=0),
        conditional_prompt_attention_entropy=np.stack(rows["cond_entropy"], axis=0),
        conditional_prompt_attention_entropy_normalized=np.stack(rows["cond_entropy_norm"], axis=0),
        dataset_label=dataset_label,
    )


def concat_results(results: Sequence[DecodeLayerMetricsResult], *, args: argparse.Namespace, dataset_label: str) -> DecodeLayerMetricsResult:
    if not results:
        raise ValueError("No results to concatenate")
    layers = results[0].layers
    for result in results[1:]:
        if not np.array_equal(layers, result.layers):
            raise ValueError("Layer axes do not match across results")
    generated_texts: list[str] = []
    for result in results:
        generated_texts.extend(result.generated_texts)
    has_all_token = all(result.all_token_straightening is not None and result.all_token_curvature is not None for result in results)
    return DecodeLayerMetricsResult(
        model_name=args.model,
        model_tag=args.model_tag,
        sample_indices=list(range(sum(len(result.sample_indices) for result in results))),
        layers=layers,
        user_prompt_attention_mass=np.concatenate([result.user_prompt_attention_mass for result in results], axis=0),
        straightening=np.concatenate([result.straightening for result in results], axis=0),
        curvature=np.concatenate([result.curvature for result in results], axis=0),
        generated_texts=generated_texts,
        all_token_straightening=np.concatenate([result.all_token_straightening for result in results], axis=0) if has_all_token else None,
        all_token_curvature=np.concatenate([result.all_token_curvature for result in results], axis=0) if has_all_token else None,
        attention_entropy=np.concatenate([result.attention_entropy for result in results], axis=0),
        attention_entropy_normalized=np.concatenate([result.attention_entropy_normalized for result in results], axis=0),
        bos_attention_mass=np.concatenate([result.bos_attention_mass for result in results], axis=0),
        decode_history_attention_mass=np.concatenate([result.decode_history_attention_mass for result in results], axis=0),
        conditional_prompt_attention_entropy=np.concatenate([result.conditional_prompt_attention_entropy for result in results], axis=0),
        conditional_prompt_attention_entropy_normalized=np.concatenate([result.conditional_prompt_attention_entropy_normalized for result in results], axis=0),
        dataset_label=dataset_label,
    )


def root_prefix(root_task_id: str, args: argparse.Namespace) -> str:
    suffix = "alltok_buckets_condentropy" if args.include_all_token_straightening else "decode_buckets_condentropy"
    return f"speed_tulu3dev_{slugify(root_task_id)}_{args.samples_per_root_task:04d}_{suffix}"


def category_prefix(category: str, sample_count: int, args: argparse.Namespace) -> str:
    suffix = "alltok_buckets_condentropy" if args.include_all_token_straightening else "decode_buckets_condentropy"
    return f"speed_tulu3dev_{category.lower()}_{sample_count:04d}_{suffix}"


def nanmean_sem(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.asarray(values, dtype=np.float64)
    finite = np.isfinite(values)
    count = finite.sum(axis=0).astype(np.float64)
    safe = np.where(finite, values, np.nan)
    mean = np.full(values.shape[1], np.nan, dtype=np.float64)
    sem = np.full(values.shape[1], np.nan, dtype=np.float64)
    valid = count > 0
    if np.any(valid):
        mean[valid] = np.nanmean(safe[:, valid], axis=0)
    enough = count > 1
    if np.any(enough):
        std = np.nanstd(safe[:, enough], axis=0, ddof=1)
        sem[enough] = std / np.sqrt(count[enough])
    sem[count == 1] = 0.0
    return mean, sem


def save_layer_metrics_csv(result: DecodeLayerMetricsResult, csv_path: Path) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "sample_index",
        "layer",
        "user_prompt_attention_mass",
        "curvature",
        "straightening",
        "attention_entropy",
        "attention_entropy_normalized",
        "bos_attention_mass",
        "decode_history_attention_mass",
        "conditional_prompt_attention_entropy",
        "conditional_prompt_attention_entropy_normalized",
    ]
    has_all_token = result.all_token_straightening is not None and result.all_token_curvature is not None
    if has_all_token:
        fieldnames.extend(["all_token_curvature", "all_token_straightening"])
    fieldnames.append("generated_text")
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row_idx, sample_index in enumerate(result.sample_indices):
            generated_text = result.generated_texts[row_idx] if row_idx < len(result.generated_texts) else ""
            for layer_idx, layer in enumerate(result.layers):
                row = {
                    "sample_index": int(sample_index),
                    "layer": int(layer),
                    "user_prompt_attention_mass": float(result.user_prompt_attention_mass[row_idx, layer_idx]),
                    "curvature": float(result.curvature[row_idx, layer_idx]),
                    "straightening": float(result.straightening[row_idx, layer_idx]),
                    "attention_entropy": float(result.attention_entropy[row_idx, layer_idx]),
                    "attention_entropy_normalized": float(result.attention_entropy_normalized[row_idx, layer_idx]),
                    "bos_attention_mass": float(result.bos_attention_mass[row_idx, layer_idx]),
                    "decode_history_attention_mass": float(result.decode_history_attention_mass[row_idx, layer_idx]),
                    "conditional_prompt_attention_entropy": float(result.conditional_prompt_attention_entropy[row_idx, layer_idx]),
                    "conditional_prompt_attention_entropy_normalized": float(result.conditional_prompt_attention_entropy_normalized[row_idx, layer_idx]),
                    "generated_text": generated_text,
                }
                if has_all_token:
                    row["all_token_curvature"] = float(result.all_token_curvature[row_idx, layer_idx])
                    row["all_token_straightening"] = float(result.all_token_straightening[row_idx, layer_idx])
                writer.writerow(row)
    result.csv_path = str(csv_path)


def load_decode_layer_metrics_csv(csv_path: Path, *, args: argparse.Namespace, dataset_label: str) -> DecodeLayerMetricsResult:
    rows = list(csv.DictReader(csv_path.open(encoding="utf-8")))
    if not rows:
        raise ValueError(f"No rows found in {csv_path}")
    sample_indices = sorted({int(row["sample_index"]) for row in rows})
    layers = np.array(sorted({int(row["layer"]) for row in rows}), dtype=np.int32)
    sample_pos = {sample_index: idx for idx, sample_index in enumerate(sample_indices)}
    layer_pos = {layer: idx for idx, layer in enumerate(layers)}
    shape = (len(sample_indices), len(layers))

    def matrix(name: str) -> np.ndarray:
        out = np.full(shape, np.nan, dtype=np.float64)
        for row in rows:
            out[sample_pos[int(row["sample_index"])], layer_pos[int(row["layer"])]] = float(row[name])
        return out

    generated_texts = [""] * len(sample_indices)
    for row in rows:
        generated_texts[sample_pos[int(row["sample_index"])]] = row.get("generated_text", "")

    has_all = "all_token_straightening" in rows[0] and "all_token_curvature" in rows[0]
    return DecodeLayerMetricsResult(
        model_name=args.model,
        model_tag=args.model_tag,
        sample_indices=sample_indices,
        layers=layers,
        user_prompt_attention_mass=matrix("user_prompt_attention_mass"),
        straightening=matrix("straightening"),
        curvature=matrix("curvature"),
        generated_texts=generated_texts,
        all_token_straightening=matrix("all_token_straightening") if has_all else None,
        all_token_curvature=matrix("all_token_curvature") if has_all else None,
        attention_entropy=matrix("attention_entropy"),
        attention_entropy_normalized=matrix("attention_entropy_normalized"),
        bos_attention_mass=matrix("bos_attention_mass"),
        decode_history_attention_mass=matrix("decode_history_attention_mass"),
        conditional_prompt_attention_entropy=matrix("conditional_prompt_attention_entropy"),
        conditional_prompt_attention_entropy_normalized=matrix("conditional_prompt_attention_entropy_normalized"),
        dataset_label=dataset_label,
        csv_path=str(csv_path),
    )


def plot_line(result: DecodeLayerMetricsResult, values: np.ndarray, save_path: Path, *, ylabel: str, title: str, color: str) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    layers = np.asarray(result.layers)
    mean, sem = nanmean_sem(values)
    fig, ax = plt.subplots(figsize=(5.0, 3.0), dpi=300)
    ax.plot(layers, mean, marker="o", linewidth=1.5, markersize=3.0, color=color)
    ax.fill_between(layers, mean - sem, mean + sem, color=color, alpha=0.18, linewidth=0)
    ax.set_xlabel("Layer")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(alpha=0.25, linewidth=0.6)
    fig.tight_layout()
    fig.savefig(str(save_path), bbox_inches="tight")
    fig.savefig(str(save_path.with_suffix(".pdf")), bbox_inches="tight")
    plt.close(fig)


def plot_dual(
    result: DecodeLayerMetricsResult,
    left_values: np.ndarray,
    right_values: np.ndarray,
    save_path: Path,
    *,
    left_label: str,
    right_label: str,
    right_invert: bool = False,
) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    layers = np.asarray(result.layers)
    left_mean, left_sem = nanmean_sem(left_values)
    right_mean, right_sem = nanmean_sem(right_values)
    fig, ax1 = plt.subplots(figsize=(5.4, 3.2), dpi=300)
    ax2 = ax1.twinx()
    left_color = "#1f77b4"
    right_color = "#d95f02"
    ax1.plot(layers, left_mean, marker="o", linewidth=1.6, markersize=3.0, color=left_color, label=left_label)
    ax1.fill_between(layers, left_mean - left_sem, left_mean + left_sem, color=left_color, alpha=0.16, linewidth=0)
    ax2.plot(layers, right_mean, marker="s", linewidth=1.6, markersize=2.8, color=right_color, label=right_label)
    ax2.fill_between(layers, right_mean - right_sem, right_mean + right_sem, color=right_color, alpha=0.16, linewidth=0)
    ax1.set_xlabel("Layer")
    ax1.set_ylabel(left_label, color=left_color)
    ax2.set_ylabel(right_label, color=right_color)
    if right_invert:
        ax2.invert_yaxis()
    ax1.grid(alpha=0.25, linewidth=0.6)
    fig.suptitle(f"{result.model_tag} | {result.dataset_label} n={len(result.sample_indices)}", fontsize=10)
    fig.tight_layout()
    fig.savefig(str(save_path), bbox_inches="tight")
    fig.savefig(str(save_path.with_suffix(".pdf")), bbox_inches="tight")
    plt.close(fig)


def save_decode_layer_metric_plots(result: DecodeLayerMetricsResult, output_dir: Path, *, prefix: str) -> DecodeLayerMetricsResult:
    output_dir.mkdir(parents=True, exist_ok=True)
    save_layer_metrics_csv(result, output_dir / f"{prefix}_decode_layer_metrics.csv")
    plot_line(
        result,
        result.user_prompt_attention_mass,
        output_dir / f"{prefix}_decode_user_prompt_attention_mass_by_layer.png",
        ylabel="User-prompt attention mass",
        title=f"{result.model_tag} | {result.dataset_label} n={len(result.sample_indices)}",
        color="#1f77b4",
    )
    plot_line(
        result,
        result.straightening,
        output_dir / f"{prefix}_decode_straightening_by_layer.png",
        ylabel="Decode straightening (rad)",
        title=f"{result.model_tag} | {result.dataset_label} n={len(result.sample_indices)}",
        color="#d95f02",
    )
    result.combined_plot_path = str(output_dir / f"{prefix}_decode_attention_straightening_overlay.png")
    plot_dual(
        result,
        result.user_prompt_attention_mass,
        result.straightening,
        Path(result.combined_plot_path),
        left_label="User-prompt attention mass",
        right_label="Decode straightening",
    )
    if result.all_token_straightening is not None:
        result.all_token_combined_plot_path = str(output_dir / f"{prefix}_user_prompt_attention_all_token_straightening_overlay.png")
        plot_dual(
            result,
            result.user_prompt_attention_mass,
            result.all_token_straightening,
            Path(result.all_token_combined_plot_path),
            left_label="User-prompt attention mass",
            right_label="All-token straightening",
        )
    if result.attention_entropy_normalized is not None:
        result.attention_entropy_plot_path = str(output_dir / f"{prefix}_decode_attention_entropy_by_layer.png")
        plot_line(
            result,
            result.attention_entropy_normalized,
            Path(result.attention_entropy_plot_path),
            ylabel="Normalized entropy",
            title=f"{result.model_tag} | {result.dataset_label} decode attention entropy",
            color="#7570b3",
        )
    if result.conditional_prompt_attention_entropy_normalized is not None:
        result.conditional_prompt_entropy_plot_path = str(output_dir / f"{prefix}_conditional_prompt_attention_entropy_by_layer.png")
        plot_dual(
            result,
            result.user_prompt_attention_mass,
            result.conditional_prompt_attention_entropy_normalized,
            Path(result.conditional_prompt_entropy_plot_path),
            left_label="User-prompt attention mass",
            right_label="Conditional prompt entropy",
            right_invert=True,
        )
        result.straightening_entropy_plot_path = str(output_dir / f"{prefix}_straightening_attention_entropy_overlay.png")
        straight_source = result.all_token_straightening if result.all_token_straightening is not None else result.straightening
        plot_dual(
            result,
            straight_source,
            result.conditional_prompt_attention_entropy_normalized,
            Path(result.straightening_entropy_plot_path),
            left_label="Straightening",
            right_label="Conditional prompt entropy",
            right_invert=True,
        )
    if result.bos_attention_mass is not None and result.decode_history_attention_mass is not None:
        result.attention_bucket_plot_path = str(output_dir / f"{prefix}_decode_attention_bucket_mass_by_layer.png")
        plot_attention_buckets(result, Path(result.attention_bucket_plot_path))
    return result


def plot_attention_buckets(result: DecodeLayerMetricsResult, save_path: Path) -> None:
    save_path.parent.mkdir(parents=True, exist_ok=True)
    layers = np.asarray(result.layers)
    fig, ax = plt.subplots(figsize=(5.4, 3.2), dpi=300)
    series = [
        ("User prompt", result.user_prompt_attention_mass, "#1f77b4"),
        ("BoS", result.bos_attention_mass, "#7570b3"),
        ("Decode history", result.decode_history_attention_mass, "#66a61e"),
    ]
    for label, values, color in series:
        mean, sem = nanmean_sem(values)
        ax.plot(layers, mean, marker="o", linewidth=1.5, markersize=2.8, label=label, color=color)
        ax.fill_between(layers, mean - sem, mean + sem, color=color, alpha=0.12, linewidth=0)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Attention mass")
    ax.set_title(f"{result.model_tag} | {result.dataset_label} attention buckets")
    ax.grid(alpha=0.25, linewidth=0.6)
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(str(save_path), bbox_inches="tight")
    fig.savefig(str(save_path.with_suffix(".pdf")), bbox_inches="tight")
    plt.close(fig)


def pearson_finite(x, y) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mask = np.isfinite(x) & np.isfinite(y)
    if int(mask.sum()) < 3:
        return float("nan")
    x = x[mask] - np.nanmean(x[mask])
    y = y[mask] - np.nanmean(y[mask])
    denom = np.sqrt(np.sum(x * x) * np.sum(y * y))
    if float(denom) <= 0.0:
        return float("nan")
    return float(np.sum(x * y) / denom)


def best_lag_correlation(straight, entropy, *, max_lag: int) -> dict[str, float | int]:
    straight = np.asarray(straight, dtype=np.float64)
    selectivity = -np.asarray(entropy, dtype=np.float64)
    best: dict[str, float | int] = {"lag": 0, "corr": float("nan")}
    for lag in range(-int(max_lag), int(max_lag) + 1):
        if lag < 0:
            x = straight[-lag:]
            y = selectivity[:lag]
        elif lag > 0:
            x = straight[:-lag]
            y = selectivity[lag:]
        else:
            x = straight
            y = selectivity
        corr = pearson_finite(x, y)
        if np.isnan(float(best["corr"])) or (np.isfinite(corr) and corr > float(best["corr"])):
            best = {"lag": int(lag), "corr": float(corr)}
    return best


def summarize_alignment(result: DecodeLayerMetricsResult, *, straightening_kind: str, max_lag: int) -> dict[str, float | int | str]:
    entropy_values = result.conditional_prompt_attention_entropy_normalized
    if entropy_values is None:
        entropy_values = result.attention_entropy_normalized
    if entropy_values is None:
        raise ValueError(f"{result.dataset_label}: attention entropy is missing")
    if straightening_kind == "all_token" and result.all_token_straightening is not None:
        straight_values = result.all_token_straightening
    else:
        straight_values = result.straightening

    layers = np.asarray(result.layers)
    mass_mean = np.nanmean(result.user_prompt_attention_mass, axis=0)
    straight_mean = np.nanmean(straight_values, axis=0)
    entropy_mean = np.nanmean(entropy_values, axis=0)
    mass_peak_pos = int(np.nanargmax(mass_mean))
    straight_peak_pos = int(np.nanargmax(straight_mean))
    entropy_min_pos = int(np.nanargmin(entropy_mean))
    best_lag = best_lag_correlation(straight_mean, entropy_mean, max_lag=max_lag)
    sample_peak_pos = np.nanargmax(straight_values, axis=1)
    sample_entropy_min_pos = np.nanargmin(entropy_values, axis=1)
    sample_delta_layers = layers[sample_entropy_min_pos] - layers[sample_peak_pos]

    return {
        "label": result.dataset_label,
        "n": int(len(result.sample_indices)),
        "straightening_kind": straightening_kind,
        "prompt_mass_peak_layer": int(layers[mass_peak_pos]),
        "straightening_peak_layer": int(layers[straight_peak_pos]),
        "entropy_min_layer": int(layers[entropy_min_pos]),
        "entropy_min_minus_straight_peak": int(layers[entropy_min_pos] - layers[straight_peak_pos]),
        "entropy_min_minus_prompt_mass_peak": int(layers[entropy_min_pos] - layers[mass_peak_pos]),
        "corr_straight_entropy": pearson_finite(straight_mean, entropy_mean),
        "corr_straight_selectivity": pearson_finite(straight_mean, -entropy_mean),
        "best_selectivity_lag_layers": int(best_lag["lag"]),
        "best_selectivity_lag_corr": float(best_lag["corr"]),
        "sample_delta_mean": float(np.nanmean(sample_delta_layers)),
        "sample_delta_std": float(np.nanstd(sample_delta_layers)),
        "sample_exact_alignment_rate": float(np.mean(sample_delta_layers == 0.0)),
        "sample_within_1_layer_rate": float(np.mean(np.abs(sample_delta_layers) <= 1.0)),
        "sample_within_2_layers_rate": float(np.mean(np.abs(sample_delta_layers) <= 2.0)),
    }


def write_rows(rows: Sequence[dict[str, float | int | str]], path: Path) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def plot_category_comparison(category_results: dict[str, DecodeLayerMetricsResult], save_path: Path, *, straightening_kind: str, model_tag: str) -> None:
    if not category_results:
        return
    save_path.parent.mkdir(parents=True, exist_ok=True)
    categories = [category for category in DEFAULT_CATEGORY_TASKS if category in category_results]
    colors = {
        "MATH": "#d95f02",
        "CODING": "#1b9e77",
        "REASONING": "#7570b3",
        "KNOWLEDGE": "#e7298a",
        "INSTRUCTION": "#66a61e",
    }
    fig, axes = plt.subplots(1, 3, figsize=(11.2, 3.2), dpi=300, sharex=True)
    for category in categories:
        result = category_results[category]
        layers = np.asarray(result.layers)
        color = colors.get(category)
        prompt_mean, prompt_sem = nanmean_sem(result.user_prompt_attention_mass)
        entropy_values = result.conditional_prompt_attention_entropy_normalized
        if entropy_values is None:
            entropy_values = result.attention_entropy_normalized
        straight_values = result.all_token_straightening if straightening_kind == "all_token" and result.all_token_straightening is not None else result.straightening
        entropy_mean, entropy_sem = nanmean_sem(entropy_values)
        straight_mean, straight_sem = nanmean_sem(straight_values)
        axes[0].plot(layers, prompt_mean, linewidth=1.6, marker="o", markersize=2.8, color=color, label=category)
        axes[0].fill_between(layers, prompt_mean - prompt_sem, prompt_mean + prompt_sem, color=color, alpha=0.12, linewidth=0)
        axes[1].plot(layers, entropy_mean, linewidth=1.6, marker="s", markersize=2.6, color=color)
        axes[1].fill_between(layers, entropy_mean - entropy_sem, entropy_mean + entropy_sem, color=color, alpha=0.12, linewidth=0)
        axes[2].plot(layers, straight_mean, linewidth=1.6, marker="^", markersize=2.8, color=color)
        axes[2].fill_between(layers, straight_mean - straight_sem, straight_mean + straight_sem, color=color, alpha=0.12, linewidth=0)
    axes[0].set_title("User prompt attention")
    axes[0].set_ylabel("Attention mass")
    axes[1].set_title("Conditional prompt entropy")
    axes[1].set_ylabel("Normalized entropy")
    axes[1].invert_yaxis()
    axes[2].set_title("Straightening")
    axes[2].set_ylabel("Straightening (rad)")
    for ax in axes:
        ax.set_xlabel("Layer")
        ax.grid(alpha=0.25, linewidth=0.6)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 5), frameon=False, fontsize=8)
    fig.suptitle(f"{model_tag} | Tulu3 DEV category layer diagnostics", y=1.02, fontsize=11)
    fig.tight_layout(rect=(0, 0.12, 1, 1))
    fig.savefig(str(save_path), bbox_inches="tight")
    fig.savefig(str(save_path.with_suffix(".pdf")), bbox_inches="tight")
    plt.close(fig)


def default_search_roots() -> list[Path]:
    candidates = [
        os.environ.get("SPEED_LAYER_METRICS_REQUESTS_SEARCH_ROOT", ""),
        os.environ.get("SPEED_EVAL_OUTPUT_ROOT", ""),
        os.environ.get("SPEED_EVAL_BASE_OUTPUT_ROOT", ""),
        str(REPO_ROOT / "eval_outputs"),
        str(REPO_ROOT / "IT_eval_outputs"),
    ]
    roots: list[Path] = []
    for raw in candidates:
        for token in split_tokens(raw):
            roots.append(Path(token).expanduser())
    return roots


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Collect SPEED Tulu3 DEV decode-layer diagnostics.")
    parser.add_argument("--model", default=os.environ.get("SPEED_LAYER_METRICS_MODEL", "meta-llama/Llama-3.1-8B-Instruct"))
    parser.add_argument("--model-tag", default=os.environ.get("SPEED_LAYER_METRICS_MODEL_TAG", "llama3"))
    parser.add_argument("--categories", default=os.environ.get("SPEED_LAYER_METRICS_CATEGORIES", ""))
    parser.add_argument("--samples-per-root-task", type=int, default=int(os.environ.get("SPEED_LAYER_METRICS_SAMPLES_PER_ROOT_TASK", "100")))
    parser.add_argument("--max-new-tokens", type=int, default=int(os.environ.get("SPEED_LAYER_METRICS_MAX_NEW_TOKENS", "64")))
    parser.add_argument("--max-prompt-tokens", type=int, default=int(os.environ.get("SPEED_LAYER_METRICS_MAX_PROMPT_TOKENS", os.environ.get("OE_EVAL_MAX_LENGTH", "4096"))))
    parser.add_argument("--prefill-chunk-size", type=int, default=int(os.environ.get("SPEED_LAYER_METRICS_PREFILL_CHUNK_SIZE", "512")))
    parser.add_argument("--device", default=os.environ.get("SPEED_LAYER_METRICS_DEVICE", "cuda" if torch.cuda.is_available() else "cpu"))
    parser.add_argument("--device-map", default=os.environ.get("SPEED_LAYER_METRICS_DEVICE_MAP", "none"))
    parser.add_argument("--chat-template-mode", default=os.environ.get("SPEED_LAYER_METRICS_CHAT_TEMPLATE_MODE", "hf_tokenizer"))
    parser.add_argument("--requests-run-dir", type=Path, default=Path(os.environ["SPEED_LAYER_METRICS_REQUESTS_RUN_DIR"]) if os.environ.get("SPEED_LAYER_METRICS_REQUESTS_RUN_DIR") else None)
    parser.add_argument("--requests-search-root", type=Path, action="append", default=None)
    parser.add_argument("--output-dir", type=Path, default=Path(os.environ.get("SPEED_LAYER_METRICS_OUTPUT_DIR", REPO_ROOT / "attention_outputs" / "speed_tulu3dev_decode_layer_metrics")))
    parser.add_argument("--force-recompute", action="store_true", default=is_true(os.environ.get("SPEED_LAYER_METRICS_FORCE_RECOMPUTE")))
    parser.add_argument("--skip-missing-requests", action="store_true", default=is_true(os.environ.get("SPEED_LAYER_METRICS_SKIP_MISSING_REQUESTS")))
    parser.add_argument("--trust-remote-code", action="store_true", default=is_true(os.environ.get("SPEED_LAYER_METRICS_TRUST_REMOTE_CODE")))
    parser.add_argument("--no-all-token-straightening", dest="include_all_token_straightening", action="store_false")
    parser.set_defaults(include_all_token_straightening=not is_true(os.environ.get("SPEED_LAYER_METRICS_NO_ALL_TOKEN_STRAIGHTENING")))
    parser.add_argument("--progress-every", type=int, default=int(os.environ.get("SPEED_LAYER_METRICS_PROGRESS_EVERY", "10")))
    parser.add_argument("--entropy-max-lag", type=int, default=int(os.environ.get("SPEED_LAYER_METRICS_ENTROPY_MAX_LAG", "8")))
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    root_dir = output_dir / "root_tasks"
    category_dir = output_dir / "categories"
    root_dir.mkdir(parents=True, exist_ok=True)
    category_dir.mkdir(parents=True, exist_ok=True)

    category_tasks = selected_category_tasks(args.categories)
    search_roots = [root.resolve() for root in (args.requests_search_root or default_search_roots())]
    requests_run_dir = args.requests_run_dir.resolve() if args.requests_run_dir is not None else None

    print("repo =", REPO_ROOT, flush=True)
    print("output_dir =", output_dir, flush=True)
    print("model =", args.model, flush=True)
    print("model_tag =", args.model_tag, flush=True)
    print("categories =", ",".join(category_tasks), flush=True)
    print("samples_per_root_task =", args.samples_per_root_task, flush=True)
    print("requests_run_dir =", requests_run_dir, flush=True)
    print("requests_search_roots =", search_roots, flush=True)
    print("cuda =", torch.cuda.is_available(), flush=True)
    if torch.cuda.is_available():
        print("visible cuda:0 =", torch.cuda.get_device_name(0), flush=True)

    root_results: dict[str, DecodeLayerMetricsResult] = {}
    missing_roots: list[str] = []
    tokenizer = model = None
    try:
        for category, root_task_ids in category_tasks.items():
            for root_task_id in root_task_ids:
                prefix = root_prefix(root_task_id, args)
                csv_path = root_dir / f"{prefix}_decode_layer_metrics.csv"
                dataset_label = f"Tulu3 DEV {root_task_id}"
                if csv_path.exists() and not args.force_recompute:
                    result = load_decode_layer_metrics_csv(csv_path, args=args, dataset_label=dataset_label)
                    print(f"[cache] {root_task_id}: {csv_path}", flush=True)
                else:
                    try:
                        specs = collect_prompt_specs_for_root(
                            category=category,
                            root_task_id=root_task_id,
                            samples_per_root_task=args.samples_per_root_task,
                            requests_run_dir=requests_run_dir,
                            search_roots=search_roots,
                        )
                    except FileNotFoundError:
                        if not args.skip_missing_requests:
                            raise
                        missing_roots.append(root_task_id)
                        print(f"[warn] missing requests for {root_task_id}; skipping", flush=True)
                        continue
                    if tokenizer is None or model is None:
                        tokenizer, model = load_model_and_tokenizer(args)
                    save_prompt_spec_metadata(specs, root_dir / f"{prefix}_samples.csv")
                    result = collect_metrics_for_prompt_specs(
                        specs,
                        tokenizer=tokenizer,
                        model=model,
                        args=args,
                        dataset_label=dataset_label,
                    )
                    result = save_decode_layer_metric_plots(result, root_dir, prefix=prefix)
                root_results[root_task_id] = result
    finally:
        if model is not None:
            del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if not root_results:
        raise RuntimeError("No root task metrics were collected or loaded.")

    straightening_kind = "all_token" if args.include_all_token_straightening else "decode"
    root_alignment_rows = [
        summarize_alignment(result, straightening_kind=straightening_kind, max_lag=args.entropy_max_lag)
        for result in root_results.values()
    ]
    root_alignment_csv = root_dir / "speed_tulu3dev_root_straightening_entropy_alignment.csv"
    write_rows(root_alignment_rows, root_alignment_csv)

    category_alignment_rows: list[dict[str, float | int | str]] = []
    category_results: dict[str, DecodeLayerMetricsResult] = {}
    for category, root_task_ids in category_tasks.items():
        group = [root_results[root_task_id] for root_task_id in root_task_ids if root_task_id in root_results]
        if not group:
            continue
        sample_count = sum(len(result.sample_indices) for result in group)
        category_result = concat_results(group, args=args, dataset_label=f"Tulu3 DEV {category}")
        category_result = save_decode_layer_metric_plots(category_result, category_dir, prefix=category_prefix(category, sample_count, args))
        category_results[category] = category_result
        alignment = summarize_alignment(category_result, straightening_kind=straightening_kind, max_lag=args.entropy_max_lag)
        category_alignment_rows.append(alignment)
        print("", flush=True)
        print(category, flush=True)
        print("n =", len(category_result.sample_indices), flush=True)
        print("peak user-prompt-attn layer =", alignment["prompt_mass_peak_layer"], flush=True)
        print("peak straightening layer =", alignment["straightening_peak_layer"], flush=True)
        print("min normalized entropy layer =", alignment["entropy_min_layer"], flush=True)
        print("straight/selectivity corr =", alignment["corr_straight_selectivity"], flush=True)
        print("category csv =", category_result.csv_path, flush=True)
        print("decode combined =", category_result.combined_plot_path, flush=True)
        print("all-token combined =", category_result.all_token_combined_plot_path, flush=True)
        print("attention bucket plot =", category_result.attention_bucket_plot_path, flush=True)

    category_alignment_csv = category_dir / "speed_tulu3dev_category_straightening_entropy_alignment.csv"
    write_rows(category_alignment_rows, category_alignment_csv)
    comparison_plot = category_dir / "speed_tulu3dev_category_comparison_layer_diagnostics.png"
    plot_category_comparison(
        category_results,
        comparison_plot,
        straightening_kind=straightening_kind,
        model_tag=args.model_tag,
    )
    if missing_roots:
        (output_dir / "missing_request_roots.txt").write_text("\n".join(missing_roots) + "\n", encoding="utf-8")

    print("", flush=True)
    print("root alignment csv =", root_alignment_csv, flush=True)
    print("category alignment csv =", category_alignment_csv, flush=True)
    print("category comparison plot =", comparison_plot, flush=True)
    return 0


def save_prompt_spec_metadata(specs: Sequence[TuluPromptSpec], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["local_index", "category", "root_task_id", "leaf_task_id", "doc_id", "request_type"],
        )
        writer.writeheader()
        for spec in specs:
            writer.writerow(
                {
                    "local_index": spec.local_index,
                    "category": spec.category,
                    "root_task_id": spec.root_task_id,
                    "leaf_task_id": spec.leaf_task_id,
                    "doc_id": spec.doc_id,
                    "request_type": spec.request_type,
                }
            )


if __name__ == "__main__":
    raise SystemExit(main())
