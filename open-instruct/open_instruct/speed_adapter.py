from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.checkpoint import checkpoint as _activation_checkpoint
from transformers import DataCollatorForSeq2Seq
from transformers.models.auto.modeling_auto import MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES

from open_instruct import logger_utils

logger = logger_utils.setup_logger(__name__)


SPEED_SYSTEM_IDS_KEY = "speed_system_ids"
SPEED_SYSTEM_MASK_KEY = "speed_system_attention_mask"
SPEED_USER_IDS_KEY = "speed_user_ids"
SPEED_USER_MASK_KEY = "speed_user_attention_mask"
SPEED_ASSISTANT_IDS_KEY = "speed_assistant_ids"
SPEED_ASSISTANT_MASK_KEY = "speed_assistant_attention_mask"
SPEED_LABELS_KEY = "speed_labels"
SPEED_CONTEXTS_KEY = "_speed_contexts"
PREFILL_SYSTEM_IDS_KEY = "prefill_system_ids"
PREFILL_SYSTEM_MASK_KEY = "prefill_system_attention_mask"
PREFILL_USER_IDS_KEY = "prefill_user_ids"
PREFILL_USER_MASK_KEY = "prefill_user_attention_mask"
PREFILL_ASSISTANT_IDS_KEY = "prefill_assistant_ids"
PREFILL_ASSISTANT_MASK_KEY = "prefill_assistant_attention_mask"
PREFILL_LABELS_KEY = "prefill_labels"
PREFILL_LOWER_SYSTEM_LEN_KEY = "prefill_lower_system_len"
ASSISTANT_HEADER_START_KEY = "assistant_header_start"
_WARNED_BATCHED_LAST_TURN_FALLBACK = False


def _warn_batched_last_turn_fallback_once(message: str) -> None:
    global _WARNED_BATCHED_LAST_TURN_FALLBACK
    if _WARNED_BATCHED_LAST_TURN_FALLBACK:
        return
    _WARNED_BATCHED_LAST_TURN_FALLBACK = True
    logger.warning(message)


def install_speed_modeling(modeling_path: str, model_family: str = "llama") -> None:
    """Load SPEED modeling into the corresponding transformers module path."""
    path = Path(modeling_path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"SPEED modeling file not found: {path}")

    family = (model_family or "llama").strip().lower()
    if family == "llama":
        import transformers.models.llama  # noqa: F401

        target_name = "transformers.models.llama.modeling_llama"
        expected = ("LlamaModel", "LlamaForCausalLM")
    elif family == "qwen3":
        import transformers.models.qwen3  # noqa: F401

        target_name = "transformers.models.qwen3.modeling_qwen3"
        expected = ("Qwen3Model", "Qwen3ForCausalLM")
    elif family == "mistral":
        import transformers.models.mistral  # noqa: F401

        target_name = "transformers.models.mistral.modeling_mistral"
        expected = ("MistralModel", "MistralForCausalLM")
    elif family == "ministral3":
        import transformers.models.ministral3  # noqa: F401

        target_name = "transformers.models.ministral3.modeling_ministral3"
        expected = ("Ministral3Model", "Ministral3ForCausalLM")
    elif family == "mistral3":
        import transformers.models.mistral3  # noqa: F401

        target_name = "transformers.models.mistral3.modeling_mistral3"
        expected = ("Mistral3Model", MODEL_FOR_IMAGE_TEXT_TO_TEXT_MAPPING_NAMES["mistral3"])
    else:
        raise ValueError(f"Unsupported modeling_family for SPEED: {model_family}")

    if target_name in sys.modules:
        del sys.modules[target_name]
    model_dir = str(path.parent)
    if model_dir not in sys.path:
        sys.path.insert(0, model_dir)
    spec = importlib.util.spec_from_file_location(target_name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load SPEED modeling spec from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[target_name] = module
    spec.loader.exec_module(module)

    for klass in expected:
        if not hasattr(module, klass):
            raise RuntimeError(f"{path} does not define required class: {klass}")
    logger.info("Installed SPEED modeling from %s into %s", path, target_name)


def _unwrap_model(model):
    m = model
    if hasattr(m, "module"):
        m = m.module
    return m


def _iter_unwrapped_candidates(model):
    seen: set[int] = set()
    stack = [_unwrap_model(model)]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        yield current
        get_base_model = getattr(current, "get_base_model", None)
        if callable(get_base_model):
            try:
                stack.append(get_base_model())
            except Exception:
                pass
        for attr in ("base_model", "model", "language_model"):
            try:
                child = getattr(current, attr)
            except Exception:
                continue
            if child is not None and child is not current:
                stack.append(child)


def _find_causal_lm_parts(model):
    for candidate in _iter_unwrapped_candidates(model):
        candidate_module = type(candidate).__module__
        if candidate_module.startswith("peft."):
            continue
        lm_head = getattr(candidate, "lm_head", None)
        if not isinstance(lm_head, torch.nn.Module):
            continue
        backbone_name = str(getattr(candidate, "base_model_prefix", "model") or "model")
        backbone = getattr(candidate, backbone_name, None)
        if not isinstance(backbone, torch.nn.Module):
            backbone = getattr(candidate, "model", None)
        if not isinstance(backbone, torch.nn.Module) or backbone is candidate:
            continue
        config = getattr(candidate, "config", getattr(backbone, "config", None))
        vocab_size = int(getattr(config, "vocab_size", 0) or 0)
        if vocab_size <= 0:
            vocab_size = int(getattr(lm_head, "out_features", 0) or 0)
        if vocab_size <= 0:
            continue
        return backbone, lm_head, vocab_size
    raise RuntimeError("Could not find a CausalLM backbone and lm_head for chunked vanilla CE.")


def compute_vanilla_chunked_ce_loss(
    model,
    batch: dict[str, Any],
    *,
    chunk_tokens: int,
    use_checkpoint: bool = True,
) -> torch.Tensor:
    """Compute standard CausalLM loss without materializing full-sequence logits."""

    if "labels" not in batch:
        raise ValueError("chunked vanilla CE requires labels in the batch.")
    backbone, lm_head, vocab_size = _find_causal_lm_parts(model)
    model_inputs = {}
    for key in ("input_ids", "attention_mask", "position_ids"):
        value = batch.get(key)
        if value is not None:
            model_inputs[key] = value

    outputs = backbone(**model_inputs, use_cache=False)
    hidden_states = getattr(outputs, "last_hidden_state", None)
    if hidden_states is None:
        hidden_states = outputs[0]
    labels = batch["labels"].to(device=hidden_states.device)
    shift_labels = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
    if shift_labels.size(1) != hidden_states.size(1):
        raise ValueError(
            "chunked vanilla CE requires labels and hidden states to have the same sequence length; "
            f"got labels={shift_labels.size(1)}, hidden_states={hidden_states.size(1)}."
        )

    chunk_tokens = max(1, int(chunk_tokens))
    total_loss = hidden_states.new_zeros((), dtype=torch.float32)
    total_items = shift_labels.new_zeros((), dtype=torch.long)
    checkpoint_chunks = bool(use_checkpoint) and bool(hidden_states.requires_grad)

    def chunk_loss(chunk_hidden: torch.Tensor, chunk_labels: torch.Tensor) -> torch.Tensor:
        chunk_logits = lm_head(chunk_hidden).float()
        return torch.nn.functional.cross_entropy(
            chunk_logits.reshape(-1, vocab_size),
            chunk_labels.reshape(-1).to(device=chunk_logits.device),
            ignore_index=-100,
            reduction="sum",
        )

    for start in range(0, int(hidden_states.size(1)), chunk_tokens):
        end = min(start + chunk_tokens, int(hidden_states.size(1)))
        chunk_labels = shift_labels[:, start:end]
        valid_items = (chunk_labels != -100).sum()
        if int(valid_items.item()) == 0:
            continue
        chunk_hidden = hidden_states[:, start:end, :]
        if checkpoint_chunks:
            loss_sum = _activation_checkpoint(chunk_loss, chunk_hidden, chunk_labels, use_reentrant=False)
        else:
            loss_sum = chunk_loss(chunk_hidden, chunk_labels)
        total_loss = total_loss + loss_sum
        total_items = total_items + valid_items

    if int(total_items.item()) == 0:
        return hidden_states.sum().float() * 0.0
    return total_loss / total_items.to(device=total_loss.device, dtype=total_loss.dtype)


def _get_speed_step_fn(model):
    candidates = []
    m = _unwrap_model(model)
    candidates.append(m)
    if hasattr(m, "base_model"):
        candidates.append(getattr(m, "base_model"))
    if hasattr(m, "get_base_model"):
        try:
            candidates.append(m.get_base_model())
        except Exception:
            pass
    if hasattr(m, "model"):
        candidates.append(getattr(m, "model"))

    for name in ("speed_segmented_step_logits", "speed_step_logits"):
        for cand in candidates:
            if cand is not None and hasattr(cand, name):
                return getattr(cand, name)
    raise RuntimeError("SPEED step function not found (missing speed_segmented_step_logits on model).")


def _get_speed_masked_step_fn(model):
    candidates = []
    m = _unwrap_model(model)
    candidates.append(m)
    if hasattr(m, "base_model"):
        candidates.append(getattr(m, "base_model"))
    if hasattr(m, "get_base_model"):
        try:
            candidates.append(m.get_base_model())
        except Exception:
            pass
    if hasattr(m, "model"):
        candidates.append(getattr(m, "model"))

    for cand in candidates:
        if cand is not None and hasattr(cand, "speed_masked_step_logits"):
            return getattr(cand, "speed_masked_step_logits")
    return None


def _tensor_arrays_to_lists(features: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cleaned = []
    for feature in features:
        cleaned_feature = dict(feature)
        for key, value in list(cleaned_feature.items()):
            if isinstance(value, torch.Tensor):
                cleaned_feature[key] = value.detach().cpu().tolist()
            elif type(value).__module__.split(".", 1)[0] == "numpy" and hasattr(value, "tolist"):
                cleaned_feature[key] = value.tolist()
        cleaned.append(cleaned_feature)
    return cleaned


class NumpySafeDataCollatorForSeq2Seq(DataCollatorForSeq2Seq):
    def __call__(self, features, return_tensors=None):
        return super().__call__(_tensor_arrays_to_lists(features), return_tensors=return_tensors)


def _get_prefill_lower_freeze_segmented_step_fn(model):
    candidates = []
    m = _unwrap_model(model)
    candidates.append(m)
    if hasattr(m, "base_model"):
        candidates.append(getattr(m, "base_model"))
    if hasattr(m, "get_base_model"):
        try:
            candidates.append(m.get_base_model())
        except Exception:
            pass
    if hasattr(m, "model"):
        candidates.append(getattr(m, "model"))

    for cand in candidates:
        if cand is not None and hasattr(cand, "segmented_prefill_lower_freeze_step_logits"):
            return getattr(cand, "segmented_prefill_lower_freeze_step_logits")
    return None


def _zero_proxy_loss(model, batch: dict[str, Any], device: torch.device) -> torch.Tensor:
    """Return a differentiable zero scalar while preserving distributed collectives.

    For ZeRO/DDP, ranks must execute a compatible backward graph. When a local rank
    has no valid SPEED sample, run one standard forward on the batch and zero it out
    so every rank still participates in expected gradient communications.
    """
    token_batch: dict[str, Any] = {}
    for key in ("input_ids", "attention_mask", "position_ids", "labels"):
        value = batch.get(key)
        if value is not None:
            token_batch[key] = value
    try:
        if token_batch:
            outputs = model(**token_batch, use_cache=False)
            loss = getattr(outputs, "loss", None)
            if loss is not None:
                return torch.nan_to_num(loss.float(), nan=0.0, posinf=0.0, neginf=0.0) * 0.0
    except Exception:
        pass

    # Last-resort fallback.
    try:
        base = _unwrap_model(model)
        p = next(base.parameters())
        return p.sum() * 0.0
    except Exception:
        return torch.zeros((), device=device, dtype=torch.float32, requires_grad=True)


def normalize_prompt_messages(messages: Any) -> list[dict[str, str]]:
    out: list[dict[str, str]] = []
    if not isinstance(messages, list):
        return out
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").strip().lower()
        if role not in {"system", "user", "assistant"}:
            role = "user"
        content = str(msg.get("content") or "").strip()
        if not content:
            continue
        out.append({"role": role, "content": content})
    return out


SPEED_UPPER_TARGET_ORDER = ("bos", "system", "user", "assistant")


def normalize_speed_upper_targets(speed_upper_targets: Any) -> tuple[str, ...]:
    if speed_upper_targets is None:
        raw_items = ["bos", "assistant"]
    elif isinstance(speed_upper_targets, str):
        normalized = speed_upper_targets.replace(";", ",").replace("|", ",").replace("+", ",").replace(" ", ",")
        raw_items = normalized.split(",")
    else:
        raw_items = list(speed_upper_targets)

    selected: set[str] = set()
    for raw in raw_items:
        key = str(raw or "").strip().lower()
        if key in {"", "none", "off"}:
            continue
        if key == "all":
            selected.update(SPEED_UPPER_TARGET_ORDER)
            continue
        aliases = {
            "beginning": "bos",
            "sys": "system",
            "usr": "user",
            "prompt": "user",
            "assisatnt": "assistant",
            "ast": "assistant",
            "answer": "assistant",
        }
        key = aliases.get(key, key)
        if key not in SPEED_UPPER_TARGET_ORDER:
            raise ValueError("speed_upper_targets must contain only bos, system, user, assistant, or all.")
        selected.add(key)

    if not selected:
        selected.update(("bos", "assistant"))
    return tuple(target for target in SPEED_UPPER_TARGET_ORDER if target in selected)


def normalize_system_prefill(system_prefill: str) -> str:
    mode = (system_prefill or "full").strip().lower()
    if mode not in {"full", "no_system", "no_bos_system"}:
        return "full"
    return mode


def _chat_template_defaults_disable_thinking(tokenizer) -> bool:
    chat_template = str(getattr(tokenizer, "chat_template", "") or "")
    return "enable_thinking" in chat_template and "<think>" in chat_template and "</think>" in chat_template


def _apply_chat_template(tokenizer, messages: list[dict[str, str]], add_generation_prompt: bool) -> str:
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if _chat_template_defaults_disable_thinking(tokenizer):
        kwargs["enable_thinking"] = False
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        try:
            return tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            pass
        rendered = tokenizer.apply_chat_template(messages, tokenize=False)
        tmpl = getattr(tokenizer, "chat_template", "") or ""
        if add_generation_prompt and "<|start_header_id|>" in tmpl:
            rendered += "<|start_header_id|>assistant<|end_header_id|>\n\n"
        return rendered


def _tokens_from_messages(tokenizer, messages: list[dict[str, str]], device, add_generation_prompt: bool = False):
    rendered = _apply_chat_template(tokenizer, messages, add_generation_prompt)
    ids = tokenizer(rendered, add_special_tokens=False, return_tensors="pt").input_ids
    return ids.to(device)


def _remove_context_from_last_user(messages: list[dict[str, str]], context: str | None) -> list[dict[str, str]]:
    copied = [dict(msg) for msg in messages]
    context_text = str(context or "")
    for idx in range(len(copied) - 1, -1, -1):
        if copied[idx].get("role") != "user":
            continue
        content = str(copied[idx].get("content") or "")
        prefix = f"Context: {context_text}\n" if context_text else ""
        if prefix and content.startswith(prefix):
            copied[idx]["content"] = content[len(prefix):]
        elif not context_text and content.startswith("Context:") and "\n" in content:
            copied[idx]["content"] = content.rsplit("\n", 1)[-1].lstrip()
        return copied
    return copied


def _common_prefix_len_tensor(a: torch.Tensor, b: torch.Tensor) -> int:
    n = min(int(a.size(1)), int(b.size(1)))
    i = 0
    while i < n and int(a[0, i].item()) == int(b[0, i].item()):
        i += 1
    return i


def _common_suffix_len_tensor(a: torch.Tensor, b: torch.Tensor, prefix_limit: int) -> int:
    max_len = min(int(a.size(1)), int(b.size(1))) - int(prefix_limit)
    i = 0
    while i < max_len and int(a[0, a.size(1) - 1 - i].item()) == int(b[0, b.size(1) - 1 - i].item()):
        i += 1
    return i


def _message_role_spans(tokenizer, messages: list[dict[str, str]], final_ids: torch.Tensor, device) -> dict[str, list[tuple[int, int]]]:
    spans: dict[str, list[tuple[int, int]]] = {}
    prev = 0
    for idx, msg in enumerate(messages):
        cur_ids = _tokens_from_messages(tokenizer, messages[: idx + 1], device, add_generation_prompt=False)
        cur = _common_prefix_len_tensor(cur_ids, final_ids)
        if cur > prev:
            spans.setdefault(str(msg.get("role", "")), []).append((prev, cur))
        prev = max(prev, cur)
    return spans


def _build_segments(tokenizer, prefix_messages: list[dict[str, str]], device):
    msgs = normalize_prompt_messages(prefix_messages)
    if not msgs:
        empty = torch.empty((1, 0), dtype=torch.long, device=device)
        return msgs, empty, empty, empty, empty

    su_ids = _tokens_from_messages(tokenizer, msgs, device, add_generation_prompt=False)
    su_gen = _tokens_from_messages(tokenizer, msgs, device, add_generation_prompt=True)

    if msgs[0]["role"] == "system":
        s_ids = _tokens_from_messages(tokenizer, [msgs[0]], device, add_generation_prompt=False)
        user_ids = su_ids[:, s_ids.size(1) :]
    else:
        s_ids = su_ids[:, :0]
        user_ids = su_ids
    assistant_header_delta = su_gen[:, su_ids.size(1) :]
    return msgs, s_ids, user_ids, su_gen, assistant_header_delta


def _assistant_content_delta(tokenizer, prefix_messages: list[dict[str, str]], assistant_text: str, su_gen, device):
    msgs_ass = list(prefix_messages) + [{"role": "assistant", "content": assistant_text}]
    full_ids = _tokens_from_messages(tokenizer, msgs_ass, device, add_generation_prompt=False)
    if full_ids.size(1) <= su_gen.size(1):
        return full_ids[:, :0]
    return full_ids[:, su_gen.size(1) :]


def _speed_split_prompt(system_ids: torch.Tensor, user_ids: torch.Tensor, speed_upper_targets: Any):
    targets = set(normalize_speed_upper_targets(speed_upper_targets))
    if "assistant" not in targets:
        raise ValueError("SPEED training requires 'assistant' in speed_upper_targets.")

    empty_system = system_ids[:, :0]
    empty_user = user_ids[:, :0]
    system_len = int(system_ids.size(1))
    user_len = int(user_ids.size(1))

    if "user" in targets:
        if system_len > 0 and ("bos" not in targets or "system" not in targets):
            raise ValueError(
                "SPEED segmented training requires 'bos' and 'system' when 'user' is in speed_upper_targets."
            )
        if user_len > 0:
            sys_upper = torch.cat([system_ids, user_ids], dim=1) if system_len > 0 else user_ids
        else:
            sys_upper = system_ids
        return sys_upper, empty_user

    if "system" in targets:
        if system_len > 0 and "bos" not in targets:
            raise ValueError("SPEED segmented training cannot select 'system' without 'bos'.")
        return system_ids, user_ids

    if "bos" in targets:
        if system_len <= 1:
            return system_ids, user_ids
        return system_ids[:, :1], torch.cat([system_ids[:, 1:], user_ids], dim=1)

    return empty_system, torch.cat([system_ids, user_ids], dim=1) if system_len > 0 else user_ids


def _as_1d_long_tensor(value: Any) -> torch.LongTensor | None:
    if value is None:
        return None
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().to(dtype=torch.long).flatten()
    else:
        try:
            tensor = torch.tensor(value, dtype=torch.long).flatten()
        except Exception:
            return None
    return tensor


def _as_nonnegative_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        if isinstance(value, torch.Tensor):
            value = value.item()
        parsed = int(value)
    except Exception:
        return None
    return parsed if parsed >= 0 else None


def get_prefill_lower_system_len(
    tokenizer,
    sample_messages: Any,
    *,
    split_start: int | None = None,
    sequence_len: int | None = None,
) -> int:
    """Return the retained system-prefix length for prefill_lower examples.

    This mirrors SPEED's prompt segmentation: only a leading system segment is
    treated as "system", and the count is clamped to the tokenized sample's
    retained prefix so right-side truncation cannot overrun the batch tensors.
    """

    device = torch.device("cpu")
    msgs = normalize_prompt_messages(sample_messages)
    assistant_turns = [i for i, message in enumerate(msgs) if message.get("role") == "assistant"]
    if not assistant_turns:
        return 0

    turn_idx = assistant_turns[-1]
    prefix_msgs = msgs[:turn_idx]
    _, system_ids, _, _, _ = _build_segments(tokenizer, prefix_msgs, device)
    system_len = int(system_ids.size(1))
    if split_start is not None and int(split_start) >= 0:
        system_len = min(system_len, int(split_start))
    if sequence_len is not None and int(sequence_len) >= 0:
        system_len = min(system_len, int(sequence_len))
    return max(system_len, 0)


def build_prefill_lower_upper_indices(
    *,
    sequence_len: int,
    split_start: int,
    system_len: int,
    system_prefill: str,
    device,
) -> torch.LongTensor:
    """Indices visible to upper layers in the prefill_lower path.

    `full` keeps the full retained system prefix, `no_system` keeps only the
    first system token (typically BOS), and `no_bos_system` drops the system
    prefix entirely. In all modes, the assistant decode phase starts at
    `split_start` and is always visible to upper layers.
    """

    total_len = max(int(sequence_len), 0)
    split_start = min(max(int(split_start), 0), total_len)
    system_len = min(max(int(system_len), 0), split_start)
    mode = normalize_system_prefill(system_prefill)

    if mode == "full":
        prefix_keep = system_len
    elif mode == "no_system":
        prefix_keep = min(system_len, 1)
    else:
        prefix_keep = 0

    pieces: list[torch.LongTensor] = []
    if prefix_keep > 0:
        pieces.append(torch.arange(0, prefix_keep, device=device, dtype=torch.long))
    if split_start < total_len:
        pieces.append(torch.arange(split_start, total_len, device=device, dtype=torch.long))
    if not pieces:
        return torch.empty((0,), device=device, dtype=torch.long)
    if len(pieces) == 1:
        return pieces[0]
    return torch.cat(pieces, dim=0)


def _pad_segment_batch(tensors: list[torch.Tensor], pad_value: int):
    batch_size = len(tensors)
    max_len = max((int(t.size(1)) for t in tensors), default=0)
    dtype = tensors[0].dtype if tensors else torch.long
    padded = torch.full((batch_size, max_len), pad_value, dtype=dtype)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    for i, tensor in enumerate(tensors):
        width = int(tensor.size(1))
        if width <= 0:
            continue
        padded[i, :width] = tensor.squeeze(0)
        attention_mask[i, :width] = 1
    return padded, attention_mask


def _build_speed_last_turn_example(
    tokenizer,
    sample_messages: Any,
    *,
    speed_upper_targets: Any,
):
    device = torch.device("cpu")
    msgs = normalize_prompt_messages(sample_messages)
    assistant_turns = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
    if not assistant_turns:
        return None

    turn_idx = assistant_turns[-1]
    assistant_text = str(msgs[turn_idx].get("content") or "").strip()
    if not assistant_text:
        return None

    prefix_msgs = msgs[:turn_idx]
    _, system_ids, user_ids, su_gen, assistant_header_delta = _build_segments(tokenizer, prefix_msgs, device)
    assistant_delta = _assistant_content_delta(tokenizer, prefix_msgs, assistant_text, su_gen, device)
    if assistant_delta.size(1) < 1:
        return None

    prefix_delta = assistant_header_delta

    sys_upper, user_speed = _speed_split_prompt(system_ids, user_ids, speed_upper_targets)
    assistant_ids = torch.cat([prefix_delta, assistant_delta], dim=1)
    if assistant_ids.size(1) < 2:
        return None

    labels = assistant_ids.clone()
    if prefix_delta.size(1) > 0:
        labels[:, : prefix_delta.size(1)] = -100

    return {
        SPEED_SYSTEM_IDS_KEY: sys_upper,
        SPEED_USER_IDS_KEY: user_speed,
        SPEED_ASSISTANT_IDS_KEY: assistant_ids,
        SPEED_LABELS_KEY: labels,
    }


def _batch_speed_last_turn_examples(tokenizer, messages_batch: list[Any], *, speed_upper_targets: Any):
    examples = []
    for sample_messages in messages_batch:
        example = _build_speed_last_turn_example(
            tokenizer,
            sample_messages,
            speed_upper_targets=speed_upper_targets,
        )
        if example is None:
            return None
        examples.append(example)

    pad_token_id = getattr(tokenizer, "pad_token_id", 0)
    if pad_token_id is None:
        pad_token_id = 0

    system_ids, system_mask = _pad_segment_batch([ex[SPEED_SYSTEM_IDS_KEY] for ex in examples], pad_token_id)
    user_ids, user_mask = _pad_segment_batch([ex[SPEED_USER_IDS_KEY] for ex in examples], pad_token_id)
    assistant_ids, assistant_mask = _pad_segment_batch([ex[SPEED_ASSISTANT_IDS_KEY] for ex in examples], pad_token_id)
    labels, _ = _pad_segment_batch([ex[SPEED_LABELS_KEY] for ex in examples], -100)
    return {
        SPEED_SYSTEM_IDS_KEY: system_ids,
        SPEED_SYSTEM_MASK_KEY: system_mask,
        SPEED_USER_IDS_KEY: user_ids,
        SPEED_USER_MASK_KEY: user_mask,
        SPEED_ASSISTANT_IDS_KEY: assistant_ids,
        SPEED_ASSISTANT_MASK_KEY: assistant_mask,
        SPEED_LABELS_KEY: labels,
    }


def _build_speed_last_turn_tokenized_example(
    tokenizer,
    feature: dict[str, Any],
    *,
    speed_upper_targets: Any,
):
    input_ids = _as_1d_long_tensor(feature.get("input_ids"))
    labels = _as_1d_long_tensor(feature.get("labels"))
    if input_ids is None or labels is None:
        return None
    if input_ids.numel() == 0 or labels.numel() < input_ids.numel():
        return None

    attention_mask = _as_1d_long_tensor(feature.get("attention_mask"))
    if attention_mask is not None and attention_mask.numel() >= input_ids.numel():
        valid_len = int(attention_mask[: input_ids.numel()].sum().item())
    else:
        valid_len = int(input_ids.numel())
    valid_len = min(max(valid_len, 0), int(input_ids.numel()))
    split_start = _as_nonnegative_int(feature.get(ASSISTANT_HEADER_START_KEY))
    if split_start is None or split_start >= valid_len:
        return None

    input_ids = input_ids[:valid_len]
    labels = labels[:valid_len]
    assistant_labels = labels[split_start:valid_len].clone()
    if assistant_labels.numel() < 2 or not bool((assistant_labels != -100).any().item()):
        return None

    messages = feature.get("messages")
    system_len = 0
    targets = set(normalize_speed_upper_targets(speed_upper_targets))
    if messages is not None and targets.intersection({"bos", "system", "user"}):
        system_len = get_prefill_lower_system_len(
            tokenizer,
            messages,
            split_start=split_start,
            sequence_len=valid_len,
        )
    elif messages is None and targets.intersection({"bos", "system"}):
        return None
    system_len = min(max(int(system_len), 0), split_start)

    system_ids = input_ids[:system_len].unsqueeze(0)
    user_ids = input_ids[system_len:split_start].unsqueeze(0)
    sys_upper, user_speed = _speed_split_prompt(system_ids, user_ids, speed_upper_targets)
    assistant_ids = input_ids[split_start:valid_len].unsqueeze(0)

    return {
        SPEED_SYSTEM_IDS_KEY: sys_upper,
        SPEED_USER_IDS_KEY: user_speed,
        SPEED_ASSISTANT_IDS_KEY: assistant_ids,
        SPEED_LABELS_KEY: assistant_labels.unsqueeze(0),
    }


def _batch_speed_last_turn_tokenized_examples(
    tokenizer,
    features: list[dict[str, Any]],
    *,
    speed_upper_targets: Any,
):
    examples = []
    for feature in features:
        example = _build_speed_last_turn_tokenized_example(
            tokenizer,
            feature,
            speed_upper_targets=speed_upper_targets,
        )
        if example is None:
            return None
        examples.append(example)

    pad_token_id = getattr(tokenizer, "pad_token_id", 0)
    if pad_token_id is None:
        pad_token_id = 0

    system_ids, system_mask = _pad_segment_batch([ex[SPEED_SYSTEM_IDS_KEY] for ex in examples], pad_token_id)
    user_ids, user_mask = _pad_segment_batch([ex[SPEED_USER_IDS_KEY] for ex in examples], pad_token_id)
    assistant_ids, assistant_mask = _pad_segment_batch([ex[SPEED_ASSISTANT_IDS_KEY] for ex in examples], pad_token_id)
    labels, _ = _pad_segment_batch([ex[SPEED_LABELS_KEY] for ex in examples], -100)
    return {
        SPEED_SYSTEM_IDS_KEY: system_ids,
        SPEED_SYSTEM_MASK_KEY: system_mask,
        SPEED_USER_IDS_KEY: user_ids,
        SPEED_USER_MASK_KEY: user_mask,
        SPEED_ASSISTANT_IDS_KEY: assistant_ids,
        SPEED_ASSISTANT_MASK_KEY: assistant_mask,
        SPEED_LABELS_KEY: labels,
    }


def _build_speed_context_mode_turn(
    tokenizer,
    prefix_msgs: list[dict[str, str]],
    assistant_text: str,
    *,
    context: str | None,
    device,
) -> dict[str, torch.Tensor] | None:
    su_ids = _tokens_from_messages(tokenizer, prefix_msgs, device, add_generation_prompt=False)
    su_gen = _tokens_from_messages(tokenizer, prefix_msgs, device, add_generation_prompt=True)
    assistant_delta = _assistant_content_delta(tokenizer, prefix_msgs, assistant_text, su_gen, device)
    if assistant_delta.size(1) < 1:
        return None

    full_ids = torch.cat([su_gen, assistant_delta], dim=1)
    assistant_start = int(su_ids.size(1))
    assistant_header_len = int(su_gen.size(1) - su_ids.size(1))

    upper_mask = torch.zeros_like(full_ids, dtype=torch.bool)
    if full_ids.size(1) > 0:
        upper_mask[:, 0] = True
    spans = _message_role_spans(tokenizer, prefix_msgs, full_ids, device)
    for start, end in spans.get("user", []):
        upper_mask[:, start:min(end, assistant_start)] = True
    upper_mask[:, assistant_start:] = True

    query_msgs = _remove_context_from_last_user(prefix_msgs, context)
    if query_msgs != prefix_msgs:
        query_su_gen = _tokens_from_messages(tokenizer, query_msgs, device, add_generation_prompt=True)
        query_assistant_delta = _assistant_content_delta(tokenizer, query_msgs, assistant_text, query_su_gen, device)
        no_context_full_ids = torch.cat([query_su_gen, query_assistant_delta], dim=1)
        start = _common_prefix_len_tensor(no_context_full_ids, full_ids)
        suffix = _common_suffix_len_tensor(no_context_full_ids, full_ids, start)
        end = int(full_ids.size(1)) - suffix
        if start < end:
            upper_mask[:, start:end] = False

    labels = full_ids.clone()
    labels[:, : assistant_start + assistant_header_len] = -100
    return {
        "input_ids": full_ids,
        "upper_target_mask": upper_mask,
        "labels": labels,
        "assistant_start": torch.tensor([assistant_start], dtype=torch.long, device=device),
    }


def _build_prefill_last_turn_example(tokenizer, sample_messages: Any):
    device = torch.device("cpu")
    msgs = normalize_prompt_messages(sample_messages)
    assistant_turns = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
    if not assistant_turns:
        return None

    turn_idx = assistant_turns[-1]
    assistant_text = str(msgs[turn_idx].get("content") or "").strip()
    if not assistant_text:
        return None

    prefix_msgs = msgs[:turn_idx]
    _, system_ids, user_ids, su_gen, assistant_header_delta = _build_segments(tokenizer, prefix_msgs, device)
    assistant_delta = _assistant_content_delta(tokenizer, prefix_msgs, assistant_text, su_gen, device)
    if assistant_delta.size(1) < 1:
        return None

    assistant_ids = torch.cat([assistant_header_delta, assistant_delta], dim=1)
    if assistant_ids.size(1) < 2:
        return None

    labels = assistant_ids.clone()
    if assistant_header_delta.size(1) > 0:
        labels[:, : assistant_header_delta.size(1)] = -100

    return {
        PREFILL_SYSTEM_IDS_KEY: system_ids,
        PREFILL_USER_IDS_KEY: user_ids,
        PREFILL_ASSISTANT_IDS_KEY: assistant_ids,
        PREFILL_LABELS_KEY: labels,
    }


def _batch_prefill_last_turn_examples(tokenizer, messages_batch: list[Any]):
    examples = []
    for sample_messages in messages_batch:
        example = _build_prefill_last_turn_example(tokenizer, sample_messages)
        if example is None:
            return None
        examples.append(example)

    pad_token_id = getattr(tokenizer, "pad_token_id", 0)
    if pad_token_id is None:
        pad_token_id = 0

    system_ids, system_mask = _pad_segment_batch([ex[PREFILL_SYSTEM_IDS_KEY] for ex in examples], pad_token_id)
    user_ids, user_mask = _pad_segment_batch([ex[PREFILL_USER_IDS_KEY] for ex in examples], pad_token_id)
    assistant_ids, assistant_mask = _pad_segment_batch([ex[PREFILL_ASSISTANT_IDS_KEY] for ex in examples], pad_token_id)
    labels, _ = _pad_segment_batch([ex[PREFILL_LABELS_KEY] for ex in examples], -100)
    return {
        PREFILL_SYSTEM_IDS_KEY: system_ids,
        PREFILL_SYSTEM_MASK_KEY: system_mask,
        PREFILL_USER_IDS_KEY: user_ids,
        PREFILL_USER_MASK_KEY: user_mask,
        PREFILL_ASSISTANT_IDS_KEY: assistant_ids,
        PREFILL_ASSISTANT_MASK_KEY: assistant_mask,
        PREFILL_LABELS_KEY: labels,
    }


class SpeedDataCollator:
    """Token collator + raw message passthrough for SPEED-specific training."""

    def __init__(
        self,
        tokenizer,
        model,
        messages_key: str = "messages",
        *,
        enable_batched_last_turn: bool = False,
        speed_upper_targets: Any = "bos,assistant",
        use_context_mode: bool = False,
        context_key: str = "context",
    ):
        self.base = NumpySafeDataCollatorForSeq2Seq(tokenizer=tokenizer, model=model, padding="longest")
        self.tokenizer = tokenizer
        self.messages_key = messages_key
        self.enable_batched_last_turn = bool(enable_batched_last_turn)
        self.speed_upper_targets = normalize_speed_upper_targets(speed_upper_targets)
        self.use_context_mode = bool(use_context_mode)
        self.context_key = str(context_key)

    def __call__(self, features):
        messages = [f.get(self.messages_key) for f in features]
        if self.use_context_mode:
            batch_contexts = [str(f.get(self.context_key) or "") for f in features]
        else:
            batch_contexts = []
        token_keys = {"input_ids", "attention_mask", "labels"}
        stripped = [{k: v for k, v in f.items() if k in token_keys} for f in features]
        batch = self.base(stripped)
        batch[self.messages_key] = messages
        if self.use_context_mode:
            batch[SPEED_CONTEXTS_KEY] = batch_contexts
        if self.enable_batched_last_turn and not self.use_context_mode:
            batched_inputs = _batch_speed_last_turn_tokenized_examples(
                self.tokenizer,
                [dict(feature) for feature in features],
                speed_upper_targets=self.speed_upper_targets,
            )
            if batched_inputs is None:
                batched_inputs = _batch_speed_last_turn_examples(
                    self.tokenizer,
                    messages,
                    speed_upper_targets=self.speed_upper_targets,
                )
            if batched_inputs is not None:
                batch.update(batched_inputs)
            else:
                _warn_batched_last_turn_fallback_once(
                    "Falling back to generic SPEED last_turn path because batched segment construction failed."
                )
        return batch


def _get_prefill_lower_solo_segmented_step_fn(model):
    candidates = []
    m = _unwrap_model(model)
    candidates.append(m)
    if hasattr(m, "base_model"):
        candidates.append(getattr(m, "base_model"))
    if hasattr(m, "get_base_model"):
        try:
            candidates.append(m.get_base_model())
        except Exception:
            pass
    if hasattr(m, "model"):
        candidates.append(getattr(m, "model"))

    for cand in candidates:
        if cand is not None and hasattr(cand, "segmented_prefill_lower_solo_step_logits"):
            return getattr(cand, "segmented_prefill_lower_solo_step_logits")
    return None


def _get_prefill_lower_solo_bos_segmented_step_fn(model):
    candidates = []
    m = _unwrap_model(model)
    candidates.append(m)
    if hasattr(m, "base_model"):
        candidates.append(getattr(m, "base_model"))
    if hasattr(m, "get_base_model"):
        try:
            candidates.append(m.get_base_model())
        except Exception:
            pass
    if hasattr(m, "model"):
        candidates.append(getattr(m, "model"))

    for cand in candidates:
        if cand is not None and hasattr(cand, "segmented_prefill_lower_solo_bos_step_logits"):
            return getattr(cand, "segmented_prefill_lower_solo_bos_step_logits")
    return None


def _get_prefill_lower_solo_v2_segmented_step_fn(model):
    candidates = []
    m = _unwrap_model(model)
    candidates.append(m)
    if hasattr(m, "base_model"):
        candidates.append(getattr(m, "base_model"))
    if hasattr(m, "get_base_model"):
        try:
            candidates.append(m.get_base_model())
        except Exception:
            pass
    if hasattr(m, "model"):
        candidates.append(getattr(m, "model"))

    for cand in candidates:
        if cand is not None and hasattr(cand, "segmented_self_only_step_logits"):
            return getattr(cand, "segmented_self_only_step_logits")
        if cand is not None and hasattr(cand, "segmented_prefill_lower_solo_v2_step_logits"):
            return getattr(cand, "segmented_prefill_lower_solo_v2_step_logits")
    return None


def compute_speed_batch_loss(
    model,
    tokenizer,
    batch: dict[str, Any],
    *,
    lower_k: int,
    prefill_mode: str,
    prefill_attn: str,
    speed_upper_targets: Any,
    no_upper_attn: bool,
    loss_scope: str,
    use_context_mode: bool = False,
    messages_key: str = "messages",
):
    if prefill_mode != "lower":
        raise ValueError("SPEED requires prefill_mode='lower'.")
    if prefill_attn not in {"causal", "full"}:
        raise ValueError("SPEED requires prefill_attn in {'causal', 'full'}.")

    messages_batch = batch.get(messages_key)
    if not isinstance(messages_batch, list):
        raise RuntimeError(f"SPEED batch is missing '{messages_key}' list.")

    step_fn = _get_speed_step_fn(model)
    masked_step_fn = _get_speed_masked_step_fn(model) if use_context_mode else None
    if use_context_mode and masked_step_fn is None:
        raise RuntimeError("SPEED context mode requires speed_masked_step_logits on the model.")
    if use_context_mode and bool(no_upper_attn):
        raise NotImplementedError("SPEED context mode does not support no_upper_attn.")
    device = batch["input_ids"].device
    contexts_batch = batch.get(SPEED_CONTEXTS_KEY)
    if not isinstance(contexts_batch, list):
        contexts_batch = [""] * len(messages_batch)

    batched_system_ids = batch.get(SPEED_SYSTEM_IDS_KEY)
    if not use_context_mode and loss_scope == "last_turn" and batched_system_ids is not None and prefill_attn == "causal":
        out = step_fn(
            system_ids=batched_system_ids.to(device=device),
            system_attention_mask=batch[SPEED_SYSTEM_MASK_KEY].to(device=device),
            user_ids=batch[SPEED_USER_IDS_KEY].to(device=device),
            user_attention_mask=batch[SPEED_USER_MASK_KEY].to(device=device),
            assistant_ids=batch[SPEED_ASSISTANT_IDS_KEY].to(device=device),
            assistant_attention_mask=batch[SPEED_ASSISTANT_MASK_KEY].to(device=device),
            lower_k=int(lower_k),
            logits_to_keep=batch[SPEED_ASSISTANT_IDS_KEY].size(1),
            labels=batch[SPEED_LABELS_KEY].to(device=device),
            prefill_mode=prefill_mode,
            prefill_attn=prefill_attn,
            no_upper_attn=bool(no_upper_attn),
        )
        if out.loss is not None:
            return out.loss
    elif loss_scope == "last_turn" and prefill_attn == "causal":
        _warn_batched_last_turn_fallback_once(
            "Using generic SPEED last_turn loss path because prebatched segment tensors are unavailable."
        )

    sample_losses = []

    for sample_idx, sample_messages in enumerate(messages_batch):
        msgs = normalize_prompt_messages(sample_messages)
        sample_context = str(contexts_batch[sample_idx] if sample_idx < len(contexts_batch) else "")
        assistant_turns = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
        if not assistant_turns:
            continue
        if loss_scope == "last_turn":
            turn_indices = [assistant_turns[-1]]
        elif loss_scope == "all_assistant":
            turn_indices = assistant_turns
        else:
            raise ValueError(f"Unsupported speed_loss_scope: {loss_scope}")

        turn_losses = []
        for turn_idx in turn_indices:
            assistant_text = str(msgs[turn_idx].get("content") or "").strip()
            if not assistant_text:
                continue
            prefix_msgs = msgs[:turn_idx]
            if use_context_mode:
                context_example = _build_speed_context_mode_turn(
                    tokenizer,
                    prefix_msgs,
                    assistant_text,
                    context=sample_context,
                    device=device,
                )
                if context_example is None:
                    continue
                out = masked_step_fn(
                    input_ids=context_example["input_ids"],
                    attention_mask=torch.ones_like(context_example["input_ids"], device=device),
                    upper_target_mask=context_example["upper_target_mask"],
                    lower_k=int(lower_k),
                    logits_to_keep=0,
                    labels=context_example["labels"],
                    prefill_attn=prefill_attn,
                    assistant_start=context_example["assistant_start"],
                )
                if out.loss is not None:
                    turn_losses.append(out.loss)
                continue

            _, system_ids, user_ids, su_gen, assistant_header_delta = _build_segments(tokenizer, prefix_msgs, device)
            assistant_delta = _assistant_content_delta(tokenizer, prefix_msgs, assistant_text, su_gen, device)
            if assistant_delta.size(1) < 1:
                continue

            prefix_delta = assistant_header_delta

            sys_upper, user_speed = _speed_split_prompt(system_ids, user_ids, speed_upper_targets)
            assistant_ids = torch.cat([prefix_delta, assistant_delta], dim=1)
            if assistant_ids.size(1) < 2:
                continue

            labels = assistant_ids.clone()
            if prefix_delta.size(1) > 0:
                labels[:, : prefix_delta.size(1)] = -100

            out = step_fn(
                system_ids=sys_upper,
                user_ids=user_speed,
                assistant_ids=assistant_ids,
                lower_k=int(lower_k),
                logits_to_keep=assistant_ids.size(1),
                labels=labels,
                prefill_mode=prefill_mode,
                prefill_attn=prefill_attn,
                no_upper_attn=bool(no_upper_attn),
            )
            if out.loss is not None:
                turn_losses.append(out.loss)

        if turn_losses:
            sample_losses.append(torch.stack(turn_losses).mean())

    if not sample_losses:
        logger.warning("No valid SPEED losses in current batch; skipping this batch.")
        return _zero_proxy_loss(model, batch, device)
    return torch.stack(sample_losses).mean()


def compute_prefill_lower_freeze_batch_loss(
    model,
    batch: dict[str, Any],
    *,
    lower_k: int,
    prefill_attn: str,
    system_prefill: str,
):
    device = batch["input_ids"].device
    system_ids = batch.get(PREFILL_SYSTEM_IDS_KEY)
    user_ids = batch.get(PREFILL_USER_IDS_KEY)
    assistant_ids = batch.get(PREFILL_ASSISTANT_IDS_KEY)
    prefill_labels = batch.get(PREFILL_LABELS_KEY)
    system_mask = batch.get(PREFILL_SYSTEM_MASK_KEY)
    user_mask = batch.get(PREFILL_USER_MASK_KEY)
    assistant_mask = batch.get(PREFILL_ASSISTANT_MASK_KEY)
    if (
        system_ids is None
        or user_ids is None
        or assistant_ids is None
        or prefill_labels is None
        or system_mask is None
        or user_mask is None
        or assistant_mask is None
    ):
        raise RuntimeError("Prefill-lower freeze training requires prebatched structured segment tensors.")

    step_fn = _get_prefill_lower_freeze_segmented_step_fn(model)
    if step_fn is None:
        raise RuntimeError("Prefill-lower freeze training requires segmented_prefill_lower_freeze_step_logits on the model.")
    out = step_fn(
        system_ids=system_ids.to(device=device),
        system_attention_mask=system_mask.to(device=device),
        user_ids=user_ids.to(device=device),
        user_attention_mask=user_mask.to(device=device),
        assistant_ids=assistant_ids.to(device=device),
        assistant_attention_mask=assistant_mask.to(device=device),
        labels=prefill_labels.to(device=device),
        lower_k=int(lower_k),
        logits_to_keep=int(assistant_ids.size(1)),
        prefill_attn=str(prefill_attn),
        system_prefill=str(system_prefill),
    )
    if out is None or out.loss is None:
        logger.warning("No valid prefill-lower freeze losses in current batch; skipping this batch.")
        return _zero_proxy_loss(model, batch, device)
    return out.loss


def compute_prefill_lower_solo_batch_loss(
    model,
    batch: dict[str, Any],
    *,
    lower_k: int,
    prefill_attn: str,
    system_prefill: str,
):
    device = batch["input_ids"].device
    system_ids = batch.get(PREFILL_SYSTEM_IDS_KEY)
    user_ids = batch.get(PREFILL_USER_IDS_KEY)
    assistant_ids = batch.get(PREFILL_ASSISTANT_IDS_KEY)
    labels = batch.get(PREFILL_LABELS_KEY)
    system_mask = batch.get(PREFILL_SYSTEM_MASK_KEY)
    user_mask = batch.get(PREFILL_USER_MASK_KEY)
    assistant_mask = batch.get(PREFILL_ASSISTANT_MASK_KEY)
    if (
        system_ids is None
        or user_ids is None
        or assistant_ids is None
        or labels is None
        or system_mask is None
        or user_mask is None
        or assistant_mask is None
    ):
        raise RuntimeError("Prefill-lower solo-attention training requires prebatched structured segment tensors.")

    step_fn = _get_prefill_lower_solo_segmented_step_fn(model)
    if step_fn is None:
        raise RuntimeError("Prefill-lower solo-attention training requires segmented_prefill_lower_solo_step_logits on the model.")
    out = step_fn(
        system_ids=system_ids.to(device=device),
        system_attention_mask=system_mask.to(device=device),
        user_ids=user_ids.to(device=device),
        user_attention_mask=user_mask.to(device=device),
        assistant_ids=assistant_ids.to(device=device),
        assistant_attention_mask=assistant_mask.to(device=device),
        labels=labels.to(device=device),
        lower_k=int(lower_k),
        logits_to_keep=int(assistant_ids.size(1)),
        prefill_attn=str(prefill_attn),
        system_prefill=str(system_prefill),
    )
    if out is None or out.loss is None:
        logger.warning("No valid prefill-lower solo-attention losses in current batch; skipping this batch.")
        return _zero_proxy_loss(model, batch, device)
    return out.loss


def compute_prefill_lower_solo_bos_batch_loss(
    model,
    batch: dict[str, Any],
    *,
    lower_k: int,
    prefill_attn: str,
    system_prefill: str,
):
    device = batch["input_ids"].device
    system_ids = batch.get(PREFILL_SYSTEM_IDS_KEY)
    user_ids = batch.get(PREFILL_USER_IDS_KEY)
    assistant_ids = batch.get(PREFILL_ASSISTANT_IDS_KEY)
    labels = batch.get(PREFILL_LABELS_KEY)
    system_mask = batch.get(PREFILL_SYSTEM_MASK_KEY)
    user_mask = batch.get(PREFILL_USER_MASK_KEY)
    assistant_mask = batch.get(PREFILL_ASSISTANT_MASK_KEY)
    if (
        system_ids is None
        or user_ids is None
        or assistant_ids is None
        or labels is None
        or system_mask is None
        or user_mask is None
        or assistant_mask is None
    ):
        raise RuntimeError("Prefill-lower solo-BOS-attention training requires prebatched structured segment tensors.")

    step_fn = _get_prefill_lower_solo_bos_segmented_step_fn(model)
    if step_fn is None:
        raise RuntimeError("Prefill-lower solo-BOS-attention training requires segmented_prefill_lower_solo_bos_step_logits on the model.")
    out = step_fn(
        system_ids=system_ids.to(device=device),
        system_attention_mask=system_mask.to(device=device),
        user_ids=user_ids.to(device=device),
        user_attention_mask=user_mask.to(device=device),
        assistant_ids=assistant_ids.to(device=device),
        assistant_attention_mask=assistant_mask.to(device=device),
        labels=labels.to(device=device),
        lower_k=int(lower_k),
        logits_to_keep=int(assistant_ids.size(1)),
        prefill_attn=str(prefill_attn),
        system_prefill=str(system_prefill),
    )
    if out is None or out.loss is None:
        logger.warning("No valid prefill-lower solo-BOS-attention losses in current batch; skipping this batch.")
        return _zero_proxy_loss(model, batch, device)
    return out.loss


def compute_prefill_lower_solo_v2_batch_loss(
    model,
    batch: dict[str, Any],
    *,
    lower_k: int,
    prefill_attn: str,
    system_prefill: str,
    with_bos: bool = False,
):
    device = batch["input_ids"].device
    system_ids = batch.get(PREFILL_SYSTEM_IDS_KEY)
    user_ids = batch.get(PREFILL_USER_IDS_KEY)
    assistant_ids = batch.get(PREFILL_ASSISTANT_IDS_KEY)
    labels = batch.get(PREFILL_LABELS_KEY)
    system_mask = batch.get(PREFILL_SYSTEM_MASK_KEY)
    user_mask = batch.get(PREFILL_USER_MASK_KEY)
    assistant_mask = batch.get(PREFILL_ASSISTANT_MASK_KEY)
    if (
        system_ids is None
        or user_ids is None
        or assistant_ids is None
        or labels is None
        or system_mask is None
        or user_mask is None
        or assistant_mask is None
    ):
        raise RuntimeError("Prefill-lower solo-attention-v2 training requires prebatched structured segment tensors.")

    step_fn = _get_prefill_lower_solo_v2_segmented_step_fn(model)
    if step_fn is None:
        raise RuntimeError("self_only training requires segmented_self_only_step_logits on the model.")
    out = step_fn(
        system_ids=system_ids.to(device=device),
        user_ids=user_ids.to(device=device),
        assistant_ids=assistant_ids.to(device=device),
        system_attention_mask=system_mask.to(device=device),
        user_attention_mask=user_mask.to(device=device),
        assistant_attention_mask=assistant_mask.to(device=device),
        labels=labels.to(device=device),
        lower_k=int(lower_k),
        logits_to_keep=int(assistant_ids.size(1)),
        prefill_attn=str(prefill_attn),
        system_prefill=str(system_prefill),
        with_bos=bool(with_bos),
    )
    if out is None or out.loss is None:
        logger.warning("No valid prefill-lower solo-attention-v2 losses in current batch; skipping this batch.")
        return _zero_proxy_loss(model, batch, device)
    return out.loss


def compute_speed_batch_loss_streaming_backward(
    model,
    tokenizer,
    batch: dict[str, Any],
    *,
    backward_fn,
    lower_k: int,
    prefill_mode: str,
    prefill_attn: str,
    speed_upper_targets: Any,
    no_upper_attn: bool,
    loss_scope: str,
    use_context_mode: bool = False,
    messages_key: str = "messages",
):
    """Compute all_assistant loss with per-turn backward to lower peak memory.

    This preserves the original weighting:
      mean_i( mean_t( loss_{i,t} ) )
    by scaling each backward term with 1 / (num_valid_samples * turns_in_sample_i).
    """
    if prefill_mode != "lower":
        raise ValueError("SPEED requires prefill_mode='lower'.")
    if prefill_attn not in {"causal", "full"}:
        raise ValueError("SPEED requires prefill_attn in {'causal', 'full'}.")
    if loss_scope != "all_assistant":
        raise ValueError("Streaming backward path only supports loss_scope='all_assistant'.")

    messages_batch = batch.get(messages_key)
    if not isinstance(messages_batch, list):
        raise RuntimeError(f"SPEED batch is missing '{messages_key}' list.")

    step_fn = _get_speed_step_fn(model)
    masked_step_fn = _get_speed_masked_step_fn(model) if use_context_mode else None
    if use_context_mode and masked_step_fn is None:
        raise RuntimeError("SPEED context mode requires speed_masked_step_logits on the model.")
    if use_context_mode and bool(no_upper_attn):
        raise NotImplementedError("SPEED context mode does not support no_upper_attn.")
    device = batch["input_ids"].device
    contexts_batch = batch.get(SPEED_CONTEXTS_KEY)
    if not isinstance(contexts_batch, list):
        contexts_batch = [""] * len(messages_batch)
    prepared_samples: list[list[dict[str, torch.Tensor]]] = []

    # First pass: build all valid turn tensors and count valid samples.
    for sample_idx, sample_messages in enumerate(messages_batch):
        msgs = normalize_prompt_messages(sample_messages)
        sample_context = str(contexts_batch[sample_idx] if sample_idx < len(contexts_batch) else "")
        assistant_turns = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
        if not assistant_turns:
            continue

        prepared_turns: list[dict[str, torch.Tensor]] = []
        for turn_idx in assistant_turns:
            assistant_text = str(msgs[turn_idx].get("content") or "").strip()
            if not assistant_text:
                continue
            prefix_msgs = msgs[:turn_idx]
            if use_context_mode:
                context_example = _build_speed_context_mode_turn(
                    tokenizer,
                    prefix_msgs,
                    assistant_text,
                    context=sample_context,
                    device=device,
                )
                if context_example is None:
                    continue
                prepared_turns.append(
                    {
                        "input_ids": context_example["input_ids"],
                        "upper_target_mask": context_example["upper_target_mask"],
                        "labels": context_example["labels"],
                        "assistant_start": context_example["assistant_start"],
                        "masked": torch.tensor(1, device=device),
                    }
                )
                continue

            _, system_ids, user_ids, su_gen, assistant_header_delta = _build_segments(tokenizer, prefix_msgs, device)
            assistant_delta = _assistant_content_delta(tokenizer, prefix_msgs, assistant_text, su_gen, device)
            if assistant_delta.size(1) < 1:
                continue

            prefix_delta = assistant_header_delta

            sys_upper, user_speed = _speed_split_prompt(system_ids, user_ids, speed_upper_targets)
            assistant_ids = torch.cat([prefix_delta, assistant_delta], dim=1)
            if assistant_ids.size(1) < 2:
                continue

            labels = assistant_ids.clone()
            if prefix_delta.size(1) > 0:
                labels[:, : prefix_delta.size(1)] = -100

            prepared_turns.append(
                {
                    "system_ids": sys_upper,
                    "user_ids": user_speed,
                    "assistant_ids": assistant_ids,
                    "labels": labels,
                }
            )

        if prepared_turns:
            prepared_samples.append(prepared_turns)

    if not prepared_samples:
        logger.warning("No valid SPEED losses in current batch; skipping this batch.")
        return _zero_proxy_loss(model, batch, device)

    num_valid_samples = len(prepared_samples)
    total_loss_detached = torch.zeros((), device=device, dtype=torch.float32)

    # Second pass: backward per turn with exact objective scaling.
    for sample_turns in prepared_samples:
        turns_in_sample = len(sample_turns)
        sample_loss_detached = torch.zeros((), device=device, dtype=torch.float32)
        for turn in sample_turns:
            if "upper_target_mask" in turn:
                out = masked_step_fn(
                    input_ids=turn["input_ids"],
                    attention_mask=torch.ones_like(turn["input_ids"], device=device),
                    upper_target_mask=turn["upper_target_mask"],
                    lower_k=int(lower_k),
                    logits_to_keep=0,
                    labels=turn["labels"],
                    prefill_attn=prefill_attn,
                    assistant_start=turn["assistant_start"],
                )
            else:
                out = step_fn(
                    system_ids=turn["system_ids"],
                    user_ids=turn["user_ids"],
                    assistant_ids=turn["assistant_ids"],
                    lower_k=int(lower_k),
                    logits_to_keep=turn["assistant_ids"].size(1),
                    labels=turn["labels"],
                    prefill_mode=prefill_mode,
                    prefill_attn=prefill_attn,
                    no_upper_attn=bool(no_upper_attn),
                )
            if out.loss is None:
                continue
            scaled_loss = out.loss / (num_valid_samples * turns_in_sample)
            backward_fn(scaled_loss)
            sample_loss_detached = sample_loss_detached + (out.loss.detach().float() / turns_in_sample)
        total_loss_detached = total_loss_detached + sample_loss_detached

    return total_loss_detached / num_valid_samples
