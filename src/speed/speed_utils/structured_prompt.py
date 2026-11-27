from __future__ import annotations

import contextlib

import torch

MISTRAL_ASSIST_START = "<Mistral_start>"


def _is_mistral_template(tokenizer) -> bool:
    tmpl = getattr(tokenizer, "chat_template", "") or ""
    name = getattr(getattr(tokenizer, "init_kwargs", {}), "get", lambda k, d=None: d)(
        "name_or_path", ""
    )
    return (
        "[INST]" in tmpl
        or "mistral" in str(name).lower()
        or "mistral" in tmpl.lower()
    )


def _is_qwen3_tokenizer(tokenizer) -> bool:
    name = getattr(tokenizer, "name_or_path", "") or ""
    cls = tokenizer.__class__.__name__.lower()
    return ("qwen3" in name.lower()) or ("qwen3" in cls)


def _chat_template_kwargs(tokenizer, add_generation_prompt: bool, continue_final_message: bool = False):
    force_thinking = getattr(tokenizer, "_force_enable_thinking", None)
    if force_thinking is None and _is_qwen3_tokenizer(tokenizer):
        force_thinking = False
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": bool(add_generation_prompt),
    }
    if continue_final_message:
        kwargs["continue_final_message"] = True
    if force_thinking is not None:
        kwargs["enable_thinking"] = bool(force_thinking)
    return kwargs, force_thinking


def apply_chat_template(
    tokenizer,
    messages,
    add_generation_prompt: bool,
    continue_final_message: bool = False,
):
    kwargs, force_thinking = _chat_template_kwargs(
        tokenizer,
        add_generation_prompt=add_generation_prompt,
        continue_final_message=continue_final_message,
    )
    try:
        return tokenizer.apply_chat_template(messages, **kwargs)
    except TypeError:
        kwargs.pop("continue_final_message", None)
        try:
            return tokenizer.apply_chat_template(messages, **kwargs)
        except TypeError:
            pass
        tmpl = getattr(tokenizer, "chat_template", "") or ""
        try:
            if force_thinking is None:
                rendered = tokenizer.apply_chat_template(messages, tokenize=False)
            else:
                rendered = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    enable_thinking=bool(force_thinking),
                )
        except TypeError:
            rendered = tokenizer.apply_chat_template(messages, tokenize=False)
        if add_generation_prompt and "<|start_header_id|>" in tmpl:
            rendered += "<|start_header_id|>assistant<|end_header_id|>\n\n"
        return rendered


def render_chat_for_generation(tokenizer, messages, assistant_prefix: str | None = None) -> str:
    if assistant_prefix is None:
        return apply_chat_template(tokenizer, messages, add_generation_prompt=True)

    prefix = str(assistant_prefix)
    with_assistant = list(messages) + [{"role": "assistant", "content": prefix}]
    kwargs, _ = _chat_template_kwargs(
        tokenizer,
        add_generation_prompt=False,
        continue_final_message=True,
    )
    try:
        return tokenizer.apply_chat_template(with_assistant, **kwargs)
    except TypeError:
        return apply_chat_template(tokenizer, messages, add_generation_prompt=True) + prefix


def tokens_from_messages(tokenizer, messages, device, add_generation_prompt=False):
    rendered = apply_chat_template(
        tokenizer, messages, add_generation_prompt=add_generation_prompt
    )
    ids = tokenizer(
        rendered, add_special_tokens=False, return_tensors="pt"
    ).input_ids.to(device)
    if add_generation_prompt and _is_mistral_template(tokenizer):
        try:
            tok_id = tokenizer.convert_tokens_to_ids(MISTRAL_ASSIST_START)
            if tok_id is not None and tok_id != tokenizer.unk_token_id:
                extra = torch.tensor([[int(tok_id)]], device=ids.device, dtype=ids.dtype)
                ids = torch.cat([ids, extra], dim=1)
        except Exception:
            pass
    return ids


def tokens_for_generation(tokenizer, messages, device, assistant_prefix: str | None = None):
    rendered = render_chat_for_generation(
        tokenizer,
        messages,
        assistant_prefix=assistant_prefix,
    )
    ids = tokenizer(
        rendered, add_special_tokens=False, return_tensors="pt"
    ).input_ids.to(device)
    return ids


def lcp_len(a: torch.Tensor, b: torch.Tensor) -> int:
    length = min(a.size(1), b.size(1))
    eq = a[0, :length] == b[0, :length]
    nz = (~eq).nonzero(as_tuple=False)
    return int(nz[0, 0]) if nz.numel() else length


def normalize_prompt_messages(messages):
    out = []
    if not isinstance(messages, list):
        return out
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        role = str(msg.get("role") or "user").strip().lower()
        if role not in {"system", "user", "assistant"}:
            role = "user"
        content = str(msg.get("content") or "")
        if role != "assistant":
            content = content.strip()
        if not content:
            continue
        out.append({"role": role, "content": content})
    return out


def _assistant_content_delta_from_messages(
    tokenizer, prefix_messages, assistant_text: str, su_gen, device
):
    msgs_ass = list(prefix_messages) + [{"role": "assistant", "content": assistant_text}]
    full_ids = tokens_from_messages(
        tokenizer, msgs_ass, device, add_generation_prompt=False
    )
    if full_ids.size(1) <= su_gen.size(1):
        return full_ids[:, :0]
    return full_ids[:, su_gen.size(1) :]


def _strip_trailing_assistant_stop_tokens(
    tokenizer, token_ids: torch.Tensor
) -> torch.Tensor:
    if not isinstance(token_ids, torch.Tensor) or token_ids.numel() == 0:
        return token_ids
    stop_ids = set()
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        stop_ids.add(int(eos_id))
    with contextlib.suppress(Exception):
        eot_id = tokenizer.convert_tokens_to_ids("<|eot_id|>")
        if eot_id is not None and eot_id != tokenizer.unk_token_id:
            stop_ids.add(int(eot_id))
    trimmed = token_ids
    while trimmed.size(1) > 0 and int(trimmed[0, -1].item()) in stop_ids:
        trimmed = trimmed[:, :-1]
    return trimmed


def _assistant_turn_boundaries_from_messages(
    tokenizer,
    msgs,
    *,
    prompt_add_generation_prompt: bool,
    device,
):
    starts: list[int] = []
    ends: list[int] = []

    for idx, msg in enumerate(msgs):
        if msg["role"] != "assistant":
            continue
        prefix_ids = tokens_from_messages(
            tokenizer, msgs[:idx], device, add_generation_prompt=False
        )
        turn_ids = tokens_from_messages(
            tokenizer, msgs[: idx + 1], device, add_generation_prompt=False
        )
        starts.append(int(prefix_ids.size(1)))
        ends.append(int(turn_ids.size(1)))

    if bool(prompt_add_generation_prompt) and msgs[-1]["role"] != "assistant":
        prefix_ids = tokens_from_messages(
            tokenizer, msgs, device, add_generation_prompt=False
        )
        prompt_ids = tokens_from_messages(
            tokenizer, msgs, device, add_generation_prompt=True
        )
        starts.append(int(prefix_ids.size(1)))
        ends.append(int(prompt_ids.size(1)))

    if not starts:
        return None, None, None

    starts_tensor = torch.tensor([starts], device=device, dtype=torch.long)
    ends_tensor = torch.tensor([ends], device=device, dtype=torch.long)
    start_mask = torch.ones((1, len(starts)), device=device, dtype=torch.bool)
    return starts_tensor, ends_tensor, start_mask


def build_structured_prompt_segments(
    tokenizer,
    prompt_messages,
    *,
    prompt_add_generation_prompt: bool,
    device,
):
    msgs = normalize_prompt_messages(prompt_messages)
    if not msgs:
        raise ValueError("prompt_messages must contain at least one non-empty message.")

    if bool(prompt_add_generation_prompt):
        if msgs[-1]["role"] == "assistant":
            raise ValueError(
                "prompt_add_generation_prompt=True requires prompt_messages to end with a non-assistant role."
            )
        prefix_messages = msgs
        prefix_ids = tokens_from_messages(
            tokenizer, prefix_messages, device, add_generation_prompt=False
        )
        prompt_ids = tokens_from_messages(
            tokenizer, prefix_messages, device, add_generation_prompt=True
        )
        assistant_prefill_ids = prompt_ids[:, prefix_ids.size(1) :]
    else:
        if msgs[-1]["role"] != "assistant":
            raise ValueError(
                "prompt_add_generation_prompt=False requires prompt_messages to end with an assistant prefix."
            )
        if len(msgs) < 2:
            raise ValueError(
                "assistant-prefix prompts require at least one preceding non-assistant message."
            )
        prefix_messages = msgs[:-1]
        assistant_text = str(msgs[-1]["content"] or "")
        prefix_ids = tokens_from_messages(
            tokenizer, prefix_messages, device, add_generation_prompt=False
        )
        prompt_prefix = tokens_from_messages(
            tokenizer, prefix_messages, device, add_generation_prompt=True
        )
        assistant_content_ids = _assistant_content_delta_from_messages(
            tokenizer,
            prefix_messages,
            assistant_text,
            prompt_prefix,
            device,
        )
        assistant_content_ids = _strip_trailing_assistant_stop_tokens(
            tokenizer, assistant_content_ids
        )
        assistant_header_ids = prompt_prefix[:, prefix_ids.size(1) :]
        assistant_prefill_ids = torch.cat(
            [assistant_header_ids, assistant_content_ids], dim=1
        )
        prompt_ids = torch.cat([prefix_ids, assistant_prefill_ids], dim=1)

    if assistant_prefill_ids.size(1) <= 0:
        raise ValueError(
            "Structured direct SPEED prompt produced an empty assistant prefill segment."
        )

    if prefix_messages and prefix_messages[0]["role"] == "system":
        system_ids = tokens_from_messages(
            tokenizer, [prefix_messages[0]], device, add_generation_prompt=False
        )
        user_ids = prefix_ids[:, system_ids.size(1) :]
    else:
        system_ids = prefix_ids[:, :0]
        user_ids = prefix_ids

    assistant_header_starts, assistant_turn_ends, assistant_header_start_mask = (
        _assistant_turn_boundaries_from_messages(
            tokenizer,
            msgs,
            prompt_add_generation_prompt=bool(prompt_add_generation_prompt),
            device=device,
        )
    )

    return {
        "prefix_ids": prefix_ids,
        "prompt_ids": prompt_ids,
        "system_ids": system_ids,
        "user_ids": user_ids,
        "assistant_prefill_ids": assistant_prefill_ids,
        "replay_user_prefix_keep_len": 0,
        "replay_user_start": 0,
        "replay_user_len": int(user_ids.size(1)),
        "assistant_header_starts": assistant_header_starts,
        "assistant_turn_ends": assistant_turn_ends,
        "assistant_header_start_mask": assistant_header_start_mask,
    }


def _assistant_header_ids_from_chat_template(tokenizer, device):
    probe_messages_list = [
        [{"role": "system", "content": "system"}, {"role": "user", "content": "user"}],
        [{"role": "user", "content": "user"}],
    ]

    for messages in probe_messages_list:
        try:
            rendered_no_prompt = apply_chat_template(
                tokenizer, messages, add_generation_prompt=False
            )
            rendered_with_prompt = apply_chat_template(
                tokenizer, messages, add_generation_prompt=True
            )
        except Exception:
            continue

        if not isinstance(rendered_no_prompt, str) or not isinstance(
            rendered_with_prompt, str
        ):
            continue
        if not rendered_with_prompt or rendered_with_prompt == rendered_no_prompt:
            continue

        if rendered_with_prompt.startswith(rendered_no_prompt):
            suffix_text = rendered_with_prompt[len(rendered_no_prompt) :]
            if suffix_text:
                try:
                    ids = tokenizer(
                        suffix_text,
                        add_special_tokens=False,
                        return_tensors="pt",
                    ).input_ids.to(device)
                    if ids.numel() > 0:
                        return ids
                except Exception:
                    pass

        try:
            ids_no_prompt = tokens_from_messages(
                tokenizer, messages, device, add_generation_prompt=False
            )
            ids_with_prompt = tokens_from_messages(
                tokenizer, messages, device, add_generation_prompt=True
            )
        except Exception:
            continue

        if ids_with_prompt.numel() == 0 or ids_with_prompt.size(1) <= ids_no_prompt.size(1):
            continue

        prefix_len = lcp_len(ids_no_prompt, ids_with_prompt)
        if prefix_len < ids_with_prompt.size(1):
            delta_ids = ids_with_prompt[:, prefix_len:]
            if delta_ids.numel() > 0:
                return delta_ids
    return None


def assistant_header_ids(tokenizer, device):
    if _is_mistral_template(tokenizer):
        try:
            tok_id = tokenizer.convert_tokens_to_ids(MISTRAL_ASSIST_START)
            if tok_id is None or tok_id == tokenizer.unk_token_id:
                return None
            return torch.tensor([[int(tok_id)]], device=device, dtype=torch.long)
        except Exception:
            return None
    tmpl = getattr(tokenizer, "chat_template", "") or ""
    if "<|start_header_id|>" in tmpl:
        header = "<|start_header_id|>assistant<|end_header_id|>\n\n"
        try:
            return tokenizer(
                header, add_special_tokens=False, return_tensors="pt"
            ).input_ids.to(device)
        except Exception:
            return None
    return _assistant_header_ids_from_chat_template(tokenizer, device)


__all__ = [
    "apply_chat_template",
    "assistant_header_ids",
    "build_structured_prompt_segments",
    "lcp_len",
    "normalize_prompt_messages",
    "render_chat_for_generation",
    "tokens_for_generation",
    "tokens_from_messages",
]
