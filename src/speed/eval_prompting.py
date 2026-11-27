from __future__ import annotations

from typing import Optional, Sequence

try:
    from .speed_inference import (
        build_messages as default_build_messages,
        build_messages_for_speed as default_build_messages_for_speed,
    )
    from .speed_utils.structured_prompt import (
        assistant_header_ids as _assistant_header_ids,
        lcp_len,
        tokens_from_messages,
    )
    from .prompt_templates import build_prompt_parts as downstream_build_prompt_parts
    from .prompt_templates import build_user_content as downstream_build_user_content
except ImportError:
    from speed_inference import (
        build_messages as default_build_messages,
        build_messages_for_speed as default_build_messages_for_speed,
    )
    from speed_utils.structured_prompt import (
        assistant_header_ids as _assistant_header_ids,
        lcp_len,
        tokens_from_messages,
    )
    from prompt_templates import build_prompt_parts as downstream_build_prompt_parts
    from prompt_templates import build_user_content as downstream_build_user_content

DEFAULT_PROMPT_TEMPLATE_MODE = "default"
DOWNSTREAM_SFT_PROMPT_TEMPLATE_MODE = "downstream_sft"
PROMPT_TEMPLATE_MODES = (
    DEFAULT_PROMPT_TEMPLATE_MODE,
    DOWNSTREAM_SFT_PROMPT_TEMPLATE_MODE,
)
DEFAULT_FEWSHOT_FORMAT = "multi_turn"
SINGLE_USER_FEWSHOT_FORMAT = "single_user"


def normalize_prompt_template_mode(raw: str | None) -> str:
    mode = str(raw or DEFAULT_PROMPT_TEMPLATE_MODE).strip().lower()
    if mode not in PROMPT_TEMPLATE_MODES:
        return DEFAULT_PROMPT_TEMPLATE_MODE
    return mode


def normalize_fewshot_format(raw: str | None) -> str:
    mode = str(raw or DEFAULT_FEWSHOT_FORMAT).strip().lower().replace("-", "_")
    if mode in {"single", "single_turn", "single_user", "singleuser", "single_prompt", "user_prompt"}:
        return SINGLE_USER_FEWSHOT_FORMAT
    return DEFAULT_FEWSHOT_FORMAT


def infer_prompt_task(dataset: str | None = None, explicit_task: str | None = None) -> str:
    if explicit_task:
        task = str(explicit_task).strip().lower()
        if task:
            return task
    ds = str(dataset or "").strip().lower()
    if ds in {"gsm8k", "math", "omni_math", "mathbench"}:
        return "math"
    if ds in {"bigcodebench"}:
        return "code"
    if ds in {"longbench"}:
        return "raw"
    if ds in {"cnn_dailymail"}:
        return "summary"
    if ds in {"apps", "evalplus", "mbpp", "humaneval"}:
        return "code"
    return "qa_doc"


def uses_downstream_qa_template(prompt_template_mode: str, task: str) -> bool:
    return (
        normalize_prompt_template_mode(prompt_template_mode) == DOWNSTREAM_SFT_PROMPT_TEMPLATE_MODE
        and str(task or "qa_doc").strip().lower() == "qa_doc"
    )


def prompt_builder_label(prompt_template_mode: str, task: str) -> str:
    if uses_downstream_qa_template(prompt_template_mode, task):
        return "prompt_templates.build_user_content(task=qa_doc)"
    return "build_user_content(task, question, document)"


def _build_eval_user_content(
    prompt_template_mode: str,
    system: str,
    document: str,
    question: str,
    *,
    include_query: bool,
    task: str,
) -> str:
    if uses_downstream_qa_template(prompt_template_mode, task):
        q = question if include_query else ""
        user = downstream_build_user_content("qa_doc", q, document)
        return user or q or document or ""
    cur_messages = default_build_messages(system, document, question, include_query=include_query, task=task)
    return str(cur_messages[-1].get("content") or "")


def _compose_single_user_fewshot_content(
    current_user_content: str,
    rendered_examples: Sequence[tuple[str, str]],
) -> tuple[str, str]:
    current_user_content = str(current_user_content or "").strip()
    sections: list[str] = []
    if rendered_examples:
        sections.append("Use the following solved examples as references.")
        for idx, (ex_user, ex_answer) in enumerate(rendered_examples, start=1):
            block_lines = [f"Example {idx}:"]
            ex_user = str(ex_user or "").strip()
            ex_answer = str(ex_answer or "").strip()
            if ex_user:
                block_lines.append(ex_user)
            if ex_answer:
                block_lines.extend(["Answer:", ex_answer])
            sections.append("\n".join(block_lines))
        sections.append("Final query:")
    prefix = "\n\n".join(sections).strip()
    if not prefix:
        return current_user_content, ""
    return f"{prefix}\n{current_user_content}".strip(), f"{prefix}\n"


def _build_single_user_eval_content(
    prompt_template_mode: str,
    system: str,
    document: str,
    question: str,
    *,
    include_query: bool,
    task: str,
    fewshot_examples: Sequence[dict],
) -> tuple[str, str, str]:
    rendered_examples: list[tuple[str, str]] = []
    for ex in fewshot_examples:
        ex_answer = str(ex.get("answer") or "").strip()
        ex_user = str(ex.get("user_content") or "").strip()
        if not ex_user:
            ex_question = str(ex.get("question") or "").strip()
            ex_document = str(ex.get("document") or "").strip()
            ex_user = _build_eval_user_content(
                prompt_template_mode,
                system,
                ex_document,
                ex_question,
                include_query=True,
                task=task,
            )
        if ex_user or ex_answer:
            rendered_examples.append((ex_user, ex_answer))

    current_user_content = _build_eval_user_content(
        prompt_template_mode,
        system,
        document,
        question,
        include_query=include_query,
        task=task,
    )
    full_user_content, prefix_before_current = _compose_single_user_fewshot_content(
        current_user_content,
        rendered_examples,
    )
    return full_user_content, prefix_before_current, current_user_content


def build_eval_messages(
    prompt_template_mode: str,
    system: str,
    document: str,
    question: str,
    *,
    include_query: bool = True,
    task: str = "qa_doc",
    fewshot_examples: Optional[Sequence[dict]] = None,
    fewshot_format: str = DEFAULT_FEWSHOT_FORMAT,
):
    fewshot_examples = list(fewshot_examples or [])
    fewshot_format = normalize_fewshot_format(fewshot_format)

    if fewshot_examples and fewshot_format == SINGLE_USER_FEWSHOT_FORMAT:
        user_content, _, _ = _build_single_user_eval_content(
            prompt_template_mode,
            system,
            document,
            question,
            include_query=include_query,
            task=task,
            fewshot_examples=fewshot_examples,
        )
        return [
            {"role": "system", "content": system},
            {"role": "user", "content": user_content},
        ]

    if uses_downstream_qa_template(prompt_template_mode, task):
        messages = [{"role": "system", "content": system}]
        for ex in fewshot_examples:
            ex_answer = str(ex.get("answer") or "").strip()
            ex_user = str(ex.get("user_content") or "").strip()
            if not ex_user:
                ex_question = str(ex.get("question") or "").strip()
                ex_document = str(ex.get("document") or "").strip()
                ex_user = _build_eval_user_content(
                    prompt_template_mode,
                    system,
                    ex_document,
                    ex_question,
                    include_query=True,
                    task=task,
                )
            messages.append({"role": "user", "content": ex_user})
            if ex_answer:
                messages.append({"role": "assistant", "content": ex_answer})

        user = _build_eval_user_content(
            prompt_template_mode,
            system,
            document,
            question,
            include_query=include_query,
            task=task,
        )
        messages.append({"role": "user", "content": user})
        return messages

    if not fewshot_examples:
        return default_build_messages(system, document, question, include_query=include_query, task=task)

    messages = [{"role": "system", "content": system}]
    for ex in fewshot_examples:
        ex_answer = str(ex.get("answer") or "").strip()
        ex_user = str(ex.get("user_content") or "").strip()
        if not ex_user:
            ex_question = str(ex.get("question") or "").strip()
            ex_document = str(ex.get("document") or "").strip()
            ex_user = _build_eval_user_content(
                prompt_template_mode,
                system,
                ex_document,
                ex_question,
                include_query=True,
                task=task,
            )
        messages.append({"role": "user", "content": ex_user})
        if ex_answer:
            messages.append({"role": "assistant", "content": ex_answer})

    cur_messages = default_build_messages(system, document, question, include_query=include_query, task=task)
    messages.append(cur_messages[-1])
    return messages


def build_eval_speed_inputs(
    tokenizer,
    prompt_template_mode: str,
    system: str,
    document: str,
    question: str,
    *,
    task: str = "qa_doc",
    device: str,
    fewshot_examples: Optional[Sequence[dict]] = None,
    fewshot_format: str = DEFAULT_FEWSHOT_FORMAT,
):
    fewshot_format = normalize_fewshot_format(fewshot_format)
    if not uses_downstream_qa_template(prompt_template_mode, task):
        if not fewshot_examples:
            return default_build_messages_for_speed(
                tokenizer,
                system=system,
                document=document,
                question=question,
                task=task,
                device=device,
            )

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
        prompt_ids = tokens_from_messages(tokenizer, msgs, device, add_generation_prompt=True)
        return {
            "prompt_ids": prompt_ids,
            "system_ids": prompt_ids[:, :0],
            "system_user_ids": prompt_ids[:, :0],
            "user_ids_full": prompt_ids[:, :0],
            "user_doc_ids": prompt_ids[:, :0],
            "user_q_ids": prompt_ids[:, :0],
            "hdr_tail": prompt_ids[:, :0],
        }

    doc_text, query_text = downstream_build_prompt_parts("qa_doc", question, document)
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
    ids_sys = tokens_from_messages(
        tokenizer,
        [{"role": "system", "content": system}],
        device,
        add_generation_prompt=False,
    )
    ids_hdr = tokens_from_messages(tokenizer, msgs, device, add_generation_prompt=True)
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

    user_content_full = str(msgs[-1]["content"] or "")
    if fewshot_examples and fewshot_format == SINGLE_USER_FEWSHOT_FORMAT:
        _, prefix_before_current, current_user_content = _build_single_user_eval_content(
            prompt_template_mode,
            system,
            document,
            question,
            include_query=True,
            task=task,
            fewshot_examples=fewshot_examples,
        )
        if query_text:
            current_doc_prefix = f"{doc_text}\n\n" if doc_text else ""
        else:
            current_doc_prefix = current_user_content
        doc_prefix_text = f"{prefix_before_current}{current_doc_prefix}"
    elif query_text:
        doc_prefix_text = f"{doc_text}\n\n" if doc_text else ""
    else:
        doc_prefix_text = user_content_full
    user_doc_ids = user_ids_full[:, 0:0]
    user_q_ids = user_ids_full[:, 0:0]
    if user_ids_full.size(1) > 0:
        msgs_empty = [{"role": "system", "content": system}, {"role": "user", "content": ""}]
        ids_empty = tokens_from_messages(tokenizer, msgs_empty, device, add_generation_prompt=False)
        header_prefix_len = lcp_len(ids_empty, ids_sys_user)
        user_header_len = max(0, header_prefix_len - ids_sys.size(1))
        doc_prefix_len = 0
        if doc_prefix_text:
            doc_prefix_len = len(tokenizer(doc_prefix_text, add_special_tokens=False).input_ids)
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
