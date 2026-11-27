from __future__ import annotations

import re
from typing import List, Tuple


_QUESTION_RE = re.compile(
    r"(What is the special magic .*?\\?)\\s*(?:The special magic .*?\\s+is\\s*)?$",
    re.S,
)
_MEMORY_TAGS = ("<|memory_start|>", "<|memory_end|>")


def extract_user_content(prompt: str) -> str:
    """Extract the last user message content from a RULER-style prompt."""
    if not isinstance(prompt, str):
        return ""
    start_token = "<|im_start|>user"
    end_token = "<|im_end|>"
    idx = prompt.rfind(start_token)
    if idx != -1:
        segment = prompt[idx + len(start_token):]
        if segment.startswith("\n"):
            segment = segment[1:]
        end_idx = segment.find(end_token)
        if end_idx != -1:
            return segment[:end_idx].strip()
    return prompt.strip()


def _strip_memory_tags(text: str) -> str:
    for tag in _MEMORY_TAGS:
        text = text.replace(tag, "")
    return text


def split_sniah_user_content(content: str) -> Tuple[str, str]:
    """Split RULER S-NIAH user content into (document, question)."""
    if not isinstance(content, str):
        return "", ""
    content = _strip_memory_tags(content.strip())
    if not content:
        return "", ""

    match = _QUESTION_RE.search(content)
    if match:
        question = match.group(1).strip()
        doc = content[:match.start()].strip()
        return doc, question

    # Fallback: use the last question mark and the line it appears on.
    q_idx = content.rfind("?")
    if q_idx != -1:
        line_start = content.rfind("\n", 0, q_idx)
        if line_start == -1:
            line_start = 0
        question = content[line_start:q_idx + 1].strip()
        doc = content[:line_start].strip()
        return doc, question

    return content, ""


def extract_sniah_answers(extra_info: dict) -> List[str]:
    answers = []
    if not isinstance(extra_info, dict):
        return answers
    gt = extra_info.get("ground_truth")
    if isinstance(gt, dict):
        raw = gt.get("answers")
        if isinstance(raw, list):
            for item in raw:
                if isinstance(item, str) and item.strip():
                    answers.append(item.strip())
        elif isinstance(raw, str) and raw.strip():
            answers.append(raw.strip())
    return answers
