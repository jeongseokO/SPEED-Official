#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, Optional

from datasets import load_dataset

try:
    from .speed_utils.sniah_utils import (
        extract_user_content,
        split_sniah_user_content,
        extract_sniah_answers,
    )
except ImportError:
    from speed_utils.sniah_utils import (
        extract_user_content,
        split_sniah_user_content,
        extract_sniah_answers,
    )


def _match_task(category: str, ruler_task: str, task_filter: str) -> bool:
    if not task_filter or task_filter in {"all", "*"}:
        return True
    task_filter = task_filter.lower()
    category = (category or "").lower()
    ruler_task = (ruler_task or "").lower()
    return (task_filter in category) or (task_filter in ruler_task)


def _parse_context_length(category: str, info_length: Optional[int]) -> int:
    if isinstance(info_length, int) and info_length > 0:
        return info_length
    if isinstance(info_length, str) and info_length.isdigit():
        return int(info_length)
    if category:
        # category often ends with _{length} (e.g., niah_single_1_4096)
        parts = category.split("_")
        if parts and parts[-1].isdigit():
            return int(parts[-1])
    return 0


def _format_answer(answer: str, style: str) -> str:
    ans = (answer or "").strip()
    if not ans:
        return ""
    style = (style or "raw").strip().lower()
    if style == "boxed":
        return f"The answer is \\boxed{{{ans}}}"
    if style == "boxed_only":
        return f"\\boxed{{{ans}}}"
    return ans


def iter_sniah_records(
    dataset_name: str,
    config: str,
    split: str,
    task_filter: str,
    context_length: int,
    max_samples: int,
    seed: int,
    max_doc_chars: int,
    answer_style: str,
) -> Iterable[dict]:
    ds = load_dataset(dataset_name, config, split=split)
    if max_samples and max_samples > 0:
        ds = ds.shuffle(seed=seed).select(range(min(max_samples, len(ds))))

    for idx, ex in enumerate(ds):
        category = ex.get("category") if isinstance(ex, dict) else ""
        info = ex.get("extra_info") or {}
        if not _match_task(category, info.get("ruler_task"), task_filter):
            continue

        ctx_len = _parse_context_length(category, info.get("context_length"))
        if context_length and ctx_len and int(context_length) != int(ctx_len):
            continue

        prompt = ex.get("prompt") if isinstance(ex, dict) else ""
        user = extract_user_content(prompt)
        doc, question = split_sniah_user_content(user)

        if max_doc_chars and isinstance(doc, str) and len(doc) > max_doc_chars:
            doc = doc[:max_doc_chars]

        raw_answers = extract_sniah_answers(info)
        answers = [_format_answer(a, answer_style) for a in raw_answers if isinstance(a, str) and a.strip()]
        if not answers:
            continue

        record = {
            "question_id": f"sniah_{idx}",
            "question": question,
            "document": doc,
            "response": answers[0],
            "response_correct": True,
            "responses": answers,
            "responses_correct": [True for _ in answers],
            "source": "sniah",
            "task": "qa_doc",
            "meta": {
                "category": category,
                "ruler_task": info.get("ruler_task"),
                "ruler_config": info.get("ruler_config"),
                "context_length": info.get("context_length"),
                "variant": info.get("variant"),
            },
        }
        yield record


def parse_args():
    p = argparse.ArgumentParser("Build S-NIAH JSONL dataset for speed training")
    p.add_argument("--output", type=str, required=True, help="Output JSONL path.")
    p.add_argument("--dataset", type=str, default="tonychenxyz/ruler-full")
    p.add_argument("--config", type=str, default="plain")
    p.add_argument("--split", type=str, default="validation")
    p.add_argument("--task_filter", type=str, default="niah_single",
                   help="Substring filter for RULER task/category (e.g., niah_single_1).")
    p.add_argument("--context_length", type=int, default=0,
                   help="Optional filter on context length (0 = no filter).")
    p.add_argument("--max_samples", type=int, default=0, help="Shuffle and keep at most N samples (0 = all).")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--max_doc_chars", type=int, default=0,
                   help="Optional hard cap on document characters (0 = keep full).")
    p.add_argument("--answer_style", type=str, default="boxed",
                   choices=["raw", "boxed", "boxed_only"],
                   help="How to format answers in JSONL (default: boxed).")
    return p.parse_args()


def main():
    args = parse_args()
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    total = 0
    with out_path.open("w", encoding="utf-8") as f:
        for rec in iter_sniah_records(
            dataset_name=args.dataset,
            config=args.config,
            split=args.split,
            task_filter=args.task_filter,
            context_length=int(args.context_length or 0),
            max_samples=int(args.max_samples or 0),
            seed=int(args.seed or 0),
            max_doc_chars=int(args.max_doc_chars or 0),
            answer_style=str(args.answer_style or "boxed"),
        ):
            f.write(json.dumps(rec, ensure_ascii=True) + "\n")
            total += 1

    print(f"[sniah] saved {total} samples -> {out_path}")


if __name__ == "__main__":
    main()
