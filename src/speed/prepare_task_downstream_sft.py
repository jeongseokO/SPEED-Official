#!/usr/bin/env python3
from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator, Optional

try:
    from .prompt_templates import DEFAULT_SYSTEM_PROMPT, build_user_content, normalize_task_name
except Exception:
    from prompt_templates import DEFAULT_SYSTEM_PROMPT, build_user_content, normalize_task_name


FORMAT_VERSION = "hf_task_downstream_sft_v1"


def _sanitize_tag(value: str) -> str:
    allowed = []
    for ch in str(value or ""):
        allowed.append(ch if ch.isalnum() or ch in "._-" else "-")
    tag = "".join(allowed).strip("-")
    return tag or "data"


def _read_json(path: Path) -> dict[str, Any]:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


@contextmanager
def _exclusive_file_lock(lock_path: Path):
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+", encoding="utf-8") as lock_fp:
        fcntl.flock(lock_fp.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(lock_fp.fileno(), fcntl.LOCK_UN)


def _safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        out = float(value)
        if out == out and out not in (float("inf"), float("-inf")):
            return out
        return None
    try:
        out = float(str(value).strip())
    except Exception:
        return None
    return out if out == out and out not in (float("inf"), float("-inf")) else None


def _safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value.strip()
    return str(value).strip()


def _extract_math_final(text: str) -> str:
    s = _safe_text(text)
    if not s:
        return ""
    boxed = re.search(r"\\boxed\{([^{}]+)\}", s)
    if boxed:
        return boxed.group(1).strip()
    m = re.search(r"(?i)(final\s+answer|answer)\s*[:=]\s*(.+)", s)
    if m:
        return m.group(2).strip()
    lines = [ln.strip() for ln in s.splitlines() if ln.strip()]
    if lines:
        return lines[-1]
    return s


def _ensure_boxed_final(answer_text: str, final_answer: str) -> str:
    text = _safe_text(answer_text)
    final = _safe_text(final_answer)
    if "\\boxed{" in text or not final:
        return text
    if text:
        return f"{text}\n\n\\boxed{{{final}}}"
    return f"\\boxed{{{final}}}"


def _extract_last_assistant_text(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        if str(msg.get("role") or "").strip().lower() != "assistant":
            continue
        content = msg.get("content")
        if isinstance(content, str) and content.strip():
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict):
                    text = item.get("text")
                    if isinstance(text, str) and text.strip():
                        parts.append(text.strip())
            if parts:
                return "\n".join(parts).strip()
    return ""


def _iter_hf_dataset(
    dataset_name: str,
    config_name: Optional[str],
    split: str,
    cache_dir: Optional[str],
) -> Iterable[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except Exception as exc:
        raise RuntimeError("datasets package is required to prepare HF downstream SFT data.") from exc

    kwargs: dict[str, Any] = {
        "split": split,
        "streaming": True,
    }
    if cache_dir:
        kwargs["cache_dir"] = cache_dir
    if config_name:
        return load_dataset(dataset_name, config_name, **kwargs)
    return load_dataset(dataset_name, **kwargs)


def _make_row(
    *,
    row_id: str,
    task: str,
    question: str,
    document: str,
    assistant: str,
    dataset_name: str,
    source: str,
    question_id: str,
    source_dataset: str,
    source_split: str,
    use_context_mode: bool,
) -> Optional[dict[str, Any]]:
    assistant_text = _safe_text(assistant)
    question_text = _safe_text(question)
    document_text = _safe_text(document)
    if not assistant_text:
        return None
    if use_context_mode and document_text:
        query_content = build_user_content(task=task, question=question_text, document="")
        user_content = f"Context: {document_text}\n{query_content or question_text}".strip()
    else:
        user_content = build_user_content(task=task, question=question_text, document=document_text)
    if not user_content:
        user_content = question_text or document_text
    if not user_content:
        return None
    return {
        "id": row_id,
        "messages": [
            {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_text},
        ],
        "source": source,
        "dataset_name": dataset_name,
        "task": task,
        "question_id": question_id,
        "source_dataset": source_dataset,
        "source_split": source_split,
        "use_context_mode": int(bool(use_context_mode)),
        "context": document_text if use_context_mode else "",
    }


def _iter_nemotron_rows(args) -> Iterator[dict[str, Any]]:
    task = "math"
    source = "nemotron_math_v2"
    for split in args.nemotron_splits:
        for idx, ex in enumerate(
            _iter_hf_dataset(args.nemotron_dataset, args.nemotron_config, split, args.cache_dir),
            start=1,
        ):
            question = _safe_text(ex.get("problem"))
            assistant = _extract_last_assistant_text(ex.get("messages"))
            if not assistant:
                assistant = _ensure_boxed_final("", _safe_text(ex.get("expected_answer")))
            else:
                assistant = _ensure_boxed_final(assistant, _safe_text(ex.get("expected_answer")))
            if not question or not assistant:
                continue
            qid = _safe_text(ex.get("uuid")) or f"{source}_{split}_{idx}"
            row = _make_row(
                row_id=f"{source}_{qid}",
                task=task,
                question=question,
                document="",
                assistant=assistant,
                dataset_name=args.dataset_name,
                source=source,
                question_id=qid,
                source_dataset=args.nemotron_dataset,
                source_split=split,
                use_context_mode=bool(args.use_context_mode),
            )
            if row is not None:
                yield row


def _iter_cnndm_rows(args) -> Iterator[dict[str, Any]]:
    task = "summary"
    source = "cnn_dailymail"
    for idx, ex in enumerate(
        _iter_hf_dataset(args.cnndm_dataset, args.cnndm_config, args.cnndm_split, args.cache_dir),
        start=1,
    ):
        article = _safe_text(ex.get("article"))
        highlights = _safe_text(ex.get("highlights"))
        if not article or not highlights:
            continue
        row = _make_row(
            row_id=f"{source}_{idx}",
            task=task,
            question="Summarize the passage.",
            document=article,
            assistant=highlights,
            dataset_name=args.dataset_name,
            source=source,
            question_id=f"{source}_{idx}",
            source_dataset=args.cnndm_dataset,
            source_split=args.cnndm_split,
            use_context_mode=bool(args.use_context_mode),
        )
        if row is not None:
            yield row


def _iter_opencode_rows(args) -> Iterator[dict[str, Any]]:
    task = "code"
    source = "opencodeinstruct"
    min_test_score = _safe_float(args.opencode_min_test_score)
    for idx, ex in enumerate(
        _iter_hf_dataset(args.opencode_dataset, args.opencode_config, args.opencode_split, args.cache_dir),
        start=1,
    ):
        question = _safe_text(ex.get("input"))
        assistant = _safe_text(ex.get("output"))
        if not question or not assistant:
            continue
        test_score = _safe_float(ex.get("average_test_score"))
        if min_test_score is not None:
            if test_score is None or test_score < min_test_score:
                continue
        qid = _safe_text(ex.get("id")) or f"{source}_{idx}"
        row = _make_row(
            row_id=f"{source}_{qid}",
            task=task,
            question=question,
            document="",
            assistant=assistant,
            dataset_name=args.dataset_name,
            source=source,
            question_id=qid,
            source_dataset=args.opencode_dataset,
            source_split=args.opencode_split,
            use_context_mode=bool(args.use_context_mode),
        )
        if row is not None:
            yield row


def _default_output_path(speed_dir: Path, dataset_name: str, task: str, max_samples: int) -> Path:
    q_tag = f".q{int(max_samples)}" if int(max_samples) > 0 else ""
    filename = f"{_sanitize_tag(dataset_name)}.{_sanitize_tag(task)}{q_tag}.jsonl"
    return speed_dir / "data" / filename


def _write_limited_rows(
    f_out,
    rows: Iterable[dict[str, Any]],
    *,
    limit: int,
    stats: dict[str, Any],
) -> int:
    written = 0
    for row in rows:
        if limit > 0 and written >= limit:
            break
        f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
        written += 1
        stats["rows_written"] += 1
        stats["unique_question_ids"].add(str(row.get("question_id") or row.get("id") or ""))
        source = str(row.get("source") or "unknown")
        stats["rows_by_source"][source] = int(stats["rows_by_source"].get(source, 0)) + 1
    return written


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare Hugging Face downstream datasets for Open-Instruct SFT.")
    parser.add_argument("--task", type=str, required=True)
    parser.add_argument("--dataset_name", type=str, default="")
    parser.add_argument("--output_file", type=str, default="")
    parser.add_argument("--max_samples", type=int, default=0)
    parser.add_argument("--force_rebuild", action="store_true")
    parser.add_argument("--cache_dir", type=str, default="")
    parser.add_argument("--use_context_mode", action="store_true")

    parser.add_argument("--nemotron_dataset", type=str, default="nvidia/Nemotron-Math-v2")
    parser.add_argument("--nemotron_config", type=str, default="default")
    parser.add_argument(
        "--nemotron_splits",
        nargs="+",
        default=["high_part00", "high_part01", "high_part02"],
    )

    parser.add_argument("--cnndm_dataset", type=str, default="abisee/cnn_dailymail")
    parser.add_argument("--cnndm_config", type=str, default="3.0.0")
    parser.add_argument("--cnndm_split", type=str, default="train")

    parser.add_argument("--opencode_dataset", type=str, default="nvidia/OpenCodeInstruct")
    parser.add_argument("--opencode_config", type=str, default="")
    parser.add_argument("--opencode_split", type=str, default="train")
    parser.add_argument("--opencode_min_test_score", type=str, default="1.0")
    return parser


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()

    task = normalize_task_name(args.task)
    if task not in {"math", "summary", "code"}:
        raise ValueError(f"Unsupported task for HF downstream SFT prep: {args.task}")
    if int(args.max_samples) < 0:
        raise ValueError("--max_samples must be >= 0.")

    speed_dir = Path(__file__).resolve().parent
    dataset_name = _safe_text(args.dataset_name) or {
        "math": "nemotron_math_v2",
        "summary": "cnn_dailymail",
        "code": "opencodeinstruct",
    }[task]
    output_file = (
        Path(args.output_file).expanduser().resolve()
        if args.output_file
        else _default_output_path(speed_dir, dataset_name, task, int(args.max_samples)).resolve()
    )
    meta_file = output_file.with_suffix(output_file.suffix + ".meta.json")
    lock_file = output_file.with_suffix(output_file.suffix + ".lock")

    meta_expect = {
        "format_version": FORMAT_VERSION,
        "task": task,
        "dataset_name": dataset_name,
        "max_samples": int(args.max_samples),
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "prompt_builder": "prompt_templates.build_user_content(task=<normalized_task>)",
        "nemotron_dataset": args.nemotron_dataset,
        "nemotron_config": args.nemotron_config,
        "nemotron_splits": list(args.nemotron_splits),
        "cnndm_dataset": args.cnndm_dataset,
        "cnndm_config": args.cnndm_config,
        "cnndm_split": args.cnndm_split,
        "opencode_dataset": args.opencode_dataset,
        "opencode_config": args.opencode_config,
        "opencode_split": args.opencode_split,
        "opencode_min_test_score": str(args.opencode_min_test_score),
        "cache_dir": _safe_text(args.cache_dir),
        "use_context_mode": int(bool(args.use_context_mode)),
    }

    with _exclusive_file_lock(lock_file):
        if output_file.is_file() and meta_file.is_file() and not args.force_rebuild:
            current_meta = _read_json(meta_file)
            if all(current_meta.get(key) == value for key, value in meta_expect.items()):
                print(f"[prepare_task_downstream_sft] reuse prepared data: {output_file}")
                print(
                    "[prepare_task_downstream_sft] stats:",
                    f"rows_written={current_meta.get('rows_written')}",
                    f"rows_by_source={current_meta.get('rows_by_source')}",
                )
                return

        output_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_output = output_file.with_suffix(output_file.suffix + f".tmp.{os.getpid()}")
        stats = {
            "rows_written": 0,
            "rows_by_source": {},
            "unique_question_ids": set(),
        }

        try:
            with tmp_output.open("w", encoding="utf-8") as f_out:
                if task == "math":
                    _write_limited_rows(
                        f_out,
                        _iter_nemotron_rows(args),
                        limit=int(args.max_samples),
                        stats=stats,
                    )
                elif task == "summary":
                    _write_limited_rows(
                        f_out,
                        _iter_cnndm_rows(args),
                        limit=int(args.max_samples),
                        stats=stats,
                    )
                else:
                    _write_limited_rows(
                        f_out,
                        _iter_opencode_rows(args),
                        limit=int(args.max_samples),
                        stats=stats,
                    )

            if int(stats["rows_written"]) <= 0:
                raise RuntimeError("No downstream SFT rows were produced.")

            os.replace(tmp_output, output_file)
        finally:
            try:
                tmp_output.unlink(missing_ok=True)
            except Exception:
                pass

        meta_payload = dict(meta_expect)
        meta_payload.update(
            {
                "output_file": str(output_file),
                "rows_written": int(stats["rows_written"]),
                "rows_by_source": dict(sorted(stats["rows_by_source"].items())),
                "unique_question_ids": int(len(stats["unique_question_ids"])),
            }
        )
        _write_json(meta_file, meta_payload)

        print(f"[prepare_task_downstream_sft] wrote {stats['rows_written']} rows -> {output_file}")
        print(
            "[prepare_task_downstream_sft] stats:",
            f"rows_by_source={dict(sorted(stats['rows_by_source'].items()))}",
            f"unique_question_ids={len(stats['unique_question_ids'])}",
        )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
