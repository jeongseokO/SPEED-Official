#!/usr/bin/env python3
from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any

try:
    from .prompt_templates import DEFAULT_SYSTEM_PROMPT, build_user_content, join_context_blocks, task_from_source
except Exception:
    from prompt_templates import DEFAULT_SYSTEM_PROMPT, build_user_content, join_context_blocks, task_from_source


FORMAT_VERSION = "teacher_cache_downstream_sft_v2"
DEFAULT_TEACHER_CACHE = str(Path(__file__).resolve().parents[2] / "data" / "teacher_cache_source.jsonl")


def _sanitize_tag(value: str) -> str:
    allowed = []
    for ch in str(value or ""):
        allowed.append(ch if ch.isalnum() or ch in "._-" else "-")
    tag = "".join(allowed).strip("-")
    return tag or "data"


def _path_fingerprint(path: Path) -> dict[str, Any]:
    stat = path.stat()
    return {
        "path": str(path),
        "size": int(stat.st_size),
        "mtime_ns": int(stat.st_mtime_ns),
    }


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


def _default_output_path(
    speed_dir: Path,
    teacher_cache_file: Path,
    target_policy: str,
    document_policy: str,
    max_questions: int,
    max_responses_per_question: int,
) -> Path:
    q_tag = f".q{int(max_questions)}" if int(max_questions) > 0 else ""
    r_tag = f".r{int(max_responses_per_question)}" if int(max_responses_per_question) > 0 else ""
    source_stem = _sanitize_tag(teacher_cache_file.stem)
    filename = f"{source_stem}.{_sanitize_tag(target_policy)}.{_sanitize_tag(document_policy)}{q_tag}{r_tag}.jsonl"
    return speed_dir / "data" / filename


def _question_id(rec: dict[str, Any], fallback_index: int) -> str:
    rid = rec.get("question_id", rec.get("id"))
    if rid is None and isinstance(rec.get("question"), dict):
        rid = rec["question"].get("id", rec["question"].get("question_id"))
    if rid is None:
        rid = f"teacher_cache_{fallback_index}"
    return str(rid)


def _question_text(rec: dict[str, Any]) -> str:
    question = rec.get("question")
    if isinstance(question, dict):
        question = question.get("text")
    return str(question or "").strip()


def _teacher_sample_text(sample: Any) -> str:
    if isinstance(sample, dict):
        return str(sample.get("text") or "").strip()
    if isinstance(sample, str):
        return sample.strip()
    return ""


def _teacher_sample_is_correct(sample: Any) -> bool:
    if not isinstance(sample, dict):
        return False
    for key in ("em_correct", "is_correct", "correct", "is_gold", "gold"):
        if key in sample:
            return bool(sample.get(key))
    return False


def _format_document(doc: Any) -> str:
    if isinstance(doc, str):
        return doc.strip()
    if not isinstance(doc, dict):
        return ""
    text = str(doc.get("text") or "").strip()
    return text


def _selected_documents(rec: dict[str, Any], document_policy: str) -> list[str]:
    if document_policy == "question_only":
        return []

    docs = rec.get("documents") if isinstance(rec.get("documents"), list) else []
    chosen = docs
    if document_policy == "gold":
        gold_indices = rec.get("gold_indices")
        if isinstance(gold_indices, list):
            chosen = [docs[idx] for idx in gold_indices if isinstance(idx, int) and 0 <= idx < len(docs)]

    formatted = []
    for doc in chosen:
        text = _format_document(doc)
        if text:
            formatted.append(text)
    return formatted


def _normalize_target_policy(target_policy: str) -> str:
    policy = str(target_policy or "correct_only").strip().lower()
    aliases = {
        "correct_all": "correct_only",
    }
    policy = aliases.get(policy, policy)
    if policy not in {"correct_first", "correct_unique", "correct_only", "all_unique", "all"}:
        raise ValueError(f"Unsupported target_policy: {target_policy}")
    return policy


def _selected_targets(
    rec: dict[str, Any],
    target_policy: str,
    max_responses_per_question: int,
) -> list[tuple[int, str]]:
    teacher_samples = rec.get("teacher_samples")
    if not isinstance(teacher_samples, list):
        return []

    policy = _normalize_target_policy(target_policy)
    response_cap = max(0, int(max_responses_per_question))

    if policy == "correct_first":
        for sample_index, sample in enumerate(teacher_samples):
            text = _teacher_sample_text(sample)
            if not text:
                continue
            if _teacher_sample_is_correct(sample):
                return [(sample_index, text)]
        return []

    require_correct = policy in {"correct_unique", "correct_only"}
    dedupe = policy in {"correct_unique", "all_unique"}
    seen: set[str] = set()
    selected: list[tuple[int, str]] = []

    for sample_index, sample in enumerate(teacher_samples):
        text = _teacher_sample_text(sample)
        if not text:
            continue
        if require_correct and not _teacher_sample_is_correct(sample):
            continue
        if dedupe:
            if text in seen:
                continue
            seen.add(text)
        selected.append((sample_index, text))
        if response_cap > 0 and len(selected) >= response_cap:
            break
    return selected


def _convert_record(
    rec: dict[str, Any],
    *,
    fallback_index: int,
    target_policy: str,
    document_policy: str,
    max_responses_per_question: int,
    dataset_name: str,
    task: str,
    default_source: str,
    use_context_mode: bool,
) -> tuple[list[dict[str, Any]], str]:
    question_text = _question_text(rec)
    if not question_text:
        return [], ""

    documents = _selected_documents(rec, document_policy)
    qid = _question_id(rec, fallback_index)
    source = str(rec.get("source") or default_source)
    task_name = task_from_source(source, explicit_task=task)
    context_text = join_context_blocks(documents)
    if use_context_mode and context_text:
        query_content = build_user_content(task=task_name, question=question_text, document="")
        user_content = f"Context: {context_text}\n{query_content or question_text}".strip()
    else:
        user_content = build_user_content(task=task_name, question=question_text, document=documents)
    if not user_content:
        user_content = question_text

    targets = _selected_targets(rec, target_policy, max_responses_per_question)
    if not targets:
        return [], qid

    rows: list[dict[str, Any]] = []
    prompt_messages = [
        {"role": "system", "content": DEFAULT_SYSTEM_PROMPT},
        {"role": "user", "content": user_content},
    ]
    for target_index, assistant_text in targets:
        rows.append(
            {
                "id": f"{qid}_target{int(target_index)}",
                "messages": [*prompt_messages, {"role": "assistant", "content": assistant_text}],
                "source": source,
                "dataset_name": dataset_name,
                "task": task_name,
                "question_id": qid,
                "target_index": int(target_index),
                "target_policy": _normalize_target_policy(target_policy),
                "document_policy": document_policy,
                "use_context_mode": int(bool(use_context_mode)),
                "context": context_text if use_context_mode else "",
            }
        )
    return rows, qid


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Prepare teacher-cache data for downstream Open-Instruct SFT.")
    parser.add_argument("--teacher_cache_file", type=str, default=DEFAULT_TEACHER_CACHE)
    parser.add_argument("--output_file", type=str, default="")
    parser.add_argument("--dataset_name", type=str, default="docqa")
    parser.add_argument("--task", type=str, default="qa_doc")
    parser.add_argument(
        "--target_policy",
        type=str,
        choices=["correct_first", "correct_unique", "correct_only", "correct_all", "all_unique", "all"],
        default="correct_only",
    )
    parser.add_argument(
        "--document_policy",
        type=str,
        choices=["all", "gold", "question_only"],
        default="all",
    )
    parser.add_argument("--max_questions", type=int, default=0)
    parser.add_argument("--max_responses_per_question", type=int, default=0)
    parser.add_argument("--use_context_mode", action="store_true")
    parser.add_argument("--force_rebuild", action="store_true")
    return parser


def main() -> None:
    parser = build_argparser()
    args = parser.parse_args()
    normalized_target_policy = _normalize_target_policy(args.target_policy)
    if int(args.max_questions) < 0:
        raise ValueError("--max_questions must be >= 0.")
    if int(args.max_responses_per_question) < 0:
        raise ValueError("--max_responses_per_question must be >= 0.")

    speed_dir = Path(__file__).resolve().parent
    teacher_cache_file = Path(args.teacher_cache_file).expanduser().resolve()
    if not teacher_cache_file.is_file():
        raise FileNotFoundError(f"teacher cache file not found: {teacher_cache_file}")

    output_file = (
        Path(args.output_file).expanduser().resolve()
        if args.output_file
        else _default_output_path(
            speed_dir,
            teacher_cache_file,
            normalized_target_policy,
            args.document_policy,
            args.max_questions,
            args.max_responses_per_question,
        ).resolve()
    )
    meta_file = output_file.with_suffix(output_file.suffix + ".meta.json")
    lock_file = output_file.with_suffix(output_file.suffix + ".lock")
    default_source = _sanitize_tag(str(args.dataset_name or teacher_cache_file.stem))

    meta_expect = {
        "format_version": FORMAT_VERSION,
        "teacher_cache_file": _path_fingerprint(teacher_cache_file),
        "teacher_cache_stem": teacher_cache_file.stem,
        "dataset_name": str(args.dataset_name),
        "task": str(args.task),
        "target_policy": normalized_target_policy,
        "document_policy": args.document_policy,
        "use_context_mode": int(bool(args.use_context_mode)),
        "max_questions": int(args.max_questions),
        "max_responses_per_question": int(args.max_responses_per_question),
        "default_source": default_source,
        "system_prompt": DEFAULT_SYSTEM_PROMPT,
        "prompt_builder": "prompt_templates.build_user_content(task=<resolved_task>)",
    }

    with _exclusive_file_lock(lock_file):
        if output_file.is_file() and meta_file.is_file() and not args.force_rebuild:
            current_meta = _read_json(meta_file)
            if all(current_meta.get(key) == value for key, value in meta_expect.items()):
                print(f"[prepare_downstream_sft] reuse prepared data: {output_file}")
                print(
                    "[prepare_downstream_sft] stats:",
                    f"questions_scanned={current_meta.get('questions_scanned')}",
                    f"questions_written={current_meta.get('questions_written')}",
                    f"rows_written={current_meta.get('rows_written')}",
                    f"questions_skipped_no_target={current_meta.get('questions_skipped_no_target')}",
                )
                return

        output_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_output = output_file.with_suffix(output_file.suffix + f".tmp.{os.getpid()}")

        questions_scanned = 0
        questions_written = 0
        rows_written = 0
        questions_skipped_parse = 0
        questions_skipped_schema = 0
        questions_skipped_empty_question = 0
        questions_skipped_no_target = 0
        unique_question_ids: set[str] = set()

        try:
            with teacher_cache_file.open("r", encoding="utf-8") as f_in, tmp_output.open("w", encoding="utf-8") as f_out:
                for raw_line in f_in:
                    if args.max_questions > 0 and questions_scanned >= int(args.max_questions):
                        break
                    line = raw_line.strip()
                    if not line:
                        continue
                    questions_scanned += 1
                    try:
                        rec = json.loads(line)
                    except Exception:
                        questions_skipped_parse += 1
                        continue
                    if not isinstance(rec, dict) or not isinstance(rec.get("documents"), list):
                        questions_skipped_schema += 1
                        continue
                    if not _question_text(rec):
                        questions_skipped_empty_question += 1
                        continue

                    rows, qid = _convert_record(
                        rec,
                        fallback_index=questions_scanned,
                        target_policy=args.target_policy,
                        document_policy=args.document_policy,
                        max_responses_per_question=int(args.max_responses_per_question),
                        dataset_name=str(args.dataset_name),
                        task=str(args.task),
                        default_source=default_source,
                        use_context_mode=bool(args.use_context_mode),
                    )
                    if not rows:
                        questions_skipped_no_target += 1
                        continue

                    questions_written += 1
                    unique_question_ids.add(qid)
                    for row in rows:
                        f_out.write(json.dumps(row, ensure_ascii=False) + "\n")
                        rows_written += 1

                    if questions_scanned % 5000 == 0:
                        print(
                            "[prepare_downstream_sft]",
                            f"scanned={questions_scanned}",
                            f"questions_written={questions_written}",
                            f"rows_written={rows_written}",
                            f"questions_skipped_no_target={questions_skipped_no_target}",
                        )

            if rows_written == 0:
                raise RuntimeError(
                    "No downstream SFT rows were produced. "
                    f"questions_scanned={questions_scanned} questions_skipped_no_target={questions_skipped_no_target}"
                )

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
                "questions_scanned": int(questions_scanned),
                "questions_written": int(questions_written),
                "rows_written": int(rows_written),
                "unique_question_ids": int(len(unique_question_ids)),
                "questions_skipped_parse": int(questions_skipped_parse),
                "questions_skipped_schema": int(questions_skipped_schema),
                "questions_skipped_empty_question": int(questions_skipped_empty_question),
                "questions_skipped_no_target": int(questions_skipped_no_target),
            }
        )
        _write_json(meta_file, meta_payload)

        print(f"[prepare_downstream_sft] wrote {rows_written} rows from {questions_written} questions -> {output_file}")
        print(
            "[prepare_downstream_sft] stats:",
            f"questions_scanned={questions_scanned}",
            f"questions_skipped_parse={questions_skipped_parse}",
            f"questions_skipped_schema={questions_skipped_schema}",
            f"questions_skipped_empty_question={questions_skipped_empty_question}",
            f"questions_skipped_no_target={questions_skipped_no_target}",
        )


if __name__ == "__main__":
    main()
    sys.stdout.flush()
    sys.stderr.flush()
