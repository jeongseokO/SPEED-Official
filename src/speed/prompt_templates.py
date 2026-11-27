from __future__ import annotations

from typing import Iterable, List, Optional, Sequence, Tuple, Union

DEFAULT_SYSTEM_PROMPT = "You are a helpful assistant."
QA_BOXED_INSTRUCTION = "Provide the answer and finish with the short answer inside \\\\boxed{}."

TASK_ALIASES = {
    "docqa": "qa_doc",
    "doc_qa": "qa_doc",
    "doc-qa": "qa_doc",
    "summarize": "summary",
    "summarization": "summary",
    "coding": "code",
    "verbatim": "raw",
    "multiple_choice": "choice",
    "multiple-choice": "choice",
}

# Known dataset -> task mapping (extend as needed)
DATASET_TASKS = {
    "gsm8k": "math",
    "math": "math",
    "nemotron_math_v2": "math",
    "nvidia_nemotron_math_v2": "math",
    "triviaqa": "qa_doc",
    "hotpotqa": "qa_doc",
    "sniah": "qa_doc",
    "longbench": "raw",
    "cnn_dailymail": "summary",
    "mbpp": "code",
    "opencodeinstruct": "code",
    "open_code_instruct": "code",
}


def normalize_task_name(task: Optional[str]) -> str:
    t = str(task or "qa_doc").strip().lower()
    return TASK_ALIASES.get(t, t or "qa_doc")


def task_from_source(source: Optional[str], explicit_task: Optional[str] = None) -> str:
    if explicit_task:
        t = normalize_task_name(explicit_task)
        if t:
            return t
    if source:
        return DATASET_TASKS.get(str(source).strip().lower(), "qa_doc")
    return "qa_doc"


DocumentInput = Optional[Union[str, Sequence[str]]]


def _normalize_documents(document: DocumentInput) -> List[str]:
    if document is None:
        return []
    if isinstance(document, str):
        doc = document.strip()
        return [doc] if doc else []
    if isinstance(document, Sequence):
        docs = []
        for item in document:
            if item is None:
                continue
            if not isinstance(item, str):
                item = str(item)
            item = item.strip()
            if item:
                docs.append(item)
        return docs
    doc = str(document).strip()
    return [doc] if doc else []


def join_context_blocks(blocks: Iterable[str]) -> str:
    parts = [b.strip() for b in blocks if isinstance(b, str) and b.strip()]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    # Join with blank lines only (no numbering labels).
    return "\n\n".join(parts)


def _format_doc_block(docs: List[str], singular_label: str, plural_label: str) -> str:
    if not docs:
        return ""
    joined = join_context_blocks(docs)
    if not joined:
        return ""
    return f"{singular_label}:\n{joined}"


def build_prompt_parts(task: str, question: str, document: DocumentInput) -> Tuple[str, str]:
    t = normalize_task_name(task)
    q = (question or "").strip()
    docs = _normalize_documents(document)

    if t == "summary":
        instruction = q if q else "Summarize the passage."
        doc_text = _format_doc_block(docs, "Passage", "Passages")
        return doc_text, instruction
    if t == "code":
        if not q:
            q = "Solve the following problem."
        return "", f"Write code to solve the following problem:\n{q}"
    if t == "raw":
        return "", q or join_context_blocks(docs)
    if t == "choice":
        joined = join_context_blocks(docs)
        doc_text = ""
        if joined:
            question_word = "questions" if q.endswith("Let’s think step by step:") else "question"
            doc_text = (
                f"Please read the following text and answer the {question_word} below.\n\n"
                "<text>\n"
                f"{joined}\n"
                "</text>"
            )
        return doc_text, q
    if t == "math":
        content = q if q else join_context_blocks(docs)
        if content:
            return "", f"{content}\n\n{QA_BOXED_INSTRUCTION}"
        return "", QA_BOXED_INSTRUCTION

    # qa_doc default
    doc_text = _format_doc_block(docs, "Document", "Documents")
    query_text = f"Question: {q}" if q else ""
    if query_text:
        query_text = f"{query_text}\n{QA_BOXED_INSTRUCTION}"
    else:
        query_text = QA_BOXED_INSTRUCTION
    return doc_text, query_text


def build_user_content(task: str, question: str, document: DocumentInput) -> str:
    doc_text, query_text = build_prompt_parts(task, question, document)
    if doc_text and query_text:
        return f"{doc_text}\n\n{query_text}"
    return doc_text or query_text
