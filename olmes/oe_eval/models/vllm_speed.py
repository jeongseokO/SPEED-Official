from __future__ import annotations

import copy
import gc
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Iterable, List, Optional

from lm_eval import utils
from lm_eval.api.model import LM
from tqdm import tqdm
from transformers import AutoTokenizer

from oe_eval.components.requests import (
    GenerateUntilAndLoglikelihoodRequest,
    GenerateUntilRequest,
    LoglikelihoodRequest,
    LoglikelihoodRollingRequest,
)
from oe_eval.utils import cut_at_stop_sequence

eval_logger = utils.eval_logger
_AUTO_BATCH_SIZE = sys.maxsize


def _repo_root() -> Path:
    return Path(__file__).resolve().parents[3]


def _ensure_speed_imports(use_installed_vllm: bool) -> None:
    repo = _repo_root()
    src = repo / "src"
    if str(src) not in sys.path:
        sys.path.insert(0, str(src))
    if not use_installed_vllm:
        local_vllm = repo / "vllm"
        if local_vllm.is_dir() and str(local_vllm) not in sys.path:
            sys.path.insert(0, str(local_vllm))


def _as_bool(value: Any, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in {"1", "true", "yes", "on", "y"}


def _as_int(value: Any, default: int = 0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _as_float(value: Any, default: float) -> float:
    try:
        return float(value)
    except Exception:
        return default


def _resolve_request_batch_size(batch_size: Any, vllm_batch_size: Any = None) -> int:
    raw_vllm = str(vllm_batch_size).strip().lower()
    if raw_vllm in {"", "none"}:
        raw = str(batch_size).strip().lower()
    else:
        raw = raw_vllm
    if raw in {"auto", "dynamic", "full", "0", "-1"}:
        return _AUTO_BATCH_SIZE
    return max(1, _as_int(raw, 1))


def _target_logprob(position_logprobs: Any, token_id: int) -> float:
    if position_logprobs is None:
        raise RuntimeError("vLLM did not return logprobs for a scored token.")
    item = position_logprobs.get(int(token_id)) if hasattr(position_logprobs, "get") else None
    if item is None:
        raise RuntimeError(
            "vLLM logprobs did not include target token "
            f"{int(token_id)}. Increase logprobs or use logprob_token_ids support."
        )
    return float(getattr(item, "logprob", item))


def _normalize_targets(raw: Any) -> tuple[str, ...]:
    if raw is None or raw == "":
        return ("bos", "assistant")
    if isinstance(raw, str):
        values = raw.split(",")
    else:
        values = list(raw)
    out = tuple(str(x).strip().lower() for x in values if str(x).strip())
    return out or ("bos", "assistant")


def _atomic_special_stop_token_ids(tokenizer: Any, stop_sequences: Iterable[str]) -> list[int]:
    special_ids = {int(x) for x in (getattr(tokenizer, "all_special_ids", None) or [])}
    unk_token_id = getattr(tokenizer, "unk_token_id", None)
    resolved: list[int] = []
    for stop_sequence in stop_sequences:
        try:
            token_ids = tokenizer.encode(str(stop_sequence), add_special_tokens=False)
        except Exception:
            continue
        if len(token_ids) != 1:
            continue
        token_id = int(token_ids[0])
        if token_id == unk_token_id or token_id not in special_ids:
            continue
        if token_id not in resolved:
            resolved.append(token_id)
    return resolved


def _normalize_position_mode(raw: Any) -> str:
    value = str(raw or "compact").strip().lower().replace("-", "_")
    aliases = {
        "": "compact",
        "speed": "compact",
        "compact": "compact",
        "compressed": "compact",
        "share": "share",
        "shared": "share",
        "original": "share",
        "llopa": "share",
        "llopa_v2": "share",
    }
    out = aliases.get(value, value)
    if out not in {"compact", "share"}:
        raise ValueError(f"lower_upper_position must be compact or share, got {raw!r}")
    return out


class VLLM_Verbose(LM):
    """Local vLLM runner with OLMES' verbose response shape."""

    def __init__(
        self,
        pretrained: str,
        batch_size: int | str = 1,
        max_length: int = 8192,
        tokenizer: Any = None,
        tokenizer_name: Optional[str] = None,
        trust_remote_code: bool = False,
        dtype: Optional[str] = None,
        add_bos_token: bool = False,
        speed_generate: Any = None,
        speed_layers: Any = None,
        speed_upper_targets: Any = None,
        speed_attn: str = "causal",
        speed_no_upper_attn: Any = None,
        lower_upper_position: str = "compact",
        inference_engine: str = "vllm",
        vllm_batch_size: Any = None,
        vllm_tensor_parallel_size: Any = 1,
        vllm_gpu_memory_utilization: Any = 0.95,
        vllm_max_num_batched_tokens: Any = 0,
        vllm_max_model_len: Any = 0,
        vllm_dtype: Optional[str] = None,
        vllm_optimization_profile: str = "safe",
        vllm_enforce_eager: Any = True,
        vllm_enable_chunked_prefill: Any = True,
        vllm_use_installed: Any = False,
        **kwargs: Any,
    ) -> None:
        super().__init__()
        if str(inference_engine or "vllm").strip().lower() != "vllm":
            raise ValueError(f"VLLM_Verbose requires inference_engine=vllm, got {inference_engine!r}")

        use_installed_vllm = _as_bool(vllm_use_installed)
        trust_remote_code = _as_bool(trust_remote_code)
        _ensure_speed_imports(use_installed_vllm)
        if not use_installed_vllm:
            from speed.vllm_speed.downstream_eval import _check_torch_for_local_vllm

            _check_torch_for_local_vllm()

        from speed.vllm_speed.downstream_eval import (
            _prepare_vllm_load_settings,
            _prepare_vllm_model_source,
            _vllm_kwargs,
            _with_long_context_hf_overrides,
        )
        from vllm import LLM

        self.pretrained = str(pretrained)
        self._max_length = int(max_length)
        self.add_bos_token = _as_bool(add_bos_token)
        self._speed_mode = _as_bool(speed_generate)
        self._speed_layers = _as_int(speed_layers, 0)
        self._speed_attn = str(speed_attn or "causal")
        self._speed_no_upper_attn = _as_bool(speed_no_upper_attn)
        self._speed_upper_targets = _normalize_targets(speed_upper_targets)
        self._position_mode = _normalize_position_mode(lower_upper_position)
        self._structured_speed_generate_attached = self._speed_mode
        self._speed_generate_default = self._speed_mode
        self._rank = 0
        self._world_size = 1

        self.batch_size = _resolve_request_batch_size(batch_size, vllm_batch_size)
        self.batch_size_label = "auto" if self.batch_size == _AUTO_BATCH_SIZE else str(self.batch_size)

        if tokenizer is None:
            tokenizer_src = tokenizer_name or self.pretrained
            self.tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_src,
                use_fast=True,
                trust_remote_code=trust_remote_code,
            )
        elif isinstance(tokenizer, str):
            self.tokenizer = AutoTokenizer.from_pretrained(
                tokenizer,
                use_fast=True,
                trust_remote_code=trust_remote_code,
            )
        else:
            self.tokenizer = tokenizer
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.eot_token_id = self.tokenizer.eos_token_id
        self.prefix_token_id = self.eot_token_id or self.tokenizer.bos_token_id or 0

        best_dir = Path(self.pretrained)
        args = SimpleNamespace(
            backbone_dir=str(kwargs.pop("backbone_dir", "") or ""),
            model_name=str(kwargs.pop("model_name", "") or ""),
            tokenizer_name=str(tokenizer_name or ""),
            vllm_dtype=str(vllm_dtype or dtype or "auto"),
            dtype=str(dtype or "auto"),
            inference_mode="speed" if self._speed_mode else "vanilla",
            prefill_layers=self._speed_layers,
            vllm_tensor_parallel_size=_as_int(vllm_tensor_parallel_size, 1),
            vllm_gpu_memory_utilization=_as_float(vllm_gpu_memory_utilization, 0.95),
            vllm_max_num_batched_tokens=_as_int(vllm_max_num_batched_tokens, 0),
            vllm_max_model_len=_as_int(vllm_max_model_len, 0) or self._max_length,
            vllm_enforce_eager=_as_bool(vllm_enforce_eager, True),
            vllm_enable_chunked_prefill=_as_bool(vllm_enable_chunked_prefill, True),
        )
        if best_dir.exists():
            model_src, _runtime_lora_dir, lora_rank, merged_from_adapter_dir = (
                _prepare_vllm_model_source(args, best_dir)
            )
        else:
            model_src = self.pretrained
            lora_rank = None
            merged_from_adapter_dir = None

        self.tokenizer, tokenizer_for_vllm, hf_overrides = _prepare_vllm_load_settings(
            args,
            self.tokenizer,
            model_src,
        )
        hf_overrides = _with_long_context_hf_overrides(
            model_src,
            hf_overrides,
            getattr(args, "vllm_max_model_len", None),
        )

        eval_logger.info(
            "Loading OLMES vLLM model=%s tokenizer=%s mode=%s batch_size=%s profile=%s%s",
            model_src,
            tokenizer_for_vllm,
            "speed" if self._speed_mode else "vanilla",
            self.batch_size_label,
            vllm_optimization_profile,
            f" merged_from={merged_from_adapter_dir}" if merged_from_adapter_dir else "",
        )
        self.model = LLM(
            **_vllm_kwargs(
                args,
                model_src,
                tokenizer_for_vllm,
                hf_overrides,
                lora_rank=lora_rank,
            )
        )
        if kwargs:
            eval_logger.warning("VLLM_Verbose ignored model kwargs: %s", sorted(kwargs))

    def max_length(self) -> int:
        return self._max_length

    def tok_encode(
        self,
        text: str,
        left_truncate_len: Optional[int] = None,
        add_special_tokens: Optional[bool] = None,
        **_: Any,
    ) -> List[int]:
        if add_special_tokens is None:
            add_special_tokens = False
        text_for_encoding = str(text)
        if self.add_bos_token:
            bos = getattr(self.tokenizer, "bos_token", None)
            if bos and not text_for_encoding.startswith(str(bos)):
                text_for_encoding = str(bos) + text_for_encoding
        encoded = self.tokenizer.encode(
            text_for_encoding,
            add_special_tokens=bool(add_special_tokens),
        )
        if left_truncate_len:
            encoded = encoded[-int(left_truncate_len) :]
        return [int(x) for x in encoded]

    def tok_decode(self, tokens: Iterable[int], skip_special_tokens: bool = True) -> str:
        if isinstance(tokens, int):
            token_list = [tokens]
        else:
            token_list = list(tokens)
        return self.tokenizer.decode(token_list, skip_special_tokens=skip_special_tokens)

    def unload_model(self):
        del self.model
        self.model = None
        gc.collect()

    def _sampling_kwargs(self, raw_kwargs: Optional[dict], stop_sequences: Optional[list[str]]) -> dict:
        kwargs = copy.deepcopy(raw_kwargs or {})
        max_tokens = kwargs.pop("max_gen_toks", None)
        if max_tokens is None:
            max_tokens = kwargs.pop("max_new_tokens", 128)
        stop = kwargs.pop("until", None)
        if stop is None:
            stop = kwargs.pop("stop_sequences", None)
        if stop is None:
            stop = stop_sequences
        if isinstance(stop, str):
            stop = [stop]
        kwargs.pop("truncate_context", None)
        kwargs.pop("min_acceptable_gen_toks", None)
        do_sample = _as_bool(kwargs.pop("do_sample", False))
        temperature = kwargs.pop("temperature", None)
        if not do_sample:
            temperature = 0.0
        elif temperature is None:
            temperature = 1.0
        out = {
            "max_tokens": max(1, int(max_tokens or 1)),
            "temperature": float(temperature),
            "skip_special_tokens": True,
            "include_stop_str_in_output": False,
        }
        if "num_return_sequences" in kwargs and "n" not in kwargs:
            kwargs["n"] = kwargs.pop("num_return_sequences")
        for key in ("top_p", "top_k", "seed", "min_tokens", "n"):
            if key in kwargs and kwargs[key] is not None:
                out[key] = kwargs.pop(key)
        if stop:
            out["stop"] = [str(x) for x in stop if str(x)]
        stop_token_ids = []
        if self.eot_token_id is not None:
            stop_token_ids.append(int(self.eot_token_id))
        for token_id in _atomic_special_stop_token_ids(self.tokenizer, stop or []):
            if token_id not in stop_token_ids:
                stop_token_ids.append(token_id)
        if stop_token_ids:
            out["stop_token_ids"] = stop_token_ids
        return out

    def _encode_raw_speed_prompt(self, context: str, *, left_truncate_len: Optional[int] = None):
        import torch

        from speed.speed_inference import SpeedEncoding

        prompt_ids = self.tok_encode(
            str(context),
            left_truncate_len=left_truncate_len,
        )
        if not prompt_ids:
            raise ValueError("raw SPEED prompt produced no tokens")

        # Raw generation prompts have no chat-template assistant header. The
        # last prompt token is still the generation seed whose hidden state
        # produces the first decoded token, so it must reach the upper layers.
        assistant_start = len(prompt_ids) - 1
        targets = set(self._speed_upper_targets)
        upper_mask = torch.zeros(len(prompt_ids), dtype=torch.bool)
        if "all" in targets or "user" in targets or "query" in targets:
            upper_mask[:assistant_start] = True
        if "bos" in targets and prompt_ids[0] == self.tokenizer.bos_token_id:
            upper_mask[0] = True
        upper_mask[assistant_start:] = True

        return SpeedEncoding(
            input_ids=torch.tensor(prompt_ids, dtype=torch.long),
            upper_target_mask=upper_mask,
            assistant_start=assistant_start,
            text=str(context),
            role_spans={
                "user": [(0, assistant_start)],
                "assistant": [(assistant_start, len(prompt_ids))],
            },
        )

    def _context_prompt(self, context: str, kwargs: dict[str, Any], sampling_kwargs: dict[str, Any]):
        from vllm import SamplingParams
        from speed.speed_inference import encode_speed_chat
        from speed.vllm_speed.inference import make_speed_sampling_params

        messages = kwargs.get("prompt_messages", getattr(kwargs, "prompt_messages", None))
        encoding = None
        if self._speed_mode:
            if messages is None:
                encoding = self._encode_raw_speed_prompt(context)
            else:
                encoding = encode_speed_chat(
                    self.tokenizer, messages, assistant_prefix=kwargs.get("assistant_prefix"),
                    speed_upper_targets=self._speed_upper_targets,
                )
            ids = encoding.input_ids.tolist()
        else:
            ids = self.tok_encode(str(context))

        requested = int(sampling_kwargs["max_tokens"])
        if _as_bool(kwargs.get("truncate_context", True)):
            prompt_budget = self._max_length - requested
        else:
            # OLMES preserves the full input and gives the continuation the
            # remaining context window (e.g. AlpacaEval asks for up to 8192).
            available = self._max_length - len(ids)
            if available <= 0:
                available = int(kwargs.get("min_acceptable_gen_toks", 0))
            if available <= 0:
                raise ValueError("The untruncated prompt leaves no space for generation")
            requested = min(requested, available)
            prompt_budget = self._max_length - requested
        if prompt_budget <= 0:
            raise ValueError("The requested continuation leaves no space for the prompt")

        prompt_ids = ids[-prompt_budget:]
        sampling_kwargs = {**sampling_kwargs, "max_tokens": requested}
        if encoding is None:
            params = SamplingParams(**sampling_kwargs)
        else:
            dropped = len(ids) - len(prompt_ids)
            if dropped:
                encoding.input_ids = encoding.input_ids[dropped:]
                encoding.upper_target_mask = encoding.upper_target_mask[dropped:]
                encoding.assistant_start = max(0, encoding.assistant_start - dropped)
            params = make_speed_sampling_params(
                encoding, lower_k=self._speed_layers, position_mode=self._position_mode,
                **sampling_kwargs,
            )
        return {"prompt_token_ids": prompt_ids}, params

    def _request_batches(self, requests: list, override_bs: Optional[int] = None):
        batch_size = self.batch_size if override_bs is None else max(1, int(override_bs))
        total = len(requests)
        if total == 0:
            return
        if batch_size >= total:
            yield 0, requests
            return
        for start in range(0, total, batch_size):
            yield start, requests[start : start + batch_size]

    def generate_until_verbose(
        self, requests: List[GenerateUntilRequest], disable_tqdm: bool = False
    ) -> List[dict]:
        results = []
        progress = tqdm(
            total=len(requests),
            disable=disable_tqdm,
            desc="Running vLLM generate_until requests",
            bar_format="{l_bar}{bar}{r_bar}\n",
        )
        try:
            for _start, batch in self._request_batches(requests):
                prompts = []
                sampling_params_list = []
                for request in batch:
                    raw_kwargs = copy.deepcopy(request.generation_kwargs or {})
                    sampling_kwargs = self._sampling_kwargs(raw_kwargs, request.stop_sequences)
                    prompt, sampling_params = self._context_prompt(
                        str(request.context),
                        raw_kwargs,
                        sampling_kwargs,
                    )
                    prompts.append(prompt)
                    sampling_params_list.append(sampling_params)
                outputs = self.model.generate(prompts, sampling_params_list, use_tqdm=False)
                if len(outputs) != len(batch):
                    raise RuntimeError(
                        f"vLLM returned {len(outputs)} outputs for {len(batch)} requests."
                    )
                for request, output in zip(batch, outputs):
                    completion = output.outputs[0]
                    text = completion.text or ""
                    if request.stop_sequences:
                        text = cut_at_stop_sequence(text, request.stop_sequences)
                    token_ids = list(getattr(completion, "token_ids", []) or [])
                    logprobs = getattr(completion, "logprobs", None)
                    sum_logits = 0.0
                    if logprobs:
                        for pos, tok in zip(logprobs, token_ids):
                            try:
                                sum_logits += _target_logprob(pos, int(tok))
                            except RuntimeError:
                                pass
                    results.append(
                        {
                            "continuation": text,
                            "sum_logits": float(sum_logits),
                            "num_tokens": len(token_ids),
                        }
                    )
                progress.update(len(batch))
        finally:
            progress.close()
        return results

    def generate_until(self, requests, disable_tqdm: bool = False) -> List[str]:
        converted = []
        for req in requests:
            if isinstance(req, GenerateUntilRequest):
                converted.append(req)
                continue
            args = getattr(req, "args", req)
            context = args[0] if len(args) >= 1 else ""
            request_kwargs = args[1] if len(args) >= 2 else {}
            generation_kwargs = copy.deepcopy(request_kwargs) if isinstance(request_kwargs, dict) else {}
            stop_sequences = generation_kwargs.get("until") or generation_kwargs.get("stop_sequences")
            if stop_sequences is None and not isinstance(request_kwargs, dict):
                stop_sequences = request_kwargs
            if isinstance(stop_sequences, str):
                stop_sequences = [stop_sequences]
            converted.append(
                GenerateUntilRequest(
                    context=context,
                    stop_sequences=list(stop_sequences or []),
                    generation_kwargs=generation_kwargs,
                )
            )
        return [
            str(result.get("continuation", ""))
            for result in self.generate_until_verbose(converted, disable_tqdm=disable_tqdm)
        ]

    def _encode_context_continuation(
        self,
        context: str,
        continuation: str,
        prompt_messages: Optional[list[dict]] = None,
        assistant_prefix: Optional[str] = None,
    ) -> tuple[list[int], list[int], Optional[list[bool]]]:
        if self._speed_mode and prompt_messages is not None:
            from speed.speed_inference import encode_speed_chat

            enc = encode_speed_chat(
                self.tokenizer,
                prompt_messages,
                assistant_prefix=assistant_prefix,
                speed_upper_targets=self._speed_upper_targets,
            )
            context_ids = [int(x) for x in enc.input_ids.detach().cpu().tolist()]
            context_text = enc.text
            upper_mask = [bool(x) for x in enc.upper_target_mask.detach().cpu().tolist()]
        else:
            context_ids = self.tok_encode(context)
            context_text = context
            upper_mask = None

        full_ids = self.tok_encode(context_text + continuation)
        if full_ids[: len(context_ids)] == context_ids:
            continuation_ids = full_ids[len(context_ids) :]
        else:
            continuation_ids = self.tokenizer.encode(continuation, add_special_tokens=False)
            full_ids = context_ids + continuation_ids
        if self._speed_mode:
            if upper_mask is None:
                upper_mask = [False] * len(context_ids)
                if context_ids:
                    upper_mask[-1] = True
                    if "bos" in self._speed_upper_targets and context_ids[0] == self.tokenizer.bos_token_id:
                        upper_mask[0] = True
            upper_mask = list(upper_mask)
            upper_mask.extend([True] * len(continuation_ids))
        return full_ids, continuation_ids, upper_mask

    def loglikelihood_verbose(
        self,
        requests: List[LoglikelihoodRequest],
        override_bs: Optional[int] = None,
        disable_tqdm: bool = False,
    ) -> List[dict]:
        from vllm import SamplingParams
        from speed.vllm_speed.inference import make_speed_sampling_params
        from speed.speed_inference import SpeedEncoding
        import torch

        results: list[Optional[dict]] = [None] * len(requests)
        progress = tqdm(
            total=len(requests),
            disable=disable_tqdm,
            desc="Running vLLM loglikelihood requests",
            bar_format="{l_bar}{bar}{r_bar}\n",
        )
        try:
            for start_idx, batch in self._request_batches(requests, override_bs=override_bs):
                prompts = []
                sampling_params_list = []
                metadata = []
                for offset, request in enumerate(batch):
                    result_idx = start_idx + offset
                    prompt_messages = getattr(request, "prompt_messages", None)
                    assistant_prefix = getattr(request, "assistant_prefix", None)
                    full_ids, continuation_ids, upper_mask = self._encode_context_continuation(
                        str(request.context),
                        str(request.continuation),
                        prompt_messages=prompt_messages,
                        assistant_prefix=assistant_prefix,
                    )
                    if not continuation_ids:
                        results[result_idx] = {
                            "sum_logits": 0.0,
                            "num_tokens": 0,
                            "num_tokens_all": len(full_ids),
                            "is_greedy": True,
                        }
                        continue
                    if len(full_ids) > self._max_length:
                        overflow = len(full_ids) - self._max_length
                        full_ids = full_ids[overflow:]
                        if upper_mask is not None:
                            upper_mask = upper_mask[overflow:]
                    score_start = len(full_ids) - len(continuation_ids)
                    if score_start <= 0:
                        raise RuntimeError(
                            "vLLM loglikelihood request has no context token before continuation."
                        )

                    target_token_ids = sorted(set(int(x) for x in continuation_ids))
                    sampling_kwargs = {
                        "max_tokens": 1,
                        "temperature": 0.0,
                        "prompt_logprobs": 1,
                        "skip_special_tokens": True,
                    }
                    if len(target_token_ids) <= 128:
                        sampling_kwargs["logprob_token_ids"] = target_token_ids
                    else:
                        sampling_kwargs["prompt_logprobs"] = -1
                    if self._speed_mode:
                        score_upper_mask = list(upper_mask or ([False] * len(full_ids)))
                        if len(score_upper_mask) != len(full_ids):
                            raise RuntimeError(
                                "SPEED upper_target_mask length does not match prompt length."
                            )
                        score_upper_mask[score_start - 1 :] = [True] * (
                            len(score_upper_mask) - score_start + 1
                        )
                        score_upper_mask_tensor = torch.tensor(
                            score_upper_mask,
                            dtype=torch.bool,
                        )
                        encoding = SpeedEncoding(
                            input_ids=torch.tensor(full_ids, dtype=torch.long),
                            upper_target_mask=score_upper_mask_tensor,
                            assistant_start=score_start - 1,
                            text="",
                            role_spans={},
                        )
                        sampling_params = make_speed_sampling_params(
                            encoding,
                            lower_k=self._speed_layers,
                            position_mode=self._position_mode,
                            **sampling_kwargs,
                        )
                    else:
                        sampling_params = SamplingParams(**sampling_kwargs)
                    prompt_ids = full_ids
                    prompts.append({"prompt_token_ids": prompt_ids})
                    sampling_params_list.append(sampling_params)
                    metadata.append(
                        (
                            result_idx,
                            continuation_ids,
                            score_start,
                            len(full_ids),
                        )
                    )

                if prompts:
                    outputs = self.model.generate(prompts, sampling_params_list, use_tqdm=False)
                    if len(outputs) != len(prompts):
                        raise RuntimeError(
                            f"vLLM returned {len(outputs)} outputs for {len(prompts)} requests."
                        )
                    for output, metadata_row in zip(outputs, metadata):
                        (
                            result_idx,
                            continuation_ids,
                            score_start,
                            num_tokens_all,
                        ) = metadata_row
                        prompt_logprobs = output.prompt_logprobs
                        if prompt_logprobs is None:
                            raise RuntimeError("vLLM did not return prompt_logprobs for loglikelihood.")
                        logits = []
                        is_greedy = True
                        for offset, token_id in enumerate(continuation_ids):
                            pos_logprobs = prompt_logprobs[score_start + offset]
                            logits.append(_target_logprob(pos_logprobs, int(token_id)))
                            if pos_logprobs:
                                greedy_id = max(
                                    pos_logprobs.items(),
                                    key=lambda item: float(getattr(item[1], "logprob", item[1])),
                                )[0]
                                is_greedy = is_greedy and int(greedy_id) == int(token_id)
                        results[result_idx] = {
                            "sum_logits": float(sum(logits)),
                            "num_tokens": len(continuation_ids),
                            "num_tokens_all": num_tokens_all,
                            "is_greedy": bool(is_greedy),
                        }
                progress.update(len(batch))
        finally:
            progress.close()
        missing = [idx for idx, result in enumerate(results) if result is None]
        if missing:
            raise RuntimeError(f"vLLM loglikelihood did not produce results for indices {missing[:5]}.")
        return [result for result in results if result is not None]

    def loglikelihood(self, requests, disable_tqdm: bool = False) -> List[tuple[float, bool]]:
        converted = []
        for req in requests:
            if isinstance(req, LoglikelihoodRequest):
                converted.append(req)
                continue
            args = getattr(req, "args", req)
            converted.append(
                LoglikelihoodRequest(
                    context=args[0] if len(args) >= 1 else "",
                    continuation=args[1] if len(args) >= 2 else "",
                )
            )
        return [
            (float(result.get("sum_logits", 0.0)), bool(result.get("is_greedy", False)))
            for result in self.loglikelihood_verbose(converted, disable_tqdm=disable_tqdm)
        ]

    def loglikelihood_rolling_verbose(
        self,
        requests: List[LoglikelihoodRollingRequest],
        disable_tqdm: bool = False,
        verbose_token_logits: bool = False,
    ) -> List[dict]:
        raise NotImplementedError("loglikelihood_rolling_verbose is not implemented for OLMES vLLM.")

    def loglikelihood_rolling(self, requests, disable_tqdm: bool = False) -> List[tuple[float]]:
        del requests, disable_tqdm
        raise NotImplementedError("loglikelihood_rolling is not implemented for OLMES vLLM.")

    def generate_until_and_loglikelihood_verbose(
        self,
        instances: list,
        requests: List[GenerateUntilAndLoglikelihoodRequest],
    ) -> List[dict]:
        generate_requests = [
            GenerateUntilRequest(
                context=req.context,
                stop_sequences=req.stop_sequences,
                generation_kwargs=req.generation_kwargs,
            )
            for req in requests
        ]
        loglikelihood_requests = []
        for req in requests:
            ll_req = LoglikelihoodRequest(
                context=req.perplexity_context,
                continuation=req.continuation,
            )
            for attr in ("prompt_messages", "prompt_add_generation_prompt", "assistant_prefix"):
                if hasattr(req, attr):
                    setattr(ll_req, attr, getattr(req, attr))
            loglikelihood_requests.append(ll_req)
        generated = self.generate_until_verbose(generate_requests)
        scored = self.loglikelihood_verbose(loglikelihood_requests)
        results = []
        for instance, gen_res, score_res in zip(instances, generated, scored):
            result = instance.to_dict()
            result["model_resps_loglikelihood"] = score_res
            result["model_resps_generate"] = gen_res
            result["model_resps"] = {
                "continuation": gen_res["continuation"],
                "sum_logits": score_res["sum_logits"],
                "num_tokens": score_res["num_tokens"],
                "num_tokens_all": score_res["num_tokens_all"],
            }
            results.append(result)
        return results
