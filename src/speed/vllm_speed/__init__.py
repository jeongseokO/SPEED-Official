"""SPEED helpers for the patched vLLM engine."""

from .inference import (
    build_vllm_speed_batch,
    make_speed_hf_overrides,
    make_speed_sampling_params,
    make_vllm_hf_overrides,
    prepare_vllm_tokenizer_and_hf_overrides,
    prepare_vllm_speed_tokenizer_and_hf_overrides,
    register_vllm_speed_models,
    vllm_speed_generate,
)

__all__ = [
    "build_vllm_speed_batch",
    "make_speed_hf_overrides",
    "make_speed_sampling_params",
    "make_vllm_hf_overrides",
    "prepare_vllm_tokenizer_and_hf_overrides",
    "prepare_vllm_speed_tokenizer_and_hf_overrides",
    "register_vllm_speed_models",
    "vllm_speed_generate",
]
