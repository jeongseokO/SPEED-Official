# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SPEED request metadata helpers for the v1 engine.

This module intentionally keeps the public integration narrow. A request opts
into SPEED by passing a small dict through ``SamplingParams.extra_args``:

    {"speed": {"lower_k": 24, "upper_target_mask": [...]}}

The mask is over the original prompt positions. Prompt positions with a false
mask are computed by lower layers only; upper layers store the selected states in compact KV slots. The paper
uses original sequence positions for RoPE (position_mode="share").
"""

from __future__ import annotations

import os
from bisect import bisect_left
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch

if TYPE_CHECKING:
    from vllm.sampling_params import SamplingParams
    from vllm.v1.kv_cache_interface import KVCacheSpec
    from vllm.v1.request import Request


SPEED_EXTRA_ARGS_KEY = "speed"
SPEED_LOWER_K_CONFIG_KEYS = (
    "speed_lower_k",
    "speed_lower_layers",
    "prefill_lower_layers",
    "lower_k",
)
SPEED_LOWER_K_ENV_KEYS = (
    "VLLM_SPEED_LOWER_K",
    "SPEED_LOWER_LAYERS",
    "LOWER_LAYERS",
)
SPEED_VLLM_WARMUP_TOKENS_ENV = "SPEED_VLLM_WARMUP_TOKENS"


def speed_runtime_warmup_tokens(max_num_tokens: int, default: int = 1024) -> int:
    max_num_tokens = int(max_num_tokens)
    if max_num_tokens <= 0:
        return 0

    raw_value = os.environ.get(SPEED_VLLM_WARMUP_TOKENS_ENV)
    if raw_value:
        try:
            requested = int(raw_value)
        except ValueError:
            requested = int(default)
    else:
        requested = int(default)

    requested = max(2, requested)
    return min(max_num_tokens, requested)


def speed_lower_k_from_config(config: Any) -> int:
    for name in SPEED_LOWER_K_CONFIG_KEYS:
        value = getattr(config, name, None)
        if value is not None:
            return int(value)
    for name in SPEED_LOWER_K_ENV_KEYS:
        value = os.environ.get(name)
        if value:
            return int(value)
    return 0


@dataclass(frozen=True)
class SpeedRequestMetadata:
    lower_k: int
    upper_target_mask: tuple[bool, ...]
    upper_target_indices: tuple[int, ...]
    upper_prefix_counts: tuple[int, ...]
    position_mode: str = "compact"

    @classmethod
    def from_sampling_params(
        cls,
        sampling_params: "SamplingParams | None",
        prompt_len: int,
    ) -> "SpeedRequestMetadata | None":
        if sampling_params is None or sampling_params.extra_args is None:
            return None

        raw_args: dict[str, Any] = sampling_params.extra_args
        raw_speed = raw_args.get(SPEED_EXTRA_ARGS_KEY)
        if raw_speed is None:
            raw_speed = {
                key.removeprefix("speed_"): value
                for key, value in raw_args.items()
                if key.startswith("speed_")
            }
        if not raw_speed:
            return None
        if not isinstance(raw_speed, dict):
            raise ValueError("SamplingParams.extra_args['speed'] must be a dict")
        if raw_speed.get("enabled", True) is False:
            return None

        position_mode = str(raw_speed.get("position_mode", "compact")).lower()
        if position_mode not in {"share", "compact"}:
            raise ValueError("SPEED position_mode must be share or compact")

        lower_k = int(raw_speed.get("lower_k", raw_speed.get("lower_layers", 0)) or 0)
        if lower_k <= 0:
            raise ValueError("vLLM SPEED requires speed.lower_k > 0")

        mask = _parse_upper_target_mask(raw_speed, prompt_len)
        if prompt_len > 0 and not mask[-1]:
            raise ValueError(
                "vLLM SPEED requires the final prompt token to be an upper "
                "target so generation logits are produced from upper layers"
            )

        counts = [0]
        total = 0
        for keep in mask:
            if keep:
                total += 1
            counts.append(total)
        return cls(
            lower_k=lower_k,
            upper_target_mask=mask,
            upper_target_indices=tuple(i for i, keep in enumerate(mask) if keep),
            upper_prefix_counts=tuple(counts),
            position_mode=position_mode,
        )

    @property
    def upper_prompt_len(self) -> int:
        return self.upper_prefix_counts[-1]

    def rope_position(self, full_position: int, cache_position: int) -> int:
        """Select the RoPE index independently of the physical KV slot."""
        return full_position if self.position_mode == "share" else cache_position

    def compact_len_for_num_tokens(self, num_tokens: int) -> int:
        prompt_len = len(self.upper_target_mask)
        prompt_tokens = min(max(int(num_tokens), 0), prompt_len)
        generated_tokens = max(0, int(num_tokens) - prompt_len)
        return self.upper_prefix_counts[prompt_tokens] + generated_tokens

    def compact_position_for_full_position(self, position: int) -> int | None:
        prompt_len = len(self.upper_target_mask)
        position = int(position)
        if position < prompt_len:
            if not self.upper_target_mask[position]:
                return None
            return self.upper_prefix_counts[position]
        return self.upper_prompt_len + (position - prompt_len)

    def selected_range(
        self,
        start_pos: int,
        num_tokens: int,
    ) -> tuple[tuple[int, ...], tuple[int, ...]]:
        """Return local offsets and compact positions selected for upper layers.

        Prefill chunks can contain thousands of lower-only prompt tokens while
        SPEED keeps only a handful of upper prompt anchors. Iterating over only
        the selected prompt anchors avoids a Python loop over every scheduled
        token on the critical prefill path.
        """

        start = int(start_pos)
        end = start + max(0, int(num_tokens))
        prompt_len = len(self.upper_target_mask)
        if end <= start:
            return (), ()

        local_offsets: list[int] = []
        compact_positions: list[int] = []

        prompt_end = min(end, prompt_len)
        if start < prompt_end:
            lo = bisect_left(self.upper_target_indices, start)
            hi = bisect_left(self.upper_target_indices, prompt_end)
            for full_pos in self.upper_target_indices[lo:hi]:
                local_offsets.append(full_pos - start)
                compact_positions.append(self.upper_prefix_counts[full_pos])

        if end > prompt_len:
            decode_start = max(start, prompt_len)
            for full_pos in range(decode_start, end):
                local_offsets.append(full_pos - start)
                compact_positions.append(
                    self.upper_prompt_len + (full_pos - prompt_len)
                )

        return tuple(local_offsets), tuple(compact_positions)


def _parse_upper_target_mask(
    raw_speed: dict[str, Any],
    prompt_len: int,
) -> tuple[bool, ...]:
    raw_mask = raw_speed.get("upper_target_mask")
    if raw_mask is not None:
        mask = tuple(bool(x) for x in raw_mask)
    else:
        raw_indices = raw_speed.get("upper_token_indices")
        if raw_indices is None:
            raise ValueError(
                "vLLM SPEED requires speed.upper_target_mask or "
                "speed.upper_token_indices"
            )
        mask_list = [False] * prompt_len
        for idx in raw_indices:
            i = int(idx)
            if i < 0 or i >= prompt_len:
                raise ValueError(
                    f"SPEED upper token index {i} is outside prompt length "
                    f"{prompt_len}"
                )
            mask_list[i] = True
        mask = tuple(mask_list)

    if len(mask) != prompt_len:
        raise ValueError(
            "SPEED upper_target_mask length must match prompt length: "
            f"{len(mask)} != {prompt_len}"
        )
    if prompt_len > 0 and not any(mask):
        raise ValueError("SPEED upper_target_mask must keep at least one prompt token")
    return mask


def is_speed_upper_kv_cache_spec(kv_cache_spec: "KVCacheSpec") -> bool:
    from vllm.v1.kv_cache_interface import SpeedUpperFullAttentionSpec

    return isinstance(kv_cache_spec, SpeedUpperFullAttentionSpec)


def speed_num_tokens_for_kv_group(
    request: "Request",
    kv_cache_spec: "KVCacheSpec",
    full_num_tokens: int,
) -> int:
    speed = getattr(request, "speed_metadata", None)
    if speed is not None and is_speed_upper_kv_cache_spec(kv_cache_spec):
        return speed.compact_len_for_num_tokens(full_num_tokens)
    return full_num_tokens


class SpeedBatchMetadata:
    def __init__(
        self,
        *,
        upper_token_indices: torch.Tensor,
        upper_req_indices: torch.Tensor,
        upper_query_start_loc: torch.Tensor,
        upper_query_start_loc_cpu: torch.Tensor,
        upper_seq_lens: torch.Tensor,
        upper_seq_lens_cpu: torch.Tensor,
        upper_num_computed_tokens_cpu: torch.Tensor,
        upper_num_prompt_tokens_cpu: torch.Tensor,
        upper_positions: torch.Tensor,
        upper_max_query_len: int,
        upper_max_seq_len: int,
        num_model_tokens: int,
        all_model_tokens_selected: bool | None = None,
        num_actual_upper_tokens: int | None = None,
        upper_sample_indices: torch.Tensor | None = None,
        can_return_upper_hidden_only: bool = False,
        cudagraph_safe: bool = False,
        upper_block_table_contiguous: bool = False,
    ) -> None:
        self.upper_token_indices = upper_token_indices
        self.upper_req_indices = upper_req_indices
        self.upper_query_start_loc = upper_query_start_loc
        self.upper_query_start_loc_cpu = upper_query_start_loc_cpu
        self.upper_seq_lens = upper_seq_lens
        self.upper_seq_lens_cpu = upper_seq_lens_cpu
        self.upper_num_computed_tokens_cpu = upper_num_computed_tokens_cpu
        self.upper_num_prompt_tokens_cpu = upper_num_prompt_tokens_cpu
        self.upper_positions = upper_positions
        self.upper_max_query_len = upper_max_query_len
        self.upper_max_seq_len = upper_max_seq_len
        self.num_model_tokens = int(num_model_tokens)
        self.num_actual_upper_tokens = (
            self.num_upper_tokens
            if num_actual_upper_tokens is None
            else int(num_actual_upper_tokens)
        )
        self.upper_sample_indices = upper_sample_indices
        self.can_return_upper_hidden_only = bool(can_return_upper_hidden_only)
        self.cudagraph_safe = bool(cudagraph_safe)
        self.upper_block_table_contiguous = bool(upper_block_table_contiguous)
        self.all_model_tokens_selected = (
            self.num_upper_tokens == self.num_model_tokens
            if all_model_tokens_selected is None
            else bool(all_model_tokens_selected)
        )

    @property
    def num_upper_tokens(self) -> int:
        return int(self.upper_token_indices.numel())

    @property
    def num_upper_reqs(self) -> int:
        return int(self.upper_req_indices.numel())

    def selects_all_model_tokens(self, num_model_tokens: int) -> bool:
        return (
            self.all_model_tokens_selected
            and self.num_model_tokens == int(num_model_tokens)
        )
