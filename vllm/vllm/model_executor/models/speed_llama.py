# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SPEED-enabled LLaMA model for the vLLM v1 engine."""

from __future__ import annotations

from itertools import islice

import torch

from vllm.distributed import get_pp_group
from vllm.model_executor.layers.attention import Attention
from vllm.sequence import IntermediateTensors
from vllm.v1.speed import SpeedBatchMetadata, speed_lower_k_from_config

from .llama import (
    LlamaAttention,
    LlamaDecoderLayer,
    LlamaForCausalLM,
    LlamaModel,
)
from .utils import (
    extract_layer_index,
)


def _get_speed_lower_k(config) -> int:
    return speed_lower_k_from_config(config)


class SpeedLlamaAttention(LlamaAttention):
    def __init__(self, *args, **kwargs) -> None:
        prefix = kwargs.get("prefix", "")
        config = kwargs.get("config")
        super().__init__(*args, **kwargs)

        lower_k = _get_speed_lower_k(config)
        if lower_k <= 0:
            raise ValueError(
                "SpeedLlamaForCausalLM requires speed_lower_layers/lower_k "
                "in hf_overrides, model config, or environment"
            )
        layer_idx = extract_layer_index(prefix)
        if layer_idx >= lower_k and isinstance(self.attn, Attention):
            self.attn._speed_upper_kv = True


class SpeedLlamaDecoderLayer(LlamaDecoderLayer):
    def __init__(self, *args, **kwargs) -> None:
        kwargs["attn_layer_type"] = SpeedLlamaAttention
        super().__init__(*args, **kwargs)


class SpeedLlamaModel(LlamaModel):
    def __init__(self, *, vllm_config, prefix: str = ""):
        config = vllm_config.model_config.hf_config
        speed_lower_k = _get_speed_lower_k(config)
        if speed_lower_k <= 0:
            raise ValueError(
                "SpeedLlamaForCausalLM requires speed_lower_layers/lower_k "
                "in hf_overrides, model config, or environment"
            )
        if speed_lower_k > config.num_hidden_layers:
            raise ValueError(
                "SpeedLlamaForCausalLM requires speed_lower_layers/lower_k "
                "to be at most num_hidden_layers"
            )
        if get_pp_group().world_size > 1:
            raise ValueError("vLLM SPEED prototype currently supports PP size 1 only")

        super().__init__(
            vllm_config=vllm_config,
            prefix=prefix,
            layer_type=SpeedLlamaDecoderLayer,
        )
        self.speed_lower_k = speed_lower_k

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None,
        inputs_embeds: torch.Tensor | None = None,
        speed_metadata: SpeedBatchMetadata | None = None,
        speed_return_upper_hidden_only: bool = False,
        **extra_layer_kwargs,
    ) -> torch.Tensor | IntermediateTensors | tuple[torch.Tensor, list[torch.Tensor]]:
        if speed_metadata is None:
            return super().forward(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
                **extra_layer_kwargs,
            )

        if not get_pp_group().is_first_rank or not get_pp_group().is_last_rank:
            raise ValueError("vLLM SPEED prototype currently supports PP size 1 only")

        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            hidden_states = self.embed_input_ids(input_ids)
        residual = None

        lower_k = min(max(int(self.speed_lower_k), 0), len(self.layers))
        for layer in islice(self.layers, 0, lower_k):
            hidden_states, residual = layer(
                positions, hidden_states, residual, **extra_layer_kwargs
            )

        if lower_k >= len(self.layers):
            hidden_states, _ = self.norm(hidden_states, residual)
            return hidden_states

        upper_indices = speed_metadata.upper_token_indices
        if upper_indices.numel() == 0:
            return hidden_states.new_zeros(hidden_states.shape)

        if speed_metadata.num_model_tokens != hidden_states.shape[0]:
            raise ValueError(
                "SPEED metadata token count does not match model batch: "
                f"{speed_metadata.num_model_tokens} != {hidden_states.shape[0]}"
            )

        all_tokens_selected = speed_metadata.selects_all_model_tokens(
            hidden_states.shape[0]
        )
        if all_tokens_selected:
            upper_positions = speed_metadata.upper_positions
            upper_hidden = hidden_states
            upper_residual = residual
        else:
            upper_positions = speed_metadata.upper_positions
            upper_hidden = hidden_states.index_select(0, upper_indices)
            upper_residual = (
                None if residual is None else residual.index_select(0, upper_indices)
            )

        for layer in islice(self.layers, lower_k, len(self.layers)):
            upper_hidden, upper_residual = layer(
                upper_positions, upper_hidden, upper_residual, **extra_layer_kwargs
            )

        upper_hidden, _ = self.norm(upper_hidden, upper_residual)
        if all_tokens_selected or speed_return_upper_hidden_only:
            return upper_hidden

        output = hidden_states.new_zeros(hidden_states.shape)
        output.index_copy_(0, upper_indices, upper_hidden)
        return output


class SpeedLlamaForCausalLM(LlamaForCausalLM):
    def _init_model(self, vllm_config, prefix: str = "", layer_type=None):
        return SpeedLlamaModel(vllm_config=vllm_config, prefix=prefix)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        speed_metadata: SpeedBatchMetadata | None = None,
        speed_return_upper_hidden_only: bool = False,
        **model_kwargs,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            speed_metadata=speed_metadata,
            speed_return_upper_hidden_only=speed_return_upper_hidden_only,
            **model_kwargs,
        )


__all__ = [
    "SpeedBatchMetadata",
    "SpeedLlamaForCausalLM",
]
