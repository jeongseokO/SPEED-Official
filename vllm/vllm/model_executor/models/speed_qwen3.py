# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""SPEED-enabled Qwen3 model for the vLLM v1 engine."""

from __future__ import annotations

from itertools import islice

import torch

from vllm.config import CacheConfig
from vllm.distributed import get_pp_group
from vllm.model_executor.layers.attention import Attention
from vllm.model_executor.layers.layernorm import RMSNorm
from vllm.model_executor.layers.logits_processor import LogitsProcessor
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.model_executor.layers.vocab_parallel_embedding import ParallelLMHead
from vllm.sequence import IntermediateTensors
from vllm.transformers_utils.config import set_default_rope_theta
from vllm.v1.attention.backend import AttentionType
from vllm.v1.speed import SpeedBatchMetadata, speed_lower_k_from_config

from .qwen2 import Qwen2Model
from .qwen3 import Qwen3Attention, Qwen3ForCausalLM, Qwen3MLP
from .utils import AutoWeightsLoader, PPMissingLayer, extract_layer_index, maybe_prefix


def _get_speed_lower_k(config) -> int:
    return speed_lower_k_from_config(config)


class SpeedQwen3Attention(Qwen3Attention):
    def __init__(self, *args, **kwargs) -> None:
        speed_lower_k = int(kwargs.pop("speed_lower_k", 0) or 0)
        prefix = kwargs.get("prefix", "")
        super().__init__(*args, **kwargs)

        if speed_lower_k <= 0:
            raise ValueError(
                "SpeedQwen3ForCausalLM requires speed_lower_layers/lower_k "
                "in hf_overrides, model config, or environment"
            )
        layer_idx = extract_layer_index(prefix)
        if layer_idx >= speed_lower_k and isinstance(self.attn, Attention):
            self.attn._speed_upper_kv = True


class SpeedQwen3DecoderLayer(torch.nn.Module):
    def __init__(
        self,
        config,
        cache_config: CacheConfig | None = None,
        quant_config: QuantizationConfig | None = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.hidden_size = config.hidden_size
        set_default_rope_theta(config, default_theta=1000000)
        dual_chunk_attention_config = getattr(
            config, "dual_chunk_attention_config", None
        )
        attn_type = (
            AttentionType.DECODER
            if getattr(config, "is_causal", True)
            else AttentionType.ENCODER_ONLY
        )
        speed_lower_k = _get_speed_lower_k(config)

        self.self_attn = SpeedQwen3Attention(
            hidden_size=self.hidden_size,
            num_heads=config.num_attention_heads,
            max_position=config.max_position_embeddings,
            num_kv_heads=config.num_key_value_heads,
            rms_norm_eps=config.rms_norm_eps,
            qkv_bias=getattr(config, "attention_bias", False),
            head_dim=getattr(config, "head_dim", None),
            cache_config=cache_config,
            quant_config=quant_config,
            rope_parameters=config.rope_parameters,
            prefix=f"{prefix}.self_attn",
            attn_type=attn_type,
            dual_chunk_attention_config=dual_chunk_attention_config,
            speed_lower_k=speed_lower_k,
        )
        self.mlp = Qwen3MLP(
            hidden_size=self.hidden_size,
            intermediate_size=config.intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=f"{prefix}.mlp",
        )
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(
            config.hidden_size, eps=config.rms_norm_eps
        )

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        residual: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            hidden_states = self.input_layernorm(hidden_states)
        else:
            hidden_states, residual = self.input_layernorm(hidden_states, residual)
        hidden_states = self.self_attn(
            positions=positions,
            hidden_states=hidden_states,
        )

        hidden_states, residual = self.post_attention_layernorm(hidden_states, residual)
        hidden_states = self.mlp(hidden_states)
        return hidden_states, residual


class SpeedQwen3Model(Qwen2Model):
    def __init__(self, *, vllm_config, prefix: str = ""):
        config = vllm_config.model_config.hf_config.get_text_config()
        speed_lower_k = _get_speed_lower_k(config)
        if speed_lower_k <= 0:
            raise ValueError(
                "SpeedQwen3ForCausalLM requires speed_lower_layers/lower_k "
                "in hf_overrides, model config, or environment"
            )
        if speed_lower_k >= config.num_hidden_layers:
            raise ValueError(
                "SpeedQwen3ForCausalLM requires speed_lower_layers/lower_k "
                "to be smaller than num_hidden_layers"
            )
        if get_pp_group().world_size > 1:
            raise ValueError("vLLM SPEED prototype currently supports PP size 1 only")

        super().__init__(
            vllm_config=vllm_config,
            prefix=prefix,
            decoder_layer_type=SpeedQwen3DecoderLayer,
        )
        self.speed_lower_k = speed_lower_k

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        speed_metadata: SpeedBatchMetadata | None = None,
        speed_return_upper_hidden_only: bool = False,
    ) -> torch.Tensor | IntermediateTensors:
        if speed_metadata is None:
            return super().forward(
                input_ids,
                positions,
                intermediate_tensors,
                inputs_embeds,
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
            hidden_states, residual = layer(positions, hidden_states, residual)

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
                upper_positions, upper_hidden, upper_residual
            )

        upper_hidden, _ = self.norm(upper_hidden, upper_residual)
        if all_tokens_selected or speed_return_upper_hidden_only:
            return upper_hidden

        output = hidden_states.new_zeros(hidden_states.shape)
        output.index_copy_(0, upper_indices, upper_hidden)
        return output


class SpeedQwen3ForCausalLM(Qwen3ForCausalLM):
    def __init__(self, *, vllm_config, prefix: str = ""):
        torch.nn.Module.__init__(self)
        config = vllm_config.model_config.hf_config
        quant_config = vllm_config.quant_config

        self.config = config
        self.vllm_config = vllm_config
        self.quant_config = quant_config
        self.model = SpeedQwen3Model(
            vllm_config=vllm_config, prefix=maybe_prefix(prefix, "model")
        )

        if get_pp_group().is_last_rank:
            if config.tie_word_embeddings:
                self.lm_head = self.model.embed_tokens
            else:
                self.lm_head = ParallelLMHead(
                    config.vocab_size,
                    config.hidden_size,
                    quant_config=quant_config,
                    prefix=maybe_prefix(prefix, "lm_head"),
                )
        else:
            self.lm_head = PPMissingLayer()

        self.logits_processor = LogitsProcessor(config.vocab_size)
        self.make_empty_intermediate_tensors = (
            self.model.make_empty_intermediate_tensors
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: IntermediateTensors | None = None,
        inputs_embeds: torch.Tensor | None = None,
        speed_metadata: SpeedBatchMetadata | None = None,
        speed_return_upper_hidden_only: bool = False,
    ) -> torch.Tensor | IntermediateTensors:
        return self.model(
            input_ids,
            positions,
            intermediate_tensors,
            inputs_embeds,
            speed_metadata=speed_metadata,
            speed_return_upper_hidden_only=speed_return_upper_hidden_only,
        )

    def load_weights(self, weights) -> set[str]:
        loader = AutoWeightsLoader(
            self,
            skip_prefixes=(["lm_head."] if self.config.tie_word_embeddings else None),
        )
        return loader.load_weights(weights)


__all__ = [
    "SpeedBatchMetadata",
    "SpeedQwen3ForCausalLM",
]
