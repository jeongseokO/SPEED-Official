# coding=utf-8
"""Shared SPEED decoder mixins for Llama-like HF model implementations."""

from __future__ import annotations

import importlib.util
import inspect
import os
import sys
from pathlib import Path
from typing import Optional, Union

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint as _activation_checkpoint

import transformers
from transformers.cache_utils import Cache
from transformers.masking_utils import create_causal_mask
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast

_SPEED_MODELING_DIR = Path(__file__).resolve().parent
for _path in (_SPEED_MODELING_DIR, _SPEED_MODELING_DIR.parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from speed_modeling_common import (  # noqa: E402
    arange_from,
    layer_past_len,
    new_prefill_cache,
    normalize_lower_upper_position,
    normalize_speed_mode,
    safe_dynamic_cache,
)


def load_official_modeling(model_dir: str, filename: str):
    base_path = Path(transformers.__file__).resolve().parent / "models" / model_dir / filename
    if base_path.resolve() == Path(__file__).resolve():
        raise RuntimeError("SPEED modeling cannot use itself as the official base")
    module_name = f"transformers.models.{model_dir}._speed_official_{filename[:-3]}"
    cached = sys.modules.get(module_name)
    if cached is not None:
        return cached
    spec = importlib.util.spec_from_file_location(module_name, str(base_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"failed to load official modeling from {base_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _attn_impl(config) -> str:
    return str(getattr(config, "_attn_implementation", "eager") or "eager")


def _implicit_causal_ok(config) -> bool:
    return _attn_impl(config) in {"sdpa", "flash_attention_2", "flash_attention_3", "flex_attention"}


def _full_prefix_mask(batch: int, prefix_len: int, total_len: int, device, dtype) -> torch.Tensor:
    visible = torch.tril(torch.ones((total_len, total_len), device=device, dtype=torch.bool))
    prefix_len = max(0, min(int(prefix_len), int(total_len)))
    if prefix_len > 0:
        visible[:prefix_len, :prefix_len] = True
    mask = torch.zeros((batch, 1, total_len, total_len), device=device, dtype=dtype)
    return mask.masked_fill(~visible.view(1, 1, total_len, total_len), torch.finfo(dtype).min)


def _local_causal_mask(batch: int, query_len: int, past_len: int, device, dtype) -> torch.Tensor:
    total = int(past_len) + int(query_len)
    visible = torch.ones((query_len, total), device=device, dtype=torch.bool)
    if query_len > 1:
        local = torch.tril(torch.ones((query_len, query_len), device=device, dtype=torch.bool))
        visible[:, past_len:] = local
    mask = torch.zeros((batch, 1, query_len, total), device=device, dtype=dtype)
    return mask.masked_fill(~visible.view(1, 1, query_len, total), torch.finfo(dtype).min)


def _ones_mask(token_ids: torch.Tensor, attention_mask: Optional[torch.Tensor]) -> torch.LongTensor:
    if attention_mask is None:
        return torch.ones_like(token_ids, dtype=torch.long, device=token_ids.device)
    return attention_mask.to(device=token_ids.device, dtype=torch.long)


def _mask_all_ones(mask: Optional[torch.Tensor]) -> bool:
    return mask is None or bool(torch.all(mask != 0).item())


def _position_ids_from_mask(mask: torch.LongTensor) -> torch.LongTensor:
    return mask.to(dtype=torch.long).cumsum(dim=1).sub_(1).masked_fill_(mask == 0, 0)


def _compact_position_ids_from_mask(mask: torch.Tensor) -> torch.LongTensor:
    return _position_ids_from_mask(mask.to(dtype=torch.long))


SPEED_UPPER_TARGET_ORDER = ("bos", "system", "user", "assistant")


def _normalize_speed_upper_targets(speed_upper_targets) -> tuple[str, ...]:
    if speed_upper_targets is None:
        raw_items = ["bos", "assistant"]
    elif isinstance(speed_upper_targets, str):
        normalized = speed_upper_targets.replace(";", ",").replace("|", ",").replace("+", ",").replace(" ", ",")
        raw_items = normalized.split(",")
    else:
        raw_items = list(speed_upper_targets)

    selected: set[str] = set()
    for raw in raw_items:
        key = str(raw or "").strip().lower()
        if key in {"", "none", "off"}:
            continue
        if key == "all":
            selected.update(SPEED_UPPER_TARGET_ORDER)
            continue
        aliases = {
            "beginning": "bos",
            "sys": "system",
            "usr": "user",
            "prompt": "user",
            "assisatnt": "assistant",
            "ast": "assistant",
            "answer": "assistant",
        }
        key = aliases.get(key, key)
        if key not in SPEED_UPPER_TARGET_ORDER:
            raise ValueError("speed_upper_targets must contain only bos, system, user, assistant, or all.")
        selected.add(key)

    if not selected:
        selected.update(("bos", "assistant"))
    return tuple(target for target in SPEED_UPPER_TARGET_ORDER if target in selected)


def _split_prompt_for_upper_targets(
    system_ids: torch.Tensor,
    user_ids: torch.Tensor,
    speed_upper_targets,
) -> tuple[torch.Tensor, torch.Tensor]:
    targets = set(_normalize_speed_upper_targets(speed_upper_targets))
    if "assistant" not in targets:
        raise ValueError("SPEED training requires 'assistant' in speed_upper_targets.")

    empty_system = system_ids[:, :0]
    empty_user = user_ids[:, :0]
    system_len = int(system_ids.size(1))
    user_len = int(user_ids.size(1))

    if "user" in targets:
        if system_len > 0 and ("bos" not in targets or "system" not in targets):
            raise ValueError(
                "SPEED segmented training requires 'bos' and 'system' when 'user' is in speed_upper_targets."
            )
        if user_len > 0:
            sys_upper = torch.cat([system_ids, user_ids], dim=1) if system_len > 0 else user_ids
        else:
            sys_upper = system_ids
        return sys_upper, empty_user

    if "system" in targets:
        if system_len > 0 and "bos" not in targets:
            raise ValueError("SPEED segmented training cannot select 'system' without 'bos'.")
        return system_ids, user_ids

    if "bos" in targets:
        if system_len <= 1:
            return system_ids, user_ids
        return system_ids[:, :1], torch.cat([system_ids[:, 1:], user_ids], dim=1)

    return empty_system, torch.cat([system_ids, user_ids], dim=1) if system_len > 0 else user_ids


def _upper_indices(system_len: int, user_len: int, assistant_len: int, device) -> torch.LongTensor:
    if user_len <= 0:
        return torch.arange(system_len + assistant_len, device=device, dtype=torch.long)
    sys_idx = torch.arange(system_len, device=device, dtype=torch.long)
    ast_idx = torch.arange(system_len + user_len, system_len + user_len + assistant_len, device=device, dtype=torch.long)
    return torch.cat([sys_idx, ast_idx], dim=0)


def _slice_logits(hidden_states: torch.Tensor, logits_to_keep: Union[int, torch.Tensor]) -> torch.Tensor:
    indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
    if isinstance(indices, torch.Tensor):
        indices = indices.to(device=hidden_states.device)
    return hidden_states[:, indices, :]


def _env_flag(name: str, default: str = "0") -> bool:
    raw = os.environ.get(name, default)
    return str(raw).strip().lower() in {"1", "true", "yes", "on", "y"}


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name, "")
    if raw == "":
        return int(default)
    try:
        return int(raw)
    except ValueError:
        return int(default)


def _causal_lm_loss_from_hidden_chunks(
    *,
    lm_head: nn.Module,
    hidden_states: torch.Tensor,
    labels: torch.LongTensor,
    vocab_size: int,
    chunk_tokens: int,
) -> torch.Tensor:
    labels = labels.to(device=hidden_states.device)
    shift_labels = nn.functional.pad(labels, (0, 1), value=-100)[..., 1:].contiguous()
    if shift_labels.size(1) != hidden_states.size(1):
        raise ValueError(
            "SPEED chunked CE requires labels and selected hidden states to have the same sequence length; "
            f"got labels={shift_labels.size(1)}, hidden_states={hidden_states.size(1)}."
        )

    chunk_tokens = max(1, int(chunk_tokens))
    total_loss = hidden_states.new_zeros((), dtype=torch.float32)
    total_items = shift_labels.new_zeros((), dtype=torch.long)
    use_checkpoint = _env_flag("SPEED_CE_CHECKPOINT", "1") and bool(hidden_states.requires_grad)

    def chunk_loss(chunk_hidden: torch.Tensor, chunk_labels: torch.Tensor) -> torch.Tensor:
        chunk_logits = lm_head(chunk_hidden).float()
        return nn.functional.cross_entropy(
            chunk_logits.reshape(-1, vocab_size),
            chunk_labels.reshape(-1).to(device=chunk_logits.device),
            ignore_index=-100,
            reduction="sum",
        )

    for start in range(0, int(hidden_states.size(1)), chunk_tokens):
        end = min(start + chunk_tokens, int(hidden_states.size(1)))
        chunk_labels = shift_labels[:, start:end]
        valid_items = (chunk_labels != -100).sum()
        if int(valid_items.item()) == 0:
            continue
        chunk_hidden = hidden_states[:, start:end, :]
        if use_checkpoint:
            loss_sum = _activation_checkpoint(chunk_loss, chunk_hidden, chunk_labels, use_reentrant=False)
        else:
            loss_sum = chunk_loss(chunk_hidden, chunk_labels)
        total_loss = total_loss + loss_sum
        total_items = total_items + valid_items

    if int(total_items.item()) == 0:
        return hidden_states.sum().float() * 0.0
    return total_loss / total_items.to(device=total_loss.device, dtype=total_loss.dtype)


def _speed_logits_and_loss(
    *,
    lm_head: nn.Module,
    loss_function,
    hidden_states: torch.Tensor,
    logits_to_keep: Union[int, torch.Tensor],
    labels: Optional[torch.LongTensor],
    vocab_size: int,
):
    selected_hidden = _slice_logits(hidden_states, logits_to_keep)
    if labels is None:
        return lm_head(selected_hidden), None

    chunk_tokens = _env_int("SPEED_CE_CHUNK_TOKENS", 0)
    if chunk_tokens > 0:
        loss = _causal_lm_loss_from_hidden_chunks(
            lm_head=lm_head,
            hidden_states=selected_hidden,
            labels=labels,
            vocab_size=int(vocab_size),
            chunk_tokens=chunk_tokens,
        )
        logits = lm_head(selected_hidden) if _env_flag("SPEED_RETURN_TRAIN_LOGITS", "0") else None
        return logits, loss

    logits = lm_head(selected_hidden)
    loss = loss_function(logits=logits, labels=labels, vocab_size=int(vocab_size))
    return logits, loss


def _call_create_causal_mask(
    *,
    config,
    input_embeds: torch.Tensor,
    attention_mask,
    cache_position,
    past_key_values,
    position_ids,
):
    params = inspect.signature(create_causal_mask).parameters
    kwargs = {
        "config": config,
        "attention_mask": attention_mask,
        "past_key_values": past_key_values,
        "position_ids": position_ids,
    }
    if "input_embeds" in params:
        kwargs["input_embeds"] = input_embeds
    elif "inputs_embeds" in params:
        kwargs["inputs_embeds"] = input_embeds
    if "cache_position" in params:
        kwargs["cache_position"] = cache_position
    return create_causal_mask(**{k: v for k, v in kwargs.items() if k in params})


def _call_layer(
    layer,
    hidden_states: torch.Tensor,
    *,
    attention_mask,
    position_ids,
    past_key_values,
    use_cache,
    cache_position,
    position_embeddings,
):
    params = inspect.signature(layer.forward).parameters
    has_kwargs = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    kwargs = {
        "attention_mask": attention_mask,
        "position_ids": position_ids,
        "past_key_values": past_key_values,
        "use_cache": use_cache,
        "position_embeddings": position_embeddings,
    }
    if "cache_position" in params:
        kwargs["cache_position"] = cache_position
    kwargs = {k: v for k, v in kwargs.items() if has_kwargs or k in params}
    out = layer(hidden_states, **kwargs)
    return out[0] if isinstance(out, tuple) else out


class SpeedDecoderModelMixin:
    def _speed_layer_count(self) -> int:
        configured = int(getattr(self.config, "num_hidden_layers", len(self.layers)) or len(self.layers))
        return max(0, min(len(self.layers), configured))

    def _speed_run_segmented(
        self,
        *,
        system_ids: Optional[torch.LongTensor],
        user_ids: Optional[torch.LongTensor],
        assistant_ids: Optional[torch.LongTensor],
        lower_k: int,
        system_attention_mask: Optional[torch.Tensor] = None,
        user_attention_mask: Optional[torch.Tensor] = None,
        assistant_attention_mask: Optional[torch.Tensor] = None,
        prefill_attn: str = "causal",
        use_cache: bool = False,
        no_upper_attn: bool = False,
        return_cache: bool = False,
    ) -> BaseModelOutputWithPast:
        ref = system_ids if system_ids is not None else (user_ids if user_ids is not None else assistant_ids)
        if ref is None:
            raise ValueError("SPEED segmented path requires at least one segment")
        if system_ids is None:
            system_ids = ref[:, :0]
        if user_ids is None:
            user_ids = ref[:, :0]
        if assistant_ids is None:
            assistant_ids = ref[:, :0]
        if (system_ids.size(0), user_ids.size(0), assistant_ids.size(0)) != (ref.size(0), ref.size(0), ref.size(0)):
            raise ValueError("SPEED segments must share the same batch size")

        system_mask = _ones_mask(system_ids, system_attention_mask)
        user_mask = _ones_mask(user_ids, user_attention_mask)
        assistant_mask = _ones_mask(assistant_ids, assistant_attention_mask)
        n_layers = self._speed_layer_count()
        lower_k = max(0, min(int(lower_k), n_layers))
        user_ids_eff = user_ids if lower_k > 0 else user_ids[:, :0]
        user_mask_eff = user_mask if lower_k > 0 else user_mask[:, :0]
        system_len, user_len, assistant_len = system_ids.size(1), user_ids_eff.size(1), assistant_ids.size(1)

        full_ids = torch.cat([system_ids, user_ids_eff, assistant_ids], dim=1)
        full_mask = torch.cat([system_mask, user_mask_eff, assistant_mask], dim=1)
        batch, total_len = full_ids.shape
        if total_len == 0:
            empty = full_ids.new_zeros((batch, 0, self.config.hidden_size), dtype=self.embed_tokens.weight.dtype)
            return BaseModelOutputWithPast(last_hidden_state=empty, past_key_values=None)

        device = full_ids.device
        inputs_embeds = self.embed_tokens(full_ids)
        cache_position = arange_from(0, total_len, device)
        position_ids = _position_ids_from_mask(full_mask) if not return_cache else cache_position.unsqueeze(0).expand(batch, -1)
        attn_mode = str(prefill_attn or "causal").strip().lower()
        if attn_mode == "prefix_full":
            attn_mode = "full"
        if attn_mode not in {"causal", "full"}:
            raise ValueError("prefill_attn must be one of {'causal', 'full'}")
        prefix_full = attn_mode == "full"
        if prefix_full and _attn_impl(self.config) == "flash_attention_2":
            raise ValueError("prefill_attn=full is not supported with flash_attention_2")
        if prefix_full and not _mask_all_ones(full_mask):
            raise ValueError("padded SPEED batches require causal prefill attention")

        pkv = safe_dynamic_cache(self.config) if use_cache else None
        if _attn_impl(self.config) == "flash_attention_2":
            lower_mask = None if _mask_all_ones(full_mask) else full_mask
        elif not prefix_full and _implicit_causal_ok(self.config) and _mask_all_ones(full_mask):
            lower_mask = None
        elif prefix_full:
            lower_mask = _full_prefix_mask(batch, system_len + user_len, total_len, device, inputs_embeds.dtype)
        else:
            lower_mask = _call_create_causal_mask(
                config=self.config,
                input_embeds=inputs_embeds,
                attention_mask=full_mask,
                cache_position=cache_position,
                past_key_values=None,
                position_ids=position_ids,
            )

        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer_idx in range(lower_k):
            hidden_states = _call_layer(
                self.layers[layer_idx],
                hidden_states,
                attention_mask=lower_mask,
                position_ids=position_ids,
                past_key_values=pkv,
                use_cache=use_cache,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )

        if lower_k >= n_layers:
            hidden_states = self.norm(hidden_states)
            assistant_hidden = hidden_states[:, system_len + user_len :, :]
            return BaseModelOutputWithPast(last_hidden_state=assistant_hidden, past_key_values=pkv)

        if user_len == 0:
            upper_hidden = hidden_states
            upper_mask_2d = full_mask.to(device=hidden_states.device)
            if normalize_lower_upper_position() == "share":
                upper_position_ids = position_ids.to(device=hidden_states.device)
                upper_cache_position = cache_position.to(device=hidden_states.device)
            else:
                upper_position_ids = _compact_position_ids_from_mask(upper_mask_2d)
                upper_cache_position = arange_from(0, int(upper_hidden.size(1)), hidden_states.device)
        else:
            idx = _upper_indices(system_len, user_len, assistant_len, hidden_states.device)
            upper_hidden = hidden_states.index_select(1, idx)
            upper_mask_2d = full_mask.to(device=hidden_states.device).index_select(1, idx)
            if normalize_lower_upper_position() == "share":
                upper_position_ids = idx.unsqueeze(0).expand(batch, -1)
                upper_cache_position = idx
            else:
                upper_position_ids = _compact_position_ids_from_mask(upper_mask_2d)
                upper_cache_position = arange_from(0, int(idx.numel()), hidden_states.device)

        upper_len = int(upper_hidden.size(1))
        if upper_len == 0:
            return BaseModelOutputWithPast(last_hidden_state=upper_hidden, past_key_values=pkv)

        if bool(no_upper_attn):
            for layer_idx in range(lower_k, n_layers):
                layer = self.layers[layer_idx]
                residual = upper_hidden
                upper_hidden = residual + layer.mlp(layer.post_attention_layernorm(upper_hidden))
            upper_hidden = self.norm(upper_hidden)
            return BaseModelOutputWithPast(last_hidden_state=upper_hidden[:, system_len:, :], past_key_values=pkv)

        if _attn_impl(self.config) == "flash_attention_2":
            upper_mask = None if _mask_all_ones(upper_mask_2d) else upper_mask_2d
        elif not prefix_full and _implicit_causal_ok(self.config) and _mask_all_ones(upper_mask_2d):
            upper_mask = None
        elif prefix_full:
            upper_mask = _full_prefix_mask(batch, system_len, upper_len, upper_hidden.device, upper_hidden.dtype)
        else:
            upper_mask = _local_causal_mask(batch, upper_len, 0, upper_hidden.device, upper_hidden.dtype)

        upper_pos_emb = self.rotary_emb(upper_hidden, upper_position_ids)
        for layer_idx in range(lower_k, n_layers):
            upper_hidden = _call_layer(
                self.layers[layer_idx],
                upper_hidden,
                attention_mask=upper_mask,
                position_ids=upper_position_ids,
                past_key_values=pkv,
                use_cache=use_cache,
                cache_position=upper_cache_position,
                position_embeddings=upper_pos_emb,
            )
        upper_hidden = self.norm(upper_hidden)
        return BaseModelOutputWithPast(last_hidden_state=upper_hidden[:, system_len:, :], past_key_values=pkv)

    def speed_forward(
        self,
        system_ids: Optional[torch.LongTensor],
        user_ids: Optional[torch.LongTensor],
        assistant_ids: Optional[torch.LongTensor],
        lower_k: int,
        system_attention_mask: Optional[torch.Tensor] = None,
        user_attention_mask: Optional[torch.Tensor] = None,
        assistant_attention_mask: Optional[torch.Tensor] = None,
        prefill_mode: str = "lower",
        prefill_attn: str = "causal",
        no_upper_attn: bool = False,
    ) -> BaseModelOutputWithPast:
        if str(prefill_mode or "lower").strip().lower() != "lower":
            raise ValueError("compact SPEED modeling supports only prefill_mode='lower'")
        return self._speed_run_segmented(
            system_ids=system_ids,
            user_ids=user_ids,
            assistant_ids=assistant_ids,
            lower_k=lower_k,
            system_attention_mask=system_attention_mask,
            user_attention_mask=user_attention_mask,
            assistant_attention_mask=assistant_attention_mask,
            prefill_attn=prefill_attn,
            use_cache=False,
            no_upper_attn=no_upper_attn,
        )

    def speed_prefill_cache(
        self,
        system_ids: Optional[torch.LongTensor],
        user_ids: Optional[torch.LongTensor],
        assistant_ids: Optional[torch.LongTensor],
        lower_k: int,
        prefill_mode: str = "lower",
        prefill_attn: str = "causal",
        return_last_assistant_hidden: bool = False,
        **_: object,
    ):
        if str(prefill_mode or "lower").strip().lower() != "lower":
            raise ValueError("compact SPEED modeling supports only prefill_mode='lower'")
        out = self._speed_run_segmented(
            system_ids=system_ids,
            user_ids=user_ids,
            assistant_ids=assistant_ids,
            lower_k=lower_k,
            prefill_attn=prefill_attn,
            use_cache=True,
            return_cache=True,
        )
        if return_last_assistant_hidden:
            hidden = out.last_hidden_state[:, -1:, :] if out.last_hidden_state.size(1) > 0 else None
            return out.past_key_values, hidden
        return out.past_key_values

    def speed_prefill_inputs(
        self,
        input_ids: torch.LongTensor,
        upper_target_mask: torch.Tensor,
        lower_k: int,
        attention_mask: Optional[torch.Tensor] = None,
        prefill_attn: str = "causal",
        assistant_start: Optional[Union[int, torch.Tensor]] = None,
        return_last_hidden: bool = True,
    ):
        if input_ids is None or input_ids.dim() != 2:
            raise ValueError("speed_prefill_inputs expects 2D input_ids")
        if upper_target_mask is None or upper_target_mask.shape != input_ids.shape:
            raise ValueError("upper_target_mask must have the same shape as input_ids")
        upper_target_mask = upper_target_mask.to(device=input_ids.device, dtype=torch.bool)
        upper_counts = upper_target_mask.sum(dim=1)
        if not bool(torch.all(upper_counts == upper_counts[0]).item()):
            raise ValueError("batched SPEED prefill requires equal upper target counts; group prompts by shape first")
        upper_len = int(upper_counts[0].item())
        if upper_len <= 0:
            raise ValueError("upper_target_mask must select at least one token")

        attn_mode = str(prefill_attn or "causal").strip().lower()
        if attn_mode == "prefix_full":
            attn_mode = "full"
        if attn_mode not in {"causal", "full"}:
            raise ValueError("prefill_attn must be one of {'causal', 'full'}")
        prefix_full = attn_mode == "full"
        if prefix_full and _attn_impl(self.config) == "flash_attention_2":
            raise ValueError("prefill_attn=full is not supported with flash_attention_2")

        batch, total_len = input_ids.shape
        device = input_ids.device
        full_mask = _ones_mask(input_ids, attention_mask)
        inputs_embeds = self.embed_tokens(input_ids)
        cache_position = arange_from(0, total_len, device)
        position_ids = _position_ids_from_mask(full_mask)
        pkv = new_prefill_cache(
            self.config,
            max_cache_len=max(total_len, upper_len, 1),
            training=bool(getattr(self, "training", False)),
            enabled=_implicit_causal_ok(self.config),
        )

        if _attn_impl(self.config) == "flash_attention_2":
            lower_mask = None if _mask_all_ones(full_mask) else full_mask
        elif not prefix_full and _implicit_causal_ok(self.config) and _mask_all_ones(full_mask):
            lower_mask = None
        elif prefix_full:
            if assistant_start is None:
                prefix_len = total_len
            elif isinstance(assistant_start, torch.Tensor):
                if not bool(torch.all(assistant_start == assistant_start.flatten()[0]).item()):
                    raise ValueError("prefill_attn=full requires equal assistant_start in each prefill group")
                prefix_len = int(assistant_start.flatten()[0].item())
            else:
                prefix_len = int(assistant_start)
            lower_mask = _full_prefix_mask(batch, prefix_len, total_len, device, inputs_embeds.dtype)
        else:
            lower_mask = _call_create_causal_mask(
                config=self.config,
                input_embeds=inputs_embeds,
                attention_mask=full_mask,
                cache_position=cache_position,
                past_key_values=None,
                position_ids=position_ids,
            )

        lower_k = max(0, min(int(lower_k), self._speed_layer_count()))
        hidden_states = inputs_embeds
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer_idx in range(lower_k):
            hidden_states = _call_layer(
                self.layers[layer_idx],
                hidden_states,
                attention_mask=lower_mask,
                position_ids=position_ids,
                past_key_values=pkv,
                use_cache=True,
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )

        gather_idx = torch.stack([row.nonzero(as_tuple=False).flatten() for row in upper_target_mask], dim=0)
        position_mode = normalize_lower_upper_position()
        if position_mode == "share" and not bool(torch.all(gather_idx == gather_idx[:1]).item()):
            raise ValueError("batched SPEED prefill with original upper cache positions requires equal upper indices")
        upper_hidden = hidden_states.gather(1, gather_idx.unsqueeze(-1).expand(-1, -1, hidden_states.size(-1)))
        upper_attention_mask = full_mask.gather(1, gather_idx)
        if position_mode == "share":
            upper_position_ids = position_ids.gather(1, gather_idx)
            upper_cache_position = gather_idx[0].to(device=device, dtype=torch.long)
        else:
            upper_position_ids = _compact_position_ids_from_mask(upper_attention_mask)
            upper_cache_position = arange_from(0, upper_len, device)

        n_layers = self._speed_layer_count()
        if lower_k < n_layers:
            if _attn_impl(self.config) == "flash_attention_2":
                upper_mask = None if _mask_all_ones(upper_attention_mask) else upper_attention_mask
            elif not prefix_full and _implicit_causal_ok(self.config) and _mask_all_ones(upper_attention_mask):
                upper_mask = None
            elif prefix_full:
                if assistant_start is None:
                    upper_prefix_len = upper_len
                else:
                    starts = assistant_start.to(device=device) if isinstance(assistant_start, torch.Tensor) else torch.full((batch,), int(assistant_start), device=device)
                    upper_prefix_lens = (gather_idx < starts.view(-1, 1)).sum(dim=1)
                    if not bool(torch.all(upper_prefix_lens == upper_prefix_lens[0]).item()):
                        raise ValueError("prefill_attn=full requires equal upper prefix lengths in each prefill group")
                    upper_prefix_len = int(upper_prefix_lens[0].item())
                upper_mask = _full_prefix_mask(batch, upper_prefix_len, upper_len, upper_hidden.device, upper_hidden.dtype)
            else:
                upper_mask = _local_causal_mask(batch, upper_len, 0, upper_hidden.device, upper_hidden.dtype)

            upper_pos_emb = self.rotary_emb(upper_hidden, upper_position_ids)
            for layer_idx in range(lower_k, n_layers):
                upper_hidden = _call_layer(
                    self.layers[layer_idx],
                    upper_hidden,
                    attention_mask=upper_mask,
                    position_ids=upper_position_ids,
                    past_key_values=pkv,
                    use_cache=True,
                    cache_position=upper_cache_position,
                    position_embeddings=upper_pos_emb,
                )
        upper_hidden = self.norm(upper_hidden)
        if return_last_hidden:
            return pkv, upper_hidden[:, -1:, :]
        return BaseModelOutputWithPast(last_hidden_state=upper_hidden, past_key_values=pkv)

    def speed_forward_assistant(
        self,
        assistant_ids: torch.LongTensor,
        lower_k: int,
        pkv: Cache,
        S: int,
        U: int,
        write_cache: bool = True,
        prefill_mode: str = "lower",
        no_upper_attn: bool = False,
        **_: object,
    ) -> BaseModelOutputWithPast:
        del S, U
        if str(prefill_mode or "lower").strip().lower() != "lower":
            raise ValueError("compact SPEED modeling supports only prefill_mode='lower'")
        batch, query_len = assistant_ids.shape
        inputs_embeds = self.embed_tokens(assistant_ids)
        global_past = pkv.get_seq_length() if pkv is not None else 0
        cache_position = arange_from(global_past, query_len, assistant_ids.device)
        position_ids = cache_position.unsqueeze(0).expand(batch, -1)
        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)
        lower_k = max(0, min(int(lower_k), self._speed_layer_count()))
        lower_layers = set(range(lower_k))

        hidden_states = inputs_embeds
        for layer_idx in range(self._speed_layer_count()):
            layer = self.layers[layer_idx]
            if bool(no_upper_attn) and layer_idx not in lower_layers:
                residual = hidden_states
                hidden_states = residual + layer.mlp(layer.post_attention_layernorm(hidden_states))
                continue
            if _implicit_causal_ok(self.config):
                attn_mask = None
            else:
                past_len = layer_past_len(pkv, layer_idx)
                attn_mask = _local_causal_mask(batch, query_len, past_len, hidden_states.device, hidden_states.dtype)
            hidden_states = _call_layer(
                layer,
                hidden_states,
                attention_mask=attn_mask,
                position_ids=position_ids,
                past_key_values=pkv,
                use_cache=bool(write_cache),
                cache_position=cache_position,
                position_embeddings=position_embeddings,
            )
        hidden_states = self.norm(hidden_states)
        return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=pkv)


class SpeedCausalLMMixin:
    speed_model_cls = None
    speed_pretrained_cls = None

    @classmethod
    def _speed_vocab_size_from_config(cls, config) -> int:
        return int(config.vocab_size)

    @classmethod
    def _speed_hidden_size_from_config(cls, config) -> int:
        return int(config.hidden_size)

    def __init__(self, config):
        if self.speed_model_cls is None or self.speed_pretrained_cls is None:
            raise TypeError("SpeedCausalLMMixin requires speed_model_cls and speed_pretrained_cls")
        self.speed_pretrained_cls.__init__(self, config)
        self.model = self.speed_model_cls(config)
        self.vocab_size = self._speed_vocab_size_from_config(config)
        self.lm_head = nn.Linear(
            self._speed_hidden_size_from_config(config),
            self._speed_vocab_size_from_config(config),
            bias=False,
        )
        self.post_init()

    def speed_step_logits(
        self,
        assistant_ids: torch.LongTensor,
        lower_k: int,
        pkv: Cache,
        S: int,
        U: int,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        labels: Optional[torch.LongTensor] = None,
        write_cache: bool = True,
        prefill_mode: str = "lower",
        no_upper_attn: bool = False,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        out = self.model.speed_forward_assistant(
            assistant_ids=assistant_ids,
            lower_k=lower_k,
            pkv=pkv,
            S=S,
            U=U,
            write_cache=write_cache,
            prefill_mode=prefill_mode,
            no_upper_attn=no_upper_attn,
            **kwargs,
        )
        hidden_states = out.last_hidden_state
        logits, loss = _speed_logits_and_loss(
            lm_head=self.lm_head,
            loss_function=self.loss_function,
            hidden_states=hidden_states,
            logits_to_keep=logits_to_keep,
            labels=labels,
            vocab_size=self._speed_vocab_size_from_config(self.config),
        )
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=pkv if write_cache else None, hidden_states=hidden_states)

    def speed_segmented_step_logits(
        self,
        system_ids: Optional[torch.LongTensor],
        user_ids: Optional[torch.LongTensor],
        assistant_ids: Optional[torch.LongTensor],
        lower_k: int,
        system_attention_mask: Optional[torch.Tensor] = None,
        user_attention_mask: Optional[torch.Tensor] = None,
        assistant_attention_mask: Optional[torch.Tensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        labels: Optional[torch.LongTensor] = None,
        prefill_mode: str = "lower",
        prefill_attn: str = "causal",
        no_upper_attn: bool = False,
    ) -> CausalLMOutputWithPast:
        out = self.model.speed_forward(
            system_ids=system_ids,
            user_ids=user_ids,
            assistant_ids=assistant_ids,
            lower_k=lower_k,
            system_attention_mask=system_attention_mask,
            user_attention_mask=user_attention_mask,
            assistant_attention_mask=assistant_attention_mask,
            prefill_mode=prefill_mode,
            prefill_attn=prefill_attn,
            no_upper_attn=no_upper_attn,
        )
        hidden_states = out.last_hidden_state
        logits, loss = _speed_logits_and_loss(
            lm_head=self.lm_head,
            loss_function=self.loss_function,
            hidden_states=hidden_states,
            logits_to_keep=logits_to_keep,
            labels=labels,
            vocab_size=self._speed_vocab_size_from_config(self.config),
        )
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=None, hidden_states=hidden_states)

    def speed_masked_step_logits(
        self,
        *,
        input_ids: torch.LongTensor,
        upper_target_mask: torch.Tensor,
        lower_k: int,
        attention_mask: Optional[torch.Tensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        labels: Optional[torch.LongTensor] = None,
        prefill_attn: str = "causal",
        assistant_start: Optional[Union[int, torch.Tensor]] = None,
    ) -> CausalLMOutputWithPast:
        out = self.model.speed_prefill_inputs(
            input_ids=input_ids,
            upper_target_mask=upper_target_mask,
            lower_k=int(lower_k),
            attention_mask=attention_mask,
            prefill_attn=prefill_attn,
            assistant_start=assistant_start,
            return_last_hidden=False,
        )
        hidden_states = out.last_hidden_state
        selected_labels = None
        if labels is not None:
            label_rows = []
            for row_idx in range(labels.size(0)):
                label_rows.append(labels[row_idx][upper_target_mask[row_idx].to(device=labels.device, dtype=torch.bool)])
            selected_labels = torch.stack(label_rows, dim=0)
        logits, loss = _speed_logits_and_loss(
            lm_head=self.lm_head,
            loss_function=self.loss_function,
            hidden_states=hidden_states,
            logits_to_keep=logits_to_keep,
            labels=selected_labels,
            vocab_size=self._speed_vocab_size_from_config(self.config),
        )
        return CausalLMOutputWithPast(loss=loss, logits=logits, past_key_values=None, hidden_states=hidden_states)

    def speed_train_forward(
        self,
        *,
        input_ids: Optional[torch.LongTensor],
        attention_mask: Optional[torch.Tensor],
        labels: Optional[torch.LongTensor],
        logits_to_keep: Union[int, torch.Tensor],
        prefill_lower_layers: int,
        prefill_attn: str,
        split_start_hint,
        system_len_hint,
        speed_upper_targets,
        no_upper_attn: bool = False,
        **_: object,
    ) -> Optional[CausalLMOutputWithPast]:
        if input_ids is None or labels is None or input_ids.dim() != 2 or labels.dim() != 2:
            return None
        mask = _ones_mask(input_ids, attention_mask)
        valid_lens = mask.sum(dim=1, dtype=torch.long)
        if input_ids.size(0) != 1:
            return None
        valid_len = int(valid_lens[0].item())
        if valid_len <= 0:
            return None
        ids = input_ids[:, :valid_len]
        lab = labels[:, :valid_len]
        valid_label = (lab[0] != -100).nonzero(as_tuple=False).flatten()
        if valid_label.numel() == 0:
            return None
        first_valid = int(valid_label[0].item())
        split_start = max(first_valid - 1, 0)
        if split_start_hint is not None:
            try:
                hint = int(split_start_hint.item() if isinstance(split_start_hint, torch.Tensor) else split_start_hint)
                if 0 <= hint <= first_valid:
                    split_start = hint
            except Exception:
                pass
        try:
            system_len = int(system_len_hint.item() if isinstance(system_len_hint, torch.Tensor) else system_len_hint)
        except Exception:
            system_len = 0
        system_len = min(max(system_len, 0), split_start)
        system = ids[:, :system_len]
        user = ids[:, system_len:split_start]
        sys_upper, user = _split_prompt_for_upper_targets(system, user, speed_upper_targets)
        assistant = ids[:, split_start:valid_len]
        assistant_labels = lab[:, split_start:valid_len]
        return self.speed_segmented_step_logits(
            system_ids=sys_upper,
            user_ids=user,
            assistant_ids=assistant,
            lower_k=int(prefill_lower_layers),
            logits_to_keep=logits_to_keep,
            labels=assistant_labels,
            prefill_attn=prefill_attn,
            no_upper_attn=no_upper_attn,
        )

    def speed_decode_forward(
        self,
        *,
        input_ids: Optional[torch.LongTensor],
        attention_mask: Optional[torch.Tensor],
        labels: Optional[torch.LongTensor],
        use_cache: Optional[bool],
        logits_to_keep: Union[int, torch.Tensor],
        past_key_values: Optional[Cache],
        prefill_lower_layers: int,
        prefill_attn: str,
        split_start_hint,
        system_len_hint,
        speed_upper_targets,
        no_upper_attn: bool = False,
        **_: object,
    ) -> Optional[CausalLMOutputWithPast]:
        if input_ids is None or input_ids.dim() != 2:
            return None
        if past_key_values is not None:
            return self.speed_step_logits(
                assistant_ids=input_ids,
                lower_k=int(prefill_lower_layers),
                pkv=past_key_values,
                S=0,
                U=0,
                logits_to_keep=logits_to_keep,
                labels=labels,
                write_cache=bool(self.config.use_cache if use_cache is None else use_cache),
                no_upper_attn=no_upper_attn,
            )
        mask = _ones_mask(input_ids, attention_mask)
        valid_len = int(mask[0].sum().item())
        split_start = max(valid_len - 1, 0)
        if split_start_hint is not None:
            try:
                hint = int(split_start_hint.item() if isinstance(split_start_hint, torch.Tensor) else split_start_hint)
                if 0 <= hint < valid_len:
                    split_start = hint
            except Exception:
                pass
        try:
            system_len = int(system_len_hint.item() if isinstance(system_len_hint, torch.Tensor) else system_len_hint)
        except Exception:
            system_len = 0
        system_len = min(max(system_len, 0), split_start)
        ids = input_ids[:, :valid_len]
        system = ids[:, :system_len]
        user = ids[:, system_len:split_start]
        sys_upper, user = _split_prompt_for_upper_targets(system, user, speed_upper_targets)
        decode_ids = ids[:, split_start:valid_len]
        pkv = self.model.speed_prefill_cache(
            system_ids=sys_upper,
            user_ids=user,
            assistant_ids=decode_ids[:, :0],
            lower_k=int(prefill_lower_layers),
            prefill_mode="lower",
            prefill_attn=prefill_attn,
        )
        if pkv is None:
            return None
        return self.speed_step_logits(
            assistant_ids=decode_ids,
            lower_k=int(prefill_lower_layers),
            pkv=pkv,
            S=int(sys_upper.size(1)),
            U=int(user.size(1)),
            logits_to_keep=logits_to_keep,
            labels=labels[:, split_start:valid_len] if labels is not None else None,
            write_cache=bool(self.config.use_cache if use_cache is None else use_cache),
            no_upper_attn=no_upper_attn,
        )

    def speed_reference_prefill_seed(
        self,
        *,
        system_ids: Optional[torch.LongTensor],
        user_ids: Optional[torch.LongTensor],
        assistant_ids: Optional[torch.LongTensor],
        lower_k: int,
        prefill_attn: str,
        speed_upper_targets,
        no_upper_attn: bool,
        **kwargs,
    ):
        if bool(no_upper_attn):
            return None
        ref = system_ids if system_ids is not None else (user_ids if user_ids is not None else assistant_ids)
        if ref is None:
            return None
        if system_ids is None:
            system_ids = ref[:, :0]
        if user_ids is None:
            user_ids = ref[:, :0]
        if assistant_ids is None:
            assistant_ids = ref[:, :0]
        sys_upper, user_speed = _split_prompt_for_upper_targets(system_ids, user_ids, speed_upper_targets)
        prefill = self.model.speed_prefill_cache(
            system_ids=sys_upper,
            user_ids=user_speed,
            assistant_ids=assistant_ids,
            lower_k=int(lower_k),
            prefill_attn=prefill_attn,
            return_last_assistant_hidden=True,
            **kwargs,
        )
        if not isinstance(prefill, tuple) or len(prefill) != 2:
            return None
        pkv, last_hidden = prefill
        if pkv is None or not isinstance(last_hidden, torch.Tensor) or last_hidden.numel() == 0:
            return None
        logits = self.lm_head(last_hidden[:, -1:, :]).to(torch.float32)
        return pkv, int(sys_upper.size(1)), int(user_speed.size(1)), logits[:, -1, :]

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[Cache] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        logits_to_keep: Union[int, torch.Tensor] = 0,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        prefill_layers = int(kwargs.pop("prefill_lower_layers", 0) or kwargs.pop("speed_lower_layers", 0) or 0)
        prefill_attn = str(kwargs.pop("prefill_lower_attn", kwargs.pop("speed_prefill_attn", "causal")) or "causal")
        split_start = kwargs.pop("prefill_lower_split_start", kwargs.pop("speed_split_start", None))
        system_len = kwargs.pop("prefill_lower_system_len", kwargs.pop("speed_system_len", None))
        speed_upper_targets = kwargs.pop("speed_upper_targets", getattr(self.config, "speed_upper_targets", "bos,assistant"))
        no_upper_attn = bool(kwargs.pop("prefill_lower_no_upper_attn", kwargs.pop("speed_no_upper_attn", False)))
        speed_mode = normalize_speed_mode(kwargs.pop("speed_mode", getattr(self.config, "speed_mode", "speed")))
        if prefill_layers > 0 and inputs_embeds is None and speed_mode == "speed":
            speed_out = None
            if labels is not None and past_key_values is None and not bool(use_cache):
                speed_out = self.speed_train_forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    logits_to_keep=logits_to_keep,
                    prefill_lower_layers=prefill_layers,
                    prefill_attn=prefill_attn,
                    split_start_hint=split_start,
                    system_len_hint=system_len,
                    speed_upper_targets=speed_upper_targets,
                    no_upper_attn=no_upper_attn,
                )
            elif bool(use_cache) or past_key_values is not None:
                speed_out = self.speed_decode_forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    labels=labels,
                    use_cache=use_cache,
                    logits_to_keep=logits_to_keep,
                    past_key_values=past_key_values,
                    prefill_lower_layers=prefill_layers,
                    prefill_attn=prefill_attn,
                    split_start_hint=split_start,
                    system_len_hint=system_len,
                    speed_upper_targets=speed_upper_targets,
                    no_upper_attn=no_upper_attn,
                )
            if speed_out is not None:
                return speed_out
        return super().forward(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            labels=labels,
            use_cache=use_cache,
            cache_position=cache_position,
            logits_to_keep=logits_to_keep,
            **kwargs,
        )


__all__ = [
    "SpeedCausalLMMixin",
    "SpeedDecoderModelMixin",
    "load_official_modeling",
]
