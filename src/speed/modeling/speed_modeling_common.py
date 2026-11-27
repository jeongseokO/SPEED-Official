# coding=utf-8
"""Shared helpers for SPEED model-family implementations.

This module intentionally stays free of project-specific training code so that
family modeling files can be loaded either from the local SPEED tree or from a
packaged Hugging Face repo.
"""

from __future__ import annotations

import os
from typing import Any, Optional

import torch

from transformers.cache_utils import Cache, DynamicCache


def speed_env_flag(name: str, default: str = "0") -> bool:
    raw = str(os.environ.get(name, default)).strip().lower()
    return raw in {"1", "true", "yes", "on"}


def normalize_lower_upper_position(value: Optional[str] = None, default: str = "compact") -> str:
    raw = str(
        value
        if value is not None
        else os.environ.get("LOWER_UPPER_POSITION", os.environ.get("SPEED_LOWER_UPPER_POSITION", default))
    ).strip().lower().replace("-", "_")
    aliases = {
        "": default,
        "speed": "compact",
        "compact": "compact",
        "compressed": "compact",
        "share": "share",
        "shared": "share",
        "original": "share",
        "llopa": "share",
        "llopa_v2": "share",
    }
    mode = aliases.get(raw, raw)
    if mode not in {"compact", "share"}:
        raise ValueError("LOWER_UPPER_POSITION must be one of {'compact', 'share'}")
    return mode


def safe_dynamic_cache(config):
    try:
        return DynamicCache(config=config)
    except TypeError as exc:
        if "max_cache_len" in str(exc) or "config" in str(exc):
            return DynamicCache()
        raise


class SpeedContiguousCache:
    """DynamicCache-compatible append cache backed by reusable contiguous buffers."""

    def __init__(self, config, *, max_cache_len: int = 0, grow_multiple: int = 256):
        self.config = config
        self.num_hidden_layers = int(getattr(config, "num_hidden_layers", 0) or 0)
        self.max_cache_len = max(0, int(max_cache_len or 0))
        self.grow_multiple = max(1, int(grow_multiple or 1))
        self.key_cache: list[Optional[torch.Tensor]] = [None] * self.num_hidden_layers
        self.value_cache: list[Optional[torch.Tensor]] = [None] * self.num_hidden_layers
        self._key_buffers: list[Optional[torch.Tensor]] = [None] * self.num_hidden_layers
        self._value_buffers: list[Optional[torch.Tensor]] = [None] * self.num_hidden_layers
        self._lengths: list[int] = [0] * self.num_hidden_layers

    def _round_capacity(self, needed: int) -> int:
        needed = max(1, int(needed))
        base = max(needed, self.max_cache_len)
        multiple = int(self.grow_multiple)
        return ((base + multiple - 1) // multiple) * multiple

    def _ensure_layer(self, layer_idx: int, key_states: torch.Tensor, value_states: torch.Tensor, needed: int) -> None:
        li = int(layer_idx)
        if li >= len(self.key_cache):
            extra = li + 1 - len(self.key_cache)
            self.key_cache.extend([None] * extra)
            self.value_cache.extend([None] * extra)
            self._key_buffers.extend([None] * extra)
            self._value_buffers.extend([None] * extra)
            self._lengths.extend([0] * extra)
        key_buffer = self._key_buffers[li]
        value_buffer = self._value_buffers[li]
        shape_ok = (
            isinstance(key_buffer, torch.Tensor)
            and isinstance(value_buffer, torch.Tensor)
            and key_buffer.device == key_states.device
            and value_buffer.device == value_states.device
            and key_buffer.dtype == key_states.dtype
            and value_buffer.dtype == value_states.dtype
            and key_buffer.shape[:2] == key_states.shape[:2]
            and key_buffer.shape[3:] == key_states.shape[3:]
            and value_buffer.shape[:2] == value_states.shape[:2]
            and value_buffer.shape[3:] == value_states.shape[3:]
            and int(key_buffer.size(2)) >= int(needed)
            and int(value_buffer.size(2)) >= int(needed)
        )
        if shape_ok:
            return
        capacity = self._round_capacity(needed)
        new_key = torch.empty(
            (*key_states.shape[:2], capacity, *key_states.shape[3:]),
            device=key_states.device,
            dtype=key_states.dtype,
        )
        new_value = torch.empty(
            (*value_states.shape[:2], capacity, *value_states.shape[3:]),
            device=value_states.device,
            dtype=value_states.dtype,
        )
        old_len = int(self._lengths[li])
        if old_len > 0 and isinstance(key_buffer, torch.Tensor) and isinstance(value_buffer, torch.Tensor):
            new_key[:, :, :old_len, :].copy_(key_buffer[:, :, :old_len, :])
            new_value[:, :, :old_len, :].copy_(value_buffer[:, :, :old_len, :])
        self._key_buffers[li] = new_key
        self._value_buffers[li] = new_value

    def update(self, key_states: torch.Tensor, value_states: torch.Tensor, layer_idx: int, cache_kwargs=None):
        del cache_kwargs
        li = int(layer_idx)
        past_len = int(self._lengths[li]) if li < len(self._lengths) else 0
        token_count = int(key_states.size(2))
        new_len = past_len + token_count
        self._ensure_layer(li, key_states, value_states, new_len)
        key_buffer = self._key_buffers[li]
        value_buffer = self._value_buffers[li]
        key_buffer[:, :, past_len:new_len, :].copy_(key_states)
        value_buffer[:, :, past_len:new_len, :].copy_(value_states)
        self._lengths[li] = new_len
        self.key_cache[li] = key_buffer[:, :, :new_len, :]
        self.value_cache[li] = value_buffer[:, :, :new_len, :]
        return self.key_cache[li], self.value_cache[li]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        li = int(layer_idx or 0)
        if 0 <= li < len(self._lengths):
            return int(self._lengths[li])
        return 0

    def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
        del new_seq_length
        return self.get_seq_length(layer_idx)

    def get_max_cache_shape(self) -> Optional[int]:
        return None

    def get_max_length(self) -> Optional[int]:
        return None

    def to_tuple_cache(self):
        return tuple((self.key_cache[i], self.value_cache[i]) for i in range(len(self.key_cache)))

    def __len__(self) -> int:
        return len(self.key_cache)

    def __iter__(self):
        return iter(self.to_tuple_cache())

    def __getitem__(self, layer_idx: int):
        return self.key_cache[int(layer_idx)], self.value_cache[int(layer_idx)]

    def reorder_cache(self, beam_idx: torch.LongTensor):
        beam_idx = beam_idx.to(device=self._first_device(), dtype=torch.long)
        for li in range(len(self.key_cache)):
            if isinstance(self.key_cache[li], torch.Tensor):
                self.key_cache[li] = self.key_cache[li].index_select(0, beam_idx)
                self._key_buffers[li] = self._key_buffers[li].index_select(0, beam_idx)
            if isinstance(self.value_cache[li], torch.Tensor):
                self.value_cache[li] = self.value_cache[li].index_select(0, beam_idx)
                self._value_buffers[li] = self._value_buffers[li].index_select(0, beam_idx)

    def _first_device(self):
        for tensor in self.key_cache:
            if isinstance(tensor, torch.Tensor):
                return tensor.device
        return torch.device("cpu")


def new_prefill_cache(config, *, max_cache_len: int = 0, training: bool = False, enabled: bool = True):
    if (
        bool(enabled)
        and (not bool(training))
        and int(getattr(config, "num_hidden_layers", 0) or 0) > 0
        and speed_env_flag("SPEED_CONTIGUOUS_KV_CACHE", "1")
    ):
        try:
            grow_multiple = int(os.environ.get("SPEED_CONTIGUOUS_KV_GROW_MULTIPLE", "256") or 256)
        except Exception:
            grow_multiple = 256
        return SpeedContiguousCache(config, max_cache_len=max_cache_len, grow_multiple=grow_multiple)
    return safe_dynamic_cache(config)


def cache_is_empty(past_key_values) -> bool:
    if past_key_values is None:
        return True
    if isinstance(past_key_values, tuple):
        if len(past_key_values) == 0:
            return True
        try:
            first = past_key_values[0][0]
            return not isinstance(first, torch.Tensor) or int(first.shape[2]) == 0
        except Exception:
            return False
    get_seq_length = getattr(past_key_values, "get_seq_length", None)
    if callable(get_seq_length):
        try:
            return int(get_seq_length()) == 0
        except Exception:
            return False
    return False


def normalize_last_layer_module(last_layer_module: str) -> str:
    raw = str(last_layer_module or "none").strip().lower().replace("-", "_")
    aliases = {
        "": "none",
        "off": "none",
        "false": "none",
        "0": "none",
        "disabled": "none",
        "disable": "none",
        "none": "none",
        "self": "self",
        "self_attention": "self",
        "self_attn": "self",
        "selfattn": "self",
        "cross": "cross",
        "cross_attention": "cross",
        "cross_attn": "cross",
        "crossattn": "cross",
    }
    normalized = aliases.get(raw, raw)
    if normalized not in {"none", "self", "cross"}:
        normalized = "none"
    return normalized


def normalize_replay_module(replay_module: str) -> str:
    return normalize_last_layer_module(replay_module)


def get_release_config_attr(config, name: str, default=None):
    if config is None:
        return default
    value = getattr(config, name, None)
    if value is not None:
        return value
    return default


def normalize_replay_per_layers(replay_per_layers) -> int:
    try:
        value = int(replay_per_layers)
    except Exception:
        return -1
    if value == -1:
        return -1
    if value <= 0:
        return -1
    return value


def normalize_upper_attention_mode(mode: Any) -> str:
    raw = str(mode or "causal").strip().lower().replace("-", "_")
    aliases = {
        "": "causal",
        "default": "causal",
        "causal": "causal",
        "normal": "causal",
        "full": "causal",
        "causal_attention": "causal",
        "self": "self_only",
        "self_only": "self_only",
        "solo": "self_only",
        "solo2": "self_only",
        "solo_v2": "self_only",
        "solo_attention_v2": "self_only",
    }
    normalized = aliases.get(raw)
    if normalized is None:
        raise ValueError("upper_attention_mode must be one of {'causal', 'self_only'}.")
    return normalized


def normalize_speed_mode(mode: Any) -> str:
    raw = str(mode or "speed").strip().lower().replace("-", "_")
    aliases = {
        "": "speed",
        "default": "speed",
        "speed": "speed",
        "speed_v2": "speed",
        "unified": "speed",
        "unified_speed": "speed",
        "prefill_lower": "speed",
        "self": "self_only",
        "self_only": "self_only",
        "solo": "self_only",
        "solo2": "self_only",
        "solo_v2": "self_only",
        "solo_attention_v2": "self_only",
        "prefill_lower_solo_attention_v2": "self_only",
    }
    normalized = aliases.get(raw)
    if normalized is None:
        raise ValueError("speed_mode must be one of {'speed', 'self_only'}.")
    return normalized


def normalize_attention_gate_mode(mode: Any) -> str:
    raw = str(mode or "off").strip().lower().replace("-", "_")
    aliases = {
        "": "off",
        "off": "off",
        "none": "off",
        "disabled": "off",
        "disable": "off",
        "false": "off",
        "0": "off",
        "sdpa_gate": "sdpa_sigmoid",
        "sdpa_sigmoid": "sdpa_sigmoid",
        "sigmoid_after_sdpa": "sdpa_sigmoid",
        "sdpa_elementwise_sigmoid": "sdpa_sigmoid",
        "paper": "sdpa_sigmoid",
    }
    normalized = aliases.get(raw)
    if normalized is None:
        normalized = "off"
    return normalized


def arange_from(start: int, length: int, device) -> torch.LongTensor:
    return torch.arange(int(start), int(start + length), device=device, dtype=torch.long)


def prefill_layer_indices(n_layers: int, mode: str, k: int) -> list[int]:
    if (mode or "lower") == "periodic":
        step = int(k)
        if step <= 0:
            return []
        return list(range(0, n_layers, step))
    k_eff = max(0, min(int(k), n_layers))
    return list(range(k_eff))


def safe_len_seqlen(x) -> int:
    if x is None:
        return 0
    if hasattr(x, "shape") and x.dim() >= 3:
        return int(x.shape[2])
    return 0


def layer_past_len(pkv: Cache, li: int) -> int:
    if pkv is None:
        return 0
    if hasattr(pkv, "key_cache") and isinstance(pkv.key_cache, (list, tuple)) and li < len(pkv.key_cache):
        return safe_len_seqlen(pkv.key_cache[li])
    if hasattr(pkv, "layers") and isinstance(pkv.layers, (list, tuple)) and li < len(pkv.layers):
        layer = pkv.layers[li]
        keys = None if layer is None else getattr(layer, "keys", None)
        return safe_len_seqlen(keys)
    try:
        kv = pkv[li]
        if isinstance(kv, (list, tuple)) and len(kv) >= 1:
            return safe_len_seqlen(kv[0])
    except Exception:
        pass
    return 0
