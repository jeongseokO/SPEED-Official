from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from speed.modeling.speed_modeling_common import SpeedContiguousCache, layer_past_len, prefill_layer_indices


def _states(token_count: int) -> tuple[torch.Tensor, torch.Tensor]:
    key = torch.arange(token_count, dtype=torch.float32).view(1, 1, token_count, 1)
    value = key + 100
    return key, value


def test_prefill_layer_indices_respects_lower_cutoff() -> None:
    assert prefill_layer_indices(n_layers=4, mode="lower", k=2) == [0, 1]
    assert prefill_layer_indices(n_layers=4, mode="lower", k=99) == [0, 1, 2, 3]
    assert prefill_layer_indices(n_layers=4, mode="lower", k=0) == []


def test_contiguous_cache_tracks_layer_lengths_independently() -> None:
    cache = SpeedContiguousCache(SimpleNamespace(num_hidden_layers=4), max_cache_len=1, grow_multiple=1)

    key, value = _states(token_count=5)
    cache.update(key, value, layer_idx=0)

    anchor_key, anchor_value = _states(token_count=1)
    cache.update(anchor_key, anchor_value, layer_idx=3)

    assert layer_past_len(cache, 0) == 5
    assert layer_past_len(cache, 1) == 0
    assert layer_past_len(cache, 2) == 0
    assert layer_past_len(cache, 3) == 1


def test_decode_update_extends_upper_layer_without_backfilling_prompt() -> None:
    cache = SpeedContiguousCache(SimpleNamespace(num_hidden_layers=4), max_cache_len=1, grow_multiple=1)

    anchor_key, anchor_value = _states(token_count=1)
    cache.update(anchor_key, anchor_value, layer_idx=3)

    decode_key, decode_value = _states(token_count=2)
    cache.update(decode_key, decode_value, layer_idx=3)

    assert layer_past_len(cache, 3) == 3
    assert layer_past_len(cache, 0) == 0
    assert cache.key_cache[3].shape[2] == 3
