# coding=utf-8
"""Compact SPEED Mistral3 multimodal modeling.

SPEED operates on the text decoder. The vision tower and projector remain the
official Mistral3 modules, while the nested Ministral3 language model gets the
SPEED segmented prefill/decode methods.
"""

from __future__ import annotations

import sys
from pathlib import Path

_SPEED_MODELING_DIR = Path(__file__).resolve().parent
for _path in (_SPEED_MODELING_DIR, _SPEED_MODELING_DIR.parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from speed_decoder_modeling import SpeedCausalLMMixin, load_official_modeling  # noqa: E402
from modeling_speed_ministral3 import Ministral3Model as SpeedMinistral3Model  # noqa: E402

_BASE = load_official_modeling("mistral3", "modeling_mistral3.py")

Mistral3PreTrainedModel = _BASE.Mistral3PreTrainedModel


class Mistral3Model(_BASE.Mistral3Model):
    def __init__(self, config):
        super().__init__(config)
        self.language_model = SpeedMinistral3Model(config.text_config)

    def speed_forward(self, *args, **kwargs):
        return self.language_model.speed_forward(*args, **kwargs)

    def speed_prefill_cache(self, *args, **kwargs):
        return self.language_model.speed_prefill_cache(*args, **kwargs)

    def speed_prefill_inputs(self, *args, **kwargs):
        return self.language_model.speed_prefill_inputs(*args, **kwargs)

    def speed_forward_assistant(self, *args, **kwargs):
        return self.language_model.speed_forward_assistant(*args, **kwargs)


class Mistral3ForConditionalGeneration(SpeedCausalLMMixin, _BASE.Mistral3ForConditionalGeneration):
    speed_model_cls = Mistral3Model
    speed_pretrained_cls = Mistral3PreTrainedModel

    @classmethod
    def _speed_vocab_size_from_config(cls, config) -> int:
        return int(config.text_config.vocab_size)

    @classmethod
    def _speed_hidden_size_from_config(cls, config) -> int:
        return int(config.text_config.hidden_size)

    @property
    def language_model(self):
        return self.model.language_model

    @property
    def vision_tower(self):
        return self.model.vision_tower

    @property
    def multi_modal_projector(self):
        return self.model.multi_modal_projector


__all__ = [
    "Mistral3Model",
    "Mistral3PreTrainedModel",
    Mistral3ForConditionalGeneration.__name__,
]
