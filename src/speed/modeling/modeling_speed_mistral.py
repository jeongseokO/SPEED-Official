# coding=utf-8
"""Compact SPEED Mistral modeling."""

from __future__ import annotations

import sys
from pathlib import Path

_SPEED_MODELING_DIR = Path(__file__).resolve().parent
for _path in (_SPEED_MODELING_DIR, _SPEED_MODELING_DIR.parent):
    if str(_path) not in sys.path:
        sys.path.insert(0, str(_path))

from speed_decoder_modeling import (  # noqa: E402
    SpeedCausalLMMixin,
    SpeedDecoderModelMixin,
    load_official_modeling,
)

_BASE = load_official_modeling("mistral", "modeling_mistral.py")

MistralPreTrainedModel = _BASE.MistralPreTrainedModel
MistralForSequenceClassification = _BASE.MistralForSequenceClassification
MistralForQuestionAnswering = _BASE.MistralForQuestionAnswering
MistralForTokenClassification = _BASE.MistralForTokenClassification


class MistralModel(SpeedDecoderModelMixin, _BASE.MistralModel):
    pass


class MistralForCausalLM(SpeedCausalLMMixin, _BASE.MistralForCausalLM):
    speed_model_cls = MistralModel
    speed_pretrained_cls = MistralPreTrainedModel


__all__ = [
    "MistralForCausalLM",
    "MistralModel",
    "MistralPreTrainedModel",
    "MistralForSequenceClassification",
    "MistralForQuestionAnswering",
    "MistralForTokenClassification",
]
