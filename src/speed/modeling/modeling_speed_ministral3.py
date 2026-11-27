# coding=utf-8
"""Compact SPEED Ministral3 text modeling."""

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

_BASE = load_official_modeling("ministral3", "modeling_ministral3.py")

Ministral3PreTrainedModel = _BASE.Ministral3PreTrainedModel
Ministral3ForSequenceClassification = _BASE.Ministral3ForSequenceClassification
Ministral3ForQuestionAnswering = _BASE.Ministral3ForQuestionAnswering
Ministral3ForTokenClassification = _BASE.Ministral3ForTokenClassification


class Ministral3Model(SpeedDecoderModelMixin, _BASE.Ministral3Model):
    pass


class Ministral3ForCausalLM(SpeedCausalLMMixin, _BASE.Ministral3ForCausalLM):
    speed_model_cls = Ministral3Model
    speed_pretrained_cls = Ministral3PreTrainedModel


__all__ = [
    "Ministral3ForCausalLM",
    "Ministral3Model",
    "Ministral3PreTrainedModel",
    "Ministral3ForSequenceClassification",
    "Ministral3ForQuestionAnswering",
    "Ministral3ForTokenClassification",
]
