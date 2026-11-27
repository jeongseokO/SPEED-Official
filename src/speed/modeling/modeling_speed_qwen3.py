# coding=utf-8
"""Compact SPEED Qwen3 modeling."""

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

_BASE = load_official_modeling("qwen3", "modeling_qwen3.py")

Qwen3PreTrainedModel = _BASE.Qwen3PreTrainedModel
Qwen3ForSequenceClassification = _BASE.Qwen3ForSequenceClassification
Qwen3ForQuestionAnswering = _BASE.Qwen3ForQuestionAnswering
Qwen3ForTokenClassification = _BASE.Qwen3ForTokenClassification


class Qwen3Model(SpeedDecoderModelMixin, _BASE.Qwen3Model):
    pass


class Qwen3ForCausalLM(SpeedCausalLMMixin, _BASE.Qwen3ForCausalLM):
    speed_model_cls = Qwen3Model
    speed_pretrained_cls = Qwen3PreTrainedModel


__all__ = [
    "Qwen3ForCausalLM",
    "Qwen3Model",
    "Qwen3PreTrainedModel",
    "Qwen3ForSequenceClassification",
    "Qwen3ForQuestionAnswering",
    "Qwen3ForTokenClassification",
]
