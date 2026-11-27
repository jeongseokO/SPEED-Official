# coding=utf-8
"""Compact SPEED Llama modeling."""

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

_BASE = load_official_modeling("llama", "modeling_llama.py")

LlamaPreTrainedModel = _BASE.LlamaPreTrainedModel
LlamaForSequenceClassification = _BASE.LlamaForSequenceClassification
LlamaForQuestionAnswering = _BASE.LlamaForQuestionAnswering
LlamaForTokenClassification = _BASE.LlamaForTokenClassification


class LlamaModel(SpeedDecoderModelMixin, _BASE.LlamaModel):
    pass


class LlamaForCausalLM(SpeedCausalLMMixin, _BASE.LlamaForCausalLM):
    speed_model_cls = LlamaModel
    speed_pretrained_cls = LlamaPreTrainedModel


__all__ = [
    "LlamaForCausalLM",
    "LlamaModel",
    "LlamaPreTrainedModel",
    "LlamaForSequenceClassification",
    "LlamaForQuestionAnswering",
    "LlamaForTokenClassification",
]
