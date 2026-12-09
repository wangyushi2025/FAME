# Copyright 2026 The Alibaba Qwen team.
# Licensed under Apache-2.0. Constructor adapted from Qwen3-ASR 0.0.6.
"""Qwen's original text/generation implementation without its unused audio tower."""
import json
from pathlib import Path

import torch
from qwen_asr.core.transformers_backend.configuration_qwen3_asr import Qwen3ASRConfig
from qwen_asr.core.transformers_backend.modeling_qwen3_asr import (
    Qwen3ASRPreTrainedModelForConditionalGeneration,
    Qwen3ASRThinkerForConditionalGeneration,
    Qwen3ASRThinkerTextModel,
)
from transformers import GenerationConfig




def load_text_decoder(directory, dtype):
    directory = Path(directory)
    config = Qwen3ASRConfig.from_dict(json.loads((directory / "config.json").read_text()))
    model = QwenTextDecoder.from_pretrained(
        str(directory), config=config.thinker_config, dtype=dtype,
        attn_implementation="sdpa", local_files_only=True,
    )
    generation = GenerationConfig.from_pretrained(str(directory), local_files_only=True)
    model.generation_config = generation
    return model, generation

from .modeling_fame import QwenTextDecoder
