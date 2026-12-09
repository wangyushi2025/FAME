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


class QwenTextDecoder(Qwen3ASRThinkerForConditionalGeneration):
    """Preserve upstream forward, RoPE, caching and generation methods verbatim."""

    def __init__(self, config):
        Qwen3ASRPreTrainedModelForConditionalGeneration.__init__(self, config)
        self.audio_tower = torch.nn.Identity()
        self.vocab_size = config.text_config.vocab_size
        self.model = Qwen3ASRThinkerTextModel._from_config(config.text_config)
        self.lm_head = torch.nn.Linear(config.text_config.hidden_size,
                                      config.text_config.vocab_size, bias=False)
        self.pad_token_id = config.pad_token_id if config.pad_token_id is not None else -1
        self.rope_deltas = None
        self.post_init()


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
