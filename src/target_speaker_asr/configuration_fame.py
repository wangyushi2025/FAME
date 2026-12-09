"""Unified Transformers configuration for the complete FAME audio-language model."""
from transformers import PretrainedConfig
from qwen_asr.core.transformers_backend.configuration_qwen3_asr import Qwen3ASRThinkerConfig

from .configuration_wavlm import WavLMConfig


class FameConfig(PretrainedConfig):
    model_type = "fame"
    is_composition = True
    sub_configs = {"encoder_config": WavLMConfig, "decoder_config": Qwen3ASRThinkerConfig}

    def __init__(self, encoder_config=None, decoder_config=None, projector_config=None,
                 sample_rate=16000, enrollment_samples=64000, language="English", **kwargs):
        kwargs.setdefault("tie_word_embeddings", False)
        kwargs.setdefault("dtype", "bfloat16")
        super().__init__(**kwargs)
        self.encoder_config = (encoder_config if isinstance(encoder_config, WavLMConfig)
                               else WavLMConfig(**(encoder_config or {})))
        self.decoder_config = (decoder_config if isinstance(decoder_config, Qwen3ASRThinkerConfig)
                               else Qwen3ASRThinkerConfig(**(decoder_config or {})))
        self.projector_config = projector_config or {
            "wavlm_dim": self.encoder_config.hidden_size,
            "projector_dim": self.encoder_config.hidden_size,
            "llm_dim": self.decoder_config.text_config.hidden_size, "stack_factor": 4,
        }
        self.sample_rate = int(sample_rate)
        self.enrollment_samples = int(enrollment_samples)
        self.language = language
        if self.sample_rate != 16000 or self.enrollment_samples != 64000:
            raise ValueError("This FAME architecture requires 16 kHz audio and four-second enrollment")
        if self.projector_config["wavlm_dim"] != self.encoder_config.hidden_size:
            raise ValueError("Encoder/projector hidden dimensions do not match")
        if self.projector_config["llm_dim"] != self.decoder_config.text_config.hidden_size:
            raise ValueError("Projector/decoder hidden dimensions do not match")

    def get_text_config(self, decoder=False):
        return self.decoder_config.text_config


FameConfig.register_for_auto_class("AutoConfig")
