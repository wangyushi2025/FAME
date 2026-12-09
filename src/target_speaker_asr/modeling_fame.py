"""Unified Transformers model; weights cover the complete FAME architecture."""
from contextlib import nullcontext

import torch
from transformers import GenerationMixin, PreTrainedModel

from .configuration_fame import FameConfig
# Transformers 4.57 copies only direct relative imports for local custom-code
# loading. Declare transitive modules here so a fresh offline cache works too.
from .configuration_wavlm import WavLMConfig  # noqa: F401
from .modeling_wavlm import WavLMPreTrainedModel  # noqa: F401
from .fame_core import (FrameStackProjector, ProjectorConfig, TargetSpeakerWavLMASR,
                        disable_wavlm_augmentation, disable_wavlm_config_augmentation)
from .modeling_wavlm_prefix import WavLMPrefixModel
from .qwen_decoder import QwenTextDecoder


class FameForConditionalGeneration(PreTrainedModel, GenerationMixin):
    config_class = FameConfig
    base_model_prefix = "fame"
    main_input_name = "input_ids"
    _supports_sdpa = True
    _keep_in_fp32_modules_strict = ["audio_encoder", "projector"]
    _no_split_modules = ["WavLMPrefixModel", "FrameStackProjector", "QwenTextDecoder"]

    def __init__(self, config):
        super().__init__(config)
        # Register the BF16 language component first so HF save_pretrained records
        # BF16 as the default dtype, while strict modules retain their FP32 weights.
        self.language_model = QwenTextDecoder._from_config(config.decoder_config)
        self.language_model.to(dtype=config.dtype or torch.bfloat16)
        disable_wavlm_config_augmentation(config.encoder_config)
        self.audio_encoder = WavLMPrefixModel(config.encoder_config).float()
        disable_wavlm_augmentation(self.audio_encoder)
        self.projector = FrameStackProjector(ProjectorConfig(**config.projector_config)).float()
        self.language_model.config.use_cache = False
        self.post_init()

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        # HF's default FP32 loading would upcast the original BF16 language weights.
        # The config plus strict FP32 modules preserve mixed component precision.
        if kwargs.get("dtype") is None and kwargs.get("torch_dtype") is None:
            kwargs["dtype"] = "auto"
        return super().from_pretrained(*args, **kwargs)

    @property
    def wavlm(self):
        return self.audio_encoder

    @property
    def thinker(self):
        return self.language_model

    @property
    def eos_token_ids(self):
        value = self.generation_config.eos_token_id
        if value is None:
            value = self.config.eos_token_id
        return (value,) if isinstance(value, int) else tuple(value)

    @property
    def pad_token_id(self):
        return self.generation_config.pad_token_id

    def get_input_embeddings(self):
        return self.language_model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.language_model.set_input_embeddings(value)

    def get_output_embeddings(self):
        return self.language_model.lm_head

    def set_output_embeddings(self, value):
        self.language_model.lm_head = value

    audio_features = TargetSpeakerWavLMASR.audio_features
    embeds = TargetSpeakerWavLMASR.embeds

    def _audio_autocast(self):
        parameter = next(self.language_model.parameters())
        if parameter.device.type == "cuda" and parameter.dtype != torch.float32:
            return torch.autocast("cuda", dtype=parameter.dtype)
        return nullcontext()

    def forward(self, input_ids=None, attention_mask=None, input_values=None,
                input_attention_mask=None, enroll_values=None, enroll_attention_mask=None,
                labels=None, **kwargs):
        with self._audio_autocast():
            embeddings = self.embeds(input_ids, input_values, input_attention_mask,
                                     enroll_values, enroll_attention_mask)
            return self.language_model(input_ids=input_ids, inputs_embeds=embeddings,
                                       attention_mask=attention_mask, labels=labels, **kwargs)

    @torch.no_grad()
    def generate(self, input_ids=None, attention_mask=None, input_values=None,
                 input_attention_mask=None, enroll_values=None, enroll_attention_mask=None,
                 generation_config=None, **kwargs):
        """Return prompt + generated IDs, following Transformers generate semantics."""
        kwargs.setdefault("use_cache", True)
        with self._audio_autocast():
            embeddings = self.embeds(input_ids, input_values, input_attention_mask,
                                     enroll_values, enroll_attention_mask)
            return self.language_model.generate(
                input_ids=input_ids, inputs_embeds=embeddings, attention_mask=attention_mask,
                generation_config=generation_config or self.generation_config, **kwargs)

    @torch.no_grad()
    def transcribe(self, batch, max_new_tokens=256, repetition_penalty=1.05):
        names = ("input_ids", "attention_mask", "input_values", "input_attention_mask",
                 "enroll_values", "enroll_attention_mask")
        ids = self.generate(**{name: batch[name] for name in names},
                            max_new_tokens=max_new_tokens, repetition_penalty=repetition_penalty,
                            eos_token_id=list(self.eos_token_ids), pad_token_id=self.pad_token_id,
                            do_sample=False, use_cache=True)
        return ids[:, batch["input_ids"].shape[1]:]


FameForConditionalGeneration.register_for_auto_class("AutoModel")
