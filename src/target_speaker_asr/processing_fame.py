"""FAME processor for mixture/enrollment audio and the Qwen tokenizer."""
from pathlib import Path

import numpy as np
from transformers import ProcessorMixin
from transformers.feature_extraction_utils import BatchFeature

from .audio import ENROLLMENT_SAMPLES, SAMPLE_RATE, load_audio
from .configuration_wavlm import WavLMConfig
# Direct dependencies are required by Transformers' local custom-code copier.
from .modeling_wavlm import WavLMPreTrainedModel  # noqa: F401
from .modeling_wavlm_prefix import WavLMPrefixModel  # noqa: F401
from .fame_core import AudioTextCollator


class FameProcessor(ProcessorMixin):
    attributes = ["feature_extractor", "tokenizer"]
    feature_extractor_class = "Wav2Vec2FeatureExtractor"
    tokenizer_class = ("Qwen2Tokenizer", "Qwen2TokenizerFast")

    def __init__(self, feature_extractor, tokenizer, encoder_config=None, stack_factor=4,
                 language="English", max_length=8192, chat_template=None):
        super().__init__(feature_extractor, tokenizer, chat_template=chat_template)
        self.encoder_config = encoder_config or {}
        self.stack_factor = int(stack_factor)
        self.language = language
        self.max_length = int(max_length)
        self.audio_token = tokenizer.audio_token
        self.audio_bos_token = tokenizer.audio_bos_token
        self.audio_eos_token = tokenizer.audio_eos_token
        if feature_extractor.sampling_rate != SAMPLE_RATE or not feature_extractor.do_normalize:
            raise ValueError("FAME requires independently normalized 16 kHz waveforms")

    @property
    def model_input_names(self):
        return ["input_ids", "attention_mask", "input_values", "input_attention_mask",
                "enroll_values", "enroll_attention_mask"]

    @staticmethod
    def _batch(values):
        if isinstance(values, (str, Path, np.ndarray)):
            return [values]
        if not isinstance(values, (list, tuple)) or not values:
            raise ValueError("Audio must be a path, a waveform array, or a nonempty batch")
        if isinstance(values[0], (int, float, np.number)):
            return [np.asarray(values, dtype=np.float32)]
        return list(values)

    @staticmethod
    def _waveform(value, sampling_rate):
        if isinstance(value, (str, Path)):
            return load_audio(value)
        waveform = np.asarray(value, dtype=np.float32)
        if waveform.ndim == 2:
            waveform = waveform.mean(axis=1, dtype=np.float32)
        if waveform.ndim != 1 or not waveform.size or not np.isfinite(waveform).all():
            raise ValueError("Expected finite, nonempty waveform arrays")
        if sampling_rate != SAMPLE_RATE:
            import librosa
            waveform = librosa.resample(waveform, orig_sr=sampling_rate, target_sr=SAMPLE_RATE)
        return np.ascontiguousarray(waveform, dtype=np.float32)

    def __call__(self, audio=None, enrollment=None, sampling_rate=16000,
                 return_tensors="pt", language=None, max_length=None):
        if return_tensors != "pt":
            raise ValueError("FAME currently returns PyTorch tensors; use return_tensors='pt'")
        if not isinstance(sampling_rate, (int, np.integer)) or sampling_rate <= 0:
            raise ValueError("sampling_rate must be a positive integer")
        mixtures, enrollments = self._batch(audio), self._batch(enrollment)
        if len(enrollments) == 1:
            enrollments = enrollments * len(mixtures)
        if len(mixtures) != len(enrollments):
            raise ValueError("Provide one enrollment per mixture, or one shared enrollment")
        items = []
        for mixture, enrollment in zip(mixtures, enrollments):
            enroll = self._waveform(enrollment, sampling_rate)[:ENROLLMENT_SAMPLES].copy()
            enroll = np.pad(enroll, (0, ENROLLMENT_SAMPLES - len(enroll)))
            items.append({"mixture": self._waveform(mixture, sampling_rate), "enroll": enroll,
                          "sample_rate": SAMPLE_RATE, "text": ""})
        collator = AudioTextCollator(self, self.feature_extractor, WavLMConfig(**self.encoder_config),
                                    stack_factor=self.stack_factor, language=language or self.language,
                                    max_length=max_length or self.max_length, training=False)
        result = collator(items)
        result.pop("labels")
        return BatchFeature(data=result, tensor_type=return_tensors)


FameProcessor.register_for_auto_class("AutoProcessor")
