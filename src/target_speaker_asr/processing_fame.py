from __future__ import annotations

"""Audio preparation shared by the Python API and CLI."""
from pathlib import Path

import numpy as np
import soundfile as sf

SAMPLE_RATE = 16_000
ENROLLMENT_SAMPLES = 4 * SAMPLE_RATE


def load_audio(path: str | Path) -> np.ndarray:
    waveform, sample_rate = sf.read(path, dtype="float32", always_2d=False)
    if waveform.ndim == 2:
        waveform = waveform.mean(axis=1, dtype=np.float32)
    if waveform.ndim != 1 or not waveform.size or not np.isfinite(waveform).all():
        raise ValueError(f"Expected finite, nonempty audio: {path}")
    if int(sample_rate) != SAMPLE_RATE:
        import librosa
        waveform = librosa.resample(waveform, orig_sr=int(sample_rate), target_sr=SAMPLE_RATE)
    return np.ascontiguousarray(waveform, dtype=np.float32)


def prepare_item(audio: str | Path, enrollment: str | Path) -> dict:
    enroll = load_audio(enrollment)[:ENROLLMENT_SAMPLES].copy()
    if len(enroll) < ENROLLMENT_SAMPLES:
        enroll = np.pad(enroll, (0, ENROLLMENT_SAMPLES - len(enroll)))
    return {"mixture": load_audio(audio), "enroll": enroll,
            "sample_rate": SAMPLE_RATE, "text": ""}

import torch
from .configuration_fame import WavLMConfig, projected_length

class AudioTextCollator:
    def __init__(self, processor, waveform_feature_extractor, wavlm_config,
                 stack_factor=4, language='English',
                 max_length=8192, training=True):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.waveform_feature_extractor = waveform_feature_extractor
        self.wavlm_config = wavlm_config
        self.stack_factor = stack_factor
        self.max_length = max_length
        self.training = training
        prompt = processor.apply_chat_template([
            {'role': 'system', 'content': ''},
            {'role': 'user', 'content': [{'type': 'audio', 'audio': ''}]},
        ], tokenize=False, add_generation_prompt=True)
        self.prompt = prompt + f'language {language}<asr_text>'
        self.audio_token = processor.audio_token
        if self.prompt.count(self.audio_token) != 1:
            raise ValueError('Expected exactly one audio placeholder in Qwen prompt')
        self.audio_id = self.tokenizer.convert_tokens_to_ids(self.audio_token)
        self.end_id = self.tokenizer.convert_tokens_to_ids('<|im_end|>')
        if self.end_id is None or self.end_id == self.tokenizer.unk_token_id:
            raise ValueError('Qwen tokenizer must contain <|im_end|>')

    def _normalize_waveform(self, waveform):
        """Apply zero-mean/unit-variance normalization to one waveform only."""
        normalized = self.waveform_feature_extractor(
            waveform,
            sampling_rate=SAMPLE_RATE,
            return_tensors='np',
        )['input_values'][0]
        normalized = np.asarray(normalized, dtype=np.float32)
        if normalized.shape != waveform.shape or not np.isfinite(normalized).all():
            raise ValueError('Feature extractor returned an invalid normalized waveform')
        return np.ascontiguousarray(normalized)

    def __call__(self, items):
        ids, labels, mixtures, enrollments, audio_lengths = [], [], [], [], []
        for item in items:
            mixture = np.asarray(item['mixture'], dtype=np.float32)
            enroll = np.asarray(item['enroll'], dtype=np.float32)
            if (item['sample_rate'] != SAMPLE_RATE or mixture.ndim != 1 or
                    enroll.ndim != 1 or not mixture.size or not enroll.size or
                    not np.isfinite(mixture).all() or not np.isfinite(enroll).all()):
                raise ValueError('Expected finite, nonempty mono 16 kHz mixture/enrollment')
            if len(enroll) != 4 * SAMPLE_RATE:
                raise ValueError('Enrollment must be exactly four seconds')
            # Normalize before batch padding so every recording has independent
            # zero-mean/unit-variance statistics.
            mixture = self._normalize_waveform(mixture)
            enroll = self._normalize_waveform(enroll)
            n_audio = int(projected_length(len(mixture), self.wavlm_config, self.stack_factor))
            if n_audio <= 0:
                raise ValueError('Waveform is too short for the WavLM frontend')
            prompt = self.prompt.replace(self.audio_token, self.audio_token * n_audio)
            prefix = self.tokenizer.encode(prompt, add_special_tokens=False)
            if prefix.count(self.audio_id) != n_audio:
                raise ValueError('Audio placeholder tokenization mismatch')
            answer = self.tokenizer.encode(item['text'], add_special_tokens=False) if self.training else []
            if any(token in self.tokenizer.all_special_ids for token in answer):
                raise ValueError('Transcript contains model control tokens')
            if self.training:
                answer += [self.end_id]
            sequence = prefix + answer
            if len(sequence) > self.max_length:
                raise ValueError(f'Sequence has {len(sequence)} tokens > max_length={self.max_length}')
            ids.append(torch.tensor(sequence, dtype=torch.long))
            labels.append(torch.tensor([-100] * len(prefix) + answer, dtype=torch.long))
            mixtures.append(torch.from_numpy(mixture))
            enrollments.append(torch.from_numpy(enroll))
            audio_lengths.append(len(mixture))

        token_width = max(map(len, ids))
        audio_width = max(audio_lengths)
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = self.end_id
        input_ids = torch.full((len(items), token_width), pad_id, dtype=torch.long)
        attention_mask = torch.zeros_like(input_ids)
        targets = torch.full_like(input_ids, -100)
        input_values = torch.zeros((len(items), audio_width), dtype=torch.float32)
        input_attention_mask = torch.zeros((len(items), audio_width), dtype=torch.long)
        enroll_values = torch.stack(enrollments)
        enroll_attention_mask = torch.ones_like(enroll_values, dtype=torch.long)
        for row, (sequence, label, mixture) in enumerate(zip(ids, labels, mixtures)):
            start = 0 if self.training else token_width - len(sequence)
            input_ids[row, start:start + len(sequence)] = sequence
            attention_mask[row, start:start + len(sequence)] = 1
            targets[row, start:start + len(sequence)] = label
            input_values[row, :len(mixture)] = mixture
            input_attention_mask[row, :len(mixture)] = 1
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': targets,
            'input_values': input_values,
            'input_attention_mask': input_attention_mask,
            'enroll_values': enroll_values,
            'enroll_attention_mask': enroll_attention_mask,
        }


"""FAME processor for mixture/enrollment audio and the Qwen tokenizer."""
from pathlib import Path

import numpy as np
from transformers import ProcessorMixin
from transformers.feature_extraction_utils import BatchFeature

# Direct dependencies are required by Transformers' local custom-code copier.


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
