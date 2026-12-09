"""Checkpoint-compatible enrollment-prefix WavLM, projector and Qwen decoding.

Adapted from the checkpoint-111000 experiment; training entry points removed.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from transformers import Wav2Vec2FeatureExtractor

from .configuration_wavlm import WavLMConfig
from .modeling_wavlm_prefix import WavLMPrefixModel

SAMPLE_RATE = 16_000




def disable_wavlm_config_augmentation(config):
    """Disable stochastic paths before constructing an inference encoder."""
    for name in (
        'apply_spec_augment',
        'activation_dropout',
        'attention_dropout',
        'feat_extract_dropout',
        'feat_proj_dropout',
        'feat_quantizer_dropout',
        'final_dropout',
        'hidden_dropout',
        'layerdrop',
        'mask_channel_prob',
        'mask_feature_prob',
        'mask_time_prob',
    ):
        if hasattr(config, name):
            setattr(config, name, False if name == 'apply_spec_augment' else 0.0)


def disable_wavlm_augmentation(wavlm):
    """Disable every stochastic WavLM dropout/masking path."""
    disable_wavlm_config_augmentation(wavlm.config)
    for module in wavlm.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0


def wavlm_feature_length(length, config: WavLMConfig):
    """Exact valid output length of the local WavLM convolutional frontend."""
    for kernel, stride in zip(config.conv_kernel, config.conv_stride):
        length = torch.div(length - kernel, stride, rounding_mode='floor') + 1
    if config.add_adapter:
        for _ in range(config.num_adapter_layers):
            length = torch.div(
                length + 2 - config.adapter_kernel_size,
                config.adapter_stride,
                rounding_mode='floor',
            ) + 1
    return length


def projected_length(sample_length, config: WavLMConfig, stack_factor: int):
    encoded = wavlm_feature_length(torch.as_tensor(sample_length), config)
    return torch.div(encoded + stack_factor - 1, stack_factor, rounding_mode='floor')


@dataclass(frozen=True)
class ProjectorConfig:
    wavlm_dim: int
    projector_dim: int
    llm_dim: int
    stack_factor: int = 4


class FrameStackProjector(nn.Module):
    """AuT-style LN/proj/GELU/proj with non-overlapping temporal stacking."""

    def __init__(self, config: ProjectorConfig, initializer_range: float = 0.02):
        super().__init__()
        if config.stack_factor <= 0:
            raise ValueError('stack_factor must be positive')
        self.config = config
        self.ln_post = nn.LayerNorm(config.wavlm_dim)
        self.proj1 = nn.Linear(config.wavlm_dim * config.stack_factor, config.projector_dim)
        self.act = nn.GELU()
        self.proj2 = nn.Linear(config.projector_dim, config.llm_dim)
        self.apply(lambda module: self._init(module, initializer_range))

    @staticmethod
    def _init(module, std):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, hidden_states, attention_mask):
        if hidden_states.ndim != 3 or attention_mask.shape != hidden_states.shape[:2]:
            raise ValueError('Expected hidden_states [B,T,H] and attention_mask [B,T]')
        hidden_states = self.ln_post(hidden_states)
        # A partially filled final stack must not consume representations from
        # right-padding positions (LayerNorm bias can make padded zeros nonzero).
        hidden_states = hidden_states.masked_fill(~attention_mask[..., None], 0.0)
        factor = self.config.stack_factor
        padding = (-hidden_states.shape[1]) % factor
        if padding:
            hidden_states = F.pad(hidden_states, (0, 0, 0, padding))
            attention_mask = F.pad(attention_mask, (0, padding), value=0)
        batch, time, hidden = hidden_states.shape
        hidden_states = hidden_states.reshape(batch, time // factor, hidden * factor)
        attention_mask = attention_mask.reshape(batch, time // factor, factor).any(dim=-1)
        hidden_states = self.proj2(self.act(self.proj1(hidden_states)))
        # Keep padded tokens exactly zero so they cannot leak through masked_scatter.
        hidden_states = hidden_states.masked_fill(~attention_mask[..., None], 0.0)
        return hidden_states, attention_mask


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


class TargetSpeakerWavLMASR(nn.Module):
    def __init__(self, thinker, wavlm, projector, eos_token_ids, pad_token_id):
        super().__init__()
        if isinstance(eos_token_ids, int):
            eos_token_ids = [eos_token_ids]
        self.eos_token_ids = tuple(int(token) for token in eos_token_ids)
        if not self.eos_token_ids:
            raise ValueError('At least one generation EOS token is required')
        self.pad_token_id = int(pad_token_id)
        self.thinker = thinker
        self.wavlm = wavlm
        self.projector = projector
        self.thinker.requires_grad_(False)
        self.wavlm.requires_grad_(False)
        self.projector.requires_grad_(False)
        self.thinker.config.use_cache = False



    def audio_features(self, input_values, input_attention_mask,
                       enroll_values, enroll_attention_mask):
        wavlm_parameter = next(self.wavlm.parameters())
        input_values = input_values.to(wavlm_parameter.device, wavlm_parameter.dtype)
        input_attention_mask = input_attention_mask.to(wavlm_parameter.device)
        enroll_values = enroll_values.to(wavlm_parameter.device, wavlm_parameter.dtype)
        enroll_attention_mask = enroll_attention_mask.to(wavlm_parameter.device)
        encoded = self.wavlm(
            input_values=input_values,
            enroll_values=enroll_values,
            attention_mask=input_attention_mask,
            enroll_attention_mask=enroll_attention_mask,
            return_dict=True,
        ).last_hidden_state
        encoded_lengths = wavlm_feature_length(input_attention_mask.sum(-1), self.wavlm.config)
        steps = torch.arange(encoded.shape[1], device=encoded.device)
        encoded_mask = steps[None, :] < encoded_lengths[:, None]
        projector_dtype = next(self.projector.parameters()).dtype
        return self.projector(encoded.to(projector_dtype), encoded_mask)

    def embeds(self, input_ids, input_values, input_attention_mask,
               enroll_values, enroll_attention_mask):
        projected, projected_mask = self.audio_features(
            input_values, input_attention_mask, enroll_values, enroll_attention_mask
        )
        slots = input_ids.eq(self.thinker.config.audio_token_id)
        expected = slots.sum(-1)
        actual = projected_mask.sum(-1).to(expected.device)
        if not torch.equal(expected, actual):
            raise ValueError(f'Audio token counts do not match projector output: {expected=} {actual=}')
        embeddings = self.thinker.get_input_embeddings()(input_ids)
        features = projected[projected_mask].to(embeddings.dtype)
        return embeddings.masked_scatter(slots[..., None].expand_as(embeddings), features)


    @torch.no_grad()
    def transcribe(self, batch, max_new_tokens=256, repetition_penalty=1.05):
        embeddings = self.embeds(
            batch['input_ids'], batch['input_values'], batch['input_attention_mask'],
            batch['enroll_values'], batch['enroll_attention_mask'],
        )
        generated = self.thinker.generate(
            input_ids=batch['input_ids'],
            inputs_embeds=embeddings,
            attention_mask=batch['attention_mask'],
            max_new_tokens=max_new_tokens,
            eos_token_id=list(self.eos_token_ids),
            pad_token_id=self.pad_token_id,
            do_sample=False,
            repetition_penalty=repetition_penalty,
            use_cache=True,
        )
        return generated[:, batch['input_ids'].shape[1]:]
