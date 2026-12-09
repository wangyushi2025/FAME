# coding=utf-8
"""Enrollment-prefix conditioned WavLM.

The enrollment and mixture waveforms are encoded independently by the same
feature extractor, feature projection, and positional convolution.  Their
representations are concatenated only immediately before the Transformer, so
neither convolution can see samples or feature frames from the other stream.
"""

import torch
import torch.nn as nn

from transformers.integrations.deepspeed import is_deepspeed_zero3_enabled
from transformers.integrations.fsdp import is_fsdp_managed_module
from transformers.modeling_outputs import BaseModelOutput

from .configuration_wavlm import WavLMConfig
from .modeling_wavlm import (
    WavLMAdapter,
    WavLMBaseModelOutput,
    WavLMEncoderLayer,
    WavLMEncoderLayerStableLayerNorm,
    WavLMFeatureEncoder,
    WavLMFeatureProjection,
    WavLMModel,
    WavLMPositionalConvEmbedding,
    WavLMPreTrainedModel,
)


class WavLMPredixEncoder(nn.Module):
    """WavLM encoder that prepends an independently position-encoded prefix."""

    def __init__(self, config: WavLMConfig):
        super().__init__()
        self.config = config
        self.pos_conv_embed = WavLMPositionalConvEmbedding(config)
        self.layer_norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_eps)
        self.dropout = nn.Dropout(config.hidden_dropout)
        layer_class = (
            WavLMEncoderLayerStableLayerNorm
            if config.do_stable_layer_norm
            else WavLMEncoderLayer
        )
        self.layers = nn.ModuleList(
            [
                layer_class(config, has_relative_position_bias=(index == 0))
                for index in range(config.num_hidden_layers)
            ]
        )
        self.gradient_checkpointing = False

    def _run_layer(
        self,
        layer: nn.Module,
        hidden_states: torch.Tensor,
        attention_mask: torch.Tensor,
        position_bias: torch.Tensor | None,
        output_attentions: bool,
        index: int,
    ):
        kwargs = {
            "attention_mask": attention_mask,
            "position_bias": position_bias,
            "output_attentions": output_attentions,
        }
        if not self.config.do_stable_layer_norm:
            kwargs["index"] = index
        return layer(hidden_states, **kwargs)

    def forward(
        self,
        hidden_states: torch.Tensor,
        enroll_states: torch.Tensor,
        attention_mask: torch.Tensor,
        enroll_attention_mask: torch.Tensor,
        output_attentions: bool = False,
        output_hidden_states: bool = False,
        return_dict: bool = True,
    ):
        if hidden_states.shape[0] != enroll_states.shape[0]:
            raise ValueError("Mixture and enrollment batch sizes must match")

        mixture_mask = attention_mask.to(torch.bool)
        enrollment_mask = enroll_attention_mask.to(torch.bool)
        hidden_states = hidden_states.masked_fill(~mixture_mask[:, :, None], 0.0)
        enroll_states = enroll_states.masked_fill(~enrollment_mask[:, :, None], 0.0)

        # These calls deliberately remain separate.  The module/weights are
        # shared, but the convolution receptive fields cannot cross the
        # enrollment/mixture boundary.
        mixture_position = self.pos_conv_embed(hidden_states)
        enrollment_position = self.pos_conv_embed(enroll_states)
        hidden_states = hidden_states + mixture_position
        enroll_states = enroll_states + enrollment_position

        enroll_length = enroll_states.shape[1]
        hidden_states = torch.cat((enroll_states, hidden_states), dim=1)
        combined_mask = torch.cat((enrollment_mask, mixture_mask), dim=1)

        if not self.config.do_stable_layer_norm:
            hidden_states = self.layer_norm(hidden_states)
        hidden_states = self.dropout(hidden_states)

        all_hidden_states = () if output_hidden_states else None
        all_attentions = () if output_attentions else None
        position_bias = None
        synced_gpus = is_deepspeed_zero3_enabled() or is_fsdp_managed_module(self)

        for index, layer in enumerate(self.layers):
            if output_hidden_states:
                # Keep every intermediate representation as the complete
                # [enrollment, mixture] sequence.  Cropping happens only after
                # the final Transformer layer.
                all_hidden_states += (hidden_states,)

            dropout_probability = torch.rand([], device=hidden_states.device)
            skip_layer = (
                self.training
                and index > 0
                and dropout_probability < self.config.layerdrop
            )
            if not skip_layer or synced_gpus:
                layer_outputs = self._run_layer(
                    layer,
                    hidden_states,
                    combined_mask,
                    position_bias,
                    output_attentions,
                    index,
                )
                hidden_states, position_bias = layer_outputs[:2]
            else:
                layer_outputs = (None, None, None)

            if output_attentions:
                attention = None if skip_layer else layer_outputs[2]
                # Attention remains square over the full prefixed sequence, so
                # enrollment and mixture frames participate at every layer.
                all_attentions += (attention,)

        if self.config.do_stable_layer_norm:
            hidden_states = self.layer_norm(hidden_states)

        # Only the target/mixture frames leave the encoder.
        hidden_states = hidden_states[:, enroll_length:]
        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if not return_dict:
            return tuple(
                value
                for value in (hidden_states, all_hidden_states, all_attentions)
                if value is not None
            )
        return BaseModelOutput(
            last_hidden_state=hidden_states,
            hidden_states=all_hidden_states,
            attentions=all_attentions,
        )


class WavLMPredixModel(WavLMPreTrainedModel):
    """WavLM conditioned by a four-second enrollment prefix.

    By default ``enroll_values`` must contain exactly 64,000 samples (four
    seconds at 16 kHz).  A shorter utterance can be right-padded to that length
    and described by ``enroll_attention_mask``.  ``enroll_num_samples`` can be
    overridden for tests or for a different waveform sampling convention.
    """

    def __init__(
        self,
        config: WavLMConfig,
        enroll_num_samples: int | None = None,
    ):
        super().__init__(config)
        self.config = config
        self.enroll_num_samples = (
            int(getattr(config, "enroll_num_samples", 64_000))
            if enroll_num_samples is None
            else int(enroll_num_samples)
        )
        if self.enroll_num_samples <= 0:
            raise ValueError("enroll_num_samples must be positive")
        self.config.enroll_num_samples = self.enroll_num_samples
        self.config.enroll_duration_seconds = 4.0

        # Each component is instantiated once and called once per stream.  This
        # gives true weight sharing without concatenating either convolution's
        # input.
        self.feature_extractor = WavLMFeatureEncoder(config)
        self.feature_projection = WavLMFeatureProjection(config)
        if config.mask_time_prob > 0.0 or config.mask_feature_prob > 0.0:
            self.masked_spec_embed = nn.Parameter(
                torch.empty(config.hidden_size).uniform_()
            )
        self.encoder = WavLMPredixEncoder(config)
        self.adapter = WavLMAdapter(config) if config.add_adapter else None
        self.post_init()

    def freeze_feature_encoder(self):
        self.feature_extractor._freeze_parameters()

    def _mask_hidden_states(self, *args, **kwargs):
        # Keep masking behavior checkpoint-compatible with the base WavLM.  It
        # is applied to mixture features only; enrollment remains a clean cue.
        return WavLMModel._mask_hidden_states(self, *args, **kwargs)

    def _validate_inputs(
        self,
        input_values: torch.Tensor,
        enroll_values: torch.Tensor,
        attention_mask: torch.Tensor | None,
        enroll_attention_mask: torch.Tensor | None,
    ):
        if input_values.ndim != 2:
            raise ValueError(
                f"input_values must be [B, T_mix], got {tuple(input_values.shape)}"
            )
        if enroll_values.ndim == 1:
            enroll_values = enroll_values.unsqueeze(0)
        if enroll_values.ndim != 2:
            raise ValueError(
                "enroll_values must be [B, T_enroll] or [T_enroll], got "
                f"{tuple(enroll_values.shape)}"
            )
        if enroll_values.shape[1] != self.enroll_num_samples:
            raise ValueError(
                "enroll_values must be a four-second, right-padded waveform: "
                f"expected {self.enroll_num_samples} samples, got "
                f"{enroll_values.shape[1]}"
            )

        batch_size = input_values.shape[0]
        if attention_mask is None:
            attention_mask = torch.ones_like(input_values, dtype=torch.long)
        elif attention_mask.shape != input_values.shape:
            raise ValueError(
                f"attention_mask must have shape {tuple(input_values.shape)}, "
                f"got {tuple(attention_mask.shape)}"
            )

        if enroll_attention_mask is None:
            enroll_attention_mask = torch.ones_like(enroll_values, dtype=torch.long)
        elif enroll_attention_mask.ndim == 1:
            enroll_attention_mask = enroll_attention_mask.unsqueeze(0)
        if enroll_attention_mask.shape != enroll_values.shape:
            raise ValueError(
                "enroll_attention_mask must match enroll_values, got "
                f"{tuple(enroll_attention_mask.shape)} and "
                f"{tuple(enroll_values.shape)}"
            )

        if enroll_values.shape[0] == 1 and batch_size > 1:
            enroll_values = enroll_values.expand(batch_size, -1).contiguous()
            enroll_attention_mask = enroll_attention_mask.expand(
                batch_size, -1
            ).contiguous()
        elif enroll_values.shape[0] != batch_size:
            raise ValueError(
                f"enrollment batch must be 1 or {batch_size}, got "
                f"{enroll_values.shape[0]}"
            )
        if not torch.all(enroll_attention_mask.to(torch.bool).any(dim=-1)):
            raise ValueError("Every enrollment item must contain valid samples")
        return (
            enroll_values,
            attention_mask,
            enroll_attention_mask,
        )

    def _extract_stream(
        self,
        values: torch.Tensor,
        sample_attention_mask: torch.Tensor,
    ):
        extract_features = self.feature_extractor(values).transpose(1, 2)
        feature_attention_mask = self._get_feature_vector_attention_mask(
            extract_features.shape[1], sample_attention_mask, add_adapter=False
        )
        hidden_states, normalized_features = self.feature_projection(extract_features)
        return hidden_states, normalized_features, feature_attention_mask

    def forward(
        self,
        input_values: torch.Tensor,
        enroll_values: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        enroll_attention_mask: torch.Tensor | None = None,
        mask_time_indices: torch.Tensor | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        **kwargs,
    ) -> tuple | WavLMBaseModelOutput:
        """Extract enrollment-conditioned target representations.

        Args:
            input_values: Mixture waveforms, ``[B, T_mix]``.
            enroll_values: Four-second enrollment waveforms, ``[B, 64000]``
                at 16 kHz. A single item may be broadcast over the batch.
            attention_mask: Valid mixture waveform samples.
            enroll_attention_mask: Valid enrollment samples, useful when a
                shorter enrollment has been right-padded to four seconds.

        Returns:
            ``last_hidden_state`` with mixture feature-frame length only,
            ``[B, T_mix_features, hidden_size]``.
        """
        output_attentions = (
            output_attentions
            if output_attentions is not None
            else self.config.output_attentions
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        return_dict = return_dict if return_dict is not None else self.config.return_dict

        enroll_values, attention_mask, enroll_attention_mask = self._validate_inputs(
            input_values,
            enroll_values,
            attention_mask,
            enroll_attention_mask,
        )

        hidden_states, extract_features, feature_attention_mask = self._extract_stream(
            input_values, attention_mask
        )
        enroll_states, _, enroll_feature_attention_mask = self._extract_stream(
            enroll_values, enroll_attention_mask
        )
        hidden_states = self._mask_hidden_states(
            hidden_states,
            mask_time_indices=mask_time_indices,
            attention_mask=feature_attention_mask,
        )

        encoder_outputs = self.encoder(
            hidden_states=hidden_states,
            enroll_states=enroll_states,
            attention_mask=feature_attention_mask,
            enroll_attention_mask=enroll_feature_attention_mask,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )
        hidden_states = encoder_outputs[0]
        if self.adapter is not None:
            hidden_states = self.adapter(hidden_states)

        if not return_dict:
            return (hidden_states, extract_features) + encoder_outputs[1:]
        return WavLMBaseModelOutput(
            last_hidden_state=hidden_states,
            extract_features=extract_features,
            hidden_states=encoder_outputs.hidden_states,
            attentions=encoder_outputs.attentions,
        )


# Correctly-spelled alias for callers that prefer "prefix" terminology.  The
# requested Predix name remains canonical for checkpoint architecture names.
WavLMPrefixModel = WavLMPredixModel


__all__ = ["WavLMPredixEncoder", "WavLMPredixModel", "WavLMPrefixModel"]


class WavLMPrefixModel(WavLMPredixModel):
    """Checkpoint-compatible public enrollment-prefix model class."""
