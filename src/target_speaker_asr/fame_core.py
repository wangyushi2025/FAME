"""Compatibility imports; implementation lives in the three native modules."""
from .configuration_fame import WavLMConfig, wavlm_feature_length, projected_length
from .modeling_fame import (WavLMPrefixModel, FrameStackProjector, ProjectorConfig, TargetSpeakerWavLMASR, disable_wavlm_augmentation, disable_wavlm_config_augmentation)
from .processing_fame import SAMPLE_RATE, AudioTextCollator
