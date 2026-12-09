"""FAME target-speaker ASR."""

__version__ = "0.2.1"


def __getattr__(name):
    if name == "FameConfig":
        from .configuration_fame import FameConfig
        return FameConfig
    if name == "FameForConditionalGeneration":
        from .modeling_fame import FameForConditionalGeneration
        return FameForConditionalGeneration
    if name == "FameProcessor":
        from .processing_fame import FameProcessor
        return FameProcessor
    if name == "TargetSpeakerASR":
        from .api import TargetSpeakerASR
        return TargetSpeakerASR
    raise AttributeError(name)
