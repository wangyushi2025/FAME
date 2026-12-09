"""FAME target-speaker ASR."""

__version__ = "0.1.0"


def __getattr__(name):
    if name == "TargetSpeakerASR":
        from .api import TargetSpeakerASR
        return TargetSpeakerASR
    raise AttributeError(name)
