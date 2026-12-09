# coding=utf-8
"""Public prefix-model module.

The initial implementation was created in ``model_predix.py`` using the
requested filename at that time.  Keep that module checkpoint-compatible while
providing the correctly spelled import path used by training code.
"""

from .model_predix import WavLMPredixEncoder, WavLMPredixModel

WavLMPrefixEncoder = WavLMPredixEncoder


class WavLMPrefixModel(WavLMPredixModel):
    """Correctly named public class for enrollment-prefix WavLM."""

__all__ = [
    "WavLMPrefixEncoder",
    "WavLMPrefixModel",
    "WavLMPredixEncoder",
    "WavLMPredixModel",
]
