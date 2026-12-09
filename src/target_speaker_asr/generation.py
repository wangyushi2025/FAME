"""Duration-based output budget, independent of reference transcripts."""
import math


def generation_budget(seconds, maximum=1024, tokens_per_second=8.0, minimum=128, margin=64):
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Audio duration must be finite and positive")
    if not 1 <= maximum <= 1024 or not 1 <= minimum <= maximum:
        raise ValueError("Require 1 <= minimum <= maximum <= 1024")
    if not math.isfinite(tokens_per_second) or tokens_per_second <= 0 or margin < 0:
        raise ValueError("Invalid token budget rate/margin")
    return min(maximum, max(minimum, math.ceil(seconds * tokens_per_second + margin)))
