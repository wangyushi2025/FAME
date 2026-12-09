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
