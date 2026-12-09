#!/usr/bin/env python3
"""Build a deterministic two-speaker demo from a local LibriSpeech test-clean copy."""
import argparse
import json
from pathlib import Path

import numpy as np
import soundfile as sf

from target_speaker_asr.audio import load_audio
from target_speaker_asr.bundle import sha256


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--librispeech", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    utterances = ["1089-134686-0000", "121-127105-0031", "1089-134686-0001", "121-127105-0000"]
    paths = []
    for uid in utterances:
        speaker, chapter, _ = uid.split("-")
        path = args.librispeech / speaker / chapter / f"{uid}.flac"
        if not path.is_file():
            parser.error(f"Missing source utterance: {path}")
        paths.append(path)
    audio = [load_audio(p) for p in paths]
    gains = [0.05 / max(float(np.sqrt(np.mean(x.astype(np.float64) ** 2))), 1e-8) for x in audio[:2]]
    width = max(len(x) for x in audio[:2])
    mixture = sum(np.pad(x * gain, (0, width-len(x))) for x, gain in zip(audio[:2], gains))
    scale = min(1.0, 0.95 / max(float(np.abs(mixture).max()), 1e-8))
    if args.output.exists():
        parser.error("Output already exists; choose a new directory")
    args.output.mkdir(parents=True)
    sf.write(args.output / "mixture.wav", mixture * scale, 16000, subtype="FLOAT")
    for speaker, enroll in zip(["1089", "121"], audio[2:]):
        sf.write(args.output / f"speaker-{speaker}.wav", enroll, 16000, subtype="FLOAT")
    rows = [{"id": f"speaker-{s}", "audio": "mixture.wav", "enrollment": f"speaker-{s}.wav"}
            for s in ["1089", "121"]]
    (args.output / "batch.jsonl").write_text("".join(json.dumps(row)+"\n" for row in rows))
    sources = []
    for uid, path in zip(utterances, paths):
        text_file = path.parent / ("-".join(uid.split("-")[:2]) + ".trans.txt")
        transcript = None
        if text_file.is_file():
            transcript = next((line.partition(" ")[2] for line in text_file.read_text().splitlines()
                               if line.startswith(uid + " ")), None)
        sources.append({"utterance_id": uid, "sha256": sha256(path), "transcript": transcript})
    (args.output / "sources.json").write_text(json.dumps({
        "dataset": "LibriSpeech test-clean", "url": "https://www.openslr.org/12/",
        "authors": "Vassil Panayotov, Guoguo Chen, Daniel Povey, Sanjeev Khudanpur",
        "source_rms_gains": gains, "mixture_gain": scale, "sources": sources,
    }, indent=2)+"\n")
    print(args.output)


if __name__ == "__main__":
    main()
