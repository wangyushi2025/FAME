#!/usr/bin/env python3
"""Export an experiment checkpoint as an inference-only FAME bundle."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import torch
from safetensors.torch import save_file, load_file

from target_speaker_asr.bundle import sha256, verify_bundle


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--wavlm-preprocessor", type=Path, required=True,
                        help="Original WavLM directory (configuration only; no weights loaded)")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--base-model", default="Qwen/Qwen3-ASR-1.7B")
    parser.add_argument("--base-revision", default="7278e1e70fe206f11671096ffdd38061171dd6e5")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve()
    output = args.output.resolve()
    if output.exists():
        parser.error("Output already exists; choose a new directory")
    preprocessor = json.loads((args.wavlm_preprocessor / "preprocessor_config.json").read_text())
    if preprocessor.get("sampling_rate") != 16000 or preprocessor.get("do_normalize") is not True:
        parser.error("Expected the original normalized 16 kHz WavLM preprocessor")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".fame-export-", dir=output.parent))
    try:
        source_hashes = {}
        for stem, aliases in [("encoder", ("encoder", "wavlm")), ("projector", ("projector",))]:
            source = checkpoint / f"{stem}.pt"
            source_hashes[source.name] = sha256(source)
            state = torch.load(source, map_location="cpu", weights_only=True)
            for key in aliases:
                if key in state and isinstance(state[key], dict):
                    state = state[key]
                    break
            if not state or not all(isinstance(v, torch.Tensor) for v in state.values()):
                raise ValueError(f"Expected a tensor state dict: {source.name}")
            state = {k: v.detach().cpu().contiguous().clone() for k, v in state.items()}
            target = temporary / f"{stem}.safetensors"
            save_file(state, str(target), metadata={"format": "pt"})
            restored = load_file(str(target))
            if state.keys() != restored.keys() or any(not torch.equal(v, restored[k]) for k, v in state.items()):
                raise RuntimeError(f"Lossless export verification failed: {stem}")
            print(f"Exported {stem}: {len(state)} tensors; bitwise round trip verified", flush=True)
            del state, restored
        for name in ["wavlm_config.json", "projector_config.json"]:
            source_hashes[name] = sha256(checkpoint / name)
            shutil.copy2(checkpoint / name, temporary / name)
        (temporary / "processor").mkdir()
        for name in ["added_tokens.json", "chat_template.jinja", "merges.txt", "preprocessor_config.json",
                     "special_tokens_map.json", "tokenizer.json", "tokenizer_config.json", "vocab.json"]:
            if (checkpoint / name).is_file():
                source_hashes[name] = sha256(checkpoint / name)
                shutil.copy2(checkpoint / name, temporary / "processor" / name)
        (temporary / "waveform_preprocessor").mkdir()
        write_json(temporary / "waveform_preprocessor/preprocessor_config.json", preprocessor)
        write_json(temporary / "model_config.json", {
            "format_version": 1, "name": "FAME", "checkpoint": checkpoint.name,
            "base_model": args.base_model, "base_revision": args.base_revision,
            "wavlm_origin": "microsoft/wavlm-large",
            "wavlm_origin_revision": "c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c",
            "sample_rate": 16000, "enrollment_samples": 64000,
            "language": "English", "waveform_normalization": "independent_per_recording_after_enrollment_padding",
            "encoder_license": "cc-by-sa-3.0", "projector_license": "apache-2.0",
            "source_sha256": source_hashes,
        })
        project = Path(__file__).resolve().parents[1]
        for source, name in [(project / "docs/MODEL_CARD.md", "README.md"),
                             (project / "LICENSE", "LICENSE-CODE.txt"),
                             (project / "THIRD_PARTY_NOTICES.md", "THIRD_PARTY_NOTICES.md"),
                             (project / "licenses/CC-BY-SA-3.0.txt", "LICENSE-ENCODER.txt")]:
            shutil.copy2(source, temporary / name)
        checksums = {str(p.relative_to(temporary)): sha256(p)
                     for p in sorted(temporary.rglob("*")) if p.is_file()}
        write_json(temporary / "checksums.json", checksums)
        verify_bundle(temporary)
        temporary.rename(output)
        print(f"Verified bundle: {output}")
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


if __name__ == "__main__":
    main()
