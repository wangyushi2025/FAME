#!/usr/bin/env python3
"""Build a precision-preserving offline FAME bundle containing only inference assets."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from target_speaker_asr.bundle import sha256, verify_bundle


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def export_decoder(base, destination, expected_weights):
    """Drop only audio_tower tensors; rename thinker keys without dtype conversion."""
    destination.mkdir()
    weight_map, retained_bytes, removed_bytes, removed_parameters = {}, 0, 0, 0
    for shard, expected in sorted(expected_weights.items()):
        if sha256(base / shard) != expected:
            raise ValueError(f"Qwen shard differs from the validated base: {shard}")
        state = {}
        with safe_open(base / shard, framework="pt", device="cpu") as original:
            for name in original.keys():
                tensor = original.get_tensor(name)
                size = tensor.numel() * tensor.element_size()
                if name.startswith("thinker.audio_tower."):
                    removed_bytes += size
                    removed_parameters += tensor.numel()
                    continue
                if not name.startswith(("thinker.model.", "thinker.lm_head.")):
                    raise ValueError(f"Unexpected Qwen tensor; refusing to discard it: {name}")
                key = name.removeprefix("thinker.")
                state[key] = tensor
                retained_bytes += size
                weight_map[key] = shard
            save_file(state, str(destination / shard), metadata={"format": "pt"})
            with safe_open(destination / shard, framework="pt", device="cpu") as exported:
                for key, tensor in state.items():
                    restored = exported.get_tensor(key)
                    if tensor.dtype != restored.dtype or not torch.equal(tensor, restored):
                        raise RuntimeError(f"Decoder tensor changed: {key}")
        print(f"Exported {shard}: {len(state)} retained tensors, bitwise verified", flush=True)
    write_json(destination / "model.safetensors.index.json", {
        "metadata": {"total_size": retained_bytes}, "weight_map": dict(sorted(weight_map.items()))})
    return {"retained_tensor_count": len(weight_map), "retained_bytes": retained_bytes,
            "removed_audio_tower_parameters": removed_parameters, "removed_audio_tower_bytes": removed_bytes,
            "retained_tensors_bitwise_equal": True, "dtype_conversion": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Verified adapter bundle")
    parser.add_argument("--base-model-dir", type=Path, required=True, help="Pinned original Qwen3-ASR-1.7B")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    bundle, base, output = args.bundle.resolve(), args.base_model_dir.resolve(), args.output.resolve()
    project = Path(__file__).resolve().parents[1]
    if output.exists():
        parser.error("Output already exists; choose a new directory")
    verify_bundle(bundle)
    config = json.loads((bundle / "model_config.json").read_text())
    if config.get("base_model_subdir"):
        parser.error("Provide the original adapter bundle, not an existing full bundle")
    expected_weights = json.loads((project / "docs/validation.json").read_text())["base_weight_sha256"]
    index = json.loads((base / "model.safetensors.index.json").read_text())
    if set(index["weight_map"].values()) != expected_weights.keys():
        parser.error("Unexpected base-model shard names")
    for name in ["config.json", "generation_config.json"]:
        metadata = base / ".cache/huggingface/download" / (name + ".metadata")
        if metadata.is_file():
            revision, etag, *_ = metadata.read_text().splitlines()
            data = (base / name).read_bytes()
            digest = hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest()
            if revision != config["base_revision"] or digest != etag:
                parser.error(f"Base configuration differs from pinned upstream metadata: {name}")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".fame-offline-", dir=output.parent))
    try:
        for name in ["encoder.safetensors", "projector.safetensors", "wavlm_config.json", "projector_config.json",
                     "waveform_preprocessor/preprocessor_config.json", "LICENSE-CODE.txt", "LICENSE-ENCODER.txt"]:
            target = temporary / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(bundle / name, target)
        for name in ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "preprocessor_config.json"]:
            target = temporary / "processor" / name
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(bundle / "processor" / name, target)
        decoder = temporary / "qwen3-asr"
        export_report = export_decoder(base, decoder, expected_weights)
        for name in ["config.json", "generation_config.json"]:
            shutil.copy2(base / name, decoder / name)
        config.update({"bundle_type": "full", "base_model_subdir": "qwen3-asr",
                       "base_model_format": "text_decoder", "minimum_code_version": "0.1.1",
                       "qwen_license": "apache-2.0", "source_base_weight_sha256": expected_weights,
                       "decoder_export": export_report})
        write_json(temporary / "model_config.json", config)
        for source in sorted((project / "src/target_speaker_asr").rglob("*.py")):
            target = temporary / "runtime" / source.relative_to(project / "src")
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)
        for source, name in [("docs/OFFLINE.md", "README.md"), ("THIRD_PARTY_NOTICES.md", "THIRD_PARTY_NOTICES.md")]:
            shutil.copy2(project / source, temporary / name)
        (temporary / "run_infer.py").write_text(
            '"""Run bundled FAME inference without downloading model files."""\n'
            'from pathlib import Path\nimport sys\n'
            'root = Path(__file__).resolve().parent\n'
            'sys.path.insert(0, str(root / "runtime"))\n'
            'from target_speaker_asr.cli import main\n'
            'sys.argv[1:] = ["--model", str(root), "--local-files-only"] + sys.argv[1:]\n'
            'main()\n', encoding="utf-8")
        write_json(temporary / "checksums.json", {
            str(p.relative_to(temporary)): sha256(p)
            for p in sorted(temporary.rglob("*")) if p.is_file()})
        count = verify_bundle(temporary)
        temporary.rename(output)
        print(f"Verified minimal offline bundle: {output} ({count} payload files)", flush=True)
        print(json.dumps(export_report, indent=2), flush=True)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


if __name__ == "__main__":
    main()
