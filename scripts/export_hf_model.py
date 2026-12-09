#!/usr/bin/env python3
"""Export compact FAME components into one self-contained Transformers model."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from target_speaker_asr.configuration_fame import FameConfig
from target_speaker_asr.bundle import sha256, verify_bundle


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True, help="Verified compact offline FAME bundle")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--max-shard-bytes", type=int, default=2_000_000_000)
    args = parser.parse_args()
    source, output = args.bundle.resolve(), args.output.resolve()
    project = Path(__file__).resolve().parents[1]
    if output.exists():
        parser.error("Output already exists; choose a new directory")
    if args.max_shard_bytes <= 0:
        parser.error("max-shard-bytes must be positive")
    verify_bundle(source)
    old = json.loads((source / "model_config.json").read_text())
    if old.get("base_model_format") != "text_decoder":
        parser.error("Input must be the compact complete offline bundle")
    decoder = source / old["base_model_subdir"]
    qwen = json.loads((decoder / "config.json").read_text())
    generation = json.loads((decoder / "generation_config.json").read_text())
    # Upstream stores a sampling temperature even though decoding is greedy.
    # HF rejects that inactive flag during save_pretrained(strict=True).
    if not generation.get("do_sample", False):
        generation.pop("temperature", None)
    generation.setdefault("repetition_penalty", 1.05)
    generation.setdefault("max_new_tokens", 256)
    generation.setdefault("use_cache", True)
    encoder = json.loads((source / "wavlm_config.json").read_text())
    projector = json.loads((source / "projector_config.json").read_text())
    config = FameConfig(encoder_config=encoder, decoder_config=qwen["thinker_config"],
                        projector_config=projector, sample_rate=16000, enrollment_samples=64000,
                        language="English", eos_token_id=generation["eos_token_id"],
                        pad_token_id=generation["pad_token_id"], dtype="bfloat16",
                        architectures=["FameForConditionalGeneration"],
                        auto_map={"AutoConfig": "configuration_fame.FameConfig",
                                  "AutoModel": "modeling_fame.FameForConditionalGeneration",
                                  "AutoModelForCausalLM": "modeling_fame.FameForConditionalGeneration"},
                        source_checkpoint=old["checkpoint"], upstream_base=old["base_model"],
                        upstream_base_revision=old["base_revision"],
                        component_precision={"audio_encoder": "float32", "projector": "float32", "language_model": "bfloat16"},
                        encoder_license="cc-by-sa-3.0", code_and_decoder_license="apache-2.0")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = Path(tempfile.mkdtemp(prefix=".fame-hf-", dir=output.parent))
    try:
        config.save_pretrained(temporary)
        write_json(temporary / "generation_config.json", generation)
        kernel_names = ["conv_dim", "conv_kernel", "conv_stride", "add_adapter", "num_adapter_layers", "adapter_kernel_size", "adapter_stride"]
        write_json(temporary / "processor_config.json", {
            "processor_class": "FameProcessor", "auto_map": {"AutoProcessor": "processing_fame.FameProcessor"},
            "encoder_config": {k: encoder[k] for k in kernel_names if k in encoder},
            "stack_factor": projector["stack_factor"], "language": "English", "max_length": 8192,
        })
        for name in ["tokenizer.json", "chat_template.jinja"]:
            shutil.copy2(source / "processor" / name, temporary / name)
        token_config = json.loads((source / "processor/tokenizer_config.json").read_text())
        token_config["processor_class"] = "FameProcessor"
        write_json(temporary / "tokenizer_config.json", token_config)
        preprocessor = json.loads((source / "waveform_preprocessor/preprocessor_config.json").read_text())
        preprocessor["processor_class"] = "FameProcessor"
        write_json(temporary / "preprocessor_config.json", preprocessor)
        modules = ["configuration_fame", "configuration_wavlm", "modeling_fame", "fame_core",
                   "modeling_wavlm", "modeling_wavlm_prefix", "qwen_decoder", "processing_fame", "audio"]
        for name in modules:
            shutil.copy2(project / "src/target_speaker_asr" / (name + ".py"), temporary / (name + ".py"))
        for name in ["LICENSE-CODE.txt", "LICENSE-ENCODER.txt"]:
            shutil.copy2(source / name, temporary / name)
        shutil.copy2(project / "THIRD_PARTY_NOTICES.md", temporary / "THIRD_PARTY_NOTICES.md")
        shutil.copy2(project / "docs/HF_MODEL.md", temporary / "README.md")
        shutil.copy2(project / "scripts/run_hf_inference.py", temporary / "run_infer.py")
        sources = [(source / "encoder.safetensors", "audio_encoder."),
                   (source / "projector.safetensors", "projector.")]
        index = json.loads((decoder / "model.safetensors.index.json").read_text())
        sources.extend((decoder / n, "language_model.") for n in sorted(set(index["weight_map"].values())))
        state, state_bytes, total_bytes, tensor_count = {}, 0, 0, 0
        shard_files, weight_map = [], {}

        def flush():
            nonlocal state, state_bytes
            if not state:
                return
            name = f"part-{len(shard_files)+1:05d}.safetensors"
            save_file(state, str(temporary / name), metadata={"format": "pt"})
            with safe_open(temporary / name, framework="pt", device="cpu") as saved:
                for key, tensor in state.items():
                    restored = saved.get_tensor(key)
                    if tensor.dtype != restored.dtype or not torch.equal(tensor, restored):
                        raise RuntimeError(f"Unified weight tensor changed: {key}")
            weight_map.update({key: name for key in state})
            shard_files.append(name)
            print(f"Verified unified shard {len(shard_files)}: {len(state)} tensors, {state_bytes} bytes", flush=True)
            state, state_bytes = {}, 0

        for path, prefix in sources:
            with safe_open(path, framework="pt", device="cpu") as tensors:
                for key in tensors.keys():
                    tensor = tensors.get_tensor(key)
                    size = tensor.numel() * tensor.element_size()
                    if state and state_bytes + size > args.max_shard_bytes:
                        flush()
                    state[prefix + key] = tensor
                    state_bytes += size
                    total_bytes += size
                    tensor_count += 1
        flush()
        final_names = {}
        for i, name in enumerate(shard_files, 1):
            target = f"model-{i:05d}-of-{len(shard_files):05d}.safetensors"
            (temporary / name).rename(temporary / target)
            final_names[name] = target
        write_json(temporary / "model.safetensors.index.json", {
            "metadata": {"total_size": total_bytes},
            "weight_map": {key: final_names[value] for key, value in sorted(weight_map.items())},
        })
        write_json(temporary / "checksums.json", {
            str(p.relative_to(temporary)): sha256(p) for p in sorted(temporary.iterdir()) if p.is_file()})
        count = verify_bundle(temporary)
        temporary.rename(output)
        print(f"Unified FAME model ready: {tensor_count} bitwise-preserved tensors, {len(shard_files)} shards, {count} files", flush=True)
    finally:
        if temporary.exists():
            shutil.rmtree(temporary)


if __name__ == "__main__":
    main()
