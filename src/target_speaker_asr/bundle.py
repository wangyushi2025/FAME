"""Model bundle resolution and integrity checks."""
import hashlib
import json
from pathlib import Path


def resolve_bundle(path_or_id, revision=None, local_files_only=False):
    path = Path(path_or_id).expanduser()
    if path.is_dir():
        return path.resolve()
    if path.exists() or str(path_or_id).startswith(("/", "./", "../", "~")):
        raise FileNotFoundError(f"Model bundle directory not found: {path}")
    from huggingface_hub import snapshot_download
    return Path(snapshot_download(str(path_or_id), revision=revision,
                                  local_files_only=local_files_only))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_bundle(directory):
    directory = Path(directory).resolve()
    checksums = json.loads((directory / "checksums.json").read_text())
    required = {"model_config.json", "encoder.safetensors", "projector.safetensors",
                "wavlm_config.json", "projector_config.json", "waveform_preprocessor/preprocessor_config.json"}
    if not required.issubset(checksums):
        raise ValueError("Bundle checksum manifest is missing required model files")
    for name, expected in checksums.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory):
            raise ValueError(f"Invalid bundle member: {name}")
        if sha256(path) != expected:
            raise ValueError(f"Checksum mismatch: {name}")
    return len(checksums)
