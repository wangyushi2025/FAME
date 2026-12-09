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
                                  local_files_only=local_files_only,
                                  ignore_patterns=["releases/*"]))


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def embedded_base_path(directory, config):
    """Resolve an explicitly bundled base, refusing fallback to a Hub model."""
    name = config.get("base_model_subdir")
    if name is None:
        return None
    directory = Path(directory).resolve()
    if not isinstance(name, str) or not name or Path(name).is_absolute():
        raise ValueError("base_model_subdir must be a nonempty relative directory")
    path = (directory / name).resolve()
    if path == directory or not path.is_relative_to(directory):
        raise ValueError("Bundled Qwen directory must be inside the FAME bundle")
    if not path.is_dir():
        raise FileNotFoundError(f"Bundled Qwen directory is missing: {name}; re-extract the full archive")
    return path


def resolve_base_model(directory, config, *, base_model=None, base_revision=None,
                       local_files_only=False):
    """Prefer bundled Qwen weights; explicit caller overrides take precedence."""
    if base_model is not None:
        return resolve_bundle(base_model, base_revision, local_files_only)
    embedded = embedded_base_path(directory, config)
    if embedded is not None:
        return embedded
    return resolve_bundle(config["base_model"], base_revision or config["base_revision"],
                          local_files_only)


def verify_bundle(directory):
    directory = Path(directory).resolve()
    native_path = directory / "config.json"
    native = native_path.is_file() and json.loads(native_path.read_text()).get("model_type") == "fame"
    if native:
        required = {"config.json", "generation_config.json", "processor_config.json",
                    "preprocessor_config.json", "tokenizer_config.json", "tokenizer.json", "chat_template.jinja"}
        index_path = directory / "model.safetensors.index.json"
        if index_path.is_file():
            required.add("model.safetensors.index.json")
            required.update(json.loads(index_path.read_text())["weight_map"].values())
        else:
            required.add("model.safetensors")
    else:
        required = {"model_config.json", "encoder.safetensors", "projector.safetensors",
                    "wavlm_config.json", "projector_config.json", "waveform_preprocessor/preprocessor_config.json"}
    if native and not (directory / "checksums.json").is_file():
        for name in required:
            path = (directory / name).resolve()
            if not path.is_relative_to(directory) or not path.is_file():
                raise ValueError(f"Missing or invalid model file: {name}")
        return len(required)
    checksums = json.loads((directory / "checksums.json").read_text())
    if not required.issubset(checksums):
        raise ValueError("Bundle checksum manifest is missing required model files")
    for name, expected in checksums.items():
        path = (directory / name).resolve()
        if not path.is_relative_to(directory):
            raise ValueError(f"Invalid bundle member: {name}")
        if sha256(path) != expected:
            raise ValueError(f"Checksum mismatch: {name}")
    if native:
        return len(checksums)
    config = json.loads((directory / "model_config.json").read_text())
    embedded = embedded_base_path(directory, config)
    if embedded is not None:
        index_path = embedded / "model.safetensors.index.json"
        index = json.loads(index_path.read_text())
        base_files = {"config.json", "generation_config.json", "model.safetensors.index.json"}
        if config.get("base_model_format") != "text_decoder":
            base_files.update({"preprocessor_config.json", "tokenizer_config.json", "vocab.json", "merges.txt"})
        base_files.update(index["weight_map"].values())
        if not all(str((embedded / name).relative_to(directory)) in checksums for name in base_files):
            raise ValueError("Full bundle checksum manifest is missing Qwen model files")
    return len(checksums)
