"""Boundary tests for the release's new audio, CLI and bundle interfaces."""
import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import soundfile as sf

from target_speaker_asr.audio import load_audio, prepare_item, ENROLLMENT_SAMPLES
from target_speaker_asr.bundle import sha256, verify_bundle, resolve_base_model, resolve_bundle
from target_speaker_asr.cli import read_manifest
from target_speaker_asr.generation import generation_budget


class AudioTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def test_stereo_and_resampling(self):
        path = self.root / "stereo.wav"
        t = np.arange(8000, dtype=np.float32) / 8000
        signal = np.sin(2*np.pi*200*t).astype(np.float32)
        sf.write(path, np.stack([signal, -signal], axis=1), 8000, subtype="FLOAT")
        audio = load_audio(path)
        self.assertEqual(audio.shape, (16000,))
        self.assertEqual(audio.dtype, np.float32)
        np.testing.assert_allclose(audio, 0, atol=1e-7)

    def test_enrollment_right_padding_and_first_four_seconds(self):
        path = self.root / "short.wav"
        sf.write(path, np.full(16000, 0.25, np.float32), 16000, subtype="FLOAT")
        item = prepare_item(path, path)
        self.assertEqual(item["enroll"].shape, (ENROLLMENT_SAMPLES,))
        np.testing.assert_array_equal(item["enroll"][:16000], 0.25)
        np.testing.assert_array_equal(item["enroll"][16000:], 0)
        long = self.root / "long.wav"
        signal = np.arange(80000, dtype=np.float32) / 80000
        sf.write(long, signal, 16000, subtype="FLOAT")
        np.testing.assert_array_equal(prepare_item(path, long)["enroll"], signal[:64000])

    def test_empty_and_nonfinite_audio_rejected(self):
        for name, values in [("empty", []), ("nan", [float("nan")])]:
            path = self.root / f"{name}.wav"
            sf.write(path, np.asarray(values, dtype=np.float32), 16000, subtype="FLOAT")
            with self.assertRaises(ValueError):
                load_audio(path)


class ManifestTests(unittest.TestCase):
    def test_relative_paths_and_duplicate_ids(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "audio.wav").touch()
            row = {"id": "a", "audio": "audio.wav", "enrollment": "audio.wav"}
            manifest = root / "batch.jsonl"
            manifest.write_text(json.dumps(row) + "\n")
            self.assertEqual(read_manifest(manifest)[0]["audio"], str(root / "audio.wav"))
            manifest.write_text((json.dumps(row) + "\n") * 2)
            with self.assertRaisesRegex(ValueError, "duplicate"):
                read_manifest(manifest)

    def test_missing_and_empty_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "batch.jsonl"
            for text in ["", "null", '{"id":"a"}',
                         '{"id":"a","audio":"missing.wav","enrollment":"missing.wav"}']:
                path.write_text(text)
                with self.assertRaises(ValueError):
                    read_manifest(path)


class BundleTests(unittest.TestCase):
    def test_checksum_corruption_and_traversal(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            names = ["model_config.json", "encoder.safetensors", "projector.safetensors",
                     "wavlm_config.json", "projector_config.json", "waveform_preprocessor/preprocessor_config.json"]
            for name in names:
                path = root / name
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("{}" if name == "model_config.json" else "original")
            checksums = {name: sha256(root / name) for name in names}
            (root / "checksums.json").write_text(json.dumps(checksums))
            self.assertEqual(verify_bundle(root), len(names))
            (root / "encoder.safetensors").write_text("corrupted")
            with self.assertRaisesRegex(ValueError, "Checksum mismatch"):
                verify_bundle(root)
            (root / "encoder.safetensors").write_text("original")
            checksums["../outside"] = "0" * 64
            (root / "checksums.json").write_text(json.dumps(checksums))
            with self.assertRaisesRegex(ValueError, "Invalid bundle member"):
                verify_bundle(root)


class OfflineBaseTests(unittest.TestCase):
    def test_hub_model_download_skips_duplicate_release_archives(self):
        with patch("huggingface_hub.snapshot_download", return_value="/tmp/fame-snapshot") as download:
            self.assertEqual(resolve_bundle("YushiWang2025/FAME"), Path("/tmp/fame-snapshot"))
            self.assertEqual(download.call_args.kwargs["ignore_patterns"], ["releases/*"])

    def test_decoder_constructor_never_instantiates_audio_encoder(self):
        import torch
        from qwen_asr.core.transformers_backend.configuration_qwen3_asr import Qwen3ASRThinkerConfig
        from target_speaker_asr.qwen_decoder import QwenTextDecoder
        config = Qwen3ASRThinkerConfig(text_config={
            "vocab_size": 32, "hidden_size": 16, "intermediate_size": 32,
            "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 1,
            "head_dim": 8, "rope_scaling": {"rope_type": "default", "mrope_section": [1, 1, 2]},
        })
        with patch("qwen_asr.core.transformers_backend.modeling_qwen3_asr.Qwen3ASRAudioEncoder._from_config",
                   side_effect=AssertionError("Unused audio encoder was instantiated")):
            model = QwenTextDecoder(config)
        self.assertIsInstance(model.audio_tower, torch.nn.Identity)
        self.assertFalse(any(name.startswith("audio_tower.") for name in model.state_dict()))
        self.assertIsNot(model.model.embed_tokens.weight, model.lm_head.weight)

    def test_embedded_base_does_not_call_hub_or_depend_on_working_directory(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            embedded = root / "qwen3-asr"
            embedded.mkdir()
            with patch("target_speaker_asr.bundle.resolve_bundle", side_effect=AssertionError("Hub fallback")):
                self.assertEqual(resolve_base_model(root, {"base_model_subdir": "qwen3-asr"}), embedded)

    def test_missing_embedded_base_and_path_escape_are_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch("target_speaker_asr.bundle.resolve_bundle", side_effect=AssertionError("Hub fallback")):
                with self.assertRaises(FileNotFoundError):
                    resolve_base_model(directory, {"base_model_subdir": "missing"})
                for name in ["", "..", "/tmp", "../outside"]:
                    with self.assertRaises(ValueError):
                        resolve_base_model(directory, {"base_model_subdir": name})

    def test_explicit_override_and_legacy_bundle(self):
        config = {"base_model": "Qwen/base", "base_revision": "pinned", "base_model_subdir": "qwen3-asr"}
        with patch("target_speaker_asr.bundle.resolve_bundle", return_value=Path("override")) as resolver:
            result = resolve_base_model("unused", config, base_model="my/base", base_revision="custom", local_files_only=True)
            self.assertEqual(result, Path("override"))
            resolver.assert_called_once_with("my/base", "custom", True)
        del config["base_model_subdir"]
        with patch("target_speaker_asr.bundle.resolve_bundle", return_value=Path("legacy")) as resolver:
            self.assertEqual(resolve_base_model("unused", config), Path("legacy"))
            resolver.assert_called_once_with("Qwen/base", "pinned", False)


class GenerationTests(unittest.TestCase):
    def test_duration_budgets_and_invalid_values(self):
        self.assertEqual(generation_budget(1), 128)
        self.assertEqual(generation_budget(30), 304)
        self.assertEqual(generation_budget(300), 1024)
        self.assertEqual(generation_budget(30, maximum=64, minimum=64), 64)
        for value in [0, -1, float("nan"), float("inf")]:
            with self.assertRaises(ValueError):
                generation_budget(value)


if __name__ == "__main__":
    unittest.main()
