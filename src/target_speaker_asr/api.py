"""Public inference API with checkpoint-compatible preprocessing and decoding."""
from contextlib import nullcontext
from dataclasses import dataclass, asdict
import json
import logging
import math
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import Wav2Vec2FeatureExtractor

from .audio import SAMPLE_RATE, prepare_item
from .bundle import resolve_bundle, resolve_base_model, verify_bundle
from .generation import generation_budget
from .modeling import (AudioTextCollator, FrameStackProjector, ProjectorConfig,
                       TargetSpeakerWavLMASR, disable_wavlm_augmentation)
from .wavlm.configuration import WavLMConfig
from .wavlm.model_prefix import WavLMPrefixModel

LOG = logging.getLogger(__name__)


@dataclass(frozen=True)
class Transcription:
    text: str
    generated_tokens: int
    stopped_on_eos: bool
    token_budget: int

    def to_dict(self):
        return asdict(self)


class TargetSpeakerASR:
    def __init__(self, model, processor, feature_extractor, config, device, dtype):
        self.model = model
        self.processor = processor
        self.feature_extractor = feature_extractor
        self.config = config
        self.device = device
        self.dtype = dtype

    @classmethod
    def from_pretrained(cls, path_or_id, *, base_model=None, revision=None,
                        base_revision=None, device="cuda:0", dtype="bfloat16",
                        local_files_only=False, verify_checksums=True):
        """Load a FAME bundle and its pinned Qwen base, locally or from the Hub.

        WavLM/projector retain FP32 parameters and run under CUDA autocast,
        matching the experiment. The frozen Qwen decoder loads in ``dtype``.
        CPU inference requires float32 and is primarily useful for debugging.
        """
        dtype_name = dtype
        dtypes = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        if dtype_name not in dtypes:
            raise ValueError(f"dtype must be one of {tuple(dtypes)}")
        dtype = dtypes[dtype_name]
        device = torch.device(device)
        if device.type not in ("cuda", "cpu"):
            raise ValueError("Supported devices: cuda and cpu")
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; CPU requires device='cpu', dtype='float32'")
        if device.type == "cpu" and dtype != torch.float32:
            raise ValueError("CPU inference requires dtype='float32'")
        directory = resolve_bundle(path_or_id, revision, local_files_only)
        native_config = directory / "config.json"
        if native_config.is_file() and json.loads(native_config.read_text()).get("model_type") == "fame":
            if base_model is not None or base_revision is not None:
                raise ValueError("Unified FAME weights are complete; base-model overrides apply only to legacy bundles")
            if verify_checksums and (directory / "checksums.json").is_file():
                verify_bundle(directory)
            from .modeling_fame import FameForConditionalGeneration
            from .processing_fame import FameProcessor
            model = FameForConditionalGeneration.from_pretrained(
                str(directory), dtype=dtype, local_files_only=True)
            model.requires_grad_(False).to(device).eval()
            processor = FameProcessor.from_pretrained(str(directory), local_files_only=True)
            return cls(model, processor, processor.feature_extractor, model.config.to_dict(), device, dtype)
        if verify_checksums:
            verify_bundle(directory)
        config = json.loads((directory / "model_config.json").read_text())
        if config.get("format_version") != 1:
            raise ValueError("Unsupported FAME bundle version")
        base_path = resolve_base_model(directory, config, base_model=base_model,
                                       base_revision=base_revision, local_files_only=local_files_only)
        from qwen_asr.core.transformers_backend import Qwen3ASRProcessor
        if config.get("base_model_format") == "text_decoder":
            from .qwen_decoder import load_text_decoder
            thinker, generation = load_text_decoder(base_path, dtype)
        else:
            from qwen_asr import Qwen3ASRModel
            wrapper = Qwen3ASRModel.from_pretrained(
                str(base_path), dtype=dtype, device_map=None, attn_implementation="sdpa",
                local_files_only=True)
            thinker = wrapper.model.thinker
            thinker.audio_tower = torch.nn.Identity()
            generation = wrapper.model.generation_config
        processor = Qwen3ASRProcessor.from_pretrained(
            str(directory / "processor"), local_files_only=True, fix_mistral_regex=True)
        eos = generation.eos_token_id
        pad = generation.pad_token_id
        if eos is None:
            eos = processor.tokenizer.eos_token_id
        if pad is None:
            pad = processor.tokenizer.pad_token_id
        if eos is None or pad is None:
            raise ValueError("Qwen base must define EOS and padding IDs")
        wavlm = WavLMPrefixModel(WavLMConfig.from_json_file(str(directory / "wavlm_config.json"))).float()
        wavlm.load_state_dict(load_file(str(directory / "encoder.safetensors")), strict=True)
        disable_wavlm_augmentation(wavlm)
        projector_config = ProjectorConfig(**json.loads((directory / "projector_config.json").read_text()))
        projector = FrameStackProjector(projector_config).float()
        projector.load_state_dict(load_file(str(directory / "projector.safetensors")), strict=True)
        if thinker.get_input_embeddings().embedding_dim != projector_config.llm_dim:
            raise ValueError("Qwen embedding dimension does not match the projector")
        model = TargetSpeakerWavLMASR(thinker, wavlm, projector, eos, pad)
        model.requires_grad_(False).to(device).eval()
        feature_extractor = Wav2Vec2FeatureExtractor.from_pretrained(
            str(directory / "waveform_preprocessor"), local_files_only=True)
        if feature_extractor.sampling_rate != SAMPLE_RATE or not feature_extractor.do_normalize:
            raise ValueError("Bundle requires normalized 16 kHz WavLM inputs")
        return cls(model, processor, feature_extractor, config, device, dtype)

    def transcribe(self, audio, enrollment, **kwargs) -> str:
        """Return target-speaker text for one mixture and one reference file."""
        return self.transcribe_batch([(audio, enrollment)], **kwargs)[0].text

    @torch.inference_mode()
    def transcribe_batch(self, pairs, *, batch_size=1, language="English",
                         max_new_tokens=1024, max_length=8192,
                         repetition_penalty=1.05) -> list[Transcription]:
        """Transcribe (audio, enrollment) path pairs in order.

        Budgets follow the original duration policy: min(1024, max(128,
        ceil(longest_seconds * 8 + 64))), capped by max_new_tokens.
        """
        if not isinstance(batch_size, int) or batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if not math.isfinite(repetition_penalty) or repetition_penalty <= 0:
            raise ValueError("repetition_penalty must be finite and positive")
        generation_budget(1, maximum=max_new_tokens, minimum=min(128, max_new_tokens))
        pairs = list(pairs)
        collator = AudioTextCollator(self.processor, self.feature_extractor,
                                    self.model.wavlm.config,
                                    stack_factor=self.model.projector.config.stack_factor,
                                    language=language, max_length=max_length, training=False)
        if collator.end_id not in self.model.eos_token_ids:
            raise ValueError("Training terminator is absent from generation EOS IDs")
        results = []
        for start in range(0, len(pairs), batch_size):
            items = [prepare_item(*pair) for pair in pairs[start:start + batch_size]]
            batch = {key: value.to(self.device) for key, value in collator(items).items()}
            seconds = batch["input_attention_mask"].sum(-1).max().item() / SAMPLE_RATE
            budget = generation_budget(seconds, maximum=max_new_tokens, minimum=min(128, max_new_tokens))
            autocast = (torch.autocast("cuda", dtype=self.dtype)
                        if self.device.type == "cuda" and self.dtype != torch.float32 else nullcontext())
            with autocast:
                generated = self.model.transcribe(batch, budget, repetition_penalty)
            for row in generated:
                ids = row.cpu().tolist()
                end = next((i for i, token in enumerate(ids) if token in self.model.eos_token_ids), len(ids))
                stopped = end < len(ids)
                if not stopped:
                    LOG.warning("Generation reached token budget %d without EOS", budget)
                text = self.processor.tokenizer.decode(ids[:end], skip_special_tokens=True,
                                                       clean_up_tokenization_spaces=False).strip()
                results.append(Transcription(text, end, stopped, budget))
        return results
