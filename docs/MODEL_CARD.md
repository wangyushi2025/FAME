---
language:
  - en
pipeline_tag: automatic-speech-recognition
tags:
  - target-speaker-asr
  - wavlm
  - qwen3-asr
  - fame
base_model:
  - microsoft/wavlm-large
  - Qwen/Qwen3-ASR-1.7B
library_name: fame-asr
---

# FAME checkpoint-111000: legacy component format

For the unified Transformers format introduced in FAME 0.2.0, see [HF_MODEL.md](HF_MODEL.md). This card documents the earlier component format.

Offline enrollment-conditioned target-speaker speech recognition. Inputs are a speech mixture and a reference recording of the target speaker; output is that speaker's transcript. Evaluated on English read speech mixtures. This model is not a source separation model or a diarization pipeline.

## Architecture and dependencies

Fine-tuned WavLM-Large (24 layers, 1024 hidden units), a frozen layer-normalization / frame-stack / linear-GELU-linear projector with stack factor 4, and the frozen Qwen3-ASR-1.7B text decoder. Enrollment features are prepended before WavLM transformer attention, then removed from the output. Mixture and enrollment convolutional and positional encodings are computed independently. Qwen's original audio tower is not used.

The bundle contains `encoder.safetensors`, `projector.safetensors`, WavLM/projector configurations, checkpoint Qwen processor, WavLM waveform preprocessor, `model_config.json`, and SHA-256 checksums. The complete offline format additionally contains the original-precision Qwen text decoder/output head and executable runtime. It omits the unused Qwen audio tower and redundant processor assets. The legacy adapter format excludes Qwen weights and fetches them separately from `Qwen/Qwen3-ASR-1.7B` at revision `7278e1e70fe206f11671096ffdd38061171dd6e5`.

## Use

Install the [FAME inference code](https://github.com/wangyushi2025/FAME), then pass this bundle's local directory or Hugging Face repository ID to `TargetSpeakerASR.from_pretrained`. The complete archive also includes `run_infer.py` and its runtime, so it can run with preinstalled Python dependencies without a Git clone or model downloads. See the code README for CLI and Python examples. The release is a custom inference bundle, not a standard `AutoModel.from_pretrained` export.

Audio is averaged to mono and resampled to 16 kHz. Enrollment is truncated to its first four seconds or padded on the right, then independently normalized, just as mixture audio is normalized. Padding to a batch happens afterward. All 64,000 prepared enrollment samples are marked valid, matching the existing experiment even for short references.

Greedy decoding uses repetition penalty 1.05 and the original EOS IDs. Default token budget: `min(1024, max(128, ceil(longest_seconds * 8 + 64)))`. Generation can truncate; inspect `stopped_on_eos`. Default input prompt limit is 8192 tokens. Streaming, automatic long-file segmentation and non-English performance have not been validated.

## Training and evaluation

Exported from checkpoint-111000 of the WavLM prefix/input-normalization experiment. The recorded configuration uses LibriSpeech train-clean-100/train-clean-360, DNS5 noise, 50% noise mixing and 50% two-speaker sampling probabilities. WavLM is trained; Qwen and the initialized projector are frozen. The projector was initialized from its stage-one checkpoint-40000. The export includes its actual frozen tensors, so no stage-one checkpoint is needed.

The historical six-dataset evaluation has 43,100 target-speaker samples, aggregate WER 4.64% and speaker error rate 0.45%. These metrics are copied from existing experiment records; they are not a new full benchmark. Detailed counts and methodology notes live in the code repository's `docs/evaluation.json` and `docs/EVALUATION.md`. Release validation checks serialization, preprocessing and inference equivalence on a small subset, separately from benchmark accuracy.

## Limitations

The model can choose an incorrect speaker, omit words, hallucinate, or truncate. Performance on noisy real-world meetings, distant microphones, very short or contaminated enrollment, absent target speakers and languages other than English is not established by the supplied read-speech metrics. No minimum GPU-memory guarantee is claimed; see the measured validation workload.

## Licenses

This bundle has component-specific licenses, not one blanket license:

- Fine-tuned WavLM encoder: **CC BY-SA 3.0**, following the license linked by the [upstream model card](https://huggingface.co/microsoft/wavlm-large). Modified for enrollment-prefix conditioning and fine-tuned for target-speaker ASR. See `LICENSE-ENCODER.txt` and third-party attribution.
- Projector and FAME inference code: **Apache-2.0**.
- Copied Qwen tokenizer/processor assets and retained Qwen text weights: upstream **Apache-2.0**.

Code license text is `LICENSE-CODE.txt` in the exported bundle. No training or example audio is included in the model bundle. Retain attribution and applicable component licenses when redistributing.
