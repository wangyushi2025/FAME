# Legacy component-bundle offline inference (0.1.x)

The primary 0.2 release uses a unified Transformers model directory; see [HF_MODEL.md](HF_MODEL.md). This page documents the earlier component bundle.

This archive includes all model weights and required FAME inference code for checkpoint-111000. Model loading and inference require no Hugging Face cache, model downloads, Git clone or network access. Install Python dependencies before taking the machine offline; platform-specific Python/CUDA packages are not included.

## Run

From the extracted directory, with Python dependencies already installed:

```bash
python run_infer.py --audio /path/to/mixture.wav --enrollment /path/to/speaker.wav --device cuda:0
```

For a JSONL manifest with `id`, `audio`, and `enrollment`:

```bash
python run_infer.py --manifest /path/to/batch.jsonl --batch-size 2 --output predictions.jsonl
```

The launcher selects the bundled runtime and model and enables local-files-only loading. It works from any working directory. Keep `qwen3-asr/`, `processor/`, and `runtime/` inside the extracted folder. This format requires FAME code 0.1.1 or newer; use this launcher's included code instead of an older global installation.

For the Python API, install FAME 0.1.1 or newer before going offline, or add this archive's `runtime/` directory to your Python path:

```python
from target_speaker_asr import TargetSpeakerASR
model = TargetSpeakerASR.from_pretrained("/path/to/FAME-offline-checkpoint-111000", local_files_only=True)
print(model.transcribe(audio="mixture.wav", enrollment="speaker.wav"))
```

## Python environment

Tested with Python 3.12, PyTorch 2.6.0 (CUDA 12.4), qwen-asr 0.0.6, Transformers 4.57.6, Hugging Face Hub 0.36.2, NumPy 2.2.6, librosa 0.11.0, soundfile 0.12.1, safetensors 0.8.0 and tokenizers 0.22.2. Install the project from https://github.com/wangyushi2025/FAME while online to resolve dependencies. No vLLM or FlashAttention dependency is required.

## Precision and contents

WavLM and projector tensors retain original FP32 storage. Qwen text decoder and independent output head retain original BF16 storage. There is no quantization, FP32-to-BF16 conversion, weight merging or input/output embedding tying. Default inference retains the original BF16/SDPA behavior: WavLM/projector parameters remain FP32 and use CUDA autocast.

The original Qwen audio tower is omitted because FAME supplies WavLM/projector embeddings instead. Every retained tensor is verified bitwise equal to its source. Qwen tensor keys have only their outer `thinker.` prefix removed. The original upstream decoder forward, RoPE, cache and generation methods are reused. Encoder and projector files are copied without changing any bytes.

Training state, original Qwen audio weights, duplicated Qwen tokenizer/processor assets, redundant fast-tokenizer vocabulary/merge/token files, cached download metadata, logs, datasets, tests, export scripts and build artifacts are omitted. Necessary configuration and license/attribution files remain. The fast tokenizer JSON contains its complete vocabulary, merges and added-token information.

## Verification and limits

`checksums.json` covers every payload file. Verify with `scripts/verify_bundle.py` from the code repository. A missing embedded Qwen directory raises an error; it does not fall back to a remote model.

Audio is converted to mono/16 kHz; enrollment uses its first four seconds or right padding, then independent per-recording normalization. English read-speech mixtures are the validated use case. Streaming and automatic long-file segmentation are not included. Inspect `stopped_on_eos` in JSONL output to detect generation caps.

## Licenses

WavLM encoder weights: CC BY-SA 3.0 (`LICENSE-ENCODER.txt`). FAME/projector and copied Qwen weights, configuration and processor assets: Apache-2.0 (`LICENSE-CODE.txt`), with attribution in `THIRD_PARTY_NOTICES.md`. These necessary notices are retained.
