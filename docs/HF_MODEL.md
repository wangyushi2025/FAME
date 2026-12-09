---
language:
  - en
pipeline_tag: automatic-speech-recognition
tags:
  - fame
  - target-speaker-asr
  - custom_code
base_model:
  - microsoft/wavlm-large
  - Qwen/Qwen3-ASR-1.7B
---

# FAME checkpoint-111000

A complete audio-language model for enrollment-conditioned target-speaker speech recognition. The directory contains one model configuration, one weight index with all components, one processor, and local custom model code. No external base-model download is required. Python dependencies must already be installed before offline use.

## Download

Model repository: [YushiWang2025/FAME](https://huggingface.co/YushiWang2025/FAME). Source code and validation: [wangyushi2025/FAME](https://github.com/wangyushi2025/FAME).

For a single download, get the [complete offline archive](https://huggingface.co/YushiWang2025/FAME/resolve/main/releases/FAME-checkpoint-111000-hf.tar.gz?download=true) and its [SHA-256 checksum](https://huggingface.co/YushiWang2025/FAME/resolve/main/releases/FAME-checkpoint-111000-hf.sha256?download=true). Extract the archive, install the Python dependencies if needed, and use `run_infer.py` without fetching any external model.

For standard Hub loading, pass `YushiWang2025/FAME` to `AutoModel` and `AutoProcessor` with `trust_remote_code=True`; omit `local_files_only` on the initial online download. Alternatively, download the complete standard directory for offline use:

```bash
hf download YushiWang2025/FAME --local-dir FAME-checkpoint-111000-hf --exclude 'releases/*'
```

The `releases/` folder contains an alternative archive of the same model, not additional model parameters. Standard Auto loaders fetch only required model files; the current FAME convenience API also excludes release archives.

## Transformers interface

Use Python 3.12, PyTorch 2.6, qwen-asr 0.0.6 and Transformers 4.57.6. The FAME repository's package installer resolves these dependencies. The custom code depends on `qwen-asr` for its original Qwen text/generation implementation.

```python
from transformers import AutoModel, AutoProcessor

path = "/path/to/FAME-checkpoint-111000-hf"
processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, local_files_only=True)
model = AutoModel.from_pretrained(path, trust_remote_code=True, local_files_only=True,
                                 dtype="auto").to("cuda:0").eval()
inputs = processor(audio="mixture.wav", enrollment="speaker.wav", return_tensors="pt").to("cuda:0")
ids = model.generate(**inputs, max_new_tokens=256, do_sample=False, repetition_penalty=1.05)
new_ids = ids[:, inputs["input_ids"].shape[1]:]
print(processor.batch_decode(new_ids, skip_special_tokens=True, clean_up_tokenization_spaces=False))
```

`generate` returns prompt + generated IDs, following the Transformers convention. `AutoModelForCausalLM` is also mapped to the FAME model class. The processor accepts file paths or waveform arrays, batches, and a shared or per-sample enrollment. For arrays, supply `sampling_rate` (default 16000). File sample rates are read from the files. English is the evaluated language. Keep component precision by using `dtype="auto"` and `.to(device)` without a global dtype cast.

## Offline command line

```bash
python run_infer.py --audio mixture.wav --enrollment speaker.wav
python run_infer.py --manifest batch.jsonl --batch-size 2 --output predictions.jsonl
```

Manifest rows contain `id`, `audio`, `enrollment`; relative audio paths are resolved against the manifest. The launcher uses only local files and a duration-based generation budget. CPU debugging requires `--device cpu --dtype float32`.

The installed FAME package also supports `TargetSpeakerASR.from_pretrained(path)` and `fame --model path ...`. This format requires FAME 0.2.0 or newer for that installed wrapper; the included standard custom code does not require installing the FAME package itself.

## Architecture and precision

The unified state dict has `audio_encoder.*` (enrollment-prefix WavLM), `projector.*` (frame stacking factor 4), and `language_model.*` (Qwen text decoder and independent output head). WavLM/projector retain FP32; Qwen retains BF16. There is no quantization, parameter tying, or modification of retained weight values. The unused Qwen audio tower is absent. Strict FP32 module protection preserves WavLM/projector when loading the model with BF16 defaults. The original Qwen decoder/generation methods are reused.

Mixture and enrollment are separately encoded before transformer attention. Audio is downmixed and resampled to 16 kHz. Enrollment uses the first four seconds or right zero padding, then its own normalization; mixture is independently normalized before batch padding. The original prompt, audio token counts, masks, EOS handling and default repetition penalty are preserved.

`save_pretrained` / `from_pretrained` support standard model and processor serialization. Model weights contain all required parameters rather than adapter references. `checksums.json` covers the distributed payload; a standard user-generated `save_pretrained` directory need not include that optional manifest.

## Scope and attribution

Checkpoint-111000 was trained using LibriSpeech train-clean-100/train-clean-360 and DNS5 noise augmentation. Historical read-speech mixture evaluation reported aggregate WER 4.64% and speaker error rate 0.45% over 43,100 target queries; these are historical results, not a fresh benchmark of this packaging. See the code repository for evaluation details and serialization/inference validation.

Streaming, automatic long-file segmentation, non-English accuracy, timestamps, absent-target behavior, multi-device placement, generic ASR pipeline integration and vLLM serving are not established by this release. The supported inference inputs include both mixture and enrollment audio.

WavLM encoder weights retain **CC BY-SA 3.0** with modification/attribution notices (`LICENSE-ENCODER.txt`). Projector, inference code, Qwen text weights and tokenizer assets use **Apache-2.0** (`LICENSE-CODE.txt`). See `THIRD_PARTY_NOTICES.md`. The code license does not replace component model licenses.
