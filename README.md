# FAME

[中文说明](README_zh.md)

Enrollment-conditioned target-speaker automatic speech recognition with a WavLM-Large encoder, a frame-stacking projector, and the frozen Qwen3-ASR-1.7B text decoder.

Given a mixture recording and a short reference recording of the desired speaker, FAME transcribes that speaker directly. This first release provides offline file inference, a Python API, a JSONL batch CLI, and an inference-only export of checkpoint **111000**. English is the evaluated language. The model does not output separated audio or speaker timestamps.

## Install

Python 3.12 and a CUDA GPU are the tested environment. Install PyTorch 2.6 for your CUDA environment, then:

```bash
git clone https://github.com/wangyushi2025/FAME.git
cd FAME
python -m pip install .
fame --help
```

The package pins `qwen-asr==0.0.6` and `transformers==4.57.6` to preserve the experiment's model and generation behavior. No vLLM or FlashAttention installation is required. See [the tested environment](docs/environment.txt) and [validation](docs/VALIDATION.md).

## Model directory

The primary release is `FAME-checkpoint-111000-hf.tar.gz`, a complete Transformers custom-model directory. Extract it once; no external Qwen/WavLM model download is required. Install Python/CUDA dependencies before offline use. Weights are hosted at [YushiWang2025/FAME](https://huggingface.co/YushiWang2025/FAME).

```text
FAME-checkpoint-111000-hf/
  config.json                         # Complete architecture, model_type=fame
  generation_config.json
  model.safetensors.index.json         # All 804 tensors in one index
  model-00001-of-00003.safetensors
  model-00002-of-00003.safetensors
  model-00003-of-00003.safetensors
  processor_config.json
  preprocessor_config.json
  tokenizer.json
  tokenizer_config.json
  chat_template.jinja
  configuration_fame.py
  modeling_fame.py
  processing_fame.py
  ...                                 # Required local implementation modules
  run_infer.py
  checksums.json
  README.md / licenses / attribution
```

Weights use `audio_encoder.*`, `projector.*`, and `language_model.*` namespaces. All original FP32 WavLM/projector and BF16 Qwen values are retained. The original Qwen audio tower, duplicate processor assets, training state and caches are omitted. This is a custom architecture loaded through `trust_remote_code=True`, not an architecture built into stock Transformers. See [the model card and interface](docs/HF_MODEL.md).

Download the [complete offline archive](https://huggingface.co/YushiWang2025/FAME/resolve/main/releases/FAME-checkpoint-111000-hf.tar.gz?download=true) and its [SHA-256 checksum](https://huggingface.co/YushiWang2025/FAME/resolve/main/releases/FAME-checkpoint-111000-hf.sha256?download=true). The archive contains every required model component and local custom code; Python dependencies are installed separately.

For standard Hub use, load `YushiWang2025/FAME` with `AutoModel` / `AutoProcessor` and `trust_remote_code=True` while online. To download the model directory for later offline use without also downloading the archive:

```bash
hf download YushiWang2025/FAME --local-dir checkpoints/FAME-checkpoint-111000-hf --exclude 'releases/*'
```

```bash
tar -xzf FAME-checkpoint-111000-hf.tar.gz
python FAME-checkpoint-111000-hf/run_infer.py --audio mixture.wav --enrollment speaker.wav
```

The complete package includes its custom model code and standalone launcher; no FAME package install or Git clone is needed once dependencies are available. The installed CLI/API require FAME 0.2.0 or newer for this directory format. The older component/adapter directories remain supported by the installed API.

## Transcribe one recording

```bash
fame --model checkpoints/FAME-checkpoint-111000-hf \
  --audio /path/to/mixture.wav \
  --enrollment /path/to/speaker.wav \
  --device cuda:0
```

Audio is downmixed by averaging channels and resampled to 16 kHz. Enrollment uses the first four seconds, or is padded with zeros on the right if shorter. Mixture and prepared enrollment are independently normalized using the saved WavLM feature extractor **before batch padding**. A clean enrollment recording containing only the target speaker is preferable.

The unified model directory loads every component locally and does not use `--base-model`. CPU debugging requires `--device cpu --dtype float32`. For old adapter-only bundles, the legacy `--base-model` override remains available.

## Transformers API

```python
from transformers import AutoModel, AutoProcessor

path = "checkpoints/FAME-checkpoint-111000-hf"
processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, local_files_only=True)
model = AutoModel.from_pretrained(path, trust_remote_code=True, local_files_only=True,
                                 dtype="auto").to("cuda:0").eval()
inputs = processor(audio="mixture.wav", enrollment="speaker.wav", return_tensors="pt").to("cuda:0")
ids = model.generate(**inputs, max_new_tokens=256, do_sample=False, repetition_penalty=1.05)
print(processor.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
                             clean_up_tokenization_spaces=False))
```

`generate` returns prompt + generated IDs. The processor accepts file paths or NumPy waveform arrays, batches, and either one shared enrollment or a reference per recording. `sampling_rate` applies to arrays; file sample rates are read from each file. `AutoModelForCausalLM` is also supported.

Use `dtype="auto"` and `.to(device)` to preserve original component precision. The model keeps encoder/projector in FP32 while Qwen remains BF16. Do not globally cast the whole model to BF16 when preserving encoder precision.

Standard serialization is supported:

```python
model.save_pretrained("saved-fame", max_shard_size="2GB")
processor.save_pretrained("saved-fame")
```

The convenience API remains available:

```python
from target_speaker_asr import TargetSpeakerASR
model = TargetSpeakerASR.from_pretrained("checkpoints/FAME-checkpoint-111000-hf")
print(model.transcribe(audio="mixture.wav", enrollment="speaker.wav"))
```

## Batch CLI

Create a JSONL manifest. Audio paths are relative to the manifest file or absolute; IDs must be unique:

```json
{"id":"sample-1","audio":"mixture.wav","enrollment":"speaker-a.wav"}
{"id":"sample-2","audio":"mixture.wav","enrollment":"speaker-b.wav"}
```

```bash
fame --model checkpoints/FAME-checkpoint-111000-hf \
  --manifest examples/batch.jsonl --batch-size 2 --output results/predictions.jsonl
```

Output includes `id`, `text`, `generated_tokens`, `stopped_on_eos`, and `token_budget`. Existing output files are refused. Batch mode holds the manifest and results in memory; it is intended for modest file collections, not a resumable benchmark service. `examples/batch.jsonl` documents the schema; provide your own audio files or build the LibriSpeech example below.

Decoding is greedy, with repetition penalty 1.05 and EOS IDs inherited from the base model. The duration budget is `min(1024, max(128, ceil(longest_audio_seconds * 8 + 64)))`, capped by `--max-new-tokens`. A result with `stopped_on_eos=false` may be truncated. The default prompt limit is 8192 tokens; longer recordings are rejected instead of silently clipped. Automatic segmentation, streaming, and multilingual validation are outside v0.1.

## Reproducible example

To build a two-speaker example from a local **LibriSpeech test-clean** copy:

```bash
python scripts/prepare_librispeech_demo.py \
  --librispeech /path/to/LibriSpeech/test-clean --output examples/demo
fame --model checkpoints/FAME-checkpoint-111000-hf \
  --manifest examples/demo/batch.jsonl --batch-size 2
```

The script creates a deterministic RMS-balanced mixture and two separate enrollment files, with source utterance IDs. Audio is generated locally and is not bundled with the code. See [examples](examples/README.md).

## Export the unified model

From the verified compact offline bundle:

```bash
python scripts/export_hf_model.py \
  --bundle /path/to/FAME-offline-checkpoint-111000 \
  --output checkpoints/FAME-checkpoint-111000-hf
python scripts/verify_bundle.py checkpoints/FAME-checkpoint-111000-hf
tar -czf FAME-checkpoint-111000-hf.tar.gz -C checkpoints FAME-checkpoint-111000-hf
```

The exporter copies every retained tensor into unified shards without dtype conversion and verifies each value bitwise. Shard names and parameter prefixes change; tensor values do not. All model components live in one weight index and all architecture settings in one top-level config. There are no external base-model references to resolve during loading.

For the original experiment-to-compact conversion, `scripts/export_checkpoint.py` and `scripts/build_offline_bundle.py` are retained as migration tools. They are not bundled into the inference model directory. `checksums.json` covers the distributed directory; a user-created standard `save_pretrained` directory can also be loaded without that optional manifest.

## Evaluation

The existing checkpoint-111000 evaluation records report:

| Dataset | Target-speaker samples | WER (%) | Speaker error rate (%) |
| --- | ---: | ---: | ---: |
| Libri2Mix clean | 6,000 | 2.05 | 0.03 |
| Libri2Mix both | 6,000 | 4.74 | 0.15 |
| Libri3Mix clean | 9,000 | 4.14 | 0.21 |
| Libri3Mix both | 9,000 | 10.59 | 1.32 |
| LibriSpeechMix 2 speakers | 5,240 | 1.97 | 0.06 |
| LibriSpeechMix 3 speakers | 7,860 | 2.55 | 0.52 |
| Overall | 43,100 | 4.64 | 0.45 |

These are historical experiment results, not a fresh full evaluation of this release. A mixture is counted once per target speaker. SER here means **speaker** error rate, not sentence error rate. Exact counts are in [evaluation.json](docs/evaluation.json). See [evaluation details](docs/EVALUATION.md) before comparing numbers across systems.

## License and attribution

Code is Apache-2.0. The fine-tuned encoder is derived from `microsoft/wavlm-large`; its model card links to CC BY-SA 3.0, so encoder weights are distributed under that license with attribution. The projector uses Apache-2.0. The retained Qwen text weights and assets use their upstream Apache-2.0 license; the full archive redistributes them with attribution. The code license does not replace model or dataset licenses. See [third-party notices](THIRD_PARTY_NOTICES.md).

FAME is a research inference release. Training code, training audio, private meeting recordings, experiment logs, and optimizer states are not included.
