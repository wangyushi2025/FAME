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

## Get the weights

The complete offline archive is named `FAME-offline-checkpoint-111000.tar.gz`. Extract it once; it contains the WavLM encoder, projector, Qwen text decoder/output head, processor/configuration files, and the required FAME runtime code. The public download location is pending publication. Python/CUDA dependencies must be installed beforehand; no model download or Git clone is needed on the offline machine.

```bash
tar -xzf FAME-offline-checkpoint-111000.tar.gz
python FAME-offline-checkpoint-111000/run_infer.py \
  --audio mixture.wav --enrollment speaker.wav
```

The archive preserves the original FP32 WavLM/projector and BF16 Qwen tensors. It removes only the unused Qwen audio tower, redundant processor assets and non-inference files. It does not quantize weights or tie the independent output head to input embeddings. Qwen's original decoder/generation methods are retained. See [offline instructions](docs/OFFLINE.md).

If you installed the package, the normal API and CLI also discover the bundled Qwen directory automatically. The earlier adapter-only `FAME-checkpoint-111000` format remains supported; that format downloads the pinned Qwen base unless a local override is supplied. Both formats originate from `Qwen/Qwen3-ASR-1.7B`, revision `7278e1e70fe206f11671096ffdd38061171dd6e5`.

```bash
python scripts/verify_bundle.py checkpoints/FAME-offline-checkpoint-111000
```

## Transcribe one recording

```bash
fame --model checkpoints/FAME-offline-checkpoint-111000 \
  --audio /path/to/mixture.wav \
  --enrollment /path/to/speaker.wav \
  --device cuda:0
```

Audio is downmixed by averaging channels and resampled to 16 kHz. Enrollment uses the first four seconds, or is padded with zeros on the right if shorter. Mixture and prepared enrollment are independently normalized using the saved WavLM feature extractor **before batch padding**. A clean enrollment recording containing only the target speaker is preferable.

The full archive loads Qwen locally without `--base-model`. Pass `--local-files-only` to enforce offline resolution. For legacy adapter bundles, supply `--base-model /path/to/Qwen3-ASR-1.7B --local-files-only`. An explicit base override must match the bundled model format; the compact full format requires its decoder-only layout. CPU inference requires `--device cpu --dtype float32` and is much slower.

## Python API

```python
from target_speaker_asr import TargetSpeakerASR

model = TargetSpeakerASR.from_pretrained(
    "checkpoints/FAME-offline-checkpoint-111000", device="cuda:0"
)
text = model.transcribe(audio="mixture.wav", enrollment="speaker.wav")
print(text)

results = model.transcribe_batch(
    [("mixture.wav", "speaker-a.wav"), ("mixture.wav", "speaker-b.wav")],
    batch_size=2,
)
for result in results:
    print(result.text, result.stopped_on_eos)
```

`from_pretrained` also accepts a Hugging Face model repository ID once a FAME bundle is uploaded. Use `revision=` to pin the FAME bundle. SHA-256 checks are enabled by default.

## Batch CLI

Create a JSONL manifest. Audio paths are relative to the manifest file or absolute; IDs must be unique:

```json
{"id":"sample-1","audio":"mixture.wav","enrollment":"speaker-a.wav"}
{"id":"sample-2","audio":"mixture.wav","enrollment":"speaker-b.wav"}
```

```bash
fame --model checkpoints/FAME-offline-checkpoint-111000 \
  --manifest examples/batch.jsonl --batch-size 2 --output results/predictions.jsonl
```

Output includes `id`, `text`, `generated_tokens`, `stopped_on_eos`, and `token_budget`. Existing output files are refused. Batch mode holds the manifest and results in memory; it is intended for modest file collections, not a resumable benchmark service. `examples/batch.jsonl` documents the schema; provide your own audio files or build the LibriSpeech example below.

Decoding is greedy, with repetition penalty 1.05 and EOS IDs inherited from the base model. The duration budget is `min(1024, max(128, ceil(longest_audio_seconds * 8 + 64)))`, capped by `--max-new-tokens`. A result with `stopped_on_eos=false` may be truncated. The default prompt limit is 8192 tokens; longer recordings are rejected instead of silently clipped. Automatic segmentation, streaming, and multilingual validation are outside v0.1.

## Reproducible example

To build a two-speaker example from a local **LibriSpeech test-clean** copy:

```bash
python scripts/prepare_librispeech_demo.py \
  --librispeech /path/to/LibriSpeech/test-clean --output examples/demo
fame --model checkpoints/FAME-offline-checkpoint-111000 \
  --manifest examples/demo/batch.jsonl --batch-size 2
```

The script creates a deterministic RMS-balanced mixture and two separate enrollment files, with source utterance IDs. Audio is generated locally and is not bundled with the code. See [examples](examples/README.md).

## Build a precision-preserving offline archive

First export the original adapter weights:

```bash
python scripts/export_checkpoint.py \
  --checkpoint /path/to/checkpoint-111000 \
  --wavlm-preprocessor /path/to/original/WavLM_large \
  --output checkpoints/FAME-checkpoint-111000
```

Then assemble the compact complete bundle from the pinned local Qwen source:

```bash
python scripts/build_offline_bundle.py \
  --bundle checkpoints/FAME-checkpoint-111000 \
  --base-model-dir /path/to/Qwen3-ASR-1.7B \
  --output checkpoints/FAME-offline-checkpoint-111000
tar -czf FAME-offline-checkpoint-111000.tar.gz -C checkpoints FAME-offline-checkpoint-111000
```

The exporter checks every retained Qwen tensor bitwise, preserves encoder/projector file hashes, and writes a checksum manifest. It rejects unknown Qwen tensor groups rather than silently discarding them. Source Qwen shards must match the validated base hashes. The offline archive includes only executable FAME modules, not export tools, tests, cached downloads, training state or datasets.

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
