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

The downloadable release bundle is named `FAME-checkpoint-111000`; extract it into `checkpoints/FAME-checkpoint-111000/`. Code and weights are distributed separately. The public download location is pending publication; the local release includes the complete bundle. Do not place training checkpoints in Git history.

The bundle contains the complete fine-tuned WavLM encoder, projector, tokenizer/processor, waveform preprocessor, and configuration. It downloads the frozen Qwen base from `Qwen/Qwen3-ASR-1.7B`, pinned to revision `7278e1e70fe206f11671096ffdd38061171dd6e5`. Original WavLM weights and training datasets are **not** needed for inference.

```bash
python scripts/verify_bundle.py checkpoints/FAME-checkpoint-111000
```

## Transcribe one recording

```bash
fame --model checkpoints/FAME-checkpoint-111000 \
  --audio /path/to/mixture.wav \
  --enrollment /path/to/speaker.wav \
  --device cuda:0
```

Audio is downmixed by averaging channels and resampled to 16 kHz. Enrollment uses the first four seconds, or is padded with zeros on the right if shorter. Mixture and prepared enrollment are independently normalized using the saved WavLM feature extractor **before batch padding**. A clean enrollment recording containing only the target speaker is preferable.

For an offline run, download the pinned Qwen base beforehand and pass `--base-model /path/to/Qwen3-ASR-1.7B --local-files-only`. An explicit base override is your responsibility to keep compatible with the pinned model. CPU inference requires `--device cpu --dtype float32` and is much slower.

## Python API

```python
from target_speaker_asr import TargetSpeakerASR

model = TargetSpeakerASR.from_pretrained(
    "checkpoints/FAME-checkpoint-111000", device="cuda:0"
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
fame --model checkpoints/FAME-checkpoint-111000 \
  --manifest examples/batch.jsonl --batch-size 2 --output results/predictions.jsonl
```

Output includes `id`, `text`, `generated_tokens`, `stopped_on_eos`, and `token_budget`. Existing output files are refused. Batch mode holds the manifest and results in memory; it is intended for modest file collections, not a resumable benchmark service. `examples/batch.jsonl` documents the schema; provide your own audio files or build the LibriSpeech example below.

Decoding is greedy, with repetition penalty 1.05 and EOS IDs inherited from the base model. The duration budget is `min(1024, max(128, ceil(longest_audio_seconds * 8 + 64)))`, capped by `--max-new-tokens`. A result with `stopped_on_eos=false` may be truncated. The default prompt limit is 8192 tokens; longer recordings are rejected instead of silently clipped. Automatic segmentation, streaming, and multilingual validation are outside v0.1.

## Reproducible example

To build a two-speaker example from a local **LibriSpeech test-clean** copy:

```bash
python scripts/prepare_librispeech_demo.py \
  --librispeech /path/to/LibriSpeech/test-clean --output examples/demo
fame --model checkpoints/FAME-checkpoint-111000 \
  --manifest examples/demo/batch.jsonl --batch-size 2
```

The script creates a deterministic RMS-balanced mixture and two separate enrollment files, with source utterance IDs. Audio is generated locally and is not bundled with the code. See [examples](examples/README.md).

## Export an original checkpoint

```bash
python scripts/export_checkpoint.py \
  --checkpoint /path/to/checkpoint-111000 \
  --wavlm-preprocessor /path/to/original/WavLM_large \
  --output checkpoints/FAME-checkpoint-111000
```

The export requires only the original WavLM preprocessor configuration, not its weights. It removes optimizer/scheduler/RNG state, converts tensors losslessly to safetensors, checks every tensor after conversion, and emits file checksums. It copies the checkpoint's Qwen processor and keeps the **WavLM waveform preprocessor separate**. See [model card](docs/MODEL_CARD.md) for release contents and licenses.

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

Code is Apache-2.0. The fine-tuned encoder is derived from `microsoft/wavlm-large`; its model card links to CC BY-SA 3.0, so encoder weights are distributed under that license with attribution. The projector uses Apache-2.0. The Qwen base is downloaded separately under its upstream Apache-2.0 license. The code license does not replace model or dataset licenses. See [third-party notices](THIRD_PARTY_NOTICES.md).

FAME is a research inference release. Training code, training audio, private meeting recordings, experiment logs, and optimizer states are not included.
