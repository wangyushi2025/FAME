# FAME

[中文说明](README_zh.md)

Target-speaker ASR with WavLM-Large, a frame-stacking projector and the Qwen3-ASR-1.7B text decoder. Give FAME a mixture recording and a reference recording of the target speaker; it transcribes that speaker. English is the evaluated language.

## Setup

Python 3.12 and a CUDA GPU are the tested environment. Install PyTorch 2.6 for your CUDA environment, then:

```bash
git clone https://github.com/wangyushi2025/FAME.git
cd FAME
pip install -r requirements.txt
hf download YushiWang2025/FAME --local-dir checkpoints/FAME
```

The [HF directory](https://huggingface.co/YushiWang2025/FAME) includes all weights, tokenizer and model code. No separate Qwen or WavLM download is needed. Once dependencies and the model are downloaded, inference runs offline. The script loads custom code from that local directory using `trust_remote_code=True`.

## One recording

```bash
python infer.py --model checkpoints/FAME \
  --audio /path/to/mixture.wav --enrollment /path/to/speaker.wav
```

This prints the target-speaker transcript. Add `--output prediction.jsonl` to save a JSONL record.

## A test set

Create a JSONL list, one target-speaker query per line:

```json
{"id":"sample-1","audio":"audio/mixture.wav","enrollment":"audio/speaker-a.wav"}
{"id":"sample-2","audio":"audio/mixture.wav","enrollment":"audio/speaker-b.wav"}
```

Paths are relative to the JSONL file or absolute. IDs must be unique. The two lines above query different speakers in the same mixture. See [the format example](examples/test.jsonl); supply your own recordings.

```bash
python infer.py --model checkpoints/FAME \
  --manifest /path/to/test.jsonl --batch-size 2 --output predictions.jsonl
```

Results are written incrementally as JSONL with `id`, `text`, `generated_tokens`, `stopped_on_eos` and `token_budget`. Without `--output`, JSONL goes to stdout; progress goes to stderr. Existing output files are refused. An interrupted run can leave a partial output; automatic resume and benchmark scoring are not included.

## Inference details

- Audio is downmixed and resampled to 16 kHz. Enrollment uses the first four seconds, with right zero padding if shorter. Mixture and enrollment are normalized independently.
- Original precision is preserved on CUDA: FP32 encoder/projector, BF16 Qwen. No quantization. CPU debugging uses `--device cpu` and loads FP32.
- Decoding is greedy with repetition penalty 1.05. The token budget follows audio duration and is capped at 1024; lower it with `--max-new-tokens`. `stopped_on_eos=false` means the transcript may be truncated.
- No streaming, automatic long-recording segmentation, separated audio or speaker timestamps. The default model prompt limit is 8192 tokens.

The repository contains the runner, dependencies and input-format example. The three model modules (`configuration_fame.py`, `modeling_fame.py`, `processing_fame.py`) live with the weights on HF. There is no FAME package installation or separate API/CLI wrapper.

## Model and license

Checkpoint **111000**. Historical evaluation over 43,100 target-speaker queries reported **4.64% WER** and **0.45% speaker error rate**; these are original experiment results, not a fresh benchmark of this runner. Training used LibriSpeech with DNS5 noise augmentation. Non-English and absent-target accuracy are not established.

Code/projector and Qwen assets: Apache-2.0. WavLM encoder weights: CC BY-SA 3.0. See [third-party notices](THIRD_PARTY_NOTICES.md) and the licenses included with the model.
