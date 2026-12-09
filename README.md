# FAME 🎧

[中文说明](README_zh.md) · **[🤗 Download model weights](https://huggingface.co/YushiWang2025/FAME/tree/main)**

Target-speaker ASR: given a mixture recording and a reference recording of the target speaker, FAME transcribes that speaker. The model combines WavLM-Large with the Qwen3-ASR-1.7B text decoder. English is the evaluated language.

> 🧪 FAME was trained only on synthetic data built from LibriSpeech. Its generalization beyond this setting has not been evaluated.

![FAME model architecture](assets/fame-architecture.png)

## 🛠️ Setup and download

Python 3.12 and a CUDA GPU are the tested environment. Install PyTorch 2.6 for your CUDA environment, then:

```bash
git clone https://github.com/wangyushi2025/FAME.git
cd FAME
pip install -r requirements.txt
hf download YushiWang2025/FAME --local-dir checkpoints/FAME
```

The complete HF directory includes all weights, the tokenizer and three model implementation files. No separate Qwen or WavLM download is needed. Once dependencies and the model are ready, inference runs entirely offline. The script loads the local model code with `trust_remote_code=True`.

## 🎤 One recording

```bash
python infer.py --model checkpoints/FAME \
  --audio /path/to/mixture.wav --enrollment /path/to/speaker.wav
```

Prints the transcript directly. Add `--output prediction.jsonl` to save the result.

## 📚 A test set

Create a JSONL manifest, one target-speaker query per line:

```json
{"id":"sample-1","audio":"audio/mixture.wav","enrollment":"audio/speaker-a.wav"}
{"id":"sample-2","audio":"audio/mixture.wav","enrollment":"audio/speaker-b.wav"}
```

[Example manifest](examples/test.jsonl). Paths are relative to the manifest or absolute; IDs must be unique.

```bash
python infer.py --model checkpoints/FAME \
  --manifest /path/to/test.jsonl --batch-size 2 --output predictions.jsonl
```

Results are written incrementally as JSONL.

## ⚙️ Inference settings

- Audio is converted to mono, 16 kHz. Enrollment uses the first four seconds, with right zero padding if shorter. Mixture and enrollment are normalized independently.
- CUDA inference preserves FP32 encoder/projector and BF16 Qwen weights, without quantization. For CPU debugging, use `--device cpu`; the model loads in FP32.
- Greedy decoding with repetition penalty 1.05. The generation budget follows audio duration, capped at 1024 tokens; lower it with `--max-new-tokens`. `stopped_on_eos=false` means the transcript may be truncated.
- The default model prompt limit is 8192 tokens. Automatic long-recording segmentation, streaming, separated audio and speaker timestamps are not provided.

## 📄 License

Code/projector and Qwen assets: Apache-2.0. WavLM encoder weights: CC BY-SA 3.0. See [third-party notices](THIRD_PARTY_NOTICES.md) and the licenses included with the model.

## 💛 Acknowledgments

We thank the [WavLM](https://github.com/microsoft/unilm/tree/master/wavlm) and [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) teams for open-sourcing their models and code. FAME builds on WavLM-Large and the Qwen3-ASR-1.7B text decoder.
