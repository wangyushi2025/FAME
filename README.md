# FAME 🎧

[中文说明](README_zh.md) · **[🤗 Download model weights](https://huggingface.co/YushiWang2025/FAME/tree/main)**

Target-speaker ASR: given a mixture recording and a reference recording of the target speaker, FAME transcribes that speaker. The model combines WavLM-Large with the Qwen3-ASR-1.7B text decoder. English is the evaluated language.

> 🧪 FAME was trained only on synthetic data built from LibriSpeech. Its generalization beyond this setting has not been evaluated.

![FAME model architecture](assets/fame-architecture.png)

## 🎧 Three-speaker listening example

A selected noisy **Libri3Mix test / mix_both** example: **WER 0% for all three speakers; SER 0%.** **All reference/prediction texts describe the target speech in the mixture, not the enrollment recordings.**

**Mixture filename:**

`2300-131720-0021_1580-141083-0033_3729-6852-0002.wav`

[▶️ Listen to the mixture](https://yushiwang2025-fame-demo.static.hf.space/#mixture) · 10.95 s

[![Mixture spectrogram](assets/demo/mixture-spectrogram.png)](https://yushiwang2025-fame-demo.static.hf.space/#mixture)

**Speaker 2300** · Target utterance in mixture 10.95 s

[▶️ Listen to 4 s enrollment (speaker reference only)](https://yushiwang2025-fame-demo.static.hf.space/#speaker-2300)

[![Enrollment spectrogram · 2300](assets/demo/enroll-2300-spectrogram.png)](https://yushiwang2025-fame-demo.static.hf.space/#speaker-2300)

<details>
<summary>Target-speaker text in the mixture (not enrollment)</summary>

**Reference in the mixture**

THE STREET CONDUCTORS WERE OF THE OVERHEAD POLE LINE CONSTRUCTION AND WERE INSTALLED BY THE CONSTRUCTION COMPANY THAT HAD BEEN ORGANIZED BY EDISON TO BUILD AND EQUIP CENTRAL STATIONS

**Prediction from the mixture**

The street conductors were of the overhead pole line construction and were installed by the construction company that had been organized by edison to build and equip central stations.

</details>

**Speaker 1580** · Target utterance in mixture 7.45 s

[▶️ Listen to 4 s enrollment (speaker reference only)](https://yushiwang2025-fame-demo.static.hf.space/#speaker-1580)

[![Enrollment spectrogram · 1580](assets/demo/enroll-1580-spectrogram.png)](https://yushiwang2025-fame-demo.static.hf.space/#speaker-1580)

<details>
<summary>Target-speaker text in the mixture (not enrollment)</summary>

**Reference in the mixture**

I WAS HOPING THAT IF THE PAPER ON WHICH HE WROTE WAS THIN SOME TRACE OF IT MIGHT COME THROUGH UPON THIS POLISHED SURFACE NO I SEE NOTHING

**Prediction from the mixture**

I was hoping that if the paper on which he wrote was thin some trace of it might come through upon this polished surface no I see nothing.

</details>

**Speaker 3729** · Target utterance in mixture 8.78 s

[▶️ Listen to 4 s enrollment (speaker reference only)](https://yushiwang2025-fame-demo.static.hf.space/#speaker-3729)

[![Enrollment spectrogram · 3729](assets/demo/enroll-3729-spectrogram.png)](https://yushiwang2025-fame-demo.static.hf.space/#speaker-3729)

<details>
<summary>Target-speaker text in the mixture (not enrollment)</summary>

**Reference in the mixture**

IN ORDER TO PLEASE HER I SPOKE TO HER OF THE ABBE CONTI AND I HAD OCCASION TO QUOTE TWO LINES OF THAT PROFOUND WRITER

**Prediction from the mixture**

In order to please her I spoke to her of the abbe conti and I had occasion to quote two lines of that profound writer.

</details>

All spectrograms share the same seconds-per-pixel scale. Enrollment audio ends at 4 s; the rest is blank. SER means speaker error rate.

[Audio attribution](assets/demo/ATTRIBUTION.md)

## 🛠️ Setup and download

Environment: Python 3.12 and a CUDA GPU. Install PyTorch 2.6 for your CUDA environment, then:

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

## 📏 Automatic scoring

Scoring uses the `meeteval` CHiME8 normalization interface and `kaldialign` word alignment.

When the test manifest contains `reference`, `infer.py` automatically computes WER and SER after inference. The six included test manifests are ready to use; no extra scoring flag is needed.

```text
predictions.jsonl          # Predictions
predictions.metrics.json   # WER, SER and aggregate counts
predictions.scores.jsonl   # Per-query texts, word errors and speaker decisions
```

Scores are also printed to the terminal. Existing output files are not overwritten. Unlabeled manifests produce predictions only; use `--no-score` to disable scoring. SER requires the speaker references from each mixture; without multiple speaker references, WER is reported and SER is N/A.

To score an existing, unscored prediction file:

```bash
python score.py --manifest manifests/libri3mix_both.jsonl \
  --predictions predictions.jsonl
```

Standalone scoring does not load the model or access audio files.

## ⚙️ Inference settings

- Audio is converted to mono, 16 kHz. Enrollment uses the first four seconds, with right zero padding if shorter. Mixture and enrollment are normalized independently.
- CUDA inference preserves FP32 encoder/projector and BF16 Qwen weights, without quantization. For CPU debugging, use `--device cpu`; the model loads in FP32.
- Greedy decoding with repetition penalty 1.05. The generation budget follows audio duration, capped at 1024 tokens; lower it with `--max-new-tokens`. `stopped_on_eos=false` means the transcript may be truncated.
- The default model prompt limit is 8192 tokens. Automatic long-recording segmentation, streaming, separated audio and speaker timestamps are not provided.

## 📊 Test manifests and results

The released model was evaluated using these six manifests: 43,100 target-speaker queries in total. Each manifest specifies the exact mixture, enrollment and reference text used; each target speaker in a mixture counts as one query.

| Test set / Manifest | Target-speaker queries | WER (%) | SER (%) |
| --- | ---: | ---: | ---: |
| [Libri2Mix clean](manifests/libri2mix_clean.jsonl) | 6,000 | 2.05 | 0.03 |
| [Libri2Mix both](manifests/libri2mix_both.jsonl) | 6,000 | 4.74 | 0.15 |
| [Libri3Mix clean](manifests/libri3mix_clean.jsonl) | 9,000 | 4.14 | 0.21 |
| [Libri3Mix both](manifests/libri3mix_both.jsonl) | 9,000 | 10.59 | 1.32 |
| [LibriSpeechMix 2 speakers](manifests/librispeechmix_2.jsonl) | 5,240 | 1.97 | 0.06 |
| [LibriSpeechMix 3 speakers](manifests/librispeechmix_3.jsonl) | 7,860 | 2.55 | 0.52 |
| **Overall** | 43,100 | 4.64 | 0.45 |

WER uses CHiME8 text normalization; overall WER is total word errors divided by total reference words. SER means speaker error rate: the target WER must be strictly lower than every interferer WER; ties count as errors.

All paths are relative to `--data-root`. References describe the target speech in the mixture, not the enrollment. See [manifest setup](manifests/README.md) for the dataset layout.

```bash
python infer.py --model checkpoints/FAME \
  --manifest manifests/libri3mix_both.jsonl --data-root /path/to/datasets \
  --batch-size 8 --output predictions.jsonl
```

## 🛠️ Training code

Training code will be open-sourced in the future.

## 📄 License

Code/projector and Qwen assets: Apache-2.0. WavLM encoder weights: CC BY-SA 3.0. See [third-party notices](THIRD_PARTY_NOTICES.md) and the licenses included with the model.

## 💛 Acknowledgments

We thank the [WavLM](https://github.com/microsoft/unilm/tree/master/wavlm) and [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) teams for open-sourcing their models and code. FAME builds on WavLM-Large and the Qwen3-ASR-1.7B text decoder.
