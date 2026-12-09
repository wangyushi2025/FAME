# FAME 🎧

[中文说明](README_zh.md) · **[🤗 Download model weights](https://huggingface.co/YushiWang2025/FAME/tree/main)**

Target-speaker ASR: given a mixture recording and a reference recording of the target speaker, FAME transcribes that speaker. The model combines WavLM-Large with the Qwen3-ASR-1.7B text decoder. English is the evaluated language.

> 🧪 FAME was trained only on synthetic data built from LibriSpeech. Its generalization beyond this setting has not been evaluated.

![FAME model architecture](assets/fame-architecture.png)

## 🎧 Three-speaker listening example

A selected **Libri3Mix test / mix_both** recording with three speakers and noise. **WER is 0% for all three targets; SER is 0%.** Rechecked with the current `infer.py`.

**Mixture filename:**

`5639-40744-0019_4077-13751-0015_6930-81414-0004.wav`

**[▶️ Listen: mixture + three 4-second enrollments](https://yushiwang2025-fame-demo.static.hf.space/)** · 13.47 s

| Speaker | Original utterance | Enrollment | WER | Speaker error |
| --- | ---: | --- | ---: | ---: |
| 5639 | 12.06 s | [▶️ 4.00 s](https://yushiwang2025-fame-demo.static.hf.space/#speaker-5639) | 0% | 0 |
| 4077 | 13.47 s | [▶️ 4.00 s](https://yushiwang2025-fame-demo.static.hf.space/#speaker-4077) | 0% | 0 |
| 6930 | 9.56 s | [▶️ 4.00 s](https://yushiwang2025-fame-demo.static.hf.space/#speaker-6930) | 0% | 0 |

[![Mixture and three enrollment spectrograms](assets/demo/spectrograms.png)](https://yushiwang2025-fame-demo.static.hf.space/)

<details>
<summary>Speaker 5639 · Reference and prediction</summary>

**Reference**

WHAT YOU HAD BEST DO MY CHILD IS TO KEEP IT AND PRAY TO IT THAT SINCE IT WAS A WITNESS TO YOUR UNDOING IT WILL DEIGN TO VINDICATE YOUR CAUSE BY ITS RIGHTEOUS JUDGMENT

**Prediction**

What you had best do my child is to keep it and pray to it that since it was a witness to your undoing it will deign to vindicate your cause by its righteous judgment.

</details>

<details>
<summary>Speaker 4077 · Reference and prediction</summary>

**Reference**

A SMALL SETTLEMENT HAD BEEN FOUNDED BY MORMON FAMILIES ON SHOAL CREEK AND HERE ON THE THIRTIETH OF OCTOBER EIGHTEEN THIRTY EIGHT A COMPANY OF TWO HUNDRED AND FORTY FELL UPON THE HAPLESS SETTLERS AND BUTCHERED A SCORE

**Prediction**

A small settlement had been founded by mormon families on shoal creek and here on the thirtieth of october eighteen thirty eight a company of two hundred and forty fell upon the hapless settlers and butchered a score.

</details>

<details>
<summary>Speaker 6930 · Reference and prediction</summary>

**Reference**

THE STORY OF ITS EVIL INFLUENCE CAME BACK TO ME AND IN MY BEWILDERED CONDITION I WONDERED WHETHER THERE WAS NOT SOME TRUTH IN WHAT HAD BEEN SAID

**Prediction**

The story of its evil influence came back to me and in my bewildered condition I wondered whether there was not some truth in what had been said.

</details>

All four spectrogram panels use the same seconds-per-pixel scale; enrollment plots end at 4 s and leave the rest blank. WER uses CHiME8 text normalization; SER means speaker error rate. Durations are original utterance lengths, excluding max-mode padding. Texts describe the mixture speech; each enrollment comes from a separate utterance.

[Audio sources and licenses](assets/demo/ATTRIBUTION.md)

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
