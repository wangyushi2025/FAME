# Third-party notices

## WavLM

The encoder derives from [microsoft/wavlm-large](https://huggingface.co/microsoft/wavlm-large), downloaded at revision `c1423ed94bb01d80a3f5ce5bc39f6026a0f4828c` and modified by enrollment-prefix target-speaker fine-tuning. The reference and mixture receive separate convolutional and positional encoding before shared transformer attention. The released encoder is the complete fine-tuned state, not a delta.

WavLM: Large-Scale Self-Supervised Pre-Training for Full Stack Speech Processing, Sanyuan Chen and colleagues, https://arxiv.org/abs/2110.13900.

The upstream model card's License section links to [Microsoft UniSpeech LICENSE](https://github.com/microsoft/UniSpeech/blob/main/LICENSE), which states **Creative Commons Attribution-ShareAlike 3.0 Unported**. A copy is included in `licenses/CC-BY-SA-3.0.txt`; exported bundles include `LICENSE-ENCODER.txt`. Encoder adaptation and redistribution retain that license and attribution. This does not assign CC BY-SA to the independent Python code or Qwen weights.

The WavLM implementation in `modeling_fame.py` and `configuration_fame.py` distributed with the HF model derives from Hugging Face Transformers WavLM code, copyright 2021 The Fairseq Authors, Microsoft Research, and The HuggingFace Inc. team, under Apache-2.0. Prefix modules implement enrollment conditioning. Apache-2.0 is included in `licenses/Apache-2.0.txt`.

## Qwen3-ASR

[Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) and [qwen-asr](https://github.com/QwenLM/Qwen3-ASR), copyright the Alibaba Qwen team, are Apache-2.0. The full offline bundle redistributes the unchanged-precision Qwen text decoder/output-head tensors and omits the unused audio tower. Tokenizer, chat template and processor assets follow Qwen3-ASR. Their upstream Apache-2.0 license applies. The Qwen text-decoder constructor in `modeling_fame.py` adapts the upstream constructor to omit the unused audio tower and inherits the upstream forward/generation implementation without rewriting it. The runtime uses qwen-asr 0.0.6.

## Data

Fine-tuning configuration records LibriSpeech train-clean-100/train-clean-360 speech and DNS5 noise, with online two-speaker/noise augmentation. The encoder also inherits upstream pretraining. No training data is distributed here. See upstream dataset terms separately.

A selected Libri3Mix test/mix_both listening example is included under `assets/demo/` in the [GitHub repository](https://github.com/wangyushi2025/FAME). Its mixture combines LibriSpeech speech (CC BY 4.0) with WHAM! noise (CC BY-NC 4.0); enrollment clips are four-second LibriSpeech excerpts. See [demo attribution](https://github.com/wangyushi2025/FAME/blob/main/assets/demo/ATTRIBUTION.md) for source IDs, modifications and audio license scopes. LibriSpeech is attributed to Vassil Panayotov, Guoguo Chen, Daniel Povey, and Sanjeev Khudanpur: https://www.openslr.org/12/. No real meeting audio or user recordings are packaged.

## FAME model format

FAME uses a custom configuration, processor and Transformers model class. Its weight index groups parameters under `audio_encoder.*`, `projector.*` and `language_model.*`. The model directory contains local custom code for Transformers `trust_remote_code` loading; upstream Qwen/Transformers runtime dependencies still apply. Component license scopes are unchanged.

## Scoring and text normalization

Scoring calls meeteval for CHiME8 normalization and standard SISO WER computation. SER compares each hypothesis against all speaker references from its mixture, counting ties as errors.

The CHiME8 text normalizer in `chime_utils/text_norm/whisper_like/` is from [chime-utils](https://github.com/chimechallenge/chime-utils), revision `152882404f572d40769ef02bf91c5a9a9cfc9c78`, copyright 2024 Samuele Cornell, and derives from [OpenAI Whisper](https://github.com/openai/whisper), copyright 2022 OpenAI. Both use the MIT license; copies are included in `licenses/CHiME-utils-MIT.txt` and `licenses/Whisper-MIT.txt`. The normalization implementation and its spelling maps retain their upstream contents. The bundled `get_txt_norm` entry point exposes CHiME8 to meeteval; other CHiME normalizers are not bundled.
