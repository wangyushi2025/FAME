# Test manifests / 测试集清单

These six JSONL files define the mixture, enrollment and reference text used for evaluation. Each line is one target-speaker query, with paths relative to the dataset root. Audio is not included in this directory.

六份 JSONL 定义评测使用的混合语音、注册语音和参考文本。每行对应一个目标说话人任务，路径相对于数据集根目录，本目录不包含音频。

## Enrollment selection / 注册语音选择

> **Default rule:** choose the **first utterance in utterance-ID order from the same speaker and the same chapter, excluding the target utterance in the mixture**. For example, a target ending in `-0000` uses `-0001`; other targets normally use `-0000`. Inference uses the first four seconds, right-padding shorter recordings with zeros.
>
> **默认规则：从同一说话人、同一章节中，按语句 ID 顺序选择首条非目标语句作为 enroll**（排除混合语音中的目标语句）。例如，目标语句以 `-0000` 结尾时选 `-0001`，其他目标语句通常选 `-0000`。推理时取前 4 秒，不足时右侧补零。

**Exception — speaker 672 (Taylor Burton-Edward):** this reader deliberately changes his timbre to imitate different characters. Such character voices can make enrollment unrepresentative of the target speaker's voice and conflict with the goal of target-speaker speech recognition. His enrollments were therefore carefully screened rather than selected by the default rule. The released manifests preserve these curated choices: chapter `122797`, utterance suffixes `0006`, `0009`, `0010`, `0012`, `0014`, `0061`, and `0063`. This exception is preserved across all six manifests.

**例外——说话人 672（Taylor Burton-Edward）：**该朗读者会刻意改变音色以模仿不同角色，这类角色化发声可能无法代表目标人的音色，不符合目标说话人语音识别的宗旨。因此，对他的 enroll 做了精细筛选，而非直接套用默认规则。发布的清单保留了这些筛选结果：章节 `122797`，语句编号为 `0006`、`0009`、`0010`、`0012`、`0014`、`0061` 和 `0063`。六份清单均保留了该例外的筛选结果。

The JSONL `enrollment` field is authoritative for reproducing the reported results; do not regenerate enrollments using the default rule alone.

复现已报告结果时，以 JSONL 的 `enrollment` 字段为准，不要仅按默认规则重新生成 enroll。

## Dataset layout / 数据目录

Pass the parent directory below as `--data-root`. Existing dataset folders can be linked into it using these names; no audio conversion is needed.

将下面的总目录传给 `--data-root`。已有数据集可用软链接按这些名字组织，无需转换音频。

```text
datasets/
├── Libri2Mix/
│   └── wav16k/max/test/{mix_clean,mix_both}/...wav
├── Libri3Mix/
│   └── wav16k/max/test/{mix_clean,mix_both}/...wav
├── test-clean/
│   └── <speaker>/<chapter>/...flac
└── LibriSpeechMix/
    ├── test-clean-2mix/...wav
    └── test-clean-3mix/...wav
```

Libri2Mix/Libri3Mix use **16 kHz, max, test** mixtures. LibriSpeechMix uses its supplied mixtures. **All six manifests share original LibriSpeech test-clean FLAC enrollments at `test-clean/<speaker>/<chapter>/<utterance>.flac`.** Link your existing `LibriSpeech/test-clean` directory to `datasets/test-clean` if needed.

Libri2Mix/Libri3Mix 使用 **16 kHz / max / test** 混合语音，LibriSpeechMix 使用其已有混合语音。**六份清单统一使用原版 LibriSpeech test-clean FLAC 作为 enroll，路径为 `test-clean/<speaker>/<chapter>/<utterance>.flac`。**可将已有的 `LibriSpeech/test-clean` 软链接到 `datasets/test-clean`。

The 181 distinct WAV enrollments previously referenced under `LibriSpeechMix/original/LibriSpeech/test-clean` were checked against the corresponding original LibriSpeech FLAC files: sample rates and decoded samples are identical. This path simplification preserves the enrollment utterances and audio samples; no conversion is needed.

原先位于 `LibriSpeechMix/original/LibriSpeech/test-clean` 下的 181 个不同 WAV enroll 已逐一与原版 LibriSpeech 对应 FLAC 核对：采样率和解码后的样本完全一致。本次简化仅统一路径，保留原有 enroll 语句及音频样本，无需转换音频。

## Fields / 字段

- `id`: unique query ID within this manifest / 本清单内唯一任务 ID。
- `audio`: mixture path relative to the dataset root / 混合语音相对路径。
- `enrollment`: speaker-reference path relative to the same root / 注册语音相对路径。
- `target_speaker`: target speaker ID / 目标说话人 ID。
- `reference`: target transcript **in the mixture**, not enrollment content / **混合语音中**目标说话人的参考文本，非注册语音文本。

```json
{
  "id": "1089-134686-0000_2094-142345-0037_4446-2271-0014__spk_1089",
  "audio": "Libri3Mix/wav16k/max/test/mix_both/1089-134686-0000_2094-142345-0037_4446-2271-0014.wav",
  "enrollment": "test-clean/1089/134686/1089-134686-0001.flac",
  "target_speaker": "1089",
  "reference": "HE HOPED THERE WOULD BE STEW FOR DINNER TURNIPS AND CARROTS AND BRUISED POTATOES AND FAT MUTTON PIECES TO BE LADLED OUT IN THICK PEPPERED FLOUR FATTENED SAUCE"
}
```

## Run / 运行

```bash
python infer.py --model checkpoints/FAME \
  --manifest manifests/libri3mix_both.jsonl --data-root /path/to/datasets \
  --batch-size 8 --output predictions.jsonl
```

Choose another JSONL for another test set. Without `--data-root`, paths are resolved against the manifest's directory. After inference, the runner automatically computes WER and SER using the references in these manifests. With `--output predictions.jsonl`, it also writes `predictions.metrics.json` and `predictions.scores.jsonl`.

换用其他 JSONL 即可运行其他测试集。不提供 `--data-root` 时，仍按清单所在目录解析路径。推理完成后，脚本自动用这些清单中的参考文本计算 WER、SER。指定 `--output predictions.jsonl` 时，还会输出 `predictions.metrics.json` 和 `predictions.scores.jsonl`。

## Score existing predictions / 对已有预测评分

```bash
python score.py --manifest manifests/libri3mix_both.jsonl \
  --predictions predictions.jsonl
```

`score.py` reads the manifest and an unscored prediction JSONL without loading a model or checking audio paths. Predictions may use either `text` or `hypothesis`. All manifest IDs must have exactly one prediction. Each included test manifest has the full two-/three-speaker reference groups required for SER. Existing report files are refused. Use `--no-score` with `infer.py` for prediction-only runs.

`score.py` 无需模型或音频即可对尚未评分的 JSONL 评分，预测字段支持 `text` 或 `hypothesis`。每个 manifest ID 必须有且只有一条预测。六份测试清单均包含 SER 所需的完整双人/三人参考文本组。已有报告文件不会覆盖；仅需推理时可加 `--no-score`。

## Reported results / 评测结果

| Test set / Manifest | Target-speaker queries | WER (%) | SER (%) |
| --- | ---: | ---: | ---: |
| [Libri2Mix clean](libri2mix_clean.jsonl) | 6,000 | 2.05 | 0.03 |
| [Libri2Mix both](libri2mix_both.jsonl) | 6,000 | 4.74 | 0.15 |
| [Libri3Mix clean](libri3mix_clean.jsonl) | 9,000 | 4.14 | 0.21 |
| [Libri3Mix both](libri3mix_both.jsonl) | 9,000 | 10.59 | 1.32 |
| [LibriSpeechMix 2 speakers](librispeechmix_2.jsonl) | 5,240 | 1.97 | 0.06 |
| [LibriSpeechMix 3 speakers](librispeechmix_3.jsonl) | 7,860 | 2.55 | 0.52 |
| **Overall** | 43,100 | 4.64 | 0.45 |

Exact counts and unrounded percentages: [results.json](results.json). Distinct mixtures per file, in table order: 3,000 / 3,000 / 3,000 / 3,000 / 2,620 / 2,620. Query counts count target speakers rather than distinct mixtures.

WER uses CHiME8 normalization and the overall WER is weighted by reference-word count. SER is speaker error rate: the hypothesis must have strictly lower WER against the target reference than every other speaker reference from that mixture; ties count as errors.

精确计数见 [results.json](results.json)。WER 按参考词数加权；SER 为说话人错误率，并列计错。

## Sources / 来源

- [LibriMix](https://github.com/JorisCos/LibriMix): Libri2Mix and Libri3Mix.
- [LibriSpeech](https://www.openslr.org/12/): speech, transcripts and enrollments (CC BY 4.0).
- LibriSpeechMix: supplied `test-clean-2mix` and `test-clean-3mix` mixtures; enrollments use the shared original LibriSpeech FLAC files above.

Audio remains subject to its dataset terms. LibriMix noisy mixtures also include WHAM! noise (CC BY-NC 4.0). These manifests distribute paths and reference text rather than recordings.
