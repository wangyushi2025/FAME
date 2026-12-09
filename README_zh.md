# FAME 🎧

[English](README.md) · **[🤗 下载模型权重](https://huggingface.co/YushiWang2025/FAME/tree/main)**

目标说话人语音识别：输入混合语音和目标说话人的参考录音，输出该说话人的文本。模型由 WavLM-Large 和 Qwen3-ASR-1.7B 文本解码器组成。当前评测语言为英语。

> 🧪 FAME 仅在基于 LibriSpeech 合成的数据上进行训练，尚未检查泛化能力。

![FAME 模型结构](assets/fame-architecture.png)

## 🎧 三说话人试听样例

来自 **Libri3Mix test / mix_both**，三人 WER 均为 **0%**，SER 为 **0%**。**以下参考与预测文本均来自混合语音中的目标说话人，不是注册语音的文本。**

**Mixture 文件名：**

`2300-131720-0021_1580-141083-0033_3729-6852-0002.wav`

[▶️ 播放混合语音](https://yushiwang2025-fame-demo.static.hf.space/#mixture) · 10.95 s

[![混合语音的语谱图](assets/demo/mixture-spectrogram.png)](https://yushiwang2025-fame-demo.static.hf.space/#mixture)

**说话人 2300** · 混合语音中目标句长 10.95 s

[▶️ 播放 4 秒注册语音（仅作说话人参考）](https://yushiwang2025-fame-demo.static.hf.space/#speaker-2300)

[![注册语音的语谱图 · 2300](assets/demo/enroll-2300-spectrogram.png)](https://yushiwang2025-fame-demo.static.hf.space/#speaker-2300)

<details>
<summary>混合语音中的目标说话人文本（非注册语音）</summary>

**混合语音中的参考文本**

THE STREET CONDUCTORS WERE OF THE OVERHEAD POLE LINE CONSTRUCTION AND WERE INSTALLED BY THE CONSTRUCTION COMPANY THAT HAD BEEN ORGANIZED BY EDISON TO BUILD AND EQUIP CENTRAL STATIONS

**混合语音中的预测文本**

The street conductors were of the overhead pole line construction and were installed by the construction company that had been organized by edison to build and equip central stations.

</details>

**说话人 1580** · 混合语音中目标句长 7.45 s

[▶️ 播放 4 秒注册语音（仅作说话人参考）](https://yushiwang2025-fame-demo.static.hf.space/#speaker-1580)

[![注册语音的语谱图 · 1580](assets/demo/enroll-1580-spectrogram.png)](https://yushiwang2025-fame-demo.static.hf.space/#speaker-1580)

<details>
<summary>混合语音中的目标说话人文本（非注册语音）</summary>

**混合语音中的参考文本**

I WAS HOPING THAT IF THE PAPER ON WHICH HE WROTE WAS THIN SOME TRACE OF IT MIGHT COME THROUGH UPON THIS POLISHED SURFACE NO I SEE NOTHING

**混合语音中的预测文本**

I was hoping that if the paper on which he wrote was thin some trace of it might come through upon this polished surface no I see nothing.

</details>

**说话人 3729** · 混合语音中目标句长 8.78 s

[▶️ 播放 4 秒注册语音（仅作说话人参考）](https://yushiwang2025-fame-demo.static.hf.space/#speaker-3729)

[![注册语音的语谱图 · 3729](assets/demo/enroll-3729-spectrogram.png)](https://yushiwang2025-fame-demo.static.hf.space/#speaker-3729)

<details>
<summary>混合语音中的目标说话人文本（非注册语音）</summary>

**混合语音中的参考文本**

IN ORDER TO PLEASE HER I SPOKE TO HER OF THE ABBE CONTI AND I HAD OCCASION TO QUOTE TWO LINES OF THAT PROFOUND WRITER

**混合语音中的预测文本**

In order to please her I spoke to her of the abbe conti and I had occasion to quote two lines of that profound writer.

</details>

四张语谱图的时间轴单位长度一致；注册语音只到 4 秒，其后留空。SER 指说话人错误率。

[音频来源与许可](assets/demo/ATTRIBUTION.md)

## 🛠️ 安装与下载

运行环境为 Python 3.12 和 CUDA GPU。先安装适配本机 CUDA 的 PyTorch 2.6，再执行：

```bash
git clone https://github.com/wangyushi2025/FAME.git
cd FAME
pip install -r requirements.txt
hf download YushiWang2025/FAME --local-dir checkpoints/FAME
```

完整 HF 目录包含全部权重、tokenizer 和三个模型实现文件，无需另外下载 Qwen 或 WavLM。依赖和模型准备好后，推理完全离线。脚本通过 `trust_remote_code=True` 加载本地模型目录中的实现。

## 🎤 单条音频

```bash
python infer.py --model checkpoints/FAME \
  --audio /path/to/mixture.wav --enrollment /path/to/speaker.wav
```

直接打印识别文本。添加 `--output prediction.jsonl` 可保存结果。

## 📚 整个测试集

准备 JSONL 清单，每行是一条目标说话人识别任务：

```json
{"id":"sample-1","audio":"audio/mixture.wav","enrollment":"audio/speaker-a.wav"}
{"id":"sample-2","audio":"audio/mixture.wav","enrollment":"audio/speaker-b.wav"}
```

[示例清单](examples/test.jsonl)。路径相对于清单文件，也可以使用绝对路径；`id` 必须唯一。

```bash
python infer.py --model checkpoints/FAME \
  --manifest /path/to/test.jsonl --batch-size 2 --output predictions.jsonl
```

结果逐条写入 JSONL。

## 📏 自动评分

评分调用 `meeteval` 的 CHiME8 文本归一化接口，并使用 `kaldialign` 计算词错误。

测试集 manifest 包含 `reference` 时，`infer.py` 在推理结束后自动计算 WER 和 SER。使用仓库提供的六份清单，无需额外评分参数。

```text
predictions.jsonl          # 预测文本
predictions.metrics.json   # WER、SER 及汇总计数
predictions.scores.jsonl   # 逐条文本、词错误和说话人判定
```

评分结果也打印到终端。所有输出文件均不覆盖已有文件。没有 `reference` 的清单只生成预测；可用 `--no-score` 关闭自动评分。SER 需要同一混合语音中所有说话人的参考文本；缺少多说话人参考时只报告 WER，SER 显示为 N/A。

也可对尚未评分的预测文件单独运行：

```bash
python score.py --manifest manifests/libri3mix_both.jsonl \
  --predictions predictions.jsonl
```

单独评分不需要加载模型或访问音频文件。

## ⚙️ 推理设置

- 音频转为单声道、16 kHz；参考录音取前 4 秒，不足时右侧补零。混合语音与参考语音分别归一化。
- CUDA 推理保留 encoder/projector 的 FP32 和 Qwen 的 BF16，无量化。CPU 调试使用 `--device cpu`，模型加载为 FP32。
- 默认贪心解码，重复惩罚为 1.05；生成预算按音频时长计算，上限 1024，可通过 `--max-new-tokens` 调低。`stopped_on_eos=false` 表示结果可能被截断。
- 默认模型 prompt 上限为 8192 tokens；不提供自动长音频切分、流式识别、分离音频和说话人时间戳。

## 📊 测试集与结果

下表为模型在这六份 manifest 上的测试结果，共 43,100 条目标说话人任务。清单公开了实际使用的 mixture、enrollment 和参考文本；同一 mixture 按每个目标说话人分别计数。

| 测试集 / Manifest | 目标说话人任务数 | WER (%) | SER (%) |
| --- | ---: | ---: | ---: |
| [Libri2Mix clean](manifests/libri2mix_clean.jsonl) | 6,000 | 2.05 | 0.03 |
| [Libri2Mix both](manifests/libri2mix_both.jsonl) | 6,000 | 4.74 | 0.15 |
| [Libri3Mix clean](manifests/libri3mix_clean.jsonl) | 9,000 | 4.14 | 0.21 |
| [Libri3Mix both](manifests/libri3mix_both.jsonl) | 9,000 | 10.59 | 1.32 |
| [LibriSpeechMix 2 speakers](manifests/librispeechmix_2.jsonl) | 5,240 | 1.97 | 0.06 |
| [LibriSpeechMix 3 speakers](manifests/librispeechmix_3.jsonl) | 7,860 | 2.55 | 0.52 |
| **合计** | 43,100 | 4.64 | 0.45 |

WER 使用 CHiME8 文本归一化，合计按总词错误数 / 总参考词数计算；SER 指说话人错误率，目标 WER 必须严格低于其他说话人的 WER，并列也计错。

所有路径相对于 `--data-root`，参考文本对应混合语音中的目标说话人，不是 enrollment 内容。数据目录布局见 [manifest 说明](manifests/README.md)。

```bash
python infer.py --model checkpoints/FAME \
  --manifest manifests/libri3mix_both.jsonl --data-root /path/to/datasets \
  --batch-size 8 --output predictions.jsonl
```

## 🛠️ 训练代码

训练代码将在未来开源。

## 📄 许可

代码/projector 和 Qwen 资源使用 Apache-2.0；WavLM encoder 权重使用 CC BY-SA 3.0。见[第三方说明](THIRD_PARTY_NOTICES.md)及模型目录内的许可证。

## 💛 致谢

感谢 [WavLM](https://github.com/microsoft/unilm/tree/master/wavlm) 和 [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) 团队开源模型与代码。FAME 基于 WavLM-Large 和 Qwen3-ASR-1.7B 文本解码器构建。
