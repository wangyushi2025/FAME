# FAME 🎧

[English](README.md) · **[🤗 下载模型权重](https://huggingface.co/YushiWang2025/FAME/tree/main)**

目标说话人语音识别：输入混合语音和目标说话人的参考录音，输出该说话人的文本。模型由 WavLM-Large 和 Qwen3-ASR-1.7B 文本解码器组成。当前验证语言为英语。

> 🧪 FAME 仅在基于 LibriSpeech 合成的数据上进行训练，尚未检查泛化能力。

![FAME 模型结构](assets/fame-architecture.png)

## 🎧 三说话人试听样例

来自 **Libri3Mix test / mix_both**，含三人语音与噪声。三名目标说话人的 **WER 均为 0%，SER 为 0%**，已用当前 `infer.py` 重新验证。

**Mixture 文件名：**

`5639-40744-0019_4077-13751-0015_6930-81414-0004.wav`

**[▶️ 打开试听页：mixture + 三段 4 秒 enrollment](https://yushiwang2025-fame-demo.static.hf.space/)** · 13.47 s

| 说话人 | 原始语音时长 | Enrollment | WER | 说话人错误 |
| --- | ---: | --- | ---: | ---: |
| 5639 | 12.06 s | [▶️ 4.00 s](https://yushiwang2025-fame-demo.static.hf.space/#speaker-5639) | 0% | 0 |
| 4077 | 13.47 s | [▶️ 4.00 s](https://yushiwang2025-fame-demo.static.hf.space/#speaker-4077) | 0% | 0 |
| 6930 | 9.56 s | [▶️ 4.00 s](https://yushiwang2025-fame-demo.static.hf.space/#speaker-6930) | 0% | 0 |

[![Mixture 与三个 enrollment 的语谱图](assets/demo/spectrograms.png)](https://yushiwang2025-fame-demo.static.hf.space/)

<details>
<summary>说话人 5639 · 参考文本与预测文本</summary>

**参考文本**

WHAT YOU HAD BEST DO MY CHILD IS TO KEEP IT AND PRAY TO IT THAT SINCE IT WAS A WITNESS TO YOUR UNDOING IT WILL DEIGN TO VINDICATE YOUR CAUSE BY ITS RIGHTEOUS JUDGMENT

**预测文本**

What you had best do my child is to keep it and pray to it that since it was a witness to your undoing it will deign to vindicate your cause by its righteous judgment.

</details>

<details>
<summary>说话人 4077 · 参考文本与预测文本</summary>

**参考文本**

A SMALL SETTLEMENT HAD BEEN FOUNDED BY MORMON FAMILIES ON SHOAL CREEK AND HERE ON THE THIRTIETH OF OCTOBER EIGHTEEN THIRTY EIGHT A COMPANY OF TWO HUNDRED AND FORTY FELL UPON THE HAPLESS SETTLERS AND BUTCHERED A SCORE

**预测文本**

A small settlement had been founded by mormon families on shoal creek and here on the thirtieth of october eighteen thirty eight a company of two hundred and forty fell upon the hapless settlers and butchered a score.

</details>

<details>
<summary>说话人 6930 · 参考文本与预测文本</summary>

**参考文本**

THE STORY OF ITS EVIL INFLUENCE CAME BACK TO ME AND IN MY BEWILDERED CONDITION I WONDERED WHETHER THERE WAS NOT SOME TRUTH IN WHAT HAD BEEN SAID

**预测文本**

The story of its evil influence came back to me and in my bewildered condition I wondered whether there was not some truth in what had been said.

</details>

四行语谱图的时间轴单位长度一致，enrollment 只画到 4 秒，其后留空。WER 使用 CHiME8 文本归一化；SER 指说话人错误率。时长为原始句子长度，非 max 模式补零后的长度。此处展示混合语音中各人的文本；enrollment 来自同一说话人的另一条录音。

[样例来源与音频许可](assets/demo/ATTRIBUTION.md)

## 🛠️ 安装与下载

已验证环境为 Python 3.12 和 CUDA GPU。先安装适配本机 CUDA 的 PyTorch 2.6，再执行：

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

## ⚙️ 推理设置

- 音频转为单声道、16 kHz；参考录音取前 4 秒，不足时右侧补零。混合语音与参考语音分别归一化。
- CUDA 推理保留 encoder/projector 的 FP32 和 Qwen 的 BF16，无量化。CPU 调试使用 `--device cpu`，模型加载为 FP32。
- 默认贪心解码，重复惩罚为 1.05；生成预算按音频时长计算，上限 1024，可通过 `--max-new-tokens` 调低。`stopped_on_eos=false` 表示结果可能被截断。
- 默认模型 prompt 上限为 8192 tokens；不提供自动长音频切分、流式识别、分离音频和说话人时间戳。

## 📄 许可

代码/projector 和 Qwen 资源使用 Apache-2.0；WavLM encoder 权重使用 CC BY-SA 3.0。见[第三方说明](THIRD_PARTY_NOTICES.md)及模型目录内的许可证。

## 💛 致谢

感谢 [WavLM](https://github.com/microsoft/unilm/tree/master/wavlm) 和 [Qwen3-ASR](https://github.com/QwenLM/Qwen3-ASR) 团队开源模型与代码。FAME 基于 WavLM-Large 和 Qwen3-ASR-1.7B 文本解码器构建。
