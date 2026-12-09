# FAME

目标说话人语音识别：输入混合语音和目标说话人的参考录音，输出该说话人的文本。模型由 WavLM-Large、帧堆叠 projector 和 Qwen3-ASR-1.7B 文本解码器组成。当前验证语言为英语。

## 安装与下载

已验证环境为 Python 3.12 和 CUDA GPU。先安装适配本机 CUDA 的 PyTorch 2.6，再执行：

```bash
git clone https://github.com/wangyushi2025/FAME.git
cd FAME
pip install -r requirements.txt
hf download YushiWang2025/FAME --local-dir checkpoints/FAME
```

完整 HF 目录包含全部权重、tokenizer 和三个模型实现文件，无需另外下载 Qwen 或 WavLM。依赖和模型准备好后，推理完全离线。脚本通过 `trust_remote_code=True` 加载本地模型目录中的实现。

## 单条音频

```bash
python infer.py --model checkpoints/FAME \
  --audio /path/to/mixture.wav --enrollment /path/to/speaker.wav
```

直接打印识别文本。添加 `--output prediction.jsonl` 可保存结果。

## 整个测试集

准备 JSONL 清单，每行是一条目标说话人识别任务：

```json
{"id":"sample-1","audio":"audio/mixture.wav","enrollment":"audio/speaker-a.wav"}
{"id":"sample-2","audio":"audio/mixture.wav","enrollment":"audio/speaker-b.wav"}
```

路径相对于 JSONL 文件所在目录，也可以使用绝对路径；`id` 必须唯一。同一段混合语音可用不同 enrollment 分别识别不同说话人。[示例清单](examples/test.jsonl)只说明格式，音频需自行准备。

```bash
python infer.py --model checkpoints/FAME \
  --manifest /path/to/test.jsonl --batch-size 2 --output predictions.jsonl
```

结果逐条写入 JSONL，包含 `id`、`text`、`generated_tokens`、`stopped_on_eos` 和 `token_budget`。不指定输出文件时，结果写到标准输出，进度写到标准错误。脚本拒绝覆盖已有文件。中途失败可能留下部分结果；当前不提供自动续跑和 WER 评分。

## 推理设置

- 音频转为单声道、16 kHz；参考录音取前 4 秒，不足时右侧补零。混合语音与参考语音分别归一化。
- CUDA 推理保留 encoder/projector 的 FP32 和 Qwen 的 BF16，无量化。CPU 调试使用 `--device cpu`，模型加载为 FP32。
- 默认贪心解码，重复惩罚为 1.05；生成预算按音频时长计算，上限 1024，可通过 `--max-new-tokens` 调低。`stopped_on_eos=false` 表示结果可能被截断。
- 默认模型 prompt 上限为 8192 tokens；不提供自动长音频切分、流式识别、分离音频和说话人时间戳。

GitHub 只维护推理脚本、依赖和输入示例。三个核心模型文件随 HF 权重一起下载，无需安装 FAME Python 包。

## 模型与许可

发布 checkpoint **111000**。原实验在 43,100 个目标说话人任务上汇总 WER **4.64%**、说话人错误率 **0.45%**；这是历史实验结果，本次脚本调整未重跑完整 benchmark。训练使用 LibriSpeech 和 DNS5 噪声增强，非英语及目标说话人缺席场景尚未验证。

代码/projector 和 Qwen 资源使用 Apache-2.0；WavLM encoder 权重使用 CC BY-SA 3.0。见[第三方说明](THIRD_PARTY_NOTICES.md)及模型目录内的许可证。
