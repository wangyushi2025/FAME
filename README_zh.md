# FAME

基于 WavLM-Large、帧堆叠 projector 和冻结的 Qwen3-ASR-1.7B 解码器，实现目标说话人语音识别。输入混合语音和目标说话人的参考录音，输出该说话人的识别文本。

首版发布 checkpoint-111000 的推理代码与独立权重包，支持单文件、Python API 和 JSONL 批量推理。当前验证语言为英语。

## 安装与运行

建议使用 Python 3.12 的独立虚拟环境，先安装适合本机 CUDA 的 PyTorch 2.6，再运行：

```bash
git clone https://github.com/wangyushi2025/FAME.git
cd FAME
python -m pip install .
```

将完整离线权重包解压至 `checkpoints/FAME-offline-checkpoint-111000/`，运行：

```bash
fame --model checkpoints/FAME-offline-checkpoint-111000 \
  --audio mixture.wav --enrollment speaker.wav --device cuda:0
```

完整离线包已经包含 Qwen 文本解码器和独立输出层，不需要首次运行时下载基础模型，也不需要原始 WavLM 权重。包内还提供 `run_infer.py` 和推理代码，可在准备好 Python/CUDA 依赖后直接运行：

```bash
python FAME-offline-checkpoint-111000/run_infer.py --audio mixture.wav --enrollment speaker.wav
```

WavLM/projector 保留 FP32，Qwen 保留 BF16，未做量化或降精度。已去除未使用的 Qwen 音频编码器、重复的 tokenizer 文件，以及训练状态、日志、缓存和打包工具。必要配置及许可文件保留。详见 [离线运行说明](docs/OFFLINE.md)。

```python
from target_speaker_asr import TargetSpeakerASR

model = TargetSpeakerASR.from_pretrained("checkpoints/FAME-offline-checkpoint-111000")
print(model.transcribe(audio="mixture.wav", enrollment="speaker.wav"))
```

音频自动转单声道并重采样至 16 kHz。参考语音截取前 4 秒，不足则在右侧补零；参考语音和混合语音分别进行归一化，再做 batch padding。参考录音应尽量仅包含目标说话人。

批量 manifest 格式、示例生成、权重导出和完整参数见 [English README](README.md)。公开权重下载地址待正式发布。

## 验证与限制

已有历史实验在六组测试集、43,100 个目标说话人样本上汇总得到 WER 4.64%、说话人错误率 0.45%。这是历史评测结果；本次打包验证单独比较原始推理与发布推理，见 [验证记录](docs/VALIDATION.md)。首版没有重新运行完整 benchmark。

首版不提供流式识别、自动长音频切分、分离后的音频或说话人时间戳。非英语、真实会议、目标说话人缺席等情形尚未通过这里的评测验证。

## 许可

代码和 projector 使用 Apache-2.0。WavLM encoder 权重按照上游模型页链接的 CC BY-SA 3.0 保留许可与归属；Qwen 基础模型及 tokenizer/processor 使用其上游 Apache-2.0。不同组件的许可见 [第三方说明](THIRD_PARTY_NOTICES.md)。
