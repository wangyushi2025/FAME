# FAME

基于 WavLM-Large、帧堆叠 projector 和冻结的 Qwen3-ASR-1.7B 解码器，实现目标说话人语音识别。输入混合语音和目标说话人的参考录音，输出该说话人的识别文本。

首版发布 checkpoint-111000 的推理代码与独立权重包，支持单文件、Python API 和 JSONL 批量推理。当前验证语言为英语。

## 模型目录与加载

当前主版本为统一的 Transformers 自定义模型目录 `FAME-checkpoint-111000-hf`：顶层 `config.json` 描述完整架构；一个权重索引管理 WavLM、projector、Qwen 文本解码器的全部权重；processor/tokenizer 和模型实现代码放在同一目录。

Python/CUDA 依赖事先安装好后，下载单个压缩包并解压，即可离线运行，不再单独下载 Qwen 或 WavLM：

```bash
python FAME-checkpoint-111000-hf/run_infer.py --audio mixture.wav --enrollment speaker.wav
```

标准接口：

```python
from transformers import AutoModel, AutoProcessor

path = "FAME-checkpoint-111000-hf"
processor = AutoProcessor.from_pretrained(path, trust_remote_code=True, local_files_only=True)
model = AutoModel.from_pretrained(path, trust_remote_code=True, local_files_only=True,
                                 dtype="auto").to("cuda:0").eval()
inputs = processor(audio="mixture.wav", enrollment="speaker.wav", return_tensors="pt").to("cuda:0")
ids = model.generate(**inputs, max_new_tokens=256, do_sample=False, repetition_penalty=1.05)
text = processor.batch_decode(ids[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
print(text)
```

`generate` 遵循 Transformers 习惯，返回 prompt 加新生成的 token。模型和 processor 支持 `save_pretrained` / `from_pretrained`。这是 FAME 自定义模型，需要 `trust_remote_code=True`；不表示 stock Transformers 已内置 FAME，也不表示 vLLM 可以直接使用。

WavLM/projector 保留 FP32，Qwen 保留 BF16。使用 `dtype="auto"` 和 `.to(device)` 可保留组件精度，不要对整个模型执行 `.bfloat16()`。已删除未使用的 Qwen 音频编码器、重复资源及训练文件。音频仍按原版进行 16 kHz 转换、4 秒参考语音处理和分别归一化。

安装本项目时执行 `python -m pip install .`。便利接口 `TargetSpeakerASR.from_pretrained(...)` 和 `fame --model ...` 也支持新目录，要求 FAME 0.2.0 或更新版本；旧组件包仍兼容。完整使用方法、导出命令与依赖版本见 [English README](README.md) 和 [模型说明](docs/HF_MODEL.md)。模型已托管于 [YushiWang2025/FAME](https://huggingface.co/YushiWang2025/FAME)。可下载[完整离线压缩包](https://huggingface.co/YushiWang2025/FAME/resolve/main/releases/FAME-checkpoint-111000-hf.tar.gz?download=true)和[校验文件](https://huggingface.co/YushiWang2025/FAME/resolve/main/releases/FAME-checkpoint-111000-hf.sha256?download=true)。若通过 `hf download` 下载标准模型目录，请使用 `--exclude 'releases/*'`，避免额外下载包含相同权重的压缩包。

## 验证与限制

已有历史实验在六组测试集、43,100 个目标说话人样本上汇总得到 WER 4.64%、说话人错误率 0.45%。这是历史评测结果；本次打包验证单独比较原始推理与发布推理，见 [验证记录](docs/VALIDATION.md)。首版没有重新运行完整 benchmark。

首版不提供流式识别、自动长音频切分、分离后的音频或说话人时间戳。非英语、真实会议、目标说话人缺席等情形尚未通过这里的评测验证。

## 许可

代码和 projector 使用 Apache-2.0。WavLM encoder 权重按照上游模型页链接的 CC BY-SA 3.0 保留许可与归属；Qwen 基础模型及 tokenizer/processor 使用其上游 Apache-2.0。不同组件的许可见 [第三方说明](THIRD_PARTY_NOTICES.md)。
