# Publishing FAME

Code and tools: https://github.com/wangyushi2025/FAME. Model assets: https://huggingface.co/YushiWang2025/FAME.

The HF model directory must contain only its three core custom Python modules (`configuration_fame.py`, `modeling_fame.py`, `processing_fame.py`), standard configuration/tokenizer files, three indexed weight shards, model card and required licenses/attribution. Keep compatibility import wrappers, export/inference scripts and validation reports in GitHub. Do not publish `releases/` archive copies, standalone runners or separate checksum manifests into the model repository.

Use a single atomic Hub commit for code updates and file removals, then verify remote file hashes, three-module layout, public AutoConfig/AutoProcessor loading and original generation-token equivalence. Never modify or quantize retained weights during repository layout maintenance.

Encoder license: CC BY-SA 3.0. Code/projector/Qwen assets: Apache-2.0. Retain the applicable notices.
