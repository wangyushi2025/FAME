# Release validation

Validation performed on 2026-12-09 for FAME v0.1.0 / checkpoint-111000. Machine: NVIDIA GeForce RTX 4090, PyTorch 2.6.0+cu124, Python 3.12.13. The tested dependency versions are listed in `environment.txt`.

## Weight and base provenance

The original encoder (487 tensors) and projector (6 tensors) were loaded with `weights_only=True`, exported to safetensors without dtype conversion, reloaded, and compared tensor by tensor using `torch.equal`. Every tensor matched exactly. All exported bundle files have SHA-256 checksums. Original `.pt` hashes are recorded in `model_config.json`.

Both local Qwen base model shard SHA-256 values match their cached upstream Hub LFS metadata. The cached download metadata consistently names revision `7278e1e70fe206f11671096ffdd38061171dd6e5`. Exact shard hashes are in `validation.json`.

The public PyPI `qwen-asr==0.0.6` wheel was compared with the experiment runtime: all Python files were identical except one removed blank line in `modeling_qwen3_asr.py`; their parsed Python syntax trees match. The installed-wheel demo used the public Qwen wheel, not a private Qwen code fork.

## Original snapshot equivalence

The original experiment snapshot loaded the original WavLM base and checkpoint `.pt` states. The release loaded only its exported bundle plus the Qwen base, without the original WavLM directory. Both used BF16 decoding, FP32 WavLM/projector master parameters, CUDA autocast, SDPA and batch size 2.

Four target-speaker queries were selected: two speakers from a Libri2Mix-clean mixture and two speakers from a Libri3Mix-both mixture. For each batch:

- Every collator output tensor was bitwise identical.
- Projected audio features and masks were bitwise identical.
- Generated token sequences were exactly identical.
- Public Python API text matched the original snapshot's decoded tokens.

Sample IDs, recognized text and results are recorded in `validation.json`. This is a small packaging-equivalence check, not a complete evaluation or a claim covering every audio length and batching configuration.

## Installed package checks

A wheel was built and installed into a separate virtual environment. Public Qwen and pinned Transformers/Hub distributions were installed there, and the `fame` executable ran from that installation. The new environment inherited other system dependencies, including PyTorch; this was **not** a fully fresh download/install of every transitive dependency.

Seven automated tests passed: audio downmix/resampling, enrollment crop/right padding, empty/nonfinite inputs, manifest path resolution/duplicate IDs/missing fields, checksum corruption/path traversal, and duration-budget limits. The CI workflow runs these tests without model weights.

The LibriSpeech demo construction script created one deterministic RMS-balanced two-speaker mixture. The installed CLI transcribed both speakers by changing enrollment, and both results stopped on EOS. Expected output is in `examples/demo_expected.jsonl`; audio is constructed locally rather than bundled with source.

Additional installed-API checks successfully transcribed with a one-second stereo 8 kHz enrollment (resampling/downmix/right padding), and confirmed that a one-token generation cap returns `stopped_on_eos=false`. Results are in `interface_smoke.json`.

## Measured workload

For the four-query equivalence subset at batch size 2, the warm public API took **2.08 seconds** for **42.51 seconds of target-query audio**, with PyTorch peak allocated memory **4.89 GiB** and peak reserved memory **5.09 GiB**. Audio is counted once per target query; mixture files are reused for different speakers. Measurements exclude model loading and downloads. They apply only to this workload and are not a minimum-memory or throughput guarantee. Exact values are in `validation.json`.

## Not validated here

No full rerun of the 43,100-sample benchmark, hosted model download, GitHub publication, streaming, long-recording segmentation, non-English recognition or absent-speaker behavior was performed. Public asset download URLs remain to be filled in after publication.

## Compact offline bundle (code 0.1.1)

The complete offline format removes Qwen's unused audio tower (317,477,504 BF16 parameters / 634,955,008 bytes), retains all 311 text-decoder/output-head tensors bitwise, and preserves encoder/projector files byte-for-byte. It stores FP32 WavLM/projector and BF16 Qwen as before; no quantization or embedding/output-head tying is performed. One minimal fast-tokenizer processor replaces duplicated assets. The package contains only runtime modules, model files/configurations, launcher, checksum manifest and necessary notices.

With an empty Hugging Face cache, Hub snapshot resolution disabled, and Internet socket/DNS calls blocked, the compact loader produced exactly the same preprocessing tensors, projected features and generated tokens as the original bundle on four unique queries (five executions, batch indices `[0,2]`, `[1,3]`, `[0]`). This covers mixed durations, clean/noisy two-/three-speaker recordings and both batch/single-query generation. No network connections were attempted. The unused audio tower is not instantiated in memory. Results are in `offline_validation.json`.

Eleven CPU unit tests pass, including embedded-path resolution, rejection of missing or escaping local bases, legacy-format compatibility, explicit overrides, and a constructor check that forbids instantiating Qwen's original audio encoder. The full archive contains model/runtime files rather than platform-specific Python/CUDA dependencies; dependencies must already be installed.

## Unified Transformers model (code 0.2.0)

The native `model_type=fame` directory stores all **804 tensors** in a single checkpoint index with three shards. Namespaces are `audio_encoder.*`, `projector.*`, and `language_model.*`. The exporter verified every retained tensor's dtype and value bitwise against the compact component bundle. Model values are unchanged; only prefixes and shard boundaries change. The unified processor uses the saved tokenizer/chat template and WavLM waveform normalization.

In a fresh custom-code/model cache with Internet connections and DNS blocked, `AutoProcessor` loaded before the model, then `AutoModel.from_pretrained(..., trust_remote_code=True, dtype="auto")` loaded with no missing or unexpected keys. Four real queries (five executions with mixed durations and batch/single-query generation) had identical input tensors, projected features and generated token sequences to the original experiment reference. Component parameter dtypes were FP32 / FP32 / BF16, and no network access or external base resolution was attempted.

The complete 5.35 GB weight state and processor were then saved with standard `save_pretrained` and reloaded through the Auto classes. **All 804 tensors retained their exact dtypes and values**, and generated tokens still matched the original reference. See `hf_validation.json`. The generation metadata omits the upstream temperature flag that is inactive under greedy decoding, because that flag prevents strict Transformers generation-config serialization; greedy outputs remain unchanged.

Fourteen CPU tests pass. New tests cover AutoConfig/AutoModel/AutoModelForCausalLM/AutoProcessor, independent processor loading, forward/generate, mixed-precision save/load and a second save/load round trip. The model reuses the canonical WavLM implementation; old component import paths remain as thin compatibility wrappers. Generic ASR pipeline, multi-device placement and vLLM compatibility are not claimed.

## Three-module Hub layout (code 0.2.2)

The native implementation is consolidated into `configuration_fame.py`, `modeling_fame.py`, and `processing_fame.py`. Old package import paths are thin aliases; model/processor logic is maintained in those three modules. The Hub tree was reduced from 29 to 19 files, removing auxiliary Python files, standalone runner, optional checksum manifest and both `releases/` assets. Required model/config/tokenizer/license files remain.

Sixteen CPU tests pass, including an optional-DeepSpeed dependency check and an exact assertion that `save_pretrained` emits only those three Python modules. With a fresh offline code cache, the complete model loaded with no missing/unexpected keys and preserved FP32 encoder/projector and BF16 decoder. Four unique real queries (five executions) had identical input tensors, projected features and output tokens to the original reference, with no network calls. All remote weight/tokenizer hashes are unchanged; publication details are recorded in `compact_hf_publication.json` and inference results in `compact_hf_validation.json`.
