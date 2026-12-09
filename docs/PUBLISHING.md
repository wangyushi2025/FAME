# Publishing FAME

The intended code repository is `wangyushi2025/FAME`. The local Git repository is initialized on `main`; its origin points to that URL. Model tensors remain outside the code checkout.

## Code

The code is published to https://github.com/wangyushi2025/FAME. Upload validated updates to `main`, check GitHub Actions, and tag the published code version used by the offline bundle.

## Complete offline weights

Publish the single `FAME-checkpoint-111000-hf.tar.gz` archive and its SHA-256 checksum through a host that supports the complete file size, such as a Hugging Face model repository. Link to that single archive from the GitHub Release and README. Do not split the archive when promising a single download. The full archive exceeds GitHub Release's per-file limit of 2 GiB: https://docs.github.com/en/repositories/releasing-projects-on-github/about-releases#storage-and-bandwidth-quotas.

The archive includes only inference assets: unchanged-precision WavLM/projector/Qwen parameters in one indexed checkpoint, a top-level config and processor, local Transformers custom code, launcher and required notices. The Qwen audio tower and training/export/test files are omitted. Its Python/CUDA dependencies must be installed before offline use; this is not a platform-specific environment image.

Keep component licenses and attribution. The encoder uses CC BY-SA 3.0; Qwen, projector and code use Apache-2.0. Do not label the entire model bundle Apache-2.0. Update the README with the final hosted URL and checksum after upload.

## Validation scope

See `VALIDATION.md` and `validation.json`. The release has not rerun the complete historical benchmark. Do not describe the aggregate historical metrics as a new release benchmark. The generated LibriSpeech demo audio is local validation material; the code repository includes its construction script rather than redistributing recordings.
