# Publishing v0.1.0

The intended code repository is `wangyushi2025/FAME`. The local Git repository is initialized on `main`; its origin points to that URL. Model tensors remain outside the code checkout.

## Code

Create an empty repository under the intended GitHub account, then push `main`. Do not initialize the remote with a separate README or license; the prepared commit contains both. The source archive can also be extracted into a new checkout. Once the repository exists, connected GitHub tools can upload the prepared code if shell authentication is unavailable.

## Weights

Attach the `FAME-checkpoint-111000` archive to the v0.1.0 GitHub Release, alongside the release checksum file. Alternatively upload the extracted bundle directory to a Hugging Face model repository and provide that ID to the API. Keep both model component licenses and the model card. There is no single blanket model license; do not label the whole bundle Apache-2.0.

Update the code README's weight-download section with the actual published asset URL or Hub ID and its SHA-256. The model card also links back to the code repository. Tag the exact published code commit `v0.1.0` after any URL changes.

## Validation scope

See `VALIDATION.md` and `validation.json`. The release has not rerun the complete historical benchmark. Do not describe the aggregate historical metrics as a new release benchmark. The generated LibriSpeech demo audio is local validation material; the code repository includes its construction script rather than redistributing recordings.
