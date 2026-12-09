# Example recordings

`batch.jsonl` is a schema example and references files you supply. It is not a bundled recording.

For a reproducible demonstration, run `scripts/prepare_librispeech_demo.py` against a local LibriSpeech `test-clean` copy. It reads utterances `1089-134686-0000` and `121-127105-0031`, normalizes each source to RMS 0.05, pads them to equal duration, sums them, and scales only if clipping would occur. Enrollment comes from `1089-134686-0001` and `121-127105-0000`. The generated manifest asks for both speakers from the same mixture. `sources.json` records IDs, file hashes, mixing gains, dataset citation and source transcripts when present.

The generated mixture is a simple demonstration, not the historical LibriMix benchmark mixture, and has no claimed benchmark score. Source audio is read from your own dataset installation. Consult LibriSpeech's dataset license before redistributing audio.

`demo_expected.jsonl` records the v0.1.0 BF16/SDPA outputs at batch size 2 on the validation GPU. Small numerical differences on other hardware or precisions can change individual words.
