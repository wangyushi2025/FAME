# Evaluation provenance

`evaluation.json` selects only checkpoint-111000 from the existing experiment's `eval_g19_original_new_orig_enroll/wer_ser_summary.json`. Server filesystem paths were removed; exact counts and unrounded percentages were preserved.

The six datasets are the experiment's Libri2Mix clean/both, Libri3Mix clean/both, and LibriSpeechMix two-/three-speaker test manifests, using `new_orig` enrollment. Each mixture is evaluated separately for each target speaker. Enrollment audio comes from separate original LibriSpeech utterances and is prepared as a four-second cue. These are historical results, not a fresh full benchmark of the packaged release.

Recorded inference: BF16, SDPA, independent waveform normalization, prompt limit 8192, greedy generation, repetition penalty 1.05, EOS IDs 151643 and 151645, pad ID 151643. Result records include a duration-based generation budget with hard ceiling 1024, minimum 128, rate 8 tokens/second and margin 64. For batches, use the longest duration. The v0.1 API preserves these settings.

WER aggregate uses total word errors divided by total reference words, rather than averaging dataset percentages. SER refers to the existing experiment's **speaker error** counts and is distinct from sentence error rate. The original scoring pipeline, text normalization and tie handling are not included in this inference-only release, so the summary alone is insufficient to reproduce full benchmark scoring. A future evaluation release should provide public manifest construction, normalization, speaker-assignment scoring and dataset version checksums before claiming complete benchmark reproducibility.

`docs/VALIDATION.md` records the separate small-sample equivalence checks used to verify the packaging. That validation is not a replacement for these accuracy evaluations.
