# Demo audio attribution

This selected example comes from Libri3Mix `test / wav16k / max / mix_both`, generated from LibriSpeech test-clean speech and WHAM! noise. The original mixture WAV is copied byte-for-byte; it is not re-mixed or denoised. Enrollment WAVs are the first 4 seconds of separate original LibriSpeech utterances, retaining their 16 kHz PCM samples without gain changes. Spectrograms are generated from the published WAVs. `sample.json` records utterance IDs, exact durations, SHA-256 hashes, references and freshly verified predictions.

- **LibriMix**: Joris Cosentino, Manuel Pariente, Samuele Cornell, Antoine Deleforge and Emmanuel Vincent, *LibriMix: An Open-Source Dataset for Generalizable Speech Separation* (2020). https://github.com/JorisCos/LibriMix · https://arxiv.org/abs/2005.11262
- **LibriSpeech**: Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur, *LibriSpeech: An ASR Corpus Based on Public Domain Audio Books* (2015). https://www.openslr.org/12/ · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **WHAM!**: Gordon Wichern, Joe Antognini, Michael Flynn, Licheng Richard Zhu, Emmett McQuinn, Dwight Crow, Ethan Manilow and Jonathan Le Roux, *WHAM!: Extending Speech Separation to Noisy Environments* (2019). https://wham.whisper.ai/ · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

Enrollment clips retain LibriSpeech's CC BY 4.0 terms. The mixture includes WHAM! noise and is provided for noncommercial use under the applicable component terms, including CC BY-NC 4.0 for the noise. The project's Apache-2.0 code license does not relicense these recordings. The playback HTML uses the project's Apache-2.0 code license.

This is a deliberately selected zero-error example, not a representative benchmark score. WER uses CHiME8 text normalization; SER means speaker error rate, not sentence error rate. The reference/prediction texts describe the target speech in the mixture, not the enrollment recording.
