# Demo audio attribution

This example comes from Libri3Mix `test / wav16k / max / mix_both`, combining LibriSpeech test-clean speech with WHAM! noise. Enrollment recordings are the first four seconds of separate LibriSpeech utterances at 16 kHz, without gain changes. Each spectrogram shows its corresponding audio recording.

- **LibriMix**: Joris Cosentino, Manuel Pariente, Samuele Cornell, Antoine Deleforge and Emmanuel Vincent, *LibriMix: An Open-Source Dataset for Generalizable Speech Separation* (2020). https://github.com/JorisCos/LibriMix · https://arxiv.org/abs/2005.11262
- **LibriSpeech**: Vassil Panayotov, Guoguo Chen, Daniel Povey and Sanjeev Khudanpur, *LibriSpeech: An ASR Corpus Based on Public Domain Audio Books* (2015). https://www.openslr.org/12/ · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
- **WHAM!**: Gordon Wichern, Joe Antognini, Michael Flynn, Licheng Richard Zhu, Emmett McQuinn, Dwight Crow, Ethan Manilow and Jonathan Le Roux, *WHAM!: Extending Speech Separation to Noisy Environments* (2019). https://wham.whisper.ai/ · [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/)

Enrollment clips retain LibriSpeech's CC BY 4.0 terms. The mixture includes WHAM! noise and is provided for noncommercial use under the applicable component terms, including CC BY-NC 4.0 for the noise. The project's Apache-2.0 code license does not relicense these recordings. The playback HTML uses the project's Apache-2.0 code license.

This is a deliberately selected zero-error example, not a representative benchmark score. WER uses CHiME8 text normalization; SER means speaker error rate, not sentence error rate. The reference/prediction texts describe the target speech in the mixture, not the enrollment recording.
