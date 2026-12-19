# Open-Source Audio Dataset Attribution (`data/`)

All `.wav` samples in this directory are genuine open-source recordings from established academic speech and environmental-noise corpora—no synthetic "best-case" waveforms are used for evaluation.

| Local File | Role | Duration / Raw Rate | Source Dataset | Original Clip | License |
|---|---|---|---|---|---|
| `speech_clean.wav` | Clean human speech | 3.40 s / 16 kHz mono | **VOiCES / LibriSpeech** (via PyTorch `torchaudio` tutorial assets) | `Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav` | CC BY 4.0 |
| `noise_vacuum_fan.wav` | Wideband motor/fan noise | 5.00 s / 44.1 kHz mono | **ESC-50** (Environmental Sound Classification) | `1-19840-A-36.wav` (`vacuum_cleaner`) | CC BY-NC 3.0 |
| `noise_engine.wav` | In-band harmonic engine noise | 5.00 s / 44.1 kHz mono | **ESC-50** (Environmental Sound Classification) | `1-18527-A-44.wav` (`engine`) | CC BY-NC 3.0 |
| `noise_washing_mach.wav` | Indoor mechanical noise | 5.00 s / 44.1 kHz mono | **ESC-50** (Environmental Sound Classification) | `1-21896-A-35.wav` (`washing_machine`) | CC BY-NC 3.0 |

> **Note:** At runtime, `src.audio_pipeline.load_audio` converts all inputs to mono `float64`, resamples to `16000 Hz` via polyphase FIR filtering (`scipy.signal.resample_poly`), and peak-normalizes to `[-1.0, 1.0]`.

## Source URLs & Academic Citations

1. **VOiCES / LibriSpeech (Clean Speech)**
   - LibriSpeech: https://www.openslr.org/12
   - Direct asset URL: https://download.pytorch.org/torchaudio/tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav
   - Citation:
     > Panayotov, V., Chen, G., Povey, D., & Khudanpur, S. (2015). *Librispeech: An ASR corpus based on public domain audio books.* IEEE ICASSP 2015, pp. 5206–5210.
     > Richey, C., et al. (2018). *Voices Obscured in Complex Environmental Settings (VOiCES) corpus.* Interspeech 2018.

2. **ESC-50 (Real Environmental Noise)**
   - Repository: https://github.com/karolpiczak/ESC-50
   - Direct clip URLs:
     - https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-19840-A-36.wav
     - https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-18527-A-44.wav
     - https://raw.githubusercontent.com/karolpiczak/ESC-50/master/audio/1-21896-A-35.wav
   - Citation:
     > Piczak, K. J. (2015). *ESC: Dataset for Environmental Sound Classification.* Proceedings of the 23rd ACM International Conference on Multimedia (MM '15), pp. 1015–1018.
