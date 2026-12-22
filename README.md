# Adaptive Noise Cancellation (ANC) Studio — LMS / NLMS vs. Classical IIR

![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)
![DSP](https://img.shields.io/badge/DSP-From%20Scratch%20(NumPy)-013243?logo=numpy&logoColor=white)
![Streamlit](https://img.shields.io/badge/UI-Streamlit%20Studio-FF4B4B?logo=streamlit&logoColor=white)
![Tests](https://img.shields.io/badge/pytest-301%20passed%20%7C%200%20skipped-10b981?logo=pytest&logoColor=white)

A complete, modular Digital Signal Processing (DSP) system and interactive **Streamlit DSP Studio** for **Adaptive Noise Cancellation (ANC)**. The project systematically implements, verifies, and benchmarks three noise-cancellation architectures on **real open-source human speech and environmental noise recordings**:

1. **Classical Baseline:** Variable-order Butterworth IIR Bandpass Filter (`300–3400 Hz`, Second-Order Sections `sos`).
2. **Standard Widrow LMS (From Scratch):** Online Stochastic Gradient Descent adaptive FIR filter with exact trace/eigenvalue stability bounds and an automatic divergence guard.
3. **Normalized LMS — NLMS (From Scratch):** Power-normalized adaptive FIR filter with optional leakage, unconditionally stable under sudden non-stationary noise power surges.

---

## Table of Contents

- [1. Motivation & Key Demonstrations](#1-motivation--key-demonstrations)
- [2. System Architecture](#2-system-architecture)
- [3. Mathematical Formulation & Strict Conventions](#3-mathematical-formulation--strict-conventions)
- [4. Visual Results & Quantitative Benchmarks](#4-visual-results--quantitative-benchmarks)
- [5. Open-Source Audio Dataset & Academic Citations](#5-open-source-audio-dataset--academic-citations)
- [6. Interactive Streamlit DSP Studio](#6-interactive-streamlit-dsp-studio)
- [7. Repository Structure & Module API Reference](#7-repository-structure--module-api-reference)
- [8. Setup, Usage & Test Verification](#8-setup-usage--test-verification)

---

## 1. Motivation & Key Demonstrations

In dual-microphone noise cancellation, a **primary microphone** near the speaker captures clean speech $s[n]$ corrupted by a room-filtered copy $v_1[n] = (h_{\text{room}} * x_{\text{ref}})[n]$ of a nearby noise source, while a **reference microphone** captures a correlated noise signal $x[n]$.

This project demonstrates three foundational DSP principles through reproducible experiments:

- **Why Fixed Frequency Filters Fail on In-Band Noise:** A classical `300–3400 Hz` Butterworth bandpass filter removes only out-of-band energy. When noise overlaps the human speech band (such as a `600 Hz` hum or real engine/fan noise), fixed filtering leaves the interference intact—whereas LMS and NLMS learn the room path $h_{\text{room}}$ and subtract the correlated in-band noise cleanly.
- **Why NLMS Outperforms Standard LMS Under Non-Stationary Power Surges:** Standard LMS uses a fixed step size $\mu$ bounded by $1 / \lambda_{\max} \le 1 / (M P_x)$. When noise amplitude suddenly spikes (`10x` amplitude = `100x` power), a fixed pre-surge $\mu$ violates stability and diverges within milliseconds. NLMS normalizes by instantaneous input energy $\|\mathbf{x}[n]\|^2 + \epsilon$, remaining unconditionally stable for $0 < \tilde{\mu} < 2$.
- **Real Open-Source Evaluation (No Cherry-Picked Best Cases):** All benchmarks are evaluated on genuine open-source speech (**VOiCES / LibriSpeech**) and environmental noise (**ESC-50**), with full dataset attribution and transparent reporting of real-world trade-offs (including crosstalk degradation and high-SNR speech-induced misadjustment).

---

## 2. System Architecture

```mermaid
flowchart LR
    subgraph Sources["Audio Sources (16 kHz Mono float64)"]
        S["Clean Speech s[n]<br/>(VOiCES / LibriSpeech or Upload)"]
        XREF["Reference Noise x_ref[n]<br/>(ESC-50, 600 Hz Hum, or Upload)"]
    end

    subgraph Mod1["Module 1: src/audio_pipeline.py"]
        SURGE["apply_power_surge()<br/>Optional 2x-10x Surge"]
        ROOM["convolve_scratch(x_ref, h_room)<br/>Room IR: short / medium / echo"]
        MIX["build_anc_scenario()<br/>Exact SNR alpha & Crosstalk beta"]
    end

    subgraph Mod2["Module 2: src/classical_and_stft.py"]
        CLS["Butterworth IIR Bandpass (SOS)<br/>sosfiltfilt / sosfilt + Pole-Zero"]
        STFT["COLA Hann STFT &<br/>Window Leakage Analysis"]
    end

    subgraph Mod34["Modules 3 & 4: Adaptive Engines"]
        LMS["src/lms_engine.py<br/>Widrow LMS + Trace/Eig Bounds + Guard"]
        NLMS["src/nlms_and_benchmark.py<br/>NLMS + EMSE / MSD / SNR / Blind NR / RTF"]
    end

    subgraph Mod5["Module 5: app.py"]
        UI["Interactive 4-Tab Streamlit DSP Studio<br/>Simulated Mode + Real Dual-Mic Mode + 300 DPI Export"]
    end

    XREF --> SURGE --> ROOM --> MIX
    S --> MIX
    MIX -->|"Primary d[n] = s[n] + v1[n]"| CLS
    MIX -->|"d[n], x[n]"| LMS
    MIX -->|"d[n], x[n]"| NLMS
    CLS --> STFT --> UI
    LMS --> UI
    NLMS --> UI
```

---

## 3. Mathematical Formulation & Strict Conventions

All modules enforce strict global DSP and numerical conventions:

| Convention | Specification |
|---|---|
| **Signal Format** | `1D np.ndarray`, `dtype=np.float64`, mono, $f_s = 16000\text{ Hz}$, peak-normalized to $[-1.0, 1.0]$ |
| **From-Scratch Mandate** | `convolve_scratch`, `lms_anc`, and `nlms_anc` use **core NumPy only** (zero calls to `np.convolve`, `scipy.signal.convolve`, or `padasip`) |
| **Classical IIR Stability** | Strictly Second-Order Sections (`output='sos'`, `sosfreqz`, `sos2zpk`, `sosfiltfilt`, `sosfilt`); order $N$ bandpass yields $2N$ poles and $2N$ zeros |
| **STFT Framing** | Periodic Hann window (`n_fft=512`, `hop=256`, 50% overlap / COLA), one-sided `rfft`, magnitude in dB: $20\log_{10}(\lvert X \rvert + 10^{-12})$ |

### 3.1 Acoustic Path, Controlled SNR Mixing & Crosstalk
Causal linear convolution models propagation delay and wall reflections through $h_{\text{room}}[k]$:

$$v_{1,\text{raw}}[n] = \sum_{k=0}^{L-1} h_{\text{room}}[k]\, x_{\text{ref}}[n - k], \qquad 0 \le n < N$$

Room IR presets:
- **`short` (4 taps):** `[0.0, 0.8, -0.3, 0.1]`
- **`medium` (7 taps):** `[0.0, 0.0, 0.75, -0.35, 0.20, -0.10, 0.05]`
- **`echo` (9 taps):** `[0.0, 0.0, 0.7, 0.0, -0.4, 0.0, 0.25, -0.12, 0.06]`

To achieve an exact target input SNR ($\text{SNR}_{\text{target}}$ in dB) while keeping $h_{\text{room}}$ as the exact optimal weight vector at every SNR:

$$\alpha = \sqrt{\frac{\sum_n s^2[n]}{\sum_n v_{1,\text{raw}}^2[n] \cdot 10^{\text{SNR}_{\text{target}}/10}}}, \qquad v_1[n] = \alpha\, v_{1,\text{raw}}[n], \qquad d[n] = s[n] + v_1[n]$$

Optional speech crosstalk into the reference microphone ($\beta \in [0, 0.30]$):

$$x[n] = \alpha\, x_{\text{ref}}[n] + \beta\, s[n]$$

### 3.2 Standard Widrow LMS (From Scratch)
With causal tapped delay line $\mathbf{x}[n] = [x[n], x[n-1], \dots, x[n-M+1]]^T$:

$$y[n] = \mathbf{w}^T[n]\mathbf{x}[n], \qquad e[n] = d[n] - y[n]$$

$$\mathbf{w}[n+1] = \mathbf{w}[n] + 2\mu\, e[n]\,\mathbf{x}[n]$$

Mean-square stability bounds (computed from biased Toeplitz autocorrelation matrix $\mathbf{R}$):

$$0 < \mu < \frac{1}{\lambda_{\max}(\mathbf{R})} \le \frac{1}{\operatorname{tr}(\mathbf{R})} = \frac{1}{M P_x}, \qquad \mu_{\text{rec}} = 0.1 \cdot \min\!\left(\frac{1}{M P_x},\ \frac{1}{\lambda_{\max}}\right)$$

A built-in **divergence guard** halts execution cleanly if $|y[n]|$, $|e[n]|$, or $\max_k |w_k[n]|$ exceeds $10^6$ or becomes non-finite (`NaN`/`Inf`).

### 3.3 Normalized LMS — NLMS (From Scratch)
Power normalization removes dependence on input signal power (no factor of `2`, optional leakage $\gamma \in [0, 1)$, regularization $\epsilon = 10^{-6}$):

$$\mathbf{w}[n+1] = (1 - \gamma)\mathbf{w}[n] + \frac{\tilde{\mu}}{\|\mathbf{x}[n]\|^2 + \epsilon}\, e[n]\,\mathbf{x}[n], \qquad 0 < \tilde{\mu} < 2$$

### 3.4 Quantitative Evaluation Metrics
- **Full & Steady-State SNR:** $\text{SNR}_{\text{dB}} = 10\log_{10}\!\left(\frac{\mathbb{E}[s^2]}{\mathbb{E}[(\hat{s} - s)^2]}\right)$ (steady-state skips the initial $0.5\text{ s}$ convergence transient; causal IIR supports group-delay alignment).
- **Excess MSE (EMSE):** $\text{EMSE}_{\text{dB}}[n] = 10\log_{10}\!\left(\text{MA}_W\!\left((v_1[n] - y[n])^2\right)\right)$ computed in $O(N)$ via cumulative sums ($W = 400$ samples $= 25\text{ ms}$).
- **Normalized Weight Misalignment (MSD):** $\text{MSD}_{\text{dB}}[k] = 20\log_{10}\!\left(\frac{\|\mathbf{w}[k] - \mathbf{h}_{\text{room}}\|_2}{\|\mathbf{h}_{\text{room}}\|_2}\right)$.
- **Blind Noise Reduction (Real Dual-Mic Mode):** $\text{NR}_{\text{blind}} = 10\log_{10}\!\left(\frac{\mathbb{E}[d_{\text{silence}}^2]}{\mathbb{E}[e_{\text{silence}}^2]}\right)$ over a speech-absent segment.
- **Real-Time Factor (RTF):** $\text{RTF} = \frac{T_{\text{compute}}}{T_{\text{signal}}}$ ($\text{RTF} < 1.0$ means faster than real time).

---

## 4. Visual Results & Quantitative Benchmarks

All figures and metrics below were generated directly by Modules 1–4 on the bundled open-source recordings (`data/speech_clean.wav` at `16 kHz`, `3.40 s`, `medium` room IR, $M = 32$).

### 4.1 In-Band Noise: Why Classical Bandpass Fails vs. Adaptive ANC

![STFT Comparison on Real Speech + In-Band 600 Hz Hum](docs/images/stft_inband_comparison.png)

In the spectrogram above, the `600 Hz` hum and its `1200 Hz` / `1800 Hz` harmonics lie squarely inside the `300–3400 Hz` voice passband (cyan dashed lines). The Butterworth SOS filter attenuates only out-of-band energy (`< 300 Hz`, `> 3400 Hz`), leaving all three hum harmonics untouched (`Steady Delta SNR = -0.97 dB`). Both adaptive filters identify the acoustic path and erase the hum harmonics while preserving speech formants.

| Method (`In-Band 600 Hz Hum`, `0 dB SNR`) | `SNR_in (dB)` | `SNR_out Full (dB)` | `Delta SNR Full` | `SNR_out Steady (dB)` | `Delta SNR Steady` | `RTF` |
|---|---:|---:|---:|---:|---:|---:|
| Classical IIR SOS (`N=4`) | `0.00` | `-0.79` | `-0.79 dB` | `-0.28` | `-0.97 dB` | `0.0012` |
| Standard Widrow LMS (`M=32`) | `0.00` | `3.48` | `+3.48 dB` | `3.52` | `+2.83 dB` | `0.4747` |
| **Normalized LMS (`M=32, mu_norm=0.12`)** | `0.00` | **`4.85`** | **`+4.85 dB`** | **`4.92`** | **`+4.23 dB`** | **`0.2141`** |

---

### 4.2 Classical Filter Design, BIBO Stability & Spectral Windowing

![Classical Butterworth SOS Filter Lab & Window Leakage](docs/images/classical_filter_lab.png)

- **Automatic Order Selection (`buttord`):** For passband `300–3400 Hz` (`gpass = 3 dB`) and stopband `100–5000 Hz` (`gstop = 30 dB`), `buttord` selects prototype order **`N = 5`**, yielding `10` poles (`max |p| = 0.9686 < 1.0`, BIBO stable) and `10` zeros at $z = \pm 1$.
- **Window Leakage Suppression (`f0 = 1025 Hz`, `N = 256`):** Peak sidelobe drops from **`-13.1 dB`** (Rectangular) to **`-31.5 dB`** (Periodic Hann, COLA at 50% overlap) and **`-58.1 dB`** (Blackman).

---

### 4.3 Adaptive Room Identification on Real Open-Source Audio (VOiCES + ESC-50)

![LMS vs NLMS Convergence on Real Speech + ESC-50 Vacuum/Fan](docs/images/lms_vs_nlms_convergence.png)

On real human speech (`VOiCES`) mixed with real wideband motor/fan noise (`ESC-50 vacuum_cleaner`, `0 dB SNR`):
- **EMSE & MSD:** Both LMS and NLMS drive EMSE down toward `-55 dB` and MSD down to `-50 dB` during speech pauses, with speech bursts visible as temporary disturbance modulation.
- **Tap Recovery:** Both algorithms accurately recover all 7 taps of `h_room = [0.0, 0.0, 0.75, -0.35, 0.20, -0.10, 0.05]` and push unused taps (`k >= 7`) toward zero.

---

### 4.4 Stress Test: 10× Non-Stationary Power Surge (LMS Divergence vs. NLMS Stability)

![10x Non-Stationary Power Surge Stress Test](docs/images/power_surge_resilience.png)

When a sudden **10× amplitude surge** (`100×` power jump) hits from `1.0–2.0 s` on real `ESC-50 vacuum_cleaner` noise:
- **Standard LMS** (using a safe fixed pre-surge step size) violates stability immediately upon surge onset and **diverges at `1.002 s` (sample `16026`)**, triggering the divergence guard cleanly without crashing.
- **NLMS** automatically scales down its effective step size by $\|\mathbf{x}[n]\|^2 + \epsilon$, staying **100% stable** with **`+5.22 dB`** steady-state SNR gain and **`RTF = 0.1128`** (~9× faster than real time).

| Method (`10x Surge @ 1.0-2.0 s`, `0 dB SNR`) | `SNR_in (dB)` | `SNR_out Steady (dB)` | `Delta SNR Steady` | Status | `RTF` |
|---|---:|---:|---:|---|---:|
| Classical IIR SOS (`N=4`) | `0.00` | `1.48` | `+1.46 dB` | Stable (passes in-band surge) | `0.0004` |
| Standard LMS (fixed pre-surge $\mu$) | `0.00` | `NaN` | `NaN` | **Diverged @ `1.002 s`** | `0.1058` |
| **NLMS (`mu_norm = 0.15`)** | `0.00` | **`5.24`** | **`+5.22 dB`** | **Unconditionally Stable** | **`0.1128`** |

---

### 4.5 Multi-SNR Benchmark Suite (`run_benchmark_suite` across `-5, 0, 5, 10 dB`)

| Scenario (`VOiCES Speech` + Noise) | Target SNR | Classical SOS Steady $\Delta\text{SNR}$ | Standard LMS Steady $\Delta\text{SNR}$ | **NLMS Steady $\Delta\text{SNR}$** | NLMS `RTF` |
|---|---:|---:|---:|---:|---:|
| **In-Band 600 Hz Hum** | `-5 dB` | `-0.02 dB` | `+7.83 dB` | **`+9.23 dB`** | `0.214` |
| **In-Band 600 Hz Hum** | `0 dB` | `-0.97 dB` | `+2.83 dB` | **`+4.23 dB`** | `0.223` |
| **ESC-50 Vacuum / Fan** | `-5 dB` | `+2.83 dB` | `+9.09 dB` | **`+10.99 dB`** | `0.204` |
| **ESC-50 Vacuum / Fan** | `0 dB` | `+1.14 dB` | `+4.09 dB` | **`+5.99 dB`** | `0.157` |
| **ESC-50 Vacuum / Fan** | `+5 dB` | `-1.90 dB` | `-0.91 dB` | **`+0.99 dB`** | `0.124` |
| **ESC-50 Engine** | `-5 dB` | `+6.99 dB` | `+8.79 dB` | **`+9.45 dB`** | `0.210` |
| **ESC-50 Engine** | `0 dB` | `+3.77 dB` | `+3.88 dB` | **`+4.47 dB`** | `0.213` |
| **ESC-50 Washing Machine** | `-5 dB` | `+7.91 dB` | `+7.98 dB` | **`+9.07 dB`** | `0.145` |
| **ESC-50 Washing Machine** | `0 dB` | `+3.87 dB` | `+3.01 dB` | **`+4.09 dB`** | `0.145` |

> **Engineering Note on High-SNR Regimes (`+10 dB`):** At very high input SNR (`+10 dB`), clean speech energy dominates the error signal $e[n] = s[n] + (v_1[n] - y[n])$, causing **speech-induced weight misadjustment** in unguarded adaptive filters (and out-of-band speech attenuation in `300–3400 Hz` bandpass filters). In production ANC systems, this is mitigated by lowering $\tilde{\mu}$ or adding a **Double-Talk Detector (DTD)** that freezes weight updates during strong speech bursts.

---

## 5. Open-Source Audio Dataset & Academic Citations

All `.wav` recordings in [`data/`](data/) are genuine open-source clips from peer-reviewed speech and acoustic datasets (full provenance in [`data/SOURCES.md`](data/SOURCES.md)):

| File | Role | Raw Format | Source Dataset | Original Clip | License |
|---|---|---|---|---|---|
| [`data/speech_clean.wav`](data/speech_clean.wav) | Clean human speech | `16 kHz` mono, `3.40 s` | **VOiCES / LibriSpeech** | `Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav` | `CC BY 4.0` |
| [`data/noise_vacuum_fan.wav`](data/noise_vacuum_fan.wav) | Wideband motor/fan noise | `44.1 kHz` mono, `5.00 s` | **ESC-50** | `1-19840-A-36.wav` (`vacuum_cleaner`) | `CC BY-NC 3.0` |
| [`data/noise_engine.wav`](data/noise_engine.wav) | Engine / harmonic noise | `44.1 kHz` mono, `5.00 s` | **ESC-50** | `1-18527-A-44.wav` (`engine`) | `CC BY-NC 3.0` |
| [`data/noise_washing_mach.wav`](data/noise_washing_mach.wav) | Indoor mechanical noise | `44.1 kHz` mono, `5.00 s` | **ESC-50** | `1-21896-A-35.wav` (`washing_machine`) | `CC BY-NC 3.0` |

*At runtime, `load_audio` converts all files (including 44.1 kHz ESC-50 clips or stereo uploads) to mono `float64`, resamples to `16000 Hz` via polyphase FIR filtering (`scipy.signal.resample_poly`), and peak-normalizes to `[-1.0, 1.0]` without introducing DC offset.*

### Dataset References & BibTeX
- **LibriSpeech (OpenSLR 12):** https://www.openslr.org/12
- **VOiCES Asset (PyTorch `torchaudio`):** https://download.pytorch.org/torchaudio/tutorial-assets/Lab41-SRI-VOiCES-src-sp0307-ch127535-sg0042.wav
- **ESC-50 Repository:** https://github.com/karolpiczak/ESC-50

```bibtex
@inproceedings{panayotov2015librispeech,
  title     = {Librispeech: An ASR corpus based on public domain audio books},
  author    = {Panayotov, Vassil and Chen, Guoguo and Povey, Daniel and Khudanpur, Sanjeev},
  booktitle = {IEEE International Conference on Acoustics, Speech and Signal Processing (ICASSP)},
  pages     = {5206--5210},
  year      = {2015}
}

@inproceedings{richey2018voices,
  title     = {Voices Obscured in Complex Environmental Settings (VOiCES) Corpus},
  author    = {Richey, Colleen and Barrios, Maria A. and Armstrong, Zachary and Bartels, Chris and Franco, Horacio and Graciarena, Martin and Lawson, Aaron and Nandwana, Mahesh Kumar and Stauffer, Allen and van Hout, Julien and Gamble, Paul and Hetherly, Jeff and Stephenson, Cory and Ni, Karl},
  booktitle = {Interspeech},
  pages     = {1566--1570},
  year      = {2018}
}

@inproceedings{piczak2015esc,
  title     = {ESC: Dataset for Environmental Sound Classification},
  author    = {Piczak, Karol J.},
  booktitle = {Proceedings of the 23rd ACM International Conference on Multimedia (MM '15)},
  pages     = {1015--1018},
  year      = {2015}
}
```

---

## 6. Interactive Streamlit DSP Studio

[`app.py`](app.py) is a pure presentation and orchestration layer backed by `@st.cache_data` caching across every heavy computation.

### Operating Modes
- **Simulated Benchmark Mode:** Choose from all 5 scenarios (`In-Band Hum (600 Hz)`, `Wideband Fan (ESC-50)`, `Engine Noise (ESC-50)`, `Washing Machine (ESC-50)`, `Non-Stationary Power Surge`) or upload custom `clean.wav` + `noise.wav`. Adjust Input SNR (`-5..+15 dB`), Crosstalk (`0%..30%`), Room IR (`short`/`medium`/`echo`), and Surge Gain (`2x..10x`).
- **Real Dual-Mic Mode:** Upload real `primary.wav` + `reference.wav` recordings. Ground-truth metrics (SNR/EMSE/MSD) are **never fabricated**—instead, the app auto-suggests the lowest-energy `0.4 s` silence window for **Blind Noise Reduction (`compute_blind_nr`)** and shows weight-norm diagnostics.

### Sidebar Controls & Safety Diagnostics
- **Classical Butterworth SOS:** Toggle `Auto Order (buttord)` vs. `Manual Order (1..8)`, tune cutoffs `(lowcut, highcut)`, and switch between `Zero-Phase (sosfiltfilt)` and `Causal (sosfilt)` (with automatic median passband group-delay compensation in metrics).
- **Adaptive Filters (LMS / NLMS):** Adjust tap length `M (4..128)`, toggle `Auto-set LMS mu (0.1 × trace bound)` or enter manual `mu` with a **live 3-zone stability badge** (Safe `< mu_max_trace`, Caution `< mu_max_eig`, Unstable `>= mu_max_eig`), plus `NLMS mu_norm (0.05..1.8)` and `NLMS Leakage (gamma)`.

### 4 Interactive Tabs
1. **Audio & Waveforms:** Peak-safe audio players + WAV download buttons for every signal + synchronized multi-panel waveform plots.
2. **STFT Spectrograms:** 4-panel spectrograms with shared dB colorbar (automatically excluding diverged LMS so valid panels stay sharp) + expandable **Window Leakage Comparison** (`Rectangular` vs. `Hann` vs. `Blackman`).
3. **Classical Filter Lab:** Live magnitude & unwrapped phase frequency response + Z-plane Pole-Zero plot with Unit Circle and `STABLE (max |p| < 1)` badge.
4. **LMS vs NLMS Lab:** EMSE & MSD learning curves, learned tap weights vs. `h_room` stem plot, quantitative metrics table (`evaluate_single_run`), on-demand **Multi-SNR Batch Benchmark Suite**, and **lazy 300 DPI PNG export** (saves directly to `figures/` + browser download).

---

## 7. Repository Structure & Module API Reference

```text
adaptive-noise-cancellation/
├── data/
│   ├── SOURCES.md                      # Open-source dataset links, licenses & BibTeX
│   ├── speech_clean.wav                # VOiCES / LibriSpeech clean speech (16 kHz)
│   ├── noise_vacuum_fan.wav            # ESC-50 wideband vacuum/fan noise (44.1 kHz)
│   ├── noise_engine.wav                # ESC-50 engine noise (44.1 kHz)
│   └── noise_washing_mach.wav          # ESC-50 washing machine noise (44.1 kHz)
├── docs/
│   └── images/                         # Reproducible report figures embedded in README
├── figures/                            # On-demand 300 DPI plots exported from Streamlit
├── src/
│   ├── __init__.py                     # Package init (DEFAULT_FS = 16000)
│   ├── audio_pipeline.py               # Module 1: Audio I/O, convolve_scratch, Room IR, Surge, ANC mixer
│   ├── classical_and_stft.py           # Module 2: COLA STFT, Window Leakage, Butterworth SOS, Pole-Zero
│   ├── lms_engine.py                   # Module 3: Widrow LMS, Stability Bounds, Mu/Order Sweeps
│   └── nlms_and_benchmark.py           # Module 4: NLMS, SNR/EMSE/MSD/Blind NR/RTF, Batch Suite
├── tests/
│   ├── test_audio_pipeline.py          # Module 1 unit & real-WAV tests (26 tests)
│   ├── test_classical_and_stft.py      # Module 2 STFT & SOS filter tests (249 tests)
│   ├── test_lms_engine.py              # Module 3 LMS bounds, guard & sweep tests (11 tests)
│   ├── test_nlms_and_benchmark.py      # Module 4 NLMS, metrics & benchmark tests (11 tests)
│   └── test_pipeline.py                # End-to-end acceptance suite (4 tests)
├── app.py                              # Module 5: Interactive 4-Tab Streamlit DSP Studio
├── PLAN.md                             # Master architectural & mathematical specification
├── pytest.ini                          # Pytest path & discovery configuration
└── requirements.txt                    # Python dependencies
```

### Public API Summary

| Module | Key Public Functions |
|---|---|
| [`src/audio_pipeline.py`](src/audio_pipeline.py) | `load_audio(path, target_fs=16000)`, `convolve_scratch(x, h)`, `get_room_ir(preset='medium')`, `apply_power_surge(x, fs, t_start, t_end, gain=6.0)`, `build_anc_scenario(s, x_ref, h_room, target_snr_db=0.0, crosstalk_ratio=0.0)` |
| [`src/classical_and_stft.py`](src/classical_and_stft.py) | `compute_stft(sig, fs=16000, n_fft=512, hop=256, window='hann')`, `window_leakage_demo(fs=16000, f0=1025.0, N=256)`, `compute_auto_order(fs=16000, wp, ws, gpass, gstop)`, `design_bandpass_sos(order=4, lowcut=300.0, highcut=3400.0, fs=16000)`, `analyze_filter(sos, fs=16000)`, `apply_classical_filter(x, sos, zero_phase=True)` |
| [`src/lms_engine.py`](src/lms_engine.py) | `compute_lms_bounds(x, M=32)`, `lms_anc(d, x, M=32, mu=0.01, record_stride=64)`, `sweep_lms_mu(d, x, M, mu_values)`, `sweep_lms_order(d, x, M_values, mu_ratio=0.1)` |
| [`src/nlms_and_benchmark.py`](src/nlms_and_benchmark.py) | `nlms_anc(d, x, M=32, mu_norm=0.5, eps=1e-6, leakage=0.0, record_stride=64)`, `compute_snr(clean, test, start_idx=0, delay_samples=0)`, `compute_emse_curve_db(v1, y, smooth_win=400)`, `compute_msd_curve_db(w_history, h_room)`, `compute_blind_nr(d_silence, e_silence)`, `evaluate_single_run(...)`, `run_benchmark_suite(scenarios, snr_levels=None)` |

---

## 8. Setup, Usage & Test Verification

### 1. Clone & Install Dependencies

**Windows (PowerShell):**
```powershell
git clone https://github.com/Abdelrahman0xFF/adaptive-noise-cancellation.git
cd adaptive-noise-cancellation
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

**macOS / Linux:**
```bash
git clone https://github.com/Abdelrahman0xFF/adaptive-noise-cancellation.git
cd adaptive-noise-cancellation
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Launch the Interactive Streamlit DSP Studio
```powershell
streamlit run app.py
```
Then open the local URL printed in the terminal (default: `http://localhost:8501`).

### 3. Run the Automated Verification Suite (`pytest`)
```powershell
pytest -v
```

| Test File | Scope | Result |
|---|---|---|
| [`tests/test_audio_pipeline.py`](tests/test_audio_pipeline.py) | Resampling, mono/normalization, `convolve_scratch`, Room IR, surge, SNR/crosstalk, real `data/*.wav` | `26 passed` |
| [`tests/test_classical_and_stft.py`](tests/test_classical_and_stft.py) | COLA STFT, window leakage, `buttord`, SOS orders `1..8`, BIBO stability, zero-phase/causal | `249 passed` |
| [`tests/test_lms_engine.py`](tests/test_lms_engine.py) | Toeplitz autocorrelation bounds, Widrow LMS convergence, divergence guard, sweeps | `11 passed` |
| [`tests/test_nlms_and_benchmark.py`](tests/test_nlms_and_benchmark.py) | NLMS convergence, leaky NLMS, 10× surge RTF, O(N) EMSE, MSD, Blind NR, batch suite | `11 passed` |
| [`tests/test_pipeline.py`](tests/test_pipeline.py) | End-to-end acceptance suite (`< 1e-12` conv, SOS `1..8` stability, `> 30 dB` system ID, 10× surge RTF `< 1.0`) | `4 passed` |
| **Total** | **Full Repository** | **`301 passed, 0 skipped`** |
