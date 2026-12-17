# Project Master Plan: Adaptive Noise Cancellation (LMS / NLMS) vs. Classical IIR Bandpass Filter

## 1. Project Overview & Objective

Build a complete, modular Python DSP application and interactive Streamlit studio for **Adaptive Noise Cancellation (ANC)** comparing:

1. **Classical Baseline:** Variable-order Butterworth IIR Bandpass Filter (`output='sos'`, $300\text{–}3400\text{ Hz}$).
2. **Standard LMS (From Scratch):** Online Stochastic Gradient Descent adaptive FIR filter.
3. **Normalized LMS — NLMS (From Scratch):** Power-normalized adaptive FIR filter resilient to non-stationary noise surges.

The system must demonstrate why classical fixed-frequency filters fail when noise overlaps the speech band ($300\text{–}3400\text{ Hz}$), and why NLMS outperforms Standard LMS under sudden noise power surges.

---

## 2. Global Mathematical & Data Conventions (STRICT)

All modules MUST adhere to these exact conventions:

* **Audio Format:** `1D np.ndarray`, `dtype=np.float64`, Mono, $f_s = 16000\text{ Hz}$, normalized to $[-1.0, 1.0]$.
* **From-Scratch Mandate:** `convolve_scratch`, `lms_anc`, and `nlms_anc` MUST be implemented from scratch using core NumPy operations ONLY. Do NOT use `np.convolve`, `scipy.signal.convolve`, or `padasip` inside them.
* **Standard LMS Convention (Widrow):** Keep the factor of `2` in the weight update:
  * $y[n] = \mathbf{w}^T[n]\mathbf{x}[n]$ (`np.dot(w, x_vec)`)
  * $e[n] = d[n] - y[n]$
  * $\mathbf{w}[n+1] = \mathbf{w}[n] + 2\mu\, e[n]\,\mathbf{x}[n]$ (`w = w + 2.0 * mu * e[n] * x_vec`)
  * Stability bounds: $0 < \mu < \frac{1}{\lambda_{\max}} \le \frac{1}{M P_x}$ (Trace Bound).
* **NLMS Convention:** No factor of `2`:
  * $\mathbf{w}[n+1] = (1 - \gamma)\mathbf{w}[n] + \frac{\tilde{\mu}}{\|\mathbf{x}[n]\|^2 + \epsilon}\, e[n]\,\mathbf{x}[n]$
  * Stability bound: $0 < \tilde{\mu} < 2$, default $\epsilon = 10^{-6}$, optional `leakage = 0.0`.
* **Classical Filter Stability:** ALWAYS use Second-Order Sections (`output='sos'`, `sosfreqz`, `sos2zpk`, `sosfiltfilt`, `sosfilt`). Note that a Bandpass filter of `order = N` produces $2N$ poles and $2N$ zeros.

---

## 3. Repository Structure

```text
dsp-anc-project/
├── data/                         # Real speech/noise .wav samples (plus synthetic fallback generator)
├── src/
│   ├── __init__.py
│   ├── audio_pipeline.py         # Module 1: Audio I/O, convolve_scratch, Room IR, SNR/Surge/Crosstalk
│   ├── classical_and_stft.py     # Module 2: STFT, Window Leakage demo, Butterworth SOS (var order), Pole-Zero
│   ├── lms_engine.py             # Module 3: Standard LMS (from scratch), Stability Bounds, Sweeps
│   └── nlms_and_benchmark.py     # Module 4: NLMS (from scratch), SNR/EMSE/MSD/Blind NR/RTF, Batch Suite
├── app.py                        # Module 5: Interactive Streamlit DSP Studio (4 Tabs + Dual-Mic Mode)
├── tests/
│   └── test_pipeline.py          # Automated pytest Verification Suite
├── figures/                      # Exported 300 DPI plots
└── requirements.txt
```

---

## 4. Module-by-Module Specifications & API Contracts

### Module 1: `src/audio_pipeline.py`

**Responsibilities:**

* Load `.wav` files, convert to mono, resample to $16000\text{ Hz}$, normalize to $[-1, 1]$, and align lengths.
* Provide built-in fallback sample generators (speech-like formant/chirp + in-band $600\text{ Hz}$ hum, wideband fan noise, and non-stationary power surge) so the app works immediately even if `data/` is empty.
* Implement `convolve_scratch(x, h)` returning the causal part (`len(x)`).
* Simulate room acoustic path `v1 = convolve_scratch(x_ref, h_room)` using presets:
  * `"short"`: `[0.0, 0.8, -0.3, 0.1]`
  * `"medium"`: `[0.0, 0.0, 0.75, -0.35, 0.20, -0.10, 0.05]`
  * `"echo"`: `[0.0, 0.0, 0.7, 0.0, -0.4, 0.0, 0.25, -0.12, 0.06]`
* Controlled SNR mixing:

  $$
  \alpha = \sqrt{\frac{\sum s^2[n]}{\sum v_1^2[n] \cdot 10^{\text{SNR}_{\text{target}}/10}}}, \qquad d[n] = s[n] + \alpha v_1[n]
  $$
* Power surge injector (`apply_power_surge`) multiplying `x` by `gain` in $[t_{\text{start}}, t_{\text{end}}]$.
* Crosstalk injector: $x_{\text{leak}}[n] = x_{\text{ref}}[n] + \beta s[n]$.

**Exact Function Signatures:**

```python
load_audio(path: str, target_fs: int = 16000) -> tuple[np.ndarray, int]
convolve_scratch(x: np.ndarray, h: np.ndarray) -> np.ndarray
get_room_ir(preset: str = "medium") -> np.ndarray
apply_power_surge(x: np.ndarray, fs: int, t_start: float, t_end: float, gain: float = 6.0) -> np.ndarray
build_anc_scenario(
    s: np.ndarray,
    x_ref: np.ndarray,
    h_room: np.ndarray,
    target_snr_db: float = 0.0,
    crosstalk_ratio: float = 0.0,
) -> dict
# Returns: {"d", "x", "v1", "s", "h_room", "alpha"}
```

---

### Module 2: `src/classical_and_stft.py`

**Responsibilities:**

* `compute_stft`: Periodic Hann window (`n_fft=512`, `hop=256`, 50% overlap / COLA), `np.fft.rfft`, magnitude in dB ($20\log_{10}(|X| + 10^{-12})$).
* `window_leakage_demo`: Compare Rectangular, Hann, and Blackman FFTs on a non-integer-cycle sine wave ($f_0 = 1025\text{ Hz}$, $N = 256$, zero-padded to $4096$) to demonstrate spectral leakage suppression.
* `compute_auto_order`: Use `scipy.signal.buttord(wp, ws, gpass, gstop, fs=fs)` for written specs (`wp=(300, 3400)`, `ws=(100, 5000)`, `gpass=3`, `gstop=30`).
* `design_bandpass_sos`: Variable order `1..8` using `scipy.signal.butter(order, [lowcut, highcut], btype='band', fs=fs, output='sos')`.
* `analyze_filter`: Compute `freqs, mag_db, phase_deg` via `sosfreqz`, and `zeros, poles` via `sos2zpk`, plus `max_pole_mag = float(np.max(np.abs(poles)))` and `is_stable = bool(max_pole_mag < 1.0)`.
* `apply_classical_filter`: Support `zero_phase=True` (`sosfiltfilt`) and `zero_phase=False` (`sosfilt`).

**Exact Function Signatures:**

```python
compute_stft(sig: np.ndarray, fs: int = 16000, n_fft: int = 512, hop: int = 256, window: str = "hann") -> tuple[np.ndarray, np.ndarray, np.ndarray]
window_leakage_demo(fs: int = 16000, f0: float = 1025.0, N: int = 256) -> dict
compute_auto_order(fs: int = 16000, wp=(300, 3400), ws=(100, 5000), gpass: float = 3.0, gstop: float = 30.0) -> tuple[int, np.ndarray]
design_bandpass_sos(order: int = 4, lowcut: float = 300.0, highcut: float = 3400.0, fs: int = 16000) -> np.ndarray
analyze_filter(sos: np.ndarray, fs: int = 16000) -> dict
# Returns: {"freqs", "mag_db", "phase_deg", "zeros", "poles", "max_pole_mag", "is_stable"}
apply_classical_filter(x: np.ndarray, sos: np.ndarray, zero_phase: bool = True) -> np.ndarray
```

---

### Module 3: `src/lms_engine.py`

**Responsibilities:**

* `compute_lms_bounds`: Compute $P_x = \text{mean}(x^2)$, $\mu_{\max,\text{trace}} = \frac{1}{M P_x}$, sample autocorrelation matrix $\mathbf{R}$ ($M \times M$), $\lambda_{\max} = \max(\text{eigvalsh}(\mathbf{R}))$, $\mu_{\max,\text{eig}} = \frac{1}{\lambda_{\max}}$, and `recommended_mu = 0.1 * mu_max_trace`.
* `lms_anc`: Pure NumPy sample-by-sample Widrow LMS loop with:
  * Zero-padded sliding vector `x_vec` of length $M$.
  * **Divergence Guard:** If `not np.isfinite(e_n)` or `abs(e_n) > 1e6`, abort safely, set `diverged = True`, record `diverge_idx = n`, and return without crashing.
  * Record `w_history` every `record_stride` samples + measure `runtime_ms` via `time.perf_counter()`.
* Diagnostic sweeps: `sweep_lms_mu` and `sweep_lms_order`.

**Exact Function Signatures:**

```python
compute_lms_bounds(x: np.ndarray, M: int = 32) -> dict
# Returns: {"P_x", "mu_max_trace", "lambda_max", "mu_max_eig", "recommended_mu"}
lms_anc(d: np.ndarray, x: np.ndarray, M: int = 32, mu: float = 0.01, record_stride: int = 64) -> dict
# Returns: {"e", "y", "w_final", "w_history", "history_idx", "diverged", "diverge_idx", "runtime_ms"}
sweep_lms_mu(d: np.ndarray, x: np.ndarray, M: int, mu_values: list[float]) -> dict
sweep_lms_order(d: np.ndarray, x: np.ndarray, M_values: list[int], mu_ratio: float = 0.1) -> dict
```

---

### Module 4: `src/nlms_and_benchmark.py`

**Responsibilities:**

* `nlms_anc`: Pure NumPy sample-by-sample NLMS with `norm_sq = np.dot(x_vec, x_vec)`, `eps=1e-6`, optional `leakage=0.0`, `w_history` recording, and `runtime_ms`.
* Quantitative metrics:
  * `compute_snr(clean, test, start_idx=0)`: Full SNR (`start_idx=0`) and Steady-State SNR (`start_idx=int(0.5*fs)`).
  * `compute_emse_curve_db(v1, y, smooth_win=400)`: Smoothed Excess MSE $(v_1 - y)^2$ in dB using moving average.
  * `compute_msd_curve_db(w_history, h_room)`: Normalized Weight Misalignment in dB (zero-pad `h_room` or `w_history` to match length).
  * `compute_blind_nr(d_silence, e_silence)`: Noise reduction in dB for real Dual-Mic recordings without isolated $s[n]$.
  * `evaluate_single_run`: Return a clean `pd.DataFrame` with `Method`, `SNR_in (dB)`, `SNR_out Full (dB)`, `Delta SNR Full (dB)`, `SNR_out Steady (dB)`, `Delta SNR Steady (dB)`, `Runtime (ms)`, `RTF`.
  * `run_benchmark_suite`: Run Classical SOS, LMS, and NLMS across `snr_levels = [-5, 0, 5, 10]` and all scenarios, returning a summary `pd.DataFrame`.

**Exact Function Signatures:**

```python
nlms_anc(d: np.ndarray, x: np.ndarray, M: int = 32, mu_norm: float = 0.5, eps: float = 1e-6, leakage: float = 0.0, record_stride: int = 64) -> dict
# Returns: {"e", "y", "w_final", "w_history", "history_idx", "runtime_ms"}
compute_snr(clean: np.ndarray, test: np.ndarray, start_idx: int = 0) -> float
compute_emse_curve_db(v1: np.ndarray, y: np.ndarray, smooth_win: int = 400) -> np.ndarray
compute_msd_curve_db(w_history: np.ndarray, h_room: np.ndarray) -> np.ndarray
compute_blind_nr(d_silence: np.ndarray, e_silence: np.ndarray) -> float
evaluate_single_run(s, d, v1, results_dict: dict, fs: int = 16000, steady_sec: float = 0.5) -> pd.DataFrame
run_benchmark_suite(scenarios: list[dict], snr_levels: list[float] = [-5, 0, 5, 10]) -> pd.DataFrame
```

---

### Module 5: `app.py` & `tests/test_pipeline.py`

**Streamlit Studio (`app.py`):**

* Use `@st.cache_data` for audio loading and heavy computations so slider changes are instant.
* **Sidebar Controls:**
  * Mode selector: `Simulated Benchmark Mode` (built-in samples or upload `clean.wav` + `noise.wav`) vs. `Real Dual-Mic Mode` (upload `primary.wav` + `reference.wav`).
  * Noise controls: Type (`In-Band Hum`, `Wideband Fan`, `Non-Stationary Power Surge`), `Input SNR (-5..+15 dB)`, `Crosstalk (0%..30%)`, Room IR preset.
  * Classical Filter controls: Checkbox `Auto Order (buttord)` vs. slider `Manual var order (1..8)`, cutoffs `(300, 3400 Hz)`, `Zero-Phase vs Causal`.
  * Adaptive controls: `Filter Length M (4..128)`, `LMS mu` with a **live safety indicator** comparing against `mu_max_trace`, and `NLMS mu_norm (0.05..1.8)`.
* **4 Tabs:**
  1. **Audio & Waveforms:** `st.audio` players for Clean, Noisy, Classical, LMS, NLMS + WAV download buttons + synchronized waveform plots.
  2. **STFT Spectrograms:** 4-panel spectrograms with shared `vmin/vmax` colorbar + expandable Window Leakage comparison plot.
  3. **Classical Filter Lab:** Live-updating Frequency Response (Magnitude dB + Phase) & Pole-Zero Plot with Unit Circle and `STABLE (max |p| < 1)` badge.
  4. **LMS vs NLMS Lab:** EMSE & MSD learning curves + Stem plot comparing `w_final` vs `h_room` + metrics table (`evaluate_single_run`) + 300 DPI figure export button.

**Verification Suite (`tests/test_pipeline.py` with `pytest`):**

1. `test_convolve_scratch_accuracy`: Assert $\max |y_{\text{scratch}} - y_{\text{np}}| < 10^{-12}$.
2. `test_classical_sos_stability`: For every `order` in `1..8`, assert `is_stable == True` and `len(poles) == 2 * order`.
3. `test_adaptive_system_id_convergence`: With $s = 0$, assert both LMS and NLMS reduce MSE by $> 30\text{ dB}$ and $\|\mathbf{w}_{\text{final}} - \mathbf{h}_{\text{room}}\| < 10^{-2}$.
4. `test_nlms_power_surge_and_rtf`: Under a $10\times$ power surge, assert NLMS produces zero `NaN/Inf` values and achieves $\text{RTF} < 1.0$.

---

## 5. Step-by-Step Execution Order

1. Create `requirements.txt` (`numpy`, `scipy`, `matplotlib`, `pandas`, `streamlit`, `soundfile`, `pytest`) and folder scaffolding (`data/`, `src/`, `tests/`, `figures/`).
2. Implement `src/audio_pipeline.py` and `src/classical_and_stft.py`.
3. Implement `src/lms_engine.py` and `src/nlms_and_benchmark.py`.
4. Implement `tests/test_pipeline.py` and run `pytest -v` — fix any failures before proceeding.
5. Implement `app.py`, verify it launches cleanly with `streamlit run app.py`, and confirm all 4 tabs and sliders work without errors.