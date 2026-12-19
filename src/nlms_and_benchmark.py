"""Module 4: Normalized LMS (from scratch), quantitative DSP metrics, and batch benchmarks.

Mathematical Overview:
    In Adaptive Noise Cancellation (ANC), the primary microphone observes:
        d[n] = s[n] + v1[n]
    where s[n] is clean speech and v1[n] = (h_room * x)[n] is room-filtered noise.
    The adaptive FIR filter w[n] filters the reference mic x[n] to produce:
        y[n] = w^T[n] * x_vec[n]      (noise estimate)
        e[n] = d[n] - y[n]            (cleaned speech estimate: s[n] + (v1[n] - y[n]))
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .classical_and_stft import apply_classical_filter, design_bandpass_sos
from .lms_engine import compute_lms_bounds, lms_anc


def nlms_anc(
    d: np.ndarray,
    x: np.ndarray,
    M: int = 32,
    mu_norm: float = 0.5,
    eps: float = 1e-6,
    leakage: float = 0.0,
    record_stride: int = 64,
) -> dict:
    """Run sample-by-sample Normalized LMS (NLMS) ANC from scratch.

    Equations:
        x_vec[n] = [x[n], x[n-1], ..., x[n-M+1]]^T          (tapped delay line)
        y[n]     = w^T[n] * x_vec[n]                        (estimated room noise)
        e[n]     = d[n] - y[n]                              (error / cleaned speech)
        ||x[n]||^2 = x_vec^T[n] * x_vec[n]                  (instantaneous input energy)
        w[n+1]   = (1 - leakage) * w[n]
                   + (mu_norm / (||x[n]||^2 + eps)) * e[n] * x_vec[n]

    Stability:
        Unlike Widrow LMS (factor of 2, step bound depends on input power P_x),
        NLMS divides by ||x[n]||^2 + eps, making it universally stable for
        0 < mu_norm < 2 regardless of sudden noise power surges.

    Args:
        d: Primary noisy microphone signal d[n] = s[n] + v1[n].
        x: Reference noise microphone signal x[n].
        M: Number of adaptive FIR filter taps (filter length).
        mu_norm: Normalized step size (0 < mu_norm < 2). Smaller = lower misadjustment.
        eps: Small regularization constant to avoid division by zero during silence.
        leakage: Weight decay factor gamma in [0, 1); 0.0 disables leakage.
        record_stride: Save a snapshot of w[n] every `record_stride` samples for MSD.

    Returns:
        dict with keys:
            - e: Cleaned output signal e[n] (1D float64 array).
            - y: Estimated noise signal y[n] (1D float64 array).
            - w_final: Final learned FIR tap weights w[N] (length M).
            - w_history: Recorded weight snapshots (n_snapshots x M).
            - history_idx: Sample indices corresponding to w_history rows.
            - runtime_ms: Wall-clock execution time in milliseconds.
    """
    t0 = time.perf_counter()

    # Ensure 1D float64 arrays and align to common length N
    d_arr = np.asarray(d, dtype=np.float64)
    x_arr = np.asarray(x, dtype=np.float64)
    n_samples = min(len(d_arr), len(x_arr))
    d_arr = d_arr[:n_samples]
    x_arr = x_arr[:n_samples]

    w = np.zeros(M, dtype=np.float64)        # Adaptive FIR weight vector w[n]
    x_vec = np.zeros(M, dtype=np.float64)    # Sliding reference buffer [x[n], ..., x[n-M+1]]
    y = np.zeros(n_samples, dtype=np.float64)  # Output noise estimate y[n]
    e = np.zeros(n_samples, dtype=np.float64)  # Error / cleaned speech e[n]

    # Preallocate weight history buffer using ceiling division
    n_hist = (n_samples + record_stride - 1) // record_stride
    w_history = np.zeros((n_hist, M), dtype=np.float64)
    history_idx = np.zeros(n_hist, dtype=np.int64)
    hist_pos = 0

    decay = 1.0 - float(leakage)  # (1 - gamma) shrinkage factor for leaky NLMS
    mu_f = float(mu_norm)         # Normalized step size mu_tilde
    eps_f = float(eps)            # Regularization epsilon

    for n in range(n_samples):
        # 1. Update tapped delay line: x_vec = [x[n], x[n-1], ..., x[n-M+1]]
        x_vec[1:] = x_vec[:-1]
        x_vec[0] = x_arr[n]

        # 2. Filter output & cancellation: y[n] = w^T x[n], e[n] = d[n] - y[n]
        y_n = float(np.dot(w, x_vec))
        e_n = float(d_arr[n] - y_n)
        y[n] = y_n
        e[n] = e_n

        # 3. Record weight snapshot for MSD convergence curve
        if n % record_stride == 0:
            w_history[hist_pos] = w
            history_idx[hist_pos] = n
            hist_pos += 1

        # 4. NLMS update: w[n+1] = (1 - leakage)*w[n] + (mu_norm / (||x||^2 + eps)) * e[n] * x[n]
        norm_sq = float(np.dot(x_vec, x_vec))
        w = decay * w + (mu_f / (norm_sq + eps_f)) * e_n * x_vec

    runtime_ms = (time.perf_counter() - t0) * 1000.0
    return {
        "e": e,
        "y": y,
        "w_final": w,
        "w_history": w_history[:hist_pos],
        "history_idx": history_idx[:hist_pos],
        "runtime_ms": float(runtime_ms),
    }


def compute_snr(
    clean: np.ndarray,
    test: np.ndarray,
    start_idx: int = 0,
    delay_samples: int = 0,
) -> float:
    """Compute Signal-to-Noise Ratio (SNR) in dB with optional group-delay alignment.

    Equation:
        SNR (dB) = 10 * log10( mean(s^2) / mean((s_hat - s)^2) )

    Args:
        clean: Ground-truth clean speech s[n].
        test: Test/estimated signal s_hat[n] (e.g., d[n], y_classical[n], or e[n]).
        start_idx: Sample offset after alignment (0 = full clip, 0.5*fs = steady-state).
        delay_samples: Group delay D to compensate (aligns clean[n] with test[n + D],
            e.g., D = M // 2 = 50 for a linear-phase order-100 FIR filter).

    Returns:
        SNR in decibels (dB).
    """
    c_full = np.asarray(clean, dtype=np.float64)
    t_full = np.asarray(test, dtype=np.float64)
    n_common = min(len(c_full), len(t_full))

    # Shift test earlier by delay_samples so linear-phase FIR outputs align with clean speech
    if delay_samples > 0 and delay_samples < n_common:
        n_aligned = n_common - delay_samples
        c_al = c_full[:n_aligned]
        t_al = t_full[delay_samples:n_common]
    else:
        c_al = c_full[:n_common]
        t_al = t_full[:n_common]

    c_arr = c_al[start_idx:]
    t_arr = t_al[start_idx:]

    sig_pow = float(np.mean(c_arr ** 2))              # P_s = E[s^2]
    err_pow = float(np.mean((t_arr - c_arr) ** 2))     # P_noise = E[(s_hat - s)^2]
    return float(10.0 * np.log10(max(sig_pow, 1e-18) / max(err_pow, 1e-18)))


def compute_emse_curve_db(
    v1: np.ndarray,
    y: np.ndarray,
    smooth_win: int = 400,
) -> np.ndarray:
    """Compute smoothed Excess Mean-Square Error (EMSE) curve in dB.

    Equation:
        EMSE_dB[n] = 10 * log10( MA_W( (v1[n] - y[n])^2 ) )

    Args:
        v1: True room-filtered noise v1[n] at the primary microphone.
        y: Adaptive filter's noise estimate y[n] = w^T[n] * x_vec[n].
        smooth_win: Moving-average window length W in samples (400 = 25 ms at 16 kHz).

    Returns:
        1D float64 array of smoothed EMSE values in dB.
    """
    # Residual noise power (v1 - y)^2 isolates filter estimation error from speech s[n]
    diff_sq = (np.asarray(v1, dtype=np.float64) - np.asarray(y, dtype=np.float64)) ** 2
    win = max(1, min(int(smooth_win), len(diff_sq)))
    kernel = np.ones(win, dtype=np.float64) / float(win)  # Uniform MA kernel of sum 1
    smoothed = np.convolve(diff_sq, kernel, mode="valid")
    return 10.0 * np.log10(np.maximum(smoothed, 1e-18))


def compute_msd_curve_db(
    w_history: np.ndarray,
    h_room: np.ndarray,
) -> np.ndarray:
    """Compute normalized Mean-Square Deviation (weight misalignment) curve in dB.

    Equation:
        MSD_dB[k] = 20 * log10( ||w[k] - h_room||_2 / ||h_room||_2 )
        (Uses 20*log10 because L2 norm is an amplitude ratio, equivalent to 10*log10 of ||.||^2.)

    Args:
        w_history: Recorded weight snapshots of shape (n_snapshots, M).
        h_room: True room impulse response vector of length L.

    Returns:
        1D float64 array of normalized weight misalignment in dB.
    """
    w_hist = np.asarray(w_history, dtype=np.float64)
    h = np.asarray(h_room, dtype=np.float64)
    m_w = w_hist.shape[1]
    m_h = len(h)
    m_max = max(m_w, m_h)  # Pad shorter vector with zeros so dimensions match

    if m_w < m_max:
        w_pad = np.zeros((w_hist.shape[0], m_max), dtype=np.float64)
        w_pad[:, :m_w] = w_hist
    else:
        w_pad = w_hist

    if m_h < m_max:
        h_pad = np.zeros(m_max, dtype=np.float64)
        h_pad[:m_h] = h
    else:
        h_pad = h

    h_norm = max(float(np.linalg.norm(h_pad)), 1e-15)        # ||h_room||_2
    diffs = np.linalg.norm(w_pad - h_pad[None, :], axis=1)   # ||w[k] - h_room||_2 per snapshot
    return 20.0 * np.log10(np.maximum(diffs / h_norm, 1e-15))


def compute_blind_nr(d_silence: np.ndarray, e_silence: np.ndarray) -> float:
    """Compute blind Noise Reduction (NR) in dB during speech-absent segments (dual-mic mode).

    During silence (s[n] == 0), d[n] = v1[n] and e[n] = v1[n] - y[n], so:
        NR_blind (dB) = 10 * log10( mean(d_silence^2) / mean(e_silence^2) )

    Args:
        d_silence: Primary mic segment with no speech.
        e_silence: Cancelled output segment over the same silence window.

    Returns:
        Noise reduction in dB (positive = noise attenuated).
    """
    d_pow = float(np.mean(np.asarray(d_silence, dtype=np.float64) ** 2))
    e_pow = float(np.mean(np.asarray(e_silence, dtype=np.float64) ** 2))
    return float(10.0 * np.log10(max(d_pow, 1e-18) / max(e_pow, 1e-18)))


def evaluate_single_run(
    s: np.ndarray,
    d: np.ndarray,
    v1: np.ndarray,
    results_dict: dict,
    fs: int = 16000,
    steady_sec: float = 0.5,
) -> pd.DataFrame:
    """Build a summary DataFrame with Full/Steady SNR, Delta SNR, Runtime (ms), and RTF.

    Equations:
        Delta_SNR = SNR_out - SNR_in
        RTF       = runtime_ms / signal_duration_ms    (RTF < 1.0 => faster than real time)

    Args:
        s: Clean speech s[n].
        d: Noisy primary signal d[n].
        v1: True room noise v1[n] (kept for API symmetry).
        results_dict: Mapping {method_name: {"e": array, "runtime_ms": float, ...}}.
        fs: Sampling rate in Hz.
        steady_sec: Seconds to skip before steady-state SNR evaluation.

    Returns:
        pandas DataFrame comparing all methods.
    """
    _ = v1
    steady_idx = min(int(round(steady_sec * fs)), max(0, len(s) - 1))
    snr_in_full = compute_snr(s, d, start_idx=0)
    snr_in_steady = compute_snr(s, d, start_idx=steady_idx)
    sig_dur_ms = max((len(s) / float(fs)) * 1000.0, 1e-9)

    rows = []
    for method, res in results_dict.items():
        e_sig = np.asarray(res["e"], dtype=np.float64)
        delay = int(res.get("delay_samples", 0))  # Non-zero only for group-delay-aligned FIR
        snr_out_full = compute_snr(s, e_sig, start_idx=0, delay_samples=delay)
        snr_out_steady = compute_snr(s, e_sig, start_idx=steady_idx, delay_samples=delay)
        runtime_ms = float(res.get("runtime_ms", 0.0))
        rows.append(
            {
                "Method": method,
                "SNR_in (dB)": round(snr_in_full, 2),
                "SNR_out Full (dB)": round(snr_out_full, 2),
                "Delta SNR Full (dB)": round(snr_out_full - snr_in_full, 2),
                "SNR_out Steady (dB)": round(snr_out_steady, 2),
                "Delta SNR Steady (dB)": round(snr_out_steady - snr_in_steady, 2),
                "Runtime (ms)": round(runtime_ms, 2),
                "RTF": round(runtime_ms / sig_dur_ms, 4),
            }
        )
    return pd.DataFrame(rows)


def run_benchmark_suite(
    scenarios: list[dict],
    snr_levels: list[float] | None = None,
) -> pd.DataFrame:
    """Run Classical SOS, LMS, and NLMS across scenarios and SNR levels (default [-5, 0, 5, 10]).

    SNR Scaling Equation:
        scale = sqrt( sum(s^2) / (sum(v1^2) * 10^(SNR_target / 10)) )
        Both v1 and x are multiplied by `scale` so the acoustic path ratio v1 / x is preserved.
    """
    if snr_levels is None:
        snr_levels = [-5.0, 0.0, 5.0, 10.0]

    frames: list[pd.DataFrame] = []
    sos = design_bandpass_sos(order=4, lowcut=300.0, highcut=3400.0, fs=16000)

    for idx, scen in enumerate(scenarios):
        name = scen.get("name", f"Scenario_{idx}")
        s = np.asarray(scen["s"], dtype=np.float64)
        x_base = np.asarray(scen["x"], dtype=np.float64)
        v1_base = np.asarray(scen["v1"], dtype=np.float64)
        fs = int(scen.get("fs", 16000))
        m_taps = int(scen.get("M", 32))

        for snr_db in snr_levels:
            # Compute SNR scaling factor alpha = sqrt(E_s / (E_v1 * 10^(SNR_dB / 10)))
            s_pow = float(np.sum(s ** 2))
            v_pow = float(np.sum(v1_base ** 2))
            scale = np.sqrt(s_pow / (max(v_pow, 1e-18) * (10.0 ** (float(snr_db) / 10.0)))) if s_pow > 0 else 1.0
            v1_scaled = scale * v1_base
            x_scaled = scale * x_base
            d_scaled = s + v1_scaled

            y_cls = apply_classical_filter(d_scaled, sos, zero_phase=True)
            bounds = compute_lms_bounds(x_scaled, M=m_taps)
            lms_res = lms_anc(d_scaled, x_scaled, M=m_taps, mu=float(bounds["recommended_mu"]))
            nlms_res = nlms_anc(d_scaled, x_scaled, M=m_taps, mu_norm=0.5)

            df = evaluate_single_run(
                s,
                d_scaled,
                v1_scaled,
                {
                    "Classical IIR SOS": {"e": y_cls, "runtime_ms": 0.0},
                    "Standard LMS": lms_res,
                    "NLMS": nlms_res,
                },
                fs=fs,
            )
            df.insert(0, "Scenario", name)
            df.insert(1, "Target SNR (dB)", float(snr_db))
            frames.append(df)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
