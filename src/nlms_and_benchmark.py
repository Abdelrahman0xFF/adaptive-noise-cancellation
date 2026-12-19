"""Module 4: Normalized LMS (from scratch), quantitative DSP metrics, and batch benchmarks.

Conventions:
    - Pure NumPy implementation inside ``nlms_anc`` (no ``np.convolve``,
      ``scipy.signal.convolve``, or ``padasip``).
    - NLMS weight update (no factor of 2):
        w[n+1] = (1 - leakage) * w[n] + (mu_norm / (||x[n]||^2 + eps)) * e[n] * x[n]
    - Stability bound: 0 < mu_norm < 2, default eps = 1e-6, optional leakage in [0, 1).
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from .audio_pipeline import build_anc_scenario
from .classical_and_stft import apply_classical_filter, design_bandpass_sos
from .lms_engine import compute_lms_bounds, lms_anc


def _as_1d_float64(arr: np.ndarray, name: str, *, allow_empty: bool = False) -> np.ndarray:
    """Validate and return a finite 1D float64 NumPy array."""
    sig = np.asarray(arr, dtype=np.float64)
    if sig.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {sig.shape}.")
    if not allow_empty and sig.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if sig.size > 0 and not np.all(np.isfinite(sig)):
        raise ValueError(f"{name} must contain only finite values.")
    return sig


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that a parameter is a positive integer (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    ival = int(value)
    if ival < 1:
        raise ValueError(f"{name} must be >= 1, got {ival}.")
    return ival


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

    Args:
        d: Primary noisy microphone signal d[n] = s[n] + v1[n].
        x: Reference noise microphone signal x[n].
        M: Number of adaptive FIR filter taps (filter length >= 1).
        mu_norm: Normalized step size (stable for 0 < mu_norm < 2).
        eps: Positive regularization constant to avoid division by zero during silence.
        leakage: Weight decay factor gamma in [0, 1); 0.0 disables leakage.
        record_stride: Save a snapshot of w[n] every ``record_stride`` samples for MSD.

    Returns:
        dict with keys:
            {"e", "y", "w_final", "w_history", "history_idx", "runtime_ms"}.
    """
    d_raw = _as_1d_float64(d, "d")
    x_raw = _as_1d_float64(x, "x")
    m_taps = _validate_positive_int(M, "M")
    stride = _validate_positive_int(record_stride, "record_stride")

    mu_f = float(mu_norm)
    eps_f = float(eps)
    leak_f = float(leakage)
    if not np.isfinite(mu_f) or mu_f <= 0.0:
        raise ValueError(f"mu_norm must be finite and > 0, got {mu_norm}.")
    if not np.isfinite(eps_f) or eps_f <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps}.")
    if not np.isfinite(leak_f) or not (0.0 <= leak_f < 1.0):
        raise ValueError(f"leakage must be in [0.0, 1.0), got {leakage}.")

    t0 = time.perf_counter()

    n_samples = min(d_raw.size, x_raw.size)
    d_arr = d_raw[:n_samples]
    x_arr = x_raw[:n_samples]

    w = np.zeros(m_taps, dtype=np.float64)
    x_vec = np.zeros(m_taps, dtype=np.float64)
    y = np.zeros(n_samples, dtype=np.float64)
    e = np.zeros(n_samples, dtype=np.float64)

    n_hist = (n_samples + stride - 1) // stride
    w_history = np.zeros((n_hist, m_taps), dtype=np.float64)
    history_idx = np.zeros(n_hist, dtype=np.int64)
    hist_pos = 0

    decay = 1.0 - leak_f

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
        if n % stride == 0:
            w_history[hist_pos] = w
            history_idx[hist_pos] = n
            hist_pos += 1

        # 4. NLMS update: w[n+1] = (1 - leakage)*w[n] + (mu_norm / (||x||^2 + eps)) * e[n] * x[n]
        norm_sq = float(np.dot(x_vec, x_vec))
        step = (mu_f / (norm_sq + eps_f)) * e_n
        if leak_f == 0.0:
            w = w + step * x_vec
        else:
            w = decay * w + step * x_vec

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
        delay_samples: Non-negative group delay D to compensate (aligns clean[n] with test[n + D]).

    Returns:
        SNR in decibels (dB).
    """
    c_full = _as_1d_float64(clean, "clean")
    t_full = _as_1d_float64(test, "test")

    if isinstance(start_idx, bool) or not isinstance(start_idx, (int, np.integer)) or int(start_idx) < 0:
        raise ValueError(f"start_idx must be an integer >= 0, got {start_idx}.")
    if (
        isinstance(delay_samples, bool)
        or not isinstance(delay_samples, (int, np.integer))
        or int(delay_samples) < 0
    ):
        raise ValueError(f"delay_samples must be an integer >= 0, got {delay_samples}.")

    start_i = int(start_idx)
    delay_i = int(delay_samples)
    n_common = min(c_full.size, t_full.size)

    if delay_i >= n_common:
        raise ValueError(
            f"delay_samples ({delay_i}) must be smaller than signal length ({n_common})."
        )

    if delay_i > 0:
        n_aligned = n_common - delay_i
        c_al = c_full[:n_aligned]
        t_al = t_full[delay_i:n_common]
    else:
        c_al = c_full[:n_common]
        t_al = t_full[:n_common]

    if start_i >= c_al.size:
        raise ValueError(
            f"start_idx ({start_i}) must be smaller than aligned signal length ({c_al.size})."
        )

    c_arr = c_al[start_i:]
    t_arr = t_al[start_i:]

    sig_pow = float(np.mean(c_arr ** 2))
    err_pow = float(np.mean((t_arr - c_arr) ** 2))
    return float(10.0 * np.log10(max(sig_pow, 1e-18) / max(err_pow, 1e-18)))


def compute_emse_curve_db(
    v1: np.ndarray,
    y: np.ndarray,
    smooth_win: int = 400,
) -> np.ndarray:
    """Compute smoothed Excess Mean-Square Error (EMSE) curve in dB.

    Equation:
        EMSE_dB[n] = 10 * log10( MA_W( (v1[n] - y[n])^2 ) )

    Uses an exact O(N) cumulative-sum moving average over valid windows.

    Args:
        v1: True room-filtered noise v1[n] at the primary microphone.
        y: Adaptive filter's noise estimate y[n] = w^T[n] * x_vec[n].
        smooth_win: Moving-average window length W in samples (400 = 25 ms at 16 kHz).

    Returns:
        1D float64 array of smoothed EMSE values in dB.
    """
    v1_arr = _as_1d_float64(v1, "v1")
    y_arr = _as_1d_float64(y, "y")
    win_req = _validate_positive_int(smooth_win, "smooth_win")

    n_common = min(v1_arr.size, y_arr.size)
    diff_sq = (v1_arr[:n_common] - y_arr[:n_common]) ** 2
    win = min(win_req, n_common)

    # Exact O(N) moving average equivalent to mode='valid' uniform boxcar smoothing
    cumsum = np.empty(n_common + 1, dtype=np.float64)
    cumsum[0] = 0.0
    np.cumsum(diff_sq, out=cumsum[1:])
    smoothed = (cumsum[win:] - cumsum[:-win]) / float(win)
    return 10.0 * np.log10(np.maximum(smoothed, 1e-18))


def compute_msd_curve_db(
    w_history: np.ndarray,
    h_room: np.ndarray,
) -> np.ndarray:
    """Compute normalized Mean-Square Deviation (weight misalignment) curve in dB.

    Equation:
        MSD_dB[k] = 20 * log10( ||w[k] - h_room||_2 / ||h_room||_2 )

    Args:
        w_history: Recorded weight snapshots of shape (n_snapshots, M).
        h_room: True room impulse response vector of length L.

    Returns:
        1D float64 array of normalized weight misalignment in dB.
    """
    w_hist = np.asarray(w_history, dtype=np.float64)
    if w_hist.ndim != 2:
        raise ValueError(f"w_history must be a 2D array of shape (n_snapshots, M), got {w_hist.shape}.")
    if w_hist.size > 0 and not np.all(np.isfinite(w_hist)):
        raise ValueError("w_history must contain only finite values.")

    h = _as_1d_float64(h_room, "h_room")
    if w_hist.shape[0] == 0:
        return np.empty(0, dtype=np.float64)

    m_w = w_hist.shape[1]
    m_h = h.size
    m_max = max(m_w, m_h)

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

    h_norm = max(float(np.linalg.norm(h_pad)), 1e-15)
    diffs = np.linalg.norm(w_pad - h_pad[None, :], axis=1)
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
    d_arr = _as_1d_float64(d_silence, "d_silence")
    e_arr = _as_1d_float64(e_silence, "e_silence")
    n_common = min(d_arr.size, e_arr.size)

    d_pow = float(np.mean(d_arr[:n_common] ** 2))
    e_pow = float(np.mean(e_arr[:n_common] ** 2))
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

    If a method reports ``diverged=True`` or produces non-finite samples in ``e``,
    its output SNR columns are recorded as ``NaN`` rather than misleading values from
    truncated post-divergence buffers.

    Args:
        s: Clean speech s[n].
        d: Noisy primary signal d[n].
        v1: True room noise v1[n] (kept for API symmetry).
        results_dict: Mapping {method_name: {"e": array, "runtime_ms": float, ...}}.
        fs: Sampling rate in Hz (positive integer).
        steady_sec: Seconds to skip before steady-state SNR evaluation (>= 0).

    Returns:
        pandas DataFrame comparing all methods.
    """
    _ = v1
    fs_i = _validate_positive_int(fs, "fs")
    if float(steady_sec) < 0.0:
        raise ValueError(f"steady_sec must be >= 0, got {steady_sec}.")

    s_arr = _as_1d_float64(s, "s")
    d_arr = _as_1d_float64(d, "d")
    n_common = min(s_arr.size, d_arr.size)
    s_arr = s_arr[:n_common]
    d_arr = d_arr[:n_common]

    steady_idx = min(int(round(float(steady_sec) * fs_i)), max(0, n_common - 1))
    snr_in_full = compute_snr(s_arr, d_arr, start_idx=0)
    snr_in_steady = compute_snr(s_arr, d_arr, start_idx=steady_idx)
    sig_dur_ms = max((n_common / float(fs_i)) * 1000.0, 1e-9)

    rows = []
    for method, res in results_dict.items():
        e_sig = np.asarray(res["e"], dtype=np.float64).ravel()
        delay = int(res.get("delay_samples", 0))
        runtime_ms = float(res.get("runtime_ms", 0.0))
        diverged = bool(res.get("diverged", False)) or not np.all(np.isfinite(e_sig))

        if diverged:
            snr_out_full = float("nan")
            delta_full = float("nan")
            snr_out_steady = float("nan")
            delta_steady = float("nan")
        else:
            snr_out_full = round(compute_snr(s_arr, e_sig, start_idx=0, delay_samples=delay), 2)
            delta_full = round(snr_out_full - snr_in_full, 2)
            eff_steady_idx = min(steady_idx, max(0, min(n_common, e_sig.size) - delay - 1))
            snr_out_steady = round(
                compute_snr(s_arr, e_sig, start_idx=eff_steady_idx, delay_samples=delay), 2
            )
            delta_steady = round(snr_out_steady - snr_in_steady, 2)

        rows.append(
            {
                "Method": method,
                "SNR_in (dB)": round(snr_in_full, 2),
                "SNR_out Full (dB)": snr_out_full,
                "Delta SNR Full (dB)": delta_full,
                "SNR_out Steady (dB)": snr_out_steady,
                "Delta SNR Steady (dB)": delta_steady,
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

    Each scenario dict may provide either:
        - Precomputed ``{"s", "x", "v1"}`` (optionally ``"name"``, ``"fs"``, ``"M"``, ``"mu_norm"``), or
        - Raw acoustic setup ``{"s", "x_ref" (or "x"), "h_room"}`` (optionally ``"crosstalk_ratio"``),
          synthesized via ``build_anc_scenario``.
    """
    if snr_levels is None:
        snr_levels = [-5.0, 0.0, 5.0, 10.0]

    frames: list[pd.DataFrame] = []
    sos_cache: dict[int, np.ndarray] = {}

    for idx, scen in enumerate(scenarios):
        name = str(scen.get("name", f"Scenario_{idx}"))
        fs = _validate_positive_int(int(scen.get("fs", 16000)), "fs")
        m_taps = _validate_positive_int(int(scen.get("M", 32)), "M")
        mu_norm = float(scen.get("mu_norm", 0.15))
        crosstalk = float(scen.get("crosstalk_ratio", 0.0))

        if fs not in sos_cache:
            sos_cache[fs] = design_bandpass_sos(order=4, lowcut=300.0, highcut=3400.0, fs=fs)
        sos = sos_cache[fs]

        s = _as_1d_float64(scen["s"], "s")
        has_room = "h_room" in scen and "v1" not in scen

        for snr_db in snr_levels:
            if has_room:
                raw_x_ref = scen["x_ref"] if "x_ref" in scen else scen["x"]
                x_ref = _as_1d_float64(raw_x_ref, "x_ref")
                built = build_anc_scenario(
                    s=s,
                    x_ref=x_ref,
                    h_room=np.asarray(scen["h_room"], dtype=np.float64),
                    target_snr_db=float(snr_db),
                    crosstalk_ratio=crosstalk,
                )
                s_use = built["s"]
                d_scaled = built["d"]
                x_scaled = built["x"]
                v1_scaled = built["v1"]
            else:
                x_base = _as_1d_float64(scen["x"], "x")
                v1_base = _as_1d_float64(scen["v1"], "v1")
                n_common = min(s.size, x_base.size, v1_base.size)
                s_use = s[:n_common]
                x_b = x_base[:n_common]
                v1_b = v1_base[:n_common]

                s_pow = float(np.sum(s_use ** 2))
                v_pow = float(np.sum(v1_b ** 2))
                if v_pow == 0.0:
                    scale = 0.0
                elif s_pow == 0.0:
                    scale = 1.0
                else:
                    scale = float(np.sqrt(s_pow / (v_pow * (10.0 ** (float(snr_db) / 10.0)))))

                v1_scaled = scale * v1_b
                x_scaled = scale * x_b + crosstalk * s_use
                d_scaled = s_use + v1_scaled

            # 1. Classical Butterworth SOS (timed accurately)
            t_cls = time.perf_counter()
            y_cls = apply_classical_filter(d_scaled, sos, zero_phase=True)
            cls_ms = (time.perf_counter() - t_cls) * 1000.0

            # 2. Standard Widrow LMS
            bounds = compute_lms_bounds(x_scaled, M=m_taps)
            lms_res = lms_anc(d_scaled, x_scaled, M=m_taps, mu=float(bounds["recommended_mu"]))

            # 3. Normalized LMS
            nlms_res = nlms_anc(d_scaled, x_scaled, M=m_taps, mu_norm=mu_norm)

            df = evaluate_single_run(
                s_use,
                d_scaled,
                v1_scaled,
                {
                    "Classical IIR SOS": {"e": y_cls, "runtime_ms": cls_ms},
                    "Standard LMS": lms_res,
                    "NLMS": nlms_res,
                },
                fs=fs,
            )
            df.insert(0, "Scenario", name)
            df.insert(1, "Target SNR (dB)", float(snr_db))
            frames.append(df)

    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
