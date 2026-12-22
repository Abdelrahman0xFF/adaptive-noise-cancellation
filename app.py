"""Module 5: Interactive Streamlit DSP Studio for Adaptive Noise Cancellation.

This module is a presentation and orchestration layer only. All DSP algorithms
live in Modules 1-4 under ``src/`` and are called through their public APIs.

Two operating modes are supported:

* Simulated Benchmark Mode: clean speech plus a noise source is passed through a
  simulated room path with controlled SNR and optional crosstalk. Ground-truth
  clean speech, noise, and room IR are available, so SNR, EMSE, and MSD metrics
  are shown.
* Real Dual-Mic Mode: two uploaded recordings are used directly. No clean
  speech, true noise, or room IR exists, so ground-truth metrics are never
  fabricated. Only blind noise reduction and diagnostics are shown.
"""

from __future__ import annotations

import hashlib
import io
import time
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import soundfile as sf
import streamlit as st

from src.audio_pipeline import (
    apply_power_surge,
    build_anc_scenario,
    get_room_ir,
    load_audio,
)
from src.classical_and_stft import (
    analyze_filter,
    apply_classical_filter,
    compute_auto_order,
    compute_stft,
    design_bandpass_sos,
    window_leakage_demo,
)
from src.lms_engine import compute_lms_bounds, lms_anc
from src.nlms_and_benchmark import (
    compute_blind_nr,
    compute_emse_curve_db,
    compute_msd_curve_db,
    compute_snr,
    evaluate_single_run,
    nlms_anc,
    run_benchmark_suite,
)

# ---------------------------------------------------------------------------
# Global run conventions and UI constants
# ---------------------------------------------------------------------------

FS: int = 16000
N_FFT: int = 512
HOP: int = 256
SMOOTH_WIN: int = 400
RECORD_STRIDE: int = 64
MIN_SAMPLES: int = N_FFT
SURGE_START_FRACTION: float = 0.30
SURGE_END_FRACTION: float = 0.55
MAX_DISPLAY_POINTS: int = 4_000

SIMULATED_MODE = "Simulated Benchmark Mode"
REAL_MODE = "Real Dual-Mic Mode"

NOISE_HUM = "In-Band Hum (600 Hz)"
NOISE_FAN = "Wideband Fan (ESC-50)"
NOISE_ENGINE = "Engine Noise (ESC-50)"
NOISE_WASHER = "Washing Machine (ESC-50)"
NOISE_SURGE = "Non-Stationary Power Surge"
NOISE_OPTIONS = [NOISE_HUM, NOISE_FAN, NOISE_ENGINE, NOISE_WASHER, NOISE_SURGE]

NOISE_FILES: dict[str, str | None] = {
    NOISE_HUM: None,  # Pure 600 Hz in-band hum to demonstrate classical IIR failure
    NOISE_FAN: "noise_vacuum_fan.wav",
    NOISE_ENGINE: "noise_engine.wav",
    NOISE_WASHER: "noise_washing_mach.wav",
    NOISE_SURGE: "noise_vacuum_fan.wav",
}
NOISE_FALLBACK_KIND = {
    NOISE_HUM: "hum",
    NOISE_FAN: "fan",
    NOISE_ENGINE: "fan",
    NOISE_WASHER: "fan",
    NOISE_SURGE: "fan",
}

APP_DIR = Path(__file__).resolve().parent
DATA_DIR = APP_DIR / "data"
FIGURES_DIR = APP_DIR / "figures"
SPEECH_FILE = "speech_clean.wav"


# ---------------------------------------------------------------------------
# Cached audio loading and validation
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _load_bundled_audio(path_str: str) -> tuple[np.ndarray, int]:
    """Load a bundled WAV file through Module 1."""
    return load_audio(path_str, target_fs=FS)


@st.cache_data(show_spinner=False)
def _load_uploaded_audio(file_bytes: bytes) -> tuple[np.ndarray, int]:
    """Decode uploaded WAV bytes directly in memory through Module 1."""
    return load_audio(io.BytesIO(file_bytes), target_fs=FS)


@st.cache_data(show_spinner=False)
def _fallback_audio(kind: str, fs: int = FS) -> np.ndarray:
    """Deterministic synthetic fallback used only if a bundled WAV is missing."""
    if kind == "speech":
        duration = 3.4
        t = np.arange(int(round(duration * fs)), dtype=np.float64) / fs
        f0 = 145.0 + 28.0 * np.sin(2.0 * np.pi * 1.3 * t)
        phase = 2.0 * np.pi * np.cumsum(f0) / fs
        envelope = 0.55 + 0.45 * np.sin(2.0 * np.pi * 2.6 * t) ** 2
        sig = (
            0.60 * np.sin(phase)
            + 0.24 * np.sin(2.0 * phase + 0.4)
            + 0.12 * np.sin(3.0 * phase + 0.9)
        ) * envelope
        sig += 0.15 * np.sin(2.0 * np.pi * 900.0 * t + np.pi * t**2)
    else:
        duration = 4.0
        n_samples = int(round(duration * fs))
        t = np.arange(n_samples, dtype=np.float64) / fs
        rng = np.random.default_rng(2026)
        noise = rng.standard_normal(n_samples)
        if kind == "hum":
            sig = (
                0.65 * np.sin(2.0 * np.pi * 600.0 * t)
                + 0.25 * np.sin(2.0 * np.pi * 1200.0 * t + 0.3)
                + 0.10 * np.sin(2.0 * np.pi * 1800.0 * t + 0.7)
                + 0.12 * noise
            )
        else:
            sig = 0.55 * noise + 0.25 * np.sin(2.0 * np.pi * 180.0 * t)
            sig += 0.15 * np.sin(2.0 * np.pi * 750.0 * t)

    sig = np.asarray(sig, dtype=np.float64)
    peak = float(np.max(np.abs(sig)))
    if peak > 0.0:
        sig = sig / peak * 0.85
    return sig


def _validate_loaded(
    sig: np.ndarray,
    fs: int,
    label: str,
    *,
    min_samples: int = MIN_SAMPLES,
) -> np.ndarray:
    """Validate a loaded signal and return a contiguous float64 1D array."""
    arr = np.asarray(sig, dtype=np.float64)
    if arr.ndim != 1 or arr.size == 0:
        raise ValueError(f"{label} did not produce a non-empty mono signal.")
    if arr.size < min_samples:
        raise ValueError(
            f"{label} is too short ({arr.size} samples = {arr.size / fs:.3f} s). "
            f"At least {min_samples} samples are required for STFT and filtering."
        )
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains NaN or Inf values and cannot be processed.")
    return np.ascontiguousarray(arr, dtype=np.float64)


def _load_simulated_sources(
    scenario_name: str,
    clean_upload: Any | None,
    noise_upload: Any | None,
) -> tuple[np.ndarray, str, np.ndarray, str]:
    """Resolve clean and noise arrays from uploads, bundled files, or fallbacks."""
    if clean_upload is not None:
        clean, fs = _load_uploaded_audio(clean_upload.getvalue())
        clean_label = f"Uploaded: {clean_upload.name}"
    else:
        speech_path = DATA_DIR / SPEECH_FILE
        try:
            if not speech_path.is_file():
                raise FileNotFoundError(str(speech_path))
            clean, fs = _load_bundled_audio(str(speech_path))
            clean_label = "Bundled: speech_clean.wav"
        except Exception:
            clean = _fallback_audio("speech")
            fs = FS
            clean_label = "Synthetic speech fallback (bundled file unavailable)"
    clean_arr = _validate_loaded(clean, fs, "Clean speech")

    if noise_upload is not None:
        noise, fs_noise = _load_uploaded_audio(noise_upload.getvalue())
        noise_label = f"Uploaded: {noise_upload.name}"
    else:
        bundled_name = NOISE_FILES[scenario_name]
        if bundled_name is None:
            noise = _fallback_audio(NOISE_FALLBACK_KIND[scenario_name])
            fs_noise = FS
            noise_label = "Synthetic 600 Hz in-band hum (+ harmonics)"
        else:
            noise_path = DATA_DIR / bundled_name
            try:
                if not noise_path.is_file():
                    raise FileNotFoundError(str(noise_path))
                noise, fs_noise = _load_bundled_audio(str(noise_path))
                noise_label = f"Bundled: {bundled_name}"
            except Exception:
                noise = _fallback_audio(NOISE_FALLBACK_KIND[scenario_name])
                fs_noise = FS
                noise_label = f"Synthetic {NOISE_FALLBACK_KIND[scenario_name]} fallback"
    noise_arr = _validate_loaded(noise, fs_noise, "Noise reference")
    return clean_arr, clean_label, noise_arr, noise_label


# ---------------------------------------------------------------------------
# Cached DSP orchestration (no DSP algorithm is reimplemented here)
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _build_scenario_cached(
    clean: np.ndarray,
    noise: np.ndarray,
    h_room: np.ndarray,
    target_snr_db: float,
    crosstalk_ratio: float,
    surge_enabled: bool,
    surge_gain: float,
    fs: int,
) -> dict[str, Any]:
    """Optionally apply a power surge, then synthesize the ANC scenario."""
    n_common = min(clean.size, noise.size)
    duration = n_common / float(fs)
    t_start = SURGE_START_FRACTION * duration
    t_end = SURGE_END_FRACTION * duration

    if surge_enabled:
        noise_for_scenario = apply_power_surge(
            noise, fs, t_start, t_end, gain=float(surge_gain)
        )
    else:
        noise_for_scenario = np.asarray(noise, dtype=np.float64)

    scenario = build_anc_scenario(
        s=clean,
        x_ref=noise_for_scenario,
        h_room=h_room,
        target_snr_db=float(target_snr_db),
        crosstalk_ratio=float(crosstalk_ratio),
    )
    return {
        "scenario": scenario,
        "surge_enabled": bool(surge_enabled),
        "surge_gain": float(surge_gain) if surge_enabled else 1.0,
        "surge_t_start": float(t_start) if surge_enabled else None,
        "surge_t_end": float(t_end) if surge_enabled else None,
        "input_common_samples": int(n_common),
    }


@st.cache_data(show_spinner=False)
def _bounds_cached(x: np.ndarray, M: int) -> dict[str, float]:
    return compute_lms_bounds(x, M=M)


@st.cache_data(show_spinner=False)
def _design_filter_cached(
    auto_order: bool,
    manual_order: int,
    lowcut: float,
    highcut: float,
    fs: int,
) -> tuple[int, np.ndarray, float, float, str]:
    """Return effective order, SOS, stopband edges, and a design note."""
    if auto_order:
        nyquist = fs / 2.0
        # Use PLAN.md reference stopband (100, 5000 Hz) for standard voice cutoffs (300, 3400 Hz)
        if abs(lowcut - 300.0) < 1e-6 and abs(highcut - 3400.0) < 1e-6 and nyquist > 5000.0:
            ws_low = 100.0
            ws_high = 5000.0
        else:
            ws_low = max(1.0, lowcut / 3.0)
            ws_high = min(0.98 * nyquist, max(highcut + 100.0, 1.45 * highcut))
        order, sos = compute_auto_order(
            fs=fs,
            wp=(float(lowcut), float(highcut)),
            ws=(float(ws_low), float(ws_high)),
            gpass=3.0,
            gstop=30.0,
        )
        return int(order), sos, float(ws_low), float(ws_high), "buttord auto order"

    sos = design_bandpass_sos(
        order=int(manual_order),
        lowcut=float(lowcut),
        highcut=float(highcut),
        fs=fs,
    )
    return int(manual_order), sos, float("nan"), float("nan"), "manual order"


@st.cache_data(show_spinner=False)
def _analyze_filter_cached(sos: np.ndarray, fs: int) -> dict[str, Any]:
    return analyze_filter(sos, fs=fs)


@st.cache_data(show_spinner=False)
def _run_classical_cached(
    d: np.ndarray, sos: np.ndarray, zero_phase: bool
) -> dict[str, Any]:
    t0 = time.perf_counter()
    e = apply_classical_filter(d, sos, zero_phase=zero_phase)
    runtime_ms = (time.perf_counter() - t0) * 1000.0
    return {"e": e, "runtime_ms": float(runtime_ms)}


@st.cache_data(show_spinner=False)
def _run_lms_cached(
    d: np.ndarray, x: np.ndarray, M: int, mu: float
) -> dict[str, Any]:
    return lms_anc(d, x, M=int(M), mu=float(mu), record_stride=RECORD_STRIDE)


@st.cache_data(show_spinner=False)
def _run_nlms_cached(
    d: np.ndarray, x: np.ndarray, M: int, mu_norm: float, leakage: float = 0.0
) -> dict[str, Any]:
    return nlms_anc(
        d,
        x,
        M=int(M),
        mu_norm=float(mu_norm),
        eps=1e-6,
        leakage=float(leakage),
        record_stride=RECORD_STRIDE,
    )


@st.cache_data(show_spinner=False)
def _stft_cached(sig: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return compute_stft(sig, fs=fs, n_fft=N_FFT, hop=HOP, window="hann")


@st.cache_data(show_spinner=False)
def _leakage_cached(fs: int) -> dict[str, Any]:
    return window_leakage_demo(fs=fs, f0=1025.0, N=256)


@st.cache_data(show_spinner=False)
def _group_delay_cached(
    freqs: np.ndarray,
    phase_deg: np.ndarray,
    lowcut: float,
    highcut: float,
    fs: int,
) -> float:
    """Estimate causal passband group delay in samples from the phase response."""
    mask = (freqs >= lowcut) & (freqs <= highcut)
    if int(np.count_nonzero(mask)) < 3:
        return 0.0
    omega = 2.0 * np.pi * freqs[mask] / float(fs)
    phase_rad = np.radians(phase_deg[mask])
    dphi_domega = np.gradient(phase_rad, omega)
    delay = float(-np.median(dphi_domega))
    return max(0.0, delay)


# ---------------------------------------------------------------------------
# Metrics and diagnostics
# ---------------------------------------------------------------------------


def _method_results(
    classical: dict[str, Any],
    lms: dict[str, Any],
    nlms: dict[str, Any],
) -> dict[str, dict[str, Any]]:
    return {
        "Classical IIR SOS": classical,
        "Standard LMS": lms,
        "NLMS": nlms,
    }


def _simulated_metrics(
    s: np.ndarray,
    d: np.ndarray,
    v1: np.ndarray,
    methods: dict[str, dict[str, Any]],
    fs: int,
) -> pd.DataFrame:
    return evaluate_single_run(s, d, v1, methods, fs=fs, steady_sec=0.5)


def _blind_segments(
    d: np.ndarray,
    e: np.ndarray,
    start: int,
    end: int,
    delay: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Return aligned primary/error segments for blind NR evaluation."""
    delay_i = max(0, int(delay))
    length = min(end - start, d.size - start, e.size - (start + delay_i))
    if length <= 0:
        return None
    return d[start : start + length], e[start + delay_i : start + delay_i + length]


def _real_metrics(
    d: np.ndarray,
    methods: dict[str, dict[str, Any]],
    fs: int,
    start: int,
    end: int,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Build only blind-NR metrics and diagnostics for Real Dual-Mic Mode."""
    duration_ms = max((d.size / float(fs)) * 1000.0, 1e-9)
    rows: list[dict[str, Any]] = []
    nr_by_method: dict[str, float] = {}

    for method, res in methods.items():
        e = np.asarray(res["e"], dtype=np.float64).ravel()
        finite = bool(np.all(np.isfinite(e))) and not bool(res.get("diverged", False))
        delay = int(res.get("delay_samples", 0))
        nr_db = float("nan")
        if finite:
            segments = _blind_segments(d, e, start, end, delay)
            if segments is not None:
                d_seg, e_seg = segments
                nr_db = float(compute_blind_nr(d_seg, e_seg))
                nr_by_method[method] = nr_db
        runtime_ms = float(res.get("runtime_ms", 0.0))
        rows.append(
            {
                "Method": method,
                "Blind NR (dB)": round(nr_db, 2) if np.isfinite(nr_db) else float("nan"),
                "Runtime (ms)": round(runtime_ms, 2),
                "RTF": round(runtime_ms / duration_ms, 4),
                "Output finite": finite,
                "Diverged": bool(res.get("diverged", False)),
            }
        )
    return pd.DataFrame(rows), nr_by_method


def _suggest_silence_window(d: np.ndarray, fs: int) -> tuple[float, float]:
    """Suggest the lowest-energy 0.4 s window as the default silence segment."""
    n = d.size
    win = min(n, max(1, int(round(0.4 * fs))))
    if win >= n:
        return 0.0, n / float(fs)
    hop = max(1, win // 2)
    starts = np.arange(0, n - win + 1, hop)
    csum = np.empty(n + 1, dtype=np.float64)
    csum[0] = 0.0
    np.cumsum(d * d, out=csum[1:])
    energies = (csum[starts + win] - csum[starts]) / float(win)
    best = int(starts[int(np.argmin(energies))])
    return best / float(fs), (best + win) / float(fs)


# ---------------------------------------------------------------------------
# Figure builders
# ---------------------------------------------------------------------------


def _clean_for_plot(sig: np.ndarray) -> np.ndarray:
    """Copy a signal for plotting, converting non-finite samples to gaps."""
    arr = np.asarray(sig, dtype=np.float64).ravel().copy()
    arr[~np.isfinite(arr)] = np.nan
    return arr


def _robust_limit(sig: np.ndarray) -> float:
    finite = np.asarray(sig, dtype=np.float64)
    finite = np.abs(finite[np.isfinite(finite)])
    if finite.size == 0:
        return 1.0
    limit = float(np.percentile(finite, 99.5)) * 1.15
    if not np.isfinite(limit) or limit <= 0.0:
        limit = float(np.max(finite)) * 1.15 if finite.size else 1.0
    return max(limit, 1e-6)


def _downsample_envelope(arr: np.ndarray, fs: int, max_bins: int = MAX_DISPLAY_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """Preserve every waveform peak while keeping Matplotlib rendering fast."""
    n = arr.size
    if n <= max_bins:
        return np.arange(n, dtype=np.float64) / float(fs), _clean_for_plot(arr)
    # Min-max envelope per bin preserves exact transient spikes with 2*bins points
    n_bins = max(1, max_bins // 2)
    trim = (n // n_bins) * n_bins
    blocks = _clean_for_plot(arr[:trim]).reshape(n_bins, -1)
    with np.errstate(all="ignore"):
        mins = np.nanmin(blocks, axis=1)
        maxs = np.nanmax(blocks, axis=1)
    y_env = np.empty(2 * n_bins, dtype=np.float64)
    y_env[0::2] = mins
    y_env[1::2] = maxs
    bin_centers = (np.arange(n_bins, dtype=np.float64) + 0.5) * (trim / n_bins) / float(fs)
    t_env = np.repeat(bin_centers, 2)
    return t_env, y_env


def _waveform_figure(
    signals: list[tuple[str, np.ndarray]], fs: int
) -> plt.Figure:
    n = len(signals)
    fig, axes = plt.subplots(n, 1, figsize=(11, max(1.9 * n, 3.8)), sharex=True)
    axes_arr = np.atleast_1d(axes)
    colors = plt.cm.tab10.colors
    # Use a shared amplitude scale anchored to the primary/clean signals so SNR changes are immediately visible
    ref_limits = [_robust_limit(sig) for _, sig in signals[:2]]
    shared_limit = max(1.05, max(ref_limits) if ref_limits else 1.0)
    for i, (ax, (label, sig)) in enumerate(zip(axes_arr, signals)):
        arr = np.asarray(sig, dtype=np.float64).ravel()
        t_disp, y_disp = _downsample_envelope(arr, fs)
        ax.plot(t_disp, y_disp, color=colors[i % len(colors)], linewidth=0.7)
        ax.set_ylim(-shared_limit, shared_limit)
        ax.set_ylabel("Amplitude")
        ax.set_title(label, loc="left", fontsize=10)
        ax.grid(alpha=0.25)
    axes_arr[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    return fig


def _spectrogram_figure(
    signals: list[tuple[str, np.ndarray, bool]], fs: int
) -> plt.Figure:
    fig, axes = plt.subplots(2, 2, figsize=(13, 8), sharex=False)
    axes_flat = axes.ravel()

    spectra: list[tuple[np.ndarray, np.ndarray, np.ndarray] | None] = []
    unavailable_reasons: list[str] = []
    vmax = -np.inf
    for _, sig, is_diverged in signals:
        arr = np.asarray(sig, dtype=np.float64).ravel()
        if is_diverged:
            spectra.append(None)
            unavailable_reasons.append("Spectrogram omitted\n(filter diverged)")
            continue
        if arr.size < N_FFT or not np.all(np.isfinite(arr)):
            spectra.append(None)
            unavailable_reasons.append("Spectrogram unavailable\n(non-finite or short output)")
            continue
        freqs, times, mag_db = _stft_cached(arr, fs)
        spectra.append((freqs, times, mag_db))
        unavailable_reasons.append("")
        vmax = max(vmax, float(np.max(mag_db)))

    if not np.isfinite(vmax):
        vmax = 0.0
    vmin = vmax - 80.0

    image = None
    for ax, (label, _, _), spec, reason in zip(axes_flat, signals, spectra, unavailable_reasons):
        if spec is None:
            ax.text(
                0.5,
                0.5,
                reason,
                ha="center",
                va="center",
                transform=ax.transAxes,
            )
            ax.set_title(label, loc="left", fontsize=10)
            ax.set_xlabel("Time (s)")
            ax.set_ylabel("Frequency (Hz)")
            continue
        freqs, times, mag_db = spec
        image = ax.pcolormesh(
            times,
            freqs,
            mag_db,
            shading="auto",
            cmap="magma",
            vmin=vmin,
            vmax=vmax,
        )
        ax.set_title(label, loc="left", fontsize=10)
        ax.set_xlabel("Time (s)")
        ax.set_ylabel("Frequency (Hz)")
        ax.set_ylim(0.0, fs / 2.0)

    fig.tight_layout(rect=(0.0, 0.0, 0.88, 1.0))
    if image is not None:
        cax = fig.add_axes((0.90, 0.15, 0.02, 0.70))
        fig.colorbar(image, cax=cax, label="Magnitude (dB, shared scale)")
    return fig


def _leakage_figure(demo: dict[str, Any]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(10, 4.2))
    freqs = np.asarray(demo["freqs_hz"], dtype=np.float64)
    max_freq = min(float(demo["fs"]) / 2.0, float(demo["f0"]) + 1800.0)
    mask = freqs <= max_freq
    for name, color in (("rectangular", "tab:blue"), ("hann", "tab:orange"), ("blackman", "tab:green")):
        ax.plot(
            freqs[mask],
            np.asarray(demo["spectra_db"][name], dtype=np.float64)[mask],
            label=f"{name.capitalize()} (peak sidelobe {demo['sidelobe_levels_db'][name]:.1f} dB)",
            color=color,
            linewidth=1.0,
        )
    ax.axvline(float(demo["f0"]), color="black", linestyle="--", linewidth=0.8, label=f"Tone = {demo['f0']:.1f} Hz")
    ax.set_xlim(0.0, max_freq)
    ax.set_ylim(-125.0, 5.0)
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Normalized magnitude (dB re peak)")
    ax.set_title(f"Window leakage: f0={demo['f0']:.1f} Hz, N={demo['N']}, fs={demo['fs']} Hz")
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8, loc="upper right")
    fig.tight_layout()
    return fig


def _classical_response_figure(
    analysis: dict[str, Any], lowcut: float, highcut: float, fs: int
) -> plt.Figure:
    freqs = np.asarray(analysis["freqs"], dtype=np.float64)
    fig, (ax_mag, ax_phase) = plt.subplots(2, 1, figsize=(10, 6.2), sharex=True)
    ax_mag.plot(freqs, analysis["mag_db"], color="tab:blue", label="Magnitude response")
    ax_mag.axvspan(lowcut, highcut, color="tab:green", alpha=0.12, label="Passband")
    ax_mag.set_ylabel("Magnitude (dB)")
    ax_mag.set_title("Butterworth SOS frequency response")
    ax_mag.grid(alpha=0.25)
    ax_mag.legend(loc="lower right")

    ax_phase.plot(freqs, analysis["phase_deg"], color="tab:purple", label="Unwrapped phase")
    ax_phase.axvspan(lowcut, highcut, color="tab:green", alpha=0.12)
    ax_phase.set_xlabel("Frequency (Hz)")
    ax_phase.set_ylabel("Phase (degrees)")
    ax_phase.set_xlim(0.0, fs / 2.0)
    ax_phase.grid(alpha=0.25)
    ax_phase.legend(loc="lower right")
    fig.tight_layout()
    return fig


def _pole_zero_figure(analysis: dict[str, Any]) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(6.0, 6.0))
    theta = np.linspace(0.0, 2.0 * np.pi, 400)
    ax.plot(np.cos(theta), np.sin(theta), linestyle="--", color="gray", linewidth=1.0, label="Unit circle")
    zeros = np.asarray(analysis["zeros"], dtype=np.complex128)
    poles = np.asarray(analysis["poles"], dtype=np.complex128)
    ax.scatter(zeros.real, zeros.imag, marker="o", facecolors="none", edgecolors="tab:blue", s=55, label="Zeros")
    ax.scatter(poles.real, poles.imag, marker="x", color="tab:red", s=60, label="Poles")
    ax.axhline(0.0, color="black", linewidth=0.6)
    ax.axvline(0.0, color="black", linewidth=0.6)
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-1.3, 1.3)
    ax.set_ylim(-1.3, 1.3)
    ax.set_xlabel("Real part")
    ax.set_ylabel("Imaginary part")
    ax.set_title(f"Pole-zero map: max |pole| = {analysis['max_pole_mag']:.5f}")
    ax.grid(alpha=0.25)
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    return fig


def _sim_adaptive_figure(
    v1: np.ndarray,
    h_room: np.ndarray,
    lms: dict[str, Any],
    nlms: dict[str, Any],
    fs: int,
    title: str | None = None,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8))

    # EMSE learning curves (requires the known primary noise v1).
    for name, res, color in (
        ("Standard LMS", lms, "tab:orange"),
        ("NLMS", nlms, "tab:green"),
    ):
        y = np.asarray(res["y"], dtype=np.float64)
        if bool(res.get("diverged", False)) or y.size == 0 or not np.all(np.isfinite(y)):
            continue
        curve = compute_emse_curve_db(v1, y, smooth_win=SMOOTH_WIN)
        win_eff = min(SMOOTH_WIN, min(v1.size, y.size))
        t = (np.arange(curve.size, dtype=np.float64) + (win_eff - 1) / 2.0) / fs
        axes[0].plot(t, curve, label=name, color=color, linewidth=1.2)
    axes[0].set_title("Excess MSE learning curve")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("EMSE (dB)")
    axes[0].grid(alpha=0.25)
    if axes[0].lines:
        axes[0].legend()
    else:
        axes[0].text(0.5, 0.5, "Unavailable\n(no finite output)", ha="center", va="center", transform=axes[0].transAxes)

    # MSD learning curves (requires the known room IR).
    for name, res, color in (
        ("Standard LMS", lms, "tab:orange"),
        ("NLMS", nlms, "tab:green"),
    ):
        w_hist = np.asarray(res["w_history"], dtype=np.float64)
        h_idx = np.asarray(res["history_idx"], dtype=np.float64)
        if (
            bool(res.get("diverged", False))
            or w_hist.ndim != 2
            or w_hist.shape[0] == 0
            or not np.all(np.isfinite(w_hist))
        ):
            continue
        curve = compute_msd_curve_db(w_hist, h_room)
        count = min(curve.size, h_idx.size)
        axes[1].plot(h_idx[:count] / fs, curve[:count], label=name, color=color, linewidth=1.2)
    axes[1].set_title("Normalized weight misalignment")
    axes[1].set_xlabel("Time (s)")
    axes[1].set_ylabel("MSD (dB)")
    axes[1].grid(alpha=0.25)
    if axes[1].lines:
        axes[1].legend()
    else:
        axes[1].text(0.5, 0.5, "Unavailable\n(no finite history)", ha="center", va="center", transform=axes[1].transAxes)

    # Final tap weights against the true room IR, zero-padded to common length.
    h_arr = np.asarray(h_room, dtype=np.float64).ravel()
    lms_w = np.asarray(lms["w_final"], dtype=np.float64).ravel()
    nlms_w = np.asarray(nlms["w_final"], dtype=np.float64).ravel()
    n_taps = max(h_arr.size, lms_w.size, nlms_w.size)
    tap_idx = np.arange(n_taps)

    def _pad_weights(w: np.ndarray) -> np.ndarray:
        out = np.zeros(n_taps, dtype=np.float64)
        out[: w.size] = w
        return out

    ax = axes[2]
    offsets = (("True h_room", _pad_weights(h_arr), -0.22, "black"),)
    if lms_w.size and not bool(lms.get("diverged", False)) and np.all(np.isfinite(lms_w)):
        offsets += (("LMS w_final", _pad_weights(lms_w), 0.0, "tab:orange"),)
    if nlms_w.size and np.all(np.isfinite(nlms_w)):
        offsets += (("NLMS w_final", _pad_weights(nlms_w), 0.22, "tab:green"),)
    for label, values, shift, color in offsets:
        ax.vlines(tap_idx + shift, 0.0, values, color=color, linewidth=1.5)
        ax.plot(tap_idx + shift, values, "o", color=color, markersize=4, label=label)
    ax.axhline(0.0, color="gray", linewidth=0.8)
    ax.set_title("Final tap weights vs true room IR")
    ax.set_xlabel("Tap index")
    ax.set_ylabel("Coefficient value")
    ax.grid(alpha=0.25)
    if offsets:
        ax.legend(fontsize=8)

    if title:
        fig.suptitle(title, fontsize=11)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    else:
        fig.tight_layout()
    return fig


def _real_adaptive_figure(
    lms: dict[str, Any],
    nlms: dict[str, Any],
    blind_nr: dict[str, float],
    fs: int,
    title: str | None = None,
) -> plt.Figure:
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))

    # Weight-norm trajectories are diagnostics only (not MSD: h_room is unknown).
    for name, res, color in (
        ("Standard LMS", lms, "tab:orange"),
        ("NLMS", nlms, "tab:green"),
    ):
        w_hist = np.asarray(res["w_history"], dtype=np.float64)
        h_idx = np.asarray(res["history_idx"], dtype=np.float64)
        if (
            bool(res.get("diverged", False))
            or w_hist.ndim != 2
            or w_hist.shape[0] == 0
            or not np.all(np.isfinite(w_hist))
        ):
            continue
        norms = np.linalg.norm(w_hist, axis=1)
        count = min(norms.size, h_idx.size)
        axes[0].plot(h_idx[:count] / fs, norms[:count], label=name, color=color, linewidth=1.2)
    axes[0].set_title("Weight norm (diagnostic, not MSD)")
    axes[0].set_xlabel("Time (s)")
    axes[0].set_ylabel("||w||$_2$")
    axes[0].grid(alpha=0.25)
    if axes[0].lines:
        axes[0].legend()
    else:
        axes[0].text(0.5, 0.5, "Unavailable\n(no finite history)", ha="center", va="center", transform=axes[0].transAxes)

    lms_w = np.asarray(lms["w_final"], dtype=np.float64).ravel()
    nlms_w = np.asarray(nlms["w_final"], dtype=np.float64).ravel()
    n_taps = max(lms_w.size, nlms_w.size)
    tap_idx = np.arange(n_taps)

    def _pad(w: np.ndarray) -> np.ndarray:
        out = np.zeros(n_taps, dtype=np.float64)
        out[: w.size] = w
        return out

    offsets = []
    if lms_w.size and not bool(lms.get("diverged", False)) and np.all(np.isfinite(lms_w)):
        offsets.append(("LMS w_final", _pad(lms_w), -0.12, "tab:orange"))
    if nlms_w.size and np.all(np.isfinite(nlms_w)):
        offsets.append(("NLMS w_final", _pad(nlms_w), 0.12, "tab:green"))
    for label, values, shift, color in offsets:
        axes[1].vlines(tap_idx + shift, 0.0, values, color=color, linewidth=1.5)
        axes[1].plot(tap_idx + shift, values, "o", color=color, markersize=4, label=label)
    axes[1].axhline(0.0, color="gray", linewidth=0.8)
    axes[1].set_title("Final adaptive weights (no true IR available)")
    axes[1].set_xlabel("Tap index")
    axes[1].set_ylabel("Coefficient value")
    axes[1].grid(alpha=0.25)
    if offsets:
        axes[1].legend(fontsize=8)

    names = list(blind_nr.keys())
    values = [blind_nr[name] for name in names]
    if names:
        colors = ["tab:blue", "tab:orange", "tab:green"][: len(names)]
        axes[2].bar(names, values, color=colors)
        axes[2].axhline(0.0, color="black", linewidth=0.8)
    else:
        axes[2].text(0.5, 0.5, "Unavailable\n(non-finite output)", ha="center", va="center", transform=axes[2].transAxes)
    axes[2].set_title("Blind NR on selected silence window")
    axes[2].set_ylabel("Blind noise reduction (dB)")
    axes[2].tick_params(axis="x", rotation=18)
    axes[2].grid(axis="y", alpha=0.25)

    if title:
        fig.suptitle(title, fontsize=11)
        fig.tight_layout(rect=(0.0, 0.0, 1.0, 0.94))
    else:
        fig.tight_layout()
    return fig


def _figure_png(fig: plt.Figure, dpi: int) -> bytes:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    return buf.getvalue()


@st.cache_data(show_spinner=False)
def _leakage_png_cached(fs: int) -> bytes:
    """Cache the static window leakage plot PNG so slider changes never re-render it."""
    return _figure_png(_leakage_figure(_leakage_cached(fs)), dpi=120)


@st.cache_data(show_spinner=False)
def _classical_plots_png_cached(
    sos: np.ndarray, lowcut: float, highcut: float, fs: int
) -> tuple[bytes, bytes]:
    """Cache Classical Filter Lab plots keyed by SOS + cutoffs so adaptive sliders skip re-rendering."""
    analysis = _analyze_filter_cached(sos, fs)
    resp_png = _figure_png(_classical_response_figure(analysis, lowcut, highcut, fs), dpi=120)
    pz_png = _figure_png(_pole_zero_figure(analysis), dpi=120)
    return resp_png, pz_png


# ---------------------------------------------------------------------------
# Safe audio export helpers (never mutate the original DSP arrays)
# ---------------------------------------------------------------------------


def _playback_copy(sig: np.ndarray) -> np.ndarray:
    """Create a finite, peak-safe copy for audio playback and download."""
    arr = np.asarray(sig, dtype=np.float64).ravel().copy()
    arr[~np.isfinite(arr)] = 0.0
    peak = float(np.max(np.abs(arr))) if arr.size else 0.0
    if peak > 0.95:
        arr *= 0.95 / peak
    return arr


def _wav_bytes(sig: np.ndarray, fs: int) -> bytes:
    buf = io.BytesIO()
    sf.write(buf, _playback_copy(sig), fs, format="WAV", subtype="PCM_16")
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Tab renderers
# ---------------------------------------------------------------------------


def _render_audio_tab(
    signals: list[tuple[str, str, np.ndarray]],
    fs: int,
) -> None:
    st.subheader("Audio players and WAV downloads")
    st.caption(
        "Playback and download files are separate peak-safe copies. Plots and metrics "
        "always use the original, unmodified DSP arrays."
    )
    cols = st.columns(2)
    for i, (label, file_stem, sig) in enumerate(signals):
        with cols[i % 2]:
            wav = _wav_bytes(sig, fs)
            st.markdown(f"**{label}**")
            st.audio(wav, format="audio/wav")
            st.download_button(
                f"Download {label}",
                data=wav,
                file_name=f"{file_stem}.wav",
                mime="audio/wav",
                key=f"audio_download_{file_stem}_{i}",
            )

    st.subheader("Synchronized waveforms")
    fig = _waveform_figure([(label, sig) for label, _, sig in signals], fs)
    st.image(_figure_png(fig, dpi=120), width="stretch")
    st.caption(
        "All panels share the same time and amplitude scale so SNR changes are immediately visible; "
        "non-finite samples appear as gaps."
    )


def _render_stft_tab(
    primary_label: str,
    d: np.ndarray,
    classical_e: np.ndarray,
    lms_e: np.ndarray,
    nlms_e: np.ndarray,
    fs: int,
    *,
    lms_diverged: bool = False,
) -> None:
    st.subheader("STFT spectrograms")
    st.caption(
        f"Periodic Hann window, n_fft={N_FFT}, hop={HOP} ({100 * (1 - HOP / N_FFT):.0f}% overlap). "
        "All valid panels share one dB color scale."
    )
    signals = [
        (primary_label, d, False),
        ("Classical SOS output", classical_e, False),
        ("Standard LMS output", lms_e, bool(lms_diverged)),
        ("NLMS output", nlms_e, False),
    ]
    fig = _spectrogram_figure(signals, fs)
    st.image(_figure_png(fig, dpi=120), width="stretch")

    with st.expander("Window leakage comparison (Rectangular vs Hann vs Blackman)"):
        demo = _leakage_cached(fs)
        st.caption(
            f"Non-integer-cycle tone at {demo['f0']:.1f} Hz, N={demo['N']}, zero-padded "
            f"to a {len(demo['freqs_hz'])}-bin rFFT. Spectra are normalized to each peak."
        )
        st.image(_leakage_png_cached(fs), width="stretch")
        sidelobes = pd.DataFrame(
            [
                {
                    "Window": name.capitalize(),
                    "Peak sidelobe level (dB re peak)": round(float(level), 2),
                }
                for name, level in demo["sidelobe_levels_db"].items()
            ]
        )
        st.dataframe(sidelobes, hide_index=True)


def _render_classical_tab(
    analysis: dict[str, Any],
    order: int,
    sos: np.ndarray,
    lowcut: float,
    highcut: float,
    zero_phase: bool,
    delay_samples: int,
    fs: int,
    design_note: str,
) -> None:
    st.subheader("Classical Butterworth SOS filter lab")
    col_a, col_b, col_c, col_d = st.columns(4)
    col_a.metric("Effective order", f"{order}")
    col_b.metric("SOS sections", f"{sos.shape[0]}")
    col_c.metric("Poles / zeros", f"{analysis['poles'].size} / {analysis['zeros'].size}")
    col_d.metric("Max |pole|", f"{analysis['max_pole_mag']:.6f}")

    if bool(analysis["is_stable"]):
        st.success(
            f"STABLE (max |p| = {analysis['max_pole_mag']:.6f} < 1). "
            f"Design: {design_note}."
        )
    else:
        st.error(f"UNSTABLE (max |p| = {analysis['max_pole_mag']:.6f} >= 1).")

    st.caption(
        f"Passband {lowcut:.0f}-{highcut:.0f} Hz at fs={fs} Hz. Filtering mode: "
        f"{'zero-phase sosfiltfilt' if zero_phase else 'causal sosfilt'}"
        + (f"; passband group delay estimate = {delay_samples} samples for metric alignment." if not zero_phase else ".")
    )

    resp_png, pz_png = _classical_plots_png_cached(sos, lowcut, highcut, fs)
    left, right = st.columns((1.35, 1.0))
    with left:
        st.image(resp_png, width="stretch")
    with right:
        st.image(pz_png, width="stretch")


def _render_simulated_adaptive_tab(
    s: np.ndarray,
    x: np.ndarray,
    v1: np.ndarray,
    h_room: np.ndarray,
    lms: dict[str, Any],
    nlms: dict[str, Any],
    metrics: pd.DataFrame,
    fs: int,
    m_taps: int,
    nlms_mu_norm: float,
    scenario_name: str,
    export_title: str,
) -> None:
    st.subheader("LMS vs NLMS lab (Simulated Benchmark Mode)")
    st.caption(
        "Ground-truth clean speech, primary noise, and room IR are available in this mode, "
        "so SNR, EMSE, MSD, and weight misalignment are reported."
    )

    if bool(lms.get("diverged", False)):
        idx = lms.get("diverge_idx")
        detail = f" at sample {idx} ({idx / fs:.4f} s)" if idx is not None else ""
        st.warning(f"Standard LMS diverged{detail}; its SNR rows are marked NaN and unstable curves are omitted.")

    fig = _sim_adaptive_figure(v1, h_room, lms, nlms, fs)
    st.image(_figure_png(fig, dpi=120), width="stretch")

    st.subheader("Method metrics")
    st.dataframe(metrics, hide_index=True)
    st.caption(
        "SNR is computed against the known clean speech. Steady-state SNR skips the first 0.5 s. "
        "RTF = runtime / signal duration; RTF < 1 means faster than real time. Causal classical "
        "filtering is delay-compensated only for metric evaluation."
    )

    # Lazy 300 DPI export (rendered only on demand, not on every slider rerun)
    col_exp1, col_exp2 = st.columns(2)
    export_key = "adaptive_export_sim_bytes"
    export_sig_key = "adaptive_export_sim_sig"
    if st.session_state.get(export_sig_key) != export_title:
        st.session_state.pop(export_key, None)

    with col_exp1:
        if st.button(
            "Generate & save 300 DPI PNG to figures/",
            key="btn_export_sim_300dpi",
        ):
            export_bytes = _figure_png(
                _sim_adaptive_figure(v1, h_room, lms, nlms, fs, title=export_title),
                dpi=300,
            )
            FIGURES_DIR.mkdir(parents=True, exist_ok=True)
            out_path = FIGURES_DIR / "adaptive_lms_nlms_comparison_300dpi.png"
            out_path.write_bytes(export_bytes)
            st.session_state[export_key] = export_bytes
            st.session_state[export_sig_key] = export_title
            st.success(f"Saved 300 DPI figure to `{out_path.relative_to(APP_DIR)}`.")

    with col_exp2:
        if export_key in st.session_state:
            st.download_button(
                "Download 300 DPI PNG",
                data=st.session_state[export_key],
                file_name="adaptive_lms_nlms_comparison_300dpi.png",
                mime="image/png",
                key="adaptive_export_sim",
            )

    with st.expander("Batch multi-SNR benchmark suite (-5, 0, 5, 10 dB)"):
        st.caption(
            "Runs Classical SOS, Standard LMS, and NLMS across [-5, 0, 5, 10] dB "
            "using Module 4's run_benchmark_suite."
        )
        if st.button("Run batch benchmark suite", key="btn_run_batch_suite"):
            with st.spinner("Running Classical SOS, LMS, and NLMS across [-5, 0, 5, 10] dB..."):
                bench_df = run_benchmark_suite(
                    [
                        {
                            "name": scenario_name,
                            "s": s,
                            "x": x,
                            "v1": v1,
                            "fs": fs,
                            "M": m_taps,
                            "mu_norm": nlms_mu_norm,
                        }
                    ],
                    snr_levels=[-5.0, 0.0, 5.0, 10.0],
                )
            st.dataframe(bench_df, hide_index=True)


def _render_real_adaptive_tab(
    d: np.ndarray,
    lms: dict[str, Any],
    nlms: dict[str, Any],
    metrics: pd.DataFrame,
    blind_nr: dict[str, float],
    fs: int,
    silence_start: int,
    silence_end: int,
    silence_valid: bool,
    export_title: str,
) -> None:
    st.subheader("LMS vs NLMS lab (Real Dual-Mic Mode)")
    st.warning(
        "No clean speech, true noise, or room IR is available for these recordings. "
        "SNR, EMSE, and MSD are therefore not calculated. The table reports only blind "
        "noise reduction on the selected speech-absent window plus runtime diagnostics."
    )

    if bool(lms.get("diverged", False)):
        idx = lms.get("diverge_idx")
        detail = f" at sample {idx} ({idx / fs:.4f} s)" if idx is not None else ""
        st.warning(f"Standard LMS diverged{detail}; its blind NR is marked NaN.")

    if not silence_valid:
        st.error(
            "Selected silence window is invalid (start must be strictly less than end). "
            "Inspect Tab 1 waveforms and adjust the silence window in the sidebar."
        )
    else:
        silence_power = float(np.mean(d[silence_start:silence_end] ** 2))
        if silence_power <= 1e-18:
            st.warning(
                "The selected window has essentially zero primary-signal energy, so blind NR "
                "may not be meaningful. Choose a speech-absent window containing room noise."
            )
        st.caption(
            f"Blind NR window: {silence_start / fs:.3f}-{silence_end / fs:.3f} s "
            f"({silence_end - silence_start} samples). Blind NR = 10*log10(mean(d^2)/mean(e^2)) "
            "on that window, with causal classical delay compensation."
        )

    fig = _real_adaptive_figure(lms, nlms, blind_nr, fs, title=export_title + " (diagnostics)")
    st.image(_figure_png(fig, dpi=120), width="stretch")
    st.caption(
        "Weight norm trajectories are diagnostics only and are not MSD. Without the true "
        "room IR, the right panel can only show adaptive taps, not misalignment."
    )

    st.subheader("Blind noise reduction and diagnostics")
    st.dataframe(metrics, hide_index=True)
    st.caption("RTF = runtime / common signal duration. Positive blind NR means the selected silence window was attenuated.")

    col_exp1, col_exp2 = st.columns(2)
    export_key = "adaptive_export_real_bytes"
    export_sig_key = "adaptive_export_real_sig"
    if st.session_state.get(export_sig_key) != export_title:
        st.session_state.pop(export_key, None)

    with col_exp1:
        if st.button(
            "Generate & save 300 DPI PNG to figures/",
            key="btn_export_real_300dpi",
        ):
            export_bytes = _figure_png(
                _real_adaptive_figure(lms, nlms, blind_nr, fs, title=export_title + " (diagnostics)"),
                dpi=300,
            )
            FIGURES_DIR.mkdir(parents=True, exist_ok=True)
            out_path = FIGURES_DIR / "real_dual_mic_diagnostics_300dpi.png"
            out_path.write_bytes(export_bytes)
            st.session_state[export_key] = export_bytes
            st.session_state[export_sig_key] = export_title
            st.success(f"Saved 300 DPI figure to `{out_path.relative_to(APP_DIR)}`.")

    with col_exp2:
        if export_key in st.session_state:
            st.download_button(
                "Download 300 DPI PNG",
                data=st.session_state[export_key],
                file_name="real_dual_mic_diagnostics_300dpi.png",
                mime="image/png",
                key="adaptive_export_real",
            )


# ---------------------------------------------------------------------------
# Main Streamlit application
# ---------------------------------------------------------------------------


def main() -> None:
    """Render and run the Adaptive Noise Cancellation DSP Studio."""
    st.set_page_config(
        page_title="DSP Studio - Adaptive Noise Cancellation",
        layout="wide",
    )
    st.title("Adaptive Noise Cancellation Studio (LMS / NLMS vs. Classical IIR)")
    st.caption(
        "Simulated benchmark comparison and real dual-microphone cancellation at fs = 16000 Hz. "
        "All DSP calls use Modules 1-4 through their public APIs."
    )

    # ------------------------------------------------------------------
    # Sidebar: inputs, scenario synthesis, and method controls
    # ------------------------------------------------------------------
    with st.sidebar:
        st.header("Configuration")
        mode = st.radio("Operating Mode", options=[SIMULATED_MODE, REAL_MODE], index=0, key="mode")
        simulated = mode == SIMULATED_MODE

        clean = noise = primary = reference = None
        clean_label = noise_label = primary_label = reference_label = ""
        scenario_name = NOISE_OPTIONS[0]
        target_snr_db = 0.0
        crosstalk_pct = 0
        room_preset = "medium"
        surge_gain = 6.0

        if simulated:
            st.subheader("Simulated Audio Sources")
            scenario_name = st.selectbox("Noise Scenario", options=NOISE_OPTIONS, key="noise_scenario")
            with st.expander("Optional uploads (clean.wav + noise.wav)"):
                clean_upload = st.file_uploader(
                    "Clean speech WAV (optional)", type=["wav"], key="clean_upload"
                )
                noise_upload = st.file_uploader(
                    "Noise reference WAV (optional)", type=["wav"], key="noise_upload"
                )
                st.caption(
                    "Uploads override only the corresponding bundled file. Each is converted "
                    "to mono float64, resampled to 16 kHz, and peak-normalized by Module 1."
                )

            try:
                clean, clean_label, noise, noise_label = _load_simulated_sources(
                    scenario_name, clean_upload, noise_upload
                )
            except Exception as exc:
                st.error(f"Could not load simulated audio: {exc}")
                return

            st.caption(f"Clean: {clean_label}")
            st.caption(f"Noise: {noise_label}")

            st.subheader("Noise & Acoustic Path")
            target_snr_db = st.slider(
                "Input SNR (dB)", min_value=-5.0, max_value=15.0, value=0.0, step=1.0, key="snr"
            )
            crosstalk_pct = st.slider(
                "Crosstalk (%)", min_value=0, max_value=30, value=0, step=1, key="crosstalk"
            )
            room_preset = st.selectbox(
                "Room IR Preset", options=["short", "medium", "echo"], index=1, key="room"
            )
            surge_enabled = scenario_name == NOISE_SURGE
            if surge_enabled:
                surge_gain = st.slider(
                    "Surge gain (x)", min_value=2.0, max_value=10.0, value=6.0, step=0.5, key="surge_gain"
                )
                st.caption(
                    "The surge is applied to the reference noise BEFORE scenario synthesis "
                    f"over {SURGE_START_FRACTION * 100:.0f}%-{SURGE_END_FRACTION * 100:.0f}% "
                    "of the clipped duration. Both x and v1 then contain the same surge, and "
                    "the target overall SNR remains exact."
                )

            try:
                h_room = get_room_ir(room_preset)
                built = _build_scenario_cached(
                    clean,
                    noise,
                    h_room,
                    target_snr_db=float(target_snr_db),
                    crosstalk_ratio=float(crosstalk_pct) / 100.0,
                    surge_enabled=surge_enabled,
                    surge_gain=float(surge_gain),
                    fs=FS,
                )
            except Exception as exc:
                st.error(f"Could not synthesize the ANC scenario: {exc}")
                return

            scenario = built["scenario"]
            s = scenario["s"]
            d = scenario["d"]
            x = scenario["x"]
            v1 = scenario["v1"]
            h_room = scenario["h_room"]
            surge_meta = built
            sil_start_i = 0
            sil_end_i = d.size
            silence_valid = True
        else:
            st.subheader("Real Dual-Microphone Uploads")
            primary_upload = st.file_uploader(
                "Primary microphone WAV (speech + noise)", type=["wav"], key="primary_upload"
            )
            reference_upload = st.file_uploader(
                "Reference microphone WAV (noise reference)", type=["wav"], key="reference_upload"
            )
            st.caption(
                "Uploads are converted to mono float64, resampled to 16 kHz, and peak-normalized "
                "by Module 1. No clean speech, true noise, or room IR is assumed."
            )
            if primary_upload is None or reference_upload is None:
                st.info("Upload both primary and reference WAV files to run Real Dual-Mic Mode.")
                return

            primary_label = f"Uploaded primary: {primary_upload.name}"
            reference_label = f"Uploaded reference: {reference_upload.name}"
            try:
                primary, fs_p = _load_uploaded_audio(primary_upload.getvalue())
                reference, fs_r = _load_uploaded_audio(reference_upload.getvalue())
                primary = _validate_loaded(primary, fs_p, "Primary microphone")
                reference = _validate_loaded(reference, fs_r, "Reference microphone")
            except Exception as exc:
                st.error(f"Could not load dual-microphone audio: {exc}")
                return

            n_common = min(primary.size, reference.size)
            d = primary[:n_common]
            x = reference[:n_common]
            s = None
            v1 = None
            h_room = None
            surge_meta = None

            fingerprint = hashlib.sha1(
                primary_upload.getvalue() + b"|" + reference_upload.getvalue()
            ).hexdigest()[:10]
            auto_start, auto_end = _suggest_silence_window(d, FS)
            duration = n_common / float(FS)
            with st.expander("Blind NR speech-absent window", expanded=True):
                st.caption(
                    "Blind NR is valid only where the primary microphone contains noise but no "
                    "speech. The default is the lowest-energy 0.4 s window; adjust it for your recording."
                )
                start_key = f"silence_start_{fingerprint}_{n_common}"
                end_key = f"silence_end_{fingerprint}_{n_common}"
                sil_start = st.number_input(
                    "Silence start (s)",
                    min_value=0.0,
                    max_value=max(0.0, duration - 1.0 / FS),
                    value=float(auto_start),
                    step=0.05,
                    format="%.3f",
                    key=start_key,
                )
                sil_end = st.number_input(
                    "Silence end (s)",
                    min_value=1.0 / FS,
                    max_value=duration,
                    value=float(auto_end),
                    step=0.05,
                    format="%.3f",
                    key=end_key,
                )
            sil_start_i = int(round(float(sil_start) * FS))
            sil_end_i = int(round(float(sil_end) * FS))
            silence_valid = 0 <= sil_start_i < sil_end_i <= n_common
            if not silence_valid:
                st.warning(
                    "Blind NR silence window requires 0 <= start < end <= duration. "
                    "Waveforms remain available so you can pick a valid segment."
                )

        # Common sidebar controls for both modes.
        st.subheader("Classical Butterworth SOS Filter")
        auto_order = st.checkbox("Auto Order (buttord)", value=False, key="auto_order")
        manual_order = st.slider(
            "Manual Filter Order", min_value=1, max_value=8, value=4, disabled=auto_order, key="manual_order"
        )
        lowcut = st.slider(
            "Low cutoff (Hz)", min_value=100.0, max_value=600.0, value=300.0, step=50.0, key="lowcut"
        )
        highcut = st.slider(
            "High cutoff (Hz)", min_value=1500.0, max_value=5000.0, value=3400.0, step=100.0, key="highcut"
        )
        phase_mode = st.radio(
            "Filtering Mode",
            options=["Zero-Phase (sosfiltfilt)", "Causal (sosfilt)"],
            key="phase_mode",
        )
        zero_phase = phase_mode.startswith("Zero-Phase")

        try:
            eff_order, sos, ws_low, ws_high, design_note = _design_filter_cached(
                bool(auto_order), int(manual_order), float(lowcut), float(highcut), FS
            )
        except Exception as exc:
            st.error(f"Could not design the classical filter: {exc}")
            return

        st.subheader("Adaptive Filters (LMS / NLMS)")
        m_taps = st.slider(
            "Filter Length M", min_value=4, max_value=128, value=32, step=4, key="m_taps"
        )
        bounds = _bounds_cached(x, int(m_taps))
        p_x = float(bounds["P_x"])
        mu_max_trace = float(bounds["mu_max_trace"])
        mu_max_eig = float(bounds["mu_max_eig"])
        recommended_mu = float(bounds["recommended_mu"])

        if p_x <= 0.0:
            st.warning("The reference signal has zero energy. Adaptive filters cannot cancel noise.")
        else:
            st.caption(
                f"Reference power P_x = {p_x:.4e}; trace bound = {mu_max_trace:.4e}; "
                f"eigenvalue bound = {mu_max_eig:.4e}; recommended = {recommended_mu:.4e}."
            )

        use_recommended_mu = st.checkbox(
            "Auto-set LMS mu (0.1 × trace bound)",
            value=True,
            key="use_recommended_mu",
        )
        if use_recommended_mu and p_x > 0.0:
            lms_mu = float(recommended_mu)
            st.caption(f"Active LMS mu = `{lms_mu:.6e}`")
        else:
            default_manual_mu = float(min(max(recommended_mu, 1e-6), 1.0)) if p_x > 0.0 else 0.01
            lms_mu = float(
                st.number_input(
                    "LMS Step Size (mu)",
                    min_value=1e-7,
                    max_value=5.0,
                    value=default_manual_mu,
                    step=1e-4,
                    format="%.6f",
                    key="lms_mu",
                )
            )

        if p_x <= 0.0:
            st.info("LMS safety indicator: inactive (silent reference).")
        elif lms_mu < mu_max_trace:
            st.success(
                f"LMS safety: inside conservative trace bound (mu < {mu_max_trace:.4e})."
            )
        elif lms_mu < mu_max_eig:
            st.warning(
                f"LMS safety: above trace bound {mu_max_trace:.4e} but below the eigenvalue "
                f"bound {mu_max_eig:.4e}; may converge with little margin."
            )
        else:
            st.error(
                f"LMS safety: outside stability bound (mu >= {mu_max_eig:.4e}). "
                "Divergence is expected; the divergence guard will stop the run safely."
            )

        nlms_mu_norm = st.slider(
            "NLMS Step Size (mu_norm)", min_value=0.05, max_value=1.8, value=0.15, step=0.05, key="nlms_mu"
        )
        nlms_leakage = st.slider(
            "NLMS Leakage (gamma)", min_value=0.0, max_value=0.01, value=0.0, step=0.0005, format="%.4f", key="nlms_leakage"
        )

    # ------------------------------------------------------------------
    # Execute the three methods through the cached Module 1-4 wrappers
    # ------------------------------------------------------------------
    try:
        analysis = _analyze_filter_cached(sos, FS)
        classical_res = _run_classical_cached(d, sos, zero_phase=zero_phase)
        if zero_phase:
            delay_exact = 0.0
            delay_samples = 0
        else:
            delay_exact = _group_delay_cached(
                analysis["freqs"], analysis["phase_deg"], float(lowcut), float(highcut), FS
            )
            delay_samples = int(round(delay_exact))
            delay_samples = max(0, min(delay_samples, max(0, d.size - 2)))
        classical_res["delay_samples"] = delay_samples

        lms_res = _run_lms_cached(d, x, int(m_taps), lms_mu)
        nlms_res = _run_nlms_cached(d, x, int(m_taps), float(nlms_mu_norm), float(nlms_leakage))
    except Exception as exc:
        st.error(f"A DSP run failed: {exc}")
        return

    methods = _method_results(classical_res, lms_res, nlms_res)

    # ------------------------------------------------------------------
    # Metrics: ground-truth only in simulated mode
    # ------------------------------------------------------------------
    metrics: pd.DataFrame
    blind_nr: dict[str, float] = {}
    achieved_snr = None
    if simulated:
        try:
            metrics = _simulated_metrics(s, d, v1, methods, FS)
            achieved_snr = compute_snr(s, d)
        except Exception as exc:
            st.error(f"Could not compute simulated metrics: {exc}")
            return
    else:
        try:
            if silence_valid:
                metrics, blind_nr = _real_metrics(d, methods, FS, sil_start_i, sil_end_i)
            else:
                metrics, blind_nr = _real_metrics(d, methods, FS, 0, 0)
        except Exception as exc:
            st.error(f"Could not compute real-mode diagnostics: {exc}")
            return

    # ------------------------------------------------------------------
    # Reproducibility: display effective parameters used by this run
    # ------------------------------------------------------------------
    n_run = d.size
    duration_s = n_run / float(FS)
    classical_desc = (
        f"{'Auto buttord' if auto_order else 'Manual'}; effective order {eff_order}; "
        f"{sos.shape[0]} SOS sections; band {lowcut:.0f}-{highcut:.0f} Hz; "
        f"{'zero-phase (sosfiltfilt)' if zero_phase else 'causal (sosfilt)'}"
    )
    if not zero_phase:
        classical_desc += f"; metric delay compensation {delay_samples} samples ({delay_exact:.2f})"
    adaptive_desc = (
        f"M={int(m_taps)}; LMS mu={lms_mu:.6g} (trace bound {mu_max_trace:.4e}, "
        f"eigen bound {mu_max_eig:.4e}); NLMS mu_norm={float(nlms_mu_norm):.3f}, "
        f"eps=1e-6, leakage={float(nlms_leakage):.4f}"
    )

    param_rows: list[dict[str, str]] = [
        {"Parameter": "Mode", "Value": mode},
        {"Parameter": "Sampling rate", "Value": f"{FS} Hz"},
        {"Parameter": "Run length", "Value": f"{n_run} samples ({duration_s:.3f} s)"},
    ]
    if simulated:
        surge_desc = "off"
        if surge_meta and surge_meta.get("surge_enabled"):
            surge_desc = (
                f"ON: gain {surge_meta['surge_gain']:.2f}x, "
                f"{surge_meta['surge_t_start']:.3f}-{surge_meta['surge_t_end']:.3f} s, "
                "applied to reference noise BEFORE build_anc_scenario"
            )
        param_rows.extend(
            [
                {"Parameter": "Clean source", "Value": clean_label},
                {"Parameter": "Noise source", "Value": noise_label},
                {"Parameter": "Noise scenario", "Value": scenario_name},
                {"Parameter": "Target input SNR", "Value": f"{float(target_snr_db):.2f} dB (achieved {achieved_snr:.2f} dB)"},
                {"Parameter": "Crosstalk", "Value": f"{crosstalk_pct}% (ratio {crosstalk_pct / 100.0:.2f})"},
                {"Parameter": "Room IR", "Value": f"{room_preset} ({np.asarray(h_room).size} taps)"},
                {"Parameter": "Power surge", "Value": surge_desc},
            ]
        )
    else:
        param_rows.extend(
            [
                {"Parameter": "Primary source", "Value": primary_label},
                {"Parameter": "Reference source", "Value": reference_label},
                {"Parameter": "Length handling", "Value": "Truncated to common minimum length before DSP"},
                {
                    "Parameter": "Blind NR silence window",
                    "Value": f"{sil_start_i / FS:.3f}-{sil_end_i / FS:.3f} s ({sil_start_i}-{sil_end_i} samples)",
                },
                {"Parameter": "Ground-truth metrics (SNR/EMSE/MSD)", "Value": "Not calculated (clean/noise/IR unavailable)"},
            ]
        )
    param_rows.extend(
        [
            {"Parameter": "Classical filter", "Value": classical_desc},
            {"Parameter": "Classical design note", "Value": design_note},
            {"Parameter": "Adaptive filter", "Value": adaptive_desc},
        ]
    )
    if simulated:
        param_rows.append(
            {"Parameter": "History stride / EMSE window", "Value": f"{RECORD_STRIDE} samples / {SMOOTH_WIN} samples"}
        )
    else:
        param_rows.append({"Parameter": "History stride", "Value": f"{RECORD_STRIDE} samples"})
    if simulated and auto_order:
        param_rows.append(
            {"Parameter": "Buttord stopband edges", "Value": f"{ws_low:.0f}-{ws_high:.0f} Hz (gpass=3 dB, gstop=30 dB)"}
        )

    with st.expander("Effective run parameters (reproducibility)", expanded=True):
        st.dataframe(pd.DataFrame(param_rows), hide_index=True)

    if bool(lms_res.get("diverged", False)):
        idx = lms_res.get("diverge_idx")
        where = f" at sample {idx} ({idx / FS:.4f} s)" if idx is not None else ""
        st.error(f"Standard LMS diverged{where}. The divergence guard stopped its update loop safely.")
    elif p_x <= 0.0:
        st.info("Reference signal energy is zero, so neither adaptive filter can estimate or cancel noise.")

    if not zero_phase and delay_samples > 0:
        st.caption(
            f"Causal classical filtering group delay was estimated from the passband phase as "
            f"{delay_exact:.2f} samples ({delay_samples} samples used for metric alignment only)."
        )

    # ------------------------------------------------------------------
    # Tabs
    # ------------------------------------------------------------------
    tab_audio, tab_stft, tab_classical, tab_adaptive = st.tabs(
        [
            "Audio & Waveforms",
            "STFT Spectrograms",
            "Classical Filter Lab",
            "LMS vs NLMS Lab",
        ]
    )

    export_title = (
        f"{mode} | {scenario_name} | {duration_s:.2f}s | SNR {float(target_snr_db):.0f} dB | "
        f"XT {crosstalk_pct}% | IR {room_preset} | surge {surge_gain:.1f}x | "
        f"ord {eff_order} ({lowcut:.0f}-{highcut:.0f}Hz, {'ZP' if zero_phase else 'C'}) | "
        f"M={int(m_taps)} | mu={lms_mu:.4g} | nlms={float(nlms_mu_norm):.2f} | g={float(nlms_leakage):.4f}"
        if simulated
        else (
            f"Real Dual-Mic | {duration_s:.2f}s | ord {eff_order} ({lowcut:.0f}-{highcut:.0f}Hz) | "
            f"M={int(m_taps)} | mu={lms_mu:.4g} | nlms={float(nlms_mu_norm):.2f} | "
            f"g={float(nlms_leakage):.4f} | win {sil_start_i}-{sil_end_i}"
        )
    )

    with tab_audio:
        if simulated:
            audio_signals = [
                ("Clean speech (s)", "clean_speech", s),
                ("Noisy primary (d)", "noisy_primary", d),
                ("Classical SOS output", "classical_output", classical_res["e"]),
                ("Standard LMS output", "lms_output", lms_res["e"]),
                ("NLMS output", "nlms_output", nlms_res["e"]),
            ]
        else:
            audio_signals = [
                ("Primary microphone (d)", "primary_microphone", d),
                ("Classical SOS output", "classical_output", classical_res["e"]),
                ("Standard LMS output", "lms_output", lms_res["e"]),
                ("NLMS output", "nlms_output", nlms_res["e"]),
            ]
        _render_audio_tab(audio_signals, FS)

    with tab_stft:
        _render_stft_tab(
            "Noisy primary (d)" if simulated else "Primary microphone (d)",
            d,
            classical_res["e"],
            lms_res["e"],
            nlms_res["e"],
            FS,
            lms_diverged=bool(lms_res.get("diverged", False)),
        )

    with tab_classical:
        _render_classical_tab(
            analysis,
            eff_order,
            sos,
            float(lowcut),
            float(highcut),
            zero_phase,
            delay_samples,
            FS,
            design_note,
        )

    with tab_adaptive:
        if simulated:
            _render_simulated_adaptive_tab(
                s,
                x,
                v1,
                h_room,
                lms_res,
                nlms_res,
                metrics,
                FS,
                int(m_taps),
                float(nlms_mu_norm),
                scenario_name,
                export_title,
            )
        else:
            _render_real_adaptive_tab(
                d,
                lms_res,
                nlms_res,
                metrics,
                blind_nr,
                FS,
                sil_start_i,
                sil_end_i,
                silence_valid,
                export_title,
            )


if __name__ == "__main__":
    main()
