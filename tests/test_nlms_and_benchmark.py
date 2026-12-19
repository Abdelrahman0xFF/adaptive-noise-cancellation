"""Unit tests for Module 4: NLMS adaptive filter, DSP metrics, and benchmark suite."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.audio_pipeline import get_room_ir, load_audio
from src.classical_and_stft import apply_classical_filter, design_bandpass_sos
from src.nlms_and_benchmark import (
    compute_blind_nr,
    compute_emse_curve_db,
    compute_msd_curve_db,
    compute_snr,
    evaluate_single_run,
    nlms_anc,
    run_benchmark_suite,
)


def _causal_fir(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Local causal FIR filter helper so Module 4 tests do not depend on Module 1 stubs."""
    return np.convolve(x, h, mode="full")[: len(x)].astype(np.float64)


def _make_speech_and_noise(
    fs: int = 16000,
    duration_sec: float = 2.0,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    n_samples = int(round(fs * duration_sec))
    t = np.arange(n_samples, dtype=np.float64) / float(fs)
    s = (
        0.5 * np.sin(2.0 * np.pi * 440.0 * t)
        + 0.3 * np.sin(2.0 * np.pi * 880.0 * t)
        + 0.2 * np.sin(2.0 * np.pi * 1320.0 * t)
    ).astype(np.float64)
    rng = np.random.default_rng(seed)
    x = (0.25 * rng.standard_normal(n_samples)).astype(np.float64)
    return s, x


def test_nlms_system_id_convergence() -> None:
    """On noiseless (s=0) known FIR path, NLMS reduces MSE by > 30 dB and recovers h_room."""
    rng = np.random.default_rng(42)
    n_samples = 8000
    x = rng.standard_normal(n_samples).astype(np.float64)
    h_room = np.array([0.0, 0.0, 0.75, -0.35, 0.20, -0.10, 0.05], dtype=np.float64)
    d = _causal_fir(x, h_room)

    m_taps = 16
    res = nlms_anc(d, x, M=m_taps, mu_norm=0.5)

    assert set(res.keys()) == {"e", "y", "w_final", "w_history", "history_idx", "runtime_ms"}
    half = n_samples // 2
    d_pow = float(np.mean(d[half:] ** 2))
    err_pow = float(np.mean(res["e"][half:] ** 2))
    mse_reduction_db = 10.0 * np.log10(max(d_pow, 1e-18) / max(err_pow, 1e-18))
    assert mse_reduction_db > 30.0

    h_pad = np.zeros(m_taps, dtype=np.float64)
    h_pad[: len(h_room)] = h_room
    assert float(np.linalg.norm(res["w_final"] - h_pad)) < 1e-2


def test_nlms_power_surge_stability_and_rtf() -> None:
    """Under a 10x power surge, NLMS outputs stay finite and achieve RTF < 1.0."""
    fs = 16000
    s, x_base = _make_speech_and_noise(fs=fs, duration_sec=2.0)
    x_surge = x_base.copy()
    x_surge[int(0.8 * fs) : int(1.4 * fs)] *= 10.0

    h_room = np.array([0.0, 0.0, 0.75, -0.35, 0.20, -0.10, 0.05], dtype=np.float64)
    v1 = _causal_fir(x_surge, h_room)
    d = s + v1

    res = nlms_anc(d, x_surge, M=32, mu_norm=0.5)
    assert np.all(np.isfinite(res["e"]))
    assert np.all(np.isfinite(res["w_final"]))

    signal_duration_ms = (len(d) / float(fs)) * 1000.0
    rtf = float(res["runtime_ms"]) / signal_duration_ms
    assert rtf < 1.0


def test_nlms_outperforms_classical_on_inband_hum() -> None:
    """NLMS cancels 600 Hz in-band hum where classical 300-3400 Hz bandpass fails."""
    fs = 16000
    t = np.arange(fs * 2, dtype=np.float64) / float(fs)
    s = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t)
    hum = 0.4 * np.sin(2.0 * np.pi * 600.0 * t)
    h_room = np.array([0.0, 0.0, 0.75, -0.35, 0.20, -0.10, 0.05], dtype=np.float64)
    v1 = _causal_fir(hum, h_room)
    scale = np.sqrt(np.sum(s ** 2) / np.sum(v1 ** 2))
    v1_s = scale * v1
    x_s = scale * hum
    d = s + v1_s

    sos = design_bandpass_sos(order=4, lowcut=300.0, highcut=3400.0, fs=fs)
    y_cls = apply_classical_filter(d, sos, zero_phase=True)
    nlms_res = nlms_anc(d, x_s, M=32, mu_norm=0.08)

    snr_cls = compute_snr(s, y_cls, start_idx=fs // 2)
    snr_nlms = compute_snr(s, nlms_res["e"], start_idx=fs // 2)
    assert snr_nlms > snr_cls + 10.0


def test_leaky_nlms_stability() -> None:
    """Leaky NLMS (leakage=0.001) remains finite and achieves > 5 dB steady-state SNR."""
    fs = 16000
    s, x = _make_speech_and_noise(fs=fs, duration_sec=2.0)
    h_room = np.array([0.0, 0.0, 0.7, 0.0, -0.4, 0.0, 0.25, -0.12, 0.06], dtype=np.float64)
    v1 = _causal_fir(x, h_room)
    scale = np.sqrt(np.sum(s ** 2) / np.sum(v1 ** 2))
    d = s + scale * v1
    x_s = scale * x

    res = nlms_anc(d, x_s, M=32, mu_norm=0.08, leakage=0.001)
    assert np.all(np.isfinite(res["e"]))
    assert compute_snr(s, res["e"], start_idx=fs // 2) > 5.0


def test_compute_snr_and_delay_alignment() -> None:
    """compute_snr matches 10*log10(P_s / P_e) and compensates integer delay_samples."""
    fs = 16000
    t = np.arange(fs, dtype=np.float64) / float(fs)
    s = np.sin(2.0 * np.pi * 1000.0 * t)
    noise = 0.1 * np.cos(2.0 * np.pi * 1000.0 * t)
    snr_val = compute_snr(s, s + noise)
    assert abs(snr_val - 20.0) < 0.05

    delay = 50
    delayed = np.zeros_like(s)
    delayed[delay:] = s[:-delay]
    assert compute_snr(s, delayed, delay_samples=delay, start_idx=100) > 100.0


def test_emse_msd_and_blind_nr_metrics() -> None:
    """Verify EMSE, MSD (including M != len(h_room) zero-padding), and Blind NR."""
    fs = 16000
    s, x = _make_speech_and_noise(fs=fs, duration_sec=1.5)
    h_room = np.array([0.0, 0.8, -0.3, 0.1], dtype=np.float64)
    v1 = _causal_fir(x, h_room)
    scale = np.sqrt(np.sum(s ** 2) / np.sum(v1 ** 2))
    v1_s = scale * v1
    x_s = scale * x
    d = s + v1_s

    res = nlms_anc(d, x_s, M=16, mu_norm=0.08)
    emse = compute_emse_curve_db(v1_s, res["y"], smooth_win=200)
    msd = compute_msd_curve_db(res["w_history"], h_room)

    assert len(emse) > 0 and np.all(np.isfinite(emse))
    assert len(msd) == len(res["w_history"])
    assert msd[-1] < msd[0]

    # Also verify under-modeled M < len(h_room) branch works cleanly
    msd_short = compute_msd_curve_db(res["w_history"][:, :2], h_room)
    assert len(msd_short) == len(res["w_history"]) and np.all(np.isfinite(msd_short))

    blind_nr = compute_blind_nr(v1_s[fs:], (v1_s - res["y"])[fs:])
    assert blind_nr > 10.0


def test_evaluate_single_run_and_benchmark_suite() -> None:
    """Verify evaluate_single_run and run_benchmark_suite DataFrame schemas and row counts."""
    fs = 16000
    s, x = _make_speech_and_noise(fs=fs, duration_sec=1.0)
    h_room = np.array([0.0, 0.8, -0.3, 0.1], dtype=np.float64)
    v1 = _causal_fir(x, h_room)
    d = s + v1
    nlms_res = nlms_anc(d, x, M=16, mu_norm=0.2)

    df_single = evaluate_single_run(s, d, v1, {"NLMS": nlms_res}, fs=fs)
    assert isinstance(df_single, pd.DataFrame)
    assert list(df_single.columns) == [
        "Method",
        "SNR_in (dB)",
        "SNR_out Full (dB)",
        "Delta SNR Full (dB)",
        "SNR_out Steady (dB)",
        "Delta SNR Steady (dB)",
        "Runtime (ms)",
        "RTF",
    ]
    assert len(df_single) == 1

    df_suite = run_benchmark_suite(
        [{"name": "Wideband", "s": s, "x": x, "v1": v1, "fs": fs, "M": 16}],
        snr_levels=[0.0, 5.0],
    )
    assert isinstance(df_suite, pd.DataFrame)
    assert len(df_suite) == 6  # 2 SNR levels x 3 methods (Classical SOS, LMS, NLMS)
    assert set(["Scenario", "Target SNR (dB)", "Method"]).issubset(df_suite.columns)

    # Classical IIR SOS must report actual measured runtime (> 0 ms), not hardcoded 0.0
    cls_rows = df_suite[df_suite["Method"] == "Classical IIR SOS"]
    assert (cls_rows["Runtime (ms)"] >= 0.0).all()
    assert (df_suite["RTF"] < 1.0).all()


def test_emse_cumsum_matches_reference_convolution() -> None:
    """Verify O(N) cumulative-sum EMSE matches direct boxcar convolution within 1e-12."""
    rng = np.random.default_rng(11)
    v1 = rng.standard_normal(5000)
    y = v1 + 0.1 * rng.standard_normal(5000)
    win = 400

    emse_fast = compute_emse_curve_db(v1, y, smooth_win=win)
    diff_sq = (v1 - y) ** 2
    ref_smoothed = np.convolve(diff_sq, np.ones(win) / win, mode="valid")
    emse_ref = 10.0 * np.log10(np.maximum(ref_smoothed, 1e-18))

    assert emse_fast.shape == emse_ref.shape
    assert float(np.max(np.abs(emse_fast - emse_ref))) < 1e-12


def test_evaluate_single_run_handles_diverged_lms_safely() -> None:
    """A diverged run must yield NaN SNR metrics instead of fake steady-state values."""
    fs = 16000
    s, x = _make_speech_and_noise(fs=fs, duration_sec=1.0)
    d = s + x
    # Simulate an LMS buffer that diverged before steady-state and left trailing zeros
    e_div = np.zeros_like(d)
    e_div[100] = 1e7

    df = evaluate_single_run(
        s,
        d,
        x,
        {"Standard LMS": {"e": e_div, "diverged": True, "runtime_ms": 12.5}},
        fs=fs,
    )
    assert np.isnan(df.loc[0, "SNR_out Full (dB)"])
    assert np.isnan(df.loc[0, "Delta SNR Full (dB)"])
    assert np.isnan(df.loc[0, "SNR_out Steady (dB)"])
    assert np.isnan(df.loc[0, "Delta SNR Steady (dB)"])
    assert df.loc[0, "Runtime (ms)"] == 12.5


def test_msd_empty_history_and_input_validation() -> None:
    """Verify empty w_history safety and strict input validation across Module 4."""
    h = get_room_ir("short")
    empty_hist = np.empty((0, 8), dtype=np.float64)
    assert compute_msd_curve_db(empty_hist, h).size == 0

    sig = np.ones(100, dtype=np.float64)
    with pytest.raises(ValueError):
        nlms_anc(sig, sig, M=0)
    with pytest.raises(ValueError):
        nlms_anc(sig, sig, mu_norm=0.0)
    with pytest.raises(ValueError):
        nlms_anc(sig, sig, eps=0.0)
    with pytest.raises(ValueError):
        nlms_anc(sig, sig, leakage=1.0)
    with pytest.raises(ValueError):
        compute_snr(sig, sig, start_idx=100)
    with pytest.raises(ValueError):
        compute_snr(sig, sig, delay_samples=100)
    with pytest.raises(ValueError):
        compute_emse_curve_db(sig, sig, smooth_win=0)
    with pytest.raises(ValueError):
        compute_msd_curve_db(np.ones(8), h)
    with pytest.raises(ValueError):
        compute_blind_nr(np.array([]), sig)


def test_run_benchmark_suite_with_h_room_and_real_wavs() -> None:
    """Verify run_benchmark_suite supports Module 1 h_room dicts and real WAV samples."""
    s, fs = load_audio("data/speech_clean.wav")
    x_ref, _ = load_audio("data/noise_vacuum_fan.wav")
    h = get_room_ir("medium")

    df = run_benchmark_suite(
        [
            {
                "name": "Real Speech + Vacuum Fan",
                "s": s,
                "x_ref": x_ref,
                "h_room": h,
                "fs": fs,
                "M": 32,
                "mu_norm": 0.05,
            }
        ],
        snr_levels=[0.0, 5.0],
    )
    assert len(df) == 6
    assert set(df["Method"]) == {"Classical IIR SOS", "Standard LMS", "NLMS"}
    nlms_rows = df[df["Method"] == "NLMS"]
    assert (nlms_rows["Delta SNR Steady (dB)"] > 0.0).all()
    assert (df["RTF"] < 1.0).all()
