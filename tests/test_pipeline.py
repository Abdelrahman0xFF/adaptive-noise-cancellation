"""Automated end-to-end pytest verification suite for the DSP ANC pipeline.

Verifies the 4 core acceptance requirements defined in PLAN.md:
    1. test_convolve_scratch_accuracy
    2. test_classical_sos_stability
    3. test_adaptive_system_id_convergence
    4. test_nlms_power_surge_and_rtf
"""

from __future__ import annotations

import numpy as np

from src.audio_pipeline import (
    apply_power_surge,
    build_anc_scenario,
    convolve_scratch,
    get_room_ir,
    load_audio,
)
from src.classical_and_stft import analyze_filter, design_bandpass_sos
from src.lms_engine import compute_lms_bounds, lms_anc
from src.nlms_and_benchmark import nlms_anc

FS = 16000


def test_convolve_scratch_accuracy() -> None:
    """Assert max |y_scratch - y_np| < 1e-12 across all room IR presets."""
    rng = np.random.default_rng(42)
    x = rng.standard_normal(16000).astype(np.float64)

    for preset in ("short", "medium", "echo"):
        h = get_room_ir(preset)
        y_scratch = convolve_scratch(x, h)
        y_np = np.convolve(x, h, mode="full")[: len(x)]
        assert y_scratch.dtype == np.float64
        assert y_scratch.shape == x.shape
        assert float(np.max(np.abs(y_scratch - y_np))) < 1e-12


def test_classical_sos_stability() -> None:
    """For every order in 1..8, assert is_stable == True and len(poles) == 2 * order."""
    for order in range(1, 9):
        sos = design_bandpass_sos(order=order, lowcut=300.0, highcut=3400.0, fs=FS)
        info = analyze_filter(sos, fs=FS)
        assert info["is_stable"] is True
        assert info["max_pole_mag"] < 1.0
        assert len(info["poles"]) == 2 * order
        assert len(info["zeros"]) == 2 * order


def test_adaptive_system_id_convergence() -> None:
    """With s = 0, assert LMS and NLMS reduce MSE by > 30 dB and ||w_final - h_room|| < 1e-2."""
    rng = np.random.default_rng(123)
    n_samples = 16000
    x_ref = rng.standard_normal(n_samples).astype(np.float64)
    s_zero = np.zeros(n_samples, dtype=np.float64)
    h_room = get_room_ir("medium")

    sc = build_anc_scenario(s=s_zero, x_ref=x_ref, h_room=h_room, target_snr_db=0.0)
    M = 16
    h_padded = np.pad(h_room, (0, M - len(h_room)))
    half = n_samples // 2
    d_tail_pow = float(np.mean(sc["d"][half:] ** 2))

    # 1. Standard Widrow LMS
    bounds = compute_lms_bounds(sc["x"], M=M)
    lms_res = lms_anc(sc["d"], sc["x"], M=M, mu=bounds["recommended_mu"])
    assert lms_res["diverged"] is False
    lms_mse_drop_db = 10.0 * np.log10(
        d_tail_pow / max(float(np.mean(lms_res["e"][half:] ** 2)), 1e-18)
    )
    assert lms_mse_drop_db > 30.0
    assert float(np.linalg.norm(lms_res["w_final"] - h_padded)) < 1e-2

    # 2. Normalized LMS (NLMS)
    nlms_res = nlms_anc(sc["d"], sc["x"], M=M, mu_norm=0.5)
    nlms_mse_drop_db = 10.0 * np.log10(
        d_tail_pow / max(float(np.mean(nlms_res["e"][half:] ** 2)), 1e-18)
    )
    assert nlms_mse_drop_db > 30.0
    assert float(np.linalg.norm(nlms_res["w_final"] - h_padded)) < 1e-2


def test_nlms_power_surge_and_rtf() -> None:
    """Under a 10x power surge, assert NLMS produces zero NaN/Inf values and achieves RTF < 1.0."""
    s, fs = load_audio("data/speech_clean.wav", target_fs=FS)
    x_ref, _ = load_audio("data/noise_vacuum_fan.wav", target_fs=FS)
    h_room = get_room_ir("medium")

    x_surge = apply_power_surge(x_ref, fs=fs, t_start=1.0, t_end=2.0, gain=10.0)
    sc = build_anc_scenario(s=s, x_ref=x_surge, h_room=h_room, target_snr_db=0.0)

    nlms_res = nlms_anc(sc["d"], sc["x"], M=32, mu_norm=0.5)
    assert np.all(np.isfinite(nlms_res["e"]))
    assert np.all(np.isfinite(nlms_res["y"]))
    assert np.all(np.isfinite(nlms_res["w_final"]))

    signal_duration_ms = (len(sc["d"]) / float(fs)) * 1000.0
    rtf = float(nlms_res["runtime_ms"]) / signal_duration_ms
    assert rtf < 1.0
