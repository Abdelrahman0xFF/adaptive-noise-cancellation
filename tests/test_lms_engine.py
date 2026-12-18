"""Unit tests for Member 3's module: src/lms_engine.py."""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from scipy import signal

from src.lms_engine import (
    compute_lms_bounds,
    lms_anc,
    sweep_lms_mu,
    sweep_lms_order,
)

FS = 16000
H_TRUE = np.array([0.0, 0.0, 0.75, -0.35, 0.20, -0.10, 0.05], dtype=np.float64)


def _causal_filter(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Independent causal FIR filter via scipy.signal.lfilter for test signal synthesis."""
    return signal.lfilter(h, [1.0], x).astype(np.float64)


def _compute_snr_db(clean: np.ndarray, test: np.ndarray, start_idx: int = 0) -> float:
    """Compute SNR in dB starting at start_idx."""
    s_seg = clean[start_idx:]
    err_seg = test[start_idx:] - s_seg
    return float(10.0 * np.log10(np.sum(s_seg ** 2) / (np.sum(err_seg ** 2) + 1e-18)))


# ---------------------------------------------------------------------------
# 1. API Contract & Shapes
# ---------------------------------------------------------------------------


def test_api_signatures_and_defaults() -> None:
    sig_bounds = inspect.signature(compute_lms_bounds)
    assert list(sig_bounds.parameters.keys()) == ["x", "M"]
    assert sig_bounds.parameters["M"].default == 32

    sig_lms = inspect.signature(lms_anc)
    assert list(sig_lms.parameters.keys()) == ["d", "x", "M", "mu", "record_stride"]
    assert sig_lms.parameters["M"].default == 32
    assert sig_lms.parameters["mu"].default == 0.01
    assert sig_lms.parameters["record_stride"].default == 64

    sig_mu = inspect.signature(sweep_lms_mu)
    assert list(sig_mu.parameters.keys()) == ["d", "x", "M", "mu_values"]

    sig_ord = inspect.signature(sweep_lms_order)
    assert list(sig_ord.parameters.keys()) == ["d", "x", "M_values", "mu_ratio"]
    assert sig_ord.parameters["mu_ratio"].default == 0.1


def test_return_keys_types_and_shapes() -> None:
    rng = np.random.default_rng(100)
    N = 1000
    M = 16
    stride = 64
    x = np.clip(0.3 * rng.standard_normal(N), -1.0, 1.0)
    d = _causal_filter(x, H_TRUE)

    bounds = compute_lms_bounds(x, M=M)
    assert set(bounds.keys()) == {
        "P_x",
        "mu_max_trace",
        "lambda_max",
        "mu_max_eig",
        "recommended_mu",
    }
    for val in bounds.values():
        assert isinstance(val, float)

    out = lms_anc(d, x, M=M, mu=bounds["recommended_mu"], record_stride=stride)
    assert set(out.keys()) == {
        "e",
        "y",
        "w_final",
        "w_history",
        "history_idx",
        "diverged",
        "diverge_idx",
        "runtime_ms",
    }
    assert isinstance(out["e"], np.ndarray) and out["e"].dtype == np.float64 and out["e"].shape == (N,)
    assert isinstance(out["y"], np.ndarray) and out["y"].dtype == np.float64 and out["y"].shape == (N,)
    assert isinstance(out["w_final"], np.ndarray) and out["w_final"].dtype == np.float64 and out["w_final"].shape == (M,)
    assert isinstance(out["w_history"], np.ndarray) and out["w_history"].dtype == np.float64
    assert out["w_history"].ndim == 2
    assert isinstance(out["history_idx"], np.ndarray)
    assert out["w_history"].shape == (len(out["history_idx"]), M)
    assert int(out["history_idx"][0]) == 0
    assert isinstance(out["diverged"], bool)
    assert out["diverge_idx"] is None
    assert isinstance(out["runtime_ms"], float) and out["runtime_ms"] >= 0.0

    mu_vals = [0.005, bounds["recommended_mu"]]
    mu_sweep = sweep_lms_mu(d, x, M=M, mu_values=mu_vals)
    assert {"bounds", "mu_values", "results"}.issubset(mu_sweep.keys())
    assert mu_sweep["mu_values"] == mu_vals
    assert set(mu_sweep["results"].keys()) == set(mu_vals)

    m_vals = [4, 16]
    ord_sweep = sweep_lms_order(d, x, M_values=m_vals, mu_ratio=0.1)
    assert {"M_values", "mu_ratio", "results"}.issubset(ord_sweep.keys())
    assert ord_sweep["M_values"] == m_vals
    assert ord_sweep["mu_ratio"] == pytest.approx(0.1)
    for m_val in m_vals:
        assert "bounds" in ord_sweep["results"][m_val]
        assert "mu_used" in ord_sweep["results"][m_val]
        assert ord_sweep["results"][m_val]["w_final"].shape == (m_val,)


# ---------------------------------------------------------------------------
# 2. Stability Bounds Math & Edge Cases
# ---------------------------------------------------------------------------


def test_stability_bounds_white_and_colored() -> None:
    rng = np.random.default_rng(202)
    x_white = np.clip(0.25 * rng.standard_normal(4000), -1.0, 1.0)
    b_white = compute_lms_bounds(x_white, M=32)

    assert b_white["P_x"] > 0.0
    assert b_white["lambda_max"] > 0.0
    assert b_white["mu_max_trace"] > 0.0
    assert b_white["mu_max_eig"] > 0.0
    assert b_white["mu_max_trace"] <= b_white["mu_max_eig"] + 1e-9
    assert 0.0 < b_white["recommended_mu"] < b_white["mu_max_trace"]

    # Colored signal (AR(1)): eigenvalue spread is larger, lambda_max > P_x
    x_colored = signal.lfilter([1.0], [1.0, -0.85], x_white).astype(np.float64)
    b_colored = compute_lms_bounds(x_colored, M=32)
    assert b_colored["lambda_max"] > b_colored["P_x"]
    assert b_colored["mu_max_trace"] <= b_colored["mu_max_eig"] + 1e-9
    assert 0.0 < b_colored["recommended_mu"] < b_colored["mu_max_trace"]


def test_stability_bounds_silent_reference() -> None:
    x_zero = np.zeros(1000, dtype=np.float64)
    bounds = compute_lms_bounds(x_zero, M=32)

    assert bounds["P_x"] == 0.0
    assert bounds["lambda_max"] == 0.0
    assert np.isfinite(bounds["mu_max_trace"])
    assert np.isfinite(bounds["mu_max_eig"])
    assert np.isfinite(bounds["recommended_mu"])


def test_input_validation_errors() -> None:
    with pytest.raises(ValueError):
        compute_lms_bounds(np.zeros((10, 2)), M=4)
    with pytest.raises(ValueError):
        compute_lms_bounds(np.array([], dtype=np.float64), M=4)
    with pytest.raises(ValueError):
        compute_lms_bounds(np.ones(100), M=0)
    with pytest.raises(ValueError):
        lms_anc(np.ones(100), np.ones(99), M=4)


# ---------------------------------------------------------------------------
# 3. System Identification / Convergence (s[n] = 0)
# ---------------------------------------------------------------------------


def test_system_identification_convergence() -> None:
    rng = np.random.default_rng(7)
    x = np.clip(0.3 * rng.standard_normal(FS), -1.0, 1.0)
    d = _causal_filter(x, H_TRUE)

    M = len(H_TRUE)
    bounds = compute_lms_bounds(x, M=M)
    res = lms_anc(d, x, M=M, mu=bounds["recommended_mu"])

    assert res["diverged"] is False
    assert res["diverge_idx"] is None
    assert np.all(np.isfinite(res["e"]))
    assert np.all(np.isfinite(res["y"]))
    assert np.all(np.isfinite(res["w_final"]))
    assert np.linalg.norm(res["w_final"] - H_TRUE) < 1e-2


# ---------------------------------------------------------------------------
# 4. Divergence Guard
# ---------------------------------------------------------------------------


def test_divergence_guard_triggers_cleanly() -> None:
    rng = np.random.default_rng(11)
    N = FS
    x = np.clip(0.3 * rng.standard_normal(N), -1.0, 1.0)
    d = _causal_filter(x, H_TRUE)

    M = len(H_TRUE)
    bounds = compute_lms_bounds(x, M=M)
    unstable_mu = 2.5 * bounds["mu_max_eig"]

    res = lms_anc(d, x, M=M, mu=unstable_mu)
    assert res["diverged"] is True
    assert isinstance(res["diverge_idx"], int)
    assert 0 <= res["diverge_idx"] < N
    assert len(res["e"]) == len(res["y"]) == N
    assert res["w_history"].shape == (len(res["history_idx"]), M)


def test_divergence_guard_at_sample_zero() -> None:
    x = np.ones(500, dtype=np.float64)
    d = np.ones(500, dtype=np.float64)
    res = lms_anc(d, x, M=4, mu=1e8)

    assert res["diverged"] is True
    assert res["diverge_idx"] == 0
    assert res["w_history"].shape == (len(res["history_idx"]), 4)


# ---------------------------------------------------------------------------
# 5. Speech Preservation Check (Uncorrelated s[n])
# ---------------------------------------------------------------------------


def test_speech_preservation_improves_snr() -> None:
    rng = np.random.default_rng(33)
    N = 2 * FS  # 2 seconds
    n = np.arange(N, dtype=np.float64)

    # Synthetic multi-formant clean speech-like signal (450 Hz + 1200 Hz)
    s = 0.25 * np.sin(2.0 * np.pi * 450.0 * n / FS) + 0.15 * np.sin(2.0 * np.pi * 1200.0 * n / FS)
    x = np.clip(0.35 * rng.standard_normal(N), -1.0, 1.0)
    v1 = _causal_filter(x, H_TRUE)

    # Mix at ~0 dB input SNR
    alpha = float(np.sqrt(np.sum(s ** 2) / np.sum(v1 ** 2)))
    d = s + alpha * v1

    M = 16
    bounds = compute_lms_bounds(x, M=M)
    # Use a slightly conservative step size so excess MSE from speech gradient noise stays small
    mu_safe = 0.05 * bounds["mu_max_trace"]
    res = lms_anc(d, x, M=M, mu=mu_safe)

    assert res["diverged"] is False
    steady_idx = int(0.5 * FS)  # after first 0.5 s (8000 samples)
    snr_in = _compute_snr_db(s, d, start_idx=steady_idx)
    snr_out = _compute_snr_db(s, res["e"], start_idx=steady_idx)

    assert snr_out > snr_in + 5.0


# ---------------------------------------------------------------------------
# 6. Sweeps (sweep_lms_mu & sweep_lms_order)
# ---------------------------------------------------------------------------


def test_sweep_lms_mu_slow_optimal_diverging() -> None:
    rng = np.random.default_rng(55)
    N = FS
    x = np.clip(0.3 * rng.standard_normal(N), -1.0, 1.0)
    d = _causal_filter(x, H_TRUE)

    M = len(H_TRUE)
    bounds = compute_lms_bounds(x, M=M)
    mu_slow = 1e-4 * bounds["mu_max_trace"]
    mu_opt = bounds["recommended_mu"]
    mu_div = 2.5 * bounds["mu_max_eig"]

    sweep = sweep_lms_mu(d, x, M=M, mu_values=[mu_slow, mu_opt, mu_div])

    res_slow = sweep["results"][mu_slow]
    res_opt = sweep["results"][mu_opt]
    res_div = sweep["results"][mu_div]

    assert res_slow["diverged"] is False
    assert res_opt["diverged"] is False
    assert res_div["diverged"] is True

    # Optimal mu converges far faster and reaches much lower steady-state MSE than very slow mu
    mse_slow = float(np.mean(res_slow["e"][-2000:] ** 2))
    mse_opt = float(np.mean(res_opt["e"][-2000:] ** 2))
    assert mse_opt < mse_slow


def test_sweep_lms_order_undermodeling_vs_sufficient() -> None:
    rng = np.random.default_rng(77)
    N = FS
    x = np.clip(0.3 * rng.standard_normal(N), -1.0, 1.0)
    d = _causal_filter(x, H_TRUE)

    M_values = [4, 16, 32]
    sweep = sweep_lms_order(d, x, M_values=M_values, mu_ratio=0.1)

    mse_m4 = float(np.mean(sweep["results"][4]["e"][-4000:] ** 2))
    mse_m16 = float(np.mean(sweep["results"][16]["e"][-4000:] ** 2))
    mse_m32 = float(np.mean(sweep["results"][32]["e"][-4000:] ** 2))

    assert not sweep["results"][4]["diverged"]
    assert not sweep["results"][16]["diverged"]
    assert not sweep["results"][32]["diverged"]
    assert mse_m4 > mse_m16
    assert mse_m4 > mse_m32
