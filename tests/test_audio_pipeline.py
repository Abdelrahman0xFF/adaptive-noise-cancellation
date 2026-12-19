"""Unit tests for Module 1: src/audio_pipeline.py."""

from __future__ import annotations

import inspect
import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from src.audio_pipeline import (
    apply_power_surge,
    build_anc_scenario,
    convolve_scratch,
    get_room_ir,
    load_audio,
)
from src.lms_engine import compute_lms_bounds, lms_anc

FS = 16000


# ---------------------------------------------------------------------------
# 1. API Signatures & Defaults
# ---------------------------------------------------------------------------


def test_api_signatures_and_defaults() -> None:
    sig_load = inspect.signature(load_audio)
    assert list(sig_load.parameters.keys()) == ["path", "target_fs"]
    assert sig_load.parameters["target_fs"].default == 16000

    sig_conv = inspect.signature(convolve_scratch)
    assert list(sig_conv.parameters.keys()) == ["x", "h"]

    sig_ir = inspect.signature(get_room_ir)
    assert list(sig_ir.parameters.keys()) == ["preset"]
    assert sig_ir.parameters["preset"].default == "medium"

    sig_surge = inspect.signature(apply_power_surge)
    assert list(sig_surge.parameters.keys()) == ["x", "fs", "t_start", "t_end", "gain"]
    assert sig_surge.parameters["gain"].default == 6.0

    sig_sc = inspect.signature(build_anc_scenario)
    assert list(sig_sc.parameters.keys()) == [
        "s",
        "x_ref",
        "h_room",
        "target_snr_db",
        "crosstalk_ratio",
    ]
    assert sig_sc.parameters["target_snr_db"].default == 0.0
    assert sig_sc.parameters["crosstalk_ratio"].default == 0.0


# ---------------------------------------------------------------------------
# 2. load_audio
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("orig_fs", [8000, 16000, 44100, 48000])
def test_load_audio_resampling_and_mono_conversion(tmp_path: Path, orig_fs: int) -> None:
    duration = 1.0
    n_samples = int(orig_fs * duration)
    t = np.arange(n_samples, dtype=np.float64) / orig_fs
    left = 0.5 * np.sin(2.0 * np.pi * 440.0 * t)
    right = 0.3 * np.sin(2.0 * np.pi * 440.0 * t)
    stereo = np.column_stack([left, right])

    wav_path = tmp_path / f"stereo_{orig_fs}.wav"
    sf.write(wav_path, stereo, orig_fs)

    audio, fs = load_audio(str(wav_path), target_fs=FS)
    assert fs == FS
    assert audio.ndim == 1
    assert audio.dtype == np.float64
    assert audio.shape[0] == FS
    assert np.isclose(float(np.max(np.abs(audio))), 1.0, atol=1e-9)
    assert float(np.min(audio)) >= -1.0 - 1e-12
    assert float(np.max(audio)) <= 1.0 + 1e-12


def test_load_audio_preserves_zero_and_handles_silence() -> None:
    # Asymmetric signal: positive peak +0.8, negative trough -0.4 -> peak norm keeps 0 at 0
    sig = np.array([0.0, 0.8, 0.0, -0.4, 0.0], dtype=np.float64)
    buf = io.BytesIO()
    sf.write(buf, sig, FS, format="WAV", subtype="DOUBLE")
    buf.seek(0)

    audio, fs = load_audio(buf, target_fs=FS)
    assert fs == FS
    assert np.allclose(audio, [0.0, 1.0, 0.0, -0.5, 0.0], atol=1e-12)

    # All-zero silence must not produce NaN/Inf
    silent_buf = io.BytesIO()
    sf.write(silent_buf, np.zeros(1000, dtype=np.float64), FS, format="WAV")
    silent_buf.seek(0)

    silent_audio, _ = load_audio(silent_buf, target_fs=FS)
    assert np.all(silent_audio == 0.0)
    assert np.all(np.isfinite(silent_audio))


def test_load_audio_invalid_target_fs_raises(tmp_path: Path) -> None:
    wav_path = tmp_path / "dummy.wav"
    sf.write(wav_path, np.zeros(100, dtype=np.float64), FS)
    with pytest.raises(ValueError):
        load_audio(str(wav_path), target_fs=0)
    with pytest.raises(ValueError):
        load_audio(str(wav_path), target_fs=-16000)


# ---------------------------------------------------------------------------
# 3. convolve_scratch
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("preset", ["short", "medium", "echo"])
def test_convolve_scratch_matches_numpy(preset: str) -> None:
    rng = np.random.default_rng(123)
    x = rng.standard_normal(16000).astype(np.float64)
    h = get_room_ir(preset)
    x_copy = x.copy()
    h_copy = h.copy()

    y_scratch = convolve_scratch(x, h)
    y_np = np.convolve(x, h, mode="full")[: len(x)]

    assert y_scratch.dtype == np.float64
    assert y_scratch.shape == x.shape
    assert float(np.max(np.abs(y_scratch - y_np))) < 1e-12
    assert np.array_equal(x, x_copy)
    assert np.array_equal(h, h_copy)


def test_convolve_scratch_edge_cases() -> None:
    # Impulse response recovery
    imp = np.zeros(12, dtype=np.float64)
    imp[0] = 1.0
    h = get_room_ir("echo")
    y_imp = convolve_scratch(imp, h)
    assert np.allclose(y_imp[: len(h)], h, atol=1e-15)
    assert np.all(y_imp[len(h) :] == 0.0)

    # Filter longer than signal
    x_short = np.array([1.0, -2.0, 3.0], dtype=np.float64)
    y_short = convolve_scratch(x_short, h)
    assert np.allclose(y_short, np.convolve(x_short, h)[: len(x_short)], atol=1e-12)

    # Empty inputs
    assert convolve_scratch(np.array([]), h).size == 0
    assert np.all(convolve_scratch(x_short, np.array([])) == 0.0)

    # 2D column vector input
    assert np.allclose(convolve_scratch(x_short.reshape(-1, 1), h), y_short, atol=1e-12)


# ---------------------------------------------------------------------------
# 4. get_room_ir
# ---------------------------------------------------------------------------


def test_get_room_ir_presets_and_immutability() -> None:
    expected = {
        "short": [0.0, 0.8, -0.3, 0.1],
        "medium": [0.0, 0.0, 0.75, -0.35, 0.20, -0.10, 0.05],
        "echo": [0.0, 0.0, 0.7, 0.0, -0.4, 0.0, 0.25, -0.12, 0.06],
    }
    for name, vals in expected.items():
        ir = get_room_ir(name)
        assert ir.dtype == np.float64
        assert ir.ndim == 1
        assert np.allclose(ir, vals)

    # Case & whitespace normalization
    assert np.allclose(get_room_ir("  MEDIUM "), expected["medium"])

    # Returned array must be a fresh copy
    ir_copy = get_room_ir("short")
    ir_copy[0] = 999.0
    assert get_room_ir("short")[0] == 0.0


def test_get_room_ir_invalid_preset_raises() -> None:
    with pytest.raises(ValueError):
        get_room_ir("hall")
    with pytest.raises(ValueError):
        get_room_ir(None)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# 5. apply_power_surge
# ---------------------------------------------------------------------------


def test_apply_power_surge_window_and_clamping() -> None:
    x = np.ones(FS * 2, dtype=np.float64)
    y = apply_power_surge(x, fs=FS, t_start=0.5, t_end=1.25, gain=6.0)

    assert np.all(x == 1.0)  # original not mutated
    assert y.dtype == np.float64
    assert np.allclose(y[:8000], 1.0)
    assert np.allclose(y[8000:20000], 6.0)
    assert np.allclose(y[20000:], 1.0)

    # Clamping beyond [0, duration] and zero-width interval
    y_clamp = apply_power_surge(x, fs=FS, t_start=-1.0, t_end=10.0, gain=3.0)
    assert np.allclose(y_clamp, 3.0)

    y_zero = apply_power_surge(x, fs=FS, t_start=1.0, t_end=1.0, gain=10.0)
    assert np.allclose(y_zero, 1.0)


def test_apply_power_surge_invalid_args_raise() -> None:
    x = np.ones(100, dtype=np.float64)
    with pytest.raises(ValueError):
        apply_power_surge(x, fs=0, t_start=0.0, t_end=0.5)
    with pytest.raises(ValueError):
        apply_power_surge(x, fs=FS, t_start=1.0, t_end=0.5)


# ---------------------------------------------------------------------------
# 6. build_anc_scenario & End-to-End LMS Integration
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("target_snr_db", [-5.0, 0.0, 5.0, 10.0, 15.0])
def test_build_anc_scenario_exact_snr_and_alignment(target_snr_db: float) -> None:
    rng = np.random.default_rng(7)
    t = np.arange(32000, dtype=np.float64) / FS
    s = 0.6 * np.sin(2.0 * np.pi * 600.0 * t)
    x_ref = rng.standard_normal(40000)  # intentionally longer than s
    h_room = get_room_ir("medium")

    sc = build_anc_scenario(s, x_ref, h_room, target_snr_db=target_snr_db, crosstalk_ratio=0.0)
    assert set(sc.keys()) == {"d", "x", "v1", "s", "h_room", "alpha"}
    assert sc["d"].shape == sc["x"].shape == sc["v1"].shape == sc["s"].shape == (32000,)
    assert isinstance(sc["alpha"], float) and sc["alpha"] > 0.0

    # Exact linear mixing and room-path consistency
    assert np.allclose(sc["d"], sc["s"] + sc["v1"], atol=1e-12)
    assert np.allclose(sc["v1"], convolve_scratch(sc["x"], sc["h_room"]), atol=1e-12)

    measured_snr = 10.0 * np.log10(np.sum(sc["s"] ** 2) / np.sum(sc["v1"] ** 2))
    assert np.isclose(measured_snr, target_snr_db, atol=1e-9)


def test_build_anc_scenario_crosstalk_and_edge_modes() -> None:
    rng = np.random.default_rng(99)
    s = rng.standard_normal(8000)
    x_ref = rng.standard_normal(8000)
    h_room = get_room_ir("short")

    sc_clean = build_anc_scenario(s, x_ref, h_room, target_snr_db=0.0, crosstalk_ratio=0.0)
    sc_leak = build_anc_scenario(s, x_ref, h_room, target_snr_db=0.0, crosstalk_ratio=0.25)
    assert np.allclose(sc_leak["x"] - sc_clean["x"], 0.25 * sc_clean["s"], atol=1e-12)
    assert np.allclose(sc_leak["d"], sc_clean["d"], atol=1e-12)

    # Pure system-identification mode (s == 0)
    zeros = np.zeros(8000, dtype=np.float64)
    sc_sysid = build_anc_scenario(zeros, x_ref, h_room, target_snr_db=0.0)
    assert sc_sysid["alpha"] == 1.0
    assert np.allclose(sc_sysid["x"], x_ref, atol=1e-12)
    assert np.allclose(sc_sysid["d"], sc_sysid["v1"], atol=1e-12)

    # Silent reference noise (v1 == 0)
    sc_silent = build_anc_scenario(s, zeros, h_room, target_snr_db=0.0)
    assert sc_silent["alpha"] == 0.0
    assert np.allclose(sc_silent["d"], s, atol=1e-12)


def test_build_anc_scenario_integrates_with_lms_system_id() -> None:
    """Verify LMS recovers exact h_room from build_anc_scenario when s = 0."""
    rng = np.random.default_rng(2026)
    x_ref = rng.standard_normal(16000)
    h_room = get_room_ir("medium")
    sc = build_anc_scenario(np.zeros_like(x_ref), x_ref, h_room)

    M = 16
    bounds = compute_lms_bounds(sc["x"], M=M)
    res = lms_anc(sc["d"], sc["x"], M=M, mu=bounds["recommended_mu"])

    h_padded = np.pad(h_room, (0, M - len(h_room)))
    assert res["diverged"] is False
    assert float(np.linalg.norm(res["w_final"] - h_padded)) < 1e-2


# ---------------------------------------------------------------------------
# 7. Real Open-Source WAV Dataset Verification (data/)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "filename",
    [
        "speech_clean.wav",
        "noise_vacuum_fan.wav",
        "noise_engine.wav",
        "noise_washing_mach.wav",
    ],
)
def test_open_source_data_samples_load_cleanly(filename: str) -> None:
    wav_path = Path("data") / filename
    assert wav_path.exists(), f"Missing dataset sample: {wav_path}"

    audio, fs = load_audio(str(wav_path), target_fs=FS)
    assert fs == FS
    assert audio.ndim == 1
    assert audio.dtype == np.float64
    assert audio.size > FS  # at least 1 second of real audio
    assert np.all(np.isfinite(audio))
    assert np.isclose(float(np.max(np.abs(audio))), 1.0, atol=1e-9)
