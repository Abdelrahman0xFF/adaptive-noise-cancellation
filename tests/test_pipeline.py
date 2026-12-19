"""Comprehensive pytest verification suite for the DSP ANC pipeline and Streamlit Studio."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from streamlit.testing.v1 import AppTest

from src.audio_pipeline import (
    apply_power_surge,
    build_anc_scenario,
    convolve_scratch,
    get_room_ir,
    load_audio,
)
from src.classical_and_stft import (
    analyze_filter,
    analyze_fir_filter,
    apply_classical_filter,
    apply_fir_hamming,
    compute_auto_order,
    compute_stft,
    design_bandpass_sos,
    design_fir_hamming_bandpass,
    window_leakage_demo,
)
from src.lms_engine import (
    compute_lms_bounds,
    lms_anc,
    steepest_descent,
    sweep_lms_mu,
    sweep_lms_order,
    wiener_hopf_oracle,
)
from src.nlms_and_benchmark import (
    compute_blind_nr,
    compute_emse_curve_db,
    compute_msd_curve_db,
    compute_snr,
    evaluate_single_run,
    nlms_anc,
    run_benchmark_suite,
)


def _make_speech_and_noise(
    fs: int = 16000,
    duration_sec: float = 2.0,
    seed: int = 7,
) -> tuple[np.ndarray, np.ndarray]:
    """Deterministic speech-like harmonic signal and broadband noise for scenario tests."""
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


# ---------------------------------------------------------------------------
# Module 1: Audio Pipeline Tests
# ---------------------------------------------------------------------------


def test_convolve_scratch_accuracy() -> None:
    """Assert convolve_scratch matches np.convolve within 1e-12."""
    rng = np.random.default_rng(42)
    x = rng.standard_normal(512).astype(np.float64)
    h = rng.standard_normal(15).astype(np.float64)

    y_scratch = convolve_scratch(x, h)
    y_np = np.convolve(x, h, mode="full")[: len(x)].astype(np.float64)

    assert y_scratch.shape == x.shape
    assert y_scratch.dtype == np.float64
    assert float(np.max(np.abs(y_scratch - y_np))) < 1e-12


def test_room_ir_presets_and_invalid() -> None:
    """All three Room IR presets return float64 arrays; unknown preset raises ValueError."""
    for preset in ("short", "medium", "echo"):
        ir = get_room_ir(preset)
        assert ir.dtype == np.float64
        assert ir.ndim == 1
        assert len(ir) >= 4
    with pytest.raises(ValueError):
        get_room_ir("unknown_room")


def test_apply_power_surge_interval() -> None:
    """Power surge scales only the [t_start, t_end] interval without mutating the input."""
    fs = 16000
    x = np.ones(fs * 2, dtype=np.float64)
    x_surge = apply_power_surge(x, fs=fs, t_start=0.5, t_end=1.0, gain=6.0)

    assert np.allclose(x, 1.0)
    assert np.allclose(x_surge[:8000], 1.0)
    assert np.allclose(x_surge[8000:16000], 6.0)
    assert np.allclose(x_surge[16000:], 1.0)


@pytest.mark.parametrize("target_snr", [-5.0, 0.0, 5.0, 10.0])
def test_build_anc_scenario_snr_levels(target_snr: float) -> None:
    """build_anc_scenario hits target_snr_db within 0.01 dB across [-5, 0, 5, 10] dB."""
    s, x = _make_speech_and_noise()
    h_room = get_room_ir("medium")
    scen = build_anc_scenario(s, x, h_room, target_snr_db=target_snr, crosstalk_ratio=0.0)

    measured_snr = compute_snr(scen["s"], scen["d"], start_idx=0)
    assert abs(measured_snr - target_snr) < 0.01
    assert set(scen.keys()) == {"d", "x", "v1", "s", "h_room", "alpha"}


def test_build_anc_scenario_crosstalk() -> None:
    """Crosstalk injects beta * s[n] into reference signal x[n]."""
    s, x = _make_speech_and_noise()
    h_room = get_room_ir("short")
    scen0 = build_anc_scenario(s, x, h_room, target_snr_db=0.0, crosstalk_ratio=0.0)
    scen_ct = build_anc_scenario(s, x, h_room, target_snr_db=0.0, crosstalk_ratio=0.25)

    assert np.allclose(scen_ct["x"] - scen0["x"], 0.25 * scen0["s"], atol=1e-12)


def test_load_audio_wav_roundtrip(tmp_path: Path) -> None:
    """load_audio converts stereo 8 kHz WAV to mono 16 kHz float64 normalized to [-1, 1]."""
    fs_in = 8000
    t = np.arange(fs_in, dtype=np.float64) / float(fs_in)
    mono = 0.4 * np.sin(2.0 * np.pi * 500.0 * t)
    stereo = np.column_stack([mono, 0.5 * mono])
    wav_path = tmp_path / "stereo_8k.wav"
    sf.write(str(wav_path), stereo, fs_in)

    loaded, fs_out = load_audio(str(wav_path), target_fs=16000)
    assert fs_out == 16000
    assert loaded.ndim == 1
    assert loaded.dtype == np.float64
    assert len(loaded) == 16000
    assert float(np.max(np.abs(loaded))) <= 1.0 + 1e-12
    assert abs(float(np.mean(loaded))) < 1e-6


# ---------------------------------------------------------------------------
# Module 2: Classical Filter & STFT Tests
# ---------------------------------------------------------------------------


def test_classical_sos_stability() -> None:
    """For every order in 1..8, assert is_stable is True and len(poles) == 2 * order."""
    fs = 16000
    for order in range(1, 9):
        sos = design_bandpass_sos(order=order, lowcut=300.0, highcut=3400.0, fs=fs)
        info = analyze_filter(sos, fs=fs)

        assert info["is_stable"] is True
        assert float(info["max_pole_mag"]) < 1.0
        assert len(info["poles"]) == 2 * order
        assert len(info["zeros"]) == 2 * order


def test_compute_auto_order_buttord() -> None:
    """buttord returns a valid positive integer order and stable SOS array."""
    order, sos = compute_auto_order(fs=16000)
    assert isinstance(order, int)
    assert order >= 1
    assert sos.ndim == 2 and sos.shape[1] == 6
    assert analyze_filter(sos, fs=16000)["is_stable"] is True


def test_apply_classical_filter_causal_and_zerophase() -> None:
    """Bandpass passes 1000 Hz in-band tone and attenuates 6000 Hz out-of-band tone."""
    fs = 16000
    t = np.arange(fs, dtype=np.float64) / float(fs)
    in_band = np.sin(2.0 * np.pi * 1000.0 * t)
    out_band = np.sin(2.0 * np.pi * 6000.0 * t)
    sos = design_bandpass_sos(order=4, lowcut=300.0, highcut=3400.0, fs=fs)

    for zp in (True, False):
        y_in = apply_classical_filter(in_band, sos, zero_phase=zp)
        y_out = apply_classical_filter(out_band, sos, zero_phase=zp)
        assert float(np.std(y_in[2000:])) > 0.5 * float(np.std(in_band[2000:]))
        assert float(np.std(y_out[2000:])) < 0.05 * float(np.std(out_band[2000:]))


def test_stft_and_window_leakage_demo() -> None:
    """STFT shapes match rfft/hop expectations and Blackman has lower sidelobes than Rectangular."""
    s, _ = _make_speech_and_noise(duration_sec=1.0)
    freqs, times, mag_db = compute_stft(s, fs=16000, n_fft=512, hop=256, window="hann")
    assert freqs.shape == (257,)
    assert mag_db.shape == (len(freqs), len(times))
    assert np.all(np.isfinite(mag_db))

    leak = window_leakage_demo(fs=16000, f0=1025.0, N=256)
    assert set(leak.keys()) >= {"freqs_hz", "spectra_db", "sidelobe_levels_db"}
    assert set(leak["spectra_db"].keys()) >= {"rectangular", "hann", "blackman"}
    assert leak["sidelobe_levels_db"]["blackman"] < leak["sidelobe_levels_db"]["rectangular"]


# ---------------------------------------------------------------------------
# Module 3: LMS Engine Tests
# ---------------------------------------------------------------------------


def test_lms_bounds_ordering() -> None:
    """Trace bound is <= eigenvalue bound and recommended_mu < mu_max_trace."""
    _, x = _make_speech_and_noise(duration_sec=1.0)
    bounds = compute_lms_bounds(x, M=32)
    assert bounds["P_x"] > 0.0
    assert bounds["mu_max_trace"] <= bounds["mu_max_eig"] + 1e-12
    assert 0.0 < bounds["recommended_mu"] < bounds["mu_max_trace"]


def test_lms_divergence_guard() -> None:
    """Excessive mu triggers the LMS divergence guard cleanly without crashing."""
    s, x = _make_speech_and_noise(duration_sec=1.0)
    h_room = get_room_ir("medium")
    scen = build_anc_scenario(s, x, h_room, target_snr_db=0.0)
    bounds = compute_lms_bounds(scen["x"], M=16)

    res = lms_anc(scen["d"], scen["x"], M=16, mu=5.0 * float(bounds["mu_max_eig"]))
    assert res["diverged"] is True
    assert res["diverge_idx"] is not None
    assert 0 <= int(res["diverge_idx"]) < len(scen["d"])


def test_lms_sweeps_mu_and_order() -> None:
    """sweep_lms_mu and sweep_lms_order return results for every candidate parameter."""
    s, x = _make_speech_and_noise(duration_sec=1.0)
    scen = build_anc_scenario(s, x, get_room_ir("short"), target_snr_db=0.0)
    bounds = compute_lms_bounds(scen["x"], M=16)

    mu_sweep = sweep_lms_mu(
        scen["d"], scen["x"], M=16, mu_values=[0.05 * bounds["mu_max_trace"], 0.1 * bounds["mu_max_trace"]]
    )
    assert len(mu_sweep["results"]) == 2

    order_sweep = sweep_lms_order(scen["d"], scen["x"], M_values=[8, 16, 32], mu_ratio=0.1)
    assert list(order_sweep["results"].keys()) == [8, 16, 32]
    assert all(len(v["w_final"]) == m for m, v in order_sweep["results"].items())


# ---------------------------------------------------------------------------
# Module 4: NLMS, Scenarios & Benchmark Tests
# ---------------------------------------------------------------------------


def test_adaptive_system_id_convergence() -> None:
    """With s = 0, assert LMS and NLMS reduce MSE by > 30 dB and ||w_final - h_room|| < 1e-2."""
    rng = np.random.default_rng(42)
    n_samples = 8000
    x = rng.standard_normal(n_samples).astype(np.float64)
    h_room = np.asarray(get_room_ir("medium"), dtype=np.float64)
    d = convolve_scratch(x, h_room)

    m_taps = 16
    bounds = compute_lms_bounds(x, M=m_taps)
    lms_res = lms_anc(d, x, M=m_taps, mu=float(bounds["recommended_mu"]))
    nlms_res = nlms_anc(d, x, M=m_taps, mu_norm=0.5)

    assert not bool(lms_res["diverged"])

    half = n_samples // 2
    d_pow = float(np.mean(d[half:] ** 2))
    lms_err_pow = float(np.mean(np.asarray(lms_res["e"], dtype=np.float64)[half:] ** 2))
    nlms_err_pow = float(np.mean(np.asarray(nlms_res["e"], dtype=np.float64)[half:] ** 2))

    assert 10.0 * np.log10(max(d_pow, 1e-18) / max(lms_err_pow, 1e-18)) > 30.0
    assert 10.0 * np.log10(max(d_pow, 1e-18) / max(nlms_err_pow, 1e-18)) > 30.0

    h_pad = np.zeros(m_taps, dtype=np.float64)
    h_pad[: len(h_room)] = h_room
    assert float(np.linalg.norm(np.asarray(lms_res["w_final"]) - h_pad)) < 1e-2
    assert float(np.linalg.norm(np.asarray(nlms_res["w_final"]) - h_pad)) < 1e-2


def test_nlms_power_surge_and_rtf() -> None:
    """Under a 10x power surge, assert NLMS produces no NaN/Inf and achieves RTF < 1.0."""
    fs = 16000
    s, x_base = _make_speech_and_noise(fs=fs, duration_sec=2.0)
    x_surge = apply_power_surge(x_base, fs=fs, t_start=0.8, t_end=1.4, gain=10.0)
    scenario = build_anc_scenario(s, x_surge, get_room_ir("medium"), target_snr_db=0.0)

    nlms_res = nlms_anc(scenario["d"], scenario["x"], M=32, mu_norm=0.5)
    assert np.all(np.isfinite(nlms_res["e"]))
    assert np.all(np.isfinite(nlms_res["w_final"]))

    signal_duration_ms = (len(scenario["d"]) / float(fs)) * 1000.0
    rtf = float(nlms_res["runtime_ms"]) / signal_duration_ms
    assert rtf < 1.0


def test_nlms_outperforms_classical_on_inband_hum() -> None:
    """NLMS cancels 600 Hz in-band hum where classical 300-3400 Hz bandpass fails."""
    fs = 16000
    t = np.arange(fs * 2, dtype=np.float64) / float(fs)
    s = 0.5 * np.sin(2.0 * np.pi * 1000.0 * t)
    hum = 0.4 * np.sin(2.0 * np.pi * 600.0 * t)
    scen = build_anc_scenario(s, hum, get_room_ir("medium"), target_snr_db=0.0)

    sos = design_bandpass_sos(order=4, lowcut=300.0, highcut=3400.0, fs=fs)
    y_cls = apply_classical_filter(scen["d"], sos, zero_phase=True)
    nlms_res = nlms_anc(scen["d"], scen["x"], M=32, mu_norm=0.08)

    snr_cls = compute_snr(scen["s"], y_cls, start_idx=fs // 2)
    snr_nlms = compute_snr(scen["s"], nlms_res["e"], start_idx=fs // 2)
    assert snr_nlms > snr_cls + 10.0


def test_nlms_outperforms_lms_on_power_surge() -> None:
    """When LMS is tuned to pre-surge power, a 10x surge causes LMS divergence while NLMS stays stable."""
    fs = 16000
    s, x_base = _make_speech_and_noise(fs=fs, duration_sec=2.0)
    x_surge = apply_power_surge(x_base, fs=fs, t_start=1.0, t_end=2.0, gain=10.0)
    scen = build_anc_scenario(s, x_surge, get_room_ir("medium"), target_snr_db=0.0)

    pre_bounds = compute_lms_bounds(scen["x"][:fs], M=32)
    lms_res = lms_anc(scen["d"], scen["x"], M=32, mu=0.5 * float(pre_bounds["mu_max_eig"]))
    nlms_res = nlms_anc(scen["d"], scen["x"], M=32, mu_norm=0.08)

    assert lms_res["diverged"] is True
    assert np.all(np.isfinite(nlms_res["e"]))
    assert compute_snr(scen["s"], nlms_res["e"], start_idx=fs + 2000) > 6.0


def test_crosstalk_degrades_anc_snr() -> None:
    """Speech leakage (crosstalk_ratio=0.3) degrades NLMS steady-state SNR vs zero crosstalk."""
    fs = 16000
    s, x = _make_speech_and_noise(fs=fs, duration_sec=2.0)
    h_room = get_room_ir("medium")

    scen_clean = build_anc_scenario(s, x, h_room, target_snr_db=0.0, crosstalk_ratio=0.0)
    scen_leak = build_anc_scenario(s, x, h_room, target_snr_db=0.0, crosstalk_ratio=0.3)

    nlms_clean = nlms_anc(scen_clean["d"], scen_clean["x"], M=32, mu_norm=0.08)
    nlms_leak = nlms_anc(scen_leak["d"], scen_leak["x"], M=32, mu_norm=0.08)

    snr_clean = compute_snr(scen_clean["s"], nlms_clean["e"], start_idx=fs // 2)
    snr_leak = compute_snr(scen_leak["s"], nlms_leak["e"], start_idx=fs // 2)
    assert snr_clean > snr_leak + 5.0


def test_leaky_nlms_stability() -> None:
    """Leaky NLMS (leakage=0.001) remains finite and achieves positive noise reduction."""
    fs = 16000
    s, x = _make_speech_and_noise(fs=fs, duration_sec=2.0)
    scen = build_anc_scenario(s, x, get_room_ir("echo"), target_snr_db=0.0)
    res = nlms_anc(scen["d"], scen["x"], M=32, mu_norm=0.08, leakage=0.001)

    assert np.all(np.isfinite(res["e"]))
    assert compute_snr(scen["s"], res["e"], start_idx=fs // 2) > 5.0


def test_metrics_emse_msd_blind_nr_and_benchmark_suite() -> None:
    """Verify EMSE, MSD, Blind NR, evaluate_single_run, and run_benchmark_suite DataFrames."""
    fs = 16000
    s, x = _make_speech_and_noise(fs=fs, duration_sec=1.5)
    h_room = get_room_ir("short")
    scen = build_anc_scenario(s, x, h_room, target_snr_db=0.0)
    nlms_res = nlms_anc(scen["d"], scen["x"], M=16, mu_norm=0.08)

    emse = compute_emse_curve_db(scen["v1"], nlms_res["y"], smooth_win=200)
    msd = compute_msd_curve_db(nlms_res["w_history"], h_room)
    assert len(emse) > 0 and np.all(np.isfinite(emse))
    assert len(msd) == len(nlms_res["w_history"]) and msd[-1] < msd[0]

    blind_nr = compute_blind_nr(scen["v1"][fs:], (scen["v1"] - nlms_res["y"])[fs:])
    assert blind_nr > 10.0

    df_single = evaluate_single_run(scen["s"], scen["d"], scen["v1"], {"NLMS": nlms_res}, fs=fs)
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

    df_suite = run_benchmark_suite(
        [{"name": "Wideband", "s": s, "x": scen["x"], "v1": scen["v1"], "fs": fs, "M": 16}],
        snr_levels=[0.0, 5.0],
    )
    assert len(df_suite) == 6  # 2 SNR levels x 3 methods


# ---------------------------------------------------------------------------
# Module 5: Streamlit Studio Headless AppTest
# ---------------------------------------------------------------------------


def test_streamlit_app_all_scenarios() -> None:
    """Run app.py headlessly across all noise scenarios, auto-order, and Dual-Mic mode."""
    app_path = str(Path(__file__).resolve().parents[1] / "app.py")

    # 1. Default Simulated Benchmark Mode (In-Band Hum)
    at = AppTest.from_file(app_path, default_timeout=30)
    at.run()
    assert not at.exception
    assert len(at.tabs) == 4

    # 2. Switch Noise Scenario -> Wideband Fan, then Non-Stationary Power Surge, and toggle Auto Order
    at.selectbox[0].set_value("Wideband Fan").run()
    assert not at.exception

    at.selectbox[0].set_value("Non-Stationary Power Surge").run()
    assert not at.exception

    at.checkbox[0].set_value(True).run()
    assert not at.exception

    # Exercise Non-Causal Shift slider (index 2 in Simulated Mode: SNR, Crosstalk, Non-Causal Shift)
    at.slider[2].set_value(4).run()
    assert not at.exception

    # 3. Switch Operating Mode -> Real Dual-Mic Mode (prompts cleanly when no files uploaded)
    at.radio[0].set_value("Real Dual-Mic Mode").run()
    assert not at.exception
    assert any("primary.wav" in info.value for info in at.info)


# ---------------------------------------------------------------------------
# Optimal Theory, FIR Group-Delay Trap & Non-Causality Tests
# ---------------------------------------------------------------------------


def test_wiener_hopf_and_steepest_descent_theory() -> None:
    """Wiener-Hopf recovers h_room, reports J_min & chi(R), and Steepest Descent converges to J_min."""
    rng = np.random.default_rng(123)
    x = rng.standard_normal(8000).astype(np.float64)
    h_room = get_room_ir("medium")
    d = convolve_scratch(x, h_room)

    m_taps = 16
    wh = wiener_hopf_oracle(d, x, M=m_taps)
    h_pad = np.zeros(m_taps, dtype=np.float64)
    h_pad[: len(h_room)] = h_room

    assert float(np.linalg.norm(wh["w_opt"] - h_pad)) < 1e-2
    assert float(wh["eigenvalue_spread"]) >= 1.0
    assert float(wh["j_min"]) >= -1e-9

    sd = steepest_descent(
        R=wh["R"],
        p=wh["p"],
        mu=0.25 * float(wh["mu_max_sd"]),
        n_iters=200,
        sigma_d2=float(wh["sigma_d2"]),
    )
    assert sd["j_curve"][-1] < sd["j_curve"][0]
    assert abs(float(sd["j_curve"][-1]) - float(wh["j_min"])) < 1e-3
    assert float(np.linalg.norm(sd["w_final"] - wh["w_opt"])) < 1e-2


def test_fir_hamming_group_delay_alignment_trap() -> None:
    """Order-100 FIR Hamming has M/2=50 delay; aligned SNR exceeds unaligned SNR by > 10 dB."""
    fs = 16000
    t = np.arange(fs, dtype=np.float64) / float(fs)
    speech_band = 0.6 * np.sin(2.0 * np.pi * 1000.0 * t) + 0.3 * np.sin(2.0 * np.pi * 1800.0 * t)

    taps, gd = design_fir_hamming_bandpass(order=100, lowcut=300.0, highcut=3400.0, fs=fs)
    info = analyze_fir_filter(taps, fs=fs)
    assert gd == 50
    assert info["group_delay_samples"] == 50

    y_fir = apply_fir_hamming(speech_band, taps)
    snr_unaligned = compute_snr(speech_band, y_fir, start_idx=200, delay_samples=0)
    snr_aligned = compute_snr(speech_band, y_fir, start_idx=200, delay_samples=gd)
    assert snr_aligned > snr_unaligned + 10.0


def test_noncausal_shift_failure_mode() -> None:
    """When primary leads reference (noncausal_shift=4), NLMS steady-state SNR drops by > 6 dB."""
    fs = 16000
    s, x = _make_speech_and_noise(fs=fs, duration_sec=2.0)
    h_room = get_room_ir("medium")

    scen_causal = build_anc_scenario(s, x, h_room, target_snr_db=0.0, noncausal_shift=0)
    scen_noncausal = build_anc_scenario(s, x, h_room, target_snr_db=0.0, noncausal_shift=4)

    res_causal = nlms_anc(scen_causal["d"], scen_causal["x"], M=32, mu_norm=0.08)
    res_noncausal = nlms_anc(scen_noncausal["d"], scen_noncausal["x"], M=32, mu_norm=0.08)

    snr_causal = compute_snr(scen_causal["s"], res_causal["e"], start_idx=fs // 2)
    snr_noncausal = compute_snr(scen_noncausal["s"], res_noncausal["e"], start_idx=fs // 2)
    assert snr_causal > snr_noncausal + 6.0
