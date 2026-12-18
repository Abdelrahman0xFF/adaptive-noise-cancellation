"""Module 5: Interactive Streamlit DSP Studio for Adaptive Noise Cancellation.

Compares Classical Butterworth IIR Bandpass (SOS), Standard Widrow LMS, and
Normalized LMS (NLMS) across Simulated Benchmark and Real Dual-Mic modes.
"""

from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from scipy.io import wavfile

from src import DEFAULT_FS
from src.audio_pipeline import (
    apply_power_surge,
    build_anc_scenario,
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
    wiener_hopf_oracle,
)
from src.nlms_and_benchmark import (
    compute_blind_nr,
    compute_emse_curve_db,
    compute_msd_curve_db,
    compute_snr,
    evaluate_single_run,
    nlms_anc,
)


# ---------------------------------------------------------------------------
# Cached I/O, Synthetic Generators & DSP Pipeline Helpers
# ---------------------------------------------------------------------------


@st.cache_data(show_spinner=False)
def _load_uploaded_wav(file_bytes: bytes, target_fs: int = DEFAULT_FS) -> tuple[np.ndarray, int]:
    """Persist uploaded WAV bytes to a temp file and load via Module 1's load_audio."""
    tmp_path = ""
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
            tmp.write(file_bytes)
            tmp_path = tmp.name
        return load_audio(tmp_path, target_fs=target_fs)
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)


@st.cache_data(show_spinner=False)
def _generate_synthetic_inputs(
    scenario_name: str,
    fs: int = DEFAULT_FS,
    duration_sec: float = 3.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate deterministic fallback speech-like signal and scenario noise."""
    n_samples = int(round(fs * duration_sec))
    t = np.arange(n_samples, dtype=np.float64) / float(fs)

    # Speech-like modulated harmonic/chirp signal inside 300-3400 Hz
    f0 = 160.0 + 30.0 * np.sin(2.0 * np.pi * 1.5 * t)
    phase = 2.0 * np.pi * np.cumsum(f0) / float(fs)
    speech_raw = (
        0.7 * np.sin(2.0 * phase)
        + 0.9 * np.sin(3.0 * phase)
        + 0.6 * np.sin(5.0 * phase)
        + 0.35 * np.sin(8.0 * phase)
        + 0.2 * np.sin(12.0 * phase)
    )
    envelope = np.zeros(n_samples, dtype=np.float64)
    for center in np.linspace(0.3, duration_sec - 0.3, 6):
        envelope += np.exp(-0.5 * ((t - center) / 0.12) ** 2)
    envelope = np.clip(envelope, 0.04, 1.0)
    speech = speech_raw * envelope
    speech -= np.mean(speech)
    speech = 0.5 * speech / max(float(np.max(np.abs(speech))), 1e-12)

    rng = np.random.default_rng(42)
    if scenario_name == "In-Band Hum":
        # 600 Hz in-band hum + light broadband floor
        noise_ref = 0.35 * np.sin(2.0 * np.pi * 600.0 * t) + 0.05 * rng.standard_normal(n_samples)
    elif scenario_name == "Wideband Fan":
        # 1-pole colored broadband fan noise + white floor
        white = rng.standard_normal(n_samples)
        colored = np.zeros(n_samples, dtype=np.float64)
        for n in range(1, n_samples):
            colored[n] = 0.65 * colored[n - 1] + 0.76 * white[n]
        noise_ref = 0.7 * colored + 0.3 * rng.standard_normal(n_samples)
    else:
        # Non-Stationary Power Surge: 6x amplitude surge over [1.2, 2.0] s
        base_noise = 0.2 * rng.standard_normal(n_samples)
        noise_ref = apply_power_surge(base_noise, fs=fs, t_start=1.2, t_end=2.0, gain=6.0)

    noise_ref = np.asarray(noise_ref, dtype=np.float64)
    noise_ref -= np.mean(noise_ref)
    peak = float(np.max(np.abs(noise_ref)))
    if peak > 1e-12:
        noise_ref = 0.4 * noise_ref / peak

    return speech.astype(np.float64), noise_ref.astype(np.float64)


@st.cache_data(show_spinner=False)
def _run_classical_pipeline(
    d: np.ndarray,
    fs: int,
    auto_order: bool,
    manual_order: int,
    lowcut: float,
    highcut: float,
    zero_phase: bool,
) -> dict[str, Any]:
    """Design, analyze, and apply the classical Butterworth SOS bandpass filter."""
    if auto_order:
        ws = (max(20.0, lowcut * 0.5), min(float(fs) / 2.0 - 100.0, highcut * 1.4))
        order, sos = compute_auto_order(fs=fs, wp=(lowcut, highcut), ws=ws)
        used_order = int(order)
    else:
        used_order = int(manual_order)
        sos = design_bandpass_sos(order=used_order, lowcut=lowcut, highcut=highcut, fs=fs)

    analysis = analyze_filter(sos, fs=fs)
    y_classical = apply_classical_filter(d, sos, zero_phase=zero_phase)
    fir_taps, fir_gd = design_fir_hamming_bandpass(order=100, lowcut=lowcut, highcut=highcut, fs=fs)
    fir_analysis = analyze_fir_filter(fir_taps, fs=fs)
    y_fir = apply_fir_hamming(d, fir_taps)
    return {
        "order": used_order,
        "sos": sos,
        "analysis": analysis,
        "y_classical": np.asarray(y_classical, dtype=np.float64),
        "fir_taps": fir_taps,
        "fir_group_delay": fir_gd,
        "fir_analysis": fir_analysis,
        "y_fir": np.asarray(y_fir, dtype=np.float64),
    }


@st.cache_data(show_spinner=False)
def _run_adaptive_pipeline(
    d: np.ndarray,
    x: np.ndarray,
    m_taps: int,
    mu_lms: float,
    mu_norm: float,
    leakage: float,
) -> dict[str, Any]:
    """Compute Wiener-Hopf, Steepest Descent, LMS bounds, and run LMS and NLMS."""
    bounds = compute_lms_bounds(x, M=m_taps)
    wh_res = wiener_hopf_oracle(d, x, M=m_taps)
    mu_sd = 0.25 * float(wh_res["mu_max_sd"])
    sd_res = steepest_descent(
        R=wh_res["R"],
        p=wh_res["p"],
        mu=mu_sd,
        n_iters=200,
        sigma_d2=float(wh_res["sigma_d2"]),
    )
    lms_res = lms_anc(d, x, M=m_taps, mu=mu_lms, record_stride=64)
    nlms_res = nlms_anc(
        d,
        x,
        M=m_taps,
        mu_norm=mu_norm,
        eps=1e-6,
        leakage=leakage,
        record_stride=64,
    )
    return {
        "bounds": bounds,
        "wiener": wh_res,
        "steepest": sd_res,
        "lms": lms_res,
        "nlms": nlms_res,
    }


@st.cache_data(show_spinner=False)
def _cached_stft(sig: np.ndarray, fs: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return compute_stft(sig, fs=fs, n_fft=512, hop=256, window="hann")


@st.cache_data(show_spinner=False)
def _cached_window_leakage(fs: int) -> dict[str, Any]:
    return window_leakage_demo(fs=fs, f0=1025.0, N=256)


def _array_to_wav_bytes(sig: np.ndarray, fs: int) -> bytes:
    """Convert a float64 mono signal to 16-bit PCM WAV bytes for playback/download."""
    arr = np.nan_to_num(np.asarray(sig, dtype=np.float64), nan=0.0, posinf=1.0, neginf=-1.0)
    peak = float(np.max(np.abs(arr))) if arr.size > 0 else 0.0
    if peak > 0.99:
        arr = arr * (0.99 / peak)
    pcm = np.int16(np.round(np.clip(arr, -1.0, 1.0) * 32767.0))
    buf = io.BytesIO()
    wavfile.write(buf, int(fs), pcm)
    return buf.getvalue()


def _figure_to_png_bytes(fig: plt.Figure, dpi: int = 300) -> bytes:
    """Render a matplotlib figure to PNG bytes at the specified DPI."""
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=dpi, bbox_inches="tight")
    buf.seek(0)
    return buf.getvalue()


# ---------------------------------------------------------------------------
# Main Streamlit Studio
# ---------------------------------------------------------------------------


def main() -> None:
    """Render the Adaptive Noise Cancellation DSP Studio."""
    st.set_page_config(
        page_title="DSP Studio — Adaptive Noise Cancellation",
        layout="wide",
    )

    st.title("Adaptive Noise Cancellation Studio (LMS / NLMS vs. Classical IIR)")
    st.caption(
        "Interactive DSP workbench comparing Classical Butterworth SOS filtering "
        "against from-scratch Widrow LMS and Normalized LMS (NLMS)."
    )

    fs = DEFAULT_FS

    # --- Sidebar Configuration ---
    with st.sidebar:
        st.header("Configuration")
        mode = st.radio(
            "Operating Mode",
            options=["Simulated Benchmark Mode", "Real Dual-Mic Mode"],
            index=0,
        )

        if mode == "Simulated Benchmark Mode":
            st.subheader("Audio & Noise Scenario")
            clean_upload = st.file_uploader("Optional clean.wav", type=["wav"], key="clean_wav")
            noise_upload = st.file_uploader("Optional noise.wav", type=["wav"], key="noise_wav")
            scenario_name = st.selectbox(
                "Noise Scenario (fallback)",
                options=["In-Band Hum", "Wideband Fan", "Non-Stationary Power Surge"],
                index=0,
            )
            target_snr_db = st.slider("Input SNR (dB)", min_value=-5.0, max_value=15.0, value=0.0, step=1.0)
            crosstalk_pct = st.slider("Crosstalk (%)", min_value=0, max_value=30, value=0, step=1)
            noncausal_shift = st.slider("Non-Causal Shift (samples)", min_value=0, max_value=10, value=0, step=1)
            room_preset = st.selectbox("Room IR Preset", options=["short", "medium", "echo"], index=1)
        else:
            st.subheader("Real Dual-Mic Recordings")
            primary_upload = st.file_uploader("Primary Mic (primary.wav)", type=["wav"], key="primary_wav")
            ref_upload = st.file_uploader("Reference Mic (reference.wav)", type=["wav"], key="ref_wav")

        st.subheader("Classical Butterworth SOS Filter")
        auto_order = st.checkbox("Auto Order (buttord)", value=False)
        manual_order = st.slider(
            "Manual Filter Order",
            min_value=1,
            max_value=8,
            value=4,
            disabled=auto_order,
        )
        lowcut_hz, highcut_hz = st.slider(
            "Passband Cutoffs (Hz)",
            min_value=100.0,
            max_value=7500.0,
            value=(300.0, 3400.0),
            step=50.0,
        )
        filtering_mode = st.radio(
            "Filtering Mode",
            options=["Zero-Phase (sosfiltfilt)", "Causal (sosfilt)"],
            index=0,
        )
        zero_phase = filtering_mode.startswith("Zero-Phase")

        st.subheader("Adaptive Filters (LMS / NLMS)")
        m_taps = st.slider("Filter Length M", min_value=4, max_value=128, value=32, step=4)
        mu_lms = st.number_input(
            "LMS Step Size (mu)",
            min_value=1e-5,
            max_value=1.0,
            value=0.005,
            format="%.5f",
        )
        mu_norm = st.slider("NLMS Step Size (mu_norm)", min_value=0.05, max_value=1.8, value=0.5, step=0.05)
        nlms_leakage = st.slider("NLMS Leakage (gamma)", min_value=0.0, max_value=0.01, value=0.0, step=0.001, format="%.3f")
        bounds_placeholder = st.empty()

    # --- Execute DSP Pipeline (with graceful NotImplementedError handling for stubs) ---
    try:
        if mode == "Simulated Benchmark Mode":
            s_fallback, x_fallback = _generate_synthetic_inputs(scenario_name, fs=fs, duration_sec=3.0)
            if clean_upload is not None:
                s_sig, _ = _load_uploaded_wav(clean_upload.getvalue(), target_fs=fs)
            else:
                s_sig = s_fallback

            if noise_upload is not None:
                x_raw, _ = _load_uploaded_wav(noise_upload.getvalue(), target_fs=fs)
            else:
                x_raw = x_fallback

            n_common = min(len(s_sig), len(x_raw))
            s_sig = s_sig[:n_common]
            x_raw = x_raw[:n_common]

            h_room = np.asarray(get_room_ir(room_preset), dtype=np.float64)
            scenario = build_anc_scenario(
                s=s_sig,
                x_ref=x_raw,
                h_room=h_room,
                target_snr_db=float(target_snr_db),
                crosstalk_ratio=float(crosstalk_pct) / 100.0,
                noncausal_shift=int(noncausal_shift),
            )
            d_sig = np.asarray(scenario["d"], dtype=np.float64)
            x_sig = np.asarray(scenario["x"], dtype=np.float64)
            v1_sig = np.asarray(scenario["v1"], dtype=np.float64)
            s_clean = np.asarray(scenario["s"], dtype=np.float64)
        else:
            if primary_upload is None or ref_upload is None:
                st.info("Upload both **primary.wav** and **reference.wav** in the sidebar to run Real Dual-Mic Mode.")
                return
            d_sig, _ = _load_uploaded_wav(primary_upload.getvalue(), target_fs=fs)
            x_sig, _ = _load_uploaded_wav(ref_upload.getvalue(), target_fs=fs)
            n_common = min(len(d_sig), len(x_sig))
            d_sig = d_sig[:n_common]
            x_sig = x_sig[:n_common]
            s_clean = None
            v1_sig = None
            h_room = None

        classical_res = _run_classical_pipeline(
            d=d_sig,
            fs=fs,
            auto_order=auto_order,
            manual_order=manual_order,
            lowcut=float(lowcut_hz),
            highcut=float(highcut_hz),
            zero_phase=zero_phase,
        )
        adaptive_res = _run_adaptive_pipeline(
            d=d_sig,
            x=x_sig,
            m_taps=int(m_taps),
            mu_lms=float(mu_lms),
            mu_norm=float(mu_norm),
            leakage=float(nlms_leakage),
        )
    except NotImplementedError as exc:
        st.warning(
            f"Core DSP modules (`src/*.py`) are not yet implemented: `{exc}`. "
            "Once Modules 1–4 are completed, all 4 studio tabs will populate automatically."
        )
        return

    bounds = adaptive_res["bounds"]
    wh_res = adaptive_res["wiener"]
    sd_res = adaptive_res["steepest"]
    lms_res = adaptive_res["lms"]
    nlms_res = adaptive_res["nlms"]
    y_classical = classical_res["y_classical"]
    y_fir = classical_res["y_fir"]
    fir_gd = int(classical_res["fir_group_delay"])
    fir_analysis = classical_res["fir_analysis"]

    # Live LMS stability indicator in sidebar
    with bounds_placeholder.container():
        mu_trace = float(bounds["mu_max_trace"])
        mu_eig = float(bounds["mu_max_eig"])
        st.caption(f"Trace bound: `{mu_trace:.5f}` | Eig bound: `{mu_eig:.5f}`")
        if mu_lms >= mu_eig:
            st.error(f"LMS mu ({mu_lms:.5f}) >= mu_max_eig ({mu_eig:.5f}): Likely to diverge!")
        elif mu_lms >= mu_trace:
            st.warning(f"LMS mu ({mu_lms:.5f}) >= mu_max_trace ({mu_trace:.5f}): Near instability.")
        else:
            st.success(f"LMS mu ({mu_lms:.5f}) is within safe stability bounds.")

    if bool(lms_res.get("diverged", False)):
        st.error(
            f"Standard LMS diverged at sample {lms_res.get('diverge_idx')}! "
            "Lower `mu` or compare with NLMS."
        )

    # --- 4 Interactive Tabs ---
    tab_audio, tab_stft, tab_classical, tab_adaptive = st.tabs(
        [
            "Audio & Waveforms",
            "STFT Spectrograms",
            "Classical Filter Lab",
            "LMS vs NLMS Lab",
        ]
    )

    # 1. Audio & Waveforms
    with tab_audio:
        st.subheader("Audio Playback & WAV Downloads")
        signals_to_show: list[tuple[str, np.ndarray, str]] = []
        if s_clean is not None:
            signals_to_show.append(("Clean Speech s[n]", s_clean, "clean.wav"))
        signals_to_show.extend(
            [
                ("Noisy Primary d[n]", d_sig, "noisy_primary.wav"),
                ("Classical IIR SOS", y_classical, "classical_sos.wav"),
                ("Standard LMS", np.asarray(lms_res["e"], dtype=np.float64), "lms_out.wav"),
                ("Normalized LMS (NLMS)", np.asarray(nlms_res["e"], dtype=np.float64), "nlms_out.wav"),
            ]
        )

        cols = st.columns(len(signals_to_show))
        for col, (label, sig_arr, fname) in zip(cols, signals_to_show):
            with col:
                st.markdown(f"**{label}**")
                wav_bytes = _array_to_wav_bytes(sig_arr, fs)
                st.audio(wav_bytes, format="audio/wav")
                st.download_button(
                    label=f"Download {fname}",
                    data=wav_bytes,
                    file_name=fname,
                    mime="audio/wav",
                    key=f"dl_{fname}",
                )

        st.subheader("Synchronized Time-Domain Waveforms")
        t_axis = np.arange(len(d_sig), dtype=np.float64) / float(fs)
        fig_wave, axes_w = plt.subplots(len(signals_to_show), 1, figsize=(11, 2.1 * len(signals_to_show)), sharex=True)
        if len(signals_to_show) == 1:
            axes_w = [axes_w]
        for ax, (label, sig_arr, _) in zip(axes_w, signals_to_show):
            safe_arr = np.clip(np.nan_to_num(sig_arr, nan=0.0, posinf=1.5, neginf=-1.5), -1.5, 1.5)
            ax.plot(t_axis, safe_arr, lw=0.7)
            ax.set_ylabel("Amp")
            ax.set_title(label, fontsize=10)
            ax.grid(True, alpha=0.3)
        axes_w[-1].set_xlabel("Time (s)")
        fig_wave.tight_layout()
        st.pyplot(fig_wave)
        plt.close(fig_wave)

    # 2. STFT Spectrograms
    with tab_stft:
        st.subheader("4-Panel STFT Spectrogram Comparison (Shared dB Colorbar)")
        panel_specs = [
            ("Clean Speech" if s_clean is not None else "Reference Mic x[n]", s_clean if s_clean is not None else x_sig),
            ("Noisy Primary d[n]", d_sig),
            ("Classical Butterworth SOS", y_classical),
            ("NLMS Output e[n]", np.asarray(nlms_res["e"], dtype=np.float64)),
        ]
        stft_panels = [(title, *_cached_stft(sig, fs)) for title, sig in panel_specs]
        all_specs = [spec for _, _, _, spec in stft_panels]
        vmax = float(max(np.max(s) for s in all_specs))
        vmin = max(vmax - 80.0, float(min(np.min(s) for s in all_specs)))

        fig_stft, axes_s = plt.subplots(2, 2, figsize=(12, 7.5), sharex=True, sharey=True)
        mesh = None
        for ax, (title, freqs_s, times_s, spec_db) in zip(axes_s.ravel(), stft_panels):
            mesh = ax.pcolormesh(times_s, freqs_s, spec_db, shading="auto", cmap="magma", vmin=vmin, vmax=vmax)
            ax.set_title(title)
            ax.set_ylabel("Frequency (Hz)")
        axes_s[1, 0].set_xlabel("Time (s)")
        axes_s[1, 1].set_xlabel("Time (s)")
        if mesh is not None:
            fig_stft.colorbar(mesh, ax=axes_s.ravel().tolist(), label="Magnitude (dB)")
        st.pyplot(fig_stft)
        plt.close(fig_stft)

        with st.expander("Window Leakage Comparison (Rectangular vs. Hann vs. Blackman)"):
            leak_data = _cached_window_leakage(fs)
            fig_leak, ax_leak = plt.subplots(figsize=(10, 4))
            freqs_l = np.asarray(leak_data["freqs_hz"], dtype=np.float64)
            spectra = leak_data["spectra_db"]
            for key_name, label in [
                ("rectangular", "Rectangular"),
                ("hann", "Hann"),
                ("blackman", "Blackman"),
            ]:
                if key_name in spectra:
                    ax_leak.plot(freqs_l, spectra[key_name], label=label, lw=1.2)
            ax_leak.set_title("Spectral Leakage on Non-Integer-Cycle Sine Wave (f0 = 1025 Hz)")
            ax_leak.set_xlabel("Frequency (Hz)")
            ax_leak.set_ylabel("Magnitude (dB)")
            ax_leak.set_xlim(0, min(3000.0, fs / 2.0))
            ax_leak.grid(True, alpha=0.3)
            ax_leak.legend()
            st.pyplot(fig_leak)
            plt.close(fig_leak)

    # 3. Classical Filter Lab
    with tab_classical:
        analysis = classical_res["analysis"]
        used_order = classical_res["order"]
        max_pole = float(analysis["max_pole_mag"])
        is_stable = bool(analysis["is_stable"])

        col_badge1, col_badge2, col_badge3 = st.columns(3)
        with col_badge1:
            if is_stable:
                st.success(f"STABLE (max |p| = {max_pole:.6f} < 1.0)")
            else:
                st.error(f"UNSTABLE (max |p| = {max_pole:.6f} >= 1.0)")
        with col_badge2:
            st.metric("Prototype / Bandpass Order", f"N={used_order} -> {2 * used_order}th-order")
        with col_badge3:
            st.metric("Poles / Zeros", f"{len(analysis['poles'])} poles / {len(analysis['zeros'])} zeros")

        fig_cls, (ax_mag, ax_phase, ax_pz) = plt.subplots(1, 3, figsize=(15, 4.5))

        freqs_c = np.asarray(analysis["freqs"], dtype=np.float64)
        ax_mag.plot(freqs_c, analysis["mag_db"], lw=1.6, color="C0", label=f"IIR Butterworth (Order {2 * used_order})")
        ax_mag.plot(
            fir_analysis["freqs"],
            fir_analysis["mag_db"],
            lw=1.4,
            linestyle="--",
            color="C2",
            label=f"FIR Hamming (Order 100, M/2={fir_gd})",
        )
        ax_mag.axvline(lowcut_hz, color="gray", linestyle=":", lw=0.9)
        ax_mag.axvline(highcut_hz, color="gray", linestyle=":", lw=0.9)
        ax_mag.set_title("Magnitude Response (IIR vs. FIR Hamming)")
        ax_mag.set_xlabel("Frequency (Hz)")
        ax_mag.set_ylabel("Magnitude (dB)")
        ax_mag.set_ylim(-80, 5)
        ax_mag.grid(True, alpha=0.3)
        ax_mag.legend(fontsize=8)

        ax_phase.plot(freqs_c, analysis["phase_deg"], lw=1.4, color="C1")
        ax_phase.set_title("Phase Response")
        ax_phase.set_xlabel("Frequency (Hz)")
        ax_phase.set_ylabel("Phase (deg)")
        ax_phase.grid(True, alpha=0.3)

        theta = np.linspace(0.0, 2.0 * np.pi, 512)
        ax_pz.plot(np.cos(theta), np.sin(theta), "k--", lw=1.0, alpha=0.6, label="Unit Circle")
        zeros = np.asarray(analysis["zeros"])
        poles = np.asarray(analysis["poles"])
        ax_pz.scatter(np.real(zeros), np.imag(zeros), marker="o", facecolors="none", edgecolors="C0", s=55, label="Zeros")
        ax_pz.scatter(np.real(poles), np.imag(poles), marker="x", color="C3", s=60, label="Poles")
        ax_pz.set_aspect("equal", adjustable="box")
        ax_pz.set_xlim(-1.3, 1.3)
        ax_pz.set_ylim(-1.3, 1.3)
        ax_pz.set_title("Z-Plane Pole-Zero Plot")
        ax_pz.set_xlabel("Real")
        ax_pz.set_ylabel("Imag")
        ax_pz.grid(True, alpha=0.3)
        ax_pz.legend(fontsize=8)

        fig_cls.tight_layout()
        st.pyplot(fig_cls)
        plt.close(fig_cls)

        if s_clean is not None:
            snr_fir_unaligned = compute_snr(s_clean, y_fir, start_idx=0, delay_samples=0)
            snr_fir_aligned = compute_snr(s_clean, y_fir, start_idx=0, delay_samples=fir_gd)
            st.subheader(f"FIR Group-Delay Alignment Trap (M/2 = {fir_gd} samples)")
            trap_c1, trap_c2, trap_c3 = st.columns(3)
            with trap_c1:
                st.metric("FIR Unaligned SNR (delay=0)", f"{snr_fir_unaligned:.2f} dB")
            with trap_c2:
                st.metric(f"FIR Aligned SNR (delay={fir_gd})", f"{snr_fir_aligned:.2f} dB")
            with trap_c3:
                st.metric("Alignment Gain", f"{snr_fir_aligned - snr_fir_unaligned:+.2f} dB")

    # 4. LMS vs NLMS Lab
    with tab_adaptive:
        st.subheader("Adaptive Convergence, Tap Weights & Benchmark Metrics")

        st.subheader("Wiener–Hopf & Steepest Descent Optimal Theory")
        th_c1, th_c2, th_c3, th_c4 = st.columns(4)
        with th_c1:
            st.metric("Theoretical Floor J_min", f"{wh_res['j_min']:.6f}")
        with th_c2:
            st.metric("Eigenvalue Spread chi(R)", f"{wh_res['eigenvalue_spread']:.2f}")
        with th_c3:
            st.metric("lambda_min / lambda_max", f"{wh_res['lambda_min']:.4f} / {wh_res['lambda_max']:.4f}")
        with th_c4:
            st.metric("SD Final J(200)", f"{sd_res['j_curve'][-1]:.6f}")

        if mode == "Simulated Benchmark Mode" and s_clean is not None and v1_sig is not None and h_room is not None:
            results_map = {
                "FIR Hamming (Unaligned Trap)": {"e": y_fir, "runtime_ms": 0.0, "delay_samples": 0},
                f"FIR Hamming (Aligned M/2={fir_gd})": {"e": y_fir, "runtime_ms": 0.0, "delay_samples": fir_gd},
                "Classical IIR SOS": {"e": y_classical, "runtime_ms": 0.0},
                "Wiener-Hopf Oracle": {"e": wh_res["e"], "runtime_ms": 0.0},
                "Standard LMS": lms_res,
                "NLMS": nlms_res,
            }
            metrics_df = evaluate_single_run(s_clean, d_sig, v1_sig, results_map, fs=fs, steady_sec=0.5)
            st.dataframe(metrics_df, use_container_width=True)

            emse_lms = compute_emse_curve_db(v1_sig, np.asarray(lms_res["y"], dtype=np.float64), smooth_win=400)
            emse_nlms = compute_emse_curve_db(v1_sig, np.asarray(nlms_res["y"], dtype=np.float64), smooth_win=400)
            msd_lms = compute_msd_curve_db(np.asarray(lms_res["w_history"], dtype=np.float64), h_room)
            msd_nlms = compute_msd_curve_db(np.asarray(nlms_res["w_history"], dtype=np.float64), h_room)

            fig_lab, (ax_sd, ax_emse, ax_msd, ax_w) = plt.subplots(1, 4, figsize=(19, 4.6))

            ax_sd.plot(sd_res["j_curve"], label="Steepest Descent J(k)", lw=1.4, color="C4")
            ax_sd.axhline(float(wh_res["j_min"]), color="k", linestyle="--", lw=1.1, label="Wiener J_min")
            ax_sd.set_title("Steepest Descent vs. J_min")
            ax_sd.set_xlabel("Iteration k")
            ax_sd.set_ylabel("MSE J(w)")
            ax_sd.grid(True, alpha=0.3)
            ax_sd.legend(fontsize=8)

            ax_emse.plot(np.arange(len(emse_lms)) / float(fs), emse_lms, label="LMS", lw=1.2)
            ax_emse.plot(np.arange(len(emse_nlms)) / float(fs), emse_nlms, label="NLMS", lw=1.2)
            ax_emse.set_title("Excess MSE (EMSE) Learning Curve")
            ax_emse.set_xlabel("Time (s)")
            ax_emse.set_ylabel("EMSE (dB)")
            ax_emse.grid(True, alpha=0.3)
            ax_emse.legend()

            t_msd_lms = np.asarray(lms_res["history_idx"], dtype=np.float64) / float(fs)
            t_msd_nlms = np.asarray(nlms_res["history_idx"], dtype=np.float64) / float(fs)
            ax_msd.plot(t_msd_lms[: len(msd_lms)], msd_lms, label="LMS", lw=1.2)
            ax_msd.plot(t_msd_nlms[: len(msd_nlms)], msd_nlms, label="NLMS", lw=1.2)
            ax_msd.set_title("Weight Misalignment (MSD)")
            ax_msd.set_xlabel("Time (s)")
            ax_msd.set_ylabel("MSD (dB)")
            ax_msd.grid(True, alpha=0.3)
            ax_msd.legend()

            taps_idx = np.arange(m_taps)
            h_pad = np.zeros(m_taps, dtype=np.float64)
            h_len = min(len(h_room), m_taps)
            h_pad[:h_len] = h_room[:h_len]
            ax_w.stem(taps_idx, h_pad, linefmt="k-", markerfmt="ko", basefmt=" ", label="True Room IR")
            ax_w.plot(taps_idx, wh_res["w_opt"], "D-", markersize=4, label="Wiener w*", alpha=0.8)
            ax_w.plot(taps_idx, lms_res["w_final"], "s--", markersize=4, label="LMS w_final")
            ax_w.plot(taps_idx, nlms_res["w_final"], "^:", markersize=5, label="NLMS w_final")
            ax_w.set_title(f"Final Tap Weights vs. Room IR (M={m_taps})")
            ax_w.set_xlabel("Tap Index")
            ax_w.set_ylabel("Weight Value")
            ax_w.grid(True, alpha=0.3)
            ax_w.legend(fontsize=8)

            fig_lab.tight_layout()
            st.pyplot(fig_lab)
        else:
            duration_s = len(d_sig) / float(fs)
            sil_start, sil_end = st.slider(
                "Speech-Absent Silence Window (s) for Blind Noise Reduction",
                min_value=0.0,
                max_value=float(round(duration_s, 2)),
                value=(0.0, min(0.5, float(round(duration_s, 2)))),
                step=0.05,
            )
            i0 = int(sil_start * fs)
            i1 = max(i0 + 1, int(sil_end * fs))
            sig_dur_ms = (len(d_sig) / float(fs)) * 1000.0
            dual_rows = [
                {
                    "Method": "Classical IIR SOS",
                    "Blind NR (dB)": compute_blind_nr(d_sig[i0:i1], y_classical[i0:i1]),
                    "Runtime (ms)": 0.0,
                    "RTF": 0.0,
                },
                {
                    "Method": "Standard LMS",
                    "Blind NR (dB)": compute_blind_nr(d_sig[i0:i1], np.asarray(lms_res["e"])[i0:i1]),
                    "Runtime (ms)": float(lms_res["runtime_ms"]),
                    "RTF": float(lms_res["runtime_ms"]) / max(sig_dur_ms, 1e-9),
                },
                {
                    "Method": "NLMS",
                    "Blind NR (dB)": compute_blind_nr(d_sig[i0:i1], np.asarray(nlms_res["e"])[i0:i1]),
                    "Runtime (ms)": float(nlms_res["runtime_ms"]),
                    "RTF": float(nlms_res["runtime_ms"]) / max(sig_dur_ms, 1e-9),
                    },
            ]
            st.dataframe(pd.DataFrame(dual_rows), use_container_width=True)

            fig_lab, ax_w = plt.subplots(figsize=(10, 4))
            taps_idx = np.arange(m_taps)
            ax_w.plot(taps_idx, lms_res["w_final"], "s--", markersize=4, label="LMS w_final")
            ax_w.plot(taps_idx, nlms_res["w_final"], "^:", markersize=5, label="NLMS w_final")
            ax_w.set_title(f"Adaptive Filter Final Tap Weights (M={m_taps})")
            ax_w.set_xlabel("Tap Index")
            ax_w.set_ylabel("Weight Value")
            ax_w.grid(True, alpha=0.3)
            ax_w.legend()
            fig_lab.tight_layout()
            st.pyplot(fig_lab)

        png_300dpi = _figure_to_png_bytes(fig_lab, dpi=300)
        col_exp1, col_exp2 = st.columns(2)
        with col_exp1:
            st.download_button(
                label="Download 300 DPI Figure (PNG)",
                data=png_300dpi,
                file_name="lms_vs_nlms_lab_300dpi.png",
                mime="image/png",
            )
        with col_exp2:
            if st.button("Save 300 DPI Figure to figures/"):
                out_dir = Path(__file__).resolve().parent / "figures"
                out_dir.mkdir(parents=True, exist_ok=True)
                out_path = out_dir / "lms_vs_nlms_lab_300dpi.png"
                out_path.write_bytes(png_300dpi)
                st.success(f"Saved to `{out_path}`")
        plt.close(fig_lab)


if __name__ == "__main__":
    main()
