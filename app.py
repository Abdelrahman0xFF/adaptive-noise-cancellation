"""Module 5: Interactive Streamlit DSP Studio for Adaptive Noise Cancellation.

Base UI scaffold with sidebar control groups and 4 tabs. Core DSP logic will be wired
once Modules 1-4 are implemented.
"""

from __future__ import annotations

import streamlit as st


def main() -> None:
    """Render the Adaptive Noise Cancellation DSP Studio base layout."""
    st.set_page_config(
        page_title="DSP Studio — Adaptive Noise Cancellation",
        layout="wide",
    )

    st.title("Adaptive Noise Cancellation Studio (LMS / NLMS vs. Classical IIR)")
    st.caption("Project scaffold initialized — awaiting core DSP module implementations.")

    with st.sidebar:
        st.header("Configuration")
        st.radio(
            "Operating Mode",
            options=["Simulated Benchmark Mode", "Real Dual-Mic Mode"],
            index=0,
        )

        st.subheader("Noise & Acoustic Path")
        st.selectbox(
            "Noise Scenario",
            options=["In-Band Hum", "Wideband Fan", "Non-Stationary Power Surge"],
        )
        st.slider("Input SNR (dB)", min_value=-5.0, max_value=15.0, value=0.0, step=1.0)
        st.slider("Crosstalk (%)", min_value=0, max_value=30, value=0, step=1)
        st.selectbox("Room IR Preset", options=["short", "medium", "echo"], index=1)

        st.subheader("Classical Butterworth SOS Filter")
        auto_order = st.checkbox("Auto Order (buttord)", value=False)
        st.slider(
            "Manual Filter Order",
            min_value=1,
            max_value=8,
            value=4,
            disabled=auto_order,
        )
        st.radio("Filtering Mode", options=["Zero-Phase (sosfiltfilt)", "Causal (sosfilt)"])

        st.subheader("Adaptive Filters (LMS / NLMS)")
        st.slider("Filter Length M", min_value=4, max_value=128, value=32, step=4)
        st.number_input("LMS Step Size (mu)", min_value=1e-5, max_value=1.0, value=0.01, format="%.5f")
        st.slider("NLMS Step Size (mu_norm)", min_value=0.05, max_value=1.8, value=0.5, step=0.05)

    tab_audio, tab_stft, tab_classical, tab_adaptive = st.tabs(
        [
            "Audio & Waveforms",
            "STFT Spectrograms",
            "Classical Filter Lab",
            "LMS vs NLMS Lab",
        ]
    )

    with tab_audio:
        st.info("Audio players, WAV downloads, and synchronized waveforms will appear here.")

    with tab_stft:
        st.info("4-panel STFT spectrograms and window leakage comparison will appear here.")

    with tab_classical:
        st.info("Butterworth SOS frequency response and pole-zero stability plot will appear here.")

    with tab_adaptive:
        st.info("EMSE/MSD learning curves, tap weights comparison, metrics table, and 300 DPI export will appear here.")


if __name__ == "__main__":
    main()
