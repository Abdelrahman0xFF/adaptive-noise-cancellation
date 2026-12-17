"""Module 2: STFT analysis, spectral window leakage demo, and Butterworth SOS bandpass filter.

Conventions:
    - Always use Second-Order Sections (output='sos', sosfreqz, sos2zpk, sosfiltfilt, sosfilt).
    - A bandpass filter of order N produces 2N poles and 2N zeros.
"""

from __future__ import annotations

import numpy as np


def compute_stft(
    sig: np.ndarray,
    fs: int = 16000,
    n_fft: int = 512,
    hop: int = 256,
    window: str = "hann",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute STFT magnitude spectrum in dB using a COLA periodic window and rfft."""
    raise NotImplementedError("compute_stft is not implemented yet.")


def window_leakage_demo(
    fs: int = 16000,
    f0: float = 1025.0,
    N: int = 256,
) -> dict:
    """Compare Rectangular, Hann, and Blackman FFTs on a non-integer-cycle sine wave."""
    raise NotImplementedError("window_leakage_demo is not implemented yet.")


def compute_auto_order(
    fs: int = 16000,
    wp: tuple[float, float] = (300.0, 3400.0),
    ws: tuple[float, float] = (100.0, 5000.0),
    gpass: float = 3.0,
    gstop: float = 30.0,
) -> tuple[int, np.ndarray]:
    """Compute minimum Butterworth bandpass order and natural frequencies via buttord."""
    raise NotImplementedError("compute_auto_order is not implemented yet.")


def design_bandpass_sos(
    order: int = 4,
    lowcut: float = 300.0,
    highcut: float = 3400.0,
    fs: int = 16000,
) -> np.ndarray:
    """Design a variable-order (1..8) Butterworth bandpass filter in SOS form."""
    raise NotImplementedError("design_bandpass_sos is not implemented yet.")


def analyze_filter(sos: np.ndarray, fs: int = 16000) -> dict:
    """Analyze SOS frequency response, poles/zeros, and BIBO stability.

    Returns:
        dict with keys:
            {"freqs", "mag_db", "phase_deg", "zeros", "poles", "max_pole_mag", "is_stable"}.
    """
    raise NotImplementedError("analyze_filter is not implemented yet.")


def apply_classical_filter(
    x: np.ndarray,
    sos: np.ndarray,
    zero_phase: bool = True,
) -> np.ndarray:
    """Filter signal x with an SOS filter using sosfiltfilt (zero-phase) or sosfilt (causal)."""
    raise NotImplementedError("apply_classical_filter is not implemented yet.")
