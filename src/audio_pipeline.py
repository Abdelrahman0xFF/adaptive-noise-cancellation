"""Module 1: Audio I/O, from-scratch convolution, Room IR, and ANC scenario synthesis.

Conventions:
    - Audio format: 1D np.ndarray, dtype=np.float64, mono, fs=16000 Hz, normalized to [-1.0, 1.0].
    - ``convolve_scratch`` MUST be implemented using core NumPy operations only
      (no ``np.convolve`` or ``scipy.signal.convolve``).
    - TODO: Add built-in synthetic fallback sample generators (speech-like formant/chirp,
      in-band 600 Hz hum, wideband fan noise, non-stationary power surge).
"""

from __future__ import annotations

import numpy as np


def load_audio(path: str, target_fs: int = 16000) -> tuple[np.ndarray, int]:
    """Load a .wav file as mono float64, resample to target_fs, and normalize to [-1, 1]."""
    raise NotImplementedError("load_audio is not implemented yet.")


def convolve_scratch(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Compute causal linear convolution (length len(x)) from scratch using core NumPy."""
    raise NotImplementedError("convolve_scratch is not implemented yet.")


def get_room_ir(preset: str = "medium") -> np.ndarray:
    """Return a room acoustic impulse response preset ('short', 'medium', or 'echo')."""
    raise NotImplementedError("get_room_ir is not implemented yet.")


def apply_power_surge(
    x: np.ndarray,
    fs: int,
    t_start: float,
    t_end: float,
    gain: float = 6.0,
) -> np.ndarray:
    """Multiply signal x by gain over the interval [t_start, t_end] seconds."""
    raise NotImplementedError("apply_power_surge is not implemented yet.")


def build_anc_scenario(
    s: np.ndarray,
    x_ref: np.ndarray,
    h_room: np.ndarray,
    target_snr_db: float = 0.0,
    crosstalk_ratio: float = 0.0,
) -> dict:
    """Synthesize an ANC scenario with controlled SNR mixing and optional crosstalk.

    Returns:
        dict with keys: {"d", "x", "v1", "s", "h_room", "alpha"}.
    """
    raise NotImplementedError("build_anc_scenario is not implemented yet.")
