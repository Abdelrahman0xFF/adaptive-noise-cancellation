"""Module 1: Audio I/O, from-scratch convolution, Room IR, and ANC scenario synthesis.

Conventions:
    - Audio format: 1D np.ndarray, dtype=np.float64, mono, fs=16000 Hz, normalized to [-1.0, 1.0].
    - ``convolve_scratch`` MUST be implemented using core NumPy operations only
      (no ``np.convolve`` or ``scipy.signal.convolve``).
    - TODO: Add built-in synthetic fallback sample generators (speech-like formant/chirp,
      in-band 600 Hz hum, wideband fan noise, non-stationary power surge).
"""

from __future__ import annotations

import math

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def load_audio(path: str, target_fs: int = 16000) -> tuple[np.ndarray, int]:
    """Load a .wav file as mono float64, resample to target_fs, and normalize to [-1, 1]."""
    if target_fs <= 0:
        raise ValueError(f"target_fs must be positive, got {target_fs}.")

    data, orig_fs = sf.read(path, dtype="float64", always_2d=False)
    audio = np.asarray(data, dtype=np.float64)

    # Convert stereo / multi-channel audio (N, C) to mono (N,)
    if audio.ndim > 1:
        audio = np.mean(audio, axis=1)
    audio = np.ascontiguousarray(audio.ravel(), dtype=np.float64)

    # Polyphase resampling if source sample rate differs from target_fs
    orig_fs_int = int(orig_fs)
    target_fs_int = int(target_fs)
    if orig_fs_int != target_fs_int and audio.size > 0:
        gcd = math.gcd(target_fs_int, orig_fs_int)
        up = target_fs_int // gcd
        down = orig_fs_int // gcd
        audio = np.asarray(resample_poly(audio, up, down), dtype=np.float64)

    # Peak-normalize to [-1.0, 1.0] (safely handling silent signals)
    if audio.size > 0:
        peak = float(np.max(np.abs(audio)))
        if peak > 0.0:
            audio = audio / peak

    return audio, target_fs_int


def convolve_scratch(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Compute causal linear convolution (length len(x)) from scratch using core NumPy."""
    x_arr = np.asarray(x, dtype=np.float64).ravel()
    h_arr = np.asarray(h, dtype=np.float64).ravel()

    n_samples = x_arr.shape[0]
    n_taps = h_arr.shape[0]
    y = np.zeros(n_samples, dtype=np.float64)

    if n_samples == 0 or n_taps == 0:
        return y

    limit = min(n_taps, n_samples)
    for k in range(limit):
        hk = h_arr[k]
        if hk != 0.0:
            y[k:] += hk * x_arr[: n_samples - k]

    return y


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
