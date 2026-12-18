"""Module 1: Audio I/O, from-scratch convolution, Room IR, and ANC scenario synthesis."""

from __future__ import annotations

import math

import numpy as np
import soundfile as sf
from scipy.signal import resample_poly


def load_audio(path: str, target_fs: int = 16000) -> tuple[np.ndarray, int]:
    """Load a .wav file as mono float64, resample to target_fs, and normalize to [-1, 1]."""
    data, fs_orig = sf.read(str(path), dtype="float64", always_2d=False)
    sig = np.asarray(data, dtype=np.float64)

    if sig.ndim > 1:
        sig = np.mean(sig, axis=1)

    sig = sig - np.mean(sig)

    if int(fs_orig) != int(target_fs):
        g = math.gcd(int(target_fs), int(fs_orig))
        up = int(target_fs) // g
        down = int(fs_orig) // g
        sig = resample_poly(sig, up, down).astype(np.float64)

    peak = float(np.max(np.abs(sig))) if sig.size > 0 else 0.0
    if peak > 1e-12:
        sig = sig / peak

    return np.ascontiguousarray(sig, dtype=np.float64), int(target_fs)


def convolve_scratch(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Compute causal linear convolution (length len(x)) from scratch using core NumPy."""
    x_arr = np.asarray(x, dtype=np.float64)
    h_arr = np.asarray(h, dtype=np.float64)
    n_samples = len(x_arr)
    n_taps = len(h_arr)
    y = np.zeros(n_samples, dtype=np.float64)

    if n_samples == 0 or n_taps == 0:
        return y

    h_rev = h_arr[::-1]
    for n in range(n_samples):
        k_len = min(n + 1, n_taps)
        x_slice = x_arr[n - k_len + 1 : n + 1]
        h_slice = h_rev[n_taps - k_len :]
        y[n] = float(np.dot(h_slice, x_slice))

    return y


def get_room_ir(preset: str = "medium") -> np.ndarray:
    """Return a room acoustic impulse response preset ('short', 'medium', or 'echo')."""
    presets = {
        "short": np.array([0.0, 0.8, -0.3, 0.1], dtype=np.float64),
        "medium": np.array([0.0, 0.0, 0.75, -0.35, 0.20, -0.10, 0.05], dtype=np.float64),
        "echo": np.array([0.0, 0.0, 0.7, 0.0, -0.4, 0.0, 0.25, -0.12, 0.06], dtype=np.float64),
    }
    if preset not in presets:
        raise ValueError(f"Unknown room IR preset {preset!r}. Expected one of {list(presets)}.")
    return presets[preset].copy()


def apply_power_surge(
    x: np.ndarray,
    fs: int,
    t_start: float,
    t_end: float,
    gain: float = 6.0,
) -> np.ndarray:
    """Multiply signal x by gain over the interval [t_start, t_end] seconds."""
    out = np.asarray(x, dtype=np.float64).copy()
    i_start = max(0, int(round(t_start * fs)))
    i_end = min(len(out), int(round(t_end * fs)))
    if i_end > i_start:
        out[i_start:i_end] *= float(gain)
    return out


def build_anc_scenario(
    s: np.ndarray,
    x_ref: np.ndarray,
    h_room: np.ndarray,
    target_snr_db: float = 0.0,
    crosstalk_ratio: float = 0.0,
    noncausal_shift: int = 0,
) -> dict:
    """Synthesize an ANC scenario with controlled SNR mixing, crosstalk, and optional non-causality.

    Returns:
        dict with keys: {"d", "x", "v1", "s", "h_room", "alpha"}.
    """
    s_arr = np.asarray(s, dtype=np.float64).copy()
    x_arr = np.asarray(x_ref, dtype=np.float64).copy()
    h_arr = np.asarray(h_room, dtype=np.float64).copy()

    n_len = min(len(s_arr), len(x_arr))
    s_arr = s_arr[:n_len]
    x_arr = x_arr[:n_len]

    v1_raw = convolve_scratch(x_arr, h_arr)
    if noncausal_shift > 0:
        v1_shifted = np.zeros_like(v1_raw)
        if noncausal_shift < n_len:
            v1_shifted[:-noncausal_shift] = v1_raw[noncausal_shift:]
        v1_raw = v1_shifted

    s_energy = float(np.sum(s_arr ** 2))
    v1_energy = float(np.sum(v1_raw ** 2))

    if s_energy > 0.0 and v1_energy > 0.0:
        alpha = math.sqrt(s_energy / (v1_energy * (10.0 ** (float(target_snr_db) / 10.0))))
    else:
        alpha = 1.0

    v1 = alpha * v1_raw
    x_scaled = alpha * x_arr
    x_out = x_scaled + float(crosstalk_ratio) * s_arr
    d_out = s_arr + v1

    return {
        "d": d_out,
        "x": x_out,
        "v1": v1,
        "s": s_arr,
        "h_room": h_arr,
        "alpha": float(alpha),
    }
