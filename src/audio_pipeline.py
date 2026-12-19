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

ROOM_IR_PRESETS: dict[str, tuple[float, ...]] = {
    "short": (0.0, 0.8, -0.3, 0.1),
    "medium": (0.0, 0.0, 0.75, -0.35, 0.20, -0.10, 0.05),
    "echo": (0.0, 0.0, 0.7, 0.0, -0.4, 0.0, 0.25, -0.12, 0.06),
}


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
    if not isinstance(preset, str):
        raise ValueError(f"preset must be a string, got {type(preset).__name__}.")

    key = preset.strip().lower()
    if key not in ROOM_IR_PRESETS:
        valid = ", ".join(sorted(ROOM_IR_PRESETS))
        raise ValueError(f"Unknown room IR preset {preset!r}. Expected one of: {valid}.")

    return np.array(ROOM_IR_PRESETS[key], dtype=np.float64)


def apply_power_surge(
    x: np.ndarray,
    fs: int,
    t_start: float,
    t_end: float,
    gain: float = 6.0,
) -> np.ndarray:
    """Multiply signal x by gain over the interval [t_start, t_end] seconds."""
    if fs <= 0:
        raise ValueError(f"fs must be positive, got {fs}.")
    if t_end < t_start:
        raise ValueError(f"t_end ({t_end}) must be >= t_start ({t_start}).")

    y = np.array(x, dtype=np.float64, copy=True).ravel()
    n_samples = y.shape[0]

    i_start = max(0, min(n_samples, int(round(t_start * fs))))
    i_end = max(0, min(n_samples, int(round(t_end * fs))))

    if i_end > i_start:
        y[i_start:i_end] *= float(gain)

    return y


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
    s_arr = np.asarray(s, dtype=np.float64).ravel()
    x_arr = np.asarray(x_ref, dtype=np.float64).ravel()
    h_arr = np.array(h_room, dtype=np.float64, copy=True).ravel()

    # Align speech and reference noise to their common minimum length
    min_len = min(s_arr.shape[0], x_arr.shape[0])
    s_aligned = np.ascontiguousarray(s_arr[:min_len], dtype=np.float64)
    x_ref_aligned = np.ascontiguousarray(x_arr[:min_len], dtype=np.float64)

    # Simulate room acoustic path before SNR scaling
    v1_raw = convolve_scratch(x_ref_aligned, h_arr)

    s_power = float(np.sum(s_aligned * s_aligned))
    v1_power = float(np.sum(v1_raw * v1_raw))

    if v1_power == 0.0:
        alpha = 0.0
    elif s_power == 0.0:
        alpha = 1.0
    else:
        snr_linear = 10.0 ** (float(target_snr_db) / 10.0)
        alpha = math.sqrt(s_power / (v1_power * snr_linear))

    # Scale noise source by alpha so v1 = convolve_scratch(alpha * x_ref, h_room)
    # preserves h_room as the exact optimal weight vector at every target SNR.
    x_noise = alpha * x_ref_aligned
    v1 = alpha * v1_raw
    d = s_aligned + v1
    x = x_noise + float(crosstalk_ratio) * s_aligned

    return {
        "d": d,
        "x": x,
        "v1": v1,
        "s": s_aligned,
        "h_room": h_arr,
        "alpha": float(alpha),
    }
