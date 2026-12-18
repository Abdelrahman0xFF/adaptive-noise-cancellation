"""Module 2: STFT analysis, window leakage demo, and Butterworth SOS bandpass filter.

Conventions:
    - Always use Second-Order Sections (output='sos', sosfreqz, sos2zpk,
      sosfiltfilt, sosfilt).
    - A bandpass filter of prototype order N produces 2N poles and 2N zeros.
    - Signals are 1D real ``numpy.ndarray`` objects converted safely to float64.
      Inputs are never modified in place.
    - Windows are periodic (DFT-even), i.e. for length N and n = 0..N-1:

      * rectangular: w[n] = 1
      * Hann:        w[n] = 0.5 - 0.5*cos(2*pi*n/N)
      * Blackman:    w[n] = 0.42 - 0.5*cos(2*pi*n/N) + 0.08*cos(4*pi*n/N)

      The periodic Hann window with hop = N/2 satisfies COLA
      (sum_m w[n - m*N/2] = 1 over the overlapped region).
    - Magnitudes are converted to dB as ``20*log10(|X| + 1e-12)`` so that exact
      zeros never produce ``-inf``.
"""

from __future__ import annotations

import numpy as np
from scipy import signal

from .audio_pipeline import convolve_scratch

__all__ = [
    "compute_stft",
    "window_leakage_demo",
    "compute_auto_order",
    "design_bandpass_sos",
    "analyze_filter",
    "apply_classical_filter",
    "design_fir_hamming_bandpass",
    "apply_fir_hamming",
    "analyze_fir_filter",
]

_DB_EPS: float = 1e-12
_FREQZ_POINTS: int = 2048
_SUPPORTED_WINDOWS: tuple[str, ...] = ("rectangular", "hann", "blackman")
_LEAKAGE_MAIN_LOBE_BINS: dict[str, int] = {
    "rectangular": 1,
    "hann": 2,
    "blackman": 3,
}
_LEAKAGE_MIN_N: int = 8
_LEAKAGE_MIN_PAD: int = 4096


def _validate_positive_int(
    value: object,
    name: str,
    minimum: int = 1,
    maximum: int | None = None,
) -> int:
    """Validate an integer scalar within inclusive bounds and return a Python int."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        if maximum is None:
            raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
        raise ValueError(
            f"{name} must be an integer between {minimum} and {maximum}, got {value!r}."
        )
    ivalue = int(value)
    if ivalue < minimum or (maximum is not None and ivalue > maximum):
        if maximum is None:
            raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}.")
        raise ValueError(
            f"{name} must be an integer between {minimum} and {maximum}, got {value!r}."
        )
    return ivalue


def _validate_real_scalar(value: object, name: str) -> float:
    """Validate a finite real numeric scalar and return it as a Python float."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(
        value, (int, float, np.integer, np.floating)
    ):
        raise ValueError(f"{name} must be a real number, got {value!r}.")
    fvalue = float(value)
    if not np.isfinite(fvalue):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    return fvalue


def _as_signal(sig: object, name: str = "sig") -> np.ndarray:
    """Validate a 1D real, nonempty, finite signal and return a float64 array."""
    if sig is None:
        raise ValueError(f"{name} must be a 1D real numeric array, got None.")
    if isinstance(sig, np.ndarray) and np.iscomplexobj(sig):
        raise ValueError(f"{name} must be real-valued, got complex dtype {sig.dtype}.")
    try:
        raw = np.asarray(sig)
    except Exception as exc:  # pragma: no cover - defensive for exotic inputs
        raise ValueError(f"{name} could not be converted to an array: {exc}") from exc
    if raw.dtype.kind == "c":
        raise ValueError(f"{name} must be real-valued, got complex dtype {raw.dtype}.")
    if raw.dtype.kind not in "iuf":
        raise ValueError(
            f"{name} must contain real numeric values, got dtype {raw.dtype}."
        )
    try:
        arr = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} could not be converted to float64: {exc}") from exc
    if arr.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {arr.shape}.")
    if arr.size == 0:
        raise ValueError(f"{name} must be nonempty (length >= 1).")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} must contain only finite values (no NaN or Inf).")
    return arr


def _as_sos(sos: object) -> np.ndarray:
    """Validate SOS coefficients as a finite float64 array of shape (sections, 6)."""
    if sos is None:
        raise ValueError("sos must be a 2D numeric array of shape (n_sections, 6).")
    if isinstance(sos, np.ndarray) and np.iscomplexobj(sos):
        raise ValueError(f"sos must be real-valued, got complex dtype {sos.dtype}.")
    try:
        raw = np.asarray(sos)
    except Exception as exc:  # pragma: no cover - defensive for exotic inputs
        raise ValueError(f"sos could not be converted to an array: {exc}") from exc
    if raw.dtype.kind == "c":
        raise ValueError(f"sos must be real-valued, got complex dtype {raw.dtype}.")
    if raw.dtype.kind not in "iuf":
        raise ValueError(
            f"sos must contain real numeric values, got dtype {raw.dtype}."
        )
    try:
        arr = np.array(raw, dtype=np.float64, copy=True)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"sos could not be converted to float64: {exc}") from exc
    if arr.ndim != 2 or arr.shape[1] != 6:
        raise ValueError(
            "sos must be a 2D array with shape (n_sections, 6), "
            f"got shape {arr.shape}."
        )
    if arr.shape[0] < 1:
        raise ValueError("sos must contain at least one second-order section.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("sos must contain only finite values (no NaN or Inf).")
    if np.any(arr[:, 3] == 0.0):
        raise ValueError(
            "sos denominator coefficient a0 (column 3) must be nonzero in every section."
        )
    return arr


def _make_window(window: str, length: int) -> np.ndarray:
    """Return a periodic (DFT-even) window of ``length`` samples as float64."""
    if not isinstance(window, str):
        raise ValueError(
            f"window must be one of {_SUPPORTED_WINDOWS}, got {window!r}."
        )
    key = window.strip().lower()
    if key not in _SUPPORTED_WINDOWS:
        raise ValueError(
            f"Unsupported window {window!r}; choose from {_SUPPORTED_WINDOWS}."
        )
    n = np.arange(length, dtype=np.float64)
    if key == "rectangular":
        return np.ones(length, dtype=np.float64)
    if key == "hann":
        return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / length)
    # Periodic Blackman window.
    return (
        0.42
        - 0.5 * np.cos(2.0 * np.pi * n / length)
        + 0.08 * np.cos(4.0 * np.pi * n / length)
    )


def _validate_frequency_band(
    band: object,
    name: str,
    fs: int,
) -> tuple[float, float]:
    """Validate a (lowcut, highcut) pair in Hz for a bandpass specification."""
    try:
        raw = np.asarray(band)
    except Exception as exc:  # pragma: no cover - defensive for exotic inputs
        raise ValueError(f"{name} could not be converted to a 2-element array: {exc}") from exc
    if raw.dtype.kind not in "iuf":
        raise ValueError(
            f"{name} must be a 2-element real numeric sequence of frequencies in Hz."
        )
    if raw.ndim != 1 or raw.size != 2:
        raise ValueError(
            f"{name} must contain exactly two frequencies (low, high), got shape {raw.shape}."
        )
    try:
        bands = np.asarray(raw, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} could not be converted to float64: {exc}") from exc
    if not np.all(np.isfinite(bands)):
        raise ValueError(f"{name} frequencies must be finite, got {band!r}.")
    low, high = float(bands[0]), float(bands[1])
    if low <= 0.0:
        raise ValueError(f"{name}[0] (low frequency) must be > 0 Hz, got {low}.")
    if high <= low:
        raise ValueError(
            f"{name} must satisfy low < high (and low < high < fs/2), got ({low}, {high})."
        )
    nyquist = fs / 2.0
    if high >= nyquist:
        raise ValueError(
            f"{name}[1] (high frequency) must be below Nyquist frequency "
            f"({nyquist} Hz for fs={fs}), got {high}."
        )
    return low, high


def compute_stft(
    sig: np.ndarray,
    fs: int = 16000,
    n_fft: int = 512,
    hop: int = 256,
    window: str = "hann",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute a magnitude STFT spectrogram in dB using complete frames and rfft.

    Framing convention:
        - Only complete frames of ``n_fft`` samples are used; the signal is
          never zero-padded. Frame m starts at sample ``m * hop`` and covers
          samples ``[m*hop, m*hop + n_fft)``. If ``len(sig) < n_fft`` a
          ``ValueError`` is raised. An incomplete trailing tail is ignored.
        - The default periodic Hann window with ``hop = n_fft // 2`` (50%
          overlap) satisfies COLA: overlapping windows sum to one.
        - Each frame is multiplied by the periodic window and transformed with
          ``np.fft.rfft`` (no further normalization).
        - Magnitude in dB is ``20 * log10(|X| + 1e-12)`` (no window-sum
          normalization, no one-sided energy doubling).

    Args:
        sig: 1D real finite signal (converted to float64, never modified).
        fs: Sampling frequency in Hz (positive integer).
        n_fft: FFT/window length in samples (integer >= 2).
        hop: Frame hop in samples (integer with ``0 < hop <= n_fft``).
        window: Periodic window name: ``"hann"``, ``"rectangular"``, or
            ``"blackman"`` (case-insensitive).

    Returns:
        ``(freqs_hz, times_s, magnitude_db)`` where:
            - ``freqs_hz`` has shape ``(n_fft // 2 + 1,)`` in Hz via
              ``np.fft.rfftfreq(n_fft, 1/fs)``.
            - ``times_s`` has shape ``(n_frames,)`` and contains frame-center
              times ``(m*hop + n_fft/2) / fs`` in seconds.
            - ``magnitude_db`` has shape
              ``(n_fft // 2 + 1, n_frames)`` with frequency bins on axis 0 and
              time frames on axis 1, dtype float64, all finite.

    Raises:
        ValueError: If any parameter or the signal is invalid, or the signal is
            shorter than ``n_fft``.
    """
    sig_arr = _as_signal(sig, "sig")
    fs_i = _validate_positive_int(fs, "fs", minimum=1)
    n_fft_i = _validate_positive_int(n_fft, "n_fft", minimum=2)
    hop_i = _validate_positive_int(hop, "hop", minimum=1)
    if hop_i > n_fft_i:
        raise ValueError(f"hop must satisfy 0 < hop <= n_fft ({n_fft_i}), got {hop_i}.")
    win = _make_window(window, n_fft_i)
    if sig_arr.size < n_fft_i:
        raise ValueError(
            f"Signal length {sig_arr.size} is shorter than n_fft={n_fft_i}; "
            "compute_stft uses complete frames only and does not pad incomplete frames."
        )

    n_frames = 1 + (sig_arr.size - n_fft_i) // hop_i
    frames = np.lib.stride_tricks.sliding_window_view(sig_arr, n_fft_i)[::hop_i]
    windowed = frames * win[np.newaxis, :]
    spectrum = np.fft.rfft(windowed, n=n_fft_i, axis=1)
    magnitude = np.abs(spectrum)
    magnitude_db_frames_by_bins = 20.0 * np.log10(magnitude + _DB_EPS)

    freqs_hz = np.fft.rfftfreq(n_fft_i, d=1.0 / fs_i).astype(np.float64, copy=False)
    starts = np.arange(n_frames, dtype=np.float64) * hop_i
    times_s = (starts + n_fft_i / 2.0) / fs_i
    magnitude_db = np.ascontiguousarray(
        magnitude_db_frames_by_bins.T, dtype=np.float64
    )
    return freqs_hz, times_s, magnitude_db


def window_leakage_demo(
    fs: int = 16000,
    f0: float = 1025.0,
    N: int = 256,
) -> dict:
    """Compare Rectangular, Hann, and Blackman FFT leakage on a non-bin tone.

    A real sinusoid ``sin(2*pi*f0*n/fs)`` of length ``N`` (non-integer cycles
    for the default 1025 Hz, N=256, fs=16000: 16.4 cycles) is multiplied by
    each periodic window and transformed with a zero-padded one-sided rfft.
    The zero padding is to the next power of two >= ``max(4096, 16*N)``
    (4096 for the default N=256).

    Each magnitude spectrum is normalized to its own maximum and converted to
    dB via ``20*log10(normalized_magnitude + 1e-12)`` (peak ~= 0 dB). The
    reported peak sidelobe level is the maximum dB value outside a main-lobe
    exclusion region of +/-k original FFT bins (``k = 1`` rectangular, ``2``
    Hann, ``3`` Blackman), where one original bin is ``fs/N`` Hz. These widths
    correspond to the null-to-null main-lobe half-widths of the windows.

    Args:
        fs: Sampling frequency in Hz (positive integer).
        f0: Tone frequency in Hz with ``0 < f0 < fs/2``.
        N: Window/FFT length (integer >= 8).

    Returns:
        Dictionary with exactly these keys:
            - ``"freqs_hz"``: 1D float64 frequency axis in Hz (from rfftfreq
              of the zero-padded length).
            - ``"spectra_db"``: dict mapping ``"rectangular"``, ``"hann"``,
              ``"blackman"`` to 1D float64 dB spectra.
            - ``"sidelobe_levels_db"``: dict mapping the same window names to
              Python float peak sidelobe levels in dB.
            - ``"fs"``, ``"f0"``, ``"N"``: validated inputs.

    Raises:
        ValueError: Invalid ``fs``, ``f0``, or ``N``, or a sidelobe measurement
            region cannot be formed for the requested configuration.
    """
    fs_i = _validate_positive_int(fs, "fs", minimum=1)
    f0_f = _validate_real_scalar(f0, "f0")
    nyquist = fs_i / 2.0
    if not (0.0 < f0_f < nyquist):
        raise ValueError(f"f0 must satisfy 0 < f0 < fs/2 ({nyquist} Hz), got {f0_f}.")
    N_i = _validate_positive_int(N, "N", minimum=_LEAKAGE_MIN_N)

    n = np.arange(N_i, dtype=np.float64)
    tone = np.sin(2.0 * np.pi * f0_f * n / fs_i)

    target_pad = max(_LEAKAGE_MIN_PAD, 16 * N_i)
    n_pad = 1 << (target_pad - 1).bit_length()
    freqs_hz = np.fft.rfftfreq(n_pad, d=1.0 / fs_i).astype(np.float64, copy=False)
    original_bin_hz = fs_i / N_i

    spectra_db: dict[str, np.ndarray] = {}
    sidelobe_levels_db: dict[str, float] = {}
    for name in _SUPPORTED_WINDOWS:
        win = _make_window(name, N_i)
        spectrum = np.fft.rfft(tone * win, n=n_pad)
        magnitude = np.abs(spectrum)
        peak = float(np.max(magnitude))
        if peak <= 0.0:  # pragma: no cover - sin windowed by nonzero window
            raise ValueError("Input tone/window combination produced a zero spectrum.")
        normalized = magnitude / peak
        spectrum_db = 20.0 * np.log10(normalized + _DB_EPS)
        exclusion_hz = _LEAKAGE_MAIN_LOBE_BINS[name] * original_bin_hz
        outside_main_lobe = np.abs(freqs_hz - f0_f) > exclusion_hz
        if not np.any(outside_main_lobe):
            raise ValueError(
                f"N={N_i} with f0={f0_f} Hz and fs={fs_i} Hz leaves no frequency "
                "bins outside the main-lobe exclusion region for sidelobe measurement."
            )
        spectra_db[name] = np.asarray(spectrum_db, dtype=np.float64)
        sidelobe_levels_db[name] = float(np.max(spectrum_db[outside_main_lobe]))

    return {
        "freqs_hz": freqs_hz,
        "spectra_db": spectra_db,
        "sidelobe_levels_db": sidelobe_levels_db,
        "fs": fs_i,
        "f0": f0_f,
        "N": N_i,
    }


def compute_auto_order(
    fs: int = 16000,
    wp: tuple[float, float] = (300.0, 3400.0),
    ws: tuple[float, float] = (100.0, 5000.0),
    gpass: float = 3.0,
    gstop: float = 30.0,
) -> tuple[int, np.ndarray]:
    """Compute minimum Butterworth bandpass order and design its SOS filter.

    Uses ``scipy.signal.buttord(wp, ws, gpass, gstop, fs=fs)`` and then
    ``scipy.signal.butter(order, wn, btype="bandpass", output="sos", fs=fs)``.

    A bandpass filter of returned prototype order N has N SOS sections,
    2N poles, and 2N zeros.

    Args:
        fs: Sampling frequency in Hz (positive integer).
        wp: Passband edges ``(low, high)`` in Hz with
            ``ws[0] < wp[0] < wp[1] < ws[1]`` and ``wp[1] < fs/2``.
        ws: Stopband edges ``(low, high)`` in Hz with ``ws[1] < fs/2``.
        gpass: Maximum passband attenuation in dB (finite, > 0).
        gstop: Minimum stopband attenuation in dB (finite, > gpass).

    Returns:
        ``(order, sos)`` where ``order`` is the Python int Butterworth
        prototype order and ``sos`` is the float64 SOS array of shape
        ``(order, 6)``.

    Raises:
        ValueError: If any specification is malformed, out of range, or does
            not describe a valid bandpass problem.
    """
    fs_i = _validate_positive_int(fs, "fs", minimum=1)
    wp_low, wp_high = _validate_frequency_band(wp, "wp", fs_i)
    ws_low, ws_high = _validate_frequency_band(ws, "ws", fs_i)
    if not (ws_low < wp_low and wp_high < ws_high):
        raise ValueError(
            "Bandpass specifications must satisfy ws[0] < wp[0] < wp[1] < ws[1] "
            f"(stopband must surround passband); got wp=({wp_low}, {wp_high}), "
            f"ws=({ws_low}, {ws_high})."
        )
    gpass_f = _validate_real_scalar(gpass, "gpass")
    gstop_f = _validate_real_scalar(gstop, "gstop")
    if gpass_f <= 0.0:
        raise ValueError(f"gpass must be > 0 dB, got {gpass_f}.")
    if gstop_f <= 0.0:
        raise ValueError(f"gstop must be > 0 dB, got {gstop_f}.")
    if gstop_f <= gpass_f:
        raise ValueError(
            f"gstop ({gstop_f} dB) must be greater than gpass ({gpass_f} dB)."
        )

    order, wn = signal.buttord(
        (wp_low, wp_high),
        (ws_low, ws_high),
        gpass_f,
        gstop_f,
        fs=fs_i,
    )
    order_int = int(order)
    if order_int < 1:
        raise ValueError(
            "buttord did not return a positive filter order for the given specification."
        )
    sos = signal.butter(
        order_int,
        wn,
        btype="bandpass",
        output="sos",
        fs=fs_i,
    )
    sos_arr = np.asarray(sos, dtype=np.float64)
    if not np.all(np.isfinite(sos_arr)):
        raise ValueError("Designed SOS coefficients contain non-finite values.")
    return order_int, sos_arr


def design_bandpass_sos(
    order: int = 4,
    lowcut: float = 300.0,
    highcut: float = 3400.0,
    fs: int = 16000,
) -> np.ndarray:
    """Design a variable-order (1..8) Butterworth bandpass filter in SOS form.

    Uses ``scipy.signal.butter(order, [lowcut, highcut], btype="bandpass",
    output="sos", fs=fs)``. The resulting filter has ``order`` SOS sections,
    ``2*order`` poles, and ``2*order`` zeros.

    Args:
        order: Butterworth prototype order, integer in ``[1, 8]``.
        lowcut: Lower passband edge in Hz (finite, > 0).
        highcut: Upper passband edge in Hz with
            ``lowcut < highcut < fs/2``.
        fs: Sampling frequency in Hz (positive integer).

    Returns:
        Finite float64 SOS array of shape ``(order, 6)``.

    Raises:
        ValueError: If any design parameter is invalid.
    """
    fs_i = _validate_positive_int(fs, "fs", minimum=1)
    order_i = _validate_positive_int(order, "order", minimum=1, maximum=8)
    low = _validate_real_scalar(lowcut, "lowcut")
    high = _validate_real_scalar(highcut, "highcut")
    if low <= 0.0:
        raise ValueError(f"lowcut must be > 0 Hz, got {low}.")
    if low >= high:
        raise ValueError(
            f"Bandpass edges must satisfy lowcut < highcut, got lowcut={low}, highcut={high}."
        )
    nyquist = fs_i / 2.0
    if high >= nyquist:
        raise ValueError(
            f"highcut must be below Nyquist frequency ({nyquist} Hz for fs={fs_i}), got {high}."
        )

    sos = signal.butter(
        order_i,
        [low, high],
        btype="bandpass",
        output="sos",
        fs=fs_i,
    )
    sos_arr = np.asarray(sos, dtype=np.float64)
    if not np.all(np.isfinite(sos_arr)):
        raise ValueError("Designed SOS coefficients contain non-finite values.")
    return sos_arr


def analyze_filter(sos: np.ndarray, fs: int = 16000) -> dict:
    """Analyze SOS frequency response, pole-zero map, and BIBO stability.

    The frequency grid is 2048 equally spaced Hz values spanning
    ``[0, fs/2]`` inclusive. The complex response is evaluated with
    ``scipy.signal.sosfreqz`` on that grid; magnitude is returned as
    ``20*log10(|H| + 1e-12)`` dB and phase as unwrapped degrees via
    ``np.degrees(np.unwrap(np.angle(H)))``. Poles and zeros come from
    ``scipy.signal.sos2zpk``. Stability is the exact discrete-time BIBO
    condition ``np.all(np.abs(poles) < 1.0)``.

    Args:
        sos: Finite real SOS coefficient array of shape ``(n_sections, 6)``.
        fs: Sampling frequency in Hz (positive integer).

    Returns:
        Dictionary with exactly these keys:
            - ``"freqs"``: 1D float64 frequency grid in Hz, shape (2048,).
            - ``"mag_db"``: 1D float64 magnitude response in dB.
            - ``"phase_deg"``: 1D float64 unwrapped phase in degrees.
            - ``"zeros"``: 1D complex128 transmission zeros.
            - ``"poles"``: 1D complex128 system poles.
            - ``"max_pole_mag"``: float, ``max(abs(poles))``.
            - ``"is_stable"``: bool, ``np.all(np.abs(poles) < 1.0)``.

    Raises:
        ValueError: If ``sos`` or ``fs`` is invalid.
    """
    fs_i = _validate_positive_int(fs, "fs", minimum=1)
    sos_arr = _as_sos(sos)

    freqs_hz = np.linspace(0.0, fs_i / 2.0, _FREQZ_POINTS, dtype=np.float64)
    _, response = signal.sosfreqz(sos_arr, worN=freqs_hz, fs=fs_i)
    response = np.asarray(response, dtype=np.complex128)
    mag_db = 20.0 * np.log10(np.abs(response) + _DB_EPS)
    phase_deg = np.degrees(np.unwrap(np.angle(response)))

    zeros, poles, _gain = signal.sos2zpk(sos_arr)
    zeros_arr = np.asarray(zeros, dtype=np.complex128)
    poles_arr = np.asarray(poles, dtype=np.complex128)
    pole_magnitudes = np.abs(poles_arr)
    max_pole_mag = float(np.max(pole_magnitudes))
    is_stable = bool(np.all(pole_magnitudes < 1.0))

    return {
        "freqs": np.asarray(freqs_hz, dtype=np.float64),
        "mag_db": np.asarray(mag_db, dtype=np.float64),
        "phase_deg": np.asarray(phase_deg, dtype=np.float64),
        "zeros": zeros_arr,
        "poles": poles_arr,
        "max_pole_mag": max_pole_mag,
        "is_stable": is_stable,
    }


def apply_classical_filter(
    x: np.ndarray,
    sos: np.ndarray,
    zero_phase: bool = True,
) -> np.ndarray:
    """Filter signal ``x`` with an SOS filter (zero-phase or causal).

    ``zero_phase=True`` uses ``scipy.signal.sosfiltfilt`` (forward-backward
    filtering with odd padding, giving zero phase and squared magnitude
    response). ``zero_phase=False`` uses ``scipy.signal.sosfilt`` (causal).
    The input is never modified, the output has the same length, is float64,
    and is neither normalized nor clipped. Too-short signals for zero-phase
    filtering raise a ``ValueError``; there is no silent fallback to causal
    filtering.

    Args:
        x: 1D real finite signal (converted to float64, never modified).
        sos: Finite real SOS coefficient array of shape ``(n_sections, 6)``.
        zero_phase: If True use ``sosfiltfilt``; if False use ``sosfilt``.

    Returns:
        1D float64 filtered signal of length ``len(x)``.

    Raises:
        ValueError: If ``x``, ``sos``, or ``zero_phase`` is invalid, or if a
            zero-phase filtering request has too short a signal for padding.
    """
    x_arr = _as_signal(x, "x")
    sos_arr = _as_sos(sos)
    if not isinstance(zero_phase, (bool, np.bool_)):
        raise ValueError(
            f"zero_phase must be a boolean, got {type(zero_phase).__name__}."
        )

    if bool(zero_phase):
        try:
            filtered = signal.sosfiltfilt(sos_arr, x_arr)
        except ValueError as exc:
            raise ValueError(
                f"Zero-phase filtering with sosfiltfilt failed for input signal of "
                f"length {x_arr.size}; this usually means the signal is too short "
                f"for the required padding (padlen). Use a longer signal or set "
                f"zero_phase=False for causal filtering. Original error: {exc}"
            ) from exc
    else:
        filtered = signal.sosfilt(sos_arr, x_arr)

    filtered_arr = np.asarray(filtered, dtype=np.float64)
    if filtered_arr.shape != x_arr.shape:
        raise RuntimeError(
            f"Filtered output shape {filtered_arr.shape} does not match input shape {x_arr.shape}."
        )
    return filtered_arr


def design_fir_hamming_bandpass(
    order: int = 100,
    lowcut: float = 300.0,
    highcut: float = 3400.0,
    fs: int = 16000,
) -> tuple[np.ndarray, int]:
    """Design a Type-I linear-phase FIR Hamming bandpass filter and return (taps, group_delay)."""
    taps = signal.firwin(
        numtaps=int(order) + 1,
        cutoff=[float(lowcut), float(highcut)],
        pass_zero=False,
        window="hamming",
        fs=int(fs),
    ).astype(np.float64)
    return taps, int(order) // 2


def apply_fir_hamming(x: np.ndarray, fir_taps: np.ndarray) -> np.ndarray:
    """Apply FIR Hamming filter causally using from-scratch convolution."""
    return convolve_scratch(x, fir_taps)


def analyze_fir_filter(fir_taps: np.ndarray, fs: int = 16000) -> dict:
    """Analyze FIR Hamming frequency response and linear-phase group delay."""
    taps = np.asarray(fir_taps, dtype=np.float64)
    freqs, h = signal.freqz(taps, worN=2048, fs=fs)
    mag_db = 20.0 * np.log10(np.maximum(np.abs(h), 1e-12))
    phase_deg = np.rad2deg(np.unwrap(np.angle(h)))
    return {
        "freqs": freqs,
        "mag_db": mag_db,
        "phase_deg": phase_deg,
        "group_delay_samples": (len(taps) - 1) // 2,
    }
