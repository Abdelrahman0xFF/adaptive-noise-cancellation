"""Comprehensive Member 2 verification suite.

Covers STFT computation and COLA, window leakage demonstration, automatic and
manual Butterworth SOS design, frequency/pole-zero analysis, classical SOS
filtering, and public API/input-validation contracts. Numerical expectations
are checked against independent NumPy/SciPy calculations.
"""

from __future__ import annotations

import inspect

import numpy as np
import pytest
from scipy import signal

import src.classical_and_stft as classical_and_stft
from src.classical_and_stft import (
    analyze_filter,
    apply_classical_filter,
    compute_auto_order,
    compute_stft,
    design_bandpass_sos,
    window_leakage_demo,
)

FS = 16000
DB_EPS = 1e-12
WINDOW_NAMES = ("rectangular", "hann", "blackman")


# ---------------------------------------------------------------------------
# Independent numerical helpers (do not call production private helpers)
# ---------------------------------------------------------------------------
def _periodic_hann(length: int) -> np.ndarray:
    n = np.arange(length, dtype=np.float64)
    return 0.5 - 0.5 * np.cos(2.0 * np.pi * n / length)


def _periodic_blackman(length: int) -> np.ndarray:
    n = np.arange(length, dtype=np.float64)
    return (
        0.42
        - 0.5 * np.cos(2.0 * np.pi * n / length)
        + 0.08 * np.cos(4.0 * np.pi * n / length)
    )


def _scipy_window(name: str, length: int) -> np.ndarray:
    if name == "rectangular":
        return signal.get_window("boxcar", length, fftbins=True)
    return signal.get_window(name, length, fftbins=True)


def _stft_reference(
    sig: np.ndarray,
    fs: int = FS,
    n_fft: int = 512,
    hop: int = 256,
    window: str = "hann",
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    sig64 = np.asarray(sig, dtype=np.float64)
    win = _scipy_window(window, n_fft)
    n_frames = 1 + (sig64.size - n_fft) // hop
    frames = np.stack(
        [sig64[m * hop : m * hop + n_fft] for m in range(n_frames)], axis=0
    )
    spectrum = np.fft.rfft(frames * win[np.newaxis, :], n=n_fft, axis=1)
    magnitude_db = 20.0 * np.log10(np.abs(spectrum).T + DB_EPS)
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / fs)
    times = (np.arange(n_frames, dtype=np.float64) * hop + n_fft / 2.0) / fs
    return freqs, times, magnitude_db


def _leakage_reference(
    fs: int = 16000,
    f0: float = 1025.0,
    N: int = 256,
) -> tuple[np.ndarray, dict[str, np.ndarray], dict[str, float]]:
    target_pad = max(4096, 16 * N)
    n_pad = 1 << (target_pad - 1).bit_length()
    freqs = np.fft.rfftfreq(n_pad, d=1.0 / fs)
    n = np.arange(N, dtype=np.float64)
    tone = np.sin(2.0 * np.pi * f0 * n / fs)
    exclusion_bins = {"rectangular": 1, "hann": 2, "blackman": 3}
    spectra: dict[str, np.ndarray] = {}
    levels: dict[str, float] = {}
    for name in WINDOW_NAMES:
        win = _scipy_window(name, N)
        magnitude = np.abs(np.fft.rfft(tone * win, n=n_pad))
        normalized = magnitude / np.max(magnitude)
        db = 20.0 * np.log10(normalized + DB_EPS)
        mask = np.abs(freqs - f0) > exclusion_bins[name] * (fs / N)
        spectra[name] = db
        levels[name] = float(np.max(db[mask]))
    return freqs, spectra, levels


def _assert_spectra_db_allclose(
    actual_db: np.ndarray,
    expected_db: np.ndarray,
    rtol: float = 1e-10,
    atol: float = 1e-12,
) -> None:
    """Compare dB spectra via linear magnitude (stable near the dB floor)."""
    np.testing.assert_allclose(
        10.0 ** (actual_db / 20.0),
        10.0 ** (expected_db / 20.0),
        rtol=rtol,
        atol=atol,
    )


def _tone(freq: float, length: int = FS, amp: float = 0.5, fs: int = FS) -> np.ndarray:
    n = np.arange(length, dtype=np.float64)
    return amp * np.sin(2.0 * np.pi * freq * n / fs)


def _steady_gain_db(
    output: np.ndarray,
    input_amplitude: float,
    trim: int = 4000,
) -> float:
    """Measure steady-state sine amplitude ratio in dB from trimmed output."""
    segment = output[trim:-trim]
    output_amplitude = np.sqrt(2.0 * np.mean(segment**2))
    ratio = output_amplitude / input_amplitude
    return float(20.0 * np.log10(max(ratio, 1e-300)))


def _steady_phase_rad(
    output: np.ndarray,
    freq: float,
    trim: int = 4000,
    fs: int = FS,
) -> float:
    """Estimate steady-state phase shift of a sine at ``freq`` in radians."""
    n = np.arange(trim, output.size - trim, dtype=np.float64)
    sig_sin = np.sin(2.0 * np.pi * freq * n / fs)
    sig_cos = np.cos(2.0 * np.pi * freq * n / fs)
    segment = output[trim:-trim]
    a = 2.0 * np.mean(segment * sig_sin)
    b = 2.0 * np.mean(segment * sig_cos)
    return float(np.arctan2(b, a))


# ---------------------------------------------------------------------------
# A. STFT tests
# ---------------------------------------------------------------------------
class TestSTFT:
    def test_default_parameters_match_independent_reference(self) -> None:
        t = np.arange(4096, dtype=np.float64) / FS
        sig = (
            0.4 * np.sin(2.0 * np.pi * 440.0 * t)
            + 0.3 * np.sin(2.0 * np.pi * 1000.0 * t)
            + 0.1 * np.cos(2.0 * np.pi * 2317.0 * t)
        )
        original = sig.copy()
        freqs, times, mag_db = compute_stft(sig)
        ref_freqs, ref_times, ref_db = _stft_reference(sig)

        np.testing.assert_allclose(freqs, ref_freqs, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(times, ref_times, rtol=1e-12, atol=1e-15)
        _assert_spectra_db_allclose(mag_db, ref_db)
        assert np.array_equal(sig, original)
        assert mag_db.dtype == np.float64
        assert np.all(np.isfinite(mag_db))

    def test_output_tuple_structure_and_dtypes(self) -> None:
        sig = _tone(1000.0, length=2048, amp=0.5)
        result = compute_stft(sig)
        assert isinstance(result, tuple)
        assert len(result) == 3
        freqs, times, mag_db = result
        for arr in (freqs, times, mag_db):
            assert isinstance(arr, np.ndarray)
            assert arr.dtype == np.float64
        assert freqs.ndim == 1
        assert times.ndim == 1
        assert mag_db.ndim == 2

    def test_default_frequency_axis(self) -> None:
        freqs, _, _ = compute_stft(_tone(440.0, length=1024))
        expected = np.fft.rfftfreq(512, d=1.0 / FS)
        assert freqs.shape == (257,)
        assert len(freqs) == 257
        assert freqs[0] == pytest.approx(0.0, abs=1e-15)
        assert freqs[-1] == pytest.approx(8000.0, abs=1e-12)
        assert freqs[1] - freqs[0] == pytest.approx(31.25, abs=1e-12)
        np.testing.assert_allclose(freqs, expected, rtol=1e-14, atol=1e-12)

    def test_default_time_axis_frame_centers(self) -> None:
        _, times, mag_db = compute_stft(_tone(1000.0, length=4096))
        n_frames = 1 + (4096 - 512) // 256
        expected = (np.arange(n_frames) * 256 + 256) / FS
        assert times.shape == (n_frames,)
        np.testing.assert_allclose(times, expected, rtol=1e-14, atol=1e-15)
        assert times[0] == pytest.approx(0.016, abs=1e-15)
        assert np.allclose(np.diff(times), 0.016, rtol=1e-12, atol=1e-15)
        assert 512 / FS == pytest.approx(0.032)
        assert mag_db.shape[1] == n_frames

    def test_matrix_dimensions_and_complete_frames_only(self) -> None:
        cases = [(512, 1), (767, 1), (768, 2), (1000, 2), (1024, 3), (2048, 7)]
        for length, expected_frames in cases:
            sig = _tone(500.0, length=length)
            freqs, times, mag_db = compute_stft(sig)
            assert freqs.shape == (257,)
            assert times.shape == (expected_frames,)
            assert mag_db.shape == (257, expected_frames)

        # A spike in the incomplete trailing tail must not affect complete frames.
        base = np.zeros(767)
        with_tail_spike = base.copy()
        with_tail_spike[700] = 10.0
        _, _, db_base = compute_stft(base)
        _, _, db_spike = compute_stft(with_tail_spike)
        np.testing.assert_allclose(db_base, db_spike, rtol=0, atol=0)
        assert db_base.shape == (257, 1)

    def test_magnitude_values_are_finite(self) -> None:
        _, _, db_zero = compute_stft(np.zeros(512))
        expected_floor = 20.0 * np.log10(DB_EPS)
        assert np.all(np.isfinite(db_zero))
        np.testing.assert_allclose(db_zero, expected_floor, rtol=0, atol=1e-9)

        rng = np.random.default_rng(12345)
        sig = rng.uniform(-1.0, 1.0, size=2048)
        _, _, mag_db = compute_stft(sig)
        assert np.all(np.isfinite(mag_db))

    def test_known_1000hz_sinusoid_peak_bin_and_level(self) -> None:
        # 1000 Hz is exactly bin 32 for n_fft=512 at fs=16000.
        sig = np.sin(2.0 * np.pi * 1000.0 * np.arange(512, dtype=np.float64) / FS)
        freqs, _, mag_db = compute_stft(sig)
        peak_bin = int(np.argmax(mag_db[:, 0]))
        assert peak_bin == 32
        assert freqs[peak_bin] == pytest.approx(1000.0, abs=1e-12)
        # Periodic Hann coherent gain: sum(w)/2 = N/4 = 128 for amplitude 1.
        expected_peak_db = 20.0 * np.log10(128.0 + DB_EPS)
        assert mag_db[peak_bin, 0] == pytest.approx(expected_peak_db, abs=1e-9)
        assert mag_db[31, 0] == pytest.approx(20.0 * np.log10(64.0), abs=1e-9)
        assert mag_db[33, 0] == pytest.approx(20.0 * np.log10(64.0), abs=1e-9)
        assert np.max(mag_db[:30, 0]) < -200.0
        assert np.max(mag_db[34:, 0]) < -200.0

        # Multi-frame version: 1000 Hz * hop 0.016 s = 16 exact cycles per hop.
        multi_sig = np.sin(
            2.0 * np.pi * 1000.0 * np.arange(2048, dtype=np.float64) / FS
        )
        _, _, multi_db = compute_stft(multi_sig)
        assert multi_db.shape[1] == 7
        for frame in range(multi_db.shape[1]):
            assert int(np.argmax(multi_db[:, frame])) == 32
            assert multi_db[32, frame] == pytest.approx(expected_peak_db, abs=1e-9)

    def test_hann_window_application_and_rectangular_comparison(self) -> None:
        sig = np.sin(2.0 * np.pi * 1000.0 * np.arange(512, dtype=np.float64) / FS)
        _, _, db_hann = compute_stft(sig, window="hann")
        _, _, db_rect = compute_stft(sig, window="rectangular")
        _, _, ref_hann = _stft_reference(sig, window="hann")
        _, _, ref_rect = _stft_reference(sig, window="rectangular")

        _assert_spectra_db_allclose(db_hann, ref_hann)
        _assert_spectra_db_allclose(db_rect, ref_rect)
        # Rectangular coherent gain is N/2 = 256 at bin 32 and near-zero elsewhere.
        assert db_rect[32, 0] == pytest.approx(20.0 * np.log10(256.0), abs=1e-9)
        assert np.max(db_rect[:32, 0]) < -200.0
        # Hann scales center by 0.5 and creates adjacent bins at 64.
        np.testing.assert_allclose(
            db_hann[[31, 32, 33], 0],
            [20.0 * np.log10(64.0), 20.0 * np.log10(128.0), 20.0 * np.log10(64.0)],
            rtol=0,
            atol=1e-9,
        )
        assert db_hann[32, 0] < db_rect[32, 0]

    @pytest.mark.parametrize("window", WINDOW_NAMES)
    def test_supported_windows_match_independent_reference(self, window: str) -> None:
        t = np.arange(2048, dtype=np.float64) / FS
        sig = 0.5 * np.sin(2.0 * np.pi * 612.0 * t) + 0.3 * np.cos(
            2.0 * np.pi * 2875.0 * t
        )
        freqs, times, mag_db = compute_stft(sig, window=window)
        ref_freqs, ref_times, ref_db = _stft_reference(sig, window=window)
        np.testing.assert_allclose(freqs, ref_freqs, rtol=1e-13, atol=1e-12)
        np.testing.assert_allclose(times, ref_times, rtol=1e-13, atol=1e-15)
        _assert_spectra_db_allclose(mag_db, ref_db)
        assert np.all(np.isfinite(mag_db))

    def test_supported_windows_produce_distinct_spectra(self) -> None:
        sig = _tone(1025.0, length=512, amp=1.0)
        spectra = {w: compute_stft(sig, window=w)[2] for w in WINDOW_NAMES}
        assert not np.allclose(spectra["rectangular"], spectra["hann"])
        assert not np.allclose(spectra["hann"], spectra["blackman"])
        assert not np.allclose(spectra["rectangular"], spectra["blackman"])

    def test_cola_periodic_hann_with_50_percent_overlap(self) -> None:
        n_fft = 512
        hop = 256
        n = np.arange(n_fft, dtype=np.float64)
        w = 0.5 - 0.5 * np.cos(2.0 * np.pi * n / n_fft)
        # Periodic Hann formula matches independent SciPy periodic window.
        np.testing.assert_allclose(
            w, _periodic_hann(n_fft), rtol=0, atol=1e-15
        )
        np.testing.assert_allclose(
            w, signal.get_window("hann", n_fft, fftbins=True), rtol=0, atol=1e-14
        )
        # Two adjacent 50%-overlapping frames sum to one sample-by-sample.
        np.testing.assert_allclose(w[:hop] + w[hop:], 1.0, rtol=0, atol=1e-12)
        assert np.max(np.abs(w[:hop] + w[hop:] - 1.0)) < 1e-12
        # Three frames starting at 0, 256, 512: interior coverage sums to one.
        accumulated = np.zeros(3 * hop + n_fft, dtype=np.float64)
        for start in (0, hop, 2 * hop):
            accumulated[start : start + n_fft] += w
        np.testing.assert_allclose(
            accumulated[hop : 2 * hop], 1.0, rtol=0, atol=1e-12
        )

    @pytest.mark.parametrize("length", [1, 100, 511])
    def test_short_signal_rejected(self, length: int) -> None:
        with pytest.raises(ValueError, match="n_fft|shorter"):
            compute_stft(np.zeros(length))

    def test_signal_exact_n_fft_length_is_accepted(self) -> None:
        _, times, mag_db = compute_stft(np.zeros(512))
        assert times.shape == (1,)
        assert mag_db.shape == (257, 1)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"fs": 0},
            {"fs": -16000},
            {"fs": 16000.0},
            {"fs": True},
            {"fs": "16000"},
            {"fs": None},
            {"n_fft": 0},
            {"n_fft": 1},
            {"n_fft": -512},
            {"n_fft": 512.0},
            {"n_fft": True},
            {"hop": 0},
            {"hop": -256},
            {"hop": 513},
            {"hop": 256.0},
            {"hop": True},
            {"window": "hamming"},
            {"window": "boxcar"},
            {"window": ""},
            {"window": None},
            {"window": 123},
        ],
    )
    def test_invalid_parameters_rejected(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            compute_stft(np.zeros(1024), **kwargs)

    @pytest.mark.parametrize(
        "bad_sig",
        [
            np.array([], dtype=np.float64),
            np.array([np.nan, 0.0, 0.0]),
            np.array([0.0, np.inf, 0.0]),
            np.array([0.0, -np.inf, 0.0]),
            np.zeros((2, 512)),
            np.array(1.0),
            np.array([1.0 + 2.0j, 3.0 + 0.0j]),
            np.array(["a", "b"]),
            None,
            True,
        ],
    )
    def test_invalid_signals_rejected(self, bad_sig: object) -> None:
        with pytest.raises(ValueError):
            compute_stft(bad_sig)  # type: ignore[arg-type]

    def test_input_signal_not_modified_and_dtype_converted(self) -> None:
        sig = _tone(1000.0, length=2048, amp=0.5)
        original = sig.copy()
        compute_stft(sig)
        assert np.array_equal(sig, original)

        sig32 = (0.5 * sig).astype(np.float32)
        original32 = sig32.copy()
        _, _, db32 = compute_stft(sig32)
        _, _, ref32 = _stft_reference(sig32.astype(np.float64))
        assert np.array_equal(sig32, original32)
        assert db32.dtype == np.float64
        _assert_spectra_db_allclose(db32, ref32)

        int_sig = np.arange(1024, dtype=np.int64)
        original_int = int_sig.copy()
        _, _, db_int = compute_stft(int_sig)
        assert np.array_equal(int_sig, original_int)
        assert db_int.dtype == np.float64
        assert np.all(np.isfinite(db_int))


# ---------------------------------------------------------------------------
# B. Window leakage demonstration tests
# ---------------------------------------------------------------------------
class TestWindowLeakage:
    def test_default_parameters_structure_and_metadata(self) -> None:
        result = window_leakage_demo()
        assert set(result.keys()) == {
            "freqs_hz",
            "spectra_db",
            "sidelobe_levels_db",
            "fs",
            "f0",
            "N",
        }
        assert result["fs"] == 16000
        assert isinstance(result["fs"], int)
        assert result["f0"] == pytest.approx(1025.0)
        assert isinstance(result["f0"], float)
        assert result["N"] == 256
        assert isinstance(result["N"], int)
        assert set(result["spectra_db"].keys()) == set(WINDOW_NAMES)
        assert set(result["sidelobe_levels_db"].keys()) == set(WINDOW_NAMES)

        freqs = result["freqs_hz"]
        assert isinstance(freqs, np.ndarray)
        assert freqs.dtype == np.float64
        assert freqs.shape == (2049,)
        assert freqs[0] == pytest.approx(0.0, abs=1e-15)
        assert freqs[-1] == pytest.approx(8000.0, abs=1e-12)
        expected_freqs = np.fft.rfftfreq(4096, d=1.0 / 16000.0)
        np.testing.assert_allclose(freqs, expected_freqs, rtol=1e-14, atol=1e-12)

        for name in WINDOW_NAMES:
            spectrum = result["spectra_db"][name]
            level = result["sidelobe_levels_db"][name]
            assert isinstance(spectrum, np.ndarray)
            assert spectrum.dtype == np.float64
            assert spectrum.ndim == 1
            assert spectrum.shape == freqs.shape
            assert np.all(np.isfinite(spectrum))
            assert np.max(spectrum) == pytest.approx(0.0, abs=1e-6)
            assert isinstance(level, float)
            assert np.isfinite(level)
            assert level < 0.0

    def test_matches_independent_scipy_spectral_measurement(self) -> None:
        result = window_leakage_demo()
        ref_freqs, ref_spectra, ref_levels = _leakage_reference()
        np.testing.assert_allclose(
            result["freqs_hz"], ref_freqs, rtol=1e-14, atol=1e-12
        )
        for name in WINDOW_NAMES:
            _assert_spectra_db_allclose(result["spectra_db"][name], ref_spectra[name])
            assert result["sidelobe_levels_db"][name] == pytest.approx(
                ref_levels[name], abs=1e-9
            )

        # Recompute peak sidelobe directly from returned arrays.
        freqs = result["freqs_hz"]
        exclusion = {"rectangular": 1, "hann": 2, "blackman": 3}
        for name in WINDOW_NAMES:
            db = result["spectra_db"][name]
            outside = np.abs(freqs - 1025.0) > exclusion[name] * (16000.0 / 256.0)
            assert np.any(outside)
            expected_level = float(np.max(db[outside]))
            assert result["sidelobe_levels_db"][name] == pytest.approx(
                expected_level, abs=1e-12
            )
            # Peak of each spectrum is near the 1025 Hz tone.
            peak_freq = freqs[int(np.argmax(db))]
            assert abs(peak_freq - 1025.0) <= 16000.0 / 4096.0

    def test_sidelobe_levels_match_window_theory(self) -> None:
        levels = window_leakage_demo()["sidelobe_levels_db"]
        assert levels["rectangular"] == pytest.approx(-13.0, abs=1.5)
        assert levels["hann"] == pytest.approx(-31.5, abs=1.5)
        assert levels["blackman"] == pytest.approx(-58.0, abs=2.0)
        assert levels["rectangular"] > levels["hann"] > levels["blackman"]
        assert levels["rectangular"] - levels["hann"] > 12.0
        assert levels["hann"] - levels["blackman"] > 20.0
        assert levels["rectangular"] - levels["blackman"] > 35.0

    @pytest.mark.parametrize(
        ("fs", "f0", "N"),
        [(12000, 612.5, 128), (8000, 1375.0, 64), (16000, 1025.0, 300)],
    )
    def test_custom_parameters(self, fs: int, f0: float, N: int) -> None:
        result = window_leakage_demo(fs=fs, f0=f0, N=N)
        assert result["fs"] == fs
        assert result["f0"] == pytest.approx(f0)
        assert result["N"] == N
        target_pad = max(4096, 16 * N)
        n_pad = 1 << (target_pad - 1).bit_length()
        assert result["freqs_hz"].shape == (n_pad // 2 + 1,)
        assert result["freqs_hz"][-1] == pytest.approx(fs / 2.0, abs=1e-9)
        ref_freqs, ref_spectra, ref_levels = _leakage_reference(fs, f0, N)
        np.testing.assert_allclose(result["freqs_hz"], ref_freqs)
        for name in WINDOW_NAMES:
            _assert_spectra_db_allclose(result["spectra_db"][name], ref_spectra[name])
            assert result["sidelobe_levels_db"][name] == pytest.approx(
                ref_levels[name], abs=1e-9
            )
        assert (
            result["sidelobe_levels_db"]["rectangular"]
            > result["sidelobe_levels_db"]["hann"]
            > result["sidelobe_levels_db"]["blackman"]
        )

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"fs": 0},
            {"fs": -16000},
            {"fs": 16000.0},
            {"fs": True},
            {"f0": 0.0},
            {"f0": -1025.0},
            {"f0": 8000.0},
            {"f0": 9000.0},
            {"f0": np.nan},
            {"f0": np.inf},
            {"f0": "1025"},
            {"f0": True},
            {"N": 0},
            {"N": -256},
            {"N": 1},
            {"N": 4},
            {"N": 256.0},
            {"N": True},
            {"N": "256"},
            # Valid f0/N individually but no frequency bin remains outside the
            # Blackman/Hann main-lobe exclusion region.
            {"fs": 16000, "f0": 4000.0, "N": 8},
        ],
    )
    def test_invalid_parameters_rejected(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            window_leakage_demo(**kwargs)


# ---------------------------------------------------------------------------
# C. Automatic Butterworth order tests
# ---------------------------------------------------------------------------
class TestAutoOrder:
    def test_matches_scipy_buttord_and_butter(self) -> None:
        expected_order, expected_wn = signal.buttord(
            (300.0, 3400.0), (100.0, 5000.0), 3.0, 30.0, fs=FS
        )
        order, sos = compute_auto_order()
        assert isinstance(order, int)
        assert not isinstance(order, bool)
        assert order == expected_order
        assert order == 5
        assert isinstance(sos, np.ndarray)
        assert sos.dtype == np.float64
        assert sos.shape == (order, 6)
        assert np.all(np.isfinite(sos))

        ref_sos = signal.butter(
            expected_order,
            expected_wn,
            btype="bandpass",
            output="sos",
            fs=FS,
        )
        np.testing.assert_allclose(sos, ref_sos, rtol=1e-12, atol=1e-12)
        zeros, poles, _ = signal.sos2zpk(sos)
        assert len(zeros) == 2 * order
        assert len(poles) == 2 * order

    def test_default_specification_meets_passband_and_stopband(self) -> None:
        order, sos = compute_auto_order()
        assert order == 5
        test_freqs = np.array([50.0, 100.0, 300.0, 1000.0, 3400.0, 5000.0, 7500.0])
        _, h = signal.sosfreqz(sos, worN=test_freqs, fs=FS)
        mag_db = 20.0 * np.log10(np.abs(h) + DB_EPS)
        response = dict(zip(test_freqs, mag_db))

        # Stopband edges (100 Hz, 5000 Hz) meet 30 dB attenuation.
        assert response[100.0] <= -30.0 + 1e-6
        assert response[5000.0] <= -30.0 + 1e-6
        assert response[50.0] <= -30.0
        assert response[7500.0] <= -30.0
        # Passband edges (300 Hz, 3400 Hz) meet <= 3 dB loss.
        assert response[300.0] >= -3.0 - 1e-6
        assert response[3400.0] >= -3.0 - 1e-6
        assert response[300.0] == pytest.approx(-3.0, abs=1e-4)
        assert response[3400.0] == pytest.approx(-3.0, abs=1e-4)
        # Interior passband is maximally flat and essentially 0 dB.
        assert response[1000.0] == pytest.approx(0.0, abs=1e-3)
        assert abs(response[1000.0]) < 0.01

    def test_custom_specification_and_inputs_not_modified(self) -> None:
        wp = np.array([500.0, 3000.0])
        ws = np.array([200.0, 4500.0])
        wp_copy = wp.copy()
        ws_copy = ws.copy()
        order, sos = compute_auto_order(
            fs=FS, wp=wp, ws=ws, gpass=1.0, gstop=40.0
        )
        assert np.array_equal(wp, wp_copy)
        assert np.array_equal(ws, ws_copy)

        expected_order, expected_wn = signal.buttord(
            (500.0, 3000.0), (200.0, 4500.0), 1.0, 40.0, fs=FS
        )
        assert order == expected_order
        assert sos.shape == (order, 6)
        ref_sos = signal.butter(
            expected_order,
            expected_wn,
            btype="bandpass",
            output="sos",
            fs=FS,
        )
        np.testing.assert_allclose(sos, ref_sos, rtol=1e-12, atol=1e-12)
        _, h = signal.sosfreqz(sos, worN=[200.0, 4500.0], fs=FS)
        assert np.all(20.0 * np.log10(np.abs(h) + DB_EPS) <= -40.0 + 1e-6)
        _, h_pass = signal.sosfreqz(sos, worN=[500.0, 3000.0], fs=FS)
        assert np.all(20.0 * np.log10(np.abs(h_pass) + DB_EPS) >= -1.0 - 1e-6)

        # List inputs are accepted too.
        order_list, sos_list = compute_auto_order(
            fs=FS, wp=[300.0, 3400.0], ws=[100.0, 5000.0], gpass=3.0, gstop=30.0
        )
        assert order_list == 5
        assert sos_list.shape == (5, 6)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"fs": 0},
            {"fs": -16000},
            {"fs": 16000.0},
            {"fs": True},
            {"wp": (300,)},
            {"wp": (300.0, 1000.0, 3400.0)},
            {"wp": ((300.0, 3400.0),)},
            {"wp": "300,3400"},
            {"wp": (0.0, 3400.0)},
            {"wp": (3400.0, 300.0)},
            {"wp": (300.0, 8000.0)},
            {"wp": (300.0, 9000.0)},
            {"wp": (300.0, np.nan)},
            {"wp": (np.inf, 3400.0)},
            {"ws": (100,)},
            {"ws": (100.0, 5000.0, 6000.0)},
            {"ws": "100,5000"},
            {"ws": (100.0, 8000.0)},
            {"fs": 8000, "ws": (100.0, 5000.0)},
            {"ws": (0.0, 5000.0)},
            {"ws": (5000.0, 100.0)},
            {"ws": (300.0, 5000.0)},
            {"ws": (400.0, 5000.0)},
            {"ws": (100.0, 3400.0)},
            {"ws": (100.0, 3300.0)},
            {"ws": (np.nan, 5000.0)},
            {"ws": (100.0, np.inf)},
            {"gpass": 0.0},
            {"gpass": -1.0},
            {"gpass": np.nan},
            {"gpass": np.inf},
            {"gpass": "3"},
            {"gpass": True},
            {"gstop": 0.0},
            {"gstop": -30.0},
            {"gstop": 3.0},
            {"gstop": 2.0},
            {"gstop": np.nan},
            {"gstop": np.inf},
            {"gpass": 3.0, "gstop": 3.0},
        ],
    )
    def test_invalid_specifications_rejected(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            compute_auto_order(**kwargs)


# ---------------------------------------------------------------------------
# D. Manual variable-order bandpass tests (orders 1..8)
# ---------------------------------------------------------------------------
class TestManualOrder:
    @pytest.mark.parametrize("order", list(range(1, 9)))
    def test_sos_dimensions_values_and_scipy_reference(self, order: int) -> None:
        sos = design_bandpass_sos(order=order)
        assert isinstance(sos, np.ndarray)
        assert sos.dtype == np.float64
        assert sos.shape == (order, 6)
        assert np.all(np.isfinite(sos))
        ref_sos = signal.butter(
            order,
            [300.0, 3400.0],
            btype="bandpass",
            output="sos",
            fs=FS,
        )
        np.testing.assert_allclose(sos, ref_sos, rtol=1e-12, atol=1e-12)

    @pytest.mark.parametrize("order", list(range(1, 9)))
    def test_pole_zero_counts_unit_circle_and_stability(self, order: int) -> None:
        sos = design_bandpass_sos(order=order)
        zeros_ref, poles_ref, _ = signal.sos2zpk(sos)
        assert len(zeros_ref) == 2 * order
        assert len(poles_ref) == 2 * order
        assert np.all(np.abs(poles_ref) < 1.0)

        result = analyze_filter(sos)
        assert len(result["zeros"]) == 2 * order
        assert len(result["poles"]) == 2 * order
        assert np.all(np.abs(result["poles"]) < 1.0)
        assert result["max_pole_mag"] < 1.0
        assert result["is_stable"] is True

    def test_custom_cutoffs_and_sampling_rate(self) -> None:
        sos = design_bandpass_sos(order=3, lowcut=500.0, highcut=2500.0, fs=FS)
        ref_sos = signal.butter(
            3, [500.0, 2500.0], btype="bandpass", output="sos", fs=FS
        )
        np.testing.assert_allclose(sos, ref_sos, rtol=1e-12, atol=1e-12)
        zeros, poles, _ = signal.sos2zpk(sos)
        assert len(zeros) == 6
        assert len(poles) == 6
        assert np.all(np.abs(poles) < 1.0)

        sos_4k = design_bandpass_sos(order=2, lowcut=100.0, highcut=1000.0, fs=4000)
        assert sos_4k.shape == (2, 6)
        zeros_4k, poles_4k, _ = signal.sos2zpk(sos_4k)
        assert len(zeros_4k) == 4
        assert len(poles_4k) == 4
        assert np.all(np.abs(poles_4k) < 1.0)

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"order": 0},
            {"order": 9},
            {"order": -1},
            {"order": 4.0},
            {"order": 4.5},
            {"order": True},
            {"order": "4"},
            {"order": None},
            {"lowcut": 0.0},
            {"lowcut": -300.0},
            {"lowcut": np.nan},
            {"lowcut": np.inf},
            {"lowcut": "300"},
            {"lowcut": True},
            {"highcut": 8000.0},
            {"highcut": 9000.0},
            {"highcut": 300.0},
            {"highcut": 200.0},
            {"highcut": -1.0},
            {"highcut": np.nan},
            {"highcut": np.inf},
            {"lowcut": 300.0, "highcut": 300.0},
            {"fs": 0},
            {"fs": -16000},
            {"fs": 16000.0},
            {"fs": True},
            {"fs": 400, "lowcut": 300.0, "highcut": 3400.0},
        ],
    )
    def test_invalid_design_parameters_rejected(self, kwargs: dict) -> None:
        with pytest.raises(ValueError):
            design_bandpass_sos(**kwargs)


# ---------------------------------------------------------------------------
# E. Filter analysis tests
# ---------------------------------------------------------------------------
class TestAnalyzeFilter:
    def test_required_keys_shapes_dtypes_and_finite_values(self) -> None:
        sos = design_bandpass_sos(order=4)
        result = analyze_filter(sos)
        expected_keys = {
            "freqs",
            "mag_db",
            "phase_deg",
            "zeros",
            "poles",
            "max_pole_mag",
            "is_stable",
        }
        assert set(result.keys()) == expected_keys
        assert isinstance(result["freqs"], np.ndarray)
        assert isinstance(result["mag_db"], np.ndarray)
        assert isinstance(result["phase_deg"], np.ndarray)
        assert result["freqs"].ndim == 1
        assert result["freqs"].shape == (2048,)
        assert result["mag_db"].shape == result["freqs"].shape
        assert result["phase_deg"].shape == result["freqs"].shape
        assert result["freqs"].dtype == np.float64
        assert result["mag_db"].dtype == np.float64
        assert result["phase_deg"].dtype == np.float64
        assert np.all(np.isfinite(result["freqs"]))
        assert np.all(np.isfinite(result["mag_db"]))
        assert np.all(np.isfinite(result["phase_deg"]))
        assert result["freqs"][0] == pytest.approx(0.0, abs=1e-15)
        assert result["freqs"][-1] == pytest.approx(8000.0, abs=1e-12)
        assert np.all(np.diff(result["freqs"]) > 0.0)

        for key in ("zeros", "poles"):
            arr = result[key]
            assert isinstance(arr, np.ndarray)
            assert np.iscomplexobj(arr)
            assert arr.ndim == 1
            assert arr.shape == (8,)
            assert np.all(np.isfinite(arr))
        assert isinstance(result["max_pole_mag"], float)
        assert isinstance(result["is_stable"], bool)
        assert result["is_stable"] is True

    def test_matches_independent_sosfreqz_and_sos2zpk(self) -> None:
        order, sos = compute_auto_order()
        result = analyze_filter(sos, fs=FS)
        freqs = result["freqs"]
        ref_w, ref_h = signal.sosfreqz(sos, worN=freqs, fs=FS)
        np.testing.assert_allclose(ref_w, freqs, rtol=1e-12, atol=1e-9)
        expected_mag_db = 20.0 * np.log10(np.abs(ref_h) + DB_EPS)
        expected_phase_deg = np.degrees(np.unwrap(np.angle(ref_h)))
        np.testing.assert_allclose(
            result["mag_db"], expected_mag_db, rtol=1e-12, atol=1e-9
        )
        np.testing.assert_allclose(
            result["phase_deg"], expected_phase_deg, rtol=1e-12, atol=1e-9
        )

        ref_zeros, ref_poles, _ = signal.sos2zpk(sos)
        assert np.iscomplexobj(result["zeros"])
        assert np.iscomplexobj(result["poles"])
        np.testing.assert_allclose(result["zeros"], ref_zeros, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(result["poles"], ref_poles, rtol=1e-12, atol=1e-12)
        assert len(result["zeros"]) == 2 * order
        assert len(result["poles"]) == 2 * order
        assert np.all(np.isfinite(result["poles"]))
        assert np.all(np.isfinite(result["zeros"]))

        # Response quantities at known frequencies.
        idx_1k = int(np.argmin(np.abs(freqs - 1000.0)))
        assert result["mag_db"][idx_1k] == pytest.approx(0.0, abs=0.01)
        # DC and Nyquist are transmission zeros: finite floor at -240 dB.
        assert result["mag_db"][0] == pytest.approx(-240.0, abs=1e-6)
        assert result["mag_db"][-1] == pytest.approx(-240.0, abs=1e-6)
        assert np.max(np.abs(np.diff(result["phase_deg"]))) <= 180.0 + 1e-9

    def test_max_pole_magnitude_and_stability_independent(self) -> None:
        sos = design_bandpass_sos(order=6)
        result = analyze_filter(sos)
        zeros, poles, _ = signal.sos2zpk(sos)
        pole_mags = np.abs(poles)
        assert result["max_pole_mag"] == pytest.approx(
            float(np.max(pole_mags)), rel=1e-14, abs=1e-15
        )
        expected_stable = bool(np.all(pole_mags < 1.0))
        assert result["is_stable"] is expected_stable
        assert result["is_stable"] is True
        assert np.array_equal(np.abs(result["poles"]), pole_mags)
        assert np.all(np.abs(result["poles"]) < 1.0)

    def test_detects_unstable_sos_filter(self) -> None:
        # Denominator z^2 - 2.5 z + 1 => poles at 2.0 and 0.5.
        sos_unstable = np.array([[1.0, 0.0, 0.0, 1.0, -2.5, 1.0]])
        result = analyze_filter(sos_unstable)
        assert result["max_pole_mag"] == pytest.approx(2.0, abs=1e-12)
        assert not np.all(np.abs(result["poles"]) < 1.0)
        assert result["is_stable"] is False
        assert result["is_stable"] is bool(np.all(np.abs(result["poles"]) < 1.0))
        assert len(result["poles"]) == 2
        assert len(result["zeros"]) == 2

    def test_frequency_response_at_design_frequencies(self) -> None:
        sos = design_bandpass_sos(order=4)
        result = analyze_filter(sos)
        freqs = result["freqs"]
        mag = result["mag_db"]
        for f in (300.0, 1000.0, 3400.0):
            idx = int(np.argmin(np.abs(freqs - f)))
            # Grid spacing is ~3.9 Hz; compare against SciPy at the exact grid point.
            _, h = signal.sosfreqz(sos, worN=[freqs[idx]], fs=FS)
            expected = 20.0 * np.log10(abs(h[0]) + DB_EPS)
            assert mag[idx] == pytest.approx(expected, abs=1e-9)
        idx_300 = int(np.argmin(np.abs(freqs - 300.0)))
        idx_1k = int(np.argmin(np.abs(freqs - 1000.0)))
        idx_3400 = int(np.argmin(np.abs(freqs - 3400.0)))
        idx_100 = int(np.argmin(np.abs(freqs - 100.0)))
        assert mag[idx_300] == pytest.approx(-3.0, abs=0.15)
        assert mag[idx_3400] == pytest.approx(-3.0, abs=0.15)
        assert mag[idx_1k] == pytest.approx(0.0, abs=0.01)
        assert mag[idx_100] < -30.0

    def test_input_sos_not_modified_and_list_accepted(self) -> None:
        sos = design_bandpass_sos(order=3)
        original = sos.copy()
        result_array = analyze_filter(sos)
        assert np.array_equal(sos, original)
        result_list = analyze_filter(sos.tolist())
        np.testing.assert_allclose(result_array["freqs"], result_list["freqs"])
        np.testing.assert_allclose(result_array["mag_db"], result_list["mag_db"])
        np.testing.assert_allclose(result_array["poles"], result_list["poles"])

    @pytest.mark.parametrize(
        "bad_sos",
        [
            None,
            np.array([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]),
            np.zeros((2, 5)),
            np.zeros((2, 7)),
            np.zeros((0, 6)),
            np.zeros((2, 6, 1)),
            np.array([[1.0, 0.0, 0.0, 1.0, 0.0, np.nan]]),
            np.array([[1.0, 0.0, 0.0, 1.0, 0.0, np.inf]]),
            np.array([[1.0 + 1.0j, 0.0, 0.0, 1.0, 0.0, 0.0]]),
            np.array([["a", "b", "c", "d", "e", "f"]]),
            np.array([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]),
            np.array(1.0),
            True,
        ],
    )
    def test_invalid_sos_rejected(self, bad_sos: object) -> None:
        with pytest.raises(ValueError):
            analyze_filter(bad_sos)  # type: ignore[arg-type]

    @pytest.mark.parametrize("fs", [0, -1, 16000.0, True, "16000", None])
    def test_invalid_fs_rejected(self, fs: object) -> None:
        with pytest.raises(ValueError):
            analyze_filter(design_bandpass_sos(order=2), fs=fs)  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# F. Classical filter application tests
# ---------------------------------------------------------------------------
class TestApplyClassicalFilter:
    @staticmethod
    def _mixed_signal(length: int = FS) -> np.ndarray:
        t = np.arange(length, dtype=np.float64) / FS
        return (
            0.3 * np.sin(2.0 * np.pi * 1000.0 * t)
            + 0.3 * np.sin(2.0 * np.pi * 100.0 * t)
            + 0.3 * np.sin(2.0 * np.pi * 6500.0 * t)
        )

    def test_zero_phase_matches_scipy_sosfiltfilt(self) -> None:
        sos = design_bandpass_sos(order=4)
        sig = self._mixed_signal()
        original = sig.copy()
        output = apply_classical_filter(sig, sos, zero_phase=True)
        reference = signal.sosfiltfilt(sos, sig)
        assert np.array_equal(sig, original)
        assert output.shape == sig.shape
        assert output.dtype == np.float64
        assert np.all(np.isfinite(output))
        np.testing.assert_allclose(output, reference, rtol=1e-12, atol=1e-12)

    def test_causal_matches_scipy_sosfilt(self) -> None:
        sos = design_bandpass_sos(order=4)
        sig = self._mixed_signal()
        original = sig.copy()
        output = apply_classical_filter(sig, sos, zero_phase=False)
        reference = signal.sosfilt(sos, sig)
        assert np.array_equal(sig, original)
        assert output.shape == sig.shape
        assert output.dtype == np.float64
        assert np.all(np.isfinite(output))
        np.testing.assert_allclose(output, reference, rtol=1e-12, atol=1e-12)

        zero_phase_output = apply_classical_filter(sig, sos, zero_phase=True)
        assert not np.allclose(output, zero_phase_output, rtol=1e-6, atol=1e-6)

    def test_zero_phase_and_causal_phase_behavior(self) -> None:
        sos = design_bandpass_sos(order=4)
        tone = _tone(1000.0, length=FS, amp=0.5)
        zero_phase_out = apply_classical_filter(tone, sos, zero_phase=True)
        causal_out = apply_classical_filter(tone, sos, zero_phase=False)
        zero_phase_shift = _steady_phase_rad(zero_phase_out, 1000.0)
        causal_shift = _steady_phase_rad(causal_out, 1000.0)
        assert abs(zero_phase_shift) < 1e-6
        assert abs(causal_shift) > 0.05
        assert abs(causal_shift) > abs(zero_phase_shift)

    @pytest.mark.parametrize("zero_phase", [True, False])
    def test_output_length_dtype_and_finite(self, zero_phase: bool) -> None:
        sos = design_bandpass_sos(order=3)
        for length in (256, 1024, FS + 37):
            sig = self._mixed_signal(length)
            output = apply_classical_filter(sig, sos, zero_phase=zero_phase)
            assert isinstance(output, np.ndarray)
            assert output.ndim == 1
            assert output.shape == (length,)
            assert output.dtype == np.float64
            assert np.all(np.isfinite(output))

    @pytest.mark.parametrize("zero_phase", [True, False])
    @pytest.mark.parametrize("freq", [100.0, 6500.0])
    def test_out_of_band_frequencies_attenuated(
        self, zero_phase: bool, freq: float
    ) -> None:
        sos = design_bandpass_sos(order=4)
        amplitude = 0.5
        sig = _tone(freq, length=FS, amp=amplitude)
        output = apply_classical_filter(sig, sos, zero_phase=zero_phase)
        measured_db = _steady_gain_db(output, amplitude)
        _, h = signal.sosfreqz(sos, worN=[freq], fs=FS)
        h_mag = abs(h[0])
        expected_gain = h_mag**2 if zero_phase else h_mag
        expected_db = 20.0 * np.log10(expected_gain)
        assert measured_db <= -30.0
        assert measured_db == pytest.approx(expected_db, abs=0.05)

    @pytest.mark.parametrize("zero_phase", [True, False])
    @pytest.mark.parametrize("freq", [600.0, 1000.0, 1500.0, 2500.0])
    def test_speech_band_frequencies_pass(
        self, zero_phase: bool, freq: float
    ) -> None:
        sos = design_bandpass_sos(order=4)
        amplitude = 0.5
        sig = _tone(freq, length=FS, amp=amplitude)
        output = apply_classical_filter(sig, sos, zero_phase=zero_phase)
        measured_db = _steady_gain_db(output, amplitude)
        _, h = signal.sosfreqz(sos, worN=[freq], fs=FS)
        h_mag = abs(h[0])
        expected_gain = h_mag**2 if zero_phase else h_mag
        expected_db = 20.0 * np.log10(expected_gain)
        assert measured_db == pytest.approx(expected_db, abs=0.05)
        assert measured_db > -0.5
        assert np.sqrt(2.0 * np.mean(output[4000:-4000] ** 2)) > 0.45

    def test_mixed_signal_attenuates_out_of_band_components(self) -> None:
        sos = design_bandpass_sos(order=4)
        sig = self._mixed_signal()
        output = apply_classical_filter(sig, sos, zero_phase=True)
        n = np.arange(4000, FS - 4000, dtype=np.float64)
        segment = output[4000:-4000]
        amplitudes = {}
        for freq in (100.0, 1000.0, 6500.0):
            s = np.sin(2.0 * np.pi * freq * n / FS)
            c = np.cos(2.0 * np.pi * freq * n / FS)
            amplitudes[freq] = float(
                np.hypot(2.0 * np.mean(segment * s), 2.0 * np.mean(segment * c))
            )
        assert amplitudes[1000.0] == pytest.approx(0.3, rel=0.01)
        assert amplitudes[100.0] < 1e-3
        assert amplitudes[6500.0] < 1e-4

    def test_short_signal_zero_phase_raises_and_causal_works(self) -> None:
        sos = design_bandpass_sos(order=4)
        short = np.random.default_rng(7).normal(size=10)
        with pytest.raises(ValueError, match="too short|padlen|zero_phase"):
            apply_classical_filter(short, sos, zero_phase=True)
        # Boundary just at/below scipy's padlen (27 for this order-4 SOS).
        with pytest.raises(ValueError, match="too short|padlen"):
            apply_classical_filter(np.zeros(27), sos, zero_phase=True)
        # Causal filtering succeeds on short inputs and matches SciPy.
        for length in (1, 10, 27):
            x = np.random.default_rng(length).normal(size=length)
            causal = apply_classical_filter(x, sos, zero_phase=False)
            np.testing.assert_allclose(
                causal, signal.sosfilt(sos, x), rtol=1e-12, atol=1e-12
            )
            assert causal.shape == (length,)
            assert causal.dtype == np.float64
        # Sufficient length works for zero phase and matches SciPy.
        x_long = np.random.default_rng(99).normal(size=28)
        zero_phase = apply_classical_filter(x_long, sos, zero_phase=True)
        np.testing.assert_allclose(
            zero_phase, signal.sosfiltfilt(sos, x_long), rtol=1e-12, atol=1e-12
        )

    def test_input_not_modified_and_dtype_conversion(self) -> None:
        sos = design_bandpass_sos(order=2)
        sig = self._mixed_signal(length=1024)
        original = sig.copy()
        for zero_phase in (True, False):
            apply_classical_filter(sig, sos, zero_phase=zero_phase)
            assert np.array_equal(sig, original)

        sos_original = sos.copy()
        apply_classical_filter(sig, sos, zero_phase=True)
        assert np.array_equal(sos, sos_original)

        sig32 = (0.5 * sig).astype(np.float32)
        original32 = sig32.copy()
        output = apply_classical_filter(sig32, sos, zero_phase=False)
        assert np.array_equal(sig32, original32)
        assert output.dtype == np.float64
        reference = signal.sosfilt(sos, sig32.astype(np.float64))
        np.testing.assert_allclose(output, reference, rtol=1e-12, atol=1e-12)

    def test_no_normalization_or_clipping_of_output(self) -> None:
        sos = design_bandpass_sos(order=2)
        sig = 0.9 * np.sin(2.0 * np.pi * 1000.0 * np.arange(2048) / FS)
        for zero_phase in (True, False):
            output = apply_classical_filter(sig, sos, zero_phase=zero_phase)
            reference = (
                signal.sosfiltfilt(sos, sig)
                if zero_phase
                else signal.sosfilt(sos, sig)
            )
            # Output is returned raw, with the same scale as SciPy's result.
            np.testing.assert_allclose(output, reference, rtol=1e-12, atol=1e-12)
            assert np.max(np.abs(output)) > 0.5

    @pytest.mark.parametrize(
        "bad_sos",
        [
            None,
            np.zeros((2, 5)),
            np.zeros((0, 6)),
            np.array([[1.0, 0.0, 0.0, 1.0, 0.0, np.nan]]),
            np.array([[1.0, 0.0, 0.0, 1.0, 0.0, np.inf]]),
            np.array([[1.0 + 1.0j, 0.0, 0.0, 1.0, 0.0, 0.0]]),
            np.array([[1.0, 0.0, 0.0, 0.0, 1.0, 0.0]]),
        ],
    )
    def test_invalid_sos_rejected(self, bad_sos: object) -> None:
        with pytest.raises(ValueError):
            apply_classical_filter(np.zeros(256), bad_sos)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "bad_x",
        [
            np.array([]),
            np.array([np.nan, 0.0]),
            np.array([0.0, np.inf]),
            np.array([0.0, -np.inf]),
            np.zeros((2, 128)),
            np.zeros((2, 2)),
            np.array(1.0),
            np.array([1.0 + 1.0j, 2.0 + 0.0j]),
            np.array(["a", "b"]),
            None,
            True,
        ],
    )
    def test_invalid_signal_rejected(self, bad_x: object) -> None:
        sos = design_bandpass_sos(order=2)
        with pytest.raises(ValueError):
            apply_classical_filter(bad_x, sos)  # type: ignore[arg-type]

    @pytest.mark.parametrize("bad_flag", ["yes", 1, 0, None, [True]])
    def test_invalid_zero_phase_flag_rejected(self, bad_flag: object) -> None:
        sos = design_bandpass_sos(order=2)
        with pytest.raises(ValueError):
            apply_classical_filter(
                np.zeros(256), sos, zero_phase=bad_flag  # type: ignore[arg-type]
            )


# ---------------------------------------------------------------------------
# G. API contracts and consolidated input validation
# ---------------------------------------------------------------------------
class TestPublicAPI:
    def test_public_names_and_exact_signatures(self) -> None:
        expected_functions = {
            "compute_stft",
            "window_leakage_demo",
            "compute_auto_order",
            "design_bandpass_sos",
            "analyze_filter",
            "apply_classical_filter",
        }
        assert expected_functions.issubset(set(classical_and_stft.__all__))
        for name in expected_functions:
            fn = getattr(classical_and_stft, name)
            assert callable(fn)
            assert inspect.getdoc(fn)

        empty = inspect.Parameter.empty
        expected_params = {
            "compute_stft": [
                ("sig", empty),
                ("fs", 16000),
                ("n_fft", 512),
                ("hop", 256),
                ("window", "hann"),
            ],
            "window_leakage_demo": [
                ("fs", 16000),
                ("f0", 1025.0),
                ("N", 256),
            ],
            "compute_auto_order": [
                ("fs", 16000),
                ("wp", (300.0, 3400.0)),
                ("ws", (100.0, 5000.0)),
                ("gpass", 3.0),
                ("gstop", 30.0),
            ],
            "design_bandpass_sos": [
                ("order", 4),
                ("lowcut", 300.0),
                ("highcut", 3400.0),
                ("fs", 16000),
            ],
            "analyze_filter": [
                ("sos", empty),
                ("fs", 16000),
            ],
            "apply_classical_filter": [
                ("x", empty),
                ("sos", empty),
                ("zero_phase", True),
            ],
        }
        for name, expected in expected_params.items():
            sig = inspect.signature(getattr(classical_and_stft, name))
            params = list(sig.parameters.values())
            assert [p.name for p in params] == [n for n, _ in expected]
            for param, (_, default) in zip(params, expected):
                assert param.kind in (
                    inspect.Parameter.POSITIONAL_OR_KEYWORD,
                    inspect.Parameter.KEYWORD_ONLY,
                )
                if default is empty:
                    assert param.default is inspect.Parameter.empty
                else:
                    assert param.default == default

    def test_error_messages_are_informative(self) -> None:
        with pytest.raises(ValueError, match="n_fft"):
            compute_stft(np.zeros(100))
        with pytest.raises(ValueError, match="window"):
            compute_stft(np.zeros(512), window="hamming")
        with pytest.raises(ValueError, match="ws"):
            compute_auto_order(wp=(300.0, 3400.0), ws=(500.0, 5000.0))
        with pytest.raises(ValueError, match="order"):
            design_bandpass_sos(order=9)
        with pytest.raises(ValueError, match="sos"):
            analyze_filter(np.zeros((2, 5)))
        with pytest.raises(ValueError, match="too short"):
            apply_classical_filter(
                np.zeros(10), design_bandpass_sos(order=4), zero_phase=True
            )
        with pytest.raises(ValueError, match="f0"):
            window_leakage_demo(f0=9000.0)

    @pytest.mark.parametrize(
        "call",
        [
            lambda: compute_stft(np.full(1024, np.nan)),
            lambda: compute_stft(np.full(1024, np.inf)),
            lambda: compute_stft(np.zeros((2, 1024))),
            lambda: window_leakage_demo(fs=-16000),
            lambda: window_leakage_demo(f0=np.nan),
            lambda: window_leakage_demo(N=-256),
            lambda: compute_auto_order(wp=(300.0, np.inf)),
            lambda: compute_auto_order(ws=(100.0, 5000.0), gstop=3.0),
            lambda: design_bandpass_sos(lowcut=np.nan),
            lambda: design_bandpass_sos(highcut=9000.0),
            lambda: design_bandpass_sos(order=4.5),
            lambda: analyze_filter(np.full((2, 6), np.nan)),
            lambda: analyze_filter(np.ones((2, 5))),
            lambda: apply_classical_filter(
                np.full(1024, np.inf), design_bandpass_sos()
            ),
            lambda: apply_classical_filter(
                np.zeros(1024), np.full((2, 5), np.nan)
            ),
        ],
    )
    def test_consolidated_invalid_inputs_raise_value_error(self, call) -> None:
        with pytest.raises(ValueError):
            call()

    def test_all_public_functions_do_not_modify_inputs(self) -> None:
        sig = _tone(1000.0, length=2048, amp=0.5)
        sig_original = sig.copy()
        wp = np.array([300.0, 3400.0])
        ws = np.array([100.0, 5000.0])
        wp_original = wp.copy()
        ws_original = ws.copy()
        sos = design_bandpass_sos(order=4)
        sos_original = sos.copy()

        compute_stft(sig)
        window_leakage_demo()
        compute_auto_order(wp=wp, ws=ws)
        analyze_filter(sos)
        apply_classical_filter(sig, sos, zero_phase=True)
        apply_classical_filter(sig, sos, zero_phase=False)

        assert np.array_equal(sig, sig_original)
        assert np.array_equal(wp, wp_original)
        assert np.array_equal(ws, ws_original)
        assert np.array_equal(sos, sos_original)
