"""Module 3: Standard Widrow LMS adaptive filter (from scratch), stability bounds, and sweeps.

Conventions:
    - Pure Python and NumPy implementation (no adaptive filter libraries,
      no ``np.convolve``, ``scipy.signal.convolve``, or ``padasip``).
    - Widrow LMS weight update keeps factor of 2:
      ``w[n+1] = w[n] + 2.0 * mu * e[n] * x_vec``.
    - Stability bounds: ``0 < mu < 1 / lambda_max <= 1 / (M * P_x)``.
"""

from __future__ import annotations

import time

import numpy as np

from .audio_pipeline import convolve_scratch


def _validate_signal_1d(arr: np.ndarray, name: str) -> np.ndarray:
    """Convert input to a finite, non-empty 1D float64 NumPy array."""
    sig = np.asarray(arr, dtype=np.float64)
    if sig.ndim != 1:
        raise ValueError(f"{name} must be a 1D array, got shape {sig.shape}.")
    if sig.size == 0:
        raise ValueError(f"{name} must not be empty.")
    if not np.all(np.isfinite(sig)):
        raise ValueError(f"{name} must contain only finite values.")
    return sig


def _validate_positive_int(value: int, name: str) -> int:
    """Validate that a parameter is a positive integer (excluding booleans)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(f"{name} must be an integer, got {type(value).__name__}.")
    ival = int(value)
    if ival < 1:
        raise ValueError(f"{name} must be >= 1, got {ival}.")
    return ival


def _compute_final_mse(e: np.ndarray, diverged: bool) -> float:
    """Compute steady-state tail MSE over the final 25% of samples (inf if diverged)."""
    if diverged:
        return float("inf")
    tail_len = max(1, e.size // 4)
    return float(np.mean(e[-tail_len:] ** 2))


def compute_lms_bounds(x: np.ndarray, M: int = 32) -> dict:
    """Compute LMS signal power, trace bound, autocorrelation eigenvalue bound, and recommended mu.

    Uses the biased sample autocorrelation r[k] = (1/N) sum x[n] x[n-k] so that
    the M x M symmetric Toeplitz matrix R is guaranteed positive semi-definite
    with tr(R) = M * P_x, ensuring 1 / (M * P_x) <= 1 / lambda_max.

    Args:
        x: 1D reference signal array (float64).
        M: Adaptive filter tap length (default: 32).

    Returns:
        dict with keys: {"P_x", "mu_max_trace", "lambda_max", "mu_max_eig", "recommended_mu"}.
    """
    x_arr = _validate_signal_1d(x, "x")
    M_int = _validate_positive_int(M, "M")
    N = x_arr.size

    # Reference signal average power P_x = E[x^2[n]]
    P_x = float(np.mean(x_arr ** 2))

    if P_x <= 0.0:
        # Silent reference signal: avoid ZeroDivisionError and return safe zero bounds.
        return {
            "P_x": 0.0,
            "mu_max_trace": 0.0,
            "lambda_max": 0.0,
            "mu_max_eig": 0.0,
            "recommended_mu": 0.0,
        }

    # Practical trace stability bound: mu < 1 / tr(R) = 1 / (M * P_x)
    mu_max_trace = float(1.0 / (M_int * P_x))

    # Biased sample autocorrelation lags r[0..M-1] ensure R = (1/N) X^T X >= 0
    r = np.zeros(M_int, dtype=np.float64)
    r[0] = P_x
    for k in range(1, min(M_int, N)):
        r[k] = float(np.dot(x_arr[k:], x_arr[:-k]) / N)

    # Construct symmetric M x M Toeplitz autocorrelation matrix R_{ij} = r[|i - j|]
    idx = np.arange(M_int)
    R = r[np.abs(idx[:, None] - idx[None, :])]

    # Exact theoretical bound from maximum eigenvalue of R: mu < 1 / lambda_max
    eigvals = np.linalg.eigvalsh(R)
    lambda_max = float(max(0.0, float(np.max(np.real(eigvals)))))
    mu_max_eig = float(1.0 / lambda_max) if lambda_max > 0.0 else 0.0

    # Conservative default step size: 10% of the stricter bound
    recommended_mu = float(0.1 * min(mu_max_trace, mu_max_eig))

    return {
        "P_x": P_x,
        "mu_max_trace": mu_max_trace,
        "lambda_max": lambda_max,
        "mu_max_eig": mu_max_eig,
        "recommended_mu": recommended_mu,
    }


def lms_anc(
    d: np.ndarray,
    x: np.ndarray,
    M: int = 32,
    mu: float = 0.01,
    record_stride: int = 64,
) -> dict:
    """Run sample-by-sample Widrow LMS ANC from scratch with a divergence guard.

    At each sample n:
        x_vec = [x[n], x[n-1], ..., x[n-M+1]]
        y[n]  = w^T x_vec
        e[n]  = d[n] - y[n]
        w[n+1] = w[n] + 2.0 * mu * e[n] * x_vec

    Args:
        d: 1D primary microphone signal (desired + correlated noise).
        x: 1D reference noise signal of equal length to ``d``.
        M: Adaptive FIR filter length (default: 32).
        mu: Widrow LMS step size (default: 0.01).
        record_stride: Interval (in samples) for recording ``w_history`` (default: 64).

    Returns:
        dict with keys:
            {"e", "y", "w_final", "w_history", "history_idx", "diverged", "diverge_idx", "runtime_ms"}.
    """
    d_arr = _validate_signal_1d(d, "d")
    x_arr = _validate_signal_1d(x, "x")
    if d_arr.shape != x_arr.shape:
        raise ValueError(
            f"d and x must have the same length, got {d_arr.size} and {x_arr.size}."
        )

    M_int = _validate_positive_int(M, "M")
    stride = _validate_positive_int(record_stride, "record_stride")
    mu_val = float(mu)

    N = d_arr.size
    w = np.zeros(M_int, dtype=np.float64)
    y = np.zeros(N, dtype=np.float64)
    e = np.zeros(N, dtype=np.float64)

    # Zero-pad the beginning with M - 1 zeros so causal slices x[n..n-M+1] are always length M
    x_padded = np.concatenate((np.zeros(M_int - 1, dtype=np.float64), x_arr))

    w_records: list[np.ndarray] = []
    idx_records: list[int] = []
    diverged = False
    diverge_idx: int | None = None
    divergence_limit = 1e6

    t_start = time.perf_counter()

    for n in range(N):
        # Causal sliding window: [x[n], x[n-1], ..., x[n-M+1]]
        x_vec = x_padded[n : n + M_int][::-1]

        y_n = float(np.dot(w, x_vec))
        e_n = float(d_arr[n] - y_n)
        y[n] = y_n
        e[n] = e_n

        # Widrow LMS update (factor of 2 from d(e^2)/dw = -2 * e * x)
        w = w + (2.0 * mu_val * e_n) * x_vec

        # Divergence guard: halt immediately on non-finite values or magnitude explosion
        if (
            not np.isfinite(y_n)
            or not np.isfinite(e_n)
            or not np.all(np.isfinite(w))
            or abs(y_n) > divergence_limit
            or abs(e_n) > divergence_limit
            or float(np.max(np.abs(w))) > divergence_limit
        ):
            diverged = True
            diverge_idx = n
            break

        if n % stride == 0:
            w_records.append(w.copy())
            idx_records.append(n)

    runtime_ms = float((time.perf_counter() - t_start) * 1000.0)

    if w_records:
        w_history = np.vstack(w_records).astype(np.float64, copy=False)
        history_idx = np.asarray(idx_records, dtype=np.int64)
    else:
        w_history = np.empty((0, M_int), dtype=np.float64)
        history_idx = np.empty(0, dtype=np.int64)

    return {
        "e": e,
        "y": y,
        "w_final": w,
        "w_history": w_history,
        "history_idx": history_idx,
        "diverged": diverged,
        "diverge_idx": diverge_idx,
        "runtime_ms": runtime_ms,
    }


def sweep_lms_mu(
    d: np.ndarray,
    x: np.ndarray,
    M: int,
    mu_values: list[float],
) -> dict:
    """Sweep LMS across candidate step sizes mu_values for a fixed filter length M.

    Args:
        d: 1D primary microphone signal.
        x: 1D reference noise signal.
        M: Adaptive FIR filter length.
        mu_values: Sequence of step sizes to evaluate.

    Returns:
        dict with keys: {"bounds", "mu_values", "results"}.
        Each entry in ``results[mu]`` contains the ``lms_anc`` output dict
        augmented with ``"final_mse"``.
    """
    d_arr = _validate_signal_1d(d, "d")
    x_arr = _validate_signal_1d(x, "x")
    M_int = _validate_positive_int(M, "M")

    bounds = compute_lms_bounds(x_arr, M=M_int)
    mu_list = [float(mu) for mu in mu_values]
    results: dict[float, dict] = {}

    for mu_val in mu_list:
        run_out = lms_anc(d_arr, x_arr, M=M_int, mu=mu_val)
        run_out["final_mse"] = _compute_final_mse(run_out["e"], run_out["diverged"])
        results[mu_val] = run_out

    return {
        "bounds": bounds,
        "mu_values": mu_list,
        "results": results,
    }


def sweep_lms_order(
    d: np.ndarray,
    x: np.ndarray,
    M_values: list[int],
    mu_ratio: float = 0.1,
) -> dict:
    """Sweep LMS across filter lengths M_values with mu = mu_ratio * mu_max_trace.

    Illustrates the trade-off between under-modeling (M < true IR length) and
    excess misadjustment / slower convergence (M >> true IR length).

    Args:
        d: 1D primary microphone signal.
        x: 1D reference noise signal.
        M_values: Candidate filter tap lengths (e.g., [4, 16, 32, 64, 128]).
        mu_ratio: Fraction of ``mu_max_trace`` used for each M (default: 0.1).

    Returns:
        dict with keys: {"M_values", "mu_ratio", "results"}.
        Each entry in ``results[M]`` contains ``"bounds"``, ``"mu_used"``,
        ``"final_mse"``, and all ``lms_anc`` output keys.
    """
    d_arr = _validate_signal_1d(d, "d")
    x_arr = _validate_signal_1d(x, "x")
    M_list = [_validate_positive_int(m, "M_values element") for m in M_values]
    ratio = float(mu_ratio)
    results: dict[int, dict] = {}

    for M_int in M_list:
        bounds = compute_lms_bounds(x_arr, M=M_int)
        mu_used = float(ratio * bounds["mu_max_trace"])
        run_out = lms_anc(d_arr, x_arr, M=M_int, mu=mu_used)
        run_out["bounds"] = bounds
        run_out["mu_used"] = mu_used
        run_out["final_mse"] = _compute_final_mse(run_out["e"], run_out["diverged"])
        results[M_int] = run_out

    return {
        "M_values": M_list,
        "mu_ratio": ratio,
        "results": results,
    }


def wiener_hopf_oracle(d: np.ndarray, x: np.ndarray, M: int = 32) -> dict:
    """Estimate sample R and p and solve the Wiener-Hopf equation R * w_opt = p."""
    d_arr = _validate_signal_1d(d, "d")
    x_arr = _validate_signal_1d(x, "x")
    m_int = _validate_positive_int(M, "M")
    n_samples = min(len(d_arr), len(x_arr))
    d_arr = d_arr[:n_samples]
    x_arr = x_arr[:n_samples]

    r_mat = np.zeros((m_int, m_int), dtype=np.float64)
    p_vec = np.zeros(m_int, dtype=np.float64)
    x_buf = np.zeros(m_int, dtype=np.float64)

    for n in range(n_samples):
        x_buf[1:] = x_buf[:-1]
        x_buf[0] = x_arr[n]
        r_mat += np.outer(x_buf, x_buf)
        p_vec += d_arr[n] * x_buf

    inv_n = 1.0 / float(n_samples)
    r_mat *= inv_n
    p_vec *= inv_n

    try:
        w_opt = np.linalg.solve(r_mat, p_vec)
    except np.linalg.LinAlgError:
        w_opt = np.linalg.solve(r_mat + 1e-10 * np.eye(m_int, dtype=np.float64), p_vec)

    eigvals = np.linalg.eigvalsh(r_mat)
    lambda_min = float(max(eigvals[0], 1e-15))
    lambda_max = float(max(eigvals[-1], 1e-15))
    eigenvalue_spread = lambda_max / lambda_min
    mu_max_sd = 2.0 / lambda_max
    sigma_d2 = float(np.mean(d_arr ** 2))
    j_min = float(sigma_d2 - np.dot(p_vec, w_opt))

    y = convolve_scratch(x_arr, w_opt)
    e = d_arr - y

    return {
        "w_opt": w_opt,
        "R": r_mat,
        "p": p_vec,
        "lambda_min": lambda_min,
        "lambda_max": lambda_max,
        "eigenvalue_spread": eigenvalue_spread,
        "mu_max_sd": mu_max_sd,
        "j_min": j_min,
        "sigma_d2": sigma_d2,
        "y": y,
        "e": e,
    }


def steepest_descent(
    R: np.ndarray,
    p: np.ndarray,
    mu: float,
    n_iters: int = 200,
    sigma_d2: float | None = None,
) -> dict:
    """Method of Steepest Descent: w[k+1] = w[k] + mu * (p - R * w[k])."""
    r_mat = np.asarray(R, dtype=np.float64)
    p_vec = np.asarray(p, dtype=np.float64)
    m_taps = len(p_vec)

    if sigma_d2 is None:
        w_opt = np.linalg.solve(r_mat + 1e-10 * np.eye(m_taps, dtype=np.float64), p_vec)
        base_d2 = float(np.dot(p_vec, w_opt))
    else:
        base_d2 = float(sigma_d2)

    w = np.zeros(m_taps, dtype=np.float64)
    w_history = np.zeros((n_iters + 1, m_taps), dtype=np.float64)
    j_curve = np.zeros(n_iters + 1, dtype=np.float64)

    for k in range(n_iters + 1):
        w_history[k] = w
        j_curve[k] = base_d2 - 2.0 * float(np.dot(p_vec, w)) + float(w @ r_mat @ w)
        if k < n_iters:
            w = w + float(mu) * (p_vec - r_mat @ w)

    return {
        "w_history": w_history,
        "j_curve": j_curve,
        "w_final": w.copy(),
    }


if __name__ == "__main__":
    def _causal_fir(sig: np.ndarray, taps: np.ndarray) -> np.ndarray:
        L = taps.size
        padded = np.concatenate((np.zeros(L - 1, dtype=np.float64), sig))
        out = np.zeros(sig.size, dtype=np.float64)
        for n in range(sig.size):
            out[n] = float(np.dot(taps, padded[n : n + L][::-1]))
        return out

    rng = np.random.default_rng(42)
    N_samples = 16000
    x_test = np.clip(0.3 * rng.standard_normal(N_samples), -1.0, 1.0).astype(np.float64)
    h_true = np.array([0.0, 0.0, 0.75, -0.35, 0.20, -0.10, 0.05], dtype=np.float64)
    d_test = _causal_fir(x_test, h_true)

    # 1. Verify compute_lms_bounds
    bounds = compute_lms_bounds(x_test, M=len(h_true))
    expected_bound_keys = {"P_x", "mu_max_trace", "lambda_max", "mu_max_eig", "recommended_mu"}
    assert set(bounds.keys()) == expected_bound_keys
    assert all(bounds[k] > 0.0 for k in expected_bound_keys)
    assert bounds["mu_max_trace"] <= bounds["mu_max_eig"] + 1e-9
    print(f"[PASS] compute_lms_bounds: {bounds}")

    # 2. Verify lms_anc system identification (s[n] = 0)
    res_id = lms_anc(d_test, x_test, M=len(h_true), mu=bounds["recommended_mu"])
    w_err = float(np.linalg.norm(res_id["w_final"] - h_true))
    assert res_id["diverged"] is False
    assert w_err < 1e-2, f"Expected weight error < 1e-2, got {w_err}"
    print(f"[PASS] lms_anc system ID: ||w_final - h_true|| = {w_err:.3e}, runtime = {res_id['runtime_ms']:.2f} ms")

    # 3. Verify divergence guard
    res_div = lms_anc(d_test, x_test, M=len(h_true), mu=2.5 * bounds["mu_max_eig"])
    assert res_div["diverged"] is True
    assert res_div["diverge_idx"] is not None and 0 <= res_div["diverge_idx"] < N_samples
    print(f"[PASS] divergence guard triggered at sample {res_div['diverge_idx']}")

    # 4. Verify sweep_lms_mu and sweep_lms_order
    mu_sweep = sweep_lms_mu(
        d_test,
        x_test,
        M=len(h_true),
        mu_values=[0.01 * bounds["mu_max_trace"], bounds["recommended_mu"], 2.5 * bounds["mu_max_eig"]],
    )
    assert len(mu_sweep["results"]) == 3
    order_sweep = sweep_lms_order(d_test, x_test, M_values=[4, 16, 32, 64, 128], mu_ratio=0.1)
    assert len(order_sweep["results"]) == 5
    print("[PASS] sweep_lms_mu and sweep_lms_order completed successfully.")
