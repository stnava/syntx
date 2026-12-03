"""Small numerical/statistical helpers shared by the oscillation estimators (moved from antsxslowflow.oscillation)."""

from __future__ import annotations

from typing import Sequence

import numpy as np
from scipy.stats import chi2 as _chi2, f as _f, norm as _norm


def safe_divide(numer, denom, *, fill: float = 0.0) -> np.ndarray:
    """Elementwise ``numer / denom`` with ``fill`` wherever either is non-finite or ``|denom| <= 1e-12``."""
    numer_arr = np.asarray(numer, dtype=np.float64)
    denom_arr = np.asarray(denom, dtype=np.float64)
    out = np.full(np.broadcast_shapes(numer_arr.shape, denom_arr.shape), float(fill), dtype=np.float64)
    numer_b = np.broadcast_to(numer_arr, out.shape)
    denom_b = np.broadcast_to(denom_arr, out.shape)
    valid = np.isfinite(numer_b) & np.isfinite(denom_b) & (np.abs(denom_b) > 1e-12)
    out[valid] = numer_b[valid] / denom_b[valid]
    return out


def wrap_phase(phase) -> np.ndarray:
    """Wrap radians to (-pi, pi]."""
    return np.angle(np.exp(1j * np.asarray(phase, dtype=np.float64)))


def lag1_autocorrelation(residuals) -> np.ndarray:
    """Lag-1 Pearson autocorrelation of each row of a (n_series, n_time) array; 0 when undefined."""
    resid = np.asarray(residuals, dtype=np.float64)
    if resid.ndim != 2 or resid.shape[1] < 2:
        return np.zeros((resid.shape[0],), dtype=np.float64)
    lead = resid[:, :-1] - np.mean(resid[:, :-1], axis=1, keepdims=True)
    lag = resid[:, 1:] - np.mean(resid[:, 1:], axis=1, keepdims=True)
    denom = np.sqrt(np.sum(lead * lead, axis=1) * np.sum(lag * lag, axis=1))
    return safe_divide(np.sum(lead * lag, axis=1), denom, fill=0.0)


def information_score(*, rss, n_timepoints: int, n_params: int, method: str) -> np.ndarray:
    """``n log(RSS/n) + penalty``; penalty ``2p`` (AIC) or ``p log n`` (BIC)."""
    rss_safe = np.maximum(np.asarray(rss, dtype=np.float64), np.finfo(np.float64).tiny)
    n_t = max(int(n_timepoints), 1)
    p = max(int(n_params), 1)
    base = float(n_t) * np.log(rss_safe / float(n_t))
    if str(method).strip().lower() == "aic":
        return base + 2.0 * float(p)
    return base + float(p) * np.log(float(n_t))


def chi2_to_z(chi2_map, *, df: int, resid_dof: int | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(one-sided z, p) of a chi-square map; finite-sample F(df, resid_dof) when ``resid_dof`` is given."""
    df_pos = max(int(df), 1)
    chi2_arr = np.maximum(np.asarray(chi2_map, dtype=np.float64), 0.0)
    if resid_dof is not None and int(resid_dof) > 0:
        p_map = _f.sf(chi2_arr / float(df_pos), dfn=float(df_pos), dfd=float(max(int(resid_dof), 1)))
    else:
        p_map = _chi2.sf(chi2_arr, df=df_pos)
    p_map = np.clip(p_map, np.finfo(np.float64).tiny, 1.0 - 1e-15)
    return np.maximum(_norm.isf(p_map), 0.0).astype(np.float64), p_map.astype(np.float64)


def combine_fisher_p(p_maps: Sequence[np.ndarray]) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Fisher combination of independent p-value maps: (z, p, statistic, max df). Per voxel, only finite maps count,
    and ``-2 sum log p`` is referred to chi2 with 2k degrees of freedom for the k finite maps."""
    stack = np.stack([np.asarray(p, dtype=np.float64) for p in p_maps], axis=0)
    finite = np.isfinite(stack)
    count = np.sum(finite, axis=0)
    safe_p = np.where(finite, np.clip(stack, np.finfo(np.float64).tiny, 1.0), 1.0)
    fisher_stat = -2.0 * np.sum(np.log(safe_p), axis=0)
    p_joint = np.ones(stack.shape[1:], dtype=np.float64)
    z_joint = np.zeros(stack.shape[1:], dtype=np.float64)
    fisher_out = np.zeros(stack.shape[1:], dtype=np.float64)
    for k in range(1, len(p_maps) + 1):
        sel = count == k
        if not np.any(sel):
            continue
        p_k = np.clip(_chi2.sf(fisher_stat[sel], df=2 * k), np.finfo(np.float64).tiny, 1.0 - 1e-15)
        p_joint[sel] = p_k
        z_joint[sel] = np.maximum(_norm.isf(p_k), 0.0)
        fisher_out[sel] = fisher_stat[sel]
    max_df = int(2 * max(int(np.max(count)) if count.size else 0, 1))
    return z_joint, p_joint, fisher_out, max_df


def rician_correct_amplitude(amplitude, sigma: float, *, variance_floor_map=None, n_components: int = 3) -> np.ndarray:
    """Remove the noise floor from an oscillation amplitude magnitude: ``sqrt(max(0, A^2 - floor))``.

    ``floor`` is ``variance_floor_map`` (the summed variance of the cos/sin coefficients, exact for OLS) when given,
    raised to at least ``n_components * sigma^2``; otherwise ``n_components * sigma^2`` (slowflow's 3-axis default).
    """
    amp = np.asarray(amplitude, dtype=np.float32)
    if variance_floor_map is not None:
        v = np.asarray(variance_floor_map, dtype=np.float32)
        v = np.where(np.isfinite(v) & (v > 0.0), v, 0.0)
        if sigma > 0.0:
            v = np.maximum(v, float(n_components) * (float(sigma) ** 2))
        return np.sqrt(np.maximum(0.0, amp ** 2 - v)).astype(np.float32)
    if sigma <= 0.0:
        return amp
    return np.sqrt(np.maximum(0.0, amp ** 2 - float(n_components) * (float(sigma) ** 2))).astype(np.float32)
