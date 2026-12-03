"""Voxelwise delay of a systemic regressor (e.g. the systemic low-frequency oscillation, sLFO, in BOLD).

Methods follow the published rapidtide approach (Tong & Frederick; Frederick et al.), re-implemented:

- ``xcorr_lag_map``: normalized cross-correlation over a lag window, sub-sample peak by parabolic interpolation,
  peak strength and half-maximum width. Positive lag = the voxel follows the regressor. Slice acquisition offsets are
  added back so lags refer to a common clock.
- ``refine_regressor``: align strong voxels by their lag, take the leading principal components (``var_frac`` of the
  variance) and average -- the raw global mean is a smear of lagged copies, the aligned average is not.
- ``despeckle_lags``: replace lags that differ from their 3x3x3 masked median by more than ``thresh_s``.
- ``derivative_ratio_delay``: fit ``y = a r + b r' + c``; the ratio ``b/a`` maps to a sub-TR delay through a curve
  calibrated on the regressor itself (valid on its monotone range, NaN outside).
- ``lagged_regression``: remove each voxel's own delayed copy of the regressor (alternative to global-signal
  regression, which assumes zero delay everywhere).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

import torch

from ._io import as_4d, as_mask, to_output
from .voxels import VoxelSeries, prepare


@dataclass(frozen=True)
class LagMap:
    lag_s: Any
    strength: Any
    width_s: Any
    meta: dict = field(default_factory=dict)


@dataclass(frozen=True)
class LaggedFit:
    cleaned: Any
    beta: Any
    r2: Any


def _z(x: np.ndarray, axis: int = -1) -> np.ndarray:
    x = x - x.mean(axis=axis, keepdims=True)
    sd = x.std(axis=axis, keepdims=True)
    return np.where(sd > 0, x / np.where(sd > 0, sd, 1.0), 0.0)


def _xcorr(Y: np.ndarray, r: np.ndarray, max_shift: int) -> tuple[np.ndarray, np.ndarray]:
    """Pearson-normalized cross-correlation of each row of Y (n_vox, n_t) with r at shifts -max..max (frames).
    ``c[:, k]`` is corr(y(t), r(t - shift_k)); a voxel delayed by d frames peaks at shift +d."""
    n_t = Y.shape[1]
    nfft = int(2 ** np.ceil(np.log2(2 * n_t)))
    Fy = np.fft.rfft(_z(Y), nfft, axis=1)
    Fr = np.fft.rfft(_z(r[None, :]), nfft, axis=1)
    cc = np.fft.irfft(Fy * np.conj(Fr), nfft, axis=1) / n_t
    shifts = np.arange(-max_shift, max_shift + 1)
    return cc[:, shifts % nfft], shifts


def _xcorr_columns(Y: torch.Tensor, r: np.ndarray, max_shift: int, chunk: int = 65536) -> torch.Tensor:
    """Pearson-normalized cross-correlation of every column of Y (T, V) with r at shifts -max..max frames, on Y's
    device. Returns (V, 2*max_shift+1); column k is corr(y(t), r(t - shift_k)).

    Only 2*max_shift+1 lags are needed, so the zero-padded linear correlation is one matrix product with a (T, L)
    matrix of shifted, z-scored regressors -- identical to the FFT form (``_xcorr``) without computing the other
    lags (on 194k voxels x 750 frames, the full-length FFT form cost ~5 s of device time)."""
    n_t = Y.shape[0]
    dev = Y.device
    rz = _z(np.asarray(r, dtype=np.float64)[None, :])[0]
    shifts = np.arange(-max_shift, max_shift + 1)
    Rs = np.zeros((n_t, shifts.size))
    for k, sh in enumerate(shifts):  # column k holds r(t - sh), zero outside the run
        if sh >= 0:
            Rs[sh:, k] = rz[: n_t - sh]
        else:
            Rs[: n_t + sh, k] = rz[-sh:]
    Rd = torch.as_tensor(Rs / n_t, dtype=torch.float32, device=dev)
    out = []
    for c0 in range(0, Y.shape[1], chunk):
        Yc = Y[:, c0:c0 + chunk]
        Yc = Yc - Yc.mean(dim=0, keepdim=True)
        sd = Yc.std(dim=0, unbiased=False)
        Yc = Yc / torch.where(sd > 0, sd, torch.ones_like(sd))[None, :]
        out.append(Yc.T @ Rd)
    return torch.cat(out, dim=0)


def xcorr_lag_map(
    bold: Any,
    mask: Any,
    regressor: np.ndarray,
    tr_s: float,
    *,
    lag_range_s: tuple[float, float] = (-10.0, 10.0),
    slice_timing_s: np.ndarray | None = None,
    slice_axis: int = 2,
    device: Any = None,
) -> LagMap:
    """Peak lag (s), peak correlation and half-maximum width (s) of every masked voxel against ``regressor``
    (sampled at the frame times). The search is restricted to ``lag_range_s``. ``bold`` may be a ``VoxelSeries``;
    FFT correlation and peak finding run on its device."""
    vs = prepare(bold, mask, slice_axis=slice_axis, device=device)
    r = np.asarray(regressor, dtype=np.float64).ravel()
    if r.size != vs.n_t:
        raise ValueError(f"regressor length {r.size} != n_frames {vs.n_t}")
    tr = float(tr_s)
    max_shift = int(np.ceil(max(abs(lag_range_s[0]), abs(lag_range_s[1])) / tr)) + 1
    cc = _xcorr_columns(vs.Y, r, max_shift)
    dev = cc.device
    lags = torch.arange(-max_shift, max_shift + 1, device=dev, dtype=torch.float32) * tr
    allowed = (lags >= lag_range_s[0]) & (lags <= lag_range_s[1])
    k = torch.argmax(torch.where(allowed[None, :], cc, torch.full_like(cc, -float("inf"))), dim=1)
    L = cc.shape[1]
    peak = cc.gather(1, k[:, None])[:, 0]
    ym = cc.gather(1, (k - 1).clamp(0, L - 1)[:, None])[:, 0]
    yp = cc.gather(1, (k + 1).clamp(0, L - 1)[:, None])[:, 0]
    denom = ym - 2 * peak + yp
    inner = (denom.abs() > 1e-12) & (k > 0) & (k < L - 1)
    delta = torch.where(inner, 0.5 * (ym - yp) / torch.where(inner, denom, torch.ones_like(denom)), torch.zeros_like(denom))
    delta = delta.clamp(-0.5, 0.5)
    lag = lags[k] + delta * tr
    peak_interp = peak - 0.25 * (ym - yp) * delta
    idx = torch.arange(L, device=dev)[None, :]
    below = cc < (0.5 * peak)[:, None]
    left = torch.where(below & (idx < k[:, None]), idx, torch.full_like(idx, -1)).max(dim=1).values
    right = torch.where(below & (idx > k[:, None]), idx, torch.full_like(idx, L)).min(dim=1).values
    width = (right - left - 1).float() * tr
    lag = lag.double().cpu().numpy()
    if slice_timing_s is not None:
        # voxel sampled at frame*TR + offset_z: measured lag = true lag - offset_z
        lag = lag + np.asarray(slice_timing_s, dtype=np.float64)[vs.slice_idx]
    return LagMap(lag_s=vs.to_map(lag), strength=vs.to_map(peak_interp), width_s=vs.to_map(width),
                  meta={"lag_range_s": tuple(lag_range_s), "tr_s": tr, "slice_timing_corrected": slice_timing_s is not None,
                        "device": vs.device, "device_source": vs.device_source})


def _fill(values: np.ndarray, m: np.ndarray) -> np.ndarray:
    out = np.full(m.shape, np.nan)
    out[m] = values
    return out


def shift_rows(r: np.ndarray, delays_s: np.ndarray, tr_s: float) -> np.ndarray:
    """Rows ``r(t - d)`` for each delay d (linear interpolation; edges held). Returns (n_delays, n_t)."""
    r = np.asarray(r, dtype=np.float64)
    n_t = r.size
    pos = np.arange(n_t)[None, :] - np.asarray(delays_s, dtype=np.float64)[:, None] / float(tr_s)
    pos = np.clip(pos, 0.0, n_t - 1.0)
    i0 = np.floor(pos).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_t - 1)
    frac = pos - i0
    return r[i0] * (1.0 - frac) + r[i1] * frac


def _moved(x: Any, slice_axis: int) -> np.ndarray:
    return np.moveaxis(np.asarray(x.numpy() if hasattr(x, "numpy") else x, dtype=np.float64), slice_axis, 2)


def _shift_columns(Y: torch.Tensor, d_s: torch.Tensor, tr_s: float) -> torch.Tensor:
    """Columns ``y(t + d)`` (linear interpolation; edges held), i.e. each column advanced by its own delay."""
    n_t = Y.shape[0]
    pos = (torch.arange(n_t, device=Y.device, dtype=torch.float32)[:, None] + d_s[None, :] / float(tr_s)).clamp(0, n_t - 1)
    i0 = pos.floor().long()
    i1 = (i0 + 1).clamp(max=n_t - 1)
    frac = pos - i0.float()
    return Y.gather(0, i0) * (1 - frac) + Y.gather(0, i1) * frac


def refine_regressor(
    bold: Any,
    mask: Any,
    lagmap: LagMap,
    tr_s: float,
    *,
    method: str = "pca",
    var_frac: float = 0.8,
    strength_quantile: float = 0.5,
    slice_axis: int = 2,
    device: Any = None,
) -> np.ndarray:
    """New regressor from lag-aligned voxels whose strength is at or above the ``strength_quantile`` of the mask
    (algorithm parameter). ``method`` 'pca' projects the mean aligned series onto the leading right singular vectors
    holding ``var_frac`` of the variance (= the voxel mean of the rank-k reconstruction; computed from the T x T Gram
    matrix), 'mean' averages the aligned voxels. Returned z-scored."""
    vs = prepare(bold, mask, slice_axis=slice_axis, device=device)
    lag = _moved(lagmap.lag_s, 2)[vs.nz] if np.ndim(_moved(lagmap.lag_s, 2)) == 3 else np.asarray(lagmap.lag_s)
    strength = _moved(lagmap.strength, 2)[vs.nz] if np.ndim(_moved(lagmap.strength, 2)) == 3 else np.asarray(lagmap.strength)
    ok = np.isfinite(lag) & np.isfinite(strength)
    thr = float(np.quantile(strength[ok], float(strength_quantile)))
    sel = np.flatnonzero(ok & (strength >= thr))
    dev = vs.device
    Ys = vs.Y.index_select(1, torch.as_tensor(sel, device=dev))
    Ys = (Ys - Ys.mean(dim=0, keepdim=True)) / Ys.std(dim=0, unbiased=False).clamp_min(1e-12)[None, :]
    A = _shift_columns(Ys, torch.as_tensor(lag[sel], dtype=torch.float32, device=dev), tr_s)  # (T, Vsel)
    mean_series = A.mean(dim=1).double().cpu().numpy()
    if method == "mean":
        return _z(mean_series[None])[0]
    if method != "pca":
        raise ValueError("method must be 'pca' or 'mean'")
    Ac = A - A.mean(dim=0, keepdim=True)  # each aligned voxel series centred (as the former row-centred SVD)
    G = (Ac @ Ac.T).double().cpu().numpy()  # (T, T)
    evals, evecs = np.linalg.eigh(G)
    evals, evecs = evals[::-1].clip(min=0), evecs[:, ::-1]
    k = int(np.searchsorted(np.cumsum(evals) / np.sum(evals), float(var_frac)) + 1)
    m = Ac.mean(dim=1).double().cpu().numpy()
    return _z((evecs[:, :k] @ (evecs[:, :k].T @ m))[None])[0]


def _median3_masked(lag: np.ndarray, m: np.ndarray, device: Any) -> np.ndarray:
    """3x3x3 neighbourhood median with out-of-mask voxels filled by the mask median (edges replicated), on device."""
    import torch.nn.functional as F

    dev = "cpu"  # a 27-element median per voxel: 0.03 s on CPU vs 1.2 s on MPS (104x104x72); ``device`` is ignored
    filled = np.where(m, lag, np.nanmedian(lag[m])).astype(np.float32)
    x = torch.as_tensor(filled, device=dev)[None, None]
    x = F.pad(x, (1, 1, 1, 1, 1, 1), mode="replicate")[0, 0]
    patches = x.unfold(0, 3, 1).unfold(1, 3, 1).unfold(2, 3, 1)  # (X, Y, Z, 3, 3, 3)
    return patches.reshape(*patches.shape[:3], 27).median(dim=-1).values.cpu().numpy().astype(np.float64)


def despeckle_lags(lagmap: LagMap, mask: Any, *, thresh_s: float = 5.0, passes: int = 4, slice_axis: int = 2,
                   device: Any = None) -> LagMap:
    """Replace lags differing from their 3x3x3 neighbourhood median by more than ``thresh_s`` with that median."""
    from ..device import resolve_device

    lag = _moved(lagmap.lag_s, slice_axis).copy()
    m = as_mask(mask, lag.shape, slice_axis) & np.isfinite(lag)
    dev = lagmap.meta.get("device") or resolve_device(device)
    n_fixed = 0
    for _ in range(int(passes)):
        med = _median3_masked(lag, m, dev)
        bad = m & (np.abs(lag - med) > float(thresh_s))
        if not np.any(bad):
            break
        lag[bad] = med[bad]
        n_fixed += int(bad.sum())
    ref = lagmap.lag_s if hasattr(lagmap.lag_s, "spacing") else None
    out = _wrap_like(lag, ref, slice_axis)
    return LagMap(lag_s=out, strength=lagmap.strength, width_s=lagmap.width_s,
                  meta={**lagmap.meta, "despeckled_voxels": n_fixed, "despeckle_thresh_s": float(thresh_s)})


def _wrap_like(arr: np.ndarray, ref3: Any, slice_axis: int) -> Any:
    out = np.moveaxis(arr, 2, slice_axis)
    if ref3 is None:
        return out
    import ants

    return ants.from_numpy(out.astype(np.float32), origin=ref3.origin, spacing=ref3.spacing, direction=ref3.direction)


def derivative_ratio_delay(
    bold: Any,
    mask: Any,
    regressor: np.ndarray,
    tr_s: float,
    *,
    train_range_s: tuple[float, float] = (-3.0, 3.0),
    n_train: int = 301,
    slice_axis: int = 2,
) -> tuple[Any, dict]:
    """Delay (s, positive = voxel follows regressor) from the derivative/regressor coefficient ratio.

    Calibration: shift the regressor by each delay in ``train_range_s``, fit it with [r, r', 1] and record the ratio;
    the mapping is kept on the monotone run around zero delay. Voxel ratios outside that run return NaN.
    """
    data, ref = as_4d(bold, slice_axis)
    m = as_mask(mask, data.shape[:3], slice_axis)
    r = _z(np.asarray(regressor, dtype=np.float64)[None])[0]
    dr = np.gradient(r)
    X = np.column_stack([r, dr, np.ones_like(r)])
    pinv = np.linalg.pinv(X)
    delays = np.linspace(float(train_range_s[0]), float(train_range_s[1]), int(n_train))
    B = pinv @ shift_rows(r, delays, tr_s).T
    ratios = B[1] / np.where(np.abs(B[0]) > 1e-12, B[0], np.nan)
    i0 = int(np.argmin(np.abs(delays)))
    sgn = np.sign(np.nanmedian(np.diff(ratios)))
    lo = i0
    while lo > 0 and np.isfinite(ratios[lo - 1]) and np.sign(ratios[lo] - ratios[lo - 1]) == sgn:
        lo -= 1
    hi = i0
    while hi < len(ratios) - 1 and np.isfinite(ratios[hi + 1]) and np.sign(ratios[hi + 1] - ratios[hi]) == sgn:
        hi += 1
    rr, dd = ratios[lo:hi + 1], delays[lo:hi + 1]
    order = np.argsort(rr)
    rr, dd = rr[order], dd[order]
    Bv = pinv @ data[m].T
    vr = Bv[1] / np.where(np.abs(Bv[0]) > 1e-12, Bv[0], np.nan)
    est = np.interp(vr, rr, dd, left=np.nan, right=np.nan)
    est[~np.isfinite(vr)] = np.nan
    return to_output(_fill(est, m), ref, slice_axis), {"valid_delay_range_s": (float(dd.min()), float(dd.max())),
                                                       "train_range_s": tuple(train_range_s)}


def lagged_regression(
    bold: Any,
    mask: Any,
    regressor: np.ndarray,
    lag_s: Any,
    tr_s: float,
    *,
    slice_axis: int = 2,
    device: Any = None,
) -> LaggedFit:
    """Remove ``beta_v * r(t - lag_v)`` from every voxel (on the device); voxels without a finite lag are left
    unchanged and get NaN beta/R^2. ``lag_s`` is a 3-D map or a (V,) vector in ``VoxelSeries`` column order.
    ``cleaned`` is 4-D for image/array input and (T, V) (temporal means restored) for a ``VoxelSeries``."""
    as_columns = isinstance(bold, VoxelSeries)
    vs = prepare(bold, mask, slice_axis=slice_axis, device=device)
    lag_arr = _moved(lag_s, 2)
    lag = lag_arr[vs.nz] if lag_arr.ndim == 3 else lag_arr.ravel()
    ok = np.isfinite(lag)
    dev = vs.device
    okt = torch.as_tensor(np.flatnonzero(ok), device=dev)
    r = torch.as_tensor(np.asarray(regressor, dtype=np.float64), dtype=torch.float32, device=dev)
    R = _shift_columns(r[:, None].expand(-1, okt.numel()), -torch.as_tensor(lag[ok], dtype=torch.float32, device=dev), tr_s)
    Rc = R - R.mean(dim=0, keepdim=True)
    Yc = vs.Y.index_select(1, okt)
    rr = (Rc * Rc).sum(dim=0)
    beta = torch.where(rr > 0, (Rc * Yc).sum(dim=0) / torch.where(rr > 0, rr, torch.ones_like(rr)), torch.zeros_like(rr))
    resid = Yc - beta[None, :] * Rc
    ss = (Yc * Yc).sum(dim=0)
    r2 = torch.where(ss > 0, 1.0 - (resid * resid).sum(dim=0) / torch.where(ss > 0, ss, torch.ones_like(ss)),
                     torch.full_like(ss, float("nan")))
    cleaned = vs.Y.clone()
    cleaned[:, okt] = resid
    cleaned = cleaned + torch.as_tensor(vs.mean, dtype=torch.float32, device=dev)[None, :]
    beta_v = np.full(vs.n_vox, np.nan)
    r2_v = np.full(vs.n_vox, np.nan)
    beta_v[ok] = beta.double().cpu().numpy()
    r2_v[ok] = r2.double().cpu().numpy()
    if as_columns:
        return LaggedFit(cleaned=cleaned, beta=vs.to_map(beta_v), r2=vs.to_map(r2_v))
    full = vs.to_4d(cleaned)
    if vs.ref is None:  # restore the out-of-mask voxels of an array input
        data = np.asarray(bold, dtype=np.float32).copy()
        data[vs.nz] = np.asarray(full)[vs.nz]
        full = data
    return LaggedFit(cleaned=full, beta=vs.to_map(beta_v), r2=vs.to_map(r2_v))
