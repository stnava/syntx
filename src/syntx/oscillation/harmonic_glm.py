"""Slice-timing-aware voxelwise harmonic GLM in a phase angle ``theta`` (fixed ``2 pi f t`` or a driver phase).

Model per voxel, for the slice's own acquisition times:

    y(t) = sum_h [ a_h sin(h theta(t)) + b_h cos(h theta(t)) ] + c_0 + sum_d c_d P_d(t) + N(t) g + e

with ``P_d`` Legendre-like drift polynomials on frame index and optional nuisance columns ``N``. Column order is the
harmonic pairs, then the intercept, then drift, then nuisance -- with ``drift_order=0`` and no nuisance this is exactly
antsxslowflow's former ``_build_harmonic_design``.

Fundamental amplitude ``A_1 = sqrt(a_1^2 + b_1^2)`` and phase ``phi_1 = atan2(a_1, b_1)`` so that the fitted
fundamental is ``A_1 cos(theta - phi_1)``. ``amplitude_rician`` subtracts the exact OLS variance of (a_1, b_1).
Evidence is the F-test of all harmonic columns against the reduced (intercept + drift + nuisance) model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
from scipy.stats import f as _f, norm as _norm

import torch

from ._io import as_4d, as_mask
from .stats import information_score
from .voxels import VoxelSeries, prepare


@dataclass(frozen=True)
class HarmonicDesign:
    X: np.ndarray
    columns: list[str]
    pair_columns: list[tuple[int, int]]
    orders: list[int]


@dataclass(frozen=True)
class HarmonicFit:
    amplitude: Any             # fundamental amplitude A_1
    amplitude_rician: Any      # sqrt(max(0, A_1^2 - Var(a_1) - Var(b_1)))
    total_amplitude: Any       # sqrt(sum over harmonics of a_h^2 + b_h^2)
    phase_rad: Any             # phi_1 in (-pi, pi]
    harmonic_amplitudes: list  # A_h per included order
    rise_fraction: Any         # trough->peak share of the fitted cycle (0.5 symmetric; NaN with one harmonic)
    evidence_f: Any
    evidence_p: Any
    evidence_z: Any
    partial_r2: Any
    residual_lag1: Any
    residual_sigma: Any
    fitted: Any = None         # harmonic part only: 4-D (return_fitted=True) or (T, V) ("matrix")
    meta: dict = field(default_factory=dict)


def fixed_frequency_theta(times: np.ndarray, frequency_hz: float) -> np.ndarray:
    """``2 pi f t`` for an array of acquisition times."""
    return 2.0 * np.pi * float(frequency_hz) * np.asarray(times, dtype=np.float64)


def orders_in_range(frequency_hz: float, harmonics: int, freq_range_hz: tuple[float, float] | None) -> list[int]:
    """Harmonic orders ``h`` whose frequency ``h * f`` lies in ``freq_range_hz`` (all of 1..harmonics when None)."""
    out = []
    for h in range(1, int(harmonics) + 1):
        f = float(frequency_hz) * h
        if freq_range_hz is None or (freq_range_hz[0] <= f <= freq_range_hz[1]):
            out.append(h)
    return out


def harmonic_design(
    theta: np.ndarray,
    *,
    harmonics: int = 1,
    orders: Sequence[int] | None = None,
    drift_order: int = 0,
    nuisance: np.ndarray | None = None,
) -> HarmonicDesign:
    """Design matrix for one slice: ``theta`` (n_t,) radians; ``orders`` overrides ``1..harmonics``."""
    th = np.asarray(theta, dtype=np.float64).ravel()
    n_t = th.size
    ords = list(range(1, int(harmonics) + 1)) if orders is None else [int(h) for h in orders]
    cols, names = [], []
    for h in ords:
        cols += [np.sin(h * th), np.cos(h * th)]
        names += [f"sin{h}", f"cos{h}"]
    cols.append(np.ones(n_t))
    names.append("intercept")
    if int(drift_order) > 0:
        u = np.linspace(-1.0, 1.0, n_t)
        for d in range(1, int(drift_order) + 1):
            cols.append(np.polynomial.legendre.legval(u, [0] * d + [1]))
            names.append(f"drift{d}")
    if nuisance is not None:
        N = np.asarray(nuisance, dtype=np.float64).reshape(n_t, -1)
        for j in range(N.shape[1]):
            cols.append(N[:, j] - N[:, j].mean())
            names.append(f"nuisance{j}")
    return HarmonicDesign(X=np.column_stack(cols), columns=names,
                          pair_columns=[(2 * i, 2 * i + 1) for i in range(len(ords))], orders=ords)


SLICE_CHUNK = 24  # slices per batched product: fixed shapes (one MPS kernel compile), bounded memory; SOCOM 104x104x72x750 physio cold/warm: per-slice loop 9.3/3.9 s, chunk 8 5.4/4.4, 16 5.3/4.5, 24 4.4/4.1, 72 4.5/4.2


def _slice_batches(vs: VoxelSeries, Y: torch.Tensor, designs: np.ndarray, q: int):
    """Yield per-chunk tensors for batched per-slice OLS.

    ``designs`` (S, T, p) float64 are the per-slice design matrices in ``vs.padded_groups()`` order. Projections
    ``M = (X'X)^+ X'`` of the full and reduced (columns q:) designs are formed on the host in one stacked call and
    moved to the device once. Each chunk of ``SLICE_CHUNK`` slices (the last padded with repeats of a real slice whose
    columns are masked out) yields (sl, Yg, X, M, Xr, Mr, inv_diag01, gidx, valid) with Yg (C, T, G)."""
    zs, gidx, valid = vs.padded_groups()
    dev = vs.device
    f32 = torch.float32
    S, T, p = designs.shape
    inv = np.linalg.pinv(np.einsum("stp,stq->spq", designs, designs))
    M = inv @ designs.transpose(0, 2, 1)
    Xr = designs[:, :, q:]
    Mr = np.linalg.pinv(np.einsum("stp,stq->spq", Xr, Xr)) @ Xr.transpose(0, 2, 1)
    to = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=f32, device=dev)  # noqa: E731
    Xd, Md, Xrd, Mrd = to(designs), to(M), to(Xr), to(Mr)
    floor = torch.as_tensor(inv[:, 0, 0] + inv[:, 1, 1], dtype=f32, device=dev) if q else None
    Yext = torch.cat([Y, torch.zeros((T, 1), dtype=Y.dtype, device=dev)], dim=1)
    for c0 in range(0, S, SLICE_CHUNK):
        sl = list(range(c0, min(S, c0 + SLICE_CHUNK)))
        pad = SLICE_CHUNK - len(sl)
        sl_full = sl + [sl[-1]] * pad
        idx = torch.as_tensor(sl_full, device=dev)
        g = gidx.index_select(0, idx)
        v = valid.index_select(0, idx).clone()
        if pad:
            v[len(sl):] = False
        Yg = Yext.index_select(1, g.reshape(-1)).reshape(T, SLICE_CHUNK, -1).permute(1, 0, 2)
        yield (idx, Yg, Xd.index_select(0, idx), Md.index_select(0, idx), Xrd.index_select(0, idx),
               Mrd.index_select(0, idx), None if floor is None else floor.index_select(0, idx), g, v)


def _fit_columns(
    vs: VoxelSeries,
    theta: np.ndarray,
    ords: list[int],
    *,
    drift_order: int,
    nuisance: np.ndarray | None,
    frames: slice | None,
    minimal: bool,
    fitted: bool,
) -> dict:
    """Batched OLS of every voxel column against its slice's design, on ``vs.device`` (float32).

    Slices are processed in fixed-size chunks of padded voxel groups (``_slice_batches``): every product has one shape
    regardless of how many voxels a slice holds, and the per-slice projections cross to the device once per fit."""
    Y = vs.Y if frames is None else vs.Y[frames]
    Y = Y - Y.mean(dim=0, keepdim=True)
    n_t, n_v = int(Y.shape[0]), int(Y.shape[1])
    th = theta if frames is None else theta[:, frames]
    nu = None if nuisance is None else (np.asarray(nuisance, dtype=np.float64).reshape(theta.shape[1], -1)
                                        if frames is None else np.asarray(nuisance, dtype=np.float64)
                                        .reshape(theta.shape[1], -1)[frames])
    q = 2 * len(ords)
    dev = vs.device
    zs, _, _ = vs.padded_groups()
    designs = np.stack([harmonic_design(th[z], orders=ords, drift_order=drift_order, nuisance=nu).X for z in zs])
    p = designs.shape[2]
    dof = n_t - p
    if dof <= 0:
        raise ValueError(f"{n_t} frames cannot support {p} columns")
    keys = ("amp", "amp_r", "tot", "phs", "F", "pr2", "lag1", "sig")
    out = {k: torch.full((n_v + 1,), float("nan"), dtype=torch.float32, device=dev) for k in keys}
    coefs = torch.zeros((q, n_v + 1), dtype=torch.float32, device=dev)
    fit_m = torch.zeros((n_t, n_v + 1), dtype=torch.float32, device=dev) if fitted else None

    def put(key, vals, g, v):
        tgt = torch.where(v, g, torch.full_like(g, n_v)).reshape(-1)  # padding writes go to the spare column
        out[key][tgt] = vals.reshape(-1)

    def safe_div(a, b):
        return torch.where(b > 0, a / torch.where(b > 0, b, torch.ones_like(b)), torch.zeros_like(a))

    for _, Yg, X, M, Xr, Mr, floor, g, v in _slice_batches(vs, Y, designs, q):
        B = M @ Yg                                   # (C, p, G)
        R = Yg - X @ B
        rss = (R * R).sum(dim=1)                     # (C, G)
        Rr = Yg - Xr @ (Mr @ Yg)
        rss_r = (Rr * Rr).sum(dim=1)
        put("pr2", safe_div(rss_r - rss, rss_r), g, v)
        if minimal:
            continue
        s2 = rss / dof
        a1, b1 = B[:, 0, :], B[:, 1, :]
        put("amp", torch.sqrt(a1 * a1 + b1 * b1), g, v)
        put("amp_r", torch.sqrt(torch.clamp(a1 * a1 + b1 * b1 - s2 * floor[:, None], min=0.0)), g, v)
        put("tot", torch.sqrt((B[:, :q, :] ** 2).sum(dim=1)), g, v)
        put("phs", torch.atan2(a1, b1), g, v)
        put("F", safe_div((rss_r - rss) / q, s2), g, v)
        lead = R[:, :-1, :] - R[:, :-1, :].mean(dim=1, keepdim=True)
        lagd = R[:, 1:, :] - R[:, 1:, :].mean(dim=1, keepdim=True)
        den = torch.sqrt((lead * lead).sum(dim=1) * (lagd * lagd).sum(dim=1))
        put("lag1", safe_div((lead * lagd).sum(dim=1), den), g, v)
        put("sig", torch.sqrt(s2), g, v)
        tgt = torch.where(v, g, torch.full_like(g, n_v)).reshape(-1)
        coefs[:, tgt] = B[:, :q, :].permute(1, 0, 2).reshape(q, -1)
        if fit_m is not None:
            fit_m[:, tgt] = (X[:, :, :q] @ B[:, :q, :]).permute(1, 0, 2).reshape(n_t, -1)
    res = {k: v[:n_v].detach().cpu().numpy().astype(np.float64) for k, v in out.items()}
    res["coefs"] = coefs[:, :n_v]
    res["fitted"] = None if fit_m is None else fit_m[:, :n_v]
    res["dof"] = dof
    return res


def _rise_fraction(coefs: torch.Tensor, ords: list[int], n_grid: int = 360, chunk: int = 65536) -> np.ndarray:
    """Fraction of the cycle from trough to the following peak of each fitted periodic waveform (columns of coefs)."""
    g = torch.linspace(0.0, 2 * np.pi, n_grid + 1, device=coefs.device)[:-1]
    S = torch.cat([torch.stack([torch.sin(h * g), torch.cos(h * g)]) for h in ords])  # (q, n_grid)
    out = []
    for c0 in range(0, coefs.shape[1], chunk):
        wave = coefs[:, c0:c0 + chunk].T @ S
        ipk, itr = torch.argmax(wave, dim=1), torch.argmin(wave, dim=1)
        out.append((((ipk - itr) % n_grid).float() / float(n_grid)).cpu().numpy())
    return np.concatenate(out).astype(np.float64) if out else np.empty(0)


def fit_harmonic(
    bold: Any,
    mask: Any,
    *,
    theta: np.ndarray,
    harmonics: int = 1,
    orders: Sequence[int] | None = None,
    drift_order: int = 1,
    nuisance: np.ndarray | None = None,
    return_fitted: bool | str = False,
    frames: slice | None = None,
    slice_axis: int = 2,
    device: Any = None,
) -> HarmonicFit:
    """Voxelwise harmonic fit; ``theta`` is (n_slices, n_frames) radians (driver phase or ``fixed_frequency_theta``).

    ``bold`` is a 4-D ANTsImage/array or a prepared ``VoxelSeries`` (then ``mask`` is ignored). Batched OLS per slice
    on the resolved device (``device``; ``syntx.device`` policy when None). ``frames`` restricts the fit to a frame
    range (e.g. split halves). ``return_fitted=True`` adds the 4-D harmonic part, ``"matrix"`` the (T, V) matrix in
    ``VoxelSeries`` column order.
    """
    vs = prepare(bold, mask, slice_axis=slice_axis, device=device)
    theta = np.asarray(theta, dtype=np.float64)
    if theta.shape != (vs.n_slices, vs.n_t):
        raise ValueError(f"theta shape {theta.shape} != (n_slices, n_frames) {(vs.n_slices, vs.n_t)}")
    ords = list(range(1, int(harmonics) + 1)) if orders is None else [int(h) for h in orders]
    if not ords:
        raise ValueError("no harmonic orders to fit")
    q = 2 * len(ords)
    r = _fit_columns(vs, theta, ords, drift_order=int(drift_order), nuisance=nuisance, frames=frames, minimal=False,
                     fitted=bool(return_fitted))
    dof = r["dof"]
    pv = np.full(vs.n_vox, np.nan)
    zv = np.full(vs.n_vox, np.nan)
    ok = np.isfinite(r["F"])
    if dof is not None:
        pv[ok] = np.clip(_f.sf(r["F"][ok], q, dof), np.finfo(np.float64).tiny, 1.0)
        zv[ok] = np.maximum(_norm.isf(pv[ok]), 0.0)
    coefs = r["coefs"]
    hamps = [vs.to_map(torch.sqrt(coefs[2 * i] ** 2 + coefs[2 * i + 1] ** 2)) for i in range(len(ords))]
    rise = _rise_fraction(coefs, ords) if len(ords) > 1 else np.full(vs.n_vox, np.nan)
    fitted = None
    if return_fitted == "matrix":
        fitted = r["fitted"].detach().cpu().numpy()
    elif return_fitted:
        fitted = vs.to_4d(r["fitted"])
    return HarmonicFit(
        amplitude=vs.to_map(r["amp"]), amplitude_rician=vs.to_map(r["amp_r"]), total_amplitude=vs.to_map(r["tot"]),
        phase_rad=vs.to_map(r["phs"]), harmonic_amplitudes=hamps, rise_fraction=vs.to_map(rise),
        evidence_f=vs.to_map(r["F"]), evidence_p=vs.to_map(pv), evidence_z=vs.to_map(zv), partial_r2=vs.to_map(r["pr2"]),
        residual_lag1=vs.to_map(r["lag1"]), residual_sigma=vs.to_map(r["sig"]), fitted=fitted,
        meta={"orders": ords, "drift_order": int(drift_order), "n_nuisance": 0 if nuisance is None else
              int(np.asarray(nuisance).reshape(theta.shape[1], -1).shape[1]), "resid_dof": dof, "evidence_df": q,
              "frames": None if frames is None else (frames.start, frames.stop),
              "device": vs.device, "device_source": vs.device_source, "engine": "torch_batched_ols_per_slice"},
    )


def partial_r2_columns(vs: VoxelSeries, theta: np.ndarray, ords: list[int], drift_order: int = 1) -> np.ndarray:
    """(V,) partial R^2 of the harmonic columns only (cheap path used by driver passes)."""
    return _fit_columns(vs, np.asarray(theta, dtype=np.float64), ords, drift_order=drift_order, nuisance=None,
                        frames=None, minimal=True, fitted=False)["pr2"]


def _score_table_columns(vs: VoxelSeries, theta: np.ndarray, candidates, method: str, drift_order: int,
                         sel: np.ndarray | None) -> np.ndarray:
    """Per-column AIC/BIC for each candidate order set (batched per-slice OLS on the device). Columns are the
    selected voxels in slice-major order."""
    n_t = vs.n_t
    dev = vs.device
    zs, gidx, valid = vs.padded_groups()
    keep = valid if sel is None else (valid & torch.as_tensor(np.append(sel, False), device=dev)[gidx])
    order = torch.argsort(torch.where(keep, gidx, torch.full_like(gidx, vs.n_vox + 1)).reshape(-1), stable=True)
    n_keep = int(keep.sum())
    Y = vs.Y - vs.Y.mean(dim=0, keepdim=True)
    rows = []
    for ords in candidates:
        designs = np.stack([harmonic_design(theta[z], orders=list(ords), drift_order=drift_order).X for z in zs])
        rss_all = torch.full((len(zs), gidx.shape[1]), float("nan"), dtype=torch.float32, device=dev)
        for idx, Yg, X, M, _, _, _, _, _ in _slice_batches(vs, Y, designs, 2 * len(ords)):
            R = Yg - X @ (M @ Yg)
            rss_all[idx[: len(set(idx.tolist()))]] = (R * R).sum(dim=1)[: len(set(idx.tolist()))]
        rss = rss_all.reshape(-1)[order][:n_keep].double().cpu().numpy()
        rows.append(information_score(rss=rss, n_timepoints=n_t, n_params=designs.shape[2], method=method)
                    if n_keep else np.empty(0))
    return np.stack(rows)


def harmonic_score_table(
    bold: Any,
    mask: Any,
    *,
    theta: np.ndarray,
    candidates: Sequence[Sequence[int]],
    method: str = "bic",
    drift_order: int = 0,
    slice_axis: int = 2,
) -> np.ndarray:
    """Per-voxel information score (AIC/BIC, lower is better) of every candidate harmonic-order set.

    Returns (n_candidates, n_mask_voxels), voxels in slice-major order (slice by slice, C order within a slice).
    With a ``VoxelSeries`` the scores are computed on its device (``mask`` then selects a voxel subset); arrays and
    images use the float64 numpy path (antsxslowflow).
    Scores are log-likelihood based, so tables from independent series of the same voxels (e.g. velocity axes with
    their own residual variances) add.
    """
    name = str(method).strip().lower()
    if name not in {"bic", "aic"}:
        raise ValueError("method must be 'bic' or 'aic'")
    if isinstance(bold, VoxelSeries):  # device path; ``mask`` selects a subset of the prepared voxels
        theta = np.asarray(theta, dtype=np.float64)
        sel = None if mask is None else bold.columns(mask)
        return _score_table_columns(bold, theta, candidates, name, int(drift_order), sel)
    data, _ = as_4d(bold, slice_axis)
    m = as_mask(mask, data.shape[:3], slice_axis)
    n_t = data.shape[3]
    theta = np.asarray(theta, dtype=np.float64)
    if theta.shape != (data.shape[2], n_t):
        raise ValueError(f"theta shape {theta.shape} != (n_slices, n_frames) {(data.shape[2], n_t)}")
    rows = []
    for ords in candidates:
        per_voxel = []
        for z in range(data.shape[2]):
            sel = m[:, :, z]
            if not np.any(sel):
                continue  # an empty order set scores the intercept(+drift)-only model
            X = harmonic_design(theta[z], orders=list(ords), drift_order=drift_order).X
            Y = data[:, :, z, :][sel].T
            coef, *_ = np.linalg.lstsq(X, Y, rcond=1e-3)
            rss = np.sum((Y - X @ coef) ** 2, axis=0)
            per_voxel.append(information_score(rss=rss, n_timepoints=n_t, n_params=X.shape[1], method=name))
        rows.append(np.concatenate(per_voxel) if per_voxel else np.empty(0))
    return np.stack(rows)


def select_from_score_table(table: np.ndarray, method: str) -> tuple[int, dict]:
    """Harmonic count (1-based candidate index) minimising the median voxel score; ties go to the smaller count."""
    max_h = int(table.shape[0])
    scores: dict[str, float | None] = {}
    best_h, best = 1, None
    for i in range(max_h):
        if table.shape[1] == 0:
            scores[str(i + 1)] = None
            continue
        s = float(np.nanmedian(table[i]))
        scores[str(i + 1)] = s
        if best is None or s < best:
            best, best_h = s, i + 1
    return int(best_h), {"selection_method": str(method).strip().lower(), "candidate_harmonics": list(range(1, max_h + 1)),
                         "score_by_harmonic": scores, "selected_harmonic_count": int(best_h)}


def select_harmonic_count(
    bold: Any,
    mask: Any,
    *,
    theta: np.ndarray,
    max_harmonics: int,
    method: str | None = "bic",
    drift_order: int = 0,
    orders_for: Any = None,
    slice_axis: int = 2,
) -> tuple[int, dict]:
    """Choose the number of harmonics by the median voxel AIC/BIC over 1..``max_harmonics``.

    ``orders_for(h) -> list[int]`` maps a candidate count to the orders actually included (e.g. ``orders_in_range``
    for a frequency band); default ``1..h``. ``method`` None/'fixed' returns ``max_harmonics``. Use the same signal,
    frames, ``drift_order`` and ``orders_for`` as the fit the count is chosen for.
    """
    max_h = max(int(max_harmonics), 1)
    name = None if method is None else str(method).strip().lower()
    if name in {None, "", "fixed", "none"} or max_h == 1:
        return max_h, {"selection_method": "fixed", "candidate_harmonics": [max_h], "score_by_harmonic": {str(max_h): None}}
    cands = [list(range(1, h + 1)) if orders_for is None else list(orders_for(h)) for h in range(1, max_h + 1)]
    table = harmonic_score_table(bold, mask, theta=theta, candidates=cands, method=name, drift_order=drift_order,
                                 slice_axis=slice_axis)
    return select_from_score_table(table, name)
