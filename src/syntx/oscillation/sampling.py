"""Aliasing bookkeeping and slice-sorted resampling of a physiological driver waveform.

A 2-D multislice series samples each slice once per TR, but different slices at different offsets. Averaging the
masked voxels of each slice and interleaving those slice series in acquisition order yields one waveform sampled
``n_steps / TR`` times per second, where ``n_steps`` is the number of distinct slice offsets (multiband groups fired
together count once). This is the idea behind rapidtide ``happy``'s slice-sorted averaging and WHOCARES'
hyper-sampling; at TR 0.8 s with 8 steps it samples at 10 Hz, enough to resolve a 1 Hz cardiac rhythm that the volume
series (1.25 Hz) aliases.

Assumes the driver acts (near) synchronously across the brain within a TR; regional delays smear the slice series
together. Slice-to-slice gain differences are removed by normalising every slice-step series to unit MAD.
Voxel series are detrended and scaled to unit SD on the device once per ``VoxelSeries`` (the former per-call
per-voxel MAD took 16 s of a 57 s physio stage on 194k voxels x 750 frames).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from .voxels import normalized, prepare


@dataclass(frozen=True)
class Waveform:
    times_s: np.ndarray  # uniform grid, seconds from the first acquisition
    values: np.ndarray
    fs_hz: float
    n_steps: int


def alias_frequency(f_hz: float, fs_hz: float) -> float:
    """Apparent frequency in [0, fs/2] of a sinusoid at ``f_hz`` sampled at ``fs_hz``."""
    fs = float(fs_hz)
    return float(abs(float(f_hz) - fs * round(float(f_hz) / fs)))


def alias_candidates(apparent_hz: float, fs_hz: float, band_hz: tuple[float, float], max_fold: int = 4) -> np.ndarray:
    """True frequencies ``k*fs +/- apparent`` (k = 0..max_fold) inside ``band_hz`` that alias to ``apparent_hz``."""
    fs, fa = float(fs_hz), float(apparent_hz)
    cands = {abs(k * fs + s * fa) for k in range(int(max_fold) + 1) for s in (-1.0, 1.0)}
    lo, hi = float(band_hz[0]), float(band_hz[1])
    return np.array(sorted(c for c in cands if lo <= c <= hi), dtype=np.float64)


def _mad_scale(y: np.ndarray) -> float:
    med = np.median(y)
    mad = 1.4826 * float(np.median(np.abs(y - med)))
    return mad if mad > 0 else 1.0


def slice_sorted_waveform(
    bold: Any,
    mask: Any,
    times: np.ndarray,
    *,
    weights: Any = None,
    detrend_order: int = 3,
    slice_axis: int = 2,
    tol_s: float = 1e-3,
    device: Any = None,
) -> Waveform:
    """Driver waveform sampled at the slice rate.

    Parameters
    ----------
    bold : 4-D ANTsImage/array or ``VoxelSeries``
        Motion-corrected, NOT slice-time-corrected series (``mask`` ignored for a ``VoxelSeries``).
    times : ndarray (n_slices, n_frames)
        Acquisition time of every slice and frame (``timing.acquisition_times``).
    weights : optional
        Non-negative voxel weights: a 3-D image/array in the original layout or a (V,) vector in ``VoxelSeries``
        column order (``estimate_driver`` passes vessel weights on later passes).

    Every voxel series is detrended (degree ``detrend_order``) and scaled to unit SD once (cached on the
    ``VoxelSeries``); each slice step is then a weighted column mean on the device, scaled to unit MAD.

    Returns
    -------
    Waveform on a uniform grid at ``n_steps / TR`` Hz (linear interpolation of the interleaved slice-step series).
    """
    import torch

    vs = prepare(bold, mask, slice_axis=slice_axis, device=device)
    times = np.asarray(times, dtype=np.float64)
    if times.shape != (vs.n_slices, vs.n_t):
        raise ValueError(f"times shape {times.shape} != (n_slices, n_frames) {(vs.n_slices, vs.n_t)}")
    Yn = normalized(vs, detrend_order)
    if weights is None:
        w = torch.ones(vs.n_vox, dtype=torch.float32, device=vs.device)
    else:
        wv = np.asarray(weights.numpy() if hasattr(weights, "numpy") else weights, dtype=np.float64)
        wv = wv if wv.ndim == 1 else wv[vs.nz]
        w = torch.as_tensor(wv, dtype=torch.float32, device=vs.device)
    groups = vs.slice_groups()
    offsets = times[:, 0] - times[:, 0].min()
    step_of_slice = np.round(offsets / float(tol_s)).astype(np.int64)
    steps = np.unique(step_of_slice)
    step_series, step_times = [], []
    for st in steps:
        zs = [int(z) for z in np.flatnonzero(step_of_slice == st) if int(z) in groups]
        if not zs:
            continue
        idx = torch.cat([groups[z] for z in zs])
        wz = w[idx]
        wsum = float(wz.sum())
        if wsum <= 0.0:
            continue
        series = ((Yn.index_select(1, idx) @ wz) / wsum).double().cpu().numpy()
        step_series.append(series / _mad_scale(series))
        step_times.append(times[zs[0]])
    if len(step_series) < 2:
        raise ValueError("slice_sorted_waveform needs at least two slice steps with masked voxels")

    t_all = np.concatenate(step_times)
    v_all = np.concatenate(step_series)
    order = np.argsort(t_all, kind="stable")
    t_all, v_all = t_all[order], v_all[order]
    tr = float(np.median(np.diff(times[0]))) if vs.n_t > 1 else float("nan")
    n_steps = int(steps.size)  # acquisition steps per TR; a step with no masked voxels leaves a gap, not a new rate
    fs = n_steps / tr
    grid = t_all[0] + np.arange(int(np.floor((t_all[-1] - t_all[0]) * fs)) + 1) / fs
    return Waveform(times_s=grid, values=np.interp(grid, t_all, v_all), fs_hz=float(fs), n_steps=int(n_steps))
