"""Instantaneous phase of a driver waveform and its value at every (slice, frame) acquisition time.

A harmonic model in the instantaneous phase ``phi(t)`` (cos/sin of ``h * phi``) follows heart- or breathing-rate
drift that a fixed ``2 pi f t`` model smears; with recorded physiology this is RETROICOR (Glover et al. 2000), here
``phi`` comes from the image itself (cf. rapidtide ``happy``'s analytic phase projection).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy.signal import butter, hilbert, sosfiltfilt

from .sampling import Waveform, slice_sorted_waveform
from .voxels import prepare


@dataclass(frozen=True)
class DriverPhase:
    times_s: np.ndarray
    phase_unwrapped: np.ndarray  # radians
    inst_freq_hz: np.ndarray
    envelope: np.ndarray
    band_hz: tuple[float, float]


@dataclass(frozen=True)
class DriverEstimate:
    waveform: Waveform
    phase: DriverPhase
    vessel_weights: np.ndarray | None  # weights used on the final pass, 3-D, original layout
    passes: list[dict] = field(default_factory=list)


def instantaneous_phase(wf: Waveform, band_hz: tuple[float, float], filter_order: int = 4) -> DriverPhase:
    """Zero-phase Butterworth band-pass of ``wf`` then the analytic-signal (Hilbert) phase, unwrapped."""
    lo, hi = float(band_hz[0]), float(band_hz[1])
    nyq = 0.5 * float(wf.fs_hz)
    if not (0.0 < lo < hi < nyq):
        raise ValueError(f"band {band_hz} Hz must lie inside (0, Nyquist={nyq:.3f}) of the {wf.n_steps}-step waveform")
    sos = butter(int(filter_order), [lo, hi], btype="bandpass", fs=float(wf.fs_hz), output="sos")
    x = sosfiltfilt(sos, wf.values - np.mean(wf.values))
    z = hilbert(x)
    ph = np.unwrap(np.angle(z))
    inst = np.gradient(ph) * float(wf.fs_hz) / (2.0 * np.pi)
    return DriverPhase(times_s=wf.times_s, phase_unwrapped=ph, inst_freq_hz=inst, envelope=np.abs(z),
                       band_hz=(lo, hi))


def phase_at(driver: DriverPhase, times: np.ndarray) -> np.ndarray:
    """Driver phase (unwrapped radians) at arbitrary acquisition times; times outside the waveform span take the edge
    phase extended at the edge instantaneous frequency."""
    t = np.asarray(times, dtype=np.float64)
    out = np.interp(t, driver.times_s, driver.phase_unwrapped)
    before, after = t < driver.times_s[0], t > driver.times_s[-1]
    out[before] = driver.phase_unwrapped[0] - 2 * np.pi * driver.inst_freq_hz[0] * (driver.times_s[0] - t[before])
    out[after] = driver.phase_unwrapped[-1] + 2 * np.pi * driver.inst_freq_hz[-1] * (t[after] - driver.times_s[-1])
    return out


def estimate_driver(
    bold: Any,
    mask: Any,
    times: np.ndarray,
    band_hz: tuple[float, float],
    *,
    n_passes: int = 2,
    harmonics: int = 2,
    vessel_quantile: float = 0.95,
    slice_axis: int = 2,
    filter_order: int = 4,
    device: Any = None,
) -> DriverEstimate:
    """Multi-pass driver estimate.

    Pass 1 averages every masked voxel. Each later pass fits ``harmonics`` harmonics of the current phase to every
    voxel and re-estimates the waveform from voxels whose partial R^2 is at or above the ``vessel_quantile`` of the
    mask (weights = partial R^2 there, 0 elsewhere), concentrating the average on voxels that carry the driver.
    ``vessel_quantile`` is an algorithm parameter, not a quality cutoff. ``bold`` may be a ``VoxelSeries``.
    ``vessel_weights`` is returned as a 3-D array in the original layout (None after a single pass).
    """
    from .harmonic_glm import partial_r2_columns

    vs = prepare(bold, mask, slice_axis=slice_axis, device=device)
    weights = None
    passes: list[dict] = []
    wf = slice_sorted_waveform(vs, None, times)
    ph = instantaneous_phase(wf, band_hz, filter_order)
    for k in range(int(n_passes)):
        passes.append({"pass": k + 1, "n_steps": wf.n_steps, "fs_hz": wf.fs_hz,
                       "median_inst_freq_hz": float(np.median(ph.inst_freq_hz)),
                       "n_weighted_voxels": None if weights is None else int(np.sum(weights > 0))})
        if k == int(n_passes) - 1:
            break
        r2 = partial_r2_columns(vs, phase_at(ph, times), list(range(1, int(harmonics) + 1)))
        finite = np.isfinite(r2)
        if not np.any(finite):
            break
        thr = float(np.quantile(r2[finite], float(vessel_quantile)))
        weights = np.where(finite & (r2 >= thr), np.maximum(r2, 0.0), 0.0)
        wf = slice_sorted_waveform(vs, None, times, weights=weights)
        ph = instantaneous_phase(wf, band_hz, filter_order)
    vessel = None
    if weights is not None:
        vessel = np.zeros(vs.shape)
        vessel[vs.nz] = weights
    return DriverEstimate(waveform=wf, phase=ph, vessel_weights=vessel, passes=passes)


def signal_phase(values: np.ndarray, times_s: np.ndarray, band_hz: tuple[float, float],
                 filter_order: int = 4) -> DriverPhase:
    """Analytic phase of a regularly sampled 1-D signal (e.g. the motion solver's per-volume ``pe_b0_shift_mm``).

    The band's upper edge is clipped to 0.95 x the sampling Nyquist frequency (recorded in ``band_hz``); raises when
    the clipped band is empty."""
    t = np.asarray(times_s, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if t.size != v.size or t.size < 8:
        raise ValueError("signal_phase needs matching times and values with at least 8 samples")
    fs = 1.0 / float(np.median(np.diff(t)))
    lo, hi = float(band_hz[0]), min(float(band_hz[1]), 0.95 * 0.5 * fs)
    if not lo < hi:
        raise ValueError(f"band {band_hz} Hz has no room below the sampling Nyquist {0.5 * fs:.3f} Hz")
    wf = Waveform(times_s=t, values=v, fs_hz=fs, n_steps=1)
    return instantaneous_phase(wf, (lo, hi), filter_order)


def fuse_phases(phases: list[tuple[DriverPhase, float]], times_s: np.ndarray | None = None) -> tuple[DriverPhase, dict]:
    """Weighted circular fusion of phase estimates of the same rhythm from different sources.

    Each ``(DriverPhase, weight)`` is evaluated on a common grid (``times_s``; default the first phase's grid),
    rotated by its mean phase offset to the first (sources differ by a constant delay/sign), and the unit phasors are
    summed with the weights (e.g. ``antsxqc.metrics.waveform_peak_prominence`` of each source's waveform). Returns the
    fused phase and an audit with offsets, weights and the pairwise phase-locking to the first source.
    Measured (ds006926, 10 subjects, respiration vs belt): BOLD driver PLV 0.86 (worst 0.64), motion-solver B0 shift
    0.92 (worst 0.82), fused 0.92 (worst 0.89)."""
    if not phases:
        raise ValueError("fuse_phases needs at least one phase")
    ref = phases[0][0]
    t = ref.times_s if times_s is None else np.asarray(times_s, dtype=np.float64)
    ph0 = phase_at(ref, t)
    z = np.zeros(t.size, dtype=np.complex128)
    audit = {"weights": [], "offset_rad": [], "plv_to_first": []}
    for dp, w in phases:
        ph = phase_at(dp, t)
        off = float(np.angle(np.mean(np.exp(1j * (ph0 - ph)))))
        plv = float(np.abs(np.mean(np.exp(1j * (ph0 - ph)))))
        w = float(w) if np.isfinite(w) and w > 0 else 0.0
        z += w * np.exp(1j * (ph + off))
        audit["weights"].append(w)
        audit["offset_rad"].append(off)
        audit["plv_to_first"].append(plv)
    if not np.any(np.abs(z) > 0):
        raise ValueError("fuse_phases: all weights are zero")
    phi = np.unwrap(np.angle(z))
    fs = 1.0 / float(np.median(np.diff(t)))
    fused = DriverPhase(times_s=t, phase_unwrapped=phi, inst_freq_hz=np.gradient(phi) * fs / (2 * np.pi),
                        envelope=np.abs(z), band_hz=ref.band_hz)
    return fused, audit
