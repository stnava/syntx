"""Per-slice acquisition times of a 2-D multislice (incl. multiband) series."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..acquisition_axes import _sidecar_dict


def slice_timing_from_sidecar(sidecar: Any) -> np.ndarray | None:
    """BIDS ``SliceTiming`` (seconds from volume start) as float64, or None when the sidecar has none."""
    st = _sidecar_dict(sidecar).get("SliceTiming")
    if not st:
        return None
    return np.asarray(st, dtype=np.float64)


def acquisition_times(n_frames: int, tr_s: float, slice_timing_s: Any) -> np.ndarray:
    """Acquisition time (s) of every (slice, frame): ``slice_timing_s[z] + frame * tr_s``, shape (n_slices, n_frames)."""
    st = np.asarray(slice_timing_s, dtype=np.float64).ravel()
    if float(tr_s) <= 0.0:
        raise ValueError("tr_s must be > 0")
    if st.size == 0 or np.any(st < 0.0) or np.any(st >= float(tr_s)):
        raise ValueError(f"slice_timing_s must lie in [0, TR={tr_s}); got min {st.min() if st.size else None}, "
                         f"max {st.max() if st.size else None}")
    return st[:, None] + np.arange(int(n_frames), dtype=np.float64)[None, :] * float(tr_s)


def distinct_slice_steps(slice_timing_s: Any, tol_s: float = 1e-3) -> int:
    """Number of distinct acquisition offsets within a TR (slices fired together in a multiband group count once)."""
    st = np.sort(np.asarray(slice_timing_s, dtype=np.float64).ravel())
    if st.size == 0:
        return 0
    return int(1 + np.sum(np.diff(st) > float(tol_s)))
