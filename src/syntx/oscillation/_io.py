"""Array/ANTsImage boundary helpers for ``syntx.oscillation``.

Public functions accept either an ``ants.ANTsImage`` (preferred; geometry is carried to the outputs) or a numpy array
in the same voxel layout. Numpy appears only inside a function; outputs come back in the caller's type.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def as_4d(bold: Any, slice_axis: int = 2) -> tuple[np.ndarray, Any]:
    """(data with the slice axis moved to position 2, float64; reference image or None)."""
    is_image = hasattr(bold, "numpy") and hasattr(bold, "spacing")
    arr = np.asarray(bold.numpy() if is_image else bold, dtype=np.float64)
    if arr.ndim != 4:
        raise ValueError(f"expected a 4-D series, got shape {arr.shape}")
    return np.moveaxis(arr, int(slice_axis), 2), (bold if is_image else None)


def as_mask(mask: Any, spatial_shape: tuple[int, int, int], slice_axis: int = 2) -> np.ndarray:
    """Boolean mask in the moved layout; ``None`` means every voxel."""
    if mask is None:
        return np.ones(spatial_shape, dtype=bool)
    m = np.asarray(mask.numpy() if hasattr(mask, "numpy") else mask) > 0
    m = np.moveaxis(m, int(slice_axis), 2)
    if m.shape != tuple(spatial_shape):
        raise ValueError(f"mask shape {m.shape} does not match series spatial shape {spatial_shape}")
    return m


def to_output(arr: np.ndarray, ref4d: Any, slice_axis: int = 2) -> Any:
    """Move the slice axis back and, when the input was an ANTsImage, wrap with its 3-D (or 4-D) geometry."""
    out = np.moveaxis(np.asarray(arr), 2, int(slice_axis))
    if ref4d is None:
        return out
    import ants

    if out.ndim == 4:
        return ants.from_numpy(out.astype(np.float32), origin=ref4d.origin, spacing=ref4d.spacing,
                               direction=ref4d.direction)
    ref3 = ants.slice_image(ref4d, axis=3, idx=0)
    return ants.from_numpy(out.astype(np.float32), origin=ref3.origin, spacing=ref3.spacing,
                           direction=ref3.direction)
