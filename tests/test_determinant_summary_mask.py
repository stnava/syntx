"""determinant_summary: explicit anatomical mask vs the default intensity foreground."""

import numpy as np
import pytest
import ants

import syntx


def _case():
    arr = np.zeros((20, 20), dtype="float32")
    arr[2:18, 2:18] = 100.0          # bright tissue
    arr[2:18, 2:8] = 1.0             # dark tissue band (below the whole-image mean) inside the mask
    fixed = ants.from_numpy(arr)
    det = np.ones_like(arr)
    det[2:18, 2:8] = -0.5           # folding only in the dark region
    mask = np.zeros_like(arr)
    mask[2:18, 2:18] = 1.0
    return fixed, ants.from_numpy(det), ants.from_numpy(mask)


def test_explicit_mask_counts_dark_tissue():
    fixed, det, mask = _case()
    default = syntx.determinant_summary(det, fixed)
    with_mask = syntx.determinant_summary(det, fixed, mask=mask)
    assert default["folding_pct"] == 0.0 and default["min"] == 1.0
    assert with_mask["folding_pct"] == pytest.approx(96 / 256 * 100)
    assert with_mask["min"] == pytest.approx(-0.5)
    # mask also works with no fixed image and as a plain array
    assert syntx.determinant_summary(det, mask=mask.numpy())["folding_pct"] == pytest.approx(96 / 256 * 100)


def test_mask_shape_mismatch_raises():
    fixed, det, _ = _case()
    with pytest.raises(ValueError):
        syntx.determinant_summary(det, fixed, mask=np.ones((5, 5)))
