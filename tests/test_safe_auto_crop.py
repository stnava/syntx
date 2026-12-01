"""Tests for boundary-safe physical-space foreground cropping (auto_crop)."""

import ants
import numpy as np
import pytest
import torch

import syntx
from syntx.landmarks.spatial import vox_to_physical
from syntx.spatial import (
    _slice_pad_ants_image,
    crop_background,
    plan_safe_registration_crop,
    uncrop_displacement_tensor_zyx,
)


def _make_ellipsoid_pair(shape=(96, 128, 128), center=(48.0, 64.0, 64.0), radii=(14.0, 18.0, 16.0), spacing=(2.0, 2.0, 2.0), oblique=False):
    grid = np.meshgrid(
        np.arange(shape[0], dtype=np.float32),
        np.arange(shape[1], dtype=np.float32),
        np.arange(shape[2], dtype=np.float32),
        indexing="ij",
    )
    r2_f = sum(((grid[d] - center[d]) / radii[d]) ** 2 for d in range(3))
    r2_m = sum(((grid[d] - (center[d] + (1.2 if d == 1 else -0.8))) / (radii[d] * 1.06)) ** 2 for d in range(3))
    arr_f = np.clip(1.0 - r2_f, 0.0, 1.0).astype(np.float32)
    arr_m = np.clip(1.0 - r2_m, 0.0, 1.0).astype(np.float32)
    lbl_f = ((r2_f <= 0.85).astype(np.uint32) + (r2_f <= 0.35).astype(np.uint32)).astype(np.uint32)
    lbl_m = ((r2_m <= 0.85).astype(np.uint32) + (r2_m <= 0.35).astype(np.uint32)).astype(np.uint32)

    if oblique:
        ang = np.deg2rad(14.0)
        ca, sa = float(np.cos(ang)), float(np.sin(ang))
        direction = np.array([[ca, -sa, 0.0], [sa, ca, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    else:
        direction = np.eye(3, dtype=np.float64)
    origin = (-90.0, -110.0, -80.0)
    fi = ants.from_numpy(arr_f, origin=origin, spacing=spacing, direction=direction)
    mi = ants.from_numpy(arr_m, origin=origin, spacing=spacing, direction=direction)
    fl = ants.from_numpy(lbl_f, origin=origin, spacing=spacing, direction=direction)
    ml = ants.from_numpy(lbl_m, origin=origin, spacing=spacing, direction=direction)
    return fi, mi, fl, ml


def test_tight_fov_never_crops():
    """When foreground sits within min_clearance_mm of all faces, plan_safe_registration_crop returns None."""
    fi, mi, _, _ = _make_ellipsoid_pair(shape=(64, 64, 64), center=(32.0, 32.0, 32.0), radii=(22.0, 22.0, 22.0), spacing=(1.0, 1.0, 1.0))
    plan = plan_safe_registration_crop(fi, mi, min_clearance_mm=40.0, divisor=32)
    assert plan is None


def test_asymmetric_neck_fov_preserves_tight_faces():
    """Faces with < min_clearance_mm stay strictly at 0 / shape[d] while wide empty inferior Z air is cropped."""
    # Tight in X/Y (radii 22 in 64-vox 1mm grid -> 9-10mm clearance < 32mm), wide inferior Z air (center Z=120 in 160-vox grid -> Z_lo=98mm!)
    fi, mi, _, _ = _make_ellipsoid_pair(shape=(64, 64, 160), center=(32.0, 32.0, 120.0), radii=(22.0, 22.0, 20.0), spacing=(1.0, 1.0, 1.0))
    plan = plan_safe_registration_crop(fi, mi, min_clearance_mm=32.0, divisor=32, min_savings_fraction=0.15)
    assert plan is not None
    # X and Y must remain completely untouched (0..64)
    assert plan["idx_start"][0] == 0 and plan["idx_end"][0] == 64
    assert plan["idx_start"][1] == 0 and plan["idx_end"][1] == 64
    # Z_lo had 100mm clearance -> cropped while keeping >= 32mm clearance and Z_hi (19mm clearance) untouched at 160!
    assert plan["idx_start"][2] > 0
    assert plan["idx_end"][2] == 160
    assert plan["clearance_lo_mm"][2] >= 32.0
    assert plan["new_shape"][2] % 32 == 0


def test_crop_background_allow_pad_false_divisor_high_edge():
    """crop_background(..., allow_pad=False, divisor=32) reaches exact divisor when fg is near idx_end."""
    arr = np.zeros((64, 64, 128), dtype=np.float32)
    arr[16:48, 16:48, 88:124] = 1.0  # near Z_hi=128, plenty of room on Z_lo
    img = ants.from_numpy(arr, spacing=(1.0, 1.0, 1.0))
    cropped, info = crop_background(img, margin=8, divisor=32, allow_pad=False, return_info=True)
    assert all(n % 32 == 0 for n in cropped.shape)
    assert info["new_shape"][2] % 32 == 0


def test_oblique_crop_and_uncrop_physical_roundtrip():
    """Cropping and uncropping on an oblique header preserves exact physical LPS coordinates."""
    fi, mi, _, _ = _make_ellipsoid_pair(shape=(96, 128, 128), center=(48.0, 64.0, 64.0), radii=(10.0, 12.0, 12.0), spacing=(2.0, 2.0, 2.0), oblique=True)
    plan = plan_safe_registration_crop(fi, mi, min_clearance_mm=40.0, divisor=32, min_savings_fraction=0.20)
    assert plan is not None
    fi_c = _slice_pad_ants_image(fi, 3, np.asarray(plan["idx_start"]), np.asarray(plan["new_shape"]), 0.0)
    # Check physical coordinate of cropped voxel (5, 6, 7) matches original voxel (5+sx, 6+sy, 7+sz)
    p_crop = vox_to_physical(fi_c, np.array([[5.0, 6.0, 7.0]]))
    p_orig = vox_to_physical(fi, np.array([[5.0 + plan["idx_start"][0], 6.0 + plan["idx_start"][1], 7.0 + plan["idx_start"][2]]]))
    np.testing.assert_allclose(p_crop, p_orig, atol=1e-5)

    # Synthetic smooth physical mm displacement on cropped grid -> uncrop -> oblique deformation gradient det > 0
    sh_c_zyx = tuple(reversed(fi_c.shape))
    u_crop = 1.2 * torch.ones((1, *sh_c_zyx, 3), dtype=torch.float32)
    u_full = uncrop_displacement_tensor_zyx(u_crop, fi.shape, plan["idx_start"], taper_vox=8)
    assert tuple(u_full.shape) == (1, fi.shape[2], fi.shape[1], fi.shape[0], 3)
    disp_itk = syntx.spatial.disp_tensor_to_itk(u_full, fi)
    def_grad = syntx.deformation_gradient(disp_itk)
    det_f = np.linalg.det(def_grad)
    assert float(det_f.min()) > 0.0


@pytest.mark.parametrize("solver_name", ["syn", "greedy"])
def test_syn_and_greedy_auto_crop_end_to_end(solver_name):
    """syntx.syn and syntx.greedy with auto_crop=True return full-FOV outputs with zero folding and Dice parity."""
    fi, mi, fl, ml = _make_ellipsoid_pair(shape=(96, 128, 128), center=(48.0, 64.0, 64.0), radii=(10.0, 12.0, 11.0), spacing=(2.0, 2.0, 2.0), oblique=True)
    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    if solver_name == "syn":
        reg_ref = syntx.syn(fi, mi, type_of_transform="SyNOnly", initial_transform="identity", levels=[2, 1], reg_iterations=[25, 15], device=dev, auto_crop=False, write_transforms=False)
        reg_ac = syntx.syn(fi, mi, type_of_transform="SyNOnly", initial_transform="identity", levels=[2, 1], reg_iterations=[25, 15], device=dev, auto_crop=True, write_transforms=False)
        jac_img = syntx.liouville_determinant(reg_ac, fi)
    else:
        reg_ref = syntx.greedy(fi, mi, initial_transform="identity", scales=[2, 1], reg_iterations=[25, 15], device=dev, return_inverse=True, auto_crop=False, write_transforms=False)
        reg_ac = syntx.greedy(fi, mi, initial_transform="identity", scales=[2, 1], reg_iterations=[25, 15], device=dev, return_inverse=True, auto_crop=True, write_transforms=False)
        jac_img = syntx.liouville_determinant(reg_ac, fi)

    assert reg_ac["warpedmovout"].shape == fi.shape
    assert np.allclose(reg_ac["warpedmovout"].origin, fi.origin)
    assert np.allclose(reg_ac["warpedmovout"].direction, fi.direction)
    assert float(jac_img.numpy().min()) > 0.0

    _, _, d_ref = syntx.compute_bidirectional_dice(fl, ml, fi, mi, reg_ref["fwd_chain"], reg_ref["inv_chain"], None)
    _, _, d_ac = syntx.compute_bidirectional_dice(fl, ml, fi, mi, reg_ac["fwd_chain"], reg_ac["inv_chain"], None)
    assert d_ac >= d_ref - 0.005
