"""Analytic phantom and physical-invariance tests for split-free mask thickness operators."""

from __future__ import annotations

import warnings

import ants
import numpy as np
import pytest

from syntx import spatial


def _oblique_rotation(angle_deg: float = 30.0) -> np.ndarray:
    th = np.deg2rad(angle_deg)
    c, s = np.cos(th), np.sin(th)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _make_slab(
    thickness_mm: float,
    spacing: tuple[float, float, float] = (0.5, 0.5, 0.5),
    lateral_mm: float = 28.0,
    pad_mm: float = 6.0,
    direction: np.ndarray | None = None,
    origin: tuple[float, float, float] = (10.0, -20.0, 5.0),
) -> ants.ANTsImage:
    sx, sy, sz = spacing
    nx = int(round((lateral_mm + 2 * pad_mm) / sx))
    ny = int(round((lateral_mm + 2 * pad_mm) / sy))
    nz = int(round((thickness_mm + 2 * pad_mm) / sz))
    x = (np.arange(nx) - (nx - 1) / 2.0) * sx
    y = (np.arange(ny) - (ny - 1) / 2.0) * sy
    z = (np.arange(nz) - (nz - 1) / 2.0) * sz
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    arr = ((np.abs(xx) <= lateral_mm / 2.0) & (np.abs(yy) <= lateral_mm / 2.0) & (np.abs(zz) <= thickness_mm / 2.0)).astype(np.float32)
    dmat = np.eye(3) if direction is None else direction
    return ants.from_numpy(arr, origin=origin, spacing=spacing, direction=dmat)


def _make_sphere(
    radius_mm: float,
    spacing: tuple[float, float, float] = (0.5, 0.5, 0.5),
    pad_mm: float = 4.0,
) -> ants.ANTsImage:
    sx, sy, sz = spacing
    nx = int(round((2 * radius_mm + 2 * pad_mm) / sx))
    ny = int(round((2 * radius_mm + 2 * pad_mm) / sy))
    nz = int(round((2 * radius_mm + 2 * pad_mm) / sz))
    x = (np.arange(nx) - (nx - 1) / 2.0) * sx
    y = (np.arange(ny) - (ny - 1) / 2.0) * sy
    z = (np.arange(nz) - (nz - 1) / 2.0) * sz
    xx, yy, zz = np.meshgrid(x, y, z, indexing="ij")
    arr = ((xx * xx + yy * yy + zz * zz) <= radius_mm * radius_mm).astype(np.float32)
    return ants.from_numpy(arr, origin=(-5.0, 3.0, 12.0), spacing=spacing, direction=np.eye(3))


class TestPoissonThickness3D:
    def test_analytic_slab_recovery(self):
        slab = _make_slab(thickness_mm=6.0, spacing=(0.5, 0.5, 0.5), lateral_mm=28.0)
        thk_img, info = spatial.poisson_thickness_3d(slab)

        assert isinstance(thk_img, ants.ANTsImage)
        assert ants.image_physical_space_consistency(slab, thk_img)
        assert info["n_voxels"] == int(slab.numpy().sum())
        # Finite-difference Dirichlet boundary adds ~1 voxel step (0.5 mm) effective half-step per side;
        # verify tight recovery of analytic 6.0 mm slab thickness.
        assert info["max_mm"] == pytest.approx(6.0, rel=0.12)
        assert info["mean_equiv_mm"] == pytest.approx(6.0, rel=0.12)
        assert float(thk_img.numpy()[slab.numpy() == 0].max()) == 0.0

    def test_analytic_sphere_recovery(self):
        # For a solid 3D sphere of radius R: -Delta u = 1 => u(0) = R^2 / 6 => sqrt(8 * u_max) = sqrt(4/3) * R
        radius = 6.0
        sphere = _make_sphere(radius_mm=radius, spacing=(0.5, 0.5, 0.5))
        _, info = spatial.poisson_thickness_3d(sphere)
        expected_max = float(np.sqrt(4.0 / 3.0) * radius)
        assert info["max_mm"] == pytest.approx(expected_max, rel=0.10)

    def test_anisotropic_and_oblique_invariance(self):
        iso = _make_slab(thickness_mm=6.0, spacing=(0.5, 0.5, 0.5), lateral_mm=24.0)
        aniso = _make_slab(
            thickness_mm=6.0,
            spacing=(1.0, 1.0, 0.5),
            lateral_mm=24.0,
            direction=_oblique_rotation(30.0),
        )
        thk_iso, info_iso = spatial.poisson_thickness_3d(iso)
        thk_aniso, info_aniso = spatial.poisson_thickness_3d(aniso)

        assert ants.image_physical_space_consistency(aniso, thk_aniso)
        assert info_aniso["max_mm"] == pytest.approx(info_iso["max_mm"], rel=0.05)
        assert info_aniso["mean_equiv_mm"] == pytest.approx(info_iso["mean_equiv_mm"], rel=0.05)

    def test_empty_mask_warns_and_returns_nan(self):
        empty = ants.from_numpy(np.zeros((16, 16, 16), dtype=np.float32), spacing=(0.8, 0.8, 0.8))
        with pytest.warns(RuntimeWarning, match="empty foreground mask"):
            thk_img, info = spatial.poisson_thickness_3d(empty)
        assert ants.image_physical_space_consistency(empty, thk_img)
        assert info["n_voxels"] == 0
        assert np.isnan(info["mean_equiv_mm"])
        assert np.isnan(info["max_mm"])


class TestLindebergThickness3D:
    @pytest.mark.parametrize("thickness_mm", [4.0, 6.0])
    def test_analytic_slab_recovery(self, thickness_mm: float):
        slab = _make_slab(thickness_mm=thickness_mm, spacing=(0.5, 0.5, 0.5), lateral_mm=24.0)
        thk_img, resp_img, info = spatial.lindeberg_thickness_3d(
            slab, sigma_min_mm=0.6, sigma_max_mm=5.0, n_scales=20, gamma=1.0
        )
        assert isinstance(thk_img, ants.ANTsImage)
        assert isinstance(resp_img, ants.ANTsImage)
        assert ants.image_physical_space_consistency(slab, thk_img)
        assert ants.image_physical_space_consistency(slab, resp_img)
        assert info["mean_r2_mm"] == pytest.approx(thickness_mm, rel=0.10)

    def test_gamma_calibration_consistency(self):
        slab = _make_slab(thickness_mm=6.0, spacing=(0.5, 0.5, 0.5), lateral_mm=24.0)
        t_g1, _, _ = spatial.lindeberg_thickness_3d(
            slab, sigma_min_mm=0.6, sigma_max_mm=5.0, n_scales=20, gamma=1.0
        )
        t_g075, _, _ = spatial.lindeberg_thickness_3d(
            slab, sigma_min_mm=0.6, sigma_max_mm=5.0, n_scales=20, gamma=0.75
        )
        c = tuple(s // 2 for s in slab.shape)
        assert float(t_g1.numpy()[c]) == pytest.approx(6.0, rel=0.02)
        assert float(t_g075.numpy()[c]) == pytest.approx(float(t_g1.numpy()[c]), rel=0.01)

    def test_exact_scale_covariance_and_dimensionless_ratio(self):
        base = _make_slab(thickness_mm=4.0, spacing=(0.5, 0.5, 0.5), lateral_mm=16.0)
        scaled = ants.from_numpy(
            base.numpy().copy(),
            origin=base.origin,
            spacing=(1.0, 1.0, 1.0),
            direction=_oblique_rotation(25.0),
        )
        _, _, info1 = spatial.lindeberg_thickness_3d(base, sigma_min_mm=0.5, sigma_max_mm=4.0, n_scales=16)
        _, _, info2 = spatial.lindeberg_thickness_3d(scaled, sigma_min_mm=1.0, sigma_max_mm=8.0, n_scales=16)

        assert info2["mean_r2_mm"] == pytest.approx(2.0 * info1["mean_r2_mm"], rel=1e-4)
        assert info2["thickness_over_vol_cbrt"] == pytest.approx(info1["thickness_over_vol_cbrt"], rel=1e-4)

    def test_anisotropic_invariance(self):
        iso = _make_slab(thickness_mm=6.0, spacing=(0.5, 0.5, 0.5), lateral_mm=20.0)
        aniso = _make_slab(
            thickness_mm=6.0,
            spacing=(1.0, 1.0, 0.5),
            lateral_mm=20.0,
            direction=_oblique_rotation(30.0),
        )
        # Use Nyquist-valid sigma_min_mm >= max(spacing) = 1.0 mm
        t_iso, _, info_iso = spatial.lindeberg_thickness_3d(iso, sigma_min_mm=1.0, sigma_max_mm=5.0, n_scales=18)
        t_aniso, _, info_aniso = spatial.lindeberg_thickness_3d(aniso, sigma_min_mm=1.0, sigma_max_mm=5.0, n_scales=18)
        ci = tuple(s // 2 for s in iso.shape)
        ca = tuple(s // 2 for s in aniso.shape)
        assert float(t_aniso.numpy()[ca]) == pytest.approx(float(t_iso.numpy()[ci]), rel=0.02)
        assert info_aniso["mean_r2_mm"] == pytest.approx(info_iso["mean_r2_mm"], rel=0.02)

    def test_empty_mask_and_validation(self):
        empty = ants.from_numpy(np.zeros((16, 16, 16), dtype=np.float32), spacing=(0.8, 0.8, 0.8))
        with pytest.warns(RuntimeWarning, match="empty foreground mask"):
            thk_img, resp_img, info = spatial.lindeberg_thickness_3d(empty)
        assert ants.image_physical_space_consistency(empty, thk_img)
        assert ants.image_physical_space_consistency(empty, resp_img)
        assert info["n_voxels"] == 0
        assert np.isnan(info["mean_r2_mm"])

        with pytest.raises(ValueError, match="gamma"):
            spatial.lindeberg_thickness_3d(empty, gamma=1.5)
        with pytest.raises(ValueError, match="n_scales"):
            spatial.lindeberg_thickness_3d(empty, n_scales=2)
        with pytest.raises(ValueError, match="3D mask"):
            spatial.poisson_thickness_3d(np.zeros((8, 8), dtype=np.float32))
