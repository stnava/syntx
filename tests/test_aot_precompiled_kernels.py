"""Comprehensive CPU verification suite for AOT pre-compiled ``syntx._C`` kernels."""

from __future__ import annotations

import importlib
import math
import os
import tempfile
import time

import ants
import numpy as np
import pytest
import scipy.ndimage as ndi
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components as cs_connected_components
from scipy.sparse.csgraph import dijkstra as cs_dijkstra
from scipy.spatial import cKDTree
import torch

import syntx
from syntx._aot import get_aot_ext, has_aot_ext, set_aot_enabled
from syntx.core.grid import (
    DeterministicGridSample,
    _deterministic_grid_sample_backward,
    deterministic_grid_sample_3d_fwd_bwd,
)
from syntx.core.inverse import update_inverse_field_nd, update_inverse_field_nd_hybrid_lm
from syntx.core.losses.cross_correlation import ANTsPseudoLNCC, AnalyticalLNCC, box_mean_nd
from syntx.core.losses.mutual_information import BatchedMattesMIFunction, CanonicalMattesMIFunction, parzen_weights
from syntx.core.losses.structural import compute_image_distance_transform
from syntx.core.smoothing import separable_gaussian_3d, separable_gaussian_filter
from syntx.joint_label_fusion import joint_label_fusion
from syntx.spatial import (
    connected_components_3d,
    edt_physical_3d,
    geodesic_bipolar_arclength_3d,
    polar_rotation_field,
    polar_rotation_field_torch,
    propagate_labels_geodesic_3d,
)
from syntx.surface import generate_surface_channels
from syntx.tabulate import (
    label_geometry_moments_3d,
    roi_mean_from_masked_timeseries,
    roi_mean_timeseries,
    segmented_label_means_2d,
)
from syntx.transforms import apply_transforms


def _oblique_direction_3d() -> np.ndarray:
    """Construct a valid orthonormal oblique 3x3 direction cosine matrix."""
    ax, ay, az = 0.23, -0.17, 0.31
    rx = np.array([[1, 0, 0], [0, math.cos(ax), -math.sin(ax)], [0, math.sin(ax), math.cos(ax)]])
    ry = np.array([[math.cos(ay), 0, math.sin(ay)], [0, 1, 0], [-math.sin(ay), 0, math.cos(ay)]])
    rz = np.array([[math.cos(az), -math.sin(az), 0], [math.sin(az), math.cos(az), 0], [0, 0, 1]])
    return (rz @ ry @ rx).astype(np.float64)


def test_aot_extension_loaded_fast():
    assert has_aot_ext(), "Expected pre-compiled syntx._C AOT extension to be loaded"
    t0 = time.perf_counter()
    mod = importlib.import_module("syntx._C")
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert mod is not None
    assert dt_ms < 10.0, f"Importing syntx._C took {dt_ms:.3f} ms (expected < 10 ms)"


def test_edt_physical_3d_anisotropic_signed_and_propagation():
    rng = np.random.default_rng(123)
    spacing = (0.7, 1.1, 2.3)
    # Sparse 0-seeds inside a 3D anisotropic volume
    mask = (rng.random((44, 38, 34)) > 0.08)
    ref_dist, ref_idx = ndi.distance_transform_edt(mask, sampling=spacing, return_indices=True)

    got_dist, got_idx, got_lin = edt_physical_3d(
        mask,
        spacing=spacing,
        return_distances=True,
        return_indices=True,
        return_linear_indices=True,
    )
    assert got_dist.dtype == np.float32
    assert got_lin.dtype == np.int32
    assert np.max(np.abs(got_dist - ref_dist.astype(np.float32))) < 1e-5

    # Verify nearest-seed linear index produces identical Euclidean distances to SciPy's index
    ix, iy, iz = got_idx[0], got_idx[1], got_idx[2]
    gx, gy, gz = np.indices(mask.shape)
    d_from_got_idx = np.sqrt(
        ((gx - ix) * spacing[0]) ** 2 + ((gy - iy) * spacing[1]) ** 2 + ((gz - iz) * spacing[2]) ** 2
    )
    assert np.max(np.abs(d_from_got_idx - ref_dist)) < 1e-6

    # Value propagation + ANTsImage physical header preservation
    D = _oblique_direction_3d()
    origin = (-12.5, 34.2, 8.7)
    seed_vals = rng.integers(1, 50, size=mask.shape, dtype=np.int32).astype(np.float32)
    # Use unique seed locations (single seed per spatial cluster) so Voronoi nearest seed is unique
    uniq_mask = np.ones((24, 26, 22), dtype=bool)
    seed_pts = [(3, 4, 5), (18, 7, 3), (10, 20, 17), (21, 19, 12)]
    vals_vol = np.zeros(uniq_mask.shape, dtype=np.float32)
    for k_i, pt in enumerate(seed_pts, start=1):
        uniq_mask[pt] = False
        vals_vol[pt] = float(k_i * 10)
    _, ref_u_idx = ndi.distance_transform_edt(uniq_mask, sampling=spacing, return_indices=True)
    expected_prop = vals_vol[tuple(ref_u_idx)]

    mask_img = ants.from_numpy(uniq_mask.astype(np.float32), origin=origin, spacing=spacing, direction=D)
    vals_img = ants.from_numpy(vals_vol, origin=origin, spacing=spacing, direction=D)
    dist_img, prop_img = edt_physical_3d(mask_img, propagate_values=vals_img)
    assert np.allclose(dist_img.origin, origin)
    assert np.allclose(dist_img.spacing, spacing)
    assert np.allclose(dist_img.direction, D)
    assert np.array_equal(prop_img.numpy(), expected_prop)
    assert len(seed_vals) == 44

    # Signed distance (including foreground touching volume boundary -> 1-voxel zero-padded interior)
    fg = np.zeros((28, 30, 26), dtype=bool)
    fg[0:10, 5:22, 4:19] = True  # touches x=0 border!
    fg[14:23, 10:25, 8:20] = True
    d_in_ref = ndi.distance_transform_edt(
        np.pad(fg, 1, mode="constant", constant_values=False),
        sampling=spacing,
    )[1:-1, 1:-1, 1:-1]
    d_out_ref = ndi.distance_transform_edt(~fg, sampling=spacing)
    sdf_ref = np.where(fg, -d_in_ref, d_out_ref).astype(np.float32)

    fg_img = ants.from_numpy(fg.astype(np.float32), origin=origin, spacing=spacing, direction=D)
    sdf_img = edt_physical_3d(fg_img, signed=True)
    assert np.max(np.abs(sdf_img.numpy() - sdf_ref)) < 1e-5

    # Verify wiring in structural.compute_image_distance_transform and surface.generate_surface_channels
    dt_t = compute_image_distance_transform(fg_img, signed=True, return_ants=True)
    assert dt_t.shape == fg.shape
    cls_img = ants.from_numpy((fg.astype(np.int32) + 1), origin=origin, spacing=spacing, direction=D)
    chans = generate_surface_channels(cls_img, num_classes=2, mode="distance_potential", tau=2.0)
    assert len(chans) == 2 and chans[1].shape == fg.shape


def test_propagate_labels_geodesic_3d_blocks_narrow_sulcal_gap():
    # U-shaped cortical ribbon with a 1-voxel background sulcal gap at x=6 between upper (y=4) and lower (y=6) banks!
    domain = np.zeros((16, 12, 10), dtype=np.uint32)
    domain[2:13, 3:5, 3:7] = 1   # upper bank (y=3..4)
    domain[11:13, 3:8, 3:7] = 1  # fundus bridge at x=11..12 connecting upper and lower banks
    domain[2:13, 6:8, 3:7] = 1   # lower bank (y=6..7), separated from y=4 by 1-voxel gap y=5!

    seeds = np.zeros_like(domain)
    seeds[3, 4, 5] = 1  # seed on upper bank near tip x=3 (just 2 mm across gap from (3, 6, 5), but >16 mm geodesically!)
    seeds[12, 7, 5] = 2  # seed near fundus on lower bank (9 mm along lower bank to (3, 6, 5)!)

    sp = (1.0, 1.0, 1.0)
    dom_img = ants.from_numpy(domain, spacing=sp)
    seed_img = ants.from_numpy(seeds, spacing=sp)

    # Euclidean Voronoi wrongly jumps across the y=5 gap and assigns (3, 6, 5) to label 1:
    euc_prop = edt_physical_3d(seeds == 0, spacing=sp, return_distances=False, propagate_values=seeds)
    assert euc_prop[3, 6, 5] == 1

    # Geodesic wavefront strictly inside domain_mask blocks the gap and assigns entire lower bank tip to label 2!
    geo_img = propagate_labels_geodesic_3d(dom_img, seed_img)
    geo = geo_img.numpy()
    assert np.all(geo[domain == 0] == 0)
    assert geo[3, 4, 5] == 1
    assert geo[3, 6, 5] == 2


def _reference_bipolar_arclength(mask_img: ants.ANTsImage) -> np.ndarray:
    arr = mask_img.numpy() > 0
    idx = np.argwhere(arr)
    n = len(idx)
    sp = np.asarray(mask_img.spacing, dtype=np.float64)
    D = np.asarray(mask_img.direction, dtype=np.float64).reshape(3, 3)
    O = np.asarray(mask_img.origin, dtype=np.float64)
    M = D @ np.diag(sp)
    pts = idx.astype(np.float64) @ M.T + O[None, :]

    vid = np.full(arr.shape, -1, dtype=np.int32)
    vid[arr] = np.arange(n, dtype=np.int32)
    rows_u, cols_u, dists_u = [], [], []
    for dx in (-1, 0, 1):
        for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
                if (dx, dy, dz) <= (0, 0, 0):
                    continue
                w = float(np.linalg.norm(M @ np.array([dx, dy, dz], dtype=np.float64)))
                sx0, sx1 = max(0, -dx), arr.shape[0] - max(0, dx)
                sy0, sy1 = max(0, -dy), arr.shape[1] - max(0, dy)
                sz0, sz1 = max(0, -dz), arr.shape[2] - max(0, dz)
                a = vid[sx0:sx1, sy0:sy1, sz0:sz1]
                b = vid[sx0 + dx : sx1 + dx, sy0 + dy : sy1 + dy, sz0 + dz : sz1 + dz]
                m = (a >= 0) & (b >= 0)
                if np.any(m):
                    rows_u.append(a[m])
                    cols_u.append(b[m])
                    dists_u.append(np.full(int(m.sum()), w, dtype=np.float32))
    r_half = np.concatenate(rows_u)
    c_half = np.concatenate(cols_u)
    d_half = np.concatenate(dists_u)
    g = coo_matrix(
        (np.concatenate([d_half, d_half]), (np.concatenate([r_half, c_half]), np.concatenate([c_half, r_half]))),
        shape=(n, n),
    ).tocsr()
    _, comp_labels = cs_connected_components(g, directed=False)
    lcc_id = int(np.argmax(np.bincount(comp_labels)))
    lcc_idx = np.flatnonzero(comp_labels == lcc_id)
    seed0 = int(lcc_idx[int(np.argmin(pts[lcc_idx, 1]))])
    d0 = cs_dijkstra(g, directed=False, indices=seed0)
    pole_b = int(np.argmax(np.where(np.isfinite(d0), d0, -1.0)))
    db0 = cs_dijkstra(g, directed=False, indices=pole_b)
    pole_a = int(np.argmax(np.where(np.isfinite(db0), db0, -1.0)))
    if pts[pole_a, 1] > pts[pole_b, 1]:
        pole_a, pole_b = pole_b, pole_a
        d_a = db0
        d_b = cs_dijkstra(g, directed=False, indices=pole_b)
    else:
        d_a = cs_dijkstra(g, directed=False, indices=pole_a)
        d_b = db0
    fin = np.isfinite(d_a) & np.isfinite(d_b)
    s = np.zeros(n, dtype=np.float64)
    s[fin] = d_a[fin] / np.maximum(d_a[fin] + d_b[fin], 1e-6)
    if not np.all(fin):
        _, nn = cKDTree(pts[fin]).query(pts[~fin])
        s[~fin] = s[fin][nn]
    out = np.zeros(arr.shape, dtype=np.float32)
    out[arr] = s.astype(np.float32)
    return out


def test_geodesic_bipolar_arclength_and_cc3d():
    # Curved 3D C-shaped hippocampal-like ribbon + disconnected satellite island + oblique direction
    gx, gy, gz = np.meshgrid(np.arange(36), np.arange(44), np.arange(28), indexing="ij")
    theta = np.linspace(0.0, np.pi, 80)
    ribbon = np.zeros((36, 44, 28), dtype=bool)
    for th in theta:
        cx = 18.0 + 10.0 * np.cos(th)
        cy = 22.0 + 14.0 * np.sin(th)
        cz = 14.0 + 4.0 * np.sin(2.0 * th)
        ribbon |= ((gx - cx) ** 2 + (gy - cy) ** 2 + (gz - cz) ** 2) <= 2.4**2
    # Add a disconnected 3x3x3 island
    ribbon[3:6, 4:7, 4:7] = True

    D = _oblique_direction_3d()
    sp = (0.8, 1.15, 1.35)
    origin = (15.0, -24.0, 9.5)
    mask_img = ants.from_numpy(ribbon.astype(np.float32), origin=origin, spacing=sp, direction=D)

    ref_s = _reference_bipolar_arclength(mask_img)
    got_img = geodesic_bipolar_arclength_3d(mask_img)
    assert np.allclose(got_img.origin, origin)
    assert np.allclose(got_img.spacing, sp)
    assert np.allclose(got_img.direction, D)
    assert np.max(np.abs(got_img.numpy() - ref_s)) < 1e-5

    # Connected components parity for 6, 18, 26 connectivity
    rng = np.random.default_rng(77)
    cc_mask = rng.random((24, 26, 20)) > 0.72
    for conn, rank in [(6, 1), (18, 2), (26, 3)]:
        ref_lbl, ref_n = ndi.label(cc_mask, structure=ndi.generate_binary_structure(3, rank))
        got_lbl, got_n = connected_components_3d(cc_mask, connectivity=conn)
        assert got_n == ref_n
        assert np.array_equal(got_lbl, ref_lbl)


def test_label_geometry_moments_3d_and_roi_timeseries_determinism():
    rng = np.random.default_rng(2026)
    arr = np.zeros((32, 34, 28), dtype=np.uint32)
    arr[3:12, 5:16, 4:11] = 1
    arr[15:26, 8:22, 12:24] = 5
    arr[20:29, 24:31, 3:9] = 12

    sp = (0.85, 1.2, 1.45)
    origin = (10.5, -22.0, 4.25)
    lbl_img = ants.from_numpy(arr, origin=origin, spacing=sp)
    sc0 = ants.from_numpy(rng.normal(100.0, 15.0, size=arr.shape).astype(np.float32), origin=origin, spacing=sp)
    sc1 = ants.from_numpy(rng.uniform(1.0, 4.5, size=arr.shape).astype(np.float32), origin=origin, spacing=sp)

    ants_ref = ants.label_geometry_measures(lbl_img, sc0).sort_values("Label").reset_index(drop=True)
    got_single = label_geometry_moments_3d(lbl_img, sc0)

    for col in [
        "Label",
        "VolumeInVoxels",
        "VolumeInMillimeters",
        "Eccentricity",
        "Elongation",
        "Flatness",
        "Centroid_x",
        "Centroid_y",
        "Centroid_z",
        "AxesLength_x",
        "AxesLength_y",
        "AxesLength_z",
        "BoundingBoxLower_x",
        "BoundingBoxLower_y",
        "BoundingBoxLower_z",
        "BoundingBoxUpper_x",
        "BoundingBoxUpper_y",
        "BoundingBoxUpper_z",
        "MeanIntensity",
    ]:
        np.testing.assert_allclose(got_single[col].to_numpy(), ants_ref[col].to_numpy(), rtol=1e-5, atol=1e-5)

    # Exact exposed physical surface area check on rectangular box label 1 (9 x 11 x 7 voxels)
    expected_sa_1 = 2.0 * (
        (11 * 7) * (sp[1] * sp[2]) + (9 * 7) * (sp[0] * sp[2]) + (9 * 11) * (sp[0] * sp[1])
    )
    assert abs(float(got_single.loc[0, "SurfaceAreaInMillimetersSquared"]) - expected_sa_1) < 1e-9

    # Multi-channel dictionary + expected_labels + 0.0 thread-count drift
    prev_threads = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        df_t1 = label_geometry_moments_3d(
            lbl_img, {"curv": sc0, "thk": sc1}, expected_labels=[1, 3, 5, 12]
        )
        torch.set_num_threads(4)
        df_t4 = label_geometry_moments_3d(
            lbl_img, {"curv": sc0, "thk": sc1}, expected_labels=[1, 3, 5, 12]
        )
    finally:
        torch.set_num_threads(prev_threads)

    assert list(df_t1["Label"]) == [1, 3, 5, 12]
    assert df_t1.loc[1, "VolumeInVoxels"] == 0 and np.isnan(df_t1.loc[1, "curv"])
    vals_1 = df_t1.fillna(-999.0).to_numpy()
    vals_4 = df_t4.fillna(-999.0).to_numpy()
    assert np.max(np.abs(vals_1 - vals_4)) == 0.0

    # ROI mean timeseries (both T=120 >= 64 and T=16 < 64 regimes): exact parity & 0.0 thread drift
    for n_t in (16, 120):
        ts_arr = rng.standard_normal((*arr.shape, n_t)).astype(np.float32)
        ts_img = ants.from_numpy(
            ts_arr,
            origin=(*origin, 0.0),
            spacing=(*sp, 2.0),
        )
        prev = set_aot_enabled(False)
        try:
            ref_ts, ref_ids = roi_mean_timeseries(ts_img, lbl_img)
        finally:
            set_aot_enabled(prev)

        prev_th = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            aot_ts_1, aot_ids_1 = roi_mean_timeseries(ts_img, lbl_img)
            torch.set_num_threads(4)
            aot_ts_4, aot_ids_4 = roi_mean_timeseries(ts_img, lbl_img)
        finally:
            torch.set_num_threads(prev_th)

        assert aot_ids_1 == ref_ids == aot_ids_4
        assert np.max(np.abs(aot_ts_1 - aot_ts_4)) == 0.0
        assert np.max(np.abs(aot_ts_1 - ref_ts)) < 1e-6

        # Also test direct segmented_label_means_2d & roi_mean_from_masked_timeseries
        m_direct, ids_direct = segmented_label_means_2d(ts_arr.reshape(-1, n_t), arr.reshape(-1))
        assert ids_direct == ref_ids
        assert np.max(np.abs(m_direct - aot_ts_4)) == 0.0

        bmask = arr > 0
        m_masked, ids_masked = roi_mean_from_masked_timeseries(ts_arr[bmask, :].T, bmask, arr)
        assert ids_masked == ref_ids
        assert np.max(np.abs(m_masked - aot_ts_4)) == 0.0


@pytest.mark.parametrize("mode", ["replicate", "constant"])
@pytest.mark.parametrize("channels_last", [True, False])
def test_separable_gaussian_3d_parity_and_gradcheck(mode: str, channels_last: bool):
    torch.manual_seed(42)
    shape = (2, 10, 12, 11, 3) if channels_last else (2, 3, 10, 12, 11)
    x = torch.randn(shape, dtype=torch.float32, requires_grad=True)
    g_out = torch.randn_like(x)

    prev = set_aot_enabled(False)
    try:
        x_ref = x.detach().clone().requires_grad_(True)
        y_ref = separable_gaussian_filter(x_ref, sigma=(1.2, 0.9, 1.5), mode=mode, channels_last=channels_last)
        y_ref.backward(g_out)
    finally:
        set_aot_enabled(prev)

    y_aot = separable_gaussian_3d(x, sigma=(1.2, 0.9, 1.5), mode=mode, channels_last=channels_last)
    y_aot.backward(g_out)

    assert torch.max(torch.abs(y_aot.detach() - y_ref.detach())).item() < 1e-6
    assert torch.max(torch.abs(x.grad - x_ref.grad)).item() < 1e-6

    # Exact float64 autograd.gradcheck (verifies replicate boundary adjoint fold!)
    small_shape = (1, 6, 7, 5, 2) if channels_last else (1, 2, 6, 7, 5)
    x64 = torch.randn(small_shape, dtype=torch.float64, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda t: separable_gaussian_3d(t, sigma=(1.1, 0.8, 1.3), mode=mode, channels_last=channels_last),
        (x64,),
        eps=1e-6,
        atol=1e-6,
        rtol=1e-5,
    )


@pytest.mark.parametrize("padding_mode", ["border", "zeros"])
def test_deterministic_grid_sample_backward_parity_and_thread_determinism(padding_mode: str):
    torch.manual_seed(99)
    inp = torch.randn(2, 3, 12, 14, 16, dtype=torch.float32, requires_grad=True)
    # Include out-of-bounds coordinates in [-1.25, 1.25] to exercise border clamping & zero padding
    grid = (torch.rand(2, 10, 11, 12, 3, dtype=torch.float32) * 2.5 - 1.25).requires_grad_(True)
    grad_out = torch.randn(2, 3, 10, 11, 12, dtype=torch.float32)

    gi_ref, gg_ref = _deterministic_grid_sample_backward(
        grad_out, inp.detach(), grid.detach(), padding_mode, need_input=True, need_grid=True
    )

    prev_th = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        inp1 = inp.detach().clone().requires_grad_(True)
        grid1 = grid.detach().clone().requires_grad_(True)
        out1 = deterministic_grid_sample_3d_fwd_bwd(inp1, grid1, padding_mode=padding_mode)
        out1.backward(grad_out)

        torch.set_num_threads(4)
        inp4 = inp.detach().clone().requires_grad_(True)
        grid4 = grid.detach().clone().requires_grad_(True)
        out4 = DeterministicGridSample.apply(inp4, grid4, padding_mode)
        out4.backward(grad_out)
    finally:
        torch.set_num_threads(prev_th)

    assert torch.max(torch.abs(inp1.grad - inp4.grad)).item() == 0.0
    assert torch.max(torch.abs(grid1.grad - grid4.grad)).item() == 0.0
    assert torch.max(torch.abs(inp4.grad - gi_ref)).item() < 1e-6
    assert torch.max(torch.abs(grid4.grad - gg_ref)).item() < 1e-6


def test_mattes_mi_lncc_and_displacement_inversion_parity():
    torch.manual_seed(314)
    # 1. Mattes Mutual Information (paired & batched shared-fixed + float64 gradcheck + 0.0 thread drift)
    x = (torch.rand(20000, dtype=torch.float32) * 2.0 - 1.0).requires_grad_(True)
    y = (torch.rand(20000, dtype=torch.float32) * 2.0 - 1.0).requires_grad_(True)

    prev = set_aot_enabled(False)
    try:
        xr, yr = x.detach().clone().requires_grad_(True), y.detach().clone().requires_grad_(True)
        loss_ref = CanonicalMattesMIFunction.apply(xr, yr, 32, -1.0, 1.0, 2.0, 4096, None)
        loss_ref.backward()
    finally:
        set_aot_enabled(prev)

    prev_th = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        x1, y1 = x.detach().clone().requires_grad_(True), y.detach().clone().requires_grad_(True)
        loss_1 = CanonicalMattesMIFunction.apply(x1, y1, 32, -1.0, 1.0, 2.0, 4096, None)
        loss_1.backward()

        torch.set_num_threads(4)
        x4, y4 = x.detach().clone().requires_grad_(True), y.detach().clone().requires_grad_(True)
        loss_4 = CanonicalMattesMIFunction.apply(x4, y4, 32, -1.0, 1.0, 2.0, 4096, None)
        loss_4.backward()
    finally:
        torch.set_num_threads(prev_th)

    assert abs(loss_1.item() - loss_4.item()) == 0.0
    assert torch.max(torch.abs(x1.grad - x4.grad)).item() == 0.0
    assert abs(loss_4.item() - loss_ref.item()) < 1e-6
    assert torch.max(torch.abs(x4.grad - xr.grad)).item() < 1e-6
    assert torch.max(torch.abs(y4.grad - yr.grad)).item() < 1e-6

    fw = parzen_weights(y.detach(), num_bins=32)
    xb = (torch.rand(4, 20000, dtype=torch.float32) * 2.0 - 1.0).requires_grad_(True)
    prev = set_aot_enabled(False)
    try:
        xbr = xb.detach().clone().requires_grad_(True)
        lb_ref = BatchedMattesMIFunction.apply(xbr, fw, 32, -1.0, 1.0, 2.0, 4096)
        lb_ref.sum().backward()
    finally:
        set_aot_enabled(prev)
    lb_aot = BatchedMattesMIFunction.apply(xb, fw, 32, -1.0, 1.0, 2.0, 4096)
    lb_aot.sum().backward()
    assert torch.max(torch.abs(lb_aot.detach() - lb_ref.detach())).item() < 1e-6
    assert torch.max(torch.abs(xb.grad - xbr.grad)).item() < 1e-6

    x64 = (torch.rand(128, dtype=torch.float64) * 1.6 - 0.8).requires_grad_(True)
    y64 = (torch.rand(128, dtype=torch.float64) * 1.6 - 0.8).requires_grad_(True)
    assert torch.autograd.gradcheck(
        lambda a, b: CanonicalMattesMIFunction.apply(a, b, 16, -1.0, 1.0, 2.0, 64, None),
        (x64, y64),
        eps=1e-6,
        atol=1e-6,
    )

    # 2. LNCC & box_mean_nd
    I = torch.randn(1, 2, 18, 20, 22, dtype=torch.float32, requires_grad=True)
    J = (I.detach() * 0.8 + 0.2 * torch.randn_like(I)).requires_grad_(True)
    for fn in (AnalyticalLNCC.apply, ANTsPseudoLNCC.apply):
        prev = set_aot_enabled(False)
        try:
            Ir, Jr = I.detach().clone().requires_grad_(True), J.detach().clone().requires_grad_(True)
            lr = fn(Ir, Jr, None, 7)
            lr.backward()
        finally:
            set_aot_enabled(prev)
        Ia, Ja = I.detach().clone().requires_grad_(True), J.detach().clone().requires_grad_(True)
        la = fn(Ia, Ja, None, 7)
        la.backward()
        assert abs(la.item() - lr.item()) < 1e-6
        assert torch.max(torch.abs(Ia.grad - Ir.grad)).item() < 1e-6
        assert torch.max(torch.abs(Ja.grad - Jr.grad)).item() < 1e-6

    bm_aot = box_mean_nd(I, 9)
    assert bm_aot.shape == I.shape

    # 3. Fixed-point & Hybrid-LM 3D displacement inversion
    raw_u = torch.randn(1, 20, 22, 24, 3, dtype=torch.float32) * 0.4
    u_smooth = separable_gaussian_3d(raw_u, sigma=2.5)
    u_smooth[:, 0] = u_smooth[:, -1] = 0.0
    u_smooth[:, :, 0] = u_smooth[:, :, -1] = 0.0
    u_smooth[:, :, :, 0] = u_smooth[:, :, :, -1] = 0.0
    sp = (0.9, 1.1, 1.3)
    orig = (-5.0, 3.0, 2.0)
    D = _oblique_direction_3d()

    for method in ("fixed_point", "hybrid_lm"):
        st_ref: dict = {}
        st_aot: dict = {}
        prev = set_aot_enabled(False)
        try:
            v_ref = update_inverse_field_nd(
                u_smooth, steps=20, method=method, spacing=sp, origin=orig, direction=D, stats=st_ref
            )
        finally:
            set_aot_enabled(prev)
        v_aot = update_inverse_field_nd(
            u_smooth, steps=20, method=method, spacing=sp, origin=orig, direction=D, stats=st_aot
        )
        assert st_aot["converged"] == st_ref["converged"]
        assert torch.max(torch.abs(v_aot - v_ref)).item() < 1e-5

    # Also call update_inverse_field_nd_hybrid_lm directly in normalized [-1, 1] mode
    v_lm = update_inverse_field_nd_hybrid_lm(u_smooth * 0.05, steps=15)
    assert v_lm.shape == u_smooth.shape


def test_unser_bspline_windowed_sinc_gaussian_and_polar_3x3():
    rng = np.random.default_rng(515)
    arr = (np.sin(np.linspace(0, 4.0, 22))[:, None, None] * np.cos(np.linspace(0, 3.5, 24))[None, :, None] +
           0.3 * rng.standard_normal((22, 24, 20))).astype(np.float32)
    origin = (4.0, -6.0, 2.5)
    sp = (0.9, 1.1, 1.25)
    mov = ants.from_numpy(arr, origin=origin, spacing=sp)
    ref = ants.from_numpy(
        np.zeros((18, 20, 16), dtype=np.float32),
        origin=(4.513, -5.217, 3.109),
        spacing=(1.0, 1.15, 1.3),
    )

    tx = ants.create_ants_transform(transform_type="AffineTransform", dimension=3)
    ants.set_ants_transform_parameters(tx, [0.99, 0.03, -0.02, -0.03, 1.01, 0.02, 0.02, -0.02, 0.98, 0.3, -0.2, 0.4])

    with tempfile.TemporaryDirectory() as td:
        tp = os.path.join(td, "aff.mat")
        ants.write_transform(tx, tp)

        for interp in [
            "bSpline",
            "hammingWindowedSinc",
            "cosineWindowedSinc",
            "welchWindowedSinc",
            "lanczosWindowedSinc",
            "gaussian",
        ]:
            ants_out = ants.apply_transforms(ref, mov, transformlist=[tp], interpolator=interp).numpy()
            aot_out = apply_transforms(ref, mov, transformlist=[tp], interpolator=interp, device="cpu").numpy()
            # Interior region away from half-voxel [-0.5] float32 boundary edge ties
            interior = slice(2, -2), slice(2, -2), slice(2, -2)
            max_diff = float(np.max(np.abs(aot_out[interior] - ants_out[interior])))
            assert max_diff < 1e-4, f"{interp} max interior diff={max_diff:.3e} >= 1e-4"

        # Blackman windowed sinc (supported natively in syntx even though ANTsPy Python wrapper omits it)
        blk_out = apply_transforms(ref, mov, transformlist=[tp], interpolator="blackmanWindowedSinc", device="cpu")
        assert blk_out.shape == ref.shape

        # Tensor imagetype=2 PPD reorientation & Vector imagetype=1 polar reorientation
        vec_arr = rng.standard_normal((18, 20, 16, 3)).astype(np.float32)
        vec_img = ants.from_numpy(vec_arr, origin=ref.origin, spacing=ref.spacing, has_components=True)
        prev = set_aot_enabled(False)
        try:
            vec_ref = apply_transforms(ref, vec_img, transformlist=[tp], imagetype=1, device="cpu").numpy()
        finally:
            set_aot_enabled(prev)
        vec_aot = apply_transforms(ref, vec_img, transformlist=[tp], imagetype=1, device="cpu").numpy()
        assert np.max(np.abs(vec_aot - vec_ref)) < 1e-5

        # Positive-definite 6-component symmetric tensor image [Dxx, Dxy, Dxz, Dyy, Dyz, Dzz]
        g_rand = rng.standard_normal((18, 20, 16, 3, 3))
        spd = np.einsum("...ij,...kj->...ik", g_rand, g_rand) + 0.5 * np.eye(3)
        sym6_arr = np.stack(
            [spd[..., 0, 0], spd[..., 0, 1], spd[..., 0, 2], spd[..., 1, 1], spd[..., 1, 2], spd[..., 2, 2]],
            axis=-1,
        ).astype(np.float32)
        dt_img = ants.from_numpy(sym6_arr, origin=ref.origin, spacing=ref.spacing, has_components=True)
        prev = set_aot_enabled(False)
        try:
            dt_ref = apply_transforms(ref, dt_img, transformlist=[tp], imagetype=2, device="cpu").numpy()
        finally:
            set_aot_enabled(prev)
        dt_aot = apply_transforms(ref, dt_img, transformlist=[tp], imagetype=2, device="cpu").numpy()
        assert np.max(np.abs(dt_aot - dt_ref)) < 1e-4

    # Polar decomposition SO(3) invariants: det(R) == +1, R^T R == I across regular, reflected (det<0), and singular matrices
    F_reg = rng.standard_normal((500, 3, 3)) + 2.5 * np.eye(3)
    F_ref = rng.standard_normal((100, 3, 3)) - 2.5 * np.eye(3)  # det < 0 reflections
    u_s = rng.standard_normal((50, 3, 1))
    v_s = rng.standard_normal((50, 1, 3))
    F_sing = u_s @ v_s  # rank-1 singular matrices!
    F_all = np.concatenate([F_reg, F_ref, F_sing], axis=0)

    R_got = polar_rotation_field_torch(F_all, device="cpu")
    dets = np.linalg.det(R_got)
    orth_err = np.max(np.abs(np.einsum("nij,nkj->nik", R_got, R_got) - np.eye(3)[None, :, :]))
    assert np.max(np.abs(dets - 1.0)) < 1e-12
    assert orth_err < 1e-12

    # Exact parity with NumPy SVD polar_rotation_field on non-degenerate matrices
    F_nondeg = np.concatenate([F_reg, F_ref], axis=0)
    R_np = polar_rotation_field(F_nondeg)
    assert np.max(np.abs(polar_rotation_field_torch(F_nondeg, device="cpu") - R_np)) < 1e-11


@pytest.mark.parametrize("r_search", [0, 2])
@pytest.mark.parametrize("patch_norm", [False, True])
def test_joint_label_fusion_sparse_xidx_parity(r_search: int, patch_norm: bool):
    rng = np.random.default_rng(808 + r_search * 10 + int(patch_norm))
    shape = (26, 28, 24)
    gx, gy, gz = np.meshgrid(np.arange(shape[0]), np.arange(shape[1]), np.arange(shape[2]), indexing="ij")
    true_lbl = np.zeros(shape, dtype=np.uint32)
    r2 = (gx - 13.0) ** 2 + (gy - 14.0) ** 2 + (gz - 12.0) ** 2
    true_lbl[r2 <= 8.0**2] = 1
    true_lbl[(r2 <= 8.0**2) & (gx >= 13)] = 2
    true_lbl[r2 <= 4.0**2] = 5

    base_int = (true_lbl == 1) * 1.0 + (true_lbl == 2) * 1.8 + (true_lbl == 5) * 2.7
    target_np = (base_int + 0.12 * rng.standard_normal(shape)).astype(np.float32)
    target_img = ants.from_numpy(target_np, spacing=(1.0, 1.0, 1.0))

    atl_imgs, atl_lbls = [], []
    for k in range(5):
        shift = (int(k % 3) - 1, int((k // 2) % 3) - 1, 0) if k > 0 else (0, 0, 0)
        lbl_k = np.roll(true_lbl, shift=shift, axis=(0, 1, 2))
        lbl_k[0, :, :] = lbl_k[-1, :, :] = 0
        int_k = (
            (lbl_k == 1) * 1.0 + (lbl_k == 2) * 1.8 + (lbl_k == 5) * 2.7 + 0.15 * rng.standard_normal(shape)
        ).astype(np.float32)
        atl_imgs.append(ants.from_numpy(int_k, spacing=(1.0, 1.0, 1.0)))
        atl_lbls.append(ants.from_numpy(lbl_k, spacing=(1.0, 1.0, 1.0)))

    prev = set_aot_enabled(False)
    try:
        res_ref = joint_label_fusion(
            target_img,
            atl_imgs,
            atl_lbls,
            rad=2,
            r_search=r_search,
            patch_norm=patch_norm,
            device="cpu",
            return_probabilities=True,
        )
    finally:
        set_aot_enabled(prev)

    res_aot = joint_label_fusion(
        target_img,
        atl_imgs,
        atl_lbls,
        rad=2,
        r_search=r_search,
        patch_norm=patch_norm,
        device="cpu",
        return_probabilities=True,
    )

    assert np.array_equal(res_aot["segmentation"].numpy(), res_ref["segmentation"].numpy())
    assert np.array_equal(res_aot["consensus_envelope"].numpy(), res_ref["consensus_envelope"].numpy())
    if r_search > 0:
        np.testing.assert_allclose(res_aot["frac_shifted"], res_ref["frac_shifted"], atol=1e-7)
    for cid, p_img in res_ref["probability_images"].items():
        assert np.max(np.abs(res_aot["probability_images"][cid].numpy() - p_img.numpy())) < 1e-5


def test_anderson_invert_loop_3d_cpu_parity_and_determinism():
    """Verify AOT C++17 anderson_invert_loop_3d_cpu parity vs PyTorch fallback across physical
    oblique/RPI and normalized modes, B=1/2, m=2/5, float32/float64, check_interval/check_after,
    stationary_boundary, idempotent zero-step exit, and 0.0 multi-thread drift."""
    from syntx.core.inverse import update_inverse_field_nd_anderson

    torch.manual_seed(20261221)
    raw_u = torch.randn(2, 18, 20, 22, 3, dtype=torch.float32) * 0.45
    u_smooth = separable_gaussian_3d(raw_u, sigma=2.2)
    u_smooth[:, 0] = u_smooth[:, -1] = 0.0
    u_smooth[:, :, 0] = u_smooth[:, :, -1] = 0.0
    u_smooth[:, :, :, 0] = u_smooth[:, :, :, -1] = 0.0
    sp = (0.9, 1.1, 1.3)
    orig = (-5.0, 3.0, 2.0)
    D = _oblique_direction_3d()

    # 1. Physical oblique float32 (B=2, m=5, check_interval=3) and float64 (B=1, m=3)
    for dt_t, batch_slice, m_val, ci, ca, stat_b in [
        (torch.float32, slice(0, 2), 5, 3, None, True),
        (torch.float32, slice(0, 1), 2, 1, 3, False),
        (torch.float32, slice(0, 1), 5, 0, None, True),
        (torch.float64, slice(0, 1), 3, 2, None, True),
    ]:
        u_in = u_smooth[batch_slice].to(dt_t)
        st_ref: dict = {}
        st_aot: dict = {}
        prev = set_aot_enabled(False)
        try:
            v_ref = update_inverse_field_nd_anderson(
                u_in, None, steps=12, m=m_val, spacing=sp, origin=orig, direction=D,
                check_interval=ci, check_after=ca, stationary_boundary=stat_b, stats=st_ref,
            )
        finally:
            set_aot_enabled(prev)
        v_aot = update_inverse_field_nd_anderson(
            u_in, None, steps=12, m=m_val, spacing=sp, origin=orig, direction=D,
            check_interval=ci, check_after=ca, stationary_boundary=stat_b, stats=st_aot,
        )
        assert st_aot["converged"] == st_ref["converged"]
        assert st_aot["steps"] == st_ref["steps"]
        tol = 2e-5 if dt_t == torch.float32 else 1e-11
        assert float((v_aot - v_ref).abs().max().item()) < tol

    # 2. Normalized [-1, 1] mode
    u_norm = u_smooth[:1] * 0.05
    st_ref, st_aot = {}, {}
    prev = set_aot_enabled(False)
    try:
        v_ref_n = update_inverse_field_nd_anderson(u_norm, None, steps=10, m=4, stats=st_ref)
    finally:
        set_aot_enabled(prev)
    v_aot_n = update_inverse_field_nd_anderson(u_norm, None, steps=10, m=4, stats=st_aot)
    assert st_aot == st_ref
    assert float((v_aot_n - v_ref_n).abs().max().item()) < 2e-5

    # 3. Idempotent zero-step exit when already converged
    st_idem: dict = {}
    v_idem = update_inverse_field_nd_anderson(
        u_smooth[:1], v_aot.to(torch.float32) if v_aot.shape[0] == 1 else v_ref[:1],
        steps=10, m=5, spacing=sp, origin=orig, direction=D,
        max_error_threshold=10.0, mean_error_threshold=10.0, stats=st_idem,
    )
    assert st_idem["converged"] is True
    assert st_idem["steps"] == 0

    # 4. Zero multi-thread drift (1 vs 4 threads)
    prev_th = torch.get_num_threads()
    try:
        torch.set_num_threads(1)
        v_t1 = update_inverse_field_nd_anderson(u_smooth[:1], None, steps=8, m=5, spacing=sp, origin=orig, direction=D)
        torch.set_num_threads(min(4, max(prev_th, 2)))
        v_t4 = update_inverse_field_nd_anderson(u_smooth[:1], None, steps=8, m=5, spacing=sp, origin=orig, direction=D)
    finally:
        torch.set_num_threads(prev_th)
    assert torch.equal(v_t1, v_t4)


def test_export_ants_displacement_field_zero_transpose_parity():
    """Verify optimized export_ants_displacement_field matches exact ITK axis/component reversal."""
    from syntx.spatial import export_ants_displacement_field

    rng = np.random.default_rng(777)
    arr3 = rng.standard_normal((12, 14, 16, 3)).astype(np.float32)
    ref3 = np.ascontiguousarray(np.transpose(arr3, (2, 1, 0, 3))[..., ::-1])
    img3_np = export_ants_displacement_field(arr3, origin=(1.0, 2.0, 3.0), spacing=(1.1, 1.2, 1.3))
    img3_cpu = export_ants_displacement_field(torch.from_numpy(arr3), origin=(1.0, 2.0, 3.0), spacing=(1.1, 1.2, 1.3))
    assert np.array_equal(img3_np.numpy(), ref3)
    assert np.array_equal(img3_cpu.numpy(), ref3)
    if torch.backends.mps.is_available():
        img3_mps = export_ants_displacement_field(torch.from_numpy(arr3).to("mps"), origin=(1.0, 2.0, 3.0), spacing=(1.1, 1.2, 1.3))
        assert np.array_equal(img3_mps.numpy(), ref3)

    arr2 = rng.standard_normal((10, 12, 2)).astype(np.float32)
    ref2 = np.ascontiguousarray(np.transpose(arr2, (1, 0, 2))[..., ::-1])
    img2_cpu = export_ants_displacement_field(torch.from_numpy(arr2), origin=(1.0, 2.0), spacing=(1.1, 1.2))
    assert np.array_equal(img2_cpu.numpy(), ref2)

