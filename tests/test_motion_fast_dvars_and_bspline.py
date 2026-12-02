"""Parity tests for fused 3-D cubic B-spline GPU sampling, C-contiguous DVARS/variance, and write_transforms=False."""

from __future__ import annotations

import glob
import os

import ants
import numpy as np
import pytest
import torch

from syntx.motion import _series_dvars_var_mean, calculate_dvars, motion_correction
from syntx.motion_design import make_design, motion_correct_design
from syntx.transforms import (
    TransformChain,
    TransformElement,
    _bspline_prefilter_and_pad_5d,
    _sample_bspline_padded_5d,
    apply_transforms,
    resample_series,
)


def _gpu_devices() -> list[str]:
    devs: list[str] = []
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        devs.append("mps")
    if torch.cuda.is_available():
        devs.append("cuda")
    return devs


@pytest.mark.parametrize("gpu_dev", _gpu_devices() or ["cpu"])
def test_fused_bspline_3d_cidx_and_oblique_affine_parity(gpu_dev: str) -> None:
    rng = np.random.default_rng(123)
    vol = rng.standard_normal((4, 1, 18, 20, 22), dtype=np.float32)
    cidx = torch.tensor(rng.uniform(-1.5, 23.5, size=(4, 4096, 3)), dtype=torch.float32)
    sc = torch.tensor([1.0, 0.91, 1.07, 0.86], dtype=torch.float32)

    c_cpu = _bspline_prefilter_and_pad_5d(torch.from_numpy(vol))
    out_cpu = _sample_bspline_padded_5d(
        c_cpu, cidx, torch.tensor([22.0, 20.0, 18.0]), check_inside=True, defaultvalue=0.25, scales=sc
    )
    c_gpu = _bspline_prefilter_and_pad_5d(torch.from_numpy(vol).to(gpu_dev))
    out_gpu = _sample_bspline_padded_5d(
        c_gpu,
        cidx.to(gpu_dev),
        torch.tensor([22.0, 20.0, 18.0], device=gpu_dev),
        check_inside=True,
        defaultvalue=0.25,
        scales=sc.to(gpu_dev),
    ).cpu()
    assert float((out_gpu - out_cpu).abs().max()) < 2e-5

    q, _ = np.linalg.qr(rng.standard_normal((3, 3)))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    d4 = np.eye(4, dtype=np.float64)
    d4[:3, :3] = q
    img4d = ants.from_numpy(
        rng.standard_normal((22, 20, 18, 5), dtype=np.float32),
        origin=(12.0, -9.0, 4.0, 0.0),
        spacing=(2.0, 2.0, 2.5, 1.5),
        direction=d4,
    )
    ref3d = ants.from_numpy(
        np.zeros((20, 18, 16), dtype=np.float32),
        origin=(11.0, -8.5, 5.0),
        spacing=(2.1, 2.0, 2.4),
        direction=q,
    )
    chains = []
    for k in range(5):
        ang = 0.03 * (k - 2)
        c, s = np.cos(ang), np.sin(ang)
        m_mat = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        b_vec = np.array([0.35 * k, -0.25 * k, 0.2 * k], dtype=np.float64)
        chains.append(TransformChain([TransformElement.from_affine(m_mat, b_vec)]))
    vs = [1.0, 0.94, 1.06, 0.98, 1.02]

    res_gpu = resample_series(
        img4d, motion_chains=chains, reference=ref3d, interpolator="bSpline", jacobian=True, volume_scales=vs, device=gpu_dev
    ).numpy()
    res_cpu = resample_series(
        img4d, motion_chains=chains, reference=ref3d, interpolator="bSpline", jacobian=True, volume_scales=vs, device="cpu"
    ).numpy()
    assert float(np.max(np.abs(res_gpu - res_cpu))) < 3e-5

    ts_gpu = apply_transforms(
        fixed=ref3d, moving=img4d, transformlist=chains[2], interpolator="bSpline", imagetype=3, defaultvalue=-1.0, device=gpu_dev
    ).numpy()
    ts_cpu = apply_transforms(
        fixed=ref3d, moving=img4d, transformlist=chains[2], interpolator="bSpline", imagetype=3, defaultvalue=-1.0, device="cpu"
    ).numpy()
    assert float(np.max(np.abs(ts_gpu - ts_cpu))) < 3e-5


def test_fast_f_contiguous_dvars_and_variance_parity() -> None:
    rng = np.random.default_rng(77)
    raw = (5e4 + 40.0 * rng.standard_normal((20, 18, 16, 40))).astype(np.float32)
    img4d = ants.from_numpy(raw, origin=(0.0, 0.0, 0.0, 0.0), spacing=(2.0, 2.0, 2.0, 1.0))
    arr_f = img4d.view()
    assert arr_f.flags["F_CONTIGUOUS"]

    mean_ref = np.mean(arr_f, axis=-1, dtype=np.float64)
    mask_ref = mean_ref > (0.05 * np.max(mean_ref))
    diff_ref = np.diff(arr_f[mask_ref].astype(np.float64), axis=-1)
    dv_ref = np.zeros(arr_f.shape[-1], dtype=np.float64)
    dv_ref[1:] = np.sqrt(np.mean(diff_ref * diff_ref, axis=0)) / 5e4
    var_ref = float(np.mean(np.var(arr_f[mask_ref].astype(np.float64), axis=-1)))

    dv_out = calculate_dvars(img4d, reference_intensity=5e4)
    mean_out, _, dv_out2, var_out = _series_dvars_var_mean(
        arr_f, mask_dvars=mask_ref, mask_var=mask_ref, reference_intensity=5e4, need_mean=True
    )
    assert mean_out is not None
    np.testing.assert_allclose(mean_out, mean_ref, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(dv_out, dv_ref, rtol=1e-11, atol=1e-12)
    np.testing.assert_allclose(dv_out2, dv_ref, rtol=1e-11, atol=1e-12)
    assert abs(var_out - var_ref) / max(var_ref, 1e-12) < 1e-11


def test_write_transforms_false_parity_and_zero_mat_files(tmp_path) -> None:
    rng = np.random.default_rng(9)
    zz, yy, xx = np.mgrid[-1:1:16j, -1:1:16j, -1:1:16j]
    base = np.exp(-3.0 * (xx * xx + 1.4 * yy * yy + 0.8 * zz * zz)).astype(np.float32) * 500.0
    vols = []
    for k in range(8):
        vols.append(np.roll(base, shift=(k % 2), axis=0) + rng.normal(0.0, 2.0, size=base.shape).astype(np.float32))
    img4d = ants.from_numpy(
        np.stack(vols, axis=-1), origin=(0.0, 0.0, 0.0, 0.0), spacing=(3.0, 3.0, 3.0, 1.5)
    )

    p_true = os.path.join(str(tmp_path), "w_true_")
    p_false = os.path.join(str(tmp_path), "w_false_")
    mc_true = motion_correction(img4d, preset="bold", outprefix=p_true, write_transforms=True, device="cpu")
    mc_false = motion_correction(img4d, preset="bold", outprefix=p_false, write_transforms=False, device="cpu")

    assert len(glob.glob(f"{p_true}*.mat")) == 8
    assert len(glob.glob(f"{p_false}*.mat")) == 0
    assert len(mc_false["transform_chains"]) == 8
    assert mc_false["mean_corrected"] is not None
    np.testing.assert_allclose(mc_false["fd"], mc_true["fd"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        mc_false["motion_corrected"].numpy(), mc_true["motion_corrected"].numpy(), rtol=1e-5, atol=1e-4
    )

    levels = np.array([0, 0, 1, 1, 0, 1, 1, 1], dtype=int)
    des = make_design("custom", levels=levels)
    d_prefix = os.path.join(str(tmp_path), "des_")
    md_true = motion_correct_design(img4d, des, outprefix=d_prefix, write_transforms=True, device="cpu")
    # Internal H0 never writes h0_*.mat files; only H1 writes h1_*.mat when write_transforms=True
    assert len(glob.glob(f"{d_prefix}h0_*.mat")) == 0
    assert len(glob.glob(f"{d_prefix}h1_*.mat")) == 8

    d_false_prefix = os.path.join(str(tmp_path), "des_false_")
    md_false = motion_correct_design(img4d, des, outprefix=d_false_prefix, write_transforms=False, device="cpu")
    assert len(glob.glob(f"{d_false_prefix}*.mat")) == 0
    assert md_false["transform_chains"] is not None
    np.testing.assert_allclose(md_false["fd"], md_true["fd"], rtol=1e-5, atol=1e-6)
    np.testing.assert_allclose(
        md_false["motion_corrected"].numpy(), md_true["motion_corrected"].numpy(), rtol=1e-5, atol=1e-4
    )
