"""Wave-7 tests: fused rigid sampling + Parzen Mattes MI kernel and FixedTarget affine cache."""

from __future__ import annotations

import os
import re

import ants
import numpy as np
import pytest
import torch

from syntx.cohort import FixedTarget
from syntx.core.kernels import (
    _CUDA_R2_3D,
    RegisterParzenMattesMIFunction,
    has_mps_shader_backend,
    prepack_fixed_parzen_sparse4,
    rigid_sample_mattes_mi_3d,
    rigid_trilinear_sample_points_3d,
)
from syntx.motion_batched import batched_rigid_register_pass
from syntx.robust_affine import _AffinePath, _batched_path_matrices_3d, robust_affine


def _gpu_device() -> torch.device | None:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if has_mps_shader_backend(torch.device("mps")):
        return torch.device("mps")
    return None


def test_cuda_r2_has_rigid_sample_parzen_joint_hist_3d():
    match = re.search(
        r"rigid_sample_parzen_joint_hist_3d\s*\(([^)]+)\)",
        _CUDA_R2_3D,
        flags=re.MULTILINE,
    )
    assert match is not None
    params = [p.strip() for p in match.group(1).split(",") if p.strip()]
    assert len(params) == 24


def test_batched_path_matrices_3d_parity():
    torch.manual_seed(7)
    paths = []
    for k in range(4):
        p = _AffinePath(
            np.eye(3, dtype=np.float32) + 0.05 * k,
            np.array([k, -k, 0.5 * k], dtype=np.float32),
            3,
            torch.device("cpu"),
            f"p{k}",
            spacing=(1.0, 1.0, 2.0),
        )
        with torch.no_grad():
            p.omega.normal_(0, 0.2)
            p.scale.normal_(0, 0.1)
            p.shear.normal_(0, 0.1)
        paths.append(p)

    for dof in ("rigid", "affine"):
        with torch.no_grad():
            ref = torch.stack([p.matrix(dof) for p in paths], dim=0)
            got = _batched_path_matrices_3d(
                torch.stack([p.omega for p in paths], dim=0),
                torch.stack([p.B for p in paths], dim=0),
                torch.stack([p.scale for p in paths], dim=0),
                torch.stack([p.shear for p in paths], dim=0),
                dof,
            )
            assert float((ref - got).abs().max()) < 1e-6


def test_rigid_sample_mattes_mi_3d_parity_and_determinism():
    dev = _gpu_device()
    if dev is None:
        pytest.skip("No GPU kernel backend available")

    torch.manual_seed(11)
    b_mov, m_poses, n_pts = 3, 5, 1600
    nx, ny, nz = 22, 24, 20
    mov = torch.rand((b_mov, nz, ny, nx), device=dev, dtype=torch.float32)
    xc = (torch.rand((n_pts, 3), device=dev, dtype=torch.float32) - 0.5) * 9.0
    a_mat = torch.eye(3, device=dev, dtype=torch.float32).view(1, 1, 3, 3).expand(b_mov, m_poses, 3, 3).clone()
    a_mat += 0.08 * torch.randn_like(a_mat)
    c_vec = torch.tensor([10.5, 11.5, 9.5], device=dev, dtype=torch.float32).view(1, 1, 3) + torch.randn(
        (b_mov, m_poses, 3), device=dev
    )
    scale_q = 0.8 + 0.35 * torch.rand((b_mov, m_poses), device=dev, dtype=torch.float32)
    hi_b = torch.tensor([0.9, 1.15, 1.0], device=dev, dtype=torch.float32)
    lo = 0.1
    inv_b = 2.0 / (hi_b - lo + 1e-8)

    with torch.no_grad():
        for per_fi in (False, True):
            fv = torch.rand((b_mov, n_pts) if per_fi else (n_pts,), device=dev, dtype=torch.float32) * 2.0 - 1.0
            fi_i, fi_w, _ = prepack_fixed_parzen_sparse4(fv, num_bins=32, min_val=-1.0, max_val=1.0, pad=2.0)
            for pw_mode in (None, "1d", "2d"):
                pw = (
                    None
                    if pw_mode is None
                    else (
                        torch.rand((n_pts,), device=dev)
                        if pw_mode == "1d"
                        else torch.rand((b_mov, n_pts), device=dev)
                    )
                )
                w_ref = rigid_trilinear_sample_points_3d(mov, xc, a_mat, c_vec, scale_q=scale_q)
                ws_ref = (w_ref - lo) / (hi_b.view(b_mov, 1, 1) - lo + 1e-8) * 2.0 - 1.0
                fi_i_ex = (
                    fi_i.unsqueeze(1).expand(b_mov, m_poses, n_pts, 4).reshape(b_mov * m_poses, n_pts, 4)
                    if per_fi
                    else fi_i
                )
                fi_w_ex = (
                    fi_w.unsqueeze(1).expand(b_mov, m_poses, n_pts, 4).reshape(b_mov * m_poses, n_pts, 4)
                    if per_fi
                    else fi_w
                )
                pw_ex = (
                    None
                    if pw is None
                    else (
                        pw
                        if pw_mode == "1d"
                        else pw.unsqueeze(1).expand(b_mov, m_poses, n_pts).reshape(b_mov * m_poses, n_pts)
                    )
                )
                loss_ref = RegisterParzenMattesMIFunction.apply(
                    ws_ref.reshape(b_mov * m_poses, n_pts), fi_i_ex, fi_w_ex, 32, -1.0, 1.0, 2.0, pw_ex
                ).view(b_mov, m_poses)

                loss_a, ov_in, ov_oob = rigid_sample_mattes_mi_3d(
                    mov,
                    xc,
                    a_mat,
                    c_vec,
                    fi_i,
                    fi_w,
                    num_bins=32,
                    lo=lo,
                    inv_span2_b=inv_b,
                    scale_q=scale_q,
                    point_weights=pw,
                    return_overlap_stats=True,
                )
                loss_b = rigid_sample_mattes_mi_3d(
                    mov,
                    xc,
                    a_mat,
                    c_vec,
                    fi_i,
                    fi_w,
                    num_bins=32,
                    lo=lo,
                    inv_span2_b=inv_b,
                    scale_q=scale_q,
                    point_weights=pw,
                )
                assert loss_a is not None and loss_b is not None
                assert float((loss_a - loss_b).abs().max()) == 0.0
                assert float((loss_a - loss_ref).abs().max()) < 1e-5

                pts_idx = torch.einsum("bmij,sj->bmsi", a_mat, xc) + c_vec.unsqueeze(2)
                yn = torch.stack(
                    [
                        2.0 * pts_idx[..., 0] / (nx - 1) - 1.0,
                        2.0 * pts_idx[..., 1] / (ny - 1) - 1.0,
                        2.0 * pts_idx[..., 2] / (nz - 1) - 1.0,
                    ],
                    dim=-1,
                )
                may = yn.abs().amax(dim=-1)
                assert float((ov_in - torch.sigmoid(20.0 * (1.02 - may)).mean(dim=-1)).abs().max()) < 1e-5
                assert float((ov_oob - torch.relu(may - 1.0).mean(dim=-1)).abs().max()) < 1e-5


def test_motion_correction_batched_fused_kernel_parity(monkeypatch, tmp_path):
    dev = _gpu_device()
    if dev is None:
        pytest.skip("No GPU kernel backend available")

    rng = np.random.default_rng(123)
    base = np.zeros((24, 24, 20), dtype=np.float32)
    xx, yy, zz = np.meshgrid(np.arange(24), np.arange(24), np.arange(20), indexing="ij")
    base += np.exp(-(((xx - 12.0) / 5.0) ** 2 + ((yy - 12.0) / 6.0) ** 2 + ((zz - 10.0) / 4.5) ** 2))
    base += 0.15 * rng.normal(size=base.shape).astype(np.float32)
    ref_img = ants.from_numpy(base, origin=(0.0, 0.0, 0.0), spacing=(2.0, 2.0, 2.0))
    moving_imgs = [
        ants.from_numpy(
            np.roll(base, shift=(k % 2, 0, -(k % 2)), axis=(0, 1, 2)).astype(np.float32),
            origin=(0.0, 0.0, 0.0),
            spacing=(2.0, 2.0, 2.0),
        )
        for k in range(4)
    ]

    _, _, _, info_fused = batched_rigid_register_pass(
        ref_img,
        moving_imgs,
        device=dev.type,
        metric="mattes",
        schedule_mode="default",
        return_pe_affine=True,
        outprefix=str(tmp_path / "fused_"),
        write_transforms=False,
        verbose=False,
    )
    monkeypatch.setenv("SYNTX_DISABLE_CUSTOM_KERNELS", "1")
    _, _, _, info_unfused = batched_rigid_register_pass(
        ref_img,
        moving_imgs,
        device=dev.type,
        metric="mattes",
        schedule_mode="default",
        return_pe_affine=True,
        outprefix=str(tmp_path / "unfused_"),
        write_transforms=False,
        verbose=False,
    )
    assert np.max(np.abs(info_fused["_poses"]["t"] - info_unfused["_poses"]["t"])) < 1e-2
    assert np.max(np.abs(info_fused["_poses"]["R"] - info_unfused["_poses"]["R"])) < 5e-3


def test_fixed_target_robust_affine_caches_and_parity():
    dev = _gpu_device()
    if dev is None:
        pytest.skip("No GPU kernel backend available")

    xx, yy, zz = np.meshgrid(np.arange(24), np.arange(24), np.arange(24), indexing="ij")
    vol_f = (
        np.exp(-(((xx - 12.0) / 5.0) ** 2 + ((yy - 11.0) / 6.0) ** 2 + ((zz - 12.0) / 4.5) ** 2))
        + 0.4 * np.exp(-(((xx - 15.0) / 2.5) ** 2 + ((yy - 13.0) / 2.5) ** 2 + ((zz - 10.0) / 2.5) ** 2))
    ).astype(np.float32)
    vol_m = np.roll(vol_f, shift=(2, -1, 1), axis=(0, 1, 2)).astype(np.float32)
    fx = ants.from_numpy(vol_f, origin=(-24.0, -24.0, -24.0), spacing=(2.0, 2.0, 2.0))
    mv = ants.from_numpy(vol_m, origin=(-24.0, -24.0, -24.0), spacing=(2.0, 2.0, 2.0))

    ft = FixedTarget.from_image(fx, scales=[4, 2], device=dev.type)
    r_ft1 = robust_affine(fixed=ft, moving=mv, mode="auto", levels=[4, 2], device=dev.type, write_transforms=False)
    r_ft2 = robust_affine(fixed=ft, moving=mv, mode="auto", levels=[4, 2], device=dev.type, write_transforms=False)
    r_raw = robust_affine(fixed=fx, moving=mv, mode="auto", levels=[4, 2], device=dev.type, write_transforms=False)

    assert len(ft._phase_corr_cache) >= 1
    assert len(ft._affine_fw_cache) >= 1
    A1, t1 = r_ft1["affine_matrix"]
    A2, t2 = r_ft2["affine_matrix"]
    Ar, tr = r_raw["affine_matrix"]
    assert np.allclose(A1, A2, atol=1e-6) and np.allclose(t1, t2, atol=1e-6)
    assert np.allclose(A1, Ar, atol=1e-4) and np.allclose(t1, tr, atol=1e-3)
