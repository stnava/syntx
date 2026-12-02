"""Wave-8 unit tests: acquisition_axes vectorization, batched pyramid cap, fused MI autograd, LRU caches, PET rigid."""

from __future__ import annotations

import re

import ants
import numpy as np
import pytest
import torch

import syntx.core.kernels as sk
from syntx.acquisition_axes import (
    _head_mask,
    _interleave_scores_from_means,
    _plane_means_3axes,
    _temporal_mean_fast,
    infer_slice_axis,
    interleave_scores,
)
from syntx.core.kernels import (
    _CUDA_R2_3D,
    RegisterParzenMattesMIFunction,
    has_mps_shader_backend,
    prepack_fixed_parzen_sparse4,
    rigid_sample_mattes_mi_3d,
    rigid_trilinear_sample_points_3d,
)
from syntx.pyramid import cap_ants_image, cap_series_zyx
from syntx.robust_affine import robust_cross_modal_rigid


def _gpu_device() -> torch.device | None:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if has_mps_shader_backend(torch.device("mps")):
        return torch.device("mps")
    return None


def test_cuda_r2_has_rigid_sample_mattes_mi_bwd_3d():
    match = re.search(
        r"rigid_sample_mattes_mi_bwd_3d\s*\(([^)]+)\)",
        _CUDA_R2_3D,
        flags=re.MULTILINE,
    )
    assert match is not None
    params = [p.strip() for p in match.group(1).split(",") if p.strip()]
    assert len(params) == 24
    assert "r2_trilin_exact_val_grad_cu" in _CUDA_R2_3D
    assert "flags & 32" in _CUDA_R2_3D


def test_exact_trilinear_grad_matches_grid_sample_on_high_freq_volume():
    dev = _gpu_device()
    if dev is None:
        pytest.skip("No GPU kernel backend available")
    import torch.nn.functional as F

    g = torch.Generator(device="cpu").manual_seed(77)
    nz, ny, nx = 28, 32, 36
    n_pts, k_bins = 2048, 32
    pad = 2.0
    mov = torch.rand((1, 1, nz, ny, nx), generator=g, dtype=torch.float32).to(dev)
    xc = torch.randn((n_pts, 3), generator=g, dtype=torch.float32).to(dev) * 6.0
    a0 = (torch.eye(3, dtype=torch.float32).view(1, 1, 3, 3) + 0.04 * torch.randn((1, 1, 3, 3), generator=g)).to(dev)
    c0 = torch.tensor([[[nx * 0.5, ny * 0.5, nz * 0.5]]], dtype=torch.float32, device=dev)
    fv = torch.rand((n_pts,), generator=g, dtype=torch.float32).to(dev)
    fi_i, fi_w, _ = prepack_fixed_parzen_sparse4((fv * 2.0 - 1.0), num_bins=k_bins, pad=pad)
    fi_i, fi_w = fi_i.to(dev), fi_w.to(dev)

    a_f = a0.clone().requires_grad_(True)
    c_f = c0.clone().requires_grad_(True)
    loss_f = rigid_sample_mattes_mi_3d(
        mov, xc, a_f, c_f, fi_i, fi_w,
        num_bins=k_bins, lo=0.0, inv_span2_b=2.0, min_val=-1.0, max_val=1.0, pad=pad,
        exact_trilinear_grad=True,
    )
    assert loss_f is not None
    loss_f.sum().backward()

    a_r = a0.clone().requires_grad_(True)
    c_r = c0.clone().requires_grad_(True)
    ixyz = torch.matmul(xc.unsqueeze(0).unsqueeze(0), a_r.transpose(-1, -2)) + c_r.unsqueeze(2)
    grid = torch.stack(
        [
            ixyz[..., 0] * (2.0 / (nx - 1)) - 1.0,
            ixyz[..., 1] * (2.0 / (ny - 1)) - 1.0,
            ixyz[..., 2] * (2.0 / (nz - 1)) - 1.0,
        ],
        dim=-1,
    ).view(1, 1, 1, n_pts, 3)
    vals = F.grid_sample(mov, grid, mode="bilinear", padding_mode="zeros", align_corners=True).view(1, n_pts)
    loss_r = RegisterParzenMattesMIFunction.apply(vals * 2.0 - 1.0, fi_i, fi_w, k_bins, -1.0, 1.0, pad, None)
    loss_r.sum().backward()

    rel_a = float((a_f.grad - a_r.grad).norm() / torch.clamp(a_r.grad.norm(), min=1e-12))
    rel_c = float((c_f.grad - c_r.grad).norm() / torch.clamp(c_r.grad.norm(), min=1e-12))
    assert float((loss_f.detach() - loss_r.detach()).abs().max()) < 1e-5
    assert rel_a < 1e-4
    assert rel_c < 1e-4


def test_acquisition_axes_interleave_and_levels_parity():
    rng = np.random.default_rng(17)
    base = rng.uniform(50.0, 200.0, size=(18, 20, 16)).astype(np.float32)
    mask = np.zeros_like(base, dtype=bool)
    mask[2:-2, 2:-2, 2:-2] = True
    base[~mask] = 0.0

    # Inject interleaved slice modulation along axis 2 and shell levels along time.
    T = 24
    parity = (np.arange(16) % 2 == 0).astype(np.float32).reshape(1, 1, 16)
    levels = np.array([0 if t % 3 == 0 else (1000 if t % 3 == 1 else 2000) for t in range(T)])
    frames = []
    for t in range(T):
        level_gain = 1.0 - 0.15 * (levels[t] / 2000.0)
        mod = 1.0 + (0.04 if t % 2 == 0 else -0.04) * (2.0 * parity - 1.0)
        frames.append((base * level_gain * mod + rng.normal(0, 0.2, size=base.shape)).astype(np.float32))

    arr_c = np.ascontiguousarray(np.stack(frames, axis=-1), dtype=np.float32)
    arr_f = np.asfortranarray(arr_c)
    img_4d = ants.from_numpy(arr_c, spacing=(2.0, 2.0, 2.0, 1.0))

    a4_fast, mean3 = _temporal_mean_fast(img_4d)
    assert np.allclose(mean3, arr_c.mean(axis=-1), atol=1e-4)
    assert np.allclose(a4_fast, arr_c, atol=1e-6)

    hm = _head_mask(mean3)
    sc_c = interleave_scores(arr_c, hm)
    sc_f = interleave_scores(arr_f, hm)
    assert np.allclose(sc_c, sc_f, atol=1e-10, rtol=1e-10)
    means, _valid = _plane_means_3axes(arr_c, hm)
    assert np.allclose(sc_c, _interleave_scores_from_means(means, _valid), atol=1e-10, rtol=1e-10)

    inf = infer_slice_axis(img_4d, levels=levels)
    assert inf.voxel_axis == 2
    assert inf.source == "interleave"


@pytest.mark.parametrize("spacing", [(1.2, 1.5, 1.8), (2.5, 2.5, 2.5)])
def test_cap_series_zyx_parity_with_cap_ants_image(spacing):
    rng = np.random.default_rng(29)
    n_t = 5
    arr_xyzt = rng.uniform(0.0, 100.0, size=(20, 22, 18, n_t)).astype(np.float32)
    origin = (10.5, -4.2, 7.0)
    ang = np.radians(12.0)
    direction = np.array(
        [[np.cos(ang), -np.sin(ang), 0.0], [np.sin(ang), np.cos(ang), 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )
    tpl = ants.from_numpy(arr_xyzt[..., 0], origin=origin, spacing=spacing, direction=direction)
    vols_tzyx = np.ascontiguousarray(np.transpose(arr_xyzt, (3, 2, 1, 0)), dtype=np.float32)

    capped_tzyx, tpl_cap = cap_series_zyx(vols_tzyx, tpl, max_resolution_mm=2.0, device="cpu")
    ref_list = [
        cap_ants_image(
            ants.from_numpy(arr_xyzt[..., t], origin=origin, spacing=spacing, direction=direction),
            max_resolution_mm=2.0,
        )
        for t in range(n_t)
    ]

    assert tpl_cap.shape == ref_list[0].shape
    assert np.allclose(tpl_cap.origin, ref_list[0].origin, atol=1e-6)
    assert np.allclose(tpl_cap.spacing, ref_list[0].spacing, atol=1e-6)
    assert np.allclose(tpl_cap.direction, ref_list[0].direction, atol=1e-6)
    for t in range(n_t):
        got_xyz = np.transpose(capped_tzyx[t], (2, 1, 0))
        assert np.allclose(got_xyz, ref_list[t].numpy(), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("use_scale,use_pw,use_ov", [(False, False, False), (True, True, False), (True, False, True)])
def test_rigid_sample_mattes_mi_3d_autograd_parity(use_scale: bool, use_pw: bool, use_ov: bool):
    dev = _gpu_device()
    if dev is None:
        pytest.skip("No GPU kernel backend available")

    g = torch.Generator(device="cpu").manual_seed(101 + int(use_scale) + 2 * int(use_pw) + 4 * int(use_ov))
    B, M, S, K = 3, 2, 512, 16
    nz, ny, nx = 18, 20, 22
    mov = torch.rand((B, nz, ny, nx), generator=g, dtype=torch.float32).to(dev)
    xc = torch.randn((S, 3), generator=g, dtype=torch.float32).to(dev) * 4.0
    a0 = (torch.eye(3, dtype=torch.float32).view(1, 1, 3, 3) + 0.03 * torch.randn((B, M, 3, 3), generator=g)).to(dev)
    c0 = torch.tensor([nx * 0.5, ny * 0.5, nz * 0.5], dtype=torch.float32).view(1, 1, 3).repeat(B, M, 1).to(dev)
    sc0 = torch.full((B, M), 1.09, dtype=torch.float32, device=dev) if use_scale else None

    fv = torch.rand((S,), generator=g, dtype=torch.float32).to(dev)
    fi_i, fi_w, _ = prepack_fixed_parzen_sparse4((fv * 2.0 - 1.0), num_bins=K)
    fi_i, fi_w = fi_i.to(dev), fi_w.to(dev)
    pw = torch.rand((B, S), generator=g, dtype=torch.float32).to(dev) if use_pw else None
    inv_span2 = torch.tensor([1.9, 2.0, 2.1], dtype=torch.float32, device=dev)
    lo = 0.05

    am_f = a0.clone().requires_grad_(True)
    cv_f = c0.clone().requires_grad_(True)
    sc_f = sc0.clone().requires_grad_(True) if sc0 is not None else None

    # Public return_overlap_stats=True must safely return None under autograd.
    if use_ov:
        assert (
            rigid_sample_mattes_mi_3d(
                mov, xc, am_f, cv_f, fi_i, fi_w,
                num_bins=K, lo=lo, inv_span2_b=inv_span2,
                scale_q=sc_f, point_weights=pw, return_overlap_stats=True,
            )
            is None
        )
        res_f = rigid_sample_mattes_mi_3d(
            mov, xc, am_f, cv_f, fi_i, fi_w,
            num_bins=K, lo=lo, inv_span2_b=inv_span2,
            scale_q=sc_f, point_weights=pw, _return_detached_overlap=True,
        )
        assert res_f is not None
        l_f, ov_in, ov_oob = res_f
        assert not ov_in.requires_grad and not ov_oob.requires_grad
    else:
        l_f = rigid_sample_mattes_mi_3d(
            mov, xc, am_f, cv_f, fi_i, fi_w,
            num_bins=K, lo=lo, inv_span2_b=inv_span2,
            scale_q=sc_f, point_weights=pw,
        )
        assert l_f is not None
    w_loss = torch.tensor([[1.0, 0.7], [0.5, 1.2], [0.9, 0.6]], device=dev, dtype=torch.float32)
    (l_f * w_loss).sum().backward()

    am_t = a0.clone().requires_grad_(True)
    cv_t = c0.clone().requires_grad_(True)
    sc_t = sc0.clone().requires_grad_(True) if sc0 is not None else None
    w = rigid_trilinear_sample_points_3d(mov, xc, am_t, cv_t, scale_q=sc_t)
    assert w is not None
    ws = (w - lo) * inv_span2.view(B, 1, 1) - 1.0
    pw_q = pw.unsqueeze(1).expand(B, M, S).reshape(B * M, S) if pw is not None else None
    l_t = RegisterParzenMattesMIFunction.apply(
        ws.reshape(B * M, S), fi_i, fi_w, K, -1.0, 1.0, 2.0, pw_q
    ).view(B, M)
    (l_t * w_loss).sum().backward()

    assert float((l_f.detach() - l_t.detach()).abs().max()) < 1e-5
    assert float((am_f.grad - am_t.grad).abs().max()) < 1e-4
    assert float((cv_f.grad - cv_t.grad).abs().max()) < 1e-4
    if sc0 is not None:
        assert float((sc_f.grad - sc_t.grad).abs().max()) < 1e-4


def test_const_caches_use_lru_without_full_clear():
    dev = torch.device("cpu")
    orig_i = dict(sk._CONST_INT4_CACHE)
    orig_f = dict(sk._CONST_FLOAT4_CACHE)
    try:
        sk._CONST_INT4_CACHE.clear()
        sk._CONST_FLOAT4_CACHE.clear()
        k_first = (str(dev), -999999, 1, 2, 3)
        _ = sk._cached_int4(dev, -999999, 1, 2, 3)
        _ = sk._cached_float4(dev, -999.5, 1.0, 2.0, 3.0)
        for i in range(2100):
            # Keep k_first hot once midway to exercise LRU promotion.
            if i == 1000:
                _ = sk._cached_int4(dev, -999999, 1, 2, 3)
                _ = sk._cached_float4(dev, -999.5, 1.0, 2.0, 3.0)
            _ = sk._cached_int4(dev, i, i + 1, i + 2, i + 3)
            _ = sk._cached_float4(dev, float(i), float(i) + 1.0, 0.0, 0.0)
        assert len(sk._CONST_INT4_CACHE) == 2048
        assert len(sk._CONST_FLOAT4_CACHE) == 2048
        assert k_first in sk._CONST_INT4_CACHE
    finally:
        sk._CONST_INT4_CACHE.clear()
        sk._CONST_INT4_CACHE.update(orig_i)
        sk._CONST_FLOAT4_CACHE.clear()
        sk._CONST_FLOAT4_CACHE.update(orig_f)


def test_robust_cross_modal_rigid_synthetic_determinism():
    from syntx.motion_simulation import make_head_phantom

    ph = make_head_phantom(shape=(36, 40, 32), spacing=(3.0, 3.0, 3.0), seed=5)
    t1 = (ph.gm + 0.8 * ph.wm + 0.2 * ph.csf).astype(np.float32)
    pet = (1.2 * ph.gm + 0.4 * ph.wm + 0.1 * ph.csf).astype(np.float32)
    t1_im = ants.from_numpy(t1, origin=(0.0, 0.0, 0.0), spacing=(3.0, 3.0, 3.0))
    pet_im = ants.from_numpy(pet, origin=(2.0, -1.5, 1.0), spacing=(3.0, 3.0, 3.0))
    dev_str = "mps" if has_mps_shader_backend(torch.device("mps")) else ("cuda" if torch.cuda.is_available() else "cpu")

    r1 = robust_cross_modal_rigid(
        fixed=pet_im, moving=t1_im, seed=42, device=dev_str, stage1_mode="com_only", aff_iterations=(20, 10)
    )
    r2 = robust_cross_modal_rigid(
        fixed=pet_im, moving=t1_im, seed=42, device=dev_str, stage1_mode="com_only", aff_iterations=(20, 10)
    )
    tx1 = ants.read_transform(r1["fwdtransforms"][0])
    tx2 = ants.read_transform(r2["fwdtransforms"][0])
    assert np.allclose(tx1.parameters, tx2.parameters, atol=1e-7)
