"""Regression and parity tests for GPU kernel hardening, inverse fallbacks,
extended 3-D separable Gaussian dispatch, CUDA CPU-bounce prevention, and
parallel NIfTI staging (`write_ants_images_fast`)."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from unittest import mock

import ants
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from syntx.core import inverse as inv_mod
from syntx.core import kernels as kern_mod
from syntx.core import smoothing as smooth_mod


def _ref_separable_1d_conv(x: torch.Tensor, kernels) -> torch.Tensor:
    y = x
    for d, k in enumerate(kernels):
        if k is None:
            continue
        k3 = k.reshape(1, 1, -1).to(device=y.device, dtype=y.dtype)
        if k3.shape[-1] == 1 and float(k3.item()) == 1.0:
            continue
        pad = k3.shape[-1] // 2
        B, C, D, H, W = y.shape
        if d == 0:
            y = F.conv1d(y.permute(0, 1, 3, 4, 2).reshape(B * C * H * W, 1, D), k3, padding=pad)
            y = y.view(B, C, H, W, D).permute(0, 1, 4, 2, 3)
        elif d == 1:
            y = F.conv1d(y.permute(0, 1, 2, 4, 3).reshape(B * C * D * W, 1, H), k3, padding=pad)
            y = y.view(B, C, D, W, H).permute(0, 1, 2, 4, 3)
        else:
            y = F.conv1d(y.reshape(B * C * D * H, 1, W), k3, padding=pad).view(B, C, D, H, W)
    return y.contiguous()


def test_msl_compile_failure_sticky_fallback_and_no_crash():
    """A Metal shader compile failure must set _MPS_SHADER_FAILED and fall back cleanly."""
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")

    dev = torch.device("mps")
    saved_cache = dict(kern_mod._MSL_LIBRARY_CACHE)
    saved_failed = kern_mod._MPS_SHADER_FAILED
    saved_warned = kern_mod._MPS_SHADER_WARNED
    try:
        kern_mod._MSL_LIBRARY_CACHE.clear()
        kern_mod._MPS_SHADER_FAILED = False
        kern_mod._MPS_SHADER_WARNED = False

        with mock.patch.object(
            torch.mps, "compile_shader", side_effect=RuntimeError("simulated metal compile error")
        ):
            assert kern_mod._get_msl_lib("jacobian_3d", kern_mod._MSL_JACOBIAN_3D) is None
            assert kern_mod._MPS_SHADER_FAILED is True
            assert kern_mod.has_mps_shader_backend(dev) is False
            assert kern_mod.dd_fused_kernels_ready(dev) is False

            # Reset sticky flag once per call to prove each launcher guards `lib is None`
            x5 = torch.randn((1, 1, 6, 7, 8), device=dev, dtype=torch.float32)
            ref_bm = F.avg_pool3d(x5.cpu(), kernel_size=3, stride=1, padding=1, count_include_pad=False)
            kern_mod._MPS_SHADER_FAILED = False
            got_bm = kern_mod.fused_box_mean_3d(x5, 3, count_include_pad=False)
            assert torch.allclose(got_bm.cpu(), ref_bm, atol=1e-5)

            kern_mod._MPS_SHADER_FAILED = False
            g5 = torch.zeros((1, 6, 7, 8, 3), device=dev, dtype=torch.float32)
            w_out, dg_out = kern_mod.fused_trilinear_warp_and_grad_3d(x5, g5, padding_mode="zeros")
            assert w_out.shape == x5.shape and dg_out.shape == g5.shape

            kern_mod._MPS_SHADER_FAILED = False
            k1 = torch.tensor([0.25, 0.5, 0.25], device=dev, dtype=torch.float32)
            assert kern_mod.fused_separable_gaussian_3d(x5, [k1, k1, k1], channels_last=False) is None

            kern_mod._MPS_SHADER_FAILED = False
            m4 = torch.zeros((1, 6, 7, 8), device=dev, dtype=torch.bool)
            assert kern_mod.fused_dilate_mask_l1_3d(m4, 1) is None

            kern_mod._MPS_SHADER_FAILED = False
            u_cl = torch.zeros((1, 6, 7, 8, 3), device=dev, dtype=torch.float32)
            assert kern_mod.fused_jacobian_det_3d(u_cl, (1.0, 1.0, 1.0)) is None

            kern_mod._MPS_SHADER_FAILED = False
            m_fft = torch.fft.rfftn(torch.zeros((1, 3, 6, 7, 8), device=dev, dtype=torch.float32), dim=(-3, -2, -1))
            assert kern_mod.fused_spectral_helmholtz_inplace_3d(
                m_fft, (6, 7, 8), (1.0, 1.0, 1.0), mode=0, p0=1.0, p1=1.0
            ) is False
    finally:
        kern_mod._MSL_LIBRARY_CACHE.clear()
        kern_mod._MSL_LIBRARY_CACHE.update(saved_cache)
        kern_mod._MPS_SHADER_FAILED = saved_failed
        kern_mod._MPS_SHADER_WARNED = saved_warned


def test_cuda_anderson_missing_fn_solve_returns_none_cleanly():
    """If CUDA NVRTC fails to compile anderson_reduce_and_solve_m5 when solve_spd_fn is None, return None."""
    r0 = torch.randn((1, 64), dtype=torch.float32)
    r1 = torch.randn((1, 64), dtype=torch.float32)
    g0 = torch.randn((1, 64), dtype=torch.float32)
    g1 = torch.randn((1, 64), dtype=torch.float32)

    def _fake_cuda_kernel(key, src, kname, dev):
        if kname == "anderson_reduce_and_solve_m5":
            return None
        return lambda **kwargs: None

    with (
        mock.patch.object(kern_mod, "has_mps_shader_backend", return_value=False),
        mock.patch.object(kern_mod, "has_cuda_nvrtc_backend", return_value=True),
        mock.patch.object(kern_mod, "_get_cuda_kernel", side_effect=_fake_cuda_kernel),
    ):
        res = kern_mod.fused_anderson_step_m5(
            r_newest=r1,
            g_newest=g1,
            r_hist=[r0, r1],
            g_hist=[g0, g1],
            eye_reg=None,
            solve_spd_fn=None,
        )
        assert res is None


def test_cuda_get_kernel_switches_device_context_on_multi_gpu():
    """_get_cuda_kernel must enter torch.cuda.device(dev_idx) before compiling on multi-GPU CUDA."""
    entered: list[int] = []
    saved_cache = dict(kern_mod._CUDA_KERNEL_CACHE)
    saved_failed = kern_mod._CUDA_NVRTC_FAILED
    saved_warned = kern_mod._CUDA_NVRTC_WARNED

    @contextmanager
    def _fake_cuda_device(idx: int):
        entered.append(int(idx))
        yield

    sentinel = object()
    try:
        kern_mod._CUDA_KERNEL_CACHE.clear()
        kern_mod._CUDA_NVRTC_FAILED = False
        kern_mod._CUDA_NVRTC_WARNED = False

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=True),
            mock.patch.object(torch.cuda, "device", side_effect=_fake_cuda_device),
            mock.patch.object(torch.cuda, "_compile_kernel", return_value=sentinel, create=True),
        ):
            fn = kern_mod._get_cuda_kernel(
                "unit_ctx_key", "extern \"C\" __global__ void k(){}", "k", torch.device("cuda:1")
            )
            assert fn is sentinel
            assert entered == [1]
            assert ("unit_ctx_key:1", "k") in kern_mod._CUDA_KERNEL_CACHE
    finally:
        kern_mod._CUDA_KERNEL_CACHE.clear()
        kern_mod._CUDA_KERNEL_CACHE.update(saved_cache)
        kern_mod._CUDA_NVRTC_FAILED = saved_failed
        kern_mod._CUDA_NVRTC_WARNED = saved_warned


def test_inverse_anderson_and_fp_fallback_with_none_ones_b_and_rim_zeroing():
    """Mid-loop GPU fallback in both anderson and fixed_point must not crash and must preserve rim zeroing."""
    torch.manual_seed(42)
    W = torch.randn((1, 8, 9, 10, 3), dtype=torch.float32) * 0.04
    W[:, 0] = W[:, -1] = W[:, :, 0] = W[:, :, -1] = W[:, :, :, 0] = W[:, :, :, -1] = 0.0

    # Reference pure PyTorch solutions (CPU without AOT)
    with mock.patch("syntx._aot.get_aot_ext", return_value=None):
        ref_aa = inv_mod.update_inverse_field_nd_anderson(
            W, steps=6, m=3, stationary_boundary=True, check_interval=1
        )
        ref_fp = inv_mod.update_inverse_field_nd(
            W, steps=6, stationary_boundary=True, check_interval=1
        )

    # Simulate GPU kernel backend enabled initially, then fused kernels returning None mid-loop
    with (
        mock.patch("syntx._aot.get_aot_ext", return_value=None),
        mock.patch.object(kern_mod, "has_gpu_kernel_backend", return_value=True),
        mock.patch.object(kern_mod, "fused_inverse_residual_3d", return_value=None),
        mock.patch.object(kern_mod, "fused_inverse_fp_step_3d", return_value=None),
        mock.patch.object(kern_mod, "fused_anderson_step_m5", return_value=None),
    ):
        got_aa = inv_mod.update_inverse_field_nd_anderson(
            W, steps=6, m=3, stationary_boundary=True, check_interval=1
        )
        got_fp = inv_mod.update_inverse_field_nd(
            W, steps=6, stationary_boundary=True, check_interval=1
        )

    assert torch.allclose(got_aa, ref_aa, atol=1e-6)
    assert torch.allclose(got_fp, ref_fp, atol=1e-6)
    for out in (got_aa, got_fp):
        assert out[:, 0].abs().max().item() == 0.0
        assert out[:, -1].abs().max().item() == 0.0
        assert out[:, :, 0].abs().max().item() == 0.0
        assert out[:, :, -1].abs().max().item() == 0.0
        assert out[:, :, :, 0].abs().max().item() == 0.0
        assert out[:, :, :, -1].abs().max().item() == 0.0

    # Also test live MPS with smoothing_sigma > 0 and stationary_boundary=True (previously skipped rim zeroing)
    if torch.backends.mps.is_available():
        W_mps = W.to("mps")
        for fn in (inv_mod.update_inverse_field_nd_anderson, inv_mod.update_inverse_field_nd):
            out_s = fn(W_mps, steps=4, smoothing_sigma=1.0, stationary_boundary=True)
            assert out_s[:, 0].abs().max().item() == 0.0
            assert out_s[:, -1].abs().max().item() == 0.0
            assert out_s[:, :, 0].abs().max().item() == 0.0
            assert out_s[:, :, -1].abs().max().item() == 0.0
            assert out_s[:, :, :, 0].abs().max().item() == 0.0
            assert out_s[:, :, :, -1].abs().max().item() == 0.0


def test_fused_separable_gaussian_3d_out_scratch_reuse_and_aliasing():
    """out/scratch ping-pong reuse and in-place odd-pass aliasing must be bit-identical on MPS."""
    if not torch.backends.mps.is_available():
        pytest.skip("MPS not available")

    dev = torch.device("mps")
    torch.manual_seed(7)
    kz = torch.tensor([0.2, 0.5, 0.3], device=dev, dtype=torch.float32)  # asymmetric odd tap
    ky = torch.tensor([0.1, 0.2, 0.4, 0.2, 0.1], device=dev, dtype=torch.float32)
    kx = torch.tensor([0.25, 0.5, 0.25], device=dev, dtype=torch.float32)

    for channels_last in (True, False):
        shape = (2, 10, 12, 14, 3) if channels_last else (2, 3, 10, 12, 14)
        src = torch.randn(shape, device=dev, dtype=torch.float32)
        for ks in ([kz, None, None], [kz, ky, None], [kz, ky, kx]):
            for mode in ("zeros", "replicate"):
                ref = kern_mod.fused_separable_gaussian_3d(src, ks, channels_last=channels_last, mode=mode)
                assert ref is not None
                out_buf = torch.empty_like(src)
                scr_buf = torch.empty_like(src)
                got = kern_mod.fused_separable_gaussian_3d(
                    src, ks, channels_last=channels_last, mode=mode, out=out_buf, scratch=scr_buf
                )
                assert got is out_buf
                assert torch.equal(got, ref)

                # In-place out=src aliasing guard (critical for odd pass counts 1 and 3)
                alias_buf = src.clone()
                got_alias = kern_mod.fused_separable_gaussian_3d(
                    alias_buf, ks, channels_last=channels_last, mode=mode, out=alias_buf, scratch=scr_buf
                )
                assert got_alias is alias_buf
                assert torch.equal(got_alias, ref)


def test_separable_1d_filter_and_fast_gaussian_parity_cpu_and_mps():
    """separable_1d_filter & fast_separable_gaussian_filter match F.conv1d on CPU AOT and MPS."""
    torch.manual_seed(123)
    x_cpu = torch.randn((2, 3, 11, 13, 15), dtype=torch.float32)
    kz = torch.tensor([0.15, 0.55, 0.30], dtype=torch.float32)  # asymmetric
    ky = torch.tensor([0.1, 0.2, 0.4, 0.2, 0.1], dtype=torch.float32)
    kx = torch.tensor([2.5], dtype=torch.float32)  # 1-tap scale != 1.0

    for ks in ([kz, ky, kx], [None, ky, torch.tensor([1.0])], [None, None, None]):
        ref = _ref_separable_1d_conv(x_cpu, ks)
        got_cpu = smooth_mod.separable_1d_filter(x_cpu, ks)
        assert torch.allclose(got_cpu, ref, atol=1e-5, rtol=1e-5)

        if torch.backends.mps.is_available():
            dev = torch.device("mps")
            ks_mps = [None if k is None else k.to(dev) for k in ks]
            got_mps = smooth_mod.separable_1d_filter(x_cpu.to(dev), ks_mps)
            assert torch.allclose(got_mps.cpu(), ref, atol=1e-5, rtol=1e-5)

    # fast_separable_gaussian_filter CPU AOT vs pure conv1d fallback
    g_cl = torch.randn((1, 10, 12, 14, 3), dtype=torch.float32)
    with mock.patch("syntx._aot.get_aot_ext", return_value=None):
        ref_fg = smooth_mod.fast_separable_gaussian_filter(g_cl, 1.5)
    got_fg = smooth_mod.fast_separable_gaussian_filter(g_cl, 1.5)
    assert torch.allclose(got_fg, ref_fg, atol=1e-5, rtol=1e-5)


def test_cuda_gaussian_and_bspline_prefilter_skip_cpu_bounce_aot():
    """On NVIDIA CUDA, non-grad float32 separable_gaussian_filter & _bspline_prefilter must not call CPU-bouncing AOT."""
    from syntx import transforms as tx_mod

    class _FakeCudaTensor:
        """Minimal stand-in check via mocking device.type == 'cuda' on a real CPU tensor."""

    # 1. Verify separable_gaussian_filter routes CUDA float32 no-grad to fused_separable_gaussian_3d, not _c
    sentinel_out = torch.zeros((1, 6, 6, 6, 3), dtype=torch.float32)
    fake_aot = mock.MagicMock()
    x = torch.randn((1, 6, 6, 6, 3), dtype=torch.float32)
    fake_dev = mock.MagicMock()
    fake_dev.type = "cuda"

    with (
        mock.patch("syntx._aot.get_aot_ext", return_value=fake_aot),
        mock.patch.object(kern_mod, "has_gpu_kernel_backend", return_value=True),
        mock.patch.object(kern_mod, "fused_separable_gaussian_3d", return_value=sentinel_out) as mock_fused,
        mock.patch.object(smooth_mod, "get_cached_gaussian_kernel_1d", return_value=torch.tensor([[[0.25, 0.5, 0.25]]])),
    ):
        x_wrap = mock.MagicMock(wraps=x)
        x_wrap.device = fake_dev
        x_wrap.dtype = torch.float32
        x_wrap.shape = x.shape
        x_wrap.requires_grad = False
        out = smooth_mod.separable_gaussian_filter(x_wrap, 1.0, channels_last=True)
        assert out is sentinel_out
        fake_aot.separable_gaussian_3d_fwd.assert_not_called()
        mock_fused.assert_called_once()

    # 2. Verify _bspline_prefilter_and_pad_5d does not call _c.bspline_prefilter_3d_iir on CUDA
    t5 = torch.randn((1, 1, 6, 6, 6), dtype=torch.float32)
    t5_wrap = mock.MagicMock(wraps=t5)
    t5_wrap.device = fake_dev
    t5_wrap.dtype = torch.float32
    t5_wrap.shape = t5.shape
    with (
        mock.patch("syntx._aot.get_aot_ext", return_value=fake_aot),
        mock.patch.object(tx_mod, "_bspline_prefilter_1d_matrix", side_effect=lambda n, d, dt: torch.eye(n, dtype=dt)),
        mock.patch.object(tx_mod, "_pad_mirror_2_3d", side_effect=lambda c: c),
        mock.patch.object(torch, "matmul", side_effect=lambda a, b: t5),
    ):
        tx_mod._bspline_prefilter_and_pad_5d(t5_wrap)
        fake_aot.bspline_prefilter_3d_iir.assert_not_called()


def test_write_ants_images_fast_parent_dir_concurrency_and_cleanup(tmp_path: Path, monkeypatch):
    """_write_ants_images_fast creates missing parent dirs, avoids thread collisions, and cleans up on error."""
    from syntx.transforms import _write_ants_images_fast as write_ants_images_fast

    arr = np.arange(40 * 40 * 44, dtype=np.float32).reshape(40, 40, 44)  # >= 65_536 voxels
    img = ants.from_numpy(arr)

    # 1. Missing nested parent directory + concurrent threads writing same directory
    def _write_idx(i: int) -> Path:
        p = tmp_path / "nested" / "sub" / f"vol_{i}.nii.gz"
        write_ants_images_fast([(img, str(p))], compresslevel=1)
        return p

    with ThreadPoolExecutor(max_workers=4) as ex:
        paths = list(ex.map(_write_idx, range(4)))

    for p in paths:
        assert p.exists() and p.stat().st_size > 0
        rd = ants.image_read(str(p))
        assert np.array_equal(rd.numpy(), arr)
    leftovers = list((tmp_path / "nested" / "sub").glob("*.tmp_*"))
    assert leftovers == []

    # 2. Failure mid-staging must remove already-written .tmp_*.nii files
    real_write = ants.image_write
    call_n = {"n": 0}
    seen_paths: list[str] = []

    def _flaky_write(im, path):
        call_n["n"] += 1
        seen_paths.append(str(path))
        if call_n["n"] == 2:
            raise OSError("disk full simulated")
        return real_write(im, path)

    err_dir = tmp_path / "err_case"
    monkeypatch.setattr(ants, "image_write", _flaky_write)
    with pytest.raises(OSError, match="disk full simulated"):
        write_ants_images_fast(
            [(img, str(err_dir / "a.nii.gz")), (img, str(err_dir / "b.nii.gz"))],
            compresslevel=1,
        )
    assert len(seen_paths) == 2 and seen_paths[0].endswith(".nii")
    assert list(err_dir.glob("*.tmp_*")) == []


def test_kernel_and_smoothing_caches_thread_safe():
    """Concurrent accesses to kernel/smoothing constant caches must never raise."""
    dev = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")

    def _worker(tid: int) -> None:
        for i in range(40):
            _ = kern_mod._cached_int4(dev, tid, i, tid + i, 1)
            _ = kern_mod._cached_float4(dev, float(tid), float(i) * 0.25, 0.5, 1.0)
            _ = kern_mod._cached_zero_vec3(dev)
            _ = kern_mod._cached_eye3(dev)
            _ = kern_mod._get_gram_gather_idx(dev, (i % 5) + 1)
            _ = kern_mod._get_spectral_1d_vecs((8 + (i % 4), 8, 8), (1.0, 1.0, 1.0), dev)
            _ = smooth_mod.get_cached_gaussian_kernel_1d(0.5 + 0.1 * (i % 5), dev, torch.float32)

    with ThreadPoolExecutor(max_workers=8) as ex:
        list(ex.map(_worker, range(8)))
