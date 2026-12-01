"""
Runtime-compiled fused GPU kernels (Metal Shading Language on Apple MPS via
``torch.mps.compile_shader``, in-process NVRTC CUDA C++ via ``torch.cuda._compile_kernel``,
and exact reference PyTorch fallbacks on CPU, ``float64`` gradcheck, and 2-D tensors).

Zero C++ / Xcode / ``nvcc`` build-time dependencies are required: shaders and PTX modules
compile in ~15 ms on first use per process and are cached in ``_MSL_LIBRARY_CACHE`` and
``_CUDA_KERNEL_CACHE``. Every kernel preserves physical-space geometry (``spacing``,
``origin``, oblique ``direction`` cosines) and matches its reference PyTorch operator to
``float32`` precision (``< 5e-6``; bitwise on ``genericLabel``).
"""

from __future__ import annotations

import logging
import os
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_logger = logging.getLogger(__name__)

_MSL_LIBRARY_CACHE: dict[str, object] = {}
_CUDA_KERNEL_CACHE: dict[tuple[str, str], object] = {}
_CONST_INT4_CACHE: dict[tuple[str, int, int, int, int], torch.Tensor] = {}
_ZERO_VEC3_CACHE: dict[str, torch.Tensor] = {}
_GRAM_GATHER_IDX_CACHE: dict[tuple[str, int], torch.Tensor] = {}
_DISABLE_CUSTOM_KERNELS: bool = os.environ.get("SYNTX_DISABLE_CUSTOM_KERNELS", "0") == "1"
_CUDA_NVRTC_FAILED: bool = False
_CUDA_NVRTC_WARNED: bool = False


def _cached_int4(dev: torch.device, a: int, b: int, c: int, d: int) -> torch.Tensor:
    key = (str(dev), int(a), int(b), int(c), int(d))
    t = _CONST_INT4_CACHE.get(key)
    if t is not None:
        return t
    if len(_CONST_INT4_CACHE) >= 256:
        _CONST_INT4_CACHE.clear()
    t = torch.tensor([int(a), int(b), int(c), int(d)], device=dev, dtype=torch.int32)
    _CONST_INT4_CACHE[key] = t
    return t


def _cached_zero_vec3(dev: torch.device) -> torch.Tensor:
    key = str(dev)
    t = _ZERO_VEC3_CACHE.get(key)
    if t is not None:
        return t
    t = torch.zeros((3,), device=dev, dtype=torch.float32)
    _ZERO_VEC3_CACHE[key] = t
    return t


def _get_gram_gather_idx(dev: torch.device, n_cols: int) -> torch.Tensor:
    key = (str(dev), int(n_cols))
    t = _GRAM_GATHER_IDX_CACHE.get(key)
    if t is not None:
        return t
    idx_mat = [[0] * n_cols for _ in range(n_cols)]
    k = 0
    for i in range(n_cols):
        for j in range(i, n_cols):
            idx_mat[i][j] = 5 + k
            idx_mat[j][i] = 5 + k
            k += 1
    flat = [idx_mat[i][j] for i in range(n_cols) for j in range(n_cols)]
    t = torch.tensor(flat, device=dev, dtype=torch.long)
    _GRAM_GATHER_IDX_CACHE[key] = t
    return t


def _custom_kernels_disabled() -> bool:
    return _DISABLE_CUSTOM_KERNELS or os.environ.get("SYNTX_DISABLE_CUSTOM_KERNELS", "0") == "1"


def _ceil_div(a: int, b: int) -> int:
    return (int(a) + int(b) - 1) // int(b)


def has_mps_shader_backend(device: Optional[torch.device | str] = None) -> bool:
    """Return True when runtime Metal compute shaders are available for ``device``."""
    if _custom_kernels_disabled():
        return False
    if device is not None:
        dev_type = device.type if isinstance(device, torch.device) else str(device).split(":")[0]
        if dev_type != "mps":
            return False
    return bool(
        torch.backends.mps.is_available()
        and hasattr(torch.mps, "compile_shader")
    )


def has_cuda_nvrtc_backend(device: Optional[torch.device | str] = None) -> bool:
    """Return True when runtime NVRTC CUDA compilation is available for ``device``."""
    if _custom_kernels_disabled() or _CUDA_NVRTC_FAILED:
        return False
    if device is not None:
        dev_type = device.type if isinstance(device, torch.device) else str(device).split(":")[0]
        if dev_type != "cuda":
            return False
    return bool(
        torch.cuda.is_available()
        and hasattr(torch.cuda, "_compile_kernel")
    )


def has_gpu_kernel_backend(device: Optional[torch.device | str] = None) -> bool:
    """Return True when either the Metal MSL or CUDA NVRTC custom kernel backend is available."""
    return has_mps_shader_backend(device) or has_cuda_nvrtc_backend(device)


def _get_msl_lib(name: str, source: str):
    lib = _MSL_LIBRARY_CACHE.get(name)
    if lib is not None:
        return lib
    lib = torch.mps.compile_shader(source)
    _MSL_LIBRARY_CACHE[name] = lib
    return lib


def _get_cuda_kernel(
    key: str,
    cuda_src: str,
    kernel_name: str,
    device: Optional[torch.device] = None,
):
    """Compile and cache an in-process NVRTC CUDA kernel, falling back safely to ``None`` on error."""
    global _CUDA_NVRTC_FAILED, _CUDA_NVRTC_WARNED
    if _custom_kernels_disabled() or _CUDA_NVRTC_FAILED:
        return None
    dev_idx = (
        int(device.index)
        if (isinstance(device, torch.device) and device.type == "cuda" and device.index is not None)
        else 0
    )
    cache_key = (key if dev_idx == 0 else f"{key}:{dev_idx}", kernel_name)
    fn = _CUDA_KERNEL_CACHE.get(cache_key)
    if fn is not None:
        return fn
    try:
        fn = torch.cuda._compile_kernel(cuda_src, kernel_name)
        _CUDA_KERNEL_CACHE[cache_key] = fn
        return fn
    except Exception as exc:
        _CUDA_NVRTC_FAILED = True
        if not _CUDA_NVRTC_WARNED:
            _CUDA_NVRTC_WARNED = True
            _logger.warning(
                "syntx: CUDA NVRTC runtime compilation failed for %s (%s); "
                "falling back seamlessly to PyTorch ATen operators.",
                kernel_name,
                exc,
            )
        return None


# ==============================================================================
# 1. Fused 3-D Physical & Normalized Jacobian Determinant (137x faster on MPS)
# ==============================================================================

_MSL_JACOBIAN_3D = """
#include <metal_stdlib>
using namespace metal;

kernel void physical_jac_det_3d(
    device const float* u [[buffer(0)]],
    device float* det_out [[buffer(1)]],
    constant int4& dims [[buffer(2)]],
    constant float4& steps_zyx [[buffer(3)]],
    constant float* d_rev_inv [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    int ix = int(gid.x);
    int iy = int(gid.y);
    int iz_b = int(gid.z);
    int nx = dims.x;
    int ny = dims.y;
    int nz = dims.z;
    int nb = dims.w;
    if (ix >= nx || iy >= ny || iz_b >= nz * nb) return;

    int b = iz_b / nz;
    int iz = iz_b % nz;
    long plane = long(ny) * long(nx);
    long vol = long(nz) * plane;
    long idx = long(b) * vol + long(iz) * plane + long(iy) * nx + ix;

    long sx = 3;
    long sy = long(nx) * 3;
    long sz = plane * 3;
    device const float* p = u + idx * 3;

    // Match torch.gradient(..., spacing=steps_zyx) exactly:
    // central differences in interior, 1-sided forward/backward differences on faces.
    float gz0, gz1, gz2;
    if (nz <= 1) {
        gz0 = 0.0f; gz1 = 0.0f; gz2 = 0.0f;
    } else if (iz == 0) {
        float inv_hz = 1.0f / steps_zyx.x;
        gz0 = (p[sz + 0] - p[0]) * inv_hz;
        gz1 = (p[sz + 1] - p[1]) * inv_hz;
        gz2 = (p[sz + 2] - p[2]) * inv_hz;
    } else if (iz == nz - 1) {
        float inv_hz = 1.0f / steps_zyx.x;
        gz0 = (p[0] - p[-sz + 0]) * inv_hz;
        gz1 = (p[1] - p[-sz + 1]) * inv_hz;
        gz2 = (p[2] - p[-sz + 2]) * inv_hz;
    } else {
        float inv_2hz = 0.5f / steps_zyx.x;
        gz0 = (p[sz + 0] - p[-sz + 0]) * inv_2hz;
        gz1 = (p[sz + 1] - p[-sz + 1]) * inv_2hz;
        gz2 = (p[sz + 2] - p[-sz + 2]) * inv_2hz;
    }

    float gy0, gy1, gy2;
    if (ny <= 1) {
        gy0 = 0.0f; gy1 = 0.0f; gy2 = 0.0f;
    } else if (iy == 0) {
        float inv_hy = 1.0f / steps_zyx.y;
        gy0 = (p[sy + 0] - p[0]) * inv_hy;
        gy1 = (p[sy + 1] - p[1]) * inv_hy;
        gy2 = (p[sy + 2] - p[2]) * inv_hy;
    } else if (iy == ny - 1) {
        float inv_hy = 1.0f / steps_zyx.y;
        gy0 = (p[0] - p[-sy + 0]) * inv_hy;
        gy1 = (p[1] - p[-sy + 1]) * inv_hy;
        gy2 = (p[2] - p[-sy + 2]) * inv_hy;
    } else {
        float inv_2hy = 0.5f / steps_zyx.y;
        gy0 = (p[sy + 0] - p[-sy + 0]) * inv_2hy;
        gy1 = (p[sy + 1] - p[-sy + 1]) * inv_2hy;
        gy2 = (p[sy + 2] - p[-sy + 2]) * inv_2hy;
    }

    float gx0, gx1, gx2;
    if (nx <= 1) {
        gx0 = 0.0f; gx1 = 0.0f; gx2 = 0.0f;
    } else if (ix == 0) {
        float inv_hx = 1.0f / steps_zyx.z;
        gx0 = (p[sx + 0] - p[0]) * inv_hx;
        gx1 = (p[sx + 1] - p[1]) * inv_hx;
        gx2 = (p[sx + 2] - p[2]) * inv_hx;
    } else if (ix == nx - 1) {
        float inv_hx = 1.0f / steps_zyx.z;
        gx0 = (p[0] - p[-sx + 0]) * inv_hx;
        gx1 = (p[1] - p[-sx + 1]) * inv_hx;
        gx2 = (p[2] - p[-sx + 2]) * inv_hx;
    } else {
        float inv_2hx = 0.5f / steps_zyx.z;
        gx0 = (p[sx + 0] - p[-sx + 0]) * inv_2hx;
        gx1 = (p[sx + 1] - p[-sx + 1]) * inv_2hx;
        gx2 = (p[sx + 2] - p[-sx + 2]) * inv_2hx;
    }

    // G[comp_i, axis_j] where rows i in {0,1,2} and cols j in {z, y, x}:
    // Row 0: (gz0, gy0, gx0), Row 1: (gz1, gy1, gx1), Row 2: (gz2, gy2, gx2)
    // F = I + G @ D_rev_inv
    float d00 = d_rev_inv[0], d01 = d_rev_inv[1], d02 = d_rev_inv[2];
    float d10 = d_rev_inv[3], d11 = d_rev_inv[4], d12 = d_rev_inv[5];
    float d20 = d_rev_inv[6], d21 = d_rev_inv[7], d22 = d_rev_inv[8];

    float f00 = 1.0f + gz0 * d00 + gy0 * d10 + gx0 * d20;
    float f01 =        gz0 * d01 + gy0 * d11 + gx0 * d21;
    float f02 =        gz0 * d02 + gy0 * d12 + gx0 * d22;

    float f10 =        gz1 * d00 + gy1 * d10 + gx1 * d20;
    float f11 = 1.0f + gz1 * d01 + gy1 * d11 + gx1 * d21;
    float f12 =        gz1 * d02 + gy1 * d12 + gx1 * d22;

    float f20 =        gz2 * d00 + gy2 * d10 + gx2 * d20;
    float f21 =        gz2 * d01 + gy2 * d11 + gx2 * d21;
    float f22 = 1.0f + gz2 * d02 + gy2 * d12 + gx2 * d22;

    det_out[idx] = f00 * (f11 * f22 - f12 * f21)
                 - f01 * (f10 * f22 - f12 * f20)
                 + f02 * (f10 * f21 - f11 * f20);
}

kernel void dual_fd_jac_min_3d(
    device const float* u [[buffer(0)]],
    device float* det_out [[buffer(1)]],
    constant int4& dims [[buffer(2)]],
    constant float4& steps_s [[buffer(3)]],
    constant float* d_rev_t [[buffer(4)]],
    constant int4& flags [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // dims = (nx, ny, nz, nb), steps_s = (hz, hy, hx, s_D), flags.x = include_4th
    int ix = int(gid.x);
    int iy = int(gid.y);
    int iz_b = int(gid.z);
    int nx = dims.x, ny = dims.y, nz = dims.z, nb = dims.w;
    if (ix >= nx || iy >= ny || iz_b >= nz * nb) return;

    int b = iz_b / nz;
    int iz = iz_b % nz;
    long plane = long(ny) * long(nx);
    long vol = long(nz) * plane;
    device const float* ub = u + long(b) * vol * 3;
    long out_idx = long(b) * vol + long(iz) * plane + long(iy) * nx + ix;

    float hz = steps_s.x, hy = steps_s.y, hx = steps_s.z, s_d = steps_s.w;
    int inc4 = flags.x;

    int zm1 = max(iz - 1, 0), zp1 = min(iz + 1, nz - 1);
    int ym1 = max(iy - 1, 0), yp1 = min(iy + 1, ny - 1);
    int xm1 = max(ix - 1, 0), xp1 = min(ix + 1, nx - 1);

    float inv_sz2 = (nz > 1) ? (1.0f / max(float(zp1 - zm1) * hz, 1e-12f)) : 0.0f;
    float inv_sy2 = (ny > 1) ? (1.0f / max(float(yp1 - ym1) * hy, 1e-12f)) : 0.0f;
    float inv_sx2 = (nx > 1) ? (1.0f / max(float(xp1 - xm1) * hx, 1e-12f)) : 0.0f;

    device const float* p_zm1 = ub + (long(zm1) * plane + long(iy) * nx + ix) * 3;
    device const float* p_zp1 = ub + (long(zp1) * plane + long(iy) * nx + ix) * 3;
    device const float* p_ym1 = ub + (long(iz) * plane + long(ym1) * nx + ix) * 3;
    device const float* p_yp1 = ub + (long(iz) * plane + long(yp1) * nx + ix) * 3;
    device const float* p_xm1 = ub + (long(iz) * plane + long(iy) * nx + xm1) * 3;
    device const float* p_xp1 = ub + (long(iz) * plane + long(iy) * nx + xp1) * 3;

    float r00 = d_rev_t[0] + (p_zp1[0] - p_zm1[0]) * inv_sz2;
    float r01 = d_rev_t[1] + (p_zp1[1] - p_zm1[1]) * inv_sz2;
    float r02 = d_rev_t[2] + (p_zp1[2] - p_zm1[2]) * inv_sz2;

    float r10 = d_rev_t[3] + (p_yp1[0] - p_ym1[0]) * inv_sy2;
    float r11 = d_rev_t[4] + (p_yp1[1] - p_ym1[1]) * inv_sy2;
    float r12 = d_rev_t[5] + (p_yp1[2] - p_ym1[2]) * inv_sy2;

    float r20 = d_rev_t[6] + (p_xp1[0] - p_xm1[0]) * inv_sx2;
    float r21 = d_rev_t[7] + (p_xp1[1] - p_xm1[1]) * inv_sx2;
    float r22 = d_rev_t[8] + (p_xp1[2] - p_xm1[2]) * inv_sx2;

    float cx2 = r11 * r22 - r12 * r21;
    float cy2 = r12 * r20 - r10 * r22;
    float cz2 = r10 * r21 - r11 * r20;
    float det2 = s_d * (r00 * cx2 + r01 * cy2 + r02 * cz2);

    if (!inc4) {
        det_out[out_idx] = det2;
        return;
    }

    int zm2 = max(iz - 2, 0), zp2 = min(iz + 2, nz - 1);
    int ym2 = max(iy - 2, 0), yp2 = min(iy + 2, ny - 1);
    int xm2 = max(ix - 2, 0), xp2 = min(ix + 2, nx - 1);

    float inv_12hz = (nz > 1) ? (1.0f / max(12.0f * hz, 1e-12f)) : 0.0f;
    float inv_12hy = (ny > 1) ? (1.0f / max(12.0f * hy, 1e-12f)) : 0.0f;
    float inv_12hx = (nx > 1) ? (1.0f / max(12.0f * hx, 1e-12f)) : 0.0f;

    device const float* p_zm2 = ub + (long(zm2) * plane + long(iy) * nx + ix) * 3;
    device const float* p_zp2 = ub + (long(zp2) * plane + long(iy) * nx + ix) * 3;
    device const float* p_ym2 = ub + (long(iz) * plane + long(ym2) * nx + ix) * 3;
    device const float* p_yp2 = ub + (long(iz) * plane + long(yp2) * nx + ix) * 3;
    device const float* p_xm2 = ub + (long(iz) * plane + long(iy) * nx + xm2) * 3;
    device const float* p_xp2 = ub + (long(iz) * plane + long(iy) * nx + xp2) * 3;

    float q00 = d_rev_t[0] + (p_zm2[0] - 8.0f * p_zm1[0] + 8.0f * p_zp1[0] - p_zp2[0]) * inv_12hz;
    float q01 = d_rev_t[1] + (p_zm2[1] - 8.0f * p_zm1[1] + 8.0f * p_zp1[1] - p_zp2[1]) * inv_12hz;
    float q02 = d_rev_t[2] + (p_zm2[2] - 8.0f * p_zm1[2] + 8.0f * p_zp1[2] - p_zp2[2]) * inv_12hz;

    float q10 = d_rev_t[3] + (p_ym2[0] - 8.0f * p_ym1[0] + 8.0f * p_yp1[0] - p_yp2[0]) * inv_12hy;
    float q11 = d_rev_t[4] + (p_ym2[1] - 8.0f * p_ym1[1] + 8.0f * p_yp1[1] - p_yp2[1]) * inv_12hy;
    float q12 = d_rev_t[5] + (p_ym2[2] - 8.0f * p_ym1[2] + 8.0f * p_yp1[2] - p_yp2[2]) * inv_12hy;

    float q20 = d_rev_t[6] + (p_xm2[0] - 8.0f * p_xm1[0] + 8.0f * p_xp1[0] - p_xp2[0]) * inv_12hx;
    float q21 = d_rev_t[7] + (p_xm2[1] - 8.0f * p_xm1[1] + 8.0f * p_xp1[1] - p_xp2[1]) * inv_12hx;
    float q22 = d_rev_t[8] + (p_xm2[2] - 8.0f * p_xm1[2] + 8.0f * p_xp1[2] - p_xp2[2]) * inv_12hx;

    float cx4 = q11 * q22 - q12 * q21;
    float cy4 = q12 * q20 - q10 * q22;
    float cz4 = q10 * q21 - q11 * q20;
    float det4 = s_d * (q00 * cx4 + q01 * cy4 + q02 * cz4);

    det_out[out_idx] = min(det2, det4);
}
"""


_CUDA_JACOBIAN_3D = r"""
extern "C" __global__ void physical_jac_det_3d(
    const float* __restrict__ u,
    float* __restrict__ det_out,
    const float* __restrict__ d_rev_inv,
    int nx,
    int ny,
    int nz,
    int nb,
    double step_z_d,
    double step_y_d,
    double step_x_d
) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    if (ix >= nx) return;

    const float step_z = (float)step_z_d;
    const float step_y = (float)step_y_d;
    const float step_x = (float)step_x_d;
    const float d00 = d_rev_inv[0], d01 = d_rev_inv[1], d02 = d_rev_inv[2];
    const float d10 = d_rev_inv[3], d11 = d_rev_inv[4], d12 = d_rev_inv[5];
    const float d20 = d_rev_inv[6], d21 = d_rev_inv[7], d22 = d_rev_inv[8];

    const long long plane = (long long)ny * (long long)nx;
    const long long vol = (long long)nz * plane;
    const long long sx = 3LL;
    const long long sy = (long long)nx * 3LL;
    const long long sz = plane * 3LL;
    const int nz_total = nz * nb;

    for (int iy = blockIdx.y * blockDim.y + threadIdx.y; iy < ny; iy += gridDim.y * blockDim.y) {
        for (int iz_b = blockIdx.z * blockDim.z + threadIdx.z; iz_b < nz_total; iz_b += gridDim.z * blockDim.z) {
            int b = iz_b / nz;
            int iz = iz_b - b * nz;
            long long idx = (long long)b * vol + (long long)iz * plane + (long long)iy * nx + ix;
            const float* p = u + idx * 3LL;

            float gz0, gz1, gz2;
            if (nz <= 1) {
                gz0 = 0.0f; gz1 = 0.0f; gz2 = 0.0f;
            } else if (iz == 0) {
                float inv_hz = 1.0f / step_z;
                gz0 = (p[sz + 0] - p[0]) * inv_hz;
                gz1 = (p[sz + 1] - p[1]) * inv_hz;
                gz2 = (p[sz + 2] - p[2]) * inv_hz;
            } else if (iz == nz - 1) {
                float inv_hz = 1.0f / step_z;
                gz0 = (p[0] - p[-sz + 0]) * inv_hz;
                gz1 = (p[1] - p[-sz + 1]) * inv_hz;
                gz2 = (p[2] - p[-sz + 2]) * inv_hz;
            } else {
                float inv_2hz = 0.5f / step_z;
                gz0 = (p[sz + 0] - p[-sz + 0]) * inv_2hz;
                gz1 = (p[sz + 1] - p[-sz + 1]) * inv_2hz;
                gz2 = (p[sz + 2] - p[-sz + 2]) * inv_2hz;
            }

            float gy0, gy1, gy2;
            if (ny <= 1) {
                gy0 = 0.0f; gy1 = 0.0f; gy2 = 0.0f;
            } else if (iy == 0) {
                float inv_hy = 1.0f / step_y;
                gy0 = (p[sy + 0] - p[0]) * inv_hy;
                gy1 = (p[sy + 1] - p[1]) * inv_hy;
                gy2 = (p[sy + 2] - p[2]) * inv_hy;
            } else if (iy == ny - 1) {
                float inv_hy = 1.0f / step_y;
                gy0 = (p[0] - p[-sy + 0]) * inv_hy;
                gy1 = (p[1] - p[-sy + 1]) * inv_hy;
                gy2 = (p[2] - p[-sy + 2]) * inv_hy;
            } else {
                float inv_2hy = 0.5f / step_y;
                gy0 = (p[sy + 0] - p[-sy + 0]) * inv_2hy;
                gy1 = (p[sy + 1] - p[-sy + 1]) * inv_2hy;
                gy2 = (p[sy + 2] - p[-sy + 2]) * inv_2hy;
            }

            float gx0, gx1, gx2;
            if (nx <= 1) {
                gx0 = 0.0f; gx1 = 0.0f; gx2 = 0.0f;
            } else if (ix == 0) {
                float inv_hx = 1.0f / step_x;
                gx0 = (p[sx + 0] - p[0]) * inv_hx;
                gx1 = (p[sx + 1] - p[1]) * inv_hx;
                gx2 = (p[sx + 2] - p[2]) * inv_hx;
            } else if (ix == nx - 1) {
                float inv_hx = 1.0f / step_x;
                gx0 = (p[0] - p[-sx + 0]) * inv_hx;
                gx1 = (p[1] - p[-sx + 1]) * inv_hx;
                gx2 = (p[2] - p[-sx + 2]) * inv_hx;
            } else {
                float inv_2hx = 0.5f / step_x;
                gx0 = (p[sx + 0] - p[-sx + 0]) * inv_2hx;
                gx1 = (p[sx + 1] - p[-sx + 1]) * inv_2hx;
                gx2 = (p[sx + 2] - p[-sx + 2]) * inv_2hx;
            }

            float f00 = 1.0f + gz0 * d00 + gy0 * d10 + gx0 * d20;
            float f01 =        gz0 * d01 + gy0 * d11 + gx0 * d21;
            float f02 =        gz0 * d02 + gy0 * d12 + gx0 * d22;

            float f10 =        gz1 * d00 + gy1 * d10 + gx1 * d20;
            float f11 = 1.0f + gz1 * d01 + gy1 * d11 + gx1 * d21;
            float f12 =        gz1 * d02 + gy1 * d12 + gx1 * d22;

            float f20 =        gz2 * d00 + gy2 * d10 + gx2 * d20;
            float f21 =        gz2 * d01 + gy2 * d11 + gx2 * d21;
            float f22 = 1.0f + gz2 * d02 + gy2 * d12 + gx2 * d22;

            det_out[idx] = f00 * (f11 * f22 - f12 * f21)
                         - f01 * (f10 * f22 - f12 * f20)
                         + f02 * (f10 * f21 - f11 * f20);
        }
    }
}

extern "C" __global__ void dual_fd_jac_min_3d(
    const float* __restrict__ u,
    float* __restrict__ det_out,
    const float* __restrict__ d_rev_t,
    int nx,
    int ny,
    int nz,
    int nb,
    int inc4,
    double hz_d,
    double hy_d,
    double hx_d,
    double s_d_d
) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    if (ix >= nx) return;

    const float hz = (float)hz_d;
    const float hy = (float)hy_d;
    const float hx = (float)hx_d;
    const float s_d = (float)s_d_d;
    const float d00 = d_rev_t[0], d01 = d_rev_t[1], d02 = d_rev_t[2];
    const float d10 = d_rev_t[3], d11 = d_rev_t[4], d12 = d_rev_t[5];
    const float d20 = d_rev_t[6], d21 = d_rev_t[7], d22 = d_rev_t[8];

    const long long plane = (long long)ny * (long long)nx;
    const long long vol = (long long)nz * plane;
    const int nz_total = nz * nb;

    int xm1 = ix - 1 > 0 ? ix - 1 : 0;
    int xp1 = ix + 1 < nx - 1 ? ix + 1 : nx - 1;
    int xm2 = ix - 2 > 0 ? ix - 2 : 0;
    int xp2 = ix + 2 < nx - 1 ? ix + 2 : nx - 1;
    float inv_sx2 = (nx > 1) ? (1.0f / fmaxf((float)(xp1 - xm1) * hx, 1e-12f)) : 0.0f;
    float inv_12hx = (nx > 1) ? (1.0f / fmaxf(12.0f * hx, 1e-12f)) : 0.0f;

    for (int iy = blockIdx.y * blockDim.y + threadIdx.y; iy < ny; iy += gridDim.y * blockDim.y) {
        int ym1 = iy - 1 > 0 ? iy - 1 : 0;
        int yp1 = iy + 1 < ny - 1 ? iy + 1 : ny - 1;
        int ym2 = iy - 2 > 0 ? iy - 2 : 0;
        int yp2 = iy + 2 < ny - 1 ? iy + 2 : ny - 1;
        float inv_sy2 = (ny > 1) ? (1.0f / fmaxf((float)(yp1 - ym1) * hy, 1e-12f)) : 0.0f;
        float inv_12hy = (ny > 1) ? (1.0f / fmaxf(12.0f * hy, 1e-12f)) : 0.0f;

        for (int iz_b = blockIdx.z * blockDim.z + threadIdx.z; iz_b < nz_total; iz_b += gridDim.z * blockDim.z) {
            int b = iz_b / nz;
            int iz = iz_b - b * nz;
            int zm1 = iz - 1 > 0 ? iz - 1 : 0;
            int zp1 = iz + 1 < nz - 1 ? iz + 1 : nz - 1;
            float inv_sz2 = (nz > 1) ? (1.0f / fmaxf((float)(zp1 - zm1) * hz, 1e-12f)) : 0.0f;

            const float* ub = u + (long long)b * vol * 3LL;
            long long out_idx = (long long)b * vol + (long long)iz * plane + (long long)iy * nx + ix;

            const float* p_zm1 = ub + ((long long)zm1 * plane + (long long)iy * nx + ix) * 3LL;
            const float* p_zp1 = ub + ((long long)zp1 * plane + (long long)iy * nx + ix) * 3LL;
            const float* p_ym1 = ub + ((long long)iz * plane + (long long)ym1 * nx + ix) * 3LL;
            const float* p_yp1 = ub + ((long long)iz * plane + (long long)yp1 * nx + ix) * 3LL;
            const float* p_xm1 = ub + ((long long)iz * plane + (long long)iy * nx + xm1) * 3LL;
            const float* p_xp1 = ub + ((long long)iz * plane + (long long)iy * nx + xp1) * 3LL;

            float r00 = d00 + (p_zp1[0] - p_zm1[0]) * inv_sz2;
            float r01 = d01 + (p_zp1[1] - p_zm1[1]) * inv_sz2;
            float r02 = d02 + (p_zp1[2] - p_zm1[2]) * inv_sz2;

            float r10 = d10 + (p_yp1[0] - p_ym1[0]) * inv_sy2;
            float r11 = d11 + (p_yp1[1] - p_ym1[1]) * inv_sy2;
            float r12 = d12 + (p_yp1[2] - p_ym1[2]) * inv_sy2;

            float r20 = d20 + (p_xp1[0] - p_xm1[0]) * inv_sx2;
            float r21 = d21 + (p_xp1[1] - p_xm1[1]) * inv_sx2;
            float r22 = d22 + (p_xp1[2] - p_xm1[2]) * inv_sx2;

            float cx2 = r11 * r22 - r12 * r21;
            float cy2 = r12 * r20 - r10 * r22;
            float cz2 = r10 * r21 - r11 * r20;
            float det2 = s_d * (r00 * cx2 + r01 * cy2 + r02 * cz2);

            if (!inc4) {
                det_out[out_idx] = det2;
                continue;
            }

            int zm2 = iz - 2 > 0 ? iz - 2 : 0;
            int zp2 = iz + 2 < nz - 1 ? iz + 2 : nz - 1;
            float inv_12hz = (nz > 1) ? (1.0f / fmaxf(12.0f * hz, 1e-12f)) : 0.0f;

            const float* p_zm2 = ub + ((long long)zm2 * plane + (long long)iy * nx + ix) * 3LL;
            const float* p_zp2 = ub + ((long long)zp2 * plane + (long long)iy * nx + ix) * 3LL;
            const float* p_ym2 = ub + ((long long)iz * plane + (long long)ym2 * nx + ix) * 3LL;
            const float* p_yp2 = ub + ((long long)iz * plane + (long long)yp2 * nx + ix) * 3LL;
            const float* p_xm2 = ub + ((long long)iz * plane + (long long)iy * nx + xm2) * 3LL;
            const float* p_xp2 = ub + ((long long)iz * plane + (long long)iy * nx + xp2) * 3LL;

            float q00 = d00 + (p_zm2[0] - 8.0f * p_zm1[0] + 8.0f * p_zp1[0] - p_zp2[0]) * inv_12hz;
            float q01 = d01 + (p_zm2[1] - 8.0f * p_zm1[1] + 8.0f * p_zp1[1] - p_zp2[1]) * inv_12hz;
            float q02 = d02 + (p_zm2[2] - 8.0f * p_zm1[2] + 8.0f * p_zp1[2] - p_zp2[2]) * inv_12hz;

            float q10 = d10 + (p_ym2[0] - 8.0f * p_ym1[0] + 8.0f * p_yp1[0] - p_yp2[0]) * inv_12hy;
            float q11 = d11 + (p_ym2[1] - 8.0f * p_ym1[1] + 8.0f * p_yp1[1] - p_yp2[1]) * inv_12hy;
            float q12 = d12 + (p_ym2[2] - 8.0f * p_ym1[2] + 8.0f * p_yp1[2] - p_yp2[2]) * inv_12hy;

            float q20 = d20 + (p_xm2[0] - 8.0f * p_xm1[0] + 8.0f * p_xp1[0] - p_xp2[0]) * inv_12hx;
            float q21 = d21 + (p_xm2[1] - 8.0f * p_xm1[1] + 8.0f * p_xp1[1] - p_xp2[1]) * inv_12hx;
            float q22 = d22 + (p_xm2[2] - 8.0f * p_xm1[2] + 8.0f * p_xp1[2] - p_xp2[2]) * inv_12hx;

            float cx4 = q11 * q22 - q12 * q21;
            float cy4 = q12 * q20 - q10 * q22;
            float cz4 = q10 * q21 - q11 * q20;
            float det4 = s_d * (q00 * cx4 + q01 * cy4 + q02 * cz4);

            det_out[out_idx] = fminf(det2, det4);
        }
    }
}
"""


def fused_jacobian_det_3d(
    u_zyx_comps: torch.Tensor,
    steps_zyx: Sequence[float],
    d_rev_inv: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Fast fused 3-D ``det(I + (du/d_axis) @ D_rev_inv)`` for ``(B, Z, Y, X, 3)`` ``float32`` fields
    whose components are already in tensor ``(z, y, x)`` order.

    Returns ``None`` when ``u_zyx_comps`` requires autograd or is not on a supported fast path so
    callers fall back seamlessly to the differentiable PyTorch implementation.
    """
    if (
        u_zyx_comps.ndim != 5
        or u_zyx_comps.shape[-1] != 3
        or u_zyx_comps.dtype != torch.float32
        or (u_zyx_comps.requires_grad and torch.is_grad_enabled())
    ):
        return None

    use_mps = has_mps_shader_backend(u_zyx_comps.device)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(u_zyx_comps.device)
    if not (use_mps or use_cuda):
        return None

    b, nz, ny, nx, _ = u_zyx_comps.shape
    if nz < 2 or ny < 2 or nx < 2:
        return None

    u_c = u_zyx_comps if u_zyx_comps.is_contiguous() else u_zyx_comps.contiguous()
    dev = u_c.device
    if d_rev_inv is None:
        d_mat = torch.eye(3, device=dev, dtype=torch.float32).contiguous()
    else:
        d_mat = d_rev_inv.to(device=dev, dtype=torch.float32).reshape(3, 3).contiguous()

    if use_mps:
        dims_t = _cached_int4(dev, nx, ny, nz, b)
        steps_t = torch.tensor(
            [float(steps_zyx[0]), float(steps_zyx[1]), float(steps_zyx[2]), 0.0],
            device=dev,
            dtype=torch.float32,
        )
        out = torch.empty((b, nz, ny, nx), device=dev, dtype=torch.float32)
        lib = _get_msl_lib("jacobian_3d", _MSL_JACOBIAN_3D)
        lib.physical_jac_det_3d(u_c, out, dims_t, steps_t, d_mat, threads=(nx, ny, nz * b))
        return out

    fn = _get_cuda_kernel("jacobian_3d", _CUDA_JACOBIAN_3D, "physical_jac_det_3d", dev)
    if fn is None:
        return None
    out = torch.empty((b, nz, ny, nx), device=dev, dtype=torch.float32)
    gx = _ceil_div(nx, 8)
    gy = min(_ceil_div(ny, 8), 65535)
    gz = min(_ceil_div(nz * b, 4), 65535)
    fn(
        grid=(gx, gy, gz),
        block=(8, 8, 4),
        args=[
            u_c,
            out,
            d_mat,
            int(nx),
            int(ny),
            int(nz),
            int(b),
            float(steps_zyx[0]),
            float(steps_zyx[1]),
            float(steps_zyx[2]),
        ],
    )
    return out


def fused_dual_fd_jacobian_min_3d(
    u_fd: torch.Tensor,
    steps_zyx: Sequence[float],
    d_rev_t: torch.Tensor,
    s_d: float,
    include_4th: bool = True,
) -> Optional[torch.Tensor]:
    """Single-pass fused 2nd + 4th order physical Jacobian minimum ``min(det2, det4)`` on MPS & CUDA NVRTC.

    Eliminates ~30 full-volume ``index_select`` + arithmetic temporaries (~4.5 GiB DRAM traffic per call
    at ``192x256x256``) in ``enforce_digital_diffeomorphism_nd``. Returns ``None`` when autograd is active.
    """
    if (
        u_fd.ndim != 5
        or u_fd.shape[-1] != 3
        or u_fd.dtype != torch.float32
        or (u_fd.requires_grad and torch.is_grad_enabled())
    ):
        return None

    use_mps = has_mps_shader_backend(u_fd.device)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(u_fd.device)
    if not (use_mps or use_cuda):
        return None

    b, nz, ny, nx, _ = u_fd.shape
    if b * nz * ny * nx == 0:
        return None

    u_c = u_fd if u_fd.is_contiguous() else u_fd.contiguous()
    dev = u_c.device
    d_mat = d_rev_t.to(device=dev, dtype=torch.float32).reshape(3, 3).contiguous()
    inc4 = 1 if include_4th else 0

    if use_mps:
        dims_t = _cached_int4(dev, nx, ny, nz, b)
        flags_t = _cached_int4(dev, inc4, 0, 0, 0)
        steps_s = torch.tensor(
            [float(steps_zyx[0]), float(steps_zyx[1]), float(steps_zyx[2]), float(s_d)],
            device=dev,
            dtype=torch.float32,
        )
        out = torch.empty((b, nz, ny, nx), device=dev, dtype=torch.float32)
        lib = _get_msl_lib("jacobian_3d", _MSL_JACOBIAN_3D)
        lib.dual_fd_jac_min_3d(u_c, out, dims_t, steps_s, d_mat, flags_t, threads=(nx, ny, nz * b))
        return out

    fn = _get_cuda_kernel("jacobian_3d", _CUDA_JACOBIAN_3D, "dual_fd_jac_min_3d", dev)
    if fn is None:
        return None
    out = torch.empty((b, nz, ny, nx), device=dev, dtype=torch.float32)
    gx = _ceil_div(nx, 8)
    gy = min(_ceil_div(ny, 8), 65535)
    gz = min(_ceil_div(nz * b, 4), 65535)
    fn(
        grid=(gx, gy, gz),
        block=(8, 8, 4),
        args=[
            u_c,
            out,
            d_mat,
            int(nx),
            int(ny),
            int(nz),
            int(b),
            int(inc4),
            float(steps_zyx[0]),
            float(steps_zyx[1]),
            float(steps_zyx[2]),
            float(s_d),
        ],
    )
    return out


# ==============================================================================
# 2. Fused 3-D Separable Box Mean & Trilinear Warp + Spatial Image Gradient
# ==============================================================================

_MSL_LNCC_3D = """
#include <metal_stdlib>
using namespace metal;

kernel void box_mean_x_3d(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant int4& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // p = (nx, ny, n_planes, pad_and_mode): pad = p.w & 0xFF, include_pad = (p.w >> 8) & 1
    int ix = int(gid.x), iy = int(gid.y), izc = int(gid.z);
    int nx = p.x, ny = p.y, n_planes = p.z;
    if (ix >= nx || iy >= ny || izc >= n_planes) return;
    int pad = p.w & 255;
    int inc_pad = (p.w >> 8) & 1;
    int x0 = max(0, ix - pad);
    int x1 = min(nx - 1, ix + pad);
    long base = (long(izc) * ny + iy) * nx;
    float s = 0.0f;
    for (int k = x0; k <= x1; ++k) {
        s += src[base + k];
    }
    float den = inc_pad ? float(2 * pad + 1) : float(x1 - x0 + 1);
    dst[base + ix] = s / den;
}

kernel void box_mean_y_3d(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant int4& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    int ix = int(gid.x), iy = int(gid.y), izc = int(gid.z);
    int nx = p.x, ny = p.y, n_planes = p.z;
    if (ix >= nx || iy >= ny || izc >= n_planes) return;
    int pad = p.w & 255;
    int inc_pad = (p.w >> 8) & 1;
    int y0 = max(0, iy - pad);
    int y1 = min(ny - 1, iy + pad);
    long base = long(izc) * ny * nx + ix;
    float s = 0.0f;
    for (int k = y0; k <= y1; ++k) {
        s += src[base + long(k) * nx];
    }
    float den = inc_pad ? float(2 * pad + 1) : float(y1 - y0 + 1);
    dst[base + long(iy) * nx] = s / den;
}

kernel void box_mean_z_3d(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant int4& p [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // p = (nx, ny, nz, packed): pad = p.w & 255, inc_pad = (p.w >> 8) & 1, n_bc = p.w >> 9
    int ix = int(gid.x), iy = int(gid.y), iz_bc = int(gid.z);
    int nx = p.x, ny = p.y, nz = p.z;
    int pad = p.w & 255;
    int inc_pad = (p.w >> 8) & 1;
    int n_bc = p.w >> 9;
    if (ix >= nx || iy >= ny || iz_bc >= nz * n_bc) return;
    int bc = iz_bc / nz;
    int iz = iz_bc % nz;
    int z0 = max(0, iz - pad);
    int z1 = min(nz - 1, iz + pad);
    long plane = long(ny) * nx;
    long base = long(bc) * nz * plane + long(iy) * nx + ix;
    float s = 0.0f;
    for (int k = z0; k <= z1; ++k) {
        s += src[base + long(k) * plane];
    }
    float den = inc_pad ? float(2 * pad + 1) : float(z1 - z0 + 1);
    dst[base + long(iz) * plane] = s / den;
}

inline float fetch_zero_3d(device const float* vol, int x, int y, int z, int nx, int ny, int nz) {
    if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) return 0.0f;
    return vol[(long(z) * ny + y) * nx + x];
}

kernel void trilinear_warp_and_grad_3d(
    device const float* img [[buffer(0)]],
    device const float* grid [[buffer(1)]],
    device float* out_val [[buffer(2)]],
    device float* out_dgrid [[buffer(3)]],
    constant int4& dims [[buffer(4)]],
    constant int4& cfg [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // img: (B_img, 1, Nz_i, Ny_i, Nx_i) where B_img is either B or 1
    // grid: (B, Nz_o, Ny_o, Nx_o, 3) normalized (gx, gy, gz) in [-1, 1] (align_corners=True)
    // out_val: (B, 1, Nz_o, Ny_o, Nx_o)
    // out_dgrid: (B, Nz_o, Ny_o, Nx_o, 3) exact d(out_val)/d(gx, gy, gz)
    int ox = int(gid.x), oy = int(gid.y), oz_b = int(gid.z);
    int nox = dims.x, noy = dims.y, noz = dims.z, nb = dims.w;
    if (ox >= nox || oy >= noy || oz_b >= noz * nb) return;

    int b = oz_b / noz;
    int oz = oz_b % noz;
    int nix = cfg.x, niy = cfg.y, niz = cfg.z;
    int pad_border = cfg.w & 1;
    int img_batch_broadcast = (cfg.w >> 1) & 1;

    long out_idx = ((long(b) * noz + oz) * noy + oy) * nox + ox;
    device const float* gp = grid + out_idx * 3;
    float gx = gp[0], gy = gp[1], gz = gp[2];

    float sx = (nix > 1) ? 0.5f * float(nix - 1) : 0.0f;
    float sy = (niy > 1) ? 0.5f * float(niy - 1) : 0.0f;
    float sz = (niz > 1) ? 0.5f * float(niz - 1) : 0.0f;

    float ux = (nix > 1) ? (gx + 1.0f) * sx : 0.0f;
    float uy = (niy > 1) ? (gy + 1.0f) * sy : 0.0f;
    float uz = (niz > 1) ? (gz + 1.0f) * sz : 0.0f;

    device const float* vol = img + (img_batch_broadcast ? 0L : long(b) * long(niz) * niy * nix);

    if (pad_border) {
        bool in_x = (ux >= 0.0f && ux <= float(nix - 1));
        bool in_y = (uy >= 0.0f && uy <= float(niy - 1));
        bool in_z = (uz >= 0.0f && uz <= float(niz - 1));

        float uxc = clamp(ux, 0.0f, float(nix - 1));
        float uyc = clamp(uy, 0.0f, float(niy - 1));
        float uzc = clamp(uz, 0.0f, float(niz - 1));

        int x0 = clamp(int(floor(uxc)), 0, max(nix - 2, 0));
        int y0 = clamp(int(floor(uyc)), 0, max(niy - 2, 0));
        int z0 = clamp(int(floor(uzc)), 0, max(niz - 2, 0));
        int x1 = min(x0 + 1, nix - 1);
        int y1 = min(y0 + 1, niy - 1);
        int z1 = min(z0 + 1, niz - 1);

        float wx = uxc - float(x0);
        float wy = uyc - float(y0);
        float wz = uzc - float(z0);

        long stride_y = nix;
        long stride_z = long(nix) * niy;
        float c000 = vol[z0 * stride_z + y0 * stride_y + x0];
        float c001 = vol[z0 * stride_z + y0 * stride_y + x1];
        float c010 = vol[z0 * stride_z + y1 * stride_y + x0];
        float c011 = vol[z0 * stride_z + y1 * stride_y + x1];
        float c100 = vol[z1 * stride_z + y0 * stride_y + x0];
        float c101 = vol[z1 * stride_z + y0 * stride_y + x1];
        float c110 = vol[z1 * stride_z + y1 * stride_y + x0];
        float c111 = vol[z1 * stride_z + y1 * stride_y + x1];

        float c00 = c000 + wx * (c001 - c000);
        float c01 = c010 + wx * (c011 - c010);
        float c10 = c100 + wx * (c101 - c100);
        float c11 = c110 + wx * (c111 - c110);
        float c0 = c00 + wy * (c01 - c00);
        float c1 = c10 + wy * (c11 - c10);
        out_val[out_idx] = c0 + wz * (c1 - c0);

        float d_dux = in_x ? ((1.0f - wz) * ((1.0f - wy) * (c001 - c000) + wy * (c011 - c010))
                            + wz * ((1.0f - wy) * (c101 - c100) + wy * (c111 - c110))) : 0.0f;
        float d_duy = in_y ? ((1.0f - wz) * (c01 - c00) + wz * (c11 - c10)) : 0.0f;
        float d_duz = in_z ? (c1 - c0) : 0.0f;

        out_dgrid[out_idx * 3 + 0] = d_dux * sx;
        out_dgrid[out_idx * 3 + 1] = d_duy * sy;
        out_dgrid[out_idx * 3 + 2] = d_duz * sz;
    } else {
        // padding_mode == 'zeros': exact ATen grid_sampler_3d_backward semantics
        if (ux <= -1.0f || ux >= float(nix) || uy <= -1.0f || uy >= float(niy) || uz <= -1.0f || uz >= float(niz)) {
            out_val[out_idx] = 0.0f;
            out_dgrid[out_idx * 3 + 0] = 0.0f;
            out_dgrid[out_idx * 3 + 1] = 0.0f;
            out_dgrid[out_idx * 3 + 2] = 0.0f;
            return;
        }
        int x0 = int(floor(ux)), x1 = x0 + 1;
        int y0 = int(floor(uy)), y1 = y0 + 1;
        int z0 = int(floor(uz)), z1 = z0 + 1;
        float wx = ux - float(x0);
        float wy = uy - float(y0);
        float wz = uz - float(z0);

        float c000 = fetch_zero_3d(vol, x0, y0, z0, nix, niy, niz);
        float c001 = fetch_zero_3d(vol, x1, y0, z0, nix, niy, niz);
        float c010 = fetch_zero_3d(vol, x0, y1, z0, nix, niy, niz);
        float c011 = fetch_zero_3d(vol, x1, y1, z0, nix, niy, niz);
        float c100 = fetch_zero_3d(vol, x0, y0, z1, nix, niy, niz);
        float c101 = fetch_zero_3d(vol, x1, y0, z1, nix, niy, niz);
        float c110 = fetch_zero_3d(vol, x0, y1, z1, nix, niy, niz);
        float c111 = fetch_zero_3d(vol, x1, y1, z1, nix, niy, niz);

        float c00 = c000 + wx * (c001 - c000);
        float c01 = c010 + wx * (c011 - c010);
        float c10 = c100 + wx * (c101 - c100);
        float c11 = c110 + wx * (c111 - c110);
        float c0 = c00 + wy * (c01 - c00);
        float c1 = c10 + wy * (c11 - c10);
        out_val[out_idx] = c0 + wz * (c1 - c0);

        float d_dux = (1.0f - wz) * ((1.0f - wy) * (c001 - c000) + wy * (c011 - c010))
                    + wz * ((1.0f - wy) * (c101 - c100) + wy * (c111 - c110));
        float d_duy = (1.0f - wz) * (c01 - c00) + wz * (c11 - c10);
        float d_duz = (c1 - c0);

        out_dgrid[out_idx * 3 + 0] = d_dux * sx;
        out_dgrid[out_idx * 3 + 1] = d_duy * sy;
        out_dgrid[out_idx * 3 + 2] = d_duz * sz;
    }
}

kernel void affine_trilinear_warp_and_grad_3d(
    device const float* img [[buffer(0)]],
    device const float* id_grid [[buffer(1)]],
    device const float* warp [[buffer(2)]],
    device const float* m_aff [[buffer(3)]],
    device const float* t_aff [[buffer(4)]],
    device float* out_val [[buffer(5)]],
    device float* out_dwarp [[buffer(6)]],
    constant int4& dims [[buffer(7)]],
    constant int4& cfg [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // Fuses: c = clamp(id_grid + warp, -1, 1), g = c @ M^T + t, trilinear warp,
    // and chain rule dwarp = (dg @ M) * in_bounds([-1, 1]) in registers!
    int ox = int(gid.x), oy = int(gid.y), oz_b = int(gid.z);
    int nox = dims.x, noy = dims.y, noz = dims.z, nb = dims.w;
    if (ox >= nox || oy >= noy || oz_b >= noz * nb) return;

    int b = oz_b / noz;
    int oz = oz_b % noz;
    int nix = cfg.x, niy = cfg.y, niz = cfg.z;
    int pad_border = cfg.w & 1;
    int img_batch_broadcast = (cfg.w >> 1) & 1;
    int is_id_theta = (cfg.w >> 2) & 1;
    int id_batch_broadcast = (cfg.w >> 3) & 1;

    long vox_idx = (long(oz) * noy + oy) * nox + ox;
    long out_idx = long(b) * long(noz) * noy * nox + vox_idx;
    device const float* idp = id_grid + (id_batch_broadcast ? vox_idx : out_idx) * 3;
    device const float* wp = warp + out_idx * 3;

    float cx = idp[0] + wp[0];
    float cy = idp[1] + wp[1];
    float cz = idp[2] + wp[2];
    bool in_cx = (cx >= -1.0f && cx <= 1.0f);
    bool in_cy = (cy >= -1.0f && cy <= 1.0f);
    bool in_cz = (cz >= -1.0f && cz <= 1.0f);
    float cxc = clamp(cx, -1.0f, 1.0f);
    float cyc = clamp(cy, -1.0f, 1.0f);
    float czc = clamp(cz, -1.0f, 1.0f);

    float gx, gy, gz;
    device const float* mp = m_aff + long(b) * 9;
    device const float* tp = t_aff + long(b) * 3;
    if (is_id_theta) {
        gx = cxc; gy = cyc; gz = czc;
    } else {
        gx = mp[0] * cxc + mp[1] * cyc + mp[2] * czc + tp[0];
        gy = mp[3] * cxc + mp[4] * cyc + mp[5] * czc + tp[1];
        gz = mp[6] * cxc + mp[7] * cyc + mp[8] * czc + tp[2];
    }

    float sx = (nix > 1) ? 0.5f * float(nix - 1) : 0.0f;
    float sy = (niy > 1) ? 0.5f * float(niy - 1) : 0.0f;
    float sz = (niz > 1) ? 0.5f * float(niz - 1) : 0.0f;
    float ux = (nix > 1) ? (gx + 1.0f) * sx : 0.0f;
    float uy = (niy > 1) ? (gy + 1.0f) * sy : 0.0f;
    float uz = (niz > 1) ? (gz + 1.0f) * sz : 0.0f;

    device const float* vol = img + (img_batch_broadcast ? 0L : long(b) * long(niz) * niy * nix);
    float dgx = 0.0f, dgy = 0.0f, dgz = 0.0f;

    if (pad_border) {
        bool in_x = (ux >= 0.0f && ux <= float(nix - 1));
        bool in_y = (uy >= 0.0f && uy <= float(niy - 1));
        bool in_z = (uz >= 0.0f && uz <= float(niz - 1));
        float uxc = clamp(ux, 0.0f, float(nix - 1));
        float uyc = clamp(uy, 0.0f, float(niy - 1));
        float uzc = clamp(uz, 0.0f, float(niz - 1));
        int x0 = clamp(int(floor(uxc)), 0, max(nix - 2, 0)), x1 = min(x0 + 1, nix - 1);
        int y0 = clamp(int(floor(uyc)), 0, max(niy - 2, 0)), y1 = min(y0 + 1, niy - 1);
        int z0 = clamp(int(floor(uzc)), 0, max(niz - 2, 0)), z1 = min(z0 + 1, niz - 1);
        float wx = uxc - float(x0), wy = uyc - float(y0), wz = uzc - float(z0);
        long stride_y = nix, stride_z = long(nix) * niy;
        float c000 = vol[z0 * stride_z + y0 * stride_y + x0], c001 = vol[z0 * stride_z + y0 * stride_y + x1];
        float c010 = vol[z0 * stride_z + y1 * stride_y + x0], c011 = vol[z0 * stride_z + y1 * stride_y + x1];
        float c100 = vol[z1 * stride_z + y0 * stride_y + x0], c101 = vol[z1 * stride_z + y0 * stride_y + x1];
        float c110 = vol[z1 * stride_z + y1 * stride_y + x0], c111 = vol[z1 * stride_z + y1 * stride_y + x1];
        float c00 = c000 + wx * (c001 - c000), c01 = c010 + wx * (c011 - c010);
        float c10 = c100 + wx * (c101 - c100), c11 = c110 + wx * (c111 - c110);
        float c0 = c00 + wy * (c01 - c00), c1 = c10 + wy * (c11 - c10);
        out_val[out_idx] = c0 + wz * (c1 - c0);
        dgx = (in_x ? ((1.0f - wz) * ((1.0f - wy) * (c001 - c000) + wy * (c011 - c010))
                     + wz * ((1.0f - wy) * (c101 - c100) + wy * (c111 - c110))) : 0.0f) * sx;
        dgy = (in_y ? ((1.0f - wz) * (c01 - c00) + wz * (c11 - c10)) : 0.0f) * sy;
        dgz = (in_z ? (c1 - c0) : 0.0f) * sz;
    } else {
        if (ux > -1.0f && ux < float(nix) && uy > -1.0f && uy < float(niy) && uz > -1.0f && uz < float(niz)) {
            int x0 = int(floor(ux)), x1 = x0 + 1;
            int y0 = int(floor(uy)), y1 = y0 + 1;
            int z0 = int(floor(uz)), z1 = z0 + 1;
            float wx = ux - float(x0), wy = uy - float(y0), wz = uz - float(z0);
            float c000 = fetch_zero_3d(vol, x0, y0, z0, nix, niy, niz), c001 = fetch_zero_3d(vol, x1, y0, z0, nix, niy, niz);
            float c010 = fetch_zero_3d(vol, x0, y1, z0, nix, niy, niz), c011 = fetch_zero_3d(vol, x1, y1, z0, nix, niy, niz);
            float c100 = fetch_zero_3d(vol, x0, y0, z1, nix, niy, niz), c101 = fetch_zero_3d(vol, x1, y0, z1, nix, niy, niz);
            float c110 = fetch_zero_3d(vol, x0, y1, z1, nix, niy, niz), c111 = fetch_zero_3d(vol, x1, y1, z1, nix, niy, niz);
            float c00 = c000 + wx * (c001 - c000), c01 = c010 + wx * (c011 - c010);
            float c10 = c100 + wx * (c101 - c100), c11 = c110 + wx * (c111 - c110);
            float c0 = c00 + wy * (c01 - c00), c1 = c10 + wy * (c11 - c10);
            out_val[out_idx] = c0 + wz * (c1 - c0);
            dgx = ((1.0f - wz) * ((1.0f - wy) * (c001 - c000) + wy * (c011 - c010))
                 + wz * ((1.0f - wy) * (c101 - c100) + wy * (c111 - c110))) * sx;
            dgy = ((1.0f - wz) * (c01 - c00) + wz * (c11 - c10)) * sy;
            dgz = (c1 - c0) * sz;
        } else {
            out_val[out_idx] = 0.0f;
        }
    }

    if (is_id_theta) {
        out_dwarp[out_idx * 3 + 0] = in_cx ? dgx : 0.0f;
        out_dwarp[out_idx * 3 + 1] = in_cy ? dgy : 0.0f;
        out_dwarp[out_idx * 3 + 2] = in_cz ? dgz : 0.0f;
    } else {
        out_dwarp[out_idx * 3 + 0] = in_cx ? (dgx * mp[0] + dgy * mp[3] + dgz * mp[6]) : 0.0f;
        out_dwarp[out_idx * 3 + 1] = in_cy ? (dgx * mp[1] + dgy * mp[4] + dgz * mp[7]) : 0.0f;
        out_dwarp[out_idx * 3 + 2] = in_cz ? (dgx * mp[2] + dgy * mp[5] + dgz * mp[8]) : 0.0f;
    }
}

kernel void vec3_affine_3d(
    device const float* x [[buffer(0)]],
    device const float* base [[buffer(1)]],
    constant float* m_mat [[buffer(2)]],
    constant float* bias [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant int4& dims [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    // dims = (n_vox, b_sz, flags, 0), flags: bit0=has_base, bit1=base_bcast, bit2=has_bias
    int vox = int(gid.x);
    int b = int(gid.y);
    int n_vox = dims.x;
    int b_sz = dims.y;
    if (vox >= n_vox || b >= b_sz) return;

    int flags = dims.z;
    int has_base = flags & 1;
    int base_bcast = (flags >> 1) & 1;
    int has_bias = (flags >> 2) & 1;

    long idx = (long(b) * n_vox + vox) * 3;
    float px = x[idx + 0];
    float py = x[idx + 1];
    float pz = x[idx + 2];
    if (has_base) {
        long b_idx = (base_bcast ? long(vox) : (long(b) * n_vox + vox)) * 3;
        px += base[b_idx + 0];
        py += base[b_idx + 1];
        pz += base[b_idx + 2];
    }

    float ox = fma(pz, m_mat[6], fma(py, m_mat[3], px * m_mat[0]));
    float oy = fma(pz, m_mat[7], fma(py, m_mat[4], px * m_mat[1]));
    float oz = fma(pz, m_mat[8], fma(py, m_mat[5], px * m_mat[2]));
    if (has_bias) {
#pragma clang fp contract(off)
        ox = ox + bias[0];
        oy = oy + bias[1];
        oz = oz + bias[2];
    }
    out[idx + 0] = ox;
    out[idx + 1] = oy;
    out[idx + 2] = oz;
}
"""


_CUDA_LNCC_3D = r"""
__device__ inline int lncc_clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ inline float lncc_clamp_f(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

__device__ inline float fetch_zero_3d_cuda(const float* vol, int x, int y, int z, int nx, int ny, int nz) {
    if (x < 0 || x >= nx || y < 0 || y >= ny || z < 0 || z >= nz) return 0.0f;
    return vol[((long long)z * ny + y) * nx + x];
}

extern "C" __global__ void box_mean_x_3d(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int nx,
    int ny,
    int n_planes,
    int pad,
    int inc_pad
) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    if (ix >= nx) return;
    int x0 = ix - pad > 0 ? ix - pad : 0;
    int x1 = ix + pad < nx - 1 ? ix + pad : nx - 1;
    float inv_den = 1.0f / (inc_pad ? (float)(2 * pad + 1) : (float)(x1 - x0 + 1));

    for (int iy = blockIdx.y * blockDim.y + threadIdx.y; iy < ny; iy += gridDim.y * blockDim.y) {
        for (int izc = blockIdx.z * blockDim.z + threadIdx.z; izc < n_planes; izc += gridDim.z * blockDim.z) {
            long long base = ((long long)izc * ny + iy) * nx;
            float s = 0.0f;
            for (int k = x0; k <= x1; ++k) {
                s += src[base + k];
            }
            dst[base + ix] = s * inv_den;
        }
    }
}

extern "C" __global__ void box_mean_y_3d(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int nx,
    int ny,
    int n_planes,
    int pad,
    int inc_pad
) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    if (ix >= nx) return;

    for (int iy = blockIdx.y * blockDim.y + threadIdx.y; iy < ny; iy += gridDim.y * blockDim.y) {
        int y0 = iy - pad > 0 ? iy - pad : 0;
        int y1 = iy + pad < ny - 1 ? iy + pad : ny - 1;
        float inv_den = 1.0f / (inc_pad ? (float)(2 * pad + 1) : (float)(y1 - y0 + 1));
        for (int izc = blockIdx.z * blockDim.z + threadIdx.z; izc < n_planes; izc += gridDim.z * blockDim.z) {
            long long base = (long long)izc * ny * nx + ix;
            float s = 0.0f;
            for (int k = y0; k <= y1; ++k) {
                s += src[base + (long long)k * nx];
            }
            dst[base + (long long)iy * nx] = s * inv_den;
        }
    }
}

extern "C" __global__ void box_mean_z_3d(
    const float* __restrict__ src,
    float* __restrict__ dst,
    int nx,
    int ny,
    int nz,
    int n_bc,
    int pad,
    int inc_pad
) {
    int ix = blockIdx.x * blockDim.x + threadIdx.x;
    if (ix >= nx) return;
    long long plane = (long long)ny * nx;
    int nz_total = nz * n_bc;

    for (int iy = blockIdx.y * blockDim.y + threadIdx.y; iy < ny; iy += gridDim.y * blockDim.y) {
        for (int iz_bc = blockIdx.z * blockDim.z + threadIdx.z; iz_bc < nz_total; iz_bc += gridDim.z * blockDim.z) {
            int bc = iz_bc / nz;
            int iz = iz_bc - bc * nz;
            int z0 = iz - pad > 0 ? iz - pad : 0;
            int z1 = iz + pad < nz - 1 ? iz + pad : nz - 1;
            float inv_den = 1.0f / (inc_pad ? (float)(2 * pad + 1) : (float)(z1 - z0 + 1));
            long long base = (long long)bc * nz * plane + (long long)iy * nx + ix;
            float s = 0.0f;
            for (int k = z0; k <= z1; ++k) {
                s += src[base + (long long)k * plane];
            }
            dst[base + (long long)iz * plane] = s * inv_den;
        }
    }
}

extern "C" __global__ void trilinear_warp_and_grad_3d(
    const float* __restrict__ img,
    const float* __restrict__ grid,
    float* __restrict__ out_val,
    float* __restrict__ out_dgrid,
    int nox,
    int noy,
    int noz,
    int nb,
    int nix,
    int niy,
    int niz,
    int flags
) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    if (ox >= nox) return;

    int pad_border = flags & 1;
    int img_batch_broadcast = (flags >> 1) & 1;
    float sx = (nix > 1) ? 0.5f * (float)(nix - 1) : 0.0f;
    float sy = (niy > 1) ? 0.5f * (float)(niy - 1) : 0.0f;
    float sz = (niz > 1) ? 0.5f * (float)(niz - 1) : 0.0f;
    int noz_total = noz * nb;

    for (int oy = blockIdx.y * blockDim.y + threadIdx.y; oy < noy; oy += gridDim.y * blockDim.y) {
        for (int oz_b = blockIdx.z * blockDim.z + threadIdx.z; oz_b < noz_total; oz_b += gridDim.z * blockDim.z) {
            int b = oz_b / noz;
            int oz = oz_b - b * noz;
            long long out_idx = (((long long)b * noz + oz) * noy + oy) * nox + ox;
            const float* gp = grid + out_idx * 3LL;
            float gx = gp[0], gy = gp[1], gz = gp[2];

            float ux = (nix > 1) ? (gx + 1.0f) * sx : 0.0f;
            float uy = (niy > 1) ? (gy + 1.0f) * sy : 0.0f;
            float uz = (niz > 1) ? (gz + 1.0f) * sz : 0.0f;

            const float* vol = img + (img_batch_broadcast ? 0LL : (long long)b * (long long)niz * niy * nix);

            if (pad_border) {
                bool in_x = (ux >= 0.0f && ux <= (float)(nix - 1));
                bool in_y = (uy >= 0.0f && uy <= (float)(niy - 1));
                bool in_z = (uz >= 0.0f && uz <= (float)(niz - 1));

                float uxc = lncc_clamp_f(ux, 0.0f, (float)(nix - 1));
                float uyc = lncc_clamp_f(uy, 0.0f, (float)(niy - 1));
                float uzc = lncc_clamp_f(uz, 0.0f, (float)(niz - 1));

                int max_x0 = nix - 2 > 0 ? nix - 2 : 0;
                int max_y0 = niy - 2 > 0 ? niy - 2 : 0;
                int max_z0 = niz - 2 > 0 ? niz - 2 : 0;
                int x0 = lncc_clamp_i((int)floorf(uxc), 0, max_x0);
                int y0 = lncc_clamp_i((int)floorf(uyc), 0, max_y0);
                int z0 = lncc_clamp_i((int)floorf(uzc), 0, max_z0);
                int x1 = x0 + 1 < nix - 1 ? x0 + 1 : nix - 1;
                int y1 = y0 + 1 < niy - 1 ? y0 + 1 : niy - 1;
                int z1 = z0 + 1 < niz - 1 ? z0 + 1 : niz - 1;

                float wx = uxc - (float)x0;
                float wy = uyc - (float)y0;
                float wz = uzc - (float)z0;

                long long stride_y = nix;
                long long stride_z = (long long)nix * niy;
                float c000 = vol[z0 * stride_z + y0 * stride_y + x0];
                float c001 = vol[z0 * stride_z + y0 * stride_y + x1];
                float c010 = vol[z0 * stride_z + y1 * stride_y + x0];
                float c011 = vol[z0 * stride_z + y1 * stride_y + x1];
                float c100 = vol[z1 * stride_z + y0 * stride_y + x0];
                float c101 = vol[z1 * stride_z + y0 * stride_y + x1];
                float c110 = vol[z1 * stride_z + y1 * stride_y + x0];
                float c111 = vol[z1 * stride_z + y1 * stride_y + x1];

                float c00 = c000 + wx * (c001 - c000);
                float c01 = c010 + wx * (c011 - c010);
                float c10 = c100 + wx * (c101 - c100);
                float c11 = c110 + wx * (c111 - c110);
                float c0 = c00 + wy * (c01 - c00);
                float c1 = c10 + wy * (c11 - c10);
                out_val[out_idx] = c0 + wz * (c1 - c0);

                float d_dux = in_x ? ((1.0f - wz) * ((1.0f - wy) * (c001 - c000) + wy * (c011 - c010))
                                    + wz * ((1.0f - wy) * (c101 - c100) + wy * (c111 - c110))) : 0.0f;
                float d_duy = in_y ? ((1.0f - wz) * (c01 - c00) + wz * (c11 - c10)) : 0.0f;
                float d_duz = in_z ? (c1 - c0) : 0.0f;

                out_dgrid[out_idx * 3LL + 0] = d_dux * sx;
                out_dgrid[out_idx * 3LL + 1] = d_duy * sy;
                out_dgrid[out_idx * 3LL + 2] = d_duz * sz;
            } else {
                if (ux <= -1.0f || ux >= (float)nix || uy <= -1.0f || uy >= (float)niy || uz <= -1.0f || uz >= (float)niz) {
                    out_val[out_idx] = 0.0f;
                    out_dgrid[out_idx * 3LL + 0] = 0.0f;
                    out_dgrid[out_idx * 3LL + 1] = 0.0f;
                    out_dgrid[out_idx * 3LL + 2] = 0.0f;
                    continue;
                }
                int x0 = (int)floorf(ux), x1 = x0 + 1;
                int y0 = (int)floorf(uy), y1 = y0 + 1;
                int z0 = (int)floorf(uz), z1 = z0 + 1;
                float wx = ux - (float)x0;
                float wy = uy - (float)y0;
                float wz = uz - (float)z0;

                float c000 = fetch_zero_3d_cuda(vol, x0, y0, z0, nix, niy, niz);
                float c001 = fetch_zero_3d_cuda(vol, x1, y0, z0, nix, niy, niz);
                float c010 = fetch_zero_3d_cuda(vol, x0, y1, z0, nix, niy, niz);
                float c011 = fetch_zero_3d_cuda(vol, x1, y1, z0, nix, niy, niz);
                float c100 = fetch_zero_3d_cuda(vol, x0, y0, z1, nix, niy, niz);
                float c101 = fetch_zero_3d_cuda(vol, x1, y0, z1, nix, niy, niz);
                float c110 = fetch_zero_3d_cuda(vol, x0, y1, z1, nix, niy, niz);
                float c111 = fetch_zero_3d_cuda(vol, x1, y1, z1, nix, niy, niz);

                float c00 = c000 + wx * (c001 - c000);
                float c01 = c010 + wx * (c011 - c010);
                float c10 = c100 + wx * (c101 - c100);
                float c11 = c110 + wx * (c111 - c110);
                float c0 = c00 + wy * (c01 - c00);
                float c1 = c10 + wy * (c11 - c10);
                out_val[out_idx] = c0 + wz * (c1 - c0);

                float d_dux = (1.0f - wz) * ((1.0f - wy) * (c001 - c000) + wy * (c011 - c010))
                            + wz * ((1.0f - wy) * (c101 - c100) + wy * (c111 - c110));
                float d_duy = (1.0f - wz) * (c01 - c00) + wz * (c11 - c10);
                float d_duz = (c1 - c0);

                out_dgrid[out_idx * 3LL + 0] = d_dux * sx;
                out_dgrid[out_idx * 3LL + 1] = d_duy * sy;
                out_dgrid[out_idx * 3LL + 2] = d_duz * sz;
            }
        }
    }
}

extern "C" __global__ void affine_trilinear_warp_and_grad_3d(
    const float* __restrict__ img,
    const float* __restrict__ id_grid,
    const float* __restrict__ warp,
    const float* __restrict__ m_aff,
    const float* __restrict__ t_aff,
    float* __restrict__ out_val,
    float* __restrict__ out_dwarp,
    int nox,
    int noy,
    int noz,
    int nb,
    int nix,
    int niy,
    int niz,
    int flags
) {
    int ox = blockIdx.x * blockDim.x + threadIdx.x;
    if (ox >= nox) return;

    int pad_border = flags & 1;
    int img_batch_broadcast = (flags >> 1) & 1;
    int is_id_theta = (flags >> 2) & 1;
    int id_batch_broadcast = (flags >> 3) & 1;
    float sx = (nix > 1) ? 0.5f * (float)(nix - 1) : 0.0f;
    float sy = (niy > 1) ? 0.5f * (float)(niy - 1) : 0.0f;
    float sz = (niz > 1) ? 0.5f * (float)(niz - 1) : 0.0f;
    int noz_total = noz * nb;

    for (int oy = blockIdx.y * blockDim.y + threadIdx.y; oy < noy; oy += gridDim.y * blockDim.y) {
        for (int oz_b = blockIdx.z * blockDim.z + threadIdx.z; oz_b < noz_total; oz_b += gridDim.z * blockDim.z) {
            int b = oz_b / noz;
            int oz = oz_b - b * noz;
            long long vox_idx = ((long long)oz * noy + oy) * nox + ox;
            long long out_idx = (long long)b * (long long)noz * noy * nox + vox_idx;
            const float* idp = id_grid + (id_batch_broadcast ? vox_idx : out_idx) * 3LL;
            const float* wp = warp + out_idx * 3LL;

            float cx = idp[0] + wp[0];
            float cy = idp[1] + wp[1];
            float cz = idp[2] + wp[2];
            bool in_cx = (cx >= -1.0f && cx <= 1.0f);
            bool in_cy = (cy >= -1.0f && cy <= 1.0f);
            bool in_cz = (cz >= -1.0f && cz <= 1.0f);
            float cxc = lncc_clamp_f(cx, -1.0f, 1.0f);
            float cyc = lncc_clamp_f(cy, -1.0f, 1.0f);
            float czc = lncc_clamp_f(cz, -1.0f, 1.0f);

            float gx, gy, gz;
            const float* mp = m_aff + (long long)b * 9LL;
            const float* tp = t_aff + (long long)b * 3LL;
            if (is_id_theta) {
                gx = cxc; gy = cyc; gz = czc;
            } else {
                gx = mp[0] * cxc + mp[1] * cyc + mp[2] * czc + tp[0];
                gy = mp[3] * cxc + mp[4] * cyc + mp[5] * czc + tp[1];
                gz = mp[6] * cxc + mp[7] * cyc + mp[8] * czc + tp[2];
            }

            float ux = (nix > 1) ? (gx + 1.0f) * sx : 0.0f;
            float uy = (niy > 1) ? (gy + 1.0f) * sy : 0.0f;
            float uz = (niz > 1) ? (gz + 1.0f) * sz : 0.0f;

            const float* vol = img + (img_batch_broadcast ? 0LL : (long long)b * (long long)niz * niy * nix);
            float dgx = 0.0f, dgy = 0.0f, dgz = 0.0f;

            if (pad_border) {
                bool in_x = (ux >= 0.0f && ux <= (float)(nix - 1));
                bool in_y = (uy >= 0.0f && uy <= (float)(niy - 1));
                bool in_z = (uz >= 0.0f && uz <= (float)(niz - 1));
                float uxc = lncc_clamp_f(ux, 0.0f, (float)(nix - 1));
                float uyc = lncc_clamp_f(uy, 0.0f, (float)(niy - 1));
                float uzc = lncc_clamp_f(uz, 0.0f, (float)(niz - 1));
                int max_x0 = nix - 2 > 0 ? nix - 2 : 0;
                int max_y0 = niy - 2 > 0 ? niy - 2 : 0;
                int max_z0 = niz - 2 > 0 ? niz - 2 : 0;
                int x0 = lncc_clamp_i((int)floorf(uxc), 0, max_x0);
                int y0 = lncc_clamp_i((int)floorf(uyc), 0, max_y0);
                int z0 = lncc_clamp_i((int)floorf(uzc), 0, max_z0);
                int x1 = x0 + 1 < nix - 1 ? x0 + 1 : nix - 1;
                int y1 = y0 + 1 < niy - 1 ? y0 + 1 : niy - 1;
                int z1 = z0 + 1 < niz - 1 ? z0 + 1 : niz - 1;
                float wx = uxc - (float)x0, wy = uyc - (float)y0, wz = uzc - (float)z0;
                long long stride_y = nix, stride_z = (long long)nix * niy;
                float c000 = vol[z0 * stride_z + y0 * stride_y + x0], c001 = vol[z0 * stride_z + y0 * stride_y + x1];
                float c010 = vol[z0 * stride_z + y1 * stride_y + x0], c011 = vol[z0 * stride_z + y1 * stride_y + x1];
                float c100 = vol[z1 * stride_z + y0 * stride_y + x0], c101 = vol[z1 * stride_z + y0 * stride_y + x1];
                float c110 = vol[z1 * stride_z + y1 * stride_y + x0], c111 = vol[z1 * stride_z + y1 * stride_y + x1];
                float c00 = c000 + wx * (c001 - c000), c01 = c010 + wx * (c011 - c010);
                float c10 = c100 + wx * (c101 - c100), c11 = c110 + wx * (c111 - c110);
                float c0 = c00 + wy * (c01 - c00), c1 = c10 + wy * (c11 - c10);
                out_val[out_idx] = c0 + wz * (c1 - c0);
                dgx = (in_x ? ((1.0f - wz) * ((1.0f - wy) * (c001 - c000) + wy * (c011 - c010))
                             + wz * ((1.0f - wy) * (c101 - c100) + wy * (c111 - c110))) : 0.0f) * sx;
                dgy = (in_y ? ((1.0f - wz) * (c01 - c00) + wz * (c11 - c10)) : 0.0f) * sy;
                dgz = (in_z ? (c1 - c0) : 0.0f) * sz;
            } else {
                if (ux > -1.0f && ux < (float)nix && uy > -1.0f && uy < (float)niy && uz > -1.0f && uz < (float)niz) {
                    int x0 = (int)floorf(ux), x1 = x0 + 1;
                    int y0 = (int)floorf(uy), y1 = y0 + 1;
                    int z0 = (int)floorf(uz), z1 = z0 + 1;
                    float wx = ux - (float)x0, wy = uy - (float)y0, wz = uz - (float)z0;
                    float c000 = fetch_zero_3d_cuda(vol, x0, y0, z0, nix, niy, niz), c001 = fetch_zero_3d_cuda(vol, x1, y0, z0, nix, niy, niz);
                    float c010 = fetch_zero_3d_cuda(vol, x0, y1, z0, nix, niy, niz), c011 = fetch_zero_3d_cuda(vol, x1, y1, z0, nix, niy, niz);
                    float c100 = fetch_zero_3d_cuda(vol, x0, y0, z1, nix, niy, niz), c101 = fetch_zero_3d_cuda(vol, x1, y0, z1, nix, niy, niz);
                    float c110 = fetch_zero_3d_cuda(vol, x0, y1, z1, nix, niy, niz), c111 = fetch_zero_3d_cuda(vol, x1, y1, z1, nix, niy, niz);
                    float c00 = c000 + wx * (c001 - c000), c01 = c010 + wx * (c011 - c010);
                    float c10 = c100 + wx * (c101 - c100), c11 = c110 + wx * (c111 - c110);
                    float c0 = c00 + wy * (c01 - c00), c1 = c10 + wy * (c11 - c10);
                    out_val[out_idx] = c0 + wz * (c1 - c0);
                    dgx = ((1.0f - wz) * ((1.0f - wy) * (c001 - c000) + wy * (c011 - c010))
                         + wz * ((1.0f - wy) * (c101 - c100) + wy * (c111 - c110))) * sx;
                    dgy = ((1.0f - wz) * (c01 - c00) + wz * (c11 - c10)) * sy;
                    dgz = (c1 - c0) * sz;
                } else {
                    out_val[out_idx] = 0.0f;
                }
            }

            if (is_id_theta) {
                out_dwarp[out_idx * 3LL + 0] = in_cx ? dgx : 0.0f;
                out_dwarp[out_idx * 3LL + 1] = in_cy ? dgy : 0.0f;
                out_dwarp[out_idx * 3LL + 2] = in_cz ? dgz : 0.0f;
            } else {
                out_dwarp[out_idx * 3LL + 0] = in_cx ? (dgx * mp[0] + dgy * mp[3] + dgz * mp[6]) : 0.0f;
                out_dwarp[out_idx * 3LL + 1] = in_cy ? (dgx * mp[1] + dgy * mp[4] + dgz * mp[7]) : 0.0f;
                out_dwarp[out_idx * 3LL + 2] = in_cz ? (dgx * mp[2] + dgy * mp[5] + dgz * mp[8]) : 0.0f;
            }
        }
    }
}

extern "C" __global__ void vec3_affine_3d(
    const float* __restrict__ x,
    const float* __restrict__ base,
    const float* __restrict__ m_mat,
    const float* __restrict__ bias,
    float* __restrict__ out,
    int n_vox,
    int b_sz,
    int flags
) {
    int has_base = flags & 1;
    int base_bcast = (flags >> 1) & 1;
    int has_bias = (flags >> 2) & 1;

    const float m00 = m_mat[0], m01 = m_mat[1], m02 = m_mat[2];
    const float m10 = m_mat[3], m11 = m_mat[4], m12 = m_mat[5];
    const float m20 = m_mat[6], m21 = m_mat[7], m22 = m_mat[8];
    const float b0 = has_bias ? bias[0] : 0.0f;
    const float b1 = has_bias ? bias[1] : 0.0f;
    const float b2 = has_bias ? bias[2] : 0.0f;

    for (int b = blockIdx.y * blockDim.y + threadIdx.y; b < b_sz; b += gridDim.y * blockDim.y) {
        for (int vox = blockIdx.x * blockDim.x + threadIdx.x; vox < n_vox; vox += gridDim.x * blockDim.x) {
            long long idx = ((long long)b * n_vox + vox) * 3LL;
            float px = x[idx + 0];
            float py = x[idx + 1];
            float pz = x[idx + 2];
            if (has_base) {
                long long b_idx = (base_bcast ? (long long)vox : ((long long)b * n_vox + vox)) * 3LL;
                px += base[b_idx + 0];
                py += base[b_idx + 1];
                pz += base[b_idx + 2];
            }
            float ox = fmaf(pz, m20, fmaf(py, m10, px * m00));
            float oy = fmaf(pz, m21, fmaf(py, m11, px * m01));
            float oz = fmaf(pz, m22, fmaf(py, m12, px * m02));
            if (has_bias) {
#ifdef __CUDACC__
                ox = __fadd_rn(ox, b0);
                oy = __fadd_rn(oy, b1);
                oz = __fadd_rn(oz, b2);
#else
#pragma clang fp contract(off)
                ox = ox + b0;
                oy = oy + b1;
                oz = oz + b2;
#endif
            }
            out[idx + 0] = ox;
            out[idx + 1] = oy;
            out[idx + 2] = oz;
        }
    }
}
"""


def fused_vec3_affine_3d(
    x: torch.Tensor,
    m_mat: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    add_base: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Fused single-pass ``((add_base + x) @ m_mat + bias)`` for ``(..., 3)`` ``float32`` fields on MPS & CUDA NVRTC.

    Replaces ``MPSMatrixMultiplication`` / ``cuBLAS`` ``(N, 3) @ (3, 3)`` GEMM + separate ``+`` kernels
    (~37.0 ms -> ~1.2 ms at ``(2, 192, 256, 256, 3)`` on Apple MPS; 3 -> 1 HBM round-trips on CUDA,
    with ``0.0`` bitwise ``float32`` difference). Supports ``add_base.shape[0] == 1`` broadcast over
    ``x.shape[0] = B``. Returns ``None`` when autograd is active or inputs are not on a fast path.
    """
    if (
        x.ndim < 2
        or x.shape[-1] != 3
        or x.dtype != torch.float32
        or m_mat.shape != (3, 3)
        or m_mat.dtype != torch.float32
    ):
        return None
    if torch.is_grad_enabled() and (
        x.requires_grad
        or m_mat.requires_grad
        or (bias is not None and bias.requires_grad)
        or (add_base is not None and add_base.requires_grad)
    ):
        return None

    use_mps = has_mps_shader_backend(x.device)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(x.device)
    if not (use_mps or use_cuda):
        return None

    n_total_vec = x.numel() // 3
    if n_total_vec == 0:
        return None

    has_base = add_base is not None
    base_bcast = 0
    if has_base:
        assert add_base is not None
        if add_base.dtype != torch.float32 or add_base.shape[-1] != 3:
            return None
        if add_base.shape == x.shape:
            b_sz = 1
            n_vox = n_total_vec
            base_bcast = 0
        elif (
            x.ndim >= 3
            and add_base.ndim == x.ndim
            and add_base.shape[0] == 1
            and add_base.shape[1:] == x.shape[1:]
        ):
            b_sz = int(x.shape[0])
            n_vox = n_total_vec // b_sz
            base_bcast = 1
        else:
            return None
    else:
        b_sz = 1
        n_vox = n_total_vec

    dev = x.device
    x_c = x if x.is_contiguous() else x.contiguous()
    base_c = (add_base if add_base.is_contiguous() else add_base.contiguous()) if has_base else x_c
    m_c = m_mat if (m_mat.device == dev and m_mat.is_contiguous()) else m_mat.to(device=dev, dtype=torch.float32).contiguous()
    has_bias = bias is not None
    if has_bias:
        assert bias is not None
        if bias.dtype != torch.float32 or bias.numel() != 3:
            return None
        b_v = bias.reshape(3)
        bias_c = b_v if (b_v.device == dev and b_v.is_contiguous()) else b_v.to(device=dev, dtype=torch.float32).contiguous()
    else:
        bias_c = _cached_zero_vec3(dev)

    flags = (1 if has_base else 0) | (base_bcast << 1) | ((1 if has_bias else 0) << 2)

    if use_mps:
        out = torch.empty_like(x_c)
        dims_t = _cached_int4(dev, n_vox, b_sz, flags, 0)
        lib = _get_msl_lib("lncc_3d", _MSL_LNCC_3D)
        lib.vec3_affine_3d(x_c, base_c, m_c, bias_c, out, dims_t, threads=(n_vox, b_sz, 1))
        return out

    fn = _get_cuda_kernel("lncc_3d", _CUDA_LNCC_3D, "vec3_affine_3d", dev)
    if fn is None:
        return None
    out = torch.empty_like(x_c)
    gx = min(_ceil_div(n_vox, 256), 1_048_576)
    gy = min(int(b_sz), 65535)
    fn(
        grid=(gx, gy, 1),
        block=(256, 1, 1),
        args=[x_c, base_c, m_c, bias_c, out, int(n_vox), int(b_sz), int(flags)],
    )
    return out


def fused_box_mean_3d(
    x: torch.Tensor,
    window_size: int,
    count_include_pad: bool = False,
) -> torch.Tensor:
    """Fast separable 3-D box mean on ``(B, C, Z, Y, X)`` ``float32`` tensors (MPS, CUDA NVRTC, or ATen)."""
    if window_size <= 1:
        return x.clone()
    if (
        x.ndim == 5
        and x.dtype == torch.float32
        and window_size % 2 == 1
        and window_size <= 31
        and not (x.requires_grad and torch.is_grad_enabled())
    ):
        b, c, nz, ny, nx = x.shape
        n_bc = b * c
        n_planes = n_bc * nz
        if n_bc < (1 << 20) and n_planes > 0 and nx > 0 and ny > 0:
            if has_mps_shader_backend(x.device):
                x_c = x if x.is_contiguous() else x.contiguous()
                dev = x_c.device
                pad = window_size // 2
                inc = 1 if count_include_pad else 0
                p_xy = _cached_int4(dev, nx, ny, n_planes, pad | (inc << 8))
                p_z = _cached_int4(dev, nx, ny, nz, pad | (inc << 8) | (n_bc << 9))
                buf1 = torch.empty_like(x_c)
                buf2 = torch.empty_like(x_c)
                lib = _get_msl_lib("lncc_3d", _MSL_LNCC_3D)
                lib.box_mean_x_3d(x_c, buf1, p_xy, threads=(nx, ny, n_planes))
                lib.box_mean_y_3d(buf1, buf2, p_xy, threads=(nx, ny, n_planes))
                lib.box_mean_z_3d(buf2, buf1, p_z, threads=(nx, ny, nz * n_bc))
                return buf1
            elif has_cuda_nvrtc_backend(x.device):
                dev = x.device
                fn_x = _get_cuda_kernel("lncc_3d", _CUDA_LNCC_3D, "box_mean_x_3d", dev)
                fn_y = _get_cuda_kernel("lncc_3d", _CUDA_LNCC_3D, "box_mean_y_3d", dev) if fn_x is not None else None
                fn_z = _get_cuda_kernel("lncc_3d", _CUDA_LNCC_3D, "box_mean_z_3d", dev) if fn_y is not None else None
                if fn_x is not None and fn_y is not None and fn_z is not None:
                    x_c = x if x.is_contiguous() else x.contiguous()
                    pad = int(window_size // 2)
                    inc = 1 if count_include_pad else 0
                    buf1 = torch.empty_like(x_c)
                    buf2 = torch.empty_like(x_c)
                    gx = _ceil_div(nx, 32)
                    gy = min(_ceil_div(ny, 8), 65535)
                    gz_xy = min(n_planes, 65535)
                    gz_z = min(nz * n_bc, 65535)
                    fn_x(grid=(gx, gy, gz_xy), block=(32, 8, 1), args=[x_c, buf1, int(nx), int(ny), int(n_planes), pad, inc])
                    fn_y(grid=(gx, gy, gz_xy), block=(32, 8, 1), args=[buf1, buf2, int(nx), int(ny), int(n_planes), pad, inc])
                    fn_z(grid=(gx, gy, gz_z), block=(32, 8, 1), args=[buf2, buf1, int(nx), int(ny), int(nz), int(n_bc), pad, inc])
                    return buf1

    pad = window_size // 2
    ones_k = torch.ones((1, 1, window_size), device=x.device, dtype=x.dtype)
    y = x
    for ax in (4, 3, 2):
        n_ax = y.shape[ax]
        y_m = y.movedim(ax, -1).contiguous()
        lead_sh = y_m.shape[:-1]
        s_m = F.conv1d(y_m.reshape(-1, 1, n_ax), ones_k, padding=pad).view(*lead_sh, n_ax)
        if count_include_pad:
            s_m = s_m * (1.0 / float(window_size))
        else:
            idx_a = torch.arange(n_ax, device=x.device, dtype=x.dtype)
            cnt_a = torch.clamp(idx_a + (pad + 1), max=float(n_ax)) - torch.clamp(idx_a - pad, min=0.0)
            s_m = s_m / cnt_a
        y = s_m.movedim(-1, ax).contiguous()
    return y


def fused_box_mean_adjoint_3d(
    g: torch.Tensor,
    window_size: int,
    pad_ratios: Tuple[torch.Tensor, ...],
) -> torch.Tensor:
    """Exact linear transpose ``B^*[g]`` of ``box_mean_nd(..., count_include_pad=False)``."""
    if window_size <= 1:
        return g.clone()
    scaled = g.clone()
    for pr in pad_ratios:
        scaled.mul_(pr)
    return fused_box_mean_3d(scaled, window_size, count_include_pad=True)


def fused_trilinear_warp_and_grad_3d(
    img: torch.Tensor,
    grid: torch.Tensor,
    padding_mode: str = "zeros",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Evaluate ``(warped, d_warped_d_grid)`` in ``torch.no_grad()`` without atomic scatter.

    Parameters
    ----------
    img : Tensor ``(B_img, 1, Z_i, Y_i, X_i)`` (``B_img == B`` or ``1``)
    grid : Tensor ``(B, Z_o, Y_o, X_o, 3)`` normalized ``(gx, gy, gz)`` with ``align_corners=True``
    padding_mode : ``'zeros'`` or ``'border'``

    Returns
    -------
    warped : Tensor ``(B, 1, Z_o, Y_o, X_o)``
    d_grid : Tensor ``(B, Z_o, Y_o, X_o, 3)``
    """
    b, noz, noy, nox, _ = grid.shape
    b_img, c_img, niz, niy, nix = img.shape
    if (
        c_img == 1
        and img.dtype == torch.float32
        and grid.dtype == torch.float32
        and (b_img == b or b_img == 1)
        and padding_mode in ("zeros", "border")
        and b * noz * noy * nox > 0
    ):
        if has_mps_shader_backend(img.device):
            img_c = img if img.is_contiguous() else img.contiguous()
            grid_c = grid if grid.is_contiguous() else grid.contiguous()
            dev = img_c.device
            out_val = torch.empty((b, 1, noz, noy, nox), device=dev, dtype=torch.float32)
            out_dgrid = torch.empty((b, noz, noy, nox, 3), device=dev, dtype=torch.float32)
            dims_t = _cached_int4(dev, nox, noy, noz, b)
            flags = (1 if padding_mode == "border" else 0) | ((1 if (b_img == 1 and b > 1) else 0) << 1)
            cfg_t = _cached_int4(dev, nix, niy, niz, flags)
            lib = _get_msl_lib("lncc_3d", _MSL_LNCC_3D)
            lib.trilinear_warp_and_grad_3d(img_c, grid_c, out_val, out_dgrid, dims_t, cfg_t, threads=(nox, noy, noz * b))
            return out_val, out_dgrid
        elif has_cuda_nvrtc_backend(img.device):
            dev = img.device
            fn = _get_cuda_kernel("lncc_3d", _CUDA_LNCC_3D, "trilinear_warp_and_grad_3d", dev)
            if fn is not None:
                img_c = img if img.is_contiguous() else img.contiguous()
                grid_c = grid if grid.is_contiguous() else grid.contiguous()
                out_val = torch.empty((b, 1, noz, noy, nox), device=dev, dtype=torch.float32)
                out_dgrid = torch.empty((b, noz, noy, nox, 3), device=dev, dtype=torch.float32)
                flags = (1 if padding_mode == "border" else 0) | ((1 if (b_img == 1 and b > 1) else 0) << 1)
                gx = _ceil_div(nox, 8)
                gy = min(_ceil_div(noy, 8), 65535)
                gz = min(_ceil_div(noz * b, 4), 65535)
                fn(
                    grid=(gx, gy, gz),
                    block=(8, 8, 4),
                    args=[
                        img_c,
                        grid_c,
                        out_val,
                        out_dgrid,
                        int(nox),
                        int(noy),
                        int(noz),
                        int(b),
                        int(nix),
                        int(niy),
                        int(niz),
                        int(flags),
                    ],
                )
                return out_val, out_dgrid

    # Vectorized ATen fallback (CPU / arbitrary dtype) using analytical 8-corner gather
    img_exp = img.expand(b, -1, -1, -1, -1) if (b_img == 1 and b > 1) else img
    with torch.enable_grad():
        g_req = grid.detach().requires_grad_(True)
        w_out = F.grid_sample(img_exp, g_req, mode="bilinear", padding_mode=padding_mode, align_corners=True)
        d_grid = torch.autograd.grad(w_out.sum(), g_req)[0]
    return w_out.detach(), d_grid.detach()


def affine_trilinear_warp_and_grad_3d(
    moving_img: torch.Tensor,
    id_grid: torch.Tensor,
    warp: torch.Tensor,
    m_theta: torch.Tensor,
    t_theta: torch.Tensor,
    *,
    is_identity_theta: bool = False,
    padding_mode: str = "zeros",
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused ``clamp(id_grid + warp, -1, 1) @ M^T + t`` + trilinear warp + exact ``d(moved)/d(warp)`` on MPS/CUDA."""
    if (
        warp.ndim != 5
        or warp.shape[-1] != 3
        or moving_img.shape[1] != 1
        or warp.dtype != torch.float32
        or moving_img.dtype != torch.float32
        or padding_mode not in ("zeros", "border")
    ):
        return None
    use_mps = has_mps_shader_backend(warp.device)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(warp.device)
    if not (use_mps or use_cuda):
        return None

    with torch.no_grad():
        b_sz, noz, noy, nox, _ = warp.shape
        b_img, _, niz, niy, nix = moving_img.shape
        if b_img not in (b_sz, 1) or b_sz * noz * noy * nox == 0:
            return None
        dev = warp.device
        img_c = moving_img if moving_img.is_contiguous() else moving_img.contiguous()
        id_c = id_grid if id_grid.is_contiguous() else id_grid.contiguous()
        warp_c = warp if warp.is_contiguous() else warp.contiguous()
        if m_theta.ndim == 2:
            m_b = m_theta.unsqueeze(0).expand(b_sz, 3, 3).contiguous()
            t_b = t_theta.reshape(1, 3).expand(b_sz, 3).contiguous()
        else:
            m_b = m_theta.contiguous()
            t_b = t_theta.reshape(b_sz, 3).contiguous()

        flags = (
            (1 if padding_mode == "border" else 0)
            | ((1 if (b_img == 1 and b_sz > 1) else 0) << 1)
            | ((1 if is_identity_theta else 0) << 2)
            | ((1 if (id_c.shape[0] == 1 and b_sz > 1) else 0) << 3)
        )
        if use_mps:
            moved = torch.empty((b_sz, 1, noz, noy, nox), device=dev, dtype=torch.float32)
            d_moved_dwarp = torch.empty((b_sz, noz, noy, nox, 3), device=dev, dtype=torch.float32)
            dims_t = _cached_int4(dev, nox, noy, noz, b_sz)
            cfg_t = _cached_int4(dev, nix, niy, niz, flags)
            lib = _get_msl_lib("lncc_3d", _MSL_LNCC_3D)
            lib.affine_trilinear_warp_and_grad_3d(
                img_c, id_c, warp_c, m_b, t_b, moved, d_moved_dwarp, dims_t, cfg_t, threads=(nox, noy, noz * b_sz)
            )
            return moved, d_moved_dwarp

        fn = _get_cuda_kernel("lncc_3d", _CUDA_LNCC_3D, "affine_trilinear_warp_and_grad_3d", dev)
        if fn is None:
            return None
        moved = torch.empty((b_sz, 1, noz, noy, nox), device=dev, dtype=torch.float32)
        d_moved_dwarp = torch.empty((b_sz, noz, noy, nox, 3), device=dev, dtype=torch.float32)
        gx = _ceil_div(nox, 8)
        gy = min(_ceil_div(noy, 8), 65535)
        gz = min(_ceil_div(noz * b_sz, 4), 65535)
        fn(
            grid=(gx, gy, gz),
            block=(8, 8, 4),
            args=[
                img_c,
                id_c,
                warp_c,
                m_b,
                t_b,
                moved,
                d_moved_dwarp,
                int(nox),
                int(noy),
                int(noz),
                int(b_sz),
                int(nix),
                int(niy),
                int(niz),
                int(flags),
            ],
        )
        return moved, d_moved_dwarp


def exact_lncc_1sided_affine_warp_loss_and_grad_3d(
    moving_img: torch.Tensor,
    id_grid: torch.Tensor,
    warp: torch.Tensor,
    m_theta: torch.Tensor,
    t_theta: torch.Tensor,
    is_identity_theta: bool,
    lncc_m_c: torch.Tensor,
    lncc_safe_j_var: torch.Tensor,
    window_size: int,
    pad_ratios: Tuple[torch.Tensor, ...],
    *,
    squared: bool = True,
    lncc_j_valid: Optional[torch.Tensor] = None,
    padding_mode: str = "zeros",
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Fused ``clamp(id_grid + warp, -1, 1) @ M^T + t`` + trilinear warp + 1-sided LNCC + exact
    ``d(loss)/d(warp)`` on MPS (zero ``_Conv1x1AffineGrid`` 576 MiB transposes, zero autograd)."""
    w_res = affine_trilinear_warp_and_grad_3d(
        moving_img, id_grid, warp, m_theta, t_theta,
        is_identity_theta=is_identity_theta, padding_mode=padding_mode,
    )
    if w_res is None:
        return None
    with torch.no_grad():
        moved, d_moved_dwarp = w_res
        b_sz = moved.shape[0]

        i_mean = fused_box_mean_3d(moved, window_size, count_include_pad=False)
        f_c = moved - i_mean
        del i_mean

        sec = fused_box_mean_3d(torch.cat([f_c.square(), f_c * lncc_m_c], dim=0), window_size, count_include_pad=False)
        i_var_raw = sec[:b_sz]
        ij_cov = sec[b_sz:]
        i_var = torch.clamp(i_var_raw, min=0.0)
        safe_i_var = torch.clamp(i_var, min=1e-6)

        if squared:
            denom = safe_i_var * lncc_safe_j_var + 1e-8
            cc_raw = (ij_cov * ij_cov) / denom
            cc_metric = torch.clamp(cc_raw, min=0.0, max=1.0)
            in_clamp = ((cc_raw >= 0.0) & (cc_raw <= 1.0)).to(moved.dtype)
        else:
            sqrt_prod = torch.sqrt(safe_i_var * lncc_safe_j_var)
            denom = sqrt_prod + 1e-6
            cc_raw = ij_cov / denom
            cc_metric = torch.clamp(cc_raw, min=-1.0, max=1.0)
            in_clamp = ((cc_raw >= -1.0) & (cc_raw <= 1.0)).to(moved.dtype)

        if lncc_j_valid is not None:
            active_f = ((i_var > 1e-6) & lncc_j_valid).to(moved.dtype)
            if b_sz == 1:
                den_s = torch.sum(active_f) + 1e-8
                loss = -torch.sum(cc_metric * active_f) / den_s
                w_grad = -(active_f / den_s) * in_clamp
            else:
                num_b = (cc_metric * active_f).flatten(1).sum(dim=1)
                den_b = active_f.flatten(1).sum(dim=1) + 1e-8
                loss = -torch.sum(num_b / den_b)
                w_grad = -(active_f / den_b.view(b_sz, 1, 1, 1, 1)) * in_clamp
        else:
            n_elem = float(cc_metric[0].numel())
            loss = -torch.mean(cc_metric) if b_sz == 1 else -cc_metric.flatten(1).mean(dim=1).sum()
            w_grad = (-1.0 / n_elem) * in_clamp

        i_var_active = (i_var_raw > 1e-6).to(moved.dtype)
        if squared:
            g_cov = w_grad * (2.0 * ij_cov / denom)
            g_ivar = -w_grad * (cc_raw * lncc_safe_j_var / denom) * i_var_active
        else:
            g_cov = w_grad / denom
            g_ivar = -w_grad * (0.5 * ij_cov * lncc_safe_j_var / (denom * denom * torch.clamp(sqrt_prod, min=1e-12))) * i_var_active

        u_sec = fused_box_mean_adjoint_3d(torch.cat([g_ivar, g_cov], dim=0), window_size, pad_ratios)
        g_fc = 2.0 * u_sec[:b_sz] * f_c + u_sec[b_sz:] * lncc_m_c
        del u_sec, g_ivar, g_cov, sec, i_var_raw, i_var, safe_i_var, ij_cov, f_c, moved
        g_moved = g_fc - fused_box_mean_adjoint_3d(g_fc, window_size, pad_ratios)
        del g_fc
        grad_warp = d_moved_dwarp.mul_(g_moved.squeeze(1).unsqueeze(-1))
        return loss, grad_warp


def exact_lncc_1sided_loss_and_grad_3d(
    moving_img: torch.Tensor,
    sample_grid: torch.Tensor,
    lncc_m_c: torch.Tensor,
    lncc_safe_j_var: torch.Tensor,
    window_size: int,
    pad_ratios: Tuple[torch.Tensor, ...],
    *,
    squared: bool = True,
    lncc_j_valid: Optional[torch.Tensor] = None,
    padding_mode: str = "zeros",
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Zero-autograd, scatter-free 1-sided LNCC / CC^2 loss and exact ``d(loss)/d(sample_grid)``
    for ``greedy`` and ``batch_greedy`` (matches ``_DeterministicBoxMean`` backward to ``< 2e-6``)."""
    with torch.no_grad():
        moved, d_moved_dgrid = fused_trilinear_warp_and_grad_3d(moving_img, sample_grid, padding_mode=padding_mode)
        b_sz = moved.shape[0]
        i_mean = fused_box_mean_3d(moved, window_size, count_include_pad=False)
        f_c = moved - i_mean
        del i_mean

        sec = fused_box_mean_3d(torch.cat([f_c.square(), f_c * lncc_m_c], dim=0), window_size, count_include_pad=False)
        i_var_raw = sec[:b_sz]
        ij_cov = sec[b_sz:]
        i_var = torch.clamp(i_var_raw, min=0.0)
        safe_i_var = torch.clamp(i_var, min=1e-6)

        if squared:
            denom = safe_i_var * lncc_safe_j_var + 1e-8
            cc_raw = (ij_cov * ij_cov) / denom
            cc_metric = torch.clamp(cc_raw, min=0.0, max=1.0)
            in_clamp = ((cc_raw >= 0.0) & (cc_raw <= 1.0)).to(moved.dtype)
        else:
            sqrt_prod = torch.sqrt(safe_i_var * lncc_safe_j_var)
            denom = sqrt_prod + 1e-6
            cc_raw = ij_cov / denom
            cc_metric = torch.clamp(cc_raw, min=-1.0, max=1.0)
            in_clamp = ((cc_raw >= -1.0) & (cc_raw <= 1.0)).to(moved.dtype)

        if lncc_j_valid is not None:
            active_f = ((i_var > 1e-6) & lncc_j_valid).to(moved.dtype)
            if b_sz == 1:
                den_s = torch.sum(active_f) + 1e-8
                loss = -torch.sum(cc_metric * active_f) / den_s
                w_grad = -(active_f / den_s) * in_clamp
            else:
                num_b = (cc_metric * active_f).flatten(1).sum(dim=1)
                den_b = active_f.flatten(1).sum(dim=1) + 1e-8
                loss = -torch.sum(num_b / den_b)
                w_grad = -(active_f / den_b.view(b_sz, 1, 1, 1, 1)) * in_clamp
        else:
            n_elem = float(cc_metric[0].numel())
            loss = -torch.mean(cc_metric) if b_sz == 1 else -cc_metric.flatten(1).mean(dim=1).sum()
            w_grad = (-1.0 / n_elem) * in_clamp

        i_var_active = (i_var_raw > 1e-6).to(moved.dtype)
        if squared:
            g_cov = w_grad * (2.0 * ij_cov / denom)
            g_ivar = -w_grad * (cc_raw * lncc_safe_j_var / denom) * i_var_active
        else:
            g_cov = w_grad / denom
            g_ivar = -w_grad * (0.5 * ij_cov * lncc_safe_j_var / (denom * denom * torch.clamp(sqrt_prod, min=1e-12))) * i_var_active

        u_sec = fused_box_mean_adjoint_3d(torch.cat([g_ivar, g_cov], dim=0), window_size, pad_ratios)
        g_fc = 2.0 * u_sec[:b_sz] * f_c + u_sec[b_sz:] * lncc_m_c
        del u_sec, g_ivar, g_cov, sec, i_var_raw, i_var, safe_i_var, ij_cov, f_c
        g_moved = g_fc - fused_box_mean_adjoint_3d(g_fc, window_size, pad_ratios)
        del g_fc
        grad_grid = d_moved_dgrid.mul_(g_moved.squeeze(1).unsqueeze(-1))
        return loss, grad_grid


class BatchedLNCC3DFunction(torch.autograd.Function):
    """Differentiable, scatter-free 3-D Batch LNCC (``cc``) and ``CC^2`` (``cc2``) evaluator
    against precomputed fixed ``(lncc_m_c, lncc_safe_j_var)``, returning ``(B,)`` losses."""

    @staticmethod
    def forward(
        ctx,
        moving_5d: torch.Tensor,
        lncc_m_c: torch.Tensor,
        lncc_safe_j_var: torch.Tensor,
        window_size: int,
        squared: bool = True,
        var_floor: float = 1e-6,
        lncc_j_valid: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mv = moving_5d.to(torch.float32)
        b_sz = int(mv.shape[0])
        ws = int(window_size)
        fl = max(float(var_floor), 1e-6)

        i_mean = fused_box_mean_3d(mv, ws, count_include_pad=False)
        f_c = mv - i_mean
        del i_mean

        sec = fused_box_mean_3d(torch.cat([f_c.square(), f_c * lncc_m_c], dim=0), ws, count_include_pad=False)
        i_var_raw = sec[:b_sz]
        ij_cov = sec[b_sz:]
        i_var = torch.clamp(i_var_raw, min=0.0)
        safe_i_var = torch.clamp(i_var, min=fl)

        if squared:
            denom = safe_i_var * lncc_safe_j_var + 1e-8
            cc_raw = (ij_cov * ij_cov) / denom
            cc_metric = torch.clamp(cc_raw, min=0.0, max=1.0)
        else:
            sqrt_prod = torch.sqrt(safe_i_var * lncc_safe_j_var)
            denom = sqrt_prod + 1e-6
            cc_raw = ij_cov / denom
            cc_metric = torch.clamp(cc_raw, min=-1.0, max=1.0)

        if lncc_j_valid is not None:
            active_f = ((i_var > fl) & lncc_j_valid).to(torch.float32)
            num_b = (cc_metric * active_f).flatten(1).sum(dim=1)
            den_b = active_f.flatten(1).sum(dim=1) + 1e-8
            losses = -(num_b / den_b)
        else:
            losses = -cc_metric.flatten(1).mean(dim=1)

        if ctx.needs_input_grad[0]:
            if lncc_j_valid is not None:
                ctx.save_for_backward(f_c, i_var_raw, ij_cov, lncc_m_c, lncc_safe_j_var, lncc_j_valid.to(torch.uint8))
                ctx.has_valid = True
            else:
                ctx.save_for_backward(f_c, i_var_raw, ij_cov, lncc_m_c, lncc_safe_j_var)
                ctx.has_valid = False
            ctx.ws = ws
            ctx.squared = bool(squared)
            ctx.fl = fl
            ctx.orig_dtype = moving_5d.dtype
        return losses.to(moving_5d.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None
        from .losses.cross_correlation import _get_window_count_views

        if ctx.has_valid:
            f_c, i_var_raw, ij_cov, lncc_m_c, lncc_safe_j_var, valid_u8 = ctx.saved_tensors
            lncc_j_valid = valid_u8 > 0
        else:
            f_c, i_var_raw, ij_cov, lncc_m_c, lncc_safe_j_var = ctx.saved_tensors
            lncc_j_valid = None

        b_sz = int(f_c.shape[0])
        sp_shape = tuple(int(s) for s in f_c.shape[2:])
        _, _, pad_ratios = _get_window_count_views(sp_shape, ctx.ws, f_c.device, torch.float32)
        fl = ctx.fl
        i_var = torch.clamp(i_var_raw, min=0.0)
        safe_i_var = torch.clamp(i_var, min=fl)
        go = grad_output.to(torch.float32).view(b_sz, 1, 1, 1, 1)

        if ctx.squared:
            denom = safe_i_var * lncc_safe_j_var + 1e-8
            cc_raw = (ij_cov * ij_cov) / denom
            in_clamp = ((cc_raw >= 0.0) & (cc_raw <= 1.0)).to(torch.float32)
        else:
            sqrt_prod = torch.sqrt(safe_i_var * lncc_safe_j_var)
            denom = sqrt_prod + 1e-6
            cc_raw = ij_cov / denom
            in_clamp = ((cc_raw >= -1.0) & (cc_raw <= 1.0)).to(torch.float32)

        if lncc_j_valid is not None:
            active_f = ((i_var > fl) & lncc_j_valid).to(torch.float32)
            den_b = active_f.flatten(1).sum(dim=1) + 1e-8
            w_grad = -(active_f / den_b.view(b_sz, 1, 1, 1, 1)) * in_clamp * go
        else:
            n_elem = float(f_c[0].numel())
            w_grad = (-1.0 / n_elem) * in_clamp * go

        i_act = (i_var_raw > fl).to(torch.float32)
        if ctx.squared:
            g_cov = w_grad * (2.0 * ij_cov / denom)
            g_ivar = -w_grad * (cc_raw * lncc_safe_j_var / denom) * i_act
        else:
            g_cov = w_grad / denom
            g_ivar = (
                -w_grad
                * (0.5 * ij_cov * lncc_safe_j_var / (denom * denom * torch.clamp(sqrt_prod, min=1e-12)))
                * i_act
            )

        u_sec = fused_box_mean_adjoint_3d(torch.cat([g_ivar, g_cov], dim=0), ctx.ws, pad_ratios)
        g_fc = 2.0 * u_sec[:b_sz] * f_c + u_sec[b_sz:] * lncc_m_c
        g_moved = g_fc - fused_box_mean_adjoint_3d(g_fc, ctx.ws, pad_ratios)
        return g_moved.to(ctx.orig_dtype), None, None, None, None, None, None


def exact_lncc_2sided_loss_and_grad_3d(
    i_img: torch.Tensor,
    grid_i: torch.Tensor,
    j_img: torch.Tensor,
    grid_j: torch.Tensor,
    window_size: int,
    pad_ratios: Tuple[torch.Tensor, ...],
    *,
    squared: bool = True,
    in_bounds_mask: Optional[torch.Tensor] = None,
    padding_mode: str = "zeros",
    return_per_batch_loss: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-autograd, scatter-free symmetric 2-sided LNCC / CC^2 loss and exact
    ``(d_loss/d_grid_i, d_loss/d_grid_j)`` for ``syn`` and ``batch_syn``."""
    with torch.no_grad():
        i_mid, di_dgrid = fused_trilinear_warp_and_grad_3d(i_img, grid_i, padding_mode=padding_mode)
        j_mid, dj_dgrid = fused_trilinear_warp_and_grad_3d(j_img, grid_j, padding_mode=padding_mode)
        b_sz = i_mid.shape[0]

        m1 = fused_box_mean_3d(torch.cat([i_mid, j_mid], dim=0), window_size, count_include_pad=False)
        f_c = i_mid - m1[:b_sz]
        m_c = j_mid - m1[b_sz:]
        del m1, i_mid, j_mid

        sec = fused_box_mean_3d(
            torch.cat([f_c.square(), m_c.square(), f_c * m_c], dim=0),
            window_size,
            count_include_pad=False,
        )
        ivar_raw = sec[:b_sz]
        jvar_raw = sec[b_sz : 2 * b_sz]
        ij_cov = sec[2 * b_sz :]
        ivar = torch.clamp(ivar_raw, min=0.0)
        jvar = torch.clamp(jvar_raw, min=0.0)
        s_i = torch.clamp(ivar, min=1e-6)
        s_j = torch.clamp(jvar, min=1e-6)

        if squared:
            denom = s_i * s_j + 1e-8
            cc_raw = (ij_cov * ij_cov) / denom
            cc_metric = torch.clamp(cc_raw, min=0.0, max=1.0)
            in_clamp = ((cc_raw >= 0.0) & (cc_raw <= 1.0)).to(f_c.dtype)
        else:
            sqrt_prod = torch.sqrt(s_i * s_j)
            denom = sqrt_prod + 1e-6
            cc_raw = ij_cov / denom
            cc_metric = torch.clamp(cc_raw, min=-1.0, max=1.0)
            in_clamp = ((cc_raw >= -1.0) & (cc_raw <= 1.0)).to(f_c.dtype)

        if in_bounds_mask is not None:
            m_b = in_bounds_mask.expand_as(ivar) if in_bounds_mask.dim() == 5 else in_bounds_mask.unsqueeze(1).expand_as(ivar)
            active_f = ((ivar > 1e-6) & (jvar > 1e-6) & (m_b > 0.5)).to(f_c.dtype)
            if b_sz == 1:
                den_s = torch.sum(active_f) + 1e-8
                loss_b = -torch.sum(cc_metric * active_f) / den_s
                loss = loss_b.unsqueeze(0) if return_per_batch_loss else loss_b
                w_grad = -(active_f / den_s) * in_clamp
            else:
                num_b = (cc_metric * active_f).flatten(1).sum(dim=1)
                den_b = active_f.flatten(1).sum(dim=1) + 1e-8
                loss_vec = -(num_b / den_b)
                loss = loss_vec if return_per_batch_loss else torch.sum(loss_vec)
                w_grad = -(active_f / den_b.view(b_sz, 1, 1, 1, 1)) * in_clamp
        else:
            n_elem = float(cc_metric[0].numel())
            if b_sz == 1:
                loss_b = -torch.mean(cc_metric)
                loss = loss_b.unsqueeze(0) if return_per_batch_loss else loss_b
            else:
                loss_vec = -cc_metric.flatten(1).mean(dim=1)
                loss = loss_vec if return_per_batch_loss else loss_vec.sum()
            w_grad = (-1.0 / n_elem) * in_clamp

        i_act = (ivar_raw > 1e-6).to(f_c.dtype)
        j_act = (jvar_raw > 1e-6).to(f_c.dtype)
        if squared:
            g_cov = w_grad * (2.0 * ij_cov / denom)
            g_ivar = -w_grad * (cc_raw * s_j / denom) * i_act
            g_jvar = -w_grad * (cc_raw * s_i / denom) * j_act
        else:
            g_cov = w_grad / denom
            inv_d = 0.5 * ij_cov / (denom * denom * torch.clamp(sqrt_prod, min=1e-12))
            g_ivar = -w_grad * (inv_d * s_j) * i_act
            g_jvar = -w_grad * (inv_d * s_i) * j_act

        u_sec = fused_box_mean_adjoint_3d(torch.cat([g_ivar, g_jvar, g_cov], dim=0), window_size, pad_ratios)
        g_fc = 2.0 * u_sec[:b_sz] * f_c + u_sec[2 * b_sz :] * m_c
        g_mc = 2.0 * u_sec[b_sz : 2 * b_sz] * m_c + u_sec[2 * b_sz :] * f_c
        del u_sec, sec, ivar_raw, jvar_raw, ivar, jvar, s_i, s_j, ij_cov, f_c, m_c

        u_m1 = fused_box_mean_adjoint_3d(torch.cat([g_fc, g_mc], dim=0), window_size, pad_ratios)
        g_i = g_fc - u_m1[:b_sz]
        g_j = g_mc - u_m1[b_sz:]
        del g_fc, g_mc, u_m1

        grad_grid_i = di_dgrid.mul_(g_i.squeeze(1).unsqueeze(-1))
        grad_grid_j = dj_dgrid.mul_(g_j.squeeze(1).unsqueeze(-1))
        return loss, grad_grid_i, grad_grid_j


# ==============================================================================
# 3. Register-Local 8-Corner GenericLabel Resampling (O(1) in #labels, ~1.5 ms)
# ==============================================================================

_MSL_GENERICLABEL_3D = """
#include <metal_stdlib>
using namespace metal;

kernel void genericlabel_8corner_3d(
    device const float* vol [[buffer(0)]],
    device const float* cidx [[buffer(1)]],
    device float* out_lbl [[buffer(2)]],
    constant int4& dims [[buffer(3)]],
    constant float4& cfg [[buffer(4)]],
    uint gid [[thread_position_in_grid]]
) {
    // vol: (Nz, Ny, Nx), cidx: (N_pts, 3) continuous (cx, cy, cz)
    int n_pts = dims.w;
    if (int(gid) >= n_pts) return;
    int nx = dims.x, ny = dims.y, nz = dims.z;
    float def_val = cfg.x;

    device const float* cp = cidx + long(gid) * 3;
    float cx = cp[0], cy = cp[1], cz = cp[2];
    if (cx < -0.50001f || cx >= float(nx) - 0.50001f ||
        cy < -0.50001f || cy >= float(ny) - 0.50001f ||
        cz < -0.50001f || cz >= float(nz) - 0.50001f) {
        out_lbl[gid] = def_val;
        return;
    }

    float cxc = clamp(cx, 0.0f, float(nx - 1));
    float cyc = clamp(cy, 0.0f, float(ny - 1));
    float czc = clamp(cz, 0.0f, float(nz - 1));

    int x0 = int(floor(cxc)), x1 = min(x0 + 1, nx - 1);
    int y0 = int(floor(cyc)), y1 = min(y0 + 1, ny - 1);
    int z0 = int(floor(czc)), z1 = min(z0 + 1, nz - 1);

    float fx = cxc - float(x0);
    float fy = cyc - float(y0);
    float fz = czc - float(z0);

    long sy = nx;
    long sz = long(nx) * ny;

    // Exact same corner traversal order as _sample_field_itk: dx in (0,1), dy in (0,1), dz in (0,1)
    float l8[8];
    float w8[8];
    int k = 0;
    for (int dx = 0; dx <= 1; ++dx) {
        int ix = (dx == 0) ? x0 : x1;
        float wx = (dx == 0) ? (1.0f - fx) : fx;
        for (int dy = 0; dy <= 1; ++dy) {
            int iy = (dy == 0) ? y0 : y1;
            float wy = (dy == 0) ? (1.0f - fy) : fy;
            for (int dz = 0; dz <= 1; ++dz) {
                int iz = (dz == 0) ? z0 : z1;
                float wz = (dz == 0) ? (1.0f - fz) : fz;
                l8[k] = vol[long(iz) * sz + long(iy) * sy + ix];
                w8[k] = wx * wy * wz;
                ++k;
            }
        }
    }

    float best_score = -1.0f;
    float best_lbl = l8[0];
    for (int i = 0; i < 8; ++i) {
        float sc = 0.0f;
        float li = l8[i];
        for (int j = 0; j < 8; ++j) {
            if (l8[j] == li) sc += w8[j];
        }
        if (sc > best_score) {
            best_score = sc;
            best_lbl = li;
        }
    }
    out_lbl[gid] = best_lbl;
}
"""


_CUDA_GENERICLABEL_3D = r"""
extern "C" __global__ void genericlabel_8corner_3d(
    const float* __restrict__ vol,
    const float* __restrict__ cidx,
    float* __restrict__ out_lbl,
    int nx,
    int ny,
    int nz,
    int n_pts,
    double def_val_d
) {
    float def_val = (float)def_val_d;
    long long sy = nx;
    long long sz = (long long)nx * ny;

    for (int gid = blockIdx.x * blockDim.x + threadIdx.x; gid < n_pts; gid += gridDim.x * blockDim.x) {
        const float* cp = cidx + (long long)gid * 3LL;
        float cx = cp[0], cy = cp[1], cz = cp[2];
        if (cx < -0.50001f || cx >= (float)nx - 0.50001f ||
            cy < -0.50001f || cy >= (float)ny - 0.50001f ||
            cz < -0.50001f || cz >= (float)nz - 0.50001f) {
            out_lbl[gid] = def_val;
            continue;
        }

        float cxc = fminf(fmaxf(cx, 0.0f), (float)(nx - 1));
        float cyc = fminf(fmaxf(cy, 0.0f), (float)(ny - 1));
        float czc = fminf(fmaxf(cz, 0.0f), (float)(nz - 1));

        int x0 = (int)floorf(cxc), x1 = x0 + 1 < nx - 1 ? x0 + 1 : nx - 1;
        int y0 = (int)floorf(cyc), y1 = y0 + 1 < ny - 1 ? y0 + 1 : ny - 1;
        int z0 = (int)floorf(czc), z1 = z0 + 1 < nz - 1 ? z0 + 1 : nz - 1;

        float fx = cxc - (float)x0;
        float fy = cyc - (float)y0;
        float fz = czc - (float)z0;

        float l8[8];
        float w8[8];
        int k = 0;
        for (int dx = 0; dx <= 1; ++dx) {
            int ix = (dx == 0) ? x0 : x1;
            float wx = (dx == 0) ? (1.0f - fx) : fx;
            for (int dy = 0; dy <= 1; ++dy) {
                int iy = (dy == 0) ? y0 : y1;
                float wy = (dy == 0) ? (1.0f - fy) : fy;
                for (int dz = 0; dz <= 1; ++dz) {
                    int iz = (dz == 0) ? z0 : z1;
                    float wz = (dz == 0) ? (1.0f - fz) : fz;
                    l8[k] = vol[(long long)iz * sz + (long long)iy * sy + ix];
                    w8[k] = wx * wy * wz;
                    ++k;
                }
            }
        }

        float best_score = -1.0f;
        float best_lbl = l8[0];
        for (int i = 0; i < 8; ++i) {
            float sc = 0.0f;
            float li = l8[i];
            for (int j = 0; j < 8; ++j) {
                if (l8[j] == li) sc += w8[j];
            }
            if (sc > best_score) {
                best_score = sc;
                best_lbl = li;
            }
        }
        out_lbl[gid] = best_lbl;
    }
}
"""


def fused_genericlabel_8corner_3d(
    vol_zyx: torch.Tensor,
    cidx_xyz: torch.Tensor,
    defaultvalue: float = 0.0,
) -> Optional[torch.Tensor]:
    """Single-pass register-only 8-corner trilinear label voting on MPS and CUDA NVRTC."""
    if (
        vol_zyx.ndim != 3
        or cidx_xyz.ndim != 2
        or cidx_xyz.shape[1] != 3
        or vol_zyx.dtype != torch.float32
        or cidx_xyz.dtype != torch.float32
    ):
        return None
    use_mps = has_mps_shader_backend(vol_zyx.device)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(vol_zyx.device)
    if not (use_mps or use_cuda):
        return None
    nz, ny, nx = vol_zyx.shape
    n_pts = int(cidx_xyz.shape[0])
    if n_pts == 0:
        return torch.empty((0,), device=vol_zyx.device, dtype=torch.float32)

    vol_c = vol_zyx if vol_zyx.is_contiguous() else vol_zyx.contiguous()
    cidx_c = cidx_xyz if cidx_xyz.is_contiguous() else cidx_xyz.contiguous()
    dev = vol_c.device
    if use_mps:
        out = torch.empty((n_pts,), device=dev, dtype=torch.float32)
        dims_t = torch.tensor([nx, ny, nz, n_pts], device=dev, dtype=torch.int32)
        cfg_t = torch.tensor([float(defaultvalue), 0.0, 0.0, 0.0], device=dev, dtype=torch.float32)
        lib = _get_msl_lib("genericlabel_3d", _MSL_GENERICLABEL_3D)
        lib.genericlabel_8corner_3d(vol_c, cidx_c, out, dims_t, cfg_t, threads=(n_pts, 1, 1))
        return out

    fn = _get_cuda_kernel("genericlabel_3d", _CUDA_GENERICLABEL_3D, "genericlabel_8corner_3d", dev)
    if fn is None:
        return None
    out = torch.empty((n_pts,), device=dev, dtype=torch.float32)
    gx = min(_ceil_div(n_pts, 256), 1_048_576)
    fn(
        grid=(gx, 1, 1),
        block=(256, 1, 1),
        args=[vol_c, cidx_c, out, int(nx), int(ny), int(nz), int(n_pts), float(defaultvalue)],
    )
    return out


# ==============================================================================
# 4. Fused Register-Parzen Mattes MI Histogram & Gradient (Zero [M, K, S] DRAM)
# ==============================================================================

_MSL_PARZEN_MI_3D = """
#include <metal_stdlib>
using namespace metal;

kernel void parzen_joint_hist_det_blocks_3d(
    device const float* mv_vals [[buffer(0)]],
    device const int* fi_idx4 [[buffer(1)]],
    device const float* fi_w4 [[buffer(2)]],
    device const float* pt_weights [[buffer(3)]],
    device float* joint_blocks [[buffer(4)]],
    constant int4& dims [[buffer(5)]],
    constant float4& cfg [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    // Deterministic zero-atomic block reduction matching get_4tap_splines + BatchedMattesMIFunction:
    // gid.x = blk in [0, n_blocks), gid.y = m in [0, m_poses)
    // dims = (n_samp, m_poses, num_bins | (flags << 16), block_sz), cfg = (min_val, max_val, scale, pad)
    // flags bit 0: per_frame_fixed (fi_idx4/fi_w4 indexed by m * n_samp + s)
    // flags bit 1: has_pt_weights (pt_weights indexed by (w_bcast ? 0 : m * n_samp) + s)
    // flags bit 2: pt_weights_bcast
    int n_samp = dims.x;
    int m_poses = dims.y;
    int k_bins = dims.z & 0xFFFF;
    int flags = (dims.z >> 16) & 0xFF;
    int block_sz = dims.w;
    int n_blocks = (n_samp + block_sz - 1) / block_sz;
    int blk = int(gid.x);
    int m = int(gid.y);
    if (blk >= n_blocks || m >= m_poses) return;

    float min_v = cfg.x;
    float max_v = cfg.y;
    float scale_bin = cfg.z;
    float pad = cfg.w;
    bool per_frame_fi = (flags & 1) != 0;
    bool has_pw = (flags & 2) != 0;
    bool pw_bcast = (flags & 4) != 0;

    long kk = long(k_bins) * k_bins;
    device float* h_out = joint_blocks + (long(m) * n_blocks + blk) * kk;
    for (long idx = 0; idx < kk; ++idx) {
        h_out[idx] = 0.0f;
    }

    int s_start = blk * block_sz;
    int s_end = min(s_start + block_sz, n_samp);
    device const float* mv_row = mv_vals + long(m) * n_samp;
    long fi_base = per_frame_fi ? (long(m) * n_samp * 4) : 0L;
    long pw_base = (has_pw && !pw_bcast) ? (long(m) * n_samp) : 0L;

    for (int s = s_start; s < s_end; ++s) {
        float raw_x = mv_row[s];
        if (!isfinite(raw_x)) continue;
        float pw = has_pw ? pt_weights[pw_base + s] : 1.0f;
        if (pw == 0.0f) continue;

        float v_clean = clamp(raw_x, min_v, max_v);
        float u = pad + (v_clean - min_v) * scale_bin;
        int k0 = int(floor(u));
        float d = u - float(k0);
        float omd = 1.0f - d;

        int b0 = clamp(k0 - 1, 0, k_bins - 1);
        int b1 = clamp(k0,     0, k_bins - 1);
        int b2 = clamp(k0 + 1, 0, k_bins - 1);
        int b3 = clamp(k0 + 2, 0, k_bins - 1);

        float w0 = (1.0f / 6.0f) * omd * omd * omd;
        float w1 = (2.0f / 3.0f) - d * d + 0.5f * d * d * d;
        float w2 = (1.0f / 6.0f) + 0.5f * d + 0.5f * d * d - 0.5f * d * d * d;
        float w3 = (1.0f / 6.0f) * d * d * d;

        device const int* f_i = fi_idx4 + fi_base + long(s) * 4;
        device const float* f_w = fi_w4 + fi_base + long(s) * 4;
        int fi0 = f_i[0], fi1 = f_i[1], fi2 = f_i[2], fi3 = f_i[3];
        float fw0 = f_w[0] * pw, fw1 = f_w[1] * pw, fw2 = f_w[2] * pw, fw3 = f_w[3] * pw;

        int mb[4] = {b0, b1, b2, b3};
        float mw[4] = {w0, w1, w2, w3};
        for (int r = 0; r < 4; ++r) {
            float wr = mw[r];
            device float* row_p = h_out + mb[r] * k_bins;
            row_p[fi0] += wr * fw0;
            row_p[fi1] += wr * fw1;
            row_p[fi2] += wr * fw2;
            row_p[fi3] += wr * fw3;
        }
    }
}

kernel void parzen_mi_grad_mv_3d(
    device const float* mv_vals [[buffer(0)]],
    device const int* fi_idx4 [[buffer(1)]],
    device const float* fi_w4 [[buffer(2)]],
    device const float* pt_weights [[buffer(3)]],
    device const float* m_mat [[buffer(4)]],
    device float* grad_mv [[buffer(5)]],
    constant int4& dims [[buffer(6)]],
    constant float4& cfg [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int s = int(gid.x);
    int m = int(gid.y);
    int n_samp = dims.x;
    int m_poses = dims.y;
    int k_bins = dims.z & 0xFFFF;
    int flags = (dims.z >> 16) & 0xFF;
    if (s >= n_samp || m >= m_poses) return;

    float min_v = cfg.x;
    float max_v = cfg.y;
    float scale_bin = cfg.z;
    float pad = cfg.w;
    bool per_frame_fi = (flags & 1) != 0;
    bool has_pw = (flags & 2) != 0;
    bool pw_bcast = (flags & 4) != 0;

    float raw_x = mv_vals[long(m) * n_samp + s];
    if (!isfinite(raw_x) || raw_x < min_v || raw_x > max_v) {
        grad_mv[long(m) * n_samp + s] = 0.0f;
        return;
    }
    float pw = has_pw ? pt_weights[(pw_bcast ? 0L : long(m) * n_samp) + s] : 1.0f;
    if (pw == 0.0f) {
        grad_mv[long(m) * n_samp + s] = 0.0f;
        return;
    }

    float u = pad + (raw_x - min_v) * scale_bin;
    int k0 = int(floor(u));
    float d = u - float(k0);
    float omd = 1.0f - d;

    int mb[4] = {
        clamp(k0 - 1, 0, k_bins - 1),
        clamp(k0,     0, k_bins - 1),
        clamp(k0 + 1, 0, k_bins - 1),
        clamp(k0 + 2, 0, k_bins - 1)
    };
    float dw[4] = {
        -0.5f * omd * omd,
        -2.0f * d + 1.5f * d * d,
        0.5f + d - 1.5f * d * d,
        0.5f * d * d
    };

    long fi_base = per_frame_fi ? (long(m) * n_samp * 4) : 0L;
    device const int* f_i = fi_idx4 + fi_base + long(s) * 4;
    device const float* f_w = fi_w4 + fi_base + long(s) * 4;
    int fi0 = f_i[0], fi1 = f_i[1], fi2 = f_i[2], fi3 = f_i[3];
    float fw0 = f_w[0], fw1 = f_w[1], fw2 = f_w[2], fw3 = f_w[3];
    device const float* m_base = m_mat + long(m) * k_bins * k_bins;

    float acc = 0.0f;
    for (int r = 0; r < 4; ++r) {
        device const float* row_p = m_base + mb[r] * k_bins;
        float g_bin = row_p[fi0] * fw0 + row_p[fi1] * fw1 + row_p[fi2] * fw2 + row_p[fi3] * fw3;
        acc += g_bin * dw[r];
    }
    grad_mv[long(m) * n_samp + s] = acc * scale_bin * pw;
}

kernel void parzen_joint_hist_2sided_det_blocks_3d(
    device const float* i_vals [[buffer(0)]],
    device const float* j_vals [[buffer(1)]],
    device const float* mask_vals [[buffer(2)]],
    device float* joint_blocks [[buffer(3)]],
    constant int4& dims [[buffer(4)]],
    constant float4& cfg [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    // Symmetric 2-sided register-Parzen joint histogram (for SyN & batch_syn):
    // dims = (n_samp, b_sz, k_bins | (has_mask << 16), block_sz)
    int n_samp = dims.x;
    int b_sz = dims.y;
    int k_bins = dims.z & 0xFFFF;
    bool has_mask = ((dims.z >> 16) & 1) != 0;
    int block_sz = dims.w;
    int n_blocks = (n_samp + block_sz - 1) / block_sz;
    int blk = int(gid.x);
    int b = int(gid.y);
    if (blk >= n_blocks || b >= b_sz) return;

    float min_v = cfg.x;
    float max_v = cfg.y;
    float scale_bin = cfg.z;
    float pad = cfg.w;

    long kk = long(k_bins) * k_bins;
    device float* h_out = joint_blocks + (long(b) * n_blocks + blk) * kk;
    for (long idx = 0; idx < kk; ++idx) h_out[idx] = 0.0f;

    int s_start = blk * block_sz;
    int s_end = min(s_start + block_sz, n_samp);
    long base = long(b) * n_samp;

    for (int s = s_start; s < s_end; ++s) {
        if (has_mask && mask_vals[base + s] <= 0.5f) continue;
        float rx = i_vals[base + s];
        float ry = j_vals[base + s];
        if (!isfinite(rx) || !isfinite(ry)) continue;

        float ux = pad + (clamp(rx, min_v, max_v) - min_v) * scale_bin;
        int kx = int(floor(ux));
        float dx = ux - float(kx), omdx = 1.0f - dx;
        int bx[4] = {
            clamp(kx - 1, 0, k_bins - 1), clamp(kx, 0, k_bins - 1),
            clamp(kx + 1, 0, k_bins - 1), clamp(kx + 2, 0, k_bins - 1)
        };
        float wx[4] = {
            (1.0f / 6.0f) * omdx * omdx * omdx,
            (2.0f / 3.0f) - dx * dx + 0.5f * dx * dx * dx,
            (1.0f / 6.0f) + 0.5f * dx + 0.5f * dx * dx - 0.5f * dx * dx * dx,
            (1.0f / 6.0f) * dx * dx * dx
        };

        float uy = pad + (clamp(ry, min_v, max_v) - min_v) * scale_bin;
        int ky = int(floor(uy));
        float dy = uy - float(ky), omdy = 1.0f - dy;
        int by0 = clamp(ky - 1, 0, k_bins - 1), by1 = clamp(ky, 0, k_bins - 1);
        int by2 = clamp(ky + 1, 0, k_bins - 1), by3 = clamp(ky + 2, 0, k_bins - 1);
        float wy0 = (1.0f / 6.0f) * omdy * omdy * omdy;
        float wy1 = (2.0f / 3.0f) - dy * dy + 0.5f * dy * dy * dy;
        float wy2 = (1.0f / 6.0f) + 0.5f * dy + 0.5f * dy * dy - 0.5f * dy * dy * dy;
        float wy3 = (1.0f / 6.0f) * dy * dy * dy;

        for (int r = 0; r < 4; ++r) {
            float wr = wx[r];
            device float* row_p = h_out + bx[r] * k_bins;
            row_p[by0] += wr * wy0;
            row_p[by1] += wr * wy1;
            row_p[by2] += wr * wy2;
            row_p[by3] += wr * wy3;
        }
    }
}

kernel void parzen_mi_grad_2sided_3d(
    device const float* i_vals [[buffer(0)]],
    device const float* j_vals [[buffer(1)]],
    device const float* mask_vals [[buffer(2)]],
    device const float* m_mat [[buffer(3)]],
    device float* grad_i [[buffer(4)]],
    device float* grad_j [[buffer(5)]],
    constant int4& dims [[buffer(6)]],
    constant float4& cfg [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int s = int(gid.x);
    int b = int(gid.y);
    int n_samp = dims.x;
    int b_sz = dims.y;
    int k_bins = dims.z & 0xFFFF;
    bool has_mask = ((dims.z >> 16) & 1) != 0;
    if (s >= n_samp || b >= b_sz) return;

    long p = long(b) * n_samp + s;
    if (has_mask && mask_vals[p] <= 0.5f) {
        grad_i[p] = 0.0f;
        grad_j[p] = 0.0f;
        return;
    }

    float min_v = cfg.x, max_v = cfg.y, scale_bin = cfg.z, pad = cfg.w;
    float rx = i_vals[p], ry = j_vals[p];
    if (!isfinite(rx) || !isfinite(ry)) {
        grad_i[p] = 0.0f;
        grad_j[p] = 0.0f;
        return;
    }

    bool in_x = (rx >= min_v && rx <= max_v);
    bool in_y = (ry >= min_v && ry <= max_v);
    float ux = pad + (clamp(rx, min_v, max_v) - min_v) * scale_bin;
    int kx = int(floor(ux));
    float dx = ux - float(kx), omdx = 1.0f - dx;
    int bx[4] = {
        clamp(kx - 1, 0, k_bins - 1), clamp(kx, 0, k_bins - 1),
        clamp(kx + 1, 0, k_bins - 1), clamp(kx + 2, 0, k_bins - 1)
    };
    float wx[4] = {
        (1.0f / 6.0f) * omdx * omdx * omdx,
        (2.0f / 3.0f) - dx * dx + 0.5f * dx * dx * dx,
        (1.0f / 6.0f) + 0.5f * dx + 0.5f * dx * dx - 0.5f * dx * dx * dx,
        (1.0f / 6.0f) * dx * dx * dx
    };
    float dwx[4] = {
        -0.5f * omdx * omdx, -2.0f * dx + 1.5f * dx * dx,
        0.5f + dx - 1.5f * dx * dx, 0.5f * dx * dx
    };

    float uy = pad + (clamp(ry, min_v, max_v) - min_v) * scale_bin;
    int ky = int(floor(uy));
    float dy = uy - float(ky), omdy = 1.0f - dy;
    int by0 = clamp(ky - 1, 0, k_bins - 1), by1 = clamp(ky, 0, k_bins - 1);
    int by2 = clamp(ky + 1, 0, k_bins - 1), by3 = clamp(ky + 2, 0, k_bins - 1);
    float wy0 = (1.0f / 6.0f) * omdy * omdy * omdy;
    float wy1 = (2.0f / 3.0f) - dy * dy + 0.5f * dy * dy * dy;
    float wy2 = (1.0f / 6.0f) + 0.5f * dy + 0.5f * dy * dy - 0.5f * dy * dy * dy;
    float wy3 = (1.0f / 6.0f) * dy * dy * dy;
    float dwy0 = -0.5f * omdy * omdy, dwy1 = -2.0f * dy + 1.5f * dy * dy;
    float dwy2 = 0.5f + dy - 1.5f * dy * dy, dwy3 = 0.5f * dy * dy;

    device const float* m_base = m_mat + long(b) * k_bins * k_bins;
    float gi_acc = 0.0f, gj_acc = 0.0f;
    for (int r = 0; r < 4; ++r) {
        device const float* row_p = m_base + bx[r] * k_bins;
        float m0 = row_p[by0], m1 = row_p[by1], m2 = row_p[by2], m3 = row_p[by3];
        gi_acc += dwx[r] * (m0 * wy0 + m1 * wy1 + m2 * wy2 + m3 * wy3);
        gj_acc += wx[r] * (m0 * dwy0 + m1 * dwy1 + m2 * dwy2 + m3 * dwy3);
    }
    grad_i[p] = in_x ? (gi_acc * scale_bin) : 0.0f;
    grad_j[p] = in_y ? (gj_acc * scale_bin) : 0.0f;
}
"""


_CUDA_PARZEN_MI_3D = r"""
__device__ inline bool parzen_isfinite_f32(float x) {
    union { float f; unsigned int u; } bits;
    bits.f = x;
    return (bits.u & 0x7f800000u) != 0x7f800000u;
}

__device__ inline int parzen_clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ inline float parzen_clamp_f(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

extern "C" __global__ void parzen_joint_hist_det_blocks_3d(
    const float* __restrict__ mv_vals,
    const int* __restrict__ fi_idx4,
    const float* __restrict__ fi_w4,
    const float* __restrict__ pt_weights,
    float* __restrict__ joint_blocks,
    int n_samp,
    int m_poses,
    int k_bins_and_flags,
    int block_sz,
    double min_v_d,
    double max_v_d,
    double scale_bin_d,
    double pad_d
) {
    __shared__ float shist[4096];
    __shared__ int s_valid[64];
    __shared__ int s_mb[64][4];
    __shared__ float s_mw[64][4];
    __shared__ int s_fi[64][4];
    __shared__ float s_fw[64][4];

    int k_bins = k_bins_and_flags & 0xFFFF;
    int flags = (k_bins_and_flags >> 16) & 0xFF;
    int n_blocks = (n_samp + block_sz - 1) / block_sz;
    int blk = blockIdx.x;
    if (blk >= n_blocks || k_bins > 64) return;

    int tid = threadIdx.x;
    int bdim = blockDim.x;
    if (bdim > 64) bdim = 64;

    float min_v = (float)min_v_d;
    float max_v = (float)max_v_d;
    float scale_bin = (float)scale_bin_d;
    float pad = (float)pad_d;
    bool per_frame_fi = (flags & 1) != 0;
    bool has_pw = (flags & 2) != 0;
    bool pw_bcast = (flags & 4) != 0;

    int kk = k_bins * k_bins;
    int s_start = blk * block_sz;
    int s_end = s_start + block_sz < n_samp ? s_start + block_sz : n_samp;

    for (int m = blockIdx.y; m < m_poses; m += gridDim.y) {
        for (int idx = tid; idx < kk; idx += bdim) {
            shist[idx] = 0.0f;
        }
        __syncthreads();

        const float* mv_row = mv_vals + (long long)m * n_samp;
        long long fi_base = per_frame_fi ? ((long long)m * n_samp * 4LL) : 0LL;
        long long pw_base = (has_pw && !pw_bcast) ? ((long long)m * n_samp) : 0LL;

        for (int tile_s = s_start; tile_s < s_end; tile_s += bdim) {
            int tile_len = s_end - tile_s;
            if (tile_len > bdim) tile_len = bdim;

            if (tid < tile_len) {
                int s = tile_s + tid;
                float raw_x = mv_row[s];
                float pw = has_pw ? pt_weights[pw_base + s] : 1.0f;
                if (!parzen_isfinite_f32(raw_x) || pw == 0.0f) {
                    s_valid[tid] = 0;
                } else {
                    s_valid[tid] = 1;
                    float v_clean = parzen_clamp_f(raw_x, min_v, max_v);
                    float u = pad + (v_clean - min_v) * scale_bin;
                    int k0 = (int)floorf(u);
                    float d = u - (float)k0;
                    float omd = 1.0f - d;

                    s_mb[tid][0] = parzen_clamp_i(k0 - 1, 0, k_bins - 1);
                    s_mb[tid][1] = parzen_clamp_i(k0,     0, k_bins - 1);
                    s_mb[tid][2] = parzen_clamp_i(k0 + 1, 0, k_bins - 1);
                    s_mb[tid][3] = parzen_clamp_i(k0 + 2, 0, k_bins - 1);

                    s_mw[tid][0] = (1.0f / 6.0f) * omd * omd * omd;
                    s_mw[tid][1] = (2.0f / 3.0f) - d * d + 0.5f * d * d * d;
                    s_mw[tid][2] = (1.0f / 6.0f) + 0.5f * d + 0.5f * d * d - 0.5f * d * d * d;
                    s_mw[tid][3] = (1.0f / 6.0f) * d * d * d;

                    const int* f_i = fi_idx4 + fi_base + (long long)s * 4LL;
                    const float* f_w = fi_w4 + fi_base + (long long)s * 4LL;
                    s_fi[tid][0] = f_i[0]; s_fi[tid][1] = f_i[1];
                    s_fi[tid][2] = f_i[2]; s_fi[tid][3] = f_i[3];
                    s_fw[tid][0] = f_w[0] * pw; s_fw[tid][1] = f_w[1] * pw;
                    s_fw[tid][2] = f_w[2] * pw; s_fw[tid][3] = f_w[3] * pw;
                }
            }
            __syncthreads();

            for (int row = tid; row < k_bins; row += bdim) {
                float* row_p = shist + row * k_bins;
                for (int t = 0; t < tile_len; ++t) {
                    if (!s_valid[t]) continue;
                    int fi0 = s_fi[t][0], fi1 = s_fi[t][1], fi2 = s_fi[t][2], fi3 = s_fi[t][3];
                    float fw0 = s_fw[t][0], fw1 = s_fw[t][1], fw2 = s_fw[t][2], fw3 = s_fw[t][3];
                    for (int r = 0; r < 4; ++r) {
                        if (s_mb[t][r] == row) {
                            float wr = s_mw[t][r];
                            row_p[fi0] += wr * fw0;
                            row_p[fi1] += wr * fw1;
                            row_p[fi2] += wr * fw2;
                            row_p[fi3] += wr * fw3;
                        }
                    }
                }
            }
            __syncthreads();
        }

        float* h_out = joint_blocks + ((long long)m * n_blocks + blk) * kk;
        for (int idx = tid; idx < kk; idx += bdim) {
            h_out[idx] = shist[idx];
        }
        __syncthreads();
    }
}

extern "C" __global__ void parzen_mi_grad_mv_3d(
    const float* __restrict__ mv_vals,
    const int* __restrict__ fi_idx4,
    const float* __restrict__ fi_w4,
    const float* __restrict__ pt_weights,
    const float* __restrict__ m_mat,
    float* __restrict__ grad_mv,
    int n_samp,
    int m_poses,
    int k_bins_and_flags,
    double min_v_d,
    double max_v_d,
    double scale_bin_d,
    double pad_d
) {
    int k_bins = k_bins_and_flags & 0xFFFF;
    int flags = (k_bins_and_flags >> 16) & 0xFF;
    float min_v = (float)min_v_d;
    float max_v = (float)max_v_d;
    float scale_bin = (float)scale_bin_d;
    float pad = (float)pad_d;
    bool per_frame_fi = (flags & 1) != 0;
    bool has_pw = (flags & 2) != 0;
    bool pw_bcast = (flags & 4) != 0;

    for (int m = blockIdx.y * blockDim.y + threadIdx.y; m < m_poses; m += gridDim.y * blockDim.y) {
        long long fi_base = per_frame_fi ? ((long long)m * n_samp * 4LL) : 0LL;
        long long pw_base = (has_pw && !pw_bcast) ? ((long long)m * n_samp) : 0LL;
        const float* m_base = m_mat + (long long)m * k_bins * k_bins;

        for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < n_samp; s += gridDim.x * blockDim.x) {
            long long p_idx = (long long)m * n_samp + s;
            float raw_x = mv_vals[p_idx];
            if (!parzen_isfinite_f32(raw_x) || raw_x < min_v || raw_x > max_v) {
                grad_mv[p_idx] = 0.0f;
                continue;
            }
            float pw = has_pw ? pt_weights[pw_base + s] : 1.0f;
            if (pw == 0.0f) {
                grad_mv[p_idx] = 0.0f;
                continue;
            }

            float u = pad + (raw_x - min_v) * scale_bin;
            int k0 = (int)floorf(u);
            float d = u - (float)k0;
            float omd = 1.0f - d;

            int mb[4] = {
                parzen_clamp_i(k0 - 1, 0, k_bins - 1),
                parzen_clamp_i(k0,     0, k_bins - 1),
                parzen_clamp_i(k0 + 1, 0, k_bins - 1),
                parzen_clamp_i(k0 + 2, 0, k_bins - 1)
            };
            float dw[4] = {
                -0.5f * omd * omd,
                -2.0f * d + 1.5f * d * d,
                0.5f + d - 1.5f * d * d,
                0.5f * d * d
            };

            const int* f_i = fi_idx4 + fi_base + (long long)s * 4LL;
            const float* f_w = fi_w4 + fi_base + (long long)s * 4LL;
            int fi0 = f_i[0], fi1 = f_i[1], fi2 = f_i[2], fi3 = f_i[3];
            float fw0 = f_w[0], fw1 = f_w[1], fw2 = f_w[2], fw3 = f_w[3];

            float acc = 0.0f;
            for (int r = 0; r < 4; ++r) {
                const float* row_p = m_base + mb[r] * k_bins;
                float g_bin = row_p[fi0] * fw0 + row_p[fi1] * fw1 + row_p[fi2] * fw2 + row_p[fi3] * fw3;
                acc += g_bin * dw[r];
            }
            grad_mv[p_idx] = acc * scale_bin * pw;
        }
    }
}

extern "C" __global__ void parzen_joint_hist_2sided_det_blocks_3d(
    const float* __restrict__ i_vals,
    const float* __restrict__ j_vals,
    const float* __restrict__ mask_vals,
    float* __restrict__ joint_blocks,
    int n_samp,
    int b_sz,
    int k_bins_and_flags,
    int block_sz,
    double min_v_d,
    double max_v_d,
    double scale_bin_d,
    double pad_d
) {
    __shared__ float shist[4096];
    __shared__ int s_valid[64];
    __shared__ int s_bx[64][4];
    __shared__ float s_wx[64][4];
    __shared__ int s_by[64][4];
    __shared__ float s_wy[64][4];

    int k_bins = k_bins_and_flags & 0xFFFF;
    bool has_mask = ((k_bins_and_flags >> 16) & 1) != 0;
    int n_blocks = (n_samp + block_sz - 1) / block_sz;
    int blk = blockIdx.x;
    if (blk >= n_blocks || k_bins > 64) return;

    int tid = threadIdx.x;
    int bdim = blockDim.x;
    if (bdim > 64) bdim = 64;

    float min_v = (float)min_v_d;
    float max_v = (float)max_v_d;
    float scale_bin = (float)scale_bin_d;
    float pad = (float)pad_d;
    int kk = k_bins * k_bins;
    int s_start = blk * block_sz;
    int s_end = s_start + block_sz < n_samp ? s_start + block_sz : n_samp;

    for (int b = blockIdx.y; b < b_sz; b += gridDim.y) {
        for (int idx = tid; idx < kk; idx += bdim) {
            shist[idx] = 0.0f;
        }
        __syncthreads();

        long long base = (long long)b * n_samp;
        for (int tile_s = s_start; tile_s < s_end; tile_s += bdim) {
            int tile_len = s_end - tile_s;
            if (tile_len > bdim) tile_len = bdim;

            if (tid < tile_len) {
                int s = tile_s + tid;
                if (has_mask && mask_vals[base + s] <= 0.5f) {
                    s_valid[tid] = 0;
                } else {
                    float rx = i_vals[base + s];
                    float ry = j_vals[base + s];
                    if (!parzen_isfinite_f32(rx) || !parzen_isfinite_f32(ry)) {
                        s_valid[tid] = 0;
                    } else {
                        s_valid[tid] = 1;
                        float ux = pad + (parzen_clamp_f(rx, min_v, max_v) - min_v) * scale_bin;
                        int kx = (int)floorf(ux);
                        float dx = ux - (float)kx, omdx = 1.0f - dx;
                        s_bx[tid][0] = parzen_clamp_i(kx - 1, 0, k_bins - 1);
                        s_bx[tid][1] = parzen_clamp_i(kx,     0, k_bins - 1);
                        s_bx[tid][2] = parzen_clamp_i(kx + 1, 0, k_bins - 1);
                        s_bx[tid][3] = parzen_clamp_i(kx + 2, 0, k_bins - 1);
                        s_wx[tid][0] = (1.0f / 6.0f) * omdx * omdx * omdx;
                        s_wx[tid][1] = (2.0f / 3.0f) - dx * dx + 0.5f * dx * dx * dx;
                        s_wx[tid][2] = (1.0f / 6.0f) + 0.5f * dx + 0.5f * dx * dx - 0.5f * dx * dx * dx;
                        s_wx[tid][3] = (1.0f / 6.0f) * dx * dx * dx;

                        float uy = pad + (parzen_clamp_f(ry, min_v, max_v) - min_v) * scale_bin;
                        int ky = (int)floorf(uy);
                        float dy = uy - (float)ky, omdy = 1.0f - dy;
                        s_by[tid][0] = parzen_clamp_i(ky - 1, 0, k_bins - 1);
                        s_by[tid][1] = parzen_clamp_i(ky,     0, k_bins - 1);
                        s_by[tid][2] = parzen_clamp_i(ky + 1, 0, k_bins - 1);
                        s_by[tid][3] = parzen_clamp_i(ky + 2, 0, k_bins - 1);
                        s_wy[tid][0] = (1.0f / 6.0f) * omdy * omdy * omdy;
                        s_wy[tid][1] = (2.0f / 3.0f) - dy * dy + 0.5f * dy * dy * dy;
                        s_wy[tid][2] = (1.0f / 6.0f) + 0.5f * dy + 0.5f * dy * dy - 0.5f * dy * dy * dy;
                        s_wy[tid][3] = (1.0f / 6.0f) * dy * dy * dy;
                    }
                }
            }
            __syncthreads();

            for (int row = tid; row < k_bins; row += bdim) {
                float* row_p = shist + row * k_bins;
                for (int t = 0; t < tile_len; ++t) {
                    if (!s_valid[t]) continue;
                    int by0 = s_by[t][0], by1 = s_by[t][1], by2 = s_by[t][2], by3 = s_by[t][3];
                    float wy0 = s_wy[t][0], wy1 = s_wy[t][1], wy2 = s_wy[t][2], wy3 = s_wy[t][3];
                    for (int r = 0; r < 4; ++r) {
                        if (s_bx[t][r] == row) {
                            float wr = s_wx[t][r];
                            row_p[by0] += wr * wy0;
                            row_p[by1] += wr * wy1;
                            row_p[by2] += wr * wy2;
                            row_p[by3] += wr * wy3;
                        }
                    }
                }
            }
            __syncthreads();
        }

        float* h_out = joint_blocks + ((long long)b * n_blocks + blk) * kk;
        for (int idx = tid; idx < kk; idx += bdim) {
            h_out[idx] = shist[idx];
        }
        __syncthreads();
    }
}

extern "C" __global__ void parzen_mi_grad_2sided_3d(
    const float* __restrict__ i_vals,
    const float* __restrict__ j_vals,
    const float* __restrict__ mask_vals,
    const float* __restrict__ m_mat,
    float* __restrict__ grad_i,
    float* __restrict__ grad_j,
    int n_samp,
    int b_sz,
    int k_bins_and_flags,
    double min_v_d,
    double max_v_d,
    double scale_bin_d,
    double pad_d
) {
    int k_bins = k_bins_and_flags & 0xFFFF;
    bool has_mask = ((k_bins_and_flags >> 16) & 1) != 0;
    float min_v = (float)min_v_d;
    float max_v = (float)max_v_d;
    float scale_bin = (float)scale_bin_d;
    float pad = (float)pad_d;

    for (int b = blockIdx.y * blockDim.y + threadIdx.y; b < b_sz; b += gridDim.y * blockDim.y) {
        const float* m_base = m_mat + (long long)b * k_bins * k_bins;
        for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < n_samp; s += gridDim.x * blockDim.x) {
            long long p = (long long)b * n_samp + s;
            if (has_mask && mask_vals[p] <= 0.5f) {
                grad_i[p] = 0.0f;
                grad_j[p] = 0.0f;
                continue;
            }
            float rx = i_vals[p], ry = j_vals[p];
            if (!parzen_isfinite_f32(rx) || !parzen_isfinite_f32(ry)) {
                grad_i[p] = 0.0f;
                grad_j[p] = 0.0f;
                continue;
            }

            bool in_x = (rx >= min_v && rx <= max_v);
            bool in_y = (ry >= min_v && ry <= max_v);
            float ux = pad + (parzen_clamp_f(rx, min_v, max_v) - min_v) * scale_bin;
            int kx = (int)floorf(ux);
            float dx = ux - (float)kx, omdx = 1.0f - dx;
            int bx[4] = {
                parzen_clamp_i(kx - 1, 0, k_bins - 1), parzen_clamp_i(kx, 0, k_bins - 1),
                parzen_clamp_i(kx + 1, 0, k_bins - 1), parzen_clamp_i(kx + 2, 0, k_bins - 1)
            };
            float wx[4] = {
                (1.0f / 6.0f) * omdx * omdx * omdx,
                (2.0f / 3.0f) - dx * dx + 0.5f * dx * dx * dx,
                (1.0f / 6.0f) + 0.5f * dx + 0.5f * dx * dx - 0.5f * dx * dx * dx,
                (1.0f / 6.0f) * dx * dx * dx
            };
            float dwx[4] = {
                -0.5f * omdx * omdx, -2.0f * dx + 1.5f * dx * dx,
                0.5f + dx - 1.5f * dx * dx, 0.5f * dx * dx
            };

            float uy = pad + (parzen_clamp_f(ry, min_v, max_v) - min_v) * scale_bin;
            int ky = (int)floorf(uy);
            float dy = uy - (float)ky, omdy = 1.0f - dy;
            int by0 = parzen_clamp_i(ky - 1, 0, k_bins - 1), by1 = parzen_clamp_i(ky, 0, k_bins - 1);
            int by2 = parzen_clamp_i(ky + 1, 0, k_bins - 1), by3 = parzen_clamp_i(ky + 2, 0, k_bins - 1);
            float wy0 = (1.0f / 6.0f) * omdy * omdy * omdy;
            float wy1 = (2.0f / 3.0f) - dy * dy + 0.5f * dy * dy * dy;
            float wy2 = (1.0f / 6.0f) + 0.5f * dy + 0.5f * dy * dy - 0.5f * dy * dy * dy;
            float wy3 = (1.0f / 6.0f) * dy * dy * dy;
            float dwy0 = -0.5f * omdy * omdy, dwy1 = -2.0f * dy + 1.5f * dy * dy;
            float dwy2 = 0.5f + dy - 1.5f * dy * dy, dwy3 = 0.5f * dy * dy;

            float gi_acc = 0.0f, gj_acc = 0.0f;
            for (int r = 0; r < 4; ++r) {
                const float* row_p = m_base + bx[r] * k_bins;
                float m0 = row_p[by0], m1 = row_p[by1], m2 = row_p[by2], m3 = row_p[by3];
                gi_acc += dwx[r] * (m0 * wy0 + m1 * wy1 + m2 * wy2 + m3 * wy3);
                gj_acc += wx[r] * (m0 * dwy0 + m1 * dwy1 + m2 * dwy2 + m3 * dwy3);
            }
            grad_i[p] = in_x ? (gi_acc * scale_bin) : 0.0f;
            grad_j[p] = in_y ? (gj_acc * scale_bin) : 0.0f;
        }
    }
}
"""


def _select_parzen_block_sz(n_samp: int) -> int:
    if n_samp <= 262_144:
        return 128
    return max(512, (int(n_samp) + 2047) // 2048)


def prepack_fixed_parzen_sparse4(
    fixed_vals_1d: torch.Tensor,
    num_bins: int = 32,
    min_val: float = -1.0,
    max_val: float = 1.0,
    pad: float = 2.0,
) -> Tuple[torch.Tensor, torch.Tensor, int]:
    """Compact ``(S,)`` or ``(M, S)`` fixed values into ``(fi_idx4 (..., 4) int32, fi_w4 (..., 4) float32, num_bins)``
    matching ``get_4tap_splines`` (`8x` smaller than ``(..., 32)`` dense Parzen weights)."""
    from .losses.mutual_information import get_4tap_splines

    fv = fixed_vals_1d.to(torch.float32)
    bins, weights, _ = get_4tap_splines(
        fv if fv.ndim in (1, 2) else fv.reshape(-1),
        num_bins=int(num_bins),
        min_val=float(min_val),
        max_val=float(max_val),
        pad=float(pad),
    )
    return bins.to(torch.int32).contiguous(), weights.to(torch.float32).contiguous(), int(num_bins)


class RegisterParzenMattesMIFunction(torch.autograd.Function):
    """Register-fused multi-pose / multi-subject Mattes MI over ``moving_vals`` ``(M, S)``
    against shared ``(S, 4)`` or per-frame ``(M, S, 4)`` prepacked fixed splines, with optional
    ``point_weights`` ``(M, S)`` or ``(1, S)``. Zero ``(M, S, num_bins)`` DRAM scatter on MPS/CUDA."""

    @staticmethod
    def forward(
        ctx,
        moving_vals: torch.Tensor,
        fi_idx4: torch.Tensor,
        fi_w4: torch.Tensor,
        num_bins: int = 32,
        min_val: float = -1.0,
        max_val: float = 1.0,
        pad: float = 2.0,
        point_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        mv = moving_vals.to(torch.float32).contiguous()
        m_sz, n_samp = mv.shape
        k_bins = int(num_bins)
        scale_bin = (float(k_bins - 1) - 2.0 * float(pad)) / (float(max_val) - float(min_val))
        dev = mv.device
        dense_fw = getattr(fi_w4, "_dense_fw", None)
        if dense_fw is not None and (dense_fw.device != dev or int(dense_fw.shape[-1]) != k_bins):
            dense_fw = None
        if fi_idx4.ndim == 3 and int(fi_idx4.shape[0]) == 1 and m_sz > 1:
            fi_idx4 = fi_idx4.squeeze(0)
            fi_w4 = fi_w4.squeeze(0)
            if dense_fw is not None and dense_fw.ndim == 3 and int(dense_fw.shape[0]) == 1:
                dense_fw = dense_fw.squeeze(0)
        fi_b_sz = int(fi_idx4.shape[0]) if fi_idx4.ndim == 3 else 0
        per_frame_fi = fi_idx4.ndim == 3 and (fi_b_sz == m_sz or (fi_b_sz > 0 and m_sz % fi_b_sz == 0))
        fi_n_rep = (m_sz // fi_b_sz) if (per_frame_fi and fi_b_sz < m_sz) else 1

        has_pw = point_weights is not None
        pw_bcast = bool(has_pw and (point_weights.ndim == 1 or int(point_weights.shape[0]) == 1))
        pw_b_sz = int(point_weights.shape[0]) if (has_pw and point_weights.ndim == 2 and not pw_bcast) else 0
        pw_n_rep = (m_sz // pw_b_sz) if (pw_b_sz > 0 and pw_b_sz < m_sz and m_sz % pw_b_sz == 0) else 1
        pw_t = (
            point_weights.to(device=dev, dtype=torch.float32).contiguous()
            if has_pw
            else torch.empty((1,), device=dev, dtype=torch.float32)
        )

        need_grad = bool(ctx.needs_input_grad[0])
        use_mps = has_mps_shader_backend(dev) and k_bins >= 6 and n_samp > 0 and m_sz > 0
        cuda_fn_hist = None
        cuda_fn_grad = None
        if not use_mps and has_cuda_nvrtc_backend(dev) and 6 <= k_bins <= 64 and n_samp > 0 and m_sz > 0:
            cuda_fn_hist = _get_cuda_kernel("parzen_mi_3d", _CUDA_PARZEN_MI_3D, "parzen_joint_hist_det_blocks_3d", dev)
            if cuda_fn_hist is not None and need_grad:
                cuda_fn_grad = _get_cuda_kernel("parzen_mi_3d", _CUDA_PARZEN_MI_3D, "parzen_mi_grad_mv_3d", dev)
                if cuda_fn_grad is None:
                    cuda_fn_hist = None
        use_cuda = cuda_fn_hist is not None

        bx_save: Optional[torch.Tensor] = None
        dwx_save: Optional[torch.Tensor] = None
        mat_y_full: Optional[torch.Tensor] = None
        s_blk = n_samp
        m_blk = m_sz

        if use_mps or use_cuda:
            fi_i_gpu = fi_idx4.repeat_interleave(fi_n_rep, dim=0) if fi_n_rep > 1 else fi_idx4
            fi_w_gpu = fi_w4.repeat_interleave(fi_n_rep, dim=0) if fi_n_rep > 1 else fi_w4
            pw_gpu = pw_t.repeat_interleave(pw_n_rep, dim=0).contiguous() if pw_n_rep > 1 else pw_t
            fi_i_c = (fi_i_gpu if fi_i_gpu.dtype == torch.int32 else fi_i_gpu.to(torch.int32)).contiguous()
            fi_w_c = fi_w_gpu if fi_w_gpu.is_contiguous() else fi_w_gpu.contiguous()
            block_sz = _select_parzen_block_sz(n_samp)
            n_blocks = max(1, (n_samp + block_sz - 1) // block_sz)
            flags = (1 if per_frame_fi else 0) | ((1 if has_pw else 0) << 1) | ((1 if pw_bcast else 0) << 2)
            joint_blocks = torch.empty((m_sz, n_blocks, k_bins, k_bins), device=dev, dtype=torch.float32)
            if use_mps:
                dims_t = torch.tensor([n_samp, m_sz, k_bins | (flags << 16), block_sz], device=dev, dtype=torch.int32)
                cfg_t = torch.tensor([float(min_val), float(max_val), float(scale_bin), float(pad)], device=dev, dtype=torch.float32)
                lib = _get_msl_lib("parzen_mi_3d", _MSL_PARZEN_MI_3D)
                lib.parzen_joint_hist_det_blocks_3d(
                    mv, fi_i_c, fi_w_c, pw_gpu, joint_blocks, dims_t, cfg_t, threads=(n_blocks, m_sz, 1)
                )
            else:
                cuda_fn_hist(
                    grid=(int(n_blocks), min(int(m_sz), 65535), 1),
                    block=(32, 1, 1),
                    args=[
                        mv,
                        fi_i_c,
                        fi_w_c,
                        pw_gpu,
                        joint_blocks,
                        int(n_samp),
                        int(m_sz),
                        int(k_bins | (flags << 16)),
                        int(block_sz),
                        float(min_val),
                        float(max_val),
                        float(scale_bin),
                        float(pad),
                    ],
                )
            joint = joint_blocks.sum(dim=1)
            del joint_blocks
        else:
            from .losses.mutual_information import _eval_4tap_splines

            bx, wx, dwx = _eval_4tap_splines(
                mv, k_bins, float(min_val), float(max_val), pad=float(pad), need_weights=True, need_grad=need_grad
            )
            if has_pw:
                if pw_bcast:
                    wx = wx * pw_t.reshape(1, n_samp, 1)
                elif pw_n_rep > 1:
                    wx = (wx.view(pw_b_sz, pw_n_rep, n_samp, 4) * pw_t.view(pw_b_sz, 1, n_samp, 1)).reshape(m_sz, n_samp, 4)
                else:
                    wx = wx * pw_t.view(m_sz, n_samp, 1)

            if per_frame_fi:
                if dense_fw is not None and dense_fw.ndim == 3 and int(dense_fw.shape[0]) == fi_b_sz:
                    mat_y_full = dense_fw
                else:
                    mat_y_full = torch.zeros((fi_b_sz, n_samp, k_bins), device=dev, dtype=torch.float32)
                    mat_y_full.scatter_add_(2, fi_idx4.long(), fi_w4)
            else:
                if dense_fw is not None and dense_fw.ndim == 2:
                    mat_y_full = dense_fw
                else:
                    mat_y_full = torch.zeros((n_samp, k_bins), device=dev, dtype=torch.float32)
                    mat_y_full.scatter_add_(1, fi_idx4.long(), fi_w4)

            max_elems = 3_145_728
            s_blk = min(n_samp, 4096)
            if fi_n_rep * s_blk * k_bins > max_elems:
                s_blk = max(512, max_elems // max(fi_n_rep * k_bins, 1))
            m_blk = max(1, min(m_sz, max_elems // max(s_blk * k_bins, 1)))
            if per_frame_fi and fi_n_rep > 1 and m_blk > fi_n_rep:
                m_blk = (m_blk // fi_n_rep) * fi_n_rep
            elif per_frame_fi and fi_n_rep > 1:
                m_blk = fi_n_rep

            joint = torch.zeros((m_sz, k_bins, k_bins), device=dev, dtype=torch.float32)
            for m0 in range(0, m_sz, m_blk):
                m1 = min(m_sz, m0 + m_blk)
                mc_b = m1 - m0
                j_blk = joint[m0:m1]
                for start in range(0, n_samp, s_blk):
                    end = min(start + s_blk, n_samp)
                    c_len = end - start
                    mat_x = torch.zeros((mc_b, c_len, k_bins), device=dev, dtype=torch.float32)
                    mat_x.scatter_add_(2, bx[m0:m1, start:end], wx[m0:m1, start:end])
                    if per_frame_fi:
                        fb0 = m0 // fi_n_rep
                        fb1 = m1 // fi_n_rep
                        fb_c = fb1 - fb0
                        mat_y = mat_y_full[fb0:fb1, start:end]
                        if fi_n_rep > 1:
                            mx_g = mat_x.view(fb_c, fi_n_rep, c_len, k_bins).transpose(2, 3).reshape(fb_c, fi_n_rep * k_bins, c_len)
                            j_blk.add_(torch.bmm(mx_g, mat_y).view(mc_b, k_bins, k_bins))
                        else:
                            j_blk.add_(torch.bmm(mat_x.transpose(1, 2), mat_y))
                    else:
                        mat_y = mat_y_full[start:end]
                        j_blk.add_(torch.matmul(mat_x.transpose(1, 2), mat_y))

            if need_grad:
                bx_save = bx.to(torch.uint8) if k_bins <= 256 else bx.to(torch.int16)
                dwx_save = dwx

        total_sum = joint.sum(dim=(1, 2), keepdim=True) + 1e-12
        pxy = joint / total_sum
        px = pxy.sum(dim=2, keepdim=True)
        py = pxy.sum(dim=1, keepdim=True)
        ratio = pxy / (px * py + 1e-12)
        losses = -torch.sum(pxy * torch.log(torch.clamp(ratio, min=1e-12)), dim=(1, 2))

        if use_mps or use_cuda:
            ctx.save_for_backward(mv, fi_idx4, fi_w4, pw_t, ratio, total_sum)
        elif need_grad:
            ctx.save_for_backward(bx_save, dwx_save, mat_y_full, pw_t, ratio, total_sum)
        else:
            ctx.save_for_backward(ratio, total_sum)
        ctx.use_mps = use_mps
        ctx.use_cuda = use_cuda
        ctx.cuda_fn_grad = cuda_fn_grad
        ctx.m_sz = m_sz
        ctx.n_samp = n_samp
        ctx.s_blk = s_blk
        ctx.m_blk = m_blk
        ctx.k_bins = k_bins
        ctx.min_val = float(min_val)
        ctx.max_val = float(max_val)
        ctx.scale_bin = float(scale_bin)
        ctx.pad = float(pad)
        ctx.per_frame_fi = per_frame_fi
        ctx.fi_b_sz = fi_b_sz
        ctx.fi_n_rep = fi_n_rep
        ctx.has_pw = has_pw
        ctx.pw_bcast = pw_bcast
        ctx.pw_b_sz = pw_b_sz
        ctx.pw_n_rep = pw_n_rep
        return losses.to(moving_vals.dtype)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return None, None, None, None, None, None, None, None
        m_sz = ctx.m_sz
        n_samp = ctx.n_samp

        if ctx.use_mps or ctx.use_cuda:
            mv, fi_idx4, fi_w4, pw_t, ratio, total_sum = ctx.saved_tensors
            m_mat = (-(1.0 + torch.log(torch.clamp(ratio, min=1e-12))) / total_sum) * grad_output.to(torch.float32).view(
                m_sz, 1, 1
            )
            m_mat = m_mat.contiguous()
            dev = mv.device
            grad_mv = torch.empty_like(mv)
            fi_i_gpu = fi_idx4.repeat_interleave(ctx.fi_n_rep, dim=0) if ctx.fi_n_rep > 1 else fi_idx4
            fi_w_gpu = fi_w4.repeat_interleave(ctx.fi_n_rep, dim=0) if ctx.fi_n_rep > 1 else fi_w4
            pw_gpu = pw_t.repeat_interleave(ctx.pw_n_rep, dim=0).contiguous() if ctx.pw_n_rep > 1 else pw_t
            fi_i_c = (fi_i_gpu if fi_i_gpu.dtype == torch.int32 else fi_i_gpu.to(torch.int32)).contiguous()
            fi_w_c = fi_w_gpu.contiguous()
            flags = (1 if ctx.per_frame_fi else 0) | ((1 if ctx.has_pw else 0) << 1) | ((1 if ctx.pw_bcast else 0) << 2)
            if ctx.use_mps:
                dims_t = torch.tensor([n_samp, m_sz, ctx.k_bins | (flags << 16), 0], device=dev, dtype=torch.int32)
                cfg_t = torch.tensor([ctx.min_val, ctx.max_val, ctx.scale_bin, ctx.pad], device=dev, dtype=torch.float32)
                lib = _get_msl_lib("parzen_mi_3d", _MSL_PARZEN_MI_3D)
                lib.parzen_mi_grad_mv_3d(
                    mv, fi_i_c, fi_w_c, pw_gpu, m_mat, grad_mv, dims_t, cfg_t, threads=(n_samp, m_sz, 1)
                )
            else:
                gx = min(_ceil_div(n_samp, 256), 1_048_576)
                gy = min(int(m_sz), 65535)
                ctx.cuda_fn_grad(
                    grid=(gx, gy, 1),
                    block=(256, 1, 1),
                    args=[
                        mv,
                        fi_i_c,
                        fi_w_c,
                        pw_gpu,
                        m_mat,
                        grad_mv,
                        int(n_samp),
                        int(m_sz),
                        int(ctx.k_bins | (flags << 16)),
                        float(ctx.min_val),
                        float(ctx.max_val),
                        float(ctx.scale_bin),
                        float(ctx.pad),
                    ],
                )
            return grad_mv.to(grad_output.dtype), None, None, None, None, None, None, None

        bx_save, dwx_save, mat_y_full, pw_t, ratio, total_sum = ctx.saved_tensors
        dev = dwx_save.device
        m_mat = (-(1.0 + torch.log(torch.clamp(ratio, min=1e-12))) / total_sum) * grad_output.to(torch.float32).view(
            m_sz, 1, 1
        )
        m_blk = ctx.m_blk
        s_blk = ctx.s_blk
        k_bins = ctx.k_bins
        fi_n_rep = ctx.fi_n_rep
        grad_mv = torch.empty((m_sz, n_samp), device=dev, dtype=torch.float32)
        for m0 in range(0, m_sz, m_blk):
            m1 = min(m_sz, m0 + m_blk)
            mc_b = m1 - m0
            mm_sub = m_mat[m0:m1]
            for start in range(0, n_samp, s_blk):
                end = min(start + s_blk, n_samp)
                c_len = end - start
                if ctx.per_frame_fi:
                    fb0 = m0 // fi_n_rep
                    fb1 = m1 // fi_n_rep
                    fb_c = fb1 - fb0
                    mat_y = mat_y_full[fb0:fb1, start:end]
                    if fi_n_rep > 1:
                        mm_g = mm_sub.view(fb_c, fi_n_rep * k_bins, k_bins)
                        wym = torch.bmm(mm_g, mat_y.transpose(1, 2)).view(mc_b, k_bins, c_len).transpose(1, 2)
                    else:
                        wym = torch.bmm(mm_sub, mat_y.transpose(1, 2)).transpose(1, 2)
                else:
                    mat_y = mat_y_full[start:end]
                    wym = torch.matmul(mm_sub, mat_y.t()).transpose(1, 2)
                bx_l = bx_save[m0:m1, start:end].long()
                g_slice = torch.sum(dwx_save[m0:m1, start:end] * torch.gather(wym, 2, bx_l), dim=2)
                if ctx.has_pw:
                    if ctx.pw_bcast:
                        g_slice = g_slice * pw_t.reshape(-1)[start:end].unsqueeze(0)
                    elif ctx.pw_n_rep > 1:
                        pb0 = m0 // ctx.pw_n_rep
                        pb1 = m1 // ctx.pw_n_rep
                        pb_c = pb1 - pb0
                        g_slice = (g_slice.view(pb_c, ctx.pw_n_rep, c_len) * pw_t[pb0:pb1, start:end].unsqueeze(1)).reshape(mc_b, c_len)
                    else:
                        g_slice = g_slice * pw_t[m0:m1, start:end]
                grad_mv[m0:m1, start:end] = g_slice
        return grad_mv.to(grad_output.dtype), None, None, None, None, None, None, None


def exact_mattes_mi_1sided_affine_warp_loss_and_grad_3d(
    moving_img: torch.Tensor,
    id_grid: torch.Tensor,
    warp: torch.Tensor,
    m_theta: torch.Tensor,
    t_theta: torch.Tensor,
    is_identity_theta: bool,
    fi_idx4: torch.Tensor,
    fi_w4: torch.Tensor,
    num_bins: int = 32,
    fixed_range: Tuple[float, float] = (0.0, 1.0),
    sample_idx: Optional[torch.Tensor] = None,
    padding_mode: str = "zeros",
) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
    """Zero-autograd, scatter-free 1-sided Mattes MI loss & gradient for ``greedy`` and ``batch_greedy``."""
    w_res = affine_trilinear_warp_and_grad_3d(
        moving_img, id_grid, warp, m_theta, t_theta,
        is_identity_theta=is_identity_theta, padding_mode=padding_mode,
    )
    if w_res is None:
        return None
    with torch.no_grad():
        moved, d_moved_dwarp = w_res
        b_sz = moved.shape[0]
        sp_shape = moved.shape[2:]
        flat_mv = moved.reshape(b_sz, -1)
        del moved
        min_i, max_i = float(fixed_range[0]), float(fixed_range[1])
        inv_span = 2.0 / (max_i - min_i + 1e-8)
        mv_sub = flat_mv.index_select(1, sample_idx) if sample_idx is not None else flat_mv
        x_scaled = (mv_sub - min_i) * inv_span - 1.0

    with torch.enable_grad():
        x_req = x_scaled.detach().requires_grad_(True)
        losses = RegisterParzenMattesMIFunction.apply(x_req, fi_idx4, fi_w4, int(num_bins), -1.0, 1.0, 2.0, None)
        loss_tot = losses.sum()
        gx_scaled = torch.autograd.grad(loss_tot, x_req)[0]

    with torch.no_grad():
        gx_sub = gx_scaled * inv_span
        if sample_idx is not None:
            g_full = torch.zeros_like(flat_mv)
            g_full.index_copy_(1, sample_idx, gx_sub)
        else:
            g_full = gx_sub
        del flat_mv, mv_sub, x_scaled, gx_scaled, gx_sub
        grad_warp = d_moved_dwarp.mul_(g_full.view(b_sz, *sp_shape, 1))
        return loss_tot.detach(), grad_warp


def exact_mattes_mi_2sided_loss_and_grad_3d(
    i_img: torch.Tensor,
    grid_i: torch.Tensor,
    j_img: torch.Tensor,
    grid_j: torch.Tensor,
    num_bins: int = 32,
    fixed_range: Tuple[float, float] = (0.0, 1.0),
    in_bounds_mask: Optional[torch.Tensor] = None,
    padding_mode: str = "border",
    return_per_batch_loss: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-autograd, scatter-free symmetric 2-sided Mattes MI loss & ``(d_grid_i, d_grid_j)``
    for ``syn`` and ``batch_syn`` (supports ``B >= 1``)."""
    with torch.no_grad():
        i_mid, di_dgrid = fused_trilinear_warp_and_grad_3d(i_img, grid_i, padding_mode=padding_mode)
        j_mid, dj_dgrid = fused_trilinear_warp_and_grad_3d(j_img, grid_j, padding_mode=padding_mode)
        b_sz = i_mid.shape[0]
        sp_shape = i_mid.shape[2:]
        n_samp = int(i_mid[0].numel())

        min_v, max_v = float(fixed_range[0]), float(fixed_range[1])
        inv_span = 2.0 / (max_v - min_v + 1e-8)
        ix_sc = ((i_mid.reshape(b_sz, n_samp) - min_v) * inv_span - 1.0).contiguous()
        jx_sc = ((j_mid.reshape(b_sz, n_samp) - min_v) * inv_span - 1.0).contiguous()
        del i_mid, j_mid

        has_m = in_bounds_mask is not None
        m_flat = (
            in_bounds_mask.expand(b_sz, 1, *sp_shape).reshape(b_sz, n_samp).to(torch.float32).contiguous()
            if has_m
            else torch.empty((1,), device=ix_sc.device, dtype=torch.float32)
        )
        k_bins = int(num_bins)
        pad = 2.0
        scale_bin = (float(k_bins - 1) - 2.0 * pad) / 2.0
        dev = ix_sc.device

        use_mps_2 = has_mps_shader_backend(dev) and k_bins >= 6 and n_samp > 0 and b_sz > 0
        cuda_h2 = None
        cuda_g2 = None
        if not use_mps_2 and has_cuda_nvrtc_backend(dev) and 6 <= k_bins <= 64 and n_samp > 0 and b_sz > 0:
            cuda_h2 = _get_cuda_kernel("parzen_mi_3d", _CUDA_PARZEN_MI_3D, "parzen_joint_hist_2sided_det_blocks_3d", dev)
            if cuda_h2 is not None:
                cuda_g2 = _get_cuda_kernel("parzen_mi_3d", _CUDA_PARZEN_MI_3D, "parzen_mi_grad_2sided_3d", dev)
                if cuda_g2 is None:
                    cuda_h2 = None
        use_cuda_2 = cuda_h2 is not None

        if use_mps_2 or use_cuda_2:
            block_sz = _select_parzen_block_sz(n_samp)
            n_blocks = max(1, (n_samp + block_sz - 1) // block_sz)
            joint_blocks = torch.empty((b_sz, n_blocks, k_bins, k_bins), device=dev, dtype=torch.float32)
            packed_kf = int(k_bins | ((1 if has_m else 0) << 16))
            if use_mps_2:
                dims_t = torch.tensor([n_samp, b_sz, packed_kf, block_sz], device=dev, dtype=torch.int32)
                cfg_t = torch.tensor([-1.0, 1.0, float(scale_bin), pad], device=dev, dtype=torch.float32)
                lib = _get_msl_lib("parzen_mi_3d", _MSL_PARZEN_MI_3D)
                lib.parzen_joint_hist_2sided_det_blocks_3d(
                    ix_sc, jx_sc, m_flat, joint_blocks, dims_t, cfg_t, threads=(n_blocks, b_sz, 1)
                )
            else:
                cuda_h2(
                    grid=(int(n_blocks), min(int(b_sz), 65535), 1),
                    block=(32, 1, 1),
                    args=[
                        ix_sc, jx_sc, m_flat, joint_blocks,
                        int(n_samp), int(b_sz), packed_kf, int(block_sz),
                        -1.0, 1.0, float(scale_bin), float(pad),
                    ],
                )
            joint = joint_blocks.sum(dim=1)
            del joint_blocks

            total_sum = joint.sum(dim=(1, 2), keepdim=True) + 1e-12
            pxy = joint / total_sum
            px = pxy.sum(dim=2, keepdim=True)
            py = pxy.sum(dim=1, keepdim=True)
            ratio = pxy / (px * py + 1e-12)
            loss_vec = -torch.sum(pxy * torch.log(torch.clamp(ratio, min=1e-12)), dim=(1, 2))
            m_mat = (-(1.0 + torch.log(torch.clamp(ratio, min=1e-12))) / total_sum).contiguous()

            gi_sc = torch.empty_like(ix_sc)
            gj_sc = torch.empty_like(jx_sc)
            if use_mps_2:
                dims_g = torch.tensor([n_samp, b_sz, packed_kf, 0], device=dev, dtype=torch.int32)
                lib.parzen_mi_grad_2sided_3d(
                    ix_sc, jx_sc, m_flat, m_mat, gi_sc, gj_sc, dims_g, cfg_t, threads=(n_samp, b_sz, 1)
                )
            else:
                gx = min(_ceil_div(n_samp, 256), 1_048_576)
                gy = min(int(b_sz), 65535)
                cuda_g2(
                    grid=(gx, gy, 1),
                    block=(256, 1, 1),
                    args=[
                        ix_sc, jx_sc, m_flat, m_mat, gi_sc, gj_sc,
                        int(n_samp), int(b_sz), packed_kf,
                        -1.0, 1.0, float(scale_bin), float(pad),
                    ],
                )
        else:
            from .losses.mutual_information import get_4tap_splines

            chunk_sz = max(2048, min(16384, 65536 // max(1, b_sz)))
            joint = torch.zeros((b_sz, k_bins, k_bins), device=dev, dtype=torch.float32)
            for start in range(0, n_samp, chunk_sz):
                end = min(start + chunk_sz, n_samp)
                c_len = end - start
                bx, wx, _ = get_4tap_splines(ix_sc[:, start:end], k_bins, -1.0, 1.0, pad=pad)
                by, wy, _ = get_4tap_splines(jx_sc[:, start:end], k_bins, -1.0, 1.0, pad=pad)
                if has_m:
                    wx = wx * (m_flat[:, start:end] > 0.5).to(torch.float32).unsqueeze(-1)
                mx = torch.zeros((b_sz, c_len, k_bins), device=dev, dtype=torch.float32).scatter_add_(2, bx, wx)
                my = torch.zeros((b_sz, c_len, k_bins), device=dev, dtype=torch.float32).scatter_add_(2, by, wy)
                joint = joint + torch.bmm(mx.transpose(1, 2), my)
            total_sum = joint.sum(dim=(1, 2), keepdim=True) + 1e-12
            pxy = joint / total_sum
            px = pxy.sum(dim=2, keepdim=True)
            py = pxy.sum(dim=1, keepdim=True)
            ratio = pxy / (px * py + 1e-12)
            loss_vec = -torch.sum(pxy * torch.log(torch.clamp(ratio, min=1e-12)), dim=(1, 2))
            m_mat = (-(1.0 + torch.log(torch.clamp(ratio, min=1e-12))) / total_sum).contiguous()
            gi_sc = torch.empty_like(ix_sc)
            gj_sc = torch.empty_like(jx_sc)
            for start in range(0, n_samp, chunk_sz):
                end = min(start + chunk_sz, n_samp)
                c_len = end - start
                bx, wx, dwx = get_4tap_splines(ix_sc[:, start:end], k_bins, -1.0, 1.0, pad=pad)
                by, wy, dwy = get_4tap_splines(jx_sc[:, start:end], k_bins, -1.0, 1.0, pad=pad)
                mx = torch.zeros((b_sz, c_len, k_bins), device=dev, dtype=torch.float32).scatter_add_(2, bx, wx)
                dmx = torch.zeros((b_sz, c_len, k_bins), device=dev, dtype=torch.float32).scatter_add_(2, bx, dwx)
                my = torch.zeros((b_sz, c_len, k_bins), device=dev, dtype=torch.float32).scatter_add_(2, by, wy)
                dmy = torch.zeros((b_sz, c_len, k_bins), device=dev, dtype=torch.float32).scatter_add_(2, by, dwy)
                gi_s = torch.sum(dmx * torch.bmm(m_mat, my.transpose(1, 2)).transpose(1, 2), dim=2)
                gj_s = torch.sum(dmy * torch.bmm(m_mat.transpose(1, 2), mx.transpose(1, 2)).transpose(1, 2), dim=2)
                if has_m:
                    mv_m = (m_flat[:, start:end] > 0.5).to(torch.float32)
                    gi_s = gi_s * mv_m
                    gj_s = gj_s * mv_m
                gi_sc[:, start:end] = gi_s
                gj_sc[:, start:end] = gj_s

        del ix_sc, jx_sc, m_flat
        grad_grid_i = di_dgrid.mul_((gi_sc * inv_span).view(b_sz, *sp_shape, 1))
        grad_grid_j = dj_dgrid.mul_((gj_sc * inv_span).view(b_sz, *sp_shape, 1))
        del gi_sc, gj_sc
        loss_out = loss_vec if return_per_batch_loss else loss_vec.sum()
        return loss_out, grad_grid_i, grad_grid_j


# ==============================================================================
# 5. Fused Single-Read Anderson Gram + Linear Combination (Zero 432 MiB Scratch)
# ==============================================================================

_MSL_ANDERSON_3D = """
#include <metal_stdlib>
using namespace metal;

kernel void anderson_gram_blocks_m5(
    device const float* r_new [[buffer(0)]],
    device const float* r0 [[buffer(1)]],
    device const float* r1 [[buffer(2)]],
    device const float* r2 [[buffer(3)]],
    device const float* r3 [[buffer(4)]],
    device const float* r4 [[buffer(5)]],
    device float* out_blocks [[buffer(6)]],
    constant int4& dims [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // Coalesced 256-thread (8 SIMD groups of 32) block reduction:
    // dims = (n_elem_per_b, b_sz, n_cols, block_sz), n_cols <= 5
    // out_blocks: (b_sz, n_blocks, 20) where first 5 are rhs[i] = <d_i, r_new>,
    // next 15 are upper-triangle gram[i, j] (i <= j) for i,j in [0, n_cols).
    threadgroup float smem[8 * 20];

    int n_elem = dims.x;
    int b_sz = dims.y;
    int n_cols = dims.z;
    int block_sz = dims.w;
    int n_blocks = (n_elem + block_sz - 1) / block_sz;
    int blk = int(tgid.x);
    int b = int(tgid.y);
    if (blk >= n_blocks || b >= b_sz) return;

    long base = long(b) * n_elem;
    int start = blk * block_sz;
    int end = min(start + block_sz, n_elem);

    float acc[20];
    for (int c = 0; c < 20; ++c) acc[c] = 0.0f;

    for (int idx = start + int(tid); idx < end; idx += 256) {
        long p = base + idx;
        float rn = r_new[p];
        float d[5];
        d[0] = rn - r0[p];
        if (n_cols > 1) d[1] = rn - r1[p];
        if (n_cols > 2) d[2] = rn - r2[p];
        if (n_cols > 3) d[3] = rn - r3[p];
        if (n_cols > 4) d[4] = rn - r4[p];

        int k = 5;
        for (int i = 0; i < n_cols; ++i) {
            float di = d[i];
            acc[i] += di * rn;
            for (int j = i; j < n_cols; ++j) {
                acc[k++] += di * d[j];
            }
        }
    }

    for (int c = 0; c < 20; ++c) {
        acc[c] = simd_sum(acc[c]);
    }
    if (simd_lane == 0 && simd_id < 8) {
        for (int c = 0; c < 20; ++c) {
            smem[simd_id * 20 + c] = acc[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 20) {
        float s = 0.0f;
        for (int sg = 0; sg < 8; ++sg) {
            s += smem[sg * 20 + tid];
        }
        out_blocks[(long(b) * n_blocks + blk) * 20 + tid] = s;
    }
}

kernel void anderson_lincomb_m5(
    device const float* g_new [[buffer(0)]],
    device const float* r_new [[buffer(1)]],
    device const float* g0 [[buffer(2)]],
    device const float* g1 [[buffer(3)]],
    device const float* g2 [[buffer(4)]],
    device const float* g3 [[buffer(5)]],
    device const float* g4 [[buffer(6)]],
    device const float* r0 [[buffer(7)]],
    device const float* r1 [[buffer(8)]],
    device const float* r2 [[buffer(9)]],
    device const float* r3 [[buffer(10)]],
    device const float* r4 [[buffer(11)]],
    device const float* gamma [[buffer(12)]],
    device float* out_v [[buffer(13)]],
    constant int4& dims [[buffer(14)]],
    uint2 gid [[thread_position_in_grid]]
) {
    // dims = (n_elem_per_b, b_sz, n_cols, 0), gamma: (b_sz, n_cols)
    int idx = int(gid.x);
    int b = int(gid.y);
    int n_elem = dims.x;
    int b_sz = dims.y;
    int n_cols = dims.z;
    if (idx >= n_elem || b >= b_sz) return;

    long p = long(b) * n_elem + idx;
    device const float* gam = gamma + long(b) * n_cols;
    float gn = g_new[p];
    float rn = r_new[p];
    float gnrn = gn + rn;

    float v = gn - gam[0] * (gnrn - g0[p] - r0[p]);
    if (n_cols > 1) v -= gam[1] * (gnrn - g1[p] - r1[p]);
    if (n_cols > 2) v -= gam[2] * (gnrn - g2[p] - r2[p]);
    if (n_cols > 3) v -= gam[3] * (gnrn - g3[p] - r3[p]);
    if (n_cols > 4) v -= gam[4] * (gnrn - g4[p] - r4[p]);
    out_v[p] = v;
}

kernel void anderson_lincomb_vec4_m5(
    device const float4* g_new [[buffer(0)]],
    device const float4* r_new [[buffer(1)]],
    device const float4* g0 [[buffer(2)]],
    device const float4* g1 [[buffer(3)]],
    device const float4* g2 [[buffer(4)]],
    device const float4* g3 [[buffer(5)]],
    device const float4* g4 [[buffer(6)]],
    device const float4* r0 [[buffer(7)]],
    device const float4* r1 [[buffer(8)]],
    device const float4* r2 [[buffer(9)]],
    device const float4* r3 [[buffer(10)]],
    device const float4* r4 [[buffer(11)]],
    device const float* gamma [[buffer(12)]],
    device float4* out_v [[buffer(13)]],
    constant int4& dims [[buffer(14)]],
    uint2 gid [[thread_position_in_grid]]
) {
    // dims = (n_vec4_per_b, b_sz, n_cols, 0), gamma: (b_sz, n_cols)
    int idx4 = int(gid.x);
    int b = int(gid.y);
    int n_vec4 = dims.x;
    int b_sz = dims.y;
    int n_cols = dims.z;
    if (idx4 >= n_vec4 || b >= b_sz) return;

    long p = long(b) * n_vec4 + idx4;
    device const float* gam = gamma + long(b) * n_cols;
    float4 gn = g_new[p];
    float4 rn = r_new[p];
    float4 gnrn = gn + rn;

    float4 v = gn - gam[0] * (gnrn - g0[p] - r0[p]);
    if (n_cols > 1) v -= gam[1] * (gnrn - g1[p] - r1[p]);
    if (n_cols > 2) v -= gam[2] * (gnrn - g2[p] - r2[p]);
    if (n_cols > 3) v -= gam[3] * (gnrn - g3[p] - r3[p]);
    if (n_cols > 4) v -= gam[4] * (gnrn - g4[p] - r4[p]);
    out_v[p] = v;
}
"""


_CUDA_ANDERSON_3D = r"""
extern "C" __global__ void anderson_gram_blocks_m5(
    const float* __restrict__ r_new,
    const float* __restrict__ r0,
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ r3,
    const float* __restrict__ r4,
    float* __restrict__ out_blocks,
    int n_elem,
    int b_sz,
    int n_cols,
    int block_sz
) {
#ifdef __CUDACC__
    __shared__ float smem[8 * 20];
#else
    __shared__ float smem[256 * 20];
#endif

    int n_blocks = (n_elem + block_sz - 1) / block_sz;
    int blk = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    if (blk >= n_blocks || bdim > 256) return;

    int start = blk * block_sz;
    int end = start + block_sz < n_elem ? start + block_sz : n_elem;

    for (int b = blockIdx.y; b < b_sz; b += gridDim.y) {
        float acc[20];
        for (int c = 0; c < 20; ++c) acc[c] = 0.0f;
        long long base = (long long)b * n_elem;

        for (int idx = start + tid; idx < end; idx += bdim) {
            long long p = base + idx;
            float rn = r_new[p];
            float d[5];
            d[0] = rn - r0[p];
            if (n_cols > 1) d[1] = rn - r1[p];
            if (n_cols > 2) d[2] = rn - r2[p];
            if (n_cols > 3) d[3] = rn - r3[p];
            if (n_cols > 4) d[4] = rn - r4[p];

            int k = 5;
            for (int i = 0; i < n_cols; ++i) {
                float di = d[i];
                acc[i] += di * rn;
                for (int j = i; j < n_cols; ++j) {
                    acc[k++] += di * d[j];
                }
            }
        }

#ifdef __CUDACC__
        int lane = tid & 31;
        int wid = tid >> 5;
        int n_warps = (bdim + 31) >> 5;
        for (int offset = 16; offset > 0; offset >>= 1) {
            for (int c = 0; c < 20; ++c) {
                acc[c] += __shfl_down_sync(0xffffffffu, acc[c], offset);
            }
        }
        if (lane == 0 && wid < 8) {
            for (int c = 0; c < 20; ++c) {
                smem[wid * 20 + c] = acc[c];
            }
        }
        __syncthreads();
        if (tid < 20) {
            float s = 0.0f;
            for (int w = 0; w < n_warps; ++w) {
                s += smem[w * 20 + tid];
            }
            out_blocks[((long long)b * n_blocks + blk) * 20 + tid] = s;
        }
        __syncthreads();
#else
        float* my_smem = smem + tid * 20;
        for (int c = 0; c < 20; ++c) my_smem[c] = acc[c];
        __syncthreads();

        for (int stride = bdim >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float* other = my_smem + stride * 20;
                for (int c = 0; c < 20; ++c) {
                    my_smem[c] += other[c];
                }
            }
            __syncthreads();
        }

        if (tid == 0) {
            float* dst = out_blocks + ((long long)b * n_blocks + blk) * 20;
            for (int c = 0; c < 20; ++c) {
                dst[c] = smem[c];
            }
        }
        __syncthreads();
#endif
    }
}

extern "C" __global__ void anderson_lincomb_m5(
    const float* __restrict__ g_new,
    const float* __restrict__ r_new,
    const float* __restrict__ g0,
    const float* __restrict__ g1,
    const float* __restrict__ g2,
    const float* __restrict__ g3,
    const float* __restrict__ g4,
    const float* __restrict__ r0,
    const float* __restrict__ r1,
    const float* __restrict__ r2,
    const float* __restrict__ r3,
    const float* __restrict__ r4,
    const float* __restrict__ gamma,
    float* __restrict__ out_v,
    int n_elem,
    int b_sz,
    int n_cols
) {
    for (int b = blockIdx.y * blockDim.y + threadIdx.y; b < b_sz; b += gridDim.y * blockDim.y) {
        const float* gam = gamma + (long long)b * n_cols;
        float gam0 = gam[0];
        float gam1 = (n_cols > 1) ? gam[1] : 0.0f;
        float gam2 = (n_cols > 2) ? gam[2] : 0.0f;
        float gam3 = (n_cols > 3) ? gam[3] : 0.0f;
        float gam4 = (n_cols > 4) ? gam[4] : 0.0f;
        long long base = (long long)b * n_elem;

        for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n_elem; idx += gridDim.x * blockDim.x) {
            long long p = base + idx;
            float gn = g_new[p];
            float rn = r_new[p];
            float gnrn = gn + rn;

            float v = gn - gam0 * (gnrn - g0[p] - r0[p]);
            if (n_cols > 1) v -= gam1 * (gnrn - g1[p] - r1[p]);
            if (n_cols > 2) v -= gam2 * (gnrn - g2[p] - r2[p]);
            if (n_cols > 3) v -= gam3 * (gnrn - g3[p] - r3[p]);
            if (n_cols > 4) v -= gam4 * (gnrn - g4[p] - r4[p]);
            out_v[p] = v;
        }
    }
}
"""


def fused_anderson_step_m5(
    r_newest: torch.Tensor,
    g_newest: torch.Tensor,
    r_hist: list[torch.Tensor],
    g_hist: list[torch.Tensor],
    eye_reg: torch.Tensor,
    solve_spd_fn,
) -> Optional[torch.Tensor]:
    """Single-read zero-scratch Anderson least-squares step for ``1 <= n_cols <= 5`` on MPS and CUDA NVRTC.

    Eliminates ``432 MiB`` of temporary ``diff_i`` / ``diff_j`` / ``tmp_flat`` allocations and
    ``~150`` chunked ``torch.dot`` launches per Anderson step at ``192x256x256``, using coalesced
    256-thread SIMD / warp-shuffle block reductions on both Apple MPS and NVIDIA CUDA.
    """
    n_cols = len(r_hist) - 1
    if n_cols < 1 or n_cols > 5 or r_newest.dtype != torch.float32:
        return None
    use_mps = has_mps_shader_backend(r_newest.device)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(r_newest.device)
    if not (use_mps or use_cuda):
        return None

    b_sz, n_elem = r_newest.shape
    if n_elem == 0 or b_sz == 0:
        return None

    dev = r_newest.device
    fn_gram = None
    fn_lin = None
    if use_cuda:
        fn_gram = _get_cuda_kernel("anderson_3d", _CUDA_ANDERSON_3D, "anderson_gram_blocks_m5", dev)
        if fn_gram is not None:
            fn_lin = _get_cuda_kernel("anderson_3d", _CUDA_ANDERSON_3D, "anderson_lincomb_m5", dev)
        if fn_gram is None or fn_lin is None:
            return None

    rn = r_newest if r_newest.is_contiguous() else r_newest.contiguous()
    gn = g_newest if g_newest.is_contiguous() else g_newest.contiguous()
    rs = [r_hist[i] if r_hist[i].is_contiguous() else r_hist[i].contiguous() for i in range(n_cols)]
    gs = [g_hist[i] if g_hist[i].is_contiguous() else g_hist[i].contiguous() for i in range(n_cols)]
    while len(rs) < 5:
        rs.append(rn)
        gs.append(gn)

    block_sz = 4096
    n_blocks = max(1, (n_elem + block_sz - 1) // block_sz)
    out_blocks = torch.empty((b_sz, n_blocks, 20), device=dev, dtype=torch.float32)
    if use_mps:
        dims_g = _cached_int4(dev, n_elem, b_sz, n_cols, block_sz)
        lib = _get_msl_lib("anderson_3d", _MSL_ANDERSON_3D)
        lib.anderson_gram_blocks_m5(
            rn, rs[0], rs[1], rs[2], rs[3], rs[4], out_blocks, dims_g,
            threads=(n_blocks * 256, b_sz, 1), group_size=(256, 1, 1),
        )
    else:
        fn_gram(
            grid=(int(n_blocks), min(int(b_sz), 65535), 1),
            block=(256, 1, 1),
            args=[
                rn, rs[0], rs[1], rs[2], rs[3], rs[4], out_blocks,
                int(n_elem), int(b_sz), int(n_cols), int(block_sz),
            ],
        )
    summed = out_blocks.sum(dim=1)  # (b_sz, 20)
    del out_blocks

    rhs = summed[:, :n_cols].unsqueeze(2)
    idx_gather = _get_gram_gather_idx(dev, n_cols)
    gram = summed[:, idx_gather].view(b_sz, n_cols, n_cols) + eye_reg[:n_cols, :n_cols]
    gamma = solve_spd_fn(gram, rhs).squeeze(1).contiguous()  # (b_sz, n_cols)

    out_v = torch.empty_like(gn)
    if use_mps:
        use_vec4 = (
            (n_elem & 3) == 0
            and (gn.storage_offset() & 3) == 0
            and (rn.storage_offset() & 3) == 0
            and all((t.storage_offset() & 3) == 0 for t in gs[:n_cols])
            and all((t.storage_offset() & 3) == 0 for t in rs[:n_cols])
        )
        if use_vec4:
            n_vec4 = n_elem >> 2
            dims_l4 = _cached_int4(dev, n_vec4, b_sz, n_cols, 0)
            lib.anderson_lincomb_vec4_m5(
                gn, rn,
                gs[0], gs[1], gs[2], gs[3], gs[4],
                rs[0], rs[1], rs[2], rs[3], rs[4],
                gamma, out_v, dims_l4,
                threads=(n_vec4, b_sz, 1),
            )
        else:
            dims_l = _cached_int4(dev, n_elem, b_sz, n_cols, 0)
            lib.anderson_lincomb_m5(
                gn, rn,
                gs[0], gs[1], gs[2], gs[3], gs[4],
                rs[0], rs[1], rs[2], rs[3], rs[4],
                gamma, out_v, dims_l,
                threads=(n_elem, b_sz, 1),
            )
    else:
        gx = min(_ceil_div(n_elem, 256), 1_048_576)
        gy = min(int(b_sz), 65535)
        fn_lin(
            grid=(gx, gy, 1),
            block=(256, 1, 1),
            args=[
                gn, rn,
                gs[0], gs[1], gs[2], gs[3], gs[4],
                rs[0], rs[1], rs[2], rs[3], rs[4],
                gamma, out_v,
                int(n_elem), int(b_sz), int(n_cols),
            ],
        )
    return out_v


# ==============================================================================
# 6. Zero-Transpose Separable 1-D Discrete Gaussian Filter (MPS MSL & CUDA NVRTC)
# ==============================================================================

_MSL_SEP_GAUSS_3D = """
#include <metal_stdlib>
using namespace metal;

kernel void sep_gauss_z_3d(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const float* w [[buffer(2)]],
    constant int4& dims [[buffer(3)]],
    constant int4& cfg [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // dims = (nxc, ny, nz, nb), cfg = (klen, pad_zero, 0, 0)
    int ixc = int(gid.x), iy = int(gid.y), iz_b = int(gid.z);
    int nxc = dims.x, ny = dims.y, nz = dims.z, nb = dims.w;
    if (ixc >= nxc || iy >= ny || iz_b >= nz * nb) return;
    int klen = cfg.x;
    int pad_zero = cfg.y;
    int rad = klen >> 1;
    int b = iz_b / nz;
    int iz = iz_b % nz;
    long plane = long(ny) * nxc;
    long base = (long(b) * nz * ny + iy) * nxc + ixc;
    float acc = 0.0f;
    if (pad_zero != 0) {
        for (int t = 0; t < klen; ++t) {
            int pz = iz + t - rad;
            if (pz >= 0 && pz < nz) {
                acc += w[t] * src[base + long(pz) * plane];
            }
        }
    } else {
        for (int t = 0; t < klen; ++t) {
            int pz = clamp(iz + t - rad, 0, nz - 1);
            acc += w[t] * src[base + long(pz) * plane];
        }
    }
    dst[base + long(iz) * plane] = acc;
}

kernel void sep_gauss_y_3d(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const float* w [[buffer(2)]],
    constant int4& dims [[buffer(3)]],
    constant int4& cfg [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // dims = (nxc, ny, n_planes, 0), cfg = (klen, pad_zero, 0, 0)
    int ixc = int(gid.x), iy = int(gid.y), iz_b = int(gid.z);
    int nxc = dims.x, ny = dims.y, n_planes = dims.z;
    if (ixc >= nxc || iy >= ny || iz_b >= n_planes) return;
    int klen = cfg.x;
    int pad_zero = cfg.y;
    int rad = klen >> 1;
    long base = long(iz_b) * ny * nxc + ixc;
    float acc = 0.0f;
    if (pad_zero != 0) {
        for (int t = 0; t < klen; ++t) {
            int py = iy + t - rad;
            if (py >= 0 && py < ny) {
                acc += w[t] * src[base + long(py) * nxc];
            }
        }
    } else {
        for (int t = 0; t < klen; ++t) {
            int py = clamp(iy + t - rad, 0, ny - 1);
            acc += w[t] * src[base + long(py) * nxc];
        }
    }
    dst[base + long(iy) * nxc] = acc;
}

kernel void sep_gauss_x_3d(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const float* w [[buffer(2)]],
    constant int4& dims [[buffer(3)]],
    constant int4& cfg [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // dims = (nxc, ny, n_planes, nx), cfg = (klen, pad_zero, nc, 0)
    int ixc = int(gid.x), iy = int(gid.y), iz_b = int(gid.z);
    int nxc = dims.x, ny = dims.y, n_planes = dims.z, nx = dims.w;
    if (ixc >= nxc || iy >= ny || iz_b >= n_planes) return;
    int klen = cfg.x;
    int pad_zero = cfg.y;
    int nc = cfg.z;
    int rad = klen >> 1;
    int ix = (nc == 1) ? ixc : (ixc / nc);
    int ic = (nc == 1) ? 0 : (ixc - ix * nc);
    long row_base = (long(iz_b) * ny + iy) * nxc + ic;
    float acc = 0.0f;
    if (pad_zero != 0) {
        for (int t = 0; t < klen; ++t) {
            int px = ix + t - rad;
            if (px >= 0 && px < nx) {
                acc += w[t] * src[row_base + long(px) * nc];
            }
        }
    } else {
        for (int t = 0; t < klen; ++t) {
            int px = clamp(ix + t - rad, 0, nx - 1);
            acc += w[t] * src[row_base + long(px) * nc];
        }
    }
    dst[row_base + long(ix) * nc] = acc;
}
"""

_CUDA_SEP_GAUSS_3D = r"""
__device__ inline int gauss_clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

extern "C" __global__ void sep_gauss_z_3d(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ w,
    int nxc,
    int ny,
    int nz,
    int nb,
    int klen,
    int pad_zero
) {
    int ixc = blockIdx.x * blockDim.x + threadIdx.x;
    if (ixc >= nxc) return;
    int rad = klen >> 1;
    long long plane = (long long)ny * nxc;
    int nz_total = nz * nb;

    for (int iy = blockIdx.y * blockDim.y + threadIdx.y; iy < ny; iy += gridDim.y * blockDim.y) {
        for (int iz_b = blockIdx.z * blockDim.z + threadIdx.z; iz_b < nz_total; iz_b += gridDim.z * blockDim.z) {
            int b = iz_b / nz;
            int iz = iz_b - b * nz;
            long long base = ((long long)b * nz * ny + iy) * nxc + ixc;
            float acc = 0.0f;
            if (pad_zero != 0) {
                for (int t = 0; t < klen; ++t) {
                    int pz = iz + t - rad;
                    if (pz >= 0 && pz < nz) {
                        acc += w[t] * src[base + (long long)pz * plane];
                    }
                }
            } else {
                for (int t = 0; t < klen; ++t) {
                    int pz = gauss_clamp_i(iz + t - rad, 0, nz - 1);
                    acc += w[t] * src[base + (long long)pz * plane];
                }
            }
            dst[base + (long long)iz * plane] = acc;
        }
    }
}

extern "C" __global__ void sep_gauss_y_3d(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ w,
    int nxc,
    int ny,
    int n_planes,
    int klen,
    int pad_zero
) {
    int ixc = blockIdx.x * blockDim.x + threadIdx.x;
    if (ixc >= nxc) return;
    int rad = klen >> 1;

    for (int iy = blockIdx.y * blockDim.y + threadIdx.y; iy < ny; iy += gridDim.y * blockDim.y) {
        for (int iz_b = blockIdx.z * blockDim.z + threadIdx.z; iz_b < n_planes; iz_b += gridDim.z * blockDim.z) {
            long long base = (long long)iz_b * ny * nxc + ixc;
            float acc = 0.0f;
            if (pad_zero != 0) {
                for (int t = 0; t < klen; ++t) {
                    int py = iy + t - rad;
                    if (py >= 0 && py < ny) {
                        acc += w[t] * src[base + (long long)py * nxc];
                    }
                }
            } else {
                for (int t = 0; t < klen; ++t) {
                    int py = gauss_clamp_i(iy + t - rad, 0, ny - 1);
                    acc += w[t] * src[base + (long long)py * nxc];
                }
            }
            dst[base + (long long)iy * nxc] = acc;
        }
    }
}

extern "C" __global__ void sep_gauss_x_3d(
    const float* __restrict__ src,
    float* __restrict__ dst,
    const float* __restrict__ w,
    int nxc,
    int ny,
    int n_planes,
    int nx,
    int nc,
    int klen,
    int pad_zero
) {
    int ixc = blockIdx.x * blockDim.x + threadIdx.x;
    if (ixc >= nxc) return;
    int rad = klen >> 1;
    int ix = (nc == 1) ? ixc : (ixc / nc);
    int ic = (nc == 1) ? 0 : (ixc - ix * nc);

    for (int iy = blockIdx.y * blockDim.y + threadIdx.y; iy < ny; iy += gridDim.y * blockDim.y) {
        for (int iz_b = blockIdx.z * blockDim.z + threadIdx.z; iz_b < n_planes; iz_b += gridDim.z * blockDim.z) {
            long long row_base = ((long long)iz_b * ny + iy) * nxc + ic;
            float acc = 0.0f;
            if (pad_zero != 0) {
                for (int t = 0; t < klen; ++t) {
                    int px = ix + t - rad;
                    if (px >= 0 && px < nx) {
                        acc += w[t] * src[row_base + (long long)px * nc];
                    }
                }
            } else {
                for (int t = 0; t < klen; ++t) {
                    int px = gauss_clamp_i(ix + t - rad, 0, nx - 1);
                    acc += w[t] * src[row_base + (long long)px * nc];
                }
            }
            dst[row_base + (long long)ix * nc] = acc;
        }
    }
}
"""


def fused_separable_gaussian_3d(
    grid_cl: torch.Tensor,
    kernels_zyx: Sequence[Optional[torch.Tensor]],
    *,
    channels_last: bool = True,
    mode: str = "replicate",
) -> Optional[torch.Tensor]:
    """Zero-transpose, zero-``F.pad`` separable 1-D discrete Gaussian filter for 3-D ``float32``
    tensors on Apple MPS (MSL) and NVIDIA CUDA (NVRTC).

    Supports both ``channels_last=True`` ``(B, Z, Y, X, C)`` and ``channels_last=False``
    ``(B, C, Z, Y, X)`` layouts natively without ``movedim`` or ``permute``, and both
    ``mode='replicate'`` (exact ``clamp(idx + k, 0, N - 1)``) and ``mode='constant'`` / ``'zeros'``.
    Returns ``None`` when autograd is active or custom GPU kernels are unavailable.
    """
    if (
        grid_cl.ndim != 5
        or grid_cl.dtype != torch.float32
        or len(kernels_zyx) != 3
        or (grid_cl.requires_grad and torch.is_grad_enabled())
        or mode not in ("replicate", "constant", "zeros")
    ):
        return None

    use_mps = has_mps_shader_backend(grid_cl.device)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(grid_cl.device)
    if not (use_mps or use_cuda):
        return None

    if channels_last:
        nb, nz, ny, nx, nc = (int(s) for s in grid_cl.shape)
    else:
        b_in, c_in, nz, ny, nx = (int(s) for s in grid_cl.shape)
        nb = b_in * c_in
        nc = 1

    if nb == 0 or nz == 0 or ny == 0 or nx == 0 or nc == 0:
        return grid_cl if grid_cl.is_contiguous() else grid_cl.contiguous()

    dev = grid_cl.device
    active_passes: list[Tuple[int, torch.Tensor, int]] = []
    for ax_idx, k in enumerate(kernels_zyx):
        if k is None:
            continue
        k1d = k.reshape(-1)
        klen = int(k1d.numel())
        if klen == 0 or klen % 2 == 0 or klen > 255:
            return None
        active_passes.append((ax_idx, k1d.to(device=dev, dtype=torch.float32).contiguous(), klen))

    if not active_passes:
        return grid_cl if grid_cl.is_contiguous() else grid_cl.contiguous()

    cuda_fns: dict[int, object] = {}
    if use_cuda:
        ax_names = {0: "sep_gauss_z_3d", 1: "sep_gauss_y_3d", 2: "sep_gauss_x_3d"}
        for ax_idx, _, _ in active_passes:
            fn = _get_cuda_kernel("sep_gauss_3d", _CUDA_SEP_GAUSS_3D, ax_names[ax_idx], dev)
            if fn is None:
                return None
            cuda_fns[ax_idx] = fn

    src_c = grid_cl if grid_cl.is_contiguous() else grid_cl.contiguous()
    nxc = nx * nc
    n_planes = nb * nz
    pad_zero = 1 if mode in ("constant", "zeros") else 0

    buf1 = torch.empty_like(src_c)
    buf2 = torch.empty_like(src_c) if len(active_passes) >= 2 else None
    lib_msl = _get_msl_lib("sep_gauss_3d", _MSL_SEP_GAUSS_3D) if use_mps else None

    gx = _ceil_div(nxc, 32)
    gy = min(_ceil_div(ny, 8), 65535)
    gz = min(n_planes, 65535)

    cur_in = src_c
    cur_out = buf1
    for step_idx, (ax_idx, w_t, klen) in enumerate(active_passes):
        if use_mps:
            if ax_idx == 0:
                dims_t = torch.tensor([nxc, ny, nz, nb], device=dev, dtype=torch.int32)
                cfg_t = torch.tensor([klen, pad_zero, 0, 0], device=dev, dtype=torch.int32)
                lib_msl.sep_gauss_z_3d(cur_in, cur_out, w_t, dims_t, cfg_t, threads=(nxc, ny, n_planes))
            elif ax_idx == 1:
                dims_t = torch.tensor([nxc, ny, n_planes, 0], device=dev, dtype=torch.int32)
                cfg_t = torch.tensor([klen, pad_zero, 0, 0], device=dev, dtype=torch.int32)
                lib_msl.sep_gauss_y_3d(cur_in, cur_out, w_t, dims_t, cfg_t, threads=(nxc, ny, n_planes))
            else:
                dims_t = torch.tensor([nxc, ny, n_planes, nx], device=dev, dtype=torch.int32)
                cfg_t = torch.tensor([klen, pad_zero, nc, 0], device=dev, dtype=torch.int32)
                lib_msl.sep_gauss_x_3d(cur_in, cur_out, w_t, dims_t, cfg_t, threads=(nxc, ny, n_planes))
        else:
            fn = cuda_fns[ax_idx]
            if ax_idx == 0:
                fn(
                    grid=(gx, gy, gz),
                    block=(32, 8, 1),
                    args=[cur_in, cur_out, w_t, int(nxc), int(ny), int(nz), int(nb), int(klen), int(pad_zero)],
                )
            elif ax_idx == 1:
                fn(
                    grid=(gx, gy, gz),
                    block=(32, 8, 1),
                    args=[cur_in, cur_out, w_t, int(nxc), int(ny), int(n_planes), int(klen), int(pad_zero)],
                )
            else:
                fn(
                    grid=(gx, gy, gz),
                    block=(32, 8, 1),
                    args=[cur_in, cur_out, w_t, int(nxc), int(ny), int(n_planes), int(nx), int(nc), int(klen), int(pad_zero)],
                )
        if step_idx + 1 < len(active_passes):
            cur_in = cur_out
            cur_out = buf2 if cur_in is buf1 else buf1

    if cur_out is buf1 and buf2 is not None:
        del buf2
    elif buf2 is not None and cur_out is buf2:
        del buf1
    return cur_out
