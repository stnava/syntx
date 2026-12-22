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

from collections import OrderedDict
import logging
import math
import os
import threading
from typing import Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_logger = logging.getLogger(__name__)

_CACHE_LOCK = threading.Lock()
_MSL_LIBRARY_CACHE: dict[str, object] = {}
_MPS_SHADER_FAILED: bool = False
_MPS_SHADER_WARNED: bool = False
_CUDA_KERNEL_CACHE: dict[tuple[str, str], object] = {}
_CONST_INT4_CACHE: OrderedDict[tuple[str, int, int, int, int], torch.Tensor] = OrderedDict()
_CONST_FLOAT4_CACHE: OrderedDict[tuple[str, float, float, float, float], torch.Tensor] = OrderedDict()
_ZERO_VEC3_CACHE: dict[str, torch.Tensor] = {}
_EYE3_CACHE: dict[str, torch.Tensor] = {}
_GRAM_GATHER_IDX_CACHE: dict[tuple[str, int], torch.Tensor] = {}
_DISABLE_CUSTOM_KERNELS: bool = os.environ.get("SYNTX_DISABLE_CUSTOM_KERNELS", "0") == "1"
_CUDA_NVRTC_FAILED: bool = False
_CUDA_NVRTC_WARNED: bool = False


def _cached_int4(dev: torch.device, a: int, b: int, c: int, d: int) -> torch.Tensor:
    key = (str(dev), int(a), int(b), int(c), int(d))
    with _CACHE_LOCK:
        t = _CONST_INT4_CACHE.get(key)
        if t is not None:
            _CONST_INT4_CACHE.move_to_end(key)
            return t
        if len(_CONST_INT4_CACHE) >= 2048:
            _CONST_INT4_CACHE.popitem(last=False)
        t = torch.tensor([int(a), int(b), int(c), int(d)], device=dev, dtype=torch.int32)
        _CONST_INT4_CACHE[key] = t
        return t


def _cached_float4(dev: torch.device, a: float, b: float, c: float, d: float) -> torch.Tensor:
    key = (str(dev), float(a), float(b), float(c), float(d))
    with _CACHE_LOCK:
        t = _CONST_FLOAT4_CACHE.get(key)
        if t is not None:
            _CONST_FLOAT4_CACHE.move_to_end(key)
            return t
        if len(_CONST_FLOAT4_CACHE) >= 2048:
            _CONST_FLOAT4_CACHE.popitem(last=False)
        t = torch.tensor([float(a), float(b), float(c), float(d)], device=dev, dtype=torch.float32)
        _CONST_FLOAT4_CACHE[key] = t
        return t


def _cached_zero_vec3(dev: torch.device) -> torch.Tensor:
    key = str(dev)
    with _CACHE_LOCK:
        t = _ZERO_VEC3_CACHE.get(key)
        if t is None:
            t = torch.zeros((3,), device=dev, dtype=torch.float32)
            _ZERO_VEC3_CACHE[key] = t
        return t


def _cached_eye3(dev: torch.device) -> torch.Tensor:
    key = str(dev)
    with _CACHE_LOCK:
        t = _EYE3_CACHE.get(key)
        if t is None:
            t = torch.eye(3, device=dev, dtype=torch.float32).contiguous()
            _EYE3_CACHE[key] = t
        return t


def _get_gram_gather_idx(dev: torch.device, n_cols: int) -> torch.Tensor:
    key = (str(dev), int(n_cols))
    with _CACHE_LOCK:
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
    if _custom_kernels_disabled() or _MPS_SHADER_FAILED:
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
    """Compile (once) and return a Metal shader library, or ``None`` (disabling MPS shaders) on error."""
    global _MPS_SHADER_FAILED, _MPS_SHADER_WARNED
    if _custom_kernels_disabled() or _MPS_SHADER_FAILED:
        return None
    with _CACHE_LOCK:
        lib = _MSL_LIBRARY_CACHE.get(name)
        if lib is not None:
            return lib
    try:
        lib = torch.mps.compile_shader(source)
    except Exception as exc:  # noqa: BLE001 -- any Metal compiler/driver failure falls back to ATen
        with _CACHE_LOCK:
            _MPS_SHADER_FAILED = True
            if not _MPS_SHADER_WARNED:
                _MPS_SHADER_WARNED = True
                _logger.warning(
                    "syntx: Metal shader compilation failed for %s (%s); "
                    "falling back seamlessly to PyTorch ATen operators.",
                    name,
                    exc,
                )
        return None
    with _CACHE_LOCK:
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
    with _CACHE_LOCK:
        fn = _CUDA_KERNEL_CACHE.get(cache_key)
        if fn is not None:
            return fn
    try:
        if isinstance(device, torch.device) and device.type == "cuda" and torch.cuda.is_available():
            with torch.cuda.device(dev_idx):
                fn = torch.cuda._compile_kernel(cuda_src, kernel_name)
        else:
            fn = torch.cuda._compile_kernel(cuda_src, kernel_name)
    except Exception as exc:  # noqa: BLE001 -- any NVRTC/driver failure falls back to ATen
        with _CACHE_LOCK:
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
    with _CACHE_LOCK:
        _CUDA_KERNEL_CACHE[cache_key] = fn
    return fn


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
        d_mat = _cached_eye3(dev)
    else:
        d_mat = d_rev_inv.to(device=dev, dtype=torch.float32).reshape(3, 3).contiguous()

    if use_mps:
        lib = _get_msl_lib("jacobian_3d", _MSL_JACOBIAN_3D)
        if lib is None:
            return None
        dims_t = _cached_int4(dev, nx, ny, nz, b)
        steps_t = _cached_float4(dev, float(steps_zyx[0]), float(steps_zyx[1]), float(steps_zyx[2]), 0.0)
        out = torch.empty((b, nz, ny, nx), device=dev, dtype=torch.float32)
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
        lib = _get_msl_lib("jacobian_3d", _MSL_JACOBIAN_3D)
        if lib is None:
            return None
        dims_t = _cached_int4(dev, nx, ny, nz, b)
        flags_t = _cached_int4(dev, inc4, 0, 0, 0)
        steps_s = _cached_float4(dev, float(steps_zyx[0]), float(steps_zyx[1]), float(steps_zyx[2]), float(s_d))
        out = torch.empty((b, nz, ny, nx), device=dev, dtype=torch.float32)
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
    // dims = (n_vox, b_sz, flags, 0), flags: bit0=has_base, bit1=base_bcast, bit2=has_bias, bit3=sub_x
    int vox = int(gid.x);
    int b = int(gid.y);
    int n_vox = dims.x;
    int b_sz = dims.y;
    if (vox >= n_vox || b >= b_sz) return;

    int flags = dims.z;
    int has_base = flags & 1;
    int base_bcast = (flags >> 1) & 1;
    int has_bias = (flags >> 2) & 1;
    int sub_x = (flags >> 3) & 1;

    long idx = (long(b) * n_vox + vox) * 3;
    float px = x[idx + 0];
    float py = x[idx + 1];
    float pz = x[idx + 2];
    if (has_base) {
        long b_idx = (base_bcast ? long(vox) : (long(b) * n_vox + vox)) * 3;
        if (sub_x) {
            px = base[b_idx + 0] - px;
            py = base[b_idx + 1] - py;
            pz = base[b_idx + 2] - pz;
        } else {
            px += base[b_idx + 0];
            py += base[b_idx + 1];
            pz += base[b_idx + 2];
        }
    } else if (sub_x) {
        px = -px;
        py = -py;
        pz = -pz;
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
    int sub_x = (flags >> 3) & 1;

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
                if (sub_x) {
                    px = base[b_idx + 0] - px;
                    py = base[b_idx + 1] - py;
                    pz = base[b_idx + 2] - pz;
                } else {
                    px += base[b_idx + 0];
                    py += base[b_idx + 1];
                    pz += base[b_idx + 2];
                }
            } else if (sub_x) {
                px = -px;
                py = -py;
                pz = -pz;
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
    subtract_x: bool = False,
) -> Optional[torch.Tensor]:
    """Fused single-pass ``((add_base +/- x) @ m_mat + bias)`` for ``(..., 3)`` ``float32`` fields on MPS & CUDA NVRTC.

    Replaces ``MPSMatrixMultiplication`` / ``cuBLAS`` ``(N, 3) @ (3, 3)`` GEMM + separate ``+``/``-`` kernels
    (~37.0 ms -> ~1.2 ms at ``(2, 192, 256, 256, 3)`` on Apple MPS; 3 -> 1 HBM round-trips on CUDA,
    with ``0.0`` bitwise ``float32`` difference). Supports ``add_base.shape[0] == 1`` broadcast over
    ``x.shape[0] = B`` and ``subtract_x=True`` for ``(add_base - x) @ m_mat + bias``.
    Returns ``None`` when autograd is active or inputs are not on a fast path.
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

    flags = (
        (1 if has_base else 0)
        | (base_bcast << 1)
        | ((1 if has_bias else 0) << 2)
        | ((1 if subtract_x else 0) << 3)
    )

    if use_mps:
        lib = _get_msl_lib("lncc_3d", _MSL_LNCC_3D)
        if lib is None:
            return None
        out = torch.empty_like(x_c)
        dims_t = _cached_int4(dev, n_vox, b_sz, flags, 0)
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
                lib = _get_msl_lib("lncc_3d", _MSL_LNCC_3D)
                if lib is not None:
                    x_c = x if x.is_contiguous() else x.contiguous()
                    dev = x_c.device
                    pad = window_size // 2
                    inc = 1 if count_include_pad else 0
                    p_xy = _cached_int4(dev, nx, ny, n_planes, pad | (inc << 8))
                    p_z = _cached_int4(dev, nx, ny, nz, pad | (inc << 8) | (n_bc << 9))
                    buf1 = torch.empty_like(x_c)
                    buf2 = torch.empty_like(x_c)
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
            lib = _get_msl_lib("lncc_3d", _MSL_LNCC_3D)
            if lib is not None:
                img_c = img if img.is_contiguous() else img.contiguous()
                grid_c = grid if grid.is_contiguous() else grid.contiguous()
                dev = img_c.device
                out_val = torch.empty((b, 1, noz, noy, nox), device=dev, dtype=torch.float32)
                out_dgrid = torch.empty((b, noz, noy, nox, 3), device=dev, dtype=torch.float32)
                dims_t = _cached_int4(dev, nox, noy, noz, b)
                flags = (1 if padding_mode == "border" else 0) | ((1 if (b_img == 1 and b > 1) else 0) << 1)
                cfg_t = _cached_int4(dev, nix, niy, niz, flags)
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
            lib = _get_msl_lib("lncc_3d", _MSL_LNCC_3D)
            if lib is None:
                return None
            moved = torch.empty((b_sz, 1, noz, noy, nox), device=dev, dtype=torch.float32)
            d_moved_dwarp = torch.empty((b_sz, noz, noy, nox, 3), device=dev, dtype=torch.float32)
            dims_t = _cached_int4(dev, nox, noy, noz, b_sz)
            cfg_t = _cached_int4(dev, nix, niy, niz, flags)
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


class ExactLNCC1SidedGridFunction(torch.autograd.Function):
    """Differentiable zero-intermediate 3-D 1-sided LNCC / CC^2 w.r.t. ``sample_grid`` (for ``tvf`` & ``syngs``)."""

    @staticmethod
    def forward(
        ctx,
        moving_img: torch.Tensor,
        sample_grid: torch.Tensor,
        lncc_m_c: torch.Tensor,
        lncc_safe_j_var: torch.Tensor,
        window_size: int,
        pad_ratios: Tuple[torch.Tensor, ...],
        squared: bool = True,
        lncc_j_valid: Optional[torch.Tensor] = None,
        padding_mode: str = "zeros",
    ) -> torch.Tensor:
        loss, grad_grid = exact_lncc_1sided_loss_and_grad_3d(
            moving_img.to(torch.float32),
            sample_grid.to(torch.float32),
            lncc_m_c,
            lncc_safe_j_var,
            int(window_size),
            pad_ratios,
            squared=bool(squared),
            lncc_j_valid=lncc_j_valid,
            padding_mode=padding_mode,
        )
        ctx.save_for_backward(grad_grid if ctx.needs_input_grad[1] else torch.empty((0,), device=sample_grid.device))
        ctx.grid_dtype = sample_grid.dtype
        return loss.to(sample_grid.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.needs_input_grad[1]:
            return None, None, None, None, None, None, None, None, None
        (grad_grid,) = ctx.saved_tensors
        return None, (grad_grid * grad_out.to(torch.float32)).to(ctx.grid_dtype), None, None, None, None, None, None, None


class ExactLNCC2SidedGridFunction(torch.autograd.Function):
    """Differentiable zero-intermediate 3-D 2-sided LNCC / CC^2 w.r.t. ``(grid_i, grid_j)`` (for ``tvf`` & ``syngs``)."""

    @staticmethod
    def forward(
        ctx,
        i_img: torch.Tensor,
        grid_i: torch.Tensor,
        j_img: torch.Tensor,
        grid_j: torch.Tensor,
        window_size: int,
        pad_ratios: Tuple[torch.Tensor, ...],
        squared: bool = True,
        in_bounds_mask: Optional[torch.Tensor] = None,
        padding_mode: str = "zeros",
    ) -> torch.Tensor:
        loss, g_i, g_j = exact_lncc_2sided_loss_and_grad_3d(
            i_img.to(torch.float32),
            grid_i.to(torch.float32),
            j_img.to(torch.float32),
            grid_j.to(torch.float32),
            int(window_size),
            pad_ratios,
            squared=bool(squared),
            in_bounds_mask=in_bounds_mask,
            padding_mode=padding_mode,
        )
        empty = torch.empty((0,), device=grid_i.device)
        ctx.save_for_backward(
            g_i if ctx.needs_input_grad[1] else empty,
            g_j if ctx.needs_input_grad[3] else empty,
        )
        ctx.dtype_i = grid_i.dtype
        ctx.dtype_j = grid_j.dtype
        return loss.to(grid_i.dtype)

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        g_i, g_j = ctx.saved_tensors
        go = grad_out.to(torch.float32)
        di = (g_i * go).to(ctx.dtype_i) if ctx.needs_input_grad[1] else None
        dj = (g_j * go).to(ctx.dtype_j) if ctx.needs_input_grad[3] else None
        return None, di, None, dj, None, None, None, None, None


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
        lib = _get_msl_lib("genericlabel_3d", _MSL_GENERICLABEL_3D)
        if lib is None:
            return None
        out = torch.empty((n_pts,), device=dev, dtype=torch.float32)
        dims_t = _cached_int4(dev, nx, ny, nz, n_pts)
        cfg_t = _cached_float4(dev, float(defaultvalue), 0.0, 0.0, 0.0)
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
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid_u [[thread_index_in_threadgroup]]
) {
    // Coalesced 64-thread threadgroup row-partitioned histogram reduction (matching _CUDA_PARZEN_MI_3D):
    // tgid.x = blk in [0, n_blocks), tgid.y = m in [0, m_poses), group_size = (64, 1, 1)
    // dims = (n_samp, m_poses, num_bins | (flags << 16), block_sz), cfg = (min_val, max_val, scale, pad)
    threadgroup float shist[4096];
    threadgroup uchar s_valid[64];
    threadgroup ushort4 s_mb[64];
    threadgroup float4 s_mw[64];
    threadgroup ushort4 s_fi[64];
    threadgroup float4 s_fw[64];

    int n_samp = dims.x;
    int m_poses = dims.y;
    int k_bins = dims.z & 0xFFFF;
    int flags = (dims.z >> 16) & 0xFF;
    int block_sz = dims.w;
    int n_blocks = (n_samp + block_sz - 1) / block_sz;
    int blk = int(tgid.x);
    int m = int(tgid.y);
    int tid = int(tid_u);
    if (blk >= n_blocks || m >= m_poses || k_bins > 64) return;

    float min_v = cfg.x;
    float max_v = cfg.y;
    float scale_bin = cfg.z;
    float pad = cfg.w;
    bool per_frame_fi = (flags & 1) != 0;
    bool has_pw = (flags & 2) != 0;
    bool pw_bcast = (flags & 4) != 0;

    int kk = k_bins * k_bins;
    for (int idx = tid; idx < kk; idx += 64) {
        shist[idx] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int s_start = blk * block_sz;
    int s_end = min(s_start + block_sz, n_samp);
    device const float* mv_row = mv_vals + long(m) * n_samp;
    long fi_base = per_frame_fi ? (long(m) * n_samp * 4) : 0L;
    long pw_base = (has_pw && !pw_bcast) ? (long(m) * n_samp) : 0L;

    for (int tile_s = s_start; tile_s < s_end; tile_s += 64) {
        int tile_len = min(64, s_end - tile_s);
        if (tid < tile_len) {
            int s = tile_s + tid;
            float raw_x = mv_row[s];
            float pw = has_pw ? pt_weights[pw_base + s] : 1.0f;
            if (!isfinite(raw_x) || pw == 0.0f) {
                s_valid[tid] = 0;
            } else {
                s_valid[tid] = 1;
                float v_clean = clamp(raw_x, min_v, max_v);
                float u = pad + (v_clean - min_v) * scale_bin;
                int k0 = int(floor(u));
                float d = u - float(k0);
                float omd = 1.0f - d;

                s_mb[tid] = ushort4(
                    ushort(clamp(k0 - 1, 0, k_bins - 1)),
                    ushort(clamp(k0,     0, k_bins - 1)),
                    ushort(clamp(k0 + 1, 0, k_bins - 1)),
                    ushort(clamp(k0 + 2, 0, k_bins - 1))
                );
                s_mw[tid] = float4(
                    (1.0f / 6.0f) * omd * omd * omd,
                    (2.0f / 3.0f) - d * d + 0.5f * d * d * d,
                    (1.0f / 6.0f) + 0.5f * d + 0.5f * d * d - 0.5f * d * d * d,
                    (1.0f / 6.0f) * d * d * d
                );
                device const int* f_i = fi_idx4 + fi_base + long(s) * 4;
                device const float* f_w = fi_w4 + fi_base + long(s) * 4;
                s_fi[tid] = ushort4(ushort(f_i[0]), ushort(f_i[1]), ushort(f_i[2]), ushort(f_i[3]));
                s_fw[tid] = float4(f_w[0] * pw, f_w[1] * pw, f_w[2] * pw, f_w[3] * pw);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < k_bins) {
            ushort row_u = ushort(tid);
            threadgroup float* row_p = shist + tid * k_bins;
            for (int t = 0; t < tile_len; ++t) {
                if (s_valid[t] == 0) continue;
                ushort4 mb_t = s_mb[t];
                if (mb_t.x != row_u && mb_t.y != row_u && mb_t.z != row_u && mb_t.w != row_u) continue;
                float4 mw_t = s_mw[t];
                ushort4 fi_t = s_fi[t];
                float4 fw_t = s_fw[t];
                if (mb_t.x == row_u) {
                    row_p[fi_t.x] += mw_t.x * fw_t.x;
                    row_p[fi_t.y] += mw_t.x * fw_t.y;
                    row_p[fi_t.z] += mw_t.x * fw_t.z;
                    row_p[fi_t.w] += mw_t.x * fw_t.w;
                }
                if (mb_t.y == row_u) {
                    row_p[fi_t.x] += mw_t.y * fw_t.x;
                    row_p[fi_t.y] += mw_t.y * fw_t.y;
                    row_p[fi_t.z] += mw_t.y * fw_t.z;
                    row_p[fi_t.w] += mw_t.y * fw_t.w;
                }
                if (mb_t.z == row_u) {
                    row_p[fi_t.x] += mw_t.z * fw_t.x;
                    row_p[fi_t.y] += mw_t.z * fw_t.y;
                    row_p[fi_t.z] += mw_t.z * fw_t.z;
                    row_p[fi_t.w] += mw_t.z * fw_t.w;
                }
                if (mb_t.w == row_u) {
                    row_p[fi_t.x] += mw_t.w * fw_t.x;
                    row_p[fi_t.y] += mw_t.w * fw_t.y;
                    row_p[fi_t.z] += mw_t.w * fw_t.z;
                    row_p[fi_t.w] += mw_t.w * fw_t.w;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* h_out = joint_blocks + (long(m) * n_blocks + blk) * long(kk);
    for (int idx = tid; idx < kk; idx += 64) {
        h_out[idx] = shist[idx];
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
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid_u [[thread_index_in_threadgroup]]
) {
    // Symmetric 2-sided register-Parzen joint histogram (64-thread threadgroup row-partitioned):
    // dims = (n_samp, b_sz, k_bins | (has_mask << 16), block_sz)
    threadgroup float shist[4096];
    threadgroup uchar s_valid[64];
    threadgroup ushort4 s_bx[64];
    threadgroup float4 s_wx[64];
    threadgroup ushort4 s_by[64];
    threadgroup float4 s_wy[64];

    int n_samp = dims.x;
    int b_sz = dims.y;
    int k_bins = dims.z & 0xFFFF;
    bool has_mask = ((dims.z >> 16) & 1) != 0;
    int block_sz = dims.w;
    int n_blocks = (n_samp + block_sz - 1) / block_sz;
    int blk = int(tgid.x);
    int b = int(tgid.y);
    int tid = int(tid_u);
    if (blk >= n_blocks || b >= b_sz || k_bins > 64) return;

    float min_v = cfg.x;
    float max_v = cfg.y;
    float scale_bin = cfg.z;
    float pad = cfg.w;

    int kk = k_bins * k_bins;
    for (int idx = tid; idx < kk; idx += 64) {
        shist[idx] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    int s_start = blk * block_sz;
    int s_end = min(s_start + block_sz, n_samp);
    long base = long(b) * n_samp;

    for (int tile_s = s_start; tile_s < s_end; tile_s += 64) {
        int tile_len = min(64, s_end - tile_s);
        if (tid < tile_len) {
            int s = tile_s + tid;
            if (has_mask && mask_vals[base + s] <= 0.5f) {
                s_valid[tid] = 0;
            } else {
                float rx = i_vals[base + s];
                float ry = j_vals[base + s];
                if (!isfinite(rx) || !isfinite(ry)) {
                    s_valid[tid] = 0;
                } else {
                    s_valid[tid] = 1;
                    float ux = pad + (clamp(rx, min_v, max_v) - min_v) * scale_bin;
                    int kx = int(floor(ux));
                    float dx = ux - float(kx), omdx = 1.0f - dx;
                    s_bx[tid] = ushort4(
                        ushort(clamp(kx - 1, 0, k_bins - 1)),
                        ushort(clamp(kx,     0, k_bins - 1)),
                        ushort(clamp(kx + 1, 0, k_bins - 1)),
                        ushort(clamp(kx + 2, 0, k_bins - 1))
                    );
                    s_wx[tid] = float4(
                        (1.0f / 6.0f) * omdx * omdx * omdx,
                        (2.0f / 3.0f) - dx * dx + 0.5f * dx * dx * dx,
                        (1.0f / 6.0f) + 0.5f * dx + 0.5f * dx * dx - 0.5f * dx * dx * dx,
                        (1.0f / 6.0f) * dx * dx * dx
                    );

                    float uy = pad + (clamp(ry, min_v, max_v) - min_v) * scale_bin;
                    int ky = int(floor(uy));
                    float dy = uy - float(ky), omdy = 1.0f - dy;
                    s_by[tid] = ushort4(
                        ushort(clamp(ky - 1, 0, k_bins - 1)),
                        ushort(clamp(ky,     0, k_bins - 1)),
                        ushort(clamp(ky + 1, 0, k_bins - 1)),
                        ushort(clamp(ky + 2, 0, k_bins - 1))
                    );
                    s_wy[tid] = float4(
                        (1.0f / 6.0f) * omdy * omdy * omdy,
                        (2.0f / 3.0f) - dy * dy + 0.5f * dy * dy * dy,
                        (1.0f / 6.0f) + 0.5f * dy + 0.5f * dy * dy - 0.5f * dy * dy * dy,
                        (1.0f / 6.0f) * dy * dy * dy
                    );
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < k_bins) {
            ushort row_u = ushort(tid);
            threadgroup float* row_p = shist + tid * k_bins;
            for (int t = 0; t < tile_len; ++t) {
                if (s_valid[t] == 0) continue;
                ushort4 bx_t = s_bx[t];
                if (bx_t.x != row_u && bx_t.y != row_u && bx_t.z != row_u && bx_t.w != row_u) continue;
                float4 wx_t = s_wx[t];
                ushort4 by_t = s_by[t];
                float4 wy_t = s_wy[t];
                if (bx_t.x == row_u) {
                    row_p[by_t.x] += wx_t.x * wy_t.x;
                    row_p[by_t.y] += wx_t.x * wy_t.y;
                    row_p[by_t.z] += wx_t.x * wy_t.z;
                    row_p[by_t.w] += wx_t.x * wy_t.w;
                }
                if (bx_t.y == row_u) {
                    row_p[by_t.x] += wx_t.y * wy_t.x;
                    row_p[by_t.y] += wx_t.y * wy_t.y;
                    row_p[by_t.z] += wx_t.y * wy_t.z;
                    row_p[by_t.w] += wx_t.y * wy_t.w;
                }
                if (bx_t.z == row_u) {
                    row_p[by_t.x] += wx_t.z * wy_t.x;
                    row_p[by_t.y] += wx_t.z * wy_t.y;
                    row_p[by_t.z] += wx_t.z * wy_t.z;
                    row_p[by_t.w] += wx_t.z * wy_t.w;
                }
                if (bx_t.w == row_u) {
                    row_p[by_t.x] += wx_t.w * wy_t.x;
                    row_p[by_t.y] += wx_t.w * wy_t.y;
                    row_p[by_t.z] += wx_t.w * wy_t.z;
                    row_p[by_t.w] += wx_t.w * wy_t.w;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    device float* h_out = joint_blocks + (long(b) * n_blocks + blk) * long(kk);
    for (int idx = tid; idx < kk; idx += 64) {
        h_out[idx] = shist[idx];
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


def _select_parzen_block_sz(n_samp: int, q_tot: int = 1) -> int:
    if int(q_tot) >= 32 and 4096 <= int(n_samp) <= 262_144:
        return 512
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
        msl_lib = (
            _get_msl_lib("parzen_mi_3d", _MSL_PARZEN_MI_3D)
            if (has_mps_shader_backend(dev) and 6 <= k_bins <= 64 and n_samp > 0 and m_sz > 0)
            else None
        )
        use_mps = msl_lib is not None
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
                dims_t = _cached_int4(dev, n_samp, m_sz, k_bins | (flags << 16), block_sz)
                cfg_t = _cached_float4(dev, float(min_val), float(max_val), float(scale_bin), float(pad))
                msl_lib.parzen_joint_hist_det_blocks_3d(
                    mv, fi_i_c, fi_w_c, pw_gpu, joint_blocks, dims_t, cfg_t,
                    threads=(n_blocks * 64, m_sz, 1), group_size=(64, 1, 1),
                )
            else:
                cuda_fn_hist(
                    grid=(int(n_blocks), min(int(m_sz), 65535), 1),
                    block=(64, 1, 1),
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
                dims_t = _cached_int4(dev, n_samp, m_sz, ctx.k_bins | (flags << 16), 0)
                cfg_t = _cached_float4(dev, ctx.min_val, ctx.max_val, ctx.scale_bin, ctx.pad)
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

        msl_lib_2 = (
            _get_msl_lib("parzen_mi_3d", _MSL_PARZEN_MI_3D)
            if (has_mps_shader_backend(dev) and 6 <= k_bins <= 64 and n_samp > 0 and b_sz > 0)
            else None
        )
        use_mps_2 = msl_lib_2 is not None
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
                dims_t = _cached_int4(dev, n_samp, b_sz, packed_kf, block_sz)
                cfg_t = _cached_float4(dev, -1.0, 1.0, float(scale_bin), pad)
                lib = msl_lib_2
                lib.parzen_joint_hist_2sided_det_blocks_3d(
                    ix_sc, jx_sc, m_flat, joint_blocks, dims_t, cfg_t,
                    threads=(n_blocks * 64, b_sz, 1), group_size=(64, 1, 1),
                )
            else:
                cuda_h2(
                    grid=(int(n_blocks), min(int(b_sz), 65535), 1),
                    block=(64, 1, 1),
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
                dims_g = _cached_int4(dev, n_samp, b_sz, packed_kf, 0)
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

kernel void anderson_reduce_and_solve_m5(
    device const float* out_blocks [[buffer(0)]],
    device float* gamma_out [[buffer(1)]],
    constant int4& dims [[buffer(2)]],
    constant float4& cfg [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid_u [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // dims = (n_blocks, b_sz, n_cols, 0), cfg = (reg_eps, 0, 0, 0), group_size = (256, 1, 1)
    threadgroup float smem[8 * 20];
    int n_blocks = dims.x;
    int b_sz = dims.y;
    int n_cols = dims.z;
    int b = int(tgid.x);
    int tid = int(tid_u);
    if (b >= b_sz || n_cols < 1 || n_cols > 5) return;

    float acc[20];
    for (int c = 0; c < 20; ++c) acc[c] = 0.0f;
    device const float* base_p = out_blocks + long(b) * n_blocks * 20;
    for (int blk = tid; blk < n_blocks; blk += 256) {
        device const float* row_p = base_p + long(blk) * 20;
        for (int c = 0; c < 20; ++c) acc[c] += row_p[c];
    }
    for (int c = 0; c < 20; ++c) acc[c] = simd_sum(acc[c]);
    if (simd_lane == 0 && simd_id < 8) {
        for (int c = 0; c < 20; ++c) smem[simd_id * 20 + c] = acc[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float sum20[20];
        for (int c = 0; c < 20; ++c) {
            float s = 0.0f;
            for (int sg = 0; sg < 8; ++sg) s += smem[sg * 20 + c];
            sum20[c] = s;
        }
        float reg_eps = cfg.x;
        float A[5][5];
        float rhs_v[5];
        int k = 5;
        for (int i = 0; i < n_cols; ++i) {
            rhs_v[i] = sum20[i];
            for (int j = i; j < n_cols; ++j) {
                float g_ij = sum20[k++];
                if (i == j) g_ij += reg_eps;
                A[i][j] = g_ij;
                A[j][i] = g_ij;
            }
        }
        float d_inv[5];
        float M[5][6];
        for (int i = 0; i < n_cols; ++i) {
            d_inv[i] = rsqrt(fmax(A[i][i], 1e-30f));
        }
        for (int i = 0; i < n_cols; ++i) {
            for (int j = 0; j < n_cols; ++j) {
                M[i][j] = A[i][j] * d_inv[i] * d_inv[j];
            }
            M[i][n_cols] = rhs_v[i] * d_inv[i];
        }
        for (int i = 0; i < n_cols; ++i) {
            float inv_piv = 1.0f / M[i][i];
            float row_p[6];
            for (int c = 0; c <= n_cols; ++c) row_p[c] = M[i][c] * inv_piv;
            for (int r = 0; r < n_cols; ++r) {
                if (r == i) {
                    for (int c = 0; c <= n_cols; ++c) M[r][c] = row_p[c];
                } else {
                    float fac = M[r][i];
                    for (int c = 0; c <= n_cols; ++c) M[r][c] -= fac * row_p[c];
                }
            }
        }
        device float* g_dst = gamma_out + long(b) * n_cols;
        for (int i = 0; i < n_cols; ++i) {
            g_dst[i] = M[i][n_cols] * d_inv[i];
        }
    }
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

extern "C" __global__ void anderson_reduce_and_solve_m5(
    const float* __restrict__ out_blocks,
    float* __restrict__ gamma_out,
    int n_blocks,
    int b_sz,
    int n_cols,
    double reg_eps_d
) {
#ifdef __CUDACC__
    __shared__ float smem[8 * 20];
#else
    __shared__ float smem[256 * 20];
#endif
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    if (bdim > 256 || n_cols < 1 || n_cols > 5) return;
    float reg_eps = (float)reg_eps_d;

    for (int b = blockIdx.x; b < b_sz; b += gridDim.x) {
        float acc[20];
        for (int c = 0; c < 20; ++c) acc[c] = 0.0f;
        const float* base_p = out_blocks + (long long)b * n_blocks * 20LL;
        for (int blk = tid; blk < n_blocks; blk += bdim) {
            const float* row_p = base_p + (long long)blk * 20LL;
            for (int c = 0; c < 20; ++c) acc[c] += row_p[c];
        }
        float sum20[20];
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
            for (int c = 0; c < 20; ++c) smem[wid * 20 + c] = acc[c];
        }
        __syncthreads();
        if (tid == 0) {
            for (int c = 0; c < 20; ++c) {
                float s = 0.0f;
                for (int w = 0; w < n_warps; ++w) s += smem[w * 20 + c];
                sum20[c] = s;
            }
        }
        __syncthreads();
#else
        float* my_smem = smem + tid * 20;
        for (int c = 0; c < 20; ++c) my_smem[c] = acc[c];
        __syncthreads();
        for (int stride = bdim >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                float* other = my_smem + stride * 20;
                for (int c = 0; c < 20; ++c) my_smem[c] += other[c];
            }
            __syncthreads();
        }
        if (tid == 0) {
            for (int c = 0; c < 20; ++c) sum20[c] = smem[c];
        }
        __syncthreads();
#endif
        if (tid == 0) {
            float A[5][5];
            float rhs_v[5];
            int k = 5;
            for (int i = 0; i < n_cols; ++i) {
                rhs_v[i] = sum20[i];
                for (int j = i; j < n_cols; ++j) {
                    float g_ij = sum20[k++];
                    if (i == j) g_ij += reg_eps;
                    A[i][j] = g_ij;
                    A[j][i] = g_ij;
                }
            }
            float d_inv[5];
            float M[5][6];
            for (int i = 0; i < n_cols; ++i) {
                d_inv[i] = 1.0f / sqrtf(fmaxf(A[i][i], 1e-30f));
            }
            for (int i = 0; i < n_cols; ++i) {
                for (int j = 0; j < n_cols; ++j) {
                    M[i][j] = A[i][j] * d_inv[i] * d_inv[j];
                }
                M[i][n_cols] = rhs_v[i] * d_inv[i];
            }
            for (int i = 0; i < n_cols; ++i) {
                float inv_piv = 1.0f / M[i][i];
                float row_p[6];
                for (int c = 0; c <= n_cols; ++c) row_p[c] = M[i][c] * inv_piv;
                for (int r = 0; r < n_cols; ++r) {
                    if (r == i) {
                        for (int c = 0; c <= n_cols; ++c) M[r][c] = row_p[c];
                    } else {
                        float fac = M[r][i];
                        for (int c = 0; c <= n_cols; ++c) M[r][c] -= fac * row_p[c];
                    }
                }
            }
            float* g_dst = gamma_out + (long long)b * n_cols;
            for (int i = 0; i < n_cols; ++i) {
                g_dst[i] = M[i][n_cols] * d_inv[i];
            }
        }
        __syncthreads();
    }
}
"""


def fused_anderson_step_m5(
    r_newest: torch.Tensor,
    g_newest: torch.Tensor,
    r_hist: list[torch.Tensor],
    g_hist: list[torch.Tensor],
    eye_reg: torch.Tensor,
    solve_spd_fn=None,
    reg_eps: float = 1e-10,
) -> Optional[torch.Tensor]:
    """Single-read zero-scratch Anderson least-squares step for ``1 <= n_cols <= 5`` on MPS and CUDA NVRTC.

    Eliminates ``432 MiB`` of temporary ``diff_i`` / ``diff_j`` / ``tmp_flat`` allocations and
    ``~150`` chunked ``torch.dot`` launches per Anderson step at ``192x256x256``, using coalesced
    256-thread SIMD / warp-shuffle block reductions on both Apple MPS and NVIDIA CUDA.
    When ``solve_spd_fn is None``, reduces ``out_blocks`` and solves the Jacobi-equilibrated
    ``<= 5x5`` SPD system in a single fused on-device kernel with zero Python/CPU launches.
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
    fn_solve = None
    fn_lin = None
    lib = None
    if use_mps:
        lib = _get_msl_lib("anderson_3d", _MSL_ANDERSON_3D)
        if lib is None:
            return None
    if use_cuda:
        fn_gram = _get_cuda_kernel("anderson_3d", _CUDA_ANDERSON_3D, "anderson_gram_blocks_m5", dev)
        if fn_gram is not None:
            fn_lin = _get_cuda_kernel("anderson_3d", _CUDA_ANDERSON_3D, "anderson_lincomb_m5", dev)
        if solve_spd_fn is None and fn_lin is not None:
            fn_solve = _get_cuda_kernel("anderson_3d", _CUDA_ANDERSON_3D, "anderson_reduce_and_solve_m5", dev)
        if fn_gram is None or fn_lin is None or (solve_spd_fn is None and fn_solve is None):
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

    if solve_spd_fn is None and (use_mps or fn_solve is not None):
        gamma = torch.empty((b_sz, n_cols), device=dev, dtype=torch.float32)
        if use_mps:
            dims_s = _cached_int4(dev, n_blocks, b_sz, n_cols, 0)
            cfg_s = _cached_float4(dev, float(reg_eps), 0.0, 0.0, 0.0)
            lib.anderson_reduce_and_solve_m5(
                out_blocks, gamma, dims_s, cfg_s,
                threads=(b_sz * 256, 1, 1), group_size=(256, 1, 1),
            )
        else:
            fn_solve(
                grid=(min(int(b_sz), 65535), 1, 1),
                block=(256, 1, 1),
                args=[out_blocks, gamma, int(n_blocks), int(b_sz), int(n_cols), float(reg_eps)],
            )
        del out_blocks
    else:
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
    out: Optional[torch.Tensor] = None,
    scratch: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Zero-transpose, zero-``F.pad`` separable 1-D discrete Gaussian filter for 3-D ``float32``
    tensors on Apple MPS (MSL) and NVIDIA CUDA (NVRTC).

    Supports both ``channels_last=True`` ``(B, Z, Y, X, C)`` and ``channels_last=False``
    ``(B, C, Z, Y, X)`` layouts natively without ``movedim`` or ``permute``, both
    ``mode='replicate'`` (exact ``clamp(idx + k, 0, N - 1)``) and ``mode='constant'`` / ``'zeros'``,
    and optional zero-allocation ``out`` / ``scratch`` ping-pong buffer reuse with safe aliasing
    guards for odd pass counts. Returns ``None`` when autograd is active or custom GPU kernels are
    unavailable.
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
        if out is not None:
            out.copy_(grid_cl)
            return out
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
        if out is not None:
            out.copy_(grid_cl)
            return out
        return grid_cl if grid_cl.is_contiguous() else grid_cl.contiguous()

    cuda_fns: dict[int, object] = {}
    if use_cuda:
        ax_names = {0: "sep_gauss_z_3d", 1: "sep_gauss_y_3d", 2: "sep_gauss_x_3d"}
        for ax_idx, _, _ in active_passes:
            fn = _get_cuda_kernel("sep_gauss_3d", _CUDA_SEP_GAUSS_3D, ax_names[ax_idx], dev)
            if fn is None:
                return None
            cuda_fns[ax_idx] = fn

    lib_msl = _get_msl_lib("sep_gauss_3d", _MSL_SEP_GAUSS_3D) if use_mps else None
    if use_mps and lib_msl is None:
        return None

    src_c = grid_cl if grid_cl.is_contiguous() else grid_cl.contiguous()
    nxc = nx * nc
    n_planes = nb * nz
    pad_zero = 1 if mode in ("constant", "zeros") else 0

    n_passes = len(active_passes)
    dst_final = (
        out
        if (
            out is not None
            and out.is_contiguous()
            and out.shape == src_c.shape
            and out.device == dev
            and out.dtype == torch.float32
        )
        else torch.empty_like(src_c)
    )
    if n_passes >= 2:
        tmp = (
            scratch
            if (
                scratch is not None
                and scratch.is_contiguous()
                and scratch.shape == src_c.shape
                and scratch.device == dev
                and scratch.dtype == torch.float32
                and scratch.data_ptr() != dst_final.data_ptr()
                and scratch.data_ptr() != src_c.data_ptr()
            )
            else torch.empty_like(src_c)
        )
    else:
        tmp = dst_final

    # Odd pass count writes pass 0 directly to dst_final; avoid read/write aliasing.
    if (n_passes % 2 == 1) and src_c.data_ptr() == dst_final.data_ptr():
        src_c = src_c.clone()

    gx = _ceil_div(nxc, 32)
    gy = min(_ceil_div(ny, 8), 65535)
    gz = min(n_planes, 65535)

    cur_in = src_c
    for step_idx, (ax_idx, w_t, klen) in enumerate(active_passes):
        remaining = n_passes - 1 - step_idx
        cur_out = dst_final if (remaining % 2 == 0) else tmp
        if use_mps:
            if ax_idx == 0:
                dims_t = _cached_int4(dev, nxc, ny, nz, nb)
                cfg_t = _cached_int4(dev, klen, pad_zero, 0, 0)
                lib_msl.sep_gauss_z_3d(cur_in, cur_out, w_t, dims_t, cfg_t, threads=(nxc, ny, n_planes))
            elif ax_idx == 1:
                dims_t = _cached_int4(dev, nxc, ny, n_planes, 0)
                cfg_t = _cached_int4(dev, klen, pad_zero, 0, 0)
                lib_msl.sep_gauss_y_3d(cur_in, cur_out, w_t, dims_t, cfg_t, threads=(nxc, ny, n_planes))
            else:
                dims_t = _cached_int4(dev, nxc, ny, n_planes, nx)
                cfg_t = _cached_int4(dev, klen, pad_zero, nc, 0)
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
        cur_in = cur_out

    if out is not None and out.data_ptr() != dst_final.data_ptr():
        out.copy_(dst_final)
        return out
    return dst_final


# ==============================================================================
# 7. Fused 3-D Inverse Residual, Reduction & Fixed-Point Step (MPS & CUDA NVRTC)
# ==============================================================================

_MSL_INVERSE_3D = """
#include <metal_stdlib>
using namespace metal;

kernel void inv_residual_blocks_3d(
    device const float* w_disp [[buffer(0)]],
    device const float* v_curr [[buffer(1)]],
    device const float* x_base [[buffer(2)]],
    constant float* m_norm [[buffer(3)]],
    constant float* b_norm [[buffer(4)]],
    constant float* scale_v [[buffer(5)]],
    device float* err_out [[buffer(6)]],
    device float* sn_out [[buffer(7)]],
    device float* out_blocks [[buffer(8)]],
    constant int4& dims [[buffer(9)]],
    constant int4& cfg [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid_u [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // dims = (nx, ny, nz, b_sz), cfg = (block_sz, flags, 0, 0)
    // flags: bit0=use_phys, bit1=x_bcast, bit2=write_err, bit3=need_mean
    threadgroup float smem[8 * 3];
    int nx = dims.x, ny = dims.y, nz = dims.z, b_sz = dims.w;
    int block_sz = cfg.x;
    int flags = cfg.y;
    int n_vox = nx * ny * nz;
    int n_blocks = (n_vox + block_sz - 1) / block_sz;
    int blk = int(tgid.x);
    int b = int(tgid.y);
    int tid = int(tid_u);
    if (blk >= n_blocks || b >= b_sz) return;

    bool use_phys = (flags & 1) != 0;
    bool x_bcast = (flags & 2) != 0;
    bool write_err = (flags & 4) != 0;
    bool need_mean = (flags & 8) != 0;

    float sc0 = scale_v[0], sc1 = scale_v[1], sc2 = scale_v[2];
    float sx_g = (nx > 1) ? (0.5f * float(nx - 1)) : 0.0f;
    float sy_g = (ny > 1) ? (0.5f * float(ny - 1)) : 0.0f;
    float sz_g = (nz > 1) ? (0.5f * float(nz - 1)) : 0.0f;
    float max_fx = float(max(nx - 1, 0));
    float max_fy = float(max(ny - 1, 0));
    float max_fz = float(max(nz - 1, 0));
    int max_x0 = max(nx - 2, 0);
    int max_y0 = max(ny - 2, 0);
    int max_z0 = max(nz - 2, 0);
    int max_x1 = max(nx - 1, 0);
    int max_y1 = max(ny - 1, 0);
    int max_z1 = max(nz - 1, 0);

    long b_off = long(b) * n_vox;
    device const float* w_b = w_disp + b_off * 3;
    long stride_y = long(nx) * 3;
    long stride_z = long(ny) * nx * 3;

    int start = blk * block_sz;
    int end = min(start + block_sz, n_vox);
    float acc_sq = 0.0f;
    float acc_max = 0.0f;
    float acc_mean = 0.0f;

    for (int vox = start + tid; vox < end; vox += 256) {
        long p3 = (b_off + vox) * 3;
        long xb3 = ((x_bcast ? 0L : b_off) + vox) * 3;
        float v0 = v_curr[p3 + 0];
        float v1 = v_curr[p3 + 1];
        float v2 = v_curr[p3 + 2];
        float px = x_base[xb3 + 0] + v0;
        float py = x_base[xb3 + 1] + v1;
        float pz = x_base[xb3 + 2] + v2;

        float gx, gy, gz;
        if (use_phys) {
            gx = fma(pz, m_norm[6], fma(py, m_norm[3], px * m_norm[0]));
            gy = fma(pz, m_norm[7], fma(py, m_norm[4], px * m_norm[1]));
            gz = fma(pz, m_norm[8], fma(py, m_norm[5], px * m_norm[2]));
            {
#pragma clang fp contract(off)
                gx = gx + b_norm[0];
                gy = gy + b_norm[1];
                gz = gz + b_norm[2];
            }
        } else {
            gx = px;
            gy = py;
            gz = pz;
        }

        float ux = (nx > 1) ? clamp((gx + 1.0f) * sx_g, 0.0f, max_fx) : 0.0f;
        float uy = (ny > 1) ? clamp((gy + 1.0f) * sy_g, 0.0f, max_fy) : 0.0f;
        float uz = (nz > 1) ? clamp((gz + 1.0f) * sz_g, 0.0f, max_fz) : 0.0f;

        int x0 = clamp(int(floor(ux)), 0, max_x0);
        int y0 = clamp(int(floor(uy)), 0, max_y0);
        int z0 = clamp(int(floor(uz)), 0, max_z0);
        int x1 = min(x0 + 1, max_x1);
        int y1 = min(y0 + 1, max_y1);
        int z1 = min(z0 + 1, max_z1);
        float wx = ux - float(x0), wy = uy - float(y0), wz = uz - float(z0);
        float omx = 1.0f - wx, omy = 1.0f - wy, omz = 1.0f - wz;

        device const float* p000 = w_b + z0 * stride_z + y0 * stride_y + x0 * 3;
        device const float* p001 = w_b + z0 * stride_z + y0 * stride_y + x1 * 3;
        device const float* p010 = w_b + z0 * stride_z + y1 * stride_y + x0 * 3;
        device const float* p011 = w_b + z0 * stride_z + y1 * stride_y + x1 * 3;
        device const float* p100 = w_b + z1 * stride_z + y0 * stride_y + x0 * 3;
        device const float* p101 = w_b + z1 * stride_z + y0 * stride_y + x1 * 3;
        device const float* p110 = w_b + z1 * stride_z + y1 * stride_y + x0 * 3;
        device const float* p111 = w_b + z1 * stride_z + y1 * stride_y + x1 * 3;

        float3 c00 = float3(p000[0], p000[1], p000[2]) * omx + float3(p001[0], p001[1], p001[2]) * wx;
        float3 c01 = float3(p010[0], p010[1], p010[2]) * omx + float3(p011[0], p011[1], p011[2]) * wx;
        float3 c10 = float3(p100[0], p100[1], p100[2]) * omx + float3(p101[0], p101[1], p101[2]) * wx;
        float3 c11 = float3(p110[0], p110[1], p110[2]) * omx + float3(p111[0], p111[1], p111[2]) * wx;
        float3 f_samp = (c00 * omy + c01 * wy) * omz + (c10 * omy + c11 * wy) * wz;

        float e0 = f_samp.x + v0;
        float e1 = f_samp.y + v1;
        float e2 = f_samp.z + v2;
        float s0 = e0 * sc0, s1 = e1 * sc1, s2 = e2 * sc2;
        float sq = s0 * s0 + s1 * s1 + s2 * s2;
        float sn = sqrt(sq);

        if (write_err) {
            err_out[p3 + 0] = e0;
            err_out[p3 + 1] = e1;
            err_out[p3 + 2] = e2;
            sn_out[b_off + vox] = sn;
        }
        acc_sq += sq;
        acc_max = fmax(acc_max, sn);
        if (need_mean) acc_mean += sn;
    }

    acc_sq = simd_sum(acc_sq);
    acc_max = simd_max(acc_max);
    if (need_mean) acc_mean = simd_sum(acc_mean);

    if (simd_lane == 0 && simd_id < 8) {
        smem[simd_id * 3 + 0] = acc_sq;
        smem[simd_id * 3 + 1] = acc_max;
        smem[simd_id * 3 + 2] = acc_mean;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0) {
        float tot_sq = 0.0f, tot_max = 0.0f, tot_mean = 0.0f;
        for (int sg = 0; sg < 8; ++sg) {
            tot_sq += smem[sg * 3 + 0];
            tot_max = fmax(tot_max, smem[sg * 3 + 1]);
            tot_mean += smem[sg * 3 + 2];
        }
        long o_idx = (long(b) * n_blocks + blk) * 3;
        out_blocks[o_idx + 0] = tot_sq;
        out_blocks[o_idx + 1] = tot_max;
        out_blocks[o_idx + 2] = tot_mean;
    }
}

kernel void inv_stats_reduce_3d(
    device const float* out_blocks [[buffer(0)]],
    device float* stats_out [[buffer(1)]],
    constant int4& dims [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid_u [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // dims = (n_blocks, b_sz, n_vox, 0), stats_out: (b_sz, 3) = [res_fp, max_err, mean_err]
    threadgroup float smem[8 * 3];
    int n_blocks = dims.x;
    int b_sz = dims.y;
    int n_vox = dims.z;
    int b = int(tgid.x);
    int tid = int(tid_u);
    if (b >= b_sz) return;

    float acc_sq = 0.0f, acc_max = 0.0f, acc_mean = 0.0f;
    device const float* base_p = out_blocks + long(b) * n_blocks * 3;
    for (int blk = tid; blk < n_blocks; blk += 256) {
        acc_sq += base_p[blk * 3 + 0];
        acc_max = fmax(acc_max, base_p[blk * 3 + 1]);
        acc_mean += base_p[blk * 3 + 2];
    }
    acc_sq = simd_sum(acc_sq);
    acc_max = simd_max(acc_max);
    acc_mean = simd_sum(acc_mean);
    if (simd_lane == 0 && simd_id < 8) {
        smem[simd_id * 3 + 0] = acc_sq;
        smem[simd_id * 3 + 1] = acc_max;
        smem[simd_id * 3 + 2] = acc_mean;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float t_sq = 0.0f, t_max = 0.0f, t_mean = 0.0f;
        for (int sg = 0; sg < 8; ++sg) {
            t_sq += smem[sg * 3 + 0];
            t_max = fmax(t_max, smem[sg * 3 + 1]);
            t_mean += smem[sg * 3 + 2];
        }
        stats_out[b * 3 + 0] = t_sq;
        stats_out[b * 3 + 1] = t_max;
        stats_out[b * 3 + 2] = t_mean / float(max(n_vox, 1));
    }
}

kernel void inv_fp_step_and_diff_3d(
    device const float* v_curr [[buffer(0)]],
    device const float* err_in [[buffer(1)]],
    device const float* sn_in [[buffer(2)]],
    device const float* stats_in [[buffer(3)]],
    device float* g_out [[buffer(4)]],
    device float* r_out [[buffer(5)]],
    constant int4& dims [[buffer(6)]],
    constant float4& cfg [[buffer(7)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // dims = (nx, ny, nz, b_sz), cfg = (epsilon, relaxation, stat_bnd, write_diff)
    int ix = int(gid.x), iy = int(gid.y), iz_b = int(gid.z);
    int nx = dims.x, ny = dims.y, nz = dims.z, b_sz = dims.w;
    if (ix >= nx || iy >= ny || iz_b >= nz * b_sz) return;
    int b = iz_b / nz;
    int iz = iz_b - b * nz;
    long vox = (long(b) * nz * ny + long(iz) * ny + iy) * nx + ix;
    long p3 = vox * 3;

    float v0 = v_curr[p3 + 0], v1 = v_curr[p3 + 1], v2 = v_curr[p3 + 2];
    bool is_bnd = (cfg.z > 0.5f) && (ix == 0 || ix == nx - 1 || iy == 0 || iy == ny - 1 || iz == 0 || iz == nz - 1);
    float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
    if (!is_bnd) {
        float eps = cfg.x;
        float relax = cfg.y;
        float clip_t = eps * stats_in[b * 3 + 1];
        float sn = sn_in[vox];
        float c_scale = (sn > clip_t) ? (clip_t / fmax(sn, 1e-10f)) : 1.0f;
        float fac = -relax * eps * c_scale;
        g0 = v0 + fac * err_in[p3 + 0];
        g1 = v1 + fac * err_in[p3 + 1];
        g2 = v2 + fac * err_in[p3 + 2];
    }
    g_out[p3 + 0] = g0;
    g_out[p3 + 1] = g1;
    g_out[p3 + 2] = g2;
    if (cfg.w > 0.5f) {
        r_out[p3 + 0] = g0 - v0;
        r_out[p3 + 1] = g1 - v1;
        r_out[p3 + 2] = g2 - v2;
    }
}
"""

_CUDA_INVERSE_3D = r"""
__device__ inline int inv_clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ inline float inv_clamp_f(float v, float lo, float hi) {
    return fminf(fmaxf(v, lo), hi);
}

extern "C" __global__ void inv_residual_blocks_3d(
    const float* __restrict__ w_disp,
    const float* __restrict__ v_curr,
    const float* __restrict__ x_base,
    const float* __restrict__ m_norm,
    const float* __restrict__ b_norm,
    const float* __restrict__ scale_v,
    float* __restrict__ err_out,
    float* __restrict__ sn_out,
    float* __restrict__ out_blocks,
    int nx,
    int ny,
    int nz,
    int b_sz,
    int block_sz,
    int flags
) {
#ifdef __CUDACC__
    __shared__ float smem[8 * 3];
#else
    __shared__ float smem[256 * 3];
#endif
    int n_vox = nx * ny * nz;
    int n_blocks = (n_vox + block_sz - 1) / block_sz;
    int blk = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    if (blk >= n_blocks || bdim > 256) return;

    bool use_phys = (flags & 1) != 0;
    bool x_bcast = (flags & 2) != 0;
    bool write_err = (flags & 4) != 0;
    bool need_mean = (flags & 8) != 0;

    float sc0 = scale_v[0], sc1 = scale_v[1], sc2 = scale_v[2];
    float m00 = m_norm[0], m01 = m_norm[1], m02 = m_norm[2];
    float m10 = m_norm[3], m11 = m_norm[4], m12 = m_norm[5];
    float m20 = m_norm[6], m21 = m_norm[7], m22 = m_norm[8];
    float bn0 = b_norm[0], bn1 = b_norm[1], bn2 = b_norm[2];

    float sx_g = (nx > 1) ? (0.5f * (float)(nx - 1)) : 0.0f;
    float sy_g = (ny > 1) ? (0.5f * (float)(ny - 1)) : 0.0f;
    float sz_g = (nz > 1) ? (0.5f * (float)(nz - 1)) : 0.0f;
    float max_fx = (float)(nx - 1 > 0 ? nx - 1 : 0);
    float max_fy = (float)(ny - 1 > 0 ? ny - 1 : 0);
    float max_fz = (float)(nz - 1 > 0 ? nz - 1 : 0);
    int max_x0 = nx - 2 > 0 ? nx - 2 : 0;
    int max_y0 = ny - 2 > 0 ? ny - 2 : 0;
    int max_z0 = nz - 2 > 0 ? nz - 2 : 0;
    int max_x1 = nx - 1 > 0 ? nx - 1 : 0;
    int max_y1 = ny - 1 > 0 ? ny - 1 : 0;
    int max_z1 = nz - 1 > 0 ? nz - 1 : 0;
    long long stride_y = (long long)nx * 3LL;
    long long stride_z = (long long)ny * nx * 3LL;

    int start = blk * block_sz;
    int end = start + block_sz < n_vox ? start + block_sz : n_vox;

    for (int b = blockIdx.y; b < b_sz; b += gridDim.y) {
        long long b_off = (long long)b * n_vox;
        const float* w_b = w_disp + b_off * 3LL;
        float acc_sq = 0.0f, acc_max = 0.0f, acc_mean = 0.0f;

        for (int vox = start + tid; vox < end; vox += bdim) {
            long long p3 = (b_off + vox) * 3LL;
            long long xb3 = ((x_bcast ? 0LL : b_off) + vox) * 3LL;
            float v0 = v_curr[p3 + 0], v1 = v_curr[p3 + 1], v2 = v_curr[p3 + 2];
            float px = x_base[xb3 + 0] + v0;
            float py = x_base[xb3 + 1] + v1;
            float pz = x_base[xb3 + 2] + v2;

            float gx, gy, gz;
            if (use_phys) {
                gx = fmaf(pz, m20, fmaf(py, m10, px * m00));
                gy = fmaf(pz, m21, fmaf(py, m11, px * m01));
                gz = fmaf(pz, m22, fmaf(py, m12, px * m02));
#ifdef __CUDACC__
                gx = __fadd_rn(gx, bn0);
                gy = __fadd_rn(gy, bn1);
                gz = __fadd_rn(gz, bn2);
#else
                {
#pragma clang fp contract(off)
                    gx = gx + bn0;
                    gy = gy + bn1;
                    gz = gz + bn2;
                }
#endif
            } else {
                gx = px; gy = py; gz = pz;
            }

            float ux = (nx > 1) ? inv_clamp_f((gx + 1.0f) * sx_g, 0.0f, max_fx) : 0.0f;
            float uy = (ny > 1) ? inv_clamp_f((gy + 1.0f) * sy_g, 0.0f, max_fy) : 0.0f;
            float uz = (nz > 1) ? inv_clamp_f((gz + 1.0f) * sz_g, 0.0f, max_fz) : 0.0f;

            int x0 = inv_clamp_i((int)floorf(ux), 0, max_x0);
            int y0 = inv_clamp_i((int)floorf(uy), 0, max_y0);
            int z0 = inv_clamp_i((int)floorf(uz), 0, max_z0);
            int x1 = x0 + 1 < max_x1 ? x0 + 1 : max_x1;
            int y1 = y0 + 1 < max_y1 ? y0 + 1 : max_y1;
            int z1 = z0 + 1 < max_z1 ? z0 + 1 : max_z1;
            float wx = ux - (float)x0, wy = uy - (float)y0, wz = uz - (float)z0;
            float omx = 1.0f - wx, omy = 1.0f - wy, omz = 1.0f - wz;

            const float* p000 = w_b + z0 * stride_z + y0 * stride_y + x0 * 3LL;
            const float* p001 = w_b + z0 * stride_z + y0 * stride_y + x1 * 3LL;
            const float* p010 = w_b + z0 * stride_z + y1 * stride_y + x0 * 3LL;
            const float* p011 = w_b + z0 * stride_z + y1 * stride_y + x1 * 3LL;
            const float* p100 = w_b + z1 * stride_z + y0 * stride_y + x0 * 3LL;
            const float* p101 = w_b + z1 * stride_z + y0 * stride_y + x1 * 3LL;
            const float* p110 = w_b + z1 * stride_z + y1 * stride_y + x0 * 3LL;
            const float* p111 = w_b + z1 * stride_z + y1 * stride_y + x1 * 3LL;

            float e0 = v0 + omz * (omy * (omx * p000[0] + wx * p001[0]) + wy * (omx * p010[0] + wx * p011[0]))
                          + wz  * (omy * (omx * p100[0] + wx * p101[0]) + wy * (omx * p110[0] + wx * p111[0]));
            float e1 = v1 + omz * (omy * (omx * p000[1] + wx * p001[1]) + wy * (omx * p010[1] + wx * p011[1]))
                          + wz  * (omy * (omx * p100[1] + wx * p101[1]) + wy * (omx * p110[1] + wx * p111[1]));
            float e2 = v2 + omz * (omy * (omx * p000[2] + wx * p001[2]) + wy * (omx * p010[2] + wx * p011[2]))
                          + wz  * (omy * (omx * p100[2] + wx * p101[2]) + wy * (omx * p110[2] + wx * p111[2]));

            float s0 = e0 * sc0, s1 = e1 * sc1, s2 = e2 * sc2;
            float sq = s0 * s0 + s1 * s1 + s2 * s2;
            float sn = sqrtf(sq);

            if (write_err) {
                err_out[p3 + 0] = e0;
                err_out[p3 + 1] = e1;
                err_out[p3 + 2] = e2;
                sn_out[b_off + vox] = sn;
            }
            acc_sq += sq;
            acc_max = fmaxf(acc_max, sn);
            if (need_mean) acc_mean += sn;
        }

#ifdef __CUDACC__
        int lane = tid & 31;
        int wid = tid >> 5;
        int n_warps = (bdim + 31) >> 5;
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc_sq += __shfl_down_sync(0xffffffffu, acc_sq, offset);
            acc_max = fmaxf(acc_max, __shfl_down_sync(0xffffffffu, acc_max, offset));
            if (need_mean) acc_mean += __shfl_down_sync(0xffffffffu, acc_mean, offset);
        }
        if (lane == 0 && wid < 8) {
            smem[wid * 3 + 0] = acc_sq;
            smem[wid * 3 + 1] = acc_max;
            smem[wid * 3 + 2] = acc_mean;
        }
        __syncthreads();
        if (tid == 0) {
            float t_sq = 0.0f, t_max = 0.0f, t_mean = 0.0f;
            for (int w = 0; w < n_warps; ++w) {
                t_sq += smem[w * 3 + 0];
                t_max = fmaxf(t_max, smem[w * 3 + 1]);
                t_mean += smem[w * 3 + 2];
            }
            long long o_idx = ((long long)b * n_blocks + blk) * 3LL;
            out_blocks[o_idx + 0] = t_sq;
            out_blocks[o_idx + 1] = t_max;
            out_blocks[o_idx + 2] = t_mean;
        }
        __syncthreads();
#else
        smem[tid * 3 + 0] = acc_sq;
        smem[tid * 3 + 1] = acc_max;
        smem[tid * 3 + 2] = acc_mean;
        __syncthreads();
        for (int stride = bdim >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                smem[tid * 3 + 0] += smem[(tid + stride) * 3 + 0];
                smem[tid * 3 + 1] = fmaxf(smem[tid * 3 + 1], smem[(tid + stride) * 3 + 1]);
                smem[tid * 3 + 2] += smem[(tid + stride) * 3 + 2];
            }
            __syncthreads();
        }
        if (tid == 0) {
            long long o_idx = ((long long)b * n_blocks + blk) * 3LL;
            out_blocks[o_idx + 0] = smem[0];
            out_blocks[o_idx + 1] = smem[1];
            out_blocks[o_idx + 2] = smem[2];
        }
        __syncthreads();
#endif
    }
}

extern "C" __global__ void inv_stats_reduce_3d(
    const float* __restrict__ out_blocks,
    float* __restrict__ stats_out,
    int n_blocks,
    int b_sz,
    int n_vox
) {
#ifdef __CUDACC__
    __shared__ float smem[8 * 3];
#else
    __shared__ float smem[256 * 3];
#endif
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    if (bdim > 256) return;

    for (int b = blockIdx.x; b < b_sz; b += gridDim.x) {
        float acc_sq = 0.0f, acc_max = 0.0f, acc_mean = 0.0f;
        const float* base_p = out_blocks + (long long)b * n_blocks * 3LL;
        for (int blk = tid; blk < n_blocks; blk += bdim) {
            acc_sq += base_p[blk * 3 + 0];
            acc_max = fmaxf(acc_max, base_p[blk * 3 + 1]);
            acc_mean += base_p[blk * 3 + 2];
        }
#ifdef __CUDACC__
        int lane = tid & 31;
        int wid = tid >> 5;
        int n_warps = (bdim + 31) >> 5;
        for (int offset = 16; offset > 0; offset >>= 1) {
            acc_sq += __shfl_down_sync(0xffffffffu, acc_sq, offset);
            acc_max = fmaxf(acc_max, __shfl_down_sync(0xffffffffu, acc_max, offset));
            acc_mean += __shfl_down_sync(0xffffffffu, acc_mean, offset);
        }
        if (lane == 0 && wid < 8) {
            smem[wid * 3 + 0] = acc_sq;
            smem[wid * 3 + 1] = acc_max;
            smem[wid * 3 + 2] = acc_mean;
        }
        __syncthreads();
        if (tid == 0) {
            float t_sq = 0.0f, t_max = 0.0f, t_mean = 0.0f;
            for (int w = 0; w < n_warps; ++w) {
                t_sq += smem[w * 3 + 0];
                t_max = fmaxf(t_max, smem[w * 3 + 1]);
                t_mean += smem[w * 3 + 2];
            }
            stats_out[b * 3 + 0] = t_sq;
            stats_out[b * 3 + 1] = t_max;
            stats_out[b * 3 + 2] = t_mean / (float)(n_vox > 0 ? n_vox : 1);
        }
        __syncthreads();
#else
        smem[tid * 3 + 0] = acc_sq;
        smem[tid * 3 + 1] = acc_max;
        smem[tid * 3 + 2] = acc_mean;
        __syncthreads();
        for (int stride = bdim >> 1; stride > 0; stride >>= 1) {
            if (tid < stride) {
                smem[tid * 3 + 0] += smem[(tid + stride) * 3 + 0];
                smem[tid * 3 + 1] = fmaxf(smem[tid * 3 + 1], smem[(tid + stride) * 3 + 1]);
                smem[tid * 3 + 2] += smem[(tid + stride) * 3 + 2];
            }
            __syncthreads();
        }
        if (tid == 0) {
            stats_out[b * 3 + 0] = smem[0];
            stats_out[b * 3 + 1] = smem[1];
            stats_out[b * 3 + 2] = smem[2] / (float)(n_vox > 0 ? n_vox : 1);
        }
        __syncthreads();
#endif
    }
}

extern "C" __global__ void inv_fp_step_and_diff_3d(
    const float* __restrict__ v_curr,
    const float* __restrict__ err_in,
    const float* __restrict__ sn_in,
    const float* __restrict__ stats_in,
    float* __restrict__ g_out,
    float* __restrict__ r_out,
    int nx,
    int ny,
    int nz,
    int b_sz,
    double eps_d,
    double relax_d,
    int stat_bnd,
    int write_diff
) {
    float eps = (float)eps_d;
    float relax = (float)relax_d;
    int nz_total = nz * b_sz;
    for (int iz_b = blockIdx.z * blockDim.z + threadIdx.z; iz_b < nz_total; iz_b += gridDim.z * blockDim.z) {
        int b = iz_b / nz;
        int iz = iz_b - b * nz;
        float clip_t = eps * stats_in[b * 3 + 1];
        for (int iy = blockIdx.y * blockDim.y + threadIdx.y; iy < ny; iy += gridDim.y * blockDim.y) {
            for (int ix = blockIdx.x * blockDim.x + threadIdx.x; ix < nx; ix += gridDim.x * blockDim.x) {
                long long vox = ((long long)b * nz * ny + (long long)iz * ny + iy) * nx + ix;
                long long p3 = vox * 3LL;
                float v0 = v_curr[p3 + 0], v1 = v_curr[p3 + 1], v2 = v_curr[p3 + 2];
                bool is_bnd = (stat_bnd != 0) && (ix == 0 || ix == nx - 1 || iy == 0 || iy == ny - 1 || iz == 0 || iz == nz - 1);
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f;
                if (!is_bnd) {
                    float sn = sn_in[vox];
                    float c_scale = (sn > clip_t) ? (clip_t / fmaxf(sn, 1e-10f)) : 1.0f;
                    float fac = -relax * eps * c_scale;
                    g0 = v0 + fac * err_in[p3 + 0];
                    g1 = v1 + fac * err_in[p3 + 1];
                    g2 = v2 + fac * err_in[p3 + 2];
                }
                g_out[p3 + 0] = g0;
                g_out[p3 + 1] = g1;
                g_out[p3 + 2] = g2;
                if (write_diff != 0) {
                    r_out[p3 + 0] = g0 - v0;
                    r_out[p3 + 1] = g1 - v1;
                    r_out[p3 + 2] = g2 - v2;
                }
            }
        }
    }
}
"""


def fused_inverse_residual_3d(
    w_disp: torch.Tensor,
    v_curr: torch.Tensor,
    x_base: torch.Tensor,
    scale_vec3: torch.Tensor,
    *,
    m_norm: Optional[torch.Tensor] = None,
    b_norm: Optional[torch.Tensor] = None,
    use_physical: bool = True,
    write_err: bool = True,
    need_mean: bool = True,
    err_buf: Optional[torch.Tensor] = None,
    sn_buf: Optional[torch.Tensor] = None,
) -> Optional[Tuple[Optional[torch.Tensor], Optional[torch.Tensor], torch.Tensor]]:
    """Single-pass channel-last 3-D inverse residual evaluation + block reduction on MPS and CUDA NVRTC.

    Returns ``(err_out, sn_out, stats_b3)`` where ``stats_b3`` is ``(B, 3)`` = ``[residual_fp, max_err, mean_err]``.
    When ``write_err=False`` (e.g. Anderson candidate safeguard check), skips writing ``err_out`` and ``sn_out``
    to DRAM completely (`0` DRAM writes).
    """
    if (
        w_disp.ndim != 5
        or w_disp.shape[-1] != 3
        or v_curr.shape != w_disp.shape
        or w_disp.dtype != torch.float32
        or v_curr.dtype != torch.float32
        or (torch.is_grad_enabled() and (w_disp.requires_grad or v_curr.requires_grad))
    ):
        return None
    use_mps = has_mps_shader_backend(w_disp.device)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(w_disp.device)
    if not (use_mps or use_cuda):
        return None

    b_sz, nz, ny, nx, _ = w_disp.shape
    n_vox = nz * ny * nx
    if b_sz == 0 or n_vox == 0:
        return None
    if x_base.ndim != 5 or x_base.shape[1:] != w_disp.shape[1:] or x_base.shape[0] not in (1, b_sz):
        return None

    dev = w_disp.device
    fn_res = None
    fn_red = None
    lib = None
    if use_mps:
        lib = _get_msl_lib("inverse_3d", _MSL_INVERSE_3D)
        if lib is None:
            return None
    if use_cuda:
        fn_res = _get_cuda_kernel("inverse_3d", _CUDA_INVERSE_3D, "inv_residual_blocks_3d", dev)
        if fn_res is not None:
            fn_red = _get_cuda_kernel("inverse_3d", _CUDA_INVERSE_3D, "inv_stats_reduce_3d", dev)
        if fn_res is None or fn_red is None:
            return None

    w_c = w_disp if w_disp.is_contiguous() else w_disp.contiguous()
    v_c = v_curr if v_curr.is_contiguous() else v_curr.contiguous()
    xb_c = x_base if x_base.is_contiguous() else x_base.contiguous()
    sc_v = scale_vec3.reshape(3)
    sc_c = sc_v if (sc_v.device == dev and sc_v.dtype == torch.float32 and sc_v.is_contiguous()) else sc_v.to(device=dev, dtype=torch.float32).contiguous()

    if use_physical:
        if m_norm is None or b_norm is None:
            return None
        m_c = m_norm if (m_norm.device == dev and m_norm.dtype == torch.float32 and m_norm.is_contiguous()) else m_norm.to(device=dev, dtype=torch.float32).contiguous()
        bn_v = b_norm.reshape(3)
        bn_c = bn_v if (bn_v.device == dev and bn_v.dtype == torch.float32 and bn_v.is_contiguous()) else bn_v.to(device=dev, dtype=torch.float32).contiguous()
    else:
        z3 = _cached_zero_vec3(dev)
        m_c = _cached_eye3(dev)
        bn_c = z3

    if write_err:
        err_out = err_buf if (err_buf is not None and err_buf.shape == w_c.shape and err_buf.is_contiguous()) else torch.empty_like(w_c)
        sn_out = sn_buf if (sn_buf is not None and sn_buf.shape == (b_sz, nz, ny, nx, 1) and sn_buf.is_contiguous()) else torch.empty((b_sz, nz, ny, nx, 1), device=dev, dtype=torch.float32)
    else:
        dummy = _cached_zero_vec3(dev)
        err_out = dummy
        sn_out = dummy

    block_sz = 2048
    n_blocks = max(1, (n_vox + block_sz - 1) // block_sz)
    out_blocks = torch.empty((b_sz, n_blocks, 3), device=dev, dtype=torch.float32)
    stats_out = torch.empty((b_sz, 3), device=dev, dtype=torch.float32)
    flags = (
        (1 if use_physical else 0)
        | ((1 if (xb_c.shape[0] == 1 and b_sz > 1) else 0) << 1)
        | ((1 if write_err else 0) << 2)
        | ((1 if need_mean else 0) << 3)
    )

    if use_mps:
        dims_r = _cached_int4(dev, nx, ny, nz, b_sz)
        cfg_r = _cached_int4(dev, block_sz, flags, 0, 0)
        dims_s = _cached_int4(dev, n_blocks, b_sz, n_vox, 0)
        lib.inv_residual_blocks_3d(
            w_c, v_c, xb_c, m_c, bn_c, sc_c, err_out, sn_out, out_blocks, dims_r, cfg_r,
            threads=(n_blocks * 256, b_sz, 1), group_size=(256, 1, 1),
        )
        lib.inv_stats_reduce_3d(
            out_blocks, stats_out, dims_s,
            threads=(b_sz * 256, 1, 1), group_size=(256, 1, 1),
        )
    else:
        fn_res(
            grid=(int(n_blocks), min(int(b_sz), 65535), 1),
            block=(256, 1, 1),
            args=[
                w_c, v_c, xb_c, m_c, bn_c, sc_c, err_out, sn_out, out_blocks,
                int(nx), int(ny), int(nz), int(b_sz), int(block_sz), int(flags),
            ],
        )
        fn_red(
            grid=(min(int(b_sz), 65535), 1, 1),
            block=(256, 1, 1),
            args=[out_blocks, stats_out, int(n_blocks), int(b_sz), int(n_vox)],
        )
    del out_blocks
    if not write_err:
        return None, None, stats_out
    return err_out, sn_out, stats_out


def fused_inverse_fp_step_3d(
    v_curr: torch.Tensor,
    err_in: torch.Tensor,
    sn_in: torch.Tensor,
    stats_in: torch.Tensor,
    *,
    epsilon: float,
    relaxation: float = 1.0,
    stationary_boundary: bool = True,
    r_diff_out: Optional[torch.Tensor] = None,
    g_out: Optional[torch.Tensor] = None,
) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
    """Single-pass clipped fixed-point step + analytical stationary boundary + optional ``r_k = g_k - v_k``."""
    if (
        v_curr.ndim != 5
        or v_curr.shape[-1] != 3
        or v_curr.dtype != torch.float32
        or err_in.shape != v_curr.shape
    ):
        return None
    use_mps = has_mps_shader_backend(v_curr.device)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(v_curr.device)
    if not (use_mps or use_cuda):
        return None

    b_sz, nz, ny, nx, _ = v_curr.shape
    dev = v_curr.device
    fn_fp = None
    lib = None
    if use_mps:
        lib = _get_msl_lib("inverse_3d", _MSL_INVERSE_3D)
        if lib is None:
            return None
    if use_cuda:
        fn_fp = _get_cuda_kernel("inverse_3d", _CUDA_INVERSE_3D, "inv_fp_step_and_diff_3d", dev)
        if fn_fp is None:
            return None

    v_c = v_curr if v_curr.is_contiguous() else v_curr.contiguous()
    e_c = err_in if err_in.is_contiguous() else err_in.contiguous()
    sn_c = sn_in if sn_in.is_contiguous() else sn_in.contiguous()
    st_c = stats_in if stats_in.is_contiguous() else stats_in.contiguous()
    g_buf = g_out if (g_out is not None and g_out.shape == v_c.shape and g_out.is_contiguous()) else torch.empty_like(v_c)
    write_diff = r_diff_out is not None
    r_buf = r_diff_out if write_diff else _cached_zero_vec3(dev)

    if use_mps:
        dims_t = _cached_int4(dev, nx, ny, nz, b_sz)
        cfg_t = _cached_float4(
            dev, float(epsilon), float(relaxation), 1.0 if stationary_boundary else 0.0, 1.0 if write_diff else 0.0
        )
        lib.inv_fp_step_and_diff_3d(
            v_c, e_c, sn_c, st_c, g_buf, r_buf, dims_t, cfg_t, threads=(nx, ny, nz * b_sz)
        )
    else:
        gx = _ceil_div(nx, 8)
        gy = min(_ceil_div(ny, 8), 65535)
        gz = min(_ceil_div(nz * b_sz, 4), 65535)
        fn_fp(
            grid=(gx, gy, gz),
            block=(8, 8, 4),
            args=[
                v_c, e_c, sn_c, st_c, g_buf, r_buf,
                int(nx), int(ny), int(nz), int(b_sz),
                float(epsilon), float(relaxation),
                1 if stationary_boundary else 0,
                1 if write_diff else 0,
            ],
        )
    return g_buf, (r_buf if write_diff else None)


# ==============================================================================
# 8. L1-Resident In-Place 3-D Spectral Helmholtz / Navier / Sobolev Filter
# ==============================================================================

_MSL_SPECTRAL_3D = """
#include <metal_stdlib>
using namespace metal;

kernel void spectral_helmholtz_inplace_3d(
    device float2* m_fft [[buffer(0)]],
    constant float* kz_tsq [[buffer(1)]],
    constant float* ky_tsq [[buffer(2)]],
    constant float* kx_tsq [[buffer(3)]],
    constant float* kz_diff [[buffer(4)]],
    constant float* ky_diff [[buffer(5)]],
    constant float* kx_diff [[buffer(6)]],
    constant int4& dims [[buffer(7)]],
    constant float4& cfg [[buffer(8)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // m_fft: (b_sz, 3, nz, ny, nx_rfft) complex64 viewed as float2
    // dims = (nx_rfft, ny, nz, b_sz | (mode << 16))
    // mode 0 (Navier/Sobolev/Solenoidal): cfg = (alpha, s_pow, kappa, 0)
    // mode 1 (Div-Curl): cfg = (alpha, beta, gamma, s_env)
    int ix = int(gid.x), iy = int(gid.y), iz_b = int(gid.z);
    int nx_r = dims.x, ny = dims.y, nz = dims.z;
    int b_sz = dims.w & 0xFFFF;
    int mode = (dims.w >> 16) & 0xFF;
    if (ix >= nx_r || iy >= ny || iz_b >= nz * b_sz) return;

    int b = iz_b / nz;
    int iz = iz_b - b * nz;
    long vol_r = long(nz) * ny * nx_r;
    long vox = (long(iz) * ny + iy) * nx_r + ix;
    device float2* b_ptr = m_fft + long(b) * 3 * vol_r + vox;

    float k_sq = kz_tsq[iz] + ky_tsq[iy] + kx_tsq[ix];
    float2 m0 = b_ptr[0];
    float2 m1 = b_ptr[vol_r];
    float2 m2 = b_ptr[2 * vol_r];

    if (mode == 0) {
        float alpha = cfg.x;
        float s_pow = cfg.y;
        float kappa = cfg.z;
        float k_base = 1.0f;
        if (s_pow > 0.0f && alpha > 0.0f) {
            float inv = 1.0f / (1.0f + alpha * k_sq);
            k_base = (s_pow == 2.0f) ? (inv * inv) : pow(inv, s_pow);
        }
        if (kappa == 0.0f) {
            b_ptr[0] = m0 * k_base;
            b_ptr[vol_r] = m1 * k_base;
            b_ptr[2 * vol_r] = m2 * k_base;
            return;
        }
        float kz = kz_diff[iz], ky = ky_diff[iy], kx = kx_diff[ix];
        float ksq_d = kz * kz + ky * ky + kx * kx;
        float k_proj = (ksq_d == 0.0f) ? 0.0f : (kappa * k_base / fmax(ksq_d, 1e-30f));
        float2 k_dot_m = (m0 * kz + m1 * ky + m2 * kx) * k_proj;
        b_ptr[0] = m0 * k_base - k_dot_m * kz;
        b_ptr[vol_r] = m1 * k_base - k_dot_m * ky;
        b_ptr[2 * vol_r] = m2 * k_base - k_dot_m * kx;
    } else {
        float alpha = cfg.x, beta = cfg.y, gamma = cfg.z, s_env = cfg.w;
        float k_sq_safe = (k_sq == 0.0f) ? 1.0f : k_sq;
        float env = 1.0f;
        if (s_env > 0.0f) {
            float inv = 1.0f / (1.0f + alpha * k_sq);
            env = (s_env == 2.0f) ? (inv * inv) : pow(inv, s_env);
        }
        float dc_val = 1.0f / alpha;
        float f_div = (k_sq == 0.0f) ? dc_val : (env / (alpha + beta * k_sq_safe));
        float f_curl = (k_sq == 0.0f) ? dc_val : (env / (alpha + gamma * k_sq_safe));
        float kz = kz_diff[iz], ky = ky_diff[iy], kx = kx_diff[ix];
        float ksq_d = kz * kz + ky * ky + kx * kx;
        float p_scale = (ksq_d == 0.0f) ? 0.0f : ((f_div - f_curl) / fmax(ksq_d, 1e-30f));
        float2 k_dot_m = (m0 * kz + m1 * ky + m2 * kx) * p_scale;
        b_ptr[0] = m0 * f_curl + k_dot_m * kz;
        b_ptr[vol_r] = m1 * f_curl + k_dot_m * ky;
        b_ptr[2 * vol_r] = m2 * f_curl + k_dot_m * kx;
    }
}
"""

_CUDA_SPECTRAL_3D = r"""
extern "C" __global__ void spectral_helmholtz_inplace_3d(
    float* __restrict__ m_fft,
    const float* __restrict__ kz_tsq,
    const float* __restrict__ ky_tsq,
    const float* __restrict__ kx_tsq,
    const float* __restrict__ kz_diff,
    const float* __restrict__ ky_diff,
    const float* __restrict__ kx_diff,
    int nx_r,
    int ny,
    int nz,
    int b_and_mode,
    double p0_d,
    double p1_d,
    double p2_d,
    double p3_d
) {
    int b_sz = b_and_mode & 0xFFFF;
    int mode = (b_and_mode >> 16) & 0xFF;
    float p0 = (float)p0_d, p1 = (float)p1_d, p2 = (float)p2_d, p3 = (float)p3_d;
    long long vol_r = (long long)nz * ny * nx_r;
    int nz_total = nz * b_sz;

    for (int iz_b = blockIdx.z * blockDim.z + threadIdx.z; iz_b < nz_total; iz_b += gridDim.z * blockDim.z) {
        int b = iz_b / nz;
        int iz = iz_b - b * nz;
        float kzt = kz_tsq[iz];
        float kzd = kz_diff[iz];
        for (int iy = blockIdx.y * blockDim.y + threadIdx.y; iy < ny; iy += gridDim.y * blockDim.y) {
            float kyt = ky_tsq[iy];
            float kyd = ky_diff[iy];
            for (int ix = blockIdx.x * blockDim.x + threadIdx.x; ix < nx_r; ix += gridDim.x * blockDim.x) {
                long long vox = ((long long)iz * ny + iy) * nx_r + ix;
                float* b_ptr = m_fft + ((long long)b * 3LL * vol_r + vox) * 2LL;
                long long s_ch = vol_r * 2LL;

                float k_sq = kzt + kyt + kx_tsq[ix];
                float m0r = b_ptr[0], m0i = b_ptr[1];
                float m1r = b_ptr[s_ch + 0], m1i = b_ptr[s_ch + 1];
                float m2r = b_ptr[2LL * s_ch + 0], m2i = b_ptr[2LL * s_ch + 1];

                if (mode == 0) {
                    float k_base = 1.0f;
                    if (p1 > 0.0f && p0 > 0.0f) {
                        float inv = 1.0f / (1.0f + p0 * k_sq);
                        k_base = (p1 == 2.0f) ? (inv * inv) : powf(inv, p1);
                    }
                    if (p2 == 0.0f) {
                        b_ptr[0] = m0r * k_base; b_ptr[1] = m0i * k_base;
                        b_ptr[s_ch + 0] = m1r * k_base; b_ptr[s_ch + 1] = m1i * k_base;
                        b_ptr[2LL * s_ch + 0] = m2r * k_base; b_ptr[2LL * s_ch + 1] = m2i * k_base;
                        continue;
                    }
                    float kxd = kx_diff[ix];
                    float ksq_d = kzd * kzd + kyd * kyd + kxd * kxd;
                    float k_proj = (ksq_d == 0.0f) ? 0.0f : (p2 * k_base / fmaxf(ksq_d, 1e-30f));
                    float dot_r = (m0r * kzd + m1r * kyd + m2r * kxd) * k_proj;
                    float dot_i = (m0i * kzd + m1i * kyd + m2i * kxd) * k_proj;
                    b_ptr[0] = m0r * k_base - dot_r * kzd; b_ptr[1] = m0i * k_base - dot_i * kzd;
                    b_ptr[s_ch + 0] = m1r * k_base - dot_r * kyd; b_ptr[s_ch + 1] = m1i * k_base - dot_i * kyd;
                    b_ptr[2LL * s_ch + 0] = m2r * k_base - dot_r * kxd; b_ptr[2LL * s_ch + 1] = m2i * k_base - dot_i * kxd;
                } else {
                    float k_sq_safe = (k_sq == 0.0f) ? 1.0f : k_sq;
                    float env = 1.0f;
                    if (p3 > 0.0f) {
                        float inv = 1.0f / (1.0f + p0 * k_sq);
                        env = (p3 == 2.0f) ? (inv * inv) : powf(inv, p3);
                    }
                    float dc_val = 1.0f / p0;
                    float f_div = (k_sq == 0.0f) ? dc_val : (env / (p0 + p1 * k_sq_safe));
                    float f_curl = (k_sq == 0.0f) ? dc_val : (env / (p0 + p2 * k_sq_safe));
                    float kxd = kx_diff[ix];
                    float ksq_d = kzd * kzd + kyd * kyd + kxd * kxd;
                    float p_scale = (ksq_d == 0.0f) ? 0.0f : ((f_div - f_curl) / fmaxf(ksq_d, 1e-30f));
                    float dot_r = (m0r * kzd + m1r * kyd + m2r * kxd) * p_scale;
                    float dot_i = (m0i * kzd + m1i * kyd + m2i * kxd) * p_scale;
                    b_ptr[0] = m0r * f_curl + dot_r * kzd; b_ptr[1] = m0i * f_curl + dot_i * kzd;
                    b_ptr[s_ch + 0] = m1r * f_curl + dot_r * kyd; b_ptr[s_ch + 1] = m1i * f_curl + dot_i * kyd;
                    b_ptr[2LL * s_ch + 0] = m2r * f_curl + dot_r * kxd; b_ptr[2LL * s_ch + 1] = m2i * f_curl + dot_i * kxd;
                }
            }
        }
    }
}
"""

_SPECTRAL_1D_CACHE: dict[Tuple[Tuple[int, int, int], Tuple[float, float, float], str], Tuple[torch.Tensor, ...]] = {}


def _get_spectral_1d_vecs(
    spatial_shape: Tuple[int, int, int],
    spacing_zyx: Tuple[float, float, float],
    dev: torch.device,
) -> Tuple[torch.Tensor, ...]:
    key = (spatial_shape, spacing_zyx, str(dev))
    with _CACHE_LOCK:
        cached = _SPECTRAL_1D_CACHE.get(key)
        if cached is not None:
            return cached
    nz, ny, nx = spatial_shape
    sz, sy, sx = spacing_zyx
    kz_t = (torch.fft.fftfreq(nz, d=max(sz, 1e-6), device=dev, dtype=torch.float32) * (2.0 * math.pi)).contiguous()
    ky_t = (torch.fft.fftfreq(ny, d=max(sy, 1e-6), device=dev, dtype=torch.float32) * (2.0 * math.pi)).contiguous()
    kx_t = (torch.fft.rfftfreq(nx, d=max(sx, 1e-6), device=dev, dtype=torch.float32) * (2.0 * math.pi)).contiguous()
    kz_d = kz_t.clone()
    ky_d = ky_t.clone()
    kx_d = kx_t.clone()
    if nz % 2 == 0:
        kz_d[nz // 2] = 0.0
    if ny % 2 == 0:
        ky_d[ny // 2] = 0.0
    if nx % 2 == 0:
        kx_d[-1] = 0.0
    vecs = (kz_t.square().contiguous(), ky_t.square().contiguous(), kx_t.square().contiguous(), kz_d, ky_d, kx_d)
    with _CACHE_LOCK:
        if len(_SPECTRAL_1D_CACHE) >= 64:
            _SPECTRAL_1D_CACHE.pop(next(iter(_SPECTRAL_1D_CACHE)))
        _SPECTRAL_1D_CACHE[key] = vecs
    return vecs


def fused_spectral_helmholtz_inplace_3d(
    m_fft: torch.Tensor,
    spatial_shape: Sequence[int],
    spacing_zyx: Sequence[float],
    *,
    mode: int = 0,
    p0: float = 1.5,
    p1: float = 2.0,
    p2: float = 0.625,
    p3: float = 0.0,
) -> bool:
    """In-place L1-resident 3-D spectral Helmholtz/Navier/Sobolev/Solenoidal/Div-Curl filter on ``m_fft`` ``(B, 3, Z, Y, X_rfft)``."""
    if (
        m_fft.ndim != 5
        or m_fft.shape[1] != 3
        or m_fft.dtype != torch.complex64
        or len(spatial_shape) != 3
        or (torch.is_grad_enabled() and m_fft.requires_grad)
    ):
        return False
    dev = m_fft.device
    use_mps = has_mps_shader_backend(dev)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(dev)
    if not (use_mps or use_cuda):
        return False

    b_sz, _, nz, ny, nx_r = m_fft.shape
    if b_sz == 0 or nz == 0 or ny == 0 or nx_r == 0 or b_sz >= 65535:
        return False
    m_real = torch.view_as_real(m_fft)
    if not m_real.is_contiguous():
        return False

    fn_cu = None
    lib = None
    if use_mps:
        lib = _get_msl_lib("spectral_3d", _MSL_SPECTRAL_3D)
        if lib is None:
            return False
    if use_cuda:
        fn_cu = _get_cuda_kernel("spectral_3d", _CUDA_SPECTRAL_3D, "spectral_helmholtz_inplace_3d", dev)
        if fn_cu is None:
            return False

    sh_tup = (int(spatial_shape[0]), int(spatial_shape[1]), int(spatial_shape[2]))
    sp_tup = (float(spacing_zyx[0]), float(spacing_zyx[1]), float(spacing_zyx[2]))
    kz_tsq, ky_tsq, kx_tsq, kz_d, ky_d, kx_d = _get_spectral_1d_vecs(sh_tup, sp_tup, dev)
    packed_bm = int(b_sz | ((int(mode) & 0xFF) << 16))

    if use_mps:
        dims_t = _cached_int4(dev, nx_r, ny, nz, packed_bm)
        cfg_t = _cached_float4(dev, float(p0), float(p1), float(p2), float(p3))
        lib.spectral_helmholtz_inplace_3d(
            m_real, kz_tsq, ky_tsq, kx_tsq, kz_d, ky_d, kx_d, dims_t, cfg_t, threads=(nx_r, ny, nz * b_sz)
        )
        return True

    gx = _ceil_div(nx_r, 8)
    gy = min(_ceil_div(ny, 8), 65535)
    gz = min(_ceil_div(nz * b_sz, 4), 65535)
    fn_cu(
        grid=(gx, gy, gz),
        block=(8, 8, 4),
        args=[
            m_real, kz_tsq, ky_tsq, kx_tsq, kz_d, ky_d, kx_d,
            int(nx_r), int(ny), int(nz), packed_bm,
            float(p0), float(p1), float(p2), float(p3),
        ],
    )
    return True


# ==============================================================================
# 9. Bitwise-Deterministic q64 Scatter-Add & Sparse Digital Diffeomorphism Kernels
# ==============================================================================

_MSL_DDIFFEO_3D = """
#include <metal_stdlib>
using namespace metal;

inline void q64_shifts_from_max_bits(uint mb, thread float& s1_f, thread float& s2_f) {
    int biased_exp = int((mb >> 23) & 0xFFu);
    int exp_m = (biased_exp == 0) ? -125 : (biased_exp - 126);
    int shift = 38 - exp_m;
    int s1 = clamp(shift, -120, 120);
    int s2 = clamp(shift - s1, -120, 120);
    s1_f = as_type<float>(uint(s1 + 127) << 23);
    s2_f = as_type<float>(uint(s2 + 127) << 23);
}

inline void q64_inv_shifts_from_max_bits(uint mb, thread float& inv_s1_f, thread float& inv_s2_f) {
    int biased_exp = int((mb >> 23) & 0xFFu);
    int exp_m = (biased_exp == 0) ? -125 : (biased_exp - 126);
    int shift = 38 - exp_m;
    int s1 = clamp(shift, -120, 120);
    int s2 = clamp(shift - s1, -120, 120);
    inv_s1_f = as_type<float>(uint(-s1 + 127) << 23);
    inv_s2_f = as_type<float>(uint(-s2 + 127) << 23);
}

inline void q64_atomic_add_scalar(device atomic_uint* lo_hi, long scalar_idx, float val, float s1_f, float s2_f) {
    if (val == 0.0f || !isfinite(val)) return;
    long q = long(rint((val * s1_f) * s2_f));
    ulong uq = ulong(q);
    if (uq == 0ul) return;
    uint lo_p = uint(uq & 0xFFFFFFFFul);
    uint hi_p = uint(uq >> 32);
    long base = scalar_idx * 2;
    uint old_lo = atomic_fetch_add_explicit(lo_hi + base, lo_p, memory_order_relaxed);
    uint carry = ((old_lo + lo_p) < old_lo) ? 1u : 0u;
    uint hi_add = hi_p + carry;
    if (hi_add != 0u) {
        atomic_fetch_add_explicit(lo_hi + base + 1, hi_add, memory_order_relaxed);
    }
}

inline void q64_atomic_add_vec3(device atomic_uint* lo_hi, int row_idx, float3 v, float s1_f, float s2_f) {
    long base_s = long(row_idx) * 3;
    q64_atomic_add_scalar(lo_hi, base_s + 0, v.x, s1_f, s2_f);
    q64_atomic_add_scalar(lo_hi, base_s + 1, v.y, s1_f, s2_f);
    q64_atomic_add_scalar(lo_hi, base_s + 2, v.z, s1_f, s2_f);
}

kernel void q64_scatter_max_abs_f32(
    device const float* src [[buffer(0)]],
    device const int* idx [[buffer(1)]],
    device atomic_uint* max_bits [[buffer(2)]],
    constant int4& dims [[buffer(3)]],
    uint tid_g [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    // dims = (n_items, k_rows, c_dim, 0)
    int n_items = dims.x, k_rows = dims.y, c_dim = dims.z;
    float m_loc = 0.0f;
    if (int(tid_g) < n_items) {
        int r = idx[tid_g];
        if (r >= 0 && r < k_rows) {
            long p = long(tid_g) * c_dim;
            for (int c = 0; c < c_dim; ++c) {
                float v = fabs(src[p + c]);
                if (isfinite(v)) m_loc = fmax(m_loc, v);
            }
        }
    }
    m_loc = simd_max(m_loc);
    if (simd_lane == 0 && m_loc > 0.0f) {
        atomic_fetch_max_explicit(max_bits, as_type<uint>(m_loc), memory_order_relaxed);
    }
}

kernel void q64_scatter_accum_f32(
    device const float* src [[buffer(0)]],
    device const int* idx [[buffer(1)]],
    device const uint* max_bits [[buffer(2)]],
    device atomic_uint* lo_hi [[buffer(3)]],
    constant int4& dims [[buffer(4)]],
    uint tid_g [[thread_position_in_grid]]
) {
    int i = int(tid_g);
    int n_items = dims.x, k_rows = dims.y, c_dim = dims.z;
    if (i >= n_items) return;
    uint mb = max_bits[0];
    if (mb == 0u) return;
    int r = idx[i];
    if (r < 0 || r >= k_rows) return;
    float s1_f, s2_f;
    q64_shifts_from_max_bits(mb, s1_f, s2_f);
    long p_in = long(i) * c_dim;
    long p_out = long(r) * c_dim;
    for (int c = 0; c < c_dim; ++c) {
        q64_atomic_add_scalar(lo_hi, p_out + c, src[p_in + c], s1_f, s2_f);
    }
}

kernel void q64_finalize_f32(
    device const uint* lo_hi [[buffer(0)]],
    device const uint* max_bits [[buffer(1)]],
    device float* dst [[buffer(2)]],
    constant int4& dims [[buffer(3)]],
    uint tid_g [[thread_position_in_grid]]
) {
    // dims = (n_scalars, add_into_dst, 0, 0)
    int i = int(tid_g);
    int n_scalars = dims.x;
    int add_into = dims.y;
    if (i >= n_scalars) return;
    uint mb = max_bits[0];
    if (mb == 0u) {
        if (add_into == 0) dst[i] = 0.0f;
        return;
    }
    float inv_s1, inv_s2;
    q64_inv_shifts_from_max_bits(mb, inv_s1, inv_s2);
    ulong lo = ulong(lo_hi[long(i) * 2 + 0]);
    ulong hi = ulong(lo_hi[long(i) * 2 + 1]);
    long q_sum = long((hi << 32) | lo);
    float val = (float(q_sum) * inv_s1) * inv_s2;
    if (add_into != 0) dst[i] += val;
    else dst[i] = val;
}

inline float3 dd_load_act_msl(device const float* d_fd, int idx) {
    if (idx < 0) return float3(0.0f);
    long p = long(idx) * 3;
    return float3(d_fd[p + 0], d_fd[p + 1], d_fd[p + 2]);
}

inline float dd_det3_msl(float3 r0, float3 r1, float3 r2, float s_d) {
    float cx = r1.y * r2.z - r1.z * r2.y;
    float cy = r1.z * r2.x - r1.x * r2.z;
    float cz = r1.x * r2.y - r1.y * r2.x;
    return s_d * (r0.x * cx + r0.y * cy + r0.z * cz);
}

inline void dd_cof_rows_msl(float3 r0, float3 r1, float3 r2, float scale, thread float3& c0, thread float3& c1, thread float3& c2) {
    c0 = cross(r1, r2) * scale;
    c1 = cross(r2, r0) * scale;
    c2 = cross(r0, r1) * scale;
}

kernel void dd_sparse_row_fwd_3d(
    device const float* d_fd [[buffer(0)]],
    device const int* idx13 [[buffer(1)]],
    device const float* m2 [[buffer(2)]],
    device const float* m4 [[buffer(3)]],
    device const float* mp [[buffer(4)]],
    device const float* mm [[buffer(5)]],
    device const float* scales9 [[buffer(6)]],
    constant float4& inv12h_sd [[buffer(7)]],
    device float* det2_out [[buffer(8)]],
    device float* det4_out [[buffer(9)]],
    device float* detp_out [[buffer(10)]],
    device float* detm_out [[buffer(11)]],
    device float* sm_blocks [[buffer(12)]],
    constant int4& dims [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid_u [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // dims = (k_sten, flags, 0, 0), flags: bit0=inc4, bit1=inc_cell
    threadgroup float smem[8];
    int k_sten = dims.x;
    int flags = dims.y;
    bool inc4 = (flags & 1) != 0;
    bool inc_cell = (flags & 2) != 0;
    int blk = int(tgid.x);
    int tid = int(tid_u);
    int s = blk * 256 + tid;

    float sm_loc = 0.0f;
    if (s < k_sten) {
        float s_d = inv12h_sd.w;
        float inv12[3] = {inv12h_sd.x, inv12h_sd.y, inv12h_sd.z};
        device const int* idp = idx13 + long(s) * 13;
        device const float* scp = scales9 + long(s) * 9;
        device const float* m2p = m2 + long(s) * 9;
        device const float* m4p = m4 + long(s) * 9;
        device const float* mpp = mp + long(s) * 9;
        device const float* mmp = mm + long(s) * 9;

        float3 dc = dd_load_act_msl(d_fd, idp[12]);
        float3 r2[3], r4[3], rp[3], rm[3];

        for (int ax = 0; ax < 3; ++ax) {
            float3 hi1 = dd_load_act_msl(d_fd, idp[ax]);
            float3 lo1 = dd_load_act_msl(d_fd, idp[3 + ax]);
            float3 fd = hi1 - dc;
            float3 bd = dc - lo1;
            float3 lap = fd - bd;
            sm_loc += dot(fd, fd) + dot(bd, bd) + 0.5f * dot(lap, lap);

            float3 b2 = float3(m2p[ax * 3 + 0], m2p[ax * 3 + 1], m2p[ax * 3 + 2]);
            r2[ax] = b2 + (hi1 - lo1) * scp[ax];
            if (inc4) {
                float3 hi2 = dd_load_act_msl(d_fd, idp[6 + ax]);
                float3 lo2 = dd_load_act_msl(d_fd, idp[9 + ax]);
                float3 b4 = float3(m4p[ax * 3 + 0], m4p[ax * 3 + 1], m4p[ax * 3 + 2]);
                r4[ax] = b4 + (lo2 - 8.0f * lo1 + 8.0f * hi1 - hi2) * inv12[ax];
            }
            if (inc_cell) {
                float3 bp = float3(mpp[ax * 3 + 0], mpp[ax * 3 + 1], mpp[ax * 3 + 2]);
                float3 bm = float3(mmp[ax * 3 + 0], mmp[ax * 3 + 1], mmp[ax * 3 + 2]);
                rp[ax] = bp + fd * scp[3 + ax];
                rm[ax] = bm + bd * scp[6 + ax];
            }
        }
        float d2 = dd_det3_msl(r2[0], r2[1], r2[2], s_d);
        det2_out[s] = d2;
        det4_out[s] = inc4 ? dd_det3_msl(r4[0], r4[1], r4[2], s_d) : d2;
        if (inc_cell) {
            detp_out[s] = dd_det3_msl(rp[0], rp[1], rp[2], s_d);
            detm_out[s] = dd_det3_msl(rm[0], rm[1], rm[2], s_d);
        }
    }

    sm_loc = simd_sum(sm_loc);
    if (simd_lane == 0 && simd_id < 8) smem[simd_id] = sm_loc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int sg = 0; sg < 8; ++sg) tot += smem[sg];
        sm_blocks[blk] = tot;
    }
}

kernel void dd_sparse_row_bwd_q64_3d(
    device const float* d_fd [[buffer(0)]],
    device const int* idx13 [[buffer(1)]],
    device const float* m2 [[buffer(2)]],
    device const float* m4 [[buffer(3)]],
    device const float* mp [[buffer(4)]],
    device const float* mm [[buffer(5)]],
    device const float* scales9 [[buffer(6)]],
    constant float4& inv12h_sd [[buffer(7)]],
    device const float* g_det2 [[buffer(8)]],
    device const float* g_det4 [[buffer(9)]],
    device const float* g_detp [[buffer(10)]],
    device const float* g_detm [[buffer(11)]],
    device const float* g_sm_ptr [[buffer(12)]],
    device atomic_uint* max_bits [[buffer(13)]],
    device const uint* max_bits_ro [[buffer(14)]],
    device atomic_uint* lo_hi [[buffer(15)]],
    constant int4& dims [[buffer(16)]],
    uint tid_g [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    // dims = (k_sten, flags, mode, 0); mode 0 = max_abs pass, mode 1 = q64 scatter pass
    int k_sten = dims.x;
    int flags = dims.y;
    int mode = dims.z;
    bool inc4 = (flags & 1) != 0;
    bool inc_cell = (flags & 2) != 0;
    int s = int(tid_g);

    uint mb = (mode == 1) ? max_bits_ro[0] : 0u;
    if (mode == 1 && mb == 0u) return;

    float m_loc = 0.0f;
    if (s < k_sten) {
        float s_d = inv12h_sd.w;
        float inv12[3] = {inv12h_sd.x, inv12h_sd.y, inv12h_sd.z};
        device const int* idp = idx13 + long(s) * 13;
        device const float* scp = scales9 + long(s) * 9;
        device const float* m2p = m2 + long(s) * 9;
        device const float* m4p = m4 + long(s) * 9;
        device const float* mpp = mp + long(s) * 9;
        device const float* mmp = mm + long(s) * 9;

        float3 dc = dd_load_act_msl(d_fd, idp[12]);
        float3 hi1[3], lo1[3], r2[3], r4[3], rp[3], rm[3];
        float3 g_sm_hi[3], g_sm_lo[3];
        float gsm = g_sm_ptr[0];

        for (int ax = 0; ax < 3; ++ax) {
            hi1[ax] = dd_load_act_msl(d_fd, idp[ax]);
            lo1[ax] = dd_load_act_msl(d_fd, idp[3 + ax]);
            float3 fd = hi1[ax] - dc;
            float3 bd = dc - lo1[ax];
            float3 lap = fd - bd;
            g_sm_hi[ax] = gsm * (2.0f * fd + lap);
            g_sm_lo[ax] = gsm * (-2.0f * bd + lap);

            float3 b2 = float3(m2p[ax * 3 + 0], m2p[ax * 3 + 1], m2p[ax * 3 + 2]);
            r2[ax] = b2 + (hi1[ax] - lo1[ax]) * scp[ax];
            if (inc4) {
                float3 hi2 = dd_load_act_msl(d_fd, idp[6 + ax]);
                float3 lo2 = dd_load_act_msl(d_fd, idp[9 + ax]);
                float3 b4 = float3(m4p[ax * 3 + 0], m4p[ax * 3 + 1], m4p[ax * 3 + 2]);
                r4[ax] = b4 + (lo2 - 8.0f * lo1[ax] + 8.0f * hi1[ax] - hi2) * inv12[ax];
            }
            if (inc_cell) {
                float3 bp = float3(mpp[ax * 3 + 0], mpp[ax * 3 + 1], mpp[ax * 3 + 2]);
                float3 bm = float3(mmp[ax * 3 + 0], mmp[ax * 3 + 1], mmp[ax * 3 + 2]);
                rp[ax] = bp + fd * scp[3 + ax];
                rm[ax] = bm + bd * scp[6 + ax];
            }
        }

        float gd2 = g_det2[s] + (inc4 ? 0.0f : g_det4[s]);
        float3 c2[3];
        dd_cof_rows_msl(r2[0], r2[1], r2[2], gd2 * s_d, c2[0], c2[1], c2[2]);

        float3 c4[3] = {float3(0.0f), float3(0.0f), float3(0.0f)};
        if (inc4) {
            dd_cof_rows_msl(r4[0], r4[1], r4[2], g_det4[s] * s_d, c4[0], c4[1], c4[2]);
        }
        float3 cp[3] = {float3(0.0f), float3(0.0f), float3(0.0f)};
        float3 cm[3] = {float3(0.0f), float3(0.0f), float3(0.0f)};
        if (inc_cell) {
            dd_cof_rows_msl(rp[0], rp[1], rp[2], g_detp[s] * s_d, cp[0], cp[1], cp[2]);
            dd_cof_rows_msl(rm[0], rm[1], rm[2], g_detm[s] * s_d, cm[0], cm[1], cm[2]);
        }

        float3 g_hi1[3], g_lo1[3], g_hi2[3], g_lo2[3];
        float3 g_dc = float3(0.0f);
        for (int ax = 0; ax < 3; ++ax) {
            float3 u2 = c2[ax] * scp[ax];
            float3 gh = g_sm_hi[ax] + u2;
            float3 gl = g_sm_lo[ax] - u2;
            g_dc -= (g_sm_hi[ax] + g_sm_lo[ax]);
            if (inc4) {
                float3 u4 = c4[ax] * inv12[ax];
                gh += 8.0f * u4;
                gl -= 8.0f * u4;
                g_hi2[ax] = -u4;
                g_lo2[ax] = u4;
            }
            if (inc_cell) {
                float3 up = cp[ax] * scp[3 + ax];
                float3 um = cm[ax] * scp[6 + ax];
                gh += up;
                gl -= um;
                g_dc += (um - up);
            }
            g_hi1[ax] = gh;
            g_lo1[ax] = gl;
        }

        if (mode == 0) {
            for (int ax = 0; ax < 3; ++ax) {
                if (idp[ax] >= 0) m_loc = fmax(m_loc, fmax(fabs(g_hi1[ax].x), fmax(fabs(g_hi1[ax].y), fabs(g_hi1[ax].z))));
                if (idp[3 + ax] >= 0) m_loc = fmax(m_loc, fmax(fabs(g_lo1[ax].x), fmax(fabs(g_lo1[ax].y), fabs(g_lo1[ax].z))));
                if (inc4) {
                    if (idp[6 + ax] >= 0) m_loc = fmax(m_loc, fmax(fabs(g_hi2[ax].x), fmax(fabs(g_hi2[ax].y), fabs(g_hi2[ax].z))));
                    if (idp[9 + ax] >= 0) m_loc = fmax(m_loc, fmax(fabs(g_lo2[ax].x), fmax(fabs(g_lo2[ax].y), fabs(g_lo2[ax].z))));
                }
            }
            if (idp[12] >= 0) m_loc = fmax(m_loc, fmax(fabs(g_dc.x), fmax(fabs(g_dc.y), fabs(g_dc.z))));
        } else {
            float s1_f, s2_f;
            q64_shifts_from_max_bits(mb, s1_f, s2_f);
            for (int ax = 0; ax < 3; ++ax) {
                if (idp[ax] >= 0) q64_atomic_add_vec3(lo_hi, idp[ax], g_hi1[ax], s1_f, s2_f);
                if (idp[3 + ax] >= 0) q64_atomic_add_vec3(lo_hi, idp[3 + ax], g_lo1[ax], s1_f, s2_f);
                if (inc4) {
                    if (idp[6 + ax] >= 0) q64_atomic_add_vec3(lo_hi, idp[6 + ax], g_hi2[ax], s1_f, s2_f);
                    if (idp[9 + ax] >= 0) q64_atomic_add_vec3(lo_hi, idp[9 + ax], g_lo2[ax], s1_f, s2_f);
                }
            }
            if (idp[12] >= 0) q64_atomic_add_vec3(lo_hi, idp[12], g_dc, s1_f, s2_f);
        }
    }
    if (mode == 0) {
        m_loc = simd_max(m_loc);
        if (simd_lane == 0 && m_loc > 0.0f) {
            atomic_fetch_max_explicit(max_bits, as_type<uint>(m_loc), memory_order_relaxed);
        }
    }
}

kernel void dd_chord_mov_fwd_3d(
    device const float* u_self0 [[buffer(0)]],
    device const float* d_self [[buffer(1)]],
    device const int* mov_act_idx [[buffer(2)]],
    device const float* x_mov [[buffer(3)]],
    device const float* u_other_flat [[buffer(4)]],
    device const int* lut_act [[buffer(5)]],
    device const float* d_other [[buffer(6)]],
    device const int* mov_batch [[buffer(7)]],
    constant float* a_to_vox [[buffer(8)]],
    constant float* b_to_vox [[buffer(9)]],
    constant float* err_mat [[buffer(10)]],
    device float* out_norm [[buffer(11)]],
    constant int4& dims [[buffer(12)]],
    constant int4& cfg [[buffer(13)]],
    uint tid_g [[thread_position_in_grid]]
) {
    // dims = (m_mov, nz, ny, nx), cfg = (k_other, 0, 0, 0)
    int m = int(tid_g);
    int m_mov = dims.x, nz = dims.y, ny = dims.z, nx = dims.w;
    if (m >= m_mov) return;
    int k_other = cfg.x;

    int a_s = mov_act_idx[m];
    long m3 = long(m) * 3;
    long as3 = long(a_s) * 3;
    float us0 = u_self0[m3 + 0] + d_self[as3 + 0];
    float us1 = u_self0[m3 + 1] + d_self[as3 + 1];
    float us2 = u_self0[m3 + 2] + d_self[as3 + 2];

    float px = x_mov[m3 + 0] + us0;
    float py = x_mov[m3 + 1] + us1;
    float pz = x_mov[m3 + 2] + us2;

    float vvz = px * a_to_vox[0] + py * a_to_vox[3] + pz * a_to_vox[6] + b_to_vox[0];
    float vvy = px * a_to_vox[1] + py * a_to_vox[4] + pz * a_to_vox[7] + b_to_vox[1];
    float vvx = px * a_to_vox[2] + py * a_to_vox[5] + pz * a_to_vox[8] + b_to_vox[2];

    float max_z = float(max(nz - 1, 0));
    float max_y = float(max(ny - 1, 0));
    float max_x = float(max(nx - 1, 0));
    if (vvz < 0.0f || vvz > max_z || vvy < 0.0f || vvy > max_y || vvx < 0.0f || vvx > max_x) {
        out_norm[m] = 0.0f;
        return;
    }

    int iz0 = clamp(int(floor(vvz)), 0, max(nz - 2, 0));
    int iy0 = clamp(int(floor(vvy)), 0, max(ny - 2, 0));
    int ix0 = clamp(int(floor(vvx)), 0, max(nx - 2, 0));
    int iz1 = min(iz0 + 1, max(nz - 1, 0));
    int iy1 = min(iy0 + 1, max(ny - 1, 0));
    int ix1 = min(ix0 + 1, max(nx - 1, 0));
    float tz = vvz - float(iz0), ty = vvy - float(iy0), tx = vvx - float(ix0);
    float omz = 1.0f - tz, omy = 1.0f - ty, omx = 1.0f - tx;

    long sz = long(ny) * nx;
    long sy = long(nx);
    long b_off = long(mov_batch[m]) * nz * sz;
    long c_idx[8] = {
        b_off + iz0 * sz + iy0 * sy + ix0,
        b_off + iz0 * sz + iy0 * sy + ix1,
        b_off + iz0 * sz + iy1 * sy + ix0,
        b_off + iz0 * sz + iy1 * sy + ix1,
        b_off + iz1 * sz + iy0 * sy + ix0,
        b_off + iz1 * sz + iy0 * sy + ix1,
        b_off + iz1 * sz + iy1 * sy + ix0,
        b_off + iz1 * sz + iy1 * sy + ix1
    };
    float w_c[8] = {
        omz * omy * omx, omz * omy * tx, omz * ty * omx, omz * ty * tx,
        tz * omy * omx,  tz * omy * tx,  tz * ty * omx,  tz * ty * tx
    };
    float3 uo = float3(0.0f);
    for (int c = 0; c < 8; ++c) {
        long ci = c_idx[c];
        float3 val = float3(u_other_flat[ci * 3 + 0], u_other_flat[ci * 3 + 1], u_other_flat[ci * 3 + 2]);
        if (k_other > 0) {
            int ai = lut_act[ci];
            if (ai >= 0 && ai < k_other) {
                val += float3(d_other[long(ai) * 3 + 0], d_other[long(ai) * 3 + 1], d_other[long(ai) * 3 + 2]);
            }
        }
        uo += val * w_c[c];
    }
    float sx_sum = us0 + uo.x, sy_sum = us1 + uo.y, sz_sum = us2 + uo.z;
    float r0 = sx_sum * err_mat[0] + sy_sum * err_mat[3] + sz_sum * err_mat[6];
    float r1 = sx_sum * err_mat[1] + sy_sum * err_mat[4] + sz_sum * err_mat[7];
    float r2 = sx_sum * err_mat[2] + sy_sum * err_mat[5] + sz_sum * err_mat[8];
    out_norm[m] = sqrt(r0 * r0 + r1 * r1 + r2 * r2 + 1e-12f) - 1e-6f;
}

kernel void dd_chord_mov_bwd_q64_3d(
    device const float* u_self0 [[buffer(0)]],
    device const float* d_self [[buffer(1)]],
    device const int* mov_act_idx [[buffer(2)]],
    device const float* x_mov [[buffer(3)]],
    device const float* u_other_flat [[buffer(4)]],
    device const int* lut_act [[buffer(5)]],
    device const float* d_other [[buffer(6)]],
    device const int* mov_batch [[buffer(7)]],
    constant float* a_to_vox [[buffer(8)]],
    constant float* b_to_vox [[buffer(9)]],
    constant float* err_mat [[buffer(10)]],
    device const float* grad_out [[buffer(11)]],
    device float* grad_self [[buffer(12)]],
    device atomic_uint* max_bits [[buffer(13)]],
    device const uint* max_bits_ro [[buffer(14)]],
    device atomic_uint* lo_hi [[buffer(15)]],
    constant int4& dims [[buffer(16)]],
    constant int4& cfg [[buffer(17)]],
    uint tid_g [[thread_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]]
) {
    // dims = (m_mov, nz, ny, nx), cfg = (k_other, flags, mode, 0)
    // flags: bit0=need_self, bit1=need_other; mode: 0=self+max_abs, 1=q64_other
    int m = int(tid_g);
    int m_mov = dims.x, nz = dims.y, ny = dims.z, nx = dims.w;
    int k_other = cfg.x, flags = cfg.y, mode = cfg.z;
    bool need_self = (flags & 1) != 0;
    bool need_other = (flags & 2) != 0;

    uint mb = (mode == 1) ? max_bits_ro[0] : 0u;
    if (mode == 1 && (!need_other || mb == 0u)) return;

    float m_loc = 0.0f;
    if (m < m_mov) {
        float go = grad_out[m];
        if (go != 0.0f) {
            int a_s = mov_act_idx[m];
            long m3 = long(m) * 3;
            long as3 = long(a_s) * 3;
            float us0 = u_self0[m3 + 0] + d_self[as3 + 0];
            float us1 = u_self0[m3 + 1] + d_self[as3 + 1];
            float us2 = u_self0[m3 + 2] + d_self[as3 + 2];

            float px = x_mov[m3 + 0] + us0;
            float py = x_mov[m3 + 1] + us1;
            float pz = x_mov[m3 + 2] + us2;

            float vvz = px * a_to_vox[0] + py * a_to_vox[3] + pz * a_to_vox[6] + b_to_vox[0];
            float vvy = px * a_to_vox[1] + py * a_to_vox[4] + pz * a_to_vox[7] + b_to_vox[1];
            float vvx = px * a_to_vox[2] + py * a_to_vox[5] + pz * a_to_vox[8] + b_to_vox[2];

            float max_z = float(max(nz - 1, 0));
            float max_y = float(max(ny - 1, 0));
            float max_x = float(max(nx - 1, 0));
            if (vvz >= 0.0f && vvz <= max_z && vvy >= 0.0f && vvy <= max_y && vvx >= 0.0f && vvx <= max_x) {
                int iz0 = clamp(int(floor(vvz)), 0, max(nz - 2, 0));
                int iy0 = clamp(int(floor(vvy)), 0, max(ny - 2, 0));
                int ix0 = clamp(int(floor(vvx)), 0, max(nx - 2, 0));
                int iz1 = min(iz0 + 1, max(nz - 1, 0));
                int iy1 = min(iy0 + 1, max(ny - 1, 0));
                int ix1 = min(ix0 + 1, max(nx - 1, 0));
                float tz = vvz - float(iz0), ty = vvy - float(iy0), tx = vvx - float(ix0);
                float omz = 1.0f - tz, omy = 1.0f - ty, omx = 1.0f - tx;

                long sz = long(ny) * nx;
                long sy = long(nx);
                long b_off = long(mov_batch[m]) * nz * sz;
                long c_idx[8] = {
                    b_off + iz0 * sz + iy0 * sy + ix0,
                    b_off + iz0 * sz + iy0 * sy + ix1,
                    b_off + iz0 * sz + iy1 * sy + ix0,
                    b_off + iz0 * sz + iy1 * sy + ix1,
                    b_off + iz1 * sz + iy0 * sy + ix0,
                    b_off + iz1 * sz + iy0 * sy + ix1,
                    b_off + iz1 * sz + iy1 * sy + ix0,
                    b_off + iz1 * sz + iy1 * sy + ix1
                };
                float w_c[8] = {
                    omz * omy * omx, omz * omy * tx, omz * ty * omx, omz * ty * tx,
                    tz * omy * omx,  tz * omy * tx,  tz * ty * omx,  tz * ty * tx
                };
                float3 val[8];
                int a_o[8];
                for (int c = 0; c < 8; ++c) {
                    long ci = c_idx[c];
                    val[c] = float3(u_other_flat[ci * 3 + 0], u_other_flat[ci * 3 + 1], u_other_flat[ci * 3 + 2]);
                    int ai = (k_other > 0) ? lut_act[ci] : -1;
                    a_o[c] = ai;
                    if (ai >= 0 && ai < k_other) {
                        val[c] += float3(d_other[long(ai) * 3 + 0], d_other[long(ai) * 3 + 1], d_other[long(ai) * 3 + 2]);
                    }
                }
                float3 v00 = omx * val[0] + tx * val[1];
                float3 v01 = omx * val[2] + tx * val[3];
                float3 v10 = omx * val[4] + tx * val[5];
                float3 v11 = omx * val[6] + tx * val[7];
                float3 v0 = omy * v00 + ty * v01;
                float3 v1 = omy * v10 + ty * v11;
                float3 uo = omz * v0 + tz * v1;

                float sx_sum = us0 + uo.x, sy_sum = us1 + uo.y, sz_sum = us2 + uo.z;
                float r0 = sx_sum * err_mat[0] + sy_sum * err_mat[3] + sz_sum * err_mat[6];
                float r1 = sx_sum * err_mat[1] + sy_sum * err_mat[4] + sz_sum * err_mat[7];
                float r2 = sx_sum * err_mat[2] + sy_sum * err_mat[5] + sz_sum * err_mat[8];
                float inv_n = go / sqrt(r0 * r0 + r1 * r1 + r2 * r2 + 1e-12f);
                float gr0 = r0 * inv_n, gr1 = r1 * inv_n, gr2 = r2 * inv_n;

                float3 g_sum = float3(
                    gr0 * err_mat[0] + gr1 * err_mat[1] + gr2 * err_mat[2],
                    gr0 * err_mat[3] + gr1 * err_mat[4] + gr2 * err_mat[5],
                    gr0 * err_mat[6] + gr1 * err_mat[7] + gr2 * err_mat[8]
                );

                if (mode == 0 && need_self) {
                    float3 du_dvz = (nz > 1) ? (v1 - v0) : float3(0.0f);
                    float3 du_dvy = (ny > 1) ? (omz * (v01 - v00) + tz * (v11 - v10)) : float3(0.0f);
                    float3 du_dvx = (nx > 1) ? (omz * (omy * (val[1] - val[0]) + ty * (val[3] - val[2]))
                                              + tz  * (omy * (val[5] - val[4]) + ty * (val[7] - val[6]))) : float3(0.0f);
                    float gvz = dot(du_dvz, g_sum);
                    float gvy = dot(du_dvy, g_sum);
                    float gvx = dot(du_dvx, g_sum);
                    grad_self[as3 + 0] = g_sum.x + gvz * a_to_vox[0] + gvy * a_to_vox[1] + gvx * a_to_vox[2];
                    grad_self[as3 + 1] = g_sum.y + gvz * a_to_vox[3] + gvy * a_to_vox[4] + gvx * a_to_vox[5];
                    grad_self[as3 + 2] = g_sum.z + gvz * a_to_vox[6] + gvy * a_to_vox[7] + gvx * a_to_vox[8];
                }
                if (need_other) {
                    if (mode == 0) {
                        for (int c = 0; c < 8; ++c) {
                            if (a_o[c] >= 0 && a_o[c] < k_other) {
                                float3 gc = g_sum * w_c[c];
                                m_loc = fmax(m_loc, fmax(fabs(gc.x), fmax(fabs(gc.y), fabs(gc.z))));
                            }
                        }
                    } else {
                        float s1_f, s2_f;
                        q64_shifts_from_max_bits(mb, s1_f, s2_f);
                        for (int c = 0; c < 8; ++c) {
                            if (a_o[c] >= 0 && a_o[c] < k_other) {
                                q64_atomic_add_vec3(lo_hi, a_o[c], g_sum * w_c[c], s1_f, s2_f);
                            }
                        }
                    }
                }
            }
        }
    }
    if (mode == 0 && need_other) {
        m_loc = simd_max(m_loc);
        if (simd_lane == 0 && m_loc > 0.0f) {
            atomic_fetch_max_explicit(max_bits, as_type<uint>(m_loc), memory_order_relaxed);
        }
    }
}
"""

_CUDA_DDIFFEO_3D = r"""
struct dd_f3 {
    float x, y, z;
};

__device__ inline dd_f3 make_ddf3(float x, float y, float z) {
    dd_f3 r = {x, y, z};
    return r;
}

__device__ inline dd_f3 ddf3_add(dd_f3 a, dd_f3 b) { return make_ddf3(a.x + b.x, a.y + b.y, a.z + b.z); }
__device__ inline dd_f3 ddf3_sub(dd_f3 a, dd_f3 b) { return make_ddf3(a.x - b.x, a.y - b.y, a.z - b.z); }
__device__ inline dd_f3 ddf3_scale(dd_f3 a, float s) { return make_ddf3(a.x * s, a.y * s, a.z * s); }
__device__ inline float ddf3_dot(dd_f3 a, dd_f3 b) { return a.x * b.x + a.y * b.y + a.z * b.z; }
__device__ inline dd_f3 ddf3_cross(dd_f3 a, dd_f3 b) {
    return make_ddf3(a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x);
}

__device__ inline int dd_clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ inline unsigned int dd_f2u(float f) {
    union { float f; unsigned int u; } b;
    b.f = f;
    return b.u;
}

__device__ inline float dd_u2f(unsigned int u) {
    union { float f; unsigned int u; } b;
    b.u = u;
    return b.f;
}

__device__ inline bool dd_isfinite_f32(float x) {
    return (dd_f2u(x) & 0x7f800000u) != 0x7f800000u;
}

__device__ inline unsigned int dd_atomic_add_u32(unsigned int* p, unsigned int v) {
#ifdef __CUDACC__
    return atomicAdd(p, v);
#else
    return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
#endif
}

__device__ inline void dd_atomic_max_u32(unsigned int* p, unsigned int v) {
#ifdef __CUDACC__
    atomicMax(p, v);
#else
    unsigned int cur = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (cur < v && !__atomic_compare_exchange_n(p, &cur, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
#endif
}

__device__ inline void q64_shifts_cu(unsigned int mb, float& s1_f, float& s2_f) {
    int biased_exp = (int)((mb >> 23) & 0xFFu);
    int exp_m = (biased_exp == 0) ? -125 : (biased_exp - 126);
    int shift = 38 - exp_m;
    int s1 = dd_clamp_i(shift, -120, 120);
    int s2 = dd_clamp_i(shift - s1, -120, 120);
    s1_f = dd_u2f((unsigned int)(s1 + 127) << 23);
    s2_f = dd_u2f((unsigned int)(s2 + 127) << 23);
}

__device__ inline void q64_inv_shifts_cu(unsigned int mb, float& inv_s1_f, float& inv_s2_f) {
    int biased_exp = (int)((mb >> 23) & 0xFFu);
    int exp_m = (biased_exp == 0) ? -125 : (biased_exp - 126);
    int shift = 38 - exp_m;
    int s1 = dd_clamp_i(shift, -120, 120);
    int s2 = dd_clamp_i(shift - s1, -120, 120);
    inv_s1_f = dd_u2f((unsigned int)(-s1 + 127) << 23);
    inv_s2_f = dd_u2f((unsigned int)(-s2 + 127) << 23);
}

__device__ inline void q64_atomic_add_scalar_cu(unsigned int* lo_hi, long long scalar_idx, float val, float s1_f, float s2_f) {
    if (val == 0.0f || !dd_isfinite_f32(val)) return;
    long long q = (long long)rintf((val * s1_f) * s2_f);
    unsigned long long uq = (unsigned long long)q;
    if (uq == 0ull) return;
    unsigned int lo_p = (unsigned int)(uq & 0xFFFFFFFFull);
    unsigned int hi_p = (unsigned int)(uq >> 32);
    long long base = scalar_idx * 2LL;
    unsigned int old_lo = dd_atomic_add_u32(lo_hi + base, lo_p);
    unsigned int carry = ((old_lo + lo_p) < old_lo) ? 1u : 0u;
    unsigned int hi_add = hi_p + carry;
    if (hi_add != 0u) {
        dd_atomic_add_u32(lo_hi + base + 1LL, hi_add);
    }
}

__device__ inline void q64_atomic_add_vec3_cu(unsigned int* lo_hi, int row_idx, dd_f3 v, float s1_f, float s2_f) {
    long long base_s = (long long)row_idx * 3LL;
    q64_atomic_add_scalar_cu(lo_hi, base_s + 0LL, v.x, s1_f, s2_f);
    q64_atomic_add_scalar_cu(lo_hi, base_s + 1LL, v.y, s1_f, s2_f);
    q64_atomic_add_scalar_cu(lo_hi, base_s + 2LL, v.z, s1_f, s2_f);
}

extern "C" __global__ void q64_scatter_max_abs_f32(
    const float* __restrict__ src,
    const int* __restrict__ idx,
    unsigned int* __restrict__ max_bits,
    int n_items,
    int k_rows,
    int c_dim
) {
    float m_loc = 0.0f;
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_items; i += gridDim.x * blockDim.x) {
        int r = idx[i];
        if (r >= 0 && r < k_rows) {
            long long p = (long long)i * c_dim;
            for (int c = 0; c < c_dim; ++c) {
                float v = fabsf(src[p + c]);
                if (dd_isfinite_f32(v)) m_loc = fmaxf(m_loc, v);
            }
        }
    }
#ifdef __CUDACC__
    for (int offset = 16; offset > 0; offset >>= 1) {
        m_loc = fmaxf(m_loc, __shfl_down_sync(0xffffffffu, m_loc, offset));
    }
    if ((threadIdx.x & 31) == 0 && m_loc > 0.0f) {
        dd_atomic_max_u32(max_bits, dd_f2u(m_loc));
    }
#else
    if (m_loc > 0.0f) dd_atomic_max_u32(max_bits, dd_f2u(m_loc));
#endif
}

extern "C" __global__ void q64_scatter_accum_f32(
    const float* __restrict__ src,
    const int* __restrict__ idx,
    const unsigned int* __restrict__ max_bits,
    unsigned int* __restrict__ lo_hi,
    int n_items,
    int k_rows,
    int c_dim
) {
    unsigned int mb = max_bits[0];
    if (mb == 0u) return;
    float s1_f, s2_f;
    q64_shifts_cu(mb, s1_f, s2_f);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_items; i += gridDim.x * blockDim.x) {
        int r = idx[i];
        if (r < 0 || r >= k_rows) continue;
        long long p_in = (long long)i * c_dim;
        long long p_out = (long long)r * c_dim;
        for (int c = 0; c < c_dim; ++c) {
            q64_atomic_add_scalar_cu(lo_hi, p_out + c, src[p_in + c], s1_f, s2_f);
        }
    }
}

extern "C" __global__ void q64_finalize_f32(
    const unsigned int* __restrict__ lo_hi,
    const unsigned int* __restrict__ max_bits,
    float* __restrict__ dst,
    int n_scalars,
    int add_into
) {
    unsigned int mb = max_bits[0];
    if (mb == 0u) {
        if (add_into == 0) {
            for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_scalars; i += gridDim.x * blockDim.x) {
                dst[i] = 0.0f;
            }
        }
        return;
    }
    float inv_s1, inv_s2;
    q64_inv_shifts_cu(mb, inv_s1, inv_s2);
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_scalars; i += gridDim.x * blockDim.x) {
        unsigned long long lo = (unsigned long long)lo_hi[(long long)i * 2LL + 0LL];
        unsigned long long hi = (unsigned long long)lo_hi[(long long)i * 2LL + 1LL];
        long long q_sum = (long long)((hi << 32) | lo);
        float val = ((float)q_sum * inv_s1) * inv_s2;
        if (add_into != 0) dst[i] += val;
        else dst[i] = val;
    }
}

__device__ inline dd_f3 dd_load_act_cu(const float* d_fd, int idx) {
    if (idx < 0) return make_ddf3(0.0f, 0.0f, 0.0f);
    long long p = (long long)idx * 3LL;
    return make_ddf3(d_fd[p + 0], d_fd[p + 1], d_fd[p + 2]);
}

__device__ inline float dd_det3_cu(dd_f3 r0, dd_f3 r1, dd_f3 r2, float s_d) {
    return s_d * ddf3_dot(r0, ddf3_cross(r1, r2));
}

extern "C" __global__ void dd_sparse_row_fwd_3d(
    const float* __restrict__ d_fd,
    const int* __restrict__ idx13,
    const float* __restrict__ m2,
    const float* __restrict__ m4,
    const float* __restrict__ mp,
    const float* __restrict__ mm,
    const float* __restrict__ scales9,
    float* __restrict__ det2_out,
    float* __restrict__ det4_out,
    float* __restrict__ detp_out,
    float* __restrict__ detm_out,
    float* __restrict__ sm_blocks,
    int k_sten,
    int flags,
    double inv12_0_d,
    double inv12_1_d,
    double inv12_2_d,
    double s_d_d
) {
#ifdef __CUDACC__
    __shared__ float smem[8];
#else
    __shared__ float smem[256];
#endif
    int blk = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    int n_blocks = (k_sten + 255) / 256;
    if (blk >= n_blocks || bdim > 256) return;

    bool inc4 = (flags & 1) != 0;
    bool inc_cell = (flags & 2) != 0;
    float inv12[3] = {(float)inv12_0_d, (float)inv12_1_d, (float)inv12_2_d};
    float s_d = (float)s_d_d;
    int start = blk * 256;
    int end = start + 256 < k_sten ? start + 256 : k_sten;
    float sm_loc = 0.0f;

    for (int s = start + tid; s < end; s += bdim) {
        const int* idp = idx13 + (long long)s * 13LL;
        const float* scp = scales9 + (long long)s * 9LL;
        const float* m2p = m2 + (long long)s * 9LL;
        const float* m4p = m4 + (long long)s * 9LL;
        const float* mpp = mp + (long long)s * 9LL;
        const float* mmp = mm + (long long)s * 9LL;

        dd_f3 dc = dd_load_act_cu(d_fd, idp[12]);
        dd_f3 r2[3], r4[3], rp[3], rm[3];
        for (int ax = 0; ax < 3; ++ax) {
            dd_f3 hi1 = dd_load_act_cu(d_fd, idp[ax]);
            dd_f3 lo1 = dd_load_act_cu(d_fd, idp[3 + ax]);
            dd_f3 fd = ddf3_sub(hi1, dc);
            dd_f3 bd = ddf3_sub(dc, lo1);
            dd_f3 lap = ddf3_sub(fd, bd);
            sm_loc += ddf3_dot(fd, fd) + ddf3_dot(bd, bd) + 0.5f * ddf3_dot(lap, lap);

            dd_f3 b2 = make_ddf3(m2p[ax * 3 + 0], m2p[ax * 3 + 1], m2p[ax * 3 + 2]);
            r2[ax] = ddf3_add(b2, ddf3_scale(ddf3_sub(hi1, lo1), scp[ax]));
            if (inc4) {
                dd_f3 hi2 = dd_load_act_cu(d_fd, idp[6 + ax]);
                dd_f3 lo2 = dd_load_act_cu(d_fd, idp[9 + ax]);
                dd_f3 b4 = make_ddf3(m4p[ax * 3 + 0], m4p[ax * 3 + 1], m4p[ax * 3 + 2]);
                dd_f3 st4 = ddf3_add(ddf3_sub(lo2, hi2), ddf3_scale(ddf3_sub(hi1, lo1), 8.0f));
                r4[ax] = ddf3_add(b4, ddf3_scale(st4, inv12[ax]));
            }
            if (inc_cell) {
                dd_f3 bp = make_ddf3(mpp[ax * 3 + 0], mpp[ax * 3 + 1], mpp[ax * 3 + 2]);
                dd_f3 bm = make_ddf3(mmp[ax * 3 + 0], mmp[ax * 3 + 1], mmp[ax * 3 + 2]);
                rp[ax] = ddf3_add(bp, ddf3_scale(fd, scp[3 + ax]));
                rm[ax] = ddf3_add(bm, ddf3_scale(bd, scp[6 + ax]));
            }
        }
        float d2 = dd_det3_cu(r2[0], r2[1], r2[2], s_d);
        det2_out[s] = d2;
        det4_out[s] = inc4 ? dd_det3_cu(r4[0], r4[1], r4[2], s_d) : d2;
        if (inc_cell) {
            detp_out[s] = dd_det3_cu(rp[0], rp[1], rp[2], s_d);
            detm_out[s] = dd_det3_cu(rm[0], rm[1], rm[2], s_d);
        }
    }

#ifdef __CUDACC__
    int lane = tid & 31;
    int wid = tid >> 5;
    int n_warps = (bdim + 31) >> 5;
    for (int offset = 16; offset > 0; offset >>= 1) {
        sm_loc += __shfl_down_sync(0xffffffffu, sm_loc, offset);
    }
    if (lane == 0 && wid < 8) smem[wid] = sm_loc;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        for (int w = 0; w < n_warps; ++w) tot += smem[w];
        sm_blocks[blk] = tot;
    }
    __syncthreads();
#else
    smem[tid] = sm_loc;
    __syncthreads();
    for (int stride = bdim >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    if (tid == 0) sm_blocks[blk] = smem[0];
    __syncthreads();
#endif
}

extern "C" __global__ void dd_sparse_row_bwd_q64_3d(
    const float* __restrict__ d_fd,
    const int* __restrict__ idx13,
    const float* __restrict__ m2,
    const float* __restrict__ m4,
    const float* __restrict__ mp,
    const float* __restrict__ mm,
    const float* __restrict__ scales9,
    const float* __restrict__ g_det2,
    const float* __restrict__ g_det4,
    const float* __restrict__ g_detp,
    const float* __restrict__ g_detm,
    const float* __restrict__ g_sm_ptr,
    unsigned int* __restrict__ max_bits,
    const unsigned int* __restrict__ max_bits_ro,
    unsigned int* __restrict__ lo_hi,
    int k_sten,
    int flags,
    int mode,
    double inv12_0_d,
    double inv12_1_d,
    double inv12_2_d,
    double s_d_d
) {
    bool inc4 = (flags & 1) != 0;
    bool inc_cell = (flags & 2) != 0;
    unsigned int mb = (mode == 1) ? max_bits_ro[0] : 0u;
    if (mode == 1 && mb == 0u) return;

    float inv12[3] = {(float)inv12_0_d, (float)inv12_1_d, (float)inv12_2_d};
    float s_d = (float)s_d_d;
    float gsm = g_sm_ptr[0];
    float s1_f = 1.0f, s2_f = 1.0f;
    if (mode == 1) q64_shifts_cu(mb, s1_f, s2_f);

    float m_loc = 0.0f;
    for (int s = blockIdx.x * blockDim.x + threadIdx.x; s < k_sten; s += gridDim.x * blockDim.x) {
        const int* idp = idx13 + (long long)s * 13LL;
        const float* scp = scales9 + (long long)s * 9LL;
        const float* m2p = m2 + (long long)s * 9LL;
        const float* m4p = m4 + (long long)s * 9LL;
        const float* mpp = mp + (long long)s * 9LL;
        const float* mmp = mm + (long long)s * 9LL;

        dd_f3 dc = dd_load_act_cu(d_fd, idp[12]);
        dd_f3 r2[3], r4[3], rp[3], rm[3], g_sm_hi[3], g_sm_lo[3];
        for (int ax = 0; ax < 3; ++ax) {
            dd_f3 hi1 = dd_load_act_cu(d_fd, idp[ax]);
            dd_f3 lo1 = dd_load_act_cu(d_fd, idp[3 + ax]);
            dd_f3 fd = ddf3_sub(hi1, dc);
            dd_f3 bd = ddf3_sub(dc, lo1);
            dd_f3 lap = ddf3_sub(fd, bd);
            g_sm_hi[ax] = ddf3_scale(ddf3_add(ddf3_scale(fd, 2.0f), lap), gsm);
            g_sm_lo[ax] = ddf3_scale(ddf3_add(ddf3_scale(bd, -2.0f), lap), gsm);

            dd_f3 b2 = make_ddf3(m2p[ax * 3 + 0], m2p[ax * 3 + 1], m2p[ax * 3 + 2]);
            r2[ax] = ddf3_add(b2, ddf3_scale(ddf3_sub(hi1, lo1), scp[ax]));
            if (inc4) {
                dd_f3 hi2 = dd_load_act_cu(d_fd, idp[6 + ax]);
                dd_f3 lo2 = dd_load_act_cu(d_fd, idp[9 + ax]);
                dd_f3 b4 = make_ddf3(m4p[ax * 3 + 0], m4p[ax * 3 + 1], m4p[ax * 3 + 2]);
                dd_f3 st4 = ddf3_add(ddf3_sub(lo2, hi2), ddf3_scale(ddf3_sub(hi1, lo1), 8.0f));
                r4[ax] = ddf3_add(b4, ddf3_scale(st4, inv12[ax]));
            }
            if (inc_cell) {
                dd_f3 bp = make_ddf3(mpp[ax * 3 + 0], mpp[ax * 3 + 1], mpp[ax * 3 + 2]);
                dd_f3 bm = make_ddf3(mmp[ax * 3 + 0], mmp[ax * 3 + 1], mmp[ax * 3 + 2]);
                rp[ax] = ddf3_add(bp, ddf3_scale(fd, scp[3 + ax]));
                rm[ax] = ddf3_add(bm, ddf3_scale(bd, scp[6 + ax]));
            }
        }

        float gd2 = (g_det2[s] + (inc4 ? 0.0f : g_det4[s])) * s_d;
        dd_f3 c2[3] = {ddf3_scale(ddf3_cross(r2[1], r2[2]), gd2), ddf3_scale(ddf3_cross(r2[2], r2[0]), gd2), ddf3_scale(ddf3_cross(r2[0], r2[1]), gd2)};
        dd_f3 c4[3] = {make_ddf3(0, 0, 0), make_ddf3(0, 0, 0), make_ddf3(0, 0, 0)};
        if (inc4) {
            float gd4 = g_det4[s] * s_d;
            c4[0] = ddf3_scale(ddf3_cross(r4[1], r4[2]), gd4);
            c4[1] = ddf3_scale(ddf3_cross(r4[2], r4[0]), gd4);
            c4[2] = ddf3_scale(ddf3_cross(r4[0], r4[1]), gd4);
        }
        dd_f3 cp[3] = {make_ddf3(0, 0, 0), make_ddf3(0, 0, 0), make_ddf3(0, 0, 0)};
        dd_f3 cm[3] = {make_ddf3(0, 0, 0), make_ddf3(0, 0, 0), make_ddf3(0, 0, 0)};
        if (inc_cell) {
            float gdp = g_detp[s] * s_d;
            float gdm = g_detm[s] * s_d;
            cp[0] = ddf3_scale(ddf3_cross(rp[1], rp[2]), gdp);
            cp[1] = ddf3_scale(ddf3_cross(rp[2], rp[0]), gdp);
            cp[2] = ddf3_scale(ddf3_cross(rp[0], rp[1]), gdp);
            cm[0] = ddf3_scale(ddf3_cross(rm[1], rm[2]), gdm);
            cm[1] = ddf3_scale(ddf3_cross(rm[2], rm[0]), gdm);
            cm[2] = ddf3_scale(ddf3_cross(rm[0], rm[1]), gdm);
        }

        dd_f3 g_hi1[3], g_lo1[3], g_hi2[3], g_lo2[3];
        dd_f3 g_dc = make_ddf3(0, 0, 0);
        for (int ax = 0; ax < 3; ++ax) {
            dd_f3 u2 = ddf3_scale(c2[ax], scp[ax]);
            dd_f3 gh = ddf3_add(g_sm_hi[ax], u2);
            dd_f3 gl = ddf3_sub(g_sm_lo[ax], u2);
            g_dc = ddf3_sub(g_dc, ddf3_add(g_sm_hi[ax], g_sm_lo[ax]));
            if (inc4) {
                dd_f3 u4 = ddf3_scale(c4[ax], inv12[ax]);
                gh = ddf3_add(gh, ddf3_scale(u4, 8.0f));
                gl = ddf3_sub(gl, ddf3_scale(u4, 8.0f));
                g_hi2[ax] = ddf3_scale(u4, -1.0f);
                g_lo2[ax] = u4;
            }
            if (inc_cell) {
                dd_f3 up = ddf3_scale(cp[ax], scp[3 + ax]);
                dd_f3 um = ddf3_scale(cm[ax], scp[6 + ax]);
                gh = ddf3_add(gh, up);
                gl = ddf3_sub(gl, um);
                g_dc = ddf3_add(g_dc, ddf3_sub(um, up));
            }
            g_hi1[ax] = gh;
            g_lo1[ax] = gl;
        }

        if (mode == 0) {
            for (int ax = 0; ax < 3; ++ax) {
                if (idp[ax] >= 0) m_loc = fmaxf(m_loc, fmaxf(fabsf(g_hi1[ax].x), fmaxf(fabsf(g_hi1[ax].y), fabsf(g_hi1[ax].z))));
                if (idp[3 + ax] >= 0) m_loc = fmaxf(m_loc, fmaxf(fabsf(g_lo1[ax].x), fmaxf(fabsf(g_lo1[ax].y), fabsf(g_lo1[ax].z))));
                if (inc4) {
                    if (idp[6 + ax] >= 0) m_loc = fmaxf(m_loc, fmaxf(fabsf(g_hi2[ax].x), fmaxf(fabsf(g_hi2[ax].y), fabsf(g_hi2[ax].z))));
                    if (idp[9 + ax] >= 0) m_loc = fmaxf(m_loc, fmaxf(fabsf(g_lo2[ax].x), fmaxf(fabsf(g_lo2[ax].y), fabsf(g_lo2[ax].z))));
                }
            }
            if (idp[12] >= 0) m_loc = fmaxf(m_loc, fmaxf(fabsf(g_dc.x), fmaxf(fabsf(g_dc.y), fabsf(g_dc.z))));
        } else {
            for (int ax = 0; ax < 3; ++ax) {
                if (idp[ax] >= 0) q64_atomic_add_vec3_cu(lo_hi, idp[ax], g_hi1[ax], s1_f, s2_f);
                if (idp[3 + ax] >= 0) q64_atomic_add_vec3_cu(lo_hi, idp[3 + ax], g_lo1[ax], s1_f, s2_f);
                if (inc4) {
                    if (idp[6 + ax] >= 0) q64_atomic_add_vec3_cu(lo_hi, idp[6 + ax], g_hi2[ax], s1_f, s2_f);
                    if (idp[9 + ax] >= 0) q64_atomic_add_vec3_cu(lo_hi, idp[9 + ax], g_lo2[ax], s1_f, s2_f);
                }
            }
            if (idp[12] >= 0) q64_atomic_add_vec3_cu(lo_hi, idp[12], g_dc, s1_f, s2_f);
        }
    }
    if (mode == 0) {
#ifdef __CUDACC__
        for (int offset = 16; offset > 0; offset >>= 1) {
            m_loc = fmaxf(m_loc, __shfl_down_sync(0xffffffffu, m_loc, offset));
        }
        if ((threadIdx.x & 31) == 0 && m_loc > 0.0f) dd_atomic_max_u32(max_bits, dd_f2u(m_loc));
#else
        if (m_loc > 0.0f) dd_atomic_max_u32(max_bits, dd_f2u(m_loc));
#endif
    }
}

extern "C" __global__ void dd_chord_mov_fwd_3d(
    const float* __restrict__ u_self0,
    const float* __restrict__ d_self,
    const int* __restrict__ mov_act_idx,
    const float* __restrict__ x_mov,
    const float* __restrict__ u_other_flat,
    const int* __restrict__ lut_act,
    const float* __restrict__ d_other,
    const int* __restrict__ mov_batch,
    const float* __restrict__ a_to_vox,
    const float* __restrict__ b_to_vox,
    const float* __restrict__ err_mat,
    float* __restrict__ out_norm,
    int m_mov,
    int nz,
    int ny,
    int nx,
    int k_other
) {
    float max_z = (float)(nz - 1 > 0 ? nz - 1 : 0);
    float max_y = (float)(ny - 1 > 0 ? ny - 1 : 0);
    float max_x = (float)(nx - 1 > 0 ? nx - 1 : 0);
    long long sz = (long long)ny * nx;
    long long sy = (long long)nx;

    for (int m = blockIdx.x * blockDim.x + threadIdx.x; m < m_mov; m += gridDim.x * blockDim.x) {
        int a_s = mov_act_idx[m];
        long long m3 = (long long)m * 3LL;
        long long as3 = (long long)a_s * 3LL;
        float us0 = u_self0[m3 + 0] + d_self[as3 + 0];
        float us1 = u_self0[m3 + 1] + d_self[as3 + 1];
        float us2 = u_self0[m3 + 2] + d_self[as3 + 2];

        float px = x_mov[m3 + 0] + us0;
        float py = x_mov[m3 + 1] + us1;
        float pz = x_mov[m3 + 2] + us2;

        float vvz = px * a_to_vox[0] + py * a_to_vox[3] + pz * a_to_vox[6] + b_to_vox[0];
        float vvy = px * a_to_vox[1] + py * a_to_vox[4] + pz * a_to_vox[7] + b_to_vox[1];
        float vvx = px * a_to_vox[2] + py * a_to_vox[5] + pz * a_to_vox[8] + b_to_vox[2];

        if (vvz < 0.0f || vvz > max_z || vvy < 0.0f || vvy > max_y || vvx < 0.0f || vvx > max_x) {
            out_norm[m] = 0.0f;
            continue;
        }
        int iz0 = dd_clamp_i((int)floorf(vvz), 0, nz - 2 > 0 ? nz - 2 : 0);
        int iy0 = dd_clamp_i((int)floorf(vvy), 0, ny - 2 > 0 ? ny - 2 : 0);
        int ix0 = dd_clamp_i((int)floorf(vvx), 0, nx - 2 > 0 ? nx - 2 : 0);
        int iz1 = iz0 + 1 < (nz - 1 > 0 ? nz - 1 : 0) ? iz0 + 1 : (nz - 1 > 0 ? nz - 1 : 0);
        int iy1 = iy0 + 1 < (ny - 1 > 0 ? ny - 1 : 0) ? iy0 + 1 : (ny - 1 > 0 ? ny - 1 : 0);
        int ix1 = ix0 + 1 < (nx - 1 > 0 ? nx - 1 : 0) ? ix0 + 1 : (nx - 1 > 0 ? nx - 1 : 0);
        float tz = vvz - (float)iz0, ty = vvy - (float)iy0, tx = vvx - (float)ix0;
        float omz = 1.0f - tz, omy = 1.0f - ty, omx = 1.0f - tx;

        long long b_off = (long long)mov_batch[m] * nz * sz;
        long long c_idx[8] = {
            b_off + iz0 * sz + iy0 * sy + ix0,
            b_off + iz0 * sz + iy0 * sy + ix1,
            b_off + iz0 * sz + iy1 * sy + ix0,
            b_off + iz0 * sz + iy1 * sy + ix1,
            b_off + iz1 * sz + iy0 * sy + ix0,
            b_off + iz1 * sz + iy0 * sy + ix1,
            b_off + iz1 * sz + iy1 * sy + ix0,
            b_off + iz1 * sz + iy1 * sy + ix1
        };
        float w_c[8] = {
            omz * omy * omx, omz * omy * tx, omz * ty * omx, omz * ty * tx,
            tz * omy * omx,  tz * omy * tx,  tz * ty * omx,  tz * ty * tx
        };
        dd_f3 uo = make_ddf3(0, 0, 0);
        for (int c = 0; c < 8; ++c) {
            long long ci = c_idx[c];
            dd_f3 val = make_ddf3(u_other_flat[ci * 3LL + 0], u_other_flat[ci * 3LL + 1], u_other_flat[ci * 3LL + 2]);
            if (k_other > 0) {
                int ai = lut_act[ci];
                if (ai >= 0 && ai < k_other) {
                    val = ddf3_add(val, make_ddf3(d_other[(long long)ai * 3LL + 0], d_other[(long long)ai * 3LL + 1], d_other[(long long)ai * 3LL + 2]));
                }
            }
            uo = ddf3_add(uo, ddf3_scale(val, w_c[c]));
        }
        float sx_sum = us0 + uo.x, sy_sum = us1 + uo.y, sz_sum = us2 + uo.z;
        float r0 = sx_sum * err_mat[0] + sy_sum * err_mat[3] + sz_sum * err_mat[6];
        float r1 = sx_sum * err_mat[1] + sy_sum * err_mat[4] + sz_sum * err_mat[7];
        float r2 = sx_sum * err_mat[2] + sy_sum * err_mat[5] + sz_sum * err_mat[8];
        out_norm[m] = sqrtf(r0 * r0 + r1 * r1 + r2 * r2 + 1e-12f) - 1e-6f;
    }
}

extern "C" __global__ void dd_chord_mov_bwd_q64_3d(
    const float* __restrict__ u_self0,
    const float* __restrict__ d_self,
    const int* __restrict__ mov_act_idx,
    const float* __restrict__ x_mov,
    const float* __restrict__ u_other_flat,
    const int* __restrict__ lut_act,
    const float* __restrict__ d_other,
    const int* __restrict__ mov_batch,
    const float* __restrict__ a_to_vox,
    const float* __restrict__ b_to_vox,
    const float* __restrict__ err_mat,
    const float* __restrict__ grad_out,
    float* __restrict__ grad_self,
    unsigned int* __restrict__ max_bits,
    const unsigned int* __restrict__ max_bits_ro,
    unsigned int* __restrict__ lo_hi,
    int m_mov,
    int nz,
    int ny,
    int nx,
    int k_other,
    int flags,
    int mode
) {
    bool need_self = (flags & 1) != 0;
    bool need_other = (flags & 2) != 0;
    unsigned int mb = (mode == 1) ? max_bits_ro[0] : 0u;
    if (mode == 1 && (!need_other || mb == 0u)) return;

    float s1_f = 1.0f, s2_f = 1.0f;
    if (mode == 1) q64_shifts_cu(mb, s1_f, s2_f);

    float max_z = (float)(nz - 1 > 0 ? nz - 1 : 0);
    float max_y = (float)(ny - 1 > 0 ? ny - 1 : 0);
    float max_x = (float)(nx - 1 > 0 ? nx - 1 : 0);
    long long sz = (long long)ny * nx;
    long long sy = (long long)nx;
    float m_loc = 0.0f;

    for (int m = blockIdx.x * blockDim.x + threadIdx.x; m < m_mov; m += gridDim.x * blockDim.x) {
        float go = grad_out[m];
        if (go == 0.0f) continue;
        int a_s = mov_act_idx[m];
        long long m3 = (long long)m * 3LL;
        long long as3 = (long long)a_s * 3LL;
        float us0 = u_self0[m3 + 0] + d_self[as3 + 0];
        float us1 = u_self0[m3 + 1] + d_self[as3 + 1];
        float us2 = u_self0[m3 + 2] + d_self[as3 + 2];

        float px = x_mov[m3 + 0] + us0;
        float py = x_mov[m3 + 1] + us1;
        float pz = x_mov[m3 + 2] + us2;

        float vvz = px * a_to_vox[0] + py * a_to_vox[3] + pz * a_to_vox[6] + b_to_vox[0];
        float vvy = px * a_to_vox[1] + py * a_to_vox[4] + pz * a_to_vox[7] + b_to_vox[1];
        float vvx = px * a_to_vox[2] + py * a_to_vox[5] + pz * a_to_vox[8] + b_to_vox[2];

        if (vvz < 0.0f || vvz > max_z || vvy < 0.0f || vvy > max_y || vvx < 0.0f || vvx > max_x) continue;

        int iz0 = dd_clamp_i((int)floorf(vvz), 0, nz - 2 > 0 ? nz - 2 : 0);
        int iy0 = dd_clamp_i((int)floorf(vvy), 0, ny - 2 > 0 ? ny - 2 : 0);
        int ix0 = dd_clamp_i((int)floorf(vvx), 0, nx - 2 > 0 ? nx - 2 : 0);
        int iz1 = iz0 + 1 < (nz - 1 > 0 ? nz - 1 : 0) ? iz0 + 1 : (nz - 1 > 0 ? nz - 1 : 0);
        int iy1 = iy0 + 1 < (ny - 1 > 0 ? ny - 1 : 0) ? iy0 + 1 : (ny - 1 > 0 ? ny - 1 : 0);
        int ix1 = ix0 + 1 < (nx - 1 > 0 ? nx - 1 : 0) ? ix0 + 1 : (nx - 1 > 0 ? nx - 1 : 0);
        float tz = vvz - (float)iz0, ty = vvy - (float)iy0, tx = vvx - (float)ix0;
        float omz = 1.0f - tz, omy = 1.0f - ty, omx = 1.0f - tx;

        long long b_off = (long long)mov_batch[m] * nz * sz;
        long long c_idx[8] = {
            b_off + iz0 * sz + iy0 * sy + ix0,
            b_off + iz0 * sz + iy0 * sy + ix1,
            b_off + iz0 * sz + iy1 * sy + ix0,
            b_off + iz0 * sz + iy1 * sy + ix1,
            b_off + iz1 * sz + iy0 * sy + ix0,
            b_off + iz1 * sz + iy0 * sy + ix1,
            b_off + iz1 * sz + iy1 * sy + ix0,
            b_off + iz1 * sz + iy1 * sy + ix1
        };
        float w_c[8] = {
            omz * omy * omx, omz * omy * tx, omz * ty * omx, omz * ty * tx,
            tz * omy * omx,  tz * omy * tx,  tz * ty * omx,  tz * ty * tx
        };
        dd_f3 val[8];
        int a_o[8];
        for (int c = 0; c < 8; ++c) {
            long long ci = c_idx[c];
            val[c] = make_ddf3(u_other_flat[ci * 3LL + 0], u_other_flat[ci * 3LL + 1], u_other_flat[ci * 3LL + 2]);
            int ai = (k_other > 0) ? lut_act[ci] : -1;
            a_o[c] = ai;
            if (ai >= 0 && ai < k_other) {
                val[c] = ddf3_add(val[c], make_ddf3(d_other[(long long)ai * 3LL + 0], d_other[(long long)ai * 3LL + 1], d_other[(long long)ai * 3LL + 2]));
            }
        }
        dd_f3 v00 = ddf3_add(ddf3_scale(val[0], omx), ddf3_scale(val[1], tx));
        dd_f3 v01 = ddf3_add(ddf3_scale(val[2], omx), ddf3_scale(val[3], tx));
        dd_f3 v10 = ddf3_add(ddf3_scale(val[4], omx), ddf3_scale(val[5], tx));
        dd_f3 v11 = ddf3_add(ddf3_scale(val[6], omx), ddf3_scale(val[7], tx));
        dd_f3 v0 = ddf3_add(ddf3_scale(v00, omy), ddf3_scale(v01, ty));
        dd_f3 v1 = ddf3_add(ddf3_scale(v10, omy), ddf3_scale(v11, ty));
        dd_f3 uo = ddf3_add(ddf3_scale(v0, omz), ddf3_scale(v1, tz));

        float sx_sum = us0 + uo.x, sy_sum = us1 + uo.y, sz_sum = us2 + uo.z;
        float r0 = sx_sum * err_mat[0] + sy_sum * err_mat[3] + sz_sum * err_mat[6];
        float r1 = sx_sum * err_mat[1] + sy_sum * err_mat[4] + sz_sum * err_mat[7];
        float r2 = sx_sum * err_mat[2] + sy_sum * err_mat[5] + sz_sum * err_mat[8];
        float inv_n = go / sqrtf(r0 * r0 + r1 * r1 + r2 * r2 + 1e-12f);
        float gr0 = r0 * inv_n, gr1 = r1 * inv_n, gr2 = r2 * inv_n;

        dd_f3 g_sum = make_ddf3(
            gr0 * err_mat[0] + gr1 * err_mat[1] + gr2 * err_mat[2],
            gr0 * err_mat[3] + gr1 * err_mat[4] + gr2 * err_mat[5],
            gr0 * err_mat[6] + gr1 * err_mat[7] + gr2 * err_mat[8]
        );

        if (mode == 0 && need_self) {
            dd_f3 du_dvz = (nz > 1) ? ddf3_sub(v1, v0) : make_ddf3(0, 0, 0);
            dd_f3 du_dvy = (ny > 1) ? ddf3_add(ddf3_scale(ddf3_sub(v01, v00), omz), ddf3_scale(ddf3_sub(v11, v10), tz)) : make_ddf3(0, 0, 0);
            dd_f3 dx0 = ddf3_add(ddf3_scale(ddf3_sub(val[1], val[0]), omy), ddf3_scale(ddf3_sub(val[3], val[2]), ty));
            dd_f3 dx1 = ddf3_add(ddf3_scale(ddf3_sub(val[5], val[4]), omy), ddf3_scale(ddf3_sub(val[7], val[6]), ty));
            dd_f3 du_dvx = (nx > 1) ? ddf3_add(ddf3_scale(dx0, omz), ddf3_scale(dx1, tz)) : make_ddf3(0, 0, 0);
            float gvz = ddf3_dot(du_dvz, g_sum);
            float gvy = ddf3_dot(du_dvy, g_sum);
            float gvx = ddf3_dot(du_dvx, g_sum);
            grad_self[as3 + 0] = g_sum.x + gvz * a_to_vox[0] + gvy * a_to_vox[1] + gvx * a_to_vox[2];
            grad_self[as3 + 1] = g_sum.y + gvz * a_to_vox[3] + gvy * a_to_vox[4] + gvx * a_to_vox[5];
            grad_self[as3 + 2] = g_sum.z + gvz * a_to_vox[6] + gvy * a_to_vox[7] + gvx * a_to_vox[8];
        }
        if (need_other) {
            if (mode == 0) {
                for (int c = 0; c < 8; ++c) {
                    if (a_o[c] >= 0 && a_o[c] < k_other) {
                        dd_f3 gc = ddf3_scale(g_sum, w_c[c]);
                        m_loc = fmaxf(m_loc, fmaxf(fabsf(gc.x), fmaxf(fabsf(gc.y), fabsf(gc.z))));
                    }
                }
            } else {
                for (int c = 0; c < 8; ++c) {
                    if (a_o[c] >= 0 && a_o[c] < k_other) {
                        q64_atomic_add_vec3_cu(lo_hi, a_o[c], ddf3_scale(g_sum, w_c[c]), s1_f, s2_f);
                    }
                }
            }
        }
    }
    if (mode == 0 && need_other) {
#ifdef __CUDACC__
        for (int offset = 16; offset > 0; offset >>= 1) {
            m_loc = fmaxf(m_loc, __shfl_down_sync(0xffffffffu, m_loc, offset));
        }
        if ((threadIdx.x & 31) == 0 && m_loc > 0.0f) dd_atomic_max_u32(max_bits, dd_f2u(m_loc));
#else
        if (m_loc > 0.0f) dd_atomic_max_u32(max_bits, dd_f2u(m_loc));
#endif
    }
}
"""


def fused_deterministic_scatter_add_f32(
    dst_2d: torch.Tensor,
    idx_1d: torch.Tensor,
    src_2d: torch.Tensor,
    *,
    add_into_dst: bool = True,
) -> bool:
    """Bitwise-deterministic GPU ``dst_2d.index_add_(0, idx_1d, src_2d)`` via exact IEEE-754 power-of-two
    ``q64`` carry-save integer atomics (`0` ``torch.argsort``, `0` host syncs, MPS & CUDA NVRTC)."""
    if (
        dst_2d.ndim != 2
        or src_2d.ndim != 2
        or idx_1d.ndim != 1
        or dst_2d.dtype != torch.float32
        or src_2d.dtype != torch.float32
        or dst_2d.shape[1] != src_2d.shape[1]
        or src_2d.shape[0] != idx_1d.shape[0]
        or not dst_2d.is_contiguous()
    ):
        return False
    dev = dst_2d.device
    use_mps = has_mps_shader_backend(dev)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(dev)
    if not (use_mps or use_cuda):
        return False

    k_rows, c_dim = int(dst_2d.shape[0]), int(dst_2d.shape[1])
    n_items = int(idx_1d.shape[0])
    if k_rows == 0 or c_dim == 0:
        return True
    if n_items == 0:
        if not add_into_dst:
            dst_2d.zero_()
        return True

    fn_m = fn_a = fn_f = None
    lib = None
    if use_mps:
        lib = _get_msl_lib("ddiffeo_3d", _MSL_DDIFFEO_3D)
        if lib is None:
            return False
    if use_cuda:
        fn_m = _get_cuda_kernel("ddiffeo_3d", _CUDA_DDIFFEO_3D, "q64_scatter_max_abs_f32", dev)
        fn_a = _get_cuda_kernel("ddiffeo_3d", _CUDA_DDIFFEO_3D, "q64_scatter_accum_f32", dev) if fn_m is not None else None
        fn_f = _get_cuda_kernel("ddiffeo_3d", _CUDA_DDIFFEO_3D, "q64_finalize_f32", dev) if fn_a is not None else None
        if fn_m is None or fn_a is None or fn_f is None:
            return False

    src_c = src_2d if src_2d.is_contiguous() else src_2d.contiguous()
    idx_i32 = (idx_1d if idx_1d.dtype == torch.int32 else idx_1d.to(torch.int32)).contiguous()
    n_scalars = k_rows * c_dim
    max_bits = torch.zeros((1,), device=dev, dtype=torch.int32)
    lo_hi = torch.zeros((n_scalars * 2,), device=dev, dtype=torch.int32)

    if use_mps:
        dims_s = _cached_int4(dev, n_items, k_rows, c_dim, 0)
        dims_f = _cached_int4(dev, n_scalars, 1 if add_into_dst else 0, 0, 0)
        n_grp = _ceil_div(n_items, 256) * 256
        lib.q64_scatter_max_abs_f32(src_c, idx_i32, max_bits, dims_s, threads=(n_grp, 1, 1), group_size=(256, 1, 1))
        lib.q64_scatter_accum_f32(src_c, idx_i32, max_bits, lo_hi, dims_s, threads=(n_items, 1, 1))
        lib.q64_finalize_f32(lo_hi, max_bits, dst_2d, dims_f, threads=(n_scalars, 1, 1))
    else:
        gx_i = min(_ceil_div(n_items, 256), 1_048_576)
        gx_s = min(_ceil_div(n_scalars, 256), 1_048_576)
        fn_m(grid=(gx_i, 1, 1), block=(256, 1, 1), args=[src_c, idx_i32, max_bits, n_items, k_rows, c_dim])
        fn_a(grid=(gx_i, 1, 1), block=(256, 1, 1), args=[src_c, idx_i32, max_bits, lo_hi, n_items, k_rows, c_dim])
        fn_f(grid=(gx_s, 1, 1), block=(256, 1, 1), args=[lo_hi, max_bits, dst_2d, n_scalars, 1 if add_into_dst else 0])
    return True


_DD_CUDA_KERNEL_SPECS = (
    ("ddiffeo_3d", "_CUDA_DDIFFEO_3D", "dd_sparse_row_fwd_3d"),
    ("ddiffeo_3d", "_CUDA_DDIFFEO_3D", "dd_sparse_row_bwd_q64_3d"),
    ("ddiffeo_3d", "_CUDA_DDIFFEO_3D", "dd_chord_mov_fwd_3d"),
    ("ddiffeo_3d", "_CUDA_DDIFFEO_3D", "dd_chord_mov_bwd_q64_3d"),
    ("ddiffeo_3d", "_CUDA_DDIFFEO_3D", "q64_finalize_f32"),
    ("r2_3d", "_CUDA_R2_3D", "dd_chord_sa_fwd_3d"),
    ("r2_3d", "_CUDA_R2_3D", "dd_chord_sa_bwd_q64_3d"),
    ("r2_3d", "_CUDA_R2_3D", "dd_hinge_stats_2d"),
    ("r2_3d", "_CUDA_R2_3D", "dd_hinge_exp_2d"),
    ("r2_3d", "_CUDA_R2_3D", "dd_hinge_bwd_2d"),
)


def dd_fused_kernels_ready(device: Optional[torch.device | str] = None) -> bool:
    """Compile-verify (cached) that every DD fused GPU kernel is callable on ``device``."""
    if has_mps_shader_backend(device):
        return (
            _get_msl_lib("ddiffeo_3d", _MSL_DDIFFEO_3D) is not None
            and _get_msl_lib("r2_3d", _MSL_R2_3D) is not None
        )
    if has_cuda_nvrtc_backend(device):
        dev_obj = device if isinstance(device, torch.device) else (torch.device(device) if device is not None else None)
        src_map = {"_CUDA_DDIFFEO_3D": _CUDA_DDIFFEO_3D, "_CUDA_R2_3D": _CUDA_R2_3D}
        for key, src_name, kname in _DD_CUDA_KERNEL_SPECS:
            if _get_cuda_kernel(key, src_map[src_name], kname, dev_obj) is None:
                return False
        return True
    return False


class FusedDDSparseRowStep3D(torch.autograd.Function):
    """Single-launch dual-backend sparse 3-D Jacobian stencil + smoothness forward and ``q64``-deterministic backward."""

    @staticmethod
    def forward(
        ctx,
        d_fd: torch.Tensor,
        idx13_i32: torch.Tensor,
        m2_9: torch.Tensor,
        m4_9: torch.Tensor,
        mp_9: torch.Tensor,
        mm_9: torch.Tensor,
        scales9: torch.Tensor,
        inv12h_sd: torch.Tensor,
        inc4: bool,
        inc_cell: bool,
    ):
        dev = d_fd.device
        k_sten = int(idx13_i32.shape[0])
        d_c = d_fd if d_fd.is_contiguous() else d_fd.contiguous()
        flags = (1 if inc4 else 0) | ((1 if inc_cell else 0) << 1)
        det2 = torch.empty((k_sten,), device=dev, dtype=torch.float32)
        det4 = torch.empty((k_sten,), device=dev, dtype=torch.float32)
        dummy = _cached_zero_vec3(dev)
        detp = torch.empty((k_sten,), device=dev, dtype=torch.float32) if inc_cell else dummy
        detm = torch.empty((k_sten,), device=dev, dtype=torch.float32) if inc_cell else dummy
        n_blocks = max(1, _ceil_div(k_sten, 256))
        sm_blocks = torch.empty((n_blocks,), device=dev, dtype=torch.float32)

        use_mps = has_mps_shader_backend(dev)
        ctx.use_mps = use_mps
        ctx.flags = flags
        ctx.inc4 = inc4
        ctx.inc_cell = inc_cell
        ctx.k_sten = k_sten
        ctx.k_act = int(d_c.shape[0])
        ctx.save_for_backward(d_c, idx13_i32, m2_9, m4_9, mp_9, mm_9, scales9, inv12h_sd)

        if use_mps:
            dims_t = _cached_int4(dev, k_sten, flags, 0, 0)
            lib = _get_msl_lib("ddiffeo_3d", _MSL_DDIFFEO_3D)
            lib.dd_sparse_row_fwd_3d(
                d_c, idx13_i32, m2_9, m4_9, mp_9, mm_9, scales9, inv12h_sd,
                det2, det4, detp, detm, sm_blocks, dims_t,
                threads=(n_blocks * 256, 1, 1), group_size=(256, 1, 1),
            )
        else:
            fn = _get_cuda_kernel("ddiffeo_3d", _CUDA_DDIFFEO_3D, "dd_sparse_row_fwd_3d", dev)
            iv = inv12h_sd.detach().cpu().tolist()
            ctx.iv = iv
            fn(
                grid=(int(n_blocks), 1, 1),
                block=(256, 1, 1),
                args=[
                    d_c, idx13_i32, m2_9, m4_9, mp_9, mm_9, scales9,
                    det2, det4, detp, detm, sm_blocks,
                    k_sten, flags, float(iv[0]), float(iv[1]), float(iv[2]), float(iv[3]),
                ],
            )
        sm = sm_blocks.sum() if k_sten > 0 else d_c.new_zeros(())
        if inc_cell:
            return det2, det4, detp, detm, sm
        return det2, det4, sm

    @staticmethod
    def backward(ctx, *grads):
        d_c, idx13_i32, m2_9, m4_9, mp_9, mm_9, scales9, inv12h_sd = ctx.saved_tensors
        dev = d_c.device
        k_act = ctx.k_act
        k_sten = ctx.k_sten
        if k_act == 0 or k_sten == 0:
            return d_c.new_zeros((k_act, 3)), None, None, None, None, None, None, None, None, None

        dummy = _cached_zero_vec3(dev)
        if ctx.inc_cell:
            g_d2, g_d4, g_dp, g_dm, g_sm = grads
            g_dp_c = g_dp.contiguous()
            g_dm_c = g_dm.contiguous()
        else:
            g_d2, g_d4, g_sm = grads
            g_dp_c = dummy
            g_dm_c = dummy
        g_d2_c = g_d2.contiguous()
        g_d4_c = g_d4.contiguous()
        g_sm_c = g_sm.reshape(1).contiguous()

        n_scalars = k_act * 3
        max_bits = torch.zeros((1,), device=dev, dtype=torch.int32)
        lo_hi = torch.zeros((n_scalars * 2,), device=dev, dtype=torch.int32)
        grad_d = torch.empty((k_act, 3), device=dev, dtype=torch.float32)

        if ctx.use_mps:
            lib = _get_msl_lib("ddiffeo_3d", _MSL_DDIFFEO_3D)
            d0 = _cached_int4(dev, k_sten, ctx.flags, 0, 0)
            d1 = _cached_int4(dev, k_sten, ctx.flags, 1, 0)
            df = _cached_int4(dev, n_scalars, 0, 0, 0)
            n_grp = _ceil_div(k_sten, 256) * 256
            lib.dd_sparse_row_bwd_q64_3d(
                d_c, idx13_i32, m2_9, m4_9, mp_9, mm_9, scales9, inv12h_sd,
                g_d2_c, g_d4_c, g_dp_c, g_dm_c, g_sm_c, max_bits, max_bits, lo_hi, d0,
                threads=(n_grp, 1, 1), group_size=(256, 1, 1),
            )
            lib.dd_sparse_row_bwd_q64_3d(
                d_c, idx13_i32, m2_9, m4_9, mp_9, mm_9, scales9, inv12h_sd,
                g_d2_c, g_d4_c, g_dp_c, g_dm_c, g_sm_c, max_bits, max_bits, lo_hi, d1,
                threads=(k_sten, 1, 1),
            )
            lib.q64_finalize_f32(lo_hi, max_bits, grad_d, df, threads=(n_scalars, 1, 1))
        else:
            fn_b = _get_cuda_kernel("ddiffeo_3d", _CUDA_DDIFFEO_3D, "dd_sparse_row_bwd_q64_3d", dev)
            fn_f = _get_cuda_kernel("ddiffeo_3d", _CUDA_DDIFFEO_3D, "q64_finalize_f32", dev)
            iv = getattr(ctx, "iv", None) or inv12h_sd.detach().cpu().tolist()
            gx = min(_ceil_div(k_sten, 256), 1_048_576)
            gx_s = min(_ceil_div(n_scalars, 256), 1_048_576)
            fn_b(
                grid=(gx, 1, 1), block=(256, 1, 1),
                args=[
                    d_c, idx13_i32, m2_9, m4_9, mp_9, mm_9, scales9,
                    g_d2_c, g_d4_c, g_dp_c, g_dm_c, g_sm_c, max_bits, max_bits, lo_hi,
                    k_sten, ctx.flags, 0, float(iv[0]), float(iv[1]), float(iv[2]), float(iv[3]),
                ],
            )
            fn_b(
                grid=(gx, 1, 1), block=(256, 1, 1),
                args=[
                    d_c, idx13_i32, m2_9, m4_9, mp_9, mm_9, scales9,
                    g_d2_c, g_d4_c, g_dp_c, g_dm_c, g_sm_c, max_bits, max_bits, lo_hi,
                    k_sten, ctx.flags, 1, float(iv[0]), float(iv[1]), float(iv[2]), float(iv[3]),
                ],
            )
            fn_f(grid=(gx_s, 1, 1), block=(256, 1, 1), args=[lo_hi, max_bits, grad_d, n_scalars, 0])
        return grad_d, None, None, None, None, None, None, None, None, None


class FusedDDChordMov3D(torch.autograd.Function):
    """Single-launch dual-backend moving-chord evaluation and ``q64``-deterministic backward."""

    @staticmethod
    def forward(
        ctx,
        d_self: torch.Tensor,
        d_other: torch.Tensor,
        u_self0: torch.Tensor,
        mov_act_i32: torch.Tensor,
        x_mov: torch.Tensor,
        u_other_flat: torch.Tensor,
        lut_act_i32: torch.Tensor,
        mov_batch_i32: torch.Tensor,
        a_to_vox: torch.Tensor,
        b_to_vox: torch.Tensor,
        err_mat: torch.Tensor,
        spatial: Tuple[int, int, int],
    ) -> torch.Tensor:
        dev = d_self.device
        m_mov = int(mov_act_i32.shape[0])
        nz, ny, nx = int(spatial[0]), int(spatial[1]), int(spatial[2])
        k_other = int(d_other.shape[0])
        ds_c = d_self if d_self.is_contiguous() else d_self.contiguous()
        do_c = (d_other if d_other.is_contiguous() else d_other.contiguous()) if k_other > 0 else _cached_zero_vec3(dev)
        lut_c = lut_act_i32 if k_other > 0 else torch.empty((1,), device=dev, dtype=torch.int32)
        out = torch.empty((m_mov,), device=dev, dtype=torch.float32)

        use_mps = has_mps_shader_backend(dev)
        ctx.use_mps = use_mps
        ctx.m_mov = m_mov
        ctx.spatial = (nz, ny, nx)
        ctx.k_self = int(ds_c.shape[0])
        ctx.k_other = k_other
        ctx.save_for_backward(ds_c, do_c, u_self0, mov_act_i32, x_mov, u_other_flat, lut_c, mov_batch_i32, a_to_vox, b_to_vox, err_mat)

        if m_mov == 0:
            return out

        if use_mps:
            dims_t = _cached_int4(dev, m_mov, nz, ny, nx)
            cfg_t = _cached_int4(dev, k_other, 0, 0, 0)
            lib = _get_msl_lib("ddiffeo_3d", _MSL_DDIFFEO_3D)
            lib.dd_chord_mov_fwd_3d(
                u_self0, ds_c, mov_act_i32, x_mov, u_other_flat, lut_c, do_c, mov_batch_i32,
                a_to_vox, b_to_vox, err_mat, out, dims_t, cfg_t, threads=(m_mov, 1, 1),
            )
        else:
            fn = _get_cuda_kernel("ddiffeo_3d", _CUDA_DDIFFEO_3D, "dd_chord_mov_fwd_3d", dev)
            gx = min(_ceil_div(m_mov, 256), 1_048_576)
            fn(
                grid=(gx, 1, 1), block=(256, 1, 1),
                args=[
                    u_self0, ds_c, mov_act_i32, x_mov, u_other_flat, lut_c, do_c, mov_batch_i32,
                    a_to_vox, b_to_vox, err_mat, out, m_mov, nz, ny, nx, k_other,
                ],
            )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        ds_c, do_c, u_self0, mov_act_i32, x_mov, u_other_flat, lut_c, mov_batch_i32, a_to_vox, b_to_vox, err_mat = ctx.saved_tensors
        dev = ds_c.device
        need_self = bool(ctx.needs_input_grad[0]) and ctx.k_self > 0
        need_other = bool(ctx.needs_input_grad[1]) and ctx.k_other > 0
        grad_self = torch.zeros((ctx.k_self, 3), device=dev, dtype=torch.float32) if need_self else None
        grad_other = torch.empty((ctx.k_other, 3), device=dev, dtype=torch.float32) if need_other else None
        if ctx.m_mov == 0 or (not need_self and not need_other):
            if grad_other is not None:
                grad_other.zero_()
            return grad_self, grad_other, None, None, None, None, None, None, None, None, None, None

        go_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        gs_buf = grad_self if grad_self is not None else _cached_zero_vec3(dev)
        nz, ny, nx = ctx.spatial
        flags = (1 if need_self else 0) | ((1 if need_other else 0) << 1)
        max_bits = torch.zeros((1,), device=dev, dtype=torch.int32)
        n_other_sc = ctx.k_other * 3
        lo_hi = torch.zeros((max(n_other_sc * 2, 2),), device=dev, dtype=torch.int32) if need_other else max_bits

        if ctx.use_mps:
            lib = _get_msl_lib("ddiffeo_3d", _MSL_DDIFFEO_3D)
            dims_t = _cached_int4(dev, ctx.m_mov, nz, ny, nx)
            cfg0 = _cached_int4(dev, ctx.k_other, flags, 0, 0)
            n_grp = _ceil_div(ctx.m_mov, 256) * 256
            lib.dd_chord_mov_bwd_q64_3d(
                u_self0, ds_c, mov_act_i32, x_mov, u_other_flat, lut_c, do_c, mov_batch_i32,
                a_to_vox, b_to_vox, err_mat, go_c, gs_buf, max_bits, max_bits, lo_hi, dims_t, cfg0,
                threads=(n_grp, 1, 1), group_size=(256, 1, 1),
            )
            if need_other:
                cfg1 = _cached_int4(dev, ctx.k_other, flags, 1, 0)
                df = _cached_int4(dev, n_other_sc, 0, 0, 0)
                lib.dd_chord_mov_bwd_q64_3d(
                    u_self0, ds_c, mov_act_i32, x_mov, u_other_flat, lut_c, do_c, mov_batch_i32,
                    a_to_vox, b_to_vox, err_mat, go_c, gs_buf, max_bits, max_bits, lo_hi, dims_t, cfg1,
                    threads=(ctx.m_mov, 1, 1),
                )
                lib.q64_finalize_f32(lo_hi, max_bits, grad_other, df, threads=(n_other_sc, 1, 1))
        else:
            fn_b = _get_cuda_kernel("ddiffeo_3d", _CUDA_DDIFFEO_3D, "dd_chord_mov_bwd_q64_3d", dev)
            gx = min(_ceil_div(ctx.m_mov, 256), 1_048_576)
            fn_b(
                grid=(gx, 1, 1), block=(256, 1, 1),
                args=[
                    u_self0, ds_c, mov_act_i32, x_mov, u_other_flat, lut_c, do_c, mov_batch_i32,
                    a_to_vox, b_to_vox, err_mat, go_c, gs_buf, max_bits, max_bits, lo_hi,
                    ctx.m_mov, nz, ny, nx, ctx.k_other, flags, 0,
                ],
            )
            if need_other:
                fn_f = _get_cuda_kernel("ddiffeo_3d", _CUDA_DDIFFEO_3D, "q64_finalize_f32", dev)
                gx_s = min(_ceil_div(n_other_sc, 256), 1_048_576)
                fn_b(
                    grid=(gx, 1, 1), block=(256, 1, 1),
                    args=[
                        u_self0, ds_c, mov_act_i32, x_mov, u_other_flat, lut_c, do_c, mov_batch_i32,
                        a_to_vox, b_to_vox, err_mat, go_c, gs_buf, max_bits, max_bits, lo_hi,
                        ctx.m_mov, nz, ny, nx, ctx.k_other, flags, 1,
                    ],
                )
                fn_f(grid=(gx_s, 1, 1), block=(256, 1, 1), args=[lo_hi, max_bits, grad_other, n_other_sc, 0])
        return grad_self, grad_other, None, None, None, None, None, None, None, None, None, None


# ==============================================================================
# 10. Fused Joint Label Fusion (Wang Empirical-Bayes + Packed Cholesky K <= 32)
# ==============================================================================

_MSL_JLF_3D = """
#include <metal_stdlib>
using namespace metal;

inline float jlf_pow_pos(float v, float beta) {
    if (beta == 4.0f) { float v2 = v * v; return v2 * v2; }
    if (beta == 2.0f) { return v * v; }
    if (beta == 1.0f) { return v; }
    return pow(v, beta);
}

kernel void jlf_wang_cholesky_tri_k32(
    device const float* g_tri [[buffer(0)]],
    device const float* p_eff [[buffer(1)]],
    device float* w_km [[buffer(2)]],
    device atomic_uint* bad_cnt [[buffer(3)]],
    device int* bad_flags [[buffer(4)]],
    constant int4& dims [[buffer(5)]],
    constant float4& cfg [[buffer(6)]],
    uint gid [[thread_position_in_grid]]
) {
    // dims = (mx, k_atl, flags, 0); flags: bit0=has_peff, bit1=peff_bcast, bit2=nonnegative
    // cfg = (beta, rho, shrink_c, 0)
    // g_tri: (n_pairs, mx) upper-triangular row-major (i <= j), w_km: (k_atl, mx) coalesced!
    int m = int(gid);
    int mx = dims.x;
    int K = dims.y;
    int flags = dims.z;
    if (m >= mx || K < 1 || K > 32) return;

    bool has_peff = (flags & 1) != 0;
    bool peff_bcast = (flags & 2) != 0;
    bool nonneg = (flags & 4) != 0;
    float beta = cfg.x;
    float rho = cfg.y;
    float shrink_c = cfg.z;

    // Load upper triangle (0 <= i <= j < K) into packed lower-triangle L_pk[j*(j+1)/2 + i]
    float L_pk[528];
    float diag_v[32];
    float d_sum = 0.0f;
    float off_sum2 = 0.0f;
    int p = 0;
    for (int i = 0; i < K; ++i) {
        for (int j = i; j < K; ++j) {
            float val = g_tri[long(p) * mx + m];
            L_pk[j * (j + 1) / 2 + i] = val;
            if (i == j) {
                diag_v[i] = val;
                d_sum += val;
            } else {
                off_sum2 += 2.0f * val;
            }
            ++p;
        }
    }

    if (has_peff && K >= 2) {
        float m_d = d_sum / float(K);
        float obs = 0.0f;
        for (int i = 0; i < K; ++i) {
            float df = diag_v[i] - m_d;
            obs += df * df;
        }
        obs /= float(K - 1);
        float pe = p_eff[peff_bcast ? 0 : m];
        float samp = (2.0f / pe) * m_d * m_d;
        float lam = clamp(shrink_c * samp / fmax(obs, 1e-30f), 0.0f, 1.0f);
        float oml = 1.0f - lam;
        float off_m = off_sum2 / float(K * (K - 1));
        for (int j = 0; j < K; ++j) {
            int base_j = j * (j + 1) / 2;
            for (int i = 0; i <= j; ++i) {
                float tgt = (i == j) ? m_d : off_m;
                L_pk[base_j + i] = oml * L_pk[base_j + i] + lam * tgt;
            }
        }
    }

    float mp_diag_sum = 0.0f;
    for (int j = 0; j < K; ++j) {
        int base_j = j * (j + 1) / 2;
        for (int i = 0; i <= j; ++i) {
            float mp = jlf_pow_pos(fmax(L_pk[base_j + i], 1e-12f), beta);
            L_pk[base_j + i] = mp;
            if (i == j) mp_diag_sum += mp;
        }
    }
    float inv_dm = float(K) / fmax(mp_diag_sum, 1e-30f * float(K));
    float diag_add = rho + 1e-6f;
    for (int j = 0; j < K; ++j) {
        int base_j = j * (j + 1) / 2;
        for (int i = 0; i <= j; ++i) {
            L_pk[base_j + i] = L_pk[base_j + i] * inv_dm + ((i == j) ? diag_add : 0.0f);
        }
    }

    bool ok = true;
    for (int j = 0; j < K; ++j) {
        int jj = j * (j + 1) / 2 + j;
        float s = L_pk[jj];
        int base_j = j * (j + 1) / 2;
        for (int k = 0; k < j; ++k) {
            float ljk = L_pk[base_j + k];
            s -= ljk * ljk;
        }
        if (!(s > 1e-12f)) ok = false;
        float d_piv = sqrt(fmax(s, 1e-12f));
        L_pk[jj] = d_piv;
        float inv_d = 1.0f / d_piv;
        for (int i = j + 1; i < K; ++i) {
            int base_i = i * (i + 1) / 2;
            float sij = L_pk[base_i + j];
            for (int k = 0; k < j; ++k) {
                sij -= L_pk[base_i + k] * L_pk[base_j + k];
            }
            L_pk[base_i + j] = sij * inv_d;
        }
    }

    if (!ok) {
        bad_flags[m] = 1;
        atomic_fetch_add_explicit(bad_cnt, 1u, memory_order_relaxed);
    } else {
        bad_flags[m] = 0;
    }

    float y_v[32];
    for (int i = 0; i < K; ++i) {
        int base_i = i * (i + 1) / 2;
        float s = 1.0f;
        for (int k = 0; k < i; ++k) {
            s -= L_pk[base_i + k] * y_v[k];
        }
        y_v[i] = s / L_pk[base_i + i];
    }
    float w_v[32];
    for (int i = K - 1; i >= 0; --i) {
        float s = y_v[i];
        for (int k = i + 1; k < K; ++k) {
            s -= L_pk[k * (k + 1) / 2 + i] * w_v[k];
        }
        w_v[i] = s / L_pk[i * (i + 1) / 2 + i];
    }
    float w_sum = 0.0f;
    for (int i = 0; i < K; ++i) {
        float wi = w_v[i];
        if (nonneg && wi < 0.0f) wi = 0.0f;
        w_v[i] = wi;
        w_sum += wi;
    }
    bool uniform_fb = w_sum < 1e-6f;
    float inv_s = uniform_fb ? (1.0f / float(K)) : (1.0f / fmax(w_sum, 1e-7f));
    for (int i = 0; i < K; ++i) {
        w_km[long(i) * mx + m] = uniform_fb ? inv_s : (w_v[i] * inv_s);
    }
}
"""

_CUDA_JLF_3D = r"""
__device__ inline float jlf_pow_pos_cu(float v, float beta) {
    if (beta == 4.0f) { float v2 = v * v; return v2 * v2; }
    if (beta == 2.0f) { return v * v; }
    if (beta == 1.0f) { return v; }
    return powf(v, beta);
}

__device__ inline void jlf_atomic_inc_u32(unsigned int* p) {
#ifdef __CUDACC__
    atomicAdd(p, 1u);
#else
    __atomic_fetch_add(p, 1u, __ATOMIC_RELAXED);
#endif
}

extern "C" __global__ void jlf_wang_cholesky_tri_k32(
    const float* __restrict__ g_tri,
    const float* __restrict__ p_eff,
    float* __restrict__ w_km,
    unsigned int* __restrict__ bad_cnt,
    int* __restrict__ bad_flags,
    int mx,
    int K,
    int flags,
    double beta_d,
    double rho_d,
    double shrink_c_d
) {
    if (K < 1 || K > 32) return;
    bool has_peff = (flags & 1) != 0;
    bool peff_bcast = (flags & 2) != 0;
    bool nonneg = (flags & 4) != 0;
    float beta = (float)beta_d;
    float rho = (float)rho_d;
    float shrink_c = (float)shrink_c_d;

    for (int m = blockIdx.x * blockDim.x + threadIdx.x; m < mx; m += gridDim.x * blockDim.x) {
        float L_pk[528];
        float diag_v[32];
        float d_sum = 0.0f;
        float off_sum2 = 0.0f;
        int p = 0;
        for (int i = 0; i < K; ++i) {
            for (int j = i; j < K; ++j) {
                float val = g_tri[(long long)p * mx + m];
                L_pk[j * (j + 1) / 2 + i] = val;
                if (i == j) {
                    diag_v[i] = val;
                    d_sum += val;
                } else {
                    off_sum2 += 2.0f * val;
                }
                ++p;
            }
        }

        if (has_peff && K >= 2) {
            float m_d = d_sum / (float)K;
            float obs = 0.0f;
            for (int i = 0; i < K; ++i) {
                float df = diag_v[i] - m_d;
                obs += df * df;
            }
            obs /= (float)(K - 1);
            float pe = p_eff[peff_bcast ? 0 : m];
            float samp = (2.0f / pe) * m_d * m_d;
            float lam = fminf(fmaxf(shrink_c * samp / fmaxf(obs, 1e-30f), 0.0f), 1.0f);
            float oml = 1.0f - lam;
            float off_m = off_sum2 / (float)(K * (K - 1));
            for (int j = 0; j < K; ++j) {
                int base_j = j * (j + 1) / 2;
                for (int i = 0; i <= j; ++i) {
                    float tgt = (i == j) ? m_d : off_m;
                    L_pk[base_j + i] = oml * L_pk[base_j + i] + lam * tgt;
                }
            }
        }

        float mp_diag_sum = 0.0f;
        for (int j = 0; j < K; ++j) {
            int base_j = j * (j + 1) / 2;
            for (int i = 0; i <= j; ++i) {
                float mp = jlf_pow_pos_cu(fmaxf(L_pk[base_j + i], 1e-12f), beta);
                L_pk[base_j + i] = mp;
                if (i == j) mp_diag_sum += mp;
            }
        }
        float inv_dm = (float)K / fmaxf(mp_diag_sum, 1e-30f * (float)K);
        float diag_add = rho + 1e-6f;
        for (int j = 0; j < K; ++j) {
            int base_j = j * (j + 1) / 2;
            for (int i = 0; i <= j; ++i) {
                L_pk[base_j + i] = L_pk[base_j + i] * inv_dm + ((i == j) ? diag_add : 0.0f);
            }
        }

        bool ok = true;
        for (int j = 0; j < K; ++j) {
            int jj = j * (j + 1) / 2 + j;
            float s = L_pk[jj];
            int base_j = j * (j + 1) / 2;
            for (int k = 0; k < j; ++k) {
                float ljk = L_pk[base_j + k];
                s -= ljk * ljk;
            }
            if (!(s > 1e-12f)) ok = false;
            float d_piv = sqrtf(fmaxf(s, 1e-12f));
            L_pk[jj] = d_piv;
            float inv_d = 1.0f / d_piv;
            for (int i = j + 1; i < K; ++i) {
                int base_i = i * (i + 1) / 2;
                float sij = L_pk[base_i + j];
                for (int k = 0; k < j; ++k) {
                    sij -= L_pk[base_i + k] * L_pk[base_j + k];
                }
                L_pk[base_i + j] = sij * inv_d;
            }
        }

        if (!ok) {
            bad_flags[m] = 1;
            jlf_atomic_inc_u32(bad_cnt);
        } else {
            bad_flags[m] = 0;
        }

        float y_v[32];
        for (int i = 0; i < K; ++i) {
            int base_i = i * (i + 1) / 2;
            float s = 1.0f;
            for (int k = 0; k < i; ++k) {
                s -= L_pk[base_i + k] * y_v[k];
            }
            y_v[i] = s / L_pk[base_i + i];
        }
        float w_v[32];
        for (int i = K - 1; i >= 0; --i) {
            float s = y_v[i];
            for (int k = i + 1; k < K; ++k) {
                s -= L_pk[k * (k + 1) / 2 + i] * w_v[k];
            }
            w_v[i] = s / L_pk[i * (i + 1) / 2 + i];
        }
        float w_sum = 0.0f;
        for (int i = 0; i < K; ++i) {
            float wi = w_v[i];
            if (nonneg && wi < 0.0f) wi = 0.0f;
            w_v[i] = wi;
            w_sum += wi;
        }
        bool uniform_fb = w_sum < 1e-6f;
        float inv_s = uniform_fb ? (1.0f / (float)K) : (1.0f / fmaxf(w_sum, 1e-7f));
        for (int i = 0; i < K; ++i) {
            w_km[(long long)i * mx + m] = uniform_fb ? inv_s : (w_v[i] * inv_s);
        }
    }
}
"""


def fused_jlf_wang_weights_tri(
    g_tri: torch.Tensor,
    k_atlases: int,
    beta: float,
    rho: float,
    nonnegative: bool,
    p_eff: Union[float, torch.Tensor, None] = None,
    shrink_c: float = 3.0,
) -> Optional[Tuple[torch.Tensor, int, Optional[torch.Tensor]]]:
    """Single-kernel Wang et al. empirical-Bayes + packed Cholesky weight solver on MPS & CUDA NVRTC.

    Parameters
    ----------
    g_tri : Tensor ``(K*(K+1)//2, MX)`` ``float32``
        Upper-triangular patch residual covariances ordered ``for i in range(K): for j in range(i, K)``.
    k_atlases : int
        Number of atlases ``1 <= K <= 32``.

    Returns
    -------
    ``(w_km, n_bad, bad_mask)`` where ``w_km`` has coalesced shape ``(K, MX)`` ``float32``, or ``None`` if unavailable.
    """
    n_pairs = k_atlases * (k_atlases + 1) // 2
    if (
        k_atlases < 1
        or k_atlases > 32
        or g_tri.ndim != 2
        or g_tri.shape[0] != n_pairs
        or g_tri.dtype != torch.float32
        or (torch.is_grad_enabled() and g_tri.requires_grad)
    ):
        return None
    dev = g_tri.device
    use_mps = has_mps_shader_backend(dev)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(dev)
    if not (use_mps or use_cuda):
        return None

    mx = int(g_tri.shape[1])
    if mx == 0:
        return torch.empty((k_atlases, 0), device=dev, dtype=torch.float32), 0, None

    fn_cu = None
    lib = None
    if use_mps:
        lib = _get_msl_lib("jlf_3d", _MSL_JLF_3D)
        if lib is None:
            return None
    if use_cuda:
        fn_cu = _get_cuda_kernel("jlf_3d", _CUDA_JLF_3D, "jlf_wang_cholesky_tri_k32", dev)
        if fn_cu is None:
            return None

    g_c = g_tri if g_tri.is_contiguous() else g_tri.contiguous()
    has_peff = p_eff is not None
    peff_bcast = False
    if has_peff:
        if isinstance(p_eff, torch.Tensor):
            if p_eff.numel() == 1:
                pe_t = p_eff.reshape(1).to(device=dev, dtype=torch.float32).contiguous()
                peff_bcast = True
            else:
                if p_eff.numel() != mx:
                    return None
                pe_t = (p_eff.reshape(mx) if p_eff.dtype == torch.float32 else p_eff.reshape(mx).to(torch.float32)).to(dev).contiguous()
        else:
            pe_t = torch.tensor([float(p_eff)], device=dev, dtype=torch.float32)
            peff_bcast = True
    else:
        pe_t = _cached_zero_vec3(dev)

    w_km = torch.empty((k_atlases, mx), device=dev, dtype=torch.float32)
    bad_cnt = torch.zeros((1,), device=dev, dtype=torch.int32)
    bad_flags = torch.empty((mx,), device=dev, dtype=torch.int32)
    flags = (1 if has_peff else 0) | ((1 if peff_bcast else 0) << 1) | ((1 if nonnegative else 0) << 2)

    if use_mps:
        dims_t = _cached_int4(dev, mx, k_atlases, flags, 0)
        cfg_t = _cached_float4(dev, float(beta), float(rho), float(shrink_c), 0.0)
        lib.jlf_wang_cholesky_tri_k32(g_c, pe_t, w_km, bad_cnt, bad_flags, dims_t, cfg_t, threads=(mx, 1, 1))
    else:
        gx = min(_ceil_div(mx, 256), 1_048_576)
        fn_cu(
            grid=(gx, 1, 1),
            block=(256, 1, 1),
            args=[g_c, pe_t, w_km, bad_cnt, bad_flags, int(mx), int(k_atlases), int(flags), float(beta), float(rho), float(shrink_c)],
        )

    n_bad = int(bad_cnt.item())
    return w_km, n_bad, (bad_flags != 0 if n_bad > 0 else None)


# ==============================================================================
# 11. Round 2 Fused Kernels: DD Static-Active Chord, Hinge-LSE, & SyN CFL Step
# ==============================================================================

_MSL_R2_3D = """
#include <metal_stdlib>
using namespace metal;

inline void r2_q64_shifts(uint mb, thread float& s1_f, thread float& s2_f) {
    int biased_exp = int((mb >> 23) & 0xFFu);
    int exp_m = (biased_exp == 0) ? -125 : (biased_exp - 126);
    int shift = 38 - exp_m;
    int s1 = clamp(shift, -120, 120);
    int s2 = clamp(shift - s1, -120, 120);
    s1_f = as_type<float>(uint(s1 + 127) << 23);
    s2_f = as_type<float>(uint(s2 + 127) << 23);
}

inline void r2_q64_add_scalar(device atomic_uint* lo_hi, long scalar_idx, float val, float s1_f, float s2_f) {
    if (val == 0.0f || !isfinite(val)) return;
    long q = long(rint((val * s1_f) * s2_f));
    ulong uq = ulong(q);
    if (uq == 0ul) return;
    uint lo_p = uint(uq & 0xFFFFFFFFul);
    uint hi_p = uint(uq >> 32);
    long base = scalar_idx * 2L;
    uint old_lo = atomic_fetch_add_explicit(lo_hi + base, lo_p, memory_order_relaxed);
    uint carry = ((old_lo + lo_p) < old_lo) ? 1u : 0u;
    uint hi_add = hi_p + carry;
    if (hi_add != 0u) {
        atomic_fetch_add_explicit(lo_hi + base + 1L, hi_add, memory_order_relaxed);
    }
}

kernel void dd_chord_sa_fwd_3d(
    device const float* d_other [[buffer(0)]],
    device const float* base_sum [[buffer(1)]],
    device const float* in_sa [[buffer(2)]],
    device const int* a_sa [[buffer(3)]],
    device const float* w_sa [[buffer(4)]],
    constant float* err_mat [[buffer(5)]],
    device float* out_norm [[buffer(6)]],
    device float* out_ds [[buffer(7)]],
    constant int4& dims [[buffer(8)]],
    uint gid [[thread_position_in_grid]]
) {
    int n_sa = dims.x;
    int k_other = dims.y;
    int save_ds = dims.z;
    if (int(gid) >= n_sa) return;
    int q = int(gid);

    float dux = 0.0f, duy = 0.0f, duz = 0.0f;
    if (k_other > 0) {
        device const int* ap = a_sa + long(q) * 8L;
        device const float* wp = w_sa + long(q) * 8L;
        for (int c = 0; c < 8; ++c) {
            int ai = ap[c];
            if (ai >= 0 && ai < k_other) {
                float w = wp[c];
                long o3 = long(ai) * 3L;
                dux += w * d_other[o3 + 0];
                duy += w * d_other[o3 + 1];
                duz += w * d_other[o3 + 2];
            }
        }
    }
    long q3 = long(q) * 3L;
    float sx = base_sum[q3 + 0] + dux;
    float sy = base_sum[q3 + 1] + duy;
    float sz = base_sum[q3 + 2] + duz;

    float r0 = sx * err_mat[0] + sy * err_mat[3] + sz * err_mat[6];
    float r1 = sx * err_mat[1] + sy * err_mat[4] + sz * err_mat[7];
    float r2 = sx * err_mat[2] + sy * err_mat[5] + sz * err_mat[8];
    float nrm = sqrt(r0 * r0 + r1 * r1 + r2 * r2 + 1e-12f);
    float inv_m = in_sa[q];
    out_norm[q] = (nrm - 1e-6f) * inv_m;
    if (save_ds != 0) {
        float sc = inv_m / nrm;
        float gr0 = r0 * sc, gr1 = r1 * sc, gr2 = r2 * sc;
        out_ds[q3 + 0] = gr0 * err_mat[0] + gr1 * err_mat[1] + gr2 * err_mat[2];
        out_ds[q3 + 1] = gr0 * err_mat[3] + gr1 * err_mat[4] + gr2 * err_mat[5];
        out_ds[q3 + 2] = gr0 * err_mat[6] + gr1 * err_mat[7] + gr2 * err_mat[8];
    }
}

kernel void dd_chord_sa_bwd_q64_3d(
    device const float* grad_out [[buffer(0)]],
    device const float* ds_saved [[buffer(1)]],
    device const int* a_sa [[buffer(2)]],
    device const float* w_sa [[buffer(3)]],
    device atomic_uint* max_bits [[buffer(4)]],
    device const uint* max_bits_ro [[buffer(5)]],
    device atomic_uint* lo_hi [[buffer(6)]],
    constant int4& dims [[buffer(7)]],
    uint gid [[thread_position_in_grid]]
) {
    int n_sa = dims.x;
    int k_other = dims.y;
    int mode = dims.z;
    int q = int(gid);

    float s1_f = 0.0f, s2_f = 0.0f;
    if (mode == 1) {
        uint mb = max_bits_ro[0];
        if (mb == 0u) return;
        r2_q64_shifts(mb, s1_f, s2_f);
    }

    float m_loc = 0.0f;
    if (q < n_sa && k_other > 0) {
        float go = grad_out[q];
        if (go != 0.0f) {
            long q3 = long(q) * 3L;
            float gx = go * ds_saved[q3 + 0];
            float gy = go * ds_saved[q3 + 1];
            float gz = go * ds_saved[q3 + 2];
            device const int* ap = a_sa + long(q) * 8L;
            device const float* wp = w_sa + long(q) * 8L;
            if (mode == 0) {
                float gm = max(abs(gx), max(abs(gy), abs(gz)));
                for (int c = 0; c < 8; ++c) {
                    int ai = ap[c];
                    if (ai >= 0 && ai < k_other) {
                        m_loc = max(m_loc, gm * abs(wp[c]));
                    }
                }
            } else {
                for (int c = 0; c < 8; ++c) {
                    int ai = ap[c];
                    if (ai >= 0 && ai < k_other) {
                        float w = wp[c];
                        long base_s = long(ai) * 3L;
                        r2_q64_add_scalar(lo_hi, base_s + 0L, gx * w, s1_f, s2_f);
                        r2_q64_add_scalar(lo_hi, base_s + 1L, gy * w, s1_f, s2_f);
                        r2_q64_add_scalar(lo_hi, base_s + 2L, gz * w, s1_f, s2_f);
                    }
                }
            }
        }
    }
    if (mode == 0) {
        m_loc = simd_max(m_loc);
        if (simd_is_first() && m_loc > 0.0f) {
            atomic_fetch_max_explicit(max_bits, as_type<uint>(m_loc), memory_order_relaxed);
        }
    }
}

kernel void dd_hinge_stats_2d(
    device const float* x [[buffer(0)]],
    device const float* thr [[buffer(1)]],
    device float* out_blocks [[buffer(2)]],
    constant int4& dims [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_u [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // dims = (n_elem, b_rows, flags, n_blocks); flags: bit0=lower_bound (v=relu(thr-x)), bit1=thr_per_elem
    threadgroup float sm_max[8];
    threadgroup float sm_s1[8];
    threadgroup float sm_s2[8];
    threadgroup float sm_min[8];
    int n_elem = dims.x, b_rows = dims.y, flags = dims.z, n_blocks = dims.w;
    int blk = int(tgid.x), row = int(tgid.y), tid = int(tid_u);
    if (row >= b_rows) return;
    bool lower = (flags & 1) != 0;
    bool thr_elem = (flags & 2) != 0;
    float thr_s = thr_elem ? 0.0f : thr[row];

    int idx = blk * 256 + tid;
    float vmax = 0.0f, s1 = 0.0f, s2 = 0.0f, xmin = INFINITY;
    if (idx < n_elem) {
        long off = long(row) * long(n_elem) + idx;
        float xv = x[off];
        xmin = xv;
        float tv = thr_elem ? thr[off] : thr_s;
        float v = max(lower ? (tv - xv) : (xv - tv), 0.0f);
        vmax = v;
        s1 = v;
        s2 = v * v;
    }
    vmax = simd_max(vmax);
    s1 = simd_sum(s1);
    s2 = simd_sum(s2);
    xmin = simd_min(xmin);
    if (simd_lane == 0 && simd_id < 8) {
        sm_max[simd_id] = vmax;
        sm_s1[simd_id] = s1;
        sm_s2[simd_id] = s2;
        sm_min[simd_id] = xmin;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float m0 = 0.0f, a1 = 0.0f, a2 = 0.0f, mn0 = INFINITY;
        for (int g = 0; g < 8; ++g) {
            m0 = max(m0, sm_max[g]);
            a1 += sm_s1[g];
            a2 += sm_s2[g];
            mn0 = min(mn0, sm_min[g]);
        }
        long bo = (long(row) * n_blocks + blk) * 4L;
        out_blocks[bo + 0] = m0;
        out_blocks[bo + 1] = a1;
        out_blocks[bo + 2] = a2;
        out_blocks[bo + 3] = mn0;
    }
}

kernel void dd_hinge_exp_2d(
    device const float* x [[buffer(0)]],
    device const float* thr [[buffer(1)]],
    device const float* vmax_row [[buffer(2)]],
    device float* out_exp_blocks [[buffer(3)]],
    constant int4& dims [[buffer(4)]],
    constant float4& cfg [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid_u [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float sm_e[8];
    int n_elem = dims.x, b_rows = dims.y, flags = dims.z, n_blocks = dims.w;
    int blk = int(tgid.x), row = int(tgid.y), tid = int(tid_u);
    if (row >= b_rows) return;
    float vm = vmax_row[row];
    if (vm <= 0.0f) {
        if (tid == 0) out_exp_blocks[long(row) * n_blocks + blk] = 0.0f;
        return;
    }
    bool lower = (flags & 1) != 0;
    bool thr_elem = (flags & 2) != 0;
    float thr_s = thr_elem ? 0.0f : thr[row];
    float beta = cfg.x;

    int idx = blk * 256 + tid;
    float es = 0.0f;
    if (idx < n_elem) {
        long off = long(row) * long(n_elem) + idx;
        float xv = x[off];
        float tv = thr_elem ? thr[off] : thr_s;
        float v = lower ? (tv - xv) : (xv - tv);
        if (v > 0.0f) {
            es = exp(beta * (v - vm));
        }
    }
    es = simd_sum(es);
    if (simd_lane == 0 && simd_id < 8) sm_e[simd_id] = es;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float tot = 0.0f;
        for (int g = 0; g < 8; ++g) tot += sm_e[g];
        out_exp_blocks[long(row) * n_blocks + blk] = tot;
    }
}

kernel void dd_hinge_bwd_2d(
    device const float* x [[buffer(0)]],
    device const float* thr [[buffer(1)]],
    device const float* vmax_row [[buffer(2)]],
    device const float* s_exp_row [[buffer(3)]],
    device const float* grad_loss [[buffer(4)]],
    device float* grad_x [[buffer(5)]],
    constant int4& dims [[buffer(6)]],
    constant float4& cfg [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int idx = int(gid.x), row = int(gid.y);
    int n_elem = dims.x, b_rows = dims.y, flags = dims.z;
    if (idx >= n_elem || row >= b_rows) return;
    long off = long(row) * long(n_elem) + idx;
    float vm = vmax_row[row];
    float go = grad_loss[0];
    if (vm <= 0.0f || go == 0.0f) {
        grad_x[off] = 0.0f;
        return;
    }
    bool lower = (flags & 1) != 0;
    bool thr_elem = (flags & 2) != 0;
    float tv = thr_elem ? thr[off] : thr[row];
    float xv = x[off];
    float v = lower ? (tv - xv) : (xv - tv);
    if (v <= 0.0f) {
        grad_x[off] = 0.0f;
        return;
    }
    float beta = cfg.x, w_lse = cfg.y, w_sq2 = cfg.z, w_lin = cfg.w;
    float inv_s = 1.0f / max(s_exp_row[row], 1.0f);
    float dv = w_lse * (exp(beta * (v - vm)) * inv_s) + w_sq2 * v + w_lin;
    grad_x[off] = go * (lower ? -dv : dv);
}

kernel void in_bounds_pair_3d(
    device const float* c_norm [[buffer(0)]],
    device const float* y_norm [[buffer(1)]],
    device float* out_mask [[buffer(2)]],
    constant int4& dims [[buffer(3)]],
    uint gid [[thread_position_in_grid]]
) {
    int n_tot = dims.x;
    if (int(gid) >= n_tot) return;
    long p3 = long(gid) * 3L;
    float c0 = c_norm[p3 + 0], c1 = c_norm[p3 + 1], c2 = c_norm[p3 + 2];
    float y0 = y_norm[p3 + 0], y1 = y_norm[p3 + 1], y2 = y_norm[p3 + 2];
    bool ok = (c0 >= -1.0f && c0 <= 1.0f && c1 >= -1.0f && c1 <= 1.0f && c2 >= -1.0f && c2 <= 1.0f &&
               y0 >= -1.0f && y0 <= 1.0f && y1 >= -1.0f && y1 <= 1.0f && y2 >= -1.0f && y2 <= 1.0f);
    out_mask[gid] = ok ? 1.0f : 0.0f;
}

kernel void syn_cfl_norm_blocks_3d(
    device const float* grad_l [[buffer(0)]],
    device const float* grad_r [[buffer(1)]],
    device float* out_blocks [[buffer(2)]],
    constant int4& dims [[buffer(3)]],
    constant float4& inv_sp2 [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid_u [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    // grad_l, grad_r in ZYX component order (dz, dy, dx); inv_sp2 = (1/sz^2, 1/sy^2, 1/sx^2, 0)
    threadgroup float sm_l[8];
    threadgroup float sm_r[8];
    int n_vox = dims.x;
    int blk = int(tgid), tid = int(tid_u);
    int idx = blk * 256 + tid;
    float ml = 0.0f, mr = 0.0f;
    if (idx < n_vox) {
        long p3 = long(idx) * 3L;
        float lz = grad_l[p3 + 0], ly = grad_l[p3 + 1], lx = grad_l[p3 + 2];
        float rz = grad_r[p3 + 0], ry = grad_r[p3 + 1], rx = grad_r[p3 + 2];
        ml = lz * lz * inv_sp2.x + ly * ly * inv_sp2.y + lx * lx * inv_sp2.z;
        mr = rz * rz * inv_sp2.x + ry * ry * inv_sp2.y + rx * rx * inv_sp2.z;
    }
    ml = simd_max(ml);
    mr = simd_max(mr);
    if (simd_lane == 0 && simd_id < 8) {
        sm_l[simd_id] = ml;
        sm_r[simd_id] = mr;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float bl = 0.0f, br = 0.0f;
        for (int g = 0; g < 8; ++g) {
            bl = max(bl, sm_l[g]);
            br = max(br, sm_r[g]);
        }
        out_blocks[long(blk) * 2L + 0L] = bl;
        out_blocks[long(blk) * 2L + 1L] = br;
    }
}

kernel void syn_cfl_delta_coords_3d(
    device const float* grad_l [[buffer(0)]],
    device const float* grad_r [[buffer(1)]],
    device const float* x_phys [[buffer(2)]],
    device const float* warp_l [[buffer(3)]],
    device const float* warp_r [[buffer(4)]],
    device const float* scales_lr [[buffer(5)]],
    constant float* m_cfl [[buffer(6)]],
    constant float* b_cfl [[buffer(7)]],
    device float* delta_l_out [[buffer(8)]],
    device float* delta_r_out [[buffer(9)]],
    device float* coords_l_out [[buffer(10)]],
    device float* coords_r_out [[buffer(11)]],
    constant int4& dims [[buffer(12)]],
    uint gid [[thread_position_in_grid]]
) {
    // dims = (n_vox, flags, 0, 0); flags: bit0=antisymmetric, bit1=lagrangian, bit2=channels_first_delta
    int n_vox = dims.x;
    int flags = dims.y;
    if (int(gid) >= n_vox) return;
    int vox = int(gid);
    bool anti = (flags & 1) != 0;
    bool lagrangian = (flags & 2) != 0;
    bool cf_delta = (flags & 4) != 0;

    float sl = scales_lr[0], sr = scales_lr[1];
    long p3 = long(vox) * 3L;
    float dl0 = grad_l[p3 + 0] * sl, dl1 = grad_l[p3 + 1] * sl, dl2 = grad_l[p3 + 2] * sl;
    float dr0 = grad_r[p3 + 0] * sr, dr1 = grad_r[p3 + 1] * sr, dr2 = grad_r[p3 + 2] * sr;
    if (anti) {
        dl0 = 0.5f * (dl0 - dr0);
        dl1 = 0.5f * (dl1 - dr1);
        dl2 = 0.5f * (dl2 - dr2);
        dr0 = -dl0;
        dr1 = -dl1;
        dr2 = -dl2;
    }
    if (cf_delta) {
        long nv = long(n_vox);
        delta_l_out[0L * nv + vox] = dl0;
        delta_l_out[1L * nv + vox] = dl1;
        delta_l_out[2L * nv + vox] = dl2;
        delta_r_out[0L * nv + vox] = dr0;
        delta_r_out[1L * nv + vox] = dr1;
        delta_r_out[2L * nv + vox] = dr2;
    } else {
        delta_l_out[p3 + 0] = dl0; delta_l_out[p3 + 1] = dl1; delta_l_out[p3 + 2] = dl2;
        delta_r_out[p3 + 0] = dr0; delta_r_out[p3 + 1] = dr1; delta_r_out[p3 + 2] = dr2;
    }

    float x0 = x_phys[p3 + 0], x1 = x_phys[p3 + 1], x2 = x_phys[p3 + 2];
    float pl0, pl1, pl2, pr0, pr1, pr2;
    if (lagrangian) {
        pl0 = x0 + warp_l[p3 + 0]; pl1 = x1 + warp_l[p3 + 1]; pl2 = x2 + warp_l[p3 + 2];
        pr0 = x0 + warp_r[p3 + 0]; pr1 = x1 + warp_r[p3 + 1]; pr2 = x2 + warp_r[p3 + 2];
    } else {
        pl0 = x0 - dl0; pl1 = x1 - dl1; pl2 = x2 - dl2;
        pr0 = x0 - dr0; pr1 = x1 - dr1; pr2 = x2 - dr2;
    }
    coords_l_out[p3 + 0] = pl0 * m_cfl[0] + pl1 * m_cfl[3] + pl2 * m_cfl[6] + b_cfl[0];
    coords_l_out[p3 + 1] = pl0 * m_cfl[1] + pl1 * m_cfl[4] + pl2 * m_cfl[7] + b_cfl[1];
    coords_l_out[p3 + 2] = pl0 * m_cfl[2] + pl1 * m_cfl[5] + pl2 * m_cfl[8] + b_cfl[2];

    coords_r_out[p3 + 0] = pr0 * m_cfl[0] + pr1 * m_cfl[3] + pr2 * m_cfl[6] + b_cfl[0];
    coords_r_out[p3 + 1] = pr0 * m_cfl[1] + pr1 * m_cfl[4] + pr2 * m_cfl[7] + b_cfl[1];
    coords_r_out[p3 + 2] = pr0 * m_cfl[2] + pr1 * m_cfl[5] + pr2 * m_cfl[8] + b_cfl[2];
}

inline float bspline_eval_padded_msl(
    device const float* c_vol,
    int nx, int ny, int nz,
    float cx, float cy, float cz
) {
    float ccx = clamp(cx, -0.5f, float(nx) - 0.5f - 1e-6f);
    float ccy = clamp(cy, -0.5f, float(ny) - 0.5f - 1e-6f);
    float ccz = clamp(cz, -0.5f, float(nz) - 0.5f - 1e-6f);
    int ix0 = int(floor(ccx));
    int iy0 = int(floor(ccy));
    int iz0 = int(floor(ccz));
    float tx = ccx - float(ix0), omx = 1.0f - tx;
    float ty = ccy - float(iy0), omy = 1.0f - ty;
    float tz = ccz - float(iz0), omz = 1.0f - tz;

    float wx0 = (omx * omx * omx) * (1.0f / 6.0f);
    float wx1 = (3.0f * tx * tx * tx - 6.0f * tx * tx + 4.0f) * (1.0f / 6.0f);
    float wx3 = (tx * tx * tx) * (1.0f / 6.0f);
    float wx2 = 1.0f - (wx0 + wx1 + wx3);

    float wy[4];
    wy[0] = (omy * omy * omy) * (1.0f / 6.0f);
    wy[1] = (3.0f * ty * ty * ty - 6.0f * ty * ty + 4.0f) * (1.0f / 6.0f);
    wy[3] = (ty * ty * ty) * (1.0f / 6.0f);
    wy[2] = 1.0f - (wy[0] + wy[1] + wy[3]);

    float wz[4];
    wz[0] = (omz * omz * omz) * (1.0f / 6.0f);
    wz[1] = (3.0f * tz * tz * tz - 6.0f * tz * tz + 4.0f) * (1.0f / 6.0f);
    wz[3] = (tz * tz * tz) * (1.0f / 6.0f);
    wz[2] = 1.0f - (wz[0] + wz[1] + wz[3]);

    int bx = clamp(ix0 + 1, 0, nx);
    int by = clamp(iy0 + 1, 0, ny);
    int bz = clamp(iz0 + 1, 0, nz);
    long px = long(nx + 4);
    long py = long(ny + 4);

    float acc_z = 0.0f;
    for (int dz = 0; dz < 4; ++dz) {
        long z_off = long(bz + dz) * py;
        float acc_y = 0.0f;
        for (int dy = 0; dy < 4; ++dy) {
            device const float* row = c_vol + (z_off + long(by + dy)) * px + long(bx);
            float sx = wx0 * row[0] + wx1 * row[1] + wx2 * row[2] + wx3 * row[3];
            acc_y += wy[dy] * sx;
        }
        acc_z += wz[dz] * acc_y;
    }
    return acc_z;
}

kernel void bspline_sample_cidx_3d(
    device const float* c_pad [[buffer(0)]],
    device const float* cidx [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* out_vals [[buffer(3)]],
    constant int4& dims0 [[buffer(4)]],
    constant int4& dims1 [[buffer(5)]],
    constant float4& cfg [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int p = int(gid.x);
    int row_bc = int(gid.y);
    int n_pts = dims0.x, b_sz = dims0.y, n_ch = dims0.z, flags = dims0.w;
    int nx = dims1.x, ny = dims1.y, nz = dims1.z;
    if (p >= n_pts || row_bc >= b_sz * n_ch) return;

    int b = row_bc / n_ch;
    bool cidx_bcast = (flags & 1) != 0;
    bool check_inside = (flags & 2) != 0;
    bool has_scale = (flags & 4) != 0;

    long cidx_off = (long(cidx_bcast ? 0 : b) * long(n_pts) + long(p)) * 3L;
    float cx = cidx[cidx_off + 0];
    float cy = cidx[cidx_off + 1];
    float cz = cidx[cidx_off + 2];

    long out_idx = long(row_bc) * long(n_pts) + long(p);
    if (check_inside) {
        bool inside = (cx >= -0.5f - 1e-5f && cx < float(nx) - 0.5f - 1e-5f &&
                       cy >= -0.5f - 1e-5f && cy < float(ny) - 0.5f - 1e-5f &&
                       cz >= -0.5f - 1e-5f && cz < float(nz) - 0.5f - 1e-5f);
        if (!inside) {
            out_vals[out_idx] = cfg.x * (has_scale ? scales[row_bc] : 1.0f);
            return;
        }
    }

    long pad_stride = long(nz + 4) * long(ny + 4) * long(nx + 4);
    float val = bspline_eval_padded_msl(c_pad + long(row_bc) * pad_stride, nx, ny, nz, cx, cy, cz);
    if (has_scale) val *= scales[row_bc];
    out_vals[out_idx] = val;
}

kernel void bspline_sample_affine_3d(
    device const float* c_pad [[buffer(0)]],
    device const float* m_idx [[buffer(1)]],
    device const float* scales [[buffer(2)]],
    device float* out_vals [[buffer(3)]],
    constant int4& dims0 [[buffer(4)]],
    constant int4& dims1 [[buffer(5)]],
    constant float4& cfg [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int q = int(gid.x);
    int b = int(gid.y);
    int rx = dims0.x, ry = dims0.y, rz = dims0.z, b_sz = dims0.w;
    int nx = dims1.x, ny = dims1.y, nz = dims1.z, flags = dims1.w;
    int n_vox = rx * ry * rz;
    if (q >= n_vox || b >= b_sz) return;

    int ix = q % rx;
    int rem = q / rx;
    int iy = rem % ry;
    int iz = rem / ry;

    device const float* m = m_idx + long(b) * 12L;
    float fx = float(ix), fy = float(iy), fz = float(iz);
    float cx = m[0] * fx + m[1] * fy + m[2] * fz + m[3];
    float cy = m[4] * fx + m[5] * fy + m[6] * fz + m[7];
    float cz = m[8] * fx + m[9] * fy + m[10] * fz + m[11];

    bool has_scale = (flags & 1) != 0;
    float sc = has_scale ? scales[b] : 1.0f;
    long out_idx = long(b) * long(n_vox) + long(q);
    bool inside = (cx >= -0.5f - 1e-5f && cx < float(nx) - 0.5f - 1e-5f &&
                   cy >= -0.5f - 1e-5f && cy < float(ny) - 0.5f - 1e-5f &&
                   cz >= -0.5f - 1e-5f && cz < float(nz) - 0.5f - 1e-5f);
    if (!inside) {
        out_vals[out_idx] = cfg.x * sc;
        return;
    }

    long pad_stride = long(nz + 4) * long(ny + 4) * long(nx + 4);
    float val = bspline_eval_padded_msl(c_pad + long(b) * pad_stride, nx, ny, nz, cx, cy, cz);
    out_vals[out_idx] = val * sc;
}

inline float r2_trilin_zeros_msl(
    device const float* vol,
    int nx, int ny, int nz,
    long plane,
    float ix, float iy, float iz
) {
    if (!(ix > -1.0f && ix < float(nx) && iy > -1.0f && iy < float(ny) && iz > -1.0f && iz < float(nz))) {
        return 0.0f;
    }
    int ix0 = int(floor(ix));
    int iy0 = int(floor(iy));
    int iz0 = int(floor(iz));
    float fx = ix - float(ix0), wx0 = 1.0f - fx;
    float fy = iy - float(iy0), wy0 = 1.0f - fy;
    float fz = iz - float(iz0), wz0 = 1.0f - fz;

    float acc_z = 0.0f;
    for (int dz = 0; dz < 2; ++dz) {
        int cz = iz0 + dz;
        if (cz < 0 || cz >= nz) continue;
        float wz = dz == 0 ? wz0 : fz;
        long z_off = long(cz) * plane;
        float acc_y = 0.0f;
        for (int dy = 0; dy < 2; ++dy) {
            int cy = iy0 + dy;
            if (cy < 0 || cy >= ny) continue;
            float wy = dy == 0 ? wy0 : fy;
            long yz_off = z_off + long(cy) * long(nx);
            float v0 = (ix0 >= 0 && ix0 < nx) ? vol[yz_off + ix0] : 0.0f;
            float v1 = ((ix0 + 1) >= 0 && (ix0 + 1) < nx) ? vol[yz_off + ix0 + 1] : 0.0f;
            acc_y += wy * (wx0 * v0 + fx * v1);
        }
        acc_z += wz * acc_y;
    }
    return acc_z;
}

inline void r2_trilin_point_grad_msl(
    device const float* vol,
    int nx, int ny, int nz,
    long plane,
    float ix, float iy, float iz,
    int need_val,
    thread float& out_v,
    thread float& out_gx,
    thread float& out_gy,
    thread float& out_gz
) {
    out_v = 0.0f;
    out_gx = 0.0f;
    out_gy = 0.0f;
    out_gz = 0.0f;
    if (!(ix > -1.0f && ix < float(nx) && iy > -1.0f && iy < float(ny) && iz > -1.0f && iz < float(nz))) {
        return;
    }
    int ix0 = int(floor(ix));
    int iy0 = int(floor(iy));
    int iz0 = int(floor(iz));
    float fx = ix - float(ix0), wx0 = 1.0f - fx;
    float fy = iy - float(iy0), wy0 = 1.0f - fy;
    float fz = iz - float(iz0), wz0 = 1.0f - fz;

    for (int dz = 0; dz < 2; ++dz) {
        int cz = iz0 + dz;
        if (cz < 0 || cz >= nz) continue;
        float wz = dz == 0 ? wz0 : fz;
        long z_off = long(cz) * plane;
        for (int dy = 0; dy < 2; ++dy) {
            int cy = iy0 + dy;
            if (cy < 0 || cy >= ny) continue;
            float wyz = wz * (dy == 0 ? wy0 : fy);
            long yz_off = z_off + long(cy) * long(nx);
            for (int dx = 0; dx < 2; ++dx) {
                int cx = ix0 + dx;
                if (cx < 0 || cx >= nx) continue;
                float w = wyz * (dx == 0 ? wx0 : fx);
                long idx = yz_off + long(cx);
                float v_c = vol[idx];
                if (need_val != 0) {
                    out_v += w * v_c;
                }
                float gx = 0.0f;
                if (nx > 1) {
                    gx = (cx == 0) ? (vol[idx + 1] - v_c)
                                   : ((cx == nx - 1) ? (v_c - vol[idx - 1])
                                                     : 0.5f * (vol[idx + 1] - vol[idx - 1]));
                }
                float gy = 0.0f;
                if (ny > 1) {
                    gy = (cy == 0) ? (vol[idx + nx] - v_c)
                                   : ((cy == ny - 1) ? (v_c - vol[idx - nx])
                                                     : 0.5f * (vol[idx + nx] - vol[idx - nx]));
                }
                float gz = 0.0f;
                if (nz > 1) {
                    gz = (cz == 0) ? (vol[idx + plane] - v_c)
                                   : ((cz == nz - 1) ? (v_c - vol[idx - plane])
                                                     : 0.5f * (vol[idx + plane] - vol[idx - plane]));
                }
                out_gx += w * gx;
                out_gy += w * gy;
                out_gz += w * gz;
            }
        }
    }
}

inline void r2_trilin_exact_val_grad_msl(
    device const float* vol,
    int nx, int ny, int nz,
    long plane,
    float ix, float iy, float iz,
    thread float& out_v,
    thread float& out_gx,
    thread float& out_gy,
    thread float& out_gz
) {
    out_v = 0.0f;
    out_gx = 0.0f;
    out_gy = 0.0f;
    out_gz = 0.0f;
    if (!(ix > -1.0f && ix < float(nx) && iy > -1.0f && iy < float(ny) && iz > -1.0f && iz < float(nz))) {
        return;
    }
    int ix0 = int(floor(ix));
    int iy0 = int(floor(iy));
    int iz0 = int(floor(iz));
    float fx = ix - float(ix0), wx0 = 1.0f - fx;
    float fy = iy - float(iy0), wy0 = 1.0f - fy;
    float fz = iz - float(iz0), wz0 = 1.0f - fz;

    bool x0_ok = (ix0 >= 0 && ix0 < nx), x1_ok = (ix0 + 1 >= 0 && ix0 + 1 < nx);
    bool y0_ok = (iy0 >= 0 && iy0 < ny), y1_ok = (iy0 + 1 >= 0 && iy0 + 1 < ny);
    bool z0_ok = (iz0 >= 0 && iz0 < nz), z1_ok = (iz0 + 1 >= 0 && iz0 + 1 < nz);
    long z0_off = long(iz0) * plane;
    long z1_off = z0_off + plane;
    long y0_off = long(iy0) * long(nx);
    long y1_off = y0_off + long(nx);
    int ix1 = ix0 + 1;

    float v000 = (z0_ok && y0_ok && x0_ok) ? vol[z0_off + y0_off + ix0] : 0.0f;
    float v100 = (z0_ok && y0_ok && x1_ok) ? vol[z0_off + y0_off + ix1] : 0.0f;
    float v010 = (z0_ok && y1_ok && x0_ok) ? vol[z0_off + y1_off + ix0] : 0.0f;
    float v110 = (z0_ok && y1_ok && x1_ok) ? vol[z0_off + y1_off + ix1] : 0.0f;
    float v001 = (z1_ok && y0_ok && x0_ok) ? vol[z1_off + y0_off + ix0] : 0.0f;
    float v101 = (z1_ok && y0_ok && x1_ok) ? vol[z1_off + y0_off + ix1] : 0.0f;
    float v011 = (z1_ok && y1_ok && x0_ok) ? vol[z1_off + y1_off + ix0] : 0.0f;
    float v111 = (z1_ok && y1_ok && x1_ok) ? vol[z1_off + y1_off + ix1] : 0.0f;

    float c00 = wx0 * v000 + fx * v100;
    float c10 = wx0 * v010 + fx * v110;
    float c01 = wx0 * v001 + fx * v101;
    float c11 = wx0 * v011 + fx * v111;
    float c0 = wy0 * c00 + fy * c10;
    float c1 = wy0 * c01 + fy * c11;
    out_v = wz0 * c0 + fz * c1;
    out_gx = wz0 * (wy0 * (v100 - v000) + fy * (v110 - v010))
           + fz  * (wy0 * (v101 - v001) + fy * (v111 - v011));
    out_gy = wz0 * (c10 - c00) + fz * (c11 - c01);
    out_gz = c1 - c0;
}

kernel void rigid_sample_pts_fwd_3d(
    device const float* mov [[buffer(0)]],
    device const float* xc [[buffer(1)]],
    device const float* a_mat [[buffer(2)]],
    device const float* c_vec [[buffer(3)]],
    device const float* scale_q [[buffer(4)]],
    device float* out_vals [[buffer(5)]],
    constant int4& dims0 [[buffer(6)]],
    constant int4& dims1 [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]]
) {
    int p = int(gid.x);
    int q = int(gid.y);
    int n_pts = dims0.x, b_mov = dims0.y, m_poses = dims0.z, flags = dims0.w;
    int nx = dims1.x, ny = dims1.y, nz = dims1.z;
    int q_tot = b_mov * m_poses;
    if (p >= n_pts || q >= q_tot) return;

    int b = q / m_poses;
    long x_off = long(p) * 3L;
    float x0 = xc[x_off + 0], x1 = xc[x_off + 1], x2 = xc[x_off + 2];

    device const float* am = a_mat + long(q) * 9L;
    device const float* cv = c_vec + long(q) * 3L;
    float ix = am[0] * x0 + am[1] * x1 + am[2] * x2 + cv[0];
    float iy = am[3] * x0 + am[4] * x1 + am[5] * x2 + cv[1];
    float iz = am[6] * x0 + am[7] * x1 + am[8] * x2 + cv[2];

    long plane = long(ny) * long(nx);
    long vol_stride = long(nz) * plane;
    float val = r2_trilin_zeros_msl(mov + long(b) * vol_stride, nx, ny, nz, plane, ix, iy, iz);
    if ((flags & 1) != 0) {
        val *= scale_q[q];
    }
    out_vals[long(q) * long(n_pts) + long(p)] = val;
}

kernel void rigid_sample_pts_bwd_3d(
    device const float* mov [[buffer(0)]],
    device const float* xc [[buffer(1)]],
    device const float* a_mat [[buffer(2)]],
    device const float* c_vec [[buffer(3)]],
    device const float* scale_q [[buffer(4)]],
    device const float* grad_out [[buffer(5)]],
    device float* out_blk [[buffer(6)]],
    constant int4& dims0 [[buffer(7)]],
    constant int4& dims1 [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint tid_u [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem[8 * 13];
    int n_pts = dims0.x, b_mov = dims0.y, m_poses = dims0.z, n_blk = dims0.w;
    int nx = dims1.x, ny = dims1.y, nz = dims1.z, flags = dims1.w;
    int q_tot = b_mov * m_poses;
    int blk = int(tgid.x);
    int q = int(tgid.y);
    int tid = int(tid_u);
    if (blk >= n_blk || q >= q_tot) return;

    int b = q / m_poses;
    int has_scale = (flags & 1) != 0;
    int need_dscale = (flags & 2) != 0;
    float sc = has_scale ? scale_q[q] : 1.0f;

    device const float* am = a_mat + long(q) * 9L;
    device const float* cv = c_vec + long(q) * 3L;
    float a0 = am[0], a1 = am[1], a2 = am[2], c0 = cv[0];
    float a3 = am[3], a4 = am[4], a5 = am[5], c1 = cv[1];
    float a6 = am[6], a7 = am[7], a8 = am[8], c2 = cv[2];

    long plane = long(ny) * long(nx);
    long vol_stride = long(nz) * plane;
    device const float* vol = mov + long(b) * vol_stride;
    device const float* go_row = grad_out + long(q) * long(n_pts);

    float acc[13];
    for (int k = 0; k < 13; ++k) acc[k] = 0.0f;

    int stride = n_blk * 256;
    for (int p = blk * 256 + tid; p < n_pts; p += stride) {
        float go = go_row[p];
        if (go == 0.0f) continue;
        long x_off = long(p) * 3L;
        float x0 = xc[x_off + 0], x1 = xc[x_off + 1], x2 = xc[x_off + 2];
        float ix = a0 * x0 + a1 * x1 + a2 * x2 + c0;
        float iy = a3 * x0 + a4 * x1 + a5 * x2 + c1;
        float iz = a6 * x0 + a7 * x1 + a8 * x2 + c2;
        float v_raw = 0.0f, gx = 0.0f, gy = 0.0f, gz = 0.0f;
        r2_trilin_point_grad_msl(vol, nx, ny, nz, plane, ix, iy, iz, need_dscale, v_raw, gx, gy, gz);
        float gs = go * sc;
        float dix = gs * gx, diy = gs * gy, diz = gs * gz;
        acc[0] += dix * x0; acc[1] += dix * x1; acc[2] += dix * x2;
        acc[3] += diy * x0; acc[4] += diy * x1; acc[5] += diy * x2;
        acc[6] += diz * x0; acc[7] += diz * x1; acc[8] += diz * x2;
        acc[9] += dix; acc[10] += diy; acc[11] += diz;
        if (need_dscale) {
            acc[12] += go * v_raw;
        }
    }

    for (int k = 0; k < 13; ++k) {
        acc[k] = simd_sum(acc[k]);
    }
    if (simd_lane == 0 && simd_id < 8) {
        for (int k = 0; k < 13; ++k) {
            smem[simd_id * 13 + k] = acc[k];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 13) {
        float s = 0.0f;
        for (int sg = 0; sg < 8; ++sg) {
            s += smem[sg * 13 + tid];
        }
        out_blk[(long(q) * long(n_blk) + long(blk)) * 13L + long(tid)] = s;
    }
}

kernel void rigid_sample_parzen_joint_hist_3d(
    device const float* mov [[buffer(0)]],
    device const float* xc [[buffer(1)]],
    device const float* a_mat [[buffer(2)]],
    device const float* c_vec [[buffer(3)]],
    device const float* scale_q [[buffer(4)]],
    device const float* inv_span2_b [[buffer(5)]],
    device const int* fi_idx4 [[buffer(6)]],
    device const float* fi_w4 [[buffer(7)]],
    device const float* pt_weights [[buffer(8)]],
    device float* joint_blocks [[buffer(9)]],
    device float* ov_blocks [[buffer(10)]],
    constant int4& dims0 [[buffer(11)]],
    constant int4& dims1 [[buffer(12)]],
    constant float4& cfg0 [[buffer(13)]],
    constant float4& cfg1 [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 num_tg [[threadgroups_per_grid]],
    uint tid_u [[thread_index_in_threadgroup]]
) {
    threadgroup float shist[4096];
    threadgroup uchar s_valid[64];
    threadgroup ushort4 s_mb[64];
    threadgroup float4 s_mw[64];
    threadgroup ushort4 s_fi[64];
    threadgroup float4 s_fw[64];
    threadgroup float s_ov_in[64];
    threadgroup float s_ov_oob[64];

    int n_pts = dims0.x, b_mov = dims0.y, m_poses = dims0.z, block_sz = dims0.w;
    int nx = dims1.x, ny = dims1.y, nz = dims1.z;
    int k_bins = dims1.w & 0xFFFF;
    int flags = (dims1.w >> 16) & 0xFF;
    int n_blocks = (n_pts + block_sz - 1) / block_sz;
    int blk = int(tgid.x);
    int tid = int(tid_u);
    if (blk >= n_blocks || k_bins > 64) return;

    float min_v = cfg0.x, max_v = cfg0.y, scale_bin = cfg0.z, pad = cfg0.w;
    float lo = cfg1.x;
    bool per_frame_fi = (flags & 1) != 0;
    bool has_pw = (flags & 2) != 0;
    bool pw_bcast = (flags & 4) != 0;
    bool has_scale = (flags & 8) != 0;
    bool want_ov = (flags & 16) != 0;

    int q_tot = b_mov * m_poses;
    int kk = k_bins * k_bins;
    int s_start = blk * block_sz;
    int s_end = min(s_start + block_sz, n_pts);
    long plane = long(ny) * long(nx);
    long vol_stride = long(nz) * plane;
    float inv_nxm1 = (nx > 1) ? (2.0f / float(nx - 1)) : 0.0f;
    float inv_nym1 = (ny > 1) ? (2.0f / float(ny - 1)) : 0.0f;
    float inv_nzm1 = (nz > 1) ? (2.0f / float(nz - 1)) : 0.0f;

    for (int q = int(tgid.y); q < q_tot; q += int(num_tg.y)) {
        for (int idx = tid; idx < kk; idx += 64) {
            shist[idx] = 0.0f;
        }
        float b_ov_in = 0.0f;
        float b_ov_oob = 0.0f;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        int b = q / m_poses;
        device const float* vol = mov + long(b) * vol_stride;
        device const float* am = a_mat + long(q) * 9L;
        device const float* cv = c_vec + long(q) * 3L;
        float a0 = am[0], a1 = am[1], a2 = am[2], c0 = cv[0];
        float a3 = am[3], a4 = am[4], a5 = am[5], c1 = cv[1];
        float a6 = am[6], a7 = am[7], a8 = am[8], c2 = cv[2];
        float sc = has_scale ? scale_q[q] : 1.0f;
        float inv_span2 = inv_span2_b[b];
        long fi_base = per_frame_fi ? (long(b) * long(n_pts) * 4L) : 0L;
        long pw_base = (has_pw && !pw_bcast) ? (long(b) * long(n_pts)) : 0L;

        for (int tile_s = s_start; tile_s < s_end; tile_s += 64) {
            int tile_len = min(64, s_end - tile_s);
            if (tid < tile_len) {
                int s = tile_s + tid;
                long x_off = long(s) * 3L;
                float x0 = xc[x_off + 0], x1 = xc[x_off + 1], x2 = xc[x_off + 2];
                float ix = a0 * x0 + a1 * x1 + a2 * x2 + c0;
                float iy = a3 * x0 + a4 * x1 + a5 * x2 + c1;
                float iz = a6 * x0 + a7 * x1 + a8 * x2 + c2;
                float val = r2_trilin_zeros_msl(vol, nx, ny, nz, plane, ix, iy, iz);
                if (has_scale) {
                    val *= sc;
                }
                if (want_ov) {
                    float yx = ix * inv_nxm1 - 1.0f;
                    float yy = iy * inv_nym1 - 1.0f;
                    float yz = iz * inv_nzm1 - 1.0f;
                    float may = fmax(fabs(yx), fmax(fabs(yy), fabs(yz)));
                    s_ov_in[tid] = 1.0f / (1.0f + exp(-20.0f * (1.02f - may)));
                    s_ov_oob[tid] = fmax(may - 1.0f, 0.0f);
                }
                float raw_x = (val - lo) * inv_span2 - 1.0f;
                float pw = has_pw ? pt_weights[pw_base + s] : 1.0f;
                if (!isfinite(raw_x) || pw == 0.0f) {
                    s_valid[tid] = 0;
                } else {
                    s_valid[tid] = 1;
                    float v_clean = clamp(raw_x, min_v, max_v);
                    float u = pad + (v_clean - min_v) * scale_bin;
                    int k0 = int(floor(u));
                    float d = u - float(k0);
                    float omd = 1.0f - d;

                    s_mb[tid] = ushort4(
                        ushort(clamp(k0 - 1, 0, k_bins - 1)),
                        ushort(clamp(k0,     0, k_bins - 1)),
                        ushort(clamp(k0 + 1, 0, k_bins - 1)),
                        ushort(clamp(k0 + 2, 0, k_bins - 1))
                    );
                    s_mw[tid] = float4(
                        (1.0f / 6.0f) * omd * omd * omd,
                        (2.0f / 3.0f) - d * d + 0.5f * d * d * d,
                        (1.0f / 6.0f) + 0.5f * d + 0.5f * d * d - 0.5f * d * d * d,
                        (1.0f / 6.0f) * d * d * d
                    );
                    device const int* f_i = fi_idx4 + fi_base + long(s) * 4L;
                    device const float* f_w = fi_w4 + fi_base + long(s) * 4L;
                    s_fi[tid] = ushort4(ushort(f_i[0]), ushort(f_i[1]), ushort(f_i[2]), ushort(f_i[3]));
                    s_fw[tid] = float4(f_w[0] * pw, f_w[1] * pw, f_w[2] * pw, f_w[3] * pw);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid < k_bins) {
                ushort row_u = ushort(tid);
                threadgroup float* row_p = shist + tid * k_bins;
                for (int t = 0; t < tile_len; ++t) {
                    if (s_valid[t] == 0) continue;
                    ushort4 mb_t = s_mb[t];
                    if (mb_t.x != row_u && mb_t.y != row_u && mb_t.z != row_u && mb_t.w != row_u) continue;
                    float4 mw_t = s_mw[t];
                    ushort4 fi_t = s_fi[t];
                    float4 fw_t = s_fw[t];
                    if (mb_t.x == row_u) {
                        row_p[fi_t.x] += mw_t.x * fw_t.x;
                        row_p[fi_t.y] += mw_t.x * fw_t.y;
                        row_p[fi_t.z] += mw_t.x * fw_t.z;
                        row_p[fi_t.w] += mw_t.x * fw_t.w;
                    }
                    if (mb_t.y == row_u) {
                        row_p[fi_t.x] += mw_t.y * fw_t.x;
                        row_p[fi_t.y] += mw_t.y * fw_t.y;
                        row_p[fi_t.z] += mw_t.y * fw_t.z;
                        row_p[fi_t.w] += mw_t.y * fw_t.w;
                    }
                    if (mb_t.z == row_u) {
                        row_p[fi_t.x] += mw_t.z * fw_t.x;
                        row_p[fi_t.y] += mw_t.z * fw_t.y;
                        row_p[fi_t.z] += mw_t.z * fw_t.z;
                        row_p[fi_t.w] += mw_t.z * fw_t.w;
                    }
                    if (mb_t.w == row_u) {
                        row_p[fi_t.x] += mw_t.w * fw_t.x;
                        row_p[fi_t.y] += mw_t.w * fw_t.y;
                        row_p[fi_t.z] += mw_t.w * fw_t.z;
                        row_p[fi_t.w] += mw_t.w * fw_t.w;
                    }
                }
            }
            if (want_ov) {
                if (tid == 0) {
                    for (int t = 0; t < tile_len; ++t) b_ov_in += s_ov_in[t];
                }
                if (tid == 1) {
                    for (int t = 0; t < tile_len; ++t) b_ov_oob += s_ov_oob[t];
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        device float* h_out = joint_blocks + (long(q) * long(n_blocks) + long(blk)) * long(kk);
        for (int idx = tid; idx < kk; idx += 64) {
            h_out[idx] = shist[idx];
        }
        if (want_ov) {
            long ov_base = (long(q) * long(n_blocks) + long(blk)) * 2L;
            if (tid == 0) ov_blocks[ov_base + 0L] = b_ov_in;
            if (tid == 1) ov_blocks[ov_base + 1L] = b_ov_oob;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void rigid_sample_mattes_mi_bwd_3d(
    device const float* mov [[buffer(0)]],
    device const float* xc [[buffer(1)]],
    device const float* a_mat [[buffer(2)]],
    device const float* c_vec [[buffer(3)]],
    device const float* scale_q [[buffer(4)]],
    device const float* inv_span2_b [[buffer(5)]],
    device const int* fi_idx4 [[buffer(6)]],
    device const float* fi_w4 [[buffer(7)]],
    device const float* pt_weights [[buffer(8)]],
    device const float* m_mat [[buffer(9)]],
    device float* out_blk [[buffer(10)]],
    constant int4& dims0 [[buffer(11)]],
    constant int4& dims1 [[buffer(12)]],
    constant float4& cfg0 [[buffer(13)]],
    constant float4& cfg1 [[buffer(14)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 num_tg [[threadgroups_per_grid]],
    uint tid_u [[thread_index_in_threadgroup]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id [[simdgroup_index_in_threadgroup]]
) {
    threadgroup float smem[8 * 13];
    int n_pts = dims0.x, b_mov = dims0.y, m_poses = dims0.z, n_blk = dims0.w;
    int nx = dims1.x, ny = dims1.y, nz = dims1.z;
    int k_bins = dims1.w & 0xFFFF;
    int flags = (dims1.w >> 16) & 0xFF;
    int q_tot = b_mov * m_poses;
    int blk = int(tgid.x);
    int tid = int(tid_u);
    if (blk >= n_blk) return;

    bool per_frame_fi = (flags & 1) != 0;
    bool has_pw = (flags & 2) != 0;
    bool pw_bcast = (flags & 4) != 0;
    bool has_scale = (flags & 8) != 0;
    bool need_dscale = (flags & 16) != 0;
    bool exact_grad = (flags & 32) != 0;
    float min_v = cfg0.x, max_v = cfg0.y, scale_bin = cfg0.z, pad = cfg0.w;
    float lo = cfg1.x;
    int kk = k_bins * k_bins;
    long plane = long(ny) * long(nx);
    long vol_stride = long(nz) * plane;
    int stride = n_blk * 256;

    for (int q = int(tgid.y); q < q_tot; q += int(num_tg.y)) {
        int b = q / m_poses;
        float sc = has_scale ? scale_q[q] : 1.0f;
        float inv_span2 = inv_span2_b[b];
        device const float* am = a_mat + long(q) * 9L;
        device const float* cv = c_vec + long(q) * 3L;
        float a0 = am[0], a1 = am[1], a2 = am[2], c0 = cv[0];
        float a3 = am[3], a4 = am[4], a5 = am[5], c1 = cv[1];
        float a6 = am[6], a7 = am[7], a8 = am[8], c2 = cv[2];

        device const float* vol = mov + long(b) * vol_stride;
        long fi_base = per_frame_fi ? long(b) * long(n_pts) * 4L : 0L;
        long pw_base = (!has_pw || pw_bcast) ? 0L : long(b) * long(n_pts);
        device const float* m_row = m_mat + long(q) * long(kk);

        float acc[13];
        for (int k = 0; k < 13; ++k) acc[k] = 0.0f;

        for (int p = blk * 256 + tid; p < n_pts; p += stride) {
            float pw = has_pw ? pt_weights[pw_base + long(p)] : 1.0f;
            if (pw == 0.0f) continue;
            long x_off = long(p) * 3L;
            float x0 = xc[x_off + 0], x1 = xc[x_off + 1], x2 = xc[x_off + 2];
            float ix = a0 * x0 + a1 * x1 + a2 * x2 + c0;
            float iy = a3 * x0 + a4 * x1 + a5 * x2 + c1;
            float iz = a6 * x0 + a7 * x1 + a8 * x2 + c2;
            float v_raw = 0.0f, gx = 0.0f, gy = 0.0f, gz = 0.0f;
            if (exact_grad) {
                r2_trilin_exact_val_grad_msl(vol, nx, ny, nz, plane, ix, iy, iz, v_raw, gx, gy, gz);
            } else {
                r2_trilin_point_grad_msl(vol, nx, ny, nz, plane, ix, iy, iz, 1, v_raw, gx, gy, gz);
            }
            float val = has_scale ? (v_raw * sc) : v_raw;
            float raw_x = (val - lo) * inv_span2 - 1.0f;
            if (!isfinite(raw_x) || raw_x < min_v || raw_x > max_v) continue;

            float u = pad + (raw_x - min_v) * scale_bin;
            int k0 = int(floor(u));
            float d = u - float(k0);
            float omd = 1.0f - d;

            int mb0 = clamp(k0 - 1, 0, k_bins - 1);
            int mb1 = clamp(k0,     0, k_bins - 1);
            int mb2 = clamp(k0 + 1, 0, k_bins - 1);
            int mb3 = clamp(k0 + 2, 0, k_bins - 1);

            float dw0 = -0.5f * omd * omd;
            float dw1 = -2.0f * d + 1.5f * d * d;
            float dw2 = 0.5f + d - 1.5f * d * d;
            float dw3 = 0.5f * d * d;

            device const int* f_i = fi_idx4 + fi_base + long(p) * 4L;
            device const float* f_w = fi_w4 + fi_base + long(p) * 4L;
            int j0 = f_i[0], j1 = f_i[1], j2 = f_i[2], j3 = f_i[3];
            float w0 = f_w[0], w1 = f_w[1], w2 = f_w[2], w3 = f_w[3];

            float s0 = m_row[mb0 * k_bins + j0] * w0 + m_row[mb0 * k_bins + j1] * w1
                     + m_row[mb0 * k_bins + j2] * w2 + m_row[mb0 * k_bins + j3] * w3;
            float s1 = m_row[mb1 * k_bins + j0] * w0 + m_row[mb1 * k_bins + j1] * w1
                     + m_row[mb1 * k_bins + j2] * w2 + m_row[mb1 * k_bins + j3] * w3;
            float s2 = m_row[mb2 * k_bins + j0] * w0 + m_row[mb2 * k_bins + j1] * w1
                     + m_row[mb2 * k_bins + j2] * w2 + m_row[mb2 * k_bins + j3] * w3;
            float s3 = m_row[mb3 * k_bins + j0] * w0 + m_row[mb3 * k_bins + j1] * w1
                     + m_row[mb3 * k_bins + j2] * w2 + m_row[mb3 * k_bins + j3] * w3;

            float go = (dw0 * s0 + dw1 * s1 + dw2 * s2 + dw3 * s3) * scale_bin * pw * inv_span2;
            float gs = go * sc;
            float dix = gs * gx, diy = gs * gy, diz = gs * gz;
            acc[0] += dix * x0; acc[1] += dix * x1; acc[2] += dix * x2;
            acc[3] += diy * x0; acc[4] += diy * x1; acc[5] += diy * x2;
            acc[6] += diz * x0; acc[7] += diz * x1; acc[8] += diz * x2;
            acc[9] += dix; acc[10] += diy; acc[11] += diz;
            if (need_dscale) {
                acc[12] += go * v_raw;
            }
        }

        for (int k = 0; k < 13; ++k) {
            acc[k] = simd_sum(acc[k]);
        }
        if (simd_lane == 0 && simd_id < 8) {
            for (int k = 0; k < 13; ++k) {
                smem[simd_id * 13 + k] = acc[k];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 13) {
            float s = 0.0f;
            for (int sg = 0; sg < 8; ++sg) {
                s += smem[sg * 13 + tid];
            }
            out_blk[(long(q) * long(n_blk) + long(blk)) * 13L + long(tid)] = s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""

_CUDA_R2_3D = r"""
__device__ inline int r2_clamp_i(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);
}

__device__ inline unsigned int r2_f2u(float f) {
    union { float f; unsigned int u; } cvt;
    cvt.f = f;
    return cvt.u;
}

__device__ inline float r2_u2f(unsigned int u) {
    union { unsigned int u; float f; } cvt;
    cvt.u = u;
    return cvt.f;
}

__device__ inline bool r2_isfinite_f32(float f) {
    return (r2_f2u(f) & 0x7F800000u) != 0x7F800000u;
}

__device__ inline unsigned int r2_atomic_add_u32(unsigned int* p, unsigned int v) {
#ifdef __CUDACC__
    return atomicAdd(p, v);
#else
    return __atomic_fetch_add(p, v, __ATOMIC_RELAXED);
#endif
}

__device__ inline void r2_atomic_max_u32(unsigned int* p, unsigned int v) {
#ifdef __CUDACC__
    atomicMax(p, v);
#else
    unsigned int cur = __atomic_load_n(p, __ATOMIC_RELAXED);
    while (cur < v && !__atomic_compare_exchange_n(p, &cur, v, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
#endif
}

__device__ inline void r2_q64_shifts_cu(unsigned int mb, float& s1_f, float& s2_f) {
    int biased_exp = (int)((mb >> 23) & 0xFFu);
    int exp_m = (biased_exp == 0) ? -125 : (biased_exp - 126);
    int shift = 38 - exp_m;
    int s1 = r2_clamp_i(shift, -120, 120);
    int s2 = r2_clamp_i(shift - s1, -120, 120);
    s1_f = r2_u2f((unsigned int)(s1 + 127) << 23);
    s2_f = r2_u2f((unsigned int)(s2 + 127) << 23);
}

__device__ inline void r2_q64_add_scalar_cu(unsigned int* lo_hi, long long scalar_idx, float val, float s1_f, float s2_f) {
    if (val == 0.0f || !r2_isfinite_f32(val)) return;
    long long q = (long long)rintf((val * s1_f) * s2_f);
    unsigned long long uq = (unsigned long long)q;
    if (uq == 0ull) return;
    unsigned int lo_p = (unsigned int)(uq & 0xFFFFFFFFull);
    unsigned int hi_p = (unsigned int)(uq >> 32);
    long long base = scalar_idx * 2LL;
    unsigned int old_lo = r2_atomic_add_u32(lo_hi + base, lo_p);
    unsigned int carry = ((old_lo + lo_p) < old_lo) ? 1u : 0u;
    unsigned int hi_add = hi_p + carry;
    if (hi_add != 0u) {
        r2_atomic_add_u32(lo_hi + base + 1LL, hi_add);
    }
}

extern "C" __global__ void dd_chord_sa_fwd_3d(
    const float* __restrict__ d_other,
    const float* __restrict__ base_sum,
    const float* __restrict__ in_sa,
    const int* __restrict__ a_sa,
    const float* __restrict__ w_sa,
    const float* __restrict__ err_mat,
    float* __restrict__ out_norm,
    float* __restrict__ out_ds,
    int n_sa,
    int k_other,
    int save_ds
) {
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n_sa; q += gridDim.x * blockDim.x) {
        float dux = 0.0f, duy = 0.0f, duz = 0.0f;
        if (k_other > 0) {
            const int* ap = a_sa + (long long)q * 8LL;
            const float* wp = w_sa + (long long)q * 8LL;
            for (int c = 0; c < 8; ++c) {
                int ai = ap[c];
                if (ai >= 0 && ai < k_other) {
                    float w = wp[c];
                    long long o3 = (long long)ai * 3LL;
                    dux += w * d_other[o3 + 0];
                    duy += w * d_other[o3 + 1];
                    duz += w * d_other[o3 + 2];
                }
            }
        }
        long long q3 = (long long)q * 3LL;
        float sx = base_sum[q3 + 0] + dux;
        float sy = base_sum[q3 + 1] + duy;
        float sz = base_sum[q3 + 2] + duz;

        float r0 = sx * err_mat[0] + sy * err_mat[3] + sz * err_mat[6];
        float r1 = sx * err_mat[1] + sy * err_mat[4] + sz * err_mat[7];
        float r2 = sx * err_mat[2] + sy * err_mat[5] + sz * err_mat[8];
        float nrm = sqrtf(r0 * r0 + r1 * r1 + r2 * r2 + 1e-12f);
        float inv_m = in_sa[q];
        out_norm[q] = (nrm - 1e-6f) * inv_m;
        if (save_ds != 0) {
            float sc = inv_m / nrm;
            float gr0 = r0 * sc, gr1 = r1 * sc, gr2 = r2 * sc;
            out_ds[q3 + 0] = gr0 * err_mat[0] + gr1 * err_mat[1] + gr2 * err_mat[2];
            out_ds[q3 + 1] = gr0 * err_mat[3] + gr1 * err_mat[4] + gr2 * err_mat[5];
            out_ds[q3 + 2] = gr0 * err_mat[6] + gr1 * err_mat[7] + gr2 * err_mat[8];
        }
    }
}

extern "C" __global__ void dd_chord_sa_bwd_q64_3d(
    const float* __restrict__ grad_out,
    const float* __restrict__ ds_saved,
    const int* __restrict__ a_sa,
    const float* __restrict__ w_sa,
    unsigned int* __restrict__ max_bits,
    const unsigned int* __restrict__ max_bits_ro,
    unsigned int* __restrict__ lo_hi,
    int n_sa,
    int k_other,
    int mode
) {
    float s1_f = 0.0f, s2_f = 0.0f;
    if (mode == 1) {
        unsigned int mb = max_bits_ro[0];
        if (mb == 0u) return;
        r2_q64_shifts_cu(mb, s1_f, s2_f);
    }
    float m_loc = 0.0f;
    for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n_sa; q += gridDim.x * blockDim.x) {
        if (k_other <= 0) continue;
        float go = grad_out[q];
        if (go == 0.0f) continue;
        long long q3 = (long long)q * 3LL;
        float gx = go * ds_saved[q3 + 0];
        float gy = go * ds_saved[q3 + 1];
        float gz = go * ds_saved[q3 + 2];
        const int* ap = a_sa + (long long)q * 8LL;
        const float* wp = w_sa + (long long)q * 8LL;
        if (mode == 0) {
            float gm = fmaxf(fabsf(gx), fmaxf(fabsf(gy), fabsf(gz)));
            for (int c = 0; c < 8; ++c) {
                int ai = ap[c];
                if (ai >= 0 && ai < k_other) {
                    m_loc = fmaxf(m_loc, gm * fabsf(wp[c]));
                }
            }
        } else {
            for (int c = 0; c < 8; ++c) {
                int ai = ap[c];
                if (ai >= 0 && ai < k_other) {
                    float w = wp[c];
                    long long base_s = (long long)ai * 3LL;
                    r2_q64_add_scalar_cu(lo_hi, base_s + 0LL, gx * w, s1_f, s2_f);
                    r2_q64_add_scalar_cu(lo_hi, base_s + 1LL, gy * w, s1_f, s2_f);
                    r2_q64_add_scalar_cu(lo_hi, base_s + 2LL, gz * w, s1_f, s2_f);
                }
            }
        }
    }
    if (mode == 0) {
#ifdef __CUDACC__
        for (int offset = 16; offset > 0; offset >>= 1) {
            m_loc = fmaxf(m_loc, __shfl_down_sync(0xffffffffu, m_loc, offset));
        }
        if ((threadIdx.x & 31) == 0 && m_loc > 0.0f) r2_atomic_max_u32(max_bits, r2_f2u(m_loc));
#else
        if (m_loc > 0.0f) r2_atomic_max_u32(max_bits, r2_f2u(m_loc));
#endif
    }
}

extern "C" __global__ void dd_hinge_stats_2d(
    const float* __restrict__ x,
    const float* __restrict__ thr,
    float* __restrict__ out_blocks,
    int n_elem,
    int b_rows,
    int flags,
    int n_blocks
) {
    __shared__ float sm_max[256];
    __shared__ float sm_s1[256];
    __shared__ float sm_s2[256];
    __shared__ float sm_min[256];
    int blk = blockIdx.x, row = blockIdx.y, tid = threadIdx.x, bdim = blockDim.x;
    if (row >= b_rows || blk >= n_blocks || bdim > 256) return;
    bool lower = (flags & 1) != 0;
    bool thr_elem = (flags & 2) != 0;
    float thr_s = thr_elem ? 0.0f : thr[row];

    int start = blk * 256;
    int end = start + 256 < n_elem ? start + 256 : n_elem;
    float vmax = 0.0f, s1 = 0.0f, s2 = 0.0f, xmin = 3.402823466e+38f;
    for (int idx = start + tid; idx < end; idx += bdim) {
        long long off = (long long)row * n_elem + idx;
        float xv = x[off];
        xmin = fminf(xmin, xv);
        float tv = thr_elem ? thr[off] : thr_s;
        float v = fmaxf(lower ? (tv - xv) : (xv - tv), 0.0f);
        vmax = fmaxf(vmax, v);
        s1 += v;
        s2 += v * v;
    }
    sm_max[tid] = vmax;
    sm_s1[tid] = s1;
    sm_s2[tid] = s2;
    sm_min[tid] = xmin;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            sm_max[tid] = fmaxf(sm_max[tid], sm_max[tid + s]);
            sm_s1[tid] += sm_s1[tid + s];
            sm_s2[tid] += sm_s2[tid + s];
            sm_min[tid] = fminf(sm_min[tid], sm_min[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        long long bo = ((long long)row * n_blocks + blk) * 4LL;
        out_blocks[bo + 0] = sm_max[0];
        out_blocks[bo + 1] = sm_s1[0];
        out_blocks[bo + 2] = sm_s2[0];
        out_blocks[bo + 3] = sm_min[0];
    }
}

extern "C" __global__ void dd_hinge_exp_2d(
    const float* __restrict__ x,
    const float* __restrict__ thr,
    const float* __restrict__ vmax_row,
    float* __restrict__ out_exp_blocks,
    int n_elem,
    int b_rows,
    int flags,
    int n_blocks,
    double beta_d
) {
    __shared__ float sm_e[256];
    int blk = blockIdx.x, row = blockIdx.y, tid = threadIdx.x, bdim = blockDim.x;
    if (row >= b_rows || blk >= n_blocks || bdim > 256) return;
    float vm = vmax_row[row];
    if (vm <= 0.0f) {
        if (tid == 0) out_exp_blocks[(long long)row * n_blocks + blk] = 0.0f;
        return;
    }
    bool lower = (flags & 1) != 0;
    bool thr_elem = (flags & 2) != 0;
    float thr_s = thr_elem ? 0.0f : thr[row];
    float beta = (float)beta_d;

    int start = blk * 256;
    int end = start + 256 < n_elem ? start + 256 : n_elem;
    float es = 0.0f;
    for (int idx = start + tid; idx < end; idx += bdim) {
        long long off = (long long)row * n_elem + idx;
        float xv = x[off];
        float tv = thr_elem ? thr[off] : thr_s;
        float v = lower ? (tv - xv) : (xv - tv);
        if (v > 0.0f) {
            es += expf(beta * (v - vm));
        }
    }
    sm_e[tid] = es;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) sm_e[tid] += sm_e[tid + s];
        __syncthreads();
    }
    if (tid == 0) out_exp_blocks[(long long)row * n_blocks + blk] = sm_e[0];
}

extern "C" __global__ void dd_hinge_bwd_2d(
    const float* __restrict__ x,
    const float* __restrict__ thr,
    const float* __restrict__ vmax_row,
    const float* __restrict__ s_exp_row,
    const float* __restrict__ grad_loss,
    float* __restrict__ grad_x,
    int n_elem,
    int b_rows,
    int flags,
    double beta_d,
    double w_lse_d,
    double w_sq2_d,
    double w_lin_d
) {
    float go = grad_loss[0];
    float beta = (float)beta_d;
    float w_lse = (float)w_lse_d;
    float w_sq2 = (float)w_sq2_d;
    float w_lin = (float)w_lin_d;
    bool lower = (flags & 1) != 0;
    bool thr_elem = (flags & 2) != 0;
    for (int row = blockIdx.y; row < b_rows; row += gridDim.y) {
        float vm = vmax_row[row];
        float inv_s = 1.0f / fmaxf(s_exp_row[row], 1.0f);
        float thr_s = thr_elem ? 0.0f : thr[row];
        for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < n_elem; idx += gridDim.x * blockDim.x) {
            long long off = (long long)row * n_elem + idx;
            if (vm <= 0.0f || go == 0.0f) {
                grad_x[off] = 0.0f;
                continue;
            }
            float tv = thr_elem ? thr[off] : thr_s;
            float xv = x[off];
            float v = lower ? (tv - xv) : (xv - tv);
            if (v <= 0.0f) {
                grad_x[off] = 0.0f;
                continue;
            }
            float dv = w_lse * (expf(beta * (v - vm)) * inv_s) + w_sq2 * v + w_lin;
            grad_x[off] = go * (lower ? -dv : dv);
        }
    }
}

extern "C" __global__ void in_bounds_pair_3d(
    const float* __restrict__ c_norm,
    const float* __restrict__ y_norm,
    float* __restrict__ out_mask,
    int n_tot
) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n_tot; i += gridDim.x * blockDim.x) {
        long long p3 = (long long)i * 3LL;
        float c0 = c_norm[p3 + 0], c1 = c_norm[p3 + 1], c2 = c_norm[p3 + 2];
        float y0 = y_norm[p3 + 0], y1 = y_norm[p3 + 1], y2 = y_norm[p3 + 2];
        bool ok = (c0 >= -1.0f && c0 <= 1.0f && c1 >= -1.0f && c1 <= 1.0f && c2 >= -1.0f && c2 <= 1.0f &&
                   y0 >= -1.0f && y0 <= 1.0f && y1 >= -1.0f && y1 <= 1.0f && y2 >= -1.0f && y2 <= 1.0f);
        out_mask[i] = ok ? 1.0f : 0.0f;
    }
}

extern "C" __global__ void syn_cfl_norm_blocks_3d(
    const float* __restrict__ grad_l,
    const float* __restrict__ grad_r,
    float* __restrict__ out_blocks,
    int n_vox,
    double inv_sz2_d,
    double inv_sy2_d,
    double inv_sx2_d
) {
    __shared__ float sm_l[256];
    __shared__ float sm_r[256];
    float inv_sz2 = (float)inv_sz2_d;
    float inv_sy2 = (float)inv_sy2_d;
    float inv_sx2 = (float)inv_sx2_d;
    int blk = blockIdx.x, tid = threadIdx.x, bdim = blockDim.x;
    int n_blocks = (n_vox + 255) / 256;
    if (blk >= n_blocks || bdim > 256) return;
    int start = blk * 256;
    int end = start + 256 < n_vox ? start + 256 : n_vox;
    float ml = 0.0f, mr = 0.0f;
    for (int idx = start + tid; idx < end; idx += bdim) {
        long long p3 = (long long)idx * 3LL;
        float lz = grad_l[p3 + 0], ly = grad_l[p3 + 1], lx = grad_l[p3 + 2];
        float rz = grad_r[p3 + 0], ry = grad_r[p3 + 1], rx = grad_r[p3 + 2];
        ml = fmaxf(ml, lz * lz * inv_sz2 + ly * ly * inv_sy2 + lx * lx * inv_sx2);
        mr = fmaxf(mr, rz * rz * inv_sz2 + ry * ry * inv_sy2 + rx * rx * inv_sx2);
    }
    sm_l[tid] = ml;
    sm_r[tid] = mr;
    __syncthreads();
    for (int s = bdim >> 1; s > 0; s >>= 1) {
        if (tid < s) {
            sm_l[tid] = fmaxf(sm_l[tid], sm_l[tid + s]);
            sm_r[tid] = fmaxf(sm_r[tid], sm_r[tid + s]);
        }
        __syncthreads();
    }
    if (tid == 0) {
        out_blocks[(long long)blk * 2LL + 0LL] = sm_l[0];
        out_blocks[(long long)blk * 2LL + 1LL] = sm_r[0];
    }
}

extern "C" __global__ void syn_cfl_delta_coords_3d(
    const float* __restrict__ grad_l,
    const float* __restrict__ grad_r,
    const float* __restrict__ x_phys,
    const float* __restrict__ warp_l,
    const float* __restrict__ warp_r,
    const float* __restrict__ scales_lr,
    const float* __restrict__ m_cfl,
    const float* __restrict__ b_cfl,
    float* __restrict__ delta_l_out,
    float* __restrict__ delta_r_out,
    float* __restrict__ coords_l_out,
    float* __restrict__ coords_r_out,
    int n_vox,
    int flags
) {
    bool anti = (flags & 1) != 0;
    bool lagrangian = (flags & 2) != 0;
    bool cf_delta = (flags & 4) != 0;
    float sl = scales_lr[0], sr = scales_lr[1];
    long long nv = (long long)n_vox;

    for (int vox = blockIdx.x * blockDim.x + threadIdx.x; vox < n_vox; vox += gridDim.x * blockDim.x) {
        long long p3 = (long long)vox * 3LL;
        float dl0 = grad_l[p3 + 0] * sl, dl1 = grad_l[p3 + 1] * sl, dl2 = grad_l[p3 + 2] * sl;
        float dr0 = grad_r[p3 + 0] * sr, dr1 = grad_r[p3 + 1] * sr, dr2 = grad_r[p3 + 2] * sr;
        if (anti) {
            dl0 = 0.5f * (dl0 - dr0);
            dl1 = 0.5f * (dl1 - dr1);
            dl2 = 0.5f * (dl2 - dr2);
            dr0 = -dl0;
            dr1 = -dl1;
            dr2 = -dl2;
        }
        if (cf_delta) {
            delta_l_out[0LL * nv + vox] = dl0;
            delta_l_out[1LL * nv + vox] = dl1;
            delta_l_out[2LL * nv + vox] = dl2;
            delta_r_out[0LL * nv + vox] = dr0;
            delta_r_out[1LL * nv + vox] = dr1;
            delta_r_out[2LL * nv + vox] = dr2;
        } else {
            delta_l_out[p3 + 0] = dl0; delta_l_out[p3 + 1] = dl1; delta_l_out[p3 + 2] = dl2;
            delta_r_out[p3 + 0] = dr0; delta_r_out[p3 + 1] = dr1; delta_r_out[p3 + 2] = dr2;
        }

        float x0 = x_phys[p3 + 0], x1 = x_phys[p3 + 1], x2 = x_phys[p3 + 2];
        float pl0, pl1, pl2, pr0, pr1, pr2;
        if (lagrangian) {
            pl0 = x0 + warp_l[p3 + 0]; pl1 = x1 + warp_l[p3 + 1]; pl2 = x2 + warp_l[p3 + 2];
            pr0 = x0 + warp_r[p3 + 0]; pr1 = x1 + warp_r[p3 + 1]; pr2 = x2 + warp_r[p3 + 2];
        } else {
            pl0 = x0 - dl0; pl1 = x1 - dl1; pl2 = x2 - dl2;
            pr0 = x0 - dr0; pr1 = x1 - dr1; pr2 = x2 - dr2;
        }
        coords_l_out[p3 + 0] = pl0 * m_cfl[0] + pl1 * m_cfl[3] + pl2 * m_cfl[6] + b_cfl[0];
        coords_l_out[p3 + 1] = pl0 * m_cfl[1] + pl1 * m_cfl[4] + pl2 * m_cfl[7] + b_cfl[1];
        coords_l_out[p3 + 2] = pl0 * m_cfl[2] + pl1 * m_cfl[5] + pl2 * m_cfl[8] + b_cfl[2];

        coords_r_out[p3 + 0] = pr0 * m_cfl[0] + pr1 * m_cfl[3] + pr2 * m_cfl[6] + b_cfl[0];
        coords_r_out[p3 + 1] = pr0 * m_cfl[1] + pr1 * m_cfl[4] + pr2 * m_cfl[7] + b_cfl[1];
        coords_r_out[p3 + 2] = pr0 * m_cfl[2] + pr1 * m_cfl[5] + pr2 * m_cfl[8] + b_cfl[2];
    }
}

__device__ inline float bspline_eval_padded_cu(
    const float* __restrict__ c_vol,
    int nx, int ny, int nz,
    float cx, float cy, float cz
) {
    float ccx = fminf(fmaxf(cx, -0.5f), (float)nx - 0.5f - 1e-6f);
    float ccy = fminf(fmaxf(cy, -0.5f), (float)ny - 0.5f - 1e-6f);
    float ccz = fminf(fmaxf(cz, -0.5f), (float)nz - 0.5f - 1e-6f);
    int ix0 = (int)floorf(ccx);
    int iy0 = (int)floorf(ccy);
    int iz0 = (int)floorf(ccz);
    float tx = ccx - (float)ix0, omx = 1.0f - tx;
    float ty = ccy - (float)iy0, omy = 1.0f - ty;
    float tz = ccz - (float)iz0, omz = 1.0f - tz;

    float wx0 = (omx * omx * omx) * (1.0f / 6.0f);
    float wx1 = (3.0f * tx * tx * tx - 6.0f * tx * tx + 4.0f) * (1.0f / 6.0f);
    float wx3 = (tx * tx * tx) * (1.0f / 6.0f);
    float wx2 = 1.0f - (wx0 + wx1 + wx3);

    float wy[4];
    wy[0] = (omy * omy * omy) * (1.0f / 6.0f);
    wy[1] = (3.0f * ty * ty * ty - 6.0f * ty * ty + 4.0f) * (1.0f / 6.0f);
    wy[3] = (ty * ty * ty) * (1.0f / 6.0f);
    wy[2] = 1.0f - (wy[0] + wy[1] + wy[3]);

    float wz[4];
    wz[0] = (omz * omz * omz) * (1.0f / 6.0f);
    wz[1] = (3.0f * tz * tz * tz - 6.0f * tz * tz + 4.0f) * (1.0f / 6.0f);
    wz[3] = (tz * tz * tz) * (1.0f / 6.0f);
    wz[2] = 1.0f - (wz[0] + wz[1] + wz[3]);

    int bx = r2_clamp_i(ix0 + 1, 0, nx);
    int by = r2_clamp_i(iy0 + 1, 0, ny);
    int bz = r2_clamp_i(iz0 + 1, 0, nz);
    long long px = (long long)(nx + 4);
    long long py = (long long)(ny + 4);

    float acc_z = 0.0f;
    for (int dz = 0; dz < 4; ++dz) {
        long long z_off = (long long)(bz + dz) * py;
        float acc_y = 0.0f;
        for (int dy = 0; dy < 4; ++dy) {
            const float* row = c_vol + (z_off + (long long)(by + dy)) * px + (long long)bx;
            float sx = wx0 * row[0] + wx1 * row[1] + wx2 * row[2] + wx3 * row[3];
            acc_y += wy[dy] * sx;
        }
        acc_z += wz[dz] * acc_y;
    }
    return acc_z;
}

extern "C" __global__ void bspline_sample_cidx_3d(
    const float* __restrict__ c_pad,
    const float* __restrict__ cidx,
    const float* __restrict__ scales,
    float* __restrict__ out_vals,
    int n_pts,
    int b_sz,
    int n_ch,
    int flags,
    int nx,
    int ny,
    int nz,
    double default_val_d
) {
    float def_val = (float)default_val_d;
    bool cidx_bcast = (flags & 1) != 0;
    bool check_inside = (flags & 2) != 0;
    bool has_scale = (flags & 4) != 0;
    long long pad_stride = (long long)(nz + 4) * (long long)(ny + 4) * (long long)(nx + 4);
    int n_rows = b_sz * n_ch;

    for (int row_bc = blockIdx.y; row_bc < n_rows; row_bc += gridDim.y) {
        int b = row_bc / n_ch;
        float sc = has_scale ? scales[row_bc] : 1.0f;
        const float* c_vol = c_pad + (long long)row_bc * pad_stride;
        for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < n_pts; p += gridDim.x * blockDim.x) {
            long long cidx_off = ((long long)(cidx_bcast ? 0 : b) * (long long)n_pts + (long long)p) * 3LL;
            float cx = cidx[cidx_off + 0];
            float cy = cidx[cidx_off + 1];
            float cz = cidx[cidx_off + 2];
            long long out_idx = (long long)row_bc * (long long)n_pts + (long long)p;
            if (check_inside) {
                bool inside = (cx >= -0.5f - 1e-5f && cx < (float)nx - 0.5f - 1e-5f &&
                               cy >= -0.5f - 1e-5f && cy < (float)ny - 0.5f - 1e-5f &&
                               cz >= -0.5f - 1e-5f && cz < (float)nz - 0.5f - 1e-5f);
                if (!inside) {
                    out_vals[out_idx] = def_val * sc;
                    continue;
                }
            }
            out_vals[out_idx] = bspline_eval_padded_cu(c_vol, nx, ny, nz, cx, cy, cz) * sc;
        }
    }
}

extern "C" __global__ void bspline_sample_affine_3d(
    const float* __restrict__ c_pad,
    const float* __restrict__ m_idx,
    const float* __restrict__ scales,
    float* __restrict__ out_vals,
    int rx,
    int ry,
    int rz,
    int b_sz,
    int nx,
    int ny,
    int nz,
    int flags,
    double default_val_d
) {
    float def_val = (float)default_val_d;
    bool has_scale = (flags & 1) != 0;
    int n_vox = rx * ry * rz;
    long long pad_stride = (long long)(nz + 4) * (long long)(ny + 4) * (long long)(nx + 4);

    for (int b = blockIdx.y; b < b_sz; b += gridDim.y) {
        const float* m = m_idx + (long long)b * 12LL;
        float m0 = m[0], m1 = m[1], m2 = m[2], m3 = m[3];
        float m4 = m[4], m5 = m[5], m6 = m[6], m7 = m[7];
        float m8 = m[8], m9 = m[9], m10 = m[10], m11 = m[11];
        float sc = has_scale ? scales[b] : 1.0f;
        const float* c_vol = c_pad + (long long)b * pad_stride;
        for (int q = blockIdx.x * blockDim.x + threadIdx.x; q < n_vox; q += gridDim.x * blockDim.x) {
            int ix = q % rx;
            int rem = q / rx;
            int iy = rem % ry;
            int iz = rem / ry;
            float fx = (float)ix, fy = (float)iy, fz = (float)iz;
            float cx = m0 * fx + m1 * fy + m2 * fz + m3;
            float cy = m4 * fx + m5 * fy + m6 * fz + m7;
            float cz = m8 * fx + m9 * fy + m10 * fz + m11;
            long long out_idx = (long long)b * (long long)n_vox + (long long)q;
            bool inside = (cx >= -0.5f - 1e-5f && cx < (float)nx - 0.5f - 1e-5f &&
                           cy >= -0.5f - 1e-5f && cy < (float)ny - 0.5f - 1e-5f &&
                           cz >= -0.5f - 1e-5f && cz < (float)nz - 0.5f - 1e-5f);
            if (!inside) {
                out_vals[out_idx] = def_val * sc;
                continue;
            }
            out_vals[out_idx] = bspline_eval_padded_cu(c_vol, nx, ny, nz, cx, cy, cz) * sc;
        }
    }
}

__device__ inline float r2_trilin_zeros_cu(
    const float* __restrict__ vol,
    int nx, int ny, int nz,
    long long plane,
    float ix, float iy, float iz
) {
    if (!(ix > -1.0f && ix < (float)nx && iy > -1.0f && iy < (float)ny && iz > -1.0f && iz < (float)nz)) {
        return 0.0f;
    }
    int ix0 = (int)floorf(ix);
    int iy0 = (int)floorf(iy);
    int iz0 = (int)floorf(iz);
    float fx = ix - (float)ix0, wx0 = 1.0f - fx;
    float fy = iy - (float)iy0, wy0 = 1.0f - fy;
    float fz = iz - (float)iz0, wz0 = 1.0f - fz;

    float acc_z = 0.0f;
    for (int dz = 0; dz < 2; ++dz) {
        int cz = iz0 + dz;
        if (cz < 0 || cz >= nz) continue;
        float wz = dz == 0 ? wz0 : fz;
        long long z_off = (long long)cz * plane;
        float acc_y = 0.0f;
        for (int dy = 0; dy < 2; ++dy) {
            int cy = iy0 + dy;
            if (cy < 0 || cy >= ny) continue;
            float wy = dy == 0 ? wy0 : fy;
            long long yz_off = z_off + (long long)cy * (long long)nx;
            float v0 = (ix0 >= 0 && ix0 < nx) ? vol[yz_off + ix0] : 0.0f;
            float v1 = ((ix0 + 1) >= 0 && (ix0 + 1) < nx) ? vol[yz_off + ix0 + 1] : 0.0f;
            acc_y += wy * (wx0 * v0 + fx * v1);
        }
        acc_z += wz * acc_y;
    }
    return acc_z;
}

__device__ inline void r2_trilin_point_grad_cu(
    const float* __restrict__ vol,
    int nx, int ny, int nz,
    long long plane,
    float ix, float iy, float iz,
    int need_val,
    float& out_v,
    float& out_gx,
    float& out_gy,
    float& out_gz
) {
    out_v = 0.0f;
    out_gx = 0.0f;
    out_gy = 0.0f;
    out_gz = 0.0f;
    if (!(ix > -1.0f && ix < (float)nx && iy > -1.0f && iy < (float)ny && iz > -1.0f && iz < (float)nz)) {
        return;
    }
    int ix0 = (int)floorf(ix);
    int iy0 = (int)floorf(iy);
    int iz0 = (int)floorf(iz);
    float fx = ix - (float)ix0, wx0 = 1.0f - fx;
    float fy = iy - (float)iy0, wy0 = 1.0f - fy;
    float fz = iz - (float)iz0, wz0 = 1.0f - fz;

    for (int dz = 0; dz < 2; ++dz) {
        int cz = iz0 + dz;
        if (cz < 0 || cz >= nz) continue;
        float wz = dz == 0 ? wz0 : fz;
        long long z_off = (long long)cz * plane;
        for (int dy = 0; dy < 2; ++dy) {
            int cy = iy0 + dy;
            if (cy < 0 || cy >= ny) continue;
            float wyz = wz * (dy == 0 ? wy0 : fy);
            long long yz_off = z_off + (long long)cy * (long long)nx;
            for (int dx = 0; dx < 2; ++dx) {
                int cx = ix0 + dx;
                if (cx < 0 || cx >= nx) continue;
                float w = wyz * (dx == 0 ? wx0 : fx);
                long long idx = yz_off + (long long)cx;
                float v_c = vol[idx];
                if (need_val != 0) {
                    out_v += w * v_c;
                }
                float gx = 0.0f;
                if (nx > 1) {
                    gx = (cx == 0) ? (vol[idx + 1] - v_c)
                                   : ((cx == nx - 1) ? (v_c - vol[idx - 1])
                                                     : 0.5f * (vol[idx + 1] - vol[idx - 1]));
                }
                float gy = 0.0f;
                if (ny > 1) {
                    gy = (cy == 0) ? (vol[idx + nx] - v_c)
                                   : ((cy == ny - 1) ? (v_c - vol[idx - nx])
                                                     : 0.5f * (vol[idx + nx] - vol[idx - nx]));
                }
                float gz = 0.0f;
                if (nz > 1) {
                    gz = (cz == 0) ? (vol[idx + plane] - v_c)
                                   : ((cz == nz - 1) ? (v_c - vol[idx - plane])
                                                     : 0.5f * (vol[idx + plane] - vol[idx - plane]));
                }
                out_gx += w * gx;
                out_gy += w * gy;
                out_gz += w * gz;
            }
        }
    }
}

__device__ inline void r2_trilin_exact_val_grad_cu(
    const float* __restrict__ vol,
    int nx, int ny, int nz,
    long long plane,
    float ix, float iy, float iz,
    float& out_v,
    float& out_gx,
    float& out_gy,
    float& out_gz
) {
    out_v = 0.0f;
    out_gx = 0.0f;
    out_gy = 0.0f;
    out_gz = 0.0f;
    if (!(ix > -1.0f && ix < (float)nx && iy > -1.0f && iy < (float)ny && iz > -1.0f && iz < (float)nz)) {
        return;
    }
    int ix0 = (int)floorf(ix);
    int iy0 = (int)floorf(iy);
    int iz0 = (int)floorf(iz);
    float fx = ix - (float)ix0, wx0 = 1.0f - fx;
    float fy = iy - (float)iy0, wy0 = 1.0f - fy;
    float fz = iz - (float)iz0, wz0 = 1.0f - fz;

    bool x0_ok = (ix0 >= 0 && ix0 < nx), x1_ok = (ix0 + 1 >= 0 && ix0 + 1 < nx);
    bool y0_ok = (iy0 >= 0 && iy0 < ny), y1_ok = (iy0 + 1 >= 0 && iy0 + 1 < ny);
    bool z0_ok = (iz0 >= 0 && iz0 < nz), z1_ok = (iz0 + 1 >= 0 && iz0 + 1 < nz);
    long long z0_off = (long long)iz0 * plane;
    long long z1_off = z0_off + plane;
    long long y0_off = (long long)iy0 * (long long)nx;
    long long y1_off = y0_off + (long long)nx;
    int ix1 = ix0 + 1;

    float v000 = (z0_ok && y0_ok && x0_ok) ? vol[z0_off + y0_off + ix0] : 0.0f;
    float v100 = (z0_ok && y0_ok && x1_ok) ? vol[z0_off + y0_off + ix1] : 0.0f;
    float v010 = (z0_ok && y1_ok && x0_ok) ? vol[z0_off + y1_off + ix0] : 0.0f;
    float v110 = (z0_ok && y1_ok && x1_ok) ? vol[z0_off + y1_off + ix1] : 0.0f;
    float v001 = (z1_ok && y0_ok && x0_ok) ? vol[z1_off + y0_off + ix0] : 0.0f;
    float v101 = (z1_ok && y0_ok && x1_ok) ? vol[z1_off + y0_off + ix1] : 0.0f;
    float v011 = (z1_ok && y1_ok && x0_ok) ? vol[z1_off + y1_off + ix0] : 0.0f;
    float v111 = (z1_ok && y1_ok && x1_ok) ? vol[z1_off + y1_off + ix1] : 0.0f;

    float c00 = wx0 * v000 + fx * v100;
    float c10 = wx0 * v010 + fx * v110;
    float c01 = wx0 * v001 + fx * v101;
    float c11 = wx0 * v011 + fx * v111;
    float c0 = wy0 * c00 + fy * c10;
    float c1 = wy0 * c01 + fy * c11;
    out_v = wz0 * c0 + fz * c1;
    out_gx = wz0 * (wy0 * (v100 - v000) + fy * (v110 - v010))
           + fz  * (wy0 * (v101 - v001) + fy * (v111 - v011));
    out_gy = wz0 * (c10 - c00) + fz * (c11 - c01);
    out_gz = c1 - c0;
}

extern "C" __global__ void rigid_sample_pts_fwd_3d(
    const float* __restrict__ mov,
    const float* __restrict__ xc,
    const float* __restrict__ a_mat,
    const float* __restrict__ c_vec,
    const float* __restrict__ scale_q,
    float* __restrict__ out_vals,
    int n_pts,
    int b_mov,
    int m_poses,
    int flags,
    int nx,
    int ny,
    int nz
) {
    int q_tot = b_mov * m_poses;
    bool has_scale = (flags & 1) != 0;
    long long plane = (long long)ny * (long long)nx;
    long long vol_stride = (long long)nz * plane;

    for (int q = blockIdx.y; q < q_tot; q += gridDim.y) {
        int b = q / m_poses;
        const float* am = a_mat + (long long)q * 9LL;
        const float* cv = c_vec + (long long)q * 3LL;
        float a0 = am[0], a1 = am[1], a2 = am[2], c0 = cv[0];
        float a3 = am[3], a4 = am[4], a5 = am[5], c1 = cv[1];
        float a6 = am[6], a7 = am[7], a8 = am[8], c2 = cv[2];
        float sc = has_scale ? scale_q[q] : 1.0f;
        const float* vol = mov + (long long)b * vol_stride;
        float* out_row = out_vals + (long long)q * (long long)n_pts;
        for (int p = blockIdx.x * blockDim.x + threadIdx.x; p < n_pts; p += gridDim.x * blockDim.x) {
            long long x_off = (long long)p * 3LL;
            float x0 = xc[x_off + 0], x1 = xc[x_off + 1], x2 = xc[x_off + 2];
            float ix = a0 * x0 + a1 * x1 + a2 * x2 + c0;
            float iy = a3 * x0 + a4 * x1 + a5 * x2 + c1;
            float iz = a6 * x0 + a7 * x1 + a8 * x2 + c2;
            float val = r2_trilin_zeros_cu(vol, nx, ny, nz, plane, ix, iy, iz);
            out_row[p] = has_scale ? (val * sc) : val;
        }
    }
}

extern "C" __global__ void rigid_sample_pts_bwd_3d(
    const float* __restrict__ mov,
    const float* __restrict__ xc,
    const float* __restrict__ a_mat,
    const float* __restrict__ c_vec,
    const float* __restrict__ scale_q,
    const float* __restrict__ grad_out,
    float* __restrict__ out_blk,
    int n_pts,
    int b_mov,
    int m_poses,
    int n_blk,
    int nx,
    int ny,
    int nz,
    int flags
) {
#ifdef __CUDACC__
    __shared__ float smem[8 * 13];
#else
    __shared__ float smem[256 * 13];
#endif
    int q_tot = b_mov * m_poses;
    int blk = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    if (blk >= n_blk || bdim > 256) return;

    bool has_scale = (flags & 1) != 0;
    int need_dscale = (flags & 2) != 0 ? 1 : 0;
    long long plane = (long long)ny * (long long)nx;
    long long vol_stride = (long long)nz * plane;

    for (int q = blockIdx.y; q < q_tot; q += gridDim.y) {
        int b = q / m_poses;
        float sc = has_scale ? scale_q[q] : 1.0f;
        const float* am = a_mat + (long long)q * 9LL;
        const float* cv = c_vec + (long long)q * 3LL;
        float a0 = am[0], a1 = am[1], a2 = am[2], c0 = cv[0];
        float a3 = am[3], a4 = am[4], a5 = am[5], c1 = cv[1];
        float a6 = am[6], a7 = am[7], a8 = am[8], c2 = cv[2];
        const float* vol = mov + (long long)b * vol_stride;
        const float* go_row = grad_out + (long long)q * (long long)n_pts;

        float acc[13];
        for (int k = 0; k < 13; ++k) acc[k] = 0.0f;

        int stride = n_blk * bdim;
        for (int p = blk * bdim + tid; p < n_pts; p += stride) {
            float go = go_row[p];
            if (go == 0.0f) continue;
            long long x_off = (long long)p * 3LL;
            float x0 = xc[x_off + 0], x1 = xc[x_off + 1], x2 = xc[x_off + 2];
            float ix = a0 * x0 + a1 * x1 + a2 * x2 + c0;
            float iy = a3 * x0 + a4 * x1 + a5 * x2 + c1;
            float iz = a6 * x0 + a7 * x1 + a8 * x2 + c2;
            float v_raw = 0.0f, gx = 0.0f, gy = 0.0f, gz = 0.0f;
            r2_trilin_point_grad_cu(vol, nx, ny, nz, plane, ix, iy, iz, need_dscale, v_raw, gx, gy, gz);
            float gs = go * sc;
            float dix = gs * gx, diy = gs * gy, diz = gs * gz;
            acc[0] += dix * x0; acc[1] += dix * x1; acc[2] += dix * x2;
            acc[3] += diy * x0; acc[4] += diy * x1; acc[5] += diy * x2;
            acc[6] += diz * x0; acc[7] += diz * x1; acc[8] += diz * x2;
            acc[9] += dix; acc[10] += diy; acc[11] += diz;
            if (need_dscale) {
                acc[12] += go * v_raw;
            }
        }

#ifdef __CUDACC__
        int lane = tid & 31;
        int wid = tid >> 5;
        int n_warps = (bdim + 31) >> 5;
        for (int offset = 16; offset > 0; offset >>= 1) {
            for (int k = 0; k < 13; ++k) {
                acc[k] += __shfl_down_sync(0xffffffffu, acc[k], offset);
            }
        }
        if (lane == 0 && wid < 8) {
            for (int k = 0; k < 13; ++k) {
                smem[wid * 13 + k] = acc[k];
            }
        }
        __syncthreads();
        if (tid < 13) {
            float s = 0.0f;
            for (int w = 0; w < n_warps; ++w) {
                s += smem[w * 13 + tid];
            }
            out_blk[((long long)q * (long long)n_blk + (long long)blk) * 13LL + (long long)tid] = s;
        }
        __syncthreads();
#else
        float* my_smem = smem + tid * 13;
        for (int k = 0; k < 13; ++k) my_smem[k] = acc[k];
        __syncthreads();
        for (int st = bdim >> 1; st > 0; st >>= 1) {
            if (tid < st) {
                float* other = my_smem + st * 13;
                for (int k = 0; k < 13; ++k) {
                    my_smem[k] += other[k];
                }
            }
            __syncthreads();
        }
        if (tid == 0) {
            float* dst = out_blk + ((long long)q * (long long)n_blk + (long long)blk) * 13LL;
            for (int k = 0; k < 13; ++k) {
                dst[k] = smem[k];
            }
        }
        __syncthreads();
#endif
    }
}

extern "C" __global__ void rigid_sample_parzen_joint_hist_3d(
    const float* __restrict__ mov,
    const float* __restrict__ xc,
    const float* __restrict__ a_mat,
    const float* __restrict__ c_vec,
    const float* __restrict__ scale_q,
    const float* __restrict__ inv_span2_b,
    const int* __restrict__ fi_idx4,
    const float* __restrict__ fi_w4,
    const float* __restrict__ pt_weights,
    float* __restrict__ joint_blocks,
    float* __restrict__ ov_blocks,
    int n_pts,
    int b_mov,
    int m_poses,
    int block_sz,
    int nx,
    int ny,
    int nz,
    int k_bins_and_flags,
    double min_v_d,
    double max_v_d,
    double scale_bin_d,
    double pad_d,
    double lo_d
) {
    __shared__ float shist[4096];
    __shared__ int s_valid[64];
    __shared__ int s_mb[64][4];
    __shared__ float s_mw[64][4];
    __shared__ int s_fi[64][4];
    __shared__ float s_fw[64][4];
    __shared__ float s_ov_in[64];
    __shared__ float s_ov_oob[64];

    int k_bins = k_bins_and_flags & 0xFFFF;
    int flags = (k_bins_and_flags >> 16) & 0xFF;
    int n_blocks = (n_pts + block_sz - 1) / block_sz;
    int blk = blockIdx.x;
    if (blk >= n_blocks || k_bins > 64) return;

    int tid = threadIdx.x;
    int bdim = blockDim.x;
    if (bdim > 64) bdim = 64;

    float min_v = (float)min_v_d;
    float max_v = (float)max_v_d;
    float scale_bin = (float)scale_bin_d;
    float pad = (float)pad_d;
    float lo = (float)lo_d;
    bool per_frame_fi = (flags & 1) != 0;
    bool has_pw = (flags & 2) != 0;
    bool pw_bcast = (flags & 4) != 0;
    bool has_scale = (flags & 8) != 0;
    bool want_ov = (flags & 16) != 0;

    int q_tot = b_mov * m_poses;
    int kk = k_bins * k_bins;
    int s_start = blk * block_sz;
    int s_end = s_start + block_sz < n_pts ? s_start + block_sz : n_pts;
    long long plane = (long long)ny * (long long)nx;
    long long vol_stride = (long long)nz * plane;
    float inv_nxm1 = (nx > 1) ? (2.0f / (float)(nx - 1)) : 0.0f;
    float inv_nym1 = (ny > 1) ? (2.0f / (float)(ny - 1)) : 0.0f;
    float inv_nzm1 = (nz > 1) ? (2.0f / (float)(nz - 1)) : 0.0f;

    for (int q = blockIdx.y; q < q_tot; q += gridDim.y) {
        for (int idx = tid; idx < kk; idx += bdim) {
            shist[idx] = 0.0f;
        }
        float b_ov_in = 0.0f;
        float b_ov_oob = 0.0f;
        __syncthreads();

        int b = q / m_poses;
        const float* vol = mov + (long long)b * vol_stride;
        const float* am = a_mat + (long long)q * 9LL;
        const float* cv = c_vec + (long long)q * 3LL;
        float a0 = am[0], a1 = am[1], a2 = am[2], c0 = cv[0];
        float a3 = am[3], a4 = am[4], a5 = am[5], c1 = cv[1];
        float a6 = am[6], a7 = am[7], a8 = am[8], c2 = cv[2];
        float sc = has_scale ? scale_q[q] : 1.0f;
        float inv_span2 = inv_span2_b[b];
        long long fi_base = per_frame_fi ? ((long long)b * (long long)n_pts * 4LL) : 0LL;
        long long pw_base = (has_pw && !pw_bcast) ? ((long long)b * (long long)n_pts) : 0LL;

        for (int tile_s = s_start; tile_s < s_end; tile_s += bdim) {
            int tile_len = s_end - tile_s;
            if (tile_len > bdim) tile_len = bdim;

            if (tid < tile_len) {
                int s = tile_s + tid;
                long long x_off = (long long)s * 3LL;
                float x0 = xc[x_off + 0], x1 = xc[x_off + 1], x2 = xc[x_off + 2];
                float ix = a0 * x0 + a1 * x1 + a2 * x2 + c0;
                float iy = a3 * x0 + a4 * x1 + a5 * x2 + c1;
                float iz = a6 * x0 + a7 * x1 + a8 * x2 + c2;
                float val = r2_trilin_zeros_cu(vol, nx, ny, nz, plane, ix, iy, iz);
                if (has_scale) {
                    val *= sc;
                }
                if (want_ov) {
                    float yx = ix * inv_nxm1 - 1.0f;
                    float yy = iy * inv_nym1 - 1.0f;
                    float yz = iz * inv_nzm1 - 1.0f;
                    float may = fmaxf(fabsf(yx), fmaxf(fabsf(yy), fabsf(yz)));
                    s_ov_in[tid] = 1.0f / (1.0f + expf(-20.0f * (1.02f - may)));
                    s_ov_oob[tid] = fmaxf(may - 1.0f, 0.0f);
                }
                float raw_x = (val - lo) * inv_span2 - 1.0f;
                float pw = has_pw ? pt_weights[pw_base + s] : 1.0f;
                if (!r2_isfinite_f32(raw_x) || pw == 0.0f) {
                    s_valid[tid] = 0;
                } else {
                    s_valid[tid] = 1;
                    float v_clean = fminf(fmaxf(raw_x, min_v), max_v);
                    float u = pad + (v_clean - min_v) * scale_bin;
                    int k0 = (int)floorf(u);
                    float d = u - (float)k0;
                    float omd = 1.0f - d;

                    s_mb[tid][0] = r2_clamp_i(k0 - 1, 0, k_bins - 1);
                    s_mb[tid][1] = r2_clamp_i(k0,     0, k_bins - 1);
                    s_mb[tid][2] = r2_clamp_i(k0 + 1, 0, k_bins - 1);
                    s_mb[tid][3] = r2_clamp_i(k0 + 2, 0, k_bins - 1);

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
            if (want_ov) {
                if (tid == 0) {
                    for (int t = 0; t < tile_len; ++t) b_ov_in += s_ov_in[t];
                }
                if (tid == 1) {
                    for (int t = 0; t < tile_len; ++t) b_ov_oob += s_ov_oob[t];
                }
            }
            __syncthreads();
        }

        float* h_out = joint_blocks + ((long long)q * (long long)n_blocks + (long long)blk) * (long long)kk;
        for (int idx = tid; idx < kk; idx += bdim) {
            h_out[idx] = shist[idx];
        }
        if (want_ov) {
            long long ov_base = ((long long)q * (long long)n_blocks + (long long)blk) * 2LL;
            if (tid == 0) ov_blocks[ov_base + 0LL] = b_ov_in;
            if (tid == 1) ov_blocks[ov_base + 1LL] = b_ov_oob;
        }
        __syncthreads();
    }
}

extern "C" __global__ void rigid_sample_mattes_mi_bwd_3d(
    const float* __restrict__ mov,
    const float* __restrict__ xc,
    const float* __restrict__ a_mat,
    const float* __restrict__ c_vec,
    const float* __restrict__ scale_q,
    const float* __restrict__ inv_span2_b,
    const int* __restrict__ fi_idx4,
    const float* __restrict__ fi_w4,
    const float* __restrict__ pt_weights,
    const float* __restrict__ m_mat,
    float* __restrict__ out_blk,
    int n_pts,
    int b_mov,
    int m_poses,
    int n_blk,
    int nx,
    int ny,
    int nz,
    int k_bins_flags,
    float min_v,
    float max_v,
    float scale_bin,
    float pad,
    float lo
) {
#ifdef __CUDACC__
    __shared__ float smem[8 * 13];
#else
    __shared__ float smem[256 * 13];
#endif
    int q_tot = b_mov * m_poses;
    int blk = blockIdx.x;
    int tid = threadIdx.x;
    int bdim = blockDim.x;
    if (blk >= n_blk) return;

    int k_bins = k_bins_flags & 0xFFFF;
    int flags = (k_bins_flags >> 16) & 0xFF;
    bool per_frame_fi = (flags & 1) != 0;
    bool has_pw = (flags & 2) != 0;
    bool pw_bcast = (flags & 4) != 0;
    bool has_scale = (flags & 8) != 0;
    bool need_dscale = (flags & 16) != 0;
    bool exact_grad = (flags & 32) != 0;
    int kk = k_bins * k_bins;
    long long plane = (long long)ny * (long long)nx;
    long long vol_stride = (long long)nz * plane;
    int stride = n_blk * bdim;

    for (int q = blockIdx.y; q < q_tot; q += gridDim.y) {
        int b = q / m_poses;
        float sc = has_scale ? scale_q[q] : 1.0f;
        float inv_span2 = inv_span2_b[b];
        const float* am = a_mat + (long long)q * 9LL;
        const float* cv = c_vec + (long long)q * 3LL;
        float a0 = am[0], a1 = am[1], a2 = am[2], c0 = cv[0];
        float a3 = am[3], a4 = am[4], a5 = am[5], c1 = cv[1];
        float a6 = am[6], a7 = am[7], a8 = am[8], c2 = cv[2];

        const float* vol = mov + (long long)b * vol_stride;
        long long fi_base = per_frame_fi ? (long long)b * (long long)n_pts * 4LL : 0LL;
        long long pw_base = (!has_pw || pw_bcast) ? 0LL : (long long)b * (long long)n_pts;
        const float* m_row = m_mat + (long long)q * (long long)kk;

        float acc[13];
        for (int k = 0; k < 13; ++k) acc[k] = 0.0f;

        for (int p = blk * bdim + tid; p < n_pts; p += stride) {
            float pw = has_pw ? pt_weights[pw_base + (long long)p] : 1.0f;
            if (pw == 0.0f) continue;
            long long x_off = (long long)p * 3LL;
            float x0 = xc[x_off + 0], x1 = xc[x_off + 1], x2 = xc[x_off + 2];
            float ix = a0 * x0 + a1 * x1 + a2 * x2 + c0;
            float iy = a3 * x0 + a4 * x1 + a5 * x2 + c1;
            float iz = a6 * x0 + a7 * x1 + a8 * x2 + c2;
            float v_raw = 0.0f, gx = 0.0f, gy = 0.0f, gz = 0.0f;
            if (exact_grad) {
                r2_trilin_exact_val_grad_cu(vol, nx, ny, nz, plane, ix, iy, iz, v_raw, gx, gy, gz);
            } else {
                r2_trilin_point_grad_cu(vol, nx, ny, nz, plane, ix, iy, iz, 1, v_raw, gx, gy, gz);
            }
            float val = has_scale ? (v_raw * sc) : v_raw;
            float raw_x = (val - lo) * inv_span2 - 1.0f;
            if (!r2_isfinite_f32(raw_x) || raw_x < min_v || raw_x > max_v) continue;

            float u = pad + (raw_x - min_v) * scale_bin;
            int k0 = (int)floorf(u);
            float d = u - (float)k0;
            float omd = 1.0f - d;

            int mb0 = r2_clamp_i(k0 - 1, 0, k_bins - 1);
            int mb1 = r2_clamp_i(k0,     0, k_bins - 1);
            int mb2 = r2_clamp_i(k0 + 1, 0, k_bins - 1);
            int mb3 = r2_clamp_i(k0 + 2, 0, k_bins - 1);

            float dw0 = -0.5f * omd * omd;
            float dw1 = -2.0f * d + 1.5f * d * d;
            float dw2 = 0.5f + d - 1.5f * d * d;
            float dw3 = 0.5f * d * d;

            const int* f_i = fi_idx4 + fi_base + (long long)p * 4LL;
            const float* f_w = fi_w4 + fi_base + (long long)p * 4LL;
            int j0 = f_i[0], j1 = f_i[1], j2 = f_i[2], j3 = f_i[3];
            float w0 = f_w[0], w1 = f_w[1], w2 = f_w[2], w3 = f_w[3];

            float s0 = m_row[mb0 * k_bins + j0] * w0 + m_row[mb0 * k_bins + j1] * w1
                     + m_row[mb0 * k_bins + j2] * w2 + m_row[mb0 * k_bins + j3] * w3;
            float s1 = m_row[mb1 * k_bins + j0] * w0 + m_row[mb1 * k_bins + j1] * w1
                     + m_row[mb1 * k_bins + j2] * w2 + m_row[mb1 * k_bins + j3] * w3;
            float s2 = m_row[mb2 * k_bins + j0] * w0 + m_row[mb2 * k_bins + j1] * w1
                     + m_row[mb2 * k_bins + j2] * w2 + m_row[mb2 * k_bins + j3] * w3;
            float s3 = m_row[mb3 * k_bins + j0] * w0 + m_row[mb3 * k_bins + j1] * w1
                     + m_row[mb3 * k_bins + j2] * w2 + m_row[mb3 * k_bins + j3] * w3;

            float go = (dw0 * s0 + dw1 * s1 + dw2 * s2 + dw3 * s3) * scale_bin * pw * inv_span2;
            float gs = go * sc;
            float dix = gs * gx, diy = gs * gy, diz = gs * gz;
            acc[0] += dix * x0; acc[1] += dix * x1; acc[2] += dix * x2;
            acc[3] += diy * x0; acc[4] += diy * x1; acc[5] += diy * x2;
            acc[6] += diz * x0; acc[7] += diz * x1; acc[8] += diz * x2;
            acc[9] += dix; acc[10] += diy; acc[11] += diz;
            if (need_dscale) {
                acc[12] += go * v_raw;
            }
        }

#ifdef __CUDACC__
        int lane = tid & 31;
        int warp_id = tid >> 5;
        int n_warps = (bdim + 31) >> 5;
        for (int k = 0; k < 13; ++k) {
            for (int offset = 16; offset > 0; offset >>= 1) {
                acc[k] += __shfl_down_sync(0xffffffffu, acc[k], offset);
            }
        }
        if (lane == 0 && warp_id < 8) {
            for (int k = 0; k < 13; ++k) {
                smem[warp_id * 13 + k] = acc[k];
            }
        }
        __syncthreads();
        if (tid < 13) {
            float s = 0.0f;
            int nw = n_warps < 8 ? n_warps : 8;
            for (int w = 0; w < nw; ++w) {
                s += smem[w * 13 + tid];
            }
            out_blk[((long long)q * (long long)n_blk + (long long)blk) * 13LL + (long long)tid] = s;
        }
#else
        for (int k = 0; k < 13; ++k) {
            smem[tid * 13 + k] = acc[k];
        }
        __syncthreads();
        if (tid < 13) {
            float s = 0.0f;
            for (int t = 0; t < bdim; ++t) {
                s += smem[t * 13 + tid];
            }
            out_blk[((long long)q * (long long)n_blk + (long long)blk) * 13LL + (long long)tid] = s;
        }
#endif
        __syncthreads();
    }
}
"""


class FusedDDChordSA3D(torch.autograd.Function):
    """Single-launch 8-corner static-active chord evaluation and ``q64``-deterministic backward."""

    @staticmethod
    def forward(
        ctx,
        d_other: torch.Tensor,
        base_sum_sa: torch.Tensor,
        in_sa: torch.Tensor,
        a_sa_i32: torch.Tensor,
        w_sa_f32: torch.Tensor,
        err_mat: torch.Tensor,
    ) -> torch.Tensor:
        dev = d_other.device
        n_sa = int(base_sum_sa.shape[0])
        k_other = int(d_other.shape[0])
        do_c = (d_other if d_other.is_contiguous() else d_other.contiguous()) if k_other > 0 else _cached_zero_vec3(dev)
        out = torch.empty((n_sa,), device=dev, dtype=torch.float32)
        need_grad = bool(ctx.needs_input_grad[0] and k_other > 0 and n_sa > 0)
        ds_saved = torch.empty((n_sa, 3), device=dev, dtype=torch.float32) if need_grad else _cached_zero_vec3(dev)

        use_mps = has_mps_shader_backend(dev)
        ctx.use_mps = use_mps
        ctx.n_sa = n_sa
        ctx.k_other = k_other
        ctx.need_grad = need_grad
        if need_grad:
            ctx.save_for_backward(ds_saved, a_sa_i32, w_sa_f32)

        if n_sa == 0:
            return out

        if use_mps:
            dims_t = _cached_int4(dev, n_sa, k_other, 1 if need_grad else 0, 0)
            lib = _get_msl_lib("r2_3d", _MSL_R2_3D)
            lib.dd_chord_sa_fwd_3d(
                do_c, base_sum_sa, in_sa, a_sa_i32, w_sa_f32, err_mat, out, ds_saved, dims_t, threads=(n_sa, 1, 1)
            )
        else:
            fn = _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "dd_chord_sa_fwd_3d", dev)
            gx = min(_ceil_div(n_sa, 256), 1_048_576)
            fn(
                grid=(gx, 1, 1),
                block=(256, 1, 1),
                args=[do_c, base_sum_sa, in_sa, a_sa_i32, w_sa_f32, err_mat, out, ds_saved, n_sa, k_other, 1 if need_grad else 0],
            )
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        if not ctx.need_grad or not ctx.needs_input_grad[0]:
            grad_z = torch.zeros((ctx.k_other, 3), device=grad_out.device, dtype=torch.float32) if ctx.needs_input_grad[0] else None
            return grad_z, None, None, None, None, None
        ds_saved, a_sa_i32, w_sa_f32 = ctx.saved_tensors
        dev = ds_saved.device
        go_c = grad_out if grad_out.is_contiguous() else grad_out.contiguous()
        n_sc = ctx.k_other * 3
        max_bits = torch.zeros((1,), device=dev, dtype=torch.int32)
        lo_hi = torch.zeros((max(n_sc * 2, 2),), device=dev, dtype=torch.int32)
        grad_other = torch.empty((ctx.k_other, 3), device=dev, dtype=torch.float32)

        if ctx.use_mps:
            lib = _get_msl_lib("r2_3d", _MSL_R2_3D)
            lib_dd = _get_msl_lib("ddiffeo_3d", _MSL_DDIFFEO_3D)
            d0 = _cached_int4(dev, ctx.n_sa, ctx.k_other, 0, 0)
            d1 = _cached_int4(dev, ctx.n_sa, ctx.k_other, 1, 0)
            df = _cached_int4(dev, n_sc, 0, 0, 0)
            n_grp = _ceil_div(ctx.n_sa, 256) * 256
            lib.dd_chord_sa_bwd_q64_3d(
                go_c, ds_saved, a_sa_i32, w_sa_f32, max_bits, max_bits, lo_hi, d0,
                threads=(n_grp, 1, 1), group_size=(256, 1, 1),
            )
            lib.dd_chord_sa_bwd_q64_3d(
                go_c, ds_saved, a_sa_i32, w_sa_f32, max_bits, max_bits, lo_hi, d1,
                threads=(ctx.n_sa, 1, 1),
            )
            lib_dd.q64_finalize_f32(lo_hi, max_bits, grad_other, df, threads=(n_sc, 1, 1))
        else:
            fn_b = _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "dd_chord_sa_bwd_q64_3d", dev)
            fn_f = _get_cuda_kernel("ddiffeo_3d", _CUDA_DDIFFEO_3D, "q64_finalize_f32", dev)
            gx = min(_ceil_div(ctx.n_sa, 256), 1_048_576)
            gx_s = min(_ceil_div(n_sc, 256), 1_048_576)
            fn_b(grid=(gx, 1, 1), block=(256, 1, 1), args=[go_c, ds_saved, a_sa_i32, w_sa_f32, max_bits, max_bits, lo_hi, ctx.n_sa, ctx.k_other, 0])
            fn_b(grid=(gx, 1, 1), block=(256, 1, 1), args=[go_c, ds_saved, a_sa_i32, w_sa_f32, max_bits, max_bits, lo_hi, ctx.n_sa, ctx.k_other, 1])
            fn_f(grid=(gx_s, 1, 1), block=(256, 1, 1), args=[lo_hi, max_bits, grad_other, n_sc, 0])
        return grad_other, None, None, None, None, None


class FusedDDHingeLSE1D(torch.autograd.Function):
    """Fused ``w_lse * active_lse(v, beta) + w_sq * sum(v^2) + w_lin * sum(v)`` over ``(B_rows, N)``
    where ``v = relu(thr - x)`` (``lower_bound=True``) or ``v = relu(x - thr)`` (``lower_bound=False``).
    Returns ``(loss_scalar, vmax_per_row)`` with ``vmax_per_row`` detached."""

    @staticmethod
    def forward(
        ctx,
        x_2d: torch.Tensor,
        thr_t: torch.Tensor,
        lower_bound: bool,
        thr_per_elem: bool,
        beta: float,
        w_lse: float,
        w_sq: float,
        w_lin: float,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        dev = x_2d.device
        b_rows, n_elem = int(x_2d.shape[0]), int(x_2d.shape[1])
        x_c = x_2d if x_2d.is_contiguous() else x_2d.contiguous()
        thr_c = thr_t if thr_t.is_contiguous() else thr_t.contiguous()

        if n_elem == 0 or b_rows == 0:
            z = torch.zeros((), device=dev, dtype=torch.float32)
            vm = torch.zeros((b_rows,), device=dev, dtype=torch.float32)
            xm = torch.full((b_rows,), float("inf"), device=dev, dtype=torch.float32)
            ctx.empty = True
            ctx.shape = x_2d.shape
            return z, vm, xm

        ctx.empty = False
        use_mps = has_mps_shader_backend(dev)
        n_blocks = _ceil_div(n_elem, 256)
        flags = (1 if lower_bound else 0) | ((1 if thr_per_elem else 0) << 1)
        stats_blk = torch.empty((b_rows, n_blocks, 4), device=dev, dtype=torch.float32)
        exp_blk = torch.empty((b_rows, n_blocks), device=dev, dtype=torch.float32)

        if use_mps:
            lib = _get_msl_lib("r2_3d", _MSL_R2_3D)
            dims_s = _cached_int4(dev, n_elem, b_rows, flags, n_blocks)
            cfg_e = _cached_float4(dev, float(beta), 0.0, 0.0, 0.0)
            lib.dd_hinge_stats_2d(
                x_c, thr_c, stats_blk, dims_s,
                threads=(n_blocks * 256, b_rows, 1), group_size=(256, 1, 1),
            )
            vmax_row = stats_blk[:, :, 0].amax(dim=1).contiguous()
            s1_row = stats_blk[:, :, 1].sum(dim=1)
            s2_row = stats_blk[:, :, 2].sum(dim=1)
            xmin_row = stats_blk[:, :, 3].amin(dim=1)
            if float(w_lse) != 0.0:
                lib.dd_hinge_exp_2d(
                    x_c, thr_c, vmax_row, exp_blk, dims_s, cfg_e,
                    threads=(n_blocks * 256, b_rows, 1), group_size=(256, 1, 1),
                )
                s_exp_row = exp_blk.sum(dim=1).contiguous()
            else:
                s_exp_row = torch.ones_like(vmax_row)
        else:
            fn_st = _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "dd_hinge_stats_2d", dev)
            fn_ex = _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "dd_hinge_exp_2d", dev)
            fn_st(
                grid=(int(n_blocks), int(b_rows), 1),
                block=(256, 1, 1),
                args=[x_c, thr_c, stats_blk, n_elem, b_rows, flags, n_blocks],
            )
            vmax_row = stats_blk[:, :, 0].amax(dim=1).contiguous()
            s1_row = stats_blk[:, :, 1].sum(dim=1)
            s2_row = stats_blk[:, :, 2].sum(dim=1)
            xmin_row = stats_blk[:, :, 3].amin(dim=1)
            if float(w_lse) != 0.0:
                fn_ex(
                    grid=(int(n_blocks), int(b_rows), 1),
                    block=(256, 1, 1),
                    args=[x_c, thr_c, vmax_row, exp_blk, n_elem, b_rows, flags, n_blocks, float(beta)],
                )
                s_exp_row = exp_blk.sum(dim=1).contiguous()
            else:
                s_exp_row = torch.ones_like(vmax_row)

        del stats_blk, exp_blk
        lse_row = torch.where(
            vmax_row > 0.0,
            vmax_row + torch.log(s_exp_row.clamp_min(1.0)) / float(beta),
            torch.zeros_like(vmax_row),
        )
        loss = (float(w_lse) * lse_row + float(w_sq) * s2_row + float(w_lin) * s1_row).sum()
        ctx.use_mps = use_mps
        ctx.flags = flags
        ctx.params = (float(beta), float(w_lse), 2.0 * float(w_sq), float(w_lin))
        ctx.save_for_backward(x_c, thr_c, vmax_row, s_exp_row)
        ctx.mark_non_differentiable(vmax_row, xmin_row)
        return loss, vmax_row, xmin_row

    @staticmethod
    def backward(ctx, grad_loss: torch.Tensor, _grad_vmax: torch.Tensor, _grad_xmin: torch.Tensor):
        if getattr(ctx, "empty", False) or not ctx.needs_input_grad[0]:
            gx = torch.zeros(ctx.shape, device=grad_loss.device, dtype=torch.float32) if ctx.needs_input_grad[0] else None
            return gx, None, None, None, None, None, None, None
        x_c, thr_c, vmax_row, s_exp_row = ctx.saved_tensors
        dev = x_c.device
        b_rows, n_elem = int(x_c.shape[0]), int(x_c.shape[1])
        grad_x = torch.empty_like(x_c)
        go_c = grad_loss.reshape(1).to(torch.float32).contiguous()
        beta, w_lse, w_sq2, w_lin = ctx.params

        if ctx.use_mps:
            lib = _get_msl_lib("r2_3d", _MSL_R2_3D)
            dims_t = _cached_int4(dev, n_elem, b_rows, ctx.flags, 0)
            cfg_t = _cached_float4(dev, beta, w_lse, w_sq2, w_lin)
            lib.dd_hinge_bwd_2d(
                x_c, thr_c, vmax_row, s_exp_row, go_c, grad_x, dims_t, cfg_t, threads=(n_elem, b_rows, 1)
            )
        else:
            fn_bw = _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "dd_hinge_bwd_2d", dev)
            gx = min(_ceil_div(n_elem, 256), 1_048_576)
            gy = min(int(b_rows), 65535)
            fn_bw(
                grid=(gx, gy, 1),
                block=(256, 1, 1),
                args=[x_c, thr_c, vmax_row, s_exp_row, go_c, grad_x, n_elem, b_rows, ctx.flags, beta, w_lse, w_sq2, w_lin],
            )
        return grad_x, None, None, None, None, None, None, None


def fused_in_bounds_pair_3d(c_norm: torch.Tensor, y_norm: torch.Tensor) -> Optional[torch.Tensor]:
    """Single-launch ``((c_norm in [-1, 1]^3) & (y_norm in [-1, 1]^3)).unsqueeze(1).float()`` on MPS & CUDA NVRTC."""
    if (
        c_norm.ndim != 5
        or c_norm.shape[-1] != 3
        or y_norm.shape != c_norm.shape
        or c_norm.dtype != torch.float32
        or y_norm.dtype != torch.float32
        or (torch.is_grad_enabled() and (c_norm.requires_grad or y_norm.requires_grad))
    ):
        return None
    dev = c_norm.device
    use_mps = has_mps_shader_backend(dev)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(dev)
    if not (use_mps or use_cuda):
        return None
    b_sz, nz, ny, nx, _ = c_norm.shape
    n_tot = int(b_sz * nz * ny * nx)
    if n_tot == 0:
        return torch.empty((b_sz, 1, nz, ny, nx), device=dev, dtype=torch.float32)

    fn_cu = None
    lib = None
    if use_mps:
        lib = _get_msl_lib("r2_3d", _MSL_R2_3D)
        if lib is None:
            return None
    if use_cuda:
        fn_cu = _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "in_bounds_pair_3d", dev)
        if fn_cu is None:
            return None

    c_c = c_norm if c_norm.is_contiguous() else c_norm.contiguous()
    y_c = y_norm if y_norm.is_contiguous() else y_norm.contiguous()
    out = torch.empty((b_sz, 1, nz, ny, nx), device=dev, dtype=torch.float32)

    if use_mps:
        dims_t = _cached_int4(dev, n_tot, 0, 0, 0)
        lib.in_bounds_pair_3d(c_c, y_c, out, dims_t, threads=(n_tot, 1, 1))
    else:
        gx = min(_ceil_div(n_tot, 256), 1_048_576)
        fn_cu(grid=(gx, 1, 1), block=(256, 1, 1), args=[c_c, y_c, out, n_tot])
    return out


def fused_syn_cfl_prepare_3d(
    grad_l: torch.Tensor,
    grad_r: torch.Tensor,
    x_phys: torch.Tensor,
    warp_l2r: torch.Tensor,
    warp_r2l: torch.Tensor,
    spacing_xyz: Sequence[float],
    effective_cfl: float,
    m_cfl: torch.Tensor,
    b_cfl: torch.Tensor,
    *,
    antisymmetric: bool = True,
    lagrangian: bool = True,
    use_analytical_gradients: bool = False,
) -> Optional[Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]]:
    """Fused 3-D SyN CFL step preparation:
    1. Reduces ``max_norm_l, max_norm_r`` over ``grad_l, grad_r`` in voxel units,
    2. Computes CFL-scaled (and optionally antisymmetrized) ``(delta_l, delta_r)``,
       returning channels-first ``(1, 3, Z, Y, X)`` when ``lagrangian=True`` (ready for ``F.grid_sample``
       with zero ``.movedim`` overhead) or channels-last ``(1, Z, Y, X, 3)`` when ``lagrangian=False``,
    3. Computes normalized pullback coordinates ``(coords_norm_l, coords_norm_r)`` ``(1, Z, Y, X, 3)``
       in the same kernel pass!
    """
    if (
        grad_l.ndim != 5
        or grad_l.shape[0] != 1
        or grad_l.shape[-1] != 3
        or grad_r.shape != grad_l.shape
        or warp_l2r.shape != grad_l.shape
        or warp_r2l.shape != grad_l.shape
        or x_phys.shape != grad_l.shape
        or grad_l.dtype != torch.float32
        or (torch.is_grad_enabled() and (grad_l.requires_grad or grad_r.requires_grad))
    ):
        return None
    dev = grad_l.device
    use_mps = has_mps_shader_backend(dev)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(dev)
    if not (use_mps or use_cuda):
        return None

    _, nz, ny, nx, _ = grad_l.shape
    n_vox = int(nz * ny * nx)
    if n_vox == 0:
        return None

    fn_n = None
    fn_d = None
    lib = None
    if use_mps:
        lib = _get_msl_lib("r2_3d", _MSL_R2_3D)
        if lib is None:
            return None
    if use_cuda:
        fn_n = _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "syn_cfl_norm_blocks_3d", dev)
        fn_d = _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "syn_cfl_delta_coords_3d", dev)
        if fn_n is None or fn_d is None:
            return None

    gl_c = grad_l if grad_l.is_contiguous() else grad_l.contiguous()
    gr_c = grad_r if grad_r.is_contiguous() else grad_r.contiguous()
    xp_c = x_phys if x_phys.is_contiguous() else x_phys.contiguous()
    wl_c = warp_l2r.detach()
    wr_c = warp_r2l.detach()
    if not wl_c.is_contiguous():
        wl_c = wl_c.contiguous()
    if not wr_c.is_contiguous():
        wr_c = wr_c.contiguous()
    mc_c = m_cfl if m_cfl.is_contiguous() else m_cfl.contiguous()
    bc_c = b_cfl if b_cfl.is_contiguous() else b_cfl.contiguous()

    # Match _scaled_sq_sum(grad_l, sp_flat, divide=True) component-for-component (0, 1, 2)
    s0, s1, s2 = float(spacing_xyz[0]), float(spacing_xyz[1]), float(spacing_xyz[2])
    inv_sz2 = 1.0 / max(s0 * s0, 1e-24)
    inv_sy2 = 1.0 / max(s1 * s1, 1e-24)
    inv_sx2 = 1.0 / max(s2 * s2, 1e-24)

    n_blocks = _ceil_div(n_vox, 256)
    norm_blk = torch.empty((n_blocks, 2), device=dev, dtype=torch.float32)

    if use_mps:
        dims_n = _cached_int4(dev, n_vox, 0, 0, 0)
        isp_t = _cached_float4(dev, inv_sz2, inv_sy2, inv_sx2, 0.0)
        lib.syn_cfl_norm_blocks_3d(
            gl_c, gr_c, norm_blk, dims_n, isp_t,
            threads=(n_blocks * 256, 1, 1), group_size=(256, 1, 1),
        )
    else:
        fn_n(
            grid=(int(n_blocks), 1, 1),
            block=(256, 1, 1),
            args=[gl_c, gr_c, norm_blk, n_vox, inv_sz2, inv_sy2, inv_sx2],
        )

    max_norms = norm_blk.amax(dim=0).sqrt_()
    del norm_blk
    safe_norms = max_norms if use_analytical_gradients else torch.clamp(max_norms, min=1e-8)
    scales_lr = torch.where(max_norms > 1e-12, float(effective_cfl) / safe_norms, torch.zeros_like(max_norms)).contiguous()

    cf_delta = bool(lagrangian)
    d_shape = (1, 3, nz, ny, nx) if cf_delta else (1, nz, ny, nx, 3)
    delta_l_out = torch.empty(d_shape, device=dev, dtype=torch.float32)
    delta_r_out = torch.empty(d_shape, device=dev, dtype=torch.float32)
    coords_l_out = torch.empty((1, nz, ny, nx, 3), device=dev, dtype=torch.float32)
    coords_r_out = torch.empty((1, nz, ny, nx, 3), device=dev, dtype=torch.float32)
    flags = (1 if antisymmetric else 0) | ((1 if lagrangian else 0) << 1) | ((1 if cf_delta else 0) << 2)

    if use_mps:
        dims_d = _cached_int4(dev, n_vox, flags, 0, 0)
        lib.syn_cfl_delta_coords_3d(
            gl_c, gr_c, xp_c, wl_c, wr_c, scales_lr, mc_c, bc_c,
            delta_l_out, delta_r_out, coords_l_out, coords_r_out, dims_d,
            threads=(n_vox, 1, 1),
        )
    else:
        gx = min(_ceil_div(n_vox, 256), 1_048_576)
        fn_d(
            grid=(gx, 1, 1),
            block=(256, 1, 1),
            args=[
                gl_c, gr_c, xp_c, wl_c, wr_c, scales_lr, mc_c, bc_c,
                delta_l_out, delta_r_out, coords_l_out, coords_r_out, n_vox, flags,
            ],
        )
    return delta_l_out, delta_r_out, coords_l_out, coords_r_out


def fused_bspline_sample_cidx_3d(
    c_pad: torch.Tensor,
    cidx_b: torch.Tensor,
    shape_xyz: Sequence[int],
    *,
    check_inside: bool = False,
    defaultvalue: float = 0.0,
    scales: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Single-launch 64-tap 3-D cubic B-spline evaluation on mirror-padded coefficients
    ``c_pad`` ``(B, C, nz+4, ny+4, nx+4)`` at continuous indices ``cidx_b`` ``(1|B, N_pts, 3)``.
    Eliminates 8 separate ``F.grid_sample`` launches and all intermediate coordinate/weight buffers."""
    if (
        c_pad.ndim != 5
        or cidx_b.ndim != 3
        or cidx_b.shape[-1] != 3
        or c_pad.dtype != torch.float32
        or cidx_b.dtype != torch.float32
        or len(shape_xyz) != 3
        or (torch.is_grad_enabled() and (c_pad.requires_grad or cidx_b.requires_grad))
    ):
        return None
    b_sz, n_ch = int(c_pad.shape[0]), int(c_pad.shape[1])
    b_cidx, n_pts = int(cidx_b.shape[0]), int(cidx_b.shape[1])
    if b_cidx not in (1, b_sz):
        return None
    nx, ny, nz = int(shape_xyz[0]), int(shape_xyz[1]), int(shape_xyz[2])
    if c_pad.shape[2:] != (nz + 4, ny + 4, nx + 4):
        return None

    dev = c_pad.device
    use_mps = has_mps_shader_backend(dev)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(dev)
    if not (use_mps or use_cuda):
        return None

    n_rows = b_sz * n_ch
    if n_pts == 0 or n_rows == 0:
        return torch.empty((b_sz, n_ch, n_pts), device=dev, dtype=torch.float32)

    fn_cu = None
    lib = None
    if use_mps:
        lib = _get_msl_lib("r2_3d", _MSL_R2_3D)
        if lib is None:
            return None
    if use_cuda:
        fn_cu = _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "bspline_sample_cidx_3d", dev)
        if fn_cu is None:
            return None

    cp_c = c_pad if c_pad.is_contiguous() else c_pad.contiguous()
    ci_c = cidx_b if cidx_b.is_contiguous() else cidx_b.contiguous()
    has_scale = scales is not None
    if has_scale:
        sc_t = scales.to(device=dev, dtype=torch.float32)
        if sc_t.numel() == b_sz and n_ch > 1:
            sc_t = sc_t.reshape(b_sz, 1).expand(b_sz, n_ch).reshape(n_rows)
        elif sc_t.numel() == n_rows:
            sc_t = sc_t.reshape(n_rows)
        else:
            return None
        sc_c = sc_t if sc_t.is_contiguous() else sc_t.contiguous()
    else:
        sc_c = _cached_zero_vec3(dev)

    cidx_bcast = (b_cidx == 1) and (b_sz > 1 or b_cidx == 1)
    flags = (1 if cidx_bcast else 0) | ((1 if check_inside else 0) << 1) | ((1 if has_scale else 0) << 2)
    out = torch.empty((b_sz, n_ch, n_pts), device=dev, dtype=torch.float32)

    if use_mps:
        dims0 = _cached_int4(dev, n_pts, b_sz, n_ch, flags)
        dims1 = _cached_int4(dev, nx, ny, nz, 0)
        cfg = _cached_float4(dev, float(defaultvalue), 0.0, 0.0, 0.0)
        lib.bspline_sample_cidx_3d(cp_c, ci_c, sc_c, out, dims0, dims1, cfg, threads=(n_pts, n_rows, 1))
    else:
        gx = min(_ceil_div(n_pts, 256), 1_048_576)
        gy = min(int(n_rows), 65535)
        fn_cu(
            grid=(gx, gy, 1),
            block=(256, 1, 1),
            args=[cp_c, ci_c, sc_c, out, n_pts, b_sz, n_ch, flags, nx, ny, nz, float(defaultvalue)],
        )
    return out


def fused_bspline_sample_affine_3d(
    c_pad: torch.Tensor,
    m_idx_b34: torch.Tensor,
    ref_shape_xyz: Sequence[int],
    shape_xyz: Sequence[int],
    *,
    defaultvalue: float = 0.0,
    scales: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Single-launch 3-D affine + 64-tap cubic B-spline volume resampling on ``c_pad``
    ``(B, 1, nz+4, ny+4, nx+4)`` with voxel-to-index matrix ``m_idx_b34`` ``(B, 3, 4)``,
    returning ``(B, rz, ry, rx)`` with zero ``F.affine_grid`` or 8-tap intermediate buffers."""
    if (
        c_pad.ndim != 5
        or c_pad.shape[1] != 1
        or m_idx_b34.ndim != 3
        or m_idx_b34.shape[1:] != (3, 4)
        or m_idx_b34.shape[0] != c_pad.shape[0]
        or c_pad.dtype != torch.float32
        or m_idx_b34.dtype != torch.float32
        or len(ref_shape_xyz) != 3
        or len(shape_xyz) != 3
        or (torch.is_grad_enabled() and (c_pad.requires_grad or m_idx_b34.requires_grad))
    ):
        return None
    b_sz = int(c_pad.shape[0])
    rx, ry, rz = int(ref_shape_xyz[0]), int(ref_shape_xyz[1]), int(ref_shape_xyz[2])
    nx, ny, nz = int(shape_xyz[0]), int(shape_xyz[1]), int(shape_xyz[2])
    if c_pad.shape[2:] != (nz + 4, ny + 4, nx + 4):
        return None

    dev = c_pad.device
    use_mps = has_mps_shader_backend(dev)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(dev)
    if not (use_mps or use_cuda):
        return None

    n_vox = rx * ry * rz
    if n_vox == 0 or b_sz == 0:
        return torch.empty((b_sz, rz, ry, rx), device=dev, dtype=torch.float32)

    fn_cu = None
    lib = None
    if use_mps:
        lib = _get_msl_lib("r2_3d", _MSL_R2_3D)
        if lib is None:
            return None
    if use_cuda:
        fn_cu = _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "bspline_sample_affine_3d", dev)
        if fn_cu is None:
            return None

    cp_c = c_pad if c_pad.is_contiguous() else c_pad.contiguous()
    mi_c = m_idx_b34 if m_idx_b34.is_contiguous() else m_idx_b34.contiguous()
    has_scale = scales is not None
    if has_scale:
        sc_t = scales.to(device=dev, dtype=torch.float32).reshape(b_sz)
        sc_c = sc_t if sc_t.is_contiguous() else sc_t.contiguous()
    else:
        sc_c = _cached_zero_vec3(dev)

    flags = 1 if has_scale else 0
    out = torch.empty((b_sz, rz, ry, rx), device=dev, dtype=torch.float32)

    if use_mps:
        dims0 = _cached_int4(dev, rx, ry, rz, b_sz)
        dims1 = _cached_int4(dev, nx, ny, nz, flags)
        cfg = _cached_float4(dev, float(defaultvalue), 0.0, 0.0, 0.0)
        lib.bspline_sample_affine_3d(cp_c, mi_c, sc_c, out, dims0, dims1, cfg, threads=(n_vox, b_sz, 1))
    else:
        gx = min(_ceil_div(n_vox, 256), 1_048_576)
        gy = min(int(b_sz), 65535)
        fn_cu(
            grid=(gx, gy, 1),
            block=(256, 1, 1),
            args=[cp_c, mi_c, sc_c, out, rx, ry, rz, b_sz, nx, ny, nz, flags, float(defaultvalue)],
        )
    return out


class RigidTrilinearSamplePoints3D(torch.autograd.Function):
    """Single-launch rigid/affine 3-D point sampling ``I_b(A_{b,m} Xc + c_{b,m}) * scale_{b,m}``
    with deterministic SIMD/warp-shuffle analytical central-difference backward on MPS & CUDA NVRTC.

    Eliminates ``(B*M, S, 3)`` coordinate buffers and 3-channel 4-D spatial gradient volumes."""

    @staticmethod
    def forward(
        ctx,
        mov_4d: torch.Tensor,
        xc: torch.Tensor,
        a_mat: torch.Tensor,
        c_vec: torch.Tensor,
        scale_q: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        dev = mov_4d.device
        b_mov, nz, ny, nx = (int(d) for d in mov_4d.shape)
        n_pts = int(xc.shape[0])
        m_poses = int(a_mat.shape[1])
        q_tot = b_mov * m_poses
        has_scale = scale_q is not None

        ctx.use_mps = has_mps_shader_backend(dev)
        ctx.dims = (n_pts, b_mov, m_poses, nx, ny, nz)
        ctx.has_scale = has_scale

        if n_pts == 0 or q_tot == 0:
            ctx.empty = True
            return torch.empty((b_mov, m_poses, n_pts), device=dev, dtype=torch.float32)

        ctx.empty = False
        mov_c = mov_4d if mov_4d.is_contiguous() else mov_4d.contiguous()
        xc_c = xc if xc.is_contiguous() else xc.contiguous()
        am_c = a_mat.detach()
        if not am_c.is_contiguous():
            am_c = am_c.contiguous()
        cv_c = c_vec.detach()
        if not cv_c.is_contiguous():
            cv_c = cv_c.contiguous()
        if has_scale:
            sc_c = scale_q.detach()
            if not sc_c.is_contiguous():
                sc_c = sc_c.contiguous()
        else:
            sc_c = _cached_zero_vec3(dev)

        flags = 1 if has_scale else 0
        out = torch.empty((b_mov, m_poses, n_pts), device=dev, dtype=torch.float32)

        if ctx.use_mps:
            dims0 = _cached_int4(dev, n_pts, b_mov, m_poses, flags)
            dims1 = _cached_int4(dev, nx, ny, nz, 0)
            lib = _get_msl_lib("r2_3d", _MSL_R2_3D)
            lib.rigid_sample_pts_fwd_3d(
                mov_c, xc_c, am_c, cv_c, sc_c, out, dims0, dims1, threads=(n_pts, q_tot, 1)
            )
        else:
            fn = _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "rigid_sample_pts_fwd_3d", dev)
            if fn is None:
                raise RuntimeError("rigid_sample_pts_fwd_3d CUDA kernel unavailable")
            gx = min(_ceil_div(n_pts, 256), 1_048_576)
            gy = min(int(q_tot), 65535)
            fn(
                grid=(gx, gy, 1),
                block=(256, 1, 1),
                args=[mov_c, xc_c, am_c, cv_c, sc_c, out, n_pts, b_mov, m_poses, flags, nx, ny, nz],
            )

        if ctx.needs_input_grad[2] or ctx.needs_input_grad[3] or (has_scale and ctx.needs_input_grad[4]):
            ctx.save_for_backward(mov_c, xc_c, am_c, cv_c, sc_c)
        return out

    @staticmethod
    def backward(ctx, grad_out: torch.Tensor):
        need_a = bool(ctx.needs_input_grad[2])
        need_c = bool(ctx.needs_input_grad[3])
        need_sc = bool(ctx.has_scale and ctx.needs_input_grad[4])
        if not (need_a or need_c or need_sc):
            return None, None, None, None, None

        n_pts, b_mov, m_poses, nx, ny, nz = ctx.dims
        dev = grad_out.device
        if getattr(ctx, "empty", False):
            ga = torch.zeros((b_mov, m_poses, 3, 3), device=dev, dtype=torch.float32) if need_a else None
            gc = torch.zeros((b_mov, m_poses, 3), device=dev, dtype=torch.float32) if need_c else None
            gs = torch.zeros((b_mov, m_poses), device=dev, dtype=torch.float32) if need_sc else None
            return None, None, ga, gc, gs

        mov_c, xc_c, am_c, cv_c, sc_c = ctx.saved_tensors
        go_c = grad_out.detach()
        if not go_c.is_contiguous():
            go_c = go_c.contiguous()

        q_tot = b_mov * m_poses
        n_blk = min(_ceil_div(n_pts, 256), 64)
        flags = (1 if ctx.has_scale else 0) | (2 if need_sc else 0)
        out_blk = torch.empty((q_tot, n_blk, 13), device=dev, dtype=torch.float32)

        if ctx.use_mps:
            dims0 = _cached_int4(dev, n_pts, b_mov, m_poses, n_blk)
            dims1 = _cached_int4(dev, nx, ny, nz, flags)
            lib = _get_msl_lib("r2_3d", _MSL_R2_3D)
            lib.rigid_sample_pts_bwd_3d(
                mov_c, xc_c, am_c, cv_c, sc_c, go_c, out_blk, dims0, dims1,
                threads=(n_blk * 256, q_tot, 1), group_size=(256, 1, 1),
            )
        else:
            fn_bw = _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "rigid_sample_pts_bwd_3d", dev)
            if fn_bw is None:
                raise RuntimeError("rigid_sample_pts_bwd_3d CUDA kernel unavailable")
            gy = min(int(q_tot), 65535)
            fn_bw(
                grid=(int(n_blk), gy, 1),
                block=(256, 1, 1),
                args=[mov_c, xc_c, am_c, cv_c, sc_c, go_c, out_blk, n_pts, b_mov, m_poses, n_blk, nx, ny, nz, flags],
            )

        tot = out_blk.sum(dim=1)
        grad_a = tot[:, :9].reshape(b_mov, m_poses, 3, 3) if need_a else None
        grad_c = tot[:, 9:12].reshape(b_mov, m_poses, 3) if need_c else None
        grad_sc = tot[:, 12].reshape(b_mov, m_poses) if need_sc else None
        return None, None, grad_a, grad_c, grad_sc


def rigid_trilinear_sample_points_3d(
    mov: torch.Tensor,
    xc: torch.Tensor,
    a_mat: torch.Tensor,
    c_vec: torch.Tensor,
    scale_q: Optional[torch.Tensor] = None,
) -> Optional[torch.Tensor]:
    """Fused 3-D rigid/affine point sampling + optional Jacobian/gain scale on MPS & CUDA NVRTC.

    Computes ``trilinear_zeros(mov[b], A[b, m] @ xc[s] + c[b, m]) * scale_q[b, m]`` with analytical
    central-difference gradients matching ``AnalyticalGridSample``, returning ``None`` when custom
    kernels are unavailable or inputs are unsupported.
    """
    if mov.ndim == 5:
        if mov.shape[1] != 1:
            return None
        mov_4d = mov.squeeze(1)
    elif mov.ndim == 4:
        mov_4d = mov
    else:
        return None

    if (
        xc.ndim != 2
        or xc.shape[1] != 3
        or mov_4d.dtype != torch.float32
        or xc.dtype != torch.float32
        or a_mat.dtype != torch.float32
        or c_vec.dtype != torch.float32
        or min(int(d) for d in mov_4d.shape[1:]) < 2
        or (torch.is_grad_enabled() and (mov_4d.requires_grad or xc.requires_grad))
    ):
        return None

    b_mov = int(mov_4d.shape[0])
    if a_mat.ndim == 3:
        if a_mat.shape != (b_mov, 3, 3) or c_vec.shape != (b_mov, 3):
            return None
        if scale_q is not None and (scale_q.shape != (b_mov,) or scale_q.dtype != torch.float32):
            return None
        squeeze_m = True
        a_in = a_mat.unsqueeze(1)
        c_in = c_vec.unsqueeze(1)
        s_in = None if scale_q is None else scale_q.unsqueeze(1)
    elif a_mat.ndim == 4:
        m_poses = int(a_mat.shape[1])
        if a_mat.shape != (b_mov, m_poses, 3, 3) or c_vec.shape != (b_mov, m_poses, 3):
            return None
        if scale_q is not None and (scale_q.shape != (b_mov, m_poses) or scale_q.dtype != torch.float32):
            return None
        squeeze_m = False
        a_in = a_mat
        c_in = c_vec
        s_in = scale_q
    else:
        return None

    dev = mov_4d.device
    if not (xc.device == dev and a_in.device == dev and c_in.device == dev and (s_in is None or s_in.device == dev)):
        return None
    use_mps = has_mps_shader_backend(dev)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(dev)
    if not (use_mps or use_cuda):
        return None
    if use_mps:
        if _get_msl_lib("r2_3d", _MSL_R2_3D) is None:
            return None
    if use_cuda:
        if (
            _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "rigid_sample_pts_fwd_3d", dev) is None
            or _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "rigid_sample_pts_bwd_3d", dev) is None
        ):
            return None

    out = RigidTrilinearSamplePoints3D.apply(mov_4d, xc, a_in, c_in, s_in)
    return out.squeeze(1) if squeeze_m else out


def _launch_rigid_sample_parzen_joint_hist_3d(
    *,
    use_mps: bool,
    cuda_fn,
    dev: torch.device,
    mov_c: torch.Tensor,
    xc_c: torch.Tensor,
    am_c: torch.Tensor,
    cv_c: torch.Tensor,
    sc_c: torch.Tensor,
    inv_c: torch.Tensor,
    fi_i_c: torch.Tensor,
    fi_w_c: torch.Tensor,
    pw_gpu: torch.Tensor,
    n_pts: int,
    b_mov: int,
    m_poses: int,
    nx: int,
    ny: int,
    nz: int,
    k_bins: int,
    min_val: float,
    max_val: float,
    pad: float,
    lo: float,
    has_scale: bool,
    per_frame_fi: bool,
    has_pw: bool,
    pw_bcast: bool,
    want_ov: bool,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Run ``rigid_sample_parzen_joint_hist_3d`` forward and reduce deterministic MI terms."""
    q_tot = b_mov * m_poses
    block_sz = _select_parzen_block_sz(n_pts, q_tot)
    n_blocks = max(1, (n_pts + block_sz - 1) // block_sz)
    flags = (
        (1 if per_frame_fi else 0)
        | ((1 if has_pw else 0) << 1)
        | ((1 if pw_bcast else 0) << 2)
        | ((1 if has_scale else 0) << 3)
        | ((1 if want_ov else 0) << 4)
    )
    joint_blocks = torch.empty((q_tot, n_blocks, k_bins, k_bins), device=dev, dtype=torch.float32)
    ov_blocks = torch.empty((q_tot, n_blocks, 2), device=dev, dtype=torch.float32) if want_ov else _cached_zero_vec3(dev)
    scale_bin = (float(k_bins - 1) - 2.0 * float(pad)) / (float(max_val) - float(min_val))

    if use_mps:
        dims0 = _cached_int4(dev, n_pts, b_mov, m_poses, block_sz)
        dims1 = _cached_int4(dev, nx, ny, nz, k_bins | (flags << 16))
        cfg0 = _cached_float4(dev, float(min_val), float(max_val), float(scale_bin), float(pad))
        cfg1 = _cached_float4(dev, float(lo), 0.0, 0.0, 0.0)
        lib = _get_msl_lib("r2_3d", _MSL_R2_3D)
        lib.rigid_sample_parzen_joint_hist_3d(
            mov_c, xc_c, am_c, cv_c, sc_c, inv_c, fi_i_c, fi_w_c, pw_gpu,
            joint_blocks, ov_blocks, dims0, dims1, cfg0, cfg1,
            threads=(n_blocks * 64, min(q_tot, 65535), 1), group_size=(64, 1, 1),
        )
    else:
        cuda_fn(
            grid=(int(n_blocks), min(int(q_tot), 65535), 1),
            block=(64, 1, 1),
            args=[
                mov_c, xc_c, am_c, cv_c, sc_c, inv_c, fi_i_c, fi_w_c, pw_gpu,
                joint_blocks, ov_blocks,
                int(n_pts), int(b_mov), int(m_poses), int(block_sz),
                int(nx), int(ny), int(nz), int(k_bins | (flags << 16)),
                float(min_val), float(max_val), float(scale_bin), float(pad), float(lo),
            ],
        )

    joint = joint_blocks.sum(dim=1)
    del joint_blocks
    total_sum = joint.sum(dim=(1, 2), keepdim=True) + 1e-12
    pxy = joint / total_sum
    px = pxy.sum(dim=2, keepdim=True)
    py = pxy.sum(dim=1, keepdim=True)
    ratio = pxy / (px * py + 1e-12)
    losses = -torch.sum(pxy * torch.log(torch.clamp(ratio, min=1e-12)), dim=(1, 2))
    ov_sum = (ov_blocks.sum(dim=1) / float(n_pts)) if want_ov else None
    if want_ov:
        del ov_blocks
    return losses, ratio, total_sum, ov_sum


class RigidSampleMattesMIFunction(torch.autograd.Function):
    """Single-launch fused 3-D rigid/affine sampling + Parzen Mattes MI with analytical backward."""

    @staticmethod
    def forward(
        ctx,
        mov_c: torch.Tensor,
        xc_c: torch.Tensor,
        a_in: torch.Tensor,
        c_in: torch.Tensor,
        s_arg: Optional[torch.Tensor],
        inv_c: torch.Tensor,
        fi_i_c: torch.Tensor,
        fi_w_c: torch.Tensor,
        pw_gpu: torch.Tensor,
        meta: tuple,
    ):
        (
            use_mps, cuda_fn, squeeze_m, b_mov, m_poses, n_pts, nx, ny, nz,
            k_bins, min_val, max_val, pad, lo, has_scale, per_frame_fi, has_pw, pw_bcast, want_ov, exact_trilinear_grad,
        ) = meta
        dev = mov_c.device
        q_tot = b_mov * m_poses
        out_shape = (b_mov,) if squeeze_m else (b_mov, m_poses)

        if n_pts == 0 or q_tot == 0:
            ctx.empty = True
            ctx.dev = dev
            ctx.dims = (n_pts, b_mov, m_poses, nx, ny, nz, k_bins)
            ctx.has_scale = has_scale
            z_loss = torch.zeros(out_shape, device=dev, dtype=torch.float32)
            if want_ov:
                z_ov = torch.zeros_like(z_loss)
                z_oob = torch.zeros_like(z_loss)
                ctx.mark_non_differentiable(z_ov, z_oob)
                return z_loss, z_ov, z_oob
            return z_loss

        am_c = a_in.detach()
        if not am_c.is_contiguous():
            am_c = am_c.contiguous()
        cv_c = c_in.detach()
        if not cv_c.is_contiguous():
            cv_c = cv_c.contiguous()
        if has_scale:
            sc_c = s_arg.detach()
            if not sc_c.is_contiguous():
                sc_c = sc_c.contiguous()
        else:
            sc_c = _cached_zero_vec3(dev)

        losses, ratio, total_sum, ov_sum = _launch_rigid_sample_parzen_joint_hist_3d(
            use_mps=use_mps, cuda_fn=cuda_fn, dev=dev,
            mov_c=mov_c, xc_c=xc_c, am_c=am_c, cv_c=cv_c, sc_c=sc_c,
            inv_c=inv_c, fi_i_c=fi_i_c, fi_w_c=fi_w_c, pw_gpu=pw_gpu,
            n_pts=n_pts, b_mov=b_mov, m_poses=m_poses, nx=nx, ny=ny, nz=nz,
            k_bins=k_bins, min_val=min_val, max_val=max_val, pad=pad, lo=lo,
            has_scale=has_scale, per_frame_fi=per_frame_fi, has_pw=has_pw,
            pw_bcast=pw_bcast, want_ov=want_ov,
        )
        ctx.empty = False
        ctx.dev = dev
        ctx.use_mps = use_mps
        ctx.use_cuda = not use_mps
        ctx.dims = (n_pts, b_mov, m_poses, nx, ny, nz, k_bins)
        ctx.cfg = (float(min_val), float(max_val), float((float(k_bins - 1) - 2.0 * float(pad)) / (float(max_val) - float(min_val))), float(pad), float(lo))
        ctx.has_scale = has_scale
        ctx.per_frame_fi = per_frame_fi
        ctx.has_pw = has_pw
        ctx.pw_bcast = pw_bcast
        ctx.exact_trilinear_grad = bool(exact_trilinear_grad)
        ctx.save_for_backward(mov_c, xc_c, am_c, cv_c, sc_c, inv_c, fi_i_c, fi_w_c, pw_gpu, ratio, total_sum)
        losses_out = losses.view(out_shape)
        if want_ov:
            ov_in = ov_sum[:, 0].view(out_shape)
            ov_oob = ov_sum[:, 1].view(out_shape)
            ctx.mark_non_differentiable(ov_in, ov_oob)
            return losses_out, ov_in, ov_oob
        return losses_out

    @staticmethod
    def backward(ctx, *grad_outs):
        grad_out = grad_outs[0]
        need_a = ctx.needs_input_grad[2]
        need_c = ctx.needs_input_grad[3]
        need_sc = bool(ctx.has_scale and ctx.needs_input_grad[4])
        if not (need_a or need_c or need_sc) or grad_out is None:
            return None, None, None, None, None, None, None, None, None, None

        n_pts, b_mov, m_poses, nx, ny, nz, k_bins = ctx.dims
        dev = getattr(ctx, "dev", grad_out.device)
        if getattr(ctx, "empty", False):
            ga = torch.zeros((b_mov, m_poses, 3, 3), device=dev, dtype=torch.float32) if need_a else None
            gc = torch.zeros((b_mov, m_poses, 3), device=dev, dtype=torch.float32) if need_c else None
            gs = torch.zeros((b_mov, m_poses), device=dev, dtype=torch.float32) if need_sc else None
            return None, None, ga, gc, gs, None, None, None, None, None

        mov_c, xc_c, am_c, cv_c, sc_c, inv_c, fi_i_c, fi_w_c, pw_gpu, ratio, total_sum = ctx.saved_tensors
        q_tot = b_mov * m_poses
        m_mat = (-(1.0 + torch.log(torch.clamp(ratio, min=1e-12))) / total_sum) * grad_out.to(torch.float32).reshape(q_tot, 1, 1)
        if not m_mat.is_contiguous():
            m_mat = m_mat.contiguous()

        n_blk = min(_ceil_div(n_pts, 256), max(64, 512 // max(q_tot, 1)))
        min_v, max_v, scale_bin, pad, lo = ctx.cfg
        flags = (
            (1 if ctx.per_frame_fi else 0)
            | ((1 if ctx.has_pw else 0) << 1)
            | ((1 if ctx.pw_bcast else 0) << 2)
            | ((1 if ctx.has_scale else 0) << 3)
            | ((1 if need_sc else 0) << 4)
            | ((1 if getattr(ctx, "exact_trilinear_grad", False) else 0) << 5)
        )
        out_blk = torch.empty((q_tot, n_blk, 13), device=dev, dtype=torch.float32)

        if ctx.use_mps:
            dims0 = _cached_int4(dev, n_pts, b_mov, m_poses, n_blk)
            dims1 = _cached_int4(dev, nx, ny, nz, k_bins | (flags << 16))
            cfg0 = _cached_float4(dev, min_v, max_v, scale_bin, pad)
            cfg1 = _cached_float4(dev, lo, 0.0, 0.0, 0.0)
            lib = _get_msl_lib("r2_3d", _MSL_R2_3D)
            lib.rigid_sample_mattes_mi_bwd_3d(
                mov_c, xc_c, am_c, cv_c, sc_c, inv_c, fi_i_c, fi_w_c, pw_gpu, m_mat, out_blk,
                dims0, dims1, cfg0, cfg1,
                threads=(n_blk * 256, min(q_tot, 65535), 1), group_size=(256, 1, 1),
            )
        else:
            fn_bw = _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "rigid_sample_mattes_mi_bwd_3d", dev)
            if fn_bw is None:
                raise RuntimeError("rigid_sample_mattes_mi_bwd_3d CUDA kernel unavailable")
            fn_bw(
                grid=(int(n_blk), min(int(q_tot), 65535), 1),
                block=(256, 1, 1),
                args=[
                    mov_c, xc_c, am_c, cv_c, sc_c, inv_c, fi_i_c, fi_w_c, pw_gpu, m_mat, out_blk,
                    int(n_pts), int(b_mov), int(m_poses), int(n_blk),
                    int(nx), int(ny), int(nz), int(k_bins | (flags << 16)),
                    float(min_v), float(max_v), float(scale_bin), float(pad), float(lo),
                ],
            )

        tot = out_blk.sum(dim=1)
        grad_a = tot[:, :9].reshape(b_mov, m_poses, 3, 3) if need_a else None
        grad_c = tot[:, 9:12].reshape(b_mov, m_poses, 3) if need_c else None
        grad_sc = tot[:, 12].reshape(b_mov, m_poses) if need_sc else None
        return None, None, grad_a, grad_c, grad_sc, None, None, None, None, None


def rigid_sample_mattes_mi_3d(
    mov: torch.Tensor,
    xc: torch.Tensor,
    a_mat: torch.Tensor,
    c_vec: torch.Tensor,
    fi_idx4: torch.Tensor,
    fi_w4: torch.Tensor,
    *,
    num_bins: int,
    lo: float,
    inv_span2_b: Union[float, torch.Tensor],
    min_val: float = -1.0,
    max_val: float = 1.0,
    pad: float = 2.0,
    scale_q: Optional[torch.Tensor] = None,
    point_weights: Optional[torch.Tensor] = None,
    return_overlap_stats: bool = False,
    _return_detached_overlap: bool = False,
    exact_trilinear_grad: bool = False,
) -> Optional[Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor, torch.Tensor]]]:
    """Single-launch fused 3-D rigid/affine point sampling + linear rescale + deterministic Parzen MI (with analytical autograd)."""
    k_bins = int(num_bins)
    if k_bins < 6 or k_bins > 64:
        return None

    if mov.ndim == 5:
        if int(mov.shape[1]) != 1:
            return None
        mov_4d = mov.squeeze(1)
    elif mov.ndim == 4:
        mov_4d = mov
    else:
        return None

    if (
        xc.ndim != 2
        or int(xc.shape[1]) != 3
        or mov_4d.dtype != torch.float32
        or xc.dtype != torch.float32
        or a_mat.dtype != torch.float32
        or c_vec.dtype != torch.float32
        or min(int(d) for d in mov_4d.shape[1:]) < 2
    ):
        return None

    need_grad = bool(
        torch.is_grad_enabled()
        and (
            a_mat.requires_grad
            or c_vec.requires_grad
            or (scale_q is not None and scale_q.requires_grad)
        )
    )
    if need_grad and (
        return_overlap_stats
        or mov_4d.requires_grad
        or xc.requires_grad
        or fi_idx4.requires_grad
        or fi_w4.requires_grad
        or (point_weights is not None and point_weights.requires_grad)
        or (isinstance(inv_span2_b, torch.Tensor) and inv_span2_b.requires_grad)
    ):
        return None

    b_mov, nz, ny, nx = (int(d) for d in mov_4d.shape)
    n_pts = int(xc.shape[0])
    if a_mat.ndim == 3:
        if a_mat.shape != (b_mov, 3, 3) or c_vec.shape != (b_mov, 3):
            return None
        if scale_q is not None and (scale_q.shape != (b_mov,) or scale_q.dtype != torch.float32):
            return None
        squeeze_m = True
        m_poses = 1
        a_in = a_mat.unsqueeze(1)
        c_in = c_vec.unsqueeze(1)
        s_in = None if scale_q is None else scale_q.unsqueeze(1)
    elif a_mat.ndim == 4:
        m_poses = int(a_mat.shape[1])
        if a_mat.shape != (b_mov, m_poses, 3, 3) or c_vec.shape != (b_mov, m_poses, 3):
            return None
        if scale_q is not None and (scale_q.shape != (b_mov, m_poses) or scale_q.dtype != torch.float32):
            return None
        squeeze_m = False
        a_in = a_mat
        c_in = c_vec
        s_in = scale_q
    else:
        return None

    dev = mov_4d.device
    if not (
        xc.device == dev
        and a_in.device == dev
        and c_in.device == dev
        and fi_idx4.device == dev
        and fi_w4.device == dev
        and (s_in is None or s_in.device == dev)
    ):
        return None

    use_mps = has_mps_shader_backend(dev)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(dev)
    if not (use_mps or use_cuda):
        return None

    cuda_fn = None
    if use_mps:
        if _get_msl_lib("r2_3d", _MSL_R2_3D) is None:
            return None
    if use_cuda:
        cuda_fn = _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "rigid_sample_parzen_joint_hist_3d", dev)
        if cuda_fn is None:
            return None
        if need_grad and _get_cuda_kernel("r2_3d", _CUDA_R2_3D, "rigid_sample_mattes_mi_bwd_3d", dev) is None:
            return None

    q_tot = b_mov * m_poses
    out_shape = (b_mov,) if squeeze_m else (b_mov, m_poses)
    if (n_pts == 0 or q_tot == 0) and not need_grad:
        z_loss = torch.zeros(out_shape, device=dev, dtype=torch.float32)
        if return_overlap_stats:
            return z_loss, torch.zeros_like(z_loss), torch.zeros_like(z_loss)
        return z_loss

    fi_i = fi_idx4.detach()
    fi_w = fi_w4.detach().to(torch.float32)
    if fi_i.ndim == 3 and int(fi_i.shape[0]) == 1 and b_mov > 1:
        fi_i = fi_i.squeeze(0)
        fi_w = fi_w.squeeze(0)
    if fi_i.ndim == 2:
        if fi_i.shape != (n_pts, 4) or fi_w.shape != (n_pts, 4):
            return None
        per_frame_fi = False
    elif fi_i.ndim == 3:
        fi_b = int(fi_i.shape[0])
        if fi_i.shape[1:] != (n_pts, 4) or fi_w.shape != fi_i.shape:
            return None
        if fi_b < b_mov and b_mov % fi_b == 0:
            fi_rep = b_mov // fi_b
            fi_i = fi_i.repeat_interleave(fi_rep, dim=0)
            fi_w = fi_w.repeat_interleave(fi_rep, dim=0)
        elif fi_b != b_mov:
            return None
        per_frame_fi = True
    else:
        return None

    has_pw = point_weights is not None
    pw_bcast = False
    if has_pw:
        pw_d = point_weights.detach().to(device=dev, dtype=torch.float32)
        if pw_d.ndim == 1 or (pw_d.ndim == 2 and int(pw_d.shape[0]) == 1):
            pw_bcast = True
            pw_t = pw_d.reshape(n_pts)
        elif pw_d.ndim == 2 and int(pw_d.shape[1]) == n_pts:
            pw_b = int(pw_d.shape[0])
            if pw_b < b_mov and b_mov % pw_b == 0:
                pw_t = pw_d.repeat_interleave(b_mov // pw_b, dim=0)
            elif pw_b == b_mov:
                pw_t = pw_d
            else:
                return None
        else:
            return None
        pw_gpu = pw_t if pw_t.is_contiguous() else pw_t.contiguous()
    else:
        pw_gpu = _cached_zero_vec3(dev)

    if isinstance(inv_span2_b, torch.Tensor):
        inv_t = inv_span2_b.detach().to(device=dev, dtype=torch.float32).reshape(-1)
        if int(inv_t.numel()) == 1:
            inv_t = inv_t.expand(b_mov)
        elif int(inv_t.numel()) != b_mov:
            return None
        inv_c = inv_t if inv_t.is_contiguous() else inv_t.contiguous()
    else:
        inv_c = torch.full((b_mov,), float(inv_span2_b), device=dev, dtype=torch.float32)

    mov_c = mov_4d.detach()
    if not mov_c.is_contiguous():
        mov_c = mov_c.contiguous()
    xc_c = xc.detach()
    if not xc_c.is_contiguous():
        xc_c = xc_c.contiguous()
    has_scale = s_in is not None
    fi_i_c = (fi_i if fi_i.dtype == torch.int32 else fi_i.to(torch.int32)).contiguous()
    fi_w_c = fi_w if fi_w.is_contiguous() else fi_w.contiguous()

    if need_grad:
        meta = (
            use_mps, cuda_fn, squeeze_m, b_mov, m_poses, n_pts, nx, ny, nz,
            k_bins, float(min_val), float(max_val), float(pad), float(lo),
            has_scale, per_frame_fi, has_pw, pw_bcast, bool(_return_detached_overlap),
            bool(exact_trilinear_grad),
        )
        return RigidSampleMattesMIFunction.apply(
            mov_c, xc_c, a_in, c_in, s_in, inv_c, fi_i_c, fi_w_c, pw_gpu, meta
        )

    am_c = a_in.detach()
    if not am_c.is_contiguous():
        am_c = am_c.contiguous()
    cv_c = c_in.detach()
    if not cv_c.is_contiguous():
        cv_c = cv_c.contiguous()
    if has_scale:
        sc_c = s_in.detach()
        if not sc_c.is_contiguous():
            sc_c = sc_c.contiguous()
    else:
        sc_c = _cached_zero_vec3(dev)

    want_ov = bool(return_overlap_stats)
    losses, _, _, ov_sum = _launch_rigid_sample_parzen_joint_hist_3d(
        use_mps=use_mps, cuda_fn=cuda_fn, dev=dev,
        mov_c=mov_c, xc_c=xc_c, am_c=am_c, cv_c=cv_c, sc_c=sc_c,
        inv_c=inv_c, fi_i_c=fi_i_c, fi_w_c=fi_w_c, pw_gpu=pw_gpu,
        n_pts=n_pts, b_mov=b_mov, m_poses=m_poses, nx=nx, ny=ny, nz=nz,
        k_bins=k_bins, min_val=float(min_val), max_val=float(max_val), pad=float(pad), lo=float(lo),
        has_scale=has_scale, per_frame_fi=per_frame_fi, has_pw=has_pw,
        pw_bcast=pw_bcast, want_ov=want_ov,
    )
    losses = losses.view(out_shape)
    if want_ov:
        return losses, ov_sum[:, 0].view(out_shape), ov_sum[:, 1].view(out_shape)
    return losses


# ---------------------------------------------------------------------------
# Dual-backend Metal MSL + NVIDIA CUDA NVRTC 3-D L1-diamond binary mask dilation
# ---------------------------------------------------------------------------

_MSL_DILATE_MASK_3D = r"""
#include <metal_stdlib>
using namespace metal;

kernel void dilate_mask_l1_3d(
    device const uchar* src [[buffer(0)]],
    device uchar* dst [[buffer(1)]],
    constant int4& dims [[buffer(2)]],
    constant int4& cfg [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]]
) {
    // dims = (nx, ny, nz, b_sz), cfg = (r_step, 0, 0, 0)
    int x = int(gid.x);
    int y = int(gid.y);
    int zb = int(gid.z);
    int nx = dims.x;
    int ny = dims.y;
    int nz = dims.z;
    int b_sz = dims.w;
    if (x >= nx || y >= ny || zb >= nz * b_sz) return;

    int b = zb / nz;
    int z = zb - b * nz;
    long yx = long(ny) * long(nx);
    long base = long(b) * long(nz) * yx;
    long idx = base + long(z) * yx + long(y) * long(nx) + long(x);

    int r = cfg.x;
    uchar hit = src[idx];
    if (!hit) {
        if (r == 1) {
            if (x > 0 && src[idx - 1]) hit = 1;
            else if (x + 1 < nx && src[idx + 1]) hit = 1;
            else if (y > 0 && src[idx - nx]) hit = 1;
            else if (y + 1 < ny && src[idx + nx]) hit = 1;
            else if (z > 0 && src[idx - yx]) hit = 1;
            else if (z + 1 < nz && src[idx + yx]) hit = 1;
        } else {
            for (int dz = -r; dz <= r && !hit; ++dz) {
                int zz = z + dz;
                if (zz < 0 || zz >= nz) continue;
                int rem_y = r - (dz < 0 ? -dz : dz);
                long z_off = base + long(zz) * yx;
                for (int dy = -rem_y; dy <= rem_y && !hit; ++dy) {
                    int yy = y + dy;
                    if (yy < 0 || yy >= ny) continue;
                    int rem_x = rem_y - (dy < 0 ? -dy : dy);
                    int x0 = x - rem_x;
                    int x1 = x + rem_x;
                    if (x0 < 0) x0 = 0;
                    if (x1 >= nx) x1 = nx - 1;
                    long row = z_off + long(yy) * long(nx);
                    for (int xx = x0; xx <= x1; ++xx) {
                        if (src[row + xx]) {
                            hit = 1;
                            break;
                        }
                    }
                }
            }
        }
    }
    dst[idx] = hit ? 1 : 0;
}
"""

_CUDA_DILATE_MASK_3D = r"""
extern "C" __global__ void dilate_mask_l1_3d(
    const unsigned char* __restrict__ src,
    unsigned char* __restrict__ dst,
    int nx,
    int ny,
    int nz,
    int b_sz,
    int r_step
) {
    long long yx = (long long)ny * (long long)nx;
    int zb_tot = nz * b_sz;
    for (int zb = (int)blockIdx.z * (int)blockDim.z + (int)threadIdx.z;
         zb < zb_tot;
         zb += (int)gridDim.z * (int)blockDim.z) {
        int b = zb / nz;
        int z = zb - b * nz;
        long long base = (long long)b * (long long)nz * yx;
        for (int y = (int)blockIdx.y * (int)blockDim.y + (int)threadIdx.y;
             y < ny;
             y += (int)gridDim.y * (int)blockDim.y) {
            int x = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
            if (x >= nx) continue;
            long long idx = base + (long long)z * yx + (long long)y * (long long)nx + (long long)x;
            unsigned char hit = src[idx];
            if (!hit) {
                if (r_step == 1) {
                    if (x > 0 && src[idx - 1]) hit = 1;
                    else if (x + 1 < nx && src[idx + 1]) hit = 1;
                    else if (y > 0 && src[idx - nx]) hit = 1;
                    else if (y + 1 < ny && src[idx + nx]) hit = 1;
                    else if (z > 0 && src[idx - yx]) hit = 1;
                    else if (z + 1 < nz && src[idx + yx]) hit = 1;
                } else {
                    for (int dz = -r_step; dz <= r_step && !hit; ++dz) {
                        int zz = z + dz;
                        if (zz < 0 || zz >= nz) continue;
                        int rem_y = r_step - (dz < 0 ? -dz : dz);
                        long long z_off = base + (long long)zz * yx;
                        for (int dy = -rem_y; dy <= rem_y && !hit; ++dy) {
                            int yy = y + dy;
                            if (yy < 0 || yy >= ny) continue;
                            int rem_x = rem_y - (dy < 0 ? -dy : dy);
                            int x0 = x - rem_x;
                            int x1 = x + rem_x;
                            if (x0 < 0) x0 = 0;
                            if (x1 >= nx) x1 = nx - 1;
                            long long row = z_off + (long long)yy * (long long)nx;
                            for (int xx = x0; xx <= x1; ++xx) {
                                if (src[row + xx]) {
                                    hit = 1;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            dst[idx] = hit ? 1 : 0;
        }
    }
}
"""


def fused_dilate_mask_l1_3d(mask_4d: torch.Tensor, radius: int) -> Optional[torch.Tensor]:
    """Single-pass ``r <= 2`` (or multi-pass ``r > 2``) binary 3-D L1-diamond dilation on MPS and CUDA.

    Operates directly on 1-byte ``uint8`` masks (4x lower DRAM traffic than float32 ``F.conv3d``)
    and bypasses ``MPSGraph`` 3-D convolution lowering overhead while remaining 100% bitwise
    identical to repeated 6-neighbor dilation across CPU, Apple MPS, and NVIDIA CUDA.
    """
    r_rem = int(radius)
    if mask_4d.ndim != 4 or r_rem <= 0 or mask_4d.numel() == 0:
        return None
    dev = mask_4d.device
    use_mps = has_mps_shader_backend(dev)
    use_cuda = (not use_mps) and has_cuda_nvrtc_backend(dev)
    if not (use_mps or use_cuda):
        return None

    cuda_fn = None
    lib = None
    if use_mps:
        lib = _get_msl_lib("dilate_mask_3d", _MSL_DILATE_MASK_3D)
        if lib is None:
            return None
    if use_cuda:
        cuda_fn = _get_cuda_kernel("dilate_mask_3d", _CUDA_DILATE_MASK_3D, "dilate_mask_l1_3d", dev)
        if cuda_fn is None:
            return None

    b_sz, nz, ny, nx = (int(d) for d in mask_4d.shape)
    cur = mask_4d.to(torch.uint8)
    if not cur.is_contiguous():
        cur = cur.contiguous()
    nxt = torch.empty_like(cur)

    if use_mps:
        dims_t = _cached_int4(dev, nx, ny, nz, b_sz)
        while r_rem > 0:
            r_step = 2 if r_rem >= 2 else 1
            cfg_t = _cached_int4(dev, r_step, 0, 0, 0)
            lib.dilate_mask_l1_3d(cur, nxt, dims_t, cfg_t, threads=(nx, ny, nz * b_sz))
            cur, nxt = nxt, cur
            r_rem -= r_step
    else:
        gx = _ceil_div(nx, 8)
        gy = min(_ceil_div(ny, 8), 65535)
        gz = min(_ceil_div(nz * b_sz, 4), 65535)
        while r_rem > 0:
            r_step = 2 if r_rem >= 2 else 1
            cuda_fn(
                grid=(gx, gy, gz),
                block=(8, 8, 4),
                args=[cur, nxt, int(nx), int(ny), int(nz), int(b_sz), int(r_step)],
            )
            cur, nxt = nxt, cur
            r_rem -= r_step

    return cur.to(torch.bool)



