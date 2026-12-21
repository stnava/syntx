"""
Executed C++ twin verification of all runtime-compiled CUDA NVRTC and Metal MSL 3-D kernels
in ``syntx.core.kernels`` and ``syntx.core.smoothing``.

Because CI / macOS developer workstations do not necessarily have a physical NVIDIA GPU,
this suite compiles the exact ``_CUDA_*_3D`` C++ kernel source strings (and ``_MSL_SEP_GAUSS_3D``)
with ``clang++ -O2 -std=c++17 -shared`` against a minimal host C++ execution shim
(``__global__``, ``__device__``, ``__shared__``, ``__syncthreads()`` multi-thread barrier,
and ``atomicAdd``), wires them into ``syntx.core.kernels`` through the exact ``_CudaKernel``
argument ABI (``Tensor -> void*``, ``int -> c_int``, ``float -> c_double``), and verifies
numerical parity against reference PyTorch operators on non-trivial 3-D oblique and
anisotropic tensors.
"""

from __future__ import annotations

import atexit
import ctypes
import hashlib
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable

import numpy as np
import pytest
import torch
import torch.nn.functional as F

import syntx.core.kernels as K
from syntx.core.jacobian import compute_physical_jacobian_determinant
from syntx.core.losses.cross_correlation import _get_window_count_views
from syntx.core.losses.mutual_information import _eval_4tap_splines
from syntx.core.smoothing import get_cached_gaussian_kernel_1d, separable_gaussian_filter
from syntx.transforms import ContinuousField, _sample_field_itk

_CLANGXX = shutil.which("clang++") or shutil.which("g++")
_BUILD_DIR = Path(tempfile.mkdtemp(prefix="syntx_cuda_twin_"))
_COMPILED_DYLIBS: dict[str, ctypes.CDLL] = {}


def _cleanup_build_dir() -> None:
    for lib in list(_COMPILED_DYLIBS.values()):
        try:
            if hasattr(lib, "host_pool_shutdown"):
                lib.host_pool_shutdown()
        except Exception:
            pass
    _COMPILED_DYLIBS.clear()
    shutil.rmtree(_BUILD_DIR, ignore_errors=True)


atexit.register(_cleanup_build_dir)


_CUDA_HOST_SHIM_HEADER = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include <condition_variable>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

struct dim3 {
    int x;
    int y;
    int z;
};

static dim3 gridDim{1, 1, 1};
static dim3 blockDim{1, 1, 1};
static dim3 blockIdx{0, 0, 0};
static thread_local dim3 threadIdx{0, 0, 0};

class HostBlockBarrier {
public:
    void reset(int count) {
        std::lock_guard<std::mutex> lk(mu_);
        threshold_ = count > 1 ? count : 1;
        count_ = threshold_;
        gen_ = 0;
    }
    void wait() {
        if (threshold_ <= 1) return;
        std::unique_lock<std::mutex> lk(mu_);
        int g = gen_;
        if (--count_ == 0) {
            ++gen_;
            count_ = threshold_;
            cv_.notify_all();
        } else {
            cv_.wait(lk, [this, g] { return gen_ != g; });
        }
    }
private:
    std::mutex mu_;
    std::condition_variable cv_;
    int threshold_ = 1;
    int count_ = 1;
    int gen_ = 0;
};

static HostBlockBarrier g_host_barrier;

class HostThreadPool {
public:
    void ensure_size(int n_threads) {
        if ((int)workers_.size() == n_threads) return;
        shutdown();
        if (n_threads <= 1) return;
        stop_ = false;
        n_workers_ = n_threads;
        for (int t = 0; t < n_threads; ++t) {
            workers_.emplace_back([this, t] { worker_loop(t); });
        }
    }

    void run_block(const std::function<void()>& fn) {
        if (n_workers_ <= 1) {
            threadIdx = {0, 0, 0};
            fn();
            return;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            task_ = fn;
            remaining_ = n_workers_;
            ++epoch_;
        }
        cv_start_.notify_all();
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this] { return remaining_ == 0; });
    }

    void shutdown() {
        if (workers_.empty()) return;
        {
            std::lock_guard<std::mutex> lk(mu_);
            stop_ = true;
            ++epoch_;
        }
        cv_start_.notify_all();
        for (auto& w : workers_) {
            if (w.joinable()) w.join();
        }
        workers_.clear();
        n_workers_ = 0;
    }

    ~HostThreadPool() { shutdown(); }

private:
    void worker_loop(int tid) {
        int seen_epoch = 0;
        while (true) {
            std::function<void()> local_fn;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_start_.wait(lk, [this, seen_epoch] { return stop_ || epoch_ != seen_epoch; });
                if (stop_) return;
                seen_epoch = epoch_;
                local_fn = task_;
            }
            threadIdx = {tid, 0, 0};
            local_fn();
            {
                std::lock_guard<std::mutex> lk(mu_);
                if (--remaining_ == 0) {
                    cv_done_.notify_one();
                }
            }
        }
    }

    std::mutex mu_;
    std::condition_variable cv_start_;
    std::condition_variable cv_done_;
    std::vector<std::thread> workers_;
    std::function<void()> task_;
    int n_workers_ = 0;
    int epoch_ = 0;
    int remaining_ = 0;
    bool stop_ = false;
};

static HostThreadPool g_host_pool;

extern "C" void host_pool_shutdown() {
    g_host_pool.shutdown();
}

static void host_launch_1thread(
    int gx, int gy, int gz,
    int bx, int by, int bz,
    const std::function<void()>& fn
) {
    gridDim = {gx, gy, gz};
    blockDim = {bx, by, bz};
    g_host_barrier.reset(1);
    for (int iz = 0; iz < gz; ++iz) {
        for (int iy = 0; iy < gy; ++iy) {
            for (int ix = 0; ix < gx; ++ix) {
                blockIdx = {ix, iy, iz};
                for (int tz = 0; tz < bz; ++tz) {
                    for (int ty = 0; ty < by; ++ty) {
                        for (int tx = 0; tx < bx; ++tx) {
                            threadIdx = {tx, ty, tz};
                            fn();
                        }
                    }
                }
            }
        }
    }
}

static void host_launch_mt_1d(
    int gx, int gy, int gz,
    int bx,
    const std::function<void()>& fn
) {
    // Clamp OS worker count to a power-of-two <= 4 so __shared__ and __syncthreads()
    // execute across real concurrent threads without CPU contention.
    int eff_bx = 1;
    if (bx >= 4) eff_bx = 4;
    else if (bx >= 2) eff_bx = 2;

    gridDim = {gx, gy, gz};
    blockDim = {eff_bx, 1, 1};
    g_host_barrier.reset(eff_bx);
    g_host_pool.ensure_size(eff_bx);

    for (int iz = 0; iz < gz; ++iz) {
        for (int iy = 0; iy < gy; ++iy) {
            for (int ix = 0; ix < gx; ++ix) {
                blockIdx = {ix, iy, iz};
                g_host_pool.run_block(fn);
            }
        }
    }
}

#define __global__
#define __device__
#define __shared__ static
#define __syncthreads() g_host_barrier.wait()

inline float atomicAdd(float* addr, float val) {
    uint32_t expected = 0, desired = 0;
    __atomic_load(reinterpret_cast<uint32_t*>(addr), &expected, __ATOMIC_RELAXED);
    do {
        float cur = 0.0f;
        std::memcpy(&cur, &expected, sizeof(float));
        float nxt = cur + val;
        std::memcpy(&desired, &nxt, sizeof(float));
    } while (!__atomic_compare_exchange(
        reinterpret_cast<uint32_t*>(addr),
        &expected,
        &desired,
        false,
        __ATOMIC_SEQ_CST,
        __ATOMIC_RELAXED
    ));
    float prev = 0.0f;
    std::memcpy(&prev, &expected, sizeof(float));
    return prev;
}

extern "C" __global__ void test_atomic_add_probe(float* dst, int n) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        atomicAdd(dst, 1.25f);
    }
}
"""


def _parse_cuda_kernels(cuda_src: str) -> list[tuple[str, list[tuple[str, str]], bool]]:
    """Parse ``extern "C" __global__ void <name>(...)`` signatures and detect ``__syncthreads()``."""
    results = []
    pat = re.compile(r'extern\s+"C"\s+__global__\s+void\s+(\w+)\s*\(([^)]*)\)\s*\{', re.MULTILINE)
    for m in pat.finditer(cuda_src):
        kname = m.group(1)
        raw_params = [p.strip() for p in m.group(2).split(",") if p.strip()]
        params: list[tuple[str, str]] = []
        for rp in raw_params:
            rp_clean = rp.replace("__restrict__", " ").strip()
            toks = rp_clean.rsplit(None, 1)
            ptype, pname = toks[0].strip(), toks[1].strip()
            while pname.startswith("*"):
                ptype += "*"
                pname = pname[1:].strip()
            params.append((ptype, pname))
        # Find matching closing brace of kernel body to inspect __syncthreads
        brace_depth = 1
        pos = m.end()
        while pos < len(cuda_src) and brace_depth > 0:
            if cuda_src[pos] == "{":
                brace_depth += 1
            elif cuda_src[pos] == "}":
                brace_depth -= 1
            pos += 1
        body = cuda_src[m.end() : pos]
        uses_sync = "__syncthreads" in body
        results.append((kname, params, uses_sync))
    return results


def _compile_cuda_source_as_dylib(cuda_src: str) -> tuple[ctypes.CDLL, dict[str, tuple[list[str], bool]]]:
    """Compile a CUDA C++ source string + auto-generated ``launch_<kernel>`` C wrappers via ``clang++``."""
    assert _CLANGXX is not None, "clang++ / g++ compiler is required for C++ twin kernel tests"
    full_src_for_parse = _CUDA_HOST_SHIM_HEADER + "\n" + cuda_src
    parsed = _parse_cuda_kernels(full_src_for_parse)
    sig_meta: dict[str, tuple[list[str], bool]] = {}

    wrappers: list[str] = []
    for kname, params, uses_sync in parsed:
        sig_meta[kname] = ([pt for pt, _ in params], uses_sync)
        param_decl = ", ".join(f"{pt} {pn}" for pt, pn in params)
        call_args = ", ".join(pn for _, pn in params)
        if uses_sync:
            wrappers.append(
                f'extern "C" void launch_{kname}(int gx, int gy, int gz, int bx, int by, int bz, {param_decl}) {{\n'
                f"    (void)by; (void)bz;\n"
                f"    host_launch_mt_1d(gx, gy, gz, bx, [&]() {{ {kname}({call_args}); }});\n"
                f"}}\n"
            )
        else:
            wrappers.append(
                f'extern "C" void launch_{kname}(int gx, int gy, int gz, int bx, int by, int bz, {param_decl}) {{\n'
                f"    host_launch_1thread(gx, gy, gz, bx, by, bz, [&]() {{ {kname}({call_args}); }});\n"
                f"}}\n"
            )

    cpp_code = full_src_for_parse + "\n" + "\n".join(wrappers)
    digest = hashlib.sha256(cpp_code.encode("utf-8")).hexdigest()[:16]
    dylib = _COMPILED_DYLIBS.get(digest)
    if dylib is None:
        cpp_path = _BUILD_DIR / f"k_{digest}.cpp"
        so_path = _BUILD_DIR / f"k_{digest}.dylib"
        cpp_path.write_text(cpp_code, encoding="utf-8")
        subprocess.run(
            [_CLANGXX, "-O2", "-std=c++17", "-shared", "-fPIC", "-pthread", str(cpp_path), "-o", str(so_path)],
            check=True,
            capture_output=True,
            text=True,
        )
        dylib = ctypes.CDLL(str(so_path))
        _COMPILED_DYLIBS[digest] = dylib
    return dylib, sig_meta


def _make_host_cuda_compiler() -> Callable[[str, str], Callable]:
    """Return a drop-in ``torch.cuda._compile_kernel(cuda_src, kernel_name)`` backed by ``clang++``."""

    def _compile(cuda_src: str, kernel_name: str):
        dylib, sig_meta = _compile_cuda_source_as_dylib(cuda_src)
        if kernel_name not in sig_meta:
            raise RuntimeError(f"Kernel {kernel_name!r} not found in CUDA source")
        ptypes, _ = sig_meta[kernel_name]
        fn = getattr(dylib, f"launch_{kernel_name}")
        c_argtypes = [ctypes.c_int] * 6
        for pt in ptypes:
            if "*" in pt:
                c_argtypes.append(ctypes.c_void_p)
            elif pt == "int":
                c_argtypes.append(ctypes.c_int)
            elif pt == "double":
                c_argtypes.append(ctypes.c_double)
            else:
                raise TypeError(f"Unexpected C++ parameter type {pt!r} in {kernel_name} (expected ptr, int, or double)")
        fn.argtypes = c_argtypes
        fn.restype = None

        def _launcher(
            grid: tuple[int, int, int] = (1, 1, 1),
            block: tuple[int, int, int] = (1, 1, 1),
            args: list | None = None,
            shared_mem: int = 0,
            stream=None,
        ) -> None:
            _ = (shared_mem, stream)
            call_args = [int(grid[0]), int(grid[1]), int(grid[2]), int(block[0]), int(block[1]), int(block[2])]
            assert args is not None and len(args) == len(ptypes), (
                f"{kernel_name}: expected {len(ptypes)} args, got {0 if args is None else len(args)}"
            )
            # Match PyTorch _CudaKernel.__call__ strict type marshaling!
            for idx_a, (arg, pt) in enumerate(zip(args, ptypes)):
                if isinstance(arg, torch.Tensor):
                    assert "*" in pt, f"{kernel_name} arg {idx_a}: Tensor passed to scalar {pt}"
                    assert arg.device.type == "cpu", "CPU twin test tensors must reside on CPU"
                    call_args.append(ctypes.c_void_p(arg.data_ptr()))
                elif isinstance(arg, int) and not isinstance(arg, bool):
                    assert pt == "int", f"{kernel_name} arg {idx_a}: Python int passed to {pt}"
                    call_args.append(ctypes.c_int(arg))
                elif isinstance(arg, float):
                    assert pt == "double", (
                        f"{kernel_name} arg {idx_a}: Python float is marshaled as ctypes.c_double by "
                        f"torch.cuda._compile_kernel, so CUDA parameter MUST be double (got {pt!r})!"
                    )
                    call_args.append(ctypes.c_double(arg))
                else:
                    raise TypeError(f"{kernel_name} arg {idx_a}: unsupported type {type(arg)}")
            fn(*call_args)

        return _launcher

    return _compile


@pytest.fixture()
def mock_cuda_nvrtc_on_cpu(monkeypatch):
    """Route ``has_cuda_nvrtc_backend`` and ``torch.cuda._compile_kernel`` to the compiled C++ twin."""
    monkeypatch.delenv("SYNTX_DISABLE_CUSTOM_KERNELS", raising=False)
    monkeypatch.setattr(K, "_DISABLE_CUSTOM_KERNELS", False)
    monkeypatch.setattr(K, "_CUDA_NVRTC_FAILED", False)
    monkeypatch.setattr(K, "_CUDA_NVRTC_WARNED", False)
    monkeypatch.setattr(K, "_CUDA_KERNEL_CACHE", {})
    monkeypatch.setattr(K, "has_mps_shader_backend", lambda device=None: False)
    monkeypatch.setattr(
        K,
        "has_cuda_nvrtc_backend",
        lambda device=None: (not K._custom_kernels_disabled()) and (not K._CUDA_NVRTC_FAILED),
    )
    monkeypatch.setattr(torch.cuda, "_compile_kernel", _make_host_cuda_compiler(), raising=False)
    yield


def _make_oblique_direction_3d(reflect_x: bool = False) -> np.ndarray:
    ax, ay, az = math.radians(24.0), math.radians(-17.0), math.radians(13.0)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(ax), -math.sin(ax)], [0.0, math.sin(ax), math.cos(ax)]])
    ry = np.array([[math.cos(ay), 0.0, math.sin(ay)], [0.0, 1.0, 0.0], [-math.sin(ay), 0.0, math.cos(ay)]])
    rz = np.array([[math.cos(az), -math.sin(az), 0.0], [math.sin(az), math.cos(az), 0.0], [0.0, 0.0, 1.0]])
    d = rz @ ry @ rx
    if reflect_x:
        d = d @ np.diag([-1.0, 1.0, 1.0])
    return d


# ==============================================================================
# 1. Executed C++ Twin Parity for All 6+1 CUDA Kernels
# ==============================================================================


@pytest.mark.parametrize("reflect_x", [False, True])
def test_cuda_jacobian_det_3d_oblique_anisotropic_parity(monkeypatch, reflect_x: bool):
    torch.manual_seed(101)
    spacing = (1.35, 0.92, 2.40)  # ANTs (x, y, z)
    direction = _make_oblique_direction_3d(reflect_x=reflect_x)
    disp = 0.25 * torch.randn(2, 11, 15, 17, 3, dtype=torch.float32)
    disp.is_physical = True

    # Reference PyTorch implementation (custom kernels disabled)
    monkeypatch.setenv("SYNTX_DISABLE_CUSTOM_KERNELS", "1")
    det_ref = compute_physical_jacobian_determinant(disp, spacing=spacing, direction=direction)
    disp_norm = 0.04 * torch.randn(2, 11, 15, 17, 3, dtype=torch.float32)
    det_norm_ref = compute_physical_jacobian_determinant(disp_norm)

    # Compiled CUDA C++ kernel on CPU
    monkeypatch.delenv("SYNTX_DISABLE_CUSTOM_KERNELS", raising=False)
    monkeypatch.setattr(K, "_DISABLE_CUSTOM_KERNELS", False)
    monkeypatch.setattr(K, "_CUDA_NVRTC_FAILED", False)
    monkeypatch.setattr(K, "_CUDA_KERNEL_CACHE", {})
    monkeypatch.setattr(K, "has_mps_shader_backend", lambda device=None: False)
    monkeypatch.setattr(K, "has_cuda_nvrtc_backend", lambda device=None: not K._custom_kernels_disabled())
    monkeypatch.setattr(torch.cuda, "_compile_kernel", _make_host_cuda_compiler(), raising=False)

    det_cuda = compute_physical_jacobian_determinant(disp, spacing=spacing, direction=direction)
    det_norm_cuda = compute_physical_jacobian_determinant(disp_norm)
    assert ("jacobian_3d", "physical_jac_det_3d") in K._CUDA_KERNEL_CACHE
    max_diff = float((det_cuda - det_ref).abs().max().item())
    max_norm_diff = float((det_norm_cuda - det_norm_ref).abs().max().item())
    assert max_diff < 1e-5, f"Physical oblique Jacobian max_diff={max_diff}"
    assert max_norm_diff < 1e-5, f"Normalized Jacobian max_diff={max_norm_diff}"

    # Autograd guard must return None so differentiable penalty paths build graphs cleanly
    disp_req = disp.clone().requires_grad_(True)
    assert K.fused_jacobian_det_3d(disp_req, (2.40, 0.92, 1.35)) is None


def test_cuda_box_mean_and_lncc_1sided_2sided_parity(monkeypatch):
    torch.manual_seed(202)
    x = torch.randn(2, 2, 11, 13, 15, dtype=torch.float32)

    monkeypatch.setenv("SYNTX_DISABLE_CUSTOM_KERNELS", "1")
    bm_ref_no_pad = K.fused_box_mean_3d(x, 5, count_include_pad=False)
    bm_ref_inc_pad = K.fused_box_mean_3d(x, 5, count_include_pad=True)

    img = torch.randn(2, 1, 12, 14, 16, dtype=torch.float32)
    # Include out-of-bounds / border coordinates around +-1.15
    grid = torch.empty(2, 10, 12, 14, 3, dtype=torch.float32).uniform_(-1.15, 1.15)
    w_ref_z, dg_ref_z = K.fused_trilinear_warp_and_grad_3d(img, grid, padding_mode="zeros")
    w_ref_b, dg_ref_b = K.fused_trilinear_warp_and_grad_3d(img[:1], grid, padding_mode="border")

    # Now enable compiled CUDA C++ twin
    monkeypatch.delenv("SYNTX_DISABLE_CUSTOM_KERNELS", raising=False)
    monkeypatch.setattr(K, "_DISABLE_CUSTOM_KERNELS", False)
    monkeypatch.setattr(K, "_CUDA_NVRTC_FAILED", False)
    monkeypatch.setattr(K, "_CUDA_KERNEL_CACHE", {})
    monkeypatch.setattr(K, "has_mps_shader_backend", lambda device=None: False)
    monkeypatch.setattr(K, "has_cuda_nvrtc_backend", lambda device=None: not K._custom_kernels_disabled())
    monkeypatch.setattr(torch.cuda, "_compile_kernel", _make_host_cuda_compiler(), raising=False)

    bm_cuda_no_pad = K.fused_box_mean_3d(x, 5, count_include_pad=False)
    bm_cuda_inc_pad = K.fused_box_mean_3d(x, 5, count_include_pad=True)
    assert float((bm_cuda_no_pad - bm_ref_no_pad).abs().max().item()) < 1e-6
    assert float((bm_cuda_inc_pad - bm_ref_inc_pad).abs().max().item()) < 1e-6

    w_cuda_z, dg_cuda_z = K.fused_trilinear_warp_and_grad_3d(img, grid, padding_mode="zeros")
    w_cuda_b, dg_cuda_b = K.fused_trilinear_warp_and_grad_3d(img[:1], grid, padding_mode="border")
    assert float((w_cuda_z - w_ref_z).abs().max().item()) < 1e-5
    assert float((dg_cuda_z - dg_ref_z).abs().max().item()) < 1e-5
    assert float((w_cuda_b - w_ref_b).abs().max().item()) < 1e-5
    assert float((dg_cuda_b - dg_ref_b).abs().max().item()) < 1e-5

    # End-to-end 1-sided affine LNCC + 2-sided symmetric LNCC vs exact PyTorch autograd
    shape_zyx = (10, 12, 14)
    ws = 5
    _, _, pad_ratios = _get_window_count_views(shape_zyx, ws, torch.device("cpu"), torch.float32)
    zz, yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, shape_zyx[0]),
        torch.linspace(-1.0, 1.0, shape_zyx[1]),
        torch.linspace(-1.0, 1.0, shape_zyx[2]),
        indexing="ij",
    )
    id_grid = torch.stack([xx, yy, zz], dim=-1).unsqueeze(0)
    warp = 0.12 * torch.randn(2, *shape_zyx, 3, dtype=torch.float32)
    m_theta = torch.tensor(_make_oblique_direction_3d()[:3, :3], dtype=torch.float32) * 0.96
    t_theta = torch.tensor([0.04, -0.03, 0.02], dtype=torch.float32)
    fi = torch.rand(1, 1, *shape_zyx, dtype=torch.float32)
    mi = torch.rand(2, 1, *shape_zyx, dtype=torch.float32)

    j_mean = K.fused_box_mean_3d(fi, ws, count_include_pad=False)
    m_c = fi - j_mean
    j_var_raw = torch.clamp(K.fused_box_mean_3d(m_c.square(), ws, count_include_pad=False), min=0.0)
    safe_j_var = torch.clamp(j_var_raw, min=1e-6)
    j_valid = j_var_raw > 1e-6

    for sq in (True, False):
        l_cuda, g_cuda = K.exact_lncc_1sided_affine_warp_loss_and_grad_3d(
            mi, id_grid, warp, m_theta, t_theta, False,
            m_c, safe_j_var, ws, pad_ratios, squared=sq, lncc_j_valid=j_valid, padding_mode="zeros",
        )
        # Autograd reference
        w_req = warp.detach().clone().requires_grad_(True)
        c_clamped = torch.clamp(id_grid + w_req, -1.0, 1.0)
        g_aff = torch.matmul(c_clamped, m_theta.t()) + t_theta
        mv_w = F.grid_sample(mi, g_aff, mode="bilinear", padding_mode="zeros", align_corners=True)
        l_vec_ref = K.BatchedLNCC3DFunction.apply(mv_w, m_c, safe_j_var, ws, sq, 1e-6, j_valid)
        l_ref = l_vec_ref.sum()
        g_ref = torch.autograd.grad(l_ref, w_req)[0]
        assert abs(float(l_cuda.item() - l_ref.item())) < 1e-5
        assert float((g_cuda - g_ref).abs().max().item()) < 1e-5

        # 2-sided symmetric LNCC
        gi = torch.clamp(id_grid + 0.08 * torch.randn_like(warp), -1.05, 1.05)
        gj = torch.clamp(id_grid + 0.08 * torch.randn_like(warp), -1.05, 1.05)
        mask_2 = (torch.rand(2, 1, *shape_zyx) > 0.15).to(torch.float32)
        l2_cuda, ggi_cuda, ggj_cuda = K.exact_lncc_2sided_loss_and_grad_3d(
            fi.expand(2, -1, -1, -1, -1), gi, mi, gj, ws, pad_ratios,
            squared=sq, in_bounds_mask=mask_2, padding_mode="border",
        )
        monkeypatch.setenv("SYNTX_DISABLE_CUSTOM_KERNELS", "1")
        l2_ref, ggi_ref, ggj_ref = K.exact_lncc_2sided_loss_and_grad_3d(
            fi.expand(2, -1, -1, -1, -1), gi, mi, gj, ws, pad_ratios,
            squared=sq, in_bounds_mask=mask_2, padding_mode="border",
        )
        monkeypatch.delenv("SYNTX_DISABLE_CUSTOM_KERNELS", raising=False)
        assert abs(float(l2_cuda.item() - l2_ref.item())) < 1e-5
        assert float((ggi_cuda - ggi_ref).abs().max().item()) < 1e-5
        assert float((ggj_cuda - ggj_ref).abs().max().item()) < 1e-5


def test_cuda_genericlabel_8corner_exact_voting(mock_cuda_nvrtc_on_cpu, monkeypatch):
    rng = np.random.default_rng(303)
    palette = np.array([0, 2, 7, 41, 1002, 1024, 1035, 2002, 2028, 2035], dtype=np.float32)
    vol_zyx = torch.from_numpy(rng.choice(palette, size=(14, 16, 18)))

    # Avoid exact 0.5 half-integer ties where float rounding could flip an equal-weight coin,
    # while testing interior, border-clamped [-0.49, N-0.51], and out-of-bounds points.
    pts = torch.empty((1200, 3), dtype=torch.float32)
    pts[:, 0] = torch.linspace(-1.2, 18.2, 1200) + 0.0137
    pts[:, 1] = torch.remainder(torch.arange(1200, dtype=torch.float32) * 0.371 + 0.117, 18.0) - 1.0
    pts[:, 2] = torch.remainder(torch.arange(1200, dtype=torch.float32) * 0.519 + 0.233, 16.0) - 1.0

    cf = ContinuousField.from_tensor(
        vol_zyx.unsqueeze(0).unsqueeze(0),
        spatial_shape=(18, 16, 14),
        origin=(0.0, 0.0, 0.0),
        spacing=(1.0, 1.0, 1.0),
        direction=np.eye(3),
        is_vector=False,
    )
    out_cuda_direct = K.fused_genericlabel_8corner_3d(vol_zyx, pts, defaultvalue=-1.0)
    out_cuda_itk = _sample_field_itk(cf, pts, mode="genericlabel", defaultvalue=-1.0).reshape(-1)
    assert out_cuda_direct is not None
    assert ("genericlabel_3d", "genericlabel_8corner_3d") in K._CUDA_KERNEL_CACHE

    # Reference ITK genericLabel path (with custom kernels disabled)
    monkeypatch.setenv("SYNTX_DISABLE_CUSTOM_KERNELS", "1")
    out_ref = _sample_field_itk(cf, pts, mode="genericlabel", defaultvalue=-1.0).reshape(-1)
    assert torch.equal(out_cuda_itk, out_ref), (
        f"Mismatched labels (_sample_field_itk): {(out_cuda_itk != out_ref).sum().item()} / {pts.shape[0]}"
    )
    assert torch.equal(out_cuda_direct, out_ref), (
        f"Mismatched labels (direct): {(out_cuda_direct != out_ref).sum().item()} / {pts.shape[0]}"
    )

    # Also test end-to-end oblique ANTsImage apply_transforms(interpolator='genericLabel')
    import ants
    import syntx.transforms as ST

    lbl_xyz = np.ascontiguousarray(vol_zyx.numpy().transpose(2, 1, 0))
    obl_dir = _make_oblique_direction_3d(reflect_x=False)
    lbl_img = ants.from_numpy(lbl_xyz, origin=(10.0, -20.0, 5.0), spacing=(1.2, 0.9, 1.8), direction=obl_dir)
    tx = ST.TransformChain([
        ST.TransformElement.from_affine(np.eye(3), np.array([1.15, -0.73, 0.91]), invert=False)
    ])
    warped_ref = ST.apply_transforms(fixed=lbl_img, moving=lbl_img, transformlist=tx, interpolator="genericLabel", device="cpu")
    monkeypatch.delenv("SYNTX_DISABLE_CUSTOM_KERNELS", raising=False)
    warped_cuda = ST.apply_transforms(fixed=lbl_img, moving=lbl_img, transformlist=tx, interpolator="genericLabel", device="cpu")
    assert int(np.sum(warped_cuda.numpy() != warped_ref.numpy())) == 0


def test_cuda_anderson_step_m5_shared_reduction_parity(mock_cuda_nvrtc_on_cpu):
    torch.manual_seed(404)
    b_sz = 2
    n_elem = 9500  # spans 3 blocks of 4096 including partial tail block

    def _solve_spd(gram: torch.Tensor, rhs: torch.Tensor) -> torch.Tensor:
        return torch.linalg.solve(gram, rhs).transpose(1, 2)

    for n_cols in (1, 3, 5):
        r_hist = [torch.randn(b_sz, n_elem, dtype=torch.float32) for _ in range(n_cols + 1)]
        g_hist = [torch.randn(b_sz, n_elem, dtype=torch.float32) for _ in range(n_cols + 1)]
        r_new = r_hist[-1]
        g_new = g_hist[-1]
        eye_reg = 1e-4 * torch.eye(5, dtype=torch.float32)

        v_cuda_1 = K.fused_anderson_step_m5(r_new, g_new, r_hist, g_hist, eye_reg, _solve_spd)
        v_cuda_2 = K.fused_anderson_step_m5(r_new, g_new, r_hist, g_hist, eye_reg, _solve_spd)
        assert v_cuda_1 is not None
        assert torch.equal(v_cuda_1, v_cuda_2), "CUDA Anderson shared reduction must be bitwise deterministic"

        # Reference PyTorch Gram + linear combination
        diffs = [r_new - r_hist[i] for i in range(n_cols)]
        rhs = torch.stack([(diffs[i] * r_new).sum(dim=1) for i in range(n_cols)], dim=1).unsqueeze(2)
        gram = torch.empty((b_sz, n_cols, n_cols), dtype=torch.float32)
        for i in range(n_cols):
            for j in range(n_cols):
                gram[:, i, j] = (diffs[i] * diffs[j]).sum(dim=1)
        gram = gram + eye_reg[:n_cols, :n_cols]
        gamma = _solve_spd(gram, rhs).squeeze(1)
        v_ref = g_new.clone()
        for i in range(n_cols):
            v_ref = v_ref - gamma[:, i : i + 1] * ((g_new + r_new) - g_hist[i] - r_hist[i])

        rel_err = float((v_cuda_1 - v_ref).abs().max().item()) / float(v_ref.abs().max().item() + 1e-8)
        assert rel_err < 1e-5, f"Anderson n_cols={n_cols} rel_err={rel_err}"


def test_cuda_parzen_mattes_mi_1sided_and_2sided_parity(monkeypatch):
    torch.manual_seed(505)
    # 0. Verify C++ host shim atomicAdd helper directly under multi-thread execution
    dylib_probe, _ = _compile_cuda_source_as_dylib("/* probe only */")
    fn_probe = dylib_probe.launch_test_atomic_add_probe
    fn_probe.argtypes = [ctypes.c_int] * 6 + [ctypes.c_void_p, ctypes.c_int]
    acc_t = torch.zeros(1, dtype=torch.float32)
    fn_probe(8, 1, 1, 32, 1, 1, ctypes.c_void_p(acc_t.data_ptr()), 200)
    assert abs(float(acc_t.item()) - 250.0) < 1e-5

    # 1. Shared fixed splines + NaN/out-of-bounds samples + boundary pad=2
    m_sz, n_samp, k_bins = 4, 1500, 32
    fixed_1d = torch.empty(n_samp, dtype=torch.float32).uniform_(-1.1, 1.1)
    fi_idx4, fi_w4, _ = K.prepack_fixed_parzen_sparse4(fixed_1d, num_bins=k_bins, min_val=-1.0, max_val=1.0, pad=2.0)

    mv_raw = torch.empty(m_sz, n_samp, dtype=torch.float32).uniform_(-1.15, 1.15)
    mv_raw[1, 17] = float("nan")
    mv_raw[2, 93] = float("inf")
    grad_out = torch.tensor([0.7, -1.3, 0.5, 1.1], dtype=torch.float32)

    monkeypatch.setenv("SYNTX_DISABLE_CUSTOM_KERNELS", "1")
    mv_ref = mv_raw.clone().requires_grad_(True)
    l_ref = K.RegisterParzenMattesMIFunction.apply(mv_ref, fi_idx4, fi_w4, k_bins, -1.0, 1.0, 2.0, None)
    g_ref = torch.autograd.grad((l_ref * grad_out).sum(), mv_ref)[0]

    # Enable CUDA NVRTC C++ twin
    monkeypatch.delenv("SYNTX_DISABLE_CUSTOM_KERNELS", raising=False)
    monkeypatch.setattr(K, "_DISABLE_CUSTOM_KERNELS", False)
    monkeypatch.setattr(K, "_CUDA_NVRTC_FAILED", False)
    monkeypatch.setattr(K, "_CUDA_KERNEL_CACHE", {})
    monkeypatch.setattr(K, "has_mps_shader_backend", lambda device=None: False)
    monkeypatch.setattr(K, "has_cuda_nvrtc_backend", lambda device=None: not K._custom_kernels_disabled())
    monkeypatch.setattr(torch.cuda, "_compile_kernel", _make_host_cuda_compiler(), raising=False)

    mv_cuda1 = mv_raw.clone().requires_grad_(True)
    l_cuda1 = K.RegisterParzenMattesMIFunction.apply(mv_cuda1, fi_idx4, fi_w4, k_bins, -1.0, 1.0, 2.0, None)
    g_cuda1 = torch.autograd.grad((l_cuda1 * grad_out).sum(), mv_cuda1)[0]

    mv_cuda2 = mv_raw.clone().requires_grad_(True)
    l_cuda2 = K.RegisterParzenMattesMIFunction.apply(mv_cuda2, fi_idx4, fi_w4, k_bins, -1.0, 1.0, 2.0, None)
    g_cuda2 = torch.autograd.grad((l_cuda2 * grad_out).sum(), mv_cuda2)[0]

    assert torch.equal(l_cuda1, l_cuda2) and torch.equal(g_cuda1, g_cuda2), "Parzen MI must be bitwise deterministic"
    assert float((l_cuda1 - l_ref).abs().max().item()) < 1e-5
    assert float((g_cuda1 - g_ref).abs().max().item()) < 1e-5

    # 2. Per-frame fixed splines (fi_n_rep=2) + point_weights
    fi_pf = torch.empty(2, n_samp, dtype=torch.float32).uniform_(-1.0, 1.0)
    fi_pf_i4, fi_pf_w4, _ = K.prepack_fixed_parzen_sparse4(fi_pf, num_bins=k_bins)
    pw = torch.rand(2, n_samp, dtype=torch.float32)
    pw[0, :50] = 0.0

    mv_pf_cuda = torch.empty(4, n_samp, dtype=torch.float32).uniform_(-1.05, 1.05).requires_grad_(True)
    l_pf_cuda = K.RegisterParzenMattesMIFunction.apply(mv_pf_cuda, fi_pf_i4, fi_pf_w4, k_bins, -1.0, 1.0, 2.0, pw)
    g_pf_cuda = torch.autograd.grad(l_pf_cuda.sum(), mv_pf_cuda)[0]

    monkeypatch.setenv("SYNTX_DISABLE_CUSTOM_KERNELS", "1")
    mv_pf_ref = mv_pf_cuda.detach().clone().requires_grad_(True)
    l_pf_ref = K.RegisterParzenMattesMIFunction.apply(mv_pf_ref, fi_pf_i4, fi_pf_w4, k_bins, -1.0, 1.0, 2.0, pw)
    g_pf_ref = torch.autograd.grad(l_pf_ref.sum(), mv_pf_ref)[0]
    monkeypatch.delenv("SYNTX_DISABLE_CUSTOM_KERNELS", raising=False)

    assert float((l_pf_cuda - l_pf_ref).abs().max().item()) < 1e-5
    assert float((g_pf_cuda - g_pf_ref).abs().max().item()) < 1e-5

    # 3. 1-sided affine warp Mattes MI & 2-sided symmetric Mattes MI
    sp = (9, 10, 11)
    zz, yy, xx = torch.meshgrid(
        torch.linspace(-1.0, 1.0, sp[0]),
        torch.linspace(-1.0, 1.0, sp[1]),
        torch.linspace(-1.0, 1.0, sp[2]),
        indexing="ij",
    )
    id_g = torch.stack([xx, yy, zz], dim=-1).unsqueeze(0)
    i_img = torch.rand(2, 1, *sp, dtype=torch.float32)
    j_img = torch.rand(2, 1, *sp, dtype=torch.float32)
    gi = torch.clamp(id_g + 0.07 * torch.randn(2, *sp, 3), -1.02, 1.02)
    gj = torch.clamp(id_g + 0.07 * torch.randn(2, *sp, 3), -1.02, 1.02)
    mask_2 = (torch.rand(2, 1, *sp) > 0.2).to(torch.float32)

    l2_c, ggi_c, ggj_c = K.exact_mattes_mi_2sided_loss_and_grad_3d(
        i_img, gi, j_img, gj, num_bins=32, fixed_range=(0.0, 1.0), in_bounds_mask=mask_2, padding_mode="border"
    )
    monkeypatch.setenv("SYNTX_DISABLE_CUSTOM_KERNELS", "1")
    l2_r, ggi_r, ggj_r = K.exact_mattes_mi_2sided_loss_and_grad_3d(
        i_img, gi, j_img, gj, num_bins=32, fixed_range=(0.0, 1.0), in_bounds_mask=mask_2, padding_mode="border"
    )
    assert abs(float(l2_c.item() - l2_r.item())) < 1e-5
    assert float((ggi_c - ggi_r).abs().max().item()) < 1e-5
    assert float((ggj_c - ggj_r).abs().max().item()) < 1e-5


# ==============================================================================
# 2. Zero-Transpose Separable Gaussian 3-D (CUDA C++ Twin, MSL C++ Twin, & CPU)
# ==============================================================================


def _compile_msl_sep_gauss_as_cpu_lib() -> ctypes.CDLL:
    """Compile ``_MSL_SEP_GAUSS_3D`` as C++17 on CPU to verify exact MSL shader math & syntax."""
    src = K._MSL_SEP_GAUSS_3D
    src = src.replace("#include <metal_stdlib>", "").replace("using namespace metal;", "")
    src = re.sub(r"\[\[\s*buffer\(\d+\)\s*\]\]", "", src)
    src = re.sub(r"\[\[\s*thread_position_in_grid\s*\]\]", "", src)
    shim = r"""
    #include <algorithm>
    struct int4 { int x, y, z, w; };
    struct uint3 { unsigned int x, y, z; };
    #define kernel
    #define device
    #define constant const
    inline int clamp(int v, int lo, int hi) { return v < lo ? lo : (v > hi ? hi : v); }
    """
    footer = r"""
    extern "C" void run_msl_z(const float* src, float* dst, const float* w, int nxc, int ny, int nz, int nb, int klen, int pz) {
        int4 dims{nxc, ny, nz, nb}; int4 cfg{klen, pz, 0, 0};
        for (int z = 0; z < nz * nb; ++z)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nxc; ++x)
                    sep_gauss_z_3d(src, dst, w, dims, cfg, uint3{(unsigned)x, (unsigned)y, (unsigned)z});
    }
    extern "C" void run_msl_y(const float* src, float* dst, const float* w, int nxc, int ny, int n_planes, int klen, int pz) {
        int4 dims{nxc, ny, n_planes, 0}; int4 cfg{klen, pz, 0, 0};
        for (int z = 0; z < n_planes; ++z)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nxc; ++x)
                    sep_gauss_y_3d(src, dst, w, dims, cfg, uint3{(unsigned)x, (unsigned)y, (unsigned)z});
    }
    extern "C" void run_msl_x(const float* src, float* dst, const float* w, int nxc, int ny, int n_planes, int nx, int nc, int klen, int pz) {
        int4 dims{nxc, ny, n_planes, nx}; int4 cfg{klen, pz, nc, 0};
        for (int z = 0; z < n_planes; ++z)
            for (int y = 0; y < ny; ++y)
                for (int x = 0; x < nxc; ++x)
                    sep_gauss_x_3d(src, dst, w, dims, cfg, uint3{(unsigned)x, (unsigned)y, (unsigned)z});
    }
    """
    full_cpp = shim + "\n" + src + "\n" + footer
    digest = "msl_" + hashlib.sha256(full_cpp.encode("utf-8")).hexdigest()[:16]
    if digest not in _COMPILED_DYLIBS:
        cpp_p = _BUILD_DIR / f"{digest}.cpp"
        so_p = _BUILD_DIR / f"{digest}.dylib"
        cpp_p.write_text(full_cpp, encoding="utf-8")
        subprocess.run(
            [_CLANGXX, "-O2", "-std=c++17", "-shared", "-fPIC", str(cpp_p), "-o", str(so_p)],
            check=True,
            capture_output=True,
            text=True,
        )
        _COMPILED_DYLIBS[digest] = ctypes.CDLL(str(so_p))
    return _COMPILED_DYLIBS[digest]


def _ref_conv1d_gaussian_3d(
    grid: torch.Tensor,
    sigma,
    *,
    spacing=None,
    sigma_mode: str = "voxel",
    mode: str = "replicate",
    channels_last: bool = True,
) -> torch.Tensor:
    from syntx.core.smoothing import _resolve_sigmas

    v = torch.movedim(grid, -1, 1) if channels_last else grid
    sig_list = _resolve_sigmas(sigma, spacing, sigma_mode, 3)
    eff_mode = "constant" if mode == "zeros" else mode
    pad_kw = {"mode": eff_mode, "value": 0.0} if eff_mode == "constant" else {"mode": eff_mode}
    for i, sig in enumerate(sig_list):
        if sig <= 0.0:
            continue
        k = get_cached_gaussian_kernel_1d(sig, "cpu", torch.float32)
        pad = k.shape[-1] // 2
        td = i + 2
        perm = list(range(v.ndim))
        perm[-1], perm[td] = perm[td], perm[-1]
        p = v.permute(*perm).contiguous()
        conv = F.conv1d(F.pad(p.view(-1, 1, p.shape[-1]), (pad, pad), **pad_kw), k)
        v = conv.view(*p.shape).permute(*perm).contiguous()
    return (torch.movedim(v, 1, -1) if channels_last else v).contiguous()


@pytest.mark.parametrize("channels_last", [True, False])
@pytest.mark.parametrize("mode", ["replicate", "constant", "zeros"])
@pytest.mark.parametrize(
    "sigma_cfg",
    [
        (2.2, None, "voxel"),
        ([1.4, 0.0, 2.7], None, "voxel"),
        (2.5, (1.1, 1.8, 2.5), "physical"),
        (12.0, None, "voxel"),  # klen = 43 (>= 33 large-kernel regime)
    ],
)
def test_separable_gaussian_filter_cuda_msl_and_cpu_parity(monkeypatch, channels_last: bool, mode: str, sigma_cfg):
    torch.manual_seed(606)
    sigma, spacing, sigma_mode = sigma_cfg
    shape = (2, 11, 13, 15, 3) if channels_last else (2, 3, 11, 13, 15)
    grid = torch.randn(*shape, dtype=torch.float32)

    ref = _ref_conv1d_gaussian_3d(
        grid, sigma, spacing=spacing, sigma_mode=sigma_mode, mode=mode, channels_last=channels_last
    )

    # 1. Native CPU separable_gaussian_filter parity (< 1e-6)
    monkeypatch.setenv("SYNTX_DISABLE_CUSTOM_KERNELS", "1")
    out_cpu = separable_gaussian_filter(
        grid, sigma, spacing=spacing, sigma_mode=sigma_mode, mode=mode, channels_last=channels_last
    )
    assert float((out_cpu - ref).abs().max().item()) < 1e-6

    # 2. Compiled CUDA NVRTC kernel wired into separable_gaussian_filter (< 1e-6)
    monkeypatch.delenv("SYNTX_DISABLE_CUSTOM_KERNELS", raising=False)
    monkeypatch.setattr(K, "_DISABLE_CUSTOM_KERNELS", False)
    monkeypatch.setattr(K, "_CUDA_NVRTC_FAILED", False)
    monkeypatch.setattr(K, "_CUDA_KERNEL_CACHE", {})
    monkeypatch.setattr(K, "has_mps_shader_backend", lambda device=None: False)
    monkeypatch.setattr(K, "has_cuda_nvrtc_backend", lambda device=None: not K._custom_kernels_disabled())
    monkeypatch.setattr(torch.cuda, "_compile_kernel", _make_host_cuda_compiler(), raising=False)

    out_cuda = separable_gaussian_filter(
        grid, sigma, spacing=spacing, sigma_mode=sigma_mode, mode=mode, channels_last=channels_last
    )
    assert any(k[0] == "sep_gauss_3d" for k in K._CUDA_KERNEL_CACHE)
    assert float((out_cuda - ref).abs().max().item()) < 1e-6

    # 3. Compiled Metal MSL shader twin on CPU (< 1e-6)
    msl_lib = _compile_msl_sep_gauss_as_cpu_lib()

    class _MockMslSepLib:
        @staticmethod
        def sep_gauss_z_3d(src, dst, w, dims, cfg, threads):
            _ = threads
            d = dims.tolist()
            c = cfg.tolist()
            msl_lib.run_msl_z(
                ctypes.c_void_p(src.data_ptr()),
                ctypes.c_void_p(dst.data_ptr()),
                ctypes.c_void_p(w.data_ptr()),
                ctypes.c_int(d[0]), ctypes.c_int(d[1]), ctypes.c_int(d[2]), ctypes.c_int(d[3]),
                ctypes.c_int(c[0]), ctypes.c_int(c[1]),
            )

        @staticmethod
        def sep_gauss_y_3d(src, dst, w, dims, cfg, threads):
            _ = threads
            d = dims.tolist()
            c = cfg.tolist()
            msl_lib.run_msl_y(
                ctypes.c_void_p(src.data_ptr()),
                ctypes.c_void_p(dst.data_ptr()),
                ctypes.c_void_p(w.data_ptr()),
                ctypes.c_int(d[0]), ctypes.c_int(d[1]), ctypes.c_int(d[2]),
                ctypes.c_int(c[0]), ctypes.c_int(c[1]),
            )

        @staticmethod
        def sep_gauss_x_3d(src, dst, w, dims, cfg, threads):
            _ = threads
            d = dims.tolist()
            c = cfg.tolist()
            msl_lib.run_msl_x(
                ctypes.c_void_p(src.data_ptr()),
                ctypes.c_void_p(dst.data_ptr()),
                ctypes.c_void_p(w.data_ptr()),
                ctypes.c_int(d[0]), ctypes.c_int(d[1]), ctypes.c_int(d[2]), ctypes.c_int(d[3]),
                ctypes.c_int(c[2]), ctypes.c_int(c[0]), ctypes.c_int(c[1]),
            )

    monkeypatch.setattr(K, "has_mps_shader_backend", lambda device=None: True)
    monkeypatch.setattr(K, "has_cuda_nvrtc_backend", lambda device=None: False)
    monkeypatch.setattr(K, "_MSL_LIBRARY_CACHE", {"sep_gauss_3d": _MockMslSepLib()})

    out_msl = separable_gaussian_filter(
        grid, sigma, spacing=spacing, sigma_mode=sigma_mode, mode=mode, channels_last=channels_last
    )
    assert float((out_msl - ref).abs().max().item()) < 5e-7
    assert float((out_cuda - ref).abs().max().item()) < 5e-7
    assert float((out_cuda - out_msl).abs().max().item()) < 5e-7

    # Autograd guard check
    g_req = grid.clone().requires_grad_(True)
    assert K.fused_separable_gaussian_3d(g_req, [torch.ones(3) / 3.0] * 3, channels_last=channels_last) is None


# ==============================================================================
# 3. Backend Detection, SYNTX_DISABLE_CUSTOM_KERNELS=1, & Stripped-NVRTC Fallback
# ==============================================================================


def test_nvrtc_dispatch_disable_env_and_runtime_failure_fallback(monkeypatch, caplog):
    monkeypatch.delenv("SYNTX_DISABLE_CUSTOM_KERNELS", raising=False)
    monkeypatch.setattr(K, "_DISABLE_CUSTOM_KERNELS", False)
    monkeypatch.setattr(K, "_CUDA_NVRTC_FAILED", False)
    monkeypatch.setattr(K, "_CUDA_NVRTC_WARNED", False)
    monkeypatch.setattr(K, "_CUDA_KERNEL_CACHE", {})

    # Device-type filtering
    assert K.has_cuda_nvrtc_backend("cpu") is False
    assert K.has_cuda_nvrtc_backend("mps") is False
    assert K.has_cuda_nvrtc_backend(torch.device("cpu")) is False

    # Simulated CUDA availability
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert K.has_cuda_nvrtc_backend("cuda") is True
    assert K.has_cuda_nvrtc_backend("cuda:0") is True
    assert K.has_gpu_kernel_backend("cuda:0") is True

    # SYNTX_DISABLE_CUSTOM_KERNELS=1 disables both CUDA NVRTC and MPS MSL immediately
    monkeypatch.setenv("SYNTX_DISABLE_CUSTOM_KERNELS", "1")
    assert K.has_cuda_nvrtc_backend("cuda") is False
    assert K.has_mps_shader_backend("mps") is False
    assert K.has_gpu_kernel_backend("cuda") is False
    monkeypatch.delenv("SYNTX_DISABLE_CUSTOM_KERNELS", raising=False)

    # Simulate stripped runtime environment where libnvrtc is missing on first _compile_kernel call
    compile_attempts = []

    def _broken_nvrtc(src: str, name: str):
        compile_attempts.append(name)
        raise OSError("Could not find any NVRTC library")

    monkeypatch.setattr(K, "has_mps_shader_backend", lambda device=None: False)
    monkeypatch.setattr(K, "has_cuda_nvrtc_backend", lambda device=None: (not K._CUDA_NVRTC_FAILED))
    monkeypatch.setattr(torch.cuda, "_compile_kernel", _broken_nvrtc, raising=False)

    torch.manual_seed(707)
    x_bm = torch.randn(1, 1, 8, 9, 10, dtype=torch.float32)
    ref_bm = K.fused_box_mean_3d(x_bm, 1)  # baseline copy
    monkeypatch.setenv("SYNTX_DISABLE_CUSTOM_KERNELS", "1")
    expected_bm = K.fused_box_mean_3d(x_bm, 5, count_include_pad=False)
    expected_gauss = separable_gaussian_filter(x_bm.movedim(1, -1), 1.8, mode="replicate")
    monkeypatch.delenv("SYNTX_DISABLE_CUSTOM_KERNELS", raising=False)

    with caplog.at_level(logging.WARNING, logger="syntx.core.kernels"):
        # 1st call triggers broken NVRTC, logs once, sets _CUDA_NVRTC_FAILED, and returns exact ATen fallback
        got_bm = K.fused_box_mean_3d(x_bm, 5, count_include_pad=False)
        # Subsequent calls across all kernels skip NVRTC immediately with zero duplicate warnings
        got_gauss = separable_gaussian_filter(x_bm.movedim(1, -1), 1.8, mode="replicate")
        assert K.fused_jacobian_det_3d(torch.randn(1, 6, 6, 6, 3), (1.0, 1.0, 1.0)) is None
        assert K.fused_genericlabel_8corner_3d(torch.zeros(6, 6, 6), torch.zeros(4, 3)) is None

    assert len(compile_attempts) == 1
    assert K._CUDA_NVRTC_FAILED is True
    nvrtc_warnings = [r for r in caplog.records if "NVRTC" in r.getMessage()]
    assert len(nvrtc_warnings) == 1
    assert torch.equal(got_bm, expected_bm)
    assert torch.equal(got_gauss, expected_gauss)
    _ = ref_bm


def test_end_to_end_greedy_and_syn_with_compiled_cuda_twin(monkeypatch):
    """End-to-end oblique 3-D greedy & syn solver parity using compiled CUDA C++ kernels vs ATen."""
    import ants
    import syntx

    rng = np.random.default_rng(909)
    shape = (16, 18, 16)
    zz, yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, shape[0], dtype=np.float32),
        np.linspace(-1.0, 1.0, shape[1], dtype=np.float32),
        np.linspace(-1.0, 1.0, shape[2], dtype=np.float32),
        indexing="ij",
    )
    fi_arr = np.exp(-2.5 * (xx * xx + yy * yy + zz * zz)).astype(np.float32) + 0.02 * rng.standard_normal(shape, dtype=np.float32)
    mi_arr = np.exp(-2.5 * ((xx - 0.12) ** 2 + (yy + 0.08) ** 2 + zz * zz)).astype(np.float32) + 0.02 * rng.standard_normal(shape, dtype=np.float32)
    fi_arr = np.clip(fi_arr, 0.0, 1.0)
    mi_arr = np.clip(mi_arr, 0.0, 1.0)

    obl = _make_oblique_direction_3d(reflect_x=False)
    fi = ants.from_numpy(fi_arr, origin=(5.0, -10.0, 2.0), spacing=(1.5, 1.2, 2.0), direction=obl)
    mi = ants.from_numpy(mi_arr, origin=(5.0, -10.0, 2.0), spacing=(1.5, 1.2, 2.0), direction=obl)

    # 1. Reference ATen run on CPU (both fixed-step polish_inv_tol=0.0 and default polish_inv_tol=0.02)
    monkeypatch.setenv("SYNTX_DISABLE_CUSTOM_KERNELS", "1")
    g_ref = syntx.greedy(
        fi, mi, iterations=[3], scales=[1], regularizer="gaussian", initial_transform=False, device="cpu", write_transforms=False
    )
    s_ref_fixed = syntx.syn(
        fi, mi, reg_iterations=[2], regularizer="gaussian", initial_transform=False, polish_inv_tol=0.0, device="cpu", write_transforms=False
    )
    s_ref = syntx.syn(
        fi, mi, reg_iterations=[2], regularizer="gaussian", initial_transform=False, device="cpu", write_transforms=False
    )

    # 2. Compiled CUDA C++ NVRTC twin run on CPU
    monkeypatch.delenv("SYNTX_DISABLE_CUSTOM_KERNELS", raising=False)
    monkeypatch.setattr(K, "_DISABLE_CUSTOM_KERNELS", False)
    monkeypatch.setattr(K, "_CUDA_NVRTC_FAILED", False)
    monkeypatch.setattr(K, "_CUDA_KERNEL_CACHE", {})
    monkeypatch.setattr(K, "has_mps_shader_backend", lambda device=None: False)
    monkeypatch.setattr(K, "has_cuda_nvrtc_backend", lambda device=None: not K._custom_kernels_disabled())
    monkeypatch.setattr(torch.cuda, "_compile_kernel", _make_host_cuda_compiler(), raising=False)

    g_cuda = syntx.greedy(
        fi, mi, iterations=[3], scales=[1], regularizer="gaussian", initial_transform=False, device="cpu", write_transforms=False
    )
    s_cuda_fixed = syntx.syn(
        fi, mi, reg_iterations=[2], regularizer="gaussian", initial_transform=False, polish_inv_tol=0.0, device="cpu", write_transforms=False
    )
    s_cuda = syntx.syn(
        fi, mi, reg_iterations=[2], regularizer="gaussian", initial_transform=False, device="cpu", write_transforms=False
    )

    assert len(K._CUDA_KERNEL_CACHE) >= 6
    assert ("sep_gauss_3d", "sep_gauss_x_3d") in K._CUDA_KERNEL_CACHE
    assert ("lncc_3d", "vec3_affine_3d") in K._CUDA_KERNEL_CACHE
    assert ("jacobian_3d", "dual_fd_jac_min_3d") in K._CUDA_KERNEL_CACHE
    g_diff = float(np.max(np.abs(g_cuda["warpedmovout"].numpy() - g_ref["warpedmovout"].numpy())))
    s_fixed_diff = float(np.max(np.abs(s_cuda_fixed["warpedmovout"].numpy() - s_ref_fixed["warpedmovout"].numpy())))
    s_mid_diff = float((s_cuda["model"].midpoint_warp_l2r.data - s_ref["model"].midpoint_warp_l2r.data).abs().max().item())
    s_diff = float(np.max(np.abs(s_cuda["warpedmovout"].numpy() - s_ref["warpedmovout"].numpy())))
    assert g_diff < 1e-4, f"End-to-end greedy warpedmovout max_diff={g_diff}"
    assert s_fixed_diff < 1e-5, f"End-to-end fixed-polish syn warpedmovout max_diff={s_fixed_diff}"
    assert s_mid_diff < 1e-5, f"End-to-end syn midpoint_warp_l2r max_diff={s_mid_diff}"
    assert s_diff < 1e-3, f"End-to-end syn warpedmovout max_diff={s_diff}"


def test_cuda_vec3_affine_and_dual_fd_jacobian_min_parity(mock_cuda_nvrtc_on_cpu):
    """Verify CUDA C++ vec3_affine_3d and dual_fd_jac_min_3d kernels against exact PyTorch references."""
    from syntx.core.digital_diffeomorphism import _eval_dual_fd_det_min_fast

    torch.manual_seed(919)
    base = torch.randn(1, 10, 12, 14, 3, dtype=torch.float32)
    disp = torch.randn(2, 10, 12, 14, 3, dtype=torch.float32) * 0.25
    m_mat = torch.randn(3, 3, dtype=torch.float32)
    bias = torch.randn(3, dtype=torch.float32)

    out_bcast = K.fused_vec3_affine_3d(disp, m_mat, bias=bias, add_base=base)
    out_bcast_2 = K.fused_vec3_affine_3d(disp, m_mat, bias=bias, add_base=base)
    assert out_bcast is not None and torch.equal(out_bcast, out_bcast_2)
    ref_bcast = ((base + disp).reshape(-1, 3) @ m_mat + bias).view_as(disp)
    assert float((out_bcast - ref_bcast).abs().max().item()) < 5e-7

    out_nobias = K.fused_vec3_affine_3d(disp, m_mat, bias=None, add_base=None)
    assert out_nobias is not None
    ref_nobias = (disp.reshape(-1, 3) @ m_mat).view_as(disp)
    assert float((out_nobias - ref_nobias).abs().max().item()) < 5e-7

    obl = _make_oblique_direction_3d(reflect_x=True)
    d_rev_t = torch.tensor(obl[::-1, ::-1].T.copy(), dtype=torch.float32)
    s_d = float(np.linalg.det(np.linalg.inv(obl[::-1, ::-1])))
    steps = [1.4, 0.9, 1.8]
    for inc4 in (True, False):
        det_cuda_1 = K.fused_dual_fd_jacobian_min_3d(disp, steps, d_rev_t, s_d, include_4th=inc4)
        det_cuda_2 = K.fused_dual_fd_jacobian_min_3d(disp, steps, d_rev_t, s_d, include_4th=inc4)
        assert det_cuda_1 is not None and torch.equal(det_cuda_1, det_cuda_2)
        orig_fn = K.fused_dual_fd_jacobian_min_3d
        K.fused_dual_fd_jacobian_min_3d = lambda *a, **kw: None
        try:
            det_ref = _eval_dual_fd_det_min_fast(disp, steps, d_rev_t, s_d, inc4, True)
        finally:
            K.fused_dual_fd_jacobian_min_3d = orig_fn
        assert float((det_cuda_1 - det_ref).abs().max().item()) < 5e-6


@pytest.mark.skipif(
    not torch.backends.mps.is_available() or os.environ.get("SYNTX_DEVICE", "").lower() == "cpu",
    reason="MPS hardware check skipped when MPS is unavailable or SYNTX_DEVICE=cpu",
)
def test_mps_hardware_anderson_vec3_and_dual_fd_jacobian_parity():
    """Verify MPS Metal coalesced SIMD Anderson, vec3_affine_3d, and dual_fd_jac_min_3d kernels."""
    from syntx.core.digital_diffeomorphism import _eval_dual_fd_det_min_fast
    from syntx.core.inverse import _solve_small_spd

    dev = torch.device("mps")
    torch.manual_seed(929)
    for n_elem in (9600, 9503):  # aligned float4 path and unaligned scalar fallback path
        for n_cols in (1, 3, 5):
            r_hist = [torch.randn(2, n_elem, device=dev, dtype=torch.float32) for _ in range(n_cols + 1)]
            g_hist = [torch.randn(2, n_elem, device=dev, dtype=torch.float32) for _ in range(n_cols + 1)]
            eye_reg = 1e-4 * torch.eye(5, device=dev, dtype=torch.float32)
            v1 = K.fused_anderson_step_m5(r_hist[-1], g_hist[-1], r_hist, g_hist, eye_reg, _solve_small_spd)
            v2 = K.fused_anderson_step_m5(r_hist[-1], g_hist[-1], r_hist, g_hist, eye_reg, _solve_small_spd)
            assert v1 is not None and torch.equal(v1, v2)
            diffs = [r_hist[-1] - r_hist[i] for i in range(n_cols)]
            rhs = torch.stack([(diffs[i] * r_hist[-1]).sum(dim=1) for i in range(n_cols)], dim=1).unsqueeze(2)
            gram = torch.empty((2, n_cols, n_cols), device=dev, dtype=torch.float32)
            for i in range(n_cols):
                for j in range(n_cols):
                    gram[:, i, j] = (diffs[i] * diffs[j]).sum(dim=1)
            gamma = _solve_small_spd(gram + eye_reg[:n_cols, :n_cols], rhs).squeeze(1)
            v_ref = g_hist[-1].clone()
            for i in range(n_cols):
                v_ref = v_ref - gamma[:, i : i + 1] * ((g_hist[-1] + r_hist[-1]) - g_hist[i] - r_hist[i])
            rel_err = float((v1 - v_ref).abs().max().item()) / float(v_ref.abs().max().item() + 1e-8)
            assert rel_err < 1e-5

    base = torch.randn(1, 12, 14, 16, 3, device=dev, dtype=torch.float32)
    disp = torch.randn(2, 12, 14, 16, 3, device=dev, dtype=torch.float32) * 0.2
    m_mat = torch.randn(3, 3, device=dev, dtype=torch.float32)
    bias = torch.randn(3, device=dev, dtype=torch.float32)
    out_mps = K.fused_vec3_affine_3d(disp, m_mat, bias=bias, add_base=base)
    ref_mps = ((base + disp).reshape(-1, 3) @ m_mat + bias).view_as(disp)
    assert out_mps is not None and float((out_mps - ref_mps).abs().max().item()) < 2e-6

    obl = _make_oblique_direction_3d(reflect_x=False)
    d_rev_t = torch.tensor(obl[::-1, ::-1].T.copy(), device=dev, dtype=torch.float32)
    s_d = float(np.linalg.det(np.linalg.inv(obl[::-1, ::-1])))
    steps = [1.2, 1.5, 1.1]
    det_mps = K.fused_dual_fd_jacobian_min_3d(disp, steps, d_rev_t, s_d, include_4th=True)
    det_ref = _eval_dual_fd_det_min_fast(disp.cpu(), steps, d_rev_t.cpu(), s_d, True, True)
    assert det_mps is not None and float((det_mps.cpu() - det_ref).abs().max().item()) < 5e-6


@pytest.mark.skipif(
    not torch.backends.mps.is_available() or os.environ.get("SYNTX_DEVICE", "").lower() == "cpu",
    reason="MPS hardware check skipped when MPS is unavailable or SYNTX_DEVICE=cpu",
)
def test_mps_hardware_fused_separable_gaussian_3d():
    torch.manual_seed(808)
    g_cpu = torch.randn(1, 16, 18, 20, 3, dtype=torch.float32)
    g_mps = g_cpu.to("mps")
    for cl in (True, False):
        inp_cpu = g_cpu if cl else g_cpu.movedim(-1, 1).contiguous()
        inp_mps = g_mps if cl else g_mps.movedim(-1, 1).contiguous()
        for mode in ("replicate", "constant"):
            for sig in (2.0, [1.5, 0.0, 2.8], 12.0):
                out_ref = _ref_conv1d_gaussian_3d(inp_cpu, sig, mode=mode, channels_last=cl)
                out_mps = separable_gaussian_filter(inp_mps, sig, mode=mode, channels_last=cl).cpu()
                assert float((out_mps - out_ref).abs().max().item()) < 5e-7


def test_cuda_tier1_inverse_spectral_anderson_and_ddiffeo_parity(monkeypatch):
    """Verify host-compiled CUDA C++ twin parity & determinism for all Tier 1 kernels."""
    from syntx.core.digital_diffeomorphism import (
        _build_sparse_dual_fd_stencil,
        _eval_chord_split,
        _eval_sparse_row_step,
        _precompute_sparse_row_bases,
        _prepare_chord_eval_split,
        enforce_digital_diffeomorphism_nd,
    )
    from syntx.core.inverse import update_inverse_field_nd, update_inverse_field_nd_anderson
    from syntx.core.regularizers import (
        apply_div_curl_green_operator,
        apply_navier_green_operator,
        apply_solenoidal_sobolev_operator,
        project_solenoidal,
    )
    from syntx.core.smoothing import apply_sobolev_green_operator
    from syntx.spatial import get_physical_grid_torch

    torch.manual_seed(1401)
    obl = _make_oblique_direction_3d(reflect_x=False)
    spacing = (1.3, 0.95, 1.8)
    origin = (-12.0, 8.0, 4.0)
    shape_zyx = (12, 14, 16)
    x_phys = get_physical_grid_torch(shape_zyx, spacing, origin, obl, torch.device("cpu"), torch.float32)

    # 1. Reference outputs with custom kernels disabled
    monkeypatch.setenv("SYNTX_DISABLE_CUSTOM_KERNELS", "1")
    disp_inv = 0.22 * torch.randn(2, *shape_zyx, 3, dtype=torch.float32)
    disp_inv[:, 0] = 0.0
    disp_inv[:, -1] = 0.0
    disp_inv[:, :, 0] = 0.0
    disp_inv[:, :, -1] = 0.0
    disp_inv[:, :, :, 0] = 0.0
    disp_inv[:, :, :, -1] = 0.0
    inv_and_ref = update_inverse_field_nd_anderson(
        disp_inv, None, steps=4, m=4, spacing=spacing, origin=origin, direction=obl, X_phys=x_phys
    )
    inv_fp_ref = update_inverse_field_nd(
        disp_inv, None, steps=4, spacing=spacing, origin=origin, direction=obl, X_phys=x_phys
    )

    vel = torch.randn(2, *shape_zyx, 3, dtype=torch.float32)
    nav_ref = apply_navier_green_operator(vel, spacing=spacing, direction=obl)
    dc_ref = apply_div_curl_green_operator(vel, spacing=spacing, direction=obl)
    sol_sob_ref = apply_solenoidal_sobolev_operator(vel, spacing=spacing, direction=obl)
    sol_proj_ref = project_solenoidal(vel, spacing=spacing, direction=obl)
    sob_ref = apply_sobolev_green_operator(vel, alpha=1.75, spacing=spacing)

    # Sparse DD stencil + chord + full enforce_digital_diffeomorphism_nd
    u_fwd = 0.65 * torch.randn(2, *shape_zyx, 3, dtype=torch.float32)
    u_fwd[:, 0] = 0.0
    u_fwd[:, -1] = 0.0
    u_fwd[:, :, 0] = 0.0
    u_fwd[:, :, -1] = 0.0
    u_fwd[:, :, :, 0] = 0.0
    u_fwd[:, :, :, -1] = 0.0
    u_inv = -0.85 * u_fwd
    act_mask = torch.zeros((2, *shape_zyx), dtype=torch.bool)
    act_mask[:, 2:-2, 2:-2, 2:-2] = torch.rand(2, shape_zyx[0] - 4, shape_zyx[1] - 4, shape_zyx[2] - 4) > 0.55
    act_idx = torch.nonzero(act_mask.reshape(-1), as_tuple=False).squeeze(1)

    d_rev = obl[::-1, ::-1]
    d_rev_t = torch.tensor(d_rev.T.copy(), dtype=torch.float32)
    s_d = float(np.linalg.det(np.linalg.inv(d_rev)))
    steps_zyx = [spacing[2], spacing[1], spacing[0]]

    st_ref = _build_sparse_dual_fd_stencil(act_mask, steps_zyx, torch.float32, include_4th=True)
    u_pool0 = u_fwd.reshape(-1, 3)[st_ref["pool_flat"]].clone()
    bases_ref = _precompute_sparse_row_bases(u_pool0, st_ref, d_rev_t, True, True)
    d_act_0 = (0.15 * torch.randn(act_idx.numel(), 3, dtype=torch.float32)).requires_grad_(True)
    d2_r, d4_r, dp_r, dm_r, sm_r = _eval_sparse_row_step(d_act_0, st_ref, bases_ref, s_d, True, True)
    loss_st_r = d2_r.square().mean() + 0.5 * d4_r.square().mean() + 0.3 * dp_r.mean() - 0.2 * dm_r.mean() + 0.05 * sm_r
    g_st_r = torch.autograd.grad(loss_st_r, d_act_0)[0]

    act_mask_o = act_mask.roll(1, dims=2)
    act_idx_o = torch.nonzero(act_mask_o.reshape(-1), as_tuple=False).squeeze(1)
    lut_act_o = torch.full((u_fwd.numel() // 3,), -1, dtype=torch.long)
    lut_act_o[act_idx_o] = torch.arange(act_idx_o.numel(), dtype=torch.long)
    lut_act_s = torch.full((u_fwd.numel() // 3,), -1, dtype=torch.long)
    lut_act_s[act_idx] = torch.arange(act_idx.numel(), dtype=torch.long)
    x_flat = x_phys.expand(2, *shape_zyx, 3).reshape(-1, 3)
    a_vox = torch.tensor((np.linalg.inv(obl[::-1, ::-1]).T / np.array(steps_zyx)).astype(np.float32))
    b_vox = torch.tensor((-(np.array(origin[::-1]) @ np.linalg.inv(obl[::-1, ::-1]).T) / np.array(steps_zyx)).astype(np.float32))
    err_mat = torch.eye(3, dtype=torch.float32)
    vox_hi = torch.tensor([float(s - 1) for s in shape_zyx], dtype=torch.float32)
    eval_mask = act_mask | act_mask_o
    ch_ref, _ = _prepare_chord_eval_split(
        eval_mask, act_mask, u_fwd.reshape(-1, 3), u_inv.reshape(-1, 3), lut_act_s,
        x_flat, a_vox, b_vox, err_mat, vox_hi, shape_zyx,
    )
    # _prepare_chord_eval_split takes lut_act for self on mov_act_idx, and _eval_chord_split takes lut_act for other!
    ch_ref_o, _ = _prepare_chord_eval_split(
        eval_mask, act_mask, u_fwd.reshape(-1, 3), u_inv.reshape(-1, 3), lut_act_o,
        x_flat, a_vox, b_vox, err_mat, vox_hi, shape_zyx,
    )
    ch_ref_o["mov_act_idx"] = ch_ref["mov_act_idx"]
    ds_r = (0.1 * torch.randn(act_idx.numel(), 3, dtype=torch.float32)).requires_grad_(True)
    do_r = (0.1 * torch.randn(act_idx_o.numel(), 3, dtype=torch.float32)).requires_grad_(True)
    c_all_r = _eval_chord_split(
        ch_ref_o, ds_r, do_r, u_inv.reshape(-1, 3), lut_act_o, a_vox, b_vox, err_mat, vox_hi, shape_zyx
    )
    g_ds_r, g_do_r = torch.autograd.grad(c_all_r.square().sum(), (ds_r, do_r))

    dd_f_ref, dd_i_ref = enforce_digital_diffeomorphism_nd(
        u_fwd.clone(), u_inv.clone(), spacing=spacing, origin=origin, direction=obl,
        X_phys=x_phys, steps=6,
    )

    # 2. Enable host-compiled CUDA C++ twin
    monkeypatch.delenv("SYNTX_DISABLE_CUSTOM_KERNELS", raising=False)
    monkeypatch.setattr(K, "_DISABLE_CUSTOM_KERNELS", False)
    monkeypatch.setattr(K, "_CUDA_NVRTC_FAILED", False)
    monkeypatch.setattr(K, "_CUDA_KERNEL_CACHE", {})
    monkeypatch.setattr(K, "has_mps_shader_backend", lambda device=None: False)
    monkeypatch.setattr(K, "has_cuda_nvrtc_backend", lambda device=None: not K._custom_kernels_disabled())
    monkeypatch.setattr(torch.cuda, "_compile_kernel", _make_host_cuda_compiler(), raising=False)

    # 2a. vec3_affine_3d with subtract_x=True
    base_v = torch.randn(1, 8, 9, 10, 3, dtype=torch.float32)
    disp_v = torch.randn(2, 8, 9, 10, 3, dtype=torch.float32)
    m_v = torch.randn(3, 3, dtype=torch.float32)
    b_v = torch.randn(3, dtype=torch.float32)
    out_sub = K.fused_vec3_affine_3d(disp_v, m_v, bias=b_v, add_base=base_v, subtract_x=True)
    ref_sub = ((base_v - disp_v).reshape(-1, 3) @ m_v + b_v).view_as(disp_v)
    assert out_sub is not None and float((out_sub - ref_sub).abs().max().item()) < 1e-6

    # 2b. On-device Anderson reduce_and_solve_m5 (solve_spd_fn=None)
    r_hist = [torch.randn(2, 6000, dtype=torch.float32) for _ in range(5)]
    g_hist = [torch.randn(2, 6000, dtype=torch.float32) for _ in range(5)]
    eye_reg = 1e-4 * torch.eye(5, dtype=torch.float32)
    v_gpu_spd = K.fused_anderson_step_m5(r_hist[-1], g_hist[-1], r_hist, g_hist, eye_reg, None)
    v_cpu_spd = K.fused_anderson_step_m5(
        r_hist[-1], g_hist[-1], r_hist, g_hist, eye_reg, lambda g, r: torch.linalg.solve(g, r).transpose(1, 2)
    )
    assert v_gpu_spd is not None and ("anderson_3d", "anderson_reduce_and_solve_m5") in K._CUDA_KERNEL_CACHE
    assert float((v_gpu_spd - v_cpu_spd).abs().max().item()) < 5e-6

    # 2c. Fused 3-D inverse residual + FP step + Anderson
    inv_and_cu1 = update_inverse_field_nd_anderson(
        disp_inv, None, steps=4, m=4, spacing=spacing, origin=origin, direction=obl, X_phys=x_phys
    )
    inv_and_cu2 = update_inverse_field_nd_anderson(
        disp_inv, None, steps=4, m=4, spacing=spacing, origin=origin, direction=obl, X_phys=x_phys
    )
    inv_fp_cu = update_inverse_field_nd(
        disp_inv, None, steps=4, spacing=spacing, origin=origin, direction=obl, X_phys=x_phys
    )
    assert ("inverse_3d", "inv_residual_blocks_3d") in K._CUDA_KERNEL_CACHE
    assert ("inverse_3d", "inv_fp_step_and_diff_3d") in K._CUDA_KERNEL_CACHE
    assert torch.equal(inv_and_cu1, inv_and_cu2), "CUDA inverse Anderson must be bitwise deterministic"
    assert float((inv_and_cu1 - inv_and_ref).abs().max().item()) < 5e-6
    assert float((inv_fp_cu - inv_fp_ref).abs().max().item()) < 5e-6

    # 2d. Fused 3-D spectral Helmholtz/Navier/Div-Curl/Solenoidal/Sobolev
    nav_cu = apply_navier_green_operator(vel, spacing=spacing, direction=obl)
    dc_cu = apply_div_curl_green_operator(vel, spacing=spacing, direction=obl)
    sol_sob_cu = apply_solenoidal_sobolev_operator(vel, spacing=spacing, direction=obl)
    sol_proj_cu = project_solenoidal(vel, spacing=spacing, direction=obl)
    sob_cu = apply_sobolev_green_operator(vel, alpha=1.75, spacing=spacing)
    assert ("spectral_3d", "spectral_helmholtz_inplace_3d") in K._CUDA_KERNEL_CACHE
    assert float((nav_cu - nav_ref).abs().max().item()) < 2e-6
    assert float((dc_cu - dc_ref).abs().max().item()) < 2e-6
    assert float((sol_sob_cu - sol_sob_ref).abs().max().item()) < 2e-6
    assert float((sol_proj_cu - sol_proj_ref).abs().max().item()) < 2e-6
    assert float((sob_cu - sob_ref).abs().max().item()) < 2e-6

    # 2e. Exact q64 carry-save deterministic scatter-add
    idx_sc = torch.randint(0, 37, (2500,), dtype=torch.int64)
    src_sc = torch.randn(2500, 3, dtype=torch.float32) * 17.5
    dst1 = torch.zeros(37, 3, dtype=torch.float32)
    dst2 = torch.zeros(37, 3, dtype=torch.float32)
    assert K.fused_deterministic_scatter_add_f32(dst1, idx_sc, src_sc, add_into_dst=False) is True
    assert K.fused_deterministic_scatter_add_f32(dst2, idx_sc, src_sc, add_into_dst=False) is True
    assert ("ddiffeo_3d", "q64_scatter_accum_f32") in K._CUDA_KERNEL_CACHE
    assert torch.equal(dst1, dst2), "q64 scatter-add must be bitwise deterministic"
    dst_f64 = torch.zeros(37, 3, dtype=torch.float64)
    dst_f64.index_add_(0, idx_sc, src_sc.double())
    assert float((dst1 - dst_f64.float()).abs().max().item()) < 1e-6

    # 2f. Sparse DD row step + chord evaluation + full enforce_digital_diffeomorphism_nd
    st_cu = _build_sparse_dual_fd_stencil(act_mask, steps_zyx, torch.float32, include_4th=True)
    assert "idx13_i32" in st_cu
    bases_cu = _precompute_sparse_row_bases(u_pool0, st_cu, d_rev_t, True, True)
    assert "m2_9" in bases_cu
    d_act_cu = d_act_0.detach().clone().requires_grad_(True)
    d2_c, d4_c, dp_c, dm_c, sm_c = _eval_sparse_row_step(d_act_cu, st_cu, bases_cu, s_d, True, True)
    loss_st_c = d2_c.square().mean() + 0.5 * d4_c.square().mean() + 0.3 * dp_c.mean() - 0.2 * dm_c.mean() + 0.05 * sm_c
    g_st_c = torch.autograd.grad(loss_st_c, d_act_cu)[0]
    assert ("ddiffeo_3d", "dd_sparse_row_fwd_3d") in K._CUDA_KERNEL_CACHE
    assert ("ddiffeo_3d", "dd_sparse_row_bwd_q64_3d") in K._CUDA_KERNEL_CACHE
    assert float((d2_c - d2_r).abs().max().item()) < 5e-6
    assert float((d4_c - d4_r).abs().max().item()) < 5e-6
    assert float((g_st_c - g_st_r).abs().max().item()) < 5e-6

    ch_cu_s, _ = _prepare_chord_eval_split(
        eval_mask, act_mask, u_fwd.reshape(-1, 3), u_inv.reshape(-1, 3), lut_act_s,
        x_flat, a_vox, b_vox, err_mat, vox_hi, shape_zyx,
    )
    ch_cu, _ = _prepare_chord_eval_split(
        eval_mask, act_mask, u_fwd.reshape(-1, 3), u_inv.reshape(-1, 3), lut_act_o,
        x_flat, a_vox, b_vox, err_mat, vox_hi, shape_zyx,
    )
    ch_cu["mov_act_idx"] = ch_cu_s["mov_act_idx"]
    ch_cu["mov_act_i32"] = ch_cu_s["mov_act_i32"]
    assert "mov_act_i32" in ch_cu
    ds_c = ds_r.detach().clone().requires_grad_(True)
    do_c = do_r.detach().clone().requires_grad_(True)
    c_all_c = _eval_chord_split(
        ch_cu, ds_c, do_c, u_inv.reshape(-1, 3), lut_act_o, a_vox, b_vox, err_mat, vox_hi, shape_zyx
    )
    g_ds_c, g_do_c = torch.autograd.grad(c_all_c.square().sum(), (ds_c, do_c))
    assert ("ddiffeo_3d", "dd_chord_mov_fwd_3d") in K._CUDA_KERNEL_CACHE
    assert ("ddiffeo_3d", "dd_chord_mov_bwd_q64_3d") in K._CUDA_KERNEL_CACHE
    assert float((c_all_c - c_all_r).abs().max().item()) < 5e-6
    assert float((g_ds_c - g_ds_r).abs().max().item()) / float(g_ds_r.abs().max().item() + 1e-8) < 1e-5
    assert float((g_do_c - g_do_r).abs().max().item()) / float(g_do_r.abs().max().item() + 1e-8) < 1e-5

    dd_f_cu1, dd_i_cu1 = enforce_digital_diffeomorphism_nd(
        u_fwd.clone(), u_inv.clone(), spacing=spacing, origin=origin, direction=obl,
        X_phys=x_phys, steps=6,
    )
    dd_f_cu2, dd_i_cu2 = enforce_digital_diffeomorphism_nd(
        u_fwd.clone(), u_inv.clone(), spacing=spacing, origin=origin, direction=obl,
        X_phys=x_phys, steps=6,
    )
    assert torch.equal(dd_f_cu1, dd_f_cu2) and torch.equal(dd_i_cu1, dd_i_cu2)
    assert float((dd_f_cu1 - dd_f_ref).abs().mean().item()) < 5e-5
    assert float((dd_i_cu1 - dd_i_ref).abs().mean().item()) < 5e-5
    assert float((dd_f_cu1 - dd_f_ref).abs().max().item()) < 5e-3
    assert float((dd_i_cu1 - dd_i_ref).abs().max().item()) < 5e-3


@pytest.mark.skipif(
    not torch.backends.mps.is_available() or os.environ.get("SYNTX_DEVICE", "").lower() == "cpu",
    reason="MPS hardware check skipped when MPS is unavailable or SYNTX_DEVICE=cpu",
)
def test_mps_hardware_tier1_inverse_spectral_parzen_and_ddiffeo_parity():
    """Verify MPS Metal hardware parity & 2x bitwise determinism for all Tier 1 kernels."""
    from syntx.core.digital_diffeomorphism import enforce_digital_diffeomorphism_nd
    from syntx.core.inverse import update_inverse_field_nd_anderson
    from syntx.core.regularizers import apply_navier_green_operator
    from syntx.spatial import get_physical_grid_torch

    dev = torch.device("mps")
    torch.manual_seed(1501)
    obl = _make_oblique_direction_3d(reflect_x=False)
    spacing = (1.2, 1.0, 1.5)
    origin = (-5.0, 6.0, -3.0)
    shape_zyx = (12, 14, 16)

    # 1. 64-thread Parzen MI 1-sided & 2-sided
    fi_1d = torch.empty(2048, dtype=torch.float32).uniform_(-1.0, 1.0)
    mv_cpu = torch.empty(4, 2048, dtype=torch.float32).uniform_(-1.05, 1.05)
    idx4_cpu, w4_cpu, _ = K.prepack_fixed_parzen_sparse4(fi_1d, num_bins=32)
    mv_ref = mv_cpu.clone().requires_grad_(True)
    l_ref = K.RegisterParzenMattesMIFunction.apply(mv_ref, idx4_cpu, w4_cpu, 32, -1.0, 1.0, 2.0, None)
    g_ref = torch.autograd.grad(l_ref.sum(), mv_ref)[0]

    mv_mps1 = mv_cpu.to(dev).requires_grad_(True)
    l_mps1 = K.RegisterParzenMattesMIFunction.apply(mv_mps1, idx4_cpu.to(dev), w4_cpu.to(dev), 32, -1.0, 1.0, 2.0, None)
    g_mps1 = torch.autograd.grad(l_mps1.sum(), mv_mps1)[0]
    mv_mps2 = mv_cpu.to(dev).requires_grad_(True)
    l_mps2 = K.RegisterParzenMattesMIFunction.apply(mv_mps2, idx4_cpu.to(dev), w4_cpu.to(dev), 32, -1.0, 1.0, 2.0, None)
    g_mps2 = torch.autograd.grad(l_mps2.sum(), mv_mps2)[0]
    assert torch.equal(l_mps1, l_mps2) and torch.equal(g_mps1, g_mps2)
    assert float((l_mps1.cpu() - l_ref).abs().max().item()) < 5e-6
    assert float((g_mps1.cpu() - g_ref).abs().max().item()) < 5e-6

    # 2. Spectral Navier & Inverse Anderson & Digital Diffeomorphism
    vel_cpu = torch.randn(2, *shape_zyx, 3, dtype=torch.float32)
    nav_cpu = apply_navier_green_operator(vel_cpu, spacing=spacing, direction=obl)
    nav_mps = apply_navier_green_operator(vel_cpu.to(dev), spacing=spacing, direction=obl).cpu()
    assert float((nav_mps - nav_cpu).abs().max().item()) < 2e-6

    x_cpu = get_physical_grid_torch(shape_zyx, spacing, origin, obl, torch.device("cpu"), torch.float32)
    x_mps = x_cpu.to(dev)
    u_cpu = 0.65 * torch.randn(2, *shape_zyx, 3, dtype=torch.float32)
    u_cpu[:, 0] = 0.0
    u_cpu[:, -1] = 0.0
    u_cpu[:, :, 0] = 0.0
    u_cpu[:, :, -1] = 0.0
    u_cpu[:, :, :, 0] = 0.0
    u_cpu[:, :, :, -1] = 0.0
    inv_cpu = update_inverse_field_nd_anderson(
        0.3 * u_cpu, None, steps=4, m=4, spacing=spacing, origin=origin, direction=obl, X_phys=x_cpu
    )
    inv_mps1 = update_inverse_field_nd_anderson(
        0.3 * u_cpu.to(dev), None, steps=4, m=4, spacing=spacing, origin=origin, direction=obl, X_phys=x_mps
    )
    inv_mps2 = update_inverse_field_nd_anderson(
        0.3 * u_cpu.to(dev), None, steps=4, m=4, spacing=spacing, origin=origin, direction=obl, X_phys=x_mps
    )
    assert torch.equal(inv_mps1, inv_mps2)
    assert float((inv_mps1.cpu() - inv_cpu).abs().max().item()) < 5e-6

    dd_f_cpu, dd_i_cpu = enforce_digital_diffeomorphism_nd(
        u_cpu.clone(), -0.85 * u_cpu, spacing=spacing, origin=origin, direction=obl,
        X_phys=x_cpu, steps=6,
    )
    dd_f_mps1, dd_i_mps1 = enforce_digital_diffeomorphism_nd(
        u_cpu.to(dev), (-0.85 * u_cpu).to(dev), spacing=spacing, origin=origin, direction=obl,
        X_phys=x_mps, steps=6,
    )
    dd_f_mps2, dd_i_mps2 = enforce_digital_diffeomorphism_nd(
        u_cpu.to(dev), (-0.85 * u_cpu).to(dev), spacing=spacing, origin=origin, direction=obl,
        X_phys=x_mps, steps=6,
    )
    assert torch.equal(dd_f_mps1, dd_f_mps2) and torch.equal(dd_i_mps1, dd_i_mps2)
    assert float((dd_f_mps1.cpu() - dd_f_cpu).abs().mean().item()) < 5e-5
    assert float((dd_i_mps1.cpu() - dd_i_cpu).abs().mean().item()) < 5e-5
    assert float((dd_f_mps1.cpu() - dd_f_cpu).abs().max().item()) < 5e-3
    assert float((dd_i_mps1.cpu() - dd_i_cpu).abs().max().item()) < 5e-3


def test_cuda_and_mps_jlf_wang_cholesky_tri_k32_parity(monkeypatch):
    """Verify CUDA C++ twin & MPS Metal parity for fused_jlf_wang_weights_tri (K <= 32)."""
    import importlib

    jlf = importlib.import_module("syntx.joint_label_fusion")
    torch.manual_seed(1707)
    mx, k_atl = 1500, 12
    e_mat = torch.rand(mx, k_atl, 25, dtype=torch.float32)
    g_full = torch.bmm(e_mat, e_mat.transpose(1, 2)) / 25.0
    p_eff = torch.full((mx,), 125.0, dtype=torch.float32)
    p_eff[:200] = 60.0
    g_tri = torch.stack([g_full[:, i, j] for i in range(k_atl) for j in range(i, k_atl)], dim=0).contiguous()

    stats = {"cholesky_failed": 0}
    w_ref = jlf._wang_weights(g_full.clone(), 4.0, 0.01, "cholesky", True, stats, p_eff=p_eff)
    assert stats["cholesky_failed"] == 0

    if torch.backends.mps.is_available() and os.environ.get("SYNTX_DEVICE", "").lower() != "cpu":
        dev_m = torch.device("mps")
        res_m1 = K.fused_jlf_wang_weights_tri(g_tri.to(dev_m), k_atl, 4.0, 0.01, True, p_eff=p_eff.to(dev_m))
        res_m2 = K.fused_jlf_wang_weights_tri(g_tri.to(dev_m), k_atl, 4.0, 0.01, True, p_eff=p_eff.to(dev_m))
        assert res_m1 is not None and res_m2 is not None and res_m1[1] == 0
        assert torch.equal(res_m1[0], res_m2[0])
        assert float((res_m1[0].T.cpu() - w_ref).abs().max().item()) < 5e-6

    monkeypatch.delenv("SYNTX_DISABLE_CUSTOM_KERNELS", raising=False)
    monkeypatch.setattr(K, "_DISABLE_CUSTOM_KERNELS", False)
    monkeypatch.setattr(K, "_CUDA_NVRTC_FAILED", False)
    monkeypatch.setattr(K, "_CUDA_KERNEL_CACHE", {})
    monkeypatch.setattr(K, "has_mps_shader_backend", lambda device=None: False)
    monkeypatch.setattr(K, "has_cuda_nvrtc_backend", lambda device=None: not K._custom_kernels_disabled())
    monkeypatch.setattr(torch.cuda, "_compile_kernel", _make_host_cuda_compiler(), raising=False)

    res_cu = K.fused_jlf_wang_weights_tri(g_tri, k_atl, 4.0, 0.01, True, p_eff=p_eff)
    assert res_cu is not None and res_cu[1] == 0
    assert ("jlf_3d", "jlf_wang_cholesky_tri_k32") in K._CUDA_KERNEL_CACHE
    assert float((res_cu[0].T - w_ref).abs().max().item()) < 5e-6


def test_cuda_and_mps_round2_tier1_kernels_parity(monkeypatch):
    """Verify CUDA C++ twin & MPS Metal parity + 2x bitwise determinism for Section 11 Round 2 kernels."""
    from syntx.core.digital_diffeomorphism import _active_lse_batched
    from syntx.core.inverse import _scaled_sq_sum
    from syntx.spatial import physical_disp_to_normalized_fast

    torch.manual_seed(2026)

    # 1. FusedDDChordSA3D vs ATen reference
    k_other, n_sa = 64, 300
    d_other_0 = 0.25 * torch.randn(k_other, 3, dtype=torch.float32)
    base_sum = 0.5 * torch.randn(n_sa, 3, dtype=torch.float32)
    in_sa = (torch.rand(n_sa, dtype=torch.float32) > 0.15).to(torch.float32)
    a_sa_raw = torch.randint(-3, k_other, (n_sa, 8), dtype=torch.long)
    a_sa_i32 = torch.where(a_sa_raw >= 0, a_sa_raw, -1).to(torch.int32).contiguous()
    w_raw = torch.rand(n_sa, 8, dtype=torch.float32)
    w_raw = w_raw / w_raw.sum(dim=1, keepdim=True).clamp_min(1e-6)
    w_sa_f32 = (w_raw * (a_sa_raw >= 0).to(torch.float32)).contiguous()
    err_mat = (torch.eye(3, dtype=torch.float32) + 0.08 * torch.randn(3, 3, dtype=torch.float32)).contiguous()
    grad_out_sa = torch.randn(n_sa, dtype=torch.float32)

    d_ref = d_other_0.clone().requires_grad_(True)
    du_ref = (d_ref[a_sa_raw.clamp_min(0)] * w_sa_f32.unsqueeze(-1)).sum(dim=1)
    r_ref = (base_sum + du_ref) @ err_mat
    n_ref = (torch.sqrt((r_ref * r_ref).sum(dim=-1) + 1e-12) - 1e-6) * in_sa
    (n_ref * grad_out_sa).sum().backward()
    g_ref_sa = d_ref.grad.clone()

    # 2. FusedDDHingeLSE1D vs _active_lse_batched + quadratic/linear hinge
    x_low = 0.1 * torch.randn(4, 520, dtype=torch.float32)
    thr_low = torch.full((4,), 0.08, dtype=torch.float32)
    x_l_ref = x_low.clone().requires_grad_(True)
    v_l = torch.relu(thr_low.unsqueeze(1) - x_l_ref)
    loss_l_ref = 75.0 * _active_lse_batched(v_l, 25.0) + 100.0 * v_l.square().sum() + 30.0 * v_l.sum()
    loss_l_ref.backward()
    g_l_ref = x_l_ref.grad.clone()

    x_up = 0.35 * torch.rand(1, 520, dtype=torch.float32)
    thr_up = 0.15 + 0.10 * torch.rand(1, 520, dtype=torch.float32)
    x_u_ref = x_up.clone().requires_grad_(True)
    v_u = torch.relu(x_u_ref - thr_up)
    loss_u_ref = 28.0 * _active_lse_batched(v_u, 22.0) + 12.0 * v_u.square().sum() + 0.20 * v_u.sum()
    loss_u_ref.backward()
    g_u_ref = x_u_ref.grad.clone()

    # 3. fused_in_bounds_pair_3d & fused_syn_cfl_prepare_3d
    sh = (10, 12, 14)
    cn = 1.25 * (2.0 * torch.rand(1, *sh, 3) - 1.0)
    yn = 1.25 * (2.0 * torch.rand(1, *sh, 3) - 1.0)
    inb_ref = (((cn >= -1.0) & (cn <= 1.0)).all(dim=-1) & ((yn >= -1.0) & (yn <= 1.0)).all(dim=-1)).unsqueeze(1).to(torch.float32)

    gl = torch.randn(1, *sh, 3)
    gr = torch.randn(1, *sh, 3)
    xp = 10.0 * torch.randn(1, *sh, 3)
    wl = 0.5 * torch.randn(1, *sh, 3)
    wr = 0.5 * torch.randn(1, *sh, 3)
    sp = (1.2, 1.5, 2.0)
    sp_t = torch.tensor(sp, dtype=torch.float32)
    m_cfl = (0.05 * torch.eye(3) + 0.01 * torch.randn(3, 3)).contiguous()
    b_cfl = torch.tensor([-0.2, 0.1, -0.3], dtype=torch.float32)
    cfl_v = 0.6

    mn_l = _scaled_sq_sum(gl, sp_t, divide=True).amax().sqrt().clamp(min=1e-8)
    mn_r = _scaled_sq_sum(gr, sp_t, divide=True).amax().sqrt().clamp(min=1e-8)
    dl_ref = 0.5 * (gl * (cfl_v / mn_l) - gr * (cfl_v / mn_r))
    dr_ref = -dl_ref
    cl_lag_ref = physical_disp_to_normalized_fast(xp, wl, m_cfl, b_cfl)
    cr_lag_ref = physical_disp_to_normalized_fast(xp, wr, m_cfl, b_cfl)
    cl_eul_ref = physical_disp_to_normalized_fast(xp, dl_ref, m_cfl, b_cfl, subtract=True)
    cr_eul_ref = physical_disp_to_normalized_fast(xp, dr_ref, m_cfl, b_cfl, subtract=True)

    def _check_on_dev(dev_obj: torch.device):
        d1 = d_other_0.detach().clone().to(dev_obj).requires_grad_(True)
        n1 = K.FusedDDChordSA3D.apply(d1, base_sum.to(dev_obj), in_sa.to(dev_obj), a_sa_i32.to(dev_obj), w_sa_f32.to(dev_obj), err_mat.to(dev_obj))
        (n1 * grad_out_sa.to(dev_obj)).sum().backward()

        d2 = d_other_0.detach().clone().to(dev_obj).requires_grad_(True)
        n2 = K.FusedDDChordSA3D.apply(d2, base_sum.to(dev_obj), in_sa.to(dev_obj), a_sa_i32.to(dev_obj), w_sa_f32.to(dev_obj), err_mat.to(dev_obj))
        (n2 * grad_out_sa.to(dev_obj)).sum().backward()
        assert torch.equal(n1, n2) and torch.equal(d1.grad, d2.grad)
        assert float((n1.cpu() - n_ref).abs().max().item()) < 5e-6
        assert float((d1.grad.cpu() - g_ref_sa).abs().max().item()) < 5e-6

        xl = x_low.detach().clone().to(dev_obj).requires_grad_(True)
        ll, vml, xml = K.FusedDDHingeLSE1D.apply(xl, thr_low.to(dev_obj), True, False, 25.0, 75.0, 100.0, 30.0)
        ll.backward()
        assert abs(float(ll.item()) - float(loss_l_ref.item())) < 2e-3
        assert float((xl.grad.cpu() - g_l_ref).abs().max().item()) < 5e-5
        assert float((vml.cpu() - v_l.detach().amax(dim=1)).abs().max().item()) < 1e-6
        assert float((xml.cpu() - x_low.amin(dim=1)).abs().max().item()) < 1e-6

        xu = x_up.detach().clone().to(dev_obj).requires_grad_(True)
        lu, vmu, xmu = K.FusedDDHingeLSE1D.apply(xu, thr_up.to(dev_obj), False, True, 22.0, 28.0, 12.0, 0.20)
        lu.backward()
        assert abs(float(lu.item()) - float(loss_u_ref.item())) < 1e-3
        assert float((xu.grad.cpu() - g_u_ref).abs().max().item()) < 5e-5
        assert float((vmu.cpu() - v_u.detach().amax(dim=1)).abs().max().item()) < 1e-6
        assert float((xmu.cpu() - x_up.amin(dim=1)).abs().max().item()) < 1e-6

        ib = K.fused_in_bounds_pair_3d(cn.to(dev_obj), yn.to(dev_obj))
        assert ib is not None and torch.equal(ib.cpu(), inb_ref)

        dl_cf, dr_cf, cl_lag, cr_lag = K.fused_syn_cfl_prepare_3d(
            gl.to(dev_obj), gr.to(dev_obj), xp.to(dev_obj), wl.to(dev_obj), wr.to(dev_obj),
            sp, cfl_v, m_cfl.to(dev_obj), b_cfl.to(dev_obj), antisymmetric=True, lagrangian=True,
        )
        assert float((dl_cf.movedim(1, -1).cpu() - dl_ref).abs().max().item()) < 5e-6
        assert float((dr_cf.movedim(1, -1).cpu() - dr_ref).abs().max().item()) < 5e-6
        assert float((cl_lag.cpu() - cl_lag_ref).abs().max().item()) < 5e-6
        assert float((cr_lag.cpu() - cr_lag_ref).abs().max().item()) < 5e-6

        dl_cl, dr_cl, cl_eul, cr_eul = K.fused_syn_cfl_prepare_3d(
            gl.to(dev_obj), gr.to(dev_obj), xp.to(dev_obj), wl.to(dev_obj), wr.to(dev_obj),
            sp, cfl_v, m_cfl.to(dev_obj), b_cfl.to(dev_obj), antisymmetric=True, lagrangian=False,
        )
        assert float((dl_cl.cpu() - dl_ref).abs().max().item()) < 5e-6
        assert float((dr_cl.cpu() - dr_ref).abs().max().item()) < 5e-6
        assert float((cl_eul.cpu() - cl_eul_ref).abs().max().item()) < 5e-6
        assert float((cr_eul.cpu() - cr_eul_ref).abs().max().item()) < 5e-6

    if torch.backends.mps.is_available() and os.environ.get("SYNTX_DEVICE", "").lower() != "cpu":
        _check_on_dev(torch.device("mps"))

    monkeypatch.delenv("SYNTX_DISABLE_CUSTOM_KERNELS", raising=False)
    monkeypatch.setattr(K, "_DISABLE_CUSTOM_KERNELS", False)
    monkeypatch.setattr(K, "_CUDA_NVRTC_FAILED", False)
    monkeypatch.setattr(K, "_CUDA_KERNEL_CACHE", {})
    monkeypatch.setattr(K, "has_mps_shader_backend", lambda device=None: False)
    monkeypatch.setattr(K, "has_cuda_nvrtc_backend", lambda device=None: not K._custom_kernels_disabled())
    monkeypatch.setattr(torch.cuda, "_compile_kernel", _make_host_cuda_compiler(), raising=False)
    _check_on_dev(torch.device("cpu"))
    assert ("r2_3d", "dd_chord_sa_fwd_3d") in K._CUDA_KERNEL_CACHE
    assert ("r2_3d", "dd_hinge_stats_2d") in K._CUDA_KERNEL_CACHE
    assert ("r2_3d", "syn_cfl_delta_coords_3d") in K._CUDA_KERNEL_CACHE


def test_fused_bspline_3d_cuda_mps_twin_parity(monkeypatch):
    """Verify ``bspline_sample_cidx_3d`` and ``bspline_sample_affine_3d`` on host-compiled CUDA C++ twin."""
    import numpy as np

    from syntx import core as K_pkg
    from syntx.transforms import _bspline_prefilter_and_pad_5d, _sample_bspline_padded_5d

    K = K_pkg.kernels
    rng = np.random.default_rng(20261202)
    vol = rng.standard_normal((3, 1, 14, 18, 16), dtype=np.float32)
    cidx = torch.tensor(rng.uniform(-1.2, 18.5, size=(3, 512, 3)), dtype=torch.float32)
    sc = torch.tensor([1.0, 0.91, 1.07], dtype=torch.float32)
    c_pad = _bspline_prefilter_and_pad_5d(torch.from_numpy(vol))
    shape_t = torch.tensor([16.0, 18.0, 14.0])

    # Pure ATen reference (with custom kernels disabled)
    monkeypatch.setattr(K, "has_mps_shader_backend", lambda device=None: False)
    monkeypatch.setattr(K, "has_cuda_nvrtc_backend", lambda device=None: False)
    ref_in = _sample_bspline_padded_5d(c_pad, cidx, shape_t, check_inside=True, defaultvalue=-2.25, scales=sc)
    ref_un = _sample_bspline_padded_5d(c_pad, cidx[:1], shape_t, check_inside=False, defaultvalue=0.0, scales=None)

    gz, gy, gx = torch.meshgrid(
        torch.arange(14, dtype=torch.float32) + 0.15,
        torch.arange(18, dtype=torch.float32) - 0.25,
        torch.arange(16, dtype=torch.float32) + 0.35,
        indexing="ij",
    )
    cidx_grid = torch.stack([gx.reshape(-1), gy.reshape(-1), gz.reshape(-1)], dim=-1).unsqueeze(0).expand(3, -1, -1)
    ref_aff = _sample_bspline_padded_5d(
        c_pad, cidx_grid, shape_t, check_inside=True, defaultvalue=-1.5, scales=sc
    ).reshape(3, 14, 18, 16)

    # Enable host-compiled CUDA C++ twin
    monkeypatch.delenv("SYNTX_DISABLE_CUSTOM_KERNELS", raising=False)
    monkeypatch.setattr(K, "_DISABLE_CUSTOM_KERNELS", False)
    monkeypatch.setattr(K, "_CUDA_NVRTC_FAILED", False)
    monkeypatch.setattr(K, "_CUDA_KERNEL_CACHE", {})
    monkeypatch.setattr(K, "has_cuda_nvrtc_backend", lambda device=None: not K._custom_kernels_disabled())
    monkeypatch.setattr(torch.cuda, "_compile_kernel", _make_host_cuda_compiler(), raising=False)

    got_in = _sample_bspline_padded_5d(c_pad, cidx, shape_t, check_inside=True, defaultvalue=-2.25, scales=sc)
    got_un = _sample_bspline_padded_5d(c_pad, cidx[:1], shape_t, check_inside=False, defaultvalue=0.0, scales=None)
    assert ("r2_3d", "bspline_sample_cidx_3d") in K._CUDA_KERNEL_CACHE
    assert float((got_in - ref_in).abs().max().item()) < 2e-5
    assert float((got_un - ref_un).abs().max().item()) < 2e-5

    m_idx = torch.eye(3, 4, dtype=torch.float32).unsqueeze(0).repeat(3, 1, 1)
    m_idx[:, 0, 3] = 0.35
    m_idx[:, 1, 3] = -0.25
    m_idx[:, 2, 3] = 0.15
    got_aff = K.fused_bspline_sample_affine_3d(
        c_pad, m_idx, (16, 18, 14), (16, 18, 14), defaultvalue=-1.5, scales=sc
    )
    assert got_aff is not None
    assert ("r2_3d", "bspline_sample_affine_3d") in K._CUDA_KERNEL_CACHE
    assert float((got_aff - ref_aff).abs().max().item()) < 2e-5


def test_rigid_trilinear_sample_points_3d_cuda_mps_twin_parity(monkeypatch):
    """Dual-backend CUDA NVRTC host-compiled twin & live MPS parity for ``rigid_trilinear_sample_points_3d``."""
    from syntx.core.grid import _image_spatial_gradient, grid_sample_nd
    from syntx.motion_batched import _batched_rodrigues, _compute_idx_affine, _fold_rigid_to_idx
    from syntx.pyramid import prebuild_warp

    rng = np.random.default_rng(20261202)
    b_sz, nz, ny, nx = 3, 14, 16, 15
    mov_np = rng.normal(0.5, 0.25, size=(b_sz, nz, ny, nx)).astype(np.float32)
    xc_np = rng.uniform(-22.0, 22.0, size=(320, 3)).astype(np.float32)
    c_phys_np = np.array([3.5, -2.0, 1.5], dtype=np.float32)
    origin = (-14.0, -18.0, -10.0)
    spacing = (1.8, 2.0, 2.2)
    theta = 0.27
    direction = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.08],
            [np.sin(theta), np.cos(theta), -0.05],
            [-0.04, 0.07, 0.99],
        ],
        dtype=np.float64,
    )
    q_dir, _ = np.linalg.qr(direction)
    f_m, o_m = (2.0, 2.0, 2.0), (0.5, 0.5, 0.5)
    p_vec_np = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    t_init = np.array([[1.2, -0.7, 0.4], [-0.5, 1.4, -0.8], [0.2, 0.3, 1.1]], dtype=np.float32)
    w_init = np.array([[0.08, -0.05, 0.04], [-0.04, 0.09, -0.03], [0.02, -0.06, 0.07]], dtype=np.float32)
    a_pe_init = np.array(
        [
            [0.45, 0.02, -0.015, 0.01],
            [-0.3, -0.01, 0.025, -0.015],
            [0.2, 0.015, 0.01, -0.02],
        ],
        dtype=np.float32,
    )
    gain_init = np.array([1.05, 0.92, 1.13], dtype=np.float32)
    t_bm_init = rng.normal(0.0, 1.2, size=(b_sz, 5, 3)).astype(np.float32)
    w_bm_init = rng.normal(0.0, 0.12, size=(b_sz, 5, 3)).astype(np.float32)
    sc_bm_init = rng.uniform(0.85, 1.15, size=(b_sz, 5)).astype(np.float32)
    weights_1 = rng.normal(0.0, 0.3, size=(b_sz, 320)).astype(np.float32)

    def _run_reference_cpu():
        mov = torch.tensor(mov_np, dtype=torch.float32)
        grad_I = _image_spatial_gradient(mov.unsqueeze(1))
        xc = torch.tensor(xc_np, dtype=torch.float32)
        c_phys = torch.tensor(c_phys_np, dtype=torch.float32)
        p_vec = torch.tensor(p_vec_np, dtype=torch.float32)
        t = torch.tensor(t_init, dtype=torch.float32, requires_grad=True)
        w = torch.tensor(w_init, dtype=torch.float32, requires_grad=True)
        a_pe = torch.tensor(a_pe_init, dtype=torch.float32, requires_grad=True)
        gt = torch.tensor(gain_init, dtype=torch.float32)
        R = _batched_rodrigues(w)
        y_phys = torch.einsum("bij,sj->bsi", R, xc) + c_phys + t.unsqueeze(1)
        disp = a_pe[:, 0:1] + torch.einsum("bsi,bi->bs", y_phys - c_phys, a_pe[:, 1:4])
        y_pe = y_phys + disp.unsqueeze(-1) * p_vec
        warp_fn = prebuild_warp(origin, q_dir, spacing, f_m, o_m, (nz, ny, nx), device=mov.device, dtype=torch.float32)
        grid = warp_fn(y_pe).view(b_sz, 1, 1, -1, 3)
        jac = 1.0 + a_pe[:, 1:4] @ p_vec
        out = grid_sample_nd(
            mov.unsqueeze(1), grid, mode="bilinear", padding_mode="zeros", align_corners=True,
            interpolator="linear", use_analytical_gradients=True, precomputed_grad_I=grad_I,
        ).reshape(b_sz, -1) * (jac * gt).unsqueeze(1)
        (out * torch.tensor(weights_1, dtype=torch.float32)).sum().backward()

        with torch.no_grad():
            q_len = b_sz * 5
            t_b = torch.tensor(t_bm_init, dtype=torch.float32).reshape(q_len, 3)
            w_b = torch.tensor(w_bm_init, dtype=torch.float32).reshape(q_len, 3)
            R_b = _batched_rodrigues(w_b)
            y_bm = torch.einsum("qij,sj->qsi", R_b, xc) + c_phys + t_b.unsqueeze(1)
            grid_bm = warp_fn(y_bm).view(b_sz, 5, 1, 320, 3)
            out_bm = grid_sample_nd(
                mov.unsqueeze(1), grid_bm, mode="bilinear", padding_mode="zeros", align_corners=True,
                interpolator="linear", use_analytical_gradients=True, precomputed_grad_I=grad_I,
            ).reshape(b_sz, 5, 320) * torch.tensor(sc_bm_init, dtype=torch.float32).unsqueeze(-1)
        return out.detach(), t.grad.detach(), w.grad.detach(), a_pe.grad.detach(), out_bm.detach()

    ref_out, ref_gt, ref_gw, ref_ga, ref_bm = _run_reference_cpu()

    def _run_fused_on_device(dev):
        mov = torch.tensor(mov_np, dtype=torch.float32, device=dev)
        xc = torch.tensor(xc_np, dtype=torch.float32, device=dev)
        c_phys = torch.tensor(c_phys_np, dtype=torch.float32, device=dev)
        p_vec = torch.tensor(p_vec_np, dtype=torch.float32, device=dev)
        m_idx, b_idx = _compute_idx_affine(origin, q_dir, spacing, f_m, o_m, device=dev, dtype=torch.float32)

        t = torch.tensor(t_init, dtype=torch.float32, device=dev, requires_grad=True)
        w = torch.tensor(w_init, dtype=torch.float32, device=dev, requires_grad=True)
        a_pe = torch.tensor(a_pe_init, dtype=torch.float32, device=dev, requires_grad=True)
        gt = torch.tensor(gain_init, dtype=torch.float32, device=dev)
        R = _batched_rodrigues(w)
        a_idx, c_idx = _fold_rigid_to_idx(R, t, c_phys, m_idx, b_idx, a_pe=a_pe, p_vec=p_vec)
        jac = 1.0 + a_pe[:, 1:4] @ p_vec
        out = K.rigid_trilinear_sample_points_3d(mov, xc, a_idx, c_idx, scale_q=jac * gt)
        assert out is not None
        (out * torch.tensor(weights_1, dtype=torch.float32, device=dev)).sum().backward()

        with torch.no_grad():
            t_b = torch.tensor(t_bm_init, dtype=torch.float32, device=dev).reshape(b_sz * 5, 3)
            w_b = torch.tensor(w_bm_init, dtype=torch.float32, device=dev).reshape(b_sz * 5, 3)
            R_b = _batched_rodrigues(w_b)
            a_bm, c_bm = _fold_rigid_to_idx(R_b, t_b, c_phys, m_idx, b_idx)
            out_bm = K.rigid_trilinear_sample_points_3d(
                mov,
                xc,
                a_bm.view(b_sz, 5, 3, 3),
                c_bm.view(b_sz, 5, 3),
                scale_q=torch.tensor(sc_bm_init, dtype=torch.float32, device=dev),
            )
            assert out_bm is not None
        return (
            out.detach().cpu(),
            t.grad.detach().cpu(),
            w.grad.detach().cpu(),
            a_pe.grad.detach().cpu(),
            out_bm.detach().cpu(),
        )

    # 1. Host-compiled CUDA C++ twin
    with monkeypatch.context() as mp:
        mp.delenv("SYNTX_DISABLE_CUSTOM_KERNELS", raising=False)
        mp.setattr(K, "_DISABLE_CUSTOM_KERNELS", False)
        mp.setattr(K, "_CUDA_NVRTC_FAILED", False)
        mp.setattr(K, "_CUDA_KERNEL_CACHE", {})
        mp.setattr(K, "has_mps_shader_backend", lambda device=None: False)
        mp.setattr(K, "has_cuda_nvrtc_backend", lambda device=None: not K._custom_kernels_disabled())
        mp.setattr(torch.cuda, "_compile_kernel", _make_host_cuda_compiler(), raising=False)

        c1 = _run_fused_on_device(torch.device("cpu"))
        c2 = _run_fused_on_device(torch.device("cpu"))
        assert ("r2_3d", "rigid_sample_pts_fwd_3d") in K._CUDA_KERNEL_CACHE
        assert ("r2_3d", "rigid_sample_pts_bwd_3d") in K._CUDA_KERNEL_CACHE
        for a, b in zip(c1, c2):
            assert torch.equal(a, b)
        for got, ref in zip(c1, (ref_out, ref_gt, ref_gw, ref_ga, ref_bm)):
            assert float((got - ref).abs().max().item()) < 2e-5

    # 2. Live Metal MPS parity & determinism
    if torch.backends.mps.is_available():
        m1 = _run_fused_on_device(torch.device("mps"))
        m2 = _run_fused_on_device(torch.device("mps"))
        for a, b in zip(m1, m2):
            assert torch.equal(a, b)
        for got, ref in zip(m1, (ref_out, ref_gt, ref_gw, ref_ga, ref_bm)):
            assert float((got - ref).abs().max().item()) < 2e-5


def test_dilate_mask_l1_3d_cuda_mps_cpu_triple_parity(monkeypatch):
    """Bitwise parity of 3-D L1-diamond binary dilation across host-compiled CUDA C++ twin,
    live Apple Metal MPS, CPU AOT C++17, and pure-PyTorch reference for r in {1, 2, 3}."""
    from syntx._aot import set_aot_enabled
    from syntx.core.digital_diffeomorphism import _dilate_mask_nd

    def _ref_dilate_cpu(mask: torch.Tensor, radius: int) -> torch.Tensor:
        out = mask.clone()
        for _ in range(radius):
            cur = out
            nxt = cur.clone()
            for ax in range(1, 4):
                n = cur.shape[ax]
                if n <= 1:
                    continue
                sl_lo = [slice(None)] * 4
                sl_hi = [slice(None)] * 4
                sl_lo[ax] = slice(0, n - 1)
                sl_hi[ax] = slice(1, n)
                nxt[tuple(sl_lo)] = nxt[tuple(sl_lo)] | cur[tuple(sl_hi)]
                nxt[tuple(sl_hi)] = nxt[tuple(sl_hi)] | cur[tuple(sl_lo)]
            out = nxt
        return out

    gen = torch.Generator().manual_seed(20261221)
    # Include boundary hits, corner hits, scattered interior points, and an empty batch item
    m_b2 = torch.zeros((2, 19, 23, 27), dtype=torch.bool)
    m_b2[0] = torch.rand((19, 23, 27), generator=gen) < 0.008
    m_b2[0, 0, 0, 0] = True
    m_b2[0, -1, -1, -1] = True
    m_b2[0, 9, 0, 13] = True
    # Batch item 1: all-zero empty mask (tests active z-slab skip & zero preservation)
    m_b1 = m_b2[:1].clone()

    for mask in (m_b1, m_b2):
        for r in (1, 2, 3):
            ref = _ref_dilate_cpu(mask, r)

            # 1. CPU AOT C++17 parity
            prev_aot = set_aot_enabled(True)
            try:
                got_aot = _dilate_mask_nd(mask, r)
            finally:
                set_aot_enabled(prev_aot)
            assert got_aot.dtype == torch.bool
            assert torch.equal(got_aot, ref), f"CPU AOT mismatch for shape={mask.shape}, r={r}"

            # 2. Host-compiled CUDA C++ twin parity
            with monkeypatch.context() as mp:
                mp.delenv("SYNTX_DISABLE_CUSTOM_KERNELS", raising=False)
                mp.setattr(K, "_DISABLE_CUSTOM_KERNELS", False)
                mp.setattr(K, "_CUDA_NVRTC_FAILED", False)
                mp.setattr(K, "_CUDA_KERNEL_CACHE", {})
                mp.setattr(K, "has_mps_shader_backend", lambda device=None: False)
                mp.setattr(K, "has_cuda_nvrtc_backend", lambda device=None: not K._custom_kernels_disabled())
                mp.setattr(torch.cuda, "_compile_kernel", _make_host_cuda_compiler(), raising=False)

                got_cuda = K.fused_dilate_mask_l1_3d(mask, r)
                assert got_cuda is not None
                assert ("dilate_mask_3d", "dilate_mask_l1_3d") in K._CUDA_KERNEL_CACHE
                assert got_cuda.dtype == torch.bool
                assert torch.equal(got_cuda, ref), f"CUDA twin mismatch for shape={mask.shape}, r={r}"

            # 3. Live Metal MPS parity
            if torch.backends.mps.is_available():
                got_mps = _dilate_mask_nd(mask.to("mps"), r).cpu()
                assert got_mps.dtype == torch.bool
                assert torch.equal(got_mps, ref), f"MPS mismatch for shape={mask.shape}, r={r}"




