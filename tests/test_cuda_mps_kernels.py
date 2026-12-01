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
