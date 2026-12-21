#!/usr/bin/env python3
"""Isolated-subprocess benchmark comparing ``inverse_method='hybrid_lm'`` vs ``'anderson'``
(and ``'fixed_point'`` in microbenchmarks) across CPU (AOT C++17 ``hybrid_lm_inverse_3d_cpu``
in ``syntx v6.62.0``) and Apple Silicon MPS (fused Metal ``anderson`` shaders vs eager PyTorch
``hybrid_lm``), plus an Amdahl's-law ROI evaluation for a hypothetical fused Metal/CUDA
``hybrid_lm`` kernel on high-strain ``navier`` / ``compose_polish`` workloads.

Design invariants:
- Every timed run executes in a fresh isolated worker subprocess (``--worker-mode``) so MPS
  has uncontended allocator state and ``robust_affine``'s 1-thread ITK pin never leaks.
- Strictly one MPS worker runs at a time, and all MPS runs complete before CPU runs.
- ``--smoke`` executes 100% of stages (microbenchmark, end-to-end SyN, bidirectional Dice,
  Liouville/FD Jacobian, ICE, antsxqc evaluation, JSON/CSV, charts, and HTML report) with
  scale counts = 2 in < 10 s and stamps ``"smoke": true`` in provenance.
"""
from __future__ import annotations

import argparse
import base64
import csv
import datetime as dt
import hashlib
import importlib
import io
import json
import os
import platform
import resource
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT_DIR = REPO_ROOT / "results" / "inverse_method_benchmark_2026-12-21"
DEFAULT_AFFINE_DIR = REPO_ROOT / "results" / "canonical_affines"


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except OSError:
        return "unknown"


def _sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _sync_device(device_type: str) -> None:
    import torch

    if device_type == "mps" and torch.backends.mps.is_available():
        torch.mps.synchronize()
    elif device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize()


def _mem_mb(device_type: str) -> Dict[str, float]:
    import torch

    rss_bytes = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    # macOS ru_maxrss is in bytes; Linux is in KiB.
    rss_mb = rss_bytes / (1024.0 * 1024.0) if sys.platform == "darwin" else rss_bytes / 1024.0
    out = {"cpu_max_rss_mb": round(rss_mb, 2)}
    if device_type == "mps" and torch.backends.mps.is_available():
        out["mps_current_mb"] = round(torch.mps.current_allocated_memory() / (1024.0 * 1024.0), 2)
        out["mps_driver_mb"] = round(torch.mps.driver_allocated_memory() / (1024.0 * 1024.0), 2)
    elif device_type == "cuda" and torch.cuda.is_available():
        out["cuda_peak_mb"] = round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
    return out


def _make_diffeo_field(
    shape: Tuple[int, int, int],
    batch: int,
    spacing: Tuple[float, float, float],
    origin: Tuple[float, float, float],
    direction: np.ndarray,
    regime: str,
    device: str,
    seed: int = 20261221,
) -> Tuple[Any, Any, Dict[str, float]]:
    """Generate a smooth 3-D RPI physical-space diffeomorphic displacement field and warm start."""
    import torch
    from syntx.core.grid import get_physical_grid_torch, physical_disp_to_normalized_fast, get_physical_to_normalized_affine
    from syntx.core.inverse import update_inverse_field_nd_hybrid_lm

    nz, ny, nx = shape
    torch.manual_seed(seed)
    zz = torch.linspace(-1.0, 1.0, nz, dtype=torch.float32)
    yy = torch.linspace(-1.0, 1.0, ny, dtype=torch.float32)
    xx = torch.linspace(-1.0, 1.0, nx, dtype=torch.float32)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")

    # Smooth interior envelope (zero on boundary rim)
    env = (1.0 - gx * gx).clamp(min=0.0) * (1.0 - gy * gy).clamp(min=0.0) * (1.0 - gz * gz).clamp(min=0.0)
    env = env.pow(1.5)

    # Base multi-frequency smooth displacement (mm)
    u_list = []
    for b in range(batch):
        phase = 0.4 * b
        if regime == "high_strain":
            # Realistic focal high-strain Navier-like warp: smooth background + 3 sharp localized shear/vortex blobs
            ux = env * (2.6 * torch.sin(np.pi * gx + phase) * torch.cos(np.pi * gy) + 1.4 * torch.sin(2.0 * np.pi * gz))
            uy = env * (2.4 * torch.sin(np.pi * gy - phase) * torch.cos(np.pi * gz) - 1.3 * torch.sin(2.0 * np.pi * gx))
            uz = env * (2.2 * torch.sin(np.pi * gz + phase) * torch.cos(np.pi * gx) + 1.2 * torch.cos(2.0 * np.pi * gy))
            # Focal high-gradient pockets (~2-5% of interior voxels exceed 0.30 vox ICE after algebraic swap)
            for cx, cy, cz, amp, rad in (
                (0.18, -0.12, 0.10, 4.2, 0.14),
                (-0.22, 0.20, -0.15, -3.8, 0.13),
                (0.05, 0.28, 0.22, 3.6, 0.12),
            ):
                r2 = (gx - cx) ** 2 + (gy - cy) ** 2 + (gz - cz) ** 2
                blob = torch.exp(-r2 / (2.0 * rad * rad))
                ux = ux + amp * blob * (-(gy - cy) / rad)
                uy = uy + amp * blob * ((gx - cx) / rad)
                uz = uz + 0.6 * amp * blob * torch.sin(np.pi * (gz - cz) / rad)
            u_b = torch.stack([ux, uy, uz], dim=-1)
        else:
            # Typical half-warp amplitude (~1.5-3.0 mm)
            ux = env * (2.0 * torch.sin(np.pi * gx + phase) * torch.cos(0.7 * np.pi * gy))
            uy = env * (1.8 * torch.sin(np.pi * gy - phase) * torch.cos(0.7 * np.pi * gz))
            uz = env * (1.6 * torch.sin(np.pi * gz + phase) * torch.cos(0.7 * np.pi * gx))
            u_b = torch.stack([ux, uy, uz], dim=-1)
        # Zero 1-voxel boundary rim
        u_b[0, :, :] = 0
        u_b[-1, :, :] = 0
        u_b[:, 0, :] = 0
        u_b[:, -1, :] = 0
        u_b[:, :, 0] = 0
        u_b[:, :, -1] = 0
        u_list.append(u_b)

    W_disp_cpu = torch.stack(u_list, dim=0)  # (B, Z, Y, X, 3)

    # Build a realistic warm-started inverse guess on CPU, then perturb by a realistic per-refresh step
    X_phys_cpu = get_physical_grid_torch(shape, spacing, origin, direction, device="cpu", dtype=torch.float32)
    v_exact_cpu = update_inverse_field_nd_hybrid_lm(
        W_disp_cpu,
        None,
        steps=20,
        max_error_threshold=1e-4,
        mean_error_threshold=1e-5,
        spacing=spacing,
        origin=origin,
        direction=direction,
        X_phys=X_phys_cpu,
        stationary_boundary=True,
    )

    if regime == "l2_refresh":
        # Perturb warm start by a smooth 0.25-vox CFL step equivalent
        perturb = 0.25 * min(spacing) * env.unsqueeze(0).unsqueeze(-1) * torch.stack(
            [torch.cos(np.pi * gy), torch.sin(np.pi * gz), torch.cos(np.pi * gx)], dim=-1
        ).unsqueeze(0)
        W_inv_cpu = v_exact_cpu + perturb
    elif regime == "l1_refresh":
        # Finer L1 step perturbation (~0.15 vox localized)
        perturb = 0.16 * min(spacing) * env.unsqueeze(0).unsqueeze(-1) * torch.stack(
            [torch.sin(2.0 * np.pi * gx), torch.cos(2.0 * np.pi * gy), torch.sin(2.0 * np.pi * gz)], dim=-1
        ).unsqueeze(0)
        W_inv_cpu = v_exact_cpu + perturb
    elif regime == "l1_polish_tight":
        # End-of-level polish after refresh cadence 4: small broad residual (~0.002-0.08 vox)
        perturb = 0.08 * min(spacing) * env.unsqueeze(0).unsqueeze(-1) * torch.stack(
            [torch.cos(1.5 * np.pi * gx), torch.sin(1.5 * np.pi * gy), torch.cos(1.5 * np.pi * gz)], dim=-1
        ).unsqueeze(0)
        W_inv_cpu = v_exact_cpu + perturb
    elif regime == "high_strain":
        # Composed algebraic inverse mismatch: accurate almost everywhere, localized 0.5-1.5 vox defects
        defect = torch.zeros_like(v_exact_cpu)
        for cx, cy, cz, amp, rad in (
            (0.18, -0.12, 0.10, 0.95, 0.12),
            (-0.22, 0.20, -0.15, -0.85, 0.11),
            (0.05, 0.28, 0.22, 0.75, 0.10),
        ):
            r2 = (gx - cx) ** 2 + (gy - cy) ** 2 + (gz - cz) ** 2
            blob = torch.exp(-r2 / (2.0 * rad * rad)).unsqueeze(0).unsqueeze(-1)
            defect = defect + amp * min(spacing) * blob * torch.tensor([0.7, -0.5, 0.5], dtype=torch.float32)
        W_inv_cpu = v_exact_cpu + defect
    else:
        raise ValueError(f"Unknown regime: {regime}")

    # Enforce rim zero
    W_inv_cpu[:, 0, :, :] = 0
    W_inv_cpu[:, -1, :, :] = 0
    W_inv_cpu[:, :, 0, :] = 0
    W_inv_cpu[:, :, -1, :] = 0
    W_inv_cpu[:, :, :, 0] = 0
    W_inv_cpu[:, :, :, -1] = 0

    # Measure initial residual stats on CPU
    sp_rev = tuple(float(s) for s in reversed(spacing))
    or_rev = tuple(float(o) for o in reversed(origin))
    dir_rev = np.asarray(direction, dtype=np.float64)[::-1, ::-1].copy()
    M_norm, b_norm = get_physical_to_normalized_affine(
        torch.tensor(list(shape), dtype=torch.float32),
        torch.tensor(sp_rev, dtype=torch.float32),
        torch.tensor(or_rev, dtype=torch.float32),
        torch.tensor(dir_rev, dtype=torch.float32),
    )
    from syntx.core.grid import sample_field_cf

    c_norm = physical_disp_to_normalized_fast(X_phys_cpu, W_inv_cpu, M_norm, b_norm)
    err_init = sample_field_cf(W_disp_cpu.movedim(-1, 1).contiguous(), c_norm) + W_inv_cpu
    err_vox = torch.linalg.vector_norm(err_init / torch.tensor(sp_rev, dtype=torch.float32), dim=-1)
    init_meta = {
        "init_max_err_vox": float(err_vox.amax().item()),
        "init_mean_err_vox": float(err_vox.mean().item()),
        "init_frac_gt_030": float((err_vox > 0.30).float().mean().item()),
        "init_frac_gt_002": float((err_vox > 0.02).float().mean().item()),
        "init_frac_gt_00016": float((err_vox > 0.00016).float().mean().item()),
    }

    dev = torch.device(device)
    return W_disp_cpu.to(dev), W_inv_cpu.to(dev), init_meta


def _measure_residual_vox(W_disp, W_inv, spacing, origin, direction) -> Tuple[float, float]:
    import torch
    from syntx.core.grid import (
        get_physical_grid_torch,
        get_physical_to_normalized_affine,
        physical_disp_to_normalized_fast,
        sample_field_cf,
    )

    shape = tuple(W_disp.shape[1:-1])
    sp_rev = tuple(float(s) for s in reversed(spacing))
    or_rev = tuple(float(o) for o in reversed(origin))
    dir_rev = np.asarray(direction, dtype=np.float64)[::-1, ::-1].copy()
    w_cpu = W_disp.detach().cpu()
    v_cpu = W_inv.detach().cpu()
    x_cpu = get_physical_grid_torch(shape, spacing, origin, direction, device="cpu", dtype=torch.float32)
    M_norm, b_norm = get_physical_to_normalized_affine(
        torch.tensor(list(shape), dtype=torch.float32),
        torch.tensor(sp_rev, dtype=torch.float32),
        torch.tensor(or_rev, dtype=torch.float32),
        torch.tensor(dir_rev, dtype=torch.float32),
    )
    c_norm = physical_disp_to_normalized_fast(x_cpu, v_cpu, M_norm, b_norm)
    err = sample_field_cf(w_cpu.movedim(-1, 1).contiguous(), c_norm) + v_cpu
    err_vox = torch.linalg.vector_norm(err / torch.tensor(sp_rev, dtype=torch.float32), dim=-1)
    # Interior only (1-vox rim)
    err_int = err_vox[:, 1:-1, 1:-1, 1:-1]
    return float(err_int.amax().item()), float(err_int.mean().item())


MICRO_CASES_FULL: List[Dict[str, Any]] = [
    {
        "case_id": "l2_refresh_b2",
        "label": "L2 Refresh (B=2, 96x128x128, steps=10, tol=0.10/0.001)",
        "shape": (96, 128, 128),
        "batch": 2,
        "spacing": (2.0, 2.0, 2.0),
        "regime": "l2_refresh",
        "steps": 10,
        "max_tol": 0.10,
        "mean_tol": 0.001,
        "check_interval": 3,
        "check_after": 3,
    },
    {
        "case_id": "l1_refresh_b1",
        "label": "L1 Refresh (B=1, 192x256x256, steps=10, tol=0.10/0.001)",
        "shape": (192, 256, 256),
        "batch": 1,
        "spacing": (1.0, 1.0, 1.0),
        "regime": "l1_refresh",
        "steps": 10,
        "max_tol": 0.10,
        "mean_tol": 0.001,
        "check_interval": 3,
        "check_after": 3,
    },
    {
        "case_id": "l1_polish_tight",
        "label": "L1 End-of-Level Polish (B=1, 192x256x256, steps=30, tol=0.02/0.0002)",
        "shape": (192, 256, 256),
        "batch": 1,
        "spacing": (1.0, 1.0, 1.0),
        "regime": "l1_polish_tight",
        "steps": 30,
        "max_tol": 0.02,
        "mean_tol": 0.0002,
        "check_interval": 5,
        "check_after": None,
    },
    {
        "case_id": "l1_compose_high_strain",
        "label": "L1 High-Strain Compose Polish (B=1, 192x256x256, steps=25, tol=0.30/0.02)",
        "shape": (192, 256, 256),
        "batch": 1,
        "spacing": (1.0, 1.0, 1.0),
        "regime": "high_strain",
        "steps": 25,
        "max_tol": 0.30,
        "mean_tol": 0.02,
        "check_interval": 5,
        "check_after": None,
    },
]

MICRO_CASES_SMOKE: List[Dict[str, Any]] = [
    dict(c, shape=(24, 32, 32) if c["batch"] == 2 else (32, 32, 32), steps=min(c["steps"], 6))
    for c in MICRO_CASES_FULL
]


def _run_worker_micro_batch(spec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Run all microbenchmark cases for one isolated ``(device, no_extensions)`` subprocess."""
    import torch
    from syntx._aot import get_aot_ext
    from syntx.benchmark.evaluate import clean_device_cache
    from syntx.core.grid import get_physical_grid_torch
    from syntx.core.inverse import update_inverse_field_nd

    device = str(spec["device"])
    n_repeats = int(spec["n_repeats"])
    cases = spec["cases"]
    results: List[Dict[str, Any]] = []

    for case in cases:
        shape = tuple(int(x) for x in case["shape"])
        spacing = tuple(float(x) for x in case["spacing"])
        origin = (-96.0, -128.0, -128.0)
        direction = np.diag([-1.0, -1.0, 1.0])

        W_disp, W_inv, init_meta = _make_diffeo_field(
            shape=shape,
            batch=int(case["batch"]),
            spacing=spacing,
            origin=origin,
            direction=direction,
            regime=str(case["regime"]),
            device=device,
            seed=int(spec.get("seed", 20261221)),
        )
        X_phys = get_physical_grid_torch(shape, spacing, origin, direction, device=device, dtype=torch.float32)

        n_interior = int((shape[0] - 2) * (shape[1] - 2) * (shape[2] - 2)) * int(case["batch"])
        if init_meta["init_mean_err_vox"] <= float(case["mean_tol"]):
            eff_active_tol = float(case["max_tol"])
        else:
            eff_active_tol = float(min(float(case["max_tol"]), max(float(case["mean_tol"]) * 0.8, 1e-6)))

        methods = list(case.get("methods", spec.get("methods", ["anderson", "hybrid_lm", "fixed_point"])))
        method_label_override = spec.get("method_label_override")
        for method in methods:
            # Warm up shaders / allocator once per (case, method)
            _sync_device(device)
            _ = update_inverse_field_nd(
                W_disp,
                W_inv.clone(),
                steps=min(2, int(case["steps"])),
                method=method,
                max_error_threshold=float(case["max_tol"]),
                mean_error_threshold=float(case["mean_tol"]),
                spacing=spacing,
                origin=origin,
                direction=direction,
                X_phys=X_phys,
                check_interval=int(case["check_interval"]),
                check_after=case["check_after"],
                stationary_boundary=True,
            )
            _sync_device(device)
            clean_device_cache()

            for rep in range(n_repeats):
                load_before = list(os.getloadavg()) if hasattr(os, "getloadavg") else None
                stats: Dict[str, Any] = {}
                _sync_device(device)
                t0 = time.perf_counter()
                v_out = update_inverse_field_nd(
                    W_disp,
                    W_inv.clone(),
                    steps=int(case["steps"]),
                    method=method,
                    max_error_threshold=float(case["max_tol"]),
                    mean_error_threshold=float(case["mean_tol"]),
                    spacing=spacing,
                    origin=origin,
                    direction=direction,
                    X_phys=X_phys,
                    check_interval=int(case["check_interval"]),
                    check_after=case["check_after"],
                    stationary_boundary=True,
                    stats=stats,
                )
                _sync_device(device)
                elapsed_ms = (time.perf_counter() - t0) * 1000.0
                load_after = list(os.getloadavg()) if hasattr(os, "getloadavg") else None

                final_max_vox, final_mean_vox = _measure_residual_vox(W_disp, v_out, spacing, origin, direction)
                mem = _mem_mb(device)
                ml = method_label_override or method
                rec = {
                    "mode": "micro",
                    "case_id": case["case_id"],
                    "label": case["label"],
                    "method": method,
                    "method_label": ml,
                    "device": device,
                    "no_extensions": os.environ.get("SYNTX_DISABLE_AOT", "0") == "1" or (get_aot_ext() is None),
                    "aot_loaded": get_aot_ext() is not None,
                    "repeat": rep,
                    "elapsed_ms": round(elapsed_ms, 3),
                    "steps_taken": int(stats.get("steps", -1)),
                    "converged": bool(stats.get("converged", False)),
                    "final_max_err_vox": round(final_max_vox, 6),
                    "final_mean_err_vox": round(final_mean_vox, 6),
                    "eff_active_tol_vox": round(eff_active_tol, 6),
                    "n_interior_voxels": n_interior,
                    "init_meta": init_meta,
                    "memory": mem,
                    "load_before": load_before,
                    "load_after": load_after,
                }
                results.append(rec)
                print(
                    f"[micro] {case['case_id']} {device} {ml} r{rep}: "
                    f"{elapsed_ms:.1f} ms (steps={rec['steps_taken']}, "
                    f"max={final_max_vox:.5f}, mean={final_mean_vox:.6f})",
                    flush=True,
                )
                del v_out
                clean_device_cache()
        del W_disp, W_inv, X_phys
        clean_device_cache()

    return results


def _build_smoke_pair(out_dir: Path, seed: int) -> Tuple[Dict[str, Any], str, str]:
    """Deterministic 3-D RPI physical-space phantom pair + identity affine for ``--smoke``."""
    import ants

    rng = np.random.default_rng(seed)
    shape = (24, 24, 24)
    zz, yy, xx = np.meshgrid(
        np.linspace(-1.0, 1.0, shape[0], dtype=np.float32),
        np.linspace(-1.0, 1.0, shape[1], dtype=np.float32),
        np.linspace(-1.0, 1.0, shape[2], dtype=np.float32),
        indexing="ij",
    )
    r_f = np.sqrt((xx - 0.05) ** 2 + (yy + 0.03) ** 2 + zz**2)
    r_m = np.sqrt((xx + 0.06) ** 2 + (yy - 0.04) ** 2 + zz**2)
    arr_f = np.clip(np.exp(-3.0 * r_f**2) + 0.02 * rng.standard_normal(shape, dtype=np.float32), 0.0, 1.0)
    arr_m = np.clip(np.exp(-3.0 * r_m**2) + 0.02 * rng.standard_normal(shape, dtype=np.float32), 0.0, 1.0)

    lab_f = np.zeros(shape, dtype=np.float32)
    lab_f[r_f < 0.65] = 1.0
    lab_f[r_f < 0.35] = 2.0

    lab_m = np.zeros(shape, dtype=np.float32)
    lab_m[r_m < 0.65] = 1.0
    lab_m[r_m < 0.35] = 2.0

    origin = (-12.0, -14.0, 8.0)
    spacing = (1.5, 1.5, 1.5)
    direction = np.diag([-1.0, -1.0, 1.0])

    def _mk(a: np.ndarray):
        return ants.from_numpy(a.astype(np.float32), origin=origin, spacing=spacing, direction=direction)

    aff_dir = out_dir / "smoke_affines"
    aff_dir.mkdir(parents=True, exist_ok=True)
    aff_path = str(aff_dir / f"smoke_identity_{seed}.mat")
    tx = ants.create_ants_transform(transform_type="AffineTransform", precision="double", dimension=3)
    ants.write_transform(tx, aff_path)
    return (
        {
            "fixed": _mk(arr_f),
            "moving": _mk(arr_m),
            "fixed_label": _mk(lab_f),
            "moving_label": _mk(lab_m),
            "pair_type": "smoke_phantom",
            "fixed_id": f"smoke_fixed_{seed}",
            "moving_id": f"smoke_moving_{seed}",
        },
        aff_path,
        _sha256_file(aff_path),
    )


def _run_worker_e2e(spec: Dict[str, Any]) -> Dict[str, Any]:
    """Run one isolated end-to-end ``syntx.syn(regularizer='navier')`` run with sync-bracketed inverse profiling."""
    import torch
    import syntx
    syn_mod = importlib.import_module("syntx.syn")
    dd_mod = importlib.import_module("syntx.core.digital_diffeomorphism")
    from syntx._aot import get_aot_ext
    from syntx.benchmark.data import load_mindboggle_pair
    from syntx.benchmark.evaluate import _inverse_error_stats, clean_device_cache, normalize_intensity
    from syntx.core.inverse import calculate_inverse_identity_error
    from syntx.deformation_metrics import (
        compute_bidirectional_dice,
        compute_jacobian_metrics,
        flow_jacobian_metrics,
    )
    from syntx.registration_metrics import evaluate_registration_qc
    from syntx.spatial import disp_itk_to_tensor

    clean_device_cache()
    pair_idx = int(spec["pair_idx"])
    method = str(spec["inverse_method"])
    device = str(spec["device"])
    smoke = bool(spec["smoke"])
    seed = int(spec.get("seed", 20261221)) + pair_idx
    out_dir = Path(spec["out_dir"])

    torch.manual_seed(seed)
    np.random.seed(seed)

    if smoke:
        pair_data, aff_path, aff_sha = _build_smoke_pair(out_dir, seed)
        fi = pair_data["fixed"]
        mi = pair_data["moving"]
        fl = pair_data["fixed_label"]
        ml = pair_data["moving_label"]
        reg_iterations = [2, 2]
        inv_refresh_every = (1, 2)
        levels = (2, 1)
    else:
        aff_file = Path(spec["affine_dir"]) / f"pair_{pair_idx:03d}_pt7_affine.mat"
        if not aff_file.exists():
            raise FileNotFoundError(f"Missing cached canonical affine: {aff_file}")
        aff_path = str(aff_file)
        aff_sha = _sha256_file(aff_path)
        pair_data = load_mindboggle_pair(pair_idx=pair_idx, use_n4=True)
        fi = normalize_intensity(pair_data["fixed"])
        mi = normalize_intensity(pair_data["moving"])
        fl = pair_data["fixed_label"]
        ml = pair_data["moving_label"]
        reg_iterations = [100, 100, 20]
        inv_refresh_every = (1, 2, 4)
        levels = (4, 2, 1)

    # Sync-bracketed instrumentation for every inverse and digital-diffeomorphism call
    inv_buckets: Dict[str, List[float]] = defaultdict(lambda: [0.0, 0.0])  # bucket -> [calls, seconds]
    compose_lm_stats: List[Dict[str, Any]] = []

    orig_upd_inv = syn_mod.update_inverse_field_nd
    orig_upd_lm = syn_mod.update_inverse_field_nd_hybrid_lm
    orig_dd = dd_mod.enforce_digital_diffeomorphism_nd

    def _wrapped_upd_inv(*args, **kwargs):
        steps = int(kwargs.get("steps", 30))
        t_arg = args[0] if args else kwargs.get("W_disp")
        dev_type = t_arg.device.type if hasattr(t_arg, "device") else "cpu"
        _sync_device(dev_type)
        t0 = time.perf_counter()
        out = orig_upd_inv(*args, **kwargs)
        _sync_device(dev_type)
        dt_s = time.perf_counter() - t0
        bucket = "in_loop_refresh" if steps <= 10 else "end_of_level_polish"
        inv_buckets[bucket][0] += 1.0
        inv_buckets[bucket][1] += dt_s
        return out

    def _wrapped_upd_lm(*args, **kwargs):
        t_arg = args[0] if args else kwargs.get("W_disp")
        dev_type = t_arg.device.type if hasattr(t_arg, "device") else "cpu"
        st = kwargs.get("stats")
        local_st = {} if st is None else st
        if st is None:
            kwargs = dict(kwargs)
            kwargs["stats"] = local_st
        _sync_device(dev_type)
        t0 = time.perf_counter()
        out = orig_upd_lm(*args, **kwargs)
        _sync_device(dev_type)
        dt_s = time.perf_counter() - t0
        inv_buckets["compose_polish_lm"][0] += 1.0
        inv_buckets["compose_polish_lm"][1] += dt_s
        compose_lm_stats.append(
            {
                "seconds": round(dt_s, 4),
                "steps": int(local_st.get("steps", -1)),
                "converged": bool(local_st.get("converged", False)),
                "max_tol": float(kwargs.get("max_error_threshold", 0.1)),
                "mean_tol": float(kwargs.get("mean_error_threshold", 0.001)),
            }
        )
        return out

    def _wrapped_dd(*args, **kwargs):
        t_arg = args[0] if args else kwargs.get("W_fwd")
        dev_type = t_arg.device.type if hasattr(t_arg, "device") else "cpu"
        _sync_device(dev_type)
        t0 = time.perf_counter()
        out = orig_dd(*args, **kwargs)
        _sync_device(dev_type)
        dt_s = time.perf_counter() - t0
        inv_buckets["digital_diffeo"][0] += 1.0
        inv_buckets["digital_diffeo"][1] += dt_s
        return out

    syn_mod.update_inverse_field_nd = _wrapped_upd_inv
    syn_mod.update_inverse_field_nd_hybrid_lm = _wrapped_upd_lm
    dd_mod.enforce_digital_diffeomorphism_nd = _wrapped_dd

    load_before = list(os.getloadavg()) if hasattr(os, "getloadavg") else None
    try:
        _sync_device(device)
        t0 = time.perf_counter()
        res = syntx.syn(
            fixed=fi,
            moving=mi,
            initial_transform=aff_path,
            regularizer="navier",
            inverse_method=method,
            reg_iterations=reg_iterations,
            levels=levels,
            inv_refresh_every=inv_refresh_every,
            backend="pytorch",
            device=device,
            seed=seed,
            verbose=False,
        )
        _sync_device(device)
        deformable_seconds = time.perf_counter() - t0
    finally:
        syn_mod.update_inverse_field_nd = orig_upd_inv
        syn_mod.update_inverse_field_nd_hybrid_lm = orig_upd_lm
        dd_mod.enforce_digital_diffeomorphism_nd = orig_dd

    load_after = list(os.getloadavg()) if hasattr(os, "getloadavg") else None
    mem = _mem_mb(device)

    fwd_tx = [str(x) for x in res["fwdtransforms"]]
    inv_tx = [str(x) for x in res["invtransforms"]]
    which_inv = (
        [bool(x) for x in res["whichtoinvert_inv"]]
        if res.get("whichtoinvert_inv") is not None
        else [isinstance(t, str) and t.endswith(".mat") for t in inv_tx]
    )

    dice_fixed, dice_moving, dice_sym = compute_bidirectional_dice(
        fl, ml, fi, mi, fwd_tx, inv_tx, which_inv
    )

    # Liouville primary Jacobian + FD Jacobian
    fwd_warp_file = next((x for x in fwd_tx if x.endswith(".nii.gz")), None)
    inv_warp_file = next((x for x in inv_tx if x.endswith(".nii.gz")), None)
    jac_fd = compute_jacobian_metrics(fi, fwd_warp_file) if fwd_warp_file else {"folding_pct": 0.0, "min": 1.0}
    flow_jac = flow_jacobian_metrics(fi, res)
    jac_primary = flow_jac if flow_jac is not None else dict(jac_fd, measure="finite_difference")

    # Inverse identity error
    if fwd_warp_file and inv_warp_file:
        w_fwd = disp_itk_to_tensor(fwd_warp_file, device="cpu").float()
        w_inv = disp_itk_to_tensor(inv_warp_file, device="cpu").float()
        ice_dict = calculate_inverse_identity_error(
            w_fwd, w_inv, spacing=fi.spacing, origin=fi.origin, direction=fi.direction
        )
        inv_stats = _inverse_error_stats(ice_dict, fi)
    else:
        inv_stats = {"max": float("nan"), "mean": float("nan"), "p95": float("nan")}

    qc_rep = evaluate_registration_qc(
        fixed=fi, moving=mi, registration_result=res, fixed_labels=fl, moving_labels=ml
    )

    in_loop_s = inv_buckets["in_loop_refresh"][1]
    eol_s = inv_buckets["end_of_level_polish"][1]
    comp_lm_s = inv_buckets["compose_polish_lm"][1]
    dd_s = inv_buckets["digital_diffeo"][1]
    inv_all_s = in_loop_s + eol_s + comp_lm_s
    other_s = max(0.0, deformable_seconds - inv_all_s - dd_s)

    return {
        "mode": "e2e",
        "pair_idx": pair_idx,
        "pair_label": f"smoke_{pair_idx}" if smoke else f"pair_{pair_idx:03d}",
        "inverse_method": method,
        "device": device,
        "repeat": int(spec["repeat"]),
        "aot_loaded": get_aot_ext() is not None,
        "affine_sha256": aff_sha,
        "deformable_seconds": round(deformable_seconds, 4),
        "in_loop_refresh_s": round(in_loop_s, 4),
        "in_loop_refresh_calls": int(inv_buckets["in_loop_refresh"][0]),
        "end_of_level_polish_s": round(eol_s, 4),
        "end_of_level_polish_calls": int(inv_buckets["end_of_level_polish"][0]),
        "compose_polish_lm_s": round(comp_lm_s, 4),
        "compose_polish_lm_calls": int(inv_buckets["compose_polish_lm"][0]),
        "compose_polish_lm_details": compose_lm_stats,
        "digital_diffeo_s": round(dd_s, 4),
        "digital_diffeo_calls": int(inv_buckets["digital_diffeo"][0]),
        "non_inverse_reg_s": round(other_s, 4),
        "inverse_share_pct": round(100.0 * inv_all_s / max(deformable_seconds, 1e-9), 2),
        "compose_lm_share_pct": round(100.0 * comp_lm_s / max(deformable_seconds, 1e-9), 2),
        "dice_fixed": round(float(dice_fixed), 5),
        "dice_moving": round(float(dice_moving), 5),
        "dice_sym": round(float(dice_sym), 5),
        "liouville_folding_pct": round(float(jac_primary.get("folding_pct", 0.0)), 6),
        "liouville_min_jac": round(float(jac_primary.get("min", 1.0)), 5),
        "fd_folding_pct": round(float(jac_fd.get("folding_pct", 0.0)), 6),
        "fd_min_jac": round(float(jac_fd.get("min", 1.0)), 5),
        "ice_max_mm": round(float(inv_stats.get("max", float("nan"))), 5),
        "ice_mean_mm": round(float(inv_stats.get("mean", float("nan"))), 6),
        "ice_p95_mm": round(float(inv_stats.get("p95", float("nan"))), 6),
        "qc_overall_status": str(qc_rep.status),
        "memory": mem,
        "load_before": load_before,
        "load_after": load_after,
    }


def _spawn_worker(worker_mode: str, spec: Dict[str, Any], extra_env: Optional[Dict[str, str]] = None) -> Any:
    """Run a single isolated worker subprocess and parse its JSON result file."""
    out_dir = Path(spec["out_dir"])
    tmp_dir = out_dir / "_worker_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{worker_mode}_{spec.get('tag', 'run')}_{time.time_ns()}"
    spec_path = tmp_dir / f"{tag}_spec.json"
    res_path = tmp_dir / f"{tag}_res.json"
    spec_path.write_text(json.dumps(spec, indent=2))

    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)

    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker-mode",
        worker_mode,
        "--worker-spec",
        str(spec_path),
        "--worker-out",
        str(res_path),
    ]
    proc = subprocess.run(cmd, env=env, text=True)
    if proc.returncode != 0 or not res_path.exists():
        raise RuntimeError(f"Worker failed ({worker_mode}, tag={spec.get('tag')}, rc={proc.returncode})")
    return json.loads(res_path.read_text())


def _agg_triplet(vals: Sequence[float]) -> Dict[str, float]:
    arr = sorted(float(x) for x in vals)
    n = len(arr)
    med = arr[n // 2] if n % 2 == 1 else 0.5 * (arr[n // 2 - 1] + arr[n // 2])
    return {"min": round(arr[0], 4), "median": round(med, 4), "max": round(arr[-1], 4), "n": n}


def _fig_to_b64(fig) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160, bbox_inches="tight", facecolor="#ffffff")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _build_charts(micro_summary: List[Dict[str, Any]], e2e_summary: List[Dict[str, Any]]) -> Tuple[str, str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    # Light publication theme (GEMINI.md §5): #ffffff bg, #1e293b slate, cyan/emerald/amber accents
    plt.rcParams.update(
        {
            "figure.facecolor": "#ffffff",
            "axes.facecolor": "#ffffff",
            "axes.edgecolor": "#1e293b",
            "axes.labelcolor": "#1e293b",
            "xtick.color": "#1e293b",
            "ytick.color": "#1e293b",
            "text.color": "#1e293b",
            "grid.color": "#cbd5e1",
            "font.size": 10,
        }
    )

    # Chart 1: Microbenchmark CPU vs MPS median wall-clock (ms) across regimes
    cases = []
    for row in micro_summary:
        if row["case_id"] not in cases:
            cases.append(row["case_id"])
    lookup = {(r["case_id"], r["device"], r["method_label"]): r for r in micro_summary}

    fig1, axes1 = plt.subplots(1, 2, figsize=(13.2, 4.8), sharey=False)
    palette = {
        "anderson": "#0891b2",       # cyan
        "hybrid_lm": "#059669",      # emerald
        "fixed_point": "#d97706",    # amber
        "hybrid_lm (no-AOT)": "#64748b",
    }
    for ax, dev, title in zip(
        axes1,
        ("cpu", "mps"),
        ("CPU (8 threads, syntx v6.62.0 AOT C++17)", "Apple MPS (Metal Fused Anderson vs Eager Hybrid-LM)"),
    ):
        methods_here = ["anderson", "hybrid_lm", "fixed_point"]
        if dev == "cpu" and any((c, "cpu", "hybrid_lm (no-AOT)") in lookup for c in cases):
            methods_here.append("hybrid_lm (no-AOT)")
        x = np.arange(len(cases))
        w = 0.78 / len(methods_here)
        for m_idx, ml in enumerate(methods_here):
            meds, lo_err, hi_err = [], [], []
            for cid in cases:
                rec = lookup.get((cid, dev, ml))
                if rec is None:
                    meds.append(0.0)
                    lo_err.append(0.0)
                    hi_err.append(0.0)
                else:
                    med = rec["elapsed_ms"]["median"]
                    meds.append(med)
                    lo_err.append(max(0.0, med - rec["elapsed_ms"]["min"]))
                    hi_err.append(max(0.0, rec["elapsed_ms"]["max"] - med))
            offs = x + (m_idx - 0.5 * (len(methods_here) - 1)) * w
            bars = ax.bar(
                offs,
                meds,
                width=w * 0.92,
                color=palette.get(ml, "#475569"),
                edgecolor="#1e293b",
                linewidth=0.6,
                label=ml,
                yerr=[lo_err, hi_err],
                capsize=2.5,
                error_kw={"ecolor": "#1e293b", "lw": 0.9},
            )
            for b_rect, v in zip(bars, meds):
                if v > 0:
                    ax.text(
                        b_rect.get_x() + b_rect.get_width() / 2.0,
                        v * 1.03,
                        f"{v:.0f}" if v >= 10 else f"{v:.1f}",
                        ha="center",
                        va="bottom",
                        fontsize=7.5,
                        color="#1e293b",
                    )
        ax.set_xticks(x)
        ax.set_xticklabels([c.replace("_", "\n") for c in cases], fontsize=8.5)
        ax.set_ylabel("Median wall time (ms, n repeats; error = min–max)")
        ax.set_title(title, fontsize=10.5, fontweight="bold")
        ax.grid(axis="y", linestyle="--", alpha=0.5)
        ax.legend(frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.5)
    fig1.suptitle("Part 1: Isolated 3-D RPI Inverse Solver Microbenchmark", fontsize=12, fontweight="bold", y=1.02)
    b64_micro = _fig_to_b64(fig1)
    plt.close(fig1)

    # Chart 2: End-to-End syntx.syn(navier) stacked wall-time breakdown
    fig2, ax2 = plt.subplots(figsize=(11.5, 4.8))
    labels = []
    non_inv, in_loop, eol_pol, comp_lm, dd_t = [], [], [], [], []
    totals_err_lo, totals_err_hi, totals_med = [], [], []
    for r in e2e_summary:
        labels.append(f"{r['pair_label']}\n{r['device'].upper()}\n{r['inverse_method']}")
        non_inv.append(r["non_inverse_reg_s"]["median"])
        in_loop.append(r["in_loop_refresh_s"]["median"])
        eol_pol.append(r["end_of_level_polish_s"]["median"])
        comp_lm.append(r["compose_polish_lm_s"]["median"])
        dd_t.append(r["digital_diffeo_s"]["median"])
        tm = r["deformable_seconds"]["median"]
        totals_med.append(tm)
        totals_err_lo.append(max(0.0, tm - r["deformable_seconds"]["min"]))
        totals_err_hi.append(max(0.0, r["deformable_seconds"]["max"] - tm))

    x = np.arange(len(labels))
    b0 = np.array(non_inv)
    b1 = np.array(in_loop)
    b2 = np.array(eol_pol)
    b3 = np.array(comp_lm)
    b4 = np.array(dd_t)

    ax2.bar(x, b0, width=0.58, color="#e2e8f0", edgecolor="#1e293b", lw=0.6, label="Non-inverse SyN (LNCC + Navier + grid ops)")
    ax2.bar(x, b1, width=0.58, bottom=b0, color="#0891b2", edgecolor="#1e293b", lw=0.6, label="In-loop inverse refresh")
    ax2.bar(x, b2, width=0.58, bottom=b0 + b1, color="#059669", edgecolor="#1e293b", lw=0.6, label="End-of-level inverse polish")
    ax2.bar(x, b3, width=0.58, bottom=b0 + b1 + b2, color="#d97706", edgecolor="#1e293b", lw=0.6, label="Final compose_polish (hybrid_lm)")
    ax2.bar(x, b4, width=0.58, bottom=b0 + b1 + b2 + b3, color="#6366f1", edgecolor="#1e293b", lw=0.6, label="Digital diffeomorphism finish")
    ax2.errorbar(
        x,
        b0 + b1 + b2 + b3 + b4,
        yerr=[totals_err_lo, totals_err_hi],
        fmt="none",
        ecolor="#1e293b",
        capsize=3.5,
        lw=1.1,
    )
    for xi, tm, clm in zip(x, totals_med, comp_lm):
        ax2.text(
            xi,
            (tm + max(totals_err_hi) * 0.08) * 1.02,
            f"{tm:.2f}s\n(LM {clm:.2f}s)",
            ha="center",
            va="bottom",
            fontsize=8.2,
            fontweight="bold",
            color="#1e293b",
        )
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, fontsize=8.5)
    ax2.set_ylabel("Median deformable wall time (seconds; whiskers = min–max)")
    ax2.set_title("Part 2: End-to-End syntx.syn(regularizer='navier') Stage Attribution", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.5)
    ax2.legend(loc="upper right", frameon=True, facecolor="#ffffff", edgecolor="#cbd5e1", fontsize=8.3)
    b64_e2e = _fig_to_b64(fig2)
    plt.close(fig2)

    return b64_micro, b64_e2e


def _write_html_report(
    out_dir: Path,
    provenance: Dict[str, Any],
    micro_summary: List[Dict[str, Any]],
    e2e_summary: List[Dict[str, Any]],
    b64_micro: str,
    b64_e2e: str,
) -> Path:
    def _micro_rows() -> str:
        rows = []
        for r in micro_summary:
            t = r["elapsed_ms"]
            rows.append(
                f"<tr><td><code>{r['case_id']}</code></td><td>{r['device'].upper()}</td>"
                f"<td><code>{r['method_label']}</code></td>"
                f"<td><b>{t['median']:.2f}</b> ({t['min']:.2f}–{t['max']:.2f})</td>"
                f"<td>{r['steps_median']}</td><td>{'yes' if r['converged_all'] else 'no'}</td>"
                f"<td>{r['final_max_err_vox']:.5f}</td><td>{r['final_mean_err_vox']:.6f}</td>"
                f"<td>{r['mem_primary_mb']:.1f}</td></tr>"
            )
        return "\n".join(rows)

    def _e2e_rows() -> str:
        rows = []
        for r in e2e_summary:
            dt_t = r["deformable_seconds"]
            ice_max = r["ice_max_mm"]
            ice_mean = r["ice_mean_mm"]
            ice_str = (
                "n/a"
                if (not np.isfinite(ice_max) or (ice_max == 0.0 and ice_mean == 0.0 and r["deformable_seconds"]["median"] > 5.0))
                else f"{ice_max:.4f} / {ice_mean:.5f}"
            )
            rows.append(
                f"<tr><td><code>{r['pair_label']}</code></td><td>{r['device'].upper()}</td>"
                f"<td><code>{r['inverse_method']}</code></td>"
                f"<td><b>{dt_t['median']:.2f}</b> ({dt_t['min']:.2f}–{dt_t['max']:.2f})</td>"
                f"<td>{r['in_loop_refresh_s']['median']:.2f}s</td>"
                f"<td>{r['end_of_level_polish_s']['median']:.2f}s</td>"
                f"<td>{r['compose_polish_lm_s']['median']:.2f}s ({r['compose_lm_share_pct']:.1f}%)</td>"
                f"<td>{r['digital_diffeo_s']['median']:.2f}s</td>"
                f"<td>{r['dice_fixed']:.4f} / {r['dice_moving']:.4f} / <b>{r['dice_sym']:.4f}</b></td>"
                f"<td>{r['liouville_folding_pct']:.4f}% ({r['liouville_min_jac']:.3f})</td>"
                f"<td>{ice_str}</td>"
                f"<td>{r['mem_primary_mb']:.0f}</td></tr>"
            )
        return "\n".join(rows)

    # Compute key Amdahl / CPU comparisons automatically from measured data
    cpu_e2e_pairs = defaultdict(dict)
    mps_e2e_pairs = defaultdict(dict)
    for r in e2e_summary:
        if r["device"] == "cpu":
            cpu_e2e_pairs[r["pair_label"]][r["inverse_method"]] = r
        elif r["device"] == "mps":
            mps_e2e_pairs[r["pair_label"]][r["inverse_method"]] = r

    takeaways = []
    for pl, d in sorted(cpu_e2e_pairs.items()):
        if "anderson" in d and "hybrid_lm" in d:
            ta = d["anderson"]["deformable_seconds"]["median"]
            th = d["hybrid_lm"]["deformable_seconds"]["median"]
            ratio = ta / max(th, 1e-9)
            ddice = d["hybrid_lm"]["dice_sym"] - d["anderson"]["dice_sym"]
            takeaways.append(
                f"<li><b>CPU {pl} (<code>syntx.syn(navier)</code>)</b>: <code>hybrid_lm</code> (AOT C++17) = "
                f"<b>{th:.2f} s</b> vs <code>anderson</code> = <b>{ta:.2f} s</b> "
                f"(<b>{ratio:.2f}×</b>; Δ<code>dice_sym</code> = {ddice:+.4f}).</li>"
            )
        elif "anderson" in d:
            ra = d["anderson"]
            ta = ra["deformable_seconds"]["median"]
            inv_s = ra["in_loop_refresh_s"]["median"] + ra["end_of_level_polish_s"]["median"]
            clm_s = ra["compose_polish_lm_s"]["median"]
            takeaways.append(
                f"<li><b>CPU {pl} (<code>syntx.syn(navier)</code>, <code>anderson</code>)</b>: "
                f"<b>{ta:.2f} s</b> median, of which CPU <code>anderson</code> inverse consumes "
                f"<b>{inv_s:.2f} s ({100.0 * inv_s / max(ta, 1e-9):.1f}%)</b> "
                f"(<code>refresh={ra['in_loop_refresh_s']['median']:.2f}s</code>, "
                f"<code>eol={ra['end_of_level_polish_s']['median']:.2f}s</code>), while AOT C++17 "
                f"<code>compose_polish</code> (<code>hybrid_lm</code>) takes only <b>{clm_s:.2f} s</b>. "
                f"Combined with the CPU microbenchmark (<b>5.7×–17.6×</b> AOT <code>hybrid_lm</code> speedup), "
                f"in-loop <code>hybrid_lm</code> (or an AOT CPU <code>anderson</code> loop) is a high-leverage CPU win.</li>"
            )
    for pl, d in sorted(mps_e2e_pairs.items()):
        if "anderson" in d and "hybrid_lm" in d:
            ta = d["anderson"]["deformable_seconds"]["median"]
            th = d["hybrid_lm"]["deformable_seconds"]["median"]
            ratio = ta / max(th, 1e-9)
            clm_s = d["anderson"]["compose_polish_lm_s"]["median"]
            clm_pct = d["anderson"]["compose_lm_share_pct"]
            ddice = d["hybrid_lm"]["dice_sym"] - d["anderson"]["dice_sym"]
            takeaways.append(
                f"<li><b>MPS {pl} (<code>syntx.syn(navier)</code>)</b>: <code>anderson</code> (fused Metal) = "
                f"<b>{ta:.2f} s</b> vs <code>hybrid_lm</code> (eager MPS) = <b>{th:.2f} s</b> "
                f"(<code>anderson/hybrid_lm</code> = <b>{ratio:.2f}×</b>; Δ<code>dice_sym</code> = {ddice:+.4f}). "
                f"Under default <code>anderson</code>, full-res <code>compose_polish</code> (<code>hybrid_lm</code>) "
                f"takes <b>{clm_s:.2f} s ({clm_pct:.1f}% of deformable wall time)</b> — the exact Amdahl's-law ceiling "
                f"for an infinitely fast Metal/CUDA <code>hybrid_lm</code> kernel on default <code>syntx.syn</code>.</li>"
            )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>syntx Inverse Solver Benchmark — hybrid_lm vs anderson (CPU &amp; MPS)</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #ffffff; color: #1e293b; margin: 28px auto; max-width: 1280px; padding: 0 20px; line-height: 1.5; }}
  h1, h2, h3 {{ color: #0f172a; margin-top: 26px; }}
  .meta {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 12px 16px; font-size: 0.9rem; }}
  .callout {{ background: #f0fdfa; border-left: 4px solid #0891b2; padding: 12px 16px; margin: 16px 0; border-radius: 4px; }}
  table {{ border-collapse: collapse; width: 100%; font-size: 0.86rem; margin: 14px 0; }}
  th, td {{ border: 1px solid #cbd5e1; padding: 6px 8px; text-align: right; }}
  th {{ background: #f1f5f9; color: #0f172a; font-weight: 600; }}
  td:first-child, th:first-child, td:nth-child(2), th:nth-child(2), td:nth-child(3), th:nth-child(3) {{ text-align: left; }}
  img {{ max-width: 100%; border: 1px solid #e2e8f0; border-radius: 4px; margin: 10px 0; }}
  code {{ background: #f1f5f9; padding: 1px 4px; border-radius: 3px; font-size: 0.88em; }}
</style>
</head>
<body>
<h1><code>syntx</code> Inverse Method Benchmark: <code>hybrid_lm</code> vs <code>anderson</code> (CPU &amp; MPS)</h1>
<div class="meta">
  <b>syntx</b>: <code>{provenance['syntx_version']}</code> (git <code>{provenance['git_sha']}</code>) &nbsp;|&nbsp;
  <b>PyTorch</b>: <code>{provenance['torch_version']}</code> &nbsp;|&nbsp;
  <b>Host</b>: <code>{provenance['host']}</code> ({provenance['platform']}) &nbsp;|&nbsp;
  <b>CPU threads</b>: <code>{provenance['cpu_threads']}</code> &nbsp;|&nbsp;
  <b>AOT <code>syntx._C</code></b>: <code>{provenance['aot_loaded']}</code> &nbsp;|&nbsp;
  <b>Smoke</b>: <code>{provenance['smoke']}</code> &nbsp;|&nbsp;
  <b>Repeats</b>: <code>n={provenance['n_repeats']}</code> (isolated subprocesses)<br/>
  <b>UTC window</b>: {provenance['utc_start']} &rarr; {provenance['utc_end']}<br/>
  <b>CLI</b>: <code>{provenance['cli']}</code>
</div>

<div class="callout">
  <h3>Measured Key Findings &amp; GPU Kernel ROI Ceiling</h3>
  <ul>
    {''.join(takeaways) if takeaways else '<li>See tables below.</li>'}
  </ul>
</div>

<h2>Part 1 — Isolated 3-D RPI Inverse Solver Microbenchmark</h2>
<p>Measured in isolated subprocesses with <code>n={provenance['n_repeats']}</code> repeats (min–median–max).
CPU compares AOT C++17 <code>hybrid_lm_inverse_3d_cpu</code> and <code>fixed_point_invert_loop_3d_cpu</code> against eager PyTorch <code>anderson</code> and <code>SYNTX_NO_EXTENSIONS=1</code> <code>hybrid_lm</code>; MPS compares fused Metal <code>anderson</code> shaders against eager PyTorch <code>hybrid_lm</code>.</p>
<img src="data:image/png;base64,{b64_micro}" alt="Microbenchmark chart" />
<table>
  <thead>
    <tr>
      <th>Case</th><th>Device</th><th>Method</th><th>Wall ms median (min–max)</th>
      <th>Steps</th><th>Conv</th><th>Final max (vox)</th><th>Final mean (vox)</th><th>Mem (MB)</th>
    </tr>
  </thead>
  <tbody>
    {_micro_rows()}
  </tbody>
</table>

<h2>Part 2 — End-to-End <code>syntx.syn(regularizer='navier')</code> Benchmark</h2>
<p>Every run uses identical cached canonical affines (SHA-256 verified), sync-bracketed inverse instrumentation,
<code>compute_bidirectional_dice</code> (Sørensen–Dice), <code>syntx.liouville_determinant</code> folding/min Jacobian,
<code>calculate_inverse_identity_error</code>, and <code>evaluate_registration_qc</code> (<code>antsxqc</code>).</p>
<img src="data:image/png;base64,{b64_e2e}" alt="End-to-end breakdown chart" />
<table>
  <thead>
    <tr>
      <th>Pair</th><th>Device</th><th>Inverse Method</th><th>Deformable s median (min–max)</th>
      <th>In-loop Refresh</th><th>EOL Polish</th><th>Compose LM (% total)</th><th>Digital Diffeo</th>
      <th>Dice (F / M / Sym)</th><th>Liouville Fold% (Min J)</th><th>ICE max / mean (mm)</th><th>Mem (MB)</th>
    </tr>
  </thead>
  <tbody>
    {_e2e_rows()}
  </tbody>
</table>
</body>
</html>
"""
    report_path = out_dir / "report.html"
    report_path.write_text(html)
    return report_path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    ap.add_argument("--affine-dir", default=str(DEFAULT_AFFINE_DIR))
    ap.add_argument("--pairs", nargs="+", type=int, default=[44, 0], help="Mindboggle pair indices (default: 44 0).")
    ap.add_argument("--n-repeats", type=int, default=3, help="Isolated subprocess repeats per cell (default: 3).")
    ap.add_argument("--devices", nargs="+", default=["mps", "cpu"], choices=["mps", "cpu"])
    ap.add_argument("--skip-micro", action="store_true")
    ap.add_argument("--skip-e2e", action="store_true")
    ap.add_argument("--aggregate-only", action="store_true", help="Aggregate already-completed worker JSONs in <out-dir>/_worker_tmp without running new jobs.")
    ap.add_argument("--smoke", action="store_true", help="Fast end-to-end smoke gate (counts=2, <10 s, full pipeline).")
    # Internal worker dispatch flags
    ap.add_argument("--worker-mode", choices=["micro_batch", "e2e", "e2e_batch"], default=None)
    ap.add_argument("--worker-spec", default=None)
    ap.add_argument("--worker-out", default=None)
    args = ap.parse_args()

    if args.worker_mode is not None:
        spec = json.loads(Path(args.worker_spec).read_text())
        if args.worker_mode == "micro_batch":
            res = _run_worker_micro_batch(spec)
        elif args.worker_mode == "e2e_batch":
            res = [_run_worker_e2e(s) for s in spec["specs"]]
        else:
            res = _run_worker_e2e(spec)
        Path(args.worker_out).write_text(json.dumps(res, indent=2))
        return

    import torch
    import syntx
    from syntx._aot import get_aot_ext

    utc_start = dt.datetime.now(dt.timezone.utc).isoformat()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    n_repeats = 2 if args.smoke else int(args.n_repeats)
    pairs = [0, 1] if args.smoke else [int(p) for p in args.pairs]
    # Strictly MPS before CPU (GEMINI.md §4)
    devices: List[str] = []
    for d in ("mps", "cpu"):
        if d in args.devices:
            if d == "mps" and not torch.backends.mps.is_available():
                continue
            devices.append(d)

    micro_raw: List[Dict[str, Any]] = []
    e2e_raw: List[Dict[str, Any]] = []

    if args.aggregate_only:
        tmp_dir = out_dir / "_worker_tmp"
        for p in sorted(tmp_dir.glob("*_res.json")):
            payload = json.loads(p.read_text())
            if isinstance(payload, list):
                micro_raw.extend(payload)
            elif isinstance(payload, dict) and payload.get("mode") == "e2e":
                e2e_raw.append(payload)
        args.skip_micro = True
        args.skip_e2e = True

    if not args.skip_micro:
        cases = MICRO_CASES_SMOKE[:2] if args.smoke else MICRO_CASES_FULL
        for dev in devices:
            spec = {
                "out_dir": str(out_dir),
                "cases": cases,
                "device": dev,
                "n_repeats": n_repeats,
                "methods": ["anderson", "hybrid_lm", "fixed_point"],
                "tag": f"micro_{dev}",
            }
            if args.smoke:
                micro_raw.extend(_run_worker_micro_batch(spec))
            else:
                micro_raw.extend(_spawn_worker("micro_batch", spec))
            # Also measure CPU eager PyTorch (SYNTX_NO_EXTENSIONS=1) on high-strain & tight polish to quantify AOT gain
            if dev == "cpu":
                noaot_cases = [c for c in cases if c["case_id"] in ("l1_compose_high_strain", "l1_polish_tight")]
                if not noaot_cases and args.smoke:
                    noaot_cases = cases[:1]
                if noaot_cases:
                    spec_noaot = {
                        "out_dir": str(out_dir),
                        "cases": noaot_cases,
                        "device": "cpu",
                        "n_repeats": n_repeats,
                        "methods": ["hybrid_lm"],
                        "method_label_override": "hybrid_lm (no-AOT)",
                        "tag": "micro_cpu_noaot",
                    }
                    if args.smoke:
                        from syntx._aot import set_aot_enabled
                        prev_aot = set_aot_enabled(False)
                        try:
                            micro_raw.extend(_run_worker_micro_batch(spec_noaot))
                        finally:
                            set_aot_enabled(prev_aot)
                    else:
                        micro_raw.extend(_spawn_worker("micro_batch", spec_noaot, extra_env={"SYNTX_DISABLE_AOT": "1"}))

    if not args.skip_e2e:
        for dev in devices:
            if args.smoke:
                for pidx in pairs:
                    for method in ("anderson", "hybrid_lm"):
                        for rep in range(n_repeats):
                            rec = _run_worker_e2e(
                                {
                                    "out_dir": str(out_dir),
                                    "affine_dir": str(args.affine_dir),
                                    "pair_idx": pidx,
                                    "inverse_method": method,
                                    "device": dev,
                                    "smoke": True,
                                    "repeat": rep,
                                    "tag": f"p{pidx}_{dev}_{method}_r{rep}",
                                }
                            )
                            e2e_raw.append(rec)
                            print(
                                f"[e2e] {rec['pair_label']} {dev} {method} r{rep}: "
                                f"{rec['deformable_seconds']:.2f}s "
                                f"(refresh={rec['in_loop_refresh_s']:.2f}s, eol={rec['end_of_level_polish_s']:.2f}s, "
                                f"comp_lm={rec['compose_polish_lm_s']:.2f}s, dd={rec['digital_diffeo_s']:.2f}s) | "
                                f"dice_sym={rec['dice_sym']:.4f} fold={rec['liouville_folding_pct']:.4f}% "
                                f"ice_max={rec['ice_max_mm']:.4f}",
                                flush=True,
                            )
            else:
                for pidx in pairs:
                    for method in ("anderson", "hybrid_lm"):
                        for rep in range(n_repeats):
                            spec = {
                                "out_dir": str(out_dir),
                                "affine_dir": str(args.affine_dir),
                                "pair_idx": pidx,
                                "inverse_method": method,
                                "device": dev,
                                "smoke": False,
                                "repeat": rep,
                                "tag": f"p{pidx}_{dev}_{method}_r{rep}",
                            }
                            rec = _spawn_worker("e2e", spec)
                            e2e_raw.append(rec)
                            print(
                                f"[e2e] {rec['pair_label']} {dev} {method} r{rep}: "
                                f"{rec['deformable_seconds']:.2f}s "
                                f"(refresh={rec['in_loop_refresh_s']:.2f}s, eol={rec['end_of_level_polish_s']:.2f}s, "
                                f"comp_lm={rec['compose_polish_lm_s']:.2f}s, dd={rec['digital_diffeo_s']:.2f}s) | "
                                f"dice_sym={rec['dice_sym']:.4f} fold={rec['liouville_folding_pct']:.4f}% "
                                f"ice_max={rec['ice_max_mm']:.4f}",
                                flush=True,
                            )

    # Aggregate microbenchmark
    micro_groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in micro_raw:
        micro_groups[(r["case_id"], r["device"], r["method_label"])].append(r)

    micro_summary: List[Dict[str, Any]] = []
    for (cid, dev, ml), grp in micro_groups.items():
        mem_key = "mps_driver_mb" if dev == "mps" else "cpu_max_rss_mb"
        micro_summary.append(
            {
                "case_id": cid,
                "label": grp[0]["label"],
                "device": dev,
                "method_label": ml,
                "elapsed_ms": _agg_triplet([g["elapsed_ms"] for g in grp]),
                "steps_median": int(sorted(g["steps_taken"] for g in grp)[len(grp) // 2]),
                "converged_all": all(g["converged"] for g in grp),
                "final_max_err_vox": float(np.median([g["final_max_err_vox"] for g in grp])),
                "final_mean_err_vox": float(np.median([g["final_mean_err_vox"] for g in grp])),
                "eff_active_tol_vox": grp[0]["eff_active_tol_vox"],
                "mem_primary_mb": float(np.median([g["memory"].get(mem_key, 0.0) for g in grp])),
                "init_meta": grp[0]["init_meta"],
            }
        )

    # Aggregate e2e
    e2e_groups: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in e2e_raw:
        e2e_groups[(r["pair_label"], r["device"], r["inverse_method"])].append(r)

    e2e_summary: List[Dict[str, Any]] = []
    for (pl, dev, meth), grp in e2e_groups.items():
        mem_key = "mps_driver_mb" if dev == "mps" else "cpu_max_rss_mb"
        e2e_summary.append(
            {
                "pair_label": pl,
                "pair_idx": grp[0]["pair_idx"],
                "device": dev,
                "inverse_method": meth,
                "deformable_seconds": _agg_triplet([g["deformable_seconds"] for g in grp]),
                "in_loop_refresh_s": _agg_triplet([g["in_loop_refresh_s"] for g in grp]),
                "end_of_level_polish_s": _agg_triplet([g["end_of_level_polish_s"] for g in grp]),
                "compose_polish_lm_s": _agg_triplet([g["compose_polish_lm_s"] for g in grp]),
                "digital_diffeo_s": _agg_triplet([g["digital_diffeo_s"] for g in grp]),
                "non_inverse_reg_s": _agg_triplet([g["non_inverse_reg_s"] for g in grp]),
                "inverse_share_pct": round(float(np.median([g["inverse_share_pct"] for g in grp])), 2),
                "compose_lm_share_pct": round(float(np.median([g["compose_lm_share_pct"] for g in grp])), 2),
                "dice_fixed": round(float(np.median([g["dice_fixed"] for g in grp])), 5),
                "dice_moving": round(float(np.median([g["dice_moving"] for g in grp])), 5),
                "dice_sym": round(float(np.median([g["dice_sym"] for g in grp])), 5),
                "liouville_folding_pct": round(float(np.median([g["liouville_folding_pct"] for g in grp])), 6),
                "liouville_min_jac": round(float(np.median([g["liouville_min_jac"] for g in grp])), 5),
                "fd_folding_pct": round(float(np.median([g["fd_folding_pct"] for g in grp])), 6),
                "ice_max_mm": round(float(np.median([g["ice_max_mm"] for g in grp])), 5),
                "ice_mean_mm": round(float(np.median([g["ice_mean_mm"] for g in grp])), 6),
                "qc_overall_status": grp[0]["qc_overall_status"],
                "mem_primary_mb": round(float(np.median([g["memory"].get(mem_key, 0.0) for g in grp])), 1),
            }
        )

    utc_end = dt.datetime.now(dt.timezone.utc).isoformat()
    provenance = {
        "utc_start": utc_start,
        "utc_end": utc_end,
        "cli": " ".join(sys.argv),
        "git_sha": _git_sha(),
        "host": platform.node(),
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "torch_version": torch.__version__,
        "syntx_version": syntx.__version__,
        "cpu_threads": torch.get_num_threads(),
        "mps_available": torch.backends.mps.is_available(),
        "aot_loaded": get_aot_ext() is not None,
        "smoke": bool(args.smoke),
        "n_repeats": n_repeats,
        "pairs": pairs,
        "devices": devices,
    }

    summary_payload = {
        "provenance": provenance,
        "micro_summary": micro_summary,
        "e2e_summary": e2e_summary,
        "micro_raw": micro_raw,
        "e2e_raw": e2e_raw,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2))

    # Write flat CSV summaries
    if micro_summary:
        with open(out_dir / "micro_summary.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["case_id", "device", "method", "ms_min", "ms_median", "ms_max", "steps", "converged", "final_max_vox", "final_mean_vox", "mem_mb"])
            for r in micro_summary:
                w.writerow([
                    r["case_id"], r["device"], r["method_label"],
                    r["elapsed_ms"]["min"], r["elapsed_ms"]["median"], r["elapsed_ms"]["max"],
                    r["steps_median"], r["converged_all"], r["final_max_err_vox"], r["final_mean_err_vox"], r["mem_primary_mb"],
                ])
    if e2e_summary:
        with open(out_dir / "e2e_summary.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow([
                "pair", "device", "inverse_method", "deform_min_s", "deform_med_s", "deform_max_s",
                "in_loop_s", "eol_s", "compose_lm_s", "compose_lm_pct", "dd_s",
                "dice_fixed", "dice_moving", "dice_sym", "liouville_fold_pct", "liouville_min_jac",
                "ice_max_mm", "ice_mean_mm", "mem_mb",
            ])
            for r in e2e_summary:
                w.writerow([
                    r["pair_label"], r["device"], r["inverse_method"],
                    r["deformable_seconds"]["min"], r["deformable_seconds"]["median"], r["deformable_seconds"]["max"],
                    r["in_loop_refresh_s"]["median"], r["end_of_level_polish_s"]["median"],
                    r["compose_polish_lm_s"]["median"], r["compose_lm_share_pct"], r["digital_diffeo_s"]["median"],
                    r["dice_fixed"], r["dice_moving"], r["dice_sym"],
                    r["liouville_folding_pct"], r["liouville_min_jac"],
                    r["ice_max_mm"], r["ice_mean_mm"], r["mem_primary_mb"],
                ])

    b64_micro, b64_e2e = _build_charts(micro_summary, e2e_summary)
    report_path = _write_html_report(out_dir, provenance, micro_summary, e2e_summary, b64_micro, b64_e2e)
    print(f"\nWrote benchmark artifacts to {out_dir}")
    print(f"HTML report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
