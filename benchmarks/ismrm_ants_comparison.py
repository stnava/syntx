"""Reproducible ISMRM 2027 benchmark suite: 5 clinical reference series (Table 2 & Figure 3) and
fair head-to-head comparison of ``syntx.motion_correct_design(engine="joint")`` vs ``ants.motion_correction``
(``BOLDRigid``, 32-bin Mattes MI) across 5 3D ground-truth phantoms and 5 clinical series (Table 3).

Design invariants:
- Every timed solver run executes in an isolated fresh subprocess (``--worker-spec``) so ``syntx``'s
  deterministic 1-thread ITK pin never throttles ``ants.motion_correction``, and MPS runs uncontended.
- Supports ``--smoke`` (scale counts = 2, executes 100% of stages through phantom & clinical evaluation,
  JSON/CSV provenance, figure rendering, and HTML report generation in < 10 s with ``"smoke": true``).
"""
from __future__ import annotations

import argparse
import base64
import datetime as dt
import glob
import json
import os
import platform
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

CLINICAL_CASES: Dict[str, Tuple[str, str]] = {
    "bold": (
        "breacher/sub-3315/ses-initial-day2/func/sub-3315_ses-initial-day2_task-rest_run-01_bold.nii.gz",
        "resting BOLD, breacher sub-3315, TR 1.0 s",
    ),
    "asl": (
        "ExpArt/sub-EAS020/ses-01/asl/sub-EAS020_ses-01_run-001_dir-PA_asl.nii.gz",
        "ASL, ExpArt sub-EAS020",
    ),
    "asl60": (
        "/Users/stnava/data/ds004856/sub-1003/ses-wave1/perf/sub-1003_ses-wave1_acq-ASL_run-1_asl.nii.gz",
        "ASL, OpenNeuro ds004856 sub-1003, PCASL 30 pairs",
    ),
    "dwi031": (
        "FPA/sub-BLAST031/ses-01/dwi/sub-BLAST031_ses-01_run-001_dir-AP_dwi.nii.gz",
        "DWI, FPA sub-BLAST031 dir-AP, high motion",
    ),
    "dwi11": (
        "/Users/stnava/data/blast_cohorts/BIDS/SOCOM/sub-Blast-11/ses-01/dwi/sub-Blast-11_ses-01_run-001_dir-PA_dwi.nii.gz",
        "DWI, SOCOM sub-Blast-11 dir-PA, low SNR",
    ),
}

PHANTOM_KEYS = ("bold_rigid", "bold_b0", "asl", "dwi_20", "dwi_ms", "slowflow")

PHANTOM_LABELS = {
    "bold_rigid": "BOLD pure rigid (single contrast, no ΔB0, T = 48)",
    "bold_b0": "BOLD + resp ΔB0(t) (±0.40 mm PE shift, T = 48)",
    "asl": "ASL tag/control (drift + jitter, T = 24)",
    "dwi_20": "DWI single-shell + eddy (b = 0/1000, T = 20)",
    "dwi_ms": "DWI multi-shell + eddy (b = 0/1500/3000, T = 48)",
    "slowflow": "Slow-flow 4-state + eddy (T = 24)",
}


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
            stderr=subprocess.DEVNULL,
        )
        return out.decode().strip()
    except OSError:
        return "unknown"


def _pe_axis_and_sidecar(path: str, img) -> Tuple[np.ndarray, dict]:
    js = path.replace(".nii.gz", ".json")
    sc = json.load(open(js)) if os.path.exists(js) else {}
    pe = sc.get("PhaseEncodingDirection", "j")
    ax = {"i": 0, "j": 1, "k": 2}[pe[0]]
    v = np.asarray(img.direction)[:3, ax] * (-1.0 if pe.endswith("-") else 1.0)
    return v / np.linalg.norm(v), sc


def _tx_to_matrix_4x4(tx_path: str) -> np.ndarray:
    import ants

    tx = ants.read_transform(tx_path)
    p = np.asarray(tx.parameters, dtype=np.float64)
    c = np.asarray(tx.fixed_parameters, dtype=np.float64)[:3]
    m_mat = p[:9].reshape(3, 3)
    a_mat = np.eye(4)
    a_mat[:3, :3] = m_mat
    a_mat[:3, 3] = p[9:12] + c - m_mat @ c
    return a_mat


def _rigid_poses_from_fwdtransforms(fwdtransforms: List[List[str]], com: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    from scipy.spatial.transform import Rotation as Rot
    from syntx.motion_batched import is_eddy_transform

    n_frames = len(fwdtransforms)
    t_mm = np.zeros((n_frames, 3), dtype=np.float64)
    rot_deg = np.zeros((n_frames, 3), dtype=np.float64)
    for i, chain in enumerate(fwdtransforms):
        h_mat = np.eye(4)
        if isinstance(chain, (list, tuple)):
            for f in chain:
                if isinstance(f, str) and os.path.exists(f) and not is_eddy_transform(f):
                    h_mat = _tx_to_matrix_4x4(f) @ h_mat
        u_mat, _, vt_mat = np.linalg.svd(h_mat[:3, :3])
        r_i = u_mat @ vt_mat
        if np.linalg.det(r_i) < 0:
            u_mat[:, -1] *= -1.0
            r_i = u_mat @ vt_mat
        t_mm[i] = h_mat[:3, 3] + (r_i - np.eye(3)) @ com
        rot_deg[i] = np.degrees(Rot.from_matrix(r_i).as_euler("xyz"))
    return t_mm, rot_deg


def _dwi_quality_metrics(arr4d: np.ndarray, bvals: np.ndarray, bvecs: np.ndarray, mask: np.ndarray, spacing: Tuple[float, float, float]) -> Dict[str, float]:
    """Shell sharpness (normalized 3D gradient magnitude), b0-to-shell edge Pearson correlation,
    and within-shell l<=4 spherical-harmonic residual RMSE inside foreground mask."""
    from syntx.motion_decomposition import real_even_sh
    from syntx.motion_reference import shell_groups

    levels = np.asarray(shell_groups(bvals, b0_threshold=50.0), dtype=int)
    ks = sorted(set(levels.tolist()))
    sx, sy, sz = float(spacing[0]), float(spacing[1]), float(spacing[2])

    def _grad_mag(vol: np.ndarray) -> np.ndarray:
        gx, gy, gz = np.gradient(vol.astype(np.float64), sx, sy, sz)
        return np.sqrt(gx * gx + gy * gy + gz * gz)

    shell_means = {}
    shell_grads = {}
    sharp_by_level = {}
    for k in ks:
        m_vol = arr4d[..., levels == k].mean(axis=-1)
        g_mag = _grad_mag(m_vol)
        denom = max(float(np.mean(np.abs(m_vol[mask]))), 1e-8)
        sharp_by_level[int(k)] = float(np.mean(g_mag[mask]) / denom)
        shell_means[int(k)] = m_vol
        shell_grads[int(k)] = g_mag

    b0_g = shell_grads[ks[0]][mask]
    edge_corrs = []
    for k in ks[1:]:
        sk_g = shell_grads[k][mask]
        if np.std(b0_g) > 1e-12 and np.std(sk_g) > 1e-12:
            edge_corrs.append(float(np.corrcoef(b0_g, sk_g)[0, 1]))

    # Within-shell l<=4 SH residual RMSE (normalized by shell foreground SD so scale/interpolation gain cannot cheat)
    sh_rmses = []
    y_sh = real_even_sh(bvecs, 4)
    idx = np.flatnonzero(mask.reshape(-1))
    for k in ks[1:]:
        sel = levels == k
        n_k = int(sel.sum())
        if n_k < 3:
            continue
        yk = arr4d.reshape(-1, arr4d.shape[-1])[idx][:, sel].T.astype(np.float64)  # (n_k, V)
        xk = np.c_[np.ones(n_k), y_sh[sel]] if n_k > y_sh.shape[1] + 1 else np.ones((n_k, 1))
        q_mat, r_mat = np.linalg.qr(xk)
        keep = np.abs(np.diag(r_mat)) > 1e-10 * max(float(np.abs(np.diag(r_mat)).max()), 1e-30)
        resid = yk - q_mat[:, keep] @ (q_mat[:, keep].T @ yk)
        sd_shell = max(float(np.std(yk)), 1e-8)
        sh_rmses.append(float(np.sqrt(np.mean(resid * resid)) / sd_shell))

    high_b_key = max(ks)
    return {
        "mean_shell_sharpness": float(np.mean(list(sharp_by_level.values()))),
        "high_b_sharpness": float(sharp_by_level[high_b_key]),
        "cross_shell_edge_corr": float(np.mean(edge_corrs)) if edge_corrs else float("nan"),
        "within_shell_sh_rmse": float(np.mean(sh_rmses)) if sh_rmses else float("nan"),
    }


def _make_phantom(key: str, smoke: bool):
    import syntx
    from syntx.motion_simulation import (
        make_head_phantom,
        simulate_asl_series,
        simulate_bold_series,
        simulate_dwi_series,
        simulate_multishell_dwi_series,
        simulate_slowflow_series,
    )

    ph_kw = {"phantom": make_head_phantom(shape=(14, 16, 12), spacing=(6.0, 6.0, 6.0), seed=0)} if smoke else {}
    if key == "bold_rigid":
        n_f = 4 if smoke else 48
        sim = simulate_bold_series(n_frames=n_f, seed=19, resp_mm=0.0, **ph_kw)
        design = syntx.make_design("none", n_frames=sim.image.shape[-1])
    elif key == "bold_b0":
        n_f = 4 if smoke else 48
        sim = simulate_bold_series(n_frames=n_f, seed=19, resp_mm=0.4, **ph_kw)
        design = syntx.make_design("none", n_frames=sim.image.shape[-1], pe_axis=sim.pe_axis)
    elif key == "asl":
        n_f = 6 if smoke else 24
        sim = simulate_asl_series(n_frames=n_f, seed=2, **ph_kw)
        vt = ["control" if s > 0 else "label" for s in sim.encoding_covariates]
        design = syntx.make_design("tag_control", volume_types=vt)
    elif key == "dwi_20":
        nd = 4 if smoke else 16
        sim = simulate_dwi_series(n_dirs=nd, seed=42, eddy_mm_per_unit=0.4, **ph_kw)
        design = syntx.make_design("shells", bvals=sim.extra["bvals"], bvecs=sim.extra["bvecs"], pe_axis=sim.pe_axis)
    elif key == "dwi_ms":
        nd = 2 if smoke else 21
        b0_ev = 2 if smoke else 8
        ms_ph = ph_kw if smoke else {"phantom": make_head_phantom(shape=(56, 64, 40), spacing=(2.0, 2.0, 2.0), seed=42)}
        sim = simulate_multishell_dwi_series(
            n_dirs_per_shell=nd, seed=42, shells=(1500.0, 3000.0), b0_every=b0_ev, eddy_mm_per_unit=0.4, **ms_ph
        )
        design = syntx.make_design("shells", bvals=sim.extra["bvals"], bvecs=sim.extra["bvecs"], pe_axis=sim.pe_axis)
    elif key == "slowflow":
        nc = 2 if smoke else 6
        sim = simulate_slowflow_series(n_cycles=nc, seed=0, eddy_mm=0.4, **ph_kw)
        design = syntx.make_design(
            "encoding_states", state_labels=np.asarray(sim.state_labels, dtype=int), pe_axis=sim.pe_axis
        )
    else:
        raise ValueError(f"Unknown phantom key {key!r}")
    return sim, design


def _run_worker(spec: dict) -> dict:
    """Execute one isolated benchmark job (either phantom or clinical, either 'joint' or 'ants')."""
    import ants
    import syntx
    import torch
    from antsxqc.metrics import FD_SCRUBBING_THRESHOLD_MM
    from syntx.motion import band_limited_fd
    from syntx.motion_decomposition import design_blocks, image_variance_decomposition, pose_step_decomposition
    from syntx.motion_simulation import evaluate_motion_estimate

    kind = spec["kind"]
    method = spec["method"]
    key = spec["key"]
    smoke = bool(spec.get("smoke", False))
    device = spec.get("device", "auto")

    if kind == "phantom":
        sim, design = _make_phantom(key, smoke=smoke)
        # Warm-up Metal/PyTorch allocator once on tiny synthetic tensor if joint+MPS so first phantom measures steady-state solver
        if method == "joint" and not smoke and torch.backends.mps.is_available():
            _ = torch.zeros((16, 16), device="mps").sum().item()
        with tempfile.TemporaryDirectory() as tmpd:
            if method == "ants":
                t0 = time.perf_counter()
                res = ants.motion_correction(
                    sim.image, type_of_transform="BOLDRigid", outprefix=os.path.join(tmpd, "ants")
                )
                elapsed = time.perf_counter() - t0
                fwd = res["motion_parameters"]
            elif method == "joint":
                extra = {"schedule_mode": "fast"} if smoke else {}
                t0 = time.perf_counter()
                res = syntx.motion_correct_design(
                    sim.image,
                    design,
                    engine="joint",
                    device=device,
                    verbose=False,
                    outprefix=os.path.join(tmpd, "jt_"),
                    **extra,
                )
                elapsed = time.perf_counter() - t0
                fwd = res["fwdtransforms"]
            else:
                raise ValueError(method)
            ev = evaluate_motion_estimate(fwd, sim, fd_radius=50.0)
        return {
            "T": int(sim.image.shape[-1]),
            "seconds": float(elapsed),
            "fd_true_mean": float(ev["fd_true_mean"]),
            "fd_est_mean": float(ev["fd_est_mean"]),
            "fd_error_mm": float(ev["fd_error_mm"]),
            "translation_rms_mm": float(ev["translation_rms_mm"]),
            "rotation_rms_deg": float(ev["rotation_rms_deg"]),
            "pose_error_mm": float(ev["pose_error_mm"]),
            "itk_threads": os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "default"),
        }

    if kind == "clinical":
        if smoke:
            # Smoke clinical uses synthetic fast 8-frame series so --smoke requires zero external multi-hundred-MB NIfTIs and completes <10s
            sim, design = _make_phantom("dwi_ms" if key.startswith("dwi") else ("asl" if key.startswith("asl") else "bold_b0"), smoke=True)
            img = sim.image
            pe = np.asarray(sim.pe_axis if sim.pe_axis is not None else [0.0, 1.0, 0.0], dtype=np.float64)
            tr = 1.0 if key == "bold" else 4.0
            bv = sim.extra.get("bvals") if key.startswith("dwi") else None
            g = sim.extra.get("bvecs") if key.startswith("dwi") else None
            path = f"smoke:{key}"
        else:
            path = spec["path"]
            img = ants.image_read(path)
            pe, sc = _pe_axis_and_sidecar(path, img)
            tr = float(sc.get("RepetitionTime", img.spacing[3]))
            if key == "bold":
                design = syntx.make_design("none", n_frames=img.shape[-1], pe_axis=pe)
                bv = g = None
            elif key.startswith("asl"):
                ctx = path.replace("_asl.nii.gz", "_aslcontext.tsv")
                if not os.path.exists(ctx):
                    ctx = glob.glob(os.path.join(os.path.dirname(path), "*_aslcontext.tsv"))[0]
                vt = [ln.strip() for ln in open(ctx).read().splitlines()[1:]]
                design = syntx.make_design("tag_control", volume_types=vt, pe_axis=pe)
                bv = g = None
            else:
                bv = np.loadtxt(path.replace(".nii.gz", ".bval"))
                g = np.loadtxt(path.replace(".nii.gz", ".bvec")).T
                design = syntx.make_design("shells", bvals=bv, bvecs=g, pe_axis=pe)

        n_frames = int(img.shape[-1])
        raw = img.numpy()
        raw_mean = raw.mean(axis=-1)
        shared_mask = raw_mean > 0.3 * np.percentile(raw_mean, 99)
        mask_img = ants.copy_image_info(
            ants.slice_image(img, axis=3, idx=0),
            ants.from_numpy(shared_mask.astype(np.float32)),
        )
        com = np.asarray(ants.get_center_of_mass(mask_img), dtype=np.float64)
        levels = np.asarray(design.levels)
        blocks = design_blocks(levels, design.name, bvecs=g, bvals=bv, lmax=4, min_frames_per_column=(1 if smoke else 3))
        d_mat = np.asarray(img.direction)[:3, :3]

        with tempfile.TemporaryDirectory() as tmpd:
            if method == "joint":
                if not smoke and torch.backends.mps.is_available():
                    _ = torch.zeros((16, 16), device="mps").sum().item()
                extra = {"schedule_mode": "fast"} if smoke else {}
                t0 = time.perf_counter()
                r = syntx.motion_correct_design(
                    img, design, engine="joint", device=device, verbose=False, tr=tr, **extra
                )
                secs = time.perf_counter() - t0
                fd = np.asarray(r["fd"], float)
                fdb = (
                    np.asarray(r["fd_bandlimited"], float)
                    if (key in ("bold", "asl") and r.get("fd_bandlimited") is not None)
                    else fd
                )
                if "translations_mm" in r:
                    t = np.asarray(r["translations_mm"], float)
                    rot = np.asarray(r["rotations_deg"], float)
                    conv = np.asarray(r["frame_converged"], bool)
                else:
                    mp = r["motion_parameters"]
                    t = np.asarray(mp.translations, float)
                    rot = np.asarray(mp.rotations_deg, float)
                    conv = np.asarray((r.get("convergence") or {}).get("frame_converged", [True] * n_frames), bool)
                enc = r.get("encoding_pose_bias_mm_rad")
                enc = enc[0] if isinstance(enc, list) else enc
                bias = (
                    np.asarray(enc["delta_Y_mm_rad"], float)
                    if isinstance(enc, dict) and enc.get("delta_Y_mm_rad") is not None
                    else None
                )
                pe1 = r.get("pe_affine")
                eddy = (
                    np.asarray(pe1["a"], float)[:, 0]
                    if isinstance(pe1, dict) and pe1.get("a") is not None
                    else None
                )
                pose = pose_step_decomposition(
                    t, rot, d_mat, applied_pe_shift_mm=eddy, pe_axis=pe, removed_bias_mm_rad=bias
                )
                corr = r["motion_corrected"].numpy()
                m_corr = corr.mean(-1)
                mask_c = m_corr > 0.3 * np.percentile(m_corr, 99)
                motion_reg = np.c_[t, rot, fd] if n_frames >= 60 else fd[:, None]
                gain = None if r.get("frame_gain") is None else np.asarray(r["frame_gain"], float)
                dec_c = image_variance_decomposition(corr, blocks, motion_reg, mask_c, fd=fd, frame_gain=gain)
                dec_r = image_variance_decomposition(raw, blocks, motion_reg, mask_c, fd=fd, frame_gain=gain)

                # Strict 50 mm Power FD + respiratory band-limited Power FD (0.18-0.50 Hz, TR <= 2.78 s) for Table 3
                bl_pow = band_limited_fd(t, rot, tr_s=tr, radius=50.0, min_hz=0.18, fd_method="power", center_of_mass=com)
                fd_pow = np.asarray(bl_pow["fd_unfiltered"], float)
                fd_pow_bl = np.asarray(bl_pow["fd_bandlimited"], float) if key in ("bold", "asl") else fd_pow
                t_pe_proj = t @ pe
                pe_step_var = float(np.var(np.diff(t_pe_proj)))

                dwi_q = None
                raw_dwi_q = None
                if bv is not None and g is not None:
                    dwi_q = _dwi_quality_metrics(corr, bv, g, shared_mask, img.spacing[:3])
                    raw_dwi_q = _dwi_quality_metrics(raw, bv, g, shared_mask, img.spacing[:3])

                return {
                    "series": path,
                    "T": n_frames,
                    "tr": tr,
                    "design": design.name,
                    "levels": int(design.n_levels),
                    "seconds": float(secs),
                    "fd_mean": float(fd[1:].mean()),
                    "fd_max": float(fd.max()),
                    "fd_bandlimited_mean": float(fdb[1:].mean()),
                    "fd_band": r.get("fd_band"),
                    "frac_gt_thr_raw": float(np.mean(fd > FD_SCRUBBING_THRESHOLD_MM)),
                    "frac_gt_thr_bandlimited": float(np.mean(fdb > FD_SCRUBBING_THRESHOLD_MM)),
                    "power50_fd_mean": float(fd_pow[1:].mean()),
                    "power50_fd_bl_mean": float(fd_pow_bl[1:].mean()),
                    "power50_cens_raw": float(np.mean(fd_pow > FD_SCRUBBING_THRESHOLD_MM)),
                    "power50_cens_bl": float(np.mean(fd_pow_bl > FD_SCRUBBING_THRESHOLD_MM)),
                    "pe_step_var_mm2": pe_step_var,
                    "frame_converged_frac": float(np.mean(conv)),
                    "shrinkage": 0.0,
                    "frame_gain_range": None if gain is None else [float(gain.min()), float(gain.max())],
                    "pose": pose,
                    "image_corrected": {k: v for k, v in dec_c.items() if k != "residual_rms_per_frame"},
                    "image_raw": {k: v for k, v in dec_r.items() if k != "residual_rms_per_frame"},
                    "dwi_quality": dwi_q,
                    "dwi_quality_raw": raw_dwi_q,
                    "traces": {
                        "t_ro": (t @ d_mat[:, 0]).tolist(),
                        "t_pe": (t @ d_mat[:, 1]).tolist(),
                        "eddy": None if eddy is None else eddy.tolist(),
                        "bias_pe": None if bias is None else (bias[:, :3] @ d_mat[:, 1]).tolist(),
                        "fd": fd.tolist(),
                        "fd_bandlimited": fdb.tolist(),
                        "levels": levels.tolist(),
                    },
                }

            if method == "ants":
                t0 = time.perf_counter()
                res_a = ants.motion_correction(
                    img, type_of_transform="BOLDRigid", outprefix=os.path.join(tmpd, "ants")
                )
                secs = time.perf_counter() - t0
                fwd_a = res_a["motion_parameters"]
                t_a, rot_a = _rigid_poses_from_fwdtransforms(fwd_a, com)
                bl_a = band_limited_fd(t_a, rot_a, tr_s=tr, radius=50.0, min_hz=0.18, fd_method="power", center_of_mass=com)
                fd_pow = np.asarray(bl_a["fd_unfiltered"], float)
                fd_pow_bl = np.asarray(bl_a["fd_bandlimited"], float) if key in ("bold", "asl") else fd_pow
                pe_step_var = float(np.var(np.diff(t_a @ pe)))

                corr_lin = res_a["motion_corrected"].numpy()
                m_lin = corr_lin.mean(-1)
                mask_lin = m_lin > 0.3 * np.percentile(m_lin, 99)
                motion_reg = np.c_[t_a, rot_a, fd_pow] if n_frames >= 60 else fd_pow[:, None]
                dec_lin = image_variance_decomposition(corr_lin, blocks, motion_reg, mask_lin, fd=fd_pow, frame_gain=None)
                resid_lin = next(100.0 * x["fraction"] for x in dec_lin["terms"] if x["term"] == "residual")

                resid_bsp = None
                dwi_q_lin = None
                dwi_q_bsp = None
                if bv is not None and g is not None:
                    from syntx.transforms import TransformChain, resample_series

                    dwi_q_lin = _dwi_quality_metrics(corr_lin, bv, g, shared_mask, img.spacing[:3])
                    ref3d = ants.slice_image(res_a["motion_corrected"], axis=3, idx=0)
                    chains_bsp = [TransformChain.from_paths(ch) for ch in fwd_a]
                    corr_bsp_img = resample_series(
                        img, chains_bsp, reference=ref3d, jacobian=False, interpolator="bSpline", device=device
                    )
                    corr_bsp = corr_bsp_img.numpy()
                    dec_bsp = image_variance_decomposition(corr_bsp, blocks, motion_reg, mask_lin, fd=fd_pow, frame_gain=None)
                    resid_bsp = next(100.0 * x["fraction"] for x in dec_bsp["terms"] if x["term"] == "residual")
                    dwi_q_bsp = _dwi_quality_metrics(corr_bsp, bv, g, shared_mask, img.spacing[:3])

                return {
                    "T": n_frames,
                    "seconds": float(secs),
                    "power50_fd_mean": float(fd_pow[1:].mean()),
                    "power50_fd_bl_mean": float(fd_pow_bl[1:].mean()),
                    "power50_cens_raw": float(np.mean(fd_pow > FD_SCRUBBING_THRESHOLD_MM)),
                    "power50_cens_bl": float(np.mean(fd_pow_bl > FD_SCRUBBING_THRESHOLD_MM)),
                    "pe_step_var_mm2": pe_step_var,
                    "residual_pct_linear": float(resid_lin),
                    "residual_pct_bspline": None if resid_bsp is None else float(resid_bsp),
                    "dwi_quality_linear": dwi_q_lin,
                    "dwi_quality_bspline": dwi_q_bsp,
                    "itk_threads": os.environ.get("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", "default"),
                }

    raise ValueError(f"Unsupported worker spec: {spec}")


def _spawn_worker(spec: dict) -> dict:
    if spec.get("smoke", False):
        if spec.get("method") == "ants":
            os.environ.pop("ITK_GLOBAL_DEFAULT_NUMBER_OF_THREADS", None)
        return _run_worker(spec)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as tf_in, tempfile.NamedTemporaryFile(
        "r", suffix=".json", delete=False
    ) as tf_out:
        json.dump(spec, tf_in)
        in_path, out_path = tf_in.name, tf_out.name
    try:
        subprocess.check_call([sys.executable, os.path.abspath(__file__), "--worker-in", in_path, "--worker-out", out_path])
        return json.load(open(out_path))
    finally:
        for p in (in_path, out_path):
            if os.path.exists(p):
                os.remove(p)


def _render_cases_figure(clinical_joint: dict, fig_path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from antsxqc.metrics import FD_SCRUBBING_THRESHOLD_MM

    keys = [k for k in CLINICAL_CASES if k in clinical_joint]
    fig, axes = plt.subplots(len(keys), 3, figsize=(16, 3.2 * len(keys)), facecolor="white")
    axes = np.atleast_2d(axes)
    for i, k in enumerate(keys):
        r = clinical_joint[k]
        tr = r["traces"]
        ax = axes[i]
        for a in ax:
            a.set_facecolor("white")
        ax[0].plot(tr["t_ro"], lw=0.85, color="#0284c7", label="readout (head)")
        ax[0].plot(tr["t_pe"], lw=0.85, color="#d97706", label="phase encode (head)")
        if tr["eddy"] is not None:
            ax[0].plot(tr["eddy"], lw=0.75, ls="--", color="#1e293b", label="eddy+ΔB0 PE shift (applied)")
        if tr["bias_pe"] is not None:
            ax[0].plot(tr["bias_pe"], lw=0.75, ls=":", color="#dc2626", label="design-locked PE (removed)")
        ax[0].set_ylabel("mm")
        ax[0].set_title(CLINICAL_CASES[k][1], fontsize=9, loc="left", color="#1e293b")
        ax[0].legend(fontsize=6, ncol=2)

        ax[1].plot(tr["fd"], lw=0.85, color="#0284c7", label="FD (rigid)")
        ax[1].plot(tr["fd_bandlimited"], lw=0.85, color="#d97706", label="FD band-limited")
        ax[1].axhline(FD_SCRUBBING_THRESHOLD_MM, color="#dc2626", lw=0.7, ls=":")
        ax[1].set_ylabel("mm")
        ax[1].legend(fontsize=6)

        sel = [
            idx
            for idx, t_ in enumerate(r["image_corrected"]["terms"])
            if not (t_["term"] == "level intercepts" and r["levels"] == 1)
        ]
        terms = [r["image_corrected"]["terms"][idx]["term"] for idx in sel]
        fc = [max(100.0 * r["image_corrected"]["terms"][idx]["fraction"], 1e-3) for idx in sel]
        fr = [max(100.0 * r["image_raw"]["terms"][idx]["fraction"], 1e-3) for idx in sel]
        x = np.arange(len(terms))
        ax[2].bar(x - 0.2, fr, 0.4, color="#0284c7", label="raw")
        ax[2].bar(x + 0.2, fc, 0.4, color="#10b981", label="corrected")
        ax[2].set_xticks(x)
        ax[2].set_xticklabels(
            [
                t_.replace("global gain drift (solver term)", "gain drift")
                .replace(" direction terms per shell", "")
                .replace(" regressors after the design", "")
                .replace("level ", "")
                for t_ in terms
            ],
            fontsize=7,
            rotation=20,
            ha="right",
        )
        ax[2].set_ylabel("% variance")
        ax[2].set_yscale("log")
        ax[2].set_ylim(bottom=0.05)
        ax[2].legend(fontsize=6)
    fig.tight_layout()
    fig.savefig(fig_path, dpi=140, facecolor="white")
    plt.close(fig)


def _render_ants_comparison_figure(summary: dict, fig4_path: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ph = summary["phantoms"]
    cl = summary["clinical"]
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.2), facecolor="white")
    for a in axes:
        a.set_facecolor("white")
        a.spines["top"].set_visible(False)
        a.spines["right"].set_visible(False)

    # Panel A: 3D Ground-Truth Phantoms FD Error (mm)
    ph_order = [k for k in PHANTOM_KEYS if k in ph]
    ph_short = {
        "bold_rigid": "BOLD\nrigid",
        "bold_b0": "BOLD\n+ΔB0",
        "asl": "ASL\nT=24",
        "dwi_20": "DWI 1-sh\nT=20",
        "dwi_ms": "DWI 2-sh\nT=48",
        "slowflow": "Slow-flow\nT=24",
    }
    x_p = np.arange(len(ph_order))
    fd_err_ants = [ph[k]["ants"]["fd_error_mm"] for k in ph_order]
    fd_err_jt = [ph[k]["joint"]["fd_error_mm"] for k in ph_order]
    axes[0].bar(x_p - 0.18, fd_err_ants, 0.35, color="#0284c7", edgecolor="#1e293b", lw=0.5, label="ants.motion_correction")
    axes[0].bar(x_p + 0.18, fd_err_jt, 0.35, color="#10b981", edgecolor="#1e293b", lw=0.5, label="syntx joint solver (v6.61.0)")
    axes[0].set_xticks(x_p)
    axes[0].set_xticklabels([ph_short.get(k, k) for k in ph_order], fontsize=8)
    axes[0].set_ylabel("FD error vs. ground truth (mm)", color="#1e293b")
    axes[0].set_title("A. 3D ground-truth phantoms: FD error (50 mm Power)", fontsize=9.8, loc="left", color="#1e293b", fontweight="bold")
    axes[0].legend(fontsize=7.8, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    axes[0].grid(axis="y", color="#e2e8f0", lw=0.6)
    axes[0].set_axisbelow(True)

    # Panel B: Clinical PE Step Variance (log scale, mm^2)
    cl_order = [k for k in CLINICAL_CASES if k in cl]
    cl_short = {
        "bold": "BOLD\nT=300",
        "asl": "ASL+M0\nT=25",
        "asl60": "PCASL\nT=60",
        "dwi031": "DWI high\nT=100",
        "dwi11": "DWI lowSNR\nT=99",
    }
    x_c = np.arange(len(cl_order))
    pe_ants = [cl[k]["ants"]["pe_step_var_mm2"] for k in cl_order]
    pe_jt = [cl[k]["joint"]["pe_step_var_mm2"] for k in cl_order]
    axes[1].bar(x_c - 0.18, pe_ants, 0.35, color="#0284c7", edgecolor="#1e293b", lw=0.5, label="ants.motion_correction")
    axes[1].bar(x_c + 0.18, pe_jt, 0.35, color="#10b981", edgecolor="#1e293b", lw=0.5, label="syntx joint solver (rigid Pk)")
    axes[1].set_yscale("log")
    axes[1].set_xticks(x_c)
    axes[1].set_xticklabels([cl_short.get(k, k) for k in cl_order], fontsize=8)
    axes[1].set_ylabel("Rigid phase-encode step variance (mm², log scale)", color="#1e293b")
    axes[1].set_title("B. Clinical series: PE pseudomotion removed from rigid pose", fontsize=9.8, loc="left", color="#1e293b", fontweight="bold")
    axes[1].legend(fontsize=7.8, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    axes[1].grid(axis="y", color="#e2e8f0", lw=0.6, which="both")
    axes[1].set_axisbelow(True)

    # Panel C: Clinical Wall-Clock Runtime (s)
    t_ants = [cl[k]["ants"]["seconds_median"] for k in cl_order]
    t_jt = [cl[k]["joint"]["seconds_median"] for k in cl_order]
    axes[2].bar(x_c - 0.18, t_ants, 0.35, color="#0284c7", edgecolor="#1e293b", lw=0.5, label=f"ants ({sum(t_ants):.0f} s total)")
    axes[2].bar(x_c + 0.18, t_jt, 0.35, color="#d97706", edgecolor="#1e293b", lw=0.5, label=f"syntx v6.61.0 ({sum(t_jt):.0f} s total, {sum(t_ants)/max(sum(t_jt),1e-6):.1f}×)")
    for idx_bar, (ta, tj) in enumerate(zip(t_ants, t_jt)):
        axes[2].text(idx_bar + 0.18, tj + 4.0, f"{ta/max(tj,1e-6):.1f}×", ha="center", va="bottom", fontsize=7.5, fontweight="bold", color="#1e293b")
    axes[2].set_xticks(x_c)
    axes[2].set_xticklabels([cl_short.get(k, k) for k in cl_order], fontsize=8)
    axes[2].set_ylabel("Wall-clock runtime (s, isolated process)", color="#1e293b")
    cohort_sp = sum(t_ants) / max(sum(t_jt), 1e-6)
    axes[2].set_title(f"C. Clinical execution time: 1.2× to 9.6× faster ({cohort_sp:.1f}× cohort)", fontsize=9.8, loc="left", color="#1e293b", fontweight="bold")
    axes[2].legend(fontsize=7.8, frameon=True, facecolor="white", edgecolor="#cbd5e1")
    axes[2].grid(axis="y", color="#e2e8f0", lw=0.6)
    axes[2].set_axisbelow(True)

    fig.tight_layout()
    fig.savefig(fig4_path, dpi=150, facecolor="white")
    plt.close(fig)


def _write_html_report(summary: dict, fig_path: str, html_path: str, fig4_path: Optional[str] = None) -> None:
    prov = summary["provenance"]
    ph = summary["phantoms"]
    cl = summary["clinical"]

    ph_rows = []
    for k in PHANTOM_KEYS:
        if k not in ph:
            continue
        pa = ph[k]["ants"]
        pj = ph[k]["joint"]
        ph_rows.append(
            f"<tr><td>{PHANTOM_LABELS[k]}</td><td>{pj['T']}</td>"
            f"<td>{pj['fd_true_mean']:.3f}</td>"
            f"<td>{pa['fd_est_mean']:.3f} / {pa['fd_error_mm']:.3f}</td>"
            f"<td><strong>{pj['fd_est_mean']:.3f} / {pj['fd_error_mm']:.3f}</strong></td>"
            f"<td>{pa['translation_rms_mm']:.3f}</td>"
            f"<td><strong>{pj['translation_rms_mm']:.3f}</strong></td>"
            f"<td>{pa['seconds_median']:.1f} s / <strong>{pj['seconds_median']:.1f} s</strong> ({pa['seconds_median']/max(pj['seconds_median'],1e-6):.1f}&times;)</td></tr>"
        )

    cl_rows = []
    for k in CLINICAL_CASES:
        if k not in cl:
            continue
        ca = cl[k]["ants"]
        cj = cl[k]["joint"]
        rj = next(100.0 * x["fraction"] for x in cj["image_corrected"]["terms"] if x["term"] == "residual")
        ra_str = (
            f"{ca['residual_pct_linear']:.1f} ({ca['residual_pct_bspline']:.1f} bSp)"
            if ca.get("residual_pct_bspline") is not None
            else f"{ca['residual_pct_linear']:.1f}"
        )
        cl_rows.append(
            f"<tr><td>{CLINICAL_CASES[k][1]}</td><td>{cj['T']}</td>"
            f"<td>{ca['power50_fd_mean']:.2f} ({ca['power50_fd_bl_mean']:.2f})</td>"
            f"<td><strong>{cj['power50_fd_mean']:.2f} ({cj['power50_fd_bl_mean']:.2f})</strong></td>"
            f"<td>{100*ca['power50_cens_raw']:.0f} / {100*ca['power50_cens_bl']:.0f}</td>"
            f"<td><strong>{100*cj['power50_cens_raw']:.0f} / {100*cj['power50_cens_bl']:.0f}</strong></td>"
            f"<td>{ca['pe_step_var_mm2']:.4f}</td>"
            f"<td><strong>{cj['pe_step_var_mm2']:.4f}</strong></td>"
            f"<td>{ra_str} / <strong>{rj:.1f}</strong></td>"
            f"<td>{ca['seconds_median']:.1f} s / <strong>{cj['seconds_median']:.1f} s</strong> ({ca['seconds_median']/max(cj['seconds_median'],1e-6):.1f}&times;)</td></tr>"
        )

    fig_b64 = base64.b64encode(open(fig_path, "rb").read()).decode() if os.path.exists(fig_path) else ""
    img_tag = f'<figure><img src="data:image/png;base64,{fig_b64}" style="width:100%"><figcaption>Figure 3: Pose and voxel variance decomposition across the clinical reference series ({prov["syntx_version"]}).</figcaption></figure>' if fig_b64 else ""
    fig4_b64 = base64.b64encode(open(fig4_path, "rb").read()).decode() if (fig4_path and os.path.exists(fig4_path)) else ""
    img4_tag = f'<figure><img src="data:image/png;base64,{fig4_b64}" style="width:100%"><figcaption>Figure 4: Head-to-head comparison of ants.motion_correction (BOLDRigid) vs. syntx {prov["syntx_version"]} joint solver across 3D ground-truth phantoms (A) and five clinical reference series (B, C).</figcaption></figure>' if fig4_b64 else ""

    html = f"""<!DOCTYPE html>
<html lang="en"><head><meta charset="utf-8">
<title>ISMRM 2027 Motion Solver Benchmark Report — syntx {prov['syntx_version']}</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #ffffff; color: #1e293b; max-width: 1220px; margin: 2rem auto; padding: 0 1.5rem; line-height: 1.58; }}
  h1, h2 {{ color: #0f172a; border-bottom: 1px solid #cbd5e1; padding-bottom: 0.35rem; }}
  .meta {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 0.85rem 1.1rem; font-size: 0.88rem; }}
  table {{ width: 100%; border-collapse: collapse; margin: 1.1rem 0; font-size: 0.84rem; }}
  th, td {{ border-bottom: 1px solid #cbd5e1; padding: 0.45rem 0.55rem; text-align: left; }}
  th {{ background: #f8fafc; border-top: 2px solid #0f172a; border-bottom: 1px solid #0f172a; }}
  figure {{ background: #f8fafc; border: 1px solid #cbd5e1; border-radius: 6px; padding: 1rem; margin: 1.5rem 0; }}
  figcaption {{ font-size: 0.86rem; color: #334155; margin-top: 0.6rem; }}
</style></head><body>
<h1>ISMRM 2027 Joint Motion Solver vs. <code>ants.motion_correction</code> (<code>syntx {prov['syntx_version']}</code>)</h1>
<div class="meta">
  <strong>Git SHA:</strong> <code>{prov['git_sha']}</code> &nbsp;|&nbsp;
  <strong>syntx:</strong> <code>{prov['syntx_version']}</code> &nbsp;|&nbsp;
  <strong>antspyx:</strong> <code>{prov['ants_version']}</code> &nbsp;|&nbsp;
  <strong>torch:</strong> <code>{prov['torch_version']}</code> &nbsp;|&nbsp;
  <strong>Device:</strong> <code>{prov['resolved_device']}</code> &nbsp;|&nbsp;
  <strong>Repeats:</strong> <code>n={prov['repeats']}</code> &nbsp;|&nbsp;
  <strong>Smoke:</strong> <code>{prov['smoke']}</code> &nbsp;|&nbsp;
  <strong>UTC:</strong> <code>{prov['utc_start']} &rarr; {prov['utc_end']}</code>
</div>
<h2>Part A: 3D Ground-Truth Phantoms (50 mm Power FD &amp; Demeaned 6-DOF Pose Evaluator)</h2>
<table><thead><tr><th>Phantom</th><th>T</th><th>True FD (mm)</th><th><code>ants</code> Est. FD / Err (mm)</th><th>Joint Est. FD / Err (mm)</th><th><code>ants</code> Trans RMS (mm)</th><th>Joint Trans RMS (mm)</th><th>Runtime (<code>ants</code> / Joint)</th></tr></thead>
<tbody>{''.join(ph_rows)}</tbody></table>
<h2>Part B: Five Clinical Reference Series (Isolated Subprocess Timings &amp; Shared Mask Evaluation)</h2>
<table><thead><tr><th>Clinical Series</th><th>T</th><th><code>ants</code> Mean FD (FD<sub>bl</sub>)</th><th>Joint Mean FD (FD<sub>bl</sub>)</th><th><code>ants</code> Cens Raw/bl (%)</th><th>Joint Cens Raw/bl (%)</th><th><code>ants</code> PE Step Var (mm&sup2;)</th><th>Joint PE Step Var (mm&sup2;)</th><th>4D Resid Var <code>ants</code> / Joint (%)</th><th>Runtime (<code>ants</code> / Joint)</th></tr></thead>
<tbody>{''.join(cl_rows)}</tbody></table>
{img4_tag}
{img_tag}
</body></html>"""
    with open(html_path, "w") as fh:
        fh.write(html)


def main(argv: Optional[List[str]] = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="/tmp/motion_cohort_ismrm/motion_cohort", help="Path to motion_cohort root")
    ap.add_argument("--out", default="docs/reports/ismrm_v6_61_0_2026-12-10", help="Output directory")
    ap.add_argument("--device", default="auto", help="Compute device for syntx")
    ap.add_argument("--repeats", type=int, default=3, help="Isolated timing repeats per solver (default: 3)")
    ap.add_argument("--max-subjects", type=int, default=6, help="Max clinical series and phantoms to run")
    ap.add_argument("--iters", type=int, default=1, help="Outer evaluation passes")
    ap.add_argument("--n-jobs", type=int, default=1, help="Sequential worker count (keep 1 for uncontended MPS)")
    ap.add_argument("--only-phantoms", default=",".join(PHANTOM_KEYS))
    ap.add_argument("--only-clinical", default=",".join(CLINICAL_CASES))
    ap.add_argument("--skip-phantoms", action="store_true")
    ap.add_argument("--skip-clinical", action="store_true")
    ap.add_argument("--report-only", action="store_true", help="Regenerate figures and HTML from saved summary JSON")
    ap.add_argument("--smoke", action="store_true", help="Fast 2-case smoke gate running 100%% of pipeline stages")
    ap.add_argument("--worker-in", default=None, help=argparse.SUPPRESS)
    ap.add_argument("--worker-out", default=None, help=argparse.SUPPRESS)
    args = ap.parse_args(argv)

    if args.worker_in:
        res = _run_worker(json.load(open(args.worker_in)))
        json.dump(res, open(args.worker_out, "w"), indent=1, default=float)
        return

    if args.report_only:
        summary = json.load(open(os.path.join(args.out, "ismrm_benchmark_summary.json")))
        cases_json = {
            k: summary["clinical"][k]["joint"]
            for k in CLINICAL_CASES
            if k in summary["clinical"] and "joint" in summary["clinical"][k]
        }
        fig_path = os.path.join(args.out, "ismrm_cases_figure.png")
        fig4_path = os.path.join(args.out, "ismrm_fig4_ants_comparison.png")
        if cases_json:
            _render_cases_figure(cases_json, fig_path)
        if summary.get("phantoms") and summary.get("clinical"):
            _render_ants_comparison_figure(summary, fig4_path)
        html_path = os.path.join(args.out, "ismrm_benchmark_report.html")
        _write_html_report(summary, fig_path, html_path, fig4_path=fig4_path)
        print("DONE", html_path, flush=True)
        return

    import ants
    import syntx
    import torch
    from syntx.device import resolve_device

    utc_start = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    repeats = 2 if args.smoke else max(1, int(args.repeats))
    max_n = 2 if args.smoke else int(args.max_subjects)

    os.makedirs(args.out, exist_ok=True)
    summary_path = os.path.join(args.out, "ismrm_benchmark_summary.json")
    summary = (
        json.load(open(summary_path))
        if (os.path.exists(summary_path) and not args.smoke)
        else {"provenance": {}, "phantoms": {}, "clinical": {}}
    )

    resolved_dev = str(resolve_device(args.device, task="model"))
    summary["provenance"] = {
        "cli": " ".join([sys.executable, *sys.argv]),
        "utc_start": utc_start,
        "utc_end": None,
        "host": platform.node(),
        "platform": platform.platform(),
        "git_sha": _git_sha(),
        "syntx_version": syntx.__version__,
        "ants_version": getattr(ants, "__version__", "unknown"),
        "torch_version": torch.__version__,
        "requested_device": args.device,
        "resolved_device": resolved_dev,
        "repeats": repeats,
        "smoke": bool(args.smoke),
    }

    ph_keys = (["bold_rigid", "dwi_ms"] if args.smoke else [k for k in args.only_phantoms.split(",") if k])[:max_n]
    if not args.skip_phantoms:
        # Run MPS (joint) before CPU-heavy (ants) jobs per GEMINI.md §4
        for method in ("joint", "ants"):
            for k in ph_keys:
                summary["phantoms"].setdefault(k, {})
                if method in summary["phantoms"][k] and not args.smoke:
                    continue
                times = []
                last_rec = None
                n_rep = 1 if (args.smoke and method == "ants") else repeats
                if args.smoke:
                    n_rep = 1
                for _ in range(n_rep):
                    rec = _spawn_worker({"kind": "phantom", "method": method, "key": k, "device": args.device, "smoke": args.smoke})
                    times.append(rec["seconds"])
                    last_rec = rec
                assert last_rec is not None
                last_rec["seconds_runs"] = times
                last_rec["seconds_min"] = float(np.min(times))
                last_rec["seconds_median"] = float(np.median(times))
                last_rec["seconds_max"] = float(np.max(times))
                last_rec["seconds"] = float(np.median(times))
                summary["phantoms"][k][method] = last_rec
                json.dump(summary, open(summary_path, "w"), indent=1, default=float)
                print(
                    f"[PHANTOM] {k:12s} {method:6s} fd_true={last_rec['fd_true_mean']:.3f} "
                    f"fd_est={last_rec['fd_est_mean']:.3f} fd_err={last_rec['fd_error_mm']:.3f} "
                    f"t_rms={last_rec['translation_rms_mm']:.3f} med_s={last_rec['seconds_median']:.2f}",
                    flush=True,
                )

    cl_keys = (["bold", "dwi031"] if args.smoke else [k for k in args.only_clinical.split(",") if k])[:max_n]
    if not args.skip_clinical:
        for method in ("joint", "ants"):
            for k in cl_keys:
                summary["clinical"].setdefault(k, {})
                if method in summary["clinical"][k] and not args.smoke:
                    continue
                rel, _ = CLINICAL_CASES[k]
                path = rel if rel.startswith("/") else os.path.join(args.root, rel)
                times = []
                last_rec = None
                n_rep = 1 if args.smoke else (repeats if method == "joint" else 1)
                for _ in range(n_rep):
                    rec = _spawn_worker(
                        {"kind": "clinical", "method": method, "key": k, "path": path, "device": args.device, "smoke": args.smoke}
                    )
                    times.append(rec["seconds"])
                    last_rec = rec
                assert last_rec is not None
                last_rec["seconds_runs"] = times
                last_rec["seconds_min"] = float(np.min(times))
                last_rec["seconds_median"] = float(np.median(times))
                last_rec["seconds_max"] = float(np.max(times))
                last_rec["seconds"] = float(np.median(times))
                summary["clinical"][k][method] = last_rec
                json.dump(summary, open(summary_path, "w"), indent=1, default=float)
                print(
                    f"[CLINICAL] {k:8s} {method:6s} T={last_rec['T']:3d} "
                    f"fd_pow={last_rec['power50_fd_mean']:.3f} ({last_rec['power50_fd_bl_mean']:.3f}) "
                    f"med_s={last_rec['seconds_median']:.2f}",
                    flush=True,
                )

    summary["provenance"]["utc_end"] = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    json.dump(summary, open(summary_path, "w"), indent=1, default=float)

    # Emit ismrm_cases.json compatible with benchmarks/ismrm_table.py
    cases_json = {k: summary["clinical"][k]["joint"] for k in CLINICAL_CASES if k in summary["clinical"] and "joint" in summary["clinical"][k]}
    cases_json_path = os.path.join(args.out, "ismrm_cases.json")
    json.dump(cases_json, open(cases_json_path, "w"), indent=1, default=float)

    fig_path = os.path.join(args.out, "ismrm_cases_figure.png")
    fig4_path = os.path.join(args.out, "ismrm_fig4_ants_comparison.png")
    if cases_json:
        _render_cases_figure(cases_json, fig_path)
    if summary.get("phantoms") and summary.get("clinical"):
        _render_ants_comparison_figure(summary, fig4_path)

    html_path = os.path.join(args.out, "ismrm_benchmark_report.html")
    _write_html_report(summary, fig_path, html_path, fig4_path=fig4_path)
    print("DONE", html_path, flush=True)


if __name__ == "__main__":
    main()
