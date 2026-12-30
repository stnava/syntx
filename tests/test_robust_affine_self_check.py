"""Targeted CPU tests for the multi-level Step 4b self-check gate in syntx.robust_affine."""
from __future__ import annotations

import importlib

import ants
import numpy as np
import pytest
import torch

import syntx
from syntx import RobustAffineSolverError
from tests.conftest import get_cached_procedural_brain_array

RA = importlib.import_module("syntx.robust_affine")
KERNELS = importlib.import_module("syntx.core.kernels")
MI_MOD = importlib.import_module("syntx.core.losses.mutual_information")


def _brain_phantom() -> ants.ANTsImage:
    """96x104x88 @ 1 mm phantom; under preset='default' its pyramid includes L8 (coarse) and L4 (finer)."""
    arr = get_cached_procedural_brain_array((96, 104, 88), seed=1234, sigma=1.0)
    return ants.from_numpy(arr, origin=(-48.0, -52.0, -44.0), spacing=(1.0, 1.0, 1.0))


def _scaled_shifted_pair() -> tuple[ants.ANTsImage, ants.ANTsImage]:
    fixed = _brain_phantom()
    tx = ants.create_ants_transform(transform_type="AffineTransform", dimension=3)
    # 1.18x isotropic scale + translation (mimics large-brain vs template affine)
    A = np.diag([1.18, 1.18, 1.18])
    t = np.array([6.0, -5.0, 4.0])
    tx.set_parameters(np.concatenate([A.ravel(), t]))
    tx.set_fixed_parameters(np.zeros(3))
    moving = ants.apply_ants_transform_to_image(tx.invert(), fixed, fixed, interpolation="linear")
    return fixed, moving


def test_self_check_finer_level_rescue_when_coarse_misses(monkeypatch):
    """If L8 self-check fails on a converged pose but L4 clearly beats Identity_CoM, rescue and report finer keys."""
    fixed, moving = _scaled_shifted_pair()

    orig_fused = KERNELS.rigid_sample_mattes_mi_3d
    orig_batched = MI_MOD.batched_mattes_mi_loss_shared_fixed
    orig_single = RA.mattes_mi_loss_nd
    saw_finer_stage = {"flag": False}

    def _penalize_coarse_after_fit(losses, n_pts):
        if n_pts > 4000:
            saw_finer_stage["flag"] = True
            return losses
        if saw_finer_stage["flag"] and n_pts <= 2500:
            # During post-fit L8 self-check, penalize strongly-aligned poses (lower MI loss)
            # so winner fails L8 while Identity/Identity_CoM baselines are unaffected; L4 stays untouched.
            return torch.where(losses < -0.5, losses + 1.0, losses)
        return losses

    def wrapped_fused(mi, phys_p, *args, **kwargs):
        res = orig_fused(mi, phys_p, *args, **kwargs)
        if res is None:
            return None
        n_pts = int(phys_p.shape[0])
        if isinstance(res, tuple):
            return (_penalize_coarse_after_fit(res[0], n_pts), *res[1:])
        return _penalize_coarse_after_fit(res, n_pts)

    def wrapped_batched(w, fw, *args, **kwargs):
        out = orig_batched(w, fw, *args, **kwargs)
        return _penalize_coarse_after_fit(out, int(w.shape[-1]))

    def wrapped_single(w, fv, *args, **kwargs):
        out = orig_single(w, fv, *args, **kwargs)
        return _penalize_coarse_after_fit(out, int(w.shape[-1]))

    monkeypatch.setattr(KERNELS, "rigid_sample_mattes_mi_3d", wrapped_fused)
    monkeypatch.setattr(MI_MOD, "batched_mattes_mi_loss_shared_fixed", wrapped_batched)
    monkeypatch.setattr(RA, "mattes_mi_loss_nd", wrapped_single)

    reg = syntx.robust_affine(
        fixed,
        moving,
        mode="pytorch",
        dof="affine",
        device="cpu",
        preset="default",
        multi_start=False,
        seed=42,
    )
    assert reg["status"] == "SUCCESS"
    sc = reg["self_check"]
    assert sc["coarse_level"] == 8
    assert sc["finer_level"] == 4
    assert "final_loss_coarse" in sc and "baseline_losses_coarse" in sc
    assert "final_loss_finer" in sc and "baseline_losses_finer" in sc
    # L8 indeed failed self-check, and L4 clearly beat all baselines
    assert sc["final_loss_coarse"] > min(sc["baseline_losses_coarse"].values())
    assert sc["final_loss_finer"] < min(sc["baseline_losses_finer"].values()) - 0.05
    # Verify the rescued affine kept its accurate scale (det(A) ~ 1.18^3 = 1.64)
    A_rec, _ = reg["affine_matrix"]
    det_a = float(np.linalg.det(A_rec))
    assert 1.35 < det_a < 1.95, f"unexpected det(A)={det_a:.3f}"


def test_self_check_raises_when_divergent_at_both_coarse_and_finer(monkeypatch):
    """A genuinely divergent alignment that fails both L8 and L4 must still raise RobustAffineSolverError."""
    fixed = _brain_phantom()
    orig_matrix = RA._AffinePath.matrix

    def divergent_matrix(self, dof):
        m = orig_matrix(self, dof)
        if self.name != "_base_probe":
            # Force a severe 3x scale divergence for all optimised paths (not baselines)
            return 3.0 * torch.eye(3, dtype=m.dtype, device=m.device)
        return m

    monkeypatch.setattr(RA._AffinePath, "matrix", divergent_matrix)

    with pytest.raises(RobustAffineSolverError) as exc_info:
        syntx.robust_affine(
            fixed,
            fixed,
            mode="pytorch",
            dof="affine",
            device="cpu",
            preset="default",
            multi_start=False,
            seed=42,
        )
    msg = str(exc_info.value)
    assert "not better than doing nothing" in msg
    assert "pyramid level 8" in msg
    assert "pyramid level 4" in msg
