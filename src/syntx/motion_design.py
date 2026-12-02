"""Design-driven motion correction: ONE entry point for every acquisition design (a menu).

An acquisition design says which frames share a contrast (the design LEVELS: ASL control / label, DWI shells, slow-flow
encoding states; BOLD has one level) and which per-frame columns can carry an acquisition-locked pose bias ``beta``
(DWI: the l = 2 direction terms and the eddy term per shell). Model: ``pose(t) = smooth head motion + D(t) beta +
residual``. The ``unified`` engine registers every level to a reference of its own contrast with its own sample points,
estimates the in-level design columns in the optimizer (overlapping Hann windows, Tukey weights), links the levels, and
removes a per-level offset ``beta`` estimated from local (surround) differences of the composed trajectory with Tukey
weights (``motion_reference._group_offsets``): smooth drift is in its nullspace, so it cannot absorb real head motion
that is not locked to the design. Head motion that IS locked to the design (e.g. a period-2 jitter in an alternating
design) is indistinguishable from ``beta`` and is removed with it.

Menu (``DESIGNS``; ``make_design(name, ...)`` builds a :class:`Design` from the acquisition metadata):

- ``none``             BOLD: one level, no ``beta`` (the estimator reduces to registration to the mean).
- ``tag_control``      ASL: ``volume_types`` (aslcontext); levels control (anchor) / label / each other type (M0);
                       control/label carry the +-1 column.
- ``shells``           DWI: levels = ``shell_groups(bvals)``; per-volume eddy term along phase encode tied to the
                       gradient (``pe_affine_covariates``), the five l = 2 direction terms as bias columns.
- ``encoding_states``  slow flow: integer encoding-state labels.
- ``custom``           caller-supplied ``levels`` and ``encoding`` columns.

``engine="joint"`` (default since 6.30.0) is the gated solver; ``engine="unified"`` is the earlier design-driven estimator;
``engine="dispatch"`` reproduces, for each design, the call each
modality makes today (ASL: antsxfunctional
``syntx_motion_correction``; DWI: antsxdwi ``motion_correct``; slow flow: antsxslowflow ``preset="slowflow"``; BOLD:
``preset="bold"``), so the menu can replace those call sites without changing results.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Optional, Sequence

import numpy as np

from .motion_batched import rigid_transform_of


@dataclass(frozen=True)
class Design:
    """An acquisition design: per-frame ``levels`` (0 = anchor) and the optional ``beta`` columns."""

    name: str
    levels: np.ndarray  # (T,) int, 0..k-1 (0 = anchor): frames of one level share a contrast (and a reference)
    encoding: Optional[np.ndarray] = None  # (T,) or (T, K): columns that may carry an acquisition-locked pose bias
    pe_affine_covariates: Optional[np.ndarray] = None  # (T, 3) DWI: eddy term along phase encode tied to the gradient
    bias_covariates: Optional[np.ndarray] = None  # (T, 5) DWI: l = 2 direction terms (post-hoc, per group)
    pe_axis: Optional[np.ndarray] = None
    detail: Dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        lev = np.asarray(self.levels)
        if lev.ndim != 1:
            raise ValueError(f"levels must be 1D, got ndim={lev.ndim}")
        unique_levs = set(lev.tolist())
        expected = set(range(len(unique_levs)))
        if unique_levs != expected:
            raise ValueError(f"levels must be contiguous integers 0..k-1; got {sorted(unique_levs)}")
        T = len(lev)
        if self.encoding is not None:
            enc = np.asarray(self.encoding)
            if enc.shape[0] != T:
                raise ValueError(f"encoding rows ({enc.shape[0]}) must match levels length ({T})")
        if self.pe_affine_covariates is not None:
            pe_cov = np.asarray(self.pe_affine_covariates)
            if pe_cov.shape[0] != T:
                raise ValueError(f"pe_affine_covariates rows ({pe_cov.shape[0]}) must match levels length ({T})")
        if self.bias_covariates is not None:
            bias = np.asarray(self.bias_covariates)
            if bias.shape[0] != T:
                raise ValueError(f"bias_covariates rows ({bias.shape[0]}) must match levels length ({T})")
        if self.pe_axis is not None:
            p = np.asarray(self.pe_axis, dtype=np.float64).reshape(-1)
            norm = float(np.linalg.norm(p))
            if p.size != 3 or norm < 1e-8:
                raise ValueError(f"pe_axis must be a non-zero 3-vector, got {self.pe_axis!r}")
            object.__setattr__(self, "pe_axis", p / norm)

    @property
    def n_frames(self) -> int:
        return int(len(self.levels))

    @property
    def n_levels(self) -> int:
        return int(len(np.unique(self.levels)))


def _real_sh_l2(bvecs: np.ndarray, dw: np.ndarray) -> np.ndarray:
    """The five l = 2 real symmetric (Descoteaux) spherical harmonics of the unit gradient directions (rows ``dw``;
    other rows 0), the basis antsxdwi uses for its direction-bias covariates."""
    import scipy.special as sps

    g = np.asarray(bvecs, dtype=np.float64)
    out = np.zeros((len(g), 5))
    if not np.any(dw):
        return out
    gu = g[dw] / np.linalg.norm(g[dw], axis=1, keepdims=True)
    theta = np.arccos(np.clip(gu[:, 2], -1.0, 1.0))[:, None]
    phi = np.arctan2(gu[:, 1], gu[:, 0])[:, None]
    m = np.arange(-2, 3)
    deg = np.full(5, 2)
    if hasattr(sps, "sph_harm_y"):
        y = sps.sph_harm_y(deg, np.abs(m), theta, phi)
    else:  # scipy < 1.15
        y = sps.sph_harm(np.abs(m), deg, phi, theta)
    real = np.where(m > 0, y.imag, y.real) * np.where(m == 0, 1.0, np.sqrt(2.0))
    out[dw] = real
    return out


def _design_none(n_frames: int, pe_axis=None) -> Design:
    return Design("none", np.zeros(int(n_frames), dtype=int), pe_axis=pe_axis)


def _design_tag_control(volume_types: Sequence[str], pe_axis=None) -> Design:
    vt = [str(v).lower().replace("tag", "label") for v in volume_types]
    others = sorted(set(vt) - {"control", "label"})
    seen = []
    for v in vt:
        if v not in seen:
            seen.append(v)
    if "control" in seen:
        seen.remove("control")
        seen.insert(0, "control")
    if len(seen) > 1 and seen[0] == "control" and "label" in seen:
        seen.remove("label")
        seen.insert(1, "label")
    type_to_level = {v: i for i, v in enumerate(seen)}
    levels = np.array([type_to_level[v] for v in vt], dtype=int)
    anchor_type = seen[0] if seen else "control"

    s_tc = np.array([1.0 if v == "control" else (-1.0 if v == "label" else 0.0) for v in vt])
    n_tc = int(np.sum(np.abs(s_tc) > 0))
    enc = s_tc if (n_tc >= 6 and {"control", "label"} <= set(vt)) else None
    return Design("tag_control", levels, encoding=enc, pe_axis=pe_axis,
                  detail={"other_volume_types": others, "anchor_volume_type": anchor_type,
                          "n_control_label": n_tc,
                          "encoding": "tag_control_pm1" if enc is not None else
                          f"none ({n_tc} control/label volumes of types {sorted(set(vt))})"})


def _design_shells(bvals, bvecs=None, pe_axis=None, b0_threshold: float = 50.0) -> Design:
    from .motion_reference import shell_groups

    bv = np.asarray(bvals, dtype=np.float64).reshape(-1)
    levels = np.asarray(shell_groups(bv, b0_threshold=b0_threshold), dtype=int)
    pe_cov = bias = None
    if bvecs is not None:
        bvecs_arr = np.asarray(bvecs, dtype=np.float64)
        if bvecs_arr.ndim != 2:
            raise ValueError(f"bvecs must be 2-dimensional; received shape {bvecs_arr.shape}")
        if bvecs_arr.shape == (3, len(bv)) and len(bv) != 3:
            raise ValueError("bvecs must have shape (T, 3); received (3, T). Transpose before passing.")
        if bvecs_arr.shape != (len(bv), 3):
            raise ValueError(f"bvecs shape {bvecs_arr.shape} does not match bvals length ({len(bv)}, 3)")
        g = bvecs_arr
        dw = (bv > b0_threshold) & (np.linalg.norm(g, axis=1) > 0)
        bias = _real_sh_l2(g, dw)
        if pe_axis is not None:
            pe_cov = np.zeros_like(g)
            if np.any(dw):
                norms = np.linalg.norm(g[dw], axis=1, keepdims=True)
                norms = np.where(norms == 0, 1.0, norms)
                pe_cov[dw] = g[dw] / norms
    return Design("shells", levels, pe_affine_covariates=pe_cov, bias_covariates=bias,
                  pe_axis=pe_axis,
                  detail={"b0_threshold": float(b0_threshold), "n_per_level": np.bincount(levels).tolist(),
                          "bvals": bv.tolist(), "bvecs": None if bvecs is None else np.asarray(bvecs, dtype=np.float64).tolist()})


def _design_encoding_states(state_labels, pe_axis=None) -> Design:
    """One level per encoding state; ``encoding`` holds the one-hot indicators of the non-anchor states (T, K - 1), so the
    legacy ``dispatch`` and ``unified`` paths see categorical states (until 6.30.0 the integer labels went in as one linear
    ramp, which is wrong for three or more states); the joint engine builds its own level indicators from ``levels``."""
    lab = np.asarray(state_labels).reshape(-1)
    _, levels = np.unique(lab, return_inverse=True)
    levels = levels.astype(int)
    n_states = int(levels.max() + 1)
    enc = np.stack([(levels == k).astype(np.float64) for k in range(1, n_states)], axis=1) if n_states > 1 else None
    return Design("encoding_states", levels, encoding=enc, pe_axis=pe_axis, detail={"n_states": n_states})


def _design_custom(levels, encoding=None, pe_axis=None) -> Design:
    lev = np.asarray(levels).reshape(-1)
    _, levels_i = np.unique(lev, return_inverse=True)
    return Design("custom", levels_i.astype(int), encoding=None if encoding is None else np.asarray(encoding, dtype=np.float64),
                  pe_axis=pe_axis)


DESIGNS: Dict[str, Callable[..., Design]] = {
    "none": _design_none,
    "tag_control": _design_tag_control,
    "shells": _design_shells,
    "encoding_states": _design_encoding_states,
    "custom": _design_custom,
}


def make_design(name: str, **metadata) -> Design:
    """Build a :class:`Design` from its menu entry; unknown names raise."""
    if name not in DESIGNS:
        raise ValueError(f"unknown acquisition design {name!r}; available: {sorted(DESIGNS)}")
    return DESIGNS[name](**metadata)


def _normalized(result: Any, design: Design, engine: str, call: str) -> dict:
    out = type(result)(result)   # keeps MotionCorrectionResult / GroupedMotionCorrectionResult (attribute access)
    out["design"] = {"name": design.name, "engine": engine, "call": call, "n_levels": design.n_levels,
                     "levels": np.asarray(design.levels).tolist(), **design.detail}
    return out


def _dispatch(image, design: Design, **kwargs) -> dict:
    """Today's per-modality calls (see the module docstring), unchanged."""
    from .motion import motion_correction
    from .motion_presets import get_motion_preset
    from .motion_reference import motion_correct_grouped

    if design.name == "none":
        kw = dict(kwargs)
        if design.pe_axis is not None:
            kw.setdefault("pe_axis", design.pe_axis)
        r = motion_correction(image, reference="mean", type_of_transform="Rigid", preset="bold", **kw)
        return _normalized(r, design, "dispatch", "motion_correction(preset='bold')")
    if design.name == "tag_control":
        if design.encoding is None:
            r = motion_correction(image, reference="mean", type_of_transform="Rigid", preset="bold", **kwargs)
            return _normalized(r, design, "dispatch", "motion_correction(preset='bold')")
        if design.n_levels == 2:  # control and label only
            r = motion_correction(image, reference="mean", type_of_transform="Rigid", preset="asl",
                                  encoding_covariates=design.encoding, **kwargs)
            return _normalized(r, design, "dispatch", "motion_correction(preset='asl', encoding_covariates=s_tc)")
        knobs = {k: v for k, v in get_motion_preset("asl").items() if k != "window_size"}
        groups = np.where(design.levels <= 1, 0, design.levels - 1)  # production: control and label share group 0
        r = motion_correct_grouped(image, groups, encoding_covariates=design.encoding, **knobs, **kwargs)
        return _normalized(r, design, "dispatch", "motion_correct_grouped(asl knobs, encoding_covariates=s_tc)")
    if design.name == "shells":
        kw = dict(preset="dwi", **_DWI_DEFAULTS)
        if design.pe_affine_covariates is not None:
            kw.update(pe_affine_covariates=design.pe_affine_covariates, pe_axis=design.pe_axis)
        if design.bias_covariates is not None:
            kw["bias_covariates"] = design.bias_covariates
        r = motion_correct_grouped(image, design.levels, **{**kw, **kwargs})
        return _normalized(r, design, "dispatch", "motion_correct_grouped(preset='dwi')")
    if design.name == "encoding_states":
        r = motion_correction(image, reference="mean", preset="slowflow", encoding_covariates=design.encoding, **kwargs)
        return _normalized(r, design, "dispatch", "motion_correction(preset='slowflow', encoding_covariates=states)")
    if design.name == "custom":
        if design.n_levels == 1:
            r = motion_correction(image, reference="mean", type_of_transform="Rigid", preset="bold",
                                  **({"encoding_covariates": design.encoding} if design.encoding is not None else {}), **kwargs)
            return _normalized(r, design, "dispatch", "motion_correction(preset='bold')")
        r = motion_correct_grouped(image, design.levels,
                                   **({"encoding_covariates": design.encoding} if design.encoding is not None else {}), **kwargs)
        return _normalized(r, design, "dispatch", "motion_correct_grouped")
    raise ValueError(f"no dispatch for design {design.name!r}")


# antsxdwi's registration defaults for the shells (caller values win)
_DWI_DEFAULTS = {"registration_direction": "forward", "metric_smoothing_mm": 0.0}

MIN_MIXED_FOR_BETA = 4  # frames with a neighbour of another level needed to estimate a level's offset locally
FRAMES_PER_BETA_COLUMN = 6  # a design column is estimated only with at least this many frames per column


def level_layout(levels: np.ndarray) -> Dict[int, dict]:
    """Per level: how many of its frames have a neighbour of another level (``mixed``). A level is INTERLEAVED (spread
    through the series, so its mean shares the series' mean head position) when it has at least 2 frames and at least
    half of them are mixed; otherwise it is BLOCKED (its offset is not separable from drift). Its offset to the others is
    estimable locally (``beta_estimable``) with at least ``MIN_MIXED_FOR_BETA`` mixed frames."""
    from .motion_reference import offset_identifiable

    lev = np.asarray(levels).reshape(-1)
    T = lev.size
    info, _ = offset_identifiable(lev)
    out = {}
    for k in np.unique(lev):
        k = int(k)
        idx = np.flatnonzero(lev == k)
        k_info = info.get(k, {})
        out[k] = {
            "n": int(idx.size),
            "mixed": int(k_info.get("mixed", 0)),
            "interleaved": bool(k_info.get("interleaved", False)),
            "beta_estimable": bool(k_info.get("identifiable", False)),
            "mean_time": float(idx.mean() / max(T - 1, 1)),
            "root": int(k_info.get("root", k)),
            "component": k_info.get("component", [k]),
        }
    return out


def _knobs(design: Design) -> dict:
    """Registration settings per design (the modality presets; ``dwi``'s registration knobs without its grouped-only
    keys)."""
    from .motion_presets import get_motion_preset

    name = {"tag_control": "asl", "encoding_states": "slowflow", "shells": "dwi"}.get(design.name, "bold")
    cfg = dict(get_motion_preset(name))
    cfg.pop("cross_num_bins", None)
    return cfg


def _corrected_level_mean(frames, group_index=None, frame_indices=None):
    """``reference_predictor`` for the reference iteration: returns the single mean 3D image of the level's
    corrected frames (sharper than the first-pass low-motion mean), without stacking T copies in memory."""
    import ants

    return ants.new_image_like(frames[0], np.mean([f.numpy() for f in frames], axis=0).astype(np.float32))


def _unified(image, design: Design, *, beta: str = "levels+design", iterations: int = 0, **kwargs) -> dict:
    """ONE path for every design. Each design level is registered in its own pass to its own reference, with its own
    sample points (``motion_correct_grouped``: the level's low-motion mean; a reference, and a sampling region, of the
    frame's own contrast); the design's in-level columns are estimated in the optimizer (DWI: the l = 2 direction terms
    per shell, and the eddy term along phase encode tied to the gradient per shell). Adjacent levels are linked by identity
    when both are interleaved in time (their raw means share the series' mean head position) and by a rigid registration of
    the corrected means otherwise; the remaining per-level offset ``beta`` is the surround-Tukey projection of the
    composed trajectory on the level indicators, applied to the transforms (``cross_group_debias``). A one-level design is
    the plain registration to the series mean (BOLD). ``beta``: ``"levels+design"``, ``"levels"`` (no in-level design
    columns) or ``"none"`` (no offset removal). ``iterations``: passes re-registering each level to the mean of its
    corrected frames (``motion_correct_grouped(reference_predictor=..., reference_iterations=...)``)."""
    from .motion import motion_correction
    from .motion_reference import motion_correct_grouped

    if beta not in ("levels+design", "levels", "none"):
        raise ValueError(f"beta must be 'levels+design', 'levels' or 'none', got {beta!r}")
    levels = np.asarray(design.levels, dtype=int)
    knobs = _knobs(design)
    backend = knobs.pop("backend")
    window_size = knobs.pop("window_size", None)
    if design.n_levels == 1:
        kw = {**knobs, **kwargs}
        if design.pe_axis is not None:
            kw.setdefault("pe_axis", design.pe_axis)
        if design.encoding is not None:
            kw["encoding_covariates"] = design.encoding
            kw["window_size"] = window_size
        r = motion_correction(image, reference="mean", type_of_transform="Rigid", backend=backend, **kw)
        return _normalized(r, design, "unified", "motion_correction(reference='mean')")

    layout = level_layout(levels)
    ks = sorted(layout)
    # identity link where the levels belong to the same connected component and the level's offset is measured locally
    # (beta on, identifiable) or where both levels share the series' mean head position (interleaved);
    # otherwise a rigid registration of the corrected means
    links = ["identity" if (layout[ks[i]]["root"] == layout[ks[i - 1]]["root"]
                            and ((beta != "none" and layout[ks[i]]["beta_estimable"])
                                 or (layout[ks[i - 1]]["interleaved"] and layout[ks[i]]["interleaved"]))) else "registration"
             for i in range(1, len(ks))]
    kw = dict(kwargs)
    dropped = []
    if design.name == "shells":
        kw = {"preset": "dwi", **_DWI_DEFAULTS, **kw}
        if design.pe_affine_covariates is not None:
            kw.update(pe_affine_covariates=design.pe_affine_covariates, pe_axis=design.pe_axis)
        if beta == "levels+design" and design.bias_covariates is not None:
            enc = np.array(design.bias_covariates, dtype=np.float64)
            for k in ks:
                live = int(np.sum(np.ptp(enc[levels == k], axis=0) > 0)) if np.any(levels == k) else 0
                if live and layout[k]["n"] < FRAMES_PER_BETA_COLUMN * live:
                    enc[levels == k] = 0.0
                    dropped.append(f"l2 terms of level {k} ({layout[k]['n']} frames < {FRAMES_PER_BETA_COLUMN} x {live})")
            if np.any(enc):
                kw["encoding_covariates"] = enc
                if window_size is not None:
                    kw["window_size"] = window_size
    else:
        kw.update(backend=backend, **knobs)
        if design.name == "custom" and design.encoding is not None:
            kw["encoding_covariates"] = design.encoding
            if window_size is not None:
                kw["window_size"] = window_size
    if iterations > 0:
        kw.update(reference_predictor=_corrected_level_mean, reference_iterations=int(iterations))
    r = motion_correct_grouped(image, levels, cross_link=links, cross_group_debias=(beta != "none"), **kw)
    out = _normalized(r, design, "unified", "motion_correct_grouped(per-level references, links, cross_group_debias)")
    xo = r.get("cross_group_offset")
    out["design"].update(layout=layout, links=links, beta=beta, beta_dropped=dropped, iterations=int(iterations),
                         beta_levels=None if xo is None else {k: v for k, v in xo.items() if k != "correction_paths"},
                         beta_levels_estimable=xo is not None or beta == "none")
    return out



# Charbonnier knee of the head-motion prior in the joint engine: the registration's own precision floor (0.05 mm), so
# unexplained frame-to-frame jitter stays in the pose at nearly full amplitude and only a design column can lower it.
JOINT_SURROUND_DELTA_MM = 0.05
# Weight of that prior: OFF by default. Phantoms with known motion (simulate_dwi_series seeds 42 / 7, simulate_asl_series
# seed 2; true FD 0.156 / 0.155 / 0.160 mm): FD error 0.21 / 0.26 / 0.06 mm at 0, 0.11 / 0.20 / 0.05 at 0.02, 0.11 / 0.17 /
# 0.07 at 0.05 (where ASL's mean FD falls below the truth: jitter shrunk). But the weight is absolute: its force
# (lambda x delta per mm) competes with the image term's curvature, which depends on the image. On a featureless
# Gaussian-blob phantom with NO motion (antsxfunctional test_asl_tag_control_motion_debias) 0.02 displaced frames by
# 0.1 mm (1e-6 and 0: exact zero). A curvature-normalised prior is the next work package; until then the split between
# motion and the design columns is made by the robust re-split after every stage (lambda = 0), which already gives
# most of the gain above. Real-data gate: benchmarks/motion_cohort_gate.py.
# 6.28.0 default (gate of 2026-10-28, docs/reports/prior_form_gate_2026-10-28.html): the re-descending ``cauchy`` form at
# 0.03 in curvature units. It was the only setting that passed BOTH gates: on the three drifting phantoms FD error -14 % (ASL),
# -17 % (DWI eddy), -3 % (slow-flow trajectory) against no prior; on the five real series the B0-immune readout step within
# 0.011 mm, alignment unchanged, FD within 2 %, every frame converged on four series (56 to 85 % without the prior; the 60-volume
# ASL series stayed at 78 %) and BOLD 6x faster. The
# forms that drive small second differences to zero (``sparse``, Charbonnier at 0.1 and above, shrinkage at any weight) removed
# the phantoms' true jitter; ``cauchy`` at 0.05 lowered BLAST031's readout step by 0.043 mm (run-to-run noise of the no-prior
# solver is below 0.001 mm), so it fails the readout-floor rule. Set 0 to recover the 6.27 behaviour.
JOINT_SURROUND_WEIGHT = 0.03
# Form of the surround penalty (``motion_batched.surround_rho``): ``charbonnier`` (quadratic below the knee), ``sparse`` (steep
# at zero: sub-knee jitter driven to zero, drift and jumps free) or ``cauchy`` (re-descending: the pull peaks at the knee and
# fades for larger second differences, so real steps pass through).
JOINT_SURROUND_FORM = "cauchy"
# One-level designs (BOLD, any series without an acquisition design) take 0.05 (6.29.0): the readout-floor rule that
# rejected 0.05 is a DWI rule (BLAST031's B0-immune readout step fell 0.043 mm), and on one-level data the two weights
# behaved the same on the cohort BOLD series (readout step within 0.002 mm, alignment unchanged, FD +1.3 vs +1.7 %), while an
# independent task-fMRI evaluation (OpenNeuro ds007693 sub-07, four 340-volume runs) at 0.05 lowered FD on every run
# (0.202 -> 0.199 mm), left the censored volumes unchanged (12 of 1360), preserved the first-level GLM maps (voxelwise beta
# correlation 0.994 to 0.999 against no prior) and ran 4.3x faster end to end. Multi-level designs keep 0.03.
JOINT_SURROUND_WEIGHT_ONE_LEVEL = JOINT_SURROUND_WEIGHT
# The ``projected`` engine's head prior is OFF until its weight is in the image term's units: the image loss is a MEAN over
# sample points, so its gradient is small, while the prior with the 50 mm rotation lever is comparable to it at 0.02 and
# stops L-BFGS from correcting a smooth rotation error (plain phantom, no jitter: rotation RMS 0.065 deg with the prior
# off, 0.208 with it on). In the resting-BOLD pilot, where the image term was a sum over points in noise units, the same
# prior was negligible except in nullspaces, which is the intended relation (plan S2, remaining work).
PROJECTED_SURROUND_WEIGHT = 0.0
# Shrinkage of the pose toward identity, in curvature units (1 = prior curvature equal to the measured image curvature). OFF
# by default (decision 2026-10-28 evening): the cohort scan (docs/reports/cohort_shrinkage_report_2026-10-28.html) lowered FD
# 11 to 41 % at 0.1 with the readout floor held, but on the fixed solver the drifting phantoms show the mechanism: shrinkage at
# any weight pulls a drifting trajectory toward identity (ASL FD error 0.042 -> 0.129 mm, rotation 0.058 -> 0.362 deg at 0.1;
# 0.100 mm at 0.03; the antsxslowflow trajectory test fails at 0.060 against 0.05), and the real-data rule cannot tell
# suppressed jitter from suppressed drift. Per-call option for series judged drift-free; the default prior is decided in
# 6.28 behind a gate the three phantoms and the cohort both pass (docs/MOTION_NEXT_STEPS_PLAN_2026-10-28.md).
JOINT_POSE_SHRINKAGE = 0.0
GAUGE_MIN_FRAMES = 8               # frames per level (and in the anchor) before the projected engine fixes the level gauge
GAUGE_FRAMES_PER_COLUMN = 8        # frames per direction column in a shell before its block joins the gauge   # the ``projected`` engine: the prior is inside every stage (Newton included) since 6.26


def joint_design_columns(design: Design, layout: Dict[int, dict]) -> tuple:
    """The acquisition columns ``D_t`` of the joint pass over the whole timeline, and the eddy covariates per shell.

    Returns ``(encoding (T, K) or None, pe_affine (T, 3 * n_shells) or None, dropped: list)``. Columns: one indicator per
    non-anchor level (the constant level offset), and for ``shells`` the five l = 2 direction terms of each shell in its
    own block (zero on the other frames), each block kept only with ``FRAMES_PER_BETA_COLUMN`` frames per column. The
    eddy covariates are the unit gradients in one block per shell, so the tied eddy matrix is per shell as in the
    grouped call (the eddy amplitude depends on b)."""
    levels = np.asarray(design.levels, dtype=int)
    T = levels.size
    ks = sorted(layout)
    cols, dropped = [], []
    for k in ks[1:]:
        if not layout[k]["beta_estimable"]:
            # a constant offset of a level that never alternates with another cannot be told from head motion between
            # the blocks (offset_identifiable); the level keeps the pose of its link
            dropped.append(f"offset of level {k} (not identifiable: {layout[k]['mixed']} mixed frames)")
            continue
        cols.append((levels == k).astype(np.float64)[:, None])
    pe_cov = None
    if design.name == "shells":
        if design.bias_covariates is not None:
            l2 = np.asarray(design.bias_covariates, dtype=np.float64)
            for k in ks[1:]:
                blk = np.zeros_like(l2)
                blk[levels == k] = l2[levels == k]
                live = int(np.sum(np.ptp(blk[levels == k], axis=0) > 0)) if np.any(levels == k) else 0
                if live == 0:
                    continue
                if layout[k]["n"] < FRAMES_PER_BETA_COLUMN * live:
                    dropped.append(f"l2 terms of level {k} ({layout[k]['n']} frames < {FRAMES_PER_BETA_COLUMN} x {live})")
                    continue
                cols.append(blk)
        if design.pe_affine_covariates is not None:
            g = np.asarray(design.pe_affine_covariates, dtype=np.float64)
            blocks = []
            for k in ks[1:]:
                blk = np.zeros_like(g)
                blk[levels == k] = g[levels == k]
                if np.any(blk != 0):
                    blocks.append(blk)
            pe_cov = np.hstack(blocks) if blocks else None
    if design.name == "custom" and design.encoding is not None:
        # caller-supplied covariates (T, K): kept only with FRAMES_PER_BETA_COLUMN frames per column (6.30.0; before, the joint
        # engine silently ignored them while the unified and dispatch paths used them)
        ext = np.asarray(design.encoding, dtype=np.float64).reshape(T, -1)
        live = int(np.sum(np.ptp(ext, axis=0) > 0))
        if live and T < FRAMES_PER_BETA_COLUMN * live:
            dropped.append(f"custom encoding ({T} frames < {FRAMES_PER_BETA_COLUMN} x {live})")
        elif live:
            cols.append(ext[:, np.ptp(ext, axis=0) > 0])
    enc = np.hstack(cols) if cols else None
    return enc, pe_cov, dropped


METRIC_FRAMES_PER_COLUMN = 8   # a direction block enters the projected engine's metric only when its shell has this many frames per
                               # column, which is also what its gauge needs (GAUGE_FRAMES_PER_COLUMN): a design column in the metric
                               # without a gauge is a nullspace the pose drifts into (16-frame phantom: l = 2 in the metric ungauged
                               # raised the FD error from 0.176 to 0.284 mm)
PROJECTED_LMAX_HIGH_B = 4      # direction terms up to l = 4 on shells at or above PROJECTED_HIGH_B (plan step 2)
PROJECTED_HIGH_B = 2500.0


def projected_design_matrix(design: Design, layout: Dict[int, dict], lmax_high_b: int = PROJECTED_LMAX_HIGH_B,
                            high_b: float = PROJECTED_HIGH_B, min_frames_per_column: int = METRIC_FRAMES_PER_COLUMN) -> tuple:
    """The acquisition design ``D`` (T, K) that the ``projected`` engine profiles out of the metric at every point, and
    the list of columns dropped.

    Columns: one intercept per level (every level, the anchor included: the level mean is the reference, so no level
    offset is ever a pose), and for ``shells`` the five l = 2 direction terms of each shell in its own block, plus the
    nine l = 4 terms on shells whose b is at least ``high_b`` (``lmax_high_b`` >= 4; the real symmetric harmonics of
    ``motion_decomposition.real_even_sh``), each block kept only with ``min_frames_per_column`` frames per column. Levels differ in contrast, never in pose: there is no level-offset
    pose column and no cross-contrast link; the prior resolves the per-level pose nullspace to zero
    (docs/MOTION_JOINT_V2_AND_CENSORING_PLAN.md section 2)."""
    levels = np.asarray(design.levels, dtype=int)
    T = int(levels.size)
    ks = sorted(layout)
    cols, dropped = [], []
    for k in ks:
        cols.append((levels == k).astype(np.float64)[:, None])
    if design.name == "shells" and design.bias_covariates is not None:
        from .motion_decomposition import real_even_sh

        l2 = np.asarray(design.bias_covariates, dtype=np.float64)
        bv = np.asarray(design.detail.get("bvals", np.zeros(T)), dtype=np.float64)
        g = design.detail.get("bvecs")
        l4 = real_even_sh(np.asarray(g, dtype=np.float64), 4)[:, 5:] if (g is not None and int(lmax_high_b) >= 4) else None
        for k in ks:
            m = levels == k
            for lab, Y in (("l2", l2), ("l4", l4)):
                if Y is None:
                    continue
                if lab == "l4" and (not np.any(m) or float(np.mean(bv[m])) < float(high_b)):
                    continue
                blk = np.zeros_like(Y)
                blk[m] = Y[m]
                live = int(np.sum(np.ptp(blk[m], axis=0) > 0)) if np.any(m) else 0
                if live == 0:
                    continue
                if layout[k]["n"] < int(min_frames_per_column) * live:
                    dropped.append(f"{lab} terms of level {k} ({layout[k]['n']} frames < {min_frames_per_column} x {live})")
                    continue
                cols.append(blk)
    D = np.hstack(cols)
    keep = np.ptp(D, axis=0) > 0
    keep[: len(ks)] = True
    return D[:, keep], dropped


def _projected(image, design: Design, **kwargs) -> dict:
    """``engine="projected"``: the design in the metric, not in the pose (``_joint(mode="projected")``)."""
    return _joint(image, design, mode="projected", **kwargs)


def _joint(image, design: Design, *, init: str = "levels", surround_weight: Optional[float] = None,
           surround_delta_mm: float = JOINT_SURROUND_DELTA_MM, window_size: Optional[int] = None,
           sample_mask_fn=None, level_weights: bool = False, schedule_mode: str = "refine", mode: str = "columns",
           lmax_high_b: int = PROJECTED_LMAX_HIGH_B, full_gauge: bool = True, pose_shrinkage: float = JOINT_POSE_SHRINKAGE,
           level_gauge: bool = True, frame_gain: bool = True, surround_form: str = JOINT_SURROUND_FORM, **kwargs) -> dict:
    """ONE optimisation over the whole acquisition timeline (docs/MOTION_JOINT_OPTIMIZATION_PLAN.md).

    H0: every level registered to its own mean and the level means linked by an explicit rigid registration of the
    corrected means (``motion_correct_grouped(cross_link="registration")``, no design columns): the DW-to-b0 link is a
    measurement. H1: all T frames in one batched pass against the per-frame reference of their own level (the corrected
    level means, all in the anchor space), each frame weighting the shared sample pool by its own level's edges
    (``frame_levels``), with every design column of the timeline in the optimiser (``joint_design_columns``: level
    offsets and the l = 2 terms per shell as contrast gauge, removed from the pose, never applied; the eddy affine per
    shell, applied) and the Charbonnier prior on the second differences of the head trajectory (knee
    ``surround_delta_mm``). The joint pass solves the TOTAL pose (started from the composed H0 chain); the written chain is
    ``[rigid, eddy]`` per frame (the rigid is the total pose) and every frame is resampled ONCE from the original. A one-level design
    (BOLD) is the plain registration to the mean (no column: nothing the prior could trade against).

    ``mode="projected"`` (``engine="projected"``, v2): the design is profiled out of the METRIC at every point
    (``projected_design_matrix``, ``design_matrix`` in the batched core) instead of entering the pose; the level links
    of H0 are all identity (levels differ in contrast, never in pose); no encoding columns, no gauge re-split; the
    Charbonnier prior (default ``PROJECTED_SURROUND_WEIGHT``) is inside every stage and resolves the per-level pose
    nullspace to zero; the eddy affine stays applied. A one-level design runs the same engine with an intercept-only
    design, i.e. group-wise registration to the series model."""
    import ants

    from .motion import jenkinson_framewise_displacement, motion_correction, _extract_rigid_parameters, attach_band_limited_fd
    from .motion_reference import GroupedMotionCorrectionResult, _mean_image, motion_correct_grouped

    levels = np.asarray(design.levels, dtype=int)
    T = int(levels.size)
    if mode not in ("columns", "projected"):
        raise ValueError(f"mode must be 'columns' or 'projected', got {mode!r}")
    projected = mode == "projected"
    engine_name = "projected" if projected else "joint"
    knobs = _knobs(design)
    backend = knobs.pop("backend")
    knobs.pop("window_size", None)
    if design.n_levels == 1 and not projected:
        kw = {**knobs, **kwargs}
        if design.pe_axis is not None:
            kw.setdefault("pe_axis", design.pe_axis)
            kw.setdefault("pe_b0_split", True)
        if design.name == "custom" and design.encoding is not None:
            ext = np.asarray(design.encoding, dtype=np.float64).reshape(T, -1)
            if T >= FRAMES_PER_BETA_COLUMN * int(np.sum(np.ptp(ext, axis=0) > 0)):
                kw["encoding_covariates"] = ext          # caller covariates on the one-level path (6.30.0)
                if window_size is not None:
                    kw["window_size"] = int(window_size)
                if kw.get("pe_b0_split") and not kw.get("debias_sagittal_nyquist", False):
                    kw.pop("debias_pe_pseudomotion", None)
        # the one-level path carries the same solver terms as the multi-level one (drift gain, shrinkage, prior units)
        kw.update(frame_gain=bool(frame_gain))
        if pose_shrinkage > 0.0:
            kw.update(pose_shrinkage=float(pose_shrinkage)); kw.setdefault("surround_scale", "curvature")
        lam1 = JOINT_SURROUND_WEIGHT_ONE_LEVEL if surround_weight is None else float(surround_weight)   # one-level default (6.29.0)
        if lam1 > 0.0:
            kw.update(surround_weight=lam1, surround_delta_mm=float(surround_delta_mm), surround_form=str(surround_form))
            kw.setdefault("surround_scale", "curvature")
        r = motion_correction(image, reference="mean", type_of_transform="Rigid", backend=backend, **kw)
        out = _normalized(r, design, "joint", "motion_correction(reference='mean')")
        out["design"].update(columns=[], surround_weight=lam1, surround_delta_mm=float(surround_delta_mm), surround_form=str(surround_form))
        return out
    if init != "levels":
        raise ValueError(f"init must be 'levels', got {init!r}")
    layout = level_layout(levels)
    enc, pe_cov, dropped = joint_design_columns(design, layout)
    D_metric = None
    if projected:
        D_metric, dropped = projected_design_matrix(design, layout, lmax_high_b=int(lmax_high_b))
        enc = None
    lam = (PROJECTED_SURROUND_WEIGHT if projected else JOINT_SURROUND_WEIGHT) if surround_weight is None else float(surround_weight)

    # H0: per-level references, no design columns. Links as in ``unified``: identity where the level's offset is
    # identifiable from its interleaving (its mean shares the series' head position, the column takes the offset),
    # a rigid registration of the corrected means otherwise (a blocked level, DWI's b0 block: an explicit measurement)
    ks = sorted(layout)
    # (``projected`` keeps the same rule: a level whose offset its interleaving identifies gets the identity link and the
    # level gauge below; a blocked level, DWI's b0 block, keeps the explicit registration of the corrected means, because
    # its offset against the anchor is a measurement no within-level metric can make)
    links = ["identity" if (layout[ks[i]]["root"] == layout[ks[i - 1]]["root"]
                            and (layout[ks[i]]["beta_estimable"]
                                 or (layout[ks[i - 1]]["interleaved"] and layout[ks[i]]["interleaved"]))) else "registration"
             for i in range(1, len(ks))]
    kw0 = dict(kwargs)
    kw0.pop("sample_mask", None)
    if (pe_cov is not None or design.pe_axis is not None) and not kw0.get("debias_sagittal_nyquist", False):
        kw0.pop("debias_pe_pseudomotion", None)
    if design.name == "shells":
        kw0 = {"preset": "dwi", **_DWI_DEFAULTS, **kw0}
        # Using the unweighted full-shell mean in H0 preserves both spherical gradient isotropy across diffusion
        # directions and temporal mean-pose alignment across interleaved shells without un-demeaned fast-pass
        # orientation drift from a 10-direction low-motion subset.
        kw0.setdefault("n_low_motion", None)
        if design.pe_affine_covariates is not None and design.pe_axis is not None:
            kw0.setdefault("pe_affine_covariates", design.pe_affine_covariates)
            kw0.setdefault("pe_axis", design.pe_axis)
        if design.bias_covariates is not None:
            kw0.setdefault("bias_covariates", design.bias_covariates)
        if sample_mask_fn is not None:
            kw0.setdefault("sample_mask_fn", sample_mask_fn)
            kw0.setdefault("mask_single_pass", True)
    else:
        kw0.update(backend=backend, **knobs)
    if kw0.get("outprefix") is not None:
        kw0["outprefix"] = f"{kw0['outprefix']}h0_"
    kw0["write_transforms"] = False
    from .motion import _extract_rigid_parameters_from_element, _temporal_mean_nd

    if design.n_levels == 1:
        # projected, one level: H0 is the plain registration to the mean, then the group-wise pass with an intercept model
        kw00 = {k: v for k, v in kw0.items() if k not in ("preset", "backend")}
        if design.pe_axis is not None:
            kw00.setdefault("pe_axis", design.pe_axis)
        r0 = motion_correction(image, reference="mean", type_of_transform="Rigid", backend=backend, **kw00)
        mc0 = r0["motion_corrected"]
        mean0_img = r0.get("mean_corrected")
        if mean0_img is None:
            ref0_h0 = ants.slice_image(mc0, axis=3, idx=0)
            mc0_v = mc0.view() if hasattr(mc0, "view") else mc0.numpy()
            mean0_img = ref0_h0.new_image_like(_temporal_mean_nd(mc0_v).astype(np.float32))
        h0 = {
            "motion_corrected": mc0,
            "fwdtransforms": [list(c) for c in r0.fwdtransforms],
            "transform_chains": list(r0["transform_chains"]) if r0.get("transform_chains") is not None else None,
            "group_means": [mean0_img],
            "cross_link": [],
            "cross_converged": [],
            "cross_registrations": None,
        }
    else:
        h0 = motion_correct_grouped(image, levels, cross_link=links, cross_group_debias=False, **kw0)
    corrected0 = h0["motion_corrected"]
    arr0 = corrected0.view() if hasattr(corrected0, "view") else corrected0.numpy()
    ref0_3d = h0["group_means"][0]
    ref_level = {
        int(k): ref0_3d.new_image_like(_temporal_mean_nd(arr0, indices=np.flatnonzero(levels == k)).astype(np.float32))
        for k in np.unique(levels)
    }
    refs = [ref_level[int(levels[t])] for t in range(T)]

    # H1: the joint pass on the ORIGINAL frames against their level's reference in the anchor space, started from the
    # H0 poses (the composed chain): the TOTAL pose is solved, so the design columns see the whole trajectory
    anchor = h0["group_means"][0]
    com = np.asarray(anchor.get_center_of_mass(), dtype=np.float64)
    from scipy.spatial.transform import Rotation as _Rot
    from .motion_batched import is_eddy_transform

    def _compose(paths, *, include_eddy: bool = True):
        h = np.eye(4)
        for f in paths:
            if not include_eddy and is_eddy_transform(f):
                continue
            h = _extract_rigid_parameters(ants.read_transform(f), 3)[2] @ h
        return h

    def _compose_chain(ch_obj, *, include_eddy: bool = True):
        h = np.eye(4)
        for el in ch_obj.elements:
            if not include_eddy and is_eddy_transform(el.path):
                continue
            h = _extract_rigid_parameters_from_element(el, 3, default_center=com)[2] @ h
        return h

    h0_chains = h0.get("transform_chains")
    if h0_chains is not None:
        H0 = [_compose_chain(h0_chains[t], include_eddy=False) for t in range(T)]
    else:
        H0 = [_compose(h0["fwdtransforms"][t], include_eddy=False) for t in range(T)]
    t_init = np.array([H[:3, 3] + (H[:3, :3] - np.eye(3)) @ com for H in H0])
    om_init = np.array([_Rot.from_matrix(H[:3, :3]).as_rotvec() for H in H0])
    kw1 = dict(kwargs)
    kw1.update(backend=backend, **{k: v for k, v in knobs.items() if k != "schedule_mode"})
    if design.name == "shells":
        kw1 = {k: v for k, v in kw1.items() if k not in ("registration_direction", "metric_smoothing_mm", "cross_num_bins", "n_low_motion")}
    if kw1.get("outprefix") is not None:
        kw1["outprefix"] = f"{kw1['outprefix']}h1_"
    if enc is not None:
        kw1["encoding_covariates"] = enc
        if window_size is not None:
            kw1["window_size"] = int(window_size)
    if projected:
        # the level gauge (a level-locked pose offset is contrast, not motion) only for levels whose offset is identifiable
        # from their interleaving; the others are mapped to the anchor so no gauge column is built for them
        # ... and only with enough frames on both sides: the gauge is a robust mean difference, its error is the jitter
        # over sqrt(n); below GAUGE_MIN_FRAMES frames the level keeps the pose of its link (the DWI phantom's few b0s:
        # removing their 0.12 mm estimate raised the FD error from 0.11 to 0.18 mm)
        gauge_ok = [k for k in ks[1:] if layout[k]["beta_estimable"] and layout[k]["n"] >= GAUGE_MIN_FRAMES and layout[ks[0]]["n"] >= GAUGE_MIN_FRAMES]
        gauge_levels = np.where(np.isin(levels, gauge_ok), levels, ks[0]) if level_gauge else np.full_like(levels, ks[0])
        kw1.update(design_matrix=D_metric, metric="huber", design_levels=gauge_levels)
        if full_gauge:
            # every design column is gauged out of the pose when the gauge can be estimated: identifiable level intercepts
            # (gauge_ok) and direction blocks whose shell has GAUGE_FRAMES_PER_COLUMN frames per column (the robust surround
            # estimate of a 5-column block from 12 frames removed 0.34 mm of REAL motion on the 16-frame phantom)
            cols = []
            for i in range(D_metric.shape[1]):
                nz = np.flatnonzero(D_metric[:, i] != 0)
                if i < design.n_levels:
                    if nz.size and np.isin(levels[nz[0]], gauge_ok):
                        cols.append(i)
                    continue
                shell = levels[nz[0]] if nz.size else None
                n_block = int(sum(1 for jj in range(design.n_levels, D_metric.shape[1]) if np.any(D_metric[:, jj] != 0) and levels[np.flatnonzero(D_metric[:, jj] != 0)[0]] == shell))
                if shell is not None and layout[int(shell)]["n"] >= GAUGE_FRAMES_PER_COLUMN * n_block:
                    cols.append(i)
            kw1["design_gauge"] = D_metric[:, cols] if cols else None
        if design.name == "shells" and design.bias_covariates is not None:
            # Shells with fewer than METRIC_FRAMES_PER_COLUMN * 5 frames drop l=2 from D_metric (intercept-only in
            # the metric); carry their l=2 columns into post-hoc surround-Tukey bias_covariates so H1 does not
            # re-introduce the direction-locked pose bias that H0 removed.
            l2_all = np.asarray(design.bias_covariates, dtype=np.float64)
            l2_rem = np.zeros_like(l2_all)
            for k in ks[1:]:
                m = levels == k
                live = int(np.sum(np.ptp(l2_all[m], axis=0) > 0)) if np.any(m) else 0
                if live > 0 and layout[k]["n"] < METRIC_FRAMES_PER_COLUMN * live:
                    l2_rem[m] = l2_all[m]
            if np.any(l2_rem != 0):
                kw1.setdefault("bias_covariates", l2_rem)
        kw1.setdefault("surround_scale", "curvature")    # prior weights relative to the measured image curvature (metric-independent)
    if pe_cov is not None:
        kw1.update(pe_affine_covariates=pe_cov, pe_axis=design.pe_axis, pe_b0_split=True)
    elif design.pe_axis is not None:
        kw1.setdefault("pe_axis", design.pe_axis)
        kw1.setdefault("pe_b0_split", True)
    if kw1.get("pe_b0_split") and not kw1.get("debias_sagittal_nyquist", False):
        kw1.pop("debias_pe_pseudomotion", None)
    if sample_mask_fn is not None:
        kw1["sample_mask"] = h0.get("sample_mask") if h0.get("sample_mask") is not None else sample_mask_fn(ref_level[0])
    kw1.update(surround_weight=lam, surround_delta_mm=float(surround_delta_mm), surround_form=str(surround_form), init_pose=(t_init, om_init),
               schedule_mode=schedule_mode)
    if pose_shrinkage > 0.0:
        kw1.update(pose_shrinkage=float(pose_shrinkage))
        kw1.setdefault("surround_scale", "curvature")
    kw1.update(frame_gain=bool(frame_gain))   # scanner drift as a per-frame global gain inside the solver (decision 2026-10-28)
    if level_weights:
        kw1["frame_levels"] = levels
    kw1 = {k: v for k, v in kw1.items() if k not in ("preset",)}
    r1 = motion_correction(image, reference=refs, type_of_transform="Rigid", **kw1)

    chains = [list(r1.fwdtransforms[t]) for t in range(T)]
    r1_chains = r1.get("transform_chains")
    motion_corrected = r1["motion_corrected"]
    pe1 = r1.get("pe_affine")
    jac = np.ones(T) if pe1 is None else np.asarray(pe1["jacobian"], dtype=float)
    if r1_chains is not None:
        composed_all = [_compose_chain(r1_chains[t], include_eddy=True) for t in range(T)]
        composed_rigid = [_compose_chain(r1_chains[t], include_eddy=False) for t in range(T)]
    else:
        composed_all = [_compose(c) for c in chains]
        composed_rigid = [_compose([rigid_transform_of(c)]) for c in chains]
    fd_radius = float(kwargs.get("fd_radius", 50.0))
    fd_raw = jenkinson_framewise_displacement(composed_all, fd_radius, com)
    fd = jenkinson_framewise_displacement(composed_rigid, fd_radius, com)
    translations_mm = np.zeros((T, 3)); rotations_deg = np.zeros((T, 3))
    for i, H in enumerate(composed_rigid):
        R_i = H[:3, :3]
        translations_mm[i] = H[:3, 3] + (R_i - np.eye(3)) @ com
        rotations_deg[i] = np.degrees(_Rot.from_matrix(R_i).as_euler("xyz"))

    enc_info = r1.get("encoding_pose_bias_mm_rad")
    beta_levels = None
    est_levels = [k for k in ks[1:] if layout[k]["beta_estimable"]]
    if enc_info is not None and est_levels:
        dY = np.asarray(enc_info["delta_Y_mm_rad"], dtype=float)
        by = {int(k): np.mean(dY[levels == k], axis=0) - np.mean(dY[levels == 0], axis=0) for k in est_levels}
        beta_levels = {"method": "joint_in_optimizer_level_columns",
                       "offset_mm_rad_by_group": {k: v.tolist() for k, v in by.items()},
                       "offset_mm_by_group": {k: float(np.linalg.norm(v[:3])) for k, v in by.items()},
                       "offset_deg_by_group": {k: float(np.degrees(np.linalg.norm(v[3:]))) for k, v in by.items()},
                       "not_identifiable_groups": [k for k in ks[1:] if k not in est_levels]}
    pe_affine = None
    if pe1 is not None:
        p_unit = np.asarray(design.pe_axis, dtype=np.float64) / np.linalg.norm(design.pe_axis)
        a_all = np.asarray(pe1["a"], dtype=float)
        pe_affine = {"axis": [float(x) for x in p_unit], "coefficients_by_group": [pe1.get("coefficients")],
                     "a": a_all, "jacobian": jac, "shift_mm": a_all[:, 0].copy()}

    out = GroupedMotionCorrectionResult()
    out.update(motion_corrected=motion_corrected, fd=fd, fd_raw=fd_raw, translations_mm=translations_mm, rotations_deg=rotations_deg,
               nuisance=None, pe_affine=pe_affine, pe_b0_shift_mm=None if pe_affine is None else pe_affine["shift_mm"].copy(),
               reference_modes=["joint: corrected level means"],
               masked_metric=sample_mask_fn is not None, bias=[r1.get("bias")], encoding_pose_bias_mm_rad=[enc_info],
               cross_group_offset=beta_levels, group_offset_fd=None, pe_pseudomotion_debias=r1.get("pe_pseudomotion_debias"),
               frame_converged=(np.asarray(r1["convergence"]["frame_converged"], dtype=bool) if r1.get("convergence") else np.ones(T, dtype=bool)),
               cross_converged=list(h0.get("cross_converged") or []), cross_link=list(h0.get("cross_link") or []),
               fwdtransforms=chains, transform_chains=(list(r1_chains) if r1_chains is not None else None),
               group_results=[r1], group_indices=[np.arange(T)], group_means=[ref_level[int(k)] for k in sorted(ref_level)],
               cross_registrations=h0.get("cross_registrations"), preset=kw0.get("preset"), h0=h0)
    attach_band_limited_fd(out, image, translations_mm, rotations_deg, tr_s=kwargs.get("tr"), radius=fd_radius, fd_method="jenkinson", center_of_mass=com)
    out = _normalized(out, design, engine_name, ("motion_correct_grouped(identity links) + motion_correction(design in the metric, prior)" if projected
                                                 else "motion_correct_grouped(H0 links) + motion_correction(per-frame refs, D_t, prior)"))
    if projected:
        out["design_model"] = (r1.get("convergence") or {}).get("design_model") if isinstance(r1.get("convergence"), dict) else None
        out["design_model"] = out["design_model"] or r1.get("design_model")
    out["prior"] = r1.get("prior")   # the prior record (weight, form, scale log) for both engines
    out["frame_gain"] = r1.get("frame_gain")
    out["design"].update(layout=layout, links=list(h0.get("cross_link") or []), beta=("metric" if projected else "columns"), beta_dropped=dropped,
                         columns=(([f"intercept x {design.n_levels}"] + ([f"l2 x shells ({D_metric.shape[1] - design.n_levels} cols)"] if D_metric.shape[1] > design.n_levels else [])) if projected
                                  else [f"level{k}" for k in est_levels] + ([f"l2 x {design.n_levels - 1} shells"] if (enc is not None and design.name == "shells" and enc.shape[1] > len(est_levels)) else [])
                                  + ([f"custom x {enc.shape[1] - len(est_levels)}"] if (enc is not None and design.name == "custom" and enc.shape[1] > len(est_levels)) else [])),
                         n_columns=0 if enc is None else int(enc.shape[1]), surround_weight=lam, surround_delta_mm=float(surround_delta_mm),
                         surround_form=str(surround_form),
                         beta_levels=beta_levels, beta_levels_estimable=beta_levels is not None)
    return out


ENGINES = {"dispatch": _dispatch, "unified": _unified, "joint": _joint, "projected": _projected}


def motion_correct_design(image, design: Design, *, engine: str = "joint", **kwargs) -> dict:
    """Motion correction of a 4-D series under an acquisition :class:`Design` (``make_design``).

    ``engine="joint"`` (the default since 6.30.0; the gated solver with the per-modality prior) or ``"projected"``,
    ``"unified"``, ``"dispatch"`` (the legacy per-modality calls).

    Returns the underlying result (``motion_corrected``, ``fwdtransforms``, ``fd``, ...) plus ``design`` (name, engine,
    the call made, levels). ``kwargs`` go to that call (``device``, ``outprefix``, ``sample_seed``, ...)."""
    if engine not in ENGINES:
        raise ValueError(f"unknown engine {engine!r}; available: {sorted(ENGINES)}")
    T = int(image.shape[-1])
    if design.n_frames != T:
        raise ValueError(f"design {design.name!r} has {design.n_frames} frames, the series {T}")
    return ENGINES[engine](image, design, **kwargs)
