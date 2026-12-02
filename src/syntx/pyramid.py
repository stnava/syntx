"""
Multi-resolution image pyramids: THE pyramid of syntx (``plan_levels`` + ``build_pyramid``), one planner, one smoother, one
floor rule and one spacing / coordinate bookkeeping for every model. The contract is ``docs/PYRAMID.md`` (Section 12 is the
design); the evidence behind the defaults is ``docs/PYRAMID_EVIDENCE.md``.

``plan_levels``      pure-Python planner (no torch, no numpy arrays): per level the target shape, working spacing, per-axis
                     factor ``f`` and offset ``off`` (index j on axis i sits at full-resolution continuous index
                     ``j * f + off``), the per-axis operator and the planned smoothing. The torch and the JAX operators
                     execute the same plan.
``build_pyramid``    torch operators; returns ``Level`` objects (tensor, f, off, spacing, shape, optional valid mask and mask
                     tensor, physical-coordinate helper).
``build_pyramid_jax`` the same plan on JAX arrays (jax is optional and imported lazily).
``warp_to_moving_norm``, ``level_spacing``, ``cfl_shrink_ratio``  shared helpers.
``cap_ants_image``   the ANTs-image wrapper behind ``imaging_utils.cap_resolution_for_registration``.
Presets (``PRESETS``): ``mm_iso`` (cell-aligned, area average: rigid / affine / motion), ``mm_iso_margin``, ``deformable``
(corner-aligned, anti-aliased Gaussian + linear, native grid at level 1, floor 16: syn / syngs / tvf / greedy / tvf_adj and the
JAX models). The only difference between them is the grid convention of the field the model estimates (``align_corners``).
"""
import math
from dataclasses import dataclass, field, replace
from typing import Any, List, Optional, Sequence, Tuple, Union

import numpy as np
import torch


# =====================================================================================================================
# The central pyramid
# =====================================================================================================================
MIN_VOXELS_PER_AXIS = 16
"""THE minimum-voxel floor constant (greedy's former value, ``imaging_utils.DEFAULT_MIN_VOXELS_PER_AXIS``). The ``deformable`` preset
applies it; ``mm_iso`` leaves the policy floor to the caller (the affine solver clamps its own coarsest level to 8 finest voxels)."""

HARD_MIN_VOXELS = 2
"""Structural minimum, never tunable: no level of an axis that has >= 2 samples ever has fewer than 2 (never 0 or 1), and no
call raises on a thin axis. An input axis of 1 sample (a 2-D slice stored as 3-D) passes through unchanged."""

ANISOTROPY_RATIO = 1.25     # same threshold as robust_affine.ANISOTROPY_RESAMPLE_RATIO: max / min spacing above it = anisotropic
_EPS = 1e-6


class PyramidLevelError(RuntimeError):
    """A requested level cannot be built (invalid policy, levels, sigma or geometry); never a silent fallback."""


@dataclass(frozen=True)
class PyramidPolicy:
    """How a level grid is planned (see ``PRESETS``). Every field is a parameter of the ONE planner, not a separate code path."""
    name: str
    align_corners: bool             # grid convention of the estimated field: True corner-aligned (f = (N-1)/(n-1), off 0; linear after an
                                    # anti-aliasing Gaussian), False cell-aligned (f = N/n, off = (f-1)/2; area average)
    resample_finer: bool            # an axis that is not coarsened is resampled to the target (True: isotropic grid, affine) or kept native
                                    # (False: the level-1 grid is exactly the native grid, a warp field lives on it)
    floor: Optional[int]            # default per-axis minimum voxels (None: HARD_MIN_VOXELS only)
    margin: int = 0                 # valid-region margin (native slices) for an anisotropic image


PRESETS = {
    # rigid / affine / motion: millimetre-isotropic cell-aligned grid, centroid-exact area average on coarser axes, linear on finer
    'mm_iso': PyramidPolicy('mm_iso', False, True, None),
    # mm_iso + one-slice valid-region margin on an anisotropic image (the FIXED image of rigid / affine / motion)
    'mm_iso_margin': PyramidPolicy('mm_iso_margin', False, True, None, margin=1),
    # deformable models: the same millimetre target, corner-aligned grid whose spacing is (N-1)/(n-1) per axis, anti-aliased Gaussian
    # (sigma = 0.5 x the axis's coarsening factor) + linear, native grid at level 1, 16-voxel floor
    'deformable': PyramidPolicy('deformable', True, False, MIN_VOXELS_PER_AXIS),
}
DEFAULT_POLICY = 'mm_iso'


def get_policy(policy: Union[str, PyramidPolicy]) -> PyramidPolicy:
    if isinstance(policy, PyramidPolicy):
        return policy
    if policy not in PRESETS:
        raise PyramidLevelError(f"unknown pyramid policy {policy!r}; presets: {sorted(PRESETS)}")
    return PRESETS[policy]


@dataclass(frozen=True)
class LevelPlan:
    """One planned level (all pure Python). Tuples in the order of their name: ``shape_zyx`` is tensor order, the rest ANTs (x, y, z)."""
    level: float
    shape_zyx: Tuple[int, ...]
    spacing_xyz: Tuple[float, ...]            # working spacing = f * native spacing
    f_xyz: Tuple[float, ...]                  # full-res voxels per working voxel; working index j <-> full-res index j*f + off
    off_xyz: Tuple[float, ...]
    modes_xyz: Tuple[str, ...]                # per axis: 'identity' | 'area' | 'linear'
    sigma_vox_zyx: Tuple[float, ...]          # planned smoothing before the resampling, native voxels per axis (0 = none)
    native_shape_zyx: Tuple[int, ...]
    native_spacing_xyz: Tuple[float, ...]
    is_identity: bool = False

    @property
    def shape_xyz(self):
        return tuple(self.shape_zyx[::-1])


def _eff_floor(floor: Optional[int]) -> int:
    fl = HARD_MIN_VOXELS if floor is None else int(floor)
    if fl < HARD_MIN_VOXELS:
        raise PyramidLevelError(f"floor must be >= {HARD_MIN_VOXELS} (the structural minimum), got {floor}")
    return fl


def _norm_levels(levels) -> List[float]:
    try:
        lv = [float(x) for x in levels]
    except TypeError:
        raise PyramidLevelError(f"levels must be a sequence of numbers >= 1, got {levels!r}")
    if len(lv) == 0 or any(not (x >= 1.0) for x in lv):
        raise PyramidLevelError(f"levels must be a non-empty sequence of numbers >= 1, got {list(levels)!r}")
    return lv


def _snap(x: float) -> float:
    r = round(x)
    return float(r) if abs(x - r) < 1e-9 else x


def _plan_axes(n_xyz, sp, t, floor_eff, align_corners, resample_finer, centre_to_centre=True):
    """Per axis (n, spacing, target mm) -> (m, f, off, mode). Never below min(floor, n) voxels (a thin axis keeps its native sampling).

    ``align_corners``: the first and last samples stay on the first and last native samples, ``m = round((n - 1) s / t) + 1``,
    ``f = (n - 1) / (m - 1)``, ``off = 0`` (the grid spacing is exactly ``s (n - 1) / (m - 1)``, ``level_spacing``), linear operator.
    Cell-aligned: the working voxel extents tile the field of view, ``m = round(n s / t)``, ``f = n / m``, ``off = (f - 1) / 2``, area
    average. An axis that is not coarsened (``t <= s``) is resampled by centre-to-centre linear interpolation when ``resample_finer``
    (``centre_to_centre=False`` keeps the cell-aligned rule there too), and left as it is otherwise."""
    out = []
    for n, s in zip(n_xyz, sp):
        if n < HARD_MIN_VOXELS:                                   # a single sample: nothing to resample
            out.append((n, 1.0, 0.0, 'identity')); continue
        coarser = t > s * (1.0 + _EPS)
        if not coarser and not resample_finer:
            out.append((n, 1.0, 0.0, 'identity')); continue
        if align_corners or (not coarser and centre_to_centre):
            m = max(max(2, int(round((n - 1) * s / t)) + 1), min(floor_eff, n))
            f = (n - 1.0) / (m - 1.0); off = 0.0; mode = 'linear'
        else:                                                      # cell-aligned: the voxel extents tile the field of view
            m = max(max(1, int(round(n * s / t))), min(floor_eff, n))
            f = n / m; off = (f - 1.0) / 2.0
            mode = 'area' if f > 1.0 else 'linear'
        if m == n and abs(f - 1.0) < 1e-12:
            out.append((n, 1.0, 0.0, 'identity')); continue
        out.append((m, f, off, mode))
    return out


def plan_levels(shape_zyx: Sequence[int], spacing_xyz: Sequence[float], levels: Sequence[float],
                policy: Union[str, PyramidPolicy] = DEFAULT_POLICY, floor: Optional[int] = None,
                sigma=None, sigma_mode: str = 'voxel', max_voxels: Optional[int] = None,
                reference_spacing_xyz: Optional[Sequence[float]] = None, centre_to_centre: bool = True,
                align_corners: Optional[bool] = None, n_out_xyz: Optional[Sequence[int]] = None) -> List[LevelPlan]:
    """Plan every level of a pyramid (pure Python, shared by the torch and the JAX operators).

    Parameters
    ----------
    shape_zyx : spatial shape of the full-resolution image in TENSOR order (z, y, x).
    spacing_xyz : voxel spacing in ANTs order (x, y, z); ``len`` must equal ``len(shape_zyx)``.
    levels : shrink factors >= 1 (``[8, 4, 2, 1]``): level L has the working spacing L x (finest spacing of
        ``reference_spacing_xyz`` or of the image), never below the image's own finest spacing, isotropic in millimetres. For an
        isotropic image this is a shrink by L on every axis.
    policy : a preset name of ``PRESETS`` or a ``PyramidPolicy``.
    floor : per-axis minimum voxels (default: the policy's). Raised to at least ``HARD_MIN_VOXELS``; an axis shorter than the floor
        keeps its native sampling. Never 0 or 1 voxel.
    sigma : None (default rule: sigma = 0.5 x the axis's coarsening factor, native voxels, on every axis that is resampled by the
        linear operator and coarsened; the area average needs none), a float, or a per-level sequence; units ``sigma_mode`` ('voxel' =
        native voxels, 'physical' = mm, converted per axis with the image's own spacing). Sigmas <= 0 are skipped (no NaN) and an
        axis that is not coarsened is never smoothed.
    max_voxels : raise the target spacing just enough to keep the level within this many voxels.
    reference_spacing_xyz : the finest-spacing reference (the FIXED image's spacing) when planning a moving image on its own grid.
    centre_to_centre : cell-aligned policies: False keeps the cell-aligned (area) convention on the finer axes too.
    align_corners : grid convention of the estimated field (default: the policy's), see ``PyramidPolicy``.
    n_out_xyz : one level only: force the output size per axis (x, y, z). Every axis is then cell-aligned
        (``f = n / m``, ``off = (f - 1) / 2``): two images of different native grids that must land on ONE voxel-extent grid
        (the phase-correlation downsampler of the affine solver) pass the same sizes.
    """
    pol = get_policy(policy)
    if spacing_xyz is None:
        raise ValueError("plan_levels: 'spacing_xyz' is required and cannot be None")
    n_zyx = tuple(int(x) for x in shape_zyx)
    sp = tuple(float(x) for x in spacing_xyz)
    dim = len(n_zyx)
    if dim not in (2, 3) or len(sp) != dim:
        raise PyramidLevelError(f"need 2 or 3 spatial axes with one spacing each, got shape {n_zyx} and spacing {sp}")
    if any(n < 1 for n in n_zyx) or any(not (s > 0) for s in sp):
        raise PyramidLevelError(f"shape must be >= 1 and spacing > 0, got shape {n_zyx}, spacing {sp}")
    if sigma_mode not in ('voxel', 'physical'):
        raise PyramidLevelError(f"sigma_mode must be 'voxel' or 'physical', got {sigma_mode!r}")
    ac = pol.align_corners if align_corners is None else bool(align_corners)
    lv = _norm_levels(levels)
    if n_out_xyz is not None and (len(lv) != 1 or len(n_out_xyz) != dim or any(int(x) < 1 for x in n_out_xyz)):
        raise PyramidLevelError("n_out_xyz needs exactly one level and one size >= 1 per axis")
    fl = floor if floor is not None else pol.floor
    floor_eff = _eff_floor(fl)
    if sigma is not None and not isinstance(sigma, (int, float)):
        sigma = [float(x) for x in sigma]
        if len(sigma) != len(lv):
            raise PyramidLevelError(f"sigma has {len(sigma)} entries for {len(lv)} levels")
    n_xyz = n_zyx[::-1]
    ref = tuple(float(x) for x in reference_spacing_xyz) if reference_spacing_xyz is not None else sp
    if len(ref) != dim:
        raise PyramidLevelError("reference_spacing_xyz must have one entry per axis")
    plans = []
    for li, L in enumerate(lv):
        # ---- grid -------------------------------------------------------------------------------------------------
        t = max(L * min(ref), min(sp))
        axes = _plan_axes(n_xyz, sp, t, floor_eff, ac, pol.resample_finer, centre_to_centre)
        nvox = float(np.prod([a[0] for a in axes]))
        if max_voxels is not None and nvox > max_voxels:
            axes = _plan_axes(n_xyz, sp, t * (nvox / max_voxels) ** (1.0 / dim), floor_eff, ac, pol.resample_finer, centre_to_centre)
        if n_out_xyz is not None:
            axes = []
            for n, m in zip(n_xyz, (int(x) for x in n_out_xyz)):
                if n < HARD_MIN_VOXELS or m == n:
                    axes.append((n, 1.0, 0.0, 'identity')); continue
                f = n / m
                axes.append((m, f, (f - 1.0) / 2.0, 'area' if f > 1.0 else 'linear'))
        m_xyz = tuple(a[0] for a in axes); f_xyz = tuple(a[1] for a in axes)
        off_xyz = tuple(a[2] for a in axes); modes = tuple(a[3] for a in axes)
        # ---- smoothing --------------------------------------------------------------------------------------------
        if sigma is None:
            sig_xyz = [0.5 * f if (md == 'linear' and f > 1.0 + _EPS) else 0.0 for f, md in zip(f_xyz, modes)]
        else:
            sv = float(sigma if isinstance(sigma, (int, float)) else sigma[li])
            if sv < 0 or not math.isfinite(sv):
                raise PyramidLevelError(f"sigma must be finite and >= 0, got {sv}")
            sig_xyz = [sv / s for s in sp] if sigma_mode == 'physical' else [sv] * dim
        # an axis that is not coarsened is never smoothed
        sig_zyx = [sg if (f > 1.0 + _EPS and sg > 0) else 0.0 for sg, f in zip(sig_xyz, f_xyz)][::-1]
        plans.append(LevelPlan(
            level=L, shape_zyx=tuple(m_xyz[::-1]), spacing_xyz=tuple(f * s for f, s in zip(f_xyz, sp)),
            f_xyz=f_xyz, off_xyz=off_xyz, modes_xyz=modes, sigma_vox_zyx=tuple(sig_zyx),
            native_shape_zyx=n_zyx, native_spacing_xyz=sp, is_identity=all(md == 'identity' for md in modes)))
    return plans


def plan_resample(shape_zyx: Sequence[int], spacing_xyz: Sequence[float], target_mm: float, floor: Optional[int] = MIN_VOXELS_PER_AXIS) -> LevelPlan:
    """Plan ONE linear resample onto an isotropic grid of spacing ``target_mm`` that keeps the image origin (voxel j at
    ``origin + j * target``, i.e. ``f = target / spacing``, ``off = 0``), the grid of ``ants.resample_image``. The voxel count is
    ``floor(n * spacing / target + 0.5)`` (as ANTs), raised on an axis shorter than ``floor`` to ``min(floor, n)`` samples: a thin
    axis keeps at least its native sampling and is never collapsed. Working spacing is ``target`` on every axis whose count is
    unchanged by the floor, ``n * spacing / m`` where the floor bound."""
    n_zyx = tuple(int(x) for x in shape_zyx); sp = tuple(float(x) for x in spacing_xyz)
    if not (target_mm > 0):
        raise PyramidLevelError(f"target_mm must be > 0, got {target_mm}")
    fl = _eff_floor(floor)
    axes = []
    for n, s in zip(n_zyx[::-1], sp):
        if n < HARD_MIN_VOXELS:
            axes.append((n, 1.0, 0.0, 'identity')); continue
        m = int(math.floor(n * s / target_mm + 0.5))
        floored = m < min(fl, n)
        m = max(m, min(fl, n), HARD_MIN_VOXELS)
        f = (target_mm / s) if not floored else (n * s / m) / s
        if m == n and abs(f - 1.0) < 1e-9:
            axes.append((n, 1.0, 0.0, 'identity')); continue
        axes.append((m, f, 0.0, 'linear'))
    f_xyz = tuple(a[1] for a in axes)
    return LevelPlan(level=target_mm, shape_zyx=tuple(a[0] for a in axes)[::-1], spacing_xyz=tuple(f * s for f, s in zip(f_xyz, sp)),
                     f_xyz=f_xyz, off_xyz=tuple(a[2] for a in axes), modes_xyz=tuple(a[3] for a in axes),
                     sigma_vox_zyx=(0.0,) * len(n_zyx), native_shape_zyx=n_zyx, native_spacing_xyz=sp,
                     is_identity=all(a[3] == 'identity' for a in axes))


# ---------------------------------------------------------------------------------------------- 1-D weights (numpy)
def area_matrix(n_old: int, n_new: int, f: float) -> np.ndarray:
    """(n_new, n_old) centroid-exact area-average weights; ``f = n_old / n_new > 1``; rows sum to 1.

    Working voxel j averages the full-resolution window [j f, (j + 1) f) (cell coordinates). The plain overlap-weighted box
    (the one of ``robust_affine._axis_resample_matrix``) is exact for an integer ``f`` but with fractional end weights the centroid
    of its staircase is not the window centre, a bias of up to ~0.06 working voxel. Here the two end-voxel weights are solved so
    the row has the same total weight (``f``) AND its centroid is exactly the window centre ``j f + (f - 1) / 2``; interior
    weights stay 1. For an integer ``f`` the end weights come out 1 and the matrix is the old one exactly. A row whose solved
    end weight is negative raises ``PyramidLevelError`` (it does not clamp).
    """
    W = np.zeros((n_new, n_old), dtype=np.float64)
    for j in range(n_new):
        lo, hi = _snap(j * f), _snap(min((j + 1) * f, float(n_old)))
        iL, iR = int(math.floor(lo)), int(math.ceil(hi)) - 1
        if iR <= iL:                                  # window inside one voxel (f < 1): not an area average
            raise PyramidLevelError(f"area_matrix needs f > 1, got f={f}")
        k = iR - iL - 1
        c = 0.5 * (lo + hi) - 0.5
        wL = ((f - k) * iR - f * c + k * (iL + iR) / 2.0) / (iR - iL)
        wR = (f - k) - wL
        if wL < -1e-9 or wR < -1e-9:
            raise PyramidLevelError(f"area_matrix: negative end weight at row {j} (f={f}, wL={wL}, wR={wR})")
        W[j, iL] = max(wL, 0.0); W[j, iR] = max(wR, 0.0)
        if k > 0:
            W[j, iL + 1:iR] = 1.0
        W[j] /= W[j].sum()
    return W


def linear_matrix(n_old: int, n_new: int, f: float, off: float) -> np.ndarray:
    """(n_new, n_old) linear interpolation of a signal sampled at centres to the positions ``j f + off`` (clamped to [0, n_old - 1])."""
    W = np.zeros((n_new, n_old), dtype=np.float64)
    for j in range(n_new):
        c = min(max(j * f + off, 0.0), n_old - 1.0)
        i0 = int(math.floor(c)); i1 = min(i0 + 1, n_old - 1); w1 = c - i0
        W[j, i0] += 1.0 - w1
        W[j, i1] += w1
    return W


def axis_weights(mode: str, n_old: int, n_new: int, f: float, off: float) -> np.ndarray:
    if mode == 'area':
        return area_matrix(n_old, n_new, f)
    if mode == 'linear':
        return linear_matrix(n_old, n_new, f, off)
    raise PyramidLevelError(f"no weights for axis mode {mode!r}")


# ---------------------------------------------------------------------------------------------- Level object
@dataclass
class Level:
    """One pyramid level. ``tensor`` is ``(B, C, *shape)``; the geometry fields are in ANTs (x, y, z) order."""
    level: float
    tensor: Any
    shape: Tuple[int, ...]                    # tensor (z, y, x) order
    spacing: Tuple[float, ...]                # working spacing, mm
    f: Tuple[float, ...]
    off: Tuple[float, ...]
    native_shape: Tuple[int, ...]             # tensor order
    native_spacing: Tuple[float, ...]
    origin: Tuple[float, ...]
    direction: Tuple[Tuple[float, ...], ...]
    plan: LevelPlan
    valid: Any = None                         # bool (1, 1, *shape) selecting samples that enter the metric, or None
    mask: Any = None                          # the mask tensor on this level grid (not thresholded), or None
    _warp_cache: dict = field(default_factory=dict, repr=False, compare=False)

    def full_res_index(self, idx_xyz) -> np.ndarray:
        """Working continuous index (..., dim) in x, y, z order -> full-resolution continuous index ``j f + off``."""
        return np.asarray(idx_xyz, dtype=np.float64) * np.asarray(self.f) + np.asarray(self.off)

    def physical_coordinates(self, idx_xyz=None) -> np.ndarray:
        """Physical (x, y, z) coordinates (float64 numpy) of working indices ``idx_xyz`` (..., dim; default every voxel, shape
        ``(*shape_zyx, dim)``): ``origin + direction @ ((j f + off) * native_spacing)``."""
        if idx_xyz is None:
            ax = [np.arange(n, dtype=np.float64) for n in self.shape]
            mesh = np.meshgrid(*ax, indexing='ij')
            idx_xyz = np.stack(mesh[::-1], axis=-1)
        full = self.full_res_index(idx_xyz) * np.asarray(self.native_spacing)
        return np.asarray(self.origin) + full @ np.asarray(self.direction, dtype=np.float64).T


def _geometry(dim, origin, direction):
    o = tuple(float(x) for x in origin) if origin is not None else (0.0,) * dim
    d = np.asarray(direction, dtype=np.float64).reshape(dim, dim) if direction is not None else np.eye(dim)
    if len(o) != dim:
        raise PyramidLevelError(f"origin needs {dim} entries, got {len(o)}")
    return o, tuple(tuple(float(x) for x in row) for row in d)


_PREBUILD_WARP_CONST_CACHE: dict[tuple, tuple[torch.Tensor, ...]] = {}
_PYRAMID_AXIS_WEIGHT_CACHE: dict[tuple, torch.Tensor] = {}


def prebuild_warp(origin, direction, native_spacing, f, off, shape_zyx, device=None, dtype=torch.float32):
    """Closure ``y_phys (..., dim) -> normalised grid_sample coordinates`` (``align_corners=True``) of a working tensor of shape
    ``shape_zyx`` whose index j sits at full-resolution continuous index ``j f + off`` on the native grid
    (``origin``, ``direction``, ``native_spacing``; ANTs x, y, z order): ``y_vox = (y - origin) @ inv(direction).T / spacing``;
    ``j = (y_vox - off) / f``; ``2 j / (shape_xyz - 1) - 1``. The constants (the matrix inverse, the tensors) are built ONCE here,
    so a solver that calls it thousands of times pays only the arithmetic (building them per call was a 44 percent slowdown)."""
    dim = len(f)
    dev_obj = torch.device("cpu") if device is None else (device if isinstance(device, torch.device) else torch.device(device))
    o_tup = tuple(float(x) for x in origin)
    sp_tup = tuple(float(x) for x in native_spacing)
    f_tup = tuple(float(x) for x in f)
    off_tup = tuple(float(x) for x in off)
    sh_tup = tuple(int(x) for x in shape_zyx)
    dir_arr = np.asarray(direction, dtype=np.float64).reshape(dim, dim)
    cache_key = (o_tup, sp_tup, f_tup, off_tup, sh_tup, dir_arr.tobytes(), str(dev_obj), dtype)
    consts = _PREBUILD_WARP_CONST_CACHE.get(cache_key)
    if consts is None:
        dir_inv_t_np = np.linalg.inv(dir_arr).T
        den_np = np.asarray(sh_tup[::-1], dtype=np.float64) - 1.0
        sp_np = np.asarray(sp_tup, dtype=np.float64)
        f_np = np.asarray(f_tup, dtype=np.float64)
        off_np = np.asarray(off_tup, dtype=np.float64)
        np_dt = np.float64 if dtype == torch.float64 else (np.float16 if dtype == torch.float16 else np.float32)
        if np.all(den_np > 0.0) and np.all(sp_np > 0.0) and np.all(f_np > 0.0):
            fd_np = f_np * den_np
            m_lin_np = dir_inv_t_np * (2.0 / (sp_np * fd_np))[None, :]
            b_lin_np = -2.0 * (off_np / fd_np) - 1.0
            rows_np = np.vstack([
                m_lin_np,
                np.asarray(o_tup, dtype=np.float64)[None, :],
                b_lin_np[None, :],
            ])
            packed = torch.as_tensor(rows_np.astype(np_dt, copy=False), dtype=dtype, device=dev_obj)
            consts = ("fused", packed[:dim], packed[dim], packed[dim + 1])
        else:
            rows_np = np.vstack([
                dir_inv_t_np,
                np.asarray(o_tup, dtype=np.float64)[None, :],
                sp_np[None, :],
                f_np[None, :],
                off_np[None, :],
                den_np[None, :],
            ])
            packed = torch.as_tensor(rows_np.astype(np_dt, copy=False), dtype=dtype, device=dev_obj)
            consts = ("legacy", packed[:dim], packed[dim], packed[dim + 1], packed[dim + 2], packed[dim + 3], packed[dim + 4])
        if len(_PREBUILD_WARP_CONST_CACHE) >= 128:
            _PREBUILD_WARP_CONST_CACHE.pop(next(iter(_PREBUILD_WARP_CONST_CACHE)))
        _PREBUILD_WARP_CONST_CACHE[cache_key] = consts
    if consts[0] == "fused":
        _, m_lin, o, b_lin = consts

        def warp(y_phys):
            return (y_phys - o) @ m_lin + b_lin

        return warp
    _, dir_inv_t, o, sp, ff, oo, den = consts

    def warp(y_phys):
        y_vox = (y_phys - o) @ dir_inv_t / sp
        return 2.0 * (((y_vox - oo) / ff) / den) - 1.0
    return warp


def warp_to_moving_norm(y_phys, level: Level):
    """Physical points ``y_phys (..., dim)`` (x, y, z) -> normalised ``grid_sample`` coordinates of the tensor of ``level`` (a
    possibly differently built moving-image level; a ``Level`` of a native image has ``f = 1``, ``off = 0``). The constants are
    cached on the ``Level`` per (device, dtype) (see ``prebuild_warp``); this is the one implementation for the solvers."""
    key = (str(y_phys.device), y_phys.dtype)
    fn = level._warp_cache.get(key)
    if fn is None:
        fn = level._warp_cache[key] = prebuild_warp(level.origin, level.direction, level.native_spacing, level.f, level.off,
                                                    level.shape, y_phys.device, y_phys.dtype)
    return fn(y_phys)


def level_spacing(spacing_xyz, orig_shape_zyx, curr_shape_zyx, align_corners: bool = True):
    """ITK (x, y, z)-order spacing of a resampled grid that spans the same box as the native one. Corner-aligned (default, the grid of
    every deformable level): ``sp * (n_orig - 1) / (n_curr - 1)`` per axis; cell-aligned: ``sp * n_orig / n_curr``. It equals
    ``Level.spacing`` of the same level (a one-sample axis keeps ``sp``). The one implementation of this bookkeeping."""
    if align_corners:
        return [float(sp) * (float(o - 1) / float(c - 1)) if c > 1 else float(sp)
                for sp, o, c in zip(spacing_xyz, reversed(tuple(orig_shape_zyx)), reversed(tuple(curr_shape_zyx)))]
    return [float(sp) * (float(o) / float(c)) for sp, o, c in zip(spacing_xyz, reversed(tuple(orig_shape_zyx)), reversed(tuple(curr_shape_zyx)))]


def cfl_shrink_ratio(level_spacing_xyz, finest_spacing_xyz) -> float:
    """Resolution ratio of a level against the finest one for the CFL step: the MINIMUM over axes of ``finest spacing / level spacing``
    (the most coarsened axis limits the step; 1 at the finest level; never read from one axis only)."""
    return float(min(float(f) / float(c) for f, c in zip(finest_spacing_xyz, level_spacing_xyz)))


def valid_region(plan: LevelPlan, margin: int, device=None):
    """Bool ``(1, 1, *shape)`` tensor, False where a working sample's centre lies within ``margin`` native slices of either end of the
    thick axis (``c < margin`` or ``c > n - 1 - margin``, ``c = j f + off``). None for an (almost) isotropic image or ``margin <= 0``."""
    sp = plan.native_spacing_xyz
    if margin <= 0 or max(sp) / min(sp) <= ANISOTROPY_RATIO:
        return None
    a = int(np.argmax(sp))
    n = int(plan.native_shape_zyx[::-1][a])
    if n < 2 * margin + 2:
        return None
    j = torch.arange(int(plan.shape_zyx[::-1][a]), dtype=torch.float64)
    c = j * float(plan.f_xyz[a]) + float(plan.off_xyz[a])
    ok = (c >= margin - 1e-6) & (c <= n - 1 - margin + 1e-6)
    shape = [1] * (2 + len(plan.shape_zyx)); shape[2 + (len(plan.shape_zyx) - 1 - a)] = -1
    full = torch.ones(1, 1, *plan.shape_zyx, dtype=torch.bool)
    return (full & ok.reshape(shape)).to(device) if device is not None else (full & ok.reshape(shape))


# ---------------------------------------------------------------------------------------------- torch operators
def _smooth_torch(x: torch.Tensor, sig_zyx) -> torch.Tensor:
    """Per-axis Gaussian of a channel-first tensor through ``core.smoothing.separable_gaussian_filter`` (replicate padding, axes with
    sigma <= 0 skipped): the one smoother of every pyramid."""
    if not any(s > 0 for s in sig_zyx):
        return x
    from .core.smoothing import separable_gaussian_filter
    return separable_gaussian_filter(x.movedim(1, -1), list(sig_zyx), kernel_type='bessel').movedim(-1, 1)


def _apply_torch(x: torch.Tensor, plan: LevelPlan) -> torch.Tensor:
    """Execute one planned level: smoothing, then one weight matrix per resampled axis (MPS-safe, no ``F.interpolate``)."""
    x = _smooth_torch(x, plan.sigma_vox_zyx)
    if plan.is_identity:
        return x
    out = x
    dev_str = str(out.device)
    dt = out.dtype
    for ax, (md, f, off, n_old, n_new) in enumerate(zip(plan.modes_xyz[::-1], plan.f_xyz[::-1], plan.off_xyz[::-1],
                                                        plan.native_shape_zyx, plan.shape_zyx), start=2):
        if md == 'identity':
            continue
        w_key = (md, int(n_old), int(n_new), round(float(f), 8), round(float(off), 8), dev_str, dt)
        w_t = _PYRAMID_AXIS_WEIGHT_CACHE.get(w_key)
        if w_t is None:
            np_dt = np.float64 if dt == torch.float64 else (np.float16 if dt == torch.float16 else np.float32)
            w_np_t = np.ascontiguousarray(axis_weights(md, n_old, n_new, f, off).T, dtype=np_dt)
            w_t = torch.as_tensor(w_np_t, dtype=dt, device=out.device)
            if len(_PYRAMID_AXIS_WEIGHT_CACHE) >= 256:
                _PYRAMID_AXIS_WEIGHT_CACHE.pop(next(iter(_PYRAMID_AXIS_WEIGHT_CACHE)))
            _PYRAMID_AXIS_WEIGHT_CACHE[w_key] = w_t
        out = torch.movedim(torch.movedim(out, ax, -1) @ w_t, -1, ax)
    return out.contiguous()


def _check_image(image, spacing):
    if not isinstance(image, torch.Tensor) or not image.is_floating_point():
        raise PyramidLevelError("image must be a floating-point torch tensor of shape (B, C, *spatial)")
    dim = image.dim() - 2
    if dim not in (2, 3):
        raise PyramidLevelError(f"image must be (B, C, *spatial) with 2 or 3 spatial axes, got shape {tuple(image.shape)}")
    if len(spacing) != dim:
        raise PyramidLevelError(f"spacing needs {dim} entries (x, y, z), got {len(spacing)}")
    return dim


def build_pyramid(image: torch.Tensor, spacing: Sequence[float], levels: Sequence[float],
                  policy: Union[str, PyramidPolicy] = DEFAULT_POLICY, sigma=None, sigma_mode: str = 'voxel',
                  floor: Optional[int] = None, mask: Optional[torch.Tensor] = None,
                  origin: Optional[Sequence[float]] = None, direction=None, align_corners: Optional[bool] = None,
                  max_voxels: Optional[int] = None, reference_spacing: Optional[Sequence[float]] = None,
                  valid_margin: Optional[int] = None, centre_to_centre: bool = True,
                  n_out_xyz: Optional[Sequence[int]] = None) -> List[Level]:
    """Build the pyramid of ``image`` ``(B, C, *spatial)`` (torch order z, y, x) with ``spacing`` in ANTs (x, y, z) order.

    ``policy`` is a preset name (``PRESETS``: ``mm_iso`` default, ``mm_iso_margin``, ``deformable``) or a ``PyramidPolicy``; ``sigma`` / ``sigma_mode`` / ``floor`` / ``max_voxels`` / ``centre_to_centre`` as in
    ``plan_levels`` (a per-axis sigma is computed from THIS image's own shape and spacing, so a moving image on its own grid gets its
    own sigma and size; pass the fixed image's spacing as ``reference_spacing`` to share the millimetre target). ``mask`` ``(B', C',
    *spatial)`` on the same grid goes through the same smoothing and operator (a float tensor: threshold it yourself; never nearest).
    ``valid_margin`` (native slices; default the policy's) fills ``Level.valid`` for an anisotropic image: use it for the FIXED image only.
    ``origin`` / ``direction`` (ANTs convention, default zeros / identity) feed ``Level.physical_coordinates`` and ``warp_to_moving_norm``.
    A level that is the identity returns ``image`` itself (shared storage).
    """
    if spacing is None:
        raise ValueError("build_pyramid: 'spacing' is required and cannot be None")
    spacing = tuple(float(x) for x in spacing)
    dim = _check_image(image, spacing)
    pol = get_policy(policy)
    shape_zyx = tuple(image.shape[2:])
    plans = plan_levels(shape_zyx, spacing, levels, pol, floor=floor, sigma=sigma, sigma_mode=sigma_mode, max_voxels=max_voxels,
                        reference_spacing_xyz=reference_spacing, centre_to_centre=centre_to_centre, align_corners=align_corners,
                        n_out_xyz=n_out_xyz)
    mg = pol.margin if valid_margin is None else int(valid_margin)
    if mask is not None and (mask.dim() != image.dim() or tuple(mask.shape[2:]) != shape_zyx):
        raise PyramidLevelError(f"mask must share the image grid: image {tuple(image.shape)}, mask {tuple(mask.shape)}")
    o, d = _geometry(dim, origin, direction)
    out = []
    for p in plans:
        t = _apply_torch(image, p)
        m = _apply_torch(mask.to(image.dtype), p) if mask is not None else None
        out.append(Level(level=p.level, tensor=t, shape=p.shape_zyx, spacing=p.spacing_xyz, f=p.f_xyz, off=p.off_xyz,
                         native_shape=shape_zyx, native_spacing=spacing, origin=o, direction=d, plan=p,
                         valid=valid_region(p, mg, image.device), mask=m))
    return out


# ---------------------------------------------------------------------------------------------- JAX operators
def _import_jax():
    try:
        import jax
        import jax.numpy as jnp
    except ImportError as e:                                                    # pragma: no cover - environment dependent
        raise ImportError("build_pyramid_jax needs jax (an optional dependency of syntx): pip install jax") from e
    return jax, jnp


def _smooth_jax(x, sig_zyx):
    jax, jnp = _import_jax()
    from .core.smoothing import get_cached_gaussian_kernel_1d
    for i, sg in enumerate(sig_zyx):
        if sg <= 0:
            continue
        k = get_cached_gaussian_kernel_1d(sg, 'cpu', torch.float32).reshape(-1).numpy()
        r = len(k) // 2
        ax = 2 + i
        pads = [(0, 0)] * x.ndim; pads[ax] = (r, r)
        xp = jnp.pad(x, pads, mode='edge')
        n = x.shape[ax]
        acc = 0
        for t in range(len(k)):
            sl = [slice(None)] * x.ndim; sl[ax] = slice(t, t + n)
            acc = acc + float(k[t]) * xp[tuple(sl)]
        x = acc
    return x


def _apply_jax(x, plan: LevelPlan):
    _, jnp = _import_jax()
    x = _smooth_jax(x, plan.sigma_vox_zyx)
    if plan.is_identity:
        return x
    for ax, (md, f, off, n_old, n_new) in enumerate(zip(plan.modes_xyz[::-1], plan.f_xyz[::-1], plan.off_xyz[::-1],
                                                        plan.native_shape_zyx, plan.shape_zyx), start=2):
        if md == 'identity':
            continue
        W = jnp.asarray(axis_weights(md, n_old, n_new, f, off), dtype=x.dtype)
        x = jnp.moveaxis(jnp.moveaxis(x, ax, -1) @ W.T, -1, ax)
    return x


def build_pyramid_jax(image, spacing: Sequence[float], levels: Sequence[float], policy: Union[str, PyramidPolicy] = DEFAULT_POLICY,
                      sigma=None, sigma_mode: str = 'voxel', floor: Optional[int] = None, mask=None,
                      origin=None, direction=None, align_corners: Optional[bool] = None, max_voxels: Optional[int] = None,
                      reference_spacing=None, valid_margin: Optional[int] = None, centre_to_centre: bool = True) -> List[Level]:
    """``build_pyramid`` on a JAX array ``(B, C, *spatial)``: the SAME ``plan_levels`` plan, executed with jnp. Every operator is a
    separable weight matrix (area and linear interpolation both are), so results agree with the torch
    operators to float32 rounding.
    ``Level.valid`` is a torch bool tensor (a metric mask, not a JAX computation). jax is imported lazily; without it ``ImportError``."""
    _, jnp = _import_jax()
    if spacing is None:
        raise ValueError("build_pyramid_jax: 'spacing' is required and cannot be None")
    spacing = tuple(float(x) for x in spacing)
    if image.ndim not in (4, 5) or len(spacing) != image.ndim - 2:
        raise PyramidLevelError(f"image must be (B, C, *spatial) with 2 or 3 spatial axes and one spacing per axis, got {image.shape}")
    pol = get_policy(policy)
    shape_zyx = tuple(int(x) for x in image.shape[2:])
    plans = plan_levels(shape_zyx, spacing, levels, pol, floor=floor, sigma=sigma, sigma_mode=sigma_mode, max_voxels=max_voxels,
                        reference_spacing_xyz=reference_spacing, centre_to_centre=centre_to_centre, align_corners=align_corners)
    mg = pol.margin if valid_margin is None else int(valid_margin)
    o, d = _geometry(len(spacing), origin, direction)
    out = []
    for p in plans:
        t = _apply_jax(jnp.asarray(image), p)
        m = _apply_jax(jnp.asarray(mask, dtype=t.dtype), p) if mask is not None else None
        out.append(Level(level=p.level, tensor=t, shape=p.shape_zyx, spacing=p.spacing_xyz, f=p.f_xyz, off=p.off_xyz,
                         native_shape=shape_zyx, native_spacing=spacing, origin=o, direction=d, plan=p,
                         valid=valid_region(p, mg), mask=m))
    return out


# ---------------------------------------------------------------------------------------------- ANTs wrapper
def _plan_cap_ants_image(
    shape: Tuple[int, ...],
    spc: Tuple[float, ...],
    max_resolution_mm: float,
    min_voxels_per_axis: int = MIN_VOXELS_PER_AXIS,
    policy: Union[str, PyramidPolicy] = DEFAULT_POLICY,
) -> Optional[LevelPlan]:
    """Compute the shared ``LevelPlan`` for resolution-capping a 2-D or 3-D grid, or ``None`` if no-op."""
    dim = len(shape)
    if min(spc) >= max_resolution_mm:
        return None
    safe = min(max_resolution_mm, min(n * s for n, s in zip(shape, spc)) / min_voxels_per_axis)
    target = safe if safe > min(spc) else float(max_resolution_mm)
    pol = get_policy(policy)
    if pol.resample_finer:
        plan = plan_resample(shape[::-1], spc, target, floor=min_voxels_per_axis)
    else:
        axes = _plan_axes(shape, spc, target, floor_eff=min_voxels_per_axis, align_corners=pol.align_corners, resample_finer=pol.resample_finer)
        if all(a[3] == 'identity' for a in axes):
            return None
        f_xyz = tuple(a[1] for a in axes)
        plan = LevelPlan(
            level=target,
            shape_zyx=tuple(a[0] for a in axes)[::-1],
            spacing_xyz=tuple(f * s for f, s in zip(f_xyz, spc)),
            f_xyz=f_xyz,
            off_xyz=tuple(a[2] for a in axes),
            modes_xyz=tuple(a[3] for a in axes),
            sigma_vox_zyx=(0.0,) * dim,
            native_shape_zyx=shape[::-1],
            native_spacing_xyz=spc,
            is_identity=all(a[3] == 'identity' for a in axes),
        )
    return None if plan.is_identity else plan


def _cap_origin(image: Any, plan: LevelPlan, dim: int) -> Tuple[float, ...]:
    spc = tuple(float(s) for s in image.spacing[:dim])
    return tuple(
        float(x) for x in (
            np.asarray(image.origin, dtype=np.float64)[:dim]
            + np.asarray(image.direction, dtype=np.float64)[:dim, :dim]
            @ (np.asarray(plan.off_xyz, dtype=np.float64) * np.asarray(spc, dtype=np.float64))
        )
    )


def cap_ants_image(
    image,
    max_resolution_mm: float,
    min_voxels_per_axis: int = MIN_VOXELS_PER_AXIS,
    policy: Union[str, PyramidPolicy] = DEFAULT_POLICY,
):
    """Planner implementation of ``imaging_utils.cap_resolution_for_registration`` (2-D or 3-D ANTs image, linear interpolation).

    The target spacing is ``min(max_resolution_mm, shortest extent / min_voxels_per_axis)`` exactly as before (so every existing
    caller whose shortest axis keeps >= ``min_voxels_per_axis`` samples gets the same grid). When that target is not coarser than the
    finest spacing (a thin slab: the shortest extent is under ``min_voxels_per_axis`` finest voxels) the old code returned the image
    untouched and the cap was silently defeated; now the cap itself (``max_resolution_mm``) is planned and the floor is applied per
    axis (``plan_resample``: an axis never drops below ``min(min_voxels_per_axis, n)`` samples, so the thin axis keeps its native
    sampling). An image whose finest spacing already reaches the cap is returned unchanged (as before).
    When ``policy='deformable'`` (or any policy where ``resample_finer=False``), axes already coarser than ``target`` (such as thick
    z-slices in CT) remain untouched at native resolution."""
    import ants
    dim = image.dimension
    if dim not in (2, 3):
        raise PyramidLevelError(f"cap_ants_image supports 2-D and 3-D images, got {dim}-D")
    spc = tuple(float(s) for s in image.spacing[:dim])
    shape = tuple(int(n) for n in image.shape[:dim])
    plan = _plan_cap_ants_image(shape, spc, max_resolution_mm, min_voxels_per_axis, policy)
    if plan is None:
        return image
    perm = tuple(range(dim))[::-1]                                    # ANTs (x, y[, z]) <-> tensor (z, y, x)
    arr = torch.from_numpy(np.ascontiguousarray(image.numpy().astype(np.float32).transpose(perm)))[None, None]
    out = _apply_torch(arr, plan)[0, 0].numpy().transpose(perm)
    new_origin = _cap_origin(image, plan, dim)
    return ants.from_numpy(np.ascontiguousarray(out).astype(image.numpy().dtype),
                           origin=new_origin, spacing=plan.spacing_xyz, direction=image.direction)


def cap_series_zyx(
    vols_tzyx: np.ndarray,
    template_img3d: Any,
    max_resolution_mm: float,
    min_voxels_per_axis: int = MIN_VOXELS_PER_AXIS,
    policy: Union[str, PyramidPolicy] = DEFAULT_POLICY,
    device: Optional[Union[str, torch.device]] = None,
) -> Tuple[np.ndarray, Any]:
    """Batched physical-space resolution cap matching ``cap_ants_image`` for ``(B, Z, Y, X)`` volumes.

    Returns ``(capped_tzyx_f32, template_header_img3d)`` so registration passes consume ``_moving_zyx``
    directly without allocating/resampling ``B`` individual ``ANTsImage`` objects on CPU.
    """
    import ants

    dim = int(template_img3d.dimension)
    if dim != 3:
        raise PyramidLevelError(f"cap_series_zyx supports 3-D frame templates only, got {dim}-D")
    spc = tuple(float(s) for s in template_img3d.spacing[:dim])
    shape = tuple(int(n) for n in template_img3d.shape[:dim])
    plan = _plan_cap_ants_image(shape, spc, max_resolution_mm, min_voxels_per_axis, policy)
    n_vol = int(vols_tzyx.shape[0])
    if plan is None:
        return (
            vols_tzyx if (vols_tzyx.dtype == np.float32 and vols_tzyx.flags["C_CONTIGUOUS"])
            else np.ascontiguousarray(vols_tzyx, dtype=np.float32),
            template_img3d,
        )
    new_origin = _cap_origin(template_img3d, plan, dim)
    out_shape_xyz = tuple(int(n) for n in plan.shape_zyx[::-1])
    tpl_out = ants.from_numpy(
        np.zeros(out_shape_xyz, dtype=np.float32),
        origin=new_origin,
        spacing=plan.spacing_xyz,
        direction=template_img3d.direction,
    )
    if n_vol == 0:
        return np.empty((0, *plan.shape_zyx), dtype=np.float32), tpl_out

    dev = torch.device("cpu") if device is None else torch.device(device)
    in_vox = int(np.prod(plan.native_shape_zyx))
    out_vox = int(np.prod(plan.shape_zyx))
    max_elems = 48_000_000 if dev.type in ("mps", "cuda") else 24_000_000
    chunk = max(1, min(n_vol, max_elems // max(max(in_vox, out_vox), 1)))
    out_tzyx = np.empty((n_vol, *plan.shape_zyx), dtype=np.float32)
    with torch.no_grad():
        for s in range(0, n_vol, chunk):
            e = min(n_vol, s + chunk)
            sub_np = vols_tzyx[s:e]
            if not (sub_np.dtype == np.float32 and sub_np.flags["C_CONTIGUOUS"]):
                sub_np = np.ascontiguousarray(sub_np, dtype=np.float32)
            t_in = torch.from_numpy(sub_np).unsqueeze(1).to(device=dev, dtype=torch.float32)
            t_out = _apply_torch(t_in, plan).squeeze(1)
            out_tzyx[s:e] = t_out.detach().cpu().numpy() if dev.type != "cpu" else t_out.numpy()
    return out_tzyx, tpl_out


def plan_scale_space_levels(
    shape_zyx: Sequence[int],
    spacing_xyz: Sequence[float],
    coarse_spacing_mm: float = 4.0,
    min_levels: int = 3,
    max_level: int = 16,
) -> List[int]:
    """Plan dyadic deformable shrink factors from physical millimeter scale-space resolution.

    Chooses coarsest factor ``L_max = 2^k`` (at least ``2^(min_levels - 1)``, at most ``max_level``)
    so that the coarsest isotropic target spacing ``L_max * min(spacing_xyz)`` reaches
    ``coarse_spacing_mm`` while at least two spatial axes still coarsen above ``MIN_VOXELS_PER_AXIS``.
    """
    n_zyx = tuple(int(x) for x in shape_zyx)
    sp = tuple(float(x) for x in spacing_xyz)
    dim = len(n_zyx)
    if dim not in (2, 3) or len(sp) != dim:
        raise PyramidLevelError(f"expected 2 or 3 spatial axes and matching spacing, got shape {n_zyx} spacing {sp}")
    s_min = min(sp)
    if not (s_min > 0.0 and math.isfinite(s_min)):
        raise PyramidLevelError(f"spacing must be finite and > 0, got {sp}")
    k_min = max(0, int(min_levels) - 1)
    L = 1 << k_min
    # Preserve at least 16 voxels along any axis whose native resolution is >= 24 voxels
    # so a 4-voxel boundary taper (8 border voxels) + 5-voxel LNCC kernel retains >= 8 interior voxels.
    while L > 1:
        sh_init = plan_levels(n_zyx, sp, [L], policy='deformable')[0].shape_zyx
        if any(n_orig >= 24 and n_c < 16 for n_orig, n_c in zip(n_zyx, sh_init)):
            L //= 2
        else:
            break
    while L < int(max_level) and (L * s_min) < float(coarse_spacing_mm) - 1e-6:
        sh_curr = plan_levels(n_zyx, sp, [L], policy='deformable')[0].shape_zyx
        sh_next = plan_levels(n_zyx, sp, [2 * L], policy='deformable')[0].shape_zyx
        if sum(1 for a, b in zip(sh_curr, sh_next) if b < a) < 2:
            break
        if any(n_orig >= 24 and n_c < 16 for n_orig, n_c in zip(n_zyx, sh_next)):
            break
        L *= 2
    k_max = int(round(math.log2(L)))
    return [1 << k for k in range(k_max, -1, -1)]


def scale_space_iterations(
    levels: Sequence[float],
    base_iterations: Sequence[int] = (100, 100, 20),
) -> List[int]:
    """Canonical iteration schedule matched to ``plan_scale_space_levels``."""
    n = len(levels)
    base = [int(x) for x in base_iterations]
    if n == len(base):
        return base
    if n < len(base):
        if n == 2 and len(base) >= 3:
            return [min(base[-2], 60), base[-1]]
        return base[-n:]
    # Extra coarse dyadic levels converge rapidly on small coarse grids; taper L2 by half
    return [base[0]] * (n - 3) + [base[0], max(base[1] // 2, base[-1]), base[-1]]
