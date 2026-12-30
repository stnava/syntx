"""
Robust initial linear (affine / rigid) alignment -- ``syntx.robust_affine``.

The standard way to get the initial affine for every syntx deformable registration (``tvf``,
``syngs``, ``syn``, ``greedy`` all call it when no ``initial_transform`` is given). It is built
to succeed from a bad start -- large translations, rotations of tens of degrees, contrast
differences -- by trying several starting poses on a coarse version of the images and refining
the best one.

Modes (``robust_affine(mode=...)``):

- ``'auto'`` (default): the native PyTorch solver below. Deterministic on a given device. If the
  solver raises, ``RobustAffineSolverError`` is raised (chaining the cause); there is NO silent
  fallback to ANTs. Every result carries ``'solver'`` ('pytorch', 'ants' or 'com_only').
- ``'pytorch'``, aliases ``'gpu'``, ``'pytorch_gpu'``: identical to ``'auto'`` (kept as aliases).
- ``'ants_fast'`` / ``'ants'``: low-resolution start-candidate search, then
  ``ants.registration`` with type_of_transform='Affine'. Not reproducible run to run.
- ``'com_only'`` / ``'translation_only'``: centre-of-mass translation only (instant).
- ``'tournament'`` / ``'auto_tournament'`` (or ``tournament=True``): 3-D only; competes several
  candidate generators (intensity solver, optimal transport, SIFT3D keypoints, wide rotation
  grid) and keeps the winner. 2-D inputs use the PyTorch solver.

The PyTorch solver: Mattes mutual information, multi-resolution (pyramid levels 4 -> 2 -> 1 in
3-D), rigid first then affine; start candidates are the centre-of-mass alignment plus
single-axis "cone" rotations (+-6 to +-24 degrees), of which the ``n_starts`` best are optimised in
parallel until a selection stage keeps one. Rotations use an exponential-map (Lie algebra)
parameterisation; the transform is written as an ITK ``.mat`` with its centre at the fixed
image's centre of mass. Details and validation: docs/AFFINE_GUIDE.md.
"""

import functools
import logging
import math
import os
import tempfile
import time

import ants
import warnings

import numpy as np
import torch
import torch.nn.functional as F

logger = logging.getLogger(__name__)


class RobustAffineSolverError(RuntimeError):
    """The PyTorch affine solver failed or returned a pose no better than doing nothing.

    ``robust_affine`` never falls back to another solver on its own; when the cause is an
    exception it is chained (``__cause__``). Request ``mode='ants'`` explicitly to use ANTs.
    """

from .core.utils import require_finite_images
from .core.losses import (
    mattes_mi_loss_nd,
    mattes_sample_indices,
    parzen_weights,
    soft_dice_loss_nd,
)
from .pyramid import build_pyramid, cap_ants_image, prebuild_warp
from .slab_capture import check_setting, run_slab_capture
from .spatial import (
    create_ants_affine,
    get_image_metadata,
    get_spatial_coordinate_grid,
    image_to_tensor,
)


def robust_center_of_mass(
    img_ants: ants.ANTsImage,
    weighted: bool = True,
    threshold: float = 0.0,
    return_dict: bool = False,
):
    """
    Computes physical Center of Mass (CoM) on the positive and negative halves of the data.

    For medical images with both positive and negative values (such as CT scans where soft
    tissue is positive > 0 HU and air/lung is negative < 0 HU, or standardized/subtraction images),
    standard unpartitioned CoM suffers from severe first-moment cancellation, corrupting the
    center by 20–50+ mm.

    This function independently computes:
    1. Positive CoM (`com_pos`): Center of mass for voxels with value > +threshold (tissue mass).
    2. Negative CoM (`com_neg`): Center of mass for voxels with value < -threshold (air/cavity mass),
       weighted by absolute intensity |I(x)|. Returns `None` if no significant negative voxels exist
       (e.g., standard MRI, PET, histology).

    Uses O(1) memory marginal projection summation, computing CoM in <100 ms even for
    150M+ voxel volumes without allocating 3D coordinate meshgrids.

    Parameters
    ----------
    img_ants : ants.ANTsImage
        Input 2D or 3D ANTs image.
    weighted : bool, default=True
        If True, computes intensity-weighted physical center of mass.
        If False, computes geometric center of mass of the respective mask.
    threshold : float, default=0.0
        Threshold separating positive and negative domains (default 0.0 HU / intensity).
    return_dict : bool, default=False
        If True, returns a dict: {'positive': com_pos, 'negative': com_neg}.
        If False (default), returns a tuple: (com_pos, com_neg).

    Returns
    -------
    tuple of (np.ndarray or None, np.ndarray or None) or dict
        `com_pos` : Physical coordinates (x, y, z) or (x, y) of positive mass, or None.
        `com_neg` : Physical coordinates of negative mass, or None if no negative data.
    """
    arr = img_ants.numpy()
    origin = np.array(img_ants.origin)
    spacing = np.array(img_ants.spacing)
    direction = np.array(img_ants.direction)
    dim = img_ants.dimension

    thresh = max(float(threshold), 1e-6)

    # 1. Positive half
    pos_mask = arr > thresh
    com_pos = None
    if pos_mask.sum() >= 10:
        if weighted:
            w_pos = np.where(pos_mask, arr, 0.0).astype(np.float64)
        else:
            w_pos = pos_mask.astype(np.float64)
        tot_pos = float(w_pos.sum())
        if tot_pos > 1e-6:
            vox_pos = np.zeros(dim, dtype=np.float64)
            for i in range(dim):
                axes = tuple(j for j in range(dim) if j != i)
                vox_pos[i] = (w_pos.sum(axis=axes) * np.arange(arr.shape[i])).sum() / tot_pos
            com_pos = origin + direction @ (vox_pos * spacing)

    # 2. Negative half
    neg_mask = arr < -thresh
    com_neg = None
    if neg_mask.sum() >= 10:
        if weighted:
            w_neg = np.where(neg_mask, -arr, 0.0).astype(np.float64)
        else:
            w_neg = neg_mask.astype(np.float64)
        tot_neg = float(w_neg.sum())
        if tot_neg > 1e-6:
            vox_neg = np.zeros(dim, dtype=np.float64)
            for i in range(dim):
                axes = tuple(j for j in range(dim) if j != i)
                vox_neg[i] = (w_neg.sum(axis=axes) * np.arange(arr.shape[i])).sum() / tot_neg
            com_neg = origin + direction @ (vox_neg * spacing)

    if return_dict:
        return {"positive": com_pos, "negative": com_neg}
    return com_pos, com_neg


def compute_center_of_mass(img_ants: ants.ANTsImage, weighted: bool = True, return_both: bool = False):
    """
    Computes physical Center of Mass (CoM) of a 2D or 3D ANTsImage.
    Gracefully handles negative Hounsfield Unit CT scans and multi-modal images
    without moment cancellation.

    Parameters
    ----------
    img_ants : ants.ANTsImage
        Input 2D or 3D ANTs image.
    weighted : bool, default=True
        If True, computes intensity-weighted physical center of mass.
        If False, computes geometric center of mass of non-zero foreground mask.
    return_both : bool, default=False
        If True, returns `(com_pos, com_neg)` via `robust_center_of_mass`.
        If False (default), returns a single physical coordinate array `(dim,)`.

    Returns
    -------
    np.ndarray or tuple
        Physical space coordinates `(x, y)` or `(x, y, z)` of the predominant mass,
        or `(com_pos, com_neg)` if `return_both=True`.
    """
    com_pos, com_neg = robust_center_of_mass(img_ants, weighted=weighted)
    if return_both:
        return com_pos, com_neg

    if com_pos is not None:
        return com_pos
    if com_neg is not None:
        return com_neg

    # Fallback to geometric center of image volume if image is entirely zero
    origin = np.array(img_ants.origin)
    spacing = np.array(img_ants.spacing)
    direction = np.array(img_ants.direction)
    center_vox = (np.array(img_ants.shape) - 1.0) / 2.0
    return origin + direction @ (center_vox * spacing)


def create_translation_transform(fi: ants.ANTsImage, mi: ants.ANTsImage, t_phys: np.ndarray) -> tuple:
    """
    Creates an ANTs physical translation transform file matching physical CoM offset `t_phys`.

    Parameters
    ----------
    fi : ants.ANTsImage
        Fixed image.
    mi : ants.ANTsImage
        Moving image.
    t_phys : np.ndarray
        Physical translation vector `fixed_com - moving_com`.

    Returns
    -------
    tx_path : str
        File path to saved `.mat` translation transform file.
    temp_dir : str
        Temporary directory holding the written file.
    """
    temp_dir = tempfile.mkdtemp(prefix="robust_aff_init_")
    tx_path = os.path.join(temp_dir, "initial_translation.mat")
    dim = fi.dimension

    tx = ants.create_ants_transform(
        transform_type='AffineTransform',
        precision='float',
        dimension=dim
    )
    matrix = np.eye(dim)
    tx.set_parameters(np.concatenate([matrix.flatten(), t_phys]))
    tx.set_fixed_parameters(np.array(fi.origin))

    ants.write_transform(tx, tx_path)
    return tx_path, temp_dir


def _scoring_foreground(fi_low: ants.ANTsImage) -> np.ndarray:
    """Fixed-image foreground for candidate scoring, computed ONCE per scoring pass: the shared sampling region
    (``syntx.sampling``: above the image's own noise floor). An image with no usable background statistics (e.g. a
    constant non-zero background) falls back to the positive voxels, announced once."""
    from .sampling import strategy_on_grid

    try:
        return strategy_on_grid(fi_low.numpy(), fi_low.spacing, fi_low.origin, fi_low.direction, "uniform")[0]
    except ValueError as exc:
        warnings.warn(f"robust_affine: candidate-scoring foreground falls back to voxels > 0 ({exc})", RuntimeWarning, stacklevel=2)
        return fi_low.numpy() > 0


def _eval_low_res_mi(fi_low: ants.ANTsImage, mi_low: ants.ANTsImage, tx_path: str = None, fg: np.ndarray = None) -> float:
    """Evaluates low-resolution Mattes Mutual Information score with foreground masking for candidate transform
    (``fg``: ``_scoring_foreground(fi_low)``, computed once by the caller for all candidates). ``fi_low`` / ``mi_low``
    are expected in [0, 1] (``syntx.sampling.normalize_robust``), the histogram range of the score."""
    if fg is None:
        fg = _scoring_foreground(fi_low)
    try:
        if tx_path is None:
            warped = mi_low
        else:
            from .transforms import apply_transforms as _apply_transforms
            warped = _apply_transforms(fixed=fi_low, moving=mi_low, transformlist=[tx_path])
        from syntx.core.losses import mattes_mi_loss_nd
        f_t = image_to_tensor(fi_low)
        w_t = image_to_tensor(warped)
        # fixed-foreground mask (a union mask rewards shrinking overlap) and fixed histogram bounds so candidate scores
        # are comparable; the foreground is the shared sampling region (syntx.sampling: above the reference's noise floor)
        mask_t = image_to_tensor(fi_low.new_image_like(np.asarray(fg, dtype=np.float32))) > 0.5
        # fi_low / mi_low are [0, 1]-normalised once by the caller (normalize_robust), so the (0, 1) histogram range
        # fits both; the fixed foreground is the whole selection (no |I| < 1 % auto-mask on the warped moving image)
        mi_score = mattes_mi_loss_nd(w_t, f_t, mask=mask_t, num_bins=32, auto_mask=False).item()
        return mi_score
    except (RuntimeError, ValueError) as exc:
        # a candidate whose transform cannot be applied or scored ranks last, announced (never silently)
        warnings.warn(f"robust_affine: candidate start {tx_path!r} could not be scored ({exc}); ranked last", RuntimeWarning, stacklevel=2)
        return 999.0


_RODRIGUES_CONSTS: dict[tuple[str, torch.dtype], tuple[torch.Tensor, torch.Tensor]] = {}


def _rodrigues_rotation_matrix_3d(omega: torch.Tensor) -> torch.Tensor:
    """
    Differentiable Rodrigues Lie Algebra $so(3) \\rightarrow SO(3)$ 3D rotation matrix parameterization.

    Uses branchless ``torch.where`` Taylor expansion near zero ($\\|\\omega\\|^2 < 10^{-8}$) with
    double-where autograd protection so evaluation neither stalls the GPU on a host scalar sync
    nor produces ``0/0`` gradients at $\\omega = 0$ (GEMINI.md Rule 6).

    Parameters
    ----------
    omega : torch.Tensor
        3D Lie algebra vector `[w0, w1, w2]`.

    Returns
    -------
    torch.Tensor
        `3x3` rotation matrix $R \\in SO(3)$.
    """
    key = (str(omega.device), omega.dtype)
    consts = _RODRIGUES_CONSTS.get(key)
    if consts is None:
        z0 = torch.zeros((), device=omega.device, dtype=omega.dtype)
        eye3 = torch.eye(3, device=omega.device, dtype=omega.dtype)
        consts = (z0, eye3)
        if len(_RODRIGUES_CONSTS) < 32:
            _RODRIGUES_CONSTS[key] = consts
    z0, eye3 = consts

    theta_sq = (omega * omega).sum()
    small = theta_sq < 1e-8
    theta_sq_safe = torch.where(small, torch.ones_like(theta_sq), theta_sq)
    theta_safe = torch.sqrt(theta_sq_safe)
    c1 = torch.where(small, 1.0 - theta_sq * (1.0 / 6.0), torch.sin(theta_safe) / theta_safe)
    c2 = torch.where(small, 0.5 - theta_sq * (1.0 / 24.0), (1.0 - torch.cos(theta_safe)) / theta_sq_safe)

    w0, w1, w2 = omega[0], omega[1], omega[2]
    K = torch.stack([
        torch.stack([z0, -w2, w1]),
        torch.stack([w2, z0, -w0]),
        torch.stack([-w1, w0, z0]),
    ])
    return eye3 + c1 * K + c2 * (K @ K)


def _rotation_matrix_2d(theta: torch.Tensor) -> torch.Tensor:
    """Differentiable Lie Algebra $so(2) \\rightarrow SO(2)$ 2D rotation matrix parameterization."""
    cos_t = torch.cos(theta)
    sin_t = torch.sin(theta)
    return torch.stack([
        torch.stack([cos_t, -sin_t]),
        torch.stack([sin_t, cos_t])
    ])


def _batched_rodrigues_3d(omega: torch.Tensor) -> torch.Tensor:
    """Differentiable batched Rodrigues ``so(3) -> SO(3)`` for ``omega`` ``(M, 3) -> (M, 3, 3)``."""
    theta_sq = (omega * omega).sum(dim=-1)
    small = theta_sq < 1e-8
    theta_sq_safe = torch.where(small, torch.ones_like(theta_sq), theta_sq)
    theta_safe = torch.sqrt(theta_sq_safe)
    c1 = torch.where(small, 1.0 - theta_sq * (1.0 / 6.0), torch.sin(theta_safe) / theta_safe)
    c2 = torch.where(small, 0.5 - theta_sq * (1.0 / 24.0), (1.0 - torch.cos(theta_safe)) / theta_sq_safe)

    z = torch.zeros_like(theta_sq)
    w0, w1, w2 = omega[:, 0], omega[:, 1], omega[:, 2]
    K = torch.stack(
        [
            torch.stack([z, -w2, w1], dim=-1),
            torch.stack([w2, z, -w0], dim=-1),
            torch.stack([-w1, w0, z], dim=-1),
        ],
        dim=-2,
    )
    eye = torch.eye(3, device=omega.device, dtype=omega.dtype).unsqueeze(0)
    return eye + c1[:, None, None] * K + c2[:, None, None] * torch.bmm(K, K)


def _batched_path_matrices_3d(
    omega: torch.Tensor,
    B: torch.Tensor,
    scale: torch.Tensor,
    shear: torch.Tensor,
    dof: str,
) -> torch.Tensor:
    """Vectorized 3-D affine matrices matching ``_AffinePath.matrix`` across ``M`` paths."""
    R = _batched_rodrigues_3d(omega)
    A = torch.bmm(R, B)
    if dof == 'affine':
        s_vec = torch.exp(torch.clamp(scale, -0.4, 0.4))
        A = A * s_vec.unsqueeze(1)
        z = torch.zeros_like(shear[:, 0])
        one = torch.ones_like(z)
        sh0, sh1, sh2 = shear[:, 0], shear[:, 1], shear[:, 2]
        Sh = torch.stack(
            [
                torch.stack([one, sh0, sh1], dim=-1),
                torch.stack([z, one, sh2], dim=-1),
                torch.stack([z, z, one], dim=-1),
            ],
            dim=-2,
        )
        A = torch.bmm(A, Sh)
    return A


def compute_fov_center(img_ants: ants.ANTsImage) -> np.ndarray:
    """
    Computes geometric physical center (midpoint of field of view) of an ANTsImage.

    Parameters
    ----------
    img_ants : ants.ANTsImage
        Input 2D or 3D ANTs image.

    Returns
    -------
    np.ndarray
        Array of shape `(dim,)` containing physical coordinates of the FOV center.
    """
    origin = np.array(img_ants.origin)
    spacing = np.array(img_ants.spacing)
    direction = np.array(img_ants.direction)
    shape = np.array(img_ants.shape)
    voxel_center = (shape - 1.0) * 0.5
    phys_center = origin + direction @ (voxel_center * spacing)
    return phys_center


def _phase_correlation_translation_candidates(
    fixed: ants.ANTsImage,
    moving: ants.ANTsImage,
    topk: int = 3,
    target_size: int = 64,
    *,
    fixed_norm: ants.ANTsImage = None,
    moving_norm: ants.ANTsImage = None,
    _fixed_target=None,
) -> list:
    """
    FFT-based phase correlation: a second, INDEPENDENT translation-init candidate generator
    alongside center-of-mass and field-of-view matching, general-purpose (not
    motion-correction-specific) since it's wired into the same candidate pool every
    `robust_affine` caller (motion_correction, auto_reg, build_template) already uses.

    Why: CoM is outlier-sensitive -- a corrupted or asymmetric image (bias field, partial
    FOV, pathology) can pull the weighted centroid meaningfully off the true rigid offset
    with no warning, and nothing downstream can tell it happened (diagnosed directly this
    session: CoM off by 7-11mm on frames a naive multi-start couldn't then recover, vs 1-2mm
    on well-behaved ones). Phase correlation is a fundamentally different, GLOBALLY exact
    (for pure translation, not iterative/local-optima-prone) estimator -- a single FFT --
    so its failure mode is unrelated to CoM's, making the two genuinely complementary rather
    than redundant. Returns multiple peaks (not just the best): a single peak can be
    fooled by real anatomical structure or by a rotation component invalidating the
    pure-shift assumption (also diagnosed directly -- disambiguating via the existing
    downstream cone-search + MI/correlation scoring, which already runs regardless, is the
    fix, not trusting one peak blindly).

    Returns
    -------
    list of np.ndarray, length `topk`, each a translation (mm) in the same convention as
    `t_com`/`t_fov` in `_generate_quick_search_candidates` (added to an Identity-rotation
    transform centered at the fixed image's own physical origin-relative frame).
    """
    dim = fixed.dimension
    if dim != 3:
        return []  # 2D path not implemented yet; falls back to CoM/FOV candidates only.
    dev = torch.device('cpu')  # one-time, small-tensor cost -- CPU avoids MPS per-call
    # overhead documented elsewhere in this codebase as dominant at this problem size.

    from syntx.core.utils import normalize_image
    from .pyramid import warp_to_moving_norm
    fn = fixed_norm if fixed_norm is not None else (
        _fixed_target.affine_norm_image if _fixed_target is not None else normalize_image(fixed, method='auto', force=True)
    )
    mn = moving_norm if moving_norm is not None else normalize_image(moving, method='auto', force=True)
    fov_f = np.asarray(
        _fixed_target.affine_support['fov_f'] if _fixed_target is not None else compute_fov_center(fn),
        dtype=np.float64,
    )
    fov_m = np.asarray(compute_fov_center(mn), dtype=np.float64)
    t_fov = fov_m - fov_f

    ext_f = np.asarray(fn.shape, dtype=np.float64) * np.asarray(fn.spacing, dtype=np.float64)
    ext_m = np.asarray(mn.shape, dtype=np.float64) * np.asarray(mn.spacing, dtype=np.float64)
    # Union physical box + 25% zero-pad margin eliminates truncation on slab-vs-torso pairs and circular FFT wrap-around
    ext_union = np.maximum(ext_f, ext_m) * 1.25
    sp_min_fn = min(float(x) for x in fn.spacing)
    sp_min_mn = min(float(x) for x in mn.spacing)
    sp_iso = max(float(np.max(ext_union)) / float(target_size), sp_min_fn)
    n_xyz = tuple(max(16, int(round(e / sp_iso))) for e in ext_union)
    sp_xyz = np.array([float(e) / float(n) for e, n in zip(ext_union, n_xyz)], dtype=np.float64)
    dir_f = np.asarray(fn.direction, dtype=np.float64).reshape(3, 3)

    # Anti-alias through the central pyramid before sampling onto the common physical-frame FFT box
    factor_f = max(1.0, 0.5 * sp_iso / max(sp_min_fn, 1e-6))
    lvl_m = build_pyramid(
        image_to_tensor(mn, device=dev, to_zyx=True),
        mn.spacing,
        [max(1.0, 0.5 * sp_iso / max(sp_min_mn, 1e-6))],
        policy='mm_iso',
        origin=mn.origin,
        direction=mn.direction,
    )[0]

    # Taper each volume smoothly on its own native support (3D Hann window) and blend non-negative
    # support with interior gradient magnitude so phase correlation is invariant to cross-modal
    # contrast inversion (e.g. T1 vs T2 / inverted slab) and free of rectangular slab-edge cliffs.
    def _hann_3d(shape_zyx, dev_):
        ws = [torch.hann_window(n, periodic=False, dtype=torch.float32, device=dev_) if n > 2
              else torch.ones(n, dtype=torch.float32, device=dev_) for n in shape_zyx]
        return (ws[0].view(-1, 1, 1) * ws[1].view(1, -1, 1) * ws[2].view(1, 1, -1)).unsqueeze(0).unsqueeze(0)

    def _modality_invariant_feature(lvl_obj):
        u = lvl_obj.tensor
        gz = F.pad(u[:, :, 1:, :, :] - u[:, :, :-1, :, :], (0, 0, 0, 0, 0, 1))
        gy = F.pad(u[:, :, :, 1:, :] - u[:, :, :, :-1, :], (0, 0, 0, 1, 0, 0))
        gx = F.pad(u[:, :, :, :, 1:] - u[:, :, :, :, :-1], (0, 1, 0, 0, 0, 0))
        gmag = torch.sqrt(gz * gz + gy * gy + gx * gx + 1e-12)
        gmax = float(gmag.max().item())
        if gmax > 1e-6:
            gmag = gmag / gmax
        feat = 0.35 * u + 0.65 * gmag
        return feat * _hann_3d(u.shape[2:], dev)

    pc_cache = getattr(_fixed_target, '_phase_corr_cache', None) if _fixed_target is not None else None
    lvl_key = (int(target_size), float(factor_f))
    cached_lvl = pc_cache.get(lvl_key) if pc_cache is not None else None
    if cached_lvl is not None:
        lvl_f, t_f_tap = cached_lvl
    else:
        lvl_f = build_pyramid(
            image_to_tensor(fn, device=dev, to_zyx=True),
            fn.spacing,
            [factor_f],
            policy='mm_iso',
            origin=fn.origin,
            direction=fn.direction,
        )[0]
        t_f_tap = _modality_invariant_feature(lvl_f)
        if pc_cache is not None and len(pc_cache) < 16:
            pc_cache[lvl_key] = (lvl_f, t_f_tap)
    t_m_tap = _modality_invariant_feature(lvl_m)

    axes_zyx = [torch.arange(n, dtype=torch.float32, device=dev) - 0.5 * (n - 1.0) for n in reversed(n_xyz)]
    mesh_zyx = torch.meshgrid(*axes_zyx, indexing='ij')
    rel_xyz = torch.stack(list(reversed(mesh_zyx)), dim=-1) * torch.tensor(sp_xyz, dtype=torch.float32, device=dev)
    offsets_phys = rel_xyz @ torch.tensor(dir_f, dtype=torch.float32, device=dev).t()

    fft_key = ("fft", int(target_size), float(factor_f), n_xyz, sp_xyz.tobytes())
    F_fixed = pc_cache.get(fft_key) if pc_cache is not None else None
    if F_fixed is None:
        pts_f = offsets_phys + torch.tensor(fov_f, dtype=torch.float32, device=dev)
        grid_f = warp_to_moving_norm(pts_f, lvl_f).unsqueeze(0)
        ft_c = F.grid_sample(t_f_tap, grid_f, mode='bilinear', padding_mode='zeros', align_corners=True)[0, 0]
        F_fixed = torch.fft.rfftn(ft_c)
        if pc_cache is not None and len(pc_cache) < 16:
            pc_cache[fft_key] = F_fixed
    pts_m = offsets_phys + torch.tensor(fov_m, dtype=torch.float32, device=dev)
    grid_m = warp_to_moving_norm(pts_m, lvl_m).unsqueeze(0)
    mt_c = F.grid_sample(t_m_tap, grid_m, mode='bilinear', padding_mode='zeros', align_corners=True)[0, 0]

    shape_p = tuple(int(n) for n in reversed(n_xyz))
    F_moving = torch.fft.rfftn(mt_c, dim=(-3, -2, -1))
    Rspec = F_fixed * torch.conj(F_moving)
    # SCOT / generalized phase correlation (alpha=0.5) suppresses slab cutoff ringing while sharpening organ peaks
    Rspec = Rspec / (Rspec.abs().pow(0.5) + 1e-6)
    r = torch.fft.irfftn(Rspec, s=shape_p, dim=(-3, -2, -1))

    min_sep = 2
    work = r.clone()
    out = []
    for _ in range(topk):
        flat = work.reshape(-1)
        peak = int(flat.argmax())
        pz = peak // (shape_p[1] * shape_p[2])
        rem = peak % (shape_p[1] * shape_p[2])
        py = rem // shape_p[2]
        px = rem % shape_p[2]

        def unwrap(v, size):
            return v - size if v > size / 2 else v

        vox_shift_xyz = np.array([unwrap(px, shape_p[2]), unwrap(py, shape_p[1]),
                                   unwrap(pz, shape_p[0])], dtype=np.float64)
        phys_shift = dir_f @ (vox_shift_xyz * sp_xyz)
        out.append(t_fov - phys_shift)  # centered around fov_m - fov_f; candidates map fixed -> moving
        z0, z1 = max(0, pz - min_sep), min(shape_p[0], pz + min_sep + 1)
        y0, y1 = max(0, py - min_sep), min(shape_p[1], py + min_sep + 1)
        x0, x1 = max(0, px - min_sep), min(shape_p[2], px + min_sep + 1)
        work[z0:z1, y0:y1, x0:x1] = -1e9
    return out


def _generate_quick_search_candidates(
    fixed: ants.ANTsImage,
    moving: ants.ANTsImage,
    cone_angles_deg: list = None,
    enable_phase_correlation: bool = True,
) -> list:
    r"""
    Generates quick search initialization candidates:
    - Option 1: 'Identity_CoM' (Center of Mass matching with Identity rotation)
    - Option 2: 'Identity_FOV' (Field of View geometric midpoint matching with Identity rotation)
    - Rotational Search: Angle perturbations across pitch, roll, yaw for both CoM and FOV base translations.
    """
    dim = fixed.dimension
    if cone_angles_deg is None:
        cone_angles_deg = [-30.0, -20.0, -10.0, 10.0, 20.0, 30.0]

    com_f = compute_center_of_mass(fixed, weighted=True)
    com_m = compute_center_of_mass(moving, weighted=True)
    t_com = np.array(com_m) - np.array(com_f)

    fov_f = compute_fov_center(fixed)
    fov_m = compute_fov_center(moving)
    t_fov = np.array(fov_m) - np.array(fov_f)

    t_phase_corr = []
    if enable_phase_correlation and dim == 3:
        try:
            t_phase_corr = _phase_correlation_translation_candidates(fixed, moving)
        except Exception as e:
            logger.warning("robust_affine: phase-correlation candidate generation failed (%s); "
                            "continuing with CoM/FOV only", e)

    candidates = []

    # 1. Option 1: Identity CoM
    tx_com = ants.create_ants_transform(transform_type='AffineTransform', precision='float', dimension=dim)
    tx_com.set_parameters(np.concatenate([np.eye(dim).flatten(), t_com]))
    tx_com.set_fixed_parameters(com_f)
    r_dir_com = tempfile.mkdtemp(prefix="robust_aff_id_com_")
    r_path_com = os.path.join(r_dir_com, "cone_rotation.mat")
    ants.write_transform(tx_com, r_path_com)
    candidates.append(('Identity_CoM', r_path_com, np.eye(dim), t_com, com_f, r_dir_com))

    # 2. Option 2: Identity FOV
    tx_fov = ants.create_ants_transform(transform_type='AffineTransform', precision='float', dimension=dim)
    tx_fov.set_parameters(np.concatenate([np.eye(dim).flatten(), t_fov]))
    tx_fov.set_fixed_parameters(fov_f)
    r_dir_fov = tempfile.mkdtemp(prefix="robust_aff_id_fov_")
    r_path_fov = os.path.join(r_dir_fov, "cone_rotation.mat")
    ants.write_transform(tx_fov, r_path_fov)
    candidates.append(('Identity_FOV', r_path_fov, np.eye(dim), t_fov, fov_f, r_dir_fov))

    # 2b. Phase-correlation candidates (Identity rotation), same pattern as CoM/FOV above --
    # each gets its own entry, AND (below) its own rotation-cone sweep, not just identity.
    # Giving a candidate only identity rotation was diagnosed directly (this session) as a
    # trap: a still-wrong rotation makes a good translation look bad under any similarity
    # metric, so a translation candidate needs a fair rotation search to be judged fairly.
    pc_base_entries = []
    for k, t_pc in enumerate(t_phase_corr):
        tx_pc = ants.create_ants_transform(transform_type='AffineTransform', precision='float', dimension=dim)
        tx_pc.set_parameters(np.concatenate([np.eye(dim).flatten(), t_pc]))
        tx_pc.set_fixed_parameters(com_f)  # rotate about the same physical center as CoM candidates
        r_dir_pc = tempfile.mkdtemp(prefix=f"robust_aff_id_pc{k}_")
        r_path_pc = os.path.join(r_dir_pc, "cone_rotation.mat")
        ants.write_transform(tx_pc, r_path_pc)
        candidates.append((f'Identity_PhaseCorr{k}', r_path_pc, np.eye(dim), t_pc, com_f, r_dir_pc))
        pc_base_entries.append((f'PhaseCorr{k}', t_pc, com_f))

    # 3. Rotational search around CoM, FOV, and phase-correlation centers
    if dim == 3:
        for base_name, t_base, C in [('CoM', t_com, com_f), ('FOV', t_fov, fov_f)] + pc_base_entries:
            for deg in cone_angles_deg:
                if abs(deg) < 1e-3:
                    continue
                rad = np.radians(deg)
                for axis_name in ['pitch', 'roll', 'yaw']:
                    rx = rad if axis_name == 'pitch' else 0.0
                    ry = rad if axis_name == 'roll' else 0.0
                    rz = rad if axis_name == 'yaw' else 0.0

                    Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
                    Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
                    Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
                    R = Rz @ Ry @ Rx
                    tx_r = ants.create_ants_transform(transform_type='AffineTransform', precision='float', dimension=3)
                    tx_r.set_parameters(np.concatenate([R.flatten(), t_base]))
                    tx_r.set_fixed_parameters(C)

                    r_dir = tempfile.mkdtemp(prefix=f"robust_aff_{base_name}_{axis_name}_{deg}_")
                    r_path = os.path.join(r_dir, "cone_rotation.mat")
                    ants.write_transform(tx_r, r_path)
                    candidates.append((f'{base_name}_{axis_name}_{deg:+.0f}deg', r_path, R, t_base, C, r_dir))
    elif dim == 2:
        for base_name, t_base, C in [('CoM', t_com, com_f), ('FOV', t_fov, fov_f)]:
            for deg in cone_angles_deg:
                if abs(deg) < 1e-3:
                    continue
                rad = np.radians(deg)
                R = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
                tx_r = ants.create_ants_transform(transform_type='AffineTransform', precision='float', dimension=2)
                tx_r.set_parameters(np.concatenate([R.flatten(), t_base]))
                tx_r.set_fixed_parameters(C)

                r_dir = tempfile.mkdtemp(prefix=f"robust_aff_2d_{base_name}_{deg}_")
                r_path = os.path.join(r_dir, "cone_rotation.mat")
                ants.write_transform(tx_r, r_path)
                candidates.append((f'{base_name}_rot_{deg:+.0f}deg', r_path, R, t_base, C, r_dir))

    return candidates


def _generate_cone_rotation_candidates_3d(com_f, t_init, cone_angles_deg=None):
    """Backwards compatibility generator supporting both ANTsImage and raw ndarrays."""
    if hasattr(com_f, 'dimension'):
        return _generate_quick_search_candidates(com_f, t_init, cone_angles_deg)
    
    if cone_angles_deg is None:
        cone_angles_deg = [-30.0, -20.0, -10.0, 10.0, 20.0, 30.0]
    C = np.array(com_f)
    t_base = np.array(t_init)
    candidates = []
    for deg in cone_angles_deg:
        if abs(deg) < 1e-3:
            continue
        rad = np.radians(deg)
        for axis_name in ['pitch', 'roll', 'yaw']:
            rx = rad if axis_name == 'pitch' else 0.0
            ry = rad if axis_name == 'roll' else 0.0
            rz = rad if axis_name == 'yaw' else 0.0
            Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
            Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
            Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
            R = Rz @ Ry @ Rx
            tx_r = ants.create_ants_transform(transform_type='AffineTransform', precision='float', dimension=3)
            tx_r.set_parameters(np.concatenate([R.flatten(), t_base]))
            tx_r.set_fixed_parameters(C)
            r_dir = tempfile.mkdtemp(prefix=f"robust_aff_legacy_{axis_name}_{deg}_")
            r_path = os.path.join(r_dir, "cone_rotation.mat")
            ants.write_transform(tx_r, r_path)
            candidates.append((f'CoM_{axis_name}_{deg:+.0f}deg', r_path, R, t_base, r_dir))
    return candidates


# keyword arguments understood only by _run_pytorch_affine_solver (filtered out of the ANTs path)
ROBUST_AFFINE_MODES = frozenset({
    'auto', 'pytorch', 'gpu', 'pytorch_gpu', 'ants_fast', 'ants', 'com_only', 'translation_only',
    'tournament', 'auto_tournament',
})

_PYTORCH_SOLVER_ONLY_KWARGS = frozenset({
    'schedule', 'preset', 'sampling_percentage', 'num_bins', 'n_sample_points', 'fixed_range', 'mask_mode',
    'smooth_sigma_per_level', 'fg_dice_weight', 'fg_level', 'sample_weighting', 'sample_seed',
    'enable_landmarks', 'lambda_shear', 'lambda_scale', 'cluster_threshold', 'wide_angles',
    'levels', 'iterations', 'reg_iterations', '_level_builder', 'valid_margin_slices',
    'translation_scan_steps', 'return_warped', 'write_transforms', '_fixed_target',
})


def _default_affine_schedule(dim: int, preset: str = 'default', dof: str = 'affine') -> list:
    """Multi-resolution optimisation schedule (one dict per stage).

    level     : pyramid downsampling factor (avg-pool)                  iters : Adam steps
    dof       : 'rigid' (translation + rotation) or 'affine' (+ log-scale + shear)
    lr        : per-parameter-group learning rates (t, omega, scale, shear)
    eta_min   : cosine-annealing floor for the learning rates in absolute parameter units (None = constant)
    eta_frac  : cosine-annealing floor as a FRACTION of each group's learning rate (preferred; scale-free)
    step      : (translation, rotation, log-scale, shear) displacement of the sampled points per optimiser step, in voxels of the
                finest fixed voxel; converted to parameter units with the physical-shift scales (``core.parameter_scales``), so a
                schedule behaves the same at any image spacing and object size. ``lr`` (absolute parameter units) is still accepted.
    select    : if True, keep only the best path (full-sample MI at this level) after the stage
    full_grid : if True, this stage uses the voxel grid (regular stride = 1/sampling) instead of
                the random point sample — exact/regular objective, ANTs-like
    sampling  : per-stage regular sampling fraction for full_grid stages (default sampling_percentage)
    optimizer : 'adam' (default) or 'lbfgs' (strong-Wolfe L-BFGS, `iters` = max iterations)

    Presets (3-D), chosen on the 90-pair Mindboggle cohort against ANTs C++ Affine
    (results/affine_baseline/; updated 2026-10-21 with foreground-calibrated parameter_scales):
      'default'  : For 12-DOF affine (C3): L4 rigid (100% full_grid, select) -> L3 affine (100% full_grid, 100 it)
                   -> L2 affine (10% strided full_grid, 100 it) -> L1 affine (2% strided full_grid, 40 it);
                   32 bins. Beats ANTs on 8/10 pairs (mean +0.0021, 0.3524 vs 0.3503), ~8 s on MPS.
                   For 6-DOF rigid: L4 -> L2 -> L1 (voxel-scaled L-BFGS polish).
      'accurate' : 4-level dense/strided schedule with 50% L2 and 10% L1 full_grid sampling.
      'fast'     : L4 rigid (select) -> L2 affine -> L1 affine, strided full_grid (50% / 5% / 1%), ~4-6 s.
    """
    if dim == 3:
        if dof == 'rigid':
            if preset == 'accurate':
                return [
                    dict(level=4, iters=50, dof='rigid',  step=(0.50, 0.24, 0.0, 0.0),       eta_frac=0.05,  select=False, full_grid=True, sampling=1.0),
                    dict(level=2, iters=100, dof='rigid', step=(0.15, 0.15, 0.0675, 0.045),  eta_frac=0.067, select=True,  full_grid=True, sampling=0.5),
                    dict(level=1, iters=40, dof='rigid',  step=(0.02, 0.06, 0.0225, 0.0225), optimizer='lbfgs', select=False, sampling=0.10),
                ]
            if preset == 'fast':
                return [
                    dict(level=4, iters=50, dof='rigid',  step=(0.50, 0.24, 0.0, 0.0),       eta_frac=0.05,  select=False, sampling=0.50),
                    dict(level=2, iters=50, dof='rigid',  step=(0.15, 0.15, 0.0675, 0.045),  eta_frac=0.067, select=True,  sampling=0.05),
                    dict(level=1, iters=30, dof='rigid',  step=(0.02, 0.06, 0.0225, 0.0225), eta_frac=0.02,  select=False, sampling=0.01),
                ]
            return [
                dict(level=4, iters=50, dof='rigid',  step=(0.50, 0.24, 0.0, 0.0),       eta_frac=0.05,  select=False, sampling=1.0),
                dict(level=2, iters=100, dof='rigid', step=(0.15, 0.15, 0.0675, 0.045),  eta_frac=0.067, select=True,  sampling=0.10),
                dict(level=1, iters=40, dof='rigid',  step=(0.02, 0.06, 0.0225, 0.0225), optimizer='lbfgs', select=False, sampling=0.10),
            ]
        if preset == 'accurate':
            return [
                dict(level=8, iters=50,  dof='rigid',  step=(1.20, 0.375, 0.0, 0.0),    eta_frac=0.05,  select=False, full_grid=True, sampling=1.0),
                dict(level=4, iters=50,  dof='rigid',  step=(0.50, 0.375, 0.0, 0.0),    eta_frac=0.05,  select=False, full_grid=True, sampling=1.0),
                dict(level=3, iters=100, dof='affine', step=(0.45, 0.320, 0.28, 0.200), eta_frac=0.067, select=True,  full_grid=True, sampling=1.0),
                dict(level=2, iters=100, dof='affine', step=(0.15, 0.180, 0.10, 0.080), eta_frac=0.067, select=False, full_grid=True, sampling=0.50),
                dict(level=1, iters=40,  dof='affine', step=(0.02, 0.060, 0.030, 0.030), eta_frac=0.02, select=False, full_grid=True, sampling=0.10),
            ]
        if preset == 'fast':
            return [
                dict(level=8, iters=40, dof='rigid',  step=(1.20, 0.375, 0.0, 0.0),    eta_frac=0.05,  select=False, full_grid=True, sampling=0.50),
                dict(level=4, iters=50, dof='rigid',  step=(0.50, 0.375, 0.0, 0.0),    eta_frac=0.05,  select=True,  full_grid=True, sampling=0.50),
                dict(level=2, iters=60, dof='affine', step=(0.25, 0.220, 0.20, 0.150), eta_frac=0.067, select=False, full_grid=True, sampling=0.05),
                dict(level=1, iters=30, dof='affine', step=(0.02, 0.060, 0.030, 0.030), eta_frac=0.02, select=False, full_grid=True, sampling=0.01),
            ]
        # Default 3-D 12-DOF affine schedule: coarse-to-fine strided full-grid pyramid (L8 -> L4 -> L3 -> L2 -> L1)
        # with foreground-calibrated physical parameter scales (core.parameter_scales) and stage-voxel-proportional
        # step sizes so large partial-FOV / body translations (20-80 mm) and inter-subject organ/torso scale differences
        # (10-25%) converge cleanly while preserving sub-tenth-millimetre final polish at L1.
        return [
            dict(level=8, iters=50,  dof='rigid',  step=(1.20, 0.35, 0.0, 0.0),     eta_frac=0.05,  select=False, full_grid=True, sampling=1.0),
            dict(level=4, iters=50,  dof='rigid',  step=(0.50, 0.30, 0.0, 0.0),     eta_frac=0.05,  select=True,  full_grid=True, sampling=1.0),
            dict(level=3, iters=100, dof='affine', step=(0.45, 0.32, 0.28, 0.200),  eta_frac=0.067, select=False, full_grid=True, sampling=1.0),
            dict(level=2, iters=60,  dof='affine', step=(0.15, 0.18, 0.10, 0.080),  eta_frac=0.067, select=False, full_grid=True, sampling=0.10),
            dict(level=1, iters=30,  dof='affine', step=(0.02, 0.06, 0.03, 0.030),  eta_frac=0.02,  select=False, full_grid=True, sampling=0.02),
        ]
    return [
        # 2-D keeps the validated absolute learning rates and fixed Adam blocks (scattered SyN, dewarp, 2-D benchmarks were tuned on them)
        dict(level=2, iters=50, dof='affine', lr=(0.015, 0.005, 0.003, 0.002), eta_min=0.001, select=True),
        dict(level=1, iters=30, dof='affine', lr=(0.005, 0.002, 0.001, 0.001), eta_min=1e-4,  select=False),
    ]


def _build_schedule_from_levels(
    levels,
    iterations=None,
    dof: str = 'affine',
    preset: str = 'default',
) -> list:
    """Build a multi-resolution affine optimization schedule from explicit pyramid levels.

    Parameters
    ----------
    levels : int or sequence of int
        Pyramid downsampling factors (shrink factors), coarse-to-fine (e.g. [4, 2, 1] or [8, 4, 2, 1]).
    iterations : int or sequence of int, optional
        Optimization iterations per level. If omitted, default iterations matching the preset are used.
    dof : {'affine', 'rigid'}, default 'affine'
        Degrees of freedom. 'rigid' enforces translation + rotation on all stages. 'affine' starts
        with rigid on the coarsest stage and refines affine on subsequent stages.
    preset : {'default', 'accurate', 'fast'}, default 'default'
        Named preset governing sampling fractions and optimizer defaults.
    """
    if isinstance(levels, (int, np.integer)):
        levels_list = [int(levels)]
    else:
        levels_list = [int(lvl) for lvl in levels]

    if not levels_list:
        raise ValueError("levels must be a non-empty sequence of positive integers")

    # Ensure coarse-to-fine order for multi-resolution stages
    if len(levels_list) > 1 and levels_list[0] < levels_list[-1]:
        levels_list = list(reversed(levels_list))
        if iterations is not None and not isinstance(iterations, (int, np.integer)):
            iterations = list(reversed(list(iterations)))

    n_stages = len(levels_list)

    if iterations is not None:
        if isinstance(iterations, (int, np.integer)):
            iters_list = [int(iterations)] * n_stages
        else:
            iters_list = [int(it) for it in iterations]
            if len(iters_list) < n_stages:
                iters_list = iters_list + [iters_list[-1]] * (n_stages - len(iters_list))
            elif len(iters_list) > n_stages:
                iters_list = iters_list[:n_stages]
    else:
        if n_stages == 1:
            iters_list = [50 if preset != 'fast' else 30]
        elif n_stages == 2:
            iters_list = [50, 40] if preset != 'fast' else [30, 20]
        elif n_stages == 3:
            iters_list = [50, 100, 40] if preset != 'fast' else [50, 50, 30]
        else:
            iters_list = [50] + [100] * (n_stages - 2) + [40]

    schedule = []
    for i, (lvl, iters) in enumerate(zip(levels_list, iters_list)):
        stage_dof = 'rigid' if (dof == 'rigid' or (i == 0 and n_stages > 1)) else 'affine'
        select = (i == 1) if n_stages > 1 else True

        if preset == 'fast':
            if lvl >= 4:
                sampling = 0.50
            elif lvl >= 2:
                sampling = 0.05
            else:
                sampling = 0.01
        elif preset == 'accurate':
            if lvl >= 4:
                sampling = 1.0
            elif lvl >= 2:
                sampling = 0.50
            else:
                sampling = 0.10
        else:  # default
            if lvl >= 4:
                sampling = 1.0
            elif lvl >= 2:
                sampling = 0.10
            else:
                sampling = 0.02

        if stage_dof == 'rigid':
            step = (0.15 * float(max(lvl, 1)), 0.30, 0.0, 0.0)
            eta_frac = 0.05
        else:
            if lvl >= 3:
                step = (0.20, 0.22, 0.10, 0.07)
                eta_frac = 0.067
            elif lvl >= 2:
                step = (0.08, 0.15, 0.07, 0.05)
                eta_frac = 0.067
            else:
                step = (0.02, 0.06, 0.03, 0.03)
                eta_frac = 0.02

        stage = dict(
            level=lvl,
            iters=int(iters),
            dof=stage_dof,
            step=step,
            eta_frac=eta_frac,
            select=select,
            sampling=sampling,
        )
        if preset == 'accurate' and lvl >= 2:
            stage['full_grid'] = True

        schedule.append(stage)

    return schedule


def _parse_initial_affine(path: str, dim: int):
    """ITK .mat (AffineTransform / MatrixOffsetTransformBase) -> (A [dim,dim], t [dim], center [dim])
    with y = A (x - c) + c + t.  Returns None when unreadable."""
    try:
        tx = ants.read_transform(path)
        p = np.array(tx.parameters, dtype=np.float64)
        A = p[:dim * dim].reshape(dim, dim)
        t = p[dim * dim:dim * dim + dim]
        c = np.array(tx.fixed_parameters, dtype=np.float64)[:dim] if len(tx.fixed_parameters) >= dim else np.zeros(dim)
        return A, t, c
    except Exception:
        return None


def _se3_distance(A1: np.ndarray, t1: np.ndarray, A2: np.ndarray, t2: np.ndarray, domain_diam: float = 200.0) -> float:
    """Riemannian geodesic distance on SE(3) between candidate transforms (A1, t1) and (A2, t2).

    d(T1, T2) = theta(R1, R2) + ||t1 - t2||_2 / domain_diam
    where theta(R1, R2) is the exact geodesic distance on SO(3).
    """
    dim = A1.shape[0]
    if dim == 3:
        U1, _, V1t = np.linalg.svd(A1[:3, :3])
        R1 = U1 @ V1t
        if np.linalg.det(R1) < 0:
            R1 = U1 @ np.diag([1.0, 1.0, -1.0]) @ V1t
        U2, _, V2t = np.linalg.svd(A2[:3, :3])
        R2 = U2 @ V2t
        if np.linalg.det(R2) < 0:
            R2 = U2 @ np.diag([1.0, 1.0, -1.0]) @ V2t
        R_rel = R1.T @ R2
        tr = np.clip((np.trace(R_rel) - 1.0) / 2.0, -1.0, 1.0)
        theta = float(np.arccos(tr))  # range [0, pi]
    else:
        theta1 = np.arctan2(A1[1, 0], A1[0, 0])
        theta2 = np.arctan2(A2[1, 0], A2[0, 0])
        dth = abs(theta1 - theta2) % (2.0 * np.pi)
        theta = float(min(dth, 2.0 * np.pi - dth))

    dt = float(np.linalg.norm(t1 - t2) / max(domain_diam, 1.0))
    return theta + dt


def _cluster_candidates_se3(
    scored_candidates: list,
    n_starts: int,
    cluster_threshold: float = 0.35,  # ~20 degrees
    domain_diam: float = 200.0,
) -> list:
    """Clusters candidate transforms by SE(3) Riemannian distance and selects the best representative
    from each distinct cluster to guarantee hypothesis diversity across capture basins."""
    if len(scored_candidates) <= n_starts:
        return scored_candidates

    # scored_candidates is sorted by loss (lowest loss first): [(loss, name, A, t), ...]
    clusters = []
    for cand in scored_candidates:
        loss, name, A, t = cand
        assigned = False
        for cl in clusters:
            rep = cl[0]
            dist = _se3_distance(A, t, rep[2], rep[3], domain_diam=domain_diam)
            if dist < cluster_threshold:
                cl.append(cand)
                assigned = True
                break
        if not assigned:
            clusters.append([cand])

    selected = [cl[0] for cl in clusters]
    if len(selected) >= n_starts:
        return selected[:n_starts]

    already_selected_names = {c[1] for c in selected}
    remaining = [c for c in scored_candidates if c[1] not in already_selected_names]
    selected.extend(remaining[:n_starts - len(selected)])
    return selected


def _extract_landmark_candidate(fixed: ants.ANTsImage, moving: ants.ANTsImage, com_f: np.ndarray,
                                low_res_spacing: float = 4.0, max_kpts: int = 96) -> tuple:
    """Extracts a fast, coarse physical-space Landmark RANSAC candidate (A, t) for robust_affine.

    Uses ``match_sift3d_with_rotation_search`` (PCA-seeded iterative rotation refinement +
    affine RANSAC at 2 mm) instead of the older naive 4 mm SIFT3D approach.  The PCA seeds
    handle large inter-scanner orientation differences; the affine RANSAC provides a full
    12-DOF starting point.  Runtime ≈ 4 s on MPS — well within the ≈24 s budget vs ANTs.
    """
    try:
        from .landmarks.orient import match_sift3d_with_rotation_search
        dim = fixed.dimension
        if dim != 3:
            return None

        sp_coarse = (2.0, 2.0, 2.0)
        # linear (central cap_ants_image); ants.resample_image defaults to NEAREST-NEIGHBOUR, which aliased the SIFT input
        fi_coarse = cap_ants_image(fixed, sp_coarse[0])
        mi_coarse = cap_ants_image(moving, sp_coarse[0])

        res = match_sift3d_with_rotation_search(
            fi_coarse, mi_coarse,
            ratio_thresh=0.92,
            ransac_model='affine',
            inlier_thresh_mm=8.0,
            ransac_iter=5000,
        )
        M = res.get('affine')
        inliers = res.get('inliers', [])
        if M is None or len(inliers) < 6:
            return None

        A_lm = M[:3, :3].astype(np.float64)
        det_A = float(np.linalg.det(A_lm))
        if det_A < 0.4 or det_A > 2.5:
            return None

        t_lm = M[:3, 3].astype(np.float64)
        # Re-center to com_f: y = A_lm (x - com_f) + com_f + t_cand  where y = A_lm x + t_lm
        t_cand = A_lm @ com_f + t_lm - com_f
        return ('Landmarks_RANSAC', A_lm, t_cand)
    except Exception as exc:
        logger.debug("Landmark candidate extraction bypassed: %s", exc)
        return None


class _AffinePath:
    """One optimisation path: A = R(omega) @ B @ diag(exp(s)) @ Shear(sh); y = A (x - C) + C + t."""

    def __init__(self, B: np.ndarray, t0: np.ndarray, dim: int, device, name: str, spacing: tuple = None):
        self.dim, self.name = dim, name
        self.B = torch.tensor(B, dtype=torch.float32, device=device)
        self.t = torch.tensor(t0, dtype=torch.float32, device=device, requires_grad=True)
        self.omega = torch.zeros(3 if dim == 3 else 1, dtype=torch.float32, device=device, requires_grad=True)
        self.scale = torch.zeros(dim, dtype=torch.float32, device=device, requires_grad=True)
        self.shear = torch.zeros(3 if dim == 3 else 1, dtype=torch.float32, device=device, requires_grad=True)

        # Anisotropy weights for Lie algebra Tikhonov shrinkage
        self.w_scale = None
        self.w_shear = None
        if spacing is not None:
            sp = np.asarray(spacing, dtype=np.float32)[:dim]
            s_min = max(float(sp.min()), 1e-4)
            w = sp / s_min  # e.g. [1.0, 1.0, 6.0]
            self.w_scale = torch.tensor(w, dtype=torch.float32, device=device)
            if dim == 3:
                # shear components: 0: xy (w0*w1), 1: xz (w0*w2), 2: yz (w1*w2)
                w_sh = [w[0] * w[1], w[0] * w[2], w[1] * w[2]]
                self.w_shear = torch.tensor(w_sh, dtype=torch.float32, device=device)
            else:
                self.w_shear = torch.tensor([w[0] * w[1]], dtype=torch.float32, device=device)

    def regularization_loss(self, dof: str, lambda_shear: float = 0.02, lambda_scale: float = 0.01) -> torch.Tensor:
        """Tikhonov penalty lambda_scale * sum(w * s^2) + lambda_shear * sum(w * sh^2) on the
        log-scales and shears (w: spacing anisotropy weights, 1 without spacing); 0 unless
        ``dof == 'affine'``."""
        if dof != 'affine':
            return torch.tensor(0.0, device=self.t.device)
        reg = torch.tensor(0.0, device=self.t.device)
        if self.w_scale is not None:
            reg = reg + lambda_scale * torch.sum(self.w_scale * (self.scale ** 2))
        else:
            reg = reg + lambda_scale * torch.sum(self.scale ** 2)
        if self.w_shear is not None:
            reg = reg + lambda_shear * torch.sum(self.w_shear * (self.shear ** 2))
        else:
            reg = reg + lambda_shear * torch.sum(self.shear ** 2)
        return reg

    def matrix(self, dof: str) -> torch.Tensor:
        """Linear part A = R(omega) @ B, times diag(exp(clamp(s, -0.4, 0.4))) @ Shear for
        ``dof == 'affine'``."""
        dim = self.dim
        R = _rodrigues_rotation_matrix_3d(self.omega) if dim == 3 else _rotation_matrix_2d(self.omega[0])
        A = R @ self.B
        if dof == 'affine':
            S = torch.diag(torch.exp(torch.clamp(self.scale, -0.4, 0.4)))
            Sh = torch.eye(dim, device=A.device, dtype=A.dtype)
            if dim == 3:
                Sh = Sh.clone(); Sh[0, 1] = self.shear[0]; Sh[0, 2] = self.shear[1]; Sh[1, 2] = self.shear[2]
            else:
                Sh = Sh.clone(); Sh[0, 1] = self.shear[0]
            A = A @ S @ Sh
        return A

    def params(self, dof: str, lr):
        """Optimiser parameter groups: t and omega with lr[0], lr[1]; plus scale and shear with
        lr[2], lr[3] for ``dof == 'affine'``."""
        groups = [{'params': [self.t], 'lr': lr[0]}, {'params': [self.omega], 'lr': lr[1]}]
        if dof == 'affine':
            groups += [{'params': [self.scale], 'lr': lr[2]}, {'params': [self.shear], 'lr': lr[3]}]
        return groups

    @torch.no_grad()
    def clamp_(self):
        """In place: log-scales and shears to [-0.35, 0.35], rotation vector to [-pi/3, pi/3]."""
        self.scale.clamp_(-0.35, 0.35); self.shear.clamp_(-0.35, 0.35); self.omega.clamp_(-np.pi / 3, np.pi / 3)

    @torch.no_grad()
    def numpy_affine(self):
        """(A, t) as float64 arrays, A built with the full affine parameterisation."""
        A = self.matrix('affine').detach().cpu().numpy().astype(np.float64)
        return A, self.t.detach().cpu().numpy().astype(np.float64)


# An image whose largest/smallest voxel spacing exceeds this is "anisotropic": its pyramid levels are
# built in millimetres (isotropic working grids) instead of by pooling voxels (see pyramid.mm_iso).
ANISOTROPY_RESAMPLE_RATIO = 1.25

# self-check slack (loss units; Mattes MI loss is O(0.1-1)): the optimised pose may score at most this much worse
# than the best trivial baseline at the coarse level before robust_affine raises. The optimiser works on finer, point-sampled
# levels and the check on the coarse full grid, so for a pair whose start is already the optimum they disagree by a few percent
# of the loss (a 16 x 24 x 20 pair: 0.0098 of 0.42, 2.3 percent): the slack is the larger of an absolute floor and a fraction of the
# baseline loss. A failed solution is far outside it (a pose 60 mm off scores 0.09 against a baseline of 0.18).
SELF_CHECK_TOLERANCE = 5e-3
SELF_CHECK_RELATIVE_TOLERANCE = 0.05


def _check_nonneg_int(name: str, value) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"{name} must be a non-negative integer (0 disables), got {value!r}")
    return int(value)


def _spacing_ratio(spacing) -> float:
    sp = [float(x) for x in spacing]
    return max(sp) / max(min(sp), 1e-12)


def _analyze_volume_support_3d(img: ants.ANTsImage, img_norm: ants.ANTsImage) -> dict:
    """Inspect 3-D physical support in LPS (mm): enclosed trunk bbox vs. truncated internal window."""
    arr = img.numpy()
    amin, amax = float(arr.min()), float(arr.max())
    is_hu = bool(amin <= -500.0 and amax >= 100.0)
    if is_hu:
        fg = arr > -200.0
        border_fg_frac = 0.0
    else:
        n_arr = img_norm.numpy()
        pos = n_arr[n_arr > 0.01]
        thr = max(0.05, float(np.percentile(pos, 20.0))) if pos.size >= 64 else 0.05
        fg = n_arr > thr
        nx, ny, _ = fg.shape
        if nx >= 8 and ny >= 8:
            bmask = np.zeros_like(fg, dtype=bool)
            bmask[0, :, :] = bmask[-1, :, :] = bmask[:, 0, :] = bmask[:, -1, :] = True
            border_fg_frac = float(fg[bmask].mean())
        else:
            border_fg_frac = 0.0

    sp = np.asarray(img.spacing[:3], dtype=np.float64)
    org = np.asarray(img.origin[:3], dtype=np.float64)
    dr = np.asarray(img.direction, dtype=np.float64).reshape(3, 3)
    ext_world = np.abs(dr) @ (np.asarray(img.shape[:3], dtype=np.float64) * sp)
    face_touch_img = np.array([
        [float(fg[0, :, :].mean()), float(fg[-1, :, :].mean())],
        [float(fg[:, 0, :].mean()), float(fg[:, -1, :].mean())],
        [float(fg[:, :, 0].mean()), float(fg[:, :, -1].mean())],
    ], dtype=np.float64)
    end_touch_img = 0.5 * (face_touch_img[:, 0] + face_touch_img[:, 1])
    end_touch_lps = np.abs(dr) @ end_touch_img
    is_internal_fov = bool(
        not is_hu
        and border_fg_frac >= 0.25
        and float(ext_world.min()) >= 25.0
        and float(np.sort(ext_world)[-2]) < 320.0
    )

    # Downsampled largest-component trunk bounding box in physical LPS (mm)
    stride = tuple(max(1, int(round(4.0 / max(float(s), 1e-3)))) for s in sp)
    fg_sub = fg[::stride[0], ::stride[1], ::stride[2]]
    if not is_internal_fov and int(fg_sub.sum()) >= 32:
        try:
            sub_sp = tuple(float(s * st) for s, st in zip(sp, stride))
            fg_img = ants.from_numpy(fg_sub.astype(np.float32), origin=tuple(org), spacing=sub_sp, direction=dr)
            fg_lcc = ants.iMath(fg_img, "GetLargestComponent").numpy() > 0.5
            if int(fg_lcc.sum()) >= 16:
                fg_sub = fg_lcc
        except Exception:
            pass
    idx_sub = np.argwhere(fg_sub)
    if len(idx_sub) >= 16:
        idx_full = idx_sub.astype(np.float64) * np.asarray(stride, dtype=np.float64)
        pts_lps = (dr @ (idx_full * sp).T).T + org
        lo = np.percentile(pts_lps, 5.0, axis=0)
        hi = np.percentile(pts_lps, 95.0, axis=0)
        center_lps = 0.5 * (lo + hi)
        span_lps = np.maximum(hi - lo, 10.0)
    else:
        center_lps = org + dr @ (0.5 * (np.asarray(img.shape[:3], dtype=np.float64) - 1.0) * sp)
        span_lps = np.maximum(ext_world, 10.0)

    return {
        "is_hu": is_hu,
        "is_internal_fov": is_internal_fov,
        "border_fg_frac": border_fg_frac,
        "face_touch_img": face_touch_img,
        "end_touch_lps": end_touch_lps,
        "center_lps": center_lps,
        "span_lps": span_lps,
        "ext_world": ext_world,
    }


def _ct_axial_tomography_anchor_3d(
    fixed: ants.ANTsImage,
    moving: ants.ANTsImage,
    asym_axis_lps: int = 2,
    step_mm: float = 4.0,
):
    """1-D calibrated Hounsfield cross-sectional area tomography along ``asym_axis_lps``.

    Computes couch-free body-hull cross-sectional tissue-fraction curves
    ``[enclosed_lung, adipose, parenchyma, cortical_bone]`` at 4 mm spacing and solves
    for the cranio-caudal physical translation ``tz_lps`` and transverse hull scale.
    """
    import scipy.ndimage as ndi

    def _profile_one(img: ants.ANTsImage):
        im_iso = cap_ants_image(img, max_resolution_mm=step_mm, policy='mm_iso')
        arr = im_iso.numpy()
        sp = np.asarray(im_iso.spacing[:3], dtype=np.float64)
        org = np.asarray(im_iso.origin[:3], dtype=np.float64)
        dr = np.asarray(im_iso.direction, dtype=np.float64).reshape(3, 3)
        img_ax = int(np.argmax(np.abs(dr[asym_axis_lps, :])))
        arr_ax = np.moveaxis(arr, img_ax, 2) if img_ax != 2 else arr
        in_axes_img = [i for i in range(3) if i != img_ax]
        px_cm2 = float(sp[in_axes_img[0]] * sp[in_axes_img[1]]) / 100.0
        nz = int(arr_ax.shape[2])
        if nz < 6:
            return None
        ijk = np.zeros((nz, 3), dtype=np.float64)
        ijk[:, img_ax] = np.arange(nz, dtype=np.float64)
        s_mm = ((dr @ (ijk * sp).T).T + org)[:, asym_axis_lps]
        if s_mm[-1] < s_mm[0]:
            s_mm = s_mm[::-1]
            arr_ax = arr_ax[:, :, ::-1]
            flipped = True
        else:
            flipped = False

        prof = np.zeros((nz, 4), dtype=np.float64)
        c_slice = np.zeros((nz, 3), dtype=np.float64)
        w_slice = np.zeros((nz, 3), dtype=np.float64)
        valid_slice = np.zeros(nz, dtype=bool)
        st3 = np.ones((3, 3), dtype=bool)
        for k in range(nz):
            sl = arr_ax[:, :, k]
            solid = ndi.binary_opening(sl > -200.0, structure=st3)
            lbl, n_cc = ndi.label(solid)
            if n_cc > 0:
                cnts = np.bincount(lbl.ravel())
                cnts[0] = 0
                hull = ndi.binary_fill_holes(lbl == int(np.argmax(cnts)))
            else:
                hull = sl > -200.0
            n_hull = int(hull.sum())
            if n_hull >= 25:
                lung = hull & (sl > -920.0) & (sl < -400.0)
                fat = hull & (sl >= -150.0) & (sl < -30.0)
                paren = hull & (sl >= 10.0) & (sl < 220.0)
                bone = hull & (sl >= 250.0)
                # Per-slice fractional tissue composition in [0, 1] (invariant to shoulders/arms/girth)
                prof[k] = [
                    float(lung.sum()) / n_hull,
                    float(fat.sum()) / n_hull,
                    float(paren.sum()) / n_hull,
                    float(bone.sum()) / n_hull,
                ]
                pts = np.argwhere(hull)
                lo_ij, hi_ij = pts.min(axis=0), pts.max(axis=0)
                k_orig = (nz - 1 - k) if flipped else k
                p_lo, p_hi = np.zeros(3), np.zeros(3)
                p_lo[in_axes_img[0]], p_lo[in_axes_img[1]], p_lo[img_ax] = lo_ij[0], lo_ij[1], k_orig
                p_hi[in_axes_img[0]], p_hi[in_axes_img[1]], p_hi[img_ax] = hi_ij[0], hi_ij[1], k_orig
                lps_a = dr @ (p_lo * sp) + org
                lps_b = dr @ (p_hi * sp) + org
                c_slice[k] = 0.5 * (lps_a + lps_b)
                w_slice[k] = np.abs(lps_b - lps_a)
                valid_slice[k] = True

        if int(valid_slice.sum()) < 6:
            return None
        return s_mm, prof, c_slice, w_slice, valid_slice

    p_fix = _profile_one(fixed)
    p_mov = _profile_one(moving)
    if p_fix is None or p_mov is None:
        return None
    z0, f0, cs0, ws0, vs0 = p_fix
    z1, f1, cs1, ws1, vs1 = p_mov
    len0, len1 = float(z0[-1] - z0[0]), float(z1[-1] - z1[0])
    min_ov = 0.80 * min(len0, len1)
    tz_min = float(z1[0] - z0[-1]) + min_ov
    tz_max = float(z1[-1] - z0[0]) - min_ov
    if tz_max < tz_min:
        mid = 0.5 * ((z1[0] + z1[-1]) - (z0[0] + z0[-1]))
        tz_min, tz_max = mid - 20.0, mid + 20.0

    weights = np.array([2.5, 0.6, 1.4, 2.2], dtype=np.float64)
    best_err, best_tz = float('inf'), 0.5 * (tz_min + tz_max)
    for tz in np.arange(tz_min, tz_max + 0.5, step_mm):
        zq = z0 + tz
        valid = vs0 & (zq >= z1[0]) & (zq <= z1[-1])
        if int(valid.sum()) < 6:
            continue
        f1_i = np.stack([np.interp(zq[valid], z1[vs1], f1[vs1, c]) for c in range(4)], axis=1)
        diff = np.abs(f0[valid] - f1_i) * weights
        if int(valid.sum()) >= 10:
            df0 = np.gradient(f0[valid], axis=0)
            df1 = np.gradient(f1_i, axis=0)
            err = float(diff.mean() + 2.0 * (np.abs(df0 - df1) * weights).mean())
        else:
            err = float(diff.mean())
        if err < best_err:
            best_err, best_tz = err, float(tz)

    # Measure transverse center & trunk width strictly over the matched overlap slab (excludes shoulders/legs outside overlap)
    ov0 = vs0 & ((z0 + best_tz) >= z1[0]) & ((z0 + best_tz) <= z1[-1])
    ov1 = vs1 & (z1 >= (z0[0] + best_tz)) & (z1 <= (z0[-1] + best_tz))
    c0 = np.median(cs0[ov0 if int(ov0.sum()) >= 4 else vs0], axis=0)
    w0 = np.maximum(np.median(ws0[ov0 if int(ov0.sum()) >= 4 else vs0], axis=0), 50.0)
    c1 = np.median(cs1[ov1 if int(ov1.sum()) >= 4 else vs1], axis=0)
    w1 = np.maximum(np.median(ws1[ov1 if int(ov1.sum()) >= 4 else vs1], axis=0), 50.0)

    s_diag = [
        1.0 if i == asym_axis_lps else float(np.clip(w1[i] / max(w0[i], 10.0), 0.72, 1.55))
        for i in range(3)
    ]
    z_ov_mid_f = float(np.median(z0[ov0])) if int(ov0.sum()) >= 4 else 0.5 * float(z0[0] + z0[-1])
    c_anchor_f = c0.copy(); c_anchor_f[asym_axis_lps] = z_ov_mid_f
    c_anchor_m = c1.copy(); c_anchor_m[asym_axis_lps] = z_ov_mid_f + best_tz
    return {
        "axis_lps": int(asym_axis_lps),
        "tz_lps": float(best_tz),
        "A_tomo": np.diag(s_diag),
        "c_anchor_f": c_anchor_f,
        "c_anchor_m": c_anchor_m,
        "profile_err": float(best_err),
    }


def _compute_level_mind_zyx_3d(
    vol_zyx: torch.Tensor,
    sp_lvl_xyz: list,
    dir_xyz_np: np.ndarray,
    min_offset_mm: float = 0.0,
) -> torch.Tensor:
    """6-axis physical-LPS MIND descriptor on a [1, 1, nz, ny, nx] tensor (MPS-safe, zero F.pad)."""
    nz, ny, nx = (int(x) for x in vol_zyx.shape[2:])
    p_sz = 3 if min(nz, ny, nx) < 32 else 5
    d_mm = max(float(min_offset_mm), 1.5 * min(float(s) for s in sp_lvl_xyz))
    offs_lps = np.array([
        [-d_mm, 0.0, 0.0], [d_mm, 0.0, 0.0],
        [0.0, -d_mm, 0.0], [0.0, d_mm, 0.0],
        [0.0, 0.0, -d_mm], [0.0, 0.0, d_mm],
    ], dtype=np.float64)
    vox_xyz = (dir_xyz_np.T @ offs_lps.T).T / np.maximum(np.asarray(sp_lvl_xyz, dtype=np.float64), 1e-4)

    from .core.smoothing import separable_1d_filter

    k_box = torch.full((p_sz,), 1.0 / float(p_sz), device=vol_zyx.device, dtype=vol_zyx.dtype)
    box_kernels = (k_box, k_box, k_box)
    avg_i = separable_1d_filter(vol_zyx, box_kernels)
    avg_i2 = separable_1d_filter(vol_zyx * vol_zyx, box_kernels)
    var = (avg_i2 - avg_i * avg_i).clamp_min(1e-6)

    def _slice_pair(size: int, shift: int):
        if shift == 0:
            return slice(None), slice(None)
        if shift > 0:
            return slice(shift, size), slice(0, size - shift)
        return slice(0, size + shift), slice(-shift, size)

    chans = []
    for row in vox_xyz:
        r = np.rint(row).astype(int)
        if np.all(r == 0):
            a = int(np.argmax(np.abs(row)))
            r[a] = 1 if row[a] >= 0 else -1
        dx = int(np.clip(r[0], -(nx - 1), nx - 1))
        dy = int(np.clip(r[1], -(ny - 1), ny - 1))
        dz = int(np.clip(r[2], -(nz - 1), nz - 1))
        shifted = torch.zeros_like(vol_zyx)
        sz_s, sz_d = _slice_pair(nz, dz)
        sy_s, sy_d = _slice_pair(ny, dy)
        sx_s, sx_d = _slice_pair(nx, dx)
        shifted[:, :, sz_d, sy_d, sx_d] = vol_zyx[:, :, sz_s, sy_s, sx_s]
        ssd = separable_1d_filter((vol_zyx - shifted).pow(2), box_kernels)
        chans.append(torch.exp(-ssd / var))
    return torch.cat(chans, dim=1).contiguous()


def _run_pytorch_affine_solver(fixed: ants.ANTsImage, moving: ants.ANTsImage, initial_tx_path: str = None,
                               device: str = 'auto', verbose: bool = False, multi_start: bool = True,
                               n_starts: int = 3, cone_angles_deg: list = None, seed: int = 42,
                               schedule: list = None, preset: str = 'default', levels: list = None,
                               iterations: list = None, reg_iterations: list = None,
                               sampling_percentage: float = None, num_bins: int = 32,
                               n_sample_points: int = None, fixed_range=(0.0, 1.0), mask_mode: str = 'none',
                               smooth_sigma_per_level: float = 0.0, fg_dice_weight: float = 0.0,
                               fg_level: float = 0.01, sample_weighting: str = 'uniform',
                               sample_seed: int = None, enable_landmarks: bool = False,
                               lambda_shear: float = 0.02, lambda_scale: float = 0.01,
                               cluster_threshold: float = 0.35,
                               wide_angles: bool = False, max_pyramid_voxels: int = 2 ** 24, _level_builder=None,
                               convergence_tol_vox: float = 0.05, max_extend_factor: int = 4, max_sample_points: int = 250000,
                               valid_margin_slices: int = 1, translation_scan_steps: int = 0,
                               return_warped: bool = True, write_transforms: bool = True, **kwargs) -> dict:
    """
    Native PyTorch multi-resolution affine solver (``mode='pytorch'``), Mattes MI objective.

    Deterministic by construction: seeded candidate generation, fixed-bound MI with the
    deterministic Parzen histogram, and (optionally) a fixed seeded point sample per level.

    Parameters
    ----------
    initial_tx_path : str, optional
        ITK ``.mat`` used as an additional start candidate (and as the base matrix of that path).
    multi_start, n_starts, cone_angles_deg : list, optional
        Coarse-level candidate search: identity-at-CoM plus single-axis cone rotations
        (default ±6°, ±12°, ±18°, ±24° — 8 values at 6° step); the ``n_starts`` (default 3) best MI
        candidates are optimised in parallel until the ``select`` stage of the schedule, then only the
        best path continues.  The ±24° range is required to capture the large inter-scanner brain
        orientation differences that ANTs finds at its own coarse pyramid levels (see §AFFINE_GUIDE);
        finer steps cluster together and get pruned by the SE(3) diversity filter.
    schedule : list of dict
        See ``_default_affine_schedule``.  Any stage key may be overridden.
    preset : {'default', 'accurate', 'fast'}
        Named schedule (ignored when ``schedule`` is given).
    levels : int or sequence of int, optional
        Explicit pyramid downsampling shrink factors (e.g. [4, 2, 1] or [8, 4, 2, 1]).
    iterations : int or sequence of int, optional
        Optimization iterations per level (e.g. [50, 100, 40]).
    sampling_percentage : float, optional
        Fraction of domain voxels to sample at each pyramid level (e.g. 0.20 = 20% like ANTs,
        0.02 = 2% for fast high-throughput registration). Overrides or scales stage sampling.
    n_sample_points : int, optional
        Legacy absolute point count override (e.g. 150_000). None (default) calculates sample
        points dynamically from ``sampling_percentage``.
    num_bins, fixed_range
        Mattes MI settings (inputs are foreground-normalised to [0, 1]).
    smooth_sigma_per_level : float
        ANTs-style anti-aliased pyramid: before avg-pooling by ``level`` both images are
        Gaussian-smoothed with sigma = ``smooth_sigma_per_level * (level - 1)`` voxels
        (ANTs uses 3x2x1x0 vox for shrink 6x4x2x1, i.e. ~0.5-1 per level unit).  0 disables.
    sample_weighting : {'uniform', 'gradient'} or a ``syntx.sampling`` menu name
        Point-sample distribution over the fixed domain, drawn by ``syntx.sampling.draw_indices`` (seeded).
        'gradient' is the menu's ``gradient_floor`` entry: probability ∝ 0.1 + |∇fixed| / max|∇fixed|
        (Gumbel top-k), concentrating the MI estimate on tissue boundaries. ``mask_mode='fixed_fg'`` samples
        the strategy's region (above the fixed image's own noise floor, below its saturated top).
    sample_seed : int, optional
        Seed for the point sample only (default: ``seed``); lets an ensemble use different samples.
    fg_dice_weight : float
        Weight of an additional soft-Dice term between the fixed foreground mask and the
        warped moving foreground mask (evaluated on the same samples).  Cortical label
        overlap depends strongly on brain-outline alignment, which MI alone rewards only
        indirectly; 0 disables.
    mask_mode : {'none', 'union', 'fixed_fg'}
        Which voxels enter the MI histogram.  'none' (default): the whole fixed domain including
        background, as ANTs/ITK do without masks — on mbhard this reaches the ANTs affine Dice
        (0.326) where 'fixed_fg' plateaus at 0.31 because a moving brain spilling into fixed
        background is never penalised; 'union': fixed foreground OR warped moving foreground
        (transform-dependent sample set; slow variable-shape path on MPS).
    enable_landmarks : bool, default=False
        Whether to add a SIFT3D + PCA-seeded rotation-search (``match_sift3d_with_rotation_search``)
        candidate to the 3D multi-start pool.  Disabled by default because the candidate adds
        ≈4 s overhead and competes with cone candidates at L4 MI scoring; when it scores just
        well enough to enter the top-N, it can displace a superior cone candidate and regress
        the result on hard inter-scanner pairs (Mindboggle 90-pair benchmark, 2026-09-16).
        Enable explicitly for modalities without reliable small-rotation cone coverage, or via
        ``preset='accurate'``.
    lambda_shear, lambda_scale : float
        Anisotropy-weighted Tikhonov regularization penalties for affine shear and scaling.
    cluster_threshold : float, default=0.35
        SE(3) Riemannian geodesic clustering threshold in radians for hypothesis diversity.
    max_pyramid_voxels : int, default 2**24
        Anisotropic inputs (spacing ratio > ``ANISOTROPY_RESAMPLE_RATIO``) get millimetre-based
        pyramid levels: level L is an isotropic grid of spacing L x (finest native spacing),
        coarsened just enough to stay within this voxel count. Isotropic inputs are pooled by
        ``level`` voxels as before.
    valid_margin_slices : int, default 1
        Anisotropic FIXED image only (a no-op for an isotropic one): the outermost ``valid_margin_slices`` native slices at either
        end of the thick axis do not enter the Mattes metric (the slab-edge slice is partial-volume and has no counterpart in the
        moving image; including it biases a thin-slab pose along z by up to 26 mm on real neuromelanin data). 0 disables it.
        Must be a non-negative integer, otherwise ``ValueError``. See docs/PYRAMID.md.
    translation_scan_steps : int, default 0 (off)
        OPT-IN, anisotropic fixed image and ``multi_start`` only. Scores a lattice of +-``translation_scan_steps`` coarse-voxel
        translations around the CoM and phase-correlation starts (identity rotation, coarse level) and adds the two best well-separated
        points as further bases of the rotation-cone sweep. It fixes the one synthetic thin-slab failure (6:1, pose A: 4.4 -> 0.2 mm) and
        halves the 4:1 and 8:1 errors, but on the real neuromelanin pairs it moved sub-07 from 1.2 to 7.8 mm (a deeper coarse-level minimum
        with a worse native MI) and sub-01 from 0.4 to 1.5 mm, and costs about 40 percent more time, so it is not the default (docs/PYRAMID.md Section 13).

    Intensities: both images are always normalised with ``normalize_image(method='auto',
    force=True)`` (robust percentile clip to [0, 1]); an input already in [0, 1] is NOT passed through
    unchanged, so a min-max-squeezed image keeps no outlier-dominated range.
    """
    t0 = time.time()
    dim = fixed.dimension
    seed = 42 if seed is None else seed
    torch.manual_seed(seed); np.random.seed(seed)
    from .device import resolve_device as _resolve_device
    device_obj = torch.device(_resolve_device(device, task='affine'))
    _preuploaded_input_zyx = kwargs.pop('_preuploaded_input_zyx', None)
    dof = kwargs.get('dof', 'affine')
    if iterations is None:
        iterations = reg_iterations
    if iterations is None and 'reg_iterations' in kwargs:
        iterations = kwargs.pop('reg_iterations')
    if schedule is None:
        if levels is not None:
            schedule = _build_schedule_from_levels(levels, iterations=iterations, dof=dof, preset=preset)
        else:
            schedule = _default_affine_schedule(dim, preset, dof=dof)
            if iterations is not None:
                iters_list = [iterations] * len(schedule) if isinstance(iterations, (int, np.integer)) else list(iterations)
                for s_, it in zip(schedule, iters_list):
                    s_['iters'] = int(it)
    # Presets are tuned against real head-sized volumes (hundreds of voxels/axis); on a
    # small volume, downsampling by the coarsest preset level (e.g. 4x on a 16-voxel axis)
    # leaves only a handful of voxels per axis at that pyramid level. The Mattes MI estimate
    # on that few samples is unstable and can converge to a spurious degenerate optimum --
    # observed as scale contraction (det(A) << 1) in an otherwise-correct affine fit -- before
    # the finer levels ever get a chance to correct it. Clamp the coarsest usable level so the
    # smallest spatial axis retains at least MIN_VOXELS_PER_AXIS voxels at every pyramid level.
    MIN_VOXELS_PER_AXIS = 8
    aniso_f = dim == 3 and _spacing_ratio(fixed.spacing) > ANISOTROPY_RESAMPLE_RATIO
    aniso_m = dim == 3 and _spacing_ratio(moving.spacing) > ANISOTROPY_RESAMPLE_RATIO
    # private seam (pyramid-policy comparison harness, benchmarks/pyramid_compare.py): a builder may state which
    # coarsest-level clamp applies to it ('voxel' or 'mm'); None keeps the default rule. Default behaviour is unchanged.
    _clamp_rule = getattr(_level_builder, 'min_shape_rule', None) if _level_builder is not None else None
    if _clamp_rule is not None and _clamp_rule not in ('voxel', 'mm', 'none'):
        raise ValueError(f"_level_builder.min_shape_rule must be 'voxel', 'mm' or 'none', got {_clamp_rule!r}")
    if _clamp_rule == 'voxel':
        aniso_clamp = False
    elif _clamp_rule in ('mm', 'none'):
        aniso_clamp = dim == 3
    else:
        aniso_clamp = aniso_f
    if aniso_clamp:
        # millimetre levels: the working grid is isotropic at (level x finest spacing), so the
        # shortest field-of-view extent measured in finest-spacing voxels is what must stay >= 8
        sp_min_f = min(float(x) for x in fixed.spacing)
        min_shape = min(int(n * float(sp_ / sp_min_f)) for n, sp_ in zip(fixed.shape, fixed.spacing))
    else:
        min_shape = min(int(s) for s in fixed.shape)
    max_level = max(1, min_shape // MIN_VOXELS_PER_AXIS)
    if _clamp_rule == 'none':
        max_level = max(int(s_['level']) for s_ in schedule)
    if any(int(s_['level']) > max_level for s_ in schedule):
        clamped = []
        for s_ in schedule:
            orig_lvl = max(1, int(s_['level']))
            new_lvl = min(orig_lvl, max_level)
            ns_ = dict(s_, level=new_lvl)
            if new_lvl < orig_lvl and ns_.get('step') is not None:
                st = list(ns_['step'])
                st[0] = float(st[0]) * (float(new_lvl) / float(orig_lvl))
                ns_['step'] = tuple(st)
            clamped.append(ns_)
        dedup = []
        for s_ in clamped:
            if dedup and int(dedup[-1]['level']) == int(s_['level']) and dedup[-1].get('dof') == s_.get('dof'):
                merged = dict(s_)
                merged['select'] = bool(dedup[-1].get('select', False) or s_.get('select', False))
                dedup[-1] = merged
            else:
                dedup.append(s_)
        schedule = dedup
    if sampling_percentage is None and n_sample_points is None:
        if preset == 'fast':
            sampling_percentage = 0.01
        elif preset == 'accurate':
            sampling_percentage = 0.20
        else:
            sampling_percentage = 0.02
    n_starts = max(1, int(n_starts))
    sp_fix = fixed.spacing if hasattr(fixed, 'spacing') else None

    # 1. centres, normalisation, tensors --------------------------------------------------
    from syntx.core.utils import normalize_image
    _fixed_target = kwargs.pop('_fixed_target', None)
    if _fixed_target is not None and getattr(_fixed_target, '_is_syntx_fixed_target', False):
        fixed_norm = _fixed_target.affine_norm_image
        _f_sup = _fixed_target.affine_support
        com_f_pos = _f_sup['com_f_pos']
        com_f_neg = _f_sup['com_f_neg']
        com_f = _f_sup['com_f']
        fov_f = _f_sup['fov_f']
        ext_f_world = _f_sup['ext_f_world']
        support_f = _f_sup['support_f']
    else:
        _fixed_target = None
        # force=True: robust percentile normalisation ALWAYS runs. With the default (force=False) an image
        # already in [0, 1] -- e.g. min-max normalised by the caller -- skips it and keeps an
        # outlier-dominated range, which makes the Mattes histogram worse conditioned.
        fixed_norm = normalize_image(fixed, method='auto', force=True)
        com_f_pos, com_f_neg = robust_center_of_mass(fixed_norm, weighted=True)
        com_f = np.asarray(com_f_pos if com_f_pos is not None else (com_f_neg if com_f_neg is not None else compute_center_of_mass(fixed_norm, weighted=False)), dtype=np.float64)
        fov_f = np.asarray(compute_fov_center(fixed_norm), dtype=np.float64)
        ext_f_world = np.abs(np.asarray(fixed.direction, dtype=np.float64).reshape(dim, dim)) @ (np.asarray(fixed.shape[:dim], dtype=np.float64) * np.asarray(fixed.spacing[:dim], dtype=np.float64))
        support_f = _analyze_volume_support_3d(fixed, fixed_norm) if (dim == 3 and hasattr(fixed, 'direction')) else None

    moving_norm = normalize_image(moving, method='auto', force=True)
    com_m_pos, com_m_neg = robust_center_of_mass(moving_norm, weighted=True)
    com_m = np.asarray(com_m_pos if com_m_pos is not None else (com_m_neg if com_m_neg is not None else compute_center_of_mass(moving_norm, weighted=False)), dtype=np.float64)
    t_init = com_m - com_f
    fov_m = np.asarray(compute_fov_center(moving_norm), dtype=np.float64)
    t_fov = fov_m - fov_f
    ext_m_world = np.abs(np.asarray(moving.direction, dtype=np.float64).reshape(dim, dim)) @ (np.asarray(moving.shape[:dim], dtype=np.float64) * np.asarray(moving.spacing[:dim], dtype=np.float64))
    expected_ov = float(np.clip(np.prod(np.minimum(1.0, ext_m_world / np.maximum(ext_f_world, 1e-3))), 0.05, 1.0))

    support_m = None
    is_internal_fov_pair = False
    has_slab_asymmetry = False
    asym_axes = []
    t_trunk = t_init
    if dim == 3 and hasattr(fixed, 'direction') and hasattr(moving, 'direction'):
        if support_f is None:
            support_f = _analyze_volume_support_3d(fixed, fixed_norm)
        support_m = _analyze_volume_support_3d(moving, moving_norm)
        t_trunk = support_m['center_lps'] - support_f['center_lps']
        is_internal_fov_pair = bool(support_f['is_internal_fov'] and support_m['is_internal_fov'])
        if not support_f['is_internal_fov'] and not support_m['is_internal_fov']:
            sp_f_lps, sp_m_lps = support_f['span_lps'], support_m['span_lps']
            ex_f, ex_m = support_f['ext_world'], support_m['ext_world']
            et_f, et_m = support_f['end_touch_lps'], support_m['end_touch_lps']
            ext_ratios = np.maximum(ex_f, ex_m) / np.maximum(np.minimum(ex_f, ex_m), 10.0)
            ext_diffs = np.abs(ex_m - ex_f)
            asym_axes = [
                i for i in range(3)
                if (
                    (ext_ratios[i] >= 1.30 and ext_diffs[i] >= 60.0)
                    or (ext_ratios[i] >= 1.18 and ext_diffs[i] >= 90.0)
                    or (not support_f['is_hu'] and not support_m['is_hu'] and ext_ratios[i] >= 1.28 and ext_diffs[i] >= 40.0)
                )
                and (et_f[i] >= 0.10 or et_m[i] >= 0.10)
            ]
            trans_ok = sum(
                1 for i in range(3)
                if i not in asym_axes and 0.50 <= (sp_m_lps[i] / max(sp_f_lps[i], 10.0)) <= 1.90 and max(sp_f_lps[i], sp_m_lps[i]) >= 100.0
            )
            has_slab_asymmetry = bool(len(asym_axes) == 1 and trans_ok >= 2)
    mov_trunc_img_ax = None
    if (
        has_slab_asymmetry
        and support_f is not None
        and support_m is not None
        and support_m['end_touch_lps'][asym_axes[0]] >= 0.03
        and support_f['ext_world'][asym_axes[0]] > 1.12 * support_m['ext_world'][asym_axes[0]]
    ):
        mov_trunc_img_ax = int(
            np.argmax(np.abs(np.asarray(moving.direction, dtype=np.float64).reshape(3, 3)[asym_axes[0], :]))
        )
    ct_tomo = None
    t_tomo_base = None
    A_tomo_base = None
    if has_slab_asymmetry and support_f is not None and support_f['is_hu'] and support_m['is_hu']:
        try:
            ct_tomo = _ct_axial_tomography_anchor_3d(fixed, moving, asym_axis_lps=asym_axes[0])
            if ct_tomo is not None:
                A_tomo_base = ct_tomo['A_tomo']
                t_tomo_base = A_tomo_base @ (com_f - ct_tomo['c_anchor_f']) + ct_tomo['c_anchor_m'] - com_f
        except Exception:
            ct_tomo = None
    use_mind_guidance = bool((is_internal_fov_pair or (has_slab_asymmetry and ct_tomo is None)) and dim == 3 and _level_builder is None)

    _used_preuploaded = False
    if (
        isinstance(_preuploaded_input_zyx, tuple)
        and len(_preuploaded_input_zyx) == 2
        and _preuploaded_input_zyx[0] is not None
        and _preuploaded_input_zyx[1] is not None
        and _preuploaded_input_zyx[0].device.type == device_obj.type
        and (_preuploaded_input_zyx[0].device.index or 0) == (device_obj.index or 0)
        and _preuploaded_input_zyx[1].device.type == device_obj.type
        and (_preuploaded_input_zyx[1].device.index or 0) == (device_obj.index or 0)
        and tuple(reversed(_preuploaded_input_zyx[0].shape[2:])) == tuple(fixed.shape[:dim])
        and tuple(reversed(_preuploaded_input_zyx[1].shape[2:])) == tuple(moving.shape[:dim])
    ):
        from syntx.core.utils import compute_auto_norm_scale_offset
        _qf, _df = compute_auto_norm_scale_offset(fixed.numpy())
        _qm, _dm = compute_auto_norm_scale_offset(moving.numpy())
        with torch.no_grad():
            fi_arr = ((_preuploaded_input_zyx[0] - float(_qf)) / float(_df)).clamp(0.0, 1.0)
            mi_arr = ((_preuploaded_input_zyx[1] - float(_qm)) / float(_dm)).clamp(0.0, 1.0)
        _used_preuploaded = True
    if not _used_preuploaded:
        if _fixed_target is not None and _fixed_target.affine_tensor_zyx.device.type == device_obj.type and (
            (_fixed_target.affine_tensor_zyx.device.index or 0) == (device_obj.index or 0) if device_obj.type != 'cpu' else True
        ):
            fi_arr = _fixed_target.affine_tensor_zyx
        elif _fixed_target is not None:
            fi_arr = _fixed_target.affine_tensor_zyx.to(device=device_obj, dtype=torch.float32)
        else:
            fi_arr = image_to_tensor(fixed_norm, device=device_obj, to_zyx=True)
        mi_arr = image_to_tensor(moving_norm, device=device_obj, to_zyx=True)
    del _preuploaded_input_zyx

    f32 = dict(dtype=torch.float32, device=device_obj)
    sp_xyz = torch.tensor(fixed.spacing, **f32); orig_xyz = torch.tensor(fixed.origin, **f32); dir_xyz = torch.tensor(fixed.direction, **f32)
    C_phys = torch.tensor(com_f, **f32)

    # 2. pyramid: per level the fixed image and the physical coordinates of its (sampled) voxels
    levels = sorted({int(s_['level']) for s_ in schedule}, reverse=True)
    pyr = {}
    gen = torch.Generator(device='cpu').manual_seed(seed if sample_seed is None else int(sample_seed))
    valid_margin_slices = _check_nonneg_int('valid_margin_slices', valid_margin_slices)
    translation_scan_steps = _check_nonneg_int('translation_scan_steps', translation_scan_steps)

    def _central_level(arr, level, spacing, img, sig_mm, fixed_role):
        """One level of the CENTRAL pyramid. Either image anisotropic: ``mm_iso`` for BOTH images (isotropic working grid of ``level`` x the
        FIXED image's finest spacing, never finer than the image's own spacing, centroid-exact area average, optional Gaussian of ``sig_mm``
        millimetres; the one-slice valid margin on the fixed image); both isotropic: the same ``mm_iso`` plan (area average by ``level``
        voxels, optional Gaussian of ``smooth_sigma_per_level * (level - 1)`` voxels). Both smooth through
        ``core.smoothing`` (replicate padding). Returns the ``Level`` (tensor, f, off, geometry for the warp)."""
        kw = dict(origin=img.origin, direction=img.direction)
        # the moving image is brought to the SAME working resolution (millimetres) as the fixed one whenever either image is anisotropic:
        # an isotropic 1 mm T1 pooled by `level` voxels would be 2-3x coarser than a 0.43 mm in-plane slab at the same level
        if aniso_f or aniso_m:
            return build_pyramid(arr, spacing, [level], policy='mm_iso', sigma=sig_mm, sigma_mode='physical',
                                 reference_spacing=fixed.spacing, max_voxels=max_pyramid_voxels,
                                 valid_margin=valid_margin_slices if fixed_role else 0, **kw)[0]
        return build_pyramid(arr, spacing, [level], policy='mm_iso', sigma=smooth_sigma_per_level * max(level - 1, 0), **kw)[0]

    sp_min_f = min(float(x) for x in fixed.spacing)
    for level in levels:
        # anisotropic images get millimetre-based levels (isotropic working grid of level x the finest
        # spacing of the FIXED image); isotropic ones are pooled by `level` voxels exactly as before
        sig_mm = smooth_sigma_per_level * max(level - 1, 0) * sp_min_f
        valid_lev = None
        if _level_builder is not None:
            # a builder returns (tensor, f_xyz, off_xyz) or (tensor, f_xyz, off_xyz, valid) where ``valid`` is a bool
            # tensor on the level grid selecting the fixed samples that enter the metric
            ctx = dict(level=level, sp_min_f=sp_min_f, sig_mm=sig_mm, budget=max_pyramid_voxels, device=device_obj)
            res_f = _level_builder('fixed', fi_arr, fixed.spacing, ctx)
            fi_lev, f_fix, o_fix = res_f[:3]
            valid_lev = res_f[3] if len(res_f) > 3 else None
            mi_lev, f_mov, o_mov = _level_builder('moving', mi_arr, moving.spacing, ctx)[:3]
            cached_fix_geom = None
        elif _fixed_target is not None:
            _lf, cached_fix_geom = _fixed_target.get_affine_level(
                level=level,
                aniso_any=bool(aniso_f or aniso_m),
                smooth_sigma_per_level=float(smooth_sigma_per_level),
                max_pyramid_voxels=int(max_pyramid_voxels),
                valid_margin_slices=int(valid_margin_slices),
                fg_level=float(fg_level),
                device=device_obj,
            )
            fi_lev, f_fix, o_fix = _lf.tensor, list(_lf.f), list(_lf.off)
            valid_lev = _lf.valid
            _lm = _central_level(mi_arr, level, moving.spacing, moving, sig_mm, False)
            mi_lev, f_mov, o_mov = _lm.tensor, list(_lm.f), list(_lm.off)
        else:
            cached_fix_geom = None
            _lf = _central_level(fi_arr, level, fixed.spacing, fixed, sig_mm, True)
            fi_lev, f_fix, o_fix = _lf.tensor, list(_lf.f), list(_lf.off)
            valid_lev = _lf.valid
            _lm = _central_level(mi_arr, level, moving.spacing, moving, sig_mm, False)
            mi_lev, f_mov, o_mov = _lm.tensor, list(_lm.f), list(_lm.off)
        shape_zyx = fi_lev.shape[2:]
        f_t = torch.tensor(f_fix, **f32); o_t = torch.tensor(o_fix, **f32)
        if cached_fix_geom is not None:
            vox_xyz, phys_xyz, fmask, valid_lev = cached_fix_geom
        else:
            axes = [torch.arange(n, device=device_obj, dtype=torch.float32) for n in shape_zyx]
            mesh = torch.meshgrid(*axes, indexing='ij')                       # z, y, x  (or y, x)
            vox_xyz = torch.stack(list(reversed(mesh)), dim=-1).reshape(-1, dim) * f_t + o_t
            phys_xyz = orig_xyz + (vox_xyz * sp_xyz) @ dir_xyz.t()
            fmask = (fi_lev > fg_level)
            if valid_lev is not None:
                valid_lev = valid_lev.to(device=device_obj, dtype=torch.bool).reshape(fmask.shape)
        # prebuilt once per level (the constants are not rebuilt in the objective's thousands of calls)
        warp_mov = prebuild_warp(moving.origin, moving.direction, moving.spacing, f_mov, o_mov, mi_lev.shape[2:], device_obj)
        mov_idx_affine = None
        if dim == 3:
            dir_inv_m = np.linalg.inv(np.asarray(moving.direction, dtype=np.float64).reshape(3, 3))
            sp_m_np = np.asarray(moving.spacing[:3], dtype=np.float64)
            f_m_np = np.asarray(f_mov[:3], dtype=np.float64)
            o_m_np = np.asarray(o_mov[:3], dtype=np.float64)
            orig_m_np = np.asarray(moving.origin[:3], dtype=np.float64)
            m_mov_idx_np = dir_inv_m / (sp_m_np[:, None] * f_m_np[:, None])
            b_mov_idx_np = -(m_mov_idx_np @ orig_m_np) - (o_m_np / f_m_np)
            mov_idx_affine = (
                torch.as_tensor(m_mov_idx_np, dtype=torch.float32, device=device_obj),
                torch.as_tensor(b_mov_idx_np, dtype=torch.float32, device=device_obj),
            )
        fi_mind_lev = mi_mind_lev = None
        if use_mind_guidance:
            with torch.no_grad():
                lvl_sp_f = [float(f_fix[i]) * float(fixed.spacing[i]) for i in range(dim)]
                lvl_sp_m = [float(f_mov[i]) * float(moving.spacing[i]) for i in range(dim)]
                min_off = 14.0 if has_slab_asymmetry else 0.0
                fi_mind_lev = _compute_level_mind_zyx_3d(
                    fi_lev, lvl_sp_f, np.asarray(fixed.direction, dtype=np.float64).reshape(3, 3), min_offset_mm=min_off
                )
                mi_mind_lev = _compute_level_mind_zyx_3d(
                    mi_lev, lvl_sp_m, np.asarray(moving.direction, dtype=np.float64).reshape(3, 3), min_offset_mm=min_off
                )
        entry = dict(fi=fi_lev, mi=mi_lev, mi_mask=(mi_lev > fg_level).to(mi_lev.dtype),
                     fi_mind=fi_mind_lev, mi_mind=mi_mind_lev,
                     lvl_sp_min=min(float(f_fix[i]) * float(fixed.spacing[i]) for i in range(dim)),
                     shape=shape_zyx, phys=phys_xyz,
                     mask=fmask, valid=valid_lev, points=None, level=level, warp=warp_mov,
                     mov_idx_affine=mov_idx_affine)
        # Determine sampling percentage for this level:
        stage_samplings = [s.get('sampling') for s in schedule if int(s['level']) == level and s.get('sampling') is not None]
        level_sampling = stage_samplings[0] if stage_samplings else sampling_percentage
        needs_point_sample = any(not bool(s.get('full_grid', False)) for s in schedule if int(s['level']) == level)

        # sampling region and weights of this level from the shared menu (syntx.sampling), computed only when used:
        # 'fixed_fg' samples the strategy's region (above the fixed image's own noise floor); a non-uniform weighting
        # draws with the strategy's weights. 'gradient' keeps its meaning: the gradient_floor entry (0.1 + |grad| / max).
        strategy_name = {'uniform': 'uniform', 'gradient': 'gradient_floor'}.get(sample_weighting, sample_weighting)
        lvl_region = lvl_w = None
        if mask_mode == 'fixed_fg' or strategy_name != 'uniform':
            from .sampling import strategy_on_grid

            lvl_xyz = fi_lev[0, 0].permute(*reversed(range(dim))).detach().cpu().numpy()
            lvl_sp = [float(f_fix[i]) * float(fixed.spacing[i]) for i in range(dim)]
            dir_np = np.asarray(fixed.direction, dtype=np.float64)
            lvl_origin = np.asarray(fixed.origin, dtype=np.float64) + dir_np @ (np.asarray(o_fix, dtype=np.float64) * np.asarray(fixed.spacing))
            # the weights cover the sampling domain: the strategy region for 'fixed_fg', every voxel otherwise (no region
            # computed then); a fixed image without usable background statistics falls back to its positive voxels
            try:
                reg_np, w_np, _ = strategy_on_grid(lvl_xyz, lvl_sp, lvl_origin, dir_np, strategy_name,
                                                   weights_on_region=(mask_mode == 'fixed_fg'))
            except ValueError as exc:
                warnings.warn(f"robust_affine: level {level} sampling region falls back to voxels > 0 ({exc})", RuntimeWarning, stacklevel=2)
                reg_np = lvl_xyz > 0
                w_np = strategy_on_grid(lvl_xyz, lvl_sp, lvl_origin, dir_np, strategy_name, weights_on_region=False)[1]
            if reg_np is not None:
                lvl_region = torch.from_numpy(np.ascontiguousarray(np.transpose(reg_np, tuple(reversed(range(dim)))))).reshape(-1)
            if w_np is not None:
                lvl_w = torch.from_numpy(np.ascontiguousarray(np.transpose(w_np, tuple(reversed(range(dim)))).astype(np.float32))).reshape(-1)
        is_full_domain = (mask_mode != 'fixed_fg') and (valid_lev is None)
        if is_full_domain:
            n_dom = int(fmask.numel())
            idx_fg = None
            sel_all = None
            entry['points_full'] = dict(
                phys=phys_xyz,
                fvals=fi_lev.reshape(-1),
                fmind=fi_mind_lev.reshape(6, -1).contiguous() if fi_mind_lev is not None else None,
            )
        else:
            domain = lvl_region.to(fmask.device) if mask_mode == 'fixed_fg' else torch.ones_like(fmask.reshape(-1))
            if valid_lev is not None:
                domain = domain & valid_lev.reshape(-1)
            sel_all = torch.nonzero(domain, as_tuple=False).squeeze(1)
            n_dom = int(sel_all.numel())
            idx_fg = sel_all.cpu() if (needs_point_sample and lvl_w is not None) else None
            entry['points_full'] = dict(
                phys=phys_xyz[sel_all],
                fvals=fi_lev.reshape(-1)[sel_all],
                fmind=fi_mind_lev.reshape(6, -1)[:, sel_all].contiguous() if fi_mind_lev is not None else None,
            )
        entry['points_jit'] = None

        if needs_point_sample:
            # Point-sampled stages (full_grid=False) use points drawn uniformly WITHIN the fixed voxels at level 1, with the fixed
            # value interpolated there (still DWI phantom, 2026-10-21). Skipped when every stage at this level uses full_grid=True.
            shape_xyz_t = torch.tensor([float(n) for n in reversed(shape_zyx)], **f32)
            jitter_amp = 1.0 if level == 1 else 0.0   # the pose-dependent noise-averaging bias is a fine-scale effect; pooled levels are smoothed
            vox_dom = vox_xyz if sel_all is None else vox_xyz[sel_all]
            work_xyz = (vox_dom - o_t) / f_t + jitter_amp * (torch.rand((n_dom, dim), generator=gen) - 0.5).to(device_obj)
            work_xyz = torch.minimum(work_xyz.clamp(min=0.0), shape_xyz_t - 1.0)
            norm = (2.0 * work_xyz / (shape_xyz_t - 1.0) - 1.0).reshape(1, *([1] * (dim - 1)), -1, dim)
            fvals_all = F.grid_sample(fi_lev, norm, mode='bilinear', padding_mode='border', align_corners=True).reshape(-1)
            fmind_all = (
                F.grid_sample(fi_mind_lev, norm, mode='bilinear', padding_mode='border', align_corners=True).reshape(6, -1)
                if fi_mind_lev is not None else None
            )
            entry['points_jit'] = dict(
                phys=orig_xyz + ((work_xyz * f_t + o_t) * sp_xyz) @ dir_xyz.t(),
                fvals=fvals_all,
                fmind=fmind_all,
            )

            k = None
            if n_sample_points is not None:
                k = min(int(n_sample_points), n_dom)
            elif level_sampling is not None and float(level_sampling) > 0.0 and float(level_sampling) < 1.0:
                k = max(1000, min(int(round(n_dom * float(level_sampling))), n_dom))
                if max_sample_points is not None:
                    k = min(k, max(1000, int(max_sample_points)))   # a 12-parameter fit needs ~1e5 points, not 10 % of a 12-million-voxel volume

            if k is not None:
                # the shared draw (syntx.sampling.draw_indices): uniform = the seeded randperm used before; otherwise
                # Gumbel top-k with the strategy's weights (deterministic with `gen`)
                from .sampling import draw_indices

                w_dom = None if lvl_w is None else (lvl_w if idx_fg is None else lvl_w[idx_fg])
                pos = draw_indices(w_dom, n_dom, k, gen).to(device_obj)
                entry['points'] = dict(
                    phys=entry['points_jit']['phys'][pos],
                    fvals=entry['points_jit']['fvals'][pos],
                    fmind=entry['points_jit']['fmind'][:, pos].contiguous() if fmind_all is not None else None,
                )
        pyr[level] = entry
    del fi_arr, mi_arr

    # Gate default Tikhonov scale/shear shrinkage to genuinely thin anisotropic slabs (<90 mm or <24 slices)
    # so full-FOV inter-subject brain and body scaling (5-20%) is not penalised unless explicitly requested.
    is_thin_slab = dim == 3 and (
        min(float(n) * float(s) for n, s in zip(fixed.shape[:dim], fixed.spacing[:dim])) < 90.0
        or min(float(n) * float(s) for n, s in zip(moving.shape[:dim], moving.spacing[:dim])) < 90.0
        or min(int(n) for n in fixed.shape[:dim]) < 24
        or min(int(n) for n in moving.shape[:dim]) < 24
    )
    eff_lambda_shear = float(lambda_shear) if (((aniso_f or aniso_m) and is_thin_slab) or lambda_shear != 0.02) else 0.0
    eff_lambda_scale = float(lambda_scale) if (((aniso_f or aniso_m) and is_thin_slab) or lambda_scale != 0.01) else 0.0
    if is_internal_fov_pair:
        eff_lambda_shear = max(eff_lambda_shear, 0.05)
        eff_lambda_scale = max(eff_lambda_scale, 0.05)
    elif has_slab_asymmetry:
        eff_lambda_shear = max(eff_lambda_shear, 0.02)
        eff_lambda_scale = max(eff_lambda_scale, 0.01)

    def _make_path(B_mat, t_vec, p_name):
        return _AffinePath(B_mat, t_vec, dim, device_obj, p_name, spacing=sp_fix)

    ct_tomo_anchors = None
    if ct_tomo is not None:
        ct_tomo_anchors = (
            ct_tomo['axis_lps'],
            torch.tensor(ct_tomo['c_anchor_f'], dtype=torch.float32, device=device_obj),
            torch.tensor(ct_tomo['c_anchor_m'], dtype=torch.float32, device=device_obj),
        )

    from .core.losses import box_lncc_loss_nd
    from .core.losses.mutual_information import _extract_sparse4_from_fixed_weights
    _fw_cache: dict[tuple[int, int], tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]] = {}

    def _get_cached_subset_and_fw(level: int, full: bool, samp_val):
        e = pyr[level]
        if e['points'] is not None and not full:
            key = (level, -1)
        elif samp_val is not None and float(samp_val) < 1.0:
            fv_full = e['points_full']['fvals']
            eff_s = min(1.0, max(float(samp_val), 1000.0 / max(fv_full.numel(), 1)))
            k_key = max(1, round(float(eff_s) * fv_full.numel())) if eff_s < 1.0 else fv_full.numel()
            key = (level, k_key)
        else:
            key = (level, 0)
        cached = _fw_cache.get(key)
        if cached is not None:
            return cached
        if key[1] == -1:
            phys_p, fv, fv_mind = e['points']['phys'], e['points']['fvals'], e['points'].get('fmind')
        else:
            phys_p, fv, fv_mind = e['points_full']['phys'], e['points_full']['fvals'], e['points_full'].get('fmind')
            if key[1] > 0 and key[1] < fv.numel():
                eff_s = min(1.0, max(float(samp_val), 1000.0 / max(fv.numel(), 1)))
                idx = mattes_sample_indices(fv.numel(), eff_s, fv.device)
                phys_p, fv = phys_p[idx], fv[idx]
                if fv_mind is not None:
                    fv_mind = fv_mind[:, idx]
        fw = None
        fi_idx4 = None
        fi_w4 = None
        if fixed_range is not None:
            fr = fixed_range if not isinstance(fixed_range[0], (int, float)) else (fixed_range, fixed_range)
            min_j, max_j = float(fr[1][0]), float(fr[1][1])
            ft_fw_cache = getattr(_fixed_target, '_affine_fw_cache', None) if (_fixed_target is not None and key[1] == 0 and _level_builder is None) else None
            fw_ckey = None
            if ft_fw_cache is not None:
                fw_ckey = (
                    int(level),
                    bool(aniso_f or aniso_m),
                    round(float(smooth_sigma_per_level), 6),
                    int(max_pyramid_voxels),
                    int(valid_margin_slices),
                    round(float(fg_level), 6),
                    str(mask_mode),
                    str(sample_weighting),
                    int(num_bins),
                    round(min_j, 6),
                    round(max_j, 6),
                    str(device_obj),
                )
                cached_fw_t = ft_fw_cache.get(fw_ckey)
                if cached_fw_t is not None and int(cached_fw_t[0].shape[0]) == int(fv.numel()):
                    fw, fi_idx4, fi_w4 = cached_fw_t
            if fw is None:
                with torch.no_grad():
                    y_sc = (fv.to(torch.float32) - min_j) / (max_j - min_j + 1e-8) * 2.0 - 1.0
                    fw = parzen_weights(y_sc, num_bins=num_bins, min_val=-1.0, max_val=1.0, pad=2.0)
                if dim == 3 and 6 <= int(num_bins) <= 64 and fw.device.type in ('mps', 'cuda'):
                    fi_idx4, fi_w4 = _extract_sparse4_from_fixed_weights(fw)
                if ft_fw_cache is not None and fw_ckey is not None and len(ft_fw_cache) < 32:
                    ft_fw_cache[fw_ckey] = (fw, fi_idx4, fi_w4)
        out_c = (phys_p, fv, fv_mind, fw, fi_idx4, fi_w4)
        _fw_cache[key] = out_c
        return out_c

    _can_batch_obj = bool(
        dim == 3
        and mask_mode != 'union'
        and not is_internal_fov_pair
        and mov_trunc_img_ax is None
        and not use_mind_guidance
        and fg_dice_weight <= 0
        and ct_tomo_anchors is None
        and fixed_range is not None
    )

    def objective_batched_matrices(A_m: torch.Tensor, t_m: torch.Tensor, level: int, full: bool = False, sampling: float = None, reg_terms=None) -> torch.Tensor:
        from .core.kernels import rigid_sample_mattes_mi_3d
        from .core.losses.mutual_information import batched_mattes_mi_loss_shared_fixed
        e = pyr[level]
        samp = sampling_percentage if sampling is None else sampling
        phys_p, _, _, fw, fi_idx4, fi_w4 = _get_cached_subset_and_fw(level, full, samp)
        m_sz = int(A_m.shape[0])
        n_pts = int(phys_p.shape[0])
        teff_m = t_m + C_phys.unsqueeze(0) - torch.matmul(A_m, C_phys)
        fr0 = fixed_range[0] if not isinstance(fixed_range[0], (int, float)) else fixed_range
        min_i, max_i = float(fr0[0]), float(fr0[1])

        if (
            fi_idx4 is not None
            and fi_w4 is not None
            and e.get('mov_idx_affine') is not None
            and 6 <= int(num_bins) <= 64
            and e['mi'].dtype == torch.float32
            and min(int(d) for d in e['mi'].shape[2:]) >= 2
            and phys_p.device.type in ('mps', 'cuda')
            and m_sz > 0
            and n_pts > 0
        ):
            M_mov_idx, b_mov_idx = e['mov_idx_affine']
            A_idx = torch.matmul(M_mov_idx.unsqueeze(0), A_m)
            c_idx = torch.matmul(teff_m, M_mov_idx.t()) + b_mov_idx.unsqueeze(0)
            inv_span2_v = float(2.0 / (max_i - min_i + 1e-8))
            ov_req = 0.84 * expected_ov if (is_internal_fov_pair or has_slab_asymmetry) else 0.65 * expected_ov
            ov_w = 3.5 if (is_internal_fov_pair or has_slab_asymmetry) else 1.8
            if not torch.is_grad_enabled():
                res_fused = rigid_sample_mattes_mi_3d(
                    e['mi'],
                    phys_p,
                    A_idx.unsqueeze(0),
                    c_idx.unsqueeze(0),
                    fi_idx4,
                    fi_w4,
                    num_bins=int(num_bins),
                    lo=min_i,
                    inv_span2_b=inv_span2_v,
                    min_val=-1.0,
                    max_val=1.0,
                    pad=2.0,
                    return_overlap_stats=True,
                )
                if res_fused is not None:
                    losses_f, smooth_in_f, oob_relu_f = res_fused
                    losses_m = losses_f.squeeze(0)
                    smooth_in_m = smooth_in_f.squeeze(0)
                    oob_relu_m = oob_relu_f.squeeze(0)
                    if reg_terms is not None:
                        losses_m = losses_m + reg_terms
                    ov_def_m = F.relu(ov_req - smooth_in_m)
                    has_def_m = (ov_def_m.detach() > 0.0).to(losses_m.dtype)
                    losses_m = losses_m + ov_w * ov_def_m + (0.05 * has_def_m) * oob_relu_m
                    return losses_m
            else:
                res_fused = rigid_sample_mattes_mi_3d(
                    e['mi'],
                    phys_p,
                    A_idx.unsqueeze(0),
                    c_idx.unsqueeze(0),
                    fi_idx4,
                    fi_w4,
                    num_bins=int(num_bins),
                    lo=min_i,
                    inv_span2_b=inv_span2_v,
                    min_val=-1.0,
                    max_val=1.0,
                    pad=2.0,
                    return_overlap_stats=False,
                    _return_detached_overlap=True, exact_trilinear_grad=True,
                )
                if res_fused is not None:
                    losses_f, smooth_in_f, _ = res_fused
                    losses_m = losses_f.squeeze(0)
                    if reg_terms is not None:
                        losses_m = losses_m + reg_terms
                    if bool((smooth_in_f.squeeze(0) <= ov_req + 1e-4).any().item()):
                        y_phys_m = torch.matmul(phys_p.unsqueeze(0), A_m.transpose(1, 2)) + teff_m.unsqueeze(1)
                        y_m = e['warp'](y_phys_m.reshape(-1, 3)).view(m_sz, n_pts, 3)
                        max_abs_y_m = y_m.abs().amax(dim=-1)
                        smooth_in_m = torch.sigmoid(20.0 * (1.02 - max_abs_y_m)).mean(dim=-1)
                        ov_def_m = F.relu(ov_req - smooth_in_m)
                        has_def_m = (ov_def_m.detach() > 0.0).to(losses_m.dtype)
                        losses_m = losses_m + ov_w * ov_def_m + (0.05 * has_def_m) * F.relu(max_abs_y_m - 1.0).mean(dim=-1)
                    return losses_m

        y_phys_m = torch.matmul(phys_p.unsqueeze(0), A_m.transpose(1, 2)) + teff_m.unsqueeze(1)
        y_m = e['warp'](y_phys_m.reshape(-1, 3)).view(m_sz, n_pts, 3)
        w_m = F.grid_sample(
            e['mi'], y_m.view(1, 1, m_sz, n_pts, 3), mode='bilinear', padding_mode='zeros', align_corners=True
        ).view(m_sz, n_pts)
        losses_m = batched_mattes_mi_loss_shared_fixed(w_m, fw, num_bins=num_bins, fixed_range=fr0)
        if reg_terms is not None:
            losses_m = losses_m + reg_terms
        max_abs_y_m = y_m.abs().amax(dim=-1)
        smooth_in_m = torch.sigmoid(20.0 * (1.02 - max_abs_y_m)).mean(dim=-1)
        ov_req = 0.84 * expected_ov if (is_internal_fov_pair or has_slab_asymmetry) else 0.65 * expected_ov
        ov_def_m = F.relu(ov_req - smooth_in_m)
        ov_w = 3.5 if (is_internal_fov_pair or has_slab_asymmetry) else 1.8
        has_def_m = (ov_def_m.detach() > 0.0).to(losses_m.dtype)
        losses_m = losses_m + ov_w * ov_def_m + (0.05 * has_def_m) * F.relu(max_abs_y_m - 1.0).mean(dim=-1)
        return losses_m

    def objective(path: '_AffinePath', dof: str, level: int, full: bool = False, sampling: float = None):
        if _can_batch_obj:
            reg_t = (
                path.regularization_loss(dof, lambda_shear=eff_lambda_shear, lambda_scale=eff_lambda_scale).unsqueeze(0)
                if (eff_lambda_shear > 0 or eff_lambda_scale > 0)
                else None
            )
            return objective_batched_matrices(
                path.matrix(dof).unsqueeze(0),
                path.t.unsqueeze(0),
                level,
                full=full,
                sampling=sampling,
                reg_terms=reg_t,
            )[0]
        e = pyr[level]
        samp = sampling_percentage if sampling is None else sampling
        A = path.matrix(dof)
        teff = path.t + C_phys - A @ C_phys
        phys_p, fv, fv_mind, fw, _, _ = _get_cached_subset_and_fw(level, full, samp)
        y = e['warp'](phys_p @ A.t() + teff)
        grid = y.reshape(1, 1, *([1] * (dim - 2)), -1, dim) if dim == 3 else y.reshape(1, 1, -1, dim)
        w = F.grid_sample(e['mi'], grid, mode='bilinear', padding_mode='zeros', align_corners=True).reshape(-1)
        max_abs_y = y.abs().amax(dim=-1)
        in_b = max_abs_y <= 0.99
        m = None
        if mask_mode == 'union':
            m = (fv > fg_level) | (w > fg_level)
        elif is_internal_fov_pair and int(in_b.sum().item()) >= 64:
            # Truncated internal-window FOV: out-of-FOV zeros are unacquired tissue, not background air
            m = in_b
        elif mov_trunc_img_ax is not None:
            # Moving scan is axially truncated relative to Fixed: out-of-slab zeros along the truncated moving axis
            # are unacquired anatomy, whereas transverse X/Y air inside the overlapping slab remains unmasked
            ax_in_b = y[:, mov_trunc_img_ax].abs() <= 0.99
            if int(ax_in_b.sum().item()) >= 64:
                m = ax_in_b
        # 'fixed_fg' and the valid margin are already in the point domain; 'none' is every voxel
        loss = mattes_mi_loss_nd(
            w, fv, mask=m, num_bins=num_bins, auto_mask=False, fixed_range=fixed_range,
            fixed_weights=(fw if m is None else None),
        )
        if use_mind_guidance and fv_mind is not None and e.get('mi_mind') is not None:
            if has_slab_asymmetry and full and (samp is None or float(samp) >= 1.0) and min(e['shape']) >= 5:
                # Physical ~60 mm spatial window LNCC on precomputed MIND + physical attenuation strictly inside valid interior
                sh3 = e['shape']
                w_sz = min(min(int(x) for x in sh3), max(5, int(round(60.0 / max(e['lvl_sp_min'], 1.0))) | 1))
                if w_sz % 2 == 0:
                    w_sz = max(3, w_sz - 1)
                yg3 = e['warp'](e['phys'] @ A.t() + teff)
                in3 = (yg3.abs().amax(dim=-1) <= 0.95).reshape(1, 1, *sh3).to(w.dtype)
                if e['valid'] is not None:
                    in3 = in3 * e['valid'].reshape(1, 1, *sh3).to(w.dtype)
                if int((in3 > 0.5).sum().item()) >= 64:
                    g3 = yg3.reshape(1, *sh3, 3)
                    w3 = F.grid_sample(e['mi'], g3, mode='bilinear', padding_mode='border', align_corners=True)
                    wm3 = F.grid_sample(e['mi_mind'], g3, mode='bilinear', padding_mode='border', align_corners=True)
                    lncc_img = box_lncc_loss_nd(w3, e['fi'], window_size=w_sz, mask=in3)
                    lncc_mind = box_lncc_loss_nd(wm3, e['fi_mind'], window_size=w_sz, mask=in3)
                    loss = 0.25 * loss + 0.50 * lncc_img + 1.00 * lncc_mind
            else:
                w_mind = F.grid_sample(e['mi_mind'], grid, mode='bilinear', padding_mode='border', align_corners=True).reshape(6, -1)
                fg_m = in_b if is_internal_fov_pair else (in_b & ((fv > 0.02) | (w > 0.02)))
                if int(fg_m.sum().item()) >= 64:
                    fm_sel = fv_mind[:, fg_m]
                    wm_sel = w_mind[:, fg_m]
                    mind_l1 = (wm_sel - fm_sel).abs().mean()
                    fm_c = fm_sel - fm_sel.mean(dim=-1, keepdim=True)
                    wm_c = wm_sel - wm_sel.mean(dim=-1, keepdim=True)
                    denom_m = torch.sqrt(fm_c.pow(2).mean().clamp_min(1e-6) * wm_c.pow(2).mean().clamp_min(1e-6))
                    mind_corr_loss = -(fm_c * wm_c).mean() / denom_m
                    if has_slab_asymmetry:
                        loss = loss + 0.40 * mind_corr_loss + 0.60 * mind_l1
                    else:
                        loss = loss + 0.50 * mind_corr_loss + 0.65 * mind_l1
        if fg_dice_weight > 0:
            wm = F.grid_sample(e['mi_mask'], grid, mode='bilinear', padding_mode='zeros', align_corners=True).reshape(-1)
            fm = (fv > fg_level).to(wm.dtype)
            loss = loss + fg_dice_weight * soft_dice_loss_nd(fm, wm)
        if eff_lambda_shear > 0 or eff_lambda_scale > 0:
            loss = loss + path.regularization_loss(dof, lambda_shear=eff_lambda_shear, lambda_scale=eff_lambda_scale)
        if ct_tomo_anchors is not None:
            # Dead-zone cranio-caudal tomography anchor: 0 penalty within +-30 mm respiratory range, smooth quadratic beyond
            ax_a, cf_t, cm_t = ct_tomo_anchors
            mapped_cf = cf_t @ A.t() + teff
            dz_dev = (mapped_cf[ax_a] - cm_t[ax_a]).abs()
            loss = loss + 0.14 * (F.relu(dz_dev - 30.0) / 25.0).pow(2)
        # Guard against slab-amputation poses where expected fixed-in-moving overlap falls outside the acquired volume
        smooth_in = torch.sigmoid(20.0 * (1.02 - max_abs_y)).mean()
        ov_req = 0.84 * expected_ov if (is_internal_fov_pair or has_slab_asymmetry) else 0.65 * expected_ov
        ov_deficit = F.relu(ov_req - smooth_in)
        ov_w = 3.5 if (is_internal_fov_pair or has_slab_asymmetry) else 1.8
        has_def = (ov_deficit.detach() > 0.0).to(loss.dtype)
        loss = loss + ov_w * ov_deficit + (0.05 * has_def) * F.relu(max_abs_y - 1.0).mean()
        return loss

    coarse = levels[0]

    # 3. candidate starts, scored at the coarsest level -------------------------------------
    cands = []
    if initial_tx_path is not None and os.path.exists(str(initial_tx_path)):
        parsed = _parse_initial_affine(initial_tx_path, dim)
        if parsed is not None:
            A0, t0_, c0 = parsed
            # re-centre: y = A0 (x - c0) + c0 + t0  ==  A0 (x - C) + C + t  with t = A0 (C - c0) + c0 + t0 - C
            cands.append(('Provided_Initial_Transform', A0, A0 @ (com_f - c0) + c0 + t0_ - com_f))

    t_phase_corr = []
    if multi_start and dim == 3:
        try:
            t_phase_corr = _phase_correlation_translation_candidates(
                fixed,
                moving,
                topk=3,
                fixed_norm=fixed_norm,
                moving_norm=moving_norm,
                _fixed_target=_fixed_target,
            )
        except Exception as e:
            logger.warning("robust_affine: phase-correlation candidate generation failed (%s); "
                            "continuing with CoM candidates only", e)

    coarse_mm = float(levels[0]) * sp_min_f
    scan_bases = []
    if translation_scan_steps > 0 and multi_start and dim == 3 and aniso_f:
        Dm = np.asarray(fixed.direction, dtype=np.float64).reshape(3, 3)
        rng_k = range(-translation_scan_steps, translation_scan_steps + 1)
        lattice = [Dm @ (coarse_mm * np.array([i, j, k], dtype=np.float64)) for i in rng_k for j in rng_k for k in rng_k]
        scanned_pts = []
        with torch.no_grad():
            scan_probe = _make_path(np.eye(dim), t_init, '_scan_probe')
            scan_losses = []
            for b_ in [t_init] + list(t_phase_corr):
                for off_ in lattice:
                    tt_ = b_ + off_
                    scan_probe.t = torch.as_tensor(tt_, dtype=torch.float32, device=device_obj)
                    scan_losses.append(objective(scan_probe, 'rigid', levels[0], full=True, sampling=1.0))
                    scanned_pts.append(tt_)
            scan_vals = torch.stack(scan_losses).tolist()
        scanned = [(float(sv), tt_) for sv, tt_ in zip(scan_vals, scanned_pts)]
        scanned.sort(key=lambda x: x[0])
        for _, tt_ in scanned:
            if all(np.linalg.norm(tt_ - o_) >= 1.5 * coarse_mm for o_ in [t_init] + list(t_phase_corr) + scan_bases):
                scan_bases.append(tt_)
            if len(scan_bases) >= 2:
                break

    if not cands or multi_start:
        if is_internal_fov_pair:
            # Truncated internal windows: FOV geometric center and Identity are primary anchors
            cands.append(('Identity_FOV', np.eye(dim), t_fov))
            cands.append(('Identity', np.eye(dim), np.zeros(dim)))
            if np.linalg.norm(t_init - t_fov) >= 1.0:
                cands.append(('Identity_CoM', np.eye(dim), t_init))
            # 1-D in-plane pelvic/ROI offsets around FOV center (±15 mm) to bridge bladder/fat center offsets
            if multi_start and dim == 3:
                for ax_i, ax_nm in ((0, 'X'), (1, 'Y')):
                    for off_mm in (-15.0, 15.0):
                        dv = np.zeros(3, dtype=np.float64)
                        dv[ax_i] = off_mm
                        cands.append((f'FOV_{ax_nm}{off_mm:+.0f}mm', np.eye(3), t_fov + dv))
        else:
            cands.append(('Identity_CoM', np.eye(dim), t_init))
            if np.linalg.norm(t_fov - t_init) >= 1.0:
                cands.append(('Identity_FOV', np.eye(dim), t_fov))
            if dim == 3 and np.linalg.norm(t_trunk - t_init) >= 4.0:
                cands.append(('Identity_TrunkBox', np.eye(dim), t_trunk))
            # The self-check below uses plain Identity as a baseline, so it must also be a start: a pair that is already
            # aligned in physical space (shared origin, e.g. synthetic or same-scanner data) has its optimum AT identity
            # and a CoM offset is then a worse start than doing nothing. Skipped when CoM coincides with identity.
            if np.linalg.norm(t_init) > 1e-6:
                cands.append(('Identity', np.eye(dim), np.zeros(dim)))
        for k, t_pc in enumerate(t_phase_corr):
            cands.append((f'Identity_PhaseCorr{k}', np.eye(dim), t_pc))
        for k, t_sc in enumerate(scan_bases):
            cands.append((f'Identity_Scan{k}', np.eye(dim), t_sc))

        # Axial coverage-asymmetry candidate generation: 1-D CT cross-sectional tomography anchor (or non-CT slab sweep)
        if ct_tomo is not None and multi_start and dim == 3:
            cf_a, cm_a = ct_tomo['c_anchor_f'], ct_tomo['c_anchor_m']
            t_tomo_rig = (cm_a - cf_a)
            cands.append(('CT_Tomo_Scaled', A_tomo_base, t_tomo_base))
            cands.append(('CT_Tomo_Rigid', np.eye(3), t_tomo_rig))
            for off_mm in (-18.0, 18.0):
                dv = np.zeros(3, dtype=np.float64); dv[ct_tomo['axis_lps']] = off_mm
                cands.append((f'CT_Tomo_Scaled_{off_mm:+.0f}mm', A_tomo_base, t_tomo_base + dv))
                cands.append((f'CT_Tomo_Rigid_{off_mm:+.0f}mm', np.eye(3), t_tomo_rig + dv))
        elif has_slab_asymmetry and multi_start and dim == 3 and dof == 'affine':
            sp_f_lps, sp_m_lps = support_f['span_lps'], support_m['span_lps']
            ex_f, ex_m = support_f['ext_world'], support_m['ext_world']
            c_f_lps, c_m_lps = support_f['center_lps'], support_m['center_lps']
            s_diag = [
                1.0 if i in asym_axes else float(np.clip(sp_m_lps[i] / max(sp_f_lps[i], 10.0), 0.65, 1.65))
                for i in range(3)
            ]
            A_slab = np.diag(s_diag)
            ax_a = asym_axes[0]
            max_dz = 0.55 * abs(float(ex_m[ax_a] - ex_f[ax_a])) + 25.0
            for si, dz_mm in enumerate(np.linspace(-max_dz, max_dz, 17)):
                d_vec = np.zeros(3, dtype=np.float64)
                d_vec[ax_a] = float(dz_mm)
                t_slab = A_slab @ (com_f - c_f_lps) + c_m_lps + d_vec - com_f
                cands.append((f'SlabSweep{si:02d}_{dz_mm:+.0f}mm', A_slab, t_slab))
                t_slab_rig = (c_m_lps - c_f_lps) + d_vec
                cands.append((f'SlabRigid{si:02d}_{dz_mm:+.0f}mm', np.eye(3), t_slab_rig))

        # 0b. Negative Half CoM and Dipole Candidate (when both images contain negative data, e.g. CT air/lungs)
        if com_f_neg is not None and com_m_neg is not None and multi_start:
            t_neg = com_m_neg - com_f_neg
            cands.append(('Identity_CoM_Negative', np.eye(dim), t_neg))
            if com_f_pos is not None and com_m_pos is not None and dim == 3:
                v_f = com_f_pos - com_f_neg
                v_m = com_m_pos - com_m_neg
                len_f, len_m = np.linalg.norm(v_f), np.linalg.norm(v_m)
                if len_f > 10.0 and len_m > 10.0:
                    u_f, u_m = v_f / len_f, v_m / len_m
                    dot_u = float(np.dot(u_f, u_m))
                    if dot_u < 0.98 and dot_u > -0.999:
                        v_cross = np.cross(u_f, u_m)
                        s = np.linalg.norm(v_cross)
                        c = dot_u
                        if s > 1e-4:
                            vx = np.array([[0, -v_cross[2], v_cross[1]],
                                           [v_cross[2], 0, -v_cross[0]],
                                           [-v_cross[1], v_cross[0], 0]])
                            R_dipole = np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s ** 2))
                            cands.append(('CoM_Dipole_Vector', R_dipole, t_init))

        # 1. Automated Turnkey Landmark Candidate (3D only)
        if enable_landmarks and dim == 3 and multi_start:
            lm_cand = _extract_landmark_candidate(fixed, moving, com_f)
            if lm_cand is not None:
                cands.append(lm_cand)

        if multi_start:
            if cone_angles_deg is None:
                if wide_angles:
                    cone_angles_deg = [-180.0, -90.0, -45.0, -24.0, -18.0, -12.0, -6.0, 6.0, 12.0, 18.0, 24.0, 45.0, 90.0, 180.0]
                else:
                    cone_angles_deg = [-24.0, -18.0, -12.0, -6.0, 6.0, 12.0, 18.0, 24.0]
            fov_sweep = [('FOV', t_fov)] if (is_internal_fov_pair or np.linalg.norm(t_fov - t_init) >= 1.5 * coarse_mm) else []
            tomo_sweep = [('Tomo', ct_tomo['c_anchor_m'] - ct_tomo['c_anchor_f'])] if ct_tomo is not None else []
            primary_base = [('FOV', t_fov)] if is_internal_fov_pair else (tomo_sweep + [('CoM', t_init)] + fov_sweep)
            rot_sweep_bases = (primary_base
                               + [(f'PhaseCorr{k}', t_pc) for k, t_pc in enumerate(t_phase_corr)]
                               + [(f'Scan{k}', t_sc) for k, t_sc in enumerate(scan_bases)])
            for base_name, t_base in rot_sweep_bases:
                for deg in cone_angles_deg:
                    if abs(deg) < 1e-3:
                        continue
                    rad = np.radians(deg)
                    if dim == 3:
                        for axis in ('pitch', 'roll', 'yaw'):
                            rx = rad if axis == 'pitch' else 0.0; ry = rad if axis == 'roll' else 0.0; rz = rad if axis == 'yaw' else 0.0
                            Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
                            Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
                            Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
                            R_cone = Rz @ Ry @ Rx
                            if base_name == 'Tomo' and A_tomo_base is not None:
                                cands.append((f'TomoScaled_{axis}_{deg:+.0f}deg', R_cone @ A_tomo_base, t_tomo_base))
                            cands.append((f'{base_name}_{axis}_{deg:+.0f}deg', R_cone, t_base))
                    else:
                        cands.append((f'{base_name}_rot_{deg:+.0f}deg', np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]]), t_base))

    scored = []
    if cands:
        with torch.no_grad():
            cand_probe = _make_path(cands[0][1], cands[0][2], '_cand_probe')
            B_stack = torch.as_tensor(
                np.stack([np.asarray(B, dtype=np.float32) for _, B, _ in cands], axis=0),
                dtype=torch.float32,
                device=device_obj,
            )
            t_stack = torch.as_tensor(
                np.stack([np.asarray(tt, dtype=np.float32) for _, _, tt in cands], axis=0),
                dtype=torch.float32,
                device=device_obj,
            )
            if _can_batch_obj:
                cand_vals = objective_batched_matrices(B_stack, t_stack, coarse, full=True, sampling=1.0).tolist()
            else:
                cand_losses = []
                for idx_c in range(len(cands)):
                    cand_probe.B = B_stack[idx_c]
                    cand_probe.t = t_stack[idx_c]
                    cand_losses.append(objective(cand_probe, 'rigid', coarse, full=True, sampling=1.0))
                cand_vals = torch.stack(cand_losses).tolist()
            del B_stack, t_stack
        scored = [
            (float(sv), name, B, tt)
            for sv, (name, B, tt) in zip(cand_vals, cands)
        ]
    scored.sort(key=lambda x: x[0])


    domain_diam = 200.0
    if hasattr(fixed, 'spacing') and hasattr(fixed, 'shape'):
        domain_diam = float(np.linalg.norm(np.array(fixed.spacing) * np.array(fixed.shape)))
    trans_basin_diam = min(domain_diam, max(80.0, 8.0 * coarse_mm))

    prov = [s for s in scored if s[1] == 'Provided_Initial_Transform']
    if prov:
        others = [s for s in scored if s[1] != 'Provided_Initial_Transform']
        clustered_others = _cluster_candidates_se3(others, n_starts - len(prov),
                                                   cluster_threshold=cluster_threshold,
                                                   domain_diam=trans_basin_diam)
        keep = (prov + clustered_others)[:n_starts]
    else:
        eff_n_starts = max(n_starts, 5) if has_slab_asymmetry else (max(n_starts, 4) if is_internal_fov_pair else n_starts)
        keep = _cluster_candidates_se3(scored, eff_n_starts,
                                       cluster_threshold=cluster_threshold,
                                       domain_diam=trans_basin_diam)
        if has_slab_asymmetry:
            slab_prefixes = ('CT_Tomo', 'Tomo', 'SlabSweep', 'SlabRigid')
            slab_pool = _cluster_candidates_se3(
                [s for s in scored if s[1].startswith(slab_prefixes)],
                2,
                cluster_threshold=0.50,
                domain_diam=100.0,
            )
            existing_names = {s[1] for s in keep}
            for sc_item in reversed(slab_pool):
                if sc_item[1] not in existing_names:
                    keep = [sc_item] + list(keep[:-1])
                    existing_names.add(sc_item[1])
        if eff_n_starts >= 2 and not any(s[1] in ('Identity', 'Identity_CoM', 'Identity_FOV') or s[1].startswith('CoM_') for s in keep):
            com_pool = [s for s in scored if s[1] in ('Identity', 'Identity_CoM', 'Identity_FOV') or s[1].startswith('CoM_')]
            if com_pool:
                keep = list(keep[:-1]) + [com_pool[0]]

    if verbose:
        print(f"[robust_affine mode='pytorch'] {len(cands)} start candidates scored at level {coarse}; "
              f"keeping {[f'{n} ({s:.4f})' for s, n, _, _ in keep]}", flush=True)
    paths = [_make_path(B, tt, name) for _, name, B, tt in keep]

    # 4. schedule -------------------------------------------------------------------------
    # Every stage ends when the path has CONVERGED (the sampled points move < convergence_tol_vox working voxels between
    # checkpoints, twice in a row), not when an iteration count is spent; `iters` is one block, a stage that has not converged
    # is extended up to `max_extend_factor` blocks and then reported as capped. The translation learning rate (mm) is scaled
    # by the finest fixed voxel relative to the 2 mm it was tuned at, so the schedule behaves the same at any image spacing.
    from .core.optimizers import PointStepTracker
    from .core.parameter_scales import ParamAxis, matrix_element_scale, probe_manifold, rotation_axis_scale
    last_loss = {}
    convergence_log = []
    n_check_pts = 2000

    def _check_pts_for_level(level):
        e = pyr[level]
        if '_pts_check' not in e:
            src_dict = e['points'] if e['points'] is not None else e['points_full']
            phys_all, fvals_all = src_dict['phys'], src_dict['fvals']
            # Measure physical lever-arm scales on the foreground anatomy (fvals > fg_level) rather than
            # empty NIfTI background air corners when calibrating full-grid affine stages.
            if e['points'] is None:
                fg_sel = fvals_all > fg_level
                src = phys_all[fg_sel] if int(fg_sel.sum().item()) >= 64 else phys_all
            else:
                src = phys_all
            e['_pts_check'] = src[::max(1, src.shape[0] // n_check_pts)]
        return e['_pts_check']

    def _path_points(p, dof, level):
        pts = _check_pts_for_level(level)
        with torch.no_grad():
            A = p.matrix(dof)
            return (pts @ A.t() + (p.t + C_phys - A @ C_phys)).unsqueeze(0)

    def _path_axes(p, dof, level):
        e = pyr[level]
        scales_cached = e.get('_axes_scales')
        if scales_cached is None:
            pts = _check_pts_for_level(level)
            rel_sq = (pts - C_phys).pow(2)
            col_ms = rel_sq.mean(dim=0)
            if dim == 3:
                rot_ms = torch.stack([col_ms[1] + col_ms[2], col_ms[0] + col_ms[2], col_ms[0] + col_ms[1]])
                sc_vals = [float(v) for v in torch.cat([rot_ms.sqrt(), col_ms.sqrt()]).tolist()]
                scales_cached = (sc_vals[:3], sc_vals[3:])
            else:
                rot_ms = (col_ms[0] + col_ms[1]).unsqueeze(0)
                sc_vals = [float(v) for v in torch.cat([rot_ms.sqrt(), col_ms.sqrt()]).tolist()]
                scales_cached = (sc_vals[:1], sc_vals[1:])
            e['_axes_scales'] = scales_cached
        r_sc, c_sc = scales_cached
        ax = [ParamAxis(p.t, (j,), 1.0) for j in range(dim)]
        if dim == 3:
            ax += [ParamAxis(p.omega, (j,), r_sc[j]) for j in range(3)]
            if dof == 'affine':
                ax += [ParamAxis(p.scale, (j,), c_sc[j]) for j in range(3)]
                ax += [ParamAxis(p.shear, (j,), c_sc[c]) for j, c in enumerate((1, 2, 2))]
            return ax
        ax += [ParamAxis(p.omega, (0,), r_sc[0])]
        if dof == 'affine':
            ax += [ParamAxis(p.scale, (j,), c_sc[j]) for j in range(2)]
            ax += [ParamAxis(p.shear, (0,), c_sc[1])]
        return ax

    def _run_converging_path(p, dof, level, optimizer, iters, step, lr, eta_frac, eta_min, closure_loss):
        t_stage = time.time()
        if int(iters) <= 0:   # a zero-iteration stage is a stage the caller switched off: nothing to converge, nothing to flag
            return {'stage': f"{optimizer}@L{level}", 'level': int(level), 'path': p.name, 'iterations': 0, 'blocks': 0, 'tol_mm': None,
                    'probe_rejections': 0, 'converged': True, 'skipped': True, 'final_step_mm': 0.0}
        stage_voxel = sp_min_f * max(level, 1)
        # Coarse levels only SEED the finest one (capture range): one block with the early stop, never extended. The finest level is the
        # certificate -- extended up to max_extend_factor blocks, then reported as capped.
        max_ext = int(max_extend_factor) if (level == 1 and optimizer == 'lbfgs') else 1
        # a coarse level never early-stops (tolerance 0): on a small volume a 0.05-coarse-voxel step test fired before the seed was good
        # enough (24^3 rigid phantom: correlation 0.896 < 0.90); the finest level is judged by the step test and the manifold probe
        # Only L-BFGS stages are judged by the step test: an Adam step is learning-rate sized by construction, so a small step is no evidence of
        # convergence (2-D scattered-SyN and tiny-phantom cases ended early and lost accuracy). Adam stages run their block; they seed the finest level.
        judged = (optimizer == 'lbfgs') and level == 1
        tracker = PointStepTracker(tol=(float(convergence_tol_vox) * stage_voxel if judged else 1e-12), patience=2)
        tracker.start(_path_points(p, dof, level))
        done, blocks, rejected = 0, 0, 0
        axes = _path_axes(p, dof, level)
        if step is not None:
            # displacement of the sampled points per step in voxels -> parameter units, through the physical-shift scales:
            # axes are [t (dim), omega (1 or 3), scale (dim), shear (1 or 3)] and each group's lr uses the mean scale of its axes
            n_t, n_r = dim, (3 if dim == 3 else 1)
            sc = [a.scale_mm for a in axes]
            groups_scale = [1.0, float(np.mean(sc[n_t:n_t + n_r]))]
            if dof == 'affine':
                groups_scale += [float(np.mean(sc[n_t + n_r:n_t + n_r + dim])), float(np.mean(sc[n_t + n_r + dim:]))]
            else:
                groups_scale += [1.0, 1.0]
            lr = tuple(float(st) * sp_min_f / max(gs, 1e-12) for st, gs in zip(step, groups_scale))

        def _confirm(newly):
            """A small step is only evidence of convergence; the manifold probe measures the remaining distance (voxels)."""
            nonlocal rejected
            if not bool(newly.any()):
                return
            pr = probe_manifold(closure_loss, _path_axes(p, dof, level), stage_voxel, probe_vox=0.5)   # fresh axes: the L-BFGS stage re-binds the leaves
            if not bool(pr.remaining_vox[0] <= 3.0 * float(convergence_tol_vox)):
                tracker.reject(newly)
                rejected += 1
        if optimizer == 'lbfgs':
            # L-BFGS in SCALED variables: u_a = (displacement of the sampled points caused by parameter a) in voxels of this level
            # (core.parameter_scales). Raw (mm, rad, log-scale, shear) parameters have wildly different conditioning, which is
            # what made the quasi-Newton history crawl on a 12-parameter affine; in voxels every axis has comparable curvature.
            names = [n for n in ('t', 'omega', 'scale', 'shear') if any(getattr(p, n) is ax.tensor for ax in axes)]
            base = {n: getattr(p, n).detach().clone() for n in names}
            slices, k0 = {}, 0
            for n in names:
                slices[n] = slice(k0, k0 + base[n].numel()); k0 += base[n].numel()
            sc = torch.cat([torch.tensor([a_.scale_mm for a_ in axes if a_.tensor is getattr(p, n)], dtype=torch.float32, device=base[n].device) for n in names])
            to_param = stage_voxel / sc                                   # parameter change per voxel of displacement
            u = torch.zeros(k0, dtype=torch.float32, device=sc.device, requires_grad=True)
            check_every = 5
            opt = torch.optim.LBFGS([u], lr=1.0, max_iter=check_every, history_size=10,
                                    tolerance_grad=1e-9, tolerance_change=1e-11, line_search_fn='strong_wolfe')

            def _assign(leaf):
                for n in names:
                    v = base[n] + u[slices[n]] * to_param[slices[n]]
                    setattr(p, n, v.detach().requires_grad_(True) if leaf else v)

            def closure():
                opt.zero_grad(set_to_none=True)
                _assign(leaf=False)
                l_ = closure_loss()
                l_.backward()
                return l_
            n_blocks = max(1, math.ceil(iters / check_every))
            for call in range(n_blocks * max_ext):
                loss = opt.step(closure)
                _assign(leaf=True)
                p.clamp_()
                done += check_every
                newly = tracker.update(_path_points(p, dof, level))
                flags_lbfgs = torch.stack([newly.any(), tracker.active.any()]).tolist()
                if flags_lbfgs[0]:
                    pr = probe_manifold(closure_loss, _path_axes(p, dof, level), stage_voxel, probe_vox=0.5)
                    if not bool(pr.remaining_vox[0] <= 3.0 * float(convergence_tol_vox)):
                        tracker.reject(newly)
                        rejected += 1
                    elif not bool(tracker.active.any()):
                        last_loss[p.name] = loss.detach() if torch.is_tensor(loss) else float(loss)
                        break
                elif not flags_lbfgs[1]:
                    last_loss[p.name] = loss.detach() if torch.is_tensor(loss) else float(loss)
                    break
                last_loss[p.name] = loss.detach() if torch.is_tensor(loss) else float(loss)
            blocks = math.ceil((call + 1) / n_blocks)
        else:
            scale = 1.0
            last_check = 0
            pts_ = _path_points(p, dof, level)[0]
            pt_radius = (pts_ - C_phys).pow(2).sum(-1).mean().sqrt()
            best_stage_loss_t = torch.tensor(float('inf'), device=device_obj, dtype=torch.float32)
            best_stage_state = {n: getattr(p, n).detach().clone() for n in ('t', 'omega', 'scale', 'shear')}
            have_best_stage = torch.zeros((), device=device_obj, dtype=torch.bool)
            conv_flag = False
            for cycle in range(max_ext):
                blocks = cycle + 1
                lr_c = tuple(v * scale for v in lr)
                opt = torch.optim.Adam(p.params(dof, lr_c))
                if eta_frac is not None:      # cosine floor as a fraction of each group's lr (scale-free)
                    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i, f=float(eta_frac): f + (1.0 - f) * 0.5 * (1.0 + math.cos(math.pi * min(i, iters) / iters)))
                elif eta_min is not None:
                    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters, eta_min=eta_min * scale)
                else:
                    sched = None
                for it in range(iters):
                    opt.zero_grad(set_to_none=True)
                    loss = closure_loss()
                    with torch.no_grad():
                        ld = loss.detach().to(torch.float32)
                        imp = torch.isfinite(ld) & (ld < best_stage_loss_t)
                        have_best_stage = have_best_stage | imp
                        best_stage_loss_t = torch.where(imp, ld, best_stage_loss_t)
                        for n, buf in best_stage_state.items():
                            torch.where(imp, getattr(p, n).detach(), buf, out=buf)
                    loss.backward()
                    opt.step()
                    if sched is not None:
                        sched.step()
                    p.clamp_()
                    last_loss[p.name] = loss.detach()
                    done += 1
                    if done % 10 == 0 or it == iters - 1:
                        cur = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * (it + 1) / iters))   # cosine fraction of the cycle's lr
                        cap = (done - last_check) * cur * scale * (lr[0] + lr[1] * pt_radius)    # farthest the points could have moved (mm)
                        last_check = done
                        newly = tracker.update(_path_points(p, dof, level), capacity=cap)
                        if judged:
                            flags_ad = torch.stack([newly.any(), tracker.active.any()]).tolist()
                            if flags_ad[0]:
                                pr = probe_manifold(closure_loss, _path_axes(p, dof, level), stage_voxel, probe_vox=0.5)
                                if not bool(pr.remaining_vox[0] <= 3.0 * float(convergence_tol_vox)):
                                    tracker.reject(newly)
                                    rejected += 1
                                elif not bool(tracker.active.any()):
                                    conv_flag = True
                                    break
                            elif not flags_ad[1]:
                                conv_flag = True
                                break
                if conv_flag:
                    break
                scale *= 0.5
            with torch.no_grad():
                end_ld = closure_loss().detach().to(torch.float32)
                use_best = have_best_stage & (~torch.isfinite(end_ld) | (best_stage_loss_t < end_ld))
                for n, v in best_stage_state.items():
                    cur_p = getattr(p, n)
                    torch.where(use_best, v, cur_p, out=cur_p)
                last_loss[p.name] = torch.where(use_best, best_stage_loss_t, end_ld)
                act_t = tracker.active.any().to(torch.float32)
                step_t = tracker.last_step[0].to(torch.float32)
            return {'stage': f"{optimizer}@L{level}", 'level': int(level), 'path': p.name, 'iterations': int(done), 'blocks': int(blocks),
                    'tol_mm': tracker.tol, 'probe_rejections': int(rejected), 'converged': None, 'fixed_block': (not judged), 'final_step_mm': None,
                    '_active_t': act_t, '_step_t': step_t, 'seconds': round(time.time() - t_stage, 2)}
        with torch.no_grad():
            act_t = tracker.active.any().to(torch.float32)
            step_t = tracker.last_step[0].to(torch.float32)
        return {'stage': f"{optimizer}@L{level}", 'level': int(level), 'path': p.name, 'iterations': int(done), 'blocks': int(blocks),
                'tol_mm': tracker.tol, 'probe_rejections': int(rejected), 'converged': None, 'fixed_block': (not judged), 'final_step_mm': None,
                '_active_t': act_t, '_step_t': step_t, 'seconds': round(time.time() - t_stage, 2)}

    def _run_parallel_adam_paths(paths_list, dof, level, iters, step, lr, eta_frac, eta_min, use_full, samp):
        t_stage = time.time()
        iters_int = int(iters)
        if iters_int <= 0:
            return [
                {'stage': f"adam@L{level}", 'level': int(level), 'path': p_.name, 'iterations': 0, 'blocks': 0,
                 'tol_mm': None, 'probe_rejections': 0, 'converged': True, 'skipped': True, 'final_step_mm': 0.0}
                for p_ in paths_list
            ]
        m_p = len(paths_list)
        trackers = []
        pt_radii = []
        param_groups = []
        lr_tuples = []
        for p_ in paths_list:
            trk = PointStepTracker(tol=1e-12, patience=2)
            pts0 = _path_points(p_, dof, level)
            trk.start(pts0)
            trackers.append(trk)
            pt_radii.append((pts0[0] - C_phys).pow(2).sum(-1).mean().sqrt())
            axes_p = _path_axes(p_, dof, level)
            if step is not None:
                n_t, n_r = dim, 3
                sc = [a.scale_mm for a in axes_p]
                gs_l = [1.0, float(np.mean(sc[n_t:n_t + n_r]))]
                if dof == 'affine':
                    gs_l += [float(np.mean(sc[n_t + n_r:n_t + n_r + dim])), float(np.mean(sc[n_t + n_r + dim:]))]
                else:
                    gs_l += [1.0, 1.0]
                lr_p = tuple(float(st) * sp_min_f / max(gs, 1e-12) for st, gs in zip(step, gs_l))
            else:
                lr_p = lr
            lr_tuples.append(lr_p)
            param_groups.extend(p_.params(dof, lr_p))

        opt = torch.optim.Adam(param_groups)
        if eta_frac is not None:
            sched = torch.optim.lr_scheduler.LambdaLR(
                opt, lambda i, f=float(eta_frac): f + (1.0 - f) * 0.5 * (1.0 + math.cos(math.pi * min(i, iters_int) / iters_int))
            )
        elif eta_min is not None:
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters_int, eta_min=eta_min)
        else:
            sched = None

        best_losses = torch.full((m_p,), float('inf'), device=device_obj, dtype=torch.float32)
        have_best = torch.zeros((m_p,), device=device_obj, dtype=torch.bool)
        B_m = torch.stack([p_.B for p_ in paths_list], dim=0)
        w_scale_m = torch.stack([p_.w_scale for p_ in paths_list], dim=0) if paths_list[0].w_scale is not None else None
        w_shear_m = torch.stack([p_.w_shear for p_ in paths_list], dim=0) if paths_list[0].w_shear is not None else None
        best_t = torch.stack([p_.t.detach() for p_ in paths_list], dim=0).clone()
        best_omega = torch.stack([p_.omega.detach() for p_ in paths_list], dim=0).clone()
        best_scale = torch.stack([p_.scale.detach() for p_ in paths_list], dim=0).clone()
        best_shear = torch.stack([p_.shear.detach() for p_ in paths_list], dim=0).clone()
        need_reg = (eff_lambda_shear > 0 or eff_lambda_scale > 0) and dof == 'affine'

        def _batched_eval_inputs():
            t_m = torch.stack([p_.t for p_ in paths_list], dim=0)
            om_m = torch.stack([p_.omega for p_ in paths_list], dim=0)
            sc_m = torch.stack([p_.scale for p_ in paths_list], dim=0)
            sh_m = torch.stack([p_.shear for p_ in paths_list], dim=0)
            A_m = _batched_path_matrices_3d(om_m, B_m, sc_m, sh_m, dof)
            if need_reg:
                sc_s = (w_scale_m * sc_m.square()).sum(dim=-1) if w_scale_m is not None else sc_m.square().sum(dim=-1)
                sh_s = (w_shear_m * sh_m.square()).sum(dim=-1) if w_shear_m is not None else sh_m.square().sum(dim=-1)
                reg_m = eff_lambda_scale * sc_s + eff_lambda_shear * sh_s
            else:
                reg_m = None
            return A_m, t_m, om_m, sc_m, sh_m, reg_m

        done = 0
        last_check = 0
        for it in range(iters_int):
            opt.zero_grad(set_to_none=True)
            A_m, t_m, om_m, sc_m, sh_m, reg_m = _batched_eval_inputs()
            losses_m = objective_batched_matrices(A_m, t_m, level, full=use_full, sampling=samp, reg_terms=reg_m)
            with torch.no_grad():
                ld = losses_m.detach().to(torch.float32)
                imp = torch.isfinite(ld) & (ld < best_losses)
                have_best = have_best | imp
                best_losses = torch.where(imp, ld, best_losses)
                imp2 = imp.unsqueeze(1)
                best_t = torch.where(imp2, t_m.detach(), best_t)
                best_omega = torch.where(imp2, om_m.detach(), best_omega)
                best_scale = torch.where(imp2, sc_m.detach(), best_scale)
                best_shear = torch.where(imp2, sh_m.detach(), best_shear)
            losses_m.sum().backward()
            opt.step()
            if sched is not None:
                sched.step()
            for p_ in paths_list:
                p_.clamp_()
            done += 1
            if done % 10 == 0 or it == iters_int - 1:
                cur = 0.02 + 0.98 * 0.5 * (1.0 + math.cos(math.pi * (it + 1) / iters_int))
                dt_c = done - last_check
                last_check = done
                for idx_p, p_ in enumerate(paths_list):
                    lr_p = lr_tuples[idx_p]
                    cap = dt_c * cur * (lr_p[0] + lr_p[1] * pt_radii[idx_p])
                    trackers[idx_p].update(_path_points(p_, dof, level), capacity=cap)

        with torch.no_grad():
            A_m, t_m, _, _, _, reg_m = _batched_eval_inputs()
            end_ld = objective_batched_matrices(A_m, t_m, level, full=use_full, sampling=samp, reg_terms=reg_m).detach().to(torch.float32)
            use_best = have_best & (~torch.isfinite(end_ld) | (best_losses < end_ld))
            out_logs = []
            dt_sec = round(time.time() - t_stage, 2)
            best_map = (best_t, best_omega, best_scale, best_shear)
            for idx_p, p_ in enumerate(paths_list):
                ub_i = use_best[idx_p]
                for n, bt in zip(('t', 'omega', 'scale', 'shear'), best_map):
                    cur_p = getattr(p_, n)
                    torch.where(ub_i, bt[idx_p], cur_p, out=cur_p)
                last_loss[p_.name] = torch.where(ub_i, best_losses[idx_p], end_ld[idx_p])
                out_logs.append({
                    'stage': f"adam@L{level}", 'level': int(level), 'path': p_.name, 'iterations': int(done), 'blocks': 1,
                    'tol_mm': trackers[idx_p].tol, 'probe_rejections': 0, 'converged': None, 'fixed_block': True, 'final_step_mm': None,
                    '_active_t': trackers[idx_p].active.any().to(torch.float32),
                    '_step_t': trackers[idx_p].last_step[0].to(torch.float32),
                    'seconds': dt_sec,
                })
        return out_logs

    def _run_schedule(paths):
        snap = {}
        for si, stage in enumerate(schedule):
            if si == len(schedule) - 1:   # the pose entering the finest stage (kept as a fallback for the self-check below)
                snap = {p_.name: {n: getattr(p_, n).detach().clone() for n in ('t', 'omega', 'scale', 'shear')} for p_ in paths}
            level, iters, dof = int(stage['level']), int(stage['iters']), stage['dof']
            use_full = bool(stage.get('full_grid', False)); samp = stage.get('sampling', None)
            opt_stage = stage.get('optimizer', 'adam')
            if _can_batch_obj and len(paths) > 1 and opt_stage == 'adam':
                convergence_log.extend(_run_parallel_adam_paths(
                    paths, dof, level, iters, stage.get('step'), stage.get('lr'), stage.get('eta_frac'), stage.get('eta_min'), use_full, samp
                ))
            else:
                for p in paths:
                    convergence_log.append(_run_converging_path(
                        p, dof, level, opt_stage, iters, stage.get('step'), stage.get('lr'), stage.get('eta_frac'), stage.get('eta_min'),
                        lambda p=p: objective(p, dof, level, full=use_full, sampling=samp)))
            if stage.get('select', False) and len(paths) > 1:
                with torch.no_grad():
                    if _can_batch_obj:
                        A_sel = torch.stack([p.matrix(dof) for p in paths], dim=0)
                        t_sel = torch.stack([p.t for p in paths], dim=0)
                        reg_sel = (
                            torch.stack([p.regularization_loss(dof, lambda_shear=eff_lambda_shear, lambda_scale=eff_lambda_scale) for p in paths], dim=0)
                            if ((eff_lambda_shear > 0 or eff_lambda_scale > 0) and dof == 'affine')
                            else None
                        )
                        scores_t = objective_batched_matrices(A_sel, t_sel, level, full=True, sampling=1.0, reg_terms=reg_sel)
                    else:
                        scores_t = torch.stack([objective(p, dof, level, full=True, sampling=1.0) for p in paths])
                    best = int(torch.argmin(scores_t).item())
                if verbose:
                    full_scores = [float(s.item()) for s in scores_t]
                    print(f"  stage {si} (level {level}): path scores {[(p.name, round(s_, 4)) for p, s_ in zip(paths, full_scores)]} -> keep '{paths[best].name}'", flush=True)
                paths = [paths[best]]
        if len(paths) > 1:   # no select stage in the schedule: pick by final-level full loss
            with torch.no_grad():
                scores_t = torch.stack([objective(p, schedule[-1]['dof'], int(schedule[-1]['level']), full=True, sampling=1.0) for p in paths])
                best = int(torch.argmin(scores_t).item())
            paths = [paths[best]]
        return paths[0], snap.get(paths[0].name)

    winner, pre_final = _run_schedule(paths)

    # 4b. self-check: the optimised pose must beat doing nothing. Baselines are the two trivial starts
    # (identity at the origin, and identity at the centre-of-mass offset), scored with the SAME objective
    # on the same full coarse grid as the candidate search. If the coarse check fails (e.g. a large-brain
    # affine whose full-res alignment slightly shifts coarse-level MI), cross-check at a finer pyramid level
    # before retrying or rejecting. A pose no better than doing nothing at both levels is an error, not a result.
    coarse_dof = schedule[-1]['dof']
    base_starts = [('Identity', np.zeros(dim)), ('Identity_FOV', t_fov)] if is_internal_fov_pair else [('Identity', np.zeros(dim)), ('Identity_CoM', t_init)]
    if ct_tomo is not None and t_tomo_base is not None and A_tomo_base is not None:
        base_starts = [('CT_Tomo_Scaled', t_tomo_base), ('CT_Tomo_Rigid', ct_tomo['c_anchor_m'] - ct_tomo['c_anchor_f'])] + base_starts
    base_probe = _make_path(np.eye(dim), np.zeros(dim), '_base_probe')
    B_base_stack = torch.as_tensor(
        np.stack([np.asarray(A_tomo_base if b_name == 'CT_Tomo_Scaled' else np.eye(dim), dtype=np.float32) for b_name, _ in base_starts], axis=0),
        dtype=torch.float32,
        device=device_obj,
    )
    t_base_stack = torch.as_tensor(
        np.stack([np.asarray(b_t, dtype=np.float32) for _, b_t in base_starts], axis=0),
        dtype=torch.float32,
        device=device_obj,
    )
    _baselines_cache = {}

    def _fails_against(loss_val, best_base_val):
        return not np.isfinite(loss_val) or loss_val > best_base_val + max(
            SELF_CHECK_TOLERANCE, SELF_CHECK_RELATIVE_TOLERANCE * abs(best_base_val)
        )

    def _eval_self_check(path_obj, level):
        with torch.no_grad():
            if level not in _baselines_cache:
                check_losses = [objective(path_obj, coarse_dof, level, full=True, sampling=1.0)]
                for idx_b in range(len(base_starts)):
                    base_probe.B = B_base_stack[idx_b]
                    base_probe.t = t_base_stack[idx_b]
                    check_losses.append(objective(base_probe, coarse_dof, level, full=True, sampling=1.0))
                check_vals = torch.stack(check_losses).tolist()
                loss_val = float(check_vals[0])
                b_dict = {b_name: float(val) for (b_name, _), val in zip(base_starts, check_vals[1:])}
                _baselines_cache[level] = (b_dict, min(b_dict.values()))
            else:
                loss_val = float(objective(path_obj, coarse_dof, level, full=True, sampling=1.0).item())
        b_dict, best_b = _baselines_cache[level]
        return loss_val, b_dict, best_b, _fails_against(loss_val, best_b)

    final_coarse, baselines, _, failed_coarse = _eval_self_check(winner, coarse)
    finer_level = None
    final_finer = None
    baselines_finer = None
    failed_self_check = failed_coarse

    if failed_coarse:
        smaller_levels = [int(s['level']) for s in schedule if int(s['level']) < coarse]
        if smaller_levels:
            finer_candidates = [lvl for lvl in smaller_levels if lvl <= 4]
            finer_level = max(finer_candidates) if finer_candidates else max(smaller_levels)
            final_finer, baselines_finer, _, failed_finer = _eval_self_check(winner, finer_level)
            failed_self_check = failed_coarse and failed_finer

    if failed_self_check:
        # A multi-start can commit to a rotated start that never returns (a featureless pair: the identity is the best answer and the
        # data cannot pull a candidate back to it). Before declaring failure, run the whole schedule once from each trivial start.
        for b_name, b_t in sorted(base_starts, key=lambda kv: baselines[kv[0]]):
            B_b = A_tomo_base if b_name == 'CT_Tomo_Scaled' else np.eye(dim)
            retry, retry_pre = _run_schedule([_make_path(B_b, b_t, b_name)])
            retry_coarse, _, _, retry_failed_coarse = _eval_self_check(retry, coarse)
            retry_finer = None
            retry_failed = retry_failed_coarse
            if retry_failed_coarse and finer_level is not None:
                retry_finer, _, _, retry_failed_finer = _eval_self_check(retry, finer_level)
                retry_failed = retry_failed_coarse and retry_failed_finer
            if (not retry_failed) or (np.isfinite(retry_coarse) and retry_coarse < final_coarse):
                winner, final_coarse, pre_final = retry, retry_coarse, retry_pre
                if finer_level is not None:
                    if retry_finer is None:
                        retry_finer, _, _, _ = _eval_self_check(retry, finer_level)
                    final_finer = retry_finer
                failed_self_check = retry_failed
            if not failed_self_check:
                break
    if failed_self_check and pre_final is not None:
        # the finest stage converged to its own optimum, which on a weak-signal pair can score worse on the coarse grid than the pose that
        # entered it; accept the pose entering the finest stage if THAT beats doing nothing
        q = _make_path(winner.B.detach().cpu().numpy(), np.zeros(dim), winner.name + '_pre_finest')
        with torch.no_grad():
            for n, v in pre_final.items():
                getattr(q, n).copy_(v)
        pre_coarse, _, _, pre_failed_coarse = _eval_self_check(q, coarse)
        pre_finer = None
        pre_failed = pre_failed_coarse
        if pre_failed_coarse and finer_level is not None:
            pre_finer, _, _, pre_failed_finer = _eval_self_check(q, finer_level)
            pre_failed = pre_failed_coarse and pre_failed_finer
        if (not pre_failed) or (np.isfinite(pre_coarse) and pre_coarse < final_coarse):
            winner, final_coarse = q, pre_coarse
            if finer_level is not None:
                if pre_finer is None:
                    pre_finer, _, _, _ = _eval_self_check(q, finer_level)
                final_finer = pre_finer
            failed_self_check = pre_failed
    del B_base_stack, t_base_stack
    if failed_self_check:
        finer_detail = (
            f" and loss {final_finer:.4f} at pyramid level {finer_level} ({baselines_finer})"
            if finer_level is not None and final_finer is not None
            else ""
        )
        raise RobustAffineSolverError(
            f"robust_affine: the optimised pose (loss {final_coarse:.4f} at pyramid level {coarse}"
            f"{finer_detail}) is not better "
            f"than doing nothing ({baselines}); the solver did not find a usable alignment for this pair.")

    # 5. export --------------------------------------------------------------------------
    from .transforms import TransformChain, TransformElement, apply_transforms as _apply_transforms
    A_fin, t_fin = winner.numpy_affine()
    b_phys = com_f + t_fin - A_fin @ com_f
    _kind_lin = 'rigid' if dof == 'rigid' else 'affine'
    if write_transforms:
        tx_final = ants.create_ants_transform(transform_type='AffineTransform', precision='float', dimension=dim)
        tx_final.set_parameters(np.concatenate([A_fin.flatten(), t_fin]))
        tx_final.set_fixed_parameters(com_f)
        out_dir = tempfile.mkdtemp(prefix="robust_affine_pt_")
        final_tx_path = os.path.join(out_dir, "affine.mat")
        ants.write_transform(tx_final, final_tx_path)
        fwd_tx_out = [final_tx_path]
        inv_tx_out = [final_tx_path]
        fwd_chain = TransformChain.from_paths([final_tx_path])
        inv_chain = TransformChain.from_paths([final_tx_path], [True])
    else:
        fwd_tx_out = []
        inv_tx_out = []
        fwd_chain = TransformChain([TransformElement.from_affine(A_fin, b_phys, invert=False, kind=_kind_lin)])
        inv_chain = TransformChain([TransformElement.from_affine(A_fin, b_phys, invert=True, kind=_kind_lin)])
    if return_warped:
        warped_mov_out = _apply_transforms(
            fixed=fixed,
            moving=moving,
            transformlist=fwd_tx_out if write_transforms else fwd_chain,
            interpolator='linear',
            device=str(device_obj),
        )
    else:
        warped_mov_out = None
    final_loss_raw = last_loss.get(winner.name, float('nan'))
    sync_tensors = []
    has_loss_tensor = torch.is_tensor(final_loss_raw)
    if has_loss_tensor:
        sync_tensors.append(final_loss_raw.detach().to(torch.float32).reshape(()))
    pending_stages = [entry for entry in convergence_log if '_active_t' in entry]
    for entry in pending_stages:
        sync_tensors.append(entry.pop('_active_t').reshape(()))
        sync_tensors.append(entry.pop('_step_t').reshape(()))
    if sync_tensors:
        synced_vals = torch.stack(sync_tensors).tolist()
        ofs = 0
        if has_loss_tensor:
            final_loss_val = float(synced_vals[0])
            ofs = 1
        else:
            final_loss_val = float(final_loss_raw)
        for idx_s, entry in enumerate(pending_stages):
            entry['converged'] = not (float(synced_vals[ofs + 2 * idx_s]) > 0.5)
            entry['final_step_mm'] = float(synced_vals[ofs + 2 * idx_s + 1])
    else:
        final_loss_val = float(final_loss_raw)
    self_check_info = {
        'final_loss_coarse': final_coarse,
        'baseline_losses_coarse': baselines,
        'coarse_level': coarse,
    }
    if finer_level is not None and final_finer is not None:
        self_check_info['finer_level'] = finer_level
        self_check_info['final_loss_finer'] = final_finer
        self_check_info['baseline_losses_finer'] = baselines_finer
    elapsed = time.time() - t0
    return {
        'warpedmovout': warped_mov_out,
        'fwdtransforms': fwd_tx_out,
        'invtransforms': inv_tx_out,
        'whichtoinvert_inv': [True],
        'fwd_chain': fwd_chain,
        'inv_chain': inv_chain,
        'affine_matrix': (A_fin, b_phys),
        'runtime_seconds': elapsed,
        'time': elapsed,
        'init_candidate': winner.name,
        'init_score': float(keep[0][0]),
        'final_loss': final_loss_val,
        'candidates_scored': [(n, s) for s, n, _, _ in scored],
        'status': 'SUCCESS',
        'solver': 'pytorch',
        'self_check': self_check_info,
        'convergence': convergence_log,
    }


def _compute_salient_gradient_correlation(fi_norm: ants.ANTsImage, warped_norm: ants.ANTsImage) -> float:
    """Computes Pearson correlation strictly on the top 10% gradient magnitude within foreground."""
    f_arr = fi_norm.numpy()
    w_arr = warped_norm.numpy()
    fg = f_arr > 0.05
    if fg.sum() < 100:
        fg = f_arr > 0.0
    if fg.sum() < 20:
        return 0.0
    gx, gy, gz = np.gradient(f_arr)
    g_mag = np.sqrt(gx**2 + gy**2 + gz**2)
    thresh = np.percentile(g_mag[fg], 90)
    salient = (g_mag >= thresh) & fg
    if salient.sum() < 50:
        salient = fg
    f_vals = f_arr[salient]
    w_vals = w_arr[salient]
    std_f = float(np.std(f_vals))
    std_w = float(np.std(w_vals))
    if std_f < 1e-6 and std_w < 1e-6:
        return 1.0 if np.allclose(f_vals, w_vals, atol=1e-3) else 0.0
    if std_f < 1e-6 or std_w < 1e-6:
        return 0.0
    c = np.corrcoef(f_vals, w_vals)[0, 1]
    return float(c) if not np.isnan(c) else -1.0


def _run_tournament_affine(
    fixed: ants.ANTsImage,
    moving: ants.ANTsImage,
    initial_transform: str = None,
    device: str = 'auto',
    verbose: bool = False,
    seed: int = 42,
    preset: str = 'default',
    sampling_percentage: float = 0.02,
    enable_pca_candidates: bool = False,
    return_warped: bool = True,
    **kwargs
) -> dict:
    """
    Tournament-based fail-safe robust affine registration pipeline.
    
    Generates multi-modal candidates:
    1. PyTorch fast intensity Lie algebra solver (CoM + orientation cones)
    2. Continuous Sampled Sinkhorn Optimal Transport (percentage-based MIND-SSC)
    3. Discrete SIFT3D Extrema Keypoints + RANSAC
    4. SO(3) sampled wide-angle rotation grid search
    
    Selects winning candidate via Consensus Landmark TRE gating and Salient Structural Correlation,
    then executes multi-resolution polish if non-intensity candidate wins.
    """
    t_start = time.time()
    from syntx.core.utils import normalize_image
    dim = fixed.dimension

    if dim != 3:
        return _run_pytorch_affine_solver(
            fixed, moving,
            initial_tx_path=initial_transform,
            preset=preset,
            device=device,
            verbose=verbose,
            seed=seed,
            return_warped=return_warped,
            **kwargs
        )

    from .landmarks import (
        sampled_optimal_transport_affine,
        score_rotation_candidates_sampled,
        detect_sift3d,
        match_landmarks,
        ransac_filter,
    )
    from .landmarks.orient import pca_rotation_candidates

    fi_n = normalize_image(fixed, method="auto")
    mi_n = normalize_image(moving, method="auto")
    fi_tour = cap_ants_image(fi_n, 2.0) if int(np.prod(fi_n.shape[:3])) > 16_777_216 else fi_n
    mi_tour = cap_ants_image(mi_n, 2.0) if int(np.prod(mi_n.shape[:3])) > 16_777_216 else mi_n

    from .device import resolve_device as _resolve_device
    dev = _resolve_device(device, task='affine')

    candidates = {}

    # Candidate 1: Standard PyTorch Robust Affine (Fast multi-start)
    t0 = time.time()
    try:
        res_aff = _run_pytorch_affine_solver(
            fi_n, mi_n,
            initial_tx_path=initial_transform,
            preset="fast",
            device=dev,
            verbose=verbose,
            seed=seed,
            return_warped=False,
            **kwargs
        )
        candidates["robust_affine"] = {
            "tx": res_aff["fwdtransforms"][0],
            "res": res_aff,
            "time": time.time() - t0,
            "type": "intensity"
        }
    except Exception as e:
        logger.warning("Tournament candidate 'robust_affine' failed: %s", e)

    # Candidate 2: Continuous Sampled Sinkhorn OT
    t0 = time.time()
    try:
        ot_res = sampled_optimal_transport_affine(
            fi_n, mi_n,
            sampling_percentage=sampling_percentage,
            return_dict=True,
            device=dev
        )
        candidates["sinkhorn_ot"] = {
            "tx": ot_res["transform_path"],
            "time": time.time() - t0,
            "type": "ot"
        }
    except Exception as e:
        logger.debug("Tournament candidate 'sinkhorn_ot' failed: %s", e)

    # Candidate 3: SIFT3D Extrema Keypoints + RANSAC
    has_sift = False
    pts_f_inl, pts_m_inl = None, None
    t0 = time.time()
    try:
        cf, df = detect_sift3d(fi_tour, preprocess=False, max_keypoints=250)
        cm, dm = detect_sift3d(mi_tour, preprocess=False, max_keypoints=250)
        if len(cf) >= 10 and len(cm) >= 10:
            m = match_landmarks(cf, cm, df, dm, ratio_thresh=0.92, mutual=True, device=dev)
            inl, M_sift = ransac_filter(cf, cm, m, model="rigid", max_iter=2000, inlier_thresh_mm=10.0)
            if len(inl) >= 4:
                has_sift = True
                pts_f_inl = cf[inl[:, 0], :3]
                pts_m_inl = cm[inl[:, 1], :3]
                tx = ants.create_ants_transform(transform_type="AffineTransform", dimension=3)
                tx.set_parameters(np.concatenate([M_sift[:3, :3].ravel(), M_sift[:3, 3]]))
                tx.set_fixed_parameters(np.zeros(3))
                with tempfile.NamedTemporaryFile(suffix=".mat", delete=False) as f:
                    sift_tx = f.name
                ants.write_transform(tx, sift_tx)
                candidates["sift3d"] = {
                    "tx": sift_tx,
                    "time": time.time() - t0,
                    "type": "sift"
                }
    except Exception as e:
        logger.debug("Tournament candidate 'sift3d' failed: %s", e)

    # Candidate 4: Fast SO(3) Wide-Angle Rotation Search
    t0 = time.time()
    try:
        cand_rotations = [np.eye(3)]
        for deg in [-90, -45, 45, 90, 180]:
            rad = np.radians(deg)
            # pitch (X)
            cand_rotations.append(np.array([[1, 0, 0], [0, np.cos(rad), -np.sin(rad)], [0, np.sin(rad), np.cos(rad)]]))
            # roll (Y)
            cand_rotations.append(np.array([[np.cos(rad), 0, np.sin(rad)], [0, 1, 0], [-np.sin(rad), 0, np.cos(rad)]]))
            # yaw (Z)
            cand_rotations.append(np.array([[np.cos(rad), -np.sin(rad), 0], [np.sin(rad), np.cos(rad), 0], [0, 0, 1]]))
        rot_scores = score_rotation_candidates_sampled(
            fi_n, mi_n, cand_rotations,
            sampling_percentage=0.01,
            feature_type="mind",
            device=dev
        )
        best_rot_cand = rot_scores[0]
        ident_score = next((r["score"] for r in rot_scores if np.allclose(r["rotation"], np.eye(3))), -1.0)
        if best_rot_cand["score"] > ident_score + 0.05 and not np.allclose(best_rot_cand["rotation"], np.eye(3)):
            R_best = best_rot_cand["rotation"]
            cf_phys = np.array(compute_center_of_mass(fi_n))
            cm_phys = np.array(compute_center_of_mass(mi_n))
            t_rot = cm_phys - R_best @ cf_phys
            tx_r = ants.create_ants_transform(transform_type="AffineTransform", dimension=3)
            tx_r.set_parameters(np.concatenate([R_best.ravel(), t_rot]))
            tx_r.set_fixed_parameters(np.zeros(3))
            with tempfile.NamedTemporaryFile(suffix=".mat", delete=False) as f:
                rot_tx = f.name
            ants.write_transform(tx_r, rot_tx)
            candidates["wide_rotation"] = {
                "tx": rot_tx,
                "time": time.time() - t0,
                "type": "rotation_search"
            }
    except Exception as e:
        logger.debug("Tournament wide-angle rotation search skipped: %s", e)

    # Candidate 5: PCA-Seeded Orientation Tournament Candidates (off by default)
    if enable_pca_candidates:
        t0 = time.time()
        try:
            if 'cf' in locals() and 'cm' in locals() and len(cf) >= 10 and len(cm) >= 10:
                pca_cands = pca_rotation_candidates(cf[:, :3], cm[:, :3])
                pca_scores = score_rotation_candidates_sampled(
                    fi_n, mi_n, pca_cands,
                    sampling_percentage=0.01,
                    feature_type="mind",
                    device=dev
                )
                if pca_scores and len(pca_scores) > 0:
                    best_pca = pca_scores[0]
                    ident_score = next((r["score"] for r in pca_scores if np.allclose(r["rotation"], np.eye(3))), -1.0)
                    if best_pca["score"] > ident_score + 0.05 and not np.allclose(best_pca["rotation"], np.eye(3)):
                        R_pca = best_pca["rotation"]
                        cf_phys = np.array(compute_center_of_mass(fi_n))
                        cm_phys = np.array(compute_center_of_mass(mi_n))
                        t_pca = cm_phys - R_pca @ cf_phys
                        tx_pca = ants.create_ants_transform(transform_type="AffineTransform", dimension=3)
                        tx_pca.set_parameters(np.concatenate([R_pca.ravel(), t_pca]))
                        tx_pca.set_fixed_parameters(np.zeros(3))
                        with tempfile.NamedTemporaryFile(suffix=".mat", delete=False) as f:
                            pca_tx = f.name
                        ants.write_transform(tx_pca, pca_tx)
                        candidates["pca_orientation"] = {
                            "tx": pca_tx,
                            "time": time.time() - t0,
                            "type": "pca_orientation"
                        }
        except Exception as e:
            logger.debug("Tournament PCA orientation candidate skipped: %s", e)

    if not candidates:
        raise RuntimeError("All tournament candidates failed to produce an initial transform.")

    from .transforms import apply_transforms as _apply_transforms
    # Tournament Scoring & Gating
    scores = {}
    for cand_name, info in candidates.items():
        tx_path = info["tx"]
        warped_i = _apply_transforms(fixed=fi_tour, moving=mi_tour, transformlist=[tx_path], interpolator="linear", device=str(dev))
        c_sal = _compute_salient_gradient_correlation(fi_tour, warped_i)

        tre = float("nan")
        if has_sift and pts_f_inl is not None:
            try:
                tx_itk = ants.read_transform(tx_path)
                p = np.array(tx_itk.parameters)
                fp = np.array(tx_itk.fixed_parameters)
                A = p[:9].reshape(3, 3)
                t = p[9:]
                c_itk = fp if len(fp) == 3 else np.zeros(3)
                pred_m = (A @ (pts_f_inl - c_itk).T).T + c_itk + t
                tre = float(np.mean(np.linalg.norm(pred_m - pts_m_inl, axis=1)))
            except Exception:
                pass

        scores[cand_name] = {
            "salient_cc": c_sal,
            "tre": tre,
            "info": info
        }

    # Selection Logic:
    # Rule 1: Consensus Landmark TRE Gating: Reject candidate with TRE > 15mm if a candidate with TRE < 6mm exists.
    tre_gate_passed = {}
    min_tre = min([s["tre"] for s in scores.values() if not np.isnan(s["tre"])], default=float("nan"))

    for c_name, s_val in scores.items():
        if not np.isnan(min_tre) and min_tre < 6.0:
            if not np.isnan(s_val["tre"]) and s_val["tre"] > 15.0:
                continue
        tre_gate_passed[c_name] = s_val

    if not tre_gate_passed:
        tre_gate_passed = scores

    # Rule 2: Pick highest Salient Correlation among surviving candidates
    winner_name = max(tre_gate_passed.keys(), key=lambda k: tre_gate_passed[k]["salient_cc"])
    winner_cand = candidates[winner_name]

    if verbose:
        logger.info(f"[robust_affine tournament] Selected winning candidate: '{winner_name}'")

    # Polish Step:
    if winner_name == "robust_affine":
        final_tx = winner_cand["tx"]
    else:
        try:
            res_polished = _run_pytorch_affine_solver(
                fi_n, mi_n,
                initial_tx_path=winner_cand["tx"],
                preset="fast",
                multi_start=False,
                device=dev,
                verbose=verbose,
                seed=seed,
                return_warped=False,
                **kwargs
            )
            final_tx = res_polished["fwdtransforms"][0]
        except Exception as e:
            logger.warning("Polish of winning candidate '%s' failed (%s); retaining unpolished transform", winner_name, e)
            final_tx = winner_cand["tx"]

    warped_mov = _apply_transforms(fixed=fixed, moving=moving, transformlist=[final_tx], device=str(dev)) if return_warped else None
    return {
        'fwdtransforms': [final_tx],
        'invtransforms': [final_tx],
        'whichtoinvert_inv': [True],
        'warpedmovout': warped_mov,
        'warpedfixout': fixed,
        'winner': winner_name,
        'candidates': list(candidates.keys()),
        'runtime_seconds': time.time() - t_start,
        'time': time.time() - t_start,
        'status': 'SUCCESS',
        'solver': 'pytorch',
    }


def _cap_anisotropic_working_image(image: ants.ANTsImage, max_resolution_mm: float = 1.0) -> ants.ANTsImage:
    """Anisotropy-safe working-image capping: coarsens sub-millimeter axes to max_resolution_mm
    while preserving native resolution on axes that are already >= max_resolution_mm (e.g. z-slices)."""
    return cap_ants_image(image, max_resolution_mm=max_resolution_mm, policy='deformable')


def _robust_affine_impl(
    fixed: ants.ANTsImage,
    moving: ants.ANTsImage,
    initial_transform: str = None,
    mode: str = 'auto',
    tournament: bool = False,
    multi_start: bool = True,
    n_starts: int = 3,
    cone_angles_deg: list = None,
    num_rotations: int = 6,
    low_res_spacing: float = 4.0,
    device: str = 'auto',
    seed: int = None,
    verbose: bool = False,
    enable_landmarks: bool = False,
    enable_pca_candidates: bool = False,
    lambda_shear: float = 0.02,
    lambda_scale: float = 0.01,
    cluster_threshold: float = 0.35,
    dof: str = 'affine',
    wide_angles: bool = False,
    levels: list = None,
    iterations: list = None,
    reg_iterations: list = None,
    setting: str = 'default',
    return_warped: bool = True,
    write_transforms: bool = True,
    **kwargs
) -> dict:
    """
    Robust affine (or rigid) alignment of ``moving`` to ``fixed``, 2-D or 3-D.

    Returns transforms in the ANTs convention, ready for ``ants.apply_transforms`` or as the
    ``initial_transform`` of a syntx deformable registration::

        aff = syntx.robust_affine(fixed, moving)                 # default: mode='auto'
        warped = aff['warpedmovout']
        reg = syntx.tvf(fixed, moving, initial_transform=aff['fwdtransforms'])

        syntx.robust_affine(fixed, moving, dof='rigid')          # same subject (e.g. motion)
        syntx.robust_affine(fixed, moving, preset='accurate')    # slower, a little more accurate
        syntx.robust_affine(fixed, moving, levels=[4, 2, 1])     # custom multi-resolution levels

    How it works (the default ``mode='auto'``): both images are reduced to a coarse pyramid
    level; a set of starting poses -- the centre-of-mass alignment plus small single-axis
    rotations ("cone" candidates, +-6 to +-24 degrees), plus ``initial_transform`` if given -- is
    scored by Mattes mutual information; the ``n_starts`` best are optimised (rigid first,
    then full affine) through finer levels until one is kept and refined at full resolution.
    If this PyTorch solver fails, ``RobustAffineSolverError`` is raised (no silent fallback to ANTs). Results are
    deterministic for a given device (``seed`` defaults to 42). See docs/AFFINE_GUIDE.md.

    Parameters
    ----------
    fixed, moving : ants.ANTsImage
        Target and source images (same dimension, 2-D or 3-D), in their native physical space.
    initial_transform : str, optional
        Path to an ITK/ANTs ``.mat`` transform. PyTorch solver: added as one more start
        candidate. ANTs path: a start candidate with ``multi_start``, otherwise the
        initialisation of ``ants.registration``. Ignored by ``'com_only'``.
    mode : str, default 'auto'
        Algorithm; see the module docstring. ``'auto'`` (PyTorch; a solver failure raises
        ``RobustAffineSolverError``, never falls back),
        ``'pytorch'`` (aliases ``'gpu'``, ``'pytorch_gpu'``; same as ``'auto'``), ``'ants_fast'`` /
        ``'ants'``, ``'com_only'`` / ``'translation_only'``, ``'tournament'`` (alias
        ``'auto_tournament'``; 3-D). Any other string raises ValueError. For a faster
        schedule use ``preset='fast'``.
    levels : int or list/tuple of int, optional
        Multi-resolution pyramid downsampling shrink factors (e.g. [4, 2, 1] or [8, 4, 2, 1]),
        providing consistent level control across syn, tvf, syngs, greedy, and robust_affine.
    iterations : int or list/tuple of int, optional
        Optimization iterations per level (e.g. [50, 100, 40]). ``reg_iterations`` is supported
        as an alias.
    dof : {'affine', 'rigid'}, default 'affine'
        PyTorch solver only. ``'rigid'`` keeps scale and shear at identity (translation +
        rotation) -- use it for the same subject (e.g. motion correction), where a free affine
        can drift into a spurious scale change. Ignored if a ``schedule`` kwarg is given.
    tournament : bool, default False
        Same as ``mode='tournament'``.
    multi_start : bool, default True
        Score several start candidates instead of one (both PyTorch and ANTs paths).
    n_starts : int, default 3
        PyTorch solver: how many of the best-scoring candidates are optimised in parallel.
    cone_angles_deg : list of float, optional
        PyTorch solver: the rotation angles (degrees, each tried about every axis) of the cone
        candidates. Default +-6, +-12, +-18, +-24.
    num_rotations : int, default 6
        ANTs path only: number of cone angles (from -12, -8, -4, 4, 8, 12 degrees) to try.
    low_res_spacing : float, default 4.0
        ANTs path only: voxel spacing (mm) of the images used to score the start candidates.
    device : str, default 'auto'
        'auto' (CUDA, else MPS, else CPU), 'cpu', 'cuda' or 'mps'.
    seed : int, optional
        Random seed (None = 42). Fixes the candidate generation and point sampling.
    verbose : bool, default False
        Print the candidates, their scores and the timing.
    enable_landmarks : bool, default False
        3-D: add a keypoint-based (SIFT3D) start candidate. Adds ~4 s; off by default because
        it can displace a better cone candidate on hard pairs.
    enable_pca_candidates : bool, default False
        Tournament pool only: add PCA-seeded orientation hypotheses from landmark clouds. Off
        by default because continuous moments are risky on bilateral cranial geometries and
        subject to 180° flips.
    lambda_shear, lambda_scale : float, default 0.02, 0.01
        PyTorch solver: penalties keeping shear and scale near identity.
    cluster_threshold : float, default 0.35
        PyTorch solver: minimum pose difference (radians, SE(3)) between kept start candidates,
        so the ``n_starts`` paths are not near-duplicates.
    levels : list of int, optional
        Pyramid downsampling shrink factors, coarse-to-fine (e.g. [4, 2, 1] or [8, 4, 2, 1]).
    iterations, reg_iterations : int or list of int, optional
        Optimization iterations per pyramid level. Both names are accepted interchangeably.
    **kwargs
        PyTorch solver: ``preset`` ('default', 'accurate', 'fast'), ``schedule`` (list of
        stage dicts), ``sampling_percentage``, ``num_bins``, ``mask_mode``, ``fg_dice_weight``,
        ``sample_weighting``, ``valid_margin_slices`` (default 1: drop the slab-edge slice of an anisotropic fixed image
        from the metric; 0 disables), ... (see ``_run_pytorch_affine_solver``). ANTs path: forwarded
        to ``ants.registration`` (PyTorch-only keys are dropped first).

    setting : {'default', 'intermodality_slab'}, default 'default'
        ``'intermodality_slab'``: a thin anisotropic slab (e.g. neuromelanin) to a whole-brain image of another modality, rigid only
        (``dof='rigid'``, ``mode`` auto / pytorch). Translation-only stage first, then 32 rigid starts (random rotations up to +-30
        degrees composed on that translation), the winner chosen by the Mattes MI of the warped moving image on the fixed image's NATIVE
        grid; blank warps are rejected (``syntx.slab_capture``, docs/AFFINE_GUIDE.md). About 30 times slower than the default.
        ``levels`` / ``iterations`` / ``schedule`` are not supported with it. Any other value raises ``ValueError``.

    Returns
    -------
    dict
        ``'fwdtransforms'`` : [path to the ``.mat``] mapping fixed-space points to moving space
            (use with ``ants.apply_transforms(fixed, moving, ...)``).
        ``'invtransforms'``, ``'whichtoinvert_inv'`` : the same file with ``[True]``, for the
            inverse direction.
        ``'warpedmovout'`` : ``moving`` resampled onto ``fixed``.
        ``'time'`` : wall time (s).
        ``'solver'`` : which engine produced the result: ``'pytorch'``, ``'ants'`` or ``'com_only'``.
        Also, depending on the mode: ``'warpedfixout'`` (ANTs and ``'com_only'`` paths);
        ``'runtime_seconds'``, ``'init_candidate'`` (winning start), ``'init_score'``,
        ``'final_loss'``, ``'candidates_scored'``, ``'status'`` (PyTorch solver);
        ``'winner'``, ``'candidates'`` (tournament).
    """
    _fixed_target = None
    if getattr(fixed, '_is_syntx_fixed_target', False):
        _fixed_target = fixed
        fixed = _fixed_target.image
    require_finite_images(fixed=fixed, moving=moving)
    setting = check_setting(setting)
    for _k in ('valid_margin_slices', 'translation_scan_steps'):
        if _k in kwargs:
            _check_nonneg_int(_k, kwargs[_k])
    if mode not in ROBUST_AFFINE_MODES:
        hint = " (the faster schedule is preset='fast')" if mode == 'fast' else ""
        raise ValueError(f"robust_affine: unknown mode {mode!r}{hint}; expected one of "
                         f"{sorted(ROBUST_AFFINE_MODES)}")
    if 'backend' in kwargs:
        raise TypeError("robust_affine() has no 'backend' parameter (the solver is PyTorch; "
                        "choose the algorithm with mode=)")
    t0 = time.time()
    dim = fixed.dimension
    temp_dirs = []
    _preuploaded_input_zyx = kwargs.pop('_preuploaded_input_zyx', None)

    fixed_native = fixed
    moving_native = moving

    from .landmarks.preprocess import is_ct_image
    is_large_submm_ct = (
        dim == 3
        and (min(fixed.spacing[:3]) < 1.0 or min(moving.spacing[:3]) < 1.0)
        and (is_ct_image(fixed) or is_ct_image(moving))
    )
    if is_large_submm_ct:
        fixed = _cap_anisotropic_working_image(fixed, 1.0)
        moving = _cap_anisotropic_working_image(moving, 1.0)
        _preuploaded_input_zyx = None
        _fixed_target = None

    def _finalize_result(res: dict) -> dict:
        from .transforms import TransformChain
        if 'fwd_chain' not in res and res.get('fwdtransforms'):
            res['fwd_chain'] = TransformChain.from_paths(res['fwdtransforms'])
        if 'inv_chain' not in res and res.get('invtransforms'):
            res['inv_chain'] = TransformChain.from_paths(res['invtransforms'], res.get('whichtoinvert_inv', [True]))
        if not return_warped:
            res['warpedmovout'] = None
            res['warpedfixout'] = fixed_native
        elif is_large_submm_ct and (fixed is not fixed_native or moving is not moving_native):
            from .transforms import apply_transforms as _apply_transforms
            _tx_apply = res['fwdtransforms'] if res.get('fwdtransforms') else res['fwd_chain']
            warped_mov = _apply_transforms(
                fixed=fixed_native,
                moving=moving_native,
                transformlist=_tx_apply,
                interpolator='linear'
            )
            res['warpedmovout'] = warped_mov
            res['warpedfixout'] = fixed_native
        elif 'warpedfixout' not in res:
            res['warpedfixout'] = fixed_native
        return res

    if iterations is None:
        iterations = reg_iterations
    if iterations is None and 'reg_iterations' in kwargs:
        iterations = kwargs.pop('reg_iterations')
    elif 'reg_iterations' in kwargs:
        kwargs.pop('reg_iterations')

    if seed is None:
        seed = 42
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # Seed the ants.registration call in mode='ants' (passed as --random-seed). Do not enable
    # ants.config deterministic mode: ANTsPy then rejects every non-"Repro" transform type,
    # including the 'Affine' call below. The robust_affine wrapper restores the caller's seed.
    ants.config._random_seed = seed

    # 0a. setting='intermodality_slab': translation-first multi-start capture ranked by native-resolution MI (syntx.slab_capture)
    if setting == 'intermodality_slab':
        if tournament or mode not in ('auto', 'pytorch', 'gpu', 'pytorch_gpu'):
            raise ValueError(f"robust_affine(setting='intermodality_slab') runs on the PyTorch solver: mode must be 'auto' or 'pytorch', got {mode!r}")
        if levels is not None or iterations is not None or 'schedule' in kwargs:
            raise ValueError("robust_affine(setting='intermodality_slab') does not take levels / iterations / schedule")
        try:
            return _finalize_result(run_slab_capture(fixed, moving, initial_tx_path=initial_transform, device=device, verbose=verbose, seed=seed,
                                    dof=dof, **kwargs))
        except (RobustAffineSolverError, ValueError):
            raise
        except Exception as e:
            raise RobustAffineSolverError(f"robust_affine(setting='intermodality_slab'): failed with {type(e).__name__}: {e}. "
                                          f"There is no automatic fallback.") from e

    # 0. Mode: 'tournament' (General-purpose multi-modal / multi-candidate affine)
    if tournament or mode in ['tournament', 'auto_tournament']:
        return _finalize_result(_run_tournament_affine(
            fixed, moving,
            initial_transform=initial_transform,
            device=device,
            verbose=verbose,
            seed=seed,
            enable_landmarks=enable_landmarks,
            enable_pca_candidates=enable_pca_candidates,
            lambda_shear=lambda_shear,
            lambda_scale=lambda_scale,
            cluster_threshold=cluster_threshold,
            dof=dof,
            levels=levels,
            iterations=iterations,
            return_warped=return_warped,
            **kwargs
        ))

    # 1. Mode: 'com_only'
    if mode in ['com_only', 'translation_only']:
        from .transforms import TransformChain, TransformElement, apply_transforms as _apply_transforms
        com_f = _fixed_target.affine_support['com_f'] if _fixed_target is not None else compute_center_of_mass(fixed, weighted=True)
        com_m = compute_center_of_mass(moving, weighted=True)
        t_com = com_m - com_f
        eye_d = np.eye(dim, dtype=np.float64)
        if write_transforms:
            tx_path, temp_dir = create_translation_transform(fixed, moving, t_com)
            fwd_tx_c = [tx_path]
            fwd_ch_c = TransformChain.from_paths([tx_path])
            inv_ch_c = TransformChain.from_paths([tx_path], [True])
        else:
            fwd_tx_c = []
            fwd_ch_c = TransformChain([TransformElement.from_affine(eye_d, t_com, invert=False, kind='rigid')])
            inv_ch_c = TransformChain([TransformElement.from_affine(eye_d, t_com, invert=True, kind='rigid')])
        if return_warped:
            warped_mov = _apply_transforms(
                fixed=fixed_native,
                moving=moving_native,
                transformlist=fwd_tx_c if write_transforms else fwd_ch_c,
            )
        else:
            warped_mov = None
        return {
            'fwdtransforms': fwd_tx_c,
            'invtransforms': fwd_tx_c,
            'whichtoinvert_inv': [True],
            'fwd_chain': fwd_ch_c,
            'inv_chain': inv_ch_c,
            'warpedmovout': warped_mov,
            'warpedfixout': fixed_native,
            'time': time.time() - t0,
            'solver': 'com_only',
        }

    # 2. Mode: 'pytorch' (also the engine behind 'auto'; failures raise RobustAffineSolverError)
    if mode in ['pytorch', 'gpu', 'pytorch_gpu', 'auto']:
        preset = kwargs.get('preset', 'default')
        if 'schedule' not in kwargs:
            if levels is not None:
                kwargs['schedule'] = _build_schedule_from_levels(levels, iterations=iterations, dof=dof, preset=preset)
            elif dof == 'rigid':
                base_schedule = _default_affine_schedule(dim, preset, dof='rigid')
                kwargs['schedule'] = [dict(s_, dof='rigid') for s_ in base_schedule]
                if iterations is not None:
                    iters_list = [iterations] * len(kwargs['schedule']) if isinstance(iterations, (int, np.integer)) else list(iterations)
                    for s_, it in zip(kwargs['schedule'], iters_list):
                        s_['iters'] = int(it)
            elif iterations is not None:
                base_schedule = _default_affine_schedule(dim, preset, dof=dof)
                iters_list = [iterations] * len(base_schedule) if isinstance(iterations, (int, np.integer)) else list(iterations)
                stages_used = base_schedule[-len(iters_list):] if 0 < len(iters_list) < len(base_schedule) else base_schedule
                kwargs['schedule'] = [dict(s_, iters=int(it)) for s_, it in zip(stages_used, iters_list)]
        elif dof not in ('rigid', 'affine'):
            raise ValueError(f"dof must be 'rigid' or 'affine', got {dof!r}.")
        try:
            return _finalize_result(_run_pytorch_affine_solver(fixed, moving, initial_tx_path=initial_transform, device=device, verbose=verbose,
                                              multi_start=multi_start, n_starts=n_starts, cone_angles_deg=cone_angles_deg,
                                              seed=seed, enable_landmarks=enable_landmarks, lambda_shear=lambda_shear,
                                              lambda_scale=lambda_scale, cluster_threshold=cluster_threshold,
                                              wide_angles=wide_angles, levels=levels, iterations=iterations, dof=dof,
                                              return_warped=return_warped, write_transforms=write_transforms,
                                              _preuploaded_input_zyx=_preuploaded_input_zyx,
                                              _fixed_target=_fixed_target, **kwargs))
        except Exception as e:
            # No silent fallback: a solver failure is the caller's information, whatever the mode.
            # The ANTs path is reachable only by asking for it (mode='ants' / 'ants_fast').
            raise RobustAffineSolverError(
                f"robust_affine(mode={mode!r}): the PyTorch solver failed with {type(e).__name__}: {e}. "
                f"There is no automatic fallback; use mode='ants' to run the ANTs C++ path explicitly."
            ) from e

    # 3. Mode: 'ants_fast' / 'ants' (explicit request only)
    try:
        if multi_start:
            if verbose:
                print(f"[robust_affine] Creating low-res {dim}D volumes for multi-start evaluation...", flush=True)
            # linear (central cap_ants_image, 2-D and 3-D); ants.resample_image defaults to NEAREST-NEIGHBOUR
            fi_low = cap_ants_image(fixed, low_res_spacing)
            mi_low = cap_ants_image(moving, low_res_spacing)

            candidates = []

            if initial_transform is not None and os.path.exists(initial_transform):
                candidates.append(('Provided_Initial_Transform', initial_transform, None))

            # Automated Landmark Candidate for ANTs fallback
            if enable_landmarks and dim == 3:
                com_f_init = compute_center_of_mass(fixed, weighted=True)
                lm_cand = _extract_landmark_candidate(fixed, moving, com_f_init, low_res_spacing=low_res_spacing)
                if lm_cand is not None:
                    _, A_lm, t_lm = lm_cand
                    tx_lm = create_ants_affine(A_lm, t_lm, dim=3, fixed_params=com_f_init)
                    lm_dir = tempfile.mkdtemp(prefix="robust_aff_lm_")
                    lm_path = os.path.join(lm_dir, "landmark_affine.mat")
                    temp_dirs.append(lm_dir)
                    ants.write_transform(tx_lm, lm_path)
                    candidates.append(('Landmarks_RANSAC', lm_path, lm_dir))

            # 1. Intensity-Weighted Center of Mass (CoM)
            com_f_w = compute_center_of_mass(fixed, weighted=True)
            com_m_w = compute_center_of_mass(moving, weighted=True)
            t_w = com_m_w - com_f_w
            tx_w_path, dir_w = create_translation_transform(fixed, moving, t_w)
            temp_dirs.append(dir_w)
            candidates.append(('Weighted_CoM', tx_w_path, dir_w))

            # 2. Geometric Center of Mass (Unweighted non-zero foreground)
            com_f_g = compute_center_of_mass(fixed, weighted=False)
            com_m_g = compute_center_of_mass(moving, weighted=False)
            t_g = com_m_g - com_f_g
            tx_g_path, dir_g = create_translation_transform(fixed, moving, t_g)
            temp_dirs.append(dir_g)
            candidates.append(('Geometric_CoM', tx_g_path, dir_g))

            # 3. Rotational search around CoM center
            if num_rotations > 0 and dim == 3:
                cone_angles = [-12.0, -8.0, -4.0, 4.0, 8.0, 12.0][:num_rotations]
                for r_idx, deg in enumerate(cone_angles):
                    rad = np.radians(deg)
                    for axis_idx, axis in enumerate(['pitch', 'roll', 'yaw']):
                        rx = rad if axis == 'pitch' else 0.0
                        ry = rad if axis == 'roll' else 0.0
                        rz = rad if axis == 'yaw' else 0.0
                        Rx = np.array([[1, 0, 0], [0, np.cos(rx), -np.sin(rx)], [0, np.sin(rx), np.cos(rx)]])
                        Ry = np.array([[np.cos(ry), 0, np.sin(ry)], [0, 1, 0], [-np.sin(ry), 0, np.cos(ry)]])
                        Rz = np.array([[np.cos(rz), -np.sin(rz), 0], [np.sin(rz), np.cos(rz), 0], [0, 0, 1]])
                        R = Rz @ Ry @ Rx

                        # x -> R (x - C) + t_w + C about the fixed CoM C: maps C to C + t_w, as the CoM candidate
                        C = com_f_w
                        tx_r = create_ants_affine(R, t_w, dim=3, fixed_params=C)

                        r_dir = tempfile.mkdtemp(prefix=f"robust_aff_rot_{r_idx}_{axis}_")
                        r_path = os.path.join(r_dir, "rot_translation.mat")
                        temp_dirs.append(r_dir)
                        ants.write_transform(tx_r, r_path)
                        candidates.append((f'Rotation_{axis}_{deg:+.0f}deg', r_path, r_dir))
            elif num_rotations > 0 and dim == 2:
                cone_angles = [-12.0, -8.0, -4.0, 4.0, 8.0, 12.0][:num_rotations]
                for r_idx, deg in enumerate(cone_angles):
                    rad = np.radians(deg)
                    R2 = np.array([[np.cos(rad), -np.sin(rad)], [np.sin(rad), np.cos(rad)]])
                    C = com_f_w
                    tx_r = create_ants_affine(R2, t_w, dim=2, fixed_params=C)

                    r_dir = tempfile.mkdtemp(prefix=f"robust_aff_rot_2d_{r_idx}_")
                    r_path = os.path.join(r_dir, "rot_translation.mat")
                    temp_dirs.append(r_dir)
                    ants.write_transform(tx_r, r_path)
                    candidates.append((f'Rotation_{deg:+.0f}deg', r_path, r_dir))

            best_candidate_name = candidates[0][0]
            best_tx_path = candidates[0][1]
            fg_low = _scoring_foreground(fi_low)
            # one [0, 1] scale per image (fixed: within its scoring foreground), the histogram range of the score
            from .sampling import normalize_robust
            fi_low = normalize_robust(fi_low, mask=fg_low)
            mi_low = normalize_robust(mi_low)
            best_score = _eval_low_res_mi(fi_low, mi_low, best_tx_path, fg_low)
            if verbose:
                print(f"  Candidate '{best_candidate_name}': Low-Res MI = {best_score:.4f}", flush=True)

            for name, path, _ in candidates[1:]:
                score = _eval_low_res_mi(fi_low, mi_low, path, fg_low)
                if verbose:
                    print(f"  Candidate '{name}': Low-Res MI = {score:.4f}", flush=True)
                if score < best_score - 0.002:
                    best_score = score
                    best_candidate_name = name
                    best_tx_path = path

            if verbose:
                print(f"[robust_affine] Selected winning candidate '{best_candidate_name}' (MI = {best_score:.4f})", flush=True)
            initial_tx_to_use = best_tx_path
        else:
            initial_tx_to_use = initial_transform

        if verbose:
            print(f"[robust_affine mode='{mode}'] Starting ANTs Affine registration...", flush=True)

        # solver-only options must not reach ants.registration (they would raise there)
        reg_kwargs = {k: v for k, v in kwargs.items() if k not in _PYTORCH_SOLVER_ONLY_KWARGS}
        if levels is not None and 'aff_shrink_factors' not in reg_kwargs:
            reg_kwargs['aff_shrink_factors'] = tuple(levels) if not isinstance(levels, (int, np.integer)) else (int(levels),)
        if iterations is not None and 'aff_iterations' not in reg_kwargs:
            reg_kwargs['aff_iterations'] = tuple(iterations) if not isinstance(iterations, (int, np.integer)) else (int(iterations),)
        if 'aff_random_sampling_rate' not in reg_kwargs:
            reg_kwargs['aff_random_sampling_rate'] = 0.25

        reg_a = ants.registration(
            fixed=fixed, moving=moving, type_of_transform='Affine',
            initial_transform=initial_tx_to_use,
            verbose=verbose,
            **reg_kwargs
        )

        fwdtransforms = reg_a['fwdtransforms']
        invtransforms = reg_a['invtransforms']
        warpedmovout = reg_a['warpedmovout']
        warpedfixout = reg_a.get('warpedfixout', fixed)

        return _finalize_result({
            'fwdtransforms': fwdtransforms,
            'invtransforms': invtransforms,
            'whichtoinvert_inv': [True],
            'warpedmovout': warpedmovout,
            'warpedfixout': warpedfixout,
            'time': time.time() - t0,
            'solver': 'ants',
        })
    finally:
        # Clean up temporary candidate directories that are not returned in output
        for d in temp_dirs:
            try:
                import shutil
                if os.path.exists(d):
                    shutil.rmtree(d, ignore_errors=True)
            except Exception:
                pass
        _gpu_alloc = 0
        if torch.cuda.is_available():
            _gpu_alloc = torch.cuda.memory_allocated() if hasattr(torch.cuda, 'memory_allocated') else 0
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            try:
                _gpu_alloc = torch.mps.current_allocated_memory() if hasattr(torch.mps, 'current_allocated_memory') else 0
                torch.mps.empty_cache()
            except Exception:
                pass
        if temp_dirs or _gpu_alloc > 64 * 1024 * 1024:
            import gc
            gc.collect()


@functools.wraps(_robust_affine_impl)
def robust_affine(*args, **kwargs) -> dict:
    # The ANTsPy random seed is process-global; scope robust_affine's seed to this call so it
    # does not leak into the caller's later ants.registration calls.
    prev_seed = ants.config._random_seed
    try:
        return _robust_affine_impl(*args, **kwargs)
    finally:
        ants.config._random_seed = prev_seed


def robust_cross_modal_rigid(
    fixed: ants.ANTsImage,
    moving: ants.ANTsImage,
    moving_mask: ants.ANTsImage = None,
    fixed_mask: ants.ANTsImage = None,
    seed: int = None,
    device: str = 'auto',
    aff_sampling: int = 64,
    aff_random_sampling_rate: float = 0.35,
    aff_iterations: tuple = (100, 50),
    aff_shrink_factors: tuple = (4, 2),
    aff_smoothing_sigmas: tuple = (2, 1),
    stage1_mode: str = 'auto',
    return_warped: bool = True,
    verbose: bool = False,
) -> dict:
    """Robust, bitwise-deterministic two-stage PyTorch rigid registration for cross-modal pairs
    (e.g. T1-to-PET, T1-to-CT, T1-slab-to-NM).

    Stage 1 (coarse): ``robust_affine(..., dof='rigid')`` (or ``mode='com_only'`` when
    ``stage1_mode='com_only'``) -- multi-start center-of-mass + cone rotational perturbation
    search at coarse resolution on foreground-restricted images (``moving`` restricted via
    ``moving_mask`` or Otsu; ``fixed`` restricted via ``fixed_mask`` or largest-component Otsu),
    preventing variable neck/shoulder/table/halo coverage from biasing CoM/rotation capture.
    Stage 2 (fine): single-start native PyTorch multi-resolution rigid Mattes Mutual Information
    refinement (zero-atomic ``RegisterParzenMattesMIFunction``: coarse full-grid Adam capture +
    fine strided full-grid strong-Wolfe L-BFGS polish), initialized from Stage 1 and evaluated on
    the RAW (unmasked) ``fixed``/``moving`` pair so cortical/ventricular boundary contrast locks
    rotation and translation into place without multi-threaded ITK C++ histogram reduction races.

    Parameters
    ----------
    fixed : ants.ANTsImage
        Fixed/target image (e.g. static PET, or any cross-modal reference).
    moving : ants.ANTsImage
        Moving image to register onto ``fixed`` (e.g. native T1).
    moving_mask : ants.ANTsImage, optional
        Binary foreground/parenchyma mask in ``moving``'s native space, used only to
        restrict Stage 1's coarse search. If None, an Otsu foreground mask is used as a
        fallback.
    fixed_mask : ants.ANTsImage, optional
        Binary foreground/parenchyma mask in ``fixed``'s native space, used only to
        restrict Stage 1's coarse search -- the real-brain-mask analogue of
        ``moving_mask``. A real brain mask (e.g. from a modality-matched brain-extraction
        model or a registration-based template fallback) is a strictly better Stage-1
        restriction than the Otsu-foreground fallback below: Otsu only separates
        signal from background, which for tracers with meaningful extracranial uptake
        (e.g. skull/scalp/vasculature activity in some PET tracers) still leaves non-brain
        mass in the coarse CoM/rotation estimate. If None, an Otsu + largest-connected-
        component foreground mask is used as a fallback (unchanged default behavior).
    seed : int, optional
        Random seed forwarded to Stage 1 for deterministic optimization.
    device : str, default='auto'
        Execution device ('auto', 'cpu', 'mps', 'cuda').
    aff_sampling : int, default=64
        Mattes MI histogram bin count for Stage 2.
    aff_random_sampling_rate : float, default=0.35
        Fraction of domain voxels sampled for Stage 2's metric.
    aff_iterations, aff_shrink_factors, aff_smoothing_sigmas : tuple
        Stage 2's multi-resolution schedule (outer-to-inner). Defaults to two levels
        (4x/2x shrink) rather than a third full-resolution level -- PET's low information
        content means a full-resolution level adds wall time without improving alignment.
    verbose : bool, default=False

    Returns
    -------
    dict
        - 'fwdtransforms': list of paths (moving -> fixed)
        - 'invtransforms': list of paths (fixed -> moving)
        - 'warpedmovout': raw moving image warped onto fixed's grid
        - 'time': total wall-clock seconds
        - 'determinant': determinant of the 3x3 rotation matrix (verified ~1.0 -- raises
          if not, since a non-rigid determinant means a genuine bug upstream, not a
          quality issue to silently tolerate)
    """
    t0 = time.time()

    eff_seed = 42 if seed is None else int(seed)
    if stage1_mode == 'com_only':
        if verbose:
            print("[robust_cross_modal_rigid] Stage 1: CoM translation initialization...")
        reg_coarse = robust_affine(
            fixed=fixed, moving=moving, mode='com_only', dof='rigid', seed=eff_seed,
            device=device, verbose=verbose, return_warped=False,
        )
    else:
        if moving_mask is not None:
            mask_binary = ants.threshold_image(moving_mask, 0.5, 1.5)
            moving_fgd = moving * mask_binary
        else:
            # intensity-mask: moving foreground fallback for coarse init when no mask given
            moving_fgd = moving * ants.threshold_image(moving, "Otsu", 1)

        if fixed_mask is not None:
            fixed_fgd = fixed * ants.threshold_image(fixed_mask, 0.5, 1.5)
        else:
            # intensity-mask: fixed largest-component Otsu fallback for coarse init when no mask given
            fixed_fgd_mask = ants.threshold_image(fixed, "Otsu", 1).iMath("GetLargestComponent")
            fixed_fgd = fixed * fixed_fgd_mask

        if verbose:
            print("[robust_cross_modal_rigid] Stage 1: coarse robust initial alignment...")
        reg_coarse = robust_affine(
            fixed=fixed_fgd, moving=moving_fgd, mode=stage1_mode, dof='rigid', seed=eff_seed,
            device=device, verbose=verbose, return_warped=False,
        )
    initial_tx = reg_coarse['fwdtransforms'][0]

    if verbose:
        print("[robust_cross_modal_rigid] Stage 2: deterministic PyTorch Mattes MI rigid refinement...")
    # Preserve >= 8 voxels per axis and >= 256 Mattes MI samples at the coarsest shrink level
    # (no-op on clinical >= 64^3 volumes; prevents histogram starvation on small ROIs).
    max_shrink = max(1, min(int(d) for d in fixed.shape) // 8)
    raw_shrinks = tuple(aff_shrink_factors) if hasattr(aff_shrink_factors, '__iter__') else (int(aff_shrink_factors),)
    if hasattr(aff_iterations, '__iter__'):
        raw_iters = tuple(aff_iterations)
    else:
        raw_iters = (int(aff_iterations),) * len(raw_shrinks)
    if len(raw_iters) < len(raw_shrinks):
        raw_iters = raw_iters + (raw_iters[-1],) * (len(raw_shrinks) - len(raw_iters))
    else:
        raw_iters = raw_iters[: len(raw_shrinks)]
    eff_shrinks = tuple(min(max(1, int(sf)), max_shrink) for sf in raw_shrinks)
    coarsest_vox = float(np.prod([max(1, int(d) // max(eff_shrinks)) for d in fixed.shape]))
    eff_sampling_rate = max(float(aff_random_sampling_rate), min(1.0, 256.0 / coarsest_vox))
    fine_sampling = min(eff_sampling_rate, 0.25) if max(int(d) for d in fixed.shape) >= 256 else eff_sampling_rate

    stage2_schedule = []
    n_stg = len(eff_shrinks)
    for idx_s, (lvl, it_s) in enumerate(zip(eff_shrinks, raw_iters, strict=True)):
        is_last = idx_s == (n_stg - 1)
        if is_last:
            stage2_schedule.append(
                dict(
                    level=int(lvl),
                    iters=min(max(10, int(it_s)), 35),
                    dof='rigid',
                    step=(0.08 * float(lvl), 0.08 * float(lvl), 0.0, 0.0),
                    optimizer='lbfgs',
                    select=False,
                    full_grid=True,
                    sampling=float(fine_sampling),
                )
            )
        else:
            stage2_schedule.append(
                dict(
                    level=int(lvl),
                    iters=min(max(15, int(it_s)), 60),
                    dof='rigid',
                    step=(0.20 * float(lvl), 0.12 * float(lvl), 0.0, 0.0),
                    eta_frac=0.05,
                    select=False,
                    full_grid=True,
                    sampling=1.0 if int(lvl) >= 4 else float(eff_sampling_rate),
                )
            )

    reg_fine = robust_affine(
        fixed=fixed,
        moving=moving,
        initial_transform=initial_tx,
        mode='pytorch',
        dof='rigid',
        multi_start=False,
        schedule=stage2_schedule,
        num_bins=int(aff_sampling),
        valid_margin_slices=0 if stage1_mode == 'com_only' else 1,
        seed=eff_seed,
        device=device,
        verbose=verbose,
        return_warped=return_warped,
    )
    fwd = reg_fine['fwdtransforms']
    inv = reg_fine.get('invtransforms', fwd)

    dim = int(fixed.dimension)
    tx_check = ants.read_transform(fwd[0])
    rot_matrix = np.array(tx_check.parameters)[: dim * dim].reshape(dim, dim)
    rot_det = float(np.linalg.det(rot_matrix))
    if abs(rot_det - 1.0) > 0.01:
        raise RuntimeError(
            f"robust_cross_modal_rigid: requested rigid transform but returned transform "
            f"has determinant {rot_det:.4f}, not ~1.0 -- not a genuine rigid transform."
        )

    return {
        'fwdtransforms': fwd,
        'invtransforms': inv,
        'whichtoinvert_inv': reg_fine.get('whichtoinvert_inv', [True]),
        'fwd_chain': reg_fine.get('fwd_chain'),
        'inv_chain': reg_fine.get('inv_chain'),
        'warpedmovout': reg_fine.get('warpedmovout', None),
        'time': time.time() - t0,
        'determinant': rot_det,
        'solver': 'pytorch',
    }
