"""
syntx.template — Optimal Template Construction Ported from ANTsPy
=================================================================

Direct port of ``ants.build_template`` with quantitative shape residual tracking:
- Computes Euclidean (RMS L2), membrane, and bending energy of the mean deformable warp field.
- Iteration 0 shape residual quantifies the initial deformable maps to the initial template.
- Supports weighted averages, useNoRigid affine averaging, and sharpen-blending.
"""

from __future__ import annotations

import os
import shutil
import tempfile
import time
from typing import List, Optional, Sequence, Union, Dict, Any

import numpy as np
import ants

__all__ = ["build_template"]


def _initial_template(image_list: List[ants.ANTsImage], weights: Sequence[float]) -> ants.ANTsImage:
    """Compute weighted initial template from image list."""
    from .transforms import resample_image_to_target as _resample_image_to_target
    initial_template = image_list[0] * 0
    for i in range(len(image_list)):
        temp = image_list[i] * float(weights[i])
        temp = _resample_image_to_target(temp, initial_template)
        initial_template = initial_template + temp
    return initial_template


def _scale_warp(warp_img: ants.ANTsImage, scale: float) -> ants.ANTsImage:
    """Scale displacement field components by a scalar."""
    return warp_img * float(scale)


def _normalize_weights(weights: Optional[Sequence[float]], n: int) -> np.ndarray:
    """Normalise scalar weights to a list summing to 1.0."""
    if weights is None:
        return np.ones(n, dtype=np.float64) / n
    w = np.asarray(weights, dtype=np.float64)
    if len(w) != n:
        raise ValueError(f"len(weights)={len(w)} must equal len(image_list)={n}")
    if np.any(w < 0):
        raise ValueError("All weights must be non-negative.")
    s = w.sum()
    if s <= 0:
        raise ValueError("Weights must have a positive sum.")
    return w / s


def _compute_shape_residual(mean_warp_img: ants.ANTsImage) -> Dict[str, float]:
    """
    Compute shape residual metrics of the mean warp field ψ̄:
    - l2_norm: RMS displacement magnitude (Euclidean, mm)
    - membrane_energy: Mean Frobenius norm of Jacobian (1st-order spatial derivative)
    - bending_energy: Mean Frobenius norm of Hessian (2nd-order spatial derivative)
    """
    arr = mean_warp_img.numpy().astype(np.float64)  # (*spatial, dim)
    spacing = mean_warp_img.spacing

    dim = arr.shape[-1]
    sp_axes = tuple(float(s) for s in spacing)

    # 1. Euclidean L2 norm (RMS displacement magnitude)
    mag_sq = np.sum(arr ** 2, axis=-1)
    l2_norm = float(np.sqrt(np.mean(mag_sq)))

    # 2. Membrane energy: mean Σ_{k,j} (∂ψ_k/∂x_j)²
    membrane = 0.0
    for k in range(dim):
        component = arr[..., k]
        for j in range(dim):
            grad = np.gradient(component, sp_axes[j], axis=j)
            membrane += float(np.mean(grad ** 2))

    # 3. Bending energy: mean Σ_{k,j,i} (∂²ψ_k/∂x_j∂x_i)²
    bending = 0.0
    for k in range(dim):
        component = arr[..., k]
        for j in range(dim):
            grad_j = np.gradient(component, sp_axes[j], axis=j)
            for i_ in range(dim):
                grad_ji = np.gradient(grad_j, sp_axes[i_], axis=i_)
                bending += float(np.mean(grad_ji ** 2))

    return {
        'l2_norm': l2_norm,
        'membrane_energy': membrane,
        'bending_energy': bending,
    }


def _template_change(old: ants.ANTsImage, new: ants.ANTsImage) -> float:
    """Mean absolute voxel-intensity change between two template images."""
    return float(np.mean(np.abs(old.numpy().astype(np.float64) -
                                 new.numpy().astype(np.float64))))


def _correlation(a: ants.ANTsImage, b: ants.ANTsImage) -> float:
    """Pearson correlation between two images' voxel intensities -- the cheap per-image
    registration-quality signal the greedy path's adaptive affine caching checks each
    iteration against (see ``affine_drop_tolerance``). Thin wrapper over the canonical
    ``syntx.image_compare.correlation`` (added after this was found duplicated 6+ times
    across the ecosystem) -- kept as a local name since it's called throughout this
    module's iteration loop."""
    from .image_compare import correlation as _canonical_correlation
    return _canonical_correlation(a, b)


def _correlation_tensors(a_zyx, b_zyx) -> float:
    """Device-native Pearson correlation between two matching ``(1, 1, *spatial_zyx)`` tensors."""
    import torch

    with torch.no_grad():
        af = a_zyx.reshape(-1).to(torch.float32)
        bf = b_zyx.reshape(-1).to(torch.float32)
        ac = af - af.mean()
        bc = bf - bf.mean()
        denom = torch.sqrt(ac.square().sum() * bc.square().sum())
        val = torch.where(denom > 1e-12, (ac * bc).sum() / denom.clamp(min=1e-12), torch.zeros_like(denom))
        return float(val.item())


def _transport_warm_warps_to_next_template(
    prev_disp_list: Sequence[Optional[Any]],
    step_disp_zyx: Any,
    xavg: ants.ANTsImage,
) -> List[Optional[Any]]:
    """Transport pure nonlinear physical displacements ``u_k`` from ``xavg_pre`` onto the updated template:
    ``u_k^{(warm)}(x) = step(x) + u_k(x + step(x))``, returned as normalized ``[-1, 1]`` tensors."""
    import torch
    from .core.grid import sample_field_cf
    from .spatial import (
        get_physical_grid_torch,
        get_physical_to_normalized_affine,
        physical_disp_to_normalized_fast,
        physical_to_normalized_disp,
        reverse_metadata,
    )

    dev = step_disp_zyx.device
    spatial_zyx = tuple(int(s) for s in step_disp_zyx.shape[1:-1])
    sp_rev, org_rev, dir_rev = reverse_metadata(xavg.spacing, xavg.origin, xavg.direction)
    shape_t = torch.tensor(list(spatial_zyx), device=dev, dtype=torch.float32)
    sp_t = torch.tensor(sp_rev, device=dev, dtype=torch.float32)
    org_t = torch.tensor(org_rev, device=dev, dtype=torch.float32)
    dir_t = torch.tensor(dir_rev, device=dev, dtype=torch.float32)

    with torch.no_grad():
        M_norm_w, b_norm_w = get_physical_to_normalized_affine(shape_t, sp_t, org_t, dir_t)
        X_phys = get_physical_grid_torch(
            spatial_zyx, xavg.spacing, xavg.origin, xavg.direction, device=dev, dtype=torch.float32
        )
        coords_norm = physical_disp_to_normalized_fast(
            X_phys, step_disp_zyx, M_norm_w, b_norm_w
        )
        del X_phys
        out_norm: List[Optional[Any]] = []
        for u_prev in prev_disp_list:
            if u_prev is None:
                out_norm.append(None)
                continue
            u_p = u_prev.to(device=dev, dtype=torch.float32)
            u_samp = sample_field_cf(
                torch.movedim(u_p, -1, 1), coords_norm, mode="bilinear", padding_mode="border"
            )
            u_warm_phys = step_disp_zyx + u_samp
            u_warm_norm = physical_to_normalized_disp(
                u_warm_phys,
                spatial_zyx,
                xavg.spacing,
                xavg.direction,
                device=dev,
                dtype=torch.float32,
            )
            out_norm.append(u_warm_norm)
        del coords_norm
    return out_norm


def build_template(
    initial_template: Optional[ants.ANTsImage] = None,
    image_list: Optional[List[ants.ANTsImage]] = None,
    iterations: int = 3,
    gradient_step: float = 0.2,
    blending_weight: float = 0.75,
    weights: Optional[Sequence[float]] = None,
    useNoRigid: bool = True,
    output_dir: Optional[str] = None,
    type_of_transform: str = "SyN",
    convergence_threshold: float = 0.0,
    affine_every_iteration: bool = False,
    initial_transforms: Optional[Sequence[Any]] = None,
    affine_drop_tolerance: Optional[float] = 0.1,
    backend: str = "pytorch",
    verbose: bool = False,
    digital_diffeomorphism: bool = True,
    digital_diffeomorphism_floor: float = 0.05,
    digital_diffeomorphism_steps: int = 25,
    batch_size: Union[int, str] = "auto",
    write_transforms: bool = True,
    return_warped: bool = True,
    amp: bool = False,
    sync_free: bool = False,
    warm_start_iterations: bool = False,
    continuation_iterations: Optional[Sequence[int]] = None,
    **kwargs
) -> Dict[str, Any]:
    """Build an unbiased group template -- ``syntx.build_template`` (a port of
    ``ants.build_template`` that also reports how much the template still moves).

    Each iteration registers every image to the current template, averages the warped
    images, and moves the average back by ``gradient_step`` x the mean inverse warp and the
    inverse of the average affine (so the template drifts toward the group's centre of
    shape); optionally it is sharpened. Per iteration the mean warp's size and roughness and
    the template's change are recorded::

        out = syntx.build_template(image_list=images, iterations=4)
        out['template'], out['shape_residuals'], out['convergence']

    Parameters
    ----------
    initial_template : ANTsImage, optional
        Starting template. Default: weighted average of ``image_list`` on the first image grid.
    image_list : list of ANTsImage
        The images (required, non-empty).
    iterations : int, default 3
    gradient_step : float in [0, 1], default 0.2
        Fraction of the mean warp applied to the template each iteration.
    blending_weight : float in (0, 1], default 0.75
        template = w * template + (1 - w) * sharpened(template); 1 = no sharpening.
    weights : sequence of float, optional
        Per-image weights (normalised to sum 1; default equal).
    useNoRigid : bool, default True
        Average the affines without their rigid part (``ants.average_affine_transform_no_rigid``,
        falling back to ``ants.average_affine_transform`` if that fails).
    output_dir : str, optional
        Where the per-iteration transforms go (default: a temporary directory).
    type_of_transform : str, default 'SyN'
        Per-image registration type. 'SyN' / 'SyNOnly': symmetric, invertible (``syntx.syn``
        or, with ``backend='ants'``, ``ants.registration``) -- use when the per-image
        transforms themselves need to be invertible later (e.g. warping labels both ways).
        'Greedy' (``backend='pytorch'`` only): one-directional (``syntx.greedy``), a single
        composed field with no affine/warp split and no inverse computed -- cheaper, and the
        right choice when the template only needs each image warped INTO template space to
        accumulate an average (nothing downstream needs to invert that map). Every iteration
        re-aligns from scratch (``syntx.robust_affine``) rather than getting 'SyNOnly'-style
        drift-avoidance continuity from the previous iteration -- passing a prior composed
        field back in as ``initial_transform`` hits a real limitation in
        ``greedy_registration`` itself (it rejects a non-linear initial transform instead of
        treating it as an initial grid, despite its own docstring). ``**kwargs`` are then
        ``syntx.greedy``'s own (e.g. ``reg_iterations``, ``scales``, ``similarity_metric``,
        ``lncc_radius``), not ``syntx.syn``'s.
    convergence_threshold : float, default 0.0
        Stop early when the mean warp's RMS size (mm) falls below this (0 = never).
    affine_every_iteration : bool, default False
        False: after iteration 0, 'SyN' / 'SyNTo' registrations run as 'SyNOnly'
        (deformable only), starting from each image's affine of iteration 0 (passed as
        ``initial_transform``), to avoid affine drift between iterations -- and, for
        ``type_of_transform='Greedy'``, each image's iteration-0 ``initial_transform`` (see
        ``initial_transforms`` below) is likewise reused unchanged for every later iteration
        instead of being recomputed. True: full registration every iteration (for 'Greedy',
        this means every image re-runs ``syntx.robust_affine`` from scratch every iteration,
        since there is no cheaper 'GreedyOnly'-style deformable-only mode).
    initial_transforms : sequence, optional
        One ``initial_transform``-compatible value per image (anything ``syntx.greedy`` or
        ``ants.registration``/``syntx.syn`` accepts for that parameter: ``None``, ``False``,
        ``'identity'``, or a linear transform file/object), used for each image's iteration-0
        registration instead of the usual per-``type_of_transform`` default. The real
        motivation is ``type_of_transform='Greedy'`` against already-roughly-aligned inputs
        (e.g. images already composed into a shared space upstream): a caller can cheaply
        pre-check per image whether ``'identity'`` (skip ``robust_affine`` entirely) gives an
        acceptable registration, falling back to ``None`` (full affine search) only for the
        images that actually need it -- then pass the resulting per-image list here so that
        one-time decision, not just its cost, is what gets reused across iterations (with
        ``affine_every_iteration=False``, the default). Default ``None``: every image uses
        the same ``type_of_transform``-determined default, as before this parameter existed.
    affine_drop_tolerance : float or None, default 0.1
        ``type_of_transform='Greedy'`` only. The cached per-image affine (from
        ``initial_transforms`` or a prior iteration's ``robust_affine`` result) is reused
        unchanged across iterations (see ``affine_every_iteration``) *unless* the
        correlation between that image's warped output and the current template drops by
        more than this much versus the correlation recorded when the affine was last
        (re)computed -- in which case that one image's affine is recomputed from scratch
        (``initial_transform=None``, full ``robust_affine`` search) for this iteration, and
        the new affine + correlation become the new cached baseline. This guards against the
        template moving enough (across iterations, or because of an unusually
        poorly-pre-aligned image) to invalidate a cached affine, while still avoiding routine
        full-affine-search cost for every image on every iteration. Pass ``None`` to disable
        the check entirely (a cached affine is then trusted for the rest of the run, never
        re-verified -- the simpler, static behavior this parameter adds an adaptive
        alternative to). No effect on 'SyN' / 'SyNOnly' (no analogous mechanism yet there).
    backend : {'pytorch', 'ants'}, default 'pytorch'
        'pytorch': ``syntx.syn``; 'ants': ``ants.registration`` (``syn_metric='cc2'`` is
        mapped to 'mattes' there).
    verbose : bool, default False
    digital_diffeomorphism : bool, default True
        Project the scaled template mean-warp update step onto the digital diffeomorphism set.
    **kwargs
        Passed to the registration function.

    Returns
    -------
    dict
        ``'template'``, ``'warped_images'``, ``'fwdtransforms'`` / ``'invtransforms'``,
        ``'convergence'``, ``'shape_residuals'`` (``l2_norm``, ``membrane_energy``,
        ``bending_energy``), ``'n_iterations'``, ``'weights'``, ``'work_dir'``, ``'elapsed_sec'``.
    """
    t0_call = time.time()
    if image_list is None or len(image_list) == 0:
        raise ValueError("image_list must be a non-empty list of ANTsImages.")

    n = len(image_list)
    weights = _normalize_weights(weights, n)

    if not (0.0 < blending_weight <= 1.0):
        raise ValueError(f"blending_weight must be in (0, 1], got {blending_weight}")
    if not (0.0 <= gradient_step <= 1.0):
        raise ValueError(f"gradient_step must be in [0, 1], got {gradient_step}")
    if backend not in ("pytorch", "ants"):
        raise ValueError(f"backend must be 'pytorch' or 'ants', got {backend!r}.")
    if initial_transforms is not None and len(initial_transforms) != n:
        raise ValueError(
            f"len(initial_transforms)={len(initial_transforms)} must equal "
            f"len(image_list)={n}"
        )
    if type_of_transform.lower() == "greedy" and "initial_transform" in kwargs:
        raise TypeError(
            "build_template manages each image's initial_transform itself for "
            "type_of_transform='Greedy' (see the initial_transforms= parameter, plural, for "
            "per-image control) -- passing a single initial_transform via **kwargs would be "
            "silently overwritten every iteration and is rejected here instead."
        )
    if backend == "ants" and kwargs.get("syn_metric") == "cc2":
        # 'cc2' is syntx.registration's native metric name; ants.registration has no such
        # alias and expects 'mattes'/'CC'/etc, so only remap it on the legacy ants path.
        kwargs["syn_metric"] = "mattes"

    work_dir = tempfile.mkdtemp(prefix="syntx_tmpl_") if output_dir is None else output_dir
    os.makedirs(work_dir, exist_ok=True)

    def make_outprefix(it_idx: int, k: int) -> str:
        d = os.path.join(work_dir, f"iter{it_idx:02d}_img{k:04d}")
        os.makedirs(d, exist_ok=True)
        return os.path.join(d, "out")

    if initial_template is None:
        from .transforms import resample_image_to_target as _resample_image_to_target
        initial_template = image_list[0] * 0
        for i in range(len(image_list)):
            temp = image_list[i] * weights[i]
            temp = _resample_image_to_target(temp, initial_template)
            initial_template = initial_template + temp

    xavg = initial_template.clone()

    shape_residuals: List[Dict[str, float]] = []
    convergence: List[float] = []
    last_warped: List[ants.ANTsImage] = [None] * n
    last_fwdtransforms: List[List[str]] = [[] for _ in range(n)]
    last_invtransforms: List[List[str]] = [[] for _ in range(n)]
    last_fwd_chains: List[Any] = [None] * n
    last_inv_chains: List[Any] = [None] * n
    last_wti_inv: List[List[bool]] = [[] for _ in range(n)]
    image_affine: List[Optional[Any]] = [None] * n    # each image's affine of the last full registration
    image_quality: List[Optional[float]] = [None] * n  # correlation recorded when image_affine[k] was last (re)computed
    prev_disp_zyx: List[Optional[Any]] = [None] * n
    warm_warps_norm: List[Optional[Any]] = [None] * n
    cont_iters_default = (20, 15, 8) if int(xavg.dimension) == 3 else (20, 15, 10, 8)
    cont_iters = (
        [int(x) for x in continuation_iterations]
        if continuation_iterations is not None
        else list(cont_iters_default)
    )

    for it in range(iterations):
        if verbose:
            print(f"[build_template] Iteration {it + 1}/{iterations}")
        affinelist = []
        wavg = None
        wavg_zyx = None
        xavgNew = None
        xavg_new_zyx = None
        L = 0

        # In multi-iteration template construction, global affine pre-alignment is established
        # in iteration 0. In subsequent iterations (it >= 1), re-running unconstrained affine
        # on the running template average can introduce spurious rotation/shear drift.
        iter_tot = type_of_transform
        is_greedy = type_of_transform.lower() == "greedy"
        if it > 0 and not affine_every_iteration:
            if type_of_transform.lower() in ("syn", "synto"):
                iter_tot = "SyNOnly"

        if is_greedy and backend == "ants":
            raise ValueError(
                "type_of_transform='Greedy' is implemented by backend='pytorch' only "
                "(syntx.greedy has no backend='ants' equivalent returning a single composed, "
                "non-invertible field)."
            )

        is_final_iter = (it == iterations - 1)
        is_syn_pt = bool(
            not is_greedy
            and backend == "pytorch"
            and type_of_transform.lower() in ("syn", "synto", "synonly")
            and "guided" not in kwargs
            and not kwargs.get("midpoint_only", False)
        )
        use_warm_now = bool(
            warm_start_iterations
            and it > 0
            and not affine_every_iteration
            and any(ww is not None for ww in warm_warps_norm)
        )

        xavg_target = None
        xavg_raw_zyx = None
        use_batched_greedy = False
        use_batched_syn = False
        if is_greedy or is_syn_pt:
            import torch
            from .cohort import FixedTarget, _select_cohort_batch_size, batch_greedy, batch_syn
            from .spatial import export_ants_affine_transform, image_to_tensor

            if is_syn_pt:
                eff_b_syn = _select_cohort_batch_size(
                    batch_size, len(image_list), int(np.prod(xavg.shape)), stage="syn"
                )
                use_batched_syn = bool(xavg.dimension == 3 and len(image_list) > 1 and eff_b_syn > 1)
            if is_greedy or use_batched_syn:
                xavg_target = FixedTarget.from_image(xavg, device=kwargs.get("device", "auto"))
                xavg_raw_zyx = image_to_tensor(xavg, device=xavg_target.device, to_zyx=True).to(torch.float32)
            if is_greedy:
                eff_b_tmpl = _select_cohort_batch_size(
                    batch_size, len(image_list), int(np.prod(xavg.shape)), stage="deformable"
                )
                use_batched_greedy = bool(xavg.dimension == 3 and len(image_list) > 1 and eff_b_tmpl > 1)

        gpu_defer_io = is_greedy or use_batched_syn
        need_subject_disk_files = (not gpu_defer_io) or (output_dir is not None) or (is_final_iter and write_transforms)
        need_subject_warped_imgs = (not gpu_defer_io) or (output_dir is not None) or (is_final_iter and return_warped)

        if is_greedy and use_batched_greedy:
            if it == 0 or affine_every_iteration:
                chosen_inits = list(initial_transforms) if initial_transforms is not None else [None] * len(image_list)
            else:
                chosen_inits = list(image_affine)
            op_list = [make_outprefix(it, k) for k in range(len(image_list))] if need_subject_disk_files else None
            reg_kw_full = dict(kwargs)
            reg_kw_b = dict(kwargs)
            if use_warm_now:
                reg_kw_b.pop("iterations", None)
                reg_kw_b["reg_iterations"] = cont_iters
            batch_res = batch_greedy(
                xavg_target,
                image_list,
                initial_transforms=chosen_inits,
                initial_warps=warm_warps_norm if use_warm_now else None,
                batch_size=batch_size,
                outprefixes=op_list,
                write_transforms=need_subject_disk_files,
                return_warped=need_subject_warped_imgs,
                _return_warped_tensor=True,
                _return_disp_tensor=True,
                amp=amp,
                sync_free=sync_free,
                verbose=verbose,
                **reg_kw_b,
            )
            qualities = [
                _correlation_tensors(w_k["warpedmovout_tensor"], xavg_raw_zyx)
                for w_k in batch_res
            ]
            used_cached_affine = not (it == 0 or affine_every_iteration)
            if used_cached_affine and affine_drop_tolerance is not None:
                redo_ids = [
                    k
                    for k in range(len(image_list))
                    if image_quality[k] is not None and qualities[k] < image_quality[k] - affine_drop_tolerance
                ]
                if redo_ids:
                    redo_ops = [make_outprefix(it, k) for k in redo_ids] if need_subject_disk_files else None
                    redo_res = batch_greedy(
                        xavg_target,
                        [image_list[k] for k in redo_ids],
                        initial_transforms=[None] * len(redo_ids),
                        batch_size=batch_size,
                        outprefixes=redo_ops,
                        write_transforms=need_subject_disk_files,
                        return_warped=need_subject_warped_imgs,
                        _return_warped_tensor=True,
                        _return_disp_tensor=True,
                        amp=amp,
                        sync_free=sync_free,
                        verbose=verbose,
                        **reg_kw_full,
                    )
                    for k, w_new in zip(redo_ids, redo_res):
                        batch_res[k] = w_new
                        qualities[k] = _correlation_tensors(w_new["warpedmovout_tensor"], xavg_raw_zyx)

            for k, w1 in enumerate(batch_res):
                image_affine[k] = w1["affine_transform"] if w1["affine_transform"] is not None else "identity"
                image_quality[k] = qualities[k]
                prev_disp_zyx[k] = w1["disp_tensor_zyx"]
                L = len(w1["fwdtransforms"])
                last_warped[k] = w1["warpedmovout"]
                last_fwdtransforms[k] = w1["fwdtransforms"]
                last_invtransforms[k] = w1["invtransforms"]
                last_fwd_chains[k] = w1.get("fwd_chain")
                last_inv_chains[k] = w1.get("inv_chain")
                last_wti_inv[k] = list(w1.get("whichtoinvert_inv", []))
                wk = float(weights[k])
                with torch.no_grad():
                    if k == 0:
                        wavg_zyx = w1["disp_tensor_zyx"] * wk
                        xavg_new_zyx = w1["warpedmovout_tensor"] * wk
                    else:
                        wavg_zyx.add_(w1["disp_tensor_zyx"], alpha=wk)
                        xavg_new_zyx.add_(w1["warpedmovout_tensor"], alpha=wk)
            del batch_res
        elif use_batched_syn:
            if it == 0 or affine_every_iteration:
                chosen_inits = list(initial_transforms) if initial_transforms is not None else [None] * len(image_list)
            else:
                chosen_inits = [image_affine[k] if image_affine[k] is not None else "identity" for k in range(len(image_list))]
            op_list = [make_outprefix(it, k) for k in range(len(image_list))] if need_subject_disk_files else None
            reg_kw_syn = dict(kwargs)
            if use_warm_now:
                reg_kw_syn.pop("iterations", None)
                reg_kw_syn["reg_iterations"] = cont_iters
            syn_tot_call = "SyN" if (iter_tot == "SyNOnly" and any(ci != "identity" for ci in chosen_inits)) else iter_tot
            batch_res = batch_syn(
                xavg_target,
                image_list,
                type_of_transform=syn_tot_call,
                initial_transforms=chosen_inits,
                initial_warps=warm_warps_norm if use_warm_now else None,
                batch_size=batch_size,
                outprefixes=op_list,
                write_transforms=need_subject_disk_files,
                return_warped=need_subject_warped_imgs,
                _return_warped_tensor=True,
                _return_disp_tensor=True,
                sync_free=sync_free,
                verbose=verbose,
                **reg_kw_syn,
            )
            for k, w1 in enumerate(batch_res):
                prev_disp_zyx[k] = w1["disp_tensor_zyx"]
                if need_subject_disk_files:
                    L = len(w1["fwdtransforms"])
                    aff_path_k = w1["fwdtransforms"][L - 1]
                else:
                    aff_chain_k = w1["affine_transform"]
                    aff_path_k = f"{make_outprefix(it, k)}0GenericAffine.mat"
                    if aff_chain_k is not None and len(aff_chain_k) > 0 and aff_chain_k[0].matrix is not None:
                        export_ants_affine_transform(
                            aff_chain_k[0].matrix, aff_chain_k[0].offset, dim=int(xavg.dimension), filename=aff_path_k
                        )
                    elif isinstance(image_affine[k], str) and os.path.exists(image_affine[k]):
                        aff_path_k = image_affine[k]
                    else:
                        export_ants_affine_transform(
                            np.eye(int(xavg.dimension), dtype=np.float32),
                            np.zeros(int(xavg.dimension), dtype=np.float32),
                            dim=int(xavg.dimension),
                            filename=aff_path_k,
                        )
                    L = 2
                if iter_tot != "SyNOnly":
                    image_affine[k] = aff_path_k
                affinelist.append(aff_path_k)
                last_warped[k] = w1["warpedmovout"]
                last_fwdtransforms[k] = w1["fwdtransforms"]
                last_invtransforms[k] = w1["invtransforms"]
                last_fwd_chains[k] = w1.get("fwd_chain")
                last_inv_chains[k] = w1.get("inv_chain")
                last_wti_inv[k] = list(w1.get("whichtoinvert_inv", []))
                wk = float(weights[k])
                with torch.no_grad():
                    if k == 0:
                        wavg_zyx = w1["disp_tensor_zyx"] * wk
                        xavg_new_zyx = w1["warpedmovout_tensor"] * wk
                    else:
                        wavg_zyx.add_(w1["disp_tensor_zyx"], alpha=wk)
                        xavg_new_zyx.add_(w1["warpedmovout_tensor"], alpha=wk)
            del batch_res
        else:
            for k in range(len(image_list)):
                if verbose:
                    print(f"  Registering subject {k + 1}/{len(image_list)} ...", end=" ", flush=True)
                reg_kw = dict(kwargs)
                if is_greedy:
                    from .greedy import greedy_registration

                    if it == 0 or affine_every_iteration:
                        chosen_init = initial_transforms[k] if initial_transforms is not None else None
                    else:
                        chosen_init = image_affine[k]
                    reg_kw["initial_transform"] = chosen_init
                    if use_warm_now and warm_warps_norm[k] is not None:
                        reg_kw["initial_warp"] = warm_warps_norm[k]
                        reg_kw.pop("iterations", None)
                        reg_kw["reg_iterations"] = cont_iters

                    op_k = make_outprefix(it, k) if need_subject_disk_files else None
                    w1 = greedy_registration(
                        xavg_target,
                        image_list[k],
                        outprefix=op_k,
                        write_transforms=need_subject_disk_files,
                        return_warped=need_subject_warped_imgs,
                        _return_warped_tensor=True,
                        _return_disp_tensor=True,
                        amp=amp,
                        sync_free=sync_free,
                        verbose=verbose,
                        **reg_kw
                    )
                    quality = _correlation_tensors(w1["warpedmovout_tensor"], xavg_raw_zyx)

                    used_cached_affine = not (it == 0 or affine_every_iteration)
                    if (
                        used_cached_affine
                        and affine_drop_tolerance is not None
                        and image_quality[k] is not None
                        and quality < image_quality[k] - affine_drop_tolerance
                    ):
                        if verbose:
                            print(f"\n  Subject {k + 1}: cached-affine quality dropped "
                                  f"({quality:.4f} < {image_quality[k]:.4f} - {affine_drop_tolerance}) "
                                  f"-- recomputing affine from scratch.", end=" ")
                        reg_kw_redo = dict(kwargs)
                        reg_kw_redo["initial_transform"] = None
                        w1 = greedy_registration(
                            xavg_target,
                            image_list[k],
                            outprefix=op_k,
                            write_transforms=need_subject_disk_files,
                            return_warped=need_subject_warped_imgs,
                            _return_warped_tensor=True,
                            _return_disp_tensor=True,
                            amp=amp,
                            sync_free=sync_free,
                            verbose=verbose,
                            **reg_kw_redo
                        )
                        quality = _correlation_tensors(w1["warpedmovout_tensor"], xavg_raw_zyx)

                    image_affine[k] = w1["affine_transform"] if w1["affine_transform"] is not None else "identity"
                    image_quality[k] = quality
                    prev_disp_zyx[k] = w1["disp_tensor_zyx"]
                elif backend == "ants":
                    if iter_tot == "SyNOnly" and image_affine[k] is not None:
                        reg_kw["initial_transform"] = image_affine[k]   # deformable only, from its affine
                    w1 = ants.registration(
                        xavg,
                        image_list[k],
                        type_of_transform=iter_tot,
                        outprefix=make_outprefix(it, k),
                        **reg_kw
                    )
                else:
                    if iter_tot == "SyNOnly" and image_affine[k] is not None:
                        reg_kw["initial_transform"] = image_affine[k]   # deformable only, from its affine
                    from .syn import registration as syn_registration

                    w1 = syn_registration(
                        xavg,
                        image_list[k],
                        type_of_transform=iter_tot,
                        outprefix=make_outprefix(it, k),
                        verbose=verbose,
                        **reg_kw
                    )
                L = len(w1["fwdtransforms"])
                if not is_greedy:
                    if iter_tot != "SyNOnly":
                        image_affine[k] = w1["fwdtransforms"][L - 1]
                    affinelist.append(w1["fwdtransforms"][L - 1])

                last_warped[k] = w1["warpedmovout"]
                last_fwdtransforms[k] = w1["fwdtransforms"]
                last_invtransforms[k] = w1["invtransforms"]
                last_fwd_chains[k] = w1.get("fwd_chain")

                if is_greedy:
                    import torch

                    wk = float(weights[k])
                    with torch.no_grad():
                        if k == 0:
                            wavg_zyx = w1["disp_tensor_zyx"] * wk
                            xavg_new_zyx = w1["warpedmovout_tensor"] * wk
                        else:
                            wavg_zyx.add_(w1["disp_tensor_zyx"], alpha=wk)
                            xavg_new_zyx.add_(w1["warpedmovout_tensor"], alpha=wk)
                    del w1
                else:
                    has_field = L >= 2
                    if has_field:
                        from .transforms import _read_disp_image_cached
                    if k == 0:
                        if has_field:
                            wavg = _read_disp_image_cached(w1["fwdtransforms"][0]) * weights[k]
                        xavgNew = w1["warpedmovout"] * weights[k]
                    else:
                        if has_field:
                            wavg = wavg + _read_disp_image_cached(w1["fwdtransforms"][0]) * weights[k]
                        xavgNew = xavgNew + w1["warpedmovout"] * weights[k]

                if verbose:
                    print("done")

        if is_greedy or use_batched_syn:
            from .spatial import disp_tensor_to_itk

            rev_sp_x = tuple(range(xavg.dimension - 1, -1, -1))
            xavgNew = xavg.new_image_like(
                xavg_new_zyx[0, 0].permute(*rev_sp_x).contiguous().detach().cpu().numpy().astype(np.float32, copy=False)
            )
            wavg = disp_tensor_to_itk(wavg_zyx, xavg)
            del xavg_raw_zyx

        has_field = is_greedy or use_batched_syn or L >= 2

        # Quantify the shape residual of the mean deformable warp (for greedy, the single
        # composed field stands in directly -- it already includes any affine component).
        if has_field and wavg is not None:
            sr = _compute_shape_residual(wavg)
        else:
            sr = {'l2_norm': 0.0, 'membrane_energy': 0.0, 'bending_energy': 0.0}
        shape_residuals.append(sr)

        if verbose:
            print(f"  Iteration {it} Shape Residual — L2: {sr['l2_norm']:.4f} mm, "
                  f"Membrane: {sr['membrane_energy']:.6f}, Bending: {sr['bending_energy']:.8f}")

        xavg_pre = xavg.clone()

        from .transforms import TransformChain, TransformElement, apply_transforms as _apply_transforms
        if is_greedy:
            if has_field and wavg_zyx is not None:
                import torch

                with torch.no_grad():
                    wavg_scaled_zyx = wavg_zyx * ((-1.0) * float(gradient_step))
                if digital_diffeomorphism:
                    from .core.digital_diffeomorphism import enforce_digital_diffeomorphism_nd

                    wavg_scaled_zyx = enforce_digital_diffeomorphism_nd(
                        wavg_scaled_zyx,
                        None,
                        spacing=xavg.spacing,
                        origin=xavg.origin,
                        direction=xavg.direction,
                        jac_floor=float(digital_diffeomorphism_floor),
                        steps=int(digital_diffeomorphism_steps),
                    )
                if output_dir is not None:
                    from .spatial import disp_tensor_to_itk

                    wavgScaled = disp_tensor_to_itk(wavg_scaled_zyx, xavg)
                    wavgfn = os.path.join(work_dir, f"avgWarp_{it}.nii.gz")
                    ants.image_write(wavgScaled, wavgfn)
                avg_chain = TransformChain([TransformElement.from_disp_tensor(wavg_scaled_zyx, xavg)])
                xavg = _apply_transforms(
                    fixed=xavgNew,
                    moving=xavgNew,
                    transformlist=avg_chain,
                    device=str(xavg_target.device),
                )
                if warm_start_iterations and not is_final_iter:
                    warm_warps_norm = _transport_warm_warps_to_next_template(
                        prev_disp_zyx, wavg_scaled_zyx, xavg
                    )
                del wavg_scaled_zyx, avg_chain
            else:
                xavg = xavgNew
            del wavg_zyx, xavg_new_zyx, xavg_target
        else:
            # Average affine
            if useNoRigid:
                try:
                    avgaffine = ants.average_affine_transform_no_rigid(affinelist)
                except Exception:
                    avgaffine = ants.average_affine_transform(affinelist)
            else:
                avgaffine = ants.average_affine_transform(affinelist)

            afffn = os.path.join(work_dir, f"avgAffine_{it}.mat")
            ants.write_transform(avgaffine, afffn)

            if has_field and wavg is not None:
                wscl = (-1.0) * gradient_step
                wavgScaled = wavg * wscl
                wavgA = _apply_transforms(
                    fixed=xavgNew,
                    moving=wavgScaled,
                    imagetype=1,
                    transformlist=afffn,
                    whichtoinvert=[1]
                )
                if digital_diffeomorphism:
                    from .core.digital_diffeomorphism import enforce_digital_diffeomorphism

                    wavgA = enforce_digital_diffeomorphism(
                        wavgA,
                        jac_floor=float(digital_diffeomorphism_floor),
                        steps=int(digital_diffeomorphism_steps),
                        device=kwargs.get("device"),
                    )
                wavgfn = os.path.join(work_dir, f"avgWarp_{it}.nii.gz")
                ants.image_write(wavgA, wavgfn)
                xavg = _apply_transforms(
                    fixed=xavgNew,
                    moving=xavgNew,
                    transformlist=[wavgfn, afffn],
                    whichtoinvert=[0, 1]
                )
                if use_batched_syn and warm_start_iterations and not is_final_iter:
                    from .spatial import disp_itk_to_tensor

                    wavgA_zyx = disp_itk_to_tensor(wavgA, device=xavg_target.device)
                    warm_warps_norm = _transport_warm_warps_to_next_template(
                        prev_disp_zyx, wavgA_zyx, xavg
                    )
                    del wavgA_zyx
            else:
                xavg = _apply_transforms(
                    fixed=xavgNew,
                    moving=xavgNew,
                    transformlist=[afffn],
                    whichtoinvert=[1]
                )
            if use_batched_syn:
                del wavg_zyx, xavg_new_zyx, xavg_target

        if blending_weight is not None and blending_weight < 1.0:
            xavg = xavg * blending_weight + ants.iMath(xavg, "Sharpen") * (1.0 - blending_weight)

        c_val = _template_change(xavg_pre, xavg)
        convergence.append(c_val)

        if verbose:
            print(f"  Template MAE change: {c_val:.6f}")

        if convergence_threshold > 0.0 and sr['l2_norm'] < convergence_threshold:
            if gpu_defer_io and not need_subject_disk_files:
                for k_m in range(len(image_list)):
                    if last_fwd_chains[k_m] is not None:
                        if write_transforms:
                            op_km = make_outprefix(it, k_m)
                            last_fwdtransforms[k_m] = last_fwd_chains[k_m].save(op_km, compresslevel=1)
                            if use_batched_syn and last_inv_chains[k_m] is not None and len(last_inv_chains[k_m]) > 0:
                                inv_f_km = f"{op_km}1InverseWarp.nii.gz"
                                inv_el = last_inv_chains[k_m][-1]
                                ants.image_write(inv_el.to_ants_image(), inv_f_km)
                                last_invtransforms[k_m] = (
                                    [last_fwdtransforms[k_m][-1], inv_f_km]
                                    if len(last_fwdtransforms[k_m]) >= 2
                                    else [inv_f_km]
                                )
                        if return_warped and last_warped[k_m] is None:
                            last_warped[k_m] = _apply_transforms(
                                fixed=xavg_pre,
                                moving=image_list[k_m],
                                transformlist=last_fwd_chains[k_m],
                            )
            if verbose:
                print(f"  Converged: shape residual {sr['l2_norm']:.6f} < threshold {convergence_threshold:.6f}")
            break

    return {
        "template": xavg,
        "warped_images": last_warped,
        "fwdtransforms": last_fwdtransforms,
        "invtransforms": last_invtransforms,
        "fwd_chains": last_fwd_chains,
        "convergence": convergence,
        "shape_residuals": shape_residuals,
        "n_iterations": len(shape_residuals),
        "weights": weights,
        "work_dir": work_dir,
        "elapsed_sec": time.time() - t0_call,
    }
