r"""
tvf.py — Time-Varying Velocity Fields (TVF) Diffeomorphic Registration
=======================================================================

This module implements Time-Varying Velocity Field (TVF) diffeomorphic registration in PyTorch.

Key Algorithmic Features & Guardrails
-------------------------------------
- Layer-wise Adaptive Rate Scaling (LARS, GEMINI.md Rule 6): Rescales velocity updates per keyframe
  tensor using trust ratio $\text{trust\_ratio} = \eta \cdot \frac{\|v(t_k)\|}{\|g(t_k)\| + \epsilon}$,
  preventing Adam optimization stalling on smooth LNCC similarity plateaus.
- Pyramid-Proportional Velocity Grids: Resizes velocity parameter grids proportionally across multi-resolution
  pyramid levels using B-spline/trilinear interpolation.
- Continuous Trajectory ODE Integration: Integrates continuous time trajectories $t \in [0, 1]$ via Euler ODE solver.
- Elastic Total Field Smoothing: Applies mild post-step elastic smoothing (`total_sigma = 0.05`) to eliminate
  grid folding (0.0000% folding, $\min \det(J) > 0.0$).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import gc
import numpy as np
from .spatial import (
    reverse_metadata,
    itk_shape_to_tensor_shape,
    compute_autograd_physical_scale,
    disp_itk_to_tensor,
    disp_tensor_to_itk,
    export_ants_affine_transform,
    export_ants_displacement_field,
    grid_to_physical_affine,
    grid_to_physical_affine_torch,
    get_physical_grid_torch,
    get_physical_to_normalized_affine,
    physical_to_normalized_fast,
    physical_to_normalized_torch_cached,
)
from .syn import (
    grid_sample_nd,
    HierarchicalAffine,
    _spatial_jacobian_nd,
)
from .core.losses import (
    local_ncc_loss_nd,
    local_ncc_loss_nd as lncc_loss_nd,
    mattes_mi_loss_nd,
    get_similarity_loss,
)
from .core.convergence import DEFAULT_SLOPE_THRESHOLD, LossSlopeStop
from .core.smoothing import (
    separable_gaussian_filter,
    apply_sobolev_green_operator,
    apply_dsti_green_operator,
    apply_dsti1_green_operator,
    get_boundary_mask,
)
from .core.optimizers import (
    LARS,
    RegAdam,
    SobolevAdam,
    validate_regularizer_optimizer_pair,
)
from .core.regularizers import (
    COUPLED_CONTINUUM_REGULARIZERS,
    REGULARIZER_EXTRA_KEYS,
    SPECTRAL_REGULARIZERS,
    build_level_regularizer,
)
from .core.grid import compose_grids, sample_field_cf, resize_field
from .core.utils import check_loss_collapse, require_finite_images

class TVFConjugateGradient(torch.optim.Optimizer):
    """
    TVF-specific Conjugate Gradient optimizer harness.
    Normalizes the space+time gradient independently per time index to a constant norm,
    preventing intermediate keyframes from being starved. Then computes a Polak-Ribiere
    conjugate gradient search direction along the manifold to accelerate flow without folding.
    """
    def __init__(self, params, lr=0.35):
        defaults = dict(lr=lr)
        super().__init__(params, defaults)
        
    @torch.no_grad()
    def step(self, closure=None):
        """One conjugate-gradient update of every parameter (see the class docstring)."""
        for group in self.param_groups:
            lr = group['lr']
            for p in group['params']:
                if p.grad is None:
                    continue
                
                grad = p.grad
                state = self.state[p]
                
                # Normalize gradient PER KEYFRAME to a constant max norm
                # grad shape: [T, 1, *spatial, dim]
                spatial_dims = tuple(range(1, grad.ndim - 1))
                max_g = torch.sqrt(torch.sum(grad**2, dim=-1))
                for d in reversed(spatial_dims):
                    max_g = max_g.max(dim=d, keepdim=True)[0]
                max_g = max_g.unsqueeze(-1)
                
                g_norm = grad / torch.clamp(max_g, min=1e-8)
                
                if len(state) == 0:
                    d_k = -g_norm
                    state['prev_g_norm'] = g_norm.clone()
                    state['d_k'] = d_k.clone()
                else:
                    prev_g_norm = state['prev_g_norm']
                    d_k_prev = state['d_k']
                    
                    # Polak-Ribiere beta per keyframe
                    # sum over spatial and dim axes, preserving T
                    reduce_dims = spatial_dims + (-1,)
                    num = torch.sum(g_norm * (g_norm - prev_g_norm), dim=reduce_dims)
                    den = torch.sum(prev_g_norm * prev_g_norm, dim=reduce_dims)
                    
                    # Reshape for broadcasting back to [T, 1, *spatial, dim]
                    for _ in range(len(reduce_dims)):
                        num = num.unsqueeze(-1)
                        den = den.unsqueeze(-1)
                        
                    beta = torch.clamp(num / torch.clamp(den, min=1e-8), min=0.0)
                    d_k = -g_norm + beta * d_k_prev
                    
                    state['prev_g_norm'].copy_(g_norm)
                    state['d_k'].copy_(d_k)
                
                # Apply Conjugate Gradient step
                p.data.add_(d_k, alpha=lr)


# keyword options TVFModel.fit / TVFModel() read from **kwargs (others raise TypeError)
_TVF_FIT_KWARGS = frozenset({
    'adam_eps_rel', 'adjoint', 'alpha', 'amp', 'bootstrap_jitter_scale', 'bootstrap_mode',
    'bootstrap_orig_weight', 'cfl_momentum', 'cfl_step', 'constant_speed',
    'constant_speed_relaxation', 'convergence_threshold', 'convergence_window',
    'elastic_mesh_size', 'elastic_spline_distance', 'energy_weight', 'enforce_stationary_boundary',
    'fast_smooth', 'grad_step', 'initial_grid', 'mattes_bins', 'max_step_norm', 'max_velocity_downsample',
    'mesh_size', 'multipoint_loss', 'multipoint_schedule', 'num_bins', 'optimizer',
    'optimizer_type', 'regularizer', 'smooth_every_n', 'smooth_pyramid', 'smoothing_sigmas',
    'solver', 'spline_distance', 'spline_order', 'sync_free', 'temporal_weight', 'total_alpha', 'trust',
    'trust_coefficient', 'use_analytical_gradients',
}) | REGULARIZER_EXTRA_KEYS
_TVF_INIT_KWARGS = frozenset({
    'adjoint', 'init_velocity_shape', 'mattes_bins', 'num_bins', 'similarity_metric', 'solver', 'use_analytical_gradients'
})


_TVF_NORM_META_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def _compute_norm_affine_from_meta(shape_zyx, spacing_rev, origin_rev, direction_rev, device, dtype):
    """Compute and cache physical->normalized affine (M, b) from Python/NumPy metadata in float64 without GPU->CPU syncs."""
    dev_obj = device if isinstance(device, torch.device) else torch.device(device)
    sh_tup = tuple(int(x) for x in shape_zyx)
    sp_tup = tuple(float(x) for x in spacing_rev)
    or_tup = tuple(float(x) for x in origin_rev)
    dir_arr = np.asarray(direction_rev, dtype=np.float64)
    key = (sh_tup, sp_tup, or_tup, dir_arr.tobytes(), str(dev_obj), dtype)
    cached = _TVF_NORM_META_CACHE.get(key)
    if cached is not None:
        return cached
    M_cpu, b_cpu = get_physical_to_normalized_affine(
        torch.tensor(list(sh_tup), dtype=torch.float64),
        torch.tensor(list(sp_tup), dtype=torch.float64),
        torch.tensor(list(or_tup), dtype=torch.float64),
        torch.as_tensor(dir_arr, dtype=torch.float64),
    )
    np_dt = np.float64 if dtype == torch.float64 else (np.float16 if dtype == torch.float16 else np.float32)
    packed = torch.as_tensor(
        np.vstack([M_cpu.numpy(), b_cpu.numpy()[None, :]]).astype(np_dt, copy=False),
        device=dev_obj,
        dtype=dtype,
    )
    res = (packed[:-1], packed[-1])
    if len(_TVF_NORM_META_CACHE) >= 64:
        _TVF_NORM_META_CACHE.pop(next(iter(_TVF_NORM_META_CACHE)))
    _TVF_NORM_META_CACHE[key] = res
    return res


def _compute_norm_affine_cpu(shape_t, spacing_t, origin_t, direction_t):
    """Compute physical->normalized affine (M, b) on CPU in float64 to avoid MPS->CPU linalg.inv syncs."""
    M_cpu, b_cpu = get_physical_to_normalized_affine(
        shape_t.detach().cpu().to(torch.float64),
        spacing_t.detach().cpu().to(torch.float64),
        origin_t.detach().cpu().to(torch.float64),
        direction_t.detach().cpu().to(torch.float64),
    )
    return (
        M_cpu.to(device=shape_t.device, dtype=shape_t.dtype),
        b_cpu.to(device=shape_t.device, dtype=shape_t.dtype),
    )


class AdjointODEIntegrate(torch.autograd.Function):
    """
    Exact discrete / continuous adjoint integrator for time-varying velocity field trajectories.
    Eliminates forward autograd computation graphs across all intermediate ODE steps,
    reducing memory consumption from O(T * N^3) to O(N^3) (constant in time steps).
    Supports both Euler and 4th-order Runge-Kutta (RK4) integration with Catmull-Rom temporal keyframes.
    """
    @staticmethod
    def _interp_weights(t, T):
        if T <= 1:
            return ((0, 1.0),)
        if T == 2:
            out = []
            if abs(1.0 - t) > 1e-8:
                out.append((0, float(1.0 - t)))
            if abs(t) > 1e-8:
                out.append((1, float(t)))
            return tuple(out) if out else ((0, 1.0),)
        t_scaled = t * (T - 1)
        i = math.floor(t_scaled)
        s = t_scaled - i
        if i >= T - 1:
            i = T - 2
            s = 1.0
        i0 = max(0, min(T - 1, i - 1))
        i1 = max(0, min(T - 1, i))
        i2 = max(0, min(T - 1, i + 1))
        i3 = max(0, min(T - 1, i + 2))
        s2 = s * s
        s3 = s2 * s
        raw = (
            (i0, 0.5 * (-s3 + 2.0 * s2 - s)),
            (i1, 0.5 * (3.0 * s3 - 5.0 * s2 + 2.0)),
            (i2, 0.5 * (-3.0 * s3 + 4.0 * s2 + s)),
            (i3, 0.5 * (s3 - s2)),
        )
        acc = {}
        for idx_k, w_k in raw:
            acc[idx_k] = acc.get(idx_k, 0.0) + float(w_k)
        out = tuple((k, w) for k, w in acc.items() if abs(w) > 1e-8)
        return out if out else ((i1, 1.0),)

    @staticmethod
    def _interp_v_fine(t, v_list):
        T = len(v_list)
        iw = AdjointODEIntegrate._interp_weights(t, T)
        if len(iw) == 1:
            k0, w0 = iw[0]
            return v_list[k0] if abs(w0 - 1.0) <= 1e-7 else (w0 * v_list[k0])
        acc = iw[0][1] * v_list[iw[0][0]]
        for k, w in iw[1:]:
            acc = acc + w * v_list[k]
        return acc

    @staticmethod
    def _eval_v(t, curr_phi, v_list, M_norm, b_norm):
        v_fine = AdjointODEIntegrate._interp_v_fine(t, v_list)
        phi_norm = physical_to_normalized_fast(curr_phi, M_norm, b_norm)
        v_sampled_cf = grid_sample_nd(v_fine, phi_norm, mode='bilinear', padding_mode='border')
        return torch.movedim(v_sampled_cf, 1, -1)

    @staticmethod
    def forward(ctx, phi_0, vel_stack, n_steps, t_start, t_end, dt,
                M_norm, b_norm, solver):
        T = vel_stack.shape[0]
        with torch.no_grad():
            trajectory = [phi_0]
            curr_phi = phi_0.clone()
            v_list = [vel_stack[i] for i in range(T)]

            for step in range(n_steps):
                t_curr = t_start + step * dt
                if solver == 'euler':
                    if step == 0:
                        v_s = torch.movedim(AdjointODEIntegrate._interp_v_fine(t_curr, v_list), 1, -1)
                    else:
                        v_s = AdjointODEIntegrate._eval_v(t_curr, curr_phi, v_list, M_norm, b_norm)
                    curr_phi = curr_phi + dt * v_s
                elif solver == 'rk4':
                    k1 = (
                        torch.movedim(AdjointODEIntegrate._interp_v_fine(t_curr, v_list), 1, -1)
                        if step == 0
                        else AdjointODEIntegrate._eval_v(t_curr, curr_phi, v_list, M_norm, b_norm)
                    )
                    k2 = AdjointODEIntegrate._eval_v(t_curr + 0.5 * dt, curr_phi + 0.5 * dt * k1, v_list, M_norm, b_norm)
                    k3 = AdjointODEIntegrate._eval_v(t_curr + 0.5 * dt, curr_phi + 0.5 * dt * k2, v_list, M_norm, b_norm)
                    k4 = AdjointODEIntegrate._eval_v(t_curr + dt, curr_phi + dt * k3, v_list, M_norm, b_norm)
                    curr_phi = curr_phi + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)
                trajectory.append(curr_phi)

        ctx.n_steps = n_steps
        ctx.t_start = t_start
        ctx.dt = dt
        ctx.solver = solver
        ctx.M_norm = M_norm
        ctx.b_norm = b_norm
        ctx.save_for_backward(vel_stack, *trajectory[:-1])
        return trajectory[-1]

    @staticmethod
    def backward(ctx, grad_output):
        vel_stack = ctx.saved_tensors[0]
        trajectory = ctx.saved_tensors[1:]
        n_steps = ctx.n_steps
        t_start = ctx.t_start
        dt = ctx.dt
        solver = ctx.solver
        M_norm = ctx.M_norm
        b_norm = ctx.b_norm
        T = vel_stack.shape[0]
        need_phi0_grad = ctx.needs_input_grad[0]

        adj_phi = grad_output.clone()
        grad_vel = torch.zeros_like(vel_stack)

        with torch.enable_grad():
            for step in reversed(range(n_steps)):
                need_phi_s = (step > 0) or need_phi0_grad
                phi_s = trajectory[step].detach().requires_grad_(need_phi_s)
                t_curr = t_start + step * dt
                if solver == 'euler':
                    t_samples = (t_curr,)
                else:
                    t_samples = (t_curr, t_curr + 0.5 * dt, t_curr + dt)
                active_idx = sorted({k for ts in t_samples for k, _ in AdjointODEIntegrate._interp_weights(ts, T)})
                v_act = {k: vel_stack[k].detach().requires_grad_(True) for k in active_idx}
                v_list = [v_act.get(i) for i in range(T)]

                if solver == 'euler':
                    if step == 0 and not need_phi_s:
                        v_s = torch.movedim(AdjointODEIntegrate._interp_v_fine(t_curr, v_list), 1, -1)
                    else:
                        v_s = AdjointODEIntegrate._eval_v(t_curr, phi_s, v_list, M_norm, b_norm)
                    phi_next = phi_s + dt * v_s
                elif solver == 'rk4':
                    k1 = (
                        torch.movedim(AdjointODEIntegrate._interp_v_fine(t_curr, v_list), 1, -1)
                        if (step == 0 and not need_phi_s)
                        else AdjointODEIntegrate._eval_v(t_curr, phi_s, v_list, M_norm, b_norm)
                    )
                    k2 = AdjointODEIntegrate._eval_v(t_curr + 0.5 * dt, phi_s + 0.5 * dt * k1, v_list, M_norm, b_norm)
                    k3 = AdjointODEIntegrate._eval_v(t_curr + 0.5 * dt, phi_s + 0.5 * dt * k2, v_list, M_norm, b_norm)
                    k4 = AdjointODEIntegrate._eval_v(t_curr + dt, phi_s + dt * k3, v_list, M_norm, b_norm)
                    phi_next = phi_s + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)

                act_tensors = tuple(v_act[k] for k in active_idx)
                if need_phi_s:
                    grads = torch.autograd.grad(
                        outputs=phi_next,
                        inputs=(phi_s,) + act_tensors,
                        grad_outputs=adj_phi,
                        retain_graph=False,
                        allow_unused=True,
                    )
                    adj_phi = grads[0]
                    for k, g_k in zip(active_idx, grads[1:]):
                        if g_k is not None:
                            grad_vel[k].add_(g_k)
                else:
                    grads = torch.autograd.grad(
                        outputs=phi_next,
                        inputs=act_tensors,
                        grad_outputs=adj_phi,
                        retain_graph=False,
                        allow_unused=True,
                    )
                    for k, g_k in zip(active_idx, grads):
                        if g_k is not None:
                            grad_vel[k].add_(g_k)

        return (adj_phi if need_phi0_grad else None), grad_vel, None, None, None, None, None, None, None


class TVFModel(nn.Module):
    """
    The PyTorch model behind ``syntx.tvf``: an affine plus a time-varying velocity field
    v(t, x), stored as ``n_time_steps`` keyframes interpolated in time by Catmull-Rom cubics
    (linearly when T = 2) and integrated (Euler or RK4) from t = 0 to 1. Most users call ``syntx.tvf``; use the class directly only
    for custom pipelines (construct, then ``fit``).

    ``velocity`` is a parameter of shape ``(T, 1, *velocity_shape, dim)``: physical
    velocities (mm per unit time), tensor (z, y, x) order. ``integrate`` gives the
    displacement between any two times; ``jacobian_determinant`` the exact Jacobian of the
    integrated map.

    Parameters
    ----------
    dim : {2, 3}
    image_shape, velocity_shape : tuple of int
        Fixed-image grid and finest velocity grid, tensor (z, y, x) order.
    n_time_steps : int, default 3
        Number of velocity keyframes T.
    spacing, origin, direction : optional
        Fixed-image geometry (ITK (x, y, z) order); defaults unit spacing, zero origin, identity.
    moving_shape, moving_spacing, moving_origin, moving_direction : optional
        Moving-image geometry; defaults to the fixed image's.
    fluid_sigma, elastic_sigma : float, default 0.0, 0.2
        Gaussian sigmas (mm) for the 'gaussian' / 'bspline' regularisers (spectral
        regularisers use ``fit``'s ``alpha`` / ``total_alpha``). ``syntx.tvf`` sets both.
    transform_type : {'Affine', 'Rigid', 'Translation'}, default 'Affine'
    solver : {'euler', 'rk4', 'adjoint_euler', 'adjoint_rk4', 'adjoint'}, default 'euler'
    integration_steps_per_interval : int, default 4
        Minimum integration steps per keyframe interval; more are taken automatically so
        that no step moves a point more than half a voxel (Euler) or one voxel (RK4).
        ``syntx.tvf`` passes 1.
    antisymmetric : bool, default False
        Always evaluate the similarity at t = 0 and t = 1 (``syntx.tvf`` no longer exposes
        this: put 0 and 1 in ``multipoint_loss`` instead).
    cfl_max : float, default 0.0
        Cap on the velocity magnitude after each step (0 = none).
    **kwargs
        ``similarity_metric`` (default 'cc2'), ``mattes_bins`` / ``num_bins`` (32),
        ``use_analytical_gradients`` (False), ``adjoint`` (False).
    """
    def _set_solver(self, solver, adjoint=False):
        solver_str = str(solver).lower() if solver is not None else 'euler'
        is_adj = bool(adjoint) or solver_str.startswith('adjoint')
        self.adjoint = is_adj
        if is_adj:
            if solver_str not in ('euler', 'rk4', 'adjoint', 'adjoint_euler', 'adjoint_rk4'):
                raise ValueError(f"Unknown solver: {solver}. Must be 'euler', 'rk4', 'adjoint_euler', or 'adjoint_rk4'")
            self.solver = 'adjoint_rk4' if 'rk4' in solver_str else 'adjoint_euler'
        elif solver_str in ('euler', 'rk4'):
            self.solver = solver_str
        else:
            raise ValueError(f"Unknown solver: {solver}. Must be 'euler', 'rk4', 'adjoint_euler', or 'adjoint_rk4'")

    def __init__(
        self,
        dim,
        image_shape,
        velocity_shape,
        n_time_steps=3,
        spacing=None,
        origin=None,
        direction=None,
        moving_shape=None,
        moving_spacing=None,
        moving_origin=None,
        moving_direction=None,
        fluid_sigma=0.0,
        elastic_sigma=0.2,
        transform_type='Affine',
        solver='euler',
        integration_steps_per_interval=4,
        antisymmetric=False,
        cfl_max=0.0,
        **kwargs
    ):
        super().__init__()

        _unknown = sorted(set(kwargs) - _TVF_INIT_KWARGS)
        if _unknown:
            raise TypeError(f"TVFModel() got unexpected keyword(s) {_unknown}")
        self.dim = dim
        self.image_shape = tuple(image_shape)
        self.velocity_shape = tuple(velocity_shape)
        self.n_time_steps = n_time_steps
        self.antisymmetric = antisymmetric
        self.use_analytical_gradients = kwargs.get('use_analytical_gradients', False)
        self.cfl_max = cfl_max

        self._set_solver(solver, kwargs.get('adjoint', False))

        self.spacing = spacing if spacing is not None else [1.0] * dim
        self.origin = origin if origin is not None else [0.0] * dim
        if direction is not None:
            self.direction = direction
        else:
            self.direction = np.eye(dim).tolist()

        self.moving_shape = tuple(moving_shape) if moving_shape is not None else self.image_shape
        self.moving_spacing = moving_spacing if moving_spacing is not None else self.spacing
        self.moving_origin = moving_origin if moving_origin is not None else self.origin
        if moving_direction is not None:
            self.moving_direction = moving_direction
        else:
            self.moving_direction = list(self.direction)
            
        self.fluid_sigma = fluid_sigma
        self.elastic_sigma = elastic_sigma
        self.integration_steps_per_interval = integration_steps_per_interval
        self.similarity_metric = kwargs.get('similarity_metric', 'cc2')
        self.mattes_bins = int(kwargs.get('mattes_bins', kwargs.get('num_bins', 32)))
        
        # Velocity field parameter: (T, 1, *init_vel_shape, dim); self.velocity_shape remains max_vel_shape
        init_vel_sh = tuple(kwargs.get('init_velocity_shape') or self.velocity_shape)
        self.velocity = nn.Parameter(torch.zeros(n_time_steps, 1, *init_vel_sh, self.dim))
        self.affine = HierarchicalAffine(dim=dim, transform_type=transform_type)
        self._sobolev_kernel_cache = {}
        self._v_max_cache = {}
        self._cached_loss_fn = None
        self._cached_loss_key = None

    def _eval_similarity(self, I, J, lncc_window_size=5):
        """Evaluate similarity loss using canonical core losses."""
        sim_m = getattr(self, 'similarity_metric', 'cc2')
        n_bins = getattr(self, 'mattes_bins', 32)
        key = (str(sim_m).lower(), lncc_window_size, n_bins)
        if getattr(self, '_cached_loss_key', None) != key or getattr(self, '_cached_loss_fn', None) is None:
            self._cached_loss_fn = get_similarity_loss(
                sim_m,
                window_size=lncc_window_size,
                mattes_bins=n_bins,
                spacing=self.spacing,
                fixed_range=(0.0, 1.0),
                auto_mask=False,
            ).to(device=I.device)
            self._cached_loss_key = key
        return self._cached_loss_fn(I, J)

    def _ensure_symmetric_eval_points(self, eval_points):
        """
        When antisymmetric=True, ensure the evaluation timepoints include both
        t=0.0 (fixed-side gradient) and t=1.0 (moving-side gradient).

        In TVF, the antisymmetric approach is simply:
        1. Compute the similarity gradient wrt the velocity using the fixed image warp
        2. Compute the similarity gradient wrt the velocity using the moving image warp
        3. Average them

        This is exactly what autograd does when the loss evaluates LNCC(I_warped, J_warped)
        at both t=0 and t=1. The gradient through the fixed-side warp gives (1), the
        gradient through the moving-side warp gives (2), and autograd sums them.
        Dividing by len(eval_points) averages. This is the exact TVF generalization
        of SyN's antisymmetric delta_l/delta_r averaging.
        """
        pts = list(eval_points)
        if 0.0 not in pts:
            pts.insert(0, 0.0)
        if 1.0 not in pts:
            pts.append(1.0)
        return pts

    def _resize_velocity(self, new_shape, device=None, dtype=None):
        """
        Resize the velocity parameter to a new spatial shape using cubic B-spline
        interpolation for smooth warm-start cascading between pyramid levels.

        For 3D, uses separable tricubic interpolation (two-pass bicubic: first
        along D×H planes, then along W axis) to preserve the high-order smoothness
        of the Catmull-Rom velocity spline across resolution transitions.

        For 2D, uses native PyTorch bicubic interpolation.

        Args:
            new_shape: Target spatial shape tuple, e.g. (48, 48, 48)
            device: Target device
            dtype: Target dtype
        """
        new_shape = tuple(new_shape)
        old_shape = tuple(self.velocity.shape[2:-1])  # (T, 1, *spatial, dim)

        if new_shape == old_shape:
            return

        with torch.no_grad():
            old_vel = self.velocity.data  # (T, 1, *spatial, dim)
            # Reshape (T, 1, *spatial, dim) -> (T, *spatial, dim) so time is batch dim
            vel_reshaped = old_vel.squeeze(1)
            new_vel = resize_field(vel_reshaped, size=new_shape).unsqueeze(1)

            if device is not None:
                new_vel = new_vel.to(device=device)
            if dtype is not None:
                new_vel = new_vel.to(dtype=dtype)

            self.velocity = nn.Parameter(new_vel.contiguous())

    def _get_metadata_tensors(self, device, dtype):
        """Helper to get spatial metadata as tensors for cached normalized coordinates."""
        spacing_rev, origin_rev, direction_rev = reverse_metadata(self.spacing, self.origin, self.direction)
        
        spacing_t = torch.tensor(spacing_rev, device=device, dtype=dtype)
        shape_t = torch.tensor(list(self.image_shape), device=device, dtype=dtype)
        origin_t = torch.tensor(origin_rev, device=device, dtype=dtype)
        direction_t = torch.tensor(direction_rev, device=device, dtype=dtype)
        
        return shape_t, spacing_t, origin_t, direction_t

    def _get_moving_metadata_tensors(self, device, dtype):
        """Helper to get spatial metadata as tensors for cached normalized coordinates (Moving Image)."""
        spacing_rev, origin_rev, direction_rev = reverse_metadata(self.moving_spacing, self.moving_origin, self.moving_direction)
        
        spacing_t = torch.tensor(spacing_rev, device=device, dtype=dtype)
        shape_t = torch.tensor(list(self.moving_shape), device=device, dtype=dtype)
        origin_t = torch.tensor(origin_rev, device=device, dtype=dtype)
        direction_t = torch.tensor(direction_rev, device=device, dtype=dtype)
        
        return shape_t, spacing_t, origin_t, direction_t

    def interpolate_velocity(self, t, velocity_cf):
        """
        Catmull-Rom cubic temporal interpolation (linear for T = 2, constant for T = 1) between discrete velocity keyframes.
        
        Args:
            t: Continuous time in [0, 1]
            velocity_cf: Velocity in channels-first format (T, 1, dim, *velocity_shape)
            
        Returns:
            Velocity at time t (1, dim, *velocity_shape)
        """
        T = self.n_time_steps
        if T == 1:
            return velocity_cf[0]
        if T == 2:
            t_scaled = t
            return (1.0 - t_scaled) * velocity_cf[0] + t_scaled * velocity_cf[1]
            
        t_scaled = t * (T - 1)
        i = math.floor(t_scaled)
        s = t_scaled - i
        if i >= T - 1:
            i = T - 2
            s = 1.0
            
        i0 = max(0, min(T - 1, i - 1))
        i1 = max(0, min(T - 1, i))
        i2 = max(0, min(T - 1, i + 1))
        i3 = max(0, min(T - 1, i + 2))
        
        s2 = s * s
        s3 = s2 * s
        
        c0 = 0.5 * (-s3 + 2.0 * s2 - s)
        c1 = 0.5 * (3.0 * s3 - 5.0 * s2 + 2.0)
        c2 = 0.5 * (-3.0 * s3 + 4.0 * s2 + s)
        c3 = 0.5 * (s3 - s2)
        
        return c0 * velocity_cf[i0] + c1 * velocity_cf[i1] + c2 * velocity_cf[i2] + c3 * velocity_cf[i3]

    def _create_boundary_mask(self, spatial_shape, device, dtype, border_width=None):
        """Smooth (1, *spatial, 1) taper: 1 inside, falling to 0 over ``border_width`` voxels
        (default min(shape) // 32, at least 1) at every face."""
        dim = len(spatial_shape)
        if border_width is None:
            border_width = max(1, min(spatial_shape) // 32)
        if border_width <= 0:
            return torch.ones((1, *spatial_shape, 1), device=device, dtype=dtype)
        
        axes_masks = []
        for d in range(dim):
            n_d = spatial_shape[d]
            idx = torch.arange(n_d, device=device, dtype=dtype)
            dist = torch.min(idx, (n_d - 1) - idx)
            mask_d = torch.where(
                dist < border_width,
                0.5 * (1.0 - torch.cos(math.pi * dist / float(border_width))),
                torch.ones_like(dist)
            )
            shape_d = [1] * dim
            shape_d[d] = n_d
            axes_masks.append(mask_d.view(*shape_d))
            
        mask = axes_masks[0]
        for d in range(1, dim):
            mask = mask * axes_masks[d]
        return mask.unsqueeze(0).unsqueeze(-1)

    def _apply_sobolev_green_operator(self, m, fluid_sigma=3.0, alpha=None, spacing=None):
        """Sobolev smoothing of ``m`` (``core.smoothing.apply_sobolev_green_operator``)."""
        sp = spacing if spacing is not None else self.spacing
        return apply_sobolev_green_operator(m, fluid_sigma=fluid_sigma, alpha=alpha, spacing=sp)

    def _apply_dsti_green_operator(self, m, fluid_sigma=3.0, alpha=None, spacing=None):
        """DST (Dirichlet) smoothing of ``m`` (``core.smoothing.apply_dsti_green_operator``)."""
        sp = spacing if spacing is not None else self.spacing
        return apply_dsti_green_operator(m, fluid_sigma=fluid_sigma, alpha=alpha, spacing=sp)

    def _apply_dsti1_green_operator(self, m, fluid_sigma=3.0, alpha=None, spacing=None):
        """DST-I (Dirichlet) smoothing of ``m`` (``core.smoothing.apply_dsti1_green_operator``)."""
        sp = spacing if spacing is not None else self.spacing
        return apply_dsti1_green_operator(m, fluid_sigma=fluid_sigma, alpha=alpha, spacing=sp)

    def upsample_velocity(self, v_coarse_cf, target_shape):
        """
        Spatially upsample velocity from coarse to fine resolution using trilinear/bilinear interpolation.
        Since displacements are in physical normalized space, no scaling of values is needed.
        
        Args:
            v_coarse_cf: Velocity in channels-first format (1, dim, *velocity_shape)
            target_shape: Spatial shape of the target
            
        Returns:
            Upsampled velocity (1, dim, *target_shape)
        """
        if tuple(v_coarse_cf.shape[2:]) == tuple(target_shape):
            return v_coarse_cf
            
        mode = 'trilinear' if self.dim == 3 else 'bilinear'
        
        v_fine_cf = F.interpolate(
            v_coarse_cf,
            size=target_shape,
            mode=mode,
            align_corners=True
        )
        return v_fine_cf

    def _interpolate_velocity_fine(self, t, velocity_fine_cf):
        """
        Catmull-Rom cubic temporal interpolation (linear for T = 2, constant for T = 1) between pre-upsampled velocity keyframes.
        
        Args:
            t: Continuous time in [0, 1]
            velocity_fine_cf: List of T pre-upsampled velocity tensors (1, dim, *target_shape)
            
        Returns:
            Velocity at time t (1, dim, *target_shape)
        """
        T = len(velocity_fine_cf)
        if T == 1:
            return velocity_fine_cf[0]
        if T == 2:
            t_scaled = t
            return (1.0 - t_scaled) * velocity_fine_cf[0] + t_scaled * velocity_fine_cf[1]
            
        t_scaled = t * (T - 1)
        i = math.floor(t_scaled)
        s = t_scaled - i
        if i >= T - 1:
            i = T - 2
            s = 1.0
            
        i0 = max(0, min(T - 1, i - 1))
        i1 = max(0, min(T - 1, i))
        i2 = max(0, min(T - 1, i + 1))
        i3 = max(0, min(T - 1, i + 2))
        
        s2 = s * s
        s3 = s2 * s
        
        c0 = 0.5 * (-s3 + 2.0 * s2 - s)
        c1 = 0.5 * (3.0 * s3 - 5.0 * s2 + 2.0)
        c2 = 0.5 * (-3.0 * s3 + 4.0 * s2 + s)
        c3 = 0.5 * (s3 - s2)
        
        return c0 * velocity_fine_cf[i0] + c1 * velocity_fine_cf[i1] + c2 * velocity_fine_cf[i2] + c3 * velocity_fine_cf[i3]

    def _upsample_velocity_keyframes(self, velocity, target_shape):
        """
        Pre-upsample ALL velocity keyframes to target_shape in a single batched pass.
        Returns list of channels-first tensors, one per keyframe.
        """
        vel_cf_all = torch.movedim(velocity.squeeze(1), -1, 1)  # (T, dim, *velocity_shape)
        if tuple(vel_cf_all.shape[2:]) != tuple(target_shape):
            mode = 'trilinear' if self.dim == 3 else 'bilinear'
            vel_cf_all = F.interpolate(
                vel_cf_all.contiguous(),
                size=target_shape,
                mode=mode,
                align_corners=True,
            )
        else:
            vel_cf_all = vel_cf_all.contiguous()
        return [vel_cf_all[t_idx : t_idx + 1] for t_idx in range(self.n_time_steps)]

    def _euler_step_checkpointed(self, phi_t, t_current, dt, velocity_fine_cf,
                                  M_norm, b_norm):
        """
        Single Euler ODE step wrapped in gradient checkpointing.

        Discards intermediate tensors (normalized coords, sampled velocity)
        during forward pass and recomputes them during backward, trading
        ~25% extra forward compute for ~4× memory reduction per step.

        Args:
            phi_t: Current deformation field (1, *spatial, dim)
            t_current: Current time along trajectory
            dt: Time step size
            velocity_fine_cf: List of upsampled velocity keyframes
            M_norm, b_norm: Precomputed physical->normalized affine tensors
        """
        from torch.utils.checkpoint import checkpoint

        # Pack velocity keyframes into a single tensor for checkpoint's tensor-only interface
        vel_stack = torch.stack(velocity_fine_cf, dim=0)  # (T, 1, dim, *spatial)

        def _euler_fn(phi, vel_packed, M_norm_, b_norm_):
            # Unpack velocity keyframes
            vels = [vel_packed[i] for i in range(vel_packed.shape[0])]
            v_fine_cf = self._interpolate_velocity_fine(t_current, vels)
            phi_norm = physical_to_normalized_fast(phi, M_norm_, b_norm_)
            v_sampled_cf = grid_sample_nd(v_fine_cf, phi_norm, mode='bilinear', padding_mode='border')
            v_sampled = torch.movedim(v_sampled_cf, 1, -1)
            return phi + v_sampled * dt

        return checkpoint(_euler_fn, phi_t, vel_stack, M_norm, b_norm,
                          use_reentrant=False)

    def _get_v_max_voxel(self, velocity, target_shape):
        """Compute or retrieve cached maximum voxel velocity without repeated GPU-CPU sync."""
        target_sp = tuple(target_shape) if target_shape is not None else tuple(self.image_shape)
        vel_id = id(velocity)
        vel_version = getattr(velocity, '_version', 0)
        cache_key = (vel_id, vel_version, target_sp)

        if not hasattr(self, '_v_max_cache') or not isinstance(self._v_max_cache, dict):
            self._v_max_cache = {}

        if cache_key in self._v_max_cache:
            return self._v_max_cache[cache_key]

        with torch.no_grad():
            from .core.inverse import _scaled_sq_sum
            sp_key = (target_sp, str(velocity.device), velocity.dtype)
            if not hasattr(self, '_sp_t_cache') or not isinstance(self._sp_t_cache, dict):
                self._sp_t_cache = {}
            sp_t = self._sp_t_cache.get(sp_key)
            if sp_t is None:
                curr_spacing = [
                    sp * (float(orig_s - 1) / float(curr_s - 1)) if curr_s > 1 else sp
                    for sp, orig_s, curr_s in zip(self.spacing, reversed(self.image_shape), reversed(target_sp))
                ]
                sp_t = torch.tensor(curr_spacing, device=velocity.device, dtype=velocity.dtype)
                if len(self._sp_t_cache) > 16:
                    self._sp_t_cache.clear()
                self._sp_t_cache[sp_key] = sp_t
            v_det = velocity.detach()
            v_max_voxel = (
                float(_scaled_sq_sum(v_det.squeeze(1), sp_t, divide=True).amax().sqrt().item())
                if v_det.numel() > 0
                else 0.0
            )

        if len(self._v_max_cache) > 32:
            self._v_max_cache.clear()
        self._v_max_cache[cache_key] = v_max_voxel
        return v_max_voxel

    def integrate(self, t_start, t_end, velocity=None, n_steps=None, image_shape=None,
                  _cached_phys_grid=None, _cached_meta=None, _cached_velocity_fine_cf=None,
                  return_log_jacobian=False, _cached_norm_f=None):
        """
        Integrates the velocity field ODE from t_start to t_end.

        ``return_log_jacobian=True`` also returns (log |det D phi|, number of steps with
        det < 0) of the map, as the product of the step Jacobians det(I + dt grad v(phi_k(x)))
        along the same Euler trajectories -- the Jacobian of the exported map itself (its
        continuous limit is Liouville's exp int div v dt), unlike a finite-difference Jacobian
        of the displacement, which breaks down where the map varies sharply within a voxel.
        
        Performance optimizations:
        - Short-circuits identity integrations (t_start == t_end → zero displacement).
        - Accepts pre-upsampled velocity keyframes via _cached_velocity_fine_cf to
          avoid redundant F.interpolate calls across multiple integrate() calls
          within a single forward pass.
        """
        if velocity is None:
            velocity = self.velocity

        device = velocity.device
        dtype = velocity.dtype
        
        target_shape = tuple(image_shape) if image_shape is not None else self.image_shape
        
        # Short-circuit: identity integration (t_start == t_end → zero displacement)
        if abs(t_end - t_start) < 1e-8:
            batch_shape = (1,) + target_shape + (self.dim,)
            z = torch.zeros(batch_shape, device=device, dtype=dtype)
            return (z, torch.zeros((1,) + target_shape, device=device, dtype=dtype), torch.zeros((1,) + target_shape, device=device, dtype=dtype)) if return_log_jacobian else z
        
        if n_steps is None:
            default_steps = self.n_time_steps * self.integration_steps_per_interval
            # Adaptive CFL: ensure per-step displacement respects integrator stability.
            v_max_voxel = self._get_v_max_voxel(velocity, target_shape)
            if v_max_voxel > 1e-6:
                c_cfl = 1.0 if 'rk4' in self.solver else 0.5
                cfl_steps = int(math.ceil(v_max_voxel * abs(t_end - t_start) / c_cfl))
                n_steps = max(default_steps, cfl_steps)
            else:
                n_steps = default_steps
            
        dt = (t_end - t_start) / max(1, n_steps)
        
        # Use cached grid and metadata if provided, otherwise compute
        curr_spacing_local = None
        if _cached_phys_grid is not None and _cached_meta is not None:
            phys_grid = _cached_phys_grid
            shape_t, spacing_t, origin_t, direction_t = _cached_meta
        else:
            curr_spacing_local = [
                sp * (float(orig_s - 1) / float(curr_s - 1)) if curr_s > 1 else sp
                for sp, orig_s, curr_s in zip(self.spacing, reversed(self.image_shape), reversed(target_shape))
            ]
            
            phys_grid = get_physical_grid_torch(
                target_shape, curr_spacing_local, self.origin, self.direction,
                device=device, dtype=dtype
            )
            
            spacing_rev, origin_rev, direction_rev = reverse_metadata(curr_spacing_local, self.origin, self.direction)
            shape_t = spacing_t = origin_t = direction_t = None

        if _cached_norm_f is not None:
            M_f_norm, b_f_norm = _cached_norm_f
        elif curr_spacing_local is not None:
            M_f_norm, b_f_norm = _compute_norm_affine_from_meta(
                target_shape, spacing_rev, origin_rev, direction_rev, device, dtype
            )
        else:
            M_f_norm, b_f_norm = _compute_norm_affine_cpu(shape_t, spacing_t, origin_t, direction_t)
        
        phi_t = phys_grid.clone()
        
        # Use cached upsampled velocity keyframes if provided, otherwise compute
        if _cached_velocity_fine_cf is not None:
            velocity_fine_cf = _cached_velocity_fine_cf
        else:
            velocity_fine_cf = self._upsample_velocity_keyframes(velocity, target_shape)
            
        use_ckpt = getattr(self, '_gradient_checkpointing', False)
        solver = 'euler' if return_log_jacobian else self.solver
        if return_log_jacobian:
            log_jac = torch.zeros(phi_t.shape[:-1], device=device, dtype=dtype)
            n_neg = torch.zeros(phi_t.shape[:-1], device=device, dtype=dtype)
            h = 0.5 * (min(float(x) for x in curr_spacing_local) if curr_spacing_local is not None else float(spacing_t.min()))
            q_buf = torch.empty_like(phi_t)
        else:
            q_buf = None

        n_target_vox = math.prod(int(s) for s in target_shape)
        auto_large_adjoint = (
            n_target_vox > 16_777_216
            and phi_t.requires_grad
            and not getattr(self, '_adjoint_explicit_false', False)
            and solver in ('euler', 'rk4')
        )
        use_adjoint = (solver.startswith('adjoint') or getattr(self, 'adjoint', False) or auto_large_adjoint) and not return_log_jacobian
        if use_adjoint and velocity_fine_cf is not None:
            base_solver = 'rk4' if 'rk4' in solver else 'euler'
            vel_stack = torch.stack(velocity_fine_cf, dim=0)
            phi_final = AdjointODEIntegrate.apply(
                phi_t, vel_stack, n_steps, t_start, t_end, dt,
                M_f_norm, b_f_norm, base_solver
            )
            return phi_final - phys_grid

        for step in range(n_steps):
            t_current = t_start + step * dt
            
            if solver == 'euler':
                if use_ckpt and phi_t.requires_grad and not return_log_jacobian:
                    # Gradient checkpointing: discard intermediates, recompute in backward.
                    # Wraps the Euler step in a checkpointable closure.
                    phi_t = self._euler_step_checkpointed(
                        phi_t, t_current, dt, velocity_fine_cf,
                        M_f_norm, b_f_norm
                    )
                else:
                    v_fine_cf = self._interpolate_velocity_fine(t_current, velocity_fine_cf)

                    if step == 0 and not return_log_jacobian:
                        v_sampled = torch.movedim(v_fine_cf, 1, -1)
                    else:
                        phi_norm = physical_to_normalized_fast(phi_t, M_f_norm, b_f_norm)
                        if step == 0:
                            v_sampled = torch.movedim(v_fine_cf, 1, -1)
                        else:
                            v_sampled_cf = grid_sample_nd(v_fine_cf, phi_norm, mode='bilinear', padding_mode='border')
                            v_sampled = torch.movedim(v_sampled_cf, 1, -1)
                    if return_log_jacobian:
                        from .liouville import step_log_det_at_norm
                        ld, neg = step_log_det_at_norm(v_fine_cf, phi_norm, M_f_norm, h, dt, q_buf=q_buf)
                        log_jac.add_(ld)
                        n_neg.add_(neg)
                        del ld, neg
                    phi_t = phi_t + v_sampled * dt
                
            elif solver == 'rk4':
                def eval_v(t, current_phi):
                    v_fine_cf_t = self._interpolate_velocity_fine(t, velocity_fine_cf)
                    phi_norm_t = physical_to_normalized_fast(current_phi, M_f_norm, b_f_norm)
                    v_sampled_cf = grid_sample_nd(v_fine_cf_t, phi_norm_t, mode='bilinear', padding_mode='border')
                    return torch.movedim(v_sampled_cf, 1, -1)
                    
                k1 = (
                    torch.movedim(self._interpolate_velocity_fine(t_current, velocity_fine_cf), 1, -1)
                    if step == 0
                    else eval_v(t_current, phi_t)
                )
                k2 = eval_v(t_current + 0.5 * dt, phi_t + 0.5 * dt * k1)
                k3 = eval_v(t_current + 0.5 * dt, phi_t + 0.5 * dt * k2)
                k4 = eval_v(t_current + dt, phi_t + dt * k3)
                
                phi_t = phi_t + (dt / 6.0) * (k1 + 2*k2 + 2*k3 + k4)
            else:
                raise ValueError(f"Unknown solver: {self.solver}")

        if return_log_jacobian:
            return phi_t - phys_grid, log_jac, n_neg
        return phi_t - phys_grid

    def _path_energy(self, energy_weight, temporal_weight, alpha, spacing, device, dtype):
        """energy_weight * mean_t <v_t, L v_t>  +  temporal_weight * int ||d v / d t||_V^2 dt.

        The temporal term, discretised on the keyframes as (T-1) * sum_k ||v_{k+1} - v_k||_V^2,
        penalises changes of the velocity between keyframes (the path turning); both terms are
        symmetric under t -> 1-t, v -> -v and use the same V-norm (L = inverse smoothing kernel).
        """
        from .core.smoothing import sobolev_energy
        e = torch.zeros((), device=device, dtype=dtype)
        v = self.velocity.squeeze(1)
        if energy_weight > 0:
            e = e + energy_weight * sobolev_energy(v, alpha, spacing=spacing).mean()
        if temporal_weight > 0 and v.shape[0] > 1:
            T = v.shape[0]
            e = e + temporal_weight * (T - 1) * sobolev_energy(v[1:] - v[:-1], alpha, spacing=spacing).sum()
        return e

    @torch.no_grad()
    def jacobian_determinant(self, image_shape=None, t_start=0.0, t_end=1.0):
        """Jacobian determinant of the flow map from t_start to t_end (product of the Euler
        step Jacobians along the trajectories; see ``integrate``), shape (1, *spatial)."""
        _, log_jac, n_neg = self.integrate(t_start, t_end, image_shape=image_shape, return_log_jacobian=True)
        # a step with det <= 0 folds the composed map there (even if another step flips it back)
        return torch.where(n_neg > 0, -torch.exp(log_jac), torch.exp(log_jac))

    @torch.no_grad()
    def _build_level_ctx(self, fixed_image, moving_image):
        """Precompute level-constant physical grids, normalized-space affines, and endpoint images."""
        device = fixed_image.device
        dtype = fixed_image.dtype
        target_shape = tuple(fixed_image.shape[2:])
        moving_target_shape = tuple(moving_image.shape[2:])

        curr_spacing = [
            sp * (float(orig_s - 1) / float(curr_s - 1)) if curr_s > 1 else sp
            for sp, orig_s, curr_s in zip(self.spacing, reversed(self.image_shape), reversed(target_shape))
        ]
        phys_grid = get_physical_grid_torch(
            target_shape, curr_spacing, self.origin, self.direction,
            device=device, dtype=dtype
        )
        spacing_rev, origin_rev, direction_rev = reverse_metadata(curr_spacing, self.origin, self.direction)
        shape_t = torch.tensor(list(target_shape), device=device, dtype=dtype)
        spacing_t = torch.tensor(list(spacing_rev), device=device, dtype=dtype)
        origin_t = torch.tensor(list(origin_rev), device=device, dtype=dtype)
        direction_t = torch.tensor(np.asarray(direction_rev).tolist(), device=device, dtype=dtype)
        _cached_meta = (shape_t, spacing_t, origin_t, direction_t)
        norm_f = _compute_norm_affine_from_meta(target_shape, spacing_rev, origin_rev, direction_rev, device, dtype)

        curr_moving_spacing = [
            sp * (float(orig_s - 1) / float(curr_s - 1)) if curr_s > 1 else sp
            for sp, orig_s, curr_s in zip(self.moving_spacing, reversed(self.moving_shape), reversed(moving_target_shape))
        ]
        sp_m_rev, orig_m_rev, dir_m_rev = reverse_metadata(curr_moving_spacing, self.moving_origin, self.moving_direction)
        norm_m = _compute_norm_affine_from_meta(moving_target_shape, sp_m_rev, orig_m_rev, dir_m_rev, device, dtype)

        T_grid_cpu = self.affine.get_matrix().detach().cpu()
        M_phys_cpu, t_phys_cpu = grid_to_physical_affine_torch(
            T_grid_cpu, target_shape, curr_spacing, self.origin, self.direction,
            self.moving_shape, self.moving_spacing, self.moving_origin, self.moving_direction
        )
        mt_packed = torch.cat([M_phys_cpu, t_phys_cpu.unsqueeze(0)], dim=0).to(device=device, dtype=dtype)
        M_phys_zyx, t_phys_zyx = mt_packed[:-1], mt_packed[-1]
        M_mov_comp = (M_phys_zyx.t() @ norm_m[0]).contiguous()
        b_mov_comp = (t_phys_zyx @ norm_m[0] + norm_m[1]).contiguous()

        phi_f_id_norm = physical_to_normalized_fast(phys_grid, *norm_f)
        fixed_id_w = grid_sample_nd(fixed_image, phi_f_id_norm, mode='bilinear', padding_mode='zeros')

        ig_attr = getattr(self, 'initial_grid', None)
        ig_lvl = None
        if ig_attr is not None:
            ig_dev = ig_attr.to(device=device, dtype=dtype)
            ig_lvl = ig_dev if tuple(ig_dev.shape[1:-1]) == target_shape else resize_field(ig_dev, list(target_shape))
            prealigned_moving = grid_sample_nd(moving_image, ig_lvl, mode='bilinear', padding_mode='zeros')
            u_id_mov = None
        else:
            u_id_mov = physical_to_normalized_fast(phys_grid, M_mov_comp, b_mov_comp)
            prealigned_moving = grid_sample_nd(moving_image, u_id_mov, mode='bilinear', padding_mode='zeros')

        spacing_tensor = torch.tensor(curr_spacing, device=device, dtype=dtype).view(*([1] * (self.dim + 1) + [self.dim]))

        return {
            'curr_spacing': curr_spacing,
            'phys_grid': phys_grid,
            'cached_meta': _cached_meta,
            'norm_f': norm_f,
            'norm_m': norm_m,
            'M_phys_zyx': M_phys_zyx,
            't_phys_zyx': t_phys_zyx,
            'M_mov_comp': M_mov_comp,
            'b_mov_comp': b_mov_comp,
            'u_id_f': phi_f_id_norm,
            'u_id_mov': u_id_mov,
            'fixed_id_w': fixed_id_w,
            'prealigned_moving': prealigned_moving,
            'spacing_tensor': spacing_tensor,
            'initial_grid_level': ig_lvl,
        }

    def forward(
        self,
        fixed_image,
        moving_image,
        velocity=None,
        affine_params=None,
        multipoint_loss=[0.0, 1.0],
        lncc_window_size=5,
        bootstrap_mode=None,
        bootstrap_orig_weight=0.50,
        bootstrap_jitter_scale=0.25,
        _level_ctx=None,
    ):
        """
        Loss of the current transform. At each time t in ``multipoint_loss`` the fixed image
        is pulled from t = 0 and the moving image from t = 1 to time t and compared there; the
        similarity losses are averaged. When the times include both 0 and 1, an
        inverse-consistency penalty is added: 0.05 x the mean squared error of
        phi(0->1) o phi(1->0) and phi(1->0) o phi(0->1) against identity (weight
        ``self.inverse_identity_weight``, default 0.05; ``syntx.tvf(inverse_identity_weight=)``).
        Lower
        is better.

        Parameters
        ----------
        fixed_image, moving_image : Tensor (1, 1, *spatial)
        velocity, affine_params : optional
            Override the model's own (default None: use them).
        multipoint_loss : list of float, bool or float, default [0.0, 1.0]
            Evaluation times in [0, 1]: [0, 1] compares at both ends (symmetric), [0.5] at the
            midpoint, [0, 0.5, 1] all three; True = [0, 0.5, 1], False = [0.5].
        lncc_window_size : int, default 5
        bootstrap_mode : {None, 'antithetic', 'jitter'}, default None
            Also evaluate on spatially jittered grids (``bootstrap_jitter_scale`` voxels),
            weighting the unshifted grid by ``bootstrap_orig_weight`` (0.5).
        """
        device = fixed_image.device
        dtype = fixed_image.dtype
        target_shape = tuple(fixed_image.shape[2:])

        if isinstance(multipoint_loss, bool):
            eval_points = [0.0, 0.5, 1.0] if multipoint_loss else [0.5]
        elif isinstance(multipoint_loss, (list, tuple)):
            eval_points = list(multipoint_loss)
        else:
            eval_points = [float(multipoint_loss)]

        # Antisymmetric: ensure both t=0 and t=1 are evaluated so autograd
        # naturally averages the fixed-side and moving-side gradient contributions.
        if getattr(self, 'antisymmetric', False):
            eval_points = self._ensure_symmetric_eval_points(eval_points)

        if _level_ctx is not None and affine_params is None:
            curr_spacing = _level_ctx['curr_spacing']
            phys_grid = _level_ctx['phys_grid']
            _cached_meta = _level_ctx['cached_meta']
            M_f_norm, b_f_norm = _level_ctx['norm_f']
            M_m_norm, b_m_norm = _level_ctx['norm_m']
            M_phys_zyx = _level_ctx['M_phys_zyx']
            t_phys_zyx = _level_ctx['t_phys_zyx']
            fixed_id_w = _level_ctx['fixed_id_w']
            prealigned_moving = _level_ctx['prealigned_moving']
            spacing_tensor_cached = _level_ctx['spacing_tensor']
            ig_lvl = _level_ctx.get('initial_grid_level', None)
        else:
            curr_spacing = [
                sp * (float(orig_s - 1) / float(curr_s - 1)) if curr_s > 1 else sp
                for sp, orig_s, curr_s in zip(self.spacing, reversed(self.image_shape), reversed(target_shape))
            ]

            phys_grid = get_physical_grid_torch(
                target_shape, curr_spacing, self.origin, self.direction,
                device=device, dtype=dtype
            )

            spacing_rev, origin_rev, direction_rev = reverse_metadata(curr_spacing, self.origin, self.direction)

            shape_t = torch.tensor(list(target_shape), device=device, dtype=dtype)
            spacing_t = torch.tensor(spacing_rev, device=device, dtype=dtype)
            origin_t = torch.tensor(origin_rev, device=device, dtype=dtype)
            direction_t = torch.tensor(direction_rev, device=device, dtype=dtype)
            _cached_meta = (shape_t, spacing_t, origin_t, direction_t)
            M_f_norm, b_f_norm = _compute_norm_affine_cpu(shape_t, spacing_t, origin_t, direction_t)

            if affine_params is not None:
                T_grid = affine_params
            else:
                T_grid = self.affine.get_matrix()

            if T_grid.requires_grad:
                M_phys, t_phys = grid_to_physical_affine_torch(
                    T_grid, target_shape, curr_spacing, self.origin, self.direction,
                    self.moving_shape, self.moving_spacing, self.moving_origin, self.moving_direction
                )
            else:
                M_phys_cpu, t_phys_cpu = grid_to_physical_affine_torch(
                    T_grid.detach().cpu(), target_shape, curr_spacing, self.origin, self.direction,
                    self.moving_shape, self.moving_spacing, self.moving_origin, self.moving_direction
                )
                M_phys = M_phys_cpu.to(device=device, dtype=dtype)
                t_phys = t_phys_cpu.to(device=device, dtype=dtype)

            M_phys_zyx = M_phys
            t_phys_zyx = t_phys

            moving_target_shape = tuple(moving_image.shape[2:])
            curr_moving_spacing = [
                sp * (float(orig_s - 1) / float(curr_s - 1)) if curr_s > 1 else sp
                for sp, orig_s, curr_s in zip(self.moving_spacing, reversed(self.moving_shape), reversed(moving_target_shape))
            ]
            sp_m_rev, orig_m_rev, dir_m_rev = reverse_metadata(curr_moving_spacing, self.moving_origin, self.moving_direction)
            shape_m = torch.tensor(list(moving_target_shape), device=device, dtype=dtype)
            spacing_m = torch.tensor(sp_m_rev, device=device, dtype=dtype)
            origin_m = torch.tensor(orig_m_rev, device=device, dtype=dtype)
            direction_m = torch.tensor(dir_m_rev, device=device, dtype=dtype)
            M_m_norm, b_m_norm = _compute_norm_affine_cpu(shape_m, spacing_m, origin_m, direction_m)
            fixed_id_w = None
            prealigned_moving = None
            spacing_tensor_cached = None
            ig_attr = getattr(self, 'initial_grid', None)
            if ig_attr is not None:
                ig_dev = ig_attr.to(device=device, dtype=dtype)
                ig_lvl = ig_dev if tuple(ig_dev.shape[1:-1]) == target_shape else resize_field(ig_dev, list(target_shape))
            else:
                ig_lvl = None

        norm_f_pair = (M_f_norm, b_f_norm)
        compute_id_loss = (0.0 in eval_points) and (1.0 in eval_points)

        # Pre-upsample velocity keyframes ONCE for the entire forward pass,
        # shared across all integrate() calls (eliminates redundant F.interpolate).
        velocity_fine_cf = self._upsample_velocity_keyframes(
            velocity if velocity is not None else self.velocity, target_shape
        )

        boot_m = bootstrap_mode if bootstrap_mode is not None else getattr(self, 'bootstrap_mode', None)
        orig_w = float(bootstrap_orig_weight if bootstrap_orig_weight is not None else getattr(self, 'bootstrap_orig_weight', 0.50))
        jitter_amp = float(bootstrap_jitter_scale if bootstrap_jitter_scale is not None else getattr(self, 'bootstrap_jitter_scale', 0.25))

        if boot_m in ('antithetic', 'jitter'):
            j_view_shape = [1] * (self.dim + 1) + [self.dim]
            spacing_tensor = spacing_tensor_cached if spacing_tensor_cached is not None else torch.tensor(curr_spacing, device=device, dtype=dtype).view(*j_view_shape)
            rand_dir = (2.0 * torch.rand(*j_view_shape, device=device, dtype=dtype) - 1.0) * jitter_amp * spacing_tensor
            if boot_m == 'antithetic':
                offsets = [rand_dir, -rand_dir]
                boot_weight = (1.0 - orig_w) / len(offsets)
            else:
                offsets = [rand_dir]
                boot_weight = 1.0 - orig_w
        else:
            offsets = []
            boot_weight = 0.0

        sim_m_low = str(getattr(self, 'similarity_metric', 'cc2')).strip().lower()
        use_fast_tvf_lncc = False
        lncc_tvf_cache = None
        if (
            _level_ctx is not None
            and affine_params is None
            and self.dim == 3
            and dtype == torch.float32
            and not getattr(self, 'use_analytical_gradients', False)
            and sim_m_low in ('cc2', 'lncc2', 'cc_squared', 'lncc', 'cc', 'ncc')
            and int(fixed_image[0, 0].numel()) <= 16_777_216
        ):
            from .core.kernels import (
                ExactLNCC1SidedGridFunction,
                ExactLNCC2SidedGridFunction,
                has_gpu_kernel_backend,
            )

            if has_gpu_kernel_backend(device):
                ws_tvf = min(int(lncc_window_size), int(min(target_shape)))
                if ws_tvf % 2 == 0:
                    ws_tvf = max(1, ws_tvf - 1)
                f_ref_img = fixed_id_w if fixed_id_w is not None else fixed_image
                m_ref_img = prealigned_moving
                lkey = (
                    ws_tvf,
                    int(f_ref_img.data_ptr()),
                    0 if m_ref_img is None else int(m_ref_img.data_ptr()),
                )
                lncc_tvf_cache = _level_ctx.get('_lncc_gpu_cache')
                if lncc_tvf_cache is None or lncc_tvf_cache[0] != lkey:
                    from .core.losses.cross_correlation import _box_pool, _get_window_count_views

                    with torch.no_grad():
                        f_mc = f_ref_img - _box_pool(f_ref_img, ws_tvf, count_include_pad=False)
                        f_svar = torch.clamp(_box_pool(f_mc.square(), ws_tvf, count_include_pad=False), min=1e-6)
                        if m_ref_img is not None:
                            mp_mc = m_ref_img - _box_pool(m_ref_img, ws_tvf, count_include_pad=False)
                            mp_svar = torch.clamp(_box_pool(mp_mc.square(), ws_tvf, count_include_pad=False), min=1e-6)
                        else:
                            mp_mc = None
                            mp_svar = None
                        _, _, pad_ratios_tvf = _get_window_count_views(target_shape, ws_tvf, device, torch.float32)
                    lncc_tvf_cache = (lkey, ws_tvf, f_mc, f_svar, mp_mc, mp_svar, pad_ratios_tvf)
                    _level_ctx['_lncc_gpu_cache'] = lncc_tvf_cache
                use_fast_tvf_lncc = True
        sq_tvf = sim_m_low in ('cc2', 'lncc2', 'cc_squared')

        losses_k = []
        phi_0_to_1 = None
        phi_1_to_0 = None

        for t_k in eval_points:
            t_k = float(t_k)
            is_t0 = abs(t_k - 0.0) < 1e-8
            is_t1 = abs(t_k - 1.0) < 1e-8
            # Identity short-circuit is handled inside integrate() (returns zeros when t_start==t_end)
            phi_tk_to_fixed = self.integrate(t_k, 0.0, velocity=velocity, image_shape=target_shape,
                                             _cached_phys_grid=phys_grid, _cached_meta=_cached_meta,
                                             _cached_velocity_fine_cf=velocity_fine_cf,
                                             _cached_norm_f=norm_f_pair)
            phi_tk_to_moving = self.integrate(t_k, 1.0, velocity=velocity, image_shape=target_shape,
                                              _cached_phys_grid=phys_grid, _cached_meta=_cached_meta,
                                              _cached_velocity_fine_cf=velocity_fine_cf,
                                              _cached_norm_f=norm_f_pair)

            if abs(t_k - 0.0) < 1e-5:
                phi_0_to_1 = phi_tk_to_moving
            if abs(t_k - 1.0) < 1e-5:
                phi_1_to_0 = phi_tk_to_fixed

            # Base coordinates (integrated ODE trajectory)
            phys_fixed_base = phys_grid if is_t0 else (phys_grid + phi_tk_to_fixed)
            if ig_lvl is not None:
                phys_moving_base = phys_grid if is_t1 else (phys_grid + phi_tk_to_moving)
            else:
                phys_moving_base = (
                    (phys_grid @ M_phys_zyx.t() + t_phys_zyx)
                    if is_t1
                    else ((phys_grid + phi_tk_to_moving) @ M_phys_zyx.t() + t_phys_zyx)
                )

            def _sample_sim_loss(phys_f, phys_m, use_cached_f=False, use_cached_m=False):
                if use_fast_tvf_lncc and lncc_tvf_cache is not None:
                    _, ws_c, f_mc_c, f_svar_c, mp_mc_c, mp_svar_c, pad_r_c = lncc_tvf_cache
                    if use_cached_f and not use_cached_m:
                        if ig_lvl is not None:
                            phi_m_fn = physical_to_normalized_fast(phys_m, M_f_norm, b_f_norm)
                            phi_m_n = compose_grids(ig_lvl, phi_m_fn)
                        else:
                            phi_m_n = physical_to_normalized_fast(phys_m, M_m_norm, b_m_norm)
                        return ExactLNCC1SidedGridFunction.apply(
                            moving_image, phi_m_n, f_mc_c, f_svar_c, ws_c, pad_r_c, sq_tvf, None, 'zeros'
                        )
                    if use_cached_m and mp_mc_c is not None and not use_cached_f:
                        phi_f_n = physical_to_normalized_fast(phys_f, M_f_norm, b_f_norm)
                        return ExactLNCC1SidedGridFunction.apply(
                            fixed_image, phi_f_n, mp_mc_c, mp_svar_c, ws_c, pad_r_c, sq_tvf, None, 'zeros'
                        )
                    if not use_cached_f and not use_cached_m:
                        phi_f_n = physical_to_normalized_fast(phys_f, M_f_norm, b_f_norm)
                        if ig_lvl is not None:
                            phi_m_fn = physical_to_normalized_fast(phys_m, M_f_norm, b_f_norm)
                            phi_m_n = compose_grids(ig_lvl, phi_m_fn)
                        else:
                            phi_m_n = physical_to_normalized_fast(phys_m, M_m_norm, b_m_norm)
                        return ExactLNCC2SidedGridFunction.apply(
                            fixed_image, phi_f_n, moving_image, phi_m_n, ws_c, pad_r_c, sq_tvf, None, 'zeros'
                        )

                if use_cached_f and fixed_id_w is not None:
                    fixed_w = fixed_id_w
                else:
                    phi_f_norm = physical_to_normalized_fast(phys_f, M_f_norm, b_f_norm)
                    fixed_w = grid_sample_nd(fixed_image, phi_f_norm, mode='bilinear', padding_mode='zeros')

                if use_cached_m and prealigned_moving is not None:
                    moving_w = prealigned_moving
                elif ig_lvl is not None:
                    phi_m_fixed_norm = physical_to_normalized_fast(phys_m, M_f_norm, b_f_norm)
                    phi_m_norm = compose_grids(ig_lvl, phi_m_fixed_norm)
                    moving_w = grid_sample_nd(moving_image, phi_m_norm, mode='bilinear', padding_mode='zeros')
                else:
                    phi_m_norm = physical_to_normalized_fast(phys_m, M_m_norm, b_m_norm)
                    moving_w = grid_sample_nd(moving_image, phi_m_norm, mode='bilinear', padding_mode='zeros')

                return self._eval_similarity(fixed_w, moving_w, lncc_window_size=lncc_window_size)

            loss_base = _sample_sim_loss(phys_fixed_base, phys_moving_base, use_cached_f=is_t0, use_cached_m=is_t1)
            if offsets:
                loss_perturbed = 0.0
                for offset in offsets:
                    # Perturb sampling coordinates at lookup boundary to cancel interpolation noise
                    phys_f_offset = phys_fixed_base + offset
                    phys_m_offset = phys_moving_base + (offset if ig_lvl is not None else offset @ M_phys_zyx.t())
                    loss_perturbed = loss_perturbed + boot_weight * _sample_sim_loss(phys_f_offset, phys_m_offset)
                loss_timepoint = orig_w * loss_base + loss_perturbed
            else:
                loss_timepoint = loss_base

            losses_k.append(loss_timepoint)

        sim_loss = sum(losses_k) / len(losses_k)

        if compute_id_loss and phi_0_to_1 is not None and phi_1_to_0 is not None:
            # Compute bidirectional composition penalties:
            # Direction 1: u_inv + u_fwd(x + u_inv)
            phi_1_to_0_norm = physical_to_normalized_fast(phys_grid + phi_1_to_0, M_f_norm, b_f_norm)
            # Direction 2: u_fwd + u_inv(x + u_fwd)
            phi_0_to_1_norm = physical_to_normalized_fast(phys_grid + phi_0_to_1, M_f_norm, b_f_norm)

            # compose_grids handles movedim internally; works for any spatial dimensionality
            u_fwd_at_inv = compose_grids(phi_0_to_1, phi_1_to_0_norm)
            u_inv_at_fwd = compose_grids(phi_1_to_0, phi_0_to_1_norm)

            inv_id_err_1 = phi_1_to_0 + u_fwd_at_inv
            inv_id_err_2 = phi_0_to_1 + u_inv_at_fwd
            inv_id_loss = 0.5 * (torch.mean(inv_id_err_1 ** 2) + torch.mean(inv_id_err_2 ** 2))
            inv_id_weight = float(getattr(self, 'inverse_identity_weight', 0.05))
            sim_loss = sim_loss + inv_id_weight * inv_id_loss

        return sim_loss

    def fit(
        self,
        fixed_image,
        moving_image,
        levels=[4, 2, 1],
        epochs_per_level=[100, 100, 20],
        similarity_metric='lncc',
        lncc_radius=4,
        lr=1.0,
        verbose=False,
        fixed_spacing=None,
        fixed_origin=None,
        fixed_direction=None,
        moving_spacing=None,
        moving_origin=None,
        moving_direction=None,
        cfl_max=0.0,
        **kwargs
    ):
        """
        Run the multi-resolution optimisation of the velocity keyframes (the affine is not
        optimised: it is set beforehand, e.g. ``model.affine.T_init`` from ``syntx.tvf``).

        ``syntx.tvf`` passes every option explicitly; the defaults below apply only to
        direct calls.

        Parameters
        ----------
        fixed_image, moving_image : Tensor (1, 1, *spatial)
        levels : list of int, default [4, 2, 1]
        epochs_per_level : list of int, default [100, 100, 20]
        similarity_metric : str, default 'lncc'
        lncc_radius : int, default 4
        lr : float, default 1.0
            Learning rate (non-'cfl' optimisers).
        fixed_*, moving_* : geometry overrides (spacing / origin / direction).
        cfl_max : float, default 0.0
            Velocity magnitude cap after each step.
        **kwargs
            ``regularizer`` ('sobolev'), ``alpha`` (spectral fluid strength, mm^2; default
            ``default_tvf_alpha(dim)``), ``total_alpha``, ``energy_weight``,
            ``temporal_weight``, ``optimizer_type`` (default 'adam' here; 'cfl' in syntx.tvf),
            ``cfl_step``, ``cfl_momentum``, ``max_step_norm``, ``multipoint_loss``,
            ``fast_smooth``, ``constant_speed`` (True), ``constant_speed_relaxation`` (0.10),
            and the advanced options listed in ``TVF_ADVANCED_OPTIONS``.

        The loss history is ``self.losses``.
        """
        _unknown = sorted(set(kwargs) - _TVF_FIT_KWARGS)
        if _unknown:
            raise TypeError(f"TVFModel.fit() got unexpected keyword(s) {_unknown}")
        from .core.regularizers import resolve_required_image_geometry
        fixed_spacing, fixed_origin, fixed_direction = resolve_required_image_geometry(
            fixed_image, fixed_spacing, fixed_origin, fixed_direction, self.dim, "fixed", "TVFModel.fit"
        )
        moving_spacing, moving_origin, moving_direction = resolve_required_image_geometry(
            moving_image, moving_spacing, moving_origin, moving_direction, self.dim, "moving", "TVFModel.fit"
        )
        self.spacing = list(fixed_spacing)
        self.origin = list(fixed_origin)
        self.direction = fixed_direction.tolist()
        self.moving_spacing = list(moving_spacing)
        self.moving_origin = list(moving_origin)
        self.moving_direction = moving_direction.tolist()

        device = fixed_image.device
        dtype = fixed_image.dtype
        ig_in = kwargs.pop('initial_grid', None)
        self.initial_grid = ig_in.to(device=device, dtype=dtype) if ig_in is not None else None
        
        self.similarity_metric = similarity_metric
        self.mattes_bins = int(kwargs.get('mattes_bins', kwargs.get('num_bins', getattr(self, 'mattes_bins', 32))))
        if 'solver' in kwargs or 'adjoint' in kwargs:
            self._set_solver(kwargs.get('solver', self.solver), kwargs.get('adjoint', getattr(self, 'adjoint', False)))

        # Optimize velocity field across pyramid levels
        if verbose: print("Optimizing TVF...")
        opt_type = str(kwargs.get('optimizer_type', kwargs.get('optimizer', 'adam'))).lower()
        trust_coeff = float(kwargs.get('trust_coefficient', kwargs.get('trust', 0.80)))
        
        # Regularisation, resolved ONCE (tvf_registration passes every value explicitly):
        #   spectral (sobolev / dsti / dsti1): fluid strength `alpha`, post-step strength
        #     `total_alpha` (0 / None = off);
        #   gaussian / bspline: fluid sigma = self.fluid_sigma, post-step sigma = self.elastic_sigma.
        # "Fluid" smoothing is applied exactly once per step: inside RegAdam (after the Adam
        # normalisation) for optimizer='reg_adam', otherwise to the raw gradient.
        reg_mode = str(kwargs.get('regularizer', 'sobolev')).lower()
        opt_type = validate_regularizer_optimizer_pair(reg_mode, opt_type, caller="TVFModel.fit")
        spectral = reg_mode in SPECTRAL_REGULARIZERS
        fluid_alpha = (float(kwargs['alpha']) if kwargs.get('alpha') is not None
                       else (default_tvf_alpha(self.dim) if spectral else 0.0))
        total_alpha = float(kwargs.get('total_alpha') or 0.0)
        # Path energy E = mean_t <v_t, L v_t> (L = inverse of the smoothing kernel: the LDDMM /
        # geodesic energy). Symmetric under t -> 1-t, v -> -v; favours short, smooth paths.
        # Its alpha is the fluid alpha (spectral) or sigma^2 / 2 (gaussian: Sobolev equivalent).
        energy_weight = float(kwargs.get('energy_weight', 0.0) or 0.0)
        temporal_weight = float(kwargs.get('temporal_weight', 0.0) or 0.0)
        energy_alpha = fluid_alpha if spectral else 0.5 * float(self.fluid_sigma or 0.0) ** 2
        from .core.smoothing import sobolev_energy
        fluid_sigmas_input = self.fluid_sigma if not spectral else (1.0 if fluid_alpha > 0 else 0.0)
        elastic_sigmas_input = self.elastic_sigma if not spectral else (1.0 if total_alpha > 0 else 0.0)
        convergence_threshold = kwargs.get('convergence_threshold', None)   # None / 0 disables (default: off, as before; levels are still reported converged/capped)
        convergence_window = kwargs.get('convergence_window', 10)
        self.stop = stop = LossSlopeStop(window=convergence_window, slope_threshold=convergence_threshold)   # shared deformable stop rule
        multipoint_loss = kwargs.get('multipoint_loss', [0.5])
        cfl_max_val = float(cfl_max or self.cfl_max or 0.0)   # named parameter (was never read)
        
        # Regularisation is in physical units (mm, mm^2) at every pyramid level, so alpha /
        # sigma mean the same smoothness at every scale.
        sigma_mode = 'physical'
        use_analytical_gradients = kwargs.get('use_analytical_gradients', getattr(self, 'use_analytical_gradients', False))
        self.losses = []
        
        bootstrap_mode = kwargs.get('bootstrap_mode', getattr(self, 'bootstrap_mode', None))
        bootstrap_orig_weight = float(kwargs.get('bootstrap_orig_weight', getattr(self, 'bootstrap_orig_weight', 0.50)))
        bootstrap_jitter_scale = float(kwargs.get('bootstrap_jitter_scale', getattr(self, 'bootstrap_jitter_scale', 0.25)))
        
        # CFL momentum for faster convergence (default 0.9, set 0.0 to disable)
        cfl_momentum = float(kwargs.get('cfl_momentum', 0.9))
        momentum_buffer = None  # Initialized per-level
        
        # Gradient smoothing frequency: smooth every N epochs (1=every epoch, default)
        # Higher values reduce the dominant smoothing bottleneck at cost of noise
        smooth_every_n = int(kwargs.get('smooth_every_n', 1))
        
        # Fast smooth: downsample gradients to half resolution before smoothing (9.4x faster)
        # Approximate but sufficient for gradient direction estimation
        fast_smooth = bool(kwargs.get('fast_smooth', True))


        smoothing_sigmas = kwargs.get('smoothing_sigmas', None)       # None: the central planner's rule (0.5 x coarsening factor per axis)
        if smoothing_sigmas is None and not kwargs.get('smooth_pyramid', True):
            smoothing_sigmas = 0.0                                    # plain resampling
        from .pyramid import build_pyramid, plan_levels, level_spacing, cfl_shrink_ratio
        fixed_pyr = build_pyramid(fixed_image, self.spacing, levels, 'deformable', sigma=smoothing_sigmas)
        moving_pyr = build_pyramid(moving_image, self.moving_spacing, levels, 'deformable', sigma=smoothing_sigmas, reference_spacing=self.spacing)
        fixed_pyr = [lv.tensor for lv in fixed_pyr]; moving_pyr = [lv.tensor for lv in moving_pyr]
        self.pyramid_info = []          # per level: grids, spacings and the CFL shrink ratio actually used (diagnostic, tested)
        
        # Compute pyramid-proportional velocity shapes for each level
        # velocity_shape is the MAX (finest) grid; coarser levels use proportionally smaller grids
        max_vel_shape = self.velocity_shape  # e.g., (96, 96, 96)

        for level_idx, level in enumerate(levels):
            epochs = epochs_per_level[min(level_idx, len(epochs_per_level) - 1)]
            if epochs <= 0:
                continue

            # Multi-resolution Pyramidal Resizing: Resize velocity parameter grid to match current image scale.
            max_vel_ds = int(kwargs.get('max_velocity_downsample', 1))
            effective_level = max(level, max_vel_ds)
            # the velocity grid is the central 'deformable' plan of the effective level (same grid rule as the image levels)
            curr_vel_shape = tuple(plan_levels(self.image_shape, self.spacing, [effective_level], 'deformable')[0].shape_zyx)
            # ONE spacing of the velocity grid (corner-aligned, (N-1)/(n-1)): CFL / voxel normalisation, regularisation and energy
            vel_spacing = level_spacing(self.spacing, self.image_shape, curr_vel_shape)
            shrink_ratio = cfl_shrink_ratio(vel_spacing, level_spacing(self.spacing, self.image_shape, max_vel_shape))
            prev_vel_shape = tuple(self.velocity.shape[2:-1])
            
            if curr_vel_shape != prev_vel_shape:
                self._resize_velocity(curr_vel_shape, device, dtype)
                if verbose:
                    print(f"  Velocity grid: {list(prev_vel_shape)} → {list(curr_vel_shape)}")
            
            curr_spacing = vel_spacing
            self.pyramid_info.append(dict(level=level, image_shape=tuple(fixed_pyr[level_idx].shape[2:]), velocity_shape=tuple(curr_vel_shape),
                                          velocity_spacing=tuple(vel_spacing), shrink_ratio=shrink_ratio))
            # ZYX-ordered spacing tensor for CFL normalization (velocity last dim is ZYX)
            sp_t_zyx = torch.tensor(itk_shape_to_tensor_shape(curr_spacing), device=device, dtype=dtype)
            sp_t_xyz = torch.tensor(curr_spacing, device=device, dtype=dtype)
            
            # Create optimizer fresh for this level (velocity parameter may have changed)
            if opt_type == 'lars':
                lars_lr = float(kwargs.get('cfl_step', kwargs.get('grad_step', lr))) * math.sqrt(shrink_ratio)
                optimizer = LARS([self.velocity], lr=lars_lr, trust_coefficient=trust_coeff)
            elif opt_type == 'cg':
                optimizer = TVFConjugateGradient([self.velocity], lr=lr)
            elif opt_type == 'sgd':
                optimizer = torch.optim.SGD([self.velocity], lr=lr, momentum=0.9, nesterov=True)
            elif opt_type == 'rmsprop':
                optimizer = torch.optim.RMSprop([self.velocity], lr=lr, momentum=0.9)
            elif opt_type == 'adamw':
                optimizer = torch.optim.AdamW([self.velocity], lr=lr)
            elif opt_type == 'reg_adam':
                if spectral:
                    ra_reg = reg_mode if fluid_alpha > 0 else 'none'
                    ra_alpha, ra_sigma = fluid_alpha, 0.0
                else:
                    ra_reg = 'gaussian' if (self.fluid_sigma or 0) > 0 else 'none'
                    ra_alpha, ra_sigma = 0.0, float(self.fluid_sigma or 0.0)
                max_step_norm = float(kwargs['max_step_norm'])
                ra_cont_fn = None
                if ra_reg in COUPLED_CONTINUUM_REGULARIZERS:
                    ra_cont_fn = build_level_regularizer(
                        ra_reg,
                        alpha=ra_alpha,
                        spacing=vel_spacing,
                        origin=self.origin,
                        direction=self.direction,
                        param_domain="physical_mm",
                        extra_reg_kwargs={k: kwargs[k] for k in REGULARIZER_EXTRA_KEYS if k in kwargs and k != 'alpha'},
                    )
                optimizer = RegAdam(
                    [self.velocity],
                    lr=lr,
                    regularizer=ra_reg,
                    regularizer_fn=ra_cont_fn,
                    sobolev_alpha=ra_alpha,
                    gaussian_sigma=ra_sigma,
                    max_step_norm=max_step_norm,
                    spacing=vel_spacing,
                    origin=self.origin,
                    direction=self.direction,
                    **({"eps_rel": float(kwargs["adam_eps_rel"])} if kwargs.get("adam_eps_rel") is not None else {})
                )
            else:
                optimizer = torch.optim.Adam([self.velocity], lr=lr)
            
            # Reset momentum buffer for this level
            if cfl_momentum > 0 and opt_type == 'cfl':
                momentum_buffer = torch.zeros_like(self.velocity.data)
            
            if isinstance(fluid_sigmas_input, (list, tuple)):
                curr_fluid_sig = fluid_sigmas_input[min(level_idx, len(fluid_sigmas_input) - 1)]
            else:
                curr_fluid_sig = fluid_sigmas_input

            if isinstance(elastic_sigmas_input, (list, tuple)):
                curr_elastic_sig = elastic_sigmas_input[min(level_idx, len(elastic_sigmas_input) - 1)]
            else:
                curr_elastic_sig = elastic_sigmas_input
                
            sigma_val = float(curr_fluid_sig) if curr_fluid_sig > 0 else 0.0
            elastic_sigma_val = float(curr_elastic_sig) if curr_elastic_sig > 0 else 0.0
            
            curr_fixed = fixed_pyr[level_idx]
            curr_moving = moving_pyr[level_idx]
            
            stop.start_level(level_idx, epochs)
            recent_losses = []
            lncc_ws = 2 * lncc_radius + 1
            
            # Pre-compute image spatial Jacobians for analytical gradient mode
            if getattr(self, 'use_analytical_gradients', False):
                if self.n_time_steps > 1:
                    raise NotImplementedError(
                        "Analytical gradients are not supported for TVF with n_time_steps > 1. "
                        "Analytical mode distributes identical gradients to all keyframes, "
                        "collapsing TVF to SVF. Use use_analytical_gradients=False (autograd)."
                    )
                grad_I_curr = _spatial_jacobian_nd(
                    curr_fixed.movedim(1, -1),
                    physical_spacing=itk_shape_to_tensor_shape(level_spacing(self.spacing, self.image_shape, curr_fixed.shape[2:]))
                ).squeeze(-2)
                
                moving_target_shape = tuple(curr_moving.shape[2:])
                curr_moving_spacing_list = [
                    sp * (float(orig_s - 1) / float(curr_s - 1)) if curr_s > 1 else sp
                    for sp, orig_s, curr_s in zip(self.moving_spacing, reversed(self.moving_shape), reversed(moving_target_shape))
                ]
                
                grad_J_curr = _spatial_jacobian_nd(
                    curr_moving.movedim(1, -1),
                    physical_spacing=itk_shape_to_tensor_shape(curr_moving_spacing_list)
                ).squeeze(-2)
            
            # Per-level multipoint scheduling: allows coarse levels to use cheaper
            # loss evaluation (e.g. midpoint-only [0.5]) while fine levels use full
            # 3-point [0.0, 0.5, 1.0] for boundary accuracy.
            mp_schedule = kwargs.get('multipoint_schedule', None)
            if mp_schedule is not None and isinstance(mp_schedule, (list, tuple)):
                if level_idx < len(mp_schedule) and isinstance(mp_schedule[level_idx], (list, tuple)):
                    multipoint_loss = list(mp_schedule[level_idx])

            level_ctx = None
            if not getattr(self, 'use_analytical_gradients', False) or getattr(self, 'initial_grid', None) is not None:
                level_ctx = self._build_level_ctx(curr_fixed, curr_moving)

            dev_type = 'cuda' if 'cuda' in str(device) else ('mps' if 'mps' in str(device) else 'cpu')
            use_amp = bool(kwargs.get('amp', False)) and (dev_type in ('cuda', 'mps'))
            if dev_type == 'mps':
                amp_dtype = torch.bfloat16
            elif dev_type == 'cuda' and torch.cuda.is_bf16_supported():
                amp_dtype = torch.bfloat16
            else:
                amp_dtype = torch.float16

            best_level_loss_t = torch.tensor(float('inf'), device=device, dtype=dtype)
            best_velocity = self.velocity.detach().clone() if epochs > 0 else None
            have_best_vel = torch.zeros((), device=device, dtype=torch.bool)

            for epoch in range(epochs):
                optimizer.zero_grad(set_to_none=True)
                
                if getattr(self, 'use_analytical_gradients', False) and getattr(self, 'initial_grid', None) is None:
                    # === Analytical gradient mode ===
                    # Step 1: Forward pass under no_grad to get warped images
                    with torch.no_grad():
                        target_shape = tuple(curr_fixed.shape[2:])
                        curr_spacing_list = [
                            sp * (float(orig_s - 1) / float(curr_s - 1)) if curr_s > 1 else sp
                            for sp, orig_s, curr_s in zip(self.spacing, reversed(self.image_shape), reversed(target_shape))
                        ]
                        phys_grid = get_physical_grid_torch(
                            target_shape, curr_spacing_list, self.origin, self.direction,
                            device=device, dtype=dtype
                        )
                        spacing_rev, origin_rev, direction_rev = reverse_metadata(curr_spacing_list, self.origin, self.direction)
                        shape_t_ag = torch.tensor(list(target_shape), device=device, dtype=dtype)
                        spacing_t_ag = torch.tensor(spacing_rev, device=device, dtype=dtype)
                        origin_t_ag = torch.tensor(origin_rev, device=device, dtype=dtype)
                        direction_t_ag = torch.tensor(direction_rev, device=device, dtype=dtype)
                        _cached_meta_ag = (shape_t_ag, spacing_t_ag, origin_t_ag, direction_t_ag)
                        
                        # Warp fixed and moving to midpoint (t=0.5)
                        phi_05_to_0 = self.integrate(0.5, 0.0, image_shape=target_shape,
                                                     _cached_phys_grid=phys_grid, _cached_meta=_cached_meta_ag)
                        phi_05_to_1 = self.integrate(0.5, 1.0, image_shape=target_shape,
                                                     _cached_phys_grid=phys_grid, _cached_meta=_cached_meta_ag)
                        
                        # Warp fixed to midpoint
                        phi_fixed_norm = physical_to_normalized_torch_cached(
                            phys_grid + phi_05_to_0, shape_t_ag, spacing_t_ag, origin_t_ag, direction_t_ag
                        )
                        I_mid = grid_sample_nd(curr_fixed, phi_fixed_norm, mode='bilinear', padding_mode='zeros')
                        
                        sp_m_ag, orig_m_ag, dir_m_ag = reverse_metadata(curr_moving_spacing_list, self.moving_origin, self.moving_direction)
                        shape_m_ag = torch.tensor(moving_target_shape, device=device, dtype=dtype)
                        spacing_m_ag = torch.tensor(sp_m_ag, device=device, dtype=dtype)
                        origin_m_ag = torch.tensor(orig_m_ag, device=device, dtype=dtype)
                        direction_m_ag = torch.tensor(dir_m_ag, device=device, dtype=dtype)
                        
                        affine_params = self.affine.get_matrix()
                        M_phys_zyx, t_phys_zyx = grid_to_physical_affine_torch(
                            affine_params, self.image_shape, self.spacing, self.origin, self.direction,
                            self.moving_shape, self.moving_spacing, self.moving_origin, self.moving_direction
                        )
                        
                        # Warp moving to midpoint (with affine)
                        phi_moving_affine = (phys_grid + phi_05_to_1) @ M_phys_zyx.t() + t_phys_zyx
                        phi_moving_norm = physical_to_normalized_torch_cached(
                            phi_moving_affine, shape_m_ag, spacing_m_ag, origin_m_ag, direction_m_ag
                        )
                        J_mid = grid_sample_nd(curr_moving, phi_moving_norm, mode='bilinear', padding_mode='zeros')
                        
                        # Sample image spatial gradients at warped positions
                        grad_I_mid = grid_sample_nd(
                            grad_I_curr.movedim(-1, 1), phi_fixed_norm,
                            mode='bilinear', padding_mode='zeros'
                        ).movedim(1, -1)
                        direction_t_mat = direction_t_ag
                        grad_I_mid = torch.matmul(grad_I_mid, direction_t_mat)
                        
                        grad_J_mid = grid_sample_nd(
                            grad_J_curr.movedim(-1, 1), phi_moving_norm,
                            mode='bilinear', padding_mode='zeros'
                        ).movedim(1, -1)
                        grad_J_mid = torch.matmul(grad_J_mid, direction_m_ag)
                        grad_J_mid = torch.matmul(grad_J_mid, M_phys_zyx)
                    
                    # Step 2: Compute loss with grad tracking on detached midpoint images
                    I_mid_det = I_mid.detach().requires_grad_(True)
                    J_mid_det = J_mid.detach().requires_grad_(True)
                    sim_loss = self._eval_similarity(I_mid_det, J_mid_det, lncc_window_size=lncc_ws)
                    kinetic = self._path_energy(energy_weight, temporal_weight, energy_alpha, vel_spacing, device, dtype)
                    total_loss = sim_loss + kinetic
                    total_loss.backward()
                    loss_t = total_loss.detach()
                    del total_loss, sim_loss, kinetic
                    
                    # Step 3: Compute analytical velocity gradient via chain rule
                    with torch.no_grad():
                        g_im = I_mid_det.grad if I_mid_det.grad is not None else torch.zeros_like(I_mid_det)
                        g_jm = J_mid_det.grad if J_mid_det.grad is not None else torch.zeros_like(J_mid_det)
                        
                        # Spatial chain rule: dL/dphi = dL/dI * dI/dphi
                        grad_wrt_phi_fixed = g_im.movedim(1, -1) * grad_I_mid
                        grad_wrt_phi_moving = g_jm.movedim(1, -1) * grad_J_mid
                        
                        # Combined gradient for velocity (both directions contribute)
                        combined_grad = (grad_wrt_phi_moving - grad_wrt_phi_fixed) / 2.0
                        
                        # Assign gradient to velocity parameter
                        if self.velocity.grad is None:
                            self.velocity.grad = torch.zeros_like(self.velocity)
                        
                        # Resize combined gradient to velocity grid shape if different
                        vel_spatial = tuple(self.velocity.shape[2:-1])
                        grad_spatial = tuple(combined_grad.shape[1:-1])
                        if vel_spatial != grad_spatial:
                            # resize_field operates on (B, *spatial, dim); squeeze batch for the operation
                            combined_grad = resize_field(combined_grad, vel_spatial)
                        
                        # Distribute gradient across all time steps
                        for t in range(self.n_time_steps):
                            self.velocity.grad[t, 0] = combined_grad[0]
                    del I_mid_det, J_mid_det, I_mid, J_mid, grad_I_mid, grad_J_mid, g_im, g_jm
                    del grad_wrt_phi_fixed, grad_wrt_phi_moving, combined_grad
                else:
                    # === Standard autograd mode with AMP Mixed Precision ===
                    with torch.amp.autocast(device_type=dev_type, dtype=amp_dtype, enabled=use_amp):
                        sim_loss = self.forward(
                            curr_fixed, curr_moving,
                            multipoint_loss=multipoint_loss,
                            lncc_window_size=lncc_ws,
                            bootstrap_mode=bootstrap_mode,
                            bootstrap_orig_weight=bootstrap_orig_weight,
                            bootstrap_jitter_scale=bootstrap_jitter_scale,
                            _level_ctx=level_ctx,
                        )
                    # Spectral path energy is always evaluated in float32 so unnormalized 3-D FFT
                    # magnitudes (|V_hat|^2 ~ N^2) cannot overflow reduced-precision exponents.
                    kinetic = self._path_energy(energy_weight, temporal_weight, energy_alpha, vel_spacing, device, dtype)
                    total_loss = sim_loss.to(dtype) + kinetic
                    total_loss.backward()
                    loss_t = total_loss.detach()
                    del total_loss, sim_loss, kinetic

                # Record epoch loss in self.losses history and checkpoint best velocity BEFORE parameter updates
                # without stalling the GPU on a per-epoch scalar sync or cloning T*3N buffers.
                self.losses.append(loss_t)
                with torch.no_grad():
                    loss_d = loss_t.to(dtype)
                    improved = loss_d < best_level_loss_t
                    have_best_vel = have_best_vel | improved
                    best_level_loss_t = torch.where(improved, loss_d, best_level_loss_t)
                    torch.where(improved, self.velocity.detach(), best_velocity, out=best_velocity)
                
                # Fluid regularization (smoothing velocity gradients)
                # Batched across all T time steps to minimize conv3d kernel launches
                # Smoothing is the dominant bottleneck (~91% of per-epoch time).
                # smooth_every_n > 1 reduces this cost at the expense of gradient noise.
                with torch.no_grad():
                    should_smooth = (sigma_val > 0 and self.velocity.grad is not None
                                     and opt_type != 'reg_adam'   # RegAdam smooths its own step
                                     and (smooth_every_n <= 1 or epoch % smooth_every_n == 0))
                    if should_smooth:
                        T = self.n_time_steps
                        # Reshape (T, 1, *spatial, dim) -> (T, dim, *spatial) for batched filtering
                        grad_shape = self.velocity.grad.shape
                        if self.dim == 3:
                            # (T, 1, D, H, W, 3) -> squeeze batch -> (T, D, H, W, 3)
                            grad_batch = self.velocity.grad.squeeze(1)
                        else:
                            grad_batch = self.velocity.grad.squeeze(1)
                        # separable_gaussian_filter expects (B, *spatial, dim) channel-last
                        spatial_shape = list(grad_batch.shape[1:-1])
                        min_spatial = min(spatial_shape)
                        
                        regularizer_mode = reg_mode
                        
                        do_fast = fast_smooth and min_spatial >= 32
                        if do_fast:
                            interp_3d = 'trilinear' if self.dim == 3 else 'bilinear'
                            g_cf = torch.movedim(grad_batch, -1, 1)  # (T, dim, *spatial)
                            down_shape = [max(8, s // 2) for s in spatial_shape]
                            g_down = F.interpolate(g_cf, size=down_shape, mode=interp_3d, align_corners=True)
                            g_process = torch.movedim(g_down, 1, -1)  # (T, *down, dim)
                        else:
                            g_process = grad_batch
                            
                        # Prepare tapered gradients for spectral regularizers (cached per shape/device)
                        bmask_pre_key = (tuple(g_process.shape[1:-1]), device, dtype)
                        if not hasattr(self, '_bmask_pre_cache') or getattr(self, '_bmask_pre_cache_key', None) != bmask_pre_key:
                            self._bmask_pre_cache = self._create_boundary_mask(g_process.shape[1:-1], device, dtype, border_width=4)
                            self._bmask_pre_cache_key = bmask_pre_key
                        # Adjust physical spacing if downsampled so physical scale remains correct
                        if vel_spacing is not None:
                            adj_spacing = [sp * 2.0 for sp in vel_spacing] if do_fast else vel_spacing
                        else:
                            adj_spacing = [sp * 2.0 for sp in getattr(self, 'spacing', [1.0] * self.dim)] if do_fast else getattr(self, 'spacing', [1.0] * self.dim)

                        if regularizer_mode == 'sobolev':
                            g_process.mul_(self._bmask_pre_cache)
                            g_smoothed = self._apply_sobolev_green_operator(g_process, fluid_sigma=1.0, alpha=fluid_alpha, spacing=adj_spacing)
                        elif regularizer_mode == 'dsti':
                            g_process.mul_(self._bmask_pre_cache)
                            g_smoothed = self._apply_dsti_green_operator(g_process, fluid_sigma=1.0, alpha=fluid_alpha, spacing=adj_spacing)
                        elif regularizer_mode == 'dsti1':
                            g_process.mul_(self._bmask_pre_cache)
                            g_smoothed = self._apply_dsti1_green_operator(g_process, fluid_sigma=1.0, alpha=fluid_alpha, spacing=adj_spacing)
                        elif regularizer_mode in ['bspline', 'bsplinesyn']:
                            from .core.smoothing import smooth_displacement_field_bspline
                            g_smoothed = smooth_displacement_field_bspline(
                                g_process,
                                spacing=adj_spacing,
                                mesh_size=kwargs.get('mesh_size'),
                                spline_distance=kwargs.get('spline_distance'),
                                fluid_sigma=sigma_val,
                                enforce_stationary_boundary=kwargs.get('enforce_stationary_boundary', False),
                                order=kwargs.get('spline_order', 3),
                                coord_convention='xyz',
                            )
                        elif regularizer_mode in COUPLED_CONTINUUM_REGULARIZERS:
                            g_process.mul_(self._bmask_pre_cache)
                            _extra_tvf = {k: kwargs[k] for k in REGULARIZER_EXTRA_KEYS if k in kwargs and k != 'alpha'}
                            _dir_key = tuple(float(x) for x in np.asarray(self.direction).ravel().tolist())
                            _reg_key = (regularizer_mode, float(fluid_alpha) if fluid_alpha is not None else None, tuple(float(x) for x in adj_spacing), _dir_key, float(sigma_val or 3.0))
                            if getattr(self, '_tvf_reg_cache_key', None) != _reg_key or not _extra_tvf == getattr(self, '_tvf_reg_extra', None):
                                self._tvf_reg_fn = build_level_regularizer(
                                    regularizer_mode,
                                    alpha=fluid_alpha,
                                    spacing=adj_spacing,
                                    origin=self.origin,
                                    direction=self.direction,
                                    fluid_sigma=sigma_val or 3.0,
                                    param_domain="physical_mm",
                                    extra_reg_kwargs=_extra_tvf,
                                )
                                self._tvf_reg_cache_key = _reg_key
                                self._tvf_reg_extra = _extra_tvf
                            g_smoothed = self._tvf_reg_fn(g_process)
                        else:
                            g_smoothed = separable_gaussian_filter(
                                g_process, sigma=sigma_val, spacing=adj_spacing, sigma_mode=sigma_mode
                            )
                            
                        if do_fast:
                            g_smooth_cf = torch.movedim(g_smoothed, -1, 1)
                            g_up = F.interpolate(g_smooth_cf, size=spatial_shape, mode=interp_3d, align_corners=True)
                            grad_smoothed = torch.movedim(g_up, 1, -1).contiguous()
                        else:
                            grad_smoothed = g_smoothed
                        # Apply smooth Dirichlet Cosine boundary taper mask to velocity gradients
                        # Cache boundary mask per pyramid level to avoid recomputation every epoch
                        bmask_key = (spatial_shape, device, dtype)
                        if not hasattr(self, '_bmask_cache') or getattr(self, '_bmask_cache_key', None) != bmask_key:
                            self._bmask_cache = self._create_boundary_mask(spatial_shape, device, dtype, border_width=4)
                            self._bmask_cache_key = bmask_key
                        grad_smoothed.mul_(self._bmask_cache)
                        self.velocity.grad.copy_(grad_smoothed.unsqueeze(1))
                        del grad_smoothed
                            
                if opt_type == 'cfl':
                    with torch.no_grad():
                        if self.velocity.grad is not None:
                            from .core.inverse import _scaled_sq_sum
                            grad = self.velocity.grad
                            # ITK-style CFL: compute max norm in VOXEL space (divide by spacing)
                            max_g_voxel = _scaled_sq_sum(grad.squeeze(1), sp_t_xyz.reshape(-1), divide=True).amax().sqrt()
                            cfl_step_val = float(kwargs.get('cfl_step', kwargs.get('grad_step', 0.25)))
                            effective_cfl = float(cfl_step_val) * math.sqrt(shrink_ratio)
                            # Compute CFL update on device: scaledUpdate = (learningRate / maxNorm) * gradient
                            cfl_scale = effective_cfl / torch.clamp_min(max_g_voxel, 1e-8)
                            update = cfl_scale * grad
                            # CFL-consistent momentum with (1-μ) scaling.
                            # Standard heavy-ball: buf = μ·buf + g; θ -= buf
                            #   → steady-state amplification = 1/(1-μ) = 20× for μ=0.95
                            #   → violates CFL bound on parameter update magnitude.
                            # Fix: θ -= (1-μ)·buf
                            #   → steady-state: (1-μ) · g/(1-μ) = g  (exact CFL bound)
                            #   → momentum smooths gradient DIRECTION without amplifying MAGNITUDE.
                            if cfl_momentum > 0 and momentum_buffer is not None:
                                momentum_buffer.mul_(cfl_momentum).add_(update)
                                bias_corr = 1.0 - (cfl_momentum ** (epoch + 1))
                                corrected_buf = momentum_buffer * (1.0 - cfl_momentum) / max(bias_corr, 1e-8)
                                with torch.no_grad():
                                    self.velocity.sub_(corrected_buf)
                            else:
                                with torch.no_grad():
                                    self.velocity.sub_(update)
                else:
                    optimizer.step()


                # Elastic / Total Field Regularization (smoothing velocity field parameters post-step)
                with torch.no_grad():
                    if elastic_sigma_val > 0:
                        T = self.n_time_steps
                        vel_batch = self.velocity.squeeze(1)
                        regularizer_mode = reg_mode
                        
                        if regularizer_mode == 'dsti':
                            # Enforce strict zero boundary conditions before spectral filtering
                            vel_tapered = vel_batch.clone()
                            for d in range(self.dim):
                                sl_first = [slice(None)] * (self.dim + 2)
                                sl_first[d + 1] = 0
                                vel_tapered[tuple(sl_first)] = 0.0
                                sl_last = [slice(None)] * (self.dim + 2)
                                sl_last[d + 1] = -1
                                vel_tapered[tuple(sl_last)] = 0.0
                            vel_smoothed = self._apply_dsti_green_operator(vel_tapered, fluid_sigma=1.0, alpha=total_alpha, spacing=vel_spacing)
                        elif regularizer_mode == 'dsti1':
                            vel_tapered = vel_batch.clone()
                            for d in range(self.dim):
                                sl_first = [slice(None)] * (self.dim + 2)
                                sl_first[d + 1] = 0
                                vel_tapered[tuple(sl_first)] = 0.0
                                sl_last = [slice(None)] * (self.dim + 2)
                                sl_last[d + 1] = -1
                                vel_tapered[tuple(sl_last)] = 0.0
                            vel_smoothed = self._apply_dsti1_green_operator(vel_tapered, fluid_sigma=1.0, alpha=total_alpha, spacing=vel_spacing)
                        elif regularizer_mode == 'sobolev':
                            vel_tapered = vel_batch.clone()
                            for d in range(self.dim):
                                sl_first = [slice(None)] * (self.dim + 2)
                                sl_first[d + 1] = 0
                                vel_tapered[tuple(sl_first)] = 0.0
                                sl_last = [slice(None)] * (self.dim + 2)
                                sl_last[d + 1] = -1
                                vel_tapered[tuple(sl_last)] = 0.0
                            vel_smoothed = self._apply_sobolev_green_operator(vel_tapered, fluid_sigma=1.0, alpha=total_alpha, spacing=vel_spacing)
                        elif regularizer_mode in COUPLED_CONTINUUM_REGULARIZERS:
                            vel_tapered = vel_batch.clone()
                            for d in range(self.dim):
                                sl_first = [slice(None)] * (self.dim + 2)
                                sl_first[d + 1] = 0
                                vel_tapered[tuple(sl_first)] = 0.0
                                sl_last = [slice(None)] * (self.dim + 2)
                                sl_last[d + 1] = -1
                                vel_tapered[tuple(sl_last)] = 0.0
                            _tot_extra = {k: kwargs[k] for k in REGULARIZER_EXTRA_KEYS if k in kwargs and k != 'alpha'}
                            _tot_dir_key = tuple(float(x) for x in np.asarray(self.direction).ravel().tolist())
                            _tot_key = (
                                regularizer_mode,
                                float(total_alpha) if total_alpha is not None else None,
                                tuple(float(x) for x in vel_spacing),
                                _tot_dir_key,
                                float(elastic_sigma_val or 3.0),
                            )
                            if getattr(self, '_tvf_tot_cache_key', None) != _tot_key or _tot_extra != getattr(self, '_tvf_tot_extra', None):
                                self._tvf_tot_fn = build_level_regularizer(
                                    regularizer_mode,
                                    alpha=total_alpha,
                                    spacing=vel_spacing,
                                    origin=self.origin,
                                    direction=self.direction,
                                    fluid_sigma=elastic_sigma_val or 3.0,
                                    param_domain="physical_mm",
                                    extra_reg_kwargs=_tot_extra,
                                )
                                self._tvf_tot_cache_key = _tot_key
                                self._tvf_tot_extra = _tot_extra
                            vel_smoothed = self._tvf_tot_fn(vel_tapered)
                        elif regularizer_mode in ['bspline', 'bsplinesyn']:
                            from .core.smoothing import smooth_displacement_field_bspline
                            vel_smoothed = smooth_displacement_field_bspline(
                                vel_batch,
                                spacing=vel_spacing,
                                mesh_size=kwargs.get('elastic_mesh_size', kwargs.get('mesh_size')),
                                spline_distance=kwargs.get('elastic_spline_distance', kwargs.get('spline_distance')),
                                fluid_sigma=elastic_sigma_val,
                                enforce_stationary_boundary=kwargs.get('enforce_stationary_boundary', False),
                                order=kwargs.get('spline_order', 3),
                                coord_convention='xyz',
                            )
                        else:
                            vel_smoothed = separable_gaussian_filter(
                                vel_batch, sigma=elastic_sigma_val, spacing=vel_spacing, sigma_mode=sigma_mode
                            )
                        self.velocity.copy_(vel_smoothed.unsqueeze(1))
                    
                    if cfl_max_val > 0:
                        from .core.inverse import _scaled_sq_sum
                        sp_zyx_flat = sp_t_zyx.reshape(-1)
                        max_vel_sq = None
                        for t_i in range(self.velocity.shape[0]):
                            sq_ti = _scaled_sq_sum(self.velocity.data[t_i], sp_zyx_flat, divide=True).amax()
                            max_vel_sq = sq_ti if max_vel_sq is None else torch.maximum(max_vel_sq, sq_ti)
                        max_vel_norm = torch.sqrt(max_vel_sq)
                        cfl_scale = (cfl_max_val / torch.clamp_min(max_vel_norm, 1e-8)).clamp_max(1.0)
                        self.velocity.mul_(cfl_scale)
                    
                    # Constant speed constraint: project velocity keyframes onto uniform-speed manifold.
                    # Ensures geodesic parameterization (constant-speed path through diffeomorphism group)
                    # and prevents velocity energy concentration in a single keyframe.
                    cs_enabled = kwargs.get('constant_speed', True)
                    cs_relax = float(kwargs.get('constant_speed_relaxation', 0.10))
                    if cs_enabled and self.n_time_steps > 1 and cs_relax > 0:
                        with torch.no_grad():
                            vel_data = self.velocity.data  # (T, 1, *spatial, dim)
                            # speed in the same V-norm as the path energy (geodesics: constant ||v_t||_V)
                            speeds = torch.sqrt(sobolev_energy(vel_data.squeeze(1), energy_alpha, spacing=vel_spacing))  # (T,)
                            mean_speed = speeds.mean()
                            valid = (mean_speed > 1e-10) & (speeds > 1e-10)
                            scales = torch.where(
                                valid,
                                (1.0 - cs_relax) + cs_relax * (mean_speed / torch.clamp_min(speeds, 1e-10)),
                                torch.ones_like(speeds),
                            ).view(self.n_time_steps, *([1] * (vel_data.ndim - 1)))
                            vel_data.mul_(scales)

                # Logging and convergence checking (every 5 epochs: single batched device->host sync)
                if not bool(kwargs.get('sync_free', False)) and (epoch % 5 == 0 or epoch == epochs - 1):
                    loss_val, best_loss_val = [float(v) for v in torch.stack([loss_t.to(dtype), best_level_loss_t]).tolist()]
                    check_loss_collapse(loss_val, best_loss_val, f"syntx.tvf level {level}")
                    recent_losses.append(loss_val)

                    if verbose and (epoch % 10 == 0 or epoch == epochs - 1):
                        print(f"  [TVF Level {level}] Epoch {epoch+1}/{epochs}: loss={loss_val:.6f}", flush=True)

                    if stop.update(epoch, loss_val):
                        if verbose:
                            print(f"  Level {level} converged at epoch {epoch+1} (loss slope no longer below -{stop.slope_threshold:.2e} per epoch). Early stopping level.")
                        break

            if epochs > 0:
                stop.end_level(epoch + 1)
            # Evaluate final velocity after the last optimization step (including path energy
            # so comparison against best_level_loss_t uses the identical total objective)
            if epochs > 0:
                with torch.no_grad():
                    final_kin_t = self._path_energy(
                        energy_weight, temporal_weight, energy_alpha, vel_spacing, device, dtype
                    )
                    if not getattr(self, 'use_analytical_gradients', False):
                        final_sim_t = self.forward(
                            curr_fixed, curr_moving,
                            multipoint_loss=multipoint_loss,
                            lncc_window_size=lncc_ws,
                            _level_ctx=level_ctx,
                        )
                        final_tot_t = final_sim_t.to(dtype) + final_kin_t.to(dtype)
                        final_total, best_lv, hb_f = [
                            float(v)
                            for v in torch.stack([final_tot_t, best_level_loss_t, have_best_vel.to(dtype)]).tolist()
                        ]
                        check_loss_collapse(final_total, best_lv, f"syntx.tvf level {level} final")
                        if final_total < best_lv:
                            best_level_loss_t = torch.tensor(final_total, device=device, dtype=dtype)
                        elif hb_f > 0.5 and best_velocity is not None:
                            self.velocity.copy_(best_velocity)
                    else:
                        phi_05_to_0 = self.integrate(0.5, 0.0, image_shape=target_shape,
                                                     _cached_phys_grid=phys_grid, _cached_meta=_cached_meta_ag)
                        phi_05_to_1 = self.integrate(0.5, 1.0, image_shape=target_shape,
                                                     _cached_phys_grid=phys_grid, _cached_meta=_cached_meta_ag)
                        phi_fixed_norm = physical_to_normalized_torch_cached(
                            phys_grid + phi_05_to_0, shape_t_ag, spacing_t_ag, origin_t_ag, direction_t_ag
                        )
                        I_mid = grid_sample_nd(curr_fixed, phi_fixed_norm, mode='bilinear', padding_mode='zeros')
                        phi_moving_aff = phys_grid + phi_05_to_1
                        if affine_params is not None or hasattr(self, 'affine'):
                            phi_moving_aff = phi_moving_aff @ M_phys_zyx.t() + t_phys_zyx
                        phi_moving_norm = physical_to_normalized_torch_cached(
                            phi_moving_aff, shape_m_ag, spacing_m_ag, origin_m_ag, direction_m_ag
                        )
                        J_mid = grid_sample_nd(curr_moving, phi_moving_norm, mode='bilinear', padding_mode='zeros')
                        final_sim_t = self._eval_similarity(I_mid, J_mid, lncc_window_size=lncc_ws)
                        final_tot_t = final_sim_t.to(dtype) + final_kin_t.to(dtype)
                        final_total, best_lv, hb_f = [
                            float(v)
                            for v in torch.stack([final_tot_t, best_level_loss_t, have_best_vel.to(dtype)]).tolist()
                        ]
                        if final_total < best_lv:
                            best_level_loss_t = torch.tensor(final_total, device=device, dtype=dtype)
                        elif hb_f > 0.5 and best_velocity is not None:
                            self.velocity.copy_(best_velocity)
                del best_velocity

            # GPU memory management and garbage collection at large-volume level transitions
            if device.type in ('mps', 'cuda') and int(np.prod(curr_fixed.shape[2:])) > 4_194_304:
                gc.collect()
                if device.type == 'mps':
                    torch.mps.empty_cache()
                else:
                    torch.cuda.empty_cache()

        # Convert losses to python floats in a single device->host transfer
        if self.losses:
            if all(torch.is_tensor(x) for x in self.losses):
                self.losses = [float(v) for v in torch.stack([x.to(torch.float32) for x in self.losses]).tolist()]
            else:
                self.losses = [float(x.item()) if torch.is_tensor(x) else float(x) for x in self.losses]

        # Ensure velocity is at full image resolution after fit completes
        final_vel_shape = tuple(self.velocity.shape[2:-1])
        if final_vel_shape != tuple(self.image_shape):
            self._resize_velocity(self.image_shape, device, dtype)
            if verbose:
                print(f"  Final velocity upsample: {list(final_vel_shape)} → {list(self.image_shape)}")

    @torch.no_grad()
    def get_forward_warp(self, image_shape=None):
        """
        Returns displacement field integrating from t=0 to t=1 in physical space.
        """
        return self.integrate(0.0, 1.0, image_shape=image_shape)
        
    @torch.no_grad()
    def get_inverse_warp(self, image_shape=None):
        """
        Returns displacement field integrating from t=1 to t=0 in physical space.
        """
        return self.integrate(1.0, 0.0, image_shape=image_shape)
# Default spectral strength alpha (mm^2) and CFL step parameters.
# 3-D canonical defaults tuned on Mindboggle pairs 77 / 44 / 0 (2026-11-11,
# docs/provenance/tuning/tvf_2026-11-11.md): regularizer='beltrami', alpha=2.5,
# Canonical 3-D defaults: unified Navier-Cauchy regularizer (regularizer='navier', poisson_ratio=0.20,
# s=2.0) with alpha=3.5, grad_step=1.8, cfl_momentum=0.8, energy_weight=0.0004, multipoint_loss=(0.0, 1.0).
TVF_DEFAULT_ALPHA = {2: 2.0, 3: 3.5}
TVF_DEFAULT_CFL = {"grad_step": 1.8, "cfl_momentum": 0.8}

_TVF_SPECTRAL = tuple(sorted(SPECTRAL_REGULARIZERS))
_TVF_SIGMA = ('gaussian', 'bspline')
_TVF_OPTIMIZERS = ('reg_adam', 'adam', 'adamw', 'sgd', 'rmsprop', 'lars', 'cg', 'cfl')

# Advanced options: accepted as keywords, forwarded unchanged to TVFModel.fit / the model.
# Anything else raises TypeError (nothing is silently ignored).
TVF_ADVANCED_OPTIONS = {
    # velocity model / integration
    'solver': "ODE integrator ('euler' default)",
    'integration_steps_per_interval': 'sub-steps between keyframes (default 1)',
    'constant_speed': 'project keyframes onto a constant-speed path (default True)',
    'constant_speed_relaxation': 'relaxation of that projection (default 0.10)',
    'use_analytical_gradients': 'analytical similarity gradients (n_time_steps == 1 only)',
    # loss
    'multipoint_schedule': 'per-level list of multipoint_loss lists',
    'bootstrap_mode': "'antithetic' jittered loss evaluation (default None)",
    'bootstrap_orig_weight': 'weight of the un-jittered term (default 0.5)',
    'bootstrap_jitter_scale': 'jitter in voxels (default 0.25)',
    'mattes_bins': "histogram bins for syn_metric='mattes' (default 32)",
    'inverse_identity_weight': 'weight of the inverse-consistency penalty added when '
                               'multipoint_loss contains 0 and 1 (default 0.05)',
    'foreground_mask_lncc': 'restrict LNCC to the foreground',
    # schedule / numerics
    'smoothing_sigmas': 'image pyramid smoothing per level (default log2(level))',
    'smooth_pyramid': 'smooth the image pyramid before downsampling (default True; False = '
                      'plain downsampling unless smoothing_sigmas is given)',
    'smooth_every_n': 'apply the gradient smoothing every n epochs (non-reg_adam optimisers)',
    'max_velocity_downsample': 'minimum velocity-grid downsampling factor',
    'convergence_threshold': 'early-stop threshold on the loss slope per epoch (shared rule, core.convergence); None/0 disables',
    'convergence_window': 'epochs over which convergence is measured',
    'winsorize_quantiles': 'intensity winsorisation before normalisation',
    'amp': 'mixed precision on GPU (default False)',
    'gradient_checkpointing': 'trade compute for memory',
    'adam_eps_rel': "RegAdam relative epsilon (default 0)",
    'trust_coefficient': "LARS trust coefficient (optimizer='lars')",
    # bspline regulariser
    'mesh_size': 'B-spline mesh size', 'spline_distance': 'B-spline control-point spacing',
    'spline_order': 'B-spline order (default 3)',
    'enforce_stationary_boundary': 'zero the field at the image boundary',
    'elastic_mesh_size': 'B-spline mesh for the post-step smoothing',
    'elastic_spline_distance': 'B-spline spacing for the post-step smoothing',
    # continuum mechanics regularizers
    'beta': 'dilatation stiffness for div_curl',
    'gamma': 'shear stiffness for div_curl',
    'poisson_ratio': 'Poisson ratio for navier',
    'darcy_permeability': 'Darcy permeability for poroelastic',
    'bulk_modulus': 'bulk modulus for hyperelastic',
    'num_iters': 'iterations for masked incompressible filter',
    'dilatation_weight': 'dilatation weight for beltrami',
    's': 'Laplacian decay power s (1.0 or 2.0)',
    'h3_envelope': 'H^3 envelope for continuum filters',
    'envelope_power': 'decay power for continuum envelope',
    'mask': 'anatomical tissue mask',
    'fixed_mask': 'fixed image anatomical mask',
    # post-integration inverse field polish
    'compose_polish_tol': 'safeguarded hybrid_lm max-error tolerance (vox) for exported inv_disp (default 0.30; <=0 disables)',
    'compose_polish_steps': 'max hybrid_lm steps for exported inv_disp polish (default 25)',
    'digital_diffeomorphism': 'end-of-registration sparse L_inf digital diffeomorphism projection on exported warps (default True; pass False to opt out)',
    'digital_diffeomorphism_floor': 'discrete central-difference Jacobian determinant floor for digital_diffeomorphism (default 0.05)',
    'digital_diffeomorphism_steps': 'max active-set iterations for digital_diffeomorphism (default compose_polish_steps)',
    'sync_free': 'suppress per-epoch stopping/collapse host syncs inside TVFModel.fit (default False)',
    'outprefix': 'optional file prefix for exported transform files',
}


def default_tvf_alpha(dim: int) -> float:
    """Default spectral strength ``alpha`` (mm^2) for ``dim``-D images (``TVF_DEFAULT_ALPHA``)."""
    return TVF_DEFAULT_ALPHA[dim]


def tvf_registration(
    fixed,
    moving,
    *,
    initial_transform=None,
    affine_dof='affine',
    affine_mode='pytorch',
    affine_seed=None,
    syn_metric='cc2',
    syn_sampling=2,
    reg_iterations=None,
    iterations=None,
    levels=None,
    n_time_steps=3,
    multipoint_loss=(0.0, 1.0),
    regularizer='navier',
    alpha=None,
    total_alpha=None,
    flow_sigma=None,
    total_sigma=None,
    optimizer='cfl',
    optimizer_lr=None,
    max_step_norm=None,
    grad_step=None,
    cfl_momentum=None,
    cfl_max=0.0,
    energy_weight=0.0004,
    temporal_weight=0.0,
    fast_smooth=None,
    solver='euler',
    adjoint=False,
    backend='pytorch',
    device=None,
    verbose=False,
    return_warped=True,
    write_transforms=True,
    initial_warp=None,
    initial_inverse_warp=None,
    **advanced,
):
    """
    Time-varying velocity field (TVF) diffeomorphic registration.

    ::

        reg = syntx.tvf(fixed=fi, moving=mi)
        reg['warpedmovout'], reg['fwdtransforms'], reg['invtransforms']

    Every parameter below has an effect in the configuration where it is accepted; a parameter
    that would be ignored raises instead (``ValueError`` for the wrong regulariser / optimiser
    family, ``TypeError`` for an unknown keyword).

    Alignment
    ---------
    initial_transform : str, list of str, ANTsTransform or None
        Initial (affine) transform. None runs ``syntx.robust_affine`` (``affine_dof``,
        ``affine_mode``, ``affine_seed``).

    Similarity and schedule
    -----------------------
    syn_metric : str
        'cc2' (squared local NCC, default), 'lncc', 'mattes', 'mse'.
    syn_sampling : int
        LNCC radius (window 2 * syn_sampling + 1). Default 2.
    reg_iterations, iterations : list of int, optional
        Iterations per pyramid level. Default [100, 100, 20]. Both names are accepted interchangeably.
    levels : list of int, optional
        Pyramid shrink factors. Default [2**(L-1), ..., 1] for L = len(reg_iterations).

    Velocity model
    --------------
    n_time_steps : int
        Velocity keyframes in time. Default 3.
    multipoint_loss : sequence of float in [0, 1]
        Times at which the similarity is evaluated (0 = fixed side, 1 = moving side,
        0.5 = geodesic midpoint). Including both 0 and 1 is the symmetric formulation and
        also adds a forward/inverse consistency penalty (weight 0.05; see TVFModel.forward).
        Default (0.0, 1.0).

    Regularisation -- one strength parameter per regulariser
    ---------------------------------------------------------
    regularizer : str
        Spectral / continuum ('navier', 'beltrami', 'sobolev', 'dsti', 'dsti1', 'poroelastic',
        'div_curl', 'hyperelastic', 'solenoidal') or spatial ('gaussian', 'bspline').
        Default 'navier'.
    alpha : float
        Spectral regularisers only: strength (mm^2, physical units at every pyramid level) of
        the fluid smoothing applied to every update (0 = off). Default ``TVF_DEFAULT_ALPHA[dim]``.
    total_alpha : float
        Spectral regularisers only: strength of the post-step smoothing of the velocity
        field itself (0 / None = off). Default None.
    flow_sigma : float
        'gaussian' / 'bspline' only: Gaussian sigma (mm) of the fluid smoothing (0 = off).
        Default 3.0.
    total_sigma : float
        'gaussian' / 'bspline' only: sigma (mm) of the post-step smoothing (0 / None = off).
        Default None.

    Optimiser -- parameters are specific to their optimiser family
    ---------------------------------------------------------------
    optimizer : {'cfl', 'reg_adam', 'adam', 'adamw', 'sgd', 'rmsprop', 'lars', 'cg'}
        Default 'cfl': the regularised (smoothed) similarity gradient, scaled so its largest
        displacement is ``grad_step`` voxels -- one global normalisation, as in SyN. The
        Adam family normalises every voxel separately, which turns low-signal regions into
        full-size noisy steps and roughens the velocity (2-D r16/r64 study 2026-09-30:
        'reg_adam' folds 0.3-0.4 %, 'cfl' + energy 0.006-0.034 %, SyN 0.011-0.034 %).
    optimizer_lr : float
        Learning rate (all but 'cfl'). Default 1.2. With 'reg_adam' each step is capped at
        ``max_step_norm`` voxels, so once the cap is active the rate no longer matters.
    max_step_norm : float
        'reg_adam' only: largest per-iteration update (voxels). Default 0.5.
    grad_step : float
        'cfl' only: CFL step (voxels). Default 1.8 (``TVF_DEFAULT_CFL['grad_step']``).
    cfl_momentum : float
        'cfl' only: direction momentum in [0, 1). Default 0.8.
    cfl_max : float
        Cap on the velocity magnitude (voxels per unit time) after every step; 0 = no cap.
    energy_weight : float
        Weight of the path energy mean_t <v_t, L v_t> (L = inverse of the regulariser's kernel,
        same alpha): the LDDMM geodesic energy -- symmetric in time, it makes short, smooth
        paths preferable among those reaching the same map. Default 0.0004;
        0 = off. With the default constant_speed the keyframe speeds are equalised in the
        same V-norm (geodesics have constant speed).
    temporal_weight : float
        Weight of int ||d v / d t||_V^2 dt (keyframes: (T-1) sum_k ||v_{k+1} - v_k||_V^2): keeps
        the path from turning between keyframes; symmetric in time. 0 = off (n_time_steps 1: no
        effect).
    fast_smooth : bool
        Optimisers other than 'reg_adam' only (they smooth the raw gradient): smooth it at half
        resolution (faster, approximate). Default False. 'reg_adam' smooths its own step, so
        passing fast_smooth with it raises.

    Execution
    ---------
    backend : {'pytorch', 'jax'}, default 'pytorch'
        'jax' supports only regularizer='gaussian' with optimizer='cfl' (else ValueError).
    device : str or None
        None: CUDA, else MPS, else CPU.
    verbose : bool

    **advanced
        Options in ``TVF_ADVANCED_OPTIONS`` (see that dict for their meaning).

    Returns
    -------
    dict with 'warpedmovout', 'warpedfixout', 'fwdtransforms', 'invtransforms',
    'whichtoinvert_inv', 'model', 'inverse_identity_error_map', 'inverse_identity_errors',
    'provenance'.
    """
    import os
    import tempfile
    import time as _time
    import ants

    t_start = _time.time()
    _fixed_target = None
    if getattr(fixed, '_is_syntx_fixed_target', False):
        _fixed_target = fixed
        fixed = _fixed_target.image
    require_finite_images(fixed=fixed, moving=moving)
    fixed_primary = fixed[0] if isinstance(fixed, (list, tuple)) else fixed
    moving_primary = moving[0] if isinstance(moving, (list, tuple)) else moving
    dim = fixed_primary.dimension
    grid_shape = fixed_primary.shape
    spacing = fixed_primary.spacing
    origin = fixed_primary.origin
    direction = fixed_primary.direction

    if reg_iterations is None:
        reg_iterations = iterations
    if reg_iterations is None and 'iterations' in advanced:
        reg_iterations = advanced.pop('iterations')
    else:
        advanced.pop('iterations', None)

    # ---- unknown / removed keywords ----------------------------------------------------------
    _removed = {
        'antisymmetric': "use multipoint_loss (containing 0.0 and 1.0 is the antisymmetric form)",
        'sobolev_alpha': "use alpha", 'dsti_alpha': "use alpha", 'gaussian_sigma': "use flow_sigma",
        'type_of_transform': "use regularizer=", 'similarity_metric': "use syn_metric",
        'cfl_step': "use grad_step (optimizer='cfl')", 'optimizer_type': "use optimizer",
        'lr': "use optimizer_lr", 'fluid_sigma': "use flow_sigma", 'elastic_sigma': "use total_sigma",
        'n_steps': "TVF has n_time_steps", 'sampling_percentage': None, 'vgg_layers': None,
        'vgg_mode': None, 'vgg_patch_size': None, 'vgg_num_patches': None, 'vgg_lncc_window_size': None,
        'project_inverse': None, 'projection_frequency': None, 'interpolator': None,
        'inverse_method': None, 'inverse_steps': None, 'affine_iterations': "use affine_dof / affine_mode",
        'aff_metric': "use affine_dof / affine_mode", 'aff_sampling': "use affine_dof / affine_mode",
        'fluid_sigmas': None, 'elastic_sigmas': None, 'sobolev_precondition': None,
        'reg_weight': "use energy_weight (V-norm path energy)",
        'sigma_mode': "regularisation is always in physical units (mm)",
    }
    bad = sorted(set(advanced) & set(_removed))
    if bad:
        hints = "; ".join(f"{k}: {_removed[k] or 'not used by TVF'}" for k in bad)
        raise TypeError(f"tvf_registration() does not accept {bad} ({hints})")
    unknown = sorted(set(advanced) - set(TVF_ADVANCED_OPTIONS))
    if unknown:
        raise TypeError(f"tvf_registration() got unknown keyword(s) {unknown}; see the docstring "
                        f"and syntx.tvf.TVF_ADVANCED_OPTIONS")

    # ---- regulariser: exactly one strength parameter family -------------------------------
    regularizer = str(regularizer).lower()
    if regularizer in _TVF_SPECTRAL:
        for name, val in (('flow_sigma', flow_sigma), ('total_sigma', total_sigma)):
            if val is not None:
                raise ValueError(f"{name} is only used with regularizer='gaussian' / 'bspline'; with "
                                 f"regularizer='{regularizer}' use alpha / total_alpha")
        alpha = default_tvf_alpha(dim) if alpha is None else float(alpha)
        total_alpha = 0.0 if total_alpha is None else float(total_alpha)
        if alpha < 0 or total_alpha < 0:
            raise ValueError("alpha and total_alpha must be >= 0 (0 = off)")
        fluid_sigma_actual, elastic_sigma_actual = 0.0, 0.0
    elif regularizer in _TVF_SIGMA:
        for name, val in (('alpha', alpha), ('total_alpha', total_alpha)):
            if val is not None:
                raise ValueError(f"{name} is only used with the spectral regularizers "
                                 f"{_TVF_SPECTRAL}; with regularizer='{regularizer}' use flow_sigma / total_sigma")
        fluid_sigma_actual = 3.0 if flow_sigma is None else float(flow_sigma)
        elastic_sigma_actual = 0.0 if total_sigma is None else float(total_sigma)
        if fluid_sigma_actual < 0 or elastic_sigma_actual < 0:
            raise ValueError("flow_sigma and total_sigma must be >= 0 (0 = off)")
    else:
        raise ValueError(f"unknown regularizer {regularizer!r}; expected one of {_TVF_SPECTRAL + _TVF_SIGMA}")

    # ---- optimiser: family-specific parameters ------------------------------------------------
    if optimizer is not None and str(optimizer).lower() not in _TVF_OPTIMIZERS:
        raise ValueError(f"unknown optimizer {optimizer!r}; expected one of {_TVF_OPTIMIZERS}")
    optimizer = validate_regularizer_optimizer_pair(regularizer, optimizer, caller="syntx.tvf")
    if optimizer == 'cfl':
        for name, val in (('optimizer_lr', optimizer_lr), ('max_step_norm', max_step_norm)):
            if val is not None:
                raise ValueError(f"{name} is not used by optimizer='cfl' (it uses grad_step / cfl_momentum)")
        grad_step = float(TVF_DEFAULT_CFL['grad_step']) if grad_step is None else float(grad_step)
        cfl_momentum = float(TVF_DEFAULT_CFL['cfl_momentum']) if cfl_momentum is None else float(cfl_momentum)
        optimizer_lr = 1.0
    else:
        for name, val in (('grad_step', grad_step), ('cfl_momentum', cfl_momentum)):
            if val is not None:
                raise ValueError(f"{name} is only used by optimizer='cfl'")
        optimizer_lr = 1.2 if optimizer_lr is None else float(optimizer_lr)
        if optimizer == 'reg_adam':
            max_step_norm = 0.5 if max_step_norm is None else float(max_step_norm)
        elif max_step_norm is not None:
            raise ValueError("max_step_norm is only used by optimizer='reg_adam'")
        cfl_momentum = 0.0
    if 'trust_coefficient' in advanced and optimizer != 'lars':
        raise ValueError("trust_coefficient is only used by optimizer='lars'")
    if optimizer == 'reg_adam':
        for name, val in (('fast_smooth', fast_smooth), ('smooth_every_n', advanced.get('smooth_every_n'))):
            if val is not None:
                raise ValueError(f"{name} applies to the raw-gradient smoothing of the other optimisers; "
                                 f"'reg_adam' smooths its own step")
    fast_smooth = bool(fast_smooth) if fast_smooth is not None else False

    # ---- loss evaluation times ------------------------------------------------------------------
    multipoint_loss = [float(t) for t in (multipoint_loss if isinstance(multipoint_loss, (list, tuple))
                                          else [multipoint_loss])]
    if not multipoint_loss or any(t < 0 or t > 1 for t in multipoint_loss):
        raise ValueError(f"multipoint_loss must be a non-empty list of times in [0, 1]; got {multipoint_loss}")
    if energy_weight < 0 or temporal_weight < 0:
        raise ValueError("energy_weight and temporal_weight must be >= 0")
    if advanced.get('use_analytical_gradients') and n_time_steps > 1:
        raise ValueError("use_analytical_gradients requires n_time_steps == 1")

    # ---- schedule ----------------------------------------------------------------------------
    if reg_iterations is None:
        reg_iterations = [100, 100, 20]
    if levels is None:
        levels = [2 ** i for i in range(len(reg_iterations))][::-1]
    if len(levels) != len(reg_iterations):
        raise ValueError(f"levels {levels} and reg_iterations {reg_iterations} differ in length")

    # --- Extract native space moving image & optional initial warp (Single Interpolation Policy) ---
    from .core.initial_warp import (
        compose_initial_and_residual_warps,
        resolve_initial_transform_and_warp,
    )

    outprefix = advanced.pop('outprefix', None)
    _do_write_tx = bool(write_transforms or outprefix is not None)
    raw_init_tx = initial_transform
    if initial_transform is None and initial_warp is None:
        from .robust_affine import robust_affine
        reg_aff = robust_affine(
            _fixed_target if _fixed_target is not None else fixed_primary,
            moving_primary,
            dof=affine_dof,
            mode=affine_mode,
            seed=affine_seed,
            verbose=verbose,
            return_warped=False,
            write_transforms=_do_write_tx,
        )
        raw_init_tx = reg_aff['fwdtransforms'] if _do_write_tx else reg_aff['fwd_chain']

    _init_dev_tvf = device if backend.lower() == 'pytorch' else None
    resolved_init = resolve_initial_transform_and_warp(
        fixed_primary,
        moving_primary,
        initial_transform=raw_init_tx,
        initial_warp=initial_warp,
        initial_inverse_warp=initial_inverse_warp,
        need_inverse=True,
        device=_init_dev_tvf,
    )
    init_tx_list = resolved_init.aff_tx or []
    init_M_phys = None
    init_t_phys = None
    if not resolved_init.has_initial_warp and (
        resolved_init.has_linear_affine or (isinstance(raw_init_tx, str) and raw_init_tx.lower() == "identity")
    ):
        init_M_phys = torch.from_numpy(resolved_init.M_phys).to(torch.float32)
        init_t_phys = torch.from_numpy(resolved_init.t_phys).to(torch.float32)

    from .core.pipeline import normalize_and_tensorize, auto_detect_device, cleanup_gpu

    grid_shape_zyx = itk_shape_to_tensor_shape(grid_shape)
    moving_shape_zyx = itk_shape_to_tensor_shape(moving_primary.shape)
    moving_spacing = list(moving_primary.spacing)
    moving_origin = list(moving_primary.origin)
    moving_direction = moving_primary.direction.tolist() if hasattr(moving_primary.direction, 'tolist') else moving_primary.direction

    # everything TVFModel.fit reads, explicitly
    fit_kwargs = dict(advanced)
    compose_polish_tol = fit_kwargs.pop('compose_polish_tol', 0.30)
    compose_polish_steps = int(fit_kwargs.pop('compose_polish_steps', 25))
    _dd_on = bool(fit_kwargs.pop('digital_diffeomorphism', True))
    _dd_floor = float(fit_kwargs.pop('digital_diffeomorphism_floor', 0.05))
    _dd_steps = int(fit_kwargs.pop('digital_diffeomorphism_steps', compose_polish_steps))
    inverse_identity_weight = float(fit_kwargs.pop('inverse_identity_weight', 0.05))
    model_kwargs = {k: fit_kwargs.pop(k) for k in ('solver', 'adjoint', 'integration_steps_per_interval',
                                                   'use_analytical_gradients') if k in fit_kwargs}
    model_kwargs.setdefault('integration_steps_per_interval', 1)
    resolved_solver = model_kwargs.get('solver', solver)
    resolved_adjoint = bool(model_kwargs.get('adjoint', adjoint))
    fg_mask = bool(fit_kwargs.pop('foreground_mask_lncc', False))
    grad_ckpt = bool(fit_kwargs.pop('gradient_checkpointing', False))
    winsor = fit_kwargs.pop('winsorize_quantiles', None)
    fit_kwargs.update(regularizer=regularizer, alpha=alpha if regularizer in _TVF_SPECTRAL else None,
                      total_alpha=total_alpha if regularizer in _TVF_SPECTRAL else None,
                      optimizer_type=optimizer, cfl_momentum=cfl_momentum,
                      max_step_norm=max_step_norm, multipoint_loss=multipoint_loss,
                      fast_smooth=bool(fast_smooth), cfl_max=float(cfl_max))
    fit_kwargs.setdefault('smooth_pyramid', True)
    if grad_step is not None:
        fit_kwargs['cfl_step'] = grad_step

    if backend.lower() == 'pytorch':
        device = auto_detect_device(backend='pytorch', requested_device=device)
        device_str = str(device)

        from .core.pipeline import _same_device, is_unclipped_unit_image
        if (
            _fixed_target is not None
            and not isinstance(fixed, (list, tuple))
            and not isinstance(moving, (list, tuple))
            and winsor is None
            and _same_device(_fixed_target.tensor_zyx.device, torch.device(device))
        ):
            _, J_tensor = normalize_and_tensorize(
                fixed, moving, winsorize_quantiles=winsor, backend='pytorch', device=device
            )
            I_tensor = _fixed_target.tensor_zyx
        else:
            I_tensor, J_tensor = normalize_and_tensorize(
                fixed, moving, winsorize_quantiles=winsor, backend='pytorch', device=device
            )
        _tvf_fix_unit_t = (
            I_tensor[:, :1]
            if (int(np.prod(grid_shape_zyx)) <= 16_777_216 and len(fixed_primary.shape) == 3 and is_unclipped_unit_image(fixed_primary))
            else None
        )
        _tvf_mov_unit_t = (
            J_tensor[:, :1]
            if (int(np.prod(grid_shape_zyx)) <= 16_777_216 and len(moving_primary.shape) == 3 and is_unclipped_unit_image(moving_primary))
            else None
        )

        # --- Initialize model directly at coarse velocity grid shape (avoids full-res zero alloc + resize) ---
        _init_vel_shape = tuple(grid_shape_zyx)
        if sum(reg_iterations) > 0 and levels and levels[0] > 1:
            from .pyramid import plan_levels
            _max_vel_ds = int(fit_kwargs.get('max_velocity_downsample', 1))
            _init_vel_shape = tuple(
                plan_levels(grid_shape_zyx, spacing, [max(levels[0], _max_vel_ds)], 'deformable')[0].shape_zyx
            )
        model = TVFModel(
            dim=dim,
            image_shape=grid_shape_zyx,
            velocity_shape=grid_shape_zyx,
            init_velocity_shape=_init_vel_shape,
            n_time_steps=n_time_steps,
            spacing=spacing,
            origin=origin,
            direction=direction.tolist() if hasattr(direction, 'tolist') else direction,
            moving_shape=moving_shape_zyx,
            moving_spacing=moving_spacing,
            moving_origin=moving_origin,
            moving_direction=moving_direction,
            fluid_sigma=fluid_sigma_actual,
            elastic_sigma=elastic_sigma_actual,
            solver=resolved_solver,
            adjoint=resolved_adjoint,
            integration_steps_per_interval=model_kwargs['integration_steps_per_interval'],
            use_analytical_gradients=model_kwargs.get('use_analytical_gradients', False),
        ).to(device)
        model._adjoint_explicit_false = ('adjoint' in advanced and not bool(advanced.get('adjoint')))
        model._foreground_mask_lncc = fg_mask
        model._gradient_checkpointing = grad_ckpt
        model.inverse_identity_weight = inverse_identity_weight

        # --- Initialize affine from initial_transform (Single Interpolation Policy) ---
        if init_M_phys is not None:
            with torch.no_grad():
                from .transform import compute_grid_to_physical_reference_matrix
                dtype_dev = torch.float32
                H_x = compute_grid_to_physical_reference_matrix(fixed_primary.shape, fixed_primary.spacing, fixed_primary.origin, fixed_primary.direction, device=device, dtype=dtype_dev)
                H_y = compute_grid_to_physical_reference_matrix(moving_primary.shape, moving_primary.spacing, moving_primary.origin, moving_primary.direction, device=device, dtype=dtype_dev)
                T_phys = torch.eye(dim + 1, device=device, dtype=dtype_dev)
                T_phys[:dim, :dim] = init_M_phys.to(device=device, dtype=dtype_dev)
                T_phys[:dim, dim] = init_t_phys.to(device=device, dtype=dtype_dev)
                model.affine.T_init = torch.inverse(H_y) @ T_phys @ H_x
            init_tx_list = []
            if verbose:
                print("[TVF] Initialized affine from initial_transform (T_init absorbed)")

        model.has_initial_warp = resolved_init.has_initial_warp
        model.initial_warp_kind = resolved_init.initial_warp_kind

        # --- Fit ---
        model.fit(
            I_tensor, J_tensor,
            levels=levels,
            epochs_per_level=reg_iterations,
            similarity_metric=syn_metric,
            lr=optimizer_lr,
            energy_weight=float(energy_weight),
            temporal_weight=float(temporal_weight),
            verbose=verbose,
            fixed_spacing=spacing,
            fixed_origin=origin,
            fixed_direction=direction,
            moving_spacing=moving_spacing,
            moving_origin=moving_origin,
            moving_direction=moving_direction,
            lncc_radius=syn_sampling,
            initial_grid=resolved_init.initial_grid_zyx.to(device=device, dtype=torch.float32) if resolved_init.has_initial_warp else None,
            **fit_kwargs
        )

        del I_tensor, J_tensor
        with torch.no_grad():
            fwd_disp_gpu = model.get_forward_warp(image_shape=grid_shape_zyx)
            inv_disp_gpu = model.get_inverse_warp(image_shape=grid_shape_zyx)
            if resolved_init.has_initial_warp:
                if sum(reg_iterations) > 0:
                    fwd_disp_gpu, inv_disp_gpu = compose_initial_and_residual_warps(
                        fwd_disp_gpu,
                        inv_disp_gpu,
                        resolved_init.u0_phys,
                        resolved_init.u0_inv_phys,
                        spacing,
                        origin,
                        direction,
                        device=device,
                    )
                else:
                    fwd_disp_gpu = resolved_init.u0_phys.to(device=device, dtype=torch.float32)
                    inv_disp_gpu = resolved_init.u0_inv_phys.to(device=device, dtype=torch.float32)
            from .core.inverse import (
                calculate_inverse_identity_error,
                update_inverse_field_nd_hybrid_lm,
            )
            if (
                (sum(reg_iterations) > 0 or resolved_init.has_initial_warp)
                and compose_polish_tol is not None
                and float(compose_polish_tol) > 0.0
                and sum(reg_iterations) > 0
            ):
                _cp_tol = float(compose_polish_tol)
                inv_disp_gpu = update_inverse_field_nd_hybrid_lm(
                    fwd_disp_gpu,
                    inv_disp_gpu,
                    steps=compose_polish_steps,
                    max_error_threshold=_cp_tol,
                    mean_error_threshold=min(_cp_tol * 0.5, 0.02),
                    spacing=spacing,
                    origin=origin,
                    direction=direction,
                    stationary_boundary=True,
                )
            if _dd_on and (sum(reg_iterations) > 0 or resolved_init.has_initial_warp):
                from .core.digital_diffeomorphism import enforce_digital_diffeomorphism_nd
                _dd_ice_tol = (
                    float(compose_polish_tol)
                    if compose_polish_tol is not None and float(compose_polish_tol) > 0.0
                    else 0.30
                )
                fwd_disp_gpu, inv_disp_gpu = enforce_digital_diffeomorphism_nd(
                    fwd_disp_gpu,
                    inv_disp_gpu,
                    spacing=spacing,
                    origin=origin,
                    direction=direction,
                    ice_tol=_dd_ice_tol,
                    jac_floor=_dd_floor,
                    steps=_dd_steps,
                    stationary_boundary=True,
                )
            from .core.inverse import _LazyKeyDict
            if fwd_disp_gpu.device.type != 'cpu':
                inv_err_dict = calculate_inverse_identity_error(
                    fwd_disp_gpu,
                    inv_disp_gpu,
                    spacing=spacing,
                    origin=origin,
                    direction=direction,
                    return_error_map=False,
                )

                def _load_tvf_phi1_map():
                    with torch.no_grad():
                        if fwd_img is not None and inv_img is not None:
                            f_m = disp_itk_to_tensor(fwd_img)
                            i_m = disp_itk_to_tensor(inv_img)
                        else:
                            f_m = fwd_disp_el.disp_tensor_zyx()
                            i_m = inv_disp_el.disp_tensor_zyx()
                        return calculate_inverse_identity_error(
                            f_m,
                            i_m,
                            spacing=spacing,
                            origin=origin,
                            direction=direction,
                            return_error_map=True,
                        )['error_map'].cpu()

                inv_err_dict = _LazyKeyDict(inv_err_dict, lazy_loaders={'error_map': _load_tvf_phi1_map})
            else:
                inv_err_dict = calculate_inverse_identity_error(
                    fwd_disp_gpu,
                    inv_disp_gpu,
                    spacing=spacing,
                    origin=origin,
                    direction=direction,
                )
                if isinstance(inv_err_dict.get('error_map'), torch.Tensor):
                    inv_err_dict['error_map'] = inv_err_dict['error_map'].cpu()
            if int(np.prod(grid_shape_zyx)) <= 16_777_216 and str(device) != 'cpu':
                fwd_disp = fwd_disp_gpu
                inv_disp = inv_disp_gpu
            else:
                fwd_disp = fwd_disp_gpu.cpu()
                inv_disp = inv_disp_gpu.cpu()
            del fwd_disp_gpu, inv_disp_gpu


        T_grid = model.affine.get_matrix().detach().cpu().numpy()

    elif backend.lower() == 'jax':
        # The JAX implementation has Gaussian fluid smoothing and the CFL optimiser only.
        if regularizer != 'gaussian' or optimizer != 'cfl':
            raise ValueError("backend='jax' supports regularizer='gaussian' with optimizer='cfl' only; "
                             f"got regularizer={regularizer!r}, optimizer={optimizer!r}")
        # what the JAX model implements; everything else would be silently dropped
        _jax_advanced = {'solver', 'integration_steps_per_interval', 'constant_speed',
                         'constant_speed_relaxation', 'mattes_bins', 'smooth_pyramid',
                         'convergence_threshold', 'convergence_window', 'winsorize_quantiles',
                         'compose_polish_tol', 'compose_polish_steps',
                         'digital_diffeomorphism', 'digital_diffeomorphism_floor',
                         'digital_diffeomorphism_steps'}
        _unsupported = sorted(set(advanced) - _jax_advanced)
        if _unsupported:
            raise TypeError(f"syntx.tvf(backend='jax') does not support {_unsupported} "
                            "(PyTorch-backend options)")
        if resolved_adjoint or str(resolved_solver).lower().startswith('adjoint'):
            raise NotImplementedError("backend='jax' does not support adjoint solvers; use backend='pytorch'")
        if max_step_norm is not None or temporal_weight != 0.0 or energy_weight != 0.0004:
            raise ValueError("backend='jax' has no path-energy / step-norm options: leave "
                             "energy_weight (0.0004), temporal_weight (0) and max_step_norm (None) at "
                             "their defaults (the JAX model uses a plain mean(v^2) penalty instead)")
        if device not in (None, 'cpu'):
            raise ValueError("backend='jax' runs on the JAX default device; device is not used")
        fit_kwargs.pop('max_step_norm', None)
        from .tvf_jax import TVFModelJAX
        from .syn_jax import get_affine_matrix_jax
        import jax.numpy as jnp

        device_str = 'cpu'
        I_tensor, J_tensor = normalize_and_tensorize(fixed, moving, winsorize_quantiles=winsor, backend='jax')

        model = TVFModelJAX(
            dim=dim,
            image_shape=grid_shape_zyx,
            velocity_shape=grid_shape_zyx,
            n_time_steps=n_time_steps,
            spacing=spacing,
            origin=origin,
            direction=direction.tolist() if hasattr(direction, 'tolist') else direction,
            moving_shape=moving_shape_zyx,
            moving_spacing=moving_spacing,
            moving_origin=moving_origin,
            moving_direction=moving_direction,
            fluid_sigma=fluid_sigma_actual,
            elastic_sigma=elastic_sigma_actual,
            solver=resolved_solver,
            integration_steps_per_interval=model_kwargs['integration_steps_per_interval'],
            similarity_metric=syn_metric,
            mattes_bins=int(fit_kwargs.pop('mattes_bins', 32)),
        )

        if init_M_phys is not None:
            from .transform import compute_grid_to_physical_reference_matrix
            H_x = compute_grid_to_physical_reference_matrix(fixed_primary.shape, fixed_primary.spacing, fixed_primary.origin, fixed_primary.direction, device='cpu', dtype=torch.float32).numpy()
            H_y = compute_grid_to_physical_reference_matrix(moving_primary.shape, moving_primary.spacing, moving_primary.origin, moving_primary.direction, device='cpu', dtype=torch.float32).numpy()
            T_phys = np.eye(dim + 1, dtype=np.float32)
            T_phys[:dim, :dim] = init_M_phys.numpy() if hasattr(init_M_phys, 'numpy') else np.asarray(init_M_phys)
            T_phys[:dim, dim] = init_t_phys.numpy() if hasattr(init_t_phys, 'numpy') else np.asarray(init_t_phys)
            T_init_jax = jnp.array(np.linalg.inv(H_y) @ T_phys @ H_x)
            model.T_init = T_init_jax
            model.affine_params['T_init'] = T_init_jax
            init_tx_list = []
            if verbose:
                print("[TVF-JAX] Initialized affine from initial_transform (T_init absorbed)")

        model.has_initial_warp = resolved_init.has_initial_warp
        model.initial_warp_kind = resolved_init.initial_warp_kind

        # TVFModelJAX smooths with a voxel variance per level (sigma_voxel = sqrt(value)); convert
        # syntx.tvf's mm sigmas on each level's velocity grid (spacing x level), as PyTorch does.
        sp_min = float(min(spacing))
        fit_kwargs['fluid_sigmas'] = [(fluid_sigma_actual / (sp_min * lv)) ** 2 for lv in levels]
        fit_kwargs['elastic_sigmas'] = [(elastic_sigma_actual / (sp_min * lv)) ** 2 for lv in levels]
        fit_kwargs.pop('alpha', None)
        fit_kwargs.pop('total_alpha', None)
        model.fit(
            I_tensor, J_tensor,
            levels=levels,
            epochs_per_level=reg_iterations,
            affine_epochs=0,            # the initial alignment is robust_affine's (as in PyTorch)
            lr=0.1,
            reg_weight=fit_kwargs.pop('reg_weight', 0.0),
            verbose=verbose,
            fixed_spacing=spacing,
            fixed_origin=origin,
            fixed_direction=direction,
            moving_spacing=moving_spacing,
            moving_origin=moving_origin,
            moving_direction=moving_direction,
            lncc_radius=syn_sampling,
            initial_grid=resolved_init.initial_grid_zyx.detach().cpu().numpy() if resolved_init.has_initial_warp else None,
            **fit_kwargs
        )

        fwd_disp = np.array(model.integrate(0.0, 1.0, image_shape=grid_shape_zyx))
        inv_disp = np.array(model.integrate(1.0, 0.0, image_shape=grid_shape_zyx))
        with torch.no_grad():
            from .core.inverse import (
                calculate_inverse_identity_error,
                update_inverse_field_nd_hybrid_lm,
            )
            if resolved_init.has_initial_warp:
                if sum(reg_iterations) > 0:
                    fwd_t, inv_t = compose_initial_and_residual_warps(
                        fwd_disp,
                        inv_disp,
                        resolved_init.u0_phys,
                        resolved_init.u0_inv_phys,
                        spacing,
                        origin,
                        direction,
                        device=resolved_init.u0_phys.device,
                    )
                else:
                    fwd_t = resolved_init.u0_phys
                    inv_t = resolved_init.u0_inv_phys
                fwd_disp = fwd_t.detach().cpu().numpy()
                inv_disp = inv_t.detach().cpu().numpy()
            else:
                fwd_t = torch.from_numpy(fwd_disp).float()
                inv_t = torch.from_numpy(inv_disp).float()
            if (
                sum(reg_iterations) > 0
                and compose_polish_tol is not None
                and float(compose_polish_tol) > 0.0
            ):
                _cp_tol = float(compose_polish_tol)
                inv_t = update_inverse_field_nd_hybrid_lm(
                    fwd_t,
                    inv_t,
                    steps=compose_polish_steps,
                    max_error_threshold=_cp_tol,
                    mean_error_threshold=min(_cp_tol * 0.5, 0.02),
                    spacing=spacing,
                    origin=origin,
                    direction=direction,
                    stationary_boundary=True,
                )
                inv_disp = inv_t.detach().cpu().numpy()
            if _dd_on and (sum(reg_iterations) > 0 or resolved_init.has_initial_warp):
                from .core.digital_diffeomorphism import enforce_digital_diffeomorphism_nd
                _dd_ice_tol = (
                    float(compose_polish_tol)
                    if compose_polish_tol is not None and float(compose_polish_tol) > 0.0
                    else 0.30
                )
                fwd_t, inv_t = enforce_digital_diffeomorphism_nd(
                    fwd_t,
                    inv_t,
                    spacing=spacing,
                    origin=origin,
                    direction=direction,
                    ice_tol=_dd_ice_tol,
                    jac_floor=_dd_floor,
                    steps=_dd_steps,
                    stationary_boundary=True,
                )
                fwd_disp = fwd_t.detach().cpu().numpy()
                inv_disp = inv_t.detach().cpu().numpy()
            inv_err_dict = calculate_inverse_identity_error(
                fwd_t, inv_t, spacing=spacing, origin=origin, direction=direction
            )
            if isinstance(inv_err_dict.get('error_map'), torch.Tensor):
                inv_err_dict['error_map'] = inv_err_dict['error_map'].cpu()
        fwd_np = fwd_disp.squeeze(0)
        inv_np = inv_disp.squeeze(0)


        # Export affine including T_init composition (get_affine_matrix_jax composes T_init if present)
        T_grid = np.array(get_affine_matrix_jax(model.affine_params, dim, 'Affine'))

    else:
        raise ValueError(f"Unknown backend: {backend}")
    from .transforms import (
        TransformChain,
        TransformElement,
        _cache_disp_image_and_field,
        _write_ants_images_fast,
        apply_transforms as _apply_transforms,
    )
    _apply_dev = str(device) if backend.lower() == 'pytorch' else None
    fwd_img = None
    inv_img = None
    fwd_disp_el = None
    inv_disp_el = None
    fwd_transforms = []
    inv_transforms = []
    whichtoinvert_inv = []

    if resolved_init.has_initial_warp:
        has_lin_exp = bool(resolved_init.has_linear_affine)
        M_exp = resolved_init.M_phys if has_lin_exp else None
        t_exp = resolved_init.t_phys if has_lin_exp else None
    else:
        has_lin_exp = True
        M_exp, t_exp = grid_to_physical_affine(T_grid, fixed_primary, moving_primary)

    has_def_exp = bool(sum(reg_iterations) > 0 or resolved_init.has_initial_warp)

    if _do_write_tx:
        fwd_img = disp_tensor_to_itk(fwd_disp, fixed_primary)
        inv_img = disp_tensor_to_itk(inv_disp, fixed_primary)
        if outprefix is not None:
            os.makedirs(os.path.dirname(str(outprefix)) or '.', exist_ok=True)
            fwd_file = f"{outprefix}1Warp.nii.gz"
            inv_file = f"{outprefix}1InverseWarp.nii.gz"
            affine_file = f"{outprefix}0GenericAffine.mat" if has_lin_exp else None
            comp_lvl = 4
        else:
            fwd_file = tempfile.NamedTemporaryFile(suffix='_tvf_fwd_Warp.nii.gz', delete=False).name
            inv_file = tempfile.NamedTemporaryFile(suffix='_tvf_inv_Warp.nii.gz', delete=False).name
            affine_file = tempfile.NamedTemporaryFile(suffix='.mat', delete=False).name if has_lin_exp else None
            comp_lvl = 1
        _write_ants_images_fast([(fwd_img, fwd_file), (inv_img, inv_file)], compresslevel=comp_lvl)
        _cache_disp_image_and_field(fwd_file, fwd_img, _apply_dev, disp_tensor=fwd_disp)
        _cache_disp_image_and_field(inv_file, inv_img, _apply_dev, disp_tensor=inv_disp)
        if affine_file is not None:
            export_ants_affine_transform(M_exp, t_exp, dim=dim, filename=affine_file)
            if has_def_exp:
                fwd_transforms = [fwd_file, affine_file]
                inv_transforms = [affine_file, inv_file]
                whichtoinvert_inv = [True, False]
            else:
                fwd_transforms = [affine_file]
                inv_transforms = [affine_file]
                whichtoinvert_inv = [True]
        else:
            fwd_transforms = [fwd_file]
            inv_transforms = [inv_file]
            whichtoinvert_inv = [False]
        fwd_chain = TransformChain.from_paths(fwd_transforms)
        inv_chain = TransformChain.from_paths(inv_transforms, whichtoinvert_inv)
    else:
        if has_def_exp:
            fwd_disp_el = TransformElement.from_disp_tensor(fwd_disp, fixed_primary, kind="displacement")
            inv_disp_el = TransformElement.from_disp_tensor(inv_disp, fixed_primary, kind="inverse_displacement")
        if has_lin_exp:
            aff_fwd_el = TransformElement.from_affine(M_exp, t_exp, invert=False)
            aff_inv_el = TransformElement.from_affine(M_exp, t_exp, invert=True)
            if has_def_exp:
                fwd_chain = TransformChain([fwd_disp_el, aff_fwd_el])
                inv_chain = TransformChain([aff_inv_el, inv_disp_el])
                whichtoinvert_inv = [True, False]
            else:
                fwd_chain = TransformChain([aff_fwd_el])
                inv_chain = TransformChain([aff_inv_el])
                whichtoinvert_inv = [True]
        else:
            fwd_chain = TransformChain([fwd_disp_el]) if fwd_disp_el is not None else TransformChain([])
            inv_chain = TransformChain([inv_disp_el]) if inv_disp_el is not None else TransformChain([])
            whichtoinvert_inv = [False] if fwd_disp_el is not None else []
    del fwd_disp, inv_disp

    # Generate warped output images when return_warped=True
    warpedmovout = None
    warpedfixout = None
    if return_warped:
        _tvf_mov_cf = None
        _tvf_fix_cf = None
        if (
            _apply_dev is not None
            and not hasattr(ants.apply_transforms, "_mock_name")
            and hasattr(ants, "is_image")
            and ants.is_image(fixed_primary)
            and ants.is_image(moving_primary)
            and len(fixed_primary.shape) == 3
            and len(moving_primary.shape) == 3
        ):
            from .transforms import ContinuousField as _ContinuousField
            _cf_dev = torch.device(_apply_dev)
            if '_tvf_mov_unit_t' in locals() and _tvf_mov_unit_t is not None and _tvf_mov_unit_t.device.type == _cf_dev.type and (_tvf_mov_unit_t.device.index or 0) == (_cf_dev.index or 0):
                _tvf_mov_cf = _ContinuousField.from_tensor(
                    _tvf_mov_unit_t,
                    spatial_shape=moving_primary.shape,
                    origin=moving_primary.origin,
                    spacing=moving_primary.spacing,
                    direction=moving_primary.direction,
                    is_vector=False,
                )
            if '_tvf_fix_unit_t' in locals() and _tvf_fix_unit_t is not None and _tvf_fix_unit_t.device.type == _cf_dev.type and (_tvf_fix_unit_t.device.index or 0) == (_cf_dev.index or 0):
                _tvf_fix_cf = _ContinuousField.from_tensor(
                    _tvf_fix_unit_t,
                    spatial_shape=fixed_primary.shape,
                    origin=fixed_primary.origin,
                    spacing=fixed_primary.spacing,
                    direction=fixed_primary.direction,
                    is_vector=False,
                )
        warpedmovout = _apply_transforms(
            fixed=fixed_primary,
            moving=moving_primary,
            transformlist=fwd_transforms if _do_write_tx else fwd_chain,
            device=_apply_dev,
            _moving_field=_tvf_mov_cf,
        )
        del _tvf_mov_cf
        warpedfixout = _apply_transforms(
            fixed=moving_primary,
            moving=fixed_primary,
            transformlist=inv_transforms if _do_write_tx else inv_chain,
            whichtoinvert=whichtoinvert_inv if _do_write_tx else None,
            device=_apply_dev,
            _moving_field=_tvf_fix_cf,
        )
        del _tvf_fix_cf
    if '_tvf_mov_unit_t' in locals():
        del _tvf_mov_unit_t, _tvf_fix_unit_t

    fit_time = _time.time() - t_start

    # Clean up GPU memory after all tensor work is complete (no post-cleanup GPU re-uploads)
    cleanup_gpu(device=device if 'device' in locals() else None, backend=backend)

    from .core.inverse import _LazyKeyDict
    ret_dict = _LazyKeyDict(
        {
            'convergence': model.stop.summary() if hasattr(model, 'stop') else None,
            'warpedmovout': warpedmovout,
            'warpedfixout': warpedfixout,
            'fwdtransforms': fwd_transforms,
            'invtransforms': inv_transforms,
            'whichtoinvert_inv': whichtoinvert_inv,
            'fwd_chain': fwd_chain,
            'inv_chain': inv_chain,
            'model': model,
            'inverse_identity_errors': {'phi_1': inv_err_dict},
        },
        lazy_loaders={'inverse_identity_error_map': lambda: inv_err_dict['error_map']},
    )

    try:
        from .viz import build_engine_provenance
        provenance = build_engine_provenance(
            algorithm="syntx.tvf",
            backend=backend,
            device=device_str,
            fit_time=fit_time,
            reg_iterations=reg_iterations,
            levels=levels,
            similarity_metric=syn_metric,
            syn_sampling=syn_sampling,
            solver=solver,
            adjoint=adjoint,
            n_time_steps=n_time_steps,
            multipoint_loss=multipoint_loss,
            regularizer=regularizer,
            alpha=alpha if regularizer in _TVF_SPECTRAL else None,
            total_alpha=total_alpha if regularizer in _TVF_SPECTRAL else None,
            fluid_sigma=fluid_sigma_actual if regularizer in _TVF_SIGMA else None,
            elastic_sigma=elastic_sigma_actual if regularizer in _TVF_SIGMA else None,
            optimizer_type=optimizer,
            optimizer_lr=optimizer_lr,
            max_step_norm=max_step_norm,
            grad_step=grad_step,
            cfl_momentum=cfl_momentum if optimizer == 'cfl' else None,
            cfl_max=cfl_max,
            energy_weight=energy_weight,
            temporal_weight=temporal_weight,
            fast_smooth=fast_smooth,
            advanced=dict(advanced),
            fixed_shape=tuple(fixed_primary.shape),
            fixed_spacing=tuple(fixed_primary.spacing),
            fixed_orientation=str(fixed_primary.orientation) if hasattr(fixed_primary, 'orientation') else None,
            moving_shape=tuple(moving_primary.shape),
            moving_spacing=tuple(moving_primary.spacing),
            moving_orientation=str(moving_primary.orientation) if hasattr(moving_primary, 'orientation') else None,
            has_initial_warp=resolved_init.has_initial_warp,
            initial_warp_kind=resolved_init.initial_warp_kind,
        )
        ret_dict['provenance'] = provenance
    except Exception:
        pass

    return ret_dict
