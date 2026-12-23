"""
Conversions between ANTs / ITK image space and the tensor layout used inside syntx:
displacement fields, affine matrices, physical and normalised coordinate grids, scalar
images, plus Jacobian / deformation-gradient utilities on NumPy arrays.

Conventions used throughout:

- ANTs / ITK: ``ANTsImage.numpy()`` arrays have spatial axes in (x, y, z) order (shape
  ``img.shape``); displacement components are (dx, dy, dz); spacing and origin are
  (x, y, z); a physical point is ``direction @ (spacing * index) + origin``.
- Tensor (torch / JAX): spatial axes in tensor order (z, y, x); physical-vector components
  in (z, y, x); "reversed" metadata means spacing / origin reversed and the direction matrix
  flipped as ``direction[::-1, ::-1]``.
- Normalised grid coordinates (``F.grid_sample``): [-1, 1] per axis with
  ``align_corners=True`` (-1 and 1 are the edge voxel centres), components in (x, y, z)
  order.

Each function's docstring states which layout it expects; there is no general
auto-detection.
"""

from __future__ import annotations

import os
from typing import Any
import numpy as np

try:
    import torch
except ImportError:
    torch = None

try:
    import ants
except ImportError:
    ants = None


# ═══════════════════════════════════════════════════════════════════════════════
# Domain Detection & Type Coercion Helpers
# ═══════════════════════════════════════════════════════════════════════════════


def _to_numpy(x):
    """Convert an ANTsImage, torch / JAX array or array-like to a NumPy array (no axis
    changes; an ANTsImage gives its (x, y, z) ``.numpy()``)."""
    if x is None:
        return None
    if ants is not None and isinstance(x, ants.ANTsImage):
        return x.numpy()
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    if hasattr(x, "detach"):
        x = x.detach()
    if hasattr(x, "cpu"):
        x = x.cpu()
    if hasattr(x, "numpy"):  # jax arrays or similar
        val = x.numpy()
        return val() if callable(val) else np.asarray(val)
    return np.asarray(x)


def _is_tensor(x):
    """Check if x is a PyTorch tensor or JAX array (tensor-domain component order)."""
    if torch is not None and isinstance(x, torch.Tensor):
        return True
    try:
        import jax.numpy as jnp

        if isinstance(x, jnp.ndarray):
            return True
    except ImportError:
        pass
    return False


def _squeeze_batch(arr):
    """Drop axis 0 when the array has >= 3 axes and ``shape[0] == 1``."""
    if arr.ndim >= 3 and arr.shape[0] == 1:
        return arr[0]
    return arr


def _get_spacing(ref_image=None, spacing=None, ndim=None):
    """Spacing tuple: ``spacing`` if given, else ``ref_image.spacing`` (ANTsImage), else
    ``(1.0,) * ndim``, else None."""
    if spacing is not None:
        if hasattr(spacing, "tolist"):
            spacing = spacing.tolist()
        return tuple(spacing)
    if (
        ref_image is not None
        and ants is not None
        and isinstance(ref_image, ants.ANTsImage)
    ):
        return tuple(ref_image.spacing)
    if ndim is not None:
        return (1.0,) * ndim
    return None


# ═══════════════════════════════════════════════════════════════════════════════
# Component & Metadata Reversal Primitives
# ═══════════════════════════════════════════════════════════════════════════════


def reverse_components(disp):
    """Reverse vector component order along the last axis.

    Converts between ITK (dx, dy, dz) and tensor (dz, dy, dx) component order; applying it
    twice returns the input. Spatial axes are not touched.

    Parameters
    ----------
    disp : Tensor, jax.Array, ndarray or array-like (..., dim)

    Returns
    -------
    Same type for torch (``torch.flip``, keeps device / dtype / autograd) and JAX; a NumPy
    copy for anything else.
    """
    if torch is not None and torch.is_tensor(disp):
        return torch.flip(disp, dims=[-1])
    try:
        import jax.numpy as jnp

        if isinstance(disp, jnp.ndarray):
            return jnp.flip(disp, axis=-1)
    except ImportError:
        pass
    arr = _to_numpy(disp)
    return arr[..., ::-1].copy()


def reverse_metadata(spacing, origin, direction):
    """Reverse ANTs (x, y, z) metadata to tensor (z, y, x) order (also its own inverse).

    Parameters
    ----------
    spacing, origin : sequence or array-like (dim,)
    direction : array-like (dim, dim) or flat (dim * dim,)
        ITK direction matrix (columns are the physical directions of the index axes).

    Returns
    -------
    (spacing_rev, origin_rev, direction_rev)
        Two tuples and an ndarray ``direction[::-1, ::-1]``.
    """
    if hasattr(spacing, "tolist"):
        spacing = spacing.tolist()
    if hasattr(origin, "tolist"):
        origin = origin.tolist()
    spacing_rev = tuple(reversed(spacing))
    origin_rev = tuple(reversed(origin))
    dir_arr = _to_numpy(direction)
    if dir_arr.ndim == 1:
        dim = len(spacing_rev)
        dir_arr = dir_arr.reshape(dim, dim)
    direction_rev = np.asarray(dir_arr)[::-1, ::-1].copy()
    return spacing_rev, origin_rev, direction_rev


def itk_shape_to_tensor_shape(shape):
    """Reverse a sequence: ANTs shape (Nx, Ny[, Nz]) -> tensor shape ([Nz,] Ny, Nx).

    Works the same for any per-axis tuple (callers also use it for spacing).

    Returns
    -------
    tuple
    """
    if hasattr(shape, "tolist"):
        shape = shape.tolist()
    return tuple(reversed(shape))


def get_image_metadata(img):
    """Geometry of an ANTsImage as a dict.

    Returns
    -------
    dict
        ``{'origin': tuple, 'spacing': tuple, 'direction': ndarray, 'shape': tuple}``, all
        in ANTs (x, y, z) order (the layout ``SyNToTransform`` metadata uses).
    """
    return {
        "origin": tuple(img.origin),
        "spacing": tuple(img.spacing),
        "direction": np.array(img.direction),
        "shape": tuple(img.shape),
    }


# ═══════════════════════════════════════════════════════════════════════════════
# Displacement Field Conversions
# ═══════════════════════════════════════════════════════════════════════════════


def export_ants_displacement_field(
    disp, origin=None, spacing=None, direction=None, ref_image=None
):
    """Convert a tensor-layout physical displacement field to an ANTs displacement image.

    Spatial axes go from tensor order (z, y, x) to ANTs (x, y, z) and components from
    (dz, dy, dx) to (dx, dy, dz). Values are not rescaled (they should already be in mm).

    Parameters
    ----------
    disp : ndarray, Tensor or jax.Array (1, ..., 1, *spatial, dim) or (*spatial, dim)
        ``dim`` is taken from the last axis; leading size-1 axes are dropped. A batch larger
        than 1 is not supported (use ``disp_tensor_to_itk``). Only 2-D / 3-D fields are
        transposed.
    origin, spacing, direction : optional
        ANTs (x, y, z) order. ``origin`` may also be an ANTsImage, used as ``ref_image``.
    ref_image : ANTsImage, optional
        Fills whichever of origin / spacing / direction are None.

    Returns
    -------
    ANTsImage with ``has_components=True``.

    Raises
    ------
    ImportError
        If ANTsPy is not installed.
    """
    if ants is None:
        raise ImportError("ANTsPy is required to export ANTs displacement fields.")

    if ref_image is not None and isinstance(ref_image, ants.ANTsImage):
        if origin is None:
            origin = ref_image.origin
        if spacing is None:
            spacing = ref_image.spacing
        if direction is None:
            direction = ref_image.direction
    elif origin is not None and isinstance(origin, ants.ANTsImage):
        ref_image = origin
        origin = ref_image.origin
        spacing = ref_image.spacing
        direction = ref_image.direction

    if torch is not None and isinstance(disp, torch.Tensor):
        t = disp.detach()
        dim = int(t.shape[-1])
        while t.ndim > (dim + 1) and t.shape[0] == 1:
            t = t[0]
        if dim in (2, 3) and t.ndim == dim + 1:
            # Store C-contiguous (dim, *spatial_zyx) with reversed components so disp_xyz.T
            # is already C-contiguous when ants.from_numpy runs data.T.copy(order='C').
            buf = torch.flip(t, dims=[-1]).movedim(-1, 0).contiguous().cpu().numpy()
            disp_xyz = buf.T
        else:
            disp_xyz = torch.flip(t, dims=[-1]).contiguous().cpu().numpy()
    else:
        disp_np = _to_numpy(disp)
        dim = disp_np.shape[-1]

        while disp_np.ndim > (dim + 1) and disp_np.shape[0] == 1:
            disp_np = disp_np[0]

        if dim in (2, 3) and disp_np.ndim == dim + 1:
            disp_xyz = np.ascontiguousarray(np.moveaxis(disp_np[..., ::-1], -1, 0)).T
        else:
            disp_xyz = np.ascontiguousarray(disp_np[..., ::-1])

    return ants.from_numpy(
        disp_xyz,
        origin=origin,
        spacing=spacing,
        direction=direction,
        has_components=True,
    )


def disp_tensor_to_itk(disp, ref_image):
    """Convert a tensor-domain displacement field to an ANTs displacement image.

    Spatial axes go from tensor order (z, y, x) to ANTs (x, y, z) and components from
    (dz, dy, dx) to (dx, dy, dz) (``export_ants_displacement_field`` per batch item).

    Parameters
    ----------
    disp : torch.Tensor, jax.Array, or np.ndarray
        Displacement field in tensor spatial + component order.
        Shape: (B, *spatial_tensor, dim), (1, *spatial_tensor, dim) or (*spatial_tensor, dim).
    ref_image : ants.ANTsImage or dict
        Reference image providing origin, spacing, direction metadata,
        or metadata dictionary with 'origin', 'spacing', 'direction'.

    Returns
    -------
    ants.ANTsImage or list of ants.ANTsImage
        Multi-component ANTs displacement image(s) with ITK ordering.
        If batch dimension B > 1, returns a list of ANTsImage objects.
        If B = 1 or unbatched, returns a single ANTsImage.

    Examples
    --------
    >>> warp_itk = syntx.spatial.disp_tensor_to_itk(model.warp_l2r, fixed)
    >>> ants.image_write(warp_itk, 'warp.nii.gz')
    """
    if isinstance(ref_image, dict):
        origin = ref_image.get("origin")
        spacing = ref_image.get("spacing")
        direction = ref_image.get("direction")
    else:
        origin = ref_image.origin
        spacing = ref_image.spacing
        direction = ref_image.direction

    src = disp if (torch is not None and isinstance(disp, torch.Tensor)) else _to_numpy(disp)
    dim = int(src.shape[-1])
    spatial_ndim = dim

    if src.ndim == spatial_ndim + 2:
        batch_size = int(src.shape[0])
        if batch_size == 1:
            return export_ants_displacement_field(
                src[0],
                origin=origin,
                spacing=spacing,
                direction=direction,
            )
        else:
            return [
                export_ants_displacement_field(
                    src[b],
                    origin=origin,
                    spacing=spacing,
                    direction=direction,
                )
                for b in range(batch_size)
            ]
    else:
        return export_ants_displacement_field(
            src,
            origin=origin,
            spacing=spacing,
            direction=direction,
        )


def _single_disp_itk_to_tensor(disp_img, device="cpu"):
    """ANTs displacement image (or file path) -> torch tensor (1, *spatial, dim) in tensor
    layout (axes and components reversed), in the image's dtype."""
    if isinstance(disp_img, (str, os.PathLike)):
        disp_img = ants.image_read(str(disp_img))
    arr = disp_img.numpy() if hasattr(disp_img, "numpy") else np.asarray(disp_img)
    dim = arr.shape[-1]
    dev = torch.device(device)
    if dim in (2, 3) and not (dev.type == "mps" and arr.dtype == np.float64):
        t = torch.from_numpy(np.ascontiguousarray(arr)).to(dev)
        t = t.permute(1, 0, 2) if dim == 2 else t.permute(2, 1, 0, 3)
        return torch.flip(t, dims=[-1]).contiguous().unsqueeze(0)
    if dim == 2:
        arr = np.transpose(arr, (1, 0, 2))
    elif dim == 3:
        arr = np.transpose(arr, (2, 1, 0, 3))
    arr = arr[..., ::-1]

    tensor = torch.from_numpy(np.ascontiguousarray(arr)).unsqueeze(0).to(dev)
    return tensor


def disp_itk_to_tensor(disp_img, device="cpu"):
    """Convert ANTs displacement image(s) to a tensor-domain displacement field.

    Parameters
    ----------
    disp_img : ants.ANTsImage, str, PathLike, or sequence (list/tuple)
        ANTs displacement image, path to NIfTI displacement field file, or sequence
        (list/tuple) of ANTsImage objects or file paths.
    device : str or torch.device
        Target device for the output tensor.

    Returns
    -------
    torch.Tensor
        Displacement field tensor of shape (B, *spatial_tensor, dim) with tensor
        component order and matching spatial layout. B=1 for single input, B=N for sequence
        (the fields must then share one shape). Values are not rescaled.

    Raises
    ------
    ValueError
        For an empty list / tuple.
    """
    if isinstance(disp_img, (list, tuple)):
        if len(disp_img) == 0:
            raise ValueError("Empty list/tuple provided to disp_itk_to_tensor.")
        tensors = [_single_disp_itk_to_tensor(item, device=device) for item in disp_img]
        return torch.cat(tensors, dim=0)
    return _single_disp_itk_to_tensor(disp_img, device=device)


def normalized_to_physical_disp(
    disp,
    shape,
    spacing,
    direction,
    origin=None,
    device=None,
    dtype=torch.float32 if torch is not None else None,
):
    """Convert a normalised-coordinate displacement to a tensor-layout physical (mm) one.

    Components are reversed to (z, y, x), scaled by ``(n - 1) / 2 * spacing`` per axis and
    rotated by the reversed direction matrix.

    Parameters
    ----------
    disp : torch.Tensor or np.ndarray
        Normalized grid displacement of shape `(1, *shape, dim)` or `(*shape, dim)`
        with vector channels in normalized (x, y[, z]) order.
    shape : tuple of int
        Tensor spatial shape (e.g. (Nz, Ny, Nx) or (Ny, Nx)).
    spacing : tuple of float
        Physical voxel spacing in ITK (sx, sy[, sz]) order.
    direction : np.ndarray or array-like
        Direction matrix in ITK order.
    origin : tuple or list, optional
        Ignored (a displacement does not depend on the origin).
    device : str or torch.device, optional
        None: the input's device.
    dtype : torch.dtype, default torch.float32
        None: the input dtype (float32 for integer input).

    Returns
    -------
    torch.Tensor
        Same shape as ``disp``; components in (dz, dy, dx) order, mm.
    """
    if torch is None:
        raise ImportError("PyTorch is required for normalized_to_physical_disp.")
    if not isinstance(disp, torch.Tensor):
        disp = torch.from_numpy(np.asarray(disp))
    if device is None:
        device = disp.device
    if dtype is None:
        dtype = disp.dtype if disp.is_floating_point() else torch.float32
    disp = disp.to(device=device, dtype=dtype)
    dim = len(shape)

    shape_t = torch.tensor(list(shape), device=device, dtype=dtype)
    dummy_origin = (0.0,) * dim if origin is None else origin
    spacing_rev, _, direction_rev = reverse_metadata(spacing, dummy_origin, direction)
    spacing_t = torch.tensor(list(spacing_rev), device=device, dtype=dtype)
    direction_t = torch.tensor(direction_rev, device=device, dtype=dtype)

    scale_t = (shape_t - 1.0) / 2.0 * spacing_t
    if dim == 3 and dtype == torch.float32:
        from .core.kernels import fused_vec3_affine_3d

        m_comb = (torch.flip(direction_t.t(), dims=[0]) * torch.flip(scale_t, dims=[0]).unsqueeze(1)).contiguous()
        fast_out = fused_vec3_affine_3d(disp, m_comb)
        if fast_out is not None:
            return fast_out

    # Convert component channels from (x, y, z) grid order to (z, y, x) tensor order
    disp_tensor = torch.flip(disp, dims=[-1])
    scaled = disp_tensor * scale_t

    orig_shape = disp_tensor.shape
    flat_scaled = scaled.reshape(-1, dim)
    flat_phys = flat_scaled @ direction_t.t()
    return flat_phys.reshape(orig_shape)


def physical_to_normalized_disp(
    disp,
    shape,
    spacing,
    direction,
    origin=None,
    device=None,
    dtype=torch.float32 if torch is not None else None,
):
    """Inverse of :func:`normalized_to_physical_disp`: convert a tensor-layout physical (mm)
    displacement field into a normalised ``[-1, 1]`` displacement tensor.

    Input components in ``(dz, dy, dx)`` mm order are un-rotated by ``direction``, divided by
    ``(n - 1) / 2 * spacing`` per axis, and flipped back to normalised ``(x, y, z)`` order.

    Parameters
    ----------
    disp : torch.Tensor or np.ndarray
        Physical displacement of shape ``(1, *shape, dim)`` or ``(*shape, dim)`` in tensor
        ``(z, y, x)`` spatial order and ``(dz, dy, dx)`` mm component order.
    shape : tuple of int
        Tensor spatial shape ``(Nz, Ny, Nx)`` or ``(Ny, Nx)``.
    spacing : tuple of float
        Physical voxel spacing in ITK ``(sx, sy[, sz])`` order.
    direction : np.ndarray or array-like
        Direction cosine matrix in ITK order.
    origin : tuple or list, optional
        Ignored (a displacement does not depend on the origin).
    device : str or torch.device, optional
        None: the input's device.
    dtype : torch.dtype, default torch.float32
        None: the input dtype (float32 for integer input).

    Returns
    -------
    torch.Tensor
        Same shape as ``disp``; components in normalised ``(dx, dy, dz)`` order.
    """
    if torch is None:
        raise ImportError("PyTorch is required for physical_to_normalized_disp.")
    if not isinstance(disp, torch.Tensor):
        disp = torch.from_numpy(np.asarray(disp))
    if device is None:
        device = disp.device
    if dtype is None:
        dtype = disp.dtype if disp.is_floating_point() else torch.float32
    disp = disp.to(device=device, dtype=dtype)
    dim = len(shape)

    shape_t = torch.tensor(list(shape), device=device, dtype=dtype)
    dummy_origin = (0.0,) * dim if origin is None else origin
    spacing_rev, _, direction_rev = reverse_metadata(spacing, dummy_origin, direction)
    spacing_t = torch.tensor(list(spacing_rev), device=device, dtype=dtype)
    dir_inv_t = np.linalg.inv(np.asarray(direction_rev, dtype=np.float64)).T
    dir_inv_t_t = torch.tensor(dir_inv_t.copy(), device=device, dtype=dtype)

    scale_t = ((shape_t - 1.0).clamp(min=1.0) / 2.0) * spacing_t
    if dim == 3 and dtype == torch.float32:
        from .core.kernels import fused_vec3_affine_3d

        m_comb = torch.flip(dir_inv_t_t / scale_t.unsqueeze(0), dims=[1]).contiguous()
        fast_out = fused_vec3_affine_3d(disp, m_comb)
        if fast_out is not None:
            return fast_out

    orig_shape = disp.shape
    flat_scaled = disp.reshape(-1, dim) @ dir_inv_t_t
    disp_tensor = flat_scaled.reshape(orig_shape) / scale_t
    return torch.flip(disp_tensor, dims=[-1])


# ═══════════════════════════════════════════════════════════════════════════════
# Affine Parameter Conversions & Exports
# ═══════════════════════════════════════════════════════════════════════════════


def create_ants_affine(M_phys, t_phys=None, dim: int = None, fixed_params=None):
    """Build a float ANTs 'AffineTransform' from a physical matrix and translation.

    The transform maps ``x -> M_phys @ (x - c) + t_phys + c`` with ``c = fixed_params``
    (ITK semantics), in ANTs physical (x, y, z) coordinates. Values are cast to float32.

    Parameters
    ----------
    M_phys : ndarray or Tensor
        (dim, dim) linear part; or, when ``t_phys`` is None, an augmented (dim, dim+1) matrix
        or a homogeneous 3 x 3 / 4 x 4 matrix (so a 3 x 3 with ``t_phys=None`` is read as a
        2-D homogeneous matrix).
    t_phys : ndarray or Tensor (dim,), optional
    dim : int, optional
        Defaults to the number of rows of the linear part.
    fixed_params : ndarray or Tensor (dim,), optional
        Centre of rotation; zeros when None.

    Returns
    -------
    ants.ANTsTransform

    Raises
    ------
    ValueError
        ``t_phys`` is None and ``M_phys`` is neither augmented nor homogeneous.
    ImportError
        If ANTsPy is not installed.
    """
    if ants is None:
        raise ImportError("ANTsPy is required for create_ants_affine.")
    M_phys = np.asarray(_to_numpy(M_phys), dtype=np.float32)

    if t_phys is None:
        if M_phys.ndim == 2 and M_phys.shape[1] == M_phys.shape[0] + 1:
            t_phys = M_phys[:, -1]
            M_phys = M_phys[:, :-1]
        elif (
            M_phys.ndim == 2
            and M_phys.shape[0] == M_phys.shape[1]
            and M_phys.shape[0] in (3, 4)
        ):
            # Homogeneous matrix (dim+1, dim+1)
            t_phys = M_phys[:-1, -1]
            M_phys = M_phys[:-1, :-1]
        else:
            raise ValueError(
                "t_phys must be provided if M_phys is not an augmented/homogeneous matrix."
            )
    else:
        t_phys = np.asarray(_to_numpy(t_phys), dtype=np.float32).ravel()

    if dim is None:
        dim = M_phys.shape[0]

    tx = ants.new_ants_transform(
        precision="float", dimension=dim, transform_type="AffineTransform"
    )
    tx.set_parameters(np.concatenate([M_phys.ravel(), t_phys]))
    if fixed_params is None:
        tx.set_fixed_parameters(np.zeros(dim))
    else:
        tx.set_fixed_parameters(
            np.asarray(_to_numpy(fixed_params), dtype=np.float32).ravel()
        )
    return tx


def export_ants_affine_transform(M_phys, t_phys, dim: int = None, filename: str = None):
    """Forward and inverse ANTs affine transforms (zero centre) from ``y = M_phys @ x + t_phys``.

    The inverse is ``(M^-1, -M^-1 t)`` computed in float32. Both are built with
    ``create_ants_affine``; parameters are ``M.ravel()`` (row-major) followed by ``t``.

    Parameters
    ----------
    M_phys : ndarray or Tensor (dim, dim)
        ANTs physical (x, y, z) coordinates.
    t_phys : ndarray or Tensor (dim,)
    dim : int, optional
        Defaults to ``M_phys.shape[0]``.
    filename : str, optional
        If given, the forward transform only is written there with ``ants.write_transform``.

    Returns
    -------
    tx_fwd : ants.ANTsTransform
        Forward ANTs transform object.
    tx_inv : ants.ANTsTransform
        Inverse ANTs transform object.
    """
    if ants is None:
        raise ImportError("ANTsPy is required for export_ants_affine_transform.")
    M_phys = np.asarray(_to_numpy(M_phys), dtype=np.float32)
    t_phys = np.asarray(_to_numpy(t_phys), dtype=np.float32).ravel()

    if dim is None:
        dim = M_phys.shape[0]

    tx_fwd = create_ants_affine(M_phys, t_phys, dim=dim)

    M_phys_inv = np.linalg.inv(M_phys)
    t_phys_inv = -M_phys_inv @ t_phys
    tx_inv = create_ants_affine(M_phys_inv, t_phys_inv, dim=dim)

    if filename is not None:
        ants.write_transform(tx_fwd, filename)

    return tx_fwd, tx_inv


def _grid_to_physical_affine_torch_yfirst(
    T_grid,
    fixed_shape,
    fixed_spacing,
    fixed_origin,
    fixed_direction,
    moving_shape,
    moving_spacing,
    moving_origin,
    moving_direction,
):
    """Normalised-grid affine -> physical (M, t), everything in tensor order (z, y, x).

    ``T_grid`` (dim+1 or dim rows, (z, y, x) order) maps fixed normalised coordinates to
    moving normalised ones; the result maps fixed physical points to moving physical points,
    ``M = V_y A W_x``, ``t = V_y (A b_x + t_grid) + c_y``. Computed in float32 (returned in
    ``T_grid``'s dtype); the fixed direction is inverted exactly (``torch.inverse``)."""
    dim = len(fixed_shape)
    device = T_grid.device
    orig_dtype = T_grid.dtype
    calc_dtype = torch.float32

    Nx = torch.tensor(fixed_shape, device=device, dtype=calc_dtype)
    Ny = torch.tensor(moving_shape, device=device, dtype=calc_dtype)
    Sx = torch.tensor(fixed_spacing, device=device, dtype=calc_dtype)
    Sy = torch.tensor(moving_spacing, device=device, dtype=calc_dtype)
    Ox = torch.tensor(fixed_origin, device=device, dtype=calc_dtype)
    Oy = torch.tensor(moving_origin, device=device, dtype=calc_dtype)
    Dx = torch.tensor(fixed_direction, device=device, dtype=calc_dtype)
    Dy = torch.tensor(moving_direction, device=device, dtype=calc_dtype)

    Kx = torch.diag((Nx - 1) / 2.0)
    Cx = (Nx - 1) / 2.0
    Ky = torch.diag((Ny - 1) / 2.0)
    Cy = (Ny - 1) / 2.0

    Kx_inv = torch.inverse(Kx)
    Sx_inv = torch.inverse(torch.diag(Sx))
    Dx_inv = torch.inverse(Dx)              # ITK's inverse direction (not the transpose)
    Wx = Kx_inv @ Sx_inv @ Dx_inv
    bx = -Kx_inv @ Sx_inv @ Dx_inv @ Ox - Kx_inv @ Cx

    Vy = Dy @ torch.diag(Sy) @ Ky
    cy = Dy @ torch.diag(Sy) @ Cy + Oy

    A_grid = T_grid[:dim, :dim].to(calc_dtype)
    t_grid = T_grid[:dim, dim].to(calc_dtype)

    M_phys = (Vy @ A_grid @ Wx).to(orig_dtype)
    t_phys = (Vy @ (A_grid @ bx + t_grid) + cy).to(orig_dtype)
    return M_phys, t_phys


def grid_to_physical_affine_torch(
    T_grid,
    fixed_shape,
    fixed_spacing,
    fixed_origin,
    fixed_direction,
    moving_shape,
    moving_spacing,
    moving_origin,
    moving_direction,
):
    """Normalised-grid affine -> physical (M_phys, t_phys) in tensor order, in torch.

    Parameters
    ----------
    T_grid : Tensor (dim+1, dim+1), (1, dim+1, dim+1) or (dim, dim+1)
        Maps fixed normalised coordinates to moving normalised coordinates, (x, y, z) order
        (``F.affine_grid`` / ``HierarchicalAffine`` convention).
    fixed_shape, moving_shape : sequence of int
        Tensor order (z, y, x).
    fixed_spacing, fixed_origin, moving_spacing, moving_origin : sequence of float
        ANTs (x, y, z) order (reversed internally).
    fixed_direction, moving_direction : array-like (dim, dim)
        ANTs direction matrices (NumPy-convertible; flipped internally).

    Returns
    -------
    (M_phys, t_phys)
        Tensors (dim, dim) and (dim,) in tensor (z, y, x) physical order, mapping fixed
        physical points to moving physical points; differentiable with respect to
        ``T_grid``.
    """
    if T_grid.ndim == 3 and T_grid.shape[0] == 1:
        T_grid = T_grid[0]
    dim = len(fixed_shape)
    # T_grid operates in grid_sample's XY order; permute to YX for _yfirst
    perm = list(range(dim - 1, -1, -1))  # [1,0] for 2D, [2,1,0] for 3D
    T_yx = T_grid.clone()
    T_yx[:dim, :dim] = T_grid[:dim, :dim][perm][:, perm]
    T_yx[:dim, dim] = T_grid[:dim, dim][perm]
    fs_rev = tuple(reversed(fixed_spacing))
    fo_rev = tuple(reversed(fixed_origin))
    fd_rev = np.asarray(fixed_direction)[::-1, ::-1].copy()
    ms_rev = tuple(reversed(moving_spacing))
    mo_rev = tuple(reversed(moving_origin))
    md_rev = np.asarray(moving_direction)[::-1, ::-1].copy()
    M_phys_zyx, t_phys_zyx = _grid_to_physical_affine_torch_yfirst(
        T_yx, fixed_shape, fs_rev, fo_rev, fd_rev, moving_shape, ms_rev, mo_rev, md_rev
    )

    # Return ZYX physical affine matrices directly to match PyTorch tensor coordinate ordering (Z, Y, X)
    return M_phys_zyx, t_phys_zyx


def grid_to_physical_affine(T_grid, fixed, moving):
    """Normalised-grid affine -> physical (M_phys, t_phys) in ANTs (x, y, z) order (NumPy).

    Same algebra as ``grid_to_physical_affine_torch``, with the geometry read from the
    images; inverse of ``physical_to_grid_affine``.

    Parameters
    ----------
    T_grid : Tensor or array-like (dim+1, dim+1) or (dim, dim+1)
        Fixed normalised -> moving normalised coordinates, (x, y, z) order.
    fixed, moving : ANTsImage

    Returns
    -------
    (M_phys, t_phys)
        ndarrays (dim, dim) and (dim,) mapping fixed physical points to moving physical
        points, ANTs (x, y, z) order (the layout ``create_ants_affine`` takes).
    """
    if hasattr(T_grid, "detach"):
        T_grid = T_grid.detach().cpu().numpy()
    T_grid = np.asarray(T_grid, dtype=np.float32)

    dim = len(fixed.shape)
    Nx = np.array(list(reversed(fixed.shape)), dtype=np.float32)
    Ny = np.array(list(reversed(moving.shape)), dtype=np.float32)

    # Reverse spacing, origin, and direction to match PyTorch/JAX (z, y, x) order
    Sx = np.array(fixed.spacing)[::-1]
    Sy = np.array(moving.spacing)[::-1]
    Ox = np.array(fixed.origin)[::-1]
    Oy = np.array(moving.origin)[::-1]
    Dx = np.array(fixed.direction)[::-1, ::-1]
    Dy = np.array(moving.direction)[::-1, ::-1]

    Kx = np.diag((Nx - 1) / 2.0)
    Cx = (Nx - 1) / 2.0

    Ky = np.diag((Ny - 1) / 2.0)
    Cy = (Ny - 1) / 2.0

    Kx_inv = np.linalg.inv(Kx)
    Sx_inv = np.linalg.inv(np.diag(Sx))
    Dx_inv = np.linalg.inv(Dx)              # ITK's inverse direction (not the transpose)
    Wx = Kx_inv @ Sx_inv @ Dx_inv
    bx = -Kx_inv @ Sx_inv @ Dx_inv @ Ox - Kx_inv @ Cx

    Vy = Dy @ np.diag(Sy) @ Ky
    cy = Dy @ np.diag(Sy) @ Cy + Oy

    perm = list(range(dim - 1, -1, -1))
    T_yx = T_grid.copy()
    T_yx[:dim, :dim] = T_grid[:dim, :dim][perm][:, perm]
    T_yx[:dim, dim] = T_grid[:dim, dim][perm]

    A_grid = T_yx[:dim, :dim]
    t_grid = T_yx[:dim, dim]

    # Compute in (z, y, x) space
    M_phys = Vy @ A_grid @ Wx
    t_phys = Vy @ (A_grid @ bx + t_grid) + cy

    # Permute from (z, y, x) to (x, y, z) for ITK physical space
    P = np.eye(dim)[::-1]
    M_phys_xyz = P @ M_phys @ P
    t_phys_xyz = P @ t_phys

    return M_phys_xyz, t_phys_xyz


def physical_to_grid_affine(M_phys, t_phys, fixed_img, moving_img):
    """Physical affine ``y = M_phys @ x + t_phys`` (ANTs (x, y, z) order) -> normalised-grid
    affine.

    Inverse of ``grid_to_physical_affine``; the fixed direction is inverted exactly.

    Parameters
    ----------
    M_phys, t_phys : ndarray or Tensor (dim, dim), (dim,)
        Fixed physical points -> moving physical points.
    fixed_img, moving_img : ANTsImage

    Returns
    -------
    ndarray float32 (dim+1, dim+1)
        Homogeneous matrix mapping fixed normalised coordinates to moving normalised
        coordinates ((x, y, z) order, ``align_corners=True``).
    """
    if hasattr(M_phys, "detach"):
        M_phys = M_phys.detach().cpu().numpy()
    if hasattr(t_phys, "detach"):
        t_phys = t_phys.detach().cpu().numpy()
    M_phys = np.asarray(M_phys, dtype=np.float32)
    t_phys = np.asarray(t_phys, dtype=np.float32).ravel()

    dim = fixed_img.dimension
    Nx = np.array(fixed_img.shape)
    Ny = np.array(moving_img.shape)
    Sx = np.array(fixed_img.spacing)
    Sy = np.array(moving_img.spacing)
    Ox = np.array(fixed_img.origin)
    Oy = np.array(moving_img.origin)
    Dx = np.array(fixed_img.direction)
    Dy = np.array(moving_img.direction)

    Kx = np.diag((Nx - 1) / 2.0)
    Cx = (Nx - 1) / 2.0
    Ky = np.diag((Ny - 1) / 2.0)
    Cy = (Ny - 1) / 2.0

    Wx_inv = Dx @ np.diag(Sx) @ Kx
    bx = (
        -np.linalg.inv(Kx) @ np.linalg.inv(np.diag(Sx)) @ np.linalg.inv(Dx) @ Ox
        - np.linalg.inv(Kx) @ Cx
    )

    Vy = Dy @ np.diag(Sy) @ Ky
    cy = Dy @ np.diag(Sy) @ Cy + Oy
    Vy_inv = np.linalg.inv(Vy)

    A_grid = Vy_inv @ M_phys @ Wx_inv
    t_grid = Vy_inv @ (t_phys - cy) - A_grid @ bx

    T_grid = np.eye(dim + 1, dtype=np.float32)
    T_grid[:dim, :dim] = A_grid
    T_grid[:dim, dim] = t_grid

    return T_grid


# ═══════════════════════════════════════════════════════════════════════════════
# Coordinate Grid Primitives
# ═══════════════════════════════════════════════════════════════════════════════


_PHYS_GRID_META_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _get_physical_grid_torch_yfirst(
    shape, spacing, origin, direction, device="cpu", dtype=torch.float32
):
    """Physical point of every voxel, ``(index * spacing) @ direction.T + origin``, with all
    inputs and the output components in the same (tensor) order; shape (1, *shape, dim)."""
    dim = len(shape)
    dev_obj = device if isinstance(device, torch.device) else torch.device(device)
    sp_tup = tuple(float(x) for x in spacing)
    or_tup = tuple(float(x) for x in origin)
    dir_arr = np.asarray(direction, dtype=np.float64).reshape(dim, dim)
    meta_key = (sp_tup, or_tup, dir_arr.tobytes(), str(dev_obj), dtype)
    meta = _PHYS_GRID_META_CACHE.get(meta_key)
    if meta is None:
        np_dt = np.float64 if dtype == torch.float64 else (np.float16 if dtype == torch.float16 else np.float32)
        packed = torch.as_tensor(
            np.vstack([np.asarray(sp_tup, dtype=np_dt)[None, :], np.asarray(or_tup, dtype=np_dt)[None, :], dir_arr.T.astype(np_dt)]),
            device=dev_obj,
            dtype=dtype,
        )
        meta = (packed[0], packed[1], packed[2:])
        if len(_PHYS_GRID_META_CACHE) >= 64:
            _PHYS_GRID_META_CACHE.pop(next(iter(_PHYS_GRID_META_CACHE)))
        _PHYS_GRID_META_CACHE[meta_key] = meta
    spacing_t, origin_t, direction_t_T = meta

    grids = [torch.arange(s, device=dev_obj, dtype=dtype) for s in shape]
    meshgrid = torch.meshgrid(*grids, indexing="ij")
    idxs = torch.stack(meshgrid, dim=-1)
    del grids, meshgrid
    scaled = idxs * spacing_t
    del idxs
    flat_phys = scaled.view(-1, dim) @ direction_t_T + origin_t
    del scaled
    return flat_phys.view(1, *shape, dim)


def get_physical_grid_torch(
    shape, spacing, origin, direction, device="cpu", dtype=torch.float32
):
    """Physical coordinates of every voxel of a grid, in tensor layout.

    Parameters
    ----------
    shape : sequence of int
        Tensor order (z, y, x).
    spacing, origin : sequence of float
        ANTs (x, y, z) order.
    direction : array-like (dim, dim) or flat (dim * dim,)
        ANTs direction matrix.
    device : default 'cpu'
    dtype : default torch.float32

    Returns
    -------
    Tensor (1, *shape, dim)
        Physical points (mm), components in tensor order (z, y, x).
    """
    spacing_rev = tuple(reversed(spacing))
    origin_rev = tuple(reversed(origin))
    dir_arr = np.asarray(direction)
    if dir_arr.ndim == 1:
        dim = len(shape)
        dir_arr = dir_arr.reshape(dim, dim)
    direction_rev = dir_arr[::-1, ::-1].copy()
    return _get_physical_grid_torch_yfirst(
        shape, spacing_rev, origin_rev, direction_rev, device, dtype
    )


def _physical_to_normalized_torch_yfirst(
    phys_coords, target_shape, spacing, origin, direction
):
    """Physical points -> normalised [-1, 1] coordinates with all inputs in tensor order; the
    output components are flipped to (x, y, z) for ``grid_sample``. Uses a general matrix
    inverse of the direction; axes of size 1 divide by zero."""
    device = phys_coords.device
    dtype = phys_coords.dtype
    dim = len(target_shape)

    spacing_t = torch.tensor(spacing, device=device, dtype=dtype)
    origin_t = torch.tensor(origin, device=device, dtype=dtype)
    direction_t = torch.tensor(direction, device=device, dtype=dtype)

    flat_phys = phys_coords.view(-1, dim)
    diff = flat_phys - origin_t
    inv_direction_t = torch.inverse(direction_t.t())
    rotated = diff @ inv_direction_t
    voxel_coords = rotated / spacing_t

    shape_t = torch.tensor(list(target_shape), device=device, dtype=dtype)
    norm_coords = (voxel_coords / (shape_t - 1)) * 2.0 - 1.0
    # Flip from internal YX order to grid_sample's expected XY order
    norm_coords = torch.flip(norm_coords, dims=[-1])
    return norm_coords.view(phys_coords.shape)


def physical_to_normalized_torch(phys_coords, target_shape, spacing, origin, direction):
    """Physical points -> normalised ``grid_sample`` coordinates of an image grid.

    Parameters
    ----------
    phys_coords : Tensor (..., dim)
        Physical points, components in tensor order (z, y, x). Must be viewable as
        (-1, dim).
    target_shape : sequence of int
        Image shape in tensor order (z, y, x).
    spacing, origin : sequence of float
        ANTs (x, y, z) order.
    direction : array-like (dim, dim) or flat
        ANTs direction matrix.

    Returns
    -------
    Tensor of the input shape
        Normalised coordinates (``align_corners=True``), components in (x, y, z) order.
        Points outside the image fall outside [-1, 1].
    """
    # target_shape is in tensor order (Z, Y, X). _yfirst expects all params in Z-first order.
    spacing_rev = tuple(reversed(spacing))
    origin_rev = tuple(reversed(origin))
    dir_arr = np.asarray(direction)
    if dir_arr.ndim == 1:
        dim = len(target_shape)
        dir_arr = dir_arr.reshape(dim, dim)
    direction_rev = dir_arr[::-1, ::-1].copy()
    return _physical_to_normalized_torch_yfirst(
        phys_coords, target_shape, spacing_rev, origin_rev, direction_rev
    )


_ANATOMICAL_AXIS_LABELS = {
    "lr": 0,
    "rl": 0,
    "l": 0,
    "r": 0,
    "x": 0,
    "ap": 1,
    "pa": 1,
    "a": 1,
    "p": 1,
    "y": 1,
    "si": 2,
    "is": 2,
    "s": 2,
    "i_": 2,  # 'i_' avoids colliding with BIDS 'i' voxel-axis key
    "z": 2,
}
_BIDS_VOXEL_AXIS_INDEX = {"i": 0, "j": 1, "k": 2}


def restriction_from_orientation(
    image,
    *,
    anatomical_axis=None,
    bids_phase_encoding_direction=None,
    json_sidecar=None,
    obliquity_warn_threshold=0.98,
) -> tuple:
    """One-hot ``restrict_transformation`` weights for a physical axis named by anatomy or by
    a BIDS phase-encoding direction.

    Thin shim over :mod:`syntx.phase_encode` (use ``resolve_phase_encode`` / ``restrict_for_image``
    for exact 3-D unit-vector directional projection on oblique acquisitions and to keep the sign,
    provenance and conflict checks). The sidecar / BIDS paths are strict: a
    missing sidecar file, DICOM ``ROW``/``COL`` or any unknown label raises a
    ``syntx.phase_encode.PhaseEncodeError`` (a ValueError). ``anatomical_axis`` is the axis-only
    legacy path (no direction, no header lookup).

    Restriction weights act on physical axes, so an oblique acquisition (phase-encode axis
    not aligned with a physical axis) can only be approximated; the BIDS path warns when the
    approximation is poor.

    Give exactly one of ``anatomical_axis``, ``bids_phase_encoding_direction`` or
    ``json_sidecar`` (``PhaseEncodingDirection``); several raise ValueError.

    Parameters
    ----------
    image : ANTsImage
        Its direction matrix gives ``dim`` (always) and, for the BIDS path, the voxel-axis to
        physical-axis mapping.
    anatomical_axis : str, optional
        Physical (ITK LPS) axis, case-insensitive: 'LR', 'RL', 'L', 'R', 'x' -> 0; 'AP', 'PA',
        'A', 'P', 'y' -> 1; 'SI', 'IS', 'S', 'I' (uppercase; lowercase 'i' is the BIDS voxel
        axis), 'i_', 'z' -> 2. No direction lookup is done.
    bids_phase_encoding_direction : str, optional
        'i', 'j' or 'k', optionally with a trailing '-' (sign is ignored). The voxel axis is
        mapped to the physical axis with the largest absolute component in that axis's
        column of ``image.direction``.
    json_sidecar : str or Path, optional
        BIDS JSON sidecar read for ``PhaseEncodingDirection``. A missing file or key raises
        ValueError.
    obliquity_warn_threshold : float, default 0.98
        BIDS path only: a ``UserWarning`` is issued when that largest absolute component is
        below this (0.98 is about 11.5 degrees).

    Returns
    -------
    tuple of float
        Length ``dim``: 1.0 at the resolved physical axis, 0.0 elsewhere, for
        ``restrict_transformation=``.

    Raises
    ------
    ValueError
        Unknown label, no or several inputs, or an axis beyond ``dim`` (e.g. 'z' for a 2-D
        image).

    Examples
    --------
    >>> w = restriction_from_orientation(t1_image, anatomical_axis="AP")
    >>> w = restriction_from_orientation(dwi_b0_image, json_sidecar="sub-01_dwi.json")
    """
    from .phase_encode import (
        PhaseEncodeError,
        PhaseEncodeUndecidable,
        _spatial_direction,
        resolve_phase_encode,
        restrict_transformation as _pe_restrict,
    )

    # spatial dimensionality: a 4-D image gives 3 weights (never 4), a 2-D image gives 2
    dim = _spatial_direction(image)[1]

    n_given = sum(x is not None for x in (anatomical_axis, bids_phase_encoding_direction, json_sidecar))
    if n_given > 1:
        raise ValueError("give exactly one of anatomical_axis, bids_phase_encoding_direction, "
                         "json_sidecar")
    if anatomical_axis is not None:
        # Axis-only legacy path: a physical axis without a direction (no PhaseEncode exists for it).
        key = str(anatomical_axis).strip()
        key = "i_" if key == "I" else key.lower()
        if key not in _ANATOMICAL_AXIS_LABELS:
            raise ValueError(
                f"Unknown anatomical_axis {anatomical_axis!r}; expected one of "
                f"LR/RL, AP/PA, SI/IS (or L/R/A/P/S/I), or x/y/z."
            )
        physical_axis = _ANATOMICAL_AXIS_LABELS[key]
        if physical_axis >= dim:
            raise ValueError(f"anatomical_axis {anatomical_axis!r} does not exist in a {dim}-D image")
        weights = [0.0] * dim
        weights[physical_axis] = 1.0
        return tuple(weights)

    if bids_phase_encoding_direction is None and json_sidecar is None:
        raise ValueError(
            "Provide exactly one of anatomical_axis, bids_phase_encoding_direction, or "
            "json_sidecar (with a readable PhaseEncodingDirection)."
        )
    # Strict: sidecar / BIDS label go through the central resolver (header-aware, vocabulary-checked).
    # Obliquity keeps the historical behaviour of this function: a warning at obliquity_warn_threshold.
    try:
        pe = resolve_phase_encode(
            image,
            sidecar=json_sidecar,
            label=bids_phase_encoding_direction,
            oblique_tol=obliquity_warn_threshold,
            on_oblique="warn",
        )
    except PhaseEncodeUndecidable as exc:
        raise ValueError(
            f"No PhaseEncodingDirection found in sidecar {json_sidecar!r}, and no "
            f"anatomical_axis or bids_phase_encoding_direction given as a fallback."
        ) from exc
    except PhaseEncodeError:
        raise
    _ = _pe_restrict(pe, dim=dim)
    weights = [0.0] * dim
    weights[pe.physical_axis] = 1.0
    return tuple(weights)


def get_physical_to_normalized_affine(shape_t, spacing_t, origin_t, direction_t):
    """Matrix and bias mapping physical points to normalised grid coordinates.

    ``n = D^-1 (x - origin) * 2 / (spacing * (shape - 1)) - 1`` written as ``x @ M + b``
    (the true inverse direction, as ITK uses).

    Parameters
    ----------
    shape_t, spacing_t, origin_t : Tensor (dim,)
        Tensor order (z, y, x).
    direction_t : Tensor (dim, dim)
        Reversed direction, ``direction[::-1, ::-1]``.

    Returns
    -------
    (M, b)
        Tensors (dim, dim) and (dim,). For row vectors ``x`` of physical points in tensor
        order (z, y, x), ``x @ M + b`` gives normalised coordinates in (x, y, z) order.
    """
    scale_t = 2.0 / (spacing_t * (shape_t - 1.0))
    # x_row @ inv(D)^T == (inv(D) x)^T; equals x_row @ D for an orthonormal D
    M = torch.linalg.inv(direction_t).transpose(-1, -2) * scale_t.unsqueeze(0)
    b = -(origin_t @ M) - 1.0
    M_norm = torch.flip(M, dims=[-1])
    b_norm = torch.flip(b, dims=[-1])
    return M_norm, b_norm


_PHYS_TO_NORM_XYZ_CACHE: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}


def get_physical_to_normalized_affine_xyz(
    shape, spacing, origin, direction, device="cpu", dtype=torch.float32
):
    """``get_physical_to_normalized_affine`` for ANTs (x, y, z)-ordered inputs and points.

    Computed in float64, then cast. Works for 2-D as well as 3-D.
    """
    dev_obj = device if isinstance(device, torch.device) else torch.device(device)
    sh_tup = tuple(int(x) for x in shape)
    sp_tup = tuple(float(x) for x in spacing)
    or_tup = tuple(float(x) for x in origin)
    dir_arr = np.asarray(direction, dtype=np.float64)
    cache_key = (sh_tup, sp_tup, or_tup, dir_arr.tobytes(), str(dev_obj), dtype)
    cached = _PHYS_TO_NORM_XYZ_CACHE.get(cache_key)
    if cached is not None:
        return cached

    dim = len(sh_tup)
    dir_mat = dir_arr.reshape(dim, dim)[::-1, ::-1]
    scale_rev = 2.0 / (np.asarray(sp_tup, dtype=np.float64)[::-1] * (np.asarray(sh_tup, dtype=np.float64)[::-1] - 1.0))
    m_rev = np.linalg.inv(dir_mat).T * scale_rev[None, :]
    b_rev = -(np.asarray(or_tup, dtype=np.float64)[::-1] @ m_rev) - 1.0
    m_xyz = m_rev[::-1, ::-1].copy()
    b_xyz = b_rev[::-1].copy()
    np_dt = np.float64 if dtype == torch.float64 else (np.float16 if dtype == torch.float16 else np.float32)
    packed = torch.as_tensor(np.vstack([m_xyz, b_xyz[None, :]]).astype(np_dt, copy=False), device=dev_obj, dtype=dtype)
    res = (packed[:-1], packed[-1])
    if len(_PHYS_TO_NORM_XYZ_CACHE) >= 64:
        _PHYS_TO_NORM_XYZ_CACHE.pop(next(iter(_PHYS_TO_NORM_XYZ_CACHE)))
    _PHYS_TO_NORM_XYZ_CACHE[cache_key] = res
    return res


def lps_to_ras(coords):
    """Convert LPS millimetre coordinates (ANTs / ITK) to RAS (NIfTI / nibabel, .tck / .trk)
    by negating x and y.

    Accepts any array-like (..., dim >= 2); returns a NumPy copy (floating input keeps its
    dtype, other input becomes float64). Apply at file I/O boundaries.
    """
    out = np.array(coords, copy=True)
    if not np.issubdtype(out.dtype, np.floating):
        out = out.astype(np.float64)
    out[..., 0] = -out[..., 0]
    out[..., 1] = -out[..., 1]
    return out


def ras_to_lps(coords):
    """Convert coordinates from RAS millimeters to LPS millimeters (flips x and y).

    Same operation as :func:`lps_to_ras` (it is its own inverse); returns a copy, dtype as
    there.
    """
    out = np.array(coords, copy=True)
    if not np.issubdtype(out.dtype, np.floating):
        out = out.astype(np.float64)
    out[..., 0] = -out[..., 0]
    out[..., 1] = -out[..., 1]
    return out


def physical_to_normalized_fast(phys_coords, M, b):
    """``phys_coords @ M + b`` over the last axis, for (M, b) from
    ``get_physical_to_normalized_affine``; returns the input shape (input must be viewable
    as (-1, dim))."""
    dim = phys_coords.shape[-1]
    if dim == 3 and phys_coords.dtype == torch.float32:
        from .core.kernels import fused_vec3_affine_3d

        fast_out = fused_vec3_affine_3d(phys_coords, M, b)
        if fast_out is not None:
            return fast_out
    flat_phys = phys_coords.view(-1, dim)
    flat_norm = flat_phys @ M + b
    return flat_norm.view(phys_coords.shape)


def physical_disp_to_normalized_fast(x_phys_base, disp, M, b, subtract: bool = False):
    """Fused ``(x_phys_base +/- disp) @ M + b`` avoiding intermediate ``x_phys_base +/- disp`` allocation
    and ``(N, 3) @ (3, 3)`` GEMM overhead on 3-D ``float32`` MPS / CUDA NVRTC tensors."""
    if disp.shape[-1] == 3 and disp.dtype == torch.float32:
        from .core.kernels import fused_vec3_affine_3d

        fast_out = fused_vec3_affine_3d(disp, M, b, add_base=x_phys_base, subtract_x=subtract)
        if fast_out is not None:
            return fast_out
    return physical_to_normalized_fast((x_phys_base - disp) if subtract else (x_phys_base + disp), M, b)


def physical_to_normalized_torch_cached(
    phys_coords, shape_t, spacing_t, origin_t, direction_t
):
    """Physical points (tensor order) -> normalised (x, y, z) coordinates from reversed
    metadata tensors (see ``get_physical_to_normalized_affine``).

    Caches ``(M, b)`` on ``direction_t`` while the caller's metadata tensor objects remain
    live and unmutated across iterations.
    """
    import weakref

    cached = getattr(direction_t, "_cached_norm_mb", None)
    if (
        cached is not None
        and cached[0]() is shape_t
        and cached[1] == shape_t._version
        and cached[2]() is spacing_t
        and cached[3] == spacing_t._version
        and cached[4]() is origin_t
        and cached[5] == origin_t._version
        and cached[6] == direction_t._version
    ):
        M, b = cached[7], cached[8]
    else:
        M, b = get_physical_to_normalized_affine(shape_t, spacing_t, origin_t, direction_t)
        if not (
            torch.is_grad_enabled()
            and (shape_t.requires_grad or spacing_t.requires_grad or origin_t.requires_grad or direction_t.requires_grad)
        ):
            try:
                direction_t._cached_norm_mb = (
                    weakref.ref(shape_t),
                    shape_t._version,
                    weakref.ref(spacing_t),
                    spacing_t._version,
                    weakref.ref(origin_t),
                    origin_t._version,
                    direction_t._version,
                    M,
                    b,
                )
            except AttributeError:
                pass
    return physical_to_normalized_fast(phys_coords, M, b)


def get_identity_grid_torch(target_shape, device="cpu", dtype=torch.float32):
    """Generate normalized identity coordinate grid [-1, 1] for torch.nn.functional.grid_sample.

    Coordinates along the component axis are in (x, y) or (x, y, z) order.

    Parameters
    ----------
    target_shape : tuple or list of int
        Image spatial shape in Tensor order (Z, Y, X) or (Y, X).
    device : str or torch.device, default 'cpu'
        Target compute device.
    dtype : torch.dtype, default torch.float32
        Target data type.

    Returns
    -------
    torch.Tensor
        Identity coordinate grid of shape (1, *target_shape, dim).
    """
    grids = [
        torch.linspace(-1, 1, size, device=device, dtype=dtype) for size in target_shape
    ]
    meshgrid = torch.meshgrid(*grids, indexing="ij")
    identity = torch.stack(list(reversed(meshgrid)), dim=-1).unsqueeze(0)
    return identity


def compute_grid_to_physical_reference_matrix(
    shape, spacing, origin, direction, device=None, dtype=None
) -> torch.Tensor:
    """Homogeneous matrix H mapping normalised grid coordinates to physical points.

    ``x_phys = D diag(spacing) ((shape - 1) / 2 * (n + 1)) + origin``, i.e.
    ``H[:dim, :dim] = D diag(spacing) diag((shape - 1) / 2)`` and ``H[:dim, dim]`` the
    physical centre of the image. Inputs and both coordinate vectors are in ANTs (x, y, z)
    order (normalised (x, y, z) is the ``grid_sample`` component order).

    Parameters
    ----------
    shape : tuple of int
        ANTs order (``ANTsImage.shape``).
    spacing : tuple of float
        Voxel spacing in XYZ order.
    origin : tuple of float
        Image origin in XYZ order.
    direction : np.ndarray or list of list
        Direction matrix in XYZ order.
    device : str or torch.device, optional
        Default 'cpu'.
    dtype : torch.dtype, optional
        Default torch.float32.

    Returns
    -------
    torch.Tensor (dim+1, dim+1)
    """
    dim = len(shape)
    if device is None:
        device = "cpu"
    if dtype is None:
        dtype = torch.float32

    N_t = torch.tensor(list(shape), device=device, dtype=dtype)
    S_t = torch.tensor(list(spacing), device=device, dtype=dtype)
    O_t = torch.tensor(list(origin), device=device, dtype=dtype)
    D_t = torch.tensor(np.asarray(direction), device=device, dtype=dtype)

    com_fov = D_t @ (S_t * (N_t - 1) / 2.0) + O_t

    H = torch.eye(dim + 1, device=device, dtype=dtype)
    H[:dim, :dim] = D_t @ torch.diag(S_t) @ torch.diag((N_t - 1) / 2.0)
    H[:dim, dim] = com_fov
    return H


def compute_autograd_physical_scale(shape, spacing, device=None, dtype=None):
    """Millimetres per normalised unit along each axis, ``flip((shape - 1) * spacing / 2)``.

    The flip turns tensor order into the (x, y, z) component order of normalised grids, so
    the result scales grid-ordered quantities between normalised and physical units.

    Parameters
    ----------
    shape : tuple, list, or torch.Tensor
        Image spatial shape in Tensor order (Z, Y, X) or (Y, X).
    spacing : tuple, list, or torch.Tensor
        Voxel spacing aligned with shape (tensor order).
    device : str or torch.device, optional
        Target device for returned tensor.
    dtype : torch.dtype, optional
        Target dtype (defaults to torch.float32).

    Returns
    -------
    torch.Tensor
        Shape (dim,), (x, y, z) order.
    """
    if dtype is None:
        dtype = torch.float32

    if not isinstance(shape, torch.Tensor):
        shape_t = torch.tensor(list(shape), device=device, dtype=dtype)
    else:
        shape_t = shape.to(
            device=device if device is not None else shape.device, dtype=dtype
        )

    if not isinstance(spacing, torch.Tensor):
        spacing_t = torch.tensor(list(spacing), device=device, dtype=dtype)
    else:
        spacing_t = spacing.to(
            device=device if device is not None else spacing.device, dtype=dtype
        )

    scale = (shape_t - 1.0) * spacing_t / 2.0
    return torch.flip(scale, dims=[0])


# ═══════════════════════════════════════════════════════════════════════════════
# Scalar Image Conversions
# ═══════════════════════════════════════════════════════════════════════════════


def _format_tensor_batch_channel(t):
    """Add batch / channel axes by rank: 0-3 axes -> (1, 1, *spatial) (a 3-axis tensor is a
    3-D volume); 4 axes -> unchanged if ``shape[1] == 1`` else (B, 1, D, H, W); 5+ unchanged."""
    while t.ndim < 2:
        t = t.unsqueeze(0)
    if t.ndim == 2:
        # Unbatched 2D image: (H, W) -> (1, 1, H, W)
        return t.unsqueeze(0).unsqueeze(0)
    elif t.ndim == 3:
        # Unbatched 3D image: (D, H, W) -> (1, 1, D, H, W)
        return t.unsqueeze(0).unsqueeze(0)
    elif t.ndim == 4:
        # If shape is (B, 1, H, W), channel dimension is already present
        if t.shape[1] == 1:
            return t
        # If shape is (B, D, H, W) without channel, insert channel dimension -> (B, 1, D, H, W)
        return t.unsqueeze(1)
    elif t.ndim >= 5:
        # Already batched with channel: (B, C, D, H, W)
        return t
    return t


def image_to_tensor(img, device="cpu", dtype=None, to_zyx=False):
    """Convert an ANTsImage, tensor or array to a float tensor with batch / channel axes.

    Parameters
    ----------
    img : ANTsImage, Tensor or array-like
        Scalar image. Arrays are taken to be in the same axis order as ``ANTsImage.numpy()``.
    device : str or torch.device, default 'cpu'
    dtype : torch.dtype, optional
        Default float32.
    to_zyx : bool, default False
        True: reverse the spatial axes, ANTs (x, y, z) -> tensor order (z, y, x) (for tensors
        also with a (B, 1, ...) prefix). False keeps the ANTs axis order, which is NOT the
        tensor order the rest of syntx uses.

    Returns
    -------
    Tensor (1, 1, *spatial), or (B, 1, *spatial) for batched tensor input (see
    ``_format_tensor_batch_channel``).
    """
    if dtype is None:
        dtype = torch.float32
    _is_accel = device is not None and torch.device(device).type != "cpu"
    if ants is not None and isinstance(img, ants.ANTsImage):
        raw_arr = img.numpy()
        arr = np.ascontiguousarray(raw_arr, dtype=np.float32)
        if _is_accel:
            t = torch.from_numpy(arr).to(device=device, dtype=dtype)
            if to_zyx:
                if t.ndim == 2:
                    t = t.t().contiguous()
                elif t.ndim == 3:
                    t = t.permute(2, 1, 0).contiguous()
            return _format_tensor_batch_channel(t)
        if to_zyx:
            if arr.ndim == 2:
                arr = arr.T
            elif arr.ndim == 3:
                arr = np.transpose(arr, (2, 1, 0))
        t = torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=dtype)
        return _format_tensor_batch_channel(t)
    elif torch is not None and isinstance(img, torch.Tensor):
        t = img.to(device=device, dtype=dtype)
        if to_zyx:
            if t.ndim == 2:
                t = t.t().contiguous()
            elif t.ndim == 3:
                t = t.permute(2, 1, 0).contiguous()
            elif t.ndim == 4 and t.shape[1] == 1:
                t = t.transpose(-2, -1).contiguous()
            elif t.ndim == 5 and t.shape[1] == 1:
                t = t.permute(0, 1, 4, 3, 2).contiguous()
        return _format_tensor_batch_channel(t)
    else:
        arr = np.ascontiguousarray(_to_numpy(img), dtype=np.float32)
        if _is_accel:
            t = torch.from_numpy(arr).to(device=device, dtype=dtype)
            if to_zyx:
                if t.ndim == 2:
                    t = t.t().contiguous()
                elif t.ndim == 3:
                    t = t.permute(2, 1, 0).contiguous()
            return _format_tensor_batch_channel(t)
        if to_zyx:
            if arr.ndim == 2:
                arr = arr.T
            elif arr.ndim == 3:
                arr = np.transpose(arr, (2, 1, 0))
        t = torch.from_numpy(np.ascontiguousarray(arr)).to(device=device, dtype=dtype)
        return _format_tensor_batch_channel(t)


def tensor_to_image(tensor, ref_image):
    """Convert a tensor / array to a float32 scalar ANTsImage.

    No axis transpose is done: the spatial axes must already be in ANTs (x, y, z) order (the
    ``image_to_tensor(..., to_zyx=False)`` layout). Leading size-1 axes are dropped; if the
    shape still differs from ``ref_image.shape`` all size-1 axes are squeezed.

    Parameters
    ----------
    tensor : Tensor or array-like
        (1, 1, *spatial), (1, *spatial) or (*spatial).
    ref_image : ANTsImage or None
        Supplies origin / spacing / direction. None: squeezed array with default geometry.

    Returns
    -------
    ANTsImage
    """
    if ants is None:
        raise ImportError("ANTsPy is required for tensor_to_image.")
    arr = _to_numpy(tensor)
    if ref_image is not None and isinstance(ref_image, ants.ANTsImage):
        target_shape = tuple(ref_image.shape)
        while arr.ndim > len(target_shape) and arr.shape[0] == 1:
            arr = arr[0]
        if arr.shape != target_shape:
            arr = arr.squeeze()
        return ants.from_numpy(
            arr.astype(np.float32),
            origin=ref_image.origin,
            spacing=ref_image.spacing,
            direction=ref_image.direction,
        )
    arr = arr.squeeze()
    return ants.from_numpy(arr.astype(np.float32))


def get_spatial_coordinate_grid(img, level=1, device="cpu"):
    """Physical points (x, y, z order) of a subsampled voxel lattice of an ANTsImage.

    Voxel indices ``0, level, 2 * level, ...`` (``img.shape[k] // level`` per axis, no
    half-voxel offset) are mapped with ``origin + (index * spacing) @ direction.T``.

    Points are ordered with x varying fastest (tensor (z, y, x) raster order).

    Parameters
    ----------
    img : ANTsImage
    level : int, default 1
        Subsampling factor.
    device : str or torch.device, default 'cpu'

    Returns
    -------
    (phys_coords_xyz, shape_zyx)
        float32 Tensor (N, dim) of physical points, and the subsampled grid shape in tensor
        (z, y, x) order.
    """
    dim = img.dimension
    device_obj = torch.device(device) if isinstance(device, str) else device
    sp_xyz = torch.tensor(img.spacing, dtype=torch.float32, device=device_obj)
    orig_xyz = torch.tensor(img.origin, dtype=torch.float32, device=device_obj)
    dir_xyz = torch.tensor(img.direction, dtype=torch.float32, device=device_obj)

    shape_zyx = tuple(s // level for s in reversed(tuple(img.shape)))   # ANTs (x, y, z) -> (z, y, x)
    if dim == 3:
        grid_z = torch.linspace(0, shape_zyx[0] - 1, shape_zyx[0], device=device_obj)
        grid_y = torch.linspace(0, shape_zyx[1] - 1, shape_zyx[1], device=device_obj)
        grid_x = torch.linspace(0, shape_zyx[2] - 1, shape_zyx[2], device=device_obj)
        mesh_z, mesh_y, mesh_x = torch.meshgrid(grid_z, grid_y, grid_x, indexing="ij")
        vox_coords_xyz = (
            torch.stack([mesh_x, mesh_y, mesh_z], dim=-1).reshape(-1, 3) * level
        )
    else:
        grid_y = torch.linspace(0, shape_zyx[0] - 1, shape_zyx[0], device=device_obj)
        grid_x = torch.linspace(0, shape_zyx[1] - 1, shape_zyx[1], device=device_obj)
        mesh_y, mesh_x = torch.meshgrid(grid_y, grid_x, indexing="ij")
        vox_coords_xyz = torch.stack([mesh_x, mesh_y], dim=-1).reshape(-1, 2) * level

    phys_coords_xyz = orig_xyz + (vox_coords_xyz * sp_xyz) @ dir_xyz.t()
    return phys_coords_xyz, shape_zyx


# ═══════════════════════════════════════════════════════════════════════════════
# Jacobian Determinant
# ═══════════════════════════════════════════════════════════════════════════════


def jacobian_determinant(disp, spacing=None, ref_image=None):
    """Jacobian determinant map det(I + grad u) of a physical (mm) displacement field (NumPy).

    Input handling:

    - ANTsImage: its ``.numpy()`` (ANTs layout: axes and components in (x, y, z) order).
    - torch / JAX tensor with ``ref_image`` given and ``shape[0] == 1``: converted from tensor
      layout with ``disp_tensor_to_itk`` (ANTs layout).
    - anything else: used as is after dropping a leading size-1 axis (no axis or component
      reversal, so a raw tensor-layout field is not converted).
    - a components-first array (dim, *spatial) is moved to channels-last when
      ``shape[0]`` is 2 or 3, ``shape[1] > 4`` and ``shape[-1]`` is not 2 or 3.
    - an array with ``dim + 2`` axes is treated as a batch and stacked.

    Computed as det(F) with F = ``deformation_gradient(disp, spacing, ref_image)``: physical
    du/dx from ``np.gradient`` (central, one-sided at borders) along each array axis divided
    by that axis's spacing, rotated by the full direction matrix (any orientation, including
    oblique), in 2-D and 3-D. Direction: an ANTsImage ``disp``'s own header, else
    ``ref_image``'s, else identity.

    Parameters
    ----------
    disp : ANTsImage, Tensor, jax.Array or ndarray
        See above.
    spacing : sequence of float, optional
        ANTs (x, y, z) order. None: ``ref_image.spacing``, else ones.
    ref_image : ANTsImage, optional
        Spacing, direction, and the tensor conversion described above.

    Returns
    -------
    ndarray (*spatial) (or (B, *spatial) for batched input). Values <= 0 mark folding.
    """
    F = deformation_gradient(disp, spacing=spacing, ref_image=ref_image)
    return np.linalg.det(F)


def jacobian_determinant_image(disp, ref_image):
    """``jacobian_determinant(disp, ref_image=ref_image)`` as a float32 ANTsImage with
    ``ref_image``'s geometry.

    The determinant array must come out in ANTs (x, y, z) axis order (ANTsImage input, or a
    (1, *spatial, dim) tensor, which is converted using ``ref_image``).

    Parameters
    ----------
    disp : ANTsImage, Tensor or ndarray
        Displacement field (see ``jacobian_determinant``).
    ref_image : ants.ANTsImage
        Spacing, direction and output geometry.

    Returns
    -------
    ants.ANTsImage
        Scalar ANTs image containing Jacobian determinant values.
    """
    if ants is None:
        raise ImportError("ANTsPy is required for jacobian_determinant_image.")
    detJ = jacobian_determinant(disp, ref_image=ref_image)
    return ants.from_numpy(
        detJ.astype(np.float32),
        origin=ref_image.origin,
        spacing=ref_image.spacing,
        direction=ref_image.direction,
    )


# ═══════════════════════════════════════════════════════════════════════════════
# Deformation Gradient & Polar Decomposition
# ═══════════════════════════════════════════════════════════════════════════════


def polar_rotation_field(F: np.ndarray) -> np.ndarray:
    """Per-element polar-decomposition rotation ``R`` of an arbitrary batch of square
    matrices ``F`` (``F = R U``, via SVD: ``R = U @ Vh`` with the last row of ``Vh``
    negated wherever that would otherwise give a reflection, i.e. ``det(R) < 0``).

    Extracted as a standalone, reusable primitive (used internally by
    ``deformation_gradient(..., to_rotation=True)``, which computes the rotation of a
    single deformable warp's own Jacobian) so callers composing MULTIPLE Jacobians first
    -- e.g. an affine stage's constant rotation matrix with a deformable stage's own
    per-voxel Jacobian field, as in a `robust_affine` + `greedy` two-stage registration --
    get the mathematically correct rotation of the COMPOSED Jacobian, not the (generally
    different) composition of each stage's own separately-extracted rotation. Verified
    numerically (2026-10-07, antsxdwi tract-prior reorientation work): composing each
    stage's own polar rotation separately (``R_affine @ R_warp``) disagreed with the true
    empirical rotation (measured via finite differences through the real composed
    transform) by up to 0.15 in matrix entries -- composing the full Jacobians FIRST
    (``R_affine @ F_warp``, i.e. the affine's rotation times the warp's full, not yet
    decomposed, Jacobian) and polar-decomposing that PRODUCT matched to within ~0.01
    (consistent with finite-difference noise).

    Parameters
    ----------
    F : ndarray, shape (..., dim, dim)
        Any batch of square matrices (a single affine linear part broadcast against a
        per-voxel Jacobian field, a raw per-voxel Jacobian field on its own, etc.).

    Returns
    -------
    ndarray, same shape as ``F`` -- the per-element rotation.
    """
    U, _, Vh = np.linalg.svd(F)
    R = U @ Vh
    dets = np.linalg.det(R)
    reflection_mask = dets < 0
    if np.any(reflection_mask):
        Vh_copy = Vh.copy()
        Vh_copy[reflection_mask, -1, :] *= -1
        R[reflection_mask] = U[reflection_mask] @ Vh_copy[reflection_mask]
    return R


def polar_rotation_field_torch(
    F,
    device: str = "cpu",
    chunk_size: int = 65536,
    dtype=None,
):
    """Chunked, batched torch equivalent of :func:`polar_rotation_field` -- same math,
    numerically verified against it on real data (max abs diff ~1e-15 in float64 on CPU,
    ~6e-7 in float32; see ``tests/test_spatial_polar_rotation_torch.py``).

    Processes the flattened batch dimension in chunks of ``chunk_size`` so peak memory
    never scales with the full input size -- only one chunk's ``U``/``S``/``Vh`` (each
    ``chunk_size x dim x dim``) is ever materialized on ``device`` at a time, for the case
    this needs to run over a full volume's worth of per-voxel 3x3 matrices (hundreds of
    thousands to tens of millions).

    **Not currently GPU-accelerated on Apple Silicon**: measured (2026-10-07) that
    ``torch.linalg.svd`` has no native MPS kernel in this torch version -- it silently
    falls back to CPU internally, ~150x SLOWER than calling this function with
    ``device="cpu"`` directly, due to fallback-dispatch overhead. ``device="mps"`` is
    therefore redirected to ``"cpu"`` automatically inside this function (not left to
    silently eat that penalty). ``"cuda"`` is untested here but should genuinely
    accelerate once available, since CUDA does have a native batched SVD kernel. The
    chunking itself (bounding peak memory) is the real, always-applicable speed/safety
    win this function provides over a naive whole-volume ``polar_rotation_field`` call or
    a Python per-voxel loop, independent of which device ends up actually running the math.

    Parameters
    ----------
    F : ndarray or torch.Tensor, shape (..., dim, dim)
        Same contract as ``polar_rotation_field``. A numpy input is chunked and returned
        as numpy; a torch input is chunked and returned as a torch tensor on its original
        device, to avoid a surprising host<->device round trip for an already-GPU-resident
        caller.
    device : str, default "cpu"
        Compute device for the per-chunk SVD. ``mdf_distance_matrix``'s chunking
        convention (this module's own sibling pattern in
        ``antsxdwi.streamlines.clustering``) is followed here: never materialize more than
        one chunk's intermediates on-device at once.
    chunk_size : int, default 65536
        Voxels (flattened batch elements) processed per chunk.
    dtype : torch.dtype, optional
        Defaults to float64 for SVD numerical stability (matching
        ``polar_rotation_field``'s implicit numpy float64 behavior), unless the input is
        already a torch tensor of a specific dtype, in which case that dtype is kept.
    """
    if torch is None:
        raise ImportError("polar_rotation_field_torch requires torch to be installed")

    is_torch_input = isinstance(F, torch.Tensor)
    orig_device = F.device if is_torch_input else None
    orig_dtype = F.dtype if is_torch_input else None

    from ._aot import get_aot_ext

    _c = get_aot_ext()
    if _c is not None and (F.shape[-2:] == (3, 3) if hasattr(F, "shape") else np.asarray(F).shape[-2:] == (3, 3)):
        dev = torch.device(device)
        if dtype is not None:
            compute_dtype = dtype
        elif dev.type == "mps":
            compute_dtype = torch.float32
        elif is_torch_input and orig_dtype in (torch.float32, torch.float64):
            compute_dtype = orig_dtype
        else:
            compute_dtype = torch.float64

        if is_torch_input:
            f_in = F.detach()
            orig_shape = tuple(f_in.shape)
            f_flat = f_in.reshape(-1, 3, 3)
            n = int(f_flat.shape[0])
            out_flat = torch.empty((n, 3, 3), device=orig_device, dtype=orig_dtype if orig_dtype is not None else compute_dtype)
            for start in range(0, n, chunk_size):
                end = min(start + chunk_size, n)
                chunk = f_flat[start:end].to(device=dev, dtype=torch.float32 if dev.type == "mps" else compute_dtype)
                r_chunk = _c.polar_decomp_3x3(chunk)
                out_flat[start:end] = r_chunk.to(device=orig_device, dtype=out_flat.dtype)
            return out_flat.reshape(orig_shape)

        f_np = np.asarray(F)
        orig_shape = f_np.shape
        f_flat_np = f_np.reshape(-1, 3, 3)
        n = int(f_flat_np.shape[0])
        out_np = np.empty((n, 3, 3), dtype=np.float32 if compute_dtype == torch.float32 else np.float64)
        for start in range(0, n, chunk_size):
            end = min(start + chunk_size, n)
            chunk = torch.as_tensor(
                f_flat_np[start:end],
                device=dev,
                dtype=torch.float32 if dev.type == "mps" else compute_dtype,
            )
            r_chunk = _c.polar_decomp_3x3(chunk)
            out_np[start:end] = r_chunk.detach().cpu().numpy()
        return out_np.reshape(orig_shape)

    F_np = F.detach().cpu().numpy() if is_torch_input else np.asarray(F)
    orig_shape = F_np.shape
    dim = orig_shape[-1]
    F_flat = F_np.reshape(-1, dim, dim)
    n = F_flat.shape[0]

    dev = torch.device(device)
    if dev.type == "mps":
        # Measured (2026-10-07): torch.linalg.svd has NO native MPS kernel in this torch
        # version -- it silently dispatches to a CPU fallback internally (with a
        # UserWarning), ~150x slower than just calling this function with device="cpu"
        # directly (1.86s vs 0.012s for the same 8000-voxel chunk). Requesting "mps" here
        # would silently be much SLOWER than "cpu", not faster -- route to cpu explicitly
        # rather than let a caller pay that penalty by default in an ecosystem where MPS
        # is usually the right choice for everything else.
        dev = torch.device("cpu")
    if dtype is not None:
        compute_dtype = dtype
    elif dev.type == "mps":
        # Unreachable today (mps is redirected to cpu above) but kept for when/if torch
        # adds a native MPS SVD kernel -- float64 is unsupported on MPS regardless, and
        # float32 was verified (2026-10-07) to still agree with the float64 numpy
        # reference to ~1e-6, far tighter than this rotation field is ever consumed at
        # (a cosine-similarity direction score).
        compute_dtype = torch.float32
    else:
        compute_dtype = torch.float64
    out_flat = np.empty_like(F_flat)

    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        chunk = torch.as_tensor(F_flat[start:end], device=dev, dtype=compute_dtype)
        U, _, Vh = torch.linalg.svd(chunk)
        R = U @ Vh
        dets = torch.linalg.det(R)
        neg = dets < 0
        if bool(neg.any()):
            Vh_fixed = Vh.clone()
            Vh_fixed[neg, -1, :] *= -1
            R = torch.where(neg[:, None, None], U @ Vh_fixed, R)
        out_flat[start:end] = R.detach().cpu().numpy()

    result = out_flat.reshape(orig_shape)
    if is_torch_input:
        return_dtype = orig_dtype if orig_dtype is not None else compute_dtype
        return torch.as_tensor(result, device=orig_device, dtype=return_dtype)
    return result


def deformation_gradient(
    warp,
    to_rotation: bool = False,
    to_inverse_rotation: bool = False,
    spacing: tuple | None = None,
    direction: np.ndarray | None = None,
    ref_image: Any = None,
) -> np.ndarray:
    """Physical deformation gradient field F = I + du/dx of a displacement field (NumPy).

    ``F = I + G @ direction.T`` with ``G[k, j] = (du_k / d index_j) / spacing_j``
    (``np.gradient``), which is du/dx in physical coordinates for an orthonormal direction.
    The field must be in ANTs layout (spatial axes and components in (x, y, z) order).

    Parameters
    ----------
    warp : ANTsImage, Tensor or ndarray
        - ANTsImage: spacing and direction come from its header (passing ``spacing`` /
          ``direction`` too raises ValueError).
        - Tensor with an ANTsImage ``ref_image`` and ``shape[0] == 1``: converted from tensor
          layout with ``disp_tensor_to_itk`` and handled as an ANTsImage (passing ``spacing`` /
          ``direction`` too raises ValueError).
        - otherwise (ndarray, or tensor without such a ref_image): used as is (no layout
          conversion) after dropping a leading size-1 axis; components-first input is moved
          to channels-last by the same rule as ``jacobian_determinant``; ``dim + 2`` axes are
          treated as a batch.
    to_rotation : bool, default False
        Return the rotation R of the polar decomposition F = R U instead (SVD, ``U @ Vh`` with
        the last row of Vh negated where the determinant would be -1).
    to_inverse_rotation : bool, default False
        Return R.T (takes effect even if ``to_rotation`` is False).
    spacing : sequence of float, optional
        ANTs order. None: ``ref_image.spacing``, else ones.
    direction : array-like (dim, dim), optional
        None: ``ref_image.direction``, else identity.
    ref_image : ANTsImage, optional

    Returns
    -------
    ndarray float64 (*spatial, dim, dim) (or (B, *spatial, dim, dim)).
    """
    if ants is not None and isinstance(warp, ants.ANTsImage):
        if spacing is not None or direction is not None:
            raise ValueError("deformation_gradient: an ANTsImage carries its own geometry; do not "
                             "also pass spacing / direction")
        dim = warp.dimension
        spc = tuple(warp.spacing)
        tdir = np.asarray(warp.direction, dtype=np.float64)
        warpnp = warp.numpy()
    elif _is_tensor(warp):
        if (
            ref_image is not None
            and ants is not None
            and isinstance(ref_image, ants.ANTsImage)
            and warp.ndim >= 3
            and warp.shape[0] == 1
        ):
            if spacing is not None or direction is not None:
                raise ValueError("deformation_gradient: with a tensor and ref_image the geometry comes "
                                 "from ref_image; do not also pass spacing / direction")
            disp_img = disp_tensor_to_itk(warp, ref_image=ref_image)
            return deformation_gradient(
                disp_img,
                to_rotation=to_rotation,
                to_inverse_rotation=to_inverse_rotation,
            )
        warpnp = _to_numpy(warp)
        warpnp = _squeeze_batch(warpnp)
        if (
            warpnp.ndim >= 3
            and warpnp.shape[-1] not in (2, 3)
            and warpnp.shape[0] in (2, 3)
            and warpnp.shape[1] > 4
        ):
            warpnp = np.moveaxis(warpnp, 0, -1)
        dim = warpnp.shape[-1]
        spc = _get_spacing(ref_image=ref_image, spacing=spacing, ndim=dim)
        if direction is not None:
            tdir = np.asarray(direction, dtype=np.float64)
        elif (
            ref_image is not None
            and ants is not None
            and isinstance(ref_image, ants.ANTsImage)
        ):
            tdir = np.asarray(ref_image.direction, dtype=np.float64)
        else:
            tdir = np.eye(dim, dtype=np.float64)
    else:
        warpnp = _to_numpy(warp)
        warpnp = _squeeze_batch(warpnp)
        if (
            warpnp.ndim >= 3
            and warpnp.shape[-1] not in (2, 3)
            and warpnp.shape[0] in (2, 3)
            and warpnp.shape[1] > 4
        ):
            warpnp = np.moveaxis(warpnp, 0, -1)
        dim = warpnp.shape[-1]
        spc = _get_spacing(ref_image=ref_image, spacing=spacing, ndim=dim)
        if direction is not None:
            tdir = np.asarray(direction, dtype=np.float64)
        elif (
            ref_image is not None
            and ants is not None
            and isinstance(ref_image, ants.ANTsImage)
        ):
            tdir = np.asarray(ref_image.direction, dtype=np.float64)
        else:
            tdir = np.eye(dim, dtype=np.float64)

    if spc is None:
        spc = (1.0,) * dim

    if warpnp.ndim == dim + 2:
        return np.stack(
            [
                deformation_gradient(
                    warpnp[b],
                    to_rotation=to_rotation,
                    to_inverse_rotation=to_inverse_rotation,
                    spacing=spc,
                    direction=tdir,
                    ref_image=ref_image,
                )
                for b in range(warpnp.shape[0])
            ],
            axis=0,
        )

    gradient_list = [
        np.gradient(warpnp[..., k], *spc, axis=range(dim)) for k in range(dim)
    ]
    dg = np.stack([np.stack(grad_k, axis=-1) for grad_k in gradient_list], axis=-1)
    dg = (tdir @ dg).swapaxes(-1, -2)
    dg += np.eye(dim, dtype=dg.dtype)

    if to_rotation or to_inverse_rotation:
        dg = polar_rotation_field(dg)
        if to_inverse_rotation:
            dg = np.swapaxes(dg, -1, -2)

    return dg


# ═══════════════════════════════════════════════════════════════════════════════
# Deformation Statistics
# ═══════════════════════════════════════════════════════════════════════════════


def deformation_stats(disp, spacing=None, ref_image=None):
    """Summary statistics of a displacement field and its Jacobian determinant.

    The magnitude statistics use the raw array (leading size-1 axis dropped, components-first
    moved to channels-last when ``shape[0]`` is 2 or 3 and ``shape[1] > 4``); the
    determinant is ``jacobian_determinant(disp, spacing, ref_image)`` with that function's
    layout rules (no auto-detection of tensor vs ANTs layout beyond those).

    Parameters
    ----------
    disp : ANTsImage, Tensor or ndarray
        Displacement field; mm values give mm statistics.
    spacing : sequence of float, optional
        ANTs (x, y, z) order.
    ref_image : ants.ANTsImage, optional
        Passed to ``jacobian_determinant``.

    Returns
    -------
    dict
        Statistics dictionary containing:
        - 'detJ': np.ndarray — Jacobian determinant map
        - 'min_j': float — minimum det(J)
        - 'max_j': float — maximum det(J)
        - 'mean_j': float — mean det(J)
        - 'std_j': float — std dev of det(J)
        - 'folding_pct': float — percentage of voxels with det(J) ≤ 0
        - 'l2_norm': float — sqrt of the sum of squares over all voxels and components
        - 'mean_displacement': float — mean per-voxel displacement magnitude
    """
    arr = _to_numpy(disp)
    arr = _squeeze_batch(arr)

    # Handle component-first format
    if arr.ndim >= 3 and arr.shape[0] in (2, 3) and arr.shape[1] > 4:
        arr = np.moveaxis(arr, 0, -1)

    mag = np.sqrt(np.sum(arr**2, axis=-1))
    l2_norm = float(np.sqrt(np.sum(arr**2)))
    mean_disp = float(np.mean(mag))

    detJ = jacobian_determinant(disp, spacing=spacing, ref_image=ref_image)

    folding_mask = detJ <= 0.0
    folding_pct = float(np.mean(folding_mask) * 100.0)

    return {
        "detJ": detJ,
        "min_j": float(np.min(detJ)),
        "max_j": float(np.max(detJ)),
        "mean_j": float(np.mean(detJ)),
        "std_j": float(np.std(detJ)),
        "folding_pct": folding_pct,
        "l2_norm": l2_norm,
        "mean_displacement": mean_disp,
    }


from .phase_encode import (  # noqa: E402,F401  (re-exported: the central phase-encode API)
    PhaseEncode, PhaseEncodeError, PhaseEncodeUndecidable, PhaseEncodeConflict,
    PhaseEncodeVocabularyError, PhaseEncodeObliqueError, PhaseEncodeRelationError, PE_UNRESTRICTED,
    parse_pe_label, resolve_phase_encode, restrict_transformation, restrict_for_image,
    restrict_with_provenance, relate_phase_encodes, pe_to_dict, pe_from_dict,
)

__all__ = [
    "_to_numpy",
    "_is_tensor",
    "_squeeze_batch",
    "_get_spacing",
    "_get_physical_grid_torch_yfirst",
    "_physical_to_normalized_torch_yfirst",
    "_grid_to_physical_affine_torch_yfirst",
    "reverse_components",
    "reverse_metadata",
    "itk_shape_to_tensor_shape",
    "get_image_metadata",
    "export_ants_displacement_field",
    "disp_tensor_to_itk",
    "disp_itk_to_tensor",
    "create_ants_affine",
    "export_ants_affine_transform",
    "grid_to_physical_affine",
    "grid_to_physical_affine_torch",
    "physical_to_grid_affine",
    "get_physical_grid_torch",
    "get_physical_to_normalized_affine",
    "get_physical_to_normalized_affine_xyz",
    "lps_to_ras",
    "ras_to_lps",
    "physical_to_normalized_fast",
    "physical_to_normalized_torch",
    "physical_to_normalized_torch_cached",
    "get_identity_grid_torch",
    "compute_grid_to_physical_reference_matrix",
    "compute_autograd_physical_scale",
    "image_to_tensor",
    "tensor_to_image",
    "get_spatial_coordinate_grid",
    "jacobian_determinant",
    "jacobian_determinant_image",
    "deformation_gradient",
    "polar_rotation_field",
    "polar_rotation_field_torch",
    "deformation_stats",
    "normalized_to_physical_disp",
    "restriction_from_orientation",
    "PhaseEncode",
    "PhaseEncodeError",
    "PhaseEncodeUndecidable",
    "PhaseEncodeConflict",
    "PhaseEncodeVocabularyError",
    "PhaseEncodeObliqueError",
    "PhaseEncodeRelationError",
    "PE_UNRESTRICTED",
    "parse_pe_label",
    "resolve_phase_encode",
    "restrict_transformation",
    "restrict_for_image",
    "restrict_with_provenance",
    "relate_phase_encodes",
    "pe_to_dict",
    "pe_from_dict",
    "get_image_affine",
    "vox_to_physical",
    "vox_zyx_to_physical",
    "physical_to_vox",
    "physical_offset_to_voxel",
    "voxel_gradient_to_physical",
    "landmark_image_to_tensor",
    "sample_tensor_at_physical",
    "dominant_axes",
    "axis_orientation_code",
    "anatomical_axis_labels",
    "format_axis_xlabel",
    "ortho_view_spec",
    "slice_from_spec",
    "extract_ortho_slices",
    "project_to_slice",
    "safe_whichtoinvert",
    "poisson_thickness_3d",
    "lindeberg_thickness_3d",
]


# ---------------------------------------------------------------------------
# Landmark & Orthographic Coordinate Primitives (consolidated from landmarks.spatial)
# ---------------------------------------------------------------------------

import logging as _logging

_landmark_logger = _logging.getLogger("syntx.landmarks.spatial")

_LPS_LABELS = (("R", "L"), ("A", "P"), ("I", "S"))
_VIEW_TABLE = {
    "axial": dict(normal=2, u=0, v=1, u_sign=None, v_sign=-1),
    "coronal": dict(normal=1, u=0, v=2, u_sign=None, v_sign=+1),
    "sagittal": dict(normal=0, u=1, v=2, u_sign=-1, v_sign=+1),
}
_VIEW_ALIASES = {"ax": "axial", "cor": "coronal", "sag": "sagittal"}


def get_image_affine(image) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract ``(origin, spacing, direction)`` as float64 arrays of shape ``[3]``, ``[3]``, ``[3, 3]``."""
    if isinstance(image, tuple) and len(image) == 3:
        org, sp, D = image
        org = np.asarray(org, dtype=np.float64).ravel()
        sp = np.asarray(sp, dtype=np.float64).ravel()
        D = np.asarray(D, dtype=np.float64)
        if sp.size == 2:
            D2 = D.reshape(2, 2)
            D = np.eye(3)
            D[:2, :2] = D2
            sp = np.append(sp, 1.0)
            org = np.append(org, 0.0)
        elif sp.size >= 4:
            D_full = D.reshape(sp.size, sp.size)
            return org[:3], sp[:3], D_full[:3, :3]
        return org[:3], sp[:3], D.reshape(3, 3)
    if hasattr(image, "spacing"):
        sp = np.array(image.spacing, dtype=np.float64)
        org = np.array(image.origin, dtype=np.float64)
        D = np.array(image.direction, dtype=np.float64)
        if sp.size == 2:
            D2 = D.reshape(2, 2)
            D = np.eye(3)
            D[:2, :2] = D2
            sp = np.append(sp, 1.0)
            org = np.append(org, 0.0)
        elif sp.size >= 4:
            D_full = D.reshape(sp.size, sp.size)
            return org[:3], sp[:3], D_full[:3, :3]
        return org[:3], sp[:3], D.reshape(3, 3)
    if isinstance(image, np.ndarray) or type(image).__name__ == "Tensor":
        return np.zeros(3), np.ones(3), np.eye(3)
    raise TypeError(
        f"get_image_affine: expected an ANTsImage, an (origin, spacing, direction) "
        f"tuple or an array, got {type(image).__name__}"
    )


def _as_points(x, n_cols: int = 3) -> np.ndarray:
    pts = np.asarray(x, dtype=np.float64)
    if pts.ndim == 1:
        pts = pts[np.newaxis]
    if pts.ndim != 2 or pts.shape[1] < n_cols:
        raise ValueError(f"expected [N, {n_cols}] array, got shape {pts.shape}")
    return pts[:, :n_cols]


def vox_to_physical(image, indices_xyz) -> np.ndarray:
    """ANTs array indices ``(ix, iy, iz)`` -> physical mm ``(x, y, z)``."""
    org, sp, D = get_image_affine(image)
    idx = _as_points(indices_xyz)
    if idx.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float32)
    return (org + (idx * sp) @ D.T).astype(np.float32)


def vox_zyx_to_physical(image, indices_zyx) -> np.ndarray:
    """Indices of an explicitly transposed ``(nz, ny, nx)`` tensor -> physical mm."""
    idx = _as_points(indices_zyx)
    return vox_to_physical(image, idx[:, ::-1])


def physical_to_vox(image, points_mm) -> np.ndarray:
    """Physical mm ``(x, y, z)`` -> continuous ANTs array indices ``(ix, iy, iz)``."""
    org, sp, D = get_image_affine(image)
    pts = _as_points(points_mm)
    if pts.shape[0] == 0:
        return np.zeros((0, 3), dtype=np.float64)
    return ((pts - org) @ np.linalg.inv(D).T) / sp


def physical_offset_to_voxel(image, offsets_mm) -> np.ndarray:
    """Physical displacement vectors (mm, LPS axes) -> voxel displacement ``(dix, diy, diz)``."""
    _, sp, D = get_image_affine(image)
    off = _as_points(offsets_mm)
    return (off @ np.linalg.inv(D).T) / sp


def voxel_gradient_to_physical(image, grad_axes: np.ndarray) -> np.ndarray:
    """Convert per-array-axis finite differences to physical gradient in intensity per mm along LPS axes."""
    _, sp, D = get_image_affine(image)
    g = np.asarray(grad_axes, dtype=np.float64) / sp
    return g @ D.T


def landmark_image_to_tensor(image, device=None):
    """``ants.ANTsImage`` / ndarray / tensor -> float32 tensor ``[1, 1, nx, ny, nz]`` preserving XYZ layout."""
    if isinstance(image, torch.Tensor):
        t = image.detach()
        if t.ndim == 4:
            t = t[..., 0]
        t = t.to(device=device, dtype=torch.float32) if device is not None else t.to(dtype=torch.float32)
        while t.ndim < 5:
            t = t.unsqueeze(0)
        return t if t.is_contiguous() else t.contiguous()
    if hasattr(image, "numpy"):
        arr = image.numpy()
    else:
        arr = np.asarray(image)
    if arr.ndim == 4:
        arr = arr[..., 0]
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    while t.ndim < 5:
        t = t.unsqueeze(0)
    return t.to(device) if device is not None else t


def sample_tensor_at_physical(vol, image, points_mm, mode: str = "bilinear", padding_mode: str = "border"):
    """Trilinearly sample a ``[1, C, nx, ny, nz]`` tensor (XYZ layout) at physical mm coordinates."""
    import torch.nn.functional as _F

    pts = _as_points(points_mm)
    C = vol.shape[1]
    if pts.shape[0] == 0:
        return torch.zeros((0, C), dtype=vol.dtype, device=vol.device)
    idx = physical_to_vox(image, pts)
    n = np.array(vol.shape[2:5], dtype=np.float64)
    denom = np.maximum(n - 1.0, 1.0)
    norm = idx / denom * 2.0 - 1.0
    grid = torch.from_numpy(norm[:, ::-1].copy().astype(np.float32)).to(vol.device)
    grid = grid.view(1, 1, 1, -1, 3)
    out = _F.grid_sample(vol, grid, mode=mode, padding_mode=padding_mode, align_corners=True)
    return out.reshape(C, -1).permute(1, 0)


def dominant_axes(direction) -> Tuple[np.ndarray, np.ndarray]:
    """For each physical LPS axis ``p`` return the dominant array axis ``a[p]`` and sign ``s[p]``."""
    D = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    a = np.argmax(np.abs(D), axis=1)
    s = np.sign(D[np.arange(3), a]).astype(int)
    s[s == 0] = 1
    if len(set(a.tolist())) != 3:
        _landmark_logger.warning("direction matrix is not a permutation of axes; falling back to identity mapping")
        a = np.arange(3)
        s = np.sign(np.diag(D)).astype(int)
        s[s == 0] = 1
    if np.max(np.abs(np.abs(D).sum(axis=1) - 1.0)) > 1e-3:
        _landmark_logger.warning("oblique direction matrix; anatomical display axes are approximate")
    return a, s


def axis_orientation_code(image_or_direction) -> str:
    """Three-letter code naming the anatomical direction each array axis points to."""
    D = (
        image_or_direction
        if isinstance(image_or_direction, np.ndarray) and np.asarray(image_or_direction).size == 9
        else get_image_affine(image_or_direction)[2]
    )
    D = np.asarray(D, dtype=np.float64).reshape(3, 3)
    code = ""
    for a in range(3):
        p = int(np.argmax(np.abs(D[:, a])))
        code += _LPS_LABELS[p][1] if D[p, a] > 0 else _LPS_LABELS[p][0]
    return code


def anatomical_axis_labels(image_or_direction) -> list:
    """Per array axis: ``(label_at_index_0_end, label_at_index_max_end)``."""
    code = axis_orientation_code(image_or_direction)
    opposite = {"L": "R", "R": "L", "A": "P", "P": "A", "S": "I", "I": "S"}
    return [(opposite[c], c) for c in code]


def format_axis_xlabel(image_or_direction, array_axis: int, unit: str = "vox") -> str:
    """Matplotlib-ready label such as ``'ix  (R -> L) [vox]'`` for a given array axis."""
    lo, hi = anatomical_axis_labels(image_or_direction)[array_axis]
    return f"i{'xyz'[array_axis]}  ({lo} -> {hi}) [{unit}]"


def _resolve_convention(convention: str) -> int:
    c = (convention or "radiological").lower()
    if c.startswith("rad"):
        return +1
    if c.startswith("neuro"):
        return -1
    raise ValueError(f"unknown convention '{convention}' (use 'radiological' or 'neurological')")


def _image_center_of_mass_3d(image, org: np.ndarray, sp: np.ndarray, D: np.ndarray) -> np.ndarray:
    """Compute 3-D center of mass in physical LPS mm, handling multicomponent/4-D images and raising on all-zero."""
    import ants

    arr = image.numpy()
    is_multichannel = getattr(image, "has_components", False) or arr.ndim > 3
    if is_multichannel:
        norm_arr = np.linalg.norm(arr, axis=-1)
        if not np.any(norm_arr > 0):
            raise ValueError("image norm is all zero; cannot compute center of mass")
        scalar_img = ants.from_numpy(
            norm_arr.astype(np.float32),
            origin=tuple(float(x) for x in org[:3]),
            spacing=tuple(float(x) for x in sp[:3]),
            direction=np.asarray(D[:3, :3], dtype=np.float64),
        )
        return np.array(ants.get_center_of_mass(scalar_img), dtype=np.float64)[:3]
    if not np.any(arr != 0):
        raise ValueError("image is all zero; cannot compute center of mass")
    return np.array(ants.get_center_of_mass(image), dtype=np.float64)[:3]


def ortho_view_spec(
    image,
    view: str,
    center_mm=None,
    convention: str = "radiological",
    slice_index: int | None = None,
) -> Dict[str, Any]:
    """Describe how to cut and arrange a native array so that the 2-D result obeys the display standard."""
    view = _VIEW_ALIASES.get(view, view)
    if view not in _VIEW_TABLE:
        raise ValueError(f"unknown view '{view}'")
    tbl = _VIEW_TABLE[view]
    org, sp, D = get_image_affine(image)
    shape = tuple(int(s) for s in image.shape[:3]) if hasattr(image, "shape") else None
    a, s = dominant_axes(D)

    u_sign = tbl["u_sign"] if tbl["u_sign"] is not None else _resolve_convention(convention)
    v_sign = tbl["v_sign"]
    pu, pv, pn = tbl["u"], tbl["v"], tbl["normal"]
    u_axis, v_axis, slice_axis = int(a[pu]), int(a[pv]), int(a[pn])
    flip_u = bool(s[pu] != u_sign)
    flip_v = bool(s[pv] != v_sign)

    if center_mm is None:
        if slice_index is not None:
            if shape is not None:
                center_mm = vox_to_physical(image, (np.array(shape) - 1) / 2.0)[0]
            else:
                raise ValueError("ortho_view_spec: image has no shape to compute geometric center")
        elif hasattr(image, "numpy"):
            center_mm = _image_center_of_mass_3d(image, org, sp, D)
        elif shape is not None:
            center_mm = vox_to_physical(image, (np.array(shape) - 1) / 2.0)[0]
        else:
            raise ValueError(
                "ortho_view_spec: pass center_mm when the image is a geometry tuple "
                "(it has no shape to centre on)"
            )
    ctr_vox = physical_to_vox(image, center_mm)[0]
    n_slice = shape[slice_axis] if shape is not None else None
    if slice_index is None:
        slice_idx = int(round(ctr_vox[slice_axis]))
    else:
        slice_idx = int(slice_index)
    if n_slice is not None:
        slice_idx = int(np.clip(slice_idx, 0, n_slice - 1))
    plane_vox = ctr_vox.copy()
    plane_vox[slice_axis] = slice_idx
    plane_mm = vox_to_physical(image, plane_vox)[0]
    normal_dir = D[:, slice_axis] / (np.linalg.norm(D[:, slice_axis]) + 1e-12)

    lab_lo_u, lab_hi_u = _LPS_LABELS[pu]
    lab_lo_v, lab_hi_v = _LPS_LABELS[pv]
    labels = dict(
        left=lab_hi_u if u_sign < 0 else lab_lo_u,
        right=lab_hi_u if u_sign > 0 else lab_lo_u,
        bottom=lab_hi_v if v_sign < 0 else lab_lo_v,
        top=lab_hi_v if v_sign > 0 else lab_lo_v,
    )
    return dict(
        name=view,
        convention=convention,
        slice_axis=slice_axis,
        slice_index=slice_idx,
        slice_pos_mm=float(plane_mm[pn]),
        plane_point_mm=plane_mm.astype(np.float32),
        normal_axis=pn,
        normal_dir=normal_dir,
        u_axis=u_axis,
        v_axis=v_axis,
        flip_u=flip_u,
        flip_v=flip_v,
        n_u=int(shape[u_axis]) if shape is not None else None,
        n_v=int(shape[v_axis]) if shape is not None else None,
        aspect=float(sp[v_axis] / (sp[u_axis] + 1e-12)),
        spacing_u=float(sp[u_axis]),
        spacing_v=float(sp[v_axis]),
        labels=labels,
    )


def slice_from_spec(arr: np.ndarray, spec: Dict[str, Any]) -> np.ndarray:
    """Cut ``arr[ix, iy, iz]`` per ``spec`` and return a 2-D array ``[n_v, n_u]``."""
    sl = np.take(arr, spec["slice_index"], axis=spec["slice_axis"])
    remaining = [ax for ax in range(3) if ax != spec["slice_axis"]]
    if remaining.index(spec["v_axis"]) == 1:
        sl = np.swapaxes(sl, 0, 1)
    if spec["flip_u"]:
        sl = sl[:, ::-1]
    if spec["flip_v"]:
        sl = sl[::-1, :]
    return np.ascontiguousarray(sl)


def extract_ortho_slices(image, center_mm=None, convention: str = "radiological") -> Dict[str, Any]:
    """Axial, coronal and sagittal display slices through ``center_mm``."""
    arr = image.numpy()
    org, sp, D = get_image_affine(image)
    if center_mm is None:
        center_mm = _image_center_of_mass_3d(image, org, sp, D)
    center_mm = np.asarray(center_mm, dtype=np.float64)
    views = {k: ortho_view_spec(image, k, center_mm, convention) for k in ("ax", "cor", "sag")}
    out: Dict[str, Any] = {}
    for k, spec in views.items():
        out[k] = slice_from_spec(arr, spec)
        out[f"aspect_{k}"] = spec["aspect"]
        out[f"flip_{k}"] = (spec["flip_u"], spec["flip_v"])
        out[f"labels_{k}"] = spec["labels"]
    ctr_vox = np.rint(physical_to_vox(image, center_mm)[0]).astype(int)
    ctr_vox = np.clip(ctr_vox, 0, np.array(arr.shape[:3]) - 1)
    out.update(
        center_vox=ctr_vox,
        center_mm=center_mm.astype(np.float32),
        spacing=sp.astype(np.float32),
        origin=org.astype(np.float32),
        direction=D.astype(np.float32),
        orientation_code=axis_orientation_code(D),
        convention=convention,
        views=views,
    )
    return out


def project_to_slice(
    image,
    points_mm,
    view=None,
    slab_half_mm: Optional[float] = None,
    slice_axis: Optional[int] = None,
    slice_pos_mm: Optional[float] = None,
    flip_u: Optional[bool] = None,
    flip_v: Optional[bool] = None,
    convention: str = "radiological",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Project physical points onto a display slice produced by ``extract_ortho_slices`` / ``slice_from_spec``."""
    pts = _as_points(points_mm)
    org, sp, D = get_image_affine(image)
    if pts.shape[0] == 0:
        z = np.zeros(0, dtype=np.float32)
        return z, z.copy(), np.zeros(0, dtype=bool)

    if view is None:
        if slice_axis is None or slice_pos_mm is None:
            raise ValueError("pass view=spec or (slice_axis, slice_pos_mm)")
        name = {0: "sagittal", 1: "coronal", 2: "axial"}[int(slice_axis)]
        import ants

        c = np.array(ants.get_center_of_mass(image), dtype=np.float64) if hasattr(image, "numpy") else np.zeros(3)
        c[int(slice_axis)] = float(slice_pos_mm)
        view = ortho_view_spec(image, name, c, convention)
        if (flip_u is not None and bool(flip_u) != view["flip_u"]) or (
            flip_v is not None and bool(flip_v) != view["flip_v"]
        ):
            _landmark_logger.warning(
                "project_to_slice: explicit flip flags disagree with the direction matrix; using the matrix"
            )

    if slab_half_mm is None:
        slab_half_mm = float(np.max(sp)) * 4.0

    dist = (pts - view["plane_point_mm"].astype(np.float64)) @ view["normal_dir"]
    mask = np.abs(dist) <= slab_half_mm

    vox = physical_to_vox(image, pts)
    u = vox[:, view["u_axis"]]
    v = vox[:, view["v_axis"]]
    if view["flip_u"]:
        u = (view["n_u"] - 1) - u
    if view["flip_v"]:
        v = (view["n_v"] - 1) - v
    return u.astype(np.float32), v.astype(np.float32), mask


def safe_whichtoinvert(transformlist: list, invert_flags: list) -> list:
    """Pad with ``False`` or truncate so ``len(whichtoinvert) == len(transformlist)``."""
    n, k = len(transformlist), len(invert_flags)
    if k == n:
        return list(invert_flags)
    if k < n:
        return list(invert_flags) + [False] * (n - k)
    return list(invert_flags[:n])


# ═══════════════════════════════════════════════════════════════════════════════
# Lossless Physical-Space Background Cropping
# ═══════════════════════════════════════════════════════════════════════════════


def _parse_axis_margins_vox(
    margin,
    spacing: np.ndarray,
    spatial_dim: int,
    margin_unit: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Resolve ``margin`` into integer ``(pad_lo_min, pad_hi_min)`` of shape ``(spatial_dim,)``."""
    unit = str(margin_unit).strip().lower()
    if unit not in ("voxels", "voxel", "vox", "mm", "millimeters", "millimetres"):
        raise ValueError(f"margin_unit must be 'voxels' or 'mm', got {margin_unit!r}")
    is_mm = unit in ("mm", "millimeters", "millimetres")

    if np.isscalar(margin):
        val = float(margin)
        if not np.isfinite(val) or val < 0.0:
            raise ValueError(f"margin must be finite and >= 0, got {margin!r}")
        lo_raw = np.full(spatial_dim, val, dtype=np.float64)
        hi_raw = np.full(spatial_dim, val, dtype=np.float64)
    else:
        seq = list(margin)
        if len(seq) != spatial_dim:
            raise ValueError(
                f"margin sequence length {len(seq)} must match spatial dimension {spatial_dim}"
            )
        lo_list: list[float] = []
        hi_list: list[float] = []
        for ax_i, item in enumerate(seq):
            if np.isscalar(item):
                v = float(item)
                if not np.isfinite(v) or v < 0.0:
                    raise ValueError(f"margin[{ax_i}] must be finite and >= 0, got {item!r}")
                lo_list.append(v)
                hi_list.append(v)
            else:
                pair = list(item)
                if len(pair) != 2:
                    raise ValueError(
                        f"per-axis margin pair at axis {ax_i} must have length 2 (lo, hi), got {item!r}"
                    )
                v_lo, v_hi = float(pair[0]), float(pair[1])
                if not (np.isfinite(v_lo) and np.isfinite(v_hi)) or v_lo < 0.0 or v_hi < 0.0:
                    raise ValueError(
                        f"margin[{ax_i}]=(lo, hi) must be finite and >= 0, got {item!r}"
                    )
                lo_list.append(v_lo)
                hi_list.append(v_hi)
        lo_raw = np.asarray(lo_list, dtype=np.float64)
        hi_raw = np.asarray(hi_list, dtype=np.float64)

    if is_mm:
        sp = np.maximum(np.asarray(spacing[:spatial_dim], dtype=np.float64), 1e-8)
        lo_vox = np.ceil(lo_raw / sp - 1e-12).astype(np.int64)
        hi_vox = np.ceil(hi_raw / sp - 1e-12).astype(np.int64)
    else:
        lo_vox = np.ceil(lo_raw - 1e-12).astype(np.int64)
        hi_vox = np.ceil(hi_raw - 1e-12).astype(np.int64)
    return lo_vox, hi_vox


def _parse_axis_divisors(divisor, spatial_dim: int) -> np.ndarray:
    """Resolve ``divisor`` into positive integer array of shape ``(spatial_dim,)``."""
    if np.isscalar(divisor):
        d = int(divisor)
        if d < 1 or float(divisor) != float(d):
            raise ValueError(f"divisor must be a positive integer, got {divisor!r}")
        return np.full(spatial_dim, d, dtype=np.int64)
    seq = [int(x) for x in divisor]
    if len(seq) != spatial_dim or any(d < 1 for d in seq):
        raise ValueError(
            f"divisor sequence must have {spatial_dim} positive integers, got {divisor!r}"
        )
    return np.asarray(seq, dtype=np.int64)


def _slice_pad_ants_image(
    im,
    spatial_dim: int,
    idx_start: np.ndarray,
    new_spatial_shape: np.ndarray,
    pad_value: float,
):
    """Apply integer shift ``idx_start`` and ``new_spatial_shape`` to ``im`` with exact ITK origin update."""
    if ants is None or not isinstance(im, ants.ANTsImage):
        raise TypeError(f"Expected ants.ANTsImage, got {type(im).__name__}")

    old_arr = im.numpy()
    sh_old = np.asarray(im.shape[:spatial_dim], dtype=np.int64)
    has_comp = bool(getattr(im, "has_components", False))
    trailing_shape = old_arr.shape[spatial_dim:]

    full_new_shape = tuple(int(v) for v in new_spatial_shape) + tuple(int(v) for v in trailing_shape)
    if float(pad_value) == 0.0:
        new_arr = np.zeros(full_new_shape, dtype=old_arr.dtype)
    else:
        new_arr = np.full(full_new_shape, pad_value, dtype=old_arr.dtype)

    src_lo = np.maximum(0, idx_start)
    src_hi = np.minimum(sh_old, idx_start + new_spatial_shape)
    dst_lo = src_lo - idx_start
    dst_hi = src_hi - idx_start

    if np.all(src_hi > src_lo):
        src_slices = tuple(slice(int(src_lo[d]), int(src_hi[d])) for d in range(spatial_dim))
        dst_slices = tuple(slice(int(dst_lo[d]), int(dst_hi[d])) for d in range(spatial_dim))
        if trailing_shape:
            src_slices = src_slices + (Ellipsis,)
            dst_slices = dst_slices + (Ellipsis,)
        new_arr[dst_slices] = old_arr[src_slices]

    full_dim = int(im.dimension)
    orig_full = np.asarray(im.origin, dtype=np.float64).copy()
    sp_full = np.asarray(im.spacing, dtype=np.float64).copy()
    dir_full = np.asarray(im.direction, dtype=np.float64).reshape(full_dim, full_dim).copy()

    orig_full[:spatial_dim] = orig_full[:spatial_dim] + dir_full[:spatial_dim, :spatial_dim] @ (
        sp_full[:spatial_dim] * idx_start.astype(np.float64)
    )

    return ants.from_numpy(
        new_arr,
        origin=tuple(float(v) for v in orig_full),
        spacing=tuple(float(v) for v in sp_full),
        direction=dir_full,
        has_components=has_comp,
    )


def crop_background(
    image,
    margin=24,
    *,
    mask=None,
    threshold: float = 0.0,
    margin_unit: str = "voxels",
    divisor=1,
    companions=None,
    allow_pad: bool = True,
    pad_value: float = 0.0,
    return_info: bool = False,
):
    """Losslessly crop (and optionally pad) empty background around an ``ANTsImage``'s foreground.

    Controls crop tightness independently along each spatial axis via ``margin`` while strictly
    preserving pixel values (zero interpolation or resampling) and updating the ITK physical
    ``origin`` by ``origin_new = origin_old + direction @ (spacing * idx_start)`` so every
    foreground voxel retains its exact physical LPS coordinate to machine precision.

    Parameters
    ----------
    image : ants.ANTsImage
        2-D, 3-D, multi-component, or 4-D time-series ``ANTsImage`` defining the foreground
        bounding box (unless ``mask`` is given). For 4-D images (`dimension == 4`), spatial axes
        ``0..2`` are cropped while the 4th (time) axis is preserved intact.
    margin : int, float, sequence of length ``dim``, or sequence of ``(lo, hi)`` pairs, default 24
        Minimum empty background margin to retain along each spatial axis:

        - **Scalar** (e.g. ``24`` or ``0``): symmetric minimum margin on every spatial axis.
        - **Per-axis sequence** (e.g. ``(16, 24, 32)``): axis-specific symmetric tightness for
          ``(x, y[, z])``.
        - **Per-face pairs** (e.g. ``((12, 12), (24, 24), (16, 32))``): explicit ``(low, high)``
          index margins per spatial axis.
    mask : ants.ANTsImage or ndarray, optional
        Explicit foreground mask (`mask > 0`) on the same spatial grid as ``image``. When omitted,
        foreground is defined by ``|image| > threshold``.
    threshold : float, default 0.0
        Foreground magnitude threshold (`|image| > threshold`) used when ``mask is None``.
    margin_unit : {'voxels', 'mm'}, default 'voxels'
        Units for ``margin``. When ``'mm'``, physical margins are converted per axis via
        ``ceil(margin_mm / spacing)``.
    divisor : int or sequence of int, default 1
        Round each cropped spatial dimension up to an exact multiple of ``divisor`` (e.g. ``8``
        for multi-resolution `[4, 2, 1]` pyramids and fast FFT regularizers), distributing extra
        voxels symmetrically across ``(pad_lo, pad_hi)`` without ever dropping below ``margin``.
    companions : sequence of ants.ANTsImage, optional
        Additional ``ANTsImage`` objects on the same spatial grid shape (e.g. masks, parcellations,
        displacement fields, or co-gridded batch volumes) to crop with the exact same integer
        index window, updating each companion's physical ``origin`` from its own header.
    allow_pad : bool, default True
        When ``True``, faces whose existing background margin is narrower than ``margin`` are
        padded with ``pad_value`` (and ``origin`` shifted accordingly) so every face has at least
        ``margin`` empty voxels. When ``False``, the window is clamped to ``[0, image.shape)``.
    pad_value : float, default 0.0
        Fill value used when ``allow_pad=True`` extends past the input array boundary.
    return_info : bool, default False
        When ``True``, append a provenance dictionary (`old_shape`, `new_shape`, `bbox_lo`,
        `bbox_hi`, `span`, `pad_lo`, `pad_hi`, `idx_start`, `old_origin`, `new_origin`,
        `voxel_ratio`) to the return value.

    Returns
    -------
    cropped : ants.ANTsImage
        When ``companions is None`` and ``return_info=False``.
    (cropped, info) : tuple
        When ``companions is None`` and ``return_info=True``.
    (cropped, cropped_companions) : tuple
        When ``companions is not None`` and ``return_info=False``.
    (cropped, cropped_companions, info) : tuple
        When ``companions is not None`` and ``return_info=True``.
    """
    if ants is None or not isinstance(image, ants.ANTsImage):
        raise TypeError(f"image must be an ants.ANTsImage, got {type(image).__name__}")

    full_dim = int(image.dimension)
    if full_dim < 2 or full_dim > 4:
        raise ValueError(f"crop_background supports 2-D, 3-D, or 4-D ANTsImages, got dimension={full_dim}")
    spatial_dim = 3 if full_dim == 4 else full_dim
    sh_old = np.asarray(image.shape[:spatial_dim], dtype=np.int64)

    if mask is not None:
        if isinstance(mask, ants.ANTsImage):
            if tuple(mask.shape[:spatial_dim]) != tuple(sh_old.tolist()):
                raise ValueError(
                    f"mask spatial shape {mask.shape[:spatial_dim]} != image spatial shape {tuple(sh_old.tolist())}"
                )
            m_arr = mask.numpy()
        else:
            m_arr = np.asarray(_to_numpy(mask))
            if m_arr.shape[:spatial_dim] != tuple(sh_old.tolist()):
                raise ValueError(
                    f"mask spatial shape {m_arr.shape[:spatial_dim]} != image spatial shape {tuple(sh_old.tolist())}"
                )
        fg = m_arr > 0
    else:
        thr = float(threshold)
        if not np.isfinite(thr) or thr < 0.0:
            raise ValueError(f"threshold must be finite and >= 0, got {threshold!r}")
        fg = np.abs(image.numpy()) > thr

    while fg.ndim > spatial_dim:
        fg = np.any(fg, axis=-1)

    coords = np.argwhere(fg)
    if coords.size == 0:
        raise ValueError("crop_background: foreground mask is empty (no voxels above threshold).")

    lo = coords.min(axis=0).astype(np.int64)
    hi = coords.max(axis=0).astype(np.int64)
    span = hi - lo + 1

    sp_vec = np.asarray(image.spacing[:spatial_dim], dtype=np.float64)
    pad_lo_min, pad_hi_min = _parse_axis_margins_vox(margin, sp_vec, spatial_dim, margin_unit)
    div_vec = _parse_axis_divisors(divisor, spatial_dim)

    if allow_pad:
        raw_dim = span + pad_lo_min + pad_hi_min
        new_shape = ((raw_dim + div_vec - 1) // div_vec) * div_vec
        slack = new_shape - raw_dim
        pad_lo = pad_lo_min + (slack // 2)
        pad_hi = pad_hi_min + (slack - (slack // 2))
        idx_start = lo - pad_lo
    else:
        idx_start = np.maximum(0, lo - pad_lo_min)
        idx_end = np.minimum(sh_old, hi + 1 + pad_hi_min)
        raw_dim = idx_end - idx_start
        # Expand inside [0, sh_old] toward multiples of div_vec when room exists
        target_dim = np.minimum(sh_old, ((raw_dim + div_vec - 1) // div_vec) * div_vec)
        grow = target_dim - raw_dim
        grow_lo = np.minimum(idx_start, grow // 2)
        idx_start = idx_start - grow_lo
        rem_grow = grow - grow_lo
        grow_hi = np.minimum(sh_old - idx_end, rem_grow)
        idx_end = idx_end + grow_hi
        rem_after = rem_grow - grow_hi
        extra_lo = np.minimum(idx_start, rem_after)
        idx_start = idx_start - extra_lo
        new_shape = idx_end - idx_start
        pad_lo = lo - idx_start
        pad_hi = idx_end - 1 - hi

    cropped_main = _slice_pad_ants_image(image, spatial_dim, idx_start, new_shape, pad_value)

    cropped_comps = None
    if companions is not None:
        cropped_comps = []
        for c_idx, comp in enumerate(companions):
            if not isinstance(comp, ants.ANTsImage):
                raise TypeError(f"companions[{c_idx}] must be an ants.ANTsImage, got {type(comp).__name__}")
            if tuple(comp.shape[:spatial_dim]) != tuple(sh_old.tolist()):
                raise ValueError(
                    f"companions[{c_idx}] spatial shape {comp.shape[:spatial_dim]} != "
                    f"image spatial shape {tuple(sh_old.tolist())}"
                )
            cropped_comps.append(_slice_pad_ants_image(comp, spatial_dim, idx_start, new_shape, pad_value))

    info = {
        "old_shape": tuple(int(v) for v in sh_old),
        "new_shape": tuple(int(v) for v in new_shape),
        "bbox_lo": tuple(int(v) for v in lo),
        "bbox_hi": tuple(int(v) for v in hi),
        "span": tuple(int(v) for v in span),
        "pad_lo": tuple(int(v) for v in pad_lo),
        "pad_hi": tuple(int(v) for v in pad_hi),
        "idx_start": tuple(int(v) for v in idx_start),
        "old_origin": tuple(float(v) for v in image.origin[:spatial_dim]),
        "new_origin": tuple(float(v) for v in cropped_main.origin[:spatial_dim]),
        "margin_unit": str(margin_unit),
        "divisor": tuple(int(v) for v in div_vec),
        "voxel_ratio": float(np.prod(new_shape)) / max(1.0, float(np.prod(sh_old))),
    }

    if companions is not None and return_info:
        return cropped_main, cropped_comps, info
    if companions is not None:
        return cropped_main, cropped_comps
    if return_info:
        return cropped_main, info
    return cropped_main


def plan_safe_registration_crop(
    fixed,
    moving=None,
    *,
    M_phys=None,
    t_phys=None,
    mask=None,
    min_clearance_mm: float = 40.0,
    divisor: int = 32,
    min_savings_fraction: float = 0.20,
    noise_percentile_fraction: float = 0.02,
):
    """Plan a boundary-safe, lossless integer crop window on ``fixed`` for deformable registration.

    Computes the union foreground bounding box across ``fixed`` and (when ``moving`` is given)
    strided foreground voxels of ``moving`` mapped into ``fixed`` physical/voxel space via the
    inverse initial affine ``x_f = M_phys^{-1} (x_m - t_phys)`` (using ``syntx.landmarks.spatial``).

    Enforces three strict deformation-safety invariants:
    1. **Per-face no-squeeze rule**: Any face where the union foreground already sits closer than
       ``min_clearance_mm`` (default ``40.0`` mm) to the volume edge is NEVER cropped (``idx_start = 0``
       or ``idx_end = shape[d]``), preventing Dirichlet / spectral boundary conditions from restricting
       cortical deformation on tight-FOV scans.
    2. **FFT-smooth grid alignment**: Cropped dimensions are rounded up inside ``[0, shape]`` to
       multiples of ``divisor`` (default ``32``, keeping ``[4, 2, 1]`` pyramid sizes on fast 2-smooth
       radix lengths).
    3. **Minimum savings gate**: Returns ``None`` when total voxel reduction is below
       ``min_savings_fraction`` (default ``0.20``), making standard ``192x256x256`` brain FOVs a
       zero-overhead no-op while accelerating wide-FOV clinical head/neck/body volumes.
    """
    if ants is None or not isinstance(fixed, ants.ANTsImage):
        return None
    dim = int(fixed.dimension)
    if dim not in (2, 3):
        return None
    sh_old = np.asarray(fixed.shape[:dim], dtype=np.int64)
    sp_f = np.asarray(fixed.spacing[:dim], dtype=np.float64)
    if np.any(sp_f <= 0) or float(min_clearance_mm) < 0.0:
        return None

    if mask is not None:
        m_arr = mask.numpy() if isinstance(mask, ants.ANTsImage) else np.asarray(_to_numpy(mask))
        if m_arr.shape[:dim] != tuple(sh_old.tolist()):
            return None
        fg_f = m_arr > 0
        while fg_f.ndim > dim:
            fg_f = np.any(fg_f, axis=-1)
    else:
        f_arr = fixed.numpy()
        while f_arr.ndim > dim:
            f_arr = np.max(np.abs(f_arr), axis=-1)
        abs_f = np.abs(f_arr)
        nz_f = abs_f[abs_f > 0]
        if nz_f.size == 0:
            return None
        step_p = max(1, nz_f.size // 262_144)
        thr_f = float(noise_percentile_fraction) * float(np.percentile(nz_f[::step_p], 98.0))
        fg_f = abs_f > thr_f

    if not np.any(fg_f):
        return None
    lo = np.empty(dim, dtype=np.int64)
    hi = np.empty(dim, dtype=np.int64)
    for d in range(dim):
        other = tuple(ax for ax in range(dim) if ax != d)
        proj = np.any(fg_f, axis=other)
        nz_idx = np.flatnonzero(proj)
        lo[d] = int(nz_idx[0])
        hi[d] = int(nz_idx[-1])

    if moving is not None and isinstance(moving, ants.ANTsImage) and int(moving.dimension) == dim:
        m_full = moving.numpy()
        while m_full.ndim > dim:
            m_full = np.max(np.abs(m_full), axis=-1)
        stride = 2 if dim == 2 else 3
        sl_m = tuple(slice(None, None, stride) for _ in range(dim))
        m_sub = np.abs(m_full[sl_m])
        nz_m = m_sub[m_sub > 0]
        if nz_m.size > 0:
            step_pm = max(1, nz_m.size // 131_072)
            thr_m = float(noise_percentile_fraction) * float(np.percentile(nz_m[::step_pm], 98.0))
            c_m = np.argwhere(m_sub > thr_m) * stride
            if c_m.shape[0] > 0:
                from .landmarks.spatial import physical_to_vox, vox_to_physical

                pts_m_phys = vox_to_physical(moving, c_m.astype(np.float64))
                if M_phys is not None and t_phys is not None:
                    m_mat = np.asarray(M_phys, dtype=np.float64).reshape(dim, dim)
                    t_vec = np.asarray(t_phys, dtype=np.float64).reshape(1, dim)
                    try:
                        m_inv = np.linalg.inv(m_mat)
                        pts_f_phys = (pts_m_phys - t_vec) @ m_inv.T
                    except np.linalg.LinAlgError:
                        pts_f_phys = pts_m_phys
                else:
                    pts_f_phys = pts_m_phys
                vox_m_in_f = physical_to_vox(fixed, pts_f_phys)
                lo_m = np.floor(vox_m_in_f.min(axis=0)).astype(np.int64)
                hi_m = np.ceil(vox_m_in_f.max(axis=0)).astype(np.int64)
                lo = np.maximum(0, np.minimum(lo, lo_m))
                hi = np.minimum(sh_old - 1, np.maximum(hi, hi_m))

    pad_vox = np.ceil(float(min_clearance_mm) / np.maximum(sp_f, 1e-8) - 1e-12).astype(np.int64)
    div_vec = _parse_axis_divisors(divisor, dim)

    clr_lo_orig = lo
    clr_hi_orig = (sh_old - 1) - hi
    idx_start = np.where(clr_lo_orig <= pad_vox, 0, lo - pad_vox)
    idx_end = np.where(clr_hi_orig <= pad_vox, sh_old, hi + 1 + pad_vox)

    raw_dim = idx_end - idx_start
    target_dim = np.minimum(sh_old, ((raw_dim + div_vec - 1) // div_vec) * div_vec)
    grow = target_dim - raw_dim
    grow_lo = np.minimum(idx_start, grow // 2)
    idx_start = idx_start - grow_lo
    rem_grow = grow - grow_lo
    grow_hi = np.minimum(sh_old - idx_end, rem_grow)
    idx_end = idx_end + grow_hi
    rem_after = rem_grow - grow_hi
    extra_lo = np.minimum(idx_start, rem_after)
    idx_start = idx_start - extra_lo

    new_shape = idx_end - idx_start
    voxel_ratio = float(np.prod(new_shape)) / max(1.0, float(np.prod(sh_old)))
    if voxel_ratio > (1.0 - float(min_savings_fraction)) or np.array_equal(new_shape, sh_old):
        return None

    dir_mat = np.asarray(fixed.direction, dtype=np.float64)[:dim, :dim]
    new_origin = np.asarray(fixed.origin[:dim], dtype=np.float64) + dir_mat @ (sp_f * idx_start.astype(np.float64))
    return {
        "old_shape": tuple(int(v) for v in sh_old),
        "new_shape": tuple(int(v) for v in new_shape),
        "idx_start": tuple(int(v) for v in idx_start),
        "idx_end": tuple(int(v) for v in idx_end),
        "union_lo": tuple(int(v) for v in lo),
        "union_hi": tuple(int(v) for v in hi),
        "clearance_lo_mm": tuple(float((lo[d] - idx_start[d]) * sp_f[d]) for d in range(dim)),
        "clearance_hi_mm": tuple(float((idx_end[d] - 1 - hi[d]) * sp_f[d]) for d in range(dim)),
        "old_origin": tuple(float(v) for v in fixed.origin[:dim]),
        "new_origin": tuple(float(v) for v in new_origin),
        "voxel_ratio": voxel_ratio,
    }


def uncrop_displacement_tensor_zyx(
    disp_crop,
    old_shape_xyz,
    idx_start_xyz,
    *,
    taper_vox: int = 0,
):
    """Embed a cropped tensor-layout physical displacement field ``(B, *crop_zyx, dim)`` back into
    the full ``old_shape_xyz`` lattice with zero displacement outside the cropped box.

    When ``taper_vox > 0`` (e.g. for solvers with ``stationary_boundary=False``), applies a smooth
    half-cosine ramp strictly on faces that were actually cropped (``idx_start > 0`` or
    ``idx_end < old_shape``) inside the outer empty-air margin so ``det(I + Du) > 0`` seamlessly
    across the crop boundary without touching uncropped faces or foreground tissue.
    """
    if torch is None:
        raise ImportError("PyTorch is required for uncrop_displacement_tensor_zyx.")
    is_np = not isinstance(disp_crop, torch.Tensor)
    u_t = torch.from_numpy(np.asarray(disp_crop)) if is_np else disp_crop
    dim = len(old_shape_xyz)
    old_zyx = tuple(int(v) for v in reversed(old_shape_xyz[:dim]))
    st_zyx = tuple(int(v) for v in reversed(idx_start_xyz[:dim]))
    crop_zyx = tuple(int(v) for v in u_t.shape[1:-1])
    if crop_zyx == old_zyx and all(s == 0 for s in st_zyx):
        return u_t.cpu().numpy() if is_np else u_t

    u_src = u_t
    if int(taper_vox) > 1:
        need_clone = False
        for ax in range(dim):
            s0 = st_zyx[ax]
            s1 = s0 + crop_zyx[ax]
            if s0 > 0 or s1 < old_zyx[ax]:
                need_clone = True
                break
        if need_clone:
            u_src = u_t.clone()
            for ax in range(dim):
                n_c = crop_zyx[ax]
                s0 = st_zyx[ax]
                s1 = s0 + n_c
                t_w = min(int(taper_vox), n_c // 4)
                if t_w > 1 and s0 > 0:
                    ramp = 0.5 * (
                        1.0 - torch.cos(torch.linspace(0.0, float(np.pi), t_w, device=u_src.device, dtype=u_src.dtype))
                    )
                    sh_v = [1] * u_src.ndim
                    sh_v[ax + 1] = t_w
                    sl = [slice(None)] * u_src.ndim
                    sl[ax + 1] = slice(0, t_w)
                    u_src[tuple(sl)] *= ramp.view(*sh_v)
                if t_w > 1 and s1 < old_zyx[ax]:
                    ramp = 0.5 * (
                        1.0 + torch.cos(torch.linspace(0.0, float(np.pi), t_w, device=u_src.device, dtype=u_src.dtype))
                    )
                    sh_v = [1] * u_src.ndim
                    sh_v[ax + 1] = t_w
                    sl = [slice(None)] * u_src.ndim
                    sl[ax + 1] = slice(n_c - t_w, n_c)
                    u_src[tuple(sl)] *= ramp.view(*sh_v)

    out = torch.zeros((u_t.shape[0], *old_zyx, u_t.shape[-1]), device=u_t.device, dtype=u_t.dtype)
    sl_dst = (slice(None), *[slice(st_zyx[d], st_zyx[d] + crop_zyx[d]) for d in range(dim)], slice(None))
    out[sl_dst] = u_src
    return out.cpu().numpy() if is_np else out


# ═══════════════════════════════════════════════════════════════════════════════
# AOT Physical-Space 3D Parabolic EDT, Geodesic Wavefront, Bipolar Dijkstra & CC3D
# ═══════════════════════════════════════════════════════════════════════════════


class _DefaultSpacing3D(tuple):
    """Sentinel default spacing ``(1.0, 1.0, 1.0)`` allowing automatic ``ANTsImage.spacing`` detection."""


_DEFAULT_SPACING_3D = _DefaultSpacing3D((1.0, 1.0, 1.0))


def _is_ants_image(obj: Any) -> bool:
    return ants is not None and isinstance(obj, ants.ANTsImage)


def edt_physical_3d(
    mask_or_seeds: Any,
    spacing: tuple[float, float, float] | Any = _DEFAULT_SPACING_3D,
    *,
    return_distances: bool = True,
    return_indices: bool = False,
    return_linear_indices: bool = False,
    propagate_values: Any = None,
    signed: bool = False,
    device: Any = None,
) -> Any:
    """Exact ``O(N)`` 3-pass Felzenszwalb & Huttenlocher (2012) physical-space 3D Euclidean
    distance transform, nearest-seed linear index, value propagation, and signed boundary distance.

    When ``signed=False`` (default), matches ``scipy.ndimage.distance_transform_edt(mask, sampling=spacing)``:
    zero-valued voxels are target seeds (distance ``0.0``) and non-zero voxels receive exact physical
    distance in mm to the nearest zero voxel. When ``signed=True``, ``fg = mask_or_seeds > 0`` is
    evaluated on both exterior (``~fg``) and 1-voxel zero-padded interior (``fg``) to match
    ``signed_distance_mm`` (``-d_in`` inside, ``+d_out`` outside).

    When ``mask_or_seeds`` is an ``ants.ANTsImage``, ``image.spacing`` is used automatically (unless
    ``spacing`` is explicitly supplied) and distance / propagated image outputs preserve
    ``origin``, ``spacing``, and ``direction`` via ``ants.copy_image_info``.
    """
    if not return_distances and not return_indices and not return_linear_indices and propagate_values is None:
        raise ValueError(
            "edt_physical_3d: at least one of return_distances, return_indices, "
            "return_linear_indices, or propagate_values must be requested"
        )
    if torch is None:
        raise ImportError("edt_physical_3d requires PyTorch.")

    is_ants = _is_ants_image(mask_or_seeds)
    is_torch = isinstance(mask_or_seeds, torch.Tensor)

    if is_ants:
        eff_sp = tuple(float(s) for s in (mask_or_seeds.spacing if spacing is _DEFAULT_SPACING_3D else spacing))
        raw_np = mask_or_seeds.view() if hasattr(mask_or_seeds, "view") else mask_or_seeds.numpy()
        dev = torch.device(device) if device is not None else torch.device("cpu")
        mask_t = torch.as_tensor(np.ascontiguousarray(raw_np), device=dev)
        want_f64 = raw_np.dtype == np.float64 and dev.type != "mps"
    elif is_torch:
        eff_sp = tuple(float(s) for s in spacing)
        dev = torch.device(device) if device is not None else mask_or_seeds.device
        mask_t = mask_or_seeds.detach().to(device=dev).contiguous()
        want_f64 = mask_t.dtype == torch.float64 and dev.type != "mps"
    else:
        eff_sp = tuple(float(s) for s in spacing)
        raw_np = np.asarray(mask_or_seeds)
        dev = torch.device(device) if device is not None else torch.device("cpu")
        mask_t = torch.as_tensor(np.ascontiguousarray(raw_np), device=dev)
        want_f64 = raw_np.dtype == np.float64 and dev.type != "mps"

    if mask_t.ndim != 3:
        raise ValueError(f"edt_physical_3d expects a 3D volume, got shape {tuple(mask_t.shape)}")
    if len(eff_sp) != 3:
        raise ValueError(f"edt_physical_3d expects 3 spacing values, got {eff_sp!r}")

    sx, sy, sz = float(eff_sp[0]), float(eff_sp[1]), float(eff_sp[2])
    need_lin = bool(return_indices or return_linear_indices or (propagate_values is not None))

    from ._aot import get_aot_ext

    _c = get_aot_ext()
    if _c is not None:
        if signed:
            fg = mask_t > 0
            if not bool(fg.any().item()):
                dist_t = torch.zeros(
                    mask_t.shape,
                    dtype=torch.float64 if want_f64 else torch.float32,
                    device=dev,
                )
                lin_t = (
                    torch.arange(mask_t.numel(), dtype=torch.int32, device=dev).reshape(mask_t.shape)
                    if need_lin
                    else torch.empty(0, dtype=torch.int32, device=dev)
                )
            else:
                d_out, lin_out = _c.edt_3d(~fg, sx, sy, sz, True, need_lin, False, want_f64)
                d_in, _ = _c.edt_3d(fg, sx, sy, sz, True, False, True, want_f64)
                dist_t = torch.where(fg, -d_in, d_out)
                lin_t = lin_out
        else:
            dist_t, lin_t = _c.edt_3d(
                mask_t, sx, sy, sz, bool(return_distances), need_lin, False, want_f64
            )
    else:
        from scipy import ndimage as ndi

        m_np = mask_t.detach().cpu().numpy()
        if signed:
            fg_np = m_np > 0
            if not np.any(fg_np):
                d_np = np.zeros(m_np.shape, dtype=np.float64 if want_f64 else np.float32)
                idx_np = np.indices(m_np.shape, dtype=np.int32) if need_lin else None
            else:
                if need_lin:
                    d_out_np, idx_np = ndi.distance_transform_edt(~fg_np, sampling=eff_sp, return_indices=True)
                else:
                    d_out_np = ndi.distance_transform_edt(~fg_np, sampling=eff_sp)
                    idx_np = None
                d_in_np = ndi.distance_transform_edt(
                    np.pad(fg_np, 1, mode="constant", constant_values=False),
                    sampling=eff_sp,
                )[1:-1, 1:-1, 1:-1]
                d_np = np.where(fg_np, -d_in_np, d_out_np).astype(np.float64 if want_f64 else np.float32)
        else:
            if need_lin and return_distances:
                d_np, idx_np = ndi.distance_transform_edt(m_np, sampling=eff_sp, return_indices=True)
            elif need_lin:
                idx_np = ndi.distance_transform_edt(
                    m_np, sampling=eff_sp, return_distances=False, return_indices=True
                )
                d_np = None
            else:
                d_np = ndi.distance_transform_edt(m_np, sampling=eff_sp)
                idx_np = None
            if d_np is not None:
                d_np = d_np.astype(np.float64 if want_f64 else np.float32)
        dist_t = torch.as_tensor(d_np, device=dev) if d_np is not None else torch.empty(0, device=dev)
        if idx_np is not None:
            n1, n2 = m_np.shape[1], m_np.shape[2]
            lin_np = ((idx_np[0].astype(np.int64) * n1 + idx_np[1].astype(np.int64)) * n2 + idx_np[2].astype(np.int64)).astype(np.int32)
            lin_t = torch.as_tensor(lin_np, device=dev)
        else:
            lin_t = torch.empty(0, dtype=torch.int32, device=dev)

    outputs: list[Any] = []
    if return_distances:
        if is_ants:
            d_arr = dist_t.detach().cpu().numpy().astype(np.float32, copy=False)
            outputs.append(ants.copy_image_info(mask_or_seeds, ants.from_numpy(d_arr)))
        elif is_torch:
            outputs.append(dist_t)
        else:
            outputs.append(dist_t.detach().cpu().numpy())

    if return_indices:
        n1, n2 = int(mask_t.shape[1]), int(mask_t.shape[2])
        lin_i64 = lin_t.to(torch.int64)
        iz = torch.remainder(lin_i64, n2)
        rem = torch.div(lin_i64, n2, rounding_mode="floor")
        iy = torch.remainder(rem, n1)
        ix = torch.div(rem, n1, rounding_mode="floor")
        idx_3 = torch.stack([ix, iy, iz], dim=0).to(torch.int32)
        outputs.append(idx_3 if is_torch else idx_3.detach().cpu().numpy())

    if return_linear_indices:
        outputs.append(lin_t if is_torch else lin_t.detach().cpu().numpy())

    if propagate_values is not None:
        pv_ants = _is_ants_image(propagate_values)
        if pv_ants:
            pv_np = propagate_values.view() if hasattr(propagate_values, "view") else propagate_values.numpy()
            pv_t = torch.as_tensor(np.ascontiguousarray(pv_np), device=lin_t.device)
        elif isinstance(propagate_values, torch.Tensor):
            pv_t = propagate_values.detach().to(device=lin_t.device).contiguous()
        else:
            pv_t = torch.as_tensor(np.ascontiguousarray(propagate_values), device=lin_t.device)

        if pv_t.shape != mask_t.shape:
            raise ValueError(
                f"edt_physical_3d: propagate_values shape {tuple(pv_t.shape)} != mask shape {tuple(mask_t.shape)}"
            )

        if _c is not None:
            prop_t = _c.gather_by_linear_index(pv_t, lin_t)
        else:
            safe_idx = lin_t.reshape(-1).to(torch.int64).clamp(0, pv_t.numel() - 1)
            prop_t = pv_t.reshape(-1)[safe_idx].reshape(mask_t.shape)
            prop_t = torch.where(lin_t >= 0, prop_t, torch.zeros_like(prop_t))

        if pv_ants or is_ants:
            ref_img = propagate_values if pv_ants else mask_or_seeds
            p_np = prop_t.detach().cpu().numpy()
            if p_np.dtype not in (np.float32, np.float64, np.uint32, np.uint8):
                p_np = p_np.astype(np.float32)
            outputs.append(ants.copy_image_info(ref_img, ants.from_numpy(p_np)))
        elif isinstance(propagate_values, torch.Tensor) or is_torch:
            outputs.append(prop_t)
        else:
            outputs.append(prop_t.detach().cpu().numpy())

    return outputs[0] if len(outputs) == 1 else tuple(outputs)


def propagate_labels_geodesic_3d(
    domain_mask: Any,
    seed_labels: Any,
    spacing: tuple[float, float, float] | Any = _DEFAULT_SPACING_3D,
    *,
    max_dist_mm: float | None = None,
    direction: Any = None,
) -> Any:
    """Propagate integer ``seed_labels > 0`` strictly inside ``domain_mask > 0`` via a 26-neighbor
    physical-space geodesic wavefront (preventing Euclidean Voronoi shortcuts across narrow gaps).

    Drop-in replacement for ``ants.iMath(..., 'PropagateLabelsThroughMask', ...)``. Preserves
    ``origin``, ``spacing``, and ``direction`` when given an ``ants.ANTsImage``.
    """
    if torch is None:
        raise ImportError("propagate_labels_geodesic_3d requires PyTorch.")

    dom_ants = _is_ants_image(domain_mask)
    seed_ants = _is_ants_image(seed_labels)
    ref_img = seed_labels if seed_ants else (domain_mask if dom_ants else None)
    is_torch = isinstance(domain_mask, torch.Tensor) or isinstance(seed_labels, torch.Tensor)

    if ref_img is not None and spacing is _DEFAULT_SPACING_3D:
        eff_sp = tuple(float(s) for s in ref_img.spacing)
    else:
        eff_sp = tuple(float(s) for s in spacing)

    if direction is not None:
        dir_np = np.asarray(direction, dtype=np.float64).reshape(3, 3)
    elif ref_img is not None:
        dir_np = np.asarray(ref_img.direction, dtype=np.float64).reshape(3, 3)
    else:
        dir_np = np.eye(3, dtype=np.float64)

    dom_np = _to_numpy(domain_mask)
    seed_np = _to_numpy(seed_labels)
    if dom_np.ndim != 3 or seed_np.shape != dom_np.shape:
        raise ValueError(
            f"propagate_labels_geodesic_3d expects matching 3D shapes, got {dom_np.shape} and {seed_np.shape}"
        )

    dom_t = torch.as_tensor(np.ascontiguousarray(dom_np > 0, dtype=np.uint8))
    seed_t = torch.as_tensor(np.ascontiguousarray(seed_np, dtype=np.int32))
    dir_t = torch.as_tensor(np.ascontiguousarray(dir_np, dtype=np.float64))
    max_d = float(max_dist_mm) if max_dist_mm is not None else -1.0

    from ._aot import get_aot_ext

    _c = get_aot_ext()
    if _c is not None:
        out_t = _c.propagate_labels_geodesic_3d_cpu(
            dom_t, seed_t, float(eff_sp[0]), float(eff_sp[1]), float(eff_sp[2]), dir_t, max_d
        )
    else:
        import heapq

        n0, n1, n2 = dom_np.shape
        dom_b = dom_np > 0
        out_np = np.where(dom_b & (seed_np > 0), seed_np.astype(np.int32), 0)
        dist = np.where(out_np > 0, 0.0, np.inf)
        m_mat = dir_np @ np.diag(eff_sp)
        nbs = []
        for dx in (-1, 0, 1):
          for dy in (-1, 0, 1):
            for dz in (-1, 0, 1):
              if dx == 0 and dy == 0 and dz == 0:
                continue
              nbs.append((dx, dy, dz, float(np.linalg.norm(m_mat @ np.array([dx, dy, dz])))))
        heap: list[tuple[float, int, int, int, int]] = []
        for ix, iy, iz in np.argwhere(out_np > 0):
            heap.append((0.0, int(out_np[ix, iy, iz]), int(ix), int(iy), int(iz)))
        heapq.heapify(heap)
        cap = float("inf") if max_d <= 0.0 else max_d
        while heap:
            d_u, l_u, ux, uy, uz = heapq.heappop(heap)
            if d_u > dist[ux, uy, uz] + 1e-7:
                continue
            for dx, dy, dz, w in nbs:
                vx, vy, vz = ux + dx, uy + dy, uz + dz
                if 0 <= vx < n0 and 0 <= vy < n1 and 0 <= vz < n2 and dom_b[vx, vy, vz]:
                    nd = d_u + w
                    if nd <= cap and (
                        nd < dist[vx, vy, vz] - 1e-7
                        or (abs(nd - dist[vx, vy, vz]) <= 1e-7 and l_u < out_np[vx, vy, vz])
                    ):
                        dist[vx, vy, vz] = nd
                        out_np[vx, vy, vz] = l_u
                        heapq.heappush(heap, (nd, l_u, vx, vy, vz))
        out_t = torch.from_numpy(out_np)

    if ref_img is not None:
        return ants.copy_image_info(ref_img, ants.from_numpy(out_t.numpy().astype(np.uint32)))
    if is_torch:
        dev = domain_mask.device if isinstance(domain_mask, torch.Tensor) else seed_labels.device
        return out_t.to(device=dev)
    return out_t.numpy()


def geodesic_bipolar_arclength_3d(
    mask_image_or_arr: Any,
    spacing: tuple[float, float, float] | Any = _DEFAULT_SPACING_3D,
    direction: Any = None,
    origin: Any = None,
) -> Any:
    """Grid-direct zero-CSR 26-neighbor physical bipolar geodesic arclength ``s in [0, 1]``.

    Finds the largest 26-connected foreground component ``LCC``, locates its anterior LPS pole
    ``seed0 = argmin_{u in LCC} y_LPS(u)``, runs three 26-neighbor physical Dijkstra passes
    (``seed0 -> pole_b -> pole_a -> all``, orienting ``y_LPS(pole_a) <= y_LPS(pole_b)``), evaluates
    ``s = d_a / max(d_a + d_b, 1e-6)``, and assigns disconnected islands to their exact physical
    LPS nearest neighbor on ``LCC``.
    """
    if torch is None:
        raise ImportError("geodesic_bipolar_arclength_3d requires PyTorch.")

    is_ants = _is_ants_image(mask_image_or_arr)
    is_torch = isinstance(mask_image_or_arr, torch.Tensor)

    if is_ants:
        eff_sp = tuple(
            float(s) for s in (mask_image_or_arr.spacing if spacing is _DEFAULT_SPACING_3D else spacing)
        )
        eff_dir = (
            np.asarray(mask_image_or_arr.direction, dtype=np.float64).reshape(3, 3)
            if direction is None
            else np.asarray(direction, dtype=np.float64).reshape(3, 3)
        )
        eff_orig = (
            np.asarray(mask_image_or_arr.origin, dtype=np.float64).reshape(3)
            if origin is None
            else np.asarray(origin, dtype=np.float64).reshape(3)
        )
        arr_np = mask_image_or_arr.view() if hasattr(mask_image_or_arr, "view") else mask_image_or_arr.numpy()
    else:
        eff_sp = tuple(float(s) for s in spacing)
        eff_dir = (
            np.eye(3, dtype=np.float64)
            if direction is None
            else np.asarray(direction, dtype=np.float64).reshape(3, 3)
        )
        eff_orig = (
            np.zeros(3, dtype=np.float64)
            if origin is None
            else np.asarray(origin, dtype=np.float64).reshape(3)
        )
        arr_np = _to_numpy(mask_image_or_arr)

    if arr_np.ndim != 3:
        raise ValueError(f"geodesic_bipolar_arclength_3d expects a 3D mask, got shape {arr_np.shape}")
    fg = arr_np > 0
    if not np.any(fg):
        raise ValueError("mask_image has no foreground voxels.")

    from ._aot import get_aot_ext

    _c = get_aot_ext()
    if _c is not None:
        mask_t = torch.as_tensor(np.ascontiguousarray(fg, dtype=np.uint8))
        orig_t = torch.as_tensor(np.ascontiguousarray(eff_orig, dtype=np.float64))
        dir_t = torch.as_tensor(np.ascontiguousarray(eff_dir, dtype=np.float64))
        s_t = _c.geodesic_bipolar_arclength_3d_cpu(
            mask_t, float(eff_sp[0]), float(eff_sp[1]), float(eff_sp[2]), orig_t, dir_t
        )
        s_arr = s_t.numpy()
    else:
        from scipy.spatial import cKDTree
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components, dijkstra

        idx = np.argwhere(fg)
        n = len(idx)
        m_mat = eff_dir @ np.diag(eff_sp)
        pts = idx.astype(np.float64) @ m_mat.T + eff_orig[None, :]
        vid = np.full(fg.shape, -1, dtype=np.int32)
        vid[fg] = np.arange(n, dtype=np.int32)
        rows_u, cols_u, dists_u = [], [], []
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                for dz in (-1, 0, 1):
                    if (dx, dy, dz) <= (0, 0, 0):
                        continue
                    w = float(np.linalg.norm(m_mat @ np.array([dx, dy, dz], dtype=np.float64)))
                    sx0, sx1 = max(0, -dx), fg.shape[0] - max(0, dx)
                    sy0, sy1 = max(0, -dy), fg.shape[1] - max(0, dy)
                    sz0, sz1 = max(0, -dz), fg.shape[2] - max(0, dz)
                    a = vid[sx0:sx1, sy0:sy1, sz0:sz1]
                    b = vid[sx0 + dx : sx1 + dx, sy0 + dy : sy1 + dy, sz0 + dz : sz1 + dz]
                    m = (a >= 0) & (b >= 0)
                    if np.any(m):
                        rows_u.append(a[m])
                        cols_u.append(b[m])
                        dists_u.append(np.full(int(m.sum()), w, dtype=np.float32))
        s = np.zeros(n, dtype=np.float64)
        if rows_u:
            r_half = np.concatenate(rows_u)
            c_half = np.concatenate(cols_u)
            d_half = np.concatenate(dists_u)
            g = coo_matrix(
                (
                    np.concatenate([d_half, d_half]),
                    (np.concatenate([r_half, c_half]), np.concatenate([c_half, r_half])),
                ),
                shape=(n, n),
            ).tocsr()
            _, comp_labels = connected_components(g, directed=False)
            lcc_id = int(np.argmax(np.bincount(comp_labels)))
            lcc_idx = np.flatnonzero(comp_labels == lcc_id)
            seed0 = int(lcc_idx[int(np.argmin(pts[lcc_idx, 1]))])
            d0 = dijkstra(g, directed=False, indices=seed0)
            pole_b = int(np.argmax(np.where(np.isfinite(d0), d0, -1.0)))
            db0 = dijkstra(g, directed=False, indices=pole_b)
            pole_a = int(np.argmax(np.where(np.isfinite(db0), db0, -1.0)))
            if pts[pole_a, 1] > pts[pole_b, 1]:
                pole_a, pole_b = pole_b, pole_a
                d_a = db0
                d_b = dijkstra(g, directed=False, indices=pole_b)
            else:
                d_a = dijkstra(g, directed=False, indices=pole_a)
                d_b = db0
            fin = np.isfinite(d_a) & np.isfinite(d_b)
            if np.any(fin):
                s[fin] = d_a[fin] / np.maximum(d_a[fin] + d_b[fin], 1e-6)
                if not np.all(fin):
                    _, nn = cKDTree(pts[fin]).query(pts[~fin])
                    s[~fin] = s[fin][nn]
        s_arr = np.zeros(fg.shape, dtype=np.float32)
        s_arr[fg] = s.astype(np.float32)

    if is_ants:
        return ants.copy_image_info(mask_image_or_arr, ants.from_numpy(s_arr))
    if is_torch:
        return torch.as_tensor(s_arr, device=mask_image_or_arr.device)
    return s_arr


def connected_components_3d(
    mask: Any,
    connectivity: int = 26,
) -> tuple[Any, int]:
    """Fast 3D 6/18/26-connected components labeling in canonical raster scan order.

    Returns ``(labels, num_components)``, preserving ``ants.ANTsImage`` headers or ``torch.Tensor``
    devices when supplied.
    """
    if connectivity not in (6, 18, 26):
        raise ValueError(f"connected_components_3d: connectivity must be 6, 18, or 26, got {connectivity}")
    if torch is None:
        raise ImportError("connected_components_3d requires PyTorch.")

    is_ants = _is_ants_image(mask)
    is_torch = isinstance(mask, torch.Tensor)
    arr_np = (mask.view() if hasattr(mask, "view") else mask.numpy()) if is_ants else _to_numpy(mask)
    if arr_np.ndim != 3:
        raise ValueError(f"connected_components_3d expects a 3D mask, got shape {arr_np.shape}")

    from ._aot import get_aot_ext

    _c = get_aot_ext()
    if _c is not None:
        mask_t = torch.as_tensor(np.ascontiguousarray(arr_np > 0, dtype=np.uint8))
        lbl_t, n_comp = _c.connected_components_3d_cpu(mask_t, int(connectivity))
        lbl_np = lbl_t.numpy()
        num_c = int(n_comp)
    else:
        from scipy import ndimage as ndi

        rank = {6: 1, 18: 2, 26: 3}[int(connectivity)]
        struct = ndi.generate_binary_structure(3, rank)
        lbl_np, num_c = ndi.label(arr_np > 0, structure=struct)
        lbl_np = lbl_np.astype(np.int32, copy=False)

    if is_ants:
        return ants.copy_image_info(mask, ants.from_numpy(lbl_np.astype(np.uint32))), num_c
    if is_torch:
        return torch.as_tensor(lbl_np, device=mask.device), num_c
    return lbl_np, num_c


# ---------------------------------------------------------------------------
# Split-Free Binary-Mask Thickness Primitives (Poisson Inward PDE & Lindeberg)
# ---------------------------------------------------------------------------


def _extract_mask_and_spacing_3d(
    mask: Any,
    spacing: Optional[Sequence[float]],
    fn_name: str,
) -> tuple[bool, np.ndarray, tuple[float, float, float]]:
    """Extract ``(is_ants, bool_mask_3d, spacing_mm)`` while preserving physical metadata."""
    is_ants = _is_ants_image(mask)
    if is_ants:
        arr_raw = mask.view() if hasattr(mask, "view") else mask.numpy()
        sp_src = spacing if spacing is not None else mask.spacing
    else:
        arr_raw = _to_numpy(mask)
        sp_src = spacing if spacing is not None else (1.0, 1.0, 1.0)
    arr_np = np.asarray(arr_raw)
    if arr_np.ndim != 3:
        raise ValueError(f"{fn_name} expects a 3D mask, got shape {arr_np.shape}")
    sp = tuple(float(s) for s in sp_src)
    if len(sp) != 3 or any(s <= 0.0 or not np.isfinite(s) for s in sp):
        raise ValueError(f"{fn_name} expects 3 positive finite spacings, got {sp}")
    return is_ants, (arr_np > 0), sp


def poisson_thickness_3d(
    mask: Any,
    *,
    spacing: Optional[Sequence[float]] = None,
    crop_margin: int = 2,
) -> tuple[Any, Dict[str, float]]:
    """Compute split-free inward Poisson thickness on a 3D binary mask in physical millimeters.

    Solves the Dirichlet boundary-value problem ``-Delta u = 1`` inside the foreground mask
    with ``u = 0`` outside, using the exact anisotropic 7-point physical-mm Laplacian.
    For an infinite flat slab of thickness ``T``, ``u(z) = 0.5 * ((T/2)^2 - z^2)``, giving:

    - ``T_field(x) = sqrt(8 * u(x))`` (peaks at ``T`` on the medial sheet)
    - ``mean_equiv_mm = sqrt(12 * mean(u))`` (recovers ``T`` exactly on an infinite slab)

    Parameters
    ----------
    mask : ants.ANTsImage or np.ndarray
        3D binary (or positive-foreground) mask. If an ``ANTsImage`` is supplied, physical
        spacing is read automatically and the output field preserves origin, spacing, and
        direction via ``ants.copy_image_info``.
    spacing : sequence of 3 floats, optional
        Physical voxel spacing in mm (required for non-isotropic raw arrays; defaults to
        ``mask.spacing`` for ``ANTsImage`` or ``(1.0, 1.0, 1.0)`` for arrays).
    crop_margin : int, default 2
        Voxel padding around the foreground bounding box for the sparse solve.

    Returns
    -------
    thickness_field : ants.ANTsImage or np.ndarray
        Float32 voxelwise thickness map ``sqrt(8 * u)`` in mm (zero outside foreground).
    summary : dict[str, float]
        Keys: ``n_voxels``, ``volume_mm3``, ``mean_equiv_mm``, ``p95_mm``, ``max_mm``,
        ``mean_u_mm2``.
    """
    import warnings
    from scipy.sparse import coo_matrix
    from scipy.sparse.linalg import cg, spsolve

    is_ants, fg, sp = _extract_mask_and_spacing_3d(mask, spacing, "poisson_thickness_3d")
    out_arr = np.zeros(fg.shape, dtype=np.float32)
    n_fg = int(fg.sum())
    vol_mm3 = float(n_fg * sp[0] * sp[1] * sp[2])

    if n_fg == 0:
        warnings.warn(
            "poisson_thickness_3d: empty foreground mask; returning NaN summary metrics.",
            RuntimeWarning,
            stacklevel=2,
        )
        summary = {
            "n_voxels": 0,
            "volume_mm3": 0.0,
            "mean_equiv_mm": float("nan"),
            "p95_mm": float("nan"),
            "max_mm": float("nan"),
            "mean_u_mm2": float("nan"),
        }
        out_img = ants.copy_image_info(mask, ants.from_numpy(out_arr)) if is_ants else out_arr
        return out_img, summary

    coords_full = np.argwhere(fg)
    pad = max(int(crop_margin), 1)
    lo = np.maximum(coords_full.min(axis=0) - pad, 0)
    hi = np.minimum(coords_full.max(axis=0) + pad + 1, np.array(fg.shape))
    sl = (slice(int(lo[0]), int(hi[0])), slice(int(lo[1]), int(hi[1])), slice(int(lo[2]), int(hi[2])))
    fg_c = fg[sl]

    idx_map = np.full(fg_c.shape, -1, dtype=np.int32)
    idx_map[fg_c] = np.arange(n_fg, dtype=np.int32)
    coords = np.argwhere(fg_c)
    ix, iy, iz = coords[:, 0], coords[:, 1], coords[:, 2]

    inv_h2 = (1.0 / (sp[0] * sp[0]), 1.0 / (sp[1] * sp[1]), 1.0 / (sp[2] * sp[2]))
    diag_val = 2.0 * (inv_h2[0] + inv_h2[1] + inv_h2[2])

    rows = [np.arange(n_fg, dtype=np.int32)]
    cols = [np.arange(n_fg, dtype=np.int32)]
    vals = [np.full(n_fg, diag_val, dtype=np.float64)]

    nx, ny, nz = fg_c.shape
    for dx, dy, dz, w in (
        (-1, 0, 0, inv_h2[0]),
        (1, 0, 0, inv_h2[0]),
        (0, -1, 0, inv_h2[1]),
        (0, 1, 0, inv_h2[1]),
        (0, 0, -1, inv_h2[2]),
        (0, 0, 1, inv_h2[2]),
    ):
        jx, jy, jz = ix + dx, iy + dy, iz + dz
        inb = (jx >= 0) & (jx < nx) & (jy >= 0) & (jy < ny) & (jz >= 0) & (jz < nz)
        src = np.nonzero(inb)[0]
        dst = idx_map[jx[src], jy[src], jz[src]]
        ok = dst >= 0
        if np.any(ok):
            rows.append(src[ok])
            cols.append(dst[ok])
            vals.append(np.full(int(ok.sum()), -w, dtype=np.float64))

    A = coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
        shape=(n_fg, n_fg),
    )
    rhs = np.ones(n_fg, dtype=np.float64)
    if n_fg <= 2000:
        u_raw = np.asarray(spsolve(A.tocsc(), rhs), dtype=np.float64)
    else:
        u_cg, info = cg(A.tocsr(), rhs, rtol=1e-6, maxiter=2000)
        if info == 0 and np.all(np.isfinite(u_cg)):
            u_raw = np.asarray(u_cg, dtype=np.float64)
        else:
            u_raw = np.asarray(spsolve(A.tocsc(), rhs), dtype=np.float64)
    u = np.maximum(u_raw, 0.0)

    t_crop = np.zeros(fg_c.shape, dtype=np.float32)
    t_crop[fg_c] = np.sqrt(8.0 * u).astype(np.float32)
    out_arr[sl] = t_crop

    mean_u = float(np.mean(u))
    summary = {
        "n_voxels": n_fg,
        "volume_mm3": vol_mm3,
        "mean_equiv_mm": float(np.sqrt(12.0 * mean_u)),
        "p95_mm": float(np.sqrt(8.0 * np.percentile(u, 95))),
        "max_mm": float(np.sqrt(8.0 * np.max(u))),
        "mean_u_mm2": mean_u,
    }
    out_img = ants.copy_image_info(mask, ants.from_numpy(out_arr)) if is_ants else out_arr
    return out_img, summary


def lindeberg_thickness_3d(
    mask: Any,
    *,
    spacing: Optional[Sequence[float]] = None,
    sigma_min_mm: Optional[float] = None,
    sigma_max_mm: float = 4.5,
    n_scales: int = 16,
    gamma: float = 1.0,
) -> tuple[Any, Any, Dict[str, float]]:
    """Compute scale-covariant Lindeberg sheet thickness on a 3D binary mask in physical mm.

    Convolves the binary indicator ``M`` with physical-mm Gaussians across ``n_scales``
    logarithmically spaced scales ``sigma in [sigma_min_mm, sigma_max_mm]`` and selects
    ``sigma*(x) = argmax_sigma sigma^(2*gamma) * (-lambda_1(x; sigma))``, where ``lambda_1``
    is the smallest (most negative) eigenvalue of the 3x3 physical-space Hessian.
    For an ideal slab of thickness ``T`` and ``0 < gamma < 1.5``, the analytic peak occurs at
    ``sigma* = T / (2 * sqrt(3 - 2*gamma))``, so ``T(x) = 2 * sqrt(3 - 2*gamma) * sigma*(x)``
    (at ``gamma = 1.0``, ``T = 2 * sigma*``).

    Parameters
    ----------
    mask : ants.ANTsImage or np.ndarray
        3D binary (or positive-foreground) mask.
    spacing : sequence of 3 floats, optional
        Physical voxel spacing in mm (defaults to ``mask.spacing`` for ``ANTsImage``).
    sigma_min_mm : float, optional
        Lower Gaussian scale bound in physical mm. When ``None`` (default), uses the
        Nyquist-safe floor ``max(0.6, max(spacing))`` to prevent sub-voxel 2nd-derivative
        aliasing on 1 mm or anisotropic clinical scans.
    sigma_max_mm : float, default 4.5
        Upper Gaussian scale bound in physical mm.
    n_scales : int, default 16
        Number of logarithmically spaced scales (must be >= 3).
    gamma : float, default 1.0
        Lindeberg scale-normalization exponent (must satisfy ``0 < gamma < 1.5``).

    Returns
    -------
    thickness_map : ants.ANTsImage or np.ndarray
        Float32 voxelwise thickness ``2 * sqrt(3 - 2*gamma) * sigma*`` in mm (zero outside mask).
    response_map : ants.ANTsImage or np.ndarray
        Float32 peak scale-normalized sheet response ``max_sigma sigma^(2*gamma) * (-lambda_1)``.
    summary : dict[str, float]
        Keys: ``n_voxels``, ``volume_mm3``, ``mean_r2_mm``, ``mean_r1_mm``, ``median_mm``,
        ``thickness_over_vol_cbrt``, ``sigma_min_mm``, ``gamma``.
    """
    import warnings
    from scipy.ndimage import gaussian_filter1d

    if int(n_scales) < 3:
        raise ValueError(f"lindeberg_thickness_3d requires n_scales >= 3, got {n_scales}")
    if not (0.0 < float(gamma) < 1.5):
        raise ValueError(f"lindeberg_thickness_3d requires 0 < gamma < 1.5, got {gamma}")

    is_ants, fg, sp = _extract_mask_and_spacing_3d(mask, spacing, "lindeberg_thickness_3d")
    eff_sigma_min = float(sigma_min_mm) if sigma_min_mm is not None else max(0.6, float(max(sp)))
    if not (0.0 < eff_sigma_min < float(sigma_max_mm)):
        raise ValueError(
            f"lindeberg_thickness_3d requires 0 < sigma_min_mm < sigma_max_mm, "
            f"got ({eff_sigma_min}, {sigma_max_mm})"
        )

    thk_arr = np.zeros(fg.shape, dtype=np.float32)
    resp_arr = np.zeros(fg.shape, dtype=np.float32)
    n_fg = int(fg.sum())
    vol_mm3 = float(n_fg * sp[0] * sp[1] * sp[2])

    if n_fg == 0:
        warnings.warn(
            "lindeberg_thickness_3d: empty foreground mask; returning NaN summary metrics.",
            RuntimeWarning,
            stacklevel=2,
        )
        summary = {
            "n_voxels": 0,
            "volume_mm3": 0.0,
            "mean_r2_mm": float("nan"),
            "mean_r1_mm": float("nan"),
            "median_mm": float("nan"),
            "thickness_over_vol_cbrt": float("nan"),
            "sigma_min_mm": eff_sigma_min,
            "gamma": float(gamma),
        }
        if is_ants:
            return (
                ants.copy_image_info(mask, ants.from_numpy(thk_arr)),
                ants.copy_image_info(mask, ants.from_numpy(resp_arr)),
                summary,
            )
        return thk_arr, resp_arr, summary

    coords_full = np.argwhere(fg)
    pad_vox = np.array([int(np.ceil(3.0 * float(sigma_max_mm) / s)) + 2 for s in sp], dtype=int)
    lo = np.maximum(coords_full.min(axis=0) - pad_vox, 0)
    hi = np.minimum(coords_full.max(axis=0) + pad_vox + 1, np.array(fg.shape))
    sl = (slice(int(lo[0]), int(hi[0])), slice(int(lo[1]), int(hi[1])), slice(int(lo[2]), int(hi[2])))
    fg_c = fg[sl]
    vol_c = fg_c.astype(np.float32)

    sigmas = np.geomspace(eff_sigma_min, float(sigma_max_mm), int(n_scales))
    log_s = np.log(sigmas)
    sx, sy, sz = sp
    resp_stack = np.empty((len(sigmas), n_fg), dtype=np.float32)

    for k, sig in enumerate(sigmas):
        sv = (sig / sx, sig / sy, sig / sz)
        gz0 = gaussian_filter1d(vol_c, sigma=sv[2], axis=2, order=0, mode="constant")
        gz1 = gaussian_filter1d(vol_c, sigma=sv[2], axis=2, order=1, mode="constant")
        gz2 = gaussian_filter1d(vol_c, sigma=sv[2], axis=2, order=2, mode="constant")
        gy0_gz0 = gaussian_filter1d(gz0, sigma=sv[1], axis=1, order=0, mode="constant")
        gy1_gz0 = gaussian_filter1d(gz0, sigma=sv[1], axis=1, order=1, mode="constant")
        gy2_gz0 = gaussian_filter1d(gz0, sigma=sv[1], axis=1, order=2, mode="constant")
        gy0_gz1 = gaussian_filter1d(gz1, sigma=sv[1], axis=1, order=0, mode="constant")
        gy1_gz1 = gaussian_filter1d(gz1, sigma=sv[1], axis=1, order=1, mode="constant")
        gy0_gz2 = gaussian_filter1d(gz2, sigma=sv[1], axis=1, order=0, mode="constant")
        dxx = gaussian_filter1d(gy0_gz0, sigma=sv[0], axis=0, order=2, mode="constant")[fg_c] / (sx * sx)
        dyy = gaussian_filter1d(gy2_gz0, sigma=sv[0], axis=0, order=0, mode="constant")[fg_c] / (sy * sy)
        dzz = gaussian_filter1d(gy0_gz2, sigma=sv[0], axis=0, order=0, mode="constant")[fg_c] / (sz * sz)
        dxy = gaussian_filter1d(gy1_gz0, sigma=sv[0], axis=0, order=1, mode="constant")[fg_c] / (sx * sy)
        dxz = gaussian_filter1d(gy0_gz1, sigma=sv[0], axis=0, order=1, mode="constant")[fg_c] / (sx * sz)
        dyz = gaussian_filter1d(gy1_gz1, sigma=sv[0], axis=0, order=0, mode="constant")[fg_c] / (sy * sz)

        H = np.empty((n_fg, 3, 3), dtype=np.float32)
        H[:, 0, 0] = dxx
        H[:, 1, 1] = dyy
        H[:, 2, 2] = dzz
        H[:, 0, 1] = H[:, 1, 0] = dxy
        H[:, 0, 2] = H[:, 2, 0] = dxz
        H[:, 1, 2] = H[:, 2, 1] = dyz
        lam_min = np.linalg.eigvalsh(H)[:, 0]
        resp_stack[k] = np.maximum(-lam_min * (sig ** (2.0 * float(gamma))), 0.0)

    k_best = np.argmax(resp_stack, axis=0)
    r_best = resp_stack[k_best, np.arange(n_fg)]

    log_s_star = log_s[k_best].astype(np.float64)
    interior = (k_best > 0) & (k_best < len(sigmas) - 1)
    if np.any(interior):
        idx_int = np.nonzero(interior)[0]
        kb = k_best[idx_int]
        ym = resp_stack[kb - 1, idx_int].astype(np.float64)
        y0 = resp_stack[kb, idx_int].astype(np.float64)
        yp = resp_stack[kb + 1, idx_int].astype(np.float64)
        denom = ym - 2.0 * y0 + yp
        valid = np.abs(denom) > 1e-12
        delta = np.zeros_like(denom)
        delta[valid] = 0.5 * (ym[valid] - yp[valid]) / denom[valid]
        delta = np.clip(delta, -0.5, 0.5)
        log_s_star[idx_int] += delta * (log_s[1] - log_s[0])

    calib = 2.0 * np.sqrt(3.0 - 2.0 * float(gamma))
    t_vox = calib * np.exp(log_s_star)

    thk_c = np.zeros(fg_c.shape, dtype=np.float32)
    resp_c = np.zeros(fg_c.shape, dtype=np.float32)
    thk_c[fg_c] = t_vox.astype(np.float32)
    resp_c[fg_c] = r_best.astype(np.float32)
    thk_arr[sl] = thk_c
    resp_arr[sl] = resp_c

    r1 = r_best.astype(np.float64)
    r2 = r1 * r1
    w1_sum = float(np.sum(r1))
    w2_sum = float(np.sum(r2))
    mean_r1 = float(np.sum(t_vox * r1) / w1_sum) if w1_sum > 0.0 else float("nan")
    mean_r2 = float(np.sum(t_vox * r2) / w2_sum) if w2_sum > 0.0 else float("nan")
    cbrt_vol = vol_mm3 ** (1.0 / 3.0) if vol_mm3 > 0.0 else float("nan")

    summary = {
        "n_voxels": n_fg,
        "volume_mm3": vol_mm3,
        "mean_r2_mm": mean_r2,
        "mean_r1_mm": mean_r1,
        "median_mm": float(np.median(t_vox)),
        "thickness_over_vol_cbrt": float(mean_r2 / cbrt_vol) if np.isfinite(mean_r2) and cbrt_vol > 0.0 else float("nan"),
        "sigma_min_mm": eff_sigma_min,
        "gamma": float(gamma),
    }
    if is_ants:
        return (
            ants.copy_image_info(mask, ants.from_numpy(thk_arr)),
            ants.copy_image_info(mask, ants.from_numpy(resp_arr)),
            summary,
        )
    return thk_arr, resp_arr, summary
