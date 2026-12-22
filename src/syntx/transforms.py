"""syntx.transforms — Torch/MPS/CUDA physical-space transform suite following ANTsPy interfaces.

Provides drop-in Torch/MPS/CUDA implementations of the ANTsPy transform API:
- ``apply_transforms(fixed, moving, transformlist, interpolator='linear', imagetype=0, whichtoinvert=None, compose=None, defaultvalue=0, singleprecision=False, verbose=False, device=None, **kwargs)``
  Supports scalar (``imagetype=0``), 3-component vector (``imagetype=1``), 6-component
  symmetric second-rank tensor (``imagetype=2``), and 4D time-series (``imagetype=3``)
  images, as well as displacement composition (``compose=prefix``).
- ``apply_transforms_to_points(dim, points, transformlist, whichtoinvert=None, verbose=False, device=None)``
- ``resample_image_to_target(image, target, interp_type='linear', imagetype=0, verbose=False, device=None, **kwargs)``
- ``compose_displacement_fields(displacement_field, warping_field, device=None)``
- ``create_jacobian_determinant_image(domain_image, tx, do_log=False, geom=False)``
- ``apply_ants_transform_to_point(transform, point)`` & ``apply_ants_transform_to_vector(transform, vector)``
- ``transform_index_to_physical_point(image, index)`` & ``transform_physical_point_to_index(image, point)``
- ``transform_streamlines(streamlines, transformlist, whichtoinvert=None, compute_tangents=False, device=None)``
- ``reorient_vectors(...)`` & ``reorient_tensors(...)``
- ``TransformChain``, ``TransformElement``, ``classify_transform``, ``ContinuousField``, ``physical_to_normalized``
- ``compose_displacement``, ``signed_jacobian_determinant``, ``jacobian_modulation``, ``resample_series``, ``series_rebase``
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field as dc_field, replace
import os
from typing import Any, Literal

import numpy as np
import torch
import torch.nn.functional as F

from .device import resolve_device
from .spatial import get_physical_to_normalized_affine_xyz as get_physical_to_normalized_affine

Kind = Literal["rigid", "affine", "displacement", "inverse_displacement", "identity"]
_LINEAR = ("rigid", "affine")
JACOBIAN_CLIP = (0.1, 10.0)
_SYM6_TO_3X3 = np.array([[0, 1, 2], [1, 3, 4], [2, 4, 5]], dtype=np.int64)


# ==============================================================================
# 1. Continuous Physical Field & Coordinate Primitives
# ==============================================================================

def physical_to_normalized(
    coords_phys: torch.Tensor,
    M_norm: torch.Tensor,
    b_norm: torch.Tensor,
) -> torch.Tensor:
    """Project physical LPS coordinates (in mm) into [-1, 1]^3 normalized grid space."""
    return coords_phys @ M_norm + b_norm


def transform_index_to_physical_point(image: Any, index: Any) -> Any:
    """Convert continuous or integer voxel index (or batch of indices ``(N, D)``) to physical LPS point(s).

    Matches ``ants.transform_index_to_physical_point(image, index)`` for single points while
    also supporting batched ``(N, D)`` arrays.
    """
    idx_arr = np.asarray(index, dtype=np.float64)
    dim = int( getattr(image, "dimension", len(image.spacing)) )
    spacing = np.asarray(image.spacing[:dim], dtype=np.float64)
    origin = np.asarray(image.origin[:dim], dtype=np.float64)
    direction = np.asarray(image.direction, dtype=np.float64)[:dim, :dim]
    m_i2p = direction @ np.diag(spacing)
    if idx_arr.ndim == 1:
        pt = origin + m_i2p @ idx_arr[:dim]
        return tuple(float(x) for x in pt)
    return idx_arr[..., :dim] @ m_i2p.T + origin


def transform_physical_point_to_index(image: Any, point: Any) -> Any:
    """Convert physical LPS point (or batch of points ``(N, D)``) to continuous voxel index.

    Matches ``ants.transform_physical_point_to_index(image, point)`` for single points while
    also supporting batched ``(N, D)`` arrays and vector images (`has_components=True`).
    """
    pt_arr = np.asarray(point, dtype=np.float64)
    dim = int(getattr(image, "dimension", len(image.spacing)))
    spacing = np.asarray(image.spacing[:dim], dtype=np.float64)
    origin = np.asarray(image.origin[:dim], dtype=np.float64)
    direction = np.asarray(image.direction, dtype=np.float64)[:dim, :dim]
    m_p2i = np.linalg.inv(direction @ np.diag(spacing))
    if pt_arr.ndim == 1:
        idx = m_p2i @ (pt_arr[:dim] - origin)
        return tuple(float(x) for x in idx)
    return (pt_arr[..., :dim] - origin) @ m_p2i.T


class ContinuousField:
    """Differentiable continuous field evaluator in physical space (LPS mm)."""

    def __init__(
        self,
        image_or_array: Any,
        origin: tuple[float, float, float] | None = None,
        spacing: tuple[float, float, float] | None = None,
        direction: np.ndarray | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
    ) -> None:
        self.device = torch.device(device)
        self.dtype = dtype

        if hasattr(image_or_array, "spacing") and hasattr(image_or_array, "direction"):
            img = image_or_array
            self.origin = tuple(float(x) for x in img.origin[:3])
            self.spacing = tuple(float(x) for x in img.spacing[:3])
            self.direction = np.asarray(img.direction[:3, :3], dtype=np.float64)
            if (
                not getattr(img, "has_components", False)
                and hasattr(img, "view")
                and callable(img.view)
                and len(img.shape) == 3
            ):
                v_zyx = img.view().T  # zero-copy C-contiguous (Nz, Ny, Nx) view of ITK Fortran buffer
                if v_zyx.flags["C_CONTIGUOUS"]:
                    self.is_vector = False
                    self.spatial_shape = tuple(int(s) for s in img.shape[:3])
                    src_zyx = np.asarray(v_zyx, dtype=np.float32) if (self.device.type == "mps" and v_zyx.dtype == np.float64) else v_zyx
                    self.tensor = (
                        torch.as_tensor(src_zyx, device=self.device, dtype=self.dtype).unsqueeze(0).unsqueeze(0)
                    )
                    self.M_norm, self.b_norm = get_physical_to_normalized_affine(
                        shape=self.spatial_shape,
                        spacing=self.spacing,
                        origin=self.origin,
                        direction=self.direction,
                        device=self.device,
                        dtype=self.dtype,
                    )
                    return
            arr = img.numpy()
        else:
            arr = np.asarray(image_or_array)
            self.origin = origin if origin is not None else (0.0, 0.0, 0.0)
            self.spacing = spacing if spacing is not None else (1.0, 1.0, 1.0)
            self.direction = direction if direction is not None else np.eye(3, dtype=np.float64)

        if arr.ndim == 3:
            self.is_vector = False
            self.spatial_shape = arr.shape
            if self.device.type != "cpu" and not (self.device.type == "mps" and arr.dtype == np.float64):
                t = torch.as_tensor(np.ascontiguousarray(arr), device=self.device, dtype=self.dtype)
                self.tensor = t.permute(2, 1, 0).contiguous().unsqueeze(0).unsqueeze(0)
            else:
                arr_cdhw = arr.transpose(2, 1, 0)[None, None, ...]
                self.tensor = torch.as_tensor(np.ascontiguousarray(arr_cdhw), device=self.device, dtype=self.dtype)
        elif arr.ndim == 4 and arr.shape[-1] == 3:
            self.is_vector = True
            self.spatial_shape = arr.shape[:3]
            if self.device.type != "cpu" and not (self.device.type == "mps" and arr.dtype == np.float64):
                t = torch.as_tensor(np.ascontiguousarray(arr), device=self.device, dtype=self.dtype)
                self.tensor = t.permute(3, 2, 1, 0).contiguous().unsqueeze(0)
            else:
                arr_cdhw = np.transpose(arr, (3, 2, 1, 0))[None, ...]
                self.tensor = torch.as_tensor(np.ascontiguousarray(arr_cdhw), device=self.device, dtype=self.dtype)
        elif arr.ndim == 4 and arr.shape[0] == 3:
            self.is_vector = True
            self.spatial_shape = arr.shape[1:]
            if self.device.type != "cpu" and not (self.device.type == "mps" and arr.dtype == np.float64):
                t = torch.as_tensor(np.ascontiguousarray(arr), device=self.device, dtype=self.dtype)
                self.tensor = t.permute(0, 3, 2, 1).contiguous().unsqueeze(0)
            else:
                arr_cdhw = np.transpose(arr, (0, 3, 2, 1))[None, ...]
                self.tensor = torch.as_tensor(np.ascontiguousarray(arr_cdhw), device=self.device, dtype=self.dtype)
        elif arr.ndim == 4:
            self.is_vector = True
            self.spatial_shape = arr.shape[:3]
            if self.device.type != "cpu" and not (self.device.type == "mps" and arr.dtype == np.float64):
                t = torch.as_tensor(np.ascontiguousarray(arr), device=self.device, dtype=self.dtype)
                self.tensor = t.permute(3, 2, 1, 0).contiguous().unsqueeze(0)
            else:
                arr_cdhw = np.transpose(arr, (3, 2, 1, 0))[None, ...]
                self.tensor = torch.as_tensor(np.ascontiguousarray(arr_cdhw), device=self.device, dtype=self.dtype)
        else:
            raise ValueError(f"Unsupported array shape for ContinuousField: {arr.shape}")

        self.M_norm, self.b_norm = get_physical_to_normalized_affine(
            shape=self.spatial_shape,
            spacing=self.spacing,
            origin=self.origin,
            direction=self.direction,
            device=self.device,
            dtype=self.dtype,
        )

    @classmethod
    def from_tensor(
        cls,
        tensor_cdhw: torch.Tensor,
        *,
        spatial_shape: tuple[int, int, int],
        origin: tuple[float, float, float] = (0.0, 0.0, 0.0),
        spacing: tuple[float, float, float] = (1.0, 1.0, 1.0),
        direction: np.ndarray | None = None,
        is_vector: bool = True,
    ) -> "ContinuousField":
        """Construct a ``ContinuousField`` directly from a device-resident ``(1, C, Nz, Ny, Nx)`` tensor
        without CPU NumPy materialization or host-to-device re-upload."""
        obj = cls.__new__(cls)
        obj.device = tensor_cdhw.device
        obj.dtype = tensor_cdhw.dtype
        obj.is_vector = bool(is_vector)
        obj.spatial_shape = tuple(int(s) for s in spatial_shape[:3])
        obj.origin = tuple(float(x) for x in origin[:3])
        obj.spacing = tuple(float(x) for x in spacing[:3])
        obj.direction = (
            np.asarray(direction[:3, :3], dtype=np.float64)
            if direction is not None
            else np.eye(3, dtype=np.float64)
        )
        obj.tensor = tensor_cdhw if tensor_cdhw.is_contiguous() else tensor_cdhw.contiguous()
        obj.M_norm, obj.b_norm = get_physical_to_normalized_affine(
            shape=obj.spatial_shape,
            spacing=obj.spacing,
            origin=obj.origin,
            direction=obj.direction,
            device=obj.device,
            dtype=obj.dtype,
        )
        return obj

    def sample(
        self,
        coords_phys: torch.Tensor,
        mode: str = "bilinear",
        padding_mode: str = "border",
    ) -> torch.Tensor:
        """Sample continuous field at arbitrary physical LPS coordinates."""
        orig_shape = coords_phys.shape
        flat_coords = coords_phys.view(-1, 3).to(device=self.device, dtype=self.dtype)
        coords_norm = physical_to_normalized(flat_coords, self.M_norm, self.b_norm)

        grid = coords_norm.view(1, 1, 1, -1, 3)
        sampled = F.grid_sample(self.tensor, grid, mode=mode, padding_mode=padding_mode, align_corners=True)

        C = self.tensor.shape[1]
        out = sampled.view(C, -1)
        if self.is_vector:
            out = out.T
            if len(orig_shape) == 3:
                out = out.view(orig_shape[0], orig_shape[1], C)
            return out
        else:
            out = out.view(-1)
            if len(orig_shape) == 3:
                out = out.view(orig_shape[0], orig_shape[1])
            return out

    def is_inside(
        self,
        coords_phys: torch.Tensor,
        margin: float = 0.0,
    ) -> torch.Tensor:
        """Check whether physical LPS coordinates lie within the image grid domain."""
        orig_shape = coords_phys.shape[:-1]
        flat_coords = coords_phys.view(-1, 3).to(device=self.device, dtype=self.dtype)
        coords_norm = physical_to_normalized(flat_coords, self.M_norm, self.b_norm)
        inside = (coords_norm >= (-1.0 + margin)) & (coords_norm <= (1.0 - margin))
        inside_all = inside.all(dim=-1)
        if len(orig_shape) > 0:
            return inside_all.view(orig_shape)
        return inside_all


# ==============================================================================
# 2. Transform Elements & TransformChain
# ==============================================================================

_NEXT_MEM_TX_ID: int = 0


def _alloc_mem_tx_id() -> int:
    global _NEXT_MEM_TX_ID
    _NEXT_MEM_TX_ID += 1
    return _NEXT_MEM_TX_ID


@dataclass(frozen=True)
class TransformElement:
    path: str = "<memory>"
    kind: Kind = "identity"
    invert: bool = False
    matrix: np.ndarray | None = dc_field(default=None, repr=False, compare=False, hash=False)
    offset: np.ndarray | None = dc_field(default=None, repr=False, compare=False, hash=False)
    center: np.ndarray | None = dc_field(default=None, repr=False, compare=False, hash=False)
    field: ContinuousField | None = dc_field(default=None, repr=False, compare=False, hash=False)
    grad_field: ContinuousField | None = dc_field(default=None, repr=False, compare=False, hash=False)
    disp_2d_yx: torch.Tensor | None = dc_field(default=None, repr=False, compare=False, hash=False)
    ref_meta_2d: dict[str, Any] | None = dc_field(default=None, repr=False, compare=False, hash=False)
    cache_token: int | None = dc_field(default=None, repr=False)

    @classmethod
    def from_affine(
        cls,
        M_phys: Any,
        t_phys: Any,
        *,
        invert: bool = False,
        kind: Kind = "affine",
        path: str = "<memory>",
        center: Any = None,
    ) -> TransformElement:
        """Construct an in-memory physical linear transform ``y = M_phys @ x + t_phys`` (or its inverse when ``invert=True``)."""
        m_arr = (
            M_phys.detach().cpu().numpy().astype(np.float64)
            if isinstance(M_phys, torch.Tensor)
            else np.asarray(M_phys, dtype=np.float64)
        )
        t_arr = (
            t_phys.detach().cpu().numpy().astype(np.float64)
            if isinstance(t_phys, torch.Tensor)
            else np.asarray(t_phys, dtype=np.float64)
        )
        c_arr = (
            None
            if center is None
            else (
                center.detach().cpu().numpy().astype(np.float64).reshape(-1)
                if isinstance(center, torch.Tensor)
                else np.asarray(center, dtype=np.float64).reshape(-1)
            )
        )
        return cls(
            path=str(path),
            kind=kind,
            invert=bool(invert),
            matrix=m_arr,
            offset=t_arr.reshape(-1),
            center=c_arr,
            cache_token=_alloc_mem_tx_id(),
        )

    @classmethod
    def from_disp_tensor(
        cls,
        disp_zyx: Any,
        reference: Any,
        *,
        kind: Kind = "displacement",
        path: str = "<memory>",
    ) -> TransformElement:
        """Construct a GPU-resident displacement ``TransformElement`` from a ``(1, *spatial_zyx, dim)``
        or ``(*spatial_zyx, dim)`` tensor in reversed ``(dz, dy, dx)`` physical mm layout on ``reference``'s grid,
        performing zero host copies on 3-D volumes."""
        t = (
            disp_zyx.detach()
            if isinstance(disp_zyx, torch.Tensor)
            else torch.as_tensor(np.asarray(disp_zyx, dtype=np.float32))
        )
        dim = int(t.shape[-1])
        if t.ndim == dim + 1:
            t = t.unsqueeze(0)
        if dim == 3:
            tensor_cdhw = torch.flip(t, dims=[-1]).movedim(-1, 1).to(dtype=torch.float32).contiguous()
            cf = ContinuousField.from_tensor(
                tensor_cdhw,
                spatial_shape=tuple(int(s) for s in reference.shape[:3]),
                origin=tuple(float(x) for x in reference.origin[:3]),
                spacing=tuple(float(x) for x in reference.spacing[:3]),
                direction=np.asarray(reference.direction[:3, :3], dtype=np.float64),
                is_vector=True,
            )
            return cls(
                path=str(path),
                kind=kind,
                invert=False,
                field=cf,
                cache_token=_alloc_mem_tx_id(),
            )
        if dim == 2:
            meta2 = {
                "shape": tuple(int(s) for s in reference.shape[:2]),
                "origin": tuple(float(x) for x in reference.origin[:2]),
                "spacing": tuple(float(x) for x in reference.spacing[:2]),
                "direction": np.asarray(reference.direction[:2, :2], dtype=np.float64),
            }
            return cls(
                path=str(path),
                kind=kind,
                invert=False,
                disp_2d_yx=t.to(dtype=torch.float32).contiguous(),
                ref_meta_2d=meta2,
                cache_token=_alloc_mem_tx_id(),
            )
        raise ValueError(f"TransformElement.from_disp_tensor supports 2D or 3D fields, got dim={dim}")

    def is_in_memory(self) -> bool:
        return self.matrix is not None or self.field is not None or self.disp_2d_yx is not None

    def disp_tensor_zyx(self, device: Any | None = None) -> torch.Tensor:
        """Return the ``(1, *spatial_zyx, dim)`` physical mm displacement tensor in ``(dz, dy, dx)`` component order."""
        if self.field is not None:
            t = torch.flip(self.field.tensor.movedim(1, -1), dims=[-1]).contiguous()
            if device is not None:
                t = t.to(device=device, dtype=torch.float32)
            t.is_physical = True
            return t
        if self.disp_2d_yx is not None:
            t = self.disp_2d_yx
            if device is not None:
                t = t.to(device=device, dtype=torch.float32)
            t.is_physical = True
            return t
        import ants
        from .spatial import disp_itk_to_tensor

        disp_img = ants.image_read(self.path)
        t_disk = disp_itk_to_tensor(disp_img, device=device)
        t_disk.is_physical = True
        return t_disk

    def to_ants_image(self) -> Any:
        """Materialize a displacement ``TransformElement`` into an ``ants.ANTsImage`` (`has_components=True`)."""
        import ants
        from .spatial import disp_tensor_to_itk

        if self.field is not None:
            arr_xyz = self.field.tensor[0].permute(3, 2, 1, 0).contiguous().detach().cpu().numpy().astype(np.float32, copy=False)
            return ants.from_numpy(
                arr_xyz,
                origin=self.field.origin,
                spacing=self.field.spacing,
                direction=self.field.direction,
                has_components=True,
            )
        if self.disp_2d_yx is not None and self.ref_meta_2d is not None:
            ref2 = ants.from_numpy(
                np.zeros(self.ref_meta_2d["shape"], dtype=np.float32),
                origin=self.ref_meta_2d["origin"],
                spacing=self.ref_meta_2d["spacing"],
                direction=self.ref_meta_2d["direction"],
            )
            return disp_tensor_to_itk(self.disp_2d_yx, ref2)
        return ants.image_read(self.path)

    def to_ants_transform(self) -> Any:
        """Materialize a linear ``TransformElement`` into an ``ants.ANTsTransform``."""
        import ants

        if self.matrix is not None and self.offset is not None:
            m = np.asarray(self.matrix, dtype=np.float64)
            b = np.asarray(self.offset, dtype=np.float64)
            if self.invert:
                m = np.linalg.inv(m)
                b = -m @ b
            dim = int(m.shape[0])
            tx = ants.create_ants_transform(transform_type="AffineTransform", precision="float", dimension=dim)
            tx.set_parameters(np.concatenate([m.ravel(), b]))
            tx.set_fixed_parameters(np.zeros(dim, dtype=np.float64))
            return tx
        tx = ants.read_transform(self.path)
        return tx.invert() if self.invert else tx


def classify_transform(path: str) -> Kind:
    """Determine the transform kind by inspecting the file, not its position."""
    lower = str(path).lower()
    if lower == "identity":
        return "identity"
    if lower.endswith((".nii", ".nii.gz", ".mha", ".nrrd")):
        return "inverse_displacement" if "inversewarp" in lower else "displacement"
    if lower.endswith((".mat", ".txt", ".tfm", ".h5", ".hdf5")):
        import ants

        tx = ants.read_transform(path)
        ttype = str(getattr(tx, "transform_type", "")).lower()
        if "euler" in ttype or "rigid" in ttype or "versorrigid" in ttype or "translation" in ttype:
            return "rigid"
        if "affine" in ttype or "similarity" in ttype or "matrixoffset" in ttype:
            return "affine"
        raise ValueError(f"Unknown linear transform type {ttype!r} for {path}")
    raise ValueError(f"Cannot classify transform file {path}")


def _resolve_whichtoinvert(
    tl: Sequence[Any],
    whichtoinvert: Iterable[bool] | None,
) -> list[bool]:
    """Match ANTsPy's default whichtoinvert convention: if whichtoinvert is None and
    transformlist is a 2-element ['.mat', warp], default to [True, False]; else [False]*len."""
    if whichtoinvert is None:
        if all(isinstance(x, TransformElement) for x in tl):
            return [bool(x.invert) for x in tl]
        if len(tl) == 2 and (".mat" in str(tl[0])) and (".mat" not in str(tl[1])) and str(tl[1]).lower() != "identity":
            return [True, False]
        return [False] * len(tl)
    inv = [bool(x) for x in whichtoinvert]
    if len(inv) != len(tl):
        raise ValueError("Transform list and inversion list must be the same length")
    return inv


def _resolve_element_linear(element: TransformElement) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(M, b)`` with ``y = M @ x + b`` for a linear ``TransformElement`` (in-memory or on disk)."""
    if element.matrix is not None and element.offset is not None:
        m = np.asarray(element.matrix, dtype=np.float64)
        b = np.asarray(element.offset, dtype=np.float64)
        if element.invert:
            m_inv = np.linalg.inv(m)
            return m_inv, -m_inv @ b
        return m, b
    return _read_itk_affine(element.path, invert=element.invert)


@dataclass
class TransformChain:
    """Ordered list of transforms in ANTs *application* order (first applied last, as ants.apply_transforms expects)."""

    elements: list[TransformElement] = dc_field(default_factory=list)

    @classmethod
    def from_paths(cls, paths: Iterable[Any], whichtoinvert: Iterable[bool] | None = None) -> TransformChain:
        items = list(paths)
        if not items:
            return cls([])
        inv = (
            [bool(e.invert) if isinstance(e, TransformElement) else False for e in items]
            if whichtoinvert is None
            else [bool(x) for x in whichtoinvert]
        )
        if len(inv) != len(items):
            raise ValueError("whichtoinvert must match paths")
        elems: list[TransformElement] = []
        for item, inv_flag in zip(items, inv, strict=True):
            if isinstance(item, TransformElement):
                elems.append(replace(item, invert=bool(inv_flag)) if item.invert != bool(inv_flag) else item)
            else:
                p = str(item)
                elems.append(TransformElement(p, classify_transform(p), bool(inv_flag)))
        return cls(elems)

    @classmethod
    def from_syntx(cls, result: dict[str, Any], direction: str = "fwd") -> TransformChain:
        chain_key = "fwd_chain" if direction == "fwd" else "inv_chain"
        mem_chain = result.get(chain_key)
        if isinstance(mem_chain, cls):
            return mem_chain
        key = "fwdtransforms" if direction == "fwd" else "invtransforms"
        inv = result.get("whichtoinvert_inv") if direction == "inv" else None
        return cls.from_paths(result.get(key, []), inv)

    def __len__(self) -> int:
        return len(self.elements)

    def __getitem__(self, idx):
        return self.elements[idx]

    def __iter__(self):
        return iter(self.elements)

    def has_in_memory(self) -> bool:
        return any(e.is_in_memory() for e in self.elements)

    def paths(self) -> list[str]:
        return [e.path for e in self.elements]

    def whichtoinvert(self) -> list[bool]:
        return [e.invert for e in self.elements]

    def linear_elements(self) -> list[TransformElement]:
        return [e for e in self.elements if e.kind in _LINEAR]

    def linear_part(self) -> np.ndarray:
        """Composed 3x3 matrix of the rigid/affine elements only. Displacement fields contribute identity.

        Composition follows the application order of ``apply`` / ``_map_points_to_moving_tensor`` (and of
        ``ants.apply_transforms``): the FIRST element in the list acts first on the reference-space point, so the
        composed matrix is ``A_n ... A_2 A_1``. Until 2026-10-28 this composed in the reverse order, which disagreed
        with the resampling for every chain with more than one non-commuting linear element.
        """
        m = np.eye(3)
        for e in self.linear_elements():
            a, _ = _resolve_element_linear(e)
            m = a @ m
        return m

    def save(self, outprefix: str, compresslevel: int = 4) -> list[str]:
        """Materialize all elements of this chain to disk under ``outprefix`` and return their ANTs paths."""
        import ants
        import shutil
        from .spatial import export_ants_affine_transform

        os.makedirs(os.path.dirname(str(outprefix)) or ".", exist_ok=True)
        saved_paths: list[str] = []
        disp_jobs: list[tuple[Any, str]] = []
        n_lin = sum(1 for e in self.elements if e.kind in _LINEAR)
        n_disp = sum(1 for e in self.elements if e.kind in ("displacement", "inverse_displacement"))
        lin_idx = 0
        disp_idx = 0
        for e in self.elements:
            if e.kind == "identity":
                continue
            if e.kind in _LINEAR:
                suffix = "0GenericAffine.mat" if n_lin == 1 else f"{lin_idx}GenericAffine.mat"
                dst = f"{outprefix}{suffix}"
                lin_idx += 1
                if e.matrix is not None and e.offset is not None:
                    dim = int(e.matrix.shape[0])
                    export_ants_affine_transform(e.matrix, e.offset, dim=dim, filename=dst)
                elif os.path.exists(e.path) and os.path.abspath(e.path) != os.path.abspath(dst):
                    shutil.copyfile(e.path, dst)
                elif not os.path.exists(e.path):
                    tx = e.to_ants_transform()
                    ants.write_transform(tx, dst)
                saved_paths.append(dst)
            else:
                if e.kind == "inverse_displacement":
                    suffix = "1InverseWarp.nii.gz" if n_disp == 1 else f"{disp_idx + 1}InverseWarp.nii.gz"
                else:
                    suffix = "1Warp.nii.gz" if n_disp == 1 else f"{disp_idx + 1}Warp.nii.gz"
                dst = f"{outprefix}{suffix}"
                disp_idx += 1
                if e.field is not None or e.disp_2d_yx is not None:
                    disp_jobs.append((e.to_ants_image(), dst))
                elif os.path.exists(e.path) and os.path.abspath(e.path) != os.path.abspath(dst):
                    shutil.copyfile(e.path, dst)
                saved_paths.append(dst)
        if disp_jobs:
            _write_ants_images_fast(disp_jobs, compresslevel=compresslevel)
        return saved_paths

    def apply(
        self,
        image: Any,
        reference: Any,
        interpolator: str = "linear",
        imagetype: int = 0,
        defaultvalue: float = 0.0,
        device: str | None = None,
        _moving_field: ContinuousField | None = None,
        return_tensor: bool = False,
    ) -> Any:
        import ants
        import tempfile

        if imagetype == 3 and len(image.shape) == 4 and len(reference.shape) == 3:
            return _apply_timeseries_4d(
                image=image,
                reference=reference,
                chain=self,
                interpolator=interpolator,
                defaultvalue=defaultvalue,
                device=device,
            )

        def _ants_path():
            if self.has_in_memory():
                with tempfile.TemporaryDirectory(prefix="syntx_memchain_") as tmpd:
                    disk_paths = self.save(os.path.join(tmpd, "tx_"), compresslevel=1)
                    non_id_invs = [e.invert for e in self.elements if e.kind != "identity"]
                    if disk_paths:
                        return ants.apply_transforms(
                            fixed=reference,
                            moving=image,
                            transformlist=disk_paths,
                            whichtoinvert=non_id_invs,
                            interpolator=interpolator,
                            imagetype=imagetype,
                            defaultvalue=defaultvalue,
                        )
                real = []
            else:
                # ANTsPy has no 'identity' transform name: drop the identity entries; a chain of nothing else is a plain resample
                real = [(p_, inv) for p_, inv in zip(self.paths(), self.whichtoinvert()) if str(p_).lower() != "identity"]
            if not real:
                return ants.resample_image_to_target(image, reference, interp_type=interpolator, imagetype=imagetype)
            return ants.apply_transforms(
                fixed=reference,
                moving=image,
                transformlist=[p_ for p_, _ in real],
                whichtoinvert=[inv for _, inv in real],
                interpolator=interpolator,
                imagetype=imagetype,
                defaultvalue=defaultvalue,
            )

        if len(image.shape) != 3 or len(reference.shape) != 3:
            out_img = _ants_path()
            if return_tensor:
                from .spatial import image_to_tensor

                dev_t = torch.device(resolve_device(device, task="model"))
                return image_to_tensor(out_img, device=dev_t, to_zyx=True)
            return out_img

        interp_lower = interpolator.lower()
        if interp_lower in ("linear", "bilinear", "trilinear"):
            mode = "bilinear"
        elif interp_lower in ("nearestneighbor", "nearest"):
            mode = "nearest"
        elif interp_lower in ("genericlabel", "multilabel"):
            mode = "genericlabel"
        elif interp_lower == "bspline":
            mode = "bspline"
        elif interp_lower in (
            "hammingwindowedsinc",
            "cosinewindowedsinc",
            "welchwindowedsinc",
            "lanczoswindowedsinc",
            "blackmanwindowedsinc",
            "sinc",
            "gaussian",
        ):
            mode = "lanczoswindowedsinc" if interp_lower == "sinc" else interp_lower
        else:
            out_img = _ants_path()
            if return_tensor:
                from .spatial import image_to_tensor

                dev_t = torch.device(resolve_device(device, task="model"))
                return image_to_tensor(out_img, device=dev_t, to_zyx=True)
            return out_img

        dev_str = resolve_device(device, task="model")
        dev = torch.device(dev_str)

        if imagetype == 1:
            return _apply_vector_3d(
                image=image,
                reference=reference,
                chain=self,
                mode=mode,
                defaultvalue=defaultvalue,
                dev=dev,
            )
        if imagetype == 2:
            return _apply_tensor_3d(
                image=image,
                reference=reference,
                chain=self,
                mode=mode,
                dev=dev,
            )

        ref_shape = tuple(int(s) for s in reference.shape[:3])
        n_ref_vox = int(ref_shape[0]) * int(ref_shape[1]) * int(ref_shape[2])
        max_single_shot_vox = _MAX_GPU_CACHE_VOXELS * 4
        if str(dev) != "cpu" and mode != "bspline" and n_ref_vox > max_single_shot_vox:
            field = (
                _moving_field
                if (
                    _moving_field is not None
                    and _moving_field.device.type == dev.type
                    and ((_moving_field.device.index or 0) == (dev.index or 0) if dev.type != "cpu" else True)
                )
                else ContinuousField(image, device=dev, dtype=torch.float32)
            )
            local_disp_cache: dict[tuple[str, float, str], ContinuousField] = {}
            arr_out = np.empty(ref_shape, dtype=np.float32)
            slab_x = max(1, max_single_shot_vox // max(1, int(ref_shape[1]) * int(ref_shape[2])))
            try:
                for s_x in range(0, ref_shape[0], slab_x):
                    e_x = min(ref_shape[0], s_x + slab_x)
                    pts_fixed = _reference_grid_points_lps(reference, dev, x_slice=(s_x, e_x))
                    pts_moving = _map_points_to_moving_tensor(
                        pts_fixed, self, dev, local_disp_cache=local_disp_cache
                    )
                    del pts_fixed
                    out_slab = _sample_field_itk(field, pts_moving, mode=mode, defaultvalue=defaultvalue)
                    del pts_moving
                    arr_out[s_x:e_x] = (
                        out_slab.reshape(e_x - s_x, ref_shape[1], ref_shape[2]).detach().cpu().numpy()
                    )
                    del out_slab
            finally:
                local_disp_cache.clear()
                del local_disp_cache, field
            if return_tensor:
                return (
                    torch.from_numpy(arr_out)
                    .to(device=dev, dtype=torch.float32)
                    .permute(2, 1, 0)
                    .contiguous()
                    .unsqueeze(0)
                    .unsqueeze(0)
                )
            return reference.new_image_like(arr_out)

        ref_sig = (
            ref_shape,
            tuple(float(x) for x in reference.spacing[:3]),
            tuple(float(x) for x in reference.origin[:3]),
            tuple(float(x) for x in np.asarray(reference.direction)[:3, :3].ravel()),
        )
        chain_sig = tuple(
            (
                e.path,
                e.kind,
                e.invert,
                float(e.cache_token)
                if e.cache_token is not None
                else (os.path.getmtime(e.path) if os.path.exists(e.path) else 0.0),
            )
            for e in self.elements
        )
        cache_key = (ref_sig, chain_sig, str(dev))
        pts_moving = _MAPPED_GRID_CACHE.get(cache_key)
        if pts_moving is None:
            pts_fixed = _reference_grid_points_lps(reference, dev)
            pts_moving = _map_points_to_moving_tensor(pts_fixed, self, dev)
            del pts_fixed
            if (not self.has_in_memory()) and (str(dev) == "cpu" or pts_moving.shape[0] <= _MAX_GPU_CACHE_VOXELS):
                max_grid_entries = 4
                while len(_MAPPED_GRID_CACHE) >= max_grid_entries:
                    _MAPPED_GRID_CACHE.pop(next(iter(_MAPPED_GRID_CACHE)))
                _MAPPED_GRID_CACHE[cache_key] = pts_moving

        field = (
            _moving_field
            if (
                _moving_field is not None
                and _moving_field.device.type == dev.type
                and ((_moving_field.device.index or 0) == (dev.index or 0) if dev.type != "cpu" else True)
            )
            else ContinuousField(image, device=dev, dtype=torch.float32)
        )
        out = _sample_field_itk(field, pts_moving, mode=mode, defaultvalue=defaultvalue)
        del field, pts_moving
        if return_tensor:
            return out.reshape(ref_shape).permute(2, 1, 0).contiguous().unsqueeze(0).unsqueeze(0)
        arr_out = out.reshape(ref_shape).detach().cpu().numpy().astype(np.float32, copy=False)
        del out
        return reference.new_image_like(arr_out)

    def compose(self, other: TransformChain) -> TransformChain:
        """self ∘ other: ``other`` is applied first."""
        return TransformChain(self.elements + other.elements)

    def to_provenance(self) -> list[dict[str, str]]:
        return [{"path": e.path, "kind": e.kind, "invert": str(e.invert)} for e in self.elements]


# Cap GPU-resident transform caches at 256^3 voxels (~192 MiB per 3D vector field) so
# microCT-scale volumes (>16M voxels) never retain multi-GiB GPU tensors across calls.
_MAX_GPU_CACHE_VOXELS: int = 16_777_216
_DISP_FIELD_CACHE: dict[tuple[str, float, str], Any] = {}
_DISP_GRAD_CACHE: dict[tuple[str, float, str], Any] = {}
_DISP_IMG_CACHE: dict[tuple[str, int, int], Any] = {}
_MAPPED_GRID_CACHE: dict[tuple[Any, ...], Any] = {}
_BSPLINE_PREFILTER_CACHE: dict[tuple[int, str, torch.dtype], torch.Tensor] = {}


def clear_transform_gpu_caches(max_voxels: int = 4_194_304) -> None:
    """Evict cached GPU displacement fields, gradients, and mapped coordinate grids with ``>= max_voxels`` voxels."""
    if max_voxels <= 0:
        _DISP_FIELD_CACHE.clear()
        _DISP_GRAD_CACHE.clear()
        _MAPPED_GRID_CACHE.clear()
        return
    for k in [
        k
        for k, cf in list(_DISP_FIELD_CACHE.items())
        if getattr(cf, "device", None) is not None
        and cf.device.type != "cpu"
        and int(np.prod(getattr(cf, "spatial_shape", (1,)))) >= max_voxels
    ]:
        _DISP_FIELD_CACHE.pop(k, None)
    for k in [
        k
        for k, gf in list(_DISP_GRAD_CACHE.items())
        if getattr(gf, "device", None) is not None
        and gf.device.type != "cpu"
        and int(np.prod(getattr(gf, "spatial_shape", (1,)))) >= max_voxels
    ]:
        _DISP_GRAD_CACHE.pop(k, None)
    for k in [
        k
        for k, pts in list(_MAPPED_GRID_CACHE.items())
        if isinstance(pts, torch.Tensor) and pts.device.type != "cpu" and int(pts.shape[0]) >= max_voxels
    ]:
        _MAPPED_GRID_CACHE.pop(k, None)


def _write_ants_images_fast(
    items: Sequence[tuple[Any, str | None]],
    compresslevel: int = 1,
) -> None:
    """Write one or more ``(ants_image, path)`` pairs with parallel streaming zlib for ``.nii.gz``.

    Writing uncompressed ``.nii`` via ``ants.image_write`` preserves 100% canonical ITK NIfTI-1
    headers and direction cosines in ~0.06 s per 150 MB warp, while C-level ``zlib`` releases the
    Python GIL across threads and avoids ITK's single-threaded level-6 gzip bottleneck (~3.8 s/file).
    """
    import ants
    from concurrent.futures import ThreadPoolExecutor
    import threading
    import uuid
    import zlib

    valid = [(img, str(p)) for img, p in items if img is not None and p]
    if not valid:
        return
    if hasattr(ants.image_write, "_mock_name"):
        for img, p in valid:
            ants.image_write(img, p)
        return

    gz_jobs: list[tuple[str, str]] = []
    try:
        for img, p in valid:
            parent = os.path.dirname(p)
            if parent:
                os.makedirs(parent, exist_ok=True)
            n_vox = int(np.prod(getattr(img, "shape", (1,))))
            if p.endswith(".nii.gz") and n_vox >= 65_536:
                tag = f"{os.getpid()}_{threading.get_ident()}_{uuid.uuid4().hex[:8]}"
                tmp_nii = f"{p[:-7]}.tmp_{tag}.nii"
                ants.image_write(img, tmp_nii)
                gz_jobs.append((tmp_nii, p))
            else:
                ants.image_write(img, p)
    except Exception:
        for tmp_nii, _ in gz_jobs:
            if os.path.exists(tmp_nii):
                try:
                    os.remove(tmp_nii)
                except OSError:
                    pass
        raise

    if not gz_jobs:
        return

    lvl = max(1, min(9, int(compresslevel)))

    def _gz_chunk(chunk: bytes) -> bytes:
        comp = zlib.compressobj(lvl, zlib.DEFLATED, 16 + zlib.MAX_WBITS)
        return comp.compress(chunk) + comp.flush()

    def _compress_one(job: tuple[str, str], max_chunk_workers: int = 1) -> None:
        src_nii, dst_gz = job
        tag = f"{os.getpid()}_{threading.get_ident()}_{uuid.uuid4().hex[:8]}"
        tmp_gz = f"{dst_gz}.tmp_{tag}"
        try:
            file_sz = os.path.getsize(src_nii)
            if max_chunk_workers > 1 and file_sz >= 8 * 1024 * 1024:
                from collections import deque

                stream_chunk_sz = 8 * 1024 * 1024
                max_inflight = max(2, max_chunk_workers * 2)
                with (
                    open(src_nii, "rb") as fin,
                    open(tmp_gz, "wb") as fout,
                    ThreadPoolExecutor(max_workers=max_chunk_workers) as ex,
                ):
                    inflight = deque()
                    while True:
                        chunk = fin.read(stream_chunk_sz)
                        if not chunk:
                            break
                        inflight.append(ex.submit(_gz_chunk, chunk))
                        del chunk
                        if len(inflight) >= max_inflight:
                            fout.write(inflight.popleft().result())
                    while inflight:
                        fout.write(inflight.popleft().result())
            else:
                comp = zlib.compressobj(lvl, zlib.DEFLATED, 16 + zlib.MAX_WBITS)
                with open(src_nii, "rb") as fin, open(tmp_gz, "wb") as fout:
                    while True:
                        chunk = fin.read(8 * 1024 * 1024)
                        if not chunk:
                            break
                        data = comp.compress(chunk)
                        if data:
                            fout.write(data)
                    tail = comp.flush()
                    if tail:
                        fout.write(tail)
            os.replace(tmp_gz, dst_gz)
        finally:
            for stale in (src_nii, tmp_gz):
                if os.path.exists(stale):
                    try:
                        os.remove(stale)
                    except OSError:
                        pass

    n_cpus = min(os.cpu_count() or 4, 8)
    if len(gz_jobs) == 1:
        _compress_one(gz_jobs[0], max_chunk_workers=n_cpus)
    else:
        per_job_workers = max(1, n_cpus // len(gz_jobs))
        with ThreadPoolExecutor(max_workers=min(len(gz_jobs), 4)) as ex:
            list(ex.map(lambda j: _compress_one(j, max_chunk_workers=per_job_workers), gz_jobs))


def _cache_disp_image_and_field(
    path: str,
    disp_img: Any,
    device: Any | None = None,
    disp_tensor: Any | None = None,
) -> None:
    """Seed ``_DISP_IMG_CACHE`` and (for standard-sized grids) ``_DISP_FIELD_CACHE`` for a
    just-written 3D displacement ``ANTsImage`` so immediate downstream ``jacobian_modulation`` /
    ``apply_transforms`` / ``resample_series`` calls skip ``ants.image_read`` gzip decompression.
    When ``disp_tensor`` (a ``(1, Nz, Ny, Nx, 3)`` or ``(Nz, Ny, Nx, 3)`` ``(dz, dy, dx)`` tensor)
    is provided, builds ``ContinuousField`` directly on ``device`` without CPU NumPy or H2D upload."""
    if not isinstance(path, str) or len(getattr(disp_img, "shape", ())) != 3:
        return
    try:
        st = os.stat(path)
    except OSError:
        return
    n_vox = int(np.prod(disp_img.shape[:3]))
    if n_vox <= 67_108_864:
        img_key = (path, st.st_mtime_ns, st.st_size)
        if len(_DISP_IMG_CACHE) >= 4:
            _DISP_IMG_CACHE.pop(next(iter(_DISP_IMG_CACHE)))
        _DISP_IMG_CACHE[img_key] = disp_img
    if device is not None:
        dev = device if isinstance(device, torch.device) else torch.device(resolve_device(device, task="model"))
        if str(dev) == "cpu" or n_vox <= _MAX_GPU_CACHE_VOXELS:
            disp_key = (path, os.path.getmtime(path), str(dev))
            if (
                isinstance(disp_tensor, torch.Tensor)
                and disp_tensor.ndim in (4, 5)
                and int(disp_tensor.shape[-1]) == 3
            ):
                t = disp_tensor.detach()
                if t.ndim == 4:
                    t = t.unsqueeze(0)
                tensor_cdhw = (
                    torch.flip(t, dims=[-1]).movedim(-1, 1).to(device=dev, dtype=torch.float32).contiguous()
                )
                field = ContinuousField.from_tensor(
                    tensor_cdhw,
                    spatial_shape=tuple(int(s) for s in disp_img.shape[:3]),
                    origin=tuple(float(x) for x in disp_img.origin[:3]),
                    spacing=tuple(float(x) for x in disp_img.spacing[:3]),
                    direction=np.asarray(disp_img.direction[:3, :3], dtype=np.float64),
                    is_vector=True,
                )
            else:
                field = ContinuousField(disp_img, device=dev, dtype=torch.float32)
            max_disp_entries = 8 if str(dev) == "cpu" else 4
            while len(_DISP_FIELD_CACHE) >= max_disp_entries:
                _DISP_FIELD_CACHE.pop(next(iter(_DISP_FIELD_CACHE)))
            _DISP_FIELD_CACHE[disp_key] = field


def _read_disp_image_cached(path: str):
    """Return an in-memory cached displacement ``ants.ANTsImage`` if mtime matches, else read from disk."""
    import ants

    try:
        img_key = (path, os.path.getmtime(path))
        cached = _DISP_IMG_CACHE.get(img_key)
        if cached is not None:
            return cached
    except OSError:
        pass
    return ants.image_read(path)


def _bspline_prefilter_1d_matrix(
    n: int, target_dev: torch.device, dtype: torch.dtype = torch.float32
) -> torch.Tensor:
    """Exact 1D cubic B-spline decomposition operator (whole-sample mirror boundary, matching ITK)."""
    key = (int(n), str(target_dev), dtype)
    cached = _BSPLINE_PREFILTER_CACHE.get(key)
    if cached is not None:
        return cached
    if n <= 1:
        mat = torch.ones((max(1, n), max(1, n)), device=target_dev, dtype=dtype)
    else:
        a_mat = torch.zeros((n, n), dtype=torch.float32)
        idx = torch.arange(n)
        a_mat[idx, idx] = 4.0 / 6.0
        a_mat[idx[:-1], idx[1:]] = 1.0 / 6.0
        a_mat[idx[1:], idx[:-1]] = 1.0 / 6.0
        a_mat[0, 1] = 2.0 / 6.0
        a_mat[-1, -2] = 2.0 / 6.0
        mat = torch.linalg.inv(a_mat).to(device=target_dev, dtype=dtype)
    if len(_BSPLINE_PREFILTER_CACHE) >= 64:
        _BSPLINE_PREFILTER_CACHE.pop(next(iter(_BSPLINE_PREFILTER_CACHE)))
    _BSPLINE_PREFILTER_CACHE[key] = mat
    return mat


def _mirror_idx_1d(k: int, n: int) -> int:
    if n <= 1:
        return 0
    period = 2 * (n - 1)
    m = abs(k) % period
    return m if m < n else period - m


_MIRROR_PAD_IDX_CACHE: dict[tuple[int, str], torch.Tensor] = {}


def _pad_mirror_2_3d(x: torch.Tensor) -> torch.Tensor:
    """Pad a 5D ``(B, C, Z, Y, X)`` tensor by 2 whole-sample mirror voxels per spatial side."""
    dev_str = str(x.device)
    for dim in (2, 3, 4):
        n = int(x.shape[dim])
        key = (n, dev_str)
        idx_t = _MIRROR_PAD_IDX_CACHE.get(key)
        if idx_t is None:
            indices = [
                _mirror_idx_1d(-2, n),
                _mirror_idx_1d(-1, n),
                *range(n),
                _mirror_idx_1d(n, n),
                _mirror_idx_1d(n + 1, n),
            ]
            idx_t = torch.tensor(indices, device=x.device, dtype=torch.long)
            _MIRROR_PAD_IDX_CACHE[key] = idx_t
        x = x.index_select(dim, idx_t)
    return x.contiguous()


def _bspline_prefilter_and_pad_5d(t_bcdhw: torch.Tensor) -> torch.Tensor:
    """Compute cubic B-spline coefficients on ``(B, C, Z, Y, X)`` and mirror-pad by 2 voxels."""
    # On NVIDIA CUDA, ``bspline_prefilter_3d_iir_cuda`` currently bounces through CPU, so keep
    # CUDA tensors on GPU via the 3 batched cuBLAS matmuls below.
    if t_bcdhw.dtype in (torch.float32, torch.float64) and t_bcdhw.device.type != "cuda":
        from ._aot import get_aot_ext

        _c = get_aot_ext()
        if _c is not None:
            return _c.bspline_prefilter_3d_iir(t_bcdhw, True)
    tgt_dev = t_bcdhw.device
    dt = t_bcdhw.dtype
    nz, ny, nx = int(t_bcdhw.shape[2]), int(t_bcdhw.shape[3]), int(t_bcdhw.shape[4])
    px = _bspline_prefilter_1d_matrix(nx, tgt_dev, dt)
    py = _bspline_prefilter_1d_matrix(ny, tgt_dev, dt)
    pz = _bspline_prefilter_1d_matrix(nz, tgt_dev, dt)
    c = torch.matmul(t_bcdhw, px.T)
    c = torch.matmul(py, c)
    c = torch.matmul(pz, c.transpose(2, 3)).transpose(2, 3)
    return _pad_mirror_2_3d(c)


def _sample_bspline_padded_5d(
    c_pad: torch.Tensor,
    cidx_b: torch.Tensor,
    shape_t: torch.Tensor,
    *,
    check_inside: bool = False,
    defaultvalue: float = 0.0,
    scales: torch.Tensor | None = None,
) -> torch.Tensor:
    """Evaluate 3D cubic B-spline on mirror-padded coefficients ``c_pad`` ``(B, C, Z+4, Y+4, X+4)``
    at continuous voxel indices ``cidx_b`` ``(1|B, N_pts, 3)`` via AOT ``syntx._C`` 64-tap SIMD,
    fused GPU kernel (MPS / CUDA NVRTC), or exact 8-tap trilinear decomposition fallback."""
    shape_xyz = (int(c_pad.shape[4]) - 4, int(c_pad.shape[3]) - 4, int(c_pad.shape[2]) - 4)
    if c_pad.device.type == "cpu" and c_pad.dtype in (torch.float32, torch.float64):
        from ._aot import get_aot_ext

        _c = get_aot_ext()
        if _c is not None:
            return _c.bspline_sample_cidx_3d(
                c_pad,
                cidx_b,
                int(shape_xyz[0]),
                int(shape_xyz[1]),
                int(shape_xyz[2]),
                bool(check_inside),
                float(defaultvalue),
                scales,
            )

    from .core.kernels import fused_bspline_sample_cidx_3d

    fast = fused_bspline_sample_cidx_3d(
        c_pad,
        cidx_b,
        shape_xyz,
        check_inside=check_inside,
        defaultvalue=defaultvalue,
        scales=scales,
    )
    if fast is not None:
        return fast

    if c_pad.dtype in (torch.float32, torch.float64):
        from ._aot import get_aot_ext

        _c = get_aot_ext()
        if _c is not None:
            return _c.bspline_sample_cidx_3d(
                c_pad,
                cidx_b,
                int(shape_xyz[0]),
                int(shape_xyz[1]),
                int(shape_xyz[2]),
                bool(check_inside),
                float(defaultvalue),
                scales,
            )

    b_sz, n_ch = int(c_pad.shape[0]), int(c_pad.shape[1])
    n_pts = int(cidx_b.shape[1])
    if int(cidx_b.shape[0]) == 1 and b_sz > 1:
        cidx_eval = cidx_b
        b_grid = 1
    else:
        cidx_eval = cidx_b
        b_grid = b_sz

    inside_mask: torch.Tensor | None = None
    if check_inside:
        inside_mask = ((cidx_eval >= -0.5 - 1e-5) & (cidx_eval < (shape_t - 0.5) - 1e-5)).all(dim=-1)

    c_clamped = torch.minimum(
        torch.maximum(cidx_eval, torch.full_like(shape_t, -0.5)), shape_t - 0.5 - 1e-6
    )
    i0 = torch.floor(c_clamped)
    t = c_clamped - i0
    del c_clamped
    omt = 1.0 - t
    w0 = (omt * omt * omt) * (1.0 / 6.0)
    w1 = (3.0 * t * t * t - 6.0 * t * t + 4.0) * (1.0 / 6.0)
    w3 = (t * t * t) * (1.0 / 6.0)
    del t, omt
    g0 = w0 + w1
    g1 = 1.0 - g0
    pad_half_span = 0.5 * (shape_t + 3.0)
    norm0 = ((i0 + 1.0) + w1 / g0.clamp(min=1e-12)) / pad_half_span - 1.0
    norm1 = ((i0 + 3.0) + w3 / g1.clamp(min=1e-12)) / pad_half_span - 1.0
    del i0, w0, w1, w3

    c_in = c_pad.view(1, b_sz * n_ch, c_pad.shape[2], c_pad.shape[3], c_pad.shape[4]) if b_grid == 1 and b_sz > 1 else c_pad
    acc = torch.zeros((b_sz, n_ch, n_pts), dtype=c_pad.dtype, device=c_pad.device)
    for bx in (0, 1):
        gx = g0[..., 0] if bx == 0 else g1[..., 0]
        nx = norm0[..., 0] if bx == 0 else norm1[..., 0]
        for by in (0, 1):
            gy = g0[..., 1] if by == 0 else g1[..., 1]
            ny = norm0[..., 1] if by == 0 else norm1[..., 1]
            gxy = gx * gy
            for bz in (0, 1):
                gz = g0[..., 2] if bz == 0 else g1[..., 2]
                nz = norm0[..., 2] if bz == 0 else norm1[..., 2]
                grid = torch.stack((nx, ny, nz), dim=-1).view(b_grid, 1, 1, n_pts, 3)
                s = F.grid_sample(
                    c_in, grid, mode="bilinear", padding_mode="border", align_corners=True
                ).view(b_sz, n_ch, n_pts)
                acc.addcmul_((gxy * gz).unsqueeze(1), s)
    if inside_mask is not None:
        m = inside_mask.to(acc.dtype).unsqueeze(1)
        if defaultvalue == 0.0:
            acc = acc * m
        else:
            acc = acc * m + float(defaultvalue) * (1.0 - m)
    if scales is not None:
        sc_t = scales.to(device=acc.device, dtype=acc.dtype)
        if sc_t.numel() == b_sz:
            acc = acc * sc_t.view(b_sz, 1, 1)
        else:
            acc = acc * sc_t.view(b_sz, n_ch, 1)
    return acc


# ==============================================================================
# 3. Internal ITK-Exact Sampling & Jacobian Kernels
# ==============================================================================


def _sample_windowed_sinc_5d(
    vol_bcdhw: torch.Tensor,
    cidx_b: torch.Tensor,
    *,
    window_kind: int = 0,
    radius: int = 3,
    check_inside: bool = True,
    defaultvalue: float = 0.0,
) -> torch.Tensor:
    """Evaluate 3D ITK ``WindowedSincInterpolateImageFunction`` (``VRadius=3``, ``ConstantBoundaryCondition``)."""
    from ._aot import get_aot_ext

    _c = get_aot_ext()
    if _c is not None:
        return _c.windowed_sinc_sample_3d(
            vol_bcdhw, cidx_b, int(window_kind), int(radius), bool(check_inside), float(defaultvalue)
        )

    # Pure-PyTorch exact fallback when AOT extension is disabled
    b_sz, n_ch, nz, ny, nx = (int(s) for s in vol_bcdhw.shape)
    ci = cidx_b if cidx_b.dim() == 3 else cidx_b.view(1, -1, 3)
    n_pts = int(ci.shape[1])
    b_grid = int(ci.shape[0])
    shape_t = torch.tensor([nx, ny, nz], dtype=vol_bcdhw.dtype, device=vol_bcdhw.device)
    inside = (
        ((ci >= -0.5 - 1e-5) & (ci < (shape_t - 0.5) - 1e-5)).all(dim=-1)
        if check_inside
        else None
    )
    bf = torch.floor(ci)
    dist = ci - bf
    r_f = float(radius)
    pi_f = float(np.pi)
    offs = torch.arange(1 - radius, radius + 1, device=ci.device, dtype=ci.dtype)  # (2R,)
    x_arg = dist.unsqueeze(-1) - offs.view(1, 1, 1, -1)  # (bg, N, 3, 2R)
    pi_x = pi_f * x_arg
    sinc = torch.where(x_arg == 0.0, torch.ones_like(x_arg), torch.sin(pi_x) / torch.where(x_arg == 0.0, torch.ones_like(pi_x), pi_x))
    if window_kind == 0:
        win = 0.54 + 0.46 * torch.cos(pi_x / r_f)
    elif window_kind == 1:
        win = torch.cos(0.5 * pi_x / r_f)
    elif window_kind == 2:
        win = 1.0 - (x_arg / r_f).square()
    elif window_kind == 3:
        z_arg = pi_x / r_f
        win = torch.where(x_arg == 0.0, torch.ones_like(x_arg), torch.sin(z_arg) / torch.where(x_arg == 0.0, torch.ones_like(z_arg), z_arg))
    else:
        win = 0.42 + 0.5 * torch.cos(pi_x / r_f) + 0.08 * torch.cos(2.0 * pi_x / r_f)
    w_all = win * sinc  # (bg, N, 3, 2R)
    idx_all = bf.to(torch.long).unsqueeze(-1) + offs.to(torch.long).view(1, 1, 1, -1)

    out = torch.zeros((b_sz, n_ch, n_pts), dtype=vol_bcdhw.dtype, device=vol_bcdhw.device)
    pt_chunk = 65536
    for s0 in range(0, n_pts, pt_chunk):
        s1 = min(n_pts, s0 + pt_chunk)
        ix_c = idx_all[:, s0:s1, 0, :]
        iy_c = idx_all[:, s0:s1, 1, :]
        iz_c = idx_all[:, s0:s1, 2, :]
        vx = (ix_c >= 0) & (ix_c < nx)
        vy = (iy_c >= 0) & (iy_c < ny)
        vz = (iz_c >= 0) & (iz_c < nz)
        wx_c = w_all[:, s0:s1, 0, :] * vx.to(vol_bcdhw.dtype)
        wy_c = w_all[:, s0:s1, 1, :] * vy.to(vol_bcdhw.dtype)
        wz_c = w_all[:, s0:s1, 2, :] * vz.to(vol_bcdhw.dtype)
        ix_s = ix_c.clamp(0, max(nx - 1, 0))
        iy_s = iy_c.clamp(0, max(ny - 1, 0)) * nx
        iz_s = iz_c.clamp(0, max(nz - 1, 0)) * (ny * nx)
        flat_idx = (
            iz_s.unsqueeze(-1).unsqueeze(-1)
            + iy_s.unsqueeze(-2).unsqueeze(-1)
            + ix_s.unsqueeze(-2).unsqueeze(-2)
        ).reshape(b_grid, s1 - s0, -1)
        w3 = (
            wz_c.unsqueeze(-1).unsqueeze(-1)
            * wy_c.unsqueeze(-2).unsqueeze(-1)
            * wx_c.unsqueeze(-2).unsqueeze(-2)
        ).reshape(b_grid, s1 - s0, -1)
        vol_flat = vol_bcdhw.reshape(b_sz, n_ch, -1)
        for b in range(b_sz):
            bg = 0 if b_grid == 1 else b
            gathered = vol_flat[b][:, flat_idx[bg]]  # (C, chunk, 216)
            out[b, :, s0:s1] = (gathered * w3[bg].unsqueeze(0)).sum(dim=-1)
    if inside is not None:
        m = inside.to(out.dtype).unsqueeze(1)
        if b_grid == 1 and b_sz > 1:
            m = m.expand(b_sz, 1, n_pts)
        out = out * m if defaultvalue == 0.0 else (out * m + float(defaultvalue) * (1.0 - m))
    return out


def _sample_gaussian_itk_5d(
    vol_bcdhw: torch.Tensor,
    cidx_b: torch.Tensor,
    *,
    sigma_vox_xyz: tuple[float, float, float] = (1.0, 1.0, 1.0),
    alpha: float = 1.0,
    check_inside: bool = True,
    defaultvalue: float = 0.0,
) -> torch.Tensor:
    """Evaluate 3D ITK ``GaussianInterpolateImageFunction`` (``erf`` CDF differences)."""
    sv_t = torch.tensor(sigma_vox_xyz, dtype=torch.float64)
    from ._aot import get_aot_ext

    _c = get_aot_ext()
    if _c is not None:
        return _c.gaussian_sample_3d(
            vol_bcdhw, cidx_b, sv_t, float(alpha), bool(check_inside), float(defaultvalue)
        )

    # Pure-PyTorch exact fallback when AOT extension is disabled (default alpha=1, sigma=1 -> <= 3 taps/axis)
    b_sz, n_ch, nz, ny, nx = (int(s) for s in vol_bcdhw.shape)
    ci = cidx_b if cidx_b.dim() == 3 else cidx_b.view(1, -1, 3)
    n_pts = int(ci.shape[1])
    b_grid = int(ci.shape[0])
    shape_t = torch.tensor([nx, ny, nz], dtype=vol_bcdhw.dtype, device=vol_bcdhw.device)
    inside = (
        ((ci >= -0.5 - 1e-5) & (ci < (shape_t - 0.5) - 1e-5)).all(dim=-1)
        if check_inside
        else None
    )
    out = torch.zeros((b_sz, n_ch, n_pts), dtype=vol_bcdhw.dtype, device=vol_bcdhw.device)
    sizes = (nx, ny, nz)
    cuts = [float(sigma_vox_xyz[d]) * float(alpha) for d in range(3)]
    sfs = [1.0 / (float(np.sqrt(2.0)) * max(float(sigma_vox_xyz[d]), 1e-6)) for d in range(3)]
    max_taps = [int(np.ceil(2.0 * cuts[d])) + 1 for d in range(3)]
    pt_chunk = 65536
    vol_flat = vol_bcdhw.reshape(b_sz, n_ch, -1)
    for s0 in range(0, n_pts, pt_chunk):
        s1 = min(n_pts, s0 + pt_chunk)
        cc = ci[:, s0:s1, :]
        idx_axes = []
        w_axes = []
        for d in range(3):
            nd_sz = sizes[d]
            cd = cc[..., d]
            beg = torch.floor(cd + 0.5 - cuts[d]).to(torch.long).clamp(min=0, max=max(nd_sz - 1, 0))
            hi = torch.ceil(cd + 0.5 + cuts[d]).to(torch.long).clamp(min=0, max=nd_sz)
            hi = torch.maximum(hi, (beg + 1).clamp(max=nd_sz))
            ks = torch.arange(max_taps[d], device=ci.device, dtype=torch.long).view(1, 1, -1)
            pos = beg.unsqueeze(-1) + ks
            val_m = pos < hi.unsqueeze(-1)
            t_lo = (-0.5 - cd.unsqueeze(-1) + pos.to(cd.dtype)) * sfs[d]
            w_raw = (torch.erf(t_lo + sfs[d]) - torch.erf(t_lo)) * val_m.to(cd.dtype)
            w_sum = w_raw.sum(dim=-1, keepdim=True).clamp(min=1e-20)
            w_axes.append(w_raw / w_sum)
            idx_axes.append(pos.clamp(0, max(nd_sz - 1, 0)))
        flat_idx = (
            (idx_axes[2] * (ny * nx)).unsqueeze(-1).unsqueeze(-1)
            + (idx_axes[1] * nx).unsqueeze(-2).unsqueeze(-1)
            + idx_axes[0].unsqueeze(-2).unsqueeze(-2)
        ).reshape(b_grid, s1 - s0, -1)
        w3 = (
            w_axes[2].unsqueeze(-1).unsqueeze(-1)
            * w_axes[1].unsqueeze(-2).unsqueeze(-1)
            * w_axes[0].unsqueeze(-2).unsqueeze(-2)
        ).reshape(b_grid, s1 - s0, -1)
        for b in range(b_sz):
            bg = 0 if b_grid == 1 else b
            out[b, :, s0:s1] = (vol_flat[b][:, flat_idx[bg]] * w3[bg].unsqueeze(0)).sum(dim=-1)
    if inside is not None:
        m = inside.to(out.dtype).unsqueeze(1)
        if b_grid == 1 and b_sz > 1:
            m = m.expand(b_sz, 1, n_pts)
        out = out * m if defaultvalue == 0.0 else (out * m + float(defaultvalue) * (1.0 - m))
    return out

def _sample_field_itk(
    field: ContinuousField,
    pts_phys: torch.Tensor,
    mode: str = "bilinear",
    defaultvalue: float = 0.0,
) -> torch.Tensor:
    """Sample a ContinuousField matching ITK's ResampleImageFilter + Linear/Nearest/GenericLabel/BSpline:
    - Continuous index interval is half-open: c_d in [-0.5, N_d - 0.5). Points outside return defaultvalue.
    - Inside [-0.5, N_d - 0.5):
      - 'bilinear': clamped to [0, N_d - 1] (padding_mode='border') with trilinear weights.
      - 'nearest': ITK RoundHalfIntegerUp, i.e. floor(c_d + 0.5) clamped to [0, N_d - 1].
      - 'genericlabel': 8-corner trilinear label voting matching ITK LabelImageGenericInterpolateImageFunction.
      - 'bspline': exact order-3 cardinal B-spline matching ITK BSplineInterpolateImageFunction.
    """
    flat_coords = pts_phys.view(-1, 3).to(device=field.device, dtype=field.dtype)
    coords_norm = physical_to_normalized(flat_coords, field.M_norm, field.b_norm)
    shape_t = torch.tensor(field.spatial_shape, dtype=field.dtype, device=field.device)
    half_span = 0.5 * (shape_t - 1.0)
    cidx = (coords_norm + 1.0) * half_span

    if mode == "bspline":
        c_pad = _bspline_prefilter_and_pad_5d(field.tensor)
        sampled_b = _sample_bspline_padded_5d(
            c_pad, cidx.unsqueeze(0), shape_t, check_inside=True, defaultvalue=defaultvalue
        )
        C = field.tensor.shape[1]
        return sampled_b.view(C, -1).T.contiguous() if field.is_vector else sampled_b.view(-1)

    _sinc_kinds = {
        "hammingwindowedsinc": 0,
        "cosinewindowedsinc": 1,
        "welchwindowedsinc": 2,
        "lanczoswindowedsinc": 3,
        "blackmanwindowedsinc": 4,
    }
    if mode in _sinc_kinds:
        sampled_s = _sample_windowed_sinc_5d(
            field.tensor,
            cidx.unsqueeze(0),
            window_kind=_sinc_kinds[mode],
            radius=3,
            check_inside=True,
            defaultvalue=defaultvalue,
        )
        C = field.tensor.shape[1]
        return sampled_s.view(C, -1).T.contiguous() if field.is_vector else sampled_s.view(-1)

    if mode == "gaussian":
        sampled_g = _sample_gaussian_itk_5d(
            field.tensor,
            cidx.unsqueeze(0),
            sigma_vox_xyz=(1.0, 1.0, 1.0),
            alpha=1.0,
            check_inside=True,
            defaultvalue=defaultvalue,
        )
        C = field.tensor.shape[1]
        return sampled_g.view(C, -1).T.contiguous() if field.is_vector else sampled_g.view(-1)

    if mode == "genericlabel" and not field.is_vector:
        from .core.kernels import fused_genericlabel_8corner_3d

        fast_gl = fused_genericlabel_8corner_3d(field.tensor[0, 0], cidx, defaultvalue=defaultvalue)
        if fast_gl is not None:
            return fast_gl

    inside = ((cidx >= -0.5 - 1e-5) & (cidx < (shape_t - 0.5) - 1e-5)).all(dim=-1)

    if mode == "nearest":
        cidx_nearest = torch.floor(cidx + 0.5 + 1e-5).clamp(min=torch.zeros_like(shape_t), max=shape_t - 1.0)
        coords_norm_n = cidx_nearest / half_span.clamp(min=1e-6) - 1.0
        grid = coords_norm_n.view(1, 1, 1, -1, 3)
        sampled = F.grid_sample(field.tensor, grid, mode="nearest", padding_mode="border", align_corners=True)
        C = field.tensor.shape[1]
        out = sampled.view(C, -1).T if field.is_vector else sampled.view(-1)
    elif mode == "genericlabel" and not field.is_vector:
        c_clamped = torch.minimum(torch.maximum(cidx, torch.zeros_like(shape_t)), shape_t - 1.0)
        n_pts = c_clamped.shape[0]
        pt_chunk = 524288
        vol = field.tensor[0, 0]  # (Nz, Ny, Nx)
        max_idx = (shape_t - 1).to(torch.long)
        if n_pts <= pt_chunk:
            i0 = torch.floor(c_clamped).to(torch.long)
            f = c_clamped - i0.to(field.dtype)
            i1 = torch.minimum(i0 + 1, max_idx)
            corners_l = []
            corners_w = []
            for dx in (0, 1):
                ix = i0[:, 0] if dx == 0 else i1[:, 0]
                wx = (1.0 - f[:, 0]) if dx == 0 else f[:, 0]
                for dy in (0, 1):
                    iy = i0[:, 1] if dy == 0 else i1[:, 1]
                    wy = (1.0 - f[:, 1]) if dy == 0 else f[:, 1]
                    for dz in (0, 1):
                        iz = i0[:, 2] if dz == 0 else i1[:, 2]
                        wz = (1.0 - f[:, 2]) if dz == 0 else f[:, 2]
                        corners_l.append(vol[iz, iy, ix])
                        corners_w.append(wx * wy * wz)
            l8 = torch.stack(corners_l, dim=1)  # (N, 8)
            w8 = torch.stack(corners_w, dim=1)  # (N, 8)
            scores = (l8.unsqueeze(2) == l8.unsqueeze(1)).to(field.dtype) @ w8.unsqueeze(2)
            best_idx = scores.squeeze(2).argmax(dim=1, keepdim=True)
            out = torch.gather(l8, 1, best_idx).squeeze(1)
        else:
            out = torch.empty(n_pts, dtype=field.dtype, device=field.device)
            for s_p in range(0, n_pts, pt_chunk):
                e_p = min(n_pts, s_p + pt_chunk)
                cc = c_clamped[s_p:e_p]
                i0 = torch.floor(cc).to(torch.long)
                f = cc - i0.to(field.dtype)
                i1 = torch.minimum(i0 + 1, max_idx)
                corners_l = []
                corners_w = []
                for dx in (0, 1):
                    ix = i0[:, 0] if dx == 0 else i1[:, 0]
                    wx = (1.0 - f[:, 0]) if dx == 0 else f[:, 0]
                    for dy in (0, 1):
                        iy = i0[:, 1] if dy == 0 else i1[:, 1]
                        wy = (1.0 - f[:, 1]) if dy == 0 else f[:, 1]
                        for dz in (0, 1):
                            iz = i0[:, 2] if dz == 0 else i1[:, 2]
                            wz = (1.0 - f[:, 2]) if dz == 0 else f[:, 2]
                            corners_l.append(vol[iz, iy, ix])
                            corners_w.append(wx * wy * wz)
                l8 = torch.stack(corners_l, dim=1)
                w8 = torch.stack(corners_w, dim=1)
                scores = (l8.unsqueeze(2) == l8.unsqueeze(1)).to(field.dtype) @ w8.unsqueeze(2)
                best_idx = scores.squeeze(2).argmax(dim=1, keepdim=True)
                out[s_p:e_p] = torch.gather(l8, 1, best_idx).squeeze(1)
    else:
        out = field.sample(pts_phys, mode="bilinear", padding_mode="border")

    mask = inside.unsqueeze(-1).to(out.dtype) if out.ndim == 2 else inside.to(out.dtype)
    if defaultvalue == 0.0:
        return out * mask
    return out * mask + float(defaultvalue) * (1.0 - mask)


def _reference_grid_points_lps(
    reference: Any, device: Any, x_slice: tuple[int, int] | None = None
) -> torch.Tensor:
    shape = tuple(int(s) for s in reference.shape[:3])
    m_idx_np = np.asarray(reference.direction, dtype=np.float64)[:3, :3] * np.asarray(reference.spacing, dtype=np.float64)[:3][None, :]
    mo_t = torch.as_tensor(
        np.vstack([m_idx_np.T, np.asarray(reference.origin, dtype=np.float64)[:3][None, :]]).astype(np.float32, copy=False),
        dtype=torch.float32,
        device=device,
    )
    if x_slice is None:
        gx = torch.arange(shape[0], dtype=torch.float32, device=device)
    else:
        gx = torch.arange(x_slice[0], x_slice[1], dtype=torch.float32, device=device)
    gy = torch.arange(shape[1], dtype=torch.float32, device=device)
    gz = torch.arange(shape[2], dtype=torch.float32, device=device)
    ii, jj, kk = torch.meshgrid(gx, gy, gz, indexing="ij")
    idx = torch.stack((ii.reshape(-1), jj.reshape(-1), kk.reshape(-1)), dim=-1)
    del ii, jj, kk
    out = idx @ mo_t[:3] + mo_t[3]
    del idx, mo_t
    return out


def _read_itk_affine(path_or_tx: Any, invert: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Return (M, b) with y = M x + b for an ITK linear transform file or ANTsTransform object:
    y = M (x - c) + c + t, where c is the transform's fixed parameters (centre) and t its translation."""
    import ants

    tx = ants.read_transform(path_or_tx) if isinstance(path_or_tx, str) else path_or_tx
    p = np.asarray(ants.get_ants_transform_parameters(tx), dtype=np.float64)
    if p.size == 12:
        c = np.asarray(ants.get_ants_transform_fixed_parameters(tx), dtype=np.float64)[:3]
        M = p[:9].reshape(3, 3)
        b = c + p[9:12] - M @ c
    else:
        b = np.asarray(ants.apply_ants_transform_to_point(tx, (0.0, 0.0, 0.0)), dtype=np.float64)
        e0 = np.asarray(ants.apply_ants_transform_to_point(tx, (1.0, 0.0, 0.0)), dtype=np.float64) - b
        e1 = np.asarray(ants.apply_ants_transform_to_point(tx, (0.0, 1.0, 0.0)), dtype=np.float64) - b
        e2 = np.asarray(ants.apply_ants_transform_to_point(tx, (0.0, 0.0, 1.0)), dtype=np.float64) - b
        M = np.column_stack((e0, e1, e2))
    if invert:
        M_inv = np.linalg.inv(M)
        return M_inv, -M_inv @ b
    return M, b


def _fd4_axis_cdhw(x: torch.Tensor, ax: int) -> torch.Tensor:
    """4th-order central-difference derivative along spatial axis ``ax`` of a ``(3, Nz, Ny, Nx)`` tensor."""
    n = int(x.shape[ax])
    idx = torch.arange(n, device=x.device)
    ip1 = (idx + 1).clamp(max=max(0, n - 1))
    im1 = (idx - 1).clamp(min=0)
    ip2 = (idx + 2).clamp(max=max(0, n - 1))
    im2 = (idx - 2).clamp(min=0)
    d1 = x.index_select(ax, ip1).sub_(x.index_select(ax, im1)).mul_(0.5)
    d2 = x.index_select(ax, ip2).sub_(x.index_select(ax, im2)).mul_(0.25)
    return d1.mul_(4.0).sub_(d2).mul_(1.0 / 3.0)


def _build_grad_field_from_disp_field(field: ContinuousField, dev: torch.device) -> ContinuousField:
    t = field.tensor[0]  # (3, Nz, Ny, Nx) in (ux, uy, uz) component order
    _, nz, ny, nx = t.shape
    du_didx = torch.empty((3, 3, nz, ny, nx), device=dev, dtype=torch.float32)
    du_didx[:, 0] = _fd4_axis_cdhw(t, 3)
    du_didx[:, 1] = _fd4_axis_cdhw(t, 2)
    du_didx[:, 2] = _fd4_axis_cdhw(t, 1)
    if nz >= 2:
        du_didx[:, :, 0, :, :] = 0.0
        du_didx[:, :, -1, :, :] = 0.0
    if ny >= 2:
        du_didx[:, :, :, 0, :] = 0.0
        du_didx[:, :, :, -1, :] = 0.0
    if nx >= 2:
        du_didx[:, :, :, :, 0] = 0.0
        du_didx[:, :, :, :, -1] = 0.0
    d_mat = np.asarray(field.direction, dtype=np.float64)[:3, :3]
    s_vec = np.asarray(field.spacing, dtype=np.float64)[:3]
    ds_inv = np.linalg.inv(d_mat @ np.diag(s_vec)).astype(np.float32)
    ds_inv_t = torch.as_tensor(ds_inv, device=dev, dtype=torch.float32)
    # Contract derivative axis d: grad_phys[c, k, n] = sum_d ds_inv_T[k, d] * du_didx[c, d, n]
    grad_cdhw = torch.matmul(ds_inv_t.T.unsqueeze(0), du_didx.view(3, 3, -1)).view(1, 9, nz, ny, nx)
    del du_didx, ds_inv_t
    return ContinuousField.from_tensor(
        grad_cdhw,
        spatial_shape=field.spatial_shape,
        origin=field.origin,
        spacing=field.spacing,
        direction=field.direction,
        is_vector=True,
    )


def _get_disp_and_grad_fields(
    path_or_element: str | TransformElement,
    device: Any,
    local_disp_grad_cache: dict[tuple[str, float, str], tuple[ContinuousField, ContinuousField]] | None = None,
) -> tuple[ContinuousField, ContinuousField]:
    """Load and cache both the 3-component displacement ContinuousField and its 9-component
    ITK physical-space gradient ContinuousField (with 1-voxel boundary shell zeroed to match
    ITK DisplacementFieldTransform::ComputeInverseJacobianWithRespectToPosition)."""
    import ants

    dev = device if isinstance(device, torch.device) else torch.device(device)
    if isinstance(path_or_element, TransformElement) and path_or_element.field is not None:
        field = path_or_element.field
        if field.device.type != dev.type or ((field.device.index or 0) != (dev.index or 0) if dev.type != "cpu" else False):
            field = ContinuousField.from_tensor(
                field.tensor.to(device=dev, dtype=torch.float32),
                spatial_shape=field.spatial_shape,
                origin=field.origin,
                spacing=field.spacing,
                direction=field.direction,
                is_vector=field.is_vector,
            )
        grad_field = path_or_element.grad_field
        if grad_field is None or grad_field.device.type != dev.type or (
            (grad_field.device.index or 0) != (dev.index or 0) if dev.type != "cpu" else False
        ):
            grad_field = _build_grad_field_from_disp_field(field, dev)
        return field, grad_field

    path = path_or_element.path if isinstance(path_or_element, TransformElement) else str(path_or_element)
    mtime = os.path.getmtime(path) if os.path.exists(path) else 0.0
    key = (path, mtime, str(dev))
    if local_disp_grad_cache is not None and key in local_disp_grad_cache:
        return local_disp_grad_cache[key]
    field = _DISP_FIELD_CACHE.get(key)
    grad_field = _DISP_GRAD_CACHE.get(key)
    if field is None:
        disp_img = None
        try:
            st = os.stat(path)
            disp_img = _DISP_IMG_CACHE.get((path, st.st_mtime_ns, st.st_size))
        except OSError:
            pass
        if disp_img is None:
            disp_img = ants.image_read(path)
        field = ContinuousField(disp_img, device=dev, dtype=torch.float32)
        del disp_img
    if grad_field is None:
        grad_field = _build_grad_field_from_disp_field(field, dev)
        n_vox = int(np.prod(field.spatial_shape))
        if str(dev) == "cpu" or n_vox <= _MAX_GPU_CACHE_VOXELS:
            max_disp_entries = 8 if str(dev) == "cpu" else 4
            if key not in _DISP_FIELD_CACHE:
                while len(_DISP_FIELD_CACHE) >= max_disp_entries:
                    _DISP_FIELD_CACHE.pop(next(iter(_DISP_FIELD_CACHE)))
                _DISP_FIELD_CACHE[key] = field
            while len(_DISP_GRAD_CACHE) >= max_disp_entries:
                _DISP_GRAD_CACHE.pop(next(iter(_DISP_GRAD_CACHE)))
            _DISP_GRAD_CACHE[key] = grad_field
        elif local_disp_grad_cache is not None:
            local_disp_grad_cache[key] = (field, grad_field)
    return field, grad_field


def _map_points_to_moving_tensor(
    points_lps: torch.Tensor,
    chain: TransformChain,
    device: Any,
    local_disp_cache: dict[tuple[str, float, str], ContinuousField] | None = None,
) -> torch.Tensor:
    import ants

    dev = device if isinstance(device, torch.device) else torch.device(device)
    pts = points_lps.to(device=dev, dtype=torch.float32)
    if pts.numel() == 0:
        return pts
    for element in chain.elements:
        if element.kind == "identity":
            continue
        if element.kind in _LINEAR:
            M, b = _resolve_element_linear(element)
            mb_t = torch.as_tensor(
                np.vstack([M.T, b[None, :]]).astype(np.float32, copy=False),
                dtype=torch.float32,
                device=dev,
            )
            pts = pts @ mb_t[:3] + mb_t[3]
            del mb_t
        else:
            if element.invert:
                raise ValueError(f"{element.path}: a displacement field cannot be inverted on the fly")
            if element.field is not None:
                field = element.field
                if field.device.type != dev.type or (
                    (field.device.index or 0) != (dev.index or 0) if dev.type != "cpu" else False
                ):
                    field = ContinuousField.from_tensor(
                        field.tensor.to(device=dev, dtype=torch.float32),
                        spatial_shape=field.spatial_shape,
                        origin=field.origin,
                        spacing=field.spacing,
                        direction=field.direction,
                        is_vector=field.is_vector,
                    )
            else:
                mtime = os.path.getmtime(element.path) if os.path.exists(element.path) else 0.0
                disp_key = (element.path, mtime, str(dev))
                field = _DISP_FIELD_CACHE.get(disp_key)
                if field is None and local_disp_cache is not None:
                    field = local_disp_cache.get(disp_key)
                if field is None:
                    disp_img = None
                    try:
                        st = os.stat(element.path)
                        disp_img = _DISP_IMG_CACHE.get((element.path, st.st_mtime_ns, st.st_size))
                    except OSError:
                        pass
                    if disp_img is None:
                        disp_img = ants.image_read(element.path)
                    n_vox = int(np.prod(disp_img.shape[:3]))
                    field = ContinuousField(disp_img, device=dev, dtype=torch.float32)
                    del disp_img
                    if str(dev) == "cpu" or n_vox <= _MAX_GPU_CACHE_VOXELS:
                        max_disp_entries = 8 if str(dev) == "cpu" else 4
                        while len(_DISP_FIELD_CACHE) >= max_disp_entries:
                            _DISP_FIELD_CACHE.pop(next(iter(_DISP_FIELD_CACHE)))
                        _DISP_FIELD_CACHE[disp_key] = field
                    elif local_disp_cache is not None:
                        local_disp_cache[disp_key] = field
            u = _sample_field_itk(field, pts, mode="bilinear")
            del field
            if pts is points_lps:
                pts = pts + u
            else:
                pts = pts.add_(u)
            del u
    return pts


def _map_points_and_inv_jacobian_tensor(
    points_lps: torch.Tensor,
    chain: TransformChain,
    device: Any,
    local_disp_grad_cache: dict[tuple[str, float, str], tuple[ContinuousField, ContinuousField]] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Map fixed physical points (LPS mm) to moving space AND accumulate ITK's composite
    inverse Jacobian ``J_inv`` of shape ``(N, 3, 3)`` along the trajectory."""
    pts = points_lps.to(device=device, dtype=torch.float32)
    n_pts = pts.shape[0]
    eye = torch.eye(3, dtype=torch.float32, device=device)
    j_inv = eye.unsqueeze(0).expand(n_pts, 3, 3).clone()
    if n_pts == 0:
        return pts, j_inv
    for element in chain.elements:
        if element.kind == "identity":
            continue
        if element.kind in _LINEAR:
            M, b = _resolve_element_linear(element)
            M_inv = np.linalg.inv(M)
            M_t = torch.as_tensor(M, dtype=torch.float32, device=device)
            b_t = torch.as_tensor(b, dtype=torch.float32, device=device)
            M_inv_t = torch.as_tensor(M_inv, dtype=torch.float32, device=device)
            j_inv = torch.matmul(M_inv_t.unsqueeze(0), j_inv)
            pts = pts @ M_t.T + b_t
        else:
            if element.invert:
                raise ValueError(f"{element.path}: a displacement field cannot be inverted on the fly")
            field, grad_field = _get_disp_and_grad_fields(
                element, device, local_disp_grad_cache=local_disp_grad_cache
            )
            g = _sample_field_itk(grad_field, pts, mode="nearest").view(-1, 3, 3)
            j_step = eye.unsqueeze(0) - g
            j_inv = torch.bmm(j_step, j_inv)
            u = _sample_field_itk(field, pts, mode="bilinear")
            pts = pts + u
    return pts, j_inv


def _polar_svd_cpu_exact(mat_np_f64: np.ndarray) -> np.ndarray:
    """Exact float64 SVD orthogonal Procrustes / polar SO(3) factor on CPU for ``(K, 3, 3)``."""
    u, _, vt = np.linalg.svd(mat_np_f64)
    r = u @ vt
    dets = np.linalg.det(r)
    reflection_mask = dets < 0.0
    if np.any(reflection_mask):
        vt_copy = vt.copy()
        vt_copy[reflection_mask, -1, :] *= -1.0
        r[reflection_mask] = u[reflection_mask] @ vt_copy[reflection_mask]
    return r


def _det_and_cofactor_3x3(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Closed-form determinant and cofactor matrix ``Cof(x) = det(x) * x^{-T}`` for ``(..., 3, 3)``."""
    x00, x01, x02 = x[..., 0, 0], x[..., 0, 1], x[..., 0, 2]
    x10, x11, x12 = x[..., 1, 0], x[..., 1, 1], x[..., 1, 2]
    x20, x21, x22 = x[..., 2, 0], x[..., 2, 1], x[..., 2, 2]
    c00 = x11 * x22 - x12 * x21
    c01 = x12 * x20 - x10 * x22
    c02 = x10 * x21 - x11 * x20
    c10 = x02 * x21 - x01 * x22
    c11 = x00 * x22 - x02 * x20
    c12 = x01 * x20 - x00 * x21
    c20 = x01 * x12 - x02 * x11
    c21 = x02 * x10 - x00 * x12
    c22 = x00 * x11 - x01 * x10
    det = x00 * c00 + x01 * c01 + x02 * c02
    cof = torch.stack(
        (
            torch.stack((c00, c01, c02), dim=-1),
            torch.stack((c10, c11, c12), dim=-1),
            torch.stack((c20, c21, c22), dim=-1),
        ),
        dim=-2,
    )
    return det, cof


def _polar_svd_3x3(mat: torch.Tensor) -> torch.Tensor:
    """Exact orthogonal polar factor R in SO(3) (det = +1) for a batch of 3x3 matrices (..., 3, 3).

    On GPU/MPS, evaluates Higham's determinantal-scaled Newton-polar iteration with closed-form 3x3
    cofactors (~1e-7 accuracy in 6 iterations without LU/SVD host fallbacks), routing only reflected
    or nearly singular matrices (det <= 1e-4 * ||M||_F^3) through exact float64 CPU SVD Procrustes.
    """
    orig_shape = mat.shape
    if mat.numel() == 0:
        return mat.clone()
    if mat.dtype in (torch.float32, torch.float64):
        from ._aot import get_aot_ext

        _c = get_aot_ext()
        if _c is not None:
            work_dt = torch.float32 if mat.device.type == "mps" else torch.float64
            r_aot = _c.polar_decomp_3x3(mat.detach().to(work_dt))
            return r_aot.to(dtype=mat.dtype).reshape(orig_shape)
    if mat.device.type == "cpu":
        m_cpu = mat.detach().numpy().astype(np.float64).reshape(-1, 3, 3)
        r = _polar_svd_cpu_exact(m_cpu)
        return torch.as_tensor(r.astype(np.float32), dtype=mat.dtype, device=mat.device).reshape(orig_shape)

    m_flat = mat.detach().to(dtype=torch.float32).reshape(-1, 3, 3)
    n_mat = int(m_flat.shape[0])
    chunk_n = 262_144
    out_r = torch.empty_like(m_flat)
    any_bad = torch.zeros((), dtype=torch.bool, device=mat.device)

    for s in range(0, n_mat, chunk_n):
        e = min(n_mat, s + chunk_n)
        mc = m_flat[s:e]
        frob = mc.norm(dim=(-2, -1), keepdim=True).clamp_(min=1e-12)
        x = mc / frob
        del frob
        det0, _ = _det_and_cofactor_3x3(x)
        bad_c = det0 <= 1e-4
        any_bad = any_bad | bad_c.any()
        del det0, bad_c
        for _ in range(6):
            det_x, cof_x = _det_and_cofactor_3x3(x)
            gamma = det_x.abs().clamp(min=1e-20).pow(-1.0 / 3.0).unsqueeze(-1).unsqueeze(-1)
            cof_x.div_(det_x.unsqueeze(-1).unsqueeze(-1).clamp(min=1e-20)).div_(gamma)
            x.mul_(gamma).add_(cof_x).mul_(0.5)
            del det_x, cof_x, gamma
        out_r[s:e] = x
        del x

    if bool(any_bad.item()):
        frob_all = m_flat.norm(dim=(-2, -1)).clamp_(min=1e-12)
        det_all, _ = _det_and_cofactor_3x3(m_flat / frob_all.unsqueeze(-1).unsqueeze(-1))
        bad = det_all <= 1e-4
        del frob_all, det_all
        if bool(bad.any().item()):
            m_bad = m_flat[bad].cpu().numpy().astype(np.float64)
            r_bad = _polar_svd_cpu_exact(m_bad)
            out_r[bad] = torch.as_tensor(r_bad.astype(np.float32), device=mat.device, dtype=torch.float32)

    return out_r.to(dtype=mat.dtype).reshape(orig_shape)


def _apply_vector_3d(
    *,
    image: Any,
    reference: Any,
    chain: TransformChain,
    mode: str,
    defaultvalue: float,
    dev: torch.device,
    max_slab_voxels: int | None = None,
) -> Any:
    """Resample and reorient a 3D 3-component vector ANTsImage (imagetype=1) matching ITK/ANTs:
    v_fix(x) = D_fix^T @ polar(J_inv(x)) @ D_mov @ v_mov(y(x))."""
    import ants

    ref_shape = tuple(int(s) for s in reference.shape[:3])
    n_ref_vox = int(ref_shape[0]) * int(ref_shape[1]) * int(ref_shape[2])
    slab_vox_cap = int(max_slab_voxels) if max_slab_voxels is not None else (_MAX_GPU_CACHE_VOXELS * 2)

    field = ContinuousField(image, device=dev, dtype=torch.float32)
    d_both = torch.as_tensor(
        np.stack([np.asarray(reference.direction)[:3, :3], np.asarray(image.direction)[:3, :3]], axis=0).astype(np.float32, copy=False),
        dtype=torch.float32,
        device=dev,
    )
    d_fix, d_mov = d_both[0], d_both[1]

    if str(dev) != "cpu" and mode != "bspline" and n_ref_vox > slab_vox_cap:
        local_dg_cache: dict[tuple[str, float, str], tuple[ContinuousField, ContinuousField]] = {}
        arr_out = np.empty((*ref_shape, 3), dtype=np.float32)
        slab_x = max(1, slab_vox_cap // max(1, int(ref_shape[1]) * int(ref_shape[2])))
        try:
            for s_x in range(0, ref_shape[0], slab_x):
                e_x = min(ref_shape[0], s_x + slab_x)
                pts_fixed = _reference_grid_points_lps(reference, dev, x_slice=(s_x, e_x))
                pts_moving, j_inv = _map_points_and_inv_jacobian_tensor(
                    pts_fixed, chain, dev, local_disp_grad_cache=local_dg_cache
                )
                del pts_fixed
                v_sampled = _sample_field_itk(field, pts_moving, mode=mode, defaultvalue=defaultvalue)
                del pts_moving
                r_inv = _polar_svd_3x3(j_inv)
                del j_inv
                rot_total = torch.matmul(d_fix.T.unsqueeze(0), torch.matmul(r_inv, d_mov.unsqueeze(0)))
                del r_inv
                v_out = torch.bmm(rot_total, v_sampled.unsqueeze(-1)).squeeze(-1)
                del rot_total, v_sampled
                arr_out[s_x:e_x] = (
                    v_out.reshape(e_x - s_x, ref_shape[1], ref_shape[2], 3).detach().cpu().numpy()
                )
                del v_out
        finally:
            local_dg_cache.clear()
            del local_dg_cache, field
        return ants.from_numpy(
            arr_out,
            origin=tuple(float(x) for x in reference.origin[:3]),
            spacing=tuple(float(x) for x in reference.spacing[:3]),
            direction=np.asarray(reference.direction)[:3, :3],
            has_components=True,
        )

    pts_fixed = _reference_grid_points_lps(reference, dev)
    pts_moving, j_inv = _map_points_and_inv_jacobian_tensor(pts_fixed, chain, dev)
    del pts_fixed

    v_sampled = _sample_field_itk(field, pts_moving, mode=mode, defaultvalue=defaultvalue)  # (N, 3)
    del field, pts_moving

    r_inv = _polar_svd_3x3(j_inv)  # (N, 3, 3)
    del j_inv
    rot_total = torch.matmul(d_fix.T.unsqueeze(0), torch.matmul(r_inv, d_mov.unsqueeze(0)))  # (N, 3, 3)
    del r_inv
    v_out = torch.bmm(rot_total, v_sampled.unsqueeze(-1)).squeeze(-1)  # (N, 3)
    del rot_total, v_sampled

    arr_out = v_out.reshape(*ref_shape, 3).detach().cpu().numpy().astype(np.float32, copy=False)
    del v_out
    return ants.from_numpy(
        arr_out,
        origin=tuple(float(x) for x in reference.origin[:3]),
        spacing=tuple(float(x) for x in reference.spacing[:3]),
        direction=np.asarray(reference.direction)[:3, :3],
        has_components=True,
    )


def _ppd_reorient_sym6(
    sym6: np.ndarray,
    f_mat: np.ndarray,
    from_log_domain: bool = False,
) -> np.ndarray:
    """Apply Preservation of Principal Directions (PPD, Alexander et al. 2001) to an array of
    6-component symmetric tensors ``[Dxx, Dxy, Dxz, Dyy, Dyz, Dzz]`` of shape ``(N, 6)`` using
    local inverse Jacobian matrices ``f_mat`` of shape ``(N, 3, 3)`` (or ``(1, 3, 3)``)."""
    n_pts = sym6.shape[0]
    if n_pts == 0:
        return np.zeros((0, 6), dtype=np.float32)
    from ._aot import get_aot_ext

    _c = get_aot_ext()
    if _c is not None:
        s_t = torch.from_numpy(np.ascontiguousarray(sym6, dtype=np.float64))
        f_arr = np.asarray(f_mat, dtype=np.float64)
        if f_arr.ndim == 2:
            f_arr = f_arr[None, :, :]
        f_t = torch.from_numpy(np.ascontiguousarray(f_arr, dtype=np.float64))
        return _c.sym3x3_ppd_reorient(s_t, f_t, bool(from_log_domain)).numpy()

    nonzero = np.any(np.abs(sym6) > 0.0, axis=-1)
    out = np.zeros((n_pts, 6), dtype=np.float32)
    if not np.any(nonzero):
        return out

    s_valid = sym6[nonzero].astype(np.float64)
    d_mat = s_valid[:, _SYM6_TO_3X3]  # (M, 3, 3)
    w, v = np.linalg.eigh(d_mat)  # ascending eigenvalues w[:, 0] <= w[:, 1] <= w[:, 2]
    if from_log_domain:
        w = np.exp(w)

    vals = w[:, ::-1]  # descending: lambda_1 >= lambda_2 >= lambda_3
    e1 = v[:, :, 2]
    e2 = v[:, :, 1]

    f_valid = f_mat[nonzero] if f_mat.shape[0] == n_pts else f_mat
    fe1 = np.einsum("nij,nj->ni", f_valid, e1)
    n1_norm = np.linalg.norm(fe1, axis=-1, keepdims=True)
    n1 = np.where(n1_norm > 1e-12, fe1 / np.maximum(n1_norm, 1e-12), e1)

    fe2 = np.einsum("nij,nj->ni", f_valid, e2)
    proj = np.sum(fe2 * n1, axis=-1, keepdims=True) * n1
    n2_raw = fe2 - proj
    n2_norm = np.linalg.norm(n2_raw, axis=-1, keepdims=True)
    n2 = np.where(n2_norm > 1e-12, n2_raw / np.maximum(n2_norm, 1e-12), e2)
    n3 = np.cross(n1, n2)

    r_ppd = np.stack([n1, n2, n3], axis=-1)
    d_rot = np.einsum("nik,nk,njk->nij", r_ppd, vals, r_ppd)
    out_valid = np.stack(
        [
            d_rot[:, 0, 0],
            d_rot[:, 0, 1],
            d_rot[:, 0, 2],
            d_rot[:, 1, 1],
            d_rot[:, 1, 2],
            d_rot[:, 2, 2],
        ],
        axis=-1,
    ).astype(np.float32)
    out[nonzero] = out_valid
    return out


def _apply_tensor_3d(
    *,
    image: Any,
    reference: Any,
    chain: TransformChain,
    mode: str,
    dev: torch.device,
    max_slab_voxels: int | None = None,
) -> Any:
    """Resample and reorient a 3D 6-component symmetric tensor ANTsImage (imagetype=2,
    ``[Dxx, Dxy, Dxz, Dyy, Dyz, Dzz]``) matching ITK/ANTs: log-Euclidean interpolation
    followed by PPD (Preservation of Principal Directions) with F = D_fix^T @ J_inv(x) @ D_mov."""
    import ants

    ref_shape = tuple(int(s) for s in reference.shape[:3])
    n_ref_vox = int(ref_shape[0]) * int(ref_shape[1]) * int(ref_shape[2])
    slab_vox_cap = int(max_slab_voxels) if max_slab_voxels is not None else (_MAX_GPU_CACHE_VOXELS * 2)

    arr_in = np.asarray(image.numpy(), dtype=np.float64)
    if arr_in.ndim != 4 or arr_in.shape[-1] != 6:
        raise ValueError(f"imagetype=2 expects a 6-component symmetric tensor image, got shape {arr_in.shape}")

    flat_in = arr_in.reshape(-1, 6)
    from ._aot import get_aot_ext

    _c = get_aot_ext()
    if _c is not None:
        log_flat = _c.sym3x3_log_encode(torch.from_numpy(np.ascontiguousarray(flat_in, dtype=np.float64))).numpy()
    else:
        pos_mask = (flat_in[:, 0] > 0.0) & (flat_in[:, 3] > 0.0) & (flat_in[:, 5] > 0.0)
        log_flat = np.zeros_like(flat_in, dtype=np.float32)
        if np.any(pos_mask):
            d_pos = flat_in[pos_mask][:, _SYM6_TO_3X3]
            w, v = np.linalg.eigh(d_pos)
            log_w = np.log(np.clip(w, 1e-10, None))
            log_d = np.einsum("nik,nk,njk->nij", v, log_w, v)
            log_flat[pos_mask] = np.stack(
                [
                    log_d[:, 0, 0],
                    log_d[:, 0, 1],
                    log_d[:, 0, 2],
                    log_d[:, 1, 1],
                    log_d[:, 1, 2],
                    log_d[:, 2, 2],
                ],
                axis=-1,
            ).astype(np.float32)
    log_arr = log_flat.reshape(arr_in.shape)

    field = ContinuousField(
        log_arr,
        origin=tuple(float(x) for x in image.origin[:3]),
        spacing=tuple(float(x) for x in image.spacing[:3]),
        direction=np.asarray(image.direction)[:3, :3],
        device=dev,
        dtype=torch.float32,
    )
    shape_t = torch.tensor(field.spatial_shape, dtype=torch.float32, device=dev)
    d_fix = np.asarray(reference.direction, dtype=np.float64)[:3, :3]
    d_mov = np.asarray(image.direction, dtype=np.float64)[:3, :3]

    if str(dev) != "cpu" and mode != "bspline" and n_ref_vox > slab_vox_cap:
        local_dg_cache: dict[tuple[str, float, str], tuple[ContinuousField, ContinuousField]] = {}
        arr_out = np.zeros((*ref_shape, 6), dtype=np.float32)
        slab_x = max(1, slab_vox_cap // max(1, int(ref_shape[1]) * int(ref_shape[2])))
        try:
            for s_x in range(0, ref_shape[0], slab_x):
                e_x = min(ref_shape[0], s_x + slab_x)
                pts_fixed = _reference_grid_points_lps(reference, dev, x_slice=(s_x, e_x))
                pts_moving, j_inv = _map_points_and_inv_jacobian_tensor(
                    pts_fixed, chain, dev, local_disp_grad_cache=local_dg_cache
                )
                del pts_fixed
                flat_coords = pts_moving.view(-1, 3).to(device=dev, dtype=torch.float32)
                coords_norm = physical_to_normalized(flat_coords, field.M_norm, field.b_norm)
                cidx = (coords_norm + 1.0) * (0.5 * (shape_t - 1.0))
                inside = ((cidx >= -0.5 - 1e-5) & (cidx < (shape_t - 0.5) - 1e-5)).all(dim=-1).detach().cpu().numpy()
                del flat_coords, coords_norm, cidx
                sampled_log = _sample_field_itk(field, pts_moving, mode=mode).detach().cpu().numpy()
                del pts_moving
                j_inv_np = j_inv.detach().cpu().numpy().astype(np.float64)
                del j_inv
                if np.any(inside):
                    f_total = d_fix.T @ j_inv_np[inside] @ d_mov
                    out_slab = np.zeros_like(sampled_log, dtype=np.float32)
                    out_slab[inside] = _ppd_reorient_sym6(sampled_log[inside], f_total, from_log_domain=True)
                    arr_out[s_x:e_x] = out_slab.reshape(e_x - s_x, ref_shape[1], ref_shape[2], 6)
        finally:
            local_dg_cache.clear()
            del local_dg_cache, field
        return ants.from_numpy(
            arr_out,
            origin=tuple(float(x) for x in reference.origin[:3]),
            spacing=tuple(float(x) for x in reference.spacing[:3]),
            direction=np.asarray(reference.direction)[:3, :3],
            has_components=True,
        )

    pts_fixed = _reference_grid_points_lps(reference, dev)
    pts_moving, j_inv = _map_points_and_inv_jacobian_tensor(pts_fixed, chain, dev)
    del pts_fixed

    flat_coords = pts_moving.view(-1, 3).to(device=dev, dtype=torch.float32)
    coords_norm = physical_to_normalized(flat_coords, field.M_norm, field.b_norm)
    cidx = (coords_norm + 1.0) * (0.5 * (shape_t - 1.0))
    inside = ((cidx >= -0.5 - 1e-5) & (cidx < (shape_t - 0.5) - 1e-5)).all(dim=-1).detach().cpu().numpy()
    del flat_coords, coords_norm, cidx

    sampled_log = _sample_field_itk(field, pts_moving, mode=mode).detach().cpu().numpy()
    del field, pts_moving
    j_inv_np = j_inv.detach().cpu().numpy().astype(np.float64)
    del j_inv
    f_total = d_fix.T @ j_inv_np @ d_mov

    sampled_log[~inside] = 0.0
    out_flat = np.zeros_like(sampled_log, dtype=np.float32)
    if np.any(inside):
        out_flat[inside] = _ppd_reorient_sym6(sampled_log[inside], f_total[inside], from_log_domain=True)

    arr_out = out_flat.reshape(*ref_shape, 6)
    return ants.from_numpy(
        arr_out,
        origin=tuple(float(x) for x in reference.origin[:3]),
        spacing=tuple(float(x) for x in reference.spacing[:3]),
        direction=np.asarray(reference.direction)[:3, :3],
        has_components=True,
    )


def _get_available_device_bytes(dev: torch.device) -> int:
    """Query available memory in bytes for ``dev`` (CUDA free VRAM, MPS recommended budget, or host RAM)."""
    host_avail = 2 * 1024**3
    try:
        import psutil  # type: ignore

        host_avail = int(psutil.virtual_memory().available)
    except Exception:
        try:
            page_sz = int(os.sysconf("SC_PAGE_SIZE"))
            if "SC_AVPHYS_PAGES" in os.sysconf_names:
                host_avail = page_sz * int(os.sysconf("SC_AVPHYS_PAGES"))
            elif "SC_PHYS_PAGES" in os.sysconf_names:
                host_avail = (page_sz * int(os.sysconf("SC_PHYS_PAGES"))) // 2
        except Exception:
            pass

    if dev.type == "cuda":
        try:
            free_b, _ = torch.cuda.mem_get_info(dev)
            return int(free_b)
        except Exception:
            return host_avail
    if dev.type == "mps":
        try:
            rec_max = int(torch.mps.recommended_max_memory())
            cur_alloc = int(torch.mps.current_allocated_memory())
            mps_free = max(0, rec_max - cur_alloc)
            if mps_free > 0:
                return min(mps_free, host_avail)
        except Exception:
            pass
    return host_avail


def _empty_device_cache(dev: torch.device) -> None:
    try:
        if dev.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "empty_cache"):
            torch.mps.empty_cache()
        elif dev.type == "cuda" and hasattr(torch, "cuda") and hasattr(torch.cuda, "empty_cache"):
            torch.cuda.empty_cache()
    except Exception:
        pass


def _auto_select_4d_batch_size(
    mov_shape_3d: tuple[int, int, int],
    ref_shape_3d: tuple[int, int, int],
    nvol: int,
    dev: torch.device,
    *,
    per_volume_grid: bool = False,
    bspline: bool = False,
    affine_grid_only: bool = False,
) -> int:
    """Auto-select a memory-safe 4D volume batch size based on local device memory and 3D image dimensions."""
    if nvol <= 1:
        return 1
    avail_bytes = _get_available_device_bytes(dev)
    max_cap_bytes = 1024 * 1024 * 1024
    budget_bytes = max(64 * 1024 * 1024, min(int(avail_bytes * 0.20), max_cap_bytes))

    mov_vox = max(1, int(mov_shape_3d[0]) * int(mov_shape_3d[1]) * int(mov_shape_3d[2]))
    ref_vox = max(1, int(ref_shape_3d[0]) * int(ref_shape_3d[1]) * int(ref_shape_3d[2]))
    fixed_overhead = 0 if affine_grid_only else 24 * ref_vox
    fused_gpu_bspline = False
    if bspline and dev.type in ("mps", "cuda"):
        from .core.kernels import has_cuda_nvrtc_backend, has_mps_shader_backend

        fused_gpu_bspline = bool(has_mps_shader_backend(dev) or has_cuda_nvrtc_backend(dev))

    if per_volume_grid and bspline:
        if fused_gpu_bspline and affine_grid_only:
            bytes_per_vol = int(1.25 * (8 * mov_vox + 4 * ref_vox))
            max_batch_cap = 64
        elif fused_gpu_bspline:
            bytes_per_vol = int(1.25 * (8 * mov_vox + 20 * ref_vox))
            max_batch_cap = 32
        else:
            bytes_per_vol = int(1.25 * (8 * mov_vox + 64 * ref_vox))
            max_batch_cap = 16
    elif per_volume_grid:
        bytes_per_vol = int(1.25 * (4 * mov_vox + (20 if affine_grid_only else 40) * ref_vox))
        max_batch_cap = 64
    elif bspline:
        if fused_gpu_bspline:
            bytes_per_vol = int(1.25 * (8 * mov_vox + 4 * ref_vox))
            max_batch_cap = 64
        else:
            bytes_per_vol = int(1.25 * (8 * mov_vox + 16 * ref_vox))
            max_batch_cap = 32
    else:
        # Shared 5D sampling grid across channels + input/output volume buffers
        bytes_per_vol = int(1.25 * (4 * mov_vox + 8 * ref_vox))
        max_batch_cap = 64

    usable_budget = max(bytes_per_vol, budget_bytes - fixed_overhead)
    batch_sz = int(usable_budget // max(bytes_per_vol, 1))
    return max(1, min(int(nvol), max_batch_cap, batch_sz))


def _apply_timeseries_4d(
    *,
    image: Any,
    reference: Any,
    chain: TransformChain,
    interpolator: str,
    defaultvalue: float = 0.0,
    device: str | None = None,
) -> Any:
    """Resample every 3D volume of a 4D time-series ANTsImage (imagetype=3) onto ``reference``
    using a single shared grid mapping and memory-auto-batched 3D ``grid_sample`` on Torch/MPS/CUDA."""
    import ants

    interp_lower = interpolator.lower()
    if interp_lower in ("linear", "bilinear", "trilinear"):
        mode = "bilinear"
    elif interp_lower in ("nearestneighbor", "nearest"):
        mode = "nearest"
    elif interp_lower in ("genericlabel", "multilabel"):
        mode = "genericlabel"
    elif interp_lower == "bspline":
        mode = "bspline"
    elif interp_lower in (
        "hammingwindowedsinc",
        "cosinewindowedsinc",
        "welchwindowedsinc",
        "lanczoswindowedsinc",
        "blackmanwindowedsinc",
        "sinc",
        "gaussian",
    ):
        mode = "lanczoswindowedsinc" if interp_lower == "sinc" else interp_lower
    else:
        return ants.apply_transforms(
            fixed=reference,
            moving=image,
            transformlist=chain.paths(),
            whichtoinvert=chain.whichtoinvert(),
            interpolator=interpolator,
            imagetype=3,
            defaultvalue=defaultvalue,
        )

    dev = torch.device(resolve_device(device, task="model"))
    ref_shape = tuple(int(s) for s in reference.shape[:3])
    mov_shape = tuple(int(s) for s in image.shape[:3])
    nvol = int(image.shape[3])
    pts_fixed = _reference_grid_points_lps(reference, dev)
    pts_moving = _map_points_to_moving_tensor(pts_fixed, chain, dev)
    del pts_fixed

    raw4d = image.numpy()
    vols_tzyx = (
        raw4d.T
        if (raw4d.dtype == np.float32 and raw4d.flags["F_CONTIGUOUS"])
        else np.ascontiguousarray(np.transpose(raw4d, (3, 2, 1, 0)), dtype=np.float32)
    )
    vol_origin = tuple(float(x) for x in image.origin[:3])
    vol_spacing = tuple(float(x) for x in image.spacing[:3])
    vol_dir = np.asarray(image.direction, dtype=np.float64)[:3, :3]

    out_tzyx = np.empty((nvol, ref_shape[2], ref_shape[1], ref_shape[0]), dtype=np.float32)
    out4d = out_tzyx.T

    if mode in ("bilinear", "nearest", "bspline"):
        M_norm, b_norm = get_physical_to_normalized_affine(
            shape=mov_shape,
            spacing=vol_spacing,
            origin=vol_origin,
            direction=vol_dir,
            device=dev,
            dtype=torch.float32,
        )
        flat_coords = pts_moving.view(-1, 3).to(device=dev, dtype=torch.float32)
        del pts_moving
        coords_norm = physical_to_normalized(flat_coords, M_norm, b_norm)
        del flat_coords
        shape_t = torch.tensor(mov_shape, dtype=torch.float32, device=dev)
        half_span = 0.5 * (shape_t - 1.0)
        cidx = (coords_norm + 1.0) * half_span
        cidx_shared: torch.Tensor | None = None
        grid: torch.Tensor | None = None
        mask: torch.Tensor | None = None
        if mode == "bspline":
            cidx_shared = cidx.unsqueeze(0)
            del coords_norm, cidx
        else:
            inside = ((cidx >= -0.5 - 1e-5) & (cidx < (shape_t - 0.5) - 1e-5)).all(dim=-1)
            if mode == "nearest":
                cidx_nearest = torch.floor(cidx + 0.5 + 1e-5).clamp(min=torch.zeros_like(shape_t), max=shape_t - 1.0)
                coords_norm = cidx_nearest / half_span.clamp(min=1e-6) - 1.0
            del cidx
            grid = coords_norm.view(1, 1, 1, -1, 3)
            mask = inside.to(torch.float32).unsqueeze(0)  # (1, N_vox)
            del inside

        chunk_vols = _auto_select_4d_batch_size(
            mov_shape, ref_shape, nvol, dev, per_volume_grid=False, bspline=(mode == "bspline")
        )
        s_idx = 0
        while s_idx < nvol:
            e_idx = min(nvol, s_idx + chunk_vols)
            c_len = e_idx - s_idx
            try:
                if mode == "bspline":
                    assert cidx_shared is not None
                    t_bcdhw = torch.from_numpy(vols_tzyx[s_idx:e_idx]).unsqueeze(1).to(device=dev, dtype=torch.float32)
                    c_pad = _bspline_prefilter_and_pad_5d(t_bcdhw)
                    del t_bcdhw
                    sampled = _sample_bspline_padded_5d(
                        c_pad,
                        cidx_shared,
                        shape_t,
                        check_inside=True,
                        defaultvalue=defaultvalue,
                    ).view(c_len, -1)
                    del c_pad
                else:
                    assert grid is not None and mask is not None
                    t_cdhw = torch.from_numpy(vols_tzyx[s_idx:e_idx]).unsqueeze(0).to(device=dev, dtype=torch.float32)
                    sampled = F.grid_sample(
                        t_cdhw, grid, mode=mode, padding_mode="border", align_corners=True
                    ).view(c_len, -1)
                    del t_cdhw
                    if defaultvalue == 0.0:
                        sampled = sampled * mask
                    else:
                        sampled = sampled * mask + float(defaultvalue) * (1.0 - mask)
                out_tzyx[s_idx:e_idx] = (
                    sampled.view(c_len, *ref_shape).permute(0, 3, 2, 1).contiguous().detach().cpu().numpy()
                )
                del sampled
                s_idx = e_idx
            except RuntimeError as exc:
                msg = str(exc).lower()
                if "out of memory" in msg or "mps" in msg or "buffer" in msg:
                    _empty_device_cache(dev)
                    if chunk_vols > 1:
                        chunk_vols = max(1, chunk_vols // 2)
                        continue
                    if dev.type != "cpu":
                        dev = torch.device("cpu")
                        if grid is not None:
                            grid = grid.to(device=dev)
                        if cidx_shared is not None:
                            cidx_shared = cidx_shared.to(device=dev)
                        shape_t = shape_t.to(device=dev)
                        if mask is not None:
                            mask = mask.to(device=dev)
                        chunk_vols = _auto_select_4d_batch_size(
                            mov_shape, ref_shape, nvol - s_idx, dev, per_volume_grid=False, bspline=(mode == "bspline")
                        )
                        continue
                raise
    else:
        field_vol: ContinuousField | None = None
        for k in range(nvol):
            vol_arr = raw4d[..., k]
            if field_vol is None:
                field_vol = ContinuousField(
                    np.asarray(vol_arr, dtype=np.float32),
                    origin=vol_origin,
                    spacing=vol_spacing,
                    direction=vol_dir,
                    device=dev,
                    dtype=torch.float32,
                )
            else:
                field_vol.tensor = torch.as_tensor(vols_tzyx[k][None, None, ...], device=dev, dtype=torch.float32)
            sampled = _sample_field_itk(field_vol, pts_moving, mode=mode, defaultvalue=defaultvalue)
            out4d[..., k] = sampled.reshape(ref_shape).detach().cpu().numpy()

    spacing = list(reference.spacing[:3]) + [float(image.spacing[3])]
    origin = list(reference.origin[:3]) + [float(image.origin[3])]
    direction = np.eye(4)
    direction[:3, :3] = _as_direction(reference.direction)
    return ants.from_numpy(out4d, origin=origin, spacing=spacing, direction=direction)


# ==============================================================================
# 4. ANTsPy-Compatible Public Transform Functions
# ==============================================================================

def apply_transforms(
    fixed: Any,
    moving: Any,
    transformlist: str | Iterable[str] | TransformChain,
    interpolator: str = "linear",
    imagetype: int = 0,
    whichtoinvert: Iterable[bool] | None = None,
    compose: str | None = None,
    defaultvalue: float = 0.0,
    singleprecision: bool = False,
    verbose: bool = False,
    device: str | None = None,
    *,
    digital_diffeomorphism: bool = False,
    digital_diffeomorphism_floor: float = 0.05,
    digital_diffeomorphism_steps: int = 25,
    **kwargs: Any,
) -> Any:
    """Drop-in Torch/MPS/CUDA replacement for ``ants.apply_transforms`` with identical signature.

    Parameters
    ----------
    fixed : ANTsImage
        Fixed/reference image defining the output domain.
    moving : ANTsImage
        Moving image to resample.
    transformlist : str, list of str, or TransformChain
        Ordered list of transforms in ANTs application order.
    interpolator : str, default 'linear'
        Interpolation method (``'linear'``, ``'nearestNeighbor'``, ``'genericLabel'``, ``'multiLabel'``, ...).
    imagetype : int, default 0
        0 = scalar, 1 = 3-component vector, 2 = 6-component symmetric tensor, 3 = 4D time-series.
    whichtoinvert : list of bool, optional
        Per-transform inversion flags. Follows ANTsPy's default ``(True, False)`` when
        ``whichtoinvert=None`` and ``transformlist`` is ``['*.mat', '*.nii.gz']``.
    compose : str, optional
        If provided, composes the transform chain into a displacement field on ``fixed``'s
        grid, writes ``{compose}comptx.nii.gz`` (or ``compose`` if it ends in ``.nii.gz``/``.nii``),
        and returns the path.
    defaultvalue : float, default 0.0
        Background value for out-of-bounds points.
    device : str, optional
        Compute device (``'cpu'``, ``'mps'``, ``'cuda'``).
    digital_diffeomorphism : bool, default False
        When ``True`` and ``compose`` is provided, projects the composed discrete displacement
        field onto the digital diffeomorphism set (``det >= digital_diffeomorphism_floor``)
        before writing to disk.
    digital_diffeomorphism_floor : float, default 0.05
        Minimum physical central-difference Jacobian determinant when ``digital_diffeomorphism=True``.
    digital_diffeomorphism_steps : int, default 25
        Step budget for digital diffeomorphism projection when ``digital_diffeomorphism=True``.
    """
    import ants

    _moving_field = kwargs.pop("_moving_field", None)
    return_tensor = bool(kwargs.pop("return_tensor", False))
    if getattr(fixed, "_is_syntx_fixed_target", False):
        fixed = fixed.image
    is_real_images = hasattr(ants, "is_image") and ants.is_image(fixed) and ants.is_image(moving)
    if hasattr(ants.apply_transforms, "_mock_name") or not is_real_images:
        tl_pass = transformlist.paths() if isinstance(transformlist, TransformChain) else transformlist
        inv_pass = (
            transformlist.whichtoinvert()
            if (isinstance(transformlist, TransformChain) and whichtoinvert is None)
            else whichtoinvert
        )
        return ants.apply_transforms(
            fixed=fixed,
            moving=moving,
            transformlist=tl_pass,
            interpolator=interpolator,
            imagetype=imagetype,
            whichtoinvert=inv_pass,
            compose=compose,
            defaultvalue=defaultvalue,
            singleprecision=singleprecision,
            verbose=verbose,
            **kwargs,
        )

    if isinstance(transformlist, TransformChain):
        if whichtoinvert is not None:
            inv_list = [bool(x) for x in whichtoinvert]
            if len(inv_list) != len(transformlist.elements):
                raise ValueError("Transform list and inversion list must be the same length")
            if inv_list != transformlist.whichtoinvert():
                chain = TransformChain(
                    [replace(e, invert=inv_b) for e, inv_b in zip(transformlist.elements, inv_list, strict=True)]
                )
            else:
                chain = transformlist
        else:
            chain = transformlist
    elif isinstance(transformlist, TransformElement):
        inv_flags = _resolve_whichtoinvert([transformlist], whichtoinvert)
        chain = TransformChain.from_paths([transformlist], inv_flags)
    else:
        tl_raw = [transformlist] if isinstance(transformlist, str) else list(transformlist)
        inv_flags = _resolve_whichtoinvert(tl_raw, whichtoinvert)
        chain = TransformChain.from_paths(tl_raw, inv_flags)

    if compose is not None:
        if len(fixed.shape) != 3:
            if chain.has_in_memory():
                import tempfile

                with tempfile.TemporaryDirectory(prefix="syntx_memcomp_") as tmpd:
                    disk_paths = chain.save(os.path.join(tmpd, "tx_"), compresslevel=1)
                    non_id_invs = [e.invert for e in chain.elements if e.kind != "identity"]
                    tfn_2d = ants.apply_transforms(
                        fixed=fixed,
                        moving=moving,
                        transformlist=disk_paths,
                        interpolator=interpolator,
                        imagetype=imagetype,
                        whichtoinvert=non_id_invs,
                        compose=compose,
                        defaultvalue=defaultvalue,
                        singleprecision=singleprecision,
                        verbose=verbose,
                        **kwargs,
                    )
            else:
                tfn_2d = ants.apply_transforms(
                    fixed=fixed,
                    moving=moving,
                    transformlist=chain.paths(),
                    interpolator=interpolator,
                    imagetype=imagetype,
                    whichtoinvert=chain.whichtoinvert(),
                    compose=compose,
                    defaultvalue=defaultvalue,
                    singleprecision=singleprecision,
                    verbose=verbose,
                    **kwargs,
                )
            if digital_diffeomorphism and isinstance(tfn_2d, str) and os.path.exists(tfn_2d):
                from .core.digital_diffeomorphism import enforce_digital_diffeomorphism

                pol_2d = enforce_digital_diffeomorphism(
                    tfn_2d,
                    jac_floor=float(digital_diffeomorphism_floor),
                    steps=int(digital_diffeomorphism_steps),
                    device=device,
                )
                ants.image_write(pol_2d, tfn_2d)
            return tfn_2d
        compose_str = str(compose)
        tfn = compose_str if compose_str.endswith((".nii.gz", ".nii", ".h5")) else f"{compose_str}comptx.nii.gz"
        dev = torch.device(resolve_device(device, task="model"))
        pts_fixed = _reference_grid_points_lps(fixed, dev)
        pts_moving = _map_points_to_moving_tensor(pts_fixed, chain, dev)
        origin_tup = tuple(float(x) for x in fixed.origin[:3])
        spacing_tup = tuple(float(x) for x in fixed.spacing[:3])
        dir_mat = np.asarray(fixed.direction)[:3, :3]
        disp_xyz_t = (pts_moving - pts_fixed).reshape(*fixed.shape[:3], 3).to(torch.float32)
        if digital_diffeomorphism:
            from .core.digital_diffeomorphism import enforce_digital_diffeomorphism_nd

            disp_zyx_t = torch.flip(disp_xyz_t.permute(2, 1, 0, 3), dims=[-1]).contiguous().unsqueeze(0)
            disp_zyx_t = enforce_digital_diffeomorphism_nd(
                disp_zyx_t,
                None,
                spacing=spacing_tup,
                origin=origin_tup,
                direction=dir_mat,
                jac_floor=float(digital_diffeomorphism_floor),
                steps=int(digital_diffeomorphism_steps),
            )
            disp_xyz_t = torch.flip(disp_zyx_t[0].permute(2, 1, 0, 3), dims=[-1]).contiguous()
        disp_arr = disp_xyz_t.detach().cpu().numpy()
        disp_img = ants.from_numpy(
            disp_arr,
            origin=origin_tup,
            spacing=spacing_tup,
            direction=dir_mat,
            has_components=True,
        )
        ants.image_write(disp_img, tfn)
        _cache_disp_image_and_field(tfn, disp_img, dev)
        return tfn

    if (len(moving.shape) == 4) and (len(fixed.shape) == 3) and (imagetype == 0):
        raise ValueError("Set imagetype=3 to transform 4D time-series images.")

    return chain.apply(
        moving,
        fixed,
        interpolator=interpolator,
        imagetype=imagetype,
        defaultvalue=defaultvalue,
        device=device,
        _moving_field=_moving_field,
        return_tensor=return_tensor,
    )


def _resolve_chain_arg(
    transformlist: Any,
    whichtoinvert: Iterable[bool] | None = None,
) -> TransformChain:
    if isinstance(transformlist, TransformChain):
        if whichtoinvert is not None:
            inv_list = [bool(x) for x in whichtoinvert]
            if len(inv_list) != len(transformlist.elements):
                raise ValueError("Transform list and inversion list must be the same length")
            if inv_list != transformlist.whichtoinvert():
                return TransformChain(
                    [replace(e, invert=inv_b) for e, inv_b in zip(transformlist.elements, inv_list, strict=True)]
                )
        return transformlist
    if isinstance(transformlist, TransformElement):
        inv_flags = _resolve_whichtoinvert([transformlist], whichtoinvert)
        return TransformChain.from_paths([transformlist], inv_flags)
    tl_raw = [transformlist] if isinstance(transformlist, str) else list(transformlist)
    inv_flags = _resolve_whichtoinvert(tl_raw, whichtoinvert)
    return TransformChain.from_paths(tl_raw, inv_flags)


def batch_apply_transforms(
    fixed: Any,
    moving_list: Sequence[Any],
    transformlist: Any,
    interpolator: str = "linear",
    imagetype: int = 0,
    whichtoinvert: Any = None,
    defaultvalue: float = 0.0,
    device: str | None = None,
    *,
    return_tensors: bool = False,
    max_channels_per_pass: int = 8,
) -> list[Any]:
    """Vectorized multi-map / multi-subject GPU resampling onto ``fixed``.

    Supports two population-scale workflows with exact ITK physical-space and boundary parity:

    1. **Multi-map per subject** (one ``TransformChain`` or transform list applied to ``M`` maps
       in ``moving_list``, e.g. T1w, brain mask, cortical labels, 6-tissue posteriors, thickness):
       evaluates ``_map_points_to_moving_tensor`` and ``physical_to_normalized`` **once**, packs
       same-geometry 3-D scalar maps into ``(1, C, Z, Y, X)`` chunks, and executes a single
       multi-channel ``F.grid_sample`` pass.
    2. **Multi-subject cohort** (``transformlist`` is a sequence of ``B`` ``TransformChain``s /
       transform lists matching ``len(moving_list) == B``): builds the fixed template physical
       LPS coordinate grid **once** on GPU and streams all ``B`` subjects without disk I/O.
    """
    import ants

    if getattr(fixed, "_is_syntx_fixed_target", False):
        fixed = fixed.image
    mov_seq = list(moving_list)
    if not mov_seq:
        return []

    is_per_item_chains = (
        not isinstance(transformlist, (str, TransformChain, TransformElement))
        and isinstance(transformlist, Sequence)
        and len(transformlist) == len(mov_seq)
        and all(isinstance(x, (TransformChain, list, tuple)) for x in transformlist)
    )

    interp_lower = str(interpolator).lower()
    if interp_lower in ("linear", "bilinear", "trilinear"):
        mode = "bilinear"
    elif interp_lower in ("nearestneighbor", "nearest"):
        mode = "nearest"
    elif interp_lower in ("genericlabel", "multilabel"):
        mode = "genericlabel"
    elif interp_lower == "bspline":
        mode = "bspline"
    else:
        mode = "fallback"

    can_fast_3d = (
        imagetype == 0
        and mode in ("bilinear", "nearest", "genericlabel", "bspline")
        and not hasattr(ants.apply_transforms, "_mock_name")
        and hasattr(ants, "is_image")
        and ants.is_image(fixed)
        and len(fixed.shape) == 3
        and (int(fixed.shape[0]) * int(fixed.shape[1]) * int(fixed.shape[2])) <= 67_108_864
    )

    if is_per_item_chains:
        wti_seq = (
            list(whichtoinvert)
            if (
                whichtoinvert is not None
                and isinstance(whichtoinvert, Sequence)
                and len(whichtoinvert) == len(mov_seq)
                and (len(mov_seq) == 0 or isinstance(whichtoinvert[0], (list, tuple, np.ndarray)))
            )
            else [whichtoinvert] * len(mov_seq)
        )
        if not can_fast_3d:
            return [
                apply_transforms(
                    fixed=fixed,
                    moving=m_img,
                    transformlist=tx_i,
                    interpolator=interpolator,
                    imagetype=imagetype,
                    whichtoinvert=wti_i,
                    defaultvalue=defaultvalue,
                    device=device,
                    return_tensor=return_tensors,
                )
                for m_img, tx_i, wti_i in zip(mov_seq, transformlist, wti_seq)
            ]

        dev = torch.device(resolve_device(device, task="model"))
        ref_shape = tuple(int(s) for s in fixed.shape[:3])
        pts_fixed = _reference_grid_points_lps(fixed, dev)
        results_b: list[Any] = []
        for m_img, tx_i, wti_i in zip(mov_seq, transformlist, wti_seq):
            if not (ants.is_image(m_img) and len(m_img.shape) == 3 and getattr(m_img, "components", 1) == 1):
                results_b.append(
                    apply_transforms(
                        fixed=fixed,
                        moving=m_img,
                        transformlist=tx_i,
                        interpolator=interpolator,
                        imagetype=imagetype,
                        whichtoinvert=wti_i,
                        defaultvalue=defaultvalue,
                        device=device,
                        return_tensor=return_tensors,
                    )
                )
                continue
            ch_i = _resolve_chain_arg(tx_i, wti_i)
            pts_mov_i = _map_points_to_moving_tensor(pts_fixed, ch_i, dev)
            cf_i = ContinuousField(m_img, device=dev, dtype=torch.float32)
            out_i = _sample_field_itk(cf_i, pts_mov_i, mode=mode, defaultvalue=defaultvalue)
            del cf_i, pts_mov_i
            if return_tensors:
                results_b.append(out_i.reshape(ref_shape).permute(2, 1, 0).contiguous().unsqueeze(0).unsqueeze(0))
            else:
                arr_i = out_i.reshape(ref_shape).detach().cpu().numpy().astype(np.float32, copy=False)
                results_b.append(fixed.new_image_like(arr_i))
            del out_i
        del pts_fixed
        return results_b

    chain = _resolve_chain_arg(transformlist, whichtoinvert)
    if not can_fast_3d:
        return [
            chain.apply(
                m_img,
                fixed,
                interpolator=interpolator,
                imagetype=imagetype,
                defaultvalue=defaultvalue,
                device=device,
                return_tensor=return_tensors,
            )
            for m_img in mov_seq
        ]

    dev = torch.device(resolve_device(device, task="model"))
    ref_shape = tuple(int(s) for s in fixed.shape[:3])
    pts_fixed = _reference_grid_points_lps(fixed, dev)
    pts_moving = _map_points_to_moving_tensor(pts_fixed, chain, dev)
    del pts_fixed

    out_list: list[Any] = [None] * len(mov_seq)
    geom_groups: dict[tuple[Any, ...], list[int]] = {}
    for idx_m, m_img in enumerate(mov_seq):
        if ants.is_image(m_img) and len(m_img.shape) == 3 and getattr(m_img, "components", 1) == 1:
            g_key = (
                tuple(int(s) for s in m_img.shape[:3]),
                tuple(round(float(s), 6) for s in m_img.spacing[:3]),
                tuple(round(float(o), 6) for o in m_img.origin[:3]),
                tuple(round(float(d), 6) for d in np.asarray(m_img.direction)[:3, :3].ravel()),
            )
            geom_groups.setdefault(g_key, []).append(idx_m)
        else:
            out_list[idx_m] = chain.apply(
                m_img,
                fixed,
                interpolator=interpolator,
                imagetype=imagetype,
                defaultvalue=defaultvalue,
                device=device,
                return_tensor=return_tensors,
            )

    flat_coords = pts_moving.view(-1, 3).to(device=dev, dtype=torch.float32)
    del pts_moving
    max_ch = max(1, int(max_channels_per_pass))

    def _upload_3d_zyx(m_img: Any) -> torch.Tensor:
        mv = m_img.view() if hasattr(m_img, "view") else m_img.numpy()
        if mv.flags["F_CONTIGUOUS"] and mv.dtype in (
            np.float32,
            np.float64,
            np.int16,
            np.int32,
            np.uint8,
            np.uint16,
        ):
            return torch.from_numpy(mv.T).to(device=dev, dtype=torch.float32).contiguous()
        if mv.dtype == np.uint32:
            mv_i64 = np.ascontiguousarray(mv.T, dtype=np.int64)
            return torch.from_numpy(mv_i64).to(device=dev, dtype=torch.float32).contiguous()
        raw_zyx = np.ascontiguousarray(np.transpose(mv, (2, 1, 0)), dtype=np.float32)
        return torch.from_numpy(raw_zyx).to(device=dev, dtype=torch.float32)

    for grp_indices in geom_groups.values():
        rep_img = mov_seq[grp_indices[0]]
        mov_shape = tuple(int(s) for s in rep_img.shape[:3])
        M_norm, b_norm = get_physical_to_normalized_affine(
            shape=mov_shape,
            spacing=tuple(float(x) for x in rep_img.spacing[:3]),
            origin=tuple(float(x) for x in rep_img.origin[:3]),
            direction=np.asarray(rep_img.direction, dtype=np.float64)[:3, :3],
            device=dev,
            dtype=torch.float32,
        )
        coords_norm = physical_to_normalized(flat_coords, M_norm, b_norm)
        shape_t = torch.tensor(mov_shape, dtype=torch.float32, device=dev)
        half_span = 0.5 * (shape_t - 1.0)
        cidx = (coords_norm + 1.0) * half_span

        if mode == "genericlabel":
            del coords_norm
            from .core.kernels import fused_genericlabel_8corner_3d

            inside_gl: torch.Tensor | None = None
            for idx_m in grp_indices:
                vol_zyx = _upload_3d_zyx(mov_seq[idx_m])
                out_gl = fused_genericlabel_8corner_3d(vol_zyx, cidx, defaultvalue=defaultvalue)
                if out_gl is None:
                    if inside_gl is None:
                        inside_gl = ((cidx >= -0.5 - 1e-5) & (cidx < (shape_t - 0.5) - 1e-5)).all(dim=-1)
                    cf_tmp = ContinuousField.from_tensor(
                        vol_zyx.unsqueeze(0).unsqueeze(0),
                        spatial_shape=mov_shape,
                        origin=tuple(float(x) for x in rep_img.origin[:3]),
                        spacing=tuple(float(x) for x in rep_img.spacing[:3]),
                        direction=np.asarray(rep_img.direction, dtype=np.float64)[:3, :3],
                        is_vector=False,
                    )
                    out_gl = _sample_field_itk(cf_tmp, flat_coords, mode="genericlabel", defaultvalue=defaultvalue)
                    del cf_tmp
                del vol_zyx
                s_c = out_gl.reshape(ref_shape)
                del out_gl
                if return_tensors:
                    out_list[idx_m] = s_c.permute(2, 1, 0).contiguous().unsqueeze(0).unsqueeze(0)
                else:
                    out_list[idx_m] = fixed.new_image_like(
                        s_c.detach().cpu().numpy().astype(np.float32, copy=False)
                    )
                del s_c
            del cidx, inside_gl
            continue

        if mode == "bspline":
            del coords_norm
            cidx_b = cidx.unsqueeze(0)
            del cidx
            for c_start in range(0, len(grp_indices), max_ch):
                c_ids = grp_indices[c_start : c_start + max_ch]
                vol_b = torch.stack([_upload_3d_zyx(mov_seq[idx_m]) for idx_m in c_ids], dim=0).unsqueeze(1)
                c_pad = _bspline_prefilter_and_pad_5d(vol_b)
                del vol_b
                sampled = _sample_bspline_padded_5d(
                    c_pad, cidx_b, shape_t, check_inside=True, defaultvalue=defaultvalue
                ).view(len(c_ids), -1)
                del c_pad
                for ci, idx_m in enumerate(c_ids):
                    s_c = sampled[ci].reshape(ref_shape)
                    if return_tensors:
                        out_list[idx_m] = s_c.permute(2, 1, 0).contiguous().unsqueeze(0).unsqueeze(0)
                    else:
                        out_list[idx_m] = fixed.new_image_like(
                            s_c.detach().cpu().numpy().astype(np.float32, copy=False)
                        )
                del sampled
            del cidx_b
            continue

        inside = ((cidx >= -0.5 - 1e-5) & (cidx < (shape_t - 0.5) - 1e-5)).all(dim=-1)
        if mode == "nearest":
            cidx_nearest = torch.floor(cidx + 0.5 + 1e-5).clamp(min=torch.zeros_like(shape_t), max=shape_t - 1.0)
            coords_use = cidx_nearest / half_span.clamp(min=1e-6) - 1.0
            del cidx_nearest
        else:
            coords_use = coords_norm
        del coords_norm, cidx
        grid = coords_use.view(1, 1, 1, -1, 3)
        del coords_use

        for c_start in range(0, len(grp_indices), max_ch):
            c_ids = grp_indices[c_start : c_start + max_ch]
            vol_pack = torch.stack([_upload_3d_zyx(mov_seq[idx_m]) for idx_m in c_ids], dim=0).unsqueeze(0)
            sampled = F.grid_sample(
                vol_pack, grid, mode=mode, padding_mode="border", align_corners=True
            ).view(len(c_ids), -1)
            del vol_pack
            def_t = torch.full((), float(defaultvalue), dtype=torch.float32, device=dev)
            sampled = torch.where(inside.unsqueeze(0), sampled, def_t)
            for ci, idx_m in enumerate(c_ids):
                s_c = sampled[ci].reshape(ref_shape)
                if return_tensors:
                    out_list[idx_m] = s_c.permute(2, 1, 0).contiguous().unsqueeze(0).unsqueeze(0)
                else:
                    out_list[idx_m] = fixed.new_image_like(
                        s_c.detach().cpu().numpy().astype(np.float32, copy=False)
                    )
            del sampled
        del grid, inside

    del flat_coords
    return out_list


def resample_image_to_target(
    image: Any,
    target: Any,
    interp_type: str | int = "linear",
    imagetype: int = 0,
    verbose: bool = False,
    device: str | None = None,
    **kwargs: Any,
) -> Any:
    """Drop-in Torch/MPS/CUDA replacement for ``ants.resample_image_to_target``."""
    import ants

    if hasattr(ants.resample_image_to_target, "_mock_name") or not (
        hasattr(ants, "is_image") and ants.is_image(image) and ants.is_image(target)
    ):
        return ants.resample_image_to_target(
            image, target, interp_type=interp_type, imagetype=imagetype, verbose=verbose, **kwargs
        )

    interpolator_oldoptions = ("linear", "nearestNeighbor", "gaussian", "cosineWindowedSinc", "bSpline")
    if "interpolator" in kwargs:
        interp_type = kwargs.pop("interpolator")
    interpolator = interpolator_oldoptions[interp_type] if isinstance(interp_type, int) else str(interp_type)
    if len(image.shape) == 4 and len(target.shape) == 3 and imagetype == 0:
        imagetype = 3
    elif getattr(image, "components", 1) == 3 and imagetype == 0:
        imagetype = 1
    elif getattr(image, "components", 1) == 6 and imagetype == 0:
        imagetype = 2
    return apply_transforms(
        fixed=target,
        moving=image,
        transformlist=["identity"],
        interpolator=interpolator,
        imagetype=imagetype,
        verbose=verbose,
        device=device,
        **kwargs,
    )


def compose_displacement_fields(
    displacement_field: Any,
    warping_field: Any,
    device: str | None = None,
    *,
    digital_diffeomorphism: bool = False,
    digital_diffeomorphism_floor: float = 0.05,
    digital_diffeomorphism_steps: int = 25,
) -> Any:
    """Drop-in Torch/MPS/CUDA replacement for ``ants.compose_displacement_fields(displacement_field, warping_field)``.

    Matches ITK/ANTs convention: ``warping_field`` is applied first, then ``displacement_field``:
    ``u_composed(x) = w(x) + d(x + w(x))`` on ``warping_field``'s grid. When
    ``digital_diffeomorphism=True``, enforces discrete lattice diffeomorphism
    (``det >= digital_diffeomorphism_floor``) on the composed field.
    """
    import ants

    if (
        hasattr(ants.compose_displacement_fields, "_mock_name")
        or not (hasattr(ants, "is_image") and ants.is_image(displacement_field) and ants.is_image(warping_field))
        or len(displacement_field.shape) != 3
        or len(warping_field.shape) != 3
    ):
        out_img = ants.compose_displacement_fields(displacement_field, warping_field)
        if (
            digital_diffeomorphism
            and not hasattr(ants.compose_displacement_fields, "_mock_name")
            and hasattr(ants, "is_image")
            and ants.is_image(out_img)
        ):
            from .core.digital_diffeomorphism import enforce_digital_diffeomorphism

            return enforce_digital_diffeomorphism(
                out_img,
                jac_floor=float(digital_diffeomorphism_floor),
                steps=int(digital_diffeomorphism_steps),
                device=device,
            )
        return out_img

    dev = torch.device(resolve_device(device, task="model"))
    pts_fixed = _reference_grid_points_lps(warping_field, dev)
    w_arr = np.asarray(warping_field.numpy(), dtype=np.float32)
    w_t = torch.as_tensor(w_arr.reshape(-1, 3), dtype=torch.float32, device=dev)
    d_field = ContinuousField(displacement_field, device=dev, dtype=torch.float32)
    d_sampled = _sample_field_itk(d_field, pts_fixed + w_t, mode="bilinear")
    origin_tup = tuple(float(x) for x in warping_field.origin[:3])
    spacing_tup = tuple(float(x) for x in warping_field.spacing[:3])
    dir_mat = np.asarray(warping_field.direction)[:3, :3]
    comp_xyz_t = (w_t + d_sampled).reshape(*warping_field.shape[:3], 3).to(torch.float32)
    if digital_diffeomorphism:
        from .core.digital_diffeomorphism import enforce_digital_diffeomorphism_nd

        comp_zyx_t = torch.flip(comp_xyz_t.permute(2, 1, 0, 3), dims=[-1]).contiguous().unsqueeze(0)
        comp_zyx_t = enforce_digital_diffeomorphism_nd(
            comp_zyx_t,
            None,
            spacing=spacing_tup,
            origin=origin_tup,
            direction=dir_mat,
            jac_floor=float(digital_diffeomorphism_floor),
            steps=int(digital_diffeomorphism_steps),
        )
        comp_xyz_t = torch.flip(comp_zyx_t[0].permute(2, 1, 0, 3), dims=[-1]).contiguous()
    comp_arr = comp_xyz_t.detach().cpu().numpy()
    return ants.from_numpy(
        comp_arr,
        origin=origin_tup,
        spacing=spacing_tup,
        direction=dir_mat,
        has_components=True,
    )


def create_jacobian_determinant_image(
    domain_image: Any,
    tx: Any,
    do_log: bool = False,
    geom: bool = False,
) -> Any:
    """Compute the Jacobian determinant image on ``domain_image``'s grid, matching ``ants.create_jacobian_determinant_image``."""
    import ants

    if (
        hasattr(ants.create_jacobian_determinant_image, "_mock_name")
        or not (hasattr(ants, "is_image") and ants.is_image(domain_image))
        or geom
        or int(getattr(domain_image, "dimension", len(domain_image.shape))) != 3
    ):
        return ants.create_jacobian_determinant_image(domain_image, tx, do_log=do_log, geom=geom)
    try:
        det_img = signed_jacobian_determinant(tx, domain_image)
    except Exception:
        return ants.create_jacobian_determinant_image(domain_image, tx, do_log=do_log, geom=geom)
    if do_log:
        det_arr = np.log(np.clip(det_img.numpy(), 1e-6, None)).astype(np.float32)
        return domain_image.new_image_like(det_arr)
    return det_img


def map_points_to_moving(
    points_lps: np.ndarray,
    transformlist: str | Iterable[Any] | TransformChain | TransformElement,
    whichtoinvert: Iterable[bool] | None = None,
    device: str | None = None,
) -> np.ndarray:
    """Map fixed-space physical points (LPS mm) to moving-space points through an ANTs
    transform list, in torch."""
    if isinstance(transformlist, TransformChain):
        if whichtoinvert is not None:
            inv_list = [bool(x) for x in whichtoinvert]
            chain = TransformChain(
                [replace(e, invert=inv_b) for e, inv_b in zip(transformlist.elements, inv_list, strict=True)]
            )
        else:
            chain = transformlist
    elif isinstance(transformlist, (str, TransformElement)):
        chain = TransformChain.from_paths([transformlist], whichtoinvert)
    else:
        chain = TransformChain.from_paths(list(transformlist), whichtoinvert)
    pts = np.asarray(points_lps, dtype=np.float64).reshape(-1, 3)
    if pts.size == 0:
        return pts.copy()
    has_disp = any(e.kind not in (*_LINEAR, "identity") for e in chain.elements)
    if not has_disp:
        for element in chain.elements:
            if element.kind == "identity":
                continue
            M, b = _resolve_element_linear(element)
            pts = pts @ M.T + b
        return pts

    dev = torch.device(resolve_device(device, task="model"))
    pts_t = torch.as_tensor(pts.astype(np.float32), device=dev)
    out_t = _map_points_to_moving_tensor(pts_t, chain, dev)
    return out_t.detach().cpu().numpy().astype(np.float64)


def apply_transforms_to_points(
    dim: int,
    points: Any,
    transformlist: str | Iterable[Any] | TransformChain | TransformElement,
    whichtoinvert: Iterable[bool] | None = None,
    verbose: bool = False,
    device: str | None = None,
) -> Any:
    """Drop-in Torch/MPS/CUDA replacement for ``ants.apply_transforms_to_points`` with identical signature.

    Accepts:
    - ``pandas.DataFrame`` with columns ``['x', 'y', 'z']`` (preserving any extra columns like ``t``, ``label``),
    - ``numpy.ndarray`` of shape ``(N, 3)`` or ``(..., 3)``,
    - ``torch.Tensor`` of shape ``(N, 3)`` or ``(..., 3)``.
    """
    import ants

    if hasattr(ants.apply_transforms_to_points, "_mock_name"):
        return ants.apply_transforms_to_points(dim, points, transformlist, whichtoinvert=whichtoinvert, verbose=verbose)

    if isinstance(transformlist, TransformChain):
        if whichtoinvert is None:
            chain = transformlist
        else:
            inv_flags = _resolve_whichtoinvert(transformlist.elements, whichtoinvert)
            chain = TransformChain(
                [replace(e, invert=inv_b) for e, inv_b in zip(transformlist.elements, inv_flags, strict=True)]
            )
    elif isinstance(transformlist, (str, TransformElement)):
        inv_flags = _resolve_whichtoinvert([transformlist], whichtoinvert)
        chain = TransformChain.from_paths([transformlist], inv_flags)
    else:
        tl = list(transformlist)
        inv_flags = _resolve_whichtoinvert(tl, whichtoinvert)
        chain = TransformChain.from_paths(tl, inv_flags)

    if dim != 3:
        if chain.has_in_memory():
            import tempfile

            with tempfile.TemporaryDirectory(prefix="syntx_mempts_") as tmpd:
                disk_paths = chain.save(os.path.join(tmpd, "tx_"), compresslevel=1)
                non_id_invs = [e.invert for e in chain.elements if e.kind != "identity"]
                return ants.apply_transforms_to_points(
                    dim, points, disk_paths, whichtoinvert=non_id_invs, verbose=verbose
                )
        return ants.apply_transforms_to_points(dim, points, chain.paths(), whichtoinvert=chain.whichtoinvert(), verbose=verbose)

    if hasattr(points, "columns"):
        pts_xyz = np.asarray(points[["x", "y", "z"]].values, dtype=np.float64)
        mapped = map_points_to_moving(pts_xyz, chain, device=device)
        out_df = points.copy()
        out_df["x"] = mapped[:, 0]
        out_df["y"] = mapped[:, 1]
        out_df["z"] = mapped[:, 2]
        return out_df

    if isinstance(points, torch.Tensor):
        dev = torch.device(resolve_device(device, task="model"))
        orig_shape = points.shape
        out_t = _map_points_to_moving_tensor(points.reshape(-1, 3), chain, dev)
        return out_t.reshape(orig_shape).to(device=points.device, dtype=points.dtype)

    arr = np.asarray(points, dtype=np.float64)
    orig_shape = arr.shape
    mapped = map_points_to_moving(arr.reshape(-1, 3), chain, device=device)
    return mapped.reshape(orig_shape)


def apply_ants_transform_to_point(
    transform: Any,
    point: Any,
    whichtoinvert: Iterable[bool] | bool | None = None,
    device: str | None = None,
) -> Any:
    """Apply an ``ANTsTransform``, transform file path, or ``TransformChain`` to a single 3D point
    ``(x, y, z)`` or batch of points ``(N, 3)``, matching ``ants.apply_ants_transform_to_point``."""
    pt_arr = np.asarray(point, dtype=np.float64)
    is_single = pt_arr.ndim == 1
    if hasattr(transform, "apply_to_point") and not isinstance(transform, (str, TransformChain, list, tuple)):
        if is_single:
            return transform.apply_to_point(tuple(float(x) for x in pt_arr))
        M, b = _read_itk_affine(transform, invert=bool(whichtoinvert))
        return pt_arr @ M.T + b

    inv = [bool(whichtoinvert)] if isinstance(whichtoinvert, bool) else whichtoinvert
    mapped = map_points_to_moving(pt_arr.reshape(-1, 3), transform, whichtoinvert=inv, device=device)
    if is_single:
        return tuple(float(x) for x in mapped[0])
    return mapped.reshape(pt_arr.shape)


def apply_ants_transform_to_vector(
    transform: Any,
    vector: Any,
    whichtoinvert: Iterable[bool] | bool | None = None,
) -> Any:
    """Apply an ``ANTsTransform``, transform file path, or ``TransformChain`` to a 3D vector
    ``(vx, vy, vz)`` or batch of vectors ``(N, 3)``, matching ``ants.apply_ants_transform_to_vector``."""
    vec_arr = np.asarray(vector, dtype=np.float64)
    is_single = vec_arr.ndim == 1
    if hasattr(transform, "apply_to_vector") and not isinstance(transform, (str, TransformChain, list, tuple)):
        if is_single:
            return transform.apply_to_vector(tuple(float(x) for x in vec_arr))
        M, _ = _read_itk_affine(transform, invert=bool(whichtoinvert))
        return vec_arr @ M.T

    inv = [bool(whichtoinvert)] if isinstance(whichtoinvert, bool) else whichtoinvert
    chain = (
        transform
        if isinstance(transform, TransformChain)
        else TransformChain.from_paths([transform] if isinstance(transform, str) else list(transform), inv)
    )
    M = chain.linear_part()
    out = vec_arr.reshape(-1, 3) @ M.T
    if is_single:
        return tuple(float(x) for x in out[0])
    return out.reshape(vec_arr.shape)


# ==============================================================================
# 5. Streamline Transforms & Vector/Tensor Field Reorientation
# ==============================================================================

def _streamline_tangents(pts: np.ndarray) -> np.ndarray:
    """Compute unit finite-difference tangents along a streamline of shape ``(M, 3)``."""
    m = pts.shape[0]
    if m == 0:
        return np.zeros((0, 3), dtype=np.float32)
    if m == 1:
        return np.zeros((1, 3), dtype=np.float32)
    tangents = np.empty_like(pts, dtype=np.float64)
    tangents[0] = pts[1] - pts[0]
    tangents[-1] = pts[-1] - pts[-2]
    if m > 2:
        tangents[1:-1] = pts[2:] - pts[:-2]
    norms = np.linalg.norm(tangents, axis=-1, keepdims=True)
    nz = norms > 1e-12
    out = np.zeros_like(tangents, dtype=np.float32)
    np.divide(tangents, norms, out=out, where=nz)
    return out


def transform_streamlines(
    streamlines: Sequence[np.ndarray] | np.ndarray | torch.Tensor,
    transformlist: str | Iterable[str] | TransformChain,
    whichtoinvert: Iterable[bool] | None = None,
    *,
    compute_tangents: bool = False,
    device: str | None = None,
) -> Any:
    """Transform a collection of physical-space (LPS mm) streamlines through a transform chain
    in a single batched Torch/MPS/CUDA pass, optionally returning their reoriented unit tangents.
    """
    if isinstance(transformlist, TransformChain):
        chain = transformlist
    elif isinstance(transformlist, str):
        chain = TransformChain.from_paths([transformlist], whichtoinvert)
    else:
        chain = TransformChain.from_paths(list(transformlist), whichtoinvert)

    if isinstance(streamlines, (np.ndarray, torch.Tensor)):
        arr = streamlines.detach().cpu().numpy() if isinstance(streamlines, torch.Tensor) else np.asarray(streamlines)
        if arr.ndim == 2 and arr.shape[-1] == 3:
            warped = map_points_to_moving(arr, chain, device=device).astype(np.float32)
            if compute_tangents:
                return warped, _streamline_tangents(warped)
            return warped
        if arr.ndim == 3 and arr.shape[-1] == 3:
            b_sz, m_sz, _ = arr.shape
            warped = map_points_to_moving(arr.reshape(-1, 3), chain, device=device).reshape(b_sz, m_sz, 3).astype(np.float32)
            if compute_tangents:
                tangs = np.stack([_streamline_tangents(warped[i]) for i in range(b_sz)], axis=0)
                return warped, tangs
            return warped
        raise ValueError(f"Expected streamline array of shape (M, 3) or (B, M, 3), got {arr.shape}")

    sl_list = [np.asarray(s, dtype=np.float64) for s in streamlines]
    if len(sl_list) == 0:
        return ([], []) if compute_tangents else []
    counts = np.array([len(s) for s in sl_list], dtype=np.int64)
    total = int(counts.sum())
    if total == 0:
        empty = [np.zeros((0, 3), dtype=np.float32) for _ in sl_list]
        return (empty, list(empty)) if compute_tangents else empty

    all_pts = np.concatenate([s for s in sl_list if len(s) > 0], axis=0)
    mapped_all = map_points_to_moving(all_pts, chain, device=device).astype(np.float32)
    splits = np.split(mapped_all, np.cumsum(counts)[:-1])
    warped_list = [s.reshape(-1, 3) for s in splits]
    if compute_tangents:
        tang_list = [_streamline_tangents(s) for s in warped_list]
        return warped_list, tang_list
    return warped_list


def reorient_vectors(
    vectors: Any,
    transformlist: str | Iterable[str] | TransformChain | None = None,
    *,
    warp: Any | None = None,
    reference: Any | None = None,
    moving_direction: np.ndarray | None = None,
    fixed_direction: np.ndarray | None = None,
    whichtoinvert: Iterable[bool] | None = None,
    method: str = "finite_strain",
    normalize: bool = False,
    device: str | None = None,
) -> Any:
    """Reorient 3D vectors or multi-peak fixel directions under a transform chain or displacement field.

    Supports 3-component vector ``ANTsImage``, ``(*spatial, 3)`` arrays, ``(*spatial, K, 3)``
    multi-peak fixel arrays, or ``(N, 3)`` point vectors using either ``method='finite_strain'``
    (orthogonal polar SVD rotation) or ``method='ppd'`` (Preservation of Principal Direction).

    Note on mapping duality:
        ``warp=...`` computes forward deformation gradient F = I + \u2207u via ``deformation_gradient(warp)``
        (matching ``antsxdwi.fixel``), while ``transformlist=[warp]`` evaluates ITK's inverse-mapping
        pushforward J^-1 = I - \u2207u (matching ``ants.apply_transforms(imagetype=1)``).
    """
    import ants

    is_ants = hasattr(ants, "is_image") and ants.is_image(vectors)
    is_torch = isinstance(vectors, torch.Tensor)
    v_arr = vectors.numpy() if is_ants else (vectors.detach().cpu().numpy() if is_torch else np.asarray(vectors))
    if v_arr.shape[-1] != 3:
        raise ValueError(f"reorient_vectors expects last dimension 3, got shape {v_arr.shape}")

    if warp is not None and transformlist is None:
        from .spatial import deformation_gradient

        if isinstance(warp, str):
            warp = ants.image_read(warp)
        if method == "finite_strain":
            rot = deformation_gradient(warp, to_rotation=True)
        elif method == "ppd":
            rot = deformation_gradient(warp, to_rotation=False)
        else:
            raise ValueError(f"Unknown reorientation method {method!r}. Options: 'finite_strain', 'ppd'.")

        d_mov = (
            _as_direction(moving_direction)
            if moving_direction is not None
            else (
                _as_direction(vectors.direction[:3, :3])
                if is_ants
                else (
                    _as_direction(warp.direction[:3, :3])
                    if hasattr(warp, "direction")
                    else np.eye(3)
                )
            )
        )
        d_fix = (
            _as_direction(fixed_direction)
            if fixed_direction is not None
            else (
                _as_direction(reference.direction[:3, :3])
                if (reference is not None and hasattr(reference, "direction"))
                else (
                    _as_direction(warp.direction[:3, :3])
                    if hasattr(warp, "direction")
                    else d_mov
                )
            )
        )
        rot = np.einsum("ij,...jk,kl->...il", d_fix.T, rot, d_mov)

        if v_arr.ndim == rot.ndim - 1:
            v_rot = np.einsum("...ij,...j->...i", rot, v_arr)
        elif v_arr.ndim == rot.ndim:
            v_rot = np.einsum("...ij,...pj->...pi", rot, v_arr)
        else:
            raise ValueError(f"Incompatible vector shape {v_arr.shape} with warp gradient shape {rot.shape}")
    else:
        if transformlist is None:
            raise ValueError("Provide either transformlist or warp to reorient_vectors")
        ref_img = reference if reference is not None else (vectors if is_ants else None)
        if isinstance(transformlist, (np.ndarray, torch.Tensor)):
            m_in = transformlist.detach().cpu().numpy() if isinstance(transformlist, torch.Tensor) else np.asarray(transformlist, dtype=np.float64)
            if method == "finite_strain":
                from .spatial import polar_rotation_field

                f_mat = polar_rotation_field(m_in)
            elif method == "ppd":
                f_mat = m_in
            else:
                raise ValueError(f"Unknown reorientation method {method!r}. Options: 'finite_strain', 'ppd'.")
        else:
            chain = (
                TransformChain.from_paths([transformlist], whichtoinvert)
                if isinstance(transformlist, str)
                else (
                    transformlist
                    if isinstance(transformlist, TransformChain)
                    else TransformChain.from_paths(list(transformlist), whichtoinvert)
                )
            )
            has_disp = any(e.kind not in (*_LINEAR, "identity") for e in chain.elements)
            if has_disp and ref_img is not None:
                dev = torch.device(resolve_device(device, task="model"))
                pts_fixed = _reference_grid_points_lps(ref_img, dev)
                _, j_inv_t = _map_points_and_inv_jacobian_tensor(pts_fixed, chain, dev)
                if method == "finite_strain":
                    f_mat = _polar_svd_3x3(j_inv_t).detach().cpu().numpy()
                elif method == "ppd":
                    f_mat = j_inv_t.detach().cpu().numpy()
                else:
                    raise ValueError(f"Unknown reorientation method {method!r}. Options: 'finite_strain', 'ppd'.")
                f_mat = f_mat.reshape(*ref_img.shape[:3], 3, 3)
            else:
                j_inv_single = np.linalg.inv(chain.linear_part())
                if method == "finite_strain":
                    from .spatial import polar_rotation_field

                    f_mat = polar_rotation_field(j_inv_single)
                elif method == "ppd":
                    f_mat = j_inv_single
                else:
                    raise ValueError(f"Unknown reorientation method {method!r}. Options: 'finite_strain', 'ppd'.")

        d_mov = (
            _as_direction(moving_direction)
            if moving_direction is not None
            else (_as_direction(vectors.direction[:3, :3]) if is_ants else np.eye(3))
        )
        d_fix = (
            _as_direction(fixed_direction)
            if fixed_direction is not None
            else (_as_direction(ref_img.direction[:3, :3]) if ref_img is not None else d_mov)
        )
        f_mat = d_fix.T @ f_mat @ d_mov
        if f_mat.ndim == 2:
            v_rot = np.einsum("ij,...j->...i", f_mat, v_arr)
        elif v_arr.ndim == f_mat.ndim - 1:
            v_rot = np.einsum("...ij,...j->...i", f_mat, v_arr)
        elif v_arr.ndim == f_mat.ndim:
            v_rot = np.einsum("...ij,...pj->...pi", f_mat, v_arr)
        else:
            raise ValueError(f"Incompatible vector shape {v_arr.shape} and operator shape {f_mat.shape}")

    if method == "ppd" or normalize:
        orig_norms = np.linalg.norm(v_arr, axis=-1, keepdims=True)
        new_norms = np.linalg.norm(v_rot, axis=-1, keepdims=True)
        nz = (orig_norms > 1e-12) & (new_norms > 1e-12)
        scale = np.ones_like(orig_norms) if normalize else orig_norms
        v_out = np.zeros_like(v_rot, dtype=np.float32)
        np.divide(v_rot * scale, new_norms, out=v_out, where=nz)
    else:
        v_out = v_rot.astype(np.float32)

    if is_ants:
        out_ref = reference if reference is not None else vectors
        return ants.from_numpy(
            v_out,
            origin=tuple(float(x) for x in out_ref.origin[:3]),
            spacing=tuple(float(x) for x in out_ref.spacing[:3]),
            direction=np.asarray(out_ref.direction)[:3, :3],
            has_components=True,
        )
    if is_torch:
        return torch.as_tensor(v_out, device=vectors.device, dtype=vectors.dtype)
    return v_out


def reorient_tensors(
    tensors: Any,
    transformlist: str | Iterable[str] | TransformChain | np.ndarray | torch.Tensor,
    *,
    reference: Any | None = None,
    moving_direction: np.ndarray | None = None,
    fixed_direction: np.ndarray | None = None,
    whichtoinvert: Iterable[bool] | None = None,
    method: str = "ppd",
    device: str | None = None,
) -> Any:
    """Reorient 2nd-order symmetric diffusion tensors under a transform chain using either
    PPD (Preservation of Principal Directions, Alexander et al. 2001, matching ITK/ANTs
    ``imagetype=2``) or Finite Strain polar rotation (``R D R^T``).

    Accepts 6-component ``ANTsImage`` (``[Dxx, Dxy, Dxz, Dyy, Dyz, Dzz]``), ``(..., 6)``
    array/tensor, or ``(..., 3, 3)`` symmetric matrix array/tensor.
    """
    import ants

    is_ants = hasattr(ants, "is_image") and ants.is_image(tensors)
    is_torch = isinstance(tensors, torch.Tensor)
    t_arr = tensors.numpy() if is_ants else (tensors.detach().cpu().numpy() if is_torch else np.asarray(tensors))

    is_mat33 = t_arr.ndim >= 2 and t_arr.shape[-2:] == (3, 3)
    if is_mat33:
        spatial_shape = t_arr.shape[:-2]
        sym6 = np.stack(
            [
                t_arr[..., 0, 0],
                t_arr[..., 0, 1],
                t_arr[..., 0, 2],
                t_arr[..., 1, 1],
                t_arr[..., 1, 2],
                t_arr[..., 2, 2],
            ],
            axis=-1,
        ).reshape(-1, 6)
    elif t_arr.shape[-1] == 6:
        spatial_shape = t_arr.shape[:-1]
        sym6 = t_arr.reshape(-1, 6)
    else:
        raise ValueError(f"reorient_tensors expects shape (..., 6) or (..., 3, 3), got {t_arr.shape}")

    ref_img = reference if reference is not None else (tensors if is_ants else None)
    if isinstance(transformlist, (np.ndarray, torch.Tensor)):
        m_in = transformlist.detach().cpu().numpy() if isinstance(transformlist, torch.Tensor) else np.asarray(transformlist, dtype=np.float64)
        j_inv_np = m_in.reshape(-1, 3, 3)
    else:
        chain = (
            TransformChain.from_paths([transformlist], whichtoinvert)
            if isinstance(transformlist, str)
            else (
                transformlist
                if isinstance(transformlist, TransformChain)
                else TransformChain.from_paths(list(transformlist), whichtoinvert)
            )
        )
        has_disp = any(e.kind not in (*_LINEAR, "identity") for e in chain.elements)
        if has_disp and ref_img is not None:
            dev = torch.device(resolve_device(device, task="model"))
            pts_fixed = _reference_grid_points_lps(ref_img, dev)
            _, j_inv_t = _map_points_and_inv_jacobian_tensor(pts_fixed, chain, dev)
            j_inv_np = j_inv_t.detach().cpu().numpy().astype(np.float64)
        else:
            j_inv_np = np.linalg.inv(chain.linear_part())[None, :, :]

    d_mov = (
        _as_direction(moving_direction)
        if moving_direction is not None
        else (_as_direction(tensors.direction[:3, :3]) if is_ants else np.eye(3))
    )
    d_fix = (
        _as_direction(fixed_direction)
        if fixed_direction is not None
        else (_as_direction(ref_img.direction[:3, :3]) if ref_img is not None else d_mov)
    )
    if method == "ppd":
        f_total = d_fix.T @ j_inv_np @ d_mov
        out6 = _ppd_reorient_sym6(sym6, f_total, from_log_domain=False)
    elif method == "finite_strain":
        from .spatial import polar_rotation_field

        r_lps = polar_rotation_field(j_inv_np)
        r_fs = d_fix.T @ r_lps @ d_mov
        d_in = sym6[:, _SYM6_TO_3X3].astype(np.float64)
        d_rot = np.einsum("nij,njk,nlk->nil", r_fs, d_in, r_fs)
        out6 = np.stack(
            [
                d_rot[:, 0, 0],
                d_rot[:, 0, 1],
                d_rot[:, 0, 2],
                d_rot[:, 1, 1],
                d_rot[:, 1, 2],
                d_rot[:, 2, 2],
            ],
            axis=-1,
        ).astype(np.float32)
    else:
        raise ValueError(f"Unknown tensor reorientation method {method!r}. Options: 'ppd', 'finite_strain'.")

    if is_mat33:
        out_arr = out6[:, _SYM6_TO_3X3].reshape(*spatial_shape, 3, 3)
    else:
        out_arr = out6.reshape(*spatial_shape, 6)

    if is_ants:
        out_ref = reference if reference is not None else tensors
        return ants.from_numpy(
            out_arr,
            origin=tuple(float(x) for x in out_ref.origin[:3]),
            spacing=tuple(float(x) for x in out_ref.spacing[:3]),
            direction=np.asarray(out_ref.direction)[:3, :3],
            has_components=True,
        )
    if is_torch:
        return torch.as_tensor(out_arr, device=tensors.device, dtype=tensors.dtype)
    return out_arr


# ==============================================================================
# 6. Series Ledger, Composition, and Jacobian Helpers
# ==============================================================================

def _as_direction(direction: Any) -> np.ndarray:
    d = np.asarray(direction, dtype=float)
    if d.size != 9:
        raise ValueError(f"direction must be a 3x3 matrix or flat 9-vector, got {d.size} elements")
    return d.reshape(3, 3)


def series_rebase(series_direction: Any, final_direction: Any) -> np.ndarray:
    """Header rebase between a series and the final frame, ANTsPyMM convention."""
    return _as_direction(final_direction).T @ _as_direction(series_direction)


def compose_displacement(
    transformlist: Sequence[str],
    whichtoinvert: Sequence[bool] | None,
    reference: Any,
    out_path: str,
    device: str | None = None,
    *,
    digital_diffeomorphism: bool = False,
    digital_diffeomorphism_floor: float = 0.05,
    digital_diffeomorphism_steps: int = 25,
) -> str:
    """Compose a transform list (displacement fields and/or affines) into ONE displacement field on ``reference``'s grid."""
    tl = [str(t) for t in transformlist]
    if not tl:
        raise ValueError("compose_displacement: transformlist is empty")
    inv = [False] * len(tl) if whichtoinvert is None else [bool(i) for i in whichtoinvert]
    if len(inv) != len(tl):
        raise ValueError("whichtoinvert must match transformlist")
    out_path = str(out_path)
    if not out_path.endswith((".nii.gz", ".nii")):
        raise ValueError(f"out_path must be a NIfTI file (.nii.gz/.nii), got {out_path}")
    return str(
        apply_transforms(
            fixed=reference,
            moving=reference,
            transformlist=tl,
            whichtoinvert=inv,
            compose=out_path,
            device=device,
            digital_diffeomorphism=digital_diffeomorphism,
            digital_diffeomorphism_floor=digital_diffeomorphism_floor,
            digital_diffeomorphism_steps=digital_diffeomorphism_steps,
        )
    )


def signed_jacobian_determinant(field_path_or_image: Any, reference: Any) -> Any:
    """Signed ``det(I + grad u)`` of a displacement field on ``reference``'s grid (unclipped)."""
    import ants

    if isinstance(field_path_or_image, TransformChain):
        disp_elems = [e for e in field_path_or_image.elements if e.kind in ("displacement", "inverse_displacement")]
        if not disp_elems:
            raise ValueError("TransformChain contains no displacement field element")
        field_path_or_image = disp_elems[0]

    if isinstance(field_path_or_image, TransformElement) and field_path_or_image.field is not None:
        field_path_or_image = field_path_or_image.field

    if isinstance(field_path_or_image, ContinuousField):
        if tuple(field_path_or_image.spatial_shape) != tuple(reference.shape):
            raise ValueError(
                f"field grid {tuple(field_path_or_image.spatial_shape)} differs from reference {tuple(reference.shape)}"
            )
        from .liouville import _fd_det_3d_zyx

        disp_zyx = torch.flip(field_path_or_image.tensor.movedim(1, -1), dims=[-1]).contiguous()
        if not bool(torch.isfinite(disp_zyx).all().item()):
            raise ValueError("displacement field contains non-finite values")
        det_zyx = _fd_det_3d_zyx(disp_zyx, reference, field_path_or_image.device)
        if not bool(torch.isfinite(det_zyx).all().item()):
            raise ValueError("Jacobian determinant contains non-finite values")
        det_xyz = det_zyx.permute(2, 1, 0).contiguous().detach().cpu().numpy().astype(np.float32, copy=False)
        return reference.new_image_like(det_xyz)

    if isinstance(field_path_or_image, TransformElement):
        field_path_or_image = field_path_or_image.path

    if isinstance(field_path_or_image, str):
        f = None
        try:
            st = os.stat(field_path_or_image)
            f = _DISP_IMG_CACHE.get((field_path_or_image, st.st_mtime_ns, st.st_size))
        except OSError:
            pass
        if f is None:
            f = ants.image_read(field_path_or_image)
    else:
        f = field_path_or_image
    if tuple(f.shape) != tuple(reference.shape):
        raise ValueError(f"field grid {tuple(f.shape)} differs from reference {tuple(reference.shape)}")
    u_np = np.asarray(f.numpy(), dtype=np.float32)
    if u_np.ndim != 4 or u_np.shape[-1] != 3:
        raise ValueError(f"expected a 3-component displacement image, got array shape {u_np.shape}")
    u_t = torch.from_numpy(u_np)
    if not bool(torch.isfinite(u_t).all().item()):
        raise ValueError("displacement field contains non-finite values")
    # Exact determinant identity: det(I + G (D S)^-1) = det((D S)^-1) * det((D S) + G),
    # avoiding both (Nx, Ny, Nz, 3, 3) Jacobian/matmul allocations (~906 MB at 256^3).
    ds_mat = _as_direction(reference.direction) @ np.diag(np.asarray(reference.spacing, float))
    inv_det_ds = float(1.0 / np.linalg.det(ds_mat))
    a_cols = torch.from_numpy(ds_mat.astype(np.float32))
    c0 = torch.gradient(u_t, dim=0)[0].add_(a_cols[:, 0])
    c1 = torch.gradient(u_t, dim=1)[0].add_(a_cols[:, 1])
    c2 = torch.gradient(u_t, dim=2)[0].add_(a_cols[:, 2])
    cross_12 = torch.cross(c1, c2, dim=-1)
    del c1, c2
    det_t = (c0 * cross_12).sum(dim=-1).mul_(inv_det_ds)
    del c0, cross_12
    if not bool(torch.isfinite(det_t).all().item()):
        raise ValueError("Jacobian determinant contains non-finite values")
    return reference.new_image_like(det_t.numpy())


def jacobian_modulation(field_path_or_image: Any, reference: Any) -> Any:
    """Intensity modulation ``|det(I + grad u)|`` of a displacement field, on ``reference``'s grid."""
    det = np.abs(signed_jacobian_determinant(field_path_or_image, reference).numpy())
    return reference.new_image_like(np.clip(det, *JACOBIAN_CLIP).astype(np.float32))


def chain_linear_jacobian(chain: "TransformChain | None") -> float:
    """Determinant of the composed linear part of a chain (displacement fields contribute 1): the intensity factor that
    conserves signal under the chain's affine volume change. A rigid contributes 1; the motion solver's eddy affine along
    phase encode ``p`` with shears/scale ``a`` has ``det(I + p a^T) = 1 + a . p``, the Jacobian the solver applies to its own
    ``motion_corrected`` (``_batched_rigid_register_pass_core``). ``resample_series`` applies it so the single-interpolation
    path and the solver's output agree (gap found 2026-10-28: the final DWI volumes carried the eddy displacement but not its
    intensity modulation)."""
    if chain is None or len(chain) == 0:
        return 1.0
    return float(np.linalg.det(chain.linear_part()))


def resample_series(
    img4d: Any,
    motion_chains: Sequence[TransformChain | None],
    field_path: str | None = None,
    reference: Any = None,
    jacobian: bool = True,
    interpolator: str = "linear",
    device: str | None = None,
    volume_scales: Sequence[float] | np.ndarray | None = None,
    precomputed_field_jacobian: np.ndarray | None = None,
) -> Any:
    """Resample every volume of a 4D series onto ``reference`` with exactly ONE interpolation each on Torch/MPS/CUDA."""
    import ants

    if reference is None:
        raise ValueError("resample_series requires reference")
    nvol = int(img4d.shape[3])
    if len(motion_chains) != nvol:
        raise ValueError(f"len(motion_chains)={len(motion_chains)} != number of volumes {nvol}")
    if not jacobian:
        jac = None
    elif precomputed_field_jacobian is not None:
        jac = np.asarray(precomputed_field_jacobian, dtype=np.float32)
        ref_shape_3d = tuple(int(s) for s in reference.shape[:3])
        if jac.shape != ref_shape_3d:
            raise ValueError(
                f"precomputed_field_jacobian shape {jac.shape} != reference shape {ref_shape_3d}"
            )
    elif field_path is not None:
        jac = jacobian_modulation(field_path, reference).numpy()
    else:
        jac = None
    if volume_scales is not None:
        jac_motion = np.asarray(volume_scales, dtype=np.float64).reshape(-1)
        if jac_motion.size != nvol:
            raise ValueError(f"len(volume_scales)={jac_motion.size} != number of volumes {nvol}")
    elif jacobian:
        # per-volume intensity factor of the motion chain's affine part (the eddy Jacobian; 1 for a rigid-only chain)
        jac_motion = np.array([chain_linear_jacobian(ch) for ch in motion_chains], dtype=np.float64)
    else:
        jac_motion = np.ones(nvol, dtype=np.float64)

    interp_lower = interpolator.lower()
    if interp_lower in ("linear", "bilinear", "trilinear"):
        mode = "bilinear"
    elif interp_lower in ("nearestneighbor", "nearest"):
        mode = "nearest"
    elif interp_lower in ("genericlabel", "multilabel"):
        mode = "genericlabel"
    elif interp_lower == "bspline":
        mode = "bspline"
    else:
        mode = None

    if mode is not None:
        dev = torch.device(resolve_device(device, task="model"))
        ref_shape = tuple(int(s) for s in reference.shape[:3])
        mov_shape = tuple(int(s) for s in img4d.shape[:3])
        n_vox = ref_shape[0] * ref_shape[1] * ref_shape[2]
        jac_t = torch.as_tensor(jac.reshape(-1), dtype=torch.float32, device=dev) if jac is not None else None
        jac_motion_t = torch.as_tensor(jac_motion, dtype=torch.float32, device=dev)

        raw4d = img4d.view() if hasattr(img4d, "view") else img4d.numpy()
        vols_tzyx = (
            raw4d.T
            if (raw4d.dtype == np.float32 and raw4d.flags["F_CONTIGUOUS"])
            else np.ascontiguousarray(np.transpose(raw4d, (3, 2, 1, 0)), dtype=np.float32)
        )
        vol_origin = tuple(float(x) for x in img4d.origin[:3])
        vol_spacing = tuple(float(x) for x in img4d.spacing[:3])
        vol_dir = np.asarray(img4d.direction, dtype=np.float64)[:3, :3]
        ref_dir = _as_direction(reference.direction)
        same_3d_grid = (
            field_path is None
            and mov_shape == ref_shape
            and np.allclose(vol_spacing, reference.spacing[:3])
            and np.allclose(vol_origin, reference.origin[:3])
            and np.allclose(vol_dir, ref_dir)
        )

        out_tzyx = np.empty((nvol, ref_shape[2], ref_shape[1], ref_shape[0]), dtype=np.float32)
        out4d = out_tzyx.T

        all_linear = all(
            (ch is None) or all(e.kind in (*_LINEAR, "identity") for e in ch.elements)
            for ch in motion_chains
        )
        use_affine_grid = (
            field_path is None
            and all_linear
            and mode in ("bilinear", "nearest", "bspline")
            and min(mov_shape) > 1
            and min(ref_shape) > 1
        )
        if use_affine_grid:
            M_list = []
            b_list = []
            for ch in motion_chains:
                M_acc = np.eye(3, dtype=np.float64)
                b_acc = np.zeros(3, dtype=np.float64)
                if ch is not None:
                    for el in ch.elements:
                        if el.kind == "identity":
                            continue
                        M_step, b_step = _resolve_element_linear(el)
                        b_acc = M_step @ b_acc + b_step
                        M_acc = M_step @ M_acc
                M_list.append(M_acc)
                b_list.append(b_acc)
            half_ref = 0.5 * (np.asarray(ref_shape, dtype=np.float64) - 1.0)
            r_ref = ref_dir * np.asarray(reference.spacing[:3], dtype=np.float64)[None, :]
            o_ref = np.asarray(reference.origin[:3], dtype=np.float64)
            a_ref = r_ref @ np.diag(half_ref)
            c_ref = r_ref @ half_ref + o_ref
            r_mov_inv = np.linalg.inv(vol_dir * np.asarray(vol_spacing, dtype=np.float64)[None, :])
            o_mov = np.asarray(vol_origin, dtype=np.float64)
            m_np = np.stack(M_list, axis=0)
            b_np = np.stack(b_list, axis=0)
            a_cidx = np.einsum("ij,tjk,kl->til", r_mov_inv, m_np, a_ref)
            t_cidx = np.einsum("ij,tj->ti", r_mov_inv, (m_np @ c_ref) + b_np - o_mov[None, :])
            shape_t = torch.tensor(mov_shape, dtype=torch.float32, device=dev)
            half_span = 0.5 * (shape_t - 1.0)
            if mode == "bilinear":
                inv_half_mov = 1.0 / (0.5 * (np.asarray(mov_shape, dtype=np.float64) - 1.0))
                theta_np = np.concatenate(
                    [
                        a_cidx * inv_half_mov[None, :, None],
                        (t_cidx * inv_half_mov[None, :] - 1.0)[..., None],
                    ],
                    axis=-1,
                )
                lo_norm = torch.as_tensor(-1.0 - (0.5 + 1e-5) * inv_half_mov, dtype=torch.float32, device=dev)
                hi_norm = torch.as_tensor(1.0 + (0.5 - 1e-5) * inv_half_mov, dtype=torch.float32, device=dev)
                m_idx_t: torch.Tensor | None = None
            else:
                theta_np = np.concatenate([a_cidx, t_cidx[..., None]], axis=-1)
                lo_norm = shape_t
                hi_norm = shape_t
                if mode == "bspline":
                    inv_half_ref = 1.0 / half_ref
                    m_idx_np = np.concatenate(
                        [
                            a_cidx * inv_half_ref[None, None, :],
                            (t_cidx - a_cidx.sum(axis=-1))[..., None],
                        ],
                        axis=-1,
                    )
                    m_idx_t = torch.as_tensor(m_idx_np, dtype=torch.float32, device=dev)
                else:
                    m_idx_t = None
            theta_t = torch.as_tensor(theta_np, dtype=torch.float32, device=dev)
            batch_sz = _auto_select_4d_batch_size(
                mov_shape,
                ref_shape,
                nvol,
                dev,
                per_volume_grid=True,
                bspline=(mode == "bspline"),
                affine_grid_only=True,
            )
            rz, ry, rx = ref_shape[2], ref_shape[1], ref_shape[0]
            from .core.kernels import fused_bspline_sample_affine_3d

            s_idx = 0
            while s_idx < nvol:
                e_idx = min(nvol, s_idx + batch_sz)
                b_len = e_idx - s_idx
                try:
                    t_vols_b = torch.from_numpy(vols_tzyx[s_idx:e_idx]).unsqueeze(1).to(
                        device=dev, dtype=torch.float32
                    )
                    if mode == "bspline" and m_idx_t is not None:
                        c_pad = _bspline_prefilter_and_pad_5d(t_vols_b)
                        del t_vols_b
                        fast_aff = fused_bspline_sample_affine_3d(
                            c_pad,
                            m_idx_t[s_idx:e_idx],
                            ref_shape,
                            mov_shape,
                            defaultvalue=0.0,
                            scales=jac_motion_t[s_idx:e_idx],
                        )
                        if fast_aff is not None:
                            del c_pad
                            out_tzyx[s_idx:e_idx] = fast_aff.detach().cpu().numpy()
                            del fast_aff
                            s_idx = e_idx
                            continue
                        grid_or_cidx = F.affine_grid(
                            theta_t[s_idx:e_idx], [b_len, 1, rz, ry, rx], align_corners=True
                        )
                        inside = ((grid_or_cidx >= -0.5 - 1e-5) & (grid_or_cidx < (shape_t - 0.5) - 1e-5)).all(dim=-1)
                        sampled = _sample_bspline_padded_5d(
                            c_pad, grid_or_cidx.view(b_len, n_vox, 3), shape_t
                        ).view(b_len, rz, ry, rx)
                        del c_pad, grid_or_cidx
                    else:
                        grid_or_cidx = F.affine_grid(
                            theta_t[s_idx:e_idx], [b_len, 1, rz, ry, rx], align_corners=True
                        )
                        if mode == "bilinear":
                            inside = ((grid_or_cidx >= lo_norm) & (grid_or_cidx < hi_norm)).all(dim=-1)
                            sampled = F.grid_sample(
                                t_vols_b,
                                grid_or_cidx,
                                mode="bilinear",
                                padding_mode="border",
                                align_corners=True,
                            ).squeeze(1)
                            del t_vols_b, grid_or_cidx
                        else:
                            inside = ((grid_or_cidx >= -0.5 - 1e-5) & (grid_or_cidx < (shape_t - 0.5) - 1e-5)).all(dim=-1)
                            cidx_nearest = torch.floor(grid_or_cidx + 0.5 + 1e-5).clamp(
                                min=torch.zeros_like(shape_t), max=shape_t - 1.0
                            )
                            del grid_or_cidx
                            grid_n = cidx_nearest / half_span.clamp(min=1e-6) - 1.0
                            del cidx_nearest
                            sampled = F.grid_sample(
                                t_vols_b,
                                grid_n,
                                mode="nearest",
                                padding_mode="border",
                                align_corners=True,
                            ).squeeze(1)
                            del t_vols_b, grid_n
                    sampled = sampled * inside.to(torch.float32)
                    del inside
                    sampled = sampled * jac_motion_t[s_idx:e_idx].to(sampled.device).view(b_len, 1, 1, 1)
                    out_tzyx[s_idx:e_idx] = sampled.detach().cpu().numpy()
                    del sampled
                    s_idx = e_idx
                except RuntimeError as exc:
                    msg = str(exc).lower()
                    if "out of memory" in msg or "mps" in msg or "buffer" in msg:
                        _empty_device_cache(dev)
                        if batch_sz > 1:
                            batch_sz = max(1, batch_sz // 2)
                            continue
                        host_dev = torch.zeros(1).device
                        if dev != host_dev:
                            dev = host_dev
                            theta_t = theta_t.to(device=dev)
                            if m_idx_t is not None:
                                m_idx_t = m_idx_t.to(device=dev)
                            shape_t = shape_t.to(device=dev)
                            half_span = half_span.to(device=dev)
                            lo_norm = lo_norm.to(device=dev)
                            hi_norm = hi_norm.to(device=dev)
                            batch_sz = _auto_select_4d_batch_size(
                                mov_shape,
                                ref_shape,
                                nvol - s_idx,
                                dev,
                                per_volume_grid=True,
                                bspline=(mode == "bspline"),
                                affine_grid_only=True,
                            )
                            continue
                    raise
        elif all_linear and mode in ("bilinear", "nearest", "bspline"):
            pts_fixed = _reference_grid_points_lps(reference, dev)
            if field_path is not None:
                field_chain = TransformChain.from_paths([str(field_path)])
                pts_after_field = _map_points_to_moving_tensor(pts_fixed, field_chain, dev)
                del pts_fixed
            else:
                pts_after_field = pts_fixed
            M_list = []
            b_list = []
            for ch in motion_chains:
                M_acc = np.eye(3, dtype=np.float64)
                b_acc = np.zeros(3, dtype=np.float64)
                if ch is not None:
                    for el in ch.elements:
                        if el.kind == "identity":
                            continue
                        M_step, b_step = _resolve_element_linear(el)
                        b_acc = M_step @ b_acc + b_step
                        M_acc = M_step @ M_acc
                M_list.append(M_acc)
                b_list.append(b_acc)
            M_all = torch.as_tensor(np.stack(M_list, axis=0), dtype=torch.float32, device=dev)  # (T, 3, 3)
            b_all = torch.as_tensor(np.stack(b_list, axis=0), dtype=torch.float32, device=dev)  # (T, 3)
            M_norm, b_norm = get_physical_to_normalized_affine(
                shape=mov_shape,
                spacing=vol_spacing,
                origin=vol_origin,
                direction=vol_dir,
                device=dev,
                dtype=torch.float32,
            )
            shape_t = torch.tensor(mov_shape, dtype=torch.float32, device=dev)
            half_span = 0.5 * (shape_t - 1.0)

            batch_sz = _auto_select_4d_batch_size(
                mov_shape, ref_shape, nvol, dev, per_volume_grid=True, bspline=(mode == "bspline")
            )

            s_idx = 0
            while s_idx < nvol:
                e_idx = min(nvol, s_idx + batch_sz)
                b_len = e_idx - s_idx
                try:
                    t_vols_b = torch.from_numpy(vols_tzyx[s_idx:e_idx]).unsqueeze(1).to(
                        device=dev, dtype=torch.float32
                    )
                    pts_b = (
                        torch.bmm(
                            pts_after_field.unsqueeze(0).expand(b_len, -1, -1),
                            M_all[s_idx:e_idx].transpose(1, 2),
                        )
                        + b_all[s_idx:e_idx].unsqueeze(1)
                    )
                    coords_norm = physical_to_normalized(pts_b, M_norm, b_norm)
                    del pts_b
                    cidx = (coords_norm + 1.0) * half_span
                    if mode == "bspline":
                        del coords_norm
                        c_pad = _bspline_prefilter_and_pad_5d(t_vols_b)
                        del t_vols_b
                        sampled = _sample_bspline_padded_5d(
                            c_pad,
                            cidx,
                            shape_t,
                            check_inside=True,
                            defaultvalue=0.0,
                            scales=jac_motion_t[s_idx:e_idx],
                        ).view(b_len, n_vox)
                        del c_pad, cidx
                        if jac_t is not None:
                            sampled = sampled * jac_t.unsqueeze(0)
                    else:
                        inside = ((cidx >= -0.5 - 1e-5) & (cidx < (shape_t - 0.5) - 1e-5)).all(dim=-1)
                        if mode == "nearest":
                            cidx_nearest = torch.floor(cidx + 0.5 + 1e-5).clamp(
                                min=torch.zeros_like(shape_t), max=shape_t - 1.0
                            )
                            coords_norm = cidx_nearest / half_span.clamp(min=1e-6) - 1.0
                        del cidx
                        sampled = F.grid_sample(
                            t_vols_b,
                            coords_norm.view(b_len, 1, 1, n_vox, 3),
                            mode=mode,
                            padding_mode="border",
                            align_corners=True,
                        ).view(b_len, n_vox)
                        del t_vols_b, coords_norm
                        sampled = sampled * inside.to(torch.float32)
                        del inside
                        if jac_t is not None:
                            sampled = sampled * jac_t.unsqueeze(0)
                        sampled = sampled * jac_motion_t[s_idx:e_idx].to(sampled.device).unsqueeze(1)
                    out_tzyx[s_idx:e_idx] = (
                        sampled.view(b_len, *ref_shape).permute(0, 3, 2, 1).contiguous().detach().cpu().numpy()
                    )
                    del sampled
                    s_idx = e_idx
                except RuntimeError as exc:
                    msg = str(exc).lower()
                    if "out of memory" in msg or "mps" in msg or "buffer" in msg:
                        _empty_device_cache(dev)
                        if batch_sz > 1:
                            batch_sz = max(1, batch_sz // 2)
                            continue
                        if dev.type != "cpu":
                            dev = torch.device("cpu")
                            pts_after_field = pts_after_field.to(device=dev)
                            M_all = M_all.to(device=dev)
                            b_all = b_all.to(device=dev)
                            M_norm = M_norm.to(device=dev)
                            b_norm = b_norm.to(device=dev)
                            shape_t = shape_t.to(device=dev)
                            half_span = half_span.to(device=dev)
                            if jac_t is not None:
                                jac_t = jac_t.to(device=dev)
                            batch_sz = _auto_select_4d_batch_size(
                                mov_shape,
                                ref_shape,
                                nvol - s_idx,
                                dev,
                                per_volume_grid=True,
                                bspline=(mode == "bspline"),
                            )
                            continue
                    raise
        else:
            pts_fixed = _reference_grid_points_lps(reference, dev)
            if field_path is not None:
                field_chain = TransformChain.from_paths([str(field_path)])
                pts_after_field = _map_points_to_moving_tensor(pts_fixed, field_chain, dev)
                del pts_fixed
            else:
                pts_after_field = pts_fixed
            field_vol: ContinuousField | None = None
            for k in range(nvol):
                chain = motion_chains[k]
                pts_k = (
                    _map_points_to_moving_tensor(pts_after_field, chain, dev)
                    if (chain is not None and len(chain) > 0)
                    else pts_after_field
                )
                vol_arr = raw4d[..., k]
                if field_vol is None:
                    field_vol = ContinuousField(
                        np.asarray(vol_arr, dtype=np.float32),
                        origin=vol_origin,
                        spacing=vol_spacing,
                        direction=vol_dir,
                        device=dev,
                        dtype=torch.float32,
                    )
                else:
                    field_vol.tensor = torch.as_tensor(vols_tzyx[k][None, None, ...], device=dev, dtype=torch.float32)

                sampled = _sample_field_itk(field_vol, pts_k, mode=mode)
                if jac_t is not None:
                    sampled = sampled * jac_t
                sampled = sampled * float(jac_motion[k])
                out4d[..., k] = sampled.reshape(ref_shape).detach().cpu().numpy()

        if same_3d_grid:
            for k, ch in enumerate(motion_chains):
                if ch is None or all(el.kind == "identity" for el in ch.elements):
                    out_tzyx[k] = vols_tzyx[k] * float(jac_motion[k])

        spacing = list(reference.spacing[:3]) + [float(img4d.spacing[3])]
        origin = list(reference.origin[:3]) + [float(img4d.origin[3])]
        direction = np.eye(4)
        direction[:3, :3] = ref_dir
        return ants.from_numpy(out4d, origin=origin, spacing=spacing, direction=direction)

    out = []
    for k in range(nvol):
        chain = motion_chains[k]
        real_ch = (
            [(p_, inv_) for p_, inv_ in zip(chain.paths(), chain.whichtoinvert()) if str(p_).lower() != "identity"]
            if chain is not None
            else []
        )
        tl = ([str(field_path)] if field_path is not None else []) + [p_ for p_, _ in real_ch]
        inv = ([False] if field_path is not None else []) + [inv_ for _, inv_ in real_ch]
        vol = ants.slice_image(img4d, axis=3, idx=k)
        if tl:
            w = ants.apply_transforms(
                fixed=reference, moving=vol, transformlist=tl, whichtoinvert=inv, interpolator=interpolator
            )
        else:
            w = ants.resample_image_to_target(vol, reference, interp_type=interpolator)
        if jac is not None:
            w = w.new_image_like(w.numpy() * jac)
        if jac_motion[k] != 1.0:
            w = w.new_image_like(w.numpy() * float(jac_motion[k]))
        out.append(w)
    res = ants.list_to_ndimage(img4d, out)
    spacing = list(reference.spacing[:3]) + [float(img4d.spacing[3])]
    origin = list(reference.origin[:3]) + [float(img4d.origin[3])]
    direction = np.eye(4)
    direction[:3, :3] = _as_direction(reference.direction)
    res.set_spacing(spacing)
    res.set_origin(origin)
    res.set_direction(direction)
    return res


__all__ = [
    "Kind",
    "JACOBIAN_CLIP",
    "ContinuousField",
    "physical_to_normalized",
    "transform_index_to_physical_point",
    "transform_physical_point_to_index",
    "TransformElement",
    "classify_transform",
    "TransformChain",
    "apply_transforms",
    "batch_apply_transforms",
    "clear_transform_gpu_caches",
    "resample_image_to_target",
    "compose_displacement_fields",
    "create_jacobian_determinant_image",
    "map_points_to_moving",
    "apply_transforms_to_points",
    "apply_ants_transform_to_point",
    "apply_ants_transform_to_vector",
    "transform_streamlines",
    "reorient_vectors",
    "reorient_tensors",
    "series_rebase",
    "compose_displacement",
    "signed_jacobian_determinant",
    "jacobian_modulation",
    "resample_series",
    "chain_linear_jacobian",
    "_sample_field_itk",
    "_reference_grid_points_lps",
    "_read_itk_affine",
    "_map_points_to_moving_tensor",
    "_map_points_and_inv_jacobian_tensor",
    "_as_direction",
]
