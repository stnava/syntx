"""Device-resident masked voxel matrix shared by the oscillation estimators.

``prepare(bold, mask)`` extracts the masked voxels once into a (n_frames, n_voxels) float32 tensor on the resolved
device (``syntx.device.resolve_device_with_source``), temporal mean removed per voxel. Every estimator accepts a
``VoxelSeries`` so a multi-step analysis (driver passes, fits, split halves, lag passes) pays for the extraction once.
Voxel order is ``np.nonzero(mask)`` (C order over the original layout), the same as ``data[mask]``.

Measured on 104x104x72x750 BOLD (194k brain voxels): the former per-call float64 copies of the full 4-D series cost
9 s of a 57 s physio stage; a ``VoxelSeries`` holds 0.6 GB.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from ..device import resolve_device_with_source


@dataclass
class VoxelSeries:
    Y: torch.Tensor                 # (T, V) float32, per-voxel temporal mean removed
    mean: np.ndarray                # (V,) float64 temporal means
    nz: tuple                       # np.nonzero(mask), original layout
    shape: tuple                    # spatial shape, original layout
    slice_axis: int
    ref: Any = None                 # 4-D ANTsImage for output geometry, or None
    device: Any = None              # always set by prepare()/from_columns() from syntx.device resolution
    device_source: str = "explicit"
    _groups: dict | None = field(default=None, repr=False)
    _norm: tuple | None = field(default=None, repr=False)
    _ref3: Any = field(default=None, repr=False)
    _padded: tuple | None = field(default=None, repr=False)

    @property
    def n_t(self) -> int:
        return int(self.Y.shape[0])

    @property
    def n_vox(self) -> int:
        return int(self.Y.shape[1])

    @property
    def slice_idx(self) -> np.ndarray:
        return self.nz[self.slice_axis]

    @property
    def n_slices(self) -> int:
        return int(self.shape[self.slice_axis])

    def slice_groups(self) -> dict[int, torch.Tensor]:
        """Slice index -> long tensor of voxel columns acquired in that slice."""
        if self._groups is None:
            s = self.slice_idx
            order = np.argsort(s, kind="stable")
            zs, starts = np.unique(s[order], return_index=True)
            bounds = list(starts) + [order.size]
            self._groups = {int(z): torch.as_tensor(order[bounds[i]:bounds[i + 1]], device=self.device)
                            for i, z in enumerate(zs)}
        return self._groups

    def padded_groups(self) -> tuple[list[int], torch.Tensor, torch.Tensor]:
        """(slice indices, (S, G) voxel-column index padded with ``n_vox``, (S, G) validity mask): every slice's
        voxels in one fixed-width row, so per-slice algebra runs as batched matrix products with one shape (on MPS
        each new shape compiles a kernel; the per-slice loop cost ~5 s of cold-start per session)."""
        if self._padded is None:
            groups = self.slice_groups()
            zs = sorted(groups)
            g = max(int(groups[z].numel()) for z in zs)
            gidx = torch.full((len(zs), g), self.n_vox, dtype=torch.long, device=self.device)
            for i, z in enumerate(zs):
                gidx[i, : groups[z].numel()] = groups[z]
            self._padded = (zs, gidx, gidx < self.n_vox)
        return self._padded

    def with_Y(self, Y: torch.Tensor) -> "VoxelSeries":
        """Same voxels and geometry, new (T', V) data (re-centred); caches cleared."""
        Yc = Y - Y.mean(dim=0, keepdim=True)
        return dataclasses.replace(self, Y=Yc, _norm=None, _groups=self._groups, _padded=self._padded)

    def subset(self, sel: Any) -> "VoxelSeries":
        """The same series restricted to a subset of voxels: a (V,) boolean selector or a 3-D mask/image."""
        keep = np.asarray(sel)
        keep = self.columns(sel) if keep.ndim != 1 else keep.astype(bool)
        idx = np.flatnonzero(keep)
        Y = self.Y.index_select(1, torch.as_tensor(idx, device=self.device))
        return dataclasses.replace(self, Y=Y, mean=self.mean[idx], nz=tuple(a[idx] for a in self.nz), _groups=None,
                                   _norm=None, _padded=None)

    def columns(self, sel3d: Any) -> np.ndarray:
        """Boolean selector over voxel columns from a 3-D mask/image in the original layout."""
        a = np.asarray(sel3d.numpy() if hasattr(sel3d, "numpy") else sel3d)
        return a[self.nz] > 0

    def to_map(self, values: Any, fill: float = np.nan) -> Any:
        """(V,) values -> 3-D map in the original layout (ANTsImage when built from one)."""
        v = values.detach().cpu().numpy() if isinstance(values, torch.Tensor) else np.asarray(values)
        out = np.full(self.shape, fill, dtype=np.float64)
        out[self.nz] = v
        if self.ref is None:
            return out
        import ants

        if self._ref3 is None:
            self._ref3 = ants.slice_image(self.ref, axis=3, idx=0)
        r = self._ref3
        return ants.from_numpy(out.astype(np.float32), origin=r.origin, spacing=r.spacing, direction=r.direction)

    def to_4d(self, M: Any) -> Any:
        """(T, V) matrix -> 4-D series (zeros outside the mask)."""
        m = M.detach().cpu().numpy() if isinstance(M, torch.Tensor) else np.asarray(M)
        out = np.zeros(self.shape + (m.shape[0],), dtype=np.float32)
        out[self.nz] = m.T
        if self.ref is None:
            return out
        import ants

        return ants.from_numpy(out, origin=self.ref.origin, spacing=self.ref.spacing, direction=self.ref.direction)


def _resolve(device: Any) -> tuple[str, str]:
    return resolve_device_with_source(device)


def prepare(bold: Any, mask: Any = None, *, slice_axis: int = 2, device: Any = None) -> VoxelSeries:
    """Masked (T, V) float32 voxel matrix on the resolved device. ``bold`` may already be a ``VoxelSeries``."""
    if isinstance(bold, VoxelSeries):
        return bold
    dev, src = _resolve(device)
    is_image = hasattr(bold, "spacing") and hasattr(bold, "numpy")
    if is_image:
        arr = bold.view() if hasattr(bold, "view") and callable(bold.view) else bold.numpy()
    else:
        arr = np.asarray(bold)
    if arr.ndim != 4:
        raise ValueError(f"expected a 4-D series, got shape {arr.shape}")
    shape = tuple(int(n) for n in arr.shape[:3])
    if mask is None:
        m = np.ones(shape, dtype=bool)
    else:
        m = np.asarray(mask.numpy() if hasattr(mask, "numpy") else mask) > 0
        if m.shape != shape:
            raise ValueError(f"mask shape {m.shape} does not match series spatial shape {shape}")
    nz = np.nonzero(m)
    Yv = np.asarray(arr[nz], dtype=np.float32)  # (V, T), C-contiguous from fancy indexing
    mean = Yv.mean(axis=1, dtype=np.float64)
    Y = torch.from_numpy(Yv).to(dev).T.contiguous()  # transpose on the device
    Y = Y - torch.as_tensor(mean, dtype=torch.float32, device=dev)[None, :]
    return VoxelSeries(Y=Y, mean=mean, nz=nz, shape=shape, slice_axis=int(slice_axis),
                       ref=bold if is_image else None, device=dev, device_source=src)


def from_columns(Y: Any, mask: Any, *, slice_axis: int = 2, device: Any = None) -> VoxelSeries:
    """``VoxelSeries`` from a flat (T, V) matrix whose columns are ``mask`` voxels in C (``np.nonzero``) order."""
    dev, src = _resolve(device)
    m = np.asarray(mask.numpy() if hasattr(mask, "numpy") else mask) > 0
    Yt = Y.detach() if isinstance(Y, torch.Tensor) else torch.from_numpy(np.asarray(Y))
    Yt = Yt.to(device=dev, dtype=torch.float32)
    if Yt.shape[1] != int(m.sum()):
        raise ValueError(f"{Yt.shape[1]} columns for {int(m.sum())} mask voxels")
    mean = Yt.mean(dim=0).double().cpu().numpy()
    return VoxelSeries(Y=Yt - Yt.mean(dim=0, keepdim=True), mean=mean, nz=np.nonzero(m), shape=tuple(m.shape),
                       slice_axis=int(slice_axis), ref=None, device=dev, device_source=src)


def legendre_basis(n_t: int, order: int) -> np.ndarray:
    u = np.linspace(-1.0, 1.0, int(n_t))
    return np.column_stack([np.polynomial.legendre.legval(u, [0] * d + [1]) for d in range(int(order) + 1)])


def normalized(vs: VoxelSeries, detrend_order: int = 3) -> torch.Tensor:
    """(T, V) series with a degree-``detrend_order`` polynomial removed and unit standard deviation (cached)."""
    if vs._norm is not None and vs._norm[0] == int(detrend_order):
        return vs._norm[1]
    Pb = torch.as_tensor(legendre_basis(vs.n_t, detrend_order), dtype=torch.float32, device=vs.device)
    pinv = torch.as_tensor(np.linalg.pinv(legendre_basis(vs.n_t, detrend_order)), dtype=torch.float32,
                           device=vs.device)
    R = vs.Y - Pb @ (pinv @ vs.Y)
    sd = R.std(dim=0)
    R = R / torch.where(sd > 0, sd, torch.ones_like(sd))[None, :]
    vs._norm = (int(detrend_order), R)
    return R


def bandpass_columns(Y: torch.Tensor, tr_s: float, band_hz: tuple[float, float]) -> torch.Tensor:
    """Ideal FFT band-pass of every column (time on dim 0), on Y's device."""
    n = Y.shape[0]
    F = torch.fft.rfft(Y, dim=0)
    f = torch.fft.rfftfreq(n, d=float(tr_s)).to(Y.device)
    keep = ((f >= float(band_hz[0])) & (f <= float(band_hz[1]))).to(F.dtype)
    return torch.fft.irfft(F * keep[:, None], n=n, dim=0)


def _gauss_matrix(n: int, sigma: float, r: int, device: Any) -> torch.Tensor:
    i = torch.arange(n, dtype=torch.float32, device=device)
    d = i[:, None] - i[None, :]
    G = torch.exp(-0.5 * (d / float(sigma)) ** 2) * (d.abs() <= r)
    k = torch.exp(-0.5 * (torch.arange(-r, r + 1, dtype=torch.float32, device=device) / float(sigma)) ** 2)
    return G / k.sum()  # truncated, zero-padded Gaussian filter as a banded matrix


def smooth_columns(vs: VoxelSeries, sigma_vox: float, chunk: int = 64) -> torch.Tensor:
    """Normalized-convolution Gaussian smoothing (sigma in voxels, truncated at 3 sigma) of every frame inside the
    mask, on device.

    Frames are scattered into dense volumes in chunks and filtered separably by one banded Gaussian matrix per axis
    (matrix products; on MPS 3-D convolution of the same filter was ~20x slower), divided by the equally smoothed mask
    (outside voxels do not leak in) and gathered back. Returns (T, V)."""
    if sigma_vox <= 0:
        return vs.Y
    dev = vs.device
    r = int(np.ceil(3.0 * float(sigma_vox)))
    Gx, Gy, Gz = (_gauss_matrix(n, sigma_vox, r, dev) for n in vs.shape)

    def smooth(x):  # x: (c, X, Y, Z)
        x = torch.einsum("ax,cxyz->cayz", Gx, x)
        x = torch.einsum("by,cayz->cabz", Gy, x)
        return torch.einsum("cabz,dz->cabd", x, Gz)

    idx = tuple(torch.as_tensor(a, device=dev) for a in vs.nz)
    m = torch.zeros((1,) + vs.shape, dtype=torch.float32, device=dev)
    m[(0,) + idx] = 1.0
    w = smooth(m)[(0,) + idx]
    w = torch.where(w > 0, w, torch.ones_like(w))
    out = torch.empty_like(vs.Y)
    for t0 in range(0, vs.n_t, chunk):
        t1 = min(vs.n_t, t0 + chunk)
        dense = torch.zeros((t1 - t0,) + vs.shape, dtype=torch.float32, device=dev)
        dense[(slice(None),) + idx] = vs.Y[t0:t1]
        out[t0:t1] = smooth(dense)[(slice(None),) + idx] / w[None, :]
    return out
