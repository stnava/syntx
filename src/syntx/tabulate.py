"""syntx.tabulate — label-based tabulation into one-row "wide" dataframes.

Turns per-label (long-format) measurements and ROI timeseries into the single wide row a
modality contributes to a session's study CSV. Label ids are used only for column names, so
nothing depends on which atlas produced them. (At the time of writing antsxfunctional's
rsfMRI connectivity code uses it.)

- ``widen_summary_dataframe``: long per-label table -> one row.
- ``roi_mean_timeseries``: 4-D image + 3-D label image -> per-ROI mean timeseries.
- ``correlation_matrix``: Pearson correlation of timeseries columns.
- ``correlation_matrix_wide_from_timeseries`` / ``_from_image``: upper-triangle
  correlations as one row.
- ``connectivity_summary_stats``: scalar summaries of a correlation matrix.

Re-implemented (not imported) from ``blindantspymm.mm.widen_summary_dataframe`` /
``rsfmri_to_correlation_matrix_wide``.
"""

from __future__ import annotations

import itertools
from typing import Any, Mapping, Sequence

import numpy as np
import pandas as pd

import re

try:
    import torch
except ImportError:  # pragma: no cover
    torch = None


def normalize_label_name(name: str, *, lowercase: bool = False) -> str:
    """Canonicalize an atlas region name for wide-format column headers.

    Strips outer whitespace, collapses internal whitespace to underscores, and corrects
    known upstream label-table typos (e.g. ``cerebellem`` -> ``cerebellum`` in ``dkt.csv``).
    """
    cleaned = re.sub(r"\s+", "_", str(name).strip()).replace("cerebellem", "cerebellum")
    return cleaned.lower() if lowercase else cleaned


def label_df_to_lookup(
    label_df: pd.DataFrame | Mapping[int, str] | None,
    *,
    lowercase: bool = False,
) -> dict[int, str]:
    """Convert a ``(label, label_name)`` DataFrame or mapping into a sanitized ``int -> str``
    lookup, excluding non-positive IDs (``<= 0``), ``background``, and bare numeric strings.
    """
    if label_df is None:
        return {}
    if isinstance(label_df, Mapping):
        pairs = list(label_df.items())
    else:
        lab_col = "label" if "label" in label_df.columns else "Label"
        name_col = "label_name" if "label_name" in label_df.columns else "Description"
        pairs = list(zip(label_df[lab_col], label_df[name_col], strict=False))

    lookup: dict[int, str] = {}
    for lab, raw_name in pairs:
        lab_int = int(lab)
        name_str = normalize_label_name(str(raw_name), lowercase=lowercase)
        if lab_int <= 0 or not name_str or name_str.lower() == "background" or name_str == str(lab_int):
            continue
        lookup[lab_int] = name_str
    return lookup


def map_intensity_to_dataframe(
    scalar_img: Any,
    label_img: Any,
    label_df: pd.DataFrame,
    stat: str = "mean",
) -> pd.DataFrame:
    """Extract regional statistics of a scalar image by integer atlas labels.

    Generic, atlas-agnostic -- works for any labeled parcellation (DKT, CIT168,
    Harvard-Oxford, JHU white matter, or anything else) given its label-name table.
    The one shared primitive every per-repo "region tabulation" helper in this
    ecosystem should compose on top of, instead of reimplementing per-region masking
    independently (confirmed duplicated, with slightly different signatures, in
    antsxstructural.tabulate and antsxdwi.atlas before this consolidation).

    Parameters
    ----------
    scalar_img : ants.ANTsImage
        Scalar image (FA, MD, PET SUV, fixel FD, ...) in the SAME physical space as
        label_img.
    label_img : ants.ANTsImage
        Integer label/parcellation image, same space as scalar_img.
    label_df : pandas.DataFrame
        Must have at least ``label`` (int) and ``label_name`` (str) columns.
    stat : {"mean", "median"}, default "mean"

    Returns
    -------
    pandas.DataFrame
        Long-format, columns ``label``, ``label_name``, ``value`` -- one row per
        label_df row, in the same order. A label with zero voxels in label_img gets
        value=NaN, not an error or a skipped row.
    """
    scalar_raw = scalar_img.view() if hasattr(scalar_img, "view") else scalar_img.numpy()
    label_raw = label_img.view() if hasattr(label_img, "view") else label_img.numpy()
    scalar_arr = np.asarray(scalar_raw, dtype=float)
    label_arr = np.asarray(label_raw, dtype=int)

    if stat != "median" and not np.isnan(scalar_arr).any():
        lbl_flat = label_arr.ravel()
        val_flat = scalar_arr.ravel()
        if (lbl_flat < 0).any():
            non_neg = lbl_flat >= 0
            lbl_non_neg = lbl_flat[non_neg]
            val_non_neg = val_flat[non_neg]
        else:
            lbl_non_neg = lbl_flat
            val_non_neg = val_flat
        counts = np.bincount(lbl_non_neg)
        sums = np.bincount(lbl_non_neg, weights=val_non_neg)
        n_bins = len(counts)
        rows = []
        for _, row in label_df.iterrows():
            lval = int(row["label"])
            lname = str(row.get("label_name", row.get("name", str(lval))))
            if 0 <= lval < n_bins and counts[lval] > 0:
                val = float(sums[lval] / counts[lval])
            elif lval < 0:
                voxels = val_flat[lbl_flat == lval]
                val = float(voxels.mean()) if voxels.size > 0 else float("nan")
            else:
                val = float("nan")
            rows.append({"label": lval, "label_name": lname, "value": val})
        return pd.DataFrame(rows)

    rows = []
    for _, row in label_df.iterrows():
        lval = int(row["label"])
        lname = str(row.get("label_name", row.get("name", str(lval))))
        voxels = scalar_arr[label_arr == lval]
        if voxels.size == 0:
            val = float("nan")
        elif stat == "median":
            val = float(np.median(voxels))
        else:
            val = float(voxels.mean())
        rows.append({"label": lval, "label_name": lname, "value": val})
    return pd.DataFrame(rows)


def region_wide_row(
    scalar_img: Any,
    label_img: Any,
    label_df: pd.DataFrame,
    column_prefix: str,
    stat: str = "mean",
) -> dict[str, float]:
    """Flatten any scalar image's per-region statistics into wide-CSV columns, excluding
    non-positive / background rows and normalizing whitespace in ``label_name``.

    Centralized here so ``antsxdwi.atlas.region_wide_row`` and other sibling packages share
    one implementation rather than maintaining per-repo loops.
    """
    df = map_intensity_to_dataframe(scalar_img, label_img, label_df, stat=stat)
    row: dict[str, float] = {}
    for _, r in df.iterrows():
        lab = int(r["label"])
        lname = normalize_label_name(str(r["label_name"]))
        if lab <= 0 or not lname or lname.lower() == "background":
            continue
        col = f"{column_prefix}_{lname}" if column_prefix else lname
        row[col] = float(r["value"])
    return row


def roi_summary_wide(
    scalar_img: Any,
    label_img: Any,
    *,
    prefix: str = "",
    value_name: str = "Mean",
    stat: str = "mean",
    include_label_names: bool = True,
    label_df: pd.DataFrame | Mapping[int, str] | None = None,
) -> pd.DataFrame:
    """Single-row wide DataFrame of per-ROI scalar statistics present in ``label_img``.

    Centralizes the wide ROI tabulation used across ``antsxfunctional`` (PET, ASL, rsfMRI,
    neuromelanin):
    - Filters to positive labels present in ``label_img`` (never emits ``Label0`` or
      ``background``).
    - When ``include_label_names=True`` (default), emits ``{prefix}{name}.{value_name}`` for
      every label in ``label_df`` without emitting redundant numeric ``Label{N}`` duplicates;
      falls back to ``{prefix}Label{N}.{value_name}`` only for unknown label IDs or when
      ``include_label_names=False``.
    """
    lab_arr = label_img.view() if hasattr(label_img, "view") else label_img.numpy()
    present_labels = sorted(int(v) for v in np.unique(lab_arr) if v > 0)
    if not present_labels:
        return pd.DataFrame([{}])

    names_lookup = label_df_to_lookup(label_df)
    region_df = pd.DataFrame({
        "label": present_labels,
        "label_name": [names_lookup.get(lab, str(lab)) for lab in present_labels],
    })
    long_df = map_intensity_to_dataframe(scalar_img, label_img, region_df, stat=stat)
    if not include_label_names:
        long_df = long_df.rename(columns={"label": "Label", "value": value_name})
        return widen_summary_dataframe(
            long_df[["Label", value_name]], description="Label", value=value_name, prefix=prefix
        )

    cols: dict[str, float] = {}
    suffix = f".{value_name}" if value_name else ""
    for row in long_df.itertuples():
        lab = int(row.label)
        val = float(row.value)
        if np.isnan(val):
            continue
        col_token = names_lookup.get(lab, f"Label{lab}")
        cols[f"{prefix}{col_token}{suffix}"] = val
    return pd.DataFrame([cols])


def widen_summary_dataframe(
    long_df: pd.DataFrame,
    description: str = "Label",
    value: str = "VolumeInMillimeters",
    skip_first: bool = False,
    prefix: str = "",
) -> pd.DataFrame:
    """Convert a long-format per-label dataframe into a single-row wide-format dataframe.

    Parameters
    ----------
    long_df : pd.DataFrame
        Long-format dataframe with at least a label-id column and a value column. Not
        modified.
    description : str, default "Label"
        Column holding the label id. A float64 column is cast to int (so 2.0 -> "2"; NaN ids
        raise).
    value : str, default "VolumeInMillimeters"
        Column holding the value to spread into wide columns.
    skip_first : bool, default False
        Drop the first row (by position) before pivoting, e.g. a background row.
    prefix : str, default ""
        Prepended to every output column name (e.g. ``"dwi."``).

    Returns
    -------
    pd.DataFrame
        One row; one column per distinct label (sorted), named
        ``f"{prefix}{description}{label}.{value}"``. For a repeated label the first value is
        kept; labels whose value is NaN get no column (``pivot_table`` drops them).

    Raises
    ------
    ValueError
        If either column is missing.
    """
    if description not in long_df.columns or value not in long_df.columns:
        raise ValueError(f"Dataframe must contain '{description}' and '{value}' columns.")

    df = long_df.copy()
    if df[description].dtype == float:
        df[description] = df[description].astype(int)
    if skip_first:
        df = df.drop(df.index[0])

    wide = df.pivot_table(index=None, columns=description, values=value, aggfunc="first")
    wide.columns = [f"{description}{col}.{value}" for col in wide.columns]
    wide = wide.reset_index(drop=True)
    wide = wide.add_prefix(prefix)
    return wide


def correlation_matrix(timeseries: "np.ndarray | torch.Tensor", device: str = "cpu") -> np.ndarray:
    """N x N Pearson correlation matrix of the columns of a (n_timepoints, n_rois) matrix.

    With torch (the normal case): columns are centred and divided by their population standard
    deviation, then ``Z^T Z / n_timepoints``, in float64 (float32 on MPS, which has no float64).
    A constant column has no defined correlation: its row and column, diagonal included, are
    NaN -- the same as ``np.corrcoef``, used without torch.

    Parameters
    ----------
    timeseries : array-like or torch.Tensor, shape (n_timepoints, n_rois)
    device : str, default "cpu"
        Torch device.

    Returns
    -------
    np.ndarray, shape (n_rois, n_rois), float64
    """
    if torch is not None:
        dtype = torch.float32 if str(device).startswith("mps") else torch.float64
        t = torch.as_tensor(np.asarray(timeseries), dtype=dtype, device=device)
        t = t - t.mean(dim=0, keepdim=True)
        std = t.std(dim=0, keepdim=True, unbiased=False)
        t = t / torch.where(std == 0, torch.ones_like(std), std)
        corr = (t.T @ t) / t.shape[0]
        constant = (std == 0).squeeze(0)
        corr[constant, :] = float("nan")
        corr[:, constant] = float("nan")
        return corr.cpu().numpy().astype(np.float64)
    return np.corrcoef(np.asarray(timeseries), rowvar=False)  # pragma: no cover


def connectivity_summary_stats(matrix: np.ndarray) -> dict[str, float]:
    """Scalar summaries of the off-diagonal entries of an N x N correlation matrix.

    Useful as a QC flag: e.g. near-uniform strong positive correlation suggests a global
    artefact (motion, drift) survived nuisance regression.

    Parameters
    ----------
    matrix : np.ndarray, shape (n_rois, n_rois)
        Non-finite off-diagonal entries are ignored.

    Returns
    -------
    dict of float
        ``mean_abs_connectivity`` (mean |r|), ``median_connectivity`` (median r),
        ``positive_fraction`` / ``negative_fraction`` (fraction of entries > 0 / < 0, so exact
        zeros count in neither). All NaN if there are fewer than 2 ROIs or no finite
        off-diagonal entry.
    """
    n = matrix.shape[0]
    if n < 2:
        return {
            "mean_abs_connectivity": float("nan"), "median_connectivity": float("nan"),
            "positive_fraction": float("nan"), "negative_fraction": float("nan"),
        }
    off_diag = matrix[~np.eye(n, dtype=bool)]
    off_diag = off_diag[np.isfinite(off_diag)]
    if off_diag.size == 0:
        return {
            "mean_abs_connectivity": float("nan"), "median_connectivity": float("nan"),
            "positive_fraction": float("nan"), "negative_fraction": float("nan"),
        }
    return {
        "mean_abs_connectivity": float(np.mean(np.abs(off_diag))),
        "median_connectivity": float(np.median(off_diag)),
        "positive_fraction": float(np.mean(off_diag > 0)),
        "negative_fraction": float(np.mean(off_diag < 0)),
    }


def correlation_matrix_wide_from_timeseries(
    timeseries: "np.ndarray | torch.Tensor",
    roi_ids: Sequence[int],
    prefix: str = "Corr_",
    device: str = "cpu",
    label_names: Mapping[int, str] | pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One-row dataframe of the pairwise ROI correlations (upper triangle, ``correlation_matrix``)
    of a per-ROI timeseries matrix.

    Parameters
    ----------
    timeseries : array-like, shape (n_timepoints, n_rois)
        Per-ROI mean signal timeseries, columns in the same order as ``roi_ids``.
    roi_ids : sequence of int
        Label id of each column, used only for naming (must have n_rois entries).
    prefix : str, default "Corr_"
        Prefix prepended to every output column name.
    device : str, default "cpu"
        Passed to ``correlation_matrix``.
    label_names : mapping of int -> str or DataFrame, optional
        Human-readable region name per integer ROI id (or a ``(label, label_name)`` DataFrame).
        When given, each ROI ``rid`` present in ``label_names`` is formatted as its sanitized
        name instead of ``Label{rid}``; any ROI id absent from ``label_names`` (or all ROIs
        when ``label_names`` is ``None``) falls back to ``Label{rid}``.

    Returns
    -------
    pd.DataFrame
        One row; one column per pair i < j (in ``roi_ids`` order), named
        ``f"{prefix}{name_i}_{name_j}"`` (or ``f"{prefix}Label{roi_ids[i]}_Label{roi_ids[j]}"``
        when ``label_names`` is not supplied).
    """
    n_rois = len(roi_ids)
    corr = correlation_matrix(timeseries, device=device)

    iu_a, iu_b = np.triu_indices(n_rois, k=1)
    vals_2d = np.ascontiguousarray(corr[iu_a, iu_b][None, :], dtype=np.float64)
    lookup = label_df_to_lookup(label_names)
    roi_tokens = [f"{prefix}{lookup.get(int(rid), f'Label{int(rid)}')}" for rid in roi_ids]
    names_raw = [lookup.get(int(rid), f"Label{int(rid)}") for rid in roi_ids]
    col_names = [f"{roi_tokens[a]}_{names_raw[b]}" for a, b in zip(iu_a.tolist(), iu_b.tolist())]
    return pd.DataFrame(vals_2d, columns=col_names, copy=False)


def segmented_label_means_2d(
    values_2d: Any,
    labels_1d: Any,
) -> tuple[np.ndarray, list[int]]:
    """Multithreaded deterministic per-ROI mean reduction over ``(n_voxels, n_channels_or_time)``
    and integer ``labels_1d`` ``(n_voxels,)`` (excluding labels ``<= 0``).

    Returns ``(mean_roi, roi_ids)`` with ``mean_roi`` of shape ``(n_channels_or_time, n_rois)``
    in ``float64`` and sorted positive ``roi_ids``, with ``0.0`` thread-count drift.
    """
    val_np = np.asarray(values_2d)
    lbl_np = np.asarray(labels_1d)
    if val_np.ndim != 2 or lbl_np.ndim != 1 or val_np.shape[0] != lbl_np.shape[0]:
        raise ValueError(
            f"segmented_label_means_2d expects (V, T) and (V,), got {val_np.shape} and {lbl_np.shape}"
        )
    n_t = int(val_np.shape[1])
    if val_np.shape[0] == 0:
        return np.zeros((n_t, 0), dtype=np.float64), []

    if torch is not None:
        from ._aot import get_aot_ext

        _c = get_aot_ext()
        if _c is not None:
            v_dt = np.float32 if val_np.dtype == np.float32 else np.float64
            val_t = torch.from_numpy(np.ascontiguousarray(val_np, dtype=v_dt))
            lbl_t = torch.from_numpy(np.ascontiguousarray(lbl_np, dtype=np.int64))
            mean_t, ids_t = _c.segmented_label_means_2d_cpu(val_t, lbl_t)
            return np.ascontiguousarray(mean_t.numpy(), dtype=np.float64), [int(v) for v in ids_t.tolist()]

    pos = lbl_np > 0
    if not np.any(pos):
        return np.zeros((n_t, 0), dtype=np.float64), []
    from scipy.sparse import csr_matrix

    fg_lbl = lbl_np[pos].astype(np.int64, copy=False)
    fg_ts = val_np[pos]
    u_pos, inv = np.unique(fg_lbl, return_inverse=True)
    roi_ids = [int(v) for v in u_pos]
    n_rois = len(roi_ids)
    n_fg = int(fg_lbl.shape[0])
    counts = np.bincount(inv, minlength=n_rois).astype(np.float64)
    work_dtype = np.float32 if fg_ts.dtype == np.float32 else np.float64
    ts_work = np.ascontiguousarray(fg_ts, dtype=work_dtype)
    proj = csr_matrix(
        (np.ones(n_fg, dtype=work_dtype), (inv, np.arange(n_fg, dtype=np.int64))),
        shape=(n_rois, n_fg),
    )
    sums = proj.dot(ts_work).astype(np.float64)
    mean_roi = np.ascontiguousarray((sums / counts[:, None]).T, dtype=np.float64)
    return mean_roi, roi_ids


def _project_voxel_timeseries_to_rois(
    fg_ts: np.ndarray,
    fg_lbl: np.ndarray,
) -> tuple[np.ndarray, list[int]]:
    """Project ``(n_fg_voxels, n_timepoints)`` array onto sorted positive integer ROI IDs."""
    return segmented_label_means_2d(fg_ts, fg_lbl)


def _as_readonly_array(img_or_arr: Any) -> np.ndarray:
    """Return a zero-copy NumPy view of an ``ANTsImage`` (via ``.view()``) or array."""
    if hasattr(img_or_arr, "view") and callable(img_or_arr.view) and hasattr(img_or_arr, "spacing"):
        return img_or_arr.view()
    if hasattr(img_or_arr, "numpy") and callable(img_or_arr.numpy):
        return img_or_arr.numpy()
    return np.asarray(img_or_arr)


def roi_mean_from_masked_timeseries(
    flat_timeseries: np.ndarray,
    mask: Any,
    roi_label_image: Any,
) -> tuple[np.ndarray, list[int]]:
    """Extract ``(mean_roi, roi_ids)`` directly from a ``(n_timepoints, n_mask_voxels)`` masked array.

    Avoids materializing a multi-gigabyte 4-D ``ANTsImage`` when the caller already holds the
    brain-masked ``(T, V_mask)`` time-series matrix (e.g. ``antsxfunctional.rsfmri``). Voxels with
    ``roi_label > 0`` outside ``mask`` (if any) have zero signal in a brain-masked residual volume;
    pass ``roi_label_image`` already masked to ``mask`` (standard in ``rsfmri``/``TaskfMRI``) for
    exact equivalence with :func:`roi_mean_timeseries` on the zero-filled 4-D volume.
    """
    mask_arr = _as_readonly_array(mask) > 0
    label_arr = _as_readonly_array(roi_label_image)
    if mask_arr.shape != label_arr.shape:
        raise ValueError(
            f"roi_mean_from_masked_timeseries: label grid {label_arr.shape} != mask grid {mask_arr.shape}"
        )
    if not np.array_equal(label_arr, np.floor(label_arr)):
        values = np.unique(label_arr)
        raise ValueError(
            "roi_mean_from_masked_timeseries: labels must be integer-valued "
            f"(got e.g. {values[values != np.round(values)][:3].tolist()})"
        )
    ts_tv = np.asarray(flat_timeseries)
    n_t, n_m = int(ts_tv.shape[0]), int(ts_tv.shape[1])
    lbl_in_mask = label_arr[mask_arr]
    if lbl_in_mask.shape[0] != n_m:
        raise ValueError(
            f"roi_mean_from_masked_timeseries: flat_timeseries has {n_m} columns, mask has {lbl_in_mask.shape[0]}"
        )
    pos_in_mask = lbl_in_mask > 0
    if not np.any(pos_in_mask):
        return np.zeros((n_t, 0), dtype=np.float64), []

    # Check if any positive ROI voxel lies outside `mask_arr` (if so, its signal is 0 in a masked 4-D image,
    # so denominator is total voxel count of that ROI in `label_arr`, while numerator sums over `mask_arr`).
    fg_lbl_in_mask = lbl_in_mask[pos_in_mask].astype(np.int64, copy=False)
    fg_ts_vt = ts_tv[:, pos_in_mask].T
    mean_in_mask, roi_ids = _project_voxel_timeseries_to_rois(fg_ts_vt, fg_lbl_in_mask)
    outside_pos = (label_arr > 0) & (~mask_arr)
    if np.any(outside_pos):
        all_pos_lbl = label_arr[label_arr > 0].astype(np.int64, copy=False)
        u_all, cnt_all = np.unique(all_pos_lbl, return_counts=True)
        u_in, cnt_in = np.unique(fg_lbl_in_mask, return_counts=True)
        in_map = dict(zip(u_in.tolist(), range(len(u_in))))
        out_full = np.zeros((n_t, len(u_all)), dtype=np.float64)
        for j, (lid, c_tot) in enumerate(zip(u_all.tolist(), cnt_all.tolist())):
            if lid in in_map:
                idx_in = in_map[lid]
                out_full[:, j] = mean_in_mask[:, idx_in] * (float(cnt_in[idx_in]) / float(c_tot))
        return out_full, [int(v) for v in u_all]
    return mean_in_mask, roi_ids


def roi_mean_timeseries(timeseries_image: Any, roi_label_image: Any) -> tuple[np.ndarray, list[int]]:
    """Mean signal over each ROI at every time point (vectorized O(V_fg * T) sparse projection).

    Parameters
    ----------
    timeseries_image : ants.ANTsImage
        4-D timeseries (time on the last axis), e.g. rsfMRI or an ASL series.
    roi_label_image : ants.ANTsImage
        3-D integer-valued label image on the same voxel grid: its shape, spacing and origin
        must match the first three axes of the timeseries (ValueError otherwise). Labels <= 0
        are excluded.

    Returns
    -------
    (mean_roi, roi_ids) : (np.ndarray of shape (n_timepoints, n_rois), list of int)
        ``roi_ids`` are the sorted positive label values; ``mean_roi`` is float64.
    """
    ts_arr = _as_readonly_array(timeseries_image)
    label_arr = _as_readonly_array(roi_label_image)
    if ts_arr.shape[:3] != label_arr.shape:
        raise ValueError(f"roi_mean_timeseries: label grid {label_arr.shape} does not match the "
                         f"timeseries grid {ts_arr.shape[:3]}")
    for name, a, b in (("spacing", timeseries_image.spacing[:3], roi_label_image.spacing),
                       ("origin", timeseries_image.origin[:3], roi_label_image.origin)):
        if not np.allclose(a, b, atol=1e-4):
            raise ValueError(f"roi_mean_timeseries: label {name} {tuple(b)} does not match the "
                             f"timeseries grid {tuple(a)}")
    if not np.array_equal(label_arr, np.floor(label_arr)):
        values = np.unique(label_arr)
        raise ValueError("roi_mean_timeseries: labels must be integer-valued "
                         f"(got e.g. {values[values != np.round(values)][:3].tolist()})")

    n_t = int(ts_arr.shape[-1])
    if torch is not None:
        from ._aot import get_aot_ext

        _c = get_aot_ext()
        if _c is not None:
            ts_dt = np.float32 if ts_arr.dtype == np.float32 else np.float64
            ts_t = torch.from_numpy(np.ascontiguousarray(ts_arr, dtype=ts_dt))
            lbl_t = torch.from_numpy(np.ascontiguousarray(label_arr, dtype=np.int64))
            mean_t, ids_t = _c.roi_mean_timeseries_4d_cpu(ts_t, lbl_t)
            return np.ascontiguousarray(mean_t.numpy(), dtype=np.float64), [int(v) for v in ids_t.tolist()]

    fg_mask = label_arr > 0
    if not np.any(fg_mask):
        return np.zeros((n_t, 0), dtype=np.float64), []

    fg_lbl = label_arr[fg_mask].astype(np.int64, copy=False)
    fg_ts = ts_arr[fg_mask, :]
    return _project_voxel_timeseries_to_rois(fg_ts, fg_lbl)


def correlation_matrix_wide_from_image(
    timeseries_image: Any,
    roi_label_image: Any,
    prefix: str = "Corr_",
    device: str = "cpu",
    label_names: Mapping[int, str] | pd.DataFrame | None = None,
) -> pd.DataFrame:
    """One-row dataframe of pairwise ROI correlations from a 4-D timeseries ANTsImage and a
    3-D ROI label ANTsImage.

    Extracts each ROI's mean timeseries via :func:`roi_mean_timeseries`, then delegates to
    :func:`correlation_matrix_wide_from_timeseries`.
    """
    mean_roi, roi_ids = roi_mean_timeseries(timeseries_image, roi_label_image)
    return correlation_matrix_wide_from_timeseries(
        mean_roi, roi_ids, prefix=prefix, device=device, label_names=label_names
    )


_GEOM_COLUMNS = [
    "VolumeInVoxels",
    "VolumeInMillimeters",
    "SurfaceAreaInMillimetersSquared",
    "Eccentricity",
    "Elongation",
    "Roundness",
    "Flatness",
    "Centroid_x",
    "Centroid_y",
    "Centroid_z",
    "AxesLength_x",
    "AxesLength_y",
    "AxesLength_z",
    "BoundingBoxLower_x",
    "BoundingBoxLower_y",
    "BoundingBoxLower_z",
    "BoundingBoxUpper_x",
    "BoundingBoxUpper_y",
    "BoundingBoxUpper_z",
]


def label_geometry_moments_3d(
    label_image: Any,
    scalar_images: Any = None,
    *,
    expected_labels: Sequence[int] | None = None,
    spacing: Sequence[float] | None = None,
    origin: Sequence[float] | None = None,
    direction: Any = None,
) -> pd.DataFrame:
    """Single-pass ``O(N)`` multithreaded 3D label geometry, principal inertia moments, and
    multi-channel companion scalar means.

    Matches ``ants.label_geometry_measures`` physical LPS centroids, volumes, bounding boxes, and
    second-moment shape descriptors (``AxesLength_x/y/z``, ``Flatness``, ``Elongation``,
    ``Eccentricity``) plus physical face-area-weighted exposed surface area
    (``SurfaceAreaInMillimetersSquared``) and simultaneous per-label means across any number of
    companion scalar volumes in one memory sweep with ``0.0`` thread-count drift.

    Parameters
    ----------
    label_image : ants.ANTsImage, np.ndarray, or torch.Tensor
        3D integer label volume (labels ``<= 0`` treated as background).
    scalar_images : ANTsImage, array, Sequence, or Mapping[str, Any], optional
        - ``None``: geometry columns only.
        - Single image/array: adds ``MeanIntensity``.
        - ``Sequence`` of ``M`` images/arrays: adds ``ScalarMean_0 .. ScalarMean_{M-1}``.
        - ``Mapping[str, image]``: adds one mean column per mapping key.
    expected_labels : sequence of int, optional
        If supplied, output rows follow ``expected_labels`` in exact order (absent labels receive
        ``VolumeInVoxels=0``, ``VolumeInMillimeters=0.0``, ``SurfaceAreaInMillimetersSquared=0.0``,
        and ``NaN`` for shape/centroid/scalar columns).
    spacing, origin, direction : optional
        Physical header overrides when ``label_image`` is a raw array or tensor.
    """
    is_ants = hasattr(label_image, "spacing") and hasattr(label_image, "origin") and hasattr(label_image, "direction")
    lbl_arr = _as_readonly_array(label_image)
    if lbl_arr.ndim != 3:
        raise ValueError(f"label_geometry_moments_3d expects a 3D label volume, got shape {lbl_arr.shape}")

    eff_sp = (
        np.asarray(spacing, dtype=np.float64).reshape(3)
        if spacing is not None
        else (np.asarray(label_image.spacing[:3], dtype=np.float64) if is_ants else np.ones(3, dtype=np.float64))
    )
    eff_orig = (
        np.asarray(origin, dtype=np.float64).reshape(3)
        if origin is not None
        else (np.asarray(label_image.origin[:3], dtype=np.float64) if is_ants else np.zeros(3, dtype=np.float64))
    )
    eff_dir = (
        np.asarray(direction, dtype=np.float64).reshape(3, 3)
        if direction is not None
        else (np.asarray(label_image.direction, dtype=np.float64)[:3, :3] if is_ants else np.eye(3, dtype=np.float64))
    )

    scalar_names: list[str] = []
    scalar_list: list[np.ndarray] = []
    if scalar_images is not None:
        if isinstance(scalar_images, Mapping):
            for k, v in scalar_images.items():
                scalar_names.append(str(k))
                scalar_list.append(_as_readonly_array(v))
        elif isinstance(scalar_images, (list, tuple)):
            for idx, v in enumerate(scalar_images):
                scalar_names.append(f"ScalarMean_{idx}")
                scalar_list.append(_as_readonly_array(v))
        else:
            scalar_names.append("MeanIntensity")
            scalar_list.append(_as_readonly_array(scalar_images))

    for idx, s_arr in enumerate(scalar_list):
        if s_arr.shape != lbl_arr.shape:
            raise ValueError(
                f"label_geometry_moments_3d: scalar image '{scalar_names[idx]}' shape {s_arr.shape} "
                f"!= label shape {lbl_arr.shape}"
            )

    if torch is None:
        raise ImportError("label_geometry_moments_3d requires PyTorch.")

    from ._aot import get_aot_ext

    _c = get_aot_ext()
    if _c is not None:
        transpose_f = bool(
            lbl_arr.flags.f_contiguous
            and not lbl_arr.flags.c_contiguous
            and all(s.flags.f_contiguous and not s.flags.c_contiguous for s in scalar_list)
        )
        lbl_view = lbl_arr.T if transpose_f else np.ascontiguousarray(lbl_arr)
        if lbl_view.dtype not in (np.uint8, np.int8, np.int16, np.uint16, np.int32, np.uint32, np.int64):
            lbl_view = np.ascontiguousarray(lbl_view, dtype=np.int64)
        lbl_t = torch.as_tensor(lbl_view)
        sc_tensors = []
        for s in scalar_list:
            sv = s.T if transpose_f else np.ascontiguousarray(s)
            if sv.dtype not in (np.float32, np.float64):
                sv = np.ascontiguousarray(sv, dtype=np.float64)
            sc_tensors.append(torch.as_tensor(sv))
        sp_arg = eff_sp[::-1] if transpose_f else eff_sp
        dir_arg = eff_dir[:, ::-1] if transpose_f else eff_dir
        orig_t = torch.from_numpy(np.ascontiguousarray(eff_orig, dtype=np.float64))
        sp_t = torch.from_numpy(np.ascontiguousarray(sp_arg, dtype=np.float64))
        dir_t = torch.from_numpy(np.ascontiguousarray(dir_arg, dtype=np.float64))
        ids_t, geom_t, sc_t = _c.label_geometry_moments_3d(lbl_t, sc_tensors, orig_t, sp_t, dir_t)
        ids_np = ids_t.numpy()
        geom_np = geom_t.numpy()
        if transpose_f and geom_np.shape[0] > 0:
            geom_np = geom_np.copy()
            geom_np[:, [13, 15]] = geom_np[:, [15, 13]]
            geom_np[:, [16, 18]] = geom_np[:, [18, 16]]
        sc_np = sc_t.numpy()
    else:
        present = sorted(int(v) for v in np.unique(lbl_arr) if v > 0)
        ids_np = np.asarray(present, dtype=np.int64)
        geom_np = np.zeros((len(present), 19), dtype=np.float64)
        sc_np = np.zeros((len(present), len(scalar_list)), dtype=np.float64)
        m_mat = eff_dir @ np.diag(eff_sp)
        vox_vol = abs(float(np.linalg.det(m_mat)))
        area_x = float(np.linalg.norm(np.cross(m_mat[:, 1], m_mat[:, 2])))
        area_y = float(np.linalg.norm(np.cross(m_mat[:, 2], m_mat[:, 0])))
        area_z = float(np.linalg.norm(np.cross(m_mat[:, 0], m_mat[:, 1])))
        for r_i, lid in enumerate(present):
            msk = lbl_arr == lid
            coords = np.argwhere(msk)
            cnt = int(coords.shape[0])
            vol_mm3 = cnt * vox_vol
            p_pad = np.pad(msk, 1, mode="constant", constant_values=False)
            ex = int(np.sum(msk & (~p_pad[:-2, 1:-1, 1:-1])) + np.sum(msk & (~p_pad[2:, 1:-1, 1:-1])))
            ey = int(np.sum(msk & (~p_pad[1:-1, :-2, 1:-1])) + np.sum(msk & (~p_pad[1:-1, 2:, 1:-1])))
            ez = int(np.sum(msk & (~p_pad[1:-1, 1:-1, :-2])) + np.sum(msk & (~p_pad[1:-1, 1:-1, 2:])))
            surf = ex * area_x + ey * area_y + ez * area_z
            rnd = (float(np.cbrt(36.0 * np.pi * vol_mm3 * vol_mm3)) / surf) if surf > 0.0 else 0.0
            pts = coords.astype(np.float64) @ m_mat.T + eff_orig[None, :]
            cent = pts.mean(axis=0)
            centered = pts - cent[None, :]
            cov = (centered.T @ centered) / float(cnt)
            eigs = np.clip(np.linalg.eigvalsh(cov), 0.0, None)
            l0, l1, l2 = float(eigs[0]), float(eigs[1]), float(eigs[2])
            flat = float(np.sqrt(l1 / l0)) if l0 > 1e-15 else 0.0
            elong = float(np.sqrt(l2 / l1)) if l1 > 1e-15 else 0.0
            ecc = float(np.sqrt(max(0.0, 1.0 - (l1 * l1) / (l2 * l2)))) if l2 > 1e-15 else 0.0
            lo = coords.min(axis=0)
            hi = coords.max(axis=0)
            geom_np[r_i] = [
                cnt, vol_mm3, surf, ecc, elong, rnd, flat,
                cent[0], cent[1], cent[2],
                4.0 * np.sqrt(l0), 4.0 * np.sqrt(l1), 4.0 * np.sqrt(l2),
                lo[0], lo[1], lo[2], hi[0], hi[1], hi[2],
            ]
            for m_i, s_arr in enumerate(scalar_list):
                sc_np[r_i, m_i] = float(np.asarray(s_arr[msk], dtype=np.float64).mean())

    def _build_df(ids_col: np.ndarray, g_mat: np.ndarray, s_mat: np.ndarray) -> pd.DataFrame:
        data: dict[str, Any] = {"Label": ids_col.astype(np.int64)}
        for c_i, cname in enumerate(_GEOM_COLUMNS):
            col_v = g_mat[:, c_i]
            if cname == "VolumeInVoxels" or cname.startswith("BoundingBox"):
                if not np.isnan(col_v).any():
                    data[cname] = col_v.astype(np.int64)
                else:
                    data[cname] = col_v
            else:
                data[cname] = col_v
        for m_i, sname in enumerate(scalar_names):
            data[sname] = s_mat[:, m_i]
        return pd.DataFrame(data)

    if expected_labels is None:
        return _build_df(ids_np, geom_np, sc_np)

    exp_ids = np.asarray([int(x) for x in expected_labels if int(x) > 0], dtype=np.int64)
    row_lookup = {int(lid): idx for idx, lid in enumerate(ids_np.tolist())}
    g_exp = np.full((len(exp_ids), 19), np.nan, dtype=np.float64)
    g_exp[:, 0] = 0.0
    g_exp[:, 1] = 0.0
    g_exp[:, 2] = 0.0
    s_exp = np.full((len(exp_ids), len(scalar_names)), np.nan, dtype=np.float64)
    for out_i, lid in enumerate(exp_ids.tolist()):
        src_i = row_lookup.get(int(lid))
        if src_i is not None:
            g_exp[out_i] = geom_np[src_i]
            if scalar_names:
                s_exp[out_i] = sc_np[src_i]
    df_out = _build_df(exp_ids, g_exp, s_exp)
    df_out["VolumeInVoxels"] = df_out["VolumeInVoxels"].astype(np.int64)
    return df_out
