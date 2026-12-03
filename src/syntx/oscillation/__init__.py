"""syntx.oscillation -- physiological oscillation estimators for 2-D multislice time series.

Image-agnostic estimators shared by antsxfunctional (BOLD cardiac/respiratory pulsatility, systemic low-frequency
oscillation lag) and antsxslowflow (harmonic flow models). Quality *measurements* of their outputs live in
``antsxqc.metrics`` (``waveform_peak_fraction``, ``waveform_spectral_entropy``, ``split_half_map_correlation``,
``gaussian_copula_mi``); quality *decisions* only in ``antsxqc``.

Ideas (not code) from rapidtide/happy (Aslan, Hocke, Frederick 2019; Tong & Frederick) and WHOCARES (Colenbier et al.
2022): slice-sorted driver waveforms, analytic-phase harmonic models, lag mapping with aligned-PCA refinement,
derivative-ratio delay, lag-search null distributions.
"""

from .harmonic_glm import (
    HarmonicDesign,
    HarmonicFit,
    fit_harmonic,
    fixed_frequency_theta,
    harmonic_design,
    harmonic_score_table,
    partial_r2_columns,
    orders_in_range,
    select_from_score_table,
    select_harmonic_count,
)
from .lag import (
    LaggedFit,
    LagMap,
    derivative_ratio_delay,
    despeckle_lags,
    lagged_regression,
    refine_regressor,
    shift_rows,
    xcorr_lag_map,
)
from .null import null_max_correlation, phase_randomize, spectral_surrogates
from .phase import (
    DriverEstimate,
    DriverPhase,
    estimate_driver,
    fuse_phases,
    instantaneous_phase,
    phase_at,
    signal_phase,
)
from .sampling import Waveform, alias_candidates, alias_frequency, slice_sorted_waveform
from .stats import (
    chi2_to_z,
    combine_fisher_p,
    information_score,
    lag1_autocorrelation,
    rician_correct_amplitude,
    safe_divide,
    wrap_phase,
)
from .timing import acquisition_times, distinct_slice_steps, slice_timing_from_sidecar
from .voxels import VoxelSeries, bandpass_columns, from_columns, normalized, prepare, smooth_columns

__all__ = [
    "DriverEstimate", "DriverPhase", "HarmonicDesign", "HarmonicFit", "LagMap", "LaggedFit", "Waveform",
    "acquisition_times", "alias_candidates", "alias_frequency", "chi2_to_z", "combine_fisher_p",
    "derivative_ratio_delay", "despeckle_lags", "distinct_slice_steps", "estimate_driver", "fit_harmonic",
    "fixed_frequency_theta", "harmonic_design", "harmonic_score_table", "information_score", "instantaneous_phase", "lag1_autocorrelation",
    "lagged_regression", "null_max_correlation", "orders_in_range", "phase_at", "phase_randomize", "refine_regressor",
    "rician_correct_amplitude", "safe_divide", "select_from_score_table", "select_harmonic_count", "shift_rows", "slice_sorted_waveform",
    "slice_timing_from_sidecar", "spectral_surrogates", "wrap_phase", "xcorr_lag_map",
    "VoxelSeries", "bandpass_columns", "from_columns", "normalized", "prepare", "smooth_columns",
    "partial_r2_columns", "fuse_phases", "signal_phase",
]
