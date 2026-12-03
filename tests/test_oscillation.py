"""syntx.oscillation on synthetic signals with known answers (aliasing, slice-sorted waveform recovery, driver-phase
vs fixed-frequency harmonic fits under heart-rate drift, lag recovery, null calibration)."""

from __future__ import annotations

import ants
import numpy as np
import pytest

from syntx.oscillation import (
    acquisition_times,
    alias_candidates,
    alias_frequency,
    derivative_ratio_delay,
    despeckle_lags,
    distinct_slice_steps,
    estimate_driver,
    fit_harmonic,
    fixed_frequency_theta,
    harmonic_design,
    instantaneous_phase,
    lagged_regression,
    null_max_correlation,
    orders_in_range,
    phase_at,
    refine_regressor,
    rician_correct_amplitude,
    select_harmonic_count,
    slice_sorted_waveform,
    xcorr_lag_map,
)

TR = 0.8
N_T = 300
N_Z = 16
STEPS = 8  # multiband factor 2


def _slice_timing():
    # interleaved step order within the TR; slices z and z+8 fire together (MB2)
    return np.array([((z % STEPS) * 3 % STEPS) * TR / STEPS for z in range(N_Z)])


def _cardiac_phase(t, f0=1.0, f1=4.0 / 3.0, T=N_T * TR):
    k = (f1 - f0) / T
    return 2 * np.pi * (f0 * t + 0.5 * k * t ** 2)


def _pulse(phi):
    return np.cos(phi) + 0.5 * np.cos(2 * phi - 0.7)


def _cardiac_series(seed=0, noise=0.5, vessel_frac=0.3):
    rng = np.random.default_rng(seed)
    times = acquisition_times(N_T, TR, _slice_timing())
    amp = (rng.random((8, 8, N_Z)) < vessel_frac).astype(float)
    phi = _cardiac_phase(times)  # (N_Z, N_T)
    data = 100.0 + amp[..., None] * _pulse(phi)[None, None, :, :] + noise * rng.standard_normal((8, 8, N_Z, N_T))
    data += 0.5 * np.linspace(0, 1, N_T)[None, None, None, :]  # slow drift
    return data, amp, times


# --- timing / aliasing ------------------------------------------------------------------------------------------------

def test_timing_and_steps():
    st = _slice_timing()
    t = acquisition_times(N_T, TR, st)
    assert t.shape == (N_Z, N_T)
    assert np.allclose(t[:, 1] - t[:, 0], TR)
    assert distinct_slice_steps(st) == STEPS
    with pytest.raises(ValueError):
        acquisition_times(10, TR, [0.0, TR])


def test_alias_round_trip():
    fs = 1.0 / TR
    fa = alias_frequency(1.1, fs)
    assert fa == pytest.approx(0.15, abs=1e-12)
    assert np.any(np.isclose(alias_candidates(fa, fs, (0.7, 1.8)), 1.1))


# --- waveform / phase -------------------------------------------------------------------------------------------------

def test_slice_sorted_waveform_recovers_drifting_cardiac():
    data, amp, times = _cardiac_series()
    wf = slice_sorted_waveform(data, None, times)
    assert wf.n_steps == STEPS
    assert wf.fs_hz == pytest.approx(STEPS / TR)
    truth = _pulse(_cardiac_phase(wf.times_s))
    assert np.corrcoef(wf.values, truth)[0, 1] > 0.9


def test_driver_phase_beats_fixed_frequency_under_drift():
    data, amp, times = _cardiac_series(seed=1)
    ph = instantaneous_phase(slice_sorted_waveform(data, None, times), (0.7, 1.8))
    assert 1.0 < np.median(ph.inst_freq_hz) < 4.0 / 3.0
    fit_drv = fit_harmonic(data, None, theta=phase_at(ph, times), harmonics=2)
    f_mean = 0.5 * (1.0 + 4.0 / 3.0)
    fit_fix = fit_harmonic(data, None, theta=fixed_frequency_theta(times, f_mean), harmonics=2)
    v = amp > 0
    a_drv = np.median(fit_drv.amplitude[v])
    a_fix = np.median(fit_fix.amplitude[v])
    assert abs(a_drv - 1.0) < 0.05          # planted fundamental amplitude 1
    assert a_fix < 0.5                       # fixed 2*pi*f*t dephases over a 60->80 bpm drift
    # second harmonic is recovered (0.5 planted); non-vessel voxels carry ~nothing after the noise-floor correction
    assert abs(np.median(fit_drv.harmonic_amplitudes[1][v]) - 0.5) < 0.05
    assert np.median(fit_drv.amplitude_rician[~v]) < 0.5 * np.median(fit_drv.amplitude[~v])
    assert np.all(fit_drv.amplitude_rician[v] <= fit_drv.amplitude[v] + 1e-12)
    assert np.median(fit_drv.evidence_z[v]) > 5.0 > np.median(fit_drv.evidence_z[~v])


def test_estimate_driver_multipass_and_image_io():
    data, amp, times = _cardiac_series(seed=2)
    img = ants.from_numpy(data.astype(np.float32), spacing=(2.0, 2.0, 3.0, TR))
    est = estimate_driver(img, None, times, (0.7, 1.8), n_passes=2)
    assert len(est.passes) == 2 and est.passes[1]["n_weighted_voxels"] > 0
    truth = _pulse(_cardiac_phase(est.waveform.times_s))
    assert np.corrcoef(est.waveform.values, truth)[0, 1] > 0.9
    fit = fit_harmonic(img, None, theta=phase_at(est.phase, times), harmonics=2)
    assert isinstance(fit.amplitude, ants.ANTsImage) and fit.amplitude.spacing == (2.0, 2.0, 3.0)
    # selection is the median information score over the mask: on vessel voxels the planted 2nd harmonic is chosen,
    # over the whole volume (70 % signal-free voxels) the penalty wins -- pass the mask the question is about
    vessel = ants.from_numpy(amp.astype(np.float32), spacing=(2.0, 2.0, 3.0))
    n, info = select_harmonic_count(img, vessel, theta=phase_at(est.phase, times), max_harmonics=4, method="bic")
    assert n == 2, info


def test_fixed_frequency_design_matches_slowflow_formula():
    t = acquisition_times(N_T, TR, _slice_timing())[3]
    f, H, rng_hz = 0.25, 3, (0.03, 0.6)
    # antsxslowflow.oscillation.api._build_harmonic_design, verbatim formula (golden reference)
    cols = []
    for h in range(1, H + 1):
        fh = f * h
        if fh < rng_hz[0] or fh > rng_hz[1]:
            continue
        cols += [np.sin(2.0 * np.pi * fh * t), np.cos(2.0 * np.pi * fh * t)]
    cols.append(np.ones_like(t))
    golden = np.column_stack(cols)
    des = harmonic_design(fixed_frequency_theta(t, f), orders=orders_in_range(f, H, rng_hz), drift_order=0)
    assert des.X.shape == golden.shape
    assert np.max(np.abs(des.X - golden)) < 1e-9
    # no harmonic in band -> intercept-only design, which slowflow's harmonic-count selection scores
    empty = harmonic_design(fixed_frequency_theta(t, 5.0), orders=orders_in_range(5.0, 2, rng_hz))
    assert empty.X.shape == (t.size, 1) and empty.pair_columns == []


def test_rician_port_matches_slowflow_semantics():
    a = np.array([0.0, 1.0, 2.0])
    assert np.allclose(rician_correct_amplitude(a, 0.5), np.sqrt(np.maximum(0, a ** 2 - 3 * 0.25)), atol=1e-6)
    assert np.allclose(rician_correct_amplitude(a, 0.0), a)


# --- lag --------------------------------------------------------------------------------------------------------------

def _lowpass_noise(rng, n, dt, band=(0.01, 0.15)):
    x = rng.standard_normal(n)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, d=dt)
    X[(f < band[0]) | (f > band[1])] = 0
    y = np.fft.irfft(X, n=n)
    return y / y.std()


def _lag_series(seed=0, tr=1.0, n_t=400, shape=(10, 10, 4), dmax=5.0, noise=0.3):
    rng = np.random.default_rng(seed)
    fine_dt = 0.05
    t_fine = np.arange(int((n_t * tr + 40) / fine_dt)) * fine_dt - 20.0
    r_fine = _lowpass_noise(rng, t_fine.size, fine_dt)
    t = np.arange(n_t) * tr
    d = rng.uniform(-dmax, dmax, size=shape)
    data = np.interp(t[None, None, None, :] - d[..., None], t_fine, r_fine)
    data = data + noise * rng.standard_normal(data.shape)
    return data, d, np.interp(t, t_fine, r_fine)


def test_xcorr_lag_recovery():
    data, d, r = _lag_series()
    lm = xcorr_lag_map(data, None, r, 1.0, lag_range_s=(-8, 8))
    assert np.sqrt(np.mean((lm.lag_s - d) ** 2)) < 0.25
    assert np.median(lm.strength) > 0.8 and np.all(np.isfinite(lm.width_s))


def test_derivative_ratio_delay_small_shifts():
    data, d, r = _lag_series(seed=1, dmax=1.5)
    est, meta = derivative_ratio_delay(data, None, r, 1.0)
    ok = np.isfinite(est)
    assert ok.mean() > 0.95
    assert np.sqrt(np.mean((est[ok] - d[ok]) ** 2)) < 0.25


def test_despeckle_repairs_outliers():
    data, d, r = _lag_series(seed=2)
    lm = xcorr_lag_map(data, None, r, 1.0, lag_range_s=(-8, 8))
    smooth = np.broadcast_to(np.linspace(-2, 2, 10)[:, None, None], d.shape).copy()
    rng = np.random.default_rng(3)
    idx = tuple(rng.integers(1, 9, size=(3, 8)) % np.array(d.shape)[:, None])
    speckled = smooth.copy()
    speckled[idx] += 8.0
    from syntx.oscillation import LagMap
    fixed = despeckle_lags(LagMap(lag_s=speckled, strength=lm.strength, width_s=lm.width_s), None)
    assert np.max(np.abs(fixed.lag_s[idx] - smooth[idx])) < 0.5
    assert fixed.meta["despeckled_voxels"] >= 1


def test_refine_regressor_improves_on_global_mean_and_lagged_regression_cleans():
    data, d, r = _lag_series(seed=4)
    gmean = data.reshape(-1, data.shape[-1]).mean(axis=0)
    lm = xcorr_lag_map(data, None, gmean, 1.0, lag_range_s=(-8, 8))
    r_ref = refine_regressor(data, None, lm, 1.0)
    # lags are only defined relative to the regressor, so compare shapes up to a shift: peak lagged correlation
    from syntx.oscillation.lag import _xcorr
    peak = lambda x: float(np.max(_xcorr(x[None], r, 8)[0]))  # noqa: E731
    assert peak(r_ref) > peak(gmean)
    fit = lagged_regression(data, None, r, d, 1.0)
    assert np.median(fit.r2) > 0.8
    assert np.median(np.std(fit.cleaned, axis=-1)) < 0.4  # planted noise sd 0.3


def test_null_max_correlation_calibrated_fpr():
    rng = np.random.default_rng(5)
    n_t, n_vox = 400, 2000
    r = _lowpass_noise(rng, n_t, 1.0)
    noise = np.stack([_lowpass_noise(rng, n_t, 1.0) for _ in range(n_vox)]).reshape(20, 25, 4, n_t)
    lm = xcorr_lag_map(noise, None, r, 1.0, lag_range_s=(-8, 8))

    def fpr(method):
        thr = np.quantile(null_max_correlation(r, 2000, 1.0, (-8, 8), np.random.default_rng(1), method), 0.95)
        return float(np.mean(lm.strength > thr))

    assert 0.02 < fpr("spectral") < 0.07   # nominal 0.05 (binomial SE ~0.005 at 2000 voxels)
    assert fpr("phaserandom") < 0.02       # exact-magnitude surrogates: conservative
    assert fpr("shuffle") > 0.2            # permutation ignores autocorrelation: anti-conservative


def test_smooth_columns_preserves_constants_and_does_not_leak():
    from syntx.oscillation import prepare, smooth_columns

    m = np.zeros((10, 10, 6), dtype=bool)
    m[2:8, 2:8, 1:5] = True
    t = np.arange(4.0)
    data = np.where(m[..., None], 3.0 + t, 100.0)  # in-mask series 3..6; constant 100 outside
    vs = prepare(data, m)
    out = smooth_columns(vs, 2.0).cpu().numpy() + vs.mean[None, :]
    assert np.allclose(out, (3.0 + t)[:, None], atol=1e-4)  # normalized convolution: no pull from the 100s


def test_device_kernels_match_numpy_reference_fit():
    # batched device OLS vs a direct float64 lstsq on one voxel
    data, amp, times = _cardiac_series(seed=3)
    th = _cardiac_phase(times)
    fit = fit_harmonic(data, None, theta=th, harmonics=2, drift_order=1)
    z, (i, j) = 5, (2, 3)
    X = harmonic_design(th[z], harmonics=2, drift_order=1).X
    b, *_ = np.linalg.lstsq(X, data[i, j, z], rcond=None)
    assert abs(fit.amplitude[i, j, z] - np.hypot(b[0], b[1])) < 1e-3 * max(1.0, np.hypot(b[0], b[1]))


def test_matmul_xcorr_equals_fft_xcorr():
    import torch

    from syntx.oscillation.lag import _xcorr, _xcorr_columns

    rng = np.random.default_rng(9)
    Y = rng.standard_normal((300, 50))
    r = rng.standard_normal(300)
    ref, _ = _xcorr(Y.T, r, 12)
    dev = _xcorr_columns(torch.as_tensor(Y, dtype=torch.float32), r, 12).numpy()
    assert np.max(np.abs(dev - ref)) < 1e-5


def test_signal_phase_and_fuse_phases():
    from syntx.oscillation import fuse_phases, signal_phase

    rng = np.random.default_rng(12)
    t = np.arange(450) * 0.8 + 0.4
    true = 2 * np.pi * 0.27 * t
    a = signal_phase(np.cos(true) + 0.3 * rng.standard_normal(t.size), t, (0.15, 0.5))
    b = signal_phase(-np.cos(true - 0.9) + 1.5 * rng.standard_normal(t.size), t, (0.15, 0.5))  # sign flip + delay
    fused, audit = fuse_phases([(a, 10.0), (b, 1.0)])
    plv = lambda ph: abs(np.mean(np.exp(1j * (ph - true))))  # noqa: E731
    assert plv(fused.phase_unwrapped) >= 0.95 * plv(a.phase_unwrapped)
    assert audit["plv_to_first"][0] == pytest.approx(1.0)
    with pytest.raises(ValueError):
        signal_phase(np.ones(20), np.arange(20) * 4.0, (0.15, 0.5))  # Nyquist 0.125 Hz: no room


def test_voxelseries_subset():
    from syntx.oscillation import prepare

    data = np.random.default_rng(1).random((6, 6, 4, 10))
    m = np.zeros((6, 6, 4), bool)
    m[1:5, 1:5, :] = True
    vs = prepare(data, None)
    sub = vs.subset(m)
    assert sub.n_vox == int(m.sum())
    assert np.allclose(sub.Y.cpu().numpy() + sub.mean[None, :], data[m].T, atol=1e-5)
