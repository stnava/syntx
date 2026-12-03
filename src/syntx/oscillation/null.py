"""Null distributions for peak statistics that include the search over lag (cf. rapidtide ``calcnullsimfunc``).

A voxel's peak cross-correlation is the maximum over the lag window, so its null is not the null of a single
correlation. Surrogates of the regressor are correlated with the original over the same window; the distribution of
their maxima is the null. The surrogate type matters for autocorrelated (BOLD-like) data -- measured on band-limited
noise (0.01-0.15 Hz, 400 frames, +-8 s window, 2000 independent voxels, nominal 5 %):

- ``"spectral"`` (default): Gaussian surrogates whose expected power spectrum is the regressor's periodogram smoothed
  over ``smooth_bins``; each surrogate has its own random periodogram, as independent noise does. FPR 0.029.
- ``"phaserandom"``: the regressor's exact Fourier magnitudes with random phases. Surrogate and regressor then share
  every spectral peak, inflating the null. Conservative: FPR 0.0005.
- ``"shuffle"``: permutation; destroys autocorrelation. Anti-conservative for autocorrelated data: FPR 0.50.
"""

from __future__ import annotations

import numpy as np

from .lag import _xcorr


def phase_randomize(x: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` surrogates of ``x`` with its exact amplitude spectrum and uniformly random Fourier phases, (n, len(x))."""
    x = np.asarray(x, dtype=np.float64).ravel()
    X = np.fft.rfft(x - x.mean())
    ph = rng.uniform(0.0, 2 * np.pi, size=(int(n), X.size))
    ph[:, 0] = 0.0
    if x.size % 2 == 0:
        ph[:, -1] = 0.0
    return np.fft.irfft(np.abs(X)[None, :] * np.exp(1j * ph), n=x.size, axis=1) + x.mean()


def spectral_surrogates(x: np.ndarray, n: int, rng: np.random.Generator, smooth_bins: int = 7) -> np.ndarray:
    """``n`` Gaussian surrogates whose expected power spectrum is the periodogram of ``x`` smoothed over
    ``smooth_bins`` frequency bins, (n, len(x))."""
    x = np.asarray(x, dtype=np.float64).ravel()
    X = np.fft.rfft(x - x.mean())
    k = max(int(smooth_bins), 1)
    amp = np.sqrt(np.convolve(np.abs(X) ** 2, np.ones(k) / k, mode="same"))
    amp[0] = 0.0
    Z = (rng.standard_normal((int(n), X.size)) + 1j * rng.standard_normal((int(n), X.size))) / np.sqrt(2.0)
    return np.fft.irfft(amp[None, :] * Z, n=x.size, axis=1)


def null_max_correlation(
    regressor: np.ndarray,
    n_null: int,
    tr_s: float,
    lag_range_s: tuple[float, float],
    rng: np.random.Generator,
    method: str = "spectral",
) -> np.ndarray:
    """Maxima over ``lag_range_s`` of the correlation between surrogates and ``regressor`` (length ``n_null``)."""
    r = np.asarray(regressor, dtype=np.float64).ravel()
    if method == "spectral":
        S = spectral_surrogates(r, n_null, rng)
    elif method == "phaserandom":
        S = phase_randomize(r, n_null, rng)
    elif method == "shuffle":
        S = np.stack([rng.permutation(r) for _ in range(int(n_null))])
    else:
        raise ValueError("method must be 'spectral', 'phaserandom' or 'shuffle'")
    tr = float(tr_s)
    max_shift = int(np.ceil(max(abs(lag_range_s[0]), abs(lag_range_s[1])) / tr)) + 1
    cc, shifts = _xcorr(S, r, max_shift)
    allowed = (shifts * tr >= lag_range_s[0]) & (shifts * tr <= lag_range_s[1])
    return np.max(cc[:, allowed], axis=1)
