"""Raman spectroscopy simulation (JAX port of IndPenSim_V2.01/Raman_Sim.m).

Design spec: docs/superpowers/specs/2026-04-20-raman-pls-port-design.md
"""
from __future__ import annotations
from pathlib import Path

__all__ = [
    "WAVENUMBER_MAX",
    "load_reference_spectrum",
    "raman_step_noise_free",
    "_smooth_matlab",
    "_noise_step",
    "raman_step",
]

import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float
import numpy as np


WAVENUMBER_MAX = 2200
DATA_DIR = Path(__file__).parent / "data"


def _baseline(wavenumbers: Float[Array, "N"]) -> Float[Array, "N"]:
    """Raman_Sim.m lines 10-11:  Intensity_shift1(j) = exp(j/(N*0.5)) - 0.5.

    With N=2200 this simplifies to  exp(j/1100) - 0.5.
    """
    return jnp.exp(wavenumbers / 1100.0) - 0.5


def _gaussian_peak(
    wavenumbers: Float[Array, "N"],
    center: float,
    width: float,
    scale: float = 1.0,
) -> Float[Array, "N"]:
    """Unit-normalized Gaussian peak centered at `center` with stdev = width/2.

    Matches the per-peak inner loop in Raman_Sim.m (e.g. lines 95-97):
        (std*sqrt(2*pi))^-1 * exp(-0.5*((x - mean)/std)^2)

    Also reproduces MATLAB's explicit truncation window of ±2*width around the
    center. For narrow peaks (e.g. width=60 ⇒ truncation at ±4σ) the Gaussian
    tails are still ~1e-4 of peak height, so truncation is NOT machine-precision
    irrelevant; we must match MATLAB bit-for-bit.
    """
    std = width / 2.0
    prefactor = scale / (std * jnp.sqrt(2.0 * jnp.pi))
    raw = prefactor * jnp.exp(-0.5 * ((wavenumbers - center) / std) ** 2)
    in_window = jnp.abs(wavenumbers - center) <= 2.0 * width
    return jnp.where(in_window, raw, 0.0)


def load_reference_spectrum() -> Float[Array, "2200"]:
    """Load the baked-in Raman reference spectrum fixture.

    File produced by `scripts/build_fixtures.py` from
    `IndPenSim_V2.01/reference_Specra.txt` (column 2, first 2200 rows).
    """
    arr = np.load(DATA_DIR / "reference_spectra.npy")
    # Default float dtype: float64 only when x64 is on (see penicillin_gym.precision).
    return jnp.asarray(arr, dtype=jnp.result_type(float))


# -------- deterministic scaling coefficients (from Raman_Sim.m lines 18-32) --------
_BASELINE_A = -0.00178143846614472 * 0.1  # Biomass coefficient
_BASELINE_B =  1.05644816081515           # Penicillin coefficient
_BASELINE_C = -0.0681439987249108 * 0.1   # Viscosity coefficient
_BASELINE_D = -0.02                       # Time coefficient
_SCALING_FACTOR = 370000.0
_GLUC_INCREASE  = 800000.0 * 3.0 / 1400.0
_PAA_INCREASE   = 1700000.0 / 1000.0
_PROD_INCREASE  = 100000.0
_K_G = 0.005

# Precomputed peak tables (center, width, scale)
_PEAKS_GLUCOSE = [(219.0, 70.0, 1.0), (639.0, 20.0, 1.0/4.3), (1053.0, 100.0, 1.0)]
_PEAKS_PAA     = [(419.0, 60.0, 1.0), (839.0, 15.0, 1.0/4.3)]
_PEAKS_PROD    = [(800.0, 30.0, 1.0), (1200.0, 30.0, 1.0)]


def _sum_peaks(wavenumbers, spec):
    total = jnp.zeros_like(wavenumbers)
    for (center, width, scale) in spec:
        total = total + _gaussian_peak(wavenumbers, center, width, scale)
    return total


def raman_step_noise_free(
    P: float, X: float, viscosity: float, S: float, PAA: float,
    k: int, h: float, T: float,
) -> Float[Array, "2200"]:
    """Deterministic Raman spectrum (no stochastic noise). Cycle-4 test target.

    Mirrors Raman_Sim.m with the random-walk noise term set to zero.
    """
    w = jnp.arange(1, WAVENUMBER_MAX + 1, dtype=jnp.result_type(float))

    P_s   = P / 40.0
    X_s   = X / 40.0
    Vis_s = viscosity / 100.0
    Time_s = k / (T / h)

    intensity_inc = (_BASELINE_A*X_s + _BASELINE_B*P_s
                     + _BASELINE_C*Vis_s + _BASELINE_D*Time_s)
    base = intensity_inc * _baseline(w) * _SCALING_FACTOR + load_reference_spectrum()

    g_peaks   = _sum_peaks(w, _PEAKS_GLUCOSE)
    paa_peaks = _sum_peaks(w, _PEAKS_PAA)
    p_peaks   = _sum_peaks(w, _PEAKS_PROD)

    spectrum = (
        base
        + g_peaks   * _GLUC_INCREASE * S / (_K_G + S)
        + paa_peaks * _PAA_INCREASE * PAA
        + p_peaks   * _PROD_INCREASE * P
    )
    return spectrum


def _smooth_matlab(x: Float[Array, "N"], span: int = 25) -> Float[Array, "N"]:
    """Replicate MATLAB/Octave smooth(x, span) with the shrinking-window rule.

    Rules (from MATLAB smooth() docs):
      - span must be odd; if even, MATLAB subtracts 1.
      - Endpoint i uses a window of size min(2*i+1, span) centered at i, but
        never extending past the array boundaries.

    Implementation: for each index i, compute the half-width
        hw_i = min(i, N-1-i, (span-1)//2)
    and take the mean over [i-hw_i, i+hw_i].
    """
    span = span - (span % 2 == 0)  # force odd
    n = x.shape[0]
    half = (span - 1) // 2

    idx = jnp.arange(n)
    hw = jnp.minimum(jnp.minimum(idx, n - 1 - idx), half)

    prefix = jnp.concatenate([jnp.zeros(1, dtype=x.dtype), jnp.cumsum(x)])
    lo = idx - hw
    hi = idx + hw + 1
    window_sum = prefix[hi] - prefix[lo]
    window_len = (hi - lo).astype(x.dtype)
    return window_sum / window_len


def _noise_step(key: jr.PRNGKey, n: int = WAVENUMBER_MAX) -> Float[Array, "N"]:
    """Per-step noise: smoothed cumulative sum of {+50, 0, -50} random steps.

    Matches Raman_Sim.m lines 48-64 (MATLAB randi(3) mapped 1→0, 2→+50, 3→-50).
    JAX uses randint(0, 3) → 0,1,2; we map 0→0, 1→+50, 2→-50.
    """
    rand_ints = jr.randint(key, (n,), minval=0, maxval=3)
    steps = jnp.where(rand_ints == 1, 50.0, jnp.where(rand_ints == 2, -50.0, 0.0))
    walk = jnp.cumsum(steps)
    return _smooth_matlab(walk, 25) * 10.0  # Raman_Sim.m line 69


def raman_step(
    key: jr.PRNGKey,
    P: float, X: float, viscosity: float, S: float, PAA: float,
    k: int, h: float, T: float,
) -> Float[Array, "2200"]:
    """Full Raman spectrum at step k. Port of Raman_Sim.m.

    Decomposes as: raman_step_noise_free(...) + _noise_step(key).
    """
    det = raman_step_noise_free(P=P, X=X, viscosity=viscosity, S=S, PAA=PAA,
                                 k=k, h=h, T=T)
    return det + _noise_step(key)
