"""PLS regression predictor for PAA concentration (port of Substrate_prediction.m).

Design spec: docs/superpowers/specs/2026-04-20-raman-pls-port-design.md
"""
from __future__ import annotations
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float


DATA_DIR = Path(__file__).parent / "data"


# --------------------------------------------------------------------------
# Savitzky-Golay primitives (port of MATLAB sgolayfilt(x, 2, 5)).
#
# Analytical SG coefficients for polyorder=2, window_length=5:
#   - Interior: central row of the SG convolution matrix
#   - Edges:    first two / last two rows of the SG matrix applied to the
#               first / last 5 samples. This matches MATLAB / scipy
#               `mode="interp"` behavior (polynomial extrapolation at boundaries).
# --------------------------------------------------------------------------
# Stored as numpy float64 so the constants survive being imported before
# jax.config.update("jax_enable_x64", True). If we used jnp.array here, the
# values would be materialized as float32 when x64 is off, poisoning all
# downstream precision.  Promotion to float64 happens on first use inside
# a jnp op that has a float64 input (e.g. _savgol_filter called with
# float64 spectrum).
_SG_COEFFS_CENTER = np.asarray([-3.0, 12.0, 17.0, 12.0, -3.0], dtype=np.float64) / 35.0

_SG_EDGE_0 = np.asarray([31.0,  9.0, -3.0, -5.0,  3.0], dtype=np.float64) / 35.0
_SG_EDGE_1 = np.asarray([ 9.0, 13.0, 12.0,  6.0, -5.0], dtype=np.float64) / 35.0
_SG_EDGE_M = np.asarray([-5.0,  6.0, 12.0, 13.0,  9.0], dtype=np.float64) / 35.0
_SG_EDGE_N = np.asarray([ 3.0, -5.0, -3.0,  9.0, 31.0], dtype=np.float64) / 35.0


def _savgol_filter(x: Float[Array, "N"]) -> Float[Array, "N"]:
    """Savitzky-Golay filter, polyorder=2, frame=5. Matches MATLAB sgolayfilt(x, 2, 5)
    and scipy.signal.savgol_filter(x, 5, 2, mode="interp").

    Interior points: valid 5-point convolution.
    Boundary points (first 2 and last 2): dedicated SG boundary rows applied to the
    first 5 and last 5 samples respectively.
    """
    # Interior: valid convolution, length N-4
    interior = jnp.convolve(x, _SG_COEFFS_CENTER[::-1], mode="valid")

    edge_0 = jnp.dot(_SG_EDGE_0, x[:5])
    edge_1 = jnp.dot(_SG_EDGE_1, x[:5])
    edge_m = jnp.dot(_SG_EDGE_M, x[-5:])
    edge_n = jnp.dot(_SG_EDGE_N, x[-5:])

    return jnp.concatenate([
        jnp.array([edge_0, edge_1]),
        interior,
        jnp.array([edge_m, edge_n]),
    ])


def _savgol_diff(spectrum: Float[Array, "N"]) -> Float[Array, "N_minus_1"]:
    """Substrate_prediction.m lines 7-9:  sgolayfilt(spec, 2, 5) then diff."""
    return jnp.diff(_savgol_filter(spectrum))


# MATLAB Substrate_prediction.m line 10: indices [350:500 800:860] (1-indexed, inclusive)
_BAND_A = slice(349, 500)   # length 151
_BAND_B = slice(799, 860)   # length 61


def _paa_bands(diff_spectrum: Float[Array, "N_minus_1"]) -> Float[Array, "212"]:
    """Concatenated PAA-sensitive bands of the diffed spectrum."""
    return jnp.concatenate([diff_spectrum[_BAND_A], diff_spectrum[_BAND_B]])


def load_pls_coefficients() -> Float[Array, "212"]:
    """Load the 4-latent-variable row of the PLS coefficient matrix b.

    File produced by `scripts/build_fixtures.py` from
    `IndPenSim_V2.01/PAA_PLS_model.mat` field `b`, row index 3 (MATLAB No_LV=4).
    """
    arr = np.load(DATA_DIR / "paa_pls_coeffs.npy")
    # Default float dtype: float64 only when x64 is on (see penicillin_gym.precision).
    return jnp.asarray(arr, dtype=jnp.result_type(float))


def pls_step(spectrum: Float[Array, "2200"]) -> Float[Array, ""]:
    """PLS PAA-concentration prediction from a Raman spectrum (scalar output).

    Pipeline (Substrate_prediction.m lines 7-12):
      1. Savitzky-Golay filter (polyorder 2, window 5)
      2. First finite difference
      3. Extract bands [349:500] ∪ [799:860]  (length 212)
      4. Dot product with 4-LV PLS coefficients b[4,:]
    """
    diffed = _savgol_diff(spectrum)
    bands  = _paa_bands(diffed)
    b      = load_pls_coefficients()
    return jnp.dot(bands, b)


def pls_step_filtered(
    spectrum: Float[Array, "2200"],
    prev_filtered: tuple[float, float],
    k: int,
) -> Float[Array, ""]:
    """PLS prediction with 3-point moving average (paper Section 5.1).

    Stepper-side equivalent of the inline filter at simulation.py:335 in the
    scan path. Matches MATLAB Substrate_prediction.m:13-15:
        if j > 20:
            X.PAA_pred.y(j) = (X.PAA_pred.y(j-1) + X.PAA_pred.y(j-2) + X.PAA_pred.y(j)) / 3
    The `j > 20` gate is a warm-up window: averaging requires two prior filtered samples.

    Args:
        spectrum: Raman spectrum at step k, shape (2200,).
        prev_filtered: (filtered[k-1], filtered[k-2]). When k <= 20 these are ignored.
        k: Current step (1-indexed, matching the rest of the simulator).

    Returns:
        Filtered PAA prediction (scalar).
    """
    raw = pls_step(spectrum)
    return jnp.where(
        k > 20,
        (raw + prev_filtered[0] + prev_filtered[1]) / 3.0,
        raw,
    )
