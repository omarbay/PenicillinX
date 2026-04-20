"""PLS regression predictor for PAA concentration (port of Substrate_prediction.m).

Design spec: docs/superpowers/specs/2026-04-20-raman-pls-port-design.md
"""
from __future__ import annotations
from pathlib import Path

import jax.numpy as jnp
import numpy as np
from jaxtyping import Array, Float


DATA_DIR = Path(__file__).parent / "data"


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
    return jnp.asarray(arr, dtype=jnp.float64)
