"""Raman spectroscopy simulation (JAX port of IndPenSim_V2.01/Raman_Sim.m).

Design spec: docs/superpowers/specs/2026-04-20-raman-pls-port-design.md
"""
from __future__ import annotations
from pathlib import Path

import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float
import equinox as eqx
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

    MATLAB's explicit truncation window (peak_width*2, etc.) is irrelevant here
    because values > ~6*std are << 1e-15; vectorizing across all wavenumbers is
    equivalent to machine precision.
    """
    std = width / 2.0
    prefactor = scale / (std * jnp.sqrt(2.0 * jnp.pi))
    return prefactor * jnp.exp(-0.5 * ((wavenumbers - center) / std) ** 2)


def load_reference_spectrum() -> Float[Array, "2200"]:
    """Load the baked-in Raman reference spectrum fixture.

    File produced by `scripts/build_fixtures.py` from
    `IndPenSim_V2.01/reference_Specra.txt` (column 2, first 2200 rows).
    """
    arr = np.load(DATA_DIR / "reference_spectra.npy")
    return jnp.asarray(arr, dtype=jnp.float64)
