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

# Stub — keeps simulation.py import alive while full port is in progress.
class RamanModel(eqx.Module):
    pass


def _baseline(wavenumbers: Float[Array, "N"]) -> Float[Array, "N"]:
    """Raman_Sim.m lines 10-11:  Intensity_shift1(j) = exp(j/(N*0.5)) - 0.5.

    With N=2200 this simplifies to  exp(j/1100) - 0.5.
    """
    return jnp.exp(wavenumbers / 1100.0) - 0.5
