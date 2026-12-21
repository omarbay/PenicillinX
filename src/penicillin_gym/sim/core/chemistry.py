"""Pure chemistry and geometry utility functions for IndPenSim.

These are stateless, JAX-compatible helpers shared across the ODE,
solver, and simulation layers.  Collecting them here avoids the ~5
copy-pasted occurrences of identical expressions scattered across
ode.py, simulation.py, and api.py.

All functions are designed to be called inside jax.jit / jax.vmap.
"""

import jax.numpy as jnp
from jaxtyping import Array, Float

from penicillin_gym.sim.constants import (
    KW_WATER,
    PH_UNDERFLOW_MIN,
    VISCOSITY_THRESHOLD,
    VISCOSITY_MIN,
)


# ---------------------------------------------------------------------------
# pH ↔ H⁺ conversion
# ---------------------------------------------------------------------------

def pH_H_to_pH(pH_H: Float[Array, ""]) -> Float[Array, ""]:
    """Convert H⁺ concentration [mol/L] to pH.

    Uses a small floor (PH_UNDERFLOW_MIN) to prevent log10(0).

    Args:
        pH_H: Hydrogen-ion concentration [mol/L].

    Returns:
        pH value (dimensionless).
    """
    return -jnp.log10(jnp.maximum(pH_H, PH_UNDERFLOW_MIN))


def pH_to_pH_H(pH: Float[Array, ""]) -> Float[Array, ""]:
    """Convert pH to H⁺ concentration [mol/L].

    Args:
        pH: pH value (dimensionless).

    Returns:
        Hydrogen-ion concentration [mol/L].
    """
    return jnp.power(10.0, -pH)


# ---------------------------------------------------------------------------
# Viscosity clamping
# ---------------------------------------------------------------------------

def clamp_viscosity(viscosity: Float[Array, ""]) -> Float[Array, ""]:
    """Clamp viscosity to physically valid range.

    Values at or below VISCOSITY_THRESHOLD [cP] are replaced with
    VISCOSITY_MIN.  This matches MATLAB indpensim_ode.m line ~496:
    ``if viscosity <= 4.0, viscosity = 1.0``.

    The canonical operator here is ``<=`` (inclusive).  One copy of this
    check in ode.py used ``<`` (exclusive), which caused incorrect
    behaviour when viscosity was exactly 4.0.  This function is the
    single authoritative implementation.

    Args:
        viscosity: Viscosity [cP].

    Returns:
        Clamped viscosity [cP].
    """
    return jnp.where(viscosity <= VISCOSITY_THRESHOLD, VISCOSITY_MIN, viscosity)


# ---------------------------------------------------------------------------
# Sphere geometry utilities (used in vacuole population balance)
# ---------------------------------------------------------------------------

def sphere_volume(r: Float[Array, ""]) -> Float[Array, ""]:
    """Volume of a sphere with radius *r*.

    V = (4/3) * π * r³

    Args:
        r: Radius [m].

    Returns:
        Volume [m³].
    """
    return (4.0 / 3.0) * jnp.pi * r ** 3


def sphere_surface_area(r: Float[Array, ""]) -> Float[Array, ""]:
    """Surface area of a sphere with radius *r*.

    A = 4 * π * r²

    Args:
        r: Radius [m].

    Returns:
        Surface area [m²].
    """
    return 4.0 * jnp.pi * r ** 2
