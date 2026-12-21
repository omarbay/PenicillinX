"""Numeric precision control for penicillin_gym.

JAX computes in float32 unless x64 is enabled, and that switch has to be
thrown before any array is created. This module centralises it so callers
do not have to reach into ``jax.config`` themselves, and so the choice is
recorded and can be reported alongside results.

Which to use:

* ``float32`` (default) is faster and uses half the memory. It is the right
  choice for reinforcement learning and for large vectorised sweeps.
* ``float64`` matches the precision of the MATLAB reference implementation.
  Every published MATLAB comparison for this port was run in float64. Use it
  when you are checking agreement with MATLAB or chasing a numerical problem.

Set it in either of two ways, both before importing anything that builds
arrays:

    # 1. environment variable, read at import
    PENICILLINX_PRECISION=float64 python my_script.py

    # 2. in code, as the first penicillin_gym call
    from penicillin_gym.precision import set_precision
    set_precision("float64")

``set_precision`` raises if JAX has already created arrays under a different
setting, because silently changing precision mid-run produces results that
mix the two.
"""

from __future__ import annotations

import os
from typing import Literal

import jax

Precision = Literal["float32", "float64"]

_VALID: tuple[str, ...] = ("float32", "float64")
_ENV_VAR = "PENICILLINX_PRECISION"

# Set once the first array is built under the current setting, so a later
# change can be rejected instead of silently mixing precisions.
_locked = False


def _normalise(precision: str) -> str:
    p = str(precision).strip().lower().replace("-", "").replace("_", "")
    aliases = {
        "float32": "float32", "f32": "float32", "32": "float32",
        "single": "float32", "x32": "float32",
        "float64": "float64", "f64": "float64", "64": "float64",
        "double": "float64", "x64": "float64",
    }
    if p not in aliases:
        raise ValueError(
            f"Unknown precision {precision!r}. Use one of {', '.join(_VALID)}."
        )
    return aliases[p]


def get_precision() -> Precision:
    """Return the precision currently in force, as "float32" or "float64"."""
    return "float64" if jax.config.jax_enable_x64 else "float32"


def set_precision(precision: str) -> Precision:
    """Set the numeric precision for every later simulation.

    Call this before creating any array. Returns the precision in force.

    Raises:
        ValueError: if the name is not recognised.
        RuntimeError: if arrays already exist under a different precision.
    """
    global _locked
    wanted = _normalise(precision)
    current = get_precision()

    if wanted == current:
        return wanted

    if _locked:
        raise RuntimeError(
            f"Precision is already {current} and arrays have been created under "
            f"it; switching to {wanted} now would mix the two. Set the precision "
            f"before the first simulation, or set {_ENV_VAR}={wanted} before "
            f"starting Python."
        )

    jax.config.update("jax_enable_x64", wanted == "float64")
    return wanted


def lock_precision() -> None:
    """Record that arrays now exist, so later changes are refused."""
    global _locked
    _locked = True


def _apply_env_default() -> None:
    """Apply the environment variable, if set. Called once at package import."""
    raw = os.environ.get(_ENV_VAR)
    if raw is None or not raw.strip():
        return
    try:
        set_precision(raw)
    except ValueError as exc:  # a bad value should not make the import fail
        import warnings

        warnings.warn(
            f"Ignoring {_ENV_VAR}={raw!r}: {exc} Continuing in {get_precision()}.",
            RuntimeWarning,
            stacklevel=2,
        )
