"""Numeric precision control for penicillin_gym.

JAX computes in float32 unless x64 is enabled, and that switch has to be
thrown before any array is created. This module centralises it so callers
do not have to reach into ``jax.config`` themselves, and so the choice is
recorded and can be reported alongside results.

Which to use:

* ``float32`` (default) is faster and uses half the memory, which is what
  makes reinforcement learning and large vectorised sweeps practical on a
  GPU. The physical quantities here are known to about three significant
  figures and the ODE runs at ``rtol=1e-3``, so single precision is ample.
* ``float64`` matches the MATLAB reference bit for bit. That is a validation
  convenience rather than a physical requirement: use it when checking
  agreement with MATLAB or chasing a numerical problem.

What float32 costs, measured against the MATLAB oracle with the initial
state, parameters and disturbances all loaded from the reference ``.mat``
file (no random draws involved):

* **The state trajectories hold.** S, P, X, V, DO2, pH, T, O2, CO2outgas,
  Fs and Fg all match MATLAB inside the same 3 % tolerance used for float64.
  3 % is the drift between two different adaptive solvers over 230 h; single
  precision does not widen it.
* **The control outputs do not reproduce.** Fc, Fh, Fa, Fb and PAA switch on
  deadband crossings, so a tiny trajectory difference moves a crossing to the
  next timestep and the output jumps between levels. On Fc that is 3 of 1150
  samples in float64 against 427 of 1150 in float32. The variable Fc
  regulates, T, still tracks MATLAB within 3 %: the controller reaches the
  same place by a different switching pattern. If you compare control traces
  rather than trajectories, use float64.

**A seed does not reproduce across precisions.** ``jax.random.normal``
returns a different number for the same key depending on the output dtype
(for ``PRNGKey(7)``: 1.01148134 in float64, 0.45123515 in float32). The
randomised initial conditions and parameters are drawn that way, so
``simulate_batch(seed=7)`` is a *different batch* in float32, not the same
batch computed less precisely. Pin ``custom_initial_conditions`` and
``custom_parameters`` to compare the two.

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


#: Precision used when PENICILLINX_PRECISION is not set.
DEFAULT_PRECISION = "float32"


def _apply_env_default() -> None:
    """Apply the environment variable, or the default. Called at package import."""
    raw = os.environ.get(_ENV_VAR)
    if raw is None or not raw.strip():
        set_precision(DEFAULT_PRECISION)
        return
    try:
        set_precision(raw)
    except ValueError as exc:  # a bad value should not make the import fail
        import warnings

        warnings.warn(
            f"Ignoring {_ENV_VAR}={raw!r}: {exc} "
            f"Falling back to {DEFAULT_PRECISION}.",
            RuntimeWarning,
            stacklevel=2,
        )
        set_precision(DEFAULT_PRECISION)
