"""Comparison tolerances that follow the precision the suite is running in.

Every MATLAB-parity tolerance in this suite was chosen in float64, and
several are tighter than float32 can represent at all: ``rel=1e-9`` is below
its epsilon of 1.19e-7, and ``rtol=1e-6`` is about eight ulp. Run unchanged
in single precision those tests fail by construction, detecting nothing,
which is why they ended up skipped instead of fixed.

**The float32 value must come from measurement, not convenience.** Run the
comparison, read the actual deviation, and pass a tolerance a small multiple
above it, with the measured figure in a comment at the call site. A round
number that happens to pass is how a real defect gets absorbed later. The
tolerances in use, each a few times its measured need:

    test_basic::test_pid_controller      9.2e-9   -> 1e-7
    test_pid_parity                      5.5e-8   -> 5e-7
    test_raman_integration               4.55e-7  -> 2e-6
    test_step_scan_parity                1.13e-6  -> 5e-6

The float64 value is always returned unchanged, so none of this can weaken
a double-precision check.
"""

from penicillin_gym.precision import get_precision

#: Smallest representable relative step in single precision.
FLOAT32_EPS = 1.1920929e-7


def in_float32() -> bool:
    return get_precision() != "float64"


def rtol(f64: float, f32: float) -> float:
    """Relative tolerance: `f64` as-is in double precision, `f32` in single.

    `f32` is required on purpose: there is no sensible default, only a
    measured one. See the module docstring.
    """
    return f64 if not in_float32() else max(f64, f32)


def atol(f64: float, f32: float) -> float:
    """Absolute tolerance: `f64` as-is in double precision, `f32` in single.

    `f32` is required on purpose: see `rtol`.
    """
    return f64 if not in_float32() else max(f64, f32)


def expected_dtype():
    """The float dtype arrays should carry under the precision in force."""
    import jax.numpy as jnp

    return jnp.float64 if not in_float32() else jnp.float32
