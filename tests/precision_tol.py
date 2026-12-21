"""Comparison tolerances that follow the precision the suite is running in.

Every MATLAB-parity tolerance in this suite was chosen in float64, and several
are tighter than float32 can represent at all: ``rtol=1e-6`` is about eight
float32 ulp, so two code paths that fuse their arithmetic differently will
exceed it on any accumulated value. Run unchanged in single precision, those
tests fail on rounding rather than on any change in the physics, which is
worth nothing and hides the failures that would matter.

These helpers leave the float64 numbers exactly as they were and widen only
when the suite runs in float32. The float32 defaults are deliberately far
above epsilon but far below anything physical: 1e-4 relative is roughly 840
ulp, loose enough to absorb accumulated rounding over a long trajectory and
still tight enough that a real change in the model fails the test.
"""

from penicillin_gym.precision import get_precision

#: Smallest representable relative step in single precision.
FLOAT32_EPS = 1.1920929e-7


def in_float32() -> bool:
    return get_precision() != "float64"


def rtol(f64: float, f32: float = 1e-4) -> float:
    """Relative tolerance: `f64` as-is in double precision, `f32` in single."""
    return f64 if not in_float32() else max(f64, f32)


def atol(f64: float, f32: float = 1e-4) -> float:
    """Absolute tolerance: `f64` as-is in double precision, `f32` in single."""
    return f64 if not in_float32() else max(f64, f32)


def expected_dtype():
    """The float dtype arrays should carry under the precision in force."""
    import jax.numpy as jnp

    return jnp.float64 if not in_float32() else jnp.float32
