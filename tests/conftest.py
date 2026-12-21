"""Pytest configuration: precision is chosen once, for the whole session.

JAX fixes its float width before the first array is built, and pytest imports
every test module during collection. Until this file took the decision, 14
test modules each called `jax.config.update("jax_enable_x64", True)` at
import, so the suite always ran float64 whatever was selected, float32 was
never exercised at all, and tests asserting float64 passed only as a side
effect of collection order.

Precision now comes from PENICILLINX_PRECISION, defaulting to the package
default so a bare `pytest` tests what ships. CI runs both.

Parity tolerances follow the precision in force via tests/precision_tol.py,
so float32 is compared against the MATLAB reference rather than skipped.
Only the three kernel modules in _FLOAT64_MODULES below cannot run in single
precision at all.
"""

import os

import jax
import pytest

# Must happen before any test module (and so any simulator array) is imported.
# Importing the precision module alone builds no arrays, so taking the default
# from there is safe and keeps the suite honest: a bare `pytest` exercises the
# configuration users actually get.
from penicillin_gym.precision import DEFAULT_PRECISION

_PRECISION = os.environ.get(
    "PENICILLINX_PRECISION", DEFAULT_PRECISION
).strip().lower()
# Set PENICILLINX_TEST_NO_SKIP=1 to run the float64-only modules in float32
# too. They are expected to fail there -- the point is to measure the drift
# rather than let a skip hide it.
_NO_SKIP = os.environ.get("PENICILLINX_TEST_NO_SKIP", "").strip() not in ("", "0")

if _PRECISION not in ("float32", "float64"):
    raise RuntimeError(
        f"PENICILLINX_PRECISION must be float32 or float64, got {_PRECISION!r}"
    )
jax.config.update("jax_enable_x64", _PRECISION == "float64")


def pytest_configure(config):
    config.addinivalue_line(
        "markers",
        "requires_float64: compares against MATLAB output and needs float64; "
        "skipped when the suite runs in float32.",
    )


# Modules whose assertions are tied to MATLAB or Octave reference output, at
# tolerances chosen in float64. They are marked requires_float64 automatically
# so the float32 run exercises the rest of the suite instead of failing on
# tolerances that were never meant to hold in single precision. A module here
# is a statement that its numbers come from the reference implementation, not
# that it happens to fail in float32.
# Only modules that genuinely cannot run in single precision. These three
# build their inputs as float64 on purpose (`jnp.arange(..., dtype=float64)`)
# and check analytic identities at rtol=1e-12, which is a thousand times
# finer than float32 can represent. They are unit tests of numerical kernels,
# not of the simulator, so there is nothing to gain by loosening them.
#
# Everything else now runs in both precisions. The parity modules that used
# to sit here carried tolerances chosen in float64; those are precision-aware
# via tests/precision_tol.py, so float32 is actually checked against the
# MATLAB reference instead of being skipped. test_oracle.py runs in both and
# gates only its control-output channels -- see the rationale there.
_FLOAT64_MODULES = frozenset({
    "test_pls.py",
    "test_pls_filtered.py",
    "test_raman.py",
})


def pytest_collection_modifyitems(config, items):
    for item in items:
        if item.path.name in _FLOAT64_MODULES:
            item.add_marker(pytest.mark.requires_float64)

    if _PRECISION == "float64" or _NO_SKIP:
        return
    skip = pytest.mark.skip(
        reason=f"compares against MATLAB reference output at float64 "
               f"tolerances; suite is running in {_PRECISION}"
    )
    for item in items:
        if "requires_float64" in item.keywords:
            item.add_marker(skip)


def pytest_report_header(config):
    line = f"penicillin_gym precision: {_PRECISION}"
    if _NO_SKIP and _PRECISION != "float64":
        line += " (MATLAB-parity tests NOT skipped: measuring drift, failures expected)"
    return line


@pytest.fixture(scope="session")
def precision():
    """The precision this session is running in."""
    return _PRECISION


@pytest.fixture(scope="session")
def default_params():
    """Default ModelParameters instance, shared across the test session."""
    from penicillin_gym.sim.core.parameters import ModelParameters
    return ModelParameters()


@pytest.fixture(scope="session")
def default_x0():
    """Default InitialConditions instance, shared across the test session."""
    from penicillin_gym.sim.core.types import InitialConditions
    return InitialConditions()


@pytest.fixture(scope="session")
def default_ctrl_flags():
    """Default ControlFlags instance, shared across the test session."""
    from penicillin_gym.sim.core.types import ControlFlags
    return ControlFlags()
