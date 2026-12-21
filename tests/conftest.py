"""Test configuration.

Precision is decided here, once, before any test module is imported.

Fourteen test modules used to call jax.config.update("jax_enable_x64", True)
at import. Because pytest imports every test module during collection, that
turned float64 on for the whole session no matter which tests were selected.
Two consequences:

  * the float32 default -- what a user gets out of the box -- was never
    exercised by the suite;
  * tests that asserted float64 passed only as a side effect of collection
    order, and failed when run alone.

Precision now comes from PENICILLINX_PRECISION, defaulting to float64 so the
MATLAB-parity tests keep their tolerances. CI also runs the suite with
float32, where tests marked `requires_float64` are skipped.
"""

import os

import jax
import pytest

# Must happen before any test module (and so any simulator array) is imported.
_PRECISION = os.environ.get("PENICILLINX_PRECISION", "float64").strip().lower()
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


def pytest_collection_modifyitems(config, items):
    if _PRECISION == "float64":
        return
    skip = pytest.mark.skip(
        reason=f"needs float64; suite is running in {_PRECISION}"
    )
    for item in items:
        if "requires_float64" in item.keywords:
            item.add_marker(skip)


def pytest_report_header(config):
    return f"penicillin_gym precision: {_PRECISION}"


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
