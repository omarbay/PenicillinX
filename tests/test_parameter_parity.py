"""Verify ModelParameters defaults exactly match oracle_data.mat['par'] values.

MATLAB Parameter_list.m defines 105 parameters.  par(42)=g=9.81 is handled as
the GRAVITY constant in JAX and dropped from ModelParameters.  All others must
match the oracle par vector to float64 precision.
"""
import jax
jax.config.update("jax_enable_x64", True)

import numpy as np
import scipy.io as sio
from pathlib import Path
import pytest

from penicillin_gym.sim.core.parameters import ModelParameters


ORACLE_PATH = Path(__file__).with_name("oracle_data.mat")


@pytest.fixture(scope="module")
def oracle_par():
    if not ORACLE_PATH.exists():
        pytest.skip(f"oracle_data.mat not found at {ORACLE_PATH}")
    data = sio.loadmat(str(ORACLE_PATH), simplify_cells=True)
    return list(data["par"])  # 105 floats


def test_parameter_count(oracle_par):
    assert len(oracle_par) == 105, f"Expected 105 MATLAB params, got {len(oracle_par)}"


def test_parameter_values_match_oracle(oracle_par):
    """Every ModelParameters field matches the MATLAB oracle par vector.

    par(42)=g is skipped (handled as GRAVITY constant).
    par indices are 1-based in MATLAB; 0-based here.
    """
    params = ModelParameters()
    field_names = list(ModelParameters.__dataclass_fields__.keys())

    # Build list without par[41] (g=9.81)
    par_no_g = oracle_par[:41] + oracle_par[42:]
    assert len(par_no_g) == len(field_names), (
        f"Field count mismatch: ModelParameters has {len(field_names)} fields, "
        f"oracle par (minus g) has {len(par_no_g)}"
    )

    mismatches = []
    for i, (name, matlab_val) in enumerate(zip(field_names, par_no_g)):
        jax_val = float(getattr(params, name))
        matlab_float = float(matlab_val)
        if not np.isclose(jax_val, matlab_float, rtol=1e-9, atol=0):
            mismatches.append(
                f"  par({i+1 if i < 41 else i+2}): {name}: "
                f"JAX={jax_val!r}  MATLAB={matlab_float!r}  "
                f"delta={abs(jax_val - matlab_float):.3e}"
            )

    assert not mismatches, (
        f"{len(mismatches)} parameter mismatches:\n" + "\n".join(mismatches)
    )


def test_par42_is_gravity(oracle_par):
    """par(42) in MATLAB is g=9.81 m/s². Verify oracle and our constant match."""
    from penicillin_gym.sim.constants import GRAVITY
    assert float(oracle_par[41]) == pytest.approx(9.81, abs=1e-9)
    assert GRAVITY == pytest.approx(9.81, abs=1e-9)
