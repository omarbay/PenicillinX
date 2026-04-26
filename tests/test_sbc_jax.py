"""Tests for JAX-friendly SBC tables and JIT-traceable staircase lookup."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from penicillin_gym.sim.control.sbc import (
    SBCTable, SBCInputs, DEFAULT_SBC_TABLE,
    DEFAULT_RECIPES, get_sbc_inputs, get_sbc_inputs_jax,
)


def test_default_sbc_table_is_jax_arrays():
    t = DEFAULT_SBC_TABLE
    assert isinstance(t, SBCTable)
    for arr in (t.times_steps, t.Fs, t.Fg, t.Foil,
                t.pressure, t.F_discharge, t.Fw, t.Fpaa):
        assert isinstance(arr, jax.Array)
    assert jnp.all(t.times_steps[1:] >= t.times_steps[:-1])


def test_default_sbc_table_f_discharge_already_negated():
    nz = DEFAULT_SBC_TABLE.F_discharge[DEFAULT_SBC_TABLE.F_discharge != 0]
    assert (nz < 0).all()


def test_jax_staircase_matches_python_at_every_breakpoint():
    breakpoints = sorted(set().union(
        DEFAULT_RECIPES.Fs.keys(), DEFAULT_RECIPES.Fg.keys(),
        DEFAULT_RECIPES.Foil.keys(), DEFAULT_RECIPES.pressure.keys(),
        DEFAULT_RECIPES.F_discharge.keys(),
        DEFAULT_RECIPES.Fw.keys(), DEFAULT_RECIPES.Fpaa.keys(),
    ))
    for k in breakpoints:
        py = get_sbc_inputs(int(k), DEFAULT_RECIPES)
        jx = get_sbc_inputs_jax(jnp.int32(k))
        assert float(jx.Fs)          == pytest.approx(py["Fs"])
        assert float(jx.Fg)          == pytest.approx(py["Fg"])
        assert float(jx.Foil)        == pytest.approx(py["Foil"])
        assert float(jx.pressure)    == pytest.approx(py["pressure"])
        # Both negative — Python returns -setpoint via get_discharge_setpoint
        assert float(jx.F_discharge) == pytest.approx(py["F_discharge"])
        assert float(jx.Fw)          == pytest.approx(py["Fw"])
        assert float(jx.Fpaa)        == pytest.approx(py["Fpaa"])


def test_jax_staircase_jit_traceable():
    f = jax.jit(get_sbc_inputs_jax)
    out = f(jnp.int32(100))
    assert isinstance(out, SBCInputs)
