"""Tests for JAX-friendly SBC tables and JIT-traceable staircase lookup."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from penicillin_gym.sim.control.sbc import (
    SBCTable, SBCInputs, DEFAULT_SBC_TABLE,
    DEFAULT_RECIPES, get_sbc_inputs,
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
