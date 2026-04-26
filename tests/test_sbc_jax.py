"""Tests for JAX-friendly SBC tables and JIT-traceable staircase lookup."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from penicillin_gym.sim.control.sbc import (
    SBCTable, SBCInputs, DEFAULT_SBC_TABLE,
    DEFAULT_RECIPES, get_sbc_inputs, get_sbc_inputs_jax,
    sbc_step_inputs,
)
from penicillin_gym.sim.step import (
    StepInputs, default_paa_pi_config, PIDLoopGains, PIDGains,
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


def _gains():
    g = PIDLoopGains(Kp=jnp.float32(1), Ti=jnp.float32(1), Td=jnp.float32(0))
    return PIDGains(pH_base=g, pH_acid=g, T_cool=g, T_heat=g)


def test_sbc_step_inputs_packs_all_fields_at_t0():
    h = jnp.float32(0.2)
    si = sbc_step_inputs(
        t_start=jnp.float32(0.0), h=h,
        pid_gains=_gains(), paa_pi=default_paa_pi_config(),
        pH_sp=jnp.float32(6.5), T_sp=jnp.float32(298.0),
    )
    assert isinstance(si, StepInputs)
    assert float(si.t_start) == 0.0
    assert float(si.t_end) == pytest.approx(0.2)
    assert si.faults.Fg_mask == jnp.bool_(False)
    assert float(si.disturbances.distMuP) == 0.0


def test_sbc_step_inputs_jit_traceable():
    f = jax.jit(sbc_step_inputs)
    si = f(
        jnp.float32(50.0), jnp.float32(0.2),
        pid_gains=_gains(), paa_pi=default_paa_pi_config(),
        pH_sp=jnp.float32(6.5), T_sp=jnp.float32(298.0),
    )
    assert isinstance(si, StepInputs)
