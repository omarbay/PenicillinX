"""Verify DEFAULT_SBC_TABLE values match DEFAULT_RECIPES at the canonical
breakpoints. Migrated from CIRL-Pensim/tests/env/test_sbc_values.py.

Upstream recipe dicts are keyed by step index at dt = 0.2 h/step.
The JAX-friendly DEFAULT_SBC_TABLE uses the same step-index breakpoints
via searchsorted (staircase semantics), so we compare at integer step k.
"""
import jax.numpy as jnp
from penicillin_gym.sim.control.sbc import (
    DEFAULT_SBC_TABLE, get_sbc_inputs_jax,
    DEFAULT_RECIPES, get_setpoint_from_recipe,
)


def test_fs_matches_at_breakpoints():
    k = 100
    expected = get_setpoint_from_recipe(DEFAULT_RECIPES.Fs, k)
    got = get_sbc_inputs_jax(jnp.int32(k), DEFAULT_SBC_TABLE).Fs
    assert jnp.isclose(got, expected, atol=1e-4), (
        f"Fs@k={k}: got {got}, expected {expected}"
    )


def test_fg_matches_at_breakpoints():
    k = 100
    expected = get_setpoint_from_recipe(DEFAULT_RECIPES.Fg, k)
    got = get_sbc_inputs_jax(jnp.int32(k), DEFAULT_SBC_TABLE).Fg
    assert jnp.isclose(got, expected, atol=1e-4)


def test_foil_matches_at_breakpoints():
    k = 80
    expected = get_setpoint_from_recipe(DEFAULT_RECIPES.Foil, k)
    got = get_sbc_inputs_jax(jnp.int32(k), DEFAULT_SBC_TABLE).Foil
    assert jnp.isclose(got, expected, atol=1e-4)


def test_pressure_matches_at_breakpoints():
    k = 125
    expected = get_setpoint_from_recipe(DEFAULT_RECIPES.pressure, k)
    got = get_sbc_inputs_jax(jnp.int32(k), DEFAULT_SBC_TABLE).pressure
    assert jnp.isclose(got, expected, atol=1e-4)


def test_table_covers_full_horizon():
    """Table breakpoints must reach at least 1500 step indices (300h at
    dt=0.2 h/step) to cover 70h preroll + 230h fed-batch."""
    k_last = float(DEFAULT_SBC_TABLE.times_steps[-1])
    assert k_last >= 1500.0, f"table only covers k={k_last}; need >= 1500"
