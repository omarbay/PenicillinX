"""The post-solve floor must cover states 1..31 only, as MATLAB does.

indpensim.m applies its numerical-stability floor with `for n = 1:1:31`,
leaving states 32 and 33 -- mu_P_calc and mu_X_calc -- untouched. Those are
reported growth rates, and mu_X_calc legitimately reaches zero once growth
stops: it does so in 327 to 465 of 1150 samples across the fault cases in
IndPenSim_V2.01/oracle_cases. Flooring them to 1e-3 also feeds the decline
kick (`p(2) = X.mu_X_calc.y(k-1)*5`), turning MATLAB's 0 into 0.005.
"""

import jax.numpy as jnp
import numpy as np
import pytest

from penicillin_gym.sim.constants import (
    DO2_CHECK_THRESHOLD,
    DO2_CLAMP_VALUE,
    STATE_CLAMP_COUNT,
    STATE_CLAMP_MIN,
)
from penicillin_gym.sim.core.solver import _clamp_state
from penicillin_gym.sim.core.types import StateIndex

N_STATES = 33


def test_clamp_count_matches_matlab():
    """MATLAB floors exactly 31 of the 33 states."""
    assert STATE_CLAMP_COUNT == 31


def test_growth_rate_states_are_the_two_left_unclamped():
    """The unfloored tail is mu_P_calc and mu_X_calc, not something else."""
    assert {StateIndex.mu_P_calc, StateIndex.mu_X_calc} == {31, 32}


@pytest.mark.parametrize("idx", [StateIndex.mu_P_calc, StateIndex.mu_X_calc])
@pytest.mark.parametrize("value", [0.0, -0.5])
def test_growth_rates_are_not_floored(idx, value):
    """A zero or negative growth rate must survive the clamp unchanged."""
    y = jnp.ones(N_STATES).at[idx].set(value)
    assert float(_clamp_state(y)[idx]) == pytest.approx(value, abs=0.0)


@pytest.mark.parametrize("idx", range(STATE_CLAMP_COUNT))
def test_physical_states_are_floored(idx):
    """Every state below the growth rates still gets the floor."""
    if idx == StateIndex.DO2:
        pytest.skip("DO2 has its own hard-clamp, covered separately")
    y = jnp.ones(N_STATES).at[idx].set(-1.0)
    assert float(_clamp_state(y)[idx]) == pytest.approx(STATE_CLAMP_MIN)


def test_positive_states_pass_through():
    """The clamp must not disturb values that are already positive."""
    y = jnp.arange(1, N_STATES + 1, dtype=jnp.float32)
    np.testing.assert_allclose(np.asarray(_clamp_state(y)), np.asarray(y))


def test_do2_hard_clamp_still_applies():
    """The separate DO2 rule is unaffected by narrowing the general floor."""
    y = jnp.ones(N_STATES).at[StateIndex.DO2].set(DO2_CHECK_THRESHOLD / 2)
    assert float(_clamp_state(y)[StateIndex.DO2]) == pytest.approx(DO2_CLAMP_VALUE)
