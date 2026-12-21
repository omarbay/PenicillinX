import jax
import jax.numpy as jnp
from penicillin_gym.sim.core.types import (
    InitialConditions, SimulationState, StateIndex,
)
from penicillin_gym.sim.core.parameters import ModelParameters
from penicillin_gym.sim.constants import MUX_HISTORY_LENGTH
from penicillin_gym.sim.sensors.raman import WAVENUMBER_MAX
from penicillin_gym.sim.step import init_stepper

def test_init_stepper_raman_disabled_shapes():
    state0 = SimulationState.from_initial_conditions(InitialConditions())
    s = init_stepper(state0, ModelParameters(), raman_enabled=False)
    assert s.pH_H_hist.shape == (3,)
    assert s.T_hist.shape == (3,)
    assert s.muX_buf.shape == (MUX_HISTORY_LENGTH,)
    assert s.PAA_pred_hist.shape == (4,)
    assert s.PAA_true_hist.shape == (4,)
    assert s.prev_raman_spec.shape == (0,)
    assert s.raman_key.shape == (2,)
    # k = 1 (MATLAB 1-indexed; matches prepare_scan_inputs carry_init).
    assert s.k == jnp.int32(1)


def test_init_stepper_history_seeded_to_match_scan_carry():
    """init_stepper must produce a StepperState equivalent to
    prepare_scan_inputs (simulation.py:724-740) so callers (e.g. CIRL-Pensim
    kernel preroll) get sensible first-step PID errors."""
    state0    = SimulationState.from_initial_conditions(InitialConditions())
    state_arr = state0.to_array()
    pH_H_init = state_arr[StateIndex.pH_H]
    T_init    = state_arr[StateIndex.T]

    s = init_stepper(state0, ModelParameters(), raman_enabled=False)

    assert jnp.allclose(s.pH_H_hist, jnp.array([pH_H_init] * 3))
    assert jnp.allclose(s.T_hist,    jnp.array([T_init]    * 3))
    assert jnp.isclose(s.Fc_prev, jnp.asarray(1e-4))
    assert jnp.isclose(s.Fh_prev, jnp.asarray(1e-4))
    assert jnp.isclose(s.Fb_prev, jnp.asarray(0.0))
    assert jnp.isclose(s.Fa_prev, jnp.asarray(0.0))

def test_init_stepper_raman_enabled_shapes():
    state0 = SimulationState.from_initial_conditions(InitialConditions())
    key = jax.random.PRNGKey(7)
    s = init_stepper(state0, ModelParameters(), raman_enabled=True, raman_key=key)
    assert s.prev_raman_spec.shape == (WAVENUMBER_MAX,)
    assert jnp.array_equal(s.raman_key, key)
