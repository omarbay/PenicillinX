import jax
import jax.numpy as jnp
from penicillin_gym.sim.core.types import InitialConditions, SimulationState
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
    assert s.k == jnp.int32(0)

def test_init_stepper_raman_enabled_shapes():
    state0 = SimulationState.from_initial_conditions(InitialConditions())
    key = jax.random.PRNGKey(7)
    s = init_stepper(state0, ModelParameters(), raman_enabled=True, raman_key=key)
    assert s.prev_raman_spec.shape == (WAVENUMBER_MAX,)
    assert jnp.array_equal(s.raman_key, key)
