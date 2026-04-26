"""Smoke test for sim.step.step(). Loose: just verify no crash, no NaN.

Gate 1 (next task) enforces byte-for-byte parity with scan_body. This test
just verifies the new step() function traces under the public surface and
produces finite values for one tick under defaults.
"""
import jax.numpy as jnp

from penicillin_gym.sim.core.types import InitialConditions, SimulationState
from penicillin_gym.sim.core.parameters import ModelParameters
from penicillin_gym.sim.step import (
    step, init_stepper, default_paa_pi_config,
    PIDLoopGains, PIDGains,
)
from penicillin_gym.sim.control.sbc import sbc_step_inputs


def _gains() -> PIDGains:
    g = PIDLoopGains(Kp=jnp.float32(1.0), Ti=jnp.float32(1.0), Td=jnp.float32(0.0))
    return PIDGains(pH_base=g, pH_acid=g, T_cool=g, T_heat=g)


def test_step_does_not_crash_or_nan():
    state0 = SimulationState.from_initial_conditions(InitialConditions())
    s = init_stepper(state0, ModelParameters(), raman_enabled=False)
    inputs = sbc_step_inputs(
        jnp.float32(0.0), jnp.float32(0.2),
        pid_gains=_gains(),
        paa_pi=default_paa_pi_config(),
        pH_sp=jnp.float32(6.5),
        T_sp=jnp.float32(298.0),
    )
    s2 = step(
        s, inputs, ModelParameters(),
        inhib_flag=2, dist_flag=1, vis_flag=0,
        solver_type="dopri5", raman_enabled=False,
        ode_rtol=1e-6, ode_atol=1e-7,
    )
    arr = s2.state.to_array()
    assert not bool(jnp.any(jnp.isnan(arr)))
    assert int(s2.k) == int(s.k) + 1
