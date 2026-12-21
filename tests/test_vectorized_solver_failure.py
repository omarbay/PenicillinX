"""Regression: a vectorised (vmap/scan) ODE solve must fail gracefully.

The single-stream path guards solver blow-ups with a Python try/except, but that
cannot fire inside jax.jit/vmap. run_scan_batched vmaps solve_step, so with
diffeqsolve(throw=True) one batch exceeding max_steps raised _EquinoxRuntimeError
and killed the whole batch. Fix: throw=False + flag failed/NaN solves as inf.
"""
import jax
import jax.numpy as jnp

from penicillin_gym.sim.core import solver as solver_mod
from penicillin_gym.sim.core.solver import solve_step
from penicillin_gym.sim.core.types import InitialConditions, SimulationState, ControlInputs
from penicillin_gym.sim.core.parameters import create_default_parameters


def _inputs():
    state = SimulationState.from_initial_conditions(InitialConditions())
    return state, create_default_parameters(), ControlInputs()


def test_solve_step_does_not_raise_on_max_steps(monkeypatch):
    monkeypatch.setattr(solver_mod, "ADAPTIVE_SOLVER_MAX_STEPS", 4)  # force the cap
    state, params, inputs = _inputs()
    arr = solve_step(state=state, params=params, inputs=inputs,
                     t_start=0.0, t_end=0.2, h_ode=0.01, solver_type="dopri5").to_array()
    assert not bool(jnp.isnan(arr).any())          # never leak NaN
    assert bool((~jnp.isfinite(arr)).any())        # failure flagged non-finite


def test_normal_solve_unaffected():
    state, params, inputs = _inputs()
    arr = solve_step(state=state, params=params, inputs=inputs,
                     t_start=0.0, t_end=0.2, h_ode=0.01, solver_type="dopri5").to_array()
    assert bool(jnp.isfinite(arr).all())


def test_vmapped_solve_failure_does_not_kill_batch(monkeypatch):
    monkeypatch.setattr(solver_mod, "ADAPTIVE_SOLVER_MAX_STEPS", 4)
    state, params, inputs = _inputs()
    states = jax.tree_util.tree_map(lambda x: jnp.broadcast_to(x, (8,) + jnp.shape(x)), state)
    out = jax.vmap(lambda s: solve_step(state=s, params=params, inputs=inputs,
                  t_start=0.0, t_end=0.2, h_ode=0.01, solver_type="dopri5").to_array())(states)
    assert out.shape[0] == 8
    assert not bool(jnp.isnan(out).any())
    assert bool((~jnp.isfinite(out)).any())
