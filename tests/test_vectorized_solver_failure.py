"""Regression: a vectorised (vmap/scan) ODE solve must fail gracefully.

The single-stream path guards solver blow-ups with a Python try/except, but that
cannot fire inside jax.jit/vmap. run_scan_batched vmaps solve_step, so with
diffeqsolve(throw=True) one batch exceeding max_steps raised _EquinoxRuntimeError
and killed the whole batch. Fix: throw=False + flag failed/NaN solves as inf.
"""
import jax
import pytest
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


# --- the eager single-stream path keeps raising -------------------------------
#
# throw=False is required so a blow-up inside vmap flags one lane instead of
# killing the batch. But step_simulation is the eager path, and callers there
# have always used the exception to drive retry-and-fallback logic. If the
# failure leaks through as inf, a drain loop reading `volume > heel` spins
# forever on inf > heel.

def _force_nonfinite_solve(monkeypatch):
    """Make the eager stepper's solve return a non-finite state.

    Patching ADAPTIVE_SOLVER_MAX_STEPS does not work here: api._solve_step_jitted
    is a module-level jax.jit wrapper, so once any earlier test has compiled it
    the constant is already baked into the cached executable and the patch is
    silently ignored. That made an earlier version of this test pass alone and
    fail in the full suite. Patch the wrapper itself instead.
    """
    import penicillin_gym.sim.api as api_mod

    def _inf_solve(*args, **kwargs):
        state = kwargs["state"]
        return jax.tree_util.tree_map(lambda x: jnp.full_like(x, jnp.inf), state)

    monkeypatch.setattr(api_mod, "_solve_step_jitted", _inf_solve)


def test_step_simulation_still_raises_on_solver_failure(monkeypatch):
    from penicillin_gym.sim.api import create_stepper, step_simulation

    stepper = create_stepper(seed=0)
    _force_nonfinite_solve(monkeypatch)

    with pytest.raises(ValueError, match="non-finite state"):
        step_simulation(stepper)


def test_eager_failure_never_returns_inf_state(monkeypatch):
    """The caller must never see an inf volume; it must see the exception."""
    from penicillin_gym.sim.api import create_stepper, step_simulation

    stepper = create_stepper(seed=0)
    _force_nonfinite_solve(monkeypatch)

    try:
        out = step_simulation(stepper)
    except ValueError:
        return  # the contract
    assert bool(jnp.isfinite(out.state.to_array()).all()), (
        "step_simulation returned a non-finite state instead of raising"
    )
