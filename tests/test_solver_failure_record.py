"""A batch that died must not look like a batch that finished.

Both catch sites that swallow a solver error set done=True. Without a record
of why, `done` alone cannot distinguish a run that reached its last step from
one the ODE solver killed at hour 30, so a crashed batch is silently read as
a completed one.
"""

import pytest

from penicillin_gym.env.gym import FermentationEnv
from penicillin_gym.sim.api import SolverFailure


def test_fresh_stepper_has_no_failure_recorded():
    env = FermentationEnv(seed=0)
    env.reset()
    assert env._stepper.solver_failure is None


def test_natural_completion_records_no_failure():
    """A short batch run to its end must leave solver_failure None."""
    from penicillin_gym.sim.api import (
        SimulationConfig,
        create_stepper,
        stepper_to_batch_result,
    )

    stepper = create_stepper(SimulationConfig(batch_length=1.0, seed=0))
    _, stepper = stepper_to_batch_result(stepper)

    assert stepper.done is True
    assert stepper.solver_failure is None, (
        "a batch that ran to completion reported a solver failure"
    )
    # k is 1-indexed (1 = initial state), so a completed batch sits at N+1.
    assert stepper.k == stepper.N + 1


def test_failure_record_round_trips_to_dict():
    failure = SolverFailure(
        step=42,
        time_hours=8.4,
        error_type="ValueError",
        message="max_steps exceeded",
        where="env.step",
    )
    d = failure.to_dict()
    assert d == {
        "step": 42,
        "time_hours": 8.4,
        "error_type": "ValueError",
        "message": "max_steps exceeded",
        "where": "env.step",
    }


def test_env_records_a_failure_when_the_step_raises(monkeypatch):
    """Force step_simulation to raise and check the env records why."""
    import penicillin_gym.env.gym as gym_mod

    env = FermentationEnv(seed=0)
    env.reset()

    def boom(*args, **kwargs):
        raise RuntimeError("synthetic solver blow-up")

    monkeypatch.setattr(gym_mod, "step_simulation", boom)

    from penicillin_gym.env.schemas import Action

    _, _, done, _ = env.step(Action(n_steps=1))

    assert done is True
    failure = env._stepper.solver_failure
    assert failure is not None, "batch ended early with no failure recorded"
    assert failure.error_type == "RuntimeError"
    assert "synthetic solver blow-up" in failure.message
    assert failure.where == "env.step"
    assert failure.step >= 1
