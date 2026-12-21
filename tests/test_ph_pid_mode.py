"""The pH PID previous-error term is selectable.

MATLAB fctrl_indpensim.m builds the two pH error terms inconsistently:

    :44  ph_err  = pH_sp - (-log(X.pH.y(k-1))/log(10)) + pH_sensor_error
    :45  ph_err1 =       - (-log(X.pH.y(k-2))/log(10)) + pH_sensor_error

Line 45 omits pH_sp. That looks like an upstream slip, but it is what the
reference implementation does, and it shifts the acid and base increments by
roughly Kp * pH_sp per step.

  "matlab"     reproduce line 45 as written
  "corrected"  use the consistent form, pH_sp - pH(k-2)

Both are kept because they answer different questions: reproducing the
benchmark, or controlling the plant sensibly.
"""

import pytest

from penicillin_gym.sim.api import SimulationConfig, simulate_batch
from penicillin_gym.sim.step import DEFAULT_PH_PID_MODE, PH_PID_MODES


def test_both_modes_are_offered():
    assert set(PH_PID_MODES) == {"matlab", "corrected"}


def test_default_is_recorded_in_the_config():
    assert SimulationConfig().ph_pid_mode == DEFAULT_PH_PID_MODE


@pytest.mark.parametrize("mode", PH_PID_MODES)
def test_each_mode_runs(mode):
    result = simulate_batch(batch_length=10.0, seed=0, ph_pid_mode=mode)
    assert result is not None


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError, match="Unknown ph_pid_mode"):
        simulate_batch(batch_length=2.0, seed=0, ph_pid_mode="whatever")


def test_the_two_modes_actually_differ():
    """Guards the wiring: a mode that never reaches the PID would make the
    switch look functional while changing nothing."""
    import numpy as np

    out = {}
    for mode in PH_PID_MODES:
        r = simulate_batch(batch_length=30.0, seed=0, ph_pid_mode=mode)
        out[mode] = np.asarray(r.data.Fb.y, dtype=np.float64)

    assert not np.allclose(out["matlab"], out["corrected"]), (
        "base flow is identical in both modes; ph_pid_mode is not reaching "
        "the pH controller"
    )
