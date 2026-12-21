"""The action space must match what the MATLAB reference actually allows.

Two bounds were wrong and both failed in the same direction: they rejected
settings the simulator itself uses.

  fpaa_rate  capped at 20 L/h, but fctrl_indpensim.m:435,437 drives Fpaa with
             PIDSimple3(..., 0, 150, ...) -- output limits 0 to 150 L/h.
  pressure   required 0.5-2.0 bar, but the recipe setpoints in
             fctrl_indpensim.m:244 are [0.6 0.7 0.8 0.9 1.1 1 0.9 0.9],
             so the usable band is about 0.6-1.1 bar, and 1.5 bar -- which
             the old range accepted -- is off the recipe envelope.

Fault 2 drives pressure to 2 bar (fctrl_indpensim.m:345,349). That is not an
action: faults are injected inside the simulator and never pass through
Action validation, so the tighter action bound does not block the fault.
"""

import pytest

from penicillin_gym.env.schemas import ACTION_SPACE_INFO, Action
from penicillin_gym.env.gym import FermentationEnv


# fctrl_indpensim.m:435,437 -- PIDSimple3 output limits for Fpaa
MATLAB_FPAA_MIN, MATLAB_FPAA_MAX = 0.0, 150.0
# fctrl_indpensim.m:244 -- Recipe_pres_sp
MATLAB_RECIPE_PRESSURES = [0.6, 0.7, 0.8, 0.9, 1.1, 1.0, 0.9, 0.9]


def test_fpaa_bound_matches_matlab_pid_limits():
    bounds = ACTION_SPACE_INFO["fpaa_rate"]
    assert bounds["min"] == MATLAB_FPAA_MIN
    assert bounds["max"] == MATLAB_FPAA_MAX


def test_pressure_bound_covers_every_recipe_setpoint():
    bounds = ACTION_SPACE_INFO["pressure"]
    for sp in MATLAB_RECIPE_PRESSURES:
        assert bounds["min"] <= sp <= bounds["max"], f"recipe pressure {sp} rejected"


def test_pressure_bound_excludes_values_off_the_recipe_envelope():
    """1.5 bar was accepted under the old [0.5, 2.0] range."""
    assert ACTION_SPACE_INFO["pressure"]["max"] < 1.5


@pytest.mark.parametrize("fpaa", [0.0, 75.0, 150.0])
def test_env_accepts_fpaa_across_the_matlab_range(fpaa):
    env = FermentationEnv(seed=0)
    env.reset()
    env._validate_action(Action(fpaa_rate=fpaa))  # must not raise


def test_env_rejects_fpaa_above_the_matlab_limit():
    env = FermentationEnv(seed=0)
    env.reset()
    with pytest.raises(ValueError, match="fpaa_rate"):
        env._validate_action(Action(fpaa_rate=150.1))


def test_observation_reports_weight_distinct_from_volume():
    """Wt is its own state; the observation used to report V as the weight."""
    env = FermentationEnv(seed=0)
    obs = env.reset()
    assert hasattr(obs, "weight")
    assert obs.weight > 0.0
    assert obs.weight != pytest.approx(obs.volume), (
        "weight equals volume; it is probably still reporting V"
    )


def test_observation_round_trips_weight():
    env = FermentationEnv(seed=0)
    obs = env.reset()
    from penicillin_gym.env.schemas import Observation

    assert Observation.from_dict(obs.to_dict()).weight == pytest.approx(obs.weight)
