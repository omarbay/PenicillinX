"""Tests for the step-by-step simulation API in indpensim.api."""

import pytest
import numpy as np

from penicillin_gym.sim.api import (
    SimulationConfig,
    create_stepper,
    step_simulation,
    get_observation_from_stepper,
    get_recipe_defaults,
    stepper_to_dataframe,
)


@pytest.fixture
def stepper():
    """Create a fresh stepper with deterministic seed."""
    return create_stepper(seed=42)


class TestCreateStepper:
    def test_creates_with_defaults(self, stepper):
        assert stepper.k == 1
        assert stepper.done is False
        assert stepper.N > 0
        assert stepper.config.seed == 42

    def test_creates_with_config(self):
        cfg = SimulationConfig(batch_length=100.0, seed=7)
        s = create_stepper(config=cfg)
        assert s.config.batch_length == 100.0
        assert s.config.seed == 7
        assert s.N == int(100.0 / 0.2)

    def test_creates_with_overrides(self):
        s = create_stepper(seed=42, batch_length=50.0, faults=3)
        assert s.config.batch_length == 50.0
        assert s.config.faults == 3

    def test_invalid_control_strategy_raises(self):
        with pytest.raises(ValueError, match="Unsupported control_strategy"):
            create_stepper(seed=42, control_strategy="invalid")

    def test_initial_history_has_one_entry(self, stepper):
        assert len(stepper.history) == 1
        assert stepper.history[0]["step"] == 1

    def test_pid_state_initialized(self, stepper):
        assert len(stepper.pH_H_hist) == 3
        assert len(stepper.T_hist) == 3
        assert stepper.muX_hist is not None
        assert len(stepper.muX_hist) == 66


class TestStepSimulation:
    def test_advances_one_step(self, stepper):
        s2 = step_simulation(stepper)
        assert s2.k == 2
        assert s2.done is False
        assert len(s2.history) == 2

    def test_does_not_mutate_original(self, stepper):
        s2 = step_simulation(stepper)
        assert stepper.k == 1
        assert s2.k == 2

    def test_multiple_steps(self, stepper):
        s = stepper
        for _ in range(10):
            s = step_simulation(s)
        assert s.k == 11
        assert len(s.history) == 11

    def test_done_at_end(self):
        s = create_stepper(seed=42, batch_length=1.0)  # 5 steps
        for _ in range(5):
            s = step_simulation(s)
        assert s.done is True

    def test_noop_after_done(self):
        s = create_stepper(seed=42, batch_length=1.0)
        for _ in range(5):
            s = step_simulation(s)
        s2 = step_simulation(s)
        assert s2.k == s.k  # unchanged

    def test_feed_overrides(self, stepper):
        s = step_simulation(stepper, feed_overrides={"Fs": 100.0})
        obs = get_observation_from_stepper(s)
        # Should have advanced and recorded Fs
        assert s.k == 2
        assert obs.get("Fs") is not None

    def test_setpoint_override(self, stepper):
        s = step_simulation(stepper, T_setpoint=300.0, pH_setpoint=6.0)
        assert s.k == 2

    def test_uses_configured_solver_tolerances(self):
        import penicillin_gym.sim.api as api_mod

        cfg = SimulationConfig(batch_length=1.0, seed=42, ode_rtol=5e-4, ode_atol=2e-7)
        s = create_stepper(config=cfg)

        captured = {}
        original = api_mod._solve_step_jitted

        def fake_solve_step_jitted(**kwargs):
            captured["ode_rtol"] = kwargs["ode_rtol"]
            captured["ode_atol"] = kwargs["ode_atol"]
            return kwargs["state"]

        try:
            api_mod._solve_step_jitted = fake_solve_step_jitted
            s2 = step_simulation(s)
            assert s2.k == 2
        finally:
            api_mod._solve_step_jitted = original

        assert captured["ode_rtol"] == pytest.approx(5e-4)
        assert captured["ode_atol"] == pytest.approx(2e-7)


class TestObservation:
    def test_observation_keys(self, stepper):
        obs = get_observation_from_stepper(stepper)
        assert "substrate" in obs
        assert "penicillin" in obs
        assert "biomass" in obs
        assert "temperature" in obs
        assert "ph" in obs
        assert "time_hours" in obs
        assert "step" in obs
        assert "done" in obs

    def test_initial_values_sane(self, stepper):
        obs = get_observation_from_stepper(stepper)
        assert obs["substrate"] > 0
        assert obs["biomass"] > 0
        assert obs["volume"] > 0
        assert 250 < obs["temperature"] < 350
        assert 4.0 < obs["ph"] < 9.0


class TestRecipeDefaults:
    def test_returns_dict(self, stepper):
        recipe = get_recipe_defaults(stepper)
        assert isinstance(recipe, dict)
        assert "Fs" in recipe
        assert "Fg" in recipe
        assert "Foil" in recipe
        assert "pressure" in recipe


class TestStepperToDataframe:
    def test_returns_dataframe(self, stepper):
        s = stepper
        for _ in range(5):
            s = step_simulation(s)
        df = stepper_to_dataframe(s)
        assert len(df) == 6  # 1 initial + 5 steps
        assert "time_hours" in df.columns
        assert "substrate" in df.columns


class TestDeterminism:
    def test_same_seed_same_result(self):
        s1 = create_stepper(seed=42)
        s2 = create_stepper(seed=42)
        s1 = step_simulation(s1)
        s2 = step_simulation(s2)
        obs1 = get_observation_from_stepper(s1)
        obs2 = get_observation_from_stepper(s2)
        for key in ["substrate", "penicillin", "biomass", "temperature", "ph"]:
            assert obs1[key] == pytest.approx(obs2[key], rel=1e-6)
