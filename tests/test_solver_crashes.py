"""Regression tests for ODE solver crash scenarios.

These test scenarios that previously caused unhandled crashes:
- Persistent harvest draining the vessel to low volumes during run_to_completion
- harvest(drain=True) hitting dopri5 stiffness at low volumes
- Multi-step advance with persistent harvest
- Sign convention for harvest rates in MCP tools
- Persistent T/pH setpoints via recipe_overrides
"""

import pytest

pytestmark = pytest.mark.slow

from penicillin_gym.env.gym import FermentationEnv
from penicillin_gym.env.schemas import Action
from penicillin_gym.sim.api import (
    create_stepper,
    step_simulation,
    set_recipe_overrides,
    stepper_to_batch_result,
)


# ---- Fixtures ----

@pytest.fixture
def env_at_hour_100():
    """Env advanced to hour 100 (step 500) with established culture."""
    env = FermentationEnv(seed=42)
    env.reset()
    action = Action(mode="setpoint", n_steps=500)
    env.step(action)
    return env


@pytest.fixture
def stepper_at_step_500():
    """Raw stepper at step 500."""
    stepper = create_stepper(seed=42)
    for _ in range(500):
        stepper = step_simulation(stepper)
    return stepper


# ---- Solver crash: persistent harvest + run_to_completion ----

class TestPersistentHarvestCompletion:
    """Persistent harvest can drain the vessel, causing solver stiffness.
    run_to_completion and env.step must handle this gracefully.
    """

    def test_run_to_completion_with_persistent_harvest_no_crash(self, env_at_hour_100):
        """Setting a persistent harvest and running to completion should not crash."""
        env = env_at_hour_100
        env.set_recipe({"F_discharge": -2000.0})
        result = env.run_to_completion()
        # Should complete (possibly early due to solver limit)
        assert env.done

    def test_stepper_to_batch_result_with_persistent_harvest(self, stepper_at_step_500):
        """stepper_to_batch_result with persistent harvest should not crash."""
        stepper = stepper_at_step_500
        set_recipe_overrides(stepper, {"F_discharge": -2000.0})
        result, final_stepper = stepper_to_batch_result(stepper)
        assert final_stepper.done
        assert result.stats.penicillin_yield_total > 0

    def test_multi_step_with_persistent_harvest_no_crash(self, env_at_hour_100):
        """advance_time equivalent (large n_steps) with harvest should not crash."""
        env = env_at_hour_100
        env.set_recipe({"F_discharge": -3000.0})
        # Try to advance 500 steps (100 hours) — vessel will drain before that
        action = Action(mode="setpoint", n_steps=500)
        obs, reward, done, info = env.step(action)
        # Should stop gracefully, not throw
        assert env.done


# ---- Solver crash: drain to low volumes ----

class TestDrainSolverStability:
    """The dopri5 solver hits max_steps at low volumes (~12kL) with certain
    drain rates. The drain loop must handle this with fallback rates.
    """

    def test_drain_reaches_low_volume(self, env_at_hour_100):
        """Drain loop should get below 15kL without crashing."""
        env = env_at_hour_100
        # Advance to late batch for more product
        action = Action(mode="setpoint", n_steps=400)
        env.step(action)

        initial_vol = env.get_observation().volume
        assert initial_vol > 50000  # should be ~75kL

        # Simulate the drain loop from mcp_tools
        HEEL_VOLUME = 5_000.0
        FALLBACK_RATES = [3000.0, 1500.0, 100.0]
        steps_taken = 0
        while not env.done:
            cur_obs = env.get_observation()
            vol = cur_obs.volume
            if vol <= HEEL_VOLUME:
                break
            primary_rate = min(5000.0, vol * 0.25)
            stepped = False
            for rate in [primary_rate] + FALLBACK_RATES:
                action = Action(mode="setpoint", fremoved=-rate)
                try:
                    env.step(action)
                    steps_taken += 1
                    stepped = True
                    break
                except Exception:
                    continue
            if not stepped:
                break

        final_vol = env.get_observation().volume
        assert final_vol < 15000, f"Drain stopped too early at {final_vol:.0f}L"
        assert steps_taken > 50, f"Only {steps_taken} drain steps — expected >50"

    def test_drain_survives_crash_region(self):
        """Draining through the ~12kL region where specific rates crash should
        succeed via the fallback mechanism (retry with different rates)."""
        stepper = create_stepper(seed=42)
        for _ in range(900):
            stepper = step_simulation(stepper)

        # Drain with fallback loop (mirrors mcp_tools harvest drain logic)
        HEEL = 5_000.0
        FALLBACK_RATES = [3000.0, 1500.0, 100.0]
        steps = 0
        while float(stepper.state.V) > HEEL and not stepper.done:
            vol = float(stepper.state.V)
            primary = min(5000.0, vol * 0.25)
            stepped = False
            for rate in [primary] + FALLBACK_RATES:
                try:
                    stepper = step_simulation(
                        stepper, feed_overrides={"F_discharge": -rate}
                    )
                    steps += 1
                    stepped = True
                    break
                except (ValueError, RuntimeError):
                    continue
            if not stepped:
                break

        final_vol = float(stepper.state.V)
        # Should get well past the ~12kL crash region
        assert final_vol < 10000, (
            f"Fallback drain stopped at {final_vol:.0f}L — "
            "should get below 10kL"
        )


# ---- Sign convention ----

class TestHarvestSignConvention:
    """MCP tools accept positive harvest rates but F_discharge uses negative
    values internally. Verify the conversion works correctly.
    """

    def test_positive_harvest_reduces_volume(self, env_at_hour_100):
        """Positive harvest_rate in Action should reduce volume."""
        env = env_at_hour_100
        vol_before = env.get_observation().volume
        action = Action(mode="setpoint", fremoved=-4000.0)  # internal convention
        env.step(action)
        vol_after = env.get_observation().volume
        assert vol_after < vol_before, "Negative fremoved should remove volume"

    def test_persistent_harvest_sign_in_recipe(self, env_at_hour_100):
        """set_recipe with negative F_discharge should actually remove volume."""
        env = env_at_hour_100
        vol_before = env.get_observation().volume
        env.set_recipe({"F_discharge": -1000.0})
        # Advance 10 steps
        action = Action(mode="setpoint", n_steps=10)
        env.step(action)
        vol_after = env.get_observation().volume
        expected_removal = 1000.0 * 0.2 * 10  # rate * h * steps = 2000L
        actual_removal = vol_before - vol_after
        # Allow some margin for feeds adding volume
        assert actual_removal > expected_removal * 0.5, (
            f"Expected ~{expected_removal:.0f}L removal, got {actual_removal:.0f}L"
        )


# ---- Persistent T/pH setpoints ----

class TestPersistentSetpoints:
    """T/pH setpoints stored in recipe_overrides should persist through
    step_simulation calls without explicit parameters.
    """

    def test_temperature_persists_via_recipe_overrides(self):
        """T_setpoint in recipe_overrides should affect PID without explicit param."""
        stepper = create_stepper(seed=42)
        for _ in range(100):
            stepper = step_simulation(stepper)
        t_before = float(stepper.state.T)

        # Set persistent 294K
        set_recipe_overrides(stepper, {"T_setpoint": 294.0})

        # Advance 50 steps with NO explicit T_setpoint param
        for _ in range(50):
            stepper = step_simulation(stepper)
        t_after = float(stepper.state.T)

        # Control: no override
        stepper_ctrl = create_stepper(seed=42)
        for _ in range(150):
            stepper_ctrl = step_simulation(stepper_ctrl)
        t_ctrl = float(stepper_ctrl.state.T)

        # With 294K override, temperature should be lower than control
        assert t_after < t_ctrl - 0.5, (
            f"T with 294K override ({t_after:.2f}K) should be well below "
            f"control ({t_ctrl:.2f}K)"
        )

    def test_ph_persists_via_recipe_overrides(self):
        """pH_setpoint in recipe_overrides should affect PID."""
        stepper = create_stepper(seed=42)
        for _ in range(100):
            stepper = step_simulation(stepper)

        # Set persistent pH=7.0 (higher than default 6.5)
        set_recipe_overrides(stepper, {"pH_setpoint": 7.0})

        for _ in range(50):
            stepper = step_simulation(stepper)

        import math
        ph_after = -math.log10(max(float(stepper.state.pH_H), 1e-14))

        # Control
        stepper_ctrl = create_stepper(seed=42)
        for _ in range(150):
            stepper_ctrl = step_simulation(stepper_ctrl)
        ph_ctrl = -math.log10(max(float(stepper_ctrl.state.pH_H), 1e-14))

        # With pH=7.0 override, pH should be higher than control
        assert ph_after > ph_ctrl + 0.05, (
            f"pH with 7.0 override ({ph_after:.2f}) should be above "
            f"control ({ph_ctrl:.2f})"
        )
