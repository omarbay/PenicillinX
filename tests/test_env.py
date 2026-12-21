"""Tests for orchestrator.env.FermentationEnv."""

import pytest
from unittest.mock import patch

from penicillin_gym.env.gym import FermentationEnv
from penicillin_gym.env.schemas import Action, Observation, RewardInfo
from penicillin_gym.env.rewards import no_reward, penicillin_yield_reward


@pytest.fixture
def fresh_env():
    """FermentationEnv that has been reset but not stepped."""
    e = FermentationEnv(seed=42)
    e.reset()
    return e


@pytest.fixture
def stepped_env(fresh_env):
    """FermentationEnv that has been reset and stepped once."""
    fresh_env.step()
    return fresh_env


# Keep backward-compatible alias for existing tests
@pytest.fixture
def env(fresh_env):
    return fresh_env


class TestReset:
    def test_returns_observation(self):
        e = FermentationEnv(seed=42)
        obs = e.reset()
        assert isinstance(obs, Observation)
        assert obs.step == 1
        assert obs.done is False

    def test_reset_with_seed_override(self):
        e = FermentationEnv(seed=42)
        obs1 = e.reset(seed=100)
        e2 = FermentationEnv(seed=100)
        obs2 = e2.reset()
        assert obs1.substrate == pytest.approx(obs2.substrate, rel=1e-6)

    def test_double_reset(self, env):
        obs1 = env.reset(seed=42)
        assert obs1.step == 1
        assert not env.done


class TestStep:
    def test_step_returns_tuple(self, env):
        result = env.step()
        assert len(result) == 4
        obs, reward, done, info = result
        assert isinstance(obs, Observation)
        assert isinstance(reward, RewardInfo)
        assert isinstance(done, bool)
        assert isinstance(info, dict)

    def test_step_advances_time(self, env):
        obs, _, _, _ = env.step()
        assert obs.step == 2
        assert obs.time_hours > 0

    def test_step_with_none_action(self, env):
        obs, _, _, _ = env.step(None)
        assert obs.step == 2

    def test_step_setpoint_mode(self, env):
        action = Action(mode="setpoint", t_setpoint=300.0)
        obs, _, _, _ = env.step(action)
        assert obs.step == 2

    def test_step_with_feed_override(self, env):
        action = Action(mode="setpoint", fs_feed_rate=100.0)
        obs, _, _, _ = env.step(action)
        assert obs.step == 2

    def test_step_direct_mode(self, env):
        action = Action(
            mode="direct",
            fs_feed_rate=50.0,
            fg_aeration=30.0,
            fc_cooling=500.0,
            fh_heating=100.0,
        )
        obs, _, _, _ = env.step(action)
        assert obs.step == 2

    def test_multi_step(self, env):
        action = Action(mode="setpoint", n_steps=5)
        obs, _, _, _ = env.step(action)
        assert obs.step == 6

    def test_default_reward_is_zero(self, env):
        _, reward, _, _ = env.step()
        assert reward.total == 0.0

    def test_step_before_reset_raises(self):
        e = FermentationEnv(seed=42)
        with pytest.raises(RuntimeError, match="reset"):
            e.step()


class TestRewards:
    def test_penicillin_yield_reward(self):
        e = FermentationEnv(seed=42, reward_fn=penicillin_yield_reward)
        e.reset()
        # First step: prev_obs is None → reward 0
        _, r1, _, _ = e.step()
        assert r1.total == 0.0
        # Second step: should have delta_P
        _, r2, _, _ = e.step()
        assert "delta_P" in r2.components


class TestProperties:
    def test_done_before_reset(self):
        e = FermentationEnv(seed=42)
        assert e.done is False

    def test_config_before_reset(self):
        e = FermentationEnv(seed=42, batch_length=100.0)
        # config set at construction time may be None (lazy)
        # but after reset it's available
        e.reset()
        assert e.config is not None
        assert e.config.batch_length == 100.0


class TestGetObservation:
    def test_without_advancing(self, env):
        obs = env.get_observation()
        assert isinstance(obs, Observation)

    def test_before_reset_raises(self):
        e = FermentationEnv(seed=42)
        with pytest.raises(RuntimeError, match="reset"):
            e.get_observation()


class TestGetHistory:
    def test_returns_dataframe(self, env):
        for _ in range(3):
            env.step()
        df = env.get_history()
        assert len(df) == 4  # 1 initial + 3 steps
        assert "time_hours" in df.columns

    def test_before_reset_raises(self):
        e = FermentationEnv(seed=42)
        with pytest.raises(RuntimeError, match="reset"):
            e.get_history()


class TestRecipeDefaults:
    def test_returns_dict(self, env):
        recipe = env.get_recipe_defaults()
        assert isinstance(recipe, dict)
        assert "Fs" in recipe

    def test_before_reset_raises(self):
        e = FermentationEnv(seed=42)
        with pytest.raises(RuntimeError, match="reset"):
            e.get_recipe_defaults()


class TestActionSpaceInfo:
    def test_returns_dict(self):
        info = FermentationEnv.action_space_info()
        assert "fs_feed_rate" in info
        assert "t_setpoint" in info
        assert info["fs_feed_rate"]["unit"] == "L/h"


class TestDeterminism:
    def test_same_seed_same_trajectory(self):
        e1 = FermentationEnv(seed=42)
        e2 = FermentationEnv(seed=42)
        obs1 = e1.reset()
        obs2 = e2.reset()
        assert obs1.substrate == pytest.approx(obs2.substrate, rel=1e-6)

        o1, _, _, _ = e1.step()
        o2, _, _, _ = e2.step()
        assert o1.penicillin == pytest.approx(o2.penicillin, rel=1e-6)
        assert o1.biomass == pytest.approx(o2.biomass, rel=1e-6)


class TestSolverFailurePath:
    def test_solver_exception_sets_done(self, fresh_env):
        """RuntimeError from step_simulation → done=True without crashing."""
        with patch("penicillin_gym.env.gym.step_simulation", side_effect=RuntimeError("ODE diverged")):
            obs, reward, done, info = fresh_env.step()
        assert done is True
        assert fresh_env.done is True

    def test_solver_value_error_sets_done(self, fresh_env):
        """ValueError from step_simulation (JAX wraps solver failures in ValueError) → done=True."""
        with patch("penicillin_gym.env.gym.step_simulation", side_effect=ValueError("negative volume")):
            obs, reward, done, info = fresh_env.step()
        assert done is True
        assert fresh_env.done is True

    def test_done_env_returns_without_advancing(self, fresh_env):
        """After done=True, further step() calls return without advancing time."""
        with patch("penicillin_gym.env.gym.step_simulation", side_effect=RuntimeError("fail")):
            fresh_env.step()
        obs_before = fresh_env.get_observation()
        obs_after, _, _, _ = fresh_env.step()
        assert obs_before.step == obs_after.step


class TestActionBoundsValidation:
    """Action fields outside valid ranges raise ValueError."""

    def test_fs_too_large(self, fresh_env):
        with pytest.raises(ValueError, match="fs_feed_rate"):
            fresh_env.step(Action(mode="setpoint", fs_feed_rate=9999.0))

    def test_temperature_below_min(self, fresh_env):
        with pytest.raises(ValueError, match="t_setpoint"):
            fresh_env.step(Action(mode="setpoint", t_setpoint=200.0))

    def test_temperature_above_max(self, fresh_env):
        with pytest.raises(ValueError, match="t_setpoint"):
            fresh_env.step(Action(mode="setpoint", t_setpoint=400.0))

    def test_ph_out_of_range(self, fresh_env):
        with pytest.raises(ValueError, match="ph_setpoint"):
            fresh_env.step(Action(mode="setpoint", ph_setpoint=15.0))

    def test_pressure_above_max(self, fresh_env):
        """Range is [0, 1.2] bar, covering the recipe setpoints 0.6-1.1
        (fctrl_indpensim.m:244). 1.5 bar is off the envelope and was wrongly
        accepted under the old [0.5, 2.0] range."""
        with pytest.raises(ValueError, match="pressure"):
            fresh_env.step(Action(mode="setpoint", pressure=1.5))

    def test_harvest_positive_raises(self, fresh_env):
        """fremoved must be non-positive (internal convention: negative = outflow)."""
        with pytest.raises(ValueError, match="fremoved"):
            fresh_env.step(Action(mode="setpoint", fremoved=1000.0))

    def test_valid_action_does_not_raise(self, fresh_env):
        """Confirm in-range values pass without error."""
        obs, _, _, _ = fresh_env.step(Action(mode="setpoint", fs_feed_rate=80.0, t_setpoint=298.0))
        assert obs.step == 2

    def test_none_fields_are_skipped(self, fresh_env):
        """None fields are not validated (they use recipe defaults)."""
        obs, _, _, _ = fresh_env.step(Action(mode="setpoint", fs_feed_rate=None))
        assert obs.step == 2


class TestAdversarialState:
    """Adversarial but valid actions should not crash the environment."""

    def test_aggressive_harvest_stress(self, fresh_env):
        action = Action(mode="setpoint", fremoved=-5000.0, fs_feed_rate=0.0, n_steps=20)
        obs, _, done, _ = fresh_env.step(action)

        # The env may terminate early if dynamics become unstable, but it should
        # not crash and must return a valid observation payload.
        assert isinstance(obs.step, int)
        assert obs.step >= 2
        assert done in (True, False)
        assert obs.volume >= 0.0


class TestMuXDeclineProtection:
    """T4: muX decline protection prevents mux_max from being permanently 0."""

    def test_long_run_no_nan(self):
        """Running 300 steps without NaN verifies muX decline protection is active."""
        import jax.numpy as jnp
        from penicillin_gym.sim.api import simulate_batch

        result = simulate_batch(batch_length=60.0, seed=42)
        assert not bool(jnp.isnan(result.data.P.y).any()), "NaN in penicillin (muX decline protection may be broken)"
        assert not bool(jnp.isnan(result.data.X.y).any()), "NaN in biomass"

    def test_constants_consistency(self):
        """MUX threshold constants must be self-consistent."""
        from penicillin_gym.sim.constants import (
            MUX_HISTORY_LENGTH,
            MUX_REDUCTION_STEP_THRESHOLD,
            MUX_DECLINING_COUNT_THRESHOLD,
        )
        assert MUX_DECLINING_COUNT_THRESHOLD < MUX_HISTORY_LENGTH, \
            "Need at least one non-declining entry in the window"
        assert MUX_REDUCTION_STEP_THRESHOLD < MUX_HISTORY_LENGTH, \
            "Protection must activate before history is fully populated"


class TestPenicillinRewardEdgeCases:
    """T5: penicillin_yield_reward edge cases."""

    def test_decreasing_penicillin_gives_negative_reward(self):
        from penicillin_gym.env.rewards import penicillin_yield_reward
        from penicillin_gym.env.schemas import Observation

        def _make_obs(p):
            return Observation(
                step=1, time_hours=1.0, done=False,
                penicillin=p, biomass=1.0, substrate=1.0,
                dissolved_oxygen=5.0, ph=6.5, temperature=297.0,
                volume=100.0, weight=110.0, viscosity=4.0,
                co2_offgas=0.5, o2_offgas=0.2,
                paa=100.0, nh3=50.0, mu_x=0.1, mu_p=0.04,
                a0=0.3, a1=0.4, a3=0.2, a4=0.1,
            )

        obs_high = _make_obs(0.05)
        obs_low = _make_obs(0.03)
        reward = penicillin_yield_reward(obs_low, prev_obs=obs_high)
        assert reward.total < 0.0, "Decreasing penicillin should give negative reward"
        assert reward.components["delta_P"] < 0.0

    def test_zero_delta_gives_zero_reward(self):
        from penicillin_gym.env.rewards import penicillin_yield_reward
        from penicillin_gym.env.schemas import Observation

        def _make_obs(p):
            return Observation(
                step=1, time_hours=1.0, done=False,
                penicillin=p, biomass=1.0, substrate=1.0,
                dissolved_oxygen=5.0, ph=6.5, temperature=297.0,
                volume=100.0, weight=110.0, viscosity=4.0,
                co2_offgas=0.5, o2_offgas=0.2,
                paa=100.0, nh3=50.0, mu_x=0.1, mu_p=0.04,
                a0=0.3, a1=0.4, a3=0.2, a4=0.1,
            )

        obs = _make_obs(0.05)
        reward = penicillin_yield_reward(obs, prev_obs=obs)
        assert reward.total == 0.0
        assert reward.components["delta_P"] == 0.0
