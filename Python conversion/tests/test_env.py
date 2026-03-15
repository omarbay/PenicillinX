"""Tests for orchestrator.env.FermentationEnv."""

import pytest

from orchestrator.env import FermentationEnv
from orchestrator.schemas import Action, Observation, RewardInfo
from orchestrator.rewards import no_reward, penicillin_yield_reward


@pytest.fixture
def env():
    """Create and reset a FermentationEnv with deterministic seed."""
    e = FermentationEnv(seed=42)
    e.reset()
    return e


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
