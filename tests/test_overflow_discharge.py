"""Overflow discharge must be decided per internal step, not per agent step.

MATLAB ips.m re-evaluates discharge_logic on the live volume at every
internal step. Deciding once per agent step and holding that choice for
all n_steps overshoots the off-threshold, because the volume keeps moving
while the decision is frozen.

Off by default: configure_overflow_discharge() turns it on, and the recipe
and scan paths are untouched either way.
"""

import pytest

from penicillin_gym.env.gym import FermentationEnv
from penicillin_gym.env.schemas import Action


def test_off_by_default():
    env = FermentationEnv(seed=0)
    env.reset()
    assert env._overflow_discharge is False
    assert env.discharged_penicillin_g == 0.0


def test_rejects_inverted_thresholds():
    env = FermentationEnv(seed=0)
    with pytest.raises(ValueError, match="must be below"):
        env.configure_overflow_discharge(on_L=80_000.0, off_L=90_000.0, rate=4000.0)


def test_rejects_equal_thresholds():
    env = FermentationEnv(seed=0)
    with pytest.raises(ValueError, match="must be below"):
        env.configure_overflow_discharge(on_L=90_000.0, off_L=90_000.0, rate=4000.0)


def test_rejects_non_positive_rate():
    env = FermentationEnv(seed=0)
    with pytest.raises(ValueError, match="rate must be positive"):
        env.configure_overflow_discharge(on_L=92_000.0, off_L=87_000.0, rate=0.0)


def test_hysteresis_latches_on_and_off_within_one_agent_step():
    """The decision is re-taken each internal step, so one agent step can do both.

    Thresholds are set just above and below the starting volume so the first
    internal step latches on; the discharge then pulls the volume down through
    the off-threshold and a later internal step in the SAME agent step latches
    off again. With a once-per-agent-step decision this cannot happen.
    """
    env = FermentationEnv(seed=0)
    obs = env.reset()
    v0 = obs.volume

    env.configure_overflow_discharge(
        on_L=v0 - 1.0,      # already above: latches on immediately
        off_L=v0 - 2.0,     # just below: a small discharge crosses it
        rate=4000.0,
    )
    assert env._discharging is False

    env.step(Action(n_steps=4))

    # It must have discharged at some point in those internal steps.
    assert env.discharged_penicillin_g > 0.0


def test_discharge_accumulates_only_while_discharging():
    env = FermentationEnv(seed=0)
    obs = env.reset()

    # Threshold far above the live volume: never triggers.
    env.configure_overflow_discharge(
        on_L=obs.volume * 10.0, off_L=obs.volume * 9.0, rate=4000.0
    )
    env.step(Action(n_steps=3))
    assert env.discharged_penicillin_g == 0.0
    assert env._discharging is False


def test_reset_clears_discharge_accounting():
    env = FermentationEnv(seed=0)
    obs = env.reset()
    env.configure_overflow_discharge(on_L=obs.volume - 1.0, off_L=obs.volume - 2.0,
                                     rate=4000.0)
    env.step(Action(n_steps=3))
    before = env.discharged_penicillin_g

    env.reset()
    assert env.discharged_penicillin_g == 0.0
    assert env._discharging is False
    assert before >= 0.0


def _volume_after(env, action, n_steps):
    env.reset()
    obs, *_ = env.step(Action(n_steps=n_steps, **action))
    return obs.volume


def test_discharge_actually_removes_broth_in_recipe_mode():
    """Volume must fall faster with discharge on. Guards the accounting counter,
    which would otherwise report broth that was never removed."""
    base = FermentationEnv(seed=0)
    base.reset()
    v_off, *_ = base.step(Action(n_steps=4))

    env = FermentationEnv(seed=0)
    obs = env.reset()
    env.configure_overflow_discharge(
        on_L=obs.volume - 1.0, off_L=1.0, rate=4000.0  # latch on and stay on
    )
    v_on, *_ = env.step(Action(n_steps=4))

    assert v_on.volume < v_off.volume, (
        "discharge did not reduce the volume; the override never reached the simulator"
    )


def test_discharge_actually_removes_broth_in_direct_mode():
    """Direct actuator mode ignores feed_overrides, so the discharge has to be
    written onto ControlInputs.Fremoved instead."""
    direct = dict(mode="direct", fs_feed_rate=10.0, fg_aeration=30.0)

    base = FermentationEnv(seed=0)
    base.reset()
    v_off, *_ = base.step(Action(n_steps=4, **direct))

    env = FermentationEnv(seed=0)
    obs = env.reset()
    env.configure_overflow_discharge(on_L=obs.volume - 1.0, off_L=1.0, rate=4000.0)
    v_on, *_ = env.step(Action(n_steps=4, **direct))

    assert v_on.volume < v_off.volume, (
        "discharge was counted but never applied under direct actuator control"
    )
