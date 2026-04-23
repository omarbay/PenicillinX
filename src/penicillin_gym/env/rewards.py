"""Pluggable reward functions for FermentationEnv.

Reward functions follow the RewardFn protocol: given current and previous
observations plus the action taken, return a RewardInfo with total reward
and component breakdown.

Default: no_reward (agent computes its own reward externally).
Provided: penicillin_yield_reward (delta P production per step).
"""

from __future__ import annotations

from typing import Optional, Protocol

from penicillin_gym.env.schemas import Action, Observation, RewardInfo


class RewardFn(Protocol):
    """Protocol for reward functions."""

    def __call__(
        self,
        obs: Observation,
        prev_obs: Optional[Observation],
        action: Optional[Action],
    ) -> RewardInfo: ...


def no_reward(
    obs: Observation,
    prev_obs: Optional[Observation] = None,
    action: Optional[Action] = None,
) -> RewardInfo:
    """Default: zero reward. Agent computes its own reward externally."""
    return RewardInfo(total=0.0, components={})


def penicillin_yield_reward(
    obs: Observation,
    prev_obs: Optional[Observation] = None,
    action: Optional[Action] = None,
) -> RewardInfo:
    """Reward = change in penicillin concentration per step."""
    if prev_obs is None:
        return RewardInfo(total=0.0, components={"delta_P": 0.0})
    delta_P = obs.penicillin - prev_obs.penicillin
    return RewardInfo(total=delta_P, components={"delta_P": delta_P})
