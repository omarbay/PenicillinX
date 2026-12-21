"""Response formatting utilities for step results.

Pure functions with no MCP dependency. Formats Observation and reward
data into standardized dicts for tool responses.

Reuse targets:
    - MCP tools: advance_time, run_to_hour, adjust_*, harvest
    - REST API: same response format
"""

from __future__ import annotations

from typing import Optional

from penicillin_gym.env.schemas import Observation


def step_result(
    obs: Observation,
    reward,
    done: bool,
    info: dict,
    prev_obs: Optional[Observation] = None,
) -> dict:
    """Format a simulation step result with optional delta from previous state.

    Args:
        obs: Current observation after stepping.
        reward: RewardInfo from env.step().
        done: Whether the batch is complete.
        info: Info dict from env.step().
        prev_obs: Previous observation for delta calculation.

    Returns:
        Dict with observation, reward, done, info, and optional delta.
    """
    result = {
        "observation": obs.to_dict(),
        "reward": {"total": reward.total, "components": reward.components},
        "done": done,
        "info": info,
    }
    if prev_obs is not None:
        result["delta"] = {
            "hours": round(obs.time_hours - prev_obs.time_hours, 2),
            "penicillin": round(obs.penicillin - prev_obs.penicillin, 4),
            "biomass": round(obs.biomass - prev_obs.biomass, 4),
            "substrate": round(obs.substrate - prev_obs.substrate, 4),
            "volume": round(obs.volume - prev_obs.volume, 1),
            "dissolved_oxygen": round(
                obs.dissolved_oxygen - prev_obs.dissolved_oxygen, 3
            ),
        }
    return result
