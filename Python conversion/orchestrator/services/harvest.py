"""Reactor drain logic — adaptive product recovery.

Pure function with no MCP dependency. Takes a FermentationEnv and
drains the reactor to a heel volume using adaptive fallback rates.

Reuse targets:
    - MCP tools: harvest (drain=True)
    - RL env: end-of-batch drain action
    - Scripts/notebooks: direct import
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from orchestrator.env import FermentationEnv
from orchestrator.schemas import Action, Observation
from orchestrator.services.base import BaseService, ServiceError


class HarvestService(BaseService):
    """Harvest service — reactor drain and product recovery."""

    logger = logging.getLogger(__name__)

# ---- Constants ----

HEEL_VOLUME = 5_000.0  # L — minimum target volume (~5% of 100,000L vessel)
FALLBACK_RATES = [3000.0, 1500.0, 100.0]  # L/h fallback rates for ODE stability


@dataclass
class DrainResult:
    """Result of drain_reactor()."""
    obs: Observation
    reward: object       # RewardInfo
    done: bool
    info: dict
    final_volume_L: float
    steps_taken: int


def drain_reactor(env: FermentationEnv) -> DrainResult:
    """Drain reactor to HEEL_VOLUME with adaptive discharge rates.

    Removes broth at up to min(5000, volume*0.25) L/h. If the ODE solver
    struggles at low volumes, falls back to progressively lower rates.
    Stops when volume reaches HEEL_VOLUME or all rates fail.

    This advances simulation time (~80-110 steps, ~16-22 hours depending
    on current volume).

    Args:
        env: FermentationEnv instance (must be reset and not done).

    Returns:
        DrainResult with final observation, volume, and step count.
    """
    prev_obs = env.get_observation()
    obs = prev_obs
    reward, done, info = None, False, {}
    steps_taken = 0

    while not env.done:
        cur_obs = env.get_observation()
        vol = cur_obs.volume
        if vol <= HEEL_VOLUME:
            break

        # Primary rate: 5000 L/h above 20kL, scales with volume below
        primary_rate = min(5000.0, vol * 0.25)
        stepped = False

        for rate in [primary_rate] + FALLBACK_RATES:
            action = Action(mode="setpoint", fremoved=-rate)
            try:
                obs, reward, done, info = env.step(action)
                steps_taken += 1
                stepped = True
                break
            except Exception:
                continue

        if not stepped:
            break  # all rates failed — stop draining

    return DrainResult(
        obs=obs,
        reward=reward,
        done=done,
        info=info,
        final_volume_L=float(env.get_observation().volume),
        steps_taken=steps_taken,
    )
