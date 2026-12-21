"""penicillin_gym — Differentiable JAX bioreactor simulator and RL gym
for industrial penicillin fermentation.

Quick start:
    from penicillin_gym import simulate_batch, FermentationEnv
    result = simulate_batch(batch_length=230.0, seed=42)
    env = FermentationEnv(seed=0)
"""

import jax  # noqa: F401

# Precision is float32 unless PENICILLINX_PRECISION says otherwise. This must
# run before anything below builds an array, so it stays at the top.
from penicillin_gym.precision import (
    get_precision,
    set_precision,
    _apply_env_default as _pgx_apply_env_default,
)

_pgx_apply_env_default()

from penicillin_gym.sim.api import simulate_batch, BatchResult, SimulationConfig
from penicillin_gym.env.gym import FermentationEnv
from penicillin_gym.env.schemas import Observation, Action, RewardInfo
from penicillin_gym.env.rewards import no_reward, penicillin_yield_reward

__version__ = "0.1.0"
__all__ = [
    "get_precision",
    "set_precision",
    "simulate_batch",
    "BatchResult",
    "SimulationConfig",
    "FermentationEnv",
    "Observation",
    "Action",
    "RewardInfo",
    "no_reward",
    "penicillin_yield_reward",
]
