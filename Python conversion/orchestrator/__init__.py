"""Orchestrator — agent interfaces for IndPenSim.

Provides gym-like environment, MCP tools, and session management
for LLM agents and RL policies to control fermentation simulations.
"""

from orchestrator.env import FermentationEnv
from orchestrator.schemas import Observation, Action, RewardInfo, ACTION_SPACE_INFO
from orchestrator.rewards import no_reward, penicillin_yield_reward

__all__ = [
    "FermentationEnv",
    "Observation",
    "Action",
    "RewardInfo",
    "ACTION_SPACE_INFO",
    "no_reward",
    "penicillin_yield_reward",
]
