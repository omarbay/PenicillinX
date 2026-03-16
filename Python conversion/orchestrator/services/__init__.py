"""Reusable fermentation services — no MCP dependency.

Import business logic from here for use in MCP tools, RL environments,
REST APIs, CLI scripts, or notebooks.
"""

from orchestrator.services.analytics import (
    classify_phase,
    PhaseResult,
    cumulative_harvested_kg,
    in_reactor_kg,
    total_yield_kg,
    hours_to_steps,
    steps_to_hours,
    resolve_step_count,
    STEP_HOURS,
)
from orchestrator.services.economics import (
    compute_costs,
    CostBreakdown,
    COST_RATES,
)
from orchestrator.services.harvest import (
    drain_reactor,
    DrainResult,
    HEEL_VOLUME,
)
from orchestrator.services.formatting import step_result

__all__ = [
    # analytics
    "classify_phase", "PhaseResult",
    "cumulative_harvested_kg", "in_reactor_kg", "total_yield_kg",
    "hours_to_steps", "steps_to_hours", "resolve_step_count",
    "STEP_HOURS",
    # economics
    "compute_costs", "CostBreakdown", "COST_RATES",
    # harvest
    "drain_reactor", "DrainResult", "HEEL_VOLUME",
    # formatting
    "step_result",
]
