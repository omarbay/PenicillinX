"""Fermentation analytics — phase classification, yield metrics, time utilities.

Pure functions with no MCP dependency. Takes FermentationEnv outputs
(DataFrames, Observations) and returns plain dataclasses/values.

Reuse targets:
    - MCP tools: get_phase, get_batch_summary, compare_batches, run_to_completion
    - RL env: PhaseOneHotWrapper, terminal reward, frame_skip conversion
    - Scripts/notebooks: direct import
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import pandas as pd

from orchestrator.schemas import Observation

# ---- Constants ----

STEP_HOURS = 0.2  # 12 minutes per simulation step


# ---- Time/step conversion ----

def hours_to_steps(hours: float) -> int:
    """Convert hours to simulation steps (rounded, minimum 1)."""
    return max(1, round(hours / STEP_HOURS))


def steps_to_hours(steps: int) -> float:
    """Convert simulation steps to hours."""
    return steps * STEP_HOURS


def resolve_step_count(n_steps: int = 0, hours: Optional[float] = None) -> int:
    """Resolve n_steps vs hours argument precedence.

    hours takes precedence if provided. Falls back to n_steps, then 1.
    """
    if hours is not None:
        return hours_to_steps(hours)
    return n_steps if n_steps > 0 else 1


# ---- Yield metrics ----

def cumulative_harvested_kg(df: pd.DataFrame) -> float:
    """Integrate |Fremoved| * penicillin_concentration * dt from history.

    Args:
        df: History DataFrame from FermentationEnv.get_history().
            Must contain 'Fremoved' and 'penicillin' columns.

    Returns:
        Cumulative penicillin harvested in kg.
    """
    if "Fremoved" not in df.columns or "penicillin" not in df.columns:
        return 0.0
    removed_L_per_step = df["Fremoved"].abs() * STEP_HOURS
    pen_g_per_L = df["penicillin"]
    harvested_g = (removed_L_per_step * pen_g_per_L).sum()
    return float(harvested_g) / 1000  # kg


def in_reactor_kg(obs: Observation) -> float:
    """Penicillin mass currently in the reactor [kg].

    Args:
        obs: Current observation.
    """
    return obs.penicillin * obs.volume / 1000


def total_yield_kg(df: pd.DataFrame, obs: Observation) -> float:
    """Total penicillin yield: in-reactor + harvested [kg].

    Args:
        df: History DataFrame from FermentationEnv.get_history().
        obs: Current observation.
    """
    return in_reactor_kg(obs) + cumulative_harvested_kg(df)


# ---- Phase classification ----

@dataclass
class PhaseResult:
    """Result of fermentation phase classification."""
    phase: str          # "lag" | "growth" | "transition" | "production" | "decline"
    reason: str
    indicators: dict = field(default_factory=dict)
    time_hours: float = 0.0

    def to_dict(self) -> dict:
        return {
            "phase": self.phase,
            "time_hours": self.time_hours,
            "reason": self.reason,
            "indicators": self.indicators,
        }


def classify_phase(df: pd.DataFrame, obs: Observation) -> PhaseResult:
    """Classify the current fermentation phase from history and observation.

    Uses recent history (last 25 steps = 5 hours) to detect growth rate
    trends and classify into one of five phases:

    - **lag**: Culture adapting, minimal growth
    - **growth**: Rapid biomass increase
    - **transition**: Growth slowing, penicillin production rising
    - **production**: Biomass plateaued, penicillin accumulating
    - **decline**: Growth rates falling, culture aging

    Args:
        df: History DataFrame from FermentationEnv.get_history().
        obs: Current observation.

    Returns:
        PhaseResult with phase name, reasoning, and indicator values.
    """
    n = len(df)
    t = obs.time_hours

    if n < 3:
        return PhaseResult(
            phase="lag",
            reason="Too early to classify (< 3 steps).",
            time_hours=t,
        )

    # Recent window (last 25 steps or all if fewer)
    window = min(25, n)
    recent = df.tail(window)

    mu_x_vals = recent["mu_x"].values if "mu_x" in recent.columns else []
    mu_p_vals = recent["mu_p"].values if "mu_p" in recent.columns else []
    biomass_vals = recent["biomass"].values if "biomass" in recent.columns else []
    pen_vals = recent["penicillin"].values if "penicillin" in recent.columns else []

    mu_x_now = obs.mu_x
    mu_p_now = obs.mu_p

    # Trends (delta over recent window)
    mu_x_trend = 0.0
    mu_p_trend = 0.0
    if len(mu_x_vals) >= 3:
        mu_x_trend = float(mu_x_vals[-1] - mu_x_vals[0])
    if len(mu_p_vals) >= 3:
        mu_p_trend = float(mu_p_vals[-1] - mu_p_vals[0])

    biomass_growing = False
    if len(biomass_vals) >= 3:
        biomass_growing = float(biomass_vals[-1]) > float(biomass_vals[0]) * 1.02

    pen_accumulating = False
    if len(pen_vals) >= 3:
        pen_accumulating = float(pen_vals[-1]) > float(pen_vals[0]) + 0.01

    # Classification logic
    if t < 5 or (mu_x_now < 0.001 and not biomass_growing):
        phase = "lag"
        reason = (f"Early batch (t={t:.1f}h), mu_x={mu_x_now:.4f} near zero. "
                  "Culture is adapting to the bioreactor environment.")
    elif biomass_growing and mu_x_now > 0.001:
        if pen_accumulating and mu_p_now > mu_x_now:
            phase = "transition"
            reason = (f"Growth slowing (mu_x={mu_x_now:.4f}) while penicillin "
                      f"production rising (mu_p={mu_p_now:.4f}). Transitioning "
                      f"from growth to production phase.")
        else:
            phase = "growth"
            reason = (f"Biomass actively growing (mu_x={mu_x_now:.4f}). "
                      f"Penicillin production {'starting' if pen_accumulating else 'minimal'}.")
    elif pen_accumulating and mu_p_now > 0.0001:
        if not biomass_growing and mu_x_now < 0.0005 and mu_p_trend < 0:
            phase = "decline"
            reason = (f"Biomass stagnant, mu_p declining (trend={mu_p_trend:.5f}). "
                      f"Culture aging — consider harvesting soon.")
        else:
            phase = "production"
            reason = (f"Penicillin accumulating (mu_p={mu_p_now:.4f}). "
                      f"Biomass {'stable' if not biomass_growing else 'still growing'}.")
    elif not biomass_growing and mu_x_now < 0.0005:
        phase = "decline"
        reason = (f"No biomass growth, mu_x={mu_x_now:.6f} near zero. "
                  f"Culture entering senescence.")
    else:
        phase = "growth"
        reason = f"mu_x={mu_x_now:.4f}, biomass growing={biomass_growing}."

    indicators = {
        "mu_x": round(mu_x_now, 6),
        "mu_p": round(mu_p_now, 6),
        "mu_x_trend_5h": round(mu_x_trend, 6),
        "mu_p_trend_5h": round(mu_p_trend, 6),
        "biomass_growing": biomass_growing,
        "penicillin_accumulating": pen_accumulating,
    }

    return PhaseResult(
        phase=phase,
        reason=reason,
        indicators=indicators,
        time_hours=t,
    )
