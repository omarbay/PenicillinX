"""Fermentation economics — cost model, revenue, and ROI calculation.

Pure functions with no MCP dependency. Takes history DataFrames and
Observations, returns structured cost breakdowns.

Reuse targets:
    - MCP tools: cost_summary
    - RL env: cost_penalty reward component, terminal bonus
    - Scripts/notebooks: direct import
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

import pandas as pd

from orchestrator.schemas import Observation
from orchestrator.services.analytics import STEP_HOURS
from orchestrator.services.base import BaseService, ServiceError


class EconomicsService(BaseService):
    """Economics service — cost model, revenue, and ROI calculation."""

    logger = logging.getLogger(__name__)

# ---- Cost constants (overridable for RL or custom scenarios) ----

COST_RATES = {
    "substrate_per_L": 0.30,
    "paa_per_L": 2.00,
    "oil_per_L": 1.00,
    "water_per_L": 0.01,
    "energy_per_L": 0.05,
    "penicillin_per_kg": 50.0,
}


@dataclass
class CostBreakdown:
    """Structured result from compute_costs()."""
    costs: dict
    volumes_consumed: dict
    revenue: dict
    total_cost: float
    profit: float
    roi_percent: float
    time_hours: float = 0.0

    def to_dict(self) -> dict:
        return {
            "time_hours": self.time_hours,
            "costs": self.costs,
            "volumes_consumed": self.volumes_consumed,
            "revenue": self.revenue,
            "profit": round(self.profit, 2),
            "roi_percent": round(self.roi_percent, 1),
        }


def compute_costs(
    df: pd.DataFrame,
    obs: Observation,
    harvested_kg: float,
    rates: Optional[dict] = None,
) -> CostBreakdown:
    """Compute full batch economics from history and current observation.

    Uses simplified cost model:
    - Glucose (substrate): $0.30/L feed
    - PAA precursor: $2.00/L feed
    - Oil: $1.00/L feed
    - Water/utilities: $0.01/L feed
    - Energy (heating + cooling): $0.05/L flow
    - Penicillin value: $50/kg (bulk pharmaceutical intermediate)

    Args:
        df: History DataFrame from FermentationEnv.get_history().
        obs: Current observation.
        harvested_kg: Cumulative penicillin harvested (from cumulative_harvested_kg).
        rates: Optional cost rate overrides. Defaults to COST_RATES.

    Returns:
        CostBreakdown with per-input costs, volumes, revenue, profit, and ROI.
    """
    r = {**COST_RATES, **(rates or {})}

    def _sum_col(col: str, default: float = 0.0) -> float:
        if col in df.columns:
            return float(df[col].sum()) * STEP_HOURS
        return default

    # Accumulate feed volumes (rate * time per step)
    substrate_L = _sum_col("Fs")
    oil_L = _sum_col("Foil")
    paa_L = _sum_col("Fpaa")
    water_L = _sum_col("Fw")
    cooling_L = _sum_col("Fc")
    heating_L = _sum_col("Fh")

    # Costs
    cost_substrate = substrate_L * r["substrate_per_L"]
    cost_paa = paa_L * r["paa_per_L"]
    cost_oil = oil_L * r["oil_per_L"]
    cost_water = water_L * r["water_per_L"]
    cost_energy = (cooling_L + heating_L) * r["energy_per_L"]
    total_cost = cost_substrate + cost_paa + cost_oil + cost_water + cost_energy

    # Revenue
    in_reactor_kg = obs.penicillin * obs.volume / 1000
    total_pen_kg = in_reactor_kg + harvested_kg
    revenue_val = total_pen_kg * r["penicillin_per_kg"]
    profit = revenue_val - total_cost

    return CostBreakdown(
        time_hours=obs.time_hours,
        costs={
            "substrate": round(cost_substrate, 2),
            "paa_precursor": round(cost_paa, 2),
            "oil": round(cost_oil, 2),
            "water": round(cost_water, 2),
            "energy": round(cost_energy, 2),
            "total": round(total_cost, 2),
        },
        volumes_consumed={
            "substrate_L": round(substrate_L, 0),
            "oil_L": round(oil_L, 0),
            "paa_L": round(paa_L, 0),
            "water_L": round(water_L, 0),
        },
        revenue={
            "in_reactor_kg": round(in_reactor_kg, 1),
            "harvested_kg": round(harvested_kg, 1),
            "total_penicillin_kg": round(total_pen_kg, 1),
            "penicillin_value": round(revenue_val, 2),
        },
        total_cost=total_cost,
        profit=profit,
        roi_percent=(profit / total_cost * 100) if total_cost > 0 else 0.0,
    )
