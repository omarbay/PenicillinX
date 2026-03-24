"""Analysis tools — batch comparison, phase detection, cost summary."""

from __future__ import annotations

from typing import List

from orchestrator.services import (
    classify_phase,
    cumulative_harvested_kg,
    in_reactor_kg,
    compute_costs,
)
from orchestrator.tools._server import mcp, sessions
from orchestrator.tools._helpers import get_env_or_raise, with_session


@mcp.tool()
def compare_batches(session_ids: List[str]) -> dict:
    """Side-by-side comparison of multiple batches.

    Shows key metrics for each batch so you can evaluate which strategy
    or configuration performed best.

    Args:
        session_ids: List of session IDs to compare.

    Returns:
        Per-batch metrics and best batch by total yield.
    """
    results = []
    for sid in session_ids:
        env = sessions.get(sid)
        obs = env.get_observation()
        df = env.get_history()

        reactor_kg = in_reactor_kg(obs)
        harvested_kg = cumulative_harvested_kg(df)
        yield_kg = reactor_kg + harvested_kg

        results.append({
            "session_id": sid,
            "time_hours": obs.time_hours,
            "done": obs.done,
            "penicillin_g_per_L": round(obs.penicillin, 3),
            "biomass_g_per_L": round(obs.biomass, 2),
            "volume_L": round(obs.volume, 0),
            "in_reactor_kg": round(reactor_kg, 1),
            "harvested_kg": round(harvested_kg, 1),
            "total_yield_kg": round(yield_kg, 1),
        })

    best = max(results, key=lambda r: r["total_yield_kg"]) if results else None

    return {
        "n_batches": len(results),
        "batches": results,
        "best": best["session_id"] if best else None,
    }


@mcp.tool()
@with_session
def get_phase(session_id: str) -> dict:
    """Detect the current fermentation phase.

    Classifies the batch into one of five phases based on growth rates
    and production patterns:

    - **Lag**: Biomass adapting, minimal growth (mu_x ~ 0, first ~10-20h)
    - **Growth**: Rapid biomass increase (mu_x high, mu_p low/rising)
    - **Transition**: Growth slowing while penicillin production rising
    - **Production**: Biomass plateaued, penicillin accumulating (mu_p > mu_x)
    - **Decline**: Growth rates falling, culture aging (mu_x and mu_p declining)

    Uses recent history (last 25 steps = 5 hours) to detect trends.

    Args:
        session_id: Session ID from start_batch.

    Returns:
        Phase name, confidence indicators, and reasoning.
    """
    env = get_env_or_raise(session_id)
    df = env.get_history()
    obs = env.get_observation()
    return classify_phase(df, obs).to_dict()


@mcp.tool()
@with_session
def cost_summary(session_id: str) -> dict:
    """Estimate batch economics: input costs vs. penicillin value.

    Uses simplified cost model:
    - Glucose (substrate): $0.30/L feed
    - PAA precursor: $2.00/L feed
    - Oil: $1.00/L feed
    - Water/utilities: $0.01/L feed
    - Energy (heating + cooling): $0.05/L flow
    - Penicillin value: $50/kg (bulk pharmaceutical intermediate)

    These are rough estimates for educational/comparison purposes.

    Args:
        session_id: Session ID from start_batch.

    Returns:
        Cost breakdown, revenue, and profit estimate.
    """
    env = get_env_or_raise(session_id)
    df = env.get_history()
    obs = env.get_observation()
    harvested_kg = cumulative_harvested_kg(df)
    return compute_costs(df, obs, harvested_kg).to_dict()
