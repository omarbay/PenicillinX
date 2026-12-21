"""Full-batch experiment tools (JAX vmap, no agent intervention)."""

from __future__ import annotations

import statistics

from penicillin_gym.sim.api import simulate_multiple_batches
from penicillin_gym.mcp._server import mcp


@mcp.tool()
def run_experiment(
    n_batches: int = 10,
    batch_length: float = 230.0,
    base_seed: int = 42,
    faults: int = 0,
) -> dict:
    """Run N full batches on autopilot and return yield statistics.

    Uses JAX vmap for parallel execution -- much faster than running
    batches one at a time. Each batch gets the default SBC recipe with
    no agent intervention. Results show the distribution of outcomes
    across different random seeds.

    Use this to:
    - Establish a baseline: "What yield do I get without intervention?"
    - Compare fault scenarios: run_experiment(faults=0) vs run_experiment(faults=3)
    - Understand variability across seeds before deciding where to intervene

    Args:
        n_batches: Number of batches to simulate (1-100). Default 10.
        batch_length: Batch duration in hours. Default 230h.
        base_seed: Starting seed. Batch i gets seed base_seed + i.
        faults: Fault scenario applied to all batches (0-8).

    Returns:
        Summary statistics and per-batch yield breakdown.
    """
    n_batches = max(1, min(n_batches, 100))

    results = simulate_multiple_batches(
        n_batches=n_batches,
        base_seed=base_seed,
        batch_length=batch_length,
        faults=faults,
    )

    yields_kg = [r.stats.penicillin_yield_total / 1000 for r in results]
    final_P = [float(r.data.P.y[-1]) for r in results]
    final_X = [float(r.data.X.y[-1]) for r in results]
    final_V = [float(r.data.V.y[-1]) for r in results]

    mean_yield = statistics.mean(yields_kg)
    std_yield = statistics.stdev(yields_kg) if len(yields_kg) > 1 else 0.0

    per_batch = []
    for i, r in enumerate(results):
        per_batch.append({
            "batch": i + 1,
            "seed": base_seed + i,
            "yield_kg": round(yields_kg[i], 1),
            "final_P_g_per_L": round(final_P[i], 3),
            "final_X_g_per_L": round(final_X[i], 2),
            "final_V_L": round(final_V[i], 0),
        })

    return {
        "n_batches": n_batches,
        "faults": faults,
        "summary": {
            "mean_yield_kg": round(mean_yield, 1),
            "std_yield_kg": round(std_yield, 1),
            "min_yield_kg": round(min(yields_kg), 1),
            "max_yield_kg": round(max(yields_kg), 1),
            "mean_final_P_g_per_L": round(statistics.mean(final_P), 3),
            "mean_final_X_g_per_L": round(statistics.mean(final_X), 2),
        },
        "batches": per_batch,
    }
