"""Demo: Simulate an LLM agent using MCP tools to control fermentation.

This shows the exact sequence of tool calls an LLM agent (like Claude)
would make through the MCP server. Each function call here maps 1:1
to an MCP tool that the agent would invoke.

Usage:
    cd "Python conversion"
    python demos/mcp_agent_demo.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orchestrator.mcp_tools import (
    start_batch,
    observe_batch,
    adjust_feeds,
    adjust_environment,
    advance_time,
    harvest,
    get_batch_summary,
    run_to_completion,
)


def agent_reasoning(observation: dict) -> str:
    """Simulates LLM reasoning about the bioreactor state."""
    obs = observation
    t = obs["time_hours"]
    S = obs["substrate"]
    P = obs["penicillin"]
    DO2 = obs["dissolved_oxygen"]

    if t < 5:
        return "Early lag phase — let the culture adapt, no changes needed."
    elif t < 30 and S < 2.0:
        return f"Growth phase, substrate low ({S:.1f} g/L) — increase feed to avoid starvation."
    elif DO2 < 1.0:
        return f"DO2 critically low ({DO2:.1f} mg/L) — increase aeration."
    elif t > 180:
        return f"Late batch (t={t:.0f}h) — consider running to completion."
    else:
        return f"Stable production phase — advance time. P={P:.2f} g/L"


def main():
    print("=" * 65)
    print("MCP Agent Demo — LLM-style fermentation control")
    print("=" * 65)

    # === Tool call 1: start_batch ===
    print("\n[Agent] Starting a new fermentation batch...")
    result = start_batch(seed=42, batch_length=230.0)
    sid = result["session_id"]
    print(f"  Session: {sid[:16]}...")
    print(f"  Total steps: {result['info']['total_steps']}")

    # === Agent observes and reasons ===
    obs = result["observation"]
    print(f"\n[Agent] {agent_reasoning(obs)}")

    # === Tool call 2: advance_time (skip lag phase) ===
    print("\n[Agent] Skipping through lag phase (25 steps = 5 hours)...")
    result = advance_time(sid, n_steps=25)
    obs = result["observation"]
    print(f"  t={obs['time_hours']:.1f}h | S={obs['substrate']:.2f} g/L | X={obs['biomass']:.2f} g/L")

    # === Agent observes, sees low substrate ===
    print(f"\n[Agent] {agent_reasoning(obs)}")

    # === Tool call 3: adjust_feeds ===
    print("\n[Agent] Boosting substrate feed to 80 L/h...")
    result = adjust_feeds(sid, substrate_rate=80.0)
    obs = result["observation"]
    print(f"  t={obs['time_hours']:.1f}h | S={obs['substrate']:.2f} g/L")

    # === Tool call 4: advance_time (growth phase) ===
    print("\n[Agent] Advancing through growth phase (150 steps = 30 hours)...")
    result = advance_time(sid, n_steps=150)
    obs = result["observation"]
    print(f"  t={obs['time_hours']:.1f}h | S={obs['substrate']:.2f} g/L | P={obs['penicillin']:.3f} g/L")

    # === Tool call 5: get_batch_summary ===
    print("\n[Agent] Checking production metrics...")
    summary = get_batch_summary(sid)
    print(f"  Penicillin: {summary['penicillin_g_per_L']:.3f} g/L "
          f"({summary['penicillin_total_kg']:.1f} kg total)")
    print(f"  Biomass: {summary['biomass_g_per_L']:.2f} g/L")
    print(f"  DO2: {summary['dissolved_oxygen_mg_per_L']:.1f} mg/L")

    # === Agent reasons about mid-batch ===
    print(f"\n[Agent] {agent_reasoning(obs)}")

    # === Tool call 6: advance_time (production phase) ===
    print("\n[Agent] Advancing through production phase (500 steps = 100h)...")
    result = advance_time(sid, n_steps=500)
    obs = result["observation"]
    print(f"  t={obs['time_hours']:.1f}h | P={obs['penicillin']:.3f} g/L")

    # === Tool call 7: observe_batch ===
    print("\n[Agent] Checking current state with recipe defaults...")
    result = observe_batch(sid)
    obs = result["observation"]
    recipe = result["recipe_defaults"]
    print(f"  Recipe Fs={recipe['Fs']:.1f} L/h, Fg={recipe['Fg']:.1f} m³/min")

    # === Agent decides to finish ===
    print(f"\n[Agent] {agent_reasoning(obs)}")

    # === Tool call 8: run_to_completion ===
    print("\n[Agent] Running batch to completion with default recipe...")
    result = run_to_completion(sid)
    stats = result["stats"]
    final = result["final_state"]
    print(f"\n{'=' * 65}")
    print(f"BATCH COMPLETE")
    print(f"  Duration: {stats['batch_length_hours']:.0f}h")
    print(f"  Final P: {final['penicillin_g_per_L']:.3f} g/L")
    print(f"  Final X: {final['biomass_g_per_L']:.2f} g/L")
    print(f"  Final V: {final['volume_L']:.0f} L")
    print(f"  Total yield: {stats['total_penicillin_yield_kg']:.1f} kg penicillin")
    print(f"{'=' * 65}")


if __name__ == "__main__":
    main()
