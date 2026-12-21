"""Demo: Run a fermentation batch with a simple rule-based agent.

This shows how an external system (RL policy, LLM, or hand-coded rules)
can observe and control the bioreactor through FermentationEnv.

Usage:
    cd "Python conversion"
    python demos/run_batch.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from penicillin_gym.env import FermentationEnv, Action, penicillin_yield_reward


def simple_agent(obs):
    """A trivial rule-based agent that adjusts substrate feed.

    Strategy:
    - Keep substrate between 5-20 g/L (avoid starvation and catabolite repression)
    - Increase PAA feed if PAA drops below 2 g/L (penicillin precursor)
    - Otherwise, use recipe defaults
    """
    action = Action(mode="setpoint")

    # Substrate control
    if obs.substrate < 5.0:
        action.fs_feed_rate = 80.0   # boost feed
    elif obs.substrate > 20.0:
        action.fs_feed_rate = 10.0   # cut feed

    # PAA precursor management
    if obs.paa < 2000.0:  # PAA in mg/L
        action.fpaa_rate = 8.0

    return action


def main():
    # Create env with penicillin yield reward
    env = FermentationEnv(
        seed=42,
        batch_length=230.0,
        reward_fn=penicillin_yield_reward,
    )
    obs = env.reset()

    print("=" * 60)
    print("IndPenSim Fermentation Demo — Rule-Based Agent")
    print("=" * 60)
    print(f"Batch length: {env.config.batch_length}h | Seed: {env.config.seed}")
    print(f"Initial state: S={obs.substrate:.1f} g/L, X={obs.biomass:.3f} g/L, "
          f"T={obs.temperature:.1f}K, pH={obs.ph:.2f}")
    print("-" * 60)

    total_reward = 0.0
    step = 0

    while not env.done:
        # Agent decides action
        action = simple_agent(obs)

        # Advance 5 steps at a time (1 hour)
        action.n_steps = 5
        obs, reward, done, info = env.step(action)
        total_reward += reward.total
        step += 5

        # Print every 10 hours
        if step % 50 == 0:
            P_total_kg = obs.penicillin * obs.volume / 1000
            print(
                f"t={obs.time_hours:6.1f}h | "
                f"S={obs.substrate:5.1f} g/L | "
                f"P={obs.penicillin:5.3f} g/L | "
                f"X={obs.biomass:5.2f} g/L | "
                f"V={obs.volume:7.0f} L | "
                f"P_total={P_total_kg:5.1f} kg | "
                f"DO2={obs.dissolved_oxygen:4.1f} mg/L"
            )

    # Final results
    print("-" * 60)
    P_final_kg = obs.penicillin * obs.volume / 1000
    print(f"BATCH COMPLETE at t={obs.time_hours:.1f}h")
    print(f"  Final penicillin: {obs.penicillin:.3f} g/L ({P_final_kg:.1f} kg)")
    print(f"  Final biomass:    {obs.biomass:.2f} g/L")
    print(f"  Final volume:     {obs.volume:.0f} L")
    print(f"  Total reward:     {total_reward:.4f} (cumulative delta-P)")
    print("=" * 60)

    # Export trajectory
    df = env.get_history()
    csv_path = os.path.join(os.path.dirname(__file__), "batch_trajectory.csv")
    df.to_csv(csv_path, index=False)
    print(f"Trajectory saved to: {csv_path} ({len(df)} rows)")


if __name__ == "__main__":
    main()
