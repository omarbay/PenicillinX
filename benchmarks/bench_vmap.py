"""Benchmark: vmap multi-batch vs sequential single-batch.

Measures wall-clock time for simulate_multiple_batches (vmap)
vs sequential indpensim() calls across batch counts.
Both paths use dopri5 solver (the default).

Generates a plot saved to benchmarks/vmap_benchmark.png

Usage:
    python benchmarks/bench_vmap.py
"""

import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import jax.random as jr
import matplotlib.pyplot as plt
import numpy as np
from penicillin_gym.sim.api import simulate_multiple_batches
from penicillin_gym.sim.simulation import indpensim
from penicillin_gym.sim.core.types import ControlFlags
from penicillin_gym.sim.core.parameters import (
    create_randomized_initial_conditions,
    create_parameters_with_variation,
)
from penicillin_gym.sim.disturbances.generator import generate_disturbances_simple


BATCH_LENGTH = 230.0
SAMPLING_TIME = 0.2
BASE_SEED = 42
BATCH_COUNTS = [1, 2, 4, 8, 16]


def bench_vmap(n_batches: int) -> float:
    t0 = time.perf_counter()
    results = simulate_multiple_batches(
        n_batches, base_seed=BASE_SEED, batch_length=BATCH_LENGTH,
        sampling_time=SAMPLING_TIME,
    )
    _ = float(results[0].data.P.y[-1])
    return time.perf_counter() - t0


def bench_sequential(n_batches: int) -> float:
    """Sequential indpensim() calls with dopri5 (same seed sequence as vmap)."""
    ctrl_flags = ControlFlags()
    t0 = time.perf_counter()
    for i in range(n_batches):
        key = jr.PRNGKey(BASE_SEED + i)
        key, subkey = jr.split(key)
        x0 = create_randomized_initial_conditions(subkey)
        key, subkey = jr.split(key)
        params, _, _, _ = create_parameters_with_variation(subkey, x0.mux, x0.mup)
        key, subkey = jr.split(key)
        dist = generate_disturbances_simple(subkey, BATCH_LENGTH, SAMPLING_TIME)
        result = indpensim(x0=x0, h=SAMPLING_TIME, T=BATCH_LENGTH,
                           params=params, ctrl_flags=ctrl_flags,
                           disturbances=dist)
        _ = float(result.P.y[-1])
    return time.perf_counter() - t0


def plot_results(batch_counts, seq_times, vmap_times, speedups, output_path):
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # --- Panel 1: Total wall-clock time ---
    ax = axes[0]
    ax.plot(batch_counts, seq_times, 'o-', color='#e74c3c', linewidth=2, markersize=8, label='Sequential')
    ax.plot(batch_counts, vmap_times, 's-', color='#2ecc71', linewidth=2, markersize=8, label='vmap')
    ax.set_xlabel('Number of batches (B)')
    ax.set_ylabel('Total time (s)')
    ax.set_title('Total Wall-Clock Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(batch_counts)

    # --- Panel 2: Per-batch time ---
    ax = axes[1]
    seq_per = [t / b for t, b in zip(seq_times, batch_counts)]
    vmap_per = [t / b for t, b in zip(vmap_times, batch_counts)]
    ax.plot(batch_counts, seq_per, 'o-', color='#e74c3c', linewidth=2, markersize=8, label='Sequential')
    ax.plot(batch_counts, vmap_per, 's-', color='#2ecc71', linewidth=2, markersize=8, label='vmap')
    ax.set_xlabel('Number of batches (B)')
    ax.set_ylabel('Time per batch (s)')
    ax.set_title('Per-Batch Amortized Time')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_xticks(batch_counts)

    # --- Panel 3: Speedup ---
    ax = axes[2]
    colors = ['#95a5a6' if s < 1 else '#2ecc71' for s in speedups]
    bars = ax.bar(range(len(batch_counts)), speedups, color=colors, edgecolor='#2c3e50', linewidth=0.5)
    ax.axhline(y=1.0, color='#e74c3c', linestyle='--', linewidth=1, alpha=0.7, label='Break-even')
    ax.set_xlabel('Number of batches (B)')
    ax.set_ylabel('Speedup (seq / vmap)')
    ax.set_title('vmap Speedup Factor')
    ax.set_xticks(range(len(batch_counts)))
    ax.set_xticklabels(batch_counts)
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')
    for bar, s in zip(bars, speedups):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.05,
                f'{s:.1f}x', ha='center', va='bottom', fontweight='bold', fontsize=10)

    fig.suptitle('IndPenSim vmap Benchmark (CPU, dopri5, 230h batch)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(output_path, dpi=150, bbox_inches='tight')
    print(f"\nPlot saved to {output_path}")


def main():
    print("=" * 70)
    print("IndPenSim vmap Benchmark - CPU")
    print(f"Batch: {BATCH_LENGTH}h, dt={SAMPLING_TIME}h, "
          f"steps={int(BATCH_LENGTH / SAMPLING_TIME)}, solver=dopri5")
    print("=" * 70)

    # Warmup both paths (JIT compile)
    print("\nWarmup (JIT compile)...")
    t0 = time.perf_counter()
    _ = simulate_multiple_batches(1, base_seed=0, batch_length=BATCH_LENGTH)
    print(f"  vmap path:       {time.perf_counter() - t0:.1f}s")

    ctrl = ControlFlags()
    key = jr.PRNGKey(0)
    key, sk = jr.split(key)
    x0 = create_randomized_initial_conditions(sk)
    key, sk = jr.split(key)
    p, _, _, _ = create_parameters_with_variation(sk, x0.mux, x0.mup)
    key, sk = jr.split(key)
    d = generate_disturbances_simple(sk, BATCH_LENGTH, SAMPLING_TIME)
    t0 = time.perf_counter()
    _ = indpensim(x0=x0, h=SAMPLING_TIME, T=BATCH_LENGTH, params=p,
                  ctrl_flags=ctrl, disturbances=d)
    print(f"  sequential path: {time.perf_counter() - t0:.1f}s")

    # Benchmark
    print(f"\n{'B':>4} | {'Sequential':>12} | {'vmap':>12} | {'Speedup':>8} | {'seq/batch':>10} | {'vmap/batch':>10}")
    print("-" * 70)

    seq_times = []
    vmap_times = []
    speedups = []

    for B in BATCH_COUNTS:
        t_seq = bench_sequential(B)
        t_vmap = bench_vmap(B)
        speedup = t_seq / t_vmap if t_vmap > 0 else float("inf")

        seq_times.append(t_seq)
        vmap_times.append(t_vmap)
        speedups.append(speedup)

        print(f"{B:>4} | {t_seq:>10.2f}s | {t_vmap:>10.2f}s | {speedup:>7.2f}x | {t_seq/B:>9.2f}s | {t_vmap/B:>9.2f}s")

    print("\nDone.")

    # Generate plot
    output_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "vmap_benchmark.png")
    plot_results(BATCH_COUNTS, seq_times, vmap_times, speedups, output_path)


if __name__ == "__main__":
    main()
