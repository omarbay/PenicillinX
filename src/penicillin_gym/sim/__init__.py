"""penicillin_gym.sim — Pure JAX bioreactor simulator.

Zero imports from env/ or mcp/. Standalone-usable for non-RL consumers.

Public surface: simulate_batch, BatchResult, SimulationConfig, create_stepper,
step_simulation (see sim.api for full list).
"""

from penicillin_gym.sim.api import (
    simulate_batch,
    BatchResult,
    SimulationConfig,
    create_stepper,
    step_simulation,
    run_batch,
    simulate_multiple_batches,
)

__all__ = [
    "simulate_batch",
    "BatchResult",
    "SimulationConfig",
    "create_stepper",
    "step_simulation",
    "run_batch",
    "simulate_multiple_batches",
]
