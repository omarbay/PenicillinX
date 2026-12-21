"""penicillin_gym.sim — Pure JAX bioreactor simulator.

Zero imports from env/ or mcp/. Standalone-usable for non-RL consumers.

Public surface: simulate_batch, BatchResult, SimulationConfig, create_stepper,
step_simulation (see sim.api for full list).
"""

import jax

from penicillin_gym.sim.api import (
    simulate_batch,
    BatchResult,
    SimulationConfig,
    create_stepper,
    step_simulation,
    run_batch,
    simulate_multiple_batches,
)


def verify_jax_config() -> bool:
    """Verify JAX is configured correctly for penicillin_gym.

    Returns:
        True if x64 precision is enabled, False otherwise.
    """
    return jax.config.jax_enable_x64


__all__ = [
    "simulate_batch",
    "BatchResult",
    "SimulationConfig",
    "create_stepper",
    "step_simulation",
    "run_batch",
    "simulate_multiple_batches",
    "verify_jax_config",
]
