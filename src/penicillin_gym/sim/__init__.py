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
    SolverFailure,
)


def verify_jax_config() -> bool:
    """Deprecated. Reports whether float64 is in force.

    This used to be read as "is JAX set up correctly?", but float32 is the
    default and is correct for most use. Use
    :func:`penicillin_gym.precision.get_precision` instead.
    """
    import warnings

    warnings.warn(
        "verify_jax_config() is deprecated; it only reports whether float64 "
        "is enabled, which is not the default. Use "
        "penicillin_gym.get_precision() instead.",
        DeprecationWarning,
        stacklevel=2,
    )
    return bool(jax.config.jax_enable_x64)


__all__ = [
    "simulate_batch",
    "BatchResult",
    "SimulationConfig",
    "create_stepper",
    "step_simulation",
    "run_batch",
    "simulate_multiple_batches",
    "SolverFailure",
    "verify_jax_config",
]
