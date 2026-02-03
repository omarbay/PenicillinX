"""IndPenSim - Industrial Penicillin Simulation in Python/JAX.

A faithful port of the MATLAB IndPenSim V2.01 bioreactor simulator.

Example:
    >>> from indpensim import simulate_batch
    >>> result = simulate_batch(batch_length=230.0, seed=42)
    >>> print(f"Final P: {result.data.P.y[-1]:.2f} g/L")
"""

# CRITICAL: Enable x64 precision BEFORE any JAX operations
# This must be done at module import time to ensure all JAX arrays use float64
import jax
jax.config.update("jax_enable_x64", True)

from indpensim.api import simulate_batch, BatchResult
from indpensim.core.types import (
    InitialConditions,
    ControlFlags,
    SimulationState,
    ControlInputs,
    BatchData,
)
from indpensim.core.parameters import ModelParameters, create_default_parameters

__version__ = "0.1.0"
__all__ = [
    # Main API
    "simulate_batch",
    "BatchResult",
    # Types
    "InitialConditions",
    "ControlFlags",
    "SimulationState",
    "ControlInputs",
    "BatchData",
    # Parameters
    "ModelParameters",
    "create_default_parameters",
    # Configuration
    "verify_jax_config",
]


def verify_jax_config() -> bool:
    """Verify JAX is configured correctly for IndPenSim.
    
    Returns:
        True if x64 precision is enabled, False otherwise.
    """
    return jax.config.jax_enable_x64
