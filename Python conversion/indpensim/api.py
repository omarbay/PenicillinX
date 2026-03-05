"""Public API for IndPenSim simulation.

Provides a high-level interface for running batch simulations.
This is the main entry point for external users.
"""

from __future__ import annotations

import logging
import secrets
from dataclasses import dataclass
from typing import Literal, Optional, Dict, Any
import jax.numpy as jnp
import jax.random as jr
import pandas as pd

logger = logging.getLogger(__name__)

from indpensim.core.types import (
    InitialConditions,
    ControlFlags,
    BatchData,
    BatchStatistics,
)
from indpensim.core.parameters import (
    ModelParameters,
    create_default_parameters,
    create_randomized_initial_conditions,
    create_parameters_with_variation,
)
from indpensim.disturbances.generator import (
    generate_disturbances_simple,
    create_zero_disturbances,
)
from indpensim.simulation import indpensim, compute_batch_statistics


@dataclass
class SimulationConfig:
    """Configuration for a batch simulation.

    Attributes:
        batch_number: Batch identifier (>= 1).
        batch_length: Total simulation time [h] (> 0).
        sampling_time: Sample interval [h] (> 0, < batch_length).
        seed: Random seed for reproducibility (>= 0, or None for random).
        control_strategy: "recipe" for Sequential Batch Control or "operator" for PRBS.
        faults: Fault scenario index. 0=none, 1=aeration, 2=pressure, 3=substrate,
            4=base, 5=coolant, 6=all-above, 7=T-sensor-error, 8=pH-sensor-error.
        disturbances_enabled: Whether to add low-pass filtered process noise.
        raman_enabled: Whether to compute synthetic Raman spectra each step.
        inhib_mode: Inhibition mode. 0=none, 1=DO2/T/pH only, 2=full inhibition.
        T_setpoint: Temperature setpoint [K].
        pH_setpoint: pH setpoint.
    """

    batch_number: int = 1
    batch_length: float = 230.0
    sampling_time: float = 0.2
    seed: Optional[int] = None
    control_strategy: Literal["recipe", "operator"] = "recipe"
    faults: Literal[0, 1, 2, 3, 4, 5, 6, 7, 8] = 0
    disturbances_enabled: bool = True
    raman_enabled: bool = False
    inhib_mode: Literal[0, 1, 2] = 2
    T_setpoint: float = 298.0
    pH_setpoint: float = 6.5


@dataclass
class BatchResult:
    """Complete result from a batch simulation.
    
    Attributes:
        data: All time series data (BatchData)
        stats: Yield statistics (BatchStatistics)
        config: Configuration used for simulation
        initial_conditions: Initial conditions used
        parameters: Model parameters used
    """
    
    data: BatchData
    stats: BatchStatistics
    config: SimulationConfig
    initial_conditions: InitialConditions
    parameters: ModelParameters
    
    def to_dataframe(self) -> pd.DataFrame:
        """Export primary variables to pandas DataFrame.
        
        Returns:
            DataFrame with time and key variables as columns.
        """
        return pd.DataFrame({
            "time": self.data.S.t,
            "S": self.data.S.y,
            "P": self.data.P.y,
            "X": self.data.X.y,
            "V": self.data.V.y,
            "DO2": self.data.DO2.y,
            "pH": self.data.pH.y,
            "T": self.data.T.y,
            "a0": self.data.a0.y,
            "a1": self.data.a1.y,
            "a3": self.data.a3.y,
            "a4": self.data.a4.y,
            "Fs": self.data.Fs.y,
            "Fg": self.data.Fg.y,
            "Viscosity": self.data.Viscosity.y,
            "PAA": self.data.PAA.y,
            "NH3": self.data.NH3.y,
            "CO2outgas": self.data.CO2outgas.y,
            "OUR": self.data.OUR.y,
            "CER": self.data.CER.y,
        })
    
    def to_dict(self) -> Dict[str, Any]:
        """Export to dictionary for JSON serialization.
        
        Returns:
            Dict with all simulation results.
        """
        df = self.to_dataframe()
        return {
            "config": {
                "batch_number": self.config.batch_number,
                "batch_length": self.config.batch_length,
                "sampling_time": self.config.sampling_time,
                "seed": self.config.seed,
            },
            "stats": {
                "penicillin_harvested_during_batch": self.stats.penicillin_harvested_during_batch,
                "penicillin_harvested_end_of_batch": self.stats.penicillin_harvested_end_of_batch,
                "penicillin_yield_total": self.stats.penicillin_yield_total,
                "batch_length": self.stats.batch_length,
            },
            "data": df.to_dict(orient="list"),
        }
    
    def print_summary(self) -> None:
        """Print a summary of batch results."""
        print(f"=== Batch {self.config.batch_number} Summary ===")
        print(f"Batch length: {self.stats.batch_length:.1f} h")
        print(f"Final penicillin: {float(self.data.P.y[-1]):.2f} g/L")
        print(f"Final biomass: {float(self.data.X.y[-1]):.2f} g/L")
        print(f"Final volume: {float(self.data.V.y[-1]):.0f} L")
        print(f"Penicillin harvested during batch: {self.stats.penicillin_harvested_during_batch/1000:.1f} kg")
        print(f"Penicillin at end: {self.stats.penicillin_harvested_end_of_batch/1000:.1f} kg")
        print(f"Total penicillin yield: {self.stats.penicillin_yield_total/1000:.1f} kg")


def simulate_batch(
    batch_number: int = 1,
    batch_length: float = 230.0,
    sampling_time: float = 0.2,
    seed: Optional[int] = None,
    control_strategy: str = "recipe",
    faults: int = 0,
    disturbances_enabled: bool = True,
    raman_enabled: bool = False,
    custom_initial_conditions: Optional[InitialConditions] = None,
    custom_parameters: Optional[ModelParameters] = None,
    T_setpoint: float = 298.0,
    pH_setpoint: float = 6.5,
    inhib_mode: int = 2,
) -> BatchResult:
    """Run a complete batch simulation.
    
    This is the main entry point for the simulator.
    
    Args:
        batch_number: Batch identifier (default: 1)
        batch_length: Total simulation time in hours (default: 230)
        sampling_time: Sample interval in hours (default: 0.2 = 12 min)
        seed: Random seed for reproducibility (default: None = random)
        control_strategy: "recipe" for SBC or "operator" (default: "recipe")
        faults: Fault type 0-8 (default: 0 = no faults)
        disturbances_enabled: Include process disturbances (default: True)
        raman_enabled: Simulate Raman spectra (default: False)
        custom_initial_conditions: Override default initial conditions
        custom_parameters: Override default parameters
        T_setpoint: Temperature setpoint in Kelvin (default: 298)
        pH_setpoint: pH setpoint (default: 6.5)
        
    Returns:
        BatchResult containing all simulation data and statistics.
        
    Example:
        >>> result = simulate_batch(batch_length=100, seed=42)
        >>> print(f"Final P: {result.data.P.y[-1]:.2f} g/L")
        Final P: 1.23 g/L
    """
    # Set up random key
    if seed is None:
        seed = secrets.randbelow(1_000_000)
    key = jr.PRNGKey(seed)
    
    # Create configuration
    config = SimulationConfig(
        batch_number=batch_number,
        batch_length=batch_length,
        sampling_time=sampling_time,
        seed=int(seed),
        control_strategy=control_strategy,
        faults=faults,
        disturbances_enabled=disturbances_enabled,
        raman_enabled=raman_enabled,
        T_setpoint=T_setpoint,
        pH_setpoint=pH_setpoint,
        inhib_mode=inhib_mode,
    )
    
    # Create initial conditions
    if custom_initial_conditions is not None:
        x0 = custom_initial_conditions
    else:
        key, subkey = jr.split(key)
        x0 = create_randomized_initial_conditions(subkey)
    
    # Create parameters
    if custom_parameters is not None:
        params = custom_parameters
    else:
        key, subkey = jr.split(key)
        params, alpha_kla, N_conc_paa, PAA_c = create_parameters_with_variation(
            subkey, x0.mux, x0.mup
        )
    
    # Create control flags
    ctrl_flags = ControlFlags(
        SBC=0 if control_strategy == "recipe" else 1,
        PRBS=1 if control_strategy == "operator" else 0,
        Fixed_Batch_length=0,
        IC=0,
        Inhib=config.inhib_mode,
        Dis=1 if disturbances_enabled else 0,
        Faults=faults,
        Vis=0,
        Raman_spec=1 if raman_enabled else 0,
        T_sp=T_setpoint,
        pH_sp=pH_setpoint,
        Off_line_m=12,
        Off_line_delay=4,
        Batch_Num=batch_number,
    )
    
    # Generate disturbances
    if disturbances_enabled:
        key, subkey = jr.split(key)
        disturbances = generate_disturbances_simple(subkey, batch_length, sampling_time)
    else:
        disturbances = create_zero_disturbances(batch_length, sampling_time)
    
    # Run simulation
    logger.info("Running IndPenSim batch %d...", batch_number)
    batch_data = indpensim(
        x0=x0,
        h=sampling_time,
        T=batch_length,
        params=params,
        ctrl_flags=ctrl_flags,
        disturbances=disturbances,
        solver="rk4",
    )
    
    # Compute statistics
    stats = compute_batch_statistics(batch_data, sampling_time)
    
    # Log results
    logger.info("Penicillin harvested during batch: %.1f kg", stats.penicillin_harvested_during_batch / 1000)
    logger.info("Final penicillin yield at harvest: %.1f kg", stats.penicillin_harvested_end_of_batch / 1000)
    logger.info("Total penicillin: %.1f kg", stats.penicillin_yield_total / 1000)
    
    return BatchResult(
        data=batch_data,
        stats=stats,
        config=config,
        initial_conditions=x0,
        parameters=params,
    )


def simulate_multiple_batches(
    n_batches: int,
    base_seed: int = 42,
    **kwargs,
) -> list[BatchResult]:
    """Run multiple batch simulations.
    
    Each batch gets a unique seed based on base_seed + batch_number.
    
    Args:
        n_batches: Number of batches to simulate
        base_seed: Starting seed (default: 42)
        **kwargs: Additional arguments passed to simulate_batch
        
    Returns:
        List of BatchResult objects.
    """
    results = []
    for i in range(n_batches):
        result = simulate_batch(
            batch_number=i + 1,
            seed=base_seed + i,
            **kwargs,
        )
        results.append(result)
    
    return results
