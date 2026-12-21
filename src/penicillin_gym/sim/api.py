"""Public API for IndPenSim simulation.

Provides a high-level interface for running batch simulations.
This is the main entry point for external users.

Includes:
- simulate_batch() / simulate_multiple_batches() — full-batch execution
- StepperState / create_stepper() / step_simulation() — step-by-step control
"""

from __future__ import annotations

import logging
import math
import secrets
from dataclasses import dataclass, field, replace
from typing import Literal, Optional, Dict, Any, List
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
import pandas as pd

logger = logging.getLogger(__name__)

from penicillin_gym.sim.core.types import (
    InitialConditions,
    ControlFlags,
    SimulationState,
    ControlInputs,
    BatchData,
    BatchStatistics,
)
from penicillin_gym.sim.core.parameters import (
    ModelParameters,
    create_default_parameters,
    create_randomized_initial_conditions,
    create_parameters_with_variation,
)
from penicillin_gym.sim.disturbances.generator import (
    DisturbanceArrays,
    generate_disturbances_simple,
    create_zero_disturbances,
)
from penicillin_gym.sim.core.solver import solve_step
from penicillin_gym.sim.step import DEFAULT_PH_PID_MODE, PH_PID_MODES
from penicillin_gym.sim.core.chemistry import pH_H_to_pH
from penicillin_gym.sim.control.pid import pid_controller
from penicillin_gym.sim.control.sbc import get_sbc_inputs
from penicillin_gym.sim.control.faults import (
    FaultApplicationResult,
    apply_faults,
    get_ph_sensor_error,
    get_temperature_sensor_error,
    apply_custom_faults,
    apply_all_faults,
    CustomFault,
    inject_custom_fault,
    clear_custom_fault,
    get_fault_info,
)
from penicillin_gym.sim.constants import (
    ODE_SUBSTEPS,
    PH_DEADBAND,
    PH_BASE_U_MAX, PH_BASE_KP, PH_BASE_TI, PH_BASE_TD,
    PH_ACID_U_MAX, PH_ACID_KP, PH_ACID_TI, PH_ACID_TD,
    TEMP_DEADBAND, TEMP_U_MAX,
    TEMP_COOL_KP, TEMP_COOL_TI, TEMP_COOL_TD,
    TEMP_HEAT_KP, TEMP_HEAT_TI, TEMP_HEAT_TD,
    FLOW_MIN, O2_INLET_FRACTION,
    MUX_HISTORY_LENGTH,
    MUX_REDUCTION_STEP_THRESHOLD,
    MUX_DECLINING_COUNT_THRESHOLD,
    OFFLINE_SAMPLE_INTERVAL,
    OFFLINE_SAMPLE_DELAY,
    ODE_RTOL,
    ODE_ATOL,
)
import numpy as np
from penicillin_gym.sim.simulation import (
    indpensim,
    compute_batch_statistics,
    prepare_scan_inputs,
    run_scan,
    run_scan_batched,
    assemble_batch_data,
)
from penicillin_gym.sim.sensors.pls import pls_step_filtered
from penicillin_gym.sim.control.paa_pi import compute_fpaa, resolve_paa_config


def _apply_mux_decline_protection(
    *,
    muX_hist: np.ndarray,
    mux_max_default: float,
    k: int,
    inhib_flag: int,
) -> float:
    """Compute mux_max for the next ODE step, applying MATLAB's mu_X decline kick.

    Mirrors IndPenSim_V2.01/indpensim.m lines 182-201 (commit 4aea468)::

        if Ctrl_flags.Inhib ==1 || Ctrl_flags.Inhib ==2
            if k > 65
                a1 = diff(X.mu_X_calc.y((k-65:k-1),1));
                a2 = a1<0;
                if sum(a2) >= 63
                    p(2) = X.mu_X_calc.y(k-1).*5;
                end
            end
        end

    `p(2)` is `mux_max` (Parameter_list.m:5). `X.mu_X_calc.y(k-1)` is the
    most-recent past value, i.e. ``muX_hist[-1]`` once the buffer is in
    temporal order with the newest sample at the end.

    The misleading naming (``MUX_REDUCTION_*``, comments saying "reduce")
    is inherited verbatim from the MATLAB upstream — the operation is a
    5x kick, not a reduction. See docs comment in :file:`constants.py`.

    Args:
        muX_hist: 1-D array of past mu_X values in temporal order
            (oldest at index 0, newest at index -1).
        mux_max_default: ``params.mux_max`` to return when no kick fires.
        k: Current step index (1-indexed).
        inhib_flag: ``ctrl_flags.Inhib`` (0=off, 1=DO2/T/pH, 2=full).

    Returns:
        ``mux_max`` to use for this step's ODE integration.
    """
    if inhib_flag not in (1, 2):
        return mux_max_default
    if k <= MUX_REDUCTION_STEP_THRESHOLD:
        return mux_max_default
    diffs = np.diff(muX_hist)
    n_declining = int(np.sum(diffs < 0))
    if n_declining < MUX_DECLINING_COUNT_THRESHOLD:
        return mux_max_default
    return float(muX_hist[-1]) * 5.0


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
    ode_rtol: float = ODE_RTOL
    ode_atol: float = ODE_ATOL
    solver: str = "dopri5"  # ODE solver (see core.solver.solve_step)
    # "matlab" reproduces fctrl_indpensim.m:45, which omits the setpoint
    # from the pH PID previous-error term; "corrected" uses pH_sp - pH(k-2).
    ph_pid_mode: str = DEFAULT_PH_PID_MODE


# Maps control_strategy name → (SBC flag, PRBS flag)
_CONTROL_STRATEGIES: dict[str, tuple[int, int]] = {
    "recipe":   (0, 0),  # Sequential Batch Control (recipe-driven autopilot)
    "operator": (1, 1),  # Operator mode with PRBS perturbations
}


def _resolve_control_strategy(name: str) -> tuple[int, int]:
    """Return (SBC, PRBS) flags for the named control strategy."""
    try:
        return _CONTROL_STRATEGIES[name]
    except KeyError:
        raise ValueError(
            f"Unsupported control_strategy '{name}'. "
            f"Expected one of {list(_CONTROL_STRATEGIES)}."
        )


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


# Operational calendar: standard 336 days/year (accounts for planned maintenance)
# Matches MATLAB Generate_Production_Batch_data_V5.m assumption.
_OPERATIONAL_DAYS_PER_YEAR: float = 336.0


@dataclass
class CampaignSummary:
    """Campaign-level summary across all batches.

    Mirrors the MATLAB ``Summmary_of_campaign`` matrix from
    ``Generate_Production_Batch_data_V5.m``.

    Attributes:
        batches: Individual BatchResult for every completed batch.
        penicillin_harvested_during: Penicillin harvested mid-batch [g] per batch.
        penicillin_harvested_end: Penicillin remaining at end of batch [g] per batch.
        penicillin_yield_total: Total penicillin yield [g] per batch.
        batch_time_days: Batch length in days per batch.
        n_batches_completed: Total number of batches run.
        campaign_duration_hours: Total clock time including turnaround [h].
    """

    batches: list[BatchResult]
    penicillin_harvested_during: list[float]
    penicillin_harvested_end: list[float]
    penicillin_yield_total: list[float]
    batch_time_days: list[float]
    n_batches_completed: int
    campaign_duration_hours: float

    def to_dataframe(self) -> pd.DataFrame:
        """Return the campaign summary matrix as a pandas DataFrame."""
        return pd.DataFrame({
            "batch": range(1, self.n_batches_completed + 1),
            "penicillin_harvested_during_g": self.penicillin_harvested_during,
            "penicillin_harvested_end_g": self.penicillin_harvested_end,
            "penicillin_yield_total_g": self.penicillin_yield_total,
            "batch_time_days": self.batch_time_days,
        })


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
    ode_rtol: float = ODE_RTOL,
    ode_atol: float = ODE_ATOL,
    solver: str = "dopri5",
    ph_pid_mode: str = DEFAULT_PH_PID_MODE,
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
        ode_rtol=ode_rtol,
        ode_atol=ode_atol,
        solver=solver,
        ph_pid_mode=ph_pid_mode,
    )

    sbc_flag, prbs_flag = _resolve_control_strategy(control_strategy)
    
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
        SBC=sbc_flag,
        PRBS=prbs_flag,
        Fixed_Batch_length=0,
        IC=0,
        Inhib=config.inhib_mode,
        Dis=1 if disturbances_enabled else 0,
        Faults=faults,
        Vis=0,
        Raman_spec=1 if raman_enabled else 0,
        T_sp=T_setpoint,
        pH_sp=pH_setpoint,
        Off_line_m=OFFLINE_SAMPLE_INTERVAL,
        Off_line_delay=OFFLINE_SAMPLE_DELAY,
        Batch_Num=batch_number,
    )
    
    # Generate disturbances
    if disturbances_enabled:
        key, subkey = jr.split(key)
        disturbances = generate_disturbances_simple(subkey, batch_length, sampling_time)
    else:
        disturbances = create_zero_disturbances(batch_length, sampling_time)
    
    # Derive a dedicated raman key (namespaced from the master seed).
    # fold_in is used (not split) so this does not perturb the existing
    # x0/params/disturbances PRNG streams — turning Raman on/off leaves
    # every non-Raman channel byte-identical (see tests/test_raman_integration).
    master_key = jr.PRNGKey(int(seed))
    raman_key  = jr.fold_in(master_key, 0x52414D41)  # 'RAMA'

    # Run simulation
    logger.info("Running IndPenSim batch %d...", batch_number)
    batch_data = indpensim(
        x0=x0,
        h=sampling_time,
        T=batch_length,
        params=params,
        ctrl_flags=ctrl_flags,
        disturbances=disturbances,
        solver=config.solver,
        ph_pid_mode=config.ph_pid_mode,
        raman_key=raman_key,
        raman_enabled=bool(raman_enabled),
        ode_rtol=config.ode_rtol,
        ode_atol=config.ode_atol,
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


def run_batch(config: SimulationConfig) -> BatchResult:
    """Run a single batch from a SimulationConfig object.

    Convenience wrapper around simulate_batch() that takes a pre-built config.
    This is the primary entry point used by the Raman/PLS integration tests
    and by external agents that build configs programmatically.
    """
    return simulate_batch(
        batch_number=config.batch_number,
        batch_length=config.batch_length,
        sampling_time=config.sampling_time,
        seed=config.seed,
        control_strategy=config.control_strategy,
        faults=config.faults,
        disturbances_enabled=config.disturbances_enabled,
        raman_enabled=config.raman_enabled,
        T_setpoint=config.T_setpoint,
        pH_setpoint=config.pH_setpoint,
        inhib_mode=config.inhib_mode,
    )


def simulate_multiple_batches(
    n_batches: int,
    base_seed: int = 42,
    batch_length: float = 230.0,
    sampling_time: float = 0.2,
    control_strategy: str = "recipe",
    faults: int = 0,
    disturbances_enabled: bool = True,
    T_setpoint: float = 298.0,
    pH_setpoint: float = 6.5,
    inhib_mode: int = 2,
    solver: str = "dopri5",
    ode_rtol: float = ODE_RTOL,
    ode_atol: float = ODE_ATOL,
) -> list[BatchResult]:
    """Run multiple batch simulations in parallel using jax.vmap.

    All batches share the same configuration (batch_length, faults, etc.)
    but get unique seeds, initial conditions, parameters, and disturbances.

    Args:
        n_batches: Number of batches to simulate.
        base_seed: Starting seed (default: 42). Batch i gets seed base_seed + i.
        batch_length: Total simulation time in hours (default: 230).
        sampling_time: Sample interval in hours (default: 0.2).
        control_strategy: "recipe" for SBC or "operator" (default: "recipe").
        faults: Fault type 0-8 (default: 0).
        disturbances_enabled: Include process disturbances (default: True).
        T_setpoint: Temperature setpoint [K] (default: 298).
        pH_setpoint: pH setpoint (default: 6.5).
        inhib_mode: Inhibition mode 0-2 (default: 2).
        solver: ODE solver type (default: "dopri5").

    Returns:
        List of BatchResult objects (one per batch).
    """
    import time

    # Shared control flags (same for all batches)
    sbc_flag, prbs_flag = _resolve_control_strategy(control_strategy)

    ctrl_flags = ControlFlags(
        SBC=sbc_flag,
        PRBS=prbs_flag,
        Fixed_Batch_length=0,
        IC=0,
        Inhib=inhib_mode,
        Dis=1 if disturbances_enabled else 0,
        Faults=faults,
        Vis=0,
        Raman_spec=0,
        T_sp=T_setpoint,
        pH_sp=pH_setpoint,
        Off_line_m=OFFLINE_SAMPLE_INTERVAL,
        Off_line_delay=OFFLINE_SAMPLE_DELAY,
        Batch_Num=1,  # placeholder, overridden per result
    )

    # ---- Pre-generate per-batch inputs ----
    carries = []
    xs_list = []
    params_list = []
    x0_list = []
    configs = []

    N = int(batch_length / sampling_time)

    for i in range(n_batches):
        seed = base_seed + i
        key = jr.PRNGKey(seed)

        key, subkey = jr.split(key)
        x0 = create_randomized_initial_conditions(subkey)

        key, subkey = jr.split(key)
        params, _, _, _ = create_parameters_with_variation(subkey, x0.mux, x0.mup)

        if disturbances_enabled:
            key, subkey = jr.split(key)
            dist = generate_disturbances_simple(subkey, batch_length, sampling_time)
        else:
            dist = create_zero_disturbances(batch_length, sampling_time)

        carry, xs, t_ends, _, h_ode = prepare_scan_inputs(
            x0, sampling_time, batch_length, params, ctrl_flags, dist,
        )

        carries.append(carry)
        xs_list.append(xs)
        params_list.append(params)
        x0_list.append(x0)
        configs.append(SimulationConfig(
            batch_number=i + 1,
            batch_length=batch_length,
            sampling_time=sampling_time,
            seed=seed,
            control_strategy=control_strategy,
            faults=faults,
            disturbances_enabled=disturbances_enabled,
            T_setpoint=T_setpoint,
            pH_setpoint=pH_setpoint,
            inhib_mode=inhib_mode,
            ode_rtol=ode_rtol,
            ode_atol=ode_atol,
        ))

    # ---- Stack along batch dimension (axis 0) ----
    # carry is a tuple of arrays — stack each element
    carry_batched = tuple(
        jnp.stack([c[j] for c in carries]) for j in range(len(carries[0]))
    )

    # xs is a dict of arrays — stack each key
    xs_batched = {
        k: jnp.stack([xs_list[i][k] for i in range(n_batches)])
        for k in xs_list[0].keys()
    }

    # params is an equinox module — use jax.tree.map to stack
    params_batched = jax.tree.map(
        lambda *vals: jnp.stack(vals), *params_list
    )

    # ---- Run vmapped scan ----
    logger.info("Running %d batches with vmap...", n_batches)
    t0 = time.perf_counter()
    _, outputs_batched = run_scan_batched(
        carry_batched, xs_batched, params_batched,
        jnp.array(sampling_time), jnp.array(h_ode),
        jnp.array(pH_setpoint), jnp.array(T_setpoint),
        jnp.array(batch_length),
        inhib_flag=ctrl_flags.Inhib, dist_flag=ctrl_flags.Dis,
        vis_flag=ctrl_flags.Vis, solver_type=solver,
        raman_enabled=False,
        ode_rtol=jnp.array(ode_rtol), ode_atol=jnp.array(ode_atol),
    )
    # Block until computation finishes (JAX is async).
    # outputs_batched is a 3-tuple (state_ctrl, raman_spec, paa_pred);
    # blocking on the first element is enough to flush all pending work.
    outputs_batched[0].block_until_ready()
    elapsed = time.perf_counter() - t0
    logger.info("vmap done in %.1fs (%.2fs/batch)", elapsed, elapsed / n_batches)

    # ---- Slice outputs and assemble per-batch results ----
    results = []
    for i in range(n_batches):
        # outputs_batched is (state_ctrl[B,N,46], raman[B,N,2200], paa[B,N]).
        # Slice each element to get this batch's (state_ctrl, raman, paa).
        outputs_i = tuple(o[i] for o in outputs_batched)
        batch_data = assemble_batch_data(
            outputs_i, t_ends, N, sampling_time, ctrl_flags,
        )
        stats = compute_batch_statistics(batch_data, sampling_time)
        results.append(BatchResult(
            data=batch_data,
            stats=stats,
            config=configs[i],
            initial_conditions=x0_list[i],
            parameters=params_list[i],
        ))

    return results


def simulate_multiple_batches_sequential(
    n_batches: int,
    base_seed: int = 42,
    **kwargs,
) -> list[BatchResult]:
    """Run multiple batches sequentially (legacy, no vmap).

    Useful for debugging or when batches need different configurations.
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


def simulate_campaign(
    duration_years: Optional[float] = None,
    batch_configs: Optional[list[SimulationConfig]] = None,
    batch_length: float = 230.0,
    turnaround_h: float = 3.0,
    base_seed: int = 42,
    **kwargs,
) -> CampaignSummary:
    """Run a production campaign.

    **Mode 1 — fill a time window** (provide ``duration_years``):
    Schedules as many batches as fit into the campaign using a 336-day
    operational calendar: ``n = floor(duration_years * 336 * 24 /
    (batch_length + turnaround_h))``. All batches share the same
    configuration with batch-to-batch seed variation. Extra keyword
    arguments are forwarded to :func:`simulate_multiple_batches`.

    **Mode 2 — explicit batch configs** (provide ``batch_configs``):
    Runs each :class:`SimulationConfig` in order, one at a time. Each
    batch can have a different fault type, control strategy, faults, etc.

    Args:
        duration_years: Campaign duration in years (Mode 1).
        batch_configs: Per-batch configurations (Mode 2).
        batch_length: Batch duration in hours for scheduling in Mode 1 (default 230).
        turnaround_h: Bioreactor turnaround time between batches in hours (default 3).
        base_seed: Starting seed for Mode 1 batch-to-batch variation (default 42).
        **kwargs: Additional arguments forwarded to simulate_multiple_batches() in Mode 1.

    Returns:
        :class:`CampaignSummary` with per-batch statistics and campaign totals.

    Raises:
        ValueError: If neither or both of ``duration_years`` / ``batch_configs`` are given.
        ValueError: If ``duration_years`` is too short to fit even one batch.
    """
    if duration_years is None and batch_configs is None:
        raise ValueError(
            "Provide either duration_years (Mode 1) or batch_configs (Mode 2)."
        )
    if duration_years is not None and batch_configs is not None:
        raise ValueError("Provide duration_years OR batch_configs, not both.")

    if duration_years is not None:
        # Mode 1: fill time window
        cycle_h = batch_length + turnaround_h
        n_batches = int(math.floor(
            duration_years * _OPERATIONAL_DAYS_PER_YEAR * 24.0 / cycle_h
        ))
        if n_batches < 1:
            raise ValueError(
                f"Campaign duration {duration_years} year(s) yields 0 batches "
                f"(cycle time {cycle_h:.1f}h exceeds the available {duration_years * _OPERATIONAL_DAYS_PER_YEAR * 24:.0f}h)."
            )
        results = simulate_multiple_batches(
            n_batches=n_batches,
            base_seed=base_seed,
            batch_length=batch_length,
            **kwargs,
        )
        campaign_duration_hours = n_batches * cycle_h
    else:
        # Mode 2: explicit per-batch configs
        results = []
        for i, cfg in enumerate(batch_configs):
            result = simulate_batch(
                batch_number=cfg.batch_number,
                seed=cfg.seed if cfg.seed is not None else base_seed + i,
                batch_length=cfg.batch_length,
                sampling_time=cfg.sampling_time,
                control_strategy=cfg.control_strategy,
                faults=cfg.faults,
                disturbances_enabled=cfg.disturbances_enabled,
                T_setpoint=cfg.T_setpoint,
                pH_setpoint=cfg.pH_setpoint,
                inhib_mode=cfg.inhib_mode,
                ode_rtol=cfg.ode_rtol,
                ode_atol=cfg.ode_atol,
            )
            results.append(result)
        campaign_duration_hours = sum(
            r.stats.batch_length + turnaround_h for r in results
        )

    return CampaignSummary(
        batches=results,
        penicillin_harvested_during=[
            r.stats.penicillin_harvested_during_batch for r in results
        ],
        penicillin_harvested_end=[
            r.stats.penicillin_harvested_end_of_batch for r in results
        ],
        penicillin_yield_total=[r.stats.penicillin_yield_total for r in results],
        batch_time_days=[r.stats.batch_length / 24.0 for r in results],
        n_batches_completed=len(results),
        campaign_duration_hours=campaign_duration_hours,
    )


def export_campaign_csv(summary: CampaignSummary, path: str) -> None:
    """Export the campaign summary matrix to a CSV file.

    Columns: batch, penicillin_harvested_during_g, penicillin_harvested_end_g,
    penicillin_yield_total_g, batch_time_days.

    Args:
        summary: CampaignSummary from :func:`simulate_campaign`.
        path: Output file path.
    """
    summary.to_dataframe().to_csv(path, index=False)
    logger.info("Campaign summary written to %s", path)


def plot_campaign(summary: CampaignSummary, save_path: Optional[str] = None):
    """Plot campaign overview: penicillin overlay and per-batch yield bar chart.

    Args:
        summary: CampaignSummary from :func:`simulate_campaign`.
        save_path: If provided, save to this path instead of displaying.

    Returns:
        matplotlib Figure.
    """
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Left panel: overlay penicillin [g/L] across all batches
    for i, result in enumerate(summary.batches):
        label = f"Batch {i + 1}" if summary.n_batches_completed <= 10 else None
        ax1.plot(result.data.P.t, result.data.P.y, alpha=0.6, label=label)
    ax1.set_xlabel("Time [h]")
    ax1.set_ylabel("Penicillin [g/L]")
    ax1.set_title("Penicillin concentration — all batches")
    if summary.n_batches_completed <= 10:
        ax1.legend(fontsize=8)

    # Right panel: total yield per batch [kg]
    batch_nums = range(1, summary.n_batches_completed + 1)
    yields_kg = [y / 1000.0 for y in summary.penicillin_yield_total]
    ax2.bar(batch_nums, yields_kg)
    ax2.set_xlabel("Batch number")
    ax2.set_ylabel("Total penicillin yield [kg]")
    ax2.set_title("Per-batch yield")

    fig.suptitle(
        f"Campaign: {summary.n_batches_completed} batches, "
        f"{summary.campaign_duration_hours:.0f} h total",
        fontsize=12,
    )
    fig.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Campaign plot saved to %s", save_path)

    return fig


# ============================================================
# Step-by-step simulation API
# ============================================================

# JIT-compiled step function (cached at module level)
_solve_step_jitted = jax.jit(
    solve_step,
    static_argnames=["inhib_flag", "dist_flag", "viscosity_flag", "solver_type"],
)


@dataclass(frozen=True)
class SolverFailure:
    """Record of an ODE-solver failure that ended a batch early.

    Set on :class:`StepperState` by any catch site that swallows a
    ValueError/RuntimeError from :func:`step_simulation` and marks the batch
    done, so callers can tell a natural end (``stepper.k == stepper.N``) from
    a forced one (this field populated). Without it the two were
    indistinguishable, and a crashed batch read as a completed one.
    """

    step: int          # stepper.k at the point of failure
    time_hours: float  # simulated time at the failure
    error_type: str    # type(e).__name__
    message: str       # the solver's own error text
    where: str         # catch site, e.g. "env.step" / "api.stepper_to_batch_result"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "step": self.step,
            "time_hours": self.time_hours,
            "error_type": self.error_type,
            "message": self.message,
            "where": self.where,
        }


@dataclass
class StepperState:
    """State for step-by-step simulation.

    Created by create_stepper(). Advanced by step_simulation().
    Treat as opaque — use get_observation_from_stepper() to read state.
    """

    config: SimulationConfig
    state: SimulationState
    params: ModelParameters
    x0: InitialConditions
    ctrl_flags: ControlFlags
    disturbances: Optional[DisturbanceArrays]
    k: int  # current step (1-indexed, 1 = initial)
    N: int  # total steps
    h: float  # sampling time [h]
    h_ode: float  # ODE sub-step size [h]
    t: Any  # time grid array, shape (N+1,)
    # PID state (mirrors scan carry)
    pH_H_hist: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    T_hist: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    # PAA history buffers (4 slots: k-1, k-2, k-3, k-4; slot 0 = most recent).
    # Filled with x0.PAA at construction; rolled in step_simulation.
    PAA_pred_hist: tuple = field(default_factory=lambda: (0.0, 0.0, 0.0, 0.0))
    PAA_true_hist: tuple = field(default_factory=lambda: (0.0, 0.0, 0.0, 0.0))
    # Raman pipeline state (mirrors scan-path carry in simulation.py).
    # None when raman_enabled=False. raman_key is split each step; prev_raman_spec
    # is the spectrum from k-1 (the PLS predictor uses prev_spec, MATLAB j=k-1 lag).
    raman_key: Any = None              # jr.PRNGKey or None
    prev_raman_spec: Any = None        # jnp.ndarray shape (2200,) or None
    Fc_prev: float = 1e-4
    Fh_prev: float = 1e-4
    Fb_prev: float = 0.0
    Fa_prev: float = 0.0
    muX_hist: Any = None  # np.array of shape (66,)
    # Last applied control inputs (for observation)
    last_inputs: Optional[ControlInputs] = None
    # History for trajectory export
    history: List[Dict[str, float]] = field(default_factory=list)
    done: bool = False
    # Persistent recipe overrides (applied every step on top of SBC defaults)
    recipe_overrides: Optional[Dict[str, Any]] = None
    # Custom faults (runtime-injectable, applied after MATLAB faults)
    custom_faults: List[CustomFault] = field(default_factory=list)
    # Event log (timestamped record of actions, faults, overrides)
    event_log: List[Dict[str, Any]] = field(default_factory=list)
    # ODE-solver failure that forced this batch to end early.
    # None means the batch ended naturally.
    solver_failure: Optional["SolverFailure"] = None


def create_stepper(
    config: Optional[SimulationConfig] = None,
    seed: Optional[int] = None,
    **overrides,
) -> StepperState:
    """Initialize a step-by-step simulation.

    Uses the same setup sequence as simulate_batch(): seed → ICs → params →
    ControlFlags → disturbances.

    Args:
        config: Simulation configuration. Defaults to SimulationConfig().
        seed: Override seed (takes precedence over config.seed).
        **overrides: Override any SimulationConfig field, e.g. faults=3.

    Returns:
        StepperState ready for step_simulation() calls.
    """
    if config is None:
        config = SimulationConfig(**overrides)
    elif overrides:
        # Apply overrides to a copy
        cfg_dict = {f: getattr(config, f) for f in config.__dataclass_fields__}
        cfg_dict.update(overrides)
        config = SimulationConfig(**cfg_dict)

    # Seed
    actual_seed = seed if seed is not None else config.seed
    if actual_seed is None:
        actual_seed = secrets.randbelow(1_000_000)
    key = jr.PRNGKey(actual_seed)

    # Update config with resolved seed. Use replace() so every field is preserved
    # (the old field-by-field rebuild silently dropped any field not listed --
    # e.g. `solver` -- reverting it to the default).
    config = replace(config, seed=int(actual_seed))

    sbc_flag, prbs_flag = _resolve_control_strategy(config.control_strategy)

    # Initial conditions (same as simulate_batch lines 221-226)
    key, subkey = jr.split(key)
    x0 = create_randomized_initial_conditions(subkey)

    # Parameters (same as simulate_batch lines 228-235)
    key, subkey = jr.split(key)
    params, _, _, _ = create_parameters_with_variation(subkey, x0.mux, x0.mup)

    # Control flags (same as simulate_batch lines 238-253)
    ctrl_flags = ControlFlags(
        SBC=sbc_flag,
        PRBS=prbs_flag,
        Fixed_Batch_length=0,
        IC=0,
        Inhib=config.inhib_mode,
        Dis=1 if config.disturbances_enabled else 0,
        Faults=config.faults,
        Vis=0,
        Raman_spec=1 if config.raman_enabled else 0,
        T_sp=config.T_setpoint,
        pH_sp=config.pH_setpoint,
        Off_line_m=OFFLINE_SAMPLE_INTERVAL,
        Off_line_delay=OFFLINE_SAMPLE_DELAY,
        Batch_Num=config.batch_number,
    )

    # Disturbances (same as simulate_batch lines 256-260)
    if config.disturbances_enabled:
        key, subkey = jr.split(key)
        disturbances = generate_disturbances_simple(
            subkey, config.batch_length, config.sampling_time
        )
    else:
        disturbances = create_zero_disturbances(
            config.batch_length, config.sampling_time
        )

    # Derived quantities
    h = config.sampling_time
    N = int(config.batch_length / h)
    h_ode = h / ODE_SUBSTEPS
    t = jnp.arange(0, config.batch_length + h, h)

    # Initial state
    sim_state = SimulationState.from_initial_conditions(x0)
    pH_H_init = float(sim_state.pH_H)
    T_init = float(sim_state.T)
    PAA_init = float(sim_state.PAA)  # NEW

    # Raman state (only when raman_enabled). Mirrors simulation.py:375 — fold the
    # 'RAMA' tag into the master key so stepper Raman is reproducible per seed
    # and independent of pH/T PID streams.
    if config.raman_enabled:
        raman_key_init = jr.fold_in(jr.PRNGKey(int(config.seed)), 0x52414D41)  # 'RAMA'
        # Default float dtype: follows the configured precision (see
        # penicillin_gym.precision). Pinning float64 warned and truncated in f32.
        prev_raman_spec_init = jnp.zeros(2200)
    else:
        raman_key_init = None
        prev_raman_spec_init = None

    stepper = StepperState(
        config=config,
        state=sim_state,
        params=params,
        x0=x0,
        ctrl_flags=ctrl_flags,
        disturbances=disturbances,
        k=1,
        N=N,
        h=h,
        h_ode=h_ode,
        t=t,
        pH_H_hist=[pH_H_init, pH_H_init, pH_H_init],
        T_hist=[T_init, T_init, T_init],
        PAA_pred_hist=(PAA_init, PAA_init, PAA_init, PAA_init),
        PAA_true_hist=(PAA_init, PAA_init, PAA_init, PAA_init),
        raman_key=raman_key_init,
        prev_raman_spec=prev_raman_spec_init,
        Fc_prev=1e-4,
        Fh_prev=1e-4,
        Fb_prev=0.0,
        Fa_prev=0.0,
        muX_hist=np.zeros(MUX_HISTORY_LENGTH),
        last_inputs=None,
        history=[],
        done=False,
    )

    # Record initial observation
    stepper.history.append(_stepper_obs_dict(stepper))

    return stepper


def _prepare_ph_history(pH_H_hist: List[float], k: int):
    """Convert H+ concentration history to pH values with k-based initialisation."""
    ph_0 = float(pH_H_to_pH(pH_H_hist[0]))
    ph_1 = float(pH_H_to_pH(pH_H_hist[1]))
    ph_2 = float(pH_H_to_pH(pH_H_hist[2]))
    ph = ph_0
    ph1 = ph_0 if k <= 2 else ph_1
    ph2 = ph_0 if k <= 2 else (ph_1 if k <= 3 else ph_2)
    return ph, ph1, ph2


def _prepare_T_history(T_hist: List[float], k: int):
    """Return T history triplet with k-based initialisation."""
    temp = T_hist[0]
    temp1 = T_hist[0] if k <= 2 else T_hist[1]
    temp2 = T_hist[0] if k <= 2 else (T_hist[1] if k <= 3 else T_hist[2])
    return temp, temp1, temp2


def run_all_pid_controllers(
    stepper: "StepperState",
    k: int,
    h: float,
    pH_sp: float,
    T_sp: float,
    ph_pid_mode: str = DEFAULT_PH_PID_MODE,
    T_error: float = 0.0,
    pH_error: float = 0.0,
):
    """Run all four PID controllers (pH-base, pH-acid, T-cool, T-heat).

    `T_error` and `pH_error` are the sensor drift offsets of faults 7 and 8.
    They bias what the controller reads, so MATLAB folds them into the error
    before the PID runs (fctrl_indpensim.m:41-45 and :106-110). Both are zero
    unless the corresponding fault is selected.

    Returns (Fb, Fa, Fc, Fh).
    """
    ph, ph1, ph2 = _prepare_ph_history(stepper.pH_H_hist, k)
    ph_err = pH_sp - ph + pH_error
    # Mirrors sim.step.step(); see PH_PID_MODES there for the MATLAB reference.
    if ph_pid_mode == "matlab":
        ph_err1 = ph_err if k <= 2 else (-ph1 + pH_error)
    elif ph_pid_mode == "corrected":
        ph_err1 = ph_err if k <= 2 else (pH_sp - ph1 + pH_error)
    else:
        raise ValueError(
            f"Unknown ph_pid_mode {ph_pid_mode!r}. Use one of "
            f"{', '.join(PH_PID_MODES)}."
        )

    Fb_base = float(pid_controller(
        jnp.array(stepper.Fb_prev), jnp.array(ph_err), jnp.array(ph_err1),
        jnp.array(ph), jnp.array(ph1), jnp.array(ph2),
        0, PH_BASE_U_MAX, PH_BASE_KP, PH_BASE_TI, PH_BASE_TD, h,
    ))
    Fa_acid = float(pid_controller(
        jnp.array(stepper.Fa_prev), jnp.array(ph_err), jnp.array(ph_err1),
        jnp.array(ph), jnp.array(ph1), jnp.array(ph2),
        0, PH_ACID_U_MAX, PH_ACID_KP, PH_ACID_TI, PH_ACID_TD, h,
    ))

    need_base = ph_err >= -PH_DEADBAND
    need_acid = ph_err <= -PH_DEADBAND
    if need_base:
        Fb, Fa = Fb_base, 0.0
    elif need_acid:
        Fb, Fa = stepper.Fb_prev * 0.5, Fa_acid
    else:
        Fb, Fa = 0.0, 0.0

    temp, temp1, temp2 = _prepare_T_history(stepper.T_hist, k)
    temp_err = T_sp - temp + T_error
    temp_err1 = temp_err if k <= 2 else (T_sp - temp1 + T_error)

    Fc_cool = float(pid_controller(
        jnp.array(stepper.Fc_prev), jnp.array(temp_err), jnp.array(temp_err1),
        jnp.array(temp), jnp.array(temp1), jnp.array(temp2),
        0, TEMP_U_MAX, TEMP_COOL_KP, TEMP_COOL_TI, TEMP_COOL_TD, h,
    ))
    # MATLAB bug: heating PID uses Fc_prev, not Fh_prev
    Fh_heat = float(pid_controller(
        jnp.array(stepper.Fc_prev), jnp.array(temp_err), jnp.array(temp_err1),
        jnp.array(temp), jnp.array(temp1), jnp.array(temp2),
        0, TEMP_U_MAX, TEMP_HEAT_KP, TEMP_HEAT_TI, TEMP_HEAT_TD, h,
    ))

    need_cool = temp_err <= TEMP_DEADBAND
    Fc = Fc_cool if need_cool else stepper.Fc_prev * 0.3
    Fh = stepper.Fh_prev * 0.1 if need_cool else Fh_heat
    Fc = max(Fc, FLOW_MIN)
    Fh = max(Fh, FLOW_MIN)

    return Fb, Fa, Fc, Fh


def _step_raman_pipeline(
    stepper: "StepperState",
    k: int,
    state_for_spec: "SimulationState",
    paa_true_now: float = 0.0,
):
    """Produce (paa_pred_now, new_raman_key, new_prev_raman_spec) for one step.

    Mirrors the scan-path Raman pipeline at simulation.py:310-336. All gating
    matches the scan path so step-by-step and scan paths produce equivalent
    PAA_pred trajectories under identical seeds.

    state_for_spec: the POST-ODE SimulationState used for spectrum generation,
        matching scan-path behavior (simulation.py:317-321 uses new_state_arr).

    When raman_enabled=False, returns (paa_true_now, None, None) — the
    predicted PV degenerates to the current true value, keeping
    error_source="predicted" well-defined for non-Raman runs.
    """
    if not stepper.config.raman_enabled:
        return paa_true_now, None, None

    from penicillin_gym.sim.sensors.raman import raman_step

    state = state_for_spec  # POST-ODE — matches scan path
    h = stepper.h
    T = float(state.T)
    P_val = float(state.P)
    X_total = float(state.a0 + state.a1 + state.a3 + state.a4)
    Visc = float(state.viscosity)
    S_val = float(state.S)
    PAA_val = float(state.PAA)

    new_key, sub = jr.split(stepper.raman_key)

    # Generate this step's spectrum, gated by i >= 10 (k >= 11).
    spec_computed = raman_step(
        sub, P=P_val, X=X_total, viscosity=Visc,
        S=S_val, PAA=PAA_val, k=k, h=h, T=T,
    )
    i = k - 1
    spec_now = jnp.where(
        i >= 10,
        spec_computed,
        jnp.zeros(2200),
    )

    # PLS uses prev_raman_spec (j = k-1 lag). pls_step_filtered handles the
    # 3-point MA boundary internally (k > 20 → MA active).
    paa_raw_active = pls_step_filtered(
        stepper.prev_raman_spec,
        prev_filtered=(stepper.PAA_pred_hist[0], stepper.PAA_pred_hist[1]),
        k=k,
    )
    paa_pred_now = jnp.where(i >= 11, paa_raw_active, jnp.array(0.0))

    return float(paa_pred_now), new_key, spec_now


def step_simulation(
    stepper: StepperState,
    inputs: Optional[ControlInputs] = None,
    use_pid: bool = True,
    T_setpoint: Optional[float] = None,
    pH_setpoint: Optional[float] = None,
    feed_overrides: Optional[Dict[str, float]] = None,
    *,
    paa_setpoint: Optional[float] = None,
    paa_kp: Optional[float] = None,
    paa_ti: Optional[float] = None,
    paa_td: Optional[float] = None,
    paa_holdoff_h: Optional[float] = None,
    paa_error_source: Optional[str] = None,
    paa_d_source: Optional[str] = None,
    paa_d_delay_steps: Optional[int] = None,
) -> StepperState:
    """Advance simulation by one timestep.

    If inputs is None, uses default SBC recipe + PID control (matching the
    scan-based simulation exactly). If inputs is provided and use_pid is False,
    uses them directly. If inputs is provided and use_pid is True, uses the
    provided feed rates but applies PID for pH and temperature.

    Args:
        stepper: Current stepper state.
        inputs: Optional ControlInputs override. None = use recipe + PID.
        use_pid: Whether to run PID controllers for pH/T. Default True.
        T_setpoint: Override temperature setpoint for this step.
        pH_setpoint: Override pH setpoint for this step.
        feed_overrides: Optional dict of feed rate overrides (e.g.
            {"Fs": 50.0, "Fg": 30.0}). Applied on top of SBC recipe
            when inputs is None. Valid keys: Fs, Fg, Foil, pressure,
            F_discharge, Fw, Fpaa.

    Keyword-only PAA PI knobs (used when ``inputs is None``; ignored otherwise
    because explicit ``inputs`` carry their own ``Fpaa``):
        paa_setpoint: PAA concentration setpoint [mg/L]. Default
            (None) → PAA_PI_SETPOINT (1250.0; Goldrick et al. 2019).
        paa_kp: PI proportional gain. Default → PAA_PI_KP (0.12).
        paa_ti: PI integral time [h]. Default → PAA_PI_TI (5.0).
        paa_td: PI derivative time [h]. Default → PAA_PI_TD (0.0; PI mode).
        paa_holdoff_h: Hours of pure SBC before the PI activates. Default
            → PAA_PI_HOLDOFF_H (25.0). Use a smaller value (e.g. 10.0) to
            reproduce the literal MATLAB IndPenSim trajectory.
        paa_error_source: "predicted" (filtered Raman PV; default) or
            "true" (ODE state; matches the MATLAB bug).
        paa_d_source: "predicted" or "true". Source for the derivative term
            (moot in default PI mode where td=0).
        paa_d_delay_steps: 0 or 1 (default). 1 reproduces the MATLAB
            one-step-stale derivative input.

    Returns:
        Updated StepperState (new object, old is not mutated).
    """
    if stepper.done:
        return stepper

    k = stepper.k
    h = stepper.h
    state = stepper.state
    params = stepper.params
    ctrl_flags = stepper.ctrl_flags
    dist = stepper.disturbances

    # Time boundaries
    t_start = float(stepper.t[k - 1])
    t_end = float(stepper.t[k])

    # Disturbances for this step
    if dist is not None:
        dist_tuple = tuple(
            float(getattr(dist, name)[k])
            for name in [
                "distMuP", "distMuX", "distcs", "distcoil",
                "distabc", "distPAA", "distTcin", "distO_2in",
            ]
        )
    else:
        dist_tuple = (0.0,) * 8

    if inputs is None:
        # ---- Default SBC recipe + PID (replicates _scan_core lines 164-252) ----
        sbc = get_sbc_inputs(k)
        if stepper.recipe_overrides:
            sbc.update(stepper.recipe_overrides)
        if feed_overrides:
            sbc.update(feed_overrides)
        Fs = sbc["Fs"]
        Fg = sbc["Fg"]
        Foil = sbc["Foil"]
        pressure = sbc["pressure"]
        F_discharge = sbc["F_discharge"]
        Fw = sbc["Fw"]
        Fpaa = sbc["Fpaa"]

        if use_pid:
            # Priority: explicit param > recipe_overrides > config default
            pH_sp = pH_setpoint if pH_setpoint is not None else (
                stepper.recipe_overrides.get("pH_setpoint", ctrl_flags.pH_sp)
                if stepper.recipe_overrides else ctrl_flags.pH_sp
            )
            T_sp = T_setpoint if T_setpoint is not None else (
                stepper.recipe_overrides.get("T_setpoint", ctrl_flags.T_sp)
                if stepper.recipe_overrides else ctrl_flags.T_sp
            )
            # Sensor drift must reach the PID, so it is read here rather
            # than from apply_faults below, which runs after the controllers
            # and only overrides their outputs.
            T_sensor_error = (
                get_temperature_sensor_error(k) if ctrl_flags.Faults == 7 else 0.0
            )
            pH_sensor_error = (
                get_ph_sensor_error(k) if ctrl_flags.Faults == 8 else 0.0
            )
            Fb, Fa, Fc, Fh = run_all_pid_controllers(
                stepper, k, h, pH_sp, T_sp, stepper.config.ph_pid_mode,
                T_error=T_sensor_error, pH_error=pH_sensor_error,
            )
        else:
            Fb = 0.0
            Fa = 0.0
            Fc = FLOW_MIN
            Fh = FLOW_MIN

        # PAA PI controller (overrides SBC Fpaa once t_now >= holdoff_h).
        # Uses pre-rolled history buffers — slot 0 is the most-recent
        # filtered prediction / true PAA (i.e. from the previous step).
        # See spec Section 5.4 (2026-04-25-paa-pi-port-design.md:340).
        paa_config = resolve_paa_config(
            setpoint=paa_setpoint, kp=paa_kp, ti=paa_ti, td=paa_td,
            holdoff_h=paa_holdoff_h,
            error_source=paa_error_source, d_source=paa_d_source,
            d_delay_steps=paa_d_delay_steps,
        )
        Fpaa = compute_fpaa(
            t_now=t_end, h=h,
            fpaa_sbc=Fpaa,
            fpaa_prev=(stepper.last_inputs.Fpaa
                       if stepper.last_inputs is not None else Fpaa),
            paa_pred_hist=stepper.PAA_pred_hist,
            paa_true_hist=stepper.PAA_true_hist,
            config=paa_config,
        )

        # MATLAB faults (replicates _scan_core lines 225-231)
        Fg, pressure, Fs, Fb, Fc, T_error, pH_error, fault_occurred, _ = apply_faults(
            k, ctrl_flags.Faults, Fg, pressure, Fs, Fb, Fc
        )

        # Custom faults (runtime-injected, applied after MATLAB faults)
        custom_fault_active = False
        _overridden_vars = {}
        if stepper.custom_faults:
            (Fg, pressure, Fs, Fb, Fc, T_error, pH_error,
             custom_fault_active, _overridden_vars) = apply_custom_faults(
                k, stepper.custom_faults,
                Fg, pressure, Fs, Fb, Fc, T_error, pH_error,
            )

        fault_ref = 1.0 if (fault_occurred or custom_fault_active) else 0.0

        final_inputs = ControlInputs(
            Fg=Fg, RPM=100.0, Fs=Fs, Foil=Foil, Fa=Fa, Fb=Fb,
            Fc=Fc, Fh=Fh, Fw=Fw, Fpaa=Fpaa, pressure=pressure,
            viscosity=4.0, Fremoved=F_discharge, NH3_shots=0.0,
            Fault_ref=fault_ref,
        )
    else:
        # Direct mode: custom faults still apply (a stuck valve is stuck
        # regardless of who's controlling it).
        if stepper.custom_faults:
            Fg_d, pres_d, Fs_d, Fb_d, Fc_d, T_err_d, pH_err_d, _, _ = (
                apply_custom_faults(
                    k, stepper.custom_faults,
                    float(inputs.Fg), float(inputs.pressure),
                    float(inputs.Fs), float(inputs.Fb), float(inputs.Fc),
                    0.0, 0.0,
                )
            )
            final_inputs = ControlInputs(
                Fg=Fg_d, RPM=inputs.RPM, Fs=Fs_d, Foil=inputs.Foil,
                Fa=inputs.Fa, Fb=Fb_d, Fc=Fc_d, Fh=inputs.Fh,
                Fw=inputs.Fw, Fpaa=inputs.Fpaa, pressure=pres_d,
                viscosity=inputs.viscosity, Fremoved=inputs.Fremoved,
                NH3_shots=inputs.NH3_shots, Fault_ref=inputs.Fault_ref,
            )
        else:
            final_inputs = inputs
        Fc = float(final_inputs.Fc)
        Fh = float(final_inputs.Fh)
        Fb = float(final_inputs.Fb)
        Fa = float(final_inputs.Fa)

    # mu_X decline protection (replicates _scan_core logic).
    # See _apply_mux_decline_protection for MATLAB indpensim.m:182-201 parity.
    muX_hist = stepper.muX_hist.copy()
    mux_max = _apply_mux_decline_protection(
        muX_hist=muX_hist,
        mux_max_default=float(params.mux_max),
        k=k,
        inhib_flag=int(ctrl_flags.Inhib),
    )

    # Reset mu_P_calc / mu_X_calc to 0 (replicates _scan_core lines 239-241)
    state = eqx.tree_at(lambda s: s.mu_P_calc, state, jnp.array(0.0))
    state = eqx.tree_at(lambda s: s.mu_X_calc, state, jnp.array(0.0))

    # Override mux_max in params
    params_step = eqx.tree_at(lambda p: p.mux_max, params, mux_max)

    # ODE step (JIT-compiled).
    new_state = _solve_step_jitted(
        state=state,
        params=params_step,
        inputs=final_inputs,
        t_start=t_start,
        t_end=t_end,
        h_ode=stepper.h_ode,
        inhib_flag=ctrl_flags.Inhib,
        dist_flag=ctrl_flags.Dis,
        viscosity_flag=ctrl_flags.Vis,
        disturbances=dist_tuple,
        solver_type=stepper.config.solver,
        ode_rtol=stepper.config.ode_rtol,
        ode_atol=stepper.config.ode_atol,
    )

    # solve_step runs with diffrax throw=False so that a blow-up inside
    # jit/vmap flags one lane as inf instead of killing every batch. This is
    # the eager single-stream path, where callers have always relied on an
    # exception to drive retry-and-fallback logic (see
    # tests/test_solver_crashes.py). Turn the inf back into the exception
    # those callers expect; without it the state silently becomes inf and a
    # drain loop reading `volume > heel` never terminates.
    if not bool(jnp.isfinite(new_state.to_array()).all()):
        raise ValueError(
            f"ODE solve failed at step {k} (t={t_start:.3f}-{t_end:.3f} h): "
            f"the solver returned a non-finite state, most likely by exceeding "
            f"max_steps. Try a smaller step, a gentler actuator setting, or a "
            f"different solver."
        )

    # Update PID history
    new_pH_H = float(new_state.pH_H)
    new_T = float(new_state.T)
    new_muX = float(new_state.mu_X_calc)

    new_pH_H_hist = [new_pH_H, stepper.pH_H_hist[0], stepper.pH_H_hist[1]]
    new_T_hist = [new_T, stepper.T_hist[0], stepper.T_hist[1]]
    new_PAA_true_hist = (
        float(new_state.PAA),
        stepper.PAA_true_hist[0],
        stepper.PAA_true_hist[1],
        stepper.PAA_true_hist[2],
    )
    new_muX_hist = np.roll(muX_hist, -1)
    new_muX_hist[-1] = new_muX

    new_k = k + 1
    done = new_k > stepper.N

    # Raman pipeline: mirrors scan path (simulation.py:310-336).
    # Uses post-ODE state for spec generation (matches scan path simulation.py:317-321).
    # For raman_disabled, degenerates to the current true PAA value.
    paa_pred_now, new_raman_key, new_prev_raman_spec = _step_raman_pipeline(
        stepper, k, state_for_spec=new_state, paa_true_now=float(new_state.PAA)
    )

    new_PAA_pred_hist = (
        paa_pred_now,
        stepper.PAA_pred_hist[0],
        stepper.PAA_pred_hist[1],
        stepper.PAA_pred_hist[2],
    )

    # Build updated stepper
    new_stepper = StepperState(
        config=stepper.config,
        state=new_state,
        params=eqx.tree_at(lambda p: p.mux_max, stepper.params, mux_max),
        x0=stepper.x0,
        ctrl_flags=stepper.ctrl_flags,
        disturbances=stepper.disturbances,
        k=new_k,
        N=stepper.N,
        h=stepper.h,
        h_ode=stepper.h_ode,
        t=stepper.t,
        pH_H_hist=new_pH_H_hist,
        T_hist=new_T_hist,
        PAA_pred_hist=new_PAA_pred_hist,
        PAA_true_hist=new_PAA_true_hist,
        raman_key=new_raman_key if new_raman_key is not None else stepper.raman_key,
        prev_raman_spec=(new_prev_raman_spec if new_prev_raman_spec is not None
                         else stepper.prev_raman_spec),
        Fc_prev=Fc,
        Fh_prev=Fh,
        Fb_prev=Fb,
        Fa_prev=Fa,
        muX_hist=new_muX_hist,
        last_inputs=final_inputs,
        history=stepper.history + [_stepper_obs_dict_with_inputs(
            new_state, final_inputs, t_end, new_k, done,
        )],
        done=done,
        recipe_overrides=stepper.recipe_overrides,
        custom_faults=stepper.custom_faults,
        event_log=stepper.event_log,
    )

    return new_stepper


def get_observation_from_stepper(stepper: StepperState) -> Dict[str, Any]:
    """Extract current observable variables from stepper state.

    Returns a flat dict suitable for JSON serialization.
    """
    return _stepper_obs_dict(stepper)


def get_recipe_defaults(stepper: StepperState) -> Dict[str, float]:
    """Get effective recipe setpoints for the current step.

    Includes any persistent recipe_overrides applied via set_recipe_overrides.

    Returns dict with keys: Fs, Fg, Foil, pressure, F_discharge, Fw, Fpaa.
    """
    sbc = get_sbc_inputs(stepper.k)
    if stepper.recipe_overrides:
        sbc.update(stepper.recipe_overrides)
    return sbc


def set_recipe_overrides(
    stepper: StepperState,
    overrides: Optional[Dict[str, float]] = None,
) -> StepperState:
    """Set persistent recipe overrides on the stepper.

    These overrides are applied on top of the SBC recipe at every step
    (before any per-step feed_overrides). Pass None or {} to clear.

    Valid keys: Fs, Fg, Foil, pressure, F_discharge, Fw, Fpaa.

    Args:
        stepper: Current stepper state.
        overrides: Dict of recipe overrides, or None to clear.

    Returns:
        Updated StepperState with new recipe_overrides.
    """
    stepper.recipe_overrides = overrides if overrides else None
    return stepper


def stepper_to_batch_result(stepper: StepperState) -> tuple:
    """Run remaining steps with default recipe and return (BatchResult, final_stepper).

    If the stepper is already done, assembles the result from history.
    If steps remain, runs them using step_simulation for each.

    Returns:
        Tuple of (BatchResult, StepperState). The stepper has full history
        and done=True, so callers can continue using it for observation,
        cost_summary, get_history, etc.
    """
    # Run remaining steps with default recipe if not done
    while not stepper.done:
        try:
            stepper = step_simulation(stepper)
        except (ValueError, RuntimeError) as exc:
            # ODE solver hit max_steps (e.g. low volume + high discharge rate).
            # Record what happened so the caller can tell this premature end
            # from a natural completion, then return what we have so far.
            stepper.solver_failure = SolverFailure(
                step=stepper.k,
                time_hours=float(stepper.k) * float(stepper.h),
                error_type=type(exc).__name__,
                message=str(exc),
                where="api.stepper_to_batch_result",
            )
            stepper.done = True
            break

    # Build BatchResult from history
    batch_data = _history_to_batch_data(stepper)
    stats = compute_batch_statistics(batch_data, stepper.h)

    result = BatchResult(
        data=batch_data,
        stats=stats,
        config=stepper.config,
        initial_conditions=stepper.x0,
        parameters=stepper.params,
    )
    return result, stepper


def stepper_to_dataframe(stepper: StepperState) -> pd.DataFrame:
    """Export stepper history as a pandas DataFrame."""
    return pd.DataFrame(stepper.history)


# ---- Internal helpers ----

def _stepper_obs_dict(stepper: StepperState) -> Dict[str, Any]:
    """Build observation dict from current stepper state."""
    s = stepper.state
    return _stepper_obs_dict_with_inputs(
        s, stepper.last_inputs,
        float(stepper.t[stepper.k - 1]), stepper.k, stepper.done,
    )


def _stepper_obs_dict_with_inputs(
    state: SimulationState,
    inputs: Optional[ControlInputs],
    time_hours: float,
    step: int,
    done: bool,
) -> Dict[str, Any]:
    """Build observation dict from state + inputs."""
    obs = {
        "step": step,
        "time_hours": time_hours,
        "done": done,
        # Primary observables
        "substrate": float(state.S),
        "dissolved_oxygen": float(state.DO2),
        "penicillin": float(state.P),
        "biomass": float(state.a0 + state.a1 + state.a3 + state.a4),
        "volume": float(state.V),
        # Broth weight is its own state (Wt), not the volume. Reporting V as
        # weight understated it by the broth density factor.
        "weight": float(state.Wt),
        "temperature": float(state.T),
        "ph": -math.log10(max(float(state.pH_H), 1e-14)),
        "viscosity": float(state.viscosity),
        # Gas phase
        "co2_offgas": float(state.CO2outgas),
        "o2_offgas": float(state.O2),
        # Chemicals
        "paa": float(state.PAA),
        "nh3": float(state.NH3),
        # Growth rates
        "mu_x": float(state.mu_X_calc),
        "mu_p": float(state.mu_P_calc),
        # Biomass regions
        "a0": float(state.a0),
        "a1": float(state.a1),
        "a3": float(state.a3),
        "a4": float(state.a4),
    }
    if inputs is not None:
        obs["Fs"] = float(inputs.Fs)
        obs["Fg"] = float(inputs.Fg)
        obs["Foil"] = float(inputs.Foil)
        obs["Fpaa"] = float(inputs.Fpaa)
        obs["Fw"] = float(inputs.Fw)
        obs["Fa"] = float(inputs.Fa)
        obs["Fb"] = float(inputs.Fb)
        obs["Fc"] = float(inputs.Fc)
        obs["Fh"] = float(inputs.Fh)
        obs["pressure"] = float(inputs.pressure)
        obs["Fremoved"] = float(inputs.Fremoved)
    return obs


def _history_to_batch_data(stepper: StepperState) -> BatchData:
    """Convert stepper history list to BatchData for BatchResult."""
    from penicillin_gym.sim.core.types import Channel

    hist = stepper.history
    N = len(hist)
    tv = jnp.array([h["time_hours"] for h in hist])

    def _ch(name, unit, key):
        vals = jnp.array([h.get(key, 0.0) for h in hist])
        return Channel(name=name, y_unit=unit, y=vals, t=tv)

    # For pH, store as H+ internally (matching BatchData convention)
    pH_vals = jnp.array([10.0 ** (-h.get("ph", 6.5)) for h in hist])

    return BatchData(
        S=_ch("Substrate", "g/L", "substrate"),
        DO2=_ch("Dissolved oxygen", "mg/L", "dissolved_oxygen"),
        X=_ch("Biomass", "g/L", "biomass"),
        P=_ch("Penicillin", "g/L", "penicillin"),
        V=_ch("Volume", "L", "volume"),
        Wt=_ch("Weight", "kg", "volume"),  # approximate
        pH=Channel(name="pH", y_unit="mol/L", y=pH_vals, t=tv),
        T=_ch("Temperature", "K", "temperature"),
        Q=_ch("Heat", "kJ", "step"),  # placeholder
        Viscosity=_ch("Viscosity", "cP", "viscosity"),
        Culture_age=_ch("Culture age", "h", "time_hours"),
        a0=_ch("Biomass A0", "g/L", "a0"),
        a1=_ch("Biomass A1", "g/L", "a1"),
        a3=_ch("Biomass A3", "g/L", "a3"),
        a4=_ch("Biomass A4", "g/L", "a4"),
        Fg=_ch("Aeration", "m3/h", "Fg"),
        RPM=Channel(name="RPM", y_unit="RPM", y=jnp.full(N, 100.0), t=tv),
        Fs=_ch("Substrate feed", "L/h", "Fs"),
        Foil=_ch("Oil feed", "L/h", "Foil"),
        Fa=_ch("Acid flow", "L/h", "Fa"),
        Fb=_ch("Base flow", "L/h", "Fb"),
        Fc=_ch("Cooling water", "L/h", "Fc"),
        Fh=_ch("Heating water", "L/h", "Fh"),
        Fw=_ch("Water injection", "L/h", "Fw"),
        Fpaa=_ch("PAA feed", "L/h", "Fpaa"),
        pressure=_ch("Pressure", "bar", "pressure"),
        Fremoved=_ch("Discharge", "L/h", "Fremoved"),
        O2=_ch("O2 offgas", "%", "o2_offgas"),
        CO2outgas=_ch("CO2 offgas", "%", "co2_offgas"),
        CO2_d=_ch("Dissolved CO2", "mg/L", "co2_offgas"),  # approximate
        PAA=_ch("PAA", "mg/L", "paa"),
        NH3=_ch("NH3", "mg/L", "nh3"),
        mu_P_calc=_ch("mu_P", "1/h", "mu_p"),
        mu_X_calc=_ch("mu_X", "1/h", "mu_x"),
        # Derived channels (OUR, CER) — compute from history
        OUR=Channel(name="OUR", y_unit="g/L/h", y=jnp.zeros(N), t=tv),
        CER=Channel(name="CER", y_unit="g/L/h", y=jnp.zeros(N), t=tv),
        # Vacuoles — zeros for stepper (not tracked step-by-step)
        n0=Channel(name="n0", y_unit="-", y=jnp.zeros(N), t=tv),
        n1=Channel(name="n1", y_unit="-", y=jnp.zeros(N), t=tv),
        n2=Channel(name="n2", y_unit="-", y=jnp.zeros(N), t=tv),
        n3=Channel(name="n3", y_unit="-", y=jnp.zeros(N), t=tv),
        n4=Channel(name="n4", y_unit="-", y=jnp.zeros(N), t=tv),
        n5=Channel(name="n5", y_unit="-", y=jnp.zeros(N), t=tv),
        n6=Channel(name="n6", y_unit="-", y=jnp.zeros(N), t=tv),
        n7=Channel(name="n7", y_unit="-", y=jnp.zeros(N), t=tv),
        n8=Channel(name="n8", y_unit="-", y=jnp.zeros(N), t=tv),
        n9=Channel(name="n9", y_unit="-", y=jnp.zeros(N), t=tv),
        nm=Channel(name="nm", y_unit="-", y=jnp.zeros(N), t=tv),
        phi0=Channel(name="phi0", y_unit="-", y=jnp.zeros(N), t=tv),
        # Reference channels
        Fault_ref=Channel(name="Fault ref", y_unit="-", y=jnp.zeros(N), t=tv),
        Control_ref=Channel(name="Control ref", y_unit="-", y=jnp.zeros(N), t=tv),
        Batch_ref=Channel(
            name="Batch ref", y_unit="-",
            y=jnp.full(N, float(stepper.config.batch_number)), t=tv,
        ),
        # Offline measurements — NaN
        P_offline=Channel(name="Offline P", y_unit="g/L", y=jnp.full(N, float("nan")), t=tv),
        X_offline=Channel(name="Offline X", y_unit="g/L", y=jnp.full(N, float("nan")), t=tv),
        PAA_offline=Channel(name="Offline PAA", y_unit="mg/L", y=jnp.full(N, float("nan")), t=tv),
        NH3_offline=Channel(name="Offline NH3", y_unit="mg/L", y=jnp.full(N, float("nan")), t=tv),
        Viscosity_offline=Channel(name="Offline viscosity", y_unit="cP", y=jnp.full(N, float("nan")), t=tv),
    )
