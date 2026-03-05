"""Main simulation orchestration for IndPenSim.

Direct port of MATLAB indpensim.m main loop.

This module contains the main simulation function that:
1. Initializes batch data structure
2. Runs the control system at each sample
3. Integrates the ODE system
4. Records all outputs
5. Post-processes results
"""

from __future__ import annotations

from typing import Callable, Dict, Tuple, Optional
import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
from jaxtyping import Array, Float


from indpensim.core.types import (
    InitialConditions,
    ControlFlags,
    SimulationState,
    ControlInputs,
    BatchData,
    BatchStatistics,
    Channel,
)
from indpensim.core.parameters import ModelParameters
from indpensim.core.solver import solve_step, solve_step_rk4, solve_step_euler
from indpensim.disturbances.generator import DisturbanceArrays
from indpensim.control.pid import pid_controller
from indpensim.control.sbc import get_sbc_inputs
from indpensim.control.faults import apply_faults
from indpensim.analytics.raman import RamanModel
from indpensim.constants import (
    ODE_SUBSTEPS,
    PH_DEADBAND,
    PH_BASE_U_MAX, PH_BASE_KP, PH_BASE_TI, PH_BASE_TD,
    PH_ACID_U_MAX, PH_ACID_KP, PH_ACID_TI, PH_ACID_TD,
    TEMP_DEADBAND,
    TEMP_U_MAX,
    TEMP_COOL_KP, TEMP_COOL_TI, TEMP_COOL_TD,
    TEMP_HEAT_KP, TEMP_HEAT_TI, TEMP_HEAT_TD,
    FLOW_MIN,
    O2_INLET_FRACTION,
)


def default_controller(
    batch: BatchData,
    k: int,
    h: float,
    T: float,
    ctrl_flags: ControlFlags,
    disturbances: Optional[DisturbanceArrays] = None,
) -> Tuple[ControlInputs, BatchData]:
    """Default controller implementing SBC + PID.
    
    Port of MATLAB fctrl_indpensim.m.
    
    Args:
        batch: Current batch data
        k: Current sample index (1-indexed like MATLAB)
        h: Sample time [h]
        T: Total batch time [h]
        ctrl_flags: Control flags
        disturbances: Disturbance arrays (optional)
        
    Returns:
        Tuple of (control inputs, updated batch data)
    """
    # Get SBC setpoints
    sbc = get_sbc_inputs(k)
    
    Fs = sbc["Fs"]
    Fg = sbc["Fg"]
    Foil = sbc["Foil"]
    pressure = sbc["pressure"]
    F_discharge = sbc["F_discharge"]
    Fw = sbc["Fw"]
    Fpaa = sbc["Fpaa"]
    
    # pH controller
    pH_sp = ctrl_flags.pH_sp
    
    if k <= 2:
        ph_err = pH_sp - (-jnp.log10(batch.pH.y[0]))
        ph_err1 = ph_err
        ph = -jnp.log10(batch.pH.y[0])
        ph1 = ph
        ph2 = ph
    else:
        ph_err = pH_sp - (-jnp.log10(batch.pH.y[k-2]))  # k-1 in 0-indexed
        ph_err1 = pH_sp - (-jnp.log10(batch.pH.y[k-3]))
        ph = -jnp.log10(batch.pH.y[k-2])
        ph1 = -jnp.log10(batch.pH.y[k-3])
        ph2 = -jnp.log10(batch.pH.y[k-4]) if k > 3 else ph1
    
    # pH control logic
    if ph_err >= -PH_DEADBAND:  # Need base
        Fb = pid_controller(
            _prev(batch, "Fb", k), float(ph_err), float(ph_err1),
            float(ph), float(ph1), float(ph2),
            0, PH_BASE_U_MAX, PH_BASE_KP, PH_BASE_TI, PH_BASE_TD, h
        )
        Fa = 0.0
    elif ph_err <= -PH_DEADBAND:  # Need acid
        Fa = pid_controller(
            _prev(batch, "Fa", k), float(ph_err), float(ph_err1),
            float(ph), float(ph1), float(ph2),
            0, PH_ACID_U_MAX, PH_ACID_KP, PH_ACID_TI, PH_ACID_TD, h
        )
        Fb = _prev(batch, "Fb", k) * 0.5
    else:
        Fa = 0.0
        Fb = 0.0
    
    # Temperature controller
    T_sp = ctrl_flags.T_sp
    
    if k <= 2:
        temp_err = T_sp - float(batch.T.y[0])
        temp_err1 = temp_err
        temp = float(batch.T.y[0])
        temp1 = temp
        temp2 = temp
    else:
        temp_err = T_sp - float(batch.T.y[k-2])
        temp_err1 = T_sp - float(batch.T.y[k-3])
        temp = float(batch.T.y[k-2])
        temp1 = float(batch.T.y[k-3])
        temp2 = float(batch.T.y[k-4]) if k > 3 else temp1
    
    # Temperature control logic
    if temp_err <= TEMP_DEADBAND:  # Need cooling
        Fc = pid_controller(
            _prev(batch, "Fc", k), float(temp_err), float(temp_err1),
            temp, temp1, temp2,
            0, TEMP_U_MAX, TEMP_COOL_KP, TEMP_COOL_TI, TEMP_COOL_TD, h
        )
        Fh = _prev(batch, "Fh", k) * 0.1
    else:  # Need heating
        # MATLAB bug/feature: uses Fc.y(k-1) not Fh.y(k-1)! (fctrl_indpensim.m line 147)
        Fh = pid_controller(
            _prev(batch, "Fc", k), float(temp_err), float(temp_err1),
            temp, temp1, temp2,
            0, TEMP_U_MAX, TEMP_HEAT_KP, TEMP_HEAT_TI, TEMP_HEAT_TD, h
        )
        Fc = _prev(batch, "Fc", k) * 0.3

    # Ensure minimum values (MATLAB fctrl_indpensim.m lines 153-158)
    Fc = max(Fc, FLOW_MIN)
    Fh = max(Fh, FLOW_MIN)
    
    # Apply faults
    Fg, pressure, Fs, Fb, Fc, T_err, pH_err_sensor, fault = apply_faults(
        k, ctrl_flags.Faults, Fg, pressure, Fs, Fb, Fc
    )
    
    inputs = ControlInputs(
        Fg=Fg,
        RPM=100.0,
        Fs=Fs,
        Foil=Foil,
        Fa=Fa,
        Fb=Fb,
        Fc=Fc,
        Fh=Fh,
        Fw=Fw,
        Fpaa=Fpaa,
        pressure=pressure,
        viscosity=4.0,
        Fremoved=F_discharge,
        NH3_shots=0.0,
        Fault_ref=1 if fault else 0,
    )
    
    return inputs, batch


def indpensim(
    x0: InitialConditions,
    h: float,
    T: float,
    params: ModelParameters,
    ctrl_flags: ControlFlags,
    disturbances: Optional[DisturbanceArrays] = None,
    controller: Optional[Callable] = None,
    solver: str = "rk4",
) -> BatchData:
    """Main simulation function.
    
    Port of MATLAB indpensim.m.
    
    Args:
        x0: Initial conditions
        h: Sampling time [h]
        T: Batch duration [h]
        params: Model parameters
        ctrl_flags: Control flags
        disturbances: Pre-generated disturbances (optional)
        controller: Controller function (default: default_controller)
        solver: Solver type ("rk4", "euler", "dopri5")
        
    Returns:
        BatchData with all simulation results
    """
    if controller is None:
        controller = default_controller

    # Number of samples
    N = int(T / h)
    h_ode = h / ODE_SUBSTEPS  # ODE sub-step size (matches MATLAB: h/20, indpensim.m line ~96)
    t = jnp.arange(0, T + h, h)  # Time vector
    
    # Create batch structure
    batch = BatchData.create(h, T)
    
    # Initialize state from x0
    state = SimulationState.from_initial_conditions(x0)

    # Initialize Raman model if enabled
    raman_model = RamanModel() if ctrl_flags.Raman_spec > 0 else None
    raman_key = jr.PRNGKey(0)  # Use fixed key for Raman noise for now or pass in
    
    # Select solver and JIT compile the step function
    # We do this once before the loop to avoid recompilation
    if solver == "rk4":
        step_fn = lambda **kwargs: solve_step_rk4(n_sub_steps=ODE_SUBSTEPS, **kwargs)
    elif solver == "euler":
        step_fn = lambda **kwargs: solve_step_euler(n_sub_steps=ODE_SUBSTEPS, **kwargs)
    elif solver in ["dopri5", "tsit5", "kvaerno5"]:
        # For diffrax solvers, we need to pass the solver type
        # We create a partial to bake in the solver_type
        # diffrax solvers don't take n_sub_steps in my wrapper currently, they use adaptive steps
        step_fn = lambda **kwargs: solve_step(solver_type=solver, **kwargs)
    else:
        # Default to RK4 if unknown
        step_fn = lambda **kwargs: solve_step_rk4(n_sub_steps=n_sub_steps, **kwargs)
        
    # JIT compile the step function with proper static arguments
    step_fn_jitted = jax.jit(step_fn, static_argnames=["inhib_flag", "dist_flag", "viscosity_flag"])

    # Pre-convert disturbance arrays to NumPy for O(1) indexing in the loop
    if disturbances is not None:
        dist_np = {
            "distMuP":   np.array(disturbances.distMuP),
            "distMuX":   np.array(disturbances.distMuX),
            "distcs":    np.array(disturbances.distcs),
            "distcoil":  np.array(disturbances.distcoil),
            "distabc":   np.array(disturbances.distabc),
            "distPAA":   np.array(disturbances.distPAA),
            "distTcin":  np.array(disturbances.distTcin),
            "distO_2in": np.array(disturbances.distO_2in),
        }
    else:
        dist_np = None

    # Main simulation loop (matching MATLAB lines 108-379)
    for k in range(1, N + 1):
        # Progress indicator every 100 steps
        if k % 100 == 0:
            print(f"{k}/{N}", flush=True)
        
        # Fill initial conditions for k=1
        if k == 1:
            batch = _update_channel(batch, "S", 0, float(state.S), 0.0)
            batch = _update_channel(batch, "DO2", 0, float(state.DO2), 0.0)
            # Total biomass X = a0 + a1 + a3 + a4
            X_total_init = float(state.a0 + state.a1 + state.a3 + state.a4)
            batch = _update_channel(batch, "X", 0, X_total_init, 0.0)
            batch = _update_channel(batch, "P", 0, float(state.P), 0.0)
            batch = _update_channel(batch, "V", 0, float(state.V), 0.0)
            # Store H+ concentration, not pH (matches MATLAB)
            batch = _update_channel(batch, "pH", 0, float(state.pH_H), 0.0)
            batch = _update_channel(batch, "T", 0, float(state.T), 0.0)
            
            # Initialize control inputs to small values to avoid PID windup
            batch = _update_channel(batch, "Fc", 0, 1e-4, 0.0)
            batch = _update_channel(batch, "Fh", 0, 1e-4, 0.0)
            batch = _update_channel(batch, "Fa", 0, 0.0, 0.0)
            batch = _update_channel(batch, "Fb", 0, 0.0, 0.0)
        
        # Get disturbances for this step
        if dist_np is not None:
            dist = (
                float(dist_np["distMuP"][k]),
                float(dist_np["distMuX"][k]),
                float(dist_np["distcs"][k]),
                float(dist_np["distcoil"][k]),
                float(dist_np["distabc"][k]),
                float(dist_np["distPAA"][k]),
                float(dist_np["distTcin"][k]),
                float(dist_np["distO_2in"][k]),
            )
        else:
            dist = (0.0,) * 8
        
        # Get control inputs
        inputs, batch = controller(batch, k, h, T, ctrl_flags, disturbances)

        # mu_X decline protection (MATLAB indpensim.m lines 192-198)
        # If mu_X has been declining for 63+ of the last 65 steps,
        # permanently reduce mux_max to 5× current value.
        if (ctrl_flags.Inhib == 1 or ctrl_flags.Inhib == 2) and k > 65:
            mu_X_history = batch.mu_X_calc.y[k - 66 : k - 1]  # last 65 values
            diffs = np.diff(mu_X_history)
            n_declining = int(np.sum(diffs < 0))
            if n_declining >= 63:
                new_mux = float(batch.mu_X_calc.y[k - 2]) * 5.0
                params = eqx.tree_at(lambda p: p.mux_max, params, new_mux)

        # Reset mu_P_calc/mu_X_calc to 0 before ODE step (MATLAB indpensim.m lines 163-164)
        # These are "output-only" variables — the ODE writes the computed growth rate
        # as a derivative, MATLAB reads the integrated result. Must start from 0 each step.
        state = eqx.tree_at(lambda s: s.mu_P_calc, state, jnp.array(0.0))
        state = eqx.tree_at(lambda s: s.mu_X_calc, state, jnp.array(0.0))

        # Integrate ODE
        t_start = t[k - 1]
        t_end = t[k]

        state = step_fn_jitted(
            state=state,
            params=params,
            inputs=inputs,
            t_start=float(t_start),
            t_end=float(t_end),
            h_ode=h_ode,
            inhib_flag=ctrl_flags.Inhib,
            dist_flag=ctrl_flags.Dis,
            viscosity_flag=ctrl_flags.Vis,
            disturbances=dist,
        )
        
        # Save results (k-1 for 0-indexed arrays)
        idx = k - 1
        t_val = float(t_end)

        # Save manipulated variables
        batch = _update_channel(batch, "Fg", idx, inputs.Fg, t_val)
        batch = _update_channel(batch, "RPM", idx, inputs.RPM, t_val)
        batch = _update_channel(batch, "Fs", idx, inputs.Fs, t_val)
        batch = _update_channel(batch, "Foil", idx, inputs.Foil, t_val)
        batch = _update_channel(batch, "Fa", idx, inputs.Fa, t_val)
        batch = _update_channel(batch, "Fb", idx, inputs.Fb, t_val)
        batch = _update_channel(batch, "Fc", idx, inputs.Fc, t_val)
        batch = _update_channel(batch, "Fh", idx, inputs.Fh, t_val)
        batch = _update_channel(batch, "Fw", idx, inputs.Fw, t_val)
        batch = _update_channel(batch, "Fpaa", idx, inputs.Fpaa, t_val)
        batch = _update_channel(batch, "pressure", idx, inputs.pressure, t_val)
        batch = _update_channel(batch, "Fremoved", idx, inputs.Fremoved, t_val)
        
        # Save states
        batch = _update_channel(batch, "S", idx, float(state.S), t_val)
        batch = _update_channel(batch, "DO2", idx, float(state.DO2), t_val)
        batch = _update_channel(batch, "O2", idx, float(state.O2), t_val)
        batch = _update_channel(batch, "P", idx, float(state.P), t_val)
        batch = _update_channel(batch, "V", idx, float(state.V), t_val)
        batch = _update_channel(batch, "Wt", idx, float(state.Wt), t_val)
        # Store H+ concentration, not pH (matches MATLAB)
        batch = _update_channel(batch, "pH", idx, float(state.pH_H), t_val)
        batch = _update_channel(batch, "T", idx, float(state.T), t_val)
        batch = _update_channel(batch, "Q", idx, float(state.Q) / 1000.0, t_val)  # kJ -> kcal
        batch = _update_channel(batch, "Viscosity", idx, float(state.viscosity), t_val)
        batch = _update_channel(batch, "Culture_age", idx, float(state.culture_age), t_val)
        batch = _update_channel(batch, "a0", idx, float(state.a0), t_val)
        batch = _update_channel(batch, "a1", idx, float(state.a1), t_val)
        batch = _update_channel(batch, "a3", idx, float(state.a3), t_val)
        batch = _update_channel(batch, "a4", idx, float(state.a4), t_val)
        
        # Total biomass
        X_total = float(state.a0 + state.a1 + state.a3 + state.a4)
        batch = _update_channel(batch, "X", idx, X_total, t_val)
        
        # Vacuoles
        for _ni in range(10):
            batch = _update_channel(batch, f"n{_ni}", idx, float(state.n[_ni]), t_val)
        batch = _update_channel(batch, "nm", idx, float(state.nm), t_val)
        batch = _update_channel(batch, "phi0", idx, float(state.phi0), t_val)
        
        # Gas phase
        batch = _update_channel(batch, "CO2outgas", idx, float(state.CO2outgas), t_val)
        batch = _update_channel(batch, "CO2_d", idx, float(state.CO2_d), t_val)
        
        # Additional
        batch = _update_channel(batch, "PAA", idx, float(state.PAA), t_val)
        batch = _update_channel(batch, "NH3", idx, float(state.NH3), t_val)
        batch = _update_channel(batch, "mu_P_calc", idx, float(state.mu_P_calc), t_val)
        batch = _update_channel(batch, "mu_X_calc", idx, float(state.mu_X_calc), t_val)
        
        # OUR / CER (oxygen uptake rate / carbon evolution rate)
        Fg_val = inputs.Fg
        O2_val = float(state.O2)
        CO2_val = float(state.CO2outgas)
        
        OUR = (32 * Fg_val / 22.4) * (
            O2_INLET_FRACTION - O2_val * (0.7902 / (1 - O2_val - CO2_val / 100.0 + 1e-10))
        )
        CER = (44 * Fg_val / 22.4) * (
            0.65 * CO2_val / 100.0 * (0.7902 / (1 - O2_INLET_FRACTION - CO2_val / 100.0 + 1e-10) - 0.033)
        )
        
        batch = _update_channel(batch, "OUR", idx, OUR, t_val)
        batch = _update_channel(batch, "CER", idx, CER, t_val)
        
        # References
        batch = _update_channel(batch, "Fault_ref", idx, float(inputs.Fault_ref), t_val)
        batch = _update_channel(batch, "Control_ref", idx, float(ctrl_flags.PRBS), t_val)
        batch = _update_channel(batch, "Batch_ref", idx, float(ctrl_flags.Batch_Num), t_val)

        # Offline measurements (MATLAB indpensim.m lines 349-375)
        # Triggered when t is a multiple of Off_line_m; delayed by Off_line_delay steps.
        Off_line_m = ctrl_flags.Off_line_m
        Off_line_delay = ctrl_flags.Off_line_delay
        if (abs(t_val % Off_line_m) < h / 2.0 or k == 1 or k == N) and k > Off_line_delay:
            d = Off_line_delay
            batch = _update_channel(batch, "P_offline",         idx, float(batch.P.y[idx - d]),         t_val)
            batch = _update_channel(batch, "X_offline",         idx, float(batch.X.y[idx - d]),         t_val)
            batch = _update_channel(batch, "PAA_offline",       idx, float(batch.PAA.y[idx - d]),       t_val)
            batch = _update_channel(batch, "NH3_offline",       idx, float(batch.NH3.y[idx - d]),       t_val)
            batch = _update_channel(batch, "Viscosity_offline", idx, float(batch.Viscosity.y[idx - d]), t_val)
        else:
            batch = _update_channel(batch, "P_offline",         idx, float("nan"), t_val)
            batch = _update_channel(batch, "X_offline",         idx, float("nan"), t_val)
            batch = _update_channel(batch, "PAA_offline",       idx, float("nan"), t_val)
            batch = _update_channel(batch, "NH3_offline",       idx, float("nan"), t_val)
            batch = _update_channel(batch, "Viscosity_offline", idx, float("nan"), t_val)

        # Raman Spectroscopy
        if raman_model is not None:
             # Split key for noise
             raman_key, subkey = jr.split(raman_key)
             # TODO: BatchData.Channel only supports 1D arrays (one scalar per timestep).
             # Raman spectra are 2D (2200 wavenumbers × N timesteps). Until Channel or a
             # dedicated RamanData field supports 2D arrays, spectra are computed but discarded.
             # MATLAB stores this in X.Raman_Spec.Intensity (indpensim.m lines ~370-395).
             _ = raman_model.generate_spectrum(subkey, state, k, h, T)
    
    return batch


def _update_channel(batch: BatchData, name: str, idx: int, y_val: float, t_val: float) -> BatchData:
    """Update a single channel value in batch data."""
    channel = getattr(batch, name)
    new_y = channel.y.at[idx].set(y_val)
    new_t = channel.t.at[idx].set(t_val)
    new_channel = eqx.tree_at(lambda c: (c.y, c.t), channel, (new_y, new_t))
    return eqx.tree_at(lambda b: getattr(b, name), batch, new_channel)


def _prev(batch: BatchData, name: str, k: int) -> float:
    """Return the previous recorded channel value at step k."""
    return float(getattr(batch, name).y[0] if k == 1 else getattr(batch, name).y[k - 2])


def compute_batch_statistics(batch: BatchData, h: float) -> BatchStatistics:
    """Compute batch production statistics.
    
    Matches MATLAB indpensim_run.m lines 194-197.
    """
    # Penicillin harvested during batch (intermittent harvesting)
    P_harvested_during = float(jnp.sum(batch.Fremoved.y * batch.P.y) * h)
    
    # Penicillin at end of batch
    P_end = float(batch.V.y[-1] * batch.P.y[-1])
    
    # Total yield
    P_total = P_end - P_harvested_during
    
    # Batch length
    batch_length = float(batch.V.t[-1])
    
    return BatchStatistics(
        penicillin_harvested_during_batch=P_harvested_during,
        penicillin_harvested_end_of_batch=P_end,
        penicillin_yield_total=P_total,
        batch_length=batch_length,
    )
