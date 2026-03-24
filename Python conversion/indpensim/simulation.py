"""Main simulation orchestration for IndPenSim.

Port of MATLAB indpensim.m main loop.
Uses jax.lax.scan for the timestep loop so the entire simulation
is JIT-compiled and vmap-able.
"""

from __future__ import annotations

import functools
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
    StateIndex,
)
from indpensim.core.parameters import ModelParameters
from indpensim.core.solver import solve_step, solve_step_rk4, solve_step_euler
from indpensim.core.chemistry import pH_H_to_pH
from indpensim.disturbances.generator import DisturbanceArrays
from indpensim.control.pid import pid_controller
from indpensim.control.sbc import get_sbc_inputs, DEFAULT_RECIPES, get_setpoint_from_recipe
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
    N2_INLET_FRACTION,
    CER_SCALING_FACTOR,
    CER_OFFSET,
    O2_MW,
    CO2_MW,
    MOLAR_VOLUME_STP,
    MUX_HISTORY_LENGTH,
    MUX_REDUCTION_STEP_THRESHOLD,
    MUX_DECLINING_COUNT_THRESHOLD,
    FAULT_RAMP_START_STEP,
    FAULT_RAMP_END_STEP,
    FAULT_RAMP_SPAN,
    FAULT_T_DRIFT_MAX,
    FAULT_PH_DRIFT_MAX,
    ODE_RTOL,
    ODE_ATOL,
)


# ============================================================
# Pre-computation helpers (pure Python, run before scan)
# ============================================================

def _precompute_recipe_array(recipe_dict: Dict, N: int) -> np.ndarray:
    """Convert a recipe dict {step: value} to array of shape (N,).

    Delegates to get_setpoint_from_recipe for canonical staircase lookup.
    """
    arr = np.empty(N)
    for k in range(1, N + 1):
        arr[k - 1] = get_setpoint_from_recipe(recipe_dict, k)
    return arr


@functools.lru_cache(maxsize=8)
def _precompute_all_recipes(N: int) -> Dict[str, np.ndarray]:
    """Pre-compute all SBC recipe setpoints as numpy arrays of shape (N,). Cached on N."""
    r = DEFAULT_RECIPES
    return {
        "Fs":          _precompute_recipe_array(r.Fs, N),
        "Fg":          _precompute_recipe_array(r.Fg, N),
        "Foil":        _precompute_recipe_array(r.Foil, N),
        "pressure":    _precompute_recipe_array(r.pressure, N),
        "F_discharge": -_precompute_recipe_array(r.F_discharge, N),  # negative per MATLAB
        "Fw":          _precompute_recipe_array(r.Fw, N),
        "Fpaa":        _precompute_recipe_array(r.Fpaa, N),
    }


def _precompute_fault_arrays(N: int, fault_type: int) -> Dict[str, np.ndarray]:
    """Pre-compute per-step fault overrides.

    Returns boolean active arrays and value arrays for Fg, pressure, Fs, Fb, Fc,
    plus T_error and pH_error arrays, and a combined fault_flag.
    """
    from indpensim.control.faults import _FAULT_WINDOWS

    names = ["Fg", "pressure", "Fs", "Fb", "Fc"]
    active = {n: np.zeros(N, dtype=bool) for n in names}
    value  = {n: np.zeros(N) for n in names}
    T_error  = np.zeros(N)
    pH_error = np.zeros(N)
    fault_flag = np.zeros(N, dtype=bool)

    if fault_type == 0:
        pass  # all zeros
    else:
        types_to_apply = range(1, 6) if fault_type == 6 else [fault_type]
        for ft in types_to_apply:
            if ft in _FAULT_WINDOWS:
                for var_name, windows in _FAULT_WINDOWS[ft].items():
                    for k_start, k_end, val in windows:
                        for k in range(k_start, min(k_end + 1, N + 1)):
                            idx = k - 1
                            if 0 <= idx < N:
                                active[var_name][idx] = True
                                value[var_name][idx] = val
                                fault_flag[idx] = True

        if fault_type == 7:
            for k in range(1, N + 1):
                idx = k - 1
                if k <= FAULT_RAMP_START_STEP:
                    T_error[idx] = 0.0
                elif k <= FAULT_RAMP_END_STEP:
                    T_error[idx] = FAULT_T_DRIFT_MAX * (k - FAULT_RAMP_START_STEP) / FAULT_RAMP_SPAN
                else:
                    T_error[idx] = FAULT_T_DRIFT_MAX
                fault_flag[idx] = T_error[idx] > 0

        if fault_type == 8:
            for k in range(1, N + 1):
                idx = k - 1
                if k <= FAULT_RAMP_START_STEP:
                    pH_error[idx] = 0.0
                elif k <= FAULT_RAMP_END_STEP:
                    pH_error[idx] = FAULT_PH_DRIFT_MAX * (k - FAULT_RAMP_START_STEP) / FAULT_RAMP_SPAN
                else:
                    pH_error[idx] = FAULT_PH_DRIFT_MAX
                fault_flag[idx] = pH_error[idx] > 0

    result = {}
    for n in names:
        result[f"{n}_active"] = active[n]
        result[f"{n}_value"]  = value[n]
    result["T_error"]    = T_error
    result["pH_error"]   = pH_error
    result["fault_flag"] = fault_flag
    return result


# ============================================================
# Module-level scan runner (JIT-compiled and cached)
# ============================================================

def _scan_core(carry, xs, params, h, h_ode, pH_sp, T_sp,
               inhib_flag, dist_flag, vis_flag, solver_type, ode_rtol, ode_atol):
    """Core scan logic. Not JIT'd directly — wrapped by _run_scan and _run_scan_batched."""

    def scan_body(carry, x):
        (state_arr, mux_max, pH_H_hist, T_hist,
         Fc_prev, Fh_prev, Fb_prev, Fa_prev,
         muX_buf, muX_ptr, k) = carry

        t_start = x["t_start"]
        t_end   = x["t_end"]

        # ---- Recipe setpoints ----
        Fs          = x["Fs_sp"]
        Fg          = x["Fg_sp"]
        Foil        = x["Foil_sp"]
        pressure    = x["pressure_sp"]
        F_discharge = x["F_discharge_sp"]
        Fw          = x["Fw_sp"]
        Fpaa        = x["Fpaa_sp"]

        # ---- pH Controller ----
        # MATLAB uses k<=2 branch where all history = most recent value,
        # and k=3 where ph2 = ph1 (since k>3 is false).
        ph_0 = pH_H_to_pH(pH_H_hist[0])
        ph_1 = pH_H_to_pH(pH_H_hist[1])
        ph_2 = pH_H_to_pH(pH_H_hist[2])

        ph  = ph_0
        ph1 = jnp.where(k <= 2, ph_0, ph_1)
        ph2 = jnp.where(k <= 2, ph_0, jnp.where(k <= 3, ph_1, ph_2))
        ph_err  = pH_sp - ph
        ph_err1 = jnp.where(k <= 2, ph_err, pH_sp - ph1)

        Fb_base = pid_controller(
            Fb_prev, ph_err, ph_err1, ph, ph1, ph2,
            0, PH_BASE_U_MAX, PH_BASE_KP, PH_BASE_TI, PH_BASE_TD, h,
        )
        Fa_acid = pid_controller(
            Fa_prev, ph_err, ph_err1, ph, ph1, ph2,
            0, PH_ACID_U_MAX, PH_ACID_KP, PH_ACID_TI, PH_ACID_TD, h,
        )

        need_base = ph_err >= -PH_DEADBAND
        need_acid = ph_err <= -PH_DEADBAND

        Fb = jnp.where(need_base, Fb_base, jnp.where(need_acid, Fb_prev * 0.5, 0.0))
        Fa = jnp.where(need_base, 0.0,     jnp.where(need_acid, Fa_acid, 0.0))

        # ---- Temperature Controller ----
        # Same k<=2 / k<=3 special casing as pH (matches MATLAB fctrl_indpensim.m)
        temp  = T_hist[0]
        temp1 = jnp.where(k <= 2, T_hist[0], T_hist[1])
        temp2 = jnp.where(k <= 2, T_hist[0], jnp.where(k <= 3, T_hist[1], T_hist[2]))
        temp_err  = T_sp - temp
        temp_err1 = jnp.where(k <= 2, temp_err, T_sp - temp1)

        Fc_cool = pid_controller(
            Fc_prev, temp_err, temp_err1, temp, temp1, temp2,
            0, TEMP_U_MAX, TEMP_COOL_KP, TEMP_COOL_TI, TEMP_COOL_TD, h,
        )
        # MATLAB bug/feature: heating PID uses Fc_prev, not Fh_prev
        Fh_heat = pid_controller(
            Fc_prev, temp_err, temp_err1, temp, temp1, temp2,
            0, TEMP_U_MAX, TEMP_HEAT_KP, TEMP_HEAT_TI, TEMP_HEAT_TD, h,
        )

        need_cool = temp_err <= TEMP_DEADBAND
        Fc = jnp.where(need_cool, Fc_cool, Fc_prev * 0.3)
        Fh = jnp.where(need_cool, Fh_prev * 0.1, Fh_heat)
        Fc = jnp.maximum(Fc, FLOW_MIN)
        Fh = jnp.maximum(Fh, FLOW_MIN)

        # ---- Faults ----
        Fg       = jnp.where(x["Fg_fault_active"],       x["Fg_fault_value"],       Fg)
        pressure = jnp.where(x["pressure_fault_active"],  x["pressure_fault_value"],  pressure)
        Fs       = jnp.where(x["Fs_fault_active"],       x["Fs_fault_value"],       Fs)
        Fb       = jnp.where(x["Fb_fault_active"],       x["Fb_fault_value"],       Fb)
        Fc       = jnp.where(x["Fc_fault_active"],       x["Fc_fault_value"],       Fc)
        fault_ref = jnp.where(x["fault_flag"], 1.0, 0.0)

        # ---- mu_X decline protection ----
        # Reconstruct temporal order from circular buffer (oldest at [0])
        muX_hist = jnp.roll(muX_buf, -muX_ptr)
        muX_diffs = jnp.diff(muX_hist)
        n_declining = jnp.sum(muX_diffs < 0)
        should_reduce = (k > MUX_REDUCTION_STEP_THRESHOLD) & (n_declining >= MUX_DECLINING_COUNT_THRESHOLD)
        mux_max = jnp.where(should_reduce, muX_hist[-2] * 5.0, mux_max)

        # ---- Reset mu_P_calc / mu_X_calc to 0 ----
        state_arr_step = state_arr.at[StateIndex.mu_P_calc].set(0.0)
        state_arr_step = state_arr_step.at[StateIndex.mu_X_calc].set(0.0)

        # ---- Override mux_max in params ----
        params_step = eqx.tree_at(lambda p: p.mux_max, params, mux_max)

        # ---- Build ControlInputs ----
        inputs = ControlInputs(
            Fg=Fg, RPM=100.0, Fs=Fs, Foil=Foil, Fa=Fa, Fb=Fb,
            Fc=Fc, Fh=Fh, Fw=Fw, Fpaa=Fpaa, pressure=pressure,
            viscosity=4.0, Fremoved=F_discharge, NH3_shots=0.0,
            Fault_ref=fault_ref,
        )

        # ---- Build SimulationState from array ----
        state_obj = SimulationState.from_array(state_arr_step)

        # ---- ODE step ----
        new_state = solve_step(
            state=state_obj,
            params=params_step,
            inputs=inputs,
            t_start=t_start,
            t_end=t_end,
            h_ode=h_ode,
            inhib_flag=inhib_flag,
            dist_flag=dist_flag,
            viscosity_flag=vis_flag,
            disturbances=(
                x["distMuP"], x["distMuX"], x["distcs"], x["distcoil"],
                x["distabc"], x["distPAA"], x["distTcin"], x["distO_2in"],
            ),
            solver_type=solver_type,
            ode_rtol=ode_rtol,
            ode_atol=ode_atol,
        )
        new_state_arr = new_state.to_array()

        # ---- Update carry ----
        new_pH_H = new_state_arr[StateIndex.pH_H]
        new_T    = new_state_arr[StateIndex.T]
        new_muX  = new_state_arr[StateIndex.mu_X_calc]

        new_pH_H_hist = jnp.array([new_pH_H, pH_H_hist[0], pH_H_hist[1]])
        new_T_hist    = jnp.array([new_T,    T_hist[0],    T_hist[1]])
        # Circular buffer: O(1) write; temporal order restored at read via jnp.roll
        new_muX_buf = muX_buf.at[muX_ptr].set(new_muX)
        new_muX_ptr = (muX_ptr + 1) % MUX_HISTORY_LENGTH

        new_carry = (
            new_state_arr,
            mux_max,
            new_pH_H_hist,
            new_T_hist,
            Fc, Fh, Fb, Fa,
            new_muX_buf,
            new_muX_ptr,
            k + 1,
        )

        # ---- Output row ----
        # Pack: state(33) + control(12) + fault_ref(1) = 46 values
        output = jnp.concatenate([
            new_state_arr,                               # 0:33  state
            jnp.array([Fg, 100.0, Fs, Foil, Fa, Fb,     # 33:45 controls
                        Fc, Fh, Fw, Fpaa, pressure,
                        F_discharge]),
            jnp.array([fault_ref]),                       # 45    fault_ref
        ])

        return new_carry, output

    return jax.lax.scan(scan_body, carry, xs)


# Single-batch JIT wrapper (existing behavior)
@functools.partial(jax.jit, static_argnames=["inhib_flag", "dist_flag", "vis_flag", "solver_type"])
def _run_scan(carry, xs, params, h, h_ode, pH_sp, T_sp,
          inhib_flag, dist_flag, vis_flag, solver_type, ode_rtol, ode_atol):
    """JIT-compiled single-batch scan. Module-level for cache reuse."""
    return _scan_core(carry, xs, params, h, h_ode, pH_sp, T_sp,
              inhib_flag, dist_flag, vis_flag, solver_type, ode_rtol, ode_atol)


# Multi-batch vmap wrapper
# in_axes: carry(0), xs(0), params(0) are batched; scalars are broadcast(None)
@functools.partial(jax.jit, static_argnames=["inhib_flag", "dist_flag", "vis_flag", "solver_type"])
def _run_scan_batched(carry, xs, params, h, h_ode, pH_sp, T_sp,
                      inhib_flag, dist_flag, vis_flag, solver_type, ode_rtol, ode_atol):
    """JIT-compiled vmapped scan over B batches.

    Args have leading batch dimension B on carry, xs, params.
    Scalars (h, h_ode, pH_sp, T_sp) are broadcast.
    Returns (final_carry, outputs) with leading B dimension.
    """
    vmapped = jax.vmap(
        functools.partial(
            _scan_core,
            inhib_flag=inhib_flag,
            dist_flag=dist_flag,
            vis_flag=vis_flag,
            solver_type=solver_type,
            ode_rtol=ode_rtol,
            ode_atol=ode_atol,
        ),
        in_axes=(0, 0, 0, None, None, None, None),  # carry, xs, params, h, h_ode, pH_sp, T_sp
    )
    return vmapped(carry, xs, params, h, h_ode, pH_sp, T_sp)


# ============================================================
# Gas-phase rate calculations
# ============================================================

def compute_our_cer(Fg, O2, CO2outgas):
    """Compute OUR and CER from aeration rate and off-gas fractions.

    Args:
        Fg: Aeration rate [m³/h or L/h — consistent units]
        O2: O2 off-gas fraction (fraction, not %)
        CO2outgas: CO2 off-gas [%]

    Returns:
        Tuple of (OUR, CER)
    """
    OUR = (O2_MW * Fg / MOLAR_VOLUME_STP) * (
        O2_INLET_FRACTION - O2 * (N2_INLET_FRACTION / (1 - O2 - CO2outgas / 100.0 + 1e-10))
    )
    CER = (CO2_MW * Fg / MOLAR_VOLUME_STP) * (
        CER_SCALING_FACTOR * CO2outgas / 100.0 * (
            N2_INLET_FRACTION / (1 - O2_INLET_FRACTION - CO2outgas / 100.0 + 1e-10) - CER_OFFSET
        )
    )
    return OUR, CER


# ============================================================
# BatchData assembly (construct directly, no mutations)
# ============================================================

def _ch(name: str, unit: str, y, t) -> Channel:
    """Create a Channel with given arrays."""
    return Channel(name=name, y_unit=unit, y=jnp.asarray(y), t=jnp.asarray(t))


def _assemble_batch_data(outputs, t_vec, N, h, ctrl_flags):
    """Build BatchData directly from scan outputs. No mutations."""
    st   = np.asarray(outputs[:, :33])
    ctrl = np.asarray(outputs[:, 33:])
    tv   = np.asarray(t_vec)

    X_total = st[:, 11] + st[:, 12] + st[:, 13] + st[:, 14]

    # OUR / CER
    Fg_arr, O2_arr, CO2_arr = ctrl[:, 0], st[:, 2], st[:, 27]
    OUR, CER = compute_our_cer(Fg_arr, O2_arr, CO2_arr)

    # Offline measurements
    Off_m, Off_d = ctrl_flags.Off_line_m, ctrl_flags.Off_line_delay
    P_off   = np.full(N, np.nan)
    X_off   = np.full(N, np.nan)
    PAA_off = np.full(N, np.nan)
    NH3_off = np.full(N, np.nan)
    Vis_off = np.full(N, np.nan)
    for idx in range(N):
        kk = idx + 1
        t_val = float(tv[idx])
        if (abs(t_val % Off_m) < h / 2.0 or kk == 1 or kk == N) and kk > Off_d:
            d = Off_d
            if idx - d >= 0:
                P_off[idx]   = st[idx - d, 3]
                X_off[idx]   = X_total[idx - d]
                PAA_off[idx] = st[idx - d, 29]
                NH3_off[idx] = st[idx - d, 30]
                Vis_off[idx] = st[idx - d, 9]

    return BatchData(
        # Manipulated variables
        Fg=_ch("Aeration rate", "L/h", ctrl[:, 0], tv),
        RPM=_ch("Agitator RPM", "RPM", ctrl[:, 1], tv),
        Fs=_ch("Sugar feed rate", "L/h", ctrl[:, 2], tv),
        Foil=_ch("Oil flow rate", "L/h", ctrl[:, 3], tv),
        Fa=_ch("Acid flow rate", "L/h", ctrl[:, 4], tv),
        Fb=_ch("Base flow rate", "L/h", ctrl[:, 5], tv),
        Fc=_ch("Cooling water flow rate", "L/h", ctrl[:, 6], tv),
        Fh=_ch("Heating water flow rate", "L/h", ctrl[:, 7], tv),
        Fw=_ch("Water injection rate", "L/h", ctrl[:, 8], tv),
        Fpaa=_ch("PAA flow rate", "L/h", ctrl[:, 9], tv),
        pressure=_ch("Air head pressure", "bar", ctrl[:, 10], tv),
        Fremoved=_ch("Discharge rate", "L/h", ctrl[:, 11], tv),
        # Primary states
        S=_ch("Substrate concentration", "g/L", st[:, 0], tv),
        DO2=_ch("Dissolved oxygen", "mg/L", st[:, 1], tv),
        X=_ch("Biomass concentration", "g/L", X_total, tv),
        P=_ch("Penicillin concentration", "g/L", st[:, 3], tv),
        V=_ch("Vessel volume", "L", st[:, 4], tv),
        Wt=_ch("Vessel weight", "kg", st[:, 5], tv),
        pH=_ch("pH", "pH", st[:, 6], tv),
        T=_ch("Temperature", "K", st[:, 7], tv),
        Q=_ch("Generated heat", "kJ", st[:, 8] / 1000.0, tv),
        Viscosity=_ch("Viscosity", "cP", st[:, 9], tv),
        Culture_age=_ch("Culture age", "h", st[:, 10], tv),
        # Biomass regions
        a0=_ch("Biomass A0 (growing)", "g/L", st[:, 11], tv),
        a1=_ch("Biomass A1 (non-growing)", "g/L", st[:, 12], tv),
        a3=_ch("Biomass A3 (degenerated)", "g/L", st[:, 13], tv),
        a4=_ch("Biomass A4 (autolysed)", "g/L", st[:, 14], tv),
        # Vacuoles
        n0=_ch("Vacuole n0", "-", st[:, 15], tv),
        n1=_ch("Vacuole n1", "-", st[:, 16], tv),
        n2=_ch("Vacuole n2", "-", st[:, 17], tv),
        n3=_ch("Vacuole n3", "-", st[:, 18], tv),
        n4=_ch("Vacuole n4", "-", st[:, 19], tv),
        n5=_ch("Vacuole n5", "-", st[:, 20], tv),
        n6=_ch("Vacuole n6", "-", st[:, 21], tv),
        n7=_ch("Vacuole n7", "-", st[:, 22], tv),
        n8=_ch("Vacuole n8", "-", st[:, 23], tv),
        n9=_ch("Vacuole n9", "-", st[:, 24], tv),
        nm=_ch("Vacuole nm", "-", st[:, 25], tv),
        phi0=_ch("Mean vacuole volume", "-", st[:, 26], tv),
        # Gas phase
        O2=_ch("O2 off-gas", "%", st[:, 2], tv),
        CO2outgas=_ch("CO2 off-gas", "%", st[:, 27], tv),
        CO2_d=_ch("Dissolved CO2", "mg/L", st[:, 28], tv),
        OUR=_ch("Oxygen uptake rate", "g/min", OUR, tv),
        CER=_ch("Carbon evolution rate", "g/h", CER, tv),
        # Additional states
        PAA=_ch("PAA concentration", "mg/L", st[:, 29], tv),
        NH3=_ch("Nitrogen concentration", "mg/L", st[:, 30], tv),
        mu_P_calc=_ch("Penicillin growth rate", "1/h", st[:, 31], tv),
        mu_X_calc=_ch("Biomass growth rate", "1/h", st[:, 32], tv),
        # Reference channels
        Fault_ref=_ch("Fault reference", "-", ctrl[:, 12], tv),
        Control_ref=_ch("Control reference", "-", np.full(N, float(ctrl_flags.PRBS)), tv),
        Batch_ref=_ch("Batch reference", "-", np.full(N, float(ctrl_flags.Batch_Num)), tv),
        # Offline measurements
        P_offline=_ch("Offline penicillin", "g/L", P_off, tv),
        X_offline=_ch("Offline biomass", "g/L", X_off, tv),
        PAA_offline=_ch("Offline PAA", "mg/L", PAA_off, tv),
        NH3_offline=_ch("Offline NH3", "mg/L", NH3_off, tv),
        Viscosity_offline=_ch("Offline viscosity", "cP", Vis_off, tv),
    )


# ============================================================
# Carry / xs preparation (shared by single-batch and vmap paths)
# ============================================================

def _prepare_scan_inputs(x0, h, T, params, ctrl_flags, disturbances):
    """Build carry, xs, and t_ends for a single batch.

    Returns (carry_init, xs, t_ends, N, h_ode).
    """
    N = int(T / h)
    h_ode = h / ODE_SUBSTEPS

    recipes = _precompute_all_recipes(N)
    faults  = _precompute_fault_arrays(N, ctrl_flags.Faults)

    _dist_names = ["distMuP", "distMuX", "distcs", "distcoil", "distabc", "distPAA", "distTcin", "distO_2in"]
    if disturbances is not None:
        dist_xs = {
            name: jnp.asarray(getattr(disturbances, name)[1:N + 1])
            for name in _dist_names
        }
    else:
        dist_xs = {name: jnp.zeros(N) for name in _dist_names}

    t_all    = jnp.arange(0, T + h, h)
    t_starts = t_all[:N]
    t_ends   = t_all[1:N + 1]

    xs = {
        "t_start":  t_starts,
        "t_end":    t_ends,
        **dist_xs,
        "Fs_sp":          jnp.array(recipes["Fs"]),
        "Fg_sp":          jnp.array(recipes["Fg"]),
        "Foil_sp":        jnp.array(recipes["Foil"]),
        "pressure_sp":    jnp.array(recipes["pressure"]),
        "F_discharge_sp": jnp.array(recipes["F_discharge"]),
        "Fw_sp":          jnp.array(recipes["Fw"]),
        "Fpaa_sp":        jnp.array(recipes["Fpaa"]),
        "Fg_fault_active":       jnp.array(faults["Fg_active"], dtype=jnp.bool_),
        "Fg_fault_value":        jnp.array(faults["Fg_value"]),
        "pressure_fault_active": jnp.array(faults["pressure_active"], dtype=jnp.bool_),
        "pressure_fault_value":  jnp.array(faults["pressure_value"]),
        "Fs_fault_active":       jnp.array(faults["Fs_active"], dtype=jnp.bool_),
        "Fs_fault_value":        jnp.array(faults["Fs_value"]),
        "Fb_fault_active":       jnp.array(faults["Fb_active"], dtype=jnp.bool_),
        "Fb_fault_value":        jnp.array(faults["Fb_value"]),
        "Fc_fault_active":       jnp.array(faults["Fc_active"], dtype=jnp.bool_),
        "Fc_fault_value":        jnp.array(faults["Fc_value"]),
        "T_error":               jnp.array(faults["T_error"]),
        "pH_error":              jnp.array(faults["pH_error"]),
        "fault_flag":            jnp.array(faults["fault_flag"], dtype=jnp.bool_),
    }

    state = SimulationState.from_initial_conditions(x0)
    state_arr = state.to_array()

    pH_H_init = state_arr[StateIndex.pH_H]
    T_init    = state_arr[StateIndex.T]

    carry_init = (
        state_arr,
        jnp.array(params.mux_max),
        jnp.array([pH_H_init, pH_H_init, pH_H_init]),
        jnp.array([T_init, T_init, T_init]),
        jnp.array(1e-4),
        jnp.array(1e-4),
        jnp.array(0.0),
        jnp.array(0.0),
        jnp.zeros(MUX_HISTORY_LENGTH),   # muX circular buffer
        jnp.array(0, dtype=jnp.int32),   # muX write pointer
        jnp.array(1, dtype=jnp.int32),   # step counter k
    )

    return carry_init, xs, t_ends, N, h_ode


# ============================================================
# Main simulation
# ============================================================

def indpensim(
    x0: InitialConditions,
    h: float,
    T: float,
    params: ModelParameters,
    ctrl_flags: ControlFlags,
    disturbances: Optional[DisturbanceArrays] = None,
    controller: Optional[Callable] = None,
    solver: str = "dopri5",
    ode_rtol: float = ODE_RTOL,
    ode_atol: float = ODE_ATOL,
) -> BatchData:
    """Main simulation function.

    Uses jax.lax.scan for the timestep loop. Falls back to a Python
    loop if a custom controller is provided.
    """
    if controller is not None:
        return _indpensim_python_loop(
            x0, h, T, params, ctrl_flags, disturbances, controller, solver,
            ode_rtol=ode_rtol, ode_atol=ode_atol,
        )

    carry_init, xs, t_ends, N, h_ode = _prepare_scan_inputs(
        x0, h, T, params, ctrl_flags, disturbances,
    )

    final_carry, outputs = _run_scan(
        carry_init, xs, params,
        jnp.array(h), jnp.array(h_ode),
        jnp.array(ctrl_flags.pH_sp), jnp.array(ctrl_flags.T_sp),
        inhib_flag=ctrl_flags.Inhib, dist_flag=ctrl_flags.Dis,
        vis_flag=ctrl_flags.Vis, solver_type=solver,
        ode_rtol=jnp.array(ode_rtol), ode_atol=jnp.array(ode_atol),
    )

    return _assemble_batch_data(outputs, t_ends, N, h, ctrl_flags)


# ============================================================
# Legacy Python-loop version (for custom controllers)
# ============================================================

def _indpensim_python_loop(
    x0: InitialConditions,
    h: float,
    T: float,
    params: ModelParameters,
    ctrl_flags: ControlFlags,
    disturbances: Optional[DisturbanceArrays] = None,
    controller: Optional[Callable] = None,
    solver: str = "dopri5",
    ode_rtol: float = ODE_RTOL,
    ode_atol: float = ODE_ATOL,
) -> BatchData:
    """Python-loop simulation for custom controllers."""
    if controller is None:
        controller = _default_controller_legacy

    N = int(T / h)
    h_ode = h / ODE_SUBSTEPS
    t = jnp.arange(0, T + h, h)

    batch = BatchData.create(h, T)
    state = SimulationState.from_initial_conditions(x0)

    if solver == "rk4":
        step_fn = lambda **kw: solve_step_rk4(n_sub_steps=ODE_SUBSTEPS, **kw)
    elif solver == "euler":
        step_fn = lambda **kw: solve_step_euler(n_sub_steps=ODE_SUBSTEPS, **kw)
    elif solver in ["dopri5", "tsit5", "kvaerno5"]:
        step_fn = lambda **kw: solve_step(solver_type=solver, **kw)
    else:
        step_fn = lambda **kw: solve_step_rk4(n_sub_steps=ODE_SUBSTEPS, **kw)

    step_fn_jitted = jax.jit(step_fn, static_argnames=["inhib_flag", "dist_flag", "viscosity_flag"])

    if disturbances is not None:
        dist_np = {k: np.array(v) for k, v in zip(
            ["distMuP", "distMuX", "distcs", "distcoil", "distabc", "distPAA", "distTcin", "distO_2in"],
            disturbances,
        )}
    else:
        dist_np = None

    for k in range(1, N + 1):
        if k % 100 == 0:
            print(f"{k}/{N}", flush=True)

        if k == 1:
            batch = _update_channel(batch, "S", 0, float(state.S), 0.0)
            batch = _update_channel(batch, "DO2", 0, float(state.DO2), 0.0)
            batch = _update_channel(batch, "X", 0, float(state.a0 + state.a1 + state.a3 + state.a4), 0.0)
            batch = _update_channel(batch, "P", 0, float(state.P), 0.0)
            batch = _update_channel(batch, "V", 0, float(state.V), 0.0)
            batch = _update_channel(batch, "pH", 0, float(state.pH_H), 0.0)
            batch = _update_channel(batch, "T", 0, float(state.T), 0.0)
            batch = _update_channel(batch, "Fc", 0, 1e-4, 0.0)
            batch = _update_channel(batch, "Fh", 0, 1e-4, 0.0)
            batch = _update_channel(batch, "Fa", 0, 0.0, 0.0)
            batch = _update_channel(batch, "Fb", 0, 0.0, 0.0)

        if dist_np is not None:
            dist = tuple(float(dist_np[n][k]) for n in
                         ["distMuP", "distMuX", "distcs", "distcoil", "distabc", "distPAA", "distTcin", "distO_2in"])
        else:
            dist = (0.0,) * 8

        inputs, batch = controller(batch, k, h, T, ctrl_flags, disturbances)

        if (ctrl_flags.Inhib in (1, 2)) and k > 65:
            mu_X_history = batch.mu_X_calc.y[k - 66: k - 1]
            diffs = np.diff(mu_X_history)
            if int(np.sum(diffs < 0)) >= 63:
                params = eqx.tree_at(lambda p: p.mux_max, params, float(batch.mu_X_calc.y[k - 2]) * 5.0)

        state = eqx.tree_at(lambda s: s.mu_P_calc, state, jnp.array(0.0))
        state = eqx.tree_at(lambda s: s.mu_X_calc, state, jnp.array(0.0))

        state = step_fn_jitted(
            state=state, params=params, inputs=inputs,
            t_start=float(t[k - 1]), t_end=float(t[k]), h_ode=h_ode,
            inhib_flag=ctrl_flags.Inhib, dist_flag=ctrl_flags.Dis,
            viscosity_flag=ctrl_flags.Vis, disturbances=dist,
            ode_rtol=ode_rtol, ode_atol=ode_atol,
        )

        idx = k - 1
        t_val = float(t[k])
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
        batch = _update_channel(batch, "S", idx, float(state.S), t_val)
        batch = _update_channel(batch, "DO2", idx, float(state.DO2), t_val)
        batch = _update_channel(batch, "O2", idx, float(state.O2), t_val)
        batch = _update_channel(batch, "P", idx, float(state.P), t_val)
        batch = _update_channel(batch, "V", idx, float(state.V), t_val)
        batch = _update_channel(batch, "Wt", idx, float(state.Wt), t_val)
        batch = _update_channel(batch, "pH", idx, float(state.pH_H), t_val)
        batch = _update_channel(batch, "T", idx, float(state.T), t_val)
        batch = _update_channel(batch, "Q", idx, float(state.Q) / 1000.0, t_val)
        batch = _update_channel(batch, "Viscosity", idx, float(state.viscosity), t_val)
        batch = _update_channel(batch, "Culture_age", idx, float(state.culture_age), t_val)
        batch = _update_channel(batch, "a0", idx, float(state.a0), t_val)
        batch = _update_channel(batch, "a1", idx, float(state.a1), t_val)
        batch = _update_channel(batch, "a3", idx, float(state.a3), t_val)
        batch = _update_channel(batch, "a4", idx, float(state.a4), t_val)
        batch = _update_channel(batch, "X", idx, float(state.a0 + state.a1 + state.a3 + state.a4), t_val)
        for _ni in range(10):
            batch = _update_channel(batch, f"n{_ni}", idx, float(state.n[_ni]), t_val)
        batch = _update_channel(batch, "nm", idx, float(state.nm), t_val)
        batch = _update_channel(batch, "phi0", idx, float(state.phi0), t_val)
        batch = _update_channel(batch, "CO2outgas", idx, float(state.CO2outgas), t_val)
        batch = _update_channel(batch, "CO2_d", idx, float(state.CO2_d), t_val)
        batch = _update_channel(batch, "PAA", idx, float(state.PAA), t_val)
        batch = _update_channel(batch, "NH3", idx, float(state.NH3), t_val)
        batch = _update_channel(batch, "mu_P_calc", idx, float(state.mu_P_calc), t_val)
        batch = _update_channel(batch, "mu_X_calc", idx, float(state.mu_X_calc), t_val)

        Fg_v = inputs.Fg
        O2_v = float(state.O2)
        CO2_v = float(state.CO2outgas)
        OUR, CER = compute_our_cer(Fg_v, O2_v, CO2_v)
        batch = _update_channel(batch, "OUR", idx, OUR, t_val)
        batch = _update_channel(batch, "CER", idx, CER, t_val)
        batch = _update_channel(batch, "Fault_ref", idx, float(inputs.Fault_ref), t_val)
        batch = _update_channel(batch, "Control_ref", idx, float(ctrl_flags.PRBS), t_val)
        batch = _update_channel(batch, "Batch_ref", idx, float(ctrl_flags.Batch_Num), t_val)

        Off_m = ctrl_flags.Off_line_m
        Off_d = ctrl_flags.Off_line_delay
        if (abs(t_val % Off_m) < h / 2.0 or k == 1 or k == N) and k > Off_d:
            d = Off_d
            batch = _update_channel(batch, "P_offline", idx, float(batch.P.y[idx - d]), t_val)
            batch = _update_channel(batch, "X_offline", idx, float(batch.X.y[idx - d]), t_val)
            batch = _update_channel(batch, "PAA_offline", idx, float(batch.PAA.y[idx - d]), t_val)
            batch = _update_channel(batch, "NH3_offline", idx, float(batch.NH3.y[idx - d]), t_val)
            batch = _update_channel(batch, "Viscosity_offline", idx, float(batch.Viscosity.y[idx - d]), t_val)
        else:
            for ch_name in ["P_offline", "X_offline", "PAA_offline", "NH3_offline", "Viscosity_offline"]:
                batch = _update_channel(batch, ch_name, idx, float("nan"), t_val)

    return batch


def _default_controller_legacy(batch, k, h, T, ctrl_flags, disturbances=None):
    """Legacy default controller with Python branching."""
    sbc = get_sbc_inputs(k)
    Fs, Fg, Foil = sbc["Fs"], sbc["Fg"], sbc["Foil"]
    pressure, F_discharge = sbc["pressure"], sbc["F_discharge"]
    Fw, Fpaa = sbc["Fw"], sbc["Fpaa"]

    pH_sp = ctrl_flags.pH_sp
    if k <= 2:
        ph = pH_H_to_pH(batch.pH.y[0])
        ph_err = pH_sp - ph
        ph_err1 = ph_err
        ph1 = ph; ph2 = ph
    else:
        ph = pH_H_to_pH(batch.pH.y[k - 2])
        ph1 = pH_H_to_pH(batch.pH.y[k - 3])
        ph2 = pH_H_to_pH(batch.pH.y[k - 4]) if k > 3 else ph1
        ph_err = pH_sp - ph
        ph_err1 = pH_sp - ph1

    if ph_err >= -PH_DEADBAND:
        Fb = pid_controller(_prev(batch, "Fb", k), float(ph_err), float(ph_err1),
                            float(ph), float(ph1), float(ph2),
                            0, PH_BASE_U_MAX, PH_BASE_KP, PH_BASE_TI, PH_BASE_TD, h)
        Fa = 0.0
    elif ph_err <= -PH_DEADBAND:
        Fa = pid_controller(_prev(batch, "Fa", k), float(ph_err), float(ph_err1),
                            float(ph), float(ph1), float(ph2),
                            0, PH_ACID_U_MAX, PH_ACID_KP, PH_ACID_TI, PH_ACID_TD, h)
        Fb = _prev(batch, "Fb", k) * 0.5
    else:
        Fa = 0.0; Fb = 0.0

    T_sp = ctrl_flags.T_sp
    if k <= 2:
        te = T_sp - float(batch.T.y[0]); te1 = te
        tmp = float(batch.T.y[0]); tmp1 = tmp; tmp2 = tmp
    else:
        te = T_sp - float(batch.T.y[k - 2]); te1 = T_sp - float(batch.T.y[k - 3])
        tmp = float(batch.T.y[k - 2]); tmp1 = float(batch.T.y[k - 3])
        tmp2 = float(batch.T.y[k - 4]) if k > 3 else tmp1

    if te <= TEMP_DEADBAND:
        Fc = pid_controller(_prev(batch, "Fc", k), float(te), float(te1), tmp, tmp1, tmp2,
                            0, TEMP_U_MAX, TEMP_COOL_KP, TEMP_COOL_TI, TEMP_COOL_TD, h)
        Fh = _prev(batch, "Fh", k) * 0.1
    else:
        Fh = pid_controller(_prev(batch, "Fc", k), float(te), float(te1), tmp, tmp1, tmp2,
                            0, TEMP_U_MAX, TEMP_HEAT_KP, TEMP_HEAT_TI, TEMP_HEAT_TD, h)
        Fc = _prev(batch, "Fc", k) * 0.3

    Fc = max(Fc, FLOW_MIN); Fh = max(Fh, FLOW_MIN)
    Fg, pressure, Fs, Fb, Fc, T_err, pH_err_s, fault = apply_faults(
        k, ctrl_flags.Faults, Fg, pressure, Fs, Fb, Fc)

    inputs = ControlInputs(
        Fg=Fg, RPM=100.0, Fs=Fs, Foil=Foil, Fa=Fa, Fb=Fb, Fc=Fc, Fh=Fh,
        Fw=Fw, Fpaa=Fpaa, pressure=pressure, viscosity=4.0,
        Fremoved=F_discharge, NH3_shots=0.0, Fault_ref=1 if fault else 0)
    return inputs, batch


# ============================================================
# Utilities
# ============================================================

def _update_channel(batch, name, idx, y_val, t_val):
    ch = getattr(batch, name)
    new_y = ch.y.at[idx].set(y_val)
    new_t = ch.t.at[idx].set(t_val)
    new_ch = eqx.tree_at(lambda c: (c.y, c.t), ch, (new_y, new_t))
    return eqx.tree_at(lambda b: getattr(b, name), batch, new_ch)


def _prev(batch, name, k):
    return float(getattr(batch, name).y[0] if k == 1 else getattr(batch, name).y[k - 2])


def compute_batch_statistics(batch: BatchData, h: float) -> BatchStatistics:
    """Compute batch production statistics."""
    P_harvested_during = float(jnp.sum(batch.Fremoved.y * batch.P.y) * h)
    P_end = float(batch.V.y[-1] * batch.P.y[-1])
    P_total = P_end - P_harvested_during
    batch_length = float(batch.V.t[-1])
    return BatchStatistics(
        penicillin_harvested_during_batch=P_harvested_during,
        penicillin_harvested_end_of_batch=P_end,
        penicillin_yield_total=P_total,
        batch_length=batch_length,
    )
