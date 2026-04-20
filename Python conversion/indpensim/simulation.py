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
)
from indpensim.core.parameters import ModelParameters
from indpensim.core.solver import solve_step, solve_step_rk4, solve_step_euler
from indpensim.disturbances.generator import DisturbanceArrays
from indpensim.control.pid import pid_controller
from indpensim.control.sbc import get_sbc_inputs, DEFAULT_RECIPES
from indpensim.control.faults import apply_faults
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
from indpensim.analytics.raman import raman_step, WAVENUMBER_MAX
from indpensim.analytics.pls import pls_step


# ============================================================
# Pre-computation helpers (pure Python, run before scan)
# ============================================================

def _precompute_recipe_array(recipe_dict: Dict, N: int) -> np.ndarray:
    """Convert a recipe dict {step: value} to array of shape (N,).

    For step k (1-indexed), the setpoint is the value at the highest
    recipe key <= k (matching MATLAB fctrl_indpensim.m recipe lookup).
    """
    sorted_keys = sorted(recipe_dict.keys())
    arr = np.empty(N)
    for k in range(1, N + 1):
        val = recipe_dict[sorted_keys[-1]]
        for t in sorted_keys:
            if k <= t:
                val = recipe_dict[t]
                break
        arr[k - 1] = val
    return arr


def _precompute_all_recipes(N: int) -> Dict[str, np.ndarray]:
    """Pre-compute all SBC recipe setpoints as numpy arrays of shape (N,)."""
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
                if k <= 200:
                    T_error[idx] = 0.0
                elif k <= 800:
                    T_error[idx] = 0.4 * (k - 200) / 600.0
                else:
                    T_error[idx] = 0.4
                fault_flag[idx] = T_error[idx] > 0

        if fault_type == 8:
            for k in range(1, N + 1):
                idx = k - 1
                if k <= 200:
                    pH_error[idx] = 0.0
                elif k <= 800:
                    pH_error[idx] = 0.1 * (k - 200) / 600.0
                else:
                    pH_error[idx] = 0.1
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

def _scan_core(carry, xs, params, h, h_ode, pH_sp, T_sp, T,
               inhib_flag, dist_flag, vis_flag, solver_type, raman_enabled):
    """Core scan logic. Not JIT'd directly — wrapped by _run_scan and _run_scan_batched.

    `raman_enabled` is a static Python bool: when True, per-step Raman spectra
    and PLS PAA predictions are computed; when False, zero placeholders are
    emitted (the raman/pls ops are DCE'd from the JIT graph).
    """

    def scan_body(carry, x):
        (state_arr, mux_max, pH_H_hist, T_hist,
         Fc_prev, Fh_prev, Fb_prev, Fa_prev,
         muX_hist, k,
         raman_key, prev_spec, paa_pred_1, paa_pred_2) = carry

        t_start = x["t_start"]
        t_end   = x["t_end"]
        dist    = x["dist"]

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
        ph_0 = -jnp.log10(jnp.maximum(pH_H_hist[0], 1e-14))
        ph_1 = -jnp.log10(jnp.maximum(pH_H_hist[1], 1e-14))
        ph_2 = -jnp.log10(jnp.maximum(pH_H_hist[2], 1e-14))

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
        muX_diffs = jnp.diff(muX_hist)
        n_declining = jnp.sum(muX_diffs < 0)
        should_reduce = (k > 65) & (n_declining >= 63)
        mux_max = jnp.where(should_reduce, muX_hist[-2] * 5.0, mux_max)

        # ---- Reset mu_P_calc / mu_X_calc to 0 ----
        state_arr_step = state_arr.at[31].set(0.0)
        state_arr_step = state_arr_step.at[32].set(0.0)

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
            disturbances=(dist[0], dist[1], dist[2], dist[3],
                          dist[4], dist[5], dist[6], dist[7]),
            solver_type=solver_type,
        )
        new_state_arr = new_state.to_array()

        # ---- Update carry ----
        new_pH_H = new_state_arr[6]
        new_T    = new_state_arr[7]
        new_muX  = new_state_arr[32]

        new_pH_H_hist = jnp.array([new_pH_H, pH_H_hist[0], pH_H_hist[1]])
        new_T_hist    = jnp.array([new_T,    T_hist[0],    T_hist[1]])
        new_muX_hist  = jnp.roll(muX_hist, -1).at[-1].set(new_muX)

        # ---- Raman analytics (conditional on raman_enabled static flag) ----
        # scan-index convention: i = k - 1 (MATLAB k is 1-indexed)
        i = k - 1
        if raman_enabled:
            raman_key_new, sub = jr.split(raman_key)

            # Extract state vars needed by raman_step
            P_val   = new_state_arr[3]
            X_total = new_state_arr[11] + new_state_arr[12] + new_state_arr[13] + new_state_arr[14]
            Visc    = new_state_arr[9]
            S_val   = new_state_arr[0]
            PAA_val = new_state_arr[29]

            spec_computed = raman_step(
                sub, P=P_val, X=X_total, viscosity=Visc,
                S=S_val, PAA=PAA_val, k=k, h=h, T=T,
            )
            spec_i = jnp.where(
                i >= 10,
                spec_computed,
                jnp.zeros(WAVENUMBER_MAX, dtype=jnp.float64),
            )

            # PLS step: uses prev_spec (spec_{i-1}); MATLAB j = k-1 lag
            paa_raw = jnp.where(i >= 11, pls_step(prev_spec), jnp.array(0.0, dtype=jnp.float64))
            paa_ma  = (paa_pred_2 + paa_pred_1 + paa_raw) / 3.0
            paa_pred_i = jnp.where(i >= 21, paa_ma, paa_raw)
        else:
            raman_key_new = raman_key
            spec_i = jnp.zeros(WAVENUMBER_MAX, dtype=jnp.float64)
            paa_pred_i = jnp.array(0.0, dtype=jnp.float64)

        new_carry = (
            new_state_arr,
            mux_max,
            new_pH_H_hist,
            new_T_hist,
            Fc, Fh, Fb, Fa,
            new_muX_hist,
            k + 1,
            raman_key_new,
            spec_i,          # prev_spec for next step
            paa_pred_i,      # paa_pred_1 (most recent) for next step
            paa_pred_1,      # paa_pred_2 (two back) for next step
        )

        # ---- Output tuple ----
        # Element 0: state(33) + control(12) + fault_ref(1) = 46 values
        # Element 1: Raman spectrum (2200,)
        # Element 2: PLS PAA prediction scalar
        state_ctrl_output = jnp.concatenate([
            new_state_arr,                               # 0:33  state
            jnp.array([Fg, 100.0, Fs, Foil, Fa, Fb,     # 33:45 controls
                        Fc, Fh, Fw, Fpaa, pressure,
                        F_discharge]),
            jnp.array([fault_ref]),                       # 45    fault_ref
        ])

        return new_carry, (state_ctrl_output, spec_i, paa_pred_i)

    return jax.lax.scan(scan_body, carry, xs)


# Single-batch JIT wrapper (existing behavior)
@functools.partial(
    jax.jit,
    static_argnames=["inhib_flag", "dist_flag", "vis_flag", "solver_type", "raman_enabled"],
)
def _run_scan(carry, xs, params, h, h_ode, pH_sp, T_sp, T,
              inhib_flag, dist_flag, vis_flag, solver_type, raman_enabled):
    """JIT-compiled single-batch scan. Module-level for cache reuse."""
    return _scan_core(carry, xs, params, h, h_ode, pH_sp, T_sp, T,
                      inhib_flag, dist_flag, vis_flag, solver_type, raman_enabled)


# Multi-batch vmap wrapper
# in_axes: carry(0), xs(0), params(0) are batched; scalars are broadcast(None)
@functools.partial(
    jax.jit,
    static_argnames=["inhib_flag", "dist_flag", "vis_flag", "solver_type", "raman_enabled"],
)
def _run_scan_batched(carry, xs, params, h, h_ode, pH_sp, T_sp, T,
                      inhib_flag, dist_flag, vis_flag, solver_type, raman_enabled):
    """JIT-compiled vmapped scan over B batches.

    Args have leading batch dimension B on carry, xs, params.
    Scalars (h, h_ode, pH_sp, T_sp, T) are broadcast.
    Returns (final_carry, outputs) with leading B dimension.
    """
    vmapped = jax.vmap(
        functools.partial(
            _scan_core,
            inhib_flag=inhib_flag,
            dist_flag=dist_flag,
            vis_flag=vis_flag,
            solver_type=solver_type,
            raman_enabled=raman_enabled,
        ),
        # carry, xs, params, h, h_ode, pH_sp, T_sp, T
        in_axes=(0, 0, 0, None, None, None, None, None),
    )
    return vmapped(carry, xs, params, h, h_ode, pH_sp, T_sp, T)


# ============================================================
# BatchData assembly (construct directly, no mutations)
# ============================================================

def _ch(name: str, unit: str, y, t) -> Channel:
    """Create a Channel with given arrays."""
    return Channel(name=name, y_unit=unit, y=jnp.asarray(y), t=jnp.asarray(t))


def _assemble_batch_data(outputs, t_vec, N, h, ctrl_flags):
    """Build BatchData directly from scan outputs. No mutations.

    `outputs` is a 3-tuple: (state_ctrl_arr[N,46], raman_spec[N,2200], paa_pred[N]).
    """
    state_ctrl_arr, raman_spec_arr, paa_pred_arr = outputs
    st   = np.asarray(state_ctrl_arr[:, :33])
    ctrl = np.asarray(state_ctrl_arr[:, 33:])
    tv   = np.asarray(t_vec)

    X_total = st[:, 11] + st[:, 12] + st[:, 13] + st[:, 14]

    # OUR / CER
    Fg_arr, O2_arr, CO2_arr = ctrl[:, 0], st[:, 2], st[:, 27]
    OUR = (32 * Fg_arr / 22.4) * (
        O2_INLET_FRACTION - O2_arr * (0.7902 / (1 - O2_arr - CO2_arr / 100.0 + 1e-10))
    )
    CER = (44 * Fg_arr / 22.4) * (
        0.65 * CO2_arr / 100.0 * (0.7902 / (1 - O2_INLET_FRACTION - CO2_arr / 100.0 + 1e-10) - 0.033)
    )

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
        # Raman analytics
        Raman_Spec=_ch("Raman spectrum", "intensity", raman_spec_arr, tv),
        PAA_pred=_ch("Predicted PAA (PLS)", "mg/L", paa_pred_arr, tv),
    )


# ============================================================
# Carry / xs preparation (shared by single-batch and vmap paths)
# ============================================================

def _prepare_scan_inputs(x0, h, T, params, ctrl_flags, disturbances, raman_key=None):
    """Build carry, xs, and t_ends for a single batch.

    `raman_key` is the jr.PRNGKey seed for the Raman noise random walk.
    If None, defaults to a fixed zero key (no-regression with pre-Raman code).

    Returns (carry_init, xs, t_ends, N, h_ode).
    """
    N = int(T / h)
    h_ode = h / ODE_SUBSTEPS

    recipes = _precompute_all_recipes(N)
    faults  = _precompute_fault_arrays(N, ctrl_flags.Faults)

    if disturbances is not None:
        dist_arr = jnp.stack([
            disturbances.distMuP[1:N + 1],
            disturbances.distMuX[1:N + 1],
            disturbances.distcs[1:N + 1],
            disturbances.distcoil[1:N + 1],
            disturbances.distabc[1:N + 1],
            disturbances.distPAA[1:N + 1],
            disturbances.distTcin[1:N + 1],
            disturbances.distO_2in[1:N + 1],
        ], axis=1)
    else:
        dist_arr = jnp.zeros((N, 8))

    t_all    = jnp.arange(0, T + h, h)
    t_starts = t_all[:N]
    t_ends   = t_all[1:N + 1]

    xs = {
        "t_start":  t_starts,
        "t_end":    t_ends,
        "dist":     dist_arr,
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

    pH_H_init = state_arr[6]
    T_init    = state_arr[7]

    if raman_key is None:
        raman_key = jr.PRNGKey(0)

    carry_init = (
        state_arr,
        jnp.array(params.mux_max),
        jnp.array([pH_H_init, pH_H_init, pH_H_init]),
        jnp.array([T_init, T_init, T_init]),
        jnp.array(1e-4),
        jnp.array(1e-4),
        jnp.array(0.0),
        jnp.array(0.0),
        jnp.zeros(66),
        jnp.array(1, dtype=jnp.int32),
        raman_key,
        jnp.zeros(WAVENUMBER_MAX, dtype=jnp.float64),  # prev_spec
        jnp.array(0.0, dtype=jnp.float64),             # paa_pred_1 (i-1)
        jnp.array(0.0, dtype=jnp.float64),             # paa_pred_2 (i-2)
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
    raman_key: Optional[jr.PRNGKey] = None,
    raman_enabled: bool = False,
) -> BatchData:
    """Main simulation function.

    Uses jax.lax.scan for the timestep loop. Falls back to a Python
    loop if a custom controller is provided.

    If `raman_enabled` is True, each step computes a synthetic Raman spectrum
    (stored in BatchData.Raman_Spec) and a PLS-regressed PAA prediction
    (stored in BatchData.PAA_pred). When False, those channels are zero-filled
    and the Raman/PLS ops are DCE'd from the JIT graph.
    """
    if controller is not None:
        return _indpensim_python_loop(
            x0, h, T, params, ctrl_flags, disturbances, controller, solver,
        )

    carry_init, xs, t_ends, N, h_ode = _prepare_scan_inputs(
        x0, h, T, params, ctrl_flags, disturbances, raman_key=raman_key,
    )

    final_carry, outputs = _run_scan(
        carry_init, xs, params,
        jnp.array(h), jnp.array(h_ode),
        jnp.array(ctrl_flags.pH_sp), jnp.array(ctrl_flags.T_sp),
        jnp.array(T),
        inhib_flag=ctrl_flags.Inhib, dist_flag=ctrl_flags.Dis,
        vis_flag=ctrl_flags.Vis, solver_type=solver,
        raman_enabled=raman_enabled,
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
        OUR = (32 * Fg_v / 22.4) * (O2_INLET_FRACTION - O2_v * (0.7902 / (1 - O2_v - CO2_v / 100.0 + 1e-10)))
        CER = (44 * Fg_v / 22.4) * (0.65 * CO2_v / 100.0 * (0.7902 / (1 - O2_INLET_FRACTION - CO2_v / 100.0 + 1e-10) - 0.033))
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
        ph_err = pH_sp - (-jnp.log10(batch.pH.y[0]))
        ph_err1 = ph_err
        ph = -jnp.log10(batch.pH.y[0])
        ph1 = ph; ph2 = ph
    else:
        ph_err = pH_sp - (-jnp.log10(batch.pH.y[k - 2]))
        ph_err1 = pH_sp - (-jnp.log10(batch.pH.y[k - 3]))
        ph = -jnp.log10(batch.pH.y[k - 2])
        ph1 = -jnp.log10(batch.pH.y[k - 3])
        ph2 = -jnp.log10(batch.pH.y[k - 4]) if k > 3 else ph1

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
