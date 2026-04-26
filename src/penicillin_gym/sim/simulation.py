"""Main simulation orchestration for IndPenSim.

Port of MATLAB indpensim.m main loop.
Uses jax.lax.scan for the timestep loop so the entire simulation
is JIT-compiled and vmap-able.
"""

from __future__ import annotations

import functools
from typing import Callable, Dict, Optional
import numpy as np
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
from jaxtyping import Array, Float

from penicillin_gym.sim.core.types import (
    InitialConditions,
    ControlFlags,
    SimulationState,
    ControlInputs,
    BatchData,
    BatchStatistics,
    Channel,
    StateIndex,
    ControlOutputIndex,
)
from penicillin_gym.sim.core.parameters import ModelParameters
from penicillin_gym.sim.core.solver import solve_step
from penicillin_gym.sim.core.chemistry import pH_H_to_pH
from penicillin_gym.sim.disturbances.generator import DisturbanceArrays
from penicillin_gym.sim.control.pid import pid_controller
from penicillin_gym.sim.control.sbc import get_sbc_inputs, get_setpoint_from_recipe, DEFAULT_RECIPES
from penicillin_gym.sim.control.faults import apply_faults
from penicillin_gym.sim.constants import (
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
    OFFGAS_MIN_FRACTION,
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
    DEFAULT_RPM,
    DEFAULT_VISCOSITY,
)
from penicillin_gym.sim.sensors.raman import raman_step, WAVENUMBER_MAX
from penicillin_gym.sim.sensors.pls import pls_step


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
def precompute_all_recipes(N: int) -> Dict[str, np.ndarray]:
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


def precompute_fault_arrays(N: int, fault_type: int) -> Dict[str, np.ndarray]:
    """Pre-compute per-step fault overrides.

    Returns boolean active arrays and value arrays for Fg, pressure, Fs, Fb, Fc,
    plus T_error and pH_error arrays, and a combined fault_flag.
    """
    from penicillin_gym.sim.control.faults import _FAULT_WINDOWS

    names = ["Fg", "pressure", "Fs", "Fb", "Fc"]
    active = {n: np.zeros(N, dtype=bool) for n in names}
    value  = {n: np.zeros(N) for n in names}
    T_error  = np.zeros(N)
    pH_error = np.zeros(N)
    fault_flag = np.zeros(N, dtype=bool)

    if fault_type != 0:
        types_to_apply = range(1, 6) if fault_type == 6 else [fault_type]
        for ft in types_to_apply:
            if ft in _FAULT_WINDOWS:
                for var_name, windows in _FAULT_WINDOWS[ft].items():
                    for k_start, k_end, val in windows:
                        lo = max(k_start - 1, 0)
                        hi = min(k_end, N)
                        active[var_name][lo:hi] = True
                        value[var_name][lo:hi] = val
                        fault_flag[lo:hi] = True

        ks = np.arange(1, N + 1)

        if fault_type == 7:
            T_error = np.clip(
                FAULT_T_DRIFT_MAX * (ks - FAULT_RAMP_START_STEP) / FAULT_RAMP_SPAN,
                0.0,
                FAULT_T_DRIFT_MAX,
            )
            fault_flag |= T_error > 0

        if fault_type == 8:
            pH_error = np.clip(
                FAULT_PH_DRIFT_MAX * (ks - FAULT_RAMP_START_STEP) / FAULT_RAMP_SPAN,
                0.0,
                FAULT_PH_DRIFT_MAX,
            )
            fault_flag |= pH_error > 0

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
               inhib_flag, dist_flag, vis_flag, solver_type,
               raman_enabled, ode_rtol, ode_atol):
    """Core scan logic. Not JIT'd directly — wrapped by run_scan and run_scan_batched.

    `raman_enabled` is a static Python bool: when True, per-step Raman spectra
    and PLS PAA predictions are computed; when False, zero placeholders are
    emitted (the raman/pls ops are DCE'd from the JIT graph).

    `ode_rtol` / `ode_atol` are dynamic scalars forwarded to diffrax's PID
    step controller inside ``solve_step``.
    """

    def scan_body(carry, x):
        (state_arr, mux_max, pH_H_hist, T_hist,
         Fc_prev, Fh_prev, Fb_prev, Fa_prev,
         muX_buf, muX_ptr, k,
         raman_key, prev_spec, paa_pred_1, paa_pred_2) = carry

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
        # Mirrors MATLAB indpensim.m:182-201 (commit 4aea468). See
        # api._apply_mux_decline_protection for the full reference. The
        # eager (numpy) and JIT (jnp) paths share semantics: gated by
        # Inhib in {1, 2}, kick uses muX_hist[-1] (most-recent past value
        # = MATLAB X.mu_X_calc.y(k-1)).
        # `inhib_flag` is a static argname → Python branch is fine here.
        if inhib_flag in (1, 2):
            # Reconstruct temporal order from circular buffer (oldest at [0])
            muX_hist = jnp.roll(muX_buf, -muX_ptr)
            muX_diffs = jnp.diff(muX_hist)
            n_declining = jnp.sum(muX_diffs < 0)
            should_reduce = (k > MUX_REDUCTION_STEP_THRESHOLD) & (n_declining >= MUX_DECLINING_COUNT_THRESHOLD)
            mux_max = jnp.where(should_reduce, muX_hist[-1] * 5.0, mux_max)

        # ---- Reset mu_P_calc / mu_X_calc to 0 ----
        state_arr_step = state_arr.at[StateIndex.mu_P_calc].set(0.0)
        state_arr_step = state_arr_step.at[StateIndex.mu_X_calc].set(0.0)

        # ---- Override mux_max in params ----
        params_step = eqx.tree_at(lambda p: p.mux_max, params, mux_max)

        # ---- Build ControlInputs ----
        inputs = ControlInputs(
            Fg=Fg, RPM=DEFAULT_RPM, Fs=Fs, Foil=Foil, Fa=Fa, Fb=Fb,
            Fc=Fc, Fh=Fh, Fw=Fw, Fpaa=Fpaa, pressure=pressure,
            viscosity=DEFAULT_VISCOSITY, Fremoved=F_discharge, NH3_shots=0.0,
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
            new_muX_buf,
            new_muX_ptr,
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
            jnp.array([fault_ref]),                             # 45    fault_ref
        ])

        return new_carry, (state_ctrl_output, spec_i, paa_pred_i)

    return jax.lax.scan(scan_body, carry, xs)


# Single-batch JIT wrapper (existing behavior)
@functools.partial(
    jax.jit,
    static_argnames=["inhib_flag", "dist_flag", "vis_flag", "solver_type", "raman_enabled"],
)
def run_scan(carry, xs, params, h, h_ode, pH_sp, T_sp, T,
             inhib_flag, dist_flag, vis_flag, solver_type,
             raman_enabled, ode_rtol, ode_atol):
    """JIT-compiled single-batch scan. Module-level for cache reuse."""
    return _scan_core(carry, xs, params, h, h_ode, pH_sp, T_sp, T,
                      inhib_flag, dist_flag, vis_flag, solver_type,
                      raman_enabled, ode_rtol, ode_atol)


# Multi-batch vmap wrapper
# in_axes: carry(0), xs(0), params(0) are batched; scalars are broadcast(None)
@functools.partial(
    jax.jit,
    static_argnames=["inhib_flag", "dist_flag", "vis_flag", "solver_type", "raman_enabled"],
)
def run_scan_batched(carry, xs, params, h, h_ode, pH_sp, T_sp, T,
                     inhib_flag, dist_flag, vis_flag, solver_type,
                     raman_enabled, ode_rtol, ode_atol):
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
            ode_rtol=ode_rtol,
            ode_atol=ode_atol,
        ),
        # carry, xs, params, h, h_ode, pH_sp, T_sp, T
        in_axes=(0, 0, 0, None, None, None, None, None),
    )
    return vmapped(carry, xs, params, h, h_ode, pH_sp, T_sp, T)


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
        O2_INLET_FRACTION - O2 * (N2_INLET_FRACTION / jnp.maximum(1 - O2 - CO2outgas / 100.0, OFFGAS_MIN_FRACTION))
    )
    CER = (CO2_MW * Fg / MOLAR_VOLUME_STP) * (
        CER_SCALING_FACTOR * CO2outgas / 100.0 * (
            N2_INLET_FRACTION / jnp.maximum(1 - O2_INLET_FRACTION - CO2outgas / 100.0, OFFGAS_MIN_FRACTION) - CER_OFFSET
        )
    )
    return OUR, CER


# ============================================================
# BatchData assembly (construct directly, no mutations)
# ============================================================

def _ch(name: str, unit: str, y, t) -> Channel:
    """Create a Channel with given arrays."""
    return Channel(name=name, y_unit=unit, y=jnp.asarray(y), t=jnp.asarray(t))


def assemble_batch_data(outputs, t_vec, N, h, ctrl_flags):
    """Build BatchData directly from scan outputs. No mutations.

    `outputs` is a 3-tuple: (state_ctrl_arr[N,46], raman_spec[N,2200], paa_pred[N]).
    """
    state_ctrl_arr, raman_spec_arr, paa_pred_arr = outputs
    st   = np.asarray(state_ctrl_arr[:, :33])
    ctrl = np.asarray(state_ctrl_arr[:, 33:])
    tv   = np.asarray(t_vec)

    SI = StateIndex
    CI = ControlOutputIndex

    X_total = (
        st[:, SI.a0] + st[:, SI.a1] + st[:, SI.a3] + st[:, SI.a4]
    )

    # OUR / CER
    Fg_arr = ctrl[:, CI.Fg]
    O2_arr = st[:, SI.O2]
    CO2_arr = st[:, SI.CO2outgas]
    OUR, CER = compute_our_cer(Fg_arr, O2_arr, CO2_arr)

    # Offline measurements (vectorized)
    Off_m, Off_d = ctrl_flags.Off_line_m, ctrl_flags.Off_line_delay
    P_off   = np.full(N, np.nan)
    X_off   = np.full(N, np.nan)
    PAA_off = np.full(N, np.nan)
    NH3_off = np.full(N, np.nan)
    Vis_off = np.full(N, np.nan)
    kk = np.arange(1, N + 1)
    sample_mask = (
        (np.abs(tv % Off_m) < h / 2.0) | (kk == 1) | (kk == N)
    ) & (kk > Off_d)
    sample_idxs = np.where(sample_mask)[0]
    for idx in sample_idxs:
        src = idx - Off_d
        if src >= 0:
            P_off[idx]   = st[src, SI.P]
            X_off[idx]   = X_total[src]
            PAA_off[idx] = st[src, SI.PAA]
            NH3_off[idx] = st[src, SI.NH3]
            Vis_off[idx] = st[src, SI.viscosity]

    return BatchData(
        # Manipulated variables
        Fg=_ch("Aeration rate", "L/h", ctrl[:, CI.Fg], tv),
        RPM=_ch("Agitator RPM", "RPM", ctrl[:, CI.RPM], tv),
        Fs=_ch("Sugar feed rate", "L/h", ctrl[:, CI.Fs], tv),
        Foil=_ch("Oil flow rate", "L/h", ctrl[:, CI.Foil], tv),
        Fa=_ch("Acid flow rate", "L/h", ctrl[:, CI.Fa], tv),
        Fb=_ch("Base flow rate", "L/h", ctrl[:, CI.Fb], tv),
        Fc=_ch("Cooling water flow rate", "L/h", ctrl[:, CI.Fc], tv),
        Fh=_ch("Heating water flow rate", "L/h", ctrl[:, CI.Fh], tv),
        Fw=_ch("Water injection rate", "L/h", ctrl[:, CI.Fw], tv),
        Fpaa=_ch("PAA flow rate", "L/h", ctrl[:, CI.Fpaa], tv),
        pressure=_ch("Air head pressure", "bar", ctrl[:, CI.pressure], tv),
        Fremoved=_ch("Discharge rate", "L/h", ctrl[:, CI.F_discharge], tv),
        # Primary states
        S=_ch("Substrate concentration", "g/L", st[:, SI.S], tv),
        DO2=_ch("Dissolved oxygen", "mg/L", st[:, SI.DO2], tv),
        X=_ch("Biomass concentration", "g/L", X_total, tv),
        P=_ch("Penicillin concentration", "g/L", st[:, SI.P], tv),
        V=_ch("Vessel volume", "L", st[:, SI.V], tv),
        Wt=_ch("Vessel weight", "kg", st[:, SI.Wt], tv),
        pH=_ch("pH", "pH", pH_H_to_pH(st[:, SI.pH_H]), tv),
        T=_ch("Temperature", "K", st[:, SI.T], tv),
        Q=_ch("Generated heat", "kJ", st[:, SI.Q] / 1000.0, tv),
        Viscosity=_ch("Viscosity", "cP", st[:, SI.viscosity], tv),
        Culture_age=_ch("Culture age", "h", st[:, SI.culture_age], tv),
        # Biomass regions
        a0=_ch("Biomass A0 (growing)", "g/L", st[:, SI.a0], tv),
        a1=_ch("Biomass A1 (non-growing)", "g/L", st[:, SI.a1], tv),
        a3=_ch("Biomass A3 (degenerated)", "g/L", st[:, SI.a3], tv),
        a4=_ch("Biomass A4 (autolysed)", "g/L", st[:, SI.a4], tv),
        # Vacuoles
        n0=_ch("Vacuole n0", "-", st[:, SI.n0], tv),
        n1=_ch("Vacuole n1", "-", st[:, SI.n1], tv),
        n2=_ch("Vacuole n2", "-", st[:, SI.n2], tv),
        n3=_ch("Vacuole n3", "-", st[:, SI.n3], tv),
        n4=_ch("Vacuole n4", "-", st[:, SI.n4], tv),
        n5=_ch("Vacuole n5", "-", st[:, SI.n5], tv),
        n6=_ch("Vacuole n6", "-", st[:, SI.n6], tv),
        n7=_ch("Vacuole n7", "-", st[:, SI.n7], tv),
        n8=_ch("Vacuole n8", "-", st[:, SI.n8], tv),
        n9=_ch("Vacuole n9", "-", st[:, SI.n9], tv),
        nm=_ch("Vacuole nm", "-", st[:, SI.nm], tv),
        phi0=_ch("Mean vacuole volume", "-", st[:, SI.phi0], tv),
        # Gas phase
        O2=_ch("O2 off-gas", "%", st[:, SI.O2], tv),
        CO2outgas=_ch("CO2 off-gas", "%", st[:, SI.CO2outgas], tv),
        CO2_d=_ch("Dissolved CO2", "mg/L", st[:, SI.CO2_d], tv),
        OUR=_ch("Oxygen uptake rate", "g/min", OUR, tv),
        CER=_ch("Carbon evolution rate", "g/h", CER, tv),
        # Additional states
        PAA=_ch("PAA concentration", "mg/L", st[:, SI.PAA], tv),
        NH3=_ch("Nitrogen concentration", "mg/L", st[:, SI.NH3], tv),
        mu_P_calc=_ch("Penicillin growth rate", "1/h", st[:, SI.mu_P_calc], tv),
        mu_X_calc=_ch("Biomass growth rate", "1/h", st[:, SI.mu_X_calc], tv),
        # Reference channels
        Fault_ref=_ch("Fault reference", "-", ctrl[:, CI.fault_ref], tv),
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

def prepare_scan_inputs(x0, h, T, params, ctrl_flags, disturbances, raman_key=None):
    """Build carry, xs, and t_ends for a single batch.

    `raman_key` is the jr.PRNGKey seed for the Raman noise random walk.
    If None, defaults to a fixed zero key (no-regression with pre-Raman code).

    Returns (carry_init, xs, t_ends, N, h_ode).
    """
    N = int(T / h)
    h_ode = h / ODE_SUBSTEPS

    recipes = precompute_all_recipes(N)
    faults  = precompute_fault_arrays(N, ctrl_flags.Faults)

    dist_names = list(DisturbanceArrays._fields)
    if disturbances is not None:
        dist_xs = {
            name: jnp.asarray(getattr(disturbances, name)[1:N + 1])
            for name in dist_names
        }
    else:
        dist_xs = {name: jnp.zeros(N) for name in dist_names}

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
        jnp.zeros(MUX_HISTORY_LENGTH),   # muX circular buffer
        jnp.array(0, dtype=jnp.int32),   # muX write pointer
        jnp.array(1, dtype=jnp.int32),   # step counter k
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
    ode_rtol: float = ODE_RTOL,
    ode_atol: float = ODE_ATOL,
) -> BatchData:
    """Main simulation function.

    Uses jax.lax.scan for the timestep loop. Falls back to a Python
    loop if a custom controller is provided.

    If `raman_enabled` is True, each step computes a synthetic Raman spectrum
    (stored in BatchData.Raman_Spec) and a PLS-regressed PAA prediction
    (stored in BatchData.PAA_pred). When False, those channels are zero-filled
    and the Raman/PLS ops are DCE'd from the JIT graph.

    `ode_rtol` / `ode_atol` tune the adaptive-step controller in
    ``solve_step``. Defaults match MATLAB ode45 for parity.
    """
    if controller is not None:
        return _indpensim_python_loop(
            x0, h, T, params, ctrl_flags, disturbances, controller, solver,
        )

    carry_init, xs, t_ends, N, h_ode = prepare_scan_inputs(
        x0, h, T, params, ctrl_flags, disturbances, raman_key=raman_key,
    )

    final_carry, outputs = run_scan(
        carry_init, xs, params,
        jnp.array(h), jnp.array(h_ode),
        jnp.array(ctrl_flags.pH_sp), jnp.array(ctrl_flags.T_sp),
        jnp.array(T),
        inhib_flag=ctrl_flags.Inhib, dist_flag=ctrl_flags.Dis,
        vis_flag=ctrl_flags.Vis, solver_type=solver,
        raman_enabled=raman_enabled,
        ode_rtol=jnp.array(ode_rtol), ode_atol=jnp.array(ode_atol),
    )

    return assemble_batch_data(outputs, t_ends, N, h, ctrl_flags)


def compute_batch_statistics(batch: BatchData, h: float) -> BatchStatistics:
    """Compute batch production statistics."""
    # Fremoved is stored as negative (outflow convention from MATLAB).
    # Negate to get the positive mass of penicillin removed from the vessel.
    P_harvested_during = float(-jnp.sum(batch.Fremoved.y * batch.P.y) * h)
    P_end = float(batch.V.y[-1] * batch.P.y[-1])
    P_total = P_end + P_harvested_during
    batch_length = float(batch.V.t[-1])
    return BatchStatistics(
        penicillin_harvested_during_batch=P_harvested_during,
        penicillin_harvested_end_of_batch=P_end,
        penicillin_yield_total=P_total,
        batch_length=batch_length,
    )
