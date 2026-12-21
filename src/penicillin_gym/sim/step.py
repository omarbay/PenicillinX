"""JIT-traceable single-step contract for IndPenSim.

This module is the single source of truth for what one IndPenSim step does.
All callers (whole-batch scan, FermentationEnv host loop, CIRL-Pensim RL
kernel) build the same StepInputs pytree and read the same StepperState
pytree.

NO host-side concerns live here: no Python lists, no dicts, no booleans,
no random sampling. Everything is JIT-traceable.
"""
from __future__ import annotations
from typing import NamedTuple, Optional
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx

from penicillin_gym.sim.core.types import (
    SimulationState,
    ControlInputs,
    StateIndex,
)
from penicillin_gym.sim.core.parameters import ModelParameters
from penicillin_gym.sim.core.solver import solve_step
from penicillin_gym.sim.core.chemistry import pH_H_to_pH
from penicillin_gym.sim.control.pid import pid_controller
from penicillin_gym.sim.constants import (
    MUX_HISTORY_LENGTH,
    MUX_REDUCTION_STEP_THRESHOLD,
    MUX_DECLINING_COUNT_THRESHOLD,
    PAA_PI_SETPOINT,
    PAA_PI_KP,
    PAA_PI_TI,
    PAA_PI_TD,
    PAA_PI_HOLDOFF_H,
    PAA_PI_FPAA_MIN,
    PAA_PI_FPAA_MAX,
    PAA_PI_D_DELAY_STEPS,
    PH_DEADBAND,
    PH_BASE_U_MAX,
    PH_ACID_U_MAX,
    TEMP_DEADBAND,
    TEMP_U_MAX,
    FLOW_MIN,
    DEFAULT_RPM,
    DEFAULT_VISCOSITY,
)
from penicillin_gym.sim.sensors.raman import WAVENUMBER_MAX, raman_step
from penicillin_gym.sim.sensors.pls import pls_step

# How the pH PID builds its previous-error term.
#   "matlab"    reproduce fctrl_indpensim.m:45 exactly, setpoint omitted
#   "corrected" the consistent form, pH_sp - pH(k-2)
PH_PID_MODES = ("matlab", "corrected")
# Default chosen by measurement against tests/oracle_data.mat, not by
# preference: "matlab" wins 20 of 21 error metrics across S, P, X, V, DO2, T
# and pH. pH mean relative error 2.05e-4 -> 3.70e-7, volume RMSE 22.4 L ->
# 0.21 L. The port's "correction" was a real departure from the benchmark.
DEFAULT_PH_PID_MODE = "matlab"


class PIDLoopGains(NamedTuple):
    Kp: jax.Array
    Ti: jax.Array
    Td: jax.Array


class PIDGains(NamedTuple):
    pH_base: PIDLoopGains
    pH_acid: PIDLoopGains
    T_cool:  PIDLoopGains
    T_heat:  PIDLoopGains


class FaultOverrides(NamedTuple):
    """Per-step fault override values + per-channel apply masks."""
    Fg:        jax.Array
    Fg_mask:   jax.Array
    pressure:  jax.Array
    pressure_mask: jax.Array
    Fs:        jax.Array
    Fs_mask:   jax.Array
    Fb:        jax.Array
    Fb_mask:   jax.Array
    Fc:        jax.Array
    Fc_mask:   jax.Array
    T_error:   jax.Array
    T_error_mask: jax.Array
    pH_error:  jax.Array
    pH_error_mask: jax.Array
    fault_ref: jax.Array


class Disturbances(NamedTuple):
    distMuP:   jax.Array
    distMuX:   jax.Array
    distcs:    jax.Array
    distcoil:  jax.Array
    distabc:   jax.Array
    distPAA:   jax.Array
    distTcin:  jax.Array
    distO_2in: jax.Array


class PAAPIConfig(NamedTuple):
    setpoint:      jax.Array
    kp:            jax.Array
    ti:            jax.Array
    td:            jax.Array
    holdoff_h:     jax.Array
    error_source:  jax.Array  # int32: 0=predicted, 1=true
    d_source:      jax.Array
    d_delay_steps: jax.Array


class StepInputs(NamedTuple):
    Fs:        jax.Array
    Fg:        jax.Array
    Foil:      jax.Array
    Fpaa_sbc:  jax.Array
    Fw:        jax.Array
    pressure:  jax.Array
    Fremoved:  jax.Array
    pH_sp:     jax.Array
    T_sp:      jax.Array
    pid_gains: PIDGains
    paa_pi:    PAAPIConfig
    faults:    FaultOverrides
    disturbances: Disturbances
    t_start:   jax.Array
    t_end:     jax.Array


class StepperState(eqx.Module):
    """All state that persists between IndPenSim steps. Pure JAX pytree."""
    state:           SimulationState
    params:          ModelParameters
    pH_H_hist:       jax.Array
    T_hist:          jax.Array
    Fc_prev:         jax.Array
    Fh_prev:         jax.Array
    Fb_prev:         jax.Array
    Fa_prev:         jax.Array
    muX_buf:         jax.Array
    muX_ptr:         jax.Array
    PAA_pred_hist:   jax.Array
    PAA_true_hist:   jax.Array
    raman_key:       jax.Array
    prev_raman_spec: jax.Array
    k:               jax.Array


def no_faults() -> FaultOverrides:
    z = jnp.float32(0.0); F = jnp.bool_(False)
    return FaultOverrides(
        Fg=z, Fg_mask=F, pressure=z, pressure_mask=F,
        Fs=z, Fs_mask=F, Fb=z, Fb_mask=F, Fc=z, Fc_mask=F,
        T_error=z, T_error_mask=F, pH_error=z, pH_error_mask=F,
        fault_ref=z,
    )

def zero_disturbances() -> Disturbances:
    z = jnp.float32(0.0)
    return Disturbances(distMuP=z, distMuX=z, distcs=z, distcoil=z,
                        distabc=z, distPAA=z, distTcin=z, distO_2in=z)

def default_paa_pi_config() -> PAAPIConfig:
    """IndPenSim paper PAA-PI defaults sourced from constants.py.

    Values match what the existing scan_body uses via constants.py:
      PAA_PI_SETPOINT=1250.0, PAA_PI_KP=0.1, PAA_PI_TI=0.5,
      PAA_PI_TD=0.0, PAA_PI_HOLDOFF_H=25.0, PAA_PI_D_DELAY_STEPS=1.

    error_source=0 (predicted) is the paper-faithful default per the
    PAA PI controller documentation.
    """
    return PAAPIConfig(
        setpoint=jnp.float32(PAA_PI_SETPOINT),
        kp=jnp.float32(PAA_PI_KP),
        ti=jnp.float32(PAA_PI_TI),
        td=jnp.float32(PAA_PI_TD),
        holdoff_h=jnp.float32(PAA_PI_HOLDOFF_H),
        error_source=jnp.int32(0),
        d_source=jnp.int32(0),
        d_delay_steps=jnp.int32(PAA_PI_D_DELAY_STEPS),
    )


def init_stepper(
    state0: SimulationState,
    params: ModelParameters,
    *,
    raman_enabled: bool,
    raman_key: Optional[jax.Array] = None,
) -> StepperState:
    """Pure pytree builder. Caller provides raman_key when raman_enabled=True.

    Random IC sampling and PRNG seeding live in api.create_stepper (host-side).
    """
    # Match the dtype of the simulation state (typically the JAX default
    # float, which flips between f32 and f64 with jax_enable_x64). This is
    # what scan_body's carry uses (no dtype pinning), so step() must too,
    # otherwise Gate 1 parity breaks when x64 is enabled.
    fdtype = state0.to_array().dtype
    z      = jnp.asarray(0.0, dtype=fdtype)
    spec_n = WAVENUMBER_MAX if raman_enabled else 0
    key    = raman_key if raman_key is not None else jnp.zeros(2, dtype=jnp.uint32)
    # Mirror prepare_scan_inputs (simulation.py:724-740) so init_stepper
    # produces a StepperState equivalent to scan_body's carry_init. PID
    # history is seeded with the initial pH/T (so first-step PID errors are
    # ~0 instead of pH_sp - 0); cooling/heating "previous" flows start at
    # 1e-4 (MATLAB convention); k = 1 (MATLAB 1-indexed).
    state_arr = state0.to_array()
    pH_H_init = state_arr[StateIndex.pH_H].astype(fdtype)
    T_init    = state_arr[StateIndex.T].astype(fdtype)
    flow_init = jnp.asarray(1e-4, dtype=fdtype)
    return StepperState(
        state=state0,
        params=params,
        pH_H_hist=jnp.array([pH_H_init, pH_H_init, pH_H_init], dtype=fdtype),
        T_hist=jnp.array([T_init, T_init, T_init], dtype=fdtype),
        Fc_prev=flow_init, Fh_prev=flow_init, Fb_prev=z, Fa_prev=z,
        muX_buf=jnp.zeros(MUX_HISTORY_LENGTH, dtype=fdtype),
        muX_ptr=jnp.int32(0),
        PAA_pred_hist=jnp.zeros(4, dtype=fdtype),
        PAA_true_hist=jnp.zeros(4, dtype=fdtype),
        raman_key=key,
        prev_raman_spec=jnp.zeros(spec_n, dtype=fdtype),
        k=jnp.int32(1),
    )


# ============================================================
# JIT-traceable single step
# ============================================================

def _compute_paa_pi_fpaa(
    *,
    t_now: jax.Array,
    h: jax.Array,
    fpaa_sbc: jax.Array,
    fpaa_prev: jax.Array,
    paa_pred_hist: jax.Array,
    paa_true_hist: jax.Array,
    config: PAAPIConfig,
) -> jax.Array:
    """JIT-friendly inline PAA-PI controller (mirrors paa_pi.compute_fpaa).

    paa_pi.compute_fpaa branches on Python strings (config.error_source ==
    "predicted") which is incompatible with our int32-encoded PAAPIConfig.
    This re-expresses the same logic using jnp.where on int32 flags.

    History buffers are (k-1, k-2, k-3, k-4); slot 0 is most recent.
    """
    # error_source: 0=predicted, 1=true
    pv_err_pred0 = paa_pred_hist[0]
    pv_err_pred1 = paa_pred_hist[1]
    pv_err_true0 = paa_true_hist[0]
    pv_err_true1 = paa_true_hist[1]
    use_pred_err = config.error_source == jnp.int32(0)
    pv_err0 = jnp.where(use_pred_err, pv_err_pred0, pv_err_true0)
    pv_err1 = jnp.where(use_pred_err, pv_err_pred1, pv_err_true1)

    err = config.setpoint - pv_err0
    err_prev = config.setpoint - pv_err1

    # d_source: 0=predicted, 1=true. d_delay_steps in {0, 1}.
    use_pred_d = config.d_source == jnp.int32(0)
    d_pred0 = paa_pred_hist[0]; d_pred1 = paa_pred_hist[1]; d_pred2 = paa_pred_hist[2]
    d_pred3 = paa_pred_hist[3]
    d_true0 = paa_true_hist[0]; d_true1 = paa_true_hist[1]; d_true2 = paa_true_hist[2]
    d_true3 = paa_true_hist[3]
    use_d1 = config.d_delay_steps == jnp.int32(1)
    yk_pred  = jnp.where(use_d1, d_pred1, d_pred0)
    yk1_pred = jnp.where(use_d1, d_pred2, d_pred1)
    yk2_pred = jnp.where(use_d1, d_pred3, d_pred2)
    yk_true  = jnp.where(use_d1, d_true1, d_true0)
    yk1_true = jnp.where(use_d1, d_true2, d_true1)
    yk2_true = jnp.where(use_d1, d_true3, d_true2)
    yk  = jnp.where(use_pred_d, yk_pred,  yk_true)
    yk1 = jnp.where(use_pred_d, yk1_pred, yk1_true)
    yk2 = jnp.where(use_pred_d, yk2_pred, yk2_true)

    u = pid_controller(
        uk1=fpaa_prev,
        ek=err,
        ek1=err_prev,
        yk=yk,
        yk1=yk1,
        yk2=yk2,
        u_min=PAA_PI_FPAA_MIN,
        u_max=PAA_PI_FPAA_MAX,
        Kp=config.kp,
        Ti=config.ti,
        Td=config.td,
        h=h,
    )
    return jnp.where(t_now < config.holdoff_h, fpaa_sbc, u)


def step(
    stepper: StepperState,
    inputs: StepInputs,
    params: ModelParameters,
    *,
    inhib_flag: int,
    dist_flag: int,
    vis_flag: int,
    solver_type: str,
    raman_enabled: bool,
    ode_rtol: float,
    ode_atol: float,
    ph_pid_mode: str = DEFAULT_PH_PID_MODE,
) -> StepperState:
    """Advance one IndPenSim step. Pure, JIT-traceable.

    Direct port of `_scan_core.scan_body` (sim/simulation.py:174) reading
    from `StepInputs` / writing to `StepperState`, plus the PAA-PI overlay
    + PAA history rolling that the host-side `step_simulation` (api.py)
    layers on top of the scan logic.

    Order of operations:
      1. PID outputs Fb/Fa (pH base/acid) and Fc/Fh (T cool/heat)
      2. Faults overlay (Fg, pressure, Fs, Fb, Fc) via per-channel masks
      3. mu_X decline protection (gated by inhib_flag in {1,2})
      4. ODE solve via solve_step
      5. Roll pH_H_hist, T_hist
      6. Roll PAA_true_hist; PAA-PI controller may override Fpaa
      7. Raman + PLS (if raman_enabled): predict spectra, run PLS,
         roll PAA_pred_hist with predicted PAA. Otherwise pass-through.
      8. k = stepper.k + 1
    """
    h = inputs.t_end - inputs.t_start

    # ---- Recipe setpoints (already resolved upstream from SBC into StepInputs) ----
    Fs       = inputs.Fs
    Fg       = inputs.Fg
    Foil     = inputs.Foil
    pressure = inputs.pressure
    F_discharge = inputs.Fremoved
    Fw       = inputs.Fw
    Fpaa_sbc = inputs.Fpaa_sbc

    pH_sp = inputs.pH_sp
    T_sp  = inputs.T_sp
    pid   = inputs.pid_gains

    pH_H_hist = stepper.pH_H_hist
    T_hist    = stepper.T_hist
    k         = stepper.k

    # ---- pH Controller ----
    ph_0 = pH_H_to_pH(pH_H_hist[0])
    ph_1 = pH_H_to_pH(pH_H_hist[1])
    ph_2 = pH_H_to_pH(pH_H_hist[2])

    ph  = ph_0
    ph1 = jnp.where(k <= 2, ph_0, ph_1)
    ph2 = jnp.where(k <= 2, ph_0, jnp.where(k <= 3, ph_1, ph_2))
    # Sensor drift faults 7 and 8 bias what the controller *reads*, so the
    # error is offset before the PID sees it, exactly as MATLAB does
    # (fctrl_indpensim.m:41-45 for pH, :106-110 for temperature). Both values
    # are zero unless fault 8 / fault 7 is selected, so this is a no-op
    # otherwise and needs no branch.
    pH_error = inputs.faults.pH_error
    T_error = inputs.faults.T_error

    ph_err  = pH_sp - ph + pH_error
    # MATLAB fctrl_indpensim.m:45 writes ph_err1 without the setpoint:
    #     ph_err1 = -(-log(X.pH.y(k-2))/log(10)) + pH_sensor_error
    # while ph_err on :44 does include pH_sp. "matlab" reproduces that
    # asymmetry; "corrected" uses the consistent form. See PH_PID_MODES.
    if ph_pid_mode == "matlab":
        ph_err1 = jnp.where(k <= 2, ph_err, -ph1 + pH_error)
    elif ph_pid_mode == "corrected":
        ph_err1 = jnp.where(k <= 2, ph_err, pH_sp - ph1 + pH_error)
    else:
        raise ValueError(
            f"Unknown ph_pid_mode {ph_pid_mode!r}. Use one of "
            f"{', '.join(PH_PID_MODES)}."
        )

    Fb_base = pid_controller(
        stepper.Fb_prev, ph_err, ph_err1, ph, ph1, ph2,
        0, PH_BASE_U_MAX,
        pid.pH_base.Kp, pid.pH_base.Ti, pid.pH_base.Td, h,
    )
    Fa_acid = pid_controller(
        stepper.Fa_prev, ph_err, ph_err1, ph, ph1, ph2,
        0, PH_ACID_U_MAX,
        pid.pH_acid.Kp, pid.pH_acid.Ti, pid.pH_acid.Td, h,
    )

    need_base = ph_err >= -PH_DEADBAND
    need_acid = ph_err <= -PH_DEADBAND

    Fb = jnp.where(need_base, Fb_base, jnp.where(need_acid, stepper.Fb_prev * 0.5, 0.0))
    Fa = jnp.where(need_base, 0.0,     jnp.where(need_acid, Fa_acid, 0.0))

    # ---- Temperature Controller ----
    temp  = T_hist[0]
    temp1 = jnp.where(k <= 2, T_hist[0], T_hist[1])
    temp2 = jnp.where(k <= 2, T_hist[0], jnp.where(k <= 3, T_hist[1], T_hist[2]))
    temp_err  = T_sp - temp + T_error
    temp_err1 = jnp.where(k <= 2, temp_err, T_sp - temp1 + T_error)

    Fc_cool = pid_controller(
        stepper.Fc_prev, temp_err, temp_err1, temp, temp1, temp2,
        0, TEMP_U_MAX,
        pid.T_cool.Kp, pid.T_cool.Ti, pid.T_cool.Td, h,
    )
    # MATLAB bug/feature: heating PID uses Fc_prev, not Fh_prev
    Fh_heat = pid_controller(
        stepper.Fc_prev, temp_err, temp_err1, temp, temp1, temp2,
        0, TEMP_U_MAX,
        pid.T_heat.Kp, pid.T_heat.Ti, pid.T_heat.Td, h,
    )

    need_cool = temp_err <= TEMP_DEADBAND
    Fc = jnp.where(need_cool, Fc_cool, stepper.Fc_prev * 0.3)
    Fh = jnp.where(need_cool, stepper.Fh_prev * 0.1, Fh_heat)
    Fc = jnp.maximum(Fc, FLOW_MIN)
    Fh = jnp.maximum(Fh, FLOW_MIN)

    # ---- Faults ----
    faults = inputs.faults
    Fg       = jnp.where(faults.Fg_mask,       faults.Fg,       Fg)
    pressure = jnp.where(faults.pressure_mask, faults.pressure, pressure)
    Fs       = jnp.where(faults.Fs_mask,       faults.Fs,       Fs)
    Fb       = jnp.where(faults.Fb_mask,       faults.Fb,       Fb)
    Fc       = jnp.where(faults.Fc_mask,       faults.Fc,       Fc)
    fault_ref = faults.fault_ref

    # ---- mu_X decline protection ----
    # `inhib_flag` is static (compile-time), so the Python branch is fine.
    mux_max = stepper.params.mux_max
    if inhib_flag in (1, 2):
        muX_hist = jnp.roll(stepper.muX_buf, -stepper.muX_ptr)
        muX_diffs = jnp.diff(muX_hist)
        n_declining = jnp.sum(muX_diffs < 0)
        should_reduce = (k > MUX_REDUCTION_STEP_THRESHOLD) & (
            n_declining >= MUX_DECLINING_COUNT_THRESHOLD
        )
        mux_max = jnp.where(should_reduce, muX_hist[-1] * 5.0, mux_max)

    # ---- Reset mu_P_calc / mu_X_calc to 0 ----
    state_arr = stepper.state.to_array()
    state_arr = state_arr.at[StateIndex.mu_P_calc].set(0.0)
    state_arr = state_arr.at[StateIndex.mu_X_calc].set(0.0)

    # ---- Override mux_max in params ----
    params_step = eqx.tree_at(lambda p: p.mux_max, params, mux_max)

    # ---- PAA-PI overlay (pre-ODE; api.py:1282-1300). Uses pre-rolled
    # (previous step's) PAA history buffers. ----
    Fpaa_applied = _compute_paa_pi_fpaa(
        t_now=inputs.t_end, h=h,
        fpaa_sbc=Fpaa_sbc,
        fpaa_prev=Fpaa_sbc,  # No Fpaa_prev field in StepperState (YAGNI;
                             # PI is gated off until t_now >= holdoff_h
                             # which by default is 25h, well past startup).
        paa_pred_hist=stepper.PAA_pred_hist,
        paa_true_hist=stepper.PAA_true_hist,
        config=inputs.paa_pi,
    )

    # ---- Build ControlInputs ----
    ctrl_inputs = ControlInputs(
        Fg=Fg, RPM=DEFAULT_RPM, Fs=Fs, Foil=Foil, Fa=Fa, Fb=Fb,
        Fc=Fc, Fh=Fh, Fw=Fw, Fpaa=Fpaa_applied, pressure=pressure,
        viscosity=DEFAULT_VISCOSITY, Fremoved=F_discharge, NH3_shots=0.0,
        Fault_ref=fault_ref,
    )

    # ---- ODE step ----
    state_obj = SimulationState.from_array(state_arr)
    dist = inputs.disturbances
    new_state = solve_step(
        state=state_obj,
        params=params_step,
        inputs=ctrl_inputs,
        t_start=inputs.t_start,
        t_end=inputs.t_end,
        h_ode=h / 20.0,  # ODE_SUBSTEPS = 20 (constants.py)
        inhib_flag=inhib_flag,
        dist_flag=dist_flag,
        viscosity_flag=vis_flag,
        disturbances=(
            dist.distMuP, dist.distMuX, dist.distcs, dist.distcoil,
            dist.distabc, dist.distPAA, dist.distTcin, dist.distO_2in,
        ),
        solver_type=solver_type,
        ode_rtol=ode_rtol,
        ode_atol=ode_atol,
    )
    new_state_arr = new_state.to_array()

    # ---- Roll pH_H, T history (newest at index 0, scan-body convention) ----
    new_pH_H = new_state_arr[StateIndex.pH_H]
    new_T    = new_state_arr[StateIndex.T]
    new_muX  = new_state_arr[StateIndex.mu_X_calc]
    new_pH_H_hist = jnp.array([new_pH_H, pH_H_hist[0], pH_H_hist[1]])
    new_T_hist    = jnp.array([new_T,    T_hist[0],    T_hist[1]])

    # ---- mu_X circular buffer write ----
    new_muX_buf = stepper.muX_buf.at[stepper.muX_ptr].set(new_muX)
    new_muX_ptr = (stepper.muX_ptr + 1) % MUX_HISTORY_LENGTH

    # ---- Roll PAA_true_hist (post-ODE; api.py:1392-1397) ----
    new_PAA_true = new_state_arr[StateIndex.PAA]
    new_PAA_true_hist = jnp.array([
        new_PAA_true,
        stepper.PAA_true_hist[0],
        stepper.PAA_true_hist[1],
        stepper.PAA_true_hist[2],
    ])

    # ---- Raman + PLS (conditional on static raman_enabled flag) ----
    if raman_enabled:
        new_raman_key, sub = jr.split(stepper.raman_key)
        P_val   = new_state_arr[StateIndex.P]
        X_total = (new_state_arr[StateIndex.a0] + new_state_arr[StateIndex.a1]
                   + new_state_arr[StateIndex.a3] + new_state_arr[StateIndex.a4])
        Visc    = new_state_arr[StateIndex.viscosity]
        S_val   = new_state_arr[StateIndex.S]
        PAA_val = new_state_arr[StateIndex.PAA]

        spec_computed = raman_step(
            sub, P=P_val, X=X_total, viscosity=Visc,
            S=S_val, PAA=PAA_val, k=k, h=h, T=new_state_arr[StateIndex.T],
        )
        i = k - 1
        spec_now = jnp.where(
            i >= 10, spec_computed,
            jnp.zeros(WAVENUMBER_MAX, dtype=spec_computed.dtype),
        )

        # PLS uses prev_raman_spec (j = k-1 lag); MA filter for i >= 21 (scan_body
        # convention; i = k - 1 since k is MATLAB 1-indexed).
        paa_raw = pls_step(stepper.prev_raman_spec)
        paa_ma  = (paa_raw + stepper.PAA_pred_hist[0] + stepper.PAA_pred_hist[1]) / 3.0
        paa_filtered = jnp.where(k > 21, paa_ma, paa_raw)
        paa_pred_now = jnp.where(i >= 11, paa_filtered, jnp.array(0.0, dtype=paa_filtered.dtype))
    else:
        new_raman_key = stepper.raman_key
        spec_now = stepper.prev_raman_spec  # length-0 carries through
        paa_pred_now = jnp.float32(0.0)

    new_PAA_pred_hist = jnp.array([
        paa_pred_now.astype(stepper.PAA_pred_hist.dtype),
        stepper.PAA_pred_hist[0],
        stepper.PAA_pred_hist[1],
        stepper.PAA_pred_hist[2],
    ])

    # ---- Build new stepper ----
    return StepperState(
        state=new_state,
        params=eqx.tree_at(lambda p: p.mux_max, stepper.params, mux_max),
        pH_H_hist=new_pH_H_hist.astype(stepper.pH_H_hist.dtype),
        T_hist=new_T_hist.astype(stepper.T_hist.dtype),
        Fc_prev=Fc.astype(stepper.Fc_prev.dtype),
        Fh_prev=Fh.astype(stepper.Fh_prev.dtype),
        Fb_prev=Fb.astype(stepper.Fb_prev.dtype),
        Fa_prev=Fa.astype(stepper.Fa_prev.dtype),
        muX_buf=new_muX_buf.astype(stepper.muX_buf.dtype),
        muX_ptr=new_muX_ptr.astype(stepper.muX_ptr.dtype),
        PAA_pred_hist=new_PAA_pred_hist,
        PAA_true_hist=new_PAA_true_hist.astype(stepper.PAA_true_hist.dtype),
        raman_key=new_raman_key,
        prev_raman_spec=spec_now.astype(stepper.prev_raman_spec.dtype) if raman_enabled else stepper.prev_raman_spec,
        k=stepper.k + jnp.int32(1),
    )
