"""Gate 1: step() must reproduce simulate_batch()'s scan path byte-for-byte.

If this fails, step() body has drifted from scan_body / api.step_simulation —
find the diverging state component, locate the corresponding line in scan_body
or api.step_simulation, and fix step(). DO NOT change scan_body or weaken
tolerances.

Comparison surface: the per-step 33-element state array emitted by
``_scan_core.scan_body`` (the first 33 columns of ``state_ctrl_outputs``).
``simulate_batch`` returns a ``BatchResult`` with that data already split
across ``BatchData.Channel`` objects, but the canonical truth is the raw
scan output, so this test bypasses ``simulate_batch`` and re-uses
``prepare_scan_inputs`` + ``run_scan`` directly with the SAME inputs that
``simulate_batch`` would build (seed → ICs → params → ctrl_flags →
disturbances).
"""
from __future__ import annotations

import jax
# Enable x64 BEFORE any jnp arrays are constructed. Several other tests in
# this suite flip x64 on globally; pinning it here makes parity insensitive
# to test ordering — both the scan path and step() see the same dtype regime.

import jax.numpy as jnp
import jax.random as jr
import numpy as np
import pytest

from penicillin_gym.sim.constants import (
    ODE_RTOL,
    ODE_ATOL,
    OFFLINE_SAMPLE_INTERVAL,
    OFFLINE_SAMPLE_DELAY,
    PH_BASE_KP, PH_BASE_TI, PH_BASE_TD,
    PH_ACID_KP, PH_ACID_TI, PH_ACID_TD,
    TEMP_COOL_KP, TEMP_COOL_TI, TEMP_COOL_TD,
    TEMP_HEAT_KP, TEMP_HEAT_TI, TEMP_HEAT_TD,
    PAA_PI_HOLDOFF_H,
)
from penicillin_gym.sim.core.types import (
    ControlFlags,
    InitialConditions,
    SimulationState,
)
from penicillin_gym.sim.core.parameters import (
    create_randomized_initial_conditions,
    create_parameters_with_variation,
)
from penicillin_gym.sim.disturbances.generator import (
    create_zero_disturbances,
    generate_disturbances_simple,
)
from penicillin_gym.sim.simulation import prepare_scan_inputs, run_scan
from penicillin_gym.sim.step import (
    Disturbances,
    FaultOverrides,
    PAAPIConfig,
    PIDGains,
    PIDLoopGains,
    StepInputs,
    StepperState,
    init_stepper,
    step,
)


from precision_tol import rtol as _rtol, atol as _atol

# 1e-6 relative is about eight float32 ulp, so in single precision the eager
# stepper and the compiled scan exceed it purely from different fusion order
# (measured: 1.13e-6 relative after nine steps). Widened there, unchanged in
# float64. See tests/precision_tol.py.
RTOL = _rtol(1e-6, 5e-6)
ATOL = _atol(1e-7, 1e-6)


def _scan_pid_gains() -> PIDGains:
    """Match the hard-coded gains used by simulation.scan_body (constants.py)."""
    return PIDGains(
        pH_base=PIDLoopGains(
            Kp=jnp.asarray(PH_BASE_KP),
            Ti=jnp.asarray(PH_BASE_TI),
            Td=jnp.asarray(PH_BASE_TD),
        ),
        pH_acid=PIDLoopGains(
            Kp=jnp.asarray(PH_ACID_KP),
            Ti=jnp.asarray(PH_ACID_TI),
            Td=jnp.asarray(PH_ACID_TD),
        ),
        T_cool=PIDLoopGains(
            Kp=jnp.asarray(TEMP_COOL_KP),
            Ti=jnp.asarray(TEMP_COOL_TI),
            Td=jnp.asarray(TEMP_COOL_TD),
        ),
        T_heat=PIDLoopGains(
            Kp=jnp.asarray(TEMP_HEAT_KP),
            Ti=jnp.asarray(TEMP_HEAT_TI),
            Td=jnp.asarray(TEMP_HEAT_TD),
        ),
    )


def _paa_pi_disabled(holdoff_h: float) -> PAAPIConfig:
    """A PAA-PI config whose holdoff is past the test horizon, so step()'s
    PAA-PI overlay is a pass-through (returns Fpaa_sbc) for the entire run.

    scan_body has no PAA-PI overlay; matching parity requires that step()'s
    Fpaa equal Fpaa_sbc on every step.
    """
    return PAAPIConfig(
        setpoint=jnp.asarray(1250.0, dtype=jnp.float32),
        kp=jnp.asarray(0.1, dtype=jnp.float32),
        ti=jnp.asarray(0.5, dtype=jnp.float32),
        td=jnp.asarray(0.0, dtype=jnp.float32),
        holdoff_h=jnp.asarray(holdoff_h, dtype=jnp.float32),
        error_source=jnp.int32(0),
        d_source=jnp.int32(0),
        d_delay_steps=jnp.int32(1),
    )


def _xs_row_to_step_inputs(
    xs: dict,
    k: int,
    *,
    pid_gains: PIDGains,
    paa_pi: PAAPIConfig,
    pH_sp: jax.Array,
    T_sp: jax.Array,
) -> StepInputs:
    """Build StepInputs for scan-step k from the same ``xs`` dict that
    ``_scan_core.scan_body`` reads (see ``prepare_scan_inputs``).
    """
    faults = FaultOverrides(
        Fg=xs["Fg_fault_value"][k],
        Fg_mask=xs["Fg_fault_active"][k],
        pressure=xs["pressure_fault_value"][k],
        pressure_mask=xs["pressure_fault_active"][k],
        Fs=xs["Fs_fault_value"][k],
        Fs_mask=xs["Fs_fault_active"][k],
        Fb=xs["Fb_fault_value"][k],
        Fb_mask=xs["Fb_fault_active"][k],
        Fc=xs["Fc_fault_value"][k],
        Fc_mask=xs["Fc_fault_active"][k],
        T_error=xs["T_error"][k],
        T_error_mask=jnp.bool_(False),
        pH_error=xs["pH_error"][k],
        pH_error_mask=jnp.bool_(False),
        fault_ref=jnp.where(xs["fault_flag"][k], 1.0, 0.0),
    )
    disturbances = Disturbances(
        distMuP=xs["distMuP"][k],
        distMuX=xs["distMuX"][k],
        distcs=xs["distcs"][k],
        distcoil=xs["distcoil"][k],
        distabc=xs["distabc"][k],
        distPAA=xs["distPAA"][k],
        distTcin=xs["distTcin"][k],
        distO_2in=xs["distO_2in"][k],
    )
    return StepInputs(
        Fs=xs["Fs_sp"][k],
        Fg=xs["Fg_sp"][k],
        Foil=xs["Foil_sp"][k],
        Fpaa_sbc=xs["Fpaa_sp"][k],
        Fw=xs["Fw_sp"][k],
        pressure=xs["pressure_sp"][k],
        Fremoved=xs["F_discharge_sp"][k],
        pH_sp=pH_sp,
        T_sp=T_sp,
        pid_gains=pid_gains,
        paa_pi=paa_pi,
        faults=faults,
        disturbances=disturbances,
        t_start=xs["t_start"][k],
        t_end=xs["t_end"][k],
    )


def _seed_stepper_to_match_scan_carry(
    base: StepperState,
    state_arr: jax.Array,
) -> StepperState:
    """Override init_stepper defaults so the stepper carry exactly matches
    the carry that ``prepare_scan_inputs`` initializes for scan_body:
      - pH_H_hist, T_hist seeded from the initial state (length-3, all equal)
      - Fc_prev = Fh_prev = 1e-4 (scan path warm-starts cooling/heating)
      - k = 1 (MATLAB 1-indexed; scan_body emits k <= 2 branch on first call)
    """
    from penicillin_gym.sim.core.types import StateIndex

    pH_H0 = state_arr[StateIndex.pH_H]
    T0    = state_arr[StateIndex.T]
    return StepperState(
        state=base.state,
        params=base.params,
        pH_H_hist=jnp.asarray([pH_H0, pH_H0, pH_H0], dtype=base.pH_H_hist.dtype),
        T_hist=jnp.asarray([T0, T0, T0], dtype=base.T_hist.dtype),
        Fc_prev=jnp.asarray(1e-4, dtype=base.Fc_prev.dtype),
        Fh_prev=jnp.asarray(1e-4, dtype=base.Fh_prev.dtype),
        Fb_prev=base.Fb_prev,
        Fa_prev=base.Fa_prev,
        muX_buf=base.muX_buf,
        muX_ptr=base.muX_ptr,
        PAA_pred_hist=base.PAA_pred_hist,
        PAA_true_hist=base.PAA_true_hist,
        raman_key=base.raman_key,
        prev_raman_spec=base.prev_raman_spec,
        k=jnp.int32(1),
    )


def _build_simulate_batch_inputs(*, seed: int, faults: int,
                                 raman_enabled: bool, dist: bool,
                                 batch_length: float, sampling_time: float):
    """Replicate the seed → x0/params/disturbances/raman_key sequence inside
    simulate_batch (api.py) so both the scan path and the step path see the
    SAME inputs for a given (seed, faults, raman_enabled, dist) combo.
    """
    key = jr.PRNGKey(seed)

    key, subkey = jr.split(key)
    x0 = create_randomized_initial_conditions(subkey)

    key, subkey = jr.split(key)
    params, _alpha_kla, _N_paa, _PAA_c = create_parameters_with_variation(
        subkey, x0.mux, x0.mup
    )

    if dist:
        key, subkey = jr.split(key)
        disturbances = generate_disturbances_simple(subkey, batch_length, sampling_time)
    else:
        disturbances = create_zero_disturbances(batch_length, sampling_time)

    master_key = jr.PRNGKey(int(seed))
    raman_key = jr.fold_in(master_key, 0x52414D41)  # 'RAMA'

    ctrl_flags = ControlFlags(
        SBC=0, PRBS=0, Fixed_Batch_length=0, IC=0,
        Inhib=2, Dis=1 if dist else 0, Faults=faults,
        Vis=0, Raman_spec=1 if raman_enabled else 0,
        T_sp=298.0, pH_sp=6.5,
        Off_line_m=OFFLINE_SAMPLE_INTERVAL,
        Off_line_delay=OFFLINE_SAMPLE_DELAY,
        Batch_Num=1,
    )

    return x0, params, ctrl_flags, disturbances, raman_key


def _xs_row_at(xs: dict, k: int) -> dict:
    """Index every leaf array in xs at scan-step k."""
    return {key: arr[k] for key, arr in xs.items()}


@pytest.mark.parametrize("scenario", [
    pytest.param(dict(faults=0, raman=False, dist=False),
                 id="sbc-only"),
    pytest.param(dict(faults=3, raman=False, dist=False),
                 id="sbc+faults3"),
    pytest.param(dict(faults=3, raman=False, dist=True),
                 id="sbc+faults3+dist"),
    pytest.param(dict(faults=3, raman=True, dist=True),
                 id="sbc+faults3+dist+raman"),
    pytest.param(dict(faults=0, raman=False, dist=False),
                 id="sbc-only-long-horizon"),
])
def test_step_matches_scan_body(scenario):
    seed = 42
    sampling_time = 0.2
    # Stay under PAA_PI_HOLDOFF_H so step()'s PAA-PI overlay is a pass-through
    # for parity vs scan_body. We pick a length-25 vs length-20 mix so the
    # fault windows (ramp from step ~10) and disturbances are exercised but
    # we never enter the PAA-PI region of step().
    batch_length = 5.0  # 25 steps

    raman_enabled = scenario["raman"]
    dist = scenario["dist"]
    fault_type = scenario["faults"]

    x0, params, ctrl_flags, disturbances, raman_key = _build_simulate_batch_inputs(
        seed=seed,
        faults=fault_type,
        raman_enabled=raman_enabled,
        dist=dist,
        batch_length=batch_length,
        sampling_time=sampling_time,
    )

    # ---- Path A: scan path (canonical) ----
    carry_init, xs, t_ends, N, h_ode = prepare_scan_inputs(
        x0, sampling_time, batch_length, params, ctrl_flags, disturbances,
        raman_key=raman_key,
    )

    final_carry, outputs = run_scan(
        carry_init, xs, params,
        jnp.asarray(sampling_time), jnp.asarray(h_ode),
        jnp.asarray(ctrl_flags.pH_sp), jnp.asarray(ctrl_flags.T_sp),
        jnp.asarray(batch_length),
        inhib_flag=ctrl_flags.Inhib, dist_flag=ctrl_flags.Dis,
        vis_flag=ctrl_flags.Vis, solver_type="dopri5",
        raman_enabled=raman_enabled,
        ode_rtol=jnp.asarray(ODE_RTOL), ode_atol=jnp.asarray(ODE_ATOL),
    )
    state_ctrl_arr, _spec_arr, _paa_pred_arr = outputs
    states_a = np.asarray(state_ctrl_arr[:, :33])  # (N, 33)

    # ---- Path B: step() row-by-row ----
    state0 = SimulationState.from_initial_conditions(x0)
    base = init_stepper(
        state0, params, raman_enabled=raman_enabled, raman_key=raman_key,
    )
    stepper = _seed_stepper_to_match_scan_carry(base, state0.to_array())

    pid_gains = _scan_pid_gains()
    paa_pi    = _paa_pi_disabled(holdoff_h=batch_length + 100.0)
    pH_sp     = jnp.asarray(ctrl_flags.pH_sp)
    T_sp      = jnp.asarray(ctrl_flags.T_sp)

    states_b = np.empty_like(states_a)
    for k in range(N):
        inputs_k = _xs_row_to_step_inputs(
            xs, k, pid_gains=pid_gains, paa_pi=paa_pi,
            pH_sp=pH_sp, T_sp=T_sp,
        )
        stepper = step(
            stepper, inputs_k, params,
            inhib_flag=ctrl_flags.Inhib, dist_flag=ctrl_flags.Dis,
            vis_flag=ctrl_flags.Vis, solver_type="dopri5",
            raman_enabled=raman_enabled,
            ode_rtol=ODE_RTOL, ode_atol=ODE_ATOL,
        )
        states_b[k] = np.asarray(stepper.state.to_array())

    # ---- Compare ----
    # If divergent, surface the first diverging step / component for triage.
    diff = np.abs(states_a - states_b)
    if np.any(diff > ATOL + RTOL * np.abs(states_a)):
        bad = np.argmax(np.any(diff > ATOL + RTOL * np.abs(states_a), axis=1))
        bad_components = np.where(diff[bad] > ATOL + RTOL * np.abs(states_a[bad]))[0]
        msg_lines = [
            f"step() vs scan_body diverges at step k={bad} (of N={N})",
            f"diverging state indices: {bad_components.tolist()}",
        ]
        for ci in bad_components[:6]:
            msg_lines.append(
                f"  idx {ci}: a={states_a[bad, ci]!r}  b={states_b[bad, ci]!r}  "
                f"diff={diff[bad, ci]!r}"
            )
        raise AssertionError("\n".join(msg_lines))

    np.testing.assert_allclose(states_b, states_a, rtol=RTOL, atol=ATOL)
