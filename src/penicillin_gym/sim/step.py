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
import equinox as eqx

from penicillin_gym.sim.core.types import SimulationState
from penicillin_gym.sim.core.parameters import ModelParameters
from penicillin_gym.sim.constants import (
    MUX_HISTORY_LENGTH,
    PAA_PI_SETPOINT,
    PAA_PI_KP,
    PAA_PI_TI,
    PAA_PI_TD,
    PAA_PI_HOLDOFF_H,
    PAA_PI_D_DELAY_STEPS,
)
from penicillin_gym.sim.sensors.raman import WAVENUMBER_MAX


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
    z      = jnp.float32(0.0)
    spec_n = WAVENUMBER_MAX if raman_enabled else 0
    key    = raman_key if raman_key is not None else jnp.zeros(2, dtype=jnp.uint32)
    return StepperState(
        state=state0,
        params=params,
        pH_H_hist=jnp.zeros(3, dtype=jnp.float32),
        T_hist=jnp.zeros(3, dtype=jnp.float32),
        Fc_prev=z, Fh_prev=z, Fb_prev=z, Fa_prev=z,
        muX_buf=jnp.zeros(MUX_HISTORY_LENGTH, dtype=jnp.float32),
        muX_ptr=jnp.int32(0),
        PAA_pred_hist=jnp.zeros(4, dtype=jnp.float32),
        PAA_true_hist=jnp.zeros(4, dtype=jnp.float32),
        raman_key=key,
        prev_raman_spec=jnp.zeros(spec_n, dtype=jnp.float32),
        k=jnp.int32(0),
    )
