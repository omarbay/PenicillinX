"""PAA PI controller with paper-faithful and MATLAB-parity modes.

Wraps the generic pid_controller (control/pid.py) with PAA-specific logic:
hold-off period, error/D source switching, default gain resolution.

Why both `"predicted"` and `"true"` are exposed:

The paper (Goldrick et al. 2019, Section 5.1, "Control stage") is explicit
that the PI loop's PV is the filtered Raman soft-sensor — that's the entire
point of the PAT/QbD argument the paper makes. A real plant operator has no
access to the true PAA state in real-time; the soft-sensor is what makes
closed-loop control physically realizable. Therefore "predicted" is the
default and is the correct mode for any RL training where the policy is
meant to transfer to a real plant.

However, the shipped MATLAB simulator (fctrl_indpensim.m:405-410) ships with
PAA_err = PAA_sp - X.PAA.y(k-1) — i.e., error built from the true ODE state,
not the soft-sensor. This appears to be a half-finished migration: the
commented-out lines fctrl_indpensim.m:418-419 show the author was in the
middle of switching to X.PAA_pred.y for the error too, paired with a
D-input window at k-2/k-3/k-4 that is internally consistent with that older
error indexing. The shipped code has the new error window (k-1, k-2) but
the orphaned old D-window (k-2, k-3, k-4).

Several published RL/control studies use the MATLAB simulator as-is. If
they did not patch this line, their controllers had silent oracle access
to the true PAA — meaning their reported policies may not transfer to a
plant where only the soft-sensor is available. The "true" mode is preserved
so we can:
  1. Reproduce those studies bit-for-bit (within ODE/RNG tolerance) and
     verify the discrepancy.
  2. Run controlled ablations ("predicted" vs "true") to quantify the bias.

`paa_d_source` and `paa_d_delay_steps` are exposed for the same reason: any
study that enabled Td>0 could have inherited the MATLAB's hybrid wiring or
modified it.

Use "predicted" for any controller you intend to deploy. Use "true" only
for replication studies.
"""
from __future__ import annotations

from typing import Literal, NamedTuple

import jax.numpy as jnp
from jaxtyping import Array, Float

from penicillin_gym.sim.control.pid import pid_controller
from penicillin_gym.sim.constants import (
    PAA_PI_SETPOINT,
    PAA_PI_KP,
    PAA_PI_TI,
    PAA_PI_TD,
    PAA_PI_HOLDOFF_H,
    PAA_PI_FPAA_MIN,
    PAA_PI_FPAA_MAX,
    PAA_PI_D_DELAY_STEPS,
)


class PAAPIConfig(NamedTuple):
    setpoint: float
    kp: float
    ti: float
    td: float
    holdoff_h: float
    fpaa_min: float
    fpaa_max: float
    error_source: Literal["predicted", "true"]
    d_source: Literal["predicted", "true"]
    d_delay_steps: int


def resolve_paa_config(
    *,
    setpoint: float | None = None,
    kp: float | None = None,
    ti: float | None = None,
    td: float | None = None,
    holdoff_h: float | None = None,
    error_source: Literal["predicted", "true"] | None = None,
    d_source: Literal["predicted", "true"] | None = None,
    d_delay_steps: int | None = None,
) -> PAAPIConfig:
    """Resolve None → constant. Single source of priority logic for PAA knobs.

    Validation: error_source and d_source must be in {"predicted", "true"};
    d_delay_steps must be in {0, 1}. Other values raise ValueError.
    """
    es = "predicted" if error_source is None else error_source
    ds = "predicted" if d_source is None else d_source
    dd = PAA_PI_D_DELAY_STEPS if d_delay_steps is None else d_delay_steps

    if es not in ("predicted", "true"):
        raise ValueError(
            f"paa_error_source must be 'predicted' or 'true', got {es!r}"
        )
    if ds not in ("predicted", "true"):
        raise ValueError(
            f"paa_d_source must be 'predicted' or 'true', got {ds!r}"
        )
    if dd not in (0, 1):
        raise ValueError(f"paa_d_delay_steps must be 0 or 1, got {dd!r}")

    return PAAPIConfig(
        setpoint=PAA_PI_SETPOINT if setpoint is None else setpoint,
        kp=PAA_PI_KP if kp is None else kp,
        ti=PAA_PI_TI if ti is None else ti,
        td=PAA_PI_TD if td is None else td,
        holdoff_h=PAA_PI_HOLDOFF_H if holdoff_h is None else holdoff_h,
        fpaa_min=PAA_PI_FPAA_MIN,
        fpaa_max=PAA_PI_FPAA_MAX,
        error_source=es,
        d_source=ds,
        d_delay_steps=dd,
    )


def compute_fpaa(
    *,
    t_now: float,
    h: float,
    fpaa_sbc: float,
    fpaa_prev: float,
    paa_pred_hist: tuple[float, float, float, float],
    paa_true_hist: tuple[float, float, float, float],
    config: PAAPIConfig,
) -> Float[Array, ""]:
    """Compute Fpaa for one step.

    Returns SBC baseline if t_now < holdoff_h. Otherwise runs the generic
    pid_controller on the configured error/D source. With td=0 (default)
    the D term is gated off by pid_controller's PID_TD_MIN_THRESHOLD, so
    paa_d_source and paa_d_delay_steps are moot in PI mode.

    History tuples are (k-1, k-2, k-3, k-4); slot 0 is most recent.

    JIT-traceable: the holdoff gate uses jnp.where (not Python `if`) and the
    PID is always evaluated, so this function traces under jit/scan. Returns
    a 0-d jnp array (not a Python float).
    """
    pv_err_hist = (
        paa_pred_hist if config.error_source == "predicted" else paa_true_hist
    )
    err = config.setpoint - pv_err_hist[0]
    err_prev = config.setpoint - pv_err_hist[1]

    pv_d_hist = paa_pred_hist if config.d_source == "predicted" else paa_true_hist
    d = config.d_delay_steps
    yk, yk1, yk2 = pv_d_hist[d], pv_d_hist[d + 1], pv_d_hist[d + 2]

    u = pid_controller(
        uk1=jnp.asarray(fpaa_prev),
        ek=jnp.asarray(err),
        ek1=jnp.asarray(err_prev),
        yk=jnp.asarray(yk),
        yk1=jnp.asarray(yk1),
        yk2=jnp.asarray(yk2),
        u_min=config.fpaa_min,
        u_max=config.fpaa_max,
        Kp=config.kp,
        Ti=config.ti,
        Td=config.td,
        h=h,
    )
    return jnp.where(t_now < config.holdoff_h, jnp.asarray(fpaa_sbc), u)
