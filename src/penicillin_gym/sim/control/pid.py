"""PID controller implementation for IndPenSim.

Direct port of MATLAB PIDSimple3.m.

Implements an incremental PID controller with:
- Derivative on process variable (not error)
- Saturation limits
- Optional integral and derivative components

JAX-differentiable: all conditionals use jnp.where / jnp.clip so
this function is compatible with jax.grad and jax.lax.scan.
"""

from __future__ import annotations

import jax.numpy as jnp
from jax import Array

from penicillin_gym.sim.constants import PID_TI_MIN_THRESHOLD, PID_TD_MIN_THRESHOLD, PID_H_MIN_THRESHOLD


def pid_controller(
    uk1: float,
    ek: float,
    ek1: float,
    yk: float,
    yk1: float,
    yk2: float,
    u_min: float,
    u_max: float,
    Kp: float,
    Ti: float,
    Td: float,
    h: float,
) -> Array:
    """Incremental PID controller with derivative on PV.

    Implements the control law:
        u_k = u_{k-1} + K_p * [e_k - e_{k-1} + e_k*h/T_i + T_d/h*(y_k - 2*y_{k-1} + y_{k-2})]

    Direct port of MATLAB PIDSimple3.m.

    Args:
        uk1: Previous control input u_{k-1}
        ek: Current error e_k = setpoint - measurement
        ek1: Previous error e_{k-1}
        yk: Current process variable (PV)
        yk1: Previous PV
        yk2: Previous-previous PV
        u_min: Lower saturation limit
        u_max: Upper saturation limit
        Kp: Proportional gain
        Ti: Integral time constant [same units as h]
        Td: Derivative time constant [same units as h]
        h: Sampling time

    Returns:
        Control signal u_k (saturated to [u_min, u_max])

    Notes:
        - If Ti <= PID_TI_MIN_THRESHOLD, integral action is disabled
        - If Td <= PID_TD_MIN_THRESHOLD, derivative action is disabled
        - Derivative is computed on PV (not error) to avoid derivative kick
        - u_min must be strictly less than u_max
    """
    # Validate inputs at the system boundary.
    # These are Python-time checks (not JAX-traced); they catch misconfigured
    # controllers before any computation.
    if u_min >= u_max:
        raise ValueError(
            f"pid_controller: u_min ({u_min}) must be < u_max ({u_max})"
        )

    # Proportional component: P = e_k - e_{k-1}
    P = ek - ek1

    Ti_nonzero = jnp.maximum(Ti, PID_TI_MIN_THRESHOLD)
    h_nonzero = jnp.maximum(h, PID_H_MIN_THRESHOLD)

    # Integral component: I = e_k * h / Ti  (disabled if Ti too small)
    I = jnp.where(Ti > PID_TI_MIN_THRESHOLD, ek * h / Ti_nonzero, 0.0)

    # Derivative component on PV: D = -Td/h * (y_k - 2*y_{k-1} + y_{k-2})
    # Negative sign because using PV instead of error (disabled if Td too small)
    D = jnp.where(Td > PID_TD_MIN_THRESHOLD, -Td / h_nonzero * (yk - 2.0 * yk1 + yk2), 0.0)

    # Incremental control law
    u = uk1 + Kp * (P + I + D)

    # Saturation
    u = jnp.clip(u, u_min, u_max)

    return u

