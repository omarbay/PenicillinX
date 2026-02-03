"""PID controller implementation for IndPenSim.

Direct port of MATLAB PIDSimple3.m.

This implements an incremental PID controller with:
- Derivative on process variable (not error)
- Saturation limits
- Optional integral and derivative components
"""

from __future__ import annotations

import jax.numpy as jnp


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
) -> float:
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
        - If Ti <= 1e-7, integral action is disabled
        - If Td <= 0.001, derivative action is disabled
        - Derivative is computed on PV (not error) to avoid derivative kick
    """
    # Proportional component: P = e_k - e_{k-1}
    P = ek - ek1
    
    # Integral component: I = e_k * h / Ti
    # Disabled if Ti too small
    if Ti > 1e-7:
        I = ek * h / Ti
    else:
        I = 0.0
    
    # Derivative component on PV: D = -Td/h * (y_k - 2*y_{k-1} + y_{k-2})
    # Negative sign because using PV instead of error
    # Disabled if Td too small
    if Td > 0.001:
        D = -Td / h * (yk - 2.0 * yk1 + yk2)
    else:
        D = 0.0
    
    # Incremental control law
    u = uk1 + Kp * (P + I + D)
    
    # Saturation
    if u > u_max:
        u = u_max
    if u < u_min:
        u = u_min
    
    return u


def pid_controller_jax(
    uk1: jnp.ndarray,
    ek: jnp.ndarray,
    ek1: jnp.ndarray,
    yk: jnp.ndarray,
    yk1: jnp.ndarray,
    yk2: jnp.ndarray,
    u_min: float,
    u_max: float,
    Kp: float,
    Ti: float,
    Td: float,
    h: float,
) -> jnp.ndarray:
    """JAX-compatible PID controller (differentiable).
    
    Same as pid_controller but uses JAX operations for gradients.
    
    Args:
        See pid_controller for argument descriptions.
        All array inputs should be JAX arrays.
        
    Returns:
        Control signal as JAX array.
    """
    # Proportional
    P = ek - ek1
    
    # Integral (conditional using jnp.where)
    I = jnp.where(Ti > 1e-7, ek * h / Ti, 0.0)
    
    # Derivative (conditional using jnp.where)
    D = jnp.where(Td > 0.001, -Td / h * (yk - 2.0 * yk1 + yk2), 0.0)
    
    # Control law
    u = uk1 + Kp * (P + I + D)
    
    # Saturation
    u = jnp.clip(u, u_min, u_max)
    
    return u
