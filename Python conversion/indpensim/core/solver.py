"""Numerical solver for IndPenSim ODE integration.

Provides JAX-compatible ODE solvers using diffrax library.
Supports multiple solver types matching MATLAB options.

Solver mapping:
- MATLAB ode45 -> Dopri5 (Dormand-Prince 5th order)
- MATLAB ode15s -> Kvaerno5 (stiff solver)
- MATLAB ode23t -> Tsit5 (Tsitouras 5th order)
"""

from __future__ import annotations

from typing import Tuple
import jax
import jax.numpy as jnp
from jaxtyping import Array, Float
import diffrax

from indpensim.core.types import SimulationState, ControlInputs
from indpensim.core.parameters import ModelParameters
from indpensim.core.ode import compute_derivatives
from indpensim.constants import (
    ODE_SUBSTEPS,
    STATE_CLAMP_MIN,
    DO2_CHECK_THRESHOLD,
    DO2_CLAMP_VALUE,
    ODE_RTOL,
    ODE_ATOL,
    ADAPTIVE_SOLVER_MAX_STEPS,
    EULER_SOLVER_MAX_STEPS,
)


def _clamp_state(y: Float[Array, "33"]) -> Float[Array, "33"]:
    """Clamp ODE state for numerical stability.

    Matches MATLAB indpensim.m lines 216-220 (floor clamp) and
    lines 252-257 (DO2 hard-clamp).

    Args:
        y: Flat 33-element state array, possibly containing near-zero or
           negative values after ODE integration.

    Returns:
        State array with floor applied.
    """
    # General floor: any state <= 0 is clamped to STATE_CLAMP_MIN.
    any_negative = jnp.any(y <= 0.0)
    y_clamped = jnp.where(y <= 0.0, STATE_CLAMP_MIN, y)

    # DO2 hard-clamp (index 1): if DO2 < 2 mg/L, set to 1 mg/L.
    do2_needs_clamp = y_clamped[1] < DO2_CHECK_THRESHOLD
    y_clamped = y_clamped.at[1].set(
        jnp.where(do2_needs_clamp, DO2_CLAMP_VALUE, y_clamped[1])
    )

    return y_clamped


def solve_step(
    state: SimulationState,
    params: ModelParameters,
    inputs: ControlInputs,
    t_start: float,
    t_end: float,
    h_ode: float,
    inhib_flag: int = 2,
    dist_flag: int = 1,
    viscosity_flag: int = 0,
    disturbances: Tuple[float, ...] = (0.0,) * 8,
    solver_type: str = "dopri5",
    ode_rtol: float = ODE_RTOL,
    ode_atol: float = ODE_ATOL,
) -> SimulationState:
    """Integrate ODE for one sampling interval.

    Note: This function is designed to be JIT-compiled with static_argnames
    for inhib_flag, dist_flag, viscosity_flag, and solver_type.

    Args:
        state: Initial state at t_start
        params: Model parameters
        inputs: Control inputs (constant over interval)
        t_start: Start time [h]
        t_end: End time [h]
        h_ode: ODE step size [h] (typically h/20)
        inhib_flag: Inhibition mode (static)
        dist_flag: Disturbance flag (static)
        viscosity_flag: Viscosity source (static)
        disturbances: Tuple of 8 disturbance values
        solver_type: Solver ("dopri5", "tsit5", "euler") (static)
        ode_rtol: Relative tolerance for adaptive diffrax solvers.
        ode_atol: Absolute tolerance for adaptive diffrax solvers.

    Returns:
        State at t_end.
    """
    # Define ODE function for diffrax
    def ode_fn(t, y, args):
        state_curr = SimulationState.from_array(y)
        dy = compute_derivatives(
            t=t,
            state=state_curr,
            params=params,
            inputs=inputs,
            inhib_flag=inhib_flag,
            dist_flag=dist_flag,
            viscosity_flag=viscosity_flag,
            distMuP=disturbances[0],
            distMuX=disturbances[1],
            distcs=disturbances[2],
            distcoil=disturbances[3],
            distabc=disturbances[4],
            distPAA=disturbances[5],
            distTcin=disturbances[6],
            distO_2in=disturbances[7],
            h_ode=h_ode,
        )
        return dy.to_array()

    # Select solver
    if solver_type == "dopri5":
        solver = diffrax.Dopri5()
    elif solver_type == "tsit5":
        solver = diffrax.Tsit5()
    elif solver_type == "kvaerno5":
        solver = diffrax.Kvaerno5()
    elif solver_type == "euler":
        solver = diffrax.Euler()
    else:
        solver = diffrax.Dopri5()

    # Create ODE term
    term = diffrax.ODETerm(ode_fn)

    # Initial condition
    y0 = state.to_array()

    # Step controller — adaptive for solvers with error estimates, constant for Euler
    if solver_type == "euler":
        stepsize_controller = diffrax.ConstantStepSize()
    else:
        stepsize_controller = diffrax.PIDController(
            rtol=ode_rtol,
            atol=ode_atol,
            dtmin=h_ode / 100.0,
            dtmax=h_ode,
        )

    # Solve
    solution = diffrax.diffeqsolve(
        term,
        solver,
        t0=t_start,
        t1=t_end,
        dt0=h_ode,
        y0=y0,
        stepsize_controller=stepsize_controller,
        saveat=diffrax.SaveAt(t1=True),
        max_steps=ADAPTIVE_SOLVER_MAX_STEPS if solver_type != "euler" else EULER_SOLVER_MAX_STEPS,
    )

    # Extract final state and apply clamping
    y_final = solution.ys[-1]
    y_clamped = _clamp_state(y_final)
    return SimulationState.from_array(y_clamped)


def solve_step_euler(
    state: SimulationState,
    params: ModelParameters,
    inputs: ControlInputs,
    t_start: float,
    t_end: float,
    h_ode: float,
    inhib_flag: int = 2,
    dist_flag: int = 1,
    viscosity_flag: int = 0,
    disturbances: Tuple[float, ...] = (0.0,) * 8,
    n_sub_steps: int = 20,
) -> SimulationState:
    """Simple Euler integration (for testing/debugging).

    Uses fixed-step forward Euler method via jax.lax.scan for JIT compatibility.

    Returns:
        State at t_end.
    """
    def scan_fn(carry, _):
        t, y = carry
        state_curr = SimulationState.from_array(y)
        dy = compute_derivatives(
            t=t,
            state=state_curr,
            params=params,
            inputs=inputs,
            inhib_flag=inhib_flag,
            dist_flag=dist_flag,
            viscosity_flag=viscosity_flag,
            distMuP=disturbances[0],
            distMuX=disturbances[1],
            distcs=disturbances[2],
            distcoil=disturbances[3],
            distabc=disturbances[4],
            distPAA=disturbances[5],
            distTcin=disturbances[6],
            distO_2in=disturbances[7],
            h_ode=h_ode,
        )
        y_next = y + h_ode * dy.to_array()
        return (t + h_ode, y_next), None

    (_, y_final), _ = jax.lax.scan(scan_fn, (t_start, state.to_array()), length=n_sub_steps)

    y_clamped = _clamp_state(y_final)
    return SimulationState.from_array(y_clamped)


def solve_step_rk4(
    state: SimulationState,
    params: ModelParameters,
    inputs: ControlInputs,
    t_start: float,
    t_end: float,
    h_ode: float,
    inhib_flag: int = 2,
    dist_flag: int = 1,
    viscosity_flag: int = 0,
    disturbances: Tuple[float, ...] = (0.0,) * 8,
    n_sub_steps: int = 20,
) -> SimulationState:
    """4th-order Runge-Kutta integration.

    More accurate than Euler, still simple.

    Returns:
        State at t_end.
    """
    def compute_dy(t, y):
        state_curr = SimulationState.from_array(y)
        dy = compute_derivatives(
            t=t,
            state=state_curr,
            params=params,
            inputs=inputs,
            inhib_flag=inhib_flag,
            dist_flag=dist_flag,
            viscosity_flag=viscosity_flag,
            distMuP=disturbances[0],
            distMuX=disturbances[1],
            distcs=disturbances[2],
            distcoil=disturbances[3],
            distabc=disturbances[4],
            distPAA=disturbances[5],
            distTcin=disturbances[6],
            distO_2in=disturbances[7],
            h_ode=h_ode,
        )
        return dy.to_array()

    y0 = state.to_array()

    def scan_fn(carry, _):
        t, y = carry

        k1 = h_ode * compute_dy(t, y)
        k2 = h_ode * compute_dy(t + h_ode / 2, y + k1 / 2)
        k3 = h_ode * compute_dy(t + h_ode / 2, y + k2 / 2)
        k4 = h_ode * compute_dy(t + h_ode, y + k3)

        y_next = y + (k1 + 2 * k2 + 2 * k3 + k4) / 6.0
        t_next = t + h_ode

        return (t_next, y_next), None

    # Use scan for JIT compatibility
    # n_sub_steps must be static (passed as int, not tracer)
    (_, y_final), _ = jax.lax.scan(scan_fn, (t_start, y0), length=n_sub_steps)

    y_clamped = _clamp_state(y_final)
    return SimulationState.from_array(y_clamped)
