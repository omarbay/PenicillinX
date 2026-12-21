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

from penicillin_gym.sim.core.types import SimulationState, ControlInputs, StateIndex
from penicillin_gym.sim.core.parameters import ModelParameters
from penicillin_gym.sim.core.ode import compute_derivatives
from penicillin_gym.sim.constants import (
    ODE_SUBSTEPS,
    STATE_CLAMP_COUNT,
    STATE_CLAMP_MIN,
    DO2_CHECK_THRESHOLD,
    DO2_CLAMP_VALUE,
    ODE_RTOL,
    ODE_ATOL,
    ODE_DTMIN_FACTOR,
    ADAPTIVE_SOLVER_MAX_STEPS,
    EULER_SOLVER_MAX_STEPS,
)

# ODE solvers this module accepts. "rk4" was removed: the fixed-step RK4 path
# was unstable on this system.
SUPPORTED_SOLVERS = ("dopri5", "tsit5", "kvaerno5", "euler")



def _clamp_state(y: Float[Array, "33"]) -> Float[Array, "33"]:
    """Clamp ODE state for numerical stability.

    Matches MATLAB indpensim.m lines 216-220 (floor clamp over states 1..31)
    and lines 252-257 (DO2 hard-clamp).

    Args:
        y: Flat 33-element state array, possibly containing near-zero or
           negative values after ODE integration.

    Returns:
        State array with floor applied.
    """
    # General floor: states 1..31 only, matching MATLAB's `for n = 1:1:31`.
    # States 32 and 33 (mu_P_calc, mu_X_calc) are reported growth rates, and
    # MATLAB deliberately leaves them alone: mu_X_calc legitimately reaches 0
    # once growth stops, in 327 to 465 of 1150 samples across the fault cases
    # in IndPenSim_V2.01/oracle_cases. Flooring them to 1e-3 is not cosmetic,
    # because mu_X_calc feeds the decline kick (`p(2) = X.mu_X_calc.y(k-1)*5`
    # in indpensim.m), so a clamped 0.001 becomes a 0.005 mux_max where MATLAB
    # gets 0.
    y_clamped = y.at[:STATE_CLAMP_COUNT].set(
        jnp.where(
            y[:STATE_CLAMP_COUNT] <= 0.0, STATE_CLAMP_MIN, y[:STATE_CLAMP_COUNT]
        )
    )

    # DO2 hard-clamp: if DO2 < 2 mg/L, set to 1 mg/L.
    do2_needs_clamp = y_clamped[StateIndex.DO2] < DO2_CHECK_THRESHOLD
    y_clamped = y_clamped.at[StateIndex.DO2].set(
        jnp.where(do2_needs_clamp, DO2_CLAMP_VALUE, y_clamped[StateIndex.DO2])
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
        # Fail loudly. The old silent fallback to Dopri5 meant a typo, or a
        # solver that was removed (e.g. "rk4"), quietly changed the integrator
        # under the caller while the run still looked successful.
        raise ValueError(
            f"Unknown solver_type {solver_type!r}. "
            f"Supported: {', '.join(SUPPORTED_SOLVERS)}."
        )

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
            dtmin=h_ode / ODE_DTMIN_FACTOR,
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
        throw=False,  # return on solver failure instead of raising (survives jit/vmap)
    )

    # Flag a failed (or NaN) solve as inf so callers can detect and mask just that
    # batch; under vmap/scan a raised error would kill the whole batch. NaN -> inf
    # because obs scalers clip inf safely but propagate NaN.
    y_final = solution.ys[-1]
    failed = solution.result != diffrax.RESULTS.successful
    y_final = jnp.where(failed | jnp.isnan(y_final), jnp.inf, y_final)
    y_clamped = _clamp_state(y_final)
    return SimulationState.from_array(y_clamped)
