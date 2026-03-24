"""Fault injection, clearing, and reporting tools."""

from __future__ import annotations

from typing import Optional

from orchestrator.services import hours_to_steps, STEP_HOURS
from orchestrator.tools._server import mcp, sessions
from orchestrator.tools._helpers import get_env_or_raise, with_session
from indpensim.control.faults import ALLOWED_FAULT_VARIABLES


@mcp.tool()
@with_session
def inject_fault(
    session_id: str,
    variable: str,
    stuck_value: float,
    fault_type: str = "stuck",
    at_hour: Optional[float] = None,
    duration_hours: Optional[float] = None,
    ramp_hours: Optional[float] = None,
    description: str = "",
) -> dict:
    """Inject a custom fault into a running batch at any time.

    Unlike MATLAB faults (set at start_batch, hardcoded windows), custom
    faults can be injected, cleared, or timed mid-run. They layer on top
    of any MATLAB faults.

    **Persistence:** Once injected, the fault persists through ALL stepping
    tools (advance_time, run_to_hour, run_to_completion) until it naturally
    expires (duration_hours) or is explicitly cleared with clear_fault().
    Faults survive across any number of step calls.

    **Stacking with MATLAB faults:** Custom faults are applied AFTER MATLAB
    faults in each simulation step. On the same variable, custom overrides
    MATLAB (last-write-wins). On different variables, they coexist
    independently. Clearing a custom fault does NOT affect MATLAB faults.

    **Actuator stuck faults** (fault_type="stuck"):
    Override a control valve or pump to a fixed value, simulating
    mechanical failure. The agent's setpoints and PID output are
    silently ignored for that actuator -- just like a real stuck valve.

    Valid variables: Fg (aeration), Fs (substrate feed), Fb (base pump),
    Fc (coolant), pressure (backpressure valve).

    **Sensor drift faults** (fault_type="sensor_drift"):
    Add a gradually increasing error to temperature or pH readings.
    The PID controller sees wrong values and compensates incorrectly.

    Valid variables: T_error (temperature drift in K),
    pH_error (pH drift in pH units).

    Examples:
    - Aeration valve stuck at 20 m\u00b3/min right now:
      inject_fault(sid, "Fg", 20.0)
    - Substrate pump fails at hour 80 for 10 hours:
      inject_fault(sid, "Fs", 2.0, at_hour=80, duration_hours=10)
    - pH sensor drifts +0.3 over 40 hours starting at hour 100:
      inject_fault(sid, "pH_error", 0.3, fault_type="sensor_drift",
                   at_hour=100, ramp_hours=40)

    Args:
        session_id: Session ID from start_batch.
        variable: Actuator or sensor to fault. Actuator stuck: Fg, Fs,
            Fb, Fc, pressure. Sensor drift: T_error, pH_error.
        stuck_value: Value the actuator is stuck at, or max sensor drift.
        fault_type: "stuck" (default) or "sensor_drift".
        at_hour: Hour to activate fault. None = activate immediately.
        duration_hours: How long the fault lasts [hours]. None = permanent
            (until cleared with clear_fault).
        ramp_hours: For sensor_drift only -- hours over which the drift
            ramps from 0 to stuck_value. None = instant.
        description: Human-readable label for this fault.

    Returns:
        Fault details including fault_id (needed for clear_fault).
    """
    if variable not in ALLOWED_FAULT_VARIABLES:
        allowed = ", ".join(sorted(ALLOWED_FAULT_VARIABLES))
        raise ValueError(
            f"Invalid fault variable '{variable}'. Allowed variables: {allowed}"
        )

    env = get_env_or_raise(session_id)
    stepper = env._stepper
    h = stepper.h

    # Convert hours to steps
    start_step = None
    if at_hour is not None:
        start_step = max(1, int(at_hour / h))

    end_step = None
    if duration_hours is not None:
        base = start_step if start_step is not None else stepper.k
        end_step = base + int(duration_hours / h)

    ramp_steps = 1
    if ramp_hours is not None:
        ramp_steps = max(1, int(ramp_hours / h))

    from indpensim.control.faults import inject_custom_fault as _inject
    fault = _inject(
        stepper.custom_faults,
        fault_type=fault_type,
        variable=variable,
        stuck_value=stuck_value,
        start_step=start_step,
        end_step=end_step,
        ramp_steps=ramp_steps,
        description=description,
    )

    # Log event
    obs = env.get_observation()
    stepper.event_log.append({
        "step": stepper.k,
        "time_hours": obs.time_hours,
        "event": "fault_injected",
        "fault_id": fault.fault_id,
        "variable": variable,
        "stuck_value": stuck_value,
        "fault_type": fault_type,
        "activates_at_step": start_step,
        "deactivates_at_step": end_step,
        "description": fault.description,
    })

    activate_hour = (start_step * h) if start_step else obs.time_hours
    deactivate_hour = (end_step * h) if end_step else None

    return {
        "fault_id": fault.fault_id,
        "variable": variable,
        "stuck_value": stuck_value,
        "fault_type": fault_type,
        "activates_at_hour": activate_hour,
        "deactivates_at_hour": deactivate_hour,
        "active_now": fault.is_active(stepper.k),
        "total_custom_faults": len(stepper.custom_faults),
        "message": f"Fault '{fault.fault_id}' injected: {fault.description}",
    }


@mcp.tool()
@with_session
def clear_fault(
    session_id: str,
    fault_id: Optional[str] = None,
    variable: Optional[str] = None,
) -> dict:
    """Clear (remove) a custom fault from a running batch.

    Simulates a repair -- the actuator or sensor returns to normal
    operation from the next simulation step onward. The clear takes
    effect immediately and persists: the fault will not re-appear in
    subsequent advance_time, run_to_hour, or run_to_completion calls.

    Specify either fault_id (from inject_fault response) to clear one
    fault, or variable to clear all faults on that actuator. With neither,
    clears ALL custom faults.

    **Does NOT affect MATLAB faults.** MATLAB faults (types 0-8 set at
    start_batch) are hardcoded scenarios that always run their full time
    windows. To disable MATLAB faults, use restore() with
    clear_matlab_faults=True to create a new fault-free branch.

    **Stacking behavior after clear:** If a MATLAB fault is also active on
    the same variable, clearing the custom fault will NOT restore normal
    operation -- the MATLAB fault will still override that variable during
    its active window.

    Args:
        session_id: Session ID from start_batch.
        fault_id: Specific fault ID to clear (from inject_fault response).
        variable: Clear all custom faults on this variable (e.g. "Fg").
            If both fault_id and variable are None, clears all custom faults.

    Returns:
        List of cleared faults and remaining fault count.
    """
    env = get_env_or_raise(session_id)
    stepper = env._stepper

    from indpensim.control.faults import clear_custom_fault as _clear
    removed = _clear(stepper.custom_faults, fault_id=fault_id, variable=variable)

    # Log event
    obs = env.get_observation()
    for f in removed:
        stepper.event_log.append({
            "step": stepper.k,
            "time_hours": obs.time_hours,
            "event": "fault_cleared",
            "fault_id": f.fault_id,
            "variable": f.variable,
            "description": f.description,
        })

    return {
        "cleared": [
            {"fault_id": f.fault_id, "variable": f.variable,
             "description": f.description}
            for f in removed
        ],
        "n_cleared": len(removed),
        "remaining_custom_faults": len(stepper.custom_faults),
        "message": (
            f"Cleared {len(removed)} fault(s)."
            if removed else "No matching faults found."
        ),
    }


@mcp.tool()
@with_session
def get_faults(session_id: str) -> dict:
    """Get a complete report of all faults active in this batch.

    Shows both MATLAB faults (hardcoded scenarios from start_batch) and
    custom faults (injected at runtime via inject_fault). For each fault:
    - What variable it affects
    - Whether it's currently active at this step
    - The override value or sensor drift magnitude
    - When it activates/deactivates (time windows)

    **Stacking order:** MATLAB faults are applied first, then custom faults
    layer on top. On the same variable, custom overrides MATLAB. On
    different variables, both apply independently.

    Use this to diagnose why setpoint overrides aren't taking effect.
    If a fault is active on a variable, your recipe/control overrides are
    silently replaced by the fault value every step.

    Args:
        session_id: Session ID from start_batch.

    Returns:
        Report with matlab_active, custom_faults, affected_variables,
        and any_fault_active flag.
    """
    env = get_env_or_raise(session_id)
    stepper = env._stepper

    from indpensim.control.faults import get_fault_info as _info
    return _info(
        k=stepper.k,
        matlab_fault_type=stepper.ctrl_flags.Faults,
        custom_faults=stepper.custom_faults,
    )


@mcp.tool()
@with_session
def get_events(session_id: str) -> dict:
    """Get the event timeline for a batch.

    Returns a chronological log of all significant events: batch_started,
    fault_injected, fault_cleared, recipe_override_applied,
    restored_from_snapshot, and any other state changes. Each event
    includes step number and time_hours for precise sequencing.

    Useful for auditing exactly what happened to a batch: when faults
    were injected/cleared, when recipes were changed, and whether any
    recipe overrides were ineffective due to active faults.

    Args:
        session_id: Session ID from start_batch.

    Returns:
        Chronological list of events with timestamps and details.
    """
    env = get_env_or_raise(session_id)
    stepper = env._stepper
    return {
        "session_id": session_id,
        "n_events": len(stepper.event_log),
        "events": stepper.event_log,
    }
