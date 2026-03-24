"""Observation and monitoring tools."""

from __future__ import annotations

from typing import List, Optional

from orchestrator.services import cumulative_harvested_kg, in_reactor_kg, hours_to_steps
from orchestrator.tools._server import mcp, sessions
from orchestrator.tools._helpers import get_env_or_raise, with_session


@mcp.tool()
@with_session
def observe_batch(session_id: str) -> dict:
    """Get current bioreactor sensor readings and recipe defaults.

    Returns all observable process variables: substrate (glucose), dissolved
    oxygen, penicillin concentration, biomass, volume, temperature, pH,
    viscosity, off-gas composition, PAA, and ammonia levels.

    Key indicators to watch:
    - Dissolved oxygen < 0.5 mg/L -> oxygen-limited (bad for growth)
    - Substrate > 5 g/L -> risk of catabolite repression
    - pH outside 5.5-7.5 -> stress on culture
    - Penicillin growth rate (mu_p) -> indicates production phase health

    **Fault transparency:** If any MATLAB or custom faults are currently
    active, the response includes `fault_warnings` listing which variables
    are being overridden and `affected_variables` showing which actuators
    or sensors are compromised. Check these before trusting setpoint
    overrides — a stuck valve means your recipe changes have no effect
    on that variable.

    Args:
        session_id: Session ID from start_batch.
    """
    env = get_env_or_raise(session_id)
    obs = env.get_observation()
    recipe = env.get_recipe_defaults()
    stepper = env._stepper

    result = {
        "observation": obs.to_dict(),
        "recipe_defaults": recipe,
    }

    # Fault transparency: warn if any faults are overriding setpoints
    from indpensim.control.faults import get_fault_info as _info
    fault_info = _info(
        k=stepper.k,
        matlab_fault_type=stepper.ctrl_flags.Faults,
        custom_faults=stepper.custom_faults,
    )
    if fault_info["any_fault_active"]:
        warnings = []
        for mf in fault_info["matlab_active"]:
            var = mf["variable"]
            if var in ("T_error", "pH_error"):
                warnings.append(
                    f"Sensor fault active: {mf['description']} "
                    f"(current error: {mf.get('current_error', '?')})"
                )
            else:
                warnings.append(
                    f"\u26a0 {var} override ineffective: {mf['description']} "
                    f"\u2014 valve stuck at {mf['stuck_value']}"
                )
        for cf in fault_info["custom_faults"]:
            var = cf["variable"]
            if cf["fault_type"] == "sensor_drift":
                warnings.append(
                    f"Sensor drift active on {var}: "
                    f"current drift = {cf.get('current_drift', '?')}"
                )
            else:
                warnings.append(
                    f"\u26a0 {var} override ineffective: {cf['description']} "
                    f"\u2014 stuck at {cf['stuck_value']}"
                )
        result["fault_warnings"] = warnings
        result["affected_variables"] = fault_info["affected_variables"]

    return result


@mcp.tool()
def observe_multiple(session_ids: List[str]) -> dict:
    """Get current sensor readings for multiple batches at once.

    Returns a summary for each batch: key metrics and whether it's done.
    More efficient than calling observe_batch N times.

    Args:
        session_ids: List of session IDs to observe.
    """
    results = []
    for sid in session_ids:
        try:
            env = sessions.get(sid)
            obs = env.get_observation()
            results.append({
                "session_id": sid,
                "time_hours": obs.time_hours,
                "step": obs.step,
                "done": obs.done,
                "penicillin": obs.penicillin,
                "biomass": obs.biomass,
                "substrate": obs.substrate,
                "dissolved_oxygen": obs.dissolved_oxygen,
                "temperature": obs.temperature,
                "ph": obs.ph,
                "mu_x": obs.mu_x,
                "mu_p": obs.mu_p,
                "volume": obs.volume,
            })
        except KeyError:
            results.append({"session_id": sid, "error": "session not found"})

    return {"batches": results}


@mcp.tool()
@with_session
def get_batch_summary(session_id: str) -> dict:
    """Get production metrics and yield analysis for the current batch.

    Returns key performance indicators:
    - Current penicillin concentration [g/L]
    - Biomass concentration [g/L]
    - Volume [L]
    - Time elapsed [h]
    - Estimated total penicillin in reactor [g]

    Args:
        session_id: Session ID from start_batch.
    """
    env = get_env_or_raise(session_id)
    obs = env.get_observation()
    df = env.get_history()

    reactor_kg = in_reactor_kg(obs)
    harvested_kg = cumulative_harvested_kg(df)

    return {
        "time_hours": obs.time_hours,
        "step": obs.step,
        "done": obs.done,
        "penicillin_g_per_L": obs.penicillin,
        "in_reactor_kg": reactor_kg,
        "harvested_kg": harvested_kg,
        "total_yield_kg": reactor_kg + harvested_kg,
        "biomass_g_per_L": obs.biomass,
        "substrate_g_per_L": obs.substrate,
        "volume_L": obs.volume,
        "temperature_K": obs.temperature,
        "ph": obs.ph,
        "dissolved_oxygen_mg_per_L": obs.dissolved_oxygen,
        "mu_x": obs.mu_x,
        "mu_p": obs.mu_p,
    }


@mcp.tool()
@with_session
def get_history(
    session_id: str,
    variables: Optional[List[str]] = None,
    from_hour: Optional[float] = None,
    to_hour: Optional[float] = None,
    every_n: int = 1,
) -> dict:
    """Get historical time series data from the batch.

    Returns arrays of past values so you can see trends, detect phase
    transitions, and compare periods. Essential for understanding what
    happened and why.

    **Important**: A full 230h batch has ~1150 points x 30+ variables.
    Requesting all variables at full resolution produces very large output.
    Use `variables` to select only what you need, and `every_n=5` for
    hourly resolution (recommended for most analysis).

    Available variables: time_hours, substrate, dissolved_oxygen, penicillin,
    biomass, volume, temperature, ph, viscosity, co2_offgas, o2_offgas,
    paa, nh3, mu_x, mu_p, a0, a1, a3, a4, Fs, Fg, Foil, Fpaa, Fw,
    Fa, Fb, Fc, Fh, pressure, Fremoved.

    Args:
        session_id: Session ID from start_batch.
        variables: List of variable names to return. None = all (use sparingly).
        from_hour: Start of time window [hours]. None = from beginning.
        to_hour: End of time window [hours]. None = to current time.
        every_n: Return every Nth point (for downsampling). Default 1 = all.
            Use every_n=5 for hourly data, every_n=25 for 5-hourly.

    Returns:
        Dict with requested time series arrays and metadata.
    """
    env = get_env_or_raise(session_id)
    df = env.get_history()

    # Time filtering
    if from_hour is not None:
        df = df[df["time_hours"] >= from_hour]
    if to_hour is not None:
        df = df[df["time_hours"] <= to_hour]

    # Downsampling
    if every_n > 1:
        df = df.iloc[::every_n]

    # Variable selection
    if variables is not None:
        cols = ["time_hours"] + [v for v in variables if v != "time_hours" and v in df.columns]
        missing = [v for v in variables if v not in df.columns and v != "time_hours"]
        df = df[cols]
    else:
        missing = []

    result = {
        "n_points": len(df),
        "time_range": [float(df["time_hours"].iloc[0]), float(df["time_hours"].iloc[-1])] if len(df) > 0 else [],
        "data": {col: df[col].tolist() for col in df.columns},
    }
    if missing:
        result["missing_variables"] = missing

    return result


@mcp.tool()
@with_session
def get_recipe(session_id: str, at_hour: Optional[float] = None) -> dict:
    """Show the SBC recipe setpoints at the current or specified time.

    The SBC (Sequential Batch Control) recipe is the autopilot program
    that sets feed rates, aeration, and pressure at each time step.
    Understanding the recipe helps you decide what to override and when.

    Recipe variables: Fs (substrate), Fg (aeration), Foil (oil),
    pressure, F_discharge (harvest), Fw (water), Fpaa (PAA precursor).

    Args:
        session_id: Session ID from start_batch.
        at_hour: Show recipe at this hour. None = current time.

    Returns:
        Recipe setpoints and current time info.
    """
    env = get_env_or_raise(session_id)
    obs = env.get_observation()

    if at_hour is not None:
        step = hours_to_steps(at_hour)
    else:
        step = obs.step

    from indpensim.control.sbc import get_sbc_inputs
    recipe = get_sbc_inputs(step)

    return {
        "step": step,
        "time_hours": step * 0.2,
        "recipe": recipe,
        "current_time_hours": obs.time_hours,
    }


@mcp.tool()
def list_batches() -> dict:
    """List all active fermentation sessions with key metrics.

    Shows session IDs, current time, key process variables, and whether
    each batch is complete. Use this to manage multiple concurrent batches.

    Returns:
        List of active sessions with status and metrics.
    """
    session_list = sessions.list_sessions()
    results = []
    for entry in session_list:
        sid = entry["session_id"]
        try:
            env = sessions.get(sid)
            obs = env.get_observation()
            results.append({
                "session_id": sid,
                "time_hours": obs.time_hours,
                "step": obs.step,
                "done": obs.done,
                "penicillin_g_per_L": round(obs.penicillin, 3),
                "biomass_g_per_L": round(obs.biomass, 2),
                "volume_L": round(obs.volume, 0),
                "penicillin_total_kg": round(obs.penicillin * obs.volume / 1000, 1),
            })
        except KeyError:
            results.append({"session_id": sid, "error": "expired"})

    return {"n_active": len(results), "batches": results}
