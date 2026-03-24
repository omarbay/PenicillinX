"""Control tools — single-step adjustments, multi-step advance, and harvest."""

from __future__ import annotations

from typing import Optional

from orchestrator.services import resolve_step_count, drain_reactor
from orchestrator.schemas import Action
from orchestrator.services.formatting import step_result
from orchestrator.tools._server import mcp, sessions
from orchestrator.tools._helpers import build_setpoint_action, get_env_or_raise, with_session


@mcp.tool()
@with_session
def adjust_feeds(
    session_id: str,
    substrate_rate: Optional[float] = None,
    oil_rate: Optional[float] = None,
    paa_rate: Optional[float] = None,
    water_rate: Optional[float] = None,
    aeration_rate: Optional[float] = None,
    pressure: Optional[float] = None,
    harvest_rate: Optional[float] = None,
) -> dict:
    """Adjust feed rates and advance one time step (12 minutes).

    Controls what goes INTO the bioreactor. PID controllers automatically
    handle pH (acid/base) and temperature (heating/cooling).

    Feed strategy guidance:
    - Substrate (glucose): Main carbon source. Start ~30 L/h, ramp to
      ~100 L/h during growth phase. Too much -> catabolite repression,
      too little -> starvation.
    - PAA (phenylacetic acid): Penicillin precursor. Must maintain 0.5-5 g/L.
      Without PAA, penicillin production stops.
    - Oil: Antifoam and secondary carbon source. ~5-15 L/h typical.
    - Water: Dilution/volume control. Use sparingly.
    - Aeration: Oxygen supply. Increase if DO2 drops below 1 mg/L.

    Args:
        session_id: Session ID from start_batch.
        substrate_rate: Glucose feed [L/h], range 0-200.
        oil_rate: Oil feed [L/h], range 0-50.
        paa_rate: PAA feed [L/h], range 0-20.
        water_rate: Water [L/h], range 0-1000.
        aeration_rate: Air flow [m\u00b3/min], range 0-100.
        pressure: Head pressure [bar], range 0.5-2.0.
        harvest_rate: Product removal [L/h], range 0-5000.

    Returns:
        Updated observation and reward info.
    """
    env = get_env_or_raise(session_id)
    action = build_setpoint_action(
        substrate_rate=substrate_rate,
        aeration_rate=aeration_rate,
        oil_rate=oil_rate,
        paa_rate=paa_rate,
        water_rate=water_rate,
        pressure=pressure,
        harvest_rate=harvest_rate,
    )
    obs, reward, done, info = env.step(action)
    return step_result(obs, reward, done, info)


@mcp.tool()
@with_session
def adjust_environment(
    session_id: str,
    temperature_setpoint: Optional[float] = None,
    ph_setpoint: Optional[float] = None,
) -> dict:
    """Change temperature and/or pH setpoints, then advance one step.

    PID controllers adjust heating/cooling water and acid/base to reach
    the new setpoints. Changes take effect gradually over several steps.

    Guidance:
    - Temperature: 297-299K optimal for growth, 293-295K can slow growth
      but may improve penicillin production in some strains.
    - pH: 6.4-6.6 optimal. Below 5.5 or above 7.5 causes cell stress.
      pH naturally drops during growth (CO2 + organic acids).

    Args:
        session_id: Session ID from start_batch.
        temperature_setpoint: Target temperature [K], range 293-308.
        ph_setpoint: Target pH, range 5.0-8.0.

    Returns:
        Updated observation and reward info.
    """
    env = get_env_or_raise(session_id)
    action = Action(
        mode="setpoint",
        t_setpoint=temperature_setpoint,
        ph_setpoint=ph_setpoint,
    )
    obs, reward, done, info = env.step(action)
    return step_result(obs, reward, done, info)


@mcp.tool()
@with_session
def adjust_all(
    session_id: str,
    substrate_rate: Optional[float] = None,
    oil_rate: Optional[float] = None,
    paa_rate: Optional[float] = None,
    water_rate: Optional[float] = None,
    aeration_rate: Optional[float] = None,
    pressure: Optional[float] = None,
    harvest_rate: Optional[float] = None,
    temperature_setpoint: Optional[float] = None,
    ph_setpoint: Optional[float] = None,
) -> dict:
    """Set feeds AND environment in a single 12-minute step.

    Combines adjust_feeds and adjust_environment so you can change
    substrate rate and temperature setpoint in the same time interval
    without losing a step.

    Any parameter left as None uses the current recipe default.
    See adjust_feeds and adjust_environment for parameter guidance.

    Args:
        session_id: Session ID from start_batch.
        substrate_rate: Glucose feed [L/h], range 0-200.
        oil_rate: Oil feed [L/h], range 0-50.
        paa_rate: PAA feed [L/h], range 0-20.
        water_rate: Water [L/h], range 0-1000.
        aeration_rate: Air flow [m\u00b3/min], range 0-100.
        pressure: Head pressure [bar], range 0.5-2.0.
        harvest_rate: Product removal [L/h], range 0-5000.
        temperature_setpoint: Target temperature [K], range 293-308.
        ph_setpoint: Target pH, range 5.0-8.0.

    Returns:
        Updated observation and reward info.
    """
    env = get_env_or_raise(session_id)
    action = Action(
        mode="setpoint",
        fs_feed_rate=substrate_rate,
        fg_aeration=aeration_rate,
        foil_rate=oil_rate,
        fpaa_rate=paa_rate,
        fw_water=water_rate,
        pressure=pressure,
        fremoved=-abs(harvest_rate) if harvest_rate else None,
        t_setpoint=temperature_setpoint,
        ph_setpoint=ph_setpoint,
    )
    obs, reward, done, info = env.step(action)
    return step_result(obs, reward, done, info)


@mcp.tool()
@with_session
def advance_time(
    session_id: str,
    n_steps: int = 0,
    hours: Optional[float] = None,
    substrate_rate: Optional[float] = None,
    oil_rate: Optional[float] = None,
    paa_rate: Optional[float] = None,
    water_rate: Optional[float] = None,
    aeration_rate: Optional[float] = None,
    pressure: Optional[float] = None,
    harvest_rate: Optional[float] = None,
    temperature_setpoint: Optional[float] = None,
    ph_setpoint: Optional[float] = None,
) -> dict:
    """Advance the simulation N steps, optionally holding controls constant.

    With no control arguments, uses the SBC recipe defaults (autopilot).
    With control arguments, holds those values constant for all N steps
    while PID manages pH and temperature.

    Each step = 12 minutes (0.2 hours). You can specify either n_steps
    or hours (hours is converted to steps automatically).

    **Fault persistence:** Both MATLAB faults and custom faults remain
    active throughout all steps of advance_time. Faults override your
    control arguments on affected variables (last-write-wins). If a
    delayed custom fault activates mid-advance, it takes effect at its
    scheduled step. Use get_faults() or observe_batch() to check which
    variables are currently overridden.

    Examples:
    - advance_time(sid, hours=10) -> skip 10 hours on autopilot
    - advance_time(sid, hours=10, substrate_rate=90) -> hold Fs=90 L/h for 10h
    - advance_time(sid, n_steps=25, temperature_setpoint=296) -> cool 5h

    Args:
        session_id: Session ID from start_batch.
        n_steps: Number of 12-minute steps. Default 0 (use hours instead).
        hours: Hours to advance (converted to steps). Overrides n_steps.
        substrate_rate: Glucose feed [L/h] to hold constant.
        oil_rate: Oil feed [L/h] to hold constant.
        paa_rate: PAA feed [L/h] to hold constant.
        water_rate: Water [L/h] to hold constant.
        aeration_rate: Air flow [m\u00b3/min] to hold constant.
        pressure: Head pressure [bar] to hold constant.
        harvest_rate: Product removal [L/h] to hold constant.
        temperature_setpoint: Target temperature [K] to hold.
        ph_setpoint: Target pH to hold.

    Returns:
        Observation after advancing, delta from start, and time info.
    """
    env = get_env_or_raise(session_id)
    prev_obs = env.get_observation()

    actual_steps = resolve_step_count(n_steps, hours)

    action = Action(
        mode="setpoint",
        n_steps=actual_steps,
        fs_feed_rate=substrate_rate,
        fg_aeration=aeration_rate,
        foil_rate=oil_rate,
        fpaa_rate=paa_rate,
        fw_water=water_rate,
        pressure=pressure,
        fremoved=-abs(harvest_rate) if harvest_rate else None,
        t_setpoint=temperature_setpoint,
        ph_setpoint=ph_setpoint,
    )
    obs, reward, done, info = env.step(action)
    return step_result(obs, reward, done, info, prev_obs=prev_obs)


@mcp.tool()
@with_session
def harvest(
    session_id: str,
    rate_L_per_h: float = 0.0,
    persistent: bool = True,
    drain: bool = False,
) -> dict:
    """Start, adjust, or stop product harvest from the bioreactor.

    Harvesting removes broth (containing penicillin) from the reactor.
    Set rate to 0 to stop harvesting.

    Note: The SBC recipe uses negative values for discharge internally.
    This tool accepts positive values (e.g. 4000 = remove 4000 L/h).

    By default, the harvest rate is **persistent** — it stays in effect
    for all future steps (including run_to_completion and advance_time).
    Set persistent=False for a one-shot adjustment.

    Set drain=True to drain the reactor down to a ~5,000L heel (~5% of
    vessel) at up to 5000 L/h. This is a multi-step operation that
    advances simulation time (~80-110 steps, ~16-22 hours). Returns
    drain_stopped_at_volume_L and drain_steps_taken in the result.

    Strategy:
    - Early harvesting reduces volume but removes product — usually avoid.
    - Late-batch harvesting (after hour ~180) locks in produced penicillin.
    - Continuous harvest with fed-batch can extend productive lifetime.
    - High rates (>2000 L/h) rapidly drain the reactor — use carefully.
    - drain=True is best used at end-of-batch to recover remaining product.

    Args:
        session_id: Session ID from start_batch.
        rate_L_per_h: Harvest rate [L/h], range 0-5000. Set 0 to stop.
        persistent: If True (default), rate stays for all future steps.
        drain: If True, drain reactor to ~5000L heel. Overrides rate.
            Advances time by ~16-22 hours. Returns extra fields:
            drain_stopped_at_volume_L, drain_steps_taken.

    Returns:
        Updated observation and reward info.
    """
    env = get_env_or_raise(session_id)

    if drain:
        prev_obs = env.get_observation()
        dr = drain_reactor(env)
        result = step_result(dr.obs, dr.reward, dr.done, dr.info, prev_obs=prev_obs)
        result["drain_stopped_at_volume_L"] = dr.final_volume_L
        result["drain_steps_taken"] = dr.steps_taken
        return result

    # Convert to internal convention (negative = outflow)
    internal_rate = -abs(rate_L_per_h) if rate_L_per_h > 0 else 0.0

    if persistent:
        current = env._stepper.recipe_overrides or {}
        if rate_L_per_h > 0:
            current["F_discharge"] = internal_rate
        else:
            current.pop("F_discharge", None)
        env.set_recipe(current if current else None)

    prev_obs = env.get_observation()
    action = Action(mode="setpoint", fremoved=internal_rate)
    obs, reward, done, info = env.step(action)
    return step_result(obs, reward, done, info, prev_obs=prev_obs)
