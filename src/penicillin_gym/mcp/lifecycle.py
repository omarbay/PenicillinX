"""Batch lifecycle tools — start, run to completion, run to hour."""

from __future__ import annotations

from typing import List, Optional

from penicillin_gym.sim.api import SimulationConfig
from penicillin_gym.env.gym import FermentationEnv
from penicillin_gym.env.schemas import Action
from penicillin_gym.env.analysis import cumulative_harvested_kg, in_reactor_kg, resolve_step_count
from penicillin_gym.mcp.formatting import step_result
from penicillin_gym.mcp._server import mcp, sessions
from penicillin_gym.mcp._helpers import get_env_or_raise, with_session


@mcp.tool()
def start_batch(
    batch_length: float = 230.0,
    seed: Optional[int] = None,
    faults: int = 0,
) -> dict:
    """Start a new penicillin fermentation batch in a 100,000L bioreactor.

    This initializes a Penicillium chrysogenum fermentation with realistic
    initial conditions: ~0.1 g/L biomass inoculum, 15 g/L glucose, pH 6.5,
    298K (25°C). The batch runs for the specified duration in 12-minute
    intervals (0.2h sampling time).

    **Fault system overview (two independent systems):**

    MATLAB faults (set here at batch start via `faults` param):
    - Hardcoded time windows that fire automatically at predetermined steps.
    - Cannot be injected, modified, or cleared mid-run.
    - To disable: use restore() with clear_matlab_faults=True.
    - Use for: reproducible benchmark scenarios, standardized testing.

    Custom faults (injected mid-run via inject_fault()):
    - Injected at any time, configurable severity/timing/duration.
    - Can be cleared with clear_fault() at any time.
    - Use for: ad-hoc failure testing, agent training scenarios.

    Both fault systems persist through ALL stepping tools (advance_time,
    run_to_hour, run_to_completion). When both are active on the same
    variable, custom faults override MATLAB faults (last-write-wins).
    On different variables, they coexist independently.

    Args:
        batch_length: Total batch duration in hours (default 230h = ~9.6 days).
            Typical industrial penicillin batches run 150-300h.
        seed: Random seed for reproducible results. Controls initial conditions,
            model parameter variations, and process disturbances.
        faults: MATLAB fault scenario (0=none, 1=aeration stuck, 2=pressure
            drop, 3=substrate feed stuck, 4=base pump stuck, 5=coolant failure,
            6=all of above, 7=temperature sensor drift, 8=pH sensor drift).
            These fire at predetermined time windows and persist for the entire
            batch. Use get_faults() to check when windows are active.

    Returns:
        Dict with session_id, initial observation, and action space info.
    """
    config = SimulationConfig(
        batch_length=batch_length,
        faults=faults,
    )
    session_id = sessions.create(config=config, seed=seed)
    env = get_env_or_raise(session_id)
    obs = env.reset(seed=seed)

    # Log batch start event
    stepper = env._stepper
    stepper.event_log.append({
        "step": 0,
        "time_hours": 0.0,
        "event": "batch_started",
        "batch_length": batch_length,
        "seed": env.config.seed,
        "matlab_faults": faults,
    })

    result = {
        "session_id": session_id,
        "observation": obs.to_dict(),
        "action_space": FermentationEnv.action_space_info(),
        "info": {
            "batch_length_hours": batch_length,
            "step_size_hours": 0.2,
            "total_steps": int(batch_length / 0.2),
            "seed": env.config.seed,
        },
    }

    # Include fault info if faults are configured
    if faults != 0:
        from penicillin_gym.sim.control.faults import _FAULT_DESCRIPTIONS
        result["fault_info"] = {
            "type": faults,
            "description": _FAULT_DESCRIPTIONS.get(faults, f"fault type {faults}"),
            "note": (
                "MATLAB faults activate at predetermined time windows. "
                "Use get_faults() to check if a fault is currently active. "
                "Use inject_fault() to add custom faults at specific times."
            ),
        }

    return result


@mcp.tool()
def start_batches(
    n_batches: int,
    batch_length: float = 230.0,
    base_seed: int = 42,
    faults: int = 0,
    faults_list: Optional[List[int]] = None,
) -> dict:
    """Start multiple fermentation batches at once.

    Creates N independent batches with consecutive seeds (base_seed,
    base_seed+1, ...). Useful for comparing strategies or running
    parallel experiments.

    Args:
        n_batches: Number of batches to create (1-20).
        batch_length: Duration for all batches [hours].
        base_seed: Starting seed. Batch i gets seed base_seed + i.
        faults: Fault scenario applied to all batches (default).
        faults_list: Per-batch fault scenarios (overrides faults).
            Length must match n_batches. Example: [0, 1, 5] for
            3 batches with no-fault, aeration, and coolant failure.

    Returns:
        List of session IDs and initial observations.
    """
    n_batches = min(n_batches, 20)
    results = []
    for i in range(n_batches):
        seed_i = base_seed + i
        batch_faults = faults_list[i] if faults_list and i < len(faults_list) else faults
        config = SimulationConfig(batch_length=batch_length, faults=batch_faults)
        sid = sessions.create(config=config, seed=seed_i)
        env = sessions.get(sid)
        obs = env.reset(seed=seed_i)
        results.append({
            "session_id": sid,
            "seed": env.config.seed,
            "faults": batch_faults,
            "observation": obs.to_dict(),
        })

    return {
        "n_batches": len(results),
        "batches": results,
    }


@mcp.tool()
@with_session
def run_to_completion(
    session_id: str,
    temperature_setpoint: Optional[float] = None,
    ph_setpoint: Optional[float] = None,
    _env=None,
) -> dict:
    """Finish the batch using the current recipe (fast path).

    Runs all remaining steps with PID control and the SBC recipe plus
    any active recipe_overrides (from set_recipe or persistent harvest).
    Returns final yield statistics.

    Optionally set temperature_setpoint or ph_setpoint to hold for the
    remaining batch. These are applied as persistent recipe overrides
    before running, so they take effect immediately.

    Use this when you're satisfied with the current settings and want to
    see the final outcome without further intervention.

    **Fault persistence:** Both MATLAB faults and custom faults remain
    active throughout run_to_completion. MATLAB faults fire at their
    predetermined windows; custom faults apply at every step where they
    are active. To run fault-free, call clear_fault() before this, or
    restore a snapshot with clear_faults=True / clear_matlab_faults=True.

    Args:
        session_id: Session ID from start_batch.
        temperature_setpoint: Hold this temperature [K] for remaining batch.
        ph_setpoint: Hold this pH for remaining batch.
    """
    env = _env

    # Apply T/pH overrides as persistent setpoints if specified
    if temperature_setpoint is not None or ph_setpoint is not None:
        current = env._stepper.recipe_overrides or {}
        if temperature_setpoint is not None:
            current["T_setpoint"] = temperature_setpoint
        if ph_setpoint is not None:
            current["pH_setpoint"] = ph_setpoint
        env.set_recipe(current)
        # Run step-by-step with T/pH overrides
        while not env.done:
            action = Action(
                mode="setpoint",
                t_setpoint=temperature_setpoint,
                ph_setpoint=ph_setpoint,
            )
            try:
                obs, reward, done, info = env.step(action)
            except (ValueError, RuntimeError):
                break
        obs = env.get_observation()
        df = env.get_history()
        harvested_kg = cumulative_harvested_kg(df)
        reactor_kg = in_reactor_kg(obs)
        return {
            "done": True,
            "stats": {
                "penicillin_harvested_during_batch_kg": harvested_kg,
                "penicillin_at_end_kg": reactor_kg,
                "total_penicillin_yield_kg": reactor_kg + harvested_kg,
                "batch_length_hours": obs.time_hours,
            },
            "final_state": {
                "penicillin_g_per_L": obs.penicillin,
                "biomass_g_per_L": obs.biomass,
                "volume_L": obs.volume,
            },
        }

    result = env.run_to_completion()

    return {
        "done": True,
        "stats": {
            "penicillin_harvested_during_batch_kg": abs(result.stats.penicillin_harvested_during_batch / 1000),
            "penicillin_at_end_kg": result.stats.penicillin_harvested_end_of_batch / 1000,
            "total_penicillin_yield_kg": result.stats.penicillin_yield_total / 1000,
            "batch_length_hours": result.stats.batch_length,
        },
        "final_state": {
            "penicillin_g_per_L": float(result.data.P.y[-1]),
            "biomass_g_per_L": float(result.data.X.y[-1]),
            "volume_L": float(result.data.V.y[-1]),
        },
    }


@mcp.tool()
@with_session
def run_to_hour(
    session_id: str,
    target_hour: float,
    substrate_rate: Optional[float] = None,
    oil_rate: Optional[float] = None,
    paa_rate: Optional[float] = None,
    aeration_rate: Optional[float] = None,
    harvest_rate: Optional[float] = None,
    temperature_setpoint: Optional[float] = None,
    ph_setpoint: Optional[float] = None,
    _env=None,
) -> dict:
    """Run the batch forward to a specific hour, optionally with overrides.

    Like advance_time but you specify a target hour instead of step count.
    Any control overrides are held constant for all steps.
    If the batch is already past target_hour, returns current state.

    **Fault persistence:** Both MATLAB faults and custom faults remain
    active throughout run_to_hour. If a fault activates mid-way (e.g.,
    a custom fault with at_hour=80 while running to hour 100), it will
    take effect at its scheduled time. Your control overrides are applied
    first, then any active faults override the affected variables.

    Args:
        session_id: Session ID from start_batch.
        target_hour: Target simulation time [hours].
        substrate_rate: Glucose feed [L/h] to hold constant.
        oil_rate: Oil feed [L/h] to hold constant.
        paa_rate: PAA feed [L/h] to hold constant.
        aeration_rate: Air flow [m³/min] to hold constant.
        harvest_rate: Harvest rate [L/h] to hold constant.
        temperature_setpoint: Target temperature [K] to hold.
        ph_setpoint: Target pH to hold.

    Returns:
        Observation at target hour, delta from start, and time info.
    """
    env = _env
    prev_obs = env.get_observation()
    current_hour = prev_obs.time_hours

    if current_hour >= target_hour or env.done:
        return {
            "observation": prev_obs.to_dict(),
            "done": env.done,
            "info": {"step": prev_obs.step, "time_hours": current_hour},
            "message": f"Already at t={current_hour:.1f}h (target was {target_hour}h).",
        }

    n_steps = max(1, round((target_hour - current_hour) / 0.2))
    action = Action(
        mode="setpoint",
        n_steps=n_steps,
        fs_feed_rate=substrate_rate,
        fg_aeration=aeration_rate,
        foil_rate=oil_rate,
        fpaa_rate=paa_rate,
        fremoved=-abs(harvest_rate) if harvest_rate else None,
        t_setpoint=temperature_setpoint,
        ph_setpoint=ph_setpoint,
    )
    obs, reward, done, info = env.step(action)
    return step_result(obs, reward, done, info, prev_obs=prev_obs)
