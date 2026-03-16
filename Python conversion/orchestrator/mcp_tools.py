"""MCP tool server for LLM agents to control fermentation simulations.

Provides tools designed for LLM reasoning about fermentation processes.
Tool descriptions include domain knowledge so the LLM understands what
it's controlling without needing a fermentation textbook.

Usage:
    python -m orchestrator.mcp_tools          # stdio transport
    python -m orchestrator.mcp_tools --sse     # SSE transport

Requires: pip install mcp
"""

from __future__ import annotations

import copy
import statistics
from typing import Dict, List, Optional

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    raise ImportError(
        "MCP server requires the 'mcp' package. Install with: pip install mcp"
    )

from indpensim.api import SimulationConfig, simulate_multiple_batches
from orchestrator.env import FermentationEnv
from orchestrator.schemas import Action, Observation
from orchestrator.session import SessionManager

# ---- Server & shared state ----

mcp = FastMCP(
    "IndPenSim Fermentation Simulator",
    instructions=(
        "Control a 100,000L industrial penicillin fermentation bioreactor. "
        "Manage substrate feeding, aeration, temperature, pH, and harvesting "
        "to maximize penicillin yield over a 230-hour batch."
    ),
)

sessions = SessionManager(max_sessions=50, ttl_seconds=7200)

# Snapshot storage: {snapshot_name: (session_id, deepcopy of stepper)}
_snapshots: Dict[str, tuple] = {}


# ---- Helper for standard step result ----

def _cumulative_harvested_kg(env: FermentationEnv) -> float:
    """Estimate cumulative penicillin harvested (kg) from history.

    SBC recipe uses negative Fremoved for discharge. We integrate
    |Fremoved| * penicillin_concentration * dt to get total harvested mass.
    """
    df = env.get_history()
    if "Fremoved" not in df.columns or "penicillin" not in df.columns:
        return 0.0
    h = 0.2  # hours per step
    # Fremoved is negative for outflow; take abs value
    removed_L_per_step = df["Fremoved"].abs() * h  # L removed per step
    pen_g_per_L = df["penicillin"]
    harvested_g = (removed_L_per_step * pen_g_per_L).sum()
    return float(harvested_g) / 1000  # kg


def _step_result(obs: Observation, reward, done: bool, info: dict,
                  prev_obs: Optional[Observation] = None) -> dict:
    result = {
        "observation": obs.to_dict(),
        "reward": {"total": reward.total, "components": reward.components},
        "done": done,
        "info": info,
    }
    # Include delta if we have a previous observation
    if prev_obs is not None:
        result["delta"] = {
            "hours": round(obs.time_hours - prev_obs.time_hours, 2),
            "penicillin": round(obs.penicillin - prev_obs.penicillin, 4),
            "biomass": round(obs.biomass - prev_obs.biomass, 4),
            "substrate": round(obs.substrate - prev_obs.substrate, 4),
            "volume": round(obs.volume - prev_obs.volume, 1),
            "dissolved_oxygen": round(obs.dissolved_oxygen - prev_obs.dissolved_oxygen, 3),
        }
    return result


# ============================================================
# Batch lifecycle
# ============================================================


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
    env = sessions.get(session_id)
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
        from indpensim.control.faults import _FAULT_DESCRIPTIONS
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
        seed = base_seed + i
        batch_faults = faults_list[i] if faults_list and i < len(faults_list) else faults
        config = SimulationConfig(batch_length=batch_length, faults=batch_faults)
        sid = sessions.create(config=config, seed=seed)
        env = sessions.get(sid)
        obs = env.reset(seed=seed)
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
def run_to_completion(
    session_id: str,
    temperature_setpoint: Optional[float] = None,
    ph_setpoint: Optional[float] = None,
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
    env = sessions.get(session_id)

    # Apply T/pH overrides as persistent setpoints if specified
    if temperature_setpoint is not None or ph_setpoint is not None:
        current = env._stepper.recipe_overrides or {}
        if temperature_setpoint is not None:
            current["T_setpoint"] = temperature_setpoint
        if ph_setpoint is not None:
            current["pH_setpoint"] = ph_setpoint
        env.set_recipe(current)
        # Run step-by-step with T/pH overrides
        prev_obs = env.get_observation()
        while not env.done:
            action = Action(
                mode="setpoint",
                t_setpoint=temperature_setpoint,
                ph_setpoint=ph_setpoint,
            )
            try:
                obs, reward, done, info = env.step(action)
            except (ValueError, RuntimeError):
                # ODE solver failed (e.g. low volume from persistent harvest)
                break
        obs = env.get_observation()
        in_reactor_kg = obs.penicillin * obs.volume / 1000
        harvested_kg = _cumulative_harvested_kg(env)
        return {
            "done": True,
            "stats": {
                "penicillin_harvested_during_batch_kg": harvested_kg,
                "penicillin_at_end_kg": in_reactor_kg,
                "total_penicillin_yield_kg": in_reactor_kg + harvested_kg,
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
    env = sessions.get(session_id)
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
    return _step_result(obs, reward, done, info, prev_obs=prev_obs)


# ============================================================
# Observation & monitoring
# ============================================================


@mcp.tool()
def observe_batch(session_id: str) -> dict:
    """Get current bioreactor sensor readings and recipe defaults.

    Returns all observable process variables: substrate (glucose), dissolved
    oxygen, penicillin concentration, biomass, volume, temperature, pH,
    viscosity, off-gas composition, PAA, and ammonia levels.

    Key indicators to watch:
    - Dissolved oxygen < 0.5 mg/L → oxygen-limited (bad for growth)
    - Substrate > 5 g/L → risk of catabolite repression
    - pH outside 5.5-7.5 → stress on culture
    - Penicillin growth rate (mu_p) → indicates production phase health

    **Fault transparency:** If any MATLAB or custom faults are currently
    active, the response includes `fault_warnings` listing which variables
    are being overridden and `affected_variables` showing which actuators
    or sensors are compromised. Check these before trusting setpoint
    overrides — a stuck valve means your recipe changes have no effect
    on that variable.

    Args:
        session_id: Session ID from start_batch.
    """
    env = sessions.get(session_id)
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
                    f"⚠ {var} override ineffective: {mf['description']} "
                    f"— valve stuck at {mf['stuck_value']}"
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
                    f"⚠ {var} override ineffective: {cf['description']} "
                    f"— stuck at {cf['stuck_value']}"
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
    env = sessions.get(session_id)
    obs = env.get_observation()

    in_reactor_kg = obs.penicillin * obs.volume / 1000
    harvested_kg = _cumulative_harvested_kg(env)
    total_yield_kg = in_reactor_kg + harvested_kg

    return {
        "time_hours": obs.time_hours,
        "step": obs.step,
        "done": obs.done,
        "penicillin_g_per_L": obs.penicillin,
        "in_reactor_kg": in_reactor_kg,
        "harvested_kg": harvested_kg,
        "total_yield_kg": total_yield_kg,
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

    **Important**: A full 230h batch has ~1150 points × 30+ variables.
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
    env = sessions.get(session_id)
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
        # Always include time_hours for context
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
    env = sessions.get(session_id)
    obs = env.get_observation()

    if at_hour is not None:
        # Convert hour to step index
        step = max(1, int(at_hour / 0.2))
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


# ============================================================
# Control — single-step
# ============================================================


@mcp.tool()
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
      ~100 L/h during growth phase. Too much → catabolite repression,
      too little → starvation.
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
        aeration_rate: Air flow [m³/min], range 0-100.
        pressure: Head pressure [bar], range 0.5-2.0.
        harvest_rate: Product removal [L/h], range 0-5000.

    Returns:
        Updated observation and reward info.
    """
    env = sessions.get(session_id)
    action = Action(
        mode="setpoint",
        fs_feed_rate=substrate_rate,
        fg_aeration=aeration_rate,
        foil_rate=oil_rate,
        fpaa_rate=paa_rate,
        fw_water=water_rate,
        pressure=pressure,
        fremoved=-abs(harvest_rate) if harvest_rate else None,
    )
    obs, reward, done, info = env.step(action)
    return _step_result(obs, reward, done, info)


@mcp.tool()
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
    env = sessions.get(session_id)
    action = Action(
        mode="setpoint",
        t_setpoint=temperature_setpoint,
        ph_setpoint=ph_setpoint,
    )
    obs, reward, done, info = env.step(action)
    return _step_result(obs, reward, done, info)


@mcp.tool()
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
        aeration_rate: Air flow [m³/min], range 0-100.
        pressure: Head pressure [bar], range 0.5-2.0.
        harvest_rate: Product removal [L/h], range 0-5000.
        temperature_setpoint: Target temperature [K], range 293-308.
        ph_setpoint: Target pH, range 5.0-8.0.

    Returns:
        Updated observation and reward info.
    """
    env = sessions.get(session_id)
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
    return _step_result(obs, reward, done, info)


# ============================================================
# Control — multi-step
# ============================================================


@mcp.tool()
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
    - advance_time(sid, hours=10) → skip 10 hours on autopilot
    - advance_time(sid, hours=10, substrate_rate=90) → hold Fs=90 L/h for 10h
    - advance_time(sid, n_steps=25, temperature_setpoint=296) → cool 5h

    Args:
        session_id: Session ID from start_batch.
        n_steps: Number of 12-minute steps. Default 0 (use hours instead).
        hours: Hours to advance (converted to steps). Overrides n_steps.
        substrate_rate: Glucose feed [L/h] to hold constant.
        oil_rate: Oil feed [L/h] to hold constant.
        paa_rate: PAA feed [L/h] to hold constant.
        water_rate: Water [L/h] to hold constant.
        aeration_rate: Air flow [m³/min] to hold constant.
        pressure: Head pressure [bar] to hold constant.
        harvest_rate: Product removal [L/h] to hold constant.
        temperature_setpoint: Target temperature [K] to hold.
        ph_setpoint: Target pH to hold.

    Returns:
        Observation after advancing, delta from start, and time info.
    """
    env = sessions.get(session_id)
    prev_obs = env.get_observation()

    # Resolve step count: hours takes precedence, default to 1 if neither
    if hours is not None:
        actual_steps = max(1, round(hours / 0.2))
    elif n_steps > 0:
        actual_steps = n_steps
    else:
        actual_steps = 1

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
    return _step_result(obs, reward, done, info, prev_obs=prev_obs)


@mcp.tool()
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
    env = sessions.get(session_id)

    if drain:
        # Drain at max realistic discharge rate (5000 L/h, matching
        # industrial pump capacity for a 100,000L vessel). At ~80,000L
        # this takes ~16 hours (~80 steps). Stops at 5,000L heel (~5%
        # of vessel). At low volumes the ODE solver may struggle with
        # specific rates, so we retry with fallback rates if needed.
        HEEL_VOLUME = 5_000.0  # L — minimum target volume
        FALLBACK_RATES = [3000.0, 1500.0, 100.0]
        prev_obs = env.get_observation()
        obs = prev_obs
        reward, done, info = None, False, {}
        steps_taken = 0
        while not env.done:
            cur_obs = env.get_observation()
            vol = cur_obs.volume
            if vol <= HEEL_VOLUME:
                break
            # Primary rate: 5000 L/h above 20kL, scales with volume below
            primary_rate = min(5000.0, vol * 0.25)
            stepped = False
            for rate in [primary_rate] + FALLBACK_RATES:
                action = Action(mode="setpoint", fremoved=-rate)
                try:
                    obs, reward, done, info = env.step(action)
                    steps_taken += 1
                    stepped = True
                    break
                except Exception:
                    continue
            if not stepped:
                break  # all rates failed — stop draining
        result = _step_result(obs, reward, done, info, prev_obs=prev_obs)
        result["drain_stopped_at_volume_L"] = float(env.get_observation().volume)
        result["drain_steps_taken"] = steps_taken
        return result

    # Convert to internal convention (negative = outflow)
    internal_rate = -abs(rate_L_per_h) if rate_L_per_h > 0 else 0.0

    if persistent:
        # Make it stick via recipe override
        current = env._stepper.recipe_overrides or {}
        if rate_L_per_h > 0:
            current["F_discharge"] = internal_rate
        else:
            current.pop("F_discharge", None)
        env.set_recipe(current if current else None)

    prev_obs = env.get_observation()
    action = Action(mode="setpoint", fremoved=internal_rate)
    obs, reward, done, info = env.step(action)
    return _step_result(obs, reward, done, info, prev_obs=prev_obs)


# ============================================================
# Experiments — full-batch vmap (no agent intervention)
# ============================================================


@mcp.tool()
def run_experiment(
    n_batches: int = 10,
    batch_length: float = 230.0,
    base_seed: int = 42,
    faults: int = 0,
) -> dict:
    """Run N full batches on autopilot and return yield statistics.

    Uses JAX vmap for parallel execution — much faster than running
    batches one at a time. Each batch gets the default SBC recipe with
    no agent intervention. Results show the distribution of outcomes
    across different random seeds.

    Use this to:
    - Establish a baseline: "What yield do I get without intervention?"
    - Compare fault scenarios: run_experiment(faults=0) vs run_experiment(faults=3)
    - Understand variability across seeds before deciding where to intervene

    Args:
        n_batches: Number of batches to simulate (1-100). Default 10.
        batch_length: Batch duration in hours. Default 230h.
        base_seed: Starting seed. Batch i gets seed base_seed + i.
        faults: Fault scenario applied to all batches (0-8).

    Returns:
        Summary statistics and per-batch yield breakdown.
    """
    n_batches = max(1, min(n_batches, 100))

    results = simulate_multiple_batches(
        n_batches=n_batches,
        base_seed=base_seed,
        batch_length=batch_length,
        faults=faults,
    )

    yields_kg = [r.stats.penicillin_yield_total / 1000 for r in results]
    final_P = [float(r.data.P.y[-1]) for r in results]
    final_X = [float(r.data.X.y[-1]) for r in results]
    final_V = [float(r.data.V.y[-1]) for r in results]

    mean_yield = statistics.mean(yields_kg)
    std_yield = statistics.stdev(yields_kg) if len(yields_kg) > 1 else 0.0

    per_batch = []
    for i, r in enumerate(results):
        per_batch.append({
            "batch": i + 1,
            "seed": base_seed + i,
            "yield_kg": round(yields_kg[i], 1),
            "final_P_g_per_L": round(final_P[i], 3),
            "final_X_g_per_L": round(final_X[i], 2),
            "final_V_L": round(final_V[i], 0),
        })

    return {
        "n_batches": n_batches,
        "faults": faults,
        "summary": {
            "mean_yield_kg": round(mean_yield, 1),
            "std_yield_kg": round(std_yield, 1),
            "min_yield_kg": round(min(yields_kg), 1),
            "max_yield_kg": round(max(yields_kg), 1),
            "mean_final_P_g_per_L": round(statistics.mean(final_P), 3),
            "mean_final_X_g_per_L": round(statistics.mean(final_X), 2),
        },
        "batches": per_batch,
    }


# ============================================================
# Recipe modification
# ============================================================


@mcp.tool()
def set_recipe(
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
    clear: bool = False,
) -> dict:
    """Permanently modify the SBC recipe for this batch.

    Unlike adjust_feeds (which overrides for one step), set_recipe changes
    what the autopilot does for ALL future steps. This is how you'd say
    "change substrate from 80 to 100 L/h for the rest of the batch" or
    "hold temperature at 296K from now on."

    The override replaces the recipe value at every step — the original
    SBC time-varying profile is overridden for that variable. Other
    variables continue to follow the SBC recipe.

    Temperature and pH setpoints set here persist through advance_time,
    run_to_hour, and run_to_completion. This is the recommended way to
    make lasting setpoint changes.

    **Interaction with faults:** If an active fault (MATLAB or custom) is
    overriding the same variable you're setting here, the fault wins.
    Your recipe override is applied first, but the fault overrides it in
    the same step. The response includes `fault_warnings` listing any
    variables where your override is ineffective due to active faults.
    Clear the fault first (clear_fault or restore with clear flags) to
    regain control of the affected variable.

    Set clear=True to remove all overrides and revert to the default recipe.
    Note: clear=True only removes recipe overrides, not faults.

    Args:
        session_id: Session ID from start_batch.
        substrate_rate: Override Fs [L/h] for all future steps.
        oil_rate: Override Foil [L/h] for all future steps.
        paa_rate: Override Fpaa [L/h] for all future steps.
        water_rate: Override Fw [L/h] for all future steps.
        aeration_rate: Override Fg [m³/min] for all future steps.
        pressure: Override pressure [bar] for all future steps.
        harvest_rate: Override F_discharge [L/h] for all future steps.
        temperature_setpoint: Override temperature [K] for all future steps.
        ph_setpoint: Override pH for all future steps.
        clear: If True, remove all overrides.

    Returns:
        Current recipe overrides and the effective recipe at this step.
    """
    env = sessions.get(session_id)

    if clear:
        env.set_recipe(None)
        return {
            "overrides": {},
            "effective_recipe": env.get_recipe_defaults(),
            "message": "Recipe overrides cleared — reverted to SBC defaults.",
        }

    # Build overrides dict from non-None args
    new_overrides = {}
    for val, sbc_key in [
        (substrate_rate, "Fs"),
        (oil_rate, "Foil"),
        (paa_rate, "Fpaa"),
        (water_rate, "Fw"),
        (aeration_rate, "Fg"),
        (pressure, "pressure"),
        (-abs(harvest_rate) if harvest_rate else None, "F_discharge"),
        (temperature_setpoint, "T_setpoint"),
        (ph_setpoint, "pH_setpoint"),
    ]:
        if val is not None:
            new_overrides[sbc_key] = val

    # Merge with existing overrides (if any)
    current = env._stepper.recipe_overrides or {}
    current.update(new_overrides)
    env.set_recipe(current)

    # Log event
    obs = env.get_observation()
    stepper = env._stepper

    # Warn if any overridden variables are affected by active faults
    from indpensim.control.faults import get_fault_info as _info
    fault_info = _info(stepper.k, stepper.ctrl_flags.Faults, stepper.custom_faults)
    ineffective = []
    for var in new_overrides:
        if var in fault_info["affected_variables"]:
            ineffective.append(var)

    stepper.event_log.append({
        "step": stepper.k,
        "time_hours": obs.time_hours,
        "event": "recipe_override_applied",
        "overrides": new_overrides,
        "ineffective_due_to_fault": ineffective,
    })

    result = {
        "overrides": current,
        "effective_recipe": env.get_recipe_defaults(),
        "message": f"Recipe updated: {list(new_overrides.keys())} overridden.",
    }

    if ineffective:
        result["fault_warnings"] = [
            f"⚠ Override on '{v}' may be ineffective — active fault on this variable"
            for v in ineffective
        ]

    return result


# ============================================================
# Snapshot / restore (branching)
# ============================================================


@mcp.tool()
def snapshot(session_id: str, name: str) -> dict:
    """Save the current reactor state so you can branch from it later.

    Creates a deep copy of the entire simulation state at this moment,
    including all custom faults, MATLAB fault configuration, recipe
    overrides, and event log. Use restore() to return to this point
    and try a different strategy without re-running from the beginning.

    The snapshot is an independent copy — modifying the original session
    (injecting faults, changing recipes) does NOT affect the snapshot.
    Similarly, restoring from a snapshot creates a new independent session.

    Example workflow:
    1. Run batch to hour 100
    2. snapshot(sid, "hour100")
    3. Try strategy A, observe results
    4. restore("hour100") → new session at hour 100
    5. Try strategy B, compare

    Example fault A/B testing:
    1. Run batch to hour 50, inject fault
    2. snapshot(sid, "with_fault")
    3. restore("with_fault", clear_faults=True) → fault-free reference
    4. Run both to completion, compare yields

    Args:
        session_id: Session ID to snapshot.
        name: Unique name for this snapshot (e.g. "before_temp_change").

    Returns:
        Confirmation with snapshot details.
    """
    env = sessions.get(session_id)
    obs = env.get_observation()

    # Deep copy the stepper state
    _snapshots[name] = (session_id, copy.deepcopy(env._stepper))

    return {
        "snapshot_name": name,
        "session_id": session_id,
        "time_hours": obs.time_hours,
        "step": obs.step,
        "penicillin": obs.penicillin,
        "biomass": obs.biomass,
        "message": f"Snapshot '{name}' saved at t={obs.time_hours:.1f}h.",
    }


@mcp.tool()
def restore(
    name: str,
    clear_faults: bool = False,
    clear_matlab_faults: bool = False,
) -> dict:
    """Restore a saved snapshot as a new session.

    Creates a new session branching from the saved state. The original
    session and snapshot are unaffected. Use this to explore "what if"
    scenarios or create fault-free reference branches.

    **This is the ONLY way to clear MATLAB faults.** MATLAB faults cannot
    be cleared with clear_fault() — they are hardcoded in the simulation
    config. Use restore(name, clear_matlab_faults=True) to branch into a
    session where MATLAB faults no longer fire.

    **Clear behavior persists:** Faults cleared during restore stay cleared
    for the entire restored session. The cleared state persists through
    all subsequent advance_time, run_to_hour, and run_to_completion calls.

    Combinations:
    - clear_faults=True: Remove all custom faults, keep MATLAB faults.
    - clear_matlab_faults=True: Disable MATLAB faults, keep custom faults.
    - Both True: Completely fault-free branch from snapshot state.
    - Both False (default): Exact copy including all faults.

    Args:
        name: Snapshot name from a previous snapshot() call.
        clear_faults: If True, remove all custom faults from the restored
            session. The restored batch continues without any runtime-injected
            faults. MATLAB faults (from start_batch) are unaffected unless
            clear_matlab_faults is also True.
        clear_matlab_faults: If True, also disable MATLAB faults (sets
            fault type to 0). Combined with clear_faults=True, this creates
            a completely fault-free branch from the snapshot state.

    Returns:
        New session_id and the restored observation.
    """
    if name not in _snapshots:
        available = list(_snapshots.keys()) or ["(none)"]
        return {"error": f"Snapshot '{name}' not found. Available: {available}"}

    original_sid, stepper_copy = _snapshots[name]

    # Create a new session with a fresh copy of the snapshot
    new_sid = sessions.create(seed=0)  # placeholder
    new_env = sessions.get(new_sid)
    new_env._stepper = copy.deepcopy(stepper_copy)

    stepper = new_env._stepper

    faults_cleared = []
    if clear_faults and stepper.custom_faults:
        faults_cleared = [f.fault_id for f in stepper.custom_faults]
        stepper.custom_faults.clear()

    matlab_cleared = False
    if clear_matlab_faults and stepper.ctrl_flags.Faults != 0:
        matlab_cleared = True
        import equinox as eqx
        stepper.ctrl_flags = eqx.tree_at(
            lambda f: f.Faults, stepper.ctrl_flags, 0
        )

    # Log the restore event
    obs = new_env.get_observation()
    stepper.event_log.append({
        "step": stepper.k,
        "time_hours": obs.time_hours,
        "event": "restored_from_snapshot",
        "snapshot_name": name,
        "custom_faults_cleared": faults_cleared,
        "matlab_faults_cleared": matlab_cleared,
    })

    result = {
        "session_id": new_sid,
        "restored_from": name,
        "original_session": original_sid,
        "time_hours": obs.time_hours,
        "step": obs.step,
        "observation": obs.to_dict(),
        "message": f"Restored '{name}' as new session. t={obs.time_hours:.1f}h.",
    }

    if faults_cleared:
        result["custom_faults_cleared"] = faults_cleared
    if matlab_cleared:
        result["matlab_faults_cleared"] = True

    return result


@mcp.tool()
def list_snapshots() -> dict:
    """List all saved snapshots.

    Returns:
        List of snapshot names, times, and key metrics.
    """
    results = []
    for name, (sid, stepper) in _snapshots.items():
        from indpensim.api import get_observation_from_stepper
        obs_dict = get_observation_from_stepper(stepper)
        results.append({
            "name": name,
            "session_id": sid,
            "time_hours": obs_dict["time_hours"],
            "step": obs_dict["step"],
            "penicillin": obs_dict["penicillin"],
            "biomass": obs_dict["biomass"],
        })
    return {"n_snapshots": len(results), "snapshots": results}


# ============================================================
# Fault injection tools
# ============================================================


@mcp.tool()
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
    silently ignored for that actuator — just like a real stuck valve.

    Valid variables: Fg (aeration), Fs (substrate feed), Fb (base pump),
    Fc (coolant), pressure (backpressure valve).

    **Sensor drift faults** (fault_type="sensor_drift"):
    Add a gradually increasing error to temperature or pH readings.
    The PID controller sees wrong values and compensates incorrectly.

    Valid variables: T_error (temperature drift in K),
    pH_error (pH drift in pH units).

    Examples:
    - Aeration valve stuck at 20 m³/min right now:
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
        ramp_hours: For sensor_drift only — hours over which the drift
            ramps from 0 to stuck_value. None = instant.
        description: Human-readable label for this fault.

    Returns:
        Fault details including fault_id (needed for clear_fault).
    """
    env = sessions.get(session_id)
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
def clear_fault(
    session_id: str,
    fault_id: Optional[str] = None,
    variable: Optional[str] = None,
) -> dict:
    """Clear (remove) a custom fault from a running batch.

    Simulates a repair — the actuator or sensor returns to normal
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
    operation — the MATLAB fault will still override that variable during
    its active window.

    Args:
        session_id: Session ID from start_batch.
        fault_id: Specific fault ID to clear (from inject_fault response).
        variable: Clear all custom faults on this variable (e.g. "Fg").
            If both fault_id and variable are None, clears all custom faults.

    Returns:
        List of cleared faults and remaining fault count.
    """
    env = sessions.get(session_id)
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
    env = sessions.get(session_id)
    stepper = env._stepper

    from indpensim.control.faults import get_fault_info as _info
    return _info(
        k=stepper.k,
        matlab_fault_type=stepper.ctrl_flags.Faults,
        custom_faults=stepper.custom_faults,
    )


# ============================================================
# Event log tools
# ============================================================


@mcp.tool()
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
    env = sessions.get(session_id)
    stepper = env._stepper
    return {
        "session_id": session_id,
        "n_events": len(stepper.event_log),
        "events": stepper.event_log,
    }


# ============================================================
# Analysis tools
# ============================================================


@mcp.tool()
def compare_batches(session_ids: List[str]) -> dict:
    """Side-by-side comparison of multiple batches.

    Shows key metrics for each batch so you can evaluate which strategy
    or configuration performed best.

    Args:
        session_ids: List of session IDs to compare.

    Returns:
        Table of metrics for each batch.
    """
    rows = []
    for sid in session_ids:
        try:
            env = sessions.get(sid)
            obs = env.get_observation()
            in_reactor_kg = obs.penicillin * obs.volume / 1000
            harvested_kg = _cumulative_harvested_kg(env)
            total_yield_kg = in_reactor_kg + harvested_kg
            rows.append({
                "session_id": sid[:12],
                "time_hours": round(obs.time_hours, 1),
                "done": obs.done,
                "penicillin_g_per_L": round(obs.penicillin, 3),
                "in_reactor_kg": round(in_reactor_kg, 1),
                "harvested_kg": round(harvested_kg, 1),
                "total_yield_kg": round(total_yield_kg, 1),
                "biomass_g_per_L": round(obs.biomass, 2),
                "substrate_g_per_L": round(obs.substrate, 1),
                "volume_L": round(obs.volume, 0),
                "dissolved_oxygen": round(obs.dissolved_oxygen, 1),
                "temperature_K": round(obs.temperature, 1),
                "ph": round(obs.ph, 2),
                "mu_x": round(obs.mu_x, 6),
                "mu_p": round(obs.mu_p, 6),
            })
        except KeyError:
            rows.append({"session_id": sid[:12], "error": "not found"})

    # Find the best batch by TOTAL yield (harvested + in-reactor)
    valid = [r for r in rows if "error" not in r]
    best = None
    if valid:
        best = max(valid, key=lambda r: r["total_yield_kg"])["session_id"]

    return {
        "n_batches": len(rows),
        "best_by_total_yield": best,
        "batches": rows,
    }


@mcp.tool()
def get_phase(session_id: str) -> dict:
    """Detect the current fermentation phase.

    Classifies the batch into one of five phases based on growth rates
    and production patterns:

    - **Lag**: Biomass adapting, minimal growth (mu_x ~ 0, first ~10-20h)
    - **Growth**: Rapid biomass increase (mu_x high, mu_p low/rising)
    - **Transition**: Growth slowing while penicillin production rising
    - **Production**: Biomass plateaued, penicillin accumulating (mu_p > mu_x)
    - **Decline**: Growth rates falling, culture aging (mu_x and mu_p declining)

    Uses recent history (last 25 steps = 5 hours) to detect trends.

    Args:
        session_id: Session ID from start_batch.

    Returns:
        Phase name, confidence indicators, and reasoning.
    """
    env = sessions.get(session_id)
    df = env.get_history()
    obs = env.get_observation()

    n = len(df)
    if n < 3:
        return {"phase": "lag", "reason": "Too early to classify (< 3 steps).",
                "time_hours": obs.time_hours}

    # Get recent window (last 25 steps or all if fewer)
    window = min(25, n)
    recent = df.tail(window)

    mu_x_vals = recent["mu_x"].values if "mu_x" in recent.columns else []
    mu_p_vals = recent["mu_p"].values if "mu_p" in recent.columns else []
    biomass_vals = recent["biomass"].values if "biomass" in recent.columns else []
    pen_vals = recent["penicillin"].values if "penicillin" in recent.columns else []

    # Current values
    mu_x_now = obs.mu_x
    mu_p_now = obs.mu_p
    t = obs.time_hours

    # Trends (slope over recent window)
    mu_x_trend = 0.0
    mu_p_trend = 0.0
    if len(mu_x_vals) >= 3:
        mu_x_trend = float(mu_x_vals[-1] - mu_x_vals[0])
    if len(mu_p_vals) >= 3:
        mu_p_trend = float(mu_p_vals[-1] - mu_p_vals[0])

    biomass_growing = False
    if len(biomass_vals) >= 3:
        biomass_growing = float(biomass_vals[-1]) > float(biomass_vals[0]) * 1.02

    pen_accumulating = False
    if len(pen_vals) >= 3:
        pen_accumulating = float(pen_vals[-1]) > float(pen_vals[0]) + 0.01

    # Classification logic:
    # - Lag: very early or near-zero growth with no biomass increase
    # - Growth: biomass increasing (even if mu_x decelerating — that's normal)
    # - Production: penicillin accumulating, biomass stable or slow-growing
    # - Decline: both mu_x and mu_p near zero or negative, biomass not growing
    if t < 5 or (mu_x_now < 0.001 and not biomass_growing):
        phase = "lag"
        reason = (f"Early batch (t={t:.1f}h), mu_x={mu_x_now:.4f} near zero. "
                  "Culture is adapting to the bioreactor environment.")
    elif biomass_growing and mu_x_now > 0.001:
        # Biomass is actively increasing — this is growth phase even if
        # mu_x is decelerating (exponential→linear transition is normal)
        if pen_accumulating and mu_p_now > mu_x_now:
            phase = "transition"
            reason = (f"Growth slowing (mu_x={mu_x_now:.4f}) while penicillin "
                      f"production rising (mu_p={mu_p_now:.4f}). Transitioning "
                      f"from growth to production phase.")
        else:
            phase = "growth"
            reason = (f"Biomass actively growing (mu_x={mu_x_now:.4f}). "
                      f"Penicillin production {'starting' if pen_accumulating else 'minimal'}.")
    elif pen_accumulating and mu_p_now > 0.0001:
        # Penicillin accumulating — production or decline
        if not biomass_growing and mu_x_now < 0.0005 and mu_p_trend < 0:
            phase = "decline"
            reason = (f"Biomass stagnant, mu_p declining (trend={mu_p_trend:.5f}). "
                      f"Culture aging — consider harvesting soon.")
        else:
            phase = "production"
            reason = (f"Penicillin accumulating (mu_p={mu_p_now:.4f}). "
                      f"Biomass {'stable' if not biomass_growing else 'still growing'}.")
    elif not biomass_growing and mu_x_now < 0.0005:
        phase = "decline"
        reason = (f"No biomass growth, mu_x={mu_x_now:.6f} near zero. "
                  f"Culture entering senescence.")
    else:
        phase = "growth"
        reason = f"mu_x={mu_x_now:.4f}, biomass growing={biomass_growing}."

    return {
        "phase": phase,
        "time_hours": obs.time_hours,
        "reason": reason,
        "indicators": {
            "mu_x": round(mu_x_now, 6),
            "mu_p": round(mu_p_now, 6),
            "mu_x_trend_5h": round(mu_x_trend, 6),
            "mu_p_trend_5h": round(mu_p_trend, 6),
            "biomass_growing": biomass_growing,
            "penicillin_accumulating": pen_accumulating,
        },
    }


@mcp.tool()
def cost_summary(session_id: str) -> dict:
    """Estimate batch economics: input costs vs. penicillin value.

    Uses simplified cost model:
    - Glucose (substrate): $0.30/L feed
    - PAA precursor: $2.00/L feed
    - Oil: $1.00/L feed
    - Water/utilities: $0.01/L feed
    - Energy (heating + cooling): $0.05/L flow
    - Penicillin value: $50/kg (bulk pharmaceutical intermediate)

    These are rough estimates for educational/comparison purposes.

    Args:
        session_id: Session ID from start_batch.

    Returns:
        Cost breakdown, revenue, and profit estimate.
    """
    env = sessions.get(session_id)
    df = env.get_history()
    obs = env.get_observation()

    h = 0.2  # hours per step

    # Accumulate feed volumes (rate * time per step)
    def _sum_col(col, default=0.0):
        if col in df.columns:
            return float(df[col].sum()) * h
        return default

    substrate_L = _sum_col("Fs")
    oil_L = _sum_col("Foil")
    paa_L = _sum_col("Fpaa")
    water_L = _sum_col("Fw")
    cooling_L = _sum_col("Fc")
    heating_L = _sum_col("Fh")

    # Costs
    cost_substrate = substrate_L * 0.30
    cost_paa = paa_L * 2.00
    cost_oil = oil_L * 1.00
    cost_water = water_L * 0.01
    cost_energy = (cooling_L + heating_L) * 0.05
    total_cost = cost_substrate + cost_paa + cost_oil + cost_water + cost_energy

    # Revenue — include both in-reactor AND harvested product
    in_reactor_kg = obs.penicillin * obs.volume / 1000
    harvested_kg = _cumulative_harvested_kg(env)
    total_pen_kg = in_reactor_kg + harvested_kg
    revenue = total_pen_kg * 50.0
    profit = revenue - total_cost

    return {
        "time_hours": obs.time_hours,
        "costs": {
            "substrate": round(cost_substrate, 2),
            "paa_precursor": round(cost_paa, 2),
            "oil": round(cost_oil, 2),
            "water": round(cost_water, 2),
            "energy": round(cost_energy, 2),
            "total": round(total_cost, 2),
        },
        "volumes_consumed": {
            "substrate_L": round(substrate_L, 0),
            "oil_L": round(oil_L, 0),
            "paa_L": round(paa_L, 0),
            "water_L": round(water_L, 0),
        },
        "revenue": {
            "in_reactor_kg": round(in_reactor_kg, 1),
            "harvested_kg": round(harvested_kg, 1),
            "total_penicillin_kg": round(total_pen_kg, 1),
            "penicillin_value": round(revenue, 2),
        },
        "profit": round(profit, 2),
        "roi_percent": round((profit / total_cost * 100) if total_cost > 0 else 0, 1),
    }


# ---- Entry point ----

def main():
    """Run the MCP server (stdio transport by default)."""
    import sys

    n_tools = len(mcp._tool_manager._tools)
    print(
        f"[IndPenSim MCP] Server starting — {n_tools} tools registered. "
        "Waiting for client connection...",
        file=sys.stderr,
        flush=True,
    )
    if "--sse" in sys.argv:
        mcp.run(transport="sse")
    else:
        mcp.run()


if __name__ == "__main__":
    main()
