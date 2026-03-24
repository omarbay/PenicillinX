"""Snapshot and restore tools for branching experiments."""

from __future__ import annotations

import copy
from typing import Optional

from orchestrator.tools._server import mcp, sessions, _snapshots
from orchestrator.tools._helpers import get_env_or_raise, with_session


@mcp.tool()
@with_session
def snapshot(session_id: str, name: str) -> dict:
    """Save the current reactor state so you can branch from it later.

    Creates a deep copy of the entire simulation state at this moment,
    including all custom faults, MATLAB fault configuration, recipe
    overrides, and event log. Use restore() to return to this point
    and try a different strategy without re-running from the beginning.

    The snapshot is an independent copy -- modifying the original session
    (injecting faults, changing recipes) does NOT affect the snapshot.
    Similarly, restoring from a snapshot creates a new independent session.

    Example workflow:
    1. Run batch to hour 100
    2. snapshot(sid, "hour100")
    3. Try strategy A, observe results
    4. restore("hour100") -> new session at hour 100
    5. Try strategy B, compare

    Example fault A/B testing:
    1. Run batch to hour 50, inject fault
    2. snapshot(sid, "with_fault")
    3. restore("with_fault", clear_faults=True) -> fault-free reference
    4. Run both to completion, compare yields

    Args:
        session_id: Session ID to snapshot.
        name: Unique name for this snapshot (e.g. "before_temp_change").

    Returns:
        Confirmation with snapshot details.
    """
    env = get_env_or_raise(session_id)
    obs = env.get_observation()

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
    be cleared with clear_fault() -- they are hardcoded in the simulation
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
            "time_hours": obs_dict.get("time_hours", 0),
            "step": obs_dict.get("step", 0),
            "penicillin": obs_dict.get("penicillin", 0),
            "biomass": obs_dict.get("biomass", 0),
        })

    return {"n_snapshots": len(results), "snapshots": results}
