"""Recipe modification tools."""

from __future__ import annotations

from typing import Optional

from orchestrator.tools._server import mcp, sessions
from orchestrator.tools._helpers import get_env_or_raise, with_session


@mcp.tool()
@with_session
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

    The override replaces the recipe value at every step -- the original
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
        aeration_rate: Override Fg [m\u00b3/min] for all future steps.
        pressure: Override pressure [bar] for all future steps.
        harvest_rate: Override F_discharge [L/h] for all future steps.
        temperature_setpoint: Override temperature [K] for all future steps.
        ph_setpoint: Override pH for all future steps.
        clear: If True, remove all overrides.

    Returns:
        Current recipe overrides and the effective recipe at this step.
    """
    env = get_env_or_raise(session_id)

    if clear:
        env.set_recipe(None)
        return {
            "overrides": {},
            "effective_recipe": env.get_recipe_defaults(),
            "message": "Recipe overrides cleared \u2014 reverted to SBC defaults.",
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

    # Merge with existing overrides
    current = env._stepper.recipe_overrides or {}
    current.update(new_overrides)
    env.set_recipe(current)

    # Log event
    obs = env.get_observation()
    stepper = env._stepper

    # Warn if any overridden variables are affected by active faults
    from indpensim.control.faults import get_fault_info as _info
    fault_info = _info(stepper.k, stepper.ctrl_flags.Faults, stepper.custom_faults)
    ineffective = [var for var in new_overrides if var in fault_info["affected_variables"]]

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
            f"\u26a0 Override on '{v}' may be ineffective \u2014 active fault on this variable"
            for v in ineffective
        ]

    return result
