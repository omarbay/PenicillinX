"""Sequential Batch Control (SBC) recipes for IndPenSim.

Direct port of recipe tables from MATLAB fctrl_indpensim.m.

SBC provides time-based setpoint profiles for manipulated variables:
- Fs: Substrate feed rate
- Fg: Aeration rate  
- Foil: Oil feed rate
- pressure: Vessel pressure
- F_discharge: Discharge rate
- Fw: Water injection rate
- Fpaa: PAA feed rate
"""

from __future__ import annotations

from typing import Dict, NamedTuple
import jax
import jax.numpy as jnp
import numpy as np


class SBCRecipes(NamedTuple):
    """Container for all SBC recipe tables.
    
    Each recipe is a dict mapping time step k to setpoint value.
    """
    
    # Substrate feed rate [L/h]
    # From fctrl_indpensim.m lines 178-180
    Fs: Dict[float, float] = {
        15: 8, 60: 15, 80: 30, 100: 75, 120: 150, 140: 30,
        160: 37, 180: 43, 200: 47, 220: 51, 240: 57, 260: 61,
        280: 65, 300: 72, 320: 76, 340: 80, 360: 84, 380: 90,
        400: 116, 800: 90, 1750: 80,
    }
    
    # Aeration rate [m³/h]
    # From fctrl_indpensim.m lines 231-232
    Fg: Dict[float, float] = {
        40: 30, 100: 42, 200: 55, 450: 60, 1000: 75, 1250: 65, 1750: 60,
    }
    
    # Oil feed rate [L/h]
    # From fctrl_indpensim.m lines 219-220
    Foil: Dict[float, float] = {
        20: 22, 80: 30, 280: 35, 300: 34, 320: 33, 340: 32,
        360: 31, 380: 30, 400: 29, 1750: 23,
    }
    
    # Vessel pressure [bar]
    # From fctrl_indpensim.m lines 243-244
    pressure: Dict[float, float] = {
        62.5: 0.6, 125: 0.7, 150: 0.8, 200: 0.9, 500: 1.1,
        750: 1.0, 1000: 0.9, 1750: 0.9,
    }
    
    # Discharge rate [L/h] (intermittent harvesting)
    # From fctrl_indpensim.m lines 255-256
    # Note: Negative in MATLAB, we store positive here
    F_discharge: Dict[float, float] = {
        500: 0, 510: 4000, 650: 0, 660: 4000, 750: 0, 760: 4000,
        850: 0, 860: 4000, 950: 0, 960: 4000, 1050: 0, 1060: 4000,
        1150: 0, 1160: 4000, 1250: 0, 1260: 4000, 1350: 0, 1360: 4000,
        1750: 0,
    }
    
    # Water injection rate [L/h]
    # From fctrl_indpensim.m lines 267-268
    Fw: Dict[float, float] = {
        250: 0, 375: 500, 750: 100, 800: 0, 850: 400,
        1000: 150, 1250: 250, 1350: 0, 1750: 100,
    }
    
    # PAA feed rate [L/h]
    # From fctrl_indpensim.m lines 279-280
    Fpaa: Dict[float, float] = {
        25: 5, 200: 0, 1000: 10, 1500: 4, 1750: 0,
    }


# Default recipes instance
DEFAULT_RECIPES = SBCRecipes()


def get_setpoint_from_recipe(recipe: Dict[float, float], k: float) -> float:
    """Look up setpoint from recipe table.

    Finds the setpoint for the lowest time step >= k. If k is before
    the first entry, the first entry's value is returned. If k is past
    the last entry, the last entry's value is returned.

    Args:
        recipe: Dict mapping time step to setpoint value.  Must not be empty.
        k: Current time step.

    Returns:
        Setpoint value for time step k.

    Raises:
        ValueError: If recipe is empty.

    Example:
        >>> recipe = {10: 5.0, 50: 10.0, 100: 15.0}
        >>> get_setpoint_from_recipe(recipe, 75)
        15.0
        >>> get_setpoint_from_recipe(recipe, 5)
        5.0
        >>> get_setpoint_from_recipe(recipe, 200)
        15.0
    """
    if not recipe:
        raise ValueError(
            "get_setpoint_from_recipe: recipe dict is empty. "
            "Every SBC channel must have at least one entry."
        )

    sorted_times = sorted(recipe.keys())

    # MATLAB fctrl_indpensim.m loops in ascending order and picks the first
    # breakpoint where k <= Recipe(step).
    setpoint = recipe[sorted_times[-1]]  # fallback: k is after the last entry
    for t in sorted_times:
        if k <= t:
            setpoint = recipe[t]
            break

    return setpoint


def get_fs_setpoint(k: int, recipes: SBCRecipes = DEFAULT_RECIPES) -> float:
    """Get substrate feed rate setpoint.
    
    Args:
        k: Current time step
        recipes: SBC recipes (default: DEFAULT_RECIPES)
        
    Returns:
        Fs setpoint [L/h]
    """
    return get_setpoint_from_recipe(recipes.Fs, k)


def get_fg_setpoint(k: int, recipes: SBCRecipes = DEFAULT_RECIPES) -> float:
    """Get aeration rate setpoint.
    
    Args:
        k: Current time step
        recipes: SBC recipes (default: DEFAULT_RECIPES)
        
    Returns:
        Fg setpoint [m³/h]
    """
    return get_setpoint_from_recipe(recipes.Fg, k)


def get_foil_setpoint(k: int, recipes: SBCRecipes = DEFAULT_RECIPES) -> float:
    """Get oil feed rate setpoint.
    
    Args:
        k: Current time step
        recipes: SBC recipes (default: DEFAULT_RECIPES)
        
    Returns:
        Foil setpoint [L/h]
    """
    return get_setpoint_from_recipe(recipes.Foil, k)


def get_pressure_setpoint(k: int, recipes: SBCRecipes = DEFAULT_RECIPES) -> float:
    """Get vessel pressure setpoint.
    
    Args:
        k: Current time step
        recipes: SBC recipes (default: DEFAULT_RECIPES)
        
    Returns:
        Pressure setpoint [bar]
    """
    return get_setpoint_from_recipe(recipes.pressure, k)


def get_discharge_setpoint(k: int, recipes: SBCRecipes = DEFAULT_RECIPES) -> float:
    """Get discharge rate setpoint.
    
    Note: Returns negative value to match MATLAB convention.
    
    Args:
        k: Current time step
        recipes: SBC recipes (default: DEFAULT_RECIPES)
        
    Returns:
        F_discharge setpoint [L/h] (negative)
    """
    return -get_setpoint_from_recipe(recipes.F_discharge, k)


def get_fw_setpoint(k: int, recipes: SBCRecipes = DEFAULT_RECIPES) -> float:
    """Get water injection rate setpoint.
    
    Args:
        k: Current time step
        recipes: SBC recipes (default: DEFAULT_RECIPES)
        
    Returns:
        Fw setpoint [L/h]
    """
    return get_setpoint_from_recipe(recipes.Fw, k)


def get_fpaa_setpoint(k: int, recipes: SBCRecipes = DEFAULT_RECIPES) -> float:
    """Get PAA feed rate setpoint.
    
    Args:
        k: Current time step
        recipes: SBC recipes (default: DEFAULT_RECIPES)
        
    Returns:
        Fpaa setpoint [L/h]
    """
    return get_setpoint_from_recipe(recipes.Fpaa, k)


def get_sbc_inputs(
    k: int,
    recipes: SBCRecipes = DEFAULT_RECIPES,
) -> Dict[str, float]:
    """Get all SBC setpoints for a given time step.
    
    Args:
        k: Current time step
        recipes: SBC recipes (default: DEFAULT_RECIPES)
        
    Returns:
        Dict with keys: Fs, Fg, Foil, pressure, F_discharge, Fw, Fpaa
    """
    return {
        "Fs": get_fs_setpoint(k, recipes),
        "Fg": get_fg_setpoint(k, recipes),
        "Foil": get_foil_setpoint(k, recipes),
        "pressure": get_pressure_setpoint(k, recipes),
        "F_discharge": get_discharge_setpoint(k, recipes),
        "Fw": get_fw_setpoint(k, recipes),
        "Fpaa": get_fpaa_setpoint(k, recipes),
    }


# --- JAX-friendly SBC tables (added by jit-step-refactor) ----------------


class SBCTable(NamedTuple):
    times_steps: jax.Array  # sorted MATLAB step indices (breakpoints)
    Fs:          jax.Array
    Fg:          jax.Array
    Foil:        jax.Array
    pressure:    jax.Array
    F_discharge: jax.Array  # already negated (MATLAB convention)
    Fw:          jax.Array
    Fpaa:        jax.Array


class SBCInputs(NamedTuple):
    Fs:          jax.Array
    Fg:          jax.Array
    Foil:        jax.Array
    pressure:    jax.Array
    F_discharge: jax.Array
    Fw:          jax.Array
    Fpaa:        jax.Array


def _stack_recipe(recipe: Dict[float, float], all_times: np.ndarray) -> np.ndarray:
    """Resample a recipe dict onto the unified breakpoint grid using
    MATLAB-faithful staircase semantics: at each grid breakpoint t, the
    value is recipe[smallest_recipe_time >= t]. This matches the existing
    Python loop in get_setpoint_from_recipe().
    """
    sorted_times = sorted(recipe.keys())
    out = np.empty_like(all_times, dtype=np.float32)
    for i, t in enumerate(all_times):
        v = recipe[sorted_times[-1]]
        for rt in sorted_times:
            if t <= rt:
                v = recipe[rt]
                break
        out[i] = v
    return out


def _build_default_sbc_table() -> SBCTable:
    r = DEFAULT_RECIPES
    all_times = np.array(sorted(set().union(
        r.Fs.keys(), r.Fg.keys(), r.Foil.keys(), r.pressure.keys(),
        r.F_discharge.keys(), r.Fw.keys(), r.Fpaa.keys(),
    )), dtype=np.float32)
    fdis = _stack_recipe(r.F_discharge, all_times)
    return SBCTable(
        times_steps=jnp.asarray(all_times),
        Fs=jnp.asarray(_stack_recipe(r.Fs, all_times)),
        Fg=jnp.asarray(_stack_recipe(r.Fg, all_times)),
        Foil=jnp.asarray(_stack_recipe(r.Foil, all_times)),
        pressure=jnp.asarray(_stack_recipe(r.pressure, all_times)),
        F_discharge=jnp.asarray(-fdis),  # negate to MATLAB convention
        Fw=jnp.asarray(_stack_recipe(r.Fw, all_times)),
        Fpaa=jnp.asarray(_stack_recipe(r.Fpaa, all_times)),
    )


DEFAULT_SBC_TABLE: SBCTable = _build_default_sbc_table()


def get_sbc_inputs_jax(
    k: jax.Array,
    table: SBCTable = DEFAULT_SBC_TABLE,
) -> SBCInputs:
    """JIT-traceable staircase lookup. MATLAB-faithful: k <= breakpoint.

    searchsorted(side='left') returns the first index i where k <= times[i],
    matching the loop in get_setpoint_from_recipe. If k is past the last
    breakpoint, idx clips to last entry.
    """
    k_f = k.astype(jnp.float32)
    idx = jnp.searchsorted(table.times_steps, k_f, side="left")
    idx = jnp.minimum(idx, table.times_steps.shape[0] - 1)
    return SBCInputs(
        Fs=table.Fs[idx], Fg=table.Fg[idx], Foil=table.Foil[idx],
        pressure=table.pressure[idx], F_discharge=table.F_discharge[idx],
        Fw=table.Fw[idx], Fpaa=table.Fpaa[idx],
    )


def sbc_step_inputs(
    t_start: jax.Array,
    h: jax.Array,
    *,
    pid_gains,
    paa_pi,
    pH_sp: jax.Array,
    T_sp:  jax.Array,
    sbc_table: SBCTable = DEFAULT_SBC_TABLE,
):
    """JIT-traceable: build a complete StepInputs from SBC at t_start.

    Time-step convention: k = floor(t_start / 0.2) (matches MATLAB
    h = 0.2h grid).  Owned upstream so no consumer needs to know either
    SBC's table shape or the k = t/0.2 convention.
    """
    # Local import keeps sbc.py importable before step.py is loaded
    from penicillin_gym.sim.step import (
        StepInputs, no_faults, zero_disturbances,
    )
    k = (t_start / jnp.float32(0.2)).astype(jnp.int32)
    sbc = get_sbc_inputs_jax(k, sbc_table)
    return StepInputs(
        Fs=sbc.Fs, Fg=sbc.Fg, Foil=sbc.Foil,
        Fpaa_sbc=sbc.Fpaa, Fw=sbc.Fw,
        pressure=sbc.pressure, Fremoved=sbc.F_discharge,
        pH_sp=pH_sp, T_sp=T_sp,
        pid_gains=pid_gains, paa_pi=paa_pi,
        faults=no_faults(), disturbances=zero_disturbances(),
        t_start=t_start, t_end=t_start + h,
    )
