"""Fault injection for IndPenSim simulation.

Two fault systems coexist:

1. **MATLAB faults** (types 0-8): Deterministic, hardcoded time windows and
   values ported from MATLAB fctrl_indpensim.m (lines 322-398). These are
   immutable — set once at batch start via ``SimulationConfig(faults=N)``.
   They exist for oracle parity and reproducible benchmarks.

2. **Custom faults**: Runtime-injectable faults that can be added, cleared,
   or modified at any step during a stepper-based simulation. Custom faults
   are applied *after* MATLAB faults, so they can override or layer on top.
   They do NOT affect the JIT-compiled scan path (``simulate_batch``).

Custom faults support:
    - Actuator stuck faults (Fg, Fs, Fb, Fc, pressure)
    - Sensor drift faults (T_error, pH_error) with linear ramp
    - Configurable severity, activation time, and duration
    - Multiple simultaneous faults

MATLAB fault types:
    0: No faults
    1: Aeration rate fault (Fg stuck at 20 m³/min)
    2: Vessel back pressure fault (pressure stuck at 2.0 bar)
    3: Substrate feed rate fault (Fs stuck at 2 or 20 L/h)
    4: Base flow rate fault (Fb stuck at 5 or 10 L/h)
    5: Coolant flow rate fault (Fc stuck at 2 or 10 L/h)
    6: All of the above (types 1-5 combined)
    7: Temperature sensor drift (0 → +0.4 K ramp over k=200-800)
    8: pH sensor drift (0 → +0.1 pH ramp over k=200-800)
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple


# Fault windows: fault_type -> {variable_name: [(k_start, k_end, value), ...]}
_FAULT_WINDOWS: dict = {
    1: {"Fg":       [(100, 120, 20.0), (500, 550, 20.0)]},
    2: {"pressure": [(500, 520,  2.0), (1000, 1200, 2.0)]},
    3: {"Fs":       [(100, 150,  2.0), (380, 460, 20.0), (1000, 1070, 20.0)]},
    4: {"Fb":       [(400, 420,  5.0), (700, 800, 10.0)]},
    5: {"Fc":       [(350, 450,  2.0), (1200, 1350, 10.0)]},
}


def _apply_window_fault(
    k: int,
    var: float,
    windows: List[Tuple[int, int, float]],
) -> Tuple[float, bool]:
    """Apply a window-based fault if k falls within any window.

    Args:
        k: Current time step
        var: Current variable value
        windows: List of (k_start, k_end, fault_value) tuples

    Returns:
        Tuple of (new_value, fault_occurred)
    """
    for k_start, k_end, value in windows:
        if k_start <= k <= k_end:
            return value, True
    return var, False


def get_temperature_sensor_error(k: int) -> float:
    """Get temperature sensor error (ramp function).

    Error ramps from 0 at k=200 to 0.4 at k=800 and stays constant.

    Args:
        k: Current time step

    Returns:
        Temperature error [K]
    """
    if k <= 200:
        return 0.0
    elif k <= 800:
        return 0.4 * (k - 200) / (800 - 200)
    else:
        return 0.4


def get_ph_sensor_error(k: int) -> float:
    """Get pH sensor error (ramp function).

    Error ramps from 0 at k=200 to 0.1 at k=800 and stays constant.

    Args:
        k: Current time step

    Returns:
        pH error
    """
    if k <= 200:
        return 0.0
    elif k <= 800:
        return 0.1 * (k - 200) / (800 - 200)
    else:
        return 0.1


def apply_faults(
    k: int,
    fault_type: int,
    Fg: float,
    pressure: float,
    Fs: float,
    Fb: float,
    Fc: float,
) -> Tuple[float, float, float, float, float, float, float, bool]:
    """Apply all applicable faults based on fault type.

    Args:
        k: Current time step
        fault_type: Fault type (0-8)
        Fg: Aeration rate
        pressure: Vessel pressure
        Fs: Substrate feed rate
        Fb: Base flow rate
        Fc: Coolant flow rate

    Returns:
        Tuple of (Fg, pressure, Fs, Fb, Fc, T_error, pH_error, fault_occurred)
    """
    fault_occurred = False
    T_error = 0.0
    pH_error = 0.0

    if fault_type == 0:
        return Fg, pressure, Fs, Fb, Fc, T_error, pH_error, fault_occurred

    # Variable-override faults (types 1-5 individual, type 6 = all)
    var_map = {"Fg": Fg, "pressure": pressure, "Fs": Fs, "Fb": Fb, "Fc": Fc}
    types_to_apply = range(1, 6) if fault_type == 6 else [fault_type]
    for ft in types_to_apply:
        if ft in _FAULT_WINDOWS:
            for var_name, windows in _FAULT_WINDOWS[ft].items():
                new_val, f = _apply_window_fault(k, var_map[var_name], windows)
                var_map[var_name] = new_val
                fault_occurred = fault_occurred or f

    Fg       = var_map["Fg"]
    pressure = var_map["pressure"]
    Fs       = var_map["Fs"]
    Fb       = var_map["Fb"]
    Fc       = var_map["Fc"]

    # Sensor faults (types 7-8 use ramp logic, not window tables)
    if fault_type == 7:
        T_error = get_temperature_sensor_error(k)
        fault_occurred = T_error > 0

    if fault_type == 8:
        pH_error = get_ph_sensor_error(k)
        fault_occurred = pH_error > 0

    return Fg, pressure, Fs, Fb, Fc, T_error, pH_error, fault_occurred


# ============================================================
# Custom fault system (runtime-injectable, stepper-only)
# ============================================================

# Valid variable names for actuator-stuck custom faults.
CUSTOM_FAULT_VARIABLES = {"Fg", "Fs", "Fb", "Fc", "pressure"}

# Valid fault types for CustomFault.
CUSTOM_FAULT_TYPES = {"stuck", "sensor_drift"}


@dataclass
class CustomFault:
    """A runtime-injectable fault with configurable severity and timing.

    Custom faults are applied after MATLAB faults in ``step_simulation()``.
    They do NOT affect the JIT-compiled scan path (``simulate_batch()``).

    Two fault types are supported:

    **Actuator stuck** (``fault_type="stuck"``):
        Overrides the named actuator to ``stuck_value`` for every step
        within the activation window. The agent's recipe overrides and
        PID output are silently replaced — just like a real stuck valve.

        Example: aeration valve stuck at 20 m³/min from hour 80 onward::

            CustomFault(
                fault_type="stuck",
                variable="Fg",
                stuck_value=20.0,
                start_step=400,     # hour 80 at h=0.2
            )

    **Sensor drift** (``fault_type="sensor_drift"``):
        Adds a linearly ramping error to the temperature or pH sensor
        reading. The drift starts at 0 and reaches ``stuck_value`` over
        ``ramp_steps`` steps after ``start_step``.

        - ``variable="T_error"``: temperature sensor drift [K]
        - ``variable="pH_error"``: pH sensor drift [pH units]

        Example: pH sensor drifts +0.3 over 200 steps starting at step 500::

            CustomFault(
                fault_type="sensor_drift",
                variable="pH_error",
                stuck_value=0.3,
                start_step=500,
                ramp_steps=200,
            )

    Attributes:
        fault_id: Unique identifier (auto-assigned by inject_custom_fault).
        fault_type: "stuck" for actuator override, "sensor_drift" for sensor.
        variable: Affected variable name. For "stuck": one of
            {Fg, Fs, Fb, Fc, pressure}. For "sensor_drift": one of
            {T_error, pH_error}.
        stuck_value: Override value for "stuck", or max drift magnitude
            for "sensor_drift".
        start_step: Step k at which the fault activates (inclusive).
            None means activate immediately (from current step).
        end_step: Step k at which the fault deactivates (inclusive).
            None means the fault persists until explicitly cleared.
        ramp_steps: For "sensor_drift" only — number of steps over which
            the error ramps from 0 to ``stuck_value``. Ignored for "stuck".
        description: Human-readable label for event log / observability.
    """

    fault_id: str = ""
    fault_type: str = "stuck"
    variable: str = "Fg"
    stuck_value: float = 0.0
    start_step: Optional[int] = None
    end_step: Optional[int] = None
    ramp_steps: int = 1
    description: str = ""

    def is_active(self, k: int) -> bool:
        """Return True if this fault is active at step k."""
        if self.start_step is not None and k < self.start_step:
            return False
        if self.end_step is not None and k > self.end_step:
            return False
        return True

    def get_value(self, k: int) -> float:
        """Return the fault value at step k.

        For "stuck" faults, returns ``stuck_value`` when active, 0 otherwise.
        For "sensor_drift", returns a linearly ramped value from 0 to
        ``stuck_value`` over ``ramp_steps`` after ``start_step``.
        """
        if not self.is_active(k):
            return 0.0

        if self.fault_type == "stuck":
            return self.stuck_value

        # sensor_drift: linear ramp
        start = self.start_step if self.start_step is not None else 0
        elapsed = k - start
        if self.ramp_steps <= 0:
            return self.stuck_value
        progress = min(elapsed / self.ramp_steps, 1.0)
        return self.stuck_value * progress


def apply_custom_faults(
    k: int,
    custom_faults: List[CustomFault],
    Fg: float,
    pressure: float,
    Fs: float,
    Fb: float,
    Fc: float,
    T_error: float,
    pH_error: float,
) -> Tuple[float, float, float, float, float, float, float, bool, Dict[str, float]]:
    """Apply custom faults on top of MATLAB fault values.

    Called in ``step_simulation()`` immediately after ``apply_faults()``.
    Custom faults override actuator values (like MATLAB faults do) or
    add sensor drift on top of any existing MATLAB sensor error.

    This function never modifies the MATLAB fault system — it only layers
    additional effects. If both a MATLAB fault and a custom fault target
    the same variable, the custom fault wins (last-write-wins).

    Args:
        k: Current time step.
        custom_faults: List of active CustomFault instances.
        Fg: Aeration rate (post-MATLAB-fault).
        pressure: Vessel pressure (post-MATLAB-fault).
        Fs: Substrate feed rate (post-MATLAB-fault).
        Fb: Base flow rate (post-MATLAB-fault).
        Fc: Coolant flow rate (post-MATLAB-fault).
        T_error: Temperature sensor error (post-MATLAB-fault).
        pH_error: pH sensor error (post-MATLAB-fault).

    Returns:
        Tuple of (Fg, pressure, Fs, Fb, Fc, T_error, pH_error,
        any_custom_active, overridden_vars) where overridden_vars maps
        variable names to their pre-override values (for transparency).
    """
    if not custom_faults:
        return Fg, pressure, Fs, Fb, Fc, T_error, pH_error, False, {}

    var_map = {"Fg": Fg, "pressure": pressure, "Fs": Fs, "Fb": Fb, "Fc": Fc}
    any_active = False
    overridden: Dict[str, float] = {}

    for fault in custom_faults:
        if not fault.is_active(k):
            continue

        any_active = True

        if fault.fault_type == "stuck" and fault.variable in var_map:
            original = var_map[fault.variable]
            var_map[fault.variable] = fault.stuck_value
            overridden[fault.variable] = original

        elif fault.fault_type == "sensor_drift":
            drift = fault.get_value(k)
            if fault.variable == "T_error":
                T_error += drift
                overridden["T_error"] = T_error - drift
            elif fault.variable == "pH_error":
                pH_error += drift
                overridden["pH_error"] = pH_error - drift

    return (
        var_map["Fg"], var_map["pressure"], var_map["Fs"],
        var_map["Fb"], var_map["Fc"],
        T_error, pH_error, any_active, overridden,
    )


def inject_custom_fault(
    faults_list: List[CustomFault],
    fault_type: str,
    variable: str,
    stuck_value: float,
    start_step: Optional[int] = None,
    end_step: Optional[int] = None,
    ramp_steps: int = 1,
    description: str = "",
) -> CustomFault:
    """Create a CustomFault and append it to the faults list.

    Validates parameters and auto-assigns a unique fault_id.

    Args:
        faults_list: Mutable list to append the new fault to.
        fault_type: "stuck" or "sensor_drift".
        variable: Target variable name.
        stuck_value: Override value or max drift magnitude.
        start_step: Activation step (None = immediate).
        end_step: Deactivation step (None = permanent).
        ramp_steps: Ramp duration for sensor_drift (ignored for stuck).
        description: Human-readable label.

    Returns:
        The created CustomFault.

    Raises:
        ValueError: If fault_type or variable is invalid.
    """
    if fault_type not in CUSTOM_FAULT_TYPES:
        raise ValueError(
            f"Invalid fault_type '{fault_type}'. Must be one of {CUSTOM_FAULT_TYPES}"
        )

    if fault_type == "stuck" and variable not in CUSTOM_FAULT_VARIABLES:
        raise ValueError(
            f"Invalid variable '{variable}' for stuck fault. "
            f"Must be one of {CUSTOM_FAULT_VARIABLES}"
        )

    if fault_type == "sensor_drift" and variable not in {"T_error", "pH_error"}:
        raise ValueError(
            f"Invalid variable '{variable}' for sensor_drift. "
            f"Must be 'T_error' or 'pH_error'"
        )

    fault_id = f"custom_{len(faults_list)}_{variable}"
    fault = CustomFault(
        fault_id=fault_id,
        fault_type=fault_type,
        variable=variable,
        stuck_value=stuck_value,
        start_step=start_step,
        end_step=end_step,
        ramp_steps=ramp_steps,
        description=description or f"{fault_type} on {variable}={stuck_value}",
    )
    faults_list.append(fault)
    return fault


def clear_custom_fault(
    faults_list: List[CustomFault],
    fault_id: Optional[str] = None,
    variable: Optional[str] = None,
) -> List[CustomFault]:
    """Remove custom faults by ID or variable name.

    Args:
        faults_list: Mutable list of custom faults.
        fault_id: Remove the fault with this exact ID.
        variable: Remove all faults targeting this variable.
            If both fault_id and variable are None, clears all custom faults.

    Returns:
        List of removed faults (for event logging).
    """
    if fault_id is None and variable is None:
        removed = faults_list.copy()
        faults_list.clear()
        return removed

    removed = []
    remaining = []
    for f in faults_list:
        if (fault_id is not None and f.fault_id == fault_id) or \
           (variable is not None and f.variable == variable):
            removed.append(f)
        else:
            remaining.append(f)

    faults_list.clear()
    faults_list.extend(remaining)
    return removed


def get_fault_info(
    k: int,
    matlab_fault_type: int,
    custom_faults: List[CustomFault],
) -> Dict:
    """Get a complete report of all active faults at step k.

    Combines MATLAB fault status with custom fault status for
    observability. Used by MCP tools (get_faults, observe_batch).

    Args:
        k: Current time step.
        matlab_fault_type: MATLAB fault type (0-8).
        custom_faults: List of custom faults.

    Returns:
        Dict with matlab_faults, custom_faults, and affected_variables.
    """
    # MATLAB fault status
    matlab_active = []
    matlab_affected = set()
    if matlab_fault_type != 0:
        types_to_check = range(1, 6) if matlab_fault_type == 6 else [matlab_fault_type]
        for ft in types_to_check:
            if ft in _FAULT_WINDOWS:
                for var_name, windows in _FAULT_WINDOWS[ft].items():
                    for k_start, k_end, value in windows:
                        if k_start <= k <= k_end:
                            matlab_active.append({
                                "type": ft,
                                "variable": var_name,
                                "stuck_value": value,
                                "window": [k_start, k_end],
                                "description": _FAULT_DESCRIPTIONS.get(ft, f"fault type {ft}"),
                            })
                            matlab_affected.add(var_name)

        if matlab_fault_type == 7:
            err = get_temperature_sensor_error(k)
            if err > 0:
                matlab_active.append({
                    "type": 7, "variable": "T_error",
                    "current_error": err,
                    "description": "Temperature sensor drift",
                })
                matlab_affected.add("T_error")

        if matlab_fault_type == 8:
            err = get_ph_sensor_error(k)
            if err > 0:
                matlab_active.append({
                    "type": 8, "variable": "pH_error",
                    "current_error": err,
                    "description": "pH sensor drift",
                })
                matlab_affected.add("pH_error")

    # Custom fault status
    custom_active = []
    custom_affected = set()
    for f in custom_faults:
        active = f.is_active(k)
        info = {
            "fault_id": f.fault_id,
            "fault_type": f.fault_type,
            "variable": f.variable,
            "stuck_value": f.stuck_value,
            "active": active,
            "description": f.description,
        }
        if f.start_step is not None:
            info["start_step"] = f.start_step
        if f.end_step is not None:
            info["end_step"] = f.end_step
        if active:
            if f.fault_type == "sensor_drift":
                info["current_drift"] = f.get_value(k)
            custom_active.append(info)
            custom_affected.add(f.variable)

    all_affected = matlab_affected | custom_affected

    return {
        "matlab_fault_type": matlab_fault_type,
        "matlab_active": matlab_active,
        "custom_faults": custom_active,
        "affected_variables": sorted(all_affected),
        "any_fault_active": len(matlab_active) > 0 or len(custom_active) > 0,
    }


# Human-readable descriptions for MATLAB fault types.
_FAULT_DESCRIPTIONS: Dict[int, str] = {
    0: "No faults",
    1: "Aeration valve stuck",
    2: "Vessel backpressure fault",
    3: "Substrate feed pump stuck",
    4: "Base pump stuck",
    5: "Coolant valve stuck",
    6: "All actuator faults (types 1-5)",
    7: "Temperature sensor drift",
    8: "pH sensor drift",
}
