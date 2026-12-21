"""Fault injection for IndPenSim simulation.

Two fault systems coexist and share the ``Fault`` abstract base class:

1. **MATLAB faults** (types 0-8): Deterministic, hardcoded time windows and
   values ported from MATLAB fctrl_indpensim.m (lines 322-398). Represented
   by ``MatlabWindowFault`` and ``MatlabSensorFault``. These are immutable —
   set once at batch start via ``SimulationConfig(faults=N)``.

2. **Custom faults** (``CustomFault``): Runtime-injectable faults that can be
   added, cleared, or modified at any step during a stepper-based simulation.
   Applied *after* MATLAB faults, so they can override or layer on top.

Both types implement the ``Fault`` ABC and can be handled polymorphically.
Custom faults do NOT affect the JIT-compiled scan path (``simulate_batch``).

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

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Dict, List, NamedTuple, Optional, Tuple

from penicillin_gym.sim.constants import (
    FAULT_RAMP_START_STEP,
    FAULT_RAMP_END_STEP,
    FAULT_RAMP_SPAN,
    FAULT_T_DRIFT_MAX,
    FAULT_PH_DRIFT_MAX,
)


# ---------------------------------------------------------------------------
# Fault application result
# ---------------------------------------------------------------------------

class FaultApplicationResult(NamedTuple):
    """Unified return type for all fault-application functions.

    Fields are ordered to be backward-compatible with the previous 9-tuple
    return of ``apply_custom_faults``.  ``apply_faults`` now also returns
    this type with ``overridden={}``; callers that only care about the first
    8 fields can continue to unpack positionally.
    """

    fg: float
    pressure: float
    fs: float
    fb: float
    fc: float
    t_error: float
    ph_error: float
    any_active: bool
    overridden: Dict[str, float]


# ---------------------------------------------------------------------------
# Abstract base class
# ---------------------------------------------------------------------------

class Fault(ABC):
    """Abstract base for all fault implementations.

    Both MATLAB (deterministic) and custom (runtime-injectable) faults
    implement this interface so that callers can handle them polymorphically.
    """

    @abstractmethod
    def is_active(self, k: int) -> bool:
        """Return True if this fault is active at step k."""

    @abstractmethod
    def get_value(self, k: int) -> float:
        """Return the fault magnitude at step k.

        For actuator faults returns the override value; for sensor faults
        returns the additive error.  Returns 0.0 when not active.
        """

    @abstractmethod
    def description(self) -> str:
        """Human-readable one-line description of this fault."""


# ---------------------------------------------------------------------------
# MATLAB fault windows
# ---------------------------------------------------------------------------

# Fault windows: fault_type -> {variable_name: [(k_start, k_end, value), ...]}
_FAULT_WINDOWS: dict = {
    1: {"Fg":       [(100, 120, 20.0), (500, 550, 20.0)]},
    2: {"pressure": [(500, 520,  2.0), (1000, 1200, 2.0)]},
    3: {"Fs":       [(100, 150,  2.0), (380, 460, 20.0), (1000, 1070, 20.0)]},
    4: {"Fb":       [(400, 420,  5.0), (700, 800, 10.0)]},
    5: {"Fc":       [(350, 450,  2.0), (1200, 1350, 10.0)]},
}


class MatlabWindowFault(Fault):
    """A single MATLAB actuator fault window entry.

    Represents one ``(k_start, k_end, value)`` window for a named variable.
    """

    def __init__(
        self,
        fault_type_id: int,
        variable: str,
        k_start: int,
        k_end: int,
        value: float,
    ) -> None:
        self._fault_type_id = fault_type_id
        self._variable = variable
        self._k_start = k_start
        self._k_end = k_end
        self._value = value

    @property
    def variable(self) -> str:
        return self._variable

    def is_active(self, k: int) -> bool:
        return self._k_start <= k <= self._k_end

    def get_value(self, k: int) -> float:
        return self._value if self.is_active(k) else 0.0

    def description(self) -> str:
        return (
            f"MATLAB fault type {self._fault_type_id}: {self._variable} stuck at "
            f"{self._value} (steps {self._k_start}–{self._k_end})"
        )


class MatlabSensorFault(Fault):
    """MATLAB sensor drift fault (types 7 and 8).

    Ramps linearly from 0 at FAULT_RAMP_START_STEP to max_drift at
    FAULT_RAMP_END_STEP, then holds.
    """

    def __init__(self, fault_type_id: int, variable: str, max_drift: float) -> None:
        self._fault_type_id = fault_type_id
        self._variable = variable
        self._max_drift = max_drift

    @property
    def variable(self) -> str:
        return self._variable

    def is_active(self, k: int) -> bool:
        return k > FAULT_RAMP_START_STEP

    def get_value(self, k: int) -> float:
        if k <= FAULT_RAMP_START_STEP:
            return 0.0
        elif k <= FAULT_RAMP_END_STEP:
            return self._max_drift * (k - FAULT_RAMP_START_STEP) / FAULT_RAMP_SPAN
        else:
            return self._max_drift

    def description(self) -> str:
        return (
            f"MATLAB fault type {self._fault_type_id}: {self._variable} drift "
            f"0→{self._max_drift} over steps {FAULT_RAMP_START_STEP}–{FAULT_RAMP_END_STEP}"
        )


# Pre-built MatlabSensorFault instances for types 7 and 8.
_MATLAB_SENSOR_FAULT_7 = MatlabSensorFault(7, "T_error", FAULT_T_DRIFT_MAX)
_MATLAB_SENSOR_FAULT_8 = MatlabSensorFault(8, "pH_error", FAULT_PH_DRIFT_MAX)


# ---------------------------------------------------------------------------
# Allowed fault variables for tool-layer validation
# ---------------------------------------------------------------------------

# Complete set of variable names that any fault (MATLAB or custom) can target.
# Used by the orchestrator tools layer to reject typos before they silently noop.
ALLOWED_FAULT_VARIABLES: frozenset = frozenset(
    {"Fg", "pressure", "Fs", "Fb", "Fc", "T_error", "pH_error"}
)


# ---------------------------------------------------------------------------
# Internal helpers — kept for the JIT scan path
# ---------------------------------------------------------------------------

def _apply_window_fault(
    k: int,
    var: float,
    windows: List[Tuple[int, int, float]],
) -> Tuple[float, bool]:
    """Apply a window-based fault if k falls within any window."""
    for k_start, k_end, value in windows:
        if k_start <= k <= k_end:
            return value, True
    return var, False


def get_temperature_sensor_error(k: int) -> float:
    """Get temperature sensor error (ramp function).

    Error ramps from 0 at k=FAULT_RAMP_START_STEP to FAULT_T_DRIFT_MAX
    at k=FAULT_RAMP_END_STEP and stays constant thereafter.
    """
    return _MATLAB_SENSOR_FAULT_7.get_value(k)


def get_ph_sensor_error(k: int) -> float:
    """Get pH sensor error (ramp function).

    Error ramps from 0 at k=FAULT_RAMP_START_STEP to FAULT_PH_DRIFT_MAX
    at k=FAULT_RAMP_END_STEP and stays constant thereafter.
    """
    return _MATLAB_SENSOR_FAULT_8.get_value(k)


def apply_faults(
    k: int,
    fault_type: int,
    Fg: float,
    pressure: float,
    Fs: float,
    Fb: float,
    Fc: float,
) -> FaultApplicationResult:
    """Apply MATLAB faults.

    Returns a :class:`FaultApplicationResult` with ``overridden={}`` (MATLAB
    faults do not track per-variable override history).
    """
    fault_occurred = False
    T_error = 0.0
    pH_error = 0.0

    if fault_type == 0:
        return FaultApplicationResult(Fg, pressure, Fs, Fb, Fc, T_error, pH_error, fault_occurred, {})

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

    if fault_type == 7:
        T_error = get_temperature_sensor_error(k)
        fault_occurred = T_error > 0

    if fault_type == 8:
        pH_error = get_ph_sensor_error(k)
        fault_occurred = pH_error > 0

    return FaultApplicationResult(Fg, pressure, Fs, Fb, Fc, T_error, pH_error, fault_occurred, {})


def apply_custom_faults(
    k: int,
    custom_faults: List["CustomFault"],
    Fg: float,
    pressure: float,
    Fs: float,
    Fb: float,
    Fc: float,
    T_error: float,
    pH_error: float,
) -> FaultApplicationResult:
    """Apply custom faults on top of MATLAB fault values."""
    if not custom_faults:
        return FaultApplicationResult(Fg, pressure, Fs, Fb, Fc, T_error, pH_error, False, {})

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

    return FaultApplicationResult(
        var_map["Fg"], var_map["pressure"], var_map["Fs"],
        var_map["Fb"], var_map["Fc"],
        T_error, pH_error, any_active, overridden,
    )


def apply_all_faults(
    k: int,
    fault_type: int,
    custom_faults: List["CustomFault"],
    Fg: float,
    pressure: float,
    Fs: float,
    Fb: float,
    Fc: float,
) -> FaultApplicationResult:
    """Apply MATLAB faults then custom faults in a single call.

    This is the canonical entry point for the stepper path. Both
    ``api.py`` and any future callers should use this instead of calling
    ``apply_faults`` and ``apply_custom_faults`` independently.

    Args:
        k: Current time step.
        fault_type: MATLAB fault type (0-8).
        custom_faults: List of active CustomFault instances.
        Fg, pressure, Fs, Fb, Fc: Current actuator values.

    Returns:
        :class:`FaultApplicationResult` with combined MATLAB + custom fault
        effects.  ``any_active`` is True if any fault was triggered.
        ``overridden`` reflects variables changed by custom faults only.
    """
    matlab = apply_faults(k, fault_type, Fg, pressure, Fs, Fb, Fc)
    custom = apply_custom_faults(
        k, custom_faults,
        matlab.fg, matlab.pressure, matlab.fs, matlab.fb, matlab.fc,
        matlab.t_error, matlab.ph_error,
    )
    return FaultApplicationResult(
        custom.fg, custom.pressure, custom.fs, custom.fb, custom.fc,
        custom.t_error, custom.ph_error,
        matlab.any_active or custom.any_active,
        custom.overridden,
    )


# ============================================================
# Custom fault system (runtime-injectable, stepper-only)
# ============================================================

# Valid variable names for actuator-stuck custom faults.
CUSTOM_FAULT_VARIABLES = {"Fg", "Fs", "Fb", "Fc", "pressure"}

# Valid fault types for CustomFault.
CUSTOM_FAULT_TYPES = {"stuck", "sensor_drift"}


@dataclass
class CustomFault(Fault):
    """A runtime-injectable fault with configurable severity and timing.

    Implements the ``Fault`` ABC so it can be handled alongside MATLAB faults
    polymorphically.

    Custom faults are applied after MATLAB faults in ``step_simulation()``.
    They do NOT affect the JIT-compiled scan path (``simulate_batch()``).

    Two fault types are supported:

    **Actuator stuck** (``fault_type="stuck"``):
        Overrides the named actuator to ``stuck_value`` for every step
        within the activation window.

    **Sensor drift** (``fault_type="sensor_drift"``):
        Adds a linearly ramping error to the temperature or pH sensor.

    Attributes:
        fault_id: Unique identifier (auto-assigned by inject_custom_fault).
        fault_type: "stuck" or "sensor_drift".
        variable: Affected variable name.
        stuck_value: Override value or max drift magnitude.
        start_step: Activation step (None = immediate).
        end_step: Deactivation step (None = permanent).
        ramp_steps: Ramp duration for sensor_drift.
        _description: Human-readable label.
    """

    fault_id: str = ""
    fault_type: str = "stuck"
    variable: str = "Fg"
    stuck_value: float = 0.0
    start_step: Optional[int] = None
    end_step: Optional[int] = None
    ramp_steps: int = 1
    _description: str = field(default="", repr=False)

    def is_active(self, k: int) -> bool:
        if self.start_step is not None and k < self.start_step:
            return False
        if self.end_step is not None and k > self.end_step:
            return False
        return True

    def get_value(self, k: int) -> float:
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

    def description(self) -> str:
        return self._description or f"{self.fault_type} on {self.variable}={self.stuck_value}"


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
        _description=description or f"{fault_type} on {variable}={stuck_value}",
    )
    faults_list.append(fault)
    return fault


def clear_custom_fault(
    faults_list: List[CustomFault],
    fault_id: Optional[str] = None,
    variable: Optional[str] = None,
) -> List[CustomFault]:
    """Remove custom faults by ID or variable name.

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
    """Get a complete report of all active faults at step k."""
    matlab_active = []
    matlab_affected: set = set()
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

    custom_active = []
    custom_affected: set = set()
    for f in custom_faults:
        active = f.is_active(k)
        info = {
            "fault_id": f.fault_id,
            "fault_type": f.fault_type,
            "variable": f.variable,
            "stuck_value": f.stuck_value,
            "active": active,
            "description": f.description(),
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
