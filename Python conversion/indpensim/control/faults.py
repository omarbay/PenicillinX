"""Fault injection for IndPenSim simulation.

Implements fault scenarios from MATLAB fctrl_indpensim.m (lines 322-398).

Fault types:
    0: No faults
    1: Aeration rate fault
    2: Vessel back pressure fault
    3: Substrate feed rate fault
    4: Base flow rate fault
    5: Coolant flow rate fault
    6: All of the above
    7: Temperature sensor error
    8: pH sensor error
"""

from __future__ import annotations

from typing import List, Tuple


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
