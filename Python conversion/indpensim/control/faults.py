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

from typing import Tuple
import jax.numpy as jnp


def apply_aeration_fault(
    k: int,
    Fg: float,
) -> Tuple[float, bool]:
    """Apply aeration rate fault.
    
    Fault occurs at k=100-120 and k=500-550, setting Fg=20.
    
    Args:
        k: Current time step
        Fg: Current aeration rate [m³/h]
        
    Returns:
        Tuple of (modified Fg, fault_occurred)
    """
    fault_occurred = False
    
    if 100 <= k <= 120:
        Fg = 20.0
        fault_occurred = True
    elif 500 <= k <= 550:
        Fg = 20.0
        fault_occurred = True
    
    return Fg, fault_occurred


def apply_pressure_fault(
    k: int,
    pressure: float,
) -> Tuple[float, bool]:
    """Apply vessel pressure fault.
    
    Fault occurs at k=500-520 and k=1000-1200, setting pressure=2.
    
    Args:
        k: Current time step
        pressure: Current pressure [bar]
        
    Returns:
        Tuple of (modified pressure, fault_occurred)
    """
    fault_occurred = False
    
    if 500 <= k <= 520:
        pressure = 2.0
        fault_occurred = True
    elif 1000 <= k <= 1200:
        pressure = 2.0
        fault_occurred = True
    
    return pressure, fault_occurred


def apply_substrate_fault(
    k: int,
    Fs: float,
) -> Tuple[float, bool]:
    """Apply substrate feed rate fault.
    
    Faults occur at:
    - k=100-150: Fs=2
    - k=380-460: Fs=20
    - k=1000-1070: Fs=20
    
    Args:
        k: Current time step
        Fs: Current substrate feed rate [L/h]
        
    Returns:
        Tuple of (modified Fs, fault_occurred)
    """
    fault_occurred = False
    
    if 100 <= k <= 150:
        Fs = 2.0
        fault_occurred = True
    elif 380 <= k <= 460:
        Fs = 20.0
        fault_occurred = True
    elif 1000 <= k <= 1070:
        Fs = 20.0
        fault_occurred = True
    
    return Fs, fault_occurred


def apply_base_fault(
    k: int,
    Fb: float,
) -> Tuple[float, bool]:
    """Apply base flow rate fault.
    
    Faults occur at:
    - k=400-420: Fb=5
    - k=700-800: Fb=10
    
    Args:
        k: Current time step
        Fb: Current base flow rate [L/h]
        
    Returns:
        Tuple of (modified Fb, fault_occurred)
    """
    fault_occurred = False
    
    if 400 <= k <= 420:
        Fb = 5.0
        fault_occurred = True
    elif 700 <= k <= 800:
        Fb = 10.0
        fault_occurred = True
    
    return Fb, fault_occurred


def apply_coolant_fault(
    k: int,
    Fc: float,
) -> Tuple[float, bool]:
    """Apply coolant flow rate fault.
    
    Faults occur at:
    - k=350-450: Fc=2
    - k=1200-1350: Fc=10
    
    Args:
        k: Current time step
        Fc: Current coolant flow rate [L/h]
        
    Returns:
        Tuple of (modified Fc, fault_occurred)
    """
    fault_occurred = False
    
    if 350 <= k <= 450:
        Fc = 2.0
        fault_occurred = True
    elif 1200 <= k <= 1350:
        Fc = 10.0
        fault_occurred = True
    
    return Fc, fault_occurred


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
        # Linear interpolation from 0 to 0.4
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
        # Linear interpolation from 0 to 0.1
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
        # No faults
        return Fg, pressure, Fs, Fb, Fc, T_error, pH_error, fault_occurred
    
    # Aeration fault (1 or 6)
    if fault_type == 1 or fault_type == 6:
        Fg, f = apply_aeration_fault(k, Fg)
        fault_occurred = fault_occurred or f
    
    # Pressure fault (2 or 6)
    if fault_type == 2 or fault_type == 6:
        pressure, f = apply_pressure_fault(k, pressure)
        fault_occurred = fault_occurred or f
    
    # Substrate fault (3 or 6)
    if fault_type == 3 or fault_type == 6:
        Fs, f = apply_substrate_fault(k, Fs)
        fault_occurred = fault_occurred or f
    
    # Base fault (4 or 6)
    if fault_type == 4 or fault_type == 6:
        Fb, f = apply_base_fault(k, Fb)
        fault_occurred = fault_occurred or f
    
    # Coolant fault (5 or 6)
    if fault_type == 5 or fault_type == 6:
        Fc, f = apply_coolant_fault(k, Fc)
        fault_occurred = fault_occurred or f
    
    # Temperature sensor error (7)
    if fault_type == 7:
        T_error = get_temperature_sensor_error(k)
        fault_occurred = T_error > 0
    
    # pH sensor error (8)
    if fault_type == 8:
        pH_error = get_ph_sensor_error(k)
        fault_occurred = pH_error > 0
    
    return Fg, pressure, Fs, Fb, Fc, T_error, pH_error, fault_occurred
