"""Simulation constants for IndPenSim.

All numeric constants are collected here, mirroring the role of Parameter_list.m
in the original MATLAB codebase. Constants are grouped by subsystem and annotated
with their MATLAB source file and line reference where applicable.

Model parameters (the 105 biological/process parameters that vary batch-to-batch)
live in core/parameters.py, not here. This file covers fixed control and solver
constants that are not batch-specific.
"""

# ---------------------------------------------------------------------------
# ODE Solver constants
# (MATLAB: indpensim.m)
# ---------------------------------------------------------------------------

# Number of fixed ODE sub-steps per sampling interval.
# Gives h_ode = h / ODE_SUBSTEPS (e.g. h=0.2h → h_ode=0.01h = 36 sec).
# MATLAB indpensim.m: h_ode = h / 20 (line ~96).
ODE_SUBSTEPS: int = 20

# All 33 ODE state variables are clamped to this floor after each step to prevent
# log-domain errors in inhibition kinetics and to match MATLAB behaviour.
# MATLAB indpensim.m lines 216-220: if y_sol(end,n) <= 0, y_sol(end,n) = 0.001.
STATE_CLAMP_MIN: float = 0.001

# ---------------------------------------------------------------------------
# DO2 stability clamp
# (MATLAB: indpensim.m lines 252-257)
# ---------------------------------------------------------------------------

# If DO2 drops below this value (mg/L) after integration, it is hard-clamped.
# MATLAB: if X.DO2.y(k) < 2, X.DO2.y(k) = 1
DO2_CHECK_THRESHOLD: float = 2.0

# Value to which DO2 is clamped when below the check threshold (mg/L).
DO2_CLAMP_VALUE: float = 1.0

# ---------------------------------------------------------------------------
# pH PID controller gains
# (MATLAB: fctrl_indpensim.m)
# PID signature: pid_controller(u_prev, e, e_prev, y, y_prev, y_prev2, u_min, u_max, K_p, T_i, T_d, h)
# ---------------------------------------------------------------------------

# No control action applied when |pH_error| < PH_DEADBAND.
# MATLAB fctrl_indpensim.m: if ph_err >= -0.05 / elif ph_err <= -0.05
PH_DEADBAND: float = 0.05

# Base addition controller (Fb). fctrl_indpensim.m lines ~120-135.
PH_BASE_U_MAX: float = 225.0   # Maximum base flow rate [L/h]
PH_BASE_KP: float = 8e-2       # Proportional gain
PH_BASE_TI: float = 4e-5       # Integral time [h]
PH_BASE_TD: float = 8.0        # Derivative time [h]

# Acid addition controller (Fa). fctrl_indpensim.m lines ~136-150.
PH_ACID_U_MAX: float = 225.0   # Maximum acid flow rate [L/h]
PH_ACID_KP: float = 8e-2       # Proportional gain
PH_ACID_TI: float = 12.5       # Integral time [h]
PH_ACID_TD: float = 0.125      # Derivative time [h]

# ---------------------------------------------------------------------------
# Temperature PID controller gains
# (MATLAB: fctrl_indpensim.m)
# ---------------------------------------------------------------------------

# No heating applied when temp_error > TEMP_DEADBAND (i.e. we're cooling).
# MATLAB fctrl_indpensim.m: if temp_err <= 0.05
TEMP_DEADBAND: float = 0.05

# Shared upper limit for both cooling and heating flow rates [L/h].
TEMP_U_MAX: float = 1.5e3

# Cooling controller (Fc). fctrl_indpensim.m lines ~152-170.
TEMP_COOL_KP: float = -300.0   # Proportional gain (negative: more error → more coolant)
TEMP_COOL_TI: float = 1.6      # Integral time [h]
TEMP_COOL_TD: float = 0.005    # Derivative time [h]

# Heating controller (Fh). fctrl_indpensim.m lines ~171-185.
TEMP_HEAT_KP: float = 50.0     # Proportional gain
TEMP_HEAT_TI: float = 0.05     # Integral time [h]
TEMP_HEAT_TD: float = 1.0      # Derivative time [h]

# ---------------------------------------------------------------------------
# Flow rate floor
# (MATLAB: fctrl_indpensim.m lines 153-158)
# ---------------------------------------------------------------------------

# Minimum coolant / heating flow rate to avoid numerical zero issues.
# MATLAB: if Fc < 1e-4, Fc = 1e-4 / if Fh < 1e-4, Fh = 1e-4
FLOW_MIN: float = 1e-4

# ---------------------------------------------------------------------------
# Gas phase constants
# (MATLAB: indpensim.m)
# ---------------------------------------------------------------------------

# Inlet oxygen mole fraction (dry air). Used for OUR / CER calculation.
# Note: Parameter_list.m par(100) uses 0.21; the Python simulation matches
# fctrl_indpensim.m which uses 0.204 (accounting for humidity/CO2 in air).
# MATLAB indpensim.m line ~430.
O2_INLET_FRACTION: float = 0.204