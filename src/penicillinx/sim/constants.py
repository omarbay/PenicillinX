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
# MATLAB floors states 1..31 only (indpensim.m: `for n = 1:1:31`). States 32
# and 33 are mu_P_calc and mu_X_calc, reported growth rates that are allowed
# to reach zero when growth stops.
STATE_CLAMP_COUNT: int = 31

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

# ---------------------------------------------------------------------------
# Gas composition and molar constants
# (MATLAB: indpensim.m, indpensim_ode.m)
# ---------------------------------------------------------------------------

# Nitrogen mole fraction in inlet air (dry).
# MATLAB indpensim.m: 0.7902 used in OUR/CER off-gas balance.
N2_INLET_FRACTION: float = 0.7902

# Oxygen molecular weight [g/mol].  Used in OUR calculation: 32 g/mol / 22.4 L/mol.
O2_MW: float = 32.0

# Carbon dioxide molecular weight [g/mol].  Used in CER calculation.
CO2_MW: float = 44.0

# Dry air molecular weight [g/mol].  Used in off-gas mole fraction denominator.
AIR_MW: float = 28.97

# Molar volume of ideal gas at STP [L/mol] (0°C, 1 atm).
MOLAR_VOLUME_STP: float = 22.4

# CER scaling factor applied to CO2 mole fraction in off-gas balance.
# MATLAB indpensim.m line ~365.
CER_SCALING_FACTOR: float = 0.65

# CER offset term in off-gas N2-balance calculation.
# MATLAB indpensim.m line ~365.
CER_OFFSET: float = 0.033

# Minimum off-gas denominator to avoid divide-by-zero in N2-balance.
OFFGAS_MIN_FRACTION: float = 0.01

# ---------------------------------------------------------------------------
# Physical constants for ODE calculations
# (MATLAB: indpensim_ode.m)
# ---------------------------------------------------------------------------

# Base broth density [kg/m³] used in pressure/viscosity calculations.
# MATLAB indpensim_ode.m line ~240.
BROTH_BASE_DENSITY_KG_M3: float = 1100.0

# Acceleration due to gravity [m/s²].
GRAVITY: float = 9.81

# Unit conversion: Pa → bar  (1 Pa = 1e-5 bar).
PRESSURE_PA_TO_BAR: float = 1e-5

# Minimum viscosity value [cP]; broth below this threshold is clamped.
# Prevents unrealistic low-viscosity states. MATLAB indpensim_ode.m: if visc <= 4.
VISCOSITY_THRESHOLD: float = 4.0
VISCOSITY_MIN: float = 1.0

# Viscosity scaling divisor used in power-number correlation.
# MATLAB indpensim_ode.m line ~497: vis_scaled = viscosity / 100.
VISCOSITY_SCALING: float = 100.0

# ---------------------------------------------------------------------------
# Rushton-impeller gas-liquid power correlation (Eq. from indpensim_ode.m)
# P_g = POWER_LAW_COEFF * (P0² * N * D³ / Q_g^0.56)^POWER_LAW_EXP
# Reference: Nienow (1990) / original MATLAB indpensim_ode.m line ~465.
# ---------------------------------------------------------------------------

POWER_LAW_COEFF: float = 0.706
POWER_LAW_EXP: float = 0.45

# ---------------------------------------------------------------------------
# Henry's law: CO2 solubility temperature dependence
# Henrys_c_co2 = exp(HENRYS_CO2_A - HENRYS_CO2_B / max(T - HENRYS_CO2_C, 1.0))
# MATLAB indpensim_ode.m line ~611.
# ---------------------------------------------------------------------------

HENRYS_CO2_A: float = 11.25
HENRYS_CO2_B: float = 395.9
HENRYS_CO2_C: float = 175.9

# ---------------------------------------------------------------------------
# Inhibition kinetics constants
# (MATLAB: indpensim_ode.m)
# ---------------------------------------------------------------------------

# Scale factor in all smooth-step inhibition terms: 0.5 * (1 ± tanh(...)).
# Normalises the tanh to the range [0, 1].
INHIBITION_TANH_SCALE: float = 0.5

# Penicillin inhibition scaling factor in inhibition model 2.
# MATLAB indpensim_ode.m line ~330.
PENICILLIN_INHIBITION_SCALE: float = 2.5

# Default hydrolysis rate mu_h when inhibition flag is 0 (no inhibition).
# MATLAB indpensim_ode.m line ~274.
MU_H_DEFAULT_NO_INHIB: float = 0.003

# ---------------------------------------------------------------------------
# Water chemistry
# ---------------------------------------------------------------------------

# Water ion product Kw = [H+][OH-] at 25°C [mol²/L²].
# Used in both pH_H_basic and the pH quadratic formula: 4*Kw appears as the
# discriminant constant.  All pH chemistry constants derive from this.
KW_WATER: float = 1e-14

# Guard against log10(0) when converting pH_H → pH.
PH_UNDERFLOW_MIN: float = 1e-30

# Physical floor for [H+] inside the ODE.  At pH_H < PH_H_FLOOR the basic-branch
# term Kw/pH_H² becomes O(1e4) h⁻¹ or larger, making the ODE positively unstable
# for explicit solvers.  pH_H = 1e-8 corresponds to pH = 8; fermentation broth
# should never reach pH > 8 under normal operating conditions.
PH_H_FLOOR: float = 1e-8

# ---------------------------------------------------------------------------
# Vacuole population balance
# ---------------------------------------------------------------------------

# Number of size bins in the vacuole population model.
# MATLAB indpensim_ode.m: n is a 10-element vector.
VACUOLE_N_BINS: int = 10

# Smallest vacuole mean radius [m].  Used as r_means[0].
# MATLAB indpensim_ode.m line ~357: r_means = 1.5e-4 + arange(9) * delta_r.
VACUOLE_INITIAL_RADIUS: float = 1.5e-4

# ---------------------------------------------------------------------------
# Default agitator and viscosity values
# (MATLAB: indpensim.m / indpensim_ode.m — RPM is fixed at 100; initial
#  viscosity and viscosity_flag=0 initial value are both 4 cP)
# ---------------------------------------------------------------------------

# Agitator speed [RPM] — held constant throughout the simulation.
DEFAULT_RPM: float = 100.0

# Initial broth viscosity [cP] used in ControlInputs and SimulationState.
# Matches the viscosity floor VISCOSITY_MIN (1 cP) guard but is the
# starting value, not the minimum.
DEFAULT_VISCOSITY: float = 4.0

# ---------------------------------------------------------------------------
# ODE adaptive solver settings
# (MATLAB: indpensim.m uses fixed-step RK4; Python uses diffrax adaptive)
# ---------------------------------------------------------------------------

# Relative and absolute tolerances for the adaptive ODE solver (dopri5 / kvaerno5).
ODE_RTOL: float = 1e-3
ODE_ATOL: float = 1e-6

# Denominator for adaptive solver minimum step size: dtmin = h_ode / ODE_DTMIN_FACTOR.
# Limits how small the PID controller can shrink the step size before forcing a step.
ODE_DTMIN_FACTOR: int = 100

# Maximum number of internal steps for adaptive solver before giving up.
ADAPTIVE_SOLVER_MAX_STEPS: int = 2000

# Maximum number of internal steps for the Euler fallback solver.
EULER_SOLVER_MAX_STEPS: int = 16 ** 4  # 65 536

# ---------------------------------------------------------------------------
# MATLAB fault type ramp parameters
# (MATLAB: fctrl_indpensim.m — sensor drift faults types 6 and 7)
# ---------------------------------------------------------------------------

# Ramp window: temperature error ramps from 0 to FAULT_T_DRIFT_MAX over steps
# FAULT_RAMP_START_STEP..FAULT_RAMP_END_STEP, then holds.
# pH error ramps similarly to FAULT_PH_DRIFT_MAX.
FAULT_RAMP_START_STEP: int = 200
FAULT_RAMP_END_STEP: int = 800
FAULT_RAMP_SPAN: float = float(FAULT_RAMP_END_STEP - FAULT_RAMP_START_STEP)  # 600.0
FAULT_T_DRIFT_MAX: float = 0.4   # Maximum temperature sensor drift [K]
FAULT_PH_DRIFT_MAX: float = 0.1  # Maximum pH sensor drift [pH units]

# ---------------------------------------------------------------------------
# Offline measurement sampling
# (MATLAB: indpensim.m — off-line measurement logic)
# ---------------------------------------------------------------------------

# Offline measurements are taken every OFFLINE_SAMPLE_INTERVAL steps.
# At h=0.2 h/step this equals one measurement every 2.4 h.
OFFLINE_SAMPLE_INTERVAL: int = 12

# Steps of lab-processing delay before an offline measurement is available.
# At h=0.2 h/step this equals 0.8 h delay.
OFFLINE_SAMPLE_DELAY: int = 4

# ---------------------------------------------------------------------------
# Growth-rate history buffer (muX decline detector)
# ---------------------------------------------------------------------------

# Length of the rolling window used to detect declining muX (biomass growth rate).
# Set to 2 * ODE_SUBSTEPS = 2 * 20 = 40 sampling intervals stored per check.
# MATLAB indpensim.m uses a 66-element history; kept here to match exactly.
MUX_HISTORY_LENGTH: int = 66

# Minimum step index before muX-decline detection is activated.
MUX_REDUCTION_STEP_THRESHOLD: int = 65

# Minimum number of declining muX values in the window to trigger reduction.
MUX_DECLINING_COUNT_THRESHOLD: int = 63

# ---------------------------------------------------------------------------
# PID controller numerical thresholds
# (MATLAB: PIDSimple3.m)
# ---------------------------------------------------------------------------

# Integral time below this threshold disables the integral term (avoids 1/0).
PID_TI_MIN_THRESHOLD: float = 1e-7

# Derivative time below this threshold disables the derivative term.
PID_TD_MIN_THRESHOLD: float = 0.001

# Sampling time (h) floor used in the derivative term denominator to guard
# against division by zero. Distinct from PID_TI_MIN_THRESHOLD which guards Ti.
PID_H_MIN_THRESHOLD: float = 1e-7

# ---------------------------------------------------------------------------
# ODE physical unit conversion constants
# (MATLAB: indpensim_ode.m)
# ---------------------------------------------------------------------------

# Exponent in the evaporation rate formula: exp(EVAP_RATE_EXP * (T - T0) / (Tv - T0)).
# MATLAB indpensim_ode.m line ~444.
EVAP_RATE_EXP: float = 2.5

# Exponent on gas-flow term in the Rushton aeration power correlation.
# MATLAB indpensim_ode.m line ~492: Fg^0.56.
AERATION_FLOW_EXP: float = 0.56

# Minutes per hour: converts [L/min] <-> [L/h] in OTR / off-gas flow expressions.
# MATLAB indpensim_ode.m lines ~542, 544, 547, 634.
MIN_PER_HR: float = 60.0

# Unit conversion in dissolved-O2 ODE: OTR [mg/(L·min)] x volume [m³] -> [mg/min].
# Factor 0.001 converts [mg/L·m³] to consistent SI units in the gas-phase balance.
# MATLAB indpensim_ode.m line ~547.
O2_UNIT_CONV: float = 0.001

# ---------------------------------------------------------------------------
# PAA PI controller defaults
# (MATLAB: fctrl_indpensim.m lines 400-440; Paper: Goldrick et al. 2019,
#  Section 5.1 "Control stage", line 297)
#
# Why both `"predicted"` and `"true"` are exposed:
#
# The paper (Goldrick et al. 2019, Section 5.1, "Control stage") is explicit
# that the PI loop's PV is the filtered Raman soft-sensor — that's the entire
# point of the PAT/QbD argument the paper makes. A real plant operator has no
# access to the true PAA state in real-time; the soft-sensor is what makes
# closed-loop control physically realizable. Therefore "predicted" is the
# default and is the correct mode for any RL training where the policy is
# meant to transfer to a real plant.
#
# However, the shipped MATLAB simulator (fctrl_indpensim.m:405-410) ships
# with PAA_err = PAA_sp - X.PAA.y(k-1) — i.e., error built from the true ODE
# state, not the soft-sensor. This appears to be a half-finished migration:
# the commented-out lines fctrl_indpensim.m:418-419 show the author was in
# the middle of switching to X.PAA_pred.y for the error too, paired with a
# D-input window at k-2/k-3/k-4 that is internally consistent with that
# older error indexing. The shipped code has the new error window (k-1, k-2)
# but the orphaned old D-window (k-2, k-3, k-4).
#
# Several published RL/control studies use the MATLAB simulator as-is. If
# they did not patch this line, their controllers had silent oracle access
# to the true PAA — meaning their reported policies may not transfer to a
# plant where only the soft-sensor is available. The "true" mode is
# preserved so we can:
#   1. Reproduce those studies bit-for-bit (within ODE/RNG tolerance) and
#      verify the discrepancy.
#   2. Run controlled ablations ("predicted" vs "true") to quantify the bias.
#
# Use "predicted" for any controller you intend to deploy. Use "true" only
# for replication studies.
# ---------------------------------------------------------------------------

PAA_PI_SETPOINT: float      = 1250.0    # mg/L  (paper Fig. 6C; MATLAB ships 1200)
PAA_PI_KP: float            = 0.1       #       (MATLAB fctrl_indpensim.m:437)
PAA_PI_TI: float            = 0.5       # h     (MATLAB fctrl_indpensim.m:437)
PAA_PI_TD: float            = 0.0       #       PI, not PID
PAA_PI_HOLDOFF_H: float     = 25.0      # h     (paper line 297; MATLAB ships 10h)
PAA_PI_FPAA_MIN: float      = 0.0       # L/h
PAA_PI_FPAA_MAX: float      = 150.0     # L/h
PAA_PI_D_DELAY_STEPS: int   = 1         #       Default to MATLAB indexing for off-script Td>0 experiments