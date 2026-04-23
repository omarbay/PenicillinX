"""ODE system for IndPenSim simulation.

Direct port of MATLAB indpensim_ode.m.

This module contains the core differential equations for the bioreactor model,
implementing all 33 state derivatives.

The ODE system models:
- Biomass growth in 4 morphological regions (A0, A1, A3, A4)
- Penicillin production
- Substrate utilization
- Dissolved oxygen dynamics (kLa model)
- Off-gas composition (O2, CO2)
- Temperature dynamics with cooling/heating
- pH dynamics with acid/base control
- Vacuole population balance
- PAA and nitrogen dynamics

Reference: indpensim_ode.m lines 1-579
"""

from __future__ import annotations

import jax.numpy as jnp
from jaxtyping import Array, Float

from penicillin_gym.sim.core.types import SimulationState, ControlInputs
from penicillin_gym.sim.core.parameters import ModelParameters
from penicillin_gym.sim.core.chemistry import (
    pH_H_to_pH,
    clamp_viscosity,
    sphere_volume,
)
from penicillin_gym.sim.constants import (
    BROTH_BASE_DENSITY_KG_M3,
    GRAVITY,
    PRESSURE_PA_TO_BAR,
    INHIBITION_TANH_SCALE,
    MU_H_DEFAULT_NO_INHIB,
    PENICILLIN_INHIBITION_SCALE,
    VACUOLE_INITIAL_RADIUS,
    POWER_LAW_COEFF,
    POWER_LAW_EXP,
    O2_MW,
    CO2_MW,
    AIR_MW,
    MOLAR_VOLUME_STP,
    OFFGAS_MIN_FRACTION,
    HENRYS_CO2_A,
    HENRYS_CO2_B,
    HENRYS_CO2_C,
    KW_WATER,
    PH_UNDERFLOW_MIN,
    PH_H_FLOOR,
    VISCOSITY_SCALING,
    EVAP_RATE_EXP,
    AERATION_FLOW_EXP,
    MIN_PER_HR,
    O2_UNIT_CONV,
)


def compute_derivatives(
    t: float,
    state: SimulationState,
    params: ModelParameters,
    inputs: ControlInputs,
    inhib_flag: int = 2,
    dist_flag: int = 0,
    viscosity_flag: int = 0,
    # Disturbances (added to base parameters)
    distMuP: float = 0.0,
    distMuX: float = 0.0,
    distcs: float = 0.0,
    distcoil: float = 0.0,
    distabc: float = 0.0,
    distPAA: float = 0.0,
    distTcin: float = 0.0,
    distO_2in: float = 0.0,
    h_ode: float = 0.01,
) -> SimulationState:
    """Compute state derivatives for ODE integration.
    
    Direct port of MATLAB indpensim_ode.m.
    
    Args:
        t: Current time [h]
        state: Current state vector
        params: Model parameters
        inputs: Control inputs for current step
        inhib_flag: Inhibition mode (0=none, 1=DO2/T/pH, 2=full)
        dist_flag: Disturbance flag (0=none, 1=enabled)
        viscosity_flag: Viscosity source (0=simulated, 1=input)
        distMuP-distO_2in: Disturbance values
        h_ode: ODE sub-step size [h] (used for pH H+ balance)
        
    Returns:
        SimulationState containing derivatives (dy/dt)
    """
    # Extract state variables
    s = state.S                    # Substrate [g/L]
    DO2 = state.DO2               # Dissolved O2 [mg/L]
    O2 = state.O2                 # O2 off-gas [%]
    P = state.P                   # Penicillin [g/L]
    V = state.V                   # Volume [L]
    Wt = state.Wt                 # Weight [kg]
    pH_H = state.pH_H             # H+ concentration [mol/L]
    # Two-sided clamp: PH_H_FLOOR prevents the basic-branch Kw/pH_H² term from
    # becoming positively unstable (occurs when pH drifts above ~8, e.g. during
    # aggressive drainage).  PH_UNDERFLOW_MIN guards sqrt_arg against log10(0).
    pH_H = jnp.maximum(pH_H, PH_H_FLOOR)
    T = state.T                   # Temperature [K]
    Q = state.Q                   # Heat [kJ]
    viscosity = state.viscosity   # Viscosity [cP]
    culture_age = state.culture_age
    a0 = state.a0                 # Biomass A0 [g/L]
    a1 = state.a1                 # Biomass A1 [g/L]
    a3 = state.a3                 # Biomass A3 [g/L]
    a4 = state.a4                 # Biomass A4 [g/L]
    CO2outgas = state.CO2outgas   # CO2 off-gas [%]
    CO2_d = state.CO2_d           # Dissolved CO2 [mg/L]
    PAA = state.PAA               # PAA [mg/L]
    NH3 = state.NH3               # Nitrogen [mg/L]
    
    # Vacuole states
    n = state.n
    nm = state.nm
    phi0 = state.phi0
    
    # Extract parameters
    mu_p = params.mu_p
    mux_max = params.mux_max
    ratio_mu_e_mu_b = params.ratio_mu_e_mu_b
    P_std_dev = params.P_std_dev
    mean_P = params.mean_P
    mu_v = params.mu_v
    mu_a = params.mu_a
    mu_diff = params.mu_diff
    beta_1 = params.beta_1
    K_b = params.K_b
    K_diff = params.K_diff
    K_diff_L = params.K_diff_L
    K_e = params.K_e
    K_v = params.K_v
    delta_r = params.delta_r
    k_v = params.k_v
    D = params.D
    rho_a0 = params.rho_a0
    rho_d = params.rho_d
    mu_h = params.mu_h
    r_0 = params.r_0
    delta_0 = params.delta_0
    
    Y_sX = params.Y_sX
    Y_sP = params.Y_sP
    m_s = params.m_s
    c_oil = params.c_oil
    c_s = params.c_s
    Y_O2_X = params.Y_O2_X
    Y_O2_P = params.Y_O2_P
    m_O2_X = params.m_O2_X
    alpha_kla = params.alpha_kla
    a = params.a
    b = params.b
    c = params.c
    d = params.d
    Henrys_c = params.Henrys_c
    n_imp = params.n_imp
    r = params.r
    r_imp = params.r_imp
    Po = params.Po
    epsilon = params.epsilon
    R = params.R
    X_crit_DO2 = params.X_crit_DO2
    P_crit_DO2 = params.P_crit_DO2
    A_inhib = params.A_inhib
    Tf = params.Tf
    Tw = params.Tw
    Tcin = params.Tcin
    Th = params.Th
    Tair = params.Tair
    C_ps = params.C_ps
    C_pw = params.C_pw
    delta_H_evap = params.delta_H_evap
    U_jacket = params.U_jacket
    A_c = params.A_c
    Eg = params.Eg
    Ed = params.Ed
    k_g = params.k_g
    k_d = params.k_d
    Y_QX = params.Y_QX
    abc = params.abc
    gamma1 = params.gamma1
    gamma2 = params.gamma2
    m_ph = params.m_ph
    K1 = params.K1
    K2 = params.K2
    N_conc_oil = params.N_conc_oil
    N_conc_paa = params.N_conc_paa
    N_conc_shot = params.N_conc_shot
    Y_NX = params.Y_NX
    Y_NP = params.Y_NP
    m_N = params.m_N
    X_crit_N = params.X_crit_N
    PAA_c = params.PAA_c
    Y_PAA_P = params.Y_PAA_P
    Y_PAA_X = params.Y_PAA_X
    m_PAA = params.m_PAA
    X_crit_PAA = params.X_crit_PAA
    P_crit_PAA = params.P_crit_PAA
    B_1 = params.B_1
    B_2 = params.B_2
    B_3 = params.B_3
    B_4 = params.B_4
    B_5 = params.B_5
    delta_c_0 = params.delta_c_0
    k_3 = params.k_3
    k1 = params.k1
    k2 = params.k2
    t1 = params.t1
    t2 = params.t2
    q_co2 = params.q_co2
    X_crit_CO2 = params.X_crit_CO2
    alpha_evp = params.alpha_evp
    beta_T = params.beta_T
    pho_g = params.pho_g
    pho_oil = params.pho_oil
    pho_w = params.pho_w
    pho_paa = params.pho_paa
    O_2_in = params.O_2_in
    N2_in = params.N2_in
    C_CO2_in = params.C_CO2_in
    Tv = params.Tv
    T0 = params.T0
    alpha_1 = params.alpha_1
    
    # Extract control inputs
    Fs = inputs.Fs
    Fg = inputs.Fg / 60.0  # Convert m³/min to m³/s (MATLAB indpensim_ode.m line 178)
    RPM = inputs.RPM
    Fc = inputs.Fc
    Fh = inputs.Fh
    Fb = inputs.Fb
    Fa = inputs.Fa
    Fw = jnp.maximum(inputs.Fw, 0.0)  # Correct for negative
    pressure = inputs.pressure
    Fpaa = inputs.Fpaa
    Foil = inputs.Foil
    NH3_shots = inputs.NH3_shots
    F_discharge = inputs.Fremoved
    
    # Handle viscosity source
    if viscosity_flag != 0:
        viscosity = inputs.viscosity  # Use input; otherwise keep simulated value
    
    # Apply disturbances
    if dist_flag == 1:
        mu_p = mu_p + distMuP
        mux_max = mux_max + distMuX
        c_s = c_s + distcs
        c_oil = c_oil + distcoil
        abc = abc + distabc
        PAA_c = PAA_c + distPAA
        Tcin = Tcin + distTcin
        O_2_in = O_2_in + distO_2in
    
    # =========================================================================
    # Process calculations (lines 209-243 in MATLAB)
    # =========================================================================
    
    # Broth density
    pho_b = BROTH_BASE_DENSITY_KG_M3 + P + a0 + a1 + a3 + a4
    
    # Total biomass
    total_X = a0 + a1 + a3 + a4
    
    # Age-dependent term (line 225)
    A_t1 = culture_age / (total_X + 1e-10)
    
    # Liquid height in vessel (line 234)
    h_b = (V / 1000.0) / (jnp.pi * r**2)
    h_b = h_b * (1.0 - epsilon)  # Ungassed height
    
    # Log mean pressure (lines 237-240)
    pressure_bottom = 1.0 + pressure + (pho_b * h_b) * GRAVITY * PRESSURE_PA_TO_BAR
    pressure_top = 1.0 + pressure
    pressure_ratio = pressure_bottom / pressure_top
    # L'Hôpital fallback: when top ≈ bottom, log(ratio) → 0 and ratio → 1, so use arithmetic mean
    log_mean_pressure = jnp.where(
        jnp.abs(pressure_ratio - 1.0) < 1e-6,
        (pressure_bottom + pressure_top) / 2.0,
        (pressure_bottom - pressure_top) / jnp.log(pressure_ratio),
    )
    total_pressure = log_mean_pressure
    
    # Ensure minimum viscosity (MATLAB: if viscosity < 4, set to 1)
    viscosity = clamp_viscosity(viscosity)
    
    # Saturation DO2 (line 243)
    DOstar_tp = (total_pressure * O_2_in) / Henrys_c  # [mg/L]
    
    # =========================================================================
    # Inhibition terms (lines 246-301)
    # =========================================================================
    
    # Pre-compute DO2 inhibition — identical formula in inhib_flag 1 and 2
    DO_2_inhib_X = INHIBITION_TANH_SCALE * (1.0 - jnp.tanh(A_inhib * (X_crit_DO2 * DOstar_tp - DO2)))
    DO_2_inhib_P = INHIBITION_TANH_SCALE * (1.0 - jnp.tanh(A_inhib * (P_crit_DO2 * DOstar_tp - DO2)))

    # Hydrolysis rate — used by inhib_flag 1 and 2 (pH_H clamped at top; use utility)
    pH_val = pH_H_to_pH(pH_H)
    k4 = jnp.exp(B_1 + B_2 * pH_val + B_3 * T + B_4 * pH_val**2 + B_5 * T**2)

    if inhib_flag == 0:
        pH_inhib = 1.0
        NH3_inhib = 1.0
        T_inhib = 1.0
        mu_h_used = MU_H_DEFAULT_NO_INHIB
        DO_2_inhib_X = 1.0
        DO_2_inhib_P = 1.0
        CO2_inhib = 1.0
        PAA_inhib_X = 1.0
        PAA_inhib_P = 1.0
    elif inhib_flag == 1:
        # pH inhibition
        pH_inhib = 1.0 / (1.0 + pH_H / K1 + K2 / pH_H)
        NH3_inhib = 1.0
        T_inhib = 1.0  # Simplified
        CO2_inhib = 1.0
        PAA_inhib_X = 1.0
        PAA_inhib_P = 1.0

        # Hydrolysis rate from pH and T (pH_H clamped at top; use utility)
        mu_h_used = k4
    else:  # inhib_flag == 2 (full inhibition)
        # pH inhibition
        pH_inhib = 1.0 / (1.0 + pH_H / K1 + K2 / pH_H)

        # NH3 inhibition
        NH3_inhib = INHIBITION_TANH_SCALE * (1.0 - jnp.tanh(A_inhib * (X_crit_N - NH3)))

        # Temperature inhibition (MATLAB line ~280: no clamp, can go negative at extreme T)
        T_inhib = k_g * jnp.exp(-Eg / (R * T)) - k_d * jnp.exp(-Ed / (R * T))

        # CO2 inhibition
        CO2_inhib = INHIBITION_TANH_SCALE * (1.0 + jnp.tanh(A_inhib * (X_crit_CO2 - CO2_d * 1000.0)))

        # PAA inhibition
        PAA_inhib_X = INHIBITION_TANH_SCALE * (1.0 + jnp.tanh(X_crit_PAA - PAA))
        PAA_inhib_P = INHIBITION_TANH_SCALE * (1.0 + jnp.tanh(-P_crit_PAA + PAA))

        # Hydrolysis rate
        mu_h_used = k4
    
    # =========================================================================
    # Rate equations (lines 307-348)
    # =========================================================================
    
    # Penicillin inhibition curve
    P_inhib = PENICILLIN_INHIBITION_SCALE * P_std_dev * (
        (P_std_dev * jnp.sqrt(2.0 * jnp.pi))**(-1) *
        jnp.exp(-0.5 * ((s - mean_P) / P_std_dev)**2)
    )
    
    # Specific growth rates with inhibition
    mu_a0 = ratio_mu_e_mu_b * mux_max * pH_inhib * NH3_inhib * T_inhib * DO_2_inhib_X * CO2_inhib * PAA_inhib_X
    mu_e = mux_max * pH_inhib * NH3_inhib * T_inhib * DO_2_inhib_X * CO2_inhib * PAA_inhib_X
    
    # Age-dependent differentiation
    K_diff_adj = K_diff - A_t1 * beta_1
    K_diff_adj = jnp.maximum(K_diff_adj, K_diff_L)
    
    # Growing A0 region
    r_b0 = mu_a0 * a1 * s / (K_b + s)
    r_sb0 = Y_sX * r_b0
    
    # Non-growing A1 region
    r_e1 = mu_e * a0 * s / (K_e + s)
    r_se1 = Y_sX * r_e1
    
    # Differentiation A0 -> A1
    r_d1 = mu_diff * a0 / (K_diff_adj + s)
    r_m0 = m_s * a0 / (K_diff_adj + s)
    
    # Vacuole volume calculation
    # MATLAB lines 332-338: k=2:10, n counter starts at 17 → uses y(17:25) = n1..n9
    # phi[0] = phi0; phi[k] = (4π r_mean_k³/3) * n[k] * delta_r for k=1..9
    r_means = VACUOLE_INITIAL_RADIUS + jnp.arange(9) * delta_r
    phi_new = sphere_volume(r_means) * n[1:] * delta_r
    phi = jnp.concatenate([phi0[None], phi_new])
    v_2 = jnp.sum(phi)
    
    # Non-growing region density
    rho_a1 = a1 / (a1 / rho_a0 + v_2 + 1e-10)
    v_a1 = a1 / (2.0 * rho_a1) - v_2
    v_a1 = jnp.maximum(v_a1, 0.0)
    
    # Penicillin production rate
    r_p = mu_p * rho_a0 * v_a1 * P_inhib * DO_2_inhib_P * PAA_inhib_P - mu_h_used * P
    
    # Maintenance
    r_m1 = m_s * rho_a0 * v_a1 * s / (K_v + s)
    
    # Autolysis
    r_d4 = mu_a * a3
    
    # =========================================================================
    # Vacuole dynamics (lines 354-389)
    # =========================================================================
    
    # n0 derivative
    dn0_dt = (mu_v * v_a1 / (K_v + s)) * (6.0 / jnp.pi) * (r_0 + delta_0)**(-3) - k_v * n[0]
    
    # n derivatives (finite difference, vectorized)
    # Central differences for n[1..8]; n[9] uses nm as upper boundary (MATLAB line 377)
    n_fwd = jnp.concatenate([n[1:], n[-1:]])   # n[j+1]; placeholder at [9] overridden below
    n_bwd = jnp.concatenate([n[:1], n[:-1]])   # n[j-1]; first element repeated
    dn_central = (
        -k_v * (n_fwd - n_bwd) / (2.0 * delta_r)
        + D * (n_fwd - 2.0 * n + n_bwd) / delta_r**2
    )
    dn_dt = dn_central.at[0].set(dn0_dt)

    # n[9] boundary: MATLAB y(n+1)=y(26)=nm is the upper neighbour (line 377)
    r_k = r_0 + 8 * delta_r
    r_m = r_0 + 10 * delta_r
    dn9_val = (
        -k_v * (nm - n[8]) / (2.0 * delta_r) +
        D * (nm - 2.0 * n[9] + n[8]) / delta_r**2
    )
    dn_dt = dn_dt.at[9].set(dn9_val)

    # nm derivative: MATLAB line 378 sets n_k = dn9_dt (derivative, not state)
    # then line 386 uses it; state value n[9] is restored on line 387 for biomass eqs
    dnm_dt = k_v * dn9_val / (r_m - r_k) - mu_a * nm

    # n_k state value for biomass equations (MATLAB line 387: n_k = y(25))
    n_k = n[9]
    
    # phi0 derivative
    dphi0_dt = (mu_v * v_a1 / (K_v + s)) - k_v * n[0] * jnp.pi * (r_0 + delta_0)**3 / 6.0
    
    # =========================================================================
    # Volume and weight (lines 391-401)
    # =========================================================================
    
    # Evaporation rate
    F_evp = V * alpha_evp * (jnp.exp(EVAP_RATE_EXP * (T - T0) / (Tv - T0)) - 1.0)
    
    # Feed density
    pho_feed = c_s / 1000.0 * pho_g + (1.0 - c_s / 1000.0) * pho_w
    
    # Dilution term
    dilution = Fs + Fb + Fa + Fw - F_evp + Fpaa
    
    # Volume change
    dV_dt = Fs + Fb + Fa + Fw + F_discharge / (pho_b / 1000.0) - F_evp + Fpaa
    
    # Weight change
    dWt_dt = (
        Fs * pho_feed / 1000.0 +
        pho_oil / 1000.0 * Foil +
        Fb + Fa + Fw + F_discharge -
        F_evp +
        Fpaa * pho_paa / 1000.0
    )
    
    # =========================================================================
    # Biomass derivatives (lines 403-416)
    # =========================================================================
    
    da0_dt = r_b0 - r_d1 - a0 * dilution / V
    da1_dt = r_e1 - r_b0 + r_d1 - (jnp.pi * (r_k + r_m)**3 / 6.0) * rho_d * k_v * n_k - a1 * dilution / V
    da3_dt = (jnp.pi * (r_k + r_m)**3 / 6.0) * rho_d * k_v * n_k - r_d4 - a3 * dilution / V
    da4_dt = r_d4 - a4 * dilution / V
    
    # Penicillin
    dP_dt = r_p - P * dilution / V
    
    # Total biomass rate
    X_1 = da0_dt + da1_dt + da3_dt + da4_dt
    X_t = a0 + a1 + a3 + a4
    
    # =========================================================================
    # Heat generation (lines 421-429)
    # =========================================================================
    
    Qrxn_X = X_1 * Y_QX * V * Y_O2_X / 1000.0
    Qrxn_P = dP_dt * Y_QX * V * Y_O2_P / 1000.0
    Qrxn_t = jnp.maximum(Qrxn_X + Qrxn_P, 0.0)
    
    # Power calculation (lines 432-437)
    N_rot = RPM / 60.0
    D_imp = 2.0 * r_imp
    unaerated_power = n_imp * Po * pho_b * N_rot**3 * D_imp**5
    P_g = POWER_LAW_COEFF * ((unaerated_power**2 * N_rot * D_imp**3) / (Fg**AERATION_FLOW_EXP + 1e-10))**POWER_LAW_EXP
    P_n = P_g / (unaerated_power + 1e-10)
    variable_power = n_imp * Po * pho_b * N_rot**3 * D_imp**5 * P_n / 1000.0
    
    # =========================================================================
    # Substrate (line 448)
    # =========================================================================
    
    dS_dt = (
        -r_se1 - r_sb0 - r_m0 - r_m1 -
        Y_sP * mu_p * rho_a0 * v_a1 * P_inhib * DO_2_inhib_P * PAA_inhib_P +
        Fs * c_s / V +
        Foil * c_oil / V -
        s * dilution / V
    )
    
    # =========================================================================
    # Dissolved oxygen (lines 450-463)
    # =========================================================================
    
    V_s = Fg / (jnp.pi * r**2)  # Superficial gas velocity [m/s]
    V_m = V / 1000.0  # Volume [m³]
    
    # Aeration power
    P_air = (
        V_s * R * T * V_m / (MOLAR_VOLUME_STP * h_b) *
        jnp.log(1.0 + pho_b * GRAVITY * h_b / (pressure_top * 1e5))
    )
    P_t1 = variable_power + P_air
    
    # Ensure minimum viscosity before kLa calculation (MATLAB line 456: viscosity <= 4 -> 1)
    viscosity = clamp_viscosity(viscosity)
    vis_scaled = viscosity / VISCOSITY_SCALING
    oil_f = Foil / V
    
    # kLa calculation
    kla = alpha_kla * (
        V_s**a * (P_t1 / V_m)**b * vis_scaled**c
    ) * (1.0 - oil_f**d)

    
    # Oxygen dynamics (MATLAB lines 461-463)
    OUR = (-X_1) * Y_O2_X - m_O2_X * X_t - dP_dt * Y_O2_P
    OTR = kla * (DOstar_tp - DO2)
    dDO2_dt = OUR + OTR - DO2 * dilution / V
    # =========================================================================
    # O2 off-gas (lines 465-469)
    # =========================================================================
    
    Vg = epsilon * V_m
    Qfg_in = MIN_PER_HR * Fg * 1000.0 * O2_MW / MOLAR_VOLUME_STP
    # Clamp denominator: N2 fraction can't realistically drop below ~1% (guards NaN)
    offgas_denom = jnp.maximum(1.0 - O2 - CO2outgas / 100.0, OFFGAS_MIN_FRACTION)
    Qfg_out = MIN_PER_HR * Fg * (N2_in / offgas_denom) * 1000.0 * O2_MW / MOLAR_VOLUME_STP

    dO2_dt = (Qfg_in * O_2_in - Qfg_out * O2 - O2_UNIT_CONV * OTR * V_m * MIN_PER_HR) / (Vg * AIR_MW * 1000.0 / MOLAR_VOLUME_STP)
    
    # =========================================================================
    # pH dynamics (lines 477-504)
    # =========================================================================
    
    pH_dis = Fs + Foil + Fb + Fa + F_discharge + Fw
    # pH_H clamped at top; use utility (avoids log10(0))
    pH_val = pH_H_to_pH(pH_H)

    # Determine if acidic or basic
    is_acidic = pH_val < 7.0

    # Acid/base flow effects
    cb = jnp.where(is_acidic, -abc, abc)
    ca = jnp.where(is_acidic, abc, -abc)

    # MATLAB line 490: when basic, transform y(7) to [OH-]-[H+] before B calc
    # y(7) = (Kw/y(7) - y(7)); pH_H already clamped so division is safe
    pH_H_basic = KW_WATER / pH_H - pH_H
    pH_H_used = jnp.where(is_acidic, pH_H, pH_H_basic)

    # H+ balance (MATLAB line 494: uses transformed y(7) in basic case)
    B = (pH_H_used * V + ca * Fa * h_ode + cb * Fb * h_ode) / (V + Fb * h_ode + Fa * h_ode)
    B = -B

    # pH derivative; sqrt guard prevents NaN when B² + 4Kw dips below zero numerically
    # Acidic (MATLAB line 502): uses pH_H for equilibrium relaxation
    # Basic  (MATLAB line 498): uses transformed pH_H_basic for equilibrium relaxation
    _sqrt_arg = jnp.maximum(B**2 + 4.0 * KW_WATER, PH_UNDERFLOW_MIN)
    dpH_H_dt = jnp.where(
        is_acidic,
        gamma1 * (r_b0 + r_e1 + r_d4 + r_d1 + m_ph * X_t) +
        gamma1 * r_p + gamma2 * pH_dis +
        ((-B + jnp.sqrt(_sqrt_arg)) / 2.0 - pH_H),
        -gamma1 * (r_b0 + r_e1 + r_d4 + r_d1 + m_ph * X_t) -
        gamma1 * r_p - gamma2 * pH_dis +
        ((-B - jnp.sqrt(_sqrt_arg)) / 2.0 - pH_H_basic)
    )
    
    # =========================================================================
    # Temperature (lines 506-515)
    # =========================================================================
    
    Ws = P_t1
    Qcon = U_jacket * A_c * (T - Tair)
    
    dQ_dt_full = (
        Fs * pho_feed * C_ps * (Tf - T) / 1000.0 +
        Fw * pho_w * C_pw * (Tw - T) / 1000.0 -
        F_evp * pho_b * C_pw / 1000.0 -
        delta_H_evap * F_evp * pho_w / 1000.0 +
        Qrxn_t + Ws -
        alpha_1 / 1000.0 * Fc**(beta_T + 1.0) *
        (T - Tcin) / (Fc / 1000.0 + alpha_1 * (Fc / 1000.0)**beta_T / 2.0 * pho_b * C_ps + 1e-10) -
        alpha_1 / 1000.0 * Fh**(beta_T + 1.0) *
        (T - Th) / (Fh / 1000.0 + alpha_1 * (Fh / 1000.0)**beta_T / 2.0 * pho_b * C_ps + 1e-10) -
        Qcon
    )
    
    dT_dt = dQ_dt_full / ((V / 1000.0) * C_pw * pho_b)
    
    # =========================================================================
    # Viscosity (line 521)
    # =========================================================================
    
    dvisc_dt = (
        3.0 * jnp.maximum(a0, 1e-10)**(1.0/3.0) *
        (1.0 / (1.0 + jnp.exp(-k1 * (t - t1)))) *
        (1.0 / (1.0 + jnp.exp(-k2 * (t - t2))))
        - k_3 * Fw
    )
    
    # =========================================================================
    # Culture age (line 524)
    # =========================================================================
    
    dculture_age_dt = X_t
    
    # =========================================================================
    # CO2 dynamics (lines 549-560)
    # =========================================================================
    
    total_X_CO2 = a0 + a1
    CER = total_X_CO2 * q_co2 * V
    
    dCO2outgas_dt = (
        (MIN_PER_HR * Fg * CO2_MW * 1000.0 / MOLAR_VOLUME_STP) * C_CO2_in +
        CER -
        (MIN_PER_HR * Fg * CO2_MW * 1000.0 / MOLAR_VOLUME_STP) * CO2outgas
    ) / (Vg * AIR_MW * 1000.0 / MOLAR_VOLUME_STP)
    
    # Dissolved CO2
    Henrys_c_co2 = jnp.exp(HENRYS_CO2_A - HENRYS_CO2_B / jnp.maximum(T - HENRYS_CO2_C, 1.0)) / (CO2_MW * 100.0)
    C_star_CO2 = total_pressure * CO2outgas / Henrys_c_co2
    dCO2_d_dt = kla * delta_c_0 * (C_star_CO2 - CO2_d) - CO2_d * dilution / V
    
    # =========================================================================
    # PAA (line 564)
    # =========================================================================
    
    dPAA_dt = (
        Fpaa * PAA_c / V -
        Y_PAA_P * dP_dt -
        Y_PAA_X * X_1 -
        m_PAA * P -
        PAA * dilution / V
    )
    
    # =========================================================================
    # Nitrogen (line 566-568)
    # =========================================================================
    
    X_C_nitrogen = (-r_b0 - r_e1 - r_d1 - r_d4) * Y_NX
    P_C_nitrogen = -dP_dt * Y_NP
    
    dNH3_dt = (
        NH3_shots * N_conc_shot / V +
        X_C_nitrogen + P_C_nitrogen -
        m_N * X_t +
        N_conc_paa * Fpaa / V +
        N_conc_oil * Foil / V -
        NH3 * dilution / V
    )
    
    # =========================================================================
    # Return derivatives as SimulationState
    # =========================================================================
    
    return SimulationState(
        S=dS_dt,
        DO2=dDO2_dt,
        O2=dO2_dt,
        P=dP_dt,
        V=dV_dt,
        Wt=dWt_dt,
        pH_H=dpH_H_dt,
        T=dT_dt,
        Q=dQ_dt_full,
        viscosity=dvisc_dt,
        culture_age=dculture_age_dt,
        a0=da0_dt,
        a1=da1_dt,
        a3=da3_dt,
        a4=da4_dt,
        n=dn_dt,
        nm=dnm_dt,
        phi0=dphi0_dt,
        CO2outgas=dCO2outgas_dt,
        CO2_d=dCO2_d_dt,
        PAA=dPAA_dt,
        NH3=dNH3_dt,
        mu_P_calc=jnp.array(mu_p),
        mu_X_calc=jnp.array(mu_e),
    )


def ode_func(
    t: float,
    y: Float[Array, "33"],
    params: ModelParameters,
    inputs: ControlInputs,
    inhib_flag: int,
    dist_flag: int,
    viscosity_flag: int,
    disturbances: tuple,
) -> Float[Array, "33"]:
    """ODE function in array form for numerical solvers.
    
    Args:
        t: Time
        y: State vector (33 elements)
        params: Model parameters
        inputs: Control inputs
        inhib_flag: Inhibition mode
        dist_flag: Disturbance flag
        viscosity_flag: Viscosity source
        disturbances: Tuple of disturbance values
        
    Returns:
        Derivative vector (33 elements)
    """
    state = SimulationState.from_array(y)
    
    dy = compute_derivatives(
        t=t,
        state=state,
        params=params,
        inputs=inputs,
        inhib_flag=inhib_flag,
        dist_flag=dist_flag,
        viscosity_flag=viscosity_flag,
        distMuP=disturbances[0],
        distMuX=disturbances[1],
        distcs=disturbances[2],
        distcoil=disturbances[3],
        distabc=disturbances[4],
        distPAA=disturbances[5],
        distTcin=disturbances[6],
        distO_2in=disturbances[7],
    )
    
    return dy.to_array()
