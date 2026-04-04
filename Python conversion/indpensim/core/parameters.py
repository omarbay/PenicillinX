"""Model parameters for IndPenSim simulation.

This module defines all 105 model parameters used in the ODE system,
directly mapping from MATLAB Parameter_list.m.

Parameters are organized into categories:
- Penicillin model parameters (par 1-22)
- Process parameters (par 23-105)

Each parameter includes its MATLAB par() index, units, and default value.
"""

from __future__ import annotations

from typing import Tuple
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx


class ModelParameters(eqx.Module):
    """Complete set of 105 model parameters.
    
    Direct mapping from MATLAB Parameter_list.m.
    All parameters are stored as floats for JAX compatibility.
    
    Parameter indices in comments refer to MATLAB par(N).
    """
    
    # =========================================================================
    # Penicillin Model Parameters (par 1-22)
    # =========================================================================
    
    # Specific growth rates
    mu_p: float = 0.041           # par(1)  Max specific growth rate penicillin [h⁻¹]
    mux_max: float = 0.41         # par(2)  Max specific growth rate biomass [h⁻¹]
    ratio_mu_e_mu_b: float = 0.4  # par(3)  Extension/branching rate ratio [-]
    
    # Penicillin inhibition curve
    P_std_dev: float = 0.0015     # par(4)  Penicillin std dev [g/L]
    mean_P: float = 0.002         # par(5)  Mean penicillin [g/L]
    
    # Morphological rates
    mu_v: float = 1.71e-4         # par(6)  Vacuole formation rate [g/(g·h)]
    mu_a: float = 3.5e-3          # par(7)  Autolysis rate [h⁻¹]
    mu_diff: float = 5.36e-3      # par(8)  Differentiation rate [h⁻¹]
    beta_1: float = 0.006         # par(9)  Age-dependent beta factor [-]
    
    # Saturation constants
    K_b: float = 0.05             # par(10) Branching saturation [g/L]
    K_diff: float = 0.75          # par(11) Differentiation constant [g/L]
    K_diff_L: float = 0.09        # par(12) Differentiation lower limit [g/L]
    K_e: float = 0.009            # par(13) Extension saturation [g/L]
    K_v: float = 0.05             # par(14) Vacuole saturation [g/L]
    
    # Vacuole parameters
    delta_r: float = 0.75e-4      # par(15) Vacuole radius step [cm]
    k_v: float = 3.22e-5          # par(16) Vacuole growth rate [cm/h]
    D: float = 2.66e-11           # par(17) Diffusion coefficient [cm²/h]
    rho_a0: float = 0.35          # par(18) A0 density [g/cm³]
    rho_d: float = 0.18           # par(19) Degenerated density [g/cm³]
    mu_h: float = 0.003           # par(20) Hydrolysis rate [h⁻¹]
    r_0: float = 1.5e-4           # par(21) Initial vacuole radius [cm]
    delta_0: float = 1e-4         # par(22) Delta radius [cm]
    
    # =========================================================================
    # Process Parameters (par 23-105)
    # =========================================================================
    
    # Yield coefficients
    Y_sX: float = 1.85            # par(23) Yield substrate→biomass [g/g]
    Y_sP: float = 0.9             # par(24) Yield substrate→penicillin [g/g]
    m_s: float = 0.029            # par(25) Substrate maintenance [g/(g·h)]
    
    # Feed concentrations
    c_oil: float = 1000.0         # par(26) Oil concentration [g/L]
    c_s: float = 600.0            # par(27) Substrate concentration [g/L]
    
    # Oxygen parameters
    Y_O2_X: float = 650.0         # par(28) O2 yield for biomass [mg/g]
    Y_O2_P: float = 160.0         # par(29) O2 yield for penicillin [mg/g]
    m_O2_X: float = 17.5          # par(30) O2 maintenance [mg/(g·h)]
    
    # kLa correlation
    alpha_kla: float = 85.0       # par(31) kLa coefficient [-]
    a: float = 0.38               # par(32) kLa exponent a [-]
    b: float = 0.34               # par(33) kLa exponent b [-]
    c: float = -0.38              # par(34) kLa exponent c [-]
    d: float = 0.25               # par(35) kLa exponent d [-]
    
    # Physical constants
    Henrys_c: float = 0.0251      # par(36) Henry's constant [bar·L/mg]
    n_imp: int = 3                # par(37) Number of impellers [-]
    r: float = 2.1                # par(38) Vessel radius [m]
    r_imp: float = 0.85           # par(39) Impeller radius [m]
    Po: float = 5.0               # par(40) Power number [-]
    epsilon: float = 0.1          # par(41) Gas holdup fraction [-]
    # par(42) g = 9.81 m/s² — covered by GRAVITY in constants.py; not batch-variable
    R: float = 8.314              # par(43) Gas constant [J/(mol·K)]
    
    # DO2 inhibition thresholds
    X_crit_DO2: float = 0.1       # par(44) DO2 critical for biomass [%]
    P_crit_DO2: float = 0.3       # par(45) DO2 critical for penicillin [%]
    A_inhib: float = 1.0          # par(46) Inhibition coefficient [-]
    
    # Temperature parameters
    Tf: float = 288.0             # par(47) Feed temperature [K]
    Tw: float = 288.0             # par(48) Water temperature [K]
    Tcin: float = 285.0           # par(49) Cooling water inlet [K]
    Th: float = 333.0             # par(50) Heating water temperature [K]
    Tair: float = 290.0           # par(51) Air temperature [K]
    
    # Heat transfer
    C_ps: float = 5.9             # par(52) Feed heat capacity [kJ/(kg·K)]
    C_pw: float = 4.18            # par(53) Water heat capacity [kJ/(kg·K)]
    delta_H_evap: float = 2430.7  # par(54) Evaporation enthalpy [kJ/kg]
    U_jacket: float = 36.0        # par(55) Jacket heat transfer [kW/(m²·K)]
    A_c: float = 105.0            # par(56) Cooling area [m²]
    
    # Arrhenius parameters
    Eg: float = 1.488e4           # par(57) Growth activation energy [J/mol]
    Ed: float = 1.7325e5          # par(58) Death activation energy [J/mol]
    k_g: float = 450.0            # par(59) Growth pre-exponential [-]
    k_d: float = 0.25e30          # par(60) Death pre-exponential [-]
    
    # Heat generation
    Y_QX: float = 25.0            # par(61) Heat yield [kJ/g]
    
    # pH parameters
    abc: float = 0.033            # par(62) Acid/base concentration [mol/L]
    gamma1: float = 0.0325e-5     # par(63) pH coefficient 1 [mol H+/g]
    gamma2: float = 2.5e-11       # par(64) pH coefficient 2 [mol H+/g]
    m_ph: float = 0.0025          # par(65) pH maintenance [mol H+/(g·h)]
    K1: float = 1e-5              # par(66) pH equilibrium constant 1 [mol/L]
    K2: float = 2.5e-8            # par(67) pH equilibrium constant 2 [mol/L]
    
    # Nitrogen parameters
    N_conc_oil: float = 20000.0   # par(68) Nitrogen in oil [mg/L]
    N_conc_paa: float = 150000.0  # par(69) Nitrogen in PAA [mg/L]
    N_conc_shot: float = 400000.0 # par(70) Nitrogen in shots [mg/kg]
    Y_NX: float = 10.0            # par(71) Nitrogen yield biomass [mg/g]
    Y_NP: float = 80.0            # par(72) Nitrogen yield penicillin [mg/g]
    m_N: float = 0.03             # par(73) Nitrogen maintenance [g/(L·h)]
    X_crit_N: float = 150.0       # par(74) Nitrogen critical [mg/L]
    
    # PAA parameters
    PAA_c: float = 530000.0       # par(75) PAA feed concentration [mg/L]
    Y_PAA_P: float = 187.5        # par(76) PAA yield penicillin [mg/g]
    Y_PAA_X: float = 45.0         # par(77) PAA yield biomass [mg/g] (37.5*1.2)
    m_PAA: float = 1.05           # par(78) PAA maintenance [g/(g·h)]
    X_crit_PAA: float = 2400.0    # par(79) PAA critical biomass [mg/L]
    P_crit_PAA: float = 200.0     # par(80) PAA critical penicillin [mg/L]
    
    # Hydrolysis coefficients
    B_1: float = -64.29           # par(81) Hydrolysis B1 (-0.6429*10²)
    B_2: float = -1.825           # par(82) Hydrolysis B2 (-0.1825*10¹)
    B_3: float = 0.3649           # par(83) Hydrolysis B3
    B_4: float = 0.128            # par(84) Hydrolysis B4
    B_5: float = -4.9496e-4       # par(85) Hydrolysis B5
    
    # CO2 parameters
    delta_c_0: float = 0.89       # par(86) CO2 mass transfer factor [-]
    
    # Viscosity parameters
    k_3: float = 0.005            # par(87) Viscosity k3 [-]
    k1: float = 0.001             # par(88) Viscosity k1 [-]
    k2: float = 0.0001            # par(89) Viscosity k2 [-]
    t1: float = 1.0               # par(90) Viscosity t1 [h]
    t2: float = 250.0             # par(91) Viscosity t2 [h]
    
    # CO2 production
    q_co2: float = 0.1353         # par(92) CO2 production rate [mg/(g·h)] (0.123*1.1)
    X_crit_CO2: float = 7570.0    # par(93) CO2 critical [mg/L]
    
    # Evaporation and temperature
    alpha_evp: float = 5.24e-4    # par(94) Evaporation rate [L/h]
    beta_T: float = 2.88          # par(95) Temperature exponent [-]
    
    # Densities
    pho_g: float = 1540.0         # par(96) Glucose solution density [kg/m³]
    pho_oil: float = 900.0        # par(97) Oil density [kg/m³]
    pho_w: float = 1000.0         # par(98) Water density [kg/m³]
    pho_paa: float = 1000.0       # par(99) PAA density [kg/m³]
    
    # Inlet gas composition
    O_2_in: float = 0.21          # par(100) Inlet oxygen fraction [%]
    N2_in: float = 0.79           # par(101) Inlet nitrogen fraction [%]
    C_CO2_in: float = 0.033       # par(102) Inlet CO2 fraction [%]
    
    # Reference temperatures
    Tv: float = 373.0             # par(103) Vaporization temperature [K]
    T0: float = 273.0             # par(104) Reference temperature [K]
    
    # Heat transfer coefficient
    alpha_1: float = 2451.8       # par(105) Heat transfer coefficient [kJ/m³]

    @classmethod
    def validate(cls, params: "ModelParameters") -> None:
        """Validate model parameters against basic physical bounds."""
        _validate_parameter_bounds(params)
    
    def to_array(self) -> jnp.ndarray:
        """Convert parameters to a flat array of length 104.

        MATLAB's par vector ran from par(1) to par(105), but par(42)
        (``g``, gravitational acceleration) has been removed as a constant
        rather than a tuneable parameter, reducing the length by one.
        The returned array therefore has 104 elements, not 105.
        """
        return jnp.array([
            self.mu_p, self.mux_max, self.ratio_mu_e_mu_b, self.P_std_dev,
            self.mean_P, self.mu_v, self.mu_a, self.mu_diff, self.beta_1,
            self.K_b, self.K_diff, self.K_diff_L, self.K_e, self.K_v,
            self.delta_r, self.k_v, self.D, self.rho_a0, self.rho_d,
            self.mu_h, self.r_0, self.delta_0,
            # Process parameters
            self.Y_sX, self.Y_sP, self.m_s, self.c_oil, self.c_s,
            self.Y_O2_X, self.Y_O2_P, self.m_O2_X, self.alpha_kla,
            self.a, self.b, self.c, self.d, self.Henrys_c,
            float(self.n_imp), self.r, self.r_imp, self.Po, self.epsilon,
            self.R, self.X_crit_DO2, self.P_crit_DO2, self.A_inhib,
            self.Tf, self.Tw, self.Tcin, self.Th, self.Tair,
            self.C_ps, self.C_pw, self.delta_H_evap, self.U_jacket, self.A_c,
            self.Eg, self.Ed, self.k_g, self.k_d, self.Y_QX,
            self.abc, self.gamma1, self.gamma2, self.m_ph, self.K1, self.K2,
            self.N_conc_oil, self.N_conc_paa, self.N_conc_shot,
            self.Y_NX, self.Y_NP, self.m_N, self.X_crit_N,
            self.PAA_c, self.Y_PAA_P, self.Y_PAA_X, self.m_PAA,
            self.X_crit_PAA, self.P_crit_PAA,
            self.B_1, self.B_2, self.B_3, self.B_4, self.B_5,
            self.delta_c_0, self.k_3, self.k1, self.k2, self.t1, self.t2,
            self.q_co2, self.X_crit_CO2, self.alpha_evp, self.beta_T,
            self.pho_g, self.pho_oil, self.pho_w, self.pho_paa,
            self.O_2_in, self.N2_in, self.C_CO2_in, self.Tv, self.T0,
            self.alpha_1,
        ])


def validate_parameters(params: ModelParameters) -> None:
    """Validate model parameters against physical bounds.

    Checks that the most critical parameters are positive (where required).
    Raises ``ValueError`` on the first violated constraint.

    Args:
        params: Parameters to validate.

    Raises:
        ValueError: If any parameter violates its physical constraint.
    """
    ModelParameters.validate(params)


def _validate_parameter_bounds(params: ModelParameters) -> None:
    """Shared implementation for parameter validation entry points."""
    # Specific growth rates must be positive
    if params.mu_p <= 0:
        raise ValueError(f"mu_p (penicillin growth rate) must be > 0, got {params.mu_p}")
    if params.mux_max <= 0:
        raise ValueError(f"mux_max (biomass growth rate) must be > 0, got {params.mux_max}")

    # Densities must be positive
    if params.rho_a0 <= 0:
        raise ValueError(f"rho_a0 (A0 density) must be > 0, got {params.rho_a0}")
    if params.rho_d <= 0:
        raise ValueError(f"rho_d (degenerate density) must be > 0, got {params.rho_d}")

    # Temperatures in reference range [250, 400] K
    for attr in ("Tcin", "Tf", "Tw", "Th", "Tair", "T0", "Tv"):
        val = float(getattr(params, attr))
        if not (250.0 <= val <= 400.0):
            raise ValueError(
                f"Temperature parameter '{attr}' = {val} K is outside "
                f"physical range [250, 400] K"
            )

    # Impeller count must be positive integer
    if params.n_imp <= 0:
        raise ValueError(f"n_imp (impeller count) must be > 0, got {params.n_imp}")

    # Saturation constants must be positive
    for attr in ("K_b", "K_diff", "K_e", "K_v", "K_diff_L"):
        val = float(getattr(params, attr))
        if val <= 0:
            raise ValueError(f"Saturation constant '{attr}' must be > 0, got {val}")

    # Yield coefficients must be positive
    for attr in ("Y_sX", "Y_sP", "Y_O2_X", "Y_O2_P", "Y_NX", "Y_NP", "Y_PAA_P", "Y_PAA_X", "Y_QX"):
        val = float(getattr(params, attr))
        if val <= 0:
            raise ValueError(f"Yield coefficient '{attr}' must be > 0, got {val}")

    # Maintenance rates must be non-negative
    for attr in ("m_s", "m_O2_X", "m_N", "m_PAA", "m_ph"):
        val = float(getattr(params, attr))
        if val < 0:
            raise ValueError(f"Maintenance rate '{attr}' must be >= 0, got {val}")

    # Positive-rate morphological parameters
    for attr in ("mu_v", "mu_a", "mu_diff", "ratio_mu_e_mu_b", "alpha_kla"):
        val = float(getattr(params, attr))
        if val <= 0:
            raise ValueError(f"Rate parameter '{attr}' must be > 0, got {val}")

    # Gas holdup fraction must be in (0, 1)
    if not (0.0 < params.epsilon < 1.0):
        raise ValueError(f"epsilon (gas holdup) must be in (0, 1), got {params.epsilon}")

    # Physical geometry must be positive
    for attr in ("r", "r_imp", "alpha_kla", "Henrys_c"):
        val = float(getattr(params, attr))
        if val <= 0:
            raise ValueError(f"Physical parameter '{attr}' must be > 0, got {val}")


def create_default_parameters() -> ModelParameters:
    """Create parameters with default values from MATLAB.

    Returns:
        ModelParameters with default values.
    """
    return ModelParameters()


def create_parameters_with_variation(
    key: jr.PRNGKey,
    x0_mux: float = 0.41,
    x0_mup: float = 0.041,
) -> Tuple[ModelParameters, float, float, float]:
    """Create parameters with random variation.
    
    Matches MATLAB indpensim_run.m lines 82-136 for batch-to-batch variation.
    
    Args:
        key: JAX random key
        x0_mux: Base max biomass growth rate [h⁻¹]
        x0_mup: Base max penicillin growth rate [h⁻¹]
        
    Returns:
        Tuple of (parameters, alpha_kla, N_conc_paa, PAA_c)
    """
    keys = jr.split(key, 4)
    
    # Vary key parameters
    alpha_kla = 85.0 + 10.0 * jr.normal(keys[0])
    PAA_c = 530000.0 + 20000.0 * jr.normal(keys[1])
    N_conc_paa = 2 * 75000.0 + 2000.0 * jr.normal(keys[2])
    
    params = ModelParameters(
        mu_p=x0_mup,
        mux_max=x0_mux,
        alpha_kla=float(alpha_kla),
        PAA_c=float(PAA_c),
        N_conc_paa=float(N_conc_paa),
    )
    
    return params, float(alpha_kla), float(N_conc_paa), float(PAA_c)


def create_randomized_initial_conditions(
    key: jr.PRNGKey,
) -> "InitialConditions":
    """Create initial conditions with random variation.
    
    Matches MATLAB indpensim_run.m lines 77-128.
    
    Args:
        key: JAX random key
        
    Returns:
        InitialConditions with randomized values.
    """
    from indpensim.core.types import InitialConditions
    
    keys = jr.split(key, 15)
    
    intial_conds = 0.5 + 0.05 * jr.normal(keys[0])
    
    return InitialConditions(
        S=float(1.0 + 0.1 * jr.normal(keys[1])),
        DO2=float(15.0 + 0.5 * jr.normal(keys[2])),
        O2=float(0.20 + 0.05 * jr.normal(keys[3])),
        X=float(intial_conds + 0.1 * jr.normal(keys[4])),
        P=0.0,
        V=float(58000.0 + 500.0 * jr.normal(keys[5])),
        Wt=float(62000.0 + 500.0 * jr.normal(keys[6])),
        pH=float(6.5 + 0.1 * jr.normal(keys[7])),
        T=float(297.0 + 0.5 * jr.normal(keys[8])),
        CO2outgas=float(0.038 + 0.001 * jr.normal(keys[9])),
        a0=float(intial_conds * (1.0 / 3.0)),
        a1=float(intial_conds * (2.0 / 3.0)),
        a3=0.0,
        a4=0.0,
        Culture_age=0.0,
        PAA=float(1400.0 + 50.0 * jr.normal(keys[10])),
        NH3=float(1700.0 + 50.0 * jr.normal(keys[11])),
        mux=float(0.41 + 0.025 * jr.normal(keys[12])),
        mup=float(0.041 + 0.0025 * jr.normal(keys[13])),
    )
