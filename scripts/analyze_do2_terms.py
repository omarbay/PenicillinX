#!/usr/bin/env python3
"""
Analyze DO2 equation terms (OUR, OTR, kLa, etc.) at a specific time point.

Usage:
    python analyze_do2_terms.py --time 50.0
    python analyze_do2_terms.py --index 250 --verbose
"""

import argparse
import jax.numpy as jnp
import numpy as np
import scipy.io
from penicillin_gym.sim.core.parameters import ModelParameters


def load_oracle_data(oracle_path='tests/oracle_data.mat'):
    """Load oracle data and parameters."""
    oracle = scipy.io.loadmat(oracle_path)
    X_mat = oracle['X']
    par_mat = oracle['par'].flatten()
    
    # Load parameters
    param_fields = list(ModelParameters.__dataclass_fields__.keys())
    param_dict = {}
    for i, field in enumerate(param_fields):
        param_dict[field] = float(par_mat[i])
    params = ModelParameters(**param_dict)
    
    return X_mat, params


def get_y(X_mat, field_name):
    """Extract field data from oracle."""
    return X_mat[field_name][0,0]['y'][0,0].flatten()


def analyze_do2_terms(time=None, index=None, verbose=False, oracle_path='tests/oracle_data.mat'):
    """Analyze DO2 equation terms at specified time."""
    # Load data
    X_mat, params = load_oracle_data(oracle_path)
    
    # Determine index
    h = 0.2
    if time is not None:
        idx = int(time / h)
        t = time
    elif index is not None:
        idx = index
        t = idx * h
    else:
        raise ValueError("Must specify either --time or --index")
    
    # Extract state values
    S = float(get_y(X_mat, 'S')[idx])
    DO2 = float(get_y(X_mat, 'DO2')[idx])
    O2 = float(get_y(X_mat, 'O2')[idx])
    P = float(get_y(X_mat, 'P')[idx])
    V = float(get_y(X_mat, 'V')[idx])
    T = float(get_y(X_mat, 'T')[idx])
    viscosity = float(get_y(X_mat, 'Viscosity')[idx])
    a0 = float(get_y(X_mat, 'a0')[idx])
    a1 = float(get_y(X_mat, 'a1')[idx])
    a3 = float(get_y(X_mat, 'a3')[idx])
    a4 = float(get_y(X_mat, 'a4')[idx])
    
    # Extract control inputs
    Fg = float(get_y(X_mat, 'Fg')[idx])
    Fs = float(get_y(X_mat, 'Fs')[idx])
    Foil = float(get_y(X_mat, 'Foil')[idx])
    Fc = float(get_y(X_mat, 'Fc')[idx])
    Fh = float(get_y(X_mat, 'Fh')[idx])
    Fa = float(get_y(X_mat, 'Fa')[idx])
    Fb = float(get_y(X_mat, 'Fb')[idx])
    Fpaa = float(get_y(X_mat, 'Fpaa')[idx])
    Fw = float(get_y(X_mat, 'Fw')[idx])
    RPM = float(get_y(X_mat, 'RPM')[idx])
    
    # Estimate biomass derivatives from trajectory
    if idx > 0 and idx < len(get_y(X_mat, 'a0')) - 1:
        da0_dt = (get_y(X_mat, 'a0')[idx+1] - get_y(X_mat, 'a0')[idx]) / h
        da1_dt = (get_y(X_mat, 'a1')[idx+1] - get_y(X_mat, 'a1')[idx]) / h
        da3_dt = (get_y(X_mat, 'a3')[idx+1] - get_y(X_mat, 'a3')[idx]) / h
        da4_dt = (get_y(X_mat, 'a4')[idx+1] - get_y(X_mat, 'a4')[idx]) / h
        X_1_mat = da0_dt + da1_dt + da3_dt + da4_dt
        
        dP_dt_mat = (get_y(X_mat, 'P')[idx+1] - get_y(X_mat, 'P')[idx]) / h
    else:
        X_1_mat = 0.0
        dP_dt_mat = 0.0
    
    X_t = a0 + a1 + a3 + a4
    
    print("="*70)
    print(f"DO2 Equation Analysis at t={t:.1f}h (index {idx})")
    print("="*70)
    print()
    
    print("State values:")
    print(f"  S = {S:.6f} g/L")
    print(f"  DO2 = {DO2:.6f} mg/L")
    print(f"  V = {V:.2f} L")
    print(f"  T = {T:.3f} K")
    print(f"  X_t = {X_t:.6f} g/L (a0={a0:.3f}, a1={a1:.3f}, a3={a3:.3f}, a4={a4:.3f})")
    print()
    
    print("Control inputs:")
    print(f"  Fg = {Fg:.2f} m³/min")
    print(f"  Fs = {Fs:.2f} L/h")
    print(f"  Foil = {Foil:.2f} L/h")
    print(f"  Fc = {Fc:.4f} L/h")
    print(f"  Fh = {Fh:.4f} L/h")
    print(f"  RPM = {RPM:.1f}")
    print()
    
    # Compute dilution
    pho_w = params.pho_w
    T0 = params.T0
    Tv = params.Tv
    alpha_evp = params.alpha_evp
    
    F_evp = V * alpha_evp * (np.exp(2.5 * (T - T0) / (Tv - T0)) - 1.0)
    dilution = Fs + Fb + Fa + Fw - F_evp + Fpaa
    
    print("Dilution:")
    print(f"  F_evp = {F_evp:.4f} L/h")
    print(f"  dilution = {dilution:.4f} L/h")
    print()
    
    # Compute kLa
    Fg_si = Fg / 60.0  # Convert to m³/s
    r = params.r
    V_s = Fg_si / (np.pi * r**2)
    
    pho_b = 1100 + P + a0 + a1 + a3 + a4
    h_b = (V / 1000.0) / (np.pi * r**2)
    h_b = h_b * (1.0 - params.epsilon)
    
    pressure = 0.6
    pressure_bottom = 1.0 + pressure + (pho_b * h_b * 9.81 * 1e-5)
    pressure_top = 1.0 + pressure
    
    R = params.R
    V_m = V / 1000.0
    
    P_air = (V_s * R * T * V_m / (22.4 * h_b)) * np.log(1.0 + pho_b * 9.81 * h_b / (pressure_top * 1e5))
    
    # Variable power
    N = RPM / 60.0
    D_imp = 2 * params.r_imp
    Po = params.Po
    n_imp = params.n_imp
    
    unaerated_power = n_imp * Po * pho_b * (N**3) * (D_imp**5)
    P_g = 0.706 * (((unaerated_power**2) * N * D_imp**3) / (Fg_si**0.56))**0.45
    P_n = P_g / unaerated_power
    variable_power = (n_imp * Po * pho_b * (N**3) * (D_imp**5) * P_n) / 1000.0
    
    P_t1 = variable_power + P_air
    
    # kLa
    viscosity = max(viscosity, 4.0)
    vis_scaled = viscosity / 100.0
    oil_f = Foil / V
    
    a = params.a
    b = params.b
    c = params.c
    d = params.d
    alpha_kla = params.alpha_kla
    
    kla = alpha_kla * (V_s**a * (P_t1 / V_m)**b * vis_scaled**c) * (1.0 - oil_f**d)
    
    print("kLa calculation:")
    print(f"  V_s = {V_s:.6f} m/s")
    print(f"  P_air = {P_air:.3f} kW")
    print(f"  variable_power = {variable_power:.3f} kW")
    print(f"  P_t1 = {P_t1:.3f} kW")
    print(f"  viscosity = {viscosity:.3f} cP")
    print(f"  kLa = {kla:.6f} 1/h")
    print()
    
    # DOstar
    log_mean_pressure = (pressure_bottom - pressure_top) / (np.log(pressure_bottom / pressure_top) + 1e-10)
    total_pressure = log_mean_pressure
    
    O_2_in = params.O_2_in
    Henrys_c = params.Henrys_c
    
    DOstar_tp = (total_pressure * O_2_in) / Henrys_c
    
    print("DOstar calculation:")
    print(f"  total_pressure = {total_pressure:.6f} bar")
    print(f"  O_2_in = {O_2_in:.6f}")
    print(f"  DOstar_tp = {DOstar_tp:.6f} mg/L")
    print()
    
    # OUR
    Y_O2_X = params.Y_O2_X
    Y_O2_P = params.Y_O2_P
    m_O2_X = params.m_O2_X
    
    OUR = -X_1_mat * Y_O2_X - m_O2_X * X_t - dP_dt_mat * Y_O2_P
    
    print("OUR calculation:")
    print(f"  X_1 = {X_1_mat:.6f} g/(L*h)")
    print(f"  dP_dt = {dP_dt_mat:.6f} g/(L*h)")
    print(f"  OUR = -X_1*Y_O2_X - m_O2_X*X_t - dP_dt*Y_O2_P")
    print(f"      = -{X_1_mat:.6f}*{Y_O2_X:.1f} - {m_O2_X:.1f}*{X_t:.3f} - {dP_dt_mat:.6f}*{Y_O2_P:.1f}")
    print(f"      = {OUR:.6f} mg/(L*h)")
    print()
    
    # OTR
    OTR = kla * (DOstar_tp - DO2)
    
    print("OTR calculation:")
    print(f"  OTR = kLa * (DOstar_tp - DO2)")
    print(f"      = {kla:.6f} * ({DOstar_tp:.6f} - {DO2:.6f})")
    print(f"      = {OTR:.6f} mg/(L*h)")
    print()
    
    # dDO2/dt
    dilution_term = DO2 * dilution / V
    dDO2_dt = OUR + OTR - dilution_term
    
    print("dDO2/dt calculation:")
    print(f"  dilution_term = DO2 * dilution / V")
    print(f"                = {DO2:.6f} * {dilution:.6f} / {V:.2f}")
    print(f"                = {dilution_term:.6f} mg/(L*h)")
    print()
    print(f"  dDO2/dt = OUR + OTR - dilution_term")
    print(f"          = {OUR:.6f} + {OTR:.6f} - {dilution_term:.6f}")
    print(f"          = {dDO2_dt:.6f} mg/(L*h)")
    print()
    
    # Compare with MATLAB
    if idx > 0 and idx < len(get_y(X_mat, 'DO2')) - 1:
        DO2_prev = float(get_y(X_mat, 'DO2')[idx-1])
        DO2_next = float(get_y(X_mat, 'DO2')[idx+1])
        dDO2_dt_matlab = (DO2_next - DO2_prev) / (2 * h)
        
        print("Comparison with MATLAB:")
        print(f"  Python dDO2/dt = {dDO2_dt:.6f} mg/(L*h)")
        print(f"  MATLAB dDO2/dt = {dDO2_dt_matlab:.6f} mg/(L*h) (central diff)")
        if abs(dDO2_dt_matlab) > 1e-6:
            print(f"  Ratio = {dDO2_dt / dDO2_dt_matlab:.2f}x")
        print()
    
    print("="*70)


def main():
    parser = argparse.ArgumentParser(
        description='Analyze DO2 equation terms at a specific time point'
    )
    parser.add_argument('--time', type=float, help='Time point in hours')
    parser.add_argument('--index', type=int, help='Time index')
    parser.add_argument('--verbose', action='store_true', help='Show detailed calculations')
    parser.add_argument('--oracle', type=str, default='tests/oracle_data.mat', help='Path to oracle data')
    
    args = parser.parse_args()
    
    analyze_do2_terms(
        time=args.time,
        index=args.index,
        verbose=args.verbose,
        oracle_path=args.oracle
    )


if __name__ == '__main__':
    main()
