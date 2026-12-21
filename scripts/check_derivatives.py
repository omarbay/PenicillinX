#!/usr/bin/env python3
"""
Check Python ODE derivatives against MATLAB oracle data at a specific time point.

Usage:
    python check_derivatives.py --time 50.0
    python check_derivatives.py --index 250
    python check_derivatives.py --time 50.0 --variables DO2,S,P,V,T
"""

import argparse
import jax.numpy as jnp
import scipy.io
from penicillin_gym.sim.core.ode import compute_derivatives
from penicillin_gym.sim.core.types import SimulationState, ControlInputs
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


def construct_state_at_index(X_mat, idx):
    """Construct SimulationState from oracle data at given index."""
    # Get pH as [H+]
    pH_value = float(get_y(X_mat, 'pH')[idx])
    pH_H_value = 10**(-pH_value)
    
    state = SimulationState(
        S=jnp.array(float(get_y(X_mat, 'S')[idx])),
        DO2=jnp.array(float(get_y(X_mat, 'DO2')[idx])),
        O2=jnp.array(float(get_y(X_mat, 'O2')[idx])),
        P=jnp.array(float(get_y(X_mat, 'P')[idx])),
        V=jnp.array(float(get_y(X_mat, 'V')[idx])),
        Wt=jnp.array(float(get_y(X_mat, 'Wt')[idx])),
        pH_H=jnp.array(pH_H_value),
        T=jnp.array(float(get_y(X_mat, 'T')[idx])),
        Q=jnp.array(float(get_y(X_mat, 'Q')[idx])),
        viscosity=jnp.array(float(get_y(X_mat, 'Viscosity')[idx])),
        culture_age=jnp.array(float(get_y(X_mat, 'Culture_age')[idx])),
        a0=jnp.array(float(get_y(X_mat, 'a0')[idx])),
        a1=jnp.array(float(get_y(X_mat, 'a1')[idx])),
        a3=jnp.array(float(get_y(X_mat, 'a3')[idx])),
        a4=jnp.array(float(get_y(X_mat, 'a4')[idx])),
        n0=jnp.array(float(get_y(X_mat, 'n0')[idx])),
        n1=jnp.array(float(get_y(X_mat, 'n1')[idx])),
        n2=jnp.array(float(get_y(X_mat, 'n2')[idx])),
        n3=jnp.array(float(get_y(X_mat, 'n3')[idx])),
        n4=jnp.array(float(get_y(X_mat, 'n4')[idx])),
        n5=jnp.array(float(get_y(X_mat, 'n5')[idx])),
        n6=jnp.array(float(get_y(X_mat, 'n6')[idx])),
        n7=jnp.array(float(get_y(X_mat, 'n7')[idx])),
        n8=jnp.array(float(get_y(X_mat, 'n8')[idx])),
        n9=jnp.array(float(get_y(X_mat, 'n9')[idx])),
        nm=jnp.array(float(get_y(X_mat, 'nm')[idx])),
        phi0=jnp.array(float(get_y(X_mat, 'phi0')[idx])),
        CO2outgas=jnp.array(float(get_y(X_mat, 'CO2outgas')[idx])),
        CO2_d=jnp.array(float(get_y(X_mat, 'CO2_d')[idx])),
        PAA=jnp.array(float(get_y(X_mat, 'PAA')[idx])),
        NH3=jnp.array(float(get_y(X_mat, 'NH3')[idx])),
        mu_X_calc=jnp.array(float(get_y(X_mat, 'mu_X_calc')[idx])),
        mu_P_calc=jnp.array(float(get_y(X_mat, 'mu_P_calc')[idx])),
    )
    
    return state


def construct_inputs_at_index(X_mat, idx):
    """Construct ControlInputs from oracle data at given index."""
    inputs = ControlInputs(
        Fg=float(get_y(X_mat, 'Fg')[idx]),
        Fs=float(get_y(X_mat, 'Fs')[idx]),
        Foil=float(get_y(X_mat, 'Foil')[idx]),
        Fc=float(get_y(X_mat, 'Fc')[idx]),
        Fh=float(get_y(X_mat, 'Fh')[idx]),
        Fa=float(get_y(X_mat, 'Fa')[idx]),
        Fb=float(get_y(X_mat, 'Fb')[idx]),
        Fpaa=float(get_y(X_mat, 'Fpaa')[idx]),
        Fw=float(get_y(X_mat, 'Fw')[idx]),
        pressure=0.6,
        viscosity=float(get_y(X_mat, 'Viscosity')[idx]),
        RPM=float(get_y(X_mat, 'RPM')[idx]),
        Fremoved=0.0,
        NH3_shots=0.0,
    )
    
    return inputs


def compute_matlab_derivative(X_mat, field_name, idx, h=0.2):
    """Compute MATLAB derivative using central difference."""
    data = get_y(X_mat, field_name)
    
    if idx == 0:
        # Forward difference
        return (data[idx+1] - data[idx]) / h
    elif idx == len(data) - 1:
        # Backward difference
        return (data[idx] - data[idx-1]) / h
    else:
        # Central difference
        return (data[idx+1] - data[idx-1]) / (2 * h)


def check_derivatives(time=None, index=None, variables=None, oracle_path='tests/oracle_data.mat'):
    """Check derivatives at specified time or index."""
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
    
    # Default variables to check
    if variables is None:
        variables = ['DO2', 'S', 'P', 'V', 'T']
    
    # Construct state and inputs
    state = construct_state_at_index(X_mat, idx)
    inputs = construct_inputs_at_index(X_mat, idx)
    
    # Compute Python derivatives
    derivs = compute_derivatives(t, state, params, inputs)
    
    # Print results
    print("="*70)
    print(f"Derivative Comparison at t={t:.1f}h (index {idx})")
    print("="*70)
    print()
    
    # Map variable names to derivative attributes
    var_map = {
        'DO2': ('DO2', 'mg/(L*h)'),
        'S': ('S', 'g/(L*h)'),
        'P': ('P', 'g/(L*h)'),
        'V': ('V', 'L/h'),
        'T': ('T', 'K/h'),
        'a0': ('a0', 'g/(L*h)'),
        'a1': ('a1', 'g/(L*h)'),
        'a3': ('a3', 'g/(L*h)'),
        'a4': ('a4', 'g/(L*h)'),
    }
    
    for var in variables:
        if var not in var_map:
            print(f"Warning: Unknown variable '{var}', skipping")
            continue
        
        attr_name, units = var_map[var]
        
        # Get Python derivative
        py_deriv = float(getattr(derivs, attr_name))
        
        # Get MATLAB derivative
        mat_deriv = compute_matlab_derivative(X_mat, var, idx, h)
        
        # Compute error
        if abs(mat_deriv) > 1e-6:
            ratio = py_deriv / mat_deriv
            print(f"{var}:")
            print(f"  Python:  d{var}/dt = {py_deriv:12.6f} {units}")
            print(f"  MATLAB:  d{var}/dt = {mat_deriv:12.6f} {units}")
            print(f"  Ratio:   Python/MATLAB = {ratio:.2f}x")
        else:
            print(f"{var}:")
            print(f"  Python:  d{var}/dt = {py_deriv:12.6f} {units}")
            print(f"  MATLAB:  d{var}/dt = {mat_deriv:12.6f} {units}")
            print(f"  Diff:    {abs(py_deriv - mat_deriv):.6f} {units}")
        print()
    
    print("="*70)


def main():
    parser = argparse.ArgumentParser(
        description='Check Python ODE derivatives against MATLAB oracle data'
    )
    parser.add_argument('--time', type=float, help='Time point in hours (e.g., 50.0)')
    parser.add_argument('--index', type=int, help='Time index (e.g., 250)')
    parser.add_argument('--variables', type=str, help='Comma-separated list of variables (e.g., DO2,S,P)')
    parser.add_argument('--oracle', type=str, default='tests/oracle_data.mat', help='Path to oracle data file')
    
    args = parser.parse_args()
    
    # Parse variables
    variables = None
    if args.variables:
        variables = [v.strip() for v in args.variables.split(',')]
    
    check_derivatives(
        time=args.time,
        index=args.index,
        variables=variables,
        oracle_path=args.oracle
    )


if __name__ == '__main__':
    main()
