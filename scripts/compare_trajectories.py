#!/usr/bin/env python3
"""
Compare Python simulation trajectory against MATLAB oracle data.

Usage:
    python compare_trajectories.py --start 0 --end 100
    python compare_trajectories.py --start 48 --end 52 --variables DO2,T
    python compare_trajectories.py --threshold 5.0  # Show only errors > 5%
"""

import argparse
import numpy as np
import scipy.io
from penicillin_gym.sim.simulation import indpensim
from penicillin_gym.sim.core.types import InitialConditions, ControlFlags
from penicillin_gym.sim.core.parameters import ModelParameters
from penicillin_gym.sim.disturbances.generator import DisturbanceArrays
import jax.numpy as jnp


def load_oracle_data(oracle_path='tests/oracle_data.mat'):
    """Load oracle data."""
    return scipy.io.loadmat(oracle_path, simplify_cells=True)


def run_python_simulation(oracle_data, solver='rk4'):
    """Run Python simulation with oracle initial conditions."""
    x0_mat = oracle_data['x0']
    par_mat = oracle_data['par']
    ctrl_mat = oracle_data['Ctrl_flags']
    xd_mat = oracle_data['Xd']
    
    # Construct InitialConditions
    pH_value = float(x0_mat['pH'])
    pH_H_value = 10**(-pH_value)
    
    x0 = InitialConditions(
        S=float(x0_mat['S']),
        DO2=float(x0_mat['DO2']),
        O2=float(x0_mat['O2']),
        X=float(x0_mat['X']),
        P=float(x0_mat['P']),
        V=float(x0_mat['V']),
        Wt=float(x0_mat['Wt']),
        pH=pH_H_value,
        T=float(x0_mat['T']),
        CO2outgas=float(x0_mat['CO2outgas']),
        a0=float(x0_mat['a0']),
        a1=float(x0_mat['a1']),
        a3=float(x0_mat['a3']),
        a4=float(x0_mat['a4']),
        Culture_age=float(x0_mat['Culture_age']),
        PAA=float(x0_mat['PAA']),
        NH3=float(x0_mat['NH3']),
        mux=float(x0_mat['mux']),
        mup=float(x0_mat['mup']),
    )
    
    # Construct Parameters
    param_fields = list(ModelParameters.__dataclass_fields__.keys())
    param_dict = {}
    for i, field in enumerate(param_fields):
        param_dict[field] = float(par_mat[i])
    params = ModelParameters(**param_dict)
    
    # Construct Control Flags
    ctrl_flags = ControlFlags(
        SBC=int(ctrl_mat['SBC']),
        PRBS=int(ctrl_mat['PRBS']),
        Fixed_Batch_length=int(ctrl_mat['Fixed_Batch_length']),
        IC=int(ctrl_mat['IC']),
        Inhib=int(ctrl_mat['Inhib']),
        Dis=int(ctrl_mat['Dis']),
        Faults=int(ctrl_mat['Faults']),
        Vis=int(ctrl_mat['Vis']),
        Raman_spec=int(ctrl_mat['Raman_spec']),
        T_sp=float(ctrl_mat['T_sp']),
        pH_sp=float(ctrl_mat['pH_sp']),
        Off_line_m=12,
        Off_line_delay=4,
        Batch_Num=int(ctrl_mat['Batch_Num']),
    )
    
    # Construct Disturbances
    dist = DisturbanceArrays(
        distMuP=jnp.array(xd_mat['distMuP']['y']),
        distMuX=jnp.array(xd_mat['distMuX']['y']),
        distcs=jnp.array(xd_mat['distcs']['y']),
        distcoil=jnp.array(xd_mat['distcoil']['y']),
        distabc=jnp.array(xd_mat['distabc']['y']),
        distPAA=jnp.array(xd_mat['distPAA']['y']),
        distTcin=jnp.array(xd_mat['distTcin']['y']),
        distO_2in=jnp.array(xd_mat['distO_2in']['y']),
    )
    
    # Run simulation
    h = 0.2
    T = 230.0
    
    result_batch = indpensim(
        x0=x0,
        h=h,
        T=T,
        params=params,
        ctrl_flags=ctrl_flags,
        disturbances=dist,
        solver=solver,
    )
    
    return result_batch


def compare_trajectories(start_time=0, end_time=None, variables=None, threshold=None, 
                        oracle_path='tests/oracle_data.mat', solver='rk4'):
    """Compare trajectories over time range."""
    # Load oracle
    oracle_data = load_oracle_data(oracle_path)
    X_mat = oracle_data['X']
    
    # Run Python simulation
    print("Running Python simulation...")
    result_batch = run_python_simulation(oracle_data, solver=solver)
    print("Simulation complete")
    print()
    
    # Determine time range
    h = 0.2
    start_idx = int(start_time / h)
    if end_time is None:
        end_idx = len(result_batch.S.y)
    else:
        end_idx = int(end_time / h) + 1
    
    # Default variables
    if variables is None:
        variables = ['S', 'DO2', 'P', 'V', 'T']
    
    # Variable mapping
    var_map = {
        'S': ('S', 'S'),
        'DO2': ('DO2', 'DO2'),
        'P': ('P', 'P'),
        'V': ('V', 'V'),
        'T': ('T', 'T'),
        'X': ('X', 'X'),
        'pH': ('pH', 'pH'),
        'a0': ('a0', 'a0'),
        'a1': ('a1', 'a1'),
    }
    
    print("="*70)
    print(f"Trajectory Comparison from t={start_time:.1f}h to t={(end_idx-1)*h:.1f}h")
    print("="*70)
    print()
    
    # Print header
    header = f"{'Time':>6} {'Index':>6}"
    for var in variables:
        header += f" {var+'_py':>12} {var+'_mat':>12} {'Err%':>8}"
    print(header)
    print("-"*70)
    
    # Compare each time point
    for idx in range(start_idx, end_idx):
        t = idx * h
        
        # Get values
        row = f"{t:6.1f} {idx:6d}"
        
        show_row = threshold is None
        
        for var in variables:
            if var not in var_map:
                continue
            
            py_attr, mat_attr = var_map[var]
            
            # Get Python value
            py_val = float(getattr(result_batch, py_attr).y[idx])
            
            # Get MATLAB value
            if var == 'pH':
                # Convert Python [H+] to pH
                py_val = -np.log10(max(py_val, 1e-14))
                mat_val = float(X_mat[mat_attr][0,0]['y'][0,0].flatten()[idx])
            else:
                mat_val = float(X_mat[mat_attr][0,0]['y'][0,0].flatten()[idx])
            
            # Compute error
            if abs(mat_val) > 1e-10:
                err_pct = 100 * abs(py_val - mat_val) / abs(mat_val)
            else:
                err_pct = 0.0
            
            # Check threshold
            if threshold is not None and err_pct > threshold:
                show_row = True
            
            row += f" {py_val:12.6f} {mat_val:12.6f} {err_pct:7.2f}%"
        
        if show_row:
            print(row)
    
    print()
    print("="*70)


def main():
    parser = argparse.ArgumentParser(
        description='Compare Python simulation trajectory against MATLAB oracle'
    )
    parser.add_argument('--start', type=float, default=0, help='Start time in hours')
    parser.add_argument('--end', type=float, help='End time in hours (default: full batch)')
    parser.add_argument('--variables', type=str, help='Comma-separated list of variables')
    parser.add_argument('--threshold', type=float, help='Only show rows with error > threshold %%')
    parser.add_argument('--oracle', type=str, default='tests/oracle_data.mat', help='Path to oracle data')
    parser.add_argument('--solver', type=str, default='rk4', choices=['rk4', 'dopri5'], help='ODE solver')
    
    args = parser.parse_args()
    
    # Parse variables
    variables = None
    if args.variables:
        variables = [v.strip() for v in args.variables.split(',')]
    
    compare_trajectories(
        start_time=args.start,
        end_time=args.end,
        variables=variables,
        threshold=args.threshold,
        oracle_path=args.oracle,
        solver=args.solver
    )


if __name__ == '__main__':
    main()
