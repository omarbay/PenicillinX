"""Systematic comparison of MATLAB vs Python ODE computation.

This script will:
1. Load exact MATLAB inputs from oracle
2. Compute ODE derivatives in Python
3. Compare intermediate calculations step-by-step
4. Identify where NaN originates
"""

import numpy as np
import scipy.io as sio
import jax
import jax.numpy as jnp

# Enable x64
jax.config.update("jax_enable_x64", True)

from indpensim.core.types import InitialConditions, SimulationState, ControlInputs
from indpensim.core.parameters import ModelParameters
from indpensim.core.ode import compute_derivatives

print("="*80)
print("MATLAB vs Python ODE Comparison - NaN Detective")
print("="*80)

# Load oracle data
oracle_data = sio.loadmat("../IndPenSim_V2.01/oracle_data.mat", simplify_cells=True)

# Extract initial conditions
x0_mat = oracle_data['x0']
x0 = InitialConditions(
    S=float(x0_mat['S']),
    DO2=float(x0_mat['DO2']),
    O2=float(x0_mat['O2']),
    X=float(x0_mat['X']),
    P=float(x0_mat['P']),
    V=float(x0_mat['V']),
    Wt=float(x0_mat['Wt']),
    pH=float(x0_mat['pH']),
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

print("\n1. INITIAL CONDITIONS")
print("-" * 80)
print(f"S={x0.S}, DO2={x0.DO2}, pH={x0.pH}, T={x0.T}, V={x0.V}")
print(f"a0={x0.a0}, a1={x0.a1}, a3={x0.a3}, a4={x0.a4}")
print(f"PAA={x0.PAA}, NH3={x0.NH3}")

# Create state
state = SimulationState.from_initial_conditions(x0)
print(f"\nState created: pH_H={float(state.pH_H):.6e}")

# Load parameters
par_mat = oracle_data['par']
param_fields = list(ModelParameters.__dataclass_fields__.keys())
param_dict = {}
for i, field in enumerate(param_fields):
    param_dict[field] = float(par_mat[i])
params = ModelParameters(**param_dict)

print("\n2. PARAMETERS")
print("-" * 80)
print(f"mux_max={params.mux_max}, Y_sX={params.Y_sX}")
print(f"Henrys_c={params.Henrys_c}, alpha_kla={params.alpha_kla}")
print(f"C_pw={params.C_pw}, delta_H_evap={params.delta_H_evap}")
print(f"alpha_1={params.alpha_1}, beta_T={params.beta_T}")

# Test with BOTH Fh values
test_cases = [
    ("Low Fh (1e-4)", 1e-4),
    ("High Fh (200)", 200.0),
]

for test_name, fh_value in test_cases:
    print(f"\n{'='*80}")
    print(f"TEST CASE: {test_name}")
    print(f"{'='*80}")
    
    # Create control inputs
    inputs = ControlInputs(
        Fg=30.0,
        RPM=100.0,
        Fs=8.0,
        Foil=0.0,
        Fa=0.0,
        Fb=0.0,
        Fc=1e-4,
        Fh=fh_value,
        Fw=0.0,
        Fpaa=0.0,
        pressure=0.6,  # Match oracle
        viscosity=4.0,
        Fremoved=0.0,
        NH3_shots=0.0,
        Fault_ref=0,
    )
    
    print(f"\n3. CONTROL INPUTS")
    print("-" * 80)
    print(f"Fg={inputs.Fg}, Fs={inputs.Fs}, Foil={inputs.Foil}")
    print(f"Fc={inputs.Fc}, Fh={inputs.Fh}, Fa={inputs.Fa}, Fb={inputs.Fb}")
    print(f"pressure={inputs.pressure}, RPM={inputs.RPM}")
    
    # Compute derivatives with detailed intermediate checks
    print(f"\n4. COMPUTING ODE DERIVATIVES")
    print("-" * 80)
    
    try:
        # Extract state variables for manual checking
        s = state.S
        DO2 = state.DO2
        T = state.T
        V = state.V
        Wt = state.Wt
        a0 = state.a0
        a1 = state.a1
        
        print(f"State variables:")
        print(f"  S={float(s):.6f}, DO2={float(DO2):.6f}, T={float(T):.6f}")
        print(f"  V={float(V):.1f}, Wt={float(Wt):.1f}")
        print(f"  a0={float(a0):.6f}, a1={float(a1):.6f}")
        
        # Check for any NaN in inputs
        if jnp.any(jnp.isnan(state.to_array())):
            print("  NaN in initial state!")
            continue
        
        # Compute derivatives
        dy = compute_derivatives(
            t=0.0,
            state=state,
            params=params,
            inputs=inputs,
            inhib_flag=2,
            dist_flag=1,
            viscosity_flag=0,
            distMuP=0.0,
            distMuX=0.0,
            distcs=0.0,
            distcoil=0.0,
            distabc=0.0,
            distPAA=0.0,
            distTcin=0.0,
            distO_2in=0.0,
        )
        
        print(f"\nDerivatives computed:")
        print(f"  dS/dt={float(dy.S):.6f}")
        print(f"  dDO2/dt={float(dy.DO2):.6f}")
        print(f"  dP/dt={float(dy.P):.6f}")
        print(f"  dV/dt={float(dy.V):.6f}")
        print(f"  dT/dt={float(dy.T):.6f}")
        print(f"  dQ/dt={float(dy.Q):.6f}")
        
        # Check for NaN in derivatives
        dy_array = dy.to_array()
        if jnp.any(jnp.isnan(dy_array)):
            print("\n  NaN DETECTED IN DERIVATIVES!")
            nan_indices = jnp.where(jnp.isnan(dy_array))[0]
            print(f"  NaN at derivative indices: {nan_indices}")
            
            # Print which variables have NaN
            field_names = list(SimulationState.__dataclass_fields__.keys())
            print("\n  Variables with NaN derivatives:")
            for idx in nan_indices:
                val = dy_array[idx]
                print(f"    d{field_names[idx]}/dt = {val}")
        else:
            print("\n  All derivatives are valid (no NaN)")
            
            # Try one RK4 step
            print(f"\n5. TESTING RK4 INTEGRATION")
            print("-" * 80)
            
            from indpensim.core.solver import solve_step_rk4
            
            h = 0.2
            h_ode = h / 20.0
            n_sub_steps = int(h / h_ode)
            
            print(f"  h={h}, h_ode={h_ode}, n_sub_steps={n_sub_steps}")
            
            new_state = solve_step_rk4(
                state=state,
                params=params,
                inputs=inputs,
                t_start=0.0,
                t_end=h,
                h_ode=h_ode,
                inhib_flag=2,
                dist_flag=1,
                viscosity_flag=0,
                disturbances=(0.0,) * 8,
                n_sub_steps=n_sub_steps,
            )
            
            print(f"\n  After integration:")
            print(f"    S={float(new_state.S):.6f}")
            print(f"    DO2={float(new_state.DO2):.6f}")
            print(f"    T={float(new_state.T):.6f}")
            print(f"    V={float(new_state.V):.1f}")
            
            # Check for NaN
            new_state_array = new_state.to_array()
            if jnp.any(jnp.isnan(new_state_array)):
                print("\n  NaN AFTER INTEGRATION!")
                nan_indices = jnp.where(jnp.isnan(new_state_array))[0]
                print(f"  NaN at state indices: {nan_indices}")
                
                field_names = list(SimulationState.__dataclass_fields__.keys())
                print("\n  Variables with NaN:")
                for idx in nan_indices:
                    val = new_state_array[idx]
                    print(f"    {field_names[idx]} = {val}")
            else:
                print("\n  Integration successful (no NaN)")
                
                # Compare with MATLAB
                X_mat = oracle_data['X']
                matlab_S = X_mat['S']['y'][0]
                matlab_T = X_mat['T']['y'][0]
                matlab_V = X_mat['V']['y'][0]
                
                print(f"\n6. COMPARISON WITH MATLAB (first step)")
                print("-" * 80)
                print(f"  S:  Python={float(new_state.S):.6f}, MATLAB={matlab_S:.6f}")
                print(f"  T:  Python={float(new_state.T):.6f}, MATLAB={matlab_T:.6f}")
                print(f"  V:  Python={float(new_state.V):.1f}, MATLAB={matlab_V:.1f}")
        
    except Exception as e:
        print(f"\n  ERROR: {e}")
        import traceback
        traceback.print_exc()

print(f"\n{'='*80}")
print("Analysis complete!")
print(f"{'='*80}")
