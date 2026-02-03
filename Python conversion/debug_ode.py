"""Debug script to test ODE computation with oracle data."""

import numpy as np
import scipy.io as sio
import jax
import jax.numpy as jnp

# Enable x64
jax.config.update("jax_enable_x64", True)

from indpensim.core.types import InitialConditions, SimulationState, ControlInputs
from indpensim.core.parameters import ModelParameters
from indpensim.core.ode import compute_derivatives

# Load oracle data
oracle_data = sio.loadmat("IndPenSim_V2.01/oracle_data.mat", simplify_cells=True)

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

print("Initial conditions loaded:")
print(f"  S={x0.S}, DO2={x0.DO2}, pH={x0.pH}, T={x0.T}, V={x0.V}")

# Create state
state = SimulationState.from_initial_conditions(x0)
print(f"\nInitial state created:")
print(f"  S={float(state.S)}, DO2={float(state.DO2)}, pH_H={float(state.pH_H)}, T={float(state.T)}, V={float(state.V)}")

# Check for NaN in initial state
state_array = state.to_array()
if jnp.any(jnp.isnan(state_array)):
    print("ERROR: NaN in initial state!")
    nan_indices = jnp.where(jnp.isnan(state_array))[0]
    print(f"NaN at indices: {nan_indices}")
else:
    print("Initial state is valid (no NaN)")

# Load parameters
par_mat = oracle_data['par']
param_fields = list(ModelParameters.__dataclass_fields__.keys())
param_dict = {}
for i, field in enumerate(param_fields):
    param_dict[field] = float(par_mat[i])
params = ModelParameters(**param_dict)

print(f"\nParameters loaded: {len(param_dict)} parameters")
print(f"  mux_max={params.mux_max}, Y_sX={params.Y_sX}, Henrys_c={params.Henrys_c}")

# Create control inputs (first step from SBC)
inputs = ControlInputs(
    Fg=30.0,
    RPM=100.0,
    Fs=8.0,
    Foil=0.0,
    Fa=0.0,
    Fb=0.0,
    Fc=1e-4,
    Fh=1e-4,
    Fw=0.0,
    Fpaa=0.0,
    pressure=0.5,
    viscosity=4.0,
    Fremoved=0.0,
    NH3_shots=0.0,
    Fault_ref=0,
)

print(f"\nControl inputs:")
print(f"  Fg={inputs.Fg}, Fs={inputs.Fs}, Fc={inputs.Fc}, Fh={inputs.Fh}")

# Compute derivatives
print("\nComputing derivatives...")
try:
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
    
    print("Derivatives computed successfully!")
    print(f"  dS/dt={float(dy.S):.6f}")
    print(f"  dDO2/dt={float(dy.DO2):.6f}")
    print(f"  dP/dt={float(dy.P):.6f}")
    print(f"  dV/dt={float(dy.V):.6f}")
    print(f"  dT/dt={float(dy.T):.6f}")
    
    # Check for NaN in derivatives
    dy_array = dy.to_array()
    if jnp.any(jnp.isnan(dy_array)):
        print("\nERROR: NaN in derivatives!")
        nan_indices = jnp.where(jnp.isnan(dy_array))[0]
        print(f"NaN at derivative indices: {nan_indices}")
        
        # Print which variables have NaN
        field_names = list(SimulationState.__dataclass_fields__.keys())
        for idx in nan_indices:
            print(f"  {field_names[idx]}: NaN")
    else:
        print("\nDerivatives are valid (no NaN)")
        
except Exception as e:
    print(f"ERROR computing derivatives: {e}")
    import traceback
    traceback.print_exc()
