"""Debug script to test RK4 integration with oracle data."""

import numpy as np
import scipy.io as sio
import jax
import jax.numpy as jnp

# Enable x64
jax.config.update("jax_enable_x64", True)

from indpensim.core.types import InitialConditions, SimulationState, ControlInputs
from indpensim.core.parameters import ModelParameters
from indpensim.core.solver import solve_step_rk4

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

print("Initial conditions loaded")

# Create state
state = SimulationState.from_initial_conditions(x0)
print(f"Initial state: S={float(state.S)}, DO2={float(state.DO2)}, V={float(state.V)}")

# Load parameters
par_mat = oracle_data['par']
param_fields = list(ModelParameters.__dataclass_fields__.keys())
param_dict = {}
for i, field in enumerate(param_fields):
    param_dict[field] = float(par_mat[i])
params = ModelParameters(**param_dict)

print(f"Parameters loaded")

# Create control inputs
inputs = ControlInputs(
    Fg=30.0,
    RPM=100.0,
    Fs=8.0,
    Foil=0.0,
    Fa=0.0,
    Fb=0.0,
    Fc=1e-4,
    Fh=200.0,  # Test with Fh=200 as controller would give
    Fw=0.0,
    Fpaa=0.0,
    pressure=0.5,
    viscosity=4.0,
    Fremoved=0.0,
    NH3_shots=0.0,
    Fault_ref=0,
)

print(f"Control inputs created")

# Integration parameters
h = 0.2
h_ode = h / 20.0  # 0.01
n_sub_steps = int(h / h_ode)  # Should be 20

print(f"\nIntegration parameters:")
print(f"  h={h}, h_ode={h_ode}, n_sub_steps={n_sub_steps}")

# Try RK4 integration
print("\nAttempting RK4 integration...")
try:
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
    
    print("RK4 integration successful!")
    print(f"New state: S={float(new_state.S)}, DO2={float(new_state.DO2)}, V={float(new_state.V)}")
    
    # Check for NaN
    new_state_array = new_state.to_array()
    if jnp.any(jnp.isnan(new_state_array)):
        print("\nERROR: NaN in new state!")
        nan_indices = jnp.where(jnp.isnan(new_state_array))[0]
        print(f"NaN at indices: {nan_indices}")
        
        # Print which variables have NaN
        field_names = list(SimulationState.__dataclass_fields__.keys())
        for idx in nan_indices:
            val = new_state_array[idx]
            print(f"  {field_names[idx]}: {val}")
    else:
        print("\nNew state is valid (no NaN)")
        
except Exception as e:
    print(f"ERROR during RK4 integration: {e}")
    import traceback
    traceback.print_exc()

# Now try with JIT
print("\n\nAttempting RK4 integration with JIT...")
try:
    step_fn = lambda **kwargs: solve_step_rk4(n_sub_steps=n_sub_steps, **kwargs)
    step_fn_jitted = jax.jit(step_fn, static_argnames=["inhib_flag", "dist_flag", "viscosity_flag"])
    
    new_state_jit = step_fn_jitted(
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
    )
    
    print("JIT RK4 integration successful!")
    print(f"New state (JIT): S={float(new_state_jit.S)}, DO2={float(new_state_jit.DO2)}, V={float(new_state_jit.V)}")
    
    # Check for NaN
    new_state_jit_array = new_state_jit.to_array()
    if jnp.any(jnp.isnan(new_state_jit_array)):
        print("\nERROR: NaN in JIT new state!")
        nan_indices = jnp.where(jnp.isnan(new_state_jit_array))[0]
        print(f"NaN at indices: {nan_indices}")
    else:
        print("\nJIT new state is valid (no NaN)")
        
except Exception as e:
    print(f"ERROR during JIT RK4 integration: {e}")
    import traceback
    traceback.print_exc()
