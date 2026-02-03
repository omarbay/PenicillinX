"""Debug controller behavior to find temperature divergence."""

import numpy as np
import scipy.io as sio
import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from indpensim.simulation import indpensim
from indpensim.core.types import InitialConditions, ControlFlags
from indpensim.disturbances.generator import DisturbanceArrays
from indpensim.core.parameters import ModelParameters

print("="*80)
print("Controller Debug - Finding Temperature Divergence")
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

# Load parameters
par_mat = oracle_data['par']
param_fields = list(ModelParameters.__dataclass_fields__.keys())
param_dict = {}
for i, field in enumerate(param_fields):
    param_dict[field] = float(par_mat[i])
params = ModelParameters(**param_dict)

# Load control flags
ctrl_mat = oracle_data['Ctrl_flags']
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

# Load disturbances
xd_mat = oracle_data['Xd']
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

# Run simulation for just 5 steps
h = 0.2
T = 1.0  # Just 1 hour

print("\nRunning Python simulation for first 5 steps...")
result_batch = indpensim(
    x0=x0,
    h=h,
    T=T,
    params=params,
    ctrl_flags=ctrl_flags,
    disturbances=dist,
    solver="rk4",
)

# Load MATLAB results
X_mat = oracle_data['X']

print("\n" + "="*80)
print("COMPARISON: First 5 timesteps")
print("="*80)

for i in range(min(6, len(result_batch.T.y))):
    py_T = result_batch.T.y[i]
    mat_T = X_mat['T']['y'][i]
    py_Fc = result_batch.Fc.y[i]
    mat_Fc = X_mat['Fc']['y'][i]
    py_Fh = result_batch.Fh.y[i]
    mat_Fh = X_mat['Fh']['y'][i]
    
    print(f"\nt={i*h:.1f}h:")
    print(f"  T:  Python={py_T:.6f}, MATLAB={mat_T:.6f}, diff={py_T-mat_T:.6f}")
    print(f"  Fc: Python={py_Fc:.6f}, MATLAB={mat_Fc:.6f}, diff={py_Fc-mat_Fc:.6f}")
    print(f"  Fh: Python={py_Fh:.6f}, MATLAB={mat_Fh:.6f}, diff={py_Fh-mat_Fh:.6f}")

print("\n" + "="*80)
print("Analysis complete!")
print("="*80)
