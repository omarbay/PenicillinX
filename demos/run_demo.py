"""Quick demo run: full 230h batch with disturbances enabled.

Not a test -- just runs the sim and prints summary stats to confirm
it doesn't crash or produce NaN when disturbances are active.
"""

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import jax.random as jr
import numpy as np
import time

from penicillin_gym.sim.core.types import InitialConditions, ControlFlags
from penicillin_gym.sim.core.parameters import create_parameters_with_variation
from penicillin_gym.sim.disturbances.generator import generate_disturbances
from penicillin_gym.sim.simulation import indpensim

# ---- Setup ----
h = 0.2       # sampling interval [h]
T = 230.0     # batch length [h]
seed = 42

x0 = InitialConditions()   # defaults match MATLAB standard IC

key = jr.PRNGKey(seed)
key, param_key, dist_key = jr.split(key, 3)

params, alpha_kla, N_conc_paa, PAA_c = create_parameters_with_variation(param_key)
print(f"Randomized params: alpha_kla={alpha_kla:.2f}, N_conc_paa={N_conc_paa:.0f}, PAA_c={PAA_c:.0f}")

ctrl_flags = ControlFlags(
    Inhib=2,        # full inhibition
    Dis=1,          # disturbances ON
    T_sp=298.0,
    pH_sp=6.5,
)

# Generate random disturbances
dist = generate_disturbances(dist_key, T, h)

print(f"Running {T}h batch (h={h}h, {int(T/h)} steps) with disturbances...")
print(f"Solver: dopri5 (adaptive Dormand-Prince)")
print()

t0 = time.time()
result = indpensim(
    x0=x0,
    h=h,
    T=T,
    params=params,
    ctrl_flags=ctrl_flags,
    disturbances=dist,
    solver="dopri5",
)
elapsed = time.time() - t0

print(f"Done in {elapsed:.1f}s\n")

# ---- Summary ----
channels = {
    "S  (substrate g/L)":   result.S.y,
    "DO2 (dissolved O2)":   result.DO2.y,
    "X  (biomass g/L)":     result.X.y,
    "P  (penicillin g/L)":  result.P.y,
    "V  (volume L)":        result.V.y,
    "T  (temperature K)":   result.T.y,
    "pH":                   -np.log10(np.maximum(np.array(result.pH.y), 1e-14)),
    "PAA (mg/L)":           result.PAA.y,
    "NH3 (mg/L)":           result.NH3.y,
    "CO2outgas (%)":        result.CO2outgas.y,
}

print(f"{'Channel':<22s} {'Min':>10s} {'Max':>10s} {'Final':>10s} {'NaN?':>6s}")
print("-" * 58)

any_nan = False
for name, y in channels.items():
    arr = np.array(y)
    has_nan = np.any(np.isnan(arr))
    if has_nan:
        any_nan = True
    print(
        f"{name:<22s} {np.nanmin(arr):10.4f} {np.nanmax(arr):10.4f} "
        f"{arr[-1]:10.4f} {'YES' if has_nan else 'no':>6s}"
    )

print()
if any_nan:
    print("WARNING: NaN detected in one or more channels!")
else:
    print("All channels clean -- no NaN.")

print(f"\nPenicillin produced: {float(result.P.y[-1]):.4f} g/L")
print(f"Final volume: {float(result.V.y[-1]):.1f} L")
print(f"Final biomass: {float(result.X.y[-1]):.4f} g/L")
