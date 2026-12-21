# MATLAB Reference Source

Extracted from git commit `4aea4684d68c32186f55cab2791a264aff0ea1ea` (initial IndPenSim V2.01 commit).

## Subsystem Map

| MATLAB file | JAX file | Notes |
|---|---|---|
| `Parameter_list.m` | `src/penicillin_gym/sim/core/parameters.py` | All 105 params; par(42)=g handled as `GRAVITY` constant |
| `indpensim_ode.m` | `src/penicillin_gym/sim/core/ode.py` | 33-state ODE; comments cite MATLAB line numbers |
| `PIDSimple3.m` | `src/penicillin_gym/sim/control/pid.py` | Incremental PID, derivative on PV |
| `fctrl_indpensim.m` (pH/T PID logic) | `src/penicillin_gym/sim/simulation.py` | Deadband: pH ±0.05, T 0.05 K |
| `fctrl_indpensim.m` (SBC tables) | `src/penicillin_gym/sim/control/sbc.py` | 7 recipe tables |
| `fctrl_indpensim.m` (PAA PI block) | `src/penicillin_gym/sim/control/paa_pi.py` | Raman_spec==2 block only |
| `fctrl_indpensim.m` (fault blocks) | `src/penicillin_gym/sim/control/faults.py` | 8 fault types |
| `Raman_Sim.m` | `src/penicillin_gym/sim/sensors/raman.py` | Stochastic noise; JAX uses fixed PRNG seed |
| `Substrate_prediction.m` | `src/penicillin_gym/sim/sensors/pls.py` | SG filter → diff → PLS (4 LVs) → 3-pt MA |

## Known Intentional Deviations

| Location | MATLAB value | JAX value | Reason |
|---|---|---|---|
| `PAA_PI_SETPOINT` in `constants.py` | 1200 mg/L | 1250 mg/L | Paper Fig. 6C uses 1250; comment at `constants.py:374` |
| Raman noise | Random seed each run | Fixed JAX PRNG key | Reproducibility for RL training |
| ODE solver | MATLAB `ode45` (adaptive Dormand-Prince) | diffrax `Dopri5` | Different adaptive step schedules → ~1-3% trajectory drift |
| pH state variable | Stored as H⁺ concentration [mol/L] in ODE | Same | Internal representation identical; converted to pH at batch assembly |
| `delta_c_o` parameter name | `delta_c_o` (par 86) | `delta_c_0` (zero) | Cosmetic rename; value unchanged |
| Fa/Fb atol | (pH deadband boundary) | 4.0 | At pH deadband crossing (~25h), Fa/Fb show 1-step phase shift (3/1150 timesteps, <0.3%) due to different ODE solver adaptive crossing times |
