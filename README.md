# PenicillinX

A JAX port of the IndPenSim industrial penicillin fermentation benchmark,
with a gym-style environment on top.

The simulator is differentiable and vectorised: `jax.vmap` runs many batches
in one call, and the ODE right-hand side is written so gradients flow through
the dynamics.

> **Status: pre-release.** The licence is unsettled (see
> [Licence](#licence)), the public API may still change, and the departures
> from MATLAB listed below are not all closed.

## Install

```bash
pip install -e ".[dev]"
```

Requires Python 3.10 or newer.

## Quick start

```python
import penicillin_gym as pg

# One batch
result = pg.simulate_batch(batch_length=230.0, seed=42)
print(result.stats)

# Many batches at once, vectorised with vmap
from penicillin_gym.sim.api import simulate_multiple_batches
results = simulate_multiple_batches(n_batches=128, base_seed=0)

# Step-by-step control
from penicillin_gym import FermentationEnv
from penicillin_gym.env.schemas import Action

env = FermentationEnv(seed=0)
obs = env.reset()
obs, reward, done, info = env.step(Action(fs_feed_rate=80.0, n_steps=5))
```

## Precision

Simulations run in **float32** by default: faster, half the memory, and the
right choice for reinforcement learning and large sweeps.

**float64** matches the precision of the MATLAB reference, and every published
MATLAB comparison for this port was made in float64. Use it when checking
agreement with MATLAB or chasing a numerical problem.

```bash
PENICILLINX_PRECISION=float64 python my_script.py
```

```python
from penicillin_gym import set_precision, get_precision
set_precision("float64")      # before the first simulation
print(get_precision())
```

JAX fixes the float width before the first array is built, so set it first.
`set_precision()` refuses a change that would mix the two.

## What it models

A 100,000 L fed-batch penicillin fermentation over a 230 h campaign:
33 ODE states, sequential batch control recipes, PID loops for temperature
and pH, eight fault scenarios, process disturbances, and optional Raman
spectroscopy with a PLS predictor for phenylacetic acid.

## Relationship to MATLAB IndPenSim

This is a port, not a wrapper. It is checked against the MATLAB
implementation by tests that pin parameters, recipe tables, PID output, the
fault windows and whole-batch trajectories to specific MATLAB line
references; see `tests/test_*_parity.py` and `matlab_reference/`.

Known departures from MATLAB, open at the time of writing:

| Departure | Effect |
|---|---|
| Sensor faults 7 and 8 compute `T_error` / `pH_error` but never add them to the PID error, so the faults do nothing | Those two fault scenarios are inert |
| The state floor clamps all 33 states; MATLAB clamps 1 to 31 | `mu_P_calc` and `mu_X_calc` are clamped when MATLAB leaves them alone |
| Adaptive ODE solver (diffrax Dopri5) instead of MATLAB `ode45` | About 1 to 3 % trajectory drift |

`matlab_reference/README.md` lists the deliberate deviations as well.

### The pH controller

MATLAB builds its two pH error terms inconsistently: `fctrl_indpensim.m:44`
includes the setpoint, `:45` does not. The port had quietly corrected that.
Measured against `tests/oracle_data.mat`, reproducing MATLAB wins 20 of 21
error metrics across S, P, X, V, DO2, T and pH, and by wide margins: pH mean
relative error falls from 2.05e-4 to 3.70e-7, volume RMSE from 22.4 L to
0.21 L. Reproducing MATLAB is therefore the default.

```python
# the consistent form, if you would rather control the plant sensibly
pg.simulate_batch(batch_length=230.0, seed=0, ph_pid_mode="corrected")
```


## Running the tests

```bash
pytest -q                                      # float64, the default for tests
PENICILLINX_PRECISION=float32 pytest -q        # skips the MATLAB-parity tests
```

Tests marked `requires_float64` compare against MATLAB output and are skipped
in float32.

## Licence

**Unsettled.** The repository currently carries CC0, but the MATLAB
implementation this code is ported from is marked "All rights reserved.
Copyright (c) Newcastle University, University of Manchester and Perceptive
Engineering" (`indpensim.m`). The terms for a derived work have not been
confirmed with the original authors, and the licence here will follow their
answer. Do not rely on the current licence file.

## Citing

Please cite the IndPenSim papers:

- Goldrick et al., *The development of an industrial-scale fed-batch
  fermentation simulation*, Journal of Biotechnology, 2015.
  <https://doi.org/10.1016/j.jbiotec.2014.10.029>
- Goldrick et al., *Modern day monitoring and control challenges outlined on
  an industrial-scale benchmark fermentation process*, Computers & Chemical
  Engineering, 2019.
  <https://doi.org/10.1016/j.compchemeng.2019.05.037>
