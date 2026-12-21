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

Simulations run in **float32** by default: faster, half the memory, and what
makes RL and large vectorised sweeps practical on a GPU. **float64** matches
the MATLAB reference and is one variable away:

```bash
PENICILLINX_PRECISION=float64 python my_script.py
```

```python
from penicillin_gym.precision import set_precision
set_precision("float64")        # must run before anything builds an array
```

### What float32 costs

Measured against the MATLAB oracle with the initial state, parameters and
disturbances loaded from the reference `.mat` file, so no random draws are
involved:

| | float64 | float32 |
|---|---|---|
| State channels vs MATLAB (S, P, X, V, DO2, pH, T, O2, CO2, Fs, Fg) | within 3 % | within 3 % |
| Control output `Fc` samples differing from MATLAB | 3 / 1150 | 427 / 1150 |

The state trajectories hold. The control outputs do not reproduce: `Fc`,
`Fh`, `Fa`, `Fb` and `PAA` switch on deadband crossings, so a tiny
trajectory difference moves a crossing to the next timestep and the output
jumps between levels. `T`, the variable `Fc` regulates, still tracks MATLAB
within 3 % — the controller reaches the same place by a different switching
pattern. Use float64 if you compare control traces rather than trajectories.

### A seed does not reproduce across precisions

`jax.random.normal` returns a different number for the same key depending on
the output dtype — for `PRNGKey(7)`, 1.01148134 in float64 against
0.45123515 in float32. The randomised initial conditions and parameters are
drawn that way, so `simulate_batch(seed=7)` is a *different batch* in
float32, not the same one computed less precisely. Pin
`custom_initial_conditions` and `custom_parameters` to compare like with
like.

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
| Adaptive ODE solver (diffrax Dopri5) instead of MATLAB `ode45` | About 1 to 3 % trajectory drift |
| No MATLAB reference for sensor faults 7 and 8 | They are implemented and tested behaviourally, but `tests/oracle_cases/` covers faults 1 to 5 only. Run `scripts/matlab_oracle_cases.m` to generate the two missing files |
| `api.step_simulation` keeps a second PID implementation | It is not compared against the scan path by any test, and drifts up to 0.22 K over 60 h when disturbances are on |
| `simulate_multiple_batches` prepares inputs in a Python loop | About 93 % of a 2,048-batch call on an A40 |

Two departures listed in earlier revisions are now fixed: sensor faults 7
and 8 reach the controllers, and the state floor covers states 1 to 31 as
MATLAB does.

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
pytest -q                                   # float64
PENICILLINX_PRECISION=float32 pytest -q     # float32, the shipped default
```

CI runs both. The MATLAB-parity tests run in both precisions, at tolerances
that follow the precision in force (`tests/precision_tol.py`) rather than
float64 tolerances that single precision cannot meet.

Three modules stay float64-only, marked `requires_float64` and skipped in
float32: `test_pls.py`, `test_pls_filtered.py` and `test_raman.py`. They
build their inputs as float64 on purpose and check analytic identities at
`rtol=1e-12`, a thousand times finer than float32 represents. They are unit
tests of numerical kernels, not of the simulator.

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
