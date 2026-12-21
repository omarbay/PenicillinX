<div align="center">
  <img src="docs/images/logo.png" alt="PenicillinX" width="130">
  <h1>PenicillinX</h1>
  <p><strong>A differentiable penicillin fermentation simulator, written in JAX.</strong></p>
  <p>
    Thirty-three coupled ODEs. A full 230-hour industrial batch in a couple of
    seconds.<br>Thirty-two batches at once in about fourteen.
  </p>
</div>

---

PenicillinX simulates a 100,000 litre fed-batch penicillin fermentation. It
models cell growth, penicillin synthesis and degradation, substrate and oxygen
uptake, pH and temperature dynamics, off-gas, and the heat balance. On top of
that sits the plant: a recipe-driven feed schedule, PID loops for pH and
temperature, and eight fault scenarios.

Everything runs under [JAX](https://github.com/jax-ml/jax). The whole batch is
one `jax.lax.scan`, so it compiles once and runs fast. It is also `vmap`-able,
which is how you get many batches from a single call, and differentiable end to
end.

## A batch

![A single 230-hour batch](docs/images/batch_light.png)

Three phases. The culture grows for the first 50 hours. Penicillin production
then takes over and runs to about hour 175. After that the cells stop taking up
sugar, feed keeps arriving, and substrate piles up while the product slowly
degrades.

```python
import penicillinx as pg

result = pg.simulate_batch(batch_length=230.0, seed=42)

print(result.data.P.y[-1])   # 17.39 g/L penicillin
print(result.data.V.y[-1])   # 75378 L broth
print(len(result.data.P.t))  # 1150 samples, one every 0.2 h
```

`result.data` carries every measured channel: biomass `X`, penicillin `P`,
substrate `S`, volume `V`, dissolved oxygen `DO2`, `pH`, temperature `T`,
off-gas `O2` and `CO2outgas`, viscosity, and the feed rates. Each one is a
named series with `.t`, `.y` and `.name`.

## Faults

Eight fault scenarios ship with the simulator. They are not noise. They are
the failures that actually cost a plant its batch.

![One batch, four scenarios](docs/images/faults_light.png)

```python
nominal = pg.simulate_batch(batch_length=230.0, seed=42)
stuck   = pg.simulate_batch(batch_length=230.0, seed=42, faults=3)

nominal.data.P.y[-1]   # 17.39 g/L
stuck.data.P.y[-1]     #  5.85 g/L
```

A stuck substrate valve costs two thirds of the titre, and a throttled
aeration line is not far behind. Faults differ in what they cost, and the
simulator lets you find out which ones matter before you build the detector.

| Fault | What breaks |
|---|---|
| 1 | Aeration stuck at 20 m³/min |
| 2 | Vessel back pressure stuck at 2.0 bar |
| 3 | Substrate feed stuck at 2 or 20 L/h |
| 4 | Base feed stuck at 5 or 10 L/h |
| 5 | Coolant flow stuck at 2 or 10 L/h |
| 6 | Faults 1 to 5 together |
| 7 | Temperature sensor drifts +0.4 K |
| 8 | pH sensor drifts +0.1 |

Faults 1 to 6 break an actuator. Faults 7 and 8 lie to the controller while
the plant itself is fine, which is the harder case to catch.

## Many batches at once

![32 batches in one call](docs/images/ensemble_light.png)

```python
from penicillinx.sim.api import simulate_multiple_batches

runs = simulate_multiple_batches(n_batches=32, base_seed=0, batch_length=230.0)
```

Every batch draws its own inoculum, its own kinetic parameters, and its own
disturbance series. Final titre ranges from 12 to 33 g/L across the 32 runs
above. That spread is the variability a controller has to survive, and it is
why single-batch benchmarks mislead.

The integration is vectorised with `jax.vmap`. Per-batch setup is still a
Python loop, and on large ensembles that setup dominates. Fixing it is on the
list.

## The RL environment

`FermentationEnv` wraps the simulator in a step loop.

```python
from penicillinx import FermentationEnv, Action, penicillin_yield_reward

env = FermentationEnv(seed=0, reward_fn=penicillin_yield_reward)
obs = env.reset()

done = False
while not done:
    action = Action(fs_feed_rate=80.0, t_setpoint=298.0, n_steps=25)
    obs, reward_info, done, info = env.step(action)

print(obs.time_hours, obs.penicillin, reward_info.total)
```

`step` hands back a `RewardInfo`, not a bare number. The scalar is
`reward_info.total`, and `reward_info.components` breaks it down per term.

`n_steps` on the action is how many 0.2 h solver steps one agent step covers.
At 25 the agent decides every 5 hours, which is 46 decisions per batch.

Two action modes. In `setpoint` mode the agent sets feed rates and PID targets,
and the controllers do the rest; any field left as `None` falls back to the
recipe. In `direct` mode the agent drives acid, base, cooling and heating
itself, and the PID loops are bypassed.

Rewards are plain functions. Write your own:

```python
from penicillinx.env.schemas import RewardInfo

def my_reward(obs, prev_obs=None, action=None):
    if prev_obs is None:
        return RewardInfo(total=0.0, components={})
    gain = obs.penicillin * obs.volume - prev_obs.penicillin * prev_obs.volume
    cost = 0.01 * ((action.fs_feed_rate or 0.0) if action else 0.0)
    return RewardInfo(total=gain - cost,
                      components={"yield": gain, "feed_cost": cost})
```

The loop is Gym-shaped, but this is not a Gymnasium subclass and it carries no
Gymnasium dependency. `reset()` returns an observation, not a tuple.

## Install

```bash
git clone https://github.com/omarbay/PenicillinX.git
cd PenicillinX
pip install -e .
```

Python 3.10 or newer. For the test suite and the linters:

```bash
pip install -e ".[dev]"
```

## Precision

The simulator runs in float32 by default. Both precisions reproduce the
reference trajectories, so titre and biomass come out the same either way.
Float64 tracks the reference more closely on dissolved oxygen and on the
controller outputs, because cooling and heating switch on a deadband and
float32 shifts those switches by a timestep. For training or for yield,
float32 costs you nothing that matters.

```bash
PENICILLINX_PRECISION=float64 python your_script.py
```

## What is in the box

| Where | What |
|---|---|
| `penicillinx.sim` | The 33-state ODE model, solver, controllers, faults, disturbances |
| `penicillinx.env` | `FermentationEnv`, observations, actions, reward functions |
| `penicillinx.sim.sensors` | Raman spectroscopy simulation and a PLS soft sensor |
| `tests/` | 38 test modules, plus recorded reference trajectories |
| `benchmarks/` | `vmap` scaling benchmark |
| `demos/` | Two runnable scripts |

## Built on

- [JAX](https://github.com/jax-ml/jax) for compilation, `vmap` and autodiff
- [Diffrax](https://github.com/patrick-kidger/diffrax) for the Dopri5 solver
- [Equinox](https://github.com/patrick-kidger/equinox) for the module system
- [jaxtyping](https://github.com/patrick-kidger/jaxtyping) for shape and dtype annotations
- [NumPy](https://github.com/numpy/numpy) and [SciPy](https://github.com/scipy/scipy)
- [pytest](https://github.com/pytest-dev/pytest) and [Hypothesis](https://github.com/HypothesisWorks/hypothesis)
