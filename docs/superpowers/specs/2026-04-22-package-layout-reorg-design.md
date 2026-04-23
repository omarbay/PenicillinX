# Package layout reorganization — design spec

Status: Proposed
Date: 2026-04-22
Author: ahmedsamirio

## Problem

The Python code under `Python conversion/` has grown into two packages (`indpensim`, `orchestrator`) with overlapping concerns, ambiguous module names, and a directory name that predates the project identity (`penicillin-gym`). Specific issues:

1. The outer directory is literally `Python conversion/` — a space-containing path that reflects this code's MATLAB-port origin, not what it now is.
2. The installed package is named `indpensim` while the repo is `penicillin-gym` — a mismatch.
3. `orchestrator/` mixes three distinct concerns: the gym environment, MCP server/tools, and protocol-agnostic "services" (economics, harvest, analytics, formatting).
4. Name collision: `indpensim/analytics/` (soft sensors: Raman, PLS) vs. `orchestrator/services/analytics.py` (batch reporting).
5. `rl-control/` is an untracked, unrelated research subproject sitting inside the package directory.

We want a layout where the product name matches the repo name, subpackage boundaries are explicit and one-way, and unrelated research code lives outside the package.

## Non-goals

- No behavior changes. This is a rename/move-only refactor. All tests must pass unchanged (modulo import paths).
- No API redesign. `FermentationEnv`, `simulate_batch`, `Observation`, `Action`, etc. keep their signatures.
- No automated import-boundary linting (e.g. `import-linter`). Conventions are enforced by review for now.
- No compatibility shims (`indpensim` / `orchestrator` aliases). Clean break.
- `rl-control/` is deleted (untracked; user confirmed).

## Target layout

```
penicillin-gym/
├── src/
│   └── penicillin_gym/
│       ├── __init__.py                     # re-exports FermentationEnv, simulate_batch, schemas
│       ├── sim/                            # pure JAX simulator (ex-indpensim)
│       │   ├── __init__.py                 # re-exports from sim.api
│       │   ├── api.py
│       │   ├── simulation.py
│       │   ├── constants.py
│       │   ├── core/                       # chemistry, ode, parameters, solver, types
│       │   ├── control/                    # pid, sbc, faults
│       │   ├── sensors/                    # RENAMED from analytics/ (pls, raman soft sensors)
│       │   └── disturbances/
│       ├── env/                            # gym wrapper + schemas + rewards + domain logic
│       │   ├── __init__.py                 # re-exports FermentationEnv, Observation, Action, rewards
│       │   ├── gym.py                      # ex-orchestrator/env.py — FermentationEnv
│       │   ├── schemas.py                  # Observation, Action, RewardInfo
│       │   ├── rewards.py                  # reward functions
│       │   ├── economics.py                # ex-orchestrator/services/economics.py
│       │   ├── harvest.py                  # ex-orchestrator/services/harvest.py
│       │   ├── analysis.py                 # ex-orchestrator/services/analytics.py
│       │   └── _base.py                    # ex-orchestrator/services/base.py (internal helper)
│       └── mcp/                            # MCP server — optional extra [mcp]
│           ├── __init__.py
│           ├── __main__.py                 # ex-orchestrator/mcp_tools.py (python -m entry)
│           ├── _server.py
│           ├── _helpers.py
│           ├── session.py                  # protocol session manager (lives here until 2nd transport ships)
│           ├── formatting.py               # response formatting (lives here until 2nd transport ships)
│           ├── lifecycle.py
│           ├── observation.py
│           ├── control.py
│           ├── experiment.py
│           ├── recipe.py
│           ├── snapshots.py
│           ├── faults.py
│           └── analysis.py                 # MCP reporting handler (ex-tools/analysis.py)
├── tests/                                  # moved up from Python conversion/tests
├── scripts/                                # moved up; absorbs utils/ content
├── benchmarks/                             # moved up
├── demos/                                  # moved up
├── docs/
├── IndPenSim_V2.01/                        # unchanged
├── pyproject.toml
├── requirements.txt
└── README.md
```

`Python conversion/` directory is removed entirely. `rl-control/` is deleted.

## Subpackage responsibilities

### `sim/`

Pure JAX simulator. Zero imports from `env/` or `mcp/`. Standalone-usable for non-RL consumers (scripts, benchmarks, notebooks, external research).

Public API: `penicillin_gym.sim.api` — `simulate_batch`, `BatchResult`, `SimulationConfig`, `create_stepper`, `step_simulation`, etc. Same surface as today's `indpensim.api`.

The `analytics/ → sensors/` rename reflects what that subpackage actually contains: virtual soft-sensor models (Raman spectrum simulation, PLS concentration prediction). "Soft sensor" is the bioprocess-engineering term of art, and it avoids clashing with the batch-analysis code in `env/` and the MCP reporting handler.

### `env/`

Gym-style environment plus the domain logic that makes reward shaping and batch analysis possible.

- `gym.py` holds `FermentationEnv`. (Renamed from `env.py` to avoid `penicillin_gym.env.env.FermentationEnv`.)
- `schemas.py`, `rewards.py` — the agent-facing contract.
- `economics.py`, `harvest.py`, `analysis.py` — domain logic that both RL rewards and MCP analytics consume. Moved here (not a separate `analysis/` subpackage) because they already depend on env types and `FermentationEnv`; a separate subpackage would be a speculative boundary.
- `_base.py` — internal helper class for the three domain modules (leading underscore signals non-public).

Imports from `sim/` go through `sim.api` only. No reaching into `sim.core`, `sim.control`, etc. This is the rule today's `orchestrator/env.py` already follows.

### `mcp/`

MCP server and tool handlers. Imports from `env/` (public) and optionally from `sim.api`. Never from sim internals.

Launched as `python -m penicillin_gym.mcp`. The MCP SDK dependency is only required when the `[mcp]` extra is installed.

`session.py` and `formatting.py` currently live here even though their docstrings mention future REST-API reuse. If/when a second transport ships, extract them at that point — avoiding premature abstraction.

## Dependency graph

```
sim  ←  env  ←  mcp
```

- `sim/` depends on nothing in the package.
- `env/` depends on `sim.api` (only).
- `mcp/` depends on `env/` (public re-exports) and may use `sim.api`.
- `env/` never imports from `mcp/`. One-way only.

Enforcement: convention + code review. If violations creep in, add `import-linter` later.

## Top-level re-exports

`src/penicillin_gym/__init__.py` exposes the 80% use case:

```python
from penicillin_gym.sim.api import simulate_batch, BatchResult, SimulationConfig
from penicillin_gym.env.gym import FermentationEnv
from penicillin_gym.env.schemas import Observation, Action, RewardInfo
from penicillin_gym.env.rewards import no_reward, penicillin_yield_reward
```

So users can write either:

```python
from penicillin_gym import FermentationEnv, simulate_batch            # convenient
from penicillin_gym.sim import simulate_batch                         # explicit, sim-only
from penicillin_gym.env import FermentationEnv                        # explicit, env-only
```

Subpackage `__init__.py` files:

- `sim/__init__.py` — re-exports from `sim.api`.
- `env/__init__.py` — re-exports `FermentationEnv`, `Observation`, `Action`, `RewardInfo`, `no_reward`, `penicillin_yield_reward`.
- `mcp/__init__.py` — imports the tool modules (`lifecycle`, `observation`, `control`, `recipe`, `snapshots`, `faults`, `analysis`, `experiment`) to trigger `@mcp.tool()` decorator registration with the shared FastMCP instance. Preserves the behavior of the current `orchestrator/tools/__init__.py`.

## `pyproject.toml` changes

```toml
[project]
name = "penicillin-gym"                          # was "indpensim"
description = "Differentiable JAX bioreactor simulator and RL gym for industrial penicillin fermentation"

[project.optional-dependencies]
mcp = ["mcp>=1.0.0"]
# [orchestrator] extra is removed (was a duplicate of [mcp]).

[tool.setuptools.packages.find]
where   = ["src"]                                # was ["Python conversion"]
include = ["penicillin_gym*"]                    # was ["indpensim*", "orchestrator*"]

[tool.pytest.ini_options]
testpaths  = ["tests"]                           # was ["Python conversion/tests"]
pythonpath = ["src"]                             # was ["Python conversion"]
```

No console script entry. The MCP server is launched as `python -m penicillin_gym.mcp`.

## Dev directories

All five move up from `Python conversion/` to the repo root:

| Current                             | Target       |
|-------------------------------------|--------------|
| `Python conversion/tests/`          | `tests/`     |
| `Python conversion/benchmarks/`     | `benchmarks/`|
| `Python conversion/demos/`          | `demos/`     |
| `Python conversion/scripts/`        | `scripts/`   |
| `Python conversion/utils/`          | folded into `scripts/` |

`utils/` is eliminated — its three files (`analyze_do2_terms.py`, `check_derivatives.py`, `compare_trajectories.py`) are dev-analysis scripts, same category as the existing `scripts/` contents. One directory for one-off dev Python is clearer than two.

After the fold, `scripts/` contains a mix of Python dev scripts, MATLAB/Octave `.m` reference files, and `.mat` data fixtures. File extensions disambiguate.

## Migration plan

Single PR for the full reorganization. Commits scoped so each step is reviewable.

1. **Delete `rl-control/`.** Untracked; user confirmed.
2. **Create `src/penicillin_gym/` scaffolding.** Empty subpackage directories with `__init__.py` stubs.
3. **Move files with `git mv`** (preserves history / `git blame`). One commit per subpackage move:
   - `git mv "Python conversion/indpensim" src/penicillin_gym/sim`
   - `git mv src/penicillin_gym/sim/analytics src/penicillin_gym/sim/sensors`
   - `git mv "Python conversion/orchestrator/env.py" src/penicillin_gym/env/gym.py`
   - `git mv "Python conversion/orchestrator/schemas.py" src/penicillin_gym/env/schemas.py`
   - `git mv "Python conversion/orchestrator/rewards.py" src/penicillin_gym/env/rewards.py`
   - `git mv "Python conversion/orchestrator/services/economics.py" src/penicillin_gym/env/economics.py`
   - `git mv "Python conversion/orchestrator/services/harvest.py" src/penicillin_gym/env/harvest.py`
   - `git mv "Python conversion/orchestrator/services/analytics.py" src/penicillin_gym/env/analysis.py`
   - `git mv "Python conversion/orchestrator/services/base.py" src/penicillin_gym/env/_base.py`
   - `git mv "Python conversion/orchestrator/services/formatting.py" src/penicillin_gym/mcp/formatting.py`
   - `git mv "Python conversion/orchestrator/session.py" src/penicillin_gym/mcp/session.py`
   - `git mv "Python conversion/orchestrator/mcp_tools.py" src/penicillin_gym/mcp/__main__.py`
   - `git mv "Python conversion/orchestrator/tools/"* src/penicillin_gym/mcp/`
4. **Rewrite imports.** Mechanical find/replace across the moved code, tests, demos, benchmarks, scripts:
   - `from indpensim.`  →  `from penicillin_gym.sim.`
   - `from indpensim.analytics.`  →  `from penicillin_gym.sim.sensors.`
   - `from orchestrator.env`  →  `from penicillin_gym.env.gym`
   - `from orchestrator.schemas`  →  `from penicillin_gym.env.schemas`
   - `from orchestrator.rewards`  →  `from penicillin_gym.env.rewards`
   - `from orchestrator.services.economics`  →  `from penicillin_gym.env.economics`
   - `from orchestrator.services.harvest`  →  `from penicillin_gym.env.harvest`
   - `from orchestrator.services.analytics`  →  `from penicillin_gym.env.analysis`
   - `from orchestrator.services.base`  →  `from penicillin_gym.env._base`
   - `from orchestrator.services.formatting`  →  `from penicillin_gym.mcp.formatting`
   - `from orchestrator.session`  →  `from penicillin_gym.mcp.session`
   - `from orchestrator.tools.`  →  `from penicillin_gym.mcp.`
   - `from orchestrator.mcp_tools`  →  `from penicillin_gym.mcp`
5. **Move dev directories.** `git mv` tests, scripts, demos, benchmarks up one level; fold `utils/` contents into `scripts/`.
6. **Update `pyproject.toml`** per the section above.
7. **Run full test suite** (`pytest`). All tests pass before the PR is considered ready.
8. **Delete `Python conversion/`** (now empty).

### Risks

The import-rewrite step (4) is where regressions will land. Mitigation: the test suite has ~20 files covering core behavior; failing imports surface as loud `ModuleNotFoundError`s immediately on `pytest` collection.

### Compatibility

No shims. `indpensim` and `orchestrator` names are removed entirely. Known consumers are all internal (tests, demos, scripts). External consumer `rl-control/` is being deleted. Version stays at `0.1.0` (pre-release).

## Out of scope (explicit)

- No changes to simulator physics, ODE solver, or parameters.
- No changes to the public function signatures of `simulate_batch`, `FermentationEnv`, etc.
- No redesign of the reward interface.
- No new MCP tools or changes to existing ones.
- No REST API (still a future maybe).
- No restructuring of `IndPenSim_V2.01/` MATLAB reference.

## Follow-ups (not in this PR)

- Consider adding `import-linter` to enforce the one-way dependency rules automatically.
- When a second transport (e.g. REST) is added, extract `session.py` and `formatting.py` to a shared location.
- Consider a CI step that runs `python -m build` to verify the src-layout package builds cleanly.
