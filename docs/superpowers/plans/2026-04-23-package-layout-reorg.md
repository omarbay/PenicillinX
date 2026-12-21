# Package layout reorganization — implementation plan

Status: Ready for execution
Date: 2026-04-23
Related spec: [2026-04-22-package-layout-reorg-design.md](../specs/2026-04-22-package-layout-reorg-design.md)

## Baseline verification

**Test baseline confirmed (2026-04-23, main branch):**
- `test_basic.py` + `test_core_functions.py`: 100 passed in 15.60s
- Baseline imports work: `indpensim.api` and `orchestrator.env` both import cleanly
- Worktree is clean; no uncommitted changes

The full test suite will be run after the refactor is complete (Task 12).

## 12-step execution plan

This single-PR refactor has 12 discrete commits, each reviewable and reversible.

### Task 1: Verify baseline tests green [✓ DONE]
- Run full test subset to confirm green baseline
- Baseline: 100 tests pass, imports work
- Commit the plan doc ← **this file**

### Task 2: Delete rl-control/
```bash
git rm -r "rl-control"
git commit -m "chore: remove rl-control (untracked research code, pre-existing PR decision)"
```
Rationale: `rl-control/` is untracked and unrelated; user confirmed deletion is acceptable.

### Task 3: Scaffold src/penicillin_gym/
Create empty subpackage structure with `__init__.py` stubs:
```
src/
├── penicillin_gym/
│   ├── __init__.py          (will re-export key symbols)
│   ├── sim/
│   │   ├── __init__.py
│   │   ├── core/
│   │   │   ├── __init__.py
│   │   ├── control/
│   │   │   ├── __init__.py
│   │   ├── sensors/
│   │   │   ├── __init__.py
│   │   └── disturbances/
│   │       ├── __init__.py
│   ├── env/
│   │   └── __init__.py
│   └── mcp/
│       └── __init__.py
```

### Task 4: Move sim/ (indpensim → penicillin_gym/sim)
```bash
git mv "Python conversion/indpensim" src/penicillin_gym/sim
git mv src/penicillin_gym/sim/analytics src/penicillin_gym/sim/sensors
```
Rationale: Rename `analytics/` → `sensors/` (reflects soft-sensor domain terminology, avoids clash with env-level batch analytics).

### Task 5: Move env/ files
```bash
git mv "Python conversion/orchestrator/env.py" src/penicillin_gym/env/gym.py
git mv "Python conversion/orchestrator/schemas.py" src/penicillin_gym/env/schemas.py
git mv "Python conversion/orchestrator/rewards.py" src/penicillin_gym/env/rewards.py
git mv "Python conversion/orchestrator/services/economics.py" src/penicillin_gym/env/economics.py
git mv "Python conversion/orchestrator/services/harvest.py" src/penicillin_gym/env/harvest.py
git mv "Python conversion/orchestrator/services/analytics.py" src/penicillin_gym/env/analysis.py
git mv "Python conversion/orchestrator/services/base.py" src/penicillin_gym/env/_base.py
```
Rationale: Consolidate all environment logic and domain utilities under `env/`. Renaming `env.py` → `gym.py` prevents `penicillin_gym.env.env` redundancy.

### Task 6: Move mcp/ files
```bash
git mv "Python conversion/orchestrator/services/formatting.py" src/penicillin_gym/mcp/formatting.py
git mv "Python conversion/orchestrator/session.py" src/penicillin_gym/mcp/session.py
git mv "Python conversion/orchestrator/mcp_tools.py" src/penicillin_gym/mcp/__main__.py
git mv "Python conversion/orchestrator/tools/"* src/penicillin_gym/mcp/
```
Rationale: Consolidate all MCP server and tool code. `__main__.py` enables `python -m penicillin_gym.mcp`.

### Task 7: Move dev directories
```bash
git mv "Python conversion/tests" tests
git mv "Python conversion/benchmarks" benchmarks
git mv "Python conversion/demos" demos
git mv "Python conversion/scripts" scripts
# Fold utils/ into scripts/
cp "Python conversion/utils/"* scripts/
git rm -r "Python conversion/utils"
```
Rationale: All dev directories move to repo root. `utils/` is eliminated (its three files are dev-analysis scripts, same category as `scripts/`).

### Task 8: Bulk import rewrites (sed)
Mechanical import rewriting across the moved code tree. Patterns (in order):

1. `from indpensim.analytics.` → `from penicillin_gym.sim.sensors.`
2. `from indpensim.` → `from penicillin_gym.sim.`
3. `from orchestrator.services.economics` → `from penicillin_gym.env.economics`
4. `from orchestrator.services.harvest` → `from penicillin_gym.env.harvest`
5. `from orchestrator.services.analytics` → `from penicillin_gym.env.analysis`
6. `from orchestrator.services.base` → `from penicillin_gym.env._base`
7. `from orchestrator.services.formatting` → `from penicillin_gym.mcp.formatting`
8. `from orchestrator.session` → `from penicillin_gym.mcp.session`
9. `from orchestrator.tools.` → `from penicillin_gym.mcp.`
10. `from orchestrator.mcp_tools` → `from penicillin_gym.mcp`
11. `from orchestrator.env` → `from penicillin_gym.env.gym`
12. `from orchestrator.schemas` → `from penicillin_gym.env.schemas`
13. `from orchestrator.rewards` → `from penicillin_gym.env.rewards`

Files to rewrite: `src/`, `tests/`, `scripts/`, `demos/`, `benchmarks/`.

### Task 9: Fix orchestrator.services imports (targeted)
Targeted hand-fixes for edge cases that bulk sed cannot handle:
- Star imports: `from orchestrator.services import *`
- Dynamic imports: `importlib.import_module("orchestrator.services." + name)`
- Docstring examples or comments referencing old paths

Verification: `python -c "from penicillin_gym.env import *"` for each affected module.

### Task 10: Write new __init__.py files
Populate `__init__.py` stubs with public re-exports:

**`src/penicillin_gym/__init__.py`** — top-level convenience exports:
```python
from penicillin_gym.sim.api import simulate_batch, BatchResult, SimulationConfig
from penicillin_gym.env.gym import FermentationEnv
from penicillin_gym.env.schemas import Observation, Action, RewardInfo
from penicillin_gym.env.rewards import no_reward, penicillin_yield_reward

__all__ = [
    "FermentationEnv",
    "simulate_batch",
    "BatchResult",
    "SimulationConfig",
    "Observation",
    "Action",
    "RewardInfo",
    "no_reward",
    "penicillin_yield_reward",
]
```

**`src/penicillin_gym/sim/__init__.py`** — re-export from sim.api:
```python
from penicillin_gym.sim.api import simulate_batch, BatchResult, SimulationConfig, create_stepper, step_simulation

__all__ = ["simulate_batch", "BatchResult", "SimulationConfig", "create_stepper", "step_simulation"]
```

**`src/penicillin_gym/env/__init__.py`** — re-export from submodules:
```python
from penicillin_gym.env.gym import FermentationEnv
from penicillin_gym.env.schemas import Observation, Action, RewardInfo
from penicillin_gym.env.rewards import no_reward, penicillin_yield_reward

__all__ = [
    "FermentationEnv",
    "Observation",
    "Action",
    "RewardInfo",
    "no_reward",
    "penicillin_yield_reward",
]
```

**`src/penicillin_gym/mcp/__init__.py`** — trigger @mcp.tool() registration:
```python
from penicillin_gym.mcp import (
    lifecycle,
    observation,
    control,
    recipe,
    snapshots,
    faults,
    analysis,
    experiment,
)

__all__ = [
    "lifecycle",
    "observation",
    "control",
    "recipe",
    "snapshots",
    "faults",
    "analysis",
    "experiment",
]
```

Subpackage `__init__.py` files for `sim/core/`, `sim/control/`, `sim/sensors/`, `sim/disturbances/` — leave empty or minimal (no public re-exports yet; internal boundaries only).

### Task 11: Update pyproject.toml
```toml
[project]
name = "penicillin-gym"          # was "indpensim"
description = "Differentiable JAX bioreactor simulator and RL gym for industrial penicillin fermentation"

[project.optional-dependencies]
mcp = ["mcp>=1.0.0"]
# Remove [orchestrator] extra (was duplicate of [mcp])

[tool.setuptools.packages.find]
where   = ["src"]                # was ["Python conversion"]
include = ["penicillin_gym*"]    # was ["indpensim*", "orchestrator*"]

[tool.pytest.ini_options]
testpaths  = ["tests"]           # was ["Python conversion/tests"]
pythonpath = ["src"]             # was ["Python conversion"]
```

Version stays at `0.1.0` (pre-release). No console script entry point.

### Task 12: Delete Python conversion/ and run full test suite
```bash
git rm -r "Python conversion"
git commit -m "chore: remove Python conversion/ (now empty; package moved to src/)"
```

Then run the full test suite:
```bash
pytest -v
```

All tests must pass: ~358 passed, 1 skipped, 2 xfailed, 2 collection errors (pre-existing; `mcp` not installed).

## Risk mitigation

**Import rewrite regressions:** The test suite has ~20 files covering core behavior. Failing imports surface as `ModuleNotFoundError` during test collection—loud and immediate. Mitigation: run tests after each major rewrite task.

**File move safety:** Using `git mv` instead of manual copy/delete preserves git history and blame.

**Sed safety:** Test files before and after bulk rewrites with a quick syntax check (`python -m py_compile`).

## Post-merge follow-ups

1. Add `import-linter` to CI to enforce one-way dependency rules.
2. When a second transport (REST) is added, extract `session.py` and `formatting.py` to a shared location.
3. CI: Add a build verification step (`python -m build`).

## Success criteria

- All 100+ tests pass.
- No `ModuleNotFoundError` or import failures.
- `penicillin_gym` package installs cleanly from `src/`.
- `python -m penicillin_gym.mcp` launches without import errors.
- Top-level imports work: `from penicillin_gym import FermentationEnv, simulate_batch`.
- `git log --oneline` shows 12 clean, reviewable commits.
