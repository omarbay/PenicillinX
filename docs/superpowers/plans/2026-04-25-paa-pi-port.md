# PAA PI Port Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port the PAA (phenylacetic acid) PI controller from MATLAB IndPenSim into the JAX simulation, with paper-faithful defaults and explicit MATLAB-parity mode preserved as opt-in.

**Architecture:** Three new units — a stateless 3-point MA wrapper around the existing PLS predictor (`sim/sensors/pls.py`), a self-contained PAA PI controller module (`sim/control/paa_pi.py`), and rolling history buffers on `StepperState` (`sim/api.py`) — wired into `step_simulation` after a configurable hold-off. The generic `pid_controller` in `sim/control/pid.py` is reused unchanged.

**Tech Stack:** Python, JAX, equinox, jax.numpy, pytest. Existing patterns: `pid_controller`, `StepperState` rolling history (`pH_H_hist`, `T_hist`), constants block in `sim/constants.py`.

**Spec:** `docs/superpowers/specs/2026-04-25-paa-pi-port-design.md`

**Branch:** `refactor/package-layout-reorg` (bundled with the layout reorg PR per spec §7.1).

---

## File Map

| File | Action | Responsibility |
|---|---|---|
| `src/penicillin_gym/sim/constants.py` | Modify | Add `PAA_PI_*` defaults block |
| `src/penicillin_gym/sim/sensors/pls.py` | Modify | Add `pls_step_filtered` (stateless 3-point MA wrapper) |
| `src/penicillin_gym/sim/control/paa_pi.py` | Create | `PAAPIConfig`, `resolve_paa_config`, `compute_fpaa` |
| `src/penicillin_gym/sim/control/__init__.py` | Modify | Export new symbols |
| `src/penicillin_gym/sim/api.py` | Modify | Extend `StepperState` (PAA history + Raman state); wire Raman pipeline + PI into `step_simulation` |
| `tests/test_pls_filtered.py` | Create | Unit tests for `pls_step_filtered` |
| `tests/test_paa_pi.py` | Create | Unit tests for `resolve_paa_config` and `compute_fpaa` |
| `tests/test_paa_pi_integration.py` | Create | Integration + regression-fixture tests through `step_simulation` |
| `tests/fixtures/paa_pi/paper_mode_default.npz` | Create | Locked regression snapshot, paper-mode defaults |
| `tests/fixtures/paa_pi/matlab_parity.npz` | Create | Locked regression snapshot, MATLAB-parity mode |

---

## Conventions

- Run tests with: `uv run pytest <path>` from repo root.
- After every Task that includes a "Commit" step, the working tree must be clean and tests in the new files green.
- Each commit message follows the existing `feat(sim):` / `test(sim):` / `docs(sim):` style. See `git log --oneline -20` for examples.
- The "Why both modes" rationale block is the **canonical** version in spec §4. When a step says "include the canonical rationale block," copy it verbatim from the spec. Do not paraphrase or shorten.

---

## Task 1: Add `PAA_PI_*` constants block

**Files:**
- Modify: `src/penicillin_gym/sim/constants.py` (append at end)

- [ ] **Step 1: Append the constants block to `sim/constants.py`**

Append after the last existing constant block (after the `O2_UNIT_CONV` block at line ~335):

```python
# ---------------------------------------------------------------------------
# PAA PI controller defaults
# (MATLAB: fctrl_indpensim.m lines 400-440; Paper: Goldrick et al. 2019,
#  Section 5.1 "Control stage", line 297)
#
# Why both `"predicted"` and `"true"` are exposed:
#
# The paper (Goldrick et al. 2019, Section 5.1, "Control stage") is explicit
# that the PI loop's PV is the filtered Raman soft-sensor — that's the entire
# point of the PAT/QbD argument the paper makes. A real plant operator has no
# access to the true PAA state in real-time; the soft-sensor is what makes
# closed-loop control physically realizable. Therefore "predicted" is the
# default and is the correct mode for any RL training where the policy is
# meant to transfer to a real plant.
#
# However, the shipped MATLAB simulator (fctrl_indpensim.m:405-410) ships
# with PAA_err = PAA_sp - X.PAA.y(k-1) — i.e., error built from the true ODE
# state, not the soft-sensor. This appears to be a half-finished migration:
# the commented-out lines fctrl_indpensim.m:418-419 show the author was in
# the middle of switching to X.PAA_pred.y for the error too, paired with a
# D-input window at k-2/k-3/k-4 that is internally consistent with that
# older error indexing. The shipped code has the new error window (k-1, k-2)
# but the orphaned old D-window (k-2, k-3, k-4).
#
# Several published RL/control studies use the MATLAB simulator as-is. If
# they did not patch this line, their controllers had silent oracle access
# to the true PAA — meaning their reported policies may not transfer to a
# plant where only the soft-sensor is available. The "true" mode is
# preserved so we can:
#   1. Reproduce those studies bit-for-bit (within ODE/RNG tolerance) and
#      verify the discrepancy.
#   2. Run controlled ablations ("predicted" vs "true") to quantify the bias.
#
# Use "predicted" for any controller you intend to deploy. Use "true" only
# for replication studies.
# ---------------------------------------------------------------------------

PAA_PI_SETPOINT: float      = 1250.0    # mg/L  (paper Fig. 6C; MATLAB ships 1200)
PAA_PI_KP: float            = 0.1       #       (MATLAB fctrl_indpensim.m:437)
PAA_PI_TI: float            = 0.5       # h     (MATLAB fctrl_indpensim.m:437)
PAA_PI_TD: float            = 0.0       #       PI, not PID
PAA_PI_HOLDOFF_H: float     = 25.0      # h     (paper line 297; MATLAB ships 10h)
PAA_PI_FPAA_MIN: float      = 0.0       # L/h
PAA_PI_FPAA_MAX: float      = 150.0     # L/h
PAA_PI_D_DELAY_STEPS: int   = 1         #       Default to MATLAB indexing for off-script Td>0 experiments
```

- [ ] **Step 2: Verify the import surface**

Run: `uv run python -c "from penicillin_gym.sim.constants import PAA_PI_SETPOINT, PAA_PI_KP, PAA_PI_TI, PAA_PI_TD, PAA_PI_HOLDOFF_H, PAA_PI_FPAA_MIN, PAA_PI_FPAA_MAX, PAA_PI_D_DELAY_STEPS; print('ok')"`
Expected: `ok`

- [ ] **Step 3: Commit**

```bash
git add src/penicillin_gym/sim/constants.py
git commit -m "feat(sim): add PAA_PI_* defaults block to constants.py"
```

---

## Task 2: Add `pls_step_filtered` (3-point MA wrapper)

**Files:**
- Modify: `src/penicillin_gym/sim/sensors/pls.py` (append at end)
- Test: `tests/test_pls_filtered.py` (new)

- [ ] **Step 1: Write the failing test**

Create `tests/test_pls_filtered.py`:

```python
"""Unit tests for pls_step_filtered (3-point moving average wrapper)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from penicillin_gym.sim.sensors.pls import pls_step, pls_step_filtered


def _arbitrary_spectrum(seed: int = 0) -> jnp.ndarray:
    rng = np.random.default_rng(seed)
    return jnp.asarray(rng.normal(size=(2200,)), dtype=jnp.float64)


class TestPlsStepFiltered:
    def test_warmup_returns_raw_when_k_le_20(self):
        spec = _arbitrary_spectrum(0)
        raw = float(pls_step(spec))
        # prev_filtered should be ignored when k <= 20
        out = float(pls_step_filtered(spec, prev_filtered=(999.0, -999.0), k=20))
        assert out == pytest.approx(raw, rel=1e-12)

    def test_warmup_returns_raw_when_k_lt_20(self):
        spec = _arbitrary_spectrum(1)
        raw = float(pls_step(spec))
        out = float(pls_step_filtered(spec, prev_filtered=(50.0, 100.0), k=5))
        assert out == pytest.approx(raw, rel=1e-12)

    def test_filtered_is_three_point_average_when_k_gt_20(self):
        spec = _arbitrary_spectrum(2)
        raw = float(pls_step(spec))
        prev = (200.0, 100.0)
        out = float(pls_step_filtered(spec, prev_filtered=prev, k=21))
        assert out == pytest.approx((raw + prev[0] + prev[1]) / 3.0, rel=1e-12)

    def test_filtered_uses_prev_filtered_not_raw(self):
        # If the wrapper accidentally averaged with raw values, this would catch it.
        spec = _arbitrary_spectrum(3)
        raw = float(pls_step(spec))
        prev = (raw + 500.0, raw - 500.0)
        out = float(pls_step_filtered(spec, prev_filtered=prev, k=100))
        # mean of (raw, raw+500, raw-500) = raw exactly
        assert out == pytest.approx(raw, abs=1e-9)

    def test_jit_compiles(self):
        # k must be a static int for the jnp.where boundary to work cleanly.
        @jax.jit
        def call(spec, prev0, prev1):
            return pls_step_filtered(spec, prev_filtered=(prev0, prev1), k=42)

        spec = _arbitrary_spectrum(4)
        out = float(call(spec, jnp.float64(10.0), jnp.float64(20.0)))
        raw = float(pls_step(spec))
        assert out == pytest.approx((raw + 10.0 + 20.0) / 3.0, rel=1e-12)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_pls_filtered.py -v`
Expected: FAIL with `ImportError: cannot import name 'pls_step_filtered' from 'penicillin_gym.sim.sensors.pls'`

- [ ] **Step 3: Implement `pls_step_filtered`**

Append to `src/penicillin_gym/sim/sensors/pls.py`:

```python
def pls_step_filtered(
    spectrum: Float[Array, "2200"],
    prev_filtered: tuple[float, float],
    k: int,
) -> Float[Array, ""]:
    """PLS prediction with 3-point moving average (paper Section 5.1).

    Stepper-side equivalent of the inline filter at simulation.py:335 in the
    scan path. Matches MATLAB Substrate_prediction.m:13-15:
        if j > 20:
            X.PAA_pred.y(j) = (X.PAA_pred.y(j-1) + X.PAA_pred.y(j-2) + X.PAA_pred.y(j)) / 3
    The `j > 20` gate is a warm-up window: averaging requires two prior filtered samples.

    Args:
        spectrum: Raman spectrum at step k, shape (2200,).
        prev_filtered: (filtered[k-1], filtered[k-2]). When k <= 20 these are ignored.
        k: Current step (1-indexed, matching the rest of the simulator).

    Returns:
        Filtered PAA prediction (scalar).
    """
    raw = pls_step(spectrum)
    return jnp.where(
        k > 20,
        (raw + prev_filtered[0] + prev_filtered[1]) / 3.0,
        raw,
    )
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_pls_filtered.py -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/penicillin_gym/sim/sensors/pls.py tests/test_pls_filtered.py
git commit -m "feat(sim): add pls_step_filtered (3-point MA wrapper for stepper path)"
```

---

## Task 3: Create `paa_pi.py` — `PAAPIConfig` and `resolve_paa_config`

**Files:**
- Create: `src/penicillin_gym/sim/control/paa_pi.py`
- Test: `tests/test_paa_pi.py` (new)

- [ ] **Step 1: Write the failing test for `resolve_paa_config`**

Create `tests/test_paa_pi.py`:

```python
"""Unit tests for the PAA PI controller (paa_pi.py)."""
import jax
import pytest

jax.config.update("jax_enable_x64", True)

from penicillin_gym.sim.constants import (
    PAA_PI_SETPOINT, PAA_PI_KP, PAA_PI_TI, PAA_PI_TD, PAA_PI_HOLDOFF_H,
    PAA_PI_FPAA_MIN, PAA_PI_FPAA_MAX, PAA_PI_D_DELAY_STEPS,
)
from penicillin_gym.sim.control.paa_pi import (
    PAAPIConfig,
    resolve_paa_config,
    compute_fpaa,
)


# --------------------------- resolve_paa_config ---------------------------


class TestResolvePaaConfig:
    def test_all_none_uses_constants(self):
        cfg = resolve_paa_config()
        assert cfg.setpoint == PAA_PI_SETPOINT
        assert cfg.kp == PAA_PI_KP
        assert cfg.ti == PAA_PI_TI
        assert cfg.td == PAA_PI_TD
        assert cfg.holdoff_h == PAA_PI_HOLDOFF_H
        assert cfg.fpaa_min == PAA_PI_FPAA_MIN
        assert cfg.fpaa_max == PAA_PI_FPAA_MAX
        assert cfg.error_source == "predicted"
        assert cfg.d_source == "predicted"
        assert cfg.d_delay_steps == PAA_PI_D_DELAY_STEPS

    def test_explicit_values_pass_through(self):
        cfg = resolve_paa_config(
            setpoint=900.0, kp=0.5, ti=1.0, td=0.1, holdoff_h=10.0,
            error_source="true", d_source="true", d_delay_steps=0,
        )
        assert cfg.setpoint == 900.0
        assert cfg.kp == 0.5
        assert cfg.ti == 1.0
        assert cfg.td == 0.1
        assert cfg.holdoff_h == 10.0
        assert cfg.error_source == "true"
        assert cfg.d_source == "true"
        assert cfg.d_delay_steps == 0

    def test_invalid_error_source_raises(self):
        with pytest.raises(ValueError, match="paa_error_source"):
            resolve_paa_config(error_source="oracle")  # type: ignore[arg-type]

    def test_invalid_d_source_raises(self):
        with pytest.raises(ValueError, match="paa_d_source"):
            resolve_paa_config(d_source="filtered")  # type: ignore[arg-type]

    def test_d_delay_steps_out_of_range_raises(self):
        with pytest.raises(ValueError, match="paa_d_delay_steps"):
            resolve_paa_config(d_delay_steps=2)
        with pytest.raises(ValueError, match="paa_d_delay_steps"):
            resolve_paa_config(d_delay_steps=-1)
```

- [ ] **Step 2: Run test to verify it fails**

Run: `uv run pytest tests/test_paa_pi.py -v`
Expected: FAIL with `ModuleNotFoundError: No module named 'penicillin_gym.sim.control.paa_pi'`

- [ ] **Step 3: Implement `paa_pi.py` (config layer only — `compute_fpaa` follows in next task)**

Create `src/penicillin_gym/sim/control/paa_pi.py`:

```python
"""PAA PI controller with paper-faithful and MATLAB-parity modes.

Wraps the generic pid_controller (control/pid.py) with PAA-specific logic:
hold-off period, error/D source switching, default gain resolution.

Why both `"predicted"` and `"true"` are exposed:

The paper (Goldrick et al. 2019, Section 5.1, "Control stage") is explicit
that the PI loop's PV is the filtered Raman soft-sensor — that's the entire
point of the PAT/QbD argument the paper makes. A real plant operator has no
access to the true PAA state in real-time; the soft-sensor is what makes
closed-loop control physically realizable. Therefore "predicted" is the
default and is the correct mode for any RL training where the policy is
meant to transfer to a real plant.

However, the shipped MATLAB simulator (fctrl_indpensim.m:405-410) ships with
PAA_err = PAA_sp - X.PAA.y(k-1) — i.e., error built from the true ODE state,
not the soft-sensor. This appears to be a half-finished migration: the
commented-out lines fctrl_indpensim.m:418-419 show the author was in the
middle of switching to X.PAA_pred.y for the error too, paired with a
D-input window at k-2/k-3/k-4 that is internally consistent with that older
error indexing. The shipped code has the new error window (k-1, k-2) but
the orphaned old D-window (k-2, k-3, k-4).

Several published RL/control studies use the MATLAB simulator as-is. If
they did not patch this line, their controllers had silent oracle access
to the true PAA — meaning their reported policies may not transfer to a
plant where only the soft-sensor is available. The "true" mode is preserved
so we can:
  1. Reproduce those studies bit-for-bit (within ODE/RNG tolerance) and
     verify the discrepancy.
  2. Run controlled ablations ("predicted" vs "true") to quantify the bias.

`paa_d_source` and `paa_d_delay_steps` are exposed for the same reason: any
study that enabled Td>0 could have inherited the MATLAB's hybrid wiring or
modified it.

Use "predicted" for any controller you intend to deploy. Use "true" only
for replication studies.
"""
from __future__ import annotations

from typing import Literal, NamedTuple

import jax.numpy as jnp

from penicillin_gym.sim.control.pid import pid_controller
from penicillin_gym.sim.constants import (
    PAA_PI_SETPOINT,
    PAA_PI_KP,
    PAA_PI_TI,
    PAA_PI_TD,
    PAA_PI_HOLDOFF_H,
    PAA_PI_FPAA_MIN,
    PAA_PI_FPAA_MAX,
    PAA_PI_D_DELAY_STEPS,
)


class PAAPIConfig(NamedTuple):
    setpoint: float
    kp: float
    ti: float
    td: float
    holdoff_h: float
    fpaa_min: float
    fpaa_max: float
    error_source: Literal["predicted", "true"]
    d_source: Literal["predicted", "true"]
    d_delay_steps: int


def resolve_paa_config(
    *,
    setpoint: float | None = None,
    kp: float | None = None,
    ti: float | None = None,
    td: float | None = None,
    holdoff_h: float | None = None,
    error_source: Literal["predicted", "true"] | None = None,
    d_source: Literal["predicted", "true"] | None = None,
    d_delay_steps: int | None = None,
) -> PAAPIConfig:
    """Resolve None → constant. Single source of priority logic for PAA knobs.

    Validation: error_source and d_source must be in {"predicted", "true"};
    d_delay_steps must be in {0, 1}. Other values raise ValueError.
    """
    es = "predicted" if error_source is None else error_source
    ds = "predicted" if d_source is None else d_source
    dd = PAA_PI_D_DELAY_STEPS if d_delay_steps is None else d_delay_steps

    if es not in ("predicted", "true"):
        raise ValueError(
            f"paa_error_source must be 'predicted' or 'true', got {es!r}"
        )
    if ds not in ("predicted", "true"):
        raise ValueError(
            f"paa_d_source must be 'predicted' or 'true', got {ds!r}"
        )
    if dd not in (0, 1):
        raise ValueError(f"paa_d_delay_steps must be 0 or 1, got {dd!r}")

    return PAAPIConfig(
        setpoint=PAA_PI_SETPOINT if setpoint is None else setpoint,
        kp=PAA_PI_KP if kp is None else kp,
        ti=PAA_PI_TI if ti is None else ti,
        td=PAA_PI_TD if td is None else td,
        holdoff_h=PAA_PI_HOLDOFF_H if holdoff_h is None else holdoff_h,
        fpaa_min=PAA_PI_FPAA_MIN,
        fpaa_max=PAA_PI_FPAA_MAX,
        error_source=es,
        d_source=ds,
        d_delay_steps=dd,
    )


# compute_fpaa is added in Task 4.
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_paa_pi.py::TestResolvePaaConfig -v`
Expected: 5 passed

- [ ] **Step 5: Commit**

```bash
git add src/penicillin_gym/sim/control/paa_pi.py tests/test_paa_pi.py
git commit -m "feat(sim): add PAAPIConfig and resolve_paa_config"
```

---

## Task 4: Implement `compute_fpaa`

**Files:**
- Modify: `src/penicillin_gym/sim/control/paa_pi.py` (add `compute_fpaa`)
- Modify: `tests/test_paa_pi.py` (add `TestComputeFpaa`)

- [ ] **Step 1: Write failing tests**

Append to `tests/test_paa_pi.py`:

```python
# --------------------------- compute_fpaa ---------------------------


# A history tuple is (k-1, k-2, k-3, k-4); slot 0 is most recent.
# Helper: histories at the setpoint produce zero error and stationary D.
def _hist_at(value: float):
    return (value, value, value, value)


class TestComputeFpaa:
    def _base_config(self, **overrides):
        kwargs = dict(
            setpoint=1250.0, kp=0.1, ti=0.5, td=0.0, holdoff_h=25.0,
            error_source="predicted", d_source="predicted", d_delay_steps=1,
        )
        kwargs.update(overrides)
        return resolve_paa_config(**kwargs)

    def test_holdoff_returns_sbc(self):
        cfg = self._base_config()
        out = compute_fpaa(
            t_now=10.0, h=0.2, fpaa_sbc=5.0, fpaa_prev=4.0,
            paa_pred_hist=_hist_at(1100.0), paa_true_hist=_hist_at(1100.0),
            config=cfg,
        )
        assert out == 5.0

    def test_activates_at_holdoff_boundary(self):
        cfg = self._base_config()
        # At t_now == holdoff_h the PI is active (the >= boundary).
        out = compute_fpaa(
            t_now=25.0, h=0.2, fpaa_sbc=5.0, fpaa_prev=4.0,
            paa_pred_hist=_hist_at(1250.0), paa_true_hist=_hist_at(1250.0),
            config=cfg,
        )
        # Steady state at the setpoint: error=0, prev_error=0 → u = u_prev.
        assert out == pytest.approx(4.0, abs=1e-9)

    def test_steady_state_returns_uprev(self):
        cfg = self._base_config()
        out = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=999.0, fpaa_prev=7.5,
            paa_pred_hist=_hist_at(1250.0), paa_true_hist=_hist_at(1250.0),
            config=cfg,
        )
        assert out == pytest.approx(7.5, abs=1e-9)

    def test_saturates_at_fpaa_max_for_huge_positive_error(self):
        cfg = self._base_config()
        # PV way below setpoint → positive error → controller wants to push high.
        out = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=149.0,
            paa_pred_hist=_hist_at(0.0), paa_true_hist=_hist_at(0.0),
            config=cfg,
        )
        assert out == pytest.approx(150.0, abs=1e-9)

    def test_saturates_at_fpaa_min_for_huge_negative_error(self):
        cfg = self._base_config()
        # PV way above setpoint → negative error → controller wants to push low.
        out = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=1.0,
            paa_pred_hist=_hist_at(10000.0), paa_true_hist=_hist_at(10000.0),
            config=cfg,
        )
        assert out == pytest.approx(0.0, abs=1e-9)

    def test_error_source_switching_changes_output(self):
        cfg_pred = self._base_config(error_source="predicted")
        cfg_true = self._base_config(error_source="true")
        pred_hist = _hist_at(1100.0)
        true_hist = _hist_at(1300.0)

        out_pred = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=5.0,
            paa_pred_hist=pred_hist, paa_true_hist=true_hist, config=cfg_pred,
        )
        out_true = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=5.0,
            paa_pred_hist=pred_hist, paa_true_hist=true_hist, config=cfg_true,
        )
        assert out_pred != out_true

    def test_d_delay_invariant_under_td_zero(self):
        # With td=0, D term is gated off, so d_delay_steps should not matter.
        cfg0 = self._base_config(d_delay_steps=0, td=0.0)
        cfg1 = self._base_config(d_delay_steps=1, td=0.0)
        # Asymmetric history exposes any D dependence.
        pred_hist = (1100.0, 1150.0, 1200.0, 1250.0)
        out0 = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=5.0,
            paa_pred_hist=pred_hist, paa_true_hist=pred_hist, config=cfg0,
        )
        out1 = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=5.0,
            paa_pred_hist=pred_hist, paa_true_hist=pred_hist, config=cfg1,
        )
        assert out0 == pytest.approx(out1, rel=1e-12)

    def test_d_delay_changes_output_when_td_positive(self):
        cfg0 = self._base_config(d_delay_steps=0, td=0.1)
        cfg1 = self._base_config(d_delay_steps=1, td=0.1)
        pred_hist = (1100.0, 1150.0, 1200.0, 1250.0)
        out0 = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=5.0,
            paa_pred_hist=pred_hist, paa_true_hist=pred_hist, config=cfg0,
        )
        out1 = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=5.0,
            paa_pred_hist=pred_hist, paa_true_hist=pred_hist, config=cfg1,
        )
        assert out0 != out1

    def test_returns_python_float(self):
        cfg = self._base_config()
        out = compute_fpaa(
            t_now=50.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=5.0,
            paa_pred_hist=_hist_at(1100.0), paa_true_hist=_hist_at(1100.0),
            config=cfg,
        )
        assert isinstance(out, float)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_paa_pi.py::TestComputeFpaa -v`
Expected: FAIL with `ImportError: cannot import name 'compute_fpaa'`

- [ ] **Step 3: Implement `compute_fpaa`**

Append to `src/penicillin_gym/sim/control/paa_pi.py`:

```python
def compute_fpaa(
    *,
    t_now: float,
    h: float,
    fpaa_sbc: float,
    fpaa_prev: float,
    paa_pred_hist: tuple[float, float, float, float],
    paa_true_hist: tuple[float, float, float, float],
    config: PAAPIConfig,
) -> float:
    """Compute Fpaa for one step.

    Returns SBC baseline if t_now < holdoff_h. Otherwise runs the generic
    pid_controller on the configured error/D source. With td=0 (default)
    the D term is gated off by pid_controller's PID_TD_MIN_THRESHOLD, so
    paa_d_source and paa_d_delay_steps are moot in PI mode.

    History tuples are (k-1, k-2, k-3, k-4); slot 0 is most recent.
    """
    if t_now < config.holdoff_h:
        return fpaa_sbc

    pv_err_hist = (
        paa_pred_hist if config.error_source == "predicted" else paa_true_hist
    )
    err = config.setpoint - pv_err_hist[0]
    err_prev = config.setpoint - pv_err_hist[1]

    pv_d_hist = paa_pred_hist if config.d_source == "predicted" else paa_true_hist
    d = config.d_delay_steps
    yk, yk1, yk2 = pv_d_hist[d], pv_d_hist[d + 1], pv_d_hist[d + 2]

    u = pid_controller(
        uk1=jnp.asarray(fpaa_prev),
        ek=jnp.asarray(err),
        ek1=jnp.asarray(err_prev),
        yk=jnp.asarray(yk),
        yk1=jnp.asarray(yk1),
        yk2=jnp.asarray(yk2),
        u_min=config.fpaa_min,
        u_max=config.fpaa_max,
        Kp=config.kp,
        Ti=config.ti,
        Td=config.td,
        h=h,
    )
    return float(u)
```

- [ ] **Step 4: Run tests to verify they pass**

Run: `uv run pytest tests/test_paa_pi.py -v`
Expected: 14 passed (5 from Task 3 + 9 from Task 4)

- [ ] **Step 5: Commit**

```bash
git add src/penicillin_gym/sim/control/paa_pi.py tests/test_paa_pi.py
git commit -m "$(cat <<'EOF'
feat(sim): add compute_fpaa with paper/MATLAB parity modes

Adds compute_fpaa() in sim/control/paa_pi.py. Wraps the generic
pid_controller with PAA-specific logic: hold-off period, error/D
source switching, default gain resolution.

Why both "predicted" and "true" error modes are exposed:

The paper (Goldrick et al. 2019, Section 5.1, "Control stage") is
explicit that the PI loop's PV is the filtered Raman soft-sensor —
that's the entire point of the PAT/QbD argument the paper makes. A
real plant operator has no access to the true PAA state in real-time;
the soft-sensor is what makes closed-loop control physically realizable.
Therefore "predicted" is the default and is the correct mode for any
RL training where the policy is meant to transfer to a real plant.

However, the shipped MATLAB simulator (fctrl_indpensim.m:405-410) ships
with PAA_err = PAA_sp - X.PAA.y(k-1) — i.e., error built from the true
ODE state, not the soft-sensor. This appears to be a half-finished
migration: the commented-out lines fctrl_indpensim.m:418-419 show the
author was in the middle of switching to X.PAA_pred.y for the error
too, paired with a D-input window at k-2/k-3/k-4 that is internally
consistent with that older error indexing. The shipped code has the
new error window (k-1, k-2) but the orphaned old D-window
(k-2, k-3, k-4).

Several published RL/control studies use the MATLAB simulator as-is.
If they did not patch this line, their controllers had silent oracle
access to the true PAA — meaning their reported policies may not
transfer to a plant where only the soft-sensor is available. The
"true" mode is preserved so we can:
  1. Reproduce those studies bit-for-bit (within ODE/RNG tolerance)
     and verify the discrepancy.
  2. Run controlled ablations ("predicted" vs "true") to quantify
     the bias.

paa_d_source and paa_d_delay_steps are exposed for the same reason:
any study that enabled Td>0 could have inherited the MATLAB's hybrid
wiring or modified it.

Use "predicted" for any controller you intend to deploy. Use "true"
only for replication studies.

Spec: docs/superpowers/specs/2026-04-25-paa-pi-port-design.md
EOF
)"
```

---

## Task 5: Export new symbols from control package

**Files:**
- Modify: `src/penicillin_gym/sim/control/__init__.py`

- [ ] **Step 1: Inspect current exports**

Run: `cat src/penicillin_gym/sim/control/__init__.py`
Note the existing import/re-export pattern.

- [ ] **Step 2: Add the new exports**

Add to `src/penicillin_gym/sim/control/__init__.py`:

```python
from penicillin_gym.sim.control.paa_pi import (
    PAAPIConfig,
    compute_fpaa,
    resolve_paa_config,
)
```

If there is an `__all__`, append `"PAAPIConfig"`, `"compute_fpaa"`, `"resolve_paa_config"` to it.

- [ ] **Step 3: Verify the import surface**

Run: `uv run python -c "from penicillin_gym.sim.control import PAAPIConfig, compute_fpaa, resolve_paa_config; print('ok')"`
Expected: `ok`

- [ ] **Step 4: Commit**

```bash
git add src/penicillin_gym/sim/control/__init__.py
git commit -m "feat(sim): export PAA PI symbols from control package"
```

---

## Task 6: Extend `StepperState` with PAA history + Raman state

**Files:**
- Modify: `src/penicillin_gym/sim/api.py` (`StepperState` dataclass + `create_stepper`)
- Test: `tests/test_paa_pi_integration.py` (new — first test)

This task adds four new fields to `StepperState`:
- `PAA_pred_hist`, `PAA_true_hist` — rolling history for the PI controller
- `raman_key`, `prev_raman_spec` — Raman pipeline state, mirroring the scan path

The stepper has never had Raman wiring; the scan path (`simulation.py:310-336`) is the
only place Raman runs. Task 7 wires the Raman pipeline into the stepper so paper-mode
(predicted PV) becomes a real soft-sensor and not a stand-in.

This task only adds the fields and verifies their initialization. Wiring is in Task 7.

- [ ] **Step 1: Write failing test for buffer initialization**

Create `tests/test_paa_pi_integration.py`:

```python
"""Integration tests for PAA PI through step_simulation."""
import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from penicillin_gym.sim.api import (
    SimulationConfig,
    create_stepper,
    step_simulation,
)


class TestStepperPaaBuffers:
    def test_initial_buffers_match_initial_paa(self):
        cfg = SimulationConfig(seed=42, raman_enabled=True)
        stepper = create_stepper(cfg)
        # Both PAA buffers initialized to x0.PAA in all 4 slots.
        assert stepper.PAA_pred_hist == (
            float(stepper.x0.PAA),
        ) * 4
        assert stepper.PAA_true_hist == (
            float(stepper.state.PAA),
        ) * 4

    def test_raman_state_initialized(self):
        import jax.numpy as jnp
        cfg = SimulationConfig(seed=42, raman_enabled=True)
        stepper = create_stepper(cfg)
        # Raman state is allocated only when raman_enabled=True.
        assert stepper.raman_key is not None
        assert stepper.prev_raman_spec is not None
        assert stepper.prev_raman_spec.shape == (2200,)
        # Initial spectrum is zeros (no history before step 1).
        assert float(jnp.sum(jnp.abs(stepper.prev_raman_spec))) == 0.0

    def test_raman_state_disabled_when_off(self):
        cfg = SimulationConfig(seed=42, raman_enabled=False)
        stepper = create_stepper(cfg)
        assert stepper.raman_key is None
        assert stepper.prev_raman_spec is None
```

- [ ] **Step 2: Run to verify failure**

Run: `uv run pytest tests/test_paa_pi_integration.py::TestStepperPaaBuffers -v`
Expected: FAIL with `AttributeError: 'StepperState' object has no attribute 'PAA_pred_hist'`

- [ ] **Step 3: Add fields to `StepperState` (in `sim/api.py`)**

Locate the `StepperState` dataclass at `src/penicillin_gym/sim/api.py:786`. After the existing `T_hist` field at line 807, add four new fields:

```python
    pH_H_hist: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    T_hist: List[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    # PAA history buffers (4 slots: k-1, k-2, k-3, k-4; slot 0 = most recent).
    # Filled with x0.PAA at construction; rolled in step_simulation.
    PAA_pred_hist: tuple = field(default_factory=lambda: (0.0, 0.0, 0.0, 0.0))
    PAA_true_hist: tuple = field(default_factory=lambda: (0.0, 0.0, 0.0, 0.0))
    # Raman pipeline state (mirrors scan-path carry in simulation.py).
    # None when raman_enabled=False. raman_key is split each step; prev_raman_spec
    # is the spectrum from k-1 (the PLS predictor uses prev_spec, MATLAB j=k-1 lag).
    raman_key: Any = None              # jr.PRNGKey or None
    prev_raman_spec: Any = None        # jnp.ndarray shape (2200,) or None
    Fc_prev: float = 1e-4
```

- [ ] **Step 4: Initialize the new buffers in `create_stepper`**

Locate `create_stepper` in `src/penicillin_gym/sim/api.py` (around line 826). The current `StepperState(...)` construction is around line 925.

Compute the initial PAA value and Raman state just before constructing the `StepperState` (alongside `pH_H_init` and `T_init` at line ~922):

```python
    # Initial state
    sim_state = SimulationState.from_initial_conditions(x0)
    pH_H_init = float(sim_state.pH_H)
    T_init = float(sim_state.T)
    PAA_init = float(sim_state.PAA)  # NEW

    # Raman state (only when raman_enabled). Mirrors simulation.py:375 — fold the
    # 'RAMA' tag into the master key so stepper Raman is reproducible per seed
    # and independent of pH/T PID streams.
    if config.raman_enabled:
        raman_key_init = jr.fold_in(jr.PRNGKey(int(config.seed)), 0x52414D41)  # 'RAMA'
        prev_raman_spec_init = jnp.zeros(2200, dtype=jnp.float64)
    else:
        raman_key_init = None
        prev_raman_spec_init = None
```

And add the four new kwargs in the `StepperState(...)` call, right after `T_hist=[T_init, T_init, T_init],`:

```python
        pH_H_hist=[pH_H_init, pH_H_init, pH_H_init],
        T_hist=[T_init, T_init, T_init],
        PAA_pred_hist=(PAA_init, PAA_init, PAA_init, PAA_init),  # NEW
        PAA_true_hist=(PAA_init, PAA_init, PAA_init, PAA_init),  # NEW
        raman_key=raman_key_init,                                 # NEW
        prev_raman_spec=prev_raman_spec_init,                     # NEW
        Fc_prev=1e-4,
```

- [ ] **Step 5: Update the `step_simulation` rebuild block to thread buffers through**

Locate the `new_stepper = StepperState(...)` block at `src/penicillin_gym/sim/api.py:1217-1244`. Add four pass-through kwargs (no rolling logic yet — that comes in Tasks 7 and 8) right after `T_hist=new_T_hist,`:

```python
        pH_H_hist=new_pH_H_hist,
        T_hist=new_T_hist,
        PAA_pred_hist=stepper.PAA_pred_hist,    # NEW (overwritten in Task 8)
        PAA_true_hist=stepper.PAA_true_hist,    # NEW (overwritten in Task 8)
        raman_key=stepper.raman_key,            # NEW (overwritten in Task 7)
        prev_raman_spec=stepper.prev_raman_spec,# NEW (overwritten in Task 7)
        Fc_prev=Fc,
```

- [ ] **Step 6: Make sure `jr` and `jnp` are imported at the top of `api.py`**

Run: `grep -n "^import jax\|^import jax.random\|from jax import\|jax.random as jr\|jax.numpy as jnp" src/penicillin_gym/sim/api.py | head -5`
Expected: confirms `jr` and `jnp` already imported. If not, add `import jax.random as jr` and `import jax.numpy as jnp` at the top.

- [ ] **Step 7: Run tests to verify they pass**

Run: `uv run pytest tests/test_paa_pi_integration.py -v`
Expected: 3 passed.

Run: `uv run pytest tests/test_stepper.py tests/test_basic.py -v`
Expected: all passing — confirms we did not break the existing stepper.

- [ ] **Step 8: Commit**

```bash
git add src/penicillin_gym/sim/api.py tests/test_paa_pi_integration.py
git commit -m "feat(sim): add PAA history + Raman state fields to StepperState"
```

---

## Task 7: Wire Raman pipeline into `step_simulation`

**Files:**
- Modify: `src/penicillin_gym/sim/api.py` (`step_simulation` body)
- Modify: `tests/test_paa_pi_integration.py` (Raman pipeline tests)

This task brings the Raman pipeline from the scan path (`simulation.py:310-336`) into
the stepper. After this task, every step with `raman_enabled=True` produces a fresh
spectrum and a filtered PAA prediction, fed into the new `PAA_pred_hist` buffer. The
PI controller is wired up in Task 8.

**Reference (scan path mirror):**

```
i = k - 1                                              # 0-indexed scan position
key, sub = jr.split(raman_key)
spec_now = raman_step(sub, P, X, viscosity, S, PAA, k, h, T)
spec_now = spec_now if i >= 10 else zeros(2200)
paa_raw = pls_step(prev_spec) if i >= 11 else 0.0
paa_pred = (paa_pred_2 + paa_pred_1 + paa_raw) / 3 if i >= 21 else paa_raw
```

**Key invariant:** the PLS predictor consumes `prev_raman_spec` (the spectrum from k-1),
**not** `spec_now`. This matches MATLAB's `j = k-1` lag (Substrate_prediction.m).

- [ ] **Step 1: Write failing tests**

Append to `tests/test_paa_pi_integration.py`:

```python
class TestStepperRamanWiring:
    """Stepper produces filtered PAA predictions matching scan-path semantics."""

    def test_first_step_no_prediction_yet(self):
        # i = 0 < 11, so paa_raw = 0, and (since prev hist is x0.PAA seeded)
        # the filtered output is well-defined but the predicted slot 0 is 0.0 raw.
        cfg = SimulationConfig(seed=3, raman_enabled=True, batch_length=5.0)
        s = create_stepper(cfg)
        s = step_simulation(s)
        # Step 1: scan i=0 < 11 → paa_raw = 0 → MA gate i>=21 false → slot 0 = 0.
        assert s.PAA_pred_hist[0] == pytest.approx(0.0, abs=1e-9)

    def test_prev_raman_spec_advances(self):
        cfg = SimulationConfig(seed=3, raman_enabled=True, batch_length=5.0)
        s0 = create_stepper(cfg)
        s1 = step_simulation(s0)
        # After one step, prev_raman_spec is the spectrum produced THIS step
        # (which becomes the j=k-1 input next step). Sanity: shape and not all zero
        # once i >= 10. For step 1 it is still gated to zeros.
        assert s1.prev_raman_spec.shape == (2200,)

    def test_pred_history_rolls(self):
        cfg = SimulationConfig(seed=3, raman_enabled=True, batch_length=5.0)
        s = create_stepper(cfg)
        s = step_simulation(s)
        slot0_t1 = s.PAA_pred_hist[0]
        s = step_simulation(s)
        # slot 1 at t=2 should equal slot 0 at t=1 (rolled).
        assert s.PAA_pred_hist[1] == pytest.approx(slot0_t1, abs=1e-9)

    def test_raman_disabled_short_circuits(self):
        cfg = SimulationConfig(seed=3, raman_enabled=False, batch_length=5.0)
        s = create_stepper(cfg)
        s = step_simulation(s)
        # raman_key remains None; prev_raman_spec remains None.
        assert s.raman_key is None
        assert s.prev_raman_spec is None
        # PAA_pred_hist still rolls but with the degenerate PAA_true value.
        assert s.PAA_pred_hist[0] == pytest.approx(float(s.state.PAA), abs=1e-9)
```

- [ ] **Step 2: Run tests to verify they fail**

Run: `uv run pytest tests/test_paa_pi_integration.py::TestStepperRamanWiring -v`
Expected: failures (Raman pipeline not yet wired).

- [ ] **Step 3: Add the helper above `step_simulation`**

Add this helper just above the `def step_simulation(...)` line in `src/penicillin_gym/sim/api.py`:

```python
def _step_raman_pipeline(stepper: "StepperState", k: int):
    """Produce (paa_pred_now, new_raman_key, new_prev_raman_spec) for one step.

    Mirrors the scan-path Raman pipeline at simulation.py:310-336. All gating
    matches the scan path so step-by-step and scan paths produce equivalent
    PAA_pred trajectories under identical seeds.

    When raman_enabled=False, returns (PAA_true_hist[0], None, None) — the
    predicted PV degenerates to the previous true value, keeping
    error_source="predicted" well-defined for non-Raman runs.
    """
    if not stepper.config.raman_enabled:
        return float(stepper.PAA_true_hist[0]), None, None

    from penicillin_gym.sim.sensors.raman import raman_step

    state = stepper.state
    h = stepper.h
    T = float(state.T)
    P_val = float(state.P)
    X_total = float(state.a0 + state.a1 + state.a3 + state.a4)
    Visc = float(state.viscosity)
    S_val = float(state.S)
    PAA_val = float(state.PAA)

    new_key, sub = jr.split(stepper.raman_key)

    # Generate this step's spectrum, gated by i >= 10 (k >= 11).
    spec_computed = raman_step(
        sub, P=P_val, X=X_total, viscosity=Visc,
        S=S_val, PAA=PAA_val, k=k, h=h, T=T,
    )
    i = k - 1
    spec_now = jnp.where(
        i >= 10,
        spec_computed,
        jnp.zeros(2200, dtype=jnp.float64),
    )

    # PLS uses prev_raman_spec (j = k-1 lag). pls_step_filtered handles the
    # 3-point MA boundary internally (k > 20 → MA active).
    paa_raw_active = pls_step_filtered(
        stepper.prev_raman_spec,
        prev_filtered=(stepper.PAA_pred_hist[0], stepper.PAA_pred_hist[1]),
        k=k,
    )
    paa_pred_now = jnp.where(i >= 11, paa_raw_active, jnp.array(0.0))

    return float(paa_pred_now), new_key, spec_now
```

- [ ] **Step 4: Add imports near the top of `api.py`**

Verify the following imports exist near the top of `src/penicillin_gym/sim/api.py`. Add any that are missing:

```python
from penicillin_gym.sim.sensors.pls import pls_step_filtered
from penicillin_gym.sim.control.paa_pi import compute_fpaa, resolve_paa_config
```

(`compute_fpaa`/`resolve_paa_config` are used in Task 8; add them now to avoid double-edits.)

- [ ] **Step 5: Call the helper inside `step_simulation` and roll its outputs**

In `step_simulation`, just before the `if inputs is None:` branch (after `dist_tuple` is set, around `api.py:1088`), call the helper:

```python
    # Raman pipeline: mirrors scan path (simulation.py:310-336).
    paa_pred_now, new_raman_key, new_prev_raman_spec = _step_raman_pipeline(stepper, k)

    new_PAA_pred_hist = (
        paa_pred_now,
        stepper.PAA_pred_hist[0],
        stepper.PAA_pred_hist[1],
        stepper.PAA_pred_hist[2],
    )
```

- [ ] **Step 6: Roll the spectrum and key into the rebuilt `StepperState`**

In the `new_stepper = StepperState(...)` block, replace the placeholders from Task 6:

```python
        PAA_pred_hist=stepper.PAA_pred_hist,    # NEW (overwritten in Task 8)
        PAA_true_hist=stepper.PAA_true_hist,    # NEW (overwritten in Task 8)
        raman_key=stepper.raman_key,            # NEW (overwritten in Task 7)
        prev_raman_spec=stepper.prev_raman_spec,# NEW (overwritten in Task 7)
```

with:

```python
        PAA_pred_hist=new_PAA_pred_hist,
        PAA_true_hist=stepper.PAA_true_hist,    # rolled in Task 8
        raman_key=new_raman_key if new_raman_key is not None else stepper.raman_key,
        prev_raman_spec=(new_prev_raman_spec if new_prev_raman_spec is not None
                         else stepper.prev_raman_spec),
```

- [ ] **Step 7: Run the Raman wiring tests**

Run: `uv run pytest tests/test_paa_pi_integration.py::TestStepperRamanWiring -v`
Expected: 4 passed.

- [ ] **Step 8: Run existing stepper tests for regressions**

Run: `uv run pytest tests/test_stepper.py tests/test_basic.py tests/test_recipe.py tests/test_raman.py tests/test_raman_integration.py -v`
Expected: all passing.

- [ ] **Step 9: Commit**

```bash
git add src/penicillin_gym/sim/api.py tests/test_paa_pi_integration.py
git commit -m "feat(sim): wire Raman pipeline into step_simulation

Mirrors the scan-path Raman pipeline (simulation.py:310-336):
generate spectrum each step, run pls_step_filtered on prev_spec
(j=k-1 lag), roll into PAA_pred_hist. Gating matches scan path
exactly (spec valid k>=11; PLS active k>=12; 3-point MA k>21).

This is a precondition for Task 8 (PI wiring): paper-mode now
produces a real soft-sensor in the stepper instead of degenerating
to the true PAA value."
```

---

## Task 8: Wire PAA PI into `step_simulation`

**Files:**
- Modify: `src/penicillin_gym/sim/api.py` (`step_simulation` signature + body)
- Modify: `tests/test_paa_pi_integration.py` (more tests)

- [ ] **Step 1: Write failing tests for the new arguments**

Append to `tests/test_paa_pi_integration.py`:

```python
class TestStepSimulationPaaArgs:
    """The 8 new optional args route into compute_fpaa as expected."""

    def test_setpoint_override_propagates(self):
        # Run two steppers past holdoff with different setpoints; the lower
        # setpoint should produce smaller Fpaa eventually.
        cfg = SimulationConfig(seed=7, raman_enabled=True, batch_length=30.0)
        s_high = create_stepper(cfg)
        s_low = create_stepper(cfg)
        # Step both far enough to be past the default 25h holdoff.
        for _ in range(int(28.0 / s_high.h)):
            s_high = step_simulation(s_high, paa_setpoint=1500.0)
            s_low = step_simulation(s_low, paa_setpoint=900.0)
        # Higher setpoint demands more Fpaa to reach it (PV likely below both).
        assert s_high.last_inputs.Fpaa >= s_low.last_inputs.Fpaa

    def test_holdoff_override_activates_earlier(self):
        cfg = SimulationConfig(seed=8, raman_enabled=True, batch_length=10.0)
        s = create_stepper(cfg)
        # Run for ~5h with holdoff=2.0 → PI should be active by step 26.
        for _ in range(int(5.0 / s.h)):
            s = step_simulation(s, paa_holdoff_h=2.0)
        # Past holdoff: Fpaa is computed by the PI, which (for these conditions)
        # generally differs from the SBC table value. Sanity: it's finite and clipped.
        assert 0.0 <= float(s.last_inputs.Fpaa) <= 150.0

    def test_default_holdoff_keeps_sbc_for_first_25h(self):
        cfg = SimulationConfig(seed=9, raman_enabled=True, batch_length=10.0)
        s = create_stepper(cfg)
        # Step 5h. Default holdoff is 25h, so Fpaa must come from SBC.
        from penicillin_gym.sim.control.sbc import get_fpaa_setpoint
        for k in range(1, int(5.0 / s.h) + 1):
            s = step_simulation(s)
            expected = get_fpaa_setpoint(k)
            # The PI must NOT have overridden SBC during holdoff.
            assert float(s.last_inputs.Fpaa) == pytest.approx(expected, abs=1e-9)


class TestStepSimulationPaaBuffers:
    """History buffers roll correctly each step."""

    def test_buffers_roll_each_step(self):
        cfg = SimulationConfig(seed=11, raman_enabled=True, batch_length=10.0)
        s = create_stepper(cfg)
        # Before stepping, slot 0 == initial PAA.
        prev_true_0 = s.PAA_true_hist[0]
        s = step_simulation(s)
        # Slot 0 should now be the new ODE state PAA, slot 1 should be old slot 0.
        assert s.PAA_true_hist[0] == pytest.approx(float(s.state.PAA), abs=1e-9)
        assert s.PAA_true_hist[1] == pytest.approx(prev_true_0, abs=1e-9)
        # Likewise for pred buffer (filtered prediction, but slot 1 = old slot 0).
        assert isinstance(s.PAA_pred_hist[0], float)
        s2 = step_simulation(s)
        assert s2.PAA_true_hist[1] == pytest.approx(s.PAA_true_hist[0], abs=1e-9)
        assert s2.PAA_true_hist[2] == pytest.approx(s.PAA_true_hist[1], abs=1e-9)


class TestStepSimulationPaaInputsBranch:
    """The PAA PI is bypassed when the caller passes their own ControlInputs."""

    def test_inputs_branch_unaffected(self):
        from penicillin_gym.sim.core.types import ControlInputs
        cfg = SimulationConfig(seed=12, raman_enabled=True, batch_length=30.0)
        s = create_stepper(cfg)
        # Run past holdoff to make sure even active PI is bypassed.
        for _ in range(int(27.0 / s.h)):
            s = step_simulation(s)
        # Now pass explicit inputs with Fpaa=42.0; the PI must not override.
        explicit = ControlInputs(Fpaa=42.0)
        s = step_simulation(s, inputs=explicit)
        assert float(s.last_inputs.Fpaa) == pytest.approx(42.0, abs=1e-9)
```

- [ ] **Step 2: Run tests to verify failure**

Run: `uv run pytest tests/test_paa_pi_integration.py -v`
Expected: 4 failures (`paa_setpoint` etc. not yet recognized as kwargs), 1 pass (Task 6 buffers test).

- [ ] **Step 3: Update `step_simulation` signature**

In `src/penicillin_gym/sim/api.py:1034`, change the signature to:

```python
def step_simulation(
    stepper: StepperState,
    inputs: Optional[ControlInputs] = None,
    use_pid: bool = True,
    T_setpoint: Optional[float] = None,
    pH_setpoint: Optional[float] = None,
    feed_overrides: Optional[Dict[str, float]] = None,
    *,
    paa_setpoint: Optional[float] = None,
    paa_kp: Optional[float] = None,
    paa_ti: Optional[float] = None,
    paa_td: Optional[float] = None,
    paa_holdoff_h: Optional[float] = None,
    paa_error_source: Optional[str] = None,
    paa_d_source: Optional[str] = None,
    paa_d_delay_steps: Optional[int] = None,
) -> StepperState:
```

Update the docstring (within `step_simulation`) to add the new args block before the existing `Returns:` line:

```python
    """Advance simulation by one timestep.

    ... (existing docstring text unchanged) ...

    PAA PI controller knobs (keyword-only):
        paa_setpoint: Override PAA setpoint [mg/L]. Default 1250.0 (paper).
        paa_kp, paa_ti, paa_td: Override PI gains (Kp, Ti, Td).
            Defaults 0.1, 0.5, 0.0 (PI mode).
        paa_holdoff_h: Hours to wait before PI takes over from SBC.
            Default 25.0 (paper); MATLAB ships 10.0.
        paa_error_source: "predicted" (default; soft-sensor, paper) or
            "true" (true ODE state, MATLAB shipped behavior).
        paa_d_source: same domain as paa_error_source. Only matters if
            paa_td > 0. Default "predicted".
        paa_d_delay_steps: 0 (clean k-1, k-2, k-3 window) or 1 (MATLAB
            k-2, k-3, k-4 window). Default 1. Only matters if paa_td > 0.

    See sim/control/paa_pi.py for the canonical why-both-modes rationale.

    Returns:
        ...
    """
```

- [ ] **Step 4: Wire the PI into the `inputs is None` branch**

In `step_simulation`, locate the block right after `Fb, Fa, Fc, Fh = run_all_pid_controllers(...)` (around `api.py:1114`) and insert the PI call. `new_PAA_pred_hist` already exists from Task 7 — reuse it.

```python
        # PAA PI controller (overrides SBC Fpaa once t_now >= holdoff_h).
        paa_config = resolve_paa_config(
            setpoint=paa_setpoint, kp=paa_kp, ti=paa_ti, td=paa_td,
            holdoff_h=paa_holdoff_h,
            error_source=paa_error_source, d_source=paa_d_source,
            d_delay_steps=paa_d_delay_steps,
        )
        # The PI sees the just-rolled prediction (slot 0 = this step) as most-recent PV.
        Fpaa = compute_fpaa(
            t_now=t_end, h=h,
            fpaa_sbc=Fpaa,
            fpaa_prev=(stepper.last_inputs.Fpaa
                       if stepper.last_inputs is not None else Fpaa),
            paa_pred_hist=new_PAA_pred_hist,
            paa_true_hist=stepper.PAA_true_hist,
            config=paa_config,
        )
```

- [ ] **Step 5: Skip the PI when caller passes explicit `inputs`**

The `else` branch (when `inputs is not None`) already does not run the PI — `inputs.Fpaa` flows through directly. No new code needed; just verify this by reading the existing branch.

- [ ] **Step 6: Roll the true PAA history after the ODE step**

Locate the post-ODE history block at `api.py:1208-1209`:

```python
    new_pH_H_hist = [new_pH_H, stepper.pH_H_hist[0], stepper.pH_H_hist[1]]
    new_T_hist = [new_T, stepper.T_hist[0], stepper.T_hist[1]]
```

Add immediately after:

```python
    new_PAA_true_hist = (
        float(new_state.PAA),
        stepper.PAA_true_hist[0],
        stepper.PAA_true_hist[1],
        stepper.PAA_true_hist[2],
    )
```

- [ ] **Step 7: Thread the rolled `PAA_true_hist` into the `StepperState` rebuild**

In the `new_stepper = StepperState(...)` block at `api.py:1217-1244`, change:

```python
        PAA_pred_hist=new_PAA_pred_hist,
        PAA_true_hist=stepper.PAA_true_hist,    # rolled in Task 8
```

to:

```python
        PAA_pred_hist=new_PAA_pred_hist,
        PAA_true_hist=new_PAA_true_hist,
```

- [ ] **Step 8: Update the `step_simulation` docstring**

Replace the existing docstring inside `step_simulation` with the version below (preserves the existing first paragraph; appends the PAA knobs block):

```python
    """Advance simulation by one timestep.

    If inputs is None, uses default SBC recipe + PID control (matching the
    scan-based simulation exactly). If inputs is provided and use_pid is False,
    uses them directly. If inputs is provided and use_pid is True, uses the
    provided feed rates but applies PID for pH and temperature.

    Args:
        stepper: Current stepper state.
        inputs: Optional ControlInputs override. None = use recipe + PID.
        use_pid: Whether to run PID controllers for pH/T. Default True.
        T_setpoint: Override temperature setpoint for this step.
        pH_setpoint: Override pH setpoint for this step.
        feed_overrides: Optional dict of feed rate overrides (e.g.
            {"Fs": 50.0, "Fg": 30.0}). Applied on top of SBC recipe
            when inputs is None. Valid keys: Fs, Fg, Foil, pressure,
            F_discharge, Fw, Fpaa.

    PAA PI controller knobs (keyword-only):
        paa_setpoint: Override PAA setpoint [mg/L]. Default 1250.0 (paper).
        paa_kp, paa_ti, paa_td: Override PI gains (Kp, Ti, Td).
            Defaults 0.1, 0.5, 0.0 (PI mode).
        paa_holdoff_h: Hours to wait before PI takes over from SBC.
            Default 25.0 (paper); MATLAB ships 10.0.
        paa_error_source: "predicted" (default; soft-sensor, paper) or
            "true" (true ODE state, MATLAB shipped behavior).
        paa_d_source: same domain as paa_error_source. Only matters if
            paa_td > 0. Default "predicted".
        paa_d_delay_steps: 0 (clean k-1, k-2, k-3 window) or 1 (MATLAB
            k-2, k-3, k-4 window). Default 1. Only matters if paa_td > 0.

    See sim/control/paa_pi.py for the canonical why-both-modes rationale.

    Returns:
        Updated StepperState (new object, old is not mutated).
    """
```

- [ ] **Step 9: Run all PAA tests**

Run: `uv run pytest tests/test_paa_pi.py tests/test_paa_pi_integration.py tests/test_pls_filtered.py -v`
Expected: all passing.

- [ ] **Step 10: Run the existing stepper test suite to verify no regression**

Run: `uv run pytest tests/test_stepper.py tests/test_basic.py tests/test_recipe.py tests/test_custom_faults.py -v`
Expected: all green.

- [ ] **Step 11: Commit**

```bash
git add src/penicillin_gym/sim/api.py tests/test_paa_pi_integration.py
git commit -m "feat(sim): wire PAA PI into step_simulation

Adds 8 keyword-only args to step_simulation:
  paa_setpoint, paa_kp, paa_ti, paa_td, paa_holdoff_h,
  paa_error_source, paa_d_source, paa_d_delay_steps

Defaults match the paper (Goldrick et al. 2019, Section 5.1):
setpoint 1250 mg/L, holdoff 25h, error from filtered Raman soft-sensor.

To reproduce literal MATLAB output:
  step_simulation(stepper,
      paa_setpoint=1200.0, paa_holdoff_h=10.0,
      paa_error_source='true')

Spec: docs/superpowers/specs/2026-04-25-paa-pi-port-design.md"
```

---

## Task 9: Regression fixtures (paper-mode + MATLAB-parity)

**Files:**
- Create: `tests/fixtures/paa_pi/paper_mode_default.npz`
- Create: `tests/fixtures/paa_pi/matlab_parity.npz`
- Modify: `tests/test_paa_pi_integration.py` (add regression test class)

- [ ] **Step 1: Write the regression test class (failing because fixtures don't exist yet)**

Append to `tests/test_paa_pi_integration.py`:

```python
class TestPaaRegressionFixtures:
    """Locked snapshots of Fpaa/PAA/PAA_pred/P trajectories.

    Regenerate fixtures intentionally as part of a PR by setting REGEN=1.
    """
    FIXTURE_DIR = Path(__file__).parent / "fixtures" / "paa_pi"

    @staticmethod
    def _run(batch_length=30.0, **paa_kwargs):
        cfg = SimulationConfig(
            seed=2026, raman_enabled=True, batch_length=batch_length,
            disturbances_enabled=False,
        )
        stepper = create_stepper(cfg)
        Fpaa_t, PAA_t, PAA_pred_t, P_t = [], [], [], []
        for _ in range(int(batch_length / stepper.h)):
            stepper = step_simulation(stepper, **paa_kwargs)
            Fpaa_t.append(float(stepper.last_inputs.Fpaa))
            PAA_t.append(float(stepper.state.PAA))
            PAA_pred_t.append(float(stepper.PAA_pred_hist[0]))
            P_t.append(float(stepper.state.P))
        return (
            np.asarray(Fpaa_t),
            np.asarray(PAA_t),
            np.asarray(PAA_pred_t),
            np.asarray(P_t),
        )

    def _check(self, name: str, **paa_kwargs):
        path = self.FIXTURE_DIR / name
        out = self._run(**paa_kwargs)
        if os.environ.get("REGEN") == "1" or not path.exists():
            self.FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
            np.savez(path, Fpaa=out[0], PAA=out[1], PAA_pred=out[2], P=out[3])
            pytest.skip(f"Regenerated fixture {name}")
        ref = np.load(path)
        np.testing.assert_allclose(out[0], ref["Fpaa"], atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(out[1], ref["PAA"],  atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(out[2], ref["PAA_pred"], atol=1e-6, rtol=1e-5)
        np.testing.assert_allclose(out[3], ref["P"], atol=1e-6, rtol=1e-5)

    def test_paper_mode_default(self):
        self._check("paper_mode_default.npz")

    def test_matlab_parity_mode(self):
        self._check(
            "matlab_parity.npz",
            paa_setpoint=1200.0,
            paa_holdoff_h=10.0,
            paa_error_source="true",
        )
```

Also add at the top of `tests/test_paa_pi_integration.py` (with the other imports):

```python
import os
from pathlib import Path
```

- [ ] **Step 2: Run to confirm REGEN behavior**

Run: `REGEN=1 uv run pytest tests/test_paa_pi_integration.py::TestPaaRegressionFixtures -v`
Expected: 2 skipped (with "Regenerated fixture" messages); both .npz files now exist on disk.

- [ ] **Step 3: Inspect fixture sanity (no NaNs, expected length, plausible Fpaa range)**

Run: `uv run python -c "
import numpy as np
for n in ['paper_mode_default.npz', 'matlab_parity.npz']:
    d = np.load(f'tests/fixtures/paa_pi/{n}')
    Fpaa = d['Fpaa']; PAA = d['PAA']
    assert not np.isnan(Fpaa).any(), 'NaN in Fpaa'
    assert not np.isnan(PAA).any(), 'NaN in PAA'
    assert (Fpaa >= 0).all() and (Fpaa <= 150.0 + 1e-6).all(), 'Fpaa out of range'
    print(n, 'len=', len(Fpaa), 'Fpaa range=', float(Fpaa.min()), float(Fpaa.max()))
print('ok')
"`
Expected: prints sanity info, ends with `ok`.

- [ ] **Step 4: Re-run the regression tests without REGEN to confirm they now pass**

Run: `uv run pytest tests/test_paa_pi_integration.py::TestPaaRegressionFixtures -v`
Expected: 2 passed.

- [ ] **Step 5: Commit fixtures + tests**

```bash
git add tests/fixtures/paa_pi/ tests/test_paa_pi_integration.py
git commit -m "test(sim): lock PAA PI regression fixtures (paper + MATLAB-parity)"
```

---

## Task 10: Layer 4 — Inspect `tests/oracle_data.mat` and add oracle comparison test

**Files:**
- Modify: `tests/test_paa_pi_integration.py` (add `TestOracleComparison`)

- [ ] **Step 1: Inspect the oracle file**

Run: `uv run python -c "
import scipy.io as sio
d = sio.loadmat('tests/oracle_data.mat')
keys = [k for k in d.keys() if not k.startswith('__')]
print('top-level keys:', keys)
for k in keys[:5]:
    v = d[k]
    print(k, type(v).__name__, getattr(v, 'shape', None), getattr(v, 'dtype', None))
"`
Expected: prints structure. Look for `Ctrl_flags.Raman_spec` or equivalent. **Record the value here as a comment in the next step.**

- [ ] **Step 2: Branch on what we found**

**If `Raman_spec == 2` (PI was active in the oracle):** Proceed to Step 3 with the full oracle comparison.

**If `Raman_spec != 2` (PI was inactive in the oracle):** Skip the post-activation comparison and instead implement Step 3' below — a hand-verified arithmetic check on a single PI step against MATLAB control-law arithmetic. Document the choice in the test docstring.

- [ ] **Step 3: Implement the oracle comparison test (full version)**

Append to `tests/test_paa_pi_integration.py`:

```python
class TestOracleComparison:
    """Compare our MATLAB-parity output against tests/oracle_data.mat.

    Tolerances absorb ODE/RNG drift between MATLAB and JAX sim layers; the
    PAA control law itself must match exactly within the float64 precision
    of pid_controller.
    """

    def test_matlab_parity_against_oracle(self):
        import scipy.io as sio
        oracle = sio.loadmat("tests/oracle_data.mat", simplify_cells=True)
        # Adjust the key paths after Step 1 inspection.
        oracle_Fpaa = oracle["X"]["Fpaa"]["y"]
        oracle_PAA = oracle["X"]["PAA"]["y"]
        # Skip if the oracle's Raman_spec wasn't set to 2 (PI never active).
        if oracle.get("Ctrl_flags", {}).get("Raman_spec", 0) != 2:
            pytest.skip("oracle_data.mat was generated with Raman_spec != 2; PI never active")

        # Run our sim in MATLAB-parity mode for the same batch length.
        cfg = SimulationConfig(
            seed=int(oracle.get("Ctrl_flags", {}).get("Batch_Num", 1)),
            raman_enabled=True,
            batch_length=float(len(oracle_Fpaa)) * 0.2,
            disturbances_enabled=False,
        )
        s = create_stepper(cfg)
        Fpaa_t, PAA_t = [], []
        for _ in range(len(oracle_Fpaa)):
            s = step_simulation(
                s,
                paa_setpoint=1200.0,
                paa_holdoff_h=10.0,
                paa_error_source="true",
            )
            Fpaa_t.append(float(s.last_inputs.Fpaa))
            PAA_t.append(float(s.state.PAA))
        ours_Fpaa = np.asarray(Fpaa_t)
        ours_PAA = np.asarray(PAA_t)

        # Pre-activation: SBC schedule must match exactly (control law identical).
        n_pre = int(10.0 / 0.2)  # holdoff_h / h
        np.testing.assert_allclose(
            ours_Fpaa[:n_pre], oracle_Fpaa[:n_pre], atol=1e-6, rtol=1e-5,
            err_msg="Pre-activation Fpaa diverges from MATLAB SBC",
        )

        # Post-activation: looser tolerances absorb ODE/RNG drift.
        np.testing.assert_allclose(
            ours_Fpaa[n_pre:], oracle_Fpaa[n_pre:], atol=1e-2, rtol=1e-3,
            err_msg="Post-activation Fpaa diverges from MATLAB",
        )
        np.testing.assert_allclose(
            ours_PAA[n_pre:], oracle_PAA[n_pre:], atol=5.0, rtol=5e-2,
            err_msg="Post-activation PAA diverges beyond expected ODE/RNG drift",
        )
```

- [ ] **Step 3': Implement the synthetic oracle test (fallback if Raman_spec != 2)**

If Step 2 routed here, instead append:

```python
class TestOracleComparison:
    """Hand-verified arithmetic check against MATLAB PAA control law.

    Used when tests/oracle_data.mat does not have Raman_spec=2 (PI inactive
    in the recorded oracle). Verifies a single PI step's arithmetic matches
    MATLAB PIDSimple3.m given the same inputs.
    """

    def test_single_step_arithmetic_matches_matlab(self):
        # Inputs chosen to exercise integral term (non-zero error history).
        from penicillin_gym.sim.control.paa_pi import compute_fpaa, resolve_paa_config

        cfg = resolve_paa_config(
            setpoint=1200.0, kp=0.1, ti=0.5, td=0.0,
            holdoff_h=10.0, error_source="true",
            d_source="predicted", d_delay_steps=1,
        )
        # PV = 1100, prev_PV = 1080  →  err = 100, prev_err = 120
        out = compute_fpaa(
            t_now=15.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=5.0,
            paa_pred_hist=(1100.0, 1080.0, 1060.0, 1040.0),
            paa_true_hist=(1100.0, 1080.0, 1060.0, 1040.0),
            config=cfg,
        )
        # MATLAB PIDSimple3 with Td=0, integral on:
        # u = u_prev + Kp * [(e - e_prev) + e * h / Ti]
        #   = 5 + 0.1 * [(100 - 120) + 100 * 0.2 / 0.5]
        #   = 5 + 0.1 * [-20 + 40] = 5 + 2 = 7.0
        assert out == pytest.approx(7.0, abs=1e-9)
```

- [ ] **Step 4: Run the oracle test**

Run: `uv run pytest tests/test_paa_pi_integration.py::TestOracleComparison -v`
Expected: passing (full comparison) or skip-with-message (then synthetic test passing).

- [ ] **Step 5: Commit**

```bash
git add tests/test_paa_pi_integration.py
git commit -m "test(sim): add MATLAB oracle comparison for PAA PI"
```

---

## Task 11: Final integration — full test suite + manual smoke

- [ ] **Step 1: Full PAA test suite**

Run: `uv run pytest tests/test_pls_filtered.py tests/test_paa_pi.py tests/test_paa_pi_integration.py -v`
Expected: all green.

- [ ] **Step 2: Full repo test suite (no regressions)**

Run: `uv run pytest tests/ -q`
Expected: all green (existing tests unaffected by the PAA addition).

- [ ] **Step 3: Manual smoke — paper-mode batch**

Run: `uv run python -c "
from penicillin_gym.sim.api import SimulationConfig, create_stepper, step_simulation
cfg = SimulationConfig(seed=1, raman_enabled=True, batch_length=50.0, disturbances_enabled=False)
s = create_stepper(cfg)
for _ in range(int(50.0 / s.h)):
    s = step_simulation(s)
print('final PAA:', float(s.state.PAA), 'final Fpaa:', float(s.last_inputs.Fpaa))
"`
Expected: prints final values; no exceptions; Fpaa is finite and within `[0, 150]`.

- [ ] **Step 4: Manual smoke — MATLAB-parity batch**

Run: `uv run python -c "
from penicillin_gym.sim.api import SimulationConfig, create_stepper, step_simulation
cfg = SimulationConfig(seed=1, raman_enabled=True, batch_length=50.0, disturbances_enabled=False)
s = create_stepper(cfg)
for _ in range(int(50.0 / s.h)):
    s = step_simulation(s, paa_setpoint=1200.0, paa_holdoff_h=10.0, paa_error_source='true')
print('MATLAB-parity final PAA:', float(s.state.PAA), 'final Fpaa:', float(s.last_inputs.Fpaa))
"`
Expected: prints final values; no exceptions; Fpaa is finite and within `[0, 150]`.

- [ ] **Step 5: Commit summary message and PR description prep**

If everything is green, no commit is needed for this task — the work is already in commits from Tasks 1-10. Verify the commit log:

Run: `git log --oneline refactor/package-layout-reorg ^main | head -20`
Expected output should include the new commits (`feat(sim): add PAA_PI_*...`, `feat(sim): add pls_step_filtered...`, `feat(sim): add PAAPIConfig...`, `feat(sim): add compute_fpaa...`, `feat(sim): export PAA PI symbols...`, `feat(sim): add PAA_pred_hist...`, `feat(sim): wire Raman pipeline into step_simulation`, `feat(sim): wire PAA PI into step_simulation`, `test(sim): lock PAA PI regression fixtures...`, `test(sim): add MATLAB oracle comparison...`).

---

## Definition of Done

- All tests in `tests/test_pls_filtered.py`, `tests/test_paa_pi.py`, and `tests/test_paa_pi_integration.py` pass under `uv run pytest -v`.
- Pre-existing tests in `tests/` continue to pass (no regressions).
- Two regression fixtures committed under `tests/fixtures/paa_pi/`.
- Either the full Layer 4 oracle comparison passes, or the synthetic single-step arithmetic check passes (depending on what `tests/oracle_data.mat` contains).
- All commits use the prescribed messages from each task's "Commit" step.
- Working tree clean.

After this plan finishes, the PR description draft in spec §11 is ready to be posted/updated for `refactor/package-layout-reorg`.
