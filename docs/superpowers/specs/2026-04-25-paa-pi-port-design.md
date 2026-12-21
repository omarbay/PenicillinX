# PAA PI Controller Port — Design Spec

**Date:** 2026-04-25
**Status:** Approved for implementation
**Branch:** `refactor/package-layout-reorg` (bundled with the layout reorg PR per author preference)
**Source references:**
- Paper: Goldrick et al. 2019 — "The development of an industrial-scale fed-batch fermentation simulation," `docs/papers/IndPenSim/IndPenSim.md` Section 5.1 ("Control stage", line 297)
- MATLAB: `IndPenSim_V2.01/fctrl_indpensim.m` lines 400-440, `IndPenSim_V2.01/PIDSimple3.m`, `IndPenSim_V2.01/Substrate_prediction.m`

---

## 1. Motivation

The current JAX simulation drives `Fpaa` (phenylacetic acid feed rate) entirely open-loop via a sequential-batch-control (SBC) recipe table at `sim/control/sbc.py:75-77`. The MATLAB IndPenSim and the Goldrick 2019 paper describe a closed-loop PI controller that holds the PAA concentration at a fixed setpoint after a hold-off period, using a Raman-spectroscopy-based soft-sensor as the process variable.

This spec ports that controller into the JAX sim, with two design choices forced by upstream context:

1. **Defaults match the paper, not the MATLAB shipped code.** The MATLAB ships a half-finished migration (Section 4 below) whose error term reads from the true ODE state — physically unrealizable. The paper's controller uses the soft-sensor everywhere, which is the only configuration that makes a deployed RL policy transferable to a real plant.
2. **MATLAB-parity mode is preserved as an explicit opt-in.** Several published RL/control studies use the MATLAB simulator as-is. We must be able to reproduce them and run controlled ablations against the paper-faithful version. This is the entire reason both modes exist (Section 4).

Out of scope: action-space integration with the RL environment (rebuilding separately), `step_simulation` API redesign (deferred — see Section 9).

---

## 2. Architecture

```
src/penicillin_gym/sim/
├── control/
│   ├── pid.py                     ← unchanged (Td=0 already gates D off via PID_TD_MIN_THRESHOLD)
│   ├── sbc.py                     ← unchanged (Fpaa SBC recipe still defines pre-hold-off baseline)
│   └── paa_pi.py                  ← NEW — PAAPIConfig, resolve_paa_config, compute_fpaa
├── sensors/
│   └── pls.py                     ← MODIFIED — add pls_step_filtered (3-point MA per paper)
├── api.py                         ← MODIFIED — extend StepperState with PAA_pred_hist, PAA_true_hist; step_simulation gets 8 new optional args
└── constants.py                   ← MODIFIED — add PAA_PI_* defaults block

Note: `StepperState` is defined in `api.py` (not `core/types.py`); we keep it there.
The 3-point MA is already implemented inline in `simulation.py:335` for the scan-based
batch path; our `pls_step_filtered` is the stepper-side equivalent so step-by-step
callers get the same filtered prediction as scan callers.
```

**Per-step data flow:**

```
Raman spectrum (k)
   │
   ▼
pls.pls_step_filtered(spectrum, prev_two_filtered, k)
   │   raw = pls_step(spectrum)
   │   if k > 20:  filtered = (raw + prev[0] + prev[1]) / 3   ← MATLAB Substrate_prediction.m:13-15
   │   else:       filtered = raw                              ← warm-up
   ▼
PAA_pred[k] (filtered)
   │
   ├──────────────────────► append to stepper.PAA_pred_hist (4-slot rolling buffer)
   │
   ▼
paa_pi.compute_fpaa(t_now, h, fpaa_sbc, fpaa_prev,
                    paa_pred_hist, paa_true_hist, config)
   │
   ├─ if t_now < holdoff_h:           Fpaa = fpaa_sbc                  (open-loop)
   ├─ pv_for_err = paa_pred_hist[0:2] if error_source=="predicted" else paa_true_hist[0:2]
   ├─ pv_for_d   = paa_pred_hist[d:d+3] if d_source=="predicted" else paa_true_hist[d:d+3]
   │                  where d = d_delay_steps (0 or 1)
   ├─ err     = setpoint - pv_for_err[0]
   ├─ err_prev = setpoint - pv_for_err[1]
   └─ Fpaa = pid_controller(fpaa_prev, err, err_prev,
                            pv_for_d[0], pv_for_d[1], pv_for_d[2],
                            0.0, 150.0, Kp, Ti, Td, h)
   ▼
final_inputs.Fpaa
```

**Architectural choices baked in:**

1. **`paa_pi.py` is its own module**, not inlined in `api.py`. Hold-off + error/D source switching + warm-up handling has enough special-case logic to deserve isolation; trivial unit testability follows.
2. **D-input source is independently configurable** from error source. With `Td=0` (default) it's moot. When researchers turn `Td>0`, they need to be able to choose oracle or soft-sensor independently for D, otherwise we silently bias their experiments.
3. **History buffers live on `StepperState`** (Python-side), not as JAX-traced arrays. Same convention as existing `pH_H_hist`/`T_hist`. Carries the "Python lists in StepperState" smell forward; fixing that smell is the deferred redesign.
4. **No new override mechanism.** The 8 new args sit alongside existing `T_setpoint`/`pH_setpoint` knobs as flat scalars. We acknowledged in Section 1 of the discussion that `step_simulation` already has four overlapping override mechanisms; adding a fifth would worsen the smell. Keeping the same pattern is locally consistent and avoids inventing a third API while a fourth (the new RL env) is in motion.

---

## 3. Configurable surface

Eight new optional args added to `step_simulation`:

| Arg | Type | Default | Purpose |
|---|---|---|---|
| `paa_setpoint` | `float \| None` | `1250.0` mg/L (paper) | Per-step setpoint override. `None` → constant from `PAA_PI_*` block in `sim/constants.py`. |
| `paa_kp` | `float \| None` | `0.1` (MATLAB) | Proportional gain. |
| `paa_ti` | `float \| None` | `0.5` h (MATLAB) | Integral time constant. |
| `paa_td` | `float \| None` | `0.0` (PI mode = paper & MATLAB) | Derivative time constant. Set `>0` to activate D-on-PV. |
| `paa_holdoff_h` | `float \| None` | `25.0` h (paper) | Time before PI activates; SBC `Fpaa` runs until then. Set to `10.0` for MATLAB parity. |
| `paa_error_source` | `Literal["predicted", "true"] \| None` | `"predicted"` (paper) | PV source for **error** term. `"predicted"` = filtered soft-sensor. `"true"` = oracle PAA state (MATLAB). |
| `paa_d_source` | `Literal["predicted", "true"] \| None` | `"predicted"` (paper & MATLAB) | PV source for **D** term. Matters only if `paa_td>0`. |
| `paa_d_delay_steps` | `int \| None` | `1` (MATLAB) | D-input lookback offset. `0` = use `[k-1, k-2, k-3]` (clean). `1` = `[k-2, k-3, k-4]` (matches MATLAB `fctrl_indpensim.m:429-431`). Validated to `{0, 1}`; other values raise `ValueError`. |

Defaults give **paper-faithful** behavior (with `d_delay_steps=1` because the paper has no D term, so MATLAB-faithfulness is the only meaningful default for that knob).

**To reproduce literal MATLAB output:**

```python
step_simulation(stepper,
    paa_setpoint=1200.0,
    paa_holdoff_h=10.0,
    paa_error_source="true",
    # paa_d_source, paa_d_delay_steps already at MATLAB-matching defaults
)
```

**Constants module additions** (`sim/constants.py`):

```python
# PAA PI controller defaults
# Source: Goldrick et al. 2019, "Section 5.1 Control stage" (paper line 297).
# MATLAB shipped values diverge from the paper; see paa_pi.py docstring for rationale.
PAA_PI_SETPOINT      = 1250.0    # mg/L  (paper Fig. 6C; MATLAB ships 1200)
PAA_PI_KP            = 0.1       #       (MATLAB fctrl_indpensim.m:437)
PAA_PI_TI            = 0.5       # h     (MATLAB fctrl_indpensim.m:437)
PAA_PI_TD            = 0.0       #       PI, not PID
PAA_PI_HOLDOFF_H     = 25.0      # h     (paper line 297; MATLAB ships 10h)
PAA_PI_FPAA_MIN      = 0.0       # L/h
PAA_PI_FPAA_MAX      = 150.0     # L/h
PAA_PI_D_DELAY_STEPS = 1         #       Default to MATLAB indexing for off-script Td>0 experiments
```

---

## 4. Why we keep both error modes (canonical rationale)

**This block is the canonical version. It is copied verbatim into:**
- The docstring on `paa_error_source` (and its companion `paa_d_source`) in `step_simulation` and `paa_pi.compute_fpaa`
- A comment block above `PAA_PI_*` in `sim/constants.py`
- The body of the implementation commit (commit 2 — see Section 8)
- The PR description (see Section 11)

The block:

> **Why both `"predicted"` and `"true"` are exposed:**
>
> The paper (Goldrick et al. 2019, Section 5.1, "Control stage") is explicit that the PI loop's PV is the filtered Raman soft-sensor — that's the entire point of the PAT/QbD argument the paper makes. A real plant operator has no access to the true PAA state in real-time; the soft-sensor is what makes closed-loop control physically realizable. Therefore `"predicted"` is the default and is the correct mode for any RL training where the policy is meant to transfer to a real plant.
>
> However, the shipped MATLAB simulator (`fctrl_indpensim.m:405-410`) ships with `PAA_err = PAA_sp - X.PAA.y(k-1)` — i.e., error built from the **true** ODE state, not the soft-sensor. This appears to be a half-finished migration: the commented-out lines `fctrl_indpensim.m:418-419` show the author was in the middle of switching to `X.PAA_pred.y` for the error too, paired with a D-input window at `k-2/k-3/k-4` that is internally consistent with that older error indexing. The shipped code has the new error window (`k-1, k-2`) but the orphaned old D-window (`k-2, k-3, k-4`).
>
> Several published RL/control studies use the MATLAB simulator as-is. If they did not patch this line, their controllers had silent oracle access to the true PAA — meaning their reported policies may not transfer to a plant where only the soft-sensor is available. The `"true"` mode is preserved so we can:
>   1. Reproduce those studies bit-for-bit (within ODE/RNG tolerance) and verify the discrepancy.
>   2. Run controlled ablations (`"predicted"` vs `"true"`) to quantify the bias.
>
> `paa_d_source` and `paa_d_delay_steps` are exposed for the same reason: any study that enabled `Td>0` could have inherited the MATLAB's hybrid wiring or modified it.
>
> **Use `"predicted"` for any controller you intend to deploy. Use `"true"` only for replication studies.**

---

## 5. Algorithm

### 5.1 `sensors/pls.py` — add `pls_step_filtered`

Stateful entry point that wraps the existing stateless `predict_paa`:

```python
def pls_step_filtered(
    spectrum: Float[Array, "N"],
    prev_filtered: tuple[float, float],   # (k-1, k-2) filtered predictions
    k: int,                               # current step
) -> Float[Array, ""]:
    """PLS prediction with 3-point moving average (paper Section 5.1).

    Matches MATLAB Substrate_prediction.m:13-15:
        if j > 20:
            X.PAA_pred.y(j) = (X.PAA_pred.y(j-1) + X.PAA_pred.y(j-2) + X.PAA_pred.y(j)) / 3
    The `j > 20` gate is a warm-up window: averaging requires two prior filtered samples.
    """
    raw = pls_step(spectrum)
    return jnp.where(
        k > 20,
        (raw + prev_filtered[0] + prev_filtered[1]) / 3.0,
        raw,
    )
```

`pls_step` (raw) stays unchanged — anyone wanting unfiltered PLS output uses it directly. Only `step_simulation` calls the filtered variant.

### 5.2 `sim/api.py` — `StepperState` extension

Add two fields, mirroring the existing `pH_H_hist` / `T_hist` convention:

```python
PAA_pred_hist: tuple[float, float, float, float]   # (k-1, k-2, k-3, k-4) FILTERED soft-sensor
PAA_true_hist: tuple[float, float, float, float]   # (k-1, k-2, k-3, k-4) true ODE state
```

**Why 4 slots:**
- Error needs slots `[0, 1]`.
- D-on-PV with `d_delay_steps=0` needs `[0, 1, 2]`; with `d_delay_steps=1` needs `[1, 2, 3]`.
- Slot `[3]` only used when `d_delay_steps=1`. With `d_delay_steps=0`, slot 3 is dead but the cost (32 bytes per stepper) is negligible.

**Initialization:** all four slots = initial PAA value (`x0.PAA`). Matches the MATLAB special-case `if(k==1 || k==2): use X.PAA.y(1)` for both samples.

**Rolling per step** (Python-side, in `step_simulation`):
```python
new_PAA_pred_hist = (new_filtered_pred,
                    stepper.PAA_pred_hist[0],
                    stepper.PAA_pred_hist[1],
                    stepper.PAA_pred_hist[2])
new_PAA_true_hist = (float(new_state.PAA),
                    stepper.PAA_true_hist[0],
                    stepper.PAA_true_hist[1],
                    stepper.PAA_true_hist[2])
```

### 5.3 `sim/control/paa_pi.py` — controller wrapper (NEW)

```python
"""PAA PI controller with paper-faithful and MATLAB-parity modes.

Wraps the generic pid_controller (control/pid.py) with PAA-specific logic:
hold-off period, error/D source switching, default gain resolution.

[Full "why both modes" rationale block from Section 4 lives here verbatim]
"""
from typing import Literal, NamedTuple
import jax.numpy as jnp
from penicillin_gym.sim.control.pid import pid_controller
from penicillin_gym.sim.constants import (
    PAA_PI_SETPOINT, PAA_PI_KP, PAA_PI_TI, PAA_PI_TD,
    PAA_PI_HOLDOFF_H, PAA_PI_FPAA_MIN, PAA_PI_FPAA_MAX,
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
        raise ValueError(f"paa_error_source must be 'predicted' or 'true', got {es!r}")
    if ds not in ("predicted", "true"):
        raise ValueError(f"paa_d_source must be 'predicted' or 'true', got {ds!r}")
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


def compute_fpaa(
    *,
    t_now: float,
    h: float,
    fpaa_sbc: float,                                              # SBC baseline at current k
    fpaa_prev: float,                                             # u_{k-1}
    paa_pred_hist: tuple[float, float, float, float],             # (k-1, k-2, k-3, k-4) filtered
    paa_true_hist: tuple[float, float, float, float],             # (k-1, k-2, k-3, k-4) true
    config: PAAPIConfig,
) -> float:
    """Compute Fpaa for this step.

    Returns SBC baseline if t_now < holdoff_h. Otherwise runs PI on the configured
    error/D source. D term is gated off when td=0 (default) by pid_controller's
    PID_TD_MIN_THRESHOLD check, so paa_d_source and paa_d_delay_steps are moot in PI mode.
    """
    if t_now < config.holdoff_h:
        return fpaa_sbc

    pv_err_hist = paa_pred_hist if config.error_source == "predicted" else paa_true_hist
    err = config.setpoint - pv_err_hist[0]
    err_prev = config.setpoint - pv_err_hist[1]

    pv_d_hist = paa_pred_hist if config.d_source == "predicted" else paa_true_hist
    d = config.d_delay_steps
    yk, yk1, yk2 = pv_d_hist[d], pv_d_hist[d + 1], pv_d_hist[d + 2]

    return float(pid_controller(
        uk1=fpaa_prev, ek=err, ek1=err_prev,
        yk=yk, yk1=yk1, yk2=yk2,
        u_min=config.fpaa_min, u_max=config.fpaa_max,
        Kp=config.kp, Ti=config.ti, Td=config.td, h=h,
    ))
```

Two functions, separate concerns: `resolve_paa_config` owns the priority logic (`None` → constant), `compute_fpaa` owns the control logic. Both trivially testable.

### 5.4 `sim/api.py:step_simulation` — wiring

Insert into the `inputs is None` branch, between the existing pH/T PIDs and `final_inputs` assembly (after current line ~1114):

```python
# After existing pH/T PID block:
Fb, Fa, Fc, Fh = run_all_pid_controllers(stepper, k, h, pH_sp, T_sp)

# NEW: PAA PI (overrides SBC Fpaa once t >= holdoff_h)
paa_config = resolve_paa_config(
    setpoint=paa_setpoint, kp=paa_kp, ti=paa_ti, td=paa_td,
    holdoff_h=paa_holdoff_h,
    error_source=paa_error_source, d_source=paa_d_source,
    d_delay_steps=paa_d_delay_steps,
)
Fpaa = compute_fpaa(
    t_now=t_end, h=h,
    fpaa_sbc=Fpaa,                                       # value set from SBC above
    fpaa_prev=stepper.last_inputs.Fpaa,
    paa_pred_hist=stepper.PAA_pred_hist,
    paa_true_hist=stepper.PAA_true_hist,
    config=paa_config,
)

# Then existing fault application + final_inputs assembly proceeds unchanged
```

History rolling at the bottom (parallel to existing pH/T history rolling — see Section 5.2 for code).

The new filtered prediction is computed wherever the existing Raman pipeline currently produces the unfiltered prediction; that producer flips to `pls_step_filtered`, with `prev_filtered=stepper.PAA_pred_hist[:2]`.

---

## 6. Testing strategy

Four layers. Each answers a different question.

### 6.1 Layer 1 — Unit tests (pure functions)

| Function | Tests |
|---|---|
| `pls_step_filtered` | (a) `k <= 20`: returns raw, prev ignored. (b) `k > 20`: returns mean of (raw, prev[0], prev[1]). (c) Linearity in spectrum scaling when warm. (d) JIT-compiles with `k` as static int. |
| `resolve_paa_config` | (a) `None` for each arg → constant from the `PAA_PI_*` block in `sim/constants.py`. (b) Explicit value passes through. (c) `d_delay_steps ∉ {0, 1}` → `ValueError`. (d) Invalid `error_source`/`d_source` literal → `ValueError`. |
| `compute_fpaa` | (a) `t_now < holdoff_h` → returns `fpaa_sbc`. (b) Activation boundary at `t_now == holdoff_h`. (c) Saturation: huge positive error → `fpaa_max=150`. (d) Saturation: huge negative error → `fpaa_min=0`. (e) `error_source` switching: identical predicted and true histories → identical output; differing histories → differing output. (f) `d_delay_steps` invariance under `td=0`: any value → identical output. (g) Steady state: `PV = setpoint` → error = 0 (P term zero). |

### 6.2 Layer 2 — Integration tests (a few stepper steps)

- **Hold-off honored:** with `holdoff_h=2.0, h=0.2`, steps 1-10 use SBC; steps 11+ use PI output.
- **History buffers roll correctly:** after N steps, `PAA_pred_hist[0]` matches the most-recent prediction, `PAA_pred_hist[3]` matches N-4 steps ago (or initial value if N<4). Same for `PAA_true_hist`.
- **Argument plumbing:** call `step_simulation(..., paa_setpoint=900.0)` and verify `paa_config.setpoint=900.0` reaches the controller. Repeat for each of the 8 knobs.
- **`inputs is not None` branch unaffected:** when caller passes their own `ControlInputs`, the PAA PI is bypassed and `Fpaa` comes from `inputs.Fpaa`.

### 6.3 Layer 3 — Regression fixtures (full deterministic batches)

Two fixtures committed to `tests/fixtures/paa_pi/`. Fixed seed, no disturbances.

- **`paper_mode_default.npz`:** all PAA knobs at `None`. Snapshots `Fpaa[t]`, `PAA[t]`, `PAA_pred[t]`, `P[t]`. Locks "what paper-mode looks like."
- **`matlab_parity.npz`:** `paa_setpoint=1200, paa_holdoff_h=10.0, paa_error_source="true"` (other knobs at MATLAB-matching defaults). Snapshots same channels.

CI runs both, fails on drift beyond `atol=1e-6, rtol=1e-5`. Intentional changes regenerate fixtures as part of the PR.

### 6.4 Layer 4 — MATLAB/Octave oracle comparison

The strongest validation we can produce. `tests/oracle_data.mat` (already committed in repo) is a MATLAB-generated reference batch.

```
1. scipy.io.loadmat('tests/oracle_data.mat')
   → inspect Ctrl_flags.Raman_spec value
2a. If Raman_spec == 2:
       use it directly. Compare with rtol=1e-3, atol=1e-2.
2b. If Raman_spec != 2:
       run indpensim_run.m via Octave to regenerate the oracle.
       Document Octave + signal/odepkg versions in fixture metadata.
       Same comparison tolerances (loose enough to absorb ODE/RNG drift).
       Existing scripts/octave_*.m files are precedent for the team's Octave workflow.
```

Run our sim in MATLAB-parity mode (`paa_setpoint=1200, paa_holdoff_h=10.0, paa_error_source="true"`) with the same batch parameters as the oracle. Channel-by-channel comparison.

**Pass criterion:** pre-activation `Fpaa` exactly matches the SBC schedule on both. Post-activation, trajectories follow within tolerance with no divergent drift over 230h.

**Note on Octave numerics:** Octave's `ode15s` and MATLAB's `ode15s` are different implementations of the same BDF method; agreement is typically ~1e-4 per step, accumulating to ~1e-2 over a batch. RNG streams differ entirely. The control law itself is bit-identical. Calling the mode "MATLAB-parity" remains accurate even when the oracle came from Octave — the controller logic matches; only the simulator's ODE/RNG layer differs by tolerable amounts.

### Out-of-scope for testing this PR

- Bit-for-bit numerical match between paper mode and any external reference (no such reference exists).
- Closed-loop stability proofs.
- RL-environment tests (the new RL env is rebuilding separately and tests live there).
- `paa_d_delay_steps > 1` — rejected at validation; one unit test confirms the rejection.

Test count estimate: ~15-18 unit tests, ~4-5 integration tests, 2 regression fixtures, 1-2 oracle comparison tests. CI surface should run under 60s.

---

## 7. Implementation phasing

### 7.1 Branch & PR

The PAA PI port goes on the **same** PR as `refactor/package-layout-reorg` (per author preference). Acknowledged tradeoff: review surface widens (16 → ~19 commits, two unrelated kinds of work mixed). Mitigation: tight commit boundaries (Section 7.2) so reviewers can read the port in isolation from the layout work.

### 7.2 Commit phasing

Three commits, each independently buildable and testable.

| # | Commit subject | Touches | Tests added |
|---|---|---|---|
| 1 | `feat(sim): add PAA PI defaults and history buffers` | `sim/constants.py` (+`PAA_PI_*` block with comment-block rationale), `sim/core/types.py` (+`PAA_pred_hist`, `PAA_true_hist`), `sim/sensors/pls.py` (+`pls_step_filtered`) | Layer 1 tests for `pls_step_filtered`. StepperState init test with new fields. |
| 2 | `feat(sim): add PAA PI controller with paper/MATLAB parity modes` | `sim/control/paa_pi.py` (NEW). **This commit's body contains the full Section 4 rationale block verbatim.** | Layer 1 tests for `resolve_paa_config` and `compute_fpaa`. |
| 3 | `feat(sim): wire PAA PI into step_simulation` | `sim/api.py:step_simulation` (+8 args, +PI call site, +history rolling). Regression fixtures committed. Layer 4 oracle test added. | Layer 2 integration, Layer 3 regression, Layer 4 oracle. |

### 7.3 Risks & mitigations

| Risk | Likelihood | Mitigation |
|---|---|---|
| `tests/oracle_data.mat` was generated with `Raman_spec ≠ 2` (PI never active) | Medium-high. MATLAB's typical `indpensim_run.m` ships `Raman_spec=0`. | First step of commit 3 inspects the file. If `Raman_spec≠2`, regenerate via Octave using existing `scripts/octave_*.m` as recipes for env setup, OR fall back to a synthetic oracle: run our sim in MATLAB-parity mode and hand-verify against MATLAB control law arithmetic on a few sampled steps. |
| Octave-regenerated oracle drifts beyond tolerance | Low | Tolerances already loose. If insufficient, document actual drift and loosen further with explanation in fixture metadata. |
| `PAA_*_hist` rolling breaks JIT through `_solve_step_jitted` | Low | History buffers live on `StepperState` (Python-side), not in the JAX-traced ODE step. Same pattern as existing `pH_H_hist`/`T_hist`. |
| Adding 8 args to `step_simulation` makes the function objectively worse | Medium | Acknowledged. Documented as deferred-redesign cost (Section 9). |
| 3-point MA in predictor changes existing PLS prediction outputs | Medium | `pls_step` (raw) stays unchanged — `pls_step_filtered` is a *new* function. Existing callers see no change. |
| MATLAB-parity test passes but paper-mode produces nonsense | Low | Layer 3 regression fixture committed with paper-mode defaults — divergent behavior shows up immediately in `Fpaa[t]` / `PAA[t]` plots vs visual sanity. |

---

## 8. Known deviations from MATLAB

These are explicit, documented, and cited so future readers don't mistake them for bugs.

1. **Default setpoint = 1250 mg/L (paper) vs MATLAB 1200.** Configurable via `paa_setpoint`.
2. **Default hold-off = 25 h (paper) vs MATLAB 10 h.** Configurable via `paa_holdoff_h`.
3. **Default error source = filtered soft-sensor (paper) vs MATLAB true ODE state.** Configurable via `paa_error_source`.
4. **D-input window:** when reproducing MATLAB output with `Td>0`, set `paa_d_delay_steps=1` (default — matches MATLAB `fctrl_indpensim.m:429-431`). Set `0` for the cleaner `[k-1, k-2, k-3]` window. With `Td=0` (paper, MATLAB) this knob is irrelevant.
5. **D-input source:** both paper and MATLAB use the soft-sensor for D-input. Our default matches both. The `paa_d_source="true"` mode is a research-only ablation; no published study using IndPenSim is known to use it.

The MATLAB's own divergence from the paper (items 1-3) is the smoking gun for why the controller was a half-finished migration when shipped — see Section 4.

---

## 9. Non-goals & follow-up work

Explicitly NOT in this PR:

| Non-goal | Why deferred | Where it goes instead |
|---|---|---|
| Action-space integration | RL env being rebuilt elsewhere; that consumer drives its own integration | Spec for new RL env (separate project) |
| `step_simulation` API redesign (collapse 4 override mechanisms) | Needs new RL env's requirements to drive design | Separate spec, triggered when new RL env lands |
| Closing other loops (DO₂, viscosity, P) as PIs | Not asked for; paper has no controllers for these | Future work |
| Anti-windup on PAA integral | Paper & MATLAB don't have it; saturation clipping in `pid_controller` is sufficient | Could be added if Td>0 experiments hit windup |
| Setpoint scheduling / time-varying setpoint | Per-step override already supported via `paa_setpoint` | Already covered |
| `paa_d_delay_steps > 1` | No replication target needs it | Hard rejected at config validation |
| Stateful PLS predictor as Equinox module | Architectural cleanup, not feature work | Deferred; current stateless+caller-buffered approach matches existing patterns |
| Removing the dead PV wiring from MATLAB faithfulness | We're explicitly preserving it via `paa_d_source` + `paa_d_delay_steps` | This IS the design |

**Forward-look:** after this port, the natural next steps are: (1) the deferred `step_simulation` API redesign, blocked on the new RL env's requirements; (2) generalizing per-loop control configuration to pH and temperature once those need agent-tunable gains; (3) optionally promoting the 3-point MA into the PLS predictor as a stateful Equinox module if other consumers of `PAA_pred` materialize. None of these are urgent. This PR does not attempt them.

---

## 10. Commit message draft (commit 2)

```
feat(sim): add PAA PI controller with paper/MATLAB parity modes

Adds compute_fpaa() and resolve_paa_config() in sim/control/paa_pi.py.
Wraps the generic pid_controller with PAA-specific logic: hold-off
period, error/D source switching, default gain resolution.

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
```

---

## 11. PR description draft

```markdown
## PAA PI controller port (MATLAB → JAX)

Closes the loop on PAA concentration in the JAX simulation, replacing the
open-loop SBC `Fpaa` schedule once a hold-off period elapses. Controller
is a direct port of the PI loop described in Goldrick et al. 2019
(IndPenSim paper, Section 5.1, "Control stage").

### Defaults match the paper

- Setpoint: 1250 mg/L
- Hold-off: 25 h
- PV source for error: filtered Raman soft-sensor (3-point MA)
- Gains: Kp=0.1, Ti=0.5, Td=0 (PI mode)
- `Fpaa` saturation: [0, 150] L/h

### MATLAB-parity mode is preserved as opt-in

```python
step_simulation(stepper,
    paa_setpoint=1200.0,
    paa_holdoff_h=10.0,
    paa_error_source="true",
)
```

### Why both modes exist

[Full rationale block from Section 4 of the spec — copied verbatim]

### What's in this PR

| Commit | Adds |
|---|---|
| 1 | `PAA_PI_*` defaults block in `sim/constants.py`. `PAA_pred_hist`/`PAA_true_hist` on `StepperState`. `pls_step_filtered` in `sim/sensors/pls.py`. |
| 2 | `sim/control/paa_pi.py` — `PAAPIConfig`, `resolve_paa_config`, `compute_fpaa`. |
| 3 | `step_simulation` wiring (8 new optional args). Regression fixtures. MATLAB/Octave oracle comparison test. |

### Test layers

1. Unit tests on each pure function (~15-18 tests).
2. Integration tests on a few `step_simulation` steps (~4-5 tests).
3. Regression fixtures committed for paper-mode and MATLAB-parity-mode (locked at `atol=1e-6, rtol=1e-5`).
4. MATLAB oracle comparison via `IndPenSim_V2.01/oracle_data.mat`, MATLAB-parity mode, `rtol=1e-3, atol=1e-2`.

### Known deviations from MATLAB

[8 lines from Section 8]

### Non-goals (explicitly deferred)

- Action-space integration (handled in the new RL env separately)
- `step_simulation` API redesign (deferred — see spec Section 9)

### Spec

`docs/superpowers/specs/2026-04-25-paa-pi-port-design.md` has the full design rationale, algorithm, and decision history.
```

---

## 12. Approval & sign-off

This spec was developed via interactive brainstorming on 2026-04-25 between Ahmed (project owner) and Claude. Key contested decisions and their resolutions:

- **Use of true vs predicted PAA for error term:** discovered the MATLAB ships a buggy/unfinished migration; default to paper-faithful (`"predicted"`) but preserve `"true"` for replication. Both error and D source independently configurable (Section 3, Section 4).
- **Whether to expose `paa_d_delay_steps`:** initially proposed not to (YAGNI), reversed after recognizing the inconsistency with exposing `paa_td` (Section 5.3 amendment in the discussion).
- **Default for `paa_d_delay_steps`:** `1` (MATLAB) rather than `0` (clean). Paper has no D term; MATLAB-faithfulness is the meaningful default for the only case where the knob matters.
- **`step_simulation` redesign:** acknowledged as needed but explicitly deferred. New RL env's requirements should drive that redesign (Section 9).
- **Octave vs MATLAB for oracle generation:** acceptable; tolerances already loose enough (Section 6.4).
- **Branch strategy:** bundled with `refactor/package-layout-reorg` PR per author preference, despite scope-mixing concern (Section 7.1).
