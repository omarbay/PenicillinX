# Handoff — mu_X decline protection: MATLAB-parity fixes

**Date:** 2026-04-25
**Branch:** `feature/paa-pi-port`
**Status:** Implemented + tested locally; not yet committed.

---

## TL;DR

Two parity bugs in the JAX port of MATLAB's mu_X decline kick (the `* 5.0`
on `mux_max` triggered by ≥63 declining diffs in the muX history) were
fixed. Both call sites (`_scan_core` JIT path and `step_simulation`
eager path) now match `IndPenSim_V2.01/indpensim.m:182-201`. Logic
extracted into `_apply_mux_decline_protection` (eager numpy) so the
behaviour is unit-testable.

The previously-feared "JAX port-specific addition" framing was **wrong** —
the `* 5.0` factor itself is a faithful copy of MATLAB. The JAX port
just deviated in two narrow ways from the MATLAB original.

## MATLAB reference (oracle)

Extracted from `git show 4aea468:IndPenSim_V2.01/indpensim.m` lines
182-201 (the `IndPenSim_V2.01/` directory was deleted in commit
`fa21028`; recover from history if needed):

```matlab
 if Ctrl_flags.Inhib ==1 || Ctrl_flags.Inhib ==2
  % If the Temperature or pH results is off set-point for k> 40
  % mu_x(max) is reduced to current value
  ...
 if k > 65
      a1 =  diff((X.mu_X_calc.y((k-65:k-1),1)));
      a2 = a1<0;
      if sum(a2) >= 63
          p(2) = X.mu_X_calc.y(k-1).*5; % Changing mu_X to current minimum value
      end
  end
end
```

`p(2)` = `mux_max` (per `Parameter_list.m:5`). Note the misleading
comments ("reduced", "current minimum value") next to a `* 5` operation
— **this naming confusion originates upstream**, not in the port.

## Bugs fixed

### Bug 1 — Missing `Ctrl_flags.Inhib` gate
MATLAB only runs the block when `Inhib in {1, 2}`. JAX ran it
unconditionally. Affects every batch run with `inhib_mode=0`.

### Bug 2 — Off-by-one on the source value
MATLAB uses `X.mu_X_calc.y(k-1)` — the most-recent past value. In the
JAX buffers (newest at `[-1]`), that maps to `muX_hist[-1]`. The port
used `muX_hist[-2]` (one step too old). Affects every batch where the
kick fires at all (late-batch, declining biomass).

## Changes

| File | Change |
|------|--------|
| `src/penicillin_gym/sim/api.py` | Added `_apply_mux_decline_protection` helper with full MATLAB reference in docstring; refactored `step_simulation` to call it. |
| `src/penicillin_gym/sim/simulation.py` | Inlined matching fix in `_scan_core` (jnp ops; `inhib_flag` is a static argname so a Python `if` is fine). Comment cross-references the helper. |
| `tests/test_mux_decline_parity.py` | New file: 7 tests covering Inhib gate, off-by-one, and threshold gates. |

Diff scope: `+71 / -13` across the two source files.

## Tests

```
tests/test_mux_decline_parity.py
  TestInhibGate
    test_inhib_zero_skips_kick                        PASSED
    test_inhib_one_or_two_applies_kick[1]             PASSED
    test_inhib_one_or_two_applies_kick[2]             PASSED
  TestOffByOne
    test_uses_most_recent_value                       PASSED
    test_distinguishes_last_two_values                PASSED
  TestThresholdGates
    test_below_step_threshold_skips                   PASSED
    test_few_declining_diffs_skips                    PASSED
```

Full suite: `399 passed, 3 skipped, 2 xfailed in 74.06s` — no
regressions. In particular the existing PAA PI MATLAB-parity fixtures
(`c8960e1`, `da9a625`) still hold.

## What this changes for downstream consumers

- **RL training/eval.** Default `inhib_mode=2`, so Bug 2 affects every
  batch where the kick fires (late-batch with monotonically declining
  biomass). The kick now uses a slightly-newer value, so `mux_max`
  during the kick is a touch lower (the muX history is decreasing —
  newer = smaller). Net effect: marginally slower late-batch X growth
  → marginally lower end-of-batch P. **Re-run any cached
  KPI/yield baselines.**
- **`inhib_mode=0` consumers.** Previously got phantom `* 5.0` kicks
  late-batch; now they don't. End-of-batch P will be different (likely
  higher, since the kick was suppressing default `mux_max=0.41` down to
  ~0.005 once it fired).

## Things deliberately NOT changed

These are findings worth flagging to upstream maintainers but not
fixed locally — the goal here was MATLAB-parity, not improving on
MATLAB:

1. **`MUX_HISTORY_LENGTH = 66` vs MATLAB's 65.** MATLAB
   `(k-65:k-1)` slices 65 elements; we keep 66. The constants
   comment in `constants.py:291` ("MATLAB indpensim.m uses a
   66-element history; kept here to match exactly") is wrong on the
   count. Diff arithmetic still satisfies `≥63` threshold either
   way, so the trigger semantics are equivalent in practice.
2. **Misleading `MUX_REDUCTION_*` constant names** and "reduce"
   comments. Inherited from MATLAB. Renaming would diverge from
   upstream symbol parity. Worth a coordinated rename if/when
   upstream agrees.
3. **`k > 65` is unit-naive.** With `ODE_SUBSTEPS=20`, k=65 ≈ 3.25 h
   into a 230 h batch. The "late-batch" framing only holds because
   the declining-window condition rarely satisfies until late, not
   because the `k` gate itself is late. Same as MATLAB.

## Next steps for next session

1. **Commit.** Suggested message:
   ```
   fix(sim): MATLAB parity for mu_X decline kick

   - Gate the kick on Ctrl_flags.Inhib in {1, 2} (was unconditional)
   - Use muX_hist[-1] (= MATLAB X.mu_X_calc.y(k-1)) instead of [-2]

   Both deviations diagnosed by comparing against
   IndPenSim_V2.01/indpensim.m:182-201 (commit 4aea468).
   Extract _apply_mux_decline_protection helper for testability.
   ```
2. **Re-baseline KPIs.** Any cached end-of-batch P / kg-yield numbers
   from before this fix are slightly off for default `inhib_mode=2`
   runs and meaningfully off for `inhib_mode=0` runs.
3. **(Optional, separate PR)** Open an upstream issue noting (a) the
   constant-name/comment confusion and (b) the 65-vs-66 history
   length mismatch. The `* 5.0` factor itself is upstream behaviour
   — don't ask them to "fix" it; ask whether the names should be
   `MUX_BOOST_*`.
4. **(Optional)** Add an integration test that runs a full batch with
   `inhib_mode=0` for ~70 steps and asserts the trajectory differs
   from `inhib_mode=0`-pre-fix snapshots, to lock in the gate at
   the system level.

## Files to read for context

- `src/penicillin_gym/sim/api.py:89` — `_apply_mux_decline_protection`
  helper with full MATLAB reference in docstring.
- `src/penicillin_gym/sim/api.py:1351-1359` — eager call site in
  `step_simulation`.
- `src/penicillin_gym/sim/simulation.py:252-265` — JIT scan call site
  in `_scan_core`.
- `tests/test_mux_decline_parity.py` — new tests.
- `git show 4aea468:IndPenSim_V2.01/indpensim.m` — MATLAB oracle.
