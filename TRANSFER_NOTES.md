# Transfer notes: penicillin-gym to PenicillinX

Working document for the transfer PR. Delete once the PR is merged.

## What this branch does

Moves the JAX simulator and its gym-style environment out of
`omarbay/penicillin-gym` into `omarbay/PenicillinX` as a standalone package,
brings the unmerged fixes with it, and closes the bugs found on the way.

History is preserved: 114 commits from six contributors, merged with
`--allow-unrelated-histories` so authorship survives. Ported fixes are
committed under their original authors.

## Which branch became the base, and why

`penicillin-gym` had diverged into three lines that were never merged.

| Line | Author | Date | What it holds |
|---|---|---|---|
| `refactor/jit-step` | Ahmed Samir | Apr 2026 | src layout, one shared `step()` body, PAA PI port, Raman/PLS wiring, MATLAB parity tests |
| `fix/*` off `main` | Max | Jul 2026 | five independent fixes |
| `web` | Zach / Turnip | May-Jul 2026 | web app, plus a rewrite of 12 simulator files |

**`refactor/jit-step` is the base.** It is the only line with a single step
body shared by the batched and step-by-step paths, and the only one with
MATLAB parity tests for the parameters, recipe tables, PID, all eight fault
types and the growth-rate rule.

**The `web` line was not merged.** Its "web V2" commit rewrote 12 simulator
files and dropped `main`'s Raman/PLS wiring. Checking every changed file
against the whole history showed that none of its simulator content was
unique work: the closest earlier version of each file matched exactly, so the
rewrite re-applied older versions on top of newer ones. Only one thing in
that line existed nowhere else, and it was ported by hand: `SolverFailure`.

## Decisions taken

| Decision | Choice |
|---|---|
| Scope | Simulator plus the thin gym. The MCP tool surface and the orchestrator services (analysis, economics, harvest) stay with the agent stack. |
| RK4 | Not ported. It was unstable, and an unknown solver name is now an error rather than a silent fallback to Dopri5. |
| Precision | Adjustable. float32 default, float64 via `PENICILLINX_PRECISION` or `set_precision()`. |
| Licence | Deferred. Recorded as unsettled in the README. |
| pH PID quirk | Selectable via `ph_pid_mode`. See below. |

### The pH PID quirk

MATLAB builds its two pH error terms inconsistently:

```matlab
:44  ph_err  = pH_sp - (-log(X.pH.y(k-1))/log(10)) + pH_sensor_error
:45  ph_err1 =       - (-log(X.pH.y(k-2))/log(10)) + pH_sensor_error
```

Line 45 omits `pH_sp`. It looks like an upstream slip, but it is what the
reference does, and it shifts the acid and base increments by about
`Kp * pH_sp` per step. The port had quietly corrected it.

`SimulationConfig.ph_pid_mode` now selects `"matlab"` or `"corrected"`,
because the two answer different questions: reproducing the benchmark, or
controlling the plant sensibly. The default is `"matlab"`, set by measurement against
`tests/oracle_data.mat` rather than by preference: it wins 20 of 21 error
metrics across S, P, X, V, DO2, T and pH.

| channel | metric | corrected | matlab |
|---|---|---|---|
| pH | mean rel. | 2.05e-4 | **3.70e-7** |
| V | RMSE | 22.4 L | **0.21 L** |
| X | RMSE | 5.84e-3 | **4.64e-4** |
| P | RMSE | 6.38e-3 | **1.61e-3** |

The port's "correction" was a real departure from the benchmark.

## Bugs found and fixed during the transfer

These were not on anyone's list. Each has a test that fails without the fix.

1. **A failed solve could hang the caller.** Porting Max's `throw=False` fix
   (needed so one bad lane does not kill a whole vmap call) silently removed
   the exception that single-stream callers depend on. The state came back as
   `inf`, so `while volume > heel` never terminated; `test_solver_crashes.py`
   stalled on exactly this. The eager path now raises again while the
   vectorised path keeps its `inf` flag.

2. **Overflow discharge did nothing under direct actuator control.**
   `step_simulation` ignores `feed_overrides` whenever `ControlInputs` is
   passed, but the port wrote the discharge there unconditionally. Nothing was
   discharged while the accounting still counted the broth as removed, so a
   run could report penicillin carried out that never left the vessel.

3. **An unknown solver name silently ran Dopri5.** `test_solver_selection_rk4`
   was the proof: it claimed to exercise RK4, which does not exist in this
   layout, and had been passing on Dopri5.

4. **The float32 default was never tested.** 14 test modules turned float64 on
   at import, and pytest imports every module during collection, so the whole
   suite always ran in float64 whatever was selected. Tests asserting float64
   passed only as a side effect of collection order and failed when run alone.
   Precision is now set once in `conftest.py` from the environment, and CI
   runs both.

5. **Arrays pinned to float64 regardless of the setting.** Under the float32
   default JAX truncated them and warned on every call.

## Still open

Not addressed here, and listed in the README.

- **Sensor faults 7 and 8 are inert.** `T_error` and `pH_error` are computed
  and never added to the PID error, so two of the eight fault scenarios do
  nothing.
- **The state floor clamps all 33 states**; MATLAB clamps 1 to 31.
- **The batched call still loops in Python** to prepare inputs and unpack
  outputs. On an A40 that loop was about 93 % of a 2,048-batch call. The new
  `test_vmap_sequential_parity.py` is the guard for fixing it.

Each is a physics or performance change that will move trajectories, so each
deserves its own PR with its own MATLAB comparison rather than riding along
with the transfer.

## Checks

```bash
pytest -q                                   # float64
PENICILLINX_PRECISION=float32 pytest -q     # the default users get
```

CI runs both, plus ruff in report-only mode until the lint backlog is cleared.
