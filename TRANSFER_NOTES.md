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
| Precision | Adjustable. float64 default (the MATLAB-checked setting), float32 via `PENICILLINX_PRECISION` or `set_precision()`. |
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

4. **float32 was never tested, and the skip was load-bearing.** 14 test
   modules turned x64 on at import, and pytest imports every module during
   collection, so the suite always ran float64 whatever was selected. Tests
   asserting float64 passed only as a side effect of collection order.
   Precision is now set once in `conftest.py`, defaulting to the package
   default, and CI runs both.

   Turning float32 on exposed the second half: every parity module was
   auto-marked `requires_float64`, so a float32 run skipped 242 tests and
   proved only that the code ran. Running them anyway gave 33 failures, and
   all 33 were float64-era tolerances or stale dtype assertions, not physics:
   `test_pid_parity` deltas of 2.8e-9 to 5.5e-8 relative against `rel=1e-9`;
   `test_pls_filtered` at 4.3e-9 against `tol=1e-10`; `test_step_scan_parity`
   at 1.13e-6 against `RTOL=1e-6`, which is about eight float32 ulp.

   Tolerances now follow the precision in force (`tests/precision_tol.py`).
   The float32 skip list is **14 modules down to 3** — `test_pls.py`,
   `test_pls_filtered.py` and `test_raman.py`, which build float64 inputs on
   purpose and check analytic identities at `rtol=1e-12`. float32 is now
   genuinely compared against the MATLAB reference.

5. **What float32 actually costs, measured.** Against the MATLAB oracle with
   state, parameters and disturbances all loaded from the reference `.mat`
   (no random draws): every state channel — S, P, X, V, DO2, pH, T, O2,
   CO2outgas, Fs, Fg — matches inside the same 3 % used for float64. The
   control outputs do not: `Fc` differs from MATLAB on 3 of 1150 samples in
   float64 against **427 of 1150** in float32, because the controllers switch
   on deadband crossings and a tiny trajectory difference moves a crossing to
   the next timestep. `T`, the variable `Fc` regulates, still tracks within
   3 %. `test_oracle.py` therefore runs in both precisions and gates only its
   control-output channels, with the rationale in the test.

   **float32 stays the default.** The physics holds, and halving memory and
   time is the point on GPU. float64 is one environment variable away for
   anyone comparing control traces or chasing a numerical problem.

6. **A seed does not reproduce across precisions.** `jax.random.normal`
   returns a different value for the same key depending on the output dtype:
   for `PRNGKey(7)`, 1.01148134 in float64 against 0.45123515 in float32.
   The randomised initial conditions and parameters are drawn that way, so
   `simulate_batch(seed=7)` is a different batch in float32, not the same
   batch at lower precision. Documented rather than changed, because pinning
   the draw to one dtype would move every float64 trajectory the MATLAB
   comparisons were made against.

7. **Arrays pinned to float64 regardless of the setting.** Under float32 JAX
   truncated them and warned on every call.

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
pytest -q                                   # float64, the default
PENICILLINX_PRECISION=float32 pytest -q     # the opt-in fast path
```

CI runs both, plus ruff in report-only mode until the lint backlog is cleared.
