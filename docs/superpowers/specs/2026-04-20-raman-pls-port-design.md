# Raman Spectroscopy & PLS PAA Prediction — JAX Port Design

**Date:** 2026-04-20
**Branch:** `feature/raman-spectroscopy`
**Status:** Approved design, pending implementation plan

---

## 1. Goal

Port `IndPenSim_V2.01/Raman_Sim.m` and `IndPenSim_V2.01/Substrate_prediction.m` into the JAX-based IndPenSim simulator so that:

- Synthetic Raman spectra (2200-wavenumber intensity vector) are produced each timestep.
- A PLS model predicts PAA concentration from each spectrum.
- Both outputs are stored in `BatchData` as new channels, available to RL/CIRL consumers as part of the step observation.
- The porting is validated via a **15-step red/green TDD sequence** against Octave-generated oracle fixtures.

Consumers (external RL agents, controllers) read `PAA_pred` from observations. No in-simulation feedback loop is built.

---

## 2. Non-Goals

1. No in-sim PAA feedback PID (MATLAB `Raman_spec = 2` control mode).
2. No distinction between MATLAB modes 1 and 2 — collapsed to a single `raman_enabled: bool`.
3. No Raman-based predictors beyond PAA (no glucose or biomass PLS models).
4. No plotting, dashboards, or visualization utilities.
5. No migration of the current `analytics/raman.py` scaffolding — it is rewritten.
6. No bit-exact noise parity with MATLAB (noise validated statistically).
7. No new fault scenarios, alternative PLS models, or config knobs for peak/band constants.
8. No spectral analysis toolkit (peak detection, preprocessing helpers).

---

## 3. Architecture

### 3.1 File layout

```
indpensim/analytics/
├── raman.py                          # REWRITE
│   ├── RamanParams (eqx.Module)      # frozen reference_spectra, peak tables
│   ├── _baseline(wavenumbers)        # pure
│   ├── _gaussian_peak(center, width) # pure
│   ├── _noise_step(key)              # pure: random-walk + smoothing
│   └── raman_step(key, state, k, h, T, params) -> (2200,)
│
├── pls.py                            # NEW
│   ├── PLSParams (eqx.Module)        # frozen b[4,:] coefficients
│   ├── _savgol_diff(spectrum)        # pure: sgolayfilt + diff
│   ├── _paa_bands(diff_spectrum)     # pure: concat [349:500] + [799:860]
│   └── pls_step(spectrum, params) -> scalar
│
└── data/                             # NEW (committed fixtures)
    ├── reference_spectra.npy         # from reference_Specra.txt column 2
    └── paa_pls_coeffs.npy            # from PAA_PLS_model.mat b[4,:]
```

### 3.2 Integration points

- **`core/types.py`:** `BatchData` gains two channels — `Raman_Spec` (shape `(N, 2200)`) and `PAA_pred` (shape `(N,)`).
- **`simulation.py`:** scan carry gains `(prev_spectrum, paa_pred_{k-2}, paa_pred_{k-1})` plus a dedicated `raman_key`. Main scan signature and existing carry contents are otherwise unchanged.
- **`api.py`:** existing `raman_enabled: bool` flag becomes functional (currently unused). When `False`, `Raman_Spec` and `PAA_pred` are zero-filled arrays of the correct shape (for shape stability under `vmap`).
- **`ControlFlags.Raman_spec`:** retained for MAT-file compatibility; becomes a derived int (1 if `raman_enabled` else 0), not a driver.

### 3.3 Purity discipline

Every function in `raman.py` and `pls.py` is a pure JAX function taking explicit params as `eqx.Module` arguments. No module-level data loads in the hot path — fixtures are loaded once at module import into frozen `eqx.Module` fields.

---

## 4. Data Flow (per-step, inside `lax.scan`)

**Indexing convention:** scan index `i` starts at 0. MATLAB `k = i + 1`.

```
scan carry in: (state_{i-1}, sim_key, raman_key, prev_spec, paa_pred_{i-2}, paa_pred_{i-1})
                │
                ▼
  existing ODE / control pipeline (unchanged)  →  state_i
                │
                ▼
  ┌── if raman_enabled AND i >= 10 ──────────────┐
  │   raman_key, sub = jr.split(raman_key)       │
  │   spec_i = raman_step(sub, state_i, i+1,     │
  │                       h, T, raman_params)    │
  │   else: spec_i = zeros(2200)                 │
  └──────────────────────────────────────────────┘
                │
                ▼
  ┌── if raman_enabled AND i >= 11 ──────────────┐
  │   paa_raw = pls_step(prev_spec, pls_params)  │
  │   if i >= 21:                                │
  │     paa_pred_i = (paa_pred_{i-2}             │
  │                 + paa_pred_{i-1}             │
  │                 + paa_raw) / 3               │
  │   else:                                      │
  │     paa_pred_i = paa_raw                     │
  │   else: paa_pred_i = 0.0                     │
  └──────────────────────────────────────────────┘
                │
                ▼
scan carry out: (state_i, sim_key, raman_key, spec_i,
                 paa_pred_{i-1}, paa_pred_i)
scan output:    (..., spec_i, paa_pred_i) stacked into BatchData
```

### 4.1 Gate semantics

| Gate | MATLAB | Python scan | Meaning |
|---|---|---|---|
| Raman start | `k > 10` | `i >= 10` | First real spectrum at scan index 10 (MATLAB k=11) |
| PLS start | `j = k-1, k > 11` implied | `i >= 11` | First real PAA_pred at scan index 11 |
| 3-pt MA | `j > 20` | `i >= 21` | From scan index 21 onward, average with two predecessors |

All gates implemented with `jnp.where` (shape-stable, JIT-friendly). `raman_enabled` resolved at trace time.

### 4.2 PRNG discipline

```python
master_key = jr.PRNGKey(config.seed)
sim_key    = jr.fold_in(master_key, 0)   # existing streams (disturbances, etc.)
raman_key  = jr.fold_in(master_key, 1)   # Raman-only; threaded through scan
```

This guarantees `sim_key` is byte-identical whether `raman_enabled` is True or False, so enabling Raman cannot perturb any pre-existing random draw.

### 4.3 Memory budget

`Raman_Spec` adds ~10 MB per batch in float32 (2200 × 1150 steps × 4 bytes). Under `vmap(B)` it scales to `B × 10 MB`. Acceptable for expected batch fan-out (B ≤ 64).

---

## 5. Fidelity Strategy

**Goal: noise-free oracle parity + noise as statistical property.**

- Deterministic pieces (baseline, peaks, concentration scaling, PLS matrix-multiply, savgol, diff, moving average) are validated to **1e-6 relative tolerance** against Octave-generated fixtures.
- Noise is tested by statistical properties (mean ≈ 0, smoothed variance < raw variance, smoothing boundary behavior matches Octave `smooth(x, 25)` at edge wavenumbers).
- End-to-end `PAA_pred` trajectory is compared to Octave oracle at relaxed **5% relative tolerance** because injected noise diverges between RNGs.

---

## 6. Test Plan (Red/Green Spine)

### 6.1 Phase 0 — Fixtures (prep, not TDD)

| # | What | Tool | Output |
|---|---|---|---|
| 0a | `reference_Specra.txt` column 2 | `np.loadtxt` | `analytics/data/reference_spectra.npy` |
| 0b | `PAA_PLS_model.mat` → `b[4,:]` | `scipy.io.loadmat` (no MATLAB needed) | `analytics/data/paa_pls_coeffs.npy` |
| 0c | Octave smoke test: `sgolayfilt` on fixed sine → compare to `scipy.signal.savgol_filter`, tolerance 1e-12 | Octave + Python | go/no-go for Octave trust |
| 0d | Edited `oracle_runner.m` with `Raman_spec = 2` | Octave | regenerated `oracle_data.mat` with `Raman_Spec`, `PAA_pred` channels |
| 0e | Noise-free Raman snapshot: temporarily stub `random_noise = zeros` in `Raman_Sim.m`, run one Octave batch, export spectra at `k ∈ {50, 200, 500, 1000}` | Octave | `tests/fixtures/raman_noise_free.npz` |
| 0f | Octave `smooth(x, 25)` applied to fixed random-walk vector → export | Octave | `tests/fixtures/smooth_fixture.npz` (for cycle 5 boundary check) |

### 6.2 Phase 1 — Raman unit cycles

| # | 🔴 Red test | 🟢 Green implementation |
|---|---|---|
| 1 | `test_baseline_shape` — vs analytical `exp(w/1100) - 0.5`, tol 1e-8 | `_baseline()` |
| 2 | `test_gaussian_peak` — peak sum, argmax, FWHM for 3 (center, width) pairs | `_gaussian_peak()` |
| 3 | `test_reference_spectra_load` — shape (2200,), spot values match `.txt` | Loader |
| 4 | `test_raman_step_noise_free_vs_octave` — at k ∈ {50, 200, 500, 1000}, tol 1e-6 relative | Full `raman_step` with `skip_noise` path |
| 5 | `test_noise_statistics` — mean ≈ 0 over 1000 keys; edge values match `smooth_fixture.npz` (cycle 0f); smoothed variance < raw variance | Port `smooth(x, 25)` shrinking-window rule + noise path |

### 6.3 Phase 2 — PLS unit cycles

| # | 🔴 Red test | 🟢 Green implementation |
|---|---|---|
| 6 | `test_savgol_diff_vs_octave` — synthetic input vs Octave fixture, tol 1e-8 | `_savgol_diff()` via `jax.scipy.signal.savgol_filter` |
| 7 | `test_paa_bands_slicing` — `concat(x[349:500], x[799:860])`, length 212 (= 151 + 61) | Slice |
| 8 | `test_pls_coeffs_load` — shape (212,), spot values match `.mat` | Loader |
| 9 | `test_pls_step_scalar_vs_octave` — known noise-free spectrum → scalar PAA_pred, tol 1e-6 | `_savgol_diff → _paa_bands → dot(b)` |

### 6.4 Phase 3 — In-scan integration

| # | 🔴 Red test | 🟢 Green implementation |
|---|---|---|
| 10 | `test_batchdata_has_raman_channels` — shapes `(N, 2200)` and `(N,)` | Add fields, zeros-init |
| 11 | `test_k_gates` — `Raman_Spec[:10] == 0`, `PAA_pred[:11] == 0`, nonzero thereafter | `jnp.where` gates |
| 12 | `test_3point_ma_after_k20` — synthetic state, assert `PAA_pred[22] == mean(raw[20:23])` | Carry history |
| 13 | `test_raman_reproducibility` — same seed → bit-identical `Raman_Spec` | Verify `fold_in` |
| 14 | `test_no_regression_when_raman_disabled` — existing oracle parity tests pass with `raman_enabled=False`, unchanged to 1e-12 | Confirms PRNG namespacing |
| 15 | `test_full_batch_oracle_parity_paa_pred` — Octave oracle `PAA_pred` trajectory, 5% relative tolerance | Final wiring |

**Dependency order is strict:** each cycle depends only on already-green predecessors.

---

## 7. Portability Traps (called out to prevent drift)

### 7.1 Indexing

MATLAB 1-indexed inclusive `x(350:500)` → Python `x[349:500]`. Applies to PAA band slices and any direct port of array literals.

### 7.2 Function argument order

`MATLAB sgolayfilt(x, order, frame)` vs `scipy savgol_filter(x, window, polyorder)` — **order is flipped.** Document in code.

### 7.3 `smooth(x, 25)` boundary rule

MATLAB/Octave uses a shrinking window at edges (1, 3, 5, ..., 25). NOT equivalent to `jnp.convolve(mode='same')` which zero-pads. Must be ported explicitly. Cycle 5 validates edge wavenumbers 0, 5, 12, 25 against Octave fixture.

### 7.4 Biomass variable

MATLAB uses `X.X.y(k)` (total biomass observable) for baseline scaling, not the morphology sum `a0+a1+a3+a4`. Cycle 4 (oracle parity) would catch a wrong choice, but the correct variable must be selected at implementation time.

### 7.5 `reference_Specra.txt` format

Two columns (wavelength, intensity). Only column 2 is used. Confirm row count is exactly 2200 before committing.

### 7.6 PRNG no-regression invariant

`sim_key = jr.fold_in(master_key, 0)` must be derived **whether or not `raman_enabled`** is True. Cycle 14 locks this down.

### 7.7 x64 precision

Tests must enable `jax.config.update("jax_enable_x64", True)` (matching existing `test_oracle.py:5`). Float32 would break cycles 4, 9, 14 tolerances.

---

## 8. Deliverables Checklist

- [ ] Phase 0 fixtures (0a–0f) generated and committed
- [ ] `indpensim/analytics/raman.py` rewritten
- [ ] `indpensim/analytics/pls.py` created
- [ ] `BatchData` extended with `Raman_Spec`, `PAA_pred` channels
- [ ] `simulation.py` scan carry extended; PRNG key namespacing
- [ ] 15 red/green cycles passing
- [ ] Existing oracle tests unchanged to 1e-12 with `raman_enabled=False`
- [ ] No-regression verified on full test suite

---

## 9. Open Questions / Risks

- **R1:** Octave's `signal` package may have undocumented micro-differences from MATLAB for `sgolayfilt` or `smooth`. Cycle 0c smoke test is the go/no-go gate — if it fails, we fall back to Path 2 (scipy reference) for those specific primitives.
- **R2:** Regenerating `oracle_data.mat` in Octave may yield non-Raman channel values that drift from the original MATLAB by machine epsilon. Cycle 14 must use a tolerance that accommodates this.
- **R3:** If the existing simulation's PRNG key plumbing doesn't currently go through a single master key, Section 4.2's guarantee requires a small refactor. Implementation plan must identify this and sequence it before cycle 14.
