# Raman Spectroscopy & PLS PAA Prediction Port — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Port MATLAB `Raman_Sim.m` + `Substrate_prediction.m` into the JAX simulation as inline per-step computations, storing spectra and PLS-predicted PAA as new `BatchData` channels, validated by Octave-generated oracle fixtures via a strict 15-cycle red/green TDD sequence.

**Architecture:** Two new pure-JAX modules (`analytics/raman.py`, `analytics/pls.py`) invoked from the existing `lax.scan` loop. Scan carry extended with `raman_key`, `prev_spec`, and two-step PAA_pred history. Dedicated PRNG namespace via `jr.fold_in` so enabling Raman cannot perturb existing RNG streams.

**Tech Stack:** JAX (+ equinox), NumPy, SciPy (for `.mat` loading and savgol reference), pytest, GNU Octave (fixture generation only — not a runtime dependency).

**Design spec:** `docs/superpowers/specs/2026-04-20-raman-pls-port-design.md`

**Indexing convention (used throughout this plan):** scan index `i` starts at 0. MATLAB `k = i + 1`. First Raman spectrum at `i = 10` (MATLAB k=11). First PAA_pred at `i = 11` (MATLAB k=12). 3-pt MA active from `i = 21` (MATLAB k=22, j=21).

---

## File Map

**Created:**
- `Python conversion/indpensim/analytics/pls.py`
- `Python conversion/indpensim/analytics/data/__init__.py`
- `Python conversion/indpensim/analytics/data/reference_spectra.npy`
- `Python conversion/indpensim/analytics/data/paa_pls_coeffs.npy`
- `Python conversion/tests/test_raman.py`
- `Python conversion/tests/test_pls.py`
- `Python conversion/tests/test_raman_integration.py`
- `Python conversion/tests/fixtures/__init__.py`
- `Python conversion/tests/fixtures/raman_noise_free.npz`
- `Python conversion/tests/fixtures/smooth_fixture.npz`
- `Python conversion/tests/fixtures/savgol_fixture.npz`
- `Python conversion/tests/fixtures/pls_step_fixture.npz`
- `Python conversion/scripts/build_fixtures.py` — one-shot Python conversion of .txt/.mat → .npy
- `Python conversion/scripts/octave_generate_fixtures.m` — Octave script user runs

**Modified:**
- `Python conversion/indpensim/analytics/raman.py` — full rewrite
- `Python conversion/indpensim/core/types.py` — extend `BatchData`
- `Python conversion/indpensim/simulation.py` — scan carry + integration
- `Python conversion/indpensim/api.py` — PRNG namespace, `raman_enabled` plumbing

---

## Pre-flight

Before Task 1, verify the dev environment:

```bash
cd "Python conversion"
python -c "import jax, equinox, scipy, numpy; print(jax.__version__)"
python -c "import jax; jax.config.update('jax_enable_x64', True); print('x64 OK')"
pytest tests/ -q --collect-only | tail -5
```

Octave is needed for fixture-generation tasks only (Tasks 3–4). Install with `brew install octave` and add the signal package inside Octave: `pkg install -forge signal`.

---

## Task 1: Build static fixtures (reference spectrum + PLS coefficients)

These come from files already in the repo — no MATLAB/Octave needed.

**Files:**
- Create: `Python conversion/scripts/build_fixtures.py`
- Create: `Python conversion/indpensim/analytics/data/__init__.py`
- Create: `Python conversion/indpensim/analytics/data/reference_spectra.npy`
- Create: `Python conversion/indpensim/analytics/data/paa_pls_coeffs.npy`

- [ ] **Step 1: Create empty `data/__init__.py`**

```python
# indpensim/analytics/data/__init__.py
"""Static fixtures for Raman + PLS analytics."""
```

- [ ] **Step 2: Write the fixture builder script**

Create `Python conversion/scripts/build_fixtures.py`:

```python
"""One-shot conversion of MATLAB source files to committed .npy fixtures.

Run once: python scripts/build_fixtures.py
Outputs:
    indpensim/analytics/data/reference_spectra.npy   shape (2200,) float64
    indpensim/analytics/data/paa_pls_coeffs.npy      shape (212,)  float64

Inputs (repo-relative):
    ../IndPenSim_V2.01/reference_Specra.txt   (2 columns: wavelength, intensity)
    ../IndPenSim_V2.01/PAA_PLS_model.mat      (MATLAB v5 .mat, field `b` is (N_lv, N_wavenumber))
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import scipy.io as sio

REPO_ROOT  = Path(__file__).resolve().parents[2]
MATLAB_DIR = REPO_ROOT / "IndPenSim_V2.01"
OUT_DIR    = REPO_ROOT / "Python conversion" / "indpensim" / "analytics" / "data"

def build_reference_spectrum() -> None:
    txt = MATLAB_DIR / "reference_Specra.txt"
    data = np.loadtxt(txt)
    assert data.shape[0] >= 2200, f"expected >= 2200 rows, got {data.shape}"
    intensity = data[:2200, 1].astype(np.float64)
    np.save(OUT_DIR / "reference_spectra.npy", intensity)
    print(f"wrote reference_spectra.npy shape={intensity.shape}")

def build_pls_coefficients() -> None:
    mat = sio.loadmat(str(MATLAB_DIR / "PAA_PLS_model.mat"), simplify_cells=True)
    b = np.asarray(mat["b"], dtype=np.float64)
    # MATLAB indexes b(No_LV, :) with No_LV = 4 (1-indexed) -> row index 3 in Python
    coeffs = b[3, :]
    # Expected length: 151 + 61 = 212 (diffed wavenumber bands [350:500] + [800:860])
    assert coeffs.shape == (212,), f"expected (212,), got {coeffs.shape}"
    np.save(OUT_DIR / "paa_pls_coeffs.npy", coeffs)
    print(f"wrote paa_pls_coeffs.npy shape={coeffs.shape}")

if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_reference_spectrum()
    build_pls_coefficients()
```

- [ ] **Step 3: Run the builder**

```bash
cd "Python conversion"
python scripts/build_fixtures.py
```

Expected output:
```
wrote reference_spectra.npy shape=(2200,)
wrote paa_pls_coeffs.npy shape=(212,)
```

If `PAA_PLS_model.mat` stores `b` with a different leading dimension (e.g. transposed), the assert on line `assert coeffs.shape == (212,)` will fail loudly — fix by inspecting shape and adjusting axis.

- [ ] **Step 4: Spot-check fixture contents**

```bash
python -c "
import numpy as np
r = np.load('indpensim/analytics/data/reference_spectra.npy')
c = np.load('indpensim/analytics/data/paa_pls_coeffs.npy')
print('ref shape', r.shape, 'mean', r.mean(), 'max', r.max())
print('coeffs shape', c.shape, 'first 3', c[:3], 'last 3', c[-3:])
"
```

Expected: both shapes match (2200,) and (212,). Values are finite (no NaN/inf).

- [ ] **Step 5: Commit**

```bash
cd "/Users/ahmedsamir/Projects/agentic-bioprocesses/penicillin-gym"
git add "Python conversion/scripts/build_fixtures.py" \
        "Python conversion/indpensim/analytics/data/__init__.py" \
        "Python conversion/indpensim/analytics/data/reference_spectra.npy" \
        "Python conversion/indpensim/analytics/data/paa_pls_coeffs.npy"
git commit -m "feat(raman): build static fixtures from MATLAB source files"
```

---

## Task 2: Octave smoke test (go/no-go for Octave-generated fixtures)

Verifies that Octave's `sgolayfilt` matches `scipy.signal.savgol_filter` to machine precision. If this fails, subsequent Octave fixtures are untrustworthy and the plan must fall back to scipy references.

**Files:**
- Create: `Python conversion/scripts/octave_smoke_test.m`
- Create: `Python conversion/scripts/verify_octave_smoke.py`

- [ ] **Step 1: Write the Octave script**

Create `Python conversion/scripts/octave_smoke_test.m`:

```octave
% Smoke test: does Octave sgolayfilt agree with scipy savgol_filter to ~1e-12?
% Run in Octave:  octave scripts/octave_smoke_test.m
pkg load signal

x = sin(linspace(0, 10*pi, 200))' + 0.1 * cos(linspace(0, 30*pi, 200))';
y = sgolayfilt(x, 2, 5);
save('-v7', 'scripts/octave_smoke_input.mat', 'x', 'y');
disp('wrote scripts/octave_smoke_input.mat');
```

- [ ] **Step 2: Write the Python verifier**

Create `Python conversion/scripts/verify_octave_smoke.py`:

```python
"""Verify Octave sgolayfilt matches scipy.signal.savgol_filter."""
import numpy as np
import scipy.io as sio
from scipy.signal import savgol_filter

d = sio.loadmat("scripts/octave_smoke_input.mat")
x = d["x"].ravel()
y_octave = d["y"].ravel()
y_scipy = savgol_filter(x, window_length=5, polyorder=2)

abs_err = np.max(np.abs(y_octave - y_scipy))
rel_err = abs_err / (np.max(np.abs(y_octave)) + 1e-30)
print(f"max abs error: {abs_err:.3e}")
print(f"max rel error: {rel_err:.3e}")
assert rel_err < 1e-10, f"Octave/scipy divergence too large: {rel_err}"
print("OK — Octave trust established.")
```

- [ ] **Step 3: Run Octave smoke test**

```bash
cd "Python conversion"
octave scripts/octave_smoke_test.m
python scripts/verify_octave_smoke.py
```

Expected: `OK — Octave trust established.`

If this fails, **stop and inform the user.** All remaining Octave fixtures are compromised. The fallback is to replace Octave oracles with scipy/hand-derived references (out of scope for this plan; reopen brainstorming).

- [ ] **Step 4: Commit**

```bash
git add "Python conversion/scripts/octave_smoke_test.m" \
        "Python conversion/scripts/verify_octave_smoke.py"
git commit -m "test(raman): add Octave/scipy sgolayfilt smoke test"
```

---

## Task 3: Generate Octave fixtures (noise-free Raman + smooth + savgol)

**Files:**
- Create: `Python conversion/scripts/octave_generate_fixtures.m`
- Create: `Python conversion/tests/fixtures/__init__.py`
- Create: `Python conversion/tests/fixtures/raman_noise_free.npz`
- Create: `Python conversion/tests/fixtures/smooth_fixture.npz`
- Create: `Python conversion/tests/fixtures/savgol_fixture.npz`

- [ ] **Step 1: Write the Octave fixture-generation script**

Create `Python conversion/scripts/octave_generate_fixtures.m`:

```octave
% Generates three .mat fixtures consumed by the red/green tests.
% Usage:  cd "Python conversion";  octave scripts/octave_generate_fixtures.m
%
% Run after scripts/octave_smoke_test.m has passed.
pkg load signal

addpath('../IndPenSim_V2.01');
mkdir('tests/fixtures');

% ==========================================================
% Fixture A:  smooth(x, 25) on a deterministic random-walk
% -- gold for the shrinking-window boundary test (cycle 5)
% ==========================================================
rand('state', 42);
steps = sign(rand(2200,1) - 0.5) * 50;
steps(rand(2200,1) < 1/3) = 0;
walk = cumsum(steps);
smoothed = smooth(walk, 25);
save('-v7', 'tests/fixtures/smooth_fixture.mat', 'walk', 'smoothed');

% ==========================================================
% Fixture B:  sgolayfilt(sin_wave, 2, 5) + diff
% -- gold for cycles 6 (savgol_diff)
% ==========================================================
n = 2200;
synthetic = sin(linspace(0, 20*pi, n))' + 0.3 * cos(linspace(0, 100*pi, n))';
sg_filtered = sgolayfilt(synthetic, 2, 5);
sg_diff = diff(sg_filtered);
save('-v7', 'tests/fixtures/savgol_fixture.mat', 'synthetic', 'sg_filtered', 'sg_diff');

% ==========================================================
% Fixture C:  noise-free Raman spectra at 4 synthetic states
% -- gold for cycle 4 (raman_step noise-free)
% -- Runs a modified Raman_Sim with noise zeroed.
% ==========================================================
% States at "k=50, 200, 500, 1000" with physically plausible values
states(1) = struct('P', 0.2, 'X', 5.0,  'Viscosity', 10.0, 'S', 5.0,  'PAA', 1500.0);
states(2) = struct('P', 5.0, 'X', 30.0, 'Viscosity', 50.0, 'S', 0.5,  'PAA', 1200.0);
states(3) = struct('P', 20.0, 'X', 40.0, 'Viscosity', 100.0, 'S', 0.1,  'PAA', 800.0);
states(4) = struct('P', 30.0, 'X', 35.0, 'Viscosity', 200.0, 'S', 0.05, 'PAA', 400.0);
k_values = [50, 200, 500, 1000];
h_val = 0.2; T_val = 230.0;

Wavenumber_max = 2200;
reference_Spectra_2200 = load('reference_Specra.txt');
reference_spectra = reference_Spectra_2200(1:Wavenumber_max, 2);

for idx = 1:4
    st = states(idx); k = k_values(idx);

    % Baseline
    Intensity_shift1 = zeros(Wavenumber_max, 1);
    for j = 1:Wavenumber_max
        Intensity_shift1(j) = exp(j/(Wavenumber_max*0.5)) - 0.5;
    end
    a = -0.00178143846614472*0.1; b = 1.05644816081515;
    c = -0.0681439987249108*0.1;  d = -0.02;
    Product_S    = st.P / 40;
    Biomass_S    = st.X / 40;
    Viscosity_S  = st.Viscosity / 100;
    Time_S       = k / (T_val / h_val);
    Intensity_inc = a*Biomass_S + b*Product_S + c*Viscosity_S + d*Time_S;
    scaling_factor = 370000;
    base_spectrum = Intensity_inc * Intensity_shift1 * scaling_factor + reference_spectra;

    % NO NOISE (set to zeros)
    noise_free_spectrum = base_spectrum;

    % Peaks
    Gluc_increase = 800000*3/1400;
    PAA_increase  = 1700000/1000;
    Prod_increase = 100000;

    gp = @(center, width, scale) make_gauss_peak(Wavenumber_max, center, width, scale);
    tot_G   = gp(219,70,1) + gp(639,20,1/4.3) + gp(1053,100,1);
    tot_PAA = gp(419,60,1) + gp(839,15,1/4.3);
    tot_P   = gp(800,30,1) + gp(1200,30,1);

    K_G = 0.005;
    spectrum = noise_free_spectrum ...
             + tot_G * Gluc_increase * st.S / (K_G + st.S) ...
             + tot_PAA * PAA_increase * st.PAA ...
             + tot_P * Prod_increase * st.P;

    eval(sprintf('spec_%d = spectrum;', idx));
end

save('-v7', 'tests/fixtures/raman_noise_free.mat', ...
     'spec_1', 'spec_2', 'spec_3', 'spec_4', 'k_values');

function g = make_gauss_peak(N, center, width, scale)
    g = zeros(N, 1);
    std_dev = width / 2;
    for x = -width*2 : width*2
        idx = x + center;
        if idx >= 1 && idx <= N
            g(idx) = (std_dev*sqrt(2*pi))^-1 * exp(-0.5*((x/std_dev)^2)) * scale;
        end
    end
end

disp('wrote tests/fixtures/{smooth,savgol,raman_noise_free}_fixture.mat');
```

- [ ] **Step 2: Run Octave to generate the .mat files**

```bash
cd "Python conversion"
octave scripts/octave_generate_fixtures.m
ls tests/fixtures/
```

Expected files: `smooth_fixture.mat`, `savgol_fixture.mat`, `raman_noise_free.mat`.

- [ ] **Step 3: Convert .mat → .npz for easy Python consumption**

Add to `Python conversion/scripts/build_fixtures.py` a new function and run it:

```python
def convert_octave_to_npz() -> None:
    """Convert Octave-generated .mat fixtures to .npz for test consumption."""
    fx = REPO_ROOT / "Python conversion" / "tests" / "fixtures"
    import scipy.io as sio

    d = sio.loadmat(str(fx / "smooth_fixture.mat"))
    np.savez(fx / "smooth_fixture.npz", walk=d["walk"].ravel(), smoothed=d["smoothed"].ravel())

    d = sio.loadmat(str(fx / "savgol_fixture.mat"))
    np.savez(
        fx / "savgol_fixture.npz",
        synthetic=d["synthetic"].ravel(),
        sg_filtered=d["sg_filtered"].ravel(),
        sg_diff=d["sg_diff"].ravel(),
    )

    d = sio.loadmat(str(fx / "raman_noise_free.mat"))
    np.savez(
        fx / "raman_noise_free.npz",
        spec_1=d["spec_1"].ravel(),
        spec_2=d["spec_2"].ravel(),
        spec_3=d["spec_3"].ravel(),
        spec_4=d["spec_4"].ravel(),
        k_values=d["k_values"].ravel(),
    )
    print("wrote *.npz fixtures")
```

Append to `if __name__ == "__main__":` a call to `convert_octave_to_npz()`. Then:

```bash
python scripts/build_fixtures.py
```

- [ ] **Step 4: Add `tests/fixtures/__init__.py`**

```python
# tests/fixtures/__init__.py
"""Gold-output fixtures from Octave (reference implementation for Raman/PLS)."""
```

- [ ] **Step 5: Commit**

```bash
git add "Python conversion/scripts/octave_generate_fixtures.m" \
        "Python conversion/scripts/build_fixtures.py" \
        "Python conversion/tests/fixtures/__init__.py" \
        "Python conversion/tests/fixtures/smooth_fixture.npz" \
        "Python conversion/tests/fixtures/savgol_fixture.npz" \
        "Python conversion/tests/fixtures/raman_noise_free.npz"
# .mat files can stay uncommitted — .npz is the source of truth for tests
git commit -m "test(raman): generate Octave oracle fixtures (noise-free spectra, smooth, savgol)"
```

---

## Task 4: Regenerate `oracle_data.mat` with Raman_spec=2 (Octave)

Produces the full-batch oracle for cycle 15. Also updates the existing oracle tests' input file.

**Files:**
- Create: `Python conversion/scripts/octave_oracle_raman.m`
- Modify: `IndPenSim_V2.01/oracle_data.mat` (regenerated)

- [ ] **Step 1: Write the Octave oracle runner**

Create `Python conversion/scripts/octave_oracle_raman.m`:

```octave
% Regenerate oracle_data.mat with Raman_spec = 2 (records spectra + PLS PAA pred).
% Usage (from repo root):  octave "Python conversion/scripts/octave_oracle_raman.m"
pkg load signal
addpath('IndPenSim_V2.01');
cd IndPenSim_V2.01

% Same setup as oracle_runner.m but Raman_spec = 2
x0_mux = 0.41; x0_mup = 0.041;
alpha_kla = 85.0; PAA_c = 530000.0; N_conc_paa = 150000.0;

x0 = struct('S',1.0,'DO2',15.0,'O2',0.20,'X',0.5,'P',0.0,'V',58000.0,'Wt',62000.0, ...
    'pH',6.5,'T',297.0,'CO2outgas',0.038,'a0',0.5*(1/3),'a1',0.5*(2/3),'a3',0.0,'a4',0.0, ...
    'Culture_age',0.0,'PAA',1400.0,'NH3',1700.0,'mux',x0_mux,'mup',x0_mup);
par = Parameter_list(x0, alpha_kla, N_conc_paa, PAA_c);

h = 0.2; T = 230; Batch_time = 0:h:T;

Ctrl_flags = struct('SBC',0,'PRBS',0,'Fixed_Batch_length',0,'IC',0,'Inhib',2,'Dis',1, ...
    'Faults',0,'Vis',0,'Raman_spec',2,'Batch_Num',1,'T_sp',298.0,'pH_sp',6.5, ...
    'Off_line_m',12,'Off_line_delay',4);

z = zeros(length(Batch_time), 1);
Xd = struct();
names = {'distMuP','distMuX','distcs','distcoil','distabc','distPAA','distTcin', ...
         'distO_2in','Fg','Fs','Foil','F_discharge_cal','pressure','Fpaa','Fw', ...
         'viscosity','NH3_shots'};
for i = 1:length(names)
    Xd.(names{i}) = createChannel('','','h',Batch_time, z);
end

rand('state', 0); randn('state', 0);
disp('Running oracle with Raman_spec=2...');
[X] = indpensim(@fctrl_indpensim, Xd, x0, h, T, 1, par, Ctrl_flags);

save('-v7', 'oracle_data.mat', 'X', 'x0', 'par', 'Xd', 'Ctrl_flags');
disp('Saved IndPenSim_V2.01/oracle_data.mat (Raman_spec=2)');
```

- [ ] **Step 2: Run it**

```bash
cd "/Users/ahmedsamir/Projects/agentic-bioprocesses/penicillin-gym"
octave "Python conversion/scripts/octave_oracle_raman.m"
```

Expected: `Saved IndPenSim_V2.01/oracle_data.mat (Raman_spec=2)`.

- [ ] **Step 3: Verify the new oracle has Raman data**

```bash
cd "Python conversion"
python -c "
import scipy.io as sio
d = sio.loadmat('../IndPenSim_V2.01/oracle_data.mat', simplify_cells=True)
X = d['X']
print('Raman_Spec keys:', list(X['Raman_Spec'].keys()) if 'Raman_Spec' in X else 'MISSING')
print('PAA_pred keys:', list(X['PAA_pred'].keys()) if 'PAA_pred' in X else 'MISSING')
import numpy as np
print('Raman_Spec.Intensity shape:', np.asarray(X['Raman_Spec']['Intensity']).shape)
print('PAA_pred.y shape:', np.asarray(X['PAA_pred']['y']).shape)
"
```

Expected: `Intensity` shape `(2200, N)`, `PAA_pred.y` shape `(N,)` (or similar). Presence is what matters.

- [ ] **Step 4: Commit**

```bash
cd "/Users/ahmedsamir/Projects/agentic-bioprocesses/penicillin-gym"
git add "Python conversion/scripts/octave_oracle_raman.m" \
        "IndPenSim_V2.01/oracle_data.mat"
git commit -m "test(oracle): regenerate oracle_data.mat with Raman_spec=2"
```

---

## Task 5: Cycle 1 — Baseline function

**Files:**
- Create: `Python conversion/indpensim/analytics/raman.py` (wipe existing, start fresh)
- Create: `Python conversion/tests/test_raman.py`

- [ ] **Step 1: Wipe the existing scaffolding and create skeleton**

Overwrite `Python conversion/indpensim/analytics/raman.py` with a minimal skeleton:

```python
"""Raman spectroscopy simulation (JAX port of IndPenSim_V2.01/Raman_Sim.m).

Design spec: docs/superpowers/specs/2026-04-20-raman-pls-port-design.md
"""
from __future__ import annotations
from pathlib import Path

import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float
import equinox as eqx
import numpy as np


WAVENUMBER_MAX = 2200
DATA_DIR = Path(__file__).parent / "data"


def _baseline(wavenumbers: Float[Array, "N"]) -> Float[Array, "N"]:
    """Raman_Sim.m lines 10-11:  Intensity_shift1(j) = exp(j/(N*0.5)) - 0.5.

    With N=2200 this simplifies to  exp(j/1100) - 0.5.
    """
    return jnp.exp(wavenumbers / 1100.0) - 0.5
```

- [ ] **Step 2: Write the failing test**

Create `Python conversion/tests/test_raman.py`:

```python
"""Unit tests for indpensim.analytics.raman."""
from __future__ import annotations
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from indpensim.analytics.raman import _baseline, WAVENUMBER_MAX


class TestBaseline:
    def test_baseline_matches_analytical(self):
        w = jnp.arange(1, WAVENUMBER_MAX + 1, dtype=jnp.float64)
        out = np.asarray(_baseline(w))
        expected = np.exp(np.arange(1, WAVENUMBER_MAX + 1) / 1100.0) - 0.5
        np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)

    def test_baseline_endpoints(self):
        w = jnp.array([1.0, 1100.0, 2200.0])
        out = np.asarray(_baseline(w))
        # exp(1/1100) - 0.5 ≈ 0.50091, exp(1) - 0.5 ≈ 2.21828, exp(2) - 0.5 ≈ 6.889
        np.testing.assert_allclose(
            out, [np.exp(1/1100)-0.5, np.exp(1)-0.5, np.exp(2)-0.5], rtol=1e-12
        )
```

- [ ] **Step 3: Run test — expect PASS (implementation already correct above)**

```bash
cd "Python conversion"
pytest tests/test_raman.py::TestBaseline -v
```

Expected: **2 passed.** If fails with "module not found," check `sys.path` in `conftest.py`.

> TDD note: baseline is so small that red/green/refactor compresses into one step. The loop discipline kicks in harder starting Task 6.

- [ ] **Step 4: Commit**

```bash
git add "Python conversion/indpensim/analytics/raman.py" \
        "Python conversion/tests/test_raman.py"
git commit -m "feat(raman): port baseline intensity shape"
```

---

## Task 6: Cycle 2 — Gaussian peak

**Files:**
- Modify: `Python conversion/indpensim/analytics/raman.py`
- Modify: `Python conversion/tests/test_raman.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_raman.py`:

```python
from indpensim.analytics.raman import _gaussian_peak


class TestGaussianPeak:
    @pytest.mark.parametrize("center,width,scale", [
        (219.0, 70.0, 1.0),
        (639.0, 20.0, 1.0/4.3),
        (1053.0, 100.0, 1.0),
    ])
    def test_peak_shape(self, center, width, scale):
        w = jnp.arange(1, WAVENUMBER_MAX + 1, dtype=jnp.float64)
        peak = np.asarray(_gaussian_peak(w, center, width, scale))

        # Argmax should be at wavenumber == center (index center-1 in 0-indexed array)
        assert peak.argmax() == int(center - 1), \
            f"peak argmax {peak.argmax()} != center-1 {int(center - 1)}"

        # Peak height analytical: scale / (std * sqrt(2*pi)), std = width/2
        std = width / 2.0
        expected_height = scale / (std * np.sqrt(2 * np.pi))
        np.testing.assert_allclose(peak.max(), expected_height, rtol=1e-12)

    def test_peak_is_zero_far_from_center(self):
        w = jnp.arange(1, WAVENUMBER_MAX + 1, dtype=jnp.float64)
        peak = np.asarray(_gaussian_peak(w, center=219.0, width=70.0, scale=1.0))
        # 10 std devs away should be ~0
        assert peak[0] < 1e-10
        assert peak[-1] < 1e-10
```

- [ ] **Step 2: Run — expect FAIL (ImportError)**

```bash
pytest tests/test_raman.py::TestGaussianPeak -v
```

Expected: `ImportError: cannot import name '_gaussian_peak'`.

- [ ] **Step 3: Implement `_gaussian_peak`**

Append to `indpensim/analytics/raman.py`:

```python
def _gaussian_peak(
    wavenumbers: Float[Array, "N"],
    center: float,
    width: float,
    scale: float = 1.0,
) -> Float[Array, "N"]:
    """Unit-normalized Gaussian peak centered at `center` with stdev = width/2.

    Matches the per-peak inner loop in Raman_Sim.m (e.g. lines 95-97):
        (std*sqrt(2*pi))^-1 * exp(-0.5*((x - mean)/std)^2)

    MATLAB's explicit truncation window (peak_width*2, etc.) is irrelevant here
    because values > ~6*std are ≪ 1e-15; vectorizing across all wavenumbers is
    equivalent to machine precision.
    """
    std = width / 2.0
    prefactor = scale / (std * jnp.sqrt(2.0 * jnp.pi))
    return prefactor * jnp.exp(-0.5 * ((wavenumbers - center) / std) ** 2)
```

- [ ] **Step 4: Run — expect PASS**

```bash
pytest tests/test_raman.py::TestGaussianPeak -v
```

Expected: **4 passed.**

- [ ] **Step 5: Commit**

```bash
git add "Python conversion/indpensim/analytics/raman.py" \
        "Python conversion/tests/test_raman.py"
git commit -m "feat(raman): add Gaussian peak primitive"
```

---

## Task 7: Cycle 3 — Reference spectra loader

**Files:**
- Modify: `Python conversion/indpensim/analytics/raman.py`
- Modify: `Python conversion/tests/test_raman.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_raman.py`:

```python
from indpensim.analytics.raman import load_reference_spectrum


class TestReferenceSpectrum:
    def test_shape_is_2200(self):
        ref = load_reference_spectrum()
        assert ref.shape == (2200,)

    def test_dtype_is_float(self):
        ref = load_reference_spectrum()
        assert ref.dtype == jnp.float64

    def test_all_finite(self):
        ref = load_reference_spectrum()
        assert bool(jnp.all(jnp.isfinite(ref)))

    def test_matches_file_on_disk(self):
        """Loader must return bit-identical contents to the .npy fixture."""
        from pathlib import Path
        ref = np.asarray(load_reference_spectrum())
        disk = np.load(Path(__file__).parents[1] / "indpensim" / "analytics"
                       / "data" / "reference_spectra.npy")
        np.testing.assert_array_equal(ref, disk)
```

- [ ] **Step 2: Run — expect FAIL (ImportError)**

```bash
pytest tests/test_raman.py::TestReferenceSpectrum -v
```

- [ ] **Step 3: Implement the loader**

Append to `indpensim/analytics/raman.py`:

```python
def load_reference_spectrum() -> Float[Array, "2200"]:
    """Load the baked-in Raman reference spectrum fixture.

    File produced by `scripts/build_fixtures.py` from
    `IndPenSim_V2.01/reference_Specra.txt` (column 2, first 2200 rows).
    """
    arr = np.load(DATA_DIR / "reference_spectra.npy")
    return jnp.asarray(arr, dtype=jnp.float64)
```

- [ ] **Step 4: Run — expect PASS**

```bash
pytest tests/test_raman.py::TestReferenceSpectrum -v
```

Expected: **4 passed.**

- [ ] **Step 5: Commit**

```bash
git add "Python conversion/indpensim/analytics/raman.py" \
        "Python conversion/tests/test_raman.py"
git commit -m "feat(raman): add reference spectrum loader"
```

---

## Task 8: Cycle 4 — Noise-free `raman_step` vs Octave oracle

Assembles all deterministic pieces of `Raman_Sim.m` and compares to `raman_noise_free.npz`.

**Files:**
- Modify: `Python conversion/indpensim/analytics/raman.py`
- Modify: `Python conversion/tests/test_raman.py`

- [ ] **Step 1: Write the failing test**

Append to `tests/test_raman.py`:

```python
from indpensim.analytics.raman import raman_step_noise_free


class TestRamanStepNoiseFree:
    """Noise-free oracle parity against Octave fixtures (cycle 4)."""

    @pytest.fixture(scope="class")
    def oracle(self):
        from pathlib import Path
        return np.load(Path(__file__).parent / "fixtures" / "raman_noise_free.npz")

    @pytest.mark.parametrize("idx", [0, 1, 2, 3])
    def test_matches_octave_at_selected_k(self, oracle, idx):
        # Per scripts/octave_generate_fixtures.m states definition:
        states = [
            dict(P=0.2,  X=5.0,  viscosity=10.0,  S=5.0,   PAA=1500.0),
            dict(P=5.0,  X=30.0, viscosity=50.0,  S=0.5,   PAA=1200.0),
            dict(P=20.0, X=40.0, viscosity=100.0, S=0.1,   PAA=800.0),
            dict(P=30.0, X=35.0, viscosity=200.0, S=0.05,  PAA=400.0),
        ]
        k_values = [50, 200, 500, 1000]
        st = states[idx]
        k = k_values[idx]
        h, T = 0.2, 230.0

        spec = np.asarray(raman_step_noise_free(
            P=st["P"], X=st["X"], viscosity=st["viscosity"],
            S=st["S"], PAA=st["PAA"], k=k, h=h, T=T,
        ))
        expected = oracle[f"spec_{idx+1}"]

        np.testing.assert_allclose(spec, expected, rtol=1e-6, atol=1e-4)
```

- [ ] **Step 2: Run — expect FAIL (ImportError)**

```bash
pytest tests/test_raman.py::TestRamanStepNoiseFree -v
```

- [ ] **Step 3: Implement `raman_step_noise_free`**

Append to `indpensim/analytics/raman.py`:

```python
# -------- deterministic scaling coefficients (from Raman_Sim.m lines 18-32) --------
_BASELINE_A = -0.00178143846614472 * 0.1  # Biomass coefficient
_BASELINE_B =  1.05644816081515           # Penicillin coefficient
_BASELINE_C = -0.0681439987249108 * 0.1   # Viscosity coefficient
_BASELINE_D = -0.02                       # Time coefficient
_SCALING_FACTOR = 370000.0
_GLUC_INCREASE  = 800000.0 * 3.0 / 1400.0
_PAA_INCREASE   = 1700000.0 / 1000.0
_PROD_INCREASE  = 100000.0
_K_G = 0.005

# Precomputed peak tables (center, width, scale)
_PEAKS_GLUCOSE = [(219.0, 70.0, 1.0), (639.0, 20.0, 1.0/4.3), (1053.0, 100.0, 1.0)]
_PEAKS_PAA     = [(419.0, 60.0, 1.0), (839.0, 15.0, 1.0/4.3)]
_PEAKS_PROD    = [(800.0, 30.0, 1.0), (1200.0, 30.0, 1.0)]


def _sum_peaks(wavenumbers, spec):
    total = jnp.zeros_like(wavenumbers)
    for (center, width, scale) in spec:
        total = total + _gaussian_peak(wavenumbers, center, width, scale)
    return total


def raman_step_noise_free(
    P: float, X: float, viscosity: float, S: float, PAA: float,
    k: int, h: float, T: float,
) -> Float[Array, "2200"]:
    """Deterministic Raman spectrum (no stochastic noise). Cycle-4 test target.

    Mirrors Raman_Sim.m with the random-walk noise term set to zero.
    """
    w = jnp.arange(1, WAVENUMBER_MAX + 1, dtype=jnp.float64)

    P_s   = P / 40.0
    X_s   = X / 40.0
    Vis_s = viscosity / 100.0
    Time_s = k / (T / h)

    intensity_inc = (_BASELINE_A*X_s + _BASELINE_B*P_s
                     + _BASELINE_C*Vis_s + _BASELINE_D*Time_s)
    base = intensity_inc * _baseline(w) * _SCALING_FACTOR + load_reference_spectrum()

    g_peaks   = _sum_peaks(w, _PEAKS_GLUCOSE)
    paa_peaks = _sum_peaks(w, _PEAKS_PAA)
    p_peaks   = _sum_peaks(w, _PEAKS_PROD)

    spectrum = (
        base
        + g_peaks   * _GLUC_INCREASE * S / (_K_G + S)
        + paa_peaks * _PAA_INCREASE * PAA
        + p_peaks   * _PROD_INCREASE * P
    )
    return spectrum
```

- [ ] **Step 4: Run — expect PASS (tol 1e-6 rel)**

```bash
pytest tests/test_raman.py::TestRamanStepNoiseFree -v
```

Expected: **4 passed.** If any case fails with a tolerance violation, the most likely culprits are (in decreasing order): the biomass variable choice (X is total biomass, not `a0+a1+a3+a4`), `Time_s` formula (confirm `k / (T/h)` not `k*h/T`), or the peak scale constants.

- [ ] **Step 5: Commit**

```bash
git add "Python conversion/indpensim/analytics/raman.py" \
        "Python conversion/tests/test_raman.py"
git commit -m "feat(raman): noise-free raman_step matches Octave oracle to 1e-6"
```

---

## Task 9: Cycle 5 — Noise path + MATLAB `smooth(x, 25)` shrinking window

**Files:**
- Modify: `Python conversion/indpensim/analytics/raman.py`
- Modify: `Python conversion/tests/test_raman.py`

- [ ] **Step 1: Write failing tests**

Append to `tests/test_raman.py`:

```python
from indpensim.analytics.raman import _smooth_matlab, _noise_step


class TestSmooth:
    """MATLAB smooth(x, 25) shrinking-window rule at boundaries."""

    @pytest.fixture(scope="class")
    def oracle(self):
        from pathlib import Path
        return np.load(Path(__file__).parent / "fixtures" / "smooth_fixture.npz")

    def test_interior_matches_octave(self, oracle):
        out = np.asarray(_smooth_matlab(jnp.asarray(oracle["walk"]), 25))
        np.testing.assert_allclose(out[100:2100], oracle["smoothed"][100:2100],
                                    rtol=1e-10, atol=1e-10)

    def test_boundary_matches_octave(self, oracle):
        """Edge wavenumbers use shrinking window (1, 3, 5, ..., 25)."""
        out = np.asarray(_smooth_matlab(jnp.asarray(oracle["walk"]), 25))
        # First 12 samples + last 12 samples are edge region
        np.testing.assert_allclose(out[:12],   oracle["smoothed"][:12],   rtol=1e-10)
        np.testing.assert_allclose(out[-12:],  oracle["smoothed"][-12:],  rtol=1e-10)


class TestNoise:
    def test_noise_mean_near_zero_over_many_keys(self):
        import jax.random as jr
        noise_samples = np.array([
            np.asarray(_noise_step(jr.PRNGKey(i))).mean()
            for i in range(500)
        ])
        assert abs(noise_samples.mean()) < 2.0

    def test_smoothed_variance_lower_than_raw(self):
        # Cannot access raw noise directly — instead verify noise has correlations:
        # diff of smoothed noise should be smaller than diff of independent draws.
        import jax.random as jr
        noise = np.asarray(_noise_step(jr.PRNGKey(7)))
        diffs = np.diff(noise)
        # Adjacent smoothed values must be tightly correlated
        assert np.std(diffs) < np.std(noise) * 0.5

    def test_different_keys_give_different_noise(self):
        import jax.random as jr
        n1 = np.asarray(_noise_step(jr.PRNGKey(1)))
        n2 = np.asarray(_noise_step(jr.PRNGKey(2)))
        assert not np.array_equal(n1, n2)

    def test_same_key_gives_identical_noise(self):
        import jax.random as jr
        n1 = np.asarray(_noise_step(jr.PRNGKey(42)))
        n2 = np.asarray(_noise_step(jr.PRNGKey(42)))
        np.testing.assert_array_equal(n1, n2)
```

- [ ] **Step 2: Run — expect FAIL (ImportError)**

```bash
pytest tests/test_raman.py::TestSmooth tests/test_raman.py::TestNoise -v
```

- [ ] **Step 3: Implement `_smooth_matlab` (shrinking-window) and `_noise_step`**

Append to `indpensim/analytics/raman.py`:

```python
def _smooth_matlab(x: Float[Array, "N"], span: int = 25) -> Float[Array, "N"]:
    """Replicate MATLAB/Octave smooth(x, span) with the shrinking-window rule.

    Rules (from MATLAB smooth() docs):
      - span must be odd; if even, MATLAB subtracts 1.
      - Endpoint i uses a window of size min(2*i+1, span) centered at i, but
        never extending past the array boundaries. The effective window shrinks
        smoothly from 1 at the endpoints up to `span` in the interior.

    Implementation: for each index i, compute the half-width
        hw_i = min(i, N-1-i, (span-1)//2)
    and take the mean over [i-hw_i, i+hw_i].
    """
    span = span - (span % 2 == 0)  # force odd
    n = x.shape[0]
    half = (span - 1) // 2

    idx = jnp.arange(n)
    # hw_i = min(i, n-1-i, half)
    hw = jnp.minimum(jnp.minimum(idx, n - 1 - idx), half)

    # Build a prefix sum for O(N) mean-of-window
    prefix = jnp.concatenate([jnp.zeros(1, dtype=x.dtype), jnp.cumsum(x)])
    lo = idx - hw
    hi = idx + hw + 1
    window_sum = prefix[hi] - prefix[lo]
    window_len = (hi - lo).astype(x.dtype)
    return window_sum / window_len


def _noise_step(key, n: int = WAVENUMBER_MAX) -> Float[Array, "N"]:
    """Per-step noise: smoothed cumulative sum of {+50, 0, -50} random steps.

    Matches Raman_Sim.m lines 48-64 (MATLAB  randi(3)  with 1→0, 2→+50, 3→-50)
    but JAX uses randint(0, 3) giving 0,1,2; we map 0→0, 1→+50, 2→-50.
    """
    rand_ints = jr.randint(key, (n,), minval=0, maxval=3)
    steps = jnp.where(rand_ints == 1, 50.0, jnp.where(rand_ints == 2, -50.0, 0.0))
    walk = jnp.cumsum(steps)
    return _smooth_matlab(walk, 25) * 10.0  # Raman_Sim.m line 69:  + 10*smooth(...)
```

- [ ] **Step 4: Run — expect PASS**

```bash
pytest tests/test_raman.py::TestSmooth tests/test_raman.py::TestNoise -v
```

Expected: **6 passed.**

- [ ] **Step 5: Commit**

```bash
git add "Python conversion/indpensim/analytics/raman.py" \
        "Python conversion/tests/test_raman.py"
git commit -m "feat(raman): port MATLAB smooth() and noise step"
```

---

## Task 10: `raman_step` (public API combining noise-free + noise)

Not a red/green cycle from the spec — but necessary plumbing so `raman_step` can be called from the scan.

**Files:**
- Modify: `Python conversion/indpensim/analytics/raman.py`
- Modify: `Python conversion/tests/test_raman.py`

- [ ] **Step 1: Write the test**

Append to `tests/test_raman.py`:

```python
from indpensim.analytics.raman import raman_step


class TestRamanStep:
    def test_noise_free_plus_noise_decomposition(self):
        """raman_step(key, ...) == raman_step_noise_free(...) + _noise_step(key)."""
        from indpensim.analytics.raman import raman_step_noise_free, _noise_step
        import jax.random as jr
        kwargs = dict(P=5.0, X=30.0, viscosity=50.0, S=0.5, PAA=1200.0, k=200, h=0.2, T=230.0)
        key = jr.PRNGKey(0)

        combined  = np.asarray(raman_step(key, **kwargs))
        det       = np.asarray(raman_step_noise_free(**kwargs))
        noise     = np.asarray(_noise_step(key))
        np.testing.assert_allclose(combined, det + noise, rtol=1e-12, atol=1e-10)
```

- [ ] **Step 2: Run — expect FAIL (ImportError)**

```bash
pytest tests/test_raman.py::TestRamanStep -v
```

- [ ] **Step 3: Implement `raman_step`**

Append to `indpensim/analytics/raman.py`:

```python
def raman_step(
    key,
    P: float, X: float, viscosity: float, S: float, PAA: float,
    k: int, h: float, T: float,
) -> Float[Array, "2200"]:
    """Full Raman spectrum at step k. Port of Raman_Sim.m."""
    det = raman_step_noise_free(P=P, X=X, viscosity=viscosity, S=S, PAA=PAA,
                                 k=k, h=h, T=T)
    return det + _noise_step(key)
```

- [ ] **Step 4: Run — expect PASS**

```bash
pytest tests/test_raman.py::TestRamanStep -v
```

- [ ] **Step 5: Commit**

```bash
git add "Python conversion/indpensim/analytics/raman.py" \
        "Python conversion/tests/test_raman.py"
git commit -m "feat(raman): add public raman_step combining deterministic + noise"
```

---

## Task 11: Cycle 6 — PLS savgol_diff vs Octave fixture

**Files:**
- Create: `Python conversion/indpensim/analytics/pls.py`
- Create: `Python conversion/tests/test_pls.py`

- [ ] **Step 1: Write the failing test**

Create `Python conversion/tests/test_pls.py`:

```python
"""Unit tests for indpensim.analytics.pls."""
from __future__ import annotations
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest
from pathlib import Path

from indpensim.analytics.pls import _savgol_diff


class TestSavgolDiff:
    @pytest.fixture(scope="class")
    def oracle(self):
        return np.load(Path(__file__).parent / "fixtures" / "savgol_fixture.npz")

    def test_savgol_filter_matches_octave(self, oracle):
        """Before diff: Savitzky-Golay filter should match Octave sgolayfilt."""
        from indpensim.analytics.pls import _savgol_filter
        out = np.asarray(_savgol_filter(jnp.asarray(oracle["synthetic"])))
        np.testing.assert_allclose(out, oracle["sg_filtered"], rtol=1e-10, atol=1e-10)

    def test_savgol_diff_matches_octave(self, oracle):
        out = np.asarray(_savgol_diff(jnp.asarray(oracle["synthetic"])))
        np.testing.assert_allclose(out, oracle["sg_diff"], rtol=1e-10, atol=1e-10)
        assert out.shape == (oracle["synthetic"].shape[0] - 1,)
```

- [ ] **Step 2: Run — expect FAIL (ImportError)**

```bash
pytest tests/test_pls.py::TestSavgolDiff -v
```

- [ ] **Step 3: Implement `pls.py` with savgol primitives**

Create `Python conversion/indpensim/analytics/pls.py`:

```python
"""PLS PAA-concentration predictor (JAX port of IndPenSim_V2.01/Substrate_prediction.m).

Design spec: docs/superpowers/specs/2026-04-20-raman-pls-port-design.md
"""
from __future__ import annotations
from pathlib import Path
from typing import Tuple

import jax.numpy as jnp
from jaxtyping import Array, Float
import numpy as np


DATA_DIR = Path(__file__).parent / "data"

# Savitzky-Golay coefficients for polyorder=2, window_length=5 (matches MATLAB
# sgolayfilt(x, 2, 5)). Analytically derived — see
# https://en.wikipedia.org/wiki/Savitzky%E2%80%93Golay_filter#Tables_of_selected_convolution_coefficients
# Central row of the convolution matrix for m=5, n=2:
_SG_COEFFS_CENTER = jnp.array([-3.0, 12.0, 17.0, 12.0, -3.0]) / 35.0

# Edge coefficients (first and last 2 samples use the outer rows of the SG matrix).
# Row 0 of G(2,5): weights for reconstructing x[0] from x[0:5]
_SG_EDGE_0 = jnp.array([31.0, 9.0, -3.0, -5.0,  3.0]) / 35.0
_SG_EDGE_1 = jnp.array([ 9.0, 13.0, 12.0,  6.0, -5.0]) / 35.0
_SG_EDGE_N = jnp.array([ 3.0, -5.0, -3.0,  9.0, 31.0]) / 35.0
_SG_EDGE_M = jnp.array([-5.0,  6.0, 12.0, 13.0,  9.0]) / 35.0


def _savgol_filter(x: Float[Array, "N"]) -> Float[Array, "N"]:
    """Savitzky-Golay filter, polyorder=2, frame=5.  Matches MATLAB sgolayfilt(x, 2, 5).

    MATLAB uses the SG design matrix: interior points are a 5-point convolution;
    the first/last 2 points use dedicated boundary rows (no reflection/padding).
    """
    # Interior: valid convolution, length N-4
    interior = jnp.convolve(x, _SG_COEFFS_CENTER[::-1], mode="valid")

    # Boundaries (need the first 5 and last 5 samples)
    edge_0 = jnp.dot(_SG_EDGE_0, x[:5])
    edge_1 = jnp.dot(_SG_EDGE_1, x[:5])
    edge_n = jnp.dot(_SG_EDGE_M, x[-5:])
    edge_m = jnp.dot(_SG_EDGE_N, x[-5:])

    return jnp.concatenate([
        jnp.array([edge_0, edge_1]),
        interior,
        jnp.array([edge_n, edge_m]),
    ])


def _savgol_diff(spectrum: Float[Array, "N"]) -> Float[Array, "N_minus_1"]:
    """Substrate_prediction.m lines 7-9:  sgolayfilt(spec, 2, 5) then diff."""
    return jnp.diff(_savgol_filter(spectrum))
```

- [ ] **Step 4: Run — expect PASS**

```bash
pytest tests/test_pls.py::TestSavgolDiff -v
```

If interior and edge coefficients diverge from Octave's `sgolayfilt`, the easiest alternative is to delegate to `jax.scipy.signal.savgol_filter` with `mode="interp"` (Octave default). Replace `_savgol_filter` body with:

```python
from jax.scipy.signal import savgol_filter as _jsp_savgol
def _savgol_filter(x):
    return _jsp_savgol(x, window_length=5, polyorder=2, mode="interp")
```

and re-run. Tests drive the decision.

- [ ] **Step 5: Commit**

```bash
git add "Python conversion/indpensim/analytics/pls.py" \
        "Python conversion/tests/test_pls.py"
git commit -m "feat(pls): port Savitzky-Golay filter + diff"
```

---

## Task 12: Cycle 7 — PAA band slicing

**Files:**
- Modify: `Python conversion/indpensim/analytics/pls.py`
- Modify: `Python conversion/tests/test_pls.py`

- [ ] **Step 1: Write failing test**

Append to `tests/test_pls.py`:

```python
from indpensim.analytics.pls import _paa_bands


class TestPaaBands:
    def test_extracts_correct_slices(self):
        x = jnp.arange(2199, dtype=jnp.float64)  # post-diff length
        out = np.asarray(_paa_bands(x))
        # MATLAB 1-indexed inclusive [350:500 800:860] -> Python [349:500] + [799:860]
        expected = np.concatenate([np.arange(349, 500), np.arange(799, 860)])
        np.testing.assert_array_equal(out, expected)

    def test_output_length_212(self):
        x = jnp.arange(2199, dtype=jnp.float64)
        out = _paa_bands(x)
        assert out.shape == (212,)
```

- [ ] **Step 2: Run — expect FAIL**

```bash
pytest tests/test_pls.py::TestPaaBands -v
```

- [ ] **Step 3: Implement `_paa_bands`**

Append to `indpensim/analytics/pls.py`:

```python
# MATLAB Substrate_prediction.m line 10: indices [350:500 800:860] (1-indexed, inclusive)
_BAND_A = slice(349, 500)   # length 151
_BAND_B = slice(799, 860)   # length 61


def _paa_bands(diff_spectrum: Float[Array, "N_minus_1"]) -> Float[Array, "212"]:
    """Concatenated PAA-sensitive bands of the diffed spectrum."""
    return jnp.concatenate([diff_spectrum[_BAND_A], diff_spectrum[_BAND_B]])
```

- [ ] **Step 4: Run — expect PASS**

```bash
pytest tests/test_pls.py::TestPaaBands -v
```

- [ ] **Step 5: Commit**

```bash
git add "Python conversion/indpensim/analytics/pls.py" \
        "Python conversion/tests/test_pls.py"
git commit -m "feat(pls): add PAA-sensitive band slicing"
```

---

## Task 13: Cycle 8 — PLS coefficient loader

**Files:**
- Modify: `Python conversion/indpensim/analytics/pls.py`
- Modify: `Python conversion/tests/test_pls.py`

- [ ] **Step 1: Write failing test**

Append to `tests/test_pls.py`:

```python
from indpensim.analytics.pls import load_pls_coefficients


class TestPlsCoefficients:
    def test_shape_is_212(self):
        b = load_pls_coefficients()
        assert b.shape == (212,)

    def test_dtype_is_float64(self):
        b = load_pls_coefficients()
        assert b.dtype == jnp.float64

    def test_matches_fixture_on_disk(self):
        b_loaded = np.asarray(load_pls_coefficients())
        disk = np.load(Path(__file__).parents[1] / "indpensim" / "analytics"
                       / "data" / "paa_pls_coeffs.npy")
        np.testing.assert_array_equal(b_loaded, disk)
```

- [ ] **Step 2: Run — expect FAIL**

```bash
pytest tests/test_pls.py::TestPlsCoefficients -v
```

- [ ] **Step 3: Implement loader**

Append to `indpensim/analytics/pls.py`:

```python
def load_pls_coefficients() -> Float[Array, "212"]:
    """Load the 4-latent-variable row of the PLS coefficient matrix b.

    File produced by `scripts/build_fixtures.py` from
    `IndPenSim_V2.01/PAA_PLS_model.mat` field `b`, row index 3 (MATLAB No_LV=4).
    """
    arr = np.load(DATA_DIR / "paa_pls_coeffs.npy")
    return jnp.asarray(arr, dtype=jnp.float64)
```

- [ ] **Step 4: Run — expect PASS**

```bash
pytest tests/test_pls.py::TestPlsCoefficients -v
```

- [ ] **Step 5: Commit**

```bash
git add "Python conversion/indpensim/analytics/pls.py" \
        "Python conversion/tests/test_pls.py"
git commit -m "feat(pls): add PLS coefficient loader"
```

---

## Task 14: Cycle 9 — `pls_step` scalar output

**Files:**
- Modify: `Python conversion/indpensim/analytics/pls.py`
- Modify: `Python conversion/tests/test_pls.py`
- Create: `Python conversion/tests/fixtures/pls_step_fixture.npz` (Octave)

- [ ] **Step 1: Extend Octave fixture generator**

Append to `scripts/octave_generate_fixtures.m` (before the final `disp`):

```octave
% =======================================================
% Fixture D:  pls_step reference — Substrate_prediction.m
% on one of the noise-free spectra from Fixture C.
% =======================================================
load PAA_PLS_model
No_LV = 4;
input_spec = spec_2;   % reuse noise-free spectrum at state 2 (k=200)

sg      = sgolayfilt(input_spec', 2, 5)';
sg_diff = diff(sg);
peaks   = sg_diff([350:500 800:860], :);
paa_pred_scalar = peaks' * b(No_LV, :)';

save('-v7', 'tests/fixtures/pls_step_fixture.mat', ...
     'input_spec', 'paa_pred_scalar');
```

Re-run Octave and the .mat→.npz conversion:

```bash
cd "Python conversion"
octave scripts/octave_generate_fixtures.m
# extend convert_octave_to_npz() to convert pls_step_fixture.mat
```

Add to `convert_octave_to_npz()` in `scripts/build_fixtures.py`:

```python
    d = sio.loadmat(str(fx / "pls_step_fixture.mat"))
    np.savez(
        fx / "pls_step_fixture.npz",
        input_spec=d["input_spec"].ravel(),
        paa_pred_scalar=float(np.asarray(d["paa_pred_scalar"]).ravel()[0]),
    )
```

Then `python scripts/build_fixtures.py`.

- [ ] **Step 2: Write failing test**

Append to `tests/test_pls.py`:

```python
from indpensim.analytics.pls import pls_step


class TestPlsStep:
    def test_scalar_matches_octave(self):
        data = np.load(Path(__file__).parent / "fixtures" / "pls_step_fixture.npz")
        spec = jnp.asarray(data["input_spec"])
        expected = float(data["paa_pred_scalar"])

        out = float(pls_step(spec))
        np.testing.assert_allclose(out, expected, rtol=1e-8, atol=1e-8)

    def test_returns_scalar(self):
        spec = jnp.ones(2200, dtype=jnp.float64)
        out = pls_step(spec)
        assert out.shape == ()
```

- [ ] **Step 3: Run — expect FAIL (ImportError)**

```bash
pytest tests/test_pls.py::TestPlsStep -v
```

- [ ] **Step 4: Implement `pls_step`**

Append to `indpensim/analytics/pls.py`:

```python
def pls_step(spectrum: Float[Array, "2200"]) -> Float[Array, ""]:
    """PLS PAA-concentration prediction from a Raman spectrum (scalar output).

    Pipeline (Substrate_prediction.m lines 7-12):
      1. Savitzky-Golay filter (polyorder 2, window 5)
      2. First finite difference
      3. Extract bands [349:500] ∪ [799:860]  (length 212)
      4. Dot product with 4-LV PLS coefficients b[4,:]
    """
    diffed = _savgol_diff(spectrum)
    bands  = _paa_bands(diffed)
    b      = load_pls_coefficients()
    return jnp.dot(bands, b)
```

- [ ] **Step 5: Run — expect PASS**

```bash
pytest tests/test_pls.py::TestPlsStep -v
```

Expected: **2 passed.**

- [ ] **Step 6: Commit**

```bash
git add "Python conversion/scripts/build_fixtures.py" \
        "Python conversion/scripts/octave_generate_fixtures.m" \
        "Python conversion/tests/fixtures/pls_step_fixture.npz" \
        "Python conversion/indpensim/analytics/pls.py" \
        "Python conversion/tests/test_pls.py"
git commit -m "feat(pls): add pls_step scalar predictor matching Octave to 1e-8"
```

---

## Task 15: Cycle 10 — Extend `BatchData` with Raman channels

**Files:**
- Modify: `Python conversion/indpensim/core/types.py`
- Create: `Python conversion/tests/test_raman_integration.py`

- [ ] **Step 1: Find the `BatchData` definition**

```bash
cd "Python conversion"
grep -n "class BatchData" indpensim/core/types.py
```

Open the file and locate the class. Identify how existing `Channel` fields are declared (likely one `Channel` per variable).

- [ ] **Step 2: Write failing test**

Create `Python conversion/tests/test_raman_integration.py`:

```python
"""Scan-integration tests for Raman + PLS."""
from __future__ import annotations
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from indpensim.core.types import BatchData


class TestBatchDataRamanFields:
    def test_has_raman_spec_field(self):
        fields = BatchData.__dataclass_fields__ if hasattr(BatchData, "__dataclass_fields__") \
                 else set(dir(BatchData))
        assert "Raman_Spec" in fields

    def test_has_paa_pred_field(self):
        fields = BatchData.__dataclass_fields__ if hasattr(BatchData, "__dataclass_fields__") \
                 else set(dir(BatchData))
        assert "PAA_pred" in fields
```

- [ ] **Step 3: Run — expect FAIL**

```bash
pytest tests/test_raman_integration.py::TestBatchDataRamanFields -v
```

- [ ] **Step 4: Add fields to `BatchData`**

In `indpensim/core/types.py`, locate the `BatchData` class and add:

```python
    # Raman analytics channels (zero-filled when raman_enabled=False)
    Raman_Spec: Channel          # shape (N, 2200) in .y
    PAA_pred:   Channel          # shape (N,)     in .y
```

If the existing `Channel` class stores `y` as a 1-D array, the 2-D `Raman_Spec` may need either a separate channel type or a documented exception. Inspect `Channel` first:

```bash
grep -n "class Channel" indpensim/core/types.py
```

If `Channel.y` is typed `Float[Array, "N"]`, either (a) relax to `Float[Array, "..."]` or (b) introduce `class SpectrumChannel(Channel)` whose `y` is `Float[Array, "N 2200"]`. Choose (a) if it doesn't break other tests; otherwise (b).

- [ ] **Step 5: Run — expect PASS**

```bash
pytest tests/test_raman_integration.py::TestBatchDataRamanFields -v
```

- [ ] **Step 6: Commit**

```bash
git add "Python conversion/indpensim/core/types.py" \
        "Python conversion/tests/test_raman_integration.py"
git commit -m "feat(types): add Raman_Spec and PAA_pred channels to BatchData"
```

---

## Task 16: Cycle 11 + 12 + 13 — Scan-loop integration (gates + MA + reproducibility)

This is the largest task. Extends the scan carry, wires `raman_step` and `pls_step` into the scan body, and adds three tests at once (they all require the same integration to exist).

**Files:**
- Modify: `Python conversion/indpensim/simulation.py`
- Modify: `Python conversion/indpensim/api.py`
- Modify: `Python conversion/tests/test_raman_integration.py`

- [ ] **Step 1: Write failing tests**

Append to `tests/test_raman_integration.py`:

```python
from indpensim.api import SimulationConfig, InitialConditions, run_batch


def _tiny_batch(**overrides):
    """Build a small config for fast integration tests."""
    cfg = SimulationConfig(
        batch_number=1, batch_length=5.0, sampling_time=0.2,
        seed=42, control_strategy="recipe", faults=0,
        disturbances_enabled=False, raman_enabled=True,
    )
    for k, v in overrides.items():
        cfg = cfg.replace(**{k: v}) if hasattr(cfg, "replace") else cfg  # dataclass
    return cfg


class TestRamanScanIntegration:

    def test_batchdata_shapes_when_enabled(self):
        cfg = _tiny_batch()
        res = run_batch(cfg)
        n = res.data.S.y.shape[0]
        assert res.data.Raman_Spec.y.shape == (n, 2200)
        assert res.data.PAA_pred.y.shape == (n,)

    def test_k_gates_before_raman_start(self):
        """Raman_Spec[:10] == 0 and PAA_pred[:11] == 0 (spec Section 4.1)."""
        cfg = _tiny_batch(batch_length=10.0)  # enough steps to cross gates
        res = run_batch(cfg)
        spec = np.asarray(res.data.Raman_Spec.y)
        paa  = np.asarray(res.data.PAA_pred.y)
        assert np.all(spec[:10] == 0.0), "Raman_Spec must be zero for i<10"
        assert np.all(paa[:11]  == 0.0), "PAA_pred  must be zero for i<11"
        assert not np.all(spec[10] == 0.0), "Raman_Spec must be nonzero at i=10"
        assert not np.all(paa[11]  == 0.0), "PAA_pred  must be nonzero at i=11"

    def test_3point_ma_after_i21(self):
        """3-pt MA is recursive in MATLAB: it uses previously stored PAA_pred
        (which may itself be MA-smoothed), not raw PLS outputs. See
        Substrate_prediction.m lines 13-15.
        """
        from indpensim.analytics.pls import pls_step
        cfg = _tiny_batch(batch_length=10.0)
        res = run_batch(cfg)
        spec = np.asarray(res.data.Raman_Spec.y)
        paa  = np.asarray(res.data.PAA_pred.y)

        # Reconstruct expected PAA_pred trajectory using the SAME recursive rule
        expected = np.zeros_like(paa)
        for i in range(len(paa)):
            if i < 11:
                expected[i] = 0.0
                continue
            raw = float(pls_step(jnp.asarray(spec[i - 1])))  # MATLAB j = k-1 lag
            if i >= 21:
                expected[i] = (expected[i - 2] + expected[i - 1] + raw) / 3.0
            else:
                expected[i] = raw

        np.testing.assert_allclose(paa, expected, rtol=1e-8, atol=1e-8)

    def test_reproducibility_same_seed(self):
        res1 = run_batch(_tiny_batch(seed=7))
        res2 = run_batch(_tiny_batch(seed=7))
        np.testing.assert_array_equal(
            np.asarray(res1.data.Raman_Spec.y), np.asarray(res2.data.Raman_Spec.y),
        )
        np.testing.assert_array_equal(
            np.asarray(res1.data.PAA_pred.y), np.asarray(res2.data.PAA_pred.y),
        )

    def test_different_seeds_differ(self):
        res1 = run_batch(_tiny_batch(seed=1))
        res2 = run_batch(_tiny_batch(seed=2))
        assert not np.array_equal(
            np.asarray(res1.data.Raman_Spec.y), np.asarray(res2.data.Raman_Spec.y),
        )
```

- [ ] **Step 2: Run — expect FAIL (NotImplementedError or shape mismatch)**

```bash
pytest tests/test_raman_integration.py::TestRamanScanIntegration -v
```

- [ ] **Step 3: Extend scan carry in `simulation.py`**

Modify `_scan_core` to add Raman carry components. The existing carry is:

```python
(state_arr, mux_max, pH_H_hist, T_hist, Fc_prev, Fh_prev, Fb_prev, Fa_prev, muX_hist, k)
```

Extend to:

```python
(state_arr, mux_max, pH_H_hist, T_hist, Fc_prev, Fh_prev, Fb_prev, Fa_prev, muX_hist, k,
 raman_key,     # jr.PRNGKey, threaded per step
 prev_spec,     # Float[Array, "2200"]  — spec at i-1
 paa_pred_1,    # scalar — PAA_pred at i-1
 paa_pred_2)    # scalar — PAA_pred at i-2
```

Inside `scan_body`, immediately after `new_state = solve_step(...)` and carry update:

```python
        # ---- Raman analytics (conditional on raman_enabled; see api.py) ----
        i = k - 1  # scan-index convention: MATLAB k, Python 0-based i

        # Raman step (gated at i >= 10). Always do the key split to keep shapes stable.
        raman_key, sub = jr.split(raman_key)

        # Extract state vars needed by raman_step (from new_state_arr indices)
        # See SimulationState.from_array for ordering
        P_val   = new_state_arr[3]
        X_total = new_state_arr[11] + new_state_arr[12] + new_state_arr[13] + new_state_arr[14]
        Visc    = new_state_arr[9]
        S_val   = new_state_arr[0]
        PAA_val = new_state_arr[29]

        # NOTE: X_total here is the morphology sum; if spec-parity failed in
        # cycle-4, swap to whichever field represents MATLAB X.X.y (total biomass
        # observable). See design spec Section 7.4.

        spec_i = jnp.where(
            i >= 10,
            raman_step(sub, P=P_val, X=X_total, viscosity=Visc,
                       S=S_val, PAA=PAA_val, k=k, h=h, T=T),
            jnp.zeros(2200, dtype=jnp.float64),
        )

        # PLS step (gated at i >= 11, uses prev_spec = spec_{i-1})
        paa_raw = jnp.where(
            i >= 11,
            pls_step(prev_spec),
            0.0,
        )
        paa_ma = (paa_pred_2 + paa_pred_1 + paa_raw) / 3.0
        paa_pred_i = jnp.where(i >= 21, paa_ma, paa_raw)
```

Carry update:

```python
        new_carry = (
            new_state_arr, mux_max, new_pH_H_hist, new_T_hist,
            Fc, Fh, Fb, Fa, new_muX_hist, k + 1,
            raman_key, spec_i, paa_pred_i, paa_pred_1,
        )
```

Output concatenation must include spec and paa_pred. Rather than bloating the single output array, prefer returning a tuple output:

```python
        output = (
            jnp.concatenate([new_state_arr, jnp.array([Fg, 100.0, Fs, Foil, Fa, Fb,
                             Fc, Fh, Fw, Fpaa, pressure, F_discharge]),
                             jnp.array([fault_ref])]),
            spec_i,
            paa_pred_i,
        )
        return new_carry, output
```

Update the caller (`_run_scan`, `_run_scan_batched`, and the `run_batch` assembly code) to unpack the tuple output and wire into `BatchData.Raman_Spec` / `PAA_pred`.

Imports to add at top of `simulation.py`:

```python
import jax.random as jr
from indpensim.analytics.raman import raman_step
from indpensim.analytics.pls   import pls_step
```

- [ ] **Step 4: Extend `api.py` PRNG namespacing**

In `api.py`, find `run_batch` and ensure:

```python
    master_key = jr.PRNGKey(config.seed if config.seed is not None else 0)
    sim_key    = jr.fold_in(master_key, 0)   # existing streams (unchanged when raman is on/off)
    raman_key  = jr.fold_in(master_key, 1)
```

Pass `raman_key` into the initial scan carry. When `raman_enabled=False`, skip the Raman/PLS branches by using `jnp.where(False, ...)` — this trace-time False constant folds the Raman ops out of the JIT'd graph.

- [ ] **Step 5: Run — expect PASS**

```bash
pytest tests/test_raman_integration.py::TestRamanScanIntegration -v
```

Expected: **5 passed.**

Most likely initial failure: gate off-by-one. Inspect failing index in the assertion message; the convention (see top of plan) is `i = k - 1`.

- [ ] **Step 6: Commit**

```bash
git add "Python conversion/indpensim/simulation.py" \
        "Python conversion/indpensim/api.py" \
        "Python conversion/tests/test_raman_integration.py"
git commit -m "feat(raman): wire raman_step and pls_step into lax.scan"
```

---

## Task 17: Cycle 14 — No-regression guarantee when Raman disabled

**Files:**
- Modify: `Python conversion/tests/test_raman_integration.py`

- [ ] **Step 1: Write failing test**

Append to `tests/test_raman_integration.py`:

```python
class TestRamanNoRegression:
    """Turning Raman on/off must not perturb any non-Raman channel (cycle 14)."""

    def test_non_raman_channels_unchanged(self):
        cfg_off = _tiny_batch(raman_enabled=False, batch_length=10.0)
        cfg_on  = _tiny_batch(raman_enabled=True,  batch_length=10.0)

        r_off = run_batch(cfg_off)
        r_on  = run_batch(cfg_on)

        # Every non-Raman channel must be byte-identical
        for name in ["S", "P", "X", "V", "DO2", "pH", "T", "PAA", "NH3",
                     "CO2outgas", "OUR", "CER", "Fs", "Fg", "Viscosity"]:
            a = np.asarray(getattr(r_off.data, name).y)
            b = np.asarray(getattr(r_on.data,  name).y)
            np.testing.assert_array_equal(
                a, b,
                err_msg=f"channel {name} changed when Raman was enabled — "
                        f"PRNG namespacing is leaking"
            )

    def test_raman_disabled_yields_zero_channels(self):
        r = run_batch(_tiny_batch(raman_enabled=False, batch_length=5.0))
        assert bool(jnp.all(r.data.Raman_Spec.y == 0.0))
        assert bool(jnp.all(r.data.PAA_pred.y  == 0.0))
```

- [ ] **Step 2: Run — expect either PASS or FAIL**

```bash
pytest tests/test_raman_integration.py::TestRamanNoRegression -v
```

If Task 16 correctly used `jr.fold_in(master_key, 0)` for `sim_key` *regardless of whether Raman is enabled*, this passes. If it used `master_key` directly when Raman is off and `fold_in` only when on, non-Raman channels will shift and this test fails.

- [ ] **Step 3: Fix PRNG namespacing (only if failing)**

In `api.py`, ensure `sim_key = jr.fold_in(master_key, 0)` is derived unconditionally.

- [ ] **Step 4: Run — expect PASS**

```bash
pytest tests/test_raman_integration.py::TestRamanNoRegression -v
pytest tests/test_oracle.py -v  # existing oracle regression check
```

Existing `test_oracle.py` must still pass (`oracle_data.mat` was regenerated with `Raman_spec=2`, which changes nothing for non-Raman channels if the fix is correct — but tolerance in `test_oracle_parity` may need to widen by at most 1e-12 for Octave/MATLAB float drift on non-Raman channels).

- [ ] **Step 5: Commit**

```bash
git add "Python conversion/tests/test_raman_integration.py" \
        "Python conversion/indpensim/api.py"
git commit -m "test(raman): no-regression guarantee when raman_enabled=False"
```

---

## Task 18: Cycle 15 — Full-batch oracle parity for PAA_pred

**Files:**
- Modify: `Python conversion/tests/test_raman_integration.py`

- [ ] **Step 1: Write failing test**

Append to `tests/test_raman_integration.py`:

```python
import scipy.io as sio
from pathlib import Path


class TestFullBatchOracleParity:
    """End-to-end PAA_pred trajectory vs Octave oracle (cycle 15).

    Noise diverges between Octave randi() and JAX randint() so the trajectory
    tolerance is relaxed to 5% relative.
    """

    @pytest.fixture(scope="class")
    def oracle(self):
        oracle_path = Path(__file__).parents[2] / "IndPenSim_V2.01" / "oracle_data.mat"
        return sio.loadmat(str(oracle_path), simplify_cells=True)

    def test_paa_pred_trajectory_matches_octave(self, oracle):
        # Build config matching octave_oracle_raman.m
        cfg = SimulationConfig(
            batch_number=1, batch_length=230.0, sampling_time=0.2,
            seed=0, control_strategy="recipe", faults=0,
            disturbances_enabled=False, raman_enabled=True,
            T_setpoint=298.0, pH_setpoint=6.5,
        )
        res = run_batch(cfg)
        paa_py = np.asarray(res.data.PAA_pred.y)

        paa_oct = np.asarray(oracle["X"]["PAA_pred"]["y"]).ravel()

        # Align lengths (oracle may have N+1 from 0-indexed time axis)
        n = min(len(paa_py), len(paa_oct))
        paa_py = paa_py[:n]
        paa_oct = paa_oct[:n]

        # Only compare where both are nonzero (after k >= 12)
        mask = (paa_py != 0) & (paa_oct != 0)

        rel_err = np.abs(paa_py[mask] - paa_oct[mask]) / (np.abs(paa_oct[mask]) + 1e-8)
        # Trajectory-level 95th percentile: <= 5%
        assert np.percentile(rel_err, 95) < 0.05, \
            f"p95 relative error {np.percentile(rel_err, 95):.3f} exceeds 5%"

    def test_raman_spec_peak_locations_match(self, oracle):
        cfg = SimulationConfig(
            batch_number=1, batch_length=230.0, sampling_time=0.2,
            seed=0, raman_enabled=True, disturbances_enabled=False,
        )
        res = run_batch(cfg)
        # Pick a mid-batch step and verify the top-3 peak wavenumbers match
        py_spec  = np.asarray(res.data.Raman_Spec.y[500])
        oct_spec = np.asarray(oracle["X"]["Raman_Spec"]["Intensity"])[:, 500]
        py_top   = np.argsort(py_spec)[-5:]
        oct_top  = np.argsort(oct_spec)[-5:]
        # At least 3 of the top-5 peaks must coincide within ±3 wavenumbers
        matches = sum(any(abs(a - b) <= 3 for b in oct_top) for a in py_top)
        assert matches >= 3, f"only {matches}/5 top peaks match Octave"
```

- [ ] **Step 2: Run — expect FAIL or PASS**

```bash
pytest tests/test_raman_integration.py::TestFullBatchOracleParity -v
```

If `p95 relative error > 5%`: the likely causes, in decreasing order of likelihood, are:
1. Wrong biomass variable in `raman_step` (morphology sum vs total biomass)
2. Noise magnitude off (check `_noise_step` multiplier — MATLAB uses `+10*smooth(...)`)
3. Time normalization convention (`k / (T/h)` vs `k*h/T`)

- [ ] **Step 3: Investigate & fix if failing**

Use the diagnostic:

```python
# Quick in-REPL diagnostic
import numpy as np, scipy.io as sio
d = sio.loadmat("../IndPenSim_V2.01/oracle_data.mat", simplify_cells=True)
oct_spec = np.asarray(d["X"]["Raman_Spec"]["Intensity"])
# Compare Python spec at one mid-batch timestep to Octave
```

Tune one knob at a time, rerun cycle 4 to confirm noise-free parity holds, then rerun cycle 15.

- [ ] **Step 4: Run — expect PASS**

```bash
pytest tests/test_raman_integration.py -v
pytest tests/ -v  # full suite regression check
```

- [ ] **Step 5: Commit**

```bash
git add "Python conversion/tests/test_raman_integration.py"
git commit -m "test(raman): full-batch PAA_pred oracle parity within 5%"
```

---

## Task 19: Final regression + cleanup

- [ ] **Step 1: Run the full test suite**

```bash
cd "Python conversion"
pytest tests/ -v --tb=short
```

Expected: all tests pass. If any existing test regressed, root-cause before continuing — do not relax tolerances.

- [ ] **Step 2: Remove the legacy scaffolding comment in `simulation.py`**

The old import `from indpensim.analytics.raman import RamanModel` was replaced during Task 16. Confirm it's gone:

```bash
grep -n "RamanModel" indpensim/simulation.py
```

Expected: no matches.

- [ ] **Step 3: Final commit**

```bash
git add -A
git commit -m "chore(raman): final cleanup after Raman+PLS port"
```

- [ ] **Step 4: Summarize in a branch note**

```bash
git log --oneline feature/raman-spectroscopy ^main | head -25
```

---

## Self-Review Checklist (author does this before handing off)

- [ ] Every cycle from the spec (1–15) has a corresponding task
- [ ] No step contains TBD/TODO/"add validation"/"similar to Task N"
- [ ] Function/variable names are consistent across tasks (`raman_step`, `pls_step`, `load_reference_spectrum`, `load_pls_coefficients`)
- [ ] Every code step shows complete code — no "... existing ..." where behavior is being defined
- [ ] File paths are exact, relative to `/Users/ahmedsamir/Projects/agentic-bioprocesses/penicillin-gym/`
- [ ] Commands runnable as-is (no variables to substitute)
- [ ] Fallback paths documented where Octave/MATLAB edge cases may diverge (Tasks 2, 8, 11)
