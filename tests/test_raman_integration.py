"""Scan-integration tests for Raman + PLS."""
from __future__ import annotations
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from penicillin_gym.sim.core.types import BatchData


class TestBatchDataRamanFields:
    def test_has_raman_spec_field(self):
        fields = BatchData.__dataclass_fields__ if hasattr(BatchData, "__dataclass_fields__") \
                 else set(dir(BatchData))
        assert "Raman_Spec" in fields

    def test_has_paa_pred_field(self):
        fields = BatchData.__dataclass_fields__ if hasattr(BatchData, "__dataclass_fields__") \
                 else set(dir(BatchData))
        assert "PAA_pred" in fields

    def test_raman_spec_is_2d(self):
        """Raman_Spec.y should be shape (N, 2200) after BatchData.create."""
        b = BatchData.create(h=0.2, T=230.0)
        assert b.Raman_Spec.y.shape == (int(230.0 / 0.2), 2200)

    def test_paa_pred_is_1d(self):
        b = BatchData.create(h=0.2, T=230.0)
        assert b.PAA_pred.y.shape == (int(230.0 / 0.2),)


from penicillin_gym.sim.api import SimulationConfig, run_batch
from precision_tol import rtol as _rtol, atol as _atol


def _tiny_batch(**overrides):
    """Build a small config for fast integration tests."""
    cfg = SimulationConfig(
        batch_number=1, batch_length=5.0, sampling_time=0.2,
        seed=42, control_strategy="recipe", faults=0,
        disturbances_enabled=False, raman_enabled=True,
    )
    for k, v in overrides.items():
        cfg_dict = {f: getattr(cfg, f) for f in cfg.__dataclass_fields__}
        cfg_dict[k] = v
        cfg = SimulationConfig(**cfg_dict)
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
        from penicillin_gym.sim.sensors.pls import pls_step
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

        # float32 needs 4.55e-7 here (measured); 1e-8 is below its epsilon.
        np.testing.assert_allclose(
            paa, expected, rtol=_rtol(1e-8, 2e-6), atol=_atol(1e-8, 2e-6)
        )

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


from pathlib import Path


_ORACLE_SAMPLE_INDICES = (50, 200, 500, 800, 1000)


class TestFullBatchOracleParity:
    """End-to-end Raman_Spec output parity vs Octave oracle (cycle 15).

    The Octave oracle is generated with Ctrl_flags.Raman_spec = 1, which
    records Raman spectra every step but does NOT feed PLS PAA predictions
    back into the PID that drives Fpaa (that feedback path is gated on
    Raman_spec == 2 in fctrl_indpensim.m:400-440). The Python port is
    observation-only, so both simulators run the same control law and we
    can compare the Raman_Spec output directly.

    Two irreducible sources of residual noise in the comparison:
      (1) randi()/randn() in Octave vs jax.random in Python give different
          noise sequences (non-deterministic peak/baseline noise overlay);
      (2) Octave lsode vs JAX dopri5 diverge on the underlying ODE state
          (X, P, S, PAA), which shifts the non-dominant peaks slightly as
          the batch progresses.

    We therefore validate STRUCTURAL parity — top-N peak locations and
    Pearson correlation of the full spectrum — at multiple timepoints
    spanning the batch. Bit-level step parity of the Raman synthesis
    kernel itself is already covered by TestRamanStepNoiseFree and
    TestSavgolDiff against dedicated fixtures.

    Compact extract at `tests/fixtures/oracle_raman_spec.npz` is produced
    by `scripts/octave_oracle_raman.m` + `scripts/build_fixtures.py`.
    """

    @pytest.fixture(scope="class")
    def oracle(self):
        fx = Path(__file__).parent / "fixtures" / "oracle_raman_spec.npz"
        if not fx.exists():
            pytest.skip(f"Octave Raman oracle not yet extracted: {fx}")
        return np.load(fx)

    @pytest.fixture(scope="class")
    def py_batch(self):
        cfg = SimulationConfig(
            batch_number=1, batch_length=230.0, sampling_time=0.2,
            seed=0, control_strategy="recipe", faults=0,
            disturbances_enabled=False, raman_enabled=True,
        )
        return run_batch(cfg)

    def test_raman_spec_peak_locations_match(self, oracle, py_batch):
        """Top-5 peak locations must match within ±3 wavenumbers at every
        sampled timepoint across the batch."""
        py_spec = np.asarray(py_batch.data.Raman_Spec.y)
        for k in _ORACLE_SAMPLE_INDICES:
            key = f"raman_spec_{k}"
            if key not in oracle.files:
                continue
            oct_col = np.asarray(oracle[key]).ravel()
            py_col = py_spec[k]
            py_top = np.argsort(py_col)[-5:]
            oct_top = np.argsort(oct_col)[-5:]
            matches = sum(any(abs(a - b) <= 3 for b in oct_top) for a in py_top)
            assert matches >= 4, (
                f"k={k}: only {matches}/5 top peaks match Octave "
                f"(py_top={sorted(py_top.tolist())}, oct_top={sorted(oct_top.tolist())})"
            )

    def test_raman_spec_correlation_high(self, oracle, py_batch):
        """Pearson correlation between the Python and Octave Raman spectrum
        must exceed 0.99 at every sampled timepoint. This asserts structural
        parity of the spectrum shape (peak positions and relative heights)
        while tolerating the additive noise divergence between the two
        PRNG streams."""
        py_spec = np.asarray(py_batch.data.Raman_Spec.y)
        for k in _ORACLE_SAMPLE_INDICES:
            key = f"raman_spec_{k}"
            if key not in oracle.files:
                continue
            oct_col = np.asarray(oracle[key]).ravel()
            py_col = py_spec[k]
            corr = float(np.corrcoef(py_col, oct_col)[0, 1])
            assert corr > 0.99, (
                f"k={k}: Pearson correlation {corr:.4f} below 0.99 "
                f"(structural parity broken)"
            )


class TestFullBatchOracleParityMatlab:
    """Strict full-batch Raman_Spec output parity against a MATLAB-generated
    oracle (cycle 15 strict bar).

    This is NOT runnable in our CI because we do not have MATLAB;
    regenerating the strict oracle requires:

        1. In MATLAB, from the repo root:
             run('Python conversion/scripts/matlab_oracle_raman.m')
        2. cd "Python conversion"
           python scripts/extract_matlab_oracle.py

    That produces tests/fixtures/oracle_raman_paa_matlab.npz, which
    activates this test class. The MATLAB-generated oracle uses the same
    ode45 solver family as JAX's dopri5 and shares MATLAB's randn/rand
    sequence with the IndPenSim reference implementation — both of which
    the Octave regeneration cannot reproduce, which is why this class
    enforces a stricter Pearson floor (0.999) and requires all 5/5 top
    peaks to match, whereas the Octave class above tolerates 4/5 and 0.99.
    """

    @pytest.fixture(scope="class")
    def oracle(self):
        fx = Path(__file__).parent / "fixtures" / "oracle_raman_paa_matlab.npz"
        if not fx.exists():
            pytest.skip(
                "MATLAB oracle fixture not present. See class docstring for the "
                "two-step regeneration workflow (requires MATLAB + Curve Fitting "
                "Toolbox)."
            )
        return np.load(fx)

    @pytest.fixture(scope="class")
    def py_batch(self):
        cfg = SimulationConfig(
            batch_number=1, batch_length=230.0, sampling_time=0.2,
            seed=0, control_strategy="recipe", faults=0,
            disturbances_enabled=False, raman_enabled=True,
        )
        return run_batch(cfg)

    def test_raman_spec_matches_matlab_oracle(self, oracle, py_batch):
        """Strict parity: all 5 top peaks match within ±3 wavenumbers AND
        Pearson correlation > 0.999 at every sampled timepoint."""
        py_spec = np.asarray(py_batch.data.Raman_Spec.y)
        for k in _ORACLE_SAMPLE_INDICES:
            key = f"raman_spec_{k}"
            if key not in oracle.files:
                continue
            mat_col = np.asarray(oracle[key]).ravel()
            py_col = py_spec[k]
            py_top = np.argsort(py_col)[-5:]
            mat_top = np.argsort(mat_col)[-5:]
            matches = sum(any(abs(a - b) <= 3 for b in mat_top) for a in py_top)
            assert matches == 5, (
                f"k={k}: only {matches}/5 top peaks match MATLAB oracle"
            )
            corr = float(np.corrcoef(py_col, mat_col)[0, 1])
            assert corr > 0.999, (
                f"k={k}: Pearson correlation {corr:.5f} below 0.999"
            )
