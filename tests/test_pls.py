"""Unit tests for indpensim.analytics.pls."""
from __future__ import annotations
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from penicillin_gym.sim.sensors.pls import _paa_bands, load_pls_coefficients, _savgol_filter, _savgol_diff, pls_step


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


class TestPlsCoefficients:
    def test_shape_is_212(self):
        b = load_pls_coefficients()
        assert b.shape == (212,)

    def test_dtype_is_float64(self):
        b = load_pls_coefficients()
        assert b.dtype == jnp.float64

    def test_matches_fixture_on_disk(self):
        b_loaded = np.asarray(load_pls_coefficients())
        disk = np.load(Path(__file__).parents[1] / "src" / "penicillin_gym"
                       / "sim" / "sensors" / "data" / "paa_pls_coeffs.npy")
        np.testing.assert_array_equal(b_loaded, disk)


class TestSavgolFilter:
    """Validate against scipy.signal.savgol_filter (reference implementation
    with mode='interp' is mathematically equivalent to MATLAB sgolayfilt)."""

    def test_matches_scipy_interior(self):
        import scipy.signal as sps
        key = jax.random.PRNGKey(0)
        x = jax.random.normal(key, (500,), dtype=jnp.float64)
        ours   = np.asarray(_savgol_filter(x))
        theirs = sps.savgol_filter(np.asarray(x), window_length=5, polyorder=2, mode="interp")
        np.testing.assert_allclose(ours, theirs, rtol=1e-10, atol=1e-10)

    def test_matches_scipy_on_reference_spectrum(self):
        """Real-world test: the actual Raman reference spectrum."""
        import scipy.signal as sps
        from penicillin_gym.sim.sensors.raman import load_reference_spectrum
        x = load_reference_spectrum()
        ours   = np.asarray(_savgol_filter(x))
        theirs = sps.savgol_filter(np.asarray(x), window_length=5, polyorder=2, mode="interp")
        np.testing.assert_allclose(ours, theirs, rtol=1e-10, atol=1e-10)

    def test_preserves_length(self):
        x = jnp.arange(2200, dtype=jnp.float64)
        out = _savgol_filter(x)
        assert out.shape == (2200,)

    def test_constant_input_preserved(self):
        """SG filter applied to a constant should return the same constant."""
        x = jnp.full(100, 7.3, dtype=jnp.float64)
        out = np.asarray(_savgol_filter(x))
        np.testing.assert_allclose(out, 7.3, rtol=1e-12, atol=1e-12)

    def test_quadratic_exactly_preserved(self):
        """Polyorder 2 must reproduce any quadratic exactly (within fp error)."""
        x = jnp.arange(100, dtype=jnp.float64)
        q = 2.0 + 3.0 * x + 0.5 * x**2
        out = np.asarray(_savgol_filter(q))
        np.testing.assert_allclose(out, np.asarray(q), rtol=1e-10, atol=1e-8)


class TestSavgolDiff:
    def test_length_is_n_minus_1(self):
        x = jnp.arange(2200, dtype=jnp.float64)
        out = _savgol_diff(x)
        assert out.shape == (2199,)

    def test_matches_filter_then_diff(self):
        key = jax.random.PRNGKey(3)
        x = jax.random.normal(key, (200,), dtype=jnp.float64)
        filtered = np.asarray(_savgol_filter(x))
        out = np.asarray(_savgol_diff(x))
        np.testing.assert_array_equal(out, np.diff(filtered))

    def test_octave_fixture_parity(self):
        """Skipped until Octave fixture is generated."""
        fx = Path(__file__).parent / "fixtures" / "savgol_fixture.npz"
        if not fx.exists():
            pytest.skip(f"Octave fixture not yet generated: {fx}")
        oracle = np.load(fx)
        out = np.asarray(_savgol_diff(jnp.asarray(oracle["synthetic"])))
        np.testing.assert_allclose(out, oracle["sg_diff"], rtol=1e-10, atol=1e-10)


class TestPlsStep:
    def test_returns_scalar(self):
        spec = jnp.ones(2200, dtype=jnp.float64)
        out = pls_step(spec)
        assert out.shape == ()

    def test_dtype_is_float64(self):
        spec = jnp.ones(2200, dtype=jnp.float64)
        out = pls_step(spec)
        assert out.dtype == jnp.float64

    def test_deterministic(self):
        """Same input → identical scalar output."""
        key = jax.random.PRNGKey(0)
        spec = jax.random.normal(key, (2200,), dtype=jnp.float64)
        a = float(pls_step(spec))
        b = float(pls_step(spec))
        assert a == b

    def test_matches_manual_pipeline(self):
        """pls_step(spec) == bands(savgol_diff(spec)) · coeffs."""
        key = jax.random.PRNGKey(1)
        spec = jax.random.normal(key, (2200,), dtype=jnp.float64)
        out = float(pls_step(spec))
        manual = float(jnp.dot(
            _paa_bands(_savgol_diff(spec)),
            load_pls_coefficients(),
        ))
        assert out == manual

    def test_produces_finite_output_on_raman_step(self):
        """End-to-end: a synthetic Raman spectrum must yield a finite PAA_pred."""
        from penicillin_gym.sim.sensors.raman import raman_step_noise_free
        spec = raman_step_noise_free(
            P=5.0, X=30.0, viscosity=50.0, S=0.5, PAA=1200.0, k=200, h=0.2, T=230.0,
        )
        out = float(pls_step(spec))
        assert np.isfinite(out)

    def test_octave_fixture_parity(self):
        """Skipped until Octave fixture is generated."""
        fx = Path(__file__).parent / "fixtures" / "pls_step_fixture.npz"
        if not fx.exists():
            pytest.skip(f"Octave fixture not yet generated: {fx}")
        data = np.load(fx)
        spec = jnp.asarray(data["input_spec"])
        expected = float(data["paa_pred_scalar"])
        out = float(pls_step(spec))
        np.testing.assert_allclose(out, expected, rtol=1e-8, atol=1e-8)
