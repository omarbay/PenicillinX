"""Unit tests for indpensim.analytics.raman."""
from __future__ import annotations
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from penicillin_gym.sim.sensors.raman import _baseline, _gaussian_peak, WAVENUMBER_MAX


class TestBaseline:
    def test_baseline_matches_analytical(self):
        w = jnp.arange(1, WAVENUMBER_MAX + 1, dtype=jnp.float64)
        out = np.asarray(_baseline(w))
        expected = np.exp(np.arange(1, WAVENUMBER_MAX + 1) / 1100.0) - 0.5
        np.testing.assert_allclose(out, expected, rtol=1e-12, atol=1e-12)

    def test_baseline_endpoints(self):
        w = jnp.array([1.0, 1100.0, 2200.0])
        out = np.asarray(_baseline(w))
        np.testing.assert_allclose(
            out, [np.exp(1/1100)-0.5, np.exp(1)-0.5, np.exp(2)-0.5], rtol=1e-12
        )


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


from penicillin_gym.sim.sensors.raman import (
    load_reference_spectrum,
    raman_step_noise_free,
    _smooth_matlab,
    _noise_step,
    raman_step,
)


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
        disk = np.load(Path(__file__).parents[1] / "src" / "penicillin_gym"
                       / "sim" / "sensors" / "data" / "reference_spectra.npy")
        np.testing.assert_array_equal(ref, disk)


class TestRamanStepNoiseFree:
    """Structural + self-consistency tests. Octave-fixture parity deferred."""

    @pytest.fixture(scope="class")
    def kwargs(self):
        return dict(P=5.0, X=30.0, viscosity=50.0, S=0.5, PAA=1200.0, k=200, h=0.2, T=230.0)

    def test_shape_and_dtype(self, kwargs):
        spec = raman_step_noise_free(**kwargs)
        assert spec.shape == (2200,)
        assert spec.dtype == jnp.float64

    def test_all_finite(self, kwargs):
        spec = raman_step_noise_free(**kwargs)
        assert bool(jnp.all(jnp.isfinite(spec)))

    def test_deterministic(self, kwargs):
        """Same inputs → identical output (no hidden RNG)."""
        a = np.asarray(raman_step_noise_free(**kwargs))
        b = np.asarray(raman_step_noise_free(**kwargs))
        np.testing.assert_array_equal(a, b)

    def test_higher_PAA_raises_paa_band(self, kwargs):
        """PAA band (around wavenumber 419) must grow with PAA concentration."""
        low  = np.asarray(raman_step_noise_free(**{**kwargs, "PAA": 500.0}))
        high = np.asarray(raman_step_noise_free(**{**kwargs, "PAA": 2000.0}))
        # Sum of magnitudes in the PAA peak region (±30 around center 419)
        band = slice(389, 450)
        assert (high[band] - low[band]).sum() > 0, "PAA band did not increase with [PAA]"

    def test_higher_P_raises_prod_band(self, kwargs):
        """Penicillin (product) peaks at 800 & 1200 must grow with P."""
        low  = np.asarray(raman_step_noise_free(**{**kwargs, "P": 1.0}))
        high = np.asarray(raman_step_noise_free(**{**kwargs, "P": 40.0}))
        band = slice(770, 1230)
        # Both peaks combined should rise
        assert (high[band] - low[band]).sum() > 0, "Product bands did not rise with P"

    def test_octave_fixture_parity(self):
        """Skipped until Octave fixture is generated (Task 3/8 of plan)."""
        from pathlib import Path
        fx = Path(__file__).parent / "fixtures" / "raman_noise_free.npz"
        if not fx.exists():
            pytest.skip(f"Octave fixture not yet generated: {fx}")
        oracle = np.load(fx)
        states = [
            dict(P=0.2,  X=5.0,  viscosity=10.0,  S=5.0,   PAA=1500.0),
            dict(P=5.0,  X=30.0, viscosity=50.0,  S=0.5,   PAA=1200.0),
            dict(P=20.0, X=40.0, viscosity=100.0, S=0.1,   PAA=800.0),
            dict(P=30.0, X=35.0, viscosity=200.0, S=0.05,  PAA=400.0),
        ]
        k_values = [50, 200, 500, 1000]
        for idx, (st, k) in enumerate(zip(states, k_values)):
            spec = np.asarray(raman_step_noise_free(
                P=st["P"], X=st["X"], viscosity=st["viscosity"],
                S=st["S"], PAA=st["PAA"], k=k, h=0.2, T=230.0,
            ))
            expected = oracle[f"spec_{idx+1}"]
            np.testing.assert_allclose(spec, expected, rtol=1e-6, atol=1e-4)


class TestSmoothMatlab:
    """Sanity + self-consistency tests for MATLAB smooth(x, 25)."""

    def test_constant_input_preserved(self):
        x = jnp.full(2200, 3.7, dtype=jnp.float64)
        out = np.asarray(_smooth_matlab(x, 25))
        np.testing.assert_allclose(out, 3.7, rtol=1e-12)

    def test_interior_is_25_point_mean(self):
        key = jax.random.PRNGKey(0)
        x = jax.random.normal(key, (2200,), dtype=jnp.float64)
        out = np.asarray(_smooth_matlab(x, 25))
        x_np = np.asarray(x)
        # Index 100 is deep interior — window [88..112] inclusive, length 25
        expected = x_np[88:113].mean()
        np.testing.assert_allclose(out[100], expected, rtol=1e-12)

    def test_boundary_shrinking_window(self):
        """Index 0 should be just x[0]; index 1 should be mean(x[0:3]); etc."""
        x = jnp.arange(100, dtype=jnp.float64)
        out = np.asarray(_smooth_matlab(x, 25))
        assert out[0] == 0.0                       # window = [0..0]
        np.testing.assert_allclose(out[1], (0+1+2)/3)          # window = [0..2]
        np.testing.assert_allclose(out[2], (0+1+2+3+4)/5)      # window = [0..4]
        # Symmetric at the other end
        assert out[-1] == 99.0
        np.testing.assert_allclose(out[-2], (97+98+99)/3)

    def test_even_span_becomes_odd(self):
        """smooth(x, 24) should behave as smooth(x, 23) per MATLAB convention."""
        key = jax.random.PRNGKey(1)
        x = jax.random.normal(key, (200,), dtype=jnp.float64)
        a = np.asarray(_smooth_matlab(x, 24))
        b = np.asarray(_smooth_matlab(x, 23))
        np.testing.assert_array_equal(a, b)

    def test_octave_fixture_parity(self):
        """Skipped until Octave fixture is generated."""
        from pathlib import Path
        fx = Path(__file__).parent / "fixtures" / "smooth_fixture.npz"
        if not fx.exists():
            pytest.skip(f"Octave fixture not yet generated: {fx}")
        oracle = np.load(fx)
        out = np.asarray(_smooth_matlab(jnp.asarray(oracle["walk"]), 25))
        np.testing.assert_allclose(out, oracle["smoothed"], rtol=1e-10, atol=1e-10)


class TestNoiseStep:
    def test_shape_and_dtype(self):
        out = _noise_step(jax.random.PRNGKey(0))
        assert out.shape == (2200,)
        assert out.dtype == jnp.float64

    def test_same_key_gives_identical(self):
        n1 = np.asarray(_noise_step(jax.random.PRNGKey(42)))
        n2 = np.asarray(_noise_step(jax.random.PRNGKey(42)))
        np.testing.assert_array_equal(n1, n2)

    def test_different_keys_differ(self):
        n1 = np.asarray(_noise_step(jax.random.PRNGKey(1)))
        n2 = np.asarray(_noise_step(jax.random.PRNGKey(2)))
        assert not np.array_equal(n1, n2)

    def test_smoothed_correlations(self):
        """Smoothing induces correlations: std(diff) should be much smaller than std(values)."""
        noise = np.asarray(_noise_step(jax.random.PRNGKey(7)))
        diffs = np.diff(noise)
        assert np.std(diffs) < np.std(noise) * 0.5

    def test_statistical_drift_over_many_keys(self):
        """Mean of noise across many keys should be small relative to magnitude."""
        means = np.array([
            float(np.asarray(_noise_step(jax.random.PRNGKey(i))).mean())
            for i in range(200)
        ])
        # Each noise vector is a smoothed random walk — pooling 200 keys, the
        # grand mean should be much smaller than the per-vector std.
        pooled_std = np.array([
            float(np.asarray(_noise_step(jax.random.PRNGKey(i))).std())
            for i in range(50)
        ]).mean()
        assert abs(means.mean()) < pooled_std  # sanity: not wildly biased


class TestRamanStep:
    def test_noise_free_plus_noise_decomposition(self):
        """raman_step(key, ...) == raman_step_noise_free(...) + _noise_step(key)."""
        kwargs = dict(P=5.0, X=30.0, viscosity=50.0, S=0.5, PAA=1200.0, k=200, h=0.2, T=230.0)
        key = jax.random.PRNGKey(0)
        combined = np.asarray(raman_step(key, **kwargs))
        det      = np.asarray(raman_step_noise_free(**kwargs))
        noise    = np.asarray(_noise_step(key))
        np.testing.assert_allclose(combined, det + noise, rtol=1e-12, atol=1e-10)

    def test_shape(self):
        key = jax.random.PRNGKey(0)
        kwargs = dict(P=5.0, X=30.0, viscosity=50.0, S=0.5, PAA=1200.0, k=200, h=0.2, T=230.0)
        out = raman_step(key, **kwargs)
        assert out.shape == (2200,)

    def test_different_keys_differ(self):
        kwargs = dict(P=5.0, X=30.0, viscosity=50.0, S=0.5, PAA=1200.0, k=200, h=0.2, T=230.0)
        a = np.asarray(raman_step(jax.random.PRNGKey(0), **kwargs))
        b = np.asarray(raman_step(jax.random.PRNGKey(1), **kwargs))
        assert not np.array_equal(a, b)
