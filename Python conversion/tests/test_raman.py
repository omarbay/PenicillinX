"""Unit tests for indpensim.analytics.raman."""
from __future__ import annotations
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

from indpensim.analytics.raman import _baseline, _gaussian_peak, WAVENUMBER_MAX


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
