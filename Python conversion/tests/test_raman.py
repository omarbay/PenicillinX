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
        np.testing.assert_allclose(
            out, [np.exp(1/1100)-0.5, np.exp(1)-0.5, np.exp(2)-0.5], rtol=1e-12
        )
