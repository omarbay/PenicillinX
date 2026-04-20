"""Unit tests for indpensim.analytics.pls."""
from __future__ import annotations
from pathlib import Path

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import pytest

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
