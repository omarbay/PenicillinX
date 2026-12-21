"""Unit tests for pls_step_filtered (3-point moving average wrapper)."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from penicillin_gym.sim.sensors.pls import pls_step, pls_step_filtered


def _arbitrary_spectrum(seed: int = 0) -> jnp.ndarray:
    rng = np.random.default_rng(seed)
    return jnp.asarray(rng.normal(size=(2200,)), dtype=jnp.float64)


class TestPlsStepFiltered:
    def test_warmup_returns_raw_when_k_le_20(self):
        spec = _arbitrary_spectrum(0)
        raw = float(pls_step(spec))
        # prev_filtered should be ignored when k <= 20
        out = float(pls_step_filtered(spec, prev_filtered=(999.0, -999.0), k=20))
        assert out == pytest.approx(raw, rel=1e-12)

    def test_warmup_returns_raw_when_k_lt_20(self):
        spec = _arbitrary_spectrum(1)
        raw = float(pls_step(spec))
        out = float(pls_step_filtered(spec, prev_filtered=(50.0, 100.0), k=5))
        assert out == pytest.approx(raw, rel=1e-12)

    def test_filtered_is_three_point_average_when_k_gt_20(self):
        spec = _arbitrary_spectrum(2)
        raw = float(pls_step(spec))
        prev = (200.0, 100.0)
        out = float(pls_step_filtered(spec, prev_filtered=prev, k=21))
        assert out == pytest.approx((raw + prev[0] + prev[1]) / 3.0, rel=1e-12)

    def test_filtered_uses_prev_filtered_not_raw(self):
        # If the wrapper accidentally averaged with raw values, this would catch it.
        spec = _arbitrary_spectrum(3)
        raw = float(pls_step(spec))
        prev = (raw + 500.0, raw - 500.0)
        out = float(pls_step_filtered(spec, prev_filtered=prev, k=100))
        # mean of (raw, raw+500, raw-500) = raw exactly
        assert out == pytest.approx(raw, abs=1e-9)

    def test_jit_compiles(self):
        # k must be a static int for the jnp.where boundary to work cleanly.
        @jax.jit
        def call(spec, prev0, prev1):
            return pls_step_filtered(spec, prev_filtered=(prev0, prev1), k=42)

        spec = _arbitrary_spectrum(4)
        out = float(call(spec, jnp.float64(10.0), jnp.float64(20.0)))
        raw = float(pls_step(spec))
        assert out == pytest.approx((raw + 10.0 + 20.0) / 3.0, rel=1e-12)
