"""Unit tests for disturbance array generation."""

import pytest
import jax
import jax.numpy as jnp
import jax.random as jr

jax.config.update("jax_enable_x64", True)


class TestZeroDisturbances:
    """Tests for create_zero_disturbances — deterministic all-zero path."""

    @pytest.fixture(autouse=True)
    def _import(self):
        from penicillin_gym.sim.disturbances.generator import (
            DisturbanceArrays,
            create_zero_disturbances,
        )
        self.DisturbanceArrays = DisturbanceArrays
        self.create_zero = create_zero_disturbances

    def test_returns_disturbance_arrays(self):
        d = self.create_zero(T=10.0, h=0.2)
        assert isinstance(d, self.DisturbanceArrays)

    def test_all_eight_fields_present(self):
        d = self.create_zero(T=10.0, h=0.2)
        assert len(d) == 8

    def test_all_fields_are_zero(self):
        d = self.create_zero(T=10.0, h=0.2)
        for arr in d:
            assert jnp.all(arr == 0.0)

    def test_shape_matches_timesteps(self):
        T, h = 10.0, 0.2
        N = int(T / h) + 1
        d = self.create_zero(T=T, h=h)
        for arr in d:
            assert arr.shape == (N,) or arr.shape[0] >= int(T / h)


class TestGenerateDisturbances:
    """Tests for generate_disturbances — stochastic path."""

    @pytest.fixture(autouse=True)
    def _import(self):
        from penicillin_gym.sim.disturbances.generator import (
            DisturbanceArrays,
            generate_disturbances,
        )
        self.DisturbanceArrays = DisturbanceArrays
        self.generate = generate_disturbances

    def test_returns_disturbance_arrays(self):
        key = jr.PRNGKey(0)
        d = self.generate(key=key, T=10.0, h=0.2)
        assert isinstance(d, self.DisturbanceArrays)

    def test_all_eight_fields_present(self):
        key = jr.PRNGKey(0)
        d = self.generate(key=key, T=10.0, h=0.2)
        assert len(d) == 8

    def test_different_keys_give_different_disturbances(self):
        d1 = self.generate(key=jr.PRNGKey(0), T=10.0, h=0.2)
        d2 = self.generate(key=jr.PRNGKey(1), T=10.0, h=0.2)
        # At least one field should differ
        any_different = any(
            not jnp.allclose(a1, a2) for a1, a2 in zip(d1, d2)
        )
        assert any_different

    def test_same_key_gives_same_disturbances(self):
        d1 = self.generate(key=jr.PRNGKey(42), T=10.0, h=0.2)
        d2 = self.generate(key=jr.PRNGKey(42), T=10.0, h=0.2)
        for a1, a2 in zip(d1, d2):
            assert jnp.allclose(a1, a2)

    def test_field_names_match_expected(self):
        expected = {
            "distMuP", "distMuX", "distcs", "distcoil",
            "distabc", "distPAA", "distTcin", "distO_2in",
        }
        assert set(self.DisturbanceArrays._fields) == expected
