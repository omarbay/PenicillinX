"""Unit tests for Raman spectroscopy simulation."""

import pytest
import jax
import jax.numpy as jnp
import jax.random as jr
import numpy as np

jax.config.update("jax_enable_x64", True)


@pytest.fixture(scope="module")
def raman_model():
    from indpensim.analytics.raman import RamanModel
    return RamanModel()


@pytest.fixture(scope="module")
def default_state():
    from indpensim.core.types import InitialConditions, SimulationState
    return SimulationState.from_initial_conditions(InitialConditions())


class TestRamanModelInit:
    def test_wavenumbers_shape(self, raman_model):
        assert raman_model.wavenumbers.shape == (2200,)

    def test_wavenumber_axis_shape(self, raman_model):
        assert raman_model.wavenumber_axis.shape == (2200,)

    def test_reference_spectra_shape(self, raman_model):
        assert raman_model.reference_spectra.shape == (2200,)

    def test_wavenumber_axis_descending(self, raman_model):
        axis = np.array(raman_model.wavenumber_axis)
        assert axis[0] > axis[-1]


class TestGenerateSpectrum:
    """Tests for RamanModel.generate_spectrum."""

    def test_output_shape(self, raman_model, default_state):
        spectrum = raman_model.generate_spectrum(
            key=jr.PRNGKey(0),
            state=default_state,
            k=50, h=0.2, T=200.0,
        )
        assert spectrum.shape == (2200,)

    def test_output_is_finite(self, raman_model, default_state):
        spectrum = raman_model.generate_spectrum(
            key=jr.PRNGKey(0),
            state=default_state,
            k=50, h=0.2, T=200.0,
        )
        assert jnp.all(jnp.isfinite(spectrum))

    def test_different_keys_produce_different_spectra(self, raman_model, default_state):
        s1 = raman_model.generate_spectrum(
            key=jr.PRNGKey(1), state=default_state, k=50, h=0.2, T=200.0,
        )
        s2 = raman_model.generate_spectrum(
            key=jr.PRNGKey(2), state=default_state, k=50, h=0.2, T=200.0,
        )
        assert not jnp.allclose(s1, s2)

    def test_same_key_produces_same_spectrum(self, raman_model, default_state):
        s1 = raman_model.generate_spectrum(
            key=jr.PRNGKey(7), state=default_state, k=50, h=0.2, T=200.0,
        )
        s2 = raman_model.generate_spectrum(
            key=jr.PRNGKey(7), state=default_state, k=50, h=0.2, T=200.0,
        )
        assert jnp.allclose(s1, s2)
