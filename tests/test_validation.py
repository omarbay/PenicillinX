"""Unit tests for InitialConditions.validate() and validate_parameters()."""

import pytest
import jax
jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# InitialConditions.validate()
# ---------------------------------------------------------------------------

class TestInitialConditionsValidate:
    """Happy-path and error cases for InitialConditions.validate()."""

    def test_default_conditions_are_valid(self):
        """Default InitialConditions should pass validation."""
        from penicillin_gym.sim.core.types import InitialConditions
        InitialConditions().validate()  # should not raise

    def test_negative_substrate_raises(self):
        from penicillin_gym.sim.core.types import InitialConditions
        with pytest.raises(ValueError, match="S"):
            InitialConditions(S=-1.0).validate()

    def test_negative_do2_raises(self):
        from penicillin_gym.sim.core.types import InitialConditions
        with pytest.raises(ValueError, match="DO2"):
            InitialConditions(DO2=-0.1).validate()

    def test_negative_biomass_raises(self):
        from penicillin_gym.sim.core.types import InitialConditions
        with pytest.raises(ValueError, match="X"):
            InitialConditions(X=-0.5).validate()

    def test_zero_volume_raises(self):
        from penicillin_gym.sim.core.types import InitialConditions
        with pytest.raises(ValueError, match="V"):
            InitialConditions(V=0.0).validate()

    def test_ph_out_of_range_low_raises(self):
        from penicillin_gym.sim.core.types import InitialConditions
        with pytest.raises(ValueError, match="pH"):
            InitialConditions(pH=0.0).validate()

    def test_ph_out_of_range_high_raises(self):
        from penicillin_gym.sim.core.types import InitialConditions
        with pytest.raises(ValueError, match="pH"):
            InitialConditions(pH=14.0).validate()

    def test_temperature_too_low_raises(self):
        from penicillin_gym.sim.core.types import InitialConditions
        with pytest.raises(ValueError, match="T"):
            InitialConditions(T=249.0).validate()

    def test_temperature_too_high_raises(self):
        from penicillin_gym.sim.core.types import InitialConditions
        with pytest.raises(ValueError, match="T"):
            InitialConditions(T=401.0).validate()

    def test_zero_mux_raises(self):
        from penicillin_gym.sim.core.types import InitialConditions
        with pytest.raises(ValueError, match="mux"):
            InitialConditions(mux=0.0).validate()

    def test_zero_mup_raises(self):
        from penicillin_gym.sim.core.types import InitialConditions
        with pytest.raises(ValueError, match="mup"):
            InitialConditions(mup=0.0).validate()


# ---------------------------------------------------------------------------
# validate_parameters()
# ---------------------------------------------------------------------------

class TestValidateParameters:
    """Happy-path and error cases for validate_parameters()."""

    def test_default_parameters_are_valid(self):
        """Default ModelParameters should pass validation without raising."""
        from penicillin_gym.sim.core.parameters import create_default_parameters, validate_parameters
        params = create_default_parameters()
        validate_parameters(params)  # should not raise

    def test_negative_mu_p_raises(self):
        from penicillin_gym.sim.core.parameters import create_default_parameters, validate_parameters
        import equinox as eqx
        params = create_default_parameters()
        params = eqx.tree_at(lambda p: p.mu_p, params, -0.01)
        with pytest.raises(ValueError):
            validate_parameters(params)

    def test_negative_mux_max_raises(self):
        from penicillin_gym.sim.core.parameters import create_default_parameters, validate_parameters
        import equinox as eqx
        params = create_default_parameters()
        params = eqx.tree_at(lambda p: p.mux_max, params, 0.0)
        with pytest.raises(ValueError):
            validate_parameters(params)

    def test_temperature_out_of_range_raises(self):
        from penicillin_gym.sim.core.parameters import create_default_parameters, validate_parameters
        import equinox as eqx
        params = create_default_parameters()
        params = eqx.tree_at(lambda p: p.Tf, params, 600.0)
        with pytest.raises(ValueError):
            validate_parameters(params)

    def test_epsilon_out_of_range_raises(self):
        from penicillin_gym.sim.core.parameters import create_default_parameters, validate_parameters
        import equinox as eqx
        params = create_default_parameters()
        # epsilon must be in (0, 1); set to 1.5 → invalid
        params = eqx.tree_at(lambda p: p.epsilon, params, 1.5)
        with pytest.raises(ValueError):
            validate_parameters(params)
