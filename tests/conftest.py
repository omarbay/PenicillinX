"""Test configuration for IndPenSim tests."""

import pytest


@pytest.fixture(scope="session")
def default_params():
    """Default ModelParameters instance, shared across the test session."""
    from penicillin_gym.sim.core.parameters import ModelParameters
    return ModelParameters()


@pytest.fixture(scope="session")
def default_x0():
    """Default InitialConditions instance, shared across the test session."""
    from penicillin_gym.sim.core.types import InitialConditions
    return InitialConditions()


@pytest.fixture(scope="session")
def default_ctrl_flags():
    """Default ControlFlags instance, shared across the test session."""
    from penicillin_gym.sim.core.types import ControlFlags
    return ControlFlags()
