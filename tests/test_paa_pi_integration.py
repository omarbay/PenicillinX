"""Integration tests for PAA PI through step_simulation."""
import jax
import numpy as np
import pytest

jax.config.update("jax_enable_x64", True)

from penicillin_gym.sim.api import (
    SimulationConfig,
    create_stepper,
    step_simulation,
)


class TestStepperPaaBuffers:
    def test_initial_buffers_match_initial_paa(self):
        cfg = SimulationConfig(seed=42, raman_enabled=True)
        stepper = create_stepper(cfg)
        # Both PAA buffers initialized to x0.PAA in all 4 slots.
        assert stepper.PAA_pred_hist == (
            float(stepper.x0.PAA),
        ) * 4
        assert stepper.PAA_true_hist == (
            float(stepper.state.PAA),
        ) * 4

    def test_raman_state_initialized(self):
        import jax.numpy as jnp
        cfg = SimulationConfig(seed=42, raman_enabled=True)
        stepper = create_stepper(cfg)
        # Raman state is allocated only when raman_enabled=True.
        assert stepper.raman_key is not None
        assert stepper.prev_raman_spec is not None
        assert stepper.prev_raman_spec.shape == (2200,)
        # Initial spectrum is zeros (no history before step 1).
        assert float(jnp.sum(jnp.abs(stepper.prev_raman_spec))) == 0.0

    def test_raman_state_disabled_when_off(self):
        cfg = SimulationConfig(seed=42, raman_enabled=False)
        stepper = create_stepper(cfg)
        assert stepper.raman_key is None
        assert stepper.prev_raman_spec is None
