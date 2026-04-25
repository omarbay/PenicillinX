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


class TestStepperRamanWiring:
    """Stepper produces filtered PAA predictions matching scan-path semantics."""

    def test_first_step_no_prediction_yet(self):
        # i = 0 < 11, so paa_raw = 0, and (since prev hist is x0.PAA seeded)
        # the filtered output is well-defined but the predicted slot 0 is 0.0 raw.
        cfg = SimulationConfig(seed=3, raman_enabled=True, batch_length=5.0)
        s = create_stepper(cfg)
        s = step_simulation(s)
        # Step 1: scan i=0 < 11 → paa_raw = 0 → MA gate i>=21 false → slot 0 = 0.
        assert s.PAA_pred_hist[0] == pytest.approx(0.0, abs=1e-9)

    def test_prev_raman_spec_advances(self):
        cfg = SimulationConfig(seed=3, raman_enabled=True, batch_length=5.0)
        s0 = create_stepper(cfg)
        s1 = step_simulation(s0)
        # After one step, prev_raman_spec is the spectrum produced THIS step
        # (which becomes the j=k-1 input next step). Sanity: shape and not all zero
        # once i >= 10. For step 1 it is still gated to zeros.
        assert s1.prev_raman_spec.shape == (2200,)

    def test_pred_history_rolls(self):
        cfg = SimulationConfig(seed=3, raman_enabled=True, batch_length=5.0)
        s = create_stepper(cfg)
        s = step_simulation(s)
        slot0_t1 = s.PAA_pred_hist[0]
        s = step_simulation(s)
        # slot 1 at t=2 should equal slot 0 at t=1 (rolled).
        assert s.PAA_pred_hist[1] == pytest.approx(slot0_t1, abs=1e-9)

    def test_raman_disabled_short_circuits(self):
        cfg = SimulationConfig(seed=3, raman_enabled=False, batch_length=5.0)
        s = create_stepper(cfg)
        s = step_simulation(s)
        # raman_key remains None; prev_raman_spec remains None.
        assert s.raman_key is None
        assert s.prev_raman_spec is None
        # PAA_pred_hist still rolls but with the degenerate PAA_true value.
        assert s.PAA_pred_hist[0] == pytest.approx(float(s.state.PAA), abs=1e-9)
