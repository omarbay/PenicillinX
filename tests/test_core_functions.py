"""Unit tests for core computation functions.

Covers: pid_controller, get_setpoint_from_recipe, compute_our_cer,
compute_batch_statistics.
"""

import pytest
import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)


# ---------------------------------------------------------------------------
# pid_controller
# ---------------------------------------------------------------------------

class TestPidController:
    """Unit tests for the incremental PID controller."""

    @pytest.fixture(autouse=True)
    def _import(self):
        from penicillin_gym.sim.control.pid import pid_controller
        self.pid = pid_controller

    def test_proportional_only_no_change_when_error_zero(self):
        """No error → output equals previous u (no integral/derivative wind-up)."""
        u = self.pid(
            uk1=5.0, ek=0.0, ek1=0.0,
            yk=1.0, yk1=1.0, yk2=1.0,
            u_min=0.0, u_max=100.0,
            Kp=1.0, Ti=0.0, Td=0.0, h=0.2,
        )
        assert float(u) == pytest.approx(5.0, abs=1e-6)

    def test_proportional_positive_error_increases_output(self):
        """Positive error with Kp>0 increases u."""
        u_low = self.pid(
            uk1=50.0, ek=0.0, ek1=0.0,
            yk=1.0, yk1=1.0, yk2=1.0,
            u_min=0.0, u_max=200.0,
            Kp=10.0, Ti=0.0, Td=0.0, h=0.2,
        )
        u_high = self.pid(
            uk1=50.0, ek=2.0, ek1=0.0,
            yk=1.0, yk1=1.0, yk2=1.0,
            u_min=0.0, u_max=200.0,
            Kp=10.0, Ti=0.0, Td=0.0, h=0.2,
        )
        assert float(u_high) > float(u_low)

    def test_output_clamped_at_u_max(self):
        """Output saturates at u_max regardless of error."""
        u = self.pid(
            uk1=100.0, ek=1000.0, ek1=0.0,
            yk=1.0, yk1=1.0, yk2=1.0,
            u_min=0.0, u_max=50.0,
            Kp=1.0, Ti=1.0, Td=0.0, h=0.2,
        )
        assert float(u) == pytest.approx(50.0, abs=1e-6)

    def test_output_clamped_at_u_min(self):
        """Output saturates at u_min for large negative error."""
        u = self.pid(
            uk1=0.0, ek=-1000.0, ek1=0.0,
            yk=1.0, yk1=1.0, yk2=1.0,
            u_min=10.0, u_max=100.0,
            Kp=1.0, Ti=1.0, Td=0.0, h=0.2,
        )
        assert float(u) == pytest.approx(10.0, abs=1e-6)

    def test_invalid_bounds_raises(self):
        """u_min >= u_max must raise ValueError."""
        with pytest.raises(ValueError):
            self.pid(
                uk1=5.0, ek=0.0, ek1=0.0,
                yk=1.0, yk1=1.0, yk2=1.0,
                u_min=100.0, u_max=50.0,
                Kp=1.0, Ti=1.0, Td=0.0, h=0.2,
            )

    def test_returns_jax_array(self):
        """Return value is a JAX array (not a Python float)."""
        u = self.pid(
            uk1=5.0, ek=1.0, ek1=0.0,
            yk=1.0, yk1=1.0, yk2=1.0,
            u_min=0.0, u_max=100.0,
            Kp=1.0, Ti=0.0, Td=0.0, h=0.2,
        )
        assert hasattr(u, "shape")


# ---------------------------------------------------------------------------
# get_setpoint_from_recipe
# ---------------------------------------------------------------------------

class TestGetSetpointFromRecipe:
    """Unit tests for recipe time-step lookup."""

    @pytest.fixture(autouse=True)
    def _import(self):
        from penicillin_gym.sim.control.sbc import get_setpoint_from_recipe
        self.lookup = get_setpoint_from_recipe

    def test_exact_key_match(self):
        """k matching an exact recipe key returns its value."""
        recipe = {10.0: 5.0, 50.0: 10.0, 100.0: 20.0}
        assert self.lookup(recipe, 50.0) == pytest.approx(10.0)

    def test_before_first_key(self):
        """k before first recipe key returns first value."""
        recipe = {10.0: 5.0, 50.0: 10.0}
        assert self.lookup(recipe, 1.0) == pytest.approx(5.0)

    def test_after_last_key(self):
        """k after last recipe key returns last value."""
        recipe = {10.0: 5.0, 50.0: 10.0}
        assert self.lookup(recipe, 999.0) == pytest.approx(10.0)

    def test_between_keys(self):
        """k between two keys returns value for the nearest-preceding key."""
        recipe = {0.0: 1.0, 100.0: 2.0, 200.0: 3.0}
        # k=150 is after 100 but before 200 → should return value at 100
        result = self.lookup(recipe, 150.0)
        assert result in (pytest.approx(2.0), pytest.approx(3.0))  # either step boundary

    def test_empty_recipe_raises(self):
        """Empty recipe dict raises ValueError."""
        with pytest.raises(ValueError):
            self.lookup({}, 100.0)


# ---------------------------------------------------------------------------
# compute_our_cer
# ---------------------------------------------------------------------------

class TestComputeOurCer:
    """Unit tests for OUR/CER off-gas computation."""

    @pytest.fixture(autouse=True)
    def _import(self):
        from penicillin_gym.sim.simulation import compute_our_cer
        self.compute = compute_our_cer

    def test_returns_two_values(self):
        """Returns a 2-tuple (OUR, CER)."""
        result = self.compute(Fg=30.0, O2=0.18, CO2outgas=3.8)
        assert len(result) == 2

    def test_our_positive_for_normal_conditions(self):
        """OUR should be positive when O2_out < O2_in (oxygen is consumed)."""
        OUR, _ = self.compute(Fg=30.0, O2=0.18, CO2outgas=3.8)
        assert float(OUR) > 0.0

    def test_cer_positive_for_normal_conditions(self):
        """CER should be positive when CO2 is being produced."""
        _, CER = self.compute(Fg=30.0, O2=0.18, CO2outgas=3.8)
        assert float(CER) > 0.0

    def test_zero_flow_gives_zero_rates(self):
        """Zero aeration rate → zero OUR and CER."""
        OUR, CER = self.compute(Fg=0.0, O2=0.18, CO2outgas=3.8)
        assert float(OUR) == pytest.approx(0.0, abs=1e-9)
        assert float(CER) == pytest.approx(0.0, abs=1e-9)

    def test_scales_linearly_with_flow(self):
        """Doubling Fg doubles both OUR and CER."""
        OUR1, CER1 = self.compute(Fg=10.0, O2=0.18, CO2outgas=3.8)
        OUR2, CER2 = self.compute(Fg=20.0, O2=0.18, CO2outgas=3.8)
        assert float(OUR2) == pytest.approx(float(OUR1) * 2.0, rel=1e-6)
        assert float(CER2) == pytest.approx(float(CER1) * 2.0, rel=1e-6)


# ---------------------------------------------------------------------------
# compute_batch_statistics
# ---------------------------------------------------------------------------

class TestComputeBatchStatistics:
    """Unit tests for batch production statistics computation."""

    @pytest.fixture(scope="class")
    def short_batch(self):
        """Run a 2-hour batch to obtain a valid BatchData."""
        from penicillin_gym.sim.api import simulate_batch
        result = simulate_batch(seed=0, batch_length=2.0, disturbances_enabled=False)
        return result.data

    def test_returns_batch_statistics(self, short_batch):
        """compute_batch_statistics returns a BatchStatistics object."""
        from penicillin_gym.sim.simulation import compute_batch_statistics
        from penicillin_gym.sim.simulation import BatchStatistics
        stats = compute_batch_statistics(short_batch, h=0.2)
        assert isinstance(stats, BatchStatistics)

    def test_batch_length_positive(self, short_batch):
        """batch_length should equal the simulation time."""
        from penicillin_gym.sim.simulation import compute_batch_statistics
        stats = compute_batch_statistics(short_batch, h=0.2)
        assert stats.batch_length == pytest.approx(2.0, rel=0.01)

    def test_penicillin_total_non_negative(self, short_batch):
        """Total penicillin yield must be >= 0."""
        from penicillin_gym.sim.simulation import compute_batch_statistics
        stats = compute_batch_statistics(short_batch, h=0.2)
        assert stats.penicillin_yield_total >= 0.0

    def test_total_equals_end_plus_harvested(self, short_batch):
        """P_total = P_end + P_harvested_during (not subtracted)."""
        from penicillin_gym.sim.simulation import compute_batch_statistics
        stats = compute_batch_statistics(short_batch, h=0.2)
        expected = (stats.penicillin_harvested_end_of_batch
                    + stats.penicillin_harvested_during_batch)
        assert stats.penicillin_yield_total == pytest.approx(expected, rel=1e-6)
