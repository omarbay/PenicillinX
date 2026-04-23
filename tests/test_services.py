"""Tests for orchestrator.services — reusable business logic."""

import numpy as np
import pandas as pd
import pytest

from penicillin_gym.env.schemas import Observation
from penicillin_gym.env.analysis import (
    classify_phase,
    PhaseResult,
    cumulative_harvested_kg,
    in_reactor_kg,
    total_yield_kg,
    hours_to_steps,
    steps_to_hours,
    resolve_step_count,
    STEP_HOURS,
)
from penicillin_gym.env.economics import compute_costs, CostBreakdown, COST_RATES
from penicillin_gym.env.harvest import drain_reactor, DrainResult, HEEL_VOLUME
from penicillin_gym.mcp.formatting import step_result


# ---- Time conversion tests ----

class TestTimeConversion:
    def test_hours_to_steps_basic(self):
        assert hours_to_steps(10.0) == 50
        assert hours_to_steps(1.0) == 5
        assert hours_to_steps(0.2) == 1

    def test_hours_to_steps_minimum(self):
        assert hours_to_steps(0.01) == 1  # rounds to 0, clamped to 1
        assert hours_to_steps(0.0) == 1

    def test_steps_to_hours(self):
        assert steps_to_hours(50) == 10.0
        assert steps_to_hours(1) == 0.2

    def test_roundtrip(self):
        for h in [1.0, 5.0, 10.0, 50.0, 230.0]:
            assert abs(steps_to_hours(hours_to_steps(h)) - h) < 0.2

    def test_resolve_step_count_hours_priority(self):
        assert resolve_step_count(n_steps=10, hours=5.0) == 25  # hours wins

    def test_resolve_step_count_n_steps(self):
        assert resolve_step_count(n_steps=10) == 10

    def test_resolve_step_count_default(self):
        assert resolve_step_count() == 1


# ---- Yield metric tests ----

class TestYieldMetrics:
    def _make_obs(self, penicillin=2.0, volume=80000.0) -> Observation:
        """Create a minimal Observation for testing."""
        return Observation(
            time_hours=100.0,
            step=500,
            done=False,
            substrate=1.0,
            dissolved_oxygen=5.0,
            penicillin=penicillin,
            biomass=15.0,
            volume=volume,
            temperature=298.0,
            ph=6.5,
            viscosity=10.0,
            co2_offgas=1.5,
            o2_offgas=0.5,
            paa=2.0,
            nh3=0.1,
            mu_x=0.01,
            mu_p=0.005,
            a0=0.0, a1=0.0, a3=0.0, a4=0.0,
        )

    def test_in_reactor_kg(self):
        obs = self._make_obs(penicillin=2.0, volume=80000.0)
        assert in_reactor_kg(obs) == pytest.approx(160.0)  # 2.0 * 80000 / 1000

    def test_cumulative_harvested_kg_empty(self):
        df = pd.DataFrame({"time_hours": [0, 1], "Fs": [10, 20]})
        assert cumulative_harvested_kg(df) == 0.0  # no Fremoved column

    def test_cumulative_harvested_kg_no_harvest(self):
        df = pd.DataFrame({
            "Fremoved": [0.0, 0.0, 0.0],
            "penicillin": [1.0, 1.5, 2.0],
        })
        assert cumulative_harvested_kg(df) == 0.0

    def test_cumulative_harvested_kg_with_harvest(self):
        # Constant removal at 1000 L/h, constant penicillin at 2 g/L
        # 3 steps * 1000 L/h * 0.2 h * 2 g/L = 1200 g = 1.2 kg
        df = pd.DataFrame({
            "Fremoved": [-1000.0, -1000.0, -1000.0],
            "penicillin": [2.0, 2.0, 2.0],
        })
        assert cumulative_harvested_kg(df) == pytest.approx(1.2)

    def test_total_yield_kg(self):
        obs = self._make_obs(penicillin=2.0, volume=80000.0)
        df = pd.DataFrame({
            "Fremoved": [-1000.0, -1000.0],
            "penicillin": [2.0, 2.0],
        })
        # in_reactor = 160 kg, harvested = 0.8 kg
        assert total_yield_kg(df, obs) == pytest.approx(160.8)

    @pytest.mark.parametrize("harvest_rate", [0.0, 2500.0, 5000.0])
    def test_cumulative_harvested_boundary_rates(self, harvest_rate):
        # One step at each boundary rate, constant penicillin of 1 g/L.
        # harvested_kg = abs(Fremoved) * 0.2h * 1g/L / 1000
        df = pd.DataFrame({
            "Fremoved": [-harvest_rate],
            "penicillin": [1.0],
        })
        expected = harvest_rate * 0.2 / 1000.0
        assert cumulative_harvested_kg(df) == pytest.approx(expected)


# ---- Phase classification tests ----

class TestPhaseClassification:
    def _make_obs(self, t=100.0, mu_x=0.01, mu_p=0.005) -> Observation:
        return Observation(
            time_hours=t, step=int(t / 0.2), done=False,
            substrate=1.0, dissolved_oxygen=5.0, penicillin=1.0,
            biomass=15.0, volume=80000.0, temperature=298.0, ph=6.5,
            viscosity=10.0, co2_offgas=1.5, o2_offgas=0.5,
            paa=2.0, nh3=0.1, mu_x=mu_x, mu_p=mu_p,
            a0=0.0, a1=0.0, a3=0.0, a4=0.0,
        )

    def test_early_batch_is_lag(self):
        obs = self._make_obs(t=2.0, mu_x=0.0001)
        df = pd.DataFrame({
            "mu_x": [0.0001, 0.0001, 0.0002],
            "mu_p": [0.0, 0.0, 0.0],
            "biomass": [0.1, 0.1, 0.1],
            "penicillin": [0.0, 0.0, 0.0],
        })
        result = classify_phase(df, obs)
        assert result.phase == "lag"
        assert isinstance(result, PhaseResult)

    def test_growth_phase(self):
        obs = self._make_obs(t=30.0, mu_x=0.05, mu_p=0.001)
        df = pd.DataFrame({
            "mu_x": np.linspace(0.02, 0.05, 25),
            "mu_p": np.linspace(0.0, 0.001, 25),
            "biomass": np.linspace(2.0, 8.0, 25),  # clearly growing
            "penicillin": np.linspace(0.0, 0.05, 25),
        })
        result = classify_phase(df, obs)
        assert result.phase == "growth"

    def test_production_phase(self):
        # Production: penicillin accumulating, biomass NOT growing (< 2% increase),
        # mu_x very low but mu_p > 0.0001, mu_p trend not negative
        obs = self._make_obs(t=120.0, mu_x=0.002, mu_p=0.008)
        df = pd.DataFrame({
            "mu_x": np.full(25, 0.002),
            "mu_p": np.linspace(0.007, 0.008, 25),  # positive trend
            "biomass": np.full(25, 15.0),             # flat — not growing
            "penicillin": np.linspace(1.0, 1.5, 25),  # accumulating
        })
        result = classify_phase(df, obs)
        assert result.phase == "production"

    def test_too_few_points_is_lag(self):
        obs = self._make_obs(t=0.4, mu_x=0.0)
        df = pd.DataFrame({"mu_x": [0.0], "biomass": [0.1]})
        result = classify_phase(df, obs)
        assert result.phase == "lag"

    def test_result_has_indicators(self):
        obs = self._make_obs(t=50.0, mu_x=0.02, mu_p=0.003)
        df = pd.DataFrame({
            "mu_x": np.full(10, 0.02),
            "mu_p": np.full(10, 0.003),
            "biomass": np.linspace(5.0, 8.0, 10),
            "penicillin": np.linspace(0.1, 0.5, 10),
        })
        result = classify_phase(df, obs)
        assert "mu_x" in result.indicators
        assert "mu_p" in result.indicators
        assert isinstance(result.to_dict(), dict)

    @pytest.mark.parametrize(
        "time_hours,mu_x,biomass_start,biomass_end,expected_phase",
        [
            (4.9, 0.002, 1.0, 1.2, "lag"),
            (5.1, 0.002, 1.0, 1.2, "growth"),
            (30.0, 0.0003, 10.0, 10.0, "decline"),
        ],
    )
    def test_phase_edge_boundaries(
        self,
        time_hours,
        mu_x,
        biomass_start,
        biomass_end,
        expected_phase,
    ):
        obs = self._make_obs(t=time_hours, mu_x=mu_x, mu_p=0.0002)
        df = pd.DataFrame({
            "mu_x": np.linspace(max(mu_x - 0.0002, 0.0), mu_x, 25),
            "mu_p": np.full(25, 0.0002),
            "biomass": np.linspace(biomass_start, biomass_end, 25),
            "penicillin": np.linspace(0.0, 0.02, 25),
        })
        result = classify_phase(df, obs)
        assert result.phase == expected_phase


# ---- Economics tests ----

class TestEconomics:
    def test_compute_costs_basic(self):
        df = pd.DataFrame({
            "Fs": [100.0] * 10,    # 100 L/h for 10 steps
            "Foil": [10.0] * 10,
            "Fpaa": [5.0] * 10,
            "Fw": [50.0] * 10,
            "Fc": [20.0] * 10,
            "Fh": [10.0] * 10,
        })
        obs = Observation(
            time_hours=2.0, step=10, done=False,
            substrate=1.0, dissolved_oxygen=5.0, penicillin=1.5,
            biomass=10.0, volume=80000.0, temperature=298.0, ph=6.5,
            viscosity=10.0, co2_offgas=1.5, o2_offgas=0.5,
            paa=2.0, nh3=0.1, mu_x=0.01, mu_p=0.005,
            a0=0.0, a1=0.0, a3=0.0, a4=0.0,
        )
        result = compute_costs(df, obs, harvested_kg=5.0)
        assert isinstance(result, CostBreakdown)
        assert result.total_cost > 0
        assert result.profit != 0
        # in_reactor = 1.5 * 80000 / 1000 = 120 kg
        # total_pen = 120 + 5 = 125 kg
        # revenue = 125 * 50 = 6250
        assert result.revenue["total_penicillin_kg"] == pytest.approx(125.0, abs=0.5)

    def test_compute_costs_custom_rates(self):
        df = pd.DataFrame({"Fs": [100.0] * 5})
        obs = Observation(
            time_hours=1.0, step=5, done=False,
            substrate=1.0, dissolved_oxygen=5.0, penicillin=0.0,
            biomass=1.0, volume=80000.0, temperature=298.0, ph=6.5,
            viscosity=10.0, co2_offgas=0.5, o2_offgas=0.5,
            paa=2.0, nh3=0.1, mu_x=0.01, mu_p=0.0,
            a0=0.0, a1=0.0, a3=0.0, a4=0.0,
        )
        # Double substrate cost
        result = compute_costs(df, obs, 0.0, rates={"substrate_per_L": 0.60})
        # Substrate: 100 * 5 * 0.2 = 100 L total, at $0.60/L = $60
        assert result.costs["substrate"] == pytest.approx(60.0)

    def test_to_dict(self):
        df = pd.DataFrame({"Fs": [10.0] * 3})
        obs = Observation(
            time_hours=0.6, step=3, done=False,
            substrate=1.0, dissolved_oxygen=5.0, penicillin=0.5,
            biomass=1.0, volume=80000.0, temperature=298.0, ph=6.5,
            viscosity=10.0, co2_offgas=0.5, o2_offgas=0.5,
            paa=2.0, nh3=0.1, mu_x=0.01, mu_p=0.001,
            a0=0.0, a1=0.0, a3=0.0, a4=0.0,
        )
        result = compute_costs(df, obs, 0.0)
        d = result.to_dict()
        assert "costs" in d
        assert "revenue" in d
        assert "profit" in d


# ---- Formatting tests ----

class TestFormatting:
    def _make_obs(self, t=10.0, pen=1.0) -> Observation:
        return Observation(
            time_hours=t, step=int(t / 0.2), done=False,
            substrate=1.0, dissolved_oxygen=5.0, penicillin=pen,
            biomass=10.0, volume=80000.0, temperature=298.0, ph=6.5,
            viscosity=10.0, co2_offgas=1.0, o2_offgas=0.5,
            paa=2.0, nh3=0.1, mu_x=0.01, mu_p=0.005,
            a0=0.0, a1=0.0, a3=0.0, a4=0.0,
        )

    def test_step_result_no_delta(self):
        from penicillin_gym.env.schemas import RewardInfo
        obs = self._make_obs()
        reward = RewardInfo(total=1.0, components={"yield": 1.0})
        result = step_result(obs, reward, done=False, info={"step": 50})
        assert "observation" in result
        assert "reward" in result
        assert result["done"] is False
        assert "delta" not in result

    def test_step_result_with_delta(self):
        from penicillin_gym.env.schemas import RewardInfo
        obs1 = self._make_obs(t=10.0, pen=1.0)
        obs2 = self._make_obs(t=12.0, pen=1.5)
        reward = RewardInfo(total=0.5, components={})
        result = step_result(obs2, reward, done=False, info={}, prev_obs=obs1)
        assert "delta" in result
        assert result["delta"]["hours"] == pytest.approx(2.0)
        assert result["delta"]["penicillin"] == pytest.approx(0.5)


# ---- Drain service integration test ----

class TestDrainService:
    def test_drain_reactor(self):
        from penicillin_gym.env.gym import FermentationEnv
        from penicillin_gym.env.schemas import Action

        env = FermentationEnv(seed=42)
        env.reset()
        # Advance to get some volume
        env.step(Action(n_steps=50))

        result = drain_reactor(env)
        assert isinstance(result, DrainResult)
        assert result.final_volume_L <= HEEL_VOLUME * 1.5  # roughly at heel
        assert result.steps_taken > 0
