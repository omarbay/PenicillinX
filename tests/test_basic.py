"""Basic tests for IndPenSim package."""

import os
import pytest
import jax.numpy as jnp
import jax.random as jr
import math


class TestTypes:
    """Test core type definitions."""
    
    def test_initial_conditions_defaults(self):
        from penicillin_gym.sim.core.types import InitialConditions
        
        x0 = InitialConditions()
        assert x0.S == 1.0
        assert x0.pH == 6.5
        assert x0.T == 297.0
    
    def test_simulation_state_from_initial(self):
        from penicillin_gym.sim.core.types import InitialConditions, SimulationState
        
        x0 = InitialConditions(pH=6.5)
        state = SimulationState.from_initial_conditions(x0)
        
        # pH 6.5 -> H+ = 10^-6.5
        assert jnp.isclose(state.pH_H, 10**(-6.5), rtol=1e-6)
        assert state.P == 0.0
    
    def test_simulation_state_to_from_array(self):
        from penicillin_gym.sim.core.types import InitialConditions, SimulationState
        
        x0 = InitialConditions()
        state = SimulationState.from_initial_conditions(x0)
        
        arr = state.to_array()
        assert arr.shape == (33,)
        
        state2 = SimulationState.from_array(arr)
        assert jnp.allclose(state2.S, state.S)
        assert jnp.allclose(state2.V, state.V)


class TestParameters:
    """Test parameter definitions."""
    
    def test_default_parameters(self):
        from penicillin_gym.sim.core.parameters import create_default_parameters
        
        params = create_default_parameters()
        assert params.mux_max == 0.41
        assert params.Y_sX == 1.85
        assert params.Henrys_c == 0.0251
    
    def test_parameter_array(self):
        from penicillin_gym.sim.core.parameters import create_default_parameters
        
        params = create_default_parameters()
        arr = params.to_array()
        
        assert len(arr) == 104
        assert arr[0] == params.mu_p
        assert arr[1] == params.mux_max


@pytest.mark.parametrize("uk1,ek,ek1,yk,yk1,yk2,u_min,u_max,Kp,Ti,Td,h,expected", [
    # (uk1,  ek,   ek1,  yk,   yk1,  yk2,  umin, umax, Kp,   Ti,   Td,  h,    expected)
    (50.0,  1.0,  0.5, 298., 298., 298.,   0, 100, 10.0,  0.0,  0.0, 0.2,  55.0),    # proportional
    (50.0,  1.0,  1.0, 298., 298., 298.,   0, 100,  1.0, 10.0,  0.0, 0.2, 50.02),    # integral
    (50.0,  0.0,  0.0, 301., 300., 300.,   0, 100,  1.0,  0.0,  1.0, 0.2,  45.0),    # derivative
    (95.0, 10.0,  0.0, 298., 298., 298.,   0, 100, 10.0,  0.0,  0.0, 0.2, 100.0),    # upper saturation
    ( 5.0,-10.0,  0.0, 298., 298., 298.,   0, 100, 10.0,  0.0,  0.0, 0.2,   0.0),    # lower saturation
    (50.0,  1.0,  1.0, 298., 298., 298.,   0, 100, 10.0,  0.0,  0.0, 0.2,  50.0),    # Ti=0 disables integral
    (50.0,  1.0,  0.0, 301., 300., 299.,   0, 100, 10.0,  0.0,  0.0, 0.2,  60.0),    # Td=0 disables derivative
], ids=["proportional", "integral", "derivative", "sat_upper", "sat_lower", "ti_zero", "td_zero"])
def test_pid_controller(uk1, ek, ek1, yk, yk1, yk2, u_min, u_max, Kp, Ti, Td, h,
                        expected, precision):
    """Parametrized PID controller tests (incremental formulation).

    The expected values are exact arithmetic, so the tolerance has to follow
    the precision in force: rel=1e-9 asserts float64 and is unreachable in
    float32, where eps is about 1.2e-7.
    """
    from penicillin_gym.sim.control.pid import pid_controller
    u = pid_controller(uk1, ek, ek1, yk, yk1, yk2, u_min, u_max, Kp, Ti, Td, h)
    # float32 needs 9.2e-9 here (measured); 1e-9 is below its epsilon.
    rel = 1e-9 if precision == "float64" else 1e-7
    assert float(u) == pytest.approx(expected, rel=rel)


class TestSBC:
    """Test Sequential Batch Control."""

    def test_fs_recipe(self):
        from penicillin_gym.sim.control.sbc import get_fs_setpoint

        assert get_fs_setpoint(10) == 8
        assert get_fs_setpoint(100) == 75
        assert get_fs_setpoint(500) == 90

    def test_fs_recipe_boundaries(self):
        """Test Fs recipe at exact transition points and one step before/after.

        Lookup semantics: return recipe[lowest_key >= k].
        Key=15 maps to 8.0; key=60 maps to 15.0.
        """
        from penicillin_gym.sim.control.sbc import get_fs_setpoint

        # Before first key: lowest key >= 0 is 15 -> 8
        assert get_fs_setpoint(0) == pytest.approx(8.0)
        # One step before transition: lowest key >= 14 is 15 -> 8
        assert get_fs_setpoint(14) == pytest.approx(8.0)
        # Exactly at transition key: lowest key >= 15 is 15 -> 8
        assert get_fs_setpoint(15) == pytest.approx(8.0)
        # One step after: lowest key >= 16 is 60 -> 15
        assert get_fs_setpoint(16) == pytest.approx(15.0)
        # Beyond last key: no key >= k, default to last value (1750 -> 80)
        assert get_fs_setpoint(2000) == pytest.approx(80.0)

    def test_fg_recipe(self):
        from penicillin_gym.sim.control.sbc import get_fg_setpoint

        assert get_fg_setpoint(30) == 30
        assert get_fg_setpoint(100) == 42

    def test_fg_recipe_boundaries(self):
        """Test Fg recipe boundary transitions."""
        from penicillin_gym.sim.control.sbc import get_fg_setpoint

        # Before first key (40 -> 30): lowest key >= 1 is 40 -> 30
        assert get_fg_setpoint(1) == pytest.approx(30.0)
        assert get_fg_setpoint(39) == pytest.approx(30.0)
        assert get_fg_setpoint(40) == pytest.approx(30.0)
        assert get_fg_setpoint(41) == pytest.approx(42.0)
        # Beyond last key (1750 -> 60)
        assert get_fg_setpoint(2000) == pytest.approx(60.0)


class TestDisturbances:
    """Test disturbance generation."""
    
    def test_zero_disturbances(self):
        from penicillin_gym.sim.disturbances.generator import create_zero_disturbances
        
        dist = create_zero_disturbances(T=100.0, h=0.2)
        assert len(dist.distMuP) == 501  # 100/0.2 + 1
        assert float(dist.distMuP[0]) == 0.0
    
    def test_random_disturbances(self):
        from penicillin_gym.sim.disturbances.generator import generate_disturbances_simple
        
        key = jr.PRNGKey(42)
        dist = generate_disturbances_simple(key, T=100.0, h=0.2)
        
        assert len(dist.distMuP) == 501
        # Should have non-zero values
        assert float(jnp.std(dist.distMuP)) > 0


class TestBatchData:
    """Test batch data structure."""
    
    def test_create_batch(self):
        from penicillin_gym.sim.core.types import BatchData
        
        batch = BatchData.create(h=0.2, T=100.0)
        
        assert len(batch.S.y) == 500  # 100/0.2
        assert batch.S.name == "Substrate concentration"
        assert batch.S.y_unit == "g/L"


class TestJAXConfiguration:
    """Numeric precision is a setting, not a fixed property.

    float32 is the default (faster, half the memory). float64 matches the
    MATLAB reference and is what every published MATLAB comparison used.
    See penicillin_gym.precision.
    """

    def test_package_default_is_float32(self):
        """float32 is the shipped default: half the memory, and the physics
        holds against MATLAB (see penicillin_gym.precision for what it costs).

        The running session may be in float64 because conftest honoured
        PENICILLINX_PRECISION, so assert the declared default, and that the
        session agrees with what conftest selected.
        """
        import penicillin_gym
        from penicillin_gym.precision import DEFAULT_PRECISION

        assert DEFAULT_PRECISION == "float32"
        assert penicillin_gym.get_precision() == os.environ.get(
            "PENICILLINX_PRECISION", DEFAULT_PRECISION
        )

    def test_state_and_params_follow_the_configured_precision(self):
        """Arrays must use whichever precision is in force, not a pinned one."""
        import jax
        import jax.numpy as jnp
        from penicillin_gym.precision import get_precision
        from penicillin_gym.sim.core.parameters import create_default_parameters
        from penicillin_gym.sim.core.types import InitialConditions, SimulationState

        expected = jnp.float64 if get_precision() == "float64" else jnp.float32

        x0 = InitialConditions()
        state = SimulationState(
            S=jnp.array(x0.S), DO2=jnp.array(x0.DO2), O2=jnp.array(x0.O2),
            P=jnp.array(x0.P), V=jnp.array(x0.V), Wt=jnp.array(x0.Wt),
            pH_H=jnp.array(10.0 ** (-x0.pH)), T=jnp.array(x0.T),
            Q=jnp.array(0.0), viscosity=jnp.array(4.0),
            culture_age=jnp.array(x0.Culture_age),
            a0=jnp.array(x0.a0), a1=jnp.array(x0.a1),
            a3=jnp.array(x0.a3), a4=jnp.array(x0.a4),
            n=jnp.zeros(10), nm=jnp.array(0.0), phi0=jnp.array(0.0),
            CO2outgas=jnp.array(x0.CO2outgas), CO2_d=jnp.array(0.0),
            PAA=jnp.array(x0.PAA), NH3=jnp.array(x0.NH3),
            mu_P_calc=jnp.array(x0.mup), mu_X_calc=jnp.array(x0.mux),
        )

        assert state.to_array().dtype == expected
        assert create_default_parameters().to_array().dtype == expected
        for field in (state.S, state.DO2, state.P, state.V, state.T):
            assert field.dtype == expected

    def test_set_precision_rejects_unknown_names(self):
        import pytest
        from penicillin_gym.precision import set_precision

        with pytest.raises(ValueError, match="Unknown precision"):
            set_precision("float16")

    def test_set_precision_accepts_aliases_for_the_current_setting(self):
        """An alias naming the precision already in force is a no-op, not an error."""
        from penicillin_gym.precision import get_precision, set_precision

        current = get_precision()
        alias = "f64" if current == "float64" else "f32"
        assert set_precision(alias) == current
        assert get_precision() == current

    def test_verify_jax_config_is_deprecated(self):
        import pytest
        import penicillin_gym.sim as sim

        with pytest.warns(DeprecationWarning):
            sim.verify_jax_config()


class TestSolverSelection:
    """Test solver selection and configuration.

    Feature: indpensim-verification-optimization
    Property 3: Solver Selection Correctness
    Validates: Requirements 6.1, 6.2, 6.3
    """

    def _assert_output_invariants(self, result):
        """Shared invariant checks applied to every solver result."""
        # No NaN in primary states
        assert not bool(jnp.isnan(result.S.y).any()), "NaN in S"
        assert not bool(jnp.isnan(result.P.y).any()), "NaN in P"
        assert not bool(jnp.isnan(result.V.y).any()), "NaN in V"
        assert not bool(jnp.isnan(result.DO2.y).any()), "NaN in DO2"
        assert not bool(jnp.isnan(result.T.y).any()), "NaN in T"
        # Physical plausibility
        assert float(result.S.y[-1]) >= 0.0, "Substrate went negative"
        assert float(result.P.y[-1]) >= 0.0, "Penicillin went negative"
        assert float(result.V.y[-1]) > 0.0, "Volume is non-positive"

    def test_solver_selection_dopri5(self):
        """Test dopri5 solver selection."""
        from penicillin_gym.sim.core.solver import solve_step
        from penicillin_gym.sim.core.types import InitialConditions, SimulationState, ControlInputs
        from penicillin_gym.sim.core.parameters import create_default_parameters

        x0 = InitialConditions()
        state = SimulationState.from_initial_conditions(x0)
        params = create_default_parameters()
        inputs = ControlInputs()

        result = solve_step(
            state=state,
            params=params,
            inputs=inputs,
            t_start=0.0,
            t_end=0.2,
            h_ode=0.01,
            solver_type="dopri5"
        )

        assert result is not None
        assert not bool(jnp.isnan(result.to_array()).any()), "NaN in dopri5 result"
        assert float(result.S) >= 0.0
        assert float(result.V) > 0.0

    def test_unknown_solver_name_raises(self):
        """An unsupported solver name must fail, not fall back to Dopri5.

        "rk4" used to hit a silent `else: Dopri5()` fallback, so this very
        test claimed to exercise RK4 while actually running Dopri5. The
        fixed-step RK4 path was unstable on this system and is gone.
        """
        import pytest
        from penicillin_gym.sim.simulation import indpensim
        from penicillin_gym.sim.core.types import InitialConditions, ControlFlags
        from penicillin_gym.sim.core.parameters import create_default_parameters

        x0 = InitialConditions()
        params = create_default_parameters()
        ctrl_flags = ControlFlags()

        with pytest.raises(ValueError, match="Unknown solver_type"):
            indpensim(
                x0=x0, h=0.2, T=1.0, params=params, ctrl_flags=ctrl_flags,
                solver="rk4",
            )

    def test_solver_selection_euler(self):
        """Test Euler solver selection via simulation API."""
        from penicillin_gym.sim.simulation import indpensim
        from penicillin_gym.sim.core.types import InitialConditions, ControlFlags
        from penicillin_gym.sim.core.parameters import create_default_parameters

        x0 = InitialConditions()
        params = create_default_parameters()
        ctrl_flags = ControlFlags()

        result = indpensim(
            x0=x0, h=0.2, T=1.0, params=params, ctrl_flags=ctrl_flags, solver="euler"
        )

        assert len(result.S.y) == 5
        self._assert_output_invariants(result)


class TestEndToEnd:
    """End-to-end integration tests for simulate_batch().

    These are the primary tests guaranteeing the public API works.
    Use a short batch (T=10h, 50 steps) to keep runtime fast.
    """

    def test_simulate_batch_completes(self):
        """simulate_batch() runs and returns a populated BatchResult."""
        from penicillin_gym.sim.api import simulate_batch

        result = simulate_batch(batch_length=10.0, seed=42)

        assert result is not None
        assert result.data is not None
        assert result.stats is not None

    def test_output_no_nan(self):
        """No output channel contains NaN after a short batch."""
        from penicillin_gym.sim.api import simulate_batch

        result = simulate_batch(batch_length=10.0, seed=42)

        for name in ["S", "P", "V", "DO2", "T", "pH", "X", "Fg", "Fs"]:
            ch = getattr(result.data, name)
            assert not bool(jnp.isnan(ch.y).any()), f"NaN in channel {name}"

    def test_output_physical_plausibility(self):
        """Key states stay in physically plausible ranges after a short batch."""
        from penicillin_gym.sim.api import simulate_batch

        result = simulate_batch(batch_length=10.0, seed=42)

        assert float(result.data.S.y[-1]) >= 0.0, "Substrate went negative"
        assert float(result.data.P.y[-1]) >= 0.0, "Penicillin went negative"
        assert float(result.data.V.y[-1]) > 0.0, "Volume is non-positive"
        assert float(result.data.DO2.y[-1]) >= 0.0, "DO2 went negative"
        assert float(result.data.T.y[-1]) > 273.0, "Temperature below 0°C"

    def test_batch_statistics_populated(self):
        """BatchStatistics fields are populated and non-negative."""
        from penicillin_gym.sim.api import simulate_batch

        result = simulate_batch(batch_length=10.0, seed=42)

        assert result.stats.batch_length > 0.0
        # Penicillin production is near-zero in first 10h but should not be NaN
        assert math.isfinite(result.stats.penicillin_yield_total)

    def test_output_time_vector_correct_length(self):
        """Output channel length matches expected number of steps."""
        from penicillin_gym.sim.api import simulate_batch

        result = simulate_batch(batch_length=10.0, sampling_time=0.2, seed=42)
        expected_steps = int(10.0 / 0.2)

        assert len(result.data.S.y) == expected_steps
        assert len(result.data.P.y) == expected_steps

    def test_reproducibility_with_seed(self):
        """Same seed produces identical results."""
        from penicillin_gym.sim.api import simulate_batch

        r1 = simulate_batch(batch_length=10.0, seed=99)
        r2 = simulate_batch(batch_length=10.0, seed=99)

        assert bool(jnp.allclose(r1.data.S.y, r2.data.S.y))
        assert bool(jnp.allclose(r1.data.P.y, r2.data.P.y))


class TestFaults:
    """Test fault injection logic.

    Tests apply_faults() directly to verify each fault type modifies
    the correct variable at the correct time steps with the correct value.
    """

    # Nominal inputs used as baselines
    _Fg = 50.0
    _pressure = 1.0
    _Fs = 80.0
    _Fb = 5.0
    _Fc = 100.0

    def _call(self, k, fault_type):
        from penicillin_gym.sim.control.faults import apply_faults
        return apply_faults(k, fault_type, self._Fg, self._pressure,
                            self._Fs, self._Fb, self._Fc)

    def test_fault_0_no_change(self):
        """Fault 0: all variables unchanged, fault_occurred=False."""
        r = self._call(110, 0)
        assert r.fg == self._Fg
        assert r.pressure == self._pressure
        assert r.fs == self._Fs
        assert not r.any_active

    def test_fault_1_aeration_inside_window(self):
        """Fault 1: Fg set to 20 within k=100-120."""
        r = self._call(110, 1)
        assert r.fg == pytest.approx(20.0)
        assert r.any_active

    def test_fault_1_aeration_outside_window(self):
        """Fault 1: Fg unchanged outside fault windows."""
        r = self._call(50, 1)
        assert r.fg == self._Fg
        assert not r.any_active

    def test_fault_2_pressure_inside_window(self):
        """Fault 2: pressure set to 2 within k=500-520."""
        r = self._call(510, 2)
        assert r.pressure == pytest.approx(2.0)
        assert r.any_active

    def test_fault_2_pressure_outside_window(self):
        """Fault 2: pressure unchanged outside fault windows."""
        r = self._call(400, 2)
        assert r.pressure == self._pressure
        assert not r.any_active

    def test_fault_3_substrate_first_window(self):
        """Fault 3: Fs set to 2 within k=100-150."""
        r = self._call(120, 3)
        assert r.fs == pytest.approx(2.0)
        assert r.any_active

    def test_fault_3_substrate_outside_window(self):
        """Fault 3: Fs unchanged before fault windows."""
        r = self._call(50, 3)
        assert r.fs == self._Fs
        assert not r.any_active

    def test_fault_4_base_inside_window(self):
        """Fault 4: Fb set to 5 within k=400-420."""
        r = self._call(410, 4)
        assert r.fb == pytest.approx(5.0)
        assert r.any_active

    def test_fault_5_coolant_inside_window(self):
        """Fault 5: Fc set to 2 within k=350-450."""
        r = self._call(400, 5)
        assert r.fc == pytest.approx(2.0)
        assert r.any_active

    def test_fault_6_all_faults_combined(self):
        """Fault 6: all actuator faults apply simultaneously in their windows."""
        from penicillin_gym.sim.control.faults import apply_faults
        # Use k=500 which is in both aeration (500-550) and pressure (500-520) windows
        r = apply_faults(500, 6, self._Fg, self._pressure, self._Fs, self._Fb, self._Fc)
        assert r.fg == pytest.approx(20.0)
        assert r.pressure == pytest.approx(2.0)
        assert r.any_active

    def test_fault_7_temperature_sensor_ramp(self):
        """Fault 7: T sensor error is 0 before k=200, ramps to 0.4 at k=800."""
        from penicillin_gym.sim.control.faults import get_temperature_sensor_error

        assert get_temperature_sensor_error(0) == pytest.approx(0.0)
        assert get_temperature_sensor_error(200) == pytest.approx(0.0)
        expected_mid = 0.4 * (500 - 200) / (800 - 200)
        assert get_temperature_sensor_error(500) == pytest.approx(expected_mid)
        assert get_temperature_sensor_error(800) == pytest.approx(0.4)
        assert get_temperature_sensor_error(1000) == pytest.approx(0.4)  # stays constant

    def test_fault_8_ph_sensor_ramp(self):
        """Fault 8: pH sensor error is 0 before k=200, ramps to 0.1 at k=800."""
        from penicillin_gym.sim.control.faults import get_ph_sensor_error

        assert get_ph_sensor_error(0) == pytest.approx(0.0)
        assert get_ph_sensor_error(200) == pytest.approx(0.0)
        expected_mid = 0.1 * (500 - 200) / (800 - 200)
        assert get_ph_sensor_error(500) == pytest.approx(expected_mid)
        assert get_ph_sensor_error(800) == pytest.approx(0.1)
        assert get_ph_sensor_error(1000) == pytest.approx(0.1)  # stays constant

    def test_fault_7_apply_faults_returns_error(self):
        """Fault 7: apply_faults returns a non-zero T_error in the ramp window."""
        r = self._call(500, 7)
        assert r.t_error > 0.0
        assert r.ph_error == pytest.approx(0.0)
        assert r.any_active

    def test_fault_8_apply_faults_returns_error(self):
        """Fault 8: apply_faults returns a non-zero pH_error in the ramp window."""
        r = self._call(500, 8)
        assert r.ph_error > 0.0
        assert r.t_error == pytest.approx(0.0)
        assert r.any_active


@pytest.mark.parametrize("inhib_mode", [0, 1, 2])
def test_simulate_batch_inhib_modes(inhib_mode):
    """simulate_batch runs without NaN for all inhibition modes."""
    from penicillin_gym.sim.api import simulate_batch

    result = simulate_batch(batch_length=5.0, seed=42, inhib_mode=inhib_mode)
    assert not bool(jnp.isnan(result.data.S.y).any())
    assert float(result.data.V.y[-1]) > 0.0
    assert float(result.data.S.y[-1]) >= 0.0


class TestExportMethods:
    """Tests for BatchResult.to_dataframe() and .to_dict()."""

    def test_to_dataframe_columns(self):
        import pandas as pd
        from penicillin_gym.sim.api import simulate_batch

        result = simulate_batch(batch_length=1.0, seed=42)
        df = result.to_dataframe()

        assert isinstance(df, pd.DataFrame)
        assert "time" in df.columns
        for col in ["S", "P", "X", "V", "DO2", "pH", "T"]:
            assert col in df.columns
        assert len(df) == int(1.0 / 0.2)
        assert jnp.allclose(jnp.array(df["S"].values), result.data.S.y)

    def test_to_dict_structure(self):
        from penicillin_gym.sim.api import simulate_batch

        result = simulate_batch(batch_length=1.0, seed=42)
        d = result.to_dict()

        assert "config" in d and "stats" in d and "data" in d
        assert "S" in d["data"] and "P" in d["data"]
        assert "batch_length" in d["stats"]


class TestMultipleBatches:
    """Tests for simulate_multiple_batches()."""

    def test_batches_are_diverse(self):
        from penicillin_gym.sim.api import simulate_multiple_batches

        results = simulate_multiple_batches(3, base_seed=42, batch_length=1.0)
        assert len(results) == 3
        assert not bool(jnp.allclose(results[0].data.S.y, results[1].data.S.y))
        assert not bool(jnp.allclose(results[1].data.S.y, results[2].data.S.y))

    def test_reproducibility(self):
        from penicillin_gym.sim.api import simulate_multiple_batches

        r1 = simulate_multiple_batches(3, base_seed=7, batch_length=1.0)
        r2 = simulate_multiple_batches(3, base_seed=7, batch_length=1.0)
        assert bool(jnp.allclose(r1[0].data.S.y, r2[0].data.S.y))

    def test_batch_numbers(self):
        from penicillin_gym.sim.api import simulate_multiple_batches

        results = simulate_multiple_batches(3, base_seed=42, batch_length=1.0)
        for i, r in enumerate(results):
            assert r.config.batch_number == i + 1

    def test_vmap_matches_sequential(self):
        """Verify vmapped multi-batch matches individual single-batch runs."""
        from penicillin_gym.sim.api import simulate_multiple_batches
        from penicillin_gym.sim.simulation import indpensim
        from penicillin_gym.sim.core.types import ControlFlags
        from penicillin_gym.sim.core.parameters import (
            create_randomized_initial_conditions,
            create_parameters_with_variation,
        )
        from penicillin_gym.sim.disturbances.generator import generate_disturbances_simple
        import jax.random as jr

        B = 3
        base_seed = 99
        bl = 5.0  # short batch for speed
        h = 0.2

        # vmap path (uses dopri5 by default)
        vmap_results = simulate_multiple_batches(B, base_seed=base_seed, batch_length=bl)

        # sequential single-batch runs with identical seed sequence and solver
        ctrl_flags = ControlFlags()
        for i in range(B):
            key = jr.PRNGKey(base_seed + i)
            key, subkey = jr.split(key)
            x0 = create_randomized_initial_conditions(subkey)
            key, subkey = jr.split(key)
            params, _, _, _ = create_parameters_with_variation(subkey, x0.mux, x0.mup)
            key, subkey = jr.split(key)
            dist = generate_disturbances_simple(subkey, bl, h)

            seq_data = indpensim(x0=x0, h=h, T=bl, params=params,
                                 ctrl_flags=ctrl_flags, disturbances=dist,
                                 solver="dopri5")

            assert jnp.allclose(vmap_results[i].data.S.y, seq_data.S.y, atol=1e-5), \
                f"Batch {i}: S mismatch"
            assert jnp.allclose(vmap_results[i].data.P.y, seq_data.P.y, atol=1e-5), \
                f"Batch {i}: P mismatch"
            assert jnp.allclose(vmap_results[i].data.T.y, seq_data.T.y, atol=1e-5), \
                f"Batch {i}: T mismatch"
            assert jnp.allclose(vmap_results[i].data.X.y, seq_data.X.y, atol=1e-5), \
                f"Batch {i}: X mismatch"


class TestOfflineMeasurements:
    """Tests for offline measurement channels."""

    def test_offline_channels_exist(self):
        from penicillin_gym.sim.api import simulate_batch

        result = simulate_batch(batch_length=50.0, seed=42)
        assert hasattr(result.data, "P_offline")
        assert hasattr(result.data, "X_offline")
        assert hasattr(result.data, "PAA_offline")
        assert hasattr(result.data, "NH3_offline")
        assert hasattr(result.data, "Viscosity_offline")

    def test_offline_channels_nan_at_non_measurement_steps(self):
        """Steps that are not measurement triggers should store NaN."""
        from penicillin_gym.sim.api import simulate_batch

        result = simulate_batch(batch_length=50.0, seed=42)
        p_offline = result.data.P_offline.y
        # At least some values should be NaN (non-measurement steps)
        assert bool(jnp.isnan(p_offline).any())

    def test_offline_channels_populated_at_measurement_steps(self):
        """Measurement steps should store the delayed online value."""
        from penicillin_gym.sim.api import simulate_batch

        Off_line_m = 12
        Off_line_delay = 4
        h = 0.2

        result = simulate_batch(batch_length=50.0, seed=42)
        p_offline = result.data.P_offline.y
        p_online  = result.data.P.y
        t_vals    = result.data.P_offline.t

        # Find measurement indices and verify delayed match
        for idx in range(Off_line_delay, len(p_offline)):
            t = float(t_vals[idx])
            if abs(t % Off_line_m) < h / 2.0:
                assert not bool(jnp.isnan(p_offline[idx])), f"Expected non-NaN at t={t}"
                assert bool(jnp.isclose(
                    p_offline[idx], p_online[idx - Off_line_delay], rtol=1e-6
                )), f"Offline value mismatch at t={t}"


class TestCustomInputs:
    """Tests for custom initial conditions and parameters."""

    def test_custom_initial_conditions_used(self, precision):
        from penicillin_gym.sim.api import simulate_batch
        from penicillin_gym.sim.core.types import InitialConditions

        custom_x0 = InitialConditions(S=5.0)
        result = simulate_batch(
            batch_length=1.0, seed=42, custom_initial_conditions=custom_x0
        )
        s0 = float(result.data.S.y[0])

        # What this test is named for: the override was used, not the default.
        # The default initial S is ~1.0, so this is the assertion that would
        # actually catch custom_initial_conditions being ignored, and it holds
        # at any precision.
        assert abs(s0 - 5.0) < abs(s0 - 1.0), (
            f"S[0]={s0} is closer to the default (~1.0) than to the "
            f"requested 5.0, so the override was not applied"
        )

        # Separately, S should not drift far in one 0.2 h step. float32 takes
        # a different adaptive step sequence and lands 1.04% away (measured)
        # against float64's <1%, so the bound follows the precision rather
        # than being widened for both.
        rel = 0.01 if precision == "float64" else 0.02
        assert s0 == pytest.approx(5.0, rel=rel)

    def test_custom_parameters_used(self):
        from penicillin_gym.sim.api import simulate_batch
        from penicillin_gym.sim.core.parameters import create_default_parameters

        custom_params = create_default_parameters()
        result = simulate_batch(
            batch_length=1.0, seed=42, custom_parameters=custom_params
        )
        assert result is not None
        assert result.parameters is custom_params


class TestParameterVariation:
    """Tests for create_parameters_with_variation()."""

    def test_different_keys_give_different_params(self):
        from penicillin_gym.sim.core.parameters import create_parameters_with_variation

        key1 = jr.PRNGKey(0)
        key2 = jr.PRNGKey(1)
        p1, *_ = create_parameters_with_variation(key1, 0.41, 0.041)
        p2, *_ = create_parameters_with_variation(key2, 0.41, 0.041)
        assert not bool(jnp.allclose(p1.to_array(), p2.to_array()))

    def test_variation_array_length(self):
        from penicillin_gym.sim.core.parameters import create_parameters_with_variation

        p, *_ = create_parameters_with_variation(jr.PRNGKey(42), 0.41, 0.041)
        assert len(p.to_array()) == 104

    def test_variation_within_bounds(self):
        from penicillin_gym.sim.core.parameters import (
            create_parameters_with_variation,
            create_default_parameters,
        )

        defaults = create_default_parameters()
        p, *_ = create_parameters_with_variation(jr.PRNGKey(99), 0.41, 0.041)
        assert abs(p.mux_max - defaults.mux_max) / defaults.mux_max < 0.5
        assert abs(p.mu_p - defaults.mu_p) / defaults.mu_p < 0.5


class TestParameterValidation:
    """Validation checks for physical parameter bounds."""

    def test_model_parameters_validate_accepts_defaults(self):
        from penicillin_gym.sim.core.parameters import ModelParameters, validate_parameters

        params = ModelParameters()
        validate_parameters(params)

    def test_model_parameters_validate_rejects_negative_growth_rate(self):
        from penicillin_gym.sim.core.parameters import ModelParameters, validate_parameters

        params = ModelParameters(mu_p=-0.01)
        with pytest.raises(ValueError, match="mu_p"):
            validate_parameters(params)


class TestPhysicsInvariants:
    """Physics invariant checks and round-trip serialization."""

    def test_simulation_state_round_trip(self):
        from penicillin_gym.sim.core.types import InitialConditions, SimulationState

        x0 = InitialConditions()
        state = SimulationState.from_initial_conditions(x0)
        arr = state.to_array()
        state2 = SimulationState.from_array(arr)
        assert bool(jnp.allclose(state.to_array(), state2.to_array()))

    def test_state_fields_round_trip_by_name(self):
        """T3: every named field survives from_array(to_array(state)) unchanged."""
        from penicillin_gym.sim.core.types import InitialConditions, SimulationState, _STATE_FIELDS

        state = SimulationState.from_initial_conditions(InitialConditions())
        arr = state.to_array()
        restored = SimulationState.from_array(arr)

        idx = 0
        for entry in _STATE_FIELDS:
            if isinstance(entry, tuple):
                name, size = entry
                assert bool(jnp.allclose(arr[idx : idx + size], getattr(state, name))), \
                    f"Array mismatch for field '{name}' at indices [{idx}:{idx+size}]"
                assert bool(jnp.allclose(getattr(restored, name), getattr(state, name))), \
                    f"Round-trip mismatch for array field '{name}'"
                idx += size
            else:
                assert float(arr[idx]) == pytest.approx(float(getattr(state, entry))), \
                    f"Array mismatch for field '{entry}' at index {idx}"
                assert float(getattr(restored, entry)) == pytest.approx(float(getattr(state, entry))), \
                    f"Round-trip mismatch for field '{entry}'"
                idx += 1

    def test_states_in_physical_range(self):
        from penicillin_gym.sim.api import simulate_batch

        result = simulate_batch(batch_length=50.0, seed=42)
        pH_vals = result.data.pH.y
        assert bool((pH_vals >= 4.0).all() and (pH_vals <= 9.0).all()), \
            "pH out of [4, 9]"
        assert bool((result.data.T.y >= 290.0).all() and (result.data.T.y <= 312.0).all()), \
            "T out of [290, 312] K"
        assert bool((result.data.V.y > 0.0).all()), "Volume went non-positive"
        assert bool((result.data.X.y >= 0.0).all()), "Biomass went negative"


class TestPHChannel:
    """T1: pH channel contains actual pH values (not H+ concentration) after C8 fix."""

    def test_ph_in_valid_range(self):
        from penicillin_gym.sim.api import simulate_batch

        result = simulate_batch(batch_length=10.0, seed=42)
        ph_vals = result.data.pH.y
        assert float(ph_vals.min()) > 0, "pH values must be positive"
        assert float(ph_vals.max()) < 14, "pH values must be below 14"

    def test_ph_not_h_plus(self):
        """pH values should be in [2, 12], not H+ concentration (~1e-6 to 1e-8)."""
        from penicillin_gym.sim.api import simulate_batch

        result = simulate_batch(batch_length=10.0, seed=42)
        ph_vals = result.data.pH.y
        assert float(ph_vals.mean()) > 2.0, \
            "Mean pH suspiciously low — may be storing H+ instead of pH"
        assert float(ph_vals.mean()) < 12.0


class TestComputeOurCer:
    """T6: compute_our_cer edge cases including denominator guard."""

    def test_normal_values(self):
        from penicillin_gym.sim.simulation import compute_our_cer

        OUR, CER = compute_our_cer(100.0, 0.20, 1.0)
        assert float(OUR) > 0
        assert float(CER) > 0

    def test_denominator_guard_high_o2(self):
        """P2: denominator guard prevents negative OUR when O2 near 1."""
        from penicillin_gym.sim.simulation import compute_our_cer
        import jax.numpy as jnp

        OUR, CER = compute_our_cer(100.0, 0.98, 1.0)
        # Without guard, denominator becomes ~0.01 - 0.98 = −0.97 → huge negative OUR
        assert not bool(jnp.isnan(OUR)), "OUR should not be NaN at high O2"

    def test_denominator_guard_high_co2(self):
        """P2: denominator guard prevents divide-by-zero when CO2outgas near 100."""
        from penicillin_gym.sim.simulation import compute_our_cer
        import jax.numpy as jnp

        OUR, CER = compute_our_cer(100.0, 0.18, 80.0)
        assert not bool(jnp.isnan(OUR)), "OUR should not be NaN at high CO2"
        assert not bool(jnp.isnan(CER)), "CER should not be NaN at high CO2"

    def test_zero_flow_returns_zero(self):
        from penicillin_gym.sim.simulation import compute_our_cer

        OUR, CER = compute_our_cer(0.0, 0.20, 1.0)
        assert float(OUR) == 0.0
        assert float(CER) == 0.0


class TestParameterValidationExtended:
    """T7: Extended parameter validation bounds from C10."""

    def test_yield_coefficient_negative_raises(self):
        from penicillin_gym.sim.core.parameters import ModelParameters, validate_parameters

        params = ModelParameters(Y_sX=-1.0)
        with pytest.raises(ValueError, match="Y_sX"):
            validate_parameters(params)

    def test_yield_o2_negative_raises(self):
        from penicillin_gym.sim.core.parameters import ModelParameters, validate_parameters

        params = ModelParameters(Y_O2_X=-1.0)
        with pytest.raises(ValueError, match="Y_O2_X"):
            validate_parameters(params)

    def test_epsilon_out_of_range_raises(self):
        from penicillin_gym.sim.core.parameters import ModelParameters, validate_parameters

        params = ModelParameters(epsilon=1.5)
        with pytest.raises(ValueError, match="epsilon"):
            validate_parameters(params)

    def test_epsilon_zero_raises(self):
        from penicillin_gym.sim.core.parameters import ModelParameters, validate_parameters

        params = ModelParameters(epsilon=0.0)
        with pytest.raises(ValueError, match="epsilon"):
            validate_parameters(params)

    def test_alpha_kla_negative_raises(self):
        from penicillin_gym.sim.core.parameters import ModelParameters, validate_parameters

        params = ModelParameters(alpha_kla=-5.0)
        with pytest.raises(ValueError, match="alpha_kla"):
            validate_parameters(params)

    def test_morphological_rate_zero_raises(self):
        from penicillin_gym.sim.core.parameters import ModelParameters, validate_parameters

        params = ModelParameters(mu_diff=0.0)
        with pytest.raises(ValueError, match="mu_diff"):
            validate_parameters(params)

    def test_maintenance_negative_raises(self):
        from penicillin_gym.sim.core.parameters import ModelParameters, validate_parameters

        params = ModelParameters(m_s=-0.1)
        with pytest.raises(ValueError, match="m_s"):
            validate_parameters(params)

    def test_default_parameters_pass_extended_validation(self):
        from penicillin_gym.sim.core.parameters import create_default_parameters, validate_parameters

        params = create_default_parameters()
        validate_parameters(params)  # Must not raise


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
