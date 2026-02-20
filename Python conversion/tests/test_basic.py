"""Basic tests for IndPenSim package."""

import pytest
import jax.numpy as jnp
import jax.random as jr
import math


class TestTypes:
    """Test core type definitions."""
    
    def test_initial_conditions_defaults(self):
        from indpensim.core.types import InitialConditions
        
        x0 = InitialConditions()
        assert x0.S == 1.0
        assert x0.pH == 6.5
        assert x0.T == 297.0
    
    def test_simulation_state_from_initial(self):
        from indpensim.core.types import InitialConditions, SimulationState
        
        x0 = InitialConditions(pH=6.5)
        state = SimulationState.from_initial_conditions(x0)
        
        # pH 6.5 -> H+ = 10^-6.5
        assert jnp.isclose(state.pH_H, 10**(-6.5), rtol=1e-6)
        assert state.P == 0.0
    
    def test_simulation_state_to_from_array(self):
        from indpensim.core.types import InitialConditions, SimulationState
        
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
        from indpensim.core.parameters import create_default_parameters
        
        params = create_default_parameters()
        assert params.mux_max == 0.41
        assert params.Y_sX == 1.85
        assert params.Henrys_c == 0.0251
    
    def test_parameter_array(self):
        from indpensim.core.parameters import create_default_parameters
        
        params = create_default_parameters()
        arr = params.to_array()
        
        assert len(arr) == 105
        assert arr[0] == params.mu_p
        assert arr[1] == params.mux_max


class TestPIDController:
    """Test PID controller."""

    def test_proportional_response(self):
        from indpensim.control.pid import pid_controller

        u = pid_controller(
            uk1=50.0, ek=1.0, ek1=0.5,
            yk=298.0, yk1=298.0, yk2=298.0,
            u_min=0, u_max=100,
            Kp=10.0, Ti=0.0, Td=0.0, h=0.2
        )
        # P = Kp * (ek - ek1) = 10 * (1.0 - 0.5) = 5; I=0 (Ti=0); D=0 (Td=0)
        # u = 50.0 + 5.0 = 55.0
        assert u == pytest.approx(55.0)

    def test_integral_response(self):
        from indpensim.control.pid import pid_controller

        # Steady error, no change in error or PV -> only integral term fires
        # I = ek * h / Ti = 1.0 * 0.2 / 10.0 = 0.02
        # u = 50.0 + Kp * (0 + 0.02 + 0) = 50.0 + 1.0 * 0.02 = 50.02
        u = pid_controller(
            uk1=50.0, ek=1.0, ek1=1.0,
            yk=298.0, yk1=298.0, yk2=298.0,
            u_min=0, u_max=100,
            Kp=1.0, Ti=10.0, Td=0.0, h=0.2
        )
        expected = 50.0 + 1.0 * (1.0 * 0.2 / 10.0)
        assert u == pytest.approx(expected, rel=1e-9)

    def test_derivative_response(self):
        from indpensim.control.pid import pid_controller

        # No error change, no integral, but PV has a non-linear step
        # Second difference: yk - 2*yk1 + yk2 = 301 - 2*300 + 300 = 1
        # D = -Td/h * 1 = -1.0/0.2 * 1 = -5.0
        # u = 50.0 + Kp * D = 50.0 + 1.0 * (-5.0) = 45.0
        u = pid_controller(
            uk1=50.0, ek=0.0, ek1=0.0,
            yk=301.0, yk1=300.0, yk2=300.0,
            u_min=0, u_max=100,
            Kp=1.0, Ti=0.0, Td=1.0, h=0.2
        )
        second_diff = 301.0 - 2 * 300.0 + 300.0
        D = -(1.0 / 0.2) * second_diff
        expected = 50.0 + 1.0 * D
        assert u == pytest.approx(expected, rel=1e-9)

    def test_saturation_upper(self):
        from indpensim.control.pid import pid_controller

        u = pid_controller(
            uk1=95.0, ek=10.0, ek1=0.0,
            yk=298.0, yk1=298.0, yk2=298.0,
            u_min=0, u_max=100,
            Kp=10.0, Ti=0.0, Td=0.0, h=0.2
        )
        assert u == 100.0  # Saturated at upper bound

    def test_saturation_lower(self):
        from indpensim.control.pid import pid_controller

        # uk1=5, Kp=10, ek=-10 -> P = Kp*(ek - ek1) = 10*(-10) = -100 -> u = 5 - 100 = -95 -> clamped to 0
        u = pid_controller(
            uk1=5.0, ek=-10.0, ek1=0.0,
            yk=298.0, yk1=298.0, yk2=298.0,
            u_min=0, u_max=100,
            Kp=10.0, Ti=0.0, Td=0.0, h=0.2
        )
        assert u == 0.0  # Saturated at lower bound

    def test_disabled_integral_when_ti_zero(self):
        from indpensim.control.pid import pid_controller

        # Ti=0 should disable integral (avoid division by zero)
        # Only proportional fires: P = ek - ek1 = 1 - 1 = 0 -> u unchanged
        u = pid_controller(
            uk1=50.0, ek=1.0, ek1=1.0,
            yk=298.0, yk1=298.0, yk2=298.0,
            u_min=0, u_max=100,
            Kp=10.0, Ti=0.0, Td=0.0, h=0.2
        )
        assert u == pytest.approx(50.0)  # No proportional or integral change

    def test_disabled_derivative_when_td_zero(self):
        from indpensim.control.pid import pid_controller

        # Td=0 should disable derivative even with non-constant PV
        # Only proportional: P = 1 - 0 = 1 -> u = 50 + 10*1 = 60
        u = pid_controller(
            uk1=50.0, ek=1.0, ek1=0.0,
            yk=301.0, yk1=300.0, yk2=299.0,
            u_min=0, u_max=100,
            Kp=10.0, Ti=0.0, Td=0.0, h=0.2
        )
        assert u == pytest.approx(60.0)


class TestSBC:
    """Test Sequential Batch Control."""

    def test_fs_recipe(self):
        from indpensim.control.sbc import get_fs_setpoint

        assert get_fs_setpoint(10) == 8
        assert get_fs_setpoint(100) == 75
        assert get_fs_setpoint(500) == 90

    def test_fs_recipe_boundaries(self):
        """Test Fs recipe at exact transition points and one step before/after.

        Lookup semantics: return recipe[lowest_key >= k].
        Key=15 maps to 8.0; key=60 maps to 15.0.
        """
        from indpensim.control.sbc import get_fs_setpoint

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
        from indpensim.control.sbc import get_fg_setpoint

        assert get_fg_setpoint(30) == 30
        assert get_fg_setpoint(100) == 42

    def test_fg_recipe_boundaries(self):
        """Test Fg recipe boundary transitions."""
        from indpensim.control.sbc import get_fg_setpoint

        # Before first key (40 -> 30): lowest key >= 1 is 40 -> 30
        assert get_fg_setpoint(1) == pytest.approx(30.0)
        assert get_fg_setpoint(39) == pytest.approx(30.0)
        assert get_fg_setpoint(40) == pytest.approx(30.0)
        assert get_fg_setpoint(41) == pytest.approx(42.0)  # jumps to key=100's value
        # Beyond last key (1750 -> 60)
        assert get_fg_setpoint(2000) == pytest.approx(60.0)


class TestDisturbances:
    """Test disturbance generation."""
    
    def test_zero_disturbances(self):
        from indpensim.disturbances.generator import create_zero_disturbances
        
        dist = create_zero_disturbances(T=100.0, h=0.2)
        assert len(dist.distMuP) == 501  # 100/0.2 + 1
        assert float(dist.distMuP[0]) == 0.0
    
    def test_random_disturbances(self):
        from indpensim.disturbances.generator import generate_disturbances_simple
        
        key = jr.PRNGKey(42)
        dist = generate_disturbances_simple(key, T=100.0, h=0.2)
        
        assert len(dist.distMuP) == 501
        # Should have non-zero values
        assert float(jnp.std(dist.distMuP)) > 0


class TestBatchData:
    """Test batch data structure."""
    
    def test_create_batch(self):
        from indpensim.core.types import BatchData
        
        batch = BatchData.create(h=0.2, T=100.0)
        
        assert len(batch.S.y) == 500  # 100/0.2
        assert batch.S.name == "Substrate concentration"
        assert batch.S.y_unit == "g/L"


class TestJAXConfiguration:
    """Test JAX configuration for IndPenSim."""
    
    def test_x64_enabled(self):
        """Verify x64 precision is enabled."""
        import indpensim
        assert indpensim.verify_jax_config() is True
    
    def test_array_precision_consistency(self):
        """Property 1: All JAX arrays should have float64 dtype.
        
        Feature: indpensim-verification-optimization
        Property 1: Array Precision Consistency
        Validates: Requirements 4.2
        """
        from indpensim.core.types import InitialConditions, SimulationState
        from indpensim.core.parameters import create_default_parameters
        import jax.numpy as jnp
        
        # Test initial conditions
        x0 = InitialConditions()
        
        # Create state manually to avoid triggering simulation
        state = SimulationState(
            S=jnp.array(x0.S),
            DO2=jnp.array(x0.DO2),
            O2=jnp.array(x0.O2),
            P=jnp.array(x0.P),
            V=jnp.array(x0.V),
            Wt=jnp.array(x0.Wt),
            pH_H=jnp.array(10.0 ** (-x0.pH)),
            T=jnp.array(x0.T),
            Q=jnp.array(0.0),
            viscosity=jnp.array(4.0),
            culture_age=jnp.array(x0.Culture_age),
            a0=jnp.array(x0.a0),
            a1=jnp.array(x0.a1),
            a3=jnp.array(x0.a3),
            a4=jnp.array(x0.a4),
            n0=jnp.array(0.0),
            n1=jnp.array(0.0),
            n2=jnp.array(0.0),
            n3=jnp.array(0.0),
            n4=jnp.array(0.0),
            n5=jnp.array(0.0),
            n6=jnp.array(0.0),
            n7=jnp.array(0.0),
            n8=jnp.array(0.0),
            n9=jnp.array(0.0),
            nm=jnp.array(0.0),
            phi0=jnp.array(0.0),
            CO2outgas=jnp.array(x0.CO2outgas),
            CO2_d=jnp.array(0.0),
            PAA=jnp.array(x0.PAA),
            NH3=jnp.array(x0.NH3),
            mu_P_calc=jnp.array(x0.mup),
            mu_X_calc=jnp.array(x0.mux),
        )
        
        # Verify all state arrays are float64
        state_array = state.to_array()
        assert state_array.dtype == jnp.float64, f"State array dtype is {state_array.dtype}, expected float64"
        
        # Test parameters
        params = create_default_parameters()
        param_array = params.to_array()
        assert param_array.dtype == jnp.float64, f"Parameter array dtype is {param_array.dtype}, expected float64"
        
        # Test individual state fields
        assert state.S.dtype == jnp.float64
        assert state.DO2.dtype == jnp.float64
        assert state.P.dtype == jnp.float64
        assert state.V.dtype == jnp.float64
        assert state.T.dtype == jnp.float64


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
        from indpensim.core.solver import solve_step
        from indpensim.core.types import InitialConditions, SimulationState, ControlInputs
        from indpensim.core.parameters import create_default_parameters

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

    def test_solver_selection_rk4(self):
        """Test RK4 solver selection via simulation API."""
        from indpensim.simulation import indpensim
        from indpensim.core.types import InitialConditions, ControlFlags
        from indpensim.core.parameters import create_default_parameters

        x0 = InitialConditions()
        params = create_default_parameters()
        ctrl_flags = ControlFlags()

        result = indpensim(
            x0=x0, h=0.2, T=1.0, params=params, ctrl_flags=ctrl_flags, solver="rk4"
        )

        assert len(result.S.y) == 5  # 1.0/0.2 = 5 samples
        self._assert_output_invariants(result)

    def test_solver_selection_euler(self):
        """Test Euler solver selection via simulation API."""
        from indpensim.simulation import indpensim
        from indpensim.core.types import InitialConditions, ControlFlags
        from indpensim.core.parameters import create_default_parameters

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
        from indpensim.api import simulate_batch

        result = simulate_batch(batch_length=10.0, seed=42)

        assert result is not None
        assert result.data is not None
        assert result.stats is not None

    def test_output_no_nan(self):
        """No output channel contains NaN after a short batch."""
        from indpensim.api import simulate_batch

        result = simulate_batch(batch_length=10.0, seed=42)

        for name in ["S", "P", "V", "DO2", "T", "pH", "X", "Fg", "Fs"]:
            ch = getattr(result.data, name)
            assert not bool(jnp.isnan(ch.y).any()), f"NaN in channel {name}"

    def test_output_physical_plausibility(self):
        """Key states stay in physically plausible ranges after a short batch."""
        from indpensim.api import simulate_batch

        result = simulate_batch(batch_length=10.0, seed=42)

        assert float(result.data.S.y[-1]) >= 0.0, "Substrate went negative"
        assert float(result.data.P.y[-1]) >= 0.0, "Penicillin went negative"
        assert float(result.data.V.y[-1]) > 0.0, "Volume is non-positive"
        assert float(result.data.DO2.y[-1]) >= 0.0, "DO2 went negative"
        assert float(result.data.T.y[-1]) > 273.0, "Temperature below 0°C"

    def test_batch_statistics_populated(self):
        """BatchStatistics fields are populated and non-negative."""
        from indpensim.api import simulate_batch

        result = simulate_batch(batch_length=10.0, seed=42)

        assert result.stats.batch_length > 0.0
        # Penicillin production is near-zero in first 10h but should not be NaN
        assert math.isfinite(result.stats.penicillin_yield_total)

    def test_output_time_vector_correct_length(self):
        """Output channel length matches expected number of steps."""
        from indpensim.api import simulate_batch

        result = simulate_batch(batch_length=10.0, sampling_time=0.2, seed=42)
        expected_steps = int(10.0 / 0.2)

        assert len(result.data.S.y) == expected_steps
        assert len(result.data.P.y) == expected_steps

    def test_reproducibility_with_seed(self):
        """Same seed produces identical results."""
        from indpensim.api import simulate_batch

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
        from indpensim.control.faults import apply_faults
        return apply_faults(k, fault_type, self._Fg, self._pressure,
                            self._Fs, self._Fb, self._Fc)

    def test_fault_0_no_change(self):
        """Fault 0: all variables unchanged, fault_occurred=False."""
        Fg, pressure, Fs, Fb, Fc, T_err, pH_err, fault = self._call(110, 0)
        assert Fg == self._Fg
        assert pressure == self._pressure
        assert Fs == self._Fs
        assert not fault

    def test_fault_1_aeration_inside_window(self):
        """Fault 1: Fg set to 20 within k=100-120."""
        Fg, _, _, _, _, _, _, fault = self._call(110, 1)
        assert Fg == pytest.approx(20.0)
        assert fault

    def test_fault_1_aeration_outside_window(self):
        """Fault 1: Fg unchanged outside fault windows."""
        Fg, _, _, _, _, _, _, fault = self._call(50, 1)
        assert Fg == self._Fg
        assert not fault

    def test_fault_2_pressure_inside_window(self):
        """Fault 2: pressure set to 2 within k=500-520."""
        _, pressure, _, _, _, _, _, fault = self._call(510, 2)
        assert pressure == pytest.approx(2.0)
        assert fault

    def test_fault_2_pressure_outside_window(self):
        """Fault 2: pressure unchanged outside fault windows."""
        _, pressure, _, _, _, _, _, fault = self._call(400, 2)
        assert pressure == self._pressure
        assert not fault

    def test_fault_3_substrate_first_window(self):
        """Fault 3: Fs set to 2 within k=100-150."""
        _, _, Fs, _, _, _, _, fault = self._call(120, 3)
        assert Fs == pytest.approx(2.0)
        assert fault

    def test_fault_3_substrate_outside_window(self):
        """Fault 3: Fs unchanged before fault windows."""
        _, _, Fs, _, _, _, _, fault = self._call(50, 3)
        assert Fs == self._Fs
        assert not fault

    def test_fault_4_base_inside_window(self):
        """Fault 4: Fb set to 5 within k=400-420."""
        _, _, _, Fb, _, _, _, fault = self._call(410, 4)
        assert Fb == pytest.approx(5.0)
        assert fault

    def test_fault_5_coolant_inside_window(self):
        """Fault 5: Fc set to 2 within k=350-450."""
        _, _, _, _, Fc, _, _, fault = self._call(400, 5)
        assert Fc == pytest.approx(2.0)
        assert fault

    def test_fault_6_all_faults_combined(self):
        """Fault 6: all actuator faults apply simultaneously in their windows."""
        from indpensim.control.faults import apply_faults
        # Use k=500 which is in both aeration (500-550) and pressure (500-520) windows
        Fg, pressure, _, _, _, _, _, fault = apply_faults(
            500, 6, self._Fg, self._pressure, self._Fs, self._Fb, self._Fc
        )
        assert Fg == pytest.approx(20.0)
        assert pressure == pytest.approx(2.0)
        assert fault

    def test_fault_7_temperature_sensor_ramp(self):
        """Fault 7: T sensor error is 0 before k=200, ramps to 0.4 at k=800."""
        from indpensim.control.faults import get_temperature_sensor_error

        assert get_temperature_sensor_error(0) == pytest.approx(0.0)
        assert get_temperature_sensor_error(200) == pytest.approx(0.0)
        expected_mid = 0.4 * (500 - 200) / (800 - 200)
        assert get_temperature_sensor_error(500) == pytest.approx(expected_mid)
        assert get_temperature_sensor_error(800) == pytest.approx(0.4)
        assert get_temperature_sensor_error(1000) == pytest.approx(0.4)  # stays constant

    def test_fault_8_ph_sensor_ramp(self):
        """Fault 8: pH sensor error is 0 before k=200, ramps to 0.1 at k=800."""
        from indpensim.control.faults import get_ph_sensor_error

        assert get_ph_sensor_error(0) == pytest.approx(0.0)
        assert get_ph_sensor_error(200) == pytest.approx(0.0)
        expected_mid = 0.1 * (500 - 200) / (800 - 200)
        assert get_ph_sensor_error(500) == pytest.approx(expected_mid)
        assert get_ph_sensor_error(800) == pytest.approx(0.1)
        assert get_ph_sensor_error(1000) == pytest.approx(0.1)  # stays constant

    def test_fault_7_apply_faults_returns_error(self):
        """Fault 7: apply_faults returns a non-zero T_error in the ramp window."""
        _, _, _, _, _, T_err, pH_err, fault = self._call(500, 7)
        assert T_err > 0.0
        assert pH_err == pytest.approx(0.0)
        assert fault

    def test_fault_8_apply_faults_returns_error(self):
        """Fault 8: apply_faults returns a non-zero pH_error in the ramp window."""
        _, _, _, _, _, T_err, pH_err, fault = self._call(500, 8)
        assert pH_err > 0.0
        assert T_err == pytest.approx(0.0)
        assert fault


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
