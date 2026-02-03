"""Basic tests for IndPenSim package."""

import pytest
import jax.numpy as jnp
import jax.random as jr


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
        # P = Kp * (ek - ek1) = 10 * 0.5 = 5
        assert u == pytest.approx(55.0)
    
    def test_saturation(self):
        from indpensim.control.pid import pid_controller
        
        u = pid_controller(
            uk1=95.0, ek=10.0, ek1=0.0,
            yk=298.0, yk1=298.0, yk2=298.0,
            u_min=0, u_max=100,
            Kp=10.0, Ti=0.0, Td=0.0, h=0.2
        )
        assert u == 100.0  # Saturated


class TestSBC:
    """Test Sequential Batch Control."""
    
    def test_fs_recipe(self):
        from indpensim.control.sbc import get_fs_setpoint
        
        assert get_fs_setpoint(10) == 8
        assert get_fs_setpoint(100) == 75
        assert get_fs_setpoint(500) == 90
    
    def test_fg_recipe(self):
        from indpensim.control.sbc import get_fg_setpoint
        
        assert get_fg_setpoint(30) == 30
        assert get_fg_setpoint(100) == 42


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
    
    def test_solver_selection_dopri5(self):
        """Test dopri5 solver selection."""
        from indpensim.core.solver import solve_step
        from indpensim.core.types import InitialConditions, SimulationState, ControlInputs
        from indpensim.core.parameters import create_default_parameters
        import diffrax
        
        # This test verifies that solver_type parameter works
        # We can't easily inspect the solver type after JIT, but we can verify it runs
        x0 = InitialConditions()
        state = SimulationState.from_initial_conditions(x0)
        params = create_default_parameters()
        inputs = ControlInputs()
        
        # Should not raise an error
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
    
    def test_solver_selection_rk4(self):
        """Test RK4 solver selection via simulation API."""
        from indpensim.simulation import indpensim
        from indpensim.core.types import InitialConditions, ControlFlags
        from indpensim.core.parameters import create_default_parameters
        
        x0 = InitialConditions()
        params = create_default_parameters()
        ctrl_flags = ControlFlags()
        
        # Run short simulation with RK4
        result = indpensim(
            x0=x0,
            h=0.2,
            T=1.0,  # Just 1 hour
            params=params,
            ctrl_flags=ctrl_flags,
            solver="rk4"
        )
        
        assert result is not None
        assert len(result.S.y) == 5  # 1.0/0.2 = 5 samples
    
    def test_solver_selection_euler(self):
        """Test Euler solver selection via simulation API."""
        from indpensim.simulation import indpensim
        from indpensim.core.types import InitialConditions, ControlFlags
        from indpensim.core.parameters import create_default_parameters
        
        x0 = InitialConditions()
        params = create_default_parameters()
        ctrl_flags = ControlFlags()
        
        # Run short simulation with Euler
        result = indpensim(
            x0=x0,
            h=0.2,
            T=1.0,  # Just 1 hour
            params=params,
            ctrl_flags=ctrl_flags,
            solver="euler"
        )
        
        assert result is not None
        assert len(result.S.y) == 5


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
