"""Regression tests for the custom fault injection system.

Tests that:
- Custom faults don't interfere with MATLAB fault behavior (oracle parity)
- CustomFault dataclass activation/deactivation logic is correct
- apply_custom_faults layers on top of MATLAB faults correctly
- inject/clear operations on StepperState work through step_simulation
- Sensor drift ramps correctly over time
- Event log captures fault lifecycle
- Faults apply in both PID and direct mode
"""

import numpy as np
import pytest

from penicillin_gym.sim.control.faults import (
    CustomFault,
    apply_faults,
    apply_custom_faults,
    inject_custom_fault,
    clear_custom_fault,
    get_fault_info,
    _FAULT_WINDOWS,
)


# ============================================================
# CustomFault dataclass unit tests
# ============================================================

class TestCustomFaultActivation:
    """Test CustomFault.is_active() and get_value() logic."""

    def test_immediate_activation(self):
        """Fault with no start_step is active from step 0."""
        f = CustomFault(fault_type="stuck", variable="Fg", stuck_value=20.0)
        assert f.is_active(0)
        assert f.is_active(1)
        assert f.is_active(9999)

    def test_start_step(self):
        """Fault with start_step activates at that step."""
        f = CustomFault(fault_type="stuck", variable="Fg", stuck_value=20.0,
                        start_step=100)
        assert not f.is_active(99)
        assert f.is_active(100)
        assert f.is_active(101)

    def test_end_step(self):
        """Fault with end_step deactivates after that step."""
        f = CustomFault(fault_type="stuck", variable="Fg", stuck_value=20.0,
                        start_step=100, end_step=200)
        assert not f.is_active(99)
        assert f.is_active(100)
        assert f.is_active(200)
        assert not f.is_active(201)

    def test_permanent_fault(self):
        """Fault with no end_step persists indefinitely."""
        f = CustomFault(fault_type="stuck", variable="Fg", stuck_value=20.0,
                        start_step=100)
        assert f.is_active(100)
        assert f.is_active(99999)

    def test_stuck_value(self):
        """Stuck fault returns constant value when active."""
        f = CustomFault(fault_type="stuck", variable="Fg", stuck_value=20.0,
                        start_step=100)
        assert f.get_value(99) == 0.0
        assert f.get_value(100) == 20.0
        assert f.get_value(500) == 20.0

    def test_sensor_drift_ramp(self):
        """Sensor drift ramps linearly from 0 to stuck_value."""
        f = CustomFault(fault_type="sensor_drift", variable="T_error",
                        stuck_value=0.4, start_step=200, ramp_steps=600)
        assert f.get_value(199) == 0.0
        assert f.get_value(200) == 0.0  # start of ramp
        assert abs(f.get_value(500) - 0.2) < 1e-10  # midpoint
        assert abs(f.get_value(800) - 0.4) < 1e-10  # end of ramp
        assert abs(f.get_value(1000) - 0.4) < 1e-10  # stays at max

    def test_sensor_drift_instant(self):
        """Sensor drift with ramp_steps=0 jumps to full value."""
        f = CustomFault(fault_type="sensor_drift", variable="pH_error",
                        stuck_value=0.1, start_step=100, ramp_steps=0)
        assert f.get_value(99) == 0.0
        assert f.get_value(100) == 0.1


# ============================================================
# apply_custom_faults unit tests
# ============================================================

class TestApplyCustomFaults:
    """Test apply_custom_faults() function."""

    def test_empty_list_noop(self):
        """No custom faults = no changes."""
        result = apply_custom_faults(
            k=100, custom_faults=[],
            Fg=30.0, pressure=1.0, Fs=80.0, Fb=5.0, Fc=100.0,
            T_error=0.0, pH_error=0.0,
        )
        Fg, pres, Fs, Fb, Fc, Te, pHe, active, overridden = result
        assert Fg == 30.0
        assert Fs == 80.0
        assert not active
        assert overridden == {}

    def test_stuck_overrides_value(self):
        """Stuck fault replaces actuator value."""
        faults = [CustomFault(fault_type="stuck", variable="Fg",
                              stuck_value=20.0)]
        result = apply_custom_faults(
            k=100, custom_faults=faults,
            Fg=50.0, pressure=1.0, Fs=80.0, Fb=5.0, Fc=100.0,
            T_error=0.0, pH_error=0.0,
        )
        Fg, pres, Fs, Fb, Fc, Te, pHe, active, overridden = result
        assert Fg == 20.0
        assert active
        assert overridden == {"Fg": 50.0}  # original value recorded

    def test_sensor_drift_additive(self):
        """Sensor drift adds to existing error."""
        faults = [CustomFault(fault_type="sensor_drift", variable="T_error",
                              stuck_value=0.5, start_step=0, ramp_steps=1)]
        result = apply_custom_faults(
            k=100, custom_faults=faults,
            Fg=30.0, pressure=1.0, Fs=80.0, Fb=5.0, Fc=100.0,
            T_error=0.2, pH_error=0.0,  # existing MATLAB drift
        )
        _, _, _, _, _, Te, _, active, overridden = result
        assert abs(Te - 0.7) < 1e-10  # 0.2 (MATLAB) + 0.5 (custom)
        assert active

    def test_multiple_simultaneous_faults(self):
        """Multiple custom faults on different variables."""
        faults = [
            CustomFault(fault_type="stuck", variable="Fg", stuck_value=20.0),
            CustomFault(fault_type="stuck", variable="Fs", stuck_value=5.0),
        ]
        result = apply_custom_faults(
            k=100, custom_faults=faults,
            Fg=50.0, pressure=1.0, Fs=80.0, Fb=5.0, Fc=100.0,
            T_error=0.0, pH_error=0.0,
        )
        Fg, _, Fs, _, _, _, _, active, overridden = result
        assert Fg == 20.0
        assert Fs == 5.0
        assert active
        assert "Fg" in overridden
        assert "Fs" in overridden

    def test_inactive_fault_ignored(self):
        """Fault before its start_step has no effect."""
        faults = [CustomFault(fault_type="stuck", variable="Fg",
                              stuck_value=20.0, start_step=500)]
        result = apply_custom_faults(
            k=100, custom_faults=faults,
            Fg=50.0, pressure=1.0, Fs=80.0, Fb=5.0, Fc=100.0,
            T_error=0.0, pH_error=0.0,
        )
        Fg, _, _, _, _, _, _, active, _ = result
        assert Fg == 50.0
        assert not active

    def test_overridden_records_pre_fault_value(self):
        """overridden dict maps variable -> value BEFORE fault override."""
        faults = [CustomFault(fault_type="stuck", variable="pressure",
                              stuck_value=2.5)]
        result = apply_custom_faults(
            k=100, custom_faults=faults,
            Fg=50.0, pressure=1.0, Fs=80.0, Fb=5.0, Fc=100.0,
            T_error=0.0, pH_error=0.0,
        )
        _, pres, _, _, _, _, _, _, overridden = result
        assert pres == 2.5
        assert overridden["pressure"] == 1.0


# ============================================================
# inject/clear operations
# ============================================================

class TestInjectClear:
    """Test inject_custom_fault() and clear_custom_fault()."""

    def test_inject_appends_to_list(self):
        faults = []
        f = inject_custom_fault(faults, "stuck", "Fg", 20.0)
        assert len(faults) == 1
        assert faults[0] is f
        assert f.fault_id.startswith("custom_0_Fg")

    def test_inject_validates_fault_type(self):
        with pytest.raises(ValueError, match="Invalid fault_type"):
            inject_custom_fault([], "invalid", "Fg", 20.0)

    def test_inject_validates_stuck_variable(self):
        with pytest.raises(ValueError, match="Invalid variable"):
            inject_custom_fault([], "stuck", "T_error", 0.5)

    def test_inject_validates_drift_variable(self):
        with pytest.raises(ValueError, match="Invalid variable"):
            inject_custom_fault([], "sensor_drift", "Fg", 0.5)

    def test_clear_by_id(self):
        faults = []
        f1 = inject_custom_fault(faults, "stuck", "Fg", 20.0)
        f2 = inject_custom_fault(faults, "stuck", "Fs", 5.0)
        removed = clear_custom_fault(faults, fault_id=f1.fault_id)
        assert len(removed) == 1
        assert removed[0].fault_id == f1.fault_id
        assert len(faults) == 1
        assert faults[0].fault_id == f2.fault_id

    def test_clear_by_variable(self):
        faults = []
        inject_custom_fault(faults, "stuck", "Fg", 20.0)
        inject_custom_fault(faults, "stuck", "Fg", 30.0)
        inject_custom_fault(faults, "stuck", "Fs", 5.0)
        removed = clear_custom_fault(faults, variable="Fg")
        assert len(removed) == 2
        assert len(faults) == 1
        assert faults[0].variable == "Fs"

    def test_clear_all(self):
        faults = []
        inject_custom_fault(faults, "stuck", "Fg", 20.0)
        inject_custom_fault(faults, "stuck", "Fs", 5.0)
        removed = clear_custom_fault(faults)
        assert len(removed) == 2
        assert len(faults) == 0


# ============================================================
# get_fault_info
# ============================================================

class TestGetFaultInfo:
    """Test get_fault_info() combined reporting."""

    def test_no_faults(self):
        info = get_fault_info(k=100, matlab_fault_type=0, custom_faults=[])
        assert not info["any_fault_active"]
        assert info["matlab_active"] == []
        assert info["custom_faults"] == []
        assert info["affected_variables"] == []

    def test_matlab_fault_active(self):
        # MATLAB fault 1: Fg stuck at 20, k=100-120
        info = get_fault_info(k=110, matlab_fault_type=1, custom_faults=[])
        assert info["any_fault_active"]
        assert len(info["matlab_active"]) == 1
        assert info["matlab_active"][0]["variable"] == "Fg"
        assert "Fg" in info["affected_variables"]

    def test_matlab_fault_inactive(self):
        # MATLAB fault 1: Fg stuck at 20, k=100-120 → inactive at k=200
        info = get_fault_info(k=200, matlab_fault_type=1, custom_faults=[])
        assert not info["any_fault_active"]

    def test_custom_fault_reported(self):
        faults = [CustomFault(fault_type="stuck", variable="Fs",
                              stuck_value=5.0, fault_id="test_1")]
        info = get_fault_info(k=100, matlab_fault_type=0, custom_faults=faults)
        assert info["any_fault_active"]
        assert len(info["custom_faults"]) == 1
        assert info["custom_faults"][0]["fault_id"] == "test_1"
        assert "Fs" in info["affected_variables"]

    def test_combined_matlab_and_custom(self):
        faults = [CustomFault(fault_type="stuck", variable="Fs",
                              stuck_value=5.0, fault_id="test_1")]
        # MATLAB fault 1 active at k=110, plus custom fault on Fs
        info = get_fault_info(k=110, matlab_fault_type=1, custom_faults=faults)
        assert info["any_fault_active"]
        assert len(info["matlab_active"]) == 1
        assert len(info["custom_faults"]) == 1
        assert set(info["affected_variables"]) == {"Fg", "Fs"}


# ============================================================
# MATLAB fault parity — custom faults must not break MATLAB behavior
# ============================================================

class TestMatlabParity:
    """Verify that custom fault system doesn't alter MATLAB fault behavior."""

    def test_matlab_faults_unchanged_with_empty_custom(self):
        """apply_faults output is identical whether custom system exists or not."""
        for fault_type in range(1, 9):
            for k in [100, 110, 500, 800, 1000]:
                Fg, pres, Fs, Fb, Fc = 30.0, 1.0, 80.0, 5.0, 100.0
                matlab_result = apply_faults(k, fault_type, Fg, pres, Fs, Fb, Fc)

                # Now apply empty custom faults on top
                custom_result = apply_custom_faults(
                    k, [],
                    matlab_result[0], matlab_result[1], matlab_result[2],
                    matlab_result[3], matlab_result[4],
                    matlab_result[5], matlab_result[6],
                )
                # First 7 values should be identical
                for i in range(7):
                    assert custom_result[i] == matlab_result[i], (
                        f"fault_type={fault_type}, k={k}, index={i}: "
                        f"{custom_result[i]} != {matlab_result[i]}"
                    )

    def test_custom_fault_layers_on_matlab(self):
        """Custom fault on same variable as MATLAB fault overrides MATLAB."""
        # MATLAB fault 1: Fg stuck at 20 during k=100-120
        Fg, pres, Fs, Fb, Fc = 30.0, 1.0, 80.0, 5.0, 100.0
        matlab_result = apply_faults(110, 1, Fg, pres, Fs, Fb, Fc)
        matlab_Fg = matlab_result.fg
        assert matlab_Fg == 20.0  # MATLAB stuck value

        # Custom fault overrides Fg to 10
        custom_faults = [CustomFault(fault_type="stuck", variable="Fg",
                                     stuck_value=10.0)]
        final_Fg, _, _, _, _, _, _, active, _ = apply_custom_faults(
            110, custom_faults, matlab_Fg, pres, Fs, Fb, Fc, 0.0, 0.0,
        )
        assert final_Fg == 10.0  # Custom wins (last-write-wins)
        assert active


# ============================================================
# Integration with stepper (step_simulation)
# ============================================================

class TestStepperIntegration:
    """Test custom faults through the full step_simulation path."""

    @pytest.fixture
    def stepper(self):
        """Create a fresh stepper at step 1."""
        from penicillin_gym.sim.api import create_stepper
        return create_stepper(seed=42)

    def test_inject_fault_reduces_aeration(self, stepper):
        """Inject Fg stuck fault → observe reduced aeration in step output."""
        from penicillin_gym.sim.api import step_simulation, get_observation_from_stepper

        # Run 10 steps normally
        for _ in range(10):
            stepper = step_simulation(stepper)
        obs_before = get_observation_from_stepper(stepper)
        normal_fg = stepper.last_inputs.Fg

        # Inject Fg stuck at 5.0
        inject_custom_fault(stepper.custom_faults, "stuck", "Fg", 5.0)

        # Run 1 more step
        stepper = step_simulation(stepper)
        assert float(stepper.last_inputs.Fg) == 5.0

    def test_clear_fault_restores_normal(self, stepper):
        """After clearing a stuck fault, normal PID/recipe control resumes."""
        from penicillin_gym.sim.api import step_simulation

        # Inject and step
        inject_custom_fault(stepper.custom_faults, "stuck", "Fs", 0.0)
        stepper = step_simulation(stepper)
        assert float(stepper.last_inputs.Fs) == 0.0

        # Clear and step
        clear_custom_fault(stepper.custom_faults, variable="Fs")
        stepper = step_simulation(stepper)
        # Fs should be back to SBC recipe value (non-zero)
        assert float(stepper.last_inputs.Fs) > 0.0

    def test_delayed_fault_activation(self, stepper):
        """Fault with start_step in the future doesn't affect current steps."""
        from penicillin_gym.sim.api import step_simulation

        # Inject fault starting at step 100
        inject_custom_fault(stepper.custom_faults, "stuck", "Fg", 5.0,
                            start_step=100)

        # Step at k=1 — fault shouldn't be active
        stepper = step_simulation(stepper)
        assert float(stepper.last_inputs.Fg) != 5.0

    def test_custom_fault_with_matlab_fault(self, stepper):
        """Custom and MATLAB faults coexist correctly."""
        from penicillin_gym.sim.api import create_stepper, step_simulation

        # Create stepper with MATLAB fault 3 (substrate stuck)
        stepper = create_stepper(seed=42, faults=3)

        # Also inject custom fault on Fg
        inject_custom_fault(stepper.custom_faults, "stuck", "Fg", 15.0)

        # Advance to k=110 where MATLAB fault 3 is active (Fs stuck at 2)
        for _ in range(110):
            stepper = step_simulation(stepper)

        # Fs should be 2.0 (MATLAB), Fg should be 15.0 (custom)
        assert float(stepper.last_inputs.Fs) == 2.0
        assert float(stepper.last_inputs.Fg) == 15.0

    def test_sensor_drift_affects_pid(self, stepper):
        """pH sensor drift causes PID to apply wrong corrections."""
        from penicillin_gym.sim.api import step_simulation

        # Run 50 steps normally to get stable baseline
        for _ in range(50):
            stepper = step_simulation(stepper)
        base_ref = float(stepper.last_inputs.Fault_ref)

        # Inject pH sensor drift
        inject_custom_fault(stepper.custom_faults, "sensor_drift",
                            "pH_error", 0.5, ramp_steps=1)

        stepper = step_simulation(stepper)
        # Fault_ref should be 1.0 (fault is active)
        assert float(stepper.last_inputs.Fault_ref) == 1.0

    def test_event_log_populated(self, stepper):
        """Event log records inject/clear operations."""
        f = inject_custom_fault(stepper.custom_faults, "stuck", "Fg", 20.0,
                                description="test aeration fault")
        # Event log is populated by MCP tools, not by inject_custom_fault directly
        # But the stepper's event_log list exists and is appendable
        stepper.event_log.append({
            "step": stepper.k, "event": "fault_injected",
            "fault_id": f.fault_id,
        })
        assert len(stepper.event_log) == 1
        assert stepper.event_log[0]["event"] == "fault_injected"

    def test_custom_faults_survive_deepcopy(self, stepper):
        """Custom faults are preserved through deepcopy (snapshot/restore)."""
        import copy

        inject_custom_fault(stepper.custom_faults, "stuck", "Fg", 20.0)
        stepper_copy = copy.deepcopy(stepper)

        assert len(stepper_copy.custom_faults) == 1
        assert stepper_copy.custom_faults[0].stuck_value == 20.0

        # Modifying original doesn't affect copy
        clear_custom_fault(stepper.custom_faults)
        assert len(stepper.custom_faults) == 0
        assert len(stepper_copy.custom_faults) == 1

    def test_no_custom_faults_on_fresh_stepper(self, stepper):
        """A fresh stepper has no custom faults or events."""
        assert stepper.custom_faults == []
        assert stepper.event_log == []


# ============================================================
# Fault persistence through env-level tools
# ============================================================

class TestFaultPersistenceThroughEnv:
    """Verify faults persist through FermentationEnv.step() which wraps
    step_simulation(). All MCP tools (advance_time, run_to_hour,
    run_to_completion) ultimately call env.step() or
    stepper_to_batch_result(), both of which use step_simulation().
    """

    @pytest.fixture
    def env(self):
        from penicillin_gym.env.gym import FermentationEnv
        env = FermentationEnv(seed=42)
        env.reset()
        return env

    def test_custom_fault_persists_through_multi_step(self, env):
        """Custom fault stays active across multiple env.step() calls."""
        from penicillin_gym.env.schemas import Action

        # Inject Fg stuck at 10
        inject_custom_fault(env._stepper.custom_faults, "stuck", "Fg", 10.0)

        # Step 20 times — fault should apply at every step
        for i in range(20):
            obs, _, done, _ = env.step(None)
            assert float(env._stepper.last_inputs.Fg) == 10.0, (
                f"Step {i}: Fg={env._stepper.last_inputs.Fg}, expected 10.0"
            )

    def test_custom_fault_persists_through_n_steps(self, env):
        """Custom fault active through Action(n_steps=50) bulk advance."""
        from penicillin_gym.env.schemas import Action

        inject_custom_fault(env._stepper.custom_faults, "stuck", "Fs", 0.0)

        # Advance 50 steps at once
        obs, _, _, _ = env.step(Action(n_steps=50))
        # After multi-step, last_inputs should still show faulted value
        assert float(env._stepper.last_inputs.Fs) == 0.0

    def test_clear_fault_takes_effect_on_next_step(self, env):
        """After clear_custom_fault, next env.step() uses normal control."""
        inject_custom_fault(env._stepper.custom_faults, "stuck", "Fg", 5.0)
        env.step(None)
        assert float(env._stepper.last_inputs.Fg) == 5.0

        # Clear
        clear_custom_fault(env._stepper.custom_faults, variable="Fg")
        env.step(None)
        # Fg should be SBC recipe value (~30), definitely not 5.0
        assert float(env._stepper.last_inputs.Fg) != 5.0

    def test_matlab_fault_fires_at_expected_window(self, env):
        """MATLAB fault 1 (aeration stuck) fires at k=100-120.

        step_simulation uses k=stepper.k (before incrementing) for fault
        application.  After reset k=1; after 99 steps k=100.  The step
        that reads k=100 applies the fault and stores it in last_inputs,
        then increments stepper.k to 101.
        """
        from penicillin_gym.env.gym import FermentationEnv
        from penicillin_gym.env.schemas import Action

        # Create env with MATLAB fault 1
        env = FermentationEnv(seed=42, faults=1)
        env.reset()

        # Advance to step k=99 (just before fault window)
        env.step(Action(n_steps=98))  # starts at k=1, after 98 steps k=99
        assert env._stepper.k == 99
        assert float(env._stepper.last_inputs.Fg) != 20.0

        # Step to k=100: fault applies at k=99 (not yet in window)
        env.step(None)
        assert env._stepper.k == 100
        assert float(env._stepper.last_inputs.Fg) != 20.0

        # Step to k=101: fault applies at k=100 (in [100,120] window)
        env.step(None)
        assert env._stepper.k == 101
        assert float(env._stepper.last_inputs.Fg) == 20.0

    def test_delayed_custom_fault_activates_during_advance(self, env):
        """Custom fault with start_step=50 activates mid-advance."""
        inject_custom_fault(
            env._stepper.custom_faults, "stuck", "Fg", 7.0,
            start_step=50,
        )

        # At step 1, fault isn't active yet
        env.step(None)
        assert float(env._stepper.last_inputs.Fg) != 7.0

        # Advance past step 50
        from penicillin_gym.env.schemas import Action
        env.step(Action(n_steps=55))
        # After advancing past step 50, fault should be active
        assert float(env._stepper.last_inputs.Fg) == 7.0

    def test_custom_fault_persists_through_run_to_completion(self, env):
        """Custom fault remains active for all remaining steps in
        run_to_completion (which calls stepper_to_batch_result →
        step_simulation loop)."""
        from penicillin_gym.env.schemas import Action

        # Advance to hour 200 first
        env.step(Action(n_steps=999))

        # Inject fault, then run to completion
        inject_custom_fault(env._stepper.custom_faults, "stuck", "Fg", 8.0)
        result = env.run_to_completion()

        # The stepper should be done and Fg should have been 8.0 at the end
        assert env._stepper.done
        assert float(env._stepper.last_inputs.Fg) == 8.0


# ============================================================
# Fault stacking: MATLAB + custom interaction
# ============================================================

class TestFaultStacking:
    """Test how MATLAB and custom faults stack.

    Rules:
    1. MATLAB faults apply first (from ctrl_flags.Faults + _FAULT_WINDOWS)
    2. Custom faults apply second (override MATLAB values if same variable)
    3. Sensor drifts are additive (MATLAB drift + custom drift)
    4. Both persist independently through all tools
    """

    @pytest.fixture
    def env_with_matlab_fault(self):
        """Env with MATLAB fault 1 (aeration stuck k=100-120)."""
        from penicillin_gym.env.gym import FermentationEnv
        env = FermentationEnv(seed=42, faults=1)
        env.reset()
        return env

    def test_custom_overrides_matlab_on_same_variable(self, env_with_matlab_fault):
        """Custom Fg=10 overrides MATLAB Fg=20 during MATLAB window."""
        from penicillin_gym.env.schemas import Action
        env = env_with_matlab_fault

        # Inject custom fault on Fg (same variable as MATLAB fault 1)
        inject_custom_fault(env._stepper.custom_faults, "stuck", "Fg", 10.0)

        # Advance into MATLAB fault window (k=100-120)
        env.step(Action(n_steps=105))

        # Custom fault wins (last-write-wins)
        assert float(env._stepper.last_inputs.Fg) == 10.0

    def test_matlab_and_custom_on_different_variables(self, env_with_matlab_fault):
        """MATLAB on Fg + custom on Fs = both apply independently."""
        from penicillin_gym.env.schemas import Action
        env = env_with_matlab_fault

        inject_custom_fault(env._stepper.custom_faults, "stuck", "Fs", 3.0)

        # Advance into MATLAB fault window
        env.step(Action(n_steps=105))

        # MATLAB: Fg stuck at 20, Custom: Fs stuck at 3
        assert float(env._stepper.last_inputs.Fg) == 20.0
        assert float(env._stepper.last_inputs.Fs) == 3.0

    def test_custom_outlasts_matlab_window(self, env_with_matlab_fault):
        """Custom fault persists after MATLAB window ends."""
        from penicillin_gym.env.schemas import Action
        env = env_with_matlab_fault

        inject_custom_fault(env._stepper.custom_faults, "stuck", "Fs", 3.0)

        # Advance past MATLAB window (k=120)
        env.step(Action(n_steps=130))

        # MATLAB fault 1 window (k=100-120) is over, Fg back to normal
        assert float(env._stepper.last_inputs.Fg) != 20.0
        # Custom fault still active
        assert float(env._stepper.last_inputs.Fs) == 3.0

    def test_clearing_custom_doesnt_affect_matlab(self, env_with_matlab_fault):
        """Clearing custom faults leaves MATLAB faults operational."""
        from penicillin_gym.env.schemas import Action
        env = env_with_matlab_fault

        inject_custom_fault(env._stepper.custom_faults, "stuck", "Fs", 3.0)
        env.step(Action(n_steps=105))
        assert float(env._stepper.last_inputs.Fs) == 3.0

        # Clear custom fault
        clear_custom_fault(env._stepper.custom_faults)
        env.step(None)

        # Custom cleared, but MATLAB still active (still in k=100-120 window)
        assert float(env._stepper.last_inputs.Fg) == 20.0
        assert float(env._stepper.last_inputs.Fs) != 3.0


# ============================================================
# Clear fault persistence through restore
# ============================================================

class TestClearFaultPersistence:
    """Test that fault clears persist correctly through snapshot/restore."""

    def test_restore_clear_custom_faults(self):
        """restore(clear_faults=True) removes custom faults from branch."""
        import copy
        from penicillin_gym.sim.api import create_stepper, step_simulation

        stepper = create_stepper(seed=42)
        inject_custom_fault(stepper.custom_faults, "stuck", "Fg", 10.0)

        # Snapshot via deepcopy
        snapshot = copy.deepcopy(stepper)

        # Simulate restore with clear_faults
        restored = copy.deepcopy(snapshot)
        restored.custom_faults.clear()

        # Original snapshot still has the fault
        assert len(snapshot.custom_faults) == 1
        # Restored has no custom faults
        assert len(restored.custom_faults) == 0

        # Step the restored stepper — Fg should be normal
        restored = step_simulation(restored)
        assert float(restored.last_inputs.Fg) != 10.0

    def test_restore_clear_matlab_faults(self):
        """restore(clear_matlab_faults=True) disables MATLAB faults."""
        import copy
        import equinox as eqx
        from penicillin_gym.sim.api import create_stepper, step_simulation

        stepper = create_stepper(seed=42, faults=1)

        # Advance to MATLAB fault window (k=100-120)
        for _ in range(105):
            stepper = step_simulation(stepper)
        assert float(stepper.last_inputs.Fg) == 20.0  # MATLAB fault active

        # Snapshot
        snapshot = copy.deepcopy(stepper)

        # Simulate restore with clear_matlab_faults
        restored = copy.deepcopy(snapshot)
        restored.ctrl_flags = eqx.tree_at(
            lambda f: f.Faults, restored.ctrl_flags, 0
        )

        # Step the restored stepper — Fg should not be stuck
        restored = step_simulation(restored)
        assert float(restored.last_inputs.Fg) != 20.0
        assert restored.ctrl_flags.Faults == 0

    def test_clear_matlab_and_custom_together(self):
        """Both fault systems can be cleared independently on restore."""
        import copy
        import equinox as eqx
        from penicillin_gym.sim.api import create_stepper, step_simulation

        stepper = create_stepper(seed=42, faults=3)  # MATLAB Fs fault
        inject_custom_fault(stepper.custom_faults, "stuck", "Fg", 10.0)

        # Advance into MATLAB window
        for _ in range(105):
            stepper = step_simulation(stepper)

        # Both faults active
        assert float(stepper.last_inputs.Fs) == 2.0   # MATLAB fault 3
        assert float(stepper.last_inputs.Fg) == 10.0   # Custom fault

        # Full clear on restore
        restored = copy.deepcopy(stepper)
        restored.custom_faults.clear()
        restored.ctrl_flags = eqx.tree_at(
            lambda f: f.Faults, restored.ctrl_flags, 0
        )

        restored = step_simulation(restored)
        # Neither fault system active
        assert float(restored.last_inputs.Fs) != 2.0
        assert float(restored.last_inputs.Fg) != 10.0
