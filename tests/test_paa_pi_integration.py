"""Integration tests for PAA PI through step_simulation."""
import os
from pathlib import Path

import jax
import numpy as np
import pytest


from precision_tol import atol as _atol, rtol as _rtol

from penicillinx.precision import get_precision
from penicillinx.sim.api import (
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


class TestStepSimulationPaaArgs:
    """The 8 new optional args route into compute_fpaa as expected."""

    def test_setpoint_override_propagates(self):
        # Run two steppers past holdoff with different setpoints; the lower
        # setpoint should produce smaller Fpaa eventually.
        cfg = SimulationConfig(seed=7, raman_enabled=True, batch_length=30.0)
        s_high = create_stepper(cfg)
        s_low = create_stepper(cfg)
        # Step both far enough to be past the default 25h holdoff.
        for _ in range(int(28.0 / s_high.h)):
            s_high = step_simulation(s_high, paa_setpoint=1500.0)
            s_low = step_simulation(s_low, paa_setpoint=900.0)
        # Higher setpoint demands more Fpaa to reach it (PV likely below both).
        assert s_high.last_inputs.Fpaa >= s_low.last_inputs.Fpaa

    def test_holdoff_override_activates_earlier(self):
        cfg = SimulationConfig(seed=8, raman_enabled=True, batch_length=10.0)
        s = create_stepper(cfg)
        # Run for ~5h with holdoff=2.0 → PI should be active by step 26.
        for _ in range(int(5.0 / s.h)):
            s = step_simulation(s, paa_holdoff_h=2.0)
        # Past holdoff: Fpaa is computed by the PI, which (for these conditions)
        # generally differs from the SBC table value. Sanity: it's finite and clipped.
        assert 0.0 <= float(s.last_inputs.Fpaa) <= 150.0

    def test_default_holdoff_keeps_sbc_for_first_25h(self):
        cfg = SimulationConfig(seed=9, raman_enabled=True, batch_length=10.0)
        s = create_stepper(cfg)
        # Step 5h. Default holdoff is 25h, so Fpaa must come from SBC.
        from penicillinx.sim.control.sbc import get_fpaa_setpoint
        for k in range(1, int(5.0 / s.h) + 1):
            s = step_simulation(s)
            expected = get_fpaa_setpoint(k)
            # The PI must NOT have overridden SBC during holdoff.
            assert float(s.last_inputs.Fpaa) == pytest.approx(expected, abs=1e-9)


class TestStepSimulationPaaBuffers:
    """History buffers roll correctly each step."""

    def test_buffers_roll_each_step(self):
        cfg = SimulationConfig(seed=11, raman_enabled=True, batch_length=10.0)
        s = create_stepper(cfg)
        # Before stepping, slot 0 == initial PAA.
        prev_true_0 = s.PAA_true_hist[0]
        s = step_simulation(s)
        # Slot 0 should now be the new ODE state PAA, slot 1 should be old slot 0.
        assert s.PAA_true_hist[0] == pytest.approx(float(s.state.PAA), abs=1e-9)
        assert s.PAA_true_hist[1] == pytest.approx(prev_true_0, abs=1e-9)
        # Likewise for pred buffer (filtered prediction, but slot 1 = old slot 0).
        assert isinstance(s.PAA_pred_hist[0], float)
        s2 = step_simulation(s)
        assert s2.PAA_true_hist[1] == pytest.approx(s.PAA_true_hist[0], abs=1e-9)
        assert s2.PAA_true_hist[2] == pytest.approx(s.PAA_true_hist[1], abs=1e-9)


class TestStepSimulationPaaInputsBranch:
    """The PAA PI is bypassed when the caller passes their own ControlInputs."""

    def test_inputs_branch_unaffected(self):
        from penicillinx.sim.core.types import ControlInputs
        cfg = SimulationConfig(seed=12, raman_enabled=True, batch_length=30.0)
        s = create_stepper(cfg)
        # Run past holdoff to make sure even active PI is bypassed.
        for _ in range(int(27.0 / s.h)):
            s = step_simulation(s)
        # Now pass explicit inputs with Fpaa=42.0; the PI must not override.
        explicit = ControlInputs(Fpaa=42.0)
        s = step_simulation(s, inputs=explicit)
        assert float(s.last_inputs.Fpaa) == pytest.approx(42.0, abs=1e-9)


class TestPaaRegressionFixtures:
    """Locked snapshots of Fpaa/PAA/PAA_pred/P trajectories.

    Regenerate fixtures intentionally as part of a PR by setting REGEN=1.
    """
    FIXTURE_DIR = Path(__file__).parent / "fixtures" / "paa_pi"

    @staticmethod
    def _run(batch_length=30.0, **paa_kwargs):
        cfg = SimulationConfig(
            seed=2026, raman_enabled=True, batch_length=batch_length,
            disturbances_enabled=False,
        )
        stepper = create_stepper(cfg)
        Fpaa_t, PAA_t, PAA_pred_t, P_t = [], [], [], []
        for _ in range(int(batch_length / stepper.h)):
            stepper = step_simulation(stepper, **paa_kwargs)
            Fpaa_t.append(float(stepper.last_inputs.Fpaa))
            PAA_t.append(float(stepper.state.PAA))
            PAA_pred_t.append(float(stepper.PAA_pred_hist[0]))
            P_t.append(float(stepper.state.P))
        return (
            np.asarray(Fpaa_t),
            np.asarray(PAA_t),
            np.asarray(PAA_pred_t),
            np.asarray(P_t),
        )

    def _check(self, name: str, **paa_kwargs):
        # One fixture per precision. These runs are seeded, and
        # jax.random.normal returns different numbers for the same key at
        # different dtypes, so a float32 run starts from a different random
        # initial state than the float64 one. Comparing it against a float64
        # fixture compares two different batches: measured that way, PAA_pred
        # differs by 4.5 % and PAA by 9.4x on near-zero values, neither of
        # which says anything about precision.
        #
        # Within one precision the run is deterministic on one machine, but a
        # float32 fixture does not carry across machines. These were recorded
        # on Windows under jax 0.9.1; CI on Linux under jax 0.10.2 drifts from
        # them by 2.09e-5 relative on PAA and 4.12e-4 absolute on Fpaa, the
        # latter on near-zero values as the controller leaves its holdoff.
        # float64 reproduced both fixtures on that same CI run at the original
        # tolerances, so double precision keeps the tight numbers and stays
        # the precision that parity is judged in.
        path = self.FIXTURE_DIR / f"{name}_{get_precision()}.npz"
        out = self._run(**paa_kwargs)
        if os.environ.get("REGEN") == "1" or not path.exists():
            self.FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
            np.savez(path, Fpaa=out[0], PAA=out[1], PAA_pred=out[2], P=out[3])
            pytest.skip(f"Regenerated fixture {path.name}")
        ref = np.load(path)
        rt = _rtol(1e-5, 1e-4)  # float32 measured 2.09e-5 on PAA
        at = _atol(1e-6, 2e-3)  # float32 measured 4.12e-4 on Fpaa
        # Report every channel. Stopping at the first failure hid the state of
        # the other three and cost a CI round to find out.
        failures = []
        for key, actual in zip(("Fpaa", "PAA", "PAA_pred", "P"), out):
            try:
                np.testing.assert_allclose(
                    actual, ref[key], atol=at, rtol=rt, err_msg=f"{name}/{key}"
                )
            except AssertionError as exc:
                failures.append(str(exc))
        if failures:
            pytest.fail("\n\n".join(failures))

    def test_paper_mode_default(self):
        self._check("paper_mode_default")

    def test_matlab_parity_mode(self):
        self._check(
            "matlab_parity",
            paa_setpoint=1200.0,
            paa_holdoff_h=10.0,
            paa_error_source="true",
        )


class TestOracleComparison:
    """Hand-verified arithmetic check against MATLAB PAA control law.

    Used when tests/oracle_data.mat does not have Raman_spec=2 (PI inactive
    in the recorded oracle). Verifies a single PI step's arithmetic matches
    MATLAB PIDSimple3.m given the same inputs.
    """

    def test_single_step_arithmetic_matches_matlab(self):
        # Inputs chosen to exercise integral term (non-zero error history).
        from penicillinx.sim.control.paa_pi import compute_fpaa, resolve_paa_config

        cfg = resolve_paa_config(
            setpoint=1200.0, kp=0.1, ti=0.5, td=0.0,
            holdoff_h=10.0, error_source="true",
            d_source="predicted", d_delay_steps=1,
        )
        # PV = 1100, prev_PV = 1080  ->  err = 100, prev_err = 120
        out = compute_fpaa(
            t_now=15.0, h=0.2, fpaa_sbc=0.0, fpaa_prev=5.0,
            paa_pred_hist=(1100.0, 1080.0, 1060.0, 1040.0),
            paa_true_hist=(1100.0, 1080.0, 1060.0, 1040.0),
            config=cfg,
        )
        # MATLAB PIDSimple3 with Td=0, integral on:
        # u = u_prev + Kp * [(e - e_prev) + e * h / Ti]
        #   = 5 + 0.1 * [(100 - 120) + 100 * 0.2 / 0.5]
        #   = 5 + 0.1 * [-20 + 40] = 5 + 2 = 7.0
        assert out == pytest.approx(7.0, abs=1e-9)
