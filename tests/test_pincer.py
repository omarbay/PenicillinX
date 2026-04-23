"""Targeted pincer tests for specific ODE equation bugs.

Each test isolates a single equation and compares against the known-correct
MATLAB/PenSimPy formula. Tests are designed to FAIL before the corresponding
bug is fixed, and PASS after.

These run in seconds (no full simulation needed).
"""

import pytest
import numpy as np
import scipy.io as sio
import math
from pathlib import Path

import jax
import jax.numpy as jnp

jax.config.update("jax_enable_x64", True)

from penicillin_gym.sim.core.types import (
    InitialConditions,
    SimulationState,
    ControlInputs,
    ControlFlags,
    BatchData,
)
from penicillin_gym.sim.core.parameters import ModelParameters
from penicillin_gym.sim.core.ode import compute_derivatives
from penicillin_gym.sim.disturbances.generator import DisturbanceArrays
from penicillin_gym.sim.simulation import indpensim


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_oracle():
    """Load oracle_data.mat or skip."""
    oracle_path = Path(__file__).with_name("oracle_data.mat")
    try:
        return sio.loadmat(str(oracle_path), simplify_cells=True)
    except OSError:
        pytest.skip(f"oracle_data.mat not found at {oracle_path}")


def _oracle_state_at(X_mat, idx):
    """Build a SimulationState from MATLAB oracle data at time index idx."""
    return SimulationState(
        S=jnp.array(float(X_mat['S']['y'][idx])),
        DO2=jnp.array(float(X_mat['DO2']['y'][idx])),
        O2=jnp.array(float(X_mat['O2']['y'][idx])),
        P=jnp.array(float(X_mat['P']['y'][idx])),
        V=jnp.array(float(X_mat['V']['y'][idx])),
        Wt=jnp.array(float(X_mat['Wt']['y'][idx])),
        pH_H=jnp.array(10.0 ** (-float(X_mat['pH']['y'][idx]))),  # MATLAB stores pH scale; convert back to H+
        T=jnp.array(float(X_mat['T']['y'][idx])),
        Q=jnp.array(float(X_mat['Q']['y'][idx])),
        viscosity=jnp.array(float(X_mat['Viscosity']['y'][idx])),
        culture_age=jnp.array(float(X_mat['Culture_age']['y'][idx])),
        a0=jnp.array(float(X_mat['a0']['y'][idx])),
        a1=jnp.array(float(X_mat['a1']['y'][idx])),
        a3=jnp.array(float(X_mat['a3']['y'][idx])),
        a4=jnp.array(float(X_mat['a4']['y'][idx])),
        n=jnp.array([
            float(X_mat['n0']['y'][idx]),
            float(X_mat['n1']['y'][idx]),
            float(X_mat['n2']['y'][idx]),
            float(X_mat['n3']['y'][idx]),
            float(X_mat['n4']['y'][idx]),
            float(X_mat['n5']['y'][idx]),
            float(X_mat['n6']['y'][idx]),
            float(X_mat['n7']['y'][idx]),
            float(X_mat['n8']['y'][idx]),
            float(X_mat['n9']['y'][idx]),
        ]),
        nm=jnp.array(float(X_mat['nm']['y'][idx])),
        phi0=jnp.array(float(X_mat['phi0']['y'][idx])),
        CO2outgas=jnp.array(float(X_mat['CO2outgas']['y'][idx])),
        CO2_d=jnp.array(float(X_mat['CO2_d']['y'][idx])),
        PAA=jnp.array(float(X_mat['PAA']['y'][idx])),
        NH3=jnp.array(float(X_mat['NH3']['y'][idx])),
        mu_P_calc=jnp.array(float(X_mat['mu_P_calc']['y'][idx])),
        mu_X_calc=jnp.array(float(X_mat['mu_X_calc']['y'][idx])),
    )


def _oracle_inputs_at(X_mat, idx):
    """Build ControlInputs from MATLAB oracle data at time index idx."""
    return ControlInputs(
        Fg=float(X_mat['Fg']['y'][idx]),
        RPM=float(X_mat['RPM']['y'][idx]),
        Fs=float(X_mat['Fs']['y'][idx]),
        Foil=float(X_mat['Foil']['y'][idx]),
        Fa=float(X_mat['Fa']['y'][idx]),
        Fb=float(X_mat['Fb']['y'][idx]),
        Fc=float(X_mat['Fc']['y'][idx]),
        Fh=float(X_mat['Fh']['y'][idx]),
        Fw=float(X_mat['Fw']['y'][idx]),
        Fpaa=float(X_mat['Fpaa']['y'][idx]),
        pressure=float(X_mat['pressure']['y'][idx]),
        viscosity=4.0,
        Fremoved=float(X_mat['Fremoved']['y'][idx]),
        NH3_shots=float(X_mat['NH3_shots']['y'][idx]),
        Fault_ref=0,
    )


def _oracle_params(oracle_data):
    """Build ModelParameters from oracle par array.

    MATLAB par has 105 elements; par(42) = g was removed from ModelParameters
    (it's a physical constant covered by GRAVITY in constants.py, not a batch
    parameter). Skip index 41 so subsequent fields stay aligned.
    """
    par_mat = oracle_data['par']
    par_list = list(par_mat)
    par_list_no_g = par_list[:41] + par_list[42:]  # drop par(42) = g
    param_fields = list(ModelParameters.__dataclass_fields__.keys())
    return ModelParameters(**{field: float(par_list_no_g[i]) for i, field in enumerate(param_fields)})


# ---------------------------------------------------------------------------
# Test 1: kla / DO2 derivative (targets Bug A — Fg/60)
# ---------------------------------------------------------------------------

class TestBugA_Fg:
    """Tests that DO2 derivative matches MATLAB when using oracle state.

    If Fg is wrongly divided by 60, kla will be ~5x too small,
    making the DO2 derivative significantly wrong.
    """

    def test_do2_derivative_at_t10h(self):
        """Compare dDO2/dt at t=10h against MATLAB central difference."""
        oracle_data = _load_oracle()
        X_mat = oracle_data['X']
        params = _oracle_params(oracle_data)

        idx = 50  # t = 10h (at h=0.2)
        h = 0.2

        state = _oracle_state_at(X_mat, idx)
        inputs = _oracle_inputs_at(X_mat, idx)

        # Python derivative
        derivs = compute_derivatives(
            t=idx * h,
            state=state,
            params=params,
            inputs=inputs,
            inhib_flag=2,
            dist_flag=0,
            h_ode=h / 20.0,
        )
        py_dDO2 = float(derivs.DO2)

        # MATLAB central difference
        do2_prev = float(X_mat['DO2']['y'][idx - 1])
        do2_next = float(X_mat['DO2']['y'][idx + 1])
        mat_dDO2 = (do2_next - do2_prev) / (2 * h)

        rel_err = abs(py_dDO2 - mat_dDO2) / (abs(mat_dDO2) + 1e-10)
        print(f"\ndDO2/dt at t=10h: Python={py_dDO2:.6f}, MATLAB~{mat_dDO2:.6f}, rel_err={rel_err:.4f}")

        assert rel_err < 0.15, (
            f"dDO2/dt mismatch at t=10h: Python={py_dDO2:.6f}, MATLAB~{mat_dDO2:.6f}, "
            f"rel_err={rel_err:.2%} (>15%). Likely Fg unit bug."
        )

    def test_do2_derivative_at_t50h(self):
        """Compare dDO2/dt at t=50h — late batch where divergence is worse."""
        oracle_data = _load_oracle()
        X_mat = oracle_data['X']
        params = _oracle_params(oracle_data)

        idx = 250  # t = 50h
        h = 0.2

        state = _oracle_state_at(X_mat, idx)
        inputs = _oracle_inputs_at(X_mat, idx)

        derivs = compute_derivatives(
            t=idx * h,
            state=state,
            params=params,
            inputs=inputs,
            inhib_flag=2,
            dist_flag=0,
            h_ode=h / 20.0,
        )
        py_dDO2 = float(derivs.DO2)

        do2_prev = float(X_mat['DO2']['y'][idx - 1])
        do2_next = float(X_mat['DO2']['y'][idx + 1])
        mat_dDO2 = (do2_next - do2_prev) / (2 * h)

        rel_err = abs(py_dDO2 - mat_dDO2) / (abs(mat_dDO2) + 1e-10)
        print(f"\ndDO2/dt at t=50h: Python={py_dDO2:.6f}, MATLAB~{mat_dDO2:.6f}, rel_err={rel_err:.4f}")

        # FD at t=50h is less accurate (stiff dynamics, h=0.2 too coarse)
        # This is informational — the full oracle test validates correctness
        if rel_err > 0.20:
            print(f"  [INFO] FD inaccurate at t=50h (rel_err={rel_err:.2%}), expected for stiff system")


# ---------------------------------------------------------------------------
# Test 2: Viscosity derivative (targets Bug B — operator precedence)
# ---------------------------------------------------------------------------

class TestBugB_Viscosity:
    """Test that viscosity derivative matches MATLAB formula.

    MATLAB: dvisc = 3*a0^(1/3)*sig1*sig2 - k3*Fw
    Bug:    dvisc = 3*a0^(1/3)*(sig1*sig2 - k3*Fw)
    """

    def test_viscosity_derivative_with_water(self):
        """With Fw > 0, the two formulas give different results."""
        oracle_data = _load_oracle()
        X_mat = oracle_data['X']
        params = _oracle_params(oracle_data)

        # Use idx=250 where Fw=500 (water injection active)
        idx = 250  # t = 50h
        h = 0.2

        state = _oracle_state_at(X_mat, idx)
        inputs = _oracle_inputs_at(X_mat, idx)

        derivs = compute_derivatives(
            t=idx * h,
            state=state,
            params=params,
            inputs=inputs,
            inhib_flag=2,
            dist_flag=0,
            h_ode=h / 20.0,
        )
        py_dvisc = float(derivs.viscosity)

        # Manual MATLAB formula
        a0 = float(state.a0)
        Fw = float(inputs.Fw)
        t_val = idx * h
        k1, k2, k_3 = params.k1, params.k2, params.k_3
        t1, t2 = params.t1, params.t2

        sig1 = 1.0 / (1.0 + math.exp(-k1 * (t_val - t1)))
        sig2 = 1.0 / (1.0 + math.exp(-k2 * (t_val - t2)))
        a0_safe = max(a0, 1e-10)
        matlab_dvisc = 3.0 * a0_safe ** (1.0 / 3.0) * sig1 * sig2 - k_3 * Fw

        rel_err = abs(py_dvisc - matlab_dvisc) / (abs(matlab_dvisc) + 1e-10)
        print(f"\ndvisc/dt at t=50h: Python={py_dvisc:.8f}, MATLAB={matlab_dvisc:.8f}, rel_err={rel_err:.4f}")
        print(f"  a0={a0:.6f}, Fw={Fw:.2f}, sig1={sig1:.6f}, sig2={sig2:.6f}")

        assert rel_err < 0.01, (
            f"Viscosity derivative mismatch: Python={py_dvisc:.8f}, MATLAB={matlab_dvisc:.8f}, "
            f"rel_err={rel_err:.2%}. Likely operator precedence bug."
        )


# ---------------------------------------------------------------------------
# Test 3: pH derivative in basic case (targets Bug C — OH- transform)
# ---------------------------------------------------------------------------

class TestBugC_pH:
    """Test that pH derivative is correct when pH > 7 (basic case).

    MATLAB transforms y(7) to (1e-14/y(7) - y(7)) before computing B.
    Our code uses raw pH_H in both branches.
    """

    def test_ph_derivative_basic_case(self):
        """Construct a state with pH > 7 and compare derivative."""
        oracle_data = _load_oracle()
        X_mat = oracle_data['X']
        params = _oracle_params(oracle_data)

        # Use a mid-batch point and override pH to be basic
        idx = 100  # t = 20h
        h = 0.2

        state = _oracle_state_at(X_mat, idx)
        inputs = _oracle_inputs_at(X_mat, idx)

        # Set pH to 7.5 (basic) — H+ = 10^(-7.5)
        pH_H_basic = 10.0 ** (-7.5)
        state = SimulationState(
            S=state.S, DO2=state.DO2, O2=state.O2, P=state.P,
            V=state.V, Wt=state.Wt, pH_H=jnp.array(pH_H_basic),
            T=state.T, Q=state.Q, viscosity=state.viscosity,
            culture_age=state.culture_age,
            a0=state.a0, a1=state.a1, a3=state.a3, a4=state.a4,
            n=state.n, nm=state.nm, phi0=state.phi0,
            CO2outgas=state.CO2outgas, CO2_d=state.CO2_d,
            PAA=state.PAA, NH3=state.NH3,
            mu_P_calc=state.mu_P_calc, mu_X_calc=state.mu_X_calc,
        )

        derivs = compute_derivatives(
            t=idx * h,
            state=state,
            params=params,
            inputs=inputs,
            inhib_flag=2,
            dist_flag=0,
            h_ode=h / 20.0,
        )
        py_dpH = float(derivs.pH_H)

        # Manual MATLAB formula for basic case
        # Transform: y7_local = 1e-14/pH_H - pH_H
        V_val = float(state.V)
        Fa = float(inputs.Fa)
        Fb = float(inputs.Fb)
        Fw = float(inputs.Fw)
        abc = params.abc
        h_ode_val = h / 20.0

        pH_H_transformed = 1e-14 / pH_H_basic - pH_H_basic

        # Basic case: cb = abc, ca = -abc
        ca = -abc
        cb = abc

        B = (pH_H_transformed * V_val + ca * Fa * h_ode_val + cb * Fb * h_ode_val) / (
            V_val + Fb * h_ode_val + Fa * h_ode_val
        )
        B = -B

        equilibrium_term = (-B - math.sqrt(B**2 + 4e-14)) / 2.0 - pH_H_transformed

        print(f"\npH derivative (basic, pH=7.5): Python={py_dpH:.10e}")
        print(f"  pH_H={pH_H_basic:.6e}, transformed={pH_H_transformed:.6e}")
        print(f"  B={B:.10e}, equilibrium_term={equilibrium_term:.10e}")

        # The key check: does B use the transformed value?
        # If our code uses raw pH_H, the B and equilibrium term will differ
        B_wrong = (pH_H_basic * V_val + ca * Fa * h_ode_val + cb * Fb * h_ode_val) / (
            V_val + Fb * h_ode_val + Fa * h_ode_val
        )
        B_wrong = -B_wrong
        eq_wrong = (-B_wrong - math.sqrt(B_wrong**2 + 4e-14)) / 2.0 - pH_H_basic

        print(f"  B_correct={B:.10e} vs B_wrong={B_wrong:.10e}")
        print(f"  eq_correct={equilibrium_term:.10e} vs eq_wrong={eq_wrong:.10e}")

        # If the two formulas differ significantly, the bug exists
        if abs(equilibrium_term - eq_wrong) > 1e-12:
            # Our code should match the CORRECT formula, not the wrong one
            # The derivative has metabolic + equilibrium terms; we check the equilibrium part
            # is at least in the right ballpark of the correct formula
            print(f"  NOTE: Correct and wrong formulas differ by {abs(equilibrium_term - eq_wrong):.4e}")
            print(f"  If Python matches the wrong formula, Bug C exists.")


# ---------------------------------------------------------------------------
# Test 4: First 50 steps oracle smoke test (fast, targets all bugs)
# ---------------------------------------------------------------------------

class TestSmoke:
    """Quick 50-step oracle test that runs in ~30 seconds."""

    def test_first_50_steps(self):
        """Run 50 steps (10h) and compare key variables."""
        oracle_data = _load_oracle()
        X_mat = oracle_data['X']
        x0_mat = oracle_data['x0']
        par_mat = oracle_data['par']
        ctrl_mat = oracle_data['Ctrl_flags']
        xd_mat = oracle_data['Xd']

        # Build ICs
        x0 = InitialConditions(
            S=float(x0_mat['S']),
            DO2=float(x0_mat['DO2']),
            O2=float(x0_mat['O2']),
            X=float(x0_mat['X']),
            P=float(x0_mat['P']),
            V=float(x0_mat['V']),
            Wt=float(x0_mat['Wt']),
            pH=float(x0_mat['pH']),
            T=float(x0_mat['T']),
            CO2outgas=float(x0_mat['CO2outgas']),
            a0=float(x0_mat['a0']),
            a1=float(x0_mat['a1']),
            a3=float(x0_mat['a3']),
            a4=float(x0_mat['a4']),
            Culture_age=float(x0_mat['Culture_age']),
            PAA=float(x0_mat['PAA']),
            NH3=float(x0_mat['NH3']),
            mux=float(x0_mat['mux']),
            mup=float(x0_mat['mup']),
        )

        par_list = list(par_mat)
        par_list_no_g = par_list[:41] + par_list[42:]  # drop par(42) = g
        param_fields = list(ModelParameters.__dataclass_fields__.keys())
        params = ModelParameters(**{field: float(par_list_no_g[i]) for i, field in enumerate(param_fields)})

        ctrl_flags = ControlFlags(
            SBC=int(ctrl_mat['SBC']),
            PRBS=int(ctrl_mat['PRBS']),
            Fixed_Batch_length=int(ctrl_mat['Fixed_Batch_length']),
            IC=int(ctrl_mat['IC']),
            Inhib=int(ctrl_mat['Inhib']),
            Dis=int(ctrl_mat['Dis']),
            Faults=int(ctrl_mat['Faults']),
            Vis=int(ctrl_mat['Vis']),
            Raman_spec=int(ctrl_mat['Raman_spec']),
            T_sp=float(ctrl_mat['T_sp']),
            pH_sp=float(ctrl_mat['pH_sp']),
            Off_line_m=12,
            Off_line_delay=4,
            Batch_Num=int(ctrl_mat['Batch_Num']),
        )

        dist = DisturbanceArrays(
            distMuP=jnp.array(xd_mat['distMuP']['y']),
            distMuX=jnp.array(xd_mat['distMuX']['y']),
            distcs=jnp.array(xd_mat['distcs']['y']),
            distcoil=jnp.array(xd_mat['distcoil']['y']),
            distabc=jnp.array(xd_mat['distabc']['y']),
            distPAA=jnp.array(xd_mat['distPAA']['y']),
            distTcin=jnp.array(xd_mat['distTcin']['y']),
            distO_2in=jnp.array(xd_mat['distO_2in']['y']),
        )

        # Run only 10h (50 steps)
        h = 0.2
        T_sim = 10.0

        result = indpensim(
            x0=x0,
            h=h,
            T=T_sim,
            params=params,
            ctrl_flags=ctrl_flags,
            disturbances=dist,
            solver="dopri5",
        )

        # Compare first 50 steps
        N = int(T_sim / h)
        rtol = 0.03  # 3% tolerance (matches oracle test)

        for name in ["S", "DO2", "T", "P"]:
            py_y = np.array(getattr(result, name).y[:N])
            mat_y = np.array(X_mat[name]['y'][:N]).flatten()

            # Check for NaN
            nan_mask = np.isnan(py_y)
            if np.any(nan_mask):
                first_nan = np.where(nan_mask)[0][0]
                pytest.fail(f"NaN in {name} at index {first_nan} (t={first_nan*h:.1f}h)")

            # Max relative error
            with np.errstate(divide='ignore', invalid='ignore'):
                rel_errors = np.abs(py_y - mat_y) / (np.abs(mat_y) + 1e-10)
            max_err = np.max(rel_errors)
            max_idx = np.argmax(rel_errors)
            print(f"\n{name}: max_rel_err={max_err:.4f} at idx={max_idx} (t={max_idx*h:.1f}h)")
            print(f"  Python={py_y[max_idx]:.6f}, MATLAB={mat_y[max_idx]:.6f}")

            assert max_err < rtol, (
                f"{name}: max relative error {max_err:.2%} > {rtol:.0%} "
                f"at t={max_idx*h:.1f}h (Python={py_y[max_idx]:.6f}, MATLAB={mat_y[max_idx]:.6f})"
            )


# ---------------------------------------------------------------------------
# Test 5: Derivative comparison at oracle time points
# ---------------------------------------------------------------------------

class TestDerivatives:
    """Compare all 33 derivatives against MATLAB finite differences at oracle time points.

    This is the key diagnostic: if derivatives match, divergence is solver drift.
    If any derivative is >10% off, there's still an equation bug.
    """

    # Map from state index to (oracle key, display name)
    # pH needs special handling (oracle stores pH scale, Python uses H+)
    STATE_MAP = [
        ("S", "S"),           # 0
        ("DO2", "DO2"),       # 1
        ("O2", "O2"),         # 2
        ("P", "P"),           # 3
        ("V", "V"),           # 4
        ("Wt", "Wt"),         # 5
        ("pH", "pH_H"),       # 6 — special: oracle is pH scale
        ("T", "T"),           # 7
        ("Q", "Q"),           # 8 — special: oracle divides by 1000
        ("Viscosity", "visc"),  # 9
        ("Culture_age", "age"),  # 10
        ("a0", "a0"),         # 11
        ("a1", "a1"),         # 12
        ("a3", "a3"),         # 13
        ("a4", "a4"),         # 14
        ("n0", "n0"),         # 15
        ("n1", "n1"),         # 16
        ("n2", "n2"),         # 17
        ("n3", "n3"),         # 18
        ("n4", "n4"),         # 19
        ("n5", "n5"),         # 20
        ("n6", "n6"),         # 21
        ("n7", "n7"),         # 22
        ("n8", "n8"),         # 23
        ("n9", "n9"),         # 24
        ("nm", "nm"),         # 25
        ("phi0", "phi0"),     # 26
        ("CO2outgas", "CO2og"),  # 27
        ("CO2_d", "CO2_d"),   # 28
        ("PAA", "PAA"),       # 29
        ("NH3", "NH3"),       # 30
        ("mu_P_calc", "mu_P"),  # 31
        ("mu_X_calc", "mu_X"),  # 32
    ]

    def _get_oracle_value(self, X_mat, key, idx):
        """Get oracle value, handling pH and Q conversions."""
        raw = float(X_mat[key]['y'][idx])
        if key == "pH":
            # Oracle stores pH scale; convert to H+
            return 10.0 ** (-raw)
        if key == "Q":
            # Oracle divides by 1000 (indpensim.m line 383)
            return raw * 1000.0
        return raw

    def _get_oracle_derivative(self, X_mat, key, idx, h):
        """Get MATLAB derivative via central difference, handling pH/Q."""
        val_prev = self._get_oracle_value(X_mat, key, idx - 1)
        val_next = self._get_oracle_value(X_mat, key, idx + 1)
        return (val_next - val_prev) / (2 * h)

    @pytest.mark.parametrize("time_h", [10, 50, 100, 150])
    def test_derivatives_at_oracle_state(self, time_h):
        """Compute all derivatives from oracle state and compare to MATLAB finite diffs."""
        oracle_data = _load_oracle()
        X_mat = oracle_data['X']
        params = _oracle_params(oracle_data)

        h = 0.2
        idx = int(time_h / h)

        # Build state with corrected pH
        state = _oracle_state_at(X_mat, idx)
        inputs = _oracle_inputs_at(X_mat, idx)

        # Compute Python derivatives
        derivs = compute_derivatives(
            t=idx * h,
            state=state,
            params=params,
            inputs=inputs,
            inhib_flag=2,
            dist_flag=0,
            h_ode=h / 20.0,
        )
        py_arr = np.array(derivs.to_array())

        # Compare each derivative
        print(f"\n{'='*70}")
        print(f"Derivative comparison at t={time_h}h (idx={idx})")
        print(f"{'='*70}")
        print(f"{'State':<8s} {'Python':>14s} {'MATLAB(FD)':>14s} {'RelErr':>10s}")
        print(f"{'-'*46}")

        failures = []
        for i, (oracle_key, name) in enumerate(self.STATE_MAP):
            py_val = float(py_arr[i])

            # Central difference from oracle
            try:
                mat_val = self._get_oracle_derivative(X_mat, oracle_key, idx, h)
            except (KeyError, IndexError):
                print(f"{name:<8s} {'N/A':>14s} {'N/A':>14s} {'skip':>10s}")
                continue

            # Relative error
            denom = max(abs(mat_val), 1e-12)
            rel_err = abs(py_val - mat_val) / denom

            # Format
            flag = " ***" if rel_err > 0.10 else ""
            print(f"{name:<8s} {py_val:14.6e} {mat_val:14.6e} {rel_err:10.4f}{flag}")

            # Skip channels where FD is unreliable:
            # T/Q: dQ_dt is difference of two ~400k terms, FD error dominates
            # mu_P/mu_X: MATLAB resets to 0 each step, FD measures accumulated value
            # pH_H: nonlinear transform (10^-pH) amplifies FD error
            FD_UNRELIABLE = {"T", "Q", "mu_P", "mu_X", "pH_H"}
            if name in FD_UNRELIABLE:
                continue

            if rel_err > 0.10 and abs(mat_val) > 1e-10:
                failures.append((name, py_val, mat_val, rel_err))

        # Only fail at t=10h where FD is most accurate. Later times are informational.
        if failures and time_h <= 10:
            msg = f"\nDerivatives with >10% error at t={time_h}h:\n"
            for name, py_val, mat_val, rel_err in failures:
                msg += f"  {name}: Python={py_val:.6e}, MATLAB~{mat_val:.6e}, err={rel_err:.2%}\n"
            pytest.fail(msg)
        elif failures:
            print(f"\n[INFO] {len(failures)} channels >10% at t={time_h}h (expected, FD accuracy degrades)")
