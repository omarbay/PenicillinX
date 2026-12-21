"""Verify pid_controller matches MATLAB PIDSimple3.m formula at MATLAB gain values.

Source: matlab_reference/PIDSimple3.m
Gains:  matlab_reference/fctrl_indpensim.m

MATLAB formula:
  P = ek - ek1
  I = ek * h / Ti          (if Ti > 1e-7, else 0)
  D = -Td/h * (yk - 2*yk1 + yk2)  (if Td > 0.001, else 0)
  u = clip(uk1 + Kp*(P + I + D), u_min, u_max)
"""

import numpy as np
import pytest
from penicillin_gym.sim.control.pid import pid_controller


H = 0.2   # MATLAB sampling period [h]


from precision_tol import rtol as _rtol


def matlab_pid(uk1, ek, ek1, yk, yk1, yk2, u_min, u_max, Kp, Ti, Td, h):
    """Reference implementation of MATLAB PIDSimple3.m (lines 33-47)."""
    P = ek - ek1
    I = ek * h / Ti if Ti > 1e-7 else 0.0
    D = -Td / h * (yk - 2 * yk1 + yk2) if Td > 0.001 else 0.0
    u = uk1 + Kp * (P + I + D)
    return float(np.clip(u, u_min, u_max))


def check_pid(uk1, ek, ek1, yk, yk1, yk2, u_min, u_max, Kp, Ti, Td, h):
    expected = matlab_pid(uk1, ek, ek1, yk, yk1, yk2, u_min, u_max, Kp, Ti, Td, h)
    got = float(pid_controller(uk1, ek, ek1, yk, yk1, yk2, u_min, u_max, Kp, Ti, Td, h))
    assert got == pytest.approx(expected, rel=_rtol(1e-9, 5e-7)), (
        f"JAX={got} vs MATLAB={expected} (delta={abs(got-expected):.3e})"
    )


class TestPHBasePIDParity:
    """pH base controller: Kp=8e-2, Ti=4e-5, Td=8, u_min=0, u_max=225."""
    KP, TI, TD = 8e-2, 4.0e-5, 8.0
    UMIN, UMAX = 0.0, 225.0

    def test_steady_integral_windup(self):
        """Constant error, tiny Ti → integral dominates."""
        check_pid(100.0, 0.1, 0.1, 6.8, 6.8, 6.8,
                  self.UMIN, self.UMAX, self.KP, self.TI, self.TD, H)

    def test_proportional_kick(self):
        """Error changes → P + I + D all contribute."""
        check_pid(5.0, 0.2, 0.1, 6.7, 6.8, 6.8,
                  self.UMIN, self.UMAX, self.KP, self.TI, self.TD, H)

    def test_saturation_at_umax(self):
        """Very large integral winds output beyond u_max → clamp at 225."""
        check_pid(200.0, 0.5, 0.0, 6.5, 6.8, 6.8,
                  self.UMIN, self.UMAX, self.KP, self.TI, self.TD, H)


class TestPHAcidPIDParity:
    """pH acid controller: Kp=8e-2, Ti=12.5, Td=0.125, u_min=0, u_max=225."""
    KP, TI, TD = 8e-2, 12.5, 0.125
    UMIN, UMAX = 0.0, 225.0

    def test_derivative_on_pv(self):
        """Derivative on PV avoids kick on setpoint change."""
        check_pid(1.0, -0.1, -0.1, 6.6, 6.65, 6.7,
                  self.UMIN, self.UMAX, self.KP, self.TI, self.TD, H)

    def test_zero_error_holds(self):
        """Zero error → u unchanged (no P or D, no I)."""
        check_pid(2.0, 0.0, 0.0, 6.5, 6.5, 6.5,
                  self.UMIN, self.UMAX, self.KP, self.TI, self.TD, H)

    def test_clamp_at_umin(self):
        """Output pushed below u_min=0 → clamped at 0."""
        check_pid(0.1, -0.5, -0.4, 6.8, 6.7, 6.6,
                  self.UMIN, self.UMAX, self.KP, self.TI, self.TD, H)


class TestTemperatureCoolingPIDParity:
    """T cooling: Kp=-300, Ti=1.6, Td=0.005, u_min=0, u_max=1500."""
    KP, TI, TD = -300.0, 1.6, 0.005
    UMIN, UMAX = 0.0, 1500.0

    def test_negative_gain_increases_fc(self):
        """Negative Kp + negative error (too hot) → Fc increases."""
        check_pid(200.0, -2.0, -1.0, 299.0, 298.5, 298.0,
                  self.UMIN, self.UMAX, self.KP, self.TI, self.TD, H)

    def test_positive_error_decreases_fc(self):
        """Positive error (too cold) → Fc decreases."""
        check_pid(200.0, 0.5, 0.3, 297.0, 297.2, 297.4,
                  self.UMIN, self.UMAX, self.KP, self.TI, self.TD, H)

    def test_clamp_at_umax(self):
        check_pid(1490.0, -5.0, 0.0, 300.0, 298.0, 296.0,
                  self.UMIN, self.UMAX, self.KP, self.TI, self.TD, H)


class TestPAAPIParity:
    """PAA PI: Kp=0.1, Ti=0.5, Td=0 (disabled since 0 <= 0.001), u_min=0, u_max=150."""
    KP, TI, TD = 0.1, 0.5, 0.0
    UMIN, UMAX = 0.0, 150.0

    def test_pure_pi_no_derivative(self):
        """Td=0 ≤ 0.001 → D disabled; pure PI behaviour."""
        check_pid(5.0, 50.0, 40.0, 1150.0, 1100.0, 1050.0,
                  self.UMIN, self.UMAX, self.KP, self.TI, self.TD, H)

    def test_clamp_at_umin(self):
        """Negative error pushes output below 0 → clamp at 0."""
        check_pid(0.1, -500.0, -400.0, 1700.0, 1650.0, 1600.0,
                  self.UMIN, self.UMAX, self.KP, self.TI, self.TD, H)

    def test_clamp_at_umax(self):
        """Large positive error pushes output above 150 → clamp at 150."""
        check_pid(140.0, 300.0, 0.0, 900.0, 950.0, 1000.0,
                  self.UMIN, self.UMAX, self.KP, self.TI, self.TD, H)
