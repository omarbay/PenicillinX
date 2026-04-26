"""Verify MATLAB fault time windows match fctrl_indpensim.m exactly.

MATLAB fault types (from fctrl_indpensim.m lines 330-410):
  Fault 1: Fg=20 for k in [100,120] and [500,550]
  Fault 2: pressure=2 for k in [500,520] and [1000,1200]
  Fault 3: Fs=2 for k in [100,150]; Fs=20 for k in [380,460] and [1000,1070]
  Fault 4: Fb=5 for k in [400,420]; Fb=10 for k in [700,800]
  Fault 5: Fc=2 for k in [350,450]; Fc=10 for k in [1200,1350]

All windows are INCLUSIVE on both ends (MATLAB uses >= start && <= end).
"""
import pytest
from penicillin_gym.sim.control.faults import apply_faults, FaultApplicationResult

# Nominal actuator values (passed as inputs; faults override specific ones)
NOM_FS = 50.0
NOM_FG = 60.0
NOM_FC = 200.0
NOM_FB = 0.0
NOM_PRESSURE = 1.0


def _call(fault_type: int, k: int) -> FaultApplicationResult:
    """Helper: call apply_faults with nominal inputs at step k."""
    return apply_faults(k, fault_type, NOM_FG, NOM_PRESSURE, NOM_FS, NOM_FB, NOM_FC)


# ---------------------------------------------------------------------------
# Fault 1 — Fg stuck at 20.0
# Windows: [100, 120] and [500, 550]
# ---------------------------------------------------------------------------

class TestFault1:
    FT = 1
    FG_STUCK = 20.0

    # Window 1: [100, 120]
    @pytest.mark.parametrize("k", [100, 110, 120])
    def test_window1_active(self, k):
        r = _call(self.FT, k)
        assert r.fg == self.FG_STUCK, f"Fault 1 Fg should be {self.FG_STUCK} at k={k}"
        assert r.any_active

    @pytest.mark.parametrize("k", [99, 121])
    def test_window1_inactive(self, k):
        r = _call(self.FT, k)
        assert r.fg == NOM_FG, f"Fault 1 Fg should be nominal at k={k}"

    # Window 2: [500, 550]
    @pytest.mark.parametrize("k", [500, 525, 550])
    def test_window2_active(self, k):
        r = _call(self.FT, k)
        assert r.fg == self.FG_STUCK, f"Fault 1 Fg should be {self.FG_STUCK} at k={k}"
        assert r.any_active

    @pytest.mark.parametrize("k", [499, 551])
    def test_window2_inactive(self, k):
        r = _call(self.FT, k)
        assert r.fg == NOM_FG, f"Fault 1 Fg should be nominal at k={k}"

    def test_non_fault_fields_unchanged(self):
        r = _call(self.FT, 100)
        assert r.pressure == NOM_PRESSURE
        assert r.fs == NOM_FS
        assert r.fb == NOM_FB
        assert r.fc == NOM_FC


# ---------------------------------------------------------------------------
# Fault 2 — pressure stuck at 2.0
# Windows: [500, 520] and [1000, 1200]
# ---------------------------------------------------------------------------

class TestFault2:
    FT = 2
    P_STUCK = 2.0

    # Window 1: [500, 520]
    @pytest.mark.parametrize("k", [500, 510, 520])
    def test_window1_active(self, k):
        r = _call(self.FT, k)
        assert r.pressure == self.P_STUCK, f"Fault 2 pressure should be {self.P_STUCK} at k={k}"
        assert r.any_active

    @pytest.mark.parametrize("k", [499, 521])
    def test_window1_inactive(self, k):
        r = _call(self.FT, k)
        assert r.pressure == NOM_PRESSURE, f"Fault 2 pressure should be nominal at k={k}"

    # Window 2: [1000, 1200]
    @pytest.mark.parametrize("k", [1000, 1100, 1200])
    def test_window2_active(self, k):
        r = _call(self.FT, k)
        assert r.pressure == self.P_STUCK, f"Fault 2 pressure should be {self.P_STUCK} at k={k}"
        assert r.any_active

    @pytest.mark.parametrize("k", [999, 1201])
    def test_window2_inactive(self, k):
        r = _call(self.FT, k)
        assert r.pressure == NOM_PRESSURE, f"Fault 2 pressure should be nominal at k={k}"

    def test_non_fault_fields_unchanged(self):
        r = _call(self.FT, 500)
        assert r.fg == NOM_FG
        assert r.fs == NOM_FS
        assert r.fb == NOM_FB
        assert r.fc == NOM_FC


# ---------------------------------------------------------------------------
# Fault 3 — Fs stuck at 2 or 20
# Windows: [100, 150] Fs=2, [380, 460] Fs=20, [1000, 1070] Fs=20
# ---------------------------------------------------------------------------

class TestFault3:
    FT = 3

    # Window 1: [100, 150] → Fs=2
    @pytest.mark.parametrize("k", [100, 125, 150])
    def test_window1_active(self, k):
        r = _call(self.FT, k)
        assert r.fs == 2.0, f"Fault 3 Fs should be 2.0 at k={k}"
        assert r.any_active

    @pytest.mark.parametrize("k", [99, 151])
    def test_window1_inactive(self, k):
        r = _call(self.FT, k)
        assert r.fs == NOM_FS, f"Fault 3 Fs should be nominal at k={k}"

    # Window 2: [380, 460] → Fs=20
    @pytest.mark.parametrize("k", [380, 420, 460])
    def test_window2_active(self, k):
        r = _call(self.FT, k)
        assert r.fs == 20.0, f"Fault 3 Fs should be 20.0 at k={k}"
        assert r.any_active

    @pytest.mark.parametrize("k", [379, 461])
    def test_window2_inactive(self, k):
        r = _call(self.FT, k)
        assert r.fs == NOM_FS, f"Fault 3 Fs should be nominal at k={k}"

    # Window 3: [1000, 1070] → Fs=20
    @pytest.mark.parametrize("k", [1000, 1035, 1070])
    def test_window3_active(self, k):
        r = _call(self.FT, k)
        assert r.fs == 20.0, f"Fault 3 Fs should be 20.0 at k={k}"
        assert r.any_active

    @pytest.mark.parametrize("k", [999, 1071])
    def test_window3_inactive(self, k):
        r = _call(self.FT, k)
        assert r.fs == NOM_FS, f"Fault 3 Fs should be nominal at k={k}"

    def test_non_fault_fields_unchanged(self):
        r = _call(self.FT, 100)
        assert r.fg == NOM_FG
        assert r.pressure == NOM_PRESSURE
        assert r.fb == NOM_FB
        assert r.fc == NOM_FC


# ---------------------------------------------------------------------------
# Fault 4 — Fb stuck at 5 or 10
# Windows: [400, 420] Fb=5, [700, 800] Fb=10
# ---------------------------------------------------------------------------

class TestFault4:
    FT = 4

    # Window 1: [400, 420] → Fb=5
    @pytest.mark.parametrize("k", [400, 410, 420])
    def test_window1_active(self, k):
        r = _call(self.FT, k)
        assert r.fb == 5.0, f"Fault 4 Fb should be 5.0 at k={k}"
        assert r.any_active

    @pytest.mark.parametrize("k", [399, 421])
    def test_window1_inactive(self, k):
        r = _call(self.FT, k)
        assert r.fb == NOM_FB, f"Fault 4 Fb should be nominal at k={k}"

    # Window 2: [700, 800] → Fb=10
    @pytest.mark.parametrize("k", [700, 750, 800])
    def test_window2_active(self, k):
        r = _call(self.FT, k)
        assert r.fb == 10.0, f"Fault 4 Fb should be 10.0 at k={k}"
        assert r.any_active

    @pytest.mark.parametrize("k", [699, 801])
    def test_window2_inactive(self, k):
        r = _call(self.FT, k)
        assert r.fb == NOM_FB, f"Fault 4 Fb should be nominal at k={k}"

    def test_non_fault_fields_unchanged(self):
        r = _call(self.FT, 400)
        assert r.fg == NOM_FG
        assert r.pressure == NOM_PRESSURE
        assert r.fs == NOM_FS
        assert r.fc == NOM_FC


# ---------------------------------------------------------------------------
# Fault 5 — Fc stuck at 2 or 10
# Windows: [350, 450] Fc=2, [1200, 1350] Fc=10
# ---------------------------------------------------------------------------

class TestFault5:
    FT = 5

    # Window 1: [350, 450] → Fc=2
    @pytest.mark.parametrize("k", [350, 400, 450])
    def test_window1_active(self, k):
        r = _call(self.FT, k)
        assert r.fc == 2.0, f"Fault 5 Fc should be 2.0 at k={k}"
        assert r.any_active

    @pytest.mark.parametrize("k", [349, 451])
    def test_window1_inactive(self, k):
        r = _call(self.FT, k)
        assert r.fc == NOM_FC, f"Fault 5 Fc should be nominal at k={k}"

    # Window 2: [1200, 1350] → Fc=10
    @pytest.mark.parametrize("k", [1200, 1275, 1350])
    def test_window2_active(self, k):
        r = _call(self.FT, k)
        assert r.fc == 10.0, f"Fault 5 Fc should be 10.0 at k={k}"
        assert r.any_active

    @pytest.mark.parametrize("k", [1199, 1351])
    def test_window2_inactive(self, k):
        r = _call(self.FT, k)
        assert r.fc == NOM_FC, f"Fault 5 Fc should be nominal at k={k}"

    def test_non_fault_fields_unchanged(self):
        r = _call(self.FT, 350)
        assert r.fg == NOM_FG
        assert r.pressure == NOM_PRESSURE
        assert r.fs == NOM_FS
        assert r.fb == NOM_FB


# ---------------------------------------------------------------------------
# Fault 0 — no faults: all values pass through unchanged
# ---------------------------------------------------------------------------

class TestFault0:
    def test_no_override(self):
        for k in [1, 100, 500, 1000, 1350]:
            r = _call(0, k)
            assert r.fg == NOM_FG
            assert r.pressure == NOM_PRESSURE
            assert r.fs == NOM_FS
            assert r.fb == NOM_FB
            assert r.fc == NOM_FC
            assert not r.any_active


# ---------------------------------------------------------------------------
# Fault 6 — all of types 1-5 applied simultaneously
# ---------------------------------------------------------------------------

class TestFault6:
    """Fault type 6 activates all fault windows from types 1-5 simultaneously.

    At k=500: fault 1 (Fg=20, window [500,550]) and fault 2 (pressure=2,
    window [500,520]) are both active, while faults 3/4/5 are not in window.
    """
    FT = 6

    def test_k500_fg_and_pressure_overridden(self):
        """At k=500, fault 1 and fault 2 windows are both active."""
        r = _call(self.FT, 500)
        assert r.fg == 20.0, f"Fault 6: Fg should be 20.0 at k=500 (fault-1 window)"
        assert r.pressure == 2.0, f"Fault 6: pressure should be 2.0 at k=500 (fault-2 window)"
        assert r.any_active

    def test_k500_non_active_vars_unchanged(self):
        """At k=500, faults 3/4/5 are not in window so Fs, Fb, Fc unchanged."""
        r = _call(self.FT, 500)
        assert r.fs == NOM_FS, "Fault 6: Fs should be nominal at k=500 (no fault-3 window)"
        assert r.fb == NOM_FB, "Fault 6: Fb should be nominal at k=500 (no fault-4 window)"
        assert r.fc == NOM_FC, "Fault 6: Fc should be nominal at k=500 (no fault-5 window)"

    def test_k400_fc_overridden(self):
        """At k=400, fault 5 window [350,450] is active (Fc=2) and fault 4 window [400,420] is active (Fb=5)."""
        r = _call(self.FT, 400)
        assert r.fc == 2.0, "Fault 6: Fc should be 2.0 at k=400 (fault-5 window)"
        assert r.fb == 5.0, "Fault 6: Fb should be 5.0 at k=400 (fault-4 window)"
        assert r.any_active

    def test_k100_fg_and_fs_overridden(self):
        """At k=100, fault 1 window [100,120] (Fg=20) and fault 3 window [100,150] (Fs=2) both active."""
        r = _call(self.FT, 100)
        assert r.fg == 20.0, "Fault 6: Fg should be 20.0 at k=100 (fault-1 window)"
        assert r.fs == 2.0, "Fault 6: Fs should be 2.0 at k=100 (fault-3 window)"
        assert r.any_active

    def test_outside_all_windows_no_fault(self):
        """At k=200, no fault 1-5 window is active."""
        r = _call(self.FT, 200)
        assert r.fg == NOM_FG
        assert r.pressure == NOM_PRESSURE
        assert r.fs == NOM_FS
        assert r.fb == NOM_FB
        assert r.fc == NOM_FC
        assert not r.any_active

    def test_no_sensor_errors(self):
        """Fault type 6 is actuator-only; sensor errors should be 0."""
        r = _call(self.FT, 500)
        assert r.t_error == 0.0
        assert r.ph_error == 0.0


# ---------------------------------------------------------------------------
# Fault 7 — temperature sensor drift (0 → +0.4 K ramp over k=200-800)
# ---------------------------------------------------------------------------

class TestFault7:
    """Sensor drift: T_error ramps from 0 at k=200 to 0.4 at k=800, holds after."""
    FT = 7
    T_DRIFT_MAX = 0.4
    RAMP_START = 200
    RAMP_END = 800
    RAMP_SPAN = 600.0

    def test_before_ramp_no_error(self):
        """Before k=RAMP_START, T_error is 0."""
        for k in [0, 100, 200]:
            r = _call(self.FT, k)
            assert r.t_error == 0.0, f"Fault 7: T_error should be 0.0 at k={k}"
            assert not r.any_active

    def test_during_ramp_partial_error(self):
        """During ramp, T_error is > 0 and < T_DRIFT_MAX."""
        k = 500  # midpoint of ramp
        r = _call(self.FT, k)
        expected = self.T_DRIFT_MAX * (k - self.RAMP_START) / self.RAMP_SPAN
        assert r.t_error == pytest.approx(expected), f"Fault 7: T_error mismatch at k={k}"
        assert r.t_error > 0.0
        assert r.t_error < self.T_DRIFT_MAX
        assert r.any_active

    def test_at_ramp_end_max_error(self):
        """At k=RAMP_END, T_error equals T_DRIFT_MAX."""
        r = _call(self.FT, self.RAMP_END)
        assert r.t_error == pytest.approx(self.T_DRIFT_MAX)
        assert r.any_active

    def test_after_ramp_max_error(self):
        """After k=RAMP_END, T_error holds at T_DRIFT_MAX."""
        for k in [801, 1000, 1400]:
            r = _call(self.FT, k)
            assert r.t_error == pytest.approx(self.T_DRIFT_MAX), f"Fault 7: T_error should be max at k={k}"
            assert r.any_active

    def test_no_actuator_overrides(self):
        """Fault 7 only affects sensor; actuator values pass through unchanged."""
        r = _call(self.FT, 500)
        assert r.fg == NOM_FG
        assert r.pressure == NOM_PRESSURE
        assert r.fs == NOM_FS
        assert r.fb == NOM_FB
        assert r.fc == NOM_FC

    def test_ph_error_zero(self):
        """Fault 7 should not affect pH sensor."""
        r = _call(self.FT, 500)
        assert r.ph_error == 0.0


# ---------------------------------------------------------------------------
# Fault 8 — pH sensor drift (0 → +0.1 ramp over k=200-800)
# ---------------------------------------------------------------------------

class TestFault8:
    """Sensor drift: pH_error ramps from 0 at k=200 to 0.1 at k=800, holds after."""
    FT = 8
    PH_DRIFT_MAX = 0.1
    RAMP_START = 200
    RAMP_END = 800
    RAMP_SPAN = 600.0

    def test_before_ramp_no_error(self):
        """Before k=RAMP_START, pH_error is 0."""
        for k in [0, 100, 200]:
            r = _call(self.FT, k)
            assert r.ph_error == 0.0, f"Fault 8: pH_error should be 0.0 at k={k}"
            assert not r.any_active

    def test_during_ramp_partial_error(self):
        """During ramp, pH_error is > 0 and < PH_DRIFT_MAX."""
        k = 500  # midpoint of ramp
        r = _call(self.FT, k)
        expected = self.PH_DRIFT_MAX * (k - self.RAMP_START) / self.RAMP_SPAN
        assert r.ph_error == pytest.approx(expected), f"Fault 8: pH_error mismatch at k={k}"
        assert r.ph_error > 0.0
        assert r.ph_error < self.PH_DRIFT_MAX
        assert r.any_active

    def test_at_ramp_end_max_error(self):
        """At k=RAMP_END, pH_error equals PH_DRIFT_MAX."""
        r = _call(self.FT, self.RAMP_END)
        assert r.ph_error == pytest.approx(self.PH_DRIFT_MAX)
        assert r.any_active

    def test_after_ramp_max_error(self):
        """After k=RAMP_END, pH_error holds at PH_DRIFT_MAX."""
        for k in [801, 1000, 1400]:
            r = _call(self.FT, k)
            assert r.ph_error == pytest.approx(self.PH_DRIFT_MAX), f"Fault 8: pH_error should be max at k={k}"
            assert r.any_active

    def test_no_actuator_overrides(self):
        """Fault 8 only affects sensor; actuator values pass through unchanged."""
        r = _call(self.FT, 500)
        assert r.fg == NOM_FG
        assert r.pressure == NOM_PRESSURE
        assert r.fs == NOM_FS
        assert r.fb == NOM_FB
        assert r.fc == NOM_FC

    def test_t_error_zero(self):
        """Fault 8 should not affect temperature sensor."""
        r = _call(self.FT, 500)
        assert r.t_error == 0.0
