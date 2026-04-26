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
