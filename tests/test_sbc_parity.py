"""Test SBC recipe tables against MATLAB fctrl_indpensim.m source.

All recipe tables are ported from MATLAB lines 178-280. Each test class
verifies that the JAX SBCRecipes exactly matches the MATLAB arrays:
  1. Breakpoint count
  2. Breakpoint values (Recipe_X array)
  3. Setpoint values (Recipe_X_sp array)

The lookup logic is tested separately with staircase tests.
"""

import pytest
from penicillin_gym.sim.control.sbc import (
    SBCRecipes,
    get_setpoint_from_recipe,
    get_fs_setpoint,
    get_fg_setpoint,
    get_foil_setpoint,
    get_pressure_setpoint,
    get_discharge_setpoint,
    get_fw_setpoint,
    get_fpaa_setpoint,
    DEFAULT_RECIPES,
)


class TestFsRecipe:
    """Test Fs (substrate feed rate) recipe.

    From MATLAB fctrl_indpensim.m lines 178-180:
    Recipe_Fs    = [15 60 80 100 120 140 160 180 200 220 240 260 280 300 320 340 360 380 400 800 1750]
    Recipe_Fs_sp = [8  15 30 75  150 30  37  43  47  51  57  61  65  72  76  80  84  90  116 90 80]
    """

    MATLAB_Fs_breakpoints = [15, 60, 80, 100, 120, 140, 160, 180, 200, 220, 240, 260, 280, 300, 320, 340, 360, 380, 400, 800, 1750]
    MATLAB_Fs_setpoints = [8, 15, 30, 75, 150, 30, 37, 43, 47, 51, 57, 61, 65, 72, 76, 80, 84, 90, 116, 90, 80]

    def test_fs_breakpoint_count(self):
        """Verify Fs has 21 breakpoints."""
        assert len(DEFAULT_RECIPES.Fs) == len(self.MATLAB_Fs_breakpoints)

    def test_fs_breakpoints_match(self):
        """Verify Fs breakpoints match MATLAB exactly."""
        jax_breakpoints = sorted(DEFAULT_RECIPES.Fs.keys())
        assert jax_breakpoints == self.MATLAB_Fs_breakpoints

    def test_fs_setpoints_match(self):
        """Verify Fs setpoints match MATLAB at each breakpoint."""
        for breakpoint, setpoint in zip(self.MATLAB_Fs_breakpoints, self.MATLAB_Fs_setpoints):
            assert DEFAULT_RECIPES.Fs[breakpoint] == setpoint


class TestFgRecipe:
    """Test Fg (aeration rate) recipe.

    From MATLAB fctrl_indpensim.m lines 231-232:
    Recipe_Fg    = [40 100 200 450 1000 1250 1750]
    Recipe_Fg_sp = [30  42  55  60   75   65   60]
    """

    MATLAB_Fg_breakpoints = [40, 100, 200, 450, 1000, 1250, 1750]
    MATLAB_Fg_setpoints = [30, 42, 55, 60, 75, 65, 60]

    def test_fg_breakpoint_count(self):
        """Verify Fg has 7 breakpoints."""
        assert len(DEFAULT_RECIPES.Fg) == len(self.MATLAB_Fg_breakpoints)

    def test_fg_breakpoints_match(self):
        """Verify Fg breakpoints match MATLAB exactly."""
        jax_breakpoints = sorted(DEFAULT_RECIPES.Fg.keys())
        assert jax_breakpoints == self.MATLAB_Fg_breakpoints

    def test_fg_setpoints_match(self):
        """Verify Fg setpoints match MATLAB at each breakpoint."""
        for breakpoint, setpoint in zip(self.MATLAB_Fg_breakpoints, self.MATLAB_Fg_setpoints):
            assert DEFAULT_RECIPES.Fg[breakpoint] == setpoint


class TestFoilRecipe:
    """Test Foil (oil feed rate) recipe.

    From MATLAB fctrl_indpensim.m lines 219-220:
    Recipe_Foil    = [20 80 280 300 320 340 360 380 400 1750]
    Recipe_Foil_sp = [22 30 35  34  33  32  31  30  29 23]
    """

    MATLAB_Foil_breakpoints = [20, 80, 280, 300, 320, 340, 360, 380, 400, 1750]
    MATLAB_Foil_setpoints = [22, 30, 35, 34, 33, 32, 31, 30, 29, 23]

    def test_foil_breakpoint_count(self):
        """Verify Foil has 10 breakpoints."""
        assert len(DEFAULT_RECIPES.Foil) == len(self.MATLAB_Foil_breakpoints)

    def test_foil_breakpoints_match(self):
        """Verify Foil breakpoints match MATLAB exactly."""
        jax_breakpoints = sorted(DEFAULT_RECIPES.Foil.keys())
        assert jax_breakpoints == self.MATLAB_Foil_breakpoints

    def test_foil_setpoints_match(self):
        """Verify Foil setpoints match MATLAB at each breakpoint."""
        for breakpoint, setpoint in zip(self.MATLAB_Foil_breakpoints, self.MATLAB_Foil_setpoints):
            assert DEFAULT_RECIPES.Foil[breakpoint] == setpoint


class TestPressureRecipe:
    """Test pressure (vessel pressure) recipe.

    From MATLAB fctrl_indpensim.m lines 243-244:
    Recipe_pres    = [62.5 125 150 200 500 750 1000 1750]
    Recipe_pres_sp = [0.6  0.7 0.8 0.9 1.1  1   0.9  0.9]
    """

    MATLAB_pressure_breakpoints = [62.5, 125, 150, 200, 500, 750, 1000, 1750]
    MATLAB_pressure_setpoints = [0.6, 0.7, 0.8, 0.9, 1.1, 1.0, 0.9, 0.9]

    def test_pressure_breakpoint_count(self):
        """Verify pressure has 8 breakpoints."""
        assert len(DEFAULT_RECIPES.pressure) == len(self.MATLAB_pressure_breakpoints)

    def test_pressure_breakpoints_match(self):
        """Verify pressure breakpoints match MATLAB exactly."""
        jax_breakpoints = sorted(DEFAULT_RECIPES.pressure.keys())
        assert jax_breakpoints == self.MATLAB_pressure_breakpoints

    def test_pressure_setpoints_match(self):
        """Verify pressure setpoints match MATLAB at each breakpoint."""
        for breakpoint, setpoint in zip(self.MATLAB_pressure_breakpoints, self.MATLAB_pressure_setpoints):
            assert DEFAULT_RECIPES.pressure[breakpoint] == setpoint


class TestFDischargeRecipe:
    """Test F_discharge (intermittent harvesting) recipe.

    From MATLAB fctrl_indpensim.m lines 255-256:
    Recipe_discharge    = [500 510 650 660 750 760 850 860 950 960 1050 1060 1150 1160 1250 1260 1350 1360 1750]
    Recipe_discharge_sp = [0  4000 0  4000 0  4000 0  4000 0  4000  0   4000  0   4000 0    4000  0    4000  0]

    Note: MATLAB uses negative convention (-Recipe_discharge_sp), stored as positive in JAX.
    """

    MATLAB_discharge_breakpoints = [500, 510, 650, 660, 750, 760, 850, 860, 950, 960, 1050, 1060, 1150, 1160, 1250, 1260, 1350, 1360, 1750]
    MATLAB_discharge_setpoints = [0, 4000, 0, 4000, 0, 4000, 0, 4000, 0, 4000, 0, 4000, 0, 4000, 0, 4000, 0, 4000, 0]

    def test_discharge_breakpoint_count(self):
        """Verify F_discharge has 19 breakpoints."""
        assert len(DEFAULT_RECIPES.F_discharge) == len(self.MATLAB_discharge_breakpoints)

    def test_discharge_breakpoints_match(self):
        """Verify F_discharge breakpoints match MATLAB exactly."""
        jax_breakpoints = sorted(DEFAULT_RECIPES.F_discharge.keys())
        assert jax_breakpoints == self.MATLAB_discharge_breakpoints

    def test_discharge_setpoints_match(self):
        """Verify F_discharge setpoints match MATLAB at each breakpoint (stored positive)."""
        for breakpoint, setpoint in zip(self.MATLAB_discharge_breakpoints, self.MATLAB_discharge_setpoints):
            assert DEFAULT_RECIPES.F_discharge[breakpoint] == setpoint


class TestFwRecipe:
    """Test Fw (water injection rate) recipe.

    From MATLAB fctrl_indpensim.m lines 267-268:
    Recipe_water    = [250 375 750 800 850 1000 1250 1350 1750]
    Recipe_water_sp = [0  500 100  0  400 150  250   0   100]
    """

    MATLAB_fw_breakpoints = [250, 375, 750, 800, 850, 1000, 1250, 1350, 1750]
    MATLAB_fw_setpoints = [0, 500, 100, 0, 400, 150, 250, 0, 100]

    def test_fw_breakpoint_count(self):
        """Verify Fw has 9 breakpoints."""
        assert len(DEFAULT_RECIPES.Fw) == len(self.MATLAB_fw_breakpoints)

    def test_fw_breakpoints_match(self):
        """Verify Fw breakpoints match MATLAB exactly."""
        jax_breakpoints = sorted(DEFAULT_RECIPES.Fw.keys())
        assert jax_breakpoints == self.MATLAB_fw_breakpoints

    def test_fw_setpoints_match(self):
        """Verify Fw setpoints match MATLAB at each breakpoint."""
        for breakpoint, setpoint in zip(self.MATLAB_fw_breakpoints, self.MATLAB_fw_setpoints):
            assert DEFAULT_RECIPES.Fw[breakpoint] == setpoint


class TestFpaaRecipe:
    """Test Fpaa (PAA feed rate) recipe.

    From MATLAB fctrl_indpensim.m lines 279-280:
    Recipe_PAA    = [25 200 1000 1500 1750]
    Recipe_PAA_sp = [5  0   10   4    0]
    """

    MATLAB_fpaa_breakpoints = [25, 200, 1000, 1500, 1750]
    MATLAB_fpaa_setpoints = [5, 0, 10, 4, 0]

    def test_fpaa_breakpoint_count(self):
        """Verify Fpaa has 5 breakpoints."""
        assert len(DEFAULT_RECIPES.Fpaa) == len(self.MATLAB_fpaa_breakpoints)

    def test_fpaa_breakpoints_match(self):
        """Verify Fpaa breakpoints match MATLAB exactly."""
        jax_breakpoints = sorted(DEFAULT_RECIPES.Fpaa.keys())
        assert jax_breakpoints == self.MATLAB_fpaa_breakpoints

    def test_fpaa_setpoints_match(self):
        """Verify Fpaa setpoints match MATLAB at each breakpoint."""
        for breakpoint, setpoint in zip(self.MATLAB_fpaa_breakpoints, self.MATLAB_fpaa_setpoints):
            assert DEFAULT_RECIPES.Fpaa[breakpoint] == setpoint


class TestSBCLookupStaircase:
    """Test MATLAB-faithful staircase lookup logic.

    MATLAB fctrl_indpensim.m implements: for each Recipe array, iterate
    in ascending order and pick the first breakpoint where k <= Recipe(SQ).
    """

    def test_fs_before_first_breakpoint(self):
        """k < first breakpoint returns first setpoint."""
        # First breakpoint is 15, setpoint is 8
        assert get_fs_setpoint(1) == 8.0
        assert get_fs_setpoint(14) == 8.0

    def test_fs_at_exact_breakpoint(self):
        """k == breakpoint returns that breakpoint's setpoint."""
        # MATLAB: k <= 15 → Fs = 8
        assert get_fs_setpoint(15) == 8.0

    def test_fs_after_last_breakpoint(self):
        """k > last breakpoint returns last setpoint."""
        # Last breakpoint is 1750 with setpoint 80
        assert get_fs_setpoint(1751) == 80.0

    def test_fpaa_open_window(self):
        """k between two breakpoints returns next breakpoint's setpoint (MATLAB staircase).

        MATLAB: for each breakpoint in order, pick the first where k <= breakpoint.
        """
        # Fpaa breakpoints: [25, 200, 1000, 1500, 1750]
        # Fpaa setpoints:   [5,  0,   10,   4,    0]
        # k=26: First k <= breakpoint is 200, so setpoint is 0
        assert get_fpaa_setpoint(26) == 0.0
        # k=199: First k <= breakpoint is 200, so setpoint is 0
        assert get_fpaa_setpoint(199) == 0.0
        # k=200: First k <= breakpoint is 200, so setpoint is 0
        assert get_fpaa_setpoint(200) == 0.0
        # k=25: First k <= breakpoint is 25, so setpoint is 5
        assert get_fpaa_setpoint(25) == 5.0

    def test_foil_intermediate_steps(self):
        """Verify Foil lookup at various k values."""
        # Foil breakpoints: [20, 80, 280, 300, 320, 340, 360, 380, 400, 1750]
        # Foil setpoints:   [22, 30, 35,  34,  33,  32,  31,  30,  29, 23]
        # MATLAB logic: pick first breakpoint where k <= breakpoint
        assert get_foil_setpoint(19) == 22  # before first, fallback to last (23)? No, first where 19 <= is 20, so 22
        assert get_foil_setpoint(20) == 22  # at first
        assert get_foil_setpoint(79) == 30  # first k <= breakpoint is 80, so setpoint is 30
        assert get_foil_setpoint(80) == 30  # at second
        assert get_foil_setpoint(281) == 34  # first k <= breakpoint is 300, so setpoint is 34
        assert get_foil_setpoint(400) == 29  # at 400
        assert get_foil_setpoint(2000) == 23  # past last, fallback to last

    def test_pressure_boundary_values(self):
        """Verify pressure lookup at MATLAB breakpoints."""
        # pressure breakpoints: [62.5, 125, 150, 200, 500, 750, 1000, 1750]
        # pressure setpoints:   [0.6,  0.7, 0.8, 0.9, 1.1,  1.0,  0.9,  0.9]
        assert get_pressure_setpoint(62.5) == 0.6
        assert get_pressure_setpoint(62.4) == 0.6
        assert get_pressure_setpoint(125) == 0.7
        assert get_pressure_setpoint(750) == 1.0
        assert get_pressure_setpoint(2000) == 0.9

    def test_fg_sweep(self):
        """Sweep through all Fg breakpoints."""
        # Fg breakpoints: [40, 100, 200, 450, 1000, 1250, 1750]
        # Fg setpoints:   [30,  42,  55,  60,   75,   65,   60]
        assert get_fg_setpoint(40) == 30
        assert get_fg_setpoint(100) == 42
        assert get_fg_setpoint(200) == 55
        assert get_fg_setpoint(450) == 60
        assert get_fg_setpoint(1000) == 75
        assert get_fg_setpoint(1250) == 65
        assert get_fg_setpoint(1750) == 60

    def test_discharge_alternating_pattern(self):
        """Verify F_discharge alternating 0/4000 pattern."""
        # Discharge has pattern: 500→0, 510→4000, 650→0, 660→4000, ...
        assert get_discharge_setpoint(500) == -0      # stored positive, negated in getter
        assert get_discharge_setpoint(510) == -4000
        assert get_discharge_setpoint(650) == -0
        assert get_discharge_setpoint(660) == -4000
        assert get_discharge_setpoint(1750) == -0

    def test_fw_zero_values(self):
        """Verify Fw lookup with zero setpoints."""
        # Fw breakpoints: [250, 375, 750, 800, 850, 1000, 1250, 1350, 1750]
        # Fw setpoints:   [0,  500, 100, 0,   400, 150,  250,   0,   100]
        assert get_fw_setpoint(250) == 0
        assert get_fw_setpoint(800) == 0
        assert get_fw_setpoint(1350) == 0
        assert get_fw_setpoint(375) == 500
        assert get_fw_setpoint(1750) == 100
