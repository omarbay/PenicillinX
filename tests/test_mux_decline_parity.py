"""MATLAB parity tests for mu_X decline protection.

Reference: IndPenSim_V2.01/indpensim.m lines 182-201 (extracted from
git commit 4aea468):

    if Ctrl_flags.Inhib ==1 || Ctrl_flags.Inhib ==2
      if k > 65
          a1 =  diff((X.mu_X_calc.y((k-65:k-1),1)));
          a2 = a1<0;
          if sum(a2) >= 63
              p(2) = X.mu_X_calc.y(k-1).*5;
          end
      end
    end

`p(2)` is `mux_max` (Parameter_list.m:5). `X.mu_X_calc.y(k-1)` is the
most-recent past mu_X value. The block is gated by Inhib in {1, 2}.
"""
from __future__ import annotations

import numpy as np
import pytest

from penicillin_gym.sim.api import _apply_mux_decline_protection
from penicillin_gym.sim.constants import (
    MUX_HISTORY_LENGTH,
    MUX_REDUCTION_STEP_THRESHOLD,
)


DEFAULT_MUX_MAX = 0.41


def _monotonic_decline(n: int = MUX_HISTORY_LENGTH) -> np.ndarray:
    """66-element strictly-decreasing array; all 65 diffs are negative."""
    return np.linspace(0.5, 0.005, n)


class TestInhibGate:
    """MATLAB only applies the kick when Ctrl_flags.Inhib in {1, 2}."""

    def test_inhib_zero_skips_kick(self):
        hist = _monotonic_decline()
        out = _apply_mux_decline_protection(
            muX_hist=hist, mux_max_default=DEFAULT_MUX_MAX,
            k=MUX_REDUCTION_STEP_THRESHOLD + 1, inhib_flag=0,
        )
        assert out == DEFAULT_MUX_MAX, \
            "Inhib=0 must skip the kick (matches MATLAB indpensim.m:182)"

    @pytest.mark.parametrize("inhib", [1, 2])
    def test_inhib_one_or_two_applies_kick(self, inhib):
        hist = _monotonic_decline()
        out = _apply_mux_decline_protection(
            muX_hist=hist, mux_max_default=DEFAULT_MUX_MAX,
            k=MUX_REDUCTION_STEP_THRESHOLD + 1, inhib_flag=inhib,
        )
        assert out != DEFAULT_MUX_MAX, "Inhib in {1,2} must apply the kick"


class TestOffByOne:
    """MATLAB uses X.mu_X_calc.y(k-1) — the most-recent past value."""

    def test_uses_most_recent_value(self):
        hist = _monotonic_decline()
        out = _apply_mux_decline_protection(
            muX_hist=hist, mux_max_default=DEFAULT_MUX_MAX,
            k=MUX_REDUCTION_STEP_THRESHOLD + 1, inhib_flag=2,
        )
        # MATLAB: p(2) = X.mu_X_calc.y(k-1) * 5  → muX_hist[-1] * 5
        # Buggy port used muX_hist[-2] * 5 (one step too old)
        expected = float(hist[-1]) * 5.0
        assert out == pytest.approx(expected), \
            "Must use muX_hist[-1] (newest), matching MATLAB X.mu_X_calc.y(k-1)"

    def test_distinguishes_last_two_values(self):
        """Concrete check: if hist[-1] != hist[-2], the kick uses [-1]."""
        hist = _monotonic_decline().copy()
        # Force a known gap: [-1] is much smaller than [-2]
        hist[-2] = 0.10
        hist[-1] = 0.001
        # Diffs remain mostly negative (still triggers threshold)
        out = _apply_mux_decline_protection(
            muX_hist=hist, mux_max_default=DEFAULT_MUX_MAX,
            k=MUX_REDUCTION_STEP_THRESHOLD + 1, inhib_flag=2,
        )
        assert out == pytest.approx(0.001 * 5.0), \
            "Kick must use hist[-1]=0.001, not hist[-2]=0.10"


class TestThresholdGates:
    """Existing trigger gates must still hold."""

    def test_below_step_threshold_skips(self):
        out = _apply_mux_decline_protection(
            muX_hist=_monotonic_decline(),
            mux_max_default=DEFAULT_MUX_MAX,
            k=MUX_REDUCTION_STEP_THRESHOLD,  # not strictly greater
            inhib_flag=2,
        )
        assert out == DEFAULT_MUX_MAX

    def test_few_declining_diffs_skips(self):
        # Mostly increasing → fewer than 63 negative diffs
        hist = np.linspace(0.005, 0.5, MUX_HISTORY_LENGTH)
        out = _apply_mux_decline_protection(
            muX_hist=hist, mux_max_default=DEFAULT_MUX_MAX,
            k=MUX_REDUCTION_STEP_THRESHOLD + 1, inhib_flag=2,
        )
        assert out == DEFAULT_MUX_MAX
