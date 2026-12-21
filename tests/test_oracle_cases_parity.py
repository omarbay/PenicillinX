"""Trajectory parity against the per-case MATLAB references.

tests/oracle_cases holds MATLAB runs for faults 1-5 and two inhibition
modes, produced by scripts/matlab_oracle_cases.m. Until now nothing read
them: test_fault_parity.py checks only that the fault *windows* fire at the
right sample, never that the resulting trajectory matches, and test_oracle.py
covers the single no-fault case. These are the trajectory checks.

Tolerances mirror test_oracle.py: 3 % for state channels, which is the drift
between two different adaptive solvers over 230 h. Control outputs are not
compared, for the deadband-switching reason documented in test_oracle.py.
"""

from pathlib import Path

import numpy as np
import pytest

from oracle_loader import ORACLE_CASES_DIR, load_case
from precision_tol import in_float32
from penicillin_gym.sim.core.types import StateIndex
from penicillin_gym.sim.simulation import indpensim

RTOL = 3e-2
ATOL = 1e-2

#: Channels that carry the physics. Control outputs are excluded.
STATE_CHANNELS = (
    "S", "P", "X", "V", "DO2", "pH", "T", "O2", "CO2outgas",
    "NH3", "a0", "a1", "a3", "a4",
)

#: float32 bounds, as a fraction of each channel's own scale.
#:
#: A plain relative tolerance is useless here: substrate runs down to near
#: zero at depletion, so a 0.15 absolute difference reads as 98 % relative
#: while being 0.29 % of the channel's range. Scaling by the range gives a
#: bound that means the same thing everywhere on the trajectory.
#:
#: Each value is roughly three times the measured worst case over all seven
#: cases (measured / bound):
#:
#:   S 0.29 % / 1 %      P 0.30 % / 1 %     X 0.055 % / 0.2 %
#:   V 0.020 % / 0.1 %   DO2 9.0 % / 25 %   pH 0.51 % / 2 %
#:   T 0.22 % / 1 %      O2 1.38 % / 5 %    CO2outgas 0.058 % / 0.2 %
#:   NH3 0.15 % / 0.5 %  a0 0.24 % / 1 %    a1 0.10 % / 0.5 %
#:   a3 0.10 % / 0.5 %   a4 0.053 % / 0.2 %
#:
#: DO2 is the outlier by a wide margin, and for a structural reason rather
#: than accumulated error: it crosses the `DO2 < 2 -> 1` hard clamp in
#: indpensim.m, so the two precisions can land on opposite sides of a
#: discontinuity. That is the same boundary-crossing effect documented for
#: the control channels in test_oracle.py, not a difference in the physics.
_F32_SCALE_TOL = {
    "S": 0.01, "P": 0.01, "X": 0.002, "V": 0.001, "DO2": 0.25,
    "pH": 0.02, "T": 0.01, "O2": 0.05, "CO2outgas": 0.002,
    "NH3": 0.005, "a0": 0.01, "a1": 0.005, "a3": 0.005, "a4": 0.002,
}


def _tolerances(channel, ref):
    """float64 keeps the test_oracle bounds; float32 uses the table above."""
    if not in_float32():
        return RTOL, ATOL
    scale = max(float(np.abs(ref).max()), 1e-12)
    return 0.0, _F32_SCALE_TOL[channel] * scale

CASES = sorted(p.name for p in ORACLE_CASES_DIR.glob("*.mat"))


def _ids(name):
    return name.replace(".mat", "")


@pytest.fixture(scope="module")
def _runs():
    """Run each case once; the comparisons below are cheap, the solve is not."""
    out = {}
    for name in CASES:
        x0, params, cf, dist, X_ref = load_case(ORACLE_CASES_DIR / name)
        result = indpensim(
            x0=x0, h=0.2, T=230.0, params=params,
            ctrl_flags=cf, disturbances=dist, solver="dopri5",
        )
        out[name] = (result, X_ref)
    return out


@pytest.mark.skipif(not CASES, reason="oracle_cases/*.mat not present")
@pytest.mark.parametrize("name", CASES, ids=_ids)
def test_state_channels_match_matlab(name, _runs):
    result, X_ref = _runs[name]
    for ch in STATE_CHANNELS:
        ours = np.asarray(getattr(result, ch).y).ravel()
        ref = np.asarray(X_ref[ch]["y"]).ravel()
        assert len(ours) == len(ref), f"{name}/{ch}: length mismatch"
        rtol, atol = _tolerances(ch, ref)
        np.testing.assert_allclose(
            ours, ref, rtol=rtol, atol=atol,
            err_msg=f"{name}: channel {ch} diverges from MATLAB",
        )


@pytest.mark.skipif(not CASES, reason="oracle_cases/*.mat not present")
@pytest.mark.parametrize("name", CASES, ids=_ids)
def test_growth_rate_zero_structure_matches_matlab(name, _runs):
    """mu_X_calc must be allowed to reach zero exactly where MATLAB does.

    This is the regression guard for the state clamp. With the floor applied
    to all 33 states the count on our side is 0 for every case, while MATLAB
    reports 327 to 465 zeros in the fault runs.
    """
    result, X_ref = _runs[name]
    ours = np.asarray(result.mu_X_calc.y).ravel()
    ref = np.asarray(X_ref["mu_X_calc"]["y"]).ravel()

    n_ours = int((ours <= 0.0).sum())
    n_ref = int((ref <= 0.0).sum())

    if n_ref == 0:
        assert n_ours == 0, (
            f"{name}: MATLAB never reaches zero growth but we do "
            f"({n_ours} samples)"
        )
        return

    # Allow a little slack: the transition into zero growth is a boundary
    # crossing, and the solvers reach it at slightly different sub-steps.
    # float32 moves the crossing further (measured worst case: 472 against
    # MATLAB's 465 on fault1). The clamp bug was a difference of hundreds.
    slack = 15 if in_float32() else 2
    assert abs(n_ours - n_ref) <= slack, (
        f"{name}: mu_X_calc reaches zero in {n_ours} samples against "
        f"MATLAB's {n_ref}"
    )
