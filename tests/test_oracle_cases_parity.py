"""Trajectory parity against the per-case MATLAB references.

IndPenSim_V2.01/oracle_cases holds MATLAB runs for faults 1-5 and two
inhibition modes, produced by oracle_runner_cases.m. Until now nothing read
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
from penicillin_gym.sim.core.types import StateIndex
from penicillin_gym.sim.simulation import indpensim

RTOL = 3e-2
ATOL = 1e-2

#: Channels that carry the physics. Control outputs are excluded.
STATE_CHANNELS = (
    "S", "P", "X", "V", "DO2", "pH", "T", "O2", "CO2outgas",
    "NH3", "a0", "a1", "a3", "a4",
)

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
        np.testing.assert_allclose(
            ours, ref, rtol=RTOL, atol=ATOL,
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

    # Allow a couple of samples of slack: the transition into zero growth is
    # a boundary crossing, and the two solvers reach it at slightly different
    # sub-steps. The clamp bug is a difference of hundreds, not of two.
    assert abs(n_ours - n_ref) <= 2, (
        f"{name}: mu_X_calc reaches zero in {n_ours} samples against "
        f"MATLAB's {n_ref}"
    )
