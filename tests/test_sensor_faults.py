"""Faults 7 and 8 must actually reach the controllers.

Both are sensor drift faults: the measurement the controller reads is
biased, so MATLAB folds the offset into the PID error before the controller
runs (fctrl_indpensim.m:41-45 for pH, :106-110 for temperature)::

    temp_err  = T_sp - X.T.y(k-1)  + T_sensor_error;
    ph_err    = pH_sp - pH(k-1)    + pH_sensor_error;
    ph_err1   =       - pH(k-2)    + pH_sensor_error;   % pH_sp omitted: see step.py

The ramp and the plumbing were already ported -- `T_error` and `pH_error`
were computed per step and carried all the way into `StepInputs.faults` --
but nothing ever read them, so selecting fault 7 or 8 did nothing at all.

There is no MATLAB reference for these two cases: tests/oracle_cases/ holds
faults 1-5 only. scripts/matlab_oracle_cases.m now includes them, and once
it is re-run and the output copied in, test_oracle_cases_parity picks the
files up automatically, since it globs the directory. Until then these tests
pin the behaviour rather than the reference: the ramp shape, the direction
of the response, and the fact that nothing happens before the ramp starts.
"""

import numpy as np
import pytest

from penicillin_gym.sim.api import simulate_batch
from penicillin_gym.sim.constants import (
    FAULT_PH_DRIFT_MAX,
    FAULT_RAMP_END_STEP,
    FAULT_RAMP_SPAN,
    FAULT_RAMP_START_STEP,
    FAULT_T_DRIFT_MAX,
)
from penicillin_gym.sim.control.faults import (
    get_ph_sensor_error,
    get_temperature_sensor_error,
)

SEED = 11
#: Long enough to clear the ramp start at k=200 (t = 40 h) with margin.
BATCH_H = 230.0


# ---------------------------------------------------------------- ramp shape

@pytest.mark.parametrize(
    "fn,max_drift",
    [
        (get_temperature_sensor_error, FAULT_T_DRIFT_MAX),
        (get_ph_sensor_error, FAULT_PH_DRIFT_MAX),
    ],
    ids=["temperature", "ph"],
)
def test_ramp_matches_matlab_interp1(fn, max_drift):
    """MATLAB: interp1([0 200 800 1750], [0 0 max max], k, 'linear').

    That is a clipped linear rise, which is what the port computes.
    """
    for k in (1, 100, FAULT_RAMP_START_STEP, 300, 500,
              FAULT_RAMP_END_STEP, 1000, 1150):
        expected = np.clip(
            max_drift * (k - FAULT_RAMP_START_STEP) / FAULT_RAMP_SPAN,
            0.0,
            max_drift,
        )
        assert fn(k) == pytest.approx(float(expected), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize(
    "fn", [get_temperature_sensor_error, get_ph_sensor_error], ids=["T", "pH"]
)
def test_ramp_is_zero_until_it_starts(fn):
    assert fn(1) == 0.0
    assert fn(FAULT_RAMP_START_STEP) == 0.0


# ------------------------------------------------------------ effect on run

@pytest.fixture(scope="module")
def runs():
    return {
        f: simulate_batch(batch_length=BATCH_H, seed=SEED, faults=f)
        for f in (0, 7, 8)
    }


def _arr(result, channel):
    return np.asarray(getattr(result.data, channel).y).ravel()


def test_fault7_biases_temperature_upward(runs):
    """A sensor reading high by +0.4 K makes the loop run the vessel hot.

    The controller sees `T_sp - T + 0.4`, i.e. a larger positive error, so it
    heats. The true temperature therefore ends up above the no-fault run.
    """
    base = _arr(runs[0], "T")
    drift = _arr(runs[7], "T")
    assert drift.mean() > base.mean() + 0.1, (
        f"fault 7 barely moved temperature: {base.mean():.5f} -> "
        f"{drift.mean():.5f}. If the delta is 0 the fault is inert again."
    )


def test_fault8_biases_ph_upward(runs):
    """A pH sensor reading high by +0.1 makes the loop over-dose base."""
    base = _arr(runs[0], "pH")
    drift = _arr(runs[8], "pH")
    assert drift.mean() > base.mean() + 0.01, (
        f"fault 8 barely moved pH: {base.mean():.5f} -> {drift.mean():.5f}. "
        f"If the delta is 0 the fault is inert again."
    )


@pytest.mark.parametrize("fault,channel", [(7, "T"), (8, "pH")])
def test_sensor_faults_are_inert_before_the_ramp_starts(runs, fault, channel):
    """Nothing may change before k=200, where the drift is still exactly 0.

    This separates a real sensor fault from an accidental global offset.
    """
    n = FAULT_RAMP_START_STEP
    base = _arr(runs[0], channel)[:n]
    drift = _arr(runs[fault], channel)[:n]
    np.testing.assert_allclose(
        drift, base, rtol=1e-6, atol=1e-6,
        err_msg=f"fault {fault} changed {channel} before its ramp begins",
    )


@pytest.mark.parametrize("fault,other", [(7, "pH"), (8, "T")])
def test_each_sensor_fault_hits_only_its_own_loop(runs, fault, other):
    """Fault 7 must not swing pH, and fault 8 must not swing temperature.

    Both loops share a vessel, so a little coupling is expected; this bounds
    it well below each fault's own effect (0.23 K and 0.057 pH).
    """
    base = _arr(runs[0], other)
    drift = _arr(runs[fault], other)
    assert abs(drift.mean() - base.mean()) < 0.005, (
        f"fault {fault} moved {other} by "
        f"{abs(drift.mean() - base.mean()):.5f}, more than coupling explains"
    )


def test_faults_cost_yield(runs):
    """Both miscontrol the batch, so neither should out-yield the clean run."""
    clean = float(runs[0].data.P.y[-1])
    for f in (7, 8):
        assert float(runs[f].data.P.y[-1]) < clean
