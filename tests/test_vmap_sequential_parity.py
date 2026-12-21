"""Running N batches at once must give the same answer as running them one by one.

simulate_multiple_batches vmaps the scan over a stacked carry;
simulate_multiple_batches_sequential loops over simulate_batch. They share
the seeding rule (batch i gets base_seed + i), so for the same inputs they
must agree to solver tolerance.

This is the guard for any future work on the vectorised path. The batched
call still builds its inputs and unpacks its outputs in Python loops, and
replacing those with stacked array operations is the obvious optimisation;
without this test such a change could silently reorder or mis-stack batches
and still look plausible.
"""

import numpy as np
import pytest

from penicillin_gym.sim.api import (
    simulate_multiple_batches,
    simulate_multiple_batches_sequential,
)

# Short batches: this test is about agreement between two code paths, not
# about long-run dynamics. Keep CI time sane.
BATCH_LENGTH = 6.0
N_BATCHES = 3
BASE_SEED = 42

# Solver tolerance. The two paths run the same solver on the same inputs, but
# vmap may reassociate floating-point reductions, so they are not bit-identical.
RTOL = 1e-4
ATOL = 1e-6


@pytest.fixture(scope="module")
def paired_runs():
    batched = simulate_multiple_batches(
        n_batches=N_BATCHES, base_seed=BASE_SEED, batch_length=BATCH_LENGTH
    )
    sequential = simulate_multiple_batches_sequential(
        n_batches=N_BATCHES, base_seed=BASE_SEED, batch_length=BATCH_LENGTH
    )
    return batched, sequential


def test_same_number_of_batches(paired_runs):
    batched, sequential = paired_runs
    assert len(batched) == len(sequential) == N_BATCHES


@pytest.mark.parametrize("channel", ["P", "S", "V", "X", "DO2", "T"])
def test_channels_agree(paired_runs, channel):
    batched, sequential = paired_runs
    for i, (b, s) in enumerate(zip(batched, sequential)):
        bv = np.asarray(getattr(b.data, channel).y, dtype=np.float64)
        sv = np.asarray(getattr(s.data, channel).y, dtype=np.float64)
        assert bv.shape == sv.shape, f"batch {i} channel {channel}: shape differs"
        np.testing.assert_allclose(
            bv, sv, rtol=RTOL, atol=ATOL,
            err_msg=f"batch {i} channel {channel} differs between vmap and sequential",
        )


def test_batches_are_not_identical_to_each_other(paired_runs):
    """Each batch gets its own seed, so stacking must not broadcast one batch.

    A mis-stacked vmap that fed batch 0's inputs to every lane would still
    pass the parity test above if the sequential path were wrong in the same
    way, so pin the thing that makes the batches distinct.
    """
    batched, _ = paired_runs
    finals = [float(np.asarray(r.data.P.y)[-1]) for r in batched]
    assert len(set(finals)) > 1, (
        f"all {N_BATCHES} batches ended at the same penicillin value {finals[0]}; "
        "the per-batch seeds are probably not reaching the vmapped lanes"
    )
