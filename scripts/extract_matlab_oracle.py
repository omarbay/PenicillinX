"""Extract the compact Raman-spectrum parity fixture from a MATLAB-generated oracle.

Expects IndPenSim_V2.01/oracle_data_raman.mat produced by
scripts/matlab_oracle_raman.m (run in MATLAB with Raman_spec = 1). Writes
tests/fixtures/oracle_raman_paa_matlab.npz, which is the trigger that
turns on TestFullBatchOracleParityMatlab in tests/test_raman_integration.py.

Raman_spec = 1 means Substrate_prediction is NOT called in the MATLAB loop,
so there is no X.PAA_pred field to extract — the fixture records multiple
Raman_Spec columns across the batch so parity is asserted on the
observation-only Raman output.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import scipy.io as sio

REPO_ROOT = Path(__file__).resolve().parents[2]
ORACLE    = REPO_ROOT / "Python conversion" / "tests" / "oracle_data_raman.mat"
OUT       = REPO_ROOT / "Python conversion" / "tests" / "fixtures" / "oracle_raman_paa_matlab.npz"

# Timepoints sampled across the 1150-step batch (h = 0.2, T = 230).
# Chosen to cover early-batch (right after the k >= 10 gate), mid-batch,
# and late-batch, giving the parity test coverage in each regime.
SAMPLE_INDICES = (50, 200, 500, 800, 1000)


def main() -> None:
    if not ORACLE.exists():
        raise SystemExit(
            f"missing {ORACLE}. Run scripts/matlab_oracle_raman.m in MATLAB first."
        )
    d = sio.loadmat(str(ORACLE), simplify_cells=True)
    X = d["X"]
    rs = np.asarray(X["Raman_Spec"]["Intensity"])  # (2200, N)
    n_cols = rs.shape[1]
    payload = {"n_steps": np.asarray(n_cols)}
    for k in SAMPLE_INDICES:
        if k >= n_cols:
            continue
        payload[f"raman_spec_{k}"] = rs[:, k].astype(np.float64)
    np.savez_compressed(OUT, **payload)
    print(
        f"wrote {OUT.relative_to(REPO_ROOT)} "
        f"(n_steps={n_cols}, columns={[k for k in SAMPLE_INDICES if k < n_cols]})"
    )


if __name__ == "__main__":
    main()
