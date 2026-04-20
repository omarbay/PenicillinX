"""Extract the compact parity fixture from a MATLAB-generated Raman oracle.

Expects IndPenSim_V2.01/oracle_data_raman.mat produced by
scripts/matlab_oracle_raman.m (run in MATLAB). Writes
tests/fixtures/oracle_raman_paa_matlab.npz, which is the trigger that
turns on TestFullBatchOracleParityMatlab::test_paa_pred_full_batch_within_5pct.
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import scipy.io as sio

REPO_ROOT = Path(__file__).resolve().parents[2]
ORACLE    = REPO_ROOT / "IndPenSim_V2.01" / "oracle_data_raman.mat"
OUT       = REPO_ROOT / "Python conversion" / "tests" / "fixtures" / "oracle_raman_paa_matlab.npz"


def main() -> None:
    if not ORACLE.exists():
        raise SystemExit(
            f"missing {ORACLE}. Run scripts/matlab_oracle_raman.m in MATLAB first."
        )
    d = sio.loadmat(str(ORACLE), simplify_cells=True)
    X = d["X"]
    paa = np.asarray(X["PAA_pred"]["y"]).ravel()
    rs  = np.asarray(X["Raman_Spec"]["Intensity"])  # (2200, N)
    np.savez_compressed(OUT, paa_pred=paa, raman_spec_500=rs[:, 500])
    print(f"wrote {OUT.relative_to(REPO_ROOT)} "
          f"(paa_pred={paa.shape}, raman_spec_500={rs.shape[0]})")


if __name__ == "__main__":
    main()
