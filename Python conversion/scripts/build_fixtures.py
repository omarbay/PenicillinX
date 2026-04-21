"""One-shot conversion of MATLAB source files to committed .npy fixtures.

Run once: python scripts/build_fixtures.py
Outputs:
    indpensim/analytics/data/reference_spectra.npy   shape (2200,) float64
    indpensim/analytics/data/paa_pls_coeffs.npy      shape (212,)  float64

Inputs (repo-relative):
    ../IndPenSim_V2.01/reference_Specra.txt   (2 columns: wavelength, intensity)
    ../IndPenSim_V2.01/PAA_PLS_model.mat      (MATLAB v5 .mat, field `b` is (N_lv, N_wavenumber))
"""
from __future__ import annotations
from pathlib import Path
import numpy as np
import scipy.io as sio

REPO_ROOT  = Path(__file__).resolve().parents[2]
MATLAB_DIR = REPO_ROOT / "IndPenSim_V2.01"
OUT_DIR    = REPO_ROOT / "Python conversion" / "indpensim" / "analytics" / "data"

def build_reference_spectrum() -> None:
    txt = MATLAB_DIR / "reference_Specra.txt"
    data = np.loadtxt(txt)
    assert data.shape[0] >= 2200, f"expected >= 2200 rows, got {data.shape}"
    intensity = data[:2200, 1].astype(np.float64)
    np.save(OUT_DIR / "reference_spectra.npy", intensity)
    print(f"wrote reference_spectra.npy shape={intensity.shape}")

def build_pls_coefficients() -> None:
    mat = sio.loadmat(str(MATLAB_DIR / "PAA_PLS_model.mat"), simplify_cells=True)
    b = np.asarray(mat["b"], dtype=np.float64)
    # MATLAB indexes b(No_LV, :) with No_LV = 4 (1-indexed) -> row index 3 in Python
    coeffs = b[3, :]
    # Expected length: 151 + 61 = 212 (diffed wavenumber bands [350:500] + [800:860])
    assert coeffs.shape == (212,), f"expected (212,), got {coeffs.shape}"
    np.save(OUT_DIR / "paa_pls_coeffs.npy", coeffs)
    print(f"wrote paa_pls_coeffs.npy shape={coeffs.shape}")

def convert_octave_to_npz() -> None:
    """Convert Octave-generated .mat fixtures to .npz for test consumption."""
    fx = REPO_ROOT / "Python conversion" / "tests" / "fixtures"

    d = sio.loadmat(str(fx / "smooth_fixture.mat"))
    np.savez(fx / "smooth_fixture.npz", walk=d["walk"].ravel(), smoothed=d["smoothed"].ravel())

    d = sio.loadmat(str(fx / "savgol_fixture.mat"))
    np.savez(
        fx / "savgol_fixture.npz",
        synthetic=d["synthetic"].ravel(),
        sg_filtered=d["sg_filtered"].ravel(),
        sg_diff=d["sg_diff"].ravel(),
    )

    d = sio.loadmat(str(fx / "raman_noise_free.mat"))
    np.savez(
        fx / "raman_noise_free.npz",
        spec_1=d["spec_1"].ravel(),
        spec_2=d["spec_2"].ravel(),
        spec_3=d["spec_3"].ravel(),
        spec_4=d["spec_4"].ravel(),
        k_values=d["k_values"].ravel(),
    )

    d = sio.loadmat(str(fx / "pls_step_fixture.mat"))
    np.savez(
        fx / "pls_step_fixture.npz",
        input_spec=d["input_spec"].ravel(),
        paa_pred_scalar=float(np.asarray(d["paa_pred_scalar"]).ravel()[0]),
    )
    print("wrote *.npz fixtures")


# Timepoints sampled across the 1150-step batch (h = 0.2, T = 230) for
# Raman_Spec output parity.
RAMAN_ORACLE_SAMPLE_INDICES = (50, 200, 500, 800, 1000)


def convert_octave_raman_oracle() -> None:
    """Extract the compact Raman-spectrum parity fixture from the Octave oracle.

    Reads IndPenSim_V2.01/oracle_data_raman.mat (produced by
    scripts/octave_oracle_raman.m with Raman_spec = 1) and writes
    tests/fixtures/oracle_raman_spec.npz with Raman_Spec columns at
    several timepoints across the batch. Raman_spec = 1 skips
    Substrate_prediction, so no PAA_pred field is saved.
    """
    src = MATLAB_DIR / "oracle_data_raman.mat"
    if not src.exists():
        print(f"skipping Raman oracle extract ({src} not present)")
        return
    fx = REPO_ROOT / "Python conversion" / "tests" / "fixtures"
    d = sio.loadmat(str(src), simplify_cells=True)
    X = d["X"]
    rs = np.asarray(X["Raman_Spec"]["Intensity"])  # (2200, N)
    n_cols = rs.shape[1]
    payload = {"n_steps": np.asarray(n_cols)}
    for k in RAMAN_ORACLE_SAMPLE_INDICES:
        if k >= n_cols:
            continue
        payload[f"raman_spec_{k}"] = rs[:, k].astype(np.float64)
    np.savez_compressed(fx / "oracle_raman_spec.npz", **payload)
    print(f"wrote oracle_raman_spec.npz (n_steps={n_cols})")


if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_reference_spectrum()
    build_pls_coefficients()
    convert_octave_to_npz()
    convert_octave_raman_oracle()
