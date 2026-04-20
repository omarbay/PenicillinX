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

if __name__ == "__main__":
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    build_reference_spectrum()
    build_pls_coefficients()
