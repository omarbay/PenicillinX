"""Verify Octave sgolayfilt matches scipy.signal.savgol_filter."""
import numpy as np
import scipy.io as sio
from scipy.signal import savgol_filter

d = sio.loadmat("scripts/octave_smoke_input.mat")
x = d["x"].ravel()
y_octave = d["y"].ravel()
y_scipy = savgol_filter(x, window_length=5, polyorder=2)

abs_err = np.max(np.abs(y_octave - y_scipy))
rel_err = abs_err / (np.max(np.abs(y_octave)) + 1e-30)
print(f"max abs error: {abs_err:.3e}")
print(f"max rel error: {rel_err:.3e}")
assert rel_err < 1e-10, f"Octave/scipy divergence too large: {rel_err}"
print("OK — Octave trust established.")
