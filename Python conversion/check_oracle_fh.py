"""Check what Fh is in the oracle data."""

import scipy.io as sio

oracle_data = sio.loadmat("IndPenSim_V2.01/oracle_data.mat", simplify_cells=True)

X_mat = oracle_data['X']

print("First 10 Fh values from MATLAB oracle:")
print(X_mat['Fh']['y'][:10])

print("\nFirst 10 Fc values from MATLAB oracle:")
print(X_mat['Fc']['y'][:10])

print("\nFirst 10 T values from MATLAB oracle:")
print(X_mat['T']['y'][:10])
