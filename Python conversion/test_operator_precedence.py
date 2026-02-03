"""Test operator precedence fix."""
import jax.numpy as jnp

# Test values from debug output
alpha_1 = 2451.8
beta_T = 2.88
Fh = 200.0
pho_b = 1100.5  # approximate
C_ps = 4.18

# Python version (FIXED)
python_denom = Fh / 1000.0 + alpha_1 * (Fh / 1000.0)**beta_T / 2.0 * pho_b * C_ps

# What MATLAB should compute: (Fh/1000 + (alpha_1*(Fh/1000)^beta_T)/2*pho_b*C_ps)
# = Fh/1000 + (alpha_1 * (Fh/1000)^beta_T * pho_b * C_ps) / 2
matlab_denom = Fh / 1000.0 + (alpha_1 * (Fh / 1000.0)**beta_T * pho_b * C_ps) / 2.0

print(f"Python denominator: {python_denom}")
print(f"MATLAB denominator: {matlab_denom}")
print(f"Match: {abs(python_denom - matlab_denom) < 1e-6}")

# OLD WRONG VERSION (for comparison)
old_wrong = Fh / 1000.0 + alpha_1 * (Fh / 1000.0)**beta_T / (2.0 * pho_b * C_ps)
print(f"\nOLD WRONG denominator: {old_wrong}")
print(f"Ratio (old/correct): {old_wrong / matlab_denom:.4f}")
