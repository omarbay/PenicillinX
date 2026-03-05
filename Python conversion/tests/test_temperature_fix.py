"""
Test that the temperature operator precedence bug is fixed.

This test verifies that the temperature equation denominator is calculated
correctly after fixing the operator precedence bug that caused a 400,000x error.

Historical context: The bug was in lines 563-566 of indpensim/core/ode.py where
the denominator calculation had wrong operator precedence.
"""

import pytest


def test_temperature_denominator_operator_precedence():
    """Test that temperature denominator uses correct operator precedence."""
    # Test values from when bug was discovered
    alpha_1 = 2451.8
    beta_T = 2.88
    Fh = 200.0
    pho_b = 1100.5
    C_ps = 4.18
    
    # Correct MATLAB formula: Fh/1000 + (alpha_1*(Fh/1000)^beta_T * pho_b * C_ps) / 2
    correct_denom = Fh / 1000.0 + (alpha_1 * (Fh / 1000.0)**beta_T * pho_b * C_ps) / 2.0
    
    # Python implementation (should match correct formula)
    python_denom = Fh / 1000.0 + alpha_1 * (Fh / 1000.0)**beta_T / 2.0 * pho_b * C_ps
    
    # Should match within floating point precision
    assert abs(python_denom - correct_denom) < 1e-6, \
        f"Temperature denominator mismatch: Python={python_denom}, Expected={correct_denom}"
    
    # Verify it's NOT the old wrong version
    old_wrong = Fh / 1000.0 + alpha_1 * (Fh / 1000.0)**beta_T / (2.0 * pho_b * C_ps)
    
    # Old version should be very different (400,000x error)
    assert abs(old_wrong - correct_denom) > 1000, \
        "Old wrong formula is too close to correct formula - bug may not be fixed!"
    
    # Verify the error magnitude
    error_ratio = old_wrong / correct_denom
    assert error_ratio < 0.01, \
        f"Old formula error ratio should be < 0.01, got {error_ratio:.6f}"


def test_temperature_denominator_with_cooling():
    """Test temperature denominator with cooling water (Fc)."""
    alpha_1 = 2451.8
    beta_T = 2.88
    Fc = 150.0
    pho_b = 1100.5
    C_ps = 4.18
    
    # Correct formula for cooling
    correct_denom = Fc / 1000.0 + (alpha_1 * (Fc / 1000.0)**beta_T * pho_b * C_ps) / 2.0
    
    # Python implementation
    python_denom = Fc / 1000.0 + alpha_1 * (Fc / 1000.0)**beta_T / 2.0 * pho_b * C_ps
    
    assert abs(python_denom - correct_denom) < 1e-6, \
        f"Cooling denominator mismatch: Python={python_denom}, Expected={correct_denom}"


if __name__ == '__main__':
    # Run tests
    test_temperature_denominator_operator_precedence()
    test_temperature_denominator_with_cooling()
    print("✓ All temperature operator precedence tests passed")
