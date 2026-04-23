"""
Test that demonstrates the derivative divergence bug.

This test SHOULD FAIL until the DO2 bug is fixed.

The test checks that Python ODE derivatives match MATLAB oracle derivatives
at various time points. It passes at t=10h but fails at t=20h and beyond.
"""

import pytest
import jax.numpy as jnp
import scipy.io
from pathlib import Path
from penicillin_gym.sim.core.ode import compute_derivatives
from penicillin_gym.sim.core.types import SimulationState, ControlInputs
from penicillin_gym.sim.core.parameters import ModelParameters


def load_oracle_data():
    """Load oracle data and parameters."""
    oracle_path = Path(__file__).with_name("oracle_data.mat")
    oracle = scipy.io.loadmat(oracle_path)
    X_mat = oracle['X']
    par_mat = oracle['par'].flatten()
    
    param_fields = list(ModelParameters.__dataclass_fields__.keys())
    # MATLAB oracle has 105 entries; par(42) = g (gravity) was removed from
    # ModelParameters in favour of constants.GRAVITY.  Skip index 41 (0-based)
    # so that par(43)..par(105) map to the correct Python fields.
    par_list = list(par_mat)
    par_list_no_g = par_list[:41] + par_list[42:]  # drop par(42)
    param_dict = {}
    for i, field in enumerate(param_fields):
        param_dict[field] = float(par_list_no_g[i])
    params = ModelParameters(**param_dict)
    
    return X_mat, params


def get_y(X_mat, field_name):
    """Extract field data from oracle."""
    return X_mat[field_name][0,0]['y'][0,0].flatten()


def construct_state_at_index(X_mat, idx):
    """Construct SimulationState from oracle data."""
    pH_value = float(get_y(X_mat, 'pH')[idx])
    pH_H_value = 10**(-pH_value)
    
    return SimulationState(
        S=jnp.array(float(get_y(X_mat, 'S')[idx])),
        DO2=jnp.array(float(get_y(X_mat, 'DO2')[idx])),
        O2=jnp.array(float(get_y(X_mat, 'O2')[idx])),
        P=jnp.array(float(get_y(X_mat, 'P')[idx])),
        V=jnp.array(float(get_y(X_mat, 'V')[idx])),
        Wt=jnp.array(float(get_y(X_mat, 'Wt')[idx])),
        pH_H=jnp.array(pH_H_value),
        T=jnp.array(float(get_y(X_mat, 'T')[idx])),
        Q=jnp.array(float(get_y(X_mat, 'Q')[idx])),
        viscosity=jnp.array(float(get_y(X_mat, 'Viscosity')[idx])),
        culture_age=jnp.array(float(get_y(X_mat, 'Culture_age')[idx])),
        a0=jnp.array(float(get_y(X_mat, 'a0')[idx])),
        a1=jnp.array(float(get_y(X_mat, 'a1')[idx])),
        a3=jnp.array(float(get_y(X_mat, 'a3')[idx])),
        a4=jnp.array(float(get_y(X_mat, 'a4')[idx])),
        n=jnp.array([float(get_y(X_mat, f'n{i}')[idx]) for i in range(10)]),
        nm=jnp.array(float(get_y(X_mat, 'nm')[idx])),
        phi0=jnp.array(float(get_y(X_mat, 'phi0')[idx])),
        CO2outgas=jnp.array(float(get_y(X_mat, 'CO2outgas')[idx])),
        CO2_d=jnp.array(float(get_y(X_mat, 'CO2_d')[idx])),
        PAA=jnp.array(float(get_y(X_mat, 'PAA')[idx])),
        NH3=jnp.array(float(get_y(X_mat, 'NH3')[idx])),
        mu_X_calc=jnp.array(float(get_y(X_mat, 'mu_X_calc')[idx])),
        mu_P_calc=jnp.array(float(get_y(X_mat, 'mu_P_calc')[idx])),
    )


def construct_inputs_at_index(X_mat, idx):
    """Construct ControlInputs from oracle data."""
    return ControlInputs(
        Fg=float(get_y(X_mat, 'Fg')[idx]),
        Fs=float(get_y(X_mat, 'Fs')[idx]),
        Foil=float(get_y(X_mat, 'Foil')[idx]),
        Fc=float(get_y(X_mat, 'Fc')[idx]),
        Fh=float(get_y(X_mat, 'Fh')[idx]),
        Fa=float(get_y(X_mat, 'Fa')[idx]),
        Fb=float(get_y(X_mat, 'Fb')[idx]),
        Fpaa=float(get_y(X_mat, 'Fpaa')[idx]),
        Fw=float(get_y(X_mat, 'Fw')[idx]),
        pressure=float(get_y(X_mat, 'pressure')[idx]),
        viscosity=float(get_y(X_mat, 'Viscosity')[idx]),
        RPM=float(get_y(X_mat, 'RPM')[idx]),
        Fremoved=0.0,
        NH3_shots=0.0,
    )


def compute_matlab_derivative(X_mat, field_name, idx, h=0.2):
    """Compute MATLAB derivative using central difference."""
    data = get_y(X_mat, field_name)
    
    if idx == 0:
        return (data[idx+1] - data[idx]) / h
    elif idx == len(data) - 1:
        return (data[idx] - data[idx-1]) / h
    else:
        return (data[idx+1] - data[idx-1]) / (2 * h)


def test_do2_derivative_at_t10h():
    """Test DO2 derivative at t=10h - SHOULD PASS."""
    X_mat, params = load_oracle_data()
    
    idx = 50  # t=10h
    t = 10.0
    
    state = construct_state_at_index(X_mat, idx)
    inputs = construct_inputs_at_index(X_mat, idx)
    
    derivs = compute_derivatives(t, state, params, inputs)
    
    py_deriv = float(derivs.DO2)
    mat_deriv = compute_matlab_derivative(X_mat, 'DO2', idx)
    
    # Should match within 5%
    assert abs(py_deriv - mat_deriv) / abs(mat_deriv) < 0.05, \
        f"DO2 derivative mismatch at t=10h: Python={py_deriv:.3f}, MATLAB={mat_deriv:.3f}"


@pytest.mark.xfail(reason="DO2 derivative divergence bug - expected to fail until fixed")
def test_do2_derivative_at_t20h():
    """Test DO2 derivative at t=20h - WILL FAIL (32x error)."""
    X_mat, params = load_oracle_data()
    
    idx = 100  # t=20h
    t = 20.0
    
    state = construct_state_at_index(X_mat, idx)
    inputs = construct_inputs_at_index(X_mat, idx)
    
    derivs = compute_derivatives(t, state, params, inputs)
    
    py_deriv = float(derivs.DO2)
    mat_deriv = compute_matlab_derivative(X_mat, 'DO2', idx)
    
    # Should match within 5%
    assert abs(py_deriv - mat_deriv) / abs(mat_deriv) < 0.05, \
        f"DO2 derivative mismatch at t=20h: Python={py_deriv:.3f}, MATLAB={mat_deriv:.3f} (ratio={py_deriv/mat_deriv:.1f}x)"


@pytest.mark.xfail(reason="DO2 derivative divergence bug - expected to fail until fixed")
def test_do2_derivative_at_t50h():
    """Test DO2 derivative at t=50h - WILL FAIL (83x error)."""
    X_mat, params = load_oracle_data()
    
    idx = 250  # t=50h
    t = 50.0
    
    state = construct_state_at_index(X_mat, idx)
    inputs = construct_inputs_at_index(X_mat, idx)
    
    derivs = compute_derivatives(t, state, params, inputs)
    
    py_deriv = float(derivs.DO2)
    mat_deriv = compute_matlab_derivative(X_mat, 'DO2', idx)
    
    # Should match within 5%
    assert abs(py_deriv - mat_deriv) / abs(mat_deriv) < 0.05, \
        f"DO2 derivative mismatch at t=50h: Python={py_deriv:.3f}, MATLAB={mat_deriv:.3f} (ratio={py_deriv/mat_deriv:.1f}x)"


def test_biomass_derivatives_match():
    """Test that biomass derivatives match - SHOULD PASS (proves bug is not in biomass)."""
    X_mat, params = load_oracle_data()
    
    idx = 250  # t=50h
    t = 50.0
    
    state = construct_state_at_index(X_mat, idx)
    inputs = construct_inputs_at_index(X_mat, idx)
    
    derivs = compute_derivatives(t, state, params, inputs)
    
    # Check each biomass derivative
    for var in ['a0', 'a1', 'a3', 'a4']:
        py_deriv = float(getattr(derivs, var))
        mat_deriv = compute_matlab_derivative(X_mat, var, idx)
        
        # Should match within 10%
        if abs(mat_deriv) > 1e-6:
            ratio = abs(py_deriv - mat_deriv) / abs(mat_deriv)
            assert ratio < 0.10, \
                f"Biomass derivative {var} mismatch: Python={py_deriv:.6f}, MATLAB={mat_deriv:.6f} (error={ratio*100:.1f}%)"
