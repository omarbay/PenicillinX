"""Raman spectroscopy simulation for IndPenSim.

Direct port of MATLAB Raman_Sim.m.

Generates synthetic Raman spectra based on process state variables:
- Process variables: Biomass, Penicillin (P), Viscosity, Time
- Specific peaks: Glucose (S), PAA, Penicillin
- Wavenumber range: 1-2200 cm⁻¹

The simulation creates:
- Baseline shifts/drifts
- Characteristic peaks for each component
- Random noise addition
"""

from __future__ import annotations

from typing import Tuple
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float
import equinox as eqx

from indpensim.core.types import SimulationState


class RamanModel(eqx.Module):
    """JAX model for generating Raman spectra.
    
    Attributes:
        wavenumbers: Array of wavenumbers (1-2200)
    """
    
    wavenumbers: Float[Array, "2200"]
    
    def __init__(self):
        self.wavenumbers = jnp.arange(1, 2201, dtype=float)

    def _gaussian_peak(self, center: float, width: float, height_scale: float = 1.0) -> Float[Array, "2200"]:
        """Generate a Gaussian peak profile.
        
        Matches logic in Raman_Sim.m (lines 88-159).
        """
        std_dev = width / 2.0
        # MATLAB code calculates range explicitly loops, here we vectorize
        return height_scale * (
            (std_dev * jnp.sqrt(2.0 * jnp.pi))**(-1) * 
            jnp.exp(-0.5 * ((self.wavenumbers - center) / std_dev)**2)
        )

    def generate_spectrum(
        self,
        key: jr.PRNGKey,
        state: SimulationState,
        k: int,
        h: float,
        T: float,
    ) -> Float[Array, "2200"]:
        """Generate single spectrum for current time step.
        
        Args:
            key: Random key
            state: Current simulation state
            k: Current time step index
            h: Sampling time
            T: Batch duration
            
        Returns:
            Spectrum intensity array (2200 points)
        """
        # 1. Baseline generation (lines 7-15)
        # In MATLAB this is constant 'Intensity_shift1' calculated once
        # b = j/(2200*0.5); Intensity_shift1 = exp(b) - 0.5
        b = self.wavenumbers / 1100.0
        baseline_shape = jnp.exp(b) - 0.5
        
        # 2. Process variable contribution to baseline (lines 18-26)
        # Constants from MATLAB
        a = -0.00178143846614472 * 0.1
        b_coeff = 1.05644816081515
        c = -0.0681439987249108 * 0.1
        d = -0.02
        
        # Scaled state variables
        P_scaled = state.P / 40.0
        X_scaled = (state.a0 + state.a1 + state.a3 + state.a4) / 40.0
        Visc_scaled = state.viscosity / 100.0
        Time_scaled = (k * h) / T  # Normalized time
        
        # Baseline intensity scaler
        intensity_increase = (
            a * X_scaled + 
            b_coeff * P_scaled + 
            c * Visc_scaled + 
            d * Time_scaled
        )
        
        scaling_factor = 370000.0
        
        # Reference spectra (MATLAB loads this from file)
        # Since we don't have the file, we approximate a base spectrum
        # or use 0 if it's just a delta. MATLAB code adds 'reference_spectra'.
        # Assuming we can treat base noise as the reference for now.
        reference_spectra = jnp.zeros_like(self.wavenumbers) 
        
        # Base spectrum (Line 40)
        base_spectrum = intensity_increase * baseline_shape * scaling_factor + reference_spectra
        
        # 3. Add Noise (lines 43-71)
        # Generates random steps +1/0/-1 scaled by 50, then sums (random walk/Brownian)
        key, subkey = jr.split(key)
        # Generate random integers 0, 1, 2
        rand_ints = jr.randint(subkey, (2200,), 0, 3) 
        # Map 0->50, 1->-50, 2->0 (MATLAB logic is slightly diff 1->0, 2->50, 3->-50)
        # MATLAB: 1->0, 2->50, 3->-50.
        # Python randint(0,3) gives 0,1,2.
        # Map: 0->0, 1->50, 2->-50
        noise_steps = jnp.where(rand_ints == 1, 50.0, jnp.where(rand_ints == 2, -50.0, 0.0))
        
        # Cumulative sum
        noise_sum = jnp.cumsum(noise_steps)
        
        # Smoothing (MATLAB uses smooth(..., 25) which is moving average)
        # We'll use a convolution for simple smoothing
        window_size = 25
        kernel = jnp.ones(window_size) / window_size
        noise_smooth = jnp.convolve(noise_sum, kernel, mode='same')
        
        spectrum_with_noise = base_spectrum + 10.0 * noise_smooth
        
        # 4. Add Component Peaks (lines 79-171)
        # Constants
        Gluc_increase = 800000.0 * 3.0 / 1400.0
        PAA_increase = 1700000.0 / 1000.0
        Prod_increase = 100000.0
        
        # Glucose peaks: A(219), B(639), C(1053)
        peaks_G = (
            self._gaussian_peak(219.0, 70.0) +
            self._gaussian_peak(639.0, 20.0, height_scale=1.0/4.3) +
            self._gaussian_peak(1053.0, 100.0)
        )
        
        # PAA peaks: A(419), B(839)
        peaks_PAA = (
            self._gaussian_peak(419.0, 60.0) +
            self._gaussian_peak(839.0, 15.0, height_scale=1.0/4.3)
        )
        
        # Product peaks: A(800), B(1200)
        peaks_P = (
            self._gaussian_peak(800.0, 30.0) +
            self._gaussian_peak(1200.0, 30.0)
        )
        
        # Saturation terms
        K_G = 0.005
        # K_PAA = 4000 (unused in MATLAB line 171 formula)
        
        S_val = state.S
        PAA_val = state.PAA
        P_val = state.P
        
        # Final addition (Line 171)
        spectrum_final = (
            spectrum_with_noise +
            peaks_G * Gluc_increase * S_val / (K_G + S_val) +
            peaks_PAA * PAA_increase * PAA_val +
            peaks_P * Prod_increase * P_val
        )
        
        return spectrum_final


# Helper function to generate full batch spectra
def generate_batch_spectra(
    batch_data_time_steps: int,
    key: jr.PRNGKey,
    measurements: dict, # Dict of arrays [S, P, PAA, V, etc]
    h: float,
    T: float,
) -> Float[Array, "2200 time_steps"]:
    """Generate spectra for entire batch (helper for offline processing)."""
    # ... implementation would iterate/vmap over time steps
    pass
