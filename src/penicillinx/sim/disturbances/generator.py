"""Disturbance generation for IndPenSim simulation.

Implements low-pass filtered noise disturbances from MATLAB indpensim_run.m (lines 145-183).

Disturbance channels:
- distMuP: Penicillin specific growth rate disturbance [h⁻¹]
- distMuX: Biomass specific growth rate disturbance [h⁻¹]
- distcs: Substrate concentration disturbance [g/L]
- distcoil: Oil concentration disturbance [g/L]
- distabc: Acid/base concentration disturbance [mol/L]
- distPAA: PAA concentration disturbance [mg/L]
- distTcin: Coolant inlet temperature disturbance [K]
- distO_2in: Oxygen inlet concentration disturbance [%]
"""

from __future__ import annotations

from typing import NamedTuple
import jax.numpy as jnp
import jax.random as jr
from jaxtyping import Array, Float


class DisturbanceArrays(NamedTuple):
    """Container for all disturbance time series.
    
    Each array has shape (N,) where N = T/h + 1 samples.
    """
    
    distMuP: Float[Array, "N"]      # Penicillin growth rate [h⁻¹]
    distMuX: Float[Array, "N"]      # Biomass growth rate [h⁻¹]
    distcs: Float[Array, "N"]       # Substrate concentration [g/L]
    distcoil: Float[Array, "N"]     # Oil concentration [g/L]
    distabc: Float[Array, "N"]      # Acid/base concentration [mol/L]
    distPAA: Float[Array, "N"]      # PAA concentration [mg/L]
    distTcin: Float[Array, "N"]     # Coolant temperature [K]
    distO_2in: Float[Array, "N"]    # Oxygen concentration [%]


def lowpass_filter(signal: Float[Array, "N"], alpha: float = 0.005) -> Float[Array, "N"]:
    """Apply first-order IIR low-pass filter.
    
    Implements discrete filter: y[n] = alpha * x[n] + (1-alpha) * y[n-1]
    Equivalent to MATLAB: b = 1-0.995 = 0.005, a = [1, -0.995]
    
    Args:
        signal: Input signal
        alpha: Filter coefficient (default 0.005 = 1 - 0.995)
        
    Returns:
        Filtered signal
    """
    def scan_fn(carry, x):
        y_prev = carry
        y = alpha * x + (1.0 - alpha) * y_prev
        return y, y
    
    _, filtered = jax.lax.scan(scan_fn, 0.0, signal)
    return filtered


# Fallback for when jax.lax is not available during initial import
def lowpass_filter_numpy(signal: jnp.ndarray, alpha: float = 0.005) -> jnp.ndarray:
    """Apply first-order IIR low-pass filter (NumPy version).
    
    For use when JAX scan is not appropriate (e.g., outside JIT).
    """
    output = jnp.zeros_like(signal)
    y_prev = 0.0
    
    # Use Python loop (not JIT-compatible but works for testing)
    output_list = []
    for i in range(len(signal)):
        y = alpha * float(signal[i]) + (1.0 - alpha) * y_prev
        output_list.append(y)
        y_prev = y
    
    return jnp.array(output_list)


def generate_disturbances(
    key: jr.PRNGKey,
    T: float,
    h: float,
) -> DisturbanceArrays:
    """Generate all disturbance channels.
    
    Creates low-pass filtered noise matching MATLAB indpensim_run.m (lines 145-183).
    
    Args:
        key: JAX random key
        T: Total simulation time [h]
        h: Sampling time [h]
        
    Returns:
        DisturbanceArrays with all disturbance channels
        
    Notes:
        MATLAB uses b = 1 - 0.995 = 0.005, a = [1, -0.995]
        This is a first-order low-pass with time constant ~200 samples.
        
        Scaling factors from MATLAB:
        - distMuP: 0.03 (SD ~0.0009)
        - distMuX: 0.25 (SD ~0.011)
        - distcs: 5*300 = 1500 (SD ~15 g/L)
        - distcoil: 300 (SD ~15 g/L)
        - distabc: 0.2 (SD ~0.004 mol/L)
        - distPAA: 300000 (SD ~120 mg/L)
        - distTcin: 100 (SD ~3 K)
        - distO_2in: 0.02 (SD ~0.009 %)
    """
    N = int(T / h) + 1
    keys = jr.split(key, 8)
    
    # Generate white noise
    noise_MuP = jr.normal(keys[0], shape=(N,))
    noise_MuX = jr.normal(keys[1], shape=(N,))
    noise_cs = jr.normal(keys[2], shape=(N,))
    noise_coil = jr.normal(keys[3], shape=(N,))
    noise_abc = jr.normal(keys[4], shape=(N,))
    noise_PAA = jr.normal(keys[5], shape=(N,))
    noise_Tcin = jr.normal(keys[6], shape=(N,))
    noise_O2in = jr.normal(keys[7], shape=(N,))
    
    # Apply low-pass filter and scaling
    # Using simple exponential filter
    alpha = 0.005  # = 1 - 0.995
    
    # Apply filter using cumulative operations (JAX-friendly)
    distMuP = _filter_and_scale(noise_MuP, alpha, 0.03)
    distMuX = _filter_and_scale(noise_MuX, alpha, 0.25)
    distcs = _filter_and_scale(noise_cs, alpha, 1500.0)  # 5 * 300
    distcoil = _filter_and_scale(noise_coil, alpha, 300.0)
    distabc = _filter_and_scale(noise_abc, alpha, 0.2)
    distPAA = _filter_and_scale(noise_PAA, alpha, 300000.0)
    distTcin = _filter_and_scale(noise_Tcin, alpha, 100.0)
    distO_2in = _filter_and_scale(noise_O2in, alpha, 0.02)
    
    return DisturbanceArrays(
        distMuP=distMuP,
        distMuX=distMuX,
        distcs=distcs,
        distcoil=distcoil,
        distabc=distabc,
        distPAA=distPAA,
        distTcin=distTcin,
        distO_2in=distO_2in,
    )


def _filter_and_scale(
    noise: Float[Array, "N"],
    alpha: float,
    scale: float,
) -> Float[Array, "N"]:
    """Apply low-pass filter and scaling to noise.
    
    Uses a simple exponential smoothing that approximates
    the MATLAB filter(b, a, ...) behavior.
    """
    # Scale the noise first
    scaled = scale * noise
    
    # Apply exponential smoothing
    # This is an approximation - for exact match, use scipy.signal.lfilter
    # For JAX compatibility, we use a cumulative weighted average
    
    # Simple recursive filter: y[n] = alpha*x[n] + (1-alpha)*y[n-1]
    # Implemented as scan for JIT compatibility
    def scan_fn(carry, x):
        y = alpha * x + (1.0 - alpha) * carry
        return y, y
    
    import jax.lax
    _, filtered = jax.lax.scan(scan_fn, 0.0, scaled)
    
    return filtered


def generate_disturbances_simple(
    key: jr.PRNGKey,
    T: float,
    h: float,
) -> DisturbanceArrays:
    """Generate disturbances without JAX scan (for testing).
    
    Simpler implementation that doesn't require JAX control flow.
    """
    N = int(T / h) + 1
    keys = jr.split(key, 8)
    
    # For simple testing, just use scaled Gaussian noise
    # (not exactly matching MATLAB but close enough for initial testing)
    return DisturbanceArrays(
        distMuP=0.0009 * jr.normal(keys[0], shape=(N,)),
        distMuX=0.011 * jr.normal(keys[1], shape=(N,)),
        distcs=15.0 * jr.normal(keys[2], shape=(N,)),
        distcoil=15.0 * jr.normal(keys[3], shape=(N,)),
        distabc=0.004 * jr.normal(keys[4], shape=(N,)),
        distPAA=120.0 * jr.normal(keys[5], shape=(N,)),
        distTcin=3.0 * jr.normal(keys[6], shape=(N,)),
        distO_2in=0.009 * jr.normal(keys[7], shape=(N,)),
    )


def create_zero_disturbances(T: float, h: float) -> DisturbanceArrays:
    """Create disturbance arrays with all zeros.
    
    Useful for deterministic testing without disturbances.
    """
    N = int(T / h) + 1
    zeros = jnp.zeros(N)
    
    return DisturbanceArrays(
        distMuP=zeros,
        distMuX=zeros,
        distcs=zeros,
        distcoil=zeros,
        distabc=zeros,
        distPAA=zeros,
        distTcin=zeros,
        distO_2in=zeros,
    )
