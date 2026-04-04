"""Raman spectroscopy simulation for IndPenSim.

Direct port of MATLAB Raman_Sim.m.

Generates synthetic Raman spectra based on process state variables:
- Process variables: Biomass, Penicillin (P), Viscosity, Time
- Specific peaks: Glucose (S), PAA, Penicillin
- Spectral range: 2200 points spanning 2400-201 cm⁻¹

The simulation creates:
- Baseline shifts/drifts driven by process state
- Characteristic Gaussian peaks for each component (Glucose, PAA, Penicillin G)
- Random walk noise smoothed with a 25-point moving average

Reference spectra are loaded from ``reference_spectra.txt`` in this directory.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import scipy.io
from scipy.signal import savgol_filter
import jax
import jax.numpy as jnp
import jax.random as jr
import equinox as eqx
from jaxtyping import Array, Float

from indpensim.core.types import SimulationState

# Files sit alongside this module
_REFERENCE_SPECTRA_PATH = Path(__file__).parent / "reference_spectra.txt"
_PAA_PLS_MODEL_PATH = Path(__file__).parent / "paa_pls_model.mat"

# MATLAB uses k > 10 before generating any spectra
_RAMAN_START_STEP: int = 10

# MATLAB No_LV = 4 (1-indexed) → row index 3 in the b matrix
_PLS_N_LATENT_VARIABLES: int = 4

# Spectral feature regions used for PAA prediction (MATLAB 1-indexed 350:500,
# 800:860 on the diff'd spectrum → Python 0-indexed slices on a 2199-length array)
_PAA_FEATURE_SLICES = (slice(349, 500), slice(799, 860))


class RamanModel(eqx.Module):
    """JAX model for generating Raman spectra.

    Attributes:
        wavenumbers: 1-indexed loop positions (1..2200); used for baseline
            computation and Gaussian peak placement (matching MATLAB's j loop).
        wavenumber_axis: Actual cm⁻¹ values (2400..201, descending), loaded
            from the reference file. Used for output labeling only.
        reference_spectra: Baseline reference intensities from the calibration
            file, one value per spectral point.
    """

    wavenumbers: Float[Array, "2200"]
    wavenumber_axis: Float[Array, "2200"]
    reference_spectra: Float[Array, "2200"]

    def __init__(self):
        self.wavenumbers = jnp.arange(1, 2201, dtype=float)

        # File has 2201 rows (2400..200 cm⁻¹); MATLAB loads only the first
        # 2200 rows (2400..201), matching Wavenumber_max = 2200.
        data = np.loadtxt(_REFERENCE_SPECTRA_PATH)
        self.wavenumber_axis = jnp.array(data[:2200, 0])
        self.reference_spectra = jnp.array(data[:2200, 1])

    def _gaussian_peak(
        self,
        center: float,
        width: float,
        height_scale: float = 1.0,
    ) -> Float[Array, "2200"]:
        """Gaussian peak profile over the 1..2200 index axis.

        ``center`` and ``width`` are array-index coordinates matching the
        MATLAB loop variable ``x`` (not cm⁻¹).
        """
        std_dev = width / 2.0
        return height_scale * (
            (std_dev * jnp.sqrt(2.0 * jnp.pi)) ** -1
            * jnp.exp(-0.5 * ((self.wavenumbers - center) / std_dev) ** 2)
        )

    def generate_spectrum(
        self,
        key: jr.PRNGKey,
        state: SimulationState,
        k: int,
        h: float,
        T: float,
    ) -> Float[Array, "2200"]:
        """Generate a single Raman spectrum for the current time step.

        Direct port of MATLAB Raman_Sim.m.  ``k``, ``h``, and ``T`` follow the
        MATLAB convention (k is the 1-based step index, h the sampling time,
        T the total batch duration).

        Args:
            key: PRNG key for noise generation.
            state: Current simulation state.
            k: Current step index (1-based).
            h: Sampling time [h].
            T: Total batch duration [h].

        Returns:
            Spectrum intensity array of length 2200.
        """
        # --- 1. Baseline (MATLAB lines 7–26) ---
        # b = j / (Wavenumber_max * 0.5), Intensity_shift1(j) = exp(b) - 0.5
        b = self.wavenumbers / 1100.0
        baseline_shape = jnp.exp(b) - 0.5

        a = -0.00178143846614472 * 0.1
        b_coeff = 1.05644816081515
        c = -0.0681439987249108 * 0.1
        d = -0.02

        P_scaled = state.P / 40.0
        X_scaled = (state.a0 + state.a1 + state.a3 + state.a4) / 40.0
        Visc_scaled = state.viscosity / 100.0
        Time_scaled = (k * h) / T

        intensity_increase = (
            a * X_scaled
            + b_coeff * P_scaled
            + c * Visc_scaled
            + d * Time_scaled
        )

        base_spectrum = (
            intensity_increase * baseline_shape * 370000.0 + self.reference_spectra
        )

        # --- 2. Random-walk noise (MATLAB lines 43–71) ---
        # MATLAB: randi(3) → 1→0, 2→+50, 3→-50; cumsum; smooth(..., 25)
        rand_ints = jr.randint(key, (2200,), 0, 3)
        noise_steps = jnp.where(rand_ints == 1, 50.0, jnp.where(rand_ints == 2, -50.0, 0.0))
        noise_sum = jnp.cumsum(noise_steps)
        kernel = jnp.ones(25) / 25.0
        noise_smooth = jnp.convolve(noise_sum, kernel, mode="same")

        spectrum_with_noise = base_spectrum + 10.0 * noise_smooth

        # --- 3. Component peaks (MATLAB lines 79–171) ---
        # Peak centres and widths are array-index coordinates (1..2200).
        peaks_G = (
            self._gaussian_peak(219.0, 70.0)
            + self._gaussian_peak(639.0, 20.0, height_scale=1.0 / 4.3)
            + self._gaussian_peak(1053.0, 100.0)
        )
        peaks_PAA = self._gaussian_peak(419.0, 60.0) + self._gaussian_peak(
            839.0, 15.0, height_scale=1.0 / 4.3
        )
        peaks_P = self._gaussian_peak(800.0, 30.0) + self._gaussian_peak(1200.0, 30.0)

        K_G = 0.005

        return (
            spectrum_with_noise
            + peaks_G * 800000.0 * 3.0 / 1400.0 * state.S / (K_G + state.S)
            + peaks_PAA * 1700000.0 / 1000.0 * state.PAA
            + peaks_P * 100000.0 * state.P
        )


class SubstratePrediction:
    """PLS-based PAA concentration predictor from Raman spectra.

    Direct port of MATLAB Substrate_prediction.m.

    Loads pre-trained PLS regression weights (``paa_pls_model.mat``) and
    applies them to Savitzky-Golay pre-processed Raman spectra to predict
    PAA concentration.  Runs on NumPy/SciPy (not JAX) because it is called
    post-scan, outside any JIT-compiled region.

    Note: in the MATLAB simulation, these predictions feed back into the PAA
    feed PID controller at each step (mode 2 closed-loop control).  In this
    Python implementation the predictions are computed post-scan and stored
    in ``BatchData.paa_predictions`` for analysis; they do not alter the
    simulated feed rates.
    """

    def __init__(self) -> None:
        mat = scipy.io.loadmat(_PAA_PLS_MODEL_PATH)
        # b is [10, 212]: 10 latent variables, 212 spectral features.
        # MATLAB uses No_LV = 4 (1-indexed) → row 3 (0-indexed).
        self._b: np.ndarray = mat["b"][_PLS_N_LATENT_VARIABLES - 1, :]  # [212]

    def predict_batch(self, spectra: np.ndarray) -> np.ndarray:
        """Predict PAA concentration for every step in a batch.

        Args:
            spectra: Raman spectra array of shape ``[2200, N]``.  Steps with
                all-zero spectra (e.g. the first ``_RAMAN_START_STEP`` warmup
                steps) produce a prediction of 0.

        Returns:
            PAA predictions array of shape ``[N]``.  A 3-step running mean is
            applied from step 20 onward, matching MATLAB's ``if j > 20``
            smoothing logic.
        """
        N = spectra.shape[1]
        preds = np.zeros(N)

        for i in range(N):
            if np.all(spectra[:, i] == 0.0):
                continue
            sg = savgol_filter(spectra[:, i], window_length=5, polyorder=2)
            sg_d = np.diff(sg)  # [2199]
            features = np.concatenate([sg_d[s] for s in _PAA_FEATURE_SLICES])  # [212]
            preds[i] = features @ self._b

        # Running 3-step mean from index 20 onward (MATLAB: j > 20, 1-indexed)
        for i in range(20, N):
            if preds[i] != 0.0:
                preds[i] = (preds[i] + preds[i - 1] + preds[i - 2]) / 3.0

        return preds
