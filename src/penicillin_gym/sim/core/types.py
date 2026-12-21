"""Core type definitions for IndPenSim simulation.

This module defines all data structures used throughout the simulation,
implemented as JAX-compatible dataclasses using equinox.

Maps directly to MATLAB structures:
- x0 struct -> InitialConditions
- Ctrl_flags struct -> ControlFlags
- Y(1:33) vector -> SimulationState
- u struct -> ControlInputs
- X batch struct -> BatchData
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any, NamedTuple, Optional
import jax.numpy as jnp
from jaxtyping import Array, Float
import equinox as eqx


class StateIndex(IntEnum):
    """Named indices into the flat 33-element ODE state array.

    Using this enum instead of raw integer literals means that adding or
    reordering a state variable only requires changing the enum and
    ``_STATE_ORDER`` below — all other code that uses ``StateIndex`` is
    automatically correct.

    Mapping mirrors MATLAB Y(1:33) in indpensim_ode.m (1-indexed there,
    0-indexed here).
    """
    S = 0
    DO2 = 1
    O2 = 2
    P = 3
    V = 4
    Wt = 5
    pH_H = 6
    T = 7
    Q = 8
    viscosity = 9
    culture_age = 10
    a0 = 11
    a1 = 12
    a3 = 13
    a4 = 14
    # n[0]-n[9] occupy indices 15-24
    n0 = 15
    n1 = 16
    n2 = 17
    n3 = 18
    n4 = 19
    n5 = 20
    n6 = 21
    n7 = 22
    n8 = 23
    n9 = 24
    nm = 25
    phi0 = 26
    CO2outgas = 27
    CO2_d = 28
    PAA = 29
    NH3 = 30
    mu_P_calc = 31
    mu_X_calc = 32


# Canonical field ordering for to_array() / from_array().
# Each entry is either a scalar field name (str) or a (field_name, size) tuple
# for array-valued fields.  to_array() and from_array() are both derived from
# this sequence, so reordering state variables only requires editing this tuple.
_STATE_FIELDS: tuple = (
    "S", "DO2", "O2", "P", "V", "Wt",
    "pH_H", "T", "Q", "viscosity", "culture_age",
    "a0", "a1", "a3", "a4",
    ("n", 10),  # vacuole densities: 10-element sub-array at indices 15-24
    "nm", "phi0",
    "CO2outgas", "CO2_d", "PAA", "NH3",
    "mu_P_calc", "mu_X_calc",
)


class ControlOutputIndex(IntEnum):
    """Named indices into the 13-element control output slice of each scan row.

    The scan body packs its output as:
        [state (0:33) | control (33:46)]

    where the control slice has this layout.  Using named indices here
    instead of raw literals in ``assemble_batch_data`` makes the pack/unpack
    contract explicit and prevents silent breakage if the order changes.

    The trailing ``fault_ref`` column (index 12) is a scalar flag, not a
    manipulated variable, but is included so the full control slice is covered.
    """
    Fg         = 0
    RPM        = 1
    Fs         = 2
    Foil       = 3
    Fa         = 4
    Fb         = 5
    Fc         = 6
    Fh         = 7
    Fw         = 8
    Fpaa       = 9
    pressure   = 10
    F_discharge = 11
    fault_ref  = 12


class InitialConditions(eqx.Module):
    """Initial state values for simulation.
    
    Maps to MATLAB x0 struct in indpensim_run.m (lines 90-128).
    
    Attributes:
        S: Substrate concentration [g/L]
        DO2: Dissolved oxygen concentration [mg/L]
        O2: Oxygen off-gas concentration [% of offgas]
        X: Total biomass concentration [g/L]
        P: Penicillin concentration [g/L]
        V: Volume [L]
        Wt: Weight [kg]
        pH: pH value (will be converted to H+ internally)
        T: Temperature [K]
        CO2outgas: CO2 off-gas concentration [% of offgas]
        a0: Growing biomass region A0 [g/L]
        a1: Non-growing biomass region A1 [g/L]
        a3: Degenerated biomass region A3 [g/L]
        a4: Autolysed biomass region A4 [g/L]
        Culture_age: Culture age [h]
        PAA: Phenylacetic acid concentration [mg/L]
        NH3: Nitrogen concentration [mg/L]
        mux: Maximum specific growth rate of biomass [h⁻¹]
        mup: Maximum specific growth rate of penicillin [h⁻¹]
    """
    
    S: float = 1.0
    DO2: float = 15.0
    O2: float = 0.20
    X: float = 0.5
    P: float = 0.0
    V: float = 58000.0
    Wt: float = 62000.0
    pH: float = 6.5
    T: float = 297.0
    CO2outgas: float = 0.038
    a0: float = 0.167  # X * (1/3)
    a1: float = 0.333  # X * (2/3)
    a3: float = 0.0
    a4: float = 0.0
    Culture_age: float = 0.0
    PAA: float = 1400.0
    NH3: float = 1700.0
    mux: float = 0.41
    mup: float = 0.041

    def validate(self) -> None:
        """Raise ValueError if any field is physically impossible.

        Called before constructing a SimulationState so that bad inputs
        produce a clear error at construction time rather than a cryptic
        NaN deep inside the ODE.
        """
        errors: list[str] = []
        if self.S < 0:
            errors.append(f"S (substrate) must be >= 0, got {self.S}")
        if self.DO2 < 0:
            errors.append(f"DO2 must be >= 0, got {self.DO2}")
        if self.X < 0:
            errors.append(f"X (biomass) must be >= 0, got {self.X}")
        if self.P < 0:
            errors.append(f"P (penicillin) must be >= 0, got {self.P}")
        if self.V <= 0:
            errors.append(f"V (volume) must be > 0, got {self.V}")
        if not (0.0 < self.pH < 14.0):
            errors.append(f"pH must be in (0, 14), got {self.pH}")
        if not (250.0 <= self.T <= 400.0):
            errors.append(f"T (temperature) must be in [250, 400] K, got {self.T}")
        if self.PAA < 0:
            errors.append(f"PAA must be >= 0, got {self.PAA}")
        if self.NH3 < 0:
            errors.append(f"NH3 must be >= 0, got {self.NH3}")
        if self.mux <= 0:
            errors.append(f"mux must be > 0, got {self.mux}")
        if self.mup <= 0:
            errors.append(f"mup must be > 0, got {self.mup}")
        if errors:
            raise ValueError(
                "Invalid InitialConditions:\n" + "\n".join(f"  • {e}" for e in errors)
            )


class ControlFlags(eqx.Module):
    """Control system configuration flags.
    
    Maps to MATLAB Ctrl_flags struct in indpensim_run.m (lines 20-51).
    
    Attributes:
        SBC: Sequential Batch Control mode (0=SBC, 1=Operator)
        PRBS: PRBS perturbation mode (0=Recipe, 1=PRBS)
        Fixed_Batch_length: Batch length mode (0=Fixed, 1=Variable)
        IC: Initial conditions source (0=Random)
        Inhib: Inhibition mode (0=None, 1=DO2/T/pH, 2=Full)
        Dis: Disturbance flag (0=None, 1=Enabled)
        Faults: Fault type (0-8)
        Vis: Viscosity source (0=Simulated, 1=Input)
        Raman_spec: Raman mode (0=None, 1=Record, 2=Control)
        T_sp: Temperature setpoint [K]
        pH_sp: pH setpoint
        Off_line_m: Offline measurement sampling rate [h]
        Off_line_delay: Offline measurement delay [h]
        Batch_Num: Batch number identifier
    """
    
    SBC: int = 0
    PRBS: int = 0
    Fixed_Batch_length: int = 0
    IC: int = 0
    Inhib: int = 2
    Dis: int = 1
    Faults: int = 0
    Vis: int = 0
    Raman_spec: int = 0
    T_sp: float = 298.0
    pH_sp: float = 6.5
    Off_line_m: int = 12
    Off_line_delay: int = 4
    Batch_Num: int = 1


class SimulationState(eqx.Module):
    """Full state vector for ODE integration.
    
    Contains all 33 state variables matching MATLAB Y(1:33) in indpensim_ode.m.
    States are stored as JAX arrays for differentiability.
    
    State mapping (MATLAB index -> attribute):
        Y(1)  -> S:           Substrate [g/L]
        Y(2)  -> DO2:         Dissolved O2 [mg/L]
        Y(3)  -> O2:          O2 off-gas [%]
        Y(4)  -> P:           Penicillin [g/L]
        Y(5)  -> V:           Volume [L]
        Y(6)  -> Wt:          Weight [kg]
        Y(7)  -> pH_H:        H+ concentration [mol/L]
        Y(8)  -> T:           Temperature [K]
        Y(9)  -> Q:           Heat [kJ]
        Y(10) -> viscosity:   Viscosity [cP]
        Y(11) -> culture_age: Culture age integral
        Y(12) -> a0:          Biomass A0 [g/L]
        Y(13) -> a1:          Biomass A1 [g/L]
        Y(14) -> a3:          Biomass A3 [g/L]
        Y(15) -> a4:          Biomass A4 [g/L]
        Y(16-25) -> n[0]-n[9]: Vacuole densities
        Y(26) -> nm:          Max vacuole density
        Y(27) -> phi0:        Mean vacuole volume
        Y(28) -> CO2outgas:   CO2 off-gas [%]
        Y(29) -> CO2_d:       Dissolved CO2 [mg/L]
        Y(30) -> PAA:         PAA [mg/L]
        Y(31) -> NH3:         Nitrogen [mg/L]
        Y(32) -> mu_P_calc:   Current μP
        Y(33) -> mu_X_calc:   Current μX
    """
    
    # Primary states
    S: Float[Array, ""] 
    DO2: Float[Array, ""]
    O2: Float[Array, ""]
    P: Float[Array, ""]
    V: Float[Array, ""]
    Wt: Float[Array, ""]
    pH_H: Float[Array, ""]  # H+ concentration, not pH!
    T: Float[Array, ""]
    Q: Float[Array, ""]
    viscosity: Float[Array, ""]
    culture_age: Float[Array, ""]
    
    # Biomass regions
    a0: Float[Array, ""]
    a1: Float[Array, ""]
    a3: Float[Array, ""]
    a4: Float[Array, ""]
    
    # Vacuole densities (10-bin population balance)
    n: Float[Array, "10"]
    nm: Float[Array, ""]
    phi0: Float[Array, ""]
    
    # Additional states
    CO2outgas: Float[Array, ""]
    CO2_d: Float[Array, ""]
    PAA: Float[Array, ""]
    NH3: Float[Array, ""]
    mu_P_calc: Float[Array, ""]
    mu_X_calc: Float[Array, ""]
    
    @classmethod
    def from_initial_conditions(cls, x0: InitialConditions) -> "SimulationState":
        """Create state vector from initial conditions.
        
        Matches MATLAB indpensim.m lines 131-165.
        """
        return cls(
            S=jnp.array(x0.S),
            DO2=jnp.array(x0.DO2),
            O2=jnp.array(x0.O2),
            P=jnp.array(x0.P),
            V=jnp.array(x0.V),
            Wt=jnp.array(x0.Wt),
            pH_H=jnp.array(10.0 ** (-x0.pH)),  # Convert pH to H+
            T=jnp.array(x0.T),
            Q=jnp.array(0.0),
            viscosity=jnp.array(4.0),
            culture_age=jnp.array(x0.Culture_age),
            a0=jnp.array(x0.a0),
            a1=jnp.array(x0.a1),
            a3=jnp.array(x0.a3),
            a4=jnp.array(x0.a4),
            n=jnp.zeros(10),
            nm=jnp.array(0.0),
            phi0=jnp.array(0.0),
            CO2outgas=jnp.array(x0.CO2outgas),
            CO2_d=jnp.array(0.0),
            PAA=jnp.array(x0.PAA),
            NH3=jnp.array(x0.NH3),
            mu_P_calc=jnp.array(0.0),
            mu_X_calc=jnp.array(0.0),
        )
    
    def to_array(self) -> Float[Array, "33"]:
        """Convert state to flat array for ODE solver.

        Order is determined by _STATE_FIELDS. Matches MATLAB Y(1:33).
        """
        parts = []
        for entry in _STATE_FIELDS:
            if isinstance(entry, tuple):
                name, _ = entry
                parts.append(getattr(self, name))
            else:
                parts.append(jnp.array([getattr(self, entry)]))
        return jnp.concatenate(parts)

    @classmethod
    def from_array(cls, y: Float[Array, "33"]) -> "SimulationState":
        """Create state from flat array.

        Inverse of to_array(). Order is determined by _STATE_FIELDS.
        """
        kwargs = {}
        idx = 0
        for entry in _STATE_FIELDS:
            if isinstance(entry, tuple):
                name, size = entry
                kwargs[name] = y[idx : idx + size]
                idx += size
            else:
                kwargs[entry] = y[idx]
                idx += 1
        return cls(**kwargs)
    
    @property
    def pH(self) -> Float[Array, ""]:
        """Get pH from H+ concentration."""
        return -jnp.log10(self.pH_H)
    
    @property
    def X(self) -> Float[Array, ""]:
        """Get total biomass (sum of all regions)."""
        return self.a0 + self.a1 + self.a3 + self.a4


class ControlInputs(eqx.Module):
    """Manipulated variables from controller.
    
    Maps to MATLAB u struct in fctrl_indpensim.m (lines 444-466).
    
    Attributes:
        Fg: Aeration rate [m³/min]
        RPM: Agitator RPM
        Fs: Substrate feed rate [L/h]
        Foil: Oil feed rate [L/h]
        Fa: Acid flow rate [L/h]
        Fb: Base flow rate [L/h]
        Fc: Cooling water flow rate [L/h]
        Fh: Heating water flow rate [L/h]
        Fw: Water injection rate [L/h]
        Fpaa: PAA feed rate [L/h]
        pressure: Vessel head pressure [bar]
        viscosity: Viscosity input [cP]
        Fremoved: Discharge rate [L/h]
        NH3_shots: Ammonia shots [kg]
        Fault_ref: Fault reference flag
    """
    
    Fg: float = 60.0
    RPM: float = 100.0
    Fs: float = 30.0
    Foil: float = 22.0
    Fa: float = 0.0
    Fb: float = 0.0
    Fc: float = 0.0
    Fh: float = 0.0
    Fw: float = 0.0
    Fpaa: float = 5.0
    pressure: float = 1.0
    viscosity: float = 4.0
    Fremoved: float = 0.0
    NH3_shots: float = 0.0
    Fault_ref: int = 0


class Channel(eqx.Module):
    """Time series data channel.
    
    Maps to MATLAB channel struct created by createChannel.m.
    Holds time history for a single variable.
    
    Attributes:
        name: Channel description
        y_unit: Measurement unit
        t_unit: Time unit
        t: Time vector [h]
        y: Value vector
    """
    
    name: str
    y_unit: str
    t: Float[Array, "N"]
    y: Float[Array, "N"]
    t_unit: str = "h"
    t: Float[Array, "N"] = None
    y: Float[Array, "..."] = None
    
    @classmethod
    def create(
        cls,
        name: str,
        y_unit: str,
        n_samples: int,
        t_unit: str = "h",
        n_features: int | None = None,
    ) -> "Channel":
        """Create empty channel with preallocated arrays.

        If n_features is given, y is allocated as shape (n_samples, n_features)
        for vector-valued channels (e.g. Raman spectra).
        """
        y_shape = (n_samples,) if n_features is None else (n_samples, n_features)
        return cls(
            name=name,
            y_unit=y_unit,
            t_unit=t_unit,
            t=jnp.zeros(n_samples),
            y=jnp.zeros(y_shape),
        )


class BatchData(eqx.Module):
    """Complete batch data structure.
    
    Maps to MATLAB X batch struct created by createBatch.m.
    Contains all channels for manipulated variables and states.
    
    This is a large structure containing ~50 channels. Key channels:
    
    Primary States:
        S, DO2, X, P, V, Wt, pH, T, Q
        
    Biomass Regions:
        a0, a1, a3, a4
        
    Manipulated Variables:
        Fg, RPM, Fs, Foil, Fa, Fb, Fc, Fh, Fw, Fpaa, pressure, Fremoved
        
    Gas Phase:
        O2, CO2outgas, CO2_d, OUR, CER
        
    Additional:
        Viscosity, Culture_age, PAA, NH3, mu_P_calc, mu_X_calc
        n0-n9, nm, phi0 (vacuoles)
    """
    
    # Manipulated variables
    Fg: Channel
    RPM: Channel
    Fs: Channel
    Foil: Channel
    Fa: Channel
    Fb: Channel
    Fc: Channel
    Fh: Channel
    Fw: Channel
    Fpaa: Channel
    pressure: Channel
    Fremoved: Channel
    
    # Primary states
    S: Channel
    DO2: Channel
    X: Channel
    P: Channel
    V: Channel
    Wt: Channel
    pH: Channel
    T: Channel
    Q: Channel
    Viscosity: Channel
    Culture_age: Channel
    
    # Biomass regions
    a0: Channel
    a1: Channel
    a3: Channel
    a4: Channel
    
    # Vacuoles
    n0: Channel
    n1: Channel
    n2: Channel
    n3: Channel
    n4: Channel
    n5: Channel
    n6: Channel
    n7: Channel
    n8: Channel
    n9: Channel
    nm: Channel
    phi0: Channel
    
    # Gas phase
    O2: Channel
    CO2outgas: Channel
    CO2_d: Channel
    OUR: Channel
    CER: Channel
    
    # Additional states
    PAA: Channel
    NH3: Channel
    mu_P_calc: Channel
    mu_X_calc: Channel
    
    # Reference channels
    Fault_ref: Channel
    Control_ref: Channel
    Batch_ref: Channel
    
    # Offline measurements
    P_offline: Channel
    X_offline: Channel
    PAA_offline: Channel
    NH3_offline: Channel
    Viscosity_offline: Channel

    # Raman analytics channels (zero-filled when raman_enabled=False)
    Raman_Spec: Channel = None
    PAA_pred: Channel = None

    @classmethod
    def create(cls, h: float, T: float) -> "BatchData":
        """Create batch structure with preallocated channels.
        
        Args:
            h: Sampling time [h]
            T: Batch duration [h]
            
        Returns:
            BatchData with empty channels sized for simulation.
        """
        n_samples = int(T / h)
        
        def ch(name: str, unit: str) -> Channel:
            return Channel.create(name, unit, n_samples)
        
        return cls(
            # Manipulated variables
            Fg=ch("Aeration rate", "L/h"),
            RPM=ch("Agitator RPM", "RPM"),
            Fs=ch("Sugar feed rate", "L/h"),
            Foil=ch("Oil flow rate", "L/h"),
            Fa=ch("Acid flow rate", "L/h"),
            Fb=ch("Base flow rate", "L/h"),
            Fc=ch("Cooling water flow rate", "L/h"),
            Fh=ch("Heating water flow rate", "L/h"),
            Fw=ch("Water injection rate", "L/h"),
            Fpaa=ch("PAA flow rate", "L/h"),
            pressure=ch("Air head pressure", "bar"),
            Fremoved=ch("Discharge rate", "L/h"),
            
            # Primary states
            S=ch("Substrate concentration", "g/L"),
            DO2=ch("Dissolved oxygen", "mg/L"),
            X=ch("Biomass concentration", "g/L"),
            P=ch("Penicillin concentration", "g/L"),
            V=ch("Vessel volume", "L"),
            Wt=ch("Vessel weight", "kg"),
            pH=ch("pH", "pH"),
            T=ch("Temperature", "K"),
            Q=ch("Generated heat", "kJ"),
            Viscosity=ch("Viscosity", "cP"),
            Culture_age=ch("Culture age", "h"),
            
            # Biomass regions
            a0=ch("Biomass A0 (growing)", "g/L"),
            a1=ch("Biomass A1 (non-growing)", "g/L"),
            a3=ch("Biomass A3 (degenerated)", "g/L"),
            a4=ch("Biomass A4 (autolysed)", "g/L"),
            
            # Vacuoles
            n0=ch("Vacuole n0", "-"),
            n1=ch("Vacuole n1", "-"),
            n2=ch("Vacuole n2", "-"),
            n3=ch("Vacuole n3", "-"),
            n4=ch("Vacuole n4", "-"),
            n5=ch("Vacuole n5", "-"),
            n6=ch("Vacuole n6", "-"),
            n7=ch("Vacuole n7", "-"),
            n8=ch("Vacuole n8", "-"),
            n9=ch("Vacuole n9", "-"),
            nm=ch("Vacuole nm", "-"),
            phi0=ch("Mean vacuole volume", "-"),
            
            # Gas phase
            O2=ch("O2 off-gas", "%"),
            CO2outgas=ch("CO2 off-gas", "%"),
            CO2_d=ch("Dissolved CO2", "mg/L"),
            OUR=ch("Oxygen uptake rate", "g/min"),
            CER=ch("Carbon evolution rate", "g/h"),
            
            # Additional states
            PAA=ch("PAA concentration", "mg/L"),
            NH3=ch("Nitrogen concentration", "mg/L"),
            mu_P_calc=ch("Penicillin growth rate", "1/h"),
            mu_X_calc=ch("Biomass growth rate", "1/h"),
            
            # Reference channels
            Fault_ref=ch("Fault reference", "-"),
            Control_ref=ch("Control reference", "-"),
            Batch_ref=ch("Batch reference", "-"),
            
            # Offline measurements
            P_offline=ch("Offline penicillin", "g/L"),
            X_offline=ch("Offline biomass", "g/L"),
            PAA_offline=ch("Offline PAA", "mg/L"),
            NH3_offline=ch("Offline NH3", "mg/L"),
            Viscosity_offline=ch("Offline viscosity", "cP"),

            # Raman analytics
            Raman_Spec=Channel.create("Raman spectrum", "intensity", n_samples, n_features=2200),
            PAA_pred=ch("Predicted PAA (PLS)", "mg/L"),
        )


class BatchStatistics(NamedTuple):
    """Batch production statistics.

    Maps to MATLAB Xref.Stats in indpensim_run.m (lines 194-197).
    """

    penicillin_harvested_during_batch: float
    penicillin_harvested_end_of_batch: float
    penicillin_yield_total: float
    batch_length: float
