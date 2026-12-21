"""Pydantic models for the penicillin_gym API.

Defines Observation, Action, and RewardInfo schemas with validation,
JSON serialization, and field documentation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Literal, Optional


@dataclass
class Observation:
    """What the agent sees after each step.

    All values are real-world units matching the simulator's output.
    """

    step: int
    time_hours: float
    done: bool
    # Primary process variables
    substrate: float  # S [g/L]
    dissolved_oxygen: float  # DO2 [mg/L]
    penicillin: float  # P [g/L]
    biomass: float  # X [g/L] (a0+a1+a3+a4)
    volume: float  # V [L]
    weight: float  # Wt [kg] (broth weight; not equal to volume)
    temperature: float  # T [K]
    ph: float  # pH scale (converted from H+)
    viscosity: float  # [cP]
    # Gas phase
    co2_offgas: float  # CO2 [%]
    o2_offgas: float  # O2 [%]
    # Chemicals
    paa: float  # PAA [mg/L]
    nh3: float  # NH3 [mg/L]
    # Growth rates
    mu_x: float  # biomass growth rate [1/h]
    mu_p: float  # penicillin growth rate [1/h]
    # Biomass regions
    a0: float  # growing biomass [g/L]
    a1: float  # non-growing biomass [g/L]
    a3: float  # degenerated biomass [g/L]
    a4: float  # autolysed biomass [g/L]
    # Current control actions (for agent awareness)
    current_feeds: Dict[str, float] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, d: Dict) -> Observation:
        """Create Observation from a stepper observation dict."""
        feeds = {}
        for key in ["Fs", "Fg", "Foil", "Fpaa", "Fw", "Fa", "Fb", "Fc", "Fh",
                     "pressure", "Fremoved"]:
            if key in d:
                feeds[key] = d[key]
        return cls(
            step=d["step"],
            time_hours=d["time_hours"],
            done=d["done"],
            substrate=d["substrate"],
            dissolved_oxygen=d["dissolved_oxygen"],
            penicillin=d["penicillin"],
            biomass=d["biomass"],
            volume=d["volume"],
            weight=d.get("weight", d["volume"]),
            temperature=d["temperature"],
            ph=d["ph"],
            viscosity=d["viscosity"],
            co2_offgas=d["co2_offgas"],
            o2_offgas=d["o2_offgas"],
            paa=d["paa"],
            nh3=d["nh3"],
            mu_x=d["mu_x"],
            mu_p=d["mu_p"],
            a0=d["a0"],
            a1=d["a1"],
            a3=d["a3"],
            a4=d["a4"],
            current_feeds=feeds,
        )

    def to_dict(self) -> Dict:
        """Serialize to flat dict for JSON."""
        d = {
            "step": self.step,
            "time_hours": self.time_hours,
            "done": self.done,
            "substrate": self.substrate,
            "dissolved_oxygen": self.dissolved_oxygen,
            "penicillin": self.penicillin,
            "biomass": self.biomass,
            "volume": self.volume,
            "weight": self.weight,
            "temperature": self.temperature,
            "ph": self.ph,
            "viscosity": self.viscosity,
            "co2_offgas": self.co2_offgas,
            "o2_offgas": self.o2_offgas,
            "paa": self.paa,
            "nh3": self.nh3,
            "mu_x": self.mu_x,
            "mu_p": self.mu_p,
            "a0": self.a0,
            "a1": self.a1,
            "a3": self.a3,
            "a4": self.a4,
        }
        d.update(self.current_feeds)
        return d


@dataclass
class Action:
    """What the agent can command.

    Two modes:
    - "setpoint": Agent adjusts recipe overrides and PID targets. PID handles pH/T.
    - "direct": Agent sets all actuators directly, bypassing PID.

    In setpoint mode, None values use the current SBC recipe default.
    """

    mode: Literal["setpoint", "direct"] = "setpoint"
    # Setpoint mode fields (None = use recipe default)
    fs_feed_rate: Optional[float] = None  # Substrate [L/h], 0-200
    fg_aeration: Optional[float] = None  # Aeration [m³/min], 0-100
    foil_rate: Optional[float] = None  # Oil [L/h], 0-50
    fpaa_rate: Optional[float] = None  # PAA [L/h], 0-150
    fw_water: Optional[float] = None  # Water [L/h], 0-1000
    pressure: Optional[float] = None  # Head pressure [bar], 0-1.2
    t_setpoint: Optional[float] = None  # Temperature target [K]
    ph_setpoint: Optional[float] = None  # pH target
    fremoved: Optional[float] = None  # Harvest rate [L/h], 0-5000
    # Direct mode fields (bypass PID)
    fa_acid: Optional[float] = None  # Acid [L/h]
    fb_base: Optional[float] = None  # Base [L/h]
    fc_cooling: Optional[float] = None  # Cooling [L/h]
    fh_heating: Optional[float] = None  # Heating [L/h]
    # How many steps to advance (1 step = 0.2h = 12 min)
    n_steps: int = 1


@dataclass
class RewardInfo:
    """Reward signal returned by pluggable reward functions."""

    total: float
    components: Dict[str, float] = field(default_factory=dict)


# Action space info for agents to understand valid ranges
ACTION_SPACE_INFO = {
    "fs_feed_rate": {"min": 0, "max": 200, "unit": "L/h", "desc": "Substrate (glucose) feed rate"},
    "fg_aeration": {"min": 0, "max": 100, "unit": "m3/min", "desc": "Aeration rate"},
    "foil_rate": {"min": 0, "max": 50, "unit": "L/h", "desc": "Oil feed rate"},
    "fpaa_rate": {"min": 0, "max": 150, "unit": "L/h", "desc": "Phenylacetic acid feed rate"},
    "fw_water": {"min": 0, "max": 1000, "unit": "L/h", "desc": "Water injection rate"},
    "pressure": {"min": 0.0, "max": 1.2, "unit": "bar", "desc": "Vessel head pressure"},
    "t_setpoint": {"min": 293, "max": 308, "unit": "K", "desc": "Temperature setpoint"},
    "ph_setpoint": {"min": 5.0, "max": 8.0, "unit": "", "desc": "pH setpoint"},
    "fremoved": {"min": -5000, "max": 0, "unit": "L/h", "desc": "Product harvest rate (negative = outflow)"},
    "fa_acid": {"min": 0, "max": 225, "unit": "L/h", "desc": "Acid flow rate (direct mode)"},
    "fb_base": {"min": 0, "max": 225, "unit": "L/h", "desc": "Base flow rate (direct mode)"},
    "fc_cooling": {"min": 0, "max": 1500, "unit": "L/h", "desc": "Cooling water flow (direct mode)"},
    "fh_heating": {"min": 0, "max": 1500, "unit": "L/h", "desc": "Heating water flow (direct mode)"},
}
