"""FermentationEnv — gym-like environment for step-by-step fermentation control.

Thin wrapper around penicillin_gym.sim.api stepper functions. All simulator access
goes through penicillin_gym.sim.api — this module never imports from sim internals.

Usage:
    env = FermentationEnv(seed=42)
    obs = env.reset()
    obs, reward, done, info = env.step(Action(fs_feed_rate=50.0))
"""

from __future__ import annotations

import logging
from typing import Dict, Optional, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

from penicillin_gym.sim.api import (
    SimulationConfig,
    BatchResult,
    StepperState,
    create_stepper,
    step_simulation,
    stepper_to_batch_result,
    stepper_to_dataframe,
    get_observation_from_stepper,
    get_recipe_defaults,
    set_recipe_overrides,
)
from penicillin_gym.sim.core.types import ControlInputs
from penicillin_gym.env.schemas import Action, Observation, RewardInfo, ACTION_SPACE_INFO
from penicillin_gym.env.rewards import RewardFn, no_reward

# Maps Action field names to SBC recipe keys for setpoint mode feed overrides
_SETPOINT_FEED_MAP = {
    "fs_feed_rate": "Fs",
    "fg_aeration": "Fg",
    "foil_rate": "Foil",
    "fpaa_rate": "Fpaa",
    "fw_water": "Fw",
    "pressure": "pressure",
    "fremoved": "F_discharge",
}


class FermentationEnv:
    """Gym-like environment wrapping IndPenSim step-by-step simulation.

    The environment provides:
    - reset() / step() interface for RL and LLM agents
    - Pluggable reward functions (default: no reward)
    - Two action modes: "setpoint" (PID handles pH/T) and "direct" (full control)
    - run_to_completion() fast path for finishing with default recipe
    - History export as DataFrame

    All simulator access goes through penicillin_gym.sim.api — the boundary rule.
    """

    def __init__(
        self,
        config: Optional[SimulationConfig] = None,
        reward_fn: Optional[RewardFn] = None,
        seed: Optional[int] = None,
        **overrides,
    ):
        """Create a FermentationEnv.

        Args:
            config: Simulation configuration. Defaults to SimulationConfig().
            reward_fn: Reward function. Defaults to no_reward (zero reward).
            seed: Random seed (overrides config.seed if both provided).
            **overrides: Override any SimulationConfig field, e.g. faults=3.
        """
        self._config = config
        self._seed = seed
        self._overrides = overrides
        self._reward_fn: RewardFn = reward_fn or no_reward
        self._stepper: Optional[StepperState] = None
        self._prev_obs: Optional[Observation] = None
        self._step_count: int = 0

    def reset(self, seed: Optional[int] = None) -> Observation:
        """Initialize (or re-initialize) the fermentation batch.

        Args:
            seed: Override seed for this reset. Falls back to constructor seed.

        Returns:
            Initial observation of the bioreactor state.
        """
        effective_seed = seed if seed is not None else self._seed
        self._stepper = create_stepper(
            config=self._config,
            seed=effective_seed,
            **self._overrides,
        )
        self._step_count = 0
        self._prev_obs = None
        return self._make_observation()

    def step(
        self, action: Optional[Action] = None
    ) -> Tuple[Observation, RewardInfo, bool, Dict]:
        """Advance the simulation by one or more timesteps.

        Args:
            action: Control action. None = use default SBC recipe + PID.
                In setpoint mode, None fields use recipe defaults.
                In direct mode, all actuators must be specified.

        Returns:
            Tuple of (observation, reward_info, done, info_dict).

        Raises:
            RuntimeError: If reset() has not been called.
        """
        if self._stepper is None:
            raise RuntimeError("Call reset() before step().")

        n_steps = action.n_steps if action is not None else 1
        inputs, use_pid, T_sp, pH_sp, feed_ovr = self._resolve_action(action)

        for _ in range(n_steps):
            if self._stepper.done:
                break
            try:
                self._stepper = step_simulation(
                    self._stepper,
                    inputs=inputs,
                    use_pid=use_pid,
                    T_setpoint=T_sp,
                    pH_setpoint=pH_sp,
                    feed_overrides=feed_ovr,
                )
            except (ValueError, RuntimeError) as exc:
                # ODE solver failed (e.g. extreme concentrations at low volume,
                # or diffrax max_steps exceeded — JAX wraps that in ValueError
                # via its callback mechanism). Stop advancing and mark done.
                logger.warning(
                    "Solver failure at step %d — ending batch early: %s",
                    self._stepper.k,
                    exc,
                    exc_info=True,
                )
                self._stepper.done = True
                break

        obs = self._make_observation()
        reward = self._reward_fn(obs, self._prev_obs, action)
        self._prev_obs = obs
        self._step_count += n_steps

        done = self._stepper.done
        info = {
            "step": self._stepper.k,
            "time_hours": obs.time_hours,
        }

        return obs, reward, done, info

    def get_observation(self) -> Observation:
        """Get the current observation without advancing time.

        Raises:
            RuntimeError: If reset() has not been called.
        """
        if self._stepper is None:
            raise RuntimeError("Call reset() before get_observation().")
        return self._make_observation()

    def get_history(self) -> pd.DataFrame:
        """Export trajectory history as a pandas DataFrame.

        Raises:
            RuntimeError: If reset() has not been called.
        """
        if self._stepper is None:
            raise RuntimeError("Call reset() before get_history().")
        return stepper_to_dataframe(self._stepper)

    def run_to_completion(self) -> BatchResult:
        """Run remaining steps with default recipe and return full BatchResult.

        After this call, the env retains the completed stepper with full
        history — get_history(), cost_summary(), compare_batches() etc.
        all reflect the final state.

        Raises:
            RuntimeError: If reset() has not been called.
        """
        if self._stepper is None:
            raise RuntimeError("Call reset() before run_to_completion().")
        result, self._stepper = stepper_to_batch_result(self._stepper)
        return result

    def set_recipe(self, overrides: Optional[Dict[str, float]] = None) -> None:
        """Set persistent recipe overrides applied every step.

        These override the SBC recipe defaults for any specified variable.
        Unspecified variables continue to use the SBC recipe.
        Pass None or {} to clear all overrides and revert to default recipe.

        Valid keys: Fs, Fg, Foil, pressure, F_discharge, Fw, Fpaa.

        Args:
            overrides: Dict of recipe overrides, or None to clear.

        Raises:
            RuntimeError: If reset() has not been called.
        """
        if self._stepper is None:
            raise RuntimeError("Call reset() before set_recipe().")
        set_recipe_overrides(self._stepper, overrides)

    def get_recipe_defaults(self) -> Dict[str, float]:
        """Get SBC recipe setpoints for the current step.

        Returns:
            Dict with keys: Fs, Fg, Foil, pressure, F_discharge, Fw, Fpaa.

        Raises:
            RuntimeError: If reset() has not been called.
        """
        if self._stepper is None:
            raise RuntimeError("Call reset() before get_recipe_defaults().")
        return get_recipe_defaults(self._stepper)

    @staticmethod
    def action_space_info() -> Dict:
        """Return valid ranges and descriptions for each action field."""
        return ACTION_SPACE_INFO

    @property
    def done(self) -> bool:
        """Whether the batch is complete."""
        if self._stepper is None:
            return False
        return self._stepper.done

    @property
    def config(self) -> Optional[SimulationConfig]:
        """The active simulation config (None before reset)."""
        if self._stepper is None:
            return self._config
        return self._stepper.config

    # ---- Internal helpers ----

    def _make_observation(self) -> Observation:
        """Build an Observation from current stepper state."""
        obs_dict = get_observation_from_stepper(self._stepper)
        return Observation.from_dict(obs_dict)

    @staticmethod
    def _validate_action(action: Action) -> None:
        """Raise ValueError if any action field is outside its valid range.

        Validates against ACTION_SPACE_INFO bounds.  Only non-None fields are
        checked so that partial setpoint actions remain valid.
        """
        for field_name, bounds in ACTION_SPACE_INFO.items():
            val = getattr(action, field_name, None)
            if val is None:
                continue
            lo, hi = bounds["min"], bounds["max"]
            if not (lo <= val <= hi):
                raise ValueError(
                    f"Action field '{field_name}' = {val} is outside "
                    f"valid range [{lo}, {hi}] {bounds['unit']}"
                )

    def _resolve_action(
        self, action: Optional[Action]
    ) -> Tuple[Optional[ControlInputs], bool, Optional[float], Optional[float], Optional[Dict]]:
        """Convert an Action to step_simulation parameters.

        Returns:
            (inputs, use_pid, T_setpoint, pH_setpoint, feed_overrides)
            - inputs=None + feed_overrides=None → default SBC recipe + PID
            - inputs=None + feed_overrides=dict → recipe with overrides + PID
            - inputs=ControlInputs → direct actuator control, no PID
        """
        if action is None:
            return None, True, None, None, None

        self._validate_action(action)

        if action.mode == "setpoint":
            # Collect non-None feed overrides
            overrides = {
                sbc_key: getattr(action, act_key)
                for act_key, sbc_key in _SETPOINT_FEED_MAP.items()
                if getattr(action, act_key) is not None
            }
            feed_ovr = overrides if overrides else None
            return None, True, action.t_setpoint, action.ph_setpoint, feed_ovr

        else:
            # Direct mode: bypass PID, set all actuators
            inputs = ControlInputs(
                Fs=action.fs_feed_rate or 0.0,
                Fg=action.fg_aeration or 0.0,
                Foil=action.foil_rate or 0.0,
                Fpaa=action.fpaa_rate or 0.0,
                Fw=action.fw_water or 0.0,
                Fa=action.fa_acid or 0.0,
                Fb=action.fb_base or 0.0,
                Fc=action.fc_cooling or 0.0,
                Fh=action.fh_heating or 0.0,
                pressure=action.pressure or 1.0,
                Fremoved=action.fremoved or 0.0,
                RPM=100.0,
                viscosity=4.0,
                NH3_shots=0.0,
                Fault_ref=0.0,
            )
            return inputs, False, None, None, None
