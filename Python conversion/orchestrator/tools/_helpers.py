"""Shared helpers for MCP tool functions.

Provides:
- ``get_env_or_raise(session_id)`` — canonical session lookup with clear error.
- ``build_setpoint_action(**kwargs)`` — DRY factory for Action(mode="setpoint").
- ``@with_session`` — decorator that injects a validated env into tool functions.
"""

from __future__ import annotations

import functools
from typing import Optional

from orchestrator.schemas import Action
from orchestrator.tools._server import sessions


def get_env_or_raise(session_id: str):
    """Return the FermentationEnv for *session_id*, or raise KeyError.

    Centralises the ``sessions.get()`` call so every tool gets the same
    error message format and the validation lives in one place.

    Args:
        session_id: UUID string from start_batch.

    Returns:
        The live FermentationEnv.

    Raises:
        KeyError: If the session is missing or expired.
    """
    return sessions.get(session_id)


def build_setpoint_action(
    substrate_rate: Optional[float] = None,
    aeration_rate: Optional[float] = None,
    oil_rate: Optional[float] = None,
    paa_rate: Optional[float] = None,
    water_rate: Optional[float] = None,
    pressure: Optional[float] = None,
    harvest_rate: Optional[float] = None,
    t_setpoint: Optional[float] = None,
    ph_setpoint: Optional[float] = None,
    n_steps: int = 1,
) -> Action:
    """Construct an ``Action(mode="setpoint", ...)`` from keyword arguments.

    Avoids repeating the same ``Action(mode="setpoint", ...)`` literal across
    every tool function.  Only non-None fields are forwarded so the env's
    default SBC recipe fills any unspecified actuators.

    Args:
        substrate_rate: Glucose feed [L/h].
        aeration_rate: Aeration [m³/min].
        oil_rate: Oil feed [L/h].
        paa_rate: PAA feed [L/h].
        water_rate: Water injection [L/h].
        pressure: Head pressure [bar].
        harvest_rate: Product removal [L/h] (stored as negative internally).
        t_setpoint: Temperature setpoint [K].
        ph_setpoint: pH setpoint.
        n_steps: Number of steps to advance.

    Returns:
        Action with mode="setpoint".
    """
    return Action(
        mode="setpoint",
        fs_feed_rate=substrate_rate,
        fg_aeration=aeration_rate,
        foil_rate=oil_rate,
        fpaa_rate=paa_rate,
        fw_water=water_rate,
        pressure=pressure,
        fremoved=-abs(harvest_rate) if harvest_rate is not None else None,
        t_setpoint=t_setpoint,
        ph_setpoint=ph_setpoint,
        n_steps=n_steps,
    )


def with_session(fn):
    """Decorator that validates ``session_id`` and optionally exposes env.

    The decorated function must accept ``session_id`` as its first parameter.
    The decorator preserves that signature and verifies the session exists
    before dispatching to the underlying function.

    Usage::

        @mcp.tool()
        @with_session
        def my_tool(session_id: str, other_arg: str) -> dict:
            ...

    Raises:
        KeyError: If session_id is not found (propagated from get_env_or_raise).
    """
    @functools.wraps(fn)
    def wrapper(session_id: str, *args, **kwargs):
        get_env_or_raise(session_id)
        return fn(session_id, *args, **kwargs)
    return wrapper
