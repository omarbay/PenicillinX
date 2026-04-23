"""Tests for recipe override persistence across tool operations."""

from __future__ import annotations

import uuid

import pytest
mcp = pytest.importorskip("mcp", reason="mcp extra not installed")

from penicillin_gym.mcp._server import sessions, _snapshots
from penicillin_gym.mcp.lifecycle import start_batch
from penicillin_gym.mcp.control import advance_time
from penicillin_gym.mcp.observation import observe_batch
from penicillin_gym.mcp.recipe import set_recipe
from penicillin_gym.mcp.snapshots import snapshot, restore


def _cleanup_session(session_id: str) -> None:
    try:
        sessions.delete(session_id)
    except KeyError:
        pass


def test_recipe_override_persists_through_time_advance_and_restore():
    """Recipe overrides remain active over time and snapshot restore."""
    snap_name = f"recipe-{uuid.uuid4().hex}"

    started = start_batch(batch_length=6.0, seed=321, faults=0)
    sid = started["session_id"]
    restored_sid = None

    try:
        set_recipe(sid, substrate_rate=111.0, aeration_rate=22.0)

        before = observe_batch(sid)
        assert before["recipe_defaults"]["Fs"] == 111.0
        assert before["recipe_defaults"]["Fg"] == 22.0

        advance_time(sid, n_steps=3)
        mid = observe_batch(sid)
        assert mid["recipe_defaults"]["Fs"] == 111.0
        assert mid["recipe_defaults"]["Fg"] == 22.0

        snapshot(sid, snap_name)
        restored = restore(snap_name)
        restored_sid = restored["session_id"]

        after_restore = observe_batch(restored_sid)
        assert after_restore["recipe_defaults"]["Fs"] == 111.0
        assert after_restore["recipe_defaults"]["Fg"] == 22.0
    finally:
        _snapshots.pop(snap_name, None)
        _cleanup_session(sid)
        if restored_sid is not None:
            _cleanup_session(restored_sid)
