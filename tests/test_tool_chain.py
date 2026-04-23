"""Integration tests for the MCP tool lifecycle."""

from __future__ import annotations

import uuid

import pytest
mcp = pytest.importorskip("mcp", reason="mcp extra not installed")

from penicillin_gym.mcp._server import sessions, _snapshots
from penicillin_gym.mcp.lifecycle import start_batch, run_to_hour
from penicillin_gym.mcp.control import adjust_feeds
from penicillin_gym.mcp.observation import observe_batch
from penicillin_gym.mcp.faults import inject_fault
from penicillin_gym.mcp.snapshots import snapshot, restore


def _cleanup_session(session_id: str) -> None:
    try:
        sessions.delete(session_id)
    except KeyError:
        pass


def test_mcp_tool_chain_lifecycle():
    """start -> control -> observe -> snapshot -> restore lifecycle."""
    snap_name = f"tool-chain-{uuid.uuid4().hex}"

    started = start_batch(batch_length=4.0, seed=123, faults=0)
    sid = started["session_id"]
    restored_sid = None

    try:
        adjusted = adjust_feeds(sid, substrate_rate=70.0, aeration_rate=25.0)
        assert adjusted["observation"]["step"] >= 2

        observed = observe_batch(sid)
        assert "observation" in observed
        assert "recipe_defaults" in observed

        snap = snapshot(sid, snap_name)
        assert snap["snapshot_name"] == snap_name

        restored = restore(snap_name, clear_faults=True, clear_matlab_faults=True)
        restored_sid = restored["session_id"]
        assert restored_sid != sid

        advanced = run_to_hour(restored_sid, target_hour=1.0)
        assert advanced["observation"]["time_hours"] >= 1.0
    finally:
        _snapshots.pop(snap_name, None)
        _cleanup_session(sid)
        if restored_sid is not None:
            _cleanup_session(restored_sid)


def test_fault_injection_rejects_unknown_variable():
    started = start_batch(batch_length=2.0, seed=456, faults=0)
    sid = started["session_id"]
    try:
        import pytest

        with pytest.raises(ValueError, match="Invalid fault variable"):
            inject_fault(sid, variable="unknown_var", stuck_value=1.0)
    finally:
        _cleanup_session(sid)
