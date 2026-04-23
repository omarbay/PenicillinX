"""Shared MCP server instance and state. Internal to tools/ package.

All tool modules import mcp, sessions, and _snapshots from here to
ensure a single shared instance across the entire tool surface.
"""

from __future__ import annotations

from typing import Dict

try:
    from mcp.server.fastmcp import FastMCP
except ImportError:
    raise ImportError(
        "MCP server requires the 'mcp' package. Install with: pip install mcp"
    )

from penicillin_gym.mcp.session import SessionManager

mcp = FastMCP(
    "IndPenSim Fermentation Simulator",
    instructions=(
        "Control a 100,000L industrial penicillin fermentation bioreactor. "
        "Manage substrate feeding, aeration, temperature, pH, and harvesting "
        "to maximize penicillin yield over a 230-hour batch."
    ),
)

sessions = SessionManager(max_sessions=50, ttl_seconds=7200)

# Snapshot storage: {snapshot_name: (session_id, deepcopy of stepper)}
_snapshots: Dict[str, tuple] = {}
