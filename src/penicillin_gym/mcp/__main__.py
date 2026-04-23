"""Backward-compatible entry point for MCP server.

Delegates to orchestrator.tools. All tool functions are re-exported
for scripts that import them by name (e.g., demos/mcp_agent_demo.py).

Usage:
    python -m orchestrator.mcp_tools          # stdio transport
    python -m orchestrator.mcp_tools --sse     # SSE transport

Requires: pip install mcp
"""

from __future__ import annotations

from penicillin_gym.mcp._server import mcp, sessions, _snapshots  # noqa: F401
import penicillin_gym.mcp  # noqa: F401 — triggers tool registration

# Re-export all tool functions for backward compatibility
from penicillin_gym.mcp.lifecycle import (  # noqa: F401
    start_batch, start_batches, run_to_completion, run_to_hour,
)
from penicillin_gym.mcp.observation import (  # noqa: F401
    observe_batch, observe_multiple, get_batch_summary,
    get_history, get_recipe, list_batches,
)
from penicillin_gym.mcp.control import (  # noqa: F401
    adjust_feeds, adjust_environment, adjust_all, advance_time, harvest,
)
from penicillin_gym.mcp.recipe import set_recipe  # noqa: F401
from penicillin_gym.mcp.snapshots import (  # noqa: F401
    snapshot, restore, list_snapshots,
)
from penicillin_gym.mcp.faults import (  # noqa: F401
    inject_fault, clear_fault, get_faults, get_events,
)
from penicillin_gym.mcp.analysis import (  # noqa: F401
    compare_batches, get_phase, cost_summary,
)
from penicillin_gym.mcp.experiment import run_experiment  # noqa: F401


def main():
    """Run the MCP server (stdio transport by default)."""
    import sys

    n_tools = len(mcp._tool_manager._tools)
    print(
        f"[IndPenSim MCP] Server starting — {n_tools} tools registered. "
        "Waiting for client connection...",
        file=sys.stderr,
        flush=True,
    )
    if "--sse" in sys.argv:
        mcp.run(transport="sse")
    else:
        mcp.run()


if __name__ == "__main__":
    main()
