"""Backward-compatible entry point for MCP server.

Delegates to orchestrator.tools. All tool functions are re-exported
for scripts that import them by name (e.g., demos/mcp_agent_demo.py).

Usage:
    python -m orchestrator.mcp_tools          # stdio transport
    python -m orchestrator.mcp_tools --sse     # SSE transport

Requires: pip install mcp
"""

from __future__ import annotations

from orchestrator.tools._server import mcp, sessions, _snapshots  # noqa: F401
import orchestrator.tools  # noqa: F401 — triggers tool registration

# Re-export all tool functions for backward compatibility
from orchestrator.tools.lifecycle import (  # noqa: F401
    start_batch, start_batches, run_to_completion, run_to_hour,
)
from orchestrator.tools.observation import (  # noqa: F401
    observe_batch, observe_multiple, get_batch_summary,
    get_history, get_recipe, list_batches,
)
from orchestrator.tools.control import (  # noqa: F401
    adjust_feeds, adjust_environment, adjust_all, advance_time, harvest,
)
from orchestrator.tools.recipe import set_recipe  # noqa: F401
from orchestrator.tools.snapshots import (  # noqa: F401
    snapshot, restore, list_snapshots,
)
from orchestrator.tools.faults import (  # noqa: F401
    inject_fault, clear_fault, get_faults, get_events,
)
from orchestrator.tools.analysis import (  # noqa: F401
    compare_batches, get_phase, cost_summary,
)
from orchestrator.tools.experiment import run_experiment  # noqa: F401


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
