"""MCP tool registration aggregator.

Importing this module registers all @mcp.tool() decorators with the
shared FastMCP instance from _server.py.
"""

from orchestrator.tools import (  # noqa: F401
    lifecycle,
    observation,
    control,
    recipe,
    snapshots,
    faults,
    analysis,
    experiment,
)
