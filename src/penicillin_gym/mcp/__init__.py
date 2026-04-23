"""penicillin_gym.mcp — MCP server and tool handlers.

Importing this package triggers @mcp.tool() registration for all tool modules.
Launch server with: python -m penicillin_gym.mcp

Requires: pip install penicillin-gym[mcp]
"""

from penicillin_gym.mcp import (  # noqa: F401 — trigger @mcp.tool() registration
    lifecycle,
    observation,
    control,
    recipe,
    snapshots,
    faults,
    analysis,
    experiment,
)
