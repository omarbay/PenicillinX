"""penicillin_gym.mcp — MCP server and tool handlers.

Importing this package triggers @mcp.tool() registration for all tool modules
when the 'mcp' extra is installed.  Submodules that don't require the mcp
package (e.g. formatting) can be imported freely without it.

Launch server with: python -m penicillin_gym.mcp

Requires: pip install penicillin-gym[mcp]
"""

try:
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
except ImportError:
    # mcp package not installed — tool registration skipped.
    # Utility submodules (formatting, session, etc.) remain importable.
    pass
