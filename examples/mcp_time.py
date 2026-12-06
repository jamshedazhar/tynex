"""Call an MCP server from the SDK.

Requires `uvx` on PATH (the time server is downloaded by uv).
"""

from __future__ import annotations

from tynex.sdk import Agent, McpServerConfig

agent = Agent(
    model=None, coding_tools=[], mcp_servers=[McpServerConfig(name="time", command="uvx", args=["mcp-server-time"])]
)
result = agent.run("What time is it in UTC?")
print(result.text)
