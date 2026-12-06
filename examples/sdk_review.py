"""Read-only review through the SDK.

Run with a configured provider:

    uv run python examples/sdk_review.py "review the current branch"
"""

from __future__ import annotations

import sys

from tynex.sdk import Agent

prompt = sys.argv[1] if len(sys.argv) > 1 else "review the current branch for bugs and missing tests"

agent = Agent(
    model=None,
    coding_tools=["read", "grep", "ls"],
    permission_mode="plan",
    checkpoints=False,
    mcp=False,
    load_project=False,
)
result = agent.run(prompt)
print(result.text or result.messages[-1].text())
if result.limit_reason:
    print(f"\nstopped: {result.limit_reason}", file=sys.stderr)
