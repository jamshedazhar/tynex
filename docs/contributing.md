# Contributing

See [CONTRIBUTING.md](https://github.com/jamshedazhar/tynex/blob/main/CONTRIBUTING.md) for setup, ground rules, and pull-request expectations.

## Architecture

- `tynex.ai`: provider adapters, streaming, model registry.
- `tynex.agent`: agent loop, permissions, budgets.
- `tynex.coding`: tools, sessions, checkpoints, MCP, prompts, CLI.
- `tynex.tui`: interactive terminal UI.
- `tynex.sdk`: embedded `Agent` API.

`src/tynex/coding/agent_session.py` wires the model, tools, MCP, permissions, prompts, and sessions. Start there for behavior changes.

## Local checks

```bash
uv sync
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

The suite is offline. Use the `faux` provider and `tests/conftest.py` fixtures; do not call real providers or MCP servers.

Build the documentation site locally with:

```bash
uvx --from zensical==0.1.5 zensical serve
```
