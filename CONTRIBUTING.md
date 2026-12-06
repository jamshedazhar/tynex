# Contributing to Tynex

Thanks for helping. Tynex is a Python 3.12+ project; the test suite is offline and must stay that way.

## Setup

```bash
uv sync
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

Use `uv run ruff format .` to write formatting. `uv run coverage run -m pytest` and `uv run coverage report` are available locally; CI enforces the test suite and lint on Linux and Windows across Python 3.12-3.14.

Build the docs with `uvx --from zensical==0.1.5 zensical serve`.

## Ground rules

- Never call a real provider or MCP server from the test suite. Use the `faux` provider and the fixtures in `tests/conftest.py`.
- Keep the base install lean: `httpx2` and `ripgrep-rs` only. CLI dependencies belong in the `cli` extra.
- Do not add hard-coded model IDs. Catalogs are fetched and cached.
- Preserve the single-file CLI (`src/tynex/cli.py`) unless a split is agreed on.
- Keep the README as the user-facing contract; update it when flags, settings, or provider behavior changes.
- Do not commit credentials, generated caches, or local session files.

## Areas

- `tynex.ai`: provider adapters, streaming, model registry.
- `tynex.agent`: agent loop, permissions, budgets.
- `tynex.coding`: tools, sessions, checkpoints, MCP, prompts, CLI.
- `tynex.tui`: prompt, selector, transcript.
- `tynex.sdk`: the embeddable `Agent` API.

`src/tynex/coding/agent_session.py` wires most behavior together; start there for session-level changes.

## Pull requests

- Keep changes focused and include tests for behavior changes.
- Run the commands above before opening a PR.
- Describe the user-visible change, the tests run, and any platform-specific behavior.
- Use a short, imperative commit subject, e.g. `tui: keep the prompt alive`.
- For security-sensitive reports, follow `SECURITY.md` instead of opening a public issue.
