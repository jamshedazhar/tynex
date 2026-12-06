# Quickstart

Requires Python 3.12 or newer.

## Install

Use an isolated tool install:

```bash
uv tool install 'tynex[cli]'
# or
pipx install 'tynex[cli]'
# or
pip install 'tynex[cli]'
```

`pip install tynex` installs the embedding SDK only. The `cli` extra adds the terminal UI.

## Try without a key

```bash
tynex demo
```

The demo runs a scripted offline session through the real agent loop. It does not call a provider or require a network connection.

## Connect a provider

```bash
tynex login
```

Pick OAuth, an API key, or a custom OpenAI-compatible endpoint. You can also sign in by provider id:

```bash
tynex login anthropic
tynex login zai
```

See [Providers](providers.md) for the catalog, local endpoints, and custom provider configuration.

## First session

```bash
tynex "explain @src/tynex/cli.py"
tynex -p "list the TODO comments"
tynex --json "summarize main.py" > events.jsonl
```

Useful first checks:

```bash
tynex doctor          # Python, config, credentials, catalog, shell, workspace
tynex init            # project .tynex settings/permissions and AGENTS.md
tynex models --configured
```

## TUI basics

- `/` opens the command menu; `@` completes workspace files.
- `/model` picks a provider and model.
- `/plan` starts read-only investigation; `/approve` accepts the plan.
- `Esc` interrupts a turn; text typed during a turn is queued as steering.
- `Ctrl+O` expands the last tool block.

Read the [User guide](user-guide.md) for permissions, sessions, MCP, compaction, and checkpoints.
