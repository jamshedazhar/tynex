# Tynex

**A minimal, auditable terminal coding agent harness in Python.**

The same agent loop backs the interactive TUI, the headless CLI, and an embeddable SDK. No Node runtime, no hard-coded model list, and no hidden approval layer.

![Tynex demo](https://raw.githubusercontent.com/jamshedazhar/tynex/main/assets/demo.svg)

## Install

```bash
uv tool install 'tynex[cli]'
tynex login
tynex
```

Try it without a key:

```bash
uvx --from 'tynex[cli]' tynex demo
```


## Why Tynex?

- **Python-first.** Use the CLI or import the same loop with `tynex.sdk`.
- **Provider-agnostic.** Anthropic, OpenAI-compatible endpoints, Gemini, GitHub Copilot, Ollama, and LM Studio through a shared catalog.
- **Auditable.** Permission decisions, plans, tool calls, and usage are in the session; checkpoints make edits reversible.
- **Practical.** Plan mode, budgets, MCP, compaction, skills, prompt templates, sessions, and cross-platform shell support.

Start with [Quickstart](quickstart.md), then read the [User guide](user-guide.md).
