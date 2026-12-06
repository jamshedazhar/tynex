# Security

## Reporting

Please use GitHub's private vulnerability reporting:

<https://github.com/jamshedazhar/tynex/security/advisories/new>

Do not open a public issue for a vulnerability. Include the affected version, platform, a minimal reproduction, and the impact you believe it has.

## Supported versions

Security fixes target the latest release and `main`. Older releases may not receive patches.

## Security model

Tynex is a local coding agent, not a sandbox:

- The workspace guard confines file tools to the directory Tynex was started in and rejects paths that resolve outside the workspace, including via `..`, absolute paths, or symlinks. It is a guard against mistakes and prompt injection, not an operating-system boundary.
- `permissions.toml` and the approval modes decide which tool calls run. They do not make untrusted code safe. Shell commands run with the permissions of the user who started Tynex.
- Project settings, `permissions.toml`, `extensions/*.py`, prompts, skills, and context files load at startup when project discovery is on. Extensions are Python and run before the permission gate. Use `--no-project` for untrusted checkouts, or run Tynex in a container. It also disables built-in skill and prompt discovery.
- MCP servers and custom OpenAI-compatible endpoints are third-party code and network destinations. Review them before enabling them.
- For untrusted repositories or unattended runs, use a container or disposable VM, a read-only checkout where possible, explicit permission rules, and a budget cap. Do not use `--permission-mode bypass` on a host you care about.

API keys can be stored in `~/.tynex/agent/auth.json` (owner-only permissions), `settings.apiKeys`, or provider environment variables. Never paste keys into a prompt or a committed settings file.

Releases are published from GitHub Actions with PyPI Trusted Publishing and PEP 740 provenance. Check the provenance panel on the PyPI release page before installing a release you do not trust.
