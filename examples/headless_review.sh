#!/usr/bin/env bash
set -euo pipefail

# Read-only review with no session file. Use a provider key in the environment
# or run `tynex login` first.
prompt="${1:-review the current branch against main for bugs, security issues, and missing tests}"

exec tynex -p --no-session --no-mcp --no-project --plan "$prompt"
