"""Release checks for the composite action."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_action_defaults_to_project_isolation():
    text = (ROOT / "action.yml").read_text(encoding="utf-8")
    assert 'default: "false"' in text
    assert "args+=(--no-project)" in text
    assert "permission-mode|no-project|no-session|no-mcp|model|plan" in text
    assert '"${args[@]}" -- "$TYNEX_PROMPT"' in text
