#!/usr/bin/env python3
"""Claude Code PreToolUse hook adapter for offline SQL validation via sqlkeeper.

Reads Claude Code's PreToolUse JSON payload from stdin, extracts SQL from
supported MCP SQL tool calls or Bash SQL CLI commands, validates it offline
with ``sqlkeeper check --json``, and emits a structured PreToolUse JSON
decision on stdout.

- Blocked SQL, strict guardrail warnings, or checker failures fail closed with
  ``hookSpecificOutput.permissionDecision = "deny"``.
- Allowed SQL exits 0 without overriding Claude Code's own permission prompts;
  non-blocking guardrail warnings are surfaced in ``additionalContext``.
"""

from __future__ import annotations

import json
import sys
from typing import Any

from sqlkeeper_hook_common import (
    HookConfigError,
    check_queries,
    extract_sql_from_mcp,
    extract_sql_from_shell,
    format_warnings,
    parse_config,
    resolve_cwd,
)


def _emit(payload: dict[str, Any]) -> None:
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def _deny(reason: str) -> int:
    _emit(
        {
            "hookSpecificOutput": {
                "hookEventName": "PreToolUse",
                "permissionDecision": "deny",
                "permissionDecisionReason": reason,
            }
        }
    )
    return 0


def _allow(additional_context: str | None = None) -> int:
    if additional_context:
        _emit(
            {
                "hookSpecificOutput": {
                    "hookEventName": "PreToolUse",
                    "additionalContext": additional_context,
                }
            }
        )
    else:
        _emit({})
    return 0


def handle_event(payload: dict[str, Any], argv: list[str] | None = None) -> int:
    """Process one Claude Code PreToolUse payload and write the hook response."""
    config = parse_config(
        argv,
        description="Claude Code PreToolUse hook for offline SQL validation with sqlkeeper.",
    )

    tool_name = payload.get("tool_name")
    tool_input = payload.get("tool_input")
    if not isinstance(tool_name, str) or not tool_name.strip():
        return _allow()

    if tool_name == "Bash":
        command = tool_input.get("command", "") if isinstance(tool_input, dict) else ""
        if not isinstance(command, str):
            return _allow()
        extracted = extract_sql_from_shell(command)
    else:
        extracted = extract_sql_from_mcp(tool_name, tool_input, config)

    if extracted.error:
        return _deny(f"SQL blocked by sqlkeeper hook: {extracted.error}")
    if not extracted.queries:
        return _allow()

    cwd = resolve_cwd(payload, fallback_env_var="CLAUDE_PROJECT_DIR")
    outcome = check_queries(extracted.queries, config, cwd=cwd)
    if not outcome.allowed:
        return _deny(f"SQL blocked by sqlkeeper:\n{outcome.error}")

    if outcome.warnings:
        return _allow(additional_context=format_warnings(outcome.warnings))
    return _allow()


def main(argv: list[str] | None = None) -> int:
    try:
        # Validate CLI flags early (so --help works even without stdin).
        parse_config(
            argv,
            description="Claude Code PreToolUse hook for offline SQL validation with sqlkeeper.",
        )
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 0
    except HookConfigError as exc:
        return _deny(f"sqlkeeper hook configuration error: {exc}")

    try:
        raw = sys.stdin.read()
        if not raw.strip():
            return _deny("sqlkeeper hook error: empty stdin payload (expected JSON).")
        payload = json.loads(raw)
        if not isinstance(payload, dict):
            return _deny("sqlkeeper hook error: stdin payload must be a JSON object.")
        return handle_event(payload, argv)
    except json.JSONDecodeError as exc:
        return _deny(f"sqlkeeper hook error: invalid JSON on stdin: {exc}")
    except Exception as exc:
        return _deny(f"sqlkeeper hook unexpected error (fail closed): {exc}")


if __name__ == "__main__":
    raise SystemExit(main())
