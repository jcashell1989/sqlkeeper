#!/usr/bin/env python3
"""Cursor hook adapter for offline SQL validation via sqlkeeper.

Supports Cursor's ``beforeMCPExecution``, ``beforeShellExecution``, and
``preToolUse`` hook events configured in ``.cursor/hooks.json``.

Reads the Cursor hook JSON payload from stdin, extracts SQL from supported MCP
SQL tool calls or shell SQL CLI commands, validates it offline with
``sqlkeeper check --json``, and prints Cursor's JSON decision payload:
``{"permission": "allow" | "deny", ...}``.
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


def _deny(reason: str, *, user_message: str | None = None) -> int:
    _emit(
        {
            "permission": "deny",
            "user_message": user_message or reason,
            "agent_message": reason,
        }
    )
    return 0


def _allow(
    *,
    user_message: str | None = None,
    agent_message: str | None = None,
    additional_context: str | None = None,
) -> int:
    response: dict[str, Any] = {"permission": "allow"}
    if user_message:
        response["user_message"] = user_message
    if agent_message:
        response["agent_message"] = agent_message
    if additional_context:
        response["additional_context"] = additional_context
    _emit(response)
    return 0


def handle_event(payload: dict[str, Any], argv: list[str] | None = None) -> int:
    """Process one Cursor hook payload and write the hook response."""
    config = parse_config(
        argv,
        description="Cursor hook adapter for offline SQL validation with sqlkeeper.",
    )

    event_name = str(payload.get("hook_event_name") or "").strip()

    if event_name == "beforeShellExecution" or (
        not event_name and "command" in payload and "tool_name" not in payload
    ):
        command = payload.get("command", "")
        if not isinstance(command, str):
            return _allow()
        extracted = extract_sql_from_shell(command)
    elif event_name in {"beforeMCPExecution", "preToolUse"} or "tool_name" in payload:
        tool_name = payload.get("tool_name")
        tool_input = payload.get("tool_input")
        if not isinstance(tool_name, str) or not tool_name.strip():
            return _allow()
        if tool_name.lower() in {"shell", "bash", "run_terminal_cmd"}:
            cmd_val = ""
            if isinstance(tool_input, dict):
                cmd_val = str(tool_input.get("command") or "")
            elif isinstance(tool_input, str):
                stripped = tool_input.strip()
                if stripped:
                    try:
                        parsed = json.loads(stripped)
                    except json.JSONDecodeError as exc:
                        return _deny(
                            f"SQL blocked by sqlkeeper hook: could not parse tool_input JSON for '{tool_name}': {exc}"
                        )
                    if isinstance(parsed, dict):
                        cmd_val = str(parsed.get("command") or "")
            extracted = extract_sql_from_shell(cmd_val)
        else:
            extracted = extract_sql_from_mcp(tool_name, tool_input, config)
    else:
        return _allow()

    if extracted.error:
        return _deny(f"SQL blocked by sqlkeeper hook: {extracted.error}")
    if not extracted.queries:
        return _allow()

    cwd = resolve_cwd(payload, fallback_env_var="CURSOR_PROJECT_DIR")
    outcome = check_queries(extracted.queries, config, cwd=cwd)
    if not outcome.allowed:
        return _deny(
            f"SQL blocked by sqlkeeper:\n{outcome.error}",
            user_message=f"SQL blocked by sqlkeeper: {outcome.error}",
        )

    if outcome.warnings:
        warning_text = format_warnings(outcome.warnings)
        if event_name == "preToolUse":
            return _allow(
                additional_context=(
                    f"{warning_text}\n"
                    "Query was allowed because strict mode is disabled. "
                    "Add the missing filter(s) or enable --strict to block."
                ),
            )
        return _allow(
            user_message=warning_text,
            agent_message=(
                f"{warning_text}\n"
                "Query was allowed because strict mode is disabled. "
                "Add the missing filter(s) or enable --strict to block."
            ),
        )
    return _allow()


def main(argv: list[str] | None = None) -> int:
    try:
        parse_config(
            argv,
            description="Cursor hook adapter for offline SQL validation with sqlkeeper.",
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
