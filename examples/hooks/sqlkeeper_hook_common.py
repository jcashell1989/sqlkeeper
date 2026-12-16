"""Shared stdlib-only helpers for sqlkeeper editor hook scripts (Claude Code & Cursor).

This module intentionally uses only the Python standard library so hook scripts
can run directly with ``python3`` without installing extra packages.
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import re
import shlex
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_SQL_MCP_TOOLS: tuple[str, ...] = (
    "query",
    "read_query",
    "write_query",
    "run_query",
    "execute_query",
    "execute_sql",
    "run_sql",
    "sql_query",
    "select_query",
)

# SQLKeeper's own non-query knowledge/discovery tools never execute SQL.
_NON_QUERY_SQLKEEPER_TOOLS: frozenset[str] = frozenset(
    {
        "get_knowledge",
        "discover_tables",
        "get_table_schema",
        "save_learning",
        "update_learning",
        "deprecate_learning",
        "propose_learning",
        "validate_knowledge",
    }
)

DEFAULT_SQL_ARG_NAMES: tuple[str, ...] = ("sql", "query", "statement", "sql_query")
_UNAMBIGUOUS_SQL_ARG_NAMES: frozenset[str] = frozenset({"sql", "sql_query", "statement"})

SUPPORTED_SQL_CLIS: frozenset[str] = frozenset(
    {"psql", "sqlite3", "duckdb", "mysql", "mariadb", "trino", "snowsql", "bq"}
)

_ENV_ASSIGNMENT_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*=.*$")
_SHELL_SEPARATORS: frozenset[str] = frozenset({"&&", "||", "|", ";", "&", "\n", "(", ")"})
_SHELL_REDIRECTS: frozenset[str] = frozenset(
    {
        ">",
        ">>",
        "<",
        "<<",
        "<<<",
        ">&",
        "<&",
        "2>",
        "2>>",
        "2>&",
        "&>",
        "&>>",
        "1>",
        "1>>",
        "1>&",
    }
)
_SQL_CLI_MENTION_RE = re.compile(
    r"(?:^|[\s;|&(`$])(?:\S*/)?(psql|sqlite3|duckdb|mysql|mariadb|trino|snowsql|bq)(?:$|[\s;|&)`])"
)
_ENV_VALUE_FLAGS: frozenset[str] = frozenset({"-u", "--unset", "-C", "--chdir", "-S", "--split-string", "-P"})
_PSQL_VALUE_SHORT_FLAGS: frozenset[str] = frozenset(
    {"d", "f", "F", "h", "L", "o", "p", "P", "R", "T", "U", "v"}
)
_MYSQL_VALUE_SHORT_FLAGS: frozenset[str] = frozenset({"u", "h", "P", "D", "S", "I"})
_MYSQL_OPTIONAL_VALUE_SHORT_FLAGS: frozenset[str] = frozenset({"p"})
_SNOWSQL_VALUE_SHORT_FLAGS: frozenset[str] = frozenset(
    {"a", "u", "d", "s", "r", "w", "c", "f", "o", "D", "h", "p"}
)

_TRUTHY_VALUES: frozenset[str] = frozenset({"1", "true", "yes", "on"})


class HookConfigError(ValueError):
    """Raised when hook CLI arguments or environment variables are invalid."""


@dataclass(frozen=True)
class HookConfig:
    """Resolved runtime configuration for a sqlkeeper hook adapter."""

    sqlkeeper_cmd: tuple[str, ...] = ("sqlkeeper",)
    strict: bool = False
    dialect: str | None = None
    config_path: str | None = None
    timeout: float = 10.0
    mcp_tools: tuple[str, ...] | None = None
    sql_args: tuple[str, ...] = DEFAULT_SQL_ARG_NAMES


@dataclass(frozen=True)
class ExtractionResult:
    """Outcome of extracting SQL query string(s) from a tool invocation."""

    queries: tuple[str, ...] = ()
    error: str | None = None
    source: str = "none"


@dataclass(frozen=True)
class CheckOutcome:
    """Result of validating one or more SQL queries with ``sqlkeeper check --json``."""

    allowed: bool
    error: str | None = None
    warnings: tuple[str, ...] = ()
    checked_count: int = 0
    dialect: str = ""
    raw_results: tuple[dict[str, Any], ...] = field(default_factory=tuple)


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in _TRUTHY_VALUES


def _split_csv(value: str | None) -> tuple[str, ...]:
    if not value:
        return ()
    return tuple(item.strip() for item in value.split(",") if item.strip())


def build_arg_parser(description: str) -> argparse.ArgumentParser:
    """Create the shared CLI argument parser for hook adapters."""
    parser = argparse.ArgumentParser(description=description, add_help=True)
    parser.add_argument(
        "--strict",
        action="store_true",
        default=None,
        help="Block queries when guardrail warnings fire (env: SQLKEEPER_HOOK_STRICT=1).",
    )
    parser.add_argument(
        "--dialect",
        default=None,
        help="Forward --dialect to sqlkeeper (env: SQLKEEPER_HOOK_DIALECT).",
    )
    parser.add_argument(
        "--config",
        dest="config_path",
        default=None,
        help="Forward --config PATH to sqlkeeper (env: SQLKEEPER_HOOK_CONFIG).",
    )
    parser.add_argument(
        "--sqlkeeper-cmd",
        default=None,
        help=(
            "Command used to invoke sqlkeeper, e.g. 'sqlkeeper' or 'uvx sqlkeeper' "
            "(env: SQLKEEPER_HOOK_CMD)."
        ),
    )
    parser.add_argument(
        "--timeout",
        default=None,
        help="Subprocess timeout in seconds for sqlkeeper check (default: 10, env: SQLKEEPER_HOOK_TIMEOUT).",
    )
    parser.add_argument(
        "--mcp-tool",
        dest="mcp_tools",
        action="append",
        default=None,
        help=(
            "MCP tool name or glob pattern to inspect (repeatable; "
            "env: SQLKEEPER_HOOK_MCP_TOOLS comma-separated)."
        ),
    )
    parser.add_argument(
        "--sql-arg",
        dest="sql_args",
        action="append",
        default=None,
        help=(
            "JSON input key(s) carrying SQL in MCP tool inputs (repeatable; "
            "env: SQLKEEPER_HOOK_SQL_ARGS comma-separated)."
        ),
    )
    return parser


def parse_config(argv: list[str] | None, *, description: str) -> HookConfig:
    """Parse CLI arguments and environment variables into a HookConfig."""
    parser = build_arg_parser(description)
    try:
        ns = parser.parse_args(argv)
    except SystemExit as exc:
        if exc.code == 0:
            raise
        raise HookConfigError(f"Invalid hook CLI arguments (exit {exc.code}).") from exc

    raw_cmd = ns.sqlkeeper_cmd or os.environ.get("SQLKEEPER_HOOK_CMD") or "sqlkeeper"
    try:
        cmd_parts = shlex.split(raw_cmd)
    except ValueError as exc:
        raise HookConfigError(f"Invalid SQLKEEPER_HOOK_CMD / --sqlkeeper-cmd: {exc}") from exc
    if not cmd_parts:
        raise HookConfigError("SQLKEEPER_HOOK_CMD / --sqlkeeper-cmd must not be empty.")

    strict = ns.strict if ns.strict is not None else _env_truthy("SQLKEEPER_HOOK_STRICT")
    dialect = (
        ns.dialect.strip()
        if isinstance(ns.dialect, str) and ns.dialect.strip()
        else (os.environ.get("SQLKEEPER_HOOK_DIALECT", "").strip() or None)
    )
    config_path = (
        ns.config_path.strip()
        if isinstance(ns.config_path, str) and ns.config_path.strip()
        else (os.environ.get("SQLKEEPER_HOOK_CONFIG", "").strip() or None)
    )

    raw_timeout = ns.timeout if ns.timeout is not None else os.environ.get("SQLKEEPER_HOOK_TIMEOUT")
    if raw_timeout is None or str(raw_timeout).strip() == "":
        timeout = 10.0
    else:
        try:
            timeout = float(raw_timeout)
        except ValueError as exc:
            raise HookConfigError(
                f"Invalid timeout value '{raw_timeout}': must be a positive number."
            ) from exc
        if timeout <= 0:
            raise HookConfigError(f"Invalid timeout value '{raw_timeout}': must be > 0.")

    if ns.mcp_tools:
        mcp_tools: tuple[str, ...] | None = tuple(
            item.strip().lower() for item in ns.mcp_tools if item.strip()
        )
    else:
        env_tools = _split_csv(os.environ.get("SQLKEEPER_HOOK_MCP_TOOLS"))
        mcp_tools = tuple(t.lower() for t in env_tools) if env_tools else None

    if ns.sql_args:
        sql_args = tuple(item.strip() for item in ns.sql_args if item.strip())
    else:
        env_args = _split_csv(os.environ.get("SQLKEEPER_HOOK_SQL_ARGS"))
        sql_args = env_args if env_args else DEFAULT_SQL_ARG_NAMES

    return HookConfig(
        sqlkeeper_cmd=tuple(cmd_parts),
        strict=strict,
        dialect=dialect,
        config_path=config_path,
        timeout=timeout,
        mcp_tools=mcp_tools,
        sql_args=sql_args,
    )


def _normalize_mcp_basename(tool_name: str) -> str:
    lower = tool_name.strip().lower()
    if "__" in lower:
        lower = lower.split("__")[-1]
    if ":" in lower:
        lower = lower.split(":")[-1]
    return lower


def _matches_configured_mcp_tools(tool_name: str, patterns: tuple[str, ...]) -> bool:
    lower = tool_name.strip().lower()
    basename = _normalize_mcp_basename(tool_name)
    for pattern in patterns:
        if fnmatch.fnmatch(lower, pattern) or fnmatch.fnmatch(basename, pattern):
            return True
    return False


def _is_default_sql_mcp_tool(tool_name: str, parsed_input: dict[str, Any] | None) -> bool:
    basename = _normalize_mcp_basename(tool_name)
    if basename in _NON_QUERY_SQLKEEPER_TOOLS:
        return False
    if basename in DEFAULT_SQL_MCP_TOOLS or basename.endswith(("_query", "_sql")):
        return True
    return parsed_input is not None and any(
        k in parsed_input for k in _UNAMBIGUOUS_SQL_ARG_NAMES
    )


def extract_sql_from_mcp(
    tool_name: str,
    tool_input: Any,
    config: HookConfig,
) -> ExtractionResult:
    """Extract SQL from an MCP tool invocation (dict or JSON-encoded string)."""
    explicit_match = (
        _matches_configured_mcp_tools(tool_name, config.mcp_tools)
        if config.mcp_tools is not None
        else None
    )
    if explicit_match is False:
        return ExtractionResult(queries=(), source="none")

    parsed_input: dict[str, Any] | None = None
    if tool_input is None:
        parsed_input = {}
    elif isinstance(tool_input, dict):
        parsed_input = tool_input
    elif isinstance(tool_input, str):
        stripped = tool_input.strip()
        if not stripped:
            parsed_input = {}
        else:
            try:
                loaded = json.loads(stripped)
            except json.JSONDecodeError as exc:
                is_sql = (
                    explicit_match is True
                    or _is_default_sql_mcp_tool(tool_name, None)
                )
                if is_sql:
                    return ExtractionResult(
                        error=f"Could not parse MCP tool_input JSON for '{tool_name}': {exc}",
                        source="mcp",
                    )
                return ExtractionResult(queries=(), source="none")
            if isinstance(loaded, dict):
                parsed_input = loaded
            else:
                is_sql = (
                    explicit_match is True
                    or _is_default_sql_mcp_tool(tool_name, None)
                )
                if is_sql:
                    return ExtractionResult(
                        error=f"Expected JSON object in MCP tool_input for '{tool_name}'.",
                        source="mcp",
                    )
                return ExtractionResult(queries=(), source="none")
    else:
        is_sql = explicit_match is True or _is_default_sql_mcp_tool(tool_name, None)
        if is_sql:
            return ExtractionResult(
                error=f"Unsupported MCP tool_input type ({type(tool_input).__name__}) for '{tool_name}'.",
                source="mcp",
            )
        return ExtractionResult(queries=(), source="none")

    is_sql = (
        explicit_match is True
        if explicit_match is not None
        else _is_default_sql_mcp_tool(tool_name, parsed_input)
    )
    if not is_sql:
        return ExtractionResult(queries=(), source="none")

    found_queries: list[str] = []
    for key in config.sql_args:
        if key in parsed_input:
            val = parsed_input[key]
            if isinstance(val, str):
                found_queries.append(val)
            else:
                return ExtractionResult(
                    error=(
                        f"MCP tool '{tool_name}' supplied non-string SQL argument "
                        f"'{key}' ({type(val).__name__})."
                    ),
                    source="mcp",
                )

    if found_queries:
        return ExtractionResult(queries=tuple(found_queries), source="mcp")
    return ExtractionResult(queries=(), source="none")


def _scan_dollar_subshell(command: str, start_idx: int, *, _depth: int = 0) -> tuple[str, int]:
    """Scan ``$(...)`` starting at ``$`` and return ``(inner_text, next_idx)``.

    Recursively scans nested ``$(...)`` substitutions so each substitution has
    its own independent POSIX quoting state (e.g. ``echo "$(echo "$(psql -c 'SELECT 1')")"``).
    """
    if _depth > 16:
        raise ValueError("Nested command substitution depth limit exceeded")
    n = len(command)
    i = start_idx + 2  # skip "$("
    paren_depth = 1
    in_single = False
    in_double = False
    inner_start = i
    while i < n:
        ch = command[i]
        if in_single:
            if ch == "'":
                in_single = False
            i += 1
            continue
        if in_double:
            if ch == "\\" and i + 1 < n:
                i += 2
                continue
            if ch == '"':
                in_double = False
                i += 1
                continue
            if ch == "$" and i + 1 < n and command[i + 1] == "(":
                _, i = _scan_dollar_subshell(command, i, _depth=_depth + 1)
                continue
            if ch == "`":
                _, i = _scan_backtick_subshell(command, i)
                continue
            i += 1
            continue
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "'":
            in_single = True
            i += 1
            continue
        if ch == '"':
            in_double = True
            i += 1
            continue
        if ch == "$" and i + 1 < n and command[i + 1] == "(":
            _, i = _scan_dollar_subshell(command, i, _depth=_depth + 1)
            continue
        if ch == "`":
            _, i = _scan_backtick_subshell(command, i)
            continue
        if ch == "(":
            paren_depth += 1
            i += 1
            continue
        if ch == ")":
            paren_depth -= 1
            if paren_depth == 0:
                return command[inner_start:i], i + 1
            i += 1
            continue
        i += 1
    raise ValueError("Unclosed command substitution '$('")


def _scan_backtick_subshell(command: str, start_idx: int) -> tuple[str, int]:
    """Scan `` `...` `` starting at the opening backtick and return ``(inner_text, next_idx)``."""
    n = len(command)
    i = start_idx + 1
    buf: list[str] = []
    while i < n:
        ch = command[i]
        if ch == "\\" and i + 1 < n:
            nxt = command[i + 1]
            if nxt in ("`", "$", "\\"):
                buf.append(nxt)
            else:
                buf.append("\\")
                buf.append(nxt)
            i += 2
            continue
        if ch == "`":
            return "".join(buf), i + 1
        buf.append(ch)
        i += 1
    raise ValueError("Unclosed backtick command substitution")


def _tokenize_shell_typed(command: str) -> tuple[list[tuple[str, str]], list[str]]:
    """Tokenize a POSIX shell string while preserving quote vs operator boundaries.

    Returns ``(tokens, subcommands)`` where each token is ``("op", text)`` for
    unquoted shell operators/redirects or ``("word", text)`` for command words
    and quoted arguments. Any ``$(...)`` or backtick command substitutions
    (outside single quotes) are collected in ``subcommands`` for recursive inspection.
    """
    tokens: list[tuple[str, str]] = []
    subcommands: list[str] = []
    buf: list[str] = []
    has_word = False
    n = len(command)
    i = 0

    def _flush() -> None:
        nonlocal has_word
        if has_word or buf:
            tokens.append(("word", "".join(buf)))
            buf.clear()
            has_word = False

    while i < n:
        ch = command[i]

        if ch in (" ", "\t", "\r"):
            _flush()
            i += 1
            continue

        if ch == "\n":
            _flush()
            tokens.append(("op", "\n"))
            i += 1
            continue

        # Unquoted shell comment starting at a token boundary
        if ch == "#" and not has_word and not buf:
            while i < n and command[i] != "\n":
                i += 1
            continue

        # Multi-character and single-character unquoted shell operators/redirects
        if ch in (";", "|", "&", "(", ")", "<", ">"):
            _flush()
            if command.startswith(("<<<", "&>>"), i):
                tokens.append(("op", command[i : i + 3]))
                i += 3
            elif command.startswith(("&&", "||", "<<", ">>", "&>", ">&", "<&"), i):
                tokens.append(("op", command[i : i + 2]))
                i += 2
            else:
                tokens.append(("op", ch))
                i += 1
            continue

        # File-descriptor redirects like 2>, 2>>, 2>&1, 1>, 0<&3
        if (
            ch.isdigit()
            and not has_word
            and not buf
            and i + 1 < n
            and command[i + 1] in ("<", ">")
        ):
            j = i
            while j < n and command[j].isdigit():
                j += 1
            if j < n and command[j] in ("<", ">"):
                op_end = j + 1
                if op_end < n and command[op_end] == "&":
                    op_end += 1
                else:
                    while op_end < n and command[op_end] == command[j] and op_end - j < 3:
                        op_end += 1
                tokens.append(("op", command[i:op_end]))
                i = op_end
                continue

        if ch == "'":
            has_word = True
            i += 1
            end = command.find("'", i)
            if end == -1:
                raise ValueError("No closing quotation")
            buf.append(command[i:end])
            i = end + 1
            continue

        if ch == '"':
            has_word = True
            i += 1
            closed = False
            while i < n:
                dc = command[i]
                if dc == "\\" and i + 1 < n:
                    nxt = command[i + 1]
                    if nxt == "\n":
                        i += 2
                        continue
                    if nxt in ('"', "\\", "$", "`"):
                        buf.append(nxt)
                    else:
                        buf.append("\\")
                        buf.append(nxt)
                    i += 2
                    continue
                if dc == '"':
                    i += 1
                    closed = True
                    break
                if dc == "$" and i + 1 < n and command[i + 1] == "(":
                    inner, next_i = _scan_dollar_subshell(command, i)
                    subcommands.append(inner)
                    buf.append(command[i:next_i])
                    i = next_i
                    continue
                if dc == "`":
                    inner, next_i = _scan_backtick_subshell(command, i)
                    subcommands.append(inner)
                    buf.append(command[i:next_i])
                    i = next_i
                    continue
                buf.append(dc)
                i += 1
            if not closed:
                raise ValueError("No closing quotation")
            continue

        if ch == "\\" and i + 1 < n:
            if command[i + 1] == "\n":
                i += 2
                continue
            has_word = True
            buf.append(command[i + 1])
            i += 2
            continue

        if ch == "$" and i + 1 < n and command[i + 1] == "(":
            has_word = True
            inner, next_i = _scan_dollar_subshell(command, i)
            subcommands.append(inner)
            buf.append(command[i:next_i])
            i = next_i
            continue

        if ch == "`":
            has_word = True
            inner, next_i = _scan_backtick_subshell(command, i)
            subcommands.append(inner)
            buf.append(command[i:next_i])
            i = next_i
            continue

        has_word = True
        buf.append(ch)
        i += 1

    _flush()
    return tokens, subcommands


def _split_shell_segments(tokens: list[tuple[str, str]]) -> list[list[str]]:
    segments: list[list[str]] = []
    current: list[str] = []
    skip_redirect_target = False
    for kind, tok in tokens:
        if kind == "op":
            if tok in _SHELL_SEPARATORS:
                if current:
                    segments.append(current)
                    current = []
                skip_redirect_target = False
                continue
            if tok in _SHELL_REDIRECTS or re.match(r"^\d*(?:[<>]+|[<>]&)$", tok):
                skip_redirect_target = True
                continue
        if skip_redirect_target:
            skip_redirect_target = False
            continue
        current.append(tok)
    if current:
        segments.append(current)
    return segments


def _strip_command_prefixes(segment: list[str]) -> list[str]:
    idx = 0
    while idx < len(segment):
        tok = segment[idx]
        if _ENV_ASSIGNMENT_RE.match(tok):
            idx += 1
            continue
        if tok == "env":
            idx += 1
            while idx < len(segment):
                arg = segment[idx]
                if arg == "--":
                    idx += 1
                    break
                if _ENV_ASSIGNMENT_RE.match(arg):
                    idx += 1
                    continue
                if arg in _ENV_VALUE_FLAGS:
                    idx += 2
                    continue
                if any(arg.startswith(f"{flag}=") for flag in _ENV_VALUE_FLAGS if flag.startswith("--")):
                    idx += 1
                    continue
                if arg.startswith(("-u", "-C", "-S", "-P")) and len(arg) > 2:
                    idx += 1
                    continue
                if arg.startswith("-"):
                    idx += 1
                    continue
                break
            continue
        if tok == "command":
            idx += 1
            while idx < len(segment) and segment[idx] in {"-p", "-v", "-V", "--"}:
                was_dd = segment[idx] == "--"
                idx += 1
                if was_dd:
                    break
            continue
        if tok == "exec":
            idx += 1
            while idx < len(segment):
                arg = segment[idx]
                if arg == "--":
                    idx += 1
                    break
                if arg == "-a":
                    idx += 2
                    continue
                if arg in {"-c", "-l"}:
                    idx += 1
                    continue
                break
            continue
        if tok == "nohup":
            idx += 1
            continue
        break
    return segment[idx:]


def _extract_flag_queries(
    args: list[str],
    short_flags: tuple[str, ...],
    long_flags: tuple[str, ...],
    *,
    value_short_flags: frozenset[str] = frozenset(),
    optional_value_short_flags: frozenset[str] = frozenset(),
) -> list[str]:
    queries: list[str] = []
    short_letters = {flag[1] for flag in short_flags if len(flag) == 2 and flag.startswith("-")}
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--":
            break
        matched = False
        for flag in long_flags:
            if tok == flag:
                if i + 1 < len(args):
                    queries.append(args[i + 1])
                    i += 2
                    matched = True
                    break
                raise ValueError(f"Missing SQL argument after {flag}")
            if tok.startswith(f"{flag}="):
                queries.append(tok.split("=", 1)[1])
                i += 1
                matched = True
                break
        if matched:
            continue

        if tok.startswith("-") and not tok.startswith("--") and len(tok) > 1 and short_letters:
            cluster = tok[1:]
            consumed = False
            for pos, ch in enumerate(cluster):
                if ch in short_letters:
                    rest = cluster[pos + 1 :]
                    if rest:
                        queries.append(rest)
                        i += 1
                    elif i + 1 < len(args):
                        queries.append(args[i + 1])
                        i += 2
                    else:
                        raise ValueError(f"Missing SQL argument after -{ch}")
                    consumed = True
                    break
                if ch in optional_value_short_flags:
                    # Optional-value short flags (e.g. mysql -p / -pSECRET) only consume
                    # an attached suffix in the same token, never the next argv element.
                    i += 1
                    consumed = True
                    break
                if ch in value_short_flags:
                    if pos == len(cluster) - 1:
                        i += 2
                    else:
                        i += 1
                    consumed = True
                    break
            if consumed:
                continue
        i += 1
    return queries


def _extract_sqlite_or_duckdb_queries(cli_name: str, args: list[str]) -> list[str]:
    queries: list[str] = []
    positionals: list[str] = []
    value_flags = {
        "-init",
        "-newline",
        "-nullvalue",
        "-separator",
        "-lookaside",
        "-mmap",
        "-pagecache",
        "-scratch",
        "-vfs",
        "-nonce",
        "-s",
        "-f",
        "-file",
    }
    sql_flags = {"-c", "-cmd", "--cmd"} if cli_name == "duckdb" else {"-cmd"}
    i = 0
    after_double_dash = False
    while i < len(args):
        tok = args[i]
        if not after_double_dash and tok == "--":
            after_double_dash = True
            i += 1
            continue
        if not after_double_dash and tok.startswith("#"):
            break
        if not after_double_dash and tok in sql_flags and i + 1 < len(args):
            val = args[i + 1]
            if not val.lstrip().startswith("."):
                queries.append(val)
            i += 2
            continue
        if not after_double_dash and tok.startswith("--cmd="):
            val = tok.split("=", 1)[1]
            if not val.lstrip().startswith("."):
                queries.append(val)
            i += 1
            continue
        if not after_double_dash and tok in value_flags:
            i += 2
            continue
        if not after_double_dash and tok.startswith("-"):
            i += 1
            continue
        positionals.append(tok)
        i += 1

    # First positional is the database file (or :memory:); subsequent non-dot args are SQL.
    for pos in positionals[1:]:
        if not pos.lstrip().startswith("."):
            queries.append(pos)
    return queries


def _extract_bq_queries(args: list[str]) -> list[str]:
    # Find the "query" subcommand.
    sub_idx: int | None = None
    i = 0
    while i < len(args):
        tok = args[i]
        if tok.startswith("#"):
            break
        if not tok.startswith("-"):
            if tok == "query":
                sub_idx = i
            break
        i += 1
    if sub_idx is None:
        return []

    sub_args = args[sub_idx + 1 :]
    positionals: list[str] = []
    j = 0
    after_double_dash = False
    while j < len(sub_args):
        tok = sub_args[j]
        if not after_double_dash and tok == "--":
            after_double_dash = True
            j += 1
            continue
        if not after_double_dash and tok.startswith("#"):
            break
        if not after_double_dash and tok.startswith("-"):
            # Flags like --format json or --project_id myproj take a value;
            # --use_legacy_sql is typically passed as --use_legacy_sql=false.
            if (
                "=" not in tok
                and j + 1 < len(sub_args)
                and not sub_args[j + 1].startswith("-")
                and tok
                in {
                    "--format",
                    "--project_id",
                    "--dataset_id",
                    "--location",
                    "--max_rows",
                    "--destination_table",
                    "--parameter",
                    "-n",
                }
            ):
                j += 2
                continue
            j += 1
            continue
        positionals.append(tok)
        j += 1

    return positionals


def _extract_segment_queries(segment: list[str]) -> list[str]:
    cleaned = _strip_command_prefixes(segment)
    if not cleaned:
        return []
    cli_name = Path(cleaned[0]).name.lower()
    args = cleaned[1:]

    if cli_name == "psql":
        return _extract_flag_queries(
            args, ("-c",), ("--command",), value_short_flags=_PSQL_VALUE_SHORT_FLAGS
        )
    if cli_name in {"mysql", "mariadb"}:
        return _extract_flag_queries(
            args,
            ("-e",),
            ("--execute",),
            value_short_flags=_MYSQL_VALUE_SHORT_FLAGS,
            optional_value_short_flags=_MYSQL_OPTIONAL_VALUE_SHORT_FLAGS,
        )
    if cli_name == "trino":
        return _extract_flag_queries(args, (), ("--execute",))
    if cli_name == "snowsql":
        return _extract_flag_queries(
            args, ("-q",), ("--query",), value_short_flags=_SNOWSQL_VALUE_SHORT_FLAGS
        )
    if cli_name in {"sqlite3", "duckdb"}:
        return _extract_sqlite_or_duckdb_queries(cli_name, args)
    if cli_name == "bq":
        return _extract_bq_queries(args)
    return []


def _extract_shell_queries_recursive(command: str, *, depth: int = 0) -> list[str]:
    if depth > 8:
        raise ValueError("Nested command substitution depth limit exceeded.")
    tokens, subcommands = _tokenize_shell_typed(command)
    queries: list[str] = []
    for segment in _split_shell_segments(tokens):
        queries.extend(_extract_segment_queries(segment))
    for subcmd in subcommands:
        if subcmd.strip():
            queries.extend(_extract_shell_queries_recursive(subcmd, depth=depth + 1))
    return queries


def extract_sql_from_shell(command: str) -> ExtractionResult:
    """Extract inline SQL strings from supported SQL CLI shell commands.

    Supported CLIs: ``psql -c/--command``, ``sqlite3 <db> <sql>``,
    ``duckdb -c/--cmd`` (or positional SQL), ``mysql``/``mariadb -e/--execute``,
    ``trino --execute``, ``snowsql -q/--query``, and ``bq query <sql>``.
    Also recursively inspects ``$(...)`` and backtick command substitutions.
    """
    if not command or not command.strip():
        return ExtractionResult(queries=(), source="none")

    try:
        queries = _extract_shell_queries_recursive(command)
    except ValueError as exc:
        if _SQL_CLI_MENTION_RE.search(command):
            return ExtractionResult(
                error=f"Could not safely parse shell command invoking a SQL CLI: {exc}",
                source="shell",
            )
        return ExtractionResult(queries=(), source="none")

    if not queries:
        return ExtractionResult(queries=(), source="none")
    return ExtractionResult(queries=tuple(queries), source="shell")


def _is_within_dir(child: Path, parent: Path) -> bool:
    try:
        child.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def resolve_cwd(payload: dict[str, Any], *, fallback_env_var: str | None = None) -> str | None:
    """Resolve the project working directory from hook payload or environment.

    Prefers the configured project root (``workspace_roots`` or ``fallback_env_var``
    such as ``CLAUDE_PROJECT_DIR``) when ``cwd`` lies outside that project root, so
    project ``sqlkeeper.yaml`` and ``.sqlkeeper/`` guardrails remain enforced even
    when a tool runs from an unrelated working directory.
    """
    project_roots: list[str] = []
    roots = payload.get("workspace_roots")
    if isinstance(roots, list):
        for root in roots:
            if isinstance(root, str) and root.strip() and os.path.isdir(root):
                project_roots.append(root)
    if fallback_env_var:
        env_dir = os.environ.get(fallback_env_var, "").strip()
        if env_dir and os.path.isdir(env_dir) and env_dir not in project_roots:
            project_roots.append(env_dir)

    raw_cwd = payload.get("cwd")
    valid_cwd = raw_cwd if isinstance(raw_cwd, str) and raw_cwd.strip() and os.path.isdir(raw_cwd) else None

    if project_roots:
        if valid_cwd is not None:
            cwd_path = Path(valid_cwd)
            for root in project_roots:
                if _is_within_dir(cwd_path, Path(root)):
                    return valid_cwd
        return project_roots[0]

    return valid_cwd


def _run_single_check(
    sql: str,
    config: HookConfig,
    *,
    cwd: str | None = None,
) -> tuple[bool, str | None, list[str], dict[str, Any] | None]:
    cmd: list[str] = list(config.sqlkeeper_cmd)
    if config.config_path:
        cmd.extend(["--config", config.config_path])
    if config.dialect:
        cmd.extend(["--dialect", config.dialect])
    cmd.extend(["check", "--json"])
    if config.strict:
        cmd.append("--strict")
    # Pass `--` before the SQL string so leading `-- SQL comments` are never
    # misinterpreted as CLI options, and use shell=False to prevent shell injection.
    cmd.extend(["--", sql])

    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=config.timeout,
            cwd=cwd,
            check=False,
            shell=False,
        )
    except FileNotFoundError as exc:
        return (
            False,
            (
                f"sqlkeeper checker executable '{cmd[0]}' was not found ({exc}). "
                "Install sqlkeeper or set --sqlkeeper-cmd / SQLKEEPER_HOOK_CMD."
            ),
            [],
            None,
        )
    except PermissionError as exc:
        return (
            False,
            f"sqlkeeper checker executable '{cmd[0]}' could not be executed ({exc}).",
            [],
            None,
        )
    except subprocess.TimeoutExpired:
        return (
            False,
            f"sqlkeeper check timed out after {config.timeout:g}s; blocking query (fail closed).",
            [],
            None,
        )
    except OSError as exc:
        return (
            False,
            f"Failed to invoke sqlkeeper checker '{cmd[0]}': {exc}",
            [],
            None,
        )

    stdout = (proc.stdout or "").strip()
    stderr = (proc.stderr or "").strip()

    if not stdout:
        detail = stderr or f"exit code {proc.returncode}"
        return (
            False,
            f"sqlkeeper check returned no JSON output ({detail}); blocking query (fail closed).",
            [],
            None,
        )

    try:
        data = json.loads(stdout)
    except json.JSONDecodeError as exc:
        snippet = stdout[:200]
        extra = f" stderr={stderr[:200]}" if stderr else ""
        return (
            False,
            (
                f"sqlkeeper check exited {proc.returncode} with invalid JSON ({exc}): "
                f"{snippet}{extra}; blocking query (fail closed)."
            ),
            [],
            None,
        )

    if not isinstance(data, dict) or not isinstance(data.get("ok"), bool):
        return (
            False,
            "sqlkeeper check returned unexpected JSON payload (missing boolean 'ok'); blocking query (fail closed).",
            [],
            None,
        )

    raw_warnings = data.get("warnings")
    warnings = (
        [str(w) for w in raw_warnings if str(w).strip()]
        if isinstance(raw_warnings, list)
        else []
    )
    ok = data["ok"]

    if ok and proc.returncode != 0:
        detail = stderr or f"exit code {proc.returncode}"
        return (
            False,
            f"sqlkeeper check exited {proc.returncode} despite ok=true ({detail}); blocking query (fail closed).",
            warnings,
            data,
        )

    if not ok:
        parts: list[str] = []
        err = data.get("error")
        if isinstance(err, str) and err.strip():
            parts.append(err.strip())
        if warnings:
            if not parts:
                parts.append("Blocked by sqlkeeper --strict guardrail warnings:")
            parts.extend(f"- {w}" for w in warnings)
        if not parts:
            parts.append(f"SQL rejected by sqlkeeper check (exit {proc.returncode}).")
        return (False, "\n".join(parts), warnings, data)

    return (True, None, warnings, data)


def check_queries(
    queries: tuple[str, ...],
    config: HookConfig,
    *,
    cwd: str | None = None,
) -> CheckOutcome:
    """Validate every extracted SQL query via ``sqlkeeper check --json``."""
    all_warnings: list[str] = []
    raw_results: list[dict[str, Any]] = []
    dialect = ""

    for idx, sql in enumerate(queries, start=1):
        allowed, err, warnings, payload = _run_single_check(sql, config, cwd=cwd)
        all_warnings.extend(warnings)
        if payload is not None:
            raw_results.append(payload)
            if not dialect and isinstance(payload.get("dialect"), str):
                dialect = payload["dialect"]
        if not allowed:
            prefix = f"Query #{idx}: " if len(queries) > 1 else ""
            return CheckOutcome(
                allowed=False,
                error=f"{prefix}{err or 'Blocked by sqlkeeper.'}",
                warnings=tuple(all_warnings),
                checked_count=idx,
                dialect=dialect,
                raw_results=tuple(raw_results),
            )

    return CheckOutcome(
        allowed=True,
        error=None,
        warnings=tuple(all_warnings),
        checked_count=len(queries),
        dialect=dialect,
        raw_results=tuple(raw_results),
    )


def format_warnings(warnings: tuple[str, ...]) -> str:
    """Render guardrail warnings as a concise multi-line message."""
    lines = ["sqlkeeper guardrail warnings:"]
    lines.extend(f"- {w}" for w in warnings)
    return "\n".join(lines)
