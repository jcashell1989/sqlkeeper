# Claude Code and Cursor Hooks

Use editor hooks to validate SQL offline with `sqlkeeper check --json` before Claude Code or Cursor sends a query to an MCP database server or runs a SQL CLI command. Offline checks require no database credentials and enforce both `sqlglot` read-only rules and `.sqlkeeper/` filter guardrails.

Ready-to-use, zero-dependency Python 3.10+ scripts live in [`examples/hooks/`](../examples/hooks/):

- [`examples/hooks/sqlkeeper_hook_common.py`](../examples/hooks/sqlkeeper_hook_common.py) — shared SQL extraction, safe subprocess invocation, and JSON parsing.
- [`examples/hooks/claude_code_sql_check.py`](../examples/hooks/claude_code_sql_check.py) — Claude Code `PreToolUse` adapter.
- [`examples/hooks/cursor_sql_check.py`](../examples/hooks/cursor_sql_check.py) — Cursor `beforeMCPExecution` / `beforeShellExecution` / `preToolUse` adapter.
- [`examples/hooks/claude_settings.json`](../examples/hooks/claude_settings.json) — example `.claude/settings.json`.
- [`examples/hooks/cursor_hooks.json`](../examples/hooks/cursor_hooks.json) — example `.cursor/hooks.json`.

## Prerequisites

- Python 3.10+ on `PATH` (`python3`). The hook scripts use only the Python standard library.
- `sqlkeeper` installed on `PATH` (recommended for fast hook startup), or invoked via `--sqlkeeper-cmd "uvx sqlkeeper"` / `SQLKEEPER_HOOK_CMD="uvx sqlkeeper"`.

> [!TIP]
> Copy both the client adapter script and `sqlkeeper_hook_common.py` into the same directory if you vendor the hooks into another repository (for example, `.claude/hooks/` or `.cursor/hooks/`). Python resolves `sqlkeeper_hook_common` from the script's directory automatically.

---

## Claude Code Setup (`PreToolUse`)

Claude Code runs `PreToolUse` hooks before executing a matched tool, piping JSON (`tool_name`, `tool_input`, `cwd`) to `stdin` and reading structured JSON from `stdout`.

Add the hook to your project's `.claude/settings.json` (see [`examples/hooks/claude_settings.json`](../examples/hooks/claude_settings.json)):

```json
{
  "hooks": {
    "PreToolUse": [
      {
        "matcher": "Bash|mcp__.*",
        "hooks": [
          {
            "type": "command",
            "command": "python3 \"$CLAUDE_PROJECT_DIR/examples/hooks/claude_code_sql_check.py\"",
            "onFailure": "block"
          }
        ]
      }
    ]
  }
}
```

- Matching `"Bash|mcp__.*"` lets the adapter inspect all MCP SQL tools (including custom names such as `mcp__db__custom_query`, `mcp__db__raw_sql`, or `mcp__db__execute` with a `sql` argument) while passing non-SQL MCP tools through untouched.
- Setting `"onFailure": "block"` ensures Claude Code blocks the tool call if Python cannot start, an import fails, or the hook hits a client-side timeout (requires Claude Code **2.1.295+**; older versions fail open on startup crashes).

To block queries on missing-filter warnings or pin a dialect, pass CLI flags directly in `command`:

```json
"command": "python3 \"$CLAUDE_PROJECT_DIR/examples/hooks/claude_code_sql_check.py\" --strict --dialect postgres"
```

### How Claude Code decisions work

`claude_code_sql_check.py` always exits `0` with JSON on `stdout` so Claude Code never treats a hook error as a non-blocking exit-1 warning:

| Outcome | JSON emitted to `stdout` | Effect in Claude Code |
| :--- | :--- | :--- |
| Blocked SQL, strict warning, or checker failure | `{"hookSpecificOutput": {"hookEventName": "PreToolUse", "permissionDecision": "deny", "permissionDecisionReason": "..."}}` | Blocks the tool call and sends the reason back to Claude. |
| Allowed SQL with warnings (non-strict) | `{"hookSpecificOutput": {"hookEventName": "PreToolUse", "additionalContext": "sqlkeeper guardrail warnings:\n- ..."}}` | Lets the tool proceed under Claude Code's normal permission rules and shows the warnings to Claude. |
| Allowed clean SQL or non-SQL tool | `{}` | Lets the tool proceed without overriding your normal permission prompts. |

> [!NOTE]
> The hook intentionally does **not** return `"permissionDecision": "allow"`, so Claude Code's own permission settings (such as prompting before `Bash` commands or production MCP tools) remain active.

### Smoke-test Claude Code locally

```bash
echo '{"tool_name":"mcp__postgres__query","tool_input":{"sql":"DELETE FROM sales.orders"}}' \
  | python3 examples/hooks/claude_code_sql_check.py
```

---

## Cursor Setup (`beforeMCPExecution` and `beforeShellExecution`)

Cursor runs project hooks defined in `.cursor/hooks.json` (or globally in `~/.cursor/hooks.json`). It sends JSON on `stdin` and reads `{"permission": "allow" | "deny", "user_message": "...", "agent_message": "..."}` from `stdout`.

Add `.cursor/hooks.json` to your project (see [`examples/hooks/cursor_hooks.json`](../examples/hooks/cursor_hooks.json)):

```json
{
  "version": 1,
  "hooks": {
    "beforeMCPExecution": [
      {
        "command": "python3 examples/hooks/cursor_sql_check.py",
        "timeout": 15,
        "failClosed": true
      }
    ],
    "beforeShellExecution": [
      {
        "command": "python3 examples/hooks/cursor_sql_check.py",
        "timeout": 15,
        "failClosed": true
      }
    ]
  }
}
```

Pass flags such as `--strict` or `--dialect postgres` inside `command` if needed:

```json
"command": "python3 examples/hooks/cursor_sql_check.py --strict --dialect postgres"
```

### How Cursor decisions work

- **`failClosed: true`**: Cursor fails **open** by default if a hook process crashes before writing valid JSON. Setting `"failClosed": true` ensures Cursor still blocks the call if Python or the script cannot start.
- **MCP payload compatibility**: Cursor's `beforeMCPExecution` may send `tool_input` as either a JSON-encoded string (`"{\"sql\": \"SELECT 1\"}"`) or a JSON object (`{"sql": "SELECT 1"}`). `cursor_sql_check.py` accepts both, and also supports Cursor's `preToolUse` event (including Cursor's `MCP:<tool>` naming format).
- **Working directory**: The hook prefers the configured project root (`workspace_roots` or `CURSOR_PROJECT_DIR`) when `cwd` points outside the project, so `sqlkeeper.yaml` and `.sqlkeeper/` rules remain enforced.

| Outcome | JSON emitted to `stdout` | Effect in Cursor |
| :--- | :--- | :--- |
| Blocked SQL, strict warning, or checker failure | `{"permission": "deny", "user_message": "...", "agent_message": "..."}` | Blocks the action and shows the reason to both user and agent. |
| Allowed SQL with warnings (non-strict) | `beforeMCPExecution` / `beforeShellExecution`: `{"permission": "allow", "user_message": "...", "agent_message": "..."}`; `preToolUse`: `{"permission": "allow", "additional_context": "..."}` | Allows the action. **Client limitation:** Cursor's `beforeMCPExecution` and `beforeShellExecution` execution hooks do not forward messages on allowed calls, and Cursor's current hook docs only document `additional_context` on post-tool events. The adapter emits these JSON fields for compatibility, but verified client warning delivery on allowed Cursor calls is not guaranteed; use `--strict` (or `filter_enforcement: block`) to enforce guardrails reliably in Cursor. |
| Allowed clean SQL or non-SQL tool | `{"permission": "allow"}` | Allows the action. |

### Smoke-test Cursor locally

```bash
echo '{"hook_event_name":"beforeMCPExecution","tool_name":"query","tool_input":"{\"sql\":\"DROP TABLE sales.orders\"}"}' \
  | python3 examples/hooks/cursor_sql_check.py
```

---

## Passing SQL Safely

Never pass untrusted SQL from an agent through a shell string such as `sqlkeeper check "$SQL"` or `subprocess.run(..., shell=True)`. A query containing `$(...)`, backticks, quotes, newlines, or semicolons could execute arbitrary shell commands before `sqlkeeper` ever runs.

The hook adapters pass SQL safely in two ways:

1. **Direct `argv` execution (`shell=False`)**: `subprocess.run` invokes `sqlkeeper` with an explicit argument list, so the shell never interprets the SQL string.
2. **End-of-options separator (`--`)**: All options precede `--` and the SQL string comes after it:

```python
cmd = ["sqlkeeper", "check", "--json", "--", sql]
subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd, check=False, shell=False)
```

Putting `--` before `sql` ensures queries that start with a SQL line comment (such as `-- revenue check\nSELECT ...`) are never parsed by Click as CLI flags.

---

## Interpreting `sqlkeeper check --json` Output and Exit Status

`sqlkeeper check --json` emits a JSON document on `stdout` and sets the exit code (`0` when `ok` is `true`, `1` when `ok` is `false`):

```json
{
  "ok": false,
  "error": null,
  "sql_rewritten": "SELECT * FROM sales.orders LIMIT 100",
  "dialect": "postgres",
  "filter_enforcement": "warn",
  "tables": ["sales.orders"],
  "warnings": [
    "Table 'sales.orders' is partitioned by [order_date] (from 'Orders Partition'). No filter on order_date was detected — this may trigger a full table scan!"
  ],
  "filter_violations": [
    {
      "table": "sales.orders",
      "alias": "orders",
      "column": "order_date",
      "rule_type": "partition_by",
      "action": "warn",
      "message": "..."
    }
  ],
  "unknowns": []
}
```

The hook adapters treat results as follows:

- **Exit `0` and `ok: true`**: Allow the tool call. If `warnings` is non-empty, include the warnings in the hook output (`additionalContext` in Claude Code; `additional_context` on Cursor `preToolUse`, or `user_message`/`agent_message` on Cursor execution hooks—note the Cursor client limitation above).
- **Exit `1` or `ok: false`**: Deny the tool call and report `error` and/or `warnings`.
- **Checker failure (fail closed)**: If the `sqlkeeper` executable is missing, times out, returns empty or invalid JSON, omits boolean `ok`, or exits non-zero despite `ok: true`, the hook **denies** the tool call with a clear diagnostic message.

---

## Controlling Whether Warnings Block Queries

You have two ways to block queries that omit `partition_by` or `required_filters` defined in `.sqlkeeper/`:

1. **Per-hook strict mode**: Pass `--strict` to the hook script or set `SQLKEEPER_HOOK_STRICT=1`. The hook forwards `--strict` to `sqlkeeper check`, which exits `1` (`ok: false`) whenever any guardrail warning fires.
2. **Project-wide filter enforcement**: Configure `filter_enforcement: block` (or selectively `partition_filter_enforcement: block` / `required_filter_enforcement: block`) in `sqlkeeper.yaml`. In blocking mode, both `sqlkeeper check` (even without `--strict`) and `run_query` reject queries missing required filters.

Leave both unset to run in default **warn** mode: destructive/mutating SQL is still blocked, while missing-filter warnings are emitted in hook JSON without blocking execution (verified to reach the agent in Claude Code via `additionalContext`; in Cursor, warning display on allowed calls is not guaranteed—see Limitations below).

---

## Hook Configuration Options

CLI flags override the corresponding environment variables.

| CLI flag | Environment variable | Default | Description |
| :--- | :--- | :--- | :--- |
| `--strict` | `SQLKEEPER_HOOK_STRICT` | off | Block queries when guardrail warnings fire (`1`/`true`/`yes`/`on`). |
| `--dialect DIALECT` | `SQLKEEPER_HOOK_DIALECT` | from `sqlkeeper.yaml` | Forward `--dialect` to `sqlkeeper`. |
| `--config PATH` | `SQLKEEPER_HOOK_CONFIG` | auto-discovered | Forward `--config PATH` to `sqlkeeper`. |
| `--sqlkeeper-cmd CMD` | `SQLKEEPER_HOOK_CMD` | `sqlkeeper` | Executable/command used to invoke `sqlkeeper` (e.g. `uvx sqlkeeper` or `/path/to/.venv/bin/sqlkeeper`). |
| `--timeout SECONDS` | `SQLKEEPER_HOOK_TIMEOUT` | `10` | Timeout in seconds for each `sqlkeeper check` subprocess. |
| `--mcp-tool PATTERN` | `SQLKEEPER_HOOK_MCP_TOOLS` | built-in SQL tools | Repeatable CLI flag or comma-separated globs restricting which MCP tools are checked. |
| `--sql-arg KEY` | `SQLKEEPER_HOOK_SQL_ARGS` | `sql,query,statement,sql_query` | Repeatable CLI flag or comma-separated keys inspected inside MCP `tool_input`. |

---

## Coverage and Limitations

### What the example hooks cover

- **MCP SQL tools**:
  - Default tool names (bare, Claude Code `mcp__<server>__<tool>`, or Cursor `MCP:<tool>`): `query`, `read_query`, `write_query`, `run_query`, `execute_query`, `execute_sql`, `run_sql`, `sql_query`, `select_query`, plus any tool name ending in `_query` or `_sql`, or any MCP tool whose input includes `sql`, `sql_query`, or `statement`. When multiple SQL keys are present in `tool_input` (for example, both `sql` and `query`), every present key is validated.
  - Non-SQL tools (such as `Read`, `Edit`, `Write`, `web_search`, or `sqlkeeper`'s own `get_knowledge` / `discover_tables` / `get_table_schema` tools) are ignored and allowed through cleanly.
- **Shell SQL CLI commands** (`Bash` in Claude Code, `beforeShellExecution` in Cursor):
  - `psql -c <sql>` / `psql --command <sql>` (including multiple `-c` flags and combined short flags such as `psql -Atc <sql>`)
  - `sqlite3 [flags] <db> <sql>` and `-cmd <sql>` (preserving quoted punctuation such as `-separator '|'`; dot-commands like `.tables` are ignored)
  - `duckdb -c <sql>` / `--cmd <sql>` and positional `duckdb <db> <sql>`
  - `mysql` / `mariadb -e <sql>` / `--execute <sql>`
  - `trino --execute <sql>`
  - `snowsql -q <sql>` / `--query <sql>`
  - `bq query [flags] <sql>`
  - Compound shell commands separated by `&&`, `||`, `;`, `|`, or newlines (including `&&\n`), leading `VAR=val` / `env [-u VAR]` / `command` / `exec` / `nohup` prefixes, and command substitutions (`$(...)` and backticks).

### Limitations

- **Cursor warning delivery on allowed calls**: Cursor's `beforeShellExecution` and `beforeMCPExecution` hooks ignore message fields when `"permission": "allow"` is returned, and Cursor's current hook reference only documents `additional_context` on post-tool events. Although `cursor_sql_check.py` includes warning text in its emitted JSON, do not rely on non-blocking warnings being shown in Cursor; pass `--strict` or set `filter_enforcement: block` in `sqlkeeper.yaml` for guaranteed enforcement.
- **Claude Code startup failure handling**: `"onFailure": "block"` requires Claude Code 2.1.295+. On older Claude Code versions, if `python3` is missing or the hook crashes before emitting JSON, the client may fail open.

- **Non-inline SQL in shell commands**: Shell extraction inspects inline CLI arguments only. It does **not** read SQL from interactive shells (`psql mydb`), script files (`psql -f migration.sql`), stdin redirection (`sqlite3 demo.db < dump.sql`), heredocs (`psql <<'EOF'`), piped stdin (`echo "..." | psql`), or general-purpose languages (`python -c "..."`, `node -e "..."`).
- **Shell variables in CLI strings**: Commands like `psql -c "$QUERY"` are passed literally as `$QUERY` without shell expansion, so `sqlkeeper check` fails closed on unparseable SQL rather than expanding the variable.
- **No query rewriting in hooks**: Offline hooks can allow or deny a tool call and attach warnings, but they do not rewrite the SQL sent to an upstream MCP server or CLI (for example, they do not inject an outer `LIMIT`).
- **Hook startup latency and timeouts**: Running `uvx sqlkeeper` on every tool call can exceed short hook timeouts on a cold cache. Install `sqlkeeper` in your environment (or project `.venv`) and point `--sqlkeeper-cmd` at the installed binary for fast validation.

For complete query enforcement—including automatic outer `LIMIT` clamping and coverage regardless of how the client formats arguments—route database access through [`sqlkeeper serve`](backends.md) alongside database-level read-only roles.
