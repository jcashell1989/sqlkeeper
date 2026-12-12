<p align="center">
  <img src="assets/logo-lockup.svg" alt="sqlkeeper" height="96" />
</p>

<p align="center">
  A lorekeeper and gatekeeper for your agentic SQL queries.
</p>

## Why

AI coding agents can write SQL, but they forget your warehouse's tribal knowledge—which tables require a partition filter, which columns are deprecated, or how core business metrics are actually joined.

`sqlkeeper` pairs a git-backed markdown knowledge store (`.sqlkeeper/`) with a dialect-agnostic [sqlglot](https://github.com/tobymao/sqlglot) read-only guardrail. It runs as an MCP server either directly in front of your database or transparently in front of any existing query MCP server.

```text
AI Agent (Claude Code · Cursor · Codex · etc.)
        │  MCP (stdio) / CLI (`check`, `query`, `knowledge`)
        ▼
    sqlkeeper  ◀──▶  .sqlkeeper/ (Git-backed Markdown + YAML rules)
        │  sqlglot AST allowlist · outer LIMIT clamp · filter warnings
        ├── DirectBackend     ──▶  SQLite · DuckDB · SQLAlchemy 2.0 (Postgres, Trino, Snowflake…)
        └── McpProxyBackend   ──▶  Upstream DB MCP (stdio or Streamable HTTP)
```

## Highlights

- **Dialect-agnostic SQL guardrails** — strict `sqlglot` AST allowlisting (`SELECT`, set operations, `SHOW`, `DESCRIBE`, non-`ANALYZE` `EXPLAIN`) with fail-closed outer `LIMIT` clamping across Trino, Postgres, DuckDB, Snowflake, BigQuery, SQLite, and T-SQL.
- **Git-backed tribal knowledge** — plain markdown entries in `.sqlkeeper/` with YAML frontmatter for joins, gotchas, business terms, and `partition_by` / `required_filters` rules that warn automatically on unfiltered queries.
- **Direct DB or MCP proxy** — connect directly via zero-extra SQLite, native DuckDB, or SQLAlchemy 2.0, or wrap an existing upstream query MCP while hiding non-allowlisted write/DDL tools.
- **Idempotent seeding & validation** — bootstrap domain catalogs from multi-dialect DDL, dbt (`manifest.json` / schema YAML), and SQLMesh, and validate tables, columns, and `query_template` SQL blocks live or offline in CI.
- **Optional human approval** — direct active writes by default (`require_approval: false`), or opt-in `_staging/` drafts (`require_approval: true`) promoted via CLI or git PR.

## Quickstart

Requires **Python 3.10+**. Works out of the box with `uvx` for SQLite or offline/knowledge-only mode:

```bash
# Serve over MCP against a local SQLite database
uvx sqlkeeper --dsn sqlite:///demo.db serve

# Check SQL offline in your terminal, CI, or PreToolUse hook
uvx sqlkeeper --dialect postgres check "SELECT * FROM sales.orders LIMIT 50000"
```

Or install from source:

```bash
git clone https://tangled.org/julian.levhicks.com/sqlkeeper.git
cd sqlkeeper
uv sync
uv run sqlkeeper --help
```

## Documentation

- [Quickstart & Configuration](docs/quickstart.md) — installation, `sqlkeeper.yaml`, environment variables, MCP client setup, and CLI reference
- [Execution Backends](docs/backends.md) — Direct DB drivers (SQLite, DuckDB, SQLAlchemy 2.0) and upstream MCP Proxy (`stdio` & Streamable HTTP)
- [Knowledge Store & Seeding](docs/knowledge.md) — `.sqlkeeper/` layout, entry format, DDL/dbt/SQLMesh seeding, validation, and approval workflow
- [Guardrails & MCP Reference](docs/guardrails.md) — SQL AST allowlist, outer `LIMIT` clamping, filter rules, `sqlkeeper check` hooks, and MCP tools

## License

MIT. See [LICENSE](LICENSE).
