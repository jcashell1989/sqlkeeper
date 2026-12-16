# Quickstart & Configuration

## Installation

### Run with `uvx`

SQLite and offline/knowledge-only modes require zero extra drivers:

```bash
uvx sqlkeeper --dsn sqlite:///demo.db serve
uvx sqlkeeper --dialect postgres check "SELECT * FROM sales.orders"
```

Include optional driver extras on the fly:

```bash
uvx --with duckdb sqlkeeper --dsn duckdb:///analytics.duckdb serve
uvx --with "psycopg[binary]" sqlkeeper --dsn postgresql+psycopg://user:pass@localhost/db serve
uvx --with trino sqlkeeper --dsn trino://user@trino.internal:8080/iceberg serve
```

### Install from Source

```bash
git clone https://tangled.org/julian.levhicks.com/sqlkeeper.git
cd sqlkeeper
uv sync                  # core (SQLite + SQLAlchemy + MCP)
uv sync --extra postgres # or --extra duckdb / --extra trino
```

## Project Scaffolding (`sqlkeeper init`)

Initialize a new or existing project with a credential-free `sqlkeeper.yaml` and `.sqlkeeper/` knowledge directory:

```bash
# Initialize in the current project root (auto-seeds detected DDL, dbt, or SQLMesh sources)
sqlkeeper init

# Initialize a specific directory with a dialect and sanitized DSN template
sqlkeeper init ./my-analytics --dialect postgres --dsn 'postgresql+psycopg://analyst:${PG_PASSWORD}@db.internal:5432/analytics'

# Scaffold configuration and directories without running the seeder yet
sqlkeeper init --no-seed
```

- Preserves any existing `sqlkeeper.yaml` and `.sqlkeeper/` entries on repeat runs.
- Replaces inline credentials in `--dsn` with `${ENV_VAR}` placeholders so secrets are never written to `sqlkeeper.yaml`.
- Reuses `sqlkeeper knowledge seed` automatically when local DDL (`schema/`), dbt (`dbt_project.yml` / `target/manifest.json`), or SQLMesh (`sqlmesh/models/`) files are present.

## Configuration

`sqlkeeper` resolves the project root from your current working directory (`.git`, `sqlkeeper.yaml`, or `.sqlkeeper/`) and never writes into `site-packages`.

Precedence (highest to lowest): **CLI flags** (`--dsn`, `--dialect`, `--config`) → **Environment variables** (`SQLKEEPER_*`) → **`sqlkeeper.yaml`** → **Defaults**.

```yaml
# sqlkeeper.yaml
dsn: postgresql+psycopg://analyst:${PG_PASSWORD}@db.internal:5432/analytics
default_limit: 100
max_limit: 5000
require_approval: false
# Optional pre-flight scan/cost guardrails (opt-in; auto-enabled when any threshold is set):
# preflight:
#   warn_bytes: 500MB
#   block_bytes: 5GB
#   warn_rows: 1000000
#   block_rows: 10000000
#   warn_cost: 50000
#   block_cost: 500000
# Optional PII & restricted-column guardrails (strictly opt-in; disabled by default):
# pii:
#   enabled: true
#   enforcement: warn        # warn | block
#   redaction: redact        # none | redact | hash (salt via SQLKEEPER_PII_HASH_SALT env var)
#   restricted_columns:
#     "*": [ssn]
#     users: [email, phone]
```

`${VAR}` placeholders inside `dsn`, `url`, `env`, and `headers` expand automatically from your environment.

### Environment Variables

| Variable | Default | Description |
| :--- | :--- | :--- |
| `SQLKEEPER_DSN` | none | Direct database DSN (`sqlite:///…`, `duckdb:///…`, `postgresql://…`, `trino://…`). |
| `SQLKEEPER_DIALECT` | inferred from DSN/preset | `sqlglot` dialect (`sqlite`, `duckdb`, `postgres`, `trino`, `snowflake`, `bigquery`, `tsql`, `mysql`). |
| `SQLKEEPER_KNOWLEDGE_DIR` | `<repo root>/.sqlkeeper` | Directory storing git-backed markdown knowledge files. |
| `SQLKEEPER_DEFAULT_LIMIT` | `100` | Outer `LIMIT` injected when a query omits one. |
| `SQLKEEPER_MAX_LIMIT` | `10000` | Hard ceiling for outer `LIMIT` clamping. |
| `SQLKEEPER_QUERY_TIMEOUT` | `30` | Direct query execution timeout in seconds (`0` disables timeout). |
| `SQLKEEPER_READ_ONLY` | `true` | Enable database-level read-only sessions in `DirectBackend` where supported. |
| `SQLKEEPER_FILTER_ENFORCEMENT` | `warn` | Knowledge filter rule policy: `warn` (default) or `block`. |
| `SQLKEEPER_PREFLIGHT_ENABLED` | `false` (auto `true` if threshold set) | Enable or disable pre-flight scan/cost estimation before query execution. |
| `SQLKEEPER_MAX_ESTIMATED_BYTES_WARN` | none | Warn when estimated scanned bytes exceed this size (e.g. `500MB`, `1GiB`, or bytes). |
| `SQLKEEPER_MAX_ESTIMATED_BYTES_BLOCK` | none | Block before execution when estimated scanned bytes exceed this size. |
| `SQLKEEPER_MAX_ESTIMATED_ROWS_WARN` | none | Warn when estimated plan/scan rows exceed this integer count. |
| `SQLKEEPER_MAX_ESTIMATED_ROWS_BLOCK` | none | Block before execution when estimated plan/scan rows exceed this integer count. |
| `SQLKEEPER_MAX_ESTIMATED_COST_WARN` | none | Warn when estimated planner cost (e.g. Postgres `Total Cost`) exceeds this number. |
| `SQLKEEPER_MAX_ESTIMATED_COST_BLOCK` | none | Block before execution when estimated planner cost exceeds this number. |
| `SQLKEEPER_PII_ENABLED` | `false` | Opt in to PII / restricted-column AST guardrails and optional result redaction. |
| `SQLKEEPER_PII_ENFORCEMENT` | `warn` | PII guardrail policy when enabled: `warn` (default) or `block`. |
| `SQLKEEPER_PII_REDACTION` | `none` | Optional result transformation when enabled: `none` (default), `redact`, or `hash`. |
| `SQLKEEPER_PII_RESTRICTED_COLUMNS` | none | Comma-separated global restricted column names (applied under `"*"`). |
| `SQLKEEPER_PII_HASH_SALT` | empty | Optional env-only salt prepended before SHA-256 hashing when `redaction=hash`. |
| `SQLKEEPER_REQUIRE_APPROVAL` | `false` | Stage agent learnings in `_staging/` for human CLI/git review. |
| `SQLKEEPER_CATALOG` | none | Default catalog name for multi-catalog engines (e.g., Trino). |
| `SQLKEEPER_BACKEND` | auto-detected | `direct` or `mcp_proxy`. |
| `SQLKEEPER_MCP_COMMAND` | none | Upstream stdio MCP executable. |
| `SQLKEEPER_MCP_ARGS` | none | Upstream stdio MCP arguments (JSON array or shell-split string). |
| `SQLKEEPER_MCP_URL` | none | Upstream Streamable HTTP MCP endpoint URL. |
| `SQLKEEPER_MCP_PRESET` | none | Built-in proxy preset (`mcp-trino`, `postgres-mcp`, `snowflake-mcp`, `bigquery-mcp`, `duckdb-mcp`, `sqlite-mcp`). |
| `SQLKEEPER_MCP_QUERY_TOOL` | auto-detected | Explicit upstream query tool name. |
| `SQLKEEPER_MCP_SQL_ARG` | auto-detected | Explicit SQL parameter name on the upstream query tool. |
| `SQLKEEPER_MCP_SCHEMA_TOOL` | auto-detected | Optional upstream table-describe tool name. |
| `SQLKEEPER_MCP_LIST_TABLES_TOOL` | auto-detected | Optional upstream table-listing tool name. |
| `SQLKEEPER_MCP_PASSTHROUGH_TOOLS` | none | Comma-separated or JSON list of allowlisted read-only upstream tools. |

## MCP Client Setup

Add `sqlkeeper` to your MCP client config (e.g., Claude Code `~/.claude.json` or project `.mcp.json`):

```json
{
  "mcpServers": {
    "sqlkeeper": {
      "command": "uvx",
      "args": ["sqlkeeper", "serve"],
      "env": {
        "SQLKEEPER_DSN": "sqlite:///analytics.db"
      }
    }
  }
}
```

## CLI Reference

```bash
sqlkeeper init [PATH] [--dialect ...] [--dsn ...] [--no-seed]  # scaffold sqlkeeper.yaml and .sqlkeeper/
sqlkeeper serve                                       # start MCP server over stdio
sqlkeeper check "SELECT * FROM sales.orders"          # validate SQL offline (add --preflight with a backend)
sqlkeeper query "SELECT count(*) FROM sales.orders"   # run validated query via backend
sqlkeeper discover "orders by region"                 # search knowledge + backend tables
sqlkeeper schema sales.orders                         # inspect columns via backend
sqlkeeper get-knowledge "revenue"                     # search active tribal knowledge
sqlkeeper knowledge list [--staged]                   # list active or staged entries
sqlkeeper knowledge approve <file> | --all            # promote staged entries
sqlkeeper knowledge reject <file>                     # delete a staged entry
sqlkeeper knowledge seed [--schema-dir] [--dbt-dir] [--sqlmesh-dir]
sqlkeeper knowledge validate [--domain NAME] [--offline] [--fail-on-issues]
```

## Development

```bash
uv sync --extra duckdb
uv run pytest -rs
uv run ruff check .
```

See [docs/testing.md](testing.md) for running live PostgreSQL and Trino integration tests locally via Docker.
