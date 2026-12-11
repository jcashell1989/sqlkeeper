<p align="center">
  <img src="assets/logo-lockup.svg" alt="sqlkeeper" height="96" />
</p>

<p align="center">
  <strong>A lorekeeper and gatekeeper for your agentic SQL queries.</strong>
</p>

AI coding agents can write SQL, but they do not remember your warehouse's quirks—which tables need a partition filter, which legacy columns are deprecated, or how revenue is actually joined. `sqlkeeper` gives your agent a version-controlled markdown knowledge store in `.sqlkeeper/` paired with a dialect-agnostic [sqlglot](https://github.com/tobymao/sqlglot) read-only safety layer, sitting either directly in front of your database or transparently in front of any existing database MCP server.

- **Dialect-agnostic SQL guardrails:** Strict sqlglot AST allowlisting (`SELECT`, `UNION`/`INTERSECT`/`EXCEPT`, `SHOW`, `DESCRIBE`, and non-`ANALYZE` `EXPLAIN` with recursive inner validation). Blocks `INSERT`, `UPDATE`, `DELETE`, `DROP`, `CALL`, `SET`, `EXECUTE`, `PREPARE`, `SELECT ... INTO`, `FOR UPDATE`, data-modifying CTEs, and `EXPLAIN ANALYZE`.
- **Outer `LIMIT` clamping:** Inspects the outermost query only (ignoring CTE/subquery limits), injects a default limit when missing, clamps explicit `LIMIT`/`TOP`/`FETCH`/`LIMIT ALL` values above `max_limit`, and fails closed on unparseable SQL.
- **Knowledge-driven filter warnings:** Partition keys (`partition_by`) and required filters (`required_filters`) live in YAML frontmatter (authored manually or seeded from DDL, dbt, or SQLMesh) and automatically warn when queries omit them.
- **Two execution backends behind one interface:**
  1. **DirectBackend** — zero-extra SQLite out of the box, native DuckDB driver (`duckdb://`), and SQLAlchemy 2.0 (`postgresql://`, `trino://`, `snowflake://`, `bigquery://`, `mysql://`, `mssql://`, etc.) with bounded `fetchmany` and TTL schema caching.
  2. **McpProxyBackend** — wraps any existing upstream query MCP server over `stdio` or Streamable HTTP with a persistent `ClientSession`, explicit tool mapping (hiding upstream write/DDL tools), and optional `passthrough_tools` allowlisting.
- **Git-native tribal knowledge with optional human approval:** Plain markdown files with YAML frontmatter in `.sqlkeeper/`. Direct active writes by default (`require_approval: false`), or opt-in staging in `_staging/` (`require_approval: true`) for human CLI/PR review.

---

## 30-Second Quickstart

Requires Python 3.10+. Works out of the box with `uvx` and zero database driver extras for SQLite (or knowledge-only mode):

```bash
# Run directly against a local SQLite database
uvx sqlkeeper --dsn sqlite:///demo.db serve

# Or check a SQL query offline in your terminal / CI hook
uvx sqlkeeper --dialect postgres check "SELECT * FROM sales.orders LIMIT 50000"
```

With DuckDB (optional extra):

```bash
uvx --with duckdb sqlkeeper --dsn duckdb:///analytics.duckdb serve
```

Or install from source:

```bash
git clone https://tangled.org/julian.levhicks.com/sqlkeeper.git
cd sqlkeeper
uv sync
uv run sqlkeeper --help
```

---

## Configuration

`sqlkeeper` resolves project roots from your current working directory (`.git`, `sqlkeeper.yaml`, or `.sqlkeeper/`)—never inside `site-packages`. Configure via `sqlkeeper.yaml`, `SQLKEEPER_*` environment variables, or CLI flags (`--config`, `--dsn`, `--dialect`). Environment variables and CLI flags override YAML.

### Direct Database Backends (SQLAlchemy 2.0 / SQLite / DuckDB)

`dialect` is automatically inferred from `dsn` when omitted.

**PostgreSQL (`uv sync --extra postgres`):**

```yaml
# sqlkeeper.yaml
dsn: postgresql+psycopg://analyst:${PG_PASSWORD}@db.internal:5432/analytics
default_limit: 100
max_limit: 5000
require_approval: false
```

**Trino (`uv sync --extra trino`):**

```yaml
# sqlkeeper.yaml
dialect: trino
catalog: iceberg
backend:
  type: direct
  dsn: trino://analyst@trino.internal:8080/iceberg
```

*(Legacy `TRINO_HOST`, `TRINO_PORT`, `TRINO_USER`, `TRINO_USERNAME`, `TRINO_PASSWORD`, and `TRINO_HTTP_SCHEME` environment variables are also supported as a direct Trino fallback.)*

**Snowflake (with `snowflake-sqlalchemy` installed):**

```yaml
# sqlkeeper.yaml
backend:
  type: direct
  dsn: snowflake://${SNOWFLAKE_USER}:${SNOWFLAKE_PASSWORD}@acme.us-east-1/ANALYTICS/PUBLIC
```

### Upstream MCP Proxy Backend

Already running `snowflake-mcp`, `mcp-trino`, `postgres-mcp`, or a custom internal DB MCP server? Place `sqlkeeper` directly in front of it to add sqlglot read-only guardrails, outer `LIMIT` clamping, tribal knowledge, and tool filtering—without exposing upstream write/DDL tools.

**Wrapping a local `stdio` MCP server (e.g., `snowflake-mcp`):**

```yaml
# sqlkeeper.yaml
dialect: snowflake
require_approval: true
backend:
  type: mcp_proxy
  preset: snowflake-mcp
  command: uvx
  args: ["mcp-snowflake-server"]
  env:
    SNOWFLAKE_ACCOUNT: "${SNOWFLAKE_ACCOUNT}"
    SNOWFLAKE_USER: "${SNOWFLAKE_USER}"
  query_tool: read_query
  sql_arg: query
  list_tables_tool: list_tables
  schema_tool: describe_table
  # Only vetted read-only upstream tools listed here are exposed to the agent
  passthrough_tools:
    - list_databases
```

**Wrapping a remote Streamable HTTP MCP server (e.g., `mcp-trino`):**

```yaml
# sqlkeeper.yaml
dialect: trino
backend:
  type: mcp_proxy
  preset: mcp-trino
  url: https://mcp-trino.internal.example.com/mcp
  headers:
    Authorization: "Bearer ${MCP_TRINO_TOKEN}"
```

### MCP Client Setup (Claude Code / Cursor)

Add `sqlkeeper` to your MCP client config (for Claude Code, `~/.claude.json` or `.mcp.json`):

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

---

## Knowledge Store & Seeding

Knowledge lives in `.sqlkeeper/` (override with `SQLKEEPER_KNOWLEDGE_DIR`):

```text
.sqlkeeper/
├── _staging/      # Proposed entries awaiting human approval (when require_approval: true)
├── _validation/   # Live/offline validation reports (report.md)
└── domains/       # Active domain catalogs and tribal knowledge entries
```

Each entry is plain markdown with YAML frontmatter:

```markdown
---
type: gotcha
domain: commerce
tables:
  - commerce.orders
partition_by:
  - order_date
required_filters:
  - tenant_id
columns:
  - order_id
  - order_date
  - tenant_id
  - amount_cents
status: active
confidence: high
created: '2026-03-01'
validated: '2026-03-01'
---
# Orders partitioning and tenant isolation

Always filter `commerce.orders` by `order_date` and `tenant_id`.
Unfiltered scans read the entire table history.
```

### Seeding from DDL, dbt, and SQLMesh

Seed domain catalogs idempotently—re-running updates managed sections without creating duplicates and automatically extracts partition keys into `table_rules` frontmatter:

```bash
# Seed from multi-dialect CREATE TABLE DDL, dbt (manifest.json / schema YAML), and SQLMesh
sqlkeeper knowledge seed \
  --schema-dir ./schema \
  --dbt-dir ./dbt_project \
  --sqlmesh-dir ./sqlmesh/models

# Validate knowledge entries (tables, columns, and query_template SQL blocks) offline in CI
sqlkeeper knowledge validate --offline --fail-on-issues
```

### Optional Human-Approval Workflow

- **Default (`require_approval: false`):** The MCP server exposes `save_learning`, `update_learning`, and `deprecate_learning` so agents capture verified knowledge immediately.
- **Governed (`require_approval: true`):** The MCP server exposes **only** `propose_learning`, writing drafts to `.sqlkeeper/_staging/` (excluded from search until promoted). Humans review and promote via CLI or git PR:

```bash
sqlkeeper knowledge list --staged
sqlkeeper knowledge approve <filename>   # or --all
sqlkeeper knowledge reject <filename>
```

---

## Offline SQL Guardrail (`sqlkeeper check`)

Validate SQL queries offline against sqlglot AST rules and `.sqlkeeper/` partition/filter rules—ideal for CI checks or Claude Code / Cursor `PreToolUse` hooks:

```bash
# Basic check (exits 0 on valid read-only SQL, 1 on blocked/invalid SQL)
sqlkeeper --dialect postgres check "SELECT * FROM commerce.orders WHERE order_date = '2026-03-01'"

# Strict JSON mode for hooks/CI (also exits 1 on missing partition/required filter warnings)
sqlkeeper --dialect postgres check "SELECT * FROM commerce.orders" --strict --json
```

---

## MCP Tools

| Tool | Availability | What it does |
|------|--------------|--------------|
| `discover_tables` | Always | Merges knowledge hits with backend table discovery; degrades gracefully to knowledge-only. |
| `get_table_schema` | Always | Returns column metadata merged with tribal knowledge; degrades gracefully to knowledge-only. |
| `run_query` | Always | Validates SQL via sqlglot, clamps outer `LIMIT`, checks knowledge rules, and executes on the backend. |
| `get_knowledge` | Always | Tokenized relevance search across active tribal knowledge entries. |
| `validate_knowledge` | Always | Checks entries (tables, columns, `query_template` SQL blocks) against live backend or offline seeded catalogs. |
| `save_learning` | `require_approval: false` | Writes a new active knowledge entry directly into `.sqlkeeper/domains/`. |
| `update_learning` | `require_approval: false` | Updates an existing active entry. |
| `deprecate_learning` | `require_approval: false` | Marks an active entry deprecated so it stops appearing in search. |
| `propose_learning` | `require_approval: true` | Stages a draft entry in `.sqlkeeper/_staging/` for human approval via CLI/git. |
| *`<passthrough>`* | Optional (`mcp_proxy`) | Any upstream read-only tool explicitly allowlisted in `backend.passthrough_tools`. |

---

## Environment Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SQLKEEPER_DSN` | none | Direct database DSN (`sqlite:///...`, `duckdb:///...`, `postgresql://...`, `trino://...`). |
| `SQLKEEPER_DIALECT` | inferred from DSN/preset | sqlglot dialect (`sqlite`, `duckdb`, `postgres`, `trino`, `snowflake`, `bigquery`, `tsql`, `mysql`). |
| `SQLKEEPER_KNOWLEDGE_DIR` | `<repo root>/.sqlkeeper` | Directory storing markdown knowledge files. |
| `SQLKEEPER_DEFAULT_LIMIT` | `100` | Outer `LIMIT` injected when a query omits one. |
| `SQLKEEPER_MAX_LIMIT` | `10000` | Hard ceiling for outer `LIMIT` clamping. |
| `SQLKEEPER_REQUIRE_APPROVAL` | `false` | Stage agent learnings in `_staging/` for human CLI/git review. |
| `SQLKEEPER_CATALOG` | none | Default catalog name for multi-catalog warehouses (e.g., Trino). |
| `SQLKEEPER_BACKEND` | auto-detected | `direct` or `mcp_proxy`. |
| `SQLKEEPER_MCP_COMMAND` / `ARGS` | none | Upstream stdio MCP command and arguments. |
| `SQLKEEPER_MCP_URL` | none | Upstream Streamable HTTP MCP endpoint URL. |
| `SQLKEEPER_MCP_PRESET` | none | Built-in preset (`mcp-trino`, `postgres-mcp`, `snowflake-mcp`, `bigquery-mcp`, `duckdb-mcp`, `sqlite-mcp`). |
| `SQLKEEPER_MCP_QUERY_TOOL` / `SQL_ARG` | auto-detected | Explicit upstream query tool name and SQL argument name. |
| `SQLKEEPER_MCP_PASSTHROUGH_TOOLS` | none | Comma-separated or JSON list of allowlisted read-only upstream tools. |

---

## Development

```bash
uv sync
uv run pytest -q
uv run ruff check .
```

## License

MIT. See [LICENSE](LICENSE).
