# Execution Backends

`sqlkeeper` routes SQL execution and schema discovery behind a single async `ExecutionBackend` interface. If no backend is configured—or if the backend is temporarily unreachable—`discover_tables`, `get_table_schema`, `get_knowledge`, and `validate_knowledge` degrade gracefully to knowledge-only mode.

## DirectBackend

Connects directly to your database with bounded row fetching (`fetchmany(max_rows + 1)`) and an in-memory TTL metadata cache so multi-keyword discovery does not trigger repeated full catalog scans.

`dialect` is automatically inferred from the DSN scheme when omitted.

### Read-Only Database Sessions

In addition to `sqlglot` AST validation, `DirectBackend` enables database-level read-only session protections by default (`backend.read_only: true`, override with `SQLKEEPER_READ_ONLY=false`):

- **File-backed SQLite (`sqlite:///path/to.db`):** Executes and verifies `PRAGMA query_only = ON` on every new connection and every pooled connection checkout. Ordinary reads and schema inspection continue to work; any write attempt fails at SQLite with a read-only error.
- **File-backed DuckDB (`duckdb:///path/to.duckdb`):** Opens the database file with `read_only=True` by default (unless `?read_only=false` is explicitly set in the DSN or `backend.read_only: false`).
- **PostgreSQL (`postgresql://...`):** Runs `SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY` on every new connection and every pooled connection checkout so fresh and reused sessions reject writes while preserving reads and catalog inspection.
- **In-memory databases (`sqlite:///:memory:`, `duckdb:///:memory:`):** Read-only session mode is not enabled automatically because in-memory databases start empty and cannot be opened read-only.
- **Unsupported drivers (Trino, Snowflake, BigQuery, MySQL, etc.):** Do not have automatic driver-level session enforcement in `DirectBackend`; they rely on `sqlglot` AST validation plus least-privilege database roles.
- **Database permissions & fail-closed behavior:** Always grant `sqlkeeper` a read-only database user/role as defense-in-depth (mandatory for engines without session read-only enforcement). On supported engines, if a requested read-only protection cannot be enabled or verified, `DirectBackend` fails closed with a `BackendError` instead of silently falling back to a writable session.

### Query Timeouts & Cancellation

`DirectBackend` enforces a configurable execution timeout (default **`30` seconds** via `query_timeout_seconds` in `sqlkeeper.yaml` or `SQLKEEPER_QUERY_TIMEOUT`; set to `0` to disable) and cancels database work when the timeout expires:

- **SQLite:** Installs a per-connection progress handler (`set_progress_handler`) that interrupts the running SQLite VM when the deadline passes and resets cleanly in `finally`, leaving other connections and subsequent queries unaffected.
- **DuckDB:** Runs each query on an isolated child cursor (`conn.cursor()`) and calls `cursor.interrupt()` from a timer when the timeout expires without interrupting concurrent cursors.
- **PostgreSQL:** Executes transaction-scoped `SET LOCAL statement_timeout = <ms>` before each query so PostgreSQL cancels slow queries server-side (`57014`) and automatically resets at transaction end.
- **Trino:** Configures the `query_max_execution_time` session property and cancels the running Trino cursor via `cursor.cancel()` on timeout, stopping server-side execution without affecting unrelated queries.

### SQLite (Zero Extras)

```yaml
# sqlkeeper.yaml
dsn: sqlite:///analytics.db
```

### DuckDB (Native Driver)

Uses the native `duckdb` Python driver directly (`uv sync --extra duckdb`):

```yaml
# sqlkeeper.yaml
dsn: duckdb:///warehouse.duckdb?read_only=true
```

### PostgreSQL, Trino, Snowflake, BigQuery & Others (SQLAlchemy 2.0)

Uses SQLAlchemy 2.0 with `pool_pre_ping=True` and `sqlalchemy.inspect()` (with 3-part `catalog.schema.table` support where applicable).

**PostgreSQL (`uv sync --extra postgres`):**

```yaml
dsn: postgresql+psycopg://analyst:${PG_PASSWORD}@db.internal:5432/analytics
```

**Trino (`uv sync --extra trino`):**

```yaml
dialect: trino
catalog: iceberg
backend:
  type: direct
  dsn: trino://analyst@trino.internal:8080/iceberg
```

Legacy `TRINO_HOST`, `TRINO_PORT`, `TRINO_USER`, `TRINO_USERNAME`, `TRINO_PASSWORD`, and `TRINO_HTTP_SCHEME` environment variables are also supported as a direct Trino fallback (HTTPS is enforced when password auth is enabled).

**Snowflake (with `snowflake-sqlalchemy`):**

```yaml
backend:
  type: direct
  dsn: snowflake://${SNOWFLAKE_USER}:${SNOWFLAKE_PASSWORD}@acme.us-east-1/ANALYTICS/PUBLIC
```

---

## McpProxyBackend

Place `sqlkeeper` directly between your AI agent and an existing database MCP server. `sqlkeeper` maintains a persistent `ClientSession` across the server's lifespan (keeping upstream SSO/auth and DB pools warm), validates and clamps SQL before forwarding, and **never** blindly exposes upstream write/DDL tools.

### Local `stdio` Upstream MCP (e.g., `snowflake-mcp`)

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
  # Only vetted read-only tools listed here are exposed to the agent
  passthrough_tools:
    - list_databases
```

### Remote Streamable HTTP Upstream MCP (e.g., `mcp-trino`)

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

### Tool Mapping, Presets & Fallbacks

- **Built-in presets:** `mcp-trino`, `postgres-mcp`, `snowflake-mcp`, `bigquery-mcp`, `duckdb-mcp`, and `sqlite-mcp`.
- **Smart auto-detection:** When `query_tool`/`sql_arg` are omitted and no preset matches, `McpProxyBackend` auto-detects unambiguous read-only query tools (explicitly ignoring names containing `write`, `drop`, `delete`, `insert`, `update`, `create`, `alter`, `mutate`, `ddl`, or `truncate`).
- **Result parsing:** Parses JSON tool responses (`{"columns": [...], "rows": [...]}` or lists of row dicts) into structured markdown tables; falls back cleanly to wrapping upstream text output.
- **Schema fallback:** Uses mapped `list_tables_tool` / `schema_tool` when available, and falls back to ANSI `INFORMATION_SCHEMA` queries via `query_tool` otherwise.
- **Passthrough allowlist & bypass prevention:** Only tools explicitly named in `passthrough_tools` are registered on the `sqlkeeper` MCP server, and only after connecting and verifying that the upstream SQL query tool is not in the allowlist. If `passthrough_tools` includes the upstream SQL execution tool—whether configured explicitly via `query_tool`, selected by a `preset`, or auto-detected—`sqlkeeper` rejects the configuration before exposing the tool and tells you to remove it from `passthrough_tools` and route queries through `run_query`.
- **Native upstream input schemas (breaking change from legacy `arguments` wrapper):** Each allowlisted passthrough tool preserves its upstream JSON Schema (parameter names, types, required fields, descriptions, and constraints) and accepts the upstream tool's original top-level argument shape directly. Clients that previously wrapped parameters in `{"arguments": {...}}` should migrate to passing top-level parameters directly (legacy wrapped calls receive an error explaining the new shape).
- **Operator security review required:** Passthrough tools bypass `run_query`'s SQL validation, `LIMIT` clamping, and filter rules. Operators **must** review every tool added to `passthrough_tools` to confirm it cannot execute arbitrary SQL or perform write/DDL operations, and restrict the list to vetted read-only metadata tools (such as `list_databases` or `list_catalogs`).
