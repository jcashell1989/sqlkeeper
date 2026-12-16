# Guardrails & MCP Reference

## Read-Only SQL Guardrail (`sqlglot`)

Every query passed to `run_query`, `sqlkeeper query`, or `sqlkeeper check` is parsed with `sqlglot` in the configured dialect before touching any backend.

### Allowed Statements

- `SELECT` (including CTEs and subqueries)
- Set operations: `UNION`, `UNION ALL`, `INTERSECT`, `EXCEPT`
- Read-only metadata commands: `SHOW`, `DESCRIBE`
- `EXPLAIN` **without** `ANALYZE`, and **only** when the inner statement recursively passes validation

### Blocked Statements

- Any DDL/DML: `INSERT`, `UPDATE`, `DELETE`, `DROP`, `CREATE`, `ALTER`, `TRUNCATE`, `MERGE`, `COPY`, `GRANT`, `REVOKE`
- Procedural/session commands (`exp.Command` / `exp.Set`): `CALL`, `SET`, `EXECUTE`, `PREPARE`, `PRAGMA`, `ATTACH`, `DETACH`
- `SELECT ... INTO` (`exp.Into`) and locking reads (`SELECT ... FOR UPDATE`)
- Nested DDL/DML inside CTEs or subqueries (e.g., `WITH d AS (DELETE FROM t RETURNING *) SELECT * FROM d`)
- `EXPLAIN ANALYZE` (and `EXPLAIN` wrapping any blocked statement)
- Multi-statement batches (`SELECT 1; SELECT 2`) and unparseable SQL (fails closed)

## Outer `LIMIT` Clamping

- Inspects `LIMIT` / `FETCH FIRST` / T-SQL `TOP` on the **outermost** query only—limits inside CTEs or subqueries never bypass outer enforcement.
- Injects `default_limit` (default `100`) when no outer limit is present.
- Clamps explicit outer limits greater than `max_limit` (default `10000`) and non-numeric limits such as Postgres `LIMIT ALL` down to `max_limit`.
- Fails closed with an error if SQL cannot be parsed (no regex/string-append fallback).

## Pre-Flight Scan & Cost Guardrails

An outer `LIMIT` bounds returned rows, not the volume scanned by a full table scan, sort, or aggregation underneath it. When configured, `sqlkeeper` runs a non-executing pre-flight cost estimate **after** AST validation and outer `LIMIT` clamping, and **before** sending the query to execute.

- **Opt-in by default:** queries with no pre-flight thresholds incur zero extra round-trips. Setting any threshold auto-enables pre-flight unless `enabled: false` is set explicitly.
- **Safe by construction:** only validated `SELECT` / set-operation queries (`UNION`, `INTERSECT`, `EXCEPT`) trigger pre-flight—never `SHOW`, `DESCRIBE`, `EXPLAIN`, or unvalidated SQL, and never `EXPLAIN ANALYZE`.
- **Graceful degradation:** backends or engines that do not expose pre-flight estimates attach a non-blocking diagnostic note and allow execution to continue.

### Engine Support

| Engine / Backend | Pre-Flight Mechanism | Metrics Exposed |
| :--- | :--- | :--- |
| **PostgreSQL** (`DirectBackend`) | `EXPLAIN (FORMAT JSON)` (never `ANALYZE`) | Estimated scan/plan rows, planner `Total Cost` |
| **Trino / Presto** (`DirectBackend`) | `EXPLAIN (FORMAT JSON)` with text `EXPLAIN` fallback | Estimated scanned bytes, rows, CPU cost (when table stats exist) |
| **BigQuery** (`DirectBackend`) | Dry-run job (`dry_run=True`, `use_query_cache=False`) | `total_bytes_processed` |
| **SQLite / DuckDB / other / `McpProxyBackend`** | Degrades gracefully | Non-blocking diagnostic note |

### Configuration (`sqlkeeper.yaml` & Environment Variables)

Configure under `preflight:` (or its alias `cost_guardrails:`). Byte sizes accept integer bytes or human-readable units (`KB`/`MB`/`GB`/`TB`/`PB` in base 1000, or `KiB`/`MiB`/`GiB`/`TiB`/`PiB` in base 1024):

```yaml
# sqlkeeper.yaml
preflight:
  # enabled: true          # auto-enabled whenever any threshold is set
  warn_bytes: 500MB
  block_bytes: 5GB
  warn_rows: 1000000
  block_rows: 10000000
  warn_cost: 50000
  block_cost: 500000
```

You can also configure or override thresholds with flat environment variables: `SQLKEEPER_PREFLIGHT_ENABLED`, `SQLKEEPER_MAX_ESTIMATED_BYTES_WARN`, `SQLKEEPER_MAX_ESTIMATED_BYTES_BLOCK`, `SQLKEEPER_MAX_ESTIMATED_ROWS_WARN`, `SQLKEEPER_MAX_ESTIMATED_ROWS_BLOCK`, `SQLKEEPER_MAX_ESTIMATED_COST_WARN`, and `SQLKEEPER_MAX_ESTIMATED_COST_BLOCK`.

Pre-flight estimates, warnings, and block errors surface consistently across `run_query` (MCP), `sqlkeeper query`, and `sqlkeeper check` (when a backend is configured and pre-flight is enabled or `--preflight` is passed). In `sqlkeeper check --strict`, pre-flight warnings cause a non-zero exit code; when no backend is configured, `sqlkeeper check` stays 100% offline.

## Knowledge-Driven Assumptions & Filter Rules

For every query, `sqlkeeper` extracts:

- **Tables used** — unified 1/2/3-part identifiers with CTE aliases excluded, matched against `.sqlkeeper/` by trailing path segments (never raw substring matching).
- **Join logic** — full `JOIN ON` predicates and `USING (…)` clauses.
- **Filters & date handling** — `WHERE` predicates and temporal bounds.
- **Guardrail warnings & optional blocking** — evaluates `partition_by` and `required_filters` declared in `.sqlkeeper/` (manually or via seeding) per table reference and query scope. By default (`filter_enforcement: warn`), missing filters emit warnings (and fail `sqlkeeper check --strict`). Set `filter_enforcement: block` (or selectively `partition_filter_enforcement: block` / `required_filter_enforcement: block`, or env vars `SQLKEEPER_FILTER_ENFORCEMENT`, `SQLKEEPER_PARTITION_FILTER_ENFORCEMENT`, `SQLKEEPER_REQUIRED_FILTER_ENFORCEMENT`) to reject queries missing required filters in both `sqlkeeper check` and `run_query` before they ever reach the database backend.

## Offline Check & Agent Hooks (`sqlkeeper check`)

Run SQL validation, outer `LIMIT` rewriting, and knowledge guardrail checks completely offline with zero database credentials:

```bash
# Exits 0 on valid read-only SQL, 1 on blocked/invalid SQL
sqlkeeper --dialect postgres check "SELECT * FROM commerce.orders WHERE order_date = '2026-03-01'"

# Strict JSON mode for CI or Claude Code / Cursor PreToolUse hooks
# Also exits 1 if partition_by / required_filters (or live pre-flight) warnings fire
sqlkeeper --dialect postgres check "SELECT * FROM commerce.orders" --strict --json

# Run live pre-flight scan/cost estimation when a backend is configured
sqlkeeper --dsn postgresql+psycopg://user:pass@localhost/db check "SELECT * FROM commerce.orders" --preflight --json
```

See the [Claude Code and Cursor hook setup guide](hooks.md) for tested adapter scripts, `.claude/settings.json` and `.cursor/hooks.json` configs, fail-closed error handling, and scope limitations.

## Exposed MCP Tools

| Tool | Availability | Description |
| :--- | :--- | :--- |
| `discover_tables` | Always | Merges knowledge hits with backend table discovery; degrades gracefully to knowledge-only. |
| `get_table_schema` | Always | Returns column metadata merged with tribal knowledge; degrades gracefully to knowledge-only. |
| `run_query` | Always | Validates SQL, clamps outer `LIMIT`, checks knowledge rules, and executes on the configured backend. |
| `get_knowledge` | Always | Tokenized relevance search across active tribal knowledge entries. |
| `validate_knowledge` | Always | Validates entries (tables, columns, `query_template` SQL blocks) live or offline against seeded catalogs. |
| `save_learning` | `require_approval: false` | Writes a new active knowledge entry directly into `.sqlkeeper/domains/`. |
| `update_learning` | `require_approval: false` | Updates the content of an existing active entry. |
| `deprecate_learning` | `require_approval: false` | Marks an active entry deprecated so it stops appearing in search. |
| `propose_learning` | `require_approval: true` | Stages a draft entry in `.sqlkeeper/_staging/` for human approval via CLI or git. |
| *`<passthrough>`* | Optional (`mcp_proxy`) | Any upstream read-only tool explicitly allowlisted in `backend.passthrough_tools`. |

## Exposed MCP Resources

Active tribal knowledge catalogs and entries under `.sqlkeeper/` are exposed as read-only Markdown MCP Resources (`mime_type: text/markdown`):

| URI / Template | Kind | Description |
| :--- | :--- | :--- |
| `sqlkeeper://domains` | Concrete resource | Index of all active knowledge domains and their entries with direct resource URIs. |
| `sqlkeeper://domains/{domain}` | Template & dynamic resources | Domain summary, table list, active domain catalog, and entries for a specific domain. |
| `sqlkeeper://domains/{domain}/{slug}` | Template & dynamic resources | Full Markdown content and metadata for an individual active entry (slug derived from its relative file path under `domains/<domain>/`, URL-encoded as needed). |

- **Live disk reflection:** `resources/list` dynamically reflects the current active files on disk—newly saved, approved, updated, deprecated, or deleted entries appear or disappear immediately without restarting the server.
- **Strict exclusion:** Entries under `_staging/`, reserved `_*` directories, and entries with `status: deprecated` (or any status other than `active`) are excluded from both resource listings and direct `resources/read` requests. Path-traversal attempts (such as `..` or percent-encoded equivalents) and unknown URIs fail cleanly with a not-found error.

## Exposed MCP Prompts

Reusable workflow prompts guide agents through common exploration, review, and knowledge-capture tasks:

| Prompt | Arguments | Description |
| :--- | :--- | :--- |
| `explore_domain` | `domain` (required), `question` (optional) | Guided workflow to inspect `sqlkeeper://domains/{domain}`, search tribal knowledge (`get_knowledge`), discover tables (`discover_tables`), and inspect schemas (`get_table_schema`). |
| `review_sql` | `sql` (required), `context` (optional) | Guided workflow to check a SQL query against tribal knowledge, schema metadata, configured SQL dialect, outer `LIMIT` rules, and partition/filter guardrails (`get_knowledge`, `get_table_schema`, `run_query`). |
| `capture_learning` | `topic` (required), `domain` (optional), `sql` (optional) | Guided workflow to document a new learning with `aliases` and per-table `table_rules`. Respects `require_approval`: instructs `save_learning` / `update_learning` / `deprecate_learning` when `false`, or `propose_learning` (staging in `_staging/` for human review) when `true`. |
