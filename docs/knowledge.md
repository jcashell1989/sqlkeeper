# Knowledge Store & Seeding

## Directory Layout

Knowledge lives as plain git-tracked markdown files in `.sqlkeeper/` (override with `SQLKEEPER_KNOWLEDGE_DIR`):

```text
.sqlkeeper/
├── _staging/      # Draft entries awaiting human approval (when require_approval: true)
├── _validation/   # Live/offline validation reports (report.md)
└── domains/       # Active domain catalogs and tribal knowledge entries
```

`KnowledgeStore` sanitizes domains and slugs, validates `entry_type`, prevents same-day filename overwrites, and enforces strict path containment within `.sqlkeeper/` (and `.sqlkeeper/_staging/` for `approve` / `reject`).

## Entry Format

Supported `type` values: `term_mapping`, `join_pattern`, `query_template`, `gotcha`, `column_semantic`, and `domain_catalog`.

```markdown
---
type: gotcha
domain: commerce
tables:
  - commerce.orders
aliases:
  - GMV
  - gross merchandise value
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

- `aliases` (optional list of strings) records business synonyms, acronyms, and alternate names (for example, `ARR`, `annual recurring revenue`, `churn`, `GMV`) so entries are retrieved reliably even when a user's wording does not appear in the title or body. Pass `aliases` via `save_learning` or `propose_learning`, or add them directly to frontmatter; `approve`, `update_entry`, and `deprecate` preserve them automatically.
- `partition_by` and `required_filters` (or per-table `table_rules` in `domain_catalog` files) feed directly into SQL guardrail warnings.

## Search & Ranking (SQLite FTS5 BM25)

`KnowledgeStore.search()` uses a zero-dependency, in-memory SQLite FTS5 index (`porter unicode61` tokenizer) with weighted `bm25()` ranking across `tables`, `aliases`, `title`, `domain`, `columns`, and `body`:

- **Automatic synchronization:** Before each search, the in-memory index checks file fingerprints (`mtime`, `size`, inode) across active markdown files and updates only created, modified, or removed entries—including external edits from `git pull` or a manual editor. No binary or untracked index files are written to `.sqlkeeper/`.
- **Active-only filtering:** Entries under `_staging/` and entries with `status: deprecated` are never indexed or returned in search results.
- **Structural boosts & phrase queries:** Weighted BM25 scores are combined with boosts for trailing table-segment matches (for example, querying `orders` or `sales.orders` boosts `analytics.sales.orders`), exact/phrase alias matches, title/domain matches, and multi-word phrases. Double-quoted spans (such as `"annual recurring revenue"`) run as exact FTS5 phrase queries, and punctuation or FTS5 operators (`*`, `.`, `-`, `OR`, `NOT`, `NEAR`) are safely escaped.

## Idempotent Seeding (DDL, dbt, SQLMesh, and Live Database)

Seed domain catalogs from existing schema sources or directly from your configured database / MCP proxy backend without overwriting human-authored notes or frontmatter rules:

```bash
# Local schema / dbt / SQLMesh files
sqlkeeper knowledge seed \
  --schema-dir ./schema \
  --dbt-dir ./dbt_project \
  --sqlmesh-dir ./sqlmesh/models

# Live database or upstream MCP backend introspection
sqlkeeper --dsn postgresql://... knowledge seed --from-db \
  --schema sales --schema billing \
  --include "fct_*" --exclude "*_tmp" \
  --dry-run
```

- **Live backend (`--from-db`):** Introspects schemas, tables, columns, and comments through the configured `DirectBackend` or `McpProxyBackend`. Supports repeatable `--schema`, `--include`, and `--exclude` filters plus `--dry-run` preview mode, degrades gracefully on partial metadata (e.g. missing comments), and preserves human-authored notes and frontmatter guardrail rules on re-runs.

- **Multi-dialect DDL (`--schema-dir`):** Parses `CREATE TABLE` statements via `sqlglot` (Spark/Hive `PARTITIONED BY`, Trino/Iceberg `WITH (partitioning = ARRAY[…])`, Postgres `PARTITION BY RANGE`, BigQuery `PARTITION BY` + `OPTIONS(description=…)`, Snowflake `CLUSTER BY`), populating column catalogs and `table_rules` frontmatter automatically.
- **dbt (`--dbt-dir`):** Reads `target/manifest.json` and/or `models/**/*.yml` for model/source descriptions, columns, tags, `partition_by`, and `meta.required_filters`.
- **SQLMesh (`--sqlmesh-dir`):** Parses `MODEL (…)`, `time_column`, `partitioned_by`, `grain`, `cron`, declared columns, and `sqlglot`-extracted lineage.

## Live & Offline Validation

Validate referenced tables (`stale`), frontmatter/guardrail columns (`broken`), and `sql` fenced blocks inside `query_template` entries (`broken`):

```bash
# Validate against a live database backend
sqlkeeper --dsn postgresql://... knowledge validate

# Validate offline in CI against seeded domain catalogs (no DB credentials needed)
sqlkeeper knowledge validate --offline --fail-on-issues
```

Reports are written to `.sqlkeeper/_validation/report.md`.

## Optional Human-Approval Workflow

- **Default (`require_approval: false`):** Exposes `save_learning`, `update_learning`, and `deprecate_learning` on the MCP server so agents write active entries directly.
- **Governed (`require_approval: true`):** Exposes **only** `propose_learning` on the MCP server, writing drafts to `.sqlkeeper/_staging/` (invisible to `search()` until promoted). Approval stays human-only via CLI or git PR:

```bash
sqlkeeper knowledge list --staged
sqlkeeper knowledge approve <filename>   # or --all
sqlkeeper knowledge reject <filename>
```
