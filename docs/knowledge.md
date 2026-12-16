# Knowledge Store & Seeding

## Directory Layout

Knowledge lives as plain git-tracked markdown files in `.sqlkeeper/` (override with `SQLKEEPER_KNOWLEDGE_DIR`):

```text
.sqlkeeper/
├── _staging/      # Draft entries awaiting human approval (when require_approval: true)
├── _sync/         # Optional remote sync manifest (atproto_state.json; never stores tokens)
├── _validation/   # Live/offline validation reports (report.md)
├── domains/       # Locally authored active domain catalogs and tribal knowledge entries
└── remotes/       # Optional offline cache of pulled ATProto entries (partitioned by DID/space)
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

## Pluggable Backends & Opt-In ATProto Sync

Knowledge persistence is defined by the `KnowledgeBackend` protocol (`sqlkeeper/knowledge/backend.py`). The default backend is `LocalMarkdownBackend` (`KnowledgeStore`), keeping plain git-tracked markdown in `.sqlkeeper/` with zero external services or runtime dependencies.

For portable personal knowledge across repositories or federated sharing of public/team dataset lore, you can opt in to `AtprotoKnowledgeBackend` (`sqlkeeper/knowledge/atproto.py`), which uses Python's standard library (`urllib.request`) and introduces no new mandatory runtime dependencies.

### Configuration (Disabled by Default)

Configure an `atproto:` (or `knowledge_backend:`) block in `sqlkeeper.yaml` and supply credentials **only** through environment variables:

```yaml
atproto:
  enabled: true
  # Public PDS or your own self-hosted PDS (only https:// and http:// are allowed)
  pds_url: https://pds.example.org
  did: did:plc:yourdidhere
  handle: alice.example.org
  # Restrict pulls strictly to trusted DIDs
  allowed_dids:
    - did:plc:yourdidhere
    - did:plc:teammatedid
  # Optional scope identifier for future ATProto Spaces partitioning
  space: space:data-platform
```

Environment variables:

- `SQLKEEPER_ATPROTO_PDS_URL` — Target PDS URL (`https://bsky.social`, `https://<host>.host.bsky.network`, or self-hosted PDS).
- `SQLKEEPER_ATPROTO_DID` — Author/target DID (`did:plc:...` or `did:web:...`).
- `SQLKEEPER_ATPROTO_HANDLE` — Login handle used with `com.atproto.server.createSession`.
- `SQLKEEPER_ATPROTO_APP_PASSWORD` — App password for authenticated pushes. **Never** put literal passwords or session tokens in `sqlkeeper.yaml` (literal credentials in YAML are rejected at config load time; `${ENV_VAR}` placeholders or `SQLKEEPER_ATPROTO_APP_PASSWORD` are required).
- `SQLKEEPER_ATPROTO_ALLOWED_DIDS` — Comma-, space-, or JSON-separated DID allowlist enforced on `pull`.
- `SQLKEEPER_ATPROTO_SPACE` — Optional space identifier for scoping pushes and pulls.

### Custom Lexicon (`dev.sqlkeeper.knowledge.entry`)

Records follow the bundled ATProto Lexicon schema at [`sqlkeeper/knowledge/lexicons/dev.sqlkeeper.knowledge.entry.json`](../sqlkeeper/knowledge/lexicons/dev.sqlkeeper.knowledge.entry.json) (`dev.sqlkeeper.knowledge.entry`), encoding:

- `type`, `domain`, `title`, `tables`, `aliases`, `partition_by`, `required_filters`, `table_rules`, `columns` (`#columnList` or `#tableColumnCatalog`)
- `status`, `confidence`, `created`, `validated`, `deprecated`
- `authority`, `space`, `body`, `contentHash`, and `updatedAt`

### Sync-on-Demand CLI Commands

```bash
# Preview active local entries that would be published (offline, zero writes)
sqlkeeper knowledge push --dry-run

# Publish active entries from .sqlkeeper/domains/ to the configured PDS
sqlkeeper knowledge push --yes

# Pull records from allowlisted DIDs into the offline .sqlkeeper/remotes/ cache
sqlkeeper knowledge pull --dry-run
sqlkeeper knowledge pull

# Bidirectional sync (pull then push), or scoped with --pull-only / --push-only / --space
sqlkeeper knowledge sync --yes
sqlkeeper knowledge sync --pull-only --did did:plc:teammatedid
```

### Offline Cache, Public PDS Warnings & Security Guards

- **100% offline reads & guardrails:** `sqlkeeper check`, `KnowledgeStore.search()`, `get_table_rules()`, `get_known_tables()`, and MCP server reads operate exclusively on local markdown files under `.sqlkeeper/` (including cached entries under `.sqlkeeper/remotes/`). Live XRPC calls occur only when you run explicit `push`, `pull`, or `sync` commands.
- **Public PDS warning & confirmation:** Standard ATProto repo records are **always publicly readable** on the network (even on custom PDS hosts or with `visibility: private` / `space` metadata until private ATProto Spaces storage exists). Publishing always displays a prominent warning and requires explicit confirmation (`--yes` / `--allow-public` or `allow_public_push: true` in CLI, and `allow_public=True` in direct Python calls). Dry runs work without confirmation and never create directories.
- **`_staging/` drafts are never published to a public PDS:** Local drafts in `.sqlkeeper/_staging/` (and any entry with `status: staged`) are strictly excluded and refused from public PDS pushes.
- **DID allowlists & untrusted input sanitization:** When `allowed_dids` is set, `pull` refuses non-allowlisted DIDs before contacting the network and verifies each record's AT-URI DID and `authority` field. Remote `domain`, `rkey`, `title`, `type`, `body`, and symlinks are strictly validated so untrusted records cannot traverse paths or inject frontmatter.

### Authorities, Spaces & ATProto Spaces Roadmap

Every backend is scoped by `KnowledgeScope(authority, space, visibility)` and records preserve optional `authority` and `space` metadata in both the lexicon and local cache layout (`.sqlkeeper/remotes/<did>/spaces/<space>/<domain>/...`).

Today, standard ATProto PDS records are public and `_staging/` drafts remain local-only. Structuring configuration, cache partitioning, and the `dev.sqlkeeper.knowledge.entry` lexicon around `authority` and `space` allows **ATProto Spaces** to be layered in later for:

1. **Private personal drafts:** Syncing `_staging/` entries across your own devices in a private personal Space without ever exposing drafts publicly.
2. **Permissioned team/org knowledge bases:** Sharing internal warehouse rules, table guardrails, and domain catalogs inside access-controlled team Spaces without breaking existing config or lexicon schemas.
