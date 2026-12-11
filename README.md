# query-agent

An MCP server that lets an AI client explore and query a Trino warehouse.

- Runs only `SELECT` statements. A validator built on [sqlglot](https://github.com/tobymao/sqlglot) rejects everything else and adds a `LIMIT` when one is missing.
- Discovers tables and reads schemas from `INFORMATION_SCHEMA`.
- Keeps a knowledge store of markdown files (gotchas, join patterns, term mappings). The agent proposes entries and you approve them.
- Includes an OpenMetadata client library. The MCP tools do not use it yet.

## Install

Requires Python 3.10 or newer.

```bash
git clone <repo-url> query-agent
cd query-agent
uv sync --extra server        # or: pip install -e ".[server]"
```

## Configuration

Settings come from environment variables. An optional `query_agent.yaml` in the repo root (or `--config PATH`) can set the same values using the field names in the table below. Environment variables win.

| Variable | Default | Description |
|----------|---------|-------------|
| `TRINO_HOST` | none (required) | Trino host name. |
| `TRINO_PORT` | `443` with a username and password, otherwise `8080` | Trino port. |
| `TRINO_USERNAME` | none | Username for password authentication. |
| `TRINO_PASSWORD` | none | Password. Use with `TRINO_USERNAME`. Requires `https`. |
| `TRINO_USER` | `query-agent` | User name sent to Trino when no password is set. |
| `TRINO_HTTP_SCHEME` | `https` with a password, otherwise `http` | `http` or `https`. Must be `https` when a password is set. |
| `QUERY_AGENT_CATALOG` | `iceberg` | Trino catalog to query. |
| `QUERY_AGENT_KNOWLEDGE_DIR` | `<repo root>/.query_knowledge` | Where knowledge files live. |
| `QUERY_AGENT_DEFAULT_LIMIT` | `100` | `LIMIT` added to queries that have none. |
| `QUERY_AGENT_MAX_LIMIT` | `10000` | Largest `LIMIT` allowed. |
| `OPENMETADATA_ENDPOINT` | none | Base URL of OpenMetadata. Unset means OpenMetadata is off. |
| `OPENMETADATA_TOKEN` | none | Bearer token for OpenMetadata. |
| `QUERY_AGENT_OM_TIMEOUT` | `10` | OpenMetadata request timeout in seconds. |

Do not put passwords in a config file. On macOS, store the password in the Keychain:

```bash
security add-generic-password -s "query-agent-trino" -a "you@example.com" -w
```

To type the password at startup instead, run `query-agent --prompt-password ...` with `TRINO_USERNAME` set.

## Use with Claude Code or another MCP client

Add the server to your client's MCP config (for Claude Code, `~/.claude.json`):

```json
{
  "mcpServers": {
    "query-agent": {
      "command": "/bin/sh",
      "args": [
        "-c",
        "TRINO_PASSWORD=$(security find-generic-password -s query-agent-trino -w) /path/to/query-agent/.venv/bin/query-agent serve"
      ],
      "env": {
        "TRINO_HOST": "trino.example.com",
        "TRINO_USERNAME": "you@example.com"
      }
    }
  }
}
```

If your server needs no password, drop `TRINO_USERNAME` and the `TRINO_PASSWORD=...` part, and set `TRINO_PORT` if it is not `8080`. Restart the client after changing the config.

## Tools

| Tool | What it does |
|------|--------------|
| `discover_tables` | Finds tables for a plain-language question. Checks the knowledge store first, then `INFORMATION_SCHEMA`. |
| `get_table_schema` | Returns columns, types, and comments for a table, plus related knowledge. |
| `run_query` | Runs a validated `SELECT` and returns a markdown table with the assumptions it made. |
| `get_knowledge` | Searches the knowledge store by topic, table, or term. |
| `propose_learning` | Stages a new knowledge entry for approval. |
| `approve_learning` | Moves staged entries into the active store. |
| `update_learning` | Replaces the body of an active entry. |
| `deprecate_learning` | Marks an entry deprecated so it stops appearing in searches. |
| `validate_knowledge` | Checks entries against the live schema to find stale table references. |

## Knowledge store

Knowledge lives in `QUERY_AGENT_KNOWLEDGE_DIR`:

```
.query_knowledge/
├── _staging/      proposed entries, waiting for approval
├── _validation/   validation reports
└── domains/       approved entries, one folder per domain
```

Each entry is a markdown file with YAML frontmatter:

```markdown
---
type: gotcha
domain: sales
tables:
- sales.orders
status: active
confidence: medium
created: '2026-01-15'
validated: '2026-01-15'
---
# Orders are partitioned by dt

Always filter `sales.orders` on `dt`. Unfiltered scans are slow.
```

`type` is one of `term_mapping`, `join_pattern`, `query_template`, `gotcha`, `column_semantic`. `status` is `active`, or `deprecated` after `deprecate_learning`.

## Command line

```bash
query-agent serve                       # start the MCP server
query-agent schema sales.orders         # show a table schema
query-agent query "SELECT 1"            # run a query
query-agent discover "orders by region" # find tables
query-agent knowledge list [--staged]
query-agent knowledge approve <file>    # or --all
query-agent knowledge reject <file>
query-agent knowledge validate
query-agent knowledge seed              # build entries from schema/*.sql and sqlmesh/models in the repo root
```

## OpenMetadata (optional)

`query_agent/openmetadata` holds a client for OpenMetadata. The MCP tools do not call it yet. Set `OPENMETADATA_ENDPOINT` (and `OPENMETADATA_TOKEN` if needed) to use it. When the endpoint is unset, `load_om_config()` returns `None`.

## Development

```bash
uv sync --all-extras
uv run pytest -q
uvx ruff check .
```

Tests under `tests/integration/` mock the HTTP layer and need no live server.

## License

MIT. See `LICENSE`.
