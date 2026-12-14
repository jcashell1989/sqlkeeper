# Testing & Live Engine Integration Suite

## Unit & Native DuckDB Tests

Install optional drivers and run the test suite with `-rs` to see per-engine coverage and any skip reasons:

```bash
uv sync --extra duckdb
uv run pytest -rs
```

At the end of every pytest run, `tests/conftest.py` prints a **SQLKeeper Real Engine Coverage Summary** showing whether `sqlite`, `duckdb`, `postgres`, and `trino` were exercised or skipped. Spindle CI installs `--extra duckdb` so native DuckDB tests always run in CI alongside SQLite, while explicitly displaying PostgreSQL and Trino status when service containers are not configured.

## Local PostgreSQL & Trino Integration Tests

Reproducible Docker fixtures live under `tests/integration/`:

- `tests/integration/docker-compose.yml` — PostgreSQL 16 + Trino with two in-memory catalogs (`warehouse`, `staging`) and `tpch`.
- `tests/integration/fixtures/postgres-init.sql` — seeded schemas (`sales`, `finance`), tables, views, and comments.
- `tests/integration/fixtures/trino/catalog/` — Trino catalog definitions for cross-catalog 3-part name testing.

### Start the containers

With Docker Compose:

```bash
docker compose -f tests/integration/docker-compose.yml up -d --wait
```

Or with plain `docker run`:

```bash
docker run -d --name sqlkeeper-pg \
  -e POSTGRES_USER=sqlkeeper -e POSTGRES_PASSWORD=sqlkeeper -e POSTGRES_DB=sqlkeeper_test \
  -p 127.0.0.1:54329:5432 \
  -v "$(pwd)/tests/integration/fixtures/postgres-init.sql:/docker-entrypoint-initdb.d/01-init.sql:ro" \
  postgres:16-alpine

docker run -d --name sqlkeeper-trino \
  -p 127.0.0.1:18080:8080 \
  -v "$(pwd)/tests/integration/fixtures/trino/catalog:/etc/trino/catalog:ro" \
  trinodb/trino:451
```

### Run the integration tests

Install the optional database drivers and point pytest at the running instances:

```bash
uv sync --extra duckdb --extra postgres --extra trino

SQLKEEPER_TEST_POSTGRES_DSN="postgresql+psycopg://sqlkeeper:sqlkeeper@127.0.0.1:54329/sqlkeeper_test" \
SQLKEEPER_TEST_TRINO_DSN="trino://sqlkeeper@127.0.0.1:18080/warehouse" \
uv run pytest -m integration -rs
```

### Clean up

```bash
docker compose -f tests/integration/docker-compose.yml down -v
# Or if started with `docker run`:
docker rm -f sqlkeeper-pg sqlkeeper-trino
```
