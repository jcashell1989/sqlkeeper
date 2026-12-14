"""Real-engine integration tests for DuckDB, PostgreSQL, and Trino."""

from __future__ import annotations

import os
import uuid

import pytest
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from sqlkeeper.backends import BackendError, BackendTimeoutError, DirectBackend
from sqlkeeper.config import Config
from sqlkeeper.executor import execute_query

POSTGRES_DSN = os.environ.get("SQLKEEPER_TEST_POSTGRES_DSN", "").strip()
TRINO_DSN = os.environ.get("SQLKEEPER_TEST_TRINO_DSN", "").strip()


@pytest.mark.integration
class TestDuckDBIntegration:
    @pytest.mark.asyncio
    async def test_duckdb_discovery_schema_outer_limit_and_bounded_results(self, tmp_path):
        duckdb = pytest.importorskip("duckdb")

        db_file = tmp_path / "integration.duckdb"
        setup = duckdb.connect(str(db_file))
        setup.execute("CREATE SCHEMA sales")
        setup.execute("CREATE SCHEMA finance")
        setup.execute(
            """
            CREATE TABLE sales.orders (
                order_id INTEGER,
                customer_id INTEGER,
                amount DOUBLE,
                order_date DATE
            )
            """
        )
        setup.execute("COMMENT ON TABLE sales.orders IS 'DuckDB integration orders table'")
        setup.execute(
            """
            INSERT INTO sales.orders VALUES
                (1, 10, 50.0, DATE '2026-03-01'),
                (2, 10, 75.5, DATE '2026-03-02'),
                (3, 11, 120.0, DATE '2026-03-03'),
                (4, 12, 30.0, DATE '2026-03-04'),
                (5, 12, 99.0, DATE '2026-03-05')
            """
        )
        setup.execute("CREATE TABLE finance.invoices (invoice_id INTEGER, total DOUBLE)")
        setup.close()

        dsn = f"duckdb:///{db_file}"
        cfg = Config(dsn=dsn, dialect="duckdb", default_limit=2, max_limit=3)
        async with DirectBackend(dsn=dsn, read_only=True) as backend:
            # 1. Multi-schema discovery
            tables = await backend.list_tables()
            pairs = {(t.schema, t.name) for t in tables}
            assert {("sales", "orders"), ("finance", "invoices")} <= pairs

            found = await backend.discover_tables(["orders"])
            assert any(t.full_name == "sales.orders" for t in found)

            # 2. Schema lookup including table comment
            schema = await backend.get_table_schema("sales.orders")
            assert schema is not None
            assert schema.comment == "DuckDB integration orders table"
            assert [c.name for c in schema.columns] == [
                "order_id",
                "customer_id",
                "amount",
                "order_date",
            ]

            # 3. Default outer LIMIT injection + bounded results
            res_default = await execute_query(
                backend,
                "SELECT order_id, amount FROM sales.orders ORDER BY order_id",
                cfg,
            )
            assert res_default.error is None
            assert res_default.row_count == 2
            assert res_default.truncated is True
            assert res_default.rows == [[1, 50.0], [2, 75.5]]

            # 4. Excessive outer LIMIT clamped to max_limit=3
            res_clamped = await execute_query(
                backend,
                "SELECT order_id, amount FROM sales.orders ORDER BY order_id LIMIT 50000",
                cfg,
            )
            assert res_clamped.error is None
            assert "LIMIT 3" in res_clamped.sql_executed.upper()
            assert res_clamped.row_count == 3
            assert res_clamped.rows == [[1, 50.0], [2, 75.5], [3, 120.0]]

            # 5. Read-only protection rejects writes directly on the file-backed DB
            with pytest.raises(BackendError):
                await backend.execute("DELETE FROM sales.orders WHERE order_id = 1", max_rows=10)


@pytest.mark.integration
@pytest.mark.skipif(
    not POSTGRES_DSN,
    reason="Set SQLKEEPER_TEST_POSTGRES_DSN to run real PostgreSQL integration tests",
)
class TestPostgresIntegration:
    @pytest.mark.asyncio
    async def test_postgres_discovery_schema_outer_limit_readonly_and_timeout(self):
        pytest.importorskip("psycopg")

        cfg = Config(
            dsn=POSTGRES_DSN,
            dialect="postgres",
            default_limit=2,
            max_limit=3,
            query_timeout_seconds=10.0,
        )
        async with DirectBackend(
            dsn=POSTGRES_DSN,
            read_only=True,
            query_timeout_seconds=10.0,
        ) as backend:
            # 1. Discovery finds fixture schemas/tables and excludes system schemas
            tables = await backend.list_tables()
            full_names = {t.full_name for t in tables}
            assert {"sales.orders", "sales.customers", "sales.recent_orders", "finance.invoices"} <= full_names
            assert not any(t.schema in ("pg_catalog", "information_schema") for t in tables)

            found = await backend.discover_tables(["invoices"])
            assert any(t.full_name == "finance.invoices" for t in found)

            # 2. Schema lookup returns columns, types, and Postgres comments
            schema = await backend.get_table_schema("sales.orders")
            assert schema is not None
            assert schema.comment == "Completed customer orders"
            col_map = {c.name: c for c in schema.columns}
            assert {"order_id", "customer_id", "amount", "order_date"} <= set(col_map)
            assert "order placement" in col_map["order_date"].comment.lower()

            # 3. Default LIMIT injection & bounded results
            res_default = await execute_query(
                backend,
                "SELECT order_id, customer_id FROM sales.orders ORDER BY order_id",
                cfg,
            )
            assert res_default.error is None
            assert res_default.row_count == 2
            assert res_default.truncated is True
            assert res_default.rows == [[101, 1], [102, 1]]

            # 4. Postgres LIMIT ALL clamped to max_limit=3
            res_all = await execute_query(
                backend,
                "SELECT order_id FROM sales.orders ORDER BY order_id LIMIT ALL",
                cfg,
            )
            assert res_all.error is None
            assert "LIMIT 3" in res_all.sql_executed.upper()
            assert res_all.row_count == 3
            assert res_all.rows == [[101], [102], [103]]

            # 5. Read-only session rejects writes even if attempted directly on the engine
            engine = backend._get_engine()
            with pytest.raises((DBAPIError, BackendError)), engine.begin() as conn:
                conn.execute(
                    text("INSERT INTO sales.customers VALUES (999, 'bad@example.com', 'us')")
                )

        # 6. Query timeout cancels slow pg_sleep server-side and next query succeeds
        async with DirectBackend(
            dsn=POSTGRES_DSN,
            read_only=True,
            query_timeout_seconds=0.2,
        ) as fast_timeout_backend:
            with pytest.raises(BackendTimeoutError, match="PostgreSQL"):
                await fast_timeout_backend.execute("SELECT pg_sleep(5)", max_rows=5)

            after = await fast_timeout_backend.execute("SELECT 1 AS ok", max_rows=5)
            assert after.rows == [[1]]

    @pytest.mark.asyncio
    async def test_postgres_recovers_from_stale_pooled_connection(self):
        pytest.importorskip("psycopg")

        async with DirectBackend(
            dsn=POSTGRES_DSN,
            read_only=True,
            query_timeout_seconds=10.0,
        ) as backend:
            # Warm the connection pool and capture the pooled backend PID
            pid_res = await backend.execute("SELECT pg_backend_pid()", max_rows=1)
            victim_pid = int(pid_res.rows[0][0])

            # Terminate that backend from a separate out-of-band connection
            async with DirectBackend(dsn=POSTGRES_DSN, read_only=False) as killer:
                await killer.execute(f"SELECT pg_terminate_backend({victim_pid})", max_rows=1)

            # pool_pre_ping=True must detect the dead socket and transparently reconnect
            recovered = await backend.execute(
                "SELECT count(*) FROM sales.orders", max_rows=5
            )
            assert recovered.rows == [[5]]


@pytest.mark.integration
@pytest.mark.skipif(
    not TRINO_DSN,
    reason="Set SQLKEEPER_TEST_TRINO_DSN to run real Trino integration tests",
)
class TestTrinoIntegration:
    @pytest.mark.asyncio
    async def test_trino_discovery_three_part_catalogs_outer_limit_and_bounded_results(self):
        pytest.importorskip("trino")

        run_id = uuid.uuid4().hex[:8]
        sales_schema = f"sqlkeeper_it_sales_{run_id}"
        analytics_schema = f"sqlkeeper_it_analytics_{run_id}"
        orders_fqn = f"warehouse.{sales_schema}.orders"
        events_fqn = f"staging.{analytics_schema}.events"

        cfg = Config(
            dsn=TRINO_DSN,
            dialect="trino",
            catalog="warehouse",
            default_limit=2,
            max_limit=3,
            query_timeout_seconds=30.0,
        )
        created_schemas: list[str] = []
        created_tables: list[str] = []
        primary_exc: BaseException | None = None
        try:
            # Seed isolated per-run schemas/tables, tracking only objects we actually created
            async with DirectBackend(dsn=TRINO_DSN, query_timeout_seconds=30.0) as setup_backend:
                await setup_backend.execute(f"CREATE SCHEMA warehouse.{sales_schema}", max_rows=10)
                created_schemas.append(f"warehouse.{sales_schema}")
                await setup_backend.execute(
                    f"CREATE SCHEMA staging.{analytics_schema}", max_rows=10
                )
                created_schemas.append(f"staging.{analytics_schema}")

                await setup_backend.execute(
                    f"CREATE TABLE {orders_fqn} (order_id BIGINT, customer_id BIGINT, amount DOUBLE)",
                    max_rows=10,
                )
                created_tables.append(orders_fqn)
                await setup_backend.execute(
                    f"INSERT INTO {orders_fqn} VALUES "
                    "(1, 10, 50.0), (2, 10, 75.5), (3, 11, 120.0), (4, 12, 30.0), (5, 12, 99.0)",
                    max_rows=10,
                )

                await setup_backend.execute(
                    f"CREATE TABLE {events_fqn} (event_id BIGINT, order_id BIGINT, event_type VARCHAR)",
                    max_rows=10,
                )
                created_tables.append(events_fqn)
                await setup_backend.execute(
                    f"INSERT INTO {events_fqn} VALUES "
                    "(100, 1, 'placed'), (101, 2, 'paid'), (102, 3, 'shipped')",
                    max_rows=10,
                )

            async with DirectBackend(
                dsn=TRINO_DSN,
                catalog="warehouse",
                query_timeout_seconds=30.0,
            ) as backend:
                # 1. Table discovery in default catalog (`warehouse`)
                tables = await backend.list_tables()
                assert any(t.schema == sales_schema and t.name == "orders" for t in tables)

                found = await backend.discover_tables([sales_schema])
                assert any(t.qualified_name == orders_fqn for t in found)

                # 2. 3-part schema lookups across multiple Trino catalogs
                orders_schema = await backend.get_table_schema(orders_fqn)
                assert orders_schema is not None
                assert orders_schema.qualified_name == orders_fqn
                assert [c.name for c in orders_schema.columns] == [
                    "order_id",
                    "customer_id",
                    "amount",
                ]

                staging_schema = await backend.get_table_schema(events_fqn)
                assert staging_schema is not None
                assert staging_schema.qualified_name == events_fqn
                assert [c.name for c in staging_schema.columns] == [
                    "event_id",
                    "order_id",
                    "event_type",
                ]

                tpch_schema = await backend.get_table_schema("tpch.tiny.nation")
                assert tpch_schema is not None
                assert tpch_schema.qualified_name == "tpch.tiny.nation"
                assert "nationkey" in [c.name for c in tpch_schema.columns]

                # 3. Cross-catalog 3-part SQL query + default LIMIT injection & bounded results
                res_join = await execute_query(
                    backend,
                    (
                        "SELECT o.order_id, e.event_type "
                        f"FROM {orders_fqn} o "
                        f"JOIN {events_fqn} e ON o.order_id = e.order_id "
                        "ORDER BY o.order_id"
                    ),
                    cfg,
                )
                assert res_join.error is None
                assert res_join.row_count == 2
                assert res_join.truncated is True
                assert res_join.rows == [[1, "placed"], [2, "paid"]]

                # 4. Excessive outer LIMIT clamped to max_limit=3
                res_clamped = await execute_query(
                    backend,
                    f"SELECT order_id, amount FROM {orders_fqn} ORDER BY order_id LIMIT 99999",
                    cfg,
                )
                assert res_clamped.error is None
                assert "LIMIT 3" in res_clamped.sql_executed.upper()
                assert res_clamped.row_count == 3
                assert res_clamped.rows == [[1, 50.0], [2, 75.5], [3, 120.0]]
        except BaseException as exc:
            primary_exc = exc
            raise
        finally:
            cleanup_errors: list[str] = []
            if created_tables or created_schemas:
                async with DirectBackend(dsn=TRINO_DSN, query_timeout_seconds=30.0) as cleanup:
                    for tbl in reversed(created_tables):
                        try:
                            await cleanup.execute(f"DROP TABLE IF EXISTS {tbl}", max_rows=10)
                        except Exception as exc:
                            cleanup_errors.append(f"DROP TABLE {tbl}: {exc}")
                    for sch in reversed(created_schemas):
                        try:
                            await cleanup.execute(f"DROP SCHEMA IF EXISTS {sch}", max_rows=10)
                        except Exception as exc:
                            cleanup_errors.append(f"DROP SCHEMA {sch}: {exc}")
            if cleanup_errors:
                cleanup_msg = "Trino integration test cleanup failed: " + "; ".join(
                    cleanup_errors
                )
                if primary_exc is not None:
                    if hasattr(primary_exc, "add_note"):
                        primary_exc.add_note(cleanup_msg)
                else:
                    raise AssertionError(cleanup_msg)
