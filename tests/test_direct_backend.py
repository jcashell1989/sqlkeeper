"""Tests for ExecutionBackend protocol and DirectBackend (SQLite, DuckDB, SQLAlchemy)."""

from __future__ import annotations

import sqlite3
from unittest.mock import MagicMock, patch

import pytest

from sqlkeeper.backends import (
    BackendAuthError,
    BackendError,
    DirectBackend,
    create_backend,
)
from sqlkeeper.config import Config
from sqlkeeper.schema import discover_tables, get_schema


@pytest.fixture
def sqlite_db(tmp_path):
    db_path = tmp_path / "demo.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            amount REAL,
            order_date TEXT
        );
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            email TEXT NOT NULL,
            region TEXT
        );
        CREATE VIEW recent_orders AS
            SELECT order_id, amount FROM orders WHERE order_date >= '2026-01-01';
        INSERT INTO customers VALUES (1, 'a@example.com', 'us-west'), (2, 'b@example.com', 'eu-west');
        INSERT INTO orders VALUES
            (101, 1, 50.0, '2026-03-01'),
            (102, 1, 75.5, '2026-03-02'),
            (103, 2, 120.0, '2026-03-03'),
            (104, 2, 30.0, '2026-03-04'),
            (105, 1, 99.0, '2026-03-05');
        """
    )
    conn.commit()
    conn.close()
    return f"sqlite:///{db_path}"


class TestDirectBackendSQLite:
    @pytest.mark.asyncio
    async def test_execute_and_bounded_truncation(self, sqlite_db):
        async with DirectBackend(sqlite_db) as backend:
            res = await backend.execute("SELECT order_id, amount FROM orders ORDER BY order_id", max_rows=3)
            assert res.columns == ["order_id", "amount"]
            assert res.row_count == 3
            assert res.truncated is True
            assert res.rows == [[101, 50.0], [102, 75.5], [103, 120.0]]
            assert res.is_structured is True

            full = await backend.execute("SELECT order_id FROM orders ORDER BY order_id", max_rows=10)
            assert full.row_count == 5
            assert full.truncated is False

    @pytest.mark.asyncio
    async def test_list_discover_and_get_schema(self, sqlite_db):
        async with DirectBackend(sqlite_db) as backend:
            tables = await backend.list_tables()
            names = {t.name for t in tables}
            assert {"orders", "customers", "recent_orders"} <= names

            found = await backend.discover_tables(["order"])
            assert any(t.name == "orders" for t in found)

            merged = await discover_tables(backend, "show me customer emails")
            assert any(t.name == "customers" for t in merged)

            schema = await get_schema(backend, "orders")
            assert schema is not None
            assert schema.name == "orders"
            col_names = [c.name for c in schema.columns]
            assert col_names == ["order_id", "customer_id", "amount", "order_date"]

            # Case-insensitive lookup
            ci_schema = await backend.get_table_schema("CUSTOMERS")
            assert ci_schema is not None
            assert ci_schema.name.lower() == "customers"
            assert [c.name for c in ci_schema.columns] == ["customer_id", "email", "region"]

            assert await backend.get_table_schema("does_not_exist") is None

    @pytest.mark.asyncio
    async def test_in_memory_sqlite(self):
        from sqlalchemy import text

        async with DirectBackend("sqlite:///:memory:") as backend:
            with backend._get_engine().begin() as conn:
                conn.execute(text("CREATE TABLE items (id INTEGER, label TEXT)"))
                conn.execute(text("INSERT INTO items VALUES (1, 'alpha'), (2, 'beta')"))
            res = await backend.execute("SELECT * FROM items ORDER BY id", max_rows=10)
            assert res.rows == [[1, "alpha"], [2, "beta"]]
            schema = await backend.get_table_schema("items")
            assert schema is not None
            assert [c.name for c in schema.columns] == ["id", "label"]


class TestDirectBackendDuckDB:
    @pytest.mark.asyncio
    async def test_native_duckdb_driver_path_mocked(self, monkeypatch):
        """Exercises the native DuckDB code path (execute, list_tables, schema, bounded fetch)."""
        import sys
        import types

        class FakeCursor:
            def __init__(self):
                self.description = None
                self._rows = []
                self._last_sql = ""

            def execute(self, sql, params=None):
                self._last_sql = sql
                if "information_schema.tables" in sql:
                    self.description = [("table_catalog",), ("table_schema",), ("table_name",)]
                    self._rows = [("memory", "analytics", "events")]
                elif "information_schema.columns" in sql:
                    self.description = [
                        ("table_catalog",),
                        ("table_schema",),
                        ("table_name",),
                        ("column_name",),
                        ("data_type",),
                        ("is_nullable",),
                    ]
                    self._rows = [
                        ("memory", "analytics", "events", "event_id", "INTEGER", "NO"),
                        ("memory", "analytics", "events", "payload", "VARCHAR", "YES"),
                    ]
                elif "duckdb_tables()" in sql:
                    self.description = [("comment",)]
                    self._rows = [("User events",)]
                else:
                    self.description = [("event_id",), ("payload",)]
                    self._rows = [(1, "click"), (2, "view"), (3, "buy")]

            def fetchmany(self, size):
                return self._rows[:size]

            def fetchall(self):
                return list(self._rows)

            def fetchone(self):
                return self._rows[0] if self._rows else None

            def close(self):
                pass

        class FakeConn:
            def __init__(self):
                self.closed = False

            def cursor(self):
                return FakeCursor()

            def close(self):
                self.closed = True

        fake_conn = FakeConn()
        fake_duckdb = types.ModuleType("duckdb")
        connect_calls = []

        def fake_connect(path, read_only=False):
            connect_calls.append((path, read_only))
            return fake_conn

        fake_duckdb.connect = fake_connect  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "duckdb", fake_duckdb)

        async with DirectBackend("duckdb:///warehouse.duckdb?read_only=true") as backend:
            res = await backend.execute("SELECT event_id, payload FROM analytics.events", max_rows=2)
            assert res.columns == ["event_id", "payload"]
            assert res.row_count == 2
            assert res.truncated is True
            assert res.rows == [[1, "click"], [2, "view"]]
            assert connect_calls == [("warehouse.duckdb", True)]

            tables = await backend.list_tables()
            assert len(tables) == 1
            assert tables[0].qualified_name == "memory.analytics.events"

            schema = await backend.get_table_schema("analytics.events")
            assert schema is not None
            assert schema.comment == "User events"
            assert [c.name for c in schema.columns] == ["event_id", "payload"]

        assert fake_conn.closed is True

    @pytest.mark.asyncio
    async def test_native_duckdb_multi_schema_and_bounded_fetch(self):
        duckdb = pytest.importorskip("duckdb")
        assert duckdb is not None

        async with DirectBackend("duckdb:///:memory:") as backend:
            await backend.execute("CREATE SCHEMA analytics", max_rows=10)
            await backend.execute(
                """
                CREATE TABLE analytics.events (
                    event_id INTEGER,
                    event_date DATE,
                    payload VARCHAR
                )
                """,
                max_rows=10,
            )
            await backend.execute(
                """
                INSERT INTO analytics.events VALUES
                    (1, DATE '2026-03-01', 'click'),
                    (2, DATE '2026-03-02', 'view'),
                    (3, DATE '2026-03-03', 'buy'),
                    (4, DATE '2026-03-04', 'buy')
                """,
                max_rows=10,
            )

            res = await backend.execute(
                "SELECT event_id, payload FROM analytics.events ORDER BY event_id",
                max_rows=2,
            )
            assert res.columns == ["event_id", "payload"]
            assert res.row_count == 2
            assert res.truncated is True
            assert res.rows == [[1, "click"], [2, "view"]]

            tables = await backend.list_tables()
            assert any(t.schema == "analytics" and t.name == "events" for t in tables)

            found = await backend.discover_tables(["events"])
            assert any(t.full_name == "analytics.events" for t in found)

            schema = await backend.get_table_schema("analytics.events")
            assert schema is not None
            assert schema.schema == "analytics"
            assert schema.name == "events"
            assert [c.name for c in schema.columns] == ["event_id", "event_date", "payload"]


class TestDirectBackendSQLAlchemyMocked:
    @pytest.mark.asyncio
    async def test_bounded_fetchmany_never_calls_fetchall(self):
        mock_result = MagicMock()
        mock_result.returns_rows = True
        mock_result.keys.return_value = ["id", "val"]
        mock_result.fetchmany.return_value = [(1, "a"), (2, "b"), (3, "c")]

        mock_conn = MagicMock()
        mock_conn.execute.return_value = mock_result
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.__exit__.return_value = None

        mock_engine = MagicMock()
        mock_engine.connect.return_value = mock_conn

        backend = DirectBackend(
            dsn="postgresql://u:p@localhost/db",
            engine=mock_engine,
        )
        res = await backend.execute("SELECT id, val FROM sales.orders", max_rows=2)
        mock_result.fetchmany.assert_called_once_with(3)
        mock_result.fetchall.assert_not_called()
        assert res.row_count == 2
        assert res.truncated is True
        assert res.rows == [[1, "a"], [2, "b"]]

    @pytest.mark.asyncio
    async def test_multi_schema_catalog_and_ttl_cache(self):
        mock_engine = MagicMock()
        mock_insp = MagicMock()
        mock_insp.get_schema_names.return_value = ["information_schema", "sales", "finance"]
        mock_insp.get_table_names.side_effect = lambda schema=None: {
            "sales": ["orders", "customers"],
            "finance": ["invoices"],
        }.get(schema, [])
        mock_insp.get_view_names.return_value = []
        mock_insp.get_columns.return_value = [
            {"name": "order_id", "type": "BIGINT", "comment": "PK", "nullable": False},
            {"name": "total", "type": "DOUBLE", "comment": "Amount", "nullable": True},
        ]
        mock_insp.get_table_comment.return_value = {"text": "Core orders table"}

        with patch("sqlkeeper.backends.direct.inspect", return_value=mock_insp) as insp_mock:
            backend = DirectBackend(
                dsn="trino://user@trino.example.com:8080/iceberg",
                engine=mock_engine,
                cache_ttl_seconds=60.0,
            )
            # First discovery triggers inspect once
            r1 = await backend.discover_tables(["orders"])
            assert len(r1) == 1
            assert r1[0].qualified_name == "iceberg.sales.orders"

            # Second discovery with different keyword hits TTL cache (no extra inspect)
            r2 = await backend.discover_tables(["invoices"])
            assert len(r2) == 1
            assert r2[0].qualified_name == "iceberg.finance.invoices"
            assert insp_mock.call_count == 1

            # 3-part catalog.schema.table schema lookup
            schema = await backend.get_table_schema("iceberg.sales.orders")
            assert schema is not None
            assert schema.qualified_name == "iceberg.sales.orders"
            assert schema.comment == "Core orders table"
            assert [c.name for c in schema.columns] == ["order_id", "total"]

            # Second schema lookup hits cache
            schema2 = await backend.get_table_schema("ICEBERG.SALES.ORDERS")
            assert schema2 is schema
            assert mock_insp.get_columns.call_count == 1

            # Invalidating cache forces fresh inspection
            backend.invalidate_cache()
            await backend.list_tables()
            assert insp_mock.call_count == 3

    @pytest.mark.asyncio
    async def test_auth_error_detection(self):
        mock_conn = MagicMock()
        mock_conn.execute.side_effect = RuntimeError("401 Unauthorized")
        mock_conn.__enter__.return_value = mock_conn
        mock_conn.__exit__.return_value = None

        mock_engine = MagicMock()
        mock_engine.connect.return_value = mock_conn

        backend = DirectBackend(dsn="trino://user@host/iceberg", engine=mock_engine)
        with pytest.raises(BackendAuthError, match="401"):
            await backend.execute("SELECT 1", max_rows=10)

    def test_missing_dsn_raises_backend_error(self):
        with pytest.raises(BackendError, match="No database DSN"):
            DirectBackend("")

    def test_create_backend_factory(self):
        assert create_backend(Config()) is None
        b = create_backend(Config(dsn="sqlite:///:memory:"))
        assert isinstance(b, DirectBackend)

    @pytest.mark.asyncio
    async def test_filters_timescaledb_and_pg_temp_system_schemas(self):
        mock_engine = MagicMock()
        mock_insp = MagicMock()
        mock_insp.get_schema_names.return_value = [
            "information_schema",
            "pg_catalog",
            "pg_toast",
            "pg_temp_3",
            "pg_toast_temp_3",
            "_timescaledb_cache",
            "_timescaledb_catalog",
            "_timescaledb_config",
            "_timescaledb_internal",
            "timescaledb_information",
            "timescaledb_experimental",
            "raw_beszel",
            "staging",
        ]
        mock_insp.get_table_names.side_effect = lambda schema=None: {
            "_timescaledb_internal": ["_hyper_2_1_chunk"],
            "_timescaledb_catalog": ["chunk_column_stats"],
            "timescaledb_information": ["hypertables"],
            "raw_beszel": ["system_stats"],
        }.get(schema, [])
        mock_insp.get_view_names.side_effect = lambda schema=None: {
            "staging": ["stg_beszel_systems"],
        }.get(schema, [])
        mock_insp.get_columns.return_value = [
            {"name": "hypertable_name", "type": "TEXT", "comment": "", "nullable": False}
        ]
        mock_insp.get_table_comment.return_value = {"text": ""}

        with patch("sqlkeeper.backends.direct.inspect", return_value=mock_insp):
            backend = DirectBackend(
                dsn="postgresql+psycopg://u:p@localhost/data",
                engine=mock_engine,
            )
            tables = await backend.list_tables()
            assert [t.full_name for t in tables] == [
                "raw_beszel.system_stats",
                "staging.stg_beszel_systems",
            ]

            discovered = await backend.discover_tables(["stats"])
            assert [t.full_name for t in discovered] == ["raw_beszel.system_stats"]

            # Explicit schema inspection of an extension metadata view still works
            explicit = await backend.get_table_schema("timescaledb_information.hypertables")
            assert explicit is not None
            assert explicit.full_name == "timescaledb_information.hypertables"
