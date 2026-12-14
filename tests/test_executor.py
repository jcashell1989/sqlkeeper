"""Tests for query executor (offline check_query and async execute_query)."""

from __future__ import annotations

import sqlite3
from unittest.mock import AsyncMock

import pytest

from sqlkeeper.assumptions import TableRule
from sqlkeeper.backends import BackendExecutionResult, DirectBackend
from sqlkeeper.config import Config
from sqlkeeper.executor import check_query, execute_query


@pytest.fixture
def sqlite_dsn(tmp_path):
    db_path = tmp_path / "exec.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            customer_id INTEGER,
            amount REAL,
            order_date TEXT
        );
        CREATE TABLE customers (
            customer_id INTEGER PRIMARY KEY,
            name TEXT
        );
        INSERT INTO customers VALUES (1, 'Alice'), (2, 'Bob');
        INSERT INTO orders VALUES
            (1, 1, 100.0, '2026-03-01'),
            (2, 1, 200.0, '2026-03-02'),
            (3, 2, 50.0, '2026-03-03'),
            (4, 2, 75.0, '2026-03-04');
        """
    )
    conn.commit()
    conn.close()
    return f"sqlite:///{db_path}"


class TestCheckQueryOffline:
    def test_valid_query_injects_limit_and_flags_partition_warning(self):
        cfg = Config(dialect="postgres", default_limit=50, max_limit=500)
        rules = [TableRule(table="sales.orders", partition_by=["order_date"])]
        res = check_query(
            "SELECT * FROM sales.orders",
            cfg,
            knowledge_tables=["sales.orders"],
            table_rules=rules,
        )
        assert res.error is None
        assert "LIMIT 50" in res.sql_executed.upper()
        assert res.assumptions is not None
        assert any("order_date" in w for w in res.assumptions.warnings)
        # Known table -> no term_mapping learning suggested
        assert not any(s["type"] == "term_mapping" for s in res.suggested_learnings)

    def test_clamps_excessive_limit(self):
        cfg = Config(dialect="postgres", default_limit=50, max_limit=200)
        res = check_query("SELECT * FROM sales.orders LIMIT 99999", cfg)
        assert res.error is None
        assert "LIMIT 200" in res.sql_executed.upper()

    def test_blocks_mutating_sql(self):
        cfg = Config(dialect="postgres")
        res = check_query("DELETE FROM sales.orders", cfg)
        assert res.error is not None
        assert "Validation failed" in res.error

    def test_cte_not_suggested_as_unknown_table_learning(self):
        cfg = Config(dialect="postgres")
        sql = """
        WITH top_orders AS (SELECT * FROM sales.orders)
        SELECT * FROM top_orders
        """
        res = check_query(sql, cfg, knowledge_tables=["sales.orders"])
        assert res.error is None
        assert res.suggested_learnings == []

    def test_system_catalog_queries_suppress_unknowns_and_learning_suggestions(self):
        cfg = Config(dialect="postgres")
        catalog_queries = [
            "SELECT table_name FROM information_schema.tables",
            "SELECT hypertable_name FROM timescaledb_information.hypertables",
            "SELECT * FROM _timescaledb_catalog.hypertable",
            "SELECT relname FROM pg_stat_user_tables",
            "SELECT viewname FROM pg_views",
            "SELECT tablename FROM pg_tables",
            "SELECT name FROM sqlite_master",
            "SELECT name FROM sqlite_schema",
            "SELECT name FROM main.sqlite_master",
            (
                "SELECT c.relname FROM pg_class c "
                "JOIN pg_namespace n ON c.relnamespace = n.oid"
            ),
        ]
        for sql in catalog_queries:
            res = check_query(sql, cfg, knowledge_tables=["sales.orders"])
            assert res.error is None
            assert res.assumptions is not None
            assert res.assumptions.unknowns == [], f"Unknowns leaked for {sql}"
            assert res.suggested_learnings == [], (
                f"Spurious learning suggestion for {sql}: {res.suggested_learnings}"
            )

    def test_user_tables_and_user_joins_still_suggest_learnings(self):
        cfg = Config(dialect="postgres")
        for sql, table_name in [
            ("SELECT * FROM analytics.pg_metrics", "analytics.pg_metrics"),
            ("SELECT * FROM pg_metrics", "pg_metrics"),
            ("SELECT * FROM analytics.duckdb_tables", "analytics.duckdb_tables"),
            ("SELECT * FROM metadata", "metadata"),
        ]:
            res = check_query(sql, cfg, knowledge_tables=["sales.orders"])
            assert res.error is None
            assert any(
                s["type"] == "term_mapping" and table_name in s["suggestion"]
                for s in res.suggested_learnings
            ), f"Missing learning suggestion for {sql}"

        join_res = check_query(
            "SELECT o.id, c.name FROM sales.orders o JOIN sales.customers c ON o.customer_id = c.id",
            cfg,
            knowledge_tables=["sales.orders", "sales.customers"],
        )
        assert any(s["type"] == "join_pattern" for s in join_res.suggested_learnings)


class TestExecuteQuery:
    @pytest.mark.asyncio
    async def test_executes_against_sqlite_with_limit_clamping(self, sqlite_dsn):
        cfg = Config(dsn=sqlite_dsn, default_limit=2, max_limit=3)
        rules = [TableRule(table="orders", partition_by=["order_date"])]

        async with DirectBackend(sqlite_dsn) as backend:
            res = await execute_query(
                backend,
                "SELECT o.order_id, c.name, o.amount FROM orders o JOIN customers c ON o.customer_id = c.customer_id ORDER BY o.order_id LIMIT 50000",
                cfg,
                knowledge_tables=["orders"],
                table_rules=rules,
            )

        assert res.error is None
        assert res.columns == ["order_id", "name", "amount"]
        assert res.row_count == 3  # clamped to max_limit=3
        assert "LIMIT 3" in res.sql_executed.upper()
        assert res.assumptions is not None
        assert any("order_date" in w for w in res.assumptions.warnings)
        # customers is unknown -> suggested term_mapping; join -> suggested join_pattern
        types = {s["type"] for s in res.suggested_learnings}
        assert {"term_mapping", "join_pattern"} <= types

    @pytest.mark.asyncio
    async def test_blocked_query_never_calls_backend(self):
        cfg = Config(dialect="sqlite")
        mock_backend = AsyncMock()
        res = await execute_query(mock_backend, "DROP TABLE orders", cfg)
        assert res.error is not None
        mock_backend.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_handles_unstructured_raw_text_backend_result(self):
        cfg = Config(dialect="sqlite")
        mock_backend = AsyncMock()
        mock_backend.execute.return_value = BackendExecutionResult(
            raw_text="Upstream summary: 42 rows",
            execution_time_ms=12,
        )
        res = await execute_query(mock_backend, "SELECT 1", cfg)
        assert res.error is None
        assert res.raw_text == "Upstream summary: 42 rows"
        assert res.execution_time_ms == 12

    @pytest.mark.asyncio
    async def test_limit_all_uses_max_limit_for_backend_fetch(self):
        cfg = Config(dialect="postgres", default_limit=100, max_limit=500)
        mock_backend = AsyncMock()
        mock_backend.execute.return_value = BackendExecutionResult(
            columns=["id"],
            rows=[[i] for i in range(115)],
            row_count=115,
            truncated=False,
            execution_time_ms=5,
        )

        res = await execute_query(
            mock_backend,
            "SELECT id FROM staging.monitors LIMIT ALL",
            cfg,
        )
        assert res.error is None
        assert "LIMIT 500" in res.sql_executed.upper()
        mock_backend.execute.assert_awaited_once_with(res.sql_executed, max_rows=500)
        assert res.row_count == 115
        assert res.truncated is False

    @pytest.mark.asyncio
    async def test_postgres_error_formatting(self):
        from sqlkeeper.backends import BackendError

        cfg = Config(dialect="postgres")
        mock_backend = AsyncMock()

        mock_backend.execute.side_effect = BackendError(
            'Query execution failed: (psycopg.errors.UndefinedColumn) column "bogus" does not exist'
        )
        res_col = await execute_query(mock_backend, "SELECT bogus FROM staging.monitors", cfg)
        assert res_col.error is not None
        assert res_col.error.startswith("Column not found.")

        mock_backend.execute.side_effect = BackendError(
            'Query execution failed: column "bogus" of relation "monitors" does not exist'
        )
        res_col_rel = await execute_query(mock_backend, "SELECT bogus FROM staging.monitors", cfg)
        assert res_col_rel.error is not None
        assert res_col_rel.error.startswith("Column not found.")

        mock_backend.execute.side_effect = BackendError(
            'Query execution failed: relation "staging.missing" does not exist'
        )
        res_tbl = await execute_query(mock_backend, "SELECT * FROM staging.missing", cfg)
        assert res_tbl.error is not None
        assert res_tbl.error.startswith("Table not found.")

    @pytest.mark.asyncio
    async def test_blocking_filter_enforcement_stops_before_direct_and_mcp_backends(self, tmp_path):
        import sqlite3
        from unittest.mock import patch

        from sqlkeeper.backends.mcp_proxy import McpProxyBackend
        from sqlkeeper.config import BackendConfig

        db_path = tmp_path / "enforced.db"
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE orders (order_id INTEGER, tenant_id INTEGER, order_date TEXT)")
        conn.execute("INSERT INTO orders VALUES (1, 7, '2026-03-01')")
        conn.commit()
        conn.close()

        rules = [
            TableRule(
                table="orders",
                partition_by=["order_date"],
                required_filters=["tenant_id"],
            )
        ]

        # 1. Default warn mode executes query and returns warnings
        warn_cfg = Config(dialect="sqlite", dsn=f"sqlite:///{db_path}")
        async with DirectBackend(dsn=warn_cfg.effective_dsn) as direct_backend:
            res_warn = await execute_query(
                direct_backend,
                "SELECT * FROM orders",
                warn_cfg,
                knowledge_tables=["orders"],
                table_rules=rules,
            )
            assert res_warn.error is None
            assert res_warn.row_count == 1
            assert len(res_warn.assumptions.warnings) == 2

            # 2. Block mode prevents DirectBackend.execute from ever being called
            block_cfg = Config(
                dialect="sqlite",
                dsn=f"sqlite:///{db_path}",
                filter_enforcement="block",
            )
            with patch.object(direct_backend, "execute", wraps=direct_backend.execute) as spy_direct:
                res_blocked = await execute_query(
                    direct_backend,
                    "SELECT * FROM orders",
                    block_cfg,
                    knowledge_tables=["orders"],
                    table_rules=rules,
                )
                assert res_blocked.error is not None
                assert "orders" in res_blocked.error
                assert "order_date" in res_blocked.error
                assert "tenant_id" in res_blocked.error
                spy_direct.assert_not_called()

                # Filtered query passes and reaches DirectBackend
                res_ok = await execute_query(
                    direct_backend,
                    "SELECT * FROM orders WHERE tenant_id = 7 AND order_date = '2026-03-01'",
                    block_cfg,
                    knowledge_tables=["orders"],
                    table_rules=rules,
                )
                assert res_ok.error is None
                assert res_ok.row_count == 1
                spy_direct.assert_awaited_once()

        # 3. Selective enforcement: block required_filters only, warn on partition_by
        selective_cfg = Config(
            dialect="sqlite",
            filter_enforcement="warn",
            required_filter_enforcement="block",
        )
        chk_missing_req = check_query(
            "SELECT * FROM orders WHERE order_date = '2026-03-01'",
            selective_cfg,
            table_rules=rules,
        )
        assert chk_missing_req.error is not None
        assert "tenant_id" in chk_missing_req.error

        chk_missing_part = check_query(
            "SELECT * FROM orders WHERE tenant_id = 7",
            selective_cfg,
            table_rules=rules,
        )
        assert chk_missing_part.error is None
        assert any("order_date" in w for w in chk_missing_part.assumptions.warnings)

        # 4. Block mode prevents McpProxyBackend.execute from ever being called
        proxy_backend = McpProxyBackend(BackendConfig(command="echo", args=["unused"]))
        with patch.object(proxy_backend, "execute", new_callable=AsyncMock) as spy_proxy:
            res_proxy = await execute_query(
                proxy_backend,
                "SELECT * FROM orders",
                block_cfg,
                knowledge_tables=["orders"],
                table_rules=rules,
            )
            assert res_proxy.error is not None
            assert "orders" in res_proxy.error
            spy_proxy.assert_not_called()
