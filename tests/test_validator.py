"""Tests for dialect-agnostic SQL validation, AST guardrails, and outer LIMIT clamping."""

from __future__ import annotations

import pytest

from query_agent.validator import (
    inject_limit,
    normalize_table_name,
    table_matches,
    validate,
)


class TestValidateAllowlist:
    def test_valid_select(self):
        result = validate("SELECT * FROM sales.orders WHERE dt = '2026-03-10'", dialect="trino")
        assert result.is_valid
        assert result.statement_type == "SELECT"
        assert "sales.orders" in result.tables_referenced

    def test_select_with_join(self):
        sql = """
        SELECT r.region_id, m.region_name
        FROM sales.orders r
        JOIN sales.regions m ON r.region_id = m.region_id
        WHERE r.dt = '2026-03-10'
        """
        result = validate(sql, dialect="trino")
        assert result.is_valid
        assert result.tables_referenced == ["sales.orders", "sales.regions"]

    def test_select_with_limit(self):
        result = validate("SELECT * FROM sales.orders LIMIT 10")
        assert result.is_valid
        assert result.has_limit is True
        assert result.limit_value == 10

    def test_select_without_limit(self):
        result = validate("SELECT * FROM sales.orders")
        assert result.is_valid
        assert result.has_limit is False
        assert result.limit_value is None

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT id FROM a UNION SELECT id FROM b",
            "SELECT id FROM a UNION ALL SELECT id FROM b",
            "SELECT id FROM a INTERSECT SELECT id FROM b",
            "SELECT id FROM a EXCEPT SELECT id FROM b",
        ],
    )
    def test_allows_set_operations(self, sql):
        result = validate(sql, dialect="postgres")
        assert result.is_valid
        assert result.tables_referenced == ["a", "b"]

    @pytest.mark.parametrize(
        ("dialect", "sql"),
        [
            ("trino", "SHOW TABLES"),
            ("trino", "SHOW SCHEMAS FROM iceberg"),
            ("snowflake", "SHOW TABLES"),
            ("duckdb", "SHOW TABLES"),
            ("trino", "DESCRIBE sales.orders"),
            ("postgres", "EXPLAIN SELECT * FROM sales.orders"),
            ("trino", "EXPLAIN (TYPE IO) SELECT * FROM sales.orders"),
            ("sqlite", "EXPLAIN QUERY PLAN SELECT * FROM orders"),
            ("mysql", "EXPLAIN SELECT * FROM orders"),
        ],
    )
    def test_allows_safe_metadata_and_explain(self, dialect, sql):
        result = validate(sql, dialect=dialect)
        assert result.is_valid, f"Expected valid for {dialect}: {sql}, got {result.errors}"

    @pytest.mark.parametrize(
        ("dialect", "sql"),
        [
            ("trino", "INSERT INTO sales.orders VALUES (1)"),
            ("trino", "DELETE FROM sales.orders"),
            ("trino", "DROP TABLE sales.orders"),
            ("trino", "UPDATE sales.orders SET status = 1"),
            ("trino", "CREATE TABLE test (id INT)"),
            ("trino", "ALTER TABLE sales.orders ADD COLUMN x INT"),
            ("trino", "TRUNCATE TABLE sales.orders"),
            ("postgres", "GRANT SELECT ON sales.orders TO public"),
            ("postgres", "REVOKE SELECT ON sales.orders FROM public"),
            ("trino", "CALL system.sync_partition_metadata('sales', 'orders', 'FULL')"),
            ("snowflake", "CALL my_proc()"),
            ("trino", "SET SESSION query_max_run_time = '10m'"),
            ("postgres", "SET search_path TO public"),
            ("trino", "EXECUTE my_stmt"),
            ("trino", "PREPARE my_stmt FROM SELECT 1"),
            ("postgres", "SELECT * INTO backup_orders FROM sales.orders"),
            ("tsql", "SELECT * INTO dbo.backup_orders FROM dbo.orders"),
            ("postgres", "EXPLAIN ANALYZE SELECT * FROM sales.orders"),
            ("postgres", "EXPLAIN (ANALYZE true) SELECT * FROM sales.orders"),
            ("trino", "EXPLAIN ANALYZE DELETE FROM sales.orders"),
            ("postgres", "EXPLAIN DELETE FROM sales.orders"),
            ("postgres", "EXPLAIN DROP TABLE sales.orders"),
            ("mysql", "EXPLAIN ANALYZE DELETE FROM orders"),
            ("postgres", "WITH d AS (DELETE FROM sales.orders RETURNING *) SELECT * FROM d"),
            ("postgres", "WITH u AS (UPDATE sales.orders SET status = 1 RETURNING *) SELECT * FROM u"),
            ("postgres", "SELECT * FROM sales.orders FOR UPDATE"),
            ("duckdb", "COPY sales.orders TO '/tmp/out.csv'"),
        ],
    )
    def test_blocks_unsafe_statements(self, dialect, sql):
        result = validate(sql, dialect=dialect)
        assert not result.is_valid, f"Expected rejection for {dialect}: {sql}"
        assert result.errors

    def test_block_multiple_statements(self):
        result = validate("SELECT 1; SELECT 2")
        assert not result.is_valid
        assert "single" in result.errors[0].lower()

    def test_trailing_semicolon_allowed(self):
        result = validate("SELECT 1;")
        assert result.is_valid

    def test_empty_sql(self):
        assert not validate("").is_valid
        assert not validate("   ").is_valid

    def test_invalid_syntax(self):
        result = validate("SELEC * FORM table")
        assert not result.is_valid

    def test_cte_aliases_excluded_from_tables(self):
        sql = """
        WITH recent_orders AS (
            SELECT region_id, count(*) AS cnt
            FROM sales.orders
            WHERE order_date = '2026-03-10'
            GROUP BY region_id
        ),
        ranked AS (
            SELECT * FROM recent_orders
        )
        SELECT r.*, reg.name
        FROM ranked r
        JOIN sales.regions reg ON r.region_id = reg.region_id
        """
        result = validate(sql, dialect="postgres")
        assert result.is_valid
        assert set(result.tables_referenced) == {"sales.orders", "sales.regions"}
        assert "recent_orders" not in result.tables_referenced
        assert "ranked" not in result.tables_referenced

    def test_subquery_and_cte_limit_does_not_count_as_outer_limit(self):
        cte_sql = """
        WITH top5 AS (
            SELECT region_id FROM sales.orders LIMIT 5
        )
        SELECT * FROM top5
        """
        assert validate(cte_sql).has_limit is False

        subquery_sql = "SELECT * FROM (SELECT * FROM sales.orders LIMIT 5) sub"
        assert validate(subquery_sql).has_limit is False

    @pytest.mark.parametrize(
        ("dialect", "sql", "expected_table"),
        [
            ("trino", "SELECT * FROM iceberg.sales.orders", "iceberg.sales.orders"),
            ("postgres", 'SELECT * FROM "public"."orders"', "public.orders"),
            ("duckdb", "SELECT * FROM main.events", "main.events"),
            ("snowflake", "SELECT * FROM analytics.prod.users", "analytics.prod.users"),
            ("bigquery", "SELECT * FROM `my-proj.analytics.events`", "my-proj.analytics.events"),
            ("tsql", "SELECT TOP 50 * FROM dbo.orders", "dbo.orders"),
        ],
    )
    def test_multi_dialect_select(self, dialect, sql, expected_table):
        result = validate(sql, dialect=dialect)
        assert result.is_valid
        assert expected_table in result.tables_referenced

    def test_extracts_columns(self):
        result = validate("SELECT region_id, status FROM sales.orders")
        assert "region_id" in result.columns_referenced
        assert "status" in result.columns_referenced


class TestInjectLimit:
    def test_adds_limit(self):
        result = inject_limit("SELECT * FROM sales.orders", 100)
        validation = validate(result)
        assert validation.has_limit is True
        assert validation.limit_value == 100

    def test_preserves_existing_limit_within_max(self):
        result = inject_limit("SELECT * FROM sales.orders LIMIT 10", 100, max_limit=1000)
        validation = validate(result)
        assert validation.has_limit is True
        assert validation.limit_value == 10

    def test_clamps_explicit_limit_above_max(self):
        result = inject_limit("SELECT * FROM sales.orders LIMIT 50000", 100, max_limit=10000)
        validation = validate(result)
        assert validation.has_limit is True
        assert validation.limit_value == 10000

    def test_clamps_postgres_limit_all(self):
        result = inject_limit(
            "SELECT * FROM sales.orders LIMIT ALL",
            100,
            max_limit=500,
            dialect="postgres",
        )
        validation = validate(result, dialect="postgres")
        assert validation.has_limit is True
        assert validation.limit_value == 500

    def test_clamps_tsql_top(self):
        result = inject_limit(
            "SELECT TOP 50000 * FROM dbo.orders",
            100,
            max_limit=200,
            dialect="tsql",
        )
        assert "TOP 200" in result.upper()
        validation = validate(result, dialect="tsql")
        assert validation.limit_value == 200

    def test_injects_tsql_top_when_missing(self):
        result = inject_limit("SELECT * FROM dbo.orders", 25, dialect="tsql")
        assert "TOP 25" in result.upper()

    def test_cte_inner_limit_does_not_bypass_outer_limit(self):
        sql = """
        WITH top5 AS (
            SELECT region_id FROM sales.orders LIMIT 5
        )
        SELECT * FROM top5
        """
        result = inject_limit(sql, 100, max_limit=1000)
        validation = validate(result)
        assert validation.has_limit is True
        assert validation.limit_value == 100

    def test_subquery_inner_limit_does_not_bypass_outer_limit(self):
        sql = "SELECT * FROM (SELECT * FROM sales.orders LIMIT 5) sub"
        result = inject_limit(sql, 50, max_limit=1000)
        validation = validate(result)
        assert validation.has_limit is True
        assert validation.limit_value == 50

    @pytest.mark.parametrize(
        "sql",
        [
            "SELECT id FROM a UNION SELECT id FROM b",
            "SELECT id FROM a INTERSECT SELECT id FROM b",
            "SELECT id FROM a EXCEPT SELECT id FROM b",
        ],
    )
    def test_set_operations_get_outer_limit(self, sql):
        result = inject_limit(sql, 50, max_limit=1000, dialect="postgres")
        validation = validate(result, dialect="postgres")
        assert validation.has_limit is True
        assert validation.limit_value == 50

    def test_bigquery_backticks_clamped(self):
        sql = "SELECT * FROM `proj.ds.tbl` LIMIT 99999"
        result = inject_limit(sql, 100, max_limit=1000, dialect="bigquery")
        validation = validate(result, dialect="bigquery")
        assert validation.limit_value == 1000

    def test_non_select_returned_unchanged(self):
        assert inject_limit("DESCRIBE sales.orders", 100, dialect="trino") == "DESCRIBE sales.orders"

    def test_unparseable_sql_fails_closed(self):
        with pytest.raises(ValueError, match="unparseable"):
            inject_limit("SELECT FROM WHERE ((", 100)


class TestTableMatching:
    def test_normalize_table_name(self):
        assert normalize_table_name("`Proj`.`Sales`.`Orders`") == "proj.sales.orders"
        assert normalize_table_name('"Sales"."Orders"') == "sales.orders"
        assert normalize_table_name("[dbo].[Orders]") == "dbo.orders"

    def test_trailing_segment_matching(self):
        assert table_matches("orders", "sales.orders") is True
        assert table_matches("sales.orders", "iceberg.sales.orders") is True
        assert table_matches("iceberg.sales.orders", "sales.orders") is True
        assert table_matches("sales.orders", "sales.orders") is True
        # No raw substring matching
        assert table_matches("ord", "sales.orders") is False
        assert table_matches("order", "sales.orders") is False
        # Schema mismatch rejected
        assert table_matches("finance.orders", "sales.orders") is False
        assert table_matches("prod.sales.orders", "staging.sales.orders") is False
