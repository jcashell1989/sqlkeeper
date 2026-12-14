"""Tests for assumption extraction and knowledge-driven table guardrails."""

from __future__ import annotations

from sqlkeeper.assumptions import (
    TableRule,
    extract_assumptions,
    format_assumptions_block,
)


class TestExtractAssumptions:
    def test_extracts_tables_unified_across_parts(self):
        sql = "SELECT * FROM iceberg.sales.orders WHERE order_date = '2026-03-10'"
        result = extract_assumptions(sql, dialect="trino")
        assert result.tables_used == ["iceberg.sales.orders"]

    def test_excludes_cte_aliases_from_tables_and_unknowns(self):
        sql = """
        WITH active_customers AS (
            SELECT customer_id FROM sales.customers WHERE active = true
        )
        SELECT c.customer_id, o.total
        FROM active_customers c
        JOIN sales.orders o ON c.customer_id = o.customer_id
        """
        result = extract_assumptions(
            sql,
            knowledge_tables=["sales.customers", "sales.orders"],
            dialect="postgres",
        )
        assert set(result.tables_used) == {"sales.customers", "sales.orders"}
        assert "active_customers" not in result.tables_used
        assert result.unknowns == []

    def test_extracts_full_compound_join_on_and_using(self):
        sql = """
        SELECT o.id, r.name, c.email
        FROM sales.orders o
        JOIN sales.regions r
          ON o.region_id = r.region_id AND o.country_code = r.country_code
        JOIN sales.customers c USING (customer_id)
        """
        result = extract_assumptions(sql, dialect="postgres")
        assert len(result.join_logic) == 2
        assert "o.region_id = r.region_id" in result.join_logic[0]
        assert "o.country_code = r.country_code" in result.join_logic[0]
        assert "USING (customer_id)" in result.join_logic[1]

    def test_extracts_filters(self):
        sql = "SELECT * FROM sales.orders WHERE order_date = '2026-03-10' AND status = 'paid'"
        result = extract_assumptions(sql, dialect="postgres")
        assert len(result.filters_applied) == 1
        assert "status = 'paid'" in result.filters_applied[0]

    def test_detects_date_filter(self):
        sql = "SELECT * FROM sales.orders WHERE order_date BETWEEN '2026-03-01' AND '2026-03-10'"
        result = extract_assumptions(sql, dialect="postgres")
        assert result.date_interpretation is not None
        assert "order_date" in result.date_interpretation

    def test_no_hardcoded_fact_dt_warning_without_rules(self):
        """Hardcoded fact_/dt heuristics are removed; rules come from knowledge metadata."""
        sql = "SELECT count(*) FROM sales.fact_orders"
        result = extract_assumptions(sql)
        assert result.warnings == []

    def test_knowledge_driven_partition_rule_warns_when_unfiltered(self):
        rules = [
            TableRule(table="sales.events", partition_by=["event_date"]),
        ]
        result = extract_assumptions(
            "SELECT count(*) FROM analytics.sales.events",
            knowledge_tables=["sales.events"],
            table_rules=rules,
            dialect="snowflake",
        )
        assert len(result.warnings) == 1
        assert "event_date" in result.warnings[0]
        assert "partitioned by" in result.warnings[0].lower()

    def test_knowledge_driven_partition_rule_passes_when_filtered(self):
        rules = [
            TableRule(table="sales.events", partition_by=["event_date"]),
        ]
        result = extract_assumptions(
            "SELECT count(*) FROM analytics.sales.events WHERE event_date >= '2026-01-01'",
            knowledge_tables=["sales.events"],
            table_rules=rules,
            dialect="snowflake",
        )
        assert result.warnings == []

    def test_knowledge_driven_required_filters_rule(self):
        rules = [
            TableRule(
                table="billing.invoices",
                partition_by=["invoice_month"],
                required_filters=["tenant_id"],
            ),
        ]
        result = extract_assumptions(
            "SELECT * FROM billing.invoices WHERE invoice_month = '2026-03'",
            knowledge_tables=["billing.invoices"],
            table_rules=rules,
            dialect="postgres",
        )
        assert len(result.warnings) == 1
        assert "tenant_id" in result.warnings[0]

    def test_unknown_tables_no_raw_substring_match(self):
        """'ord' in knowledge_tables must NOT satisfy 'sales.orders', nor 'finance.orders'."""
        result = extract_assumptions(
            "SELECT * FROM sales.orders",
            knowledge_tables=["sales.ord", "finance.orders"],
        )
        assert len(result.unknowns) == 1
        assert "sales.orders" in result.unknowns[0]

    def test_known_tables_match_across_1_2_3_parts(self):
        result = extract_assumptions(
            "SELECT * FROM iceberg.sales.orders",
            knowledge_tables=["sales.orders"],
            dialect="trino",
        )
        assert result.unknowns == []

    def test_bigquery_and_tsql_dialects(self):
        bq = extract_assumptions(
            "SELECT * FROM `proj.sales.events` WHERE event_date = '2026-03-01'",
            knowledge_tables=["sales.events"],
            dialect="bigquery",
        )
        assert bq.tables_used == ["proj.sales.events"]
        assert bq.unknowns == []

        tsql = extract_assumptions(
            "SELECT TOP 10 * FROM dbo.orders WHERE created_at >= '2026-01-01'",
            knowledge_tables=["dbo.orders"],
            dialect="tsql",
        )
        assert tsql.tables_used == ["dbo.orders"]
        assert tsql.unknowns == []

    def test_handles_invalid_sql(self):
        result = extract_assumptions("NOT VALID SQL !!!")
        assert isinstance(result.warnings, list)

    def test_suppresses_system_catalog_tables_from_unknowns(self):
        queries = [
            "SELECT table_name FROM information_schema.tables",
            "SELECT hypertable_name FROM timescaledb_information.hypertables",
            "SELECT * FROM _timescaledb_catalog.hypertable",
            "SELECT relname FROM pg_catalog.pg_class",
            "SELECT relname FROM pg_stat_user_tables",
            "SELECT viewname FROM pg_views",
            "SELECT name FROM sqlite_master WHERE type = 'table'",
            "SELECT name FROM sqlite_schema WHERE type = 'table'",
        ]
        for sql in queries:
            result = extract_assumptions(sql, knowledge_tables=["sales.orders"], dialect="postgres")
            assert result.unknowns == [], f"Unexpected unknowns for {sql}: {result.unknowns}"

    def test_user_tables_overlapping_system_names_still_flagged_as_unknown(self):
        user_queries = [
            ("SELECT * FROM analytics.pg_metrics", "analytics.pg_metrics"),
            ("SELECT * FROM pg_metrics", "pg_metrics"),
            ("SELECT * FROM analytics.duckdb_tables", "analytics.duckdb_tables"),
            ("SELECT * FROM metadata", "metadata"),
            ("SELECT * FROM system", "system"),
        ]
        for sql, expected_table in user_queries:
            result = extract_assumptions(
                sql,
                knowledge_tables=["sales.orders"],
                dialect="postgres",
            )
            assert len(result.unknowns) == 1, f"Expected unknown for {sql}: {result.unknowns}"
            assert expected_table in result.unknowns[0]


class TestFormatAssumptions:
    def test_formats_basic(self):
        sql = "SELECT * FROM sales.orders WHERE order_date = '2026-03-10'"
        assumptions = extract_assumptions(sql)
        text = format_assumptions_block(assumptions)
        assert "## Query Assumptions" in text
        assert "sales.orders" in text

    def test_includes_warnings(self):
        rules = [TableRule(table="sales.orders", partition_by=["order_date"])]
        assumptions = extract_assumptions("SELECT * FROM sales.orders", table_rules=rules)
        text = format_assumptions_block(assumptions)
        assert "Warning" in text
        assert "order_date" in text
