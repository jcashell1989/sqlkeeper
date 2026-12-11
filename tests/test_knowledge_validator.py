"""Tests for column-aware knowledge validation (live ExecutionBackend and offline catalogs)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from query_agent.backends import DirectBackend
from query_agent.knowledge.seeder import seed_from_schema
from query_agent.knowledge.store import KnowledgeStore
from query_agent.knowledge.validator import (
    validate_all_async,
    validate_offline,
    write_report,
)


class TestOfflineValidation:
    def test_detects_valid_stale_tables_and_broken_columns_and_sql(self, tmp_path):
        schema_dir = tmp_path / "schema" / "sales"
        schema_dir.mkdir(parents=True)
        knowledge_dir = tmp_path / "knowledge"

        (schema_dir / "orders.sql").write_text(
            """
            CREATE TABLE sales.orders (
                order_id BIGINT,
                customer_id BIGINT,
                amount DOUBLE,
                order_date DATE
            );
            """
        )
        seed_from_schema(str(tmp_path / "schema"), str(knowledge_dir))

        store = KnowledgeStore(str(knowledge_dir))

        # 1. Valid entry with valid columns and valid query_template SQL
        store.save_active(
            "query_template",
            "sales",
            "Daily Revenue",
            "```sql\nSELECT order_date, sum(amount) AS rev FROM sales.orders GROUP BY order_date\n```",
            tables=["sales.orders"],
            columns=["order_date", "amount"],
            partition_by=["order_date"],
        )

        # 2. Stale entry referencing non-existent table
        store.save_active(
            "term_mapping",
            "sales",
            "Legacy Shipments",
            "Old shipments table.",
            tables=["sales.legacy_shipments"],
        )

        # 3. Broken entry referencing missing frontmatter column + missing SQL template column
        store.save_active(
            "query_template",
            "sales",
            "Broken Margin Query",
            "```sql\nSELECT o.order_id, o.nonexistent_margin FROM sales.orders o\n```",
            tables=["sales.orders"],
            columns=["order_id", "deleted_col"],
            required_filters=["ghost_tenant_id"],
        )

        # 4. Broken entry with syntax error in SQL block
        store.save_active(
            "query_template",
            "sales",
            "Bad Syntax Template",
            "```sql\nSELECT FROM WHERE ((\n```",
            tables=["sales.orders"],
        )

        report = validate_offline(store)
        assert report.checked == 4
        assert report.valid == 3  # 3 entries reference valid sales.orders
        assert report.stale == 1  # sales.legacy_shipments
        # deleted_col + ghost_tenant_id + nonexistent_margin + bad SQL syntax
        assert report.broken == 4

        severities = {(i.severity, i.table) for i in report.issues}
        assert ("stale", "sales.legacy_shipments") in severities
        assert any(i.severity == "broken" and "deleted_col" in i.issue for i in report.issues)
        assert any(i.severity == "broken" and "ghost_tenant_id" in i.issue for i in report.issues)
        assert any(
            i.severity == "broken" and "nonexistent_margin" in i.issue for i in report.issues
        )
        assert any(i.severity == "broken" and "Invalid SQL" in i.issue for i in report.issues)

        report_path = write_report(report, str(knowledge_dir))
        assert Path(report_path).exists()
        text = Path(report_path).read_text()
        assert "Stale:" in text
        assert "Broken:" in text


class TestLiveBackendValidation:
    @pytest.mark.asyncio
    async def test_validates_tables_and_columns_against_live_sqlite(self, tmp_path):
        db_path = tmp_path / "live.db"
        conn = sqlite3.connect(db_path)
        conn.executescript(
            """
            CREATE TABLE customers (customer_id INTEGER, email TEXT, region TEXT);
            CREATE TABLE orders (order_id INTEGER, customer_id INTEGER, total REAL);
            """
        )
        conn.commit()
        conn.close()

        store = KnowledgeStore(str(tmp_path / "knowledge"))
        store.save_active(
            "query_template",
            "sales",
            "Customer Spend",
            "```sql\nSELECT c.email, sum(o.total) AS spend FROM customers c JOIN orders o ON c.customer_id = o.customer_id GROUP BY c.email\n```",
            tables=["customers", "orders"],
            columns=["email", "total"],
        )
        store.save_active(
            "gotcha",
            "sales",
            "Missing Column Gotcha",
            "```sql\nSELECT c.loyalty_tier FROM customers c\n```",
            tables=["customers"],
            columns=["loyalty_tier"],
        )
        store.save_active(
            "term_mapping",
            "sales",
            "Deleted Table",
            "Old table.",
            tables=["archived_orders"],
        )

        async with DirectBackend(f"sqlite:///{db_path}") as backend:
            report = await validate_all_async(store, backend=backend, dialect="sqlite")

        assert report.checked == 3
        assert report.valid == 3  # customers, orders, customers
        assert report.stale == 1  # archived_orders
        # loyalty_tier missing in frontmatter AND in SQL block
        assert report.broken == 2
        assert all("loyalty_tier" in i.issue for i in report.issues if i.severity == "broken")
