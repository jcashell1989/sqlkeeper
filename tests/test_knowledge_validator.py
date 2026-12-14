"""Tests for column-aware knowledge validation (live ExecutionBackend and offline catalogs)."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from sqlkeeper.backends import DirectBackend
from sqlkeeper.knowledge.seeder import seed_from_schema
from sqlkeeper.knowledge.store import KnowledgeStore
from sqlkeeper.knowledge.validator import (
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


class TestPerTableGuardrailValidation:
    def test_offline_flags_entry_level_guardrail_missing_on_sibling_table(self, tmp_path):
        schema_dir = tmp_path / "schema" / "raw_beszel"
        schema_dir.mkdir(parents=True)
        knowledge_dir = tmp_path / "knowledge"

        (schema_dir / "beszel.sql").write_text(
            """
            CREATE TABLE raw_beszel.system_stats (
                id BIGINT,
                system_id BIGINT,
                created_at TIMESTAMP,
                stat_type TEXT
            );
            CREATE TABLE raw_beszel.systems (
                id BIGINT,
                name TEXT
            );
            """
        )
        seed_from_schema(str(tmp_path / "schema"), str(knowledge_dir))

        # Write a legacy multi-table entry with entry-level required_filters directly to disk
        legacy_path = knowledge_dir / "domains" / "raw_beszel" / "2026-03-01_legacy.md"
        legacy_path.parent.mkdir(parents=True, exist_ok=True)
        legacy_path.write_text(
            "---\n"
            "type: gotcha\n"
            "domain: raw_beszel\n"
            "status: active\n"
            "tables:\n"
            "  - raw_beszel.system_stats\n"
            "  - raw_beszel.systems\n"
            "required_filters:\n"
            "  - created_at\n"
            "  - stat_type\n"
            "---\n"
            "# Legacy Beszel Rule\n\n"
            "Always filter by created_at and stat_type.\n"
        )

        store = KnowledgeStore(str(knowledge_dir))
        report = validate_offline(store)
        assert report.broken == 2
        broken_issues = [i for i in report.issues if i.severity == "broken"]
        assert all(i.table == "raw_beszel.systems" for i in broken_issues)
        assert any("created_at" in i.issue for i in broken_issues)
        assert any("stat_type" in i.issue for i in broken_issues)

    def test_offline_table_rules_validates_scoped_tables_accurately(self, tmp_path):
        schema_dir = tmp_path / "schema" / "raw_kuma"
        schema_dir.mkdir(parents=True)
        knowledge_dir = tmp_path / "knowledge"

        (schema_dir / "kuma.sql").write_text(
            """
            CREATE TABLE raw_kuma.heartbeats (
                id BIGINT,
                monitor_id BIGINT,
                recorded_at TIMESTAMP
            );
            CREATE TABLE raw_kuma.monitors (
                id BIGINT,
                name TEXT
            );
            """
        )
        seed_from_schema(str(tmp_path / "schema"), str(knowledge_dir))

        store = KnowledgeStore(str(knowledge_dir))
        # Valid per-table rule scoped only to heartbeats
        store.save_active(
            "gotcha",
            "raw_kuma",
            "Heartbeats Partition",
            "Filter heartbeats by recorded_at.",
            tables=["raw_kuma.heartbeats", "raw_kuma.monitors"],
            table_rules={"raw_kuma.heartbeats": {"partition_by": ["recorded_at"]}},
        )

        report_ok = validate_offline(store)
        assert report_ok.broken == 0
        assert report_ok.stale == 0

        # Invalid per-table rule pointing at a column monitors does not have + missing table
        store.save_active(
            "gotcha",
            "raw_kuma",
            "Broken Per-Table Rule",
            "Bad column and missing table.",
            tables=["raw_kuma.monitors"],
            table_rules={
                "raw_kuma.monitors": {"partition_by": ["recorded_at"]},
                "raw_kuma.ghost_table": {"required_filters": ["id"]},
            },
        )
        report_bad = validate_offline(store)
        assert report_bad.broken == 1
        assert report_bad.stale == 1
        assert any(
            i.severity == "broken"
            and i.table == "raw_kuma.monitors"
            and "recorded_at" in i.issue
            for i in report_bad.issues
        )
        assert any(
            i.severity == "stale" and i.table == "raw_kuma.ghost_table"
            for i in report_bad.issues
        )

    @pytest.mark.asyncio
    async def test_live_sqlite_validates_table_rules_per_table(self, tmp_path):
        db_path = tmp_path / "rules.db"
        conn = sqlite3.connect(db_path)
        conn.executescript(
            """
            CREATE TABLE system_stats (id INTEGER, created_at TEXT, stat_type TEXT);
            CREATE TABLE systems (id INTEGER, name TEXT);
            """
        )
        conn.commit()
        conn.close()

        kdir = tmp_path / "knowledge"
        store = KnowledgeStore(str(kdir))
        store.save_active(
            "gotcha",
            "infra",
            "Scoped Stats Rule",
            "Filter system_stats by stat_type.",
            tables=["system_stats", "systems"],
            table_rules={"system_stats": {"required_filters": ["stat_type"]}},
        )
        # Also write an un-scoped legacy entry directly to verify live validator catches it
        (kdir / "domains" / "infra" / "2026-03-01_unscoped.md").write_text(
            "---\n"
            "type: gotcha\n"
            "domain: infra\n"
            "status: active\n"
            "tables:\n"
            "  - system_stats\n"
            "  - systems\n"
            "required_filters:\n"
            "  - stat_type\n"
            "---\n"
            "# Unscoped Rule\n\n"
            "Filter by stat_type.\n"
        )

        async with DirectBackend(f"sqlite:///{db_path}") as backend:
            report = await validate_all_async(store, backend=backend, dialect="sqlite")

        assert report.broken == 1
        broken = [i for i in report.issues if i.severity == "broken"]
        assert broken[0].table == "systems"
        assert "stat_type" in broken[0].issue

    def test_offline_flags_unqualified_table_rule_missing_column_in_other_schema(self, tmp_path):
        schema_dir = tmp_path / "schema" / "commerce"
        schema_dir.mkdir(parents=True)
        knowledge_dir = tmp_path / "knowledge"

        (schema_dir / "orders.sql").write_text(
            """
            CREATE TABLE sales.orders (
                order_id BIGINT,
                tenant_id BIGINT
            );
            CREATE TABLE finance.orders (
                order_id BIGINT,
                ledger_code TEXT
            );
            """
        )
        seed_from_schema(str(tmp_path / "schema"), str(knowledge_dir))

        legacy_path = knowledge_dir / "domains" / "commerce" / "2026-03-01_ambiguous.md"
        legacy_path.parent.mkdir(parents=True, exist_ok=True)
        legacy_path.write_text(
            "---\n"
            "type: gotcha\n"
            "domain: commerce\n"
            "status: active\n"
            "tables:\n"
            "  - sales.orders\n"
            "  - finance.orders\n"
            "table_rules:\n"
            "  orders:\n"
            "    required_filters:\n"
            "      - tenant_id\n"
            "---\n"
            "# Ambiguous Orders Rule\n\n"
            "Filter orders by tenant_id.\n"
        )

        store = KnowledgeStore(str(knowledge_dir))
        report = validate_offline(store)
        assert report.broken == 1
        broken = [i for i in report.issues if i.severity == "broken"]
        assert broken[0].table == "finance.orders"
        assert "tenant_id" in broken[0].issue

    def test_offline_exact_unqualified_key_still_validates_qualified_sibling_schema(
        self, tmp_path
    ):
        schema_dir = tmp_path / "schema" / "commerce"
        schema_dir.mkdir(parents=True)
        knowledge_dir = tmp_path / "knowledge"

        (schema_dir / "orders.sql").write_text(
            """
            CREATE TABLE orders (
                order_id BIGINT,
                tenant_id BIGINT
            );
            CREATE TABLE finance.orders (
                order_id BIGINT,
                ledger_code TEXT
            );
            """
        )
        seed_from_schema(str(tmp_path / "schema"), str(knowledge_dir))

        legacy_path = knowledge_dir / "domains" / "commerce" / "2026-03-01_exact_unqual.md"
        legacy_path.parent.mkdir(parents=True, exist_ok=True)
        legacy_path.write_text(
            "---\n"
            "type: gotcha\n"
            "domain: commerce\n"
            "status: active\n"
            "tables:\n"
            "  - orders\n"
            "table_rules:\n"
            "  orders:\n"
            "    required_filters:\n"
            "      - tenant_id\n"
            "---\n"
            "# Unqualified Orders Rule\n\n"
            "Filter orders by tenant_id.\n"
        )

        store = KnowledgeStore(str(knowledge_dir))
        report = validate_offline(store)
        assert report.broken == 1
        broken = [i for i in report.issues if i.severity == "broken"]
        assert broken[0].table == "finance.orders"
        assert "tenant_id" in broken[0].issue
