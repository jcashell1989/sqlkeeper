"""Tests for idempotent knowledge seeding (sqlglot DDL, dbt, SQLMesh)."""

from __future__ import annotations

import json
from pathlib import Path

from sqlkeeper.assumptions import extract_assumptions
from sqlkeeper.knowledge.seeder import (
    _parse_create_table,
    _parse_sqlmesh_model,
    seed_from_dbt,
    seed_from_schema,
    seed_from_sqlmesh,
)
from sqlkeeper.knowledge.store import KnowledgeStore


class TestParseCreateTableMultiDialect:
    def test_spark_table_with_comments_and_partition(self):
        sql = """
        CREATE TABLE IF NOT EXISTS sales.orders (
            order_id STRING COMMENT 'Primary key',
            amount DOUBLE COMMENT 'Total amount',
            dt STRING COMMENT 'Date partition'
        )
        USING PARQUET
        PARTITIONED BY (dt)
        LOCATION 's3://bucket/path'
        COMMENT 'Orders table';
        """
        result = _parse_create_table(sql, "sales", dialect="spark")
        assert result is not None
        assert result["table"] == "sales.orders"
        assert [c["name"] for c in result["columns"]] == ["order_id", "amount", "dt"]
        assert result["columns"][0]["comment"] == "Primary key"
        assert result["comment"] == "Orders table"
        assert result["partition_by"] == ["dt"]
        assert result["partition_column"] == "dt"

    def test_trino_iceberg_partitioning_transform(self):
        sql = """
        CREATE TABLE iceberg.analytics.events (
            event_id BIGINT COMMENT 'Event ID',
            event_ts TIMESTAMP COMMENT 'Event timestamp'
        )
        COMMENT 'Raw events'
        WITH (format = 'PARQUET', partitioning = ARRAY['day(event_ts)']);
        """
        result = _parse_create_table(sql, "analytics", dialect="trino")
        assert result is not None
        assert result["table"] == "iceberg.analytics.events"
        assert result["partition_by"] == ["event_ts"]
        assert result["comment"] == "Raw events"

    def test_postgres_range_partition(self):
        sql = """
        CREATE TABLE billing.invoices (
            invoice_id BIGINT NOT NULL,
            invoice_date DATE NOT NULL,
            total NUMERIC
        ) PARTITION BY RANGE (invoice_date);
        """
        result = _parse_create_table(sql, "billing", dialect="postgres")
        assert result is not None
        assert result["table"] == "billing.invoices"
        assert result["partition_by"] == ["invoice_date"]
        assert len(result["columns"]) == 3

    def test_bigquery_options_and_partition(self):
        sql = """
        CREATE TABLE `proj.analytics.clicks` (
            click_id STRING OPTIONS(description="Click key"),
            event_date DATE OPTIONS(description="Partition date")
        )
        PARTITION BY event_date
        OPTIONS(description="Clickstream log");
        """
        result = _parse_create_table(sql, "analytics", dialect="bigquery")
        assert result is not None
        assert result["table"] == "proj.analytics.clicks"
        assert result["comment"] == "Clickstream log"
        assert result["columns"][0]["comment"] == "Click key"
        assert result["partition_by"] == ["event_date"]

    def test_snowflake_cluster_by(self):
        sql = """
        CREATE TABLE analytics.prod.sessions (
            session_id VARCHAR COMMENT 'Session key',
            started_at TIMESTAMP COMMENT 'Start timestamp'
        )
        CLUSTER BY (started_at)
        COMMENT = 'User sessions';
        """
        result = _parse_create_table(sql, "analytics", dialect="snowflake")
        assert result is not None
        assert result["table"] == "analytics.prod.sessions"
        assert result["partition_by"] == ["started_at"]
        assert result["comment"] == "User sessions"

    def test_non_create_returns_none(self):
        assert _parse_create_table("SELECT 1", "test") is None


class TestParseSqlmeshModel:
    def test_basic_model_with_time_column_and_sources(self):
        sql = """
        MODEL (
            name sales.daily_revenue,
            kind INCREMENTAL_BY_TIME_RANGE (
                time_column dt,
                batch_size 3
            ),
            start '2024-08-01',
            cron '@daily',
            grain (store_id, dt),
            columns (
                store_id STRING,
                revenue DOUBLE,
                dt STRING
            )
        );

        SELECT s.store_id, sum(o.amount) AS revenue, o.dt
        FROM sales.stores s
        JOIN sales.orders o ON s.store_id = o.store_id
        WHERE o.dt BETWEEN @start_ds AND @end_ds
        GROUP BY s.store_id, o.dt
        """
        result = _parse_sqlmesh_model(sql)
        assert result is not None
        assert result["name"] == "sales.daily_revenue"
        assert result["kind"] == "INCREMENTAL_BY_TIME_RANGE"
        assert result["grain"] == ["store_id", "dt"]
        assert result["cron"] == "@daily"
        assert result["partition_by"] == ["dt"]
        assert set(result["source_tables"]) == {"sales.stores", "sales.orders"}

    def test_no_model_block(self):
        assert _parse_sqlmesh_model("SELECT 1 FROM orders") is None


class TestSeedIdempotencyAndGuardrails:
    def test_schema_seed_populates_partition_guardrails_and_is_idempotent(self, tmp_path):
        schema_dir = tmp_path / "schema" / "sales"
        schema_dir.mkdir(parents=True)
        knowledge_dir = tmp_path / "knowledge"

        (schema_dir / "orders.sql").write_text(
            """
            CREATE TABLE IF NOT EXISTS sales.orders (
                order_id STRING COMMENT 'Order key',
                amount DOUBLE COMMENT 'Amount',
                dt STRING COMMENT 'Partition date'
            )
            USING PARQUET
            PARTITIONED BY (dt)
            COMMENT 'Core orders';
            """
        )
        (schema_dir / "regions.sql").write_text(
            """
            CREATE TABLE IF NOT EXISTS sales.regions (
                region_id STRING COMMENT 'Region key',
                region_name STRING COMMENT 'Region name'
            )
            USING PARQUET
            COMMENT 'Lookup regions';
            """
        )

        # Seed twice -> identical output, no duplicate sections
        assert seed_from_schema(str(tmp_path / "schema"), str(knowledge_dir)) == 1
        catalog_path = knowledge_dir / "domains" / "sales.md"
        first_run = catalog_path.read_text()

        assert seed_from_schema(str(tmp_path / "schema"), str(knowledge_dir)) == 1
        second_run = catalog_path.read_text()
        assert first_run == second_run
        assert second_run.count("## Tables") == 1

        # Partition guardrail fires automatically on unfiltered partitioned table,
        # and does NOT fire on non-partitioned regions table!
        store = KnowledgeStore(str(knowledge_dir))
        rules = store.get_table_rules()

        unfiltered = extract_assumptions(
            "SELECT count(*) FROM sales.orders",
            knowledge_tables=store.get_known_tables(),
            table_rules=rules,
        )
        assert any("dt" in w for w in unfiltered.warnings)

        filtered = extract_assumptions(
            "SELECT count(*) FROM sales.orders WHERE dt = '2026-03-01'",
            knowledge_tables=store.get_known_tables(),
            table_rules=rules,
        )
        assert filtered.warnings == []

        dim_query = extract_assumptions(
            "SELECT * FROM sales.regions",
            knowledge_tables=store.get_known_tables(),
            table_rules=rules,
        )
        assert dim_query.warnings == []

    def test_dbt_seed_manifest_and_yaml_idempotent(self, tmp_path):
        dbt_dir = tmp_path / "dbt_project"
        (dbt_dir / "target").mkdir(parents=True)
        (dbt_dir / "models" / "commerce").mkdir(parents=True)
        knowledge_dir = tmp_path / "knowledge"

        manifest = {
            "nodes": {
                "model.shop.fct_orders": {
                    "resource_type": "model",
                    "schema": "commerce",
                    "name": "fct_orders",
                    "fqn": ["shop", "commerce", "fct_orders"],
                    "description": "Completed orders fact table",
                    "tags": ["core", "daily"],
                    "config": {
                        "materialized": "incremental",
                        "partition_by": {"field": "order_date", "data_type": "date"},
                    },
                    "columns": {
                        "order_id": {"name": "order_id", "data_type": "bigint", "description": "PK"},
                        "order_date": {"name": "order_date", "data_type": "date", "description": "Order day"},
                        "total_cents": {"name": "total_cents", "data_type": "bigint", "description": "Total"},
                    },
                }
            }
        }
        (dbt_dir / "target" / "manifest.json").write_text(json.dumps(manifest))

        (dbt_dir / "models" / "commerce" / "schema.yml").write_text(
            """
            version: 2
            models:
              - name: dim_customers
                description: Customer dimension
                config:
                  schema: commerce
                meta:
                  required_filters: [tenant_id]
                columns:
                  - name: customer_id
                    description: Customer PK
                  - name: tenant_id
                    description: Tenant key
            """
        )

        count1 = seed_from_dbt(str(dbt_dir), str(knowledge_dir))
        assert count1 == 2
        catalog = Path(knowledge_dir / "domains" / "commerce.md")
        content1 = catalog.read_text()

        # Re-run is completely idempotent
        count2 = seed_from_dbt(str(dbt_dir), str(knowledge_dir))
        assert count2 == 2
        assert catalog.read_text() == content1
        assert content1.count("## dbt Models") == 1

        # Guardrails picked up from both manifest partition_by and YAML required_filters
        store = KnowledgeStore(str(knowledge_dir))
        rules = store.get_table_rules()
        a1 = extract_assumptions("SELECT * FROM commerce.fct_orders", table_rules=rules)
        assert any("order_date" in w for w in a1.warnings)
        a2 = extract_assumptions("SELECT * FROM commerce.dim_customers", table_rules=rules)
        assert any("tenant_id" in w for w in a2.warnings)

    def test_dbt_seed_deduplicates_manifest_and_unqualified_yaml_and_sources(self, tmp_path):
        dbt_dir = tmp_path / "dbt_project"
        (dbt_dir / "target").mkdir(parents=True)
        (dbt_dir / "models" / "staging").mkdir(parents=True)
        knowledge_dir = tmp_path / "knowledge"

        manifest = {
            "nodes": {
                "model.homelab.stg_forgejo_repositories": {
                    "resource_type": "model",
                    "schema": "staging",
                    "name": "stg_forgejo_repositories",
                    "fqn": ["homelab", "staging", "stg_forgejo_repositories"],
                    "description": "Cleaned Forgejo repos",
                    "config": {"materialized": "view"},
                    "columns": {
                        "repository_id": {"name": "repository_id", "data_type": "bigint"},
                    },
                }
            },
            "sources": {
                "source.homelab.raw_forgejo.repositories": {
                    "resource_type": "source",
                    "source_name": "raw_forgejo",
                    "schema": "raw_forgejo",
                    "name": "repositories",
                    "fqn": ["homelab", "staging", "raw_forgejo", "repositories"],
                    "description": "Raw Forgejo repositories",
                }
            },
        }
        (dbt_dir / "target" / "manifest.json").write_text(json.dumps(manifest))

        # Model YAML omits config.schema (configured in dbt_project.yml)
        (dbt_dir / "models" / "staging" / "_staging.yml").write_text(
            """
            version: 2
            models:
              - name: stg_forgejo_repositories
                meta:
                  required_filters: [is_archived]
                columns:
                  - name: repository_id
                    description: Repo primary key
            """
        )
        # Source YAML lives under models/staging/
        (dbt_dir / "models" / "staging" / "_sources.yml").write_text(
            """
            version: 2
            sources:
              - name: raw_forgejo
                schema: raw_forgejo
                tables:
                  - name: repositories
                    description: Raw Forgejo repositories
            """
        )

        count = seed_from_dbt(str(dbt_dir), str(knowledge_dir))
        assert count == 2

        store = KnowledgeStore(str(knowledge_dir))
        by_domain = {e.domain: e for e in store.get()}
        assert set(by_domain) == {"staging", "raw_forgejo"}
        assert by_domain["staging"].tables == ["staging.stg_forgejo_repositories"]
        assert by_domain["raw_forgejo"].tables == ["raw_forgejo.repositories"]

        # YAML metadata (required_filters) merged onto the qualified manifest table
        rules = store.get_table_rules()
        assumptions = extract_assumptions(
            "SELECT * FROM staging.stg_forgejo_repositories",
            knowledge_tables=store.get_known_tables(),
            table_rules=rules,
        )
        assert any("is_archived" in w for w in assumptions.warnings)

    def test_sqlmesh_seed_enriches_existing_catalog_idempotently(self, tmp_path):
        schema_dir = tmp_path / "schema" / "sales"
        sqlmesh_dir = tmp_path / "sqlmesh" / "models" / "sales"
        schema_dir.mkdir(parents=True)
        sqlmesh_dir.mkdir(parents=True)
        knowledge_dir = tmp_path / "knowledge"

        (schema_dir / "orders.sql").write_text(
            "CREATE TABLE sales.orders (order_id BIGINT, dt DATE) PARTITIONED BY (dt);"
        )
        (sqlmesh_dir / "daily_summary.sql").write_text(
            """
            MODEL (
                name sales.daily_summary,
                kind INCREMENTAL_BY_TIME_RANGE (time_column dt),
                cron '@daily',
                grain (dt),
                columns (dt DATE, total DOUBLE)
            );
            SELECT dt, count(*) AS total FROM sales.orders GROUP BY dt
            """
        )

        seed_from_schema(str(tmp_path / "schema"), str(knowledge_dir))
        assert seed_from_sqlmesh(str(tmp_path / "sqlmesh" / "models"), str(knowledge_dir)) == 1
        catalog = knowledge_dir / "domains" / "sales.md"
        after_first = catalog.read_text()

        # Re-running SQLMesh seed does NOT duplicate ## SQLMesh Models
        assert seed_from_sqlmesh(str(tmp_path / "sqlmesh" / "models"), str(knowledge_dir)) == 1
        after_second = catalog.read_text()
        assert after_first == after_second
        assert after_second.count("## Tables") == 1
        assert after_second.count("## SQLMesh Models") == 1

    def test_missing_dirs_return_zero(self, tmp_path):
        assert seed_from_schema("/nonexistent", str(tmp_path)) == 0
        assert seed_from_dbt("/nonexistent", str(tmp_path)) == 0
        assert seed_from_sqlmesh("/nonexistent", str(tmp_path)) == 0
