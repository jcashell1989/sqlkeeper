"""Tests for knowledge seeder."""

import os
import tempfile

from query_agent.knowledge.seeder import (
    _parse_create_table,
    _parse_sqlmesh_model,
    seed_from_schema,
)


class TestParseCreateTable:
    def test_basic_table(self):
        sql = """
        CREATE TABLE IF NOT EXISTS sales.regions (
            region_id  STRING  COMMENT 'The unique id of the market',
            market     STRING  COMMENT 'The market name',
            is_active  BOOLEAN COMMENT 'Whether active'
        )
        USING PARQUET
        LOCATION 's3://bucket/path'
        COMMENT 'Each row represents a market';
        """
        result = _parse_create_table(sql, "sales")
        assert result is not None
        assert result["table"] == "sales.regions"
        assert len(result["columns"]) == 3
        assert result["columns"][0]["name"] == "region_id"
        assert result["columns"][0]["comment"] == "The unique id of the market"
        assert result["comment"] == "Each row represents a market"

    def test_partitioned_table(self):
        sql = """
        CREATE TABLE IF NOT EXISTS sales.orders (
            ride_id  STRING  COMMENT 'Ride id',
            dt       STRING  COMMENT 'Date partition'
        )
        USING PARQUET
        PARTITIONED BY (dt)
        LOCATION 's3://bucket/path'
        COMMENT 'Rides';
        """
        result = _parse_create_table(sql, "sales")
        assert result["partition_column"] == "dt"

    def test_no_match(self):
        result = _parse_create_table("SELECT 1", "test")
        assert result is None


class TestParseSqlmeshModel:
    def test_basic_model(self):
        sql = """
        MODEL (
            name sales.open_hours,
            kind INCREMENTAL_BY_TIME_RANGE (
                time_column dt,
                batch_size 3
            ),
            start '2024-08-01',
            cron '@daily',
            grain (store_id, dt),
            storage_format PARQUET,
            columns (
                store_id STRING,
                hours FLOAT,
                dt STRING
            )
        );

        SELECT store_id, hours, dt
        FROM sales.stores n
        JOIN sales.shipments t ON n.store_id = t.store_id
        WHERE t.dt BETWEEN @start_ds AND @end_ds
        """
        result = _parse_sqlmesh_model(sql)
        assert result is not None
        assert result["name"] == "sales.open_hours"
        assert result["kind"] == "INCREMENTAL_BY_TIME_RANGE"
        assert result["grain"] == ["store_id", "dt"]
        assert result["cron"] == "@daily"
        assert len(result["source_tables"]) >= 1

    def test_no_model_block(self):
        result = _parse_sqlmesh_model("SELECT 1 FROM table")
        assert result is None


class TestSeedFromSchema:
    def test_seeds_domains(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            schema_dir = os.path.join(tmpdir, "schema")
            knowledge_dir = os.path.join(tmpdir, "knowledge")

            # Create a test schema file
            domain_dir = os.path.join(schema_dir, "test_domain")
            os.makedirs(domain_dir)

            with open(os.path.join(domain_dir, "dim_test.sql"), "w") as f:
                f.write("""
                CREATE TABLE IF NOT EXISTS test_domain.dim_test (
                    id STRING COMMENT 'Primary key',
                    name STRING COMMENT 'Name'
                )
                USING PARQUET
                LOCATION 's3://bucket/path'
                COMMENT 'Test table';
                """)

            count = seed_from_schema(schema_dir, knowledge_dir)
            assert count == 1
            assert os.path.exists(os.path.join(knowledge_dir, "domains", "test_domain.md"))

    def test_missing_dir(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            count = seed_from_schema("/nonexistent", tmpdir)
            assert count == 0
