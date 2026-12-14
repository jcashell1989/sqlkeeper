"""Tests for CLI commands (--config, --dialect, --dsn, check, seed, serve, query, validate)."""

from __future__ import annotations

import json
import sqlite3
from unittest.mock import patch

import yaml
from click.testing import CliRunner

from sqlkeeper.cli import cli
from sqlkeeper.knowledge.store import KnowledgeStore


def _make_sqlite_db(tmp_path):
    db_path = tmp_path / "cli_demo.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE orders (order_id INTEGER PRIMARY KEY, amount REAL, order_date TEXT);
        INSERT INTO orders VALUES (1, 42.5, '2026-03-01'), (2, 100.0, '2026-03-02');
        """
    )
    conn.commit()
    conn.close()
    return f"sqlite:///{db_path}"


class TestCliServeConfigWiring:
    def test_serve_passes_loaded_config_and_flags_to_run_server(self, tmp_path):
        cfg_path = tmp_path / "custom.yaml"
        cfg_path.write_text(
            yaml.safe_dump(
                {
                    "dialect": "postgres",
                    "require_approval": True,
                    "default_limit": 25,
                    "knowledge_dir": str(tmp_path / "k"),
                }
            )
        )
        runner = CliRunner()
        with patch("sqlkeeper.mcp_server.run_server") as mock_run:
            res = runner.invoke(
                cli,
                [
                    "--config",
                    str(cfg_path),
                    "--dsn",
                    "sqlite:///:memory:",
                    "--dialect",
                    "sqlite",
                    "serve",
                ],
            )
            assert res.exit_code == 0, res.output
            mock_run.assert_called_once()
            passed_cfg = mock_run.call_args[0][0]
            assert passed_cfg.require_approval is True
            assert passed_cfg.default_limit == 25
            assert passed_cfg.dialect == "sqlite"
            assert passed_cfg.effective_dsn == "sqlite:///:memory:"


class TestCliCheckCommand:
    def test_check_valid_blocked_and_strict_json(self, tmp_path):
        kdir = tmp_path / "knowledge"
        store = KnowledgeStore(str(kdir))
        store.save_active(
            "gotcha",
            "sales",
            "Orders Partition",
            "Partitioned by order_date.",
            tables=["sales.orders"],
            partition_by=["order_date"],
        )

        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text(
            yaml.safe_dump({"dialect": "postgres", "knowledge_dir": str(kdir), "max_limit": 500})
        )
        runner = CliRunner()

        # 1. Valid filtered query -> exit 0
        ok_res = runner.invoke(
            cli,
            [
                "--config",
                str(cfg_path),
                "check",
                "SELECT * FROM sales.orders WHERE order_date = '2026-03-01' LIMIT 5000",
                "--json",
            ],
        )
        assert ok_res.exit_code == 0, ok_res.output
        payload = json.loads(ok_res.output)
        assert payload["ok"] is True
        assert "LIMIT 500" in payload["sql_rewritten"].upper()
        assert payload["warnings"] == []

        # 2. Unfiltered partitioned query with --strict -> exit 1
        strict_res = runner.invoke(
            cli,
            [
                "--config",
                str(cfg_path),
                "check",
                "SELECT * FROM sales.orders",
                "--strict",
                "--json",
            ],
        )
        assert strict_res.exit_code == 1
        strict_payload = json.loads(strict_res.output)
        assert strict_payload["ok"] is False
        assert any("order_date" in w for w in strict_payload["warnings"])

        # 3. Blocked mutating SQL -> exit 1
        bad_res = runner.invoke(
            cli,
            ["--config", str(cfg_path), "check", "DROP TABLE sales.orders"],
        )
        assert bad_res.exit_code == 1
        assert "BLOCKED" in bad_res.output

    def test_check_blocking_filter_enforcement_human_and_json(self, tmp_path):
        kdir = tmp_path / "knowledge"
        store = KnowledgeStore(str(kdir))
        store.save_active(
            "gotcha",
            "sales",
            "Orders Guardrails",
            "Require tenant_id and order_date.",
            tables=["sales.orders"],
            partition_by=["order_date"],
            required_filters=["tenant_id"],
        )

        cfg_path = tmp_path / "cfg_block.yaml"
        cfg_path.write_text(
            yaml.safe_dump(
                {
                    "dialect": "postgres",
                    "knowledge_dir": str(kdir),
                    "filter_enforcement": "block",
                }
            )
        )
        runner = CliRunner()

        # Blocking mode rejects missing filters even WITHOUT --strict (JSON)
        json_res = runner.invoke(
            cli,
            [
                "--config",
                str(cfg_path),
                "check",
                "SELECT * FROM sales.orders WHERE order_date = '2026-03-01'",
                "--json",
            ],
        )
        assert json_res.exit_code == 1
        payload = json.loads(json_res.output)
        assert payload["ok"] is False
        assert payload["filter_enforcement"] == "block"
        assert "sales.orders" in payload["error"]
        assert "tenant_id" in payload["error"]
        assert len(payload["filter_violations"]) == 1
        assert payload["filter_violations"][0]["table"] == "sales.orders"
        assert payload["filter_violations"][0]["column"] == "tenant_id"
        assert payload["filter_violations"][0]["action"] == "block"

        # Blocking mode rejects in human-readable mode and names table + column
        human_res = runner.invoke(
            cli,
            ["--config", str(cfg_path), "check", "SELECT * FROM sales.orders"],
        )
        assert human_res.exit_code == 1
        assert "BLOCKED:" in human_res.output
        assert "sales.orders" in human_res.output
        assert "tenant_id" in human_res.output

        # Filtered query passes cleanly
        ok_res = runner.invoke(
            cli,
            [
                "--config",
                str(cfg_path),
                "check",
                "SELECT * FROM sales.orders WHERE order_date = '2026-03-01' AND tenant_id = 7",
            ],
        )
        assert ok_res.exit_code == 0, ok_res.output
        assert "VALID" in ok_res.output


class TestCliSeedValidateAndQuery:
    def test_knowledge_seed_flags_and_offline_validate(self, tmp_path):
        schema_dir = tmp_path / "ddl" / "sales"
        dbt_dir = tmp_path / "dbt" / "models" / "finance"
        sqlmesh_dir = tmp_path / "sm" / "models" / "sales"
        schema_dir.mkdir(parents=True)
        dbt_dir.mkdir(parents=True)
        sqlmesh_dir.mkdir(parents=True)

        (schema_dir / "orders.sql").write_text(
            "CREATE TABLE sales.orders (order_id BIGINT, amount DOUBLE, order_date DATE) PARTITIONED BY (order_date);"
        )
        (dbt_dir / "schema.yml").write_text(
            """
            version: 2
            models:
              - name: invoices
                config:
                  schema: finance
                columns:
                  - name: invoice_id
                  - name: total
            """
        )
        (sqlmesh_dir / "daily.sql").write_text(
            """
            MODEL (name sales.daily_orders, kind FULL, columns (order_date DATE, cnt BIGINT));
            SELECT order_date, count(*) AS cnt FROM sales.orders GROUP BY order_date
            """
        )

        kdir = tmp_path / "knowledge"
        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text(yaml.safe_dump({"knowledge_dir": str(kdir)}))

        runner = CliRunner()
        seed_res = runner.invoke(
            cli,
            [
                "--config",
                str(cfg_path),
                "knowledge",
                "seed",
                "--schema-dir",
                str(tmp_path / "ddl"),
                "--dbt-dir",
                str(tmp_path / "dbt"),
                "--sqlmesh-dir",
                str(tmp_path / "sm" / "models"),
            ],
        )
        assert seed_res.exit_code == 0, seed_res.output
        assert "1 domains" in seed_res.output
        assert "1 models" in seed_res.output

        # Add a broken entry and verify offline validate --fail-on-issues catches it
        store = KnowledgeStore(str(kdir))
        store.save_active(
            "gotcha",
            "sales",
            "Bad Column Note",
            "Refers to missing column.",
            tables=["sales.orders"],
            columns=["nonexistent_col"],
        )

        val_res = runner.invoke(
            cli,
            [
                "--config",
                str(cfg_path),
                "knowledge",
                "validate",
                "--offline",
                "--fail-on-issues",
            ],
        )
        assert val_res.exit_code == 1
        assert "Broken:" in val_res.output

    def test_query_schema_and_discover_against_sqlite(self, tmp_path):
        dsn = _make_sqlite_db(tmp_path)
        kdir = tmp_path / "k"
        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text(yaml.safe_dump({"knowledge_dir": str(kdir)}))
        runner = CliRunner()

        q_res = runner.invoke(
            cli,
            [
                "--config",
                str(cfg_path),
                "--dsn",
                dsn,
                "query",
                "SELECT order_id, amount FROM orders ORDER BY order_id",
            ],
        )
        assert q_res.exit_code == 0, q_res.output
        assert "42.5" in q_res.output

        s_res = runner.invoke(
            cli, ["--config", str(cfg_path), "--dsn", dsn, "schema", "orders"]
        )
        assert s_res.exit_code == 0, s_res.output
        assert "order_id" in s_res.output

        d_res = runner.invoke(
            cli, ["--config", str(cfg_path), "--dsn", dsn, "discover", "find orders"]
        )
        assert d_res.exit_code == 0, d_res.output
        assert "orders" in d_res.output

    def test_knowledge_cli_staging_approve_and_reject(self, tmp_path):
        kdir = tmp_path / "k"
        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text(yaml.safe_dump({"knowledge_dir": str(kdir)}))
        store = KnowledgeStore(str(kdir))
        p1 = store.propose("gotcha", "sales", "Keep Me", "Good note", ["orders"])
        p2 = store.propose("gotcha", "sales", "Drop Me", "Bad note", ["orders"])

        runner = CliRunner()
        list_staged = runner.invoke(
            cli, ["--config", str(cfg_path), "knowledge", "list", "--staged"]
        )
        assert list_staged.exit_code == 0
        assert "Keep Me" in list_staged.output

        rej = runner.invoke(cli, ["--config", str(cfg_path), "knowledge", "reject", p2])
        assert rej.exit_code == 0

        app = runner.invoke(cli, ["--config", str(cfg_path), "knowledge", "approve", p1])
        assert app.exit_code == 0

        get_k = runner.invoke(cli, ["--config", str(cfg_path), "get-knowledge", "Keep Me"])
        assert get_k.exit_code == 0
        assert "Keep Me" in get_k.output

    def test_knowledge_seed_from_db_cli_dry_run_filters_and_error(self, tmp_path):
        dsn = _make_sqlite_db(tmp_path)
        kdir = tmp_path / "k_live"
        cfg_path = tmp_path / "cfg.yaml"
        cfg_path.write_text(yaml.safe_dump({"knowledge_dir": str(kdir)}))
        runner = CliRunner()

        # Missing backend fails cleanly with exit 1
        no_backend = runner.invoke(
            cli, ["--config", str(cfg_path), "knowledge", "seed", "--from-db"]
        )
        assert no_backend.exit_code == 1
        assert "No backend configured" in no_backend.output

        # Dry-run previews without writing files
        dry_res = runner.invoke(
            cli,
            [
                "--config",
                str(cfg_path),
                "--dsn",
                dsn,
                "knowledge",
                "seed",
                "--from-db",
                "--include",
                "ord*",
                "--dry-run",
            ],
        )
        assert dry_res.exit_code == 0, dry_res.output
        assert "Dry run" in dry_res.output
        assert "1 tables" in dry_res.output
        assert not (kdir / "domains" / "default.md").exists()

        # Dry-run without --from-db or combined with local source flags fails before writing
        dry_no_db = runner.invoke(
            cli, ["--config", str(cfg_path), "knowledge", "seed", "--dry-run"]
        )
        assert dry_no_db.exit_code != 0
        assert "--from-db" in dry_no_db.output
        assert not (kdir / "domains").exists()

        schema_dir = tmp_path / "ddl"
        schema_dir.mkdir()
        (schema_dir / "orders.sql").write_text("CREATE TABLE sales.orders (id INT);")
        dry_mixed = runner.invoke(
            cli,
            [
                "--config",
                str(cfg_path),
                "--dsn",
                dsn,
                "knowledge",
                "seed",
                "--from-db",
                "--dry-run",
                "--schema-dir",
                str(schema_dir),
            ],
        )
        assert dry_mixed.exit_code != 0
        assert "cannot be combined" in dry_mixed.output
        assert not (kdir / "domains").exists()

        # Real seed writes catalog
        live_res = runner.invoke(
            cli,
            [
                "--config",
                str(cfg_path),
                "--dsn",
                dsn,
                "knowledge",
                "seed",
                "--from-db",
            ],
        )
        assert live_res.exit_code == 0, live_res.output
        assert "1 tables" in live_res.output
        assert (kdir / "domains" / "default.md").exists()
