"""Tests for ``sqlkeeper init`` project scaffolding and onboarding."""

from __future__ import annotations

import json
from pathlib import Path

import yaml
from click.testing import CliRunner

from sqlkeeper.cli import cli
from sqlkeeper.config import load_config
from sqlkeeper.init import sanitize_dsn_for_config
from sqlkeeper.knowledge.store import KnowledgeStore


class TestSanitizeDsn:
    def test_replaces_inline_password_and_sensitive_query_params(self):
        dsn = (
            "postgresql+psycopg://analyst:s3cr3t!@db.internal:5432/warehouse"
            "?sslmode=require&token=tok_live_999&password=rawpw"
        )
        sanitized, redacted = sanitize_dsn_for_config(dsn)
        assert redacted is True
        assert "s3cr3t!" not in sanitized
        assert "tok_live_999" not in sanitized
        assert "rawpw" not in sanitized
        assert "${SQLKEEPER_DB_PASSWORD}" in sanitized
        assert "token=${SQLKEEPER_DB_TOKEN}" in sanitized
        assert "sslmode=require" in sanitized

    def test_preserves_env_placeholders_and_local_file_dsns(self):
        env_dsn = "postgresql+psycopg://analyst:${PG_PASSWORD}@db.internal:5432/analytics"
        sanitized, redacted = sanitize_dsn_for_config(env_dsn)
        assert redacted is False
        assert sanitized == env_dsn

        sqlite_dsn = "sqlite:///analytics.db"
        sanitized_sq, redacted_sq = sanitize_dsn_for_config(sqlite_dsn)
        assert redacted_sq is False
        assert sanitized_sq == sqlite_dsn

    def test_handles_at_sign_inside_password(self):
        dsn = "postgresql://user:p@ssw0rd@db.example.com:5432/app"
        sanitized, redacted = sanitize_dsn_for_config(dsn)
        assert redacted is True
        assert "p@ssw0rd" not in sanitized
        assert sanitized == "postgresql://user:${SQLKEEPER_DB_PASSWORD}@db.example.com:5432/app"


class TestSqlkeeperInitEmptyDirectory:
    def test_init_in_empty_directory_creates_valid_config_and_knowledge_dirs(
        self, tmp_path, monkeypatch
    ):
        empty_dir = tmp_path / "fresh_project"
        empty_dir.mkdir()
        monkeypatch.chdir(empty_dir)

        runner = CliRunner()
        res = runner.invoke(cli, ["init"])
        assert res.exit_code == 0, res.output

        cfg_path = empty_dir / "sqlkeeper.yaml"
        kdir = empty_dir / ".sqlkeeper"
        assert cfg_path.is_file()
        assert (kdir / "domains").is_dir()
        assert (kdir / "_staging").is_dir()
        assert (kdir / "_validation").is_dir()

        # Generated config loads cleanly and contains no literal credentials
        cfg = load_config(str(cfg_path))
        assert cfg.default_limit == 100
        assert cfg.max_limit == 10000
        assert cfg.filter_enforcement == "warn"
        assert cfg.require_approval is False

        # Output explains how to seed and check the project
        assert "knowledge seed" in res.output
        assert "sqlkeeper" in res.output
        assert "check" in res.output

        # Immediate offline check works in the initialized directory
        check_res = runner.invoke(cli, ["check", "SELECT 1", "--json"])
        assert check_res.exit_code == 0, check_res.output
        payload = json.loads(check_res.output)
        assert payload["ok"] is True

    def test_init_with_dsn_strips_credentials_and_infers_dialect(self, tmp_path):
        target = tmp_path / "pg_project"
        runner = CliRunner()
        res = runner.invoke(
            cli,
            [
                "init",
                str(target),
                "--dsn",
                "postgresql+psycopg://analyst:topsecret123@db.internal:5432/prod",
            ],
        )
        assert res.exit_code == 0, res.output
        assert "topsecret123" not in res.output

        cfg_text = (target / "sqlkeeper.yaml").read_text()
        assert "topsecret123" not in cfg_text
        assert "${SQLKEEPER_DB_PASSWORD}" in cfg_text
        assert "dialect: postgres" in cfg_text

        loaded = load_config(str(target / "sqlkeeper.yaml"))
        assert loaded.dialect == "postgres"
        assert "${SQLKEEPER_DB_PASSWORD}" in loaded.effective_dsn


class TestSqlkeeperInitExistingProject:
    def test_init_from_subdirectory_targets_git_root_and_auto_seeds_sources(
        self, tmp_path, monkeypatch
    ):
        repo = tmp_path / "analytics_repo"
        (repo / ".git").mkdir(parents=True)
        (repo / "schema" / "sales").mkdir(parents=True)
        (repo / "dbt" / "models" / "finance").mkdir(parents=True)
        (repo / "sqlmesh" / "models" / "sales").mkdir(parents=True)
        subdir = repo / "notebooks" / "adhoc"
        subdir.mkdir(parents=True)

        (repo / "schema" / "sales" / "orders.sql").write_text(
            "CREATE TABLE sales.orders (order_id BIGINT, amount DOUBLE, order_date DATE) "
            "PARTITIONED BY (order_date);"
        )
        (repo / "dbt" / "dbt_project.yml").write_text("name: finance_dbt\nversion: 1.0.0\n")
        (repo / "dbt" / "models" / "finance" / "schema.yml").write_text(
            """
            version: 2
            models:
              - name: invoices
                config:
                  schema: finance
                columns:
                  - name: invoice_id
                  - name: amount_cents
            """
        )
        (repo / "sqlmesh" / "models" / "sales" / "daily.sql").write_text(
            """
            MODEL (name sales.daily_orders, kind FULL, columns (order_date DATE, cnt BIGINT));
            SELECT order_date, count(*) AS cnt FROM sales.orders GROUP BY order_date
            """
        )

        monkeypatch.chdir(subdir)
        runner = CliRunner()
        res = runner.invoke(cli, ["init", "--dialect", "postgres"])
        assert res.exit_code == 0, res.output

        # Scaffolded at git root, not nested subdirectory
        assert (repo / "sqlkeeper.yaml").is_file()
        assert not (subdir / "sqlkeeper.yaml").exists()
        assert (repo / ".sqlkeeper" / "domains" / "sales.md").is_file()
        assert (repo / ".sqlkeeper" / "domains" / "finance.md").is_file()
        assert "1 domain(s)" in res.output
        assert "1 model(s)" in res.output

        # Seeded partition rule is immediately active for `sqlkeeper check`
        strict_fail = runner.invoke(
            cli,
            ["check", "SELECT * FROM sales.orders", "--strict", "--json"],
        )
        assert strict_fail.exit_code == 1
        fail_payload = json.loads(strict_fail.output)
        assert any("order_date" in w for w in fail_payload["warnings"])

        strict_ok = runner.invoke(
            cli,
            [
                "check",
                "SELECT * FROM sales.orders WHERE order_date = '2026-03-01'",
                "--strict",
                "--json",
            ],
        )
        assert strict_ok.exit_code == 0, strict_ok.output

    def test_repeat_run_preserves_existing_config_and_human_knowledge(self, tmp_path):
        proj = tmp_path / "existing_proj"
        (proj / "schema" / "sales").mkdir(parents=True)
        (proj / "schema" / "sales" / "orders.sql").write_text(
            "CREATE TABLE sales.orders (order_id BIGINT, order_date DATE) PARTITIONED BY (order_date);"
        )

        custom_cfg = proj / "sqlkeeper.yaml"
        custom_content = (
            "# Team customized config\n"
            "dialect: duckdb\n"
            "default_limit: 42\n"
            "filter_enforcement: block\n"
            "knowledge_dir: custom_kb\n"
        )
        custom_cfg.write_text(custom_content)

        custom_kb = proj / "custom_kb"
        store = KnowledgeStore(str(custom_kb))
        note_path = Path(
            store.save_active(
                "gotcha",
                "sales",
                "Revenue recognition date",
                "Always use paid_at for monthly revenue.",
                tables=["sales.orders"],
            )
        )
        original_note = note_path.read_text()

        runner = CliRunner()
        res = runner.invoke(cli, ["init", str(proj), "--dialect", "postgres"])
        assert res.exit_code == 0, res.output
        assert "preserved" in res.output

        # Existing sqlkeeper.yaml is completely untouched
        assert custom_cfg.read_text() == custom_content
        # Existing human-authored knowledge file is completely untouched
        assert note_path.read_text() == original_note
        # Seeder still populated domain catalog inside the configured custom_kb
        assert (custom_kb / "domains" / "sales.md").is_file()
        assert not (proj / ".sqlkeeper").exists()

        # Repeat init run stays idempotent and preserves seeded + human files
        catalog_text = (custom_kb / "domains" / "sales.md").read_text()
        (custom_kb / "domains" / "sales.md").write_text(
            catalog_text + "\n## Team Notes\n\nCustom tribal context.\n"
        )
        res2 = runner.invoke(cli, ["init", str(proj)])
        assert res2.exit_code == 0, res2.output
        assert "Custom tribal context." in (custom_kb / "domains" / "sales.md").read_text()
        assert custom_cfg.read_text() == custom_content

    def test_no_seed_skips_auto_seeding_and_invalid_explicit_dir_fails(self, tmp_path):
        proj = tmp_path / "no_seed_proj"
        (proj / "schema" / "sales").mkdir(parents=True)
        (proj / "schema" / "sales" / "orders.sql").write_text(
            "CREATE TABLE sales.orders (order_id BIGINT);"
        )

        runner = CliRunner()
        res = runner.invoke(cli, ["init", str(proj), "--no-seed"])
        assert res.exit_code == 0, res.output
        assert (proj / "sqlkeeper.yaml").is_file()
        assert not (proj / ".sqlkeeper" / "domains" / "sales.md").exists()
        assert "--no-seed" in res.output

        bad_res = runner.invoke(
            cli, ["init", str(proj), "--schema-dir", str(tmp_path / "does_not_exist")]
        )
        assert bad_res.exit_code == 1
        assert "does not exist" in bad_res.output

    def test_generated_yaml_parses_cleanly_with_yaml_safe_load(self, tmp_path):
        proj = tmp_path / "yaml_check"
        runner = CliRunner()
        res = runner.invoke(
            cli, ["init", str(proj), "--dialect", "trino", "--dsn", "sqlite:///local.db"]
        )
        assert res.exit_code == 0, res.output
        parsed = yaml.safe_load((proj / "sqlkeeper.yaml").read_text())
        assert isinstance(parsed, dict)
        assert parsed["dialect"] == "trino"
        assert parsed["dsn"] == "sqlite:///local.db"
        assert parsed["default_limit"] == 100
        assert parsed["max_limit"] == 10000
