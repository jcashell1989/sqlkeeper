"""Tests for ``sqlkeeper init`` project scaffolding, credential hygiene, and onboarding."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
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

    def test_handles_password_with_url_delimiters_and_preserves_query_encoding(self):
        dsn = (
            "postgresql://user:p#ss?w/rd@db.internal:5432/app"
            "?options=-c%20search_path%3Dpublic&application_name=sqlkeeper"
        )
        sanitized, redacted = sanitize_dsn_for_config(dsn)
        assert redacted is True
        for secret_part in ("p#ss", "w/rd", "p%23ss"):
            assert secret_part not in sanitized
        assert "${SQLKEEPER_DB_PASSWORD}" in sanitized
        assert "application_name=sqlkeeper" in sanitized
        # Query value stays percent-encoded as a valid SQLAlchemy URL
        assert "options=" in sanitized
        assert " " not in sanitized

    def test_redacts_encoded_odbc_connect_credentials(self):
        dsn = "mssql+pyodbc:///?odbc_connect=DRIVER%3D%7BODBC+Driver%7D%3BPWD%3Dsuper_secret_pw"
        sanitized, redacted = sanitize_dsn_for_config(dsn)
        assert redacted is True
        assert "super_secret_pw" not in sanitized
        assert "odbc_connect=${SQLKEEPER_DB_ODBC_CONNECT}" in sanitized

    def test_rejects_non_url_and_ambiguous_authority_dsns(self):
        with pytest.raises(ValueError, match="Cannot safely sanitize DSN"):
            sanitize_dsn_for_config("host=localhost dbname=prod password=secret_pw")

        with pytest.raises(ValueError, match="ambiguous delimiter"):
            sanitize_dsn_for_config("postgresql://user:p@ss#1@db.example.com:5432/app")

    def test_preserves_env_placeholders_and_local_file_dsns(self):
        env_dsn = "postgresql+psycopg://analyst:${PG_PASSWORD}@db.internal:5432/analytics"
        sanitized, redacted = sanitize_dsn_for_config(env_dsn)
        assert redacted is False
        assert sanitized == env_dsn

        sqlite_dsn = "sqlite:///analytics.db"
        sanitized_sq, redacted_sq = sanitize_dsn_for_config(sqlite_dsn)
        assert redacted_sq is False
        assert sanitized_sq == sqlite_dsn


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

        cfg = load_config(str(cfg_path))
        assert cfg.default_limit == 100
        assert cfg.max_limit == 10000
        assert cfg.filter_enforcement == "warn"
        assert cfg.require_approval is False

        assert "knowledge seed" in res.output
        assert "check" in res.output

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
                "postgresql+psycopg://analyst:top#secret?1/2@db.internal:5432/prod",
            ],
        )
        assert res.exit_code == 0, res.output
        assert "top#secret" not in res.output

        cfg_text = (target / "sqlkeeper.yaml").read_text()
        assert "top#secret" not in cfg_text
        assert "${SQLKEEPER_DB_PASSWORD}" in cfg_text
        assert "dialect: postgres" in cfg_text

        loaded = load_config(str(target / "sqlkeeper.yaml"))
        assert loaded.dialect == "postgres"
        assert "${SQLKEEPER_DB_PASSWORD}" in loaded.effective_dsn

    def test_init_rejects_unknown_dialect_and_non_url_dsn_before_writing(self, tmp_path):
        target = tmp_path / "bad_inputs"
        runner = CliRunner()

        bad_dialect = runner.invoke(cli, ["init", str(target), "--dialect", "not_a_dialect"])
        assert bad_dialect.exit_code == 1
        assert "Unknown SQL dialect" in bad_dialect.output
        assert not (target / "sqlkeeper.yaml").exists()

        bad_dsn = runner.invoke(
            cli, ["init", str(target), "--dsn", "host=localhost password=secret"]
        )
        assert bad_dsn.exit_code == 1
        assert "Cannot safely sanitize DSN" in bad_dsn.output
        assert not (target / "sqlkeeper.yaml").exists()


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

        assert (repo / "sqlkeeper.yaml").is_file()
        assert not (subdir / "sqlkeeper.yaml").exists()
        assert (repo / ".sqlkeeper" / "domains" / "sales.md").is_file()
        assert (repo / ".sqlkeeper" / "domains" / "finance.md").is_file()
        assert "1 domain(s)" in res.output
        assert "1 model(s)" in res.output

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

    def test_relative_knowledge_dir_works_from_subdirectory_and_with_explicit_config(
        self, tmp_path, monkeypatch
    ):
        proj = tmp_path / "rel_kb_proj"
        (proj / ".git").mkdir(parents=True)
        (proj / "schema" / "sales").mkdir(parents=True)
        subdir = proj / "services" / "worker"
        subdir.mkdir(parents=True)
        (proj / "schema" / "sales" / "orders.sql").write_text(
            "CREATE TABLE sales.orders (order_id BIGINT, order_date DATE) PARTITIONED BY (order_date);"
        )
        (proj / "sqlkeeper.yaml").write_text(
            "dialect: postgres\nfilter_enforcement: block\nknowledge_dir: custom_kb\n"
        )

        runner = CliRunner()
        init_res = runner.invoke(cli, ["init", str(proj)])
        assert init_res.exit_code == 0, init_res.output
        assert (proj / "custom_kb" / "domains" / "sales.md").is_file()

        # Running `check` from a nested subdirectory still enforces seeded guardrails
        monkeypatch.chdir(subdir)
        sub_check = runner.invoke(cli, ["check", "SELECT * FROM sales.orders", "--json"])
        assert sub_check.exit_code == 1
        assert "order_date" in json.loads(sub_check.output)["error"]

        # Running `check` from an unrelated directory via --config also enforces guardrails
        other = tmp_path / "unrelated"
        other.mkdir()
        monkeypatch.chdir(other)
        cfg_check = runner.invoke(
            cli,
            ["--config", str(proj / "sqlkeeper.yaml"), "check", "SELECT * FROM sales.orders", "--json"],
        )
        assert cfg_check.exit_code == 1
        assert "order_date" in json.loads(cfg_check.output)["error"]

        # Combining --config and PATH fails loudly instead of silently ignoring --config
        conflict = runner.invoke(
            cli, ["--config", str(proj / "sqlkeeper.yaml"), "init", str(other)]
        )
        assert conflict.exit_code == 1
        assert "Cannot specify both --config and PATH" in conflict.output

    def test_env_knowledge_dir_precedence_honored_by_init(self, tmp_path, monkeypatch):
        proj = tmp_path / "env_proj"
        proj.mkdir()
        env_kb = tmp_path / "env_kb"
        monkeypatch.setenv("SQLKEEPER_KNOWLEDGE_DIR", str(env_kb))

        runner = CliRunner()
        res = runner.invoke(cli, ["init", str(proj)])
        assert res.exit_code == 0, res.output
        assert (env_kb / "domains").is_dir()
        assert not (proj / ".sqlkeeper").exists()

    def test_repeat_run_preserves_config_human_notes_and_manual_catalog_columns(self, tmp_path):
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
        # First init on existing knowledge skips mutating existing dirs unless --seed is passed
        res_preserve = runner.invoke(cli, ["init", str(proj)])
        assert res_preserve.exit_code == 0, res_preserve.output
        assert custom_cfg.read_text() == custom_content
        assert note_path.read_text() == original_note
        assert not (custom_kb / "domains" / "sales.md").exists()

        # Explicit --seed creates the domain catalog while preserving config and human note
        res_seed = runner.invoke(cli, ["init", str(proj), "--seed"])
        assert res_seed.exit_code == 0, res_seed.output
        assert custom_cfg.read_text() == custom_content
        assert note_path.read_text() == original_note
        catalog_path = custom_kb / "domains" / "sales.md"
        assert catalog_path.is_file()

        # Add a manual column to frontmatter and custom markdown notes, then re-seed explicitly
        text = catalog_path.read_text()
        parts = text.split("---", 2)
        fm = yaml.safe_load(parts[1])
        fm["columns"]["sales.orders"].append("manual_business_col")
        catalog_path.write_text(
            f"---\n{yaml.safe_dump(fm, sort_keys=False)}---{parts[2]}\n## Team Notes\n\nCustom tribal context.\n"
        )

        # Repeat init (default) preserves everything untouched
        res_repeat = runner.invoke(cli, ["init", str(proj)])
        assert res_repeat.exit_code == 0, res_repeat.output
        assert "manual_business_col" in catalog_path.read_text()
        assert "Custom tribal context." in catalog_path.read_text()

        # Even explicit re-seed preserves manually added columns and notes
        res_reseed = runner.invoke(cli, ["init", str(proj), "--seed"])
        assert res_reseed.exit_code == 0, res_reseed.output
        updated_fm = yaml.safe_load(catalog_path.read_text().split("---", 2)[1])
        assert "manual_business_col" in updated_fm["columns"]["sales.orders"]
        assert "Custom tribal context." in catalog_path.read_text()

    def test_refuses_symlinks_escaping_project_and_sanitizes_malformed_yaml(
        self, tmp_path, monkeypatch
    ):
        outside = tmp_path / "outside"
        outside.mkdir()
        external_cfg = outside / "pwned.yaml"
        external_catalog = outside / "pwned_catalog.md"
        external_catalog.write_text("DO NOT MODIFY\n")

        # 1. Dangling sqlkeeper.yaml symlink is refused and does not create external file
        proj_a = tmp_path / "proj_symlink_cfg"
        proj_a.mkdir()
        (proj_a / "sqlkeeper.yaml").symlink_to(external_cfg)
        runner = CliRunner()
        res_a = runner.invoke(cli, ["init", str(proj_a)])
        assert res_a.exit_code == 1
        assert "symlink" in res_a.output.lower()
        assert not external_cfg.exists()

        # 2. Symlinked domain catalog is refused during seeding
        proj_b = tmp_path / "proj_symlink_catalog"
        (proj_b / "schema" / "sales").mkdir(parents=True)
        (proj_b / "schema" / "sales" / "orders.sql").write_text("CREATE TABLE sales.orders (id INT);")
        (proj_b / ".sqlkeeper" / "domains").mkdir(parents=True)
        (proj_b / ".sqlkeeper" / "domains" / "sales.md").symlink_to(external_catalog)
        res_b = runner.invoke(cli, ["init", str(proj_b), "--seed"])
        assert res_b.exit_code == 1
        assert external_catalog.read_text() == "DO NOT MODIFY\n"

        # 3. Malformed existing sqlkeeper.yaml produces concise CLI error without leaking secrets
        proj_c = tmp_path / "proj_bad_yaml"
        proj_c.mkdir()
        (proj_c / "sqlkeeper.yaml").write_text("dsn: [unclosed_secret_value_XYZ999\n")
        monkeypatch.chdir(proj_c)
        res_c = runner.invoke(cli, ["init"])
        assert res_c.exit_code == 1
        assert "Invalid YAML" in res_c.output
        assert "unclosed_secret_value_XYZ999" not in res_c.output

        # 4. Malformed dbt YAML containing a secret does not leak source text to output
        proj_d = tmp_path / "proj_bad_dbt"
        (proj_d / "dbt" / "models").mkdir(parents=True)
        (proj_d / "dbt" / "dbt_project.yml").write_text("name: demo\n")
        (proj_d / "dbt" / "models" / "bad.yml").write_text(
            "models:\n  - name: [secret_dbt_token_ABC777\n"
        )
        res_d = runner.invoke(cli, ["init", str(proj_d)])
        assert res_d.exit_code == 0, res_d.output
        assert "secret_dbt_token_ABC777" not in res_d.output

    def test_schemas_and_root_sqlmesh_models_work_in_both_init_and_knowledge_seed(
        self, tmp_path, monkeypatch
    ):
        proj = tmp_path / "alt_layout"
        (proj / "schemas" / "sales").mkdir(parents=True)
        (proj / "models" / "sales").mkdir(parents=True)
        (proj / "config.yaml").write_text("gateways:\n  local: {}\n")
        (proj / "schemas" / "sales" / "orders.sql").write_text(
            "CREATE TABLE sales.orders (order_id BIGINT);"
        )
        (proj / "models" / "sales" / "daily.sql").write_text(
            "MODEL (name sales.daily_orders, kind FULL, columns (cnt BIGINT));\n"
            "SELECT count(*) AS cnt FROM sales.orders"
        )

        monkeypatch.chdir(proj)
        runner = CliRunner()
        init_res = runner.invoke(cli, ["init"])
        assert init_res.exit_code == 0, init_res.output
        assert "1 domain(s)" in init_res.output
        assert "1 model(s)" in init_res.output

        # Recommended `sqlkeeper knowledge seed` also detects schemas/ and root models/
        seed_res = runner.invoke(cli, ["knowledge", "seed"])
        assert seed_res.exit_code == 0, seed_res.output
        assert "1 domains" in seed_res.output
        assert "1 models" in seed_res.output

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
