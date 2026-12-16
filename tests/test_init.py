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

    def test_round2_regressions_dsn_symlinks_yaml_aliases_column_rename_env_dialect_and_next_steps(
        self, tmp_path, monkeypatch
    ):
        runner = CliRunner()

        # 1. Unescaped '@' variants (slash, question mark, colon) rejected without leaking secret
        for bad_dsn in (
            "postgresql://user:p@ss/secret_slash_XYZ@db.internal:5432/app",
            "postgresql://user:p@ss?secret_q_XYZ@db.internal:5432/app",
            "postgresql://user:p@ss:secret_colon_XYZ@db.internal:5432/app",
        ):
            target = tmp_path / f"bad_dsn_{abs(hash(bad_dsn))}"
            res = runner.invoke(cli, ["init", str(target), "--dsn", bad_dsn])
            assert res.exit_code == 1
            assert "secret_" not in res.output
            assert not (target / "sqlkeeper.yaml").exists()

        # 2. Symlinked custom knowledge_dir in YAML and symlinked domains in knowledge seed are refused
        outside = tmp_path / "outside_dir"
        outside.mkdir()
        proj_sym_kdir = tmp_path / "proj_sym_kdir"
        proj_sym_kdir.mkdir()
        (proj_sym_kdir / "link_kb").symlink_to(outside)
        (proj_sym_kdir / "sqlkeeper.yaml").write_text("knowledge_dir: link_kb\n")
        res_sym_kdir = runner.invoke(cli, ["init", str(proj_sym_kdir)])
        assert res_sym_kdir.exit_code == 1
        assert "symlink" in res_sym_kdir.output.lower()
        assert list(outside.iterdir()) == []

        proj_sym_dom = tmp_path / "proj_sym_dom"
        (proj_sym_dom / "schema" / "sales").mkdir(parents=True)
        (proj_sym_dom / "schema" / "sales" / "orders.sql").write_text(
            "CREATE TABLE sales.orders (id INT);"
        )
        (proj_sym_dom / ".sqlkeeper").mkdir(parents=True)
        (proj_sym_dom / ".sqlkeeper" / "domains").symlink_to(outside)
        res_sym_seed = runner.invoke(
            cli, ["--config", str(proj_sym_dom / "sqlkeeper.yaml"), "knowledge", "seed"]
        )
        assert res_sym_seed.exit_code == 1
        assert "symlink" in res_sym_seed.output.lower()
        assert list(outside.iterdir()) == []

        # 3. Undefined YAML alias containing a secret marker does not leak in config or dbt errors
        proj_alias = tmp_path / "proj_alias"
        proj_alias.mkdir()
        (proj_alias / "sqlkeeper.yaml").write_text("dsn: *synthetic_secret_alias_999\n")
        res_alias = runner.invoke(cli, ["init", str(proj_alias)])
        assert res_alias.exit_code == 1
        assert "synthetic_secret_alias_999" not in res_alias.output

        proj_dbt_alias = tmp_path / "proj_dbt_alias"
        (proj_dbt_alias / "dbt" / "models").mkdir(parents=True)
        (proj_dbt_alias / "dbt" / "dbt_project.yml").write_text("name: demo\n")
        (proj_dbt_alias / "dbt" / "models" / "m.yml").write_text(
            "models:\n  - name: *dbt_secret_alias_888\n"
        )
        res_dbt_alias = runner.invoke(cli, ["init", str(proj_dbt_alias)])
        assert res_dbt_alias.exit_code == 0, res_dbt_alias.output
        assert "dbt_secret_alias_888" not in res_dbt_alias.output

        # 4. Renamed DDL column is replaced in frontmatter while manual column is preserved
        proj_col = tmp_path / "proj_col_rename"
        (proj_col / "schema" / "sales").mkdir(parents=True)
        ddl_file = proj_col / "schema" / "sales" / "orders.sql"
        ddl_file.write_text("CREATE TABLE sales.orders (order_id BIGINT, old_col TEXT);")
        assert runner.invoke(cli, ["init", str(proj_col)]).exit_code == 0
        cat_file = proj_col / ".sqlkeeper" / "domains" / "sales.md"
        parts = cat_file.read_text().split("---", 2)
        fm = yaml.safe_load(parts[1])
        fm["columns"]["sales.orders"].append("manual_col")
        cat_file.write_text(f"---\n{yaml.safe_dump(fm, sort_keys=False)}---{parts[2]}")

        ddl_file.write_text("CREATE TABLE sales.orders (order_id BIGINT, new_col TEXT);")
        assert runner.invoke(cli, ["init", str(proj_col), "--seed"]).exit_code == 0
        updated_fm = yaml.safe_load(cat_file.read_text().split("---", 2)[1])
        assert updated_fm["columns"]["sales.orders"] == ["order_id", "new_col", "manual_col"]

        # 5. Invalid SQLKEEPER_DIALECT env var and list-valued YAML dialect fail cleanly before writing
        proj_env_d = tmp_path / "proj_env_dialect"
        monkeypatch.setenv("SQLKEEPER_DIALECT", "totally_bogus")
        res_env_d = runner.invoke(cli, ["init", str(proj_env_d)])
        monkeypatch.delenv("SQLKEEPER_DIALECT", raising=False)
        assert res_env_d.exit_code == 1
        assert "Unknown SQL dialect" in res_env_d.output
        assert not proj_env_d.exists()

        proj_list_d = tmp_path / "proj_list_dialect"
        proj_list_d.mkdir()
        (proj_list_d / "sqlkeeper.yaml").write_text("dialect:\n  - postgres\n")
        res_list_d = runner.invoke(cli, ["init", str(proj_list_d)])
        assert res_list_d.exit_code == 1
        assert "dialect must be a string" in res_list_d.output

        # 6. `sqlkeeper init PATH` from another cwd prints `--config <target>` in next steps
        caller = tmp_path / "caller_dir"
        caller.mkdir()
        target_p = tmp_path / "sub_target"
        monkeypatch.chdir(caller)
        res_next = runner.invoke(cli, ["init", str(target_p)])
        assert res_next.exit_code == 0, res_next.output
        assert f"--config {target_p / 'sqlkeeper.yaml'}" in res_next.output

    def test_round3_regressions_symlinks_int_tag_hash_comment_falsy_dialect_and_quoted_paths(
        self, tmp_path, monkeypatch
    ):
        import shlex

        runner = CliRunner()
        outside = tmp_path / "outside_r3"
        outside.mkdir()

        # 1. `knowledge seed` rejects YAML symlinked knowledge_dir AND nested symlink in env path
        proj_yaml_sym = tmp_path / "proj_yaml_sym_seed"
        (proj_yaml_sym / "schema" / "sales").mkdir(parents=True)
        (proj_yaml_sym / "schema" / "sales" / "orders.sql").write_text(
            "CREATE TABLE sales.orders (id INT);"
        )
        (proj_yaml_sym / "link_kb").symlink_to(outside)
        (proj_yaml_sym / "sqlkeeper.yaml").write_text("knowledge_dir: link_kb\n")
        res_yaml_seed = runner.invoke(
            cli, ["--config", str(proj_yaml_sym / "sqlkeeper.yaml"), "knowledge", "seed"]
        )
        assert res_yaml_seed.exit_code == 1
        assert "symlink" in res_yaml_seed.output.lower()
        assert list(outside.iterdir()) == []

        nested_env = tmp_path / "proj_env_nested_sym"
        nested_env.mkdir()
        (nested_env / "mid_link").symlink_to(outside)
        monkeypatch.setenv("SQLKEEPER_KNOWLEDGE_DIR", str(nested_env / "mid_link" / "nested_kb"))
        res_env_sym = runner.invoke(cli, ["init", str(nested_env)])
        monkeypatch.delenv("SQLKEEPER_KNOWLEDGE_DIR", raising=False)
        assert res_env_sym.exit_code == 1
        assert "symlink" in res_env_sym.output.lower()
        assert not (nested_env / "sqlkeeper.yaml").exists()

        # 2. Invalid !!int scalar containing a secret does not leak in config or dbt YAML
        proj_int_cfg = tmp_path / "proj_int_cfg"
        proj_int_cfg.mkdir()
        (proj_int_cfg / "sqlkeeper.yaml").write_text("default_limit: !!int secret_int_val_777\n")
        res_int_cfg = runner.invoke(cli, ["init", str(proj_int_cfg)])
        assert res_int_cfg.exit_code == 1
        assert "secret_int_val_777" not in res_int_cfg.output

        proj_int_dbt = tmp_path / "proj_int_dbt"
        (proj_int_dbt / "dbt" / "models").mkdir(parents=True)
        (proj_int_dbt / "dbt" / "dbt_project.yml").write_text("name: demo\n")
        (proj_int_dbt / "dbt" / "models" / "m.yml").write_text(
            "models:\n  - name: !!int dbt_secret_int_888\n"
        )
        res_int_dbt = runner.invoke(cli, ["init", str(proj_int_dbt)])
        assert res_int_dbt.exit_code == 0, res_int_dbt.output
        assert "dbt_secret_int_888" not in res_int_dbt.output

        # 3. Table with COMMENT '# Orders' still replaces renamed generated column on re-seed,
        #    and removing all declared columns removes stale generated columns
        proj_hash = tmp_path / "proj_hash_comment"
        (proj_hash / "schema" / "sales").mkdir(parents=True)
        ddl = proj_hash / "schema" / "sales" / "orders.sql"
        ddl.write_text(
            "CREATE TABLE sales.orders (order_id BIGINT, old_col TEXT) COMMENT '# Orders';"
        )
        assert runner.invoke(cli, ["init", str(proj_hash)]).exit_code == 0
        cat = proj_hash / ".sqlkeeper" / "domains" / "sales.md"
        ddl.write_text(
            "CREATE TABLE sales.orders (order_id BIGINT, new_col TEXT) COMMENT '# Orders';"
        )
        assert runner.invoke(cli, ["init", str(proj_hash), "--seed"]).exit_code == 0
        fm1 = yaml.safe_load(cat.read_text().split("---", 2)[1])
        assert fm1["columns"]["sales.orders"] == ["order_id", "new_col"]

        ddl.write_text("CREATE TABLE sales.orders () COMMENT '# Orders';")
        assert runner.invoke(cli, ["init", str(proj_hash), "--seed"]).exit_code == 0
        fm2 = yaml.safe_load(cat.read_text().split("---", 2)[1])
        assert "sales.orders" not in (fm2.get("columns") or {})

        # 4. Falsy non-string dialects (false, 0, [], {}) are rejected, and symlinked catalog
        #    during --seed fails BEFORE creating sqlkeeper.yaml
        for raw_dialect in ("false", "0", "[]", "{}"):
            proj_falsy = tmp_path / f"proj_falsy_{abs(hash(raw_dialect))}"
            proj_falsy.mkdir()
            (proj_falsy / "sqlkeeper.yaml").write_text(f"dialect: {raw_dialect}\n")
            res_f = runner.invoke(cli, ["init", str(proj_falsy)])
            assert res_f.exit_code == 1
            assert "dialect must be a string" in res_f.output

        proj_pre = tmp_path / "proj_symlink_before_write"
        (proj_pre / ".sqlkeeper" / "domains").mkdir(parents=True)
        ext_file = outside / "ext.md"
        ext_file.write_text("KEEP\n")
        (proj_pre / ".sqlkeeper" / "domains" / "sales.md").symlink_to(ext_file)
        res_pre = runner.invoke(cli, ["init", str(proj_pre), "--seed"])
        assert res_pre.exit_code == 1
        assert not (proj_pre / "sqlkeeper.yaml").exists()
        assert ext_file.read_text() == "KEEP\n"

        # 5. Spaces and [brackets] in paths are properly quoted and not stripped by Rich markup
        tricky_proj = tmp_path / "proj [demo]"
        space_schema = tmp_path / "my ddl dir" / "sales"
        space_schema.mkdir(parents=True)
        (space_schema / "orders.sql").write_text("CREATE TABLE sales.orders (id INT);")
        res_tricky = runner.invoke(
            cli,
            ["init", str(tricky_proj), "--schema-dir", str(tmp_path / "my ddl dir")],
        )
        assert res_tricky.exit_code == 0, res_tricky.output
        assert "[demo]" in res_tricky.output
        assert shlex.quote(str(tmp_path / "my ddl dir")) in res_tricky.output

    def test_round4_regressions_dotdot_symlink_bool_tag_double_hash_and_sqlmesh_columns(
        self, tmp_path, monkeypatch
    ):
        runner = CliRunner()
        outside = tmp_path / "outside_r4"
        outside.mkdir()
        outside_sibling = tmp_path / "outside_r4_kb"

        # 1. `link/../kb` symlink traversal rejected in both `init` and `knowledge seed`,
        #    and YAML `repo_root` pointing through a symlink is rejected too
        proj_dotdot = tmp_path / "proj_dotdot_sym"
        (proj_dotdot / "schema" / "sales").mkdir(parents=True)
        (proj_dotdot / "schema" / "sales" / "orders.sql").write_text(
            "CREATE TABLE sales.orders (id INT);"
        )
        (proj_dotdot / "link").symlink_to(outside)
        tricky_env_kdir = f"{proj_dotdot / 'link'}/../outside_r4_kb"
        monkeypatch.setenv("SQLKEEPER_KNOWLEDGE_DIR", tricky_env_kdir)
        res_init_dd = runner.invoke(cli, ["init", str(proj_dotdot)])
        res_seed_dd = runner.invoke(
            cli, ["--config", str(proj_dotdot / "sqlkeeper.yaml"), "knowledge", "seed"]
        )
        monkeypatch.delenv("SQLKEEPER_KNOWLEDGE_DIR", raising=False)
        assert res_init_dd.exit_code == 1
        assert res_seed_dd.exit_code == 1
        assert not outside_sibling.exists()

        proj_rr = tmp_path / "proj_repo_root_sym"
        proj_rr.mkdir()
        (proj_rr / "rr_link").symlink_to(outside)
        (proj_rr / "sqlkeeper.yaml").write_text(f"repo_root: {proj_rr / 'rr_link'}\n")
        res_rr = runner.invoke(cli, ["init", str(proj_rr)])
        assert res_rr.exit_code == 1
        assert "symlink" in res_rr.output.lower()
        assert list(outside.iterdir()) == []

        # 2. Invalid !!bool scalar (PyYAML KeyError) does not leak secret in config or dbt YAML
        proj_bool_cfg = tmp_path / "proj_bool_cfg"
        proj_bool_cfg.mkdir()
        (proj_bool_cfg / "sqlkeeper.yaml").write_text(
            "require_approval: !!bool secret_bool_val_666\n"
        )
        res_bool_cfg = runner.invoke(cli, ["init", str(proj_bool_cfg)])
        assert res_bool_cfg.exit_code == 1
        assert "secret_bool_val_666" not in res_bool_cfg.output

        proj_bool_dbt = tmp_path / "proj_bool_dbt"
        (proj_bool_dbt / "dbt" / "models").mkdir(parents=True)
        (proj_bool_dbt / "dbt" / "dbt_project.yml").write_text("name: demo\n")
        (proj_bool_dbt / "dbt" / "models" / "m.yml").write_text(
            "models:\n  - name: !!bool dbt_secret_bool_555\n"
        )
        res_bool_dbt = runner.invoke(cli, ["init", str(proj_bool_dbt)])
        assert res_bool_dbt.exit_code == 0, res_bool_dbt.output
        assert "dbt_secret_bool_555" not in res_bool_dbt.output

        # 3. COMMENT '## Orders' and SQLMesh model column renames/removals never leave stale columns
        proj_h2 = tmp_path / "proj_h2_sqlmesh"
        (proj_h2 / "schema" / "sales").mkdir(parents=True)
        (proj_h2 / "sqlmesh" / "models" / "finance").mkdir(parents=True)
        ddl = proj_h2 / "schema" / "sales" / "orders.sql"
        ddl.write_text(
            "CREATE TABLE sales.orders (order_id BIGINT, old_col TEXT) COMMENT '## Orders';"
        )
        sm = proj_h2 / "sqlmesh" / "models" / "finance" / "m.sql"
        sm.write_text(
            "MODEL (\n"
            "  name finance.metrics,\n"
            "  kind FULL,\n"
            "  columns (\n"
            "    id BIGINT,\n"
            "    old_metric DOUBLE\n"
            "  )\n"
            ");\n"
            "SELECT 1 AS id, 2.0 AS old_metric"
        )
        assert runner.invoke(cli, ["init", str(proj_h2)]).exit_code == 0

        ddl.write_text(
            "CREATE TABLE sales.orders (order_id BIGINT, new_col TEXT) COMMENT '## Orders';"
        )
        sm.write_text(
            "MODEL (\n"
            "  name finance.metrics,\n"
            "  kind FULL,\n"
            "  columns (\n"
            "    id BIGINT,\n"
            "    new_metric DOUBLE\n"
            "  )\n"
            ");\n"
            "SELECT 1 AS id, 2.0 AS new_metric"
        )
        assert runner.invoke(cli, ["init", str(proj_h2), "--seed"]).exit_code == 0

        sales_fm = yaml.safe_load(
            (proj_h2 / ".sqlkeeper" / "domains" / "sales.md").read_text().split("---", 2)[1]
        )
        assert sales_fm["columns"]["sales.orders"] == ["order_id", "new_col"]

        fin_fm = yaml.safe_load(
            (proj_h2 / ".sqlkeeper" / "domains" / "finance.md").read_text().split("---", 2)[1]
        )
        assert fin_fm["columns"]["finance.metrics"] == ["id", "new_metric"]

        # Removing all SQLMesh declared columns clears generated columns cleanly
        sm.write_text("MODEL (name finance.metrics, kind FULL);\nSELECT 1 AS id")
        assert runner.invoke(cli, ["init", str(proj_h2), "--seed"]).exit_code == 0
        fin_fm2 = yaml.safe_load(
            (proj_h2 / ".sqlkeeper" / "domains" / "finance.md").read_text().split("---", 2)[1]
        )
        assert "finance.metrics" not in (fin_fm2.get("columns") or {})

    def test_round5_regressions_relative_repo_root_filtered_from_db_and_latin1_dbt(
        self, tmp_path, monkeypatch
    ):
        import sqlite3

        runner = CliRunner()
        outside = tmp_path / "outside_r5"
        outside.mkdir()

        # 1. Relative repo_root in YAML resolves against project dir (not caller cwd symlink)
        caller = tmp_path / "caller_r5"
        caller.mkdir()
        (caller / "data").symlink_to(outside)
        proj_rr = tmp_path / "proj_rel_rr"
        (proj_rr / "schema" / "sales").mkdir(parents=True)
        (proj_rr / "schema" / "sales" / "orders.sql").write_text(
            "CREATE TABLE sales.orders (id INT);"
        )
        (proj_rr / "sqlkeeper.yaml").write_text("repo_root: data\n")
        monkeypatch.chdir(caller)
        res_rr = runner.invoke(cli, ["init", str(proj_rr)])
        assert res_rr.exit_code == 0, res_rr.output
        assert list(outside.iterdir()) == []
        assert (proj_rr / "data" / ".sqlkeeper" / "domains" / "sales.md").is_file()

        # 2. Filtered --from-db reseeding emits a single metadata comment and drops renamed/removed cols
        db_path = tmp_path / "filtered_seed.db"
        conn = sqlite3.connect(db_path)
        conn.executescript(
            "CREATE TABLE a (id INTEGER, old_a TEXT); CREATE TABLE b (id INTEGER, col_b TEXT);"
        )
        conn.close()
        dsn = f"sqlite:///{db_path}"
        proj_db = tmp_path / "proj_db_filter"
        proj_db.mkdir()
        assert runner.invoke(cli, ["init", str(proj_db), "--no-seed"]).exit_code == 0
        cfg_file = str(proj_db / "sqlkeeper.yaml")
        assert (
            runner.invoke(cli, ["--config", cfg_file, "--dsn", dsn, "knowledge", "seed", "--from-db"]).exit_code
            == 0
        )

        # Rename column in `a` and run filtered reseed for `a` only
        conn = sqlite3.connect(db_path)
        conn.executescript("DROP TABLE a; CREATE TABLE a (id INTEGER, new_a TEXT);")
        conn.close()
        assert (
            runner.invoke(
                cli,
                ["--config", cfg_file, "--dsn", dsn, "knowledge", "seed", "--from-db", "--include", "a"],
            ).exit_code
            == 0
        )

        # Drop `new_a` from `a` and reseed `a` again -> `new_a` must not linger, only 1 meta comment
        conn = sqlite3.connect(db_path)
        conn.executescript("DROP TABLE a; CREATE TABLE a (id INTEGER);")
        conn.close()
        assert (
            runner.invoke(
                cli,
                ["--config", cfg_file, "--dsn", dsn, "knowledge", "seed", "--from-db", "--include", "a"],
            ).exit_code
            == 0
        )
        cat_text = (proj_db / ".sqlkeeper" / "domains" / "default.md").read_text()
        assert cat_text.count("sqlkeeper:seeded_columns:") == 1
        cat_fm = yaml.safe_load(cat_text.split("---", 2)[1])
        assert cat_fm["columns"]["a"] == ["id"]
        assert cat_fm["columns"]["b"] == ["id", "col_b"]

        # 3. Non-UTF8 (Latin-1) dbt YAML degrades cleanly without aborting init
        proj_l1 = tmp_path / "proj_latin1_dbt"
        (proj_l1 / "dbt" / "models").mkdir(parents=True)
        (proj_l1 / "dbt" / "dbt_project.yml").write_text("name: demo\n")
        (proj_l1 / "dbt" / "models" / "latin1.yml").write_bytes(
            b"models:\n  - name: caf\xe9_orders\n"
        )
        res_l1 = runner.invoke(cli, ["init", str(proj_l1)])
        assert res_l1.exit_code == 0, res_l1.output

        # 4. Blank or null repo_root falls back to target project (never caller's symlinked .sqlkeeper)
        caller_null = tmp_path / "caller_null_rr"
        (caller_null / ".git").mkdir(parents=True)
        (caller_null / ".sqlkeeper").symlink_to(outside)
        monkeypatch.chdir(caller_null)
        for rr_line in ("repo_root: null\n", 'repo_root: ""\n'):
            p_null = tmp_path / f"proj_null_rr_{abs(hash(rr_line))}"
            (p_null / "schema" / "sales").mkdir(parents=True)
            (p_null / "schema" / "sales" / "orders.sql").write_text(
                "CREATE TABLE sales.orders (id INT);"
            )
            (p_null / "sqlkeeper.yaml").write_text(rr_line)
            res_n = runner.invoke(cli, ["init", str(p_null)])
            assert res_n.exit_code == 0, res_n.output
            assert list(outside.iterdir()) == []
            assert (p_null / ".sqlkeeper" / "domains" / "sales.md").is_file()

        # 5. Legacy duplicate seeded_columns comments merge in order (latest wins per table)
        cat_path = proj_db / ".sqlkeeper" / "domains" / "default.md"
        orig_cat = cat_path.read_text()
        dup_cat = orig_cat.replace(
            "<!-- sqlkeeper:section:database:end -->",
            '<!-- sqlkeeper:seeded_columns:{"a":["id","legacy_col"],"b":["id","col_b"]} -->\n'
            '<!-- sqlkeeper:seeded_columns:{"a":["id","renamed_col"],"b":["id","col_b"]} -->\n'
            "<!-- sqlkeeper:section:database:end -->",
        )
        cat_parts = dup_cat.split("---", 2)
        dup_fm = yaml.safe_load(cat_parts[1])
        dup_fm["columns"]["a"] = ["id", "renamed_col"]
        cat_path.write_text(f"---\n{yaml.safe_dump(dup_fm, sort_keys=False)}---{cat_parts[2]}")
        assert (
            runner.invoke(
                cli,
                ["--config", cfg_file, "--dsn", dsn, "knowledge", "seed", "--from-db", "--include", "a"],
            ).exit_code
            == 0
        )
        merged_fm = yaml.safe_load(cat_path.read_text().split("---", 2)[1])
        assert merged_fm["columns"]["a"] == ["id"]
        assert cat_path.read_text().count("sqlkeeper:seeded_columns:") == 1

    def test_round7_regressions_shared_knowledge_dir_symlink_checks(self, tmp_path, monkeypatch):
        runner = CliRunner()
        outside = tmp_path / "outside_r7"
        outside.mkdir()

        # 1. Empty SQLKEEPER_KNOWLEDGE_DIR + YAML knowledge_dir: safe + symlinked project .sqlkeeper
        p1 = tmp_path / "proj_empty_env"
        (p1 / "schema" / "sales").mkdir(parents=True)
        (p1 / "schema" / "sales" / "orders.sql").write_text("CREATE TABLE sales.orders (id INT);")
        (p1 / "sqlkeeper.yaml").write_text("knowledge_dir: safe\n")
        (p1 / ".sqlkeeper").symlink_to(outside)
        monkeypatch.setenv("SQLKEEPER_KNOWLEDGE_DIR", "")
        res1 = runner.invoke(cli, ["init", str(p1)])
        monkeypatch.delenv("SQLKEEPER_KNOWLEDGE_DIR", raising=False)
        assert res1.exit_code == 1
        assert "symlink" in res1.output.lower()
        assert list(outside.iterdir()) == []

        # 2. Whitespace-only YAML knowledge_dir with caller-side symlink of same name
        caller = tmp_path / "caller_ws"
        caller.mkdir()
        (caller / "   ").symlink_to(outside)
        monkeypatch.chdir(caller)
        p2 = tmp_path / "proj_ws_yaml"
        (p2 / "schema" / "sales").mkdir(parents=True)
        (p2 / "schema" / "sales" / "orders.sql").write_text("CREATE TABLE sales.orders (id INT);")
        (p2 / "sqlkeeper.yaml").write_text('knowledge_dir: "   "\n')
        res2 = runner.invoke(cli, ["init", str(p2)])
        assert res2.exit_code == 0, res2.output
        assert list(outside.iterdir()) == []
        assert (p2 / ".sqlkeeper" / "domains" / "sales.md").is_file()

        # 3. Trailing-space env override pointing through a caller-side symlink
        (caller / "link ").symlink_to(outside)
        p3 = tmp_path / "proj_trailing_space"
        (p3 / "schema" / "sales").mkdir(parents=True)
        (p3 / "schema" / "sales" / "orders.sql").write_text("CREATE TABLE sales.orders (id INT);")
        monkeypatch.setenv("SQLKEEPER_KNOWLEDGE_DIR", "link ")
        res3 = runner.invoke(cli, ["init", str(p3)])
        monkeypatch.delenv("SQLKEEPER_KNOWLEDGE_DIR", raising=False)
        assert res3.exit_code == 1
        assert "symlink" in res3.output.lower()
        assert list(outside.iterdir()) == []

        # 4. Falsy non-string repo_root values (false, 0, [], {}) are rejected cleanly
        for bad_rr in ("false", "0", "[]", "{}"):
            p_bad_rr = tmp_path / f"proj_bad_rr_{abs(hash(bad_rr))}"
            p_bad_rr.mkdir()
            (p_bad_rr / "sqlkeeper.yaml").write_text(f"repo_root: {bad_rr}\n")
            res_rr = runner.invoke(cli, ["init", str(p_bad_rr)])
            assert res_rr.exit_code == 1
            assert "repo_root must be a string" in res_rr.output
            assert not (p_bad_rr / ".sqlkeeper").exists()
