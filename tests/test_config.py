"""Tests for configuration, dialect inference, and repo-root resolution."""

from __future__ import annotations

import os
import tempfile

import pytest
import yaml

from sqlkeeper import config as config_mod
from sqlkeeper.config import (
    BackendConfig,
    Config,
    _find_repo_root,
    infer_dialect_from_dsn,
    load_config,
)


class TestConfigDefaults:
    def test_defaults(self):
        config = Config()
        assert config.dialect == ""
        assert config.dsn == ""
        assert config.default_limit == 100
        assert config.max_limit == 10000
        assert config.require_approval is False
        assert config.effective_backend_type == ""
        assert config.is_backend_configured is False

    def test_knowledge_dir_default(self):
        config = Config(repo_root="/tmp/test-repo")
        assert config.knowledge_dir == "/tmp/test-repo/.sqlkeeper"


class TestRepoRootResolution:
    def test_cwd_git_root_beats_pkg_dir(self, tmp_path, monkeypatch):
        repo = tmp_path / "user_repo"
        sub = repo / "nested" / "dir"
        sub.mkdir(parents=True)
        (repo / ".git").mkdir()
        monkeypatch.chdir(sub)

        assert _find_repo_root() == repo.resolve()

    def test_cwd_config_file_resolved(self, tmp_path, monkeypatch):
        project = tmp_path / "project"
        sub = project / "src"
        sub.mkdir(parents=True)
        (project / "sqlkeeper.yaml").write_text("dialect: sqlite\n")
        monkeypatch.chdir(sub)

        assert _find_repo_root() == project.resolve()

    def test_empty_cwd_never_falls_back_to_site_packages(self, tmp_path, monkeypatch):
        work = tmp_path / "scratch"
        work.mkdir()
        monkeypatch.chdir(work)

        fake_site_pkg = tmp_path / "lib" / "python3.13" / "site-packages" / "sqlkeeper" / "config.py"
        fake_site_pkg.parent.mkdir(parents=True)
        (fake_site_pkg.parent.parent / "sqlkeeper.yaml").write_text("dialect: trino\n")
        monkeypatch.setattr(config_mod, "__file__", str(fake_site_pkg))

        assert _find_repo_root() == work.resolve()


class TestDialectInference:
    @pytest.mark.parametrize(
        ("dsn", "expected"),
        [
            ("sqlite:///local.db", "sqlite"),
            ("sqlite+pysqlite:///:memory:", "sqlite"),
            ("duckdb:///analytics.duckdb", "duckdb"),
            ("duckdb:///:memory:", "duckdb"),
            ("postgresql://u:p@localhost:5432/db", "postgres"),
            ("postgresql+psycopg://u:p@localhost/db", "postgres"),
            ("postgres://localhost/db", "postgres"),
            ("trino://user@trino.example.com:8080/iceberg", "trino"),
            ("snowflake://user:pass@acct/db/schema", "snowflake"),
            ("bigquery://my-project/my_dataset", "bigquery"),
            ("mysql+pymysql://root@localhost/app", "mysql"),
            ("mssql+pyodbc://sa:pw@host/db", "tsql"),
            ("clickhouse://localhost:8123/default", "clickhouse"),
            ("unknown://foo/bar", ""),
            ("", ""),
        ],
    )
    def test_infer_dialect_from_dsn(self, dsn, expected):
        assert infer_dialect_from_dsn(dsn) == expected

    def test_config_auto_infers_dialect_from_dsn(self):
        cfg = Config(dsn="postgresql+psycopg://u:p@localhost/app")
        assert cfg.dialect == "postgres"
        assert cfg.effective_backend_type == "direct"
        assert cfg.backend.dsn == "postgresql+psycopg://u:p@localhost/app"

    def test_explicit_dialect_not_overwritten_by_dsn(self):
        cfg = Config(dsn="sqlite:///app.db", dialect="duckdb")
        assert cfg.dialect == "duckdb"

    def test_dialect_inferred_from_mcp_preset(self):
        cfg = Config(backend=BackendConfig(command="uvx", args=["mcp-snowflake"], preset="snowflake-mcp"))
        assert cfg.dialect == "snowflake"
        assert cfg.effective_backend_type == "mcp_proxy"


class TestYamlAndEnvLoading:
    def test_from_yaml_direct(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump(
                {
                    "catalog": "hive",
                    "default_limit": 50,
                    "require_approval": True,
                    "backend": {
                        "type": "direct",
                        "dsn": "duckdb:///warehouse.duckdb",
                    },
                },
                f,
            )
            f.flush()
            config = load_config(f.name)
            assert config.catalog == "hive"
            assert config.default_limit == 50
            assert config.require_approval is True
            assert config.dialect == "duckdb"
            assert config.effective_dsn == "duckdb:///warehouse.duckdb"
            assert config.effective_backend_type == "direct"
        os.unlink(f.name)

    def test_from_yaml_mcp_proxy_stdio(self, tmp_path, monkeypatch):
        monkeypatch.setenv("SF_SECRET", "top-secret")
        cfg_file = tmp_path / "sqlkeeper.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "dialect": "snowflake",
                    "backend": {
                        "type": "mcp_proxy",
                        "command": "uvx",
                        "args": ["snowflake-mcp"],
                        "env": {"SNOWFLAKE_TOKEN": "${SF_SECRET}"},
                        "preset": "snowflake-mcp",
                        "query_tool": "read_query",
                        "sql_arg": "query",
                        "schema_tool": "describe_table",
                        "list_tables_tool": "list_tables",
                        "passthrough_tools": ["list_databases"],
                    },
                }
            )
        )
        cfg = load_config(str(cfg_file))
        assert cfg.effective_backend_type == "mcp_proxy"
        assert cfg.backend.transport == "stdio"
        assert cfg.backend.command == "uvx"
        assert cfg.backend.args == ["snowflake-mcp"]
        assert cfg.backend.env == {"SNOWFLAKE_TOKEN": "top-secret"}
        assert cfg.backend.query_tool == "read_query"
        assert cfg.backend.sql_arg == "query"
        assert cfg.backend.schema_tool == "describe_table"
        assert cfg.backend.list_tables_tool == "list_tables"
        assert cfg.backend.passthrough_tools == ["list_databases"]

    def test_from_yaml_mcp_proxy_http(self, tmp_path, monkeypatch):
        monkeypatch.setenv("API_TOKEN", "tok123")
        cfg_file = tmp_path / "sqlkeeper.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "backend": {
                        "url": "https://mcp.example.com/mcp",
                        "headers": {"Authorization": "Bearer ${API_TOKEN}"},
                        "preset": "mcp-trino",
                    }
                }
            )
        )
        cfg = load_config(str(cfg_file))
        assert cfg.effective_backend_type == "mcp_proxy"
        assert cfg.backend.transport == "http"
        assert cfg.backend.url == "https://mcp.example.com/mcp"
        assert cfg.backend.headers == {"Authorization": "Bearer tok123"}
        assert cfg.dialect == "trino"

    def test_env_overrides(self, monkeypatch):
        monkeypatch.setenv("SQLKEEPER_CATALOG", "delta")
        monkeypatch.setenv("SQLKEEPER_DEFAULT_LIMIT", "200")
        monkeypatch.setenv("SQLKEEPER_MAX_LIMIT", "5000")
        monkeypatch.setenv("SQLKEEPER_REQUIRE_APPROVAL", "true")
        monkeypatch.setenv("SQLKEEPER_DSN", "sqlite:///test.db")
        config = load_config("/nonexistent.yaml")
        assert config.catalog == "delta"
        assert config.default_limit == 200
        assert config.max_limit == 5000
        assert config.require_approval is True
        assert config.dialect == "sqlite"
        assert config.effective_dsn == "sqlite:///test.db"

    def test_env_overrides_mcp_proxy(self, monkeypatch):
        monkeypatch.setenv("SQLKEEPER_MCP_COMMAND", "npx")
        monkeypatch.setenv("SQLKEEPER_MCP_ARGS", '["-y", "@modelcontextprotocol/server-postgres"]')
        monkeypatch.setenv("SQLKEEPER_MCP_PRESET", "postgres-mcp")
        monkeypatch.setenv("SQLKEEPER_MCP_PASSTHROUGH_TOOLS", "list_schemas,get_stats")
        config = load_config("/nonexistent.yaml")
        assert config.effective_backend_type == "mcp_proxy"
        assert config.backend.command == "npx"
        assert config.backend.args == ["-y", "@modelcontextprotocol/server-postgres"]
        assert config.backend.passthrough_tools == ["list_schemas", "get_stats"]
        assert config.dialect == "postgres"


class TestLegacyTrinoFallback:
    def test_ldap_env_vars_loaded(self, monkeypatch):
        monkeypatch.setenv("TRINO_HOST", "trino.example.com")
        monkeypatch.setenv("TRINO_USERNAME", "user@example.com")
        monkeypatch.setenv("TRINO_PASSWORD", "p@ss/word")
        monkeypatch.setenv("TRINO_HTTP_SCHEME", "https")
        monkeypatch.setenv("SQLKEEPER_CATALOG", "iceberg")
        config = load_config("/nonexistent.yaml")
        assert config.trino_username == "user@example.com"
        assert config.trino_password == "p@ss/word"
        assert config.trino_http_scheme == "https"
        assert config.dialect == "trino"
        assert config.effective_backend_type == "direct"
        dsn = config.effective_dsn
        assert dsn.startswith("trino://user%40example.com:p%40ss%2Fword@trino.example.com:443/iceberg")
        assert "http_scheme=https" in dsn

    def test_ldap_auth_rejects_plain_http(self):
        config = Config(
            trino_host="trino.example.com",
            trino_username="user@example.com",
            trino_password="secret",
            trino_http_scheme="http",
        )
        with pytest.raises(ValueError, match="must be 'https'"):
            _ = config.effective_dsn

    def test_has_ldap_auth_flags(self):
        assert Config(trino_username="u", trino_password="p").has_ldap_auth is True
        assert Config(trino_password="p").has_ldap_auth is False
        assert Config(trino_username="u").has_ldap_auth is False
        assert Config().has_ldap_auth is False

    def test_direct_trino_dsn_no_auth(self):
        config = Config(trino_host="trino.local", catalog="iceberg")
        assert config.effective_dsn == "trino://sqlkeeper@trino.local:8080/iceberg?http_scheme=http"
        assert config.dialect == "trino"

    def test_filter_enforcement_defaults_yaml_env_and_validation(self, tmp_path, monkeypatch):
        default_cfg = Config()
        assert default_cfg.filter_enforcement == "warn"
        assert default_cfg.effective_partition_filter_enforcement == "warn"
        assert default_cfg.effective_required_filter_enforcement == "warn"

        cfg_file = tmp_path / "sqlkeeper.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "filter_enforcement": "warn",
                    "required_filter_enforcement": "block",
                }
            )
        )
        loaded = load_config(str(cfg_file))
        assert loaded.filter_enforcement == "warn"
        assert loaded.effective_partition_filter_enforcement == "warn"
        assert loaded.effective_required_filter_enforcement == "block"

        monkeypatch.setenv("SQLKEEPER_FILTER_ENFORCEMENT", "block")
        env_cfg = load_config(str(cfg_file))
        assert env_cfg.filter_enforcement == "block"
        assert env_cfg.effective_partition_filter_enforcement == "block"

        with pytest.raises(ValueError, match="filter_enforcement"):
            Config(filter_enforcement="invalid")

    def test_backend_read_only_default_yaml_and_env(self, tmp_path, monkeypatch):
        assert Config().backend.read_only is True

        cfg_file = tmp_path / "sqlkeeper.yaml"
        cfg_file.write_text(
            yaml.safe_dump({"backend": {"dsn": "sqlite:///demo.db", "read_only": False}})
        )
        assert load_config(str(cfg_file)).backend.read_only is False

        monkeypatch.setenv("SQLKEEPER_READ_ONLY", "true")
        assert load_config(str(cfg_file)).backend.read_only is True

    def test_query_timeout_defaults_yaml_env_and_validation(self, tmp_path, monkeypatch):
        assert Config().query_timeout_seconds == 30.0
        assert Config(query_timeout_seconds=0).query_timeout_seconds is None

        cfg_file = tmp_path / "sqlkeeper.yaml"
        cfg_file.write_text(yaml.safe_dump({"query_timeout_seconds": 12.5}))
        assert load_config(str(cfg_file)).query_timeout_seconds == 12.5

        monkeypatch.setenv("SQLKEEPER_QUERY_TIMEOUT", "5")
        assert load_config(str(cfg_file)).query_timeout_seconds == 5.0

        with pytest.raises(ValueError, match="query_timeout_seconds"):
            Config(query_timeout_seconds=-1)

        for bad_num in (float("nan"), float("inf"), float("-inf")):
            with pytest.raises(ValueError, match="finite"):
                Config(query_timeout_seconds=bad_num)

        nan_yaml = tmp_path / "nan.yaml"
        nan_yaml.write_text("query_timeout_seconds: .nan\n")
        monkeypatch.delenv("SQLKEEPER_QUERY_TIMEOUT", raising=False)
        with pytest.raises(ValueError, match="finite"):
            load_config(str(nan_yaml))

        monkeypatch.setenv("SQLKEEPER_QUERY_TIMEOUT", "inf")
        with pytest.raises(ValueError, match="finite"):
            load_config(str(cfg_file))
