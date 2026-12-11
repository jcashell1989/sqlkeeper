"""Tests for configuration."""

import os
import tempfile

import yaml

from query_agent.config import Config, load_config


class TestConfig:
    def test_defaults(self):
        config = Config()
        assert config.catalog == "iceberg"
        assert config.default_limit == 100
        assert config.max_limit == 10000

    def test_from_yaml(self):
        with tempfile.NamedTemporaryFile(mode="w", suffix=".yaml", delete=False) as f:
            yaml.dump({"catalog": "hive", "default_limit": 50}, f)
            f.flush()
            config = load_config(f.name)
            assert config.catalog == "hive"
            assert config.default_limit == 50
        os.unlink(f.name)

    def test_env_override(self, monkeypatch):
        monkeypatch.setenv("QUERY_AGENT_CATALOG", "delta")
        monkeypatch.setenv("QUERY_AGENT_DEFAULT_LIMIT", "200")
        config = load_config("/nonexistent.yaml")
        assert config.catalog == "delta"
        assert config.default_limit == 200

    def test_knowledge_dir_default(self):
        config = Config(repo_root="/tmp/test-repo")
        assert config.knowledge_dir == "/tmp/test-repo/.query_knowledge"

    def test_ldap_env_vars_loaded(self, monkeypatch):
        monkeypatch.setenv("TRINO_USERNAME", "user@example.com")
        monkeypatch.setenv("TRINO_PASSWORD", "secret")
        monkeypatch.setenv("TRINO_HTTP_SCHEME", "https")
        config = load_config("/nonexistent.yaml")
        assert config.trino_username == "user@example.com"
        assert config.trino_password == "secret"
        assert config.trino_http_scheme == "https"

    def test_has_ldap_auth_true_when_both_set(self):
        config = Config(trino_username="user@example.com", trino_password="secret")
        assert config.has_ldap_auth is True

    def test_has_ldap_auth_false_when_username_missing(self):
        config = Config(trino_password="secret")
        assert config.has_ldap_auth is False

    def test_has_ldap_auth_false_when_password_missing(self):
        config = Config(trino_username="user@example.com")
        assert config.has_ldap_auth is False

    def test_has_ldap_auth_false_when_both_missing(self):
        config = Config()
        assert config.has_ldap_auth is False

    def test_trino_http_scheme_passthrough(self):
        config = Config(trino_http_scheme="https")
        assert config.trino_http_scheme == "https"

    def test_trino_http_scheme_default_is_empty(self):
        config = Config()
        assert config.trino_http_scheme == ""
