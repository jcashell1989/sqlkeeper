"""Tests for Trino connection helpers."""

from __future__ import annotations

import pytest

from query_agent.config import Config
from query_agent.connection import (
    TrinoConnectionError,
    close_connection,
    get_trino_connection,
)


class TestLdapSchemeEnforcement:
    """username/password/BasicAuth mode must refuse non-https schemes."""

    def setup_method(self):
        close_connection()

    def test_http_scheme_raises_with_ldap_auth(self):
        config = Config(
            trino_host="trino.example.com",
            trino_username="user@example.com",
            trino_password="secret",
            trino_http_scheme="http",
        )
        with pytest.raises(ValueError, match="must be 'https'"):
            get_trino_connection(config)

    def test_explicit_https_scheme_does_not_raise(self, monkeypatch):
        """https scheme should pass validation (connection itself may fail in tests)."""
        config = Config(
            trino_host="trino.example.com",
            trino_username="user@example.com",
            trino_password="secret",
            trino_http_scheme="https",
        )
        # Patch trino.dbapi.connect so we don't need a real server
        monkeypatch.setattr(
            "query_agent.connection.connect",
            lambda **kwargs: object(),
        )
        # Should not raise a ValueError for the scheme
        try:
            get_trino_connection(config)
        except ValueError as exc:
            pytest.fail(f"Unexpected ValueError: {exc}")

    def test_default_scheme_does_not_raise(self, monkeypatch):
        """Empty scheme defaults to https and should pass validation."""
        config = Config(
            trino_host="trino.example.com",
            trino_username="user@example.com",
            trino_password="secret",
        )
        monkeypatch.setattr(
            "query_agent.connection.connect",
            lambda **kwargs: object(),
        )
        try:
            get_trino_connection(config)
        except ValueError as exc:
            pytest.fail(f"Unexpected ValueError: {exc}")


class TestNoCredentialsFallback:
    """When no host is configured, TrinoConnectionError should be raised
    with an actionable message."""

    def setup_method(self):
        close_connection()

    def test_raises_trino_connection_error_without_host(self):
        config = Config()  # no trino_username, no trino_password, no trino_host
        with pytest.raises(TrinoConnectionError, match="No Trino host configured"):
            get_trino_connection(config)

    def test_error_message_is_actionable(self):
        """Error message should tell the user exactly how to fix the problem."""
        config = Config()
        with pytest.raises(TrinoConnectionError) as exc_info:
            get_trino_connection(config)
        msg = str(exc_info.value)
        assert "TRINO_USERNAME" in msg
        assert "TRINO_PASSWORD" in msg
