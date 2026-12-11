"""Trino connection management."""

from __future__ import annotations

import threading
from typing import TYPE_CHECKING

from loguru import logger
from trino.auth import BasicAuthentication
from trino.dbapi import connect

if TYPE_CHECKING:
    from trino.dbapi import Connection

    from query_agent.config import Config

_lock = threading.Lock()
_connection: Connection | None = None


class TrinoConnectionError(RuntimeError):
    """Raised when a Trino connection cannot be established.

    The message is surfaced directly to the MCP caller so it should be
    actionable — tell the user exactly what to do.
    """


def get_trino_connection(config: Config) -> Connection:
    """Get or create a cached Trino connection.

    ``TRINO_HOST`` is required. Auth mode:
    1. Username/password (BasicAuth over https) — when ``TRINO_USERNAME`` and
       ``TRINO_PASSWORD`` are set. Port defaults to 443.
    2. Direct, no auth — otherwise. Port defaults to 8080.

    Raises:
        TrinoConnectionError: with an actionable message when the connection cannot be established.
        ValueError: when username/password auth is requested but ``TRINO_HTTP_SCHEME`` is not ``https``.
    """
    global _connection

    with _lock:
        if _connection is not None:
            try:
                cur = _connection.cursor()
                cur.execute("SELECT 1")
                cur.fetchone()
                return _connection
            except Exception:
                logger.warning("Stale Trino connection, reconnecting")
                _connection = None

        try:
            _establish_connection(config)
        except (TrinoConnectionError, ValueError):
            raise
        except Exception as exc:
            _raise_connection_error(config, exc)

        return _connection  # type: ignore[return-value]


def _establish_connection(config: Config) -> None:
    global _connection

    if not config.trino_host:
        raise TrinoConnectionError(
            "No Trino host configured. Set the TRINO_HOST environment variable "
            "(and TRINO_USERNAME / TRINO_PASSWORD if your server requires "
            "password authentication). Example: TRINO_HOST=trino.example.com "
            "TRINO_USERNAME=you@example.com TRINO_PASSWORD=secret query-agent serve"
        )

    if config.has_ldap_auth:
        http_scheme = config.trino_http_scheme or "https"
        if http_scheme != "https":
            raise ValueError(
                f"TRINO_HTTP_SCHEME must be 'https' when using username/password auth; "
                f"got '{http_scheme}'. Sending credentials over plain HTTP is not allowed."
            )
        _connection = connect(
            host=config.trino_host,
            port=config.trino_port or 443,
            catalog=config.catalog,
            user=config.trino_username,
            auth=BasicAuthentication(config.trino_username, config.trino_password),
            http_scheme=http_scheme,
        )
        logger.info("Connected to Trino at {} (password auth)", config.trino_host)
    else:
        _connection = connect(
            host=config.trino_host,
            port=config.trino_port or 8080,
            catalog=config.catalog,
            user=config.trino_user or "query-agent",
            http_scheme=config.trino_http_scheme or "http",
        )
        logger.info("Connected to Trino at {} (direct)", config.trino_host)


def _raise_connection_error(config: Config, exc: Exception) -> None:
    mode = "password auth" if config.has_ldap_auth else "direct"
    if config.has_ldap_auth:
        hint = "Check network access and that TRINO_USERNAME / TRINO_PASSWORD are correct."
    else:
        hint = (
            "Check network access to TRINO_HOST. If the server requires "
            "authentication, also set TRINO_USERNAME and TRINO_PASSWORD."
        )
    raise TrinoConnectionError(
        f"Cannot connect to Trino at {config.trino_host} ({mode} mode): {exc}. {hint}"
    )


def close_connection():
    global _connection
    with _lock:
        if _connection is not None:
            try:
                _connection.close()
            except Exception as exc:
                logger.debug("Failed to close Trino connection: {}", exc)
            _connection = None
