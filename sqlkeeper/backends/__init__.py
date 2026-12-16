"""Pluggable execution backends for direct databases and upstream MCP proxies."""

from __future__ import annotations

from typing import TYPE_CHECKING

from sqlkeeper.backends.base import (
    BackendAuthError,
    BackendError,
    BackendExecutionResult,
    BackendTimeoutError,
    ColumnInfo,
    ExecutionBackend,
    PassthroughConflictError,
    PreflightEstimate,
    TableInfo,
    extract_keywords,
    is_broad_query,
)
from sqlkeeper.backends.direct import DirectBackend

if TYPE_CHECKING:
    from sqlkeeper.config import Config


def create_backend(config: Config) -> ExecutionBackend | None:
    """Instantiate the configured ExecutionBackend, or return None if knowledge-only."""
    backend_type = config.effective_backend_type
    if backend_type == "direct":
        dsn = config.effective_dsn
        if not dsn:
            return None
        return DirectBackend(
            dsn=dsn,
            catalog=config.catalog,
            connect_args=config.backend.connect_args,
            read_only=config.backend.read_only,
            query_timeout_seconds=config.query_timeout_seconds,
        )
    if backend_type == "mcp_proxy":
        from sqlkeeper.backends.mcp_proxy import McpProxyBackend

        return McpProxyBackend(config.backend)
    return None


__all__ = [
    "BackendAuthError",
    "BackendError",
    "BackendExecutionResult",
    "BackendTimeoutError",
    "ColumnInfo",
    "DirectBackend",
    "ExecutionBackend",
    "PassthroughConflictError",
    "PreflightEstimate",
    "TableInfo",
    "create_backend",
    "extract_keywords",
    "is_broad_query",
]
