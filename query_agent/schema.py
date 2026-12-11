"""Schema discovery helpers routed through ExecutionBackend."""

from __future__ import annotations

from query_agent.backends.base import (
    ColumnInfo,
    ExecutionBackend,
    TableInfo,
    extract_keywords,
)


async def discover_tables(
    backend: ExecutionBackend,
    question: str,
    knowledge_results: list[TableInfo] | None = None,
    limit: int = 20,
) -> list[TableInfo]:
    """Merge knowledge-store table hits with backend schema discovery."""
    results = list(knowledge_results or [])
    keywords = extract_keywords(question)
    if not keywords:
        return results

    seen = {t.full_name.lower() for t in results}
    backend_tables = await backend.discover_tables(keywords, limit=limit)
    for tbl in backend_tables:
        key = tbl.full_name.lower()
        if key not in seen:
            seen.add(key)
            results.append(tbl)
    return results


async def get_schema(
    backend: ExecutionBackend,
    table_name: str,
) -> TableInfo | None:
    """Fetch full column schema for a table via the active ExecutionBackend."""
    return await backend.get_table_schema(table_name)


# Backward-compatible private alias
_extract_keywords = extract_keywords

__all__ = [
    "ColumnInfo",
    "TableInfo",
    "_extract_keywords",
    "discover_tables",
    "extract_keywords",
    "get_schema",
]
