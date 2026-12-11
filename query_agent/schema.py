"""Schema discovery via INFORMATION_SCHEMA and knowledge."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from loguru import logger

if TYPE_CHECKING:
    from trino.dbapi import Connection

_SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_]+$")


@dataclass
class ColumnInfo:
    name: str
    data_type: str
    comment: str = ""
    is_partition: bool = False


@dataclass
class TableInfo:
    catalog: str
    schema: str
    name: str
    comment: str = ""
    columns: list[ColumnInfo] = field(default_factory=list)

    @property
    def full_name(self) -> str:
        return f"{self.schema}.{self.name}"

    @property
    def qualified_name(self) -> str:
        return f"{self.catalog}.{self.schema}.{self.name}"


def _validate_catalog(catalog: str) -> None:
    """Raise ValueError if catalog is not a safe SQL identifier."""
    if not _SAFE_IDENTIFIER_RE.match(catalog):
        raise ValueError(
            f"Invalid catalog name '{catalog}': must contain only letters, digits, and underscores."
        )


def list_schemas(conn: Connection, catalog: str = "iceberg") -> list[str]:
    """List all schemas in the catalog."""
    _validate_catalog(catalog)
    cur = conn.cursor()
    cur.execute(f"SHOW SCHEMAS FROM {catalog}")
    return [row[0] for row in cur.fetchall()]


def search_tables(
    conn: Connection, pattern: str, catalog: str = "iceberg"
) -> list[TableInfo]:
    """Search for tables matching a LIKE pattern across all schemas."""
    _validate_catalog(catalog)
    cur = conn.cursor()
    cur.execute(
        f"""
        SELECT table_schema, table_name, table_type
        FROM {catalog}.information_schema.tables
        WHERE table_name LIKE %s ESCAPE '\\'
        ORDER BY table_schema, table_name
        LIMIT 50
        """,
        (f"%{_sanitize_like(pattern)}%",),
    )
    results = []
    for row in cur.fetchall():
        results.append(
            TableInfo(catalog=catalog, schema=row[0], name=row[1])
        )
    return results


def discover_tables(
    conn: Connection,
    question: str,
    catalog: str = "iceberg",
    knowledge_results: list[TableInfo] | None = None,
) -> list[TableInfo]:
    """Search for relevant tables given a natural language question.

    Searches knowledge first (if provided), then falls back to INFORMATION_SCHEMA.
    """
    _validate_catalog(catalog)
    results = list(knowledge_results or [])

    # Extract keywords from the question for LIKE search
    keywords = _extract_keywords(question)

    if not keywords:
        return results

    # Search INFORMATION_SCHEMA for each keyword
    cur = conn.cursor()
    seen = {t.full_name for t in results}

    for keyword in keywords[:5]:  # Limit to avoid excessive queries
        try:
            like_kw = f"%{_sanitize_like(keyword)}%"
            cur.execute(
                f"""
                SELECT table_schema, table_name
                FROM {catalog}.information_schema.tables
                WHERE table_name LIKE %s ESCAPE '\\'
                   OR table_schema LIKE %s ESCAPE '\\'
                ORDER BY table_schema, table_name
                LIMIT 20
                """,
                (like_kw, like_kw),
            )
            for row in cur.fetchall():
                full = f"{row[0]}.{row[1]}"
                if full not in seen:
                    seen.add(full)
                    results.append(
                        TableInfo(catalog=catalog, schema=row[0], name=row[1])
                    )
        except Exception as e:
            logger.warning("Error searching for keyword '{}': {}", keyword, e)

    return results


def get_schema(
    conn: Connection, table_name: str, catalog: str = "iceberg"
) -> TableInfo | None:
    """Get full column listing for a table."""
    _validate_catalog(catalog)
    prefix = f"{catalog}."
    stripped = table_name.removeprefix(prefix)
    parts = stripped.split(".")
    if len(parts) == 2:
        schema, name = parts
    elif len(parts) == 3:
        _, schema, name = parts
    else:
        return None

    cur = conn.cursor()
    try:
        cur.execute(
            f"""
            SELECT column_name, data_type, comment
            FROM {catalog}.information_schema.columns
            WHERE table_schema = %s
              AND table_name = %s
            ORDER BY ordinal_position
            """,
            (schema, name),
        )
    except Exception as e:
        logger.error("Error fetching schema for {}: {}", table_name, e)
        return None

    rows = cur.fetchall()

    # Fallback: case-insensitive search if exact match fails
    if not rows:
        try:
            cur.execute(
                f"""
                SELECT column_name, data_type, comment
                FROM {catalog}.information_schema.columns
                WHERE lower(table_schema) = lower(%s)
                  AND lower(table_name) = lower(%s)
                ORDER BY ordinal_position
                """,
                (schema, name),
            )
            rows = cur.fetchall()
            if rows:
                logger.info(
                    "Table '{}' found via case-insensitive match", table_name
                )
        except Exception as e:
            logger.warning("Case-insensitive fallback failed for {}: {}", table_name, e)

    if not rows:
        return None

    columns = [
        ColumnInfo(name=r[0], data_type=r[1], comment=r[2] or "")
        for r in rows
    ]

    # Get table comment
    table_comment = ""
    try:
        cur.execute(
            f"""
            SELECT comment FROM {catalog}.information_schema.tables
            WHERE table_schema = %s
              AND table_name = %s
            """,
            (schema, name),
        )
        row = cur.fetchone()
        if row and row[0]:
            table_comment = row[0]
    except Exception:
        pass

    return TableInfo(
        catalog=catalog,
        schema=schema,
        name=name,
        comment=table_comment,
        columns=columns,
    )


def _extract_keywords(question: str) -> list[str]:
    """Extract searchable keywords from a natural language question."""
    stop_words = {
        "a", "an", "the", "is", "are", "was", "were", "what", "which",
        "where", "when", "how", "many", "much", "do", "does", "did",
        "can", "could", "would", "should", "will", "shall", "may",
        "might", "has", "have", "had", "been", "being", "be", "am",
        "to", "of", "in", "for", "on", "with", "at", "by", "from",
        "as", "into", "about", "between", "through", "after", "before",
        "all", "each", "every", "both", "few", "more", "most", "some",
        "any", "no", "not", "only", "same", "so", "than", "too", "very",
        "and", "but", "or", "if", "then", "else", "that", "this",
        "i", "me", "my", "we", "our", "you", "your", "it", "its",
        "they", "them", "their", "show", "find", "get", "list", "give",
        "tell", "count", "total", "number", "average", "sum", "per",
        "last", "first", "top", "bottom",
    }
    words = question.lower().split()
    keywords = []
    for word in words:
        # Strip punctuation
        clean = "".join(c for c in word if c.isalnum() or c == "_")
        if clean and clean not in stop_words and len(clean) > 2:
            keywords.append(clean)
    return keywords


def _sanitize_like(value: str) -> str:
    """Escape wildcard characters for use inside SQL LIKE patterns.

    The caller is responsible for passing the result as a bound parameter —
    this function only escapes the LIKE meta-characters (%, _, \\).
    """
    return value.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
