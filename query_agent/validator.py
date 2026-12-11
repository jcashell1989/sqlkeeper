"""SQL validation and safety gates using sqlglot."""

from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp


@dataclass
class ValidationResult:
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    tables_referenced: list[str] = field(default_factory=list)
    columns_referenced: list[str] = field(default_factory=list)
    has_limit: bool = False
    statement_type: str = ""


BLOCKED_TYPES = {
    "INSERT",
    "UPDATE",
    "DELETE",
    "DROP",
    "CREATE",
    "ALTER",
    "TRUNCATE",
    "MERGE",
    "GRANT",
    "REVOKE",
}


def validate(sql: str) -> ValidationResult:
    """Validate SQL for safety and extract metadata."""
    result = ValidationResult(is_valid=True)

    try:
        parsed = sqlglot.parse(sql, dialect="trino")
    except sqlglot.errors.ParseError as e:
        return ValidationResult(
            is_valid=False,
            errors=[_format_parse_error(str(e))],
        )

    if not parsed or parsed[0] is None:
        return ValidationResult(is_valid=False, errors=["Empty or unparseable SQL"])

    if len(parsed) > 1:
        return ValidationResult(
            is_valid=False,
            errors=["Only single statements are allowed"],
        )

    stmt = parsed[0]

    # Determine statement type
    stmt_type = type(stmt).__name__.upper()
    result.statement_type = stmt_type

    # Block non-SELECT statements
    if stmt_type in BLOCKED_TYPES:
        result.is_valid = False
        result.errors.append(
            f"{stmt_type} statements are not allowed. Only SELECT queries are permitted."
        )
        return result

    # Allow SELECT, DESCRIBE, SHOW, EXPLAIN, WITH (CTE)
    if stmt_type not in ("SELECT", "DESCRIBE", "SHOW", "EXPLAIN", "COMMAND", "WITH"):
        result.is_valid = False
        result.errors.append(
            f"Unsupported statement type: {stmt_type}. Only SELECT queries are permitted."
        )
        return result

    # Extract referenced tables
    for table in stmt.find_all(exp.Table):
        parts = []
        if table.catalog:
            parts.append(table.catalog)
        if table.db:
            parts.append(table.db)
        if table.name:
            parts.append(table.name)
        if parts:
            result.tables_referenced.append(".".join(parts))

    # Extract referenced columns
    for col in stmt.find_all(exp.Column):
        if col.name:
            result.columns_referenced.append(col.name)

    # Check for LIMIT
    result.has_limit = stmt.find(exp.Limit) is not None

    return result


def inject_limit(sql: str, limit: int) -> str:
    """Add LIMIT clause if not already present.

    Applies to SELECT statements and CTEs (WITH ... SELECT ...).
    SHOW, DESCRIBE, EXPLAIN etc. don't support LIMIT and are returned unchanged.
    """
    try:
        parsed = sqlglot.parse(sql, dialect="trino")
    except sqlglot.errors.ParseError:
        # Unparseable SQL — fall back to naive LIMIT append
        return _naive_limit(sql, limit)

    if not parsed or parsed[0] is None:
        return sql

    stmt = parsed[0]

    # Handle CTEs: apply limit to the outermost SELECT inside the WITH block
    if isinstance(stmt, exp.With):
        try:
            if stmt.find(exp.Limit) is None:
                stmt = stmt.limit(limit)
            return stmt.sql(dialect="trino")
        except (AttributeError, TypeError):
            return _naive_limit(sql, limit)

    # Only SELECT statements support LIMIT injection
    if not isinstance(stmt, exp.Select):
        return sql

    try:
        if stmt.find(exp.Limit) is None:
            stmt = stmt.limit(limit)
        return stmt.sql(dialect="trino")
    except (AttributeError, TypeError):
        # Safety net: if sqlglot misidentifies the statement type or
        # the AST node doesn't support .limit(), fall back gracefully
        return _naive_limit(sql, limit)


def _naive_limit(sql: str, limit: int) -> str:
    """Append LIMIT to SQL when sqlglot parsing fails."""
    stripped = sql.rstrip().rstrip(";")
    if "LIMIT" not in stripped.upper().split("--")[0]:
        return f"{stripped}\nLIMIT {limit}"
    return sql


def _format_parse_error(error: str) -> str:
    """Format sqlglot parse errors for human readability."""
    if "Unexpected token" in error:
        return f"SQL syntax error: {error}"
    return f"Parse error: {error}"
