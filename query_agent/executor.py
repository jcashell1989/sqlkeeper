"""Query execution with validation, LIMIT enforcement, and assumption extraction."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from loguru import logger

from query_agent.assumptions import (
    Assumptions,
    extract_assumptions,
    format_assumptions_block,
)
from query_agent.validator import ValidationResult, inject_limit, validate

if TYPE_CHECKING:
    from trino.dbapi import Connection

    from query_agent.config import Config


@dataclass
class QueryResult:
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    execution_time_ms: int = 0
    sql_executed: str = ""
    validation: ValidationResult | None = None
    assumptions: Assumptions | None = None
    assumptions_text: str = ""
    suggested_learnings: list[dict] = field(default_factory=list)
    error: str | None = None


def execute_query(
    conn: Connection,
    sql: str,
    config: Config,
    limit: int | None = None,
    knowledge_tables: list[str] | None = None,
) -> QueryResult:
    """Validate, execute, and return results with assumptions."""
    effective_limit = min(max(limit, 1) if limit is not None and limit > 0 else config.default_limit, config.max_limit)

    # Step 1: Validate
    validation = validate(sql)
    if not validation.is_valid:
        return QueryResult(
            validation=validation,
            error="Validation failed: " + "; ".join(validation.errors),
        )

    # Step 2: Inject LIMIT if needed
    if not validation.has_limit:
        sql_to_run = inject_limit(sql, effective_limit)
    else:
        sql_to_run = sql

    # Step 3: Extract assumptions
    assumptions = extract_assumptions(sql, knowledge_tables)

    # Step 4: Execute
    start = time.monotonic()
    try:
        cur = conn.cursor()
        cur.execute(sql_to_run)
        columns = [desc[0] for desc in cur.description] if cur.description else []
        rows = cur.fetchall()
        elapsed_ms = int((time.monotonic() - start) * 1000)
    except Exception as e:
        elapsed_ms = int((time.monotonic() - start) * 1000)
        error_msg = str(e)
        logger.error("Query execution failed after {}ms: {}", elapsed_ms, error_msg)
        return QueryResult(
            sql_executed=sql_to_run,
            execution_time_ms=elapsed_ms,
            validation=validation,
            assumptions=assumptions,
            error=_format_trino_error(error_msg),
        )

    # Step 5: Build result
    truncated = len(rows) >= effective_limit and not validation.has_limit
    row_count = len(rows)

    # Convert rows to lists (from tuples)
    rows_as_lists = [list(row) for row in rows]

    # Step 6: Detect suggested learnings
    suggested = _detect_learnings(validation, assumptions, knowledge_tables or [])

    result = QueryResult(
        columns=columns,
        rows=rows_as_lists,
        row_count=row_count,
        truncated=truncated,
        execution_time_ms=elapsed_ms,
        sql_executed=sql_to_run,
        validation=validation,
        assumptions=assumptions,
        assumptions_text=format_assumptions_block(assumptions),
        suggested_learnings=suggested,
    )

    logger.info(
        "Query returned {} rows in {}ms (truncated: {})",
        row_count,
        elapsed_ms,
        truncated,
    )
    return result


def _detect_learnings(
    validation: ValidationResult,
    assumptions: Assumptions,
    knowledge_tables: list[str],
) -> list[dict]:
    """Detect patterns worth learning from a successful query."""
    learnings = []

    # Tables not in knowledge (skip system schemas)
    system_schemas = {"information_schema", "system", "metadata", "jmx"}
    for table in validation.tables_referenced:
        table_parts = table.split(".")
        # Skip system/internal tables
        if any(part in system_schemas for part in table_parts):
            continue
        table_base = table_parts[-1]
        if not any(table_base in kt for kt in knowledge_tables):
            learnings.append({
                "type": "term_mapping",
                "suggestion": f"Table '{table}' was queried but is not in the knowledge base. "
                "Consider documenting its purpose and key columns.",
                "tables": [table],
            })

    # Join patterns
    if assumptions.join_logic:
        learnings.append({
            "type": "join_pattern",
            "suggestion": f"Join pattern detected: {'; '.join(assumptions.join_logic)}. "
            "Consider documenting this join if commonly used.",
            "tables": validation.tables_referenced,
        })

    return learnings


def _format_trino_error(error: str) -> str:
    """Make Trino errors more readable."""
    if "TABLE_NOT_FOUND" in error or ("Table" in error and "does not exist" in error):
        return f"Table not found. {error}"
    if "COLUMN_NOT_FOUND" in error:
        return f"Column not found. {error}"
    if "PERMISSION_DENIED" in error:
        return f"Permission denied. {error}"
    return error
