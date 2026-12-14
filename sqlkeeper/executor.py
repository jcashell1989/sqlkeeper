"""Query validation, LIMIT clamping, assumption extraction, and execution."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from loguru import logger

from sqlkeeper.assumptions import (
    Assumptions,
    FilterViolation,
    TableRule,
    extract_assumptions,
    format_assumptions_block,
)
from sqlkeeper.backends.base import BackendAuthError, BackendError, ExecutionBackend
from sqlkeeper.validator import (
    ValidationResult,
    inject_limit,
    is_system_table,
    table_matches,
    validate,
)

if TYPE_CHECKING:
    from sqlkeeper.config import Config


@dataclass
class QueryResult:
    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    raw_text: str | None = None
    execution_time_ms: int = 0
    sql_executed: str = ""
    validation: ValidationResult | None = None
    assumptions: Assumptions | None = None
    assumptions_text: str = ""
    suggested_learnings: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


def is_blocking_violation(violation: FilterViolation, config: Config) -> bool:
    """Return True if ``violation`` should block execution under ``config``."""
    if violation.rule_type == "partition_by":
        return config.effective_partition_filter_enforcement == "block"
    if violation.rule_type == "required_filter":
        return config.effective_required_filter_enforcement == "block"
    return config.filter_enforcement == "block"


def check_query(
    sql: str,
    config: Config,
    *,
    limit: int | None = None,
    knowledge_tables: list[str] | None = None,
    table_rules: list[TableRule] | None = None,
) -> QueryResult:
    """Validate SQL, enforce outer LIMIT, and evaluate knowledge guardrails offline."""
    dialect = config.dialect or None
    effective_limit = min(
        max(limit, 1) if limit is not None and limit > 0 else config.default_limit,
        config.max_limit,
    )

    validation = validate(sql, dialect=dialect)
    if not validation.is_valid:
        return QueryResult(
            validation=validation,
            error="Validation failed: " + "; ".join(validation.errors),
        )

    try:
        sql_to_run = inject_limit(
            sql,
            effective_limit,
            max_limit=config.max_limit,
            dialect=dialect,
        )
    except ValueError as exc:
        return QueryResult(
            validation=validation,
            error=f"LIMIT enforcement failed: {exc}",
        )

    assumptions = extract_assumptions(
        sql_to_run,
        knowledge_tables=knowledge_tables,
        dialect=dialect,
        table_rules=table_rules,
    )
    suggested = _detect_learnings(validation, assumptions, knowledge_tables or [])

    blocking = [v for v in assumptions.filter_violations if is_blocking_violation(v, config)]
    error_msg: str | None = None
    if blocking:
        error_msg = "Blocked by knowledge filter policy: " + "; ".join(
            v.message for v in blocking
        )

    return QueryResult(
        sql_executed=sql_to_run,
        validation=validation,
        assumptions=assumptions,
        assumptions_text=format_assumptions_block(assumptions),
        suggested_learnings=suggested,
        error=error_msg,
    )


async def execute_query(
    backend: ExecutionBackend,
    sql: str,
    config: Config,
    *,
    limit: int | None = None,
    knowledge_tables: list[str] | None = None,
    table_rules: list[TableRule] | None = None,
) -> QueryResult:
    """Validate, enforce outer LIMIT, extract assumptions, and execute on ``backend``."""
    checked = check_query(
        sql,
        config,
        limit=limit,
        knowledge_tables=knowledge_tables,
        table_rules=table_rules,
    )
    if checked.error:
        return checked

    effective_limit = min(
        max(limit, 1) if limit is not None and limit > 0 else config.default_limit,
        config.max_limit,
    )
    validation = checked.validation
    if validation and validation.has_limit:
        if validation.limit_value is not None:
            fetch_max = min(validation.limit_value, config.max_limit)
        else:
            # Non-numeric outer limit (e.g. Postgres `LIMIT ALL`) is clamped to max_limit by inject_limit.
            fetch_max = config.max_limit
    else:
        fetch_max = effective_limit

    start = time.monotonic()
    try:
        backend_res = await backend.execute(checked.sql_executed, max_rows=fetch_max)
    except BackendAuthError:
        raise
    except BackendError as exc:
        elapsed_ms = int((time.monotonic() - start) * 1000)
        logger.error("Query execution failed after {}ms: {}", elapsed_ms, exc)
        return QueryResult(
            sql_executed=checked.sql_executed,
            execution_time_ms=elapsed_ms,
            validation=checked.validation,
            assumptions=checked.assumptions,
            assumptions_text=checked.assumptions_text,
            error=_format_db_error(str(exc)),
        )
    except Exception as exc:
        elapsed_ms = int((time.monotonic() - start) * 1000)
        logger.error("Query execution failed after {}ms: {}", elapsed_ms, exc)
        return QueryResult(
            sql_executed=checked.sql_executed,
            execution_time_ms=elapsed_ms,
            validation=checked.validation,
            assumptions=checked.assumptions,
            assumptions_text=checked.assumptions_text,
            error=_format_db_error(str(exc)),
        )

    elapsed_ms = backend_res.execution_time_ms or int((time.monotonic() - start) * 1000)
    truncated = backend_res.truncated or (
        backend_res.is_structured
        and backend_res.row_count >= effective_limit
        and not (validation and validation.has_limit)
    )

    result = QueryResult(
        columns=backend_res.columns,
        rows=backend_res.rows,
        row_count=backend_res.row_count,
        truncated=truncated,
        raw_text=backend_res.raw_text,
        execution_time_ms=elapsed_ms,
        sql_executed=checked.sql_executed,
        validation=checked.validation,
        assumptions=checked.assumptions,
        assumptions_text=checked.assumptions_text,
        suggested_learnings=checked.suggested_learnings,
    )

    logger.info(
        "Query returned {} rows in {}ms (truncated: {})",
        result.row_count,
        elapsed_ms,
        truncated,
    )
    return result


def _detect_learnings(
    validation: ValidationResult,
    assumptions: Assumptions,
    knowledge_tables: list[str],
) -> list[dict[str, Any]]:
    """Detect undocumented tables or join patterns worth capturing in knowledge."""
    learnings: list[dict[str, Any]] = []

    user_tables = [t for t in validation.tables_referenced if not is_system_table(t)]

    for table in user_tables:
        if not any(table_matches(table, kt) for kt in knowledge_tables):
            learnings.append(
                {
                    "type": "term_mapping",
                    "suggestion": (
                        f"Table '{table}' was queried but is not in the knowledge base. "
                        "Consider documenting its purpose and key columns."
                    ),
                    "tables": [table],
                }
            )

    if assumptions.join_logic and user_tables:
        learnings.append(
            {
                "type": "join_pattern",
                "suggestion": (
                    f"Join pattern detected: {'; '.join(assumptions.join_logic)}. "
                    "Consider documenting this join if commonly used."
                ),
                "tables": user_tables,
            }
        )

    return learnings


def _format_db_error(error: str) -> str:
    """Surface database errors cleanly."""
    lower = error.lower()
    if (
        "column_not_found" in lower
        or "no such column" in lower
        or ("column" in lower and "does not exist" in lower)
    ):
        return f"Column not found. {error}"
    if (
        "table_not_found" in lower
        or ("table" in lower and "does not exist" in lower)
        or ("relation" in lower and "does not exist" in lower)
    ):
        return f"Table not found. {error}"
    if "permission_denied" in lower or "permission denied" in lower:
        return f"Permission denied. {error}"
    return error
