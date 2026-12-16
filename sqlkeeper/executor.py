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
from sqlkeeper.backends.base import (
    BackendAuthError,
    BackendError,
    ExecutionBackend,
    PreflightEstimate,
)
from sqlkeeper.config import format_byte_size
from sqlkeeper.pii import PiiAnalysis, PiiViolation, analyze_sql_pii, apply_redaction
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
    preflight: PreflightEstimate | None = None
    preflight_warnings: list[str] = field(default_factory=list)
    pii_violations: list[PiiViolation] = field(default_factory=list)
    redacted_columns: list[str] = field(default_factory=list)
    suggested_learnings: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


_PREFLIGHT_ELIGIBLE_STATEMENT_TYPES: frozenset[str] = frozenset(
    {"SELECT", "UNION", "INTERSECT", "EXCEPT"}
)


def is_preflight_eligible(validation: ValidationResult | None) -> bool:
    """Return True only for validated SELECT / set-operation queries (never SHOW/DESCRIBE/EXPLAIN)."""
    return (
        validation is not None
        and validation.is_valid
        and validation.statement_type in _PREFLIGHT_ELIGIBLE_STATEMENT_TYPES
    )


def evaluate_preflight_estimate(
    estimate: PreflightEstimate,
    config: Config,
) -> tuple[list[str], str | None]:
    """Evaluate a pre-flight estimate against configured warn/block thresholds.

    Returns ``(warnings, block_reason)``. Unsupported estimates degrade gracefully
    with ``([], None)`` while keeping their diagnostic on ``estimate.diagnostic``.
    """
    if not estimate.supported:
        return [], None

    pf = config.preflight
    warnings: list[str] = []
    block_reasons: list[str] = []

    missing_notes: list[str] = []
    engine_label = estimate.engine or "this backend"

    if estimate.estimated_bytes is not None:
        est_b = estimate.estimated_bytes
        if pf.block_bytes is not None and est_b > pf.block_bytes:
            block_reasons.append(
                f"Estimated scan size {format_byte_size(est_b)} ({est_b:,} bytes) "
                f"exceeds block threshold {format_byte_size(pf.block_bytes)} ({pf.block_bytes:,} bytes)"
            )
        elif pf.warn_bytes is not None and est_b > pf.warn_bytes:
            warnings.append(
                f"Estimated scan size {format_byte_size(est_b)} ({est_b:,} bytes) "
                f"exceeds warn threshold {format_byte_size(pf.warn_bytes)} ({pf.warn_bytes:,} bytes)"
            )
    elif pf.warn_bytes is not None or pf.block_bytes is not None:
        configured = [
            f"warn={format_byte_size(pf.warn_bytes)}" if pf.warn_bytes is not None else "",
            f"block={format_byte_size(pf.block_bytes)}" if pf.block_bytes is not None else "",
        ]
        spec = ", ".join(p for p in configured if p)
        missing_notes.append(
            f"Configured bytes threshold ({spec}) could not be evaluated because "
            f"{engine_label} did not report estimated_bytes."
        )

    if estimate.estimated_rows is not None:
        est_r = estimate.estimated_rows
        if pf.block_rows is not None and est_r > pf.block_rows:
            block_reasons.append(
                f"Estimated rows {est_r:,} exceeds block threshold {pf.block_rows:,}"
            )
        elif pf.warn_rows is not None and est_r > pf.warn_rows:
            warnings.append(
                f"Estimated rows {est_r:,} exceeds warn threshold {pf.warn_rows:,}"
            )
    elif pf.warn_rows is not None or pf.block_rows is not None:
        configured = [
            f"warn={pf.warn_rows:,}" if pf.warn_rows is not None else "",
            f"block={pf.block_rows:,}" if pf.block_rows is not None else "",
        ]
        spec = ", ".join(p for p in configured if p)
        missing_notes.append(
            f"Configured rows threshold ({spec}) could not be evaluated because "
            f"{engine_label} did not report estimated_rows."
        )

    if estimate.estimated_cost is not None:
        est_c = estimate.estimated_cost
        if pf.block_cost is not None and est_c > pf.block_cost:
            block_reasons.append(
                f"Estimated planner cost {est_c:,.2f} exceeds block threshold {pf.block_cost:,.2f}"
            )
        elif pf.warn_cost is not None and est_c > pf.warn_cost:
            warnings.append(
                f"Estimated planner cost {est_c:,.2f} exceeds warn threshold {pf.warn_cost:,.2f}"
            )
    elif pf.warn_cost is not None or pf.block_cost is not None:
        configured = [
            f"warn={pf.warn_cost:,.2f}" if pf.warn_cost is not None else "",
            f"block={pf.block_cost:,.2f}" if pf.block_cost is not None else "",
        ]
        spec = ", ".join(p for p in configured if p)
        missing_notes.append(
            f"Configured cost threshold ({spec}) could not be evaluated because "
            f"{engine_label} did not report estimated_cost."
        )

    if missing_notes:
        existing = estimate.diagnostic.strip()
        additions = [note for note in missing_notes if note not in existing]
        if additions:
            estimate.diagnostic = " ".join([existing, *additions]).strip()

    block_reason = (
        "Blocked by pre-flight cost guardrail: " + "; ".join(block_reasons)
        if block_reasons
        else None
    )
    return warnings, block_reason


def _should_redact_backend_errors(
    checked: QueryResult,
    config: Config,
    *,
    pii_analysis: PiiAnalysis | None = None,
    table_rules: list[TableRule] | None = None,
) -> bool:
    """Return True if backend errors/diagnostics must be sanitized for PII safety."""
    if not config.pii.enabled:
        return False
    if checked.pii_violations:
        return True
    if checked.assumptions is not None and checked.assumptions.referenced_restricted_columns:
        return True
    if pii_analysis is not None:
        return bool(pii_analysis.violations or pii_analysis.referenced_restricted_columns)
    if checked.sql_executed:
        analysis = analyze_sql_pii(
            checked.sql_executed,
            pii_config=config.pii,
            table_rules=table_rules,
            dialect=config.dialect or None,
        )
        return bool(analysis.violations or analysis.referenced_restricted_columns)
    return False


async def run_preflight_check(
    backend: ExecutionBackend,
    checked: QueryResult,
    config: Config,
    *,
    table_rules: list[TableRule] | None = None,
) -> QueryResult:
    """Run backend pre-flight estimation on an already-validated QueryResult."""
    if checked.error or not is_preflight_eligible(checked.validation):
        return checked

    redact_errors = _should_redact_backend_errors(
        checked, config, table_rules=table_rules
    )

    try:
        estimate = await backend.estimate_query_cost(checked.sql_executed)
    except BackendAuthError as exc:
        if redact_errors:
            exc_type = type(exc).__name__
            logger.warning(
                "Pre-flight authentication error ({}; error detail redacted for PII safety)",
                exc_type,
            )
            raise BackendAuthError(
                f"Authentication error during pre-flight ({exc_type}; error detail redacted "
                "because the query references restricted/PII columns)."
            ) from None
        raise
    except Exception as exc:
        if redact_errors:
            exc_type = type(exc).__name__
            logger.warning(
                "Pre-flight estimation failed ({}; error detail redacted for PII safety) and was skipped",
                exc_type,
            )
            diag = (
                f"Pre-flight estimation failed ({exc_type}; error detail redacted "
                "because the query references restricted/PII columns) and was skipped."
            )
        else:
            logger.warning("Pre-flight estimation failed and was skipped: {}", exc)
            diag = f"Pre-flight estimation failed and was skipped: {exc}"
        estimate = PreflightEstimate(
            supported=False,
            engine=type(backend).__name__,
            diagnostic=diag,
        )
    else:
        if redact_errors and not estimate.supported and estimate.diagnostic:
            estimate = PreflightEstimate(
                supported=False,
                engine=estimate.engine,
                estimated_bytes=estimate.estimated_bytes,
                estimated_rows=estimate.estimated_rows,
                estimated_cost=estimate.estimated_cost,
                summary=estimate.summary,
                diagnostic=(
                    "Pre-flight estimation unavailable or failed (diagnostic redacted "
                    "because the query references restricted/PII columns)."
                ),
            )

    warnings, block_reason = evaluate_preflight_estimate(estimate, config)
    checked.preflight = estimate
    checked.preflight_warnings = warnings
    if block_reason:
        checked.error = block_reason
    return checked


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
        pii_config=config.pii,
    )
    suggested = _detect_learnings(validation, assumptions, knowledge_tables or [])

    blocking_filters = [
        v for v in assumptions.filter_violations if is_blocking_violation(v, config)
    ]
    blocking_pii = (
        list(assumptions.pii_violations)
        if config.pii.enabled and config.pii.enforcement == "block"
        else []
    )
    error_parts: list[str] = []
    if blocking_filters:
        error_parts.append(
            "Blocked by knowledge filter policy: "
            + "; ".join(v.message for v in blocking_filters)
        )
    if blocking_pii:
        error_parts.append(
            "Blocked by PII / restricted-column policy: "
            + "; ".join(v.message for v in blocking_pii)
        )
    error_msg: str | None = "; ".join(error_parts) if error_parts else None

    return QueryResult(
        sql_executed=sql_to_run,
        validation=validation,
        assumptions=assumptions,
        assumptions_text=format_assumptions_block(assumptions),
        pii_violations=list(assumptions.pii_violations),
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

    if config.preflight.enabled and is_preflight_eligible(checked.validation):
        checked = await run_preflight_check(
            backend, checked, config, table_rules=table_rules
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

    pii_analysis = (
        analyze_sql_pii(
            checked.sql_executed,
            pii_config=config.pii,
            table_rules=table_rules,
            dialect=config.dialect or None,
        )
        if config.pii.enabled
        else None
    )
    redact_backend_errors = _should_redact_backend_errors(
        checked,
        config,
        pii_analysis=pii_analysis,
        table_rules=table_rules,
    )

    start = time.monotonic()
    try:
        backend_res = await backend.execute(checked.sql_executed, max_rows=fetch_max)
    except BackendAuthError as exc:
        elapsed_ms = int((time.monotonic() - start) * 1000)
        if redact_backend_errors:
            exc_type = type(exc).__name__
            logger.error(
                "Query authentication failed after {}ms ({}; error detail redacted for PII safety)",
                elapsed_ms,
                exc_type,
            )
            raise BackendAuthError(
                f"Authentication error on backend ({exc_type}; error detail redacted "
                "because the query references restricted/PII columns)."
            ) from None
        raise
    except BackendError as exc:
        elapsed_ms = int((time.monotonic() - start) * 1000)
        if redact_backend_errors:
            exc_type = type(exc).__name__
            logger.error(
                "Query execution failed after {}ms ({}; error detail redacted for PII safety)",
                elapsed_ms,
                exc_type,
            )
            error_text = (
                f"Query execution failed on backend ({exc_type}; error detail redacted "
                "because the query references restricted/PII columns)."
            )
        else:
            logger.error("Query execution failed after {}ms: {}", elapsed_ms, exc)
            error_text = _format_db_error(str(exc))
        return QueryResult(
            sql_executed=checked.sql_executed,
            execution_time_ms=elapsed_ms,
            validation=checked.validation,
            assumptions=checked.assumptions,
            assumptions_text=checked.assumptions_text,
            preflight=checked.preflight,
            preflight_warnings=checked.preflight_warnings,
            pii_violations=checked.pii_violations,
            error=error_text,
        )
    except Exception as exc:
        elapsed_ms = int((time.monotonic() - start) * 1000)
        if redact_backend_errors:
            exc_type = type(exc).__name__
            logger.error(
                "Query execution failed after {}ms ({}; error detail redacted for PII safety)",
                elapsed_ms,
                exc_type,
            )
            error_text = (
                f"Query execution failed on backend ({exc_type}; error detail redacted "
                "because the query references restricted/PII columns)."
            )
        else:
            logger.error("Query execution failed after {}ms: {}", elapsed_ms, exc)
            error_text = _format_db_error(str(exc))
        return QueryResult(
            sql_executed=checked.sql_executed,
            execution_time_ms=elapsed_ms,
            validation=checked.validation,
            assumptions=checked.assumptions,
            assumptions_text=checked.assumptions_text,
            preflight=checked.preflight,
            preflight_warnings=checked.preflight_warnings,
            pii_violations=checked.pii_violations,
            error=error_text,
        )

    elapsed_ms = backend_res.execution_time_ms or int((time.monotonic() - start) * 1000)
    truncated = backend_res.truncated or (
        backend_res.is_structured
        and backend_res.row_count >= effective_limit
        and not (validation and validation.has_limit)
    )

    rows = backend_res.rows
    raw_text = backend_res.raw_text
    redacted_columns: list[str] = []
    if (
        config.pii.enabled
        and config.pii.redaction in ("redact", "hash")
        and pii_analysis is not None
    ):
        rows, raw_text, redacted_columns = apply_redaction(
            backend_res.columns,
            backend_res.rows,
            backend_res.raw_text,
            pii_analysis,
            config.pii,
        )

    result = QueryResult(
        columns=backend_res.columns,
        rows=rows,
        row_count=backend_res.row_count,
        truncated=truncated,
        raw_text=raw_text,
        execution_time_ms=elapsed_ms,
        sql_executed=checked.sql_executed,
        validation=checked.validation,
        assumptions=checked.assumptions,
        assumptions_text=checked.assumptions_text,
        preflight=checked.preflight,
        preflight_warnings=checked.preflight_warnings,
        pii_violations=checked.pii_violations,
        redacted_columns=redacted_columns,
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
