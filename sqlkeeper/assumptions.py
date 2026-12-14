"""Structured assumption extraction and knowledge-driven SQL guardrails."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import sqlglot
from sqlglot import exp

from sqlkeeper.validator import extract_tables, is_system_table, table_matches

if TYPE_CHECKING:
    from collections.abc import Iterable


@dataclass
class TableRule:
    """Knowledge-driven guardrail rule for a table (partition keys / required filters)."""

    table: str
    partition_by: list[str] = field(default_factory=list)
    required_filters: list[str] = field(default_factory=list)


@dataclass
class Assumptions:
    tables_used: list[str] = field(default_factory=list)
    join_logic: list[str] = field(default_factory=list)
    filters_applied: list[str] = field(default_factory=list)
    date_interpretation: str | None = None
    ambiguous_terms: list[dict] = field(default_factory=list)
    unknowns: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def rules_from_entries(entries: Iterable[object]) -> list[TableRule]:
    """Build TableRule objects from KnowledgeEntry-like objects with metadata."""
    rules: list[TableRule] = []
    for entry in entries:
        meta = getattr(entry, "metadata", None) or {}
        # Support per-table rules dict (used by multi-table domain_catalog files)
        per_table = meta.get("table_rules")
        if isinstance(per_table, dict):
            for tbl, cfg in per_table.items():
                if not isinstance(cfg, dict):
                    continue
                p_by = _as_str_list(cfg.get("partition_by"))
                r_flt = _as_str_list(cfg.get("required_filters"))
                if tbl and (p_by or r_flt):
                    rules.append(
                        TableRule(
                            table=str(tbl),
                            partition_by=p_by,
                            required_filters=r_flt,
                        )
                    )

        # Support entry-level partition_by / required_filters applying to entry.tables
        tables = getattr(entry, "tables", None) or meta.get("tables") or []
        partition_by = _as_str_list(meta.get("partition_by"))
        required_filters = _as_str_list(meta.get("required_filters"))
        if not partition_by and not required_filters:
            continue
        for tbl in tables:
            if tbl:
                rules.append(
                    TableRule(
                        table=str(tbl),
                        partition_by=list(partition_by),
                        required_filters=list(required_filters),
                    )
                )
    return rules


def _as_str_list(val: object) -> list[str]:
    if val is None:
        return []
    if isinstance(val, str):
        return [val] if val.strip() else []
    if isinstance(val, (list, tuple, set)):
        return [str(v) for v in val if str(v).strip()]
    return []


def extract_assumptions(
    sql: str,
    knowledge_tables: list[str] | None = None,
    *,
    dialect: str | None = None,
    table_rules: list[TableRule] | None = None,
) -> Assumptions:
    """Parse SQL with sqlglot and extract assumptions and knowledge-driven warnings."""
    assumptions = Assumptions()
    knowledge_tables = knowledge_tables or []
    table_rules = table_rules or []
    norm_dialect = dialect.strip().lower() if dialect and dialect.strip() else None

    try:
        parsed = sqlglot.parse(sql, dialect=norm_dialect)
    except Exception:
        assumptions.warnings.append("Could not parse SQL for assumption extraction")
        return assumptions

    statements = [s for s in parsed if s is not None]
    if not statements:
        return assumptions

    stmt = statements[0]

    # Extract real table references (excluding CTE aliases, unified 1/2/3-part names)
    assumptions.tables_used = extract_tables(stmt)

    # Extract full JOIN ON / USING expressions
    for join in stmt.find_all(exp.Join):
        on_clause = join.args.get("on")
        if on_clause is not None:
            assumptions.join_logic.append(on_clause.sql(dialect=norm_dialect))
        using_cols = join.args.get("using")
        if using_cols:
            cols_sql = ", ".join(c.sql(dialect=norm_dialect) for c in using_cols)
            assumptions.join_logic.append(f"USING ({cols_sql})")

    # Extract WHERE filters and collect filtered column names
    where_columns: set[str] = set()
    for where in stmt.find_all(exp.Where):
        assumptions.filters_applied.append(where.this.sql(dialect=norm_dialect))
        for col in where.find_all(exp.Column):
            if col.name:
                where_columns.add(col.name.lower())

    # Collect partition columns from matching rules to aid date filter detection
    rule_partition_cols: set[str] = set()
    for table in assumptions.tables_used:
        for rule in table_rules:
            if table_matches(table, rule.table):
                rule_partition_cols.update(c.lower() for c in rule.partition_by)

    # Detect date-related filters inside WHERE clauses
    temporal_cols = {
        "dt",
        "date",
        "ds",
        "event_date",
        "order_date",
        "created_at",
        "updated_at",
        "event_time",
        "timestamp",
    } | rule_partition_cols

    for where in stmt.find_all(exp.Where):
        for col in where.find_all(exp.Column):
            if col.name and col.name.lower() in temporal_cols:
                parent = col.parent
                if parent and isinstance(
                    parent,
                    (exp.EQ, exp.NEQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Between, exp.In),
                ):
                    assumptions.date_interpretation = (
                        f"Date filter on '{col.name}': {parent.sql(dialect=norm_dialect)}"
                    )
                    break
        if assumptions.date_interpretation:
            break

    # Check for tables not in knowledge (trailing path-segment match, no raw substring match)
    for table in assumptions.tables_used:
        if is_system_table(table):
            continue
        if not any(table_matches(table, kt) for kt in knowledge_tables):
            assumptions.unknowns.append(
                f"Table '{table}' not found in knowledge base — verify it exists"
            )

    # Knowledge-driven partition & required-filter guardrail warnings
    warned: set[tuple[str, str]] = set()
    for table in assumptions.tables_used:
        for rule in table_rules:
            if not table_matches(table, rule.table):
                continue

            for part_col in rule.partition_by:
                key = (table.lower(), part_col.lower())
                if part_col.lower() not in where_columns and key not in warned:
                    warned.add(key)
                    assumptions.warnings.append(
                        f"Table '{table}' is partitioned by '{part_col}' — no filter on "
                        f"'{part_col}' detected in WHERE clause."
                    )

            for req_col in rule.required_filters:
                key = (table.lower(), req_col.lower())
                if req_col.lower() not in where_columns and key not in warned:
                    warned.add(key)
                    assumptions.warnings.append(
                        f"Table '{table}' requires a filter on '{req_col}' — no filter on "
                        f"'{req_col}' detected in WHERE clause."
                    )

    return assumptions


def format_assumptions_block(assumptions: Assumptions) -> str:
    """Format assumptions as structured text for MCP responses."""
    lines = ["## Query Assumptions"]

    if assumptions.tables_used:
        lines.append("\n**Tables used:**")
        for t in assumptions.tables_used:
            lines.append(f"- `{t}`")

    if assumptions.join_logic:
        lines.append("\n**Join logic:**")
        for j in assumptions.join_logic:
            lines.append(f"- `{j}`")

    if assumptions.filters_applied:
        lines.append("\n**Filters:**")
        for f in assumptions.filters_applied:
            lines.append(f"- `{f}`")

    if assumptions.date_interpretation:
        lines.append(f"\n**Date handling:** {assumptions.date_interpretation}")

    if assumptions.ambiguous_terms:
        lines.append("\n**Ambiguous terms:**")
        for term in assumptions.ambiguous_terms:
            lines.append(
                f"- '{term.get('term')}' → resolved to `{term.get('resolved_to')}` "
                f"(alternatives: {term.get('alternatives', [])})"
            )

    if assumptions.unknowns:
        lines.append("\n**Unknowns:**")
        for u in assumptions.unknowns:
            lines.append(f"- {u}")

    if assumptions.warnings:
        lines.append("\n**Warnings:**")
        for w in assumptions.warnings:
            lines.append(f"- ⚠ {w}")

    return "\n".join(lines)
