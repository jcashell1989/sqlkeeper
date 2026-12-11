"""Structured assumption extraction from SQL queries."""

from __future__ import annotations

from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp


@dataclass
class Assumptions:
    tables_used: list[str] = field(default_factory=list)
    join_logic: list[str] = field(default_factory=list)
    filters_applied: list[str] = field(default_factory=list)
    date_interpretation: str | None = None
    ambiguous_terms: list[dict] = field(default_factory=list)
    unknowns: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def extract_assumptions(sql: str, knowledge_tables: list[str] | None = None) -> Assumptions:
    """Parse SQL with sqlglot and extract assumptions about what the query does."""
    assumptions = Assumptions()
    knowledge_tables = knowledge_tables or []

    try:
        parsed = sqlglot.parse(sql, dialect="trino")
    except Exception:
        assumptions.warnings.append("Could not parse SQL for assumption extraction")
        return assumptions

    if not parsed or parsed[0] is None:
        return assumptions

    stmt = parsed[0]

    # Extract tables
    for table in stmt.find_all(exp.Table):
        parts = []
        if table.db:
            parts.append(table.db)
        if table.name:
            parts.append(table.name)
        full_name = ".".join(parts) if parts else ""
        if full_name and full_name not in assumptions.tables_used:
            assumptions.tables_used.append(full_name)

    # Extract join conditions
    for join in stmt.find_all(exp.Join):
        on_clause = join.find(exp.EQ)
        if on_clause:
            assumptions.join_logic.append(on_clause.sql(dialect="trino"))

    # Extract WHERE filters
    for where in stmt.find_all(exp.Where):
        assumptions.filters_applied.append(where.this.sql(dialect="trino"))

    # Detect date-related filters
    for col in stmt.find_all(exp.Column):
        if col.name in ("dt", "date", "created_at", "updated_at", "event_time"):
            # Look for comparisons involving this column
            parent = col.parent
            if parent and isinstance(parent, (exp.EQ, exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Between)):
                assumptions.date_interpretation = (
                    f"Date filter on '{col.name}': {parent.sql(dialect='trino')}"
                )
                break

    # Check for tables not in knowledge
    for table in assumptions.tables_used:
        table_base = table.split(".")[-1]
        if not any(table_base in kt for kt in knowledge_tables):
            assumptions.unknowns.append(
                f"Table '{table}' not found in knowledge base — verify it exists"
            )

    # Add warnings for common pitfalls
    if not any("dt" in f or "date" in f for f in assumptions.filters_applied) and any(
        "fact_" in t for t in assumptions.tables_used
    ):
        assumptions.warnings.append(
            "No date filter detected on fact table — this may scan a large amount of data. "
            "Consider filtering on 'dt' partition column."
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
