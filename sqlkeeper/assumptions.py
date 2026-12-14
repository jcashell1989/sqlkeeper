"""Structured assumption extraction and knowledge-driven SQL guardrails."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import sqlglot
from sqlglot import exp
from sqlglot.errors import OptimizeError
from sqlglot.optimizer.scope import Scope, ScopeType, build_scope

from sqlkeeper.validator import (
    extract_tables,
    format_table_expr,
    is_system_table,
    table_matches,
)

if TYPE_CHECKING:
    from collections.abc import Iterable


@dataclass
class TableRule:
    """Knowledge-driven guardrail rule for a table (partition keys / required filters)."""

    table: str
    partition_by: list[str] = field(default_factory=list)
    required_filters: list[str] = field(default_factory=list)


@dataclass
class FilterViolation:
    """A missing partition or required filter detected on a specific table reference."""

    table: str
    column: str
    rule_type: str  # "partition_by" or "required_filter"
    message: str
    alias: str | None = None


@dataclass
class Assumptions:
    tables_used: list[str] = field(default_factory=list)
    join_logic: list[str] = field(default_factory=list)
    filters_applied: list[str] = field(default_factory=list)
    date_interpretation: str | None = None
    ambiguous_terms: list[dict] = field(default_factory=list)
    unknowns: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    filter_violations: list[FilterViolation] = field(default_factory=list)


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


# ---------------------------------------------------------------------------
# Scope-aware filter resolution helpers
# ---------------------------------------------------------------------------


def _safe_selected_sources(
    scope: Scope,
) -> dict[str, tuple[exp.Expression, exp.Expression | Scope]]:
    """Return selected sources for ``scope``, tolerating duplicate unaliased table names."""
    try:
        return dict(scope.selected_sources)
    except OptimizeError:
        result: dict[str, tuple[exp.Expression, exp.Expression | Scope]] = {}
        seen_counts: dict[str, int] = {}
        for name, node in scope.references:
            count = seen_counts.get(name, 0) + 1
            seen_counts[name] = count
            key = name if count == 1 else f"{name}_{count}"
            if isinstance(node, exp.Table) and (node.db or node.catalog):
                source: exp.Expression | Scope = node
            else:
                source = scope.sources.get(key) or scope.sources.get(name) or node
            result[key] = (node, source)
        return result


def _column_qualifier_parts(col: exp.Column) -> list[str]:
    """Return lowercased table/schema/catalog qualifier parts preceding the column name."""
    return [p.name.lower() for p in col.parts[:-1] if p.name]


def _source_matches_qualifier(
    source_key: str,
    node: exp.Expression,
    source: exp.Expression | Scope,
    qual_parts: list[str],
) -> bool:
    """Return True if ``qual_parts`` can legally refer to ``(source_key, node, source)``."""
    explicit_alias = getattr(node, "alias", "") or ""
    if explicit_alias:
        return qual_parts == [explicit_alias.lower()]

    if isinstance(source, exp.Table):
        table_parts = [p.lower() for p in (source.catalog, source.db, source.name) if p]
        if not table_parts or len(qual_parts) > len(table_parts):
            return False
        return table_parts[-len(qual_parts) :] == qual_parts

    ref_name = (getattr(node, "name", "") or source_key).lower()
    return qual_parts == [ref_name]


def _resolve_column_in_scope(
    col: exp.Column,
    scope: Scope,
) -> tuple[str | None, bool]:
    """Resolve ``col`` against ``scope.selected_sources``.

    Returns ``(source_key, is_ambiguous)``.
    - ``(key, False)``: unambiguously belongs to ``key``.
    - ``(None, True)``: ambiguous across multiple sources in ``scope``.
    - ``(None, False)``: does not match any source in ``scope`` (may be outer/correlated).
    """
    selected = _safe_selected_sources(scope)
    if not selected:
        return None, False

    qual_parts = _column_qualifier_parts(col)
    if not qual_parts:
        if len(selected) == 1:
            return next(iter(selected.keys())), False
        return None, True

    matches = [
        key
        for key, (node, source) in selected.items()
        if _source_matches_qualifier(key, node, source, qual_parts)
    ]
    if len(matches) == 1:
        return matches[0], False
    if len(matches) > 1:
        return None, True
    return None, False


def _iter_shallow_columns(root_expr: exp.Expression) -> list[exp.Column]:
    """Collect exp.Column nodes inside ``root_expr`` without entering nested query scopes."""
    cols: list[exp.Column] = []

    def _walk(node: exp.Expression) -> None:
        if isinstance(node, exp.Column):
            cols.append(node)
            return
        if isinstance(node, (exp.Select, exp.Union, exp.Subquery)):
            return
        for child in node.iter_expressions():
            _walk(child)

    _walk(root_expr)
    return cols


def _is_cross_source_column_eq(
    col: exp.Column,
    resolved_key: str,
    scope: Scope,
) -> bool:
    """Return True if ``col`` is only compared directly to a column of another source via ``=``."""
    parent = col.parent
    if not isinstance(parent, exp.EQ):
        return False
    other = parent.expression if parent.this is col else parent.this
    if not isinstance(other, exp.Column):
        return False
    other_key, other_ambig = _resolve_column_in_scope(other, scope)
    if other_ambig:
        return True
    return other_key is not None and other_key != resolved_key


def _join_target_source_keys(join: exp.Join, scope: Scope) -> set[str]:
    """Return the selected_sources key(s) corresponding to the right-hand table of ``join``."""
    target = join.this
    keys: set[str] = set()
    for key, (node, _src) in _safe_selected_sources(scope).items():
        if node is target:
            keys.add(key)
    return keys


def _collect_scope_filters(
    root_scope: Scope,
) -> tuple[
    dict[int, dict[str, set[str]]],
    dict[int, set[str]],
    dict[int, list[tuple[Scope, str]]],
]:
    """Analyze every scope to collect per-source filtered columns and consumer edges.

    Returns:
        - ``direct_filters``: ``id(scope) -> {source_key: {col_lower, ...}}``
        - ``ambiguous_cols``: ``id(scope) -> {col_lower, ...}`` (filtered columns that could
          not be attributed unambiguously to a single source in that scope)
        - ``consumers``: ``id(child_scope) -> [(parent_scope, parent_source_key), ...]``
    """
    direct_filters: dict[int, dict[str, set[str]]] = {}
    ambiguous_cols: dict[int, set[str]] = {}
    consumers: dict[int, list[tuple[Scope, str]]] = {}

    scopes = list(root_scope.traverse())
    for scope in scopes:
        sid = id(scope)
        selected = _safe_selected_sources(scope)
        direct_filters[sid] = {k: set() for k in selected}
        ambiguous_cols[sid] = set()

        # Record consumer edges from this scope to any CTE / derived-table child scope
        for key, (_node, src) in selected.items():
            if isinstance(src, Scope):
                consumers.setdefault(id(src), []).append((scope, key))

    for scope in scopes:
        sid = id(scope)
        expr = scope.expression
        if not isinstance(expr, exp.Select):
            continue

        # 1. Scope's own WHERE clause
        where = expr.args.get("where")
        if where is not None:
            for col in _iter_shallow_columns(where):
                col_name = col.name.lower()
                if not col_name:
                    continue
                key, is_ambig = _resolve_column_in_scope(col, scope)
                if key is not None:
                    if not _is_cross_source_column_eq(col, key, scope):
                        direct_filters[sid][key].add(col_name)
                elif is_ambig:
                    ambiguous_cols[sid].add(col_name)
                else:
                    # Correlated column referencing an enclosing scope inside a WHERE subquery
                    _record_correlated_filter(col, scope, direct_filters)

        # 2. JOIN ... ON clauses (filtering predicates only, respecting outer-join semantics)
        for join in expr.args.get("joins") or []:
            on_clause = join.args.get("on")
            if on_clause is None:
                continue
            side = (join.side or "").upper()
            if side == "FULL":
                # FULL OUTER JOIN ON does not filter scanned rows from either side
                continue
            target_keys = _join_target_source_keys(join, scope)
            for col in _iter_shallow_columns(on_clause):
                col_name = col.name.lower()
                if not col_name:
                    continue
                key, is_ambig = _resolve_column_in_scope(col, scope)
                if key is None or is_ambig:
                    continue
                if side == "LEFT" and key not in target_keys:
                    continue
                if side == "RIGHT" and key in target_keys:
                    continue
                if _is_cross_source_column_eq(col, key, scope):
                    continue
                direct_filters[sid][key].add(col_name)

    return direct_filters, ambiguous_cols, consumers


def _record_correlated_filter(
    col: exp.Column,
    child_scope: Scope,
    direct_filters: dict[int, dict[str, set[str]]],
) -> None:
    """If ``child_scope`` lives inside an ancestor's WHERE, attribute correlated refs to it."""
    col_name = col.name.lower()
    if not col_name:
        return
    # Require explicit qualifier on correlated references so unqualified typos don't silence outer rules
    if not _column_qualifier_parts(col):
        return
    ancestor = child_scope.parent
    cur_expr = child_scope.expression
    while ancestor is not None:
        ancestor_where = (
            ancestor.expression.args.get("where")
            if isinstance(ancestor.expression, exp.Select)
            else None
        )
        in_ancestor_where = ancestor_where is not None and _is_descendant(
            cur_expr, ancestor_where
        )
        key, is_ambig = _resolve_column_in_scope(col, ancestor)
        if key is not None and not is_ambig:
            if in_ancestor_where:
                direct_filters.setdefault(id(ancestor), {}).setdefault(key, set()).add(
                    col_name
                )
            return
        cur_expr = ancestor.expression
        ancestor = ancestor.parent


def _is_descendant(node: exp.Expression, potential_ancestor: exp.Expression) -> bool:
    cur = node
    while cur is not None:
        if cur is potential_ancestor:
            return True
        cur = cur.parent
    return False


def _projected_output_names(
    scope: Scope,
    source_key: str,
    col_name_lower: str,
) -> list[str]:
    """Return output column names in ``scope`` that pass through ``(source_key, col_name_lower)``.

    Returns an empty list if the scope blocks simple predicate pushdown (e.g., LIMIT/OFFSET,
    window functions) or does not project the column cleanly.
    """
    expr = scope.expression
    if not isinstance(expr, exp.Select):
        return []
    if expr.args.get("limit") is not None or expr.args.get("offset") is not None:
        return []
    if expr.find(exp.Window) is not None:
        return []

    selected = _safe_selected_sources(scope)
    outputs: list[str] = []
    for projection in expr.expressions:
        # Plain SELECT * (unambiguous only when scope has a single source)
        if isinstance(projection, exp.Star):
            if len(selected) == 1:
                outputs.append(col_name_lower)
            continue

        # Qualified SELECT alias.*
        if isinstance(projection, exp.Column) and isinstance(projection.this, exp.Star):
            qual_parts = _column_qualifier_parts(projection)
            node, source = selected[source_key]
            if qual_parts and _source_matches_qualifier(
                source_key, node, source, qual_parts
            ):
                outputs.append(col_name_lower)
            continue

        # Direct column projection `col` or `col AS alias`
        target_col: exp.Column | None = None
        out_name = ""
        if isinstance(projection, exp.Alias) and isinstance(projection.this, exp.Column):
            target_col = projection.this
            out_name = projection.alias.lower()
        elif isinstance(projection, exp.Column):
            target_col = projection
            out_name = projection.name.lower()

        if target_col is None or not out_name:
            continue
        if target_col.name.lower() != col_name_lower:
            continue
        resolved_key, is_ambig = _resolve_column_in_scope(target_col, scope)
        if not is_ambig and resolved_key == source_key:
            outputs.append(out_name)

    return outputs


def _is_filter_satisfied(
    scope: Scope,
    source_key: str,
    col_name_lower: str,
    direct_filters: dict[int, dict[str, set[str]]],
    consumers: dict[int, list[tuple[Scope, str]]],
    visited: set[tuple[int, str, str]],
) -> bool:
    """Return True if ``(source_key, col_name_lower)`` is filtered in ``scope`` or all consumers."""
    state_key = (id(scope), source_key, col_name_lower)
    if state_key in visited:
        return False
    visited.add(state_key)

    if col_name_lower in direct_filters.get(id(scope), {}).get(source_key, set()):
        return True

    # If this scope is a UNION branch inside a CTE / derived table, check the enclosing union scope.
    if (
        scope.scope_type == ScopeType.UNION
        and scope.parent is not None
        and scope.parent.scope_type in (ScopeType.CTE, ScopeType.DERIVED_TABLE)
    ):
        union_consumers = consumers.get(id(scope.parent), [])
        if not union_consumers:
            return False
        out_names = _projected_output_names(scope, source_key, col_name_lower)
        if not out_names:
            return False
        return all(
            any(
                _is_filter_satisfied(
                    consumer_scope,
                    consumer_key,
                    out_col,
                    direct_filters,
                    consumers,
                    set(visited),
                )
                for out_col in out_names
            )
            for consumer_scope, consumer_key in union_consumers
        )

    # If this scope is a CTE or derived table, check whether every consumer filters
    # an unmodified projected column corresponding to `(source_key, col_name_lower)`.
    if scope.scope_type in (ScopeType.CTE, ScopeType.DERIVED_TABLE):
        scope_consumers = consumers.get(id(scope), [])
        if not scope_consumers:
            return False
        out_names = _projected_output_names(scope, source_key, col_name_lower)
        if not out_names:
            return False
        return all(
            any(
                _is_filter_satisfied(
                    consumer_scope,
                    consumer_key,
                    out_col,
                    direct_filters,
                    consumers,
                    set(visited),
                )
                for out_col in out_names
            )
            for consumer_scope, consumer_key in scope_consumers
        )

    return False


def _evaluate_table_rules(
    stmt: exp.Expression,
    table_rules: list[TableRule],
) -> list[FilterViolation]:
    """Evaluate partition and required-filter rules per table reference and query scope."""
    if not table_rules:
        return []

    root_scope = build_scope(stmt)
    if root_scope is None:
        return []

    direct_filters, ambiguous_cols, consumers = _collect_scope_filters(root_scope)
    violations: list[FilterViolation] = []
    warned: set[tuple[int, str, str, str, str]] = set()

    for scope in root_scope.traverse():
        sid = id(scope)
        for source_key, (node, source) in _safe_selected_sources(scope).items():
            if not isinstance(source, exp.Table):
                continue

            table_name = format_table_expr(source)
            if not table_name:
                continue
            explicit_alias = (getattr(node, "alias", "") or "").strip() or None
            qualifier_hint = explicit_alias or table_name

            for rule in table_rules:
                if not table_matches(table_name, rule.table):
                    continue

                checks: list[tuple[str, str]] = [
                    ("partition_by", col) for col in rule.partition_by
                ] + [("required_filter", col) for col in rule.required_filters]

                for rule_type, req_col in checks:
                    col_lower = req_col.lower()
                    dedup_key = (sid, source_key, table_name.lower(), col_lower, rule_type)
                    if dedup_key in warned:
                        continue

                    if _is_filter_satisfied(
                        scope,
                        source_key,
                        col_lower,
                        direct_filters,
                        consumers,
                        set(),
                    ):
                        continue

                    warned.add(dedup_key)
                    target_desc = (
                        f"Table '{table_name}' (alias '{explicit_alias}')"
                        if explicit_alias
                        else f"Table '{table_name}'"
                    )
                    if col_lower in ambiguous_cols.get(sid, set()):
                        ambiguity_note = (
                            f" (unqualified '{req_col}' in a multi-table query is ambiguous "
                            f"— qualify it as '{qualifier_hint}.{req_col}')"
                        )
                    else:
                        ambiguity_note = ""

                    if rule_type == "partition_by":
                        msg = (
                            f"{target_desc} is partitioned by '{req_col}' — no filter on "
                            f"'{req_col}' detected in WHERE clause.{ambiguity_note}"
                        )
                    else:
                        msg = (
                            f"{target_desc} requires a filter on '{req_col}' — no filter on "
                            f"'{req_col}' detected in WHERE clause.{ambiguity_note}"
                        )

                    violations.append(
                        FilterViolation(
                            table=table_name,
                            column=req_col,
                            rule_type=rule_type,
                            message=msg,
                            alias=explicit_alias,
                        )
                    )

    return violations


# ---------------------------------------------------------------------------
# Main extraction entrypoint
# ---------------------------------------------------------------------------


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

    # Extract WHERE filters
    for where in stmt.find_all(exp.Where):
        assumptions.filters_applied.append(where.this.sql(dialect=norm_dialect))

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

    # Scope-aware knowledge-driven partition & required-filter guardrails
    violations = _evaluate_table_rules(stmt, table_rules)
    assumptions.filter_violations = violations
    for v in violations:
        assumptions.warnings.append(v.message)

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
