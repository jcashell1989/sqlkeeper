"""Structured assumption extraction and knowledge-driven SQL guardrails."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import Scope, ScopeType, build_scope

from sqlkeeper.pii import PiiViolation, _parse_duckdb_with_dot_spans, analyze_query_pii
from sqlkeeper.validator import (
    extract_tables,
    format_table_expr,
    is_system_table,
    normalize_table_name,
    table_matches,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from sqlkeeper.config import PiiConfig


@dataclass
class TableRule:
    """Knowledge-driven guardrail rule for a table (partition keys / required filters / restricted columns)."""

    table: str
    partition_by: list[str] = field(default_factory=list)
    required_filters: list[str] = field(default_factory=list)
    restricted_columns: list[str] = field(default_factory=list)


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
    pii_violations: list[PiiViolation] = field(default_factory=list)
    referenced_restricted_columns: list[str] = field(default_factory=list)


def _merge_col_lists(*lists: list[str]) -> list[str]:
    merged: list[str] = []
    seen: set[str] = set()
    for items in lists:
        for item in items:
            cleaned = item.strip()
            key = cleaned.lower()
            if cleaned and key not in seen:
                seen.add(key)
                merged.append(cleaned)
    return merged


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
                r_cols = _merge_col_lists(
                    _as_str_list(cfg.get("restricted_columns")),
                    _as_str_list(cfg.get("pii_columns")),
                )
                if tbl and (p_by or r_flt or r_cols):
                    rules.append(
                        TableRule(
                            table=str(tbl),
                            partition_by=p_by,
                            required_filters=r_flt,
                            restricted_columns=r_cols,
                        )
                    )

        # Support entry-level partition_by / required_filters / restricted_columns applying to entry.tables
        tables = getattr(entry, "tables", None) or meta.get("tables") or []
        partition_by = _as_str_list(meta.get("partition_by"))
        required_filters = _as_str_list(meta.get("required_filters"))
        restricted_columns = _merge_col_lists(
            _as_str_list(meta.get("restricted_columns")),
            _as_str_list(meta.get("pii_columns")),
        )
        if not partition_by and not required_filters and not restricted_columns:
            continue
        for tbl in tables:
            if tbl:
                rules.append(
                    TableRule(
                        table=str(tbl),
                        partition_by=list(partition_by),
                        required_filters=list(required_filters),
                        restricted_columns=list(restricted_columns),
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
    """Return all referenced sources in ``scope``, including SEMI/ANTI joins and duplicate names.

    Unlike ``scope.selected_sources``, this preserves right-hand tables of ``SEMI JOIN``
    and ``ANTI JOIN`` (which sqlglot omits from ``selected_sources``) and tolerates
    multiple unaliased tables sharing the same bare name across schemas.
    """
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
    """Resolve ``col`` against all referenced sources in ``scope``.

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


def _resolve_columns_with_counts(
    expr: exp.Expression,
    scope: Scope,
) -> tuple[dict[tuple[str, str], int], set[str]]:
    """Resolve shallow columns in ``expr`` to ``{(source_key, col_lower): occurrence_count}``."""
    counts: dict[tuple[str, str], int] = {}
    ambiguous: set[str] = set()
    for col in _iter_shallow_columns(expr):
        col_name = col.name.lower()
        if not col_name:
            continue
        key, is_ambig = _resolve_column_in_scope(col, scope)
        if key is not None:
            pair = (key, col_name)
            counts[pair] = counts.get(pair, 0) + 1
        elif is_ambig:
            ambiguous.add(col_name)
    return counts, ambiguous


def _resolve_columns_in_expr(
    expr: exp.Expression,
    scope: Scope,
) -> tuple[set[tuple[str, str]], set[str]]:
    """Resolve all shallow columns in ``expr`` to ``(source_key, col_lower)`` pairs."""
    counts, ambiguous = _resolve_columns_with_counts(expr, scope)
    return set(counts), ambiguous


def _merge_filter_maps(
    left: dict[str, set[str]],
    right: dict[str, set[str]],
    *,
    intersect: bool,
) -> dict[str, set[str]]:
    if intersect:
        shared_keys = set(left) & set(right)
        return {k: left[k] & right[k] for k in shared_keys if left[k] & right[k]}
    merged: dict[str, set[str]] = {k: set(v) for k, v in left.items()}
    for k, vals in right.items():
        merged.setdefault(k, set()).update(vals)
    return merged


_BINARY_COMPARISON_TYPES = (
    exp.EQ,
    exp.NEQ,
    exp.GT,
    exp.GTE,
    exp.LT,
    exp.LTE,
    exp.NullSafeEQ,
    exp.Like,
    exp.ILike,
)

_NESTED_PREDICATE_TYPES = (
    exp.And,
    exp.Or,
    exp.Not,
    exp.Between,
    exp.In,
    exp.Is,
    exp.Exists,
    exp.Case,
    exp.If,
    *_BINARY_COMPARISON_TYPES,
)


def _unwrap_parens(node: exp.Expression) -> exp.Expression:
    while isinstance(node, exp.Paren):
        node = node.this
    return node


def _contains_nested_predicate(expr: exp.Expression) -> bool:
    """Return True if ``expr`` contains Boolean/comparison/conditional subexpressions."""
    return any(isinstance(node, _NESTED_PREDICATE_TYPES) for node in expr.walk())


def _is_true_boolean_literal(expr: exp.Expression) -> bool:
    unwrapped = _unwrap_parens(expr)
    return isinstance(unwrapped, exp.Boolean) and bool(unwrapped.this)


def _subquery_references_outer(
    subquery_node: exp.Expression,
    outer_scope: Scope,
    target_pairs: set[tuple[str, str]],
) -> bool:
    """Return True if a subquery inside a comparison/IN references outer scope columns.

    Catches correlated bypasses like ``tenant = (SELECT o.tenant)`` and
    ``tenant IN (SELECT tenant)`` (where the inner SELECT has no FROM clause or
    references an enclosing alias/column).
    """
    inner = subquery_node.this if isinstance(subquery_node, exp.Subquery) else subquery_node
    inner_root = build_scope(inner)
    if inner_root is None:
        # Conservatively treat unanalyzable subqueries as potentially correlated
        return True

    target_col_names = {col for _, col in target_pairs}
    for sub in inner_root.traverse():
        sub_sources = _safe_selected_sources(sub)
        if not isinstance(sub.expression, exp.Select):
            continue
        for child in sub.expression.iter_expressions():
            for col in _iter_shallow_columns(child):
                col_name = col.name.lower()
                if not col_name:
                    continue
                qual_parts = _column_qualifier_parts(col)
                if qual_parts:
                    # Qualified column that does not belong to this inner scope is a correlated outer ref
                    sub_key, sub_amb = _resolve_column_in_scope(col, sub)
                    if sub_key is None and not sub_amb:
                        return True
                else:
                    # Unqualified column in a FROM-less subquery (`SELECT tenant`) always resolves outer;
                    # an unqualified column matching the outer target column name in a subquery with
                    # unknown schema (`SELECT tenant FROM dummy`) can also correlate to outer.
                    if not sub_sources or col_name in target_col_names:
                        return True
    return False


def _expr_has_correlated_subquery(
    expr: exp.Expression,
    outer_scope: Scope,
    target_pairs: set[tuple[str, str]],
) -> bool:
    for node in expr.walk():
        if isinstance(node, (exp.Subquery, exp.Select, exp.Union)) and _subquery_references_outer(
            node, outer_scope, target_pairs
        ):
            return True
    return False


def _extract_predicate_filters(
    predicate: exp.Expression | None,
    scope: Scope,
    *,
    allowed_keys: set[str] | None = None,
    excluded_keys: set[str] | None = None,
    correlated_target: tuple[Scope, dict[int, dict[str, set[str]]]] | None = None,
    subquery_scopes: dict[int, Scope] | None = None,
) -> tuple[dict[str, set[str]], set[str]]:
    """Extract columns guaranteed to be restricted by ``predicate`` in ``scope``.

    Respects Boolean logic:
    - ``AND`` unions guaranteed filters from both operands.
    - ``OR`` intersects guaranteed filters across both branches so ``tenant = 1 OR id > 0``
      does NOT satisfy a required ``tenant`` filter, whereas ``tenant = 1 OR tenant = 2`` does.
    - Rejects trivial self-comparisons (e.g. ``tenant = tenant``, ``tenant >= tenant``,
      ``tenant BETWEEN tenant AND tenant``, ``tenant IN (tenant)``) and bare cross-source
      join equalities (``o.tenant = c.tenant``).
    """
    if predicate is None:
        return {}, set()

    while isinstance(predicate, exp.Paren):
        predicate = predicate.this

    if isinstance(predicate, exp.And):
        lg, la = _extract_predicate_filters(
            predicate.this,
            scope,
            allowed_keys=allowed_keys,
            excluded_keys=excluded_keys,
            correlated_target=correlated_target,
            subquery_scopes=subquery_scopes,
        )
        rg, ra = _extract_predicate_filters(
            predicate.expression,
            scope,
            allowed_keys=allowed_keys,
            excluded_keys=excluded_keys,
            correlated_target=correlated_target,
            subquery_scopes=subquery_scopes,
        )
        return _merge_filter_maps(lg, rg, intersect=False), la | ra

    if isinstance(predicate, exp.Or):
        lg, la = _extract_predicate_filters(
            predicate.this,
            scope,
            allowed_keys=allowed_keys,
            excluded_keys=excluded_keys,
            correlated_target=correlated_target,
            subquery_scopes=subquery_scopes,
        )
        rg, ra = _extract_predicate_filters(
            predicate.expression,
            scope,
            allowed_keys=allowed_keys,
            excluded_keys=excluded_keys,
            correlated_target=correlated_target,
            subquery_scopes=subquery_scopes,
        )
        return _merge_filter_maps(lg, rg, intersect=True), la | ra

    if isinstance(predicate, exp.Not):
        inner = predicate.this
        while isinstance(inner, exp.Paren):
            inner = inner.this
        # Allow `col IS NOT NULL` as an explicit non-null predicate, but stay conservative
        # for general negations (e.g. `NOT (tenant = 1 AND status = 'paid')`).
        if isinstance(inner, exp.Is) and isinstance(inner.expression, exp.Null):
            return _extract_leaf_is_filter(
                inner,
                scope,
                allowed_keys=allowed_keys,
                excluded_keys=excluded_keys,
            )
        return {}, set()

    if isinstance(predicate, exp.Exists):
        if subquery_scopes is not None:
            inner_q = predicate.this
            if isinstance(inner_q, exp.Subquery):
                inner_q = inner_q.this
            child_scope = subquery_scopes.get(id(inner_q))
            if child_scope is not None:
                return _extract_correlated_exists_filters(
                    child_scope,
                    scope,
                    allowed_keys=allowed_keys,
                    excluded_keys=excluded_keys,
                )
        return {}, set()

    if isinstance(predicate, _BINARY_COMPARISON_TYPES):
        return _extract_binary_comparison_filters(
            predicate,
            scope,
            allowed_keys=allowed_keys,
            excluded_keys=excluded_keys,
            subquery_scopes=subquery_scopes,
        )

    if isinstance(predicate, exp.Between):
        return _extract_between_filters(
            predicate,
            scope,
            allowed_keys=allowed_keys,
            excluded_keys=excluded_keys,
        )

    if isinstance(predicate, exp.In):
        return _extract_in_filters(
            predicate,
            scope,
            allowed_keys=allowed_keys,
            excluded_keys=excluded_keys,
        )

    if isinstance(predicate, exp.Is):
        return _extract_leaf_is_filter(
            predicate,
            scope,
            allowed_keys=allowed_keys,
            excluded_keys=excluded_keys,
            subquery_scopes=subquery_scopes,
        )

    return {}, set()


def _filter_allowed_key(
    key: str,
    *,
    allowed_keys: set[str] | None,
    excluded_keys: set[str] | None,
) -> bool:
    if allowed_keys is not None and key not in allowed_keys:
        return False
    return not (excluded_keys is not None and key in excluded_keys)


def _extract_binary_comparison_filters(
    predicate: exp.Binary,
    scope: Scope,
    *,
    allowed_keys: set[str] | None,
    excluded_keys: set[str] | None,
    subquery_scopes: dict[int, Scope] | None = None,
) -> tuple[dict[str, set[str]], set[str]]:
    # Handle `(<bool_expr>) = TRUE` by delegating to Boolean predicate evaluation
    # so `(tenant = 1 OR TRUE) = TRUE` is rejected while `(tenant = 1 AND ...) = TRUE` works.
    if isinstance(predicate, exp.EQ):
        if _is_true_boolean_literal(predicate.expression) and _contains_nested_predicate(
            predicate.this
        ):
            return _extract_predicate_filters(
                predicate.this,
                scope,
                allowed_keys=allowed_keys,
                excluded_keys=excluded_keys,
                subquery_scopes=subquery_scopes,
            )
        if _is_true_boolean_literal(predicate.this) and _contains_nested_predicate(
            predicate.expression
        ):
            return _extract_predicate_filters(
                predicate.expression,
                scope,
                allowed_keys=allowed_keys,
                excluded_keys=excluded_keys,
                subquery_scopes=subquery_scopes,
            )

    # Do not extract columns from comparisons over arbitrary nested Boolean/CASE expressions
    if _contains_nested_predicate(predicate.this) or _contains_nested_predicate(
        predicate.expression
    ):
        return {}, set()

    left_counts, left_amb = _resolve_columns_with_counts(predicate.this, scope)
    right_counts, right_amb = _resolve_columns_with_counts(predicate.expression, scope)
    left_res = set(left_counts)
    right_res = set(right_counts)

    # Reject trivial self-comparisons & self-cancelling arithmetic where the same
    # (source, col) appears on both sides OR multiple times on the same side
    # (e.g. `tenant = tenant`, `tenant - tenant = 0`, `COALESCE(tenant, 0) = tenant`).
    self_compared = (
        (left_res & right_res)
        | {pair for pair, cnt in left_counts.items() if cnt >= 2}
        | {pair for pair, cnt in right_counts.items() if cnt >= 2}
    )

    # Reject bare cross-source column equality (e.g. `o.tenant = c.tenant`)
    if (
        isinstance(predicate, exp.EQ)
        and isinstance(predicate.this, exp.Column)
        and isinstance(predicate.expression, exp.Column)
    ):
        left_keys = {k for k, _ in left_res}
        right_keys = {k for k, _ in right_res}
        if (left_amb or right_amb) or (
            left_keys and right_keys and left_keys != right_keys
        ):
            return {}, left_amb | right_amb

    all_candidates = (left_res | right_res) - self_compared
    # Reject any comparison containing a correlated subquery on EITHER side
    # (e.g. `o.tenant = (SELECT o.tenant)` or `o.tenant - (SELECT o.tenant) = 0`)
    if all_candidates and _expr_has_correlated_subquery(predicate, scope, all_candidates):
        return {}, left_amb | right_amb

    guaranteed: dict[str, set[str]] = {}
    for key, col_name in all_candidates:
        if _filter_allowed_key(key, allowed_keys=allowed_keys, excluded_keys=excluded_keys):
            guaranteed.setdefault(key, set()).add(col_name)

    return guaranteed, left_amb | right_amb


def _extract_between_filters(
    predicate: exp.Between,
    scope: Scope,
    *,
    allowed_keys: set[str] | None,
    excluded_keys: set[str] | None,
) -> tuple[dict[str, set[str]], set[str]]:
    if _contains_nested_predicate(predicate.this):
        return {}, set()
    target_res, target_amb = _resolve_columns_in_expr(predicate.this, scope)
    low_expr = predicate.args.get("low")
    high_expr = predicate.args.get("high")
    low_res, low_amb = (
        _resolve_columns_in_expr(low_expr, scope)
        if isinstance(low_expr, exp.Expression)
        else (set(), set())
    )
    high_res, high_amb = (
        _resolve_columns_in_expr(high_expr, scope)
        if isinstance(high_expr, exp.Expression)
        else (set(), set())
    )
    bound_res = low_res | high_res

    if target_res and (
        (
            isinstance(low_expr, exp.Expression)
            and _expr_has_correlated_subquery(low_expr, scope, target_res)
        )
        or (
            isinstance(high_expr, exp.Expression)
            and _expr_has_correlated_subquery(high_expr, scope, target_res)
        )
    ):
        return {}, target_amb | low_amb | high_amb

    guaranteed: dict[str, set[str]] = {}
    for key, col_name in target_res - bound_res:
        if _filter_allowed_key(key, allowed_keys=allowed_keys, excluded_keys=excluded_keys):
            guaranteed.setdefault(key, set()).add(col_name)

    return guaranteed, target_amb | low_amb | high_amb


def _extract_in_filters(
    predicate: exp.In,
    scope: Scope,
    *,
    allowed_keys: set[str] | None,
    excluded_keys: set[str] | None,
) -> tuple[dict[str, set[str]], set[str]]:
    if _contains_nested_predicate(predicate.this):
        return {}, set()
    target_res, target_amb = _resolve_columns_in_expr(predicate.this, scope)
    list_exprs = list(predicate.expressions or [])
    subquery = predicate.args.get("query")

    # Reject `col IN (SELECT ...)` if the subquery is correlated (e.g. `tenant IN (SELECT tenant)`)
    if subquery is not None and target_res and _subquery_references_outer(
        subquery, scope, target_res
    ):
        return {}, target_amb

    # Reject `col IN (col, 1)` whenever ANY element references `col` itself or a correlated subquery
    tautological: set[tuple[str, str]] = set()
    for item in list_exprs:
        if target_res and _expr_has_correlated_subquery(item, scope, target_res):
            return {}, target_amb
        item_res, _ = _resolve_columns_in_expr(item, scope)
        tautological.update(target_res & item_res)

    guaranteed: dict[str, set[str]] = {}
    for key, col_name in target_res - tautological:
        if _filter_allowed_key(key, allowed_keys=allowed_keys, excluded_keys=excluded_keys):
            guaranteed.setdefault(key, set()).add(col_name)

    return guaranteed, target_amb


def _extract_leaf_is_filter(
    predicate: exp.Is,
    scope: Scope,
    *,
    allowed_keys: set[str] | None,
    excluded_keys: set[str] | None,
    subquery_scopes: dict[int, Scope] | None = None,
) -> tuple[dict[str, set[str]], set[str]]:
    if _is_true_boolean_literal(predicate.expression) and _contains_nested_predicate(
        predicate.this
    ):
        return _extract_predicate_filters(
            predicate.this,
            scope,
            allowed_keys=allowed_keys,
            excluded_keys=excluded_keys,
            subquery_scopes=subquery_scopes,
        )
    if _contains_nested_predicate(predicate.this):
        return {}, set()
    if not isinstance(predicate.expression, (exp.Null, exp.Boolean)):
        return {}, set()
    target_res, target_amb = _resolve_columns_in_expr(predicate.this, scope)
    guaranteed: dict[str, set[str]] = {}
    for key, col_name in target_res:
        if _filter_allowed_key(key, allowed_keys=allowed_keys, excluded_keys=excluded_keys):
            guaranteed.setdefault(key, set()).add(col_name)
    return guaranteed, target_amb


def _extract_correlated_exists_filters(
    child_scope: Scope,
    ancestor_scope: Scope,
    *,
    allowed_keys: set[str] | None,
    excluded_keys: set[str] | None,
) -> tuple[dict[str, set[str]], set[str]]:
    """Extract outer-scope columns guaranteed to be constrained by a correlated EXISTS WHERE."""
    expr = child_scope.expression
    if not isinstance(expr, exp.Select):
        return {}, set()
    # An aggregate or grouping-set query that can emit a grand-total row even when zero
    # input rows match WHERE (e.g. `SELECT COUNT(*)`, `GROUP BY ()`, `GROUPING SETS (())`,
    # `ROLLUP`, `CUBE`) never guarantees filtering of the outer query!
    group = expr.args.get("group")
    if group is not None and (
        group.args.get("grouping_sets")
        or group.args.get("cube")
        or group.args.get("rollup")
        or not group.expressions
        or any(isinstance(g, exp.Tuple) and not g.expressions for g in group.expressions)
    ):
        return {}, set()
    if expr.find(exp.AggFunc) is not None and group is None:
        return {}, set()
    where = expr.args.get("where")
    if where is None:
        return {}, set()

    def _resolve_ancestor_col_counts(sub_expr: exp.Expression) -> dict[tuple[str, str], int]:
        counts: dict[tuple[str, str], int] = {}
        for col in _iter_shallow_columns(sub_expr):
            col_name = col.name.lower()
            if not col_name or not _column_qualifier_parts(col):
                continue
            child_key, child_amb = _resolve_column_in_scope(col, child_scope)
            if child_key is not None or child_amb:
                continue
            anc_key, anc_amb = _resolve_column_in_scope(col, ancestor_scope)
            if anc_key is not None and not anc_amb:
                pair = (anc_key, col_name)
                counts[pair] = counts.get(pair, 0) + 1
        return counts

    def _resolve_ancestor_cols(sub_expr: exp.Expression) -> set[tuple[str, str]]:
        return set(_resolve_ancestor_col_counts(sub_expr))

    def _walk_corr(node: exp.Expression) -> dict[str, set[str]]:
        node = _unwrap_parens(node)
        if isinstance(node, exp.And):
            return _merge_filter_maps(
                _walk_corr(node.this), _walk_corr(node.expression), intersect=False
            )
        if isinstance(node, exp.Or):
            return _merge_filter_maps(
                _walk_corr(node.this), _walk_corr(node.expression), intersect=True
            )
        if isinstance(node, exp.EQ):
            if _is_true_boolean_literal(node.expression) and _contains_nested_predicate(node.this):
                return _walk_corr(node.this)
            if _is_true_boolean_literal(node.this) and _contains_nested_predicate(node.expression):
                return _walk_corr(node.expression)

        if isinstance(node, _BINARY_COMPARISON_TYPES):
            if _contains_nested_predicate(node.this) or _contains_nested_predicate(node.expression):
                return {}
            left_counts = _resolve_ancestor_col_counts(node.this)
            right_counts = _resolve_ancestor_col_counts(node.expression)
            left_anc = set(left_counts)
            right_anc = set(right_counts)
            # Reject self-comparisons & self-cancelling arithmetic on either or both sides
            self_cmp = (
                (left_anc & right_anc)
                | {pair for pair, cnt in left_counts.items() if cnt >= 2}
                | {pair for pair, cnt in right_counts.items() if cnt >= 2}
            )
            candidates = (left_anc | right_anc) - self_cmp
            # Reject correlated scalar subqueries anywhere in the comparison (either side),
            # e.g. `o.tenant = (SELECT o.tenant)` or `o.tenant - (SELECT o.tenant) = 0`.
            if candidates and _expr_has_correlated_subquery(node, ancestor_scope, candidates):
                return {}
        elif isinstance(node, exp.Between):
            if _contains_nested_predicate(node.this):
                return {}
            target_anc = _resolve_ancestor_cols(node.this)
            low_e = node.args.get("low")
            high_e = node.args.get("high")
            if target_anc and (
                (
                    isinstance(low_e, exp.Expression)
                    and _expr_has_correlated_subquery(low_e, ancestor_scope, target_anc)
                )
                or (
                    isinstance(high_e, exp.Expression)
                    and _expr_has_correlated_subquery(high_e, ancestor_scope, target_anc)
                )
            ):
                return {}
            bound_anc = (
                (_resolve_ancestor_cols(low_e) if isinstance(low_e, exp.Expression) else set())
                | (_resolve_ancestor_cols(high_e) if isinstance(high_e, exp.Expression) else set())
            )
            candidates = target_anc - bound_anc
        elif isinstance(node, exp.In):
            if _contains_nested_predicate(node.this):
                return {}
            target_anc = _resolve_ancestor_cols(node.this)
            if node.args.get("query") is not None and _subquery_references_outer(
                node.args["query"], ancestor_scope, target_anc
            ):
                return {}
            taut: set[tuple[str, str]] = set()
            for item in node.expressions or []:
                if target_anc and _expr_has_correlated_subquery(
                    item, ancestor_scope, target_anc
                ):
                    return {}
                taut.update(target_anc & _resolve_ancestor_cols(item))
            candidates = target_anc - taut
        else:
            return {}

        result: dict[str, set[str]] = {}
        for anc_key, col_name in candidates:
            if _filter_allowed_key(
                anc_key, allowed_keys=allowed_keys, excluded_keys=excluded_keys
            ):
                result.setdefault(anc_key, set()).add(col_name)
        return result

    return _walk_corr(where.this), set()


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
    dict[int, list[tuple[Scope, str, exp.Expression]]],
]:
    """Analyze every scope to collect per-source filtered columns and consumer edges.

    Returns:
        - ``direct_filters``: ``id(scope) -> {source_key: {col_lower, ...}}``
        - ``ambiguous_cols``: ``id(scope) -> {col_lower, ...}``
        - ``consumers``: ``id(child_scope) -> [(parent_scope, parent_source_key, consumer_node), ...]``
    """
    direct_filters: dict[int, dict[str, set[str]]] = {}
    ambiguous_cols: dict[int, set[str]] = {}
    consumers: dict[int, list[tuple[Scope, str, exp.Expression]]] = {}

    scopes = list(root_scope.traverse())
    subquery_scopes: dict[int, Scope] = {id(s.expression): s for s in scopes}

    for scope in scopes:
        sid = id(scope)
        selected = _safe_selected_sources(scope)
        direct_filters[sid] = {k: set() for k in selected}
        ambiguous_cols[sid] = set()

        for key, (node, src) in selected.items():
            if isinstance(src, Scope):
                consumers.setdefault(id(src), []).append((scope, key, node))

    for scope in scopes:
        sid = id(scope)
        expr = scope.expression
        if not isinstance(expr, exp.Select):
            continue

        # 1. Scope's own WHERE clause
        where = expr.args.get("where")
        if where is not None:
            w_filters, w_ambig = _extract_predicate_filters(
                where.this,
                scope,
                subquery_scopes=subquery_scopes,
            )
            for key, cols in w_filters.items():
                direct_filters[sid].setdefault(key, set()).update(cols)
            ambiguous_cols[sid].update(w_ambig)

        # 2. JOIN ... ON clauses (filtering predicates only, respecting outer/anti-join semantics)
        for join in expr.args.get("joins") or []:
            on_clause = join.args.get("on")
            if on_clause is None:
                continue
            side = (join.side or "").upper()
            kind = (join.kind or "").upper()
            if side == "FULL":
                continue
            target_keys = _join_target_source_keys(join, scope)
            # In LEFT JOIN and (LEFT) ANTI JOIN, unmatched rows from the left side survive,
            # so ON predicates restrict only the joined right-hand table (`target_keys`).
            if side == "LEFT" or (kind == "ANTI" and side != "RIGHT"):
                allowed = target_keys
                excluded = None
            elif side == "RIGHT":
                allowed = None
                excluded = target_keys
            else:
                allowed = None
                excluded = None
            j_filters, _ = _extract_predicate_filters(
                on_clause,
                scope,
                allowed_keys=allowed,
                excluded_keys=excluded,
                subquery_scopes=subquery_scopes,
            )
            for key, cols in j_filters.items():
                direct_filters[sid].setdefault(key, set()).update(cols)

    return direct_filters, ambiguous_cols, consumers


def _explicit_alias_columns(node: exp.Expression | None) -> list[str]:
    """Return explicit column alias list from a CTE/Subquery/Table alias (e.g. `x(id, tenant)`)."""
    if node is None:
        return []
    alias = node.args.get("alias")
    if isinstance(alias, exp.TableAlias) and alias.columns:
        return [c.name.lower() for c in alias.columns if getattr(c, "name", "")]
    return []


def _star_projected_name(
    star: exp.Star,
    col_name_lower: str,
) -> str | None:
    """Return the output column name for ``col_name_lower`` through ``exp.Star`` (or None if hidden/replaced)."""
    except_cols = {
        c.name.lower()
        for c in (star.args.get("except_") or [])
        if getattr(c, "name", "")
    }
    if col_name_lower in except_cols:
        return None

    replace_targets = {
        a.alias.lower()
        for a in (star.args.get("replace") or [])
        if isinstance(a, exp.Alias) and a.alias
    }
    if col_name_lower in replace_targets:
        return None

    rename_from: dict[str, str] = {}
    rename_targets: set[str] = set()
    for item in star.args.get("rename") or []:
        if isinstance(item, exp.Alias) and getattr(item.this, "name", "") and item.alias:
            src_col = item.this.name.lower()
            dst_col = item.alias.lower()
            rename_from[src_col] = dst_col
            rename_targets.add(dst_col)

    if col_name_lower in rename_from:
        return rename_from[col_name_lower]
    # If another column was renamed to `col_name_lower`, avoid misattributing the shadowed name
    if col_name_lower in rename_targets:
        return None
    return col_name_lower


def _projected_positions_and_names(
    scope: Scope,
    source_key: str,
    col_name_lower: str,
) -> tuple[list[int], list[str], bool]:
    """Analyze how ``(source_key, col_name_lower)`` is projected out of a SELECT scope.

    Returns ``(exact_ordinals, output_names_without_alias_list, has_star_match)``.
    - ``exact_ordinals`` contains 0-based projection indices where ``(source_key, col_name_lower)``
      is explicitly projected with NO preceding ``*`` expression.
    - ``output_names_without_alias_list`` contains resulting output names (respecting DuckDB
      ``SELECT * REPLACE / EXCLUDE / RENAME``).
    - Returns empty results if the scope blocks simple predicate pushdown (e.g. ``LIMIT``,
      ``OFFSET``, or window functions).
    """
    expr = scope.expression
    if not isinstance(expr, exp.Select):
        return [], [], False
    if expr.args.get("limit") is not None or expr.args.get("offset") is not None:
        return [], [], False
    if expr.find(exp.Window) is not None:
        return [], [], False

    selected = _safe_selected_sources(scope)
    ordinals: list[int] = []
    names: list[str] = []
    saw_star = False
    star_matched = False

    for idx, projection in enumerate(expr.expressions):
        if isinstance(projection, exp.Star):
            saw_star = True
            if len(selected) == 1:
                out_name = _star_projected_name(projection, col_name_lower)
                if out_name is not None:
                    names.append(out_name)
                    star_matched = True
            continue

        if isinstance(projection, exp.Column) and isinstance(projection.this, exp.Star):
            saw_star = True
            qual_parts = _column_qualifier_parts(projection)
            node, source = selected[source_key]
            if qual_parts and _source_matches_qualifier(
                source_key, node, source, qual_parts
            ):
                out_name = _star_projected_name(projection.this, col_name_lower)
                if out_name is not None:
                    names.append(out_name)
                    star_matched = True
            continue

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
            names.append(out_name)
            if not saw_star:
                ordinals.append(idx)

    return ordinals, names, star_matched


def _select_output_names_by_ordinal(select_expr: exp.Select) -> list[str] | None:
    """Return positional output column names for ``select_expr``, or None if any star is present."""
    names: list[str] = []
    for projection in select_expr.expressions:
        if isinstance(projection, exp.Star) or (
            isinstance(projection, exp.Column) and isinstance(projection.this, exp.Star)
        ):
            return None
        if isinstance(projection, exp.Alias) and projection.alias:
            names.append(projection.alias.lower())
        elif isinstance(projection, exp.Column) and projection.name:
            names.append(projection.name.lower())
        else:
            # Complex expression without alias -> ordinal exists but name is uncertain
            names.append("")
    return names


def _resolve_projected_names_for_scope(
    scope: Scope,
    source_key: str,
    col_name_lower: str,
) -> tuple[list[int], list[str]]:
    """Return ``(exact_ordinals, effective_output_names)`` honoring CTE/derived-table column lists."""
    ordinals, raw_names, star_matched = _projected_positions_and_names(
        scope, source_key, col_name_lower
    )
    alias_cols = _explicit_alias_columns(scope.expression.parent)
    if alias_cols:
        # Explicit column list `WITH x(id, tenant) AS (...)` renames outputs strictly by ordinal.
        # If `*` was used, column order is unknown -> conservatively disallow pushdown.
        if star_matched or not ordinals:
            return [], []
        select_expr = scope.expression
        if not isinstance(select_expr, exp.Select) or len(select_expr.expressions) != len(
            alias_cols
        ):
            return [], []
        mapped_ordinals = [pos for pos in ordinals if pos < len(alias_cols)]
        mapped_names = [alias_cols[pos] for pos in mapped_ordinals]
        return mapped_ordinals, mapped_names

    return ordinals, raw_names


def _leftmost_select(expr: exp.Expression) -> exp.Select | None:
    cur = expr
    while isinstance(cur, exp.SetOperation):
        cur = cur.this
    return cur if isinstance(cur, exp.Select) else None


def _all_union_branches_same_single_table_star(union_scope: Scope) -> bool:
    """Return True only when every UNION branch is a plain single-source SELECT * on the same table."""
    branches = list(union_scope.union_scopes)
    if not branches:
        return False
    canonical_table: str | None = None
    for branch in branches:
        expr = branch.expression
        if not isinstance(expr, exp.Select) or len(expr.expressions) != 1:
            return False
        proj = expr.expressions[0]
        if not isinstance(proj, exp.Star):
            return False
        if proj.args.get("except_") or proj.args.get("replace") or proj.args.get("rename"):
            return False
        sel = _safe_selected_sources(branch)
        if len(sel) != 1:
            return False
        _node, src = next(iter(sel.values()))
        if not isinstance(src, exp.Table):
            return False
        t_norm = normalize_table_name(format_table_expr(src))
        if not t_norm:
            return False
        if canonical_table is None:
            canonical_table = t_norm
        elif canonical_table != t_norm:
            return False
    return canonical_table is not None


def _setop_alignment_mode(expr: exp.Expression) -> str:
    """Classify a set-operation chain as ``'by_name'``, ``'positional'``, or ``'mixed'``."""
    modes: set[bool] = set()
    stack: list[exp.Expression] = [expr]
    while stack:
        cur = stack.pop()
        if isinstance(cur, exp.SetOperation):
            modes.add(bool(cur.args.get("by_name")))
            if isinstance(cur.this, exp.SetOperation):
                stack.append(cur.this)
            if isinstance(cur.expression, exp.SetOperation):
                stack.append(cur.expression)
    if modes == {True}:
        return "by_name"
    if modes == {False}:
        return "positional"
    return "mixed"


def _resolve_union_branch_output_names(
    branch_scope: Scope,
    union_scope: Scope,
    source_key: str,
    col_name_lower: str,
) -> tuple[list[int], list[str]]:
    """Map a UNION branch's column projection to the enclosing UNION's output names."""
    ordinals, raw_names, star_matched = _projected_positions_and_names(
        branch_scope, source_key, col_name_lower
    )
    union_alias_cols = _explicit_alias_columns(union_scope.expression.parent)
    alignment = _setop_alignment_mode(union_scope.expression)

    # Mixed BY NAME + positional set-operation chains have dialect-specific alignment -> stay safe
    if alignment == "mixed":
        return [], []

    # Pure DuckDB `UNION [ALL] BY NAME` aligns columns by output column name rather than ordinal.
    if alignment == "by_name":
        if union_alias_cols:
            # Explicit positional alias list over BY NAME union has uncertain alignment
            return [], []
        return [], raw_names

    if star_matched:
        # In a positional UNION, `SELECT *` is only provably aligned across branches if there is no
        # explicit positional alias list AND every branch is plain `SELECT *` on the same table.
        if not union_alias_cols and _all_union_branches_same_single_table_star(union_scope):
            return [], raw_names
        return [], []

    if not ordinals:
        return [], []

    if union_alias_cols:
        branch_expr = branch_scope.expression
        if not isinstance(branch_expr, exp.Select) or len(branch_expr.expressions) != len(
            union_alias_cols
        ):
            return [], []
        mapped_ordinals = [pos for pos in ordinals if pos < len(union_alias_cols)]
        return mapped_ordinals, [union_alias_cols[pos] for pos in mapped_ordinals]

    left_sel = _leftmost_select(union_scope.expression)
    if left_sel is None:
        return [], []
    left_names = _select_output_names_by_ordinal(left_sel)
    if left_names is None:
        return [], []

    mapped_ordinals = [pos for pos in ordinals if pos < len(left_names) and left_names[pos]]
    mapped_names = [left_names[pos] for pos in mapped_ordinals]
    return mapped_ordinals, mapped_names


def _consumer_output_names(
    ordinals: list[int],
    default_names: list[str],
    consumer_node: exp.Expression,
) -> list[str]:
    """Apply any consumer-side column alias list (e.g. `FROM cte AS c(a, b)`)."""
    consumer_alias_cols = _explicit_alias_columns(consumer_node)
    if not consumer_alias_cols:
        return default_names
    if not ordinals:
        return []
    return [consumer_alias_cols[pos] for pos in ordinals if pos < len(consumer_alias_cols)]


def _is_filter_satisfied(
    scope: Scope,
    source_key: str,
    col_name_lower: str,
    direct_filters: dict[int, dict[str, set[str]]],
    consumers: dict[int, list[tuple[Scope, str, exp.Expression]]],
    visited: set[tuple[int, str, str]],
) -> bool:
    """Return True if ``(source_key, col_name_lower)`` is filtered in ``scope`` or all consumers."""
    state_key = (id(scope), source_key, col_name_lower)
    if state_key in visited:
        return False
    visited.add(state_key)

    if col_name_lower in direct_filters.get(id(scope), {}).get(source_key, set()):
        return True

    # If this scope is a UNION branch inside a CTE / derived table, map by ordinal to the union's outputs.
    if (
        scope.scope_type == ScopeType.UNION
        and scope.parent is not None
        and scope.parent.scope_type in (ScopeType.CTE, ScopeType.DERIVED_TABLE)
    ):
        union_consumers = consumers.get(id(scope.parent), [])
        if not union_consumers:
            return False
        ordinals, out_names = _resolve_union_branch_output_names(
            scope, scope.parent, source_key, col_name_lower
        )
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
                for out_col in _consumer_output_names(ordinals, out_names, consumer_node)
            )
            for consumer_scope, consumer_key, consumer_node in union_consumers
        )

    # If this scope is a CTE or derived table, check whether every consumer filters
    # an unmodified projected column corresponding to `(source_key, col_name_lower)`.
    if scope.scope_type in (ScopeType.CTE, ScopeType.DERIVED_TABLE):
        scope_consumers = consumers.get(id(scope), [])
        if not scope_consumers:
            return False
        ordinals, out_names = _resolve_projected_names_for_scope(
            scope, source_key, col_name_lower
        )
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
                for out_col in _consumer_output_names(ordinals, out_names, consumer_node)
            )
            for consumer_scope, consumer_key, consumer_node in scope_consumers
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
    pii_config: PiiConfig | None = None,
) -> Assumptions:
    """Parse SQL with sqlglot and extract assumptions and knowledge-driven warnings."""
    assumptions = Assumptions()
    knowledge_tables = knowledge_tables or []
    table_rules = table_rules or []
    norm_dialect = dialect.strip().lower() if dialect and dialect.strip() else None

    try:
        if norm_dialect == "duckdb":
            parsed = _parse_duckdb_with_dot_spans(sql)
        else:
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

    # Opt-in PII / restricted-column guardrails (never runs unless pii_config.enabled is True)
    if pii_config is not None and pii_config.enabled:
        pii_analysis = analyze_query_pii(
            stmt,
            pii_config=pii_config,
            table_rules=table_rules,
            dialect=norm_dialect,
            source_sql=sql,
        )
        assumptions.pii_violations = pii_analysis.violations
        assumptions.referenced_restricted_columns = sorted(
            pii_analysis.referenced_restricted_columns
        )
        for pv in pii_analysis.violations:
            assumptions.warnings.append(pv.message)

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
