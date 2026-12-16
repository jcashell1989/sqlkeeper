"""Opt-in AST-based PII / restricted-column detection and result redaction."""

from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import sqlglot
from sqlglot import exp
from sqlglot.optimizer.scope import Scope, build_scope

from sqlkeeper.validator import (
    extract_tables,
    format_table_expr,
    is_system_table,
    table_matches,
)

if TYPE_CHECKING:
    from collections.abc import Iterable

    from sqlkeeper.assumptions import TableRule
    from sqlkeeper.config import PiiConfig


@dataclass
class PiiViolation:
    """A restricted / PII column exposure detected in a query's projected output."""

    table: str
    column: str
    output_column: str | None
    match_type: str  # "direct" or "wildcard"
    message: str
    alias: str | None = None


@dataclass
class PiiAnalysis:
    """Result of AST-based PII lineage analysis for a query."""

    violations: list[PiiViolation] = field(default_factory=list)
    redacted_output_indices: set[int] = field(default_factory=set)
    redacted_output_names: set[str] = field(default_factory=set)
    referenced_restricted_columns: set[str] = field(default_factory=set)
    has_wildcard_exposure: bool = False


@dataclass(frozen=True)
class _PiiOrigin:
    """Provenance of a single restricted column originating from a physical table."""

    table: str
    column: str
    alias: str | None = None


@dataclass
class _WildcardOrigin:
    """An unexpanded wildcard flowing from a physical table with unexcluded restricted columns."""

    table: str
    alias: str | None
    # col_lower -> canonical restricted column name
    unexcluded_columns: dict[str, str]
    # original col_lower -> renamed col_lower (from SELECT * RENAME (...))
    renamed: dict[str, str] = field(default_factory=dict)


@dataclass
class _OutputSlot:
    """One positional output entry of a SELECT or SetOperation scope."""

    ordinal: int
    has_exact_ordinal: bool
    output_name: str | None
    display_name: str | None
    direct_origins: list[_PiiOrigin] = field(default_factory=list)
    wildcard_origins: list[_WildcardOrigin] = field(default_factory=list)
    is_wildcard: bool = False


@dataclass
class _ScopeSummary:
    """Summarized PII lineage of a query scope's outputs."""

    slots: list[_OutputSlot] = field(default_factory=list)
    named_direct: dict[str, list[_PiiOrigin]] = field(default_factory=dict)
    wildcards: list[_WildcardOrigin] = field(default_factory=list)
    has_wildcard: bool = False


# ---------------------------------------------------------------------------
# Restricted-column rule resolution
# ---------------------------------------------------------------------------


def _effective_restricted_columns(
    table_name: str,
    pii_config: PiiConfig,
    table_rules: list[TableRule],
    *,
    include_global: bool = True,
) -> dict[str, str]:
    """Return ``{col_lower: canonical_col}`` restricted for ``table_name``."""
    restricted: dict[str, str] = {}

    if include_global and not is_system_table(table_name):
        for col in pii_config.restricted_columns.get("*", []):
            key = col.strip().lower()
            if key and key not in restricted:
                restricted[key] = col.strip()

    for cfg_table, cols in pii_config.restricted_columns.items():
        if cfg_table == "*":
            continue
        if table_matches(table_name, cfg_table):
            for col in cols:
                key = col.strip().lower()
                if key and key not in restricted:
                    restricted[key] = col.strip()

    for rule in table_rules:
        if not rule.restricted_columns:
            continue
        if table_matches(table_name, rule.table):
            for col in rule.restricted_columns:
                key = col.strip().lower()
                if key and key not in restricted:
                    restricted[key] = col.strip()

    return restricted


# ---------------------------------------------------------------------------
# Scope & identifier helpers
# ---------------------------------------------------------------------------


def _safe_selected_sources(
    scope: Scope,
) -> dict[str, tuple[exp.Expression, exp.Expression | Scope]]:
    """Return all referenced sources in ``scope``, tolerating duplicate bare names."""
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
    """Return lowercased qualifier parts preceding the column/star name."""
    return [p.name.lower() for p in col.parts[:-1] if getattr(p, "name", "")]


def _source_matches_qualifier(
    source_key: str,
    node: exp.Expression,
    source: exp.Expression | Scope,
    qual_parts: list[str],
) -> bool:
    """Return True if ``qual_parts`` refers to ``(source_key, node, source)``."""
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


def _explicit_alias_columns(node: exp.Expression | None) -> list[str]:
    """Return explicit column alias list from a CTE/Subquery/Table alias (e.g. ``x(id, contact)``)."""
    if node is None:
        return []
    alias = node.args.get("alias")
    if isinstance(alias, exp.TableAlias) and alias.columns:
        return [c.name for c in alias.columns if getattr(c, "name", "")]
    return []


def _iter_shallow_columns_and_subqueries(
    root_expr: exp.Expression,
) -> tuple[list[exp.Column], list[exp.Expression]]:
    """Collect shallow ``exp.Column`` nodes and immediate nested query expressions inside ``root_expr``."""
    cols: list[exp.Column] = []
    subqueries: list[exp.Expression] = []

    def _walk(node: exp.Expression) -> None:
        if isinstance(node, exp.Column):
            if not isinstance(node.this, exp.Star):
                cols.append(node)
            return
        if isinstance(node, exp.Subquery):
            if node.this is not None:
                subqueries.append(node.this)
            return
        if isinstance(node, (exp.Select, exp.SetOperation)):
            subqueries.append(node)
            return
        for child in node.iter_expressions():
            _walk(child)

    _walk(root_expr)
    return cols, subqueries


def _dedup_origins(origins: Iterable[_PiiOrigin]) -> list[_PiiOrigin]:
    seen: set[tuple[str, str, str | None]] = set()
    result: list[_PiiOrigin] = []
    for o in origins:
        key = (o.table.lower(), o.column.lower(), o.alias.lower() if o.alias else None)
        if key not in seen:
            seen.add(key)
            result.append(o)
    return result


def _merge_wildcards(wildcards: Iterable[_WildcardOrigin]) -> list[_WildcardOrigin]:
    """Merge wildcard origins referencing the same (table, alias) pair."""
    by_key: dict[tuple[str, str | None], _WildcardOrigin] = {}
    order: list[tuple[str, str | None]] = []
    for w in wildcards:
        if not w.unexcluded_columns:
            continue
        key = (w.table.lower(), w.alias.lower() if w.alias else None)
        if key not in by_key:
            by_key[key] = _WildcardOrigin(
                table=w.table,
                alias=w.alias,
                unexcluded_columns=dict(w.unexcluded_columns),
                renamed=dict(w.renamed),
            )
            order.append(key)
        else:
            existing = by_key[key]
            for col_l, col_c in w.unexcluded_columns.items():
                existing.unexcluded_columns.setdefault(col_l, col_c)
            for src_l, dst_l in w.renamed.items():
                existing.renamed.setdefault(src_l, dst_l)
    return [by_key[k] for k in order]


def _apply_alias_columns(summary: _ScopeSummary, alias_cols: list[str]) -> _ScopeSummary:
    """Rename a scope summary's output slots when an explicit column alias list is present."""
    if not alias_cols or summary.has_wildcard or len(alias_cols) != len(summary.slots):
        return summary

    new_slots: list[_OutputSlot] = []
    named_direct: dict[str, list[_PiiOrigin]] = {}
    for slot, raw_alias in zip(summary.slots, alias_cols, strict=True):
        alias_clean = raw_alias.strip()
        alias_lower = alias_clean.lower()
        renamed_slot = _OutputSlot(
            ordinal=slot.ordinal,
            has_exact_ordinal=slot.has_exact_ordinal,
            output_name=alias_lower,
            display_name=alias_clean,
            direct_origins=list(slot.direct_origins),
            wildcard_origins=list(slot.wildcard_origins),
            is_wildcard=slot.is_wildcard,
        )
        new_slots.append(renamed_slot)
        if renamed_slot.direct_origins:
            named_direct[alias_lower] = _dedup_origins(
                [*named_direct.get(alias_lower, []), *renamed_slot.direct_origins]
            )

    return _ScopeSummary(
        slots=new_slots,
        named_direct=named_direct,
        wildcards=list(summary.wildcards),
        has_wildcard=summary.has_wildcard,
    )


def _star_modifiers(star: exp.Star) -> tuple[set[str], set[str], list[exp.Alias], dict[str, str]]:
    """Extract ``(except_cols, replace_targets, replace_aliases, rename_map)`` from ``exp.Star``."""
    except_cols = {
        c.name.lower()
        for c in (star.args.get("except_") or [])
        if getattr(c, "name", "")
    }
    replace_aliases = [
        item
        for item in (star.args.get("replace") or [])
        if isinstance(item, exp.Alias) and item.alias
    ]
    replace_targets = {item.alias.lower() for item in replace_aliases}
    rename_map: dict[str, str] = {}
    for item in star.args.get("rename") or []:
        if isinstance(item, exp.Alias) and getattr(item.this, "name", "") and item.alias:
            rename_map[item.this.name.lower()] = item.alias.lower()
    return except_cols, replace_targets, replace_aliases, rename_map


def _filter_wildcard_origin(
    origin: _WildcardOrigin,
    *,
    excluded_output_names: set[str],
    rename_map: dict[str, str],
) -> _WildcardOrigin | None:
    """Apply outer ``EXCLUDE``/``EXCEPT``/``REPLACE``/``RENAME`` to a propagating wildcard."""
    remaining: dict[str, str] = {}
    new_renamed: dict[str, str] = {}

    for col_lower, canonical in origin.unexcluded_columns.items():
        current_name = origin.renamed.get(col_lower, col_lower)
        if current_name in excluded_output_names:
            continue
        remaining[col_lower] = canonical
        if current_name in rename_map:
            new_renamed[col_lower] = rename_map[current_name]
        elif col_lower in origin.renamed:
            new_renamed[col_lower] = origin.renamed[col_lower]

    if not remaining:
        return None
    return _WildcardOrigin(
        table=origin.table,
        alias=origin.alias,
        unexcluded_columns=remaining,
        renamed=new_renamed,
    )


# ---------------------------------------------------------------------------
# Scope-aware lineage engine
# ---------------------------------------------------------------------------


class _PiiAnalyzer:
    """Bottom-up scope lineage analyzer for restricted / PII column exposure."""

    def __init__(
        self,
        root_scope: Scope,
        pii_config: PiiConfig,
        table_rules: list[TableRule],
    ) -> None:
        self._root_scope = root_scope
        self._pii_config = pii_config
        self._table_rules = table_rules
        self._scope_by_expr_id: dict[int, Scope] = {
            id(s.expression): s for s in root_scope.traverse()
        }
        self._memo: dict[int, _ScopeSummary] = {}
        self._visiting: set[int] = set()

    def _source_summary(
        self,
        node: exp.Expression,
        source: Scope,
    ) -> _ScopeSummary:
        summary = self._summarize_scope(source)
        # Apply consumer-side explicit column alias list (e.g. `FROM cte AS c(a, b)`)
        if node is not source.expression.parent:
            consumer_alias_cols = _explicit_alias_columns(node)
            if consumer_alias_cols:
                summary = _apply_alias_columns(summary, consumer_alias_cols)
        return summary

    def _lookup_col_in_source(
        self,
        col_lower: str,
        node: exp.Expression,
        source: exp.Expression | Scope,
        *,
        include_global: bool = True,
    ) -> list[_PiiOrigin]:
        if isinstance(source, exp.Table):
            table_name = format_table_expr(source)
            if not table_name:
                return []
            restricted = _effective_restricted_columns(
                table_name,
                self._pii_config,
                self._table_rules,
                include_global=include_global,
            )
            canonical = restricted.get(col_lower)
            if canonical is None:
                return []
            explicit_alias = (getattr(node, "alias", "") or "").strip() or None
            return [_PiiOrigin(table=table_name, column=canonical, alias=explicit_alias)]

        if isinstance(source, Scope):
            summary = self._source_summary(node, source)
            origins: list[_PiiOrigin] = []
            if col_lower in summary.named_direct:
                origins.extend(summary.named_direct[col_lower])
            for w in summary.wildcards:
                # Match either the renamed name (from SELECT * RENAME) or unrenamed column name
                for orig_col_lower, canonical in w.unexcluded_columns.items():
                    effective_name = w.renamed.get(orig_col_lower, orig_col_lower)
                    if effective_name == col_lower:
                        origins.append(
                            _PiiOrigin(table=w.table, column=canonical, alias=w.alias)
                        )
            return _dedup_origins(origins)

        return []

    def _resolve_column_origins(
        self,
        col: exp.Column,
        scope: Scope,
    ) -> list[_PiiOrigin]:
        col_name = col.name.lower() if col.name else ""
        if not col_name:
            return []

        selected = _safe_selected_sources(scope)
        qual_parts = _column_qualifier_parts(col)

        if qual_parts:
            matches = [
                (key, node, src)
                for key, (node, src) in selected.items()
                if _source_matches_qualifier(key, node, src, qual_parts)
            ]
            if matches:
                origins: list[_PiiOrigin] = []
                for _key, node, src in matches:
                    origins.extend(self._lookup_col_in_source(col_name, node, src))
                return _dedup_origins(origins)
            # Correlated reference to an enclosing scope (e.g. scalar subquery referencing outer alias)
            if scope.parent is not None:
                return self._resolve_column_origins(col, scope.parent)
            return []

        # Unqualified column
        if not selected:
            # FROM-less correlated subquery (e.g. `SELECT (SELECT email) FROM users`)
            if scope.parent is not None:
                return self._resolve_column_origins(col, scope.parent)
            return []

        if len(selected) == 1:
            _key, (node, src) = next(iter(selected.items()))
            return self._lookup_col_in_source(col_name, node, src)

        # Multi-table JOIN with unqualified column:
        # First prefer sources with table-specific or CTE-tracked restricted column matches;
        # otherwise fall back conservatively to all sources (including global "*").
        specific_origins: list[_PiiOrigin] = []
        for node, src in selected.values():
            specific_origins.extend(
                self._lookup_col_in_source(col_name, node, src, include_global=False)
            )
        if specific_origins:
            return _dedup_origins(specific_origins)

        global_origins: list[_PiiOrigin] = []
        for node, src in selected.values():
            found = self._lookup_col_in_source(col_name, node, src, include_global=True)
            if found:
                global_origins.extend(found)
        return _dedup_origins(global_origins)

    def _collect_expr_origins(
        self,
        expr: exp.Expression,
        scope: Scope,
    ) -> tuple[list[_PiiOrigin], list[_WildcardOrigin]]:
        """Collect all direct and wildcard PII origins referenced by projection expression ``expr``."""
        cols, subqueries = _iter_shallow_columns_and_subqueries(expr)
        direct: list[_PiiOrigin] = []
        wildcards: list[_WildcardOrigin] = []

        for col in cols:
            direct.extend(self._resolve_column_origins(col, scope))

        for sub_q in subqueries:
            child_scope = self._scope_by_expr_id.get(id(sub_q))
            if child_scope is None:
                continue
            sub_summary = self._summarize_scope(child_scope)
            for slot in sub_summary.slots:
                direct.extend(slot.direct_origins)
                wildcards.extend(slot.wildcard_origins)
            wildcards.extend(sub_summary.wildcards)

        return _dedup_origins(direct), _merge_wildcards(wildcards)

    def _expand_star_into_slots(
        self,
        star: exp.Star,
        target_sources: list[tuple[exp.Expression, exp.Expression | Scope]],
        scope: Scope,
        *,
        saw_unknown_wildcard: bool,
        next_ordinal: int,
    ) -> tuple[list[_OutputSlot], bool, int]:
        """Expand ``*`` or ``t.*`` across ``target_sources``, honoring EXCLUDE/EXCEPT/REPLACE/RENAME."""
        except_cols, replace_targets, replace_aliases, rename_map = _star_modifiers(star)
        excluded_names = except_cols | replace_targets

        emitted_slots: list[_OutputSlot] = []
        has_unknown_wc = saw_unknown_wildcard
        ordinal = next_ordinal

        for node, src in target_sources:
            if isinstance(src, exp.Table):
                has_unknown_wc = True
                table_name = format_table_expr(src)
                if not table_name:
                    continue
                restricted = _effective_restricted_columns(
                    table_name, self._pii_config, self._table_rules
                )
                remaining = {
                    col_l: col_c
                    for col_l, col_c in restricted.items()
                    if col_l not in excluded_names
                }
                if remaining:
                    explicit_alias = (getattr(node, "alias", "") or "").strip() or None
                    renamed = {
                        col_l: rename_map[col_l]
                        for col_l in remaining
                        if col_l in rename_map
                    }
                    wc = _WildcardOrigin(
                        table=table_name,
                        alias=explicit_alias,
                        unexcluded_columns=remaining,
                        renamed=renamed,
                    )
                    emitted_slots.append(
                        _OutputSlot(
                            ordinal=ordinal,
                            has_exact_ordinal=False,
                            output_name=None,
                            display_name="*",
                            wildcard_origins=[wc],
                            is_wildcard=True,
                        )
                    )
                    ordinal += 1
            elif isinstance(src, Scope):
                child_summary = self._source_summary(node, src)
                if not child_summary.has_wildcard:
                    # Child scope has fully known explicit slots -> expand each slot cleanly!
                    for child_slot in child_summary.slots:
                        out_name = child_slot.output_name
                        if out_name and out_name in excluded_names:
                            continue
                        new_name = rename_map.get(out_name, out_name) if out_name else None
                        new_display = (
                            new_name
                            if (out_name and out_name in rename_map)
                            else child_slot.display_name
                        )
                        emitted_slots.append(
                            _OutputSlot(
                                ordinal=ordinal,
                                has_exact_ordinal=not has_unknown_wc and child_slot.has_exact_ordinal,
                                output_name=new_name,
                                display_name=new_display,
                                direct_origins=list(child_slot.direct_origins),
                                wildcard_origins=[],
                                is_wildcard=False,
                            )
                        )
                        ordinal += 1
                else:
                    has_unknown_wc = True
                    # Propagate named direct columns from child (unless excluded/replaced)
                    for out_name, origins in child_summary.named_direct.items():
                        if out_name in excluded_names:
                            continue
                        new_name = rename_map.get(out_name, out_name)
                        emitted_slots.append(
                            _OutputSlot(
                                ordinal=ordinal,
                                has_exact_ordinal=False,
                                output_name=new_name,
                                display_name=new_name,
                                direct_origins=list(origins),
                                is_wildcard=False,
                            )
                        )
                        ordinal += 1
                    # Propagate wildcards from child (filtering excluded/replaced columns)
                    propagated_wcs: list[_WildcardOrigin] = []
                    for wc in child_summary.wildcards:
                        filtered = _filter_wildcard_origin(
                            wc,
                            excluded_output_names=excluded_names,
                            rename_map=rename_map,
                        )
                        if filtered is not None:
                            propagated_wcs.append(filtered)
                    if propagated_wcs:
                        emitted_slots.append(
                            _OutputSlot(
                                ordinal=ordinal,
                                has_exact_ordinal=False,
                                output_name=None,
                                display_name="*",
                                wildcard_origins=propagated_wcs,
                                is_wildcard=True,
                            )
                        )
                        ordinal += 1
            else:
                has_unknown_wc = True

        # Evaluate any `SELECT * REPLACE (<expr> AS <col>)` expressions for PII references
        for rep_alias in replace_aliases:
            rep_direct, rep_wcs = self._collect_expr_origins(rep_alias.this, scope)
            if rep_direct or rep_wcs:
                rep_name = rep_alias.alias.strip()
                emitted_slots.append(
                    _OutputSlot(
                        ordinal=ordinal,
                        has_exact_ordinal=False,
                        output_name=rep_name.lower(),
                        display_name=rep_name,
                        direct_origins=rep_direct,
                        wildcard_origins=rep_wcs,
                        is_wildcard=False,
                    )
                )
                ordinal += 1

        return emitted_slots, has_unknown_wc, ordinal

    def _summarize_select(self, scope: Scope) -> _ScopeSummary:
        expr = scope.expression
        assert isinstance(expr, exp.Select)
        selected = _safe_selected_sources(scope)

        slots: list[_OutputSlot] = []
        named_direct: dict[str, list[_PiiOrigin]] = {}
        wildcards: list[_WildcardOrigin] = []
        saw_unknown_wc = False
        ordinal = 0

        for proj in expr.expressions:
            if isinstance(proj, exp.Star):
                star_slots, saw_unknown_wc, ordinal = self._expand_star_into_slots(
                    proj,
                    list(selected.values()),
                    scope,
                    saw_unknown_wildcard=saw_unknown_wc,
                    next_ordinal=ordinal,
                )
                slots.extend(star_slots)
                continue

            if isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star):
                qual_parts = _column_qualifier_parts(proj)
                matched_sources = [
                    (node, src)
                    for key, (node, src) in selected.items()
                    if qual_parts and _source_matches_qualifier(key, node, src, qual_parts)
                ]
                star_slots, saw_unknown_wc, ordinal = self._expand_star_into_slots(
                    proj.this,
                    matched_sources,
                    scope,
                    saw_unknown_wildcard=saw_unknown_wc,
                    next_ordinal=ordinal,
                )
                slots.extend(star_slots)
                continue

            # Regular projection expression
            if isinstance(proj, exp.Alias) and proj.alias:
                display_name: str | None = proj.alias.strip()
                output_name: str | None = display_name.lower() if display_name else None
                target_expr = proj.this
            elif isinstance(proj, exp.Column) and proj.name:
                display_name = proj.name.strip()
                output_name = display_name.lower() if display_name else None
                target_expr = proj
            else:
                display_name = None
                output_name = None
                target_expr = proj

            direct_origins, expr_wildcards = self._collect_expr_origins(target_expr, scope)
            slots.append(
                _OutputSlot(
                    ordinal=ordinal,
                    has_exact_ordinal=not saw_unknown_wc,
                    output_name=output_name,
                    display_name=display_name,
                    direct_origins=direct_origins,
                    wildcard_origins=expr_wildcards,
                    is_wildcard=False,
                )
            )
            ordinal += 1

        for slot in slots:
            if slot.output_name and slot.direct_origins:
                named_direct[slot.output_name] = _dedup_origins(
                    [*named_direct.get(slot.output_name, []), *slot.direct_origins]
                )
            if slot.wildcard_origins:
                wildcards.extend(slot.wildcard_origins)

        summary = _ScopeSummary(
            slots=slots,
            named_direct=named_direct,
            wildcards=_merge_wildcards(wildcards),
            has_wildcard=saw_unknown_wc,
        )
        alias_cols = _explicit_alias_columns(expr.parent)
        if alias_cols:
            summary = _apply_alias_columns(summary, alias_cols)
        return summary

    def _summarize_setop(self, scope: Scope) -> _ScopeSummary:
        expr = scope.expression
        assert isinstance(expr, exp.SetOperation)
        branches = [self._summarize_scope(child) for child in scope.union_scopes]
        if not branches:
            return _ScopeSummary()
        if len(branches) == 1:
            return branches[0]

        left, right = branches[0], branches[1]
        by_name = bool(expr.args.get("by_name"))
        any_wc = left.has_wildcard or right.has_wildcard
        merged_wildcards = _merge_wildcards([*left.wildcards, *right.wildcards])

        if by_name:
            # Align by output column name (DuckDB UNION BY NAME)
            by_col: dict[str, _OutputSlot] = {}
            order: list[str] = []
            for branch in branches:
                for slot in branch.slots:
                    if slot.is_wildcard or not slot.output_name:
                        continue
                    if slot.output_name not in by_col:
                        by_col[slot.output_name] = _OutputSlot(
                            ordinal=len(order),
                            has_exact_ordinal=False,
                            output_name=slot.output_name,
                            display_name=slot.display_name,
                            direct_origins=list(slot.direct_origins),
                            wildcard_origins=list(slot.wildcard_origins),
                        )
                        order.append(slot.output_name)
                    else:
                        existing = by_col[slot.output_name]
                        existing.direct_origins = _dedup_origins(
                            [*existing.direct_origins, *slot.direct_origins]
                        )
                        existing.wildcard_origins = _merge_wildcards(
                            [*existing.wildcard_origins, *slot.wildcard_origins]
                        )
            slots = [by_col[k] for k in order]
            if merged_wildcards:
                slots.append(
                    _OutputSlot(
                        ordinal=len(slots),
                        has_exact_ordinal=False,
                        output_name=None,
                        display_name="*",
                        wildcard_origins=merged_wildcards,
                        is_wildcard=True,
                    )
                )
        else:
            # Standard positional SQL UNION / INTERSECT / EXCEPT:
            # output names come from the leftmost branch, origins merge by ordinal.
            left_exact = [s for s in left.slots if s.has_exact_ordinal and not s.is_wildcard]
            right_exact = [s for s in right.slots if s.has_exact_ordinal and not s.is_wildcard]
            max_exact = max(len(left_exact), len(right_exact))

            slots = []
            for idx in range(max_exact):
                l_slot = left_exact[idx] if idx < len(left_exact) else None
                r_slot = right_exact[idx] if idx < len(right_exact) else None
                # Every slot in left_exact / right_exact precedes any wildcard in its own branch,
                # so its 0-based position is its exact positional ordinal in the set operation.
                exact_here = l_slot is not None or r_slot is not None
                out_name = (
                    l_slot.output_name
                    if l_slot is not None
                    else (r_slot.output_name if r_slot is not None else None)
                )
                disp_name = (
                    l_slot.display_name
                    if l_slot is not None
                    else (r_slot.display_name if r_slot is not None else None)
                )
                direct = _dedup_origins(
                    [
                        *(l_slot.direct_origins if l_slot else []),
                        *(r_slot.direct_origins if r_slot else []),
                    ]
                )
                slot_wcs = _merge_wildcards(
                    [
                        *(l_slot.wildcard_origins if l_slot else []),
                        *(r_slot.wildcard_origins if r_slot else []),
                    ]
                )
                slots.append(
                    _OutputSlot(
                        ordinal=idx,
                        has_exact_ordinal=exact_here,
                        output_name=out_name,
                        display_name=disp_name,
                        direct_origins=direct,
                        wildcard_origins=slot_wcs,
                        is_wildcard=False,
                    )
                )

            # Carry forward any non-exact direct slots (after a wildcard in either branch)
            for branch in (left, right):
                for s in branch.slots:
                    if not s.has_exact_ordinal and not s.is_wildcard and (s.direct_origins or s.wildcard_origins):
                        slots.append(
                            _OutputSlot(
                                ordinal=len(slots),
                                has_exact_ordinal=False,
                                output_name=s.output_name,
                                display_name=s.display_name,
                                direct_origins=list(s.direct_origins),
                                wildcard_origins=list(s.wildcard_origins),
                                is_wildcard=False,
                            )
                        )

            if merged_wildcards:
                slots.append(
                    _OutputSlot(
                        ordinal=len(slots),
                        has_exact_ordinal=False,
                        output_name=None,
                        display_name="*",
                        wildcard_origins=merged_wildcards,
                        is_wildcard=True,
                    )
                )

        named_direct: dict[str, list[_PiiOrigin]] = {}
        for slot in slots:
            if slot.output_name and slot.direct_origins:
                named_direct[slot.output_name] = _dedup_origins(
                    [*named_direct.get(slot.output_name, []), *slot.direct_origins]
                )

        summary = _ScopeSummary(
            slots=slots,
            named_direct=named_direct,
            wildcards=merged_wildcards,
            has_wildcard=any_wc,
        )
        alias_cols = _explicit_alias_columns(expr.parent)
        if alias_cols:
            summary = _apply_alias_columns(summary, alias_cols)
        return summary

    def _summarize_scope(self, scope: Scope) -> _ScopeSummary:
        sid = id(scope)
        if sid in self._memo:
            return self._memo[sid]
        if sid in self._visiting:
            # Recursive CTE self-reference: return empty to break cycle
            return _ScopeSummary()

        self._visiting.add(sid)
        try:
            expr = scope.expression
            if isinstance(expr, exp.Select):
                summary = self._summarize_select(scope)
            elif isinstance(expr, exp.SetOperation):
                summary = self._summarize_setop(scope)
            else:
                summary = _ScopeSummary()
            self._memo[sid] = summary
            return summary
        finally:
            self._visiting.discard(sid)

    def analyze(self) -> PiiAnalysis:
        root_summary = self._summarize_scope(self._root_scope)
        violations: list[PiiViolation] = []
        redacted_indices: set[int] = set()
        redacted_names: set[str] = set()
        seen_direct: set[tuple[str, str, str | None, str | None]] = set()
        seen_wildcards: set[tuple[str, str | None, tuple[str, ...]]] = set()
        has_wildcard_exposure = False

        for slot in root_summary.slots:
            if slot.direct_origins:
                if slot.has_exact_ordinal:
                    redacted_indices.add(slot.ordinal)
                if slot.output_name:
                    redacted_names.add(slot.output_name)
                out_col = slot.display_name
                for origin in slot.direct_origins:
                    dedup_key = (
                        origin.table.lower(),
                        origin.column.lower(),
                        out_col.lower() if out_col else None,
                        origin.alias.lower() if origin.alias else None,
                    )
                    if dedup_key in seen_direct:
                        continue
                    seen_direct.add(dedup_key)
                    target_desc = (
                        f"Table '{origin.table}' (alias '{origin.alias}')"
                        if origin.alias
                        else f"Table '{origin.table}'"
                    )
                    if out_col and out_col.lower() != origin.column.lower():
                        msg = (
                            f"{target_desc} exposes restricted column "
                            f"'{origin.column}' as '{out_col}'."
                        )
                    else:
                        msg = f"{target_desc} exposes restricted column '{origin.column}'."
                    violations.append(
                        PiiViolation(
                            table=origin.table,
                            column=origin.column,
                            output_column=out_col,
                            match_type="direct",
                            message=msg,
                            alias=origin.alias,
                        )
                    )

            if slot.wildcard_origins:
                has_wildcard_exposure = True
                if not slot.is_wildcard:
                    if slot.has_exact_ordinal:
                        redacted_indices.add(slot.ordinal)
                    if slot.output_name:
                        redacted_names.add(slot.output_name)
                for wc in slot.wildcard_origins:
                    if not wc.unexcluded_columns:
                        continue
                    for orig_col_lower, renamed_col_lower in wc.renamed.items():
                        if orig_col_lower in wc.unexcluded_columns:
                            redacted_names.add(renamed_col_lower)
                    cols_sorted_keys = tuple(sorted(wc.unexcluded_columns.keys()))
                    wc_key = (
                        wc.table.lower(),
                        wc.alias.lower() if wc.alias else None,
                        cols_sorted_keys,
                    )
                    if wc_key in seen_wildcards:
                        continue
                    seen_wildcards.add(wc_key)
                    cols_display = ", ".join(wc.unexcluded_columns.values())
                    target_desc = (
                        f"Table '{wc.table}' (alias '{wc.alias}')"
                        if wc.alias
                        else f"Table '{wc.table}'"
                    )
                    out_label = slot.display_name or "*"
                    msg = (
                        f"{target_desc} selected via wildcard ('*') may expose "
                        f"restricted column(s): {cols_display}."
                    )
                    violations.append(
                        PiiViolation(
                            table=wc.table,
                            column=cols_display,
                            output_column=out_label,
                            match_type="wildcard",
                            message=msg,
                            alias=wc.alias,
                        )
                    )

        return PiiAnalysis(
            violations=violations,
            redacted_output_indices=redacted_indices,
            redacted_output_names=redacted_names,
            has_wildcard_exposure=has_wildcard_exposure,
        )


# ---------------------------------------------------------------------------
# Public entrypoints
# ---------------------------------------------------------------------------


def analyze_query_pii(
    stmt: exp.Expression,
    *,
    pii_config: PiiConfig,
    table_rules: Iterable[TableRule] | None = None,
) -> PiiAnalysis:
    """Analyze a parsed SQL statement for PII / restricted-column exposures."""
    if not pii_config.enabled:
        return PiiAnalysis()

    rules_list = list(table_rules or [])
    referenced_restricted: set[str] = set()
    for tbl in extract_tables(stmt):
        referenced_restricted.update(
            _effective_restricted_columns(tbl, pii_config, rules_list).keys()
        )

    root_scope = build_scope(stmt)
    if root_scope is None:
        return PiiAnalysis(referenced_restricted_columns=referenced_restricted)

    analyzer = _PiiAnalyzer(root_scope, pii_config, rules_list)
    analysis = analyzer.analyze()
    analysis.referenced_restricted_columns = referenced_restricted
    return analysis


def analyze_sql_pii(
    sql: str,
    *,
    pii_config: PiiConfig,
    table_rules: Iterable[TableRule] | None = None,
    dialect: str | None = None,
) -> PiiAnalysis:
    """Parse ``sql`` and analyze it for PII / restricted-column exposures."""
    if not pii_config.enabled:
        return PiiAnalysis()

    norm_dialect = dialect.strip().lower() if dialect and dialect.strip() else None
    try:
        parsed = sqlglot.parse(sql, dialect=norm_dialect)
    except Exception:
        return PiiAnalysis()
    statements = [s for s in parsed if s is not None]
    if not statements:
        return PiiAnalysis()
    return analyze_query_pii(
        statements[0],
        pii_config=pii_config,
        table_rules=table_rules,
    )


def _hash_value(value: Any, *, salt: str) -> str:
    digest = hashlib.sha256((salt + str(value)).encode("utf-8")).hexdigest()[:16]
    return f"sha256:{digest}"


def apply_redaction(
    columns: list[str],
    rows: list[list[Any]],
    raw_text: str | None,
    analysis: PiiAnalysis,
    pii_config: PiiConfig,
) -> tuple[list[list[Any]], str | None, list[str]]:
    """Redact or hash restricted output columns (and suppress unsafe unstructured raw_text).

    Returns ``(redacted_rows, redacted_raw_text, redacted_column_names)``.
    """
    if not pii_config.enabled or pii_config.redaction == "none":
        return rows, raw_text, []

    if columns:
        target_indices: set[int] = {
            idx for idx in analysis.redacted_output_indices if 0 <= idx < len(columns)
        }
        for idx, col_name in enumerate(columns):
            norm = col_name.strip().lower()
            if (
                norm in analysis.redacted_output_names
                or norm in analysis.referenced_restricted_columns
            ):
                target_indices.add(idx)

        if not target_indices:
            return rows, raw_text, []

        mode = pii_config.redaction
        placeholder = pii_config.redact_placeholder
        salt = os.environ.get("SQLKEEPER_PII_HASH_SALT", "") if mode == "hash" else ""

        new_rows: list[list[Any]] = []
        for row in rows:
            new_row = list(row)
            for idx in target_indices:
                if idx < len(new_row) and new_row[idx] is not None:
                    if mode == "redact":
                        new_row[idx] = placeholder
                    else:
                        new_row[idx] = _hash_value(new_row[idx], salt=salt)
            new_rows.append(new_row)

        redacted_cols = [columns[idx] for idx in sorted(target_indices)]
        return new_rows, raw_text, redacted_cols

    if raw_text is not None and analysis.violations:
        exposed = ", ".join(
            dict.fromkeys(f"{v.table}.{v.column}" for v in analysis.violations)
        )
        suppressed_notice = (
            f"[REDACTED: Unstructured text output suppressed because PII redaction "
            f"(mode='{pii_config.redaction}') is enabled and this query may expose "
            f"restricted column(s): {exposed}.]"
        )
        return rows, suppressed_notice, ["raw_text"]

    return rows, raw_text, []
