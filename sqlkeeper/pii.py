"""Opt-in AST-based PII / restricted-column detection and result redaction."""

from __future__ import annotations

import hashlib
import itertools
import math
import os
import re
from dataclasses import dataclass, field
from decimal import Decimal, DecimalException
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


@dataclass(frozen=True)
class _SlotExpectation:
    """Compact runtime matching metadata for one non-wildcard root projection slot."""

    ordinal: int | None
    from_end_offset: int | None
    display_name: str | None
    output_name: str | None
    generated_names: tuple[str, ...]
    is_restricted: bool
    is_dynamic_columns: bool = False
    quoted: bool = False
    raw_name: str | None = None
    primary_generated_names: tuple[str, ...] = ()


@dataclass
class PiiAnalysis:
    """Result of AST-based PII lineage analysis for a query."""

    violations: list[PiiViolation] = field(default_factory=list)
    redacted_output_indices: set[int] = field(default_factory=set)
    redacted_from_end_offsets: set[int] = field(default_factory=set)
    redacted_output_names: set[str] = field(default_factory=set)
    unpositioned_redacted_names: set[str] = field(default_factory=set)
    wildcard_restricted_names: set[str] = field(default_factory=set)
    unpositioned_spans: list[tuple[int, int]] = field(default_factory=list)
    redact_all_columns: bool = False
    use_fallback_name_matching: bool = False
    referenced_restricted_columns: set[str] = field(default_factory=set)
    has_wildcard_exposure: bool = False
    expected_projection_count: int | None = None
    expected_output_names: dict[int, str] = field(default_factory=dict)
    expected_from_end_names: dict[int, str] = field(default_factory=dict)
    restricted_slot_names: list[tuple[str, ...]] = field(default_factory=list)
    output_slots: list[_SlotExpectation] = field(default_factory=list)
    possible_output_layouts: list[tuple[list[_SlotExpectation], int | None]] = field(
        default_factory=list
    )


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
    fixed_width: bool = True
    from_end_offset: int | None = None
    is_dynamic_columns: bool = False
    generated_names: tuple[str, ...] = ()
    quoted: bool = False
    primary_generated_names: tuple[str, ...] = ()
    has_ambiguous_unaliased_name: bool = False


@dataclass
class _ScopeSummary:
    """Summarized PII lineage of a query scope's outputs."""

    slots: list[_OutputSlot] = field(default_factory=list)
    named_direct: dict[str, list[_PiiOrigin]] = field(default_factory=dict)
    generated_direct: dict[str, list[_PiiOrigin]] = field(default_factory=dict)
    known_unrestricted_explicit: set[str] = field(default_factory=set)
    known_unrestricted_generated: set[str] = field(default_factory=set)
    unaliased_restricted_expr_origins: list[_PiiOrigin] = field(default_factory=list)
    wildcards: list[_WildcardOrigin] = field(default_factory=list)
    has_wildcard: bool = False
    opaque_origins: list[_PiiOrigin] = field(default_factory=list)
    opaque_wildcards: list[_WildcardOrigin] = field(default_factory=list)
    taints_all_outputs: bool = False
    unpositioned_spans: list[tuple[int, int]] = field(default_factory=list)
    has_unpositioned_taint: bool = False
    possible_layouts: list[list[_OutputSlot]] | None = None


_MAX_BY_NAME_LAYOUTS = 64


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
    """Return all referenced sources in ``scope``, tolerating duplicate bare names and LATERAL sources."""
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

    if scope.lateral_sources:
        parent_refs: dict[str, exp.Expression] = {}
        if scope.parent is not None:
            for ref_name, ref_node in scope.parent.references:
                parent_refs.setdefault(ref_name, ref_node)
        for name, src in scope.lateral_sources.items():
            if name in result:
                continue
            if name in parent_refs:
                lat_node: exp.Expression = parent_refs[name]
            elif isinstance(src, Scope):
                lat_node = src.expression.parent or src.expression
            else:
                lat_node = src
            result[name] = (lat_node, src)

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
    if not qual_parts:
        return False

    explicit_alias = getattr(node, "alias", "") or ""
    if explicit_alias:
        return qual_parts == [explicit_alias.lower()]

    if isinstance(source, exp.Table):
        table_parts = [p.lower() for p in (source.catalog, source.db, source.name) if p]
        if not table_parts:
            return False
        overlap = min(len(table_parts), len(qual_parts))
        return table_parts[-overlap:] == qual_parts[-overlap:]

    ref_name = (getattr(node, "name", "") or source_key).lower()
    return qual_parts == [ref_name]


def _explicit_alias_column_specs(node: exp.Expression | None) -> list[tuple[str, bool]]:
    """Return ``(name, quoted)`` pairs from a CTE/Subquery/Table alias column list."""
    if node is None:
        return []
    alias = node.args.get("alias")
    if isinstance(alias, exp.TableAlias) and alias.columns:
        return [
            (c.name, bool(getattr(c, "quoted", False)))
            for c in alias.columns
            if getattr(c, "name", "")
        ]
    return []


def _explicit_alias_columns(node: exp.Expression | None) -> list[str]:
    """Return explicit column alias list from a CTE/Subquery/Table alias (e.g. ``x(id, contact)``)."""
    return [name for name, _quoted in _explicit_alias_column_specs(node)]


def _is_dynamic_columns_expr(node: exp.Expression) -> bool:
    """Return True if ``node`` is a DuckDB/dynamic ``COLUMNS(...)`` column selector."""
    if isinstance(node, exp.Columns):
        return True
    return bool(isinstance(node, exp.Anonymous) and str(node.name).strip().lower() == "columns")


def _iter_shallow_columns_and_subqueries(
    root_expr: exp.Expression,
) -> tuple[list[exp.Column], list[exp.Expression], bool]:
    """Collect shallow ``exp.Column`` nodes, immediate nested queries, and dynamic ``COLUMNS(...)`` flag."""
    cols: list[exp.Column] = []
    subqueries: list[exp.Expression] = []
    has_dynamic_columns = False

    def _walk(node: exp.Expression) -> None:
        nonlocal has_dynamic_columns
        if _is_dynamic_columns_expr(node):
            has_dynamic_columns = True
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
    return cols, subqueries, has_dynamic_columns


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


def _wildcards_to_direct_origins(wildcards: Iterable[_WildcardOrigin]) -> list[_PiiOrigin]:
    """Flatten unexcluded restricted columns from wildcards into direct origins."""
    origins: list[_PiiOrigin] = []
    for wc in wildcards:
        for canonical in wc.unexcluded_columns.values():
            origins.append(_PiiOrigin(table=wc.table, column=canonical, alias=wc.alias))
    return _dedup_origins(origins)


def _clone_slot(slot: _OutputSlot, **overrides: Any) -> _OutputSlot:
    """Return a shallow-copied ``_OutputSlot`` with independent origin lists."""
    return _OutputSlot(
        ordinal=overrides.get("ordinal", slot.ordinal),
        has_exact_ordinal=overrides.get("has_exact_ordinal", slot.has_exact_ordinal),
        output_name=overrides.get("output_name", slot.output_name),
        display_name=overrides.get("display_name", slot.display_name),
        direct_origins=list(overrides.get("direct_origins", slot.direct_origins)),
        wildcard_origins=list(overrides.get("wildcard_origins", slot.wildcard_origins)),
        is_wildcard=overrides.get("is_wildcard", slot.is_wildcard),
        fixed_width=overrides.get("fixed_width", slot.fixed_width),
        from_end_offset=overrides.get("from_end_offset", slot.from_end_offset),
        is_dynamic_columns=overrides.get("is_dynamic_columns", slot.is_dynamic_columns),
        generated_names=overrides.get("generated_names", slot.generated_names),
        quoted=overrides.get("quoted", slot.quoted),
        primary_generated_names=overrides.get(
            "primary_generated_names", slot.primary_generated_names
        ),
        has_ambiguous_unaliased_name=overrides.get(
            "has_ambiguous_unaliased_name", slot.has_ambiguous_unaliased_name
        ),
    )


def _slot_signature(slot: _OutputSlot) -> tuple[Any, ...]:
    """Return a hashable structural signature of one ``_OutputSlot``."""
    return (
        slot.output_name,
        slot.display_name,
        slot.quoted,
        slot.primary_generated_names,
        slot.generated_names,
        frozenset(slot.direct_origins),
        frozenset(
            (
                w.table.lower(),
                w.alias.lower() if w.alias else None,
                frozenset(w.unexcluded_columns.keys()),
                frozenset(w.renamed.items()),
            )
            for w in slot.wildcard_origins
        ),
        slot.is_wildcard,
        slot.fixed_width,
        slot.is_dynamic_columns,
        slot.has_exact_ordinal,
        slot.from_end_offset,
        slot.has_ambiguous_unaliased_name,
    )


def _layout_signature(layout: list[_OutputSlot]) -> tuple[Any, ...]:
    """Return a hashable structural signature of a concrete slot layout."""
    return tuple(_slot_signature(s) for s in layout)


def _dedup_layouts(layouts: list[list[_OutputSlot]]) -> list[list[_OutputSlot]]:
    """Deduplicate concrete slot layouts while preserving first-seen order."""
    seen: set[tuple[Any, ...]] = set()
    unique: list[list[_OutputSlot]] = []
    for layout in layouts:
        sig = _layout_signature(layout)
        if sig not in seen:
            seen.add(sig)
            unique.append(layout)
    return unique


def _summary_layouts(summary: _ScopeSummary) -> list[list[_OutputSlot]]:
    """Return all possible concrete slot layouts for ``summary``."""
    if summary.possible_layouts is not None:
        return summary.possible_layouts
    return [summary.slots]


def _iter_all_summary_slots(summary: _ScopeSummary) -> list[_OutputSlot]:
    """Return all slots across every possible layout of ``summary``."""
    if summary.possible_layouts is None:
        return summary.slots
    return [slot for layout in summary.possible_layouts for slot in layout]


def _collapse_overflow_layouts(
    layouts: list[list[_OutputSlot]],
) -> tuple[list[_OutputSlot], list[_PiiOrigin], list[_WildcardOrigin], bool]:
    """Fail-closed collapse when BY NAME layout combinations exceed ``_MAX_BY_NAME_LAYOUTS``.

    Preserves any exact common leading prefix shared by every layout and collapses
    divergent trailing positions behind an unknown-width wildcard marker.
    """
    if not layouts:
        return [], [], [], False
    min_len = min(len(layout) for layout in layouts)
    common_prefix = 0
    for idx in range(min_len):
        ref_sig = _slot_signature(layouts[0][idx])
        if all(_slot_signature(layout[idx]) == ref_sig for layout in layouts[1:]):
            common_prefix += 1
        else:
            break

    collapsed: list[_OutputSlot] = [
        _clone_slot(layouts[0][i], ordinal=i) for i in range(common_prefix)
    ]
    post_direct: list[_PiiOrigin] = []
    post_wcs: list[_WildcardOrigin] = []
    seen_post_sigs: set[tuple[Any, ...]] = set()
    post_slots: list[_OutputSlot] = []

    for layout in layouts:
        for slot in layout[common_prefix:]:
            post_direct.extend(slot.direct_origins)
            post_wcs.extend(slot.wildcard_origins)
            if slot.is_wildcard:
                continue
            unpos_slot = _clone_slot(
                slot,
                ordinal=0,
                has_exact_ordinal=False,
                fixed_width=False,
                from_end_offset=None,
            )
            sig = _slot_signature(unpos_slot)
            if sig not in seen_post_sigs:
                seen_post_sigs.add(sig)
                post_slots.append(unpos_slot)

    post_direct = _dedup_origins(post_direct)
    post_wcs = _merge_wildcards(post_wcs)
    collapsed.append(
        _OutputSlot(
            ordinal=len(collapsed),
            has_exact_ordinal=False,
            output_name=None,
            display_name="*",
            wildcard_origins=list(post_wcs),
            is_wildcard=True,
            fixed_width=False,
            is_dynamic_columns=bool(post_direct or post_wcs),
        )
    )
    for slot in post_slots:
        slot.ordinal = len(collapsed)
        collapsed.append(slot)
    taints_all = bool(post_direct or post_wcs)
    return collapsed, post_direct, post_wcs, taints_all


def _apply_alias_columns_to_layout(
    layout: list[_OutputSlot],
    alias_specs: list[tuple[str, bool]],
    *,
    has_wildcard: bool,
    opaque_origins: list[_PiiOrigin],
    wildcards: list[_WildcardOrigin],
    opaque_wildcards: list[_WildcardOrigin],
) -> tuple[list[_OutputSlot], dict[str, list[_PiiOrigin]], set[str]]:
    """Apply an explicit column alias list to one concrete slot layout."""
    if not has_wildcard:
        new_slots: list[_OutputSlot] = []
        for idx, slot in enumerate(layout):
            if idx < len(alias_specs):
                raw_alias, is_quoted = alias_specs[idx]
                alias_clean = raw_alias if is_quoted else raw_alias.strip(" \t\n\r\f\v")
                alias_lower = alias_clean.lower()
                new_slots.append(
                    _OutputSlot(
                        ordinal=slot.ordinal,
                        has_exact_ordinal=slot.has_exact_ordinal,
                        output_name=alias_lower,
                        display_name=alias_clean,
                        direct_origins=list(slot.direct_origins),
                        wildcard_origins=list(slot.wildcard_origins),
                        is_wildcard=slot.is_wildcard,
                        fixed_width=slot.fixed_width,
                        from_end_offset=slot.from_end_offset,
                        is_dynamic_columns=slot.is_dynamic_columns,
                        quoted=is_quoted,
                    )
                )
            else:
                new_slots.append(_clone_slot(slot))
        return new_slots, {}, set()

    first_wc_idx = 0
    for slot in layout:
        if slot.has_exact_ordinal and not slot.is_wildcard and slot.fixed_width:
            first_wc_idx += 1
        else:
            break

    new_slots = []
    for idx, slot in enumerate(layout):
        if idx < first_wc_idx and idx < len(alias_specs):
            raw_alias, is_quoted = alias_specs[idx]
            alias_clean = raw_alias if is_quoted else raw_alias.strip(" \t\n\r\f\v")
            alias_lower = alias_clean.lower()
            new_slots.append(
                _OutputSlot(
                    ordinal=slot.ordinal,
                    has_exact_ordinal=slot.has_exact_ordinal,
                    output_name=alias_lower,
                    display_name=alias_clean,
                    direct_origins=list(slot.direct_origins),
                    wildcard_origins=list(slot.wildcard_origins),
                    is_wildcard=slot.is_wildcard,
                    fixed_width=slot.fixed_width,
                    from_end_offset=slot.from_end_offset,
                    is_dynamic_columns=slot.is_dynamic_columns,
                    quoted=is_quoted,
                )
            )
        else:
            new_slots.append(_clone_slot(slot))

    post_wc_origins: list[_PiiOrigin] = list(opaque_origins)
    post_wc_origins.extend(_wildcards_to_direct_origins(wildcards))
    post_wc_origins.extend(_wildcards_to_direct_origins(opaque_wildcards))
    for slot in layout[first_wc_idx:]:
        post_wc_origins.extend(slot.direct_origins)
        post_wc_origins.extend(_wildcards_to_direct_origins(slot.wildcard_origins))
    post_wc_origins = _dedup_origins(post_wc_origins)

    extra_named: dict[str, list[_PiiOrigin]] = {}
    extra_unrestricted: set[str] = set()
    for raw_alias, is_quoted in alias_specs[first_wc_idx:]:
        alias_clean = raw_alias if is_quoted else raw_alias.strip(" \t\n\r\f\v")
        alias_lower = alias_clean.lower()
        if not alias_lower:
            continue
        if post_wc_origins:
            extra_named[alias_lower] = _dedup_origins(
                [*extra_named.get(alias_lower, []), *post_wc_origins]
            )
        else:
            extra_unrestricted.add(alias_lower)

    return new_slots, extra_named, extra_unrestricted


def _apply_alias_columns(
    summary: _ScopeSummary,
    alias_cols: list[str] | list[tuple[str, bool]],
) -> _ScopeSummary:
    """Rename a scope summary's output slots when an explicit column alias list is present.

    - For non-wildcard scopes: apply partial or full alias lists positionally across every
      possible layout while preserving remaining unaliased slots.
    - For wildcard scopes: apply exact leading aliases before the first wildcard, and
      conservatively taint aliases at/after the wildcard with all wildcard/post-wildcard
      restricted origins because column ordinals are unknown from the AST alone.
    """
    if not alias_cols:
        return summary

    alias_specs: list[tuple[str, bool]] = [
        item if isinstance(item, tuple) else (item, False) for item in alias_cols
    ]

    source_layouts = _summary_layouts(summary)
    renamed_layouts: list[list[_OutputSlot]] = []
    extra_named_all: dict[str, list[_PiiOrigin]] = {}
    extra_unrestricted_all: set[str] = set()

    for layout in source_layouts:
        new_layout, extra_named, extra_unrestricted = _apply_alias_columns_to_layout(
            layout,
            alias_specs,
            has_wildcard=summary.has_wildcard,
            opaque_origins=summary.opaque_origins,
            wildcards=summary.wildcards,
            opaque_wildcards=summary.opaque_wildcards,
        )
        renamed_layouts.append(new_layout)
        for k, v in extra_named.items():
            extra_named_all[k] = _dedup_origins([*extra_named_all.get(k, []), *v])
        extra_unrestricted_all.update(extra_unrestricted)

    unique_renamed = _dedup_layouts(renamed_layouts)
    # Preserve 1-to-1 layout index alignment with `summary.possible_layouts` whenever
    # multiple distinct layouts remain, so self-joined CTE references with different
    # consumer alias lists (e.g. `FROM q l(x, y, z) CROSS JOIN q r`) stay aligned.
    if len(unique_renamed) <= 1:
        kept_layouts = unique_renamed
        out_possible_layouts: list[list[_OutputSlot]] | None = None
    elif len(source_layouts) > 1 and len(renamed_layouts) <= _MAX_BY_NAME_LAYOUTS:
        kept_layouts = renamed_layouts
        out_possible_layouts = renamed_layouts
    else:
        kept_layouts = unique_renamed
        out_possible_layouts = unique_renamed if len(unique_renamed) > 1 else None

    (
        named_direct,
        generated_direct,
        known_unrestricted_explicit,
        known_unrestricted_generated,
        unaliased_restricted_expr_origins,
    ) = _build_scope_slot_indices_from_layouts(kept_layouts)

    for k, v in extra_named_all.items():
        named_direct[k] = _dedup_origins([*named_direct.get(k, []), *v])
    known_unrestricted_explicit.update(extra_unrestricted_all)
    known_unrestricted_explicit.difference_update(named_direct.keys())

    return _ScopeSummary(
        slots=kept_layouts[0],
        named_direct=named_direct,
        generated_direct=generated_direct,
        known_unrestricted_explicit=known_unrestricted_explicit,
        known_unrestricted_generated=known_unrestricted_generated,
        unaliased_restricted_expr_origins=unaliased_restricted_expr_origins,
        wildcards=list(summary.wildcards),
        has_wildcard=summary.has_wildcard,
        opaque_origins=list(summary.opaque_origins),
        opaque_wildcards=list(summary.opaque_wildcards),
        taints_all_outputs=summary.taints_all_outputs,
        unpositioned_spans=list(summary.unpositioned_spans),
        has_unpositioned_taint=summary.has_unpositioned_taint,
        possible_layouts=out_possible_layouts,
    )


def _star_modifiers(
    star: exp.Star,
) -> tuple[
    set[str],
    list[tuple[list[str], str]],
    set[str],
    list[exp.Alias],
    dict[str, str],
    list[tuple[list[str], str, str]],
]:
    """Extract unqualified/qualified EXCLUDE, REPLACE, and RENAME modifiers from ``exp.Star``."""
    unqualified_except: set[str] = set()
    qualified_except: list[tuple[list[str], str]] = []
    for c in star.args.get("except_") or []:
        name = getattr(c, "name", "")
        if not name:
            continue
        col_lower = name.lower()
        qual_parts = _column_qualifier_parts(c) if isinstance(c, exp.Column) else []
        if qual_parts:
            qualified_except.append((qual_parts, col_lower))
        else:
            unqualified_except.add(col_lower)

    replace_aliases = [
        item
        for item in (star.args.get("replace") or [])
        if isinstance(item, exp.Alias) and item.alias
    ]
    replace_targets = {item.alias.lower() for item in replace_aliases}

    unqualified_rename: dict[str, str] = {}
    qualified_rename: list[tuple[list[str], str, str]] = []
    for item in star.args.get("rename") or []:
        if isinstance(item, exp.Alias) and getattr(item.this, "name", "") and item.alias:
            src_col = item.this.name.lower()
            dst_col = item.alias.lower()
            qual_parts = (
                _column_qualifier_parts(item.this) if isinstance(item.this, exp.Column) else []
            )
            if qual_parts:
                qualified_rename.append((qual_parts, src_col, dst_col))
            else:
                unqualified_rename[src_col] = dst_col

    return (
        unqualified_except,
        qualified_except,
        replace_targets,
        replace_aliases,
        unqualified_rename,
        qualified_rename,
    )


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


def _summary_fingerprint(summary: _ScopeSummary) -> tuple[Any, ...]:
    """Return a hashable structural fingerprint of a scope summary's PII lineage."""
    slot_fps = tuple(
        (
            slot.output_name,
            slot.generated_names,
            frozenset(slot.direct_origins),
            frozenset(
                (
                    w.table.lower(),
                    w.alias.lower() if w.alias else None,
                    frozenset(w.unexcluded_columns.keys()),
                    frozenset(w.renamed.items()),
                )
                for w in slot.wildcard_origins
            ),
        )
        for slot in summary.slots
    )
    named_fp = frozenset(
        (k, frozenset(v)) for k, v in summary.named_direct.items()
    )
    generated_fp = frozenset(
        (k, frozenset(v)) for k, v in summary.generated_direct.items()
    )
    wc_fp = frozenset(
        (
            w.table.lower(),
            w.alias.lower() if w.alias else None,
            frozenset(w.unexcluded_columns.keys()),
            frozenset(w.renamed.items()),
        )
        for w in summary.wildcards
    )
    opaque_wc_fp = frozenset(
        (
            w.table.lower(),
            w.alias.lower() if w.alias else None,
            frozenset(w.unexcluded_columns.keys()),
            frozenset(w.renamed.items()),
        )
        for w in summary.opaque_wildcards
    )
    layouts_fp = (
        tuple(_layout_signature(layout) for layout in summary.possible_layouts)
        if summary.possible_layouts is not None
        else ()
    )
    return (
        slot_fps,
        layouts_fp,
        named_fp,
        generated_fp,
        frozenset(summary.unaliased_restricted_expr_origins),
        wc_fp,
        frozenset(summary.opaque_origins),
        opaque_wc_fp,
        summary.taints_all_outputs,
        summary.has_unpositioned_taint,
    )


_SINGLE_DEDUP_SUFFIX_RE = re.compile(r"^(?P<base>.+)(?::\d+|_\d+)$")
_LEADING_FUNC_RE = re.compile(r"^([a-zA-Z_][a-zA-Z0-9_]*)\s*\(")

_FUNC_NAME_ALIASES: dict[str, tuple[str, ...]] = {
    "extract": ("extract", "date_part"),
    "date_part": ("date_part", "extract"),
    "position": ("position", "strpos", "instr", "charindex"),
    "str_position": ("position", "strpos", "instr", "charindex"),
    "strpos": ("strpos", "position"),
    "length": ("length", "char_length", "character_length", "octet_length"),
    "char_length": ("char_length", "character_length", "length"),
    "character_length": ("character_length", "char_length", "length"),
    "octet_length": ("octet_length", "byte_length", "length"),
    "byte_length": ("byte_length", "octet_length", "length"),
    "bit_length": ("bit_length", "length"),
    "overlay": ("overlay",),
    "typeof": ("typeof", "pg_typeof"),
    "pg_typeof": ("pg_typeof", "typeof"),
    "btrim": ("btrim", "trim"),
    "ltrim": ("ltrim", "trim"),
    "rtrim": ("rtrim", "trim"),
    "coalesce": ("coalesce",),
    "nullif": ("nullif",),
    "greatest": ("greatest",),
    "least": ("least",),
    "concat": ("concat",),
    "concat_ws": ("concat_ws",),
    "group_concat": ("string_agg", "group_concat", "listagg"),
    "string_agg": ("string_agg", "group_concat", "listagg"),
    "listagg": ("listagg", "string_agg", "group_concat"),
    "j_s_o_n_array_agg": ("json_agg", "jsonb_agg", "json_arrayagg"),
    "json_agg": ("json_agg", "jsonb_agg"),
    "jsonb_agg": ("jsonb_agg", "json_agg"),
    "j_s_o_n_object_agg": ("json_object_agg", "jsonb_object_agg", "json_objectagg"),
    "json_object_agg": ("json_object_agg", "jsonb_object_agg"),
    "jsonb_object_agg": ("jsonb_object_agg", "json_object_agg"),
    "to_char": ("to_char",),
    "date_trunc": ("date_trunc",),
    "split_part": ("split_part",),
    "array_to_string": ("array_to_string",),
    "regexp_replace": ("regexp_replace",),
}


_ASCII_LOWER_TABLE = str.maketrans(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
    "abcdefghijklmnopqrstuvwxyz",
)
_PLAIN_SQL_IDENT_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*$")
_EXPR_TOKEN_RE = re.compile(r"\w+")
_SQL_NUMERIC_LITERAL_RE = re.compile(
    r"(?<!\w)"
    r"(?:\d+(?:_\d+)*(?:\.(?:\d+(?:_\d+)*)?)?|\.\d+(?:_\d+)*)"
    r"(?:[eE][+-]?\d+(?:_\d+)*)?"
    r"(?!\w)"
)
_SQL_COMP_OP_RE = re.compile(
    r"!=|<>|<=|>=|!~~\*|!~~|~~~|~~\*|~~|=|<|>|\b(?:i?like|glob)\b",
    re.IGNORECASE,
)
_SQL_ARITH_OP_RE = re.compile(r"\|\||\*\*|[+\-/*%^]")
_POW_CALL_RE = re.compile(r"\b(?:pow|power)\s*\(", re.IGNORECASE)
_ARRAY_OR_LIST_VALUE_RE = re.compile(
    r"(?:\b(main)\s*\.\s*)?\blist_value\s*\(|\b(array)\s*\[",
    re.IGNORECASE,
)
_SIMPLE_CASE_ANYWHERE_RE = re.compile(r"\bcase\s+(?!when\b)", re.IGNORECASE)
_ANY_CASE_ANYWHERE_RE = re.compile(r"\bcase\b", re.IGNORECASE)
_DUCKDB_BOOL_CAST_PREFIX_RE = re.compile(r"\bcast\s*\(\s*$", re.IGNORECASE)
_DUCKDB_BOOL_CAST_SUFFIX_RE = re.compile(r"^\s+as\s+boolean\s*\)", re.IGNORECASE)
_DUCKDB_DOUBLE_CAST_SUFFIX_RE = re.compile(r"^\s+as\s+double\s*\)", re.IGNORECASE)
_BINARY_PLUS_PREV_CHARS = frozenset(')"\'`]')
_MAX_DUCKDB_CANON_CASE_COPY_NODES = 64


def _ascii_lower(text: str) -> str:
    """Lowercase ASCII letters A-Z only, matching DuckDB's ASCII case-insensitive column matching."""
    return text.translate(_ASCII_LOWER_TABLE)


def _is_expr_shaped_alias(name: str) -> bool:
    """Return True if an explicit alias contains non-identifier syntax (parens, spaces, operators)."""
    return bool(name) and _PLAIN_SQL_IDENT_RE.match(name) is None


_SQL_EXPR_NON_VALUE_KEYWORDS: frozenset[str] = frozenset(
    {
        "and",
        "as",
        "between",
        "bigint",
        "binary",
        "blob",
        "bool",
        "boolean",
        "bpchar",
        "by",
        "case",
        "cast",
        "char",
        "character",
        "date",
        "decimal",
        "distinct",
        "double",
        "else",
        "end",
        "escape",
        "false",
        "filter",
        "float",
        "float4",
        "float8",
        "from",
        "glob",
        "hugeint",
        "ilike",
        "in",
        "int",
        "int1",
        "int2",
        "int4",
        "int8",
        "int16",
        "int32",
        "int64",
        "int128",
        "integer",
        "is",
        "like",
        "logical",
        "long",
        "not",
        "null",
        "numeric",
        "or",
        "order",
        "over",
        "partition",
        "precision",
        "real",
        "short",
        "signed",
        "similar",
        "smallint",
        "string",
        "text",
        "then",
        "time",
        "timestamp",
        "timestamptz",
        "tinyint",
        "to",
        "true",
        "try_cast",
        "ubigint",
        "uhugeint",
        "uint1",
        "uint2",
        "uint4",
        "uint8",
        "uint16",
        "uint32",
        "uint64",
        "uint128",
        "uinteger",
        "usmallint",
        "utinyint",
        "varbinary",
        "varchar",
        "varying",
        "when",
        "where",
        "with",
        "zone",
    }
)
_FUNC_CALL_TOKEN_RE = re.compile(
    r'^(?:["`]?[a-zA-Z_][a-zA-Z0-9_]*["`]?\s*\.\s*)*["`]?([a-zA-Z_][a-zA-Z0-9_]*)["`]?\s*\('
)
_SCHEMA_QUAL_FUNC_LOOKAHEAD_RE = re.compile(
    r'\s*\.\s*(?:["`]?[a-zA-Z_][a-zA-Z0-9_]*["`]?\s*\.\s*)*["`]?[a-zA-Z_][a-zA-Z0-9_]*["`]?\s*\('
)
_DUCKDB_COMPATIBLE_FUNC_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"trim", "btrim", "ltrim", "rtrim"}),
    frozenset({"substr", "substring"}),
    frozenset({"pow", "power"}),
    frozenset({"count", "count_star"}),
    frozenset({"extract", "date_part", "datepart"}),
    frozenset({"ceil", "ceiling"}),
    frozenset({"length", "len", "char_length", "character_length", "strlen"}),
    frozenset({"lower", "lcase"}),
    frozenset({"upper", "ucase"}),
    frozenset({"ln", "log", "log10", "log2"}),
    frozenset({"mod", "fmod"}),
    frozenset({"strpos", "instr", "position"}),
    frozenset({"string_agg", "group_concat", "listagg"}),
    frozenset({"ifnull", "coalesce", "nvl"}),
    frozenset({"random", "rand"}),
    frozenset({"now", "current_timestamp", "get_current_timestamp"}),
    frozenset({"today", "current_date"}),
    frozenset({"md5", "md5_hex"}),
    frozenset({"hex", "to_hex"}),
    frozenset({"bit_length", "octet_length"}),
)
_DUCKDB_COMPATIBLE_FUNC_MAP: dict[str, frozenset[str]] = {}
for _grp in _DUCKDB_COMPATIBLE_FUNC_GROUPS:
    for _fn in _grp:
        _DUCKDB_COMPATIBLE_FUNC_MAP[_fn] = _DUCKDB_COMPATIBLE_FUNC_MAP.get(_fn, frozenset()) | _grp


def _funcs_compatible(f_alias: str, f_expr: str) -> bool:
    """Return True if ``f_alias`` and ``f_expr`` are the same function or a known DuckDB rename."""
    if f_alias == f_expr:
        return True
    return f_expr in _DUCKDB_COMPATIBLE_FUNC_MAP.get(f_alias, frozenset())


def _func_tuples_compatible(
    alias_funcs: tuple[str, ...],
    expr_funcs: tuple[str, ...],
) -> bool:
    """Return True if two ordered function-name tuples are element-wise DuckDB-compatible."""
    if len(alias_funcs) != len(expr_funcs):
        return False
    return all(_funcs_compatible(fa, fe) for fa, fe in zip(alias_funcs, expr_funcs, strict=True))


def _func_sets_compatible(
    alias_funcs: tuple[str, ...],
    expr_funcs: tuple[str, ...],
) -> bool:
    """Return True if every function on each side has a DuckDB-compatible match on the other."""
    if not alias_funcs and not expr_funcs:
        return True
    if not alias_funcs or not expr_funcs:
        return False
    return all(any(_funcs_compatible(fa, fe) for fe in expr_funcs) for fa in alias_funcs) and all(
        any(_funcs_compatible(fa, fe) for fa in alias_funcs) for fe in expr_funcs
    )


def _normalize_sql_number(raw: str) -> str:
    """Normalize a numeric SQL literal (integers, decimals, underscores, scientific notation)."""
    cleaned = raw.replace("_", "")
    try:
        val = Decimal(cleaned)
        if val.is_zero():
            return "0"
        return str(val.normalize())
    except (DecimalException, ValueError, OverflowError):
        return _ascii_lower(cleaned)


def _expr_column_and_literal_tokens(
    text: str,
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    int,
    int,
    bool,
    bool,
    tuple[str, ...],
    int,
    bool,
    bool,
    int,
]:
    """Return ordered ``(cols, nums, strs, bools, funcs, comp_ops, arith_ops, not_count, null_count, has_case, has_simple_case)``.

    Excludes SQL keywords/type names and schema/catalog qualifiers preceding a function call
    (e.g. ``main.`` in ``main."trim"(email)``). Records non-keyword function call names in order.
    Numeric literals (including decimals, trailing-dot floats, scientific notation such as
    ``1e2`` / ``1.e2`` / ``100.0``, and quoted numeric literals inside ``CAST('<num>' AS DOUBLE)``)
    are normalized via :class:`decimal.Decimal` in left-to-right order. DuckDB's synthetic
    ``CAST('t'/'f' AS BOOLEAN)`` casts and bare ``TRUE``/``FALSE`` keywords normalize into ``bools``.
    """
    segments = _split_sql_quoted_segments(text)
    str_tokens: list[str] = []
    masked_parts: list[str] = []
    for idx, (is_quoted, seg) in enumerate(segments):
        if is_quoted and seg.startswith("'") and seg.endswith("'"):
            low_seg = _ascii_lower(seg)
            if idx > 0 and idx + 1 < len(segments):
                prev_q, prev_seg = segments[idx - 1]
                next_q, next_seg = segments[idx + 1]
                if not prev_q and not next_q and _DUCKDB_BOOL_CAST_PREFIX_RE.search(prev_seg):
                    if low_seg in ("'t'", "'f'") and _DUCKDB_BOOL_CAST_SUFFIX_RE.match(next_seg):
                        masked_parts.append(" true " if low_seg == "'t'" else " false ")
                        continue
                    inner_lit = seg[1:-1].strip()
                    inner_unsigned = inner_lit.lstrip("+-")
                    if (
                        inner_unsigned
                        and _SQL_NUMERIC_LITERAL_RE.fullmatch(inner_unsigned)
                        and _DUCKDB_DOUBLE_CAST_SUFFIX_RE.match(next_seg)
                    ):
                        masked_parts.append(f" {inner_lit} ")
                        continue
            str_tokens.append(low_seg)
            masked_parts.append(" ")
        else:
            masked_parts.append(seg)
    masked = "".join(masked_parts)

    # Extract numeric literals first (including decimals, trailing dots, and scientific notation
    # like `1e2` / `1.e2`) and blank them out so tokens like `1e2` never become column identifiers
    # and signs inside exponents (`1e-2`, `1e+2`) are not misclassified as binary operators.
    num_tokens: list[str] = []

    def _consume_number(match: re.Match[str]) -> str:
        num_tokens.append(_normalize_sql_number(match.group(0)))
        return " " * (match.end() - match.start())

    masked_no_nums = _SQL_NUMERIC_LITERAL_RE.sub(_consume_number, masked)

    # Extract comparison/pattern operators outside quoted segments in order, normalizing DuckDB
    # aliases, and blank them out before scanning arithmetic ops so `*` in `~~*` is never
    # misclassified as multiplication.
    comp_ops: list[str] = []

    def _consume_comp_op(op_match: re.Match[str]) -> str:
        raw_op = _ascii_lower(op_match.group(0))
        if raw_op == "<>":
            comp_ops.append("!=")
        elif raw_op == "like":
            comp_ops.append("~~")
        elif raw_op == "ilike":
            comp_ops.append("~~*")
        elif raw_op == "glob":
            comp_ops.append("~~~")
        else:
            comp_ops.append(raw_op)
        return " " * (op_match.end() - op_match.start())

    masked_no_comp = _SQL_COMP_OP_RE.sub(_consume_comp_op, masked_no_nums)

    # Extract binary arithmetic/concat operators (`||`, `**`, `+`, `-`, `*`, `/`, `%`),
    # skipping unary `+` (dropped by SQLGlot) and `(*)` wildcards (such as `count(*)`).
    arith_ops: list[str] = []
    for op_match in _SQL_ARITH_OP_RE.finditer(masked_no_comp):
        raw_op = op_match.group(0)
        if raw_op in ("+", "*"):
            # Look backward in `masked` (before numeric blanking) to distinguish binary vs unary/wildcard.
            j = op_match.start() - 1
            while j >= 0 and masked[j].isspace():
                j -= 1
            if raw_op == "+":
                if j < 0 or not (
                    masked[j].isalnum() or masked[j] == "_" or masked[j] in _BINARY_PLUS_PREV_CHARS
                ):
                    continue
            elif j >= 0 and masked[j] == "(":
                continue
        arith_ops.append(raw_op)

    col_tokens: list[str] = []
    bool_tokens: list[str] = []
    func_tokens: list[str] = []
    logic_ops: list[str] = []
    not_count = 0
    null_count = 0
    array_ctor_count = 0
    has_is_pred = False
    has_distinct = False
    has_case = bool(_ANY_CASE_ANYWHERE_RE.search(masked_no_nums))
    has_simple_case = bool(_SIMPLE_CASE_ANYWHERE_RE.search(masked_no_nums))
    subscripts = 0
    for idx_ch, ch in enumerate(masked):
        if ch != "[":
            continue
        j = idx_ch - 1
        while j >= 0 and masked[j].isspace():
            j -= 1
        if j < 0:
            continue
        if masked[j] in (")", "]", '"', "`"):
            subscripts += 1
        elif masked[j].isalnum() or masked[j] == "_":
            w_start = j
            while w_start > 0 and (masked[w_start - 1].isalnum() or masked[w_start - 1] == "_"):
                w_start -= 1
            word = _ascii_lower(masked[w_start : j + 1])
            if word != "array" and word not in _SQL_EXPR_NON_VALUE_KEYWORDS:
                subscripts += 1
    seg_n = len(masked_no_nums)
    for match in _EXPR_TOKEN_RE.finditer(masked_no_nums):
        raw_tok = match.group(0)
        tok = _ascii_lower(raw_tok)
        start = match.start()
        prev_char = masked_no_nums[start - 1] if start > 0 else ""
        if tok == "not" and prev_char not in ('"', "`", "."):
            not_count += 1
            continue
        if tok == "is" and prev_char not in ('"', "`", "."):
            has_is_pred = True
            continue
        if tok == "distinct" and prev_char not in ('"', "`", "."):
            has_distinct = True
            continue
        if tok in ("and", "or") and prev_char not in ('"', "`", "."):
            logic_ops.append(tok)
            continue
        if tok == "null" and prev_char not in ('"', "`", "."):
            null_count += 1
            continue
        if tok in ("true", "false") and prev_char not in ('"', "`", "."):
            bool_tokens.append(tok)
            continue
        if tok in _SQL_EXPR_NON_VALUE_KEYWORDS:
            continue
        pos = match.end()
        if pos < seg_n and masked_no_nums[pos] in ('"', "`"):
            pos += 1
        while pos < seg_n and masked_no_nums[pos].isspace():
            pos += 1
        if (
            tok == "array"
            and prev_char not in ('"', "`", ".")
            and pos < seg_n
            and masked_no_nums[pos] == "["
        ):
            array_ctor_count += 1
            continue
        if pos < seg_n and masked_no_nums[pos] == "(":
            func_tokens.append(tok)
            if tok == "list_value":
                array_ctor_count += 1
            continue
        if (
            pos < seg_n
            and masked_no_nums[pos] == "."
            and _SCHEMA_QUAL_FUNC_LOOKAHEAD_RE.match(masked_no_nums, pos)
        ):
            continue
        col_tokens.append(tok)
    return (
        tuple(col_tokens),
        tuple(num_tokens),
        tuple(str_tokens),
        tuple(bool_tokens),
        tuple(func_tokens),
        tuple(comp_ops),
        tuple(arith_ops),
        not_count,
        null_count,
        has_case,
        has_simple_case,
        tuple(logic_ops),
        array_ctor_count,
        has_is_pred,
        has_distinct,
        subscripts,
    )


def _unwrap_outer_parens(text: str) -> str:
    """Strip balanced outer parentheses enclosing the entire SQL expression."""
    s = text.strip()
    while len(s) >= 2 and s[0] == "(" and s[-1] == ")":
        depth = 0
        quote: str | None = None
        encloses_all = True
        i = 0
        n = len(s)
        while i < n:
            ch = s[i]
            if quote is not None:
                if ch == quote:
                    if i + 1 < n and s[i + 1] == quote:
                        i += 2
                        continue
                    quote = None
                i += 1
                continue
            if ch in ("'", '"', "`"):
                quote = ch
            elif ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < n - 1:
                    encloses_all = False
                    break
            i += 1
        if not encloses_all or depth != 0:
            break
        s = s[1:-1].strip()
    return s


def _leading_func_name(text: str) -> str | None:
    """Return the function name ONLY if ``text`` (ignoring outer parens) is a standalone call."""
    stripped = _unwrap_outer_parens(text)
    m = _FUNC_CALL_TOKEN_RE.match(stripped)
    if not m:
        return None
    fn_name = _ascii_lower(m.group(1))
    if fn_name in _SQL_EXPR_NON_VALUE_KEYWORDS:
        return None
    depth = 0
    quote: str | None = None
    i = m.end() - 1
    n = len(stripped)
    while i < n:
        ch = stripped[i]
        if quote is not None:
            if ch == quote:
                if i + 1 < n and stripped[i + 1] == quote:
                    i += 2
                    continue
                quote = None
            i += 1
            continue
        if ch in ("'", '"', "`"):
            quote = ch
        elif ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return _ascii_lower(m.group(1)) if i == n - 1 else None
        i += 1
    return None


def _is_whitespace_only_mismatch(alias_key: str, expr_sql: str) -> bool:
    """Return True when ``alias_key`` and ``expr_sql`` differ solely in whitespace."""
    a = _unwrap_outer_parens(alias_key)
    e = _unwrap_outer_parens(expr_sql)
    return (
        _unquote_expr_name(a) != _unquote_expr_name(e)
        and _unquote_compact_expr_name(a) == _unquote_compact_expr_name(e)
    )


_DUCKDB_NEGATED_COMP_OP: dict[str, str] = {
    "=": "!=",
    "!=": "=",
    "<": ">=",
    ">=": "<",
    ">": "<=",
    "<=": ">",
    "~~": "!~~",
    "!~~": "~~",
    "~~*": "!~~*",
    "!~~*": "~~*",
}


def _comp_ops_valid_negation(
    alias_ops: tuple[str, ...],
    expr_ops: tuple[str, ...],
) -> bool:
    """Return True when ``alias_ops`` and ``expr_ops`` differ solely by valid DuckDB NOT inversions."""
    if len(alias_ops) != len(expr_ops):
        return False
    inverted = 0
    for ao, eo in zip(alias_ops, expr_ops, strict=True):
        if ao == eo:
            continue
        if _DUCKDB_NEGATED_COMP_OP.get(eo) == ao:
            inverted += 1
        else:
            return False
    return inverted > 0


def _bool_grouping_shape(
    text: str,
    *,
    ignore_leaf_not: bool = False,
) -> Any | None:
    """Return a flattened AND/OR/NOT grouping skeleton for ``text``, or None if unparseable."""
    try:
        parsed = sqlglot.parse_one(text, read="duckdb")
    except Exception:
        return None

    def _shape(node: exp.Expression) -> Any:
        while isinstance(node, exp.Paren) and node.this is not None:
            node = node.this
        if isinstance(node, (exp.And, exp.Or)):
            op_cls = type(node)
            parts: list[Any] = []

            def _flatten(cur: exp.Expression) -> None:
                while isinstance(cur, exp.Paren) and cur.this is not None:
                    cur = cur.this
                if isinstance(cur, op_cls):
                    if cur.this is not None:
                        _flatten(cur.this)
                    if cur.expression is not None:
                        _flatten(cur.expression)
                else:
                    parts.append(_shape(cur))

            _flatten(node)
            return (op_cls.__name__, tuple(parts))
        if isinstance(node, exp.Not) and node.this is not None:
            inner = node.this
            while isinstance(inner, exp.Paren) and inner.this is not None:
                inner = inner.this
            if isinstance(inner, (exp.And, exp.Or, exp.Not)):
                return ("Not", _shape(inner))
            return "leaf" if ignore_leaf_not else ("Not", "leaf")
        if node.find(exp.And, exp.Or, exp.Not) is not None:
            return tuple(_shape(child) for child in node.iter_expressions())
        return "leaf"

    return _shape(parsed)


def _mask_subscript_bodies(text: str) -> str:
    """Replace subscript index bodies ``[...]`` with empty ``[]`` while preserving array literals."""
    out: list[str] = []
    quote_char: str | None = None
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if quote_char is not None:
            out.append(ch)
            if ch == quote_char:
                if i + 1 < n and text[i + 1] == quote_char:
                    out.append(text[i + 1])
                    i += 2
                    continue
                quote_char = None
            i += 1
            continue
        if ch in ("'", '"', "`"):
            quote_char = ch
            out.append(ch)
            i += 1
            continue
        if ch == "[":
            # Determine if this `[` starts a subscript (not an array literal).
            j = len(out) - 1
            while j >= 0 and out[j].isspace():
                j -= 1
            is_subscript = False
            if j >= 0:
                if out[j] in (")", "]", '"', "`"):
                    is_subscript = True
                elif out[j].isalnum() or out[j] == "_":
                    w_start = j
                    while w_start > 0 and (out[w_start - 1].isalnum() or out[w_start - 1] == "_"):
                        w_start -= 1
                    word = _ascii_lower("".join(out[w_start : j + 1]))
                    if word != "array" and word not in _SQL_EXPR_NON_VALUE_KEYWORDS:
                        is_subscript = True
            if is_subscript:
                # Skip to the matching `]` respecting nested brackets and quotes.
                out.append("[")
                depth = 1
                inner_q: str | None = None
                i += 1
                while i < n and depth > 0:
                    c2 = text[i]
                    if inner_q is not None:
                        if c2 == inner_q:
                            if i + 1 < n and text[i + 1] == inner_q:
                                i += 2
                                continue
                            inner_q = None
                    elif c2 in ("'", '"', "`"):
                        inner_q = c2
                    elif c2 == "[":
                        depth += 1
                    elif c2 == "]":
                        depth -= 1
                    i += 1
                out.append("]")
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _expr_alias_could_match(
    alias_key: str,
    expr_sql: str,
    *,
    allow_pow_bridge: bool = False,
    allow_ambiguous_ops: bool = False,
    _masked_subscripts: bool = False,
) -> bool:
    """Return True if an expression-shaped explicit alias could plausibly be DuckDB's name for ``expr_sql``."""
    if _is_whitespace_only_mismatch(alias_key, expr_sql):
        return False
    (
        alias_cols,
        alias_nums,
        alias_strs,
        alias_bools,
        alias_funcs,
        alias_comp_ops,
        alias_arith_ops,
        alias_not_count,
        alias_nulls,
        alias_has_case,
        _alias_has_simple_case,
        alias_logic_ops,
        alias_array_ctors,
        alias_has_is_pred,
        _alias_has_distinct,
        alias_subscripts,
    ) = _expr_column_and_literal_tokens(alias_key)
    (
        expr_cols,
        expr_nums,
        expr_strs,
        expr_bools,
        expr_funcs,
        expr_comp_ops,
        expr_arith_ops,
        expr_not_count,
        expr_nulls,
        _expr_has_case,
        expr_has_simple_case,
        expr_logic_ops,
        expr_array_ctors,
        expr_has_is_pred,
        _expr_has_distinct,
        expr_subscripts,
    ) = _expr_column_and_literal_tokens(expr_sql)

    def _retry_masked_subscripts() -> bool:
        if (
            not _masked_subscripts
            and allow_ambiguous_ops
            and alias_subscripts > 0
            and alias_subscripts == expr_subscripts
        ):
            m_alias = _mask_subscript_bodies(alias_key)
            m_expr = _mask_subscript_bodies(expr_sql)
            if m_alias != alias_key or m_expr != expr_sql:
                return _expr_alias_could_match(
                    m_alias,
                    m_expr,
                    allow_pow_bridge=allow_pow_bridge,
                    allow_ambiguous_ops=True,
                    _masked_subscripts=True,
                )
        return False

    f_alias = _leading_func_name(alias_key)
    f_expr = _leading_func_name(expr_sql)
    if f_alias is not None and f_expr is not None and not _funcs_compatible(f_alias, f_expr):
        return False

    is_bounded_case = False
    if (
        alias_cols != expr_cols
        or alias_nums != expr_nums
        or alias_strs != expr_strs
        or alias_bools != expr_bools
    ):
        # When an unexpanded nested simple `CASE` hits the AST copy bound (either top-level or
        # inside a function/expression), DuckDB's searched `CASE` repeats subject tokens across
        # branches; preserve conservative lineage via sets.
        is_bounded_case = bool(
            alias_has_case
            and expr_has_simple_case
            and frozenset(alias_cols) == frozenset(expr_cols)
            and frozenset(alias_nums) == frozenset(expr_nums)
            and frozenset(alias_strs) == frozenset(expr_strs)
            and frozenset(alias_bools) == frozenset(expr_bools)
        )
        if not is_bounded_case:
            return _retry_masked_subscripts()

    if not is_bounded_case and alias_array_ctors != expr_array_ctors:
        return False

    if not is_bounded_case and alias_subscripts != expr_subscripts:
        return False

    if not is_bounded_case and alias_has_is_pred != expr_has_is_pred:
        return _retry_masked_subscripts()

    if not is_bounded_case and alias_logic_ops != expr_logic_ops:
        return _retry_masked_subscripts()

    has_escape_not_diff = allow_ambiguous_ops and any(
        f in ("like_escape", "ilike_escape", "not_like_escape", "not_ilike_escape")
        for f in (*alias_funcs, *expr_funcs)
    )
    if not is_bounded_case:
        if alias_not_count == expr_not_count:
            if alias_comp_ops and expr_comp_ops and alias_comp_ops != expr_comp_ops:
                return _retry_masked_subscripts()
        elif has_escape_not_diff:
            if (
                alias_comp_ops
                and expr_comp_ops
                and alias_comp_ops != expr_comp_ops
                and not _comp_ops_valid_negation(alias_comp_ops, expr_comp_ops)
            ):
                return _retry_masked_subscripts()
        elif not (
            alias_comp_ops
            and expr_comp_ops
            and _comp_ops_valid_negation(alias_comp_ops, expr_comp_ops)
        ):
            # When NOT counts differ without ambiguous escape rewrites, every differing
            # comparison operator must be an exact DuckDB negation pair (e.g. `~~*` <-> `!~~*`).
            return _retry_masked_subscripts()

    if not is_bounded_case and (alias_logic_ops or expr_logic_ops):
        ignore_leaf_not = bool(
            has_escape_not_diff
            or (alias_comp_ops and expr_comp_ops and alias_not_count != expr_not_count)
        )
        alias_shape = _bool_grouping_shape(alias_key, ignore_leaf_not=ignore_leaf_not)
        expr_shape = _bool_grouping_shape(expr_sql, ignore_leaf_not=ignore_leaf_not)
        if alias_shape is not None and expr_shape is not None and alias_shape != expr_shape:
            return _retry_masked_subscripts()

    pow_bridge = False
    eff_pow_bridge = allow_pow_bridge or allow_ambiguous_ops
    if alias_arith_ops != expr_arith_ops:
        if is_bounded_case and frozenset(alias_arith_ops) == frozenset(expr_arith_ops):
            pass
        elif eff_pow_bridge:
            alias_no_pow = tuple(op for op in alias_arith_ops if op not in ("**", "^"))
            expr_no_pow = tuple(op for op in expr_arith_ops if op not in ("**", "^"))
            pow_bridge = (alias_no_pow == expr_no_pow) and (
                (
                    any(op in ("**", "^") for op in alias_arith_ops)
                    and (
                        any(op in ("**", "^") for op in expr_arith_ops)
                        or bool(_POW_CALL_RE.search(expr_sql))
                    )
                )
                or (
                    any(op in ("**", "^") for op in expr_arith_ops)
                    and bool(_POW_CALL_RE.search(alias_key))
                )
            )
            if not pow_bridge:
                return _retry_masked_subscripts()
        else:
            return _retry_masked_subscripts()

    # Compare non-keyword function call names (catching e.g. `abs(id) + 1` vs `ceiling(id) + 1`)
    # while tolerating DuckDB operator<->function rewrites (`**`/`^` <-> `power`, `LIKE ... ESCAPE` <-> `like_escape`).
    cmp_alias_funcs = alias_funcs
    cmp_expr_funcs = expr_funcs
    if "list_value" in cmp_alias_funcs or "list_value" in cmp_expr_funcs:
        has_array_kw = (
            _ARRAY_KW_RE.search(alias_key) is not None
            or _ARRAY_KW_RE.search(expr_sql) is not None
        )
        merge_arr_main = bool(allow_ambiguous_ops and has_array_kw)

        def _ctor_seq(sql_text: str) -> tuple[str, ...]:
            seq: list[str] = []
            for m in _ARRAY_OR_LIST_VALUE_RE.finditer(sql_text):
                if m.group(2):
                    seq.append("arr_or_main" if merge_arr_main else "arr")
                elif m.group(1):
                    seq.append("arr_or_main" if merge_arr_main else "main")
                else:
                    seq.append("unqual")
            return tuple(seq)

        if _ctor_seq(alias_key) != _ctor_seq(expr_sql):
            return False
    if pow_bridge:
        cmp_alias_funcs = tuple(f for f in cmp_alias_funcs if f not in ("pow", "power"))
        cmp_expr_funcs = tuple(f for f in cmp_expr_funcs if f not in ("pow", "power"))
    if allow_ambiguous_ops:
        _ambig_norm = {
            "not_like_escape": "like_escape",
            "not_ilike_escape": "ilike_escape",
        }
        cmp_alias_funcs = tuple(_ambig_norm.get(f, f) for f in cmp_alias_funcs)
        cmp_expr_funcs = tuple(_ambig_norm.get(f, f) for f in cmp_expr_funcs)
        if (
            "list_value" in cmp_alias_funcs or "list_value" in cmp_expr_funcs
        ) and (
            _ARRAY_KW_RE.search(alias_key) is not None
            or _ARRAY_KW_RE.search(expr_sql) is not None
        ):
            cmp_alias_funcs = tuple(f for f in cmp_alias_funcs if f != "list_value")
            cmp_expr_funcs = tuple(f for f in cmp_expr_funcs if f != "list_value")
    if ("like_escape" in cmp_alias_funcs and any(op in ("~~", "~~*") for op in expr_comp_ops)) or (
        "like_escape" in cmp_expr_funcs and any(op in ("~~", "~~*") for op in alias_comp_ops)
    ):
        cmp_alias_funcs = tuple(f for f in cmp_alias_funcs if f != "like_escape")
        cmp_expr_funcs = tuple(f for f in cmp_expr_funcs if f != "like_escape")

    if is_bounded_case:
        if not _func_sets_compatible(cmp_alias_funcs, cmp_expr_funcs):
            return False
    elif not _func_tuples_compatible(cmp_alias_funcs, cmp_expr_funcs):
        return False

    if not (alias_cols or alias_nums or alias_strs or alias_bools):
        # Allow NULL-only or empty-array expressions (e.g. `TRIM(NULL)` <-> `main."trim"(NULL)`,
        # chained `NULL = NULL OR NULL = NULL OR NULL = NULL`, or ambiguous DuckDB operator forms)
        # when both sides have matching NULL counts and compatible operators/functions.
        if alias_nulls != expr_nulls:
            return False
        if allow_ambiguous_ops:
            return bool(
                alias_nulls > 0
                or alias_comp_ops
                or alias_arith_ops
                or alias_logic_ops
                or cmp_alias_funcs
                or alias_has_case
                or _ARRAY_KW_RE.search(alias_key) is not None
                or _ARRAY_KW_RE.search(expr_sql) is not None
            )
        if alias_nulls <= 0:
            return False
        if f_alias is not None or f_expr is not None:
            return (
                f_alias is not None
                and f_expr is not None
                and _funcs_compatible(f_alias, f_expr)
            )
        return bool(
            alias_comp_ops
            or alias_arith_ops
            or alias_logic_ops
            or cmp_alias_funcs
            or alias_has_case
            or alias_not_count > 0
            or alias_has_is_pred
        )
    return True


def _compact_sql_outside_quotes(name: str) -> str:
    """Strip whitespace ONLY outside quoted segments (``"..."``, `` `...` ``, ``'...'``).

    Preserves spaces inside quoted identifiers/literals so ``upper("e mail")`` never
    collapses into ``upper(email)``, while normalizing punctuation spacing such as
    ``COALESCE(email, "name")`` -> ``coalesce(email,"name")``.
    """
    out: list[str] = []
    quote_char: str | None = None
    s = name.strip()
    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
        if quote_char is not None:
            out.append(ch)
            if ch == quote_char:
                if i + 1 < n and s[i + 1] == quote_char:
                    out.append(s[i + 1])
                    i += 2
                    continue
                quote_char = None
            i += 1
            continue
        if ch in ('"', "`", "'"):
            quote_char = ch
            out.append(ch)
            i += 1
            continue
        if ch.isspace():
            if (
                out
                and (out[-1].isalnum() or out[-1] == "_")
                and i + 1 < n
                and (s[i + 1].isalnum() or s[i + 1] == "_")
            ):
                out.append(" ")
            i += 1
            continue
        out.append(ch)
        i += 1
    return _ascii_lower("".join(out))


def _compact_identifier(name: str) -> str:
    """Return a lowercased expression name compacted outside quoted segments."""
    return _compact_sql_outside_quotes(name)


def _split_sql_quoted_segments(sql: str) -> list[tuple[bool, str]]:
    """Split ``sql`` into ``(is_quoted, text)`` segments so rewrites never touch string literals."""
    segments: list[tuple[bool, str]] = []
    buf: list[str] = []
    quote_char: str | None = None
    i = 0
    n = len(sql)
    while i < n:
        ch = sql[i]
        if quote_char is not None:
            buf.append(ch)
            if ch == quote_char:
                if i + 1 < n and sql[i + 1] == quote_char:
                    buf.append(sql[i + 1])
                    i += 2
                    continue
                segments.append((True, "".join(buf)))
                buf = []
                quote_char = None
            i += 1
            continue
        if ch in ("'", '"', "`"):
            if buf:
                segments.append((False, "".join(buf)))
                buf = []
            quote_char = ch
            buf.append(ch)
            i += 1
            continue
        buf.append(ch)
        i += 1
    if buf:
        segments.append((quote_char is not None, "".join(buf)))
    return segments


def _normalize_sql_whitespace_outside_quotes(name: str) -> str:
    """Collapse runs of whitespace outside quoted segments while preserving quoted literals verbatim.

    Uses ASCII-only lowercasing so non-ASCII Unicode literals (e.g. ``'É'`` vs ``'é'``) stay distinct.
    """
    parts: list[str] = []
    for is_quoted, seg in _split_sql_quoted_segments(name):
        if is_quoted:
            parts.append(seg)
        else:
            parts.append(re.sub(r"\s+", " ", seg))
    return _ascii_lower("".join(parts).strip())


def _unquote_expr_name(name: str) -> str:
    """Return ASCII-lowercased expression name with identifier quotes stripped and whitespace normalized outside quotes."""
    parts: list[str] = []
    for is_quoted, seg in _split_sql_quoted_segments(name):
        if is_quoted:
            if seg.startswith("'") and seg.endswith("'"):
                parts.append(seg)
            else:
                parts.append(seg.replace('"', "").replace("`", ""))
        else:
            parts.append(re.sub(r"\s+", " ", seg.replace('"', "").replace("`", "")))
    return _ascii_lower("".join(parts).strip())


def _unquote_compact_expr_name(name: str) -> str:
    """Return quote-stripped expression name compacted only outside quoted segments."""
    return _compact_sql_outside_quotes(name).replace('"', "").replace("`", "")


def _expr_name_variants(name: str) -> tuple[str, ...]:
    """Return normalized lookup variants for an unaliased expression name."""
    variants: list[str] = []
    for cand in (
        _normalize_sql_whitespace_outside_quotes(name),
        _compact_identifier(name),
        _unquote_expr_name(name),
        _unquote_compact_expr_name(name),
    ):
        if cand and cand not in variants:
            variants.append(cand)
    return tuple(variants)


def _build_scope_slot_indices(
    slots: list[_OutputSlot],
) -> tuple[
    dict[str, list[_PiiOrigin]],
    dict[str, list[_PiiOrigin]],
    set[str],
    set[str],
    list[_PiiOrigin],
]:
    """Build explicit/generated restricted indices, known unrestricted sets, and unaliased restricted origins."""
    return _build_scope_slot_indices_from_layouts([slots])


def _build_scope_slot_indices_from_layouts(
    layouts: list[list[_OutputSlot]],
) -> tuple[
    dict[str, list[_PiiOrigin]],
    dict[str, list[_PiiOrigin]],
    set[str],
    set[str],
    list[_PiiOrigin],
]:
    """Build scope indices across one or more possible concrete slot layouts.

    Any column name that is restricted in *any* possible layout is recorded in
    ``named_direct`` / ``generated_direct`` and excluded from the known-unrestricted sets.
    """
    named_direct: dict[str, list[_PiiOrigin]] = {}
    generated_direct: dict[str, list[_PiiOrigin]] = {}
    known_unrestricted_explicit: set[str] = set()
    known_unrestricted_generated: set[str] = set()
    unaliased_restricted_expr_origins: list[_PiiOrigin] = []

    for layout in layouts:
        for slot in layout:
            if slot.is_wildcard:
                continue
            slot_origins = _dedup_origins(
                [
                    *slot.direct_origins,
                    *(
                        _wildcards_to_direct_origins(slot.wildcard_origins)
                        if slot.wildcard_origins
                        else []
                    ),
                ]
            )
            if slot_origins:
                if slot.output_name:
                    named_direct[slot.output_name] = _dedup_origins(
                        [*named_direct.get(slot.output_name, []), *slot_origins]
                    )
                else:
                    unaliased_restricted_expr_origins.extend(slot_origins)
                for gname in slot.generated_names:
                    for variant in _expr_name_variants(gname):
                        generated_direct[variant] = _dedup_origins(
                            [*generated_direct.get(variant, []), *slot_origins]
                        )
            else:
                if slot.output_name:
                    known_unrestricted_explicit.add(slot.output_name)
                for gname in slot.generated_names:
                    known_unrestricted_generated.update(_expr_name_variants(gname))

    known_unrestricted_explicit.difference_update(named_direct.keys())
    known_unrestricted_generated.difference_update(generated_direct.keys())

    return (
        named_direct,
        generated_direct,
        known_unrestricted_explicit,
        known_unrestricted_generated,
        _dedup_origins(unaliased_restricted_expr_origins),
    )


def _is_known_unrestricted_col(
    col_lower: str,
    col_variants: tuple[str, ...],
    summary: _ScopeSummary,
    *,
    col_raw: str | None = None,
) -> bool:
    """Return True if ``col_lower``/``col_raw`` matches a known unrestricted explicit or generated slot."""
    col_ascii = _ascii_lower(col_raw) if col_raw else col_lower
    unrestricted_explicit_ascii: set[str] = set()
    restricted_explicit_ascii: set[str] = set()
    slot_name_counts: dict[str, int] = {}
    for layout in _summary_layouts(summary):
        layout_counts: dict[str, int] = {}
        for s in layout:
            if s.is_wildcard:
                continue
            s_raw = s.display_name if s.display_name is not None else s.output_name
            if not s_raw:
                continue
            s_ascii = _ascii_lower(s_raw)
            layout_counts[s_ascii] = layout_counts.get(s_ascii, 0) + 1
            if s.direct_origins or s.wildcard_origins:
                restricted_explicit_ascii.add(s_ascii)
            else:
                unrestricted_explicit_ascii.add(s_ascii)
        for name, count in layout_counts.items():
            if count > slot_name_counts.get(name, 0):
                slot_name_counts[name] = count
    unrestricted_explicit_ascii.difference_update(restricted_explicit_ascii)

    if col_ascii in unrestricted_explicit_ascii:
        return True
    if col_raw is None and col_lower in summary.known_unrestricted_explicit:
        return True
    if any(v in summary.known_unrestricted_generated for v in col_variants):
        return True
    for u_name in unrestricted_explicit_ascii:
        if (summary.has_wildcard or slot_name_counts.get(u_name, 0) > 1) and (
            _matches_wildcard_restricted_name(col_ascii, {u_name})
        ):
            return True
    return False


def _strip_identifier_quotes(node: exp.Expression) -> exp.Expression:
    """Return a copy of ``node`` with ``quoted=False`` on all ``exp.Identifier`` nodes."""
    cloned = node.copy()
    for ident in cloned.find_all(exp.Identifier):
        ident.set("quoted", False)
    return cloned


_DUCKDB_CAST_TYPE_ALIASES: dict[str, str] = {
    "int": "INTEGER",
    "int4": "INTEGER",
    "int32": "INTEGER",
    "signed": "INTEGER",
    "int1": "TINYINT",
    "int2": "SMALLINT",
    "int16": "SMALLINT",
    "short": "SMALLINT",
    "int8": "BIGINT",
    "int64": "BIGINT",
    "long": "BIGINT",
    "int128": "HUGEINT",
    "uint8": "UTINYINT",
    "uint16": "USMALLINT",
    "uint32": "UINTEGER",
    "uint64": "UBIGINT",
    "uint128": "UHUGEINT",
    "bool": "BOOLEAN",
    "logical": "BOOLEAN",
    "text": "VARCHAR",
    "string": "VARCHAR",
    "char": "VARCHAR",
    "bpchar": "VARCHAR",
    "float4": "FLOAT",
    "real": "FLOAT",
    "float8": "DOUBLE",
    "bytea": "BLOB",
    "binary": "BLOB",
    "varbinary": "BLOB",
    "timestamptz": "TIMESTAMP WITH TIME ZONE",
    "numeric": "DECIMAL",
}

_DUCKDB_CAST_AS_TYPE_RE = re.compile(
    r"(\bAS\s+)([a-zA-Z_][a-zA-Z0-9_]*)(\s*(?:\(|[\)\s,]|$))",
    flags=re.IGNORECASE,
)
_DUCKDB_DECIMAL_SPACE_RE = re.compile(
    r"(\bDECIMAL\s*\(\s*\d+\s*),\s+(\d+\s*\))",
    flags=re.IGNORECASE,
)
_DUCKDB_FILTER_SPACE_RE = re.compile(r"\bFILTER\s*\(", flags=re.IGNORECASE)


_DUCKDB_INTERVAL_FUNCS: dict[str, tuple[str, str | None]] = {
    "year": ("to_years", "INTEGER"),
    "years": ("to_years", "INTEGER"),
    "month": ("to_months", "INTEGER"),
    "months": ("to_months", "INTEGER"),
    "day": ("to_days", "INTEGER"),
    "days": ("to_days", "INTEGER"),
    "hour": ("to_hours", "BIGINT"),
    "hours": ("to_hours", "BIGINT"),
    "minute": ("to_minutes", "BIGINT"),
    "minutes": ("to_minutes", "BIGINT"),
    "second": ("to_seconds", None),
    "seconds": ("to_seconds", None),
    "millisecond": ("to_milliseconds", None),
    "milliseconds": ("to_milliseconds", None),
    "microsecond": ("to_microseconds", "BIGINT"),
    "microseconds": ("to_microseconds", "BIGINT"),
}


_DUCKDB_NOT_COMPARISON_MAP: dict[type[exp.Binary], type[exp.Binary]] = {
    exp.EQ: exp.NEQ,
    exp.NEQ: exp.EQ,
    exp.GT: exp.LTE,
    exp.GTE: exp.LT,
    exp.LT: exp.GTE,
    exp.LTE: exp.GT,
}


def _node_source_span(node: exp.Expression) -> tuple[int | None, int | None]:
    """Return ``(min_start, max_end)`` source offsets across ``node`` and its descendants."""
    lo: int | None = None
    hi: int | None = None
    for sub in node.walk():
        m = sub.meta or {}
        s, e = m.get("start"), m.get("end")
        if isinstance(s, int):
            lo = s if lo is None else min(lo, s)
        if isinstance(e, int):
            hi = e if hi is None else max(hi, e)
    return lo, hi


_ARRAY_KW_RE = re.compile(r"\barray\s*\[", re.IGNORECASE)
_ARRAY_WORD_RE = re.compile(r"\barray\b", re.IGNORECASE)


def _is_array_keyword_syntax(
    arr_node: exp.Array,
    source_sql: str | None,
    dialect: str | None,
) -> bool | None:
    """Return True for ``ARRAY[...]``, False for ``[...]``/``list_value(...)``, or None when ambiguous."""
    if not source_sql:
        return False
    # Explicit `list_value(...)` calls parse to `exp.Array` with a function token span in `meta`.
    arr_meta = arr_node.meta or {}
    if isinstance(arr_meta.get("start"), int) and isinstance(arr_meta.get("end"), int):
        return False
    if not _ARRAY_WORD_RE.search(source_sql):
        return False
    if not arr_node.expressions:
        return None
    # Find the earliest descendant with a source token offset inside `arr_node.expressions`
    # and count how many nested `exp.Array` ancestors wrap it inside `arr_node` (so `ARRAY[[1]]`
    # skips the inner `[` of `[1]` and inspects the outer `[` of `ARRAY[[1]]`).
    elem_start: int | None = None
    elem_node: exp.Expression | None = None
    for elem in arr_node.expressions:
        for sub in elem.walk():
            s = (sub.meta or {}).get("start")
            if isinstance(s, int) and (elem_start is None or s < elem_start):
                elem_start = s
                elem_node = sub
    if elem_start is None or elem_node is None or elem_start <= 0 or elem_start > len(source_sql):
        return None
    skip_enclosing_brackets = 0
    prev_child: exp.Expression = elem_node
    cur_parent = elem_node.parent
    while cur_parent is not None and cur_parent is not arr_node:
        if isinstance(cur_parent, exp.Array) or (
            isinstance(cur_parent, exp.Bracket) and prev_child is not cur_parent.this
        ):
            skip_enclosing_brackets += 1
        prev_child = cur_parent
        cur_parent = cur_parent.parent
    try:
        from sqlglot.dialects.dialect import Dialect
        from sqlglot.tokens import TokenType

        tokens = Dialect.get_or_raise(dialect).tokenize(source_sql[:elem_start])
        # Walk back to `arr_node`'s own opening `[`, skipping matched `[]` / `()` and
        # `skip_enclosing_brackets` inner array opening brackets or `list_value(` calls.
        bracket_depth = 0
        paren_depth = 0
        idx = len(tokens) - 1
        while idx >= 0:
            tt = tokens[idx].token_type
            if tt == TokenType.R_BRACKET:
                bracket_depth += 1
            elif tt == TokenType.L_BRACKET:
                if bracket_depth > 0:
                    bracket_depth -= 1
                elif paren_depth == 0:
                    if skip_enclosing_brackets > 0:
                        skip_enclosing_brackets -= 1
                    else:
                        return idx > 0 and tokens[idx - 1].token_type == TokenType.ARRAY
            elif tt == TokenType.R_PAREN:
                paren_depth += 1
            elif tt == TokenType.L_PAREN:
                if paren_depth > 0:
                    paren_depth -= 1
                elif idx > 0 and _ascii_lower(tokens[idx - 1].text) == "list_value":
                    if skip_enclosing_brackets > 0:
                        skip_enclosing_brackets -= 1
                    else:
                        return False
            idx -= 1
        return False
    except Exception:
        return False


def _has_infix_not_like(
    not_node: exp.Not,
    source_sql: str | None,
    dialect: str | None,
    *,
    proj_tokens: list[Any] | None = None,
) -> bool | None:
    """Return True for infix ``x NOT LIKE/ILIKE ... ESCAPE ...``, False for prefix ``NOT ...``, or None if ambiguous."""
    if not isinstance(not_node.this, exp.Escape):
        return False
    like_node = not_node.this.this
    if not isinstance(like_node, (exp.Like, exp.ILike)):
        return False
    if not source_sql:
        return True
    _, subj_end = (
        _node_source_span(like_node.this)
        if like_node.this is not None
        else (None, None)
    )
    pat_start, _ = (
        _node_source_span(like_node.expression)
        if like_node.expression is not None
        else (None, None)
    )
    esc_start, _ = (
        _node_source_span(not_node.this.expression)
        if not_node.this.expression is not None
        else (None, None)
    )
    start_slice = (subj_end + 1) if (subj_end is not None and 0 <= subj_end < len(source_sql)) else 0
    bound: int | None = None
    if pat_start is not None and pat_start > start_slice:
        bound = pat_start
    elif esc_start is not None and esc_start > start_slice:
        bound = esc_start

    try:
        from sqlglot.dialects.dialect import Dialect
        from sqlglot.tokens import TokenType

        target_tt = TokenType.ILIKE if isinstance(like_node, exp.ILike) else TokenType.LIKE
        if bound is not None and bound <= len(source_sql):
            between = source_sql[start_slice:bound]
            if "not" not in between.lower():
                return False
            tokens = Dialect.get_or_raise(dialect).tokenize(between)
            like_idx: int | None = None
            for idx, tok in enumerate(tokens):
                if tok.token_type == target_tt:
                    like_idx = idx
            if like_idx is None:
                return None
            return like_idx > 0 and tokens[like_idx - 1].token_type == TokenType.NOT
        if proj_tokens is not None:
            # When using full-projection tokens (e.g. all operands are NULL), only classify
            # unambiguously if there is exactly ONE matching LIKE/ILIKE operator in the projection.
            matching = [idx for idx, tok in enumerate(proj_tokens) if tok.token_type == target_tt]
            if len(matching) != 1:
                return None
            like_idx = matching[0]
            return like_idx > 0 and proj_tokens[like_idx - 1].token_type == TokenType.NOT
        return None
    except Exception:
        return None


def _next_token_is_lparen(suffix: str, dialect: str | None) -> bool:
    """Return True when the first SQL token in ``suffix`` (skipping whitespace/comments) is ``(``."""
    stripped = suffix.lstrip()
    if stripped.startswith("("):
        return True
    if "(" not in stripped:
        return False
    try:
        from sqlglot.dialects.dialect import Dialect
        from sqlglot.tokens import TokenType

        tokens = Dialect.get_or_raise(dialect).tokenize(stripped)
        return bool(tokens) and tokens[0].token_type == TokenType.L_PAREN
    except Exception:
        return False


def _projection_source_tokens(
    select_expr: exp.Select,
    proj_idx: int,
    source_sql: str | None,
    dialect: str | None,
) -> list[Any] | None:
    """Return the exact SQLGlot tokens for ``select_expr.expressions[proj_idx]``.

    Locates the enclosing ``SELECT`` keyword via any anchored sibling projection or ``FROM``
    clause, then splits the projection list forward at top-level commas (``paren_depth == 0``
    and ``bracket_depth == 0``) so nested commas inside arrays or calls never confuse boundaries.
    """
    if not source_sql:
        return None
    exprs = select_expr.expressions
    if proj_idx < 0 or proj_idx >= len(exprs):
        return None

    def _select_anchor(sel_node: exp.Select) -> int | None:
        for sib in sel_node.expressions:
            if sib.find(exp.Select) is not None:
                continue
            s_off, _ = _node_source_span(sib)
            if s_off is not None:
                return s_off
        from_n = sel_node.args.get("from_")
        if from_n is not None and from_n.find(exp.Select) is None:
            s_off, _ = _node_source_span(from_n)
            if s_off is not None:
                return s_off
        return None

    anchor_offset = _select_anchor(select_expr)

    try:
        from sqlglot.dialects.dialect import Dialect
        from sqlglot.tokens import TokenType

        d_inst = Dialect.get_or_raise(dialect)

        def _enclosing_select_end(a_off: int) -> int | None:
            if a_off <= 0 or a_off > len(source_sql):
                return None
            prefix_toks = d_inst.tokenize(source_sql[:a_off])
            p_depth = 0
            b_depth = 0
            c_depth = 0
            for idx in range(len(prefix_toks) - 1, -1, -1):
                tt = prefix_toks[idx].token_type
                if tt == TokenType.R_PAREN:
                    p_depth += 1
                elif tt == TokenType.L_PAREN:
                    if p_depth > 0:
                        p_depth -= 1
                elif tt == TokenType.R_BRACKET:
                    b_depth += 1
                elif tt == TokenType.L_BRACKET:
                    if b_depth > 0:
                        b_depth -= 1
                elif tt == TokenType.R_BRACE:
                    c_depth += 1
                elif tt == TokenType.L_BRACE:
                    if c_depth > 0:
                        c_depth -= 1
                elif tt == TokenType.SELECT and p_depth == 0 and b_depth == 0 and c_depth == 0:
                    return prefix_toks[idx].end + 1
            return None

        sel_start_char: int | None = None
        if anchor_offset is not None and 0 < anchor_offset <= len(source_sql):
            sel_start_char = _enclosing_select_end(anchor_offset)
        else:
            # FROM-less, offset-less SELECT (e.g. `SELECT +CAST(NULL AS INT)`): match
            # 1-to-1 source-order AST Select ordinal to the corresponding SELECT token,
            # verifying consistency against every anchored SELECT (rejects FROM-first syntax).
            root_expr: exp.Expression = select_expr
            while root_expr.parent is not None:
                root_expr = root_expr.parent
            all_selects: list[exp.Select] = []

            def _collect_selects_source_order(cur_n: exp.Expression) -> None:
                with_n = (
                    cur_n.args.get("with_") if isinstance(cur_n, (exp.Select, exp.Union)) else None
                )
                if isinstance(with_n, exp.Expression):
                    _collect_selects_source_order(with_n)
                if isinstance(cur_n, exp.Select):
                    all_selects.append(cur_n)
                for k_n, v_n in cur_n.args.items():
                    if k_n == "with_":
                        continue
                    if isinstance(v_n, exp.Expression):
                        _collect_selects_source_order(v_n)
                    elif isinstance(v_n, list):
                        for item_n in v_n:
                            if isinstance(item_n, exp.Expression):
                                _collect_selects_source_order(item_n)

            _collect_selects_source_order(root_expr)
            all_src_toks = d_inst.tokenize(source_sql)
            select_toks = [t for t in all_src_toks if t.token_type == TokenType.SELECT]
            if (
                len(all_selects) == len(select_toks)
                and all_src_toks
                and all_src_toks[0].token_type != TokenType.FROM
            ):
                ordinals_consistent = True
                target_ord: int | None = None
                for s_ord, s_node in enumerate(all_selects):
                    if s_node is select_expr:
                        target_ord = s_ord
                    s_anc = _select_anchor(s_node)
                    if s_anc is not None and _enclosing_select_end(s_anc) != select_toks[s_ord].end + 1:
                        ordinals_consistent = False
                        break
                if ordinals_consistent and target_ord is not None:
                    sel_start_char = select_toks[target_ord].end + 1
        if sel_start_char is None or sel_start_char >= len(source_sql):
            return None

        # Tokenize forward from immediately after SELECT and split top-level projections.
        after_toks = d_inst.tokenize(source_sql[sel_start_char:])
        i = 0
        n = len(after_toks)
        # Skip optional DISTINCT [ON (...)] / ALL modifiers immediately after SELECT.
        while i < n and after_toks[i].token_type in (TokenType.DISTINCT, TokenType.ALL):
            i += 1
        if i < n and after_toks[i].token_type == TokenType.ON:
            i += 1
            if i < n and after_toks[i].token_type == TokenType.L_PAREN:
                on_dep = 0
                while i < n:
                    if after_toks[i].token_type == TokenType.L_PAREN:
                        on_dep += 1
                    elif after_toks[i].token_type == TokenType.R_PAREN:
                        on_dep -= 1
                        if on_dep == 0:
                            i += 1
                            break
                    i += 1
        stop_after = {
            TokenType.FROM,
            TokenType.WHERE,
            TokenType.GROUP_BY,
            TokenType.HAVING,
            TokenType.QUALIFY,
            TokenType.WINDOW,
            TokenType.UNION,
            TokenType.INTERSECT,
            TokenType.EXCEPT,
            TokenType.ORDER_BY,
            TokenType.LIMIT,
            TokenType.OFFSET,
            TokenType.SEMICOLON,
        }
        cur_idx = 0
        cur_tokens: list[Any] = []
        p_depth = 0
        b_depth = 0
        c_depth = 0
        while i < n:
            tok = after_toks[i]
            tt = tok.token_type
            if tt == TokenType.L_PAREN:
                p_depth += 1
            elif tt == TokenType.R_PAREN:
                if p_depth == 0:
                    break
                p_depth -= 1
            elif tt == TokenType.L_BRACKET:
                b_depth += 1
            elif tt == TokenType.R_BRACKET:
                if b_depth == 0:
                    break
                b_depth -= 1
            elif tt == TokenType.L_BRACE:
                c_depth += 1
            elif tt == TokenType.R_BRACE:
                if c_depth == 0:
                    break
                c_depth -= 1
            elif p_depth == 0 and b_depth == 0 and c_depth == 0:
                if tt == TokenType.COMMA:
                    if cur_idx == proj_idx:
                        for t_out in cur_tokens:
                            t_out.start += sel_start_char
                            t_out.end += sel_start_char
                        return cur_tokens or None
                    cur_idx += 1
                    cur_tokens = []
                    i += 1
                    continue
                if tt in stop_after:
                    break
            if cur_idx == proj_idx:
                cur_tokens.append(tok)
            i += 1
        if cur_idx == proj_idx and cur_tokens:
            for t_out in cur_tokens:
                t_out.start += sel_start_char
                t_out.end += sel_start_char
            return cur_tokens
        return None
    except Exception:
        return None


def _has_infix_is_not_bool(
    not_node: exp.Not,
    source_sql: str | None,
    dialect: str | None,
    *,
    proj_tokens: list[Any] | None = None,
) -> bool | None:
    """Return True for ``x IS NOT TRUE/FALSE``, False for ``NOT x IS TRUE/FALSE``, or None if ambiguous."""
    if not isinstance(not_node.this, exp.Is) or not isinstance(
        not_node.this.expression, exp.Boolean
    ):
        return False
    if not source_sql:
        return None
    lhs = not_node.this.this
    if lhs is None:
        return None
    _, lhs_end = _node_source_span(lhs)
    try:
        from sqlglot.dialects.dialect import Dialect
        from sqlglot.tokens import TokenType

        d_inst = Dialect.get_or_raise(dialect)
        if lhs_end is not None and 0 <= lhs_end < len(source_sql):
            skip_is_bool = 0
            for sub in lhs.find_all(exp.Is):
                if isinstance(sub.expression, exp.Boolean):
                    _, sub_end = _node_source_span(sub.this) if sub.this is not None else (None, None)
                    if sub_end is None:
                        return None
                    if sub_end == lhs_end:
                        skip_is_bool += 1
            after_toks = d_inst.tokenize(source_sql[lhs_end + 1 :])
            stop_toks = {
                TokenType.COMMA,
                TokenType.SEMICOLON,
                TokenType.FROM,
                TokenType.WHERE,
                TokenType.UNION,
                TokenType.INTERSECT,
                TokenType.EXCEPT,
                TokenType.ORDER_BY,
                TokenType.LIMIT,
            }
            bool_toks = {TokenType.TRUE, TokenType.FALSE}
            n_after = len(after_toks)
            ti = 0
            while ti < n_after:
                tt = after_toks[ti].token_type
                if tt in stop_toks:
                    break
                if tt == TokenType.IS:
                    if (
                        ti + 2 < n_after
                        and after_toks[ti + 1].token_type == TokenType.NOT
                        and after_toks[ti + 2].token_type in bool_toks
                    ):
                        if skip_is_bool > 0:
                            skip_is_bool -= 1
                            ti += 3
                            continue
                        return True
                    if ti + 1 < n_after and after_toks[ti + 1].token_type in bool_toks:
                        if skip_is_bool > 0:
                            skip_is_bool -= 1
                            ti += 2
                            continue
                        return False
                ti += 1
            return None
        if proj_tokens:
            is_indices = [i for i, t in enumerate(proj_tokens) if t.token_type == TokenType.IS]
            if len(is_indices) == 1:
                idx = is_indices[0]
                return idx + 1 < len(proj_tokens) and proj_tokens[idx + 1].token_type == TokenType.NOT
        return None
    except Exception:
        return None


def _canonicalize_duckdb_ast(
    node: exp.Expression,
    *,
    interval_string_literal: bool = False,
    source_sql: str | None = None,
    dialect: str | None = None,
    proj_tokens: list[Any] | None = None,
    ambiguous_out: list[bool] | None = None,
    not_escape_infix_mask: int = 0,
    not_escape_ambiguous_seen: list[bool] | None = None,
) -> exp.Expression:
    """Return an AST copy rewritten bottom-up for DuckDB canonical unaliased expression naming.

    - Rewrites ``COUNT(*)`` / ``COUNT()`` to ``count_star()`` outside window functions and
      to ``COUNT()`` inside ``OVER (...)`` windows, without ever touching string literals.
    - Unwraps redundant parentheses around columns/literals/calls/casts (e.g. ``(id)::int``).
    - Rewrites ``DECIMAL(p)`` to ``DECIMAL(p, 0)``, ``TRIM(...)`` to ``main."trim"(...)``,
      ``EXTRACT(...)`` to ``main.date_part(...)``, ``INTERVAL ...`` to ``to_<units>(...)``,
      ``[...]`` (excluding ``ARRAY[...]``) to ``main.list_value(...)``, ``SIMILAR TO`` to
      ``regexp_full_match(...)``, ``LIKE/ILIKE ESCAPE`` to ``main.*_escape(...)``,
      and negated comparisons ``NOT (a = b)`` to ``(a != b)``.
    - Parenthesizes nested binary expressions bottom-up (e.g. ``((id + 1) > 0)``).
    """
    cloned = node.copy()
    case_copied_nodes = 0
    not_escape_ambig_idx = 0

    def _rewrite(cur: exp.Expression, *, in_window_target: bool = False) -> exp.Expression:
        nonlocal case_copied_nodes, not_escape_ambig_idx
        # Record before child recursion whether `NOT` was infix `name NOT ILIKE ... ESCAPE ...`
        # (not parenthesized `NOT (name ...)` and not prefix `NOT name ILIKE ... ESCAPE ...`).
        not_escape_kind = _has_infix_not_like(
            cur, source_sql, dialect, proj_tokens=proj_tokens
        )
        if not_escape_kind is None:
            if ambiguous_out is not None:
                ambiguous_out.append(True)
            if not_escape_ambiguous_seen is not None:
                not_escape_ambiguous_seen.append(True)
            direct_not_escape = bool((not_escape_infix_mask >> not_escape_ambig_idx) & 1)
            not_escape_ambig_idx += 1
        else:
            direct_not_escape = not_escape_kind
        is_not_bool_kind = _has_infix_is_not_bool(
            cur, source_sql, dialect, proj_tokens=proj_tokens
        )
        if is_not_bool_kind is None:
            if ambiguous_out is not None:
                ambiguous_out.append(True)
            if not_escape_ambiguous_seen is not None:
                not_escape_ambiguous_seen.append(True)
            direct_is_not_bool = bool((not_escape_infix_mask >> not_escape_ambig_idx) & 1)
            not_escape_ambig_idx += 1
        else:
            direct_is_not_bool = is_not_bool_kind
        is_bool_rhs: bool | None = (
            bool(cur.expression.this)
            if isinstance(cur, exp.Is) and isinstance(cur.expression, exp.Boolean)
            else None
        )
        for arg_key, arg_val in list(cur.args.items()):
            if is_bool_rhs is not None and arg_key == "expression":
                continue
            child_in_window = (isinstance(cur, exp.Window) and arg_key == "this") or (
                in_window_target and isinstance(cur, exp.Filter) and arg_key == "this"
            )
            if isinstance(arg_val, exp.Expression):
                new_child = _rewrite(arg_val, in_window_target=child_in_window)
                if new_child is not arg_val:
                    cur.set(arg_key, new_child)
            elif isinstance(arg_val, list):
                new_list = []
                changed = False
                for item in arg_val:
                    if isinstance(item, exp.Expression):
                        new_item = _rewrite(item, in_window_target=False)
                        if new_item is not item:
                            changed = True
                        new_list.append(new_item)
                    else:
                        new_list.append(item)
                if changed:
                    cur.set(arg_key, new_list)

        if isinstance(cur, exp.Neg) and cur.this is not None:
            inner_neg = cur.this
            while (
                isinstance(inner_neg, exp.Paren)
                and not (inner_neg.meta or {}).get("duckdb_unary_plus")
                and inner_neg.this is not None
            ):
                inner_neg = inner_neg.this
            if (
                isinstance(inner_neg, exp.Literal)
                and not inner_neg.is_string
                and isinstance(inner_neg.this, str)
                and "e" not in inner_neg.this.lower()
                and not (inner_neg.meta or {}).get("duckdb_float_zero")
            ):
                try:
                    if Decimal(inner_neg.this) == 0:
                        return inner_neg
                except Exception:
                    pass
            if (
                isinstance(inner_neg, exp.Neg)
                and isinstance(inner_neg.this, exp.Literal)
                and not inner_neg.this.is_string
            ):
                unneg = (inner_neg.this.meta or {}).get("duckdb_unnegated_int")
                return exp.Literal.number(unneg) if isinstance(unneg, str) else inner_neg.this
            if (
                isinstance(inner_neg, exp.Literal)
                and not inner_neg.is_string
                and isinstance(inner_neg.this, str)
                and inner_neg.this.isdigit()
            ):
                stripped_neg = inner_neg.this.lstrip("0") or "0"
                if len(stripped_neg) > 309:
                    out_nlit = exp.Literal.number("1e1000")
                    out_nlit.meta["duckdb_unnegated_int"] = stripped_neg
                    return exp.Neg(this=out_nlit)
                if len(stripped_neg) > 39 or (
                    len(stripped_neg) == 39 and int(stripped_neg) > _DUCKDB_MAX_NEG_HUGEINT
                ):
                    try:
                        fval_n = float(stripped_neg)
                        out_nlit = exp.Literal.number(
                            "1e1000" if math.isinf(fval_n) else str(fval_n)
                        )
                        out_nlit.meta["duckdb_unnegated_int"] = stripped_neg
                        return exp.Neg(this=out_nlit)
                    except Exception:
                        pass
            if (
                isinstance(inner_neg, exp.Paren)
                and (inner_neg.meta or {}).get("duckdb_unary_plus")
            ):
                return exp.Neg(this=exp.Paren(this=inner_neg))
        if isinstance(cur, exp.Paren):
            if (cur.meta or {}).get("duckdb_unary_plus"):
                return cur
            inner = cur.this
            while (
                isinstance(inner, exp.Paren)
                and not (inner.meta or {}).get("duckdb_unary_plus")
                and inner.this is not None
            ):
                inner = inner.this
            if inner is not None:
                if isinstance(inner, (exp.Binary, exp.Not)) and not isinstance(inner, exp.Dot):
                    return exp.Paren(this=inner)
                return inner
        if isinstance(cur, exp.Is) and is_bool_rhs is not None and cur.this is not None:
            return exp.Paren(
                this=exp.NullSafeEQ(
                    this=exp.Cast(this=cur.this, to=exp.DataType.build("BOOLEAN")),
                    expression=exp.Boolean(this=is_bool_rhs),
                )
            )
        if (
            isinstance(cur, exp.Literal)
            and not cur.is_string
            and isinstance(cur.this, str)
        ):
            norm_lit, is_fzero = _normalize_duckdb_numeric_literal(cur.this)
            if norm_lit != cur.this:
                out_lit = exp.Literal.number(norm_lit)
                if is_fzero or (cur.meta or {}).get("duckdb_float_zero"):
                    out_lit.meta["duckdb_float_zero"] = True
                return out_lit
        if isinstance(cur, exp.Boolean):
            return exp.Cast(
                this=exp.Literal.string("t" if cur.this else "f"),
                to=exp.DataType.build("BOOLEAN"),
            )
        if (
            isinstance(cur, exp.DataType)
            and cur.this == exp.DataType.Type.DECIMAL
            and len(cur.expressions) == 1
        ):
            cur.append("expressions", exp.DataTypeParam(this=exp.Literal.number(0)))
            return cur
        if isinstance(cur, exp.Trim) and cur.this is not None:
            trim_args = [cur.this]
            if cur.expression is not None:
                trim_args.append(cur.expression)
            pos = str(cur.args.get("position") or "").upper()
            if pos == "LEADING":
                trim_fn: exp.Expression = exp.Anonymous(this="ltrim", expressions=trim_args)
            elif pos == "TRAILING":
                trim_fn = exp.Anonymous(this="rtrim", expressions=trim_args)
            else:
                trim_fn = exp.Anonymous(
                    this=exp.Identifier(this="trim", quoted=True),
                    expressions=trim_args,
                )
            return exp.Dot(this=exp.Identifier(this="main"), expression=trim_fn)
        if isinstance(cur, exp.Escape) and cur.this is not None and cur.expression is not None:
            inner_like = cur.this
            while isinstance(inner_like, exp.Paren) and inner_like.this is not None:
                inner_like = inner_like.this
            if isinstance(inner_like, (exp.Like, exp.ILike)):
                esc_fn_name = "ilike_escape" if isinstance(inner_like, exp.ILike) else "like_escape"
                return exp.Dot(
                    this=exp.Identifier(this="main"),
                    expression=exp.Anonymous(
                        this=esc_fn_name,
                        expressions=[inner_like.this, inner_like.expression, cur.expression],
                    ),
                )
        if isinstance(cur, exp.SimilarTo) and cur.this is not None and cur.expression is not None:
            return exp.Anonymous(
                this="regexp_full_match",
                expressions=[cur.this, cur.expression],
            )
        if isinstance(cur, exp.Array):
            if (cur.meta or {}).get("duckdb_array_kw") is True:
                return cur
            if (cur.meta or {}).get("duckdb_array_kw") is False:
                return exp.Dot(
                    this=exp.Identifier(this="main"),
                    expression=exp.Anonymous(this="list_value", expressions=list(cur.expressions)),
                )
            if (cur.meta or {}).get("duckdb_array_kw") is None and _is_array_keyword_syntax(
                cur, source_sql, dialect
            ) is True:
                cur.meta["duckdb_array_kw"] = True
                return cur
            return exp.Dot(
                this=exp.Identifier(this="main"),
                expression=exp.Anonymous(this="list_value", expressions=list(cur.expressions)),
            )
        if isinstance(cur, exp.Bracket):
            return cur
        if isinstance(cur, exp.Not) and cur.this is not None:
            inner = cur.this
            while isinstance(inner, exp.Paren) and inner.this is not None:
                inner = inner.this
            if direct_is_not_bool and isinstance(inner, exp.NullSafeEQ):
                return exp.Paren(
                    this=exp.NullSafeNEQ(this=inner.this, expression=inner.expression)
                )
            if (
                direct_not_escape
                and isinstance(inner, exp.Dot)
                and isinstance(inner.expression, exp.Anonymous)
                and inner.expression.name in ("like_escape", "ilike_escape")
            ):
                neg_fn = f"not_{inner.expression.name}"
                return exp.Dot(
                    this=inner.this,
                    expression=exp.Anonymous(
                        this=neg_fn,
                        expressions=list(inner.expression.expressions),
                    ),
                )
            inv_cls = _DUCKDB_NOT_COMPARISON_MAP.get(type(inner))
            if inv_cls is not None:
                return exp.Paren(this=inv_cls(this=inner.this, expression=inner.expression))
            return exp.Paren(this=cur)
        if isinstance(cur, exp.Extract) and cur.this is not None and cur.expression is not None:
            return exp.Dot(
                this=exp.Identifier(this="main"),
                expression=exp.Anonymous(
                    this="date_part",
                    expressions=[
                        exp.Literal.string(_ascii_lower(cur.this.name)),
                        cur.expression,
                    ],
                ),
            )
        if isinstance(cur, exp.Interval) and cur.this is not None and cur.unit is not None:
            unit_key = _ascii_lower(cur.unit.name)
            interval_spec = _DUCKDB_INTERVAL_FUNCS.get(unit_key)
            if interval_spec is not None:
                func_name, cast_type = interval_spec
                if isinstance(cur.this, exp.Literal) and isinstance(cur.this.this, str):
                    stripped_n = cur.this.this.strip()
                    if interval_string_literal:
                        val_expr: exp.Expression = exp.Literal.string(stripped_n)
                    elif stripped_n.lstrip("+-").replace(".", "", 1).isdigit():
                        val_expr = exp.Literal.number(stripped_n)
                    else:
                        val_expr = cur.this.copy()
                else:
                    val_expr = cur.this
                dbl = exp.Cast(this=val_expr, to=exp.DataType.build("DOUBLE"))
                if cast_type is not None:
                    inner = exp.Cast(
                        this=exp.Anonymous(this="trunc", expressions=[dbl]),
                        to=exp.DataType.build(cast_type),
                    )
                else:
                    inner = dbl
                return exp.Anonymous(this=func_name, expressions=[inner])
        if isinstance(cur, exp.Case) and cur.this is not None:
            # DuckDB expands simple `CASE x WHEN v1 THEN r1 ...` into searched
            # `CASE WHEN ((x = v1)) THEN (r1) ...`. Bound total copied AST nodes to avoid
            # exponential blowup on deeply nested simple CASE expressions.
            branches = [b for b in (cur.args.get("ifs") or []) if isinstance(b, exp.If) and b.this is not None]
            subject = cur.this
            extra_copies = max(0, len(branches) - 1)
            if extra_copies > 0:
                subj_size = sum(1 for _ in subject.walk())
                added = subj_size * extra_copies
                if case_copied_nodes + added > _MAX_DUCKDB_CANON_CASE_COPY_NODES:
                    return cur
                case_copied_nodes += added
            new_ifs: list[exp.If] = []
            for branch in branches:
                new_ifs.append(
                    exp.If(
                        this=exp.Paren(
                            this=exp.EQ(this=subject.copy(), expression=branch.this)
                        ),
                        true=branch.args.get("true"),
                    )
                )
            return exp.Case(ifs=new_ifs, default=cur.args.get("default"))
        if isinstance(cur, exp.Count) and (cur.this is None or isinstance(cur.this, exp.Star)):
            if in_window_target:
                return exp.Count()
            return exp.Anonymous(this="count_star", expressions=[])
        if isinstance(cur, exp.Binary) and not (
            isinstance(cur, exp.Dot) and isinstance(cur.expression, exp.Func)
        ):
            return exp.Paren(this=cur)
        return cur

    return _rewrite(cloned)


def _canonicalize_duckdb_expr_name(form: str) -> str:
    """Normalize unquoted SQL segments to DuckDB's canonical CAST/DECIMAL/FILTER/operator formatting."""

    def _replace_cast_type(match: re.Match[str]) -> str:
        prefix, type_name, suffix = match.group(1), match.group(2), match.group(3)
        canonical = _DUCKDB_CAST_TYPE_ALIASES.get(type_name.lower())
        if canonical is None:
            return match.group(0)
        return f"{prefix}{canonical}{suffix}"

    rebuilt: list[str] = []
    for is_quoted, seg in _split_sql_quoted_segments(form):
        if is_quoted:
            rebuilt.append(seg)
            continue
        out = _DUCKDB_CAST_AS_TYPE_RE.sub(_replace_cast_type, seg)
        out = _DUCKDB_DECIMAL_SPACE_RE.sub(r"\1,\2", out)
        out = _DUCKDB_FILTER_SPACE_RE.sub("FILTER (", out)
        out = out.replace("<>", "!=")
        rebuilt.append(out)
    return "".join(rebuilt)


_SKIP_SOURCE_FUNC_RESTORE_TYPES = (
    exp.Anonymous,
    exp.Cast,
    exp.TryCast,
    exp.Trim,
    exp.Extract,
    exp.Case,
    exp.Interval,
    exp.Window,
    exp.Filter,
    exp.Count,
    exp.Coalesce,
    exp.Binary,
    exp.Unary,
)


_DUCKDB_VALID_NUM_LITERAL_RE = re.compile(
    r"^(?:\d+(?:_\d+)*(?:\.(?:\d+(?:_\d+)*)?)?|\.\d+(?:_\d+)*)(?:[eE][+-]?\d+(?:_\d+)*)?$",
    re.ASCII,
)
_DUCKDB_NUM_PREFIX_RE = re.compile(
    r"^(?:\d+(?:_\d+)*(?:\.(?:\d+(?:_\d+)*)?)?|\.\d+(?:_\d+)*)(?:[eE][+-]?\d+(?:_\d+)*)?",
    re.ASCII,
)
_DUCKDB_NON_ASCII_WHITESPACE = frozenset(
    {
        "\u00a0",
        "\u2000",
        "\u2001",
        "\u2002",
        "\u2003",
        "\u2004",
        "\u2005",
        "\u2006",
        "\u2007",
        "\u2008",
        "\u2009",
        "\u200a",
        "\u200b",
        "\u202f",
        "\u205f",
        "\u2060",
        "\u3000",
        "\ufeff",
    }
)
_SQLGLOT_WS_DUCKDB_IDENT = frozenset({"\u0085", "\u1680", "\u2028", "\u2029"})
_DUCKDB_NEEDS_META_REPARSE_RE = re.compile(r"[.+_]|[0-9](?:[A-Za-z_$]|[^\x00-\x7f])|[^\x00-\x7f]")
_DUCKDB_MAX_NEG_HUGEINT = 1 << 127
_DUCKDB_MAX_UHUGEINT = (1 << 128) - 1


def _is_duckdb_ident_start(ch: str) -> bool:
    """Return True if ``ch`` can start an unquoted DuckDB/PostgreSQL identifier."""
    if ch in _DUCKDB_NON_ASCII_WHITESPACE:
        return False
    return ch == "_" or ("a" <= ch <= "z") or ("A" <= ch <= "Z") or ord(ch) >= 128


def _is_duckdb_ident_cont(ch: str) -> bool:
    """Return True if ``ch`` can continue an unquoted DuckDB/PostgreSQL identifier."""
    if ch in _DUCKDB_NON_ASCII_WHITESPACE:
        return False
    return (
        ch == "_"
        or ch == "$"
        or ("a" <= ch <= "z")
        or ("A" <= ch <= "Z")
        or ("0" <= ch <= "9")
        or ord(ch) >= 128
    )


def _is_duckdb_ident(text: str) -> bool:
    """Return True if ``text`` is a valid unquoted DuckDB identifier (ASCII letters/_, $, or non-ASCII non-ws)."""
    if not text:
        return False
    return _is_duckdb_ident_start(text[0]) and all(_is_duckdb_ident_cont(c) for c in text[1:])


def _normalize_duckdb_num_tokens(
    tokens: list[Any], sql: str, dialect_obj: Any
) -> list[Any]:
    """Normalize DuckDB Unicode whitespace and split numeric + identifier/keyword token runs.

    - Splits non-string/non-quoted tokens on DuckDB's non-ASCII whitespace characters
      (e.g. U+200B, U+2060, U+FEFF) and re-tokenizes each fragment with DuckDB's tokenizer.
    - Reconstructs identifiers containing characters that SQLGlot skips as whitespace but
      DuckDB retains in identifiers (U+0085, U+1680, U+2028, U+2029), including keyword-prefixed
      and standalone identifier runs.
    - Splits adjacent DuckDB numeric + identifier/keyword token runs (e.g. ``.1_e0`` -> ``.1``,
      ``_e0``; ``1_é`` -> ``1``, ``_é``; ``1_$abc`` -> ``1``, ``_$abc``; ``1email`` -> ``1``,
      ``email``; ``1_２`` -> ``1``, ``_２``).
    """
    from sqlglot.tokens import Token, TokenType

    keywords = dialect_obj.tokenizer_class.KEYWORDS
    sql_len = len(sql)
    # Pass 1: Strip/split DuckDB non-ASCII whitespace out of unquoted non-string tokens
    # and re-tokenize each non-empty fragment with DuckDB's tokenizer while preserving spans.
    if any(ch in sql for ch in _DUCKDB_NON_ASCII_WHITESPACE):
        skip_ws_split_types = {
            TokenType.STRING,
            TokenType.IDENTIFIER,
            TokenType.RAW_STRING,
            TokenType.BIT_STRING,
            TokenType.HEX_STRING,
            TokenType.BYTE_STRING,
        }
        cleaned_tokens: list[Any] = []
        for tok in tokens:
            if (
                tok.token_type not in skip_ws_split_types
                and 0 <= tok.start <= tok.end < sql_len
                and any(c in _DUCKDB_NON_ASCII_WHITESPACE for c in sql[tok.start : tok.end + 1])
            ):
                raw_t = sql[tok.start : tok.end + 1]
                seg_start: int | None = None
                parts: list[tuple[int, int]] = []
                for off, ch in enumerate(raw_t):
                    if ch in _DUCKDB_NON_ASCII_WHITESPACE:
                        if seg_start is not None:
                            parts.append((seg_start, off - 1))
                            seg_start = None
                    elif seg_start is None:
                        seg_start = off
                if seg_start is not None:
                    parts.append((seg_start, len(raw_t) - 1))
                for p_idx, (ps, pe) in enumerate(parts):
                    sub = raw_t[ps : pe + 1]
                    abs_s = tok.start + ps
                    abs_e = tok.start + pe
                    is_last_part = p_idx == len(parts) - 1
                    try:
                        sub_toks = dialect_obj.tokenize(sub)
                    except Exception:
                        sub_toks = []
                    if sub_toks:
                        for st_idx, st in enumerate(sub_toks):
                            cleaned_tokens.append(
                                Token(
                                    st.token_type,
                                    st.text,
                                    line=tok.line,
                                    col=tok.col + ps + st.start,
                                    start=abs_s + st.start,
                                    end=abs_s + st.end,
                                    comments=(
                                        tok.comments
                                        if (is_last_part and st_idx == len(sub_toks) - 1)
                                        else None
                                    ),
                                )
                            )
                    else:
                        sub_tt = (
                            keywords.get(sub.upper(), TokenType.VAR)
                            if sub.isascii()
                            else TokenType.VAR
                        )
                        cleaned_tokens.append(
                            Token(
                                sub_tt,
                                sub,
                                line=tok.line,
                                col=tok.col + ps,
                                start=abs_s,
                                end=abs_e,
                                comments=tok.comments if is_last_part else None,
                            )
                        )
            else:
                cleaned_tokens.append(tok)
        tokens = cleaned_tokens

    has_sg_ws_ident = any(ch in sql for ch in _SQLGLOT_WS_DUCKDB_IDENT)

    def _emit_standalone_sg_ws_idents(gap_s: int, gap_e: int, line_no: int) -> None:
        """Emit standalone VAR tokens for SQLGlot-ws/DuckDB-ident runs strictly inside a gap."""
        if not has_sg_ws_ident or gap_s > gap_e or gap_s < 0 or gap_e >= sql_len:
            return
        gap_txt = sql[gap_s : gap_e + 1]
        if "--" in gap_txt or "/*" in gap_txt:
            return
        run_s: int | None = None
        for rel, ch in enumerate(gap_txt):
            if ch in _SQLGLOT_WS_DUCKDB_IDENT:
                if run_s is None:
                    run_s = gap_s + rel
            elif run_s is not None:
                run_e = gap_s + rel - 1
                out.append(
                    Token(
                        TokenType.VAR,
                        sql[run_s : run_e + 1],
                        line=line_no,
                        col=run_s,
                        start=run_s,
                        end=run_e,
                    )
                )
                run_s = None
        if run_s is not None:
            out.append(
                Token(
                    TokenType.VAR,
                    sql[run_s : gap_e + 1],
                    line=line_no,
                    col=run_s,
                    start=run_s,
                    end=gap_e,
                )
            )

    n = len(tokens)
    out: list[Any] = []
    i = 0
    prev_blocks_dot = {
        TokenType.VAR,
        TokenType.IDENTIFIER,
        TokenType.R_PAREN,
        TokenType.R_BRACKET,
        TokenType.NUMBER,
        TokenType.STRING,
    }
    non_ident_types = {
        TokenType.STRING,
        TokenType.IDENTIFIER,
        TokenType.RAW_STRING,
        TokenType.BIT_STRING,
        TokenType.HEX_STRING,
        TokenType.BYTE_STRING,
    }
    last_consumed_end = -1
    while i < n:
        tok = tokens[i]
        is_leading_dot = (
            tok.token_type == TokenType.DOT
            and i + 1 < n
            and tokens[i + 1].token_type == TokenType.NUMBER
            and tokens[i + 1].start == tok.end + 1
            and not (
                i > 0
                and tokens[i - 1].end + 1 == tok.start
                and tokens[i - 1].token_type in prev_blocks_dot
            )
        )
        if not (tok.token_type == TokenType.NUMBER or is_leading_dot):
            if (
                has_sg_ws_ident
                and tok.token_type not in non_ident_types
                and 0 <= tok.start <= tok.end < sql_len
                and _is_duckdb_ident(sql[tok.start : tok.end + 1])
            ):
                # Merge any identifier-shaped token (including keywords like `date` or `time`)
                # with adjacent or bridging SQLGlot-ws/DuckDB-ident chars (e.g. `date\u2028`, `\u2028date`).
                v_start = tok.start
                while (
                    v_start > last_consumed_end + 1
                    and sql[v_start - 1] in _SQLGLOT_WS_DUCKDB_IDENT
                ):
                    v_start -= 1
                _emit_standalone_sg_ws_idents(last_consumed_end + 1, v_start - 1, tok.line)
                last_consumed_end = max(last_consumed_end, v_start - 1)
                v_end_idx = i
                v_end = tok.end
                while v_end_idx + 1 < n:
                    nxt = tokens[v_end_idx + 1]
                    if nxt.token_type in non_ident_types:
                        break
                    if not (0 <= nxt.start <= nxt.end < sql_len):
                        break
                    gap = sql[v_end + 1 : nxt.start]
                    if gap and not all(c in _SQLGLOT_WS_DUCKDB_IDENT for c in gap):
                        break
                    nxt_raw = sql[nxt.start : nxt.end + 1]
                    if not all(_is_duckdb_ident_cont(c) for c in nxt_raw):
                        break
                    v_end_idx += 1
                    v_end = nxt.end
                while v_end + 1 < sql_len and sql[v_end + 1] in _SQLGLOT_WS_DUCKDB_IDENT:
                    v_end += 1
                if v_start != tok.start or v_end != tok.end:
                    merged_var = sql[v_start : v_end + 1]
                    out.append(
                        Token(
                            TokenType.VAR,
                            merged_var,
                            line=tok.line,
                            col=tok.col - (tok.start - v_start),
                            start=v_start,
                            end=v_end,
                            comments=tokens[v_end_idx].comments,
                        )
                    )
                    last_consumed_end = v_end
                    i = v_end_idx + 1
                    continue
            if has_sg_ws_ident and isinstance(tok.start, int):
                _emit_standalone_sg_ws_idents(last_consumed_end + 1, tok.start - 1, tok.line)
            out.append(tok)
            if isinstance(tok.end, int):
                last_consumed_end = max(last_consumed_end, tok.end)
            i += 1
            continue
        if has_sg_ws_ident and isinstance(tok.start, int):
            _emit_standalone_sg_ws_idents(last_consumed_end + 1, tok.start - 1, tok.line)
        start_idx = i
        end_idx = i + 1 if is_leading_dot else i
        while end_idx + 1 < n:
            nxt = tokens[end_idx + 1]
            gap_start = tokens[end_idx].end + 1
            if nxt.start != gap_start and not (
                has_sg_ws_ident
                and gap_start < nxt.start <= sql_len
                and all(c in _SQLGLOT_WS_DUCKDB_IDENT for c in sql[gap_start : nxt.start])
            ):
                break
            if nxt.token_type in non_ident_types:
                break
            if not (0 <= nxt.start <= nxt.end < sql_len):
                break
            nxt_raw = sql[nxt.start : nxt.end + 1]
            if not all(_is_duckdb_ident_cont(c) for c in nxt_raw):
                break
            end_idx += 1
        s_off = tokens[start_idx].start
        e_off = tokens[end_idx].end
        if has_sg_ws_ident and 0 <= e_off < sql_len:
            while e_off + 1 < sql_len and sql[e_off + 1] in _SQLGLOT_WS_DUCKDB_IDENT:
                e_off += 1
        if not (0 <= s_off <= e_off < sql_len):
            out.extend(tokens[start_idx : end_idx + 1])
            last_consumed_end = max(last_consumed_end, e_off)
            i = end_idx + 1
            continue
        chunk = sql[s_off : e_off + 1]
        m = _DUCKDB_NUM_PREFIX_RE.match(chunk)
        if m is None or m.end() == len(chunk):
            out.extend(tokens[start_idx : end_idx + 1])
            last_consumed_end = max(last_consumed_end, e_off)
            i = end_idx + 1
            continue
        num_part = chunk[: m.end()]
        rem = chunk[m.end() :]
        if not _is_duckdb_ident(rem):
            out.extend(tokens[start_idx : end_idx + 1])
            last_consumed_end = max(last_consumed_end, e_off)
            i = end_idx + 1
            continue
        num_end = s_off + len(num_part) - 1
        if num_part.startswith("."):
            out.append(
                Token(
                    TokenType.DOT,
                    ".",
                    line=tok.line,
                    col=tok.col,
                    start=s_off,
                    end=s_off,
                )
            )
            out.append(
                Token(
                    TokenType.NUMBER,
                    num_part[1:].replace("_", ""),
                    line=tok.line,
                    col=tok.col + 1,
                    start=s_off + 1,
                    end=num_end,
                )
            )
        else:
            out.append(
                Token(
                    TokenType.NUMBER,
                    num_part.replace("_", ""),
                    line=tok.line,
                    col=tok.col,
                    start=s_off,
                    end=num_end,
                )
            )
        rem_start = num_end + 1
        rem_tt = keywords.get(rem.upper(), TokenType.VAR) if rem.isascii() else TokenType.VAR
        out.append(
            Token(
                rem_tt,
                rem,
                line=tok.line,
                col=tok.col + len(num_part),
                start=rem_start,
                end=e_off,
                comments=tokens[end_idx].comments,
            )
        )
        last_consumed_end = max(last_consumed_end, e_off)
        i = end_idx + 1
    if has_sg_ws_ident and last_consumed_end + 1 < sql_len:
        _emit_standalone_sg_ws_idents(last_consumed_end + 1, sql_len - 1, tokens[-1].line if tokens else 1)
    return out


def _normalize_duckdb_numeric_literal(raw: str) -> tuple[str, bool]:
    """Normalize a DuckDB numeric literal to match DuckDB's column-name formatting.

    Returns ``(normalized_text, is_float_zero)`` where ``is_float_zero`` tracks
    floating-point zeros (e.g. ``0e0``, ``>38``-digit zero decimals) whose negation
    keeps ``-0.0`` in DuckDB.
    """
    cleaned = raw.replace("_", "")
    if not cleaned:
        return raw, False
    if "e" in cleaned or "E" in cleaned:
        try:
            fval = float(cleaned)
            if math.isinf(fval):
                return "1e1000", False
            if math.isfinite(fval):
                return str(fval), (fval == 0.0)
        except Exception:
            pass
        return cleaned, False
    if "." in cleaned:
        int_part, frac_part = cleaned.split(".", 1)
        if (not int_part or int_part.isdigit()) and (not frac_part or frac_part.isdigit()):
            if len(int_part) + len(frac_part) > 38:
                # DuckDB promotes >38-digit decimals (including trailing-dot `100...0.`) to DOUBLE.
                int_sig = int_part.lstrip("0")
                if len(int_sig) > 309:
                    return "1e1000", False
                try:
                    fval = float(cleaned)
                    if math.isinf(fval):
                        return "1e1000", False
                    return str(fval), (fval == 0.0)
                except Exception:
                    pass
            if not frac_part:
                return (int_part.lstrip("0") or "0"), False
            if not int_part:
                return f".{frac_part}", False
            return f"{int_part.lstrip('0') or '0'}.{frac_part}", False
        return cleaned, False
    if cleaned.isdigit():
        stripped = cleaned.lstrip("0") or "0"
        if len(stripped) > 309:
            return "1e1000", False
        if len(stripped) > 39 or (len(stripped) == 39 and int(stripped) > _DUCKDB_MAX_UHUGEINT):
            try:
                fval = float(stripped)
                if math.isinf(fval):
                    return "1e1000", False
                return str(fval), (fval == 0.0)
            except Exception:
                return stripped, False
        return stripped, False
    return cleaned, False


def _duckdb_unary_plus_prev_tokens() -> frozenset[Any]:
    from sqlglot.tokens import TokenType

    return frozenset(
        {
            TokenType.L_PAREN,
            TokenType.L_BRACKET,
            TokenType.L_BRACE,
            TokenType.COMMA,
            TokenType.COLON,
            TokenType.PLUS,
            TokenType.DASH,
            TokenType.STAR,
            TokenType.SLASH,
            TokenType.DIV,
            TokenType.MOD,
            TokenType.PERCENT,
            TokenType.CARET,
            TokenType.DSTAR,
            TokenType.DPIPE,
            TokenType.AMP,
            TokenType.PIPE,
            TokenType.TILDE,
            TokenType.XOR,
            TokenType.ESCAPE,
            TokenType.SIMILAR_TO,
            TokenType.GLOB,
            TokenType.EQ,
            TokenType.NEQ,
            TokenType.LT,
            TokenType.LTE,
            TokenType.GT,
            TokenType.GTE,
            TokenType.NULLSAFE_EQ,
            TokenType.COLON_EQ,
            TokenType.ARROW,
            TokenType.DARROW,
            TokenType.DAMP,
            TokenType.SELECT,
            TokenType.DISTINCT,
            TokenType.ALL,
            TokenType.FROM,
            TokenType.WHERE,
            TokenType.ON,
            TokenType.GROUP_BY,
            TokenType.HAVING,
            TokenType.QUALIFY,
            TokenType.ORDER_BY,
            TokenType.PARTITION_BY,
            TokenType.CLUSTER_BY,
            TokenType.DISTRIBUTE_BY,
            TokenType.SORT_BY,
            TokenType.WINDOW,
            TokenType.LIMIT,
            TokenType.OFFSET,
            TokenType.RETURNING,
            TokenType.DEFAULT,
            TokenType.AND,
            TokenType.OR,
            TokenType.NOT,
            TokenType.WHEN,
            TokenType.THEN,
            TokenType.ELSE,
            TokenType.CASE,
            TokenType.IS,
            TokenType.IN,
            TokenType.LIKE,
            TokenType.ILIKE,
            TokenType.BETWEEN,
        }
    )


def _count_leading_unary_plus(
    pre_toks: list[Any],
    idx_end: int,
    unary_plus_prev: frozenset[Any],
    *,
    allow_window_frame: bool = False,
) -> int:
    from sqlglot.tokens import TokenType

    run_len = 0
    k = idx_end
    while k >= 0 and pre_toks[k].token_type == TokenType.PLUS:
        run_len += 1
        k -= 1
    if run_len == 0:
        return 0
    if k < 0 or pre_toks[k].token_type in unary_plus_prev:
        return run_len
    if allow_window_frame and (
        pre_toks[k].token_type in (TokenType.ROWS, TokenType.RANGE)
        or pre_toks[k].text.upper() == "GROUPS"
    ):
        return run_len
    return run_len - 1


def _wrap_duckdb_synthetic_uplus(expr_node: exp.Expression, count: int) -> exp.Expression:
    out = expr_node
    for _ in range(count):
        wrapped = exp.Paren(this=out)
        wrapped.meta["duckdb_unary_plus"] = True
        wrapped.meta["duckdb_synthetic_uplus"] = True
        out = wrapped
    return out


def _restore_source_func_names(
    node: exp.Expression,
    source_sql: str | None,
    dialect: str | None = None,
    *,
    proj_tokens: list[Any] | None = None,
    use_parsed_uplus: bool = False,
) -> exp.Expression:
    """Return an AST copy with SQLGlot-canonicalized function spellings and infix ``**``/``^`` restored.

    Rewrites bottom-up so nested calls (e.g. ``ceiling(ceiling(id))`` vs ``ceiling(ceil(id))``),
    quoted function identifiers (e.g. ``"ceiling"(id)``, ``"len"(name)``), and infix power
    operators (``id ** 2`` vs ``id ^ 2`` vs ``power(id, 2)``) preserve their exact DuckDB spellings.
    """
    if not source_sql:
        return node
    sql_len = len(source_sql)
    named_windows: dict[str, exp.Window] = {}
    if dialect == "duckdb":
        enclosing_sel = node.find_ancestor(exp.Select)
        if enclosing_sel is not None:
            for win_def in enclosing_sel.args.get("windows") or ():
                if isinstance(win_def, exp.Window) and win_def.this is not None:
                    w_name = win_def.this.name.lower()
                    if w_name:
                        named_windows[w_name] = win_def

    def _is_add_rhs(expr_node: exp.Expression) -> bool:
        """True if ``expr_node`` sits at the left edge of the RHS of an enclosing ``exp.Add``."""
        child = expr_node
        parent = child.parent
        while parent is not None:
            if isinstance(parent, exp.Add) and parent.expression is child:
                return True
            if isinstance(
                parent,
                (
                    exp.Binary,
                    exp.Cast,
                    exp.TryCast,
                    exp.Bracket,
                    exp.Dot,
                    exp.Window,
                    exp.Filter,
                    exp.WithinGroup,
                ),
            ) and parent.this is child:
                child = parent
                parent = parent.parent
                continue
            if isinstance(parent, exp.Paren) and (parent.meta or {}).get("duckdb_synthetic_uplus"):
                child = parent
                parent = parent.parent
                continue
            break
        return False

    def _is_window_spec_bound(expr_node: exp.Expression) -> bool:
        """True if ``expr_node`` sits at the left edge of a ``ROWS``/``RANGE``/``GROUPS`` frame bound."""
        child = expr_node
        parent = child.parent
        while parent is not None:
            if isinstance(parent, exp.WindowSpec):
                return True
            if isinstance(
                parent,
                (
                    exp.Binary,
                    exp.Cast,
                    exp.TryCast,
                    exp.Bracket,
                    exp.Dot,
                    exp.Window,
                    exp.Filter,
                    exp.WithinGroup,
                ),
            ) and parent.this is child:
                child = parent
                parent = parent.parent
                continue
            if isinstance(parent, exp.Paren) and (parent.meta or {}).get("duckdb_synthetic_uplus"):
                child = parent
                parent = parent.parent
                continue
            break
        return False

    def _wrap_duckdb_uplus_at_offset(
        expr_node: exp.Expression, start_off: int | None
    ) -> exp.Expression:
        if (
            use_parsed_uplus
            or dialect != "duckdb"
            or not isinstance(start_off, int)
            or not (0 < start_off <= sql_len)
            or "+" not in source_sql[:start_off]
        ):
            return expr_node
        try:
            from sqlglot.dialects.dialect import Dialect
            from sqlglot.tokens import TokenType

            pre_toks = Dialect.get_or_raise(dialect).tokenize(source_sql[:start_off])
            if _is_add_rhs(expr_node):
                run_len = 0
                k = len(pre_toks) - 1
                while k >= 0 and pre_toks[k].token_type == TokenType.PLUS:
                    run_len += 1
                    k -= 1
                uplus_n = (
                    run_len
                    if (k >= 0 and pre_toks[k].token_type == TokenType.L_PAREN)
                    else max(0, run_len - 1)
                )
            else:
                uplus_n = _count_leading_unary_plus(
                    pre_toks,
                    len(pre_toks) - 1,
                    _duckdb_unary_plus_prev_tokens(),
                    allow_window_frame=_is_window_spec_bound(expr_node),
                )
            if uplus_n > 0:
                return _wrap_duckdb_synthetic_uplus(expr_node, uplus_n)
        except Exception:
            pass
        return expr_node

    def _hoist_duckdb_uplus_from_this(holder: exp.Expression) -> exp.Expression:
        """Hoist unary `+` wrappers from `holder.this` outside tighter postfix ops (`::`, `[]`, `.`)."""
        if use_parsed_uplus:
            return holder
        hoisted = 0
        inner_t = holder.this
        while isinstance(inner_t, exp.Paren) and (inner_t.meta or {}).get("duckdb_unary_plus"):
            if (inner_t.meta or {}).get("duckdb_synthetic_uplus"):
                hoisted += 1
                if inner_t.this is None:
                    break
                inner_t = inner_t.this
            else:
                hoisted += 1
                inner_t.meta.pop("duckdb_unary_plus", None)
                break
        if hoisted > 0:
            if inner_t is not holder.this:
                holder.set("this", inner_t)
            return _wrap_duckdb_synthetic_uplus(holder, hoisted)
        return holder

    def _find_rightmost_end(
        root_expr: exp.Expression,
    ) -> tuple[int | None, exp.Expression | None, bool]:
        r_end_out: int | None = None
        r_node_out: exp.Expression | None = None
        r_closed = False
        for sub in root_expr.walk():
            sub_m = sub.meta or {}
            for end_key, is_closed in (
                ("duckdb_cast_end", True),
                ("duckdb_bracket_close_end", True),
                ("duckdb_array_end", True),
                ("duckdb_case_end", True),
                ("duckdb_func_end", True),
                ("duckdb_window_end", True),
                ("end", False),
            ):
                e_off = sub_m.get(end_key)
                if isinstance(e_off, int) and (r_end_out is None or e_off > r_end_out):
                    r_end_out = e_off
                    r_node_out = sub
                    r_closed = is_closed
        return r_end_out, r_node_out, r_closed

    def _apply_parsed_uplus(expr_node: exp.Expression, uplus_n: int) -> exp.Expression:
        if uplus_n <= 0:
            return expr_node
        if isinstance(expr_node, exp.Paren) and not (expr_node.meta or {}).get("duckdb_unary_plus"):
            expr_node.meta["duckdb_unary_plus"] = True
            if uplus_n > 1:
                return _wrap_duckdb_synthetic_uplus(expr_node, uplus_n - 1)
            return expr_node
        return _wrap_duckdb_synthetic_uplus(expr_node, uplus_n)

    def _rewrite_bottom_up(cur: exp.Expression) -> exp.Expression:
        parsed_uplus = (
            (cur.meta or {}).pop("duckdb_parsed_uplus", 0)
            if (dialect == "duckdb" and use_parsed_uplus)
            else 0
        )
        out_node = _rewrite_node(cur)
        if parsed_uplus > 0:
            return _apply_parsed_uplus(out_node, parsed_uplus)
        return out_node

    def _rewrite_node(cur: exp.Expression) -> exp.Expression:
        for arg_key, arg_val in list(cur.args.items()):
            if isinstance(arg_val, exp.Expression):
                new_child = _rewrite_bottom_up(arg_val)
                if new_child is not arg_val:
                    cur.set(arg_key, new_child)
            elif isinstance(arg_val, list):
                new_list = []
                changed = False
                for item in arg_val:
                    if isinstance(item, exp.Expression):
                        new_item = _rewrite_bottom_up(item)
                        if new_item is not item:
                            changed = True
                        new_list.append(new_item)
                    else:
                        new_list.append(item)
                if changed:
                    cur.set(arg_key, new_list)

        if (
            dialect == "duckdb"
            and not use_parsed_uplus
            and isinstance(cur, exp.Paren)
            and not (cur.meta or {}).get("duckdb_unary_plus")
            and cur.this is not None
        ):
            p_start: int | None = None
            p_node: exp.Expression | None = None
            for sub in cur.walk():
                s_off = (sub.meta or {}).get("start")
                if isinstance(s_off, int) and (p_start is None or s_off < p_start):
                    p_start = s_off
                    p_node = sub
            if (
                p_start is not None
                and p_node is not None
                and 0 < p_start <= sql_len
                and "+" in source_sql[:p_start]
            ):
                skip_lp = 0
                cp = p_node.parent
                while cp is not None and cp is not cur:
                    if isinstance(cp, exp.Paren) and not (cp.meta or {}).get(
                        "duckdb_synthetic_uplus"
                    ) or isinstance(cp, (exp.Cast, exp.TryCast)) and (cp.meta or {}).get(
                        "duckdb_prefix_cast"
                    ):
                        skip_lp += 1
                    cp = cp.parent
                try:
                    from sqlglot.dialects.dialect import Dialect
                    from sqlglot.tokens import TokenType

                    unary_plus_prev = _duckdb_unary_plus_prev_tokens()
                    pre_toks = Dialect.get_or_raise(dialect).tokenize(source_sql[:p_start])
                    p_dep = 0
                    idx_p = len(pre_toks) - 1
                    while idx_p >= 0:
                        tt_p = pre_toks[idx_p].token_type
                        if tt_p == TokenType.R_PAREN:
                            p_dep += 1
                        elif tt_p == TokenType.L_PAREN:
                            if p_dep > 0:
                                p_dep -= 1
                            elif skip_lp > 0:
                                skip_lp -= 1
                            else:
                                uplus_n = _count_leading_unary_plus(
                                    pre_toks,
                                    idx_p - 1,
                                    unary_plus_prev,
                                    allow_window_frame=_is_window_spec_bound(cur),
                                )
                                if uplus_n > 0:
                                    cur.meta["duckdb_unary_plus"] = True
                                    if uplus_n > 1:
                                        return _wrap_duckdb_synthetic_uplus(cur, uplus_n - 1)
                                break
                        idx_p -= 1
                except Exception:
                    pass
            return cur
        if (
            dialect == "duckdb"
            and isinstance(cur, exp.Literal)
            and not cur.is_string
        ):
            if isinstance(cur.this, str):
                l_s = (cur.meta or {}).get("start")
                l_e = (cur.meta or {}).get("end")
                raw_src = (
                    source_sql[l_s : l_e + 1]
                    if isinstance(l_s, int) and isinstance(l_e, int) and 0 <= l_s <= l_e < sql_len
                    else None
                )
                is_leading_dot = bool((cur.meta or {}).get("duckdb_leading_dot")) or (
                    l_s is None and cur.this.startswith("0.")
                )
                if (
                    raw_src is not None
                    and "_" in raw_src
                    and _DUCKDB_VALID_NUM_LITERAL_RE.match(raw_src) is None
                ):
                    # DuckDB parses invalid underscore placement (e.g. `1_e0`, `1._0`, `1e_0`)
                    # as an implicit alias (`1 AS _e0`), whereas SQLGlot parses it as a number.
                    cur.meta["duckdb_literal_ambiguous"] = True
                else:
                    lit_input = (
                        cur.this[1:]
                        if is_leading_dot and cur.this.startswith("0.")
                        else cur.this
                    )
                    norm_lit, is_fzero = _normalize_duckdb_numeric_literal(lit_input)
                    if norm_lit != cur.this:
                        cur.set("this", norm_lit)
                    if is_fzero:
                        cur.meta["duckdb_float_zero"] = True
            if not (
                isinstance(cur.parent, exp.Paren)
                and (cur.parent.meta or {}).get("duckdb_unary_plus")
            ):
                return _wrap_duckdb_uplus_at_offset(cur, (cur.meta or {}).get("start"))
            return cur
        if (
            dialect == "duckdb"
            and isinstance(cur, exp.Column)
            and not (isinstance(cur.parent, exp.Dot) and cur.parent.expression is cur)
        ):
            col_start: int | None = None
            for sub in cur.walk():
                s_off = (sub.meta or {}).get("start")
                if isinstance(s_off, int) and (col_start is None or s_off < col_start):
                    col_start = s_off
            return _wrap_duckdb_uplus_at_offset(cur, col_start)
        if dialect == "duckdb" and isinstance(cur, exp.Dot) and cur.this is not None:
            if cur.expression is not None and isinstance(
                (cur.expression.meta or {}).get("duckdb_func_end"), int
            ):
                cur.meta["duckdb_func_end"] = cur.expression.meta["duckdb_func_end"]
            hoisted_dot = _hoist_duckdb_uplus_from_this(cur)
            if hoisted_dot is not cur:
                return hoisted_dot
            if not isinstance(cur.this, (exp.Paren, exp.Bracket, exp.Array)):
                dot_start: int | None = None
                for sub in cur.this.walk():
                    s_off = (sub.meta or {}).get("start")
                    if isinstance(s_off, int) and (dot_start is None or s_off < dot_start):
                        dot_start = s_off
                return _wrap_duckdb_uplus_at_offset(cur, dot_start)
            return cur
        if dialect == "duckdb" and isinstance(cur, exp.Ordered) and cur.this is not None:
            try:
                from sqlglot.dialects.dialect import Dialect
                from sqlglot.tokens import TokenType

                r_end_o, r_node_o, r_is_closed_o = _find_rightmost_end(cur.this)
                if r_end_o is not None and r_node_o is not None and 0 <= r_end_o < sql_len:
                    close_parens_o = 0
                    close_brackets_o = 0
                    if r_is_closed_o:
                        prev_no: exp.Expression = r_node_o
                        p_cur_o: exp.Expression | None = (
                            None if r_node_o is cur.this else r_node_o.parent
                        )
                    else:
                        prev_no = r_node_o
                        p_cur_o = r_node_o
                    while p_cur_o is not None:
                        if isinstance(p_cur_o, exp.Paren) and not (p_cur_o.meta or {}).get(
                            "duckdb_synthetic_uplus"
                        ) or isinstance(p_cur_o, (exp.Cast, exp.TryCast)) and (
                            p_cur_o.meta or {}
                        ).get("duckdb_prefix_cast"):
                            close_parens_o += 1
                        elif isinstance(p_cur_o, exp.Array) or (
                            isinstance(p_cur_o, exp.Bracket) and prev_no is not p_cur_o.this
                        ):
                            close_brackets_o += 1
                        elif isinstance(p_cur_o, exp.Func) and not isinstance(
                            p_cur_o, (exp.Cast, exp.TryCast, exp.Binary, exp.Unary)
                        ):
                            close_parens_o += 1
                        if p_cur_o is cur.this:
                            break
                        prev_no = p_cur_o
                        p_cur_o = p_cur_o.parent
                    after_o = Dialect.get_or_raise(dialect).tokenize(source_sql[r_end_o + 1 :])
                    p_do = 0
                    b_do = 0
                    explicit_nulls = ""
                    oi = 0
                    while oi < len(after_o):
                        tok_o = after_o[oi]
                        tt_o = tok_o.token_type
                        if tt_o == TokenType.L_PAREN:
                            p_do += 1
                        elif tt_o == TokenType.R_PAREN:
                            if p_do > 0:
                                p_do -= 1
                            elif close_parens_o > 0:
                                close_parens_o -= 1
                            else:
                                break
                        elif tt_o == TokenType.L_BRACKET:
                            b_do += 1
                        elif tt_o == TokenType.R_BRACKET:
                            if b_do > 0:
                                b_do -= 1
                            elif close_brackets_o > 0:
                                close_brackets_o -= 1
                            else:
                                break
                        elif (
                            p_do == 0
                            and b_do == 0
                            and close_parens_o == 0
                            and close_brackets_o == 0
                        ):
                            up_o = tok_o.text.upper()
                            if tt_o in (
                                TokenType.COMMA,
                                TokenType.SELECT,
                                TokenType.FROM,
                                TokenType.WHERE,
                                TokenType.UNION,
                                TokenType.INTERSECT,
                                TokenType.EXCEPT,
                                TokenType.LIMIT,
                                TokenType.OFFSET,
                                TokenType.SEMICOLON,
                            ) or up_o in ("ROWS", "RANGE", "GROUPS", "WINDOW", "EXCLUDE"):
                                break
                            if up_o == "NULLS" and oi + 1 < len(after_o):
                                nxt_o = after_o[oi + 1].text.upper()
                                if nxt_o in ("FIRST", "LAST"):
                                    explicit_nulls = f"NULLS {nxt_o}"
                                    break
                        oi += 1
                    cur.meta["duckdb_explicit_nulls"] = explicit_nulls
                else:
                    cur.meta["duckdb_ordered_ambiguous"] = True
            except Exception:
                pass
            return cur
        if (
            dialect == "duckdb"
            and isinstance(cur, (exp.Window, exp.Filter, exp.WithinGroup))
            and cur.this is not None
        ):
            try:
                from sqlglot.dialects.dialect import Dialect
                from sqlglot.tokens import TokenType

                d_inst_w = Dialect.get_or_raise(dialect)
                r_end_w, _, _ = _find_rightmost_end(cur.this)
                if r_end_w is not None and 0 <= r_end_w < sql_len:
                    after_w = d_inst_w.tokenize(source_sql[r_end_w + 1 :])
                    ti_w = 0
                    while ti_w < len(after_w) and after_w[ti_w].token_type in (
                        TokenType.R_PAREN,
                        TokenType.R_BRACKET,
                    ):
                        ti_w += 1
                    if ti_w < len(after_w):
                        kw_w = after_w[ti_w].text.upper()
                        if kw_w in ("OVER", "FILTER", "WITHIN"):
                            ti_w += 1
                            if kw_w == "WITHIN" and ti_w < len(after_w) and after_w[ti_w].text.upper() == "GROUP":
                                ti_w += 1
                            if ti_w < len(after_w) and after_w[ti_w].token_type == TokenType.L_PAREN:
                                w_dep = 0
                                while ti_w < len(after_w):
                                    if after_w[ti_w].token_type == TokenType.L_PAREN:
                                        w_dep += 1
                                    elif after_w[ti_w].token_type == TokenType.R_PAREN:
                                        w_dep -= 1
                                        if w_dep == 0:
                                            cur.meta["duckdb_window_end"] = (
                                                r_end_w + 1 + after_w[ti_w].end
                                            )
                                            break
                                    ti_w += 1
                            elif kw_w == "OVER" and ti_w < len(after_w):
                                cur.meta["duckdb_window_end"] = r_end_w + 1 + after_w[ti_w].end
            except Exception:
                pass
            if isinstance(cur, exp.Window) and cur.args.get("alias") is not None:
                alias_w = cur.args.get("alias")
                ref_name = (
                    alias_w.name.lower()
                    if isinstance(alias_w, exp.Expression)
                    else str(alias_w).lower()
                )
                seen_refs: set[str] = set()
                resolved_ok = False
                win_defs_used: list[exp.Window] = []
                copied_win_clauses: list[exp.Expression] = []
                while ref_name and ref_name not in seen_refs and len(seen_refs) < 8:
                    seen_refs.add(ref_name)
                    w_def = named_windows.get(ref_name)
                    if w_def is None:
                        break
                    resolved_ok = True
                    win_defs_used.append(w_def)
                    if not cur.args.get("partition_by") and w_def.args.get("partition_by"):
                        pb_copy = [
                            _rewrite_bottom_up(p.copy()) for p in w_def.args.get("partition_by")
                        ]
                        cur.set("partition_by", pb_copy)
                        copied_win_clauses.extend(pb_copy)
                    if cur.args.get("order") is None and w_def.args.get("order") is not None:
                        ord_copy = _rewrite_bottom_up(w_def.args["order"].copy())
                        cur.set("order", ord_copy)
                        copied_win_clauses.append(ord_copy)
                    if cur.args.get("spec") is None and w_def.args.get("spec") is not None:
                        spec_copy = _rewrite_bottom_up(w_def.args["spec"].copy())
                        cur.set("spec", spec_copy)
                        copied_win_clauses.append(spec_copy)
                    next_alias = w_def.args.get("alias")
                    if next_alias is None:
                        break
                    ref_name = (
                        next_alias.name.lower()
                        if isinstance(next_alias, exp.Expression)
                        else str(next_alias).lower()
                    )
                    resolved_ok = False
                if resolved_ok:
                    cur.set("alias", None)
                    cur.meta["duckdb_expanded_named_window"] = True
                    for clause_n in copied_win_clauses:
                        for p_w in clause_n.find_all(exp.Paren):
                            if (p_w.meta or {}).get("duckdb_unary_plus"):
                                p_w.meta["duckdb_from_named_window"] = True
                    # Verify unary `+` and numeric-underscore invariants inside expanded WINDOW clauses.
                    try:
                        from sqlglot.dialects.dialect import Dialect
                        from sqlglot.tokens import TokenType

                        d_inst_wn = Dialect.get_or_raise(dialect)
                        uplus_prev_wn = _duckdb_unary_plus_prev_tokens()
                        win_uplus_total = 0
                        win_invalid_u = False
                        for wd in win_defs_used:
                            wd_end = (wd.this.meta or {}).get("end") if wd.this is not None else None
                            if not isinstance(wd_end, int) or not (0 <= wd_end < sql_len):
                                continue
                            after_wd = d_inst_wn.tokenize(source_sql[wd_end + 1 :])
                            wi = 0
                            while wi < len(after_wd) and after_wd[wi].token_type != TokenType.L_PAREN:
                                wi += 1
                            if wi >= len(after_wd):
                                continue
                            w_dep_n = 0
                            wd_toks: list[Any] = []
                            while wi < len(after_wd):
                                tw = after_wd[wi]
                                if tw.token_type == TokenType.L_PAREN:
                                    w_dep_n += 1
                                    if w_dep_n > 1:
                                        wd_toks.append(tw)
                                elif tw.token_type == TokenType.R_PAREN:
                                    w_dep_n -= 1
                                    if w_dep_n == 0:
                                        break
                                    wd_toks.append(tw)
                                else:
                                    wd_toks.append(tw)
                                wi += 1
                            for k_w, tw in enumerate(wd_toks):
                                if tw.token_type == TokenType.PLUS and (
                                    k_w == 0
                                    or wd_toks[k_w - 1].token_type in uplus_prev_wn
                                    or wd_toks[k_w - 1].token_type in (TokenType.ROWS, TokenType.RANGE)
                                    or wd_toks[k_w - 1].text.upper() == "GROUPS"
                                ):
                                    win_uplus_total += 1
                                elif tw.token_type == TokenType.NUMBER:
                                    s_abs = wd_end + 1 + tw.start
                                    e_abs = wd_end + 1 + tw.end
                                    if 0 <= s_abs <= e_abs < sql_len:
                                        raw_wn = source_sql[s_abs : e_abs + 1]
                                        if (
                                            "_" in raw_wn
                                            and _DUCKDB_VALID_NUM_LITERAL_RE.match(raw_wn) is None
                                        ):
                                            win_invalid_u = True
                        restored_win_uplus = sum(
                            1
                            for clause_n in copied_win_clauses
                            for p_w in clause_n.find_all(exp.Paren)
                            if (p_w.meta or {}).get("duckdb_unary_plus")
                        )
                        if win_invalid_u or restored_win_uplus != win_uplus_total:
                            cur.meta["duckdb_window_ambiguous"] = True
                    except Exception:
                        pass
                else:
                    cur.meta["duckdb_window_ambiguous"] = True
            return _hoist_duckdb_uplus_from_this(cur)
        if (
            dialect == "duckdb"
            and not use_parsed_uplus
            and isinstance(cur, exp.Neg)
            and cur.this is not None
        ):
            n_start: int | None = None
            n_node: exp.Expression | None = None
            for sub in cur.this.walk():
                s_off = (sub.meta or {}).get("start")
                if isinstance(s_off, int) and (n_start is None or s_off < n_start):
                    n_start = s_off
                    n_node = sub
            if (
                n_start is not None
                and n_node is not None
                and 0 < n_start <= sql_len
                and "+" in source_sql[:n_start]
            ):
                skip_lp_n = 0
                skip_dash_n = 0
                cp_n = n_node.parent
                while cp_n is not None and cp_n is not cur:
                    if isinstance(cp_n, exp.Paren) and not (cp_n.meta or {}).get(
                        "duckdb_synthetic_uplus"
                    ) or isinstance(cp_n, (exp.Cast, exp.TryCast)) and (
                        cp_n.meta or {}
                    ).get("duckdb_prefix_cast"):
                        skip_lp_n += 1
                        skip_dash_n = 0
                    elif isinstance(cp_n, exp.Neg):
                        skip_dash_n += 1
                    cp_n = cp_n.parent
                try:
                    from sqlglot.dialects.dialect import Dialect
                    from sqlglot.tokens import TokenType

                    pre_n = Dialect.get_or_raise(dialect).tokenize(source_sql[:n_start])
                    p_dep_n = 0
                    idx_n = len(pre_n) - 1
                    while idx_n >= 0:
                        tt_n = pre_n[idx_n].token_type
                        if tt_n == TokenType.R_PAREN:
                            p_dep_n += 1
                        elif tt_n == TokenType.L_PAREN:
                            if p_dep_n > 0:
                                p_dep_n -= 1
                            elif skip_lp_n > 0:
                                skip_lp_n -= 1
                            else:
                                break
                        elif p_dep_n == 0 and tt_n in (
                            TokenType.SELECT,
                            TokenType.UNION,
                            TokenType.INTERSECT,
                            TokenType.EXCEPT,
                            TokenType.COMMA,
                            TokenType.SEMICOLON,
                        ):
                            break
                        elif tt_n == TokenType.DASH and p_dep_n == 0 and skip_lp_n == 0:
                            if skip_dash_n > 0:
                                skip_dash_n -= 1
                            else:
                                uplus_neg = _count_leading_unary_plus(
                                    pre_n,
                                    idx_n - 1,
                                    _duckdb_unary_plus_prev_tokens(),
                                    allow_window_frame=_is_window_spec_bound(cur),
                                )
                                if uplus_neg > 0:
                                    return _wrap_duckdb_synthetic_uplus(cur, uplus_neg)
                                break
                        idx_n -= 1
                except Exception:
                    pass
            return cur
        if dialect == "duckdb" and isinstance(cur, exp.Case):
            try:
                from sqlglot.dialects.dialect import Dialect
                from sqlglot.tokens import TokenType

                d_inst_case = Dialect.get_or_raise(dialect)
                r_end_cs, _, _ = _find_rightmost_end(cur)
                if r_end_cs is not None and 0 <= r_end_cs < sql_len:
                    after_cs = d_inst_case.tokenize(source_sql[r_end_cs + 1 :])
                    cs_dep = 0
                    for tok_cs in after_cs:
                        if tok_cs.token_type == TokenType.CASE:
                            cs_dep += 1
                        elif tok_cs.token_type == TokenType.END:
                            if cs_dep == 0:
                                cur.meta["duckdb_case_end"] = r_end_cs + 1 + tok_cs.end
                                break
                            cs_dep -= 1
                cs_start: int | None = None
                cs_node: exp.Expression | None = None
                for sub in cur.walk():
                    s_off = (sub.meta or {}).get("start")
                    if isinstance(s_off, int) and (cs_start is None or s_off < cs_start):
                        cs_start = s_off
                        cs_node = sub
                if (
                    not use_parsed_uplus
                    and cs_start is not None
                    and cs_node is not None
                    and 0 < cs_start <= sql_len
                    and "+" in source_sql[:cs_start]
                ):
                    skip_case = 0
                    cp_cs = cs_node.parent
                    while cp_cs is not None and cp_cs is not cur:
                        if isinstance(cp_cs, exp.Case):
                            skip_case += 1
                        cp_cs = cp_cs.parent
                    pre_cs = d_inst_case.tokenize(source_sql[:cs_start])
                    cs_back = 0
                    idx_cs = len(pre_cs) - 1
                    while idx_cs >= 0:
                        tt_cs = pre_cs[idx_cs].token_type
                        if tt_cs == TokenType.END:
                            cs_back += 1
                        elif tt_cs == TokenType.CASE:
                            if cs_back > 0:
                                cs_back -= 1
                            elif skip_case > 0:
                                skip_case -= 1
                            else:
                                uplus_cs = _count_leading_unary_plus(
                                    pre_cs,
                                    idx_cs - 1,
                                    _duckdb_unary_plus_prev_tokens(),
                                    allow_window_frame=_is_window_spec_bound(cur),
                                )
                                if uplus_cs > 0:
                                    return _wrap_duckdb_synthetic_uplus(cur, uplus_cs)
                                break
                        idx_cs -= 1
            except Exception:
                pass
            return cur
        if (
            dialect == "duckdb"
            and isinstance(cur, (exp.Cast, exp.TryCast))
            and cur.this is not None
        ):
            try:
                from sqlglot.dialects.dialect import Dialect
                from sqlglot.tokens import TokenType

                d_inst = Dialect.get_or_raise(dialect)
                start_after_c: int | None = None
                close_parens_c = 0
                close_brackets_c = 0
                probe_this = cur.this
                while isinstance(probe_this, exp.Paren) and probe_this.this is not None:
                    if not (probe_this.meta or {}).get("duckdb_synthetic_uplus"):
                        close_parens_c += 1
                    probe_this = probe_this.this
                prev_end_c = None
                probe_m = probe_this.meta or {}
                for end_k in (
                    "duckdb_cast_end",
                    "duckdb_bracket_close_end",
                    "duckdb_array_end",
                    "duckdb_case_end",
                    "duckdb_func_end",
                    "duckdb_window_end",
                ):
                    cand_end = probe_m.get(end_k)
                    if isinstance(cand_end, int):
                        prev_end_c = cand_end
                        break
                if isinstance(prev_end_c, int):
                    start_after_c = prev_end_c + 1
                else:
                    close_parens_c = 0
                    r_end_c, r_node_c, r_is_closed_c = _find_rightmost_end(cur.this)
                    if r_end_c is not None and r_node_c is not None and 0 <= r_end_c < sql_len:
                        start_after_c = r_end_c + 1
                        if r_is_closed_c:
                            prev_nc: exp.Expression = r_node_c
                            p_cur_c: exp.Expression | None = (
                                None if r_node_c is cur.this else r_node_c.parent
                            )
                        else:
                            prev_nc = r_node_c
                            p_cur_c = r_node_c
                        while p_cur_c is not None:
                            if isinstance(p_cur_c, exp.Paren) and not (p_cur_c.meta or {}).get(
                                "duckdb_synthetic_uplus"
                            ) or isinstance(p_cur_c, (exp.Cast, exp.TryCast)) and (
                                p_cur_c.meta or {}
                            ).get("duckdb_prefix_cast"):
                                close_parens_c += 1
                            elif isinstance(p_cur_c, exp.Array) or (
                                isinstance(p_cur_c, exp.Bracket)
                                and prev_nc is not p_cur_c.this
                            ):
                                close_brackets_c += 1
                            elif isinstance(p_cur_c, exp.Func) and not isinstance(
                                p_cur_c, (exp.Cast, exp.TryCast, exp.Binary, exp.Unary)
                            ):
                                close_parens_c += 1
                            if p_cur_c is cur.this:
                                break
                            prev_nc = p_cur_c
                            p_cur_c = p_cur_c.parent
                if start_after_c is not None and 0 <= start_after_c < sql_len:
                    after_toks_c = d_inst.tokenize(source_sql[start_after_c:])
                    ti_c = 0
                    n_toks_c = len(after_toks_c)
                    p_nest_c = 0
                    b_nest_c = 0
                    while ti_c < n_toks_c and (close_parens_c > 0 or close_brackets_c > 0):
                        tt_c = after_toks_c[ti_c].token_type
                        if tt_c == TokenType.L_PAREN:
                            p_nest_c += 1
                            ti_c += 1
                        elif tt_c == TokenType.R_PAREN:
                            if p_nest_c > 0:
                                p_nest_c -= 1
                                ti_c += 1
                            elif close_parens_c > 0:
                                close_parens_c -= 1
                                ti_c += 1
                            else:
                                break
                        elif tt_c == TokenType.L_BRACKET:
                            b_nest_c += 1
                            ti_c += 1
                        elif tt_c == TokenType.R_BRACKET:
                            if b_nest_c > 0:
                                b_nest_c -= 1
                                ti_c += 1
                            elif close_brackets_c > 0:
                                close_brackets_c -= 1
                                ti_c += 1
                            else:
                                break
                        elif p_nest_c == 0 and b_nest_c == 0 and tt_c in (
                            TokenType.SELECT,
                            TokenType.UNION,
                            TokenType.INTERSECT,
                            TokenType.EXCEPT,
                            TokenType.SEMICOLON,
                        ):
                            break
                        else:
                            # Skip trailing offset-less subexpressions (e.g. `+ NULL`) inside parens/brackets.
                            ti_c += 1
                    if (
                        close_parens_c == 0
                        and close_brackets_c == 0
                        and ti_c < n_toks_c
                        and after_toks_c[ti_c].token_type not in (TokenType.DCOLON, TokenType.ALIAS)
                    ):
                        # Handle trailing offset-less operand before `AS` / `::` (e.g. `CAST(id + NULL AS INT)`).
                        scan_c = ti_c
                        p_sc = 0
                        b_sc = 0
                        while scan_c < n_toks_c:
                            tt_sc = after_toks_c[scan_c].token_type
                            if tt_sc == TokenType.L_PAREN:
                                p_sc += 1
                            elif tt_sc == TokenType.R_PAREN:
                                if p_sc > 0:
                                    p_sc -= 1
                                else:
                                    break
                            elif tt_sc == TokenType.L_BRACKET:
                                b_sc += 1
                            elif tt_sc == TokenType.R_BRACKET:
                                if b_sc > 0:
                                    b_sc -= 1
                                else:
                                    break
                            elif p_sc == 0 and b_sc == 0:
                                if tt_sc in (TokenType.DCOLON, TokenType.ALIAS):
                                    ti_c = scan_c
                                    break
                                if tt_sc in (
                                    TokenType.COMMA,
                                    TokenType.SELECT,
                                    TokenType.FROM,
                                    TokenType.WHERE,
                                    TokenType.UNION,
                                    TokenType.INTERSECT,
                                    TokenType.EXCEPT,
                                    TokenType.SEMICOLON,
                                ):
                                    break
                            scan_c += 1
                    if (
                        close_parens_c == 0
                        and close_brackets_c == 0
                        and ti_c < n_toks_c
                    ):
                        next_tt = after_toks_c[ti_c].token_type
                        if next_tt == TokenType.DCOLON and type(cur) is exp.Cast:
                            type_end: int | None = None
                            t_idx = ti_c + 1
                            p_d = 0
                            b_d = 0
                            while t_idx < n_toks_c:
                                t_tok = after_toks_c[t_idx]
                                t_tt = t_tok.token_type
                                if t_tt == TokenType.L_PAREN:
                                    p_d += 1
                                    type_end = start_after_c + t_tok.end
                                    t_idx += 1
                                elif t_tt == TokenType.R_PAREN:
                                    if p_d > 0:
                                        p_d -= 1
                                        type_end = start_after_c + t_tok.end
                                        t_idx += 1
                                    else:
                                        break
                                elif t_tt == TokenType.L_BRACKET:
                                    b_d += 1
                                    type_end = start_after_c + t_tok.end
                                    t_idx += 1
                                elif t_tt == TokenType.R_BRACKET:
                                    if b_d > 0:
                                        b_d -= 1
                                        type_end = start_after_c + t_tok.end
                                        t_idx += 1
                                    else:
                                        break
                                elif p_d > 0 or b_d > 0 or t_idx == ti_c + 1 or t_tok.text.upper() in (
                                    "PRECISION",
                                    "VARYING",
                                    "WITHOUT",
                                    "WITH",
                                    "TIME",
                                    "ZONE",
                                ):
                                    type_end = start_after_c + t_tok.end
                                    t_idx += 1
                                else:
                                    break
                            if type_end is not None:
                                cur.meta["duckdb_cast_end"] = type_end
                            # In DuckDB, postfix `::` binds tighter than unary `+`,
                            # so `+1::INT`, `+(1)::INT`, `+abs(1)::INT`, and `+'1'::INT`
                            # all parse as `+(CAST(...))`, whereas `(+1)::INT` stays `CAST(+(1) ...)`.
                            hoisted_cast = _hoist_duckdb_uplus_from_this(cur)
                            if hoisted_cast is not cur:
                                return hoisted_cast
                            if isinstance(cur.this, exp.Literal) and cur.this.is_string:
                                return _wrap_duckdb_uplus_at_offset(
                                    cur, (cur.this.meta or {}).get("start")
                                )
                        elif next_tt == TokenType.ALIAS:
                            cur.meta["duckdb_prefix_cast"] = True
                            p_d = 1
                            t_idx = ti_c + 1
                            while t_idx < n_toks_c and p_d > 0:
                                t_tt = after_toks_c[t_idx].token_type
                                if t_tt == TokenType.L_PAREN:
                                    p_d += 1
                                elif t_tt == TokenType.R_PAREN:
                                    p_d -= 1
                                    if p_d == 0:
                                        cur.meta["duckdb_cast_end"] = (
                                            start_after_c + after_toks_c[t_idx].end
                                        )
                                        break
                                t_idx += 1
                            c_start: int | None = None
                            c_node: exp.Expression | None = None
                            for sub in cur.this.walk():
                                s_off = (sub.meta or {}).get("start")
                                if isinstance(s_off, int) and (
                                    c_start is None or s_off < c_start
                                ):
                                    c_start = s_off
                                    c_node = sub
                            if (
                                not use_parsed_uplus
                                and c_start is not None
                                and c_node is not None
                                and 0 < c_start <= sql_len
                                and "+" in source_sql[:c_start]
                            ):
                                skip_lp_c = 0
                                cp_c = c_node.parent
                                while cp_c is not None and cp_c is not cur:
                                    if isinstance(cp_c, exp.Paren) and not (
                                        cp_c.meta or {}
                                    ).get("duckdb_synthetic_uplus") or isinstance(cp_c, (exp.Cast, exp.TryCast)) and (
                                        cp_c.meta or {}
                                    ).get("duckdb_prefix_cast"):
                                        skip_lp_c += 1
                                    cp_c = cp_c.parent
                                pre_c = d_inst.tokenize(source_sql[:c_start])
                                p_dep_c = 0
                                idx_c = len(pre_c) - 1
                                while idx_c >= 0:
                                    tt_pc = pre_c[idx_c].token_type
                                    if tt_pc == TokenType.R_PAREN:
                                        p_dep_c += 1
                                    elif tt_pc == TokenType.L_PAREN:
                                        if p_dep_c > 0:
                                            p_dep_c -= 1
                                        elif skip_lp_c > 0:
                                            skip_lp_c -= 1
                                        else:
                                            if idx_c > 0 and pre_c[idx_c - 1].text.upper() in (
                                                "CAST",
                                                "TRY_CAST",
                                            ):
                                                uplus_c = _count_leading_unary_plus(
                                                    pre_c,
                                                    idx_c - 2,
                                                    _duckdb_unary_plus_prev_tokens(),
                                                    allow_window_frame=_is_window_spec_bound(cur),
                                                )
                                                if uplus_c > 0:
                                                    return _wrap_duckdb_synthetic_uplus(
                                                        cur, uplus_c
                                                    )
                                            break
                                    idx_c -= 1
            except Exception:
                pass
            return cur
        if isinstance(cur, exp.Array):
            arr_meta = cur.meta or {}
            a_start = arr_meta.get("start")
            a_end = arr_meta.get("end")
            if (
                isinstance(a_start, int)
                and isinstance(a_end, int)
                and 0 <= a_start <= a_end < sql_len
                and _next_token_is_lparen(source_sql[a_end + 1 :], dialect)
            ):
                raw_fn = source_sql[a_start : a_end + 1]
                orig_fn = (
                    raw_fn[1:-1]
                    if len(raw_fn) >= 2 and raw_fn[0] == raw_fn[-1] and raw_fn[0] in ('"', "`")
                    else raw_fn
                )
                if _PLAIN_SQL_IDENT_RE.match(orig_fn):
                    anon = exp.Anonymous(this=orig_fn, expressions=list(cur.expressions))
                    anon.meta["start"] = a_start
                    anon.meta["end"] = a_end
                    if dialect == "duckdb":
                        try:
                            from sqlglot.dialects.dialect import Dialect
                            from sqlglot.tokens import TokenType

                            after_lv = Dialect.get_or_raise(dialect).tokenize(
                                source_sql[a_end + 1 :]
                            )
                            if after_lv and after_lv[0].token_type == TokenType.L_PAREN:
                                lv_dep = 0
                                for tok_lv in after_lv:
                                    if tok_lv.token_type == TokenType.L_PAREN:
                                        lv_dep += 1
                                    elif tok_lv.token_type == TokenType.R_PAREN:
                                        lv_dep -= 1
                                        if lv_dep == 0:
                                            anon.meta["duckdb_func_end"] = a_end + 1 + tok_lv.end
                                            break
                        except Exception:
                            pass
                    return _wrap_duckdb_uplus_at_offset(anon, a_start)
            arr_kind = _is_array_keyword_syntax(cur, source_sql, dialect)
            if arr_kind is True:
                cur.meta["duckdb_array_kw"] = True
            elif arr_kind is False:
                cur.meta["duckdb_array_kw"] = False
            elif arr_kind is None:
                if proj_tokens is not None:
                    from sqlglot.tokens import TokenType

                    has_arr_kw = False
                    has_plain_arr = False
                    for ti, tok in enumerate(proj_tokens):
                        if tok.token_type == TokenType.L_BRACKET:
                            if ti > 0 and proj_tokens[ti - 1].token_type == TokenType.ARRAY:
                                has_arr_kw = True
                            elif ti == 0 or proj_tokens[ti - 1].token_type not in (
                                TokenType.VAR,
                                TokenType.IDENTIFIER,
                                TokenType.R_PAREN,
                                TokenType.R_BRACKET,
                            ):
                                has_plain_arr = True
                    if has_arr_kw and not has_plain_arr:
                        cur.meta["duckdb_array_kw"] = True
                    elif has_arr_kw or not has_plain_arr:
                        cur.meta["duckdb_array_ambiguous"] = True
                    else:
                        cur.meta["duckdb_array_kw"] = False
                else:
                    cur.meta["duckdb_array_ambiguous"] = True
            if dialect == "duckdb":
                a_left: int | None = None
                a_lnode: exp.Expression | None = None
                for sub in cur.walk():
                    s_off = (sub.meta or {}).get("start")
                    if isinstance(s_off, int) and (a_left is None or s_off < a_left):
                        a_left = s_off
                        a_lnode = sub
                if a_left is not None and a_lnode is not None and 0 < a_left <= sql_len:
                    skip_lb = 0
                    cp_a = a_lnode.parent
                    while cp_a is not None and cp_a is not cur:
                        if isinstance(cp_a, exp.Array):
                            skip_lb += 1
                        cp_a = cp_a.parent
                    try:
                        from sqlglot.dialects.dialect import Dialect
                        from sqlglot.tokens import TokenType

                        d_inst_a = Dialect.get_or_raise(dialect)
                        pre_a = d_inst_a.tokenize(source_sql[:a_left])
                        b_dep_a = 0
                        idx_a = len(pre_a) - 1
                        while idx_a >= 0:
                            tt_a = pre_a[idx_a].token_type
                            if tt_a == TokenType.R_BRACKET:
                                b_dep_a += 1
                            elif tt_a == TokenType.L_BRACKET:
                                if b_dep_a > 0:
                                    b_dep_a -= 1
                                elif skip_lb > 0:
                                    skip_lb -= 1
                                else:
                                    open_br_start = pre_a[idx_a].start
                                    after_arr = d_inst_a.tokenize(source_sql[open_br_start:])
                                    arr_dep = 0
                                    for tok_arr in after_arr:
                                        if tok_arr.token_type == TokenType.L_BRACKET:
                                            arr_dep += 1
                                        elif tok_arr.token_type == TokenType.R_BRACKET:
                                            arr_dep -= 1
                                            if arr_dep == 0:
                                                cur.meta["duckdb_array_end"] = (
                                                    open_br_start + tok_arr.end
                                                )
                                                break
                                    if not use_parsed_uplus and "+" in source_sql[:a_left]:
                                        check_idx = idx_a - 1
                                        if (
                                            check_idx >= 0
                                            and pre_a[check_idx].token_type == TokenType.ARRAY
                                        ):
                                            check_idx -= 1
                                        uplus_a = _count_leading_unary_plus(
                                            pre_a,
                                            check_idx,
                                            _duckdb_unary_plus_prev_tokens(),
                                            allow_window_frame=_is_window_spec_bound(cur),
                                        )
                                        if uplus_a > 0:
                                            return _wrap_duckdb_synthetic_uplus(cur, uplus_a)
                                    break
                            idx_a -= 1
                    except Exception:
                        pass
            return cur
        if isinstance(cur, exp.Bracket) and cur.this is not None and cur.expressions:
            is_slice = any(isinstance(ix, exp.Slice) for ix in cur.expressions)
            restored_br = False
            try:
                from sqlglot.dialects.dialect import Dialect
                from sqlglot.tokens import TokenType

                start_after: int | None = None
                close_brackets = 0
                probe_br = cur.this
                while isinstance(probe_br, exp.Paren) and probe_br.this is not None:
                    probe_br = probe_br.this
                prev_br_end = None
                probe_br_m = probe_br.meta or {}
                for end_k in (
                    "duckdb_bracket_close_end",
                    "duckdb_array_end",
                    "duckdb_cast_end",
                    "duckdb_func_end",
                    "duckdb_window_end",
                    "duckdb_case_end",
                ):
                    cand_br_end = probe_br_m.get(end_k)
                    if isinstance(cand_br_end, int):
                        prev_br_end = cand_br_end
                        break
                if isinstance(prev_br_end, int):
                    start_after = prev_br_end + 1
                elif not isinstance(probe_br, exp.Bracket):
                    r_end, r_node, r_is_closed_br = _find_rightmost_end(cur.this)
                    if r_end is not None and r_node is not None and 0 <= r_end < sql_len:
                        start_after = r_end + 1
                        if r_is_closed_br:
                            prev_n: exp.Expression = r_node
                            p_cur: exp.Expression | None = (
                                None if r_node is cur.this else r_node.parent
                            )
                        else:
                            prev_n = r_node
                            p_cur = r_node
                        while p_cur is not None:
                            if isinstance(p_cur, exp.Array) or (
                                isinstance(p_cur, exp.Bracket) and prev_n is not p_cur.this
                            ):
                                close_brackets += 1
                            if p_cur is cur.this:
                                break
                            prev_n = p_cur
                            p_cur = p_cur.parent
                if start_after is not None and 0 <= start_after < sql_len:
                    d_inst = Dialect.get_or_raise(dialect)
                    after_toks = d_inst.tokenize(source_sql[start_after:])
                    ti = 0
                    n_toks = len(after_toks)
                    while ti < n_toks:
                        tt = after_toks[ti].token_type
                        if tt == TokenType.R_BRACKET and close_brackets > 0:
                            close_brackets -= 1
                            ti += 1
                        elif tt == TokenType.R_PAREN:
                            ti += 1
                        else:
                            break
                    if (
                        close_brackets == 0
                        and ti < n_toks
                        and after_toks[ti].token_type == TokenType.L_BRACKET
                    ):
                        open_end = start_after + after_toks[ti].end + 1
                        b_depth = 1
                        ti += 1
                        close_tok_start: int | None = None
                        close_tok_end: int | None = None
                        while ti < n_toks and b_depth > 0:
                            tt = after_toks[ti].token_type
                            if tt == TokenType.L_BRACKET:
                                b_depth += 1
                            elif tt == TokenType.R_BRACKET:
                                b_depth -= 1
                                if b_depth == 0:
                                    close_tok_start = start_after + after_toks[ti].start
                                    close_tok_end = start_after + after_toks[ti].end
                                    break
                            ti += 1
                        if (
                            close_tok_start is not None
                            and close_tok_end is not None
                            and open_end <= close_tok_start <= sql_len
                        ):
                            raw_slice = source_sql[open_end:close_tok_start]
                            raw_inner = raw_slice.strip()
                            raw_start = open_end + (len(raw_slice) - len(raw_slice.lstrip()))
                            if raw_inner:
                                inner_toks = d_inst.tokenize(raw_inner)
                                if is_slice:
                                    # SQLGlot preserves slice bounds natively except unary `+`,
                                    # which it strips (e.g. `'ab'[+1:2]` vs `'ab'[1:2]`).
                                    slice_uplus_prev = _duckdb_unary_plus_prev_tokens()
                                    slice_uplus_count = sum(
                                        1
                                        for k_i in range(len(inner_toks))
                                        if inner_toks[k_i].token_type == TokenType.PLUS
                                        and (
                                            k_i == 0
                                            or inner_toks[k_i - 1].token_type in slice_uplus_prev
                                        )
                                    )
                                    restored_uplus_count = sum(
                                        1
                                        for ix_e in cur.expressions
                                        for p in ix_e.find_all(exp.Paren)
                                        if (p.meta or {}).get("duckdb_unary_plus")
                                    )
                                    if restored_uplus_count < slice_uplus_count:
                                        cur.meta["duckdb_bracket_ambiguous"] = True
                                    cur.meta["duckdb_bracket_close_end"] = close_tok_end
                                    return (
                                        _hoist_duckdb_uplus_from_this(cur)
                                        if dialect == "duckdb"
                                        else cur
                                    )
                                def _unwrap_outer_paren_tokens(toks: list[Any]) -> list[Any]:
                                    out = toks
                                    while (
                                        len(out) >= 2
                                        and out[0].token_type == TokenType.L_PAREN
                                        and out[-1].token_type == TokenType.R_PAREN
                                    ):
                                        depth = 0
                                        encloses_all = True
                                        for ti_p, tok_p in enumerate(out):
                                            if tok_p.token_type == TokenType.L_PAREN:
                                                depth += 1
                                            elif tok_p.token_type == TokenType.R_PAREN:
                                                depth -= 1
                                                if depth == 0 and ti_p < len(out) - 1:
                                                    encloses_all = False
                                                    break
                                        if not encloses_all or depth != 0:
                                            break
                                        out = out[1:-1]
                                    return out

                                # Never recursively reparse nested `[` subscripts (prevents O(2^n)
                                # blowup on `[1][[1][...]]`). Unwrap outer balanced parens on tokens
                                # (stripping comments before/after parens) so `[1][/*c*/([1][1]+0)]`
                                # detects `+0` instead of collapsing into `[1][[1][1]]`.
                                if any(t.token_type == TokenType.L_BRACKET for t in inner_toks):
                                    scan_toks = _unwrap_outer_paren_tokens(inner_toks)
                                    def _top_level_ops(toks_in: list[Any]) -> list[tuple[int, Any]]:
                                        ops_out: list[tuple[int, Any]] = []
                                        bd_l = 0
                                        pd_l = 0
                                        for ti_l, tok_l in enumerate(toks_in):
                                            tt_l = tok_l.token_type
                                            if tt_l == TokenType.L_BRACKET:
                                                bd_l += 1
                                            elif tt_l == TokenType.R_BRACKET and bd_l > 0:
                                                bd_l -= 1
                                            elif tt_l == TokenType.L_PAREN:
                                                pd_l += 1
                                            elif tt_l == TokenType.R_PAREN and pd_l > 0:
                                                pd_l -= 1
                                            elif bd_l == 0 and pd_l == 0 and tt_l in (
                                                TokenType.PLUS,
                                                TokenType.DASH,
                                                TokenType.STAR,
                                                TokenType.SLASH,
                                                TokenType.PERCENT,
                                                TokenType.COLON,
                                            ):
                                                ops_out.append((ti_l, tt_l))
                                        return ops_out

                                    top_ops = _top_level_ops(scan_toks)
                                    ix0_outer = cur.expressions[0] if len(cur.expressions) == 1 else None
                                    is_plain_minus_one = (
                                        isinstance(ix0_outer, exp.Add)
                                        and isinstance(ix0_outer.expression, exp.Neg)
                                        and isinstance(ix0_outer.expression.this, exp.Literal)
                                        and ix0_outer.expression.this.this == "1"
                                        and ix0_outer.this is not None
                                    )
                                    if is_plain_minus_one and (
                                        not top_ops
                                        or (
                                            len(top_ops) == 1
                                            and top_ops[0][1] == TokenType.DASH
                                            and isinstance(ix0_outer.this, exp.Paren)
                                            and isinstance(ix0_outer.this.this, exp.Sub)
                                        )
                                    ):
                                        # SQLGlot only wrapped `-1` around the intact index (e.g.
                                        # `[1][[1][1]]`, `[1][[1][1]-0]`, `[1][[1][1]-1]`).
                                        cur.set("expressions", [ix0_outer.this])
                                        cur.meta["duckdb_raw_bracket"] = True
                                        cur.meta["duckdb_bracket_close_end"] = close_tok_end
                                        restored_br = True
                                    elif (
                                        len(cur.expressions) == 1
                                        and bool(top_ops)
                                        and top_ops[-1][0] == len(scan_toks) - 2
                                        and top_ops[-1][1] == TokenType.PLUS
                                        and scan_toks[-1].token_type == TokenType.NUMBER
                                        and scan_toks[-1].text.isdigit()
                                    ):
                                        # Peel any chain of trailing `+ k` (e.g. `[1][([1][1]+2)+0]`
                                        # or `[1][[1][1]+2+0]`) and verify that `sum(ks) - 1` matches
                                        # SQLGlot's folded constant offset before reconstructing in O(1).
                                        peeled_ks: list[str] = []
                                        rem_toks = scan_toks
                                        rem_ops = top_ops
                                        while (
                                            bool(rem_ops)
                                            and rem_ops[-1][0] == len(rem_toks) - 2
                                            and rem_ops[-1][1] == TokenType.PLUS
                                            and rem_toks[-1].token_type == TokenType.NUMBER
                                            and rem_toks[-1].text.isdigit()
                                        ):
                                            peeled_ks.append(rem_toks[-1].text)
                                            rem_toks = _unwrap_outer_paren_tokens(rem_toks[:-2])
                                            rem_ops = _top_level_ops(rem_toks)
                                        if not rem_ops and peeled_ks:
                                            ix0 = cur.expressions[0]
                                            while isinstance(ix0, exp.Paren) and ix0.this is not None:
                                                ix0 = ix0.this
                                            folded_val: int | None = None
                                            lhs_node: exp.Expression | None = None
                                            if isinstance(ix0, exp.Add) and ix0.this is not None:
                                                lhs_node = ix0.this
                                                rhs_ix = ix0.expression
                                                if (
                                                    isinstance(rhs_ix, exp.Literal)
                                                    and not rhs_ix.is_string
                                                    and isinstance(rhs_ix.this, str)
                                                    and rhs_ix.this.isdigit()
                                                    and len(rhs_ix.this) <= 38
                                                ):
                                                    folded_val = int(rhs_ix.this)
                                                elif (
                                                    isinstance(rhs_ix, exp.Neg)
                                                    and isinstance(rhs_ix.this, exp.Literal)
                                                    and not rhs_ix.this.is_string
                                                    and isinstance(rhs_ix.this.this, str)
                                                    and rhs_ix.this.this.isdigit()
                                                    and len(rhs_ix.this.this) <= 38
                                                ):
                                                    folded_val = -int(rhs_ix.this.this)
                                            expected_folded = (
                                                sum(int(k) for k in peeled_ks) - 1
                                                if all(len(k) <= 38 for k in peeled_ks)
                                                else None
                                            )
                                            lhs_inner = lhs_node
                                            while (
                                                isinstance(lhs_inner, exp.Paren)
                                                and lhs_inner.this is not None
                                            ):
                                                lhs_inner = lhs_inner.this
                                            if (
                                                lhs_node is not None
                                                and not isinstance(lhs_inner, exp.Add)
                                                and expected_folded is not None
                                                and folded_val == expected_folded
                                            ):
                                                rebuilt: exp.Expression = lhs_node
                                                for k_str in reversed(peeled_ks):
                                                    rebuilt = exp.Add(
                                                        this=rebuilt,
                                                        expression=exp.Literal.number(
                                                            k_str.lstrip("0") or "0"
                                                        ),
                                                    )
                                                cur.set("expressions", [rebuilt])
                                                cur.meta["duckdb_raw_bracket"] = True
                                                cur.meta["duckdb_bracket_close_end"] = close_tok_end
                                                restored_br = True
                                else:
                                    def _shift_offsets(
                                        expr_node: exp.Expression, delta: int
                                    ) -> exp.Expression:
                                        for n_sub in expr_node.walk():
                                            m = n_sub.meta
                                            if not m:
                                                continue
                                            if isinstance(m.get("start"), int):
                                                m["start"] += delta
                                            if isinstance(m.get("end"), int):
                                                m["end"] += delta
                                        return expr_node

                                    sub_uplus_prev = _duckdb_unary_plus_prev_tokens()
                                    sub_uplus_count = sum(
                                        1
                                        for k_i in range(len(inner_toks))
                                        if inner_toks[k_i].token_type == TokenType.PLUS
                                        and (
                                            k_i == 0
                                            or inner_toks[k_i - 1].token_type in sub_uplus_prev
                                        )
                                    )
                                    parsed_raw_ix = (
                                        _parse_duckdb_with_dot_spans(raw_inner)[0]
                                        if dialect == "duckdb"
                                        else sqlglot.parse_one(raw_inner, read=dialect)
                                    )
                                    parsed_ix = _shift_offsets(
                                        parsed_raw_ix,
                                        raw_start,
                                    )
                                    parsed_ix = _restore_source_func_names(
                                        parsed_ix,
                                        source_sql,
                                        dialect,
                                        use_parsed_uplus=(dialect == "duckdb"),
                                    )
                                    restored_ix_uplus = sum(
                                        1
                                        for p in parsed_ix.find_all(exp.Paren)
                                        if (p.meta or {}).get("duckdb_unary_plus")
                                    )
                                    if restored_ix_uplus < sub_uplus_count:
                                        cur.meta["duckdb_bracket_ambiguous"] = True
                                    else:
                                        cur.set("expressions", [parsed_ix])
                                        cur.meta["duckdb_raw_bracket"] = True
                                        cur.meta["duckdb_bracket_close_end"] = close_tok_end
                                        restored_br = True
            except Exception:
                restored_br = False
            if is_slice:
                if "+" in source_sql:
                    cur.meta["duckdb_bracket_ambiguous"] = True
                return _hoist_duckdb_uplus_from_this(cur) if dialect == "duckdb" else cur
            if not restored_br:
                cur.meta["duckdb_bracket_ambiguous"] = True
            return _hoist_duckdb_uplus_from_this(cur) if dialect == "duckdb" else cur
        meta = cur.meta or {}
        start = meta.get("start")
        end = meta.get("end")
        if (
            isinstance(cur, exp.Pow)
            and start is None
            and cur.this is not None
            and cur.expression is not None
        ):
            _, l_end = _node_source_span(cur.this)
            r_start, _ = _node_source_span(cur.expression)
            try:
                from sqlglot.dialects.dialect import Dialect
                from sqlglot.tokens import TokenType

                d_inst = Dialect.get_or_raise(dialect)
                if (
                    l_end is not None
                    and r_start is not None
                    and 0 <= l_end < r_start <= sql_len
                ):
                    mid_toks = d_inst.tokenize(source_sql[l_end + 1 : r_start])
                    if any(t.token_type == TokenType.DSTAR for t in mid_toks):
                        cur.meta["duckdb_pow_op"] = "**"
                    elif any(t.token_type == TokenType.CARET for t in mid_toks):
                        cur.meta["duckdb_pow_op"] = "^"
                elif l_end is not None and 0 <= l_end < sql_len:
                    # Right operand has no token offsets (e.g. `id ^ NULL` or `id ** NULL`).
                    after_toks = d_inst.tokenize(source_sql[l_end + 1 :])
                    for t in after_toks:
                        if t.token_type == TokenType.R_PAREN:
                            continue
                        if t.token_type == TokenType.DSTAR:
                            cur.meta["duckdb_pow_op"] = "**"
                        elif t.token_type == TokenType.CARET:
                            cur.meta["duckdb_pow_op"] = "^"
                        break
                elif r_start is not None and 0 < r_start <= sql_len:
                    # Left operand has no token offsets (e.g. `NULL ** 2` or `NULL ^ 2`).
                    before_toks = d_inst.tokenize(source_sql[:r_start])
                    for t in reversed(before_toks):
                        if t.token_type == TokenType.L_PAREN:
                            continue
                        if t.token_type == TokenType.DSTAR:
                            cur.meta["duckdb_pow_op"] = "**"
                        elif t.token_type == TokenType.CARET:
                            cur.meta["duckdb_pow_op"] = "^"
                        break
                elif proj_tokens is not None:
                    has_dstar = any(t.token_type == TokenType.DSTAR for t in proj_tokens)
                    has_caret = any(t.token_type == TokenType.CARET for t in proj_tokens)
                    if has_dstar and not has_caret:
                        cur.meta["duckdb_pow_op"] = "**"
                    elif has_caret and not has_dstar:
                        cur.meta["duckdb_pow_op"] = "^"
                    else:
                        cur.meta["duckdb_pow_ambiguous"] = True
                else:
                    # Neither operand has offsets (e.g. `NULL ^ NULL` or `NULL ** NULL`).
                    cur.meta["duckdb_pow_ambiguous"] = True
            except Exception:
                pass
            return cur
        if (
            not isinstance(cur, exp.Func)
            or not isinstance(start, int)
            or not isinstance(end, int)
            or start < 0
            or end < start
            or end >= sql_len
        ):
            return cur
        raw_name = source_sql[start : end + 1]
        if len(raw_name) >= 2 and raw_name[0] == raw_name[-1] and raw_name[0] in ('"', "`"):
            orig_name = raw_name[1:-1]
        else:
            orig_name = raw_name
        if not _PLAIN_SQL_IDENT_RE.match(orig_name):
            return cur
        if not _next_token_is_lparen(source_sql[end + 1 :], dialect):
            return cur
        orig_low = _ascii_lower(orig_name)
        out_fn: exp.Expression = cur
        if isinstance(cur, exp.Pow):
            # `exp.Pow` inherits from `exp.Binary`; restore `pow(...)` before skipping `exp.Binary`.
            if orig_low == "pow" and cur.this is not None and cur.expression is not None:
                out_fn = exp.Anonymous(this=orig_name, expressions=[cur.this, cur.expression])
                out_fn.meta["start"] = start
                out_fn.meta["end"] = end
        elif isinstance(cur, exp.Substring):
            if orig_low == "substr":
                args = [
                    a
                    for a in (cur.this, cur.args.get("start"), cur.args.get("length"))
                    if a is not None
                ]
                out_fn = exp.Anonymous(this=orig_name, expressions=args)
                out_fn.meta["start"] = start
                out_fn.meta["end"] = end
        elif isinstance(cur, exp.Log):
            if orig_low in ("log10", "log2") and cur.expression is not None:
                out_fn = exp.Anonymous(this=orig_name, expressions=[cur.expression])
                out_fn.meta["start"] = start
                out_fn.meta["end"] = end
        elif not isinstance(cur, _SKIP_SOURCE_FUNC_RESTORE_TYPES) and orig_low != _ascii_lower(
            cur.sql_name()
        ):
            out_fn = exp.Anonymous(this=orig_name, expressions=list(cur.iter_expressions()))
            out_fn.meta["start"] = start
            out_fn.meta["end"] = end
        if dialect == "duckdb" and (
            isinstance(cur, exp.Pow)
            or not isinstance(cur, (exp.Cast, exp.TryCast, exp.Binary, exp.Unary))
        ):
            try:
                from sqlglot.dialects.dialect import Dialect
                from sqlglot.tokens import TokenType

                after_fn = Dialect.get_or_raise(dialect).tokenize(source_sql[end + 1 :])
                if after_fn and after_fn[0].token_type == TokenType.L_PAREN:
                    fn_dep = 0
                    for tok_fn in after_fn:
                        if tok_fn.token_type == TokenType.L_PAREN:
                            fn_dep += 1
                        elif tok_fn.token_type == TokenType.R_PAREN:
                            fn_dep -= 1
                            if fn_dep == 0:
                                out_fn.meta["duckdb_func_end"] = end + 1 + tok_fn.end
                                break
            except Exception:
                pass
            if not (isinstance(cur.parent, exp.Dot) and cur.parent.expression is cur):
                return _wrap_duckdb_uplus_at_offset(out_fn, start)
        return out_fn

    cloned_root = node.copy()
    for n_cm in cloned_root.walk():
        if n_cm.comments:
            n_cm.comments = None
    return _rewrite_bottom_up(cloned_root)


def _render_expr_sql(rnode: exp.Expression, dialect: str | None) -> str:
    """Render ``rnode`` preserving restored infix ``**`` / ``^``, ``ARRAY[...]``, raw bracket indices, unary ``+``, and explicit ``NULLS``."""
    has_infix_pow = any(
        isinstance(p, exp.Pow) and "duckdb_pow_op" in (p.meta or {})
        for p in rnode.find_all(exp.Pow)
    )
    has_array_kw = any(
        isinstance(a, exp.Array) and (a.meta or {}).get("duckdb_array_kw")
        for a in rnode.find_all(exp.Array)
    )
    has_raw_bracket = any(
        isinstance(b, exp.Bracket) and bool((b.meta or {}).get("duckdb_raw_bracket"))
        for b in rnode.find_all(exp.Bracket)
    )
    has_unary_plus = any(
        isinstance(p, exp.Paren) and (p.meta or {}).get("duckdb_unary_plus")
        for p in rnode.find_all(exp.Paren)
    )
    has_explicit_ordered = any(
        isinstance(o, exp.Ordered) and "duckdb_explicit_nulls" in (o.meta or {})
        for o in rnode.find_all(exp.Ordered)
    )
    if (
        not has_infix_pow
        and not has_array_kw
        and not has_raw_bracket
        and not has_unary_plus
        and not has_explicit_ordered
    ):
        return rnode.sql(dialect=dialect, comments=False) if dialect else rnode.sql(comments=False)
    from sqlglot.dialects.dialect import Dialect

    gen = Dialect.get_or_raise(dialect).generator(comments=False)
    transforms = dict(gen.TRANSFORMS)
    if has_explicit_ordered:
        orig_ord = gen.TRANSFORMS.get(exp.Ordered)
        orig_ord_handler = getattr(gen, "ordered_sql", None)

        def _render_ordered(self: Any, e: exp.Ordered) -> str:
            if orig_ord is not None:
                base_ord = orig_ord(self, e)
            elif orig_ord_handler is not None:
                base_ord = orig_ord_handler(e)
            else:
                base_ord = self.ordered_sql(e)
            if "duckdb_explicit_nulls" not in (e.meta or {}):
                return base_ord
            exp_nulls = str((e.meta or {}).get("duckdb_explicit_nulls") or "")
            cleaned = re.sub(
                r"\s+NULLS\s+(?:FIRST|LAST)\s*$", "", base_ord, flags=re.IGNORECASE
            )
            return f"{cleaned} {exp_nulls}" if exp_nulls else cleaned

        transforms[exp.Ordered] = _render_ordered
    if has_unary_plus:
        orig_paren = gen.TRANSFORMS.get(exp.Paren)
        orig_paren_handler = getattr(gen, "paren_sql", None)

        def _render_paren(self: Any, e: exp.Paren) -> str:
            if (e.meta or {}).get("duckdb_unary_plus"):
                return f"+({self.sql(e, 'this')})"
            if orig_paren is not None:
                return orig_paren(self, e)
            if orig_paren_handler is not None:
                return orig_paren_handler(e)
            return f"({self.sql(e, 'this')})"

        transforms[exp.Paren] = _render_paren
    if has_infix_pow:
        orig_pow = gen.TRANSFORMS.get(exp.Pow)
        orig_pow_handler = getattr(gen, "pow_sql", None)

        def _render_pow(self: Any, e: exp.Pow) -> str:
            op = (e.meta or {}).get("duckdb_pow_op")
            if op:
                return f"({self.sql(e, 'this')} {op} {self.sql(e, 'expression')})"
            if orig_pow is not None:
                return orig_pow(self, e)
            if orig_pow_handler is not None:
                return orig_pow_handler(e)
            return self.function_fallback_sql(e)

        transforms[exp.Pow] = _render_pow
    if has_array_kw:
        orig_arr = gen.TRANSFORMS.get(exp.Array)
        orig_arr_handler = getattr(gen, "array_sql", None)

        def _render_array(self: Any, e: exp.Array) -> str:
            if (e.meta or {}).get("duckdb_array_kw"):
                elems = ", ".join(self.sql(item) for item in e.expressions)
                return f"(ARRAY[{elems}])"
            if orig_arr is not None:
                return orig_arr(self, e)
            if orig_arr_handler is not None:
                return orig_arr_handler(e)
            return self.function_fallback_sql(e)

        transforms[exp.Array] = _render_array
    if has_raw_bracket:
        orig_br = gen.TRANSFORMS.get(exp.Bracket)
        orig_br_handler = getattr(gen, "bracket_sql", None)

        def _render_bracket(self: Any, e: exp.Bracket) -> str:
            if (e.meta or {}).get("duckdb_raw_bracket"):
                idxs = ", ".join(self.sql(item) for item in e.expressions)
                return f"{self.sql(e, 'this')}[{idxs}]"
            if orig_br is not None:
                return orig_br(self, e)
            if orig_br_handler is not None:
                return orig_br_handler(e)
            return self.function_fallback_sql(e)

        transforms[exp.Bracket] = _render_bracket
    gen.TRANSFORMS = transforms
    return gen.sql(rnode)


def _unaliased_expr_name_groups(
    expr: exp.Expression,
    dialect: str | None = None,
    *,
    source_sql: str | None = None,
    proj_tokens: list[Any] | None = None,
    ambiguous_out: list[bool] | None = None,
    use_parsed_uplus: bool = False,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(primary_names, all_names)`` for an unaliased expression.

    - ``primary_names`` contains direct expression SQL forms (original, unquoted-identifier,
      whitespace-normalized, parenthesized, and unwrapped-column forms) used by DuckDB and
      SQLite and for DuckDB ``UNION BY NAME`` column alignment.
    - ``all_names`` additionally includes secondary dialect-generated names (such as
      PostgreSQL's ``FigureColnameInternal`` function/CAST/CASE/Window/Filter/Subquery names).
    """
    primary: list[str] = []
    primary_seen: set[str] = set()
    candidates: list[str] = []
    seen: set[str] = set()

    def _add_to(target: list[str], target_seen: set[str], name: str) -> None:
        norm = _normalize_sql_whitespace_outside_quotes(name)
        if norm and norm not in target_seen:
            target_seen.add(norm)
            target.append(norm)
        compact = _compact_identifier(name)
        if compact and compact not in target_seen:
            target_seen.add(compact)
            target.append(compact)

    def _add_primary(name: str) -> None:
        # Preserve exact whitespace inside quoted literals and exact spacing outside so
        # distinct aliases like `"replace(email,'a','o')"` or `concat('a  b', id)` stay distinct.
        norm = _normalize_sql_whitespace_outside_quotes(name)
        if norm and norm not in primary_seen:
            primary_seen.add(norm)
            primary.append(norm)
        _add_to(candidates, seen, name)

    def _add_secondary(name: str) -> None:
        _add_to(candidates, seen, name)

    def _add_sql_forms(node: exp.Expression, *, already_restored: bool = False) -> list[str]:
        raw_forms: list[str] = []
        base_node = (
            node
            if already_restored
            else _restore_source_func_names(
                node,
                source_sql,
                dialect,
                proj_tokens=proj_tokens,
                use_parsed_uplus=use_parsed_uplus,
            )
        )
        render_nodes: list[exp.Expression] = [base_node]
        if any(getattr(ident, "quoted", False) for ident in base_node.find_all(exp.Identifier)):
            render_nodes.append(_strip_identifier_quotes(base_node))
        # Preserve nested `SUBSTR(...)` spelling even when `source_sql` is unavailable
        # (SQLGlot parses `substr(...)` as `exp.Substring` with `"start"` token metadata).
        if not source_sql and any(
            isinstance(sub, exp.Substring) and "start" in (sub.meta or {})
            for sub in base_node.find_all(exp.Substring)
        ):
            def _restore_substr(cur: exp.Expression) -> exp.Expression:
                if isinstance(cur, exp.Substring) and "start" in (cur.meta or {}):
                    args = [
                        a
                        for a in (cur.this, cur.args.get("start"), cur.args.get("length"))
                        if a is not None
                    ]
                    return exp.Anonymous(this="substr", expressions=args)
                return cur

            for rn in list(render_nodes):
                render_nodes.append(rn.copy().transform(_restore_substr, copy=False))
        ambig_pow_count = sum(
            1
            for p in base_node.find_all(exp.Pow)
            if isinstance(p, exp.Pow) and (p.meta or {}).get("duckdb_pow_ambiguous")
        )
        if ambig_pow_count:
            if ambiguous_out is not None:
                ambiguous_out.append(True)
            # When neither operand of an infix `Pow` has token offsets (e.g. `NULL ^ NULL`),
            # emit mixed `^` / `**` combinations (bounded to keep form counts O(1)).
            pow_masks: Any = (
                range(1 << ambig_pow_count)
                if ambig_pow_count <= 4 and len(render_nodes) * (1 << ambig_pow_count) <= 32
                else (0, (1 << ambig_pow_count) - 1)
            )
            for rn in list(render_nodes):
                for mask in pow_masks:
                    clone_pow = rn.copy()
                    p_idx = 0
                    for p in clone_pow.find_all(exp.Pow):
                        if (p.meta or {}).get("duckdb_pow_ambiguous"):
                            p.meta["duckdb_pow_op"] = "**" if ((mask >> p_idx) & 1) else "^"
                            p_idx += 1
                    render_nodes.append(clone_pow)
        if ambiguous_out is not None and (
            any(
                isinstance(b, exp.Bracket) and (b.meta or {}).get("duckdb_bracket_ambiguous")
                for b in base_node.find_all(exp.Bracket)
            )
            or any(
                isinstance(w, exp.Window) and (w.meta or {}).get("duckdb_window_ambiguous")
                for w in base_node.find_all(exp.Window)
            )
            or any(
                isinstance(o, exp.Ordered) and (o.meta or {}).get("duckdb_ordered_ambiguous")
                for o in base_node.find_all(exp.Ordered)
            )
            or any(
                isinstance(lit, exp.Literal) and (lit.meta or {}).get("duckdb_literal_ambiguous")
                for lit in base_node.find_all(exp.Literal)
            )
        ):
            ambiguous_out.append(True)
        ambig_arr_count = sum(
            1
            for a in base_node.find_all(exp.Array)
            if isinstance(a, exp.Array) and (a.meta or {}).get("duckdb_array_ambiguous")
        )
        if ambig_arr_count:
            if ambiguous_out is not None:
                ambiguous_out.append(True)
            arr_masks: Any = (
                range(1, 1 << ambig_arr_count)
                if ambig_arr_count <= 4 and len(render_nodes) * (1 << ambig_arr_count) <= 32
                else ((1 << ambig_arr_count) - 1,)
            )
            for rn in list(render_nodes):
                for mask in arr_masks:
                    clone_arr = rn.copy()
                    a_idx = 0
                    for a in clone_arr.find_all(exp.Array):
                        if (a.meta or {}).get("duckdb_array_ambiguous"):
                            a.meta["duckdb_array_kw"] = bool((mask >> a_idx) & 1)
                            a_idx += 1
                    render_nodes.append(clone_arr)
        duckdb_ast_nodes: list[exp.Expression] = []
        for rn in render_nodes:
            not_esc_ambig: list[bool] = []
            duckdb_ast_nodes.append(
                _canonicalize_duckdb_ast(
                    rn,
                    source_sql=source_sql,
                    dialect=dialect,
                    proj_tokens=proj_tokens,
                    ambiguous_out=ambiguous_out,
                    not_escape_ambiguous_seen=not_esc_ambig,
                )
            )
            not_esc_k = len(not_esc_ambig)
            if not_esc_k:
                # When prefix vs infix `NOT ... LIKE/ILIKE ESCAPE` is ambiguous for one or more
                # operators (e.g. all-NULL operands or repeated operators), emit mixed prefix and
                # infix canonical combinations (bounded to <= 32 total AST forms).
                not_esc_masks: Any = (
                    range(1, 1 << not_esc_k)
                    if not_esc_k <= 4 and len(duckdb_ast_nodes) + ((1 << not_esc_k) - 1) <= 32
                    else ((1 << not_esc_k) - 1,)
                )
                for mask in not_esc_masks:
                    duckdb_ast_nodes.append(
                        _canonicalize_duckdb_ast(
                            rn,
                            source_sql=source_sql,
                            dialect=dialect,
                            proj_tokens=proj_tokens,
                            not_escape_infix_mask=mask,
                        )
                    )
        if base_node.find(exp.Interval) is not None:
            duckdb_ast_nodes.extend(
                _canonicalize_duckdb_ast(
                    rn,
                    interval_string_literal=True,
                    source_sql=source_sql,
                    dialect=dialect,
                    proj_tokens=proj_tokens,
                    ambiguous_out=ambiguous_out,
                )
                for rn in render_nodes
            )

        # For DuckDB expressions whose raw SQLGlot rendering conflates distinct DuckDB names
        # (such as prefix vs infix `NOT ... LIKE/ILIKE ESCAPE`, or `[x]` vs `ARRAY[x]`),
        # emit the canonical DuckDB AST forms FIRST so `by_unaliased_exact` uses DuckDB's real name.
        prefer_duckdb_canonical = dialect == "duckdb" and (
            base_node.find(exp.Escape) is not None
            or base_node.find(exp.Array) is not None
            or base_node.find(exp.Bracket) is not None
            or base_node.find(exp.Is) is not None
            or base_node.find(exp.Neg) is not None
        )

        expanded_forms: list[str] = []

        if prefer_duckdb_canonical:
            for dnode in duckdb_ast_nodes:
                d_raw: list[str] = []
                try:
                    d_raw.append(_render_expr_sql(dnode, dialect))
                except Exception:
                    pass
                try:
                    d_raw.append(_render_expr_sql(dnode, None))
                except Exception:
                    pass
                for form in d_raw:
                    duckdb_form = _canonicalize_duckdb_expr_name(form)
                    if duckdb_form:
                        expanded_forms.append(duckdb_form)
        else:
            for rnode in render_nodes:
                if dialect:
                    try:
                        raw_forms.append(_render_expr_sql(rnode, dialect))
                    except Exception:
                        pass
                try:
                    raw_forms.append(_render_expr_sql(rnode, None))
                except Exception:
                    pass

            is_substr_call = isinstance(node, exp.Substring) and "start" in (node.meta or {})
            for form in raw_forms:
                lower_form = form.lower()
                if is_substr_call and lower_form.startswith("substring("):
                    # Preserve exact SUBSTR(...) spelling without cross-polluting SUBSTRING(...)
                    base_form = "substr(" + form[len("substring(") :]
                else:
                    base_form = form
                expanded_forms.append(base_form)

                duckdb_form = _canonicalize_duckdb_expr_name(base_form)
                if duckdb_form.lower() != base_form.lower():
                    expanded_forms.append(duckdb_form)

            for dnode in duckdb_ast_nodes:
                d_raw = []
                if dialect:
                    try:
                        d_raw.append(_render_expr_sql(dnode, dialect))
                    except Exception:
                        pass
                try:
                    d_raw.append(_render_expr_sql(dnode, None))
                except Exception:
                    pass
                for form in d_raw:
                    duckdb_form = _canonicalize_duckdb_expr_name(form)
                    if duckdb_form:
                        expanded_forms.append(duckdb_form)

        for form in expanded_forms:
            _add_primary(form)
            stripped = _normalize_sql_whitespace_outside_quotes(form)
            if stripped and not (stripped.startswith("(") and stripped.endswith(")")):
                _add_primary(f"({stripped})")
        return expanded_forms

    def _add_inner_secondary(inner_node: exp.Expression) -> None:
        inner: exp.Expression = inner_node
        while (
            isinstance(inner, exp.Paren)
            and inner.this is not None
            and not (inner.meta or {}).get("duckdb_unary_plus")
        ):
            inner = inner.this
        if isinstance(inner, exp.Column) and inner.name:
            _add_secondary(inner.name)
        else:
            for inner_name in _unaliased_expr_names(inner, dialect):
                _add_secondary(inner_name)

    restored_expr = _restore_source_func_names(
        expr,
        source_sql,
        dialect,
        proj_tokens=proj_tokens,
        use_parsed_uplus=use_parsed_uplus,
    )
    if dialect == "duckdb" and proj_tokens is not None:
        from sqlglot.tokens import TokenType

        uplus_prev_chk = _duckdb_unary_plus_prev_tokens()
        has_win_spec = restored_expr.find(exp.WindowSpec) is not None
        proj_uplus_count = 0
        p_dep_chk = 0
        for k_i, tok_chk in enumerate(proj_tokens):
            if tok_chk.token_type == TokenType.L_PAREN:
                p_dep_chk += 1
            elif tok_chk.token_type == TokenType.R_PAREN and p_dep_chk > 0:
                p_dep_chk -= 1
            elif tok_chk.token_type == TokenType.PLUS and (
                k_i == 0
                or proj_tokens[k_i - 1].token_type in uplus_prev_chk
                or (
                    has_win_spec
                    and p_dep_chk > 0
                    and (
                        proj_tokens[k_i - 1].token_type in (TokenType.ROWS, TokenType.RANGE)
                        or proj_tokens[k_i - 1].text.upper() == "GROUPS"
                    )
                )
            ):
                proj_uplus_count += 1
        restored_uplus_count = sum(
            1
            for p in restored_expr.find_all(exp.Paren)
            if (p.meta or {}).get("duckdb_unary_plus")
            and not (p.meta or {}).get("duckdb_from_named_window")
        )
        if (
            restored_uplus_count == 0
            and proj_uplus_count > 0
            and _node_source_span(expr) == (None, None)
        ):
            lead_n = 0
            while lead_n < len(proj_tokens) and proj_tokens[lead_n].token_type == TokenType.PLUS:
                lead_n += 1
            if lead_n > 0 and (
                not isinstance(restored_expr, exp.Binary)
                or isinstance(restored_expr, exp.Dot)
            ):
                restored_expr = _wrap_duckdb_synthetic_uplus(restored_expr, lead_n)
                restored_uplus_count = lead_n
        has_invalid_underscore_num = False
        if source_sql and "_" in source_sql and not use_parsed_uplus:
            src_len_u = len(source_sql)
            for tok_u in proj_tokens:
                if (
                    tok_u.token_type == TokenType.NUMBER
                    and 0 <= tok_u.start <= tok_u.end < src_len_u
                ):
                    raw_num_tok = source_sql[tok_u.start : tok_u.end + 1]
                    if "_" in raw_num_tok and _DUCKDB_VALID_NUM_LITERAL_RE.match(raw_num_tok) is None:
                        has_invalid_underscore_num = True
                        break
        if ambiguous_out is not None and (
            has_invalid_underscore_num or restored_uplus_count != proj_uplus_count
        ):
            ambiguous_out.append(True)
    elif (
        dialect == "duckdb"
        and proj_tokens is None
        and source_sql
        and ambiguous_out is not None
    ):
        if "+" in source_sql and not use_parsed_uplus and _node_source_span(expr) == (None, None):
            ambiguous_out.append(True)
        elif "_" in source_sql and any(
            isinstance(lit, exp.Literal)
            and not lit.is_string
            and (lit.meta or {}).get("start") is None
            for lit in expr.find_all(exp.Literal)
        ):
            try:
                from sqlglot.dialects.dialect import Dialect
                from sqlglot.tokens import TokenType

                src_len_f = len(source_sql)
                for tok_f in Dialect.get_or_raise(dialect).tokenize(source_sql):
                    if (
                        tok_f.token_type == TokenType.NUMBER
                        and 0 <= tok_f.start <= tok_f.end < src_len_f
                    ):
                        raw_nf = source_sql[tok_f.start : tok_f.end + 1]
                        if "_" in raw_nf and _DUCKDB_VALID_NUM_LITERAL_RE.match(raw_nf) is None:
                            ambiguous_out.append(True)
                            break
            except Exception:
                pass
    expanded = _add_sql_forms(restored_expr, already_restored=True)

    # Unwrap outer parentheses for engine-default naming rules (never strip DuckDB unary `+`).
    unwrapped: exp.Expression = restored_expr
    while (
        isinstance(unwrapped, exp.Paren)
        and unwrapped.this is not None
        and not (unwrapped.meta or {}).get("duckdb_unary_plus")
    ):
        unwrapped = unwrapped.this
    if unwrapped is not restored_expr:
        expanded.extend(_add_sql_forms(unwrapped, already_restored=True))
        if isinstance(unwrapped, exp.Column) and unwrapped.name:
            _add_primary(unwrapped.name)

    if isinstance(unwrapped, (exp.Cast, exp.TryCast)):
        # PostgreSQL names CAST(col AS type) / col::type after the inner column/expression
        # or target type name.
        if unwrapped.this is not None:
            _add_inner_secondary(unwrapped.this)
        to = unwrapped.to
        if to is not None:
            if dialect:
                try:
                    _add_secondary(to.sql(dialect=dialect))
                except Exception:
                    pass
            try:
                _add_secondary(to.sql())
            except Exception:
                pass
            to_this = getattr(to, "this", None)
            if to_this is not None:
                val = getattr(to_this, "value", None)
                if isinstance(val, str) and val:
                    _add_secondary(val)
                    if val.lower() == "text":
                        _add_secondary("varchar")
                elif isinstance(to_this, str) and to_this:
                    _add_secondary(to_this)
    elif isinstance(unwrapped, exp.Case):
        # PostgreSQL FigureColnameInternal for CaseExpr uses ELSE (`default`) if it yields
        # a name, falling back to `"case"`.
        _add_secondary("case")
        default_expr = unwrapped.args.get("default")
        if default_expr is not None:
            _add_inner_secondary(default_expr)
    elif isinstance(
        unwrapped,
        (
            exp.Window,
            exp.Filter,
            exp.WithinGroup,
            exp.Order,
            exp.Distinct,
            exp.IgnoreNulls,
            exp.RespectNulls,
            exp.Collate,
            exp.Bracket,
        ),
    ):
        # PostgreSQL names Window (`MAX(x) OVER ()`), Filter (`MAX(x) FILTER (...)`),
        # WithinGroup (`PERCENTILE_DISC(...) WITHIN GROUP (...)`), Collate, and subscript
        # expressions after their inner expression/function.
        if unwrapped.this is not None:
            _add_inner_secondary(unwrapped.this)
    elif isinstance(unwrapped, exp.Dot):
        if unwrapped.expression is not None and getattr(unwrapped.expression, "name", ""):
            _add_secondary(unwrapped.expression.name)
    elif isinstance(unwrapped, exp.Anonymous):
        if unwrapped.name:
            anon_lower = unwrapped.name.strip().lower()
            _add_secondary(anon_lower)
            for alias_name in _FUNC_NAME_ALIASES.get(anon_lower, ()):
                _add_secondary(alias_name)
    elif isinstance(unwrapped, exp.Func):
        if isinstance(unwrapped, (exp.JSONExtract, exp.JSONExtractScalar)):
            _add_secondary("?column?")
        if isinstance(unwrapped, exp.Trim):
            pos = str(unwrapped.args.get("position") or "").strip().upper()
            _add_secondary("trim")
            if pos == "LEADING":
                _add_secondary("ltrim")
            elif pos == "TRAILING":
                _add_secondary("rtrim")
            else:
                _add_secondary("btrim")
        if isinstance(unwrapped, exp.Substring):
            # Distinguish PostgreSQL's `substr` vs `substring` output names cleanly:
            # SQLGlot attaches token span metadata to SUBSTR(...) calls, not SUBSTRING(...).
            if "start" in (unwrapped.meta or {}):
                _add_secondary("substr")
            else:
                _add_secondary("substring")
        else:
            fn_name = (unwrapped.sql_name() or "").strip().lower()
            if fn_name and fn_name != "anonymous":
                _add_secondary(fn_name)
                for alias_name in _FUNC_NAME_ALIASES.get(fn_name, ()):
                    _add_secondary(alias_name)
            lead_forms = list(expanded)
            try:
                lead_forms.append(unwrapped.sql(dialect="postgres"))
            except Exception:
                pass
            for form in lead_forms:
                match = _LEADING_FUNC_RE.match(form.strip())
                if match:
                    lead = match.group(1).lower()
                    _add_secondary(lead)
                    for alias_name in _FUNC_NAME_ALIASES.get(lead, ()):
                        _add_secondary(alias_name)
    elif isinstance(unwrapped, (exp.Binary, exp.DPipe, exp.Unary, exp.Predicate)):
        _add_secondary("?column?")
    elif isinstance(unwrapped, exp.Subquery):
        _add_secondary("?column?")
        sub_target: exp.Expression | None = unwrapped.this
        while isinstance(sub_target, exp.Subquery) and sub_target.this is not None:
            sub_target = sub_target.this
        while isinstance(sub_target, exp.SetOperation) and sub_target.this is not None:
            sub_target = sub_target.this
        if isinstance(sub_target, exp.Select) and len(sub_target.expressions) == 1:
            sub_proj = sub_target.expressions[0]
            if isinstance(sub_proj, exp.Alias) and sub_proj.alias:
                _add_secondary(sub_proj.alias)
            elif isinstance(sub_proj, exp.Column) and sub_proj.name:
                _add_secondary(sub_proj.name)
            else:
                _add_inner_secondary(sub_proj)

    return tuple(primary), tuple(candidates)


def _unaliased_expr_names(
    expr: exp.Expression,
    dialect: str | None = None,
) -> tuple[str, ...]:
    """Return normalized candidate output names generated for an unaliased expression."""
    _primary, all_names = _unaliased_expr_name_groups(expr, dialect)
    return all_names


def _correlation_target(scope: Scope) -> tuple[Scope | None, frozenset[int]]:
    """Return ``(target_scope, excluded_scope_ids)`` for correlating out of ``scope``.

    - Standard correlated scopes (scalar subqueries, LATERAL, UDTFs) and derived tables
      (DuckDB implicit lateral correlation) correlate to ``scope.parent``.
    - UNION branch scopes correlate to the enclosing correlation target of their UNION.
    - CTE scopes cannot correlate to their owning query's own FROM clause, so they skip
      ``scope.parent`` and inherit the owning scope's correlation target — returning ``None``
      for top-level CTEs (preserving isolation) and the outer enclosing scope for CTEs
      nested inside derived tables, LATERAL subqueries, or scalar subqueries.
    - All skipped intermediate scopes are included in ``excluded_scope_ids`` so outer
      unqualified resolution never re-enters the scope currently being summarized.
    """
    excluded: set[int] = {id(scope)}
    cur: Scope | None = scope
    while cur is not None:
        parent = cur.parent
        if parent is None:
            return None, frozenset()
        if cur.is_cte or cur.is_union:
            excluded.add(id(parent))
            cur = parent
            continue
        if cur.can_be_correlated or cur.is_derived_table:
            return parent, frozenset(excluded)
        return None, frozenset()
    return None, frozenset()


def _select_has_column_collapsing_join(select_expr: exp.Select) -> bool:
    """Return True if ``select_expr`` has a ``JOIN ... USING(...)`` or ``NATURAL JOIN``."""
    for join in select_expr.args.get("joins") or []:
        if join.args.get("using"):
            return True
        if str(join.args.get("method") or "").upper() == "NATURAL":
            return True
    return False


def _matches_wildcard_restricted_name(col_lower: str, wildcard_names: set[str]) -> bool:
    """Return True if ``col_lower`` matches a wildcard restricted column or an engine dedup suffix."""
    if col_lower in wildcard_names:
        return True
    cur = col_lower
    while True:
        match = _SINGLE_DEDUP_SUFFIX_RE.match(cur)
        if not match:
            return False
        cur = match.group("base")
        if cur in wildcard_names:
            return True


# ---------------------------------------------------------------------------
# Scope-aware lineage engine
# ---------------------------------------------------------------------------


def _has_leading_unary_plus(
    col: exp.Column,
    source_sql: str | None,
    dialect: str | None = None,
) -> bool:
    """Return True when a bare ``SELECT +col`` projection had a unary ``+`` stripped by SQLGlot."""
    if dialect == "duckdb" and (col.meta or {}).get("duckdb_parsed_uplus", 0) > 0:
        return True
    if not source_sql:
        return False
    parts = col.parts
    if not parts:
        return False
    start = (parts[0].meta or {}).get("start")
    if not isinstance(start, int) or start <= 0 or start > len(source_sql):
        return False
    prefix = source_sql[:start]
    if "+" not in prefix:
        return False
    j = start - 1
    while j >= 0 and prefix[j].isspace():
        j -= 1
    if j >= 0 and prefix[j] == "+":
        return True
    # Handle comments between unary `+` and the column (e.g. `+ /* note */ id`, `+ -- note\n id`).
    try:
        from sqlglot.dialects.dialect import Dialect
        from sqlglot.tokens import TokenType

        tokens = Dialect.get_or_raise(dialect).tokenize(prefix)
        return bool(tokens) and tokens[-1].token_type == TokenType.PLUS
    except Exception:
        return False


def _unary_plus_column_names(
    col: exp.Column,
    dialect: str | None,
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return ``(primary_names, all_names)`` for a ``SELECT +col`` projection."""
    primary: list[str] = []
    primary_seen: set[str] = set()
    candidates: list[str] = []
    seen: set[str] = set()

    def _add(name: str, *, is_primary: bool) -> None:
        norm = _normalize_sql_whitespace_outside_quotes(name)
        if norm:
            if is_primary and norm not in primary_seen:
                primary_seen.add(norm)
                primary.append(norm)
            if norm not in seen:
                seen.add(norm)
                candidates.append(norm)
        compact = _compact_identifier(name)
        if compact and compact not in seen:
            seen.add(compact)
            candidates.append(compact)

    render_nodes = [col]
    if any(getattr(ident, "quoted", False) for ident in col.find_all(exp.Identifier)):
        render_nodes.append(_strip_identifier_quotes(col))
    for rn in render_nodes:
        forms: list[str] = []
        if dialect:
            try:
                forms.append(rn.sql(dialect=dialect))
            except Exception:
                pass
        try:
            forms.append(rn.sql())
        except Exception:
            pass
        for form in forms:
            _add(f"+({form})", is_primary=True)
            _add(f"+{form}", is_primary=True)
    if col.name:
        _add(col.name, is_primary=False)
    return tuple(primary), tuple(candidates)


class _PiiAnalyzer:
    """Bottom-up scope lineage analyzer for restricted / PII column exposure."""

    def __init__(
        self,
        root_scope: Scope,
        pii_config: PiiConfig,
        table_rules: list[TableRule],
        *,
        dialect: str | None = None,
        source_sql: str | None = None,
    ) -> None:
        self._root_scope = root_scope
        self._pii_config = pii_config
        self._table_rules = table_rules
        self._dialect = dialect
        self._source_sql = source_sql
        self._has_parsed_uplus = bool(
            dialect == "duckdb"
            and (root_scope.expression.meta or {}).get("duckdb_parsed_with_meta")
        )
        self._scope_by_expr_id: dict[int, Scope] = {
            id(s.expression): s for s in root_scope.traverse()
        }
        # sqlglot binds recursive CTE self-references inside the CTE body to a synthetic
        # proxy Scope wrapping only the anchor SELECT; redirect those proxies to the
        # enclosing CTE Union Scope so fixed-point iteration sees aliases and all steps.
        self._recursive_proxy_to_cte: dict[int, Scope] = {}
        for s in root_scope.traverse():
            parent_cte = s.expression.parent
            if isinstance(parent_cte, exp.CTE) and parent_cte.alias:
                alias_lower = parent_cte.alias.lower()
                for src_key, src_val in s.sources.items():
                    if (
                        src_key.lower() == alias_lower
                        and isinstance(src_val, Scope)
                        and src_val is not s
                    ):
                        self._recursive_proxy_to_cte[id(src_val)] = s
        self._memo: dict[int, _ScopeSummary] = {}
        self._visiting: set[int] = set()
        self._in_progress_summary: dict[int, _ScopeSummary] = {}
        self._hit_cycle: set[int] = set()

    def _source_summary(
        self,
        node: exp.Expression,
        source: Scope,
    ) -> _ScopeSummary:
        summary = self._summarize_scope(source)
        # Apply consumer-side explicit column alias list (e.g. `FROM cte AS c(a, b)`)
        if node is not source.expression and node is not source.expression.parent:
            consumer_alias_cols = _explicit_alias_column_specs(node)
            if consumer_alias_cols:
                summary = _apply_alias_columns(summary, consumer_alias_cols)
        return summary

    def _whole_row_origins(
        self,
        node: exp.Expression,
        source: exp.Expression | Scope,
    ) -> list[_PiiOrigin]:
        """Return all restricted origins exposed when a whole source row is selected/serialized."""
        if isinstance(source, exp.Table):
            table_name = format_table_expr(source)
            if not table_name:
                return []
            restricted = _effective_restricted_columns(
                table_name, self._pii_config, self._table_rules
            )
            if not restricted:
                return []
            explicit_alias = (getattr(node, "alias", "") or "").strip() or None
            return [
                _PiiOrigin(table=table_name, column=canonical, alias=explicit_alias)
                for canonical in restricted.values()
            ]

        if isinstance(source, Scope):
            summary = self._source_summary(node, source)
            origins: list[_PiiOrigin] = list(summary.opaque_origins)
            for slot in _iter_all_summary_slots(summary):
                origins.extend(slot.direct_origins)
                origins.extend(_wildcards_to_direct_origins(slot.wildcard_origins))
            origins.extend(_wildcards_to_direct_origins(summary.wildcards))
            origins.extend(_wildcards_to_direct_origins(summary.opaque_wildcards))
            return _dedup_origins(origins)

        return []

    def _lookup_col_in_source(
        self,
        col_lower: str,
        node: exp.Expression,
        source: exp.Expression | Scope,
        *,
        col_raw: str | None = None,
        include_global: bool = True,
        allow_unaliased_fallback: bool = True,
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
            if not restricted:
                return []
            explicit_alias = (getattr(node, "alias", "") or "").strip() or None
            # Table-level explicit column aliases (e.g. `FROM users AS u(k, c)`):
            # column positions are unknown from the AST alone, so any aliased column name
            # could correspond to a restricted column of the base table.
            table_alias_cols = _explicit_alias_columns(node)
            if table_alias_cols and col_lower in {
                a.strip().lower() for a in table_alias_cols if a.strip()
            }:
                return [
                    _PiiOrigin(table=table_name, column=canonical, alias=explicit_alias)
                    for canonical in restricted.values()
                ]
            canonical = restricted.get(col_lower)
            if canonical is None:
                return []
            return [_PiiOrigin(table=table_name, column=canonical, alias=explicit_alias)]

        if isinstance(source, Scope):
            summary = self._source_summary(node, source)
            origins: list[_PiiOrigin] = []
            col_ascii = _ascii_lower(col_raw) if col_raw else col_lower
            col_variants_list: list[str] = list(_expr_name_variants(col_raw or col_lower))
            for v in _expr_name_variants(col_lower):
                if v not in col_variants_list:
                    col_variants_list.append(v)
            col_variants = tuple(col_variants_list)
            all_layouts = _summary_layouts(summary)
            all_slots = _iter_all_summary_slots(summary)
            explicit_slot_names = {s.output_name for s in all_slots if s.output_name}
            unrestricted_explicit_ascii: set[str] = set()
            restricted_explicit_ascii: set[str] = set()
            for s in all_slots:
                if s.is_wildcard:
                    continue
                s_raw = s.display_name if s.display_name is not None else s.output_name
                if not s_raw:
                    continue
                s_ascii = _ascii_lower(s_raw)
                if s.direct_origins or s.wildcard_origins:
                    restricted_explicit_ascii.add(s_ascii)
                else:
                    unrestricted_explicit_ascii.add(s_ascii)
            unrestricted_explicit_ascii.difference_update(restricted_explicit_ascii)
            matched_restricted_direct = False

            if col_ascii in restricted_explicit_ascii or (
                col_lower in summary.named_direct
                and col_ascii not in unrestricted_explicit_ascii
            ):
                origins.extend(summary.named_direct[col_lower])
                matched_restricted_direct = True
            else:
                # Primary generated expression names (direct SQL forms like `lower(email)`,
                # `COALESCE(email, "name")`, `('É' || email)`) take precedence over
                # unrestricted explicit aliases on exact ASCII-folded matches; quote-stripped
                # matching applies when no unrestricted explicit alias owns that exact name.
                col_unquoted = _unquote_expr_name(col_raw or col_lower)
                col_unquoted_lower = _unquote_expr_name(col_lower)
                for slot in all_slots:
                    if slot.is_wildcard or not slot.primary_generated_names:
                        continue
                    if not (slot.direct_origins or slot.wildcard_origins):
                        continue
                    prim_unquoted = {
                        _unquote_expr_name(pgn) for pgn in slot.primary_generated_names
                    }
                    if col_ascii in slot.primary_generated_names or (
                        col_ascii not in unrestricted_explicit_ascii
                        and (
                            col_lower in slot.primary_generated_names
                            or col_unquoted in prim_unquoted
                            or col_unquoted_lower in prim_unquoted
                        )
                    ):
                        origins.extend(slot.direct_origins)
                        if slot.wildcard_origins:
                            origins.extend(_wildcards_to_direct_origins(slot.wildcard_origins))
                        matched_restricted_direct = True
                        break
                # Secondary dialect-generated names (e.g. PG `"btrim"` for `TRIM(email)`) apply
                # only when no known unrestricted explicit alias owns that exact name.
                if (
                    not matched_restricted_direct
                    and col_ascii not in unrestricted_explicit_ascii
                ):
                    for variant in col_variants:
                        if variant in summary.generated_direct:
                            origins.extend(summary.generated_direct[variant])
                            matched_restricted_direct = True
                            break

            if not matched_restricted_direct and col_lower not in explicit_slot_names:
                # Match engine-deduplicated column names (`email:1`, `email_1`, `lower(email):1`,
                # `COALESCE(email, "name"):1`) against duplicated explicit columns or wildcard scopes.
                slot_name_counts: dict[str, int] = {}
                gen_name_counts: dict[str, int] = {}
                for layout in all_layouts:
                    l_slot_counts: dict[str, int] = {}
                    l_gen_counts: dict[str, int] = {}
                    for s in layout:
                        if s.output_name:
                            l_slot_counts[s.output_name] = (
                                l_slot_counts.get(s.output_name, 0) + 1
                            )
                        for gn in s.generated_names:
                            for variant in _expr_name_variants(gn):
                                l_gen_counts[variant] = l_gen_counts.get(variant, 0) + 1
                    for k, cnt in l_slot_counts.items():
                        if cnt > slot_name_counts.get(k, 0):
                            slot_name_counts[k] = cnt
                    for k, cnt in l_gen_counts.items():
                        if cnt > gen_name_counts.get(k, 0):
                            gen_name_counts[k] = cnt
                for named_key, named_origins in summary.named_direct.items():
                    if (summary.has_wildcard or slot_name_counts.get(named_key, 0) > 1) and (
                        _matches_wildcard_restricted_name(col_lower, {named_key})
                    ):
                        origins.extend(named_origins)
                for gen_key, gen_origins in summary.generated_direct.items():
                    if (summary.has_wildcard or gen_name_counts.get(gen_key, 0) > 1) and any(
                        _matches_wildcard_restricted_name(v, {gen_key}) for v in col_variants
                    ):
                        origins.extend(gen_origins)

            for slot in all_slots:
                if not slot.wildcard_origins:
                    continue
                if slot.output_name == col_lower:
                    origins.extend(_wildcards_to_direct_origins(slot.wildcard_origins))
                elif slot.generated_names:
                    slot_gen_variants = {
                        v for gn in slot.generated_names for v in _expr_name_variants(gn)
                    }
                    if any(v in slot_gen_variants for v in col_variants):
                        origins.extend(_wildcards_to_direct_origins(slot.wildcard_origins))

            for w in summary.wildcards:
                # Match either the renamed/unrenamed column name OR engine-deduplicated suffix
                for orig_col_lower, canonical in w.unexcluded_columns.items():
                    effective_name = w.renamed.get(orig_col_lower, orig_col_lower)
                    if _matches_wildcard_restricted_name(col_lower, {effective_name}):
                        origins.append(
                            _PiiOrigin(table=w.table, column=canonical, alias=w.alias)
                        )
            if summary.opaque_origins:
                origins.extend(summary.opaque_origins)
            if summary.opaque_wildcards:
                origins.extend(_wildcards_to_direct_origins(summary.opaque_wildcards))

            if (
                not origins
                and allow_unaliased_fallback
                and summary.unaliased_restricted_expr_origins
                and not _is_known_unrestricted_col(
                    col_lower, col_variants, summary, col_raw=col_raw
                )
            ):
                origins.extend(summary.unaliased_restricted_expr_origins)

            return _dedup_origins(origins)

        return []

    def _is_shadowed_by_known_scope(
        self,
        col_lower: str,
        selected: dict[str, tuple[exp.Expression, exp.Expression | Scope]],
    ) -> bool:
        """Return True if a non-wildcard CTE/derived-table source in ``selected`` explicitly outputs ``col_lower``."""
        for node, src in selected.values():
            if isinstance(src, Scope):
                summary = self._source_summary(node, src)
                if not summary.has_wildcard and all(
                    any(slot.output_name == col_lower for slot in layout)
                    for layout in _summary_layouts(summary)
                ):
                    return True
        return False

    def _resolve_column_origins(
        self,
        col: exp.Column,
        scope: Scope,
        *,
        _exclude_scope_ids: frozenset[int] = frozenset(),
    ) -> list[_PiiOrigin]:
        col_name = col.name.lower() if col.name else ""
        if not col_name:
            return []

        selected = {
            k: (node, src)
            for k, (node, src) in _safe_selected_sources(scope).items()
            if not (isinstance(src, Scope) and id(src) in _exclude_scope_ids)
        }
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
                    origins.extend(
                        self._lookup_col_in_source(col_name, node, src, col_raw=col.name)
                    )
                return _dedup_origins(origins)

            # Check schema-qualified whole-row reference (e.g. `SELECT main.users FROM main.users`)
            full_parts = [*qual_parts, col_name]
            whole_row_matches = [
                (node, src)
                for key, (node, src) in selected.items()
                if _source_matches_qualifier(key, node, src, full_parts)
            ]
            if whole_row_matches:
                origins = []
                for node, src in whole_row_matches:
                    origins.extend(self._whole_row_origins(node, src))
                return _dedup_origins(origins)

            # Correlated reference to an enclosing scope (scalar subquery, LATERAL,
            # DuckDB implicit lateral correlation in a FROM/JOIN derived table, or a CTE
            # nested inside one of those).
            corr_target, corr_excluded = _correlation_target(scope)
            if corr_target is not None:
                return self._resolve_column_origins(
                    col,
                    corr_target,
                    _exclude_scope_ids=_exclude_scope_ids | corr_excluded,
                )
            return []

        # Unqualified column or whole-row reference (e.g. `SELECT u FROM users u`, `TO_JSON(u)`)
        if not selected:
            # FROM-less correlated subquery, derived table, or nested CTE
            corr_target, corr_excluded = _correlation_target(scope)
            if corr_target is not None:
                return self._resolve_column_origins(
                    col,
                    corr_target,
                    _exclude_scope_ids=_exclude_scope_ids | corr_excluded,
                )
            return []

        local_origins: list[_PiiOrigin] = []

        # Whole-row reference matching a table name or alias in scope
        for key, (node, src) in selected.items():
            if _source_matches_qualifier(key, node, src, [col_name]):
                local_origins.extend(self._whole_row_origins(node, src))

        if len(selected) == 1:
            _key, (node, src) = next(iter(selected.items()))
            local_origins.extend(
                self._lookup_col_in_source(col_name, node, src, col_raw=col.name)
            )
        else:
            # Multi-table JOIN with unqualified column:
            # First prefer sources with table-specific or CTE-tracked restricted column matches;
            # otherwise fall back conservatively to all sources (including global "*").
            specific_origins: list[_PiiOrigin] = []
            for node, src in selected.values():
                specific_origins.extend(
                    self._lookup_col_in_source(
                        col_name,
                        node,
                        src,
                        col_raw=col.name,
                        include_global=False,
                        allow_unaliased_fallback=False,
                    )
                )
            if specific_origins:
                local_origins.extend(specific_origins)
            else:
                for node, src in selected.values():
                    local_origins.extend(
                        self._lookup_col_in_source(
                            col_name,
                            node,
                            src,
                            col_raw=col.name,
                            include_global=True,
                            allow_unaliased_fallback=False,
                        )
                    )
            if not local_origins:
                col_variants = _expr_name_variants(col.name or col_name)
                known_unrestricted_somewhere = any(
                    isinstance(src, Scope)
                    and _is_known_unrestricted_col(
                        col_name,
                        col_variants,
                        self._source_summary(node, src),
                        col_raw=col.name,
                    )
                    for node, src in selected.values()
                )
                if not known_unrestricted_somewhere:
                    for node, src in selected.values():
                        if isinstance(src, Scope):
                            summary = self._source_summary(node, src)
                            if summary.unaliased_restricted_expr_origins:
                                local_origins.extend(summary.unaliased_restricted_expr_origins)

        local_origins = _dedup_origins(local_origins)
        if local_origins:
            return local_origins

        # Inside a correlated subquery, implicit-lateral derived table, or nested CTE,
        # an unqualified column that isn't known to be shadowed by an inner non-wildcard
        # scope may resolve to an enclosing outer scope source.
        corr_target, corr_excluded = _correlation_target(scope)
        if corr_target is not None and not self._is_shadowed_by_known_scope(col_name, selected):
            return self._resolve_column_origins(
                col,
                corr_target,
                _exclude_scope_ids=_exclude_scope_ids | corr_excluded,
            )

        return []

    def _collect_dynamic_columns_origins(
        self,
        scope: Scope,
    ) -> tuple[list[_PiiOrigin], list[_WildcardOrigin]]:
        """Collect all restricted origins in ``scope`` reachable by DuckDB ``COLUMNS(...)``."""
        selected = _safe_selected_sources(scope)
        direct: list[_PiiOrigin] = []
        wildcards: list[_WildcardOrigin] = []

        for node, src in selected.values():
            if isinstance(src, exp.Table):
                table_name = format_table_expr(src)
                if not table_name:
                    continue
                restricted = _effective_restricted_columns(
                    table_name, self._pii_config, self._table_rules
                )
                if restricted:
                    explicit_alias = (getattr(node, "alias", "") or "").strip() or None
                    wildcards.append(
                        _WildcardOrigin(
                            table=table_name,
                            alias=explicit_alias,
                            unexcluded_columns=restricted,
                        )
                    )
            elif isinstance(src, Scope):
                summary = self._source_summary(node, src)
                direct.extend(summary.opaque_origins)
                for slot in _iter_all_summary_slots(summary):
                    direct.extend(slot.direct_origins)
                    wildcards.extend(slot.wildcard_origins)
                wildcards.extend(summary.wildcards)
                wildcards.extend(summary.opaque_wildcards)

        return _dedup_origins(direct), _merge_wildcards(wildcards)

    def _collect_expr_origins(
        self,
        expr: exp.Expression,
        scope: Scope,
    ) -> tuple[list[_PiiOrigin], list[_WildcardOrigin], bool]:
        """Collect direct origins, wildcard origins, and dynamic-COLUMNS flag for ``expr``."""
        cols, subqueries, has_dynamic_columns = _iter_shallow_columns_and_subqueries(expr)
        direct: list[_PiiOrigin] = []
        wildcards: list[_WildcardOrigin] = []

        for col in cols:
            direct.extend(self._resolve_column_origins(col, scope))

        for sub_q in subqueries:
            child_scope = self._scope_by_expr_id.get(id(sub_q))
            if child_scope is None:
                continue
            sub_summary = self._summarize_scope(child_scope)
            direct.extend(sub_summary.opaque_origins)
            for slot in _iter_all_summary_slots(sub_summary):
                direct.extend(slot.direct_origins)
                wildcards.extend(slot.wildcard_origins)
            wildcards.extend(sub_summary.wildcards)
            wildcards.extend(sub_summary.opaque_wildcards)

        if has_dynamic_columns:
            dyn_direct, dyn_wcs = self._collect_dynamic_columns_origins(scope)
            direct.extend(dyn_direct)
            wildcards.extend(dyn_wcs)

        return _dedup_origins(direct), _merge_wildcards(wildcards), has_dynamic_columns

    def _expand_star_into_slots(
        self,
        star: exp.Star,
        target_sources: list[tuple[str, exp.Expression, exp.Expression | Scope]],
        scope: Scope,
        *,
        saw_unknown_wildcard: bool,
        next_ordinal: int,
        collapse_join_columns: bool = False,
        layout_choice: dict[tuple[int, int], int] | None = None,
    ) -> tuple[list[_OutputSlot], bool, int, bool, list[_PiiOrigin]]:
        """Expand ``*`` or ``t.*`` across ``target_sources``, honoring EXCLUDE/EXCEPT/REPLACE/RENAME.

        Returns ``(emitted_slots, has_unknown_wc, next_ordinal, taints_all, opaque_origins)``.
        """
        (
            unqualified_except,
            qualified_except,
            replace_targets,
            replace_aliases,
            unqualified_rename,
            qualified_rename,
        ) = _star_modifiers(star)

        emitted_slots: list[_OutputSlot] = []
        has_unknown_wc = saw_unknown_wildcard or collapse_join_columns
        ordinal = next_ordinal
        taints_all = False
        propagated_opaque_origins: list[_PiiOrigin] = []

        if not target_sources:
            has_unknown_wc = True
            emitted_slots.append(
                _OutputSlot(
                    ordinal=ordinal,
                    has_exact_ordinal=False,
                    output_name=None,
                    display_name="*",
                    is_wildcard=True,
                    fixed_width=False,
                )
            )
            ordinal += 1

        for source_key, node, src in target_sources:
            source_excluded = set(unqualified_except) | replace_targets
            for q_parts, q_col in qualified_except:
                if _source_matches_qualifier(source_key, node, src, q_parts):
                    source_excluded.add(q_col)

            source_rename = dict(unqualified_rename)
            for q_parts, q_col, dst_col in qualified_rename:
                if _source_matches_qualifier(source_key, node, src, q_parts):
                    source_rename[q_col] = dst_col

            if isinstance(src, exp.Table):
                has_unknown_wc = True
                table_name = format_table_expr(src)
                table_alias_cols = _explicit_alias_columns(node)
                restricted = (
                    _effective_restricted_columns(
                        table_name, self._pii_config, self._table_rules
                    )
                    if table_name
                    else {}
                )
                # When a base table has an explicit column alias list (e.g.
                # `users AS u(email, contact)`), columns are renamed positionally, so
                # EXCLUDE/EXCEPT cannot prove the original restricted column was excluded.
                if table_alias_cols:
                    remaining = dict(restricted)
                else:
                    remaining = {
                        col_l: col_c
                        for col_l, col_c in restricted.items()
                        if col_l not in source_excluded
                    }
                if remaining:
                    explicit_alias = (getattr(node, "alias", "") or "").strip() or None
                    if table_alias_cols:
                        # Table column alias list renames positions opaquely (e.g. `users AS u(k, c)`).
                        alias_origins = [
                            _PiiOrigin(table=table_name, column=col_c, alias=explicit_alias)
                            for col_c in remaining.values()
                        ]
                        for raw_alias in table_alias_cols:
                            alias_clean = raw_alias.strip()
                            alias_lower = alias_clean.lower()
                            if not alias_lower or alias_lower in source_excluded:
                                continue
                            new_name = source_rename.get(alias_lower, alias_lower)
                            emitted_slots.append(
                                _OutputSlot(
                                    ordinal=ordinal,
                                    has_exact_ordinal=False,
                                    output_name=new_name,
                                    display_name=new_name,
                                    direct_origins=list(alias_origins),
                                    is_wildcard=False,
                                    fixed_width=False,
                                )
                            )
                            ordinal += 1
                    renamed = {
                        col_l: source_rename[col_l]
                        for col_l in remaining
                        if col_l in source_rename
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
                            fixed_width=False,
                        )
                    )
                    ordinal += 1
                else:
                    # Always emit an unknown-width wildcard marker even when the table has
                    # no remaining restricted columns (e.g. `a.*`), so earlier projections
                    # never compute bogus right-anchored offsets across it.
                    emitted_slots.append(
                        _OutputSlot(
                            ordinal=ordinal,
                            has_exact_ordinal=False,
                            output_name=None,
                            display_name="*",
                            is_wildcard=True,
                            fixed_width=False,
                        )
                    )
                    ordinal += 1
            elif isinstance(src, Scope):
                child_summary = self._source_summary(node, src)
                if child_summary.taints_all_outputs:
                    taints_all = True
                if (
                    layout_choice is not None
                    and child_summary.possible_layouts is not None
                    and (id(src), len(child_summary.possible_layouts)) in layout_choice
                ):
                    source_child_slots = child_summary.possible_layouts[
                        layout_choice[(id(src), len(child_summary.possible_layouts))]
                    ]
                else:
                    source_child_slots = child_summary.slots
                child_opaque_direct = _dedup_origins(
                    [
                        *child_summary.opaque_origins,
                        *(
                            orig
                            for s in source_child_slots
                            if s.is_wildcard
                            for orig in s.direct_origins
                        ),
                    ]
                )
                if child_opaque_direct:
                    propagated_opaque_origins.extend(child_opaque_direct)
                if not child_summary.has_wildcard:
                    # Child scope has fully known explicit slots -> expand each slot cleanly!
                    for child_slot in source_child_slots:
                        out_name = child_slot.output_name
                        if out_name and out_name in source_excluded:
                            continue
                        if out_name is None and source_excluded:
                            # EXCLUDE/REPLACE may remove an unnamed/generated column at
                            # runtime, shifting all subsequent positional slots.
                            has_unknown_wc = True
                        new_name = source_rename.get(out_name, out_name) if out_name else None
                        new_display = (
                            new_name
                            if (out_name and out_name in source_rename)
                            else child_slot.display_name
                        )
                        emitted_slots.append(
                            _OutputSlot(
                                ordinal=ordinal,
                                has_exact_ordinal=(
                                    (not has_unknown_wc) and child_slot.has_exact_ordinal
                                ),
                                output_name=new_name,
                                display_name=new_display,
                                direct_origins=list(child_slot.direct_origins),
                                wildcard_origins=list(child_slot.wildcard_origins),
                                is_wildcard=False,
                                fixed_width=(
                                    (not collapse_join_columns)
                                    and child_slot.fixed_width
                                    and not (out_name is None and source_excluded)
                                ),
                                generated_names=child_slot.generated_names,
                                quoted=(
                                    False
                                    if (out_name and out_name in source_rename)
                                    else child_slot.quoted
                                ),
                                primary_generated_names=child_slot.primary_generated_names,
                                has_ambiguous_unaliased_name=(
                                    child_slot.has_ambiguous_unaliased_name
                                ),
                            )
                        )
                        ordinal += 1
                if child_summary.has_wildcard:
                    # Identify exact leading and trailing fixed-width slots so positional
                    # offsets (such as trailing `LOWER(email)` after `*`) survive `SELECT * FROM (...)`.
                    leading_slots = [
                        s
                        for s in source_child_slots
                        if s.has_exact_ordinal and s.fixed_width and not s.is_wildcard
                    ]
                    trailing_slots = [
                        s
                        for s in source_child_slots
                        if s.from_end_offset is not None and s.fixed_width and not s.is_wildcard
                    ]
                    covered_names: set[str] = set()

                    for child_slot in leading_slots:
                        out_name = child_slot.output_name
                        if out_name:
                            covered_names.add(out_name)
                        covered_names.update(child_slot.generated_names)
                        if out_name and out_name in source_excluded:
                            continue
                        if out_name is None and source_excluded:
                            # An unnamed slot (e.g. from an earlier wildcard in a positional
                            # UNION) may be removed by `EXCLUDE (col)` at runtime, shifting
                            # all following slots left.
                            has_unknown_wc = True
                        new_name = source_rename.get(out_name, out_name) if out_name else None
                        new_display = (
                            new_name
                            if (out_name and out_name in source_rename)
                            else child_slot.display_name
                        )
                        emitted_slots.append(
                            _OutputSlot(
                                ordinal=ordinal,
                                has_exact_ordinal=not has_unknown_wc,
                                output_name=new_name,
                                display_name=new_display,
                                direct_origins=list(child_slot.direct_origins),
                                wildcard_origins=list(child_slot.wildcard_origins),
                                is_wildcard=False,
                                fixed_width=(
                                    (not collapse_join_columns)
                                    and not (out_name is None and source_excluded)
                                ),
                                generated_names=child_slot.generated_names,
                                quoted=(
                                    False
                                    if (out_name and out_name in source_rename)
                                    else child_slot.quoted
                                ),
                                primary_generated_names=child_slot.primary_generated_names,
                                has_ambiguous_unaliased_name=(
                                    child_slot.has_ambiguous_unaliased_name
                                ),
                            )
                        )
                        ordinal += 1

                    has_unknown_wc = True

                    for child_slot in trailing_slots:
                        if child_slot.output_name:
                            covered_names.add(child_slot.output_name)
                        covered_names.update(child_slot.generated_names)

                    # Propagate middle (non-leading, non-trailing) non-wildcard slots as single
                    # slots so all generated_names for one expression stay grouped together.
                    leading_ids = {id(s) for s in leading_slots}
                    trailing_ids = {id(s) for s in trailing_slots}
                    for child_slot in source_child_slots:
                        if (
                            child_slot.is_wildcard
                            or id(child_slot) in leading_ids
                            or id(child_slot) in trailing_ids
                        ):
                            continue
                        if child_slot.output_name:
                            covered_names.add(child_slot.output_name)
                        covered_names.update(child_slot.generated_names)
                        if not child_slot.direct_origins and not child_slot.wildcard_origins:
                            continue
                        out_name = child_slot.output_name
                        if out_name and out_name in source_excluded:
                            continue
                        new_name = source_rename.get(out_name, out_name) if out_name else None
                        new_display = (
                            new_name
                            if (out_name and out_name in source_rename)
                            else child_slot.display_name
                        )
                        emitted_slots.append(
                            _OutputSlot(
                                ordinal=ordinal,
                                has_exact_ordinal=False,
                                output_name=new_name,
                                display_name=new_display,
                                direct_origins=list(child_slot.direct_origins),
                                wildcard_origins=list(child_slot.wildcard_origins),
                                is_wildcard=False,
                                fixed_width=False,
                                is_dynamic_columns=child_slot.is_dynamic_columns,
                                generated_names=child_slot.generated_names,
                                quoted=(
                                    False
                                    if (out_name and out_name in source_rename)
                                    else child_slot.quoted
                                ),
                                primary_generated_names=child_slot.primary_generated_names,
                                has_ambiguous_unaliased_name=(
                                    child_slot.has_ambiguous_unaliased_name
                                ),
                            )
                        )
                        ordinal += 1

                    # Propagate any remaining named direct columns (e.g. post-wildcard explicit aliases)
                    for out_name, origins in child_summary.named_direct.items():
                        if out_name in covered_names or out_name in source_excluded:
                            continue
                        new_name = source_rename.get(out_name, out_name)
                        emitted_slots.append(
                            _OutputSlot(
                                ordinal=ordinal,
                                has_exact_ordinal=False,
                                output_name=new_name,
                                display_name=new_name,
                                direct_origins=list(origins),
                                is_wildcard=False,
                                fixed_width=False,
                            )
                        )
                        ordinal += 1

                    # Propagate wildcards from child (filtering excluded/replaced columns)
                    propagated_wcs: list[_WildcardOrigin] = []
                    for wc in _merge_wildcards(
                        [*child_summary.wildcards, *child_summary.opaque_wildcards]
                    ):
                        filtered = _filter_wildcard_origin(
                            wc,
                            excluded_output_names=source_excluded,
                            rename_map=source_rename,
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
                                direct_origins=list(child_opaque_direct),
                                wildcard_origins=propagated_wcs,
                                is_wildcard=True,
                                fixed_width=False,
                                is_dynamic_columns=(
                                    child_summary.has_unpositioned_taint
                                    or bool(child_opaque_direct)
                                ),
                            )
                        )
                        ordinal += 1
                    else:
                        # Always record an unknown-width marker so neither preceding nor
                        # following expressions compute invalid positional offsets.
                        emitted_slots.append(
                            _OutputSlot(
                                ordinal=ordinal,
                                has_exact_ordinal=False,
                                output_name=None,
                                display_name="*",
                                direct_origins=list(child_opaque_direct),
                                is_wildcard=True,
                                fixed_width=False,
                                is_dynamic_columns=(
                                    child_summary.has_unpositioned_taint
                                    or bool(child_opaque_direct)
                                ),
                            )
                        )
                        ordinal += 1

                    # Propagate trailing fixed-width slots (preserving right-anchored offsets)
                    for child_slot in trailing_slots:
                        out_name = child_slot.output_name
                        if out_name and out_name in source_excluded:
                            continue
                        new_name = source_rename.get(out_name, out_name) if out_name else None
                        new_display = (
                            new_name
                            if (out_name and out_name in source_rename)
                            else child_slot.display_name
                        )
                        emitted_slots.append(
                            _OutputSlot(
                                ordinal=ordinal,
                                has_exact_ordinal=False,
                                output_name=new_name,
                                display_name=new_display,
                                direct_origins=list(child_slot.direct_origins),
                                wildcard_origins=list(child_slot.wildcard_origins),
                                is_wildcard=False,
                                fixed_width=(
                                    (not collapse_join_columns)
                                    and not (out_name is None and source_excluded)
                                ),
                                generated_names=child_slot.generated_names,
                                quoted=(
                                    False
                                    if (out_name and out_name in source_rename)
                                    else child_slot.quoted
                                ),
                                primary_generated_names=child_slot.primary_generated_names,
                                has_ambiguous_unaliased_name=(
                                    child_slot.has_ambiguous_unaliased_name
                                ),
                            )
                        )
                        ordinal += 1
            else:
                has_unknown_wc = True
                emitted_slots.append(
                    _OutputSlot(
                        ordinal=ordinal,
                        has_exact_ordinal=False,
                        output_name=None,
                        display_name="*",
                        is_wildcard=True,
                        fixed_width=False,
                    )
                )
                ordinal += 1

        # Evaluate any `SELECT * REPLACE (<expr> AS <col>)` expressions for PII references
        for rep_alias in replace_aliases:
            rep_direct, rep_wcs, _rep_dyn = self._collect_expr_origins(rep_alias.this, scope)
            if rep_direct or rep_wcs:
                rep_alias_node = rep_alias.args.get("alias")
                rep_quoted = bool(getattr(rep_alias_node, "quoted", False))
                rep_name = rep_alias.alias if rep_quoted else rep_alias.alias.strip()
                emitted_slots.append(
                    _OutputSlot(
                        ordinal=ordinal,
                        has_exact_ordinal=False,
                        output_name=rep_name.lower(),
                        display_name=rep_name,
                        direct_origins=rep_direct,
                        wildcard_origins=rep_wcs,
                        is_wildcard=False,
                        fixed_width=False,
                        quoted=rep_quoted,
                    )
                )
                ordinal += 1

        return (
            emitted_slots,
            has_unknown_wc,
            ordinal,
            taints_all,
            _dedup_origins(propagated_opaque_origins),
        )

    def _summarize_select(self, scope: Scope) -> _ScopeSummary:
        expr = scope.expression
        assert isinstance(expr, exp.Select)
        selected = _safe_selected_sources(scope)

        collapse_join_cols = _select_has_column_collapsing_join(expr)

        # Collect any star-expanded child scopes that carry multiple possible BY NAME layouts.
        varying_sources: list[tuple[tuple[int, int], int]] = []
        seen_varying_keys: set[tuple[int, int]] = set()
        seen_varying_src_ids: set[int] = set()
        for proj in expr.expressions:
            if isinstance(proj, exp.Star):
                targets = [(key, node, src) for key, (node, src) in selected.items()]
            elif isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star):
                qual_parts = _column_qualifier_parts(proj)
                targets = [
                    (key, node, src)
                    for key, (node, src) in selected.items()
                    if qual_parts and _source_matches_qualifier(key, node, src, qual_parts)
                ]
            else:
                continue
            for _key, node, src in targets:
                if isinstance(src, Scope):
                    child_summary = self._source_summary(node, src)
                    if (
                        child_summary.possible_layouts is not None
                        and len(child_summary.possible_layouts) > 1
                    ):
                        v_key = (id(src), len(child_summary.possible_layouts))
                        if v_key not in seen_varying_keys:
                            seen_varying_keys.add(v_key)
                            seen_varying_src_ids.add(id(src))
                            varying_sources.append((v_key, len(child_summary.possible_layouts)))

        def _build_select_slots(
            *, layout_choice: dict[tuple[int, int], int] | None
        ) -> tuple[list[_OutputSlot], bool, bool, list[_PiiOrigin]]:
            built_slots: list[_OutputSlot] = []
            local_unknown_wc = False
            local_taints_all = False
            local_opaque_origins: list[_PiiOrigin] = []
            local_ordinal = 0

            for proj_idx, proj in enumerate(expr.expressions):
                if isinstance(proj, exp.Star):
                    star_targets = [(key, node, src) for key, (node, src) in selected.items()]
                    (
                        star_slots,
                        local_unknown_wc,
                        local_ordinal,
                        star_taints_all,
                        star_opaque,
                    ) = self._expand_star_into_slots(
                        proj,
                        star_targets,
                        scope,
                        saw_unknown_wildcard=local_unknown_wc,
                        next_ordinal=local_ordinal,
                        collapse_join_columns=collapse_join_cols,
                        layout_choice=layout_choice,
                    )
                    local_taints_all = local_taints_all or star_taints_all
                    if star_opaque:
                        local_opaque_origins.extend(star_opaque)
                    built_slots.extend(star_slots)
                    continue

                if isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star):
                    qual_parts = _column_qualifier_parts(proj)
                    matched_sources = [
                        (key, node, src)
                        for key, (node, src) in selected.items()
                        if qual_parts and _source_matches_qualifier(key, node, src, qual_parts)
                    ]
                    (
                        star_slots,
                        local_unknown_wc,
                        local_ordinal,
                        star_taints_all,
                        star_opaque,
                    ) = self._expand_star_into_slots(
                        proj.this,
                        matched_sources,
                        scope,
                        saw_unknown_wildcard=local_unknown_wc,
                        next_ordinal=local_ordinal,
                        layout_choice=layout_choice,
                    )
                    local_taints_all = local_taints_all or star_taints_all
                    if star_opaque:
                        local_opaque_origins.extend(star_opaque)
                    built_slots.extend(star_slots)
                    continue

                # Regular projection expression
                has_ambiguous_name = False
                if isinstance(proj, exp.Alias) and proj.alias:
                    alias_node = proj.args.get("alias")
                    is_quoted = bool(getattr(alias_node, "quoted", False))
                    display_name: str | None = (
                        proj.alias if is_quoted else proj.alias.strip(" \t\n\r\f\v")
                    )
                    output_name: str | None = display_name.lower() if display_name else None
                    target_expr = proj.this
                    primary_generated_names: tuple[str, ...] = ()
                    generated_names: tuple[str, ...] = ()
                elif isinstance(proj, exp.Column) and proj.name:
                    if _has_leading_unary_plus(proj, self._source_sql, self._dialect):
                        is_quoted = False
                        display_name = None
                        output_name = None
                        target_expr = proj
                        if self._dialect == "duckdb" and self._source_sql:
                            ambig_flag_col: list[bool] = []
                            primary_generated_names, generated_names = _unaliased_expr_name_groups(
                                target_expr,
                                self._dialect,
                                source_sql=self._source_sql,
                                ambiguous_out=ambig_flag_col,
                                use_parsed_uplus=self._has_parsed_uplus,
                            )
                            has_ambiguous_name = bool(ambig_flag_col)
                        else:
                            primary_generated_names, generated_names = _unary_plus_column_names(
                                proj, self._dialect
                            )
                    else:
                        is_quoted = bool(getattr(proj.this, "quoted", False))
                        display_name = proj.name if is_quoted else proj.name.strip(" \t\n\r\f\v")
                        output_name = display_name.lower() if display_name else None
                        target_expr = proj
                        primary_generated_names = ()
                        generated_names = ()
                else:
                    is_quoted = False
                    display_name = None
                    output_name = None
                    target_expr = proj
                    proj_tokens = (
                        _projection_source_tokens(
                            expr, proj_idx, self._source_sql, self._dialect
                        )
                        if self._source_sql
                        and (
                            _node_source_span(target_expr) == (None, None)
                            or (
                                self._dialect == "duckdb"
                                and ("+" in self._source_sql or "_" in self._source_sql)
                            )
                        )
                        else None
                    )
                    ambig_flag: list[bool] = []
                    primary_generated_names, generated_names = _unaliased_expr_name_groups(
                        target_expr,
                        self._dialect,
                        source_sql=self._source_sql,
                        proj_tokens=proj_tokens,
                        ambiguous_out=ambig_flag,
                        use_parsed_uplus=self._has_parsed_uplus,
                    )
                    has_ambiguous_name = bool(ambig_flag)

                direct_origins, expr_wildcards, has_dyn_cols = self._collect_expr_origins(
                    target_expr, scope
                )
                if has_dyn_cols:
                    local_unknown_wc = True
                built_slots.append(
                    _OutputSlot(
                        ordinal=local_ordinal,
                        has_exact_ordinal=(not local_unknown_wc) and (not has_dyn_cols),
                        output_name=output_name,
                        display_name=display_name,
                        direct_origins=direct_origins,
                        wildcard_origins=expr_wildcards,
                        is_wildcard=False,
                        fixed_width=not has_dyn_cols,
                        is_dynamic_columns=has_dyn_cols,
                        generated_names=generated_names,
                        quoted=is_quoted,
                        primary_generated_names=primary_generated_names,
                        has_ambiguous_unaliased_name=has_ambiguous_name,
                    )
                )
                local_ordinal += 1

            # Compute right-anchored negative offsets (`from_end_offset`) for trailing
            # fixed-width slots after any unknown-width wildcard.
            right_offset = -1
            for slot in reversed(built_slots):
                if not slot.fixed_width or slot.is_wildcard:
                    break
                if not slot.has_exact_ordinal:
                    slot.from_end_offset = right_offset
                right_offset -= 1

            return (
                built_slots,
                local_unknown_wc,
                local_taints_all,
                _dedup_origins(local_opaque_origins),
            )

        built_layouts: list[list[_OutputSlot]] = []
        saw_unknown_wc = False
        taints_all = False
        opaque_origins: list[_PiiOrigin] = []
        opaque_wildcards: list[_WildcardOrigin] = []

        if not varying_sources:
            single_slots, saw_unknown_wc, taints_all, single_opaque = _build_select_slots(
                layout_choice=None
            )
            built_layouts.append(single_slots)
            if single_opaque:
                opaque_origins = _dedup_origins([*opaque_origins, *single_opaque])
        else:
            overflowed = False
            max_combo_steps = _MAX_BY_NAME_LAYOUTS * 4
            for combos_checked, combo in enumerate(
                itertools.product(*(range(cnt) for _vkey, cnt in varying_sources)),
                start=1,
            ):
                if combos_checked > max_combo_steps:
                    overflowed = True
                    break
                choice = {
                    vkey: idx for (vkey, _cnt), idx in zip(varying_sources, combo, strict=True)
                }
                layout_slots, l_wc, l_taints, l_opaque = _build_select_slots(layout_choice=choice)
                saw_unknown_wc = saw_unknown_wc or l_wc
                taints_all = taints_all or l_taints
                if l_opaque:
                    opaque_origins = _dedup_origins([*opaque_origins, *l_opaque])
                built_layouts.append(layout_slots)
                if len(built_layouts) > _MAX_BY_NAME_LAYOUTS:
                    built_layouts = _dedup_layouts(built_layouts)
                    if len(built_layouts) > _MAX_BY_NAME_LAYOUTS:
                        overflowed = True
                        break
            built_layouts = _dedup_layouts(built_layouts)
            if overflowed or len(built_layouts) > _MAX_BY_NAME_LAYOUTS:
                all_select_direct: list[_PiiOrigin] = list(opaque_origins)
                all_select_wcs: list[_WildcardOrigin] = list(opaque_wildcards)
                for layout in built_layouts:
                    for s in layout:
                        all_select_direct.extend(s.direct_origins)
                        all_select_wcs.extend(s.wildcard_origins)
                for node, src in selected.values():
                    if isinstance(src, Scope) and id(src) in seen_varying_src_ids:
                        cs = self._source_summary(node, src)
                        all_select_direct.extend(cs.opaque_origins)
                        all_select_wcs.extend(cs.wildcards)
                        all_select_wcs.extend(cs.opaque_wildcards)
                        for s in _iter_all_summary_slots(cs):
                            all_select_direct.extend(s.direct_origins)
                            all_select_wcs.extend(s.wildcard_origins)
                all_select_direct = _dedup_origins(all_select_direct)
                all_select_wcs = _merge_wildcards(all_select_wcs)
                if overflowed:
                    # Partial product enumeration leaves earlier varying sources fixed at
                    # index 0; fail closed across the entire output instead of trusting
                    # a prefix derived from unvisited combinations.
                    collapsed = [
                        _OutputSlot(
                            ordinal=0,
                            has_exact_ordinal=False,
                            output_name=None,
                            display_name="*",
                            direct_origins=list(all_select_direct),
                            wildcard_origins=list(all_select_wcs),
                            is_wildcard=True,
                            fixed_width=False,
                            is_dynamic_columns=bool(all_select_direct or all_select_wcs),
                        )
                    ]
                    ov_direct, ov_wcs = all_select_direct, all_select_wcs
                    ov_taints = bool(all_select_direct or all_select_wcs)
                else:
                    collapsed, ov_direct, ov_wcs, ov_taints = _collapse_overflow_layouts(
                        built_layouts
                    )
                    ov_direct = _dedup_origins([*ov_direct, *all_select_direct])
                    ov_wcs = _merge_wildcards([*ov_wcs, *all_select_wcs])
                built_layouts = [collapsed]
                saw_unknown_wc = True
                opaque_origins = _dedup_origins([*opaque_origins, *ov_direct])
                opaque_wildcards = _merge_wildcards([*opaque_wildcards, *ov_wcs])
                taints_all = taints_all or ov_taints or bool(ov_direct or ov_wcs)

        slots = built_layouts[0]
        select_possible_layouts = built_layouts if len(built_layouts) > 1 else None
        wildcards: list[_WildcardOrigin] = []
        unpositioned_spans: list[tuple[int, int]] = []

        for layout in built_layouts:
            left_fixed_prefix = 0
            for slot in layout:
                if slot.fixed_width and not slot.is_wildcard and slot.has_exact_ordinal:
                    left_fixed_prefix += 1
                else:
                    break
            right_fixed_suffix = 0
            for slot in reversed(layout):
                if slot.fixed_width and not slot.is_wildcard:
                    right_fixed_suffix += 1
                else:
                    break
            for slot in layout:
                if slot.wildcard_origins:
                    wildcards.extend(slot.wildcard_origins)
                is_tainted = bool(slot.direct_origins or slot.wildcard_origins)
                if not is_tainted:
                    continue
                if slot.is_dynamic_columns or (
                    not slot.is_wildcard
                    and not slot.has_exact_ordinal
                    and slot.from_end_offset is None
                    and not slot.output_name
                ):
                    span = (left_fixed_prefix, right_fixed_suffix)
                    if span not in unpositioned_spans:
                        unpositioned_spans.append(span)

        (
            named_direct,
            generated_direct,
            known_unrestricted_explicit,
            known_unrestricted_generated,
            unaliased_restricted_expr_origins,
        ) = _build_scope_slot_indices_from_layouts(built_layouts)

        summary = _ScopeSummary(
            slots=slots,
            named_direct=named_direct,
            generated_direct=generated_direct,
            known_unrestricted_explicit=known_unrestricted_explicit,
            known_unrestricted_generated=known_unrestricted_generated,
            unaliased_restricted_expr_origins=unaliased_restricted_expr_origins,
            wildcards=_merge_wildcards(wildcards),
            has_wildcard=saw_unknown_wc,
            opaque_origins=opaque_origins,
            opaque_wildcards=opaque_wildcards,
            taints_all_outputs=taints_all,
            unpositioned_spans=unpositioned_spans,
            has_unpositioned_taint=bool(unpositioned_spans),
            possible_layouts=select_possible_layouts,
        )
        alias_cols = _explicit_alias_column_specs(expr.parent)
        if alias_cols:
            summary = _apply_alias_columns(summary, alias_cols)
        return summary

    def _summarize_setop(self, scope: Scope) -> _ScopeSummary:
        expr = scope.expression
        assert isinstance(expr, exp.SetOperation)
        by_name = bool(expr.args.get("by_name"))

        if by_name and isinstance(expr, exp.Union):
            def _collect_by_name_branch_scopes(cur_scope: Scope) -> list[Scope]:
                cur_expr = cur_scope.expression
                if (
                    isinstance(cur_expr, exp.Union)
                    and bool(cur_expr.args.get("by_name"))
                    and cur_scope.union_scopes
                ):
                    collected: list[Scope] = []
                    for child in cur_scope.union_scopes:
                        collected.extend(_collect_by_name_branch_scopes(child))
                    return collected
                return [cur_scope]

            branches = [
                self._summarize_scope(child)
                for child in _collect_by_name_branch_scopes(scope)
            ]
        else:
            branches = [self._summarize_scope(child) for child in scope.union_scopes]

        if not branches:
            return _ScopeSummary()
        if len(branches) == 1:
            return branches[0]

        left, right = branches[0], branches[1]
        any_wc = any(b.has_wildcard for b in branches)
        merged_wildcards = _merge_wildcards(
            [w for b in branches for w in (*b.wildcards, *b.opaque_wildcards)]
        )
        opaque_origins = _dedup_origins([o for b in branches for o in b.opaque_origins])
        opaque_wildcards = _merge_wildcards([w for b in branches for w in b.opaque_wildcards])
        taints_all = any(b.taints_all_outputs for b in branches)
        result_layouts: list[list[_OutputSlot]] = []

        if by_name:
            # Align by output column name (DuckDB UNION BY NAME), tracking all concrete
            # runtime layouts whenever an explicit alias could ambiguously merge with an
            # unaliased expression (or when an input branch already carries multiple layouts).
            def _explicit_by_name_key(s: _OutputSlot) -> str | None:
                raw = s.display_name if s.display_name is not None else s.output_name
                if not raw:
                    return None
                return _ascii_lower(raw)

            def _exact_unaliased_forms(s: _OutputSlot) -> list[str]:
                forms: list[str] = []
                for item in s.primary_generated_names:
                    norm = _ascii_lower(item)
                    if norm and norm not in forms:
                        forms.append(norm)
                return forms

            def _unquoted_unaliased_forms(s: _OutputSlot) -> list[str]:
                forms: list[str] = []
                for item in s.primary_generated_names:
                    unq = _unquote_expr_name(item)
                    if unq and unq not in forms:
                        forms.append(unq)
                return forms

            def _register_ord(mapping: dict[str, list[int]], key: str, target_ord: int) -> None:
                if not key:
                    return
                bucket = mapping.setdefault(key, [])
                if target_ord not in bucket:
                    bucket.append(target_ord)

            class _ByNameState:
                __slots__ = (
                    "built",
                    "by_explicit",
                    "by_explicit_unicode",
                    "by_explicit_unquoted",
                    "by_unaliased",
                    "by_unaliased_exact",
                    "by_unaliased_unquoted",
                    "local_taints_all",
                )

                def __init__(self) -> None:
                    self.built: list[_OutputSlot] = []
                    self.by_explicit: dict[str, int] = {}
                    self.by_explicit_unicode: dict[str, list[int]] = {}
                    self.by_explicit_unquoted: dict[str, list[int]] = {}
                    self.by_unaliased_exact: dict[str, int] = {}
                    self.by_unaliased: dict[str, list[int]] = {}
                    self.by_unaliased_unquoted: dict[str, list[int]] = {}
                    self.local_taints_all: bool = False

                def clone(self) -> _ByNameState:
                    copy = _ByNameState()
                    copy.built = [_clone_slot(s) for s in self.built]
                    copy.by_explicit = dict(self.by_explicit)
                    copy.by_explicit_unicode = {
                        k: list(v) for k, v in self.by_explicit_unicode.items()
                    }
                    copy.by_explicit_unquoted = {
                        k: list(v) for k, v in self.by_explicit_unquoted.items()
                    }
                    copy.by_unaliased_exact = dict(self.by_unaliased_exact)
                    copy.by_unaliased = {k: list(v) for k, v in self.by_unaliased.items()}
                    copy.by_unaliased_unquoted = {
                        k: list(v) for k, v in self.by_unaliased_unquoted.items()
                    }
                    copy.local_taints_all = self.local_taints_all
                    return copy

                def merge_into(self, target_ord: int, slot: _OutputSlot) -> None:
                    existing = self.built[target_ord]
                    existing.direct_origins = _dedup_origins(
                        [*existing.direct_origins, *slot.direct_origins]
                    )
                    existing.wildcard_origins = _merge_wildcards(
                        [*existing.wildcard_origins, *slot.wildcard_origins]
                    )
                    if existing.output_name is None and slot.output_name:
                        existing.output_name = slot.output_name
                        existing.display_name = slot.display_name
                        existing.quoted = slot.quoted
                    existing.has_ambiguous_unaliased_name = (
                        existing.has_ambiguous_unaliased_name
                        or slot.has_ambiguous_unaliased_name
                    )
                    merged_prim = list(existing.primary_generated_names)
                    for pgn in slot.primary_generated_names:
                        if pgn not in merged_prim:
                            merged_prim.append(pgn)
                    existing.primary_generated_names = tuple(merged_prim)
                    merged_gen = list(existing.generated_names)
                    for gn in slot.generated_names:
                        if gn not in merged_gen:
                            merged_gen.append(gn)
                    existing.generated_names = tuple(merged_gen)
                    exp_key = _explicit_by_name_key(slot)
                    if exp_key:
                        self.by_explicit.setdefault(exp_key, target_ord)
                        _register_ord(self.by_explicit_unicode, exp_key.lower(), target_ord)
                        _register_ord(
                            self.by_explicit_unquoted,
                            _unquote_expr_name(exp_key),
                            target_ord,
                        )
                    un_forms = _exact_unaliased_forms(slot)
                    if un_forms:
                        self.by_unaliased_exact.setdefault(un_forms[0], target_ord)
                    for form in un_forms:
                        _register_ord(self.by_unaliased, form, target_ord)
                    for uform in _unquoted_unaliased_forms(slot):
                        _register_ord(self.by_unaliased_unquoted, uform, target_ord)

                def append_slot(self, slot: _OutputSlot, *, exact: bool) -> None:
                    new_ord = len(self.built)
                    new_slot = _OutputSlot(
                        ordinal=new_ord,
                        has_exact_ordinal=exact,
                        output_name=slot.output_name,
                        display_name=slot.display_name,
                        direct_origins=list(slot.direct_origins),
                        wildcard_origins=list(slot.wildcard_origins),
                        fixed_width=not slot.is_dynamic_columns,
                        is_dynamic_columns=slot.is_dynamic_columns,
                        generated_names=slot.generated_names,
                        quoted=slot.quoted,
                        primary_generated_names=slot.primary_generated_names,
                        has_ambiguous_unaliased_name=slot.has_ambiguous_unaliased_name,
                    )
                    self.built.append(new_slot)
                    exp_key = _explicit_by_name_key(slot)
                    if exp_key:
                        self.by_explicit[exp_key] = new_ord
                        _register_ord(self.by_explicit_unicode, exp_key.lower(), new_ord)
                        _register_ord(
                            self.by_explicit_unquoted,
                            _unquote_expr_name(exp_key),
                            new_ord,
                        )
                    un_forms = _exact_unaliased_forms(slot)
                    if un_forms:
                        self.by_unaliased_exact.setdefault(un_forms[0], new_ord)
                    for form in un_forms:
                        _register_ord(self.by_unaliased, form, new_ord)
                    for uform in _unquoted_unaliased_forms(slot):
                        _register_ord(self.by_unaliased_unquoted, uform, new_ord)
                    if (
                        (slot.direct_origins or slot.wildcard_origins)
                        and not exact
                        and not slot.output_name
                        and not slot.primary_generated_names
                    ):
                        self.local_taints_all = True

            def _dedup_states(cand_states: list[_ByNameState]) -> list[_ByNameState]:
                if len(cand_states) <= 1:
                    return cand_states
                seen_keys: set[tuple[Any, ...]] = set()
                deduped: list[_ByNameState] = []
                for st in cand_states:
                    key = (
                        _layout_signature(st.built),
                        st.local_taints_all,
                        tuple(sorted(st.by_explicit.items())),
                        tuple(sorted(st.by_unaliased_exact.items())),
                    )
                    if key not in seen_keys:
                        seen_keys.add(key)
                        deduped.append(st)
                return deduped

            branch_layout_lists = [_summary_layouts(b) for b in branches]
            overflowed = False
            local_taints = False
            left_has_dup = any(
                len([k for s in lay if not s.is_wildcard and (k := _explicit_by_name_key(s))])
                != len({k for s in lay if not s.is_wildcard and (k := _explicit_by_name_key(s))})
                for lay in branch_layout_lists[0]
            )
            exact = (not any_wc) and (not left_has_dup)

            # Fold one branch at a time and deduplicate states after every branch so
            # repeated BY NAME branches stay O(N) instead of enumerating the full
            # Cartesian product across all branches.
            states: list[_ByNameState] = [_ByNameState()]
            for branch_layouts in branch_layout_lists:
                unique_branch_layouts = _dedup_layouts(branch_layouts)
                next_branch_states: list[_ByNameState] = []
                for base_st in states:
                    for b_idx, branch_slots in enumerate(unique_branch_layouts):
                        cur_states: list[_ByNameState] = [
                            base_st
                            if b_idx == len(unique_branch_layouts) - 1
                            else base_st.clone()
                        ]
                        for slot in branch_slots:
                            if slot.is_wildcard:
                                continue
                            next_slot_states: list[_ByNameState] = []
                            for st in cur_states:
                                exp_key = _explicit_by_name_key(slot)
                                if exp_key:
                                    exact_ord = st.by_explicit.get(exp_key)
                                    if exact_ord is not None:
                                        st.merge_into(exact_ord, slot)
                                        next_slot_states.append(st)
                                        continue
                                    cand_ords: list[int] = []
                                    if self._dialect != "duckdb":
                                        for cand in st.by_explicit_unicode.get(exp_key.lower(), []):
                                            if cand not in cand_ords:
                                                cand_ords.append(cand)
                                    for cand in st.by_unaliased.get(exp_key, []):
                                        if cand not in cand_ords:
                                            cand_ords.append(cand)
                                    for cand in st.by_unaliased_unquoted.get(
                                        _unquote_expr_name(exp_key), []
                                    ):
                                        if cand not in cand_ords:
                                            cand_ords.append(cand)
                                    if _is_expr_shaped_alias(exp_key):
                                        for ex_slot in st.built:
                                            if (
                                                ex_slot.ordinal in cand_ords
                                                or ex_slot.output_name is not None
                                                or not ex_slot.primary_generated_names
                                            ):
                                                continue
                                            if any(
                                                _expr_alias_could_match(
                                                    exp_key,
                                                    ex_expr,
                                                    allow_pow_bridge=(self._source_sql is None),
                                                    allow_ambiguous_ops=(
                                                        ex_slot.has_ambiguous_unaliased_name
                                                    ),
                                                )
                                                for ex_expr in ex_slot.primary_generated_names
                                            ):
                                                cand_ords.append(ex_slot.ordinal)
                                    if cand_ords:
                                        for c_ord in cand_ords:
                                            merged_st = st.clone()
                                            merged_st.merge_into(c_ord, slot)
                                            next_slot_states.append(merged_st)
                                        st.append_slot(slot, exact=exact)
                                        next_slot_states.append(st)
                                    else:
                                        st.append_slot(slot, exact=exact)
                                        next_slot_states.append(st)
                                elif slot.primary_generated_names:
                                    un_forms = _exact_unaliased_forms(slot)
                                    exact_un_ord: int | None = (
                                        st.by_unaliased_exact.get(un_forms[0])
                                        if un_forms
                                        else None
                                    )
                                    # When `source_sql` is unavailable, SQLGlot conflates function
                                    # spellings like `ceil(id)` and `ceiling(id)`; branch both
                                    # merged and appended layouts instead of merging unconditionally.
                                    exact_is_safe = (
                                        exact_un_ord is not None
                                        and not slot.has_ambiguous_unaliased_name
                                        and not st.built[exact_un_ord].has_ambiguous_unaliased_name
                                        and (
                                            self._source_sql is not None
                                            or not any(
                                                fn in _DUCKDB_COMPATIBLE_FUNC_MAP
                                                for fn in _expr_column_and_literal_tokens(
                                                    un_forms[0]
                                                )[4]
                                            )
                                        )
                                    )
                                    if exact_is_safe and exact_un_ord is not None:
                                        st.merge_into(exact_un_ord, slot)
                                        next_slot_states.append(st)
                                        continue
                                    cand_ords = []
                                    for form in un_forms:
                                        for cand in st.by_unaliased.get(form, []):
                                            if cand not in cand_ords:
                                                cand_ords.append(cand)
                                        exp_ord = st.by_explicit.get(form)
                                        if exp_ord is not None and exp_ord not in cand_ords:
                                            cand_ords.append(exp_ord)
                                    for uform in _unquoted_unaliased_forms(slot):
                                        for cand in st.by_explicit_unquoted.get(uform, []):
                                            if cand not in cand_ords:
                                                cand_ords.append(cand)
                                        for cand in st.by_unaliased_unquoted.get(uform, []):
                                            if cand not in cand_ords:
                                                cand_ords.append(cand)
                                    if un_forms:
                                        for ex_slot in st.built:
                                            if ex_slot.ordinal in cand_ords:
                                                continue
                                            ex_key = _explicit_by_name_key(ex_slot)
                                            if ex_key and _is_expr_shaped_alias(ex_key):
                                                if any(
                                                    _expr_alias_could_match(
                                                        ex_key,
                                                        uf,
                                                        allow_pow_bridge=(
                                                            self._source_sql is None
                                                        ),
                                                        allow_ambiguous_ops=(
                                                            slot.has_ambiguous_unaliased_name
                                                            or ex_slot.has_ambiguous_unaliased_name
                                                        ),
                                                    )
                                                    for uf in un_forms
                                                ):
                                                    cand_ords.append(ex_slot.ordinal)
                                            elif (
                                                ex_slot.output_name is None
                                                and ex_slot.primary_generated_names
                                                and (
                                                    slot.has_ambiguous_unaliased_name
                                                    or ex_slot.has_ambiguous_unaliased_name
                                                )
                                                and _expr_alias_could_match(
                                                    un_forms[0],
                                                    ex_slot.primary_generated_names[0],
                                                    allow_pow_bridge=True,
                                                    allow_ambiguous_ops=True,
                                                )
                                            ):
                                                cand_ords.append(ex_slot.ordinal)
                                    if cand_ords:
                                        for c_ord in cand_ords:
                                            merged_st = st.clone()
                                            merged_st.merge_into(c_ord, slot)
                                            next_slot_states.append(merged_st)
                                        st.append_slot(slot, exact=exact)
                                        next_slot_states.append(st)
                                    else:
                                        st.append_slot(slot, exact=exact)
                                        next_slot_states.append(st)
                                else:
                                    st.append_slot(slot, exact=exact)
                                    next_slot_states.append(st)

                            cur_states = _dedup_states(next_slot_states)
                            if len(cur_states) > _MAX_BY_NAME_LAYOUTS:
                                overflowed = True
                                break
                        next_branch_states.extend(cur_states)
                        if overflowed:
                            break
                        if len(next_branch_states) > _MAX_BY_NAME_LAYOUTS * 4:
                            next_branch_states = _dedup_states(next_branch_states)
                            if len(next_branch_states) > _MAX_BY_NAME_LAYOUTS:
                                overflowed = True
                                break
                    if overflowed:
                        break
                states = _dedup_states(next_branch_states)
                if overflowed or len(states) > _MAX_BY_NAME_LAYOUTS:
                    overflowed = True
                    break

            for st in states:
                local_taints = local_taints or st.local_taints_all
                result_layouts.append(st.built)

            result_layouts = _dedup_layouts(result_layouts)
            if overflowed or len(result_layouts) > _MAX_BY_NAME_LAYOUTS:
                all_branch_direct = _dedup_origins(
                    [
                        o
                        for b in branches
                        for o in (
                            *b.opaque_origins,
                            *(orig for s in _iter_all_summary_slots(b) for orig in s.direct_origins),
                        )
                    ]
                )
                all_branch_wcs = _merge_wildcards(
                    [
                        w
                        for b in branches
                        for w in (
                            *b.wildcards,
                            *b.opaque_wildcards,
                            *(wc for s in _iter_all_summary_slots(b) for wc in s.wildcard_origins),
                        )
                    ]
                )
                if overflowed:
                    # Early break may have skipped later branches that could merge into
                    # earlier columns; fail closed across the entire output width.
                    collapsed = [
                        _OutputSlot(
                            ordinal=0,
                            has_exact_ordinal=False,
                            output_name=None,
                            display_name="*",
                            direct_origins=list(all_branch_direct),
                            wildcard_origins=list(all_branch_wcs),
                            is_wildcard=True,
                            fixed_width=False,
                            is_dynamic_columns=bool(all_branch_direct or all_branch_wcs),
                        )
                    ]
                    ov_direct, ov_wcs = all_branch_direct, all_branch_wcs
                    ov_taints = bool(all_branch_direct or all_branch_wcs)
                else:
                    collapsed, ov_direct, ov_wcs, ov_taints = _collapse_overflow_layouts(
                        result_layouts
                    )
                    ov_direct = _dedup_origins([*ov_direct, *all_branch_direct])
                    ov_wcs = _merge_wildcards([*ov_wcs, *all_branch_wcs])
                    ov_taints = ov_taints or bool(all_branch_direct or all_branch_wcs)
                result_layouts = [collapsed]
                any_wc = True
                opaque_origins = _dedup_origins([*opaque_origins, *ov_direct])
                opaque_wildcards = _merge_wildcards([*opaque_wildcards, *ov_wcs])
                taints_all = taints_all or ov_taints

            if local_taints:
                taints_all = True

            # Prevent secondary dialect names (e.g. PG `"lower"`) on an unaliased BY NAME
            # expression slot (`lower(email)`) from colliding with a distinct explicit slot
            # (`id AS lower`) in the same UNION BY NAME layout.
            for layout in result_layouts:
                explicit_by_name_cols = {
                    s.output_name for s in layout if not s.is_wildcard and s.output_name
                }
                if explicit_by_name_cols:
                    for slot in layout:
                        if (
                            not slot.is_wildcard
                            and slot.output_name is None
                            and slot.primary_generated_names
                        ):
                            prim_set = set(slot.primary_generated_names)
                            slot.generated_names = tuple(
                                gn
                                for gn in slot.generated_names
                                if gn in prim_set or gn not in explicit_by_name_cols
                            )
                if merged_wildcards:
                    layout.append(
                        _OutputSlot(
                            ordinal=len(layout),
                            has_exact_ordinal=False,
                            output_name=None,
                            display_name="*",
                            wildcard_origins=list(merged_wildcards),
                            is_wildcard=True,
                            fixed_width=False,
                        )
                    )
        else:
            # Standard positional SQL UNION / INTERSECT / EXCEPT:
            # output names come from the leftmost branch, origins merge by ordinal.
            def _positional_branch_slots(
                branch_summary: _ScopeSummary, source_slots: list[_OutputSlot]
            ) -> list[_OutputSlot]:
                if not branch_summary.has_wildcard:
                    return [s for s in source_slots if not s.is_wildcard]
                return [s for s in source_slots if s.has_exact_ordinal and not s.is_wildcard]

            # If ANY branch carries an unexpanded wildcard from a restricted table,
            # its restricted column(s) can land at ANY positional output slot!
            if merged_wildcards:
                opaque_wildcards = _merge_wildcards([*opaque_wildcards, *merged_wildcards])
                if left.has_wildcard:
                    taints_all = True

            # If the left branch has an unknown wildcard while the right branch has restricted
            # direct origins, outer queries selecting by left's column name cannot rule out hitting
            # the restricted position.
            if left.has_wildcard:
                right_direct = [
                    o for s in _iter_all_summary_slots(right) for o in s.direct_origins
                ]
                if right_direct:
                    opaque_origins = _dedup_origins([*opaque_origins, *right_direct])

            left_layouts = _summary_layouts(left)
            right_layouts = _summary_layouts(right)
            pairs = [(l_lay, r_lay) for l_lay in left_layouts for r_lay in right_layouts]
            if not left.has_wildcard and not right.has_wildcard:
                # SQL engines require positional set-operation branches to have equal column counts.
                matching_pairs = [
                    (l_lay, r_lay)
                    for l_lay, r_lay in pairs
                    if len(_positional_branch_slots(left, l_lay))
                    == len(_positional_branch_slots(right, r_lay))
                ]
                if matching_pairs:
                    pairs = matching_pairs

            def _merge_positional_pair(
                l_layout: list[_OutputSlot], r_layout: list[_OutputSlot]
            ) -> list[_OutputSlot]:
                nonlocal taints_all, opaque_origins
                left_exact = _positional_branch_slots(left, l_layout)
                right_exact = _positional_branch_slots(right, r_layout)
                max_exact = max(len(left_exact), len(right_exact))
                known_total_width = (not left.has_wildcard) or (not right.has_wildcard)
                pair_slots: list[_OutputSlot] = []
                for idx in range(max_exact):
                    l_slot = left_exact[idx] if idx < len(left_exact) else None
                    r_slot = right_exact[idx] if idx < len(right_exact) else None
                    exact_here = l_slot is not None or r_slot is not None
                    if l_slot is not None:
                        out_name = l_slot.output_name
                        disp_name = l_slot.display_name
                        slot_quoted = l_slot.quoted
                        prim_gen_names = l_slot.primary_generated_names
                        gen_names = l_slot.generated_names
                        has_ambig_name = l_slot.has_ambiguous_unaliased_name
                    elif left.has_wildcard:
                        # Output names come from the leftmost branch; when `left` has an
                        # unknown-width wildcard before `idx`, do not borrow `right`'s name.
                        out_name = None
                        disp_name = None
                        slot_quoted = False
                        prim_gen_names = ()
                        gen_names = ()
                        has_ambig_name = False
                    else:
                        out_name = r_slot.output_name if r_slot is not None else None
                        disp_name = r_slot.display_name if r_slot is not None else None
                        slot_quoted = r_slot.quoted if r_slot is not None else False
                        prim_gen_names = (
                            r_slot.primary_generated_names if r_slot is not None else ()
                        )
                        gen_names = r_slot.generated_names if r_slot is not None else ()
                        has_ambig_name = (
                            r_slot.has_ambiguous_unaliased_name if r_slot is not None else False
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
                            *merged_wildcards,
                        ]
                    )
                    pair_slots.append(
                        _OutputSlot(
                            ordinal=idx,
                            has_exact_ordinal=exact_here,
                            output_name=out_name,
                            display_name=disp_name,
                            direct_origins=direct,
                            wildcard_origins=slot_wcs,
                            is_wildcard=False,
                            fixed_width=True,
                            generated_names=gen_names,
                            quoted=slot_quoted,
                            primary_generated_names=prim_gen_names,
                            has_ambiguous_unaliased_name=has_ambig_name,
                        )
                    )

                # Carry forward any non-exact slots (after a wildcard in either branch).
                # When at least one branch has known total width (`known_total_width`),
                # right-anchored `from_end_offset` slots resolve to exact positional indices.
                for branch_summary, b_layout, is_left, prefix_len in (
                    (left, l_layout, True, len(left_exact)),
                    (right, r_layout, False, len(right_exact)),
                ):
                    if not branch_summary.has_wildcard:
                        continue
                    for s in b_layout:
                        if s.has_exact_ordinal or s.is_wildcard:
                            continue
                        if (
                            s.from_end_offset is not None
                            and known_total_width
                            and 0 <= max_exact + s.from_end_offset < max_exact
                        ):
                            target = pair_slots[max_exact + s.from_end_offset]
                            target.direct_origins = _dedup_origins(
                                [*target.direct_origins, *s.direct_origins]
                            )
                            target.wildcard_origins = _merge_wildcards(
                                [*target.wildcard_origins, *s.wildcard_origins]
                            )
                            if is_left:
                                target.output_name = s.output_name
                                target.display_name = s.display_name
                                target.quoted = s.quoted
                                target.primary_generated_names = s.primary_generated_names
                                target.generated_names = s.generated_names
                                target.has_ambiguous_unaliased_name = (
                                    s.has_ambiguous_unaliased_name
                                )
                        elif s.direct_origins or s.wildcard_origins:
                            if s.from_end_offset is None and known_total_width and max_exact > 0:
                                for target in pair_slots[prefix_len:max_exact]:
                                    target.direct_origins = _dedup_origins(
                                        [*target.direct_origins, *s.direct_origins]
                                    )
                                    target.wildcard_origins = _merge_wildcards(
                                        [*target.wildcard_origins, *s.wildcard_origins]
                                    )
                                taints_all = True
                                if s.direct_origins:
                                    opaque_origins = _dedup_origins(
                                        [*opaque_origins, *s.direct_origins]
                                    )
                            else:
                                pair_slots.append(
                                    _OutputSlot(
                                        ordinal=len(pair_slots),
                                        has_exact_ordinal=False,
                                        output_name=s.output_name,
                                        display_name=s.display_name,
                                        direct_origins=list(s.direct_origins),
                                        wildcard_origins=list(s.wildcard_origins),
                                        is_wildcard=False,
                                        fixed_width=False,
                                        from_end_offset=s.from_end_offset,
                                        generated_names=s.generated_names,
                                        quoted=s.quoted,
                                        primary_generated_names=s.primary_generated_names,
                                        has_ambiguous_unaliased_name=(
                                            s.has_ambiguous_unaliased_name
                                        ),
                                    )
                                )
                                if s.from_end_offset is None:
                                    taints_all = True
                                    if s.direct_origins:
                                        opaque_origins = _dedup_origins(
                                            [*opaque_origins, *s.direct_origins]
                                        )

                if merged_wildcards:
                    pair_slots.append(
                        _OutputSlot(
                            ordinal=len(pair_slots),
                            has_exact_ordinal=False,
                            output_name=None,
                            display_name="*",
                            wildcard_origins=list(merged_wildcards),
                            is_wildcard=True,
                            fixed_width=False,
                        )
                    )
                return pair_slots

            overflowed = False
            max_pair_steps = _MAX_BY_NAME_LAYOUTS * 4
            for pairs_checked, (l_lay, r_lay) in enumerate(pairs, start=1):
                if pairs_checked > max_pair_steps:
                    overflowed = True
                    break
                result_layouts.append(_merge_positional_pair(l_lay, r_lay))
                if len(result_layouts) > _MAX_BY_NAME_LAYOUTS:
                    result_layouts = _dedup_layouts(result_layouts)
                    if len(result_layouts) > _MAX_BY_NAME_LAYOUTS:
                        overflowed = True
                        break
            result_layouts = _dedup_layouts(result_layouts)
            if overflowed or len(result_layouts) > _MAX_BY_NAME_LAYOUTS:
                all_branch_direct = _dedup_origins(
                    [
                        o
                        for b in (left, right)
                        for o in (
                            *b.opaque_origins,
                            *(orig for s in _iter_all_summary_slots(b) for orig in s.direct_origins),
                        )
                    ]
                )
                all_branch_wcs = _merge_wildcards(
                    [
                        w
                        for b in (left, right)
                        for w in (
                            *b.wildcards,
                            *b.opaque_wildcards,
                            *(wc for s in _iter_all_summary_slots(b) for wc in s.wildcard_origins),
                        )
                    ]
                )
                if overflowed:
                    collapsed = [
                        _OutputSlot(
                            ordinal=0,
                            has_exact_ordinal=False,
                            output_name=None,
                            display_name="*",
                            direct_origins=list(all_branch_direct),
                            wildcard_origins=list(all_branch_wcs),
                            is_wildcard=True,
                            fixed_width=False,
                            is_dynamic_columns=bool(all_branch_direct or all_branch_wcs),
                        )
                    ]
                    ov_direct, ov_wcs = all_branch_direct, all_branch_wcs
                    ov_taints = bool(all_branch_direct or all_branch_wcs)
                else:
                    collapsed, ov_direct, ov_wcs, ov_taints = _collapse_overflow_layouts(
                        result_layouts
                    )
                    ov_direct = _dedup_origins([*ov_direct, *all_branch_direct])
                    ov_wcs = _merge_wildcards([*ov_wcs, *all_branch_wcs])
                result_layouts = [collapsed]
                any_wc = True
                opaque_origins = _dedup_origins([*opaque_origins, *ov_direct])
                opaque_wildcards = _merge_wildcards([*opaque_wildcards, *ov_wcs])
                taints_all = taints_all or ov_taints or bool(all_branch_direct or all_branch_wcs)

        slots = result_layouts[0] if result_layouts else []
        setop_possible_layouts = result_layouts if len(result_layouts) > 1 else None

        (
            named_direct,
            generated_direct,
            known_unrestricted_explicit,
            known_unrestricted_generated,
            unaliased_restricted_expr_origins,
        ) = _build_scope_slot_indices_from_layouts(result_layouts or [[]])

        summary = _ScopeSummary(
            slots=slots,
            named_direct=named_direct,
            generated_direct=generated_direct,
            known_unrestricted_explicit=known_unrestricted_explicit,
            known_unrestricted_generated=known_unrestricted_generated,
            unaliased_restricted_expr_origins=unaliased_restricted_expr_origins,
            wildcards=merged_wildcards,
            has_wildcard=any_wc,
            opaque_origins=opaque_origins,
            opaque_wildcards=opaque_wildcards,
            taints_all_outputs=taints_all,
            has_unpositioned_taint=any(b.has_unpositioned_taint for b in branches),
            possible_layouts=setop_possible_layouts,
        )
        alias_cols = _explicit_alias_column_specs(expr.parent)
        if alias_cols:
            summary = _apply_alias_columns(summary, alias_cols)
        return summary

    def _summarize_lateral(self, scope: Scope) -> _ScopeSummary:
        """Summarize a ``LATERAL (...)`` subquery or table-valued function scope."""
        expr = scope.expression
        assert isinstance(expr, exp.Lateral)

        inner_scope: Scope | None = None
        target = expr.this
        if isinstance(target, exp.Subquery) and target.this is not None:
            inner_scope = self._scope_by_expr_id.get(id(target.this))
        elif isinstance(target, (exp.Select, exp.SetOperation, exp.Values, exp.Unnest)):
            inner_scope = self._scope_by_expr_id.get(id(target))
        if inner_scope is None and scope.subquery_scopes:
            inner_scope = scope.subquery_scopes[0]

        if inner_scope is not None:
            summary = self._summarize_scope(inner_scope)
            alias_cols = _explicit_alias_column_specs(expr)
            if alias_cols:
                summary = _apply_alias_columns(summary, alias_cols)
            return summary

        if target is None:
            return _ScopeSummary()
        direct, wcs, has_dyn = self._collect_expr_origins(target, scope)
        if not direct and not wcs:
            return _ScopeSummary()

        alias_cols = _explicit_alias_columns(expr)
        slots: list[_OutputSlot] = []
        named_direct: dict[str, list[_PiiOrigin]] = {}
        combined_origins = _dedup_origins([*direct, *_wildcards_to_direct_origins(wcs)])
        if alias_cols:
            for idx, raw_alias in enumerate(alias_cols):
                clean = raw_alias.strip()
                lower = clean.lower()
                slots.append(
                    _OutputSlot(
                        ordinal=idx,
                        has_exact_ordinal=not has_dyn,
                        output_name=lower or None,
                        display_name=clean or None,
                        direct_origins=list(direct),
                        wildcard_origins=list(wcs),
                        is_wildcard=False,
                        fixed_width=not has_dyn,
                        is_dynamic_columns=has_dyn,
                    )
                )
                if lower and combined_origins:
                    named_direct[lower] = list(combined_origins)
        else:
            table_alias = (expr.alias or "").strip()
            is_unnest = isinstance(target, exp.Unnest)
            lower = table_alias.lower() or ("unnest" if is_unnest else None)
            disp = table_alias or ("unnest" if is_unnest else None)
            gen_names = ("unnest",) if (is_unnest and lower != "unnest") else ()
            slots.append(
                _OutputSlot(
                    ordinal=0,
                    has_exact_ordinal=not has_dyn,
                    output_name=lower,
                    display_name=disp,
                    direct_origins=list(direct),
                    wildcard_origins=list(wcs),
                    is_wildcard=False,
                    fixed_width=not has_dyn,
                    is_dynamic_columns=has_dyn,
                    generated_names=gen_names,
                )
            )
            if combined_origins:
                if lower:
                    named_direct[lower] = list(combined_origins)
                for gn in gen_names:
                    named_direct[gn] = list(combined_origins)
        (
            named_direct,
            generated_direct,
            known_unrestricted_explicit,
            known_unrestricted_generated,
            unaliased_restricted_expr_origins,
        ) = _build_scope_slot_indices(slots)
        return _ScopeSummary(
            slots=slots,
            named_direct=named_direct,
            generated_direct=generated_direct,
            known_unrestricted_explicit=known_unrestricted_explicit,
            known_unrestricted_generated=known_unrestricted_generated,
            unaliased_restricted_expr_origins=unaliased_restricted_expr_origins,
            wildcards=wcs,
            has_wildcard=bool(wcs) or has_dyn,
            has_unpositioned_taint=has_dyn,
        )

    def _summarize_values(self, scope: Scope) -> _ScopeSummary:
        """Summarize a ``VALUES (...)`` table source, resolving each tuple slot positionally."""
        expr = scope.expression
        assert isinstance(expr, exp.Values)

        rows: list[list[exp.Expression]] = []
        for row_expr in expr.expressions:
            if isinstance(row_expr, exp.Tuple):
                rows.append(list(row_expr.expressions))
            else:
                rows.append([row_expr])

        max_cols = max((len(r) for r in rows), default=0)
        slots: list[_OutputSlot] = []
        named_direct: dict[str, list[_PiiOrigin]] = {}
        wildcards: list[_WildcardOrigin] = []
        has_any_dyn = False

        for idx in range(max_cols):
            slot_direct: list[_PiiOrigin] = []
            slot_wcs: list[_WildcardOrigin] = []
            slot_dyn = False
            for r in rows:
                if idx < len(r):
                    d, w, dyn = self._collect_expr_origins(r[idx], scope)
                    slot_direct.extend(d)
                    slot_wcs.extend(w)
                    slot_dyn = slot_dyn or dyn
            slot_direct = _dedup_origins(slot_direct)
            slot_wcs = _merge_wildcards(slot_wcs)
            has_any_dyn = has_any_dyn or slot_dyn
            gen_names = (f"column{idx + 1}", f"col{idx}")
            slots.append(
                _OutputSlot(
                    ordinal=idx,
                    has_exact_ordinal=not has_any_dyn,
                    output_name=None,
                    display_name=None,
                    direct_origins=slot_direct,
                    wildcard_origins=slot_wcs,
                    is_wildcard=False,
                    fixed_width=not slot_dyn,
                    is_dynamic_columns=slot_dyn,
                    generated_names=gen_names,
                )
            )
            slot_origins = _dedup_origins(
                [*slot_direct, *_wildcards_to_direct_origins(slot_wcs)]
            )
            if slot_origins:
                for gn in gen_names:
                    named_direct[gn] = _dedup_origins(
                        [*named_direct.get(gn, []), *slot_origins]
                    )
            if slot_wcs:
                wildcards.extend(slot_wcs)

        (
            named_direct,
            generated_direct,
            known_unrestricted_explicit,
            known_unrestricted_generated,
            unaliased_restricted_expr_origins,
        ) = _build_scope_slot_indices(slots)

        summary = _ScopeSummary(
            slots=slots,
            named_direct=named_direct,
            generated_direct=generated_direct,
            known_unrestricted_explicit=known_unrestricted_explicit,
            known_unrestricted_generated=known_unrestricted_generated,
            unaliased_restricted_expr_origins=unaliased_restricted_expr_origins,
            wildcards=_merge_wildcards(wildcards),
            has_wildcard=bool(wildcards) or has_any_dyn,
            has_unpositioned_taint=has_any_dyn,
        )
        alias_cols = _explicit_alias_column_specs(expr) or _explicit_alias_column_specs(expr.parent)
        if alias_cols:
            summary = _apply_alias_columns(summary, alias_cols)
        return summary

    def _summarize_unnest(self, scope: Scope) -> _ScopeSummary:
        """Summarize an ``UNNEST(...)`` table source (implicit lateral in PostgreSQL & DuckDB)."""
        expr = scope.expression
        assert isinstance(expr, exp.Unnest)

        direct: list[_PiiOrigin] = []
        wcs: list[_WildcardOrigin] = []
        has_dyn = False
        for arg in expr.expressions:
            d, w, dyn = self._collect_expr_origins(arg, scope)
            direct.extend(d)
            wcs.extend(w)
            has_dyn = has_dyn or dyn
        direct = _dedup_origins(direct)
        wcs = _merge_wildcards(wcs)

        alias_cols = _explicit_alias_columns(expr) or _explicit_alias_columns(expr.parent)
        slots: list[_OutputSlot] = []
        named_direct: dict[str, list[_PiiOrigin]] = {}
        combined_origins = _dedup_origins([*direct, *_wildcards_to_direct_origins(wcs)])

        if alias_cols:
            for idx, raw_alias in enumerate(alias_cols):
                clean = raw_alias.strip()
                lower = clean.lower()
                slots.append(
                    _OutputSlot(
                        ordinal=idx,
                        has_exact_ordinal=not has_dyn,
                        output_name=lower or None,
                        display_name=clean or None,
                        direct_origins=list(direct),
                        wildcard_origins=list(wcs),
                        is_wildcard=False,
                        fixed_width=not has_dyn,
                        is_dynamic_columns=has_dyn,
                    )
                )
                if lower and combined_origins:
                    named_direct[lower] = list(combined_origins)
        else:
            table_alias = (expr.alias or "").strip()
            lower = table_alias.lower() if table_alias else "unnest"
            disp = table_alias or "unnest"
            gen_names = ("unnest",) if lower != "unnest" else ()
            slots.append(
                _OutputSlot(
                    ordinal=0,
                    has_exact_ordinal=not has_dyn,
                    output_name=lower,
                    display_name=disp,
                    direct_origins=list(direct),
                    wildcard_origins=list(wcs),
                    is_wildcard=False,
                    fixed_width=not has_dyn,
                    is_dynamic_columns=has_dyn,
                    generated_names=gen_names,
                )
            )
            if combined_origins:
                named_direct[lower] = list(combined_origins)
                for gn in gen_names:
                    named_direct[gn] = list(combined_origins)

        (
            named_direct,
            generated_direct,
            known_unrestricted_explicit,
            known_unrestricted_generated,
            unaliased_restricted_expr_origins,
        ) = _build_scope_slot_indices(slots)

        return _ScopeSummary(
            slots=slots,
            named_direct=named_direct,
            generated_direct=generated_direct,
            known_unrestricted_explicit=known_unrestricted_explicit,
            known_unrestricted_generated=known_unrestricted_generated,
            unaliased_restricted_expr_origins=unaliased_restricted_expr_origins,
            wildcards=wcs,
            has_wildcard=bool(wcs) or has_dyn,
            has_unpositioned_taint=has_dyn,
        )

    def _compute_scope_summary(self, scope: Scope) -> _ScopeSummary:
        expr = scope.expression
        if isinstance(expr, exp.Select):
            return self._summarize_select(scope)
        if isinstance(expr, exp.SetOperation):
            return self._summarize_setop(scope)
        if isinstance(expr, exp.Lateral):
            return self._summarize_lateral(scope)
        if isinstance(expr, exp.Values):
            return self._summarize_values(scope)
        if isinstance(expr, exp.Unnest):
            return self._summarize_unnest(scope)
        return _ScopeSummary()

    def _summarize_scope(self, scope: Scope) -> _ScopeSummary:
        scope = self._recursive_proxy_to_cte.get(id(scope), scope)
        sid = id(scope)
        if sid in self._memo:
            return self._memo[sid]
        if sid in self._visiting:
            # Recursive CTE self-reference: record cycle and return current fixed-point approximation
            self._hit_cycle.add(sid)
            return self._in_progress_summary.get(sid, _ScopeSummary())

        self._visiting.add(sid)
        self._hit_cycle.discard(sid)
        self._in_progress_summary[sid] = _ScopeSummary()
        try:
            prev_fp = _summary_fingerprint(self._in_progress_summary[sid])
            summary = self._compute_scope_summary(scope)

            if sid in self._hit_cycle:
                # Fixed-point iteration for recursive CTEs so lineage transferred across
                # columns (e.g. `email -> c -> d`) propagates until convergence.
                max_rounds = max(len(summary.slots) + 2, 8)
                for _ in range(max_rounds):
                    cur_fp = _summary_fingerprint(summary)
                    if cur_fp == prev_fp:
                        break
                    prev_fp = cur_fp
                    self._in_progress_summary[sid] = summary
                    for desc in scope.traverse():
                        did = id(desc)
                        if did != sid:
                            self._memo.pop(did, None)
                    summary = self._compute_scope_summary(scope)

            self._memo[sid] = summary
            return summary
        finally:
            self._visiting.discard(sid)
            self._in_progress_summary.pop(sid, None)
            self._hit_cycle.discard(sid)

    def analyze(self) -> PiiAnalysis:
        root_summary = self._summarize_scope(self._root_scope)
        violations: list[PiiViolation] = []
        redacted_indices: set[int] = set()
        redacted_from_end_offsets: set[int] = set()
        redacted_names: set[str] = set()
        unpositioned_redacted_names: set[str] = set()
        wildcard_restricted_names: set[str] = set()
        expected_output_names: dict[int, str] = {}
        expected_from_end_names: dict[int, str] = {}
        restricted_slot_names: list[tuple[str, ...]] = []
        output_slots: list[_SlotExpectation] = []
        seen_direct: set[tuple[str, str, str | None, str | None]] = set()
        seen_direct_origin_keys: set[tuple[str, str, str | None]] = set()
        seen_wildcards: set[tuple[str, str | None, tuple[str, ...]]] = set()
        has_wildcard_exposure = False
        possible_output_layouts: list[tuple[list[_SlotExpectation], int | None]] = []

        def _slot_to_expectation(slot: _OutputSlot) -> _SlotExpectation:
            return _SlotExpectation(
                ordinal=slot.ordinal if slot.has_exact_ordinal else None,
                from_end_offset=slot.from_end_offset,
                display_name=slot.display_name,
                output_name=slot.output_name,
                generated_names=slot.generated_names,
                is_restricted=bool(slot.direct_origins or slot.wildcard_origins),
                is_dynamic_columns=slot.is_dynamic_columns,
                quoted=slot.quoted,
                raw_name=slot.display_name,
                primary_generated_names=slot.primary_generated_names,
            )

        def _layout_expected_count(layout: list[_OutputSlot]) -> int | None:
            exact = (not root_summary.has_wildcard) and all(
                s.has_exact_ordinal and s.fixed_width and not s.is_wildcard for s in layout
            )
            return len(layout) if exact else None

        expected_projection_count = _layout_expected_count(root_summary.slots)

        for slot in root_summary.slots:
            if not slot.is_wildcard:
                is_restricted = bool(slot.direct_origins or slot.wildcard_origins)
                output_slots.append(_slot_to_expectation(slot))
                if slot.has_exact_ordinal and slot.output_name:
                    expected_output_names[slot.ordinal] = slot.output_name
                if slot.from_end_offset is not None and slot.output_name:
                    expected_from_end_names[slot.from_end_offset] = slot.output_name
                if is_restricted:
                    if slot.output_name:
                        restricted_slot_names.append((slot.output_name,))
                    elif slot.generated_names:
                        restricted_slot_names.append(slot.generated_names)
                    else:
                        restricted_slot_names.append(())

            if slot.direct_origins:
                if slot.has_exact_ordinal:
                    redacted_indices.add(slot.ordinal)
                elif slot.from_end_offset is not None:
                    redacted_from_end_offsets.add(slot.from_end_offset)
                elif slot.output_name:
                    unpositioned_redacted_names.add(slot.output_name)
                elif slot.generated_names:
                    unpositioned_redacted_names.update(slot.generated_names)
                if slot.output_name:
                    redacted_names.add(slot.output_name)
                if slot.generated_names:
                    redacted_names.update(slot.generated_names)
                out_col = slot.display_name
                for origin in slot.direct_origins:
                    origin_key = (
                        origin.table.lower(),
                        origin.column.lower(),
                        origin.alias.lower() if origin.alias else None,
                    )
                    seen_direct_origin_keys.add(origin_key)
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
                    elif slot.from_end_offset is not None:
                        redacted_from_end_offsets.add(slot.from_end_offset)
                    elif slot.output_name:
                        unpositioned_redacted_names.add(slot.output_name)
                    elif slot.generated_names:
                        unpositioned_redacted_names.update(slot.generated_names)
                    if slot.output_name:
                        redacted_names.add(slot.output_name)
                    if slot.generated_names:
                        redacted_names.update(slot.generated_names)
                for wc in slot.wildcard_origins:
                    if not wc.unexcluded_columns:
                        continue
                    for orig_col_lower in wc.unexcluded_columns:
                        effective_name = wc.renamed.get(orig_col_lower, orig_col_lower)
                        if slot.is_wildcard or slot.is_dynamic_columns:
                            wildcard_restricted_names.add(effective_name)
                        if orig_col_lower in wc.renamed:
                            redacted_names.add(wc.renamed[orig_col_lower])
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

        if root_summary.possible_layouts is not None and len(root_summary.possible_layouts) > 1:
            for layout in root_summary.possible_layouts:
                layout_specs = [_slot_to_expectation(s) for s in layout if not s.is_wildcard]
                possible_output_layouts.append((layout_specs, _layout_expected_count(layout)))
            for layout in root_summary.possible_layouts[1:]:
                for slot in layout:
                    if slot.direct_origins:
                        if slot.output_name:
                            redacted_names.add(slot.output_name)
                        if slot.generated_names:
                            redacted_names.update(slot.generated_names)
                        out_col = slot.display_name
                        for origin in slot.direct_origins:
                            origin_key = (
                                origin.table.lower(),
                                origin.column.lower(),
                                origin.alias.lower() if origin.alias else None,
                            )
                            if origin_key in seen_direct_origin_keys:
                                continue
                            seen_direct_origin_keys.add(origin_key)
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
                        for wc in slot.wildcard_origins:
                            if not wc.unexcluded_columns:
                                continue
                            for orig_col_lower in wc.unexcluded_columns:
                                effective_name = wc.renamed.get(orig_col_lower, orig_col_lower)
                                if slot.is_wildcard or slot.is_dynamic_columns:
                                    wildcard_restricted_names.add(effective_name)
                                if orig_col_lower in wc.renamed:
                                    redacted_names.add(wc.renamed[orig_col_lower])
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

        for origin in root_summary.opaque_origins:
            origin_key = (
                origin.table.lower(),
                origin.column.lower(),
                origin.alias.lower() if origin.alias else None,
            )
            if origin_key in seen_direct_origin_keys:
                continue
            seen_direct_origin_keys.add(origin_key)
            target_desc = (
                f"Table '{origin.table}' (alias '{origin.alias}')"
                if origin.alias
                else f"Table '{origin.table}'"
            )
            violations.append(
                PiiViolation(
                    table=origin.table,
                    column=origin.column,
                    output_column=None,
                    match_type="direct",
                    message=f"{target_desc} exposes restricted column '{origin.column}'.",
                    alias=origin.alias,
                )
            )

        return PiiAnalysis(
            violations=violations,
            redacted_output_indices=redacted_indices,
            redacted_from_end_offsets=redacted_from_end_offsets,
            redacted_output_names=redacted_names,
            unpositioned_redacted_names=unpositioned_redacted_names,
            wildcard_restricted_names=wildcard_restricted_names,
            unpositioned_spans=list(root_summary.unpositioned_spans),
            redact_all_columns=root_summary.taints_all_outputs,
            has_wildcard_exposure=has_wildcard_exposure,
            expected_projection_count=expected_projection_count,
            expected_output_names=expected_output_names,
            expected_from_end_names=expected_from_end_names,
            restricted_slot_names=restricted_slot_names,
            output_slots=output_slots,
            possible_output_layouts=possible_output_layouts,
        )


# ---------------------------------------------------------------------------
# Public entrypoints
# ---------------------------------------------------------------------------


def _parse_duckdb_with_dot_spans(sql: str) -> list[exp.Expression]:
    """Parse DuckDB SQL while attaching exact source spans to leading-dot literals and unary `+` counts."""
    from sqlglot.dialects.dialect import Dialect
    from sqlglot.tokens import TokenType

    dialect_obj = Dialect.get_or_raise("duckdb")
    raw_tokens = dialect_obj.tokenize(sql)
    tokens = _normalize_duckdb_num_tokens(raw_tokens, sql, dialect_obj)

    def _run_parse(tok_stream: list[Any]) -> list[exp.Expression]:
        parser = dialect_obj.parser()
        orig_parse_primary = parser._parse_primary
        orig_parse_unary = parser._parse_unary

        def _parse_primary_with_dot_span() -> Any:
            curr_tok = parser._curr
            next_tok = parser._next
            if (
                curr_tok is not None
                and curr_tok.token_type == TokenType.DOT
                and next_tok is not None
                and next_tok.token_type == TokenType.NUMBER
            ):
                node = orig_parse_primary()
                if isinstance(node, exp.Literal):
                    node.meta["start"] = curr_tok.start
                    node.meta["end"] = next_tok.end
                    node.meta["duckdb_leading_dot"] = True
                return node
            return orig_parse_primary()

        def _parse_unary_with_uplus() -> Any:
            uplus_n = 0
            while parser._curr is not None and parser._curr.token_type == TokenType.PLUS:
                parser._advance()
                uplus_n += 1
            node = orig_parse_unary()
            if uplus_n > 0 and isinstance(node, exp.Expression):
                node.meta["duckdb_parsed_uplus"] = node.meta.get("duckdb_parsed_uplus", 0) + uplus_n
            return node

        parser._parse_primary = _parse_primary_with_dot_span  # type: ignore[method-assign]
        parser._parse_unary = _parse_unary_with_uplus  # type: ignore[method-assign]
        return [stmt for stmt in parser.parse(tok_stream, sql) if stmt is not None]

    try:
        stmts = _run_parse(tokens)
    except Exception:
        stmts = _run_parse(raw_tokens)
    for st in stmts:
        st.meta["duckdb_parsed_with_meta"] = True
    return stmts


def _find_matching_subtree_path(
    root: exp.Expression, target: exp.Expression
) -> list[tuple[str, int | None]] | None:
    """Return the structural path from ``root`` to a descendant equal to ``target``, or None."""
    target_span = _node_source_span(target)
    best_path: list[tuple[str, int | None]] | None = None
    best_span_match = False

    def _walk(node: exp.Expression, path: list[tuple[str, int | None]]) -> None:
        nonlocal best_path, best_span_match
        if best_span_match:
            return
        if type(node) is type(target) and node == target:
            span_ok = target_span != (None, None) and _node_source_span(node) == target_span
            if best_path is None or span_ok:
                best_path = list(path)
                if span_ok:
                    best_span_match = True
                    return
        for arg_key, arg_val in node.args.items():
            if isinstance(arg_val, exp.Expression):
                path.append((arg_key, None))
                _walk(arg_val, path)
                path.pop()
            elif isinstance(arg_val, list):
                for idx, item in enumerate(arg_val):
                    if isinstance(item, exp.Expression):
                        path.append((arg_key, idx))
                        _walk(item, path)
                        path.pop()

    _walk(root, [])
    return best_path


def _follow_subtree_path(
    root: exp.Expression, path: list[tuple[str, int | None]]
) -> exp.Expression | None:
    """Follow a structural path returned by ``_find_matching_subtree_path``."""
    cur: Any = root
    for arg_key, idx in path:
        if not isinstance(cur, exp.Expression):
            return None
        val = cur.args.get(arg_key)
        if idx is None:
            cur = val
        elif isinstance(val, list) and 0 <= idx < len(val):
            cur = val[idx]
        else:
            return None
    return cur if isinstance(cur, exp.Expression) else None


def _find_matching_subtree_by_span(
    root: exp.Expression,
    target: exp.Expression,
    *,
    exclude_root: bool = False,
) -> exp.Expression | None:
    """Locate the normalized counterpart of ``target`` inside ``root`` using source spans."""
    ts, te = _node_source_span(target)
    if ts is None or te is None:
        return None
    exact_match: exp.Expression | None = None
    best_contain: exp.Expression | None = None
    best_width: int | None = None
    target_is_select = isinstance(target, exp.Select)
    target_proj_n = len(target.expressions) if target_is_select else -1

    for cand in root.walk(bfs=False):
        if exclude_root and cand is root:
            continue
        if type(cand) is not type(target):
            continue
        cs, ce = _node_source_span(cand)
        if cs is None or ce is None:
            continue
        if cs == ts and ce == te:
            exact_match = cand
            break
        if cs <= ts and te <= ce:
            if target_is_select and len(cand.expressions) != target_proj_n:
                continue
            width = ce - cs
            if best_width is None or width < best_width:
                best_width = width
                best_contain = cand
    return exact_match if exact_match is not None else best_contain


def analyze_query_pii(
    stmt: exp.Expression,
    *,
    pii_config: PiiConfig,
    table_rules: Iterable[TableRule] | None = None,
    dialect: str | None = None,
    source_sql: str | None = None,
) -> PiiAnalysis:
    """Analyze a parsed SQL statement for PII / restricted-column exposures."""
    if not pii_config.enabled:
        return PiiAnalysis()

    norm_dialect = dialect.strip().lower() if dialect and dialect.strip() else None
    if (
        norm_dialect == "duckdb"
        and source_sql
        and not (stmt.meta or {}).get("duckdb_parsed_with_meta")
        and _DUCKDB_NEEDS_META_REPARSE_RE.search(source_sql) is not None
    ):
        try:
            reparsed = _parse_duckdb_with_dot_spans(source_sql)
            if len(reparsed) == 1:
                if reparsed[0] == stmt:
                    stmt = reparsed[0]
                else:
                    raw_parsed = [
                        s for s in sqlglot.parse(source_sql, dialect="duckdb") if s is not None
                    ]
                    if len(raw_parsed) == 1:
                        if raw_parsed[0] == stmt:
                            stmt = reparsed[0]
                        else:
                            sub_path = _find_matching_subtree_path(raw_parsed[0], stmt)
                            if sub_path is not None:
                                reparsed_sub = _follow_subtree_path(reparsed[0], sub_path)
                                if reparsed_sub is None or type(reparsed_sub) is not type(stmt):
                                    reparsed_sub = _find_matching_subtree_by_span(
                                        reparsed[0], stmt, exclude_root=bool(sub_path)
                                    )
                                if reparsed_sub is not None and type(reparsed_sub) is type(stmt):
                                    reparsed_sub.meta["duckdb_parsed_with_meta"] = True
                                    stmt = reparsed_sub
        except Exception:
            pass

    rules_list = list(table_rules or [])
    referenced_restricted: set[str] = set()
    for tbl in extract_tables(stmt):
        referenced_restricted.update(
            _effective_restricted_columns(tbl, pii_config, rules_list).keys()
        )

    root_scope = build_scope(stmt)
    if root_scope is None:
        return PiiAnalysis(
            referenced_restricted_columns=referenced_restricted,
            use_fallback_name_matching=bool(referenced_restricted),
        )

    analyzer = _PiiAnalyzer(
        root_scope,
        pii_config,
        rules_list,
        dialect=norm_dialect,
        source_sql=source_sql,
    )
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
        if norm_dialect == "duckdb":
            statements = _parse_duckdb_with_dot_spans(sql)
        else:
            parsed = sqlglot.parse(sql, dialect=norm_dialect)
            statements = [s for s in parsed if s is not None]
    except Exception:
        return PiiAnalysis()
    if not statements:
        return PiiAnalysis()
    return analyze_query_pii(
        statements[0],
        pii_config=pii_config,
        table_rules=table_rules,
        dialect=norm_dialect,
        source_sql=sql,
    )


def _hash_value(value: Any, *, salt: str) -> str:
    digest = hashlib.sha256((salt + str(value)).encode("utf-8")).hexdigest()[:16]
    return f"sha256:{digest}"


def _redact_cell(value: Any, *, mode: str, placeholder: str, salt: str) -> Any:
    if mode == "redact":
        return placeholder
    return _hash_value(value, salt=salt)


def _matches_expected_col_name(actual_lower: str, expected_lower: str) -> bool:
    """Return True if runtime column name ``actual_lower`` aligns with AST ``expected_lower``."""
    if actual_lower == expected_lower:
        return True
    return _matches_wildcard_restricted_name(actual_lower, {expected_lower})


def _column_matches_any_name(
    actual_lower: str,
    candidates: set[str],
    *,
    match_expr_variants: bool = False,
) -> bool:
    """Return True if ``actual_lower`` matches any name in ``candidates``."""
    if not candidates:
        return False
    if actual_lower in candidates:
        return True
    if _matches_wildcard_restricted_name(actual_lower, candidates):
        return True
    if match_expr_variants:
        for variant in _expr_name_variants(actual_lower):
            if variant in candidates or _matches_wildcard_restricted_name(variant, candidates):
                return True
    return False


def _matches_exact_or_dedup(actual: str, target: str) -> bool:
    """Return True if ``actual`` equals ``target`` or carries engine dedup suffixes on exact ``target``."""
    if actual == target:
        return True
    cur = actual
    while True:
        match = _SINGLE_DEDUP_SUFFIX_RE.match(cur)
        if not match:
            return False
        cur = match.group("base")
        if cur == target:
            return True


def _slot_matches_runtime_col(
    spec: _SlotExpectation,
    exact_col: str,
    norm_col: str,
    *,
    case_distinct_lowers: set[str],
    exact_cols: list[str],
    norm_cols: list[str],
) -> bool:
    """Return True if runtime column ``(exact_col, norm_col)`` matches ``spec`` at its expected slot.

    Strict for positional alignment: rejects engine deduplication suffixes (`_1`, `:1`),
    enforces exact case and whitespace for quoted aliases, and disambiguates case-distinct
    unquoted aliases when runtime columns preserve case.
    """
    raw_target = spec.raw_name if spec.raw_name is not None else spec.display_name
    if spec.output_name is not None:
        if spec.quoted and raw_target is not None:
            return exact_col == raw_target
        if exact_col != exact_col.strip():
            return False
        if (
            spec.output_name in case_distinct_lowers
            and raw_target is not None
            and any(r == raw_target for r in exact_cols)
        ):
            return exact_col == raw_target
        return exact_col.lower() == spec.output_name
    if spec.primary_generated_names:
        primary_set = {
            v for c in spec.primary_generated_names for v in _expr_name_variants(c)
        }
        if any(any(v in primary_set for v in _expr_name_variants(n)) for n in norm_cols):
            return any(v in primary_set for v in _expr_name_variants(norm_col))
    if spec.generated_names:
        cand_set = {v for c in spec.generated_names for v in _expr_name_variants(c)}
        return any(v in cand_set for v in _expr_name_variants(norm_col))
    return True


def _match_slot_columns(
    spec: _SlotExpectation,
    exact_cols: list[str],
    norm_cols: list[str],
) -> set[int]:
    """Find runtime column indices matching ``spec`` when ordinals are misaligned or unpositioned.

    - For quoted aliases (`spec.quoted=True`), matches exact case and whitespace (including
      exact dedup suffixes like `ID_1` / `ID:1`) first, falling back to trimmed case-insensitive
      matching only if no exact match exists (e.g. an upstream proxy stripped whitespace or folded case).
    - For unquoted aliases (`spec.quoted=False`), matches all case-folded and dedup-suffixed
      variants (fail-closed across dialect case-folding rules).
    - For unaliased expressions, prefers primary expression SQL names before falling back
      to secondary dialect-specific names.
    """
    raw_target = spec.raw_name if spec.raw_name is not None else spec.display_name
    if spec.output_name is not None:
        if spec.quoted and raw_target is not None:
            exact = {
                i
                for i, col in enumerate(exact_cols)
                if _matches_exact_or_dedup(col, raw_target)
            }
            if exact:
                return exact
            trimmed_lower = raw_target.strip().lower()
            if trimmed_lower:
                return {
                    i
                    for i, norm in enumerate(norm_cols)
                    if _matches_expected_col_name(norm, trimmed_lower)
                }
            return set()
        base_lower = spec.output_name.strip().lower()
        if not base_lower:
            return set()
        return {
            i
            for i, norm in enumerate(norm_cols)
            if _matches_expected_col_name(norm, base_lower)
        }
    if spec.primary_generated_names:
        primary_set = {
            v for c in spec.primary_generated_names for v in _expr_name_variants(c)
        }
        primary_matches = {
            i
            for i, norm in enumerate(norm_cols)
            if _column_matches_any_name(norm, primary_set, match_expr_variants=True)
        }
        if primary_matches:
            return primary_matches
    if spec.generated_names:
        cand_set = {v for c in spec.generated_names for v in _expr_name_variants(c)}
        return {
            i
            for i, norm in enumerate(norm_cols)
            if _column_matches_any_name(norm, cand_set, match_expr_variants=True)
        }
    return set()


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
        num_cols = len(columns)
        exact_cols = list(columns)
        norm_cols = [col_name.strip().lower() for col_name in columns]

        # Detect case-distinct output aliases (e.g. `AS "ID"` vs `AS "id"` or `AS ID` vs `AS id`).
        names_by_lower: dict[str, set[str]] = {}
        for spec in analysis.output_slots:
            raw_target = spec.raw_name if spec.raw_name is not None else spec.display_name
            if spec.output_name and raw_target is not None:
                names_by_lower.setdefault(spec.output_name, set()).add(raw_target)
        case_distinct_lowers = {k for k, v in names_by_lower.items() if len(v) > 1}

        # Verify AST exact-ordinal alignment against runtime columns before trusting ordinals
        # (upstream MCP dict rows can reorder keys or collapse duplicate alias keys).
        def _check_single_layout_alignment(
            layout_specs: list[_SlotExpectation],
            expected_count: int | None,
            *,
            fallback_expected_names: dict[int, str],
            fallback_from_end_names: dict[int, str],
        ) -> tuple[bool, bool]:
            l_names_by_lower: dict[str, set[str]] = {}
            for spec in layout_specs:
                raw_target = spec.raw_name if spec.raw_name is not None else spec.display_name
                if spec.output_name and raw_target is not None:
                    l_names_by_lower.setdefault(spec.output_name, set()).add(raw_target)
            l_case_distinct = {k for k, v in l_names_by_lower.items() if len(v) > 1}

            l_ord_aligned = True
            if expected_count is not None and num_cols != expected_count:
                l_ord_aligned = False
            if l_ord_aligned:
                if layout_specs:
                    for spec in layout_specs:
                        if spec.ordinal is None:
                            continue
                        if (
                            spec.ordinal < 0
                            or spec.ordinal >= num_cols
                            or not _slot_matches_runtime_col(
                                spec,
                                exact_cols[spec.ordinal],
                                norm_cols[spec.ordinal],
                                case_distinct_lowers=l_case_distinct,
                                exact_cols=exact_cols,
                                norm_cols=norm_cols,
                            )
                        ):
                            l_ord_aligned = False
                            break
                    if l_ord_aligned:
                        positioned_specs = [
                            s
                            for s in layout_specs
                            if s.ordinal is not None and 0 <= s.ordinal < num_cols
                        ]
                        for spec_r in positioned_specs:
                            if not spec_r.is_restricted:
                                continue
                            r_idx = spec_r.ordinal
                            assert r_idx is not None
                            for spec_u in positioned_specs:
                                if spec_u.is_restricted or spec_u.ordinal == r_idx:
                                    continue
                                u_idx = spec_u.ordinal
                                assert u_idx is not None
                                if (
                                    exact_cols[r_idx] != exact_cols[u_idx]
                                    and _slot_matches_runtime_col(
                                        spec_r,
                                        exact_cols[u_idx],
                                        norm_cols[u_idx],
                                        case_distinct_lowers=l_case_distinct,
                                        exact_cols=exact_cols,
                                        norm_cols=norm_cols,
                                    )
                                    and _slot_matches_runtime_col(
                                        spec_u,
                                        exact_cols[r_idx],
                                        norm_cols[r_idx],
                                        case_distinct_lowers=l_case_distinct,
                                        exact_cols=exact_cols,
                                        norm_cols=norm_cols,
                                    )
                                ):
                                    l_ord_aligned = False
                                    break
                            if not l_ord_aligned:
                                break
                else:
                    for exp_idx, exp_name in fallback_expected_names.items():
                        if exp_idx < 0 or exp_idx >= num_cols or not _matches_expected_col_name(
                            norm_cols[exp_idx], exp_name
                        ):
                            l_ord_aligned = False
                            break

            l_from_end_aligned = True
            if layout_specs:
                for spec in layout_specs:
                    if spec.from_end_offset is None:
                        continue
                    resolved = num_cols + spec.from_end_offset
                    if resolved < 0 or resolved >= num_cols or not _slot_matches_runtime_col(
                        spec,
                        exact_cols[resolved],
                        norm_cols[resolved],
                        case_distinct_lowers=l_case_distinct,
                        exact_cols=exact_cols,
                        norm_cols=norm_cols,
                    ):
                        l_from_end_aligned = False
                        break
            else:
                for exp_offset, exp_name in fallback_from_end_names.items():
                    resolved = num_cols + exp_offset
                    if resolved < 0 or resolved >= num_cols or not _matches_expected_col_name(
                        norm_cols[resolved], exp_name
                    ):
                        l_from_end_aligned = False
                        break
            return l_ord_aligned, l_from_end_aligned

        target_indices: set[int] = set()
        active_output_slots: list[_SlotExpectation] = analysis.output_slots
        active_expected_count: int | None = analysis.expected_projection_count

        if analysis.possible_output_layouts:
            matched_layouts: list[tuple[list[_SlotExpectation], int | None]] = []
            for cand_specs, cand_count in analysis.possible_output_layouts:
                cand_ord_ok, cand_end_ok = _check_single_layout_alignment(
                    cand_specs,
                    cand_count,
                    fallback_expected_names={},
                    fallback_from_end_names={},
                )
                if cand_ord_ok and cand_end_ok:
                    matched_layouts.append((cand_specs, cand_count))
            if matched_layouts:
                ordinals_aligned = True
                from_end_aligned = True
                active_output_slots = [
                    spec for specs, _cnt in matched_layouts for spec in specs
                ]
                active_expected_count = num_cols
                for specs, _cnt in matched_layouts:
                    for spec in specs:
                        if not spec.is_restricted:
                            continue
                        if spec.ordinal is not None and 0 <= spec.ordinal < num_cols:
                            target_indices.add(spec.ordinal)
                        elif (
                            spec.from_end_offset is not None
                            and 0 <= num_cols + spec.from_end_offset < num_cols
                        ):
                            target_indices.add(num_cols + spec.from_end_offset)
            else:
                ordinals_aligned = False
                from_end_aligned = False
                active_output_slots = [
                    spec
                    for specs, _cnt in analysis.possible_output_layouts
                    for spec in specs
                ]
                active_expected_count = None
        else:
            ordinals_aligned, from_end_aligned = _check_single_layout_alignment(
                analysis.output_slots,
                analysis.expected_projection_count,
                fallback_expected_names=analysis.expected_output_names,
                fallback_from_end_names=analysis.expected_from_end_names,
            )
            if ordinals_aligned:
                target_indices.update(
                    idx for idx in analysis.redacted_output_indices if 0 <= idx < num_cols
                )
            if from_end_aligned:
                for offset in analysis.redacted_from_end_offsets:
                    resolved = num_cols + offset
                    if 0 <= resolved < num_cols:
                        target_indices.add(resolved)

        span_covered_indices: set[int] = set()
        for left_prefix, right_suffix in analysis.unpositioned_spans:
            if ordinals_aligned and from_end_aligned:
                start = max(0, left_prefix)
                end = min(num_cols, num_cols - max(0, right_suffix))
            else:
                start, end = 0, num_cols
            for idx in range(start, end):
                target_indices.add(idx)
                span_covered_indices.add(idx)

        if analysis.redact_all_columns:
            target_indices.update(range(num_cols))

        if active_output_slots:
            for spec in active_output_slots:
                if spec.is_restricted and spec.ordinal is None and spec.from_end_offset is None:
                    target_indices.update(_match_slot_columns(spec, exact_cols, norm_cols))

        wildcard_matched_indices: set[int] = set()
        for idx, norm in enumerate(norm_cols):
            if _column_matches_any_name(norm, analysis.unpositioned_redacted_names):
                target_indices.add(idx)
            if analysis.wildcard_restricted_names and _matches_wildcard_restricted_name(
                norm, analysis.wildcard_restricted_names
            ):
                target_indices.add(idx)
                wildcard_matched_indices.add(idx)
            if (
                analysis.use_fallback_name_matching
                and norm in analysis.referenced_restricted_columns
            ):
                target_indices.add(idx)

        has_any_exposure_signal = bool(
            analysis.violations
            or analysis.redacted_output_indices
            or analysis.redacted_from_end_offsets
            or analysis.unpositioned_redacted_names
            or analysis.wildcard_restricted_names
            or analysis.unpositioned_spans
            or analysis.redact_all_columns
            or analysis.use_fallback_name_matching
        )

        is_misaligned = not ordinals_aligned or not from_end_aligned
        if has_any_exposure_signal and is_misaligned:
            if active_output_slots:
                for spec in active_output_slots:
                    if spec.is_restricted:
                        target_indices.update(_match_slot_columns(spec, exact_cols, norm_cols))
                if (
                    active_expected_count is not None
                    and not analysis.has_wildcard_exposure
                ):
                    unrestricted_matched: set[int] = set()
                    for spec in active_output_slots:
                        if spec.is_restricted:
                            continue
                        for idx in range(num_cols):
                            if _slot_matches_runtime_col(
                                spec,
                                exact_cols[idx],
                                norm_cols[idx],
                                case_distinct_lowers=case_distinct_lowers,
                                exact_cols=exact_cols,
                                norm_cols=norm_cols,
                            ):
                                unrestricted_matched.add(idx)
                    for idx in range(num_cols):
                        if idx not in unrestricted_matched:
                            target_indices.add(idx)
                if analysis.use_fallback_name_matching or analysis.has_wildcard_exposure:
                    for idx, norm in enumerate(norm_cols):
                        if _column_matches_any_name(norm, analysis.referenced_restricted_columns):
                            target_indices.add(idx)
            else:
                fallback_names: set[str] = (
                    set(analysis.redacted_output_names)
                    | set(analysis.unpositioned_redacted_names)
                    | set(analysis.wildcard_restricted_names)
                    | set(analysis.referenced_restricted_columns)
                )
                fallback_names.update(_compact_identifier(n) for n in list(fallback_names))
                for idx, norm in enumerate(norm_cols):
                    if _column_matches_any_name(norm, fallback_names):
                        target_indices.add(idx)

        # Defense-in-depth: verify per-slot that EVERY restricted non-wildcard output slot
        # matched at least one runtime column index. If any restricted slot could not be
        # matched (e.g. engine-specific generated name or reordered/renamed columns), fall
        # back to conservative redaction of all columns not provably unrestricted.
        if has_any_exposure_signal and not analysis.redact_all_columns:
            unmatched_restricted = False
            if active_output_slots:
                for spec in active_output_slots:
                    if not spec.is_restricted:
                        continue
                    slot_matched: set[int] = set()
                    if ordinals_aligned and spec.ordinal is not None and 0 <= spec.ordinal < num_cols:
                        slot_matched.add(spec.ordinal)
                    elif (
                        from_end_aligned
                        and spec.from_end_offset is not None
                        and 0 <= num_cols + spec.from_end_offset < num_cols
                    ):
                        slot_matched.add(num_cols + spec.from_end_offset)
                    else:
                        slot_matched.update(_match_slot_columns(spec, exact_cols, norm_cols))
                        if spec.is_dynamic_columns:
                            slot_matched.update(span_covered_indices)
                            slot_matched.update(wildcard_matched_indices)
                        elif span_covered_indices and not spec.output_name:
                            slot_matched.update(span_covered_indices)
                    if not (slot_matched & target_indices):
                        unmatched_restricted = True
                        break
            elif is_misaligned:
                for slot_candidates in analysis.restricted_slot_names:
                    if not slot_candidates:
                        unmatched_restricted = True
                        break
                    cand_set = set(slot_candidates) | {
                        _compact_identifier(c) for c in slot_candidates
                    }
                    if not any(_column_matches_any_name(norm, cand_set) for norm in norm_cols):
                        unmatched_restricted = True
                        break

            if unmatched_restricted or (is_misaligned and analysis.violations and not target_indices):
                if is_misaligned:
                    target_indices.update(range(num_cols))
                else:
                    # Redact every column not provably known to be an unrestricted slot.
                    provably_safe: set[int] = set()
                    restricted_names_lower: set[str] = (
                        set(analysis.redacted_output_names)
                        | set(analysis.unpositioned_redacted_names)
                        | set(analysis.wildcard_restricted_names)
                        | set(analysis.referenced_restricted_columns)
                    )
                    for spec in active_output_slots:
                        if spec.is_restricted:
                            continue
                        if spec.ordinal is not None and 0 <= spec.ordinal < num_cols:
                            if spec.ordinal not in target_indices:
                                provably_safe.add(spec.ordinal)
                        elif (
                            spec.from_end_offset is not None
                            and 0 <= num_cols + spec.from_end_offset < num_cols
                        ):
                            resolved = num_cols + spec.from_end_offset
                            if resolved not in target_indices:
                                provably_safe.add(resolved)
                        elif (
                            spec.output_name
                            and not analysis.has_wildcard_exposure
                            and spec.output_name not in restricted_names_lower
                        ):
                            for idx in _match_slot_columns(spec, exact_cols, norm_cols):
                                if idx not in target_indices:
                                    provably_safe.add(idx)
                    for idx in range(num_cols):
                        if idx not in provably_safe:
                            target_indices.add(idx)

        has_restricted_exposure = bool(target_indices or analysis.violations)
        if not has_restricted_exposure:
            return rows, raw_text, []

        mode = pii_config.redaction
        placeholder = pii_config.redact_placeholder
        salt = os.environ.get("SQLKEEPER_PII_HASH_SALT", "") if mode == "hash" else ""

        new_rows: list[list[Any]] = []
        extra_redacted_indices: set[int] = set()
        unaligned_redacted = False

        for row in rows:
            new_row = list(row)
            if len(new_row) != num_cols:
                # Defense-in-depth: an unaligned row (e.g. a wrapped dict from a proxy)
                # cannot be safely matched by column ordinal, so redact every non-null cell.
                for idx, cell in enumerate(new_row):
                    if cell is not None:
                        new_row[idx] = _redact_cell(
                            cell, mode=mode, placeholder=placeholder, salt=salt
                        )
                        unaligned_redacted = True
            else:
                for idx, cell in enumerate(new_row):
                    if cell is None:
                        continue
                    if idx in target_indices or isinstance(cell, dict):
                        new_row[idx] = _redact_cell(
                            cell, mode=mode, placeholder=placeholder, salt=salt
                        )
                        if idx not in target_indices:
                            extra_redacted_indices.add(idx)
            new_rows.append(new_row)

        if not target_indices and not extra_redacted_indices and not unaligned_redacted:
            return rows, raw_text, []

        reported_indices = target_indices | extra_redacted_indices
        if unaligned_redacted and not reported_indices:
            redacted_cols = list(columns)
        else:
            redacted_cols = [columns[idx] for idx in sorted(reported_indices)]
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
