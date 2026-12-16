"""Opt-in AST-based PII / restricted-column detection and result redaction."""

from __future__ import annotations

import hashlib
import os
import re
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
    by_name_positional_slots: list[_OutputSlot] | None = None
    by_name_width_slack: int = 0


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


def _apply_alias_columns(
    summary: _ScopeSummary,
    alias_cols: list[str] | list[tuple[str, bool]],
) -> _ScopeSummary:
    """Rename a scope summary's output slots when an explicit column alias list is present.

    - For non-wildcard scopes: apply partial or full alias lists positionally while
      preserving remaining unaliased slots.
    - For wildcard scopes: apply exact leading aliases before the first wildcard, and
      conservatively taint aliases at/after the wildcard with all wildcard/post-wildcard
      restricted origins because column ordinals are unknown from the AST alone.
    """
    if not alias_cols:
        return summary

    alias_specs: list[tuple[str, bool]] = [
        item if isinstance(item, tuple) else (item, False) for item in alias_cols
    ]

    if not summary.has_wildcard:
        base_slots = (
            summary.by_name_positional_slots
            if summary.by_name_positional_slots is not None
            else summary.slots
        )
        new_slots: list[_OutputSlot] = []
        for idx, slot in enumerate(base_slots):
            if idx < len(alias_specs):
                raw_alias, is_quoted = alias_specs[idx]
                alias_clean = raw_alias if is_quoted else raw_alias.strip()
                alias_lower = alias_clean.lower()
                renamed_slot = _OutputSlot(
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
            else:
                renamed_slot = _OutputSlot(
                    ordinal=slot.ordinal,
                    has_exact_ordinal=slot.has_exact_ordinal,
                    output_name=slot.output_name,
                    display_name=slot.display_name,
                    direct_origins=list(slot.direct_origins),
                    wildcard_origins=list(slot.wildcard_origins),
                    is_wildcard=slot.is_wildcard,
                    fixed_width=slot.fixed_width,
                    from_end_offset=slot.from_end_offset,
                    is_dynamic_columns=slot.is_dynamic_columns,
                    generated_names=slot.generated_names,
                    quoted=slot.quoted,
                    primary_generated_names=slot.primary_generated_names,
                )
            new_slots.append(renamed_slot)

        (
            named_direct,
            generated_direct,
            known_unrestricted_explicit,
            known_unrestricted_generated,
            unaliased_restricted_expr_origins,
        ) = _build_scope_slot_indices(new_slots)

        return _ScopeSummary(
            slots=new_slots,
            named_direct=named_direct,
            generated_direct=generated_direct,
            known_unrestricted_explicit=known_unrestricted_explicit,
            known_unrestricted_generated=known_unrestricted_generated,
            unaliased_restricted_expr_origins=unaliased_restricted_expr_origins,
            wildcards=list(summary.wildcards),
            has_wildcard=False,
            opaque_origins=list(summary.opaque_origins),
            opaque_wildcards=list(summary.opaque_wildcards),
            taints_all_outputs=summary.taints_all_outputs,
            unpositioned_spans=list(summary.unpositioned_spans),
            has_unpositioned_taint=summary.has_unpositioned_taint,
            by_name_positional_slots=(
                new_slots
                if (
                    summary.by_name_positional_slots is not None
                    or summary.by_name_width_slack > 0
                )
                else None
            ),
            by_name_width_slack=summary.by_name_width_slack,
        )

    # Wildcard scope with explicit column aliases:
    # Leading exact-ordinal slots before the first wildcard map positionally.
    first_wc_idx = 0
    for slot in summary.slots:
        if slot.has_exact_ordinal and not slot.is_wildcard and slot.fixed_width:
            first_wc_idx += 1
        else:
            break

    new_slots = []
    for idx, slot in enumerate(summary.slots):
        if idx < first_wc_idx and idx < len(alias_specs):
            raw_alias, is_quoted = alias_specs[idx]
            alias_clean = raw_alias if is_quoted else raw_alias.strip()
            alias_lower = alias_clean.lower()
            copied = _OutputSlot(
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
        else:
            copied = _OutputSlot(
                ordinal=slot.ordinal,
                has_exact_ordinal=slot.has_exact_ordinal,
                output_name=slot.output_name,
                display_name=slot.display_name,
                direct_origins=list(slot.direct_origins),
                wildcard_origins=list(slot.wildcard_origins),
                is_wildcard=slot.is_wildcard,
                fixed_width=slot.fixed_width,
                from_end_offset=slot.from_end_offset,
                is_dynamic_columns=slot.is_dynamic_columns,
                generated_names=slot.generated_names,
                quoted=slot.quoted,
                primary_generated_names=slot.primary_generated_names,
            )
        new_slots.append(copied)

    (
        named_direct,
        generated_direct,
        known_unrestricted_explicit,
        known_unrestricted_generated,
        unaliased_restricted_expr_origins,
    ) = _build_scope_slot_indices(new_slots)

    # Aliases at or after first_wc_idx have unknown alignment against wildcard / post-wildcard slots.
    post_wc_origins: list[_PiiOrigin] = list(summary.opaque_origins)
    post_wc_origins.extend(_wildcards_to_direct_origins(summary.wildcards))
    post_wc_origins.extend(_wildcards_to_direct_origins(summary.opaque_wildcards))
    for slot in summary.slots[first_wc_idx:]:
        post_wc_origins.extend(slot.direct_origins)
        post_wc_origins.extend(_wildcards_to_direct_origins(slot.wildcard_origins))
    post_wc_origins = _dedup_origins(post_wc_origins)

    for raw_alias, is_quoted in alias_specs[first_wc_idx:]:
        alias_clean = raw_alias if is_quoted else raw_alias.strip()
        alias_lower = alias_clean.lower()
        if not alias_lower:
            continue
        if post_wc_origins:
            named_direct[alias_lower] = _dedup_origins(
                [*named_direct.get(alias_lower, []), *post_wc_origins]
            )
        else:
            known_unrestricted_explicit.add(alias_lower)

    return _ScopeSummary(
        slots=new_slots,
        named_direct=named_direct,
        generated_direct=generated_direct,
        known_unrestricted_explicit=known_unrestricted_explicit,
        known_unrestricted_generated=known_unrestricted_generated,
        unaliased_restricted_expr_origins=unaliased_restricted_expr_origins,
        wildcards=list(summary.wildcards),
        has_wildcard=True,
        opaque_origins=list(summary.opaque_origins),
        opaque_wildcards=list(summary.opaque_wildcards),
        taints_all_outputs=summary.taints_all_outputs,
        unpositioned_spans=list(summary.unpositioned_spans),
        has_unpositioned_taint=summary.has_unpositioned_taint,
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
    return (
        slot_fps,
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
    return "".join(out).lower()


def _compact_identifier(name: str) -> str:
    """Return a lowercased expression name compacted outside quoted segments."""
    return _compact_sql_outside_quotes(name)


def _unquote_expr_name(name: str) -> str:
    """Return lowercased, whitespace-normalized expression name with ``"`` and `` ` `` stripped."""
    stripped = name.replace('"', "").replace("`", "")
    return " ".join(stripped.strip().split()).lower()


def _unquote_compact_expr_name(name: str) -> str:
    """Return quote-stripped expression name compacted only outside quoted segments."""
    return _compact_sql_outside_quotes(name).replace('"', "").replace("`", "")


def _expr_name_variants(name: str) -> tuple[str, ...]:
    """Return normalized lookup variants for an unaliased expression name."""
    variants: list[str] = []
    for cand in (
        " ".join(name.strip().split()).lower(),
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
    named_direct: dict[str, list[_PiiOrigin]] = {}
    generated_direct: dict[str, list[_PiiOrigin]] = {}
    known_unrestricted_explicit: set[str] = set()
    known_unrestricted_generated: set[str] = set()
    unaliased_restricted_expr_origins: list[_PiiOrigin] = []

    for slot in slots:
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
) -> bool:
    """Return True if ``col_lower`` matches a known unrestricted explicit or generated slot."""
    if col_lower in summary.known_unrestricted_explicit:
        return True
    if any(v in summary.known_unrestricted_generated for v in col_variants):
        return True
    slot_name_counts: dict[str, int] = {}
    for s in summary.slots:
        if s.output_name:
            slot_name_counts[s.output_name] = slot_name_counts.get(s.output_name, 0) + 1
    for u_name in summary.known_unrestricted_explicit:
        if (summary.has_wildcard or slot_name_counts.get(u_name, 0) > 1) and (
            _matches_wildcard_restricted_name(col_lower, {u_name})
        ):
            return True
    return False


def _strip_identifier_quotes(node: exp.Expression) -> exp.Expression:
    """Return a copy of ``node`` with ``quoted=False`` on all ``exp.Identifier`` nodes."""
    cloned = node.copy()
    for ident in cloned.find_all(exp.Identifier):
        ident.set("quoted", False)
    return cloned


def _unaliased_expr_name_groups(
    expr: exp.Expression,
    dialect: str | None = None,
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
        norm = " ".join(name.strip().split()).lower()
        if norm and norm not in target_seen:
            target_seen.add(norm)
            target.append(norm)
        compact = _compact_identifier(name)
        if compact and compact not in target_seen:
            target_seen.add(compact)
            target.append(compact)

    def _add_primary(name: str) -> None:
        # Preserve exact whitespace in `primary` so distinct aliases like
        # `"replace(email,'a','o')"` are not conflated with `replace(email, 'a', 'o')`.
        norm = " ".join(name.strip().split()).lower()
        if norm and norm not in primary_seen:
            primary_seen.add(norm)
            primary.append(norm)
        _add_to(candidates, seen, name)

    def _add_secondary(name: str) -> None:
        _add_to(candidates, seen, name)

    def _add_sql_forms(node: exp.Expression) -> list[str]:
        raw_forms: list[str] = []
        render_nodes: list[exp.Expression] = [node]
        if any(getattr(ident, "quoted", False) for ident in node.find_all(exp.Identifier)):
            render_nodes.append(_strip_identifier_quotes(node))

        for rnode in render_nodes:
            if dialect:
                try:
                    raw_forms.append(rnode.sql(dialect=dialect))
                except Exception:
                    pass
            try:
                raw_forms.append(rnode.sql())
            except Exception:
                pass

        expanded_forms: list[str] = []
        is_substr_call = isinstance(node, exp.Substring) and "start" in (node.meta or {})
        for form in raw_forms:
            lower_form = form.lower()
            if is_substr_call and lower_form.startswith("substring("):
                # Preserve exact SUBSTR(...) spelling without cross-polluting SUBSTRING(...)
                expanded_forms.append("substr(" + form[len("substring(") :])
            else:
                expanded_forms.append(form)
            if " as text)" in lower_form:
                expanded_forms.append(
                    re.sub(r"\s+as\s+text\)", " AS VARCHAR)", form, flags=re.IGNORECASE)
                )

        for form in expanded_forms:
            _add_primary(form)
            stripped = " ".join(form.strip().split())
            if stripped and not (stripped.startswith("(") and stripped.endswith(")")):
                _add_primary(f"({stripped})")
        return expanded_forms

    def _add_inner_secondary(inner_node: exp.Expression) -> None:
        inner: exp.Expression = inner_node
        while isinstance(inner, exp.Paren) and inner.this is not None:
            inner = inner.this
        if isinstance(inner, exp.Column) and inner.name:
            _add_secondary(inner.name)
        else:
            for inner_name in _unaliased_expr_names(inner, dialect):
                _add_secondary(inner_name)

    expanded = _add_sql_forms(expr)

    # Unwrap outer parentheses for engine-default naming rules
    unwrapped: exp.Expression = expr
    while isinstance(unwrapped, exp.Paren) and unwrapped.this is not None:
        unwrapped = unwrapped.this
    if unwrapped is not expr:
        expanded.extend(_add_sql_forms(unwrapped))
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


class _PiiAnalyzer:
    """Bottom-up scope lineage analyzer for restricted / PII column exposure."""

    def __init__(
        self,
        root_scope: Scope,
        pii_config: PiiConfig,
        table_rules: list[TableRule],
        *,
        dialect: str | None = None,
    ) -> None:
        self._root_scope = root_scope
        self._pii_config = pii_config
        self._table_rules = table_rules
        self._dialect = dialect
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
            for slot in summary.slots:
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
            col_variants = _expr_name_variants(col_lower)
            explicit_slot_names = {s.output_name for s in summary.slots if s.output_name}
            matched_restricted_direct = False

            if col_lower in summary.named_direct:
                origins.extend(summary.named_direct[col_lower])
                matched_restricted_direct = True
            else:
                # Primary generated expression names (direct SQL forms like `lower(email)`,
                # `COALESCE(email, "name")`) take precedence over unrestricted explicit
                # aliases ONLY on exact whitespace / quote-normalized matches (never
                # collapsing distinct whitespace like `"lower( email)"` into `lower(email)`).
                col_unquoted = _unquote_expr_name(col_lower)
                for slot in summary.slots:
                    if slot.is_wildcard or not slot.primary_generated_names:
                        continue
                    if not (slot.direct_origins or slot.wildcard_origins):
                        continue
                    prim_unquoted = {
                        _unquote_expr_name(pgn) for pgn in slot.primary_generated_names
                    }
                    if col_unquoted in prim_unquoted:
                        origins.extend(slot.direct_origins)
                        if slot.wildcard_origins:
                            origins.extend(_wildcards_to_direct_origins(slot.wildcard_origins))
                        matched_restricted_direct = True
                        break
                # Secondary dialect-generated names (e.g. PG `"btrim"` for `TRIM(email)`) apply
                # only when no known unrestricted explicit alias owns that exact name.
                if not matched_restricted_direct and col_lower not in summary.known_unrestricted_explicit:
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
                for s in summary.slots:
                    if s.output_name:
                        slot_name_counts[s.output_name] = (
                            slot_name_counts.get(s.output_name, 0) + 1
                        )
                    for gn in s.generated_names:
                        for variant in _expr_name_variants(gn):
                            gen_name_counts[variant] = gen_name_counts.get(variant, 0) + 1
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

            for slot in summary.slots:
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
                and not _is_known_unrestricted_col(col_lower, col_variants, summary)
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
                if not summary.has_wildcard and any(
                    slot.output_name == col_lower for slot in summary.slots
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
                    origins.extend(self._lookup_col_in_source(col_name, node, src))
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
            local_origins.extend(self._lookup_col_in_source(col_name, node, src))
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
                            include_global=True,
                            allow_unaliased_fallback=False,
                        )
                    )
            if not local_origins:
                col_variants = _expr_name_variants(col_name)
                known_unrestricted_somewhere = any(
                    isinstance(src, Scope)
                    and _is_known_unrestricted_col(
                        col_name, col_variants, self._source_summary(node, src)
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
                for slot in summary.slots:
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
            for slot in sub_summary.slots:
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
        use_positional_by_name: bool = False,
    ) -> tuple[list[_OutputSlot], bool, int, bool, bool, int]:
        """Expand ``*`` or ``t.*`` across ``target_sources``, honoring EXCLUDE/EXCEPT/REPLACE/RENAME.

        Returns ``(emitted_slots, has_unknown_wc, next_ordinal, taints_all, saw_by_name_positional, by_name_slack)``.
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
        saw_by_name_positional = False
        by_name_slack = 0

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
                prev_slack = by_name_slack
                if child_summary.by_name_positional_slots is not None:
                    saw_by_name_positional = True
                if not child_summary.has_wildcard:
                    # Child scope has fully known explicit slots -> expand each slot cleanly!
                    source_child_slots = (
                        child_summary.by_name_positional_slots
                        if (
                            use_positional_by_name
                            and child_summary.by_name_positional_slots is not None
                        )
                        else child_summary.slots
                    )
                    for child_slot in source_child_slots:
                        out_name = child_slot.output_name
                        if out_name and out_name in source_excluded:
                            continue
                        new_name = source_rename.get(out_name, out_name) if out_name else None
                        new_display = (
                            new_name
                            if (out_name and out_name in source_rename)
                            else child_slot.display_name
                        )
                        emitted_idx = len(emitted_slots)
                        emitted_slot = _OutputSlot(
                            ordinal=ordinal,
                            has_exact_ordinal=(
                                (not has_unknown_wc) and child_slot.has_exact_ordinal
                            ),
                            output_name=new_name,
                            display_name=new_display,
                            direct_origins=list(child_slot.direct_origins),
                            wildcard_origins=list(child_slot.wildcard_origins),
                            is_wildcard=False,
                            fixed_width=(not collapse_join_columns) and child_slot.fixed_width,
                            generated_names=child_slot.generated_names,
                            quoted=(
                                False
                                if (out_name and out_name in source_rename)
                                else child_slot.quoted
                            ),
                            primary_generated_names=child_slot.primary_generated_names,
                        )
                        emitted_slots.append(emitted_slot)
                        # If an earlier joined source inside this same `*` had BY NAME width
                        # slack (e.g. `SELECT * FROM q CROSS JOIN r`), propagate restricted
                        # origins of this source's columns left across `prev_slack`.
                        if (
                            use_positional_by_name
                            and prev_slack > 0
                            and (emitted_slot.direct_origins or emitted_slot.wildcard_origins)
                        ):
                            for t_idx in range(max(0, emitted_idx - prev_slack), emitted_idx):
                                emitted_slots[t_idx].direct_origins = _dedup_origins(
                                    [
                                        *emitted_slots[t_idx].direct_origins,
                                        *emitted_slot.direct_origins,
                                    ]
                                )
                                emitted_slots[t_idx].wildcard_origins = _merge_wildcards(
                                    [
                                        *emitted_slots[t_idx].wildcard_origins,
                                        *emitted_slot.wildcard_origins,
                                    ]
                                )
                        ordinal += 1
                if child_summary.by_name_positional_slots is not None:
                    by_name_slack += child_summary.by_name_width_slack
                if child_summary.has_wildcard:
                    # Identify exact leading and trailing fixed-width slots so positional
                    # offsets (such as trailing `LOWER(email)` after `*`) survive `SELECT * FROM (...)`.
                    leading_slots = [
                        s
                        for s in child_summary.slots
                        if s.has_exact_ordinal and s.fixed_width and not s.is_wildcard
                    ]
                    trailing_slots = [
                        s
                        for s in child_summary.slots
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
                                fixed_width=not collapse_join_columns,
                                generated_names=child_slot.generated_names,
                                quoted=(
                                    False
                                    if (out_name and out_name in source_rename)
                                    else child_slot.quoted
                                ),
                                primary_generated_names=child_slot.primary_generated_names,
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
                    for child_slot in child_summary.slots:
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
                                wildcard_origins=propagated_wcs,
                                is_wildcard=True,
                                fixed_width=False,
                                is_dynamic_columns=child_summary.has_unpositioned_taint,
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
                                is_wildcard=True,
                                fixed_width=False,
                                is_dynamic_columns=child_summary.has_unpositioned_taint,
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
                                fixed_width=not collapse_join_columns,
                                generated_names=child_slot.generated_names,
                                quoted=(
                                    False
                                    if (out_name and out_name in source_rename)
                                    else child_slot.quoted
                                ),
                                primary_generated_names=child_slot.primary_generated_names,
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
            saw_by_name_positional,
            by_name_slack,
        )

    def _summarize_select(self, scope: Scope) -> _ScopeSummary:
        expr = scope.expression
        assert isinstance(expr, exp.Select)
        selected = _safe_selected_sources(scope)

        collapse_join_cols = _select_has_column_collapsing_join(expr)

        def _build_select_slots(
            *, use_positional_by_name: bool
        ) -> tuple[list[_OutputSlot], bool, bool, bool, int]:
            built_slots: list[_OutputSlot] = []
            local_unknown_wc = False
            local_taints_all = False
            local_saw_by_name_pos = False
            local_ordinal = 0
            cumulative_slack = 0

            def _propagate_slot_across_slack(slot_ord: int, src_slot: _OutputSlot) -> None:
                if cumulative_slack <= 0 or src_slot.is_wildcard:
                    return
                if not (src_slot.direct_origins or src_slot.wildcard_origins):
                    return
                for t_ord in range(max(0, slot_ord - cumulative_slack), slot_ord):
                    if 0 <= t_ord < len(built_slots):
                        built_slots[t_ord].direct_origins = _dedup_origins(
                            [*built_slots[t_ord].direct_origins, *src_slot.direct_origins]
                        )
                        built_slots[t_ord].wildcard_origins = _merge_wildcards(
                            [*built_slots[t_ord].wildcard_origins, *src_slot.wildcard_origins]
                        )

            for proj in expr.expressions:
                if isinstance(proj, exp.Star):
                    star_targets = [(key, node, src) for key, (node, src) in selected.items()]
                    start_ord = local_ordinal
                    (
                        star_slots,
                        local_unknown_wc,
                        local_ordinal,
                        star_taints_all,
                        star_by_name_pos,
                        star_slack,
                    ) = self._expand_star_into_slots(
                        proj,
                        star_targets,
                        scope,
                        saw_unknown_wildcard=local_unknown_wc,
                        next_ordinal=local_ordinal,
                        collapse_join_columns=collapse_join_cols,
                        use_positional_by_name=use_positional_by_name,
                    )
                    local_taints_all = local_taints_all or star_taints_all
                    local_saw_by_name_pos = local_saw_by_name_pos or star_by_name_pos
                    built_slots.extend(star_slots)
                    if use_positional_by_name and cumulative_slack > 0:
                        for offset, s_slot in enumerate(star_slots):
                            _propagate_slot_across_slack(start_ord + offset, s_slot)
                    cumulative_slack += star_slack
                    continue

                if isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star):
                    qual_parts = _column_qualifier_parts(proj)
                    matched_sources = [
                        (key, node, src)
                        for key, (node, src) in selected.items()
                        if qual_parts and _source_matches_qualifier(key, node, src, qual_parts)
                    ]
                    start_ord = local_ordinal
                    (
                        star_slots,
                        local_unknown_wc,
                        local_ordinal,
                        star_taints_all,
                        star_by_name_pos,
                        star_slack,
                    ) = self._expand_star_into_slots(
                        proj.this,
                        matched_sources,
                        scope,
                        saw_unknown_wildcard=local_unknown_wc,
                        next_ordinal=local_ordinal,
                        use_positional_by_name=use_positional_by_name,
                    )
                    local_taints_all = local_taints_all or star_taints_all
                    local_saw_by_name_pos = local_saw_by_name_pos or star_by_name_pos
                    built_slots.extend(star_slots)
                    if use_positional_by_name and cumulative_slack > 0:
                        for offset, s_slot in enumerate(star_slots):
                            _propagate_slot_across_slack(start_ord + offset, s_slot)
                    cumulative_slack += star_slack
                    continue

                # Regular projection expression
                if isinstance(proj, exp.Alias) and proj.alias:
                    alias_node = proj.args.get("alias")
                    is_quoted = bool(getattr(alias_node, "quoted", False))
                    display_name: str | None = proj.alias if is_quoted else proj.alias.strip()
                    output_name: str | None = display_name.lower() if display_name else None
                    target_expr = proj.this
                    primary_generated_names: tuple[str, ...] = ()
                    generated_names: tuple[str, ...] = ()
                elif isinstance(proj, exp.Column) and proj.name:
                    is_quoted = bool(getattr(proj.this, "quoted", False))
                    display_name = proj.name if is_quoted else proj.name.strip()
                    output_name = display_name.lower() if display_name else None
                    target_expr = proj
                    primary_generated_names = ()
                    generated_names = ()
                else:
                    is_quoted = False
                    display_name = None
                    output_name = None
                    target_expr = proj
                    primary_generated_names, generated_names = _unaliased_expr_name_groups(
                        target_expr, self._dialect
                    )

                direct_origins, expr_wildcards, has_dyn_cols = self._collect_expr_origins(
                    target_expr, scope
                )
                if has_dyn_cols:
                    local_unknown_wc = True
                new_slot = _OutputSlot(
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
                )
                built_slots.append(new_slot)
                if use_positional_by_name:
                    _propagate_slot_across_slack(local_ordinal, new_slot)
                local_ordinal += 1
            return (
                built_slots,
                local_unknown_wc,
                local_taints_all,
                local_saw_by_name_pos,
                cumulative_slack,
            )

        slots, saw_unknown_wc, taints_all, saw_by_name_pos, _ = _build_select_slots(
            use_positional_by_name=False
        )
        select_by_name_positional_slots: list[_OutputSlot] | None = None
        select_by_name_slack = 0
        if saw_by_name_pos:
            pos_slots, _, pos_taints, _, pos_slack = _build_select_slots(
                use_positional_by_name=True
            )
            select_by_name_positional_slots = pos_slots
            select_by_name_slack = max(pos_slack, max(0, len(pos_slots) - len(slots)))
            taints_all = taints_all or pos_taints
        wildcards: list[_WildcardOrigin] = []

        # Compute right-anchored negative offsets (`from_end_offset`) for trailing fixed-width slots
        # after any unknown-width wildcard (e.g. `SELECT *, LOWER(email) FROM users` -> offset -1).
        right_offset = -1
        for slot in reversed(slots):
            if not slot.fixed_width or slot.is_wildcard:
                break
            if not slot.has_exact_ordinal:
                slot.from_end_offset = right_offset
            right_offset -= 1

        # Compute fixed prefix/suffix counts for any ambiguous unpositioned tainted slots
        left_fixed_prefix = 0
        for slot in slots:
            if slot.fixed_width and not slot.is_wildcard and slot.has_exact_ordinal:
                left_fixed_prefix += 1
            else:
                break
        right_fixed_suffix = 0
        for slot in reversed(slots):
            if slot.fixed_width and not slot.is_wildcard:
                right_fixed_suffix += 1
            else:
                break

        unpositioned_spans: list[tuple[int, int]] = []
        for slot in slots:
            is_tainted = bool(slot.direct_origins or slot.wildcard_origins)
            if not is_tainted:
                continue
            if slot.is_dynamic_columns or (
                not slot.is_wildcard
                and not slot.has_exact_ordinal
                and slot.from_end_offset is None
                and not slot.output_name
            ):
                unpositioned_spans.append((left_fixed_prefix, right_fixed_suffix))

        (
            named_direct,
            generated_direct,
            known_unrestricted_explicit,
            known_unrestricted_generated,
            unaliased_restricted_expr_origins,
        ) = _build_scope_slot_indices(slots)
        for slot in slots:
            if slot.wildcard_origins:
                wildcards.extend(slot.wildcard_origins)

        summary = _ScopeSummary(
            slots=slots,
            named_direct=named_direct,
            generated_direct=generated_direct,
            known_unrestricted_explicit=known_unrestricted_explicit,
            known_unrestricted_generated=known_unrestricted_generated,
            unaliased_restricted_expr_origins=unaliased_restricted_expr_origins,
            wildcards=_merge_wildcards(wildcards),
            has_wildcard=saw_unknown_wc,
            taints_all_outputs=taints_all,
            unpositioned_spans=unpositioned_spans,
            has_unpositioned_taint=bool(unpositioned_spans),
            by_name_positional_slots=select_by_name_positional_slots,
            by_name_width_slack=select_by_name_slack,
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
        by_name_positional_slots: list[_OutputSlot] | None = None
        by_name_width_slack = 0

        if by_name:
            # Align by output column name (DuckDB UNION BY NAME), matching ONLY by explicit
            # output names or primary expression SQL names (never secondary dialect aliases
            # such as PostgreSQL's `"lower"` or `"?column?"`), so distinct columns like
            # `id AS lower` and `lower(email)` stay separate slots.
            left_names = [s.output_name for s in left.slots if not s.is_wildcard and s.output_name]
            has_dup_names = len(left_names) != len(set(left_names))

            def _build_by_name_slots(
                *,
                allow_explicit_unaliased_merge: bool,
                match_unquoted_exact: bool = False,
            ) -> tuple[
                list[_OutputSlot],
                bool,
                dict[tuple[int, int], tuple[list[int], bool, int]],
                list[int],
                dict[int, int],
            ]:
                """Build BY NAME output slots and track per-branch-slot merge metadata.

                Returns ``(slots, taints_all, slot_trace, built_amb_before)`` where
                ``slot_trace[(b_idx, s_idx)]`` records
                ``(matched_ordinals, was_ambiguous_merge, ambiguous_merges_before)``.
                """
                by_explicit: dict[str, _OutputSlot] = {}
                by_explicit_unquoted: dict[str, list[_OutputSlot]] = {}
                by_unaliased: dict[str, _OutputSlot] = {}
                by_unaliased_unquoted: dict[str, list[_OutputSlot]] = {}
                built: list[_OutputSlot] = []
                built_amb_before: list[int] = []
                local_taints_all = False
                slot_trace: dict[tuple[int, int], tuple[list[int], bool, int]] = {}
                ambiguous_merges_so_far = 0

                def _exact_unaliased_forms(s: _OutputSlot) -> list[str]:
                    forms: list[str] = []
                    for item in s.primary_generated_names:
                        norm = item.lower()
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

                def _register_unquoted(
                    mapping: dict[str, list[_OutputSlot]], key: str, target: _OutputSlot
                ) -> None:
                    bucket = mapping.setdefault(key, [])
                    if target not in bucket:
                        bucket.append(target)

                amb_before_branch: dict[int, int] = {}

                for b_idx, branch in enumerate(branches):
                    amb_before_branch[b_idx] = ambiguous_merges_so_far
                    iter_slots = (
                        branch.by_name_positional_slots
                        if (
                            not allow_explicit_unaliased_merge
                            and branch.by_name_positional_slots is not None
                        )
                        else branch.slots
                    )
                    for s_idx, slot in enumerate(iter_slots):
                        if slot.is_wildcard:
                            continue
                        matched_slots: list[_OutputSlot] = []
                        was_ambiguous_merge = False
                        if slot.output_name:
                            exact_hit = by_explicit.get(slot.output_name)
                            if exact_hit is not None:
                                matched_slots.append(exact_hit)
                            if not matched_slots and allow_explicit_unaliased_merge:
                                un_hit = by_unaliased.get(slot.output_name)
                                if un_hit is not None:
                                    matched_slots.append(un_hit)
                                    was_ambiguous_merge = True
                                if match_unquoted_exact:
                                    for cand in by_unaliased_unquoted.get(
                                        _unquote_expr_name(slot.output_name), []
                                    ):
                                        if cand not in matched_slots:
                                            matched_slots.append(cand)
                                            was_ambiguous_merge = True
                        elif slot.primary_generated_names:
                            un_forms = _exact_unaliased_forms(slot)
                            for form in un_forms:
                                un_hit = by_unaliased.get(form)
                                if un_hit is not None:
                                    matched_slots.append(un_hit)
                                    break
                            if not matched_slots and allow_explicit_unaliased_merge:
                                for form in un_forms:
                                    exp_hit = by_explicit.get(form)
                                    if exp_hit is not None and exp_hit not in matched_slots:
                                        matched_slots.append(exp_hit)
                                        was_ambiguous_merge = True
                                if match_unquoted_exact:
                                    for uform in _unquoted_unaliased_forms(slot):
                                        for cand in by_explicit_unquoted.get(uform, []):
                                            if cand not in matched_slots:
                                                matched_slots.append(cand)
                                                was_ambiguous_merge = True

                        amb_before = ambiguous_merges_so_far
                        if matched_slots:
                            if was_ambiguous_merge:
                                ambiguous_merges_so_far += 1
                            existing = matched_slots[0]
                            for target_slot in matched_slots:
                                target_slot.direct_origins = _dedup_origins(
                                    [*target_slot.direct_origins, *slot.direct_origins]
                                )
                                target_slot.wildcard_origins = _merge_wildcards(
                                    [*target_slot.wildcard_origins, *slot.wildcard_origins]
                                )
                            if existing.output_name is None and slot.output_name:
                                existing.output_name = slot.output_name
                                existing.display_name = slot.display_name
                                existing.quoted = slot.quoted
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
                            if slot.output_name:
                                by_explicit.setdefault(slot.output_name, existing)
                                _register_unquoted(
                                    by_explicit_unquoted,
                                    _unquote_expr_name(slot.output_name),
                                    existing,
                                )
                            for form in _exact_unaliased_forms(slot):
                                by_unaliased.setdefault(form, existing)
                            for uform in _unquoted_unaliased_forms(slot):
                                _register_unquoted(by_unaliased_unquoted, uform, existing)
                            slot_trace[(b_idx, s_idx)] = (
                                [m.ordinal for m in matched_slots],
                                was_ambiguous_merge,
                                amb_before,
                            )
                        else:
                            exact = (not any_wc) and (not has_dup_names)
                            new_slot = _OutputSlot(
                                ordinal=len(built),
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
                            )
                            built.append(new_slot)
                            built_amb_before.append(amb_before)
                            if slot.output_name:
                                by_explicit[slot.output_name] = new_slot
                                _register_unquoted(
                                    by_explicit_unquoted,
                                    _unquote_expr_name(slot.output_name),
                                    new_slot,
                                )
                            for form in _exact_unaliased_forms(slot):
                                by_unaliased.setdefault(form, new_slot)
                            for uform in _unquoted_unaliased_forms(slot):
                                _register_unquoted(by_unaliased_unquoted, uform, new_slot)
                            if (
                                (slot.direct_origins or slot.wildcard_origins)
                                and not exact
                                and not slot.output_name
                                and not slot.primary_generated_names
                            ):
                                local_taints_all = True
                            slot_trace[(b_idx, s_idx)] = ([new_slot.ordinal], False, amb_before)
                    # Carry forward any internal BY NAME width slack from this branch
                    # (e.g. `SELECT * FROM q` where `q` is an inner UNION BY NAME) so all
                    # slots added by subsequent branches inherit its positional uncertainty.
                    ambiguous_merges_so_far += branch.by_name_width_slack
                return built, local_taints_all, slot_trace, built_amb_before, amb_before_branch

            slots, local_taints, merged_trace, merged_amb_before, merged_amb_before_branch = (
                _build_by_name_slots(
                    allow_explicit_unaliased_merge=True,
                    match_unquoted_exact=True,
                )
            )
            # Always compute the conservative positional layout whenever any explicit alias
            # could ambiguously merge with an unaliased expression under BY NAME (or when
            # an input branch already carries `by_name_positional_slots` through `SELECT *`)
            # so derived-table aliases, CTE consumer aliases, `SELECT *` wrappers, chained
            # BY NAME unions, and outer positional `UNION ALL` all soundly cover every one
            # of the `2^K` possible DuckDB merge outcomes.
            unmerged_slots, unmerged_taints, unmerged_trace, _, _ = _build_by_name_slots(
                allow_explicit_unaliased_merge=False,
                match_unquoted_exact=False,
            )
            if len(unmerged_slots) != len(slots) or any(
                b.by_name_positional_slots is not None for b in branches
            ):
                for b_idx, branch in enumerate(branches):
                    if branch.by_name_positional_slots is not None:
                        outer_merges_in_branch = sum(
                            1
                            for (bi, _), (_, was_amb, _) in merged_trace.items()
                            if bi == b_idx and was_amb
                        )
                        branch_amb = (
                            merged_amb_before_branch.get(b_idx, 0) + outer_merges_in_branch
                        )
                        # Also collect any earlier merged target ordinals matched by this branch
                        branch_merged_targets: list[int] = []
                        for (bi, _), (m_ords, was_amb, _) in merged_trace.items():
                            if bi == b_idx and was_amb:
                                branch_merged_targets.extend(m_ords)
                        for s_idx, src_slot in enumerate(branch.by_name_positional_slots):
                            if src_slot.is_wildcard:
                                continue
                            if not (src_slot.direct_origins or src_slot.wildcard_origins):
                                continue
                            u_info = unmerged_trace.get((b_idx, s_idx))
                            if u_info is None:
                                continue
                            u_ord = u_info[0][0]
                            target_ords = set(range(max(0, u_ord - branch_amb), u_ord + 1))
                            # If a genuinely restricted slot in `branch.slots` (not merely
                            # slack-tainted in `by_name_positional_slots`) merged into an
                            # earlier branch slot by name, include that earlier slot's ordinals.
                            if src_slot in branch.slots or any(
                                (bs.direct_origins or bs.wildcard_origins)
                                and (
                                    (
                                        src_slot.output_name
                                        and bs.output_name == src_slot.output_name
                                    )
                                    or (
                                        src_slot.primary_generated_names
                                        and bs.primary_generated_names
                                        == src_slot.primary_generated_names
                                    )
                                )
                                for bs in branch.slots
                            ):
                                src_keys: set[str] = set()
                                if src_slot.output_name:
                                    src_keys.add(_unquote_expr_name(src_slot.output_name))
                                for pgn in src_slot.primary_generated_names:
                                    src_keys.add(_unquote_expr_name(pgn))
                                if src_keys and branch_merged_targets:
                                    for m_ord in branch_merged_targets:
                                        if 0 <= m_ord < len(slots):
                                            m_slot = slots[m_ord]
                                            m_keys = {
                                                *(
                                                    [_unquote_expr_name(m_slot.output_name)]
                                                    if m_slot.output_name
                                                    else []
                                                ),
                                                *(
                                                    _unquote_expr_name(p)
                                                    for p in m_slot.primary_generated_names
                                                ),
                                            }
                                            if src_keys & m_keys and m_ord < len(merged_amb_before):
                                                target_ords.update(
                                                    range(
                                                        m_ord,
                                                        m_ord + merged_amb_before[m_ord] + 1,
                                                    )
                                                )
                            for t_ord in target_ords:
                                if 0 <= t_ord < len(unmerged_slots):
                                    unmerged_slots[t_ord].direct_origins = _dedup_origins(
                                        [
                                            *unmerged_slots[t_ord].direct_origins,
                                            *src_slot.direct_origins,
                                        ]
                                    )
                                    unmerged_slots[t_ord].wildcard_origins = _merge_wildcards(
                                        [
                                            *unmerged_slots[t_ord].wildcard_origins,
                                            *src_slot.wildcard_origins,
                                        ]
                                    )
                        continue
                    for s_idx, src_slot in enumerate(branch.slots):
                        if src_slot.is_wildcard:
                            continue
                        if not (src_slot.direct_origins or src_slot.wildcard_origins):
                            continue
                        m_info = merged_trace.get((b_idx, s_idx))
                        u_info = unmerged_trace.get((b_idx, s_idx))
                        if m_info is None or u_info is None:
                            continue
                        m_ords, was_amb_merge, amb_before = m_info
                        u_ords, _, _ = u_info
                        u_ord = u_ords[0]
                        target_ords = set(range(max(0, u_ord - amb_before), u_ord + 1))
                        if was_amb_merge:
                            for m_ord in m_ords:
                                if 0 <= m_ord < len(merged_amb_before):
                                    target_ords.update(
                                        range(m_ord, m_ord + merged_amb_before[m_ord] + 1)
                                    )
                        for t_ord in target_ords:
                            if 0 <= t_ord < len(unmerged_slots):
                                unmerged_slots[t_ord].direct_origins = _dedup_origins(
                                    [
                                        *unmerged_slots[t_ord].direct_origins,
                                        *src_slot.direct_origins,
                                    ]
                                )
                                unmerged_slots[t_ord].wildcard_origins = _merge_wildcards(
                                    [
                                        *unmerged_slots[t_ord].wildcard_origins,
                                        *src_slot.wildcard_origins,
                                    ]
                                )
                by_name_positional_slots = unmerged_slots
                by_name_width_slack = max(0, len(unmerged_slots) - len(slots))
                local_taints = local_taints or unmerged_taints
            if local_taints:
                taints_all = True

            # Prevent secondary dialect names (e.g. PG `"lower"`) on an unaliased BY NAME
            # expression slot (`lower(email)`) from colliding with a distinct explicit slot
            # (`id AS lower`) in the same UNION BY NAME result.
            explicit_by_name_cols = {
                s.output_name for s in slots if not s.is_wildcard and s.output_name
            }
            if explicit_by_name_cols:
                for slot in slots:
                    if not slot.is_wildcard and slot.output_name is None and slot.primary_generated_names:
                        prim_set = set(slot.primary_generated_names)
                        slot.generated_names = tuple(
                            gn
                            for gn in slot.generated_names
                            if gn in prim_set or gn not in explicit_by_name_cols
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

            left_exact = _positional_branch_slots(left, left.slots)
            right_exact = _positional_branch_slots(right, right.slots)
            right_pos_exact = (
                _positional_branch_slots(right, right.by_name_positional_slots)
                if right.by_name_positional_slots is not None
                else []
            )
            max_exact = max(len(left_exact), len(right_exact))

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
                right_direct = [o for s in right.slots for o in s.direct_origins]
                if right_direct:
                    opaque_origins = _dedup_origins([*opaque_origins, *right_direct])

            slots = []
            for idx in range(max_exact):
                l_slot = left_exact[idx] if idx < len(left_exact) else None
                r_slot = right_exact[idx] if idx < len(right_exact) else None
                r_pos_slot = right_pos_exact[idx] if idx < len(right_pos_exact) else None
                # When `left` has BY NAME width slack (e.g. `abs("id")` vs `abs(id)` may not
                # merge), `left.slots[idx]` (such as `name`) can land at any runtime index in
                # `[idx, idx + left.by_name_width_slack]`, aligning with those right slots too!
                extra_right_direct: list[_PiiOrigin] = []
                extra_right_wcs: list[_WildcardOrigin] = []
                if l_slot is not None and left.by_name_width_slack > 0 and idx > 0:
                    for r_shift_idx in range(idx + 1, idx + left.by_name_width_slack + 1):
                        if r_shift_idx < len(right_exact):
                            extra_right_direct.extend(right_exact[r_shift_idx].direct_origins)
                            extra_right_wcs.extend(right_exact[r_shift_idx].wildcard_origins)
                        if r_shift_idx < len(right_pos_exact):
                            extra_right_direct.extend(right_pos_exact[r_shift_idx].direct_origins)
                            extra_right_wcs.extend(right_pos_exact[r_shift_idx].wildcard_origins)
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
                slot_quoted = (
                    l_slot.quoted
                    if l_slot is not None
                    else (r_slot.quoted if r_slot is not None else False)
                )
                prim_gen_names = (
                    l_slot.primary_generated_names
                    if l_slot is not None
                    else (r_slot.primary_generated_names if r_slot is not None else ())
                )
                gen_names = (
                    l_slot.generated_names
                    if l_slot is not None
                    else (r_slot.generated_names if r_slot is not None else ())
                )
                direct = _dedup_origins(
                    [
                        *(l_slot.direct_origins if l_slot else []),
                        *(r_slot.direct_origins if r_slot else []),
                        *(r_pos_slot.direct_origins if r_pos_slot else []),
                        *extra_right_direct,
                    ]
                )
                slot_wcs = _merge_wildcards(
                    [
                        *(l_slot.wildcard_origins if l_slot else []),
                        *(r_slot.wildcard_origins if r_slot else []),
                        *(r_pos_slot.wildcard_origins if r_pos_slot else []),
                        *extra_right_wcs,
                        *merged_wildcards,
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
                        fixed_width=True,
                        generated_names=gen_names,
                        quoted=slot_quoted,
                        primary_generated_names=prim_gen_names,
                    )
                )

            # When either branch carries ambiguous UNION BY NAME positional slots, also build
            # `by_name_positional_slots` over the expanded layouts so outer positional aliases
            # `z(a, b, c)` or outer `SELECT *` preserve every shifted restricted column.
            if (
                left.by_name_positional_slots is not None
                or right.by_name_positional_slots is not None
            ):
                left_pos = _positional_branch_slots(
                    left,
                    left.by_name_positional_slots
                    if left.by_name_positional_slots is not None
                    else left.slots,
                )
                right_pos = _positional_branch_slots(
                    right,
                    right.by_name_positional_slots
                    if right.by_name_positional_slots is not None
                    else right.slots,
                )
                max_pos = max(len(left_pos), len(right_pos))
                pos_slots: list[_OutputSlot] = []
                for idx in range(max_pos):
                    lp = left_pos[idx] if idx < len(left_pos) else None
                    rp = right_pos[idx] if idx < len(right_pos) else None
                    pos_slots.append(
                        _OutputSlot(
                            ordinal=idx,
                            has_exact_ordinal=True,
                            output_name=lp.output_name if lp is not None else (rp.output_name if rp is not None else None),
                            display_name=lp.display_name if lp is not None else (rp.display_name if rp is not None else None),
                            direct_origins=_dedup_origins(
                                [
                                    *(lp.direct_origins if lp else []),
                                    *(rp.direct_origins if rp else []),
                                ]
                            ),
                            wildcard_origins=_merge_wildcards(
                                [
                                    *(lp.wildcard_origins if lp else []),
                                    *(rp.wildcard_origins if rp else []),
                                    *merged_wildcards,
                                ]
                            ),
                            is_wildcard=False,
                            fixed_width=True,
                            generated_names=lp.generated_names if lp is not None else (rp.generated_names if rp is not None else ()),
                            quoted=lp.quoted if lp is not None else (rp.quoted if rp is not None else False),
                            primary_generated_names=lp.primary_generated_names if lp is not None else (rp.primary_generated_names if rp is not None else ()),
                        )
                    )
                if left.by_name_width_slack > 0:
                    for r_idx, rp in enumerate(right_pos):
                        if not (rp.direct_origins or rp.wildcard_origins):
                            continue
                        for t_ord in range(r_idx, min(len(pos_slots), r_idx + left.by_name_width_slack + 1)):
                            pos_slots[t_ord].direct_origins = _dedup_origins(
                                [*pos_slots[t_ord].direct_origins, *rp.direct_origins]
                            )
                            pos_slots[t_ord].wildcard_origins = _merge_wildcards(
                                [*pos_slots[t_ord].wildcard_origins, *rp.wildcard_origins]
                            )
                by_name_positional_slots = pos_slots
                by_name_width_slack = max(
                    left.by_name_width_slack,
                    right.by_name_width_slack,
                    max(0, len(pos_slots) - len(slots)),
                )

            # Carry forward any non-exact direct slots (after a wildcard in either branch)
            for branch in (left, right):
                if not branch.has_wildcard:
                    continue
                for s in branch.slots:
                    if (
                        not s.has_exact_ordinal
                        and not s.is_wildcard
                        and (s.direct_origins or s.wildcard_origins)
                    ):
                        # If we know the right-anchored offset and left has fixed slots, attach directly
                        if (
                            s.from_end_offset is not None
                            and not left.has_wildcard
                            and 0 <= len(slots) + s.from_end_offset < len(slots)
                        ):
                            target = slots[len(slots) + s.from_end_offset]
                            target.direct_origins = _dedup_origins(
                                [*target.direct_origins, *s.direct_origins]
                            )
                            target.wildcard_origins = _merge_wildcards(
                                [*target.wildcard_origins, *s.wildcard_origins]
                            )
                        else:
                            slots.append(
                                _OutputSlot(
                                    ordinal=len(slots),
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
                                )
                            )
                            if s.from_end_offset is None:
                                taints_all = True
                                if s.direct_origins:
                                    opaque_origins = _dedup_origins(
                                        [*opaque_origins, *s.direct_origins]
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
                        fixed_width=False,
                    )
                )

        (
            named_direct,
            generated_direct,
            known_unrestricted_explicit,
            known_unrestricted_generated,
            unaliased_restricted_expr_origins,
        ) = _build_scope_slot_indices(slots)

        if by_name:
            # When an explicit alias in one BY NAME branch matches the EXACT primary SQL
            # expression name of a restricted unaliased slot in another branch (e.g.
            # `id AS "lower(email)"` + `lower(email)`), DuckDB merges them into one column
            # at runtime. Mark that exact name restricted in `named_direct` for by-name
            # outer lookups while keeping separate positional slots for `z(a, b)` aliasing.
            for s_un in slots:
                if s_un.is_wildcard or s_un.output_name is not None or not s_un.primary_generated_names:
                    continue
                un_origins = _dedup_origins(
                    [
                        *s_un.direct_origins,
                        *(
                            _wildcards_to_direct_origins(s_un.wildcard_origins)
                            if s_un.wildcard_origins
                            else []
                        ),
                    ]
                )
                if not un_origins:
                    continue
                exact_prim_variants = {
                    v for pgn in s_un.primary_generated_names for v in _expr_name_variants(pgn)
                }
                for s_exp in slots:
                    if s_exp.is_wildcard or not s_exp.output_name:
                        continue
                    # Match when an explicit alias equals the unaliased expression's exact
                    # SQL form OR quote-only variant (e.g. `"COALESCE(email, ""name"")"` vs
                    # `COALESCE(email, name)`), without collapsing extra internal whitespace
                    # like `"lower( email)"`.
                    if s_exp.output_name in s_un.primary_generated_names or (
                        _unquote_expr_name(s_exp.output_name) in exact_prim_variants
                        and _unquote_expr_name(s_exp.output_name)
                        == _unquote_expr_name(s_un.primary_generated_names[0])
                    ):
                        named_direct[s_exp.output_name] = _dedup_origins(
                            [*named_direct.get(s_exp.output_name, []), *un_origins]
                        )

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
            by_name_positional_slots=by_name_positional_slots,
            by_name_width_slack=by_name_width_slack,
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
        seen_wildcards: set[tuple[str, str | None, tuple[str, ...]]] = set()
        has_wildcard_exposure = False

        all_exact_fixed = (not root_summary.has_wildcard) and all(
            slot.has_exact_ordinal and slot.fixed_width and not slot.is_wildcard
            for slot in root_summary.slots
        )
        expected_projection_count = len(root_summary.slots) if all_exact_fixed else None

        for slot in root_summary.slots:
            if not slot.is_wildcard:
                is_restricted = bool(slot.direct_origins or slot.wildcard_origins)
                output_slots.append(
                    _SlotExpectation(
                        ordinal=slot.ordinal if slot.has_exact_ordinal else None,
                        from_end_offset=slot.from_end_offset,
                        display_name=slot.display_name,
                        output_name=slot.output_name,
                        generated_names=slot.generated_names,
                        is_restricted=is_restricted,
                        is_dynamic_columns=slot.is_dynamic_columns,
                        quoted=slot.quoted,
                        raw_name=slot.display_name,
                        primary_generated_names=slot.primary_generated_names,
                    )
                )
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
        )


# ---------------------------------------------------------------------------
# Public entrypoints
# ---------------------------------------------------------------------------


def analyze_query_pii(
    stmt: exp.Expression,
    *,
    pii_config: PiiConfig,
    table_rules: Iterable[TableRule] | None = None,
    dialect: str | None = None,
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
        return PiiAnalysis(
            referenced_restricted_columns=referenced_restricted,
            use_fallback_name_matching=bool(referenced_restricted),
        )

    norm_dialect = dialect.strip().lower() if dialect and dialect.strip() else None
    analyzer = _PiiAnalyzer(root_scope, pii_config, rules_list, dialect=norm_dialect)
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
        dialect=norm_dialect,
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
        ordinals_aligned = True
        if (
            analysis.expected_projection_count is not None
            and num_cols != analysis.expected_projection_count
        ):
            ordinals_aligned = False
        if ordinals_aligned:
            if analysis.output_slots:
                for spec in analysis.output_slots:
                    if spec.ordinal is None:
                        continue
                    if spec.ordinal < 0 or spec.ordinal >= num_cols or not _slot_matches_runtime_col(
                        spec,
                        exact_cols[spec.ordinal],
                        norm_cols[spec.ordinal],
                        case_distinct_lowers=case_distinct_lowers,
                        exact_cols=exact_cols,
                        norm_cols=norm_cols,
                    ):
                        ordinals_aligned = False
                        break
                if ordinals_aligned:
                    # Cross-slot ambiguity guard: if a restricted slot and an unrestricted
                    # slot have distinct runtime column names that cross-match each other's
                    # slots, positional order cannot be trusted (e.g. reordered MCP dict
                    # keys for overlapping generated names).
                    positioned_specs = [
                        s
                        for s in analysis.output_slots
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
                                    case_distinct_lowers=case_distinct_lowers,
                                    exact_cols=exact_cols,
                                    norm_cols=norm_cols,
                                )
                                and _slot_matches_runtime_col(
                                    spec_u,
                                    exact_cols[r_idx],
                                    norm_cols[r_idx],
                                    case_distinct_lowers=case_distinct_lowers,
                                    exact_cols=exact_cols,
                                    norm_cols=norm_cols,
                                )
                            ):
                                ordinals_aligned = False
                                break
                        if not ordinals_aligned:
                            break
            else:
                for exp_idx, exp_name in analysis.expected_output_names.items():
                    if exp_idx < 0 or exp_idx >= num_cols or not _matches_expected_col_name(
                        norm_cols[exp_idx], exp_name
                    ):
                        ordinals_aligned = False
                        break

        from_end_aligned = True
        if analysis.output_slots:
            for spec in analysis.output_slots:
                if spec.from_end_offset is None:
                    continue
                resolved = num_cols + spec.from_end_offset
                if resolved < 0 or resolved >= num_cols or not _slot_matches_runtime_col(
                    spec,
                    exact_cols[resolved],
                    norm_cols[resolved],
                    case_distinct_lowers=case_distinct_lowers,
                    exact_cols=exact_cols,
                    norm_cols=norm_cols,
                ):
                    from_end_aligned = False
                    break
        else:
            for exp_offset, exp_name in analysis.expected_from_end_names.items():
                resolved = num_cols + exp_offset
                if resolved < 0 or resolved >= num_cols or not _matches_expected_col_name(
                    norm_cols[resolved], exp_name
                ):
                    from_end_aligned = False
                    break

        target_indices: set[int] = set()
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

        if analysis.output_slots:
            for spec in analysis.output_slots:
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
            if analysis.output_slots:
                for spec in analysis.output_slots:
                    if spec.is_restricted:
                        target_indices.update(_match_slot_columns(spec, exact_cols, norm_cols))
                if (
                    analysis.expected_projection_count is not None
                    and not analysis.has_wildcard_exposure
                ):
                    unrestricted_matched: set[int] = set()
                    for spec in analysis.output_slots:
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
            if analysis.output_slots:
                for spec in analysis.output_slots:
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
                    for spec in analysis.output_slots:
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
