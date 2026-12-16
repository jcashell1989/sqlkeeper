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


@dataclass
class _ScopeSummary:
    """Summarized PII lineage of a query scope's outputs."""

    slots: list[_OutputSlot] = field(default_factory=list)
    named_direct: dict[str, list[_PiiOrigin]] = field(default_factory=dict)
    wildcards: list[_WildcardOrigin] = field(default_factory=list)
    has_wildcard: bool = False
    opaque_origins: list[_PiiOrigin] = field(default_factory=list)
    opaque_wildcards: list[_WildcardOrigin] = field(default_factory=list)
    taints_all_outputs: bool = False
    unpositioned_spans: list[tuple[int, int]] = field(default_factory=list)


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


def _explicit_alias_columns(node: exp.Expression | None) -> list[str]:
    """Return explicit column alias list from a CTE/Subquery/Table alias (e.g. ``x(id, contact)``)."""
    if node is None:
        return []
    alias = node.args.get("alias")
    if isinstance(alias, exp.TableAlias) and alias.columns:
        return [c.name for c in alias.columns if getattr(c, "name", "")]
    return []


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


def _apply_alias_columns(summary: _ScopeSummary, alias_cols: list[str]) -> _ScopeSummary:
    """Rename a scope summary's output slots when an explicit column alias list is present.

    - For non-wildcard scopes: apply partial or full alias lists positionally while
      preserving remaining unaliased slots.
    - For wildcard scopes: apply exact leading aliases before the first wildcard, and
      conservatively taint aliases at/after the wildcard with all wildcard/post-wildcard
      restricted origins because column ordinals are unknown from the AST alone.
    """
    if not alias_cols:
        return summary

    if not summary.has_wildcard:
        new_slots: list[_OutputSlot] = []
        named_direct: dict[str, list[_PiiOrigin]] = {}
        for idx, slot in enumerate(summary.slots):
            if idx < len(alias_cols):
                alias_clean = alias_cols[idx].strip()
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
                )
            new_slots.append(renamed_slot)
            if renamed_slot.output_name and renamed_slot.direct_origins:
                named_direct[renamed_slot.output_name] = _dedup_origins(
                    [*named_direct.get(renamed_slot.output_name, []), *renamed_slot.direct_origins]
                )

        return _ScopeSummary(
            slots=new_slots,
            named_direct=named_direct,
            wildcards=list(summary.wildcards),
            has_wildcard=False,
            opaque_origins=list(summary.opaque_origins),
            opaque_wildcards=list(summary.opaque_wildcards),
            taints_all_outputs=summary.taints_all_outputs,
            unpositioned_spans=list(summary.unpositioned_spans),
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
    named_direct = {}
    for idx, slot in enumerate(summary.slots):
        if idx < first_wc_idx and idx < len(alias_cols):
            alias_clean = alias_cols[idx].strip()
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
            )
        new_slots.append(copied)
        if copied.output_name and copied.direct_origins:
            named_direct[copied.output_name] = _dedup_origins(
                [*named_direct.get(copied.output_name, []), *copied.direct_origins]
            )

    # Aliases at or after first_wc_idx have unknown alignment against wildcard / post-wildcard slots.
    post_wc_origins: list[_PiiOrigin] = list(summary.opaque_origins)
    post_wc_origins.extend(_wildcards_to_direct_origins(summary.wildcards))
    post_wc_origins.extend(_wildcards_to_direct_origins(summary.opaque_wildcards))
    for slot in summary.slots[first_wc_idx:]:
        post_wc_origins.extend(slot.direct_origins)
        post_wc_origins.extend(_wildcards_to_direct_origins(slot.wildcard_origins))
    post_wc_origins = _dedup_origins(post_wc_origins)

    if post_wc_origins:
        for raw_alias in alias_cols[first_wc_idx:]:
            alias_clean = raw_alias.strip()
            alias_lower = alias_clean.lower()
            if not alias_lower:
                continue
            named_direct[alias_lower] = _dedup_origins(
                [*named_direct.get(alias_lower, []), *post_wc_origins]
            )

    return _ScopeSummary(
        slots=new_slots,
        named_direct=named_direct,
        wildcards=list(summary.wildcards),
        has_wildcard=True,
        opaque_origins=list(summary.opaque_origins),
        opaque_wildcards=list(summary.opaque_wildcards),
        taints_all_outputs=summary.taints_all_outputs,
        unpositioned_spans=list(summary.unpositioned_spans),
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
        wc_fp,
        frozenset(summary.opaque_origins),
        opaque_wc_fp,
        summary.taints_all_outputs,
    )


_ENGINE_DEDUP_SUFFIX_RE = re.compile(r"^(?P<base>.+?)(?:(?::\d+|_\d+))+$")


def _matches_wildcard_restricted_name(col_lower: str, wildcard_names: set[str]) -> bool:
    """Return True if ``col_lower`` matches a wildcard restricted column or an engine dedup suffix."""
    if col_lower in wildcard_names:
        return True
    match = _ENGINE_DEDUP_SUFFIX_RE.match(col_lower)
    return bool(match and match.group("base") in wildcard_names)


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
        if node is not source.expression.parent:
            consumer_alias_cols = _explicit_alias_columns(node)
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
            if col_lower in summary.named_direct:
                origins.extend(summary.named_direct[col_lower])
            for slot in summary.slots:
                if slot.output_name == col_lower and slot.wildcard_origins:
                    origins.extend(_wildcards_to_direct_origins(slot.wildcard_origins))
            for w in summary.wildcards:
                # Match either the renamed name (from SELECT * RENAME) or unrenamed column name
                for orig_col_lower, canonical in w.unexcluded_columns.items():
                    effective_name = w.renamed.get(orig_col_lower, orig_col_lower)
                    if effective_name == col_lower:
                        origins.append(
                            _PiiOrigin(table=w.table, column=canonical, alias=w.alias)
                        )
            if summary.opaque_origins:
                origins.extend(summary.opaque_origins)
            if summary.opaque_wildcards:
                origins.extend(_wildcards_to_direct_origins(summary.opaque_wildcards))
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

            # Correlated reference to an enclosing scope (e.g. scalar subquery referencing outer alias)
            if scope.parent is not None and scope.can_be_correlated:
                return self._resolve_column_origins(col, scope.parent)
            return []

        # Unqualified column or whole-row reference (e.g. `SELECT u FROM users u`, `TO_JSON(u)`)
        if not selected:
            # FROM-less correlated subquery (e.g. `SELECT (SELECT email) FROM users`)
            if scope.parent is not None and scope.can_be_correlated:
                return self._resolve_column_origins(col, scope.parent)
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
                    self._lookup_col_in_source(col_name, node, src, include_global=False)
                )
            if specific_origins:
                local_origins.extend(specific_origins)
            else:
                for node, src in selected.values():
                    local_origins.extend(
                        self._lookup_col_in_source(col_name, node, src, include_global=True)
                    )

        local_origins = _dedup_origins(local_origins)
        if local_origins:
            return local_origins

        # Inside a correlated subquery, an unqualified column that isn't known to be shadowed
        # by an inner non-wildcard scope may resolve to an enclosing outer scope source!
        if (
            scope.parent is not None
            and scope.can_be_correlated
            and not self._is_shadowed_by_known_scope(col_name, selected)
        ):
            return self._resolve_column_origins(col, scope.parent)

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
    ) -> tuple[list[_OutputSlot], bool, int, bool]:
        """Expand ``*`` or ``t.*`` across ``target_sources``, honoring EXCLUDE/EXCEPT/REPLACE/RENAME."""
        (
            unqualified_except,
            qualified_except,
            replace_targets,
            replace_aliases,
            unqualified_rename,
            qualified_rename,
        ) = _star_modifiers(star)

        emitted_slots: list[_OutputSlot] = []
        has_unknown_wc = saw_unknown_wildcard
        ordinal = next_ordinal
        taints_all = False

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
                if not table_name:
                    continue
                restricted = _effective_restricted_columns(
                    table_name, self._pii_config, self._table_rules
                )
                remaining = {
                    col_l: col_c
                    for col_l, col_c in restricted.items()
                    if col_l not in source_excluded
                }
                if remaining:
                    explicit_alias = (getattr(node, "alias", "") or "").strip() or None
                    table_alias_cols = _explicit_alias_columns(node)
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
            elif isinstance(src, Scope):
                child_summary = self._source_summary(node, src)
                if child_summary.taints_all_outputs:
                    taints_all = True
                if not child_summary.has_wildcard:
                    # Child scope has fully known explicit slots -> expand each slot cleanly!
                    for child_slot in child_summary.slots:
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
                                has_exact_ordinal=not has_unknown_wc and child_slot.has_exact_ordinal,
                                output_name=new_name,
                                display_name=new_display,
                                direct_origins=list(child_slot.direct_origins),
                                wildcard_origins=list(child_slot.wildcard_origins),
                                is_wildcard=False,
                                fixed_width=child_slot.fixed_width,
                            )
                        )
                        ordinal += 1
                else:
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
                                fixed_width=True,
                            )
                        )
                        ordinal += 1

                    has_unknown_wc = True

                    for child_slot in trailing_slots:
                        if child_slot.output_name:
                            covered_names.add(child_slot.output_name)

                    # Propagate named direct columns from child (unless excluded/replaced or already emitted)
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
                            )
                        )
                        ordinal += 1
                    elif not trailing_slots and not leading_slots:
                        # Still record an unknown-width marker so later expressions don't claim exact ordinals.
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
                                fixed_width=True,
                            )
                        )
                        ordinal += 1
            else:
                has_unknown_wc = True

        # Evaluate any `SELECT * REPLACE (<expr> AS <col>)` expressions for PII references
        for rep_alias in replace_aliases:
            rep_direct, rep_wcs, _rep_dyn = self._collect_expr_origins(rep_alias.this, scope)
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
                        fixed_width=False,
                    )
                )
                ordinal += 1

        return emitted_slots, has_unknown_wc, ordinal, taints_all

    def _summarize_select(self, scope: Scope) -> _ScopeSummary:
        expr = scope.expression
        assert isinstance(expr, exp.Select)
        selected = _safe_selected_sources(scope)

        slots: list[_OutputSlot] = []
        named_direct: dict[str, list[_PiiOrigin]] = {}
        wildcards: list[_WildcardOrigin] = []
        saw_unknown_wc = False
        taints_all = False
        ordinal = 0

        for proj in expr.expressions:
            if isinstance(proj, exp.Star):
                star_targets = [(key, node, src) for key, (node, src) in selected.items()]
                star_slots, saw_unknown_wc, ordinal, star_taints_all = self._expand_star_into_slots(
                    proj,
                    star_targets,
                    scope,
                    saw_unknown_wildcard=saw_unknown_wc,
                    next_ordinal=ordinal,
                )
                taints_all = taints_all or star_taints_all
                slots.extend(star_slots)
                continue

            if isinstance(proj, exp.Column) and isinstance(proj.this, exp.Star):
                qual_parts = _column_qualifier_parts(proj)
                matched_sources = [
                    (key, node, src)
                    for key, (node, src) in selected.items()
                    if qual_parts and _source_matches_qualifier(key, node, src, qual_parts)
                ]
                star_slots, saw_unknown_wc, ordinal, star_taints_all = self._expand_star_into_slots(
                    proj.this,
                    matched_sources,
                    scope,
                    saw_unknown_wildcard=saw_unknown_wc,
                    next_ordinal=ordinal,
                )
                taints_all = taints_all or star_taints_all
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

            direct_origins, expr_wildcards, has_dyn_cols = self._collect_expr_origins(
                target_expr, scope
            )
            if has_dyn_cols:
                saw_unknown_wc = True
            slots.append(
                _OutputSlot(
                    ordinal=ordinal,
                    has_exact_ordinal=(not saw_unknown_wc) and (not has_dyn_cols),
                    output_name=output_name,
                    display_name=display_name,
                    direct_origins=direct_origins,
                    wildcard_origins=expr_wildcards,
                    is_wildcard=False,
                    fixed_width=not has_dyn_cols,
                    is_dynamic_columns=has_dyn_cols,
                )
            )
            ordinal += 1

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
            taints_all_outputs=taints_all,
            unpositioned_spans=unpositioned_spans,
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
        merged_wildcards = _merge_wildcards(
            [*left.wildcards, *right.wildcards, *left.opaque_wildcards, *right.opaque_wildcards]
        )
        opaque_origins = _dedup_origins([*left.opaque_origins, *right.opaque_origins])
        opaque_wildcards = _merge_wildcards([*left.opaque_wildcards, *right.opaque_wildcards])
        taints_all = left.taints_all_outputs or right.taints_all_outputs

        if by_name:
            # Align by output column name (DuckDB UNION BY NAME), preserving unnamed expressions!
            left_has_unnamed = any(not s.is_wildcard and not s.output_name for s in left.slots)
            left_names = [s.output_name for s in left.slots if not s.is_wildcard and s.output_name]
            has_dup_names = len(left_names) != len(set(left_names))
            by_col: dict[str, _OutputSlot] = {}
            slots: list[_OutputSlot] = []

            for b_idx, branch in enumerate(branches):
                for slot in branch.slots:
                    if slot.is_wildcard:
                        continue
                    if slot.output_name:
                        if slot.output_name not in by_col:
                            exact = (
                                (not any_wc)
                                and (b_idx == 0 or not left_has_unnamed)
                                and (not has_dup_names)
                            )
                            new_slot = _OutputSlot(
                                ordinal=len(slots),
                                has_exact_ordinal=exact,
                                output_name=slot.output_name,
                                display_name=slot.display_name,
                                direct_origins=list(slot.direct_origins),
                                wildcard_origins=list(slot.wildcard_origins),
                                fixed_width=True,
                            )
                            by_col[slot.output_name] = new_slot
                            slots.append(new_slot)
                        else:
                            existing = by_col[slot.output_name]
                            existing.direct_origins = _dedup_origins(
                                [*existing.direct_origins, *slot.direct_origins]
                            )
                            existing.wildcard_origins = _merge_wildcards(
                                [*existing.wildcard_origins, *slot.wildcard_origins]
                            )
                    else:
                        # Unaliased expression (e.g. `LOWER(email)`): never drop!
                        exact = (
                            (not any_wc)
                            and (b_idx == 0 or not left_has_unnamed)
                            and (not has_dup_names)
                        )
                        unnamed_slot = _OutputSlot(
                            ordinal=len(slots),
                            has_exact_ordinal=exact,
                            output_name=None,
                            display_name=slot.display_name,
                            direct_origins=list(slot.direct_origins),
                            wildcard_origins=list(slot.wildcard_origins),
                            fixed_width=True,
                        )
                        slots.append(unnamed_slot)
                        if (slot.direct_origins or slot.wildcard_origins) and not exact:
                            taints_all = True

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
            left_exact = [s for s in left.slots if s.has_exact_ordinal and not s.is_wildcard]
            right_exact = [s for s in right.slots if s.has_exact_ordinal and not s.is_wildcard]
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
                    )
                )

            # Carry forward any non-exact direct slots (after a wildcard in either branch)
            for branch in (left, right):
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
                                )
                            )
                            if s.from_end_offset is None and not s.output_name:
                                taints_all = True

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
            opaque_origins=opaque_origins,
            opaque_wildcards=opaque_wildcards,
            taints_all_outputs=taints_all,
        )
        alias_cols = _explicit_alias_columns(expr.parent)
        if alias_cols:
            summary = _apply_alias_columns(summary, alias_cols)
        return summary

    def _compute_scope_summary(self, scope: Scope) -> _ScopeSummary:
        expr = scope.expression
        if isinstance(expr, exp.Select):
            return self._summarize_select(scope)
        if isinstance(expr, exp.SetOperation):
            return self._summarize_setop(scope)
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
        seen_direct: set[tuple[str, str, str | None, str | None]] = set()
        seen_wildcards: set[tuple[str, str | None, tuple[str, ...]]] = set()
        has_wildcard_exposure = False

        for slot in root_summary.slots:
            if slot.direct_origins:
                if slot.has_exact_ordinal:
                    redacted_indices.add(slot.ordinal)
                elif slot.from_end_offset is not None:
                    redacted_from_end_offsets.add(slot.from_end_offset)
                elif slot.output_name:
                    unpositioned_redacted_names.add(slot.output_name)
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
                    elif slot.from_end_offset is not None:
                        redacted_from_end_offsets.add(slot.from_end_offset)
                    elif slot.output_name:
                        unpositioned_redacted_names.add(slot.output_name)
                    if slot.output_name:
                        redacted_names.add(slot.output_name)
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
        return PiiAnalysis(
            referenced_restricted_columns=referenced_restricted,
            use_fallback_name_matching=bool(referenced_restricted),
        )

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


def _redact_cell(value: Any, *, mode: str, placeholder: str, salt: str) -> Any:
    if mode == "redact":
        return placeholder
    return _hash_value(value, salt=salt)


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
        target_indices: set[int] = {
            idx for idx in analysis.redacted_output_indices if 0 <= idx < num_cols
        }
        for offset in analysis.redacted_from_end_offsets:
            resolved = num_cols + offset
            if 0 <= resolved < num_cols:
                target_indices.add(resolved)
        for left_prefix, right_suffix in analysis.unpositioned_spans:
            start = max(0, left_prefix)
            end = min(num_cols, num_cols - max(0, right_suffix))
            for idx in range(start, end):
                target_indices.add(idx)
        if analysis.redact_all_columns:
            target_indices.update(range(num_cols))

        for idx, col_name in enumerate(columns):
            norm = col_name.strip().lower()
            if (
                norm in analysis.unpositioned_redacted_names
                or (
                    analysis.wildcard_restricted_names
                    and _matches_wildcard_restricted_name(norm, analysis.wildcard_restricted_names)
                )
                or (
                    analysis.use_fallback_name_matching
                    and norm in analysis.referenced_restricted_columns
                )
            ):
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
