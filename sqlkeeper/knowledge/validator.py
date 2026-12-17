"""Validate knowledge entries (tables, columns, SQL templates) live or offline."""

from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

import sqlglot
from loguru import logger
from sqlglot import exp

from sqlkeeper.knowledge.store import KnowledgeEntry, KnowledgeStore
from sqlkeeper.validator import (
    extract_cte_names,
    extract_tables,
    format_table_expr,
    normalize_table_name,
    table_matches,
)

if TYPE_CHECKING:
    from sqlkeeper.backends.base import ExecutionBackend

_SQL_BLOCK_RE = re.compile(r"```sql\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)
_MD_TABLE_HEADING_RE = re.compile(r"^###\s+`([^`]+)`\s*$")
_MD_COL_ROW_RE = re.compile(r"^\|\s*`([^`]+)`\s*\|")


@dataclass
class ValidationIssue:
    filepath: str
    table: str
    issue: str
    severity: str  # "stale" (missing table) or "broken" (missing column / invalid SQL)


@dataclass
class ValidationReport:
    checked: int = 0
    valid: int = 0
    stale: int = 0
    broken: int = 0
    issues: list[ValidationIssue] = field(default_factory=list)


def validate_offline(
    store: KnowledgeStore,
    domain: str | None = None,
    *,
    dialect: str | None = None,
) -> ValidationReport:
    """Validate knowledge entries offline against seeded domain_catalog entries."""
    catalog_schemas = _build_offline_schema_index(store)
    entries = store.get(domain=domain) if domain else store.get()
    # Offline mode validates non-catalog entries against the seeded domain catalogs
    target_entries = [e for e in entries if e.entry_type != "domain_catalog"]
    return _validate_entries_against_schemas(
        target_entries, catalog_schemas, dialect=dialect
    )


async def validate_all_async(
    store: KnowledgeStore,
    backend: ExecutionBackend | None = None,
    domain: str | None = None,
    *,
    dialect: str | None = None,
) -> ValidationReport:
    """Validate knowledge entries against a live ExecutionBackend or offline catalogs."""
    if backend is None:
        return validate_offline(store, domain=domain, dialect=dialect)

    entries = store.get(domain=domain) if domain else store.get()
    live_tables = await backend.list_tables()

    # Build canonical normalized table -> column-set index lazily for referenced tables
    schema_index: dict[str, set[str] | None] = {}
    for tbl in live_tables:
        canonical = tbl.qualified_name or tbl.full_name or tbl.name
        norm = normalize_table_name(canonical)
        if norm:
            schema_index.setdefault(norm, None)

    # Collect all tables referenced across entries and query_template SQL blocks
    needed_tables: set[str] = set()
    for entry in entries:
        needed_tables.update(entry.tables)
        needed_tables.update(entry.table_rules.keys())
        if isinstance(entry.columns, dict):
            needed_tables.update(entry.columns.keys())
        for sql_block in _extract_sql_blocks(entry):
            try:
                for stmt in sqlglot.parse(sql_block, dialect=dialect):
                    if stmt is not None:
                        needed_tables.update(extract_tables(stmt))
            except Exception:
                continue

    # Fetch column metadata from the live backend for every matched canonical table
    fetched: dict[str, set[str]] = {}
    for ref in sorted(needed_tables):
        matched_keys = _find_matching_schema_keys(ref, schema_index)
        for matched_key in matched_keys:
            if matched_key in fetched:
                continue
            try:
                info = await backend.get_table_schema(matched_key)
                if info is not None and info.columns:
                    col_set = {c.name.lower() for c in info.columns}
                    fetched[matched_key] = col_set
                    schema_index[matched_key] = col_set
            except Exception as exc:
                logger.debug("Could not fetch columns for '{}': {}", matched_key, exc)

    return _validate_entries_against_schemas(entries, schema_index, dialect=dialect)


def validate_all(
    store: KnowledgeStore,
    backend: ExecutionBackend | None = None,
    domain: str | None = None,
    *,
    dialect: str | None = None,
) -> ValidationReport:
    """Synchronous convenience wrapper around ``validate_all_async``."""
    if backend is None:
        return validate_offline(store, domain=domain, dialect=dialect)
    return asyncio.run(
        validate_all_async(store, backend=backend, domain=domain, dialect=dialect)
    )


def _build_offline_schema_index(store: KnowledgeStore) -> dict[str, set[str] | None]:
    """Build {normalized_table: set_of_lower_columns} from seeded domain_catalog entries."""
    index: dict[str, set[str] | None] = {}
    catalogs = store.get(entry_type="domain_catalog")
    for entry in catalogs:
        for tbl in entry.tables:
            norm = normalize_table_name(tbl)
            if norm:
                index.setdefault(norm, set())

        # Frontmatter columns mapping: {table_name: [col1, col2, ...]}
        if isinstance(entry.columns, dict):
            for tbl, cols in entry.columns.items():
                norm = normalize_table_name(str(tbl))
                if norm and isinstance(cols, list):
                    existing = index.get(norm) or set()
                    existing.update(str(c).lower() for c in cols if str(c).strip())
                    index[norm] = existing

        # Markdown table fallback: ### `table` followed by | `col` | `type` |
        current_tbl: str | None = None
        for line in entry.body.splitlines():
            heading = _MD_TABLE_HEADING_RE.match(line.strip())
            if heading:
                current_tbl = normalize_table_name(heading.group(1))
                if current_tbl:
                    index.setdefault(current_tbl, set())
                continue
            if current_tbl:
                col_match = _MD_COL_ROW_RE.match(line.strip())
                if col_match:
                    col_name = col_match.group(1).strip().lower()
                    if col_name and col_name != "column":
                        existing = index.get(current_tbl) or set()
                        existing.add(col_name)
                        index[current_tbl] = existing
    return index


def _find_matching_schema_keys(
    table_ref: str, schema_index: dict[str, set[str] | None]
) -> list[str]:
    """Return all canonical schema keys matched by ``table_ref`` (exact match first)."""
    norm = normalize_table_name(table_ref)
    matches: list[str] = []
    if norm in schema_index:
        matches.append(norm)
    for key in schema_index:
        if key != norm and table_matches(table_ref, key):
            matches.append(key)
    return matches


def _find_matching_schema_key(
    table_ref: str, schema_index: dict[str, set[str] | None]
) -> str | None:
    matches = _find_matching_schema_keys(table_ref, schema_index)
    return matches[0] if matches else None


def _validate_entries_against_schemas(
    entries: list[KnowledgeEntry],
    schema_index: dict[str, set[str] | None],
    *,
    dialect: str | None = None,
) -> ValidationReport:
    report = ValidationReport()

    for entry in entries:
        sql_blocks = _extract_sql_blocks(entry)
        if not entry.tables and not sql_blocks and not entry.columns and not entry.table_rules:
            continue

        report.checked += 1
        resolved_entry_tables: dict[str, set[str] | None] = {}

        # 1. Validate table references declared in frontmatter
        for table_ref in entry.tables:
            matched_key = _find_matching_schema_key(table_ref, schema_index)
            if matched_key is not None:
                report.valid += 1
                resolved_entry_tables[table_ref] = schema_index.get(matched_key)
            else:
                report.stale += 1
                report.issues.append(
                    ValidationIssue(
                        filepath=entry.filepath,
                        table=table_ref,
                        issue=f"Table '{table_ref}' not found in schema",
                        severity="stale",
                    )
                )

        # 2. Validate frontmatter columns, partition_by, and required_filters
        _validate_entry_columns(entry, resolved_entry_tables, schema_index, report)

        # 3. Validate SQL blocks (especially in query_template entries)
        for sql_block in sql_blocks:
            _validate_sql_block(entry, sql_block, schema_index, report, dialect=dialect)

    return report


def _validate_entry_columns(
    entry: KnowledgeEntry,
    resolved_entry_tables: dict[str, set[str] | None],
    schema_index: dict[str, set[str] | None],
    report: ValidationReport,
) -> None:
    # Dict form: {table: [col1, col2]}
    if isinstance(entry.columns, dict):
        for tbl, cols in entry.columns.items():
            matched_key = _find_matching_schema_key(str(tbl), schema_index)
            known_cols = schema_index.get(matched_key) if matched_key else None
            if not known_cols or not isinstance(cols, list):
                continue
            for col in cols:
                col_s = str(col).strip()
                if col_s and col_s.lower() not in known_cols:
                    report.broken += 1
                    report.issues.append(
                        ValidationIssue(
                            filepath=entry.filepath,
                            table=str(tbl),
                            issue=f"Column '{col_s}' not found on table '{tbl}'",
                            severity="broken",
                        )
                    )
    elif isinstance(entry.columns, list) and entry.columns:
        known_union = _union_known_columns(resolved_entry_tables)
        if known_union is not None:
            tbl_label = ", ".join(resolved_entry_tables.keys())
            for col in entry.columns:
                col_s = str(col).strip()
                if col_s and col_s.lower() not in known_union:
                    report.broken += 1
                    report.issues.append(
                        ValidationIssue(
                            filepath=entry.filepath,
                            table=tbl_label,
                            issue=f"Column '{col_s}' not found on table(s) {tbl_label}",
                            severity="broken",
                        )
                    )

    # Validate entry-level partition_by, required_filters, and restricted_columns against EACH table that inherits them
    rule_cols = list(
        dict.fromkeys(
            [*entry.partition_by, *entry.required_filters, *entry.restricted_columns]
        )
    )
    if rule_cols:
        reported_entry_rule: set[tuple[str, str]] = set()
        for tbl_ref in resolved_entry_tables:
            matched_keys = _find_matching_schema_keys(tbl_ref, schema_index)
            for matched_key in matched_keys:
                known_cols = schema_index.get(matched_key)
                if not known_cols:
                    continue
                target_label = tbl_ref if len(matched_keys) == 1 else matched_key
                for col in rule_cols:
                    issue_key = (target_label.lower(), col.lower())
                    if col.lower() not in known_cols and issue_key not in reported_entry_rule:
                        reported_entry_rule.add(issue_key)
                        report.broken += 1
                        report.issues.append(
                            ValidationIssue(
                                filepath=entry.filepath,
                                table=target_label,
                                issue=(
                                    f"Guardrail column '{col}' (partition_by/required_filters/restricted_columns) "
                                    f"not found on table '{target_label}'"
                                ),
                                severity="broken",
                            )
                        )

    # Validate per-table table_rules against every matching target table
    reported_table_rule: set[tuple[str, str]] = set()
    for tbl, cfg in entry.table_rules.items():
        matched_keys = _find_matching_schema_keys(tbl, schema_index)
        if not matched_keys:
            if not any(table_matches(tbl, et) for et in entry.tables):
                report.stale += 1
                report.issues.append(
                    ValidationIssue(
                        filepath=entry.filepath,
                        table=tbl,
                        issue=f"Table '{tbl}' referenced in table_rules not found in schema",
                        severity="stale",
                    )
                )
            continue
        per_table_cols = list(
            dict.fromkeys(
                [
                    *cfg.get("partition_by", []),
                    *cfg.get("required_filters", []),
                    *cfg.get("restricted_columns", []),
                ]
            )
        )
        for matched_key in matched_keys:
            known_cols = schema_index.get(matched_key)
            if not known_cols:
                continue
            target_label = tbl if len(matched_keys) == 1 else matched_key
            for col in per_table_cols:
                issue_key = (target_label.lower(), col.lower())
                if col.lower() not in known_cols and issue_key not in reported_table_rule:
                    reported_table_rule.add(issue_key)
                    report.broken += 1
                    report.issues.append(
                        ValidationIssue(
                            filepath=entry.filepath,
                            table=target_label,
                            issue=(
                                f"Guardrail column '{col}' (table_rules) "
                                f"not found on table '{target_label}'"
                            ),
                            severity="broken",
                        )
                    )


def _union_known_columns(
    resolved_tables: dict[str, set[str] | None],
) -> set[str] | None:
    if not resolved_tables:
        return None
    known_sets = [cols for cols in resolved_tables.values() if cols]
    if len(known_sets) != len(resolved_tables):
        # At least one referenced table lacks column metadata; avoid false positives
        return None
    union: set[str] = set()
    for s in known_sets:
        union.update(s)
    return union


def _extract_sql_blocks(entry: KnowledgeEntry) -> list[str]:
    if not entry.body:
        return []
    blocks = [m.group(1).strip() for m in _SQL_BLOCK_RE.finditer(entry.body)]
    return [b for b in blocks if b]


def _validate_sql_block(
    entry: KnowledgeEntry,
    sql_block: str,
    schema_index: dict[str, set[str] | None],
    report: ValidationReport,
    *,
    dialect: str | None = None,
) -> None:
    norm_dialect = dialect.strip().lower() if dialect and dialect.strip() else None
    try:
        parsed = [s for s in sqlglot.parse(sql_block, dialect=norm_dialect) if s is not None]
    except sqlglot.errors.ParseError as exc:
        report.broken += 1
        report.issues.append(
            ValidationIssue(
                filepath=entry.filepath,
                table=", ".join(entry.tables) or "(sql_block)",
                issue=f"Invalid SQL in code block: {exc}",
                severity="broken",
            )
        )
        return

    for stmt in parsed:
        cte_names = extract_cte_names(stmt)
        alias_to_cols: dict[str, tuple[str, set[str]]] = {}
        referenced_known_cols: list[set[str]] = []
        all_tables_have_cols = True
        referenced_real_tables: list[str] = []

        for tbl in stmt.find_all(exp.Table):
            if not tbl.catalog and not tbl.db and tbl.name.lower() in cte_names:
                continue
            full_name = format_table_expr(tbl)
            if not full_name:
                continue
            referenced_real_tables.append(full_name)
            matched_key = _find_matching_schema_key(full_name, schema_index)
            if matched_key is None:
                all_tables_have_cols = False
                # Only report if not already reported via entry.tables
                if not any(table_matches(full_name, et) for et in entry.tables):
                    report.stale += 1
                    report.issues.append(
                        ValidationIssue(
                            filepath=entry.filepath,
                            table=full_name,
                            issue=f"Table '{full_name}' referenced in SQL block not found in schema",
                            severity="stale",
                        )
                    )
                continue

            cols = schema_index.get(matched_key)
            if not cols:
                all_tables_have_cols = False
                continue

            referenced_known_cols.append(cols)
            if tbl.alias:
                alias_to_cols[tbl.alias.lower()] = (full_name, cols)
            alias_to_cols[tbl.name.lower()] = (full_name, cols)

        # Collect SELECT aliases and CTE column aliases so ORDER BY / GROUP BY aliases don't false-fire
        select_aliases = {
            alias.alias.lower()
            for alias in stmt.find_all(exp.Alias)
            if alias.alias
        }
        # Also ignore columns referencing CTE aliases
        cte_alias_set = set(cte_names)

        reported_missing: set[tuple[str, str]] = set()
        for col in stmt.find_all(exp.Column):
            col_name = col.name
            if not col_name or col_name == "*":
                continue
            col_lower = col_name.lower()
            tbl_qual = col.table.lower() if col.table else ""

            if tbl_qual:
                if tbl_qual in cte_alias_set:
                    continue
                if tbl_qual in alias_to_cols:
                    tbl_label, known_cols = alias_to_cols[tbl_qual]
                    if col_lower not in known_cols:
                        key = (tbl_label.lower(), col_lower)
                        if key not in reported_missing:
                            reported_missing.add(key)
                            report.broken += 1
                            report.issues.append(
                                ValidationIssue(
                                    filepath=entry.filepath,
                                    table=tbl_label,
                                    issue=(
                                        f"Column '{col_name}' in SQL block not found "
                                        f"on table '{tbl_label}'"
                                    ),
                                    severity="broken",
                                )
                            )
            else:
                if col_lower in select_aliases or cte_alias_set:
                    continue
                if (
                    all_tables_have_cols
                    and referenced_known_cols
                    and not any(col_lower in cset for cset in referenced_known_cols)
                ):
                        tbl_label = ", ".join(dict.fromkeys(referenced_real_tables))
                        key = (tbl_label.lower(), col_lower)
                        if key not in reported_missing:
                            reported_missing.add(key)
                            report.broken += 1
                            report.issues.append(
                                ValidationIssue(
                                    filepath=entry.filepath,
                                    table=tbl_label,
                                    issue=(
                                        f"Column '{col_name}' in SQL block not found "
                                        f"on table(s) {tbl_label}"
                                    ),
                                    severity="broken",
                                )
                            )


def write_report(report: ValidationReport, knowledge_dir: str) -> str:
    """Write validation report to _validation/report.md."""
    report_path = Path(knowledge_dir) / "_validation" / "report.md"
    report_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "# Knowledge Validation Report",
        f"\nRun on {date.today().isoformat()}",
        "\n## Summary",
        f"- **Checked:** {report.checked} entries",
        f"- **Valid:** {report.valid} table references",
        f"- **Stale:** {report.stale} (missing table)",
        f"- **Broken:** {report.broken} (missing column or invalid SQL)",
    ]

    if report.issues:
        lines.append("\n## Issues\n")
        for issue in report.issues:
            lines.append(
                f"- **[{issue.severity.upper()}]** `{issue.table}` in `{issue.filepath}`"
            )
            lines.append(f"  {issue.issue}")

    if not report.issues:
        lines.append("\nAll knowledge entries validated successfully.")

    content = "\n".join(lines) + "\n"
    report_path.write_text(content)
    logger.info("Validation report written to {}", report_path)
    return str(report_path)
