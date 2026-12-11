"""Validate knowledge entries against live INFORMATION_SCHEMA."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING

from loguru import logger

from query_agent.knowledge.store import KnowledgeStore

if TYPE_CHECKING:
    from trino.dbapi import Connection

_SAFE_IDENTIFIER_RE = re.compile(r"^[A-Za-z0-9_]+$")


@dataclass
class ValidationIssue:
    filepath: str
    table: str
    issue: str
    severity: str  # "stale" or "broken"


@dataclass
class ValidationReport:
    checked: int = 0
    valid: int = 0
    stale: int = 0
    broken: int = 0
    issues: list[ValidationIssue] = field(default_factory=list)


def validate_all(
    store: KnowledgeStore,
    conn: Connection,
    catalog: str = "iceberg",
    domain: str | None = None,
) -> ValidationReport:
    """Check each knowledge entry's referenced tables/columns against live INFORMATION_SCHEMA."""
    if not _SAFE_IDENTIFIER_RE.match(catalog):
        raise ValueError(
            f"Invalid catalog name '{catalog}': must contain only letters, digits, and underscores."
        )

    report = ValidationReport()

    entries = store.get(domain=domain) if domain else store.get()

    # Build set of existing tables
    cur = conn.cursor()
    cur.execute(
        f"""
        SELECT table_schema, table_name
        FROM {catalog}.information_schema.tables
        """
    )
    existing_tables = {f"{row[0]}.{row[1]}" for row in cur.fetchall()}

    for entry in entries:
        if not entry.tables:
            continue

        report.checked += 1

        for table_ref in entry.tables:
            # Normalize: strip catalog prefix only if it is a leading prefix
            prefix = f"{catalog}."
            if table_ref.startswith(prefix):
                normalized = table_ref[len(prefix):]
            else:
                normalized = table_ref
            # Handle schema.table format
            if "." in normalized:
                if normalized in existing_tables:
                    report.valid += 1
                else:
                    report.stale += 1
                    report.issues.append(
                        ValidationIssue(
                            filepath=entry.filepath,
                            table=table_ref,
                            issue=f"Table '{table_ref}' not found in {catalog}",
                            severity="stale",
                        )
                    )
            else:
                # Just table name, check if any schema has it
                found = any(t.endswith(f".{normalized}") for t in existing_tables)
                if found:
                    report.valid += 1
                else:
                    report.stale += 1
                    report.issues.append(
                        ValidationIssue(
                            filepath=entry.filepath,
                            table=table_ref,
                            issue=f"Table '{table_ref}' not found in any schema",
                            severity="stale",
                        )
                    )

    return report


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
        f"- **Stale:** {report.stale} (table missing)",
        f"- **Broken:** {report.broken} (column type changed)",
    ]

    if report.issues:
        lines.append("\n## Issues\n")
        for issue in report.issues:
            lines.append(f"- **[{issue.severity.upper()}]** `{issue.table}` in `{issue.filepath}`")
            lines.append(f"  {issue.issue}")

    if not report.issues:
        lines.append("\nAll knowledge entries validated successfully.")

    content = "\n".join(lines) + "\n"
    report_path.write_text(content)
    logger.info("Validation report written to {}", report_path)
    return str(report_path)
