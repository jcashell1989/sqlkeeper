"""Bootstrap knowledge from schema/ and sqlmesh/models/ directories."""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import yaml
from loguru import logger


def seed_from_schema(schema_dir: str, knowledge_dir: str) -> int:
    """Parse CREATE TABLE SQL files from schema/ and generate domain knowledge files.

    Returns the number of domains seeded.
    """
    schema_path = Path(schema_dir)
    knowledge_path = Path(knowledge_dir) / "domains"
    knowledge_path.mkdir(parents=True, exist_ok=True)

    if not schema_path.exists():
        logger.warning("Schema directory not found: {}", schema_dir)
        return 0

    domains: dict[str, list[dict]] = {}

    for domain_dir in sorted(schema_path.iterdir()):
        if not domain_dir.is_dir():
            continue
        domain = domain_dir.name

        for sql_file in sorted(domain_dir.glob("*.sql")):
            table_info = _parse_create_table(sql_file.read_text(), domain)
            if table_info:
                domains.setdefault(domain, []).append(table_info)

    # Write one markdown file per domain
    for domain, tables in domains.items():
        _write_domain_file(knowledge_path, domain, tables, source="schema/")

    logger.info("Seeded {} domains from schema/", len(domains))
    return len(domains)


def seed_from_sqlmesh(models_dir: str, knowledge_dir: str) -> int:
    """Parse SQLMesh MODEL blocks for metadata and enrich domain knowledge.

    Returns the number of models processed.
    """
    models_path = Path(models_dir)
    knowledge_path = Path(knowledge_dir) / "domains"
    knowledge_path.mkdir(parents=True, exist_ok=True)

    if not models_path.exists():
        logger.warning("SQLMesh models directory not found: {}", models_dir)
        return 0

    count = 0
    domain_models: dict[str, list[dict]] = {}

    for domain_dir in sorted(models_path.iterdir()):
        if not domain_dir.is_dir():
            continue
        domain = domain_dir.name

        for sql_file in sorted(domain_dir.glob("*.sql")):
            model_info = _parse_sqlmesh_model(sql_file.read_text())
            if model_info:
                model_info["source_file"] = str(sql_file.relative_to(models_path.parent.parent))
                domain_models.setdefault(domain, []).append(model_info)
                count += 1

    # Enrich existing domain files or create new ones
    for domain, models in domain_models.items():
        _enrich_domain_file(knowledge_path, domain, models)

    logger.info("Processed {} SQLMesh models across {} domains", count, len(domain_models))
    return count


def _parse_create_table(sql: str, domain: str) -> dict | None:
    """Parse a CREATE TABLE statement for table name, columns, and comments."""
    # Match CREATE TABLE ... ( ... )
    table_match = re.search(
        r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?(\S+)\s*\(",
        sql,
        re.IGNORECASE,
    )
    if not table_match:
        return None

    table_name = table_match.group(1)

    # Extract columns with comments
    columns = []
    # Find the column definitions block
    paren_start = sql.index("(", table_match.end() - 1)
    depth = 0
    paren_end = paren_start
    for i in range(paren_start, len(sql)):
        if sql[i] == "(":
            depth += 1
        elif sql[i] == ")":
            depth -= 1
            if depth == 0:
                paren_end = i
                break

    col_block = sql[paren_start + 1:paren_end]

    # Parse individual column lines
    for line in col_block.split("\n"):
        line = line.strip().rstrip(",")
        if not line or line.startswith("--"):
            continue

        col_match = re.match(
            r"(\w+)\s+(\S+(?:\s*<[^>]+>)?)\s*(?:COMMENT\s+'([^']*)')?",
            line,
            re.IGNORECASE,
        )
        if col_match:
            columns.append({
                "name": col_match.group(1),
                "type": col_match.group(2),
                "comment": col_match.group(3) or "",
            })

    # Extract table comment
    table_comment = ""
    comment_match = re.search(r"COMMENT\s+'([^']*)';\s*$", sql, re.IGNORECASE)
    if comment_match:
        table_comment = comment_match.group(1)

    # Detect partition column
    partition_match = re.search(r"PARTITIONED\s+BY\s*\((\w+)\)", sql, re.IGNORECASE)
    partition_col = partition_match.group(1) if partition_match else None

    return {
        "table": table_name,
        "comment": table_comment,
        "columns": columns,
        "partition_column": partition_col,
    }


def _parse_sqlmesh_model(sql: str) -> dict | None:
    """Parse a SQLMesh MODEL block for metadata."""
    model_match = re.search(r"MODEL\s*\((.*?)\);", sql, re.DOTALL | re.IGNORECASE)
    if not model_match:
        return None

    block = model_match.group(1)

    info: dict = {}

    # Extract name
    name_match = re.search(r"name\s+(\S+)", block)
    if name_match:
        info["name"] = name_match.group(1).rstrip(",")

    # Extract kind
    kind_match = re.search(r"kind\s+(\w+)", block)
    if kind_match:
        info["kind"] = kind_match.group(1)

    # Extract grain
    grain_match = re.search(r"grain\s*\(([^)]+)\)", block)
    if grain_match:
        info["grain"] = [g.strip() for g in grain_match.group(1).split(",")]

    # Extract cron
    cron_match = re.search(r"cron\s+'([^']+)'", block)
    if cron_match:
        info["cron"] = cron_match.group(1)

    # Extract columns
    cols_match = re.search(r"columns\s*\((.*?)\)\s*(?:,|\))", block, re.DOTALL)
    if cols_match:
        col_lines = cols_match.group(1).strip().split("\n")
        columns = []
        for line in col_lines:
            line = line.strip().rstrip(",")
            parts = line.split(None, 1)
            if len(parts) == 2:
                columns.append({"name": parts[0], "type": parts[1]})
        info["columns"] = columns

    # Extract source tables from the SQL body (after the MODEL block)
    body = sql[model_match.end():]
    table_refs = re.findall(r"(?:FROM|JOIN)\s+(\w+\.\w+)", body, re.IGNORECASE)
    info["source_tables"] = list(set(table_refs))

    return info if info.get("name") else None


def _write_domain_file(knowledge_path: Path, domain: str, tables: list[dict], source: str):
    """Write a domain knowledge markdown file."""
    filepath = knowledge_path / f"{domain}.md"

    frontmatter = {
        "type": "domain_catalog",
        "domain": domain,
        "created": date.today().isoformat(),
        "validated": None,
        "status": "active",
        "confidence": "high",
        "tables": [t["table"] for t in tables],
    }

    lines = [
        f"---\n{yaml.dump(frontmatter, default_flow_style=False)}---",
        f"# {domain.replace('_', ' ').title()} Domain",
        f"\nSeeded from `{source}` on {date.today().isoformat()}.",
        f"\n## Tables ({len(tables)})\n",
    ]

    for table in tables:
        lines.append(f"### `{table['table']}`")
        if table.get("comment"):
            lines.append(f"{table['comment']}")
        if table.get("partition_column"):
            lines.append(f"\n**Partition column:** `{table['partition_column']}`")
        if table.get("columns"):
            lines.append("\n| Column | Type | Description |")
            lines.append("|--------|------|-------------|")
            for col in table["columns"]:
                lines.append(f"| `{col['name']}` | `{col['type']}` | {col.get('comment', '')} |")
        lines.append("")

    filepath.write_text("\n".join(lines) + "\n")


def _enrich_domain_file(knowledge_path: Path, domain: str, models: list[dict]):
    """Append SQLMesh model info to existing domain file or create new one."""
    filepath = knowledge_path / f"{domain}.md"

    lines = [
        f"\n## SQLMesh Models ({len(models)})\n",
    ]

    for model in models:
        lines.append(f"### `{model.get('name', 'unknown')}`")
        if model.get("kind"):
            lines.append(f"- **Kind:** {model['kind']}")
        if model.get("cron"):
            lines.append(f"- **Schedule:** `{model['cron']}`")
        if model.get("grain"):
            lines.append(f"- **Grain:** {', '.join(f'`{g}`' for g in model['grain'])}")
        if model.get("source_tables"):
            lines.append(f"- **Sources:** {', '.join(f'`{t}`' for t in model['source_tables'])}")
        if model.get("source_file"):
            lines.append(f"- **File:** `{model['source_file']}`")
        lines.append("")

    content = "\n".join(lines) + "\n"

    if filepath.exists():
        existing = filepath.read_text()
        filepath.write_text(existing + content)
    else:
        frontmatter = {
            "type": "domain_catalog",
            "domain": domain,
            "created": date.today().isoformat(),
            "status": "active",
            "confidence": "medium",
            "tables": [m.get("name", "") for m in models],
        }
        md = f"---\n{yaml.dump(frontmatter, default_flow_style=False)}---\n# {domain.replace('_', ' ').title()} Domain (SQLMesh)\n\n{content}"
        filepath.write_text(md)
