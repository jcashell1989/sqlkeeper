"""Idempotent knowledge seeding from sqlglot DDL, dbt projects, and SQLMesh models."""

from __future__ import annotations

import fnmatch
import json
import os
import re
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import TYPE_CHECKING, Any

import sqlglot
import yaml
from loguru import logger
from sqlglot import exp

from sqlkeeper.knowledge.store import _ensure_within, _sanitize_domain
from sqlkeeper.validator import extract_tables, format_table_expr, is_system_table

if TYPE_CHECKING:
    from sqlkeeper.backends.base import ExecutionBackend, TableInfo

_SECTION_START_TMPL = "<!-- sqlkeeper:section:{name}:start -->"
_SECTION_END_TMPL = "<!-- sqlkeeper:section:{name}:end -->"
_TRANSFORM_COL_RE = re.compile(r"^[a-zA-Z_][a-zA-Z0-9_]*\(\s*([a-zA-Z_][a-zA-Z0-9_]*)\s*(?:,.*)?\)$")


@dataclass
class DomainSeedSummary:
    """Summary of a single domain catalog created or updated by live DB seeding."""

    domain: str
    filepath: Path
    tables: list[str] = field(default_factory=list)
    created: bool = True


@dataclass
class SeedFromDbResult:
    """Aggregate result of ``seed_from_backend``."""

    domains: list[DomainSeedSummary] = field(default_factory=list)
    tables_seeded: int = 0
    tables_skipped: int = 0
    dry_run: bool = False


def _matches_any_pattern(candidates: list[str], patterns: Sequence[str]) -> bool:
    for pat in patterns:
        pat_low = pat.strip().lower()
        if not pat_low:
            continue
        if any(fnmatch.fnmatchcase(c, pat_low) for c in candidates):
            return True
    return False


def _table_seed_identifier(info: TableInfo) -> str:
    """Choose the cleanest canonical table identifier for a live-introspected TableInfo."""
    cat = (info.catalog or "").strip()
    if cat and cat.lower() not in ("memory", "main", "temp"):
        return info.qualified_name
    return info.full_name or info.name


def _assert_no_symlink_components(path: Path, *, label: str) -> None:
    """Reject symlinks on any un-collapsed path component (including before ``..``)."""
    raw = os.path.expanduser(str(path))
    if not raw:
        return
    if os.path.isabs(raw):
        p = Path(raw)
        cur = Path(p.anchor)
        segments = p.parts[1:]
    else:
        cur = Path.cwd()
        # Check non-system components of cwd itself
        for anc in reversed((cur, *cur.parents)):
            if len(anc.parts) > 2 and anc.is_symlink():
                raise ValueError(f"Refusing to write through symlinked {label}: {anc}")
        segments = Path(raw).parts

    for part in segments:
        if part in ("", "."):
            continue
        cur = cur / part
        if part != ".." and len(cur.parts) > 2 and cur.is_symlink():
            raise ValueError(f"Refusing to write through symlinked {label}: {cur}")


def _assert_safe_knowledge_domains_dir(knowledge_dir: str | Path) -> Path:
    """Return ``<knowledge_dir>/domains`` after rejecting symlinked directories."""
    kdir = Path(knowledge_dir).expanduser()
    _assert_no_symlink_components(kdir, label="knowledge_dir")
    domains_dir = kdir / "domains"
    _assert_no_symlink_components(domains_dir, label="domains directory")
    return domains_dir


async def seed_from_backend(
    backend: ExecutionBackend,
    knowledge_dir: str,
    *,
    schemas: Sequence[str] | None = None,
    include: Sequence[str] | None = None,
    exclude: Sequence[str] | None = None,
    dry_run: bool = False,
) -> SeedFromDbResult:
    """Introspect a live ExecutionBackend and idempotently seed domain catalogs.

    Works with both ``DirectBackend`` and ``McpProxyBackend``, gracefully handles
    partial metadata (missing comments or column lists), and never overwrites
    human-authored markdown notes or frontmatter rules.
    """
    knowledge_path = _assert_safe_knowledge_domains_dir(knowledge_dir)
    if not dry_run:
        knowledge_path.mkdir(parents=True, exist_ok=True)

    all_tables = await backend.list_tables()
    schema_filters = {s.strip().lower() for s in (schemas or []) if s.strip()}
    include_patterns = [p for p in (include or []) if p.strip()]
    exclude_patterns = [p for p in (exclude or []) if p.strip()]

    selected: list[TableInfo] = []
    for tbl in all_tables:
        if is_system_table(tbl.full_name) or is_system_table(tbl.name):
            continue

        if schema_filters:
            tbl_schema = (tbl.schema or "").strip().lower()
            cat_schema = (
                f"{tbl.catalog.strip().lower()}.{tbl_schema}"
                if tbl.catalog and tbl_schema
                else tbl_schema
            )
            effective_schema = tbl_schema or "default"
            if (
                tbl_schema not in schema_filters
                and cat_schema not in schema_filters
                and effective_schema not in schema_filters
            ):
                continue

        match_candidates = list(
            dict.fromkeys(
                c.lower()
                for c in (tbl.name, tbl.full_name, tbl.qualified_name)
                if c
            )
        )
        if include_patterns and not _matches_any_pattern(match_candidates, include_patterns):
            continue
        if exclude_patterns and _matches_any_pattern(match_candidates, exclude_patterns):
            continue

        selected.append(tbl)

    skipped = len(all_tables) - len(selected)
    domains: dict[str, list[dict[str, Any]]] = {}

    for tbl in selected:
        lookup_name = tbl.qualified_name or tbl.full_name or tbl.name
        detail: TableInfo | None = None
        try:
            detail = await backend.get_table_schema(lookup_name)
        except Exception as exc:
            logger.warning(
                "Partial metadata fallback for '{}': get_table_schema failed ({})",
                lookup_name,
                exc,
            )

        effective = detail or tbl
        table_id = _table_seed_identifier(effective)
        domain = _safe_domain_name(effective.schema) if effective.schema else "default"
        columns_data = [
            {
                "name": col.name,
                "type": col.data_type or "unknown",
                "comment": col.comment or "",
                "nullable": col.nullable,
            }
            for col in (effective.columns or [])
            if getattr(col, "name", "")
        ]
        partition_by = [
            col.name
            for col in (effective.columns or [])
            if getattr(col, "is_partition", False) and getattr(col, "name", "")
        ]
        domains.setdefault(domain, []).append(
            {
                "table": table_id,
                "comment": effective.comment or tbl.comment or "",
                "columns": columns_data,
                "partition_by": partition_by,
                "required_filters": [],
            }
        )

    result = SeedFromDbResult(
        tables_seeded=len(selected),
        tables_skipped=skipped,
        dry_run=dry_run,
    )

    for domain in sorted(domains):
        deduped = _dedupe_by_key(domains[domain], "table")
        table_names = [t["table"] for t in deduped]
        filepath = knowledge_path / f"{domain}.md"
        existed = filepath.exists()

        if not dry_run:
            existing_subsections = _read_existing_database_subsections(filepath)
            _upsert_domain_catalog(
                knowledge_path,
                domain,
                section_name="database",
                section_markdown=_render_database_section(
                    deduped, existing_subsections=existing_subsections
                ),
                tables=table_names,
                columns_by_table={
                    t["table"]: [c["name"] for c in t.get("columns", [])]
                    for t in deduped
                    if t.get("columns")
                },
                table_rules=_build_table_rules(deduped),
                confidence="high",
            )

        result.domains.append(
            DomainSeedSummary(
                domain=domain,
                filepath=filepath,
                tables=table_names,
                created=not existed,
            )
        )

    logger.info(
        "{} {} tables across {} domains from live backend ({} skipped)",
        "Would seed" if dry_run else "Seeded",
        result.tables_seeded,
        len(result.domains),
        result.tables_skipped,
    )
    return result


def seed_from_schema(
    schema_dir: str,
    knowledge_dir: str,
    *,
    dialect: str | None = None,
) -> int:
    """Parse CREATE TABLE SQL files via sqlglot and idempotently seed domain catalogs.

    Supports both ``<schema_dir>/<domain>/*.sql`` and flat ``<schema_dir>/*.sql``.
    Returns the number of domains seeded.
    """
    schema_path = Path(schema_dir)
    knowledge_path = _assert_safe_knowledge_domains_dir(knowledge_dir)
    knowledge_path.mkdir(parents=True, exist_ok=True)

    if not schema_path.exists():
        logger.warning("Schema directory not found: {}", schema_dir)
        return 0

    domains: dict[str, list[dict[str, Any]]] = {}

    # 1. Subdirectory layout: schema/<domain>/*.sql
    for domain_dir in sorted(schema_path.iterdir()):
        if not domain_dir.is_dir():
            continue
        domain = _safe_domain_name(domain_dir.name)
        for sql_file in sorted(domain_dir.glob("*.sql")):
            parsed_tables = _parse_create_tables(
                sql_file.read_text(), domain, dialect=dialect
            )
            for table_info in parsed_tables:
                domains.setdefault(domain, []).append(table_info)

    # 2. Flat layout: schema/*.sql (domain inferred from table schema or file stem)
    for sql_file in sorted(schema_path.glob("*.sql")):
        parsed_tables = _parse_create_tables(
            sql_file.read_text(), sql_file.stem, dialect=dialect
        )
        for table_info in parsed_tables:
            inferred_domain = _infer_domain_from_table(table_info["table"], sql_file.stem)
            domains.setdefault(inferred_domain, []).append(table_info)

    for domain, tables in domains.items():
        deduped = _dedupe_by_key(tables, "table")
        _upsert_domain_catalog(
            knowledge_path,
            domain,
            section_name="schema",
            section_markdown=_render_schema_section(deduped, source="schema/"),
            tables=[t["table"] for t in deduped],
            columns_by_table={
                t["table"]: [c["name"] for c in t.get("columns", [])]
                for t in deduped
                if t.get("columns")
            },
            table_rules=_build_table_rules(deduped),
            confidence="high",
        )

    logger.info("Seeded {} domains from schema/", len(domains))
    return len(domains)


def seed_from_dbt(dbt_dir: str, knowledge_dir: str) -> int:
    """Seed domain catalogs idempotently from a dbt project (manifest.json and/or models YAML).

    Returns the number of dbt models/sources processed.
    """
    dbt_path = Path(dbt_dir)
    knowledge_path = _assert_safe_knowledge_domains_dir(knowledge_dir)
    knowledge_path.mkdir(parents=True, exist_ok=True)

    if not dbt_path.exists():
        logger.warning("dbt directory not found: {}", dbt_dir)
        return 0

    domain_models: dict[str, dict[str, dict[str, Any]]] = {}

    # 1. Parse target/manifest.json (or direct manifest.json file)
    manifest_path = (
        dbt_path
        if dbt_path.is_file() and dbt_path.name == "manifest.json"
        else dbt_path / "target" / "manifest.json"
    )
    if manifest_path.exists() and manifest_path.is_file():
        for domain, model in _parse_dbt_manifest(manifest_path):
            domain_models.setdefault(domain, {})[model["table"].lower()] = model

    # 2. Parse models/**/*.yml and models/**/*.yaml (or dbt_path/**/*.yml if dbt_path is models/)
    yaml_root = dbt_path / "models" if (dbt_path / "models").is_dir() else dbt_path
    if yaml_root.is_dir():
        yaml_files = sorted(
            list(yaml_root.rglob("*.yml")) + list(yaml_root.rglob("*.yaml"))
        )
        for yml_file in yaml_files:
            if yml_file.name in ("dbt_project.yml", "packages.yml", "profiles.yml"):
                continue
            for domain, model in _parse_dbt_yaml(yml_file, yaml_root):
                key = model["table"].lower()
                existing = _find_existing_dbt_model(domain_models, domain, key)
                if existing is not None:
                    _merge_model_info(existing, model)
                else:
                    domain_models.setdefault(domain, {})[key] = model

    total = 0
    for domain, models_map in domain_models.items():
        models = list(models_map.values())
        total += len(models)
        _upsert_domain_catalog(
            knowledge_path,
            domain,
            section_name="dbt",
            section_markdown=_render_dbt_section(models),
            tables=[m["table"] for m in models],
            columns_by_table={
                m["table"]: [c["name"] for c in m.get("columns", [])]
                for m in models
                if m.get("columns")
            },
            table_rules=_build_table_rules(models),
            confidence="high",
        )

    logger.info("Processed {} dbt models across {} domains", total, len(domain_models))
    return total


def seed_from_sqlmesh(
    models_dir: str,
    knowledge_dir: str,
    *,
    dialect: str | None = None,
) -> int:
    """Parse SQLMesh MODEL blocks and idempotently enrich domain catalogs.

    Returns the number of models processed.
    """
    models_path = Path(models_dir)
    knowledge_path = _assert_safe_knowledge_domains_dir(knowledge_dir)
    knowledge_path.mkdir(parents=True, exist_ok=True)

    if not models_path.exists():
        logger.warning("SQLMesh models directory not found: {}", models_dir)
        return 0

    count = 0
    domain_models: dict[str, list[dict[str, Any]]] = {}

    # Subdirectory layout: sqlmesh/models/<domain>/*.sql
    for domain_dir in sorted(models_path.iterdir()):
        if not domain_dir.is_dir():
            continue
        domain = _safe_domain_name(domain_dir.name)
        for sql_file in sorted(domain_dir.glob("*.sql")):
            model_info = _parse_sqlmesh_model(sql_file.read_text(), dialect=dialect)
            if model_info:
                model_info["source_file"] = _rel_source(sql_file, models_path)
                domain_models.setdefault(domain, []).append(model_info)
                count += 1

    # Flat layout: sqlmesh/models/*.sql
    for sql_file in sorted(models_path.glob("*.sql")):
        model_info = _parse_sqlmesh_model(sql_file.read_text(), dialect=dialect)
        if model_info:
            model_info["source_file"] = _rel_source(sql_file, models_path)
            domain = _infer_domain_from_table(model_info["name"], sql_file.stem)
            domain_models.setdefault(domain, []).append(model_info)
            count += 1

    for domain, models in domain_models.items():
        deduped = _dedupe_by_key(models, "name")
        _upsert_domain_catalog(
            knowledge_path,
            domain,
            section_name="sqlmesh",
            section_markdown=_render_sqlmesh_section(deduped),
            tables=[m["name"] for m in deduped if m.get("name")],
            columns_by_table={
                m["name"]: [c["name"] for c in m.get("columns", [])]
                for m in deduped
                if m.get("name") and m.get("columns")
            },
            table_rules=_build_table_rules(
                [
                    {
                        "table": m["name"],
                        "partition_by": m.get("partition_by", []),
                        "required_filters": m.get("required_filters", []),
                    }
                    for m in deduped
                    if m.get("name")
                ]
            ),
            confidence="medium",
        )

    logger.info("Processed {} SQLMesh models across {} domains", count, len(domain_models))
    return count


def _parse_create_table(
    sql: str,
    domain: str,
    *,
    dialect: str | None = None,
) -> dict[str, Any] | None:
    """Parse the first CREATE TABLE statement in ``sql`` via sqlglot AST."""
    tables = _parse_create_tables(sql, domain, dialect=dialect)
    return tables[0] if tables else None


def _parse_create_tables(
    sql: str,
    domain: str,
    *,
    dialect: str | None = None,
) -> list[dict[str, Any]]:
    """Parse one or more CREATE TABLE statements using dialect-aware sqlglot ASTs."""
    norm_dialect = dialect.strip().lower() if dialect and dialect.strip() else None
    statements: list[exp.Expression] = []

    dialects_to_try = [norm_dialect] if norm_dialect else [None, "spark", "trino", "postgres"]
    for cand_dialect in dialects_to_try:
        try:
            parsed = [s for s in sqlglot.parse(sql, dialect=cand_dialect) if s is not None]
            if any(isinstance(s, exp.Create) for s in parsed):
                statements = parsed
                norm_dialect = cand_dialect
                break
        except sqlglot.errors.ParseError:
            continue

    results: list[dict[str, Any]] = []
    for stmt in statements:
        if not isinstance(stmt, exp.Create):
            continue
        if str(stmt.args.get("kind") or "").upper() not in ("TABLE", ""):
            continue
        info = _extract_create_table_info(stmt, dialect=norm_dialect)
        if info:
            results.append(info)
    return results


def _extract_create_table_info(
    stmt: exp.Create,
    *,
    dialect: str | None = None,
) -> dict[str, Any] | None:
    target = stmt.this
    columns: list[dict[str, str]] = []
    col_names_seen: set[str] = set()

    if isinstance(target, exp.Schema):
        table_expr = target.this
        for col_def in target.expressions:
            if isinstance(col_def, exp.ColumnDef):
                col_dict = _extract_column_def(col_def, dialect=dialect)
                if col_dict["name"].lower() not in col_names_seen:
                    col_names_seen.add(col_dict["name"].lower())
                    columns.append(col_dict)
    elif isinstance(target, exp.Table):
        table_expr = target
    else:
        return None

    if not isinstance(table_expr, exp.Table):
        return None

    table_name = format_table_expr(table_expr)
    if not table_name:
        return None

    table_comment = ""
    partition_by: list[str] = []

    props = stmt.args.get("properties")
    if isinstance(props, exp.Properties):
        for prop in props.expressions:
            # Table comment (Spark/Trino/Snowflake/MySQL)
            if isinstance(prop, exp.SchemaCommentProperty) and prop.this is not None:
                table_comment = str(prop.this.name)

            # PARTITIONED BY (...) / PARTITION BY ... (must precede exp.Property check!)
            elif isinstance(prop, exp.PartitionedByProperty):
                part_cols, extra_col_defs = _extract_partition_property(
                    prop, dialect=dialect
                )
                partition_by.extend(part_cols)
                for col_dict in extra_col_defs:
                    if col_dict["name"].lower() not in col_names_seen:
                        col_names_seen.add(col_dict["name"].lower())
                        columns.append(col_dict)

            # Snowflake CLUSTER BY (...)
            elif isinstance(prop, exp.Cluster):
                for col in prop.find_all(exp.Column):
                    if col.name:
                        partition_by.append(col.name)

            # BigQuery OPTIONS(description=...) or Trino WITH (partitioning = ARRAY[...])
            elif isinstance(prop, exp.Property):
                prop_key = str(prop.name or "").strip().lower()
                prop_val = prop.args.get("value")
                if prop_key in ("description", "comment") and prop_val is not None:
                    table_comment = str(prop_val.name)
                elif prop_key in ("partitioning", "partitioned_by") and prop_val is not None:
                    partition_by.extend(_extract_partition_values(prop_val))

    dedup_partitions = list(dict.fromkeys(p for p in partition_by if p))
    return {
        "table": table_name,
        "comment": table_comment,
        "columns": columns,
        "partition_by": dedup_partitions,
        "partition_column": dedup_partitions[0] if dedup_partitions else None,
    }


def _extract_column_def(
    col_def: exp.ColumnDef, *, dialect: str | None = None
) -> dict[str, str]:
    col_type = col_def.kind.sql(dialect=dialect) if col_def.kind is not None else ""
    comment = ""
    for constraint in col_def.constraints:
        kind = constraint.kind
        if isinstance(kind, exp.CommentColumnConstraint) and kind.this is not None:
            comment = str(kind.this.name)
            break
        if isinstance(kind, exp.Properties):
            for p in kind.expressions:
                if isinstance(p, exp.Property) and str(p.name or "").lower() in (
                    "description",
                    "comment",
                ):
                    val = p.args.get("value")
                    if val is not None:
                        comment = str(val.name)
                        break
    return {
        "name": col_def.name,
        "type": col_type,
        "comment": comment,
    }


def _extract_partition_property(
    prop: exp.PartitionedByProperty, *, dialect: str | None = None
) -> tuple[list[str], list[dict[str, str]]]:
    cols: list[str] = []
    extra_defs: list[dict[str, str]] = []
    inner = prop.this

    if isinstance(inner, exp.Schema):
        for expr in inner.expressions:
            if isinstance(expr, exp.ColumnDef):
                cols.append(expr.name)
                extra_defs.append(_extract_column_def(expr, dialect=dialect))
            elif isinstance(expr, (exp.Identifier, exp.Column)):
                cols.append(expr.name)
            else:
                for ident in expr.find_all(exp.Column):
                    if ident.name:
                        cols.append(ident.name)
    elif isinstance(inner, (exp.Identifier, exp.Column)):
        cols.append(inner.name)
    elif inner is not None:
        # e.g. Postgres PARTITION BY RANGE (invoice_date) or BigQuery PARTITION BY DATE(ts)
        found_cols = [c.name for c in inner.find_all(exp.Column) if c.name]
        if found_cols:
            cols.extend(found_cols)
        else:
            for ident in inner.find_all(exp.Identifier):
                if ident.name:
                    cols.append(ident.name)

    return cols, extra_defs


def _extract_partition_values(val: exp.Expression) -> list[str]:
    """Extract column names from Trino/Iceberg partitioning arrays like ARRAY['day(ts)', 'dt']."""
    raw_items: list[str] = []
    if isinstance(val, exp.Array):
        for elem in val.expressions:
            if isinstance(elem, exp.Literal):
                raw_items.append(str(elem.this))
            elif isinstance(elem, (exp.Column, exp.Identifier)):
                raw_items.append(elem.name)
    elif isinstance(val, exp.Literal):
        raw_items.append(str(val.this))

    cols: list[str] = []
    for item in raw_items:
        stripped = item.strip()
        m = _TRANSFORM_COL_RE.match(stripped)
        if m:
            cols.append(m.group(1))
        elif stripped:
            cols.append(stripped)
    return cols


def _parse_dbt_manifest(manifest_path: Path) -> list[tuple[str, dict[str, Any]]]:
    """Parse dbt target/manifest.json into (domain, model_dict) pairs."""
    try:
        data = json.loads(manifest_path.read_text())
    except (json.JSONDecodeError, OSError) as exc:
        logger.warning("Failed to parse dbt manifest {}: {}", manifest_path, exc)
        return []

    results: list[tuple[str, dict[str, Any]]] = []
    all_nodes: dict[str, Any] = {}
    if isinstance(data.get("nodes"), dict):
        all_nodes.update(data["nodes"])
    if isinstance(data.get("sources"), dict):
        all_nodes.update(data["sources"])

    for node in all_nodes.values():
        if not isinstance(node, dict):
            continue
        res_type = node.get("resource_type")
        if res_type not in ("model", "seed", "snapshot", "source"):
            continue

        schema = str(node.get("schema") or "")
        name = str(node.get("alias") or node.get("identifier") or node.get("name") or "")
        if not name:
            continue

        table_name = f"{schema}.{name}" if schema else name
        fqn = node.get("fqn") or []
        if res_type == "source":
            domain_raw = node.get("source_name") or schema or "dbt"
        else:
            domain_raw = fqn[1] if len(fqn) >= 3 else (schema or "dbt")
        domain = _safe_domain_name(str(domain_raw))

        columns: list[dict[str, str]] = []
        raw_cols = node.get("columns") or {}
        if isinstance(raw_cols, dict):
            for col_name, col_meta in raw_cols.items():
                if not isinstance(col_meta, dict):
                    continue
                columns.append(
                    {
                        "name": str(col_meta.get("name") or col_name),
                        "type": str(col_meta.get("data_type") or ""),
                        "comment": str(col_meta.get("description") or ""),
                    }
                )

        config = node.get("config") or {}
        meta = {**(node.get("meta") or {}), **(config.get("meta") or {})}
        partition_by = _parse_dbt_partition_by(
            config.get("partition_by") or meta.get("partition_by")
        )
        required_filters = _as_list(meta.get("required_filters"))
        tags = _as_list(node.get("tags")) + _as_list(config.get("tags"))

        results.append(
            (
                domain,
                {
                    "table": table_name,
                    "comment": str(node.get("description") or ""),
                    "columns": columns,
                    "tags": list(dict.fromkeys(tags)),
                    "partition_by": partition_by,
                    "required_filters": required_filters,
                    "materialized": str(config.get("materialized") or res_type),
                },
            )
        )

    return results


def _parse_dbt_yaml(
    yml_file: Path, yaml_root: Path
) -> list[tuple[str, dict[str, Any]]]:
    """Parse a dbt schema YAML file (models: / sources:) into (domain, model_dict) pairs."""
    try:
        raw_text = yml_file.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        logger.warning("Failed to read dbt YAML {} ({})", yml_file, type(exc).__name__)
        return []
    try:
        data = yaml.safe_load(raw_text)
    except Exception as exc:
        mark = getattr(exc, "problem_mark", None)
        loc = f" (line {mark.line + 1}, col {mark.column + 1})" if mark else ""
        logger.warning("Failed to parse dbt YAML {}{} ({})", yml_file, loc, type(exc).__name__)
        return []

    if not isinstance(data, dict):
        return []

    rel = yml_file.relative_to(yaml_root)
    default_domain = _safe_domain_name(rel.parts[0] if len(rel.parts) > 1 else yml_file.stem)
    results: list[tuple[str, dict[str, Any]]] = []

    # Models
    for model in data.get("models") or []:
        if not isinstance(model, dict) or not model.get("name"):
            continue
        config = model.get("config") or {}
        meta = {**(model.get("meta") or {}), **(config.get("meta") or {})}
        schema = str(config.get("schema") or meta.get("schema") or "")
        name = str(config.get("alias") or model["name"])
        table_name = f"{schema}.{name}" if schema else name
        domain = _safe_domain_name(str(meta.get("domain") or default_domain))

        columns = [
            {
                "name": str(c["name"]),
                "type": str(c.get("data_type") or ""),
                "comment": str(c.get("description") or ""),
            }
            for c in (model.get("columns") or [])
            if isinstance(c, dict) and c.get("name")
        ]
        partition_by = _parse_dbt_partition_by(
            config.get("partition_by") or meta.get("partition_by")
        )
        required_filters = _as_list(meta.get("required_filters"))
        tags = _as_list(model.get("tags")) + _as_list(config.get("tags"))

        results.append(
            (
                domain,
                {
                    "table": table_name,
                    "comment": str(model.get("description") or ""),
                    "columns": columns,
                    "tags": list(dict.fromkeys(tags)),
                    "partition_by": partition_by,
                    "required_filters": required_filters,
                    "materialized": str(config.get("materialized") or "model"),
                },
            )
        )

    # Sources
    for source in data.get("sources") or []:
        if not isinstance(source, dict):
            continue
        src_schema = str(source.get("schema") or source.get("name") or "")
        domain = _safe_domain_name(str(source.get("name") or default_domain))
        for tbl in source.get("tables") or []:
            if not isinstance(tbl, dict) or not tbl.get("name"):
                continue
            tbl_name = str(tbl.get("identifier") or tbl["name"])
            full = f"{src_schema}.{tbl_name}" if src_schema else tbl_name
            meta = tbl.get("meta") or {}
            columns = [
                {
                    "name": str(c["name"]),
                    "type": str(c.get("data_type") or ""),
                    "comment": str(c.get("description") or ""),
                }
                for c in (tbl.get("columns") or [])
                if isinstance(c, dict) and c.get("name")
            ]
            results.append(
                (
                    domain,
                    {
                        "table": full,
                        "comment": str(tbl.get("description") or ""),
                        "columns": columns,
                        "tags": _as_list(tbl.get("tags")),
                        "partition_by": _parse_dbt_partition_by(meta.get("partition_by")),
                        "required_filters": _as_list(meta.get("required_filters")),
                        "materialized": "source",
                    },
                )
            )

    return results


def _parse_dbt_partition_by(raw: Any) -> list[str]:
    if not raw:
        return []
    if isinstance(raw, str):
        return [raw.strip()] if raw.strip() else []
    if isinstance(raw, dict):
        field_name = raw.get("field") or raw.get("column")
        return [str(field_name)] if field_name else []
    if isinstance(raw, list):
        out: list[str] = []
        for item in raw:
            out.extend(_parse_dbt_partition_by(item))
        return list(dict.fromkeys(out))
    return []


def _parse_sqlmesh_model(
    sql: str, *, dialect: str | None = None
) -> dict[str, Any] | None:
    """Parse a SQLMesh MODEL block for metadata, partition columns, and lineage."""
    model_match = re.search(r"MODEL\s*\((.*?)\);", sql, re.DOTALL | re.IGNORECASE)
    if not model_match:
        return None

    block = model_match.group(1)
    info: dict[str, Any] = {}

    name_match = re.search(r"\bname\s+([^\s,]+)", block)
    if name_match:
        info["name"] = name_match.group(1).strip().strip('"`')

    kind_match = re.search(r"\bkind\s+(\w+)", block)
    if kind_match:
        info["kind"] = kind_match.group(1)

    grain_match = re.search(r"\bgrain\s*\(([^)]+)\)", block)
    if grain_match:
        info["grain"] = [g.strip().strip('"`') for g in grain_match.group(1).split(",") if g.strip()]

    cron_match = re.search(r"\bcron\s+'([^']+)'", block)
    if cron_match:
        info["cron"] = cron_match.group(1)

    desc_match = re.search(r"\bdescription\s+'([^']+)'", block)
    if desc_match:
        info["description"] = desc_match.group(1)

    # Extract partition columns from time_column or partitioned_by
    partition_by: list[str] = []
    time_col_match = re.search(r"\btime_column\s+(?:\(\s*)?([A-Za-z_][A-Za-z0-9_]*)", block)
    if time_col_match:
        partition_by.append(time_col_match.group(1))
    part_by_match = re.search(r"\bpartitioned_by\s*\(([^)]+)\)", block)
    if part_by_match:
        for item in part_by_match.group(1).split(","):
            col = item.strip().strip('"`\'')
            m = _TRANSFORM_COL_RE.match(col)
            partition_by.append(m.group(1) if m else col)
    if partition_by:
        info["partition_by"] = list(dict.fromkeys(p for p in partition_by if p))

    # Extract declared columns
    cols_match = re.search(r"\bcolumns\s*\((.*?)\)\s*(?:,|\)|$)", block, re.DOTALL)
    if cols_match:
        columns = []
        for line in cols_match.group(1).strip().split("\n"):
            line = line.strip().rstrip(",")
            if not line or line.startswith("--"):
                continue
            parts = line.split(None, 1)
            if len(parts) == 2:
                columns.append({"name": parts[0].strip('"`'), "type": parts[1].strip()})
        if columns:
            info["columns"] = columns

    # Extract source tables via sqlglot (falling back to regex if SQLMesh macros fail parse)
    body = sql[model_match.end() :].strip()
    source_tables: list[str] = []
    if body:
        try:
            # Replace SQLMesh @macro tokens with dummy literals so sqlglot parses cleanly
            sanitized_body = re.sub(r"@[A-Za-z_][A-Za-z0-9_]*", "'macro'", body)
            parsed = sqlglot.parse_one(sanitized_body, dialect=dialect)
            source_tables = extract_tables(parsed)
        except Exception:
            source_tables = list(
                dict.fromkeys(
                    re.findall(r"(?:FROM|JOIN)\s+([A-Za-z0-9_]+\.[A-Za-z0-9_]+)", body, re.IGNORECASE)
                )
            )
    info["source_tables"] = source_tables

    return info if info.get("name") else None


_MANAGED_COL_ROW_RE = re.compile(r"^\|\s*`([^`]+)`\s*\|")


_SEEDED_COLS_META_RE = re.compile(r"<!--\s*sqlkeeper:seeded_columns:(\{.*?\})\s*-->")


def _extract_previously_seeded_columns(
    body: str, start_marker: str, end_marker: str
) -> dict[str, set[str]]:
    """Read the previously seeded columns metadata recorded inside a managed section."""
    pattern = re.compile(
        rf"{re.escape(start_marker)}(.*?){re.escape(end_marker)}",
        re.DOTALL,
    )
    match = pattern.search(body)
    if not match:
        return {}
    section_text = match.group(1)
    merged_meta: dict[str, set[str]] = {}
    found_meta = False
    for meta_match in _SEEDED_COLS_META_RE.finditer(section_text):
        try:
            loaded = json.loads(meta_match.group(1))
            if isinstance(loaded, dict):
                found_meta = True
                for tbl, cols in loaded.items():
                    if isinstance(cols, list):
                        merged_meta[str(tbl)] = {str(c) for c in cols if isinstance(c, str)}
        except (json.JSONDecodeError, TypeError):
            pass
    if found_meta:
        return merged_meta
    # Fallback for legacy catalogs seeded before metadata comment existed
    cols_by_table: dict[str, set[str]] = {}
    current_table: str | None = None
    for line in section_text.splitlines():
        stripped = line.strip()
        heading = _DB_SUBSECTION_HEADING_RE.match(stripped)
        if heading:
            current_table = heading.group(1).strip()
            cols_by_table.setdefault(current_table, set())
            continue
        if current_table is not None:
            col_match = _MANAGED_COL_ROW_RE.match(stripped)
            if col_match:
                cols_by_table[current_table].add(col_match.group(1).strip())
    return cols_by_table


def _upsert_domain_catalog(
    knowledge_path: Path,
    domain: str,
    *,
    section_name: str,
    section_markdown: str,
    tables: list[str],
    columns_by_table: dict[str, list[str]],
    table_rules: dict[str, dict[str, list[str]]],
    confidence: str = "high",
) -> Path:
    """Create or idempotently update ``domains/<domain>.md`` without duplicate sections."""
    _assert_no_symlink_components(knowledge_path, label="domains directory")
    filepath = knowledge_path / f"{domain}.md"
    if filepath.is_symlink():
        raise ValueError(f"Refusing to write domain catalog through symlink: {filepath}")
    _ensure_within(filepath, knowledge_path)
    start_marker = _SECTION_START_TMPL.format(name=section_name)
    end_marker = _SECTION_END_TMPL.format(name=section_name)

    if filepath.exists():
        existing_text = filepath.read_text()
        existing_fm, existing_body = _split_frontmatter(existing_text)
    else:
        existing_fm = {}
        existing_body = f"# {domain.replace('_', ' ').title()} Domain\n"

    # Merge frontmatter idempotently: replace columns previously generated by this
    # seeder section while preserving any manually added columns not in that section.
    merged_tables = list(
        dict.fromkeys([*_as_list(existing_fm.get("tables")), *tables])
    )
    previously_seeded_cols = _extract_previously_seeded_columns(
        existing_body, start_marker, end_marker
    )
    existing_cols = existing_fm.get("columns")
    merged_cols: dict[str, list[str]] = (
        dict(existing_cols) if isinstance(existing_cols, dict) else {}
    )
    affected_tables = list(dict.fromkeys([*tables, *columns_by_table.keys()]))
    for tbl in affected_tables:
        cols = list(columns_by_table.get(tbl) or [])
        prev_generated = previously_seeded_cols.get(tbl, set())
        existing_tbl_cols = _as_list(merged_cols.get(tbl))
        manual_cols = [c for c in existing_tbl_cols if c not in prev_generated]
        combined = list(dict.fromkeys([*cols, *manual_cols]))
        if combined:
            merged_cols[tbl] = combined
        elif prev_generated:
            merged_cols.pop(tbl, None)

    # Preserve tracked seeded-column metadata for tables not updated in a filtered run,
    # and emit exactly one metadata comment at the end of the managed section.
    seeded_cols_payload: dict[str, list[str]] = {
        tbl: sorted(cols) for tbl, cols in previously_seeded_cols.items() if cols
    }
    for tbl in affected_tables:
        new_cols = list(dict.fromkeys(columns_by_table.get(tbl) or []))
        if new_cols:
            seeded_cols_payload[tbl] = new_cols
        else:
            seeded_cols_payload.pop(tbl, None)
    clean_section_markdown = _SEEDED_COLS_META_RE.sub("", section_markdown).strip()
    meta_comment = (
        f"<!-- sqlkeeper:seeded_columns:{json.dumps(seeded_cols_payload, sort_keys=True, separators=(',', ':'))} -->"
    )
    wrapped_section = f"{start_marker}\n{clean_section_markdown}\n{meta_comment}\n{end_marker}"

    existing_rules = existing_fm.get("table_rules")
    merged_rules: dict[str, dict[str, list[str]]] = {}
    if isinstance(existing_rules, dict):
        for tbl, rule_cfg in existing_rules.items():
            if isinstance(rule_cfg, dict):
                merged_rules[str(tbl)] = {
                    str(k): _as_list(v) for k, v in rule_cfg.items() if _as_list(v)
                }
    for tbl, rule_cfg in table_rules.items():
        current = merged_rules.setdefault(tbl, {})
        for rule_key, cols in rule_cfg.items():
            combined = list(dict.fromkeys([*current.get(rule_key, []), *cols]))
            if combined:
                current[rule_key] = combined

    frontmatter: dict[str, Any] = {
        "type": "domain_catalog",
        "domain": domain,
        "created": existing_fm.get("created") or date.today().isoformat(),
        "validated": existing_fm.get("validated"),
        "status": existing_fm.get("status") or "active",
        "confidence": existing_fm.get("confidence") or confidence,
        "tables": merged_tables,
    }
    if merged_cols:
        frontmatter["columns"] = merged_cols
    if merged_rules:
        frontmatter["table_rules"] = merged_rules
    # Preserve any additional human-authored frontmatter fields (e.g. partition_by,
    # required_filters, tags, owner) without clobbering them or restoring emptied managed keys.
    managed_keys = set(frontmatter.keys()) | {"columns", "table_rules"}
    for key, val in existing_fm.items():
        if key not in managed_keys and val is not None:
            frontmatter[key] = val

    # Replace existing managed section or append cleanly
    pattern = re.compile(
        rf"{re.escape(start_marker)}.*?{re.escape(end_marker)}",
        re.DOTALL,
    )
    if pattern.search(existing_body):
        new_body = pattern.sub(lambda _: wrapped_section, existing_body, count=1)
    else:
        new_body = existing_body.rstrip() + "\n\n" + wrapped_section + "\n"

    rendered = (
        f"---\n{yaml.safe_dump(frontmatter, default_flow_style=False, sort_keys=False)}---\n"
        f"{new_body.lstrip()}"
    )
    if not rendered.endswith("\n"):
        rendered += "\n"
    filepath.write_text(rendered)
    return filepath


def _split_frontmatter(text: str) -> tuple[dict[str, Any], str]:
    lines = text.splitlines(keepends=True)
    if lines and lines[0].rstrip("\r\n").rstrip(" \t") == "---":
        for idx in range(1, len(lines)):
            if lines[idx].rstrip("\r\n").rstrip(" \t") == "---":
                fm_text = "".join(lines[1:idx])
                body_text = "".join(lines[idx + 1 :])
                try:
                    fm = yaml.safe_load(fm_text) or {}
                    if isinstance(fm, dict):
                        return fm, body_text.lstrip("\n")
                except yaml.YAMLError:
                    pass
                break
    return {}, text


_DB_SUBSECTION_HEADING_RE = re.compile(r"^###\s+`([^`]+)`\s*$")


def _read_existing_database_subsections(filepath: Path) -> dict[str, str]:
    """Extract existing ``### `<table>` `` blocks inside the managed database section."""
    if not filepath.exists():
        return {}
    text = filepath.read_text()
    start_marker = _SECTION_START_TMPL.format(name="database")
    end_marker = _SECTION_END_TMPL.format(name="database")
    pattern = re.compile(
        rf"{re.escape(start_marker)}\n?(.*?){re.escape(end_marker)}",
        re.DOTALL,
    )
    match = pattern.search(text)
    if not match:
        return {}

    section = match.group(1)
    blocks: dict[str, str] = {}
    current_table: str | None = None
    current_lines: list[str] = []

    for line in section.splitlines():
        if _SEEDED_COLS_META_RE.match(line.strip()):
            continue
        heading = _DB_SUBSECTION_HEADING_RE.match(line.strip())
        if heading:
            if current_table is not None:
                blocks[current_table] = "\n".join(current_lines).rstrip()
            current_table = heading.group(1).strip()
            current_lines = [line]
        elif current_table is not None:
            current_lines.append(line)

    if current_table is not None:
        blocks[current_table] = "\n".join(current_lines).rstrip()

    return blocks


def _render_database_table_block(table: dict[str, Any]) -> str:
    lines = [f"### `{table['table']}`"]
    if table.get("comment"):
        lines.append(table["comment"])
    parts = table.get("partition_by") or []
    if parts:
        lines.append(
            "\n**Partition columns:** " + ", ".join(f"`{p}`" for p in parts)
        )
    if table.get("columns"):
        lines.append("\n| Column | Type | Description |")
        lines.append("|--------|------|-------------|")
        for col in table["columns"]:
            col_desc = str(col.get("comment") or "").replace("|", "\\|")
            col_type = str(col.get("type") or "unknown").replace("|", "\\|")
            lines.append(f"| `{col['name']}` | `{col_type}` | {col_desc} |")
    else:
        lines.append("\n*No column metadata returned by backend.*")
    return "\n".join(lines).rstrip()


def _render_database_section(
    tables: list[dict[str, Any]],
    *,
    existing_subsections: dict[str, str] | None = None,
) -> str:
    merged_blocks: dict[str, str] = dict(existing_subsections or {})
    lower_to_key: dict[str, str] = {k.lower(): k for k in merged_blocks}

    for table in tables:
        tbl_name = table["table"]
        prev_key = lower_to_key.get(tbl_name.lower())
        if prev_key is not None and prev_key != tbl_name:
            del merged_blocks[prev_key]
        merged_blocks[tbl_name] = _render_database_table_block(table)
        lower_to_key[tbl_name.lower()] = tbl_name

    lines = [
        f"## Database Tables ({len(merged_blocks)})",
        "\n*Seeded from live database backend.*",
        "",
    ]
    for block in merged_blocks.values():
        lines.append(block)
        lines.append("")
    return "\n".join(lines).rstrip()


def _render_schema_section(tables: list[dict[str, Any]], source: str) -> str:
    lines = [
        f"## Tables ({len(tables)})",
        f"\n*Seeded from `{source}`.*",
        "",
    ]
    for table in tables:
        lines.append(f"### `{table['table']}`")
        if table.get("comment"):
            lines.append(table["comment"])
        parts = table.get("partition_by") or []
        if parts:
            lines.append(
                "\n**Partition columns:** " + ", ".join(f"`{p}`" for p in parts)
            )
        if table.get("columns"):
            lines.append("\n| Column | Type | Description |")
            lines.append("|--------|------|-------------|")
            for col in table["columns"]:
                lines.append(
                    f"| `{col['name']}` | `{col['type']}` | {col.get('comment', '')} |"
                )
        lines.append("")
    return "\n".join(lines).strip()


def _render_dbt_section(models: list[dict[str, Any]]) -> str:
    lines = [f"## dbt Models ({len(models)})\n"]
    for model in models:
        lines.append(f"### `{model['table']}`")
        if model.get("comment"):
            lines.append(model["comment"])
        if model.get("materialized"):
            lines.append(f"- **Materialized:** {model['materialized']}")
        if model.get("tags"):
            lines.append(f"- **Tags:** {', '.join(f'`{t}`' for t in model['tags'])}")
        if model.get("partition_by"):
            lines.append(
                f"- **Partitioned by:** {', '.join(f'`{p}`' for p in model['partition_by'])}"
            )
        if model.get("required_filters"):
            lines.append(
                f"- **Required filters:** {', '.join(f'`{f}`' for f in model['required_filters'])}"
            )
        if model.get("columns"):
            lines.append("\n| Column | Type | Description |")
            lines.append("|--------|------|-------------|")
            for col in model["columns"]:
                lines.append(
                    f"| `{col['name']}` | `{col.get('type', '')}` | {col.get('comment', '')} |"
                )
        lines.append("")
    return "\n".join(lines).strip()


def _render_sqlmesh_section(models: list[dict[str, Any]]) -> str:
    lines = [f"## SQLMesh Models ({len(models)})\n"]
    for model in models:
        lines.append(f"### `{model.get('name', 'unknown')}`")
        if model.get("description"):
            lines.append(model["description"])
        if model.get("kind"):
            lines.append(f"- **Kind:** {model['kind']}")
        if model.get("cron"):
            lines.append(f"- **Schedule:** `{model['cron']}`")
        if model.get("grain"):
            lines.append(
                f"- **Grain:** {', '.join(f'`{g}`' for g in model['grain'])}"
            )
        if model.get("partition_by"):
            lines.append(
                f"- **Partitioned by:** {', '.join(f'`{p}`' for p in model['partition_by'])}"
            )
        if model.get("source_tables"):
            lines.append(
                f"- **Sources:** {', '.join(f'`{t}`' for t in model['source_tables'])}"
            )
        if model.get("source_file"):
            lines.append(f"- **File:** `{model['source_file']}`")
        lines.append("")
    return "\n".join(lines).strip()


def _build_table_rules(items: list[dict[str, Any]]) -> dict[str, dict[str, list[str]]]:
    rules: dict[str, dict[str, list[str]]] = {}
    for item in items:
        tbl = item.get("table")
        if not tbl:
            continue
        part = _as_list(item.get("partition_by"))
        req = _as_list(item.get("required_filters"))
        if part or req:
            entry: dict[str, list[str]] = {}
            if part:
                entry["partition_by"] = part
            if req:
                entry["required_filters"] = req
            rules[str(tbl)] = entry
    return rules


def _find_existing_dbt_model(
    domain_models: dict[str, dict[str, dict[str, Any]]],
    domain: str,
    table_key: str,
) -> dict[str, Any] | None:
    """Find a matching manifest/YAML dbt entry to merge into instead of duplicating."""
    same_domain = domain_models.get(domain, {})
    if table_key in same_domain:
        return same_domain[table_key]

    # Exact qualified table match across domains (e.g. manifest vs YAML domain mismatch)
    if "." in table_key:
        for models_map in domain_models.values():
            if table_key in models_map:
                return models_map[table_key]
        return None

    # Unqualified YAML model name (schema set in dbt_project.yml) matching a qualified entry
    same_domain_matches = [
        entry
        for existing_key, entry in same_domain.items()
        if "." in existing_key and existing_key.rsplit(".", 1)[-1] == table_key
    ]
    if len(same_domain_matches) == 1:
        return same_domain_matches[0]

    cross_domain_matches = [
        entry
        for models_map in domain_models.values()
        for existing_key, entry in models_map.items()
        if "." in existing_key and existing_key.rsplit(".", 1)[-1] == table_key
    ]
    if len(cross_domain_matches) == 1:
        return cross_domain_matches[0]

    return None


def _merge_model_info(base: dict[str, Any], overlay: dict[str, Any]) -> None:
    if overlay.get("comment") and not base.get("comment"):
        base["comment"] = overlay["comment"]
    if overlay.get("tags"):
        base["tags"] = list(dict.fromkeys([*base.get("tags", []), *overlay["tags"]]))
    if overlay.get("partition_by"):
        base["partition_by"] = list(
            dict.fromkeys([*base.get("partition_by", []), *overlay["partition_by"]])
        )
    if overlay.get("required_filters"):
        base["required_filters"] = list(
            dict.fromkeys([*base.get("required_filters", []), *overlay["required_filters"]])
        )
    if overlay.get("columns"):
        by_name = {c["name"].lower(): dict(c) for c in base.get("columns", [])}
        for col in overlay["columns"]:
            k = col["name"].lower()
            if k in by_name:
                if col.get("comment") and not by_name[k].get("comment"):
                    by_name[k]["comment"] = col["comment"]
                if col.get("type") and not by_name[k].get("type"):
                    by_name[k]["type"] = col["type"]
            else:
                by_name[k] = dict(col)
        base["columns"] = list(by_name.values())


def _safe_domain_name(name: str) -> str:
    try:
        return _sanitize_domain(name)
    except ValueError:
        cleaned = re.sub(r"[^a-z0-9_-]+", "_", name.lower()).strip("_-")
        return cleaned or "default"


def _infer_domain_from_table(table_name: str, fallback: str) -> str:
    parts = [p for p in table_name.split(".") if p]
    if len(parts) >= 2:
        return _safe_domain_name(parts[-2])
    return _safe_domain_name(fallback)


def _dedupe_by_key(items: list[dict[str, Any]], key: str) -> list[dict[str, Any]]:
    seen: dict[str, dict[str, Any]] = {}
    for item in items:
        k = str(item.get(key, "")).lower()
        if k:
            seen[k] = item
    return list(seen.values())


def _rel_source(sql_file: Path, models_path: Path) -> str:
    try:
        return str(sql_file.relative_to(models_path.parent.parent))
    except ValueError:
        return str(sql_file.relative_to(models_path))


def _as_list(val: Any) -> list[str]:
    if not val:
        return []
    if isinstance(val, str):
        return [val] if val.strip() else []
    if isinstance(val, (list, tuple, set)):
        return [str(v) for v in val if str(v).strip()]
    return []
