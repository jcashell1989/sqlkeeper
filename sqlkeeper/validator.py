"""Dialect-agnostic SQL validation, AST guardrails, and outer LIMIT enforcement."""

from __future__ import annotations

import re
from dataclasses import dataclass, field

import sqlglot
from sqlglot import exp

_MAX_EXPLAIN_DEPTH = 3

# AST node types that are strictly disallowed anywhere in a query (including CTEs/subqueries).
_DISALLOWED_NODES: tuple[type[exp.Expression], ...] = tuple(
    cls
    for cls in (
        exp.DDL,
        exp.DML,
        exp.Drop,
        exp.Alter,
        exp.Create,
        exp.Insert,
        exp.Update,
        exp.Delete,
        exp.Merge,
        exp.Copy,
        exp.Grant,
        exp.Revoke,
        exp.Set,
        exp.Command,
        exp.Into,
        getattr(exp, "TruncateTable", None),
        getattr(exp, "Transaction", None),
        getattr(exp, "Commit", None),
        getattr(exp, "Rollback", None),
        getattr(exp, "Use", None),
        getattr(exp, "Pragma", None),
        getattr(exp, "Attach", None),
        getattr(exp, "Detach", None),
    )
    if cls is not None
)

# Read-only SHOW subcommands allowed when a dialect falls back to exp.Command(this="SHOW").
_SAFE_SHOW_COMMAND_RE = re.compile(
    r"^\s*(?:TABLES|SCHEMAS|CATALOGS|COLUMNS|PARTITIONS|STATS|FUNCTIONS|"
    r"SESSION|DATABASES|VIEWS|INDEXES|GRANTS|CREATE\s+(?:TABLE|VIEW)|"
    r"ALL|[A-Za-z_][A-Za-z0-9_.]*)\b",
    re.IGNORECASE,
)

# Leading EXPLAIN option clauses before the inner SQL statement:
# - parenthesized options: (TYPE IO), (ANALYZE true, FORMAT JSON)
# - SQLite: QUERY PLAN
# - Postgres/Trino/MySQL keywords: ANALYZE, VERBOSE, COSTS, BUFFERS, TIMING, SUMMARY, EXTENDED, PARTITIONS, FORMAT <fmt>
_EXPLAIN_OPTION_PREFIX_RE = re.compile(
    r"^\s*(?:"
    r"\([^)]*\)"
    r"|(?:QUERY\s+PLAN"
    r"|ANALYZE|ANALYSE|VERBOSE|EXTENDED|PARTITIONS|COSTS|BUFFERS|TIMING|SUMMARY|SETTINGS|WAL"
    r"|FORMAT\s+\w+"
    r"|TYPE\s+\w+)\b"
    r")",
    re.IGNORECASE,
)

_ANALYZE_WORD_RE = re.compile(r"\bANALY[ZS]E\b", re.IGNORECASE)

_SYSTEM_SCHEMAS: frozenset[str] = frozenset(
    {
        "information_schema",
        "system",
        "pg_catalog",
        "pg_toast",
        "metadata",
        "jmx",
        "sys",
        "mysql",
        "performance_schema",
        "timescaledb_information",
        "timescaledb_experimental",
    }
)

_SYSTEM_SCHEMA_PREFIXES: tuple[str, ...] = (
    "pg_temp_",
    "pg_toast_temp_",
    "_timescaledb_",
)

_SQLITE_SYSTEM_TABLES: frozenset[str] = frozenset(
    {
        "sqlite_master",
        "sqlite_schema",
        "sqlite_temp_master",
        "sqlite_temp_schema",
    }
)

_PG_SYSTEM_TABLES: frozenset[str] = frozenset(
    {
        "pg_am",
        "pg_attrdef",
        "pg_attribute",
        "pg_available_extensions",
        "pg_cast",
        "pg_class",
        "pg_collation",
        "pg_constraint",
        "pg_conversion",
        "pg_database",
        "pg_depend",
        "pg_description",
        "pg_enum",
        "pg_extension",
        "pg_foreign_server",
        "pg_foreign_table",
        "pg_index",
        "pg_indexes",
        "pg_inherits",
        "pg_language",
        "pg_largeobject",
        "pg_locks",
        "pg_matviews",
        "pg_namespace",
        "pg_operator",
        "pg_partitioned_table",
        "pg_policies",
        "pg_prepared_statements",
        "pg_prepared_xacts",
        "pg_proc",
        "pg_publication",
        "pg_publication_tables",
        "pg_replication_slots",
        "pg_rewrite",
        "pg_roles",
        "pg_rules",
        "pg_sequences",
        "pg_settings",
        "pg_shadow",
        "pg_stat_activity",
        "pg_stat_all_indexes",
        "pg_stat_all_tables",
        "pg_stat_archiver",
        "pg_stat_bgwriter",
        "pg_stat_database",
        "pg_stat_database_conflicts",
        "pg_stat_io",
        "pg_stat_progress_vacuum",
        "pg_stat_replication",
        "pg_stat_slru",
        "pg_stat_statements",
        "pg_stat_subscription",
        "pg_stat_sys_indexes",
        "pg_stat_sys_tables",
        "pg_stat_user_functions",
        "pg_stat_user_indexes",
        "pg_stat_user_tables",
        "pg_stat_wal",
        "pg_statio_all_indexes",
        "pg_statio_all_sequences",
        "pg_statio_all_tables",
        "pg_statio_sys_indexes",
        "pg_statio_sys_sequences",
        "pg_statio_sys_tables",
        "pg_statio_user_indexes",
        "pg_statio_user_sequences",
        "pg_statio_user_tables",
        "pg_stats",
        "pg_stats_ext",
        "pg_tables",
        "pg_tablespace",
        "pg_timezone_names",
        "pg_trigger",
        "pg_type",
        "pg_user",
        "pg_views",
    }
)

_SYSTEM_UNQUALIFIED_TABLES: frozenset[str] = (
    _SQLITE_SYSTEM_TABLES
    | _PG_SYSTEM_TABLES
    | frozenset(
        {
            "duckdb_tables",
            "duckdb_columns",
            "duckdb_schemas",
            "duckdb_views",
            "duckdb_databases",
        }
    )
)


def is_system_schema(part: str) -> bool:
    """Return True if ``part`` names a built-in database or extension system schema."""
    lowered = part.strip().strip('"`[]').lower()
    if not lowered:
        return False
    return lowered in _SYSTEM_SCHEMAS or lowered.startswith(_SYSTEM_SCHEMA_PREFIXES)


def is_system_table(table: str) -> bool:
    """Return True if ``table`` refers to a built-in system catalog table or view.

    Matches both schema-qualified catalog tables (e.g. ``information_schema.tables``,
    ``pg_catalog.pg_class``, ``timescaledb_information.hypertables``,
    ``_timescaledb_catalog.hypertable``) and known unqualified system relations
    (e.g. ``pg_stat_user_tables``, ``pg_views``, ``sqlite_master``, ``sqlite_schema``).
    """
    norm = normalize_table_name(table)
    if not norm:
        return False
    parts = norm.split(".")
    if len(parts) >= 2:
        if any(is_system_schema(p) for p in parts[:-1]):
            return True
        return parts[-2] in ("main", "temp") and parts[-1] in _SQLITE_SYSTEM_TABLES
    return parts[0] in _SYSTEM_UNQUALIFIED_TABLES


@dataclass
class ValidationResult:
    is_valid: bool
    errors: list[str] = field(default_factory=list)
    tables_referenced: list[str] = field(default_factory=list)
    columns_referenced: list[str] = field(default_factory=list)
    has_limit: bool = False
    limit_value: int | None = None
    statement_type: str = ""


def normalize_table_name(table: str) -> str:
    """Normalize a 1-, 2-, or 3-part table identifier (strip quoting, lowercase)."""
    parts = [p.strip().strip('"`[]') for p in table.strip().split(".") if p.strip()]
    return ".".join(p.lower() for p in parts)


def table_matches(query_table: str, known_table: str) -> bool:
    """Match two table identifiers by trailing path segments (no raw substring matching).

    Examples:
        table_matches("orders", "sales.orders") -> True
        table_matches("sales.orders", "iceberg.sales.orders") -> True
        table_matches("iceberg.sales.orders", "sales.orders") -> True
        table_matches("ord", "sales.orders") -> False
        table_matches("finance.orders", "sales.orders") -> False
    """
    q_parts = [p for p in normalize_table_name(query_table).split(".") if p]
    k_parts = [p for p in normalize_table_name(known_table).split(".") if p]
    if not q_parts or not k_parts:
        return False
    shorter, longer = (
        (q_parts, k_parts) if len(q_parts) <= len(k_parts) else (k_parts, q_parts)
    )
    return longer[-len(shorter) :] == shorter


def format_table_expr(table: exp.Table) -> str:
    """Format an exp.Table into a unified 1/2/3-part dot-separated identifier."""
    parts = []
    if table.catalog:
        parts.append(table.catalog)
    if table.db:
        parts.append(table.db)
    if table.name:
        parts.append(table.name)
    return ".".join(parts)


def extract_cte_names(stmt: exp.Expression) -> set[str]:
    """Return lowercased names of all CTE aliases defined in the statement."""
    return {
        cte.alias_or_name.lower()
        for cte in stmt.find_all(exp.CTE)
        if cte.alias_or_name
    }


def extract_tables(stmt: exp.Expression) -> list[str]:
    """Extract unique real table references from an AST, excluding CTE aliases."""
    cte_names = extract_cte_names(stmt)
    tables: list[str] = []
    seen: set[str] = set()
    for table in stmt.find_all(exp.Table):
        if not table.catalog and not table.db and table.name.lower() in cte_names:
            continue
        full_name = format_table_expr(table)
        if full_name and full_name.lower() not in seen:
            seen.add(full_name.lower())
            tables.append(full_name)
    return tables


def _extract_outer_limit(stmt: exp.Expression) -> tuple[bool, int | None]:
    """Inspect LIMIT / FETCH / TOP on the outermost query expression only."""
    limit_node = stmt.args.get("limit")
    if limit_node is None:
        return False, None

    if isinstance(limit_node, exp.Limit):
        expr = limit_node.expression
        if isinstance(expr, exp.Literal) and expr.is_int:
            return True, int(expr.this)
        return True, None

    if isinstance(limit_node, exp.Fetch):
        count = limit_node.args.get("count")
        if isinstance(count, exp.Literal) and count.is_int:
            return True, int(count.this)
        return True, None

    return True, None


def _normalize_dialect(dialect: str | None) -> str | None:
    if dialect is None:
        return None
    cleaned = dialect.strip().lower()
    return cleaned or None


def _validate_explain_command(
    raw_tail: str,
    dialect: str | None,
    depth: int,
) -> ValidationResult:
    """Validate EXPLAIN <options> <inner_sql> by rejecting ANALYZE and recursing on inner SQL."""
    if depth >= _MAX_EXPLAIN_DEPTH:
        return ValidationResult(
            is_valid=False,
            errors=["Nested EXPLAIN depth exceeded."],
            statement_type="EXPLAIN",
        )

    remaining = raw_tail.strip()
    options_seen: list[str] = []

    while True:
        match = _EXPLAIN_OPTION_PREFIX_RE.match(remaining)
        if not match:
            break
        token = match.group(0)
        options_seen.append(token)
        remaining = remaining[match.end() :].lstrip()

    options_text = " ".join(options_seen)
    if _ANALYZE_WORD_RE.search(options_text):
        return ValidationResult(
            is_valid=False,
            errors=[
                "EXPLAIN ANALYZE is not allowed because it executes the underlying statement."
            ],
            statement_type="EXPLAIN",
        )

    if not remaining:
        return ValidationResult(
            is_valid=False,
            errors=["EXPLAIN must wrap a valid read-only SQL statement."],
            statement_type="EXPLAIN",
        )

    inner = _validate_impl(remaining, dialect=dialect, explain_depth=depth + 1)
    if not inner.is_valid:
        return ValidationResult(
            is_valid=False,
            errors=[f"EXPLAIN target rejected: {'; '.join(inner.errors)}"],
            statement_type="EXPLAIN",
        )

    return ValidationResult(
        is_valid=True,
        tables_referenced=inner.tables_referenced,
        columns_referenced=inner.columns_referenced,
        has_limit=False,
        statement_type="EXPLAIN",
    )


def validate(sql: str, dialect: str | None = None) -> ValidationResult:
    """Validate SQL for read-only safety and extract metadata using strict AST allowlisting."""
    return _validate_impl(sql, dialect=_normalize_dialect(dialect), explain_depth=0)


def _validate_impl(
    sql: str,
    *,
    dialect: str | None,
    explain_depth: int,
) -> ValidationResult:
    if not sql or not sql.strip():
        return ValidationResult(is_valid=False, errors=["Empty or unparseable SQL"])

    try:
        parsed = sqlglot.parse(sql, dialect=dialect)
    except sqlglot.errors.ParseError as e:
        return ValidationResult(
            is_valid=False,
            errors=[_format_parse_error(str(e))],
        )

    # Filter out trailing empty statements from trailing semicolons (e.g. "SELECT 1;")
    statements = [s for s in parsed if s is not None]
    if not statements:
        return ValidationResult(is_valid=False, errors=["Empty or unparseable SQL"])

    if len(statements) > 1:
        return ValidationResult(
            is_valid=False,
            errors=["Only single statements are allowed"],
        )

    stmt = statements[0]
    return _validate_ast(stmt, dialect=dialect, explain_depth=explain_depth)


def _validate_ast(
    stmt: exp.Expression,
    *,
    dialect: str | None,
    explain_depth: int,
) -> ValidationResult:
    stmt_type = type(stmt).__name__.upper()

    # Handle EXPLAIN if sqlglot produces an Explain node
    explain_cls = getattr(exp, "Explain", None)
    if explain_cls is not None and isinstance(stmt, explain_cls):
        if stmt.args.get("analyze"):
            return ValidationResult(
                is_valid=False,
                errors=[
                    "EXPLAIN ANALYZE is not allowed because it executes the underlying statement."
                ],
                statement_type="EXPLAIN",
            )
        if not isinstance(stmt.this, exp.Expression):
            return ValidationResult(
                is_valid=False,
                errors=["EXPLAIN must wrap a valid read-only SQL statement."],
                statement_type="EXPLAIN",
            )
        inner = _validate_ast(stmt.this, dialect=dialect, explain_depth=explain_depth + 1)
        if not inner.is_valid:
            return ValidationResult(
                is_valid=False,
                errors=[f"EXPLAIN target rejected: {'; '.join(inner.errors)}"],
                statement_type="EXPLAIN",
            )
        return ValidationResult(
            is_valid=True,
            tables_referenced=inner.tables_referenced,
            columns_referenced=inner.columns_referenced,
            has_limit=False,
            statement_type="EXPLAIN",
        )

    # Handle exp.Command: reject CALL, SET, EXECUTE, PREPARE, etc.;
    # only permit EXPLAIN (recursively validated without ANALYZE) and read-only SHOW commands.
    if isinstance(stmt, exp.Command):
        cmd_name = str(stmt.this or "").strip().upper()
        cmd_tail = (
            stmt.expression.name
            if isinstance(stmt.expression, exp.Literal)
            else str(stmt.expression or "")
        )
        if cmd_name == "EXPLAIN":
            return _validate_explain_command(cmd_tail, dialect=dialect, depth=explain_depth)
        if cmd_name == "SHOW" and ";" not in cmd_tail and _SAFE_SHOW_COMMAND_RE.match(cmd_tail):
            return ValidationResult(is_valid=True, statement_type="SHOW")
        return ValidationResult(
            is_valid=False,
            errors=[
                (
                    f"Command '{cmd_name or 'COMMAND'}' is not allowed. "
                    "Only read-only SELECT, SHOW, DESCRIBE, and EXPLAIN queries are permitted."
                )
            ],
            statement_type=cmd_name or "COMMAND",
        )

    # Handle DESCRIBE (and MySQL EXPLAIN which sqlglot parses as Describe)
    if isinstance(stmt, exp.Describe):
        style = str(stmt.args.get("style") or "").upper()
        if style == "ANALYZE":
            return ValidationResult(
                is_valid=False,
                errors=[
                    "EXPLAIN ANALYZE is not allowed because it executes the underlying statement."
                ],
                statement_type="EXPLAIN",
            )
        if isinstance(stmt.this, exp.Expression) and not isinstance(stmt.this, exp.Table):
            inner = _validate_ast(stmt.this, dialect=dialect, explain_depth=explain_depth + 1)
            if not inner.is_valid:
                return ValidationResult(
                    is_valid=False,
                    errors=[f"EXPLAIN target rejected: {'; '.join(inner.errors)}"],
                    statement_type="EXPLAIN",
                )
            return ValidationResult(
                is_valid=True,
                tables_referenced=inner.tables_referenced,
                columns_referenced=inner.columns_referenced,
                has_limit=False,
                statement_type="EXPLAIN",
            )
        return ValidationResult(
            is_valid=True,
            tables_referenced=extract_tables(stmt),
            statement_type="DESCRIBE",
        )

    # Allow SHOW AST node directly
    if isinstance(stmt, exp.Show):
        return ValidationResult(
            is_valid=True,
            tables_referenced=extract_tables(stmt),
            statement_type="SHOW",
        )

    # Strict allowlist for query statements: SELECT and SetOperation (UNION, INTERSECT, EXCEPT)
    if not isinstance(stmt, (exp.Select, exp.SetOperation)):
        return ValidationResult(
            is_valid=False,
            errors=[
                (
                    f"{stmt_type} statements are not allowed. "
                    "Only read-only SELECT queries are permitted."
                )
            ],
            statement_type=stmt_type,
        )

    # Reject SELECT ... INTO
    if stmt.find(exp.Into) is not None:
        return ValidationResult(
            is_valid=False,
            errors=["SELECT ... INTO statements are not allowed."],
            statement_type=stmt_type,
        )

    # Reject row-locking reads (SELECT ... FOR UPDATE)
    for lock in stmt.find_all(exp.Lock):
        if lock.args.get("update"):
            return ValidationResult(
                is_valid=False,
                errors=["SELECT ... FOR UPDATE locking reads are not allowed."],
                statement_type=stmt_type,
            )

    # Reject any nested DDL/DML/Command nodes (e.g., Postgres data-modifying CTEs)
    nested_bad = stmt.find(_DISALLOWED_NODES)
    if nested_bad is not None:
        bad_type = type(nested_bad).__name__.upper()
        return ValidationResult(
            is_valid=False,
            errors=[
                (
                    f"Nested {bad_type} statement is not allowed. "
                    "Only read-only SELECT queries are permitted."
                )
            ],
            statement_type=stmt_type,
        )

    has_limit, limit_value = _extract_outer_limit(stmt)
    tables = extract_tables(stmt)
    columns: list[str] = []
    seen_cols: set[str] = set()
    for col in stmt.find_all(exp.Column):
        if col.name and col.name.lower() not in seen_cols:
            seen_cols.add(col.name.lower())
            columns.append(col.name)

    return ValidationResult(
        is_valid=True,
        tables_referenced=tables,
        columns_referenced=columns,
        has_limit=has_limit,
        limit_value=limit_value,
        statement_type=stmt_type,
    )


_TRAILING_LIMIT_RE = re.compile(r"\bLIMIT\s+(?:\d+|ALL)\s*;?\s*$", re.IGNORECASE)
_NO_TRAILING_LIMIT_DIALECTS: frozenset[str] = frozenset({"tsql", "oracle"})


def _strip_outer_limit(stmt: exp.Expression) -> exp.Expression:
    """Return a shallow-copied AST with any outer LIMIT removed for equivalence checks."""
    cloned = stmt.copy()
    cloned.set("limit", None)
    return cloned


def _try_preserve_sql_with_limit(
    sql: str,
    orig_stmt: exp.Expression,
    target_limit: int,
    *,
    has_outer_limit: bool,
    dialect: str | None,
) -> str | None:
    """Apply ``LIMIT target_limit`` without re-emitting SQL when AST equivalence proves safety.

    Preserving verbatim SQL keeps dialect-specific unaliased column names intact (for example,
    SQLite's exact whitespace in ``substring('abc',2)`` and DuckDB's ``INTERVAL 1 DAY``).
    """
    if dialect in _NO_TRAILING_LIMIT_DIALECTS:
        return None
    if (
        orig_stmt.args.get("offset") is not None
        or orig_stmt.args.get("locks")
        or orig_stmt.args.get("format") is not None
        or orig_stmt.args.get("settings") is not None
        or orig_stmt.args.get("options") is not None
        or orig_stmt.args.get("into") is not None
    ):
        return None

    if not has_outer_limit:
        body = sql.rstrip()
        if body.endswith(";"):
            body = body[:-1].rstrip()
        if not body:
            return None
        sep = "\n" if "--" in body.rsplit("\n", 1)[-1] else " "
        candidate = f"{body}{sep}LIMIT {target_limit}"
    else:
        match = _TRAILING_LIMIT_RE.search(sql)
        if match is None:
            return None
        candidate = f"{sql[: match.start()]}LIMIT {target_limit}"

    try:
        reparsed_list = [s for s in sqlglot.parse(candidate, dialect=dialect) if s is not None]
    except sqlglot.errors.ParseError:
        return None
    if len(reparsed_list) != 1:
        return None
    reparsed = reparsed_list[0]
    if type(reparsed) is not type(orig_stmt):
        return None
    if _extract_outer_limit(reparsed) != (True, target_limit):
        return None
    if _strip_outer_limit(reparsed) != _strip_outer_limit(orig_stmt):
        return None
    return candidate


def inject_limit(
    sql: str,
    limit: int,
    *,
    max_limit: int | None = None,
    dialect: str | None = None,
) -> str:
    """Enforce an outer LIMIT on SELECT and set-operation queries.

    - Inspects LIMIT/FETCH/TOP on the outermost query expression only (ignoring
      limits inside CTEs or subqueries).
    - Injects ``effective_limit`` when no outer limit is present.
    - When ``max_limit`` is provided, clamps explicit outer limits greater than
      ``max_limit`` (and replaces non-numeric limits like ``LIMIT ALL``) down to
      ``max_limit``.
    - Non-query read-only statements (SHOW, DESCRIBE, EXPLAIN) are returned unchanged.
    - Fails closed by raising ``ValueError`` on empty, unparseable, or multi-statement SQL.
    """
    if limit <= 0:
        raise ValueError(f"limit must be positive, got {limit}")
    if max_limit is not None and max_limit <= 0:
        raise ValueError(f"max_limit must be positive, got {max_limit}")

    norm_dialect = _normalize_dialect(dialect)
    effective_limit = min(limit, max_limit) if max_limit is not None else limit

    try:
        parsed = sqlglot.parse(sql, dialect=norm_dialect)
    except sqlglot.errors.ParseError as e:
        raise ValueError(f"Cannot enforce LIMIT on unparseable SQL: {e}") from e

    statements = [s for s in parsed if s is not None]
    if not statements:
        raise ValueError("Cannot enforce LIMIT on empty SQL")
    if len(statements) > 1:
        raise ValueError("Cannot enforce LIMIT on multiple SQL statements")

    stmt = statements[0]

    # Only SELECT and set operations (UNION / INTERSECT / EXCEPT) accept outer LIMIT.
    if not isinstance(stmt, (exp.Select, exp.SetOperation)):
        return sql

    has_outer_limit, outer_val = _extract_outer_limit(stmt)

    if not has_outer_limit:
        preserved = _try_preserve_sql_with_limit(
            sql,
            stmt,
            effective_limit,
            has_outer_limit=False,
            dialect=norm_dialect,
        )
        if preserved is not None:
            return preserved
        stmt = stmt.limit(effective_limit)
        return _emit_sql(stmt, norm_dialect)

    if max_limit is not None and (outer_val is None or outer_val > max_limit):
        preserved = _try_preserve_sql_with_limit(
            sql,
            stmt,
            max_limit,
            has_outer_limit=True,
            dialect=norm_dialect,
        )
        if preserved is not None:
            return preserved
        stmt = stmt.limit(max_limit)
        return _emit_sql(stmt, norm_dialect)

    return sql


def _emit_sql(stmt: exp.Expression, dialect: str | None) -> str:
    """Render ``stmt`` in ``dialect`` while preserving dialect-specific output semantics."""
    needs_sqlite_cte_alias = dialect == "sqlite" and any(
        isinstance(cte.args.get("alias"), exp.TableAlias) and cte.args["alias"].columns
        for cte in stmt.find_all(exp.CTE)
    )
    needs_substr_preserve = any(
        "start" in (node.meta or {}) for node in stmt.find_all(exp.Substring)
    )
    if needs_sqlite_cte_alias or needs_substr_preserve:
        from sqlglot.dialects.dialect import Dialect

        gen = Dialect.get_or_raise(dialect).generator()
        if needs_sqlite_cte_alias:
            gen.SUPPORTS_TABLE_ALIAS_COLUMNS = True
        if needs_substr_preserve:
            # Preserve `SUBSTR(...)` vs `SUBSTRING(...)` spelling across dialects so LIMIT
            # rewriting never breaks outer references to unaliased `substr(...)` columns.
            orig_substring = gen.TRANSFORMS.get(exp.Substring)
            orig_handler = getattr(gen, "substring_sql", None)

            def _render_substring(self, e: exp.Substring) -> str:
                if "start" in (e.meta or {}):
                    return self.func(
                        "SUBSTR", e.this, e.args.get("start"), e.args.get("length")
                    )
                if orig_substring is not None:
                    return orig_substring(self, e)
                if orig_handler is not None:
                    return orig_handler(e)
                return self.function_fallback_sql(e)

            gen.TRANSFORMS = {
                **gen.TRANSFORMS,
                exp.Substring: _render_substring,
            }
        return gen.sql(stmt)
    return stmt.sql(dialect=dialect)


def _format_parse_error(error: str) -> str:
    """Format sqlglot parse errors for human readability."""
    if "Unexpected token" in error:
        return f"SQL syntax error: {error}"
    return f"Parse error: {error}"
