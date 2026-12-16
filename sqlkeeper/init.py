"""Project scaffolding for ``sqlkeeper init``."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from pathlib import Path

import sqlglot
import yaml
from sqlalchemy.engine.url import make_url

from sqlkeeper.config import (
    CONFIG_FILENAME,
    DEFAULT_KNOWLEDGE_DIRNAME,
    infer_dialect_from_dsn,
    load_config,
)
from sqlkeeper.knowledge.seeder import (
    _assert_no_symlink_components,
    seed_from_dbt,
    seed_from_schema,
    seed_from_sqlmesh,
)
from sqlkeeper.knowledge.store import KnowledgeStore

_ENV_PLACEHOLDER_RE = re.compile(r"^\$\{[A-Za-z_][A-Za-z0-9_]*\}$")
_SENSITIVE_QUERY_KEYS = frozenset(
    {
        "password",
        "passwd",
        "pwd",
        "secret",
        "token",
        "access_token",
        "auth_token",
        "api_key",
        "apikey",
        "private_key",
        "client_secret",
        "credentials",
        "odbc_connect",
        "connection_string",
        "conn_str",
    }
)
_SENSITIVE_KEY_MARKERS = (
    "password",
    "passwd",
    "secret",
    "token",
    "apikey",
    "api_key",
    "private_key",
    "credential",
)
_EMBEDDED_CRED_RE = re.compile(
    r"(?i)(?:^|[;&\s])(?:pwd|password|passwd|secret|token|apikey|api_key)\s*="
)
_BAD_HOST_CHARS = frozenset("@#?/ \t\r\n")


@dataclass
class DetectedSources:
    """Local schema sources discovered inside a project directory."""

    schema_dir: Path | None = None
    dbt_dir: Path | None = None
    sqlmesh_dir: Path | None = None

    @property
    def any_found(self) -> bool:
        return bool(self.schema_dir or self.dbt_dir or self.sqlmesh_dir)


@dataclass
class InitResult:
    """Summary of what ``sqlkeeper init`` created, preserved, and seeded."""

    project_root: Path
    config_path: Path
    knowledge_dir: Path
    config_created: bool
    knowledge_dir_created: bool
    dialect: str = ""
    sanitized_dsn: str = ""
    credentials_redacted: bool = False
    detected_sources: DetectedSources = field(default_factory=DetectedSources)
    seeded_schema_domains: int = 0
    seeded_dbt_models: int = 0
    seeded_sqlmesh_models: int = 0
    seeding_ran: bool = False
    seeding_skipped_existing: bool = False


def resolve_init_root(path: str | Path | None = None, *, cwd: Path | None = None) -> Path:
    """Resolve the target project root for ``sqlkeeper init``.

    - When ``path`` is provided, use that directory directly.
    - Otherwise walk up from ``cwd`` looking for ``.git``, ``sqlkeeper.yaml``,
      or ``.sqlkeeper/``; if none is found, initialize in ``cwd`` itself
      (never falling back to the installed package directory).
    """
    if path is not None:
        return Path(path).expanduser().resolve()

    start = (cwd or Path.cwd()).resolve()
    for parent in (start, *start.parents):
        if (
            (parent / ".git").exists()
            or (parent / CONFIG_FILENAME).exists()
            or (parent / DEFAULT_KNOWLEDGE_DIRNAME).exists()
        ):
            return parent
    return start


def validate_dialect(dialect: str) -> str:
    """Validate and normalize a sqlglot dialect name."""
    cleaned = dialect.strip().lower()
    if not cleaned:
        return ""
    try:
        sqlglot.Dialect.get_or_raise(cleaned)
    except ValueError as exc:
        raise ValueError(
            f"Unknown SQL dialect '{dialect}'. "
            "Examples: postgres, sqlite, duckdb, trino, snowflake, bigquery, mysql, tsql."
        ) from exc
    return cleaned


def _is_sensitive_query_entry(key: str, value: str) -> bool:
    key_lower = key.lower()
    if key_lower in _SENSITIVE_QUERY_KEYS:
        return True
    if any(marker in key_lower for marker in _SENSITIVE_KEY_MARKERS):
        return True
    return bool(_EMBEDDED_CRED_RE.search(value))


def sanitize_dsn_for_config(dsn: str) -> tuple[str, bool]:
    """Strip inline credentials from a DSN before writing to ``sqlkeeper.yaml``.

    Uses SQLAlchemy's URL parser so passwords containing ``#``, ``?``, or ``/``
    and encoded ``odbc_connect`` query parameters are detected accurately.
    Rejects non-URL or ambiguously formatted DSNs (such as unescaped ``@`` in
    credentials) before writing anything and never echoes raw DSN text in errors.
    Returns ``(sanitized_dsn, redacted)``.
    """
    cleaned = dsn.strip()
    if not cleaned:
        return "", False

    if "://" not in cleaned:
        raise ValueError(
            "Cannot safely sanitize DSN: expected a valid SQLAlchemy URL "
            "(e.g. postgresql+psycopg://user:${PG_PASSWORD}@host:5432/db or sqlite:///app.db). "
            "Pass credentials via environment variables instead."
        )

    _, rest = cleaned.split("://", 1)
    if rest.count("@") > 1:
        raise ValueError(
            "Cannot safely sanitize DSN: multiple '@' characters found in URL (ambiguous delimiter). "
            "URL-encode special characters in credentials or use a ${ENV_VAR} placeholder."
        )

    try:
        url = make_url(cleaned)
    except Exception:
        raise ValueError(
            "Cannot safely sanitize DSN: expected a valid SQLAlchemy URL "
            "(e.g. postgresql+psycopg://user:${PG_PASSWORD}@host:5432/db or sqlite:///app.db). "
            "Pass credentials via environment variables instead."
        ) from None

    if (
        (url.host and any(ch in _BAD_HOST_CHARS for ch in url.host))
        or (url.database and "@" in url.database)
        or any("@" in str(k) for k in url.query)
    ):
        raise ValueError(
            "Cannot safely sanitize DSN: ambiguous delimiter characters found in authority/query. "
            "URL-encode special characters in credentials or use a ${ENV_VAR} placeholder."
        )

    sentinels: dict[str, str] = {}
    counter = 0

    def _make_sentinel(placeholder: str) -> str:
        nonlocal counter
        while True:
            token = f"SQLKEEPERENVPH{counter}Z"
            counter += 1
            if token not in cleaned and token not in sentinels:
                sentinels[token] = placeholder
                return token

    redacted = False

    new_username = url.username
    if isinstance(new_username, str) and _ENV_PLACEHOLDER_RE.match(new_username):
        new_username = _make_sentinel(new_username)

    new_password = url.password
    if new_password is not None:
        if _ENV_PLACEHOLDER_RE.match(new_password):
            new_password = _make_sentinel(new_password)
        else:
            new_password = _make_sentinel("${SQLKEEPER_DB_PASSWORD}")
            redacted = True

    new_query: dict[str, str | tuple[str, ...]] = {}
    for raw_key, raw_val in url.query.items():
        env_suffix = re.sub(r"[^A-Za-z0-9]+", "_", raw_key).strip("_").upper() or "SECRET"
        placeholder = f"${{SQLKEEPER_DB_{env_suffix}}}"

        def _sanitize_val(val: str, *, _key: str = raw_key, _ph: str = placeholder) -> str:
            nonlocal redacted
            if _ENV_PLACEHOLDER_RE.match(val):
                return _make_sentinel(val)
            if val and _is_sensitive_query_entry(_key, val):
                redacted = True
                return _make_sentinel(_ph)
            return val

        if isinstance(raw_val, tuple):
            new_query[raw_key] = tuple(_sanitize_val(v) for v in raw_val)
        else:
            new_query[raw_key] = _sanitize_val(raw_val)

    updated = url.set(username=new_username, password=new_password, query=new_query)
    rendered = updated.render_as_string(hide_password=False)
    for token, placeholder in sentinels.items():
        rendered = rendered.replace(token, placeholder)

    # Verify the rendered DSN still parses cleanly as a SQLAlchemy URL
    try:
        make_url(rendered)
    except Exception:
        raise ValueError(
            "Sanitized DSN could not be reconstructed as a valid URL; "
            "configure the connection with environment variables instead."
        ) from None

    return rendered, redacted


def _has_files(directory: Path, pattern: str) -> bool:
    return directory.is_dir() and any(directory.rglob(pattern))


def detect_local_sources(
    project_root: Path,
    *,
    schema_dir: str | Path | None = None,
    dbt_dir: str | Path | None = None,
    sqlmesh_dir: str | Path | None = None,
) -> DetectedSources:
    """Detect DDL, dbt, and SQLMesh schema sources under ``project_root``."""
    detected = DetectedSources()

    if schema_dir is not None:
        candidate = Path(schema_dir).expanduser().resolve()
        if not candidate.is_dir():
            raise ValueError(f"Schema directory does not exist: {candidate}")
        detected.schema_dir = candidate
    else:
        for name in ("schema", "schemas"):
            candidate = project_root / name
            if _has_files(candidate, "*.sql"):
                detected.schema_dir = candidate
                break

    if dbt_dir is not None:
        candidate = Path(dbt_dir).expanduser().resolve()
        if not candidate.is_dir():
            raise ValueError(f"dbt directory does not exist: {candidate}")
        detected.dbt_dir = candidate
    else:
        for candidate in (project_root / "dbt", project_root):
            if (candidate / "target" / "manifest.json").exists() or (
                candidate / "dbt_project.yml"
            ).exists():
                detected.dbt_dir = candidate
                break

    if sqlmesh_dir is not None:
        candidate = Path(sqlmesh_dir).expanduser().resolve()
        if not candidate.is_dir():
            raise ValueError(f"SQLMesh directory does not exist: {candidate}")
        detected.sqlmesh_dir = candidate
    else:
        default_sqlmesh = project_root / "sqlmesh" / "models"
        if _has_files(default_sqlmesh, "*.sql"):
            detected.sqlmesh_dir = default_sqlmesh
        elif (
            ((project_root / "config.yaml").exists() or (project_root / "config.py").exists())
            and _has_files(project_root / "models", "*.sql")
            and not (project_root / "dbt_project.yml").exists()
        ):
            detected.sqlmesh_dir = project_root / "models"

    return detected


def render_config_yaml(
    *,
    dialect: str = "",
    dsn: str = "",
) -> str:
    """Render a clean, credential-free ``sqlkeeper.yaml`` template."""
    lines = [
        "# sqlkeeper configuration",
        "# Docs: https://tangled.org/julian.levhicks.com/sqlkeeper/blob/main/docs/quickstart.md",
        "# Keep secrets out of this file; use ${ENV_VAR} placeholders instead.",
        "",
    ]

    if dialect:
        lines.append(yaml.safe_dump({"dialect": dialect}, sort_keys=False).strip())
    else:
        lines.append("# dialect: postgres  # sqlite, duckdb, postgres, trino, snowflake, bigquery")

    if dsn:
        lines.append(yaml.safe_dump({"dsn": dsn}, sort_keys=False).strip())
    else:
        lines.extend(
            [
                "# Optional direct database connection (use ${ENV_VAR} for credentials):",
                "# dsn: sqlite:///analytics.db",
                "# dsn: postgresql+psycopg://analyst:${PG_PASSWORD}@localhost:5432/analytics",
            ]
        )

    lines.extend(
        [
            "",
            "default_limit: 100",
            "max_limit: 10000",
            "filter_enforcement: warn  # warn | block",
            "require_approval: false",
            "",
            "# Optional upstream MCP query proxy:",
            "# backend:",
            "#   type: mcp_proxy",
            "#   preset: postgres-mcp",
            "#   command: uvx",
            "#   args: [\"postgres-mcp\", \"--access-mode=restricted\"]",
            "#   env:",
            "#     DATABASE_URI: \"${DATABASE_URI}\"",
            "",
        ]
    )
    return "\n".join(lines)


def _write_new_file_exclusively(path: Path, content: str) -> None:
    """Create ``path`` exclusively without following symlinks."""
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(str(path), flags, 0o644)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(content)
    except Exception:
        try:
            path.unlink()
        except OSError:
            pass
        raise


def _assert_no_symlink_under(base: Path, target: Path, *, label: str) -> None:
    """Reject symlinks on ``target`` or any non-system component (relative or absolute)."""
    _assert_no_symlink_components(target, label=label)
    try:
        rel_parts = target.relative_to(base).parts
    except ValueError:
        return
    cur = base
    for part in rel_parts:
        cur = cur / part
        if cur.is_symlink():
            raise ValueError(f"Refusing to initialize through symlinked {label}: {cur}")


def _resolve_raw_knowledge_dir(project_root: Path, raw_yaml_cfg: dict) -> Path:
    """Compute the un-resolved knowledge_dir path honoring SQLKEEPER_KNOWLEDGE_DIR > YAML > repo_root > default."""
    env_kdir = os.environ.get("SQLKEEPER_KNOWLEDGE_DIR")
    if env_kdir is not None and env_kdir.strip():
        return Path(env_kdir.strip()).expanduser()
    yaml_kdir = raw_yaml_cfg.get("knowledge_dir")
    if yaml_kdir is not None:
        if not isinstance(yaml_kdir, str):
            raise TypeError(
                f"knowledge_dir in sqlkeeper.yaml must be a string (got {type(yaml_kdir).__name__})."
            )
        if yaml_kdir.strip():
            candidate = Path(yaml_kdir.strip()).expanduser()
            return candidate if candidate.is_absolute() else Path(os.path.join(str(project_root), str(candidate)))
    yaml_repo_root = raw_yaml_cfg.get("repo_root")
    if yaml_repo_root is not None:
        if not isinstance(yaml_repo_root, str):
            raise TypeError(
                f"repo_root in sqlkeeper.yaml must be a string (got {type(yaml_repo_root).__name__})."
            )
        if yaml_repo_root.strip():
            base = Path(yaml_repo_root.strip()).expanduser()
            if not base.is_absolute():
                base = Path(os.path.join(str(project_root), str(base)))
            return base / DEFAULT_KNOWLEDGE_DIRNAME
    return project_root / DEFAULT_KNOWLEDGE_DIRNAME


def init_project(
    path: str | Path | None = None,
    *,
    config_path: str | Path | None = None,
    dialect: str = "",
    dsn: str = "",
    schema_dir: str | Path | None = None,
    dbt_dir: str | Path | None = None,
    sqlmesh_dir: str | Path | None = None,
    seed: bool | None = None,
) -> InitResult:
    """Scaffold ``sqlkeeper.yaml`` and ``.sqlkeeper/`` idempotently in a project root.

    Preserves any existing ``sqlkeeper.yaml`` and existing knowledge entries on
    repeat runs, strips inline credentials from DSNs before writing config, and
    reuses the existing DDL/dbt/SQLMesh seeders when local sources are present.
    """
    from sqlkeeper.config import _load_yaml_dict

    if path is not None and config_path is not None:
        raise ValueError(
            "Cannot specify both --config and PATH with `sqlkeeper init`; pass one or the other."
        )

    if config_path is not None:
        target_config = Path(config_path).expanduser()
        if target_config.is_symlink():
            raise ValueError(f"Refusing to follow symlink for config path: {target_config}")
        target_config = target_config.resolve()
        project_root = target_config.parent
    else:
        project_root = resolve_init_root(path)
        target_config = project_root / CONFIG_FILENAME
        if target_config.is_symlink():
            raise ValueError(f"Refusing to follow symlink for config path: {target_config}")

    if project_root.exists() and not project_root.is_dir():
        raise ValueError(f"Target path is not a directory: {project_root}")

    # Validate ALL inputs (CLI flags, env vars, existing YAML, symlink safety, explicit source paths)
    # BEFORE creating or modifying any directories or files on disk.
    sanitized_dsn, credentials_redacted = sanitize_dsn_for_config(dsn) if dsn else ("", False)
    resolved_dialect = validate_dialect(dialect) if dialect else ""
    if not resolved_dialect and sanitized_dsn:
        inferred = infer_dialect_from_dsn(sanitized_dsn)
        resolved_dialect = validate_dialect(inferred) if inferred else ""

    env_dialect = os.environ.get("SQLKEEPER_DIALECT", "").strip()
    if env_dialect:
        validate_dialect(env_dialect)

    raw_yaml_cfg: dict = {}
    if target_config.exists():
        if target_config.is_dir():
            raise ValueError(f"Config path is a directory, not a file: {target_config}")
        raw_yaml_cfg = _load_yaml_dict(target_config)
        existing_cfg = load_config(str(target_config))
        if existing_cfg.dialect:
            validate_dialect(existing_cfg.dialect)

    # Check symlink safety on un-resolved knowledge_dir, domains, and existing catalog files
    # BEFORE creating or writing any configuration or directories.
    raw_kdir = _resolve_raw_knowledge_dir(project_root, raw_yaml_cfg)
    _assert_no_symlink_under(project_root, raw_kdir, label="knowledge_dir")
    raw_domains_dir = raw_kdir / "domains"
    _assert_no_symlink_under(project_root, raw_domains_dir, label="domains directory")
    if raw_domains_dir.is_dir():
        for existing_md in raw_domains_dir.glob("*.md"):
            if existing_md.is_symlink():
                raise ValueError(
                    f"Refusing to initialize with symlinked domain catalog: {existing_md}"
                )

    sources = detect_local_sources(
        project_root,
        schema_dir=schema_dir,
        dbt_dir=dbt_dir,
        sqlmesh_dir=sqlmesh_dir,
    )

    project_root.mkdir(parents=True, exist_ok=True)

    config_created = False
    if not target_config.exists():
        target_config.parent.mkdir(parents=True, exist_ok=True)
        _write_new_file_exclusively(
            target_config,
            render_config_yaml(dialect=resolved_dialect, dsn=sanitized_dsn),
        )
        config_created = True

    # Share config/path resolution and env precedence with all other commands
    effective_cfg = load_config(str(target_config))
    kdir_path = Path(effective_cfg.knowledge_dir).expanduser().resolve()

    knowledge_dir_created = not kdir_path.exists()
    has_existing_knowledge = (kdir_path / "domains").is_dir() and any(
        (kdir_path / "domains").rglob("*.md")
    )
    KnowledgeStore(str(kdir_path))

    effective_dialect = resolved_dialect or effective_cfg.dialect or ""
    if effective_dialect:
        effective_dialect = validate_dialect(effective_dialect)

    result = InitResult(
        project_root=project_root,
        config_path=target_config,
        knowledge_dir=kdir_path,
        config_created=config_created,
        knowledge_dir_created=knowledge_dir_created,
        dialect=effective_dialect,
        sanitized_dsn=sanitized_dsn if config_created else "",
        credentials_redacted=credentials_redacted if config_created else False,
        detected_sources=sources,
    )

    explicit_sources = any(x is not None for x in (schema_dir, dbt_dir, sqlmesh_dir))
    should_seed = False
    if sources.any_found:
        if seed is True:
            should_seed = True
        elif seed is False:
            should_seed = False
        elif not has_existing_knowledge or explicit_sources:
            should_seed = True
        else:
            result.seeding_skipped_existing = True

    if should_seed:
        result.seeding_ran = True
        seed_dialect = effective_dialect or None
        if sources.schema_dir is not None:
            result.seeded_schema_domains = seed_from_schema(
                str(sources.schema_dir),
                str(kdir_path),
                dialect=seed_dialect,
            )
        if sources.dbt_dir is not None:
            result.seeded_dbt_models = seed_from_dbt(
                str(sources.dbt_dir),
                str(kdir_path),
            )
        if sources.sqlmesh_dir is not None:
            result.seeded_sqlmesh_models = seed_from_sqlmesh(
                str(sources.sqlmesh_dir),
                str(kdir_path),
                dialect=seed_dialect,
            )

    return result
