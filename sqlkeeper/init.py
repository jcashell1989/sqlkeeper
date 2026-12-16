"""Project scaffolding for ``sqlkeeper init``."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path
from urllib.parse import parse_qsl, urlsplit

import yaml

from sqlkeeper.config import (
    CONFIG_FILENAME,
    DEFAULT_KNOWLEDGE_DIRNAME,
    infer_dialect_from_dsn,
    load_config,
)
from sqlkeeper.knowledge.seeder import (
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
    }
)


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


def sanitize_dsn_for_config(dsn: str) -> tuple[str, bool]:
    """Strip inline credentials from a DSN before writing to ``sqlkeeper.yaml``.

    Replaces literal passwords and sensitive query parameters with ``${...}``
    environment variable placeholders. Returns ``(sanitized_dsn, redacted)``.
    """
    cleaned = dsn.strip()
    if not cleaned or "://" not in cleaned:
        return cleaned, False

    parsed = urlsplit(cleaned)
    redacted = False

    netloc = parsed.netloc
    if "@" in netloc:
        userinfo, hostinfo = netloc.rsplit("@", 1)
        if ":" in userinfo:
            user, raw_password = userinfo.split(":", 1)
            if raw_password and not _ENV_PLACEHOLDER_RE.match(raw_password):
                userinfo = f"{user}:${{SQLKEEPER_DB_PASSWORD}}"
                redacted = True
            netloc = f"{userinfo}@{hostinfo}"

    query = parsed.query
    if query:
        new_pairs: list[str] = []
        for raw_key, raw_val in parse_qsl(query, keep_blank_values=True):
            key_lower = raw_key.lower()
            is_sensitive = key_lower in _SENSITIVE_QUERY_KEYS or any(
                marker in key_lower for marker in ("password", "secret", "token")
            )
            if is_sensitive and raw_val and not _ENV_PLACEHOLDER_RE.match(raw_val):
                env_suffix = re.sub(r"[^A-Za-z0-9]+", "_", raw_key).strip("_").upper() or "SECRET"
                new_pairs.append(f"{raw_key}=${{SQLKEEPER_DB_{env_suffix}}}")
                redacted = True
            else:
                new_pairs.append(f"{raw_key}={raw_val}" if raw_val != "" else raw_key)
        query = "&".join(new_pairs)

    rebuilt = f"{parsed.scheme}://{netloc}{parsed.path}"
    if query:
        rebuilt = f"{rebuilt}?{query}"
    if parsed.fragment:
        rebuilt = f"{rebuilt}#{parsed.fragment}"
    return rebuilt, redacted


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


def init_project(
    path: str | Path | None = None,
    *,
    config_path: str | Path | None = None,
    dialect: str = "",
    dsn: str = "",
    schema_dir: str | Path | None = None,
    dbt_dir: str | Path | None = None,
    sqlmesh_dir: str | Path | None = None,
    seed: bool = True,
) -> InitResult:
    """Scaffold ``sqlkeeper.yaml`` and ``.sqlkeeper/`` idempotently in a project root.

    Preserves any existing ``sqlkeeper.yaml`` and existing knowledge entries on
    repeat runs, strips inline credentials from DSNs before writing config, and
    reuses the existing DDL/dbt/SQLMesh seeders when local sources are present.
    """
    if path is None and config_path is not None:
        target_config = Path(config_path).expanduser().resolve()
        project_root = target_config.parent
    else:
        project_root = resolve_init_root(path)
        target_config = project_root / CONFIG_FILENAME

    if project_root.exists() and not project_root.is_dir():
        raise ValueError(f"Target path is not a directory: {project_root}")
    project_root.mkdir(parents=True, exist_ok=True)

    sanitized_dsn, credentials_redacted = sanitize_dsn_for_config(dsn) if dsn else ("", False)
    resolved_dialect = dialect.strip().lower() if dialect else ""
    if not resolved_dialect and sanitized_dsn:
        resolved_dialect = infer_dialect_from_dsn(sanitized_dsn)

    config_created = False
    if not target_config.exists():
        target_config.parent.mkdir(parents=True, exist_ok=True)
        target_config.write_text(
            render_config_yaml(dialect=resolved_dialect, dsn=sanitized_dsn)
        )
        config_created = True

    # Load effective config (respects preserved sqlkeeper.yaml when already present)
    effective_cfg = load_config(str(target_config))
    raw_cfg: dict = {}
    try:
        loaded = yaml.safe_load(target_config.read_text())
        if isinstance(loaded, dict):
            raw_cfg = loaded
    except yaml.YAMLError:
        raw_cfg = {}

    configured_kdir = raw_cfg.get("knowledge_dir")
    if isinstance(configured_kdir, str) and configured_kdir.strip():
        kdir_path = Path(configured_kdir.strip()).expanduser()
        if not kdir_path.is_absolute():
            kdir_path = (project_root / kdir_path).resolve()
        else:
            kdir_path = kdir_path.resolve()
    else:
        kdir_path = (project_root / DEFAULT_KNOWLEDGE_DIRNAME).resolve()

    knowledge_dir_created = not kdir_path.exists()
    KnowledgeStore(str(kdir_path))

    effective_dialect = resolved_dialect or effective_cfg.dialect or ""
    sources = detect_local_sources(
        project_root,
        schema_dir=schema_dir,
        dbt_dir=dbt_dir,
        sqlmesh_dir=sqlmesh_dir,
    )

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

    if seed and sources.any_found:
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
