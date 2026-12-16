"""Configuration for sqlkeeper."""

from __future__ import annotations

import json
import math
import os
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml

CONFIG_FILENAME = "sqlkeeper.yaml"
DEFAULT_KNOWLEDGE_DIRNAME = ".sqlkeeper"

_ENV_VAR_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")

_DSN_DIALECT_MAP: dict[str, str] = {
    "sqlite": "sqlite",
    "duckdb": "duckdb",
    "postgres": "postgres",
    "postgresql": "postgres",
    "trino": "trino",
    "presto": "presto",
    "snowflake": "snowflake",
    "bigquery": "bigquery",
    "mysql": "mysql",
    "mariadb": "mysql",
    "mssql": "tsql",
    "sqlserver": "tsql",
    "tsql": "tsql",
    "clickhouse": "clickhouse",
    "redshift": "redshift",
    "databricks": "databricks",
    "oracle": "oracle",
    "hive": "hive",
    "spark": "spark",
    "spark2": "spark",
    "athena": "trino",
}

_PRESET_DIALECT_MAP: dict[str, str] = {
    "mcp-trino": "trino",
    "trino": "trino",
    "postgres-mcp": "postgres",
    "postgres": "postgres",
    "postgresql": "postgres",
    "snowflake-mcp": "snowflake",
    "snowflake": "snowflake",
    "bigquery-mcp": "bigquery",
    "bigquery": "bigquery",
    "duckdb-mcp": "duckdb",
    "duckdb": "duckdb",
    "sqlite-mcp": "sqlite",
    "sqlite": "sqlite",
    "mysql-mcp": "mysql",
    "mysql": "mysql",
}


def infer_dialect_from_dsn(dsn: str) -> str:
    """Infer a sqlglot dialect name from a database DSN/URL."""
    if not dsn or "://" not in dsn:
        return ""
    scheme = dsn.split("://", 1)[0].strip().lower()
    # Strip SQLAlchemy driver suffix (e.g., postgresql+psycopg -> postgresql)
    base_scheme = scheme.split("+", 1)[0]
    return _DSN_DIALECT_MAP.get(base_scheme, "")


def infer_dialect_from_preset(preset: str) -> str:
    """Infer a sqlglot dialect name from an MCP proxy preset name."""
    if not preset:
        return ""
    return _PRESET_DIALECT_MAP.get(preset.strip().lower(), "")


def _parse_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    s = str(value).strip().lower()
    if s in ("1", "true", "yes", "on"):
        return True
    if s in ("0", "false", "no", "off", ""):
        return False
    raise ValueError(f"Invalid boolean value: {value!r}")


def _parse_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, list):
        return [str(v) for v in value]
    s = str(value).strip()
    if not s:
        return []
    if s.startswith("["):
        parsed = json.loads(s)
        if isinstance(parsed, list):
            return [str(v) for v in parsed]
    if "," in s:
        return [part.strip() for part in s.split(",") if part.strip()]
    return shlex.split(s)


def _expand_env_vars(value: str) -> str:
    """Expand ${VAR} references if VAR is present in os.environ."""

    def _replace(match: re.Match[str]) -> str:
        var_name = match.group(1)
        return os.environ.get(var_name, match.group(0))

    return _ENV_VAR_RE.sub(_replace, value)


@dataclass
class BackendConfig:
    """Configuration for either DirectBackend or McpProxyBackend."""

    type: str = ""  # "direct", "mcp_proxy", or "" (auto-detect)
    # DirectBackend settings
    dsn: str = ""
    connect_args: dict[str, Any] = field(default_factory=dict)
    read_only: bool = True
    query_timeout_seconds: float | None = None
    # McpProxyBackend settings (stdio or Streamable HTTP)
    command: str = ""
    args: list[str] = field(default_factory=list)
    env: dict[str, str] = field(default_factory=dict)
    url: str = ""
    headers: dict[str, str] = field(default_factory=dict)
    preset: str = ""
    query_tool: str = ""
    sql_arg: str = ""
    schema_tool: str = ""
    list_tables_tool: str = ""
    passthrough_tools: list[str] = field(default_factory=list)

    def __post_init__(self) -> None:
        if isinstance(self.args, str):
            self.args = _parse_str_list(self.args)
        if isinstance(self.passthrough_tools, str):
            self.passthrough_tools = _parse_str_list(self.passthrough_tools)
        if not isinstance(self.read_only, bool):
            self.read_only = _parse_bool(self.read_only)
        self.env = {str(k): _expand_env_vars(str(v)) for k, v in (self.env or {}).items()}
        self.headers = {
            str(k): _expand_env_vars(str(v)) for k, v in (self.headers or {}).items()
        }
        if self.dsn:
            self.dsn = _expand_env_vars(self.dsn)
        if self.url:
            self.url = _expand_env_vars(self.url)

    @property
    def transport(self) -> str:
        """Return 'http', 'stdio', or '' depending on MCP proxy settings."""
        if self.url:
            return "http"
        if self.command:
            return "stdio"
        return ""

    @property
    def is_mcp_configured(self) -> bool:
        return bool(self.command or self.url)

    @property
    def is_direct_configured(self) -> bool:
        return bool(self.dsn)

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> BackendConfig:
        """Construct BackendConfig from a YAML dict, supporting optional nested 'mcp' block."""
        data = dict(raw)
        nested_mcp = data.pop("mcp", None)
        if isinstance(nested_mcp, dict):
            for k, v in nested_mcp.items():
                data.setdefault(k, v)
        allowed = {
            "type",
            "dsn",
            "connect_args",
            "read_only",
            "query_timeout_seconds",
            "command",
            "args",
            "env",
            "url",
            "headers",
            "preset",
            "query_tool",
            "sql_arg",
            "schema_tool",
            "list_tables_tool",
            "passthrough_tools",
        }
        filtered = {k: v for k, v in data.items() if k in allowed and v is not None}
        return cls(**filtered)


_VALID_FILTER_ENFORCEMENT = frozenset({"warn", "block"})
_VALID_KNOWLEDGE_BACKENDS = frozenset({"local", "atproto"})
_VALID_KNOWLEDGE_VISIBILITIES = frozenset({"public", "private"})
_EXACT_ENV_VAR_RE = re.compile(r"^\$\{([A-Za-z_][A-Za-z0-9_]*)\}$")
_FORBIDDEN_ATPROTO_YAML_TOKENS = frozenset(
    {"access_token", "access_jwt", "accessJwt", "refresh_token", "refresh_jwt", "refreshJwt"}
)


@dataclass
class AtprotoKnowledgeConfig:
    """Opt-in ATProto knowledge store/sync configuration (disabled by default)."""

    enabled: bool = False
    pds_url: str = ""
    did: str = ""
    handle: str = ""
    app_password: str = field(default="", repr=False)
    collection: str = "dev.sqlkeeper.knowledge.entry"
    allowed_dids: list[str] = field(default_factory=list)
    authorities: list[str] = field(default_factory=list)
    space: str = ""
    visibility: str = "public"
    allow_public_push: bool = False
    include_deprecated: bool = False
    timeout_seconds: float = 30.0

    def __post_init__(self) -> None:
        from sqlkeeper.knowledge.atproto import (
            validate_collection,
            validate_did,
            validate_pds_url,
        )

        if not isinstance(self.enabled, bool):
            self.enabled = _parse_bool(self.enabled)
        if not isinstance(self.allow_public_push, bool):
            self.allow_public_push = _parse_bool(self.allow_public_push)
        if not isinstance(self.include_deprecated, bool):
            self.include_deprecated = _parse_bool(self.include_deprecated)

        if isinstance(self.allowed_dids, str):
            self.allowed_dids = _parse_str_list(self.allowed_dids)
        else:
            self.allowed_dids = [str(d).strip() for d in (self.allowed_dids or []) if str(d).strip()]

        if isinstance(self.authorities, str):
            self.authorities = _parse_str_list(self.authorities)
        else:
            self.authorities = [str(d).strip() for d in (self.authorities or []) if str(d).strip()]

        if self.pds_url:
            self.pds_url = validate_pds_url(_expand_env_vars(str(self.pds_url)))
        if self.did:
            self.did = validate_did(_expand_env_vars(str(self.did)))
        if self.handle:
            self.handle = _expand_env_vars(str(self.handle)).strip()
        if self.space:
            self.space = _expand_env_vars(str(self.space)).strip()
        if self.collection:
            self.collection = validate_collection(str(self.collection))
        else:
            self.collection = "dev.sqlkeeper.knowledge.entry"

        self.allowed_dids = [validate_did(_expand_env_vars(d)) for d in self.allowed_dids]
        self.authorities = [validate_did(_expand_env_vars(d)) for d in self.authorities]

        vis = str(self.visibility or "public").strip().lower()
        if vis not in _VALID_KNOWLEDGE_VISIBILITIES:
            allowed = ", ".join(sorted(_VALID_KNOWLEDGE_VISIBILITIES))
            raise ValueError(
                f"Invalid atproto.visibility: {self.visibility!r} (must be one of: {allowed})"
            )
        self.visibility = vis

        timeout = float(self.timeout_seconds)
        if not math.isfinite(timeout) or timeout <= 0:
            raise ValueError(
                f"atproto.timeout_seconds must be a finite positive number, got {self.timeout_seconds!r}"
            )
        self.timeout_seconds = timeout

    @property
    def is_configured(self) -> bool:
        return bool(self.enabled and self.pds_url)

    @classmethod
    def from_dict(cls, raw: dict[str, Any], *, from_yaml: bool = False) -> AtprotoKnowledgeConfig:
        """Construct AtprotoKnowledgeConfig from a dict, rejecting literal YAML secrets."""
        data = dict(raw)
        nested = data.pop("atproto", None)
        if isinstance(nested, dict):
            for k, v in nested.items():
                data.setdefault(k, v)

        if from_yaml:
            for forbidden in _FORBIDDEN_ATPROTO_YAML_TOKENS:
                if forbidden in data and data[forbidden] not in (None, ""):
                    raise ValueError(
                        f"Do not store ATProto session token '{forbidden}' in sqlkeeper.yaml."
                    )
            if "app_password" in data and data["app_password"] not in (None, ""):
                raw_pw = str(data["app_password"]).strip()
                match = _EXACT_ENV_VAR_RE.match(raw_pw)
                if not match:
                    raise ValueError(
                        "Do not store ATProto app_password in sqlkeeper.yaml; "
                        "set SQLKEEPER_ATPROTO_APP_PASSWORD in your environment "
                        "or use a ${VAR} placeholder."
                    )
                data["app_password"] = os.environ.get(match.group(1), "")

        allowed = {
            "enabled",
            "pds_url",
            "did",
            "handle",
            "app_password",
            "collection",
            "allowed_dids",
            "authorities",
            "space",
            "visibility",
            "allow_public_push",
            "include_deprecated",
            "timeout_seconds",
        }
        filtered = {k: v for k, v in data.items() if k in allowed and v is not None}
        return cls(**filtered)


KnowledgeSyncConfig = AtprotoKnowledgeConfig


def _normalize_filter_enforcement(value: str, *, allow_empty: bool = False, field_name: str) -> str:
    cleaned = str(value).strip().lower()
    if not cleaned and allow_empty:
        return ""
    if cleaned not in _VALID_FILTER_ENFORCEMENT:
        allowed = ", ".join(sorted(_VALID_FILTER_ENFORCEMENT))
        raise ValueError(f"Invalid {field_name}: {value!r} (must be one of: {allowed})")
    return cleaned


@dataclass
class Config:
    dialect: str = ""
    dsn: str = ""
    catalog: str = ""
    knowledge_dir: str = ""
    default_limit: int = 100
    max_limit: int = 10000
    query_timeout_seconds: float | None = 30.0
    require_approval: bool = False
    filter_enforcement: str = "warn"  # "warn" (default) or "block"
    partition_filter_enforcement: str = ""  # optional override: "warn" or "block"
    required_filter_enforcement: str = ""  # optional override: "warn" or "block"
    repo_root: str = ""
    backend: BackendConfig = field(default_factory=BackendConfig)
    knowledge_backend: str = "local"
    atproto: AtprotoKnowledgeConfig = field(default_factory=AtprotoKnowledgeConfig)
    # Legacy Trino connection fields (kept for backward-compatible TRINO_* fallback)
    trino_host: str = ""
    trino_port: int = 0
    trino_user: str = ""
    trino_username: str = ""
    trino_password: str = ""
    trino_http_scheme: str = ""

    @property
    def has_ldap_auth(self) -> bool:
        return bool(self.trino_username and self.trino_password)

    @property
    def effective_dsn(self) -> str:
        """Return the configured DSN, or construct a trino:// DSN from legacy TRINO_* vars."""
        if self.backend.dsn:
            return self.backend.dsn
        if self.dsn:
            return self.dsn
        if self.trino_host:
            return self._build_legacy_trino_dsn()
        return ""

    @property
    def effective_backend_type(self) -> str:
        """Return 'mcp_proxy', 'direct', or '' if no backend is configured."""
        if self.backend.type:
            return self.backend.type
        if self.backend.is_mcp_configured:
            return "mcp_proxy"
        if self.effective_dsn:
            return "direct"
        return ""

    @property
    def is_backend_configured(self) -> bool:
        return bool(self.effective_backend_type)

    @property
    def effective_knowledge_backend(self) -> str:
        """Return 'atproto' when ATProto sync backend is opted in and enabled, else 'local'."""
        if self.atproto.enabled:
            return "atproto"
        return "local"

    @property
    def effective_partition_filter_enforcement(self) -> str:
        """Effective policy ('warn' or 'block') for missing partition_by filters."""
        return self.partition_filter_enforcement or self.filter_enforcement

    @property
    def effective_required_filter_enforcement(self) -> str:
        """Effective policy ('warn' or 'block') for missing required_filters."""
        return self.required_filter_enforcement or self.filter_enforcement

    def _build_legacy_trino_dsn(self) -> str:
        """Build a SQLAlchemy-compatible trino:// DSN from legacy TRINO_* fields."""
        if self.has_ldap_auth:
            http_scheme = self.trino_http_scheme or "https"
            if http_scheme != "https":
                raise ValueError(
                    f"TRINO_HTTP_SCHEME must be 'https' when using username/password auth; "
                    f"got '{http_scheme}'. Sending credentials over plain HTTP is not allowed."
                )
            port = self.trino_port or 443
            user_part = f"{quote(self.trino_username, safe='')}:{quote(self.trino_password, safe='')}"
        else:
            http_scheme = self.trino_http_scheme or "http"
            port = self.trino_port or 8080
            user = self.trino_user or "sqlkeeper"
            user_part = quote(user, safe="")

        catalog_path = f"/{quote(self.catalog, safe='')}" if self.catalog else ""
        return f"trino://{user_part}@{self.trino_host}:{port}{catalog_path}?http_scheme={http_scheme}"

    def __post_init__(self) -> None:
        if isinstance(self.backend, dict):
            self.backend = BackendConfig.from_dict(self.backend)
        if isinstance(self.atproto, dict):
            self.atproto = AtprotoKnowledgeConfig.from_dict(self.atproto)

        kb_type = str(self.knowledge_backend or "local").strip().lower()
        if kb_type not in _VALID_KNOWLEDGE_BACKENDS:
            allowed = ", ".join(sorted(_VALID_KNOWLEDGE_BACKENDS))
            raise ValueError(
                f"Invalid knowledge_backend: {self.knowledge_backend!r} (must be one of: {allowed})"
            )
        self.knowledge_backend = kb_type

        # Normalize query_timeout_seconds (backend override takes precedence when set)
        timeout = (
            self.backend.query_timeout_seconds
            if self.backend.query_timeout_seconds is not None
            else self.query_timeout_seconds
        )
        if timeout is not None:
            timeout = float(timeout)
            if not math.isfinite(timeout) or timeout < 0:
                raise ValueError(
                    f"query_timeout_seconds must be a finite non-negative number (0 disables timeout), got {timeout}"
                )
            if timeout == 0:
                timeout = None
        self.query_timeout_seconds = timeout
        self.backend.query_timeout_seconds = timeout

        self.filter_enforcement = _normalize_filter_enforcement(
            self.filter_enforcement or "warn",
            field_name="filter_enforcement",
        )
        self.partition_filter_enforcement = _normalize_filter_enforcement(
            self.partition_filter_enforcement,
            allow_empty=True,
            field_name="partition_filter_enforcement",
        )
        self.required_filter_enforcement = _normalize_filter_enforcement(
            self.required_filter_enforcement,
            allow_empty=True,
            field_name="required_filter_enforcement",
        )

        if self.dsn:
            self.dsn = _expand_env_vars(self.dsn)

        # Keep top-level dsn and backend.dsn synchronized
        if self.dsn and not self.backend.dsn:
            self.backend.dsn = self.dsn
        elif self.backend.dsn and not self.dsn:
            self.dsn = self.backend.dsn

        # Auto-detect backend type when unset
        if not self.backend.type:
            if self.backend.is_mcp_configured:
                self.backend.type = "mcp_proxy"
            elif self.backend.dsn or self.trino_host:
                self.backend.type = "direct"

        if self.dialect is None:
            self.dialect = ""
        if not isinstance(self.dialect, str):
            raise TypeError(f"dialect must be a string (got {type(self.dialect).__name__}).")
        if self.dialect:
            self.dialect = self.dialect.strip()

        # Infer SQL dialect when unset
        if not self.dialect:
            dsn_for_dialect = self.backend.dsn or self.dsn
            if dsn_for_dialect:
                self.dialect = infer_dialect_from_dsn(dsn_for_dialect)
            elif self.backend.preset:
                self.dialect = infer_dialect_from_preset(self.backend.preset)
            elif self.trino_host:
                self.dialect = "trino"

        if self.repo_root is None:
            self.repo_root = ""
        if not isinstance(self.repo_root, str):
            raise TypeError(f"repo_root must be a string (got {type(self.repo_root).__name__}).")
        if self.knowledge_dir is None:
            self.knowledge_dir = ""
        if not isinstance(self.knowledge_dir, str):
            raise TypeError(
                f"knowledge_dir must be a string (got {type(self.knowledge_dir).__name__})."
            )

        if not self.repo_root.strip():
            self.repo_root = str(_find_repo_root())
        if not self.knowledge_dir.strip():
            self.knowledge_dir = os.path.join(self.repo_root, DEFAULT_KNOWLEDGE_DIRNAME)


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    """Load a YAML mapping from ``path`` without leaking source snippets or tokens on errors."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Cannot read config file {path}: {exc}") from exc

    try:
        loaded = yaml.safe_load(raw)
    except Exception as exc:
        mark = getattr(exc, "problem_mark", None)
        loc = f" (line {mark.line + 1}, col {mark.column + 1})" if mark else ""
        raise ValueError(f"Invalid YAML syntax in {path}{loc} ({type(exc).__name__})") from None

    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise TypeError(f"Invalid config file {path}: top-level YAML value must be a mapping.")
    return loaded


def load_config(config_path: str | None = None) -> Config:
    """Load config from YAML file, env vars, or defaults."""
    data: dict[str, Any] = {}
    resolved_config_file: Path | None = None

    if config_path is not None:
        candidate = Path(config_path).expanduser().resolve()
        if candidate.exists():
            data = _load_yaml_dict(candidate)
            resolved_config_file = candidate
        rr_val = data.get("repo_root")
        if rr_val is None or (isinstance(rr_val, str) and not rr_val.strip()):
            data["repo_root"] = str(candidate.parent)
    else:
        default_path = _find_repo_root() / CONFIG_FILENAME
        if default_path.exists():
            resolved_config_file = default_path.resolve()
            data = _load_yaml_dict(resolved_config_file)
            rr_val = data.get("repo_root")
            if rr_val is None or (isinstance(rr_val, str) and not rr_val.strip()):
                data["repo_root"] = str(resolved_config_file.parent)

    # Join relative repo_root and knowledge_dir from YAML against the config file's directory
    # without collapsing `..` or following symlinks so downstream symlink guards see every segment.
    if resolved_config_file is not None:
        if isinstance(data.get("repo_root"), str) and data["repo_root"].strip():
            yaml_rr = Path(data["repo_root"]).expanduser()
            if not yaml_rr.is_absolute():
                data["repo_root"] = os.path.join(
                    str(resolved_config_file.parent), str(yaml_rr)
                )
            else:
                data["repo_root"] = str(yaml_rr)
        if isinstance(data.get("knowledge_dir"), str) and data["knowledge_dir"].strip():
            yaml_kdir = Path(data["knowledge_dir"]).expanduser()
            if not yaml_kdir.is_absolute():
                data["knowledge_dir"] = os.path.join(
                    str(resolved_config_file.parent), str(yaml_kdir)
                )
            else:
                data["knowledge_dir"] = str(yaml_kdir)

    # Normalize optional top-level mcp_proxy alias into backend
    backend_data: dict[str, Any] = {}
    if isinstance(data.get("backend"), dict):
        backend_data.update(data["backend"])
    if isinstance(data.get("mcp_proxy"), dict):
        backend_data.update(data.pop("mcp_proxy"))
        backend_data.setdefault("type", "mcp_proxy")

    # Normalize optional knowledge_backend / atproto YAML blocks
    atproto_yaml_data: dict[str, Any] = {}
    raw_kb = data.get("knowledge_backend")
    if isinstance(raw_kb, dict):
        kb_copy = dict(raw_kb)
        kb_type_val = kb_copy.pop("type", None)
        if kb_type_val is not None:
            data["knowledge_backend"] = str(kb_type_val)
        else:
            data.pop("knowledge_backend", None)
        atproto_yaml_data.update(kb_copy)
    if isinstance(data.get("atproto"), dict):
        atproto_yaml_data.update(data.pop("atproto"))
    elif "atproto" in data and data["atproto"] is None:
        data.pop("atproto")

    if atproto_yaml_data:
        # Validate YAML-sourced ATProto block early so literal secrets in YAML are rejected
        atproto_from_yaml = AtprotoKnowledgeConfig.from_dict(
            atproto_yaml_data, from_yaml=True
        )
        nested_atproto = (
            atproto_yaml_data.get("atproto")
            if isinstance(atproto_yaml_data.get("atproto"), dict)
            else {}
        )
        explicit_enabled = (
            atproto_yaml_data.get("enabled")
            if "enabled" in atproto_yaml_data
            else nested_atproto.get("enabled")
        )
        atproto_data: dict[str, Any] = {
            "enabled": explicit_enabled,
            "pds_url": atproto_from_yaml.pds_url,
            "did": atproto_from_yaml.did,
            "handle": atproto_from_yaml.handle,
            "app_password": atproto_from_yaml.app_password,
            "collection": atproto_from_yaml.collection,
            "allowed_dids": list(atproto_from_yaml.allowed_dids),
            "authorities": list(atproto_from_yaml.authorities),
            "space": atproto_from_yaml.space,
            "visibility": atproto_from_yaml.visibility,
            "allow_public_push": atproto_from_yaml.allow_public_push,
            "include_deprecated": atproto_from_yaml.include_deprecated,
            "timeout_seconds": atproto_from_yaml.timeout_seconds,
        }
    else:
        atproto_data = {}

    # Env var overrides for top-level Config fields
    env_map = {
        "SQLKEEPER_DIALECT": "dialect",
        "SQLKEEPER_DSN": "dsn",
        "SQLKEEPER_CATALOG": "catalog",
        "SQLKEEPER_KNOWLEDGE_DIR": "knowledge_dir",
        "SQLKEEPER_DEFAULT_LIMIT": "default_limit",
        "SQLKEEPER_MAX_LIMIT": "max_limit",
        "SQLKEEPER_QUERY_TIMEOUT": "query_timeout_seconds",
        "SQLKEEPER_QUERY_TIMEOUT_SECONDS": "query_timeout_seconds",
        "SQLKEEPER_REQUIRE_APPROVAL": "require_approval",
        "SQLKEEPER_FILTER_ENFORCEMENT": "filter_enforcement",
        "SQLKEEPER_PARTITION_FILTER_ENFORCEMENT": "partition_filter_enforcement",
        "SQLKEEPER_REQUIRED_FILTER_ENFORCEMENT": "required_filter_enforcement",
        "TRINO_HOST": "trino_host",
        "TRINO_PORT": "trino_port",
        "TRINO_USER": "trino_user",
        "TRINO_USERNAME": "trino_username",
        "TRINO_PASSWORD": "trino_password",
        "TRINO_HTTP_SCHEME": "trino_http_scheme",
    }
    for env_key, config_key in env_map.items():
        val = os.environ.get(env_key)
        if val is not None:
            if config_key in ("default_limit", "max_limit", "trino_port"):
                data[config_key] = int(val)
            elif config_key == "query_timeout_seconds":
                data[config_key] = float(val)
            elif config_key == "require_approval":
                data[config_key] = _parse_bool(val)
            else:
                data[config_key] = val

    # Env var overrides for BackendConfig fields
    backend_env_map = {
        "SQLKEEPER_BACKEND": "type",
        "SQLKEEPER_DSN": "dsn",
        "SQLKEEPER_READ_ONLY": "read_only",
        "SQLKEEPER_MCP_COMMAND": "command",
        "SQLKEEPER_MCP_ARGS": "args",
        "SQLKEEPER_MCP_URL": "url",
        "SQLKEEPER_MCP_PRESET": "preset",
        "SQLKEEPER_MCP_QUERY_TOOL": "query_tool",
        "SQLKEEPER_MCP_SQL_ARG": "sql_arg",
        "SQLKEEPER_MCP_SCHEMA_TOOL": "schema_tool",
        "SQLKEEPER_MCP_LIST_TABLES_TOOL": "list_tables_tool",
        "SQLKEEPER_MCP_PASSTHROUGH_TOOLS": "passthrough_tools",
    }
    for env_key, bkey in backend_env_map.items():
        val = os.environ.get(env_key)
        if val is not None:
            if bkey in ("args", "passthrough_tools"):
                backend_data[bkey] = _parse_str_list(val)
            elif bkey == "read_only":
                backend_data[bkey] = _parse_bool(val)
            else:
                backend_data[bkey] = val

    if backend_data:
        data["backend"] = BackendConfig.from_dict(backend_data)

    # Env var overrides for opt-in ATProto knowledge backend
    kb_env = os.environ.get("SQLKEEPER_KNOWLEDGE_BACKEND")
    if kb_env is not None:
        data["knowledge_backend"] = kb_env

    atproto_env_map = {
        "SQLKEEPER_ATPROTO_ENABLED": "enabled",
        "SQLKEEPER_ATPROTO_PDS_URL": "pds_url",
        "SQLKEEPER_ATPROTO_DID": "did",
        "SQLKEEPER_ATPROTO_HANDLE": "handle",
        "SQLKEEPER_ATPROTO_APP_PASSWORD": "app_password",
        "SQLKEEPER_ATPROTO_COLLECTION": "collection",
        "SQLKEEPER_ATPROTO_ALLOWED_DIDS": "allowed_dids",
        "SQLKEEPER_ATPROTO_AUTHORITIES": "authorities",
        "SQLKEEPER_ATPROTO_SPACE": "space",
        "SQLKEEPER_ATPROTO_VISIBILITY": "visibility",
        "SQLKEEPER_ATPROTO_ALLOW_PUBLIC_PUSH": "allow_public_push",
        "SQLKEEPER_ATPROTO_INCLUDE_DEPRECATED": "include_deprecated",
        "SQLKEEPER_ATPROTO_TIMEOUT_SECONDS": "timeout_seconds",
    }
    for env_key, akey in atproto_env_map.items():
        val = os.environ.get(env_key)
        if val is not None:
            if akey in ("allowed_dids", "authorities"):
                atproto_data[akey] = _parse_str_list(val)
            elif akey in ("enabled", "allow_public_push", "include_deprecated"):
                atproto_data[akey] = _parse_bool(val)
            elif akey == "timeout_seconds":
                atproto_data[akey] = float(val)
            else:
                atproto_data[akey] = val

    if atproto_data:
        if atproto_data.get("enabled") is None:
            explicit_kb = str(data.get("knowledge_backend", "")).strip().lower()
            atproto_data["enabled"] = bool(
                explicit_kb == "atproto"
                or (explicit_kb != "local" and atproto_data.get("pds_url"))
            )
        data["atproto"] = AtprotoKnowledgeConfig.from_dict(atproto_data)
        if data["atproto"].enabled and "knowledge_backend" not in data:
            data["knowledge_backend"] = "atproto"

    return Config(**data)


def _is_site_packages(path: Path) -> bool:
    """Return True if path lives inside a site-packages or dist-packages directory."""
    parts = {part.lower() for part in path.parts}
    return "site-packages" in parts or "dist-packages" in parts


def _find_repo_root(start: Path | None = None) -> Path:
    """Find the project root, preferring CWD over the installed package location.

    1. Walk up from CWD looking for a ``.git`` directory, config file, or
       knowledge directory.
    2. If none found and the package is NOT installed inside ``site-packages``
       (e.g. an editable checkout launched from an MCP host with ``cwd=/``),
       check for a config file next to the package.
    3. Otherwise fall back to CWD so we never write knowledge files into
       ``site-packages``.
    """
    cwd = (start or Path.cwd()).resolve()

    for parent in (cwd, *cwd.parents):
        if (
            (parent / ".git").exists()
            or (parent / CONFIG_FILENAME).exists()
            or (parent / DEFAULT_KNOWLEDGE_DIRNAME).exists()
        ):
            return parent

    pkg_dir = Path(__file__).resolve().parent.parent
    if not _is_site_packages(pkg_dir) and (pkg_dir / CONFIG_FILENAME).exists():
        return pkg_dir

    return cwd
