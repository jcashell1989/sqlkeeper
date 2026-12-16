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


_BYTE_SIZE_RE = re.compile(
    r"^\s*([+-]?(?:[0-9][0-9_]*(?:\.[0-9]+)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?)\s*([A-Za-z]*)\s*$"
)
_BYTE_UNIT_MULTIPLIERS: dict[str, int] = {
    "": 1,
    "b": 1,
    "byte": 1,
    "bytes": 1,
    "kb": 1_000,
    "mb": 1_000**2,
    "gb": 1_000**3,
    "tb": 1_000**4,
    "pb": 1_000**5,
    "kib": 1_024,
    "mib": 1_024**2,
    "gib": 1_024**3,
    "tib": 1_024**4,
    "pib": 1_024**5,
}


def parse_byte_size(value: Any, *, field_name: str = "byte size") -> int:
    """Parse an integer byte count or human-readable size (e.g. '500MB', '1.5GB', '2GiB').

    SI units (KB, MB, GB, TB, PB) use base 1000; IEC units (KiB, MiB, GiB, TiB, PiB)
    use base 1024. Rejects booleans, zero, negative values, and non-finite numbers.
    """
    if type(value) is bool:
        raise ValueError(f"{field_name} must be a positive byte size, got boolean {value!r}")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(f"{field_name} must be a positive byte size, got {value}")
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{field_name} must be a finite positive byte size, got {value}")
        rounded = round(value)
        if rounded <= 0:
            raise ValueError(f"{field_name} must be at least 1 byte, got {value}")
        return rounded
    if isinstance(value, str):
        match = _BYTE_SIZE_RE.match(value)
        if not match:
            raise ValueError(
                f"Invalid {field_name}: {value!r} (expected positive bytes or size like '500MB', '1GB', '2GiB')"
            )
        num_str, unit = match.group(1).replace("_", ""), match.group(2).lower()
        multiplier = _BYTE_UNIT_MULTIPLIERS.get(unit)
        if multiplier is None:
            raise ValueError(
                f"Unknown unit {match.group(2)!r} for {field_name}: {value!r} "
                "(supported units: B, KB, MB, GB, TB, PB, KiB, MiB, GiB, TiB, PiB)"
            )
        num = float(num_str)
        scaled = num * multiplier
        if not math.isfinite(num) or not math.isfinite(scaled) or num <= 0:
            raise ValueError(f"{field_name} must be a finite positive byte size, got {value!r}")
        result = round(scaled)
        if result <= 0:
            raise ValueError(f"{field_name} must be at least 1 byte, got {value!r}")
        return result
    raise ValueError(f"Invalid {field_name}: {value!r}")


def format_byte_size(num_bytes: int) -> str:
    """Format a byte count into a human-readable SI size string (e.g. '1.5 GB')."""
    if num_bytes < 1_000:
        return f"{num_bytes} B"
    val = float(num_bytes)
    for unit in ("KB", "MB", "GB", "TB", "PB"):
        val /= 1_000.0
        if val < 1_000.0 or unit == "PB":
            formatted = f"{val:.2f}".rstrip("0").rstrip(".")
            return f"{formatted} {unit}"
    return f"{num_bytes} B"


def _parse_positive_int(value: Any, *, field_name: str) -> int:
    if type(value) is bool:
        raise ValueError(f"{field_name} must be a positive integer, got boolean {value!r}")
    if isinstance(value, int):
        if value <= 0:
            raise ValueError(f"{field_name} must be a positive integer, got {value}")
        return value
    if isinstance(value, float):
        if not math.isfinite(value) or value <= 0 or not value.is_integer():
            raise ValueError(f"{field_name} must be a positive integer, got {value}")
        return int(value)
    if isinstance(value, str):
        cleaned = value.strip().replace("_", "")
        if not cleaned:
            raise ValueError(f"{field_name} must be a positive integer, got {value!r}")
        try:
            parsed = int(cleaned)
        except ValueError as exc:
            raise ValueError(
                f"{field_name} must be a positive integer, got {value!r}"
            ) from exc
        if parsed <= 0:
            raise ValueError(f"{field_name} must be a positive integer, got {value!r}")
        return parsed
    raise ValueError(f"{field_name} must be a positive integer, got {value!r}")


def _parse_positive_float(value: Any, *, field_name: str) -> float:
    if type(value) is bool:
        raise ValueError(f"{field_name} must be a finite positive number, got boolean {value!r}")
    try:
        raw = value.strip().replace("_", "") if isinstance(value, str) else value
        parsed = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"{field_name} must be a finite positive number, got {value!r}"
        ) from exc
    if not math.isfinite(parsed) or parsed <= 0:
        raise ValueError(f"{field_name} must be a finite positive number, got {value!r}")
    return parsed


_PREFLIGHT_KEY_ALIASES: dict[str, str] = {
    "enabled": "enabled",
    "warn_bytes": "warn_bytes",
    "block_bytes": "block_bytes",
    "warn_rows": "warn_rows",
    "block_rows": "block_rows",
    "warn_cost": "warn_cost",
    "block_cost": "block_cost",
    "max_estimated_bytes_warn": "warn_bytes",
    "max_estimated_bytes_block": "block_bytes",
    "max_estimated_rows_warn": "warn_rows",
    "max_estimated_rows_block": "block_rows",
    "max_estimated_cost_warn": "warn_cost",
    "max_estimated_cost_block": "block_cost",
}


@dataclass
class PreflightConfig:
    """Configuration for optional pre-flight query scan and cost guardrails.

    Opt-in by default: ``enabled`` is ``False`` unless explicitly enabled or any
    warn/block threshold is configured (without ``enabled: false``).
    """

    enabled: bool | None = None
    warn_bytes: int | None = None
    block_bytes: int | None = None
    warn_rows: int | None = None
    block_rows: int | None = None
    warn_cost: float | None = None
    block_cost: float | None = None

    def __post_init__(self) -> None:
        if self.warn_bytes is not None:
            self.warn_bytes = parse_byte_size(
                self.warn_bytes, field_name="preflight.warn_bytes"
            )
        if self.block_bytes is not None:
            self.block_bytes = parse_byte_size(
                self.block_bytes, field_name="preflight.block_bytes"
            )
        if self.warn_rows is not None:
            self.warn_rows = _parse_positive_int(
                self.warn_rows, field_name="preflight.warn_rows"
            )
        if self.block_rows is not None:
            self.block_rows = _parse_positive_int(
                self.block_rows, field_name="preflight.block_rows"
            )
        if self.warn_cost is not None:
            self.warn_cost = _parse_positive_float(
                self.warn_cost, field_name="preflight.warn_cost"
            )
        if self.block_cost is not None:
            self.block_cost = _parse_positive_float(
                self.block_cost, field_name="preflight.block_cost"
            )

        if (
            self.warn_bytes is not None
            and self.block_bytes is not None
            and self.warn_bytes > self.block_bytes
        ):
            raise ValueError(
                f"preflight.warn_bytes ({self.warn_bytes}) cannot exceed "
                f"preflight.block_bytes ({self.block_bytes})"
            )
        if (
            self.warn_rows is not None
            and self.block_rows is not None
            and self.warn_rows > self.block_rows
        ):
            raise ValueError(
                f"preflight.warn_rows ({self.warn_rows}) cannot exceed "
                f"preflight.block_rows ({self.block_rows})"
            )
        if (
            self.warn_cost is not None
            and self.block_cost is not None
            and self.warn_cost > self.block_cost
        ):
            raise ValueError(
                f"preflight.warn_cost ({self.warn_cost}) cannot exceed "
                f"preflight.block_cost ({self.block_cost})"
            )

        if self.enabled is None:
            self.enabled = self.has_thresholds
        elif not isinstance(self.enabled, bool):
            self.enabled = _parse_bool(self.enabled)

    @property
    def has_thresholds(self) -> bool:
        """Return True if at least one warn or block cost threshold is configured."""
        return any(
            v is not None
            for v in (
                self.warn_bytes,
                self.block_bytes,
                self.warn_rows,
                self.block_rows,
                self.warn_cost,
                self.block_cost,
            )
        )

    @classmethod
    def _normalize_raw_dict(
        cls,
        raw: dict[str, Any],
        *,
        seen_sources: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Map preflight keys/aliases to canonical names, rejecting unknown or duplicate keys."""
        normalized: dict[str, Any] = {}
        seen = seen_sources if seen_sources is not None else {}
        allowed = ", ".join(
            sorted(
                {
                    "enabled",
                    "warn_bytes",
                    "block_bytes",
                    "warn_rows",
                    "block_rows",
                    "warn_cost",
                    "block_cost",
                }
            )
        )
        for key, value in raw.items():
            raw_key = str(key)
            canonical = _PREFLIGHT_KEY_ALIASES.get(raw_key.strip().lower())
            if canonical is None:
                raise ValueError(
                    f"Unknown preflight config key {key!r} (allowed keys: {allowed})"
                )
            if canonical in seen:
                raise ValueError(
                    f"Duplicate preflight config setting for '{canonical}': "
                    f"both {seen[canonical]!r} and {raw_key!r} were specified"
                )
            seen[canonical] = raw_key
            if value is not None:
                normalized[canonical] = value
        return normalized

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PreflightConfig:
        """Construct PreflightConfig from a YAML dict, rejecting unknown or duplicate keys."""
        return cls(**cls._normalize_raw_dict(raw))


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
    preflight: PreflightConfig = field(default_factory=PreflightConfig)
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
        if isinstance(self.preflight, dict):
            self.preflight = PreflightConfig.from_dict(self.preflight)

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


class _DuplicateYamlKeyError(ValueError):
    """Raised when a YAML mapping contains duplicate keys."""


class _StrictSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate keys within any mapping."""


def _validate_mapping_node_no_duplicates(
    loader: _StrictSafeLoader,
    node: yaml.nodes.MappingNode,
    *,
    deep: bool = False,
    visited: set[int] | None = None,
) -> None:
    """Reject duplicate keys within ``node`` and recursively within any ``<<`` merge sources."""
    seen_nodes = visited if visited is not None else set()
    node_id = id(node)
    if node_id in seen_nodes:
        return
    seen_nodes.add(node_id)

    seen_keys: set[Any] = set()
    for key_node, value_node in node.value:
        if getattr(key_node, "tag", None) == "tag:yaml.org,2002:merge":
            if isinstance(value_node, yaml.nodes.MappingNode):
                _validate_mapping_node_no_duplicates(
                    loader, value_node, deep=deep, visited=seen_nodes
                )
            elif isinstance(value_node, yaml.nodes.SequenceNode):
                for item in value_node.value:
                    if isinstance(item, yaml.nodes.MappingNode):
                        _validate_mapping_node_no_duplicates(
                            loader, item, deep=deep, visited=seen_nodes
                        )
            continue
        key = loader.construct_object(key_node, deep=deep)
        try:
            if key in seen_keys:
                mark = getattr(key_node, "start_mark", None)
                loc = f" (line {mark.line + 1}, col {mark.column + 1})" if mark else ""
                raise _DuplicateYamlKeyError(f"Duplicate YAML key{loc}")
            seen_keys.add(key)
        except TypeError:
            pass


def _construct_mapping_no_duplicates(
    loader: _StrictSafeLoader,
    node: yaml.nodes.MappingNode,
    deep: bool = False,
) -> dict[Any, Any]:
    _validate_mapping_node_no_duplicates(loader, node, deep=deep)
    loader.flatten_mapping(node)
    return loader.construct_mapping(node, deep=deep)


_StrictSafeLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG,
    _construct_mapping_no_duplicates,
)


def _load_yaml_dict(path: Path) -> dict[str, Any]:
    """Load a YAML mapping from ``path`` without leaking source snippets or tokens on errors."""
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValueError(f"Cannot read config file {path}: {exc}") from exc

    try:
        loaded = yaml.load(raw, Loader=_StrictSafeLoader)
    except _DuplicateYamlKeyError as exc:
        raise ValueError(f"Invalid config file {path}: {exc}") from None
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

    # Normalize optional preflight / cost_guardrails YAML blocks and top-level toggle
    # into canonical keys BEFORE applying environment variable overrides.
    preflight_data: dict[str, Any] = {}
    preflight_seen_sources: dict[str, str] = {}
    for block_name in ("cost_guardrails", "preflight"):
        if block_name in data:
            raw_block = data.pop(block_name)
            if raw_block is not None:
                if not isinstance(raw_block, dict):
                    raise ValueError(
                        f"'{block_name}' configuration must be a YAML mapping, got {type(raw_block).__name__}"
                    )
                preflight_data.update(
                    PreflightConfig._normalize_raw_dict(
                        raw_block,
                        seen_sources=preflight_seen_sources,
                    )
                )
    if "preflight_cost_check" in data:
        raw_toggle = data.pop("preflight_cost_check")
        if raw_toggle is not None:
            if "enabled" in preflight_seen_sources:
                raise ValueError(
                    "Duplicate preflight config setting for 'enabled': "
                    f"both {preflight_seen_sources['enabled']!r} and 'preflight_cost_check' were specified"
                )
            preflight_seen_sources["enabled"] = "preflight_cost_check"
            preflight_data["enabled"] = raw_toggle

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

    # Env var overrides for PreflightConfig fields
    preflight_env_map = {
        "SQLKEEPER_PREFLIGHT_ENABLED": "enabled",
        "SQLKEEPER_MAX_ESTIMATED_BYTES_WARN": "warn_bytes",
        "SQLKEEPER_MAX_ESTIMATED_BYTES_BLOCK": "block_bytes",
        "SQLKEEPER_MAX_ESTIMATED_ROWS_WARN": "warn_rows",
        "SQLKEEPER_MAX_ESTIMATED_ROWS_BLOCK": "block_rows",
        "SQLKEEPER_MAX_ESTIMATED_COST_WARN": "warn_cost",
        "SQLKEEPER_MAX_ESTIMATED_COST_BLOCK": "block_cost",
    }
    for env_key, pkey in preflight_env_map.items():
        val = os.environ.get(env_key)
        if val is not None:
            if pkey == "enabled":
                preflight_data[pkey] = _parse_bool(val)
            else:
                preflight_data[pkey] = val

    if preflight_data:
        data["preflight"] = PreflightConfig.from_dict(preflight_data)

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
