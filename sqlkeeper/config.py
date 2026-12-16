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


_VALID_PII_ENFORCEMENT = frozenset({"warn", "block"})
_VALID_PII_REDACTION = frozenset({"none", "redact", "hash"})

_PII_KEY_ALIASES: dict[str, str] = {
    "enabled": "enabled",
    "enforcement": "enforcement",
    "redaction": "redaction",
    "restricted_columns": "restricted_columns",
    "pii_columns": "restricted_columns",
    "redact_placeholder": "redact_placeholder",
}

_PII_FORBIDDEN_YAML_KEYS: frozenset[str] = frozenset(
    {"hash_salt", "pii_hash_salt", "salt"}
)


def _parse_strict_bool(value: Any, *, field_name: str) -> bool:
    """Parse a boolean strictly, rejecting ints/lists/dicts and empty strings."""
    if type(value) is bool:
        return value
    if isinstance(value, str):
        cleaned = value.strip().lower()
        if cleaned in ("1", "true", "yes", "on"):
            return True
        if cleaned in ("0", "false", "no", "off"):
            return False
    raise ValueError(
        f"{field_name} must be a boolean, got {type(value).__name__}: {value!r}"
    )


def _parse_strict_enum(
    value: Any,
    *,
    valid: frozenset[str],
    field_name: str,
) -> str:
    """Validate an enum string strictly, rejecting non-strings (including falsy values)."""
    if not isinstance(value, str):
        raise TypeError(
            f"{field_name} must be a string, got {type(value).__name__}: {value!r}"
        )
    cleaned = value.strip().lower()
    if cleaned not in valid:
        allowed = ", ".join(sorted(valid))
        raise ValueError(f"Invalid {field_name}: {value!r} (must be one of: {allowed})")
    return cleaned


def _dedup_strict_column_list(value: Any, *, field_name: str) -> list[str]:
    """Validate and deduplicate a list (or single string) of non-empty column names."""
    raw_items: list[Any]
    if isinstance(value, str):
        if not value.strip():
            raise ValueError(f"{field_name} must contain non-empty column names.")
        raw_items = [value]
    elif isinstance(value, (list, tuple)):
        raw_items = list(value)
    else:
        raise TypeError(
            f"{field_name} must be a list of column names, got {type(value).__name__}: {value!r}"
        )

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(
                f"{field_name} entries must be non-empty strings, got {type(item).__name__}: {item!r}"
            )
        col = item.strip()
        key = col.lower()
        if key not in seen:
            seen.add(key)
            cleaned.append(col)
    return cleaned


def _normalize_pii_restricted_columns(
    value: Any,
    *,
    field_name: str = "pii.restricted_columns",
) -> dict[str, list[str]]:
    """Normalize list or per-table mapping syntax for PII restricted columns.

    - List syntax ``["ssn", "email"]`` normalizes to ``{"*": ["ssn", "email"]}``.
    - Mapping syntax ``{"users": ["email"], "*": ["ssn"]}`` normalizes table keys
      and deduplicates column names case-insensitively per table.
    """
    if isinstance(value, (list, tuple)):
        cols = _dedup_strict_column_list(value, field_name=field_name)
        return {"*": cols} if cols else {}

    if isinstance(value, dict):
        normalized: dict[str, list[str]] = {}
        canonical_keys: dict[str, str] = {}
        for raw_table, raw_cols in value.items():
            if not isinstance(raw_table, str) or not raw_table.strip():
                raise ValueError(
                    f"{field_name} table keys must be non-empty strings, "
                    f"got {type(raw_table).__name__}: {raw_table!r}"
                )
            tbl = raw_table.strip()
            cols = _dedup_strict_column_list(
                raw_cols, field_name=f"{field_name}[{tbl!r}]"
            )
            if not cols:
                continue
            tbl_lower = tbl.lower()
            target_key = canonical_keys.setdefault(tbl_lower, tbl)
            existing = normalized.setdefault(target_key, [])
            seen = {c.lower() for c in existing}
            for col in cols:
                if col.lower() not in seen:
                    seen.add(col.lower())
                    existing.append(col)
        return normalized

    raise ValueError(
        f"{field_name} must be a list of column names or a mapping of table to column names, "
        f"got {type(value).__name__}: {value!r}"
    )


@dataclass
class PiiConfig:
    """Configuration for opt-in PII / restricted-column guardrails and result redaction.

    Strictly opt-in by default: ``enabled`` is ``False`` unless explicitly enabled
    or explicit ``pii:`` settings are configured (without ``enabled: false``).
    """

    enabled: bool | None = None
    enforcement: str = "warn"  # "warn" or "block"
    redaction: str = "none"  # "none", "redact", or "hash"
    restricted_columns: dict[str, list[str]] = field(default_factory=dict)
    redact_placeholder: str = "[REDACTED]"

    def __post_init__(self) -> None:
        self.enforcement = _parse_strict_enum(
            self.enforcement,
            valid=_VALID_PII_ENFORCEMENT,
            field_name="pii.enforcement",
        )
        self.redaction = _parse_strict_enum(
            self.redaction,
            valid=_VALID_PII_REDACTION,
            field_name="pii.redaction",
        )
        if not isinstance(self.redact_placeholder, str) or not self.redact_placeholder.strip():
            raise ValueError(
                "pii.redact_placeholder must be a non-empty string, "
                f"got {type(self.redact_placeholder).__name__}: {self.redact_placeholder!r}"
            )
        self.restricted_columns = _normalize_pii_restricted_columns(
            self.restricted_columns, field_name="pii.restricted_columns"
        )

        if self.enabled is None:
            self.enabled = self.has_explicit_settings
        else:
            self.enabled = _parse_strict_bool(self.enabled, field_name="pii.enabled")

    @property
    def has_explicit_settings(self) -> bool:
        """Return True if any non-default PII guardrail setting is configured."""
        return (
            bool(self.restricted_columns)
            or self.enforcement != "warn"
            or self.redaction != "none"
            or self.redact_placeholder != "[REDACTED]"
        )

    @classmethod
    def _normalize_raw_dict(
        cls,
        raw: dict[str, Any],
        *,
        seen_sources: dict[str, str] | None = None,
    ) -> dict[str, Any]:
        """Map pii keys/aliases to canonical names, rejecting unknown, secret, or duplicate keys."""
        if not isinstance(raw, dict):
            raise TypeError(
                f"'pii' configuration must be a YAML mapping, got {type(raw).__name__}"
            )
        normalized: dict[str, Any] = {}
        seen = seen_sources if seen_sources is not None else {}
        allowed = ", ".join(
            sorted(
                {
                    "enabled",
                    "enforcement",
                    "redaction",
                    "restricted_columns",
                    "redact_placeholder",
                }
            )
        )
        for key, value in raw.items():
            if not isinstance(key, str):
                raise TypeError(
                    f"Unknown pii config key {key!r} (allowed keys: {allowed})"
                )
            raw_key = key
            lowered = raw_key.strip().lower()
            if lowered in _PII_FORBIDDEN_YAML_KEYS:
                raise ValueError(
                    "PII hash salt cannot be configured in YAML; "
                    "set the SQLKEEPER_PII_HASH_SALT environment variable instead."
                )
            canonical = _PII_KEY_ALIASES.get(lowered)
            if canonical is None:
                raise ValueError(
                    f"Unknown pii config key {key!r} (allowed keys: {allowed})"
                )
            if canonical in seen:
                raise ValueError(
                    f"Duplicate pii config setting for '{canonical}': "
                    f"both {seen[canonical]!r} and {raw_key!r} were specified"
                )
            seen[canonical] = raw_key
            if value is None:
                raise ValueError(
                    f"pii.{raw_key} cannot be null (omit the key to use the default)."
                )
            normalized[canonical] = value
        return normalized

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> PiiConfig:
        """Construct PiiConfig from a YAML dict, auto-enabling when settings are present."""
        normalized = cls._normalize_raw_dict(raw)
        if normalized and "enabled" not in normalized:
            normalized["enabled"] = True
        return cls(**normalized)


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
    preflight: PreflightConfig = field(default_factory=PreflightConfig)
    pii: PiiConfig = field(default_factory=PiiConfig)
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
        if isinstance(self.preflight, dict):
            self.preflight = PreflightConfig.from_dict(self.preflight)
        if isinstance(self.pii, dict):
            self.pii = PiiConfig.from_dict(self.pii)
        elif not isinstance(self.pii, PiiConfig):
            raise TypeError(
                f"pii configuration must be a PiiConfig or mapping, got {type(self.pii).__name__}"
            )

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


class _DuplicateYamlKeyError(ValueError):
    """Raised when a YAML mapping contains duplicate keys."""


class _StrictSafeLoader(yaml.SafeLoader):
    """YAML SafeLoader that rejects duplicate keys across the raw YAML graph before flattening."""

    def _validate_no_duplicate_keys(
        self,
        node: yaml.nodes.Node,
        visited: set[int],
    ) -> None:
        node_id = id(node)
        if node_id in visited:
            return
        visited.add(node_id)

        if isinstance(node, yaml.nodes.MappingNode):
            seen_keys: set[Any] = set()
            seen_merge = False
            for key_node, value_node in node.value:
                self._validate_no_duplicate_keys(key_node, visited)
                self._validate_no_duplicate_keys(value_node, visited)
                if getattr(key_node, "tag", None) == "tag:yaml.org,2002:merge":
                    if seen_merge:
                        mark = getattr(key_node, "start_mark", None)
                        loc = f" (line {mark.line + 1}, col {mark.column + 1})" if mark else ""
                        raise _DuplicateYamlKeyError(f"Duplicate YAML key{loc}")
                    seen_merge = True
                    continue
                key = self.construct_object(key_node, deep=True)
                try:
                    if key in seen_keys:
                        mark = getattr(key_node, "start_mark", None)
                        loc = f" (line {mark.line + 1}, col {mark.column + 1})" if mark else ""
                        raise _DuplicateYamlKeyError(f"Duplicate YAML key{loc}")
                    seen_keys.add(key)
                except TypeError:
                    pass
        elif isinstance(node, yaml.nodes.SequenceNode):
            for item in node.value:
                self._validate_no_duplicate_keys(item, visited)

    def construct_document(self, node: yaml.nodes.Node) -> Any:
        # Validate the entire unflattened node graph ONCE before PyYAML's
        # flatten_mapping() mutates MappingNode.value in place.
        self._validate_no_duplicate_keys(node, set())
        return super().construct_document(node)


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

    # Normalize optional pii / pii_guardrails YAML blocks into canonical keys
    # BEFORE applying environment variable overrides.
    pii_data: dict[str, Any] = {}
    pii_seen_sources: dict[str, str] = {}
    for block_name in ("pii_guardrails", "pii"):
        if block_name in data:
            raw_block = data.pop(block_name)
            if raw_block is not None:
                if not isinstance(raw_block, dict):
                    raise ValueError(
                        f"'{block_name}' configuration must be a YAML mapping, got {type(raw_block).__name__}"
                    )
                pii_data.update(
                    PiiConfig._normalize_raw_dict(
                        raw_block,
                        seen_sources=pii_seen_sources,
                    )
                )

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

    # Env var overrides for PiiConfig fields (SQLKEEPER_PII_HASH_SALT is read at hash time only)
    pii_enabled_env = os.environ.get("SQLKEEPER_PII_ENABLED")
    if pii_enabled_env is not None:
        pii_data["enabled"] = _parse_strict_bool(
            pii_enabled_env, field_name="SQLKEEPER_PII_ENABLED"
        )
    pii_enforcement_env = os.environ.get("SQLKEEPER_PII_ENFORCEMENT")
    if pii_enforcement_env is not None:
        pii_data["enforcement"] = pii_enforcement_env
    pii_redaction_env = os.environ.get("SQLKEEPER_PII_REDACTION")
    if pii_redaction_env is not None:
        pii_data["redaction"] = pii_redaction_env
    pii_cols_env = os.environ.get("SQLKEEPER_PII_RESTRICTED_COLUMNS")
    if pii_cols_env is not None:
        env_cols = [part.strip() for part in pii_cols_env.split(",") if part.strip()]
        if "restricted_columns" in pii_data:
            existing_rc = _normalize_pii_restricted_columns(
                pii_data["restricted_columns"],
                field_name="pii.restricted_columns",
            )
            if env_cols:
                existing_rc["*"] = env_cols
            else:
                existing_rc.pop("*", None)
            pii_data["restricted_columns"] = existing_rc
        elif env_cols:
            pii_data["restricted_columns"] = {"*": env_cols}

    if pii_data:
        data["pii"] = PiiConfig.from_dict(pii_data)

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
