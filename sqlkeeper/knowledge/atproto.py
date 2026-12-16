"""Opt-in ATProto knowledge backend with offline cache and Spaces-ready scoping."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import os
import re
import stat
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from sqlkeeper.assumptions import TableRule
from sqlkeeper.knowledge.backend import (
    KnowledgeScope,
    LocalMarkdownBackend,
    RemoteReadPolicy,
    SyncItem,
    SyncReport,
)
from sqlkeeper.knowledge.store import (
    VALID_ENTRY_TYPES,
    KnowledgeEntry,
    _as_str_list,
    _assert_no_symlink_inside,
    _assert_no_symlink_path,
    _build_frontmatter,
    _dedup_str_list,
    _ensure_within,
    _merge_tables,
    _normalize_aliases,
    _normalize_table_rules,
    _parse_md,
    _render_md,
    _sanitize_domain,
    _validate_entry_type,
    _validate_guardrail_scoping,
    pds_cache_key,
)

if TYPE_CHECKING:
    from sqlkeeper.config import AtprotoKnowledgeConfig

LEXICON_ID = "dev.sqlkeeper.knowledge.entry"
_LEXICON_PATH = Path(__file__).resolve().parent / "lexicons" / f"{LEXICON_ID}.json"

MAX_RECORD_BODY_BYTES = 100_000
MAX_RECORD_BODY_CHARS = MAX_RECORD_BODY_BYTES
MAX_RESPONSE_BYTES = 10 * 1024 * 1024  # 10 MiB safety cap for XRPC responses
MAX_LIST_PAGES: int | None = None
MAX_TITLE_BYTES = 512
MAX_TITLE_CHARS = MAX_TITLE_BYTES
MAX_DOMAIN_BYTES = 128
MAX_SPACE_BYTES = 256
MAX_SPACE_CHARS = MAX_SPACE_BYTES
MAX_DID_BYTES = 256
MAX_DID_CHARS = MAX_DID_BYTES
MAX_TYPE_BYTES = 64
MAX_STATUS_BYTES = 32
MAX_CONFIDENCE_BYTES = 32
MAX_DATE_BYTES = 64
MAX_CONTENT_HASH_BYTES = 128
MAX_TABLE_ITEM_BYTES = 256
MAX_FILTER_ITEM_BYTES = 128
MAX_TABLES = 500
MAX_ALIASES = 200
MAX_FILTERS = 100
MAX_COLUMNS = 2000
MAX_TABLE_CATALOG_COLUMNS = 1000

_VALID_DID_RE = re.compile(r"^did:[a-z0-9]+:[A-Za-z0-9._:%-]+$")
_VALID_RKEY_RE = re.compile(r"^[A-Za-z0-9._:~-]{1,512}$")
_VALID_CID_RE = re.compile(r"^[A-Za-z0-9_-]{8,128}$")
_VALID_NSID_RE = re.compile(
    r"^[a-zA-Z]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?"
    r"(\.[a-zA-Z0-9]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)+$"
)
_VALID_ERROR_CODE_RE = re.compile(r"^[A-Za-z0-9_.-]{1,64}$")
_RFC3339_DATETIME_RE = re.compile(
    r"^(\d{4})-(\d{2})-(\d{2})[Tt](\d{2}):(\d{2}):(\d{2})(?:\.\d{1,9})?(?:([Zz])|([+-])(\d{2}):(\d{2}))$"
)
_ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_JWT_RE = re.compile(r"eyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+")
_BEARER_RE = re.compile(r"(?i)\bbearer\s+\S+")
_SECRET_KV_RE = re.compile(
    r"(?i)\b(authorization|password|app_password|accessjwt|refreshjwt)\s*[:=]\s*\S+"
)
_VALID_STATUSES = frozenset({"active", "deprecated", "staged"})
_VALID_CONFIDENCES = frozenset({"high", "medium", "low"})

_KNOWN_PUBLIC_PDS_EXACT_HOSTS = frozenset({"bsky.social", "bsky.network"})
_KNOWN_PUBLIC_PDS_SUFFIXES = (".bsky.social", ".host.bsky.network", ".bsky.network")

_STATE_VERSION = 2
_UNSET = object()


class AtprotoError(RuntimeError):
    """Base error for ATProto knowledge backend operations."""


class AtprotoConfigError(AtprotoError, ValueError):
    """Raised when ATProto backend configuration is missing or invalid."""


class AtprotoAuthError(AtprotoError):
    """Raised when ATProto authentication fails or credentials are missing."""


class AtprotoTransportError(AtprotoError):
    """Raised when an XRPC HTTP request fails or returns malformed data."""

    def __init__(
        self,
        message: str,
        *,
        status_code: int | None = None,
        error_code: str = "",
    ) -> None:
        super().__init__(message)
        self.status_code = status_code
        self.error_code = error_code


class DidNotAllowedError(AtprotoError, ValueError):
    """Raised when a pull targets a DID outside the configured allowed_dids."""


class PublicDraftPublishError(AtprotoError, ValueError):
    """Raised when attempting to publish _staging/ drafts to a public PDS."""


class PublicPublishConfirmationRequired(AtprotoError):
    """Raised when pushing to a public PDS without explicit confirmation."""


@dataclass(frozen=True)
class XrpcResponse:
    """Normalized HTTP JSON response returned by an XrpcTransport."""

    status_code: int
    body: dict[str, Any]
    headers: dict[str, str] = field(default_factory=dict)


XrpcTransport = Callable[
    [str, str, dict[str, str], dict[str, Any] | None, float],
    XrpcResponse,
]


@dataclass(frozen=True)
class AtprotoSession:
    """Authenticated ATProto session (JWT tokens omitted from repr)."""

    did: str
    handle: str
    access_jwt: str = field(repr=False)
    refresh_jwt: str = field(default="", repr=False)


def validate_pds_url(pds_url: str) -> str:
    """Validate and normalize an ATProto PDS URL.

    Accepts only ``https://`` and ``http://`` URLs with a valid hostname.
    Explicitly rejects ``file://``, ``ftp://``, ``data:``, embedded credentials,
    fragments, and control characters.
    """
    if not isinstance(pds_url, str) or not pds_url.strip():
        raise AtprotoConfigError("ATProto pds_url must be a non-empty http(s) URL.")
    cleaned = pds_url.strip()
    if _CONTROL_CHAR_RE.search(cleaned):
        raise AtprotoConfigError("ATProto pds_url must not contain control characters.")
    parsed = urllib.parse.urlsplit(cleaned)
    scheme = parsed.scheme.lower()
    if scheme not in ("https", "http"):
        raise AtprotoConfigError(
            f"Unsupported ATProto pds_url scheme '{parsed.scheme or '(none)'}'. "
            "Only 'https://' and 'http://' URLs are allowed."
        )
    if not parsed.hostname:
        raise AtprotoConfigError(f"Invalid ATProto pds_url '{cleaned}': missing host.")
    if parsed.username is not None or parsed.password is not None:
        raise AtprotoConfigError(
            "ATProto pds_url must not embed credentials; pass credentials via "
            "SQLKEEPER_ATPROTO_APP_PASSWORD."
        )
    if parsed.query or parsed.fragment:
        raise AtprotoConfigError(
            f"Invalid ATProto pds_url '{cleaned}': query strings and fragments are not allowed."
        )
    normalized_path = parsed.path.rstrip("/")
    return urllib.parse.urlunsplit((scheme, parsed.netloc, normalized_path, "", ""))


def _is_loopback_host(hostname: str) -> bool:
    host = hostname.strip().lower().strip("[]")
    if host in ("localhost", "localhost.localdomain"):
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def is_known_public_pds_host(pds_url: str) -> bool:
    """Return True if ``pds_url`` points to a known public Bluesky/ATProto PDS host."""
    try:
        parsed = urllib.parse.urlsplit(validate_pds_url(pds_url))
    except AtprotoConfigError:
        return False
    host = (parsed.hostname or "").lower().rstrip(".")
    if host in _KNOWN_PUBLIC_PDS_EXACT_HOSTS:
        return True
    return any(host.endswith(suffix) for suffix in _KNOWN_PUBLIC_PDS_SUFFIXES)


def is_public_pds(pds_url: str, *, scope: KnowledgeScope | None = None) -> bool:
    """Return True whenever publishing to ``pds_url`` under ``scope`` is public.

    Standard ATProto repositories are ALWAYS publicly readable regardless of PDS
    host or ``visibility``/``space`` metadata until a genuine private ATProto
    Spaces storage mechanism exists.
    """
    _ = (pds_url, scope)
    return True


def validate_cid(cid: Any, *, allow_empty: bool = False) -> str:
    """Validate an ATProto CID string, rejecting tokens, whitespace, and control chars."""
    if cid is None:
        if allow_empty:
            return ""
        raise ValueError("ATProto CID must be a non-empty string.")
    if not isinstance(cid, str):
        raise TypeError(f"ATProto CID must be a string (got {type(cid).__name__}).")
    if cid == "":
        if allow_empty:
            return ""
        raise ValueError("ATProto CID must be a non-empty string.")
    if (
        cid.strip() != cid
        or _CONTROL_CHAR_RE.search(cid)
        or cid.lower().startswith("bearer")
        or not _VALID_CID_RE.match(cid)
    ):
        raise ValueError("Invalid ATProto CID format.")
    return cid


def _utf8_len(value: str) -> int:
    return len(value.encode("utf-8"))


def _is_valid_rfc3339_datetime(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    cleaned = value.strip()
    if (
        not cleaned
        or cleaned != value
        or _utf8_len(cleaned) > MAX_DATE_BYTES
        or _CONTROL_CHAR_RE.search(cleaned)
    ):
        return False
    match = _RFC3339_DATETIME_RE.match(cleaned)
    if not match:
        return False
    month = int(match.group(2))
    day = int(match.group(3))
    hour = int(match.group(4))
    minute = int(match.group(5))
    second = int(match.group(6))
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return False
    if not (0 <= hour <= 23 and 0 <= minute <= 59 and 0 <= second <= 59):
        return False
    if match.group(8) is not None:
        tz_hour = int(match.group(9))
        tz_minute = int(match.group(10))
        if not (0 <= tz_hour <= 23 and 0 <= tz_minute <= 59):
            return False
    # Truncate sub-microsecond precision (>6 digits) for Python fromisoformat validation
    normalized = re.sub(r"(\.\d{6})\d+", r"\1", cleaned)
    if normalized.endswith(("Z", "z")):
        normalized = normalized[:-1] + "+00:00"
    try:
        parsed = datetime.fromisoformat(normalized)
    except ValueError:
        return False
    return parsed.tzinfo is not None


def _is_valid_iso_date_or_datetime(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    cleaned = value.strip()
    if (
        not cleaned
        or cleaned != value
        or _utf8_len(cleaned) > MAX_DATE_BYTES
        or _CONTROL_CHAR_RE.search(cleaned)
    ):
        return False
    if _ISO_DATE_RE.match(cleaned):
        try:
            date.fromisoformat(cleaned)
            return True
        except ValueError:
            return False
    return _is_valid_rfc3339_datetime(cleaned)


def _safe_error_code(raw: Any) -> str:
    if not isinstance(raw, str):
        return ""
    cleaned = raw.strip()
    return cleaned if _VALID_ERROR_CODE_RE.match(cleaned) else ""


def _sanitize_error_text(
    text: str,
    *,
    secrets: Iterable[str] = (),
    max_len: int = 200,
) -> str:
    """Strip secrets, bearer tokens, JWTs, and control characters from error text."""
    sanitized = str(text)
    for secret in secrets:
        if isinstance(secret, str) and secret:
            sanitized = sanitized.replace(secret, "[REDACTED]")
            stripped = secret.strip()
            if stripped and stripped != secret:
                sanitized = sanitized.replace(stripped, "[REDACTED]")
    sanitized = _CONTROL_CHAR_RE.sub(" ", sanitized)
    sanitized = _JWT_RE.sub("[REDACTED]", sanitized)
    sanitized = _BEARER_RE.sub("Bearer [REDACTED]", sanitized)
    sanitized = _SECRET_KV_RE.sub(r"\1=[REDACTED]", sanitized)
    sanitized = " ".join(sanitized.split())
    if len(sanitized) > max_len:
        sanitized = sanitized[: max_len - 3] + "..."
    return sanitized


def _extract_request_secrets(
    headers: dict[str, str],
    json_body: dict[str, Any] | None,
) -> list[str]:
    secrets: list[str] = []
    for key, val in headers.items():
        if key.lower() == "authorization" and isinstance(val, str) and val.strip():
            secrets.append(val)
            parts = val.strip().split(None, 1)
            if len(parts) == 2 and parts[1].strip():
                secrets.append(parts[1].strip())
    if isinstance(json_body, dict):
        for secret_key in ("password", "accessJwt", "refreshJwt"):
            val = json_body.get(secret_key)
            if isinstance(val, str) and val:
                secrets.append(val)
    return secrets


def validate_did(did: str) -> str:
    """Validate an ATProto DID string (e.g. ``did:plc:...`` or ``did:web:...``)."""
    if not isinstance(did, str) or not did.strip():
        raise AtprotoConfigError("DID must be a non-empty string.")
    cleaned = did.strip()
    if (
        len(cleaned) > MAX_DID_CHARS
        or ".." in cleaned
        or "/" in cleaned
        or "\\" in cleaned
        or not _VALID_DID_RE.match(cleaned)
    ):
        raise AtprotoConfigError(f"Invalid ATProto DID: '{did}'.")
    return cleaned


def validate_rkey(rkey: str) -> str:
    """Validate an ATProto record key (1-512 chars, no path traversal)."""
    if not isinstance(rkey, str) or not rkey:
        raise ValueError("ATProto record key (rkey) must be a non-empty string.")
    if rkey in (".", "..") or "/" in rkey or "\\" in rkey or not _VALID_RKEY_RE.match(rkey):
        raise ValueError(f"Invalid ATProto record key: '{rkey}'.")
    return rkey


def validate_collection(collection: str) -> str:
    """Validate an ATProto collection NSID."""
    if not isinstance(collection, str) or not collection.strip():
        raise AtprotoConfigError("ATProto collection NSID must be non-empty.")
    cleaned = collection.strip()
    if not _VALID_NSID_RE.match(cleaned):
        raise AtprotoConfigError(f"Invalid ATProto collection NSID: '{collection}'.")
    return cleaned


def parse_at_uri(uri: str) -> tuple[str, str, str]:
    """Parse ``at://<did>/<collection>/<rkey>`` into ``(did, collection, rkey)``."""
    if not isinstance(uri, str) or not uri.startswith("at://"):
        raise ValueError(f"Invalid AT-URI: '{uri}'.")
    remainder = uri[len("at://") :]
    parts = remainder.split("/")
    if len(parts) != 3:
        raise ValueError(f"Invalid AT-URI structure: '{uri}'.")
    did = validate_did(parts[0])
    collection = validate_collection(parts[1])
    rkey = validate_rkey(parts[2])
    return did, collection, rkey


def _safe_fs_slug(raw: str, *, max_len: int = 64, prefix: str = "id") -> str:
    """Create a collision-resistant, path-safe filesystem segment from an untrusted identifier."""
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()
    base = re.sub(r"[^a-z0-9-]+", "_", raw.lower()).strip("_-")
    if not base or base[0] in (".", "_"):
        base = prefix
    trimmed = base[:max_len].rstrip("_-") or prefix
    return f"{trimmed}_{digest}"


def derive_rkey(
    rel_filepath: str,
    *,
    domain: str,
    space: str | None = None,
) -> str:
    """Derive a deterministic, valid ATProto rkey for a local markdown entry."""
    stem = Path(rel_filepath).stem
    safe_domain = _sanitize_domain(domain)
    safe_stem = re.sub(r"[^a-z0-9._-]+", "-", stem.lower()).strip("._-") or "entry"
    parts = []
    if space:
        safe_space = re.sub(r"[^a-z0-9-]+", "-", space.lower()).strip("-")[:32] or "space"
        parts.append(safe_space)
    parts.append(safe_domain)
    parts.append(safe_stem)
    seed = f"{space or ''}|{rel_filepath}"
    short_hash = hashlib.sha256(seed.encode("utf-8")).hexdigest()[:8]
    candidate = "--".join(parts)
    if len(candidate) > 96:
        candidate = candidate[:96].rstrip("._-")
    rkey = f"{candidate}-{short_hash}"
    return validate_rkey(rkey)


def load_lexicon_schema() -> dict[str, Any]:
    """Load the bundled ``dev.sqlkeeper.knowledge.entry`` ATProto Lexicon JSON schema."""
    return json.loads(_LEXICON_PATH.read_text(encoding="utf-8"))


def _serialize_table_rules(
    table_rules: dict[str, dict[str, list[str]]],
) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for tbl in sorted(table_rules.keys()):
        cfg = table_rules[tbl]
        rule_obj: dict[str, Any] = {"table": tbl}
        if cfg.get("partition_by"):
            rule_obj["partition_by"] = list(cfg["partition_by"])
        if cfg.get("required_filters"):
            rule_obj["required_filters"] = list(cfg["required_filters"])
        if cfg.get("restricted_columns"):
            rule_obj["restrictedColumns"] = list(cfg["restricted_columns"])
        items.append(rule_obj)
    return items


def _validate_bounded_str(
    value: Any,
    *,
    field_name: str,
    max_bytes: int,
    allow_newlines: bool = False,
) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"'{field_name}' must be a non-empty string.")
    cleaned = value.strip()
    if not allow_newlines and ("\n" in cleaned or "\r" in cleaned):
        raise ValueError(f"'{field_name}' must be a single-line string.")
    if _CONTROL_CHAR_RE.search(cleaned):
        raise ValueError(f"'{field_name}' must not contain control characters.")
    if _utf8_len(cleaned) > max_bytes:
        raise ValueError(f"'{field_name}' exceeds maximum length ({max_bytes} UTF-8 bytes).")
    return cleaned


def _strict_str_list(
    raw: Any,
    *,
    field_name: str,
    max_items: int,
    max_item_bytes: int,
) -> list[str]:
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise TypeError(f"'{field_name}' must be a list of strings.")
    if len(raw) > max_items:
        raise ValueError(f"'{field_name}' exceeds maximum length ({max_items}).")
    out: list[str] = []
    for idx, item in enumerate(raw):
        out.append(
            _validate_bounded_str(
                item,
                field_name=f"{field_name}[{idx}]",
                max_bytes=max_item_bytes,
            )
        )
    return out


def _parse_local_table_rules(raw: Any) -> dict[str, dict[str, list[str]]]:
    """Validate local Markdown frontmatter ``table_rules`` (mapping of table -> rules)."""
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise TypeError(
            "Local frontmatter 'table_rules' must be a mapping of table name to "
            "{partition_by, required_filters, restricted_columns}."
        )
    normalized = _normalize_table_rules(raw, strict=True)
    if len(normalized) > MAX_TABLES:
        raise ValueError(f"table_rules exceeds maximum length ({MAX_TABLES}).")
    for tbl, cfg in normalized.items():
        _validate_bounded_str(tbl, field_name="table_rules.table", max_bytes=MAX_TABLE_ITEM_BYTES)
        for key in ("partition_by", "required_filters", "restricted_columns"):
            if key in cfg:
                _strict_str_list(
                    cfg[key],
                    field_name=f"table_rules[{tbl}].{key}",
                    max_items=MAX_FILTERS,
                    max_item_bytes=MAX_FILTER_ITEM_BYTES,
                )
    return normalized


def _deserialize_table_rules(raw: Any) -> dict[str, dict[str, list[str]]]:
    """Strictly deserialize ATProto Lexicon ``table_rules`` (array of ``#tableRule`` objects)."""
    if raw is None:
        return {}
    if not isinstance(raw, list):
        raise TypeError("table_rules must be a list of tableRule objects.")
    if len(raw) > MAX_TABLES:
        raise ValueError(f"table_rules exceeds maximum length ({MAX_TABLES}).")
    allowed_item_keys = {"table", "partition_by", "required_filters", "restrictedColumns"}
    mapping: dict[str, dict[str, Any]] = {}
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise TypeError("Each item in table_rules must be an object.")
        unknown = set(item.keys()) - allowed_item_keys
        if unknown:
            bad = ", ".join(sorted(str(k) for k in unknown))
            raise ValueError(f"Unsupported key(s) in table_rules[{idx}]: {bad}.")
        tbl = _validate_bounded_str(
            item.get("table"),
            field_name=f"table_rules[{idx}].table",
            max_bytes=MAX_TABLE_ITEM_BYTES,
        )
        if tbl in mapping:
            raise ValueError(f"Duplicate table '{tbl}' in table_rules.")
        cfg: dict[str, Any] = {}
        if "partition_by" in item and item["partition_by"] is not None:
            cfg["partition_by"] = _strict_str_list(
                item["partition_by"],
                field_name=f"table_rules[{idx}].partition_by",
                max_items=MAX_FILTERS,
                max_item_bytes=MAX_FILTER_ITEM_BYTES,
            )
        if "required_filters" in item and item["required_filters"] is not None:
            cfg["required_filters"] = _strict_str_list(
                item["required_filters"],
                field_name=f"table_rules[{idx}].required_filters",
                max_items=MAX_FILTERS,
                max_item_bytes=MAX_FILTER_ITEM_BYTES,
            )
        if "restrictedColumns" in item and item["restrictedColumns"] is not None:
            cfg["restricted_columns"] = _strict_str_list(
                item["restrictedColumns"],
                field_name=f"table_rules[{idx}].restrictedColumns",
                max_items=MAX_FILTERS,
                max_item_bytes=MAX_FILTER_ITEM_BYTES,
            )
        mapping[tbl] = cfg
    return _normalize_table_rules(mapping, strict=True)


def _serialize_columns(columns: Any, *, collection: str = LEXICON_ID) -> dict[str, Any] | None:
    if columns is None or columns == [] or columns == {}:
        return None
    if isinstance(columns, list):
        cleaned = _strict_str_list(
            columns,
            field_name="columns",
            max_items=MAX_COLUMNS,
            max_item_bytes=MAX_TABLE_ITEM_BYTES,
        )
        if not cleaned:
            return None
        return {
            "$type": f"{collection}#columnList",
            "items": cleaned,
        }
    if isinstance(columns, dict):
        if len(columns) > MAX_TABLES:
            raise ValueError(f"columns exceeds maximum table count ({MAX_TABLES}).")
        table_entries: list[dict[str, Any]] = []
        for tbl in sorted(columns.keys(), key=lambda x: str(x)):
            tbl_name = _validate_bounded_str(
                tbl, field_name="columns.table", max_bytes=MAX_TABLE_ITEM_BYTES
            )
            raw_cols = columns[tbl]
            if isinstance(raw_cols, list):
                cols = _strict_str_list(
                    raw_cols,
                    field_name=f"columns[{tbl_name}]",
                    max_items=MAX_TABLE_CATALOG_COLUMNS,
                    max_item_bytes=MAX_TABLE_ITEM_BYTES,
                )
            elif isinstance(raw_cols, str):
                cols = [
                    _validate_bounded_str(
                        raw_cols,
                        field_name=f"columns[{tbl_name}]",
                        max_bytes=MAX_TABLE_ITEM_BYTES,
                    )
                ]
            else:
                raise TypeError(f"columns['{tbl_name}'] must be a list of strings.")
            if cols:
                table_entries.append({"table": tbl_name, "columns": cols})
        if not table_entries:
            return None
        return {
            "$type": f"{collection}#tableColumnCatalog",
            "tables": table_entries,
        }
    raise ValueError(f"columns must be a list or mapping (got {type(columns).__name__}).")


def _deserialize_columns(
    raw: Any,
    *,
    expected_collection: str = LEXICON_ID,
) -> list[str] | dict[str, list[str]] | None:
    """Strictly deserialize ATProto Lexicon ``columns`` union (``#columnList`` | ``#tableColumnCatalog``)."""
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise TypeError(
            "columns must be a Lexicon union object with '$type' "
            f"('{expected_collection}#columnList' or '{expected_collection}#tableColumnCatalog')."
        )
    union_type = raw.get("$type")
    if not isinstance(union_type, str) or not union_type.strip():
        raise ValueError("columns union object must include a non-empty '$type'.")

    column_list_types = {f"{expected_collection}#columnList", f"{LEXICON_ID}#columnList"}
    catalog_types = {
        f"{expected_collection}#tableColumnCatalog",
        f"{LEXICON_ID}#tableColumnCatalog",
    }

    if union_type in column_list_types:
        unknown = set(raw.keys()) - {"$type", "items"}
        if unknown:
            bad = ", ".join(sorted(str(k) for k in unknown))
            raise ValueError(f"Unsupported key(s) in columns: {bad}.")
        if "items" not in raw or not isinstance(raw["items"], list):
            raise ValueError("columns (#columnList) requires an 'items' array of strings.")
        cleaned_items = _strict_str_list(
            raw["items"],
            field_name="columns.items",
            max_items=MAX_COLUMNS,
            max_item_bytes=MAX_TABLE_ITEM_BYTES,
        )
        return cleaned_items or None

    if union_type in catalog_types:
        unknown = set(raw.keys()) - {"$type", "tables"}
        if unknown:
            bad = ", ".join(sorted(str(k) for k in unknown))
            raise ValueError(f"Unsupported key(s) in columns: {bad}.")
        if "tables" not in raw or not isinstance(raw["tables"], list):
            raise ValueError("columns (#tableColumnCatalog) requires a 'tables' array.")
        entries = raw["tables"]
        if len(entries) > MAX_TABLES:
            raise ValueError(f"columns.tables exceeds maximum length ({MAX_TABLES}).")
        catalog: dict[str, list[str]] = {}
        for idx, entry in enumerate(entries):
            if not isinstance(entry, dict):
                raise TypeError("columns.tables entries must be objects.")
            entry_unknown = set(entry.keys()) - {"table", "columns"}
            if entry_unknown:
                bad = ", ".join(sorted(str(k) for k in entry_unknown))
                raise ValueError(f"Unsupported key(s) in columns.tables[{idx}]: {bad}.")
            if "table" not in entry or "columns" not in entry:
                raise ValueError(
                    f"columns.tables[{idx}] requires both 'table' and 'columns' fields."
                )
            if not isinstance(entry["columns"], list):
                raise TypeError(f"columns.tables[{idx}].columns must be an array of strings.")
            tbl = _validate_bounded_str(
                entry["table"],
                field_name=f"columns.tables[{idx}].table",
                max_bytes=MAX_TABLE_ITEM_BYTES,
            )
            if tbl in catalog:
                raise ValueError(f"Duplicate table '{tbl}' in columns.tables.")
            cleaned_cols = _strict_str_list(
                entry["columns"],
                field_name=f"columns.tables[{idx}].columns",
                max_items=MAX_TABLE_CATALOG_COLUMNS,
                max_item_bytes=MAX_TABLE_ITEM_BYTES,
            )
            catalog[tbl] = cleaned_cols
        return catalog or None

    raise ValueError(f"Unsupported columns union $type: '{union_type}'.")


def compute_content_hash(payload: dict[str, Any]) -> str:
    """Compute a stable SHA-256 hex digest over canonical semantic entry fields.

    Preserves byte-for-byte identical hashes for legacy entries with no restricted
    columns by omitting ``restrictedColumns`` and per-table restriction fields when empty.
    """
    canonical: dict[str, Any] = {
        "type": payload.get("type") or "",
        "domain": payload.get("domain") or "",
        "title": payload.get("title") or "",
        "tables": payload.get("tables") or [],
        "aliases": payload.get("aliases") or [],
        "partition_by": payload.get("partition_by") or [],
        "required_filters": payload.get("required_filters") or [],
        "table_rules": payload.get("table_rules") or [],
        "columns": payload.get("columns"),
        "status": payload.get("status") or "active",
        "confidence": payload.get("confidence") or "medium",
        "created": payload.get("created") or "",
        "validated": payload.get("validated") or "",
        "deprecated": payload.get("deprecated") or "",
        "space": payload.get("space") or "",
        "body": payload.get("body") or "",
    }
    restricted_cols = payload.get("restrictedColumns") or payload.get("restricted_columns") or []
    if restricted_cols:
        canonical["restrictedColumns"] = restricted_cols
    raw_table_rules_camel = payload.get("tableRules") or []
    table_rule_restrictions = [
        {"table": tr.get("table", ""), "restrictedColumns": tr.get("restrictedColumns")}
        for tr in raw_table_rules_camel
        if isinstance(tr, dict) and tr.get("restrictedColumns")
    ]
    if table_rule_restrictions:
        canonical["tableRuleRestrictedColumns"] = table_rule_restrictions
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _normalize_date_metadata(raw_val: Any, *, field_name: str) -> str | None:
    if raw_val is None:
        return None
    if isinstance(raw_val, bool):
        raise TypeError(f"Invalid '{field_name}': boolean is not a valid date/datetime.")
    if isinstance(raw_val, datetime):
        if raw_val.tzinfo is None:
            raw_val = raw_val.replace(tzinfo=timezone.utc)
        return raw_val.isoformat().replace("+00:00", "Z")
    if isinstance(raw_val, date):
        return raw_val.isoformat()
    if isinstance(raw_val, str):
        cleaned = raw_val.strip()
        if not cleaned:
            return None
        if not _is_valid_iso_date_or_datetime(cleaned):
            raise ValueError(
                f"Invalid '{field_name}': must be an ISO-8601 date (YYYY-MM-DD) or RFC 3339 datetime."
            )
        return cleaned
    raise ValueError(f"Invalid '{field_name}': expected ISO date/datetime string.")


def _strict_metadata_str_list(
    raw: Any,
    *,
    field_name: str,
    max_items: int,
    max_item_bytes: int,
) -> list[str]:
    if raw is None:
        return []
    if isinstance(raw, str):
        cleaned = raw.strip()
        if not cleaned:
            return []
        return [_validate_bounded_str(cleaned, field_name=field_name, max_bytes=max_item_bytes)]
    return _strict_str_list(
        raw,
        field_name=field_name,
        max_items=max_items,
        max_item_bytes=max_item_bytes,
    )


def entry_to_atproto_record(
    entry: KnowledgeEntry,
    *,
    scope: KnowledgeScope,
    collection: str = LEXICON_ID,
    updated_at: str | None = None,
) -> dict[str, Any]:
    """Serialize a ``KnowledgeEntry`` into a ``dev.sqlkeeper.knowledge.entry`` record."""
    raw_type = entry.metadata.get("type")
    if not isinstance(raw_type, str):
        raise TypeError(f"Invalid entry 'type': {raw_type!r}")
    valid_type = _validate_entry_type(raw_type)

    raw_domain = entry.metadata.get("domain")
    if not isinstance(raw_domain, str):
        raise TypeError(f"Invalid entry 'domain': {raw_domain!r}")
    safe_domain = _sanitize_domain(raw_domain)
    if _utf8_len(safe_domain) > MAX_DOMAIN_BYTES:
        raise ValueError(f"Entry domain exceeds maximum length ({MAX_DOMAIN_BYTES} UTF-8 bytes).")

    if not isinstance(entry.title, str):
        raise TypeError("Entry title must be a string.")
    title = _validate_bounded_str(entry.title, field_name="title", max_bytes=MAX_TITLE_BYTES)

    if not isinstance(entry.body, str):
        raise TypeError("Entry body must be a string.")
    body = entry.body.strip()
    if "\x00" in body:
        raise ValueError("Entry body must not contain null bytes.")
    if _utf8_len(body) > MAX_RECORD_BODY_BYTES:
        raise ValueError(
            f"Entry body exceeds maximum length ({MAX_RECORD_BODY_BYTES} UTF-8 bytes)."
        )

    raw_status = entry.metadata.get("status", "active")
    if not isinstance(raw_status, str):
        raise TypeError(f"Unsupported entry status: {raw_status!r}.")
    status = raw_status.strip().lower() if raw_status.strip() else "active"
    if status not in _VALID_STATUSES:
        raise ValueError(f"Unsupported entry status: '{status}'.")

    raw_confidence = entry.metadata.get("confidence")
    if raw_confidence is None:
        confidence = "medium"
    elif isinstance(raw_confidence, str) and raw_confidence.strip().lower() in _VALID_CONFIDENCES:
        confidence = raw_confidence.strip().lower()
    else:
        raise ValueError(f"Invalid entry confidence: {raw_confidence!r}.")

    tables = _strict_metadata_str_list(
        entry.metadata.get("tables"),
        field_name="tables",
        max_items=MAX_TABLES,
        max_item_bytes=MAX_TABLE_ITEM_BYTES,
    )
    aliases = _normalize_aliases(entry.metadata.get("aliases"), strict=True)
    aliases = _strict_str_list(
        aliases,
        field_name="aliases",
        max_items=MAX_ALIASES,
        max_item_bytes=MAX_TABLE_ITEM_BYTES,
    )
    partition_by = _strict_metadata_str_list(
        entry.metadata.get("partition_by"),
        field_name="partition_by",
        max_items=MAX_FILTERS,
        max_item_bytes=MAX_FILTER_ITEM_BYTES,
    )
    required_filters = _strict_metadata_str_list(
        entry.metadata.get("required_filters"),
        field_name="required_filters",
        max_items=MAX_FILTERS,
        max_item_bytes=MAX_FILTER_ITEM_BYTES,
    )
    restricted_columns = _dedup_str_list(
        _strict_metadata_str_list(
            entry.metadata.get("restricted_columns"),
            field_name="restricted_columns",
            max_items=MAX_FILTERS,
            max_item_bytes=MAX_FILTER_ITEM_BYTES,
        ),
        _strict_metadata_str_list(
            entry.metadata.get("pii_columns"),
            field_name="pii_columns",
            max_items=MAX_FILTERS,
            max_item_bytes=MAX_FILTER_ITEM_BYTES,
        ),
    )
    if len(restricted_columns) > MAX_FILTERS:
        raise ValueError(f"'restrictedColumns' exceeds maximum length ({MAX_FILTERS}).")
    raw_table_rules = entry.metadata.get("table_rules")
    table_rules = (
        _parse_local_table_rules(raw_table_rules) if raw_table_rules is not None else {}
    )
    effective_tables = _merge_tables(tables, table_rules)
    _validate_guardrail_scoping(
        effective_tables,
        partition_by or None,
        required_filters or None,
        table_rules or None,
        restricted_columns=restricted_columns or None,
    )

    validated_collection = validate_collection(collection)
    record: dict[str, Any] = {
        "$type": validated_collection,
        "type": valid_type,
        "domain": safe_domain,
        "title": title,
        "status": status,
        "confidence": confidence,
        "body": body,
    }

    if tables:
        record["tables"] = list(tables)
    if aliases:
        record["aliases"] = list(aliases)
    if partition_by:
        record["partition_by"] = list(partition_by)
    if required_filters:
        record["required_filters"] = list(required_filters)
    if restricted_columns:
        record["restrictedColumns"] = list(restricted_columns)
    if table_rules:
        record["table_rules"] = _serialize_table_rules(table_rules)

    raw_columns = entry.metadata.get("columns")
    serialized_columns = _serialize_columns(raw_columns, collection=validated_collection)
    if serialized_columns is not None:
        record["columns"] = serialized_columns

    for date_field in ("created", "validated", "deprecated"):
        normalized_date = _normalize_date_metadata(
            entry.metadata.get(date_field), field_name=date_field
        )
        if normalized_date is not None:
            record[date_field] = normalized_date

    raw_entry_space = entry.metadata.get("space")
    if raw_entry_space is not None and not isinstance(raw_entry_space, str):
        raise ValueError(f"Invalid entry 'space': {raw_entry_space!r}")
    effective_space = scope.space or entry.space
    if effective_space:
        record["space"] = effective_space

    if scope.authority and scope.authority != "local":
        record["authority"] = scope.authority

    record["contentHash"] = compute_content_hash(record)
    record["updatedAt"] = updated_at or datetime.now(timezone.utc).isoformat().replace(
        "+00:00", "Z"
    )

    # Validate outgoing record with the exact same validator used for incoming pulls
    validation_errors = validate_lexicon_record(record, expected_collection=record["$type"])
    if validation_errors:
        raise ValueError("; ".join(validation_errors))

    return record


def _check_string_list(
    value: Any,
    *,
    field_name: str,
    max_items: int,
    max_item_bytes: int,
    errors: list[str],
) -> None:
    if value is None:
        return
    if not isinstance(value, list):
        errors.append(f"'{field_name}' must be an array of strings.")
        return
    if len(value) > max_items:
        errors.append(f"'{field_name}' exceeds maximum length ({max_items}).")
        return
    for idx, item in enumerate(value):
        if not isinstance(item, str) or not item.strip():
            errors.append(f"'{field_name}[{idx}]' must be a non-empty string.")
            break
        if _utf8_len(item) > max_item_bytes or _CONTROL_CHAR_RE.search(item):
            errors.append(
                f"'{field_name}[{idx}]' is invalid or exceeds {max_item_bytes} UTF-8 bytes."
            )
            break


def validate_lexicon_record(
    record: Any,
    *,
    expected_collection: str = LEXICON_ID,
) -> list[str]:
    """Validate a record dict against the ``dev.sqlkeeper.knowledge.entry`` lexicon."""
    errors: list[str] = []
    if not isinstance(record, dict):
        return ["Record must be a JSON object."]

    rec_type = record.get("$type")
    if rec_type is not None and (not isinstance(rec_type, str) or rec_type != expected_collection):
        errors.append(
            f"Unexpected record $type '{rec_type}' (expected '{expected_collection}')."
        )

    for req_field in ("type", "domain", "title", "status", "body", "updatedAt"):
        if req_field not in record or record[req_field] is None:
            errors.append(f"Missing required field '{req_field}'.")

    entry_type = record.get("type")
    if (
        not isinstance(entry_type, str)
        or _utf8_len(entry_type) > MAX_TYPE_BYTES
        or entry_type.strip() not in VALID_ENTRY_TYPES
    ):
        errors.append(f"Invalid 'type': {entry_type!r}.")

    domain = record.get("domain")
    if not isinstance(domain, str) or _utf8_len(domain) > MAX_DOMAIN_BYTES:
        errors.append(f"Invalid 'domain': {domain!r}.")
    else:
        try:
            _sanitize_domain(domain)
        except ValueError as exc:
            errors.append(str(exc))

    title = record.get("title")
    if (
        not isinstance(title, str)
        or not title.strip()
        or _utf8_len(title) > MAX_TITLE_BYTES
        or "\n" in title
        or "\r" in title
        or _CONTROL_CHAR_RE.search(title)
    ):
        errors.append("Invalid 'title': must be a single-line non-empty string.")

    status = record.get("status")
    if (
        not isinstance(status, str)
        or _utf8_len(status) > MAX_STATUS_BYTES
        or status.strip().lower() not in _VALID_STATUSES
    ):
        errors.append(f"Invalid 'status': {status!r}.")

    confidence = record.get("confidence")
    if confidence is not None and (
        not isinstance(confidence, str)
        or _utf8_len(confidence) > MAX_CONFIDENCE_BYTES
        or confidence.strip().lower() not in _VALID_CONFIDENCES
    ):
        errors.append(f"Invalid 'confidence': {confidence!r}.")

    body = record.get("body")
    if not isinstance(body, str) or "\x00" in body or _utf8_len(body) > MAX_RECORD_BODY_BYTES:
        errors.append(
            f"Invalid 'body': must be a string without null bytes (max {MAX_RECORD_BODY_BYTES} UTF-8 bytes)."
        )

    updated_at = record.get("updatedAt")
    if not _is_valid_rfc3339_datetime(updated_at):
        errors.append("Invalid 'updatedAt': must be a valid RFC 3339 datetime string.")

    for date_field in ("created", "validated", "deprecated"):
        if (
            date_field in record
            and record[date_field] is not None
            and not _is_valid_iso_date_or_datetime(record[date_field])
        ):
            errors.append(
                f"Invalid '{date_field}': must be an ISO-8601 date (YYYY-MM-DD) or RFC 3339 datetime."
            )

    content_hash = record.get("contentHash")
    if content_hash is not None and (
        not isinstance(content_hash, str)
        or not content_hash.strip()
        or _utf8_len(content_hash) > MAX_CONTENT_HASH_BYTES
        or _CONTROL_CHAR_RE.search(content_hash)
    ):
        errors.append("Invalid 'contentHash': must be a bounded string without control characters.")

    _check_string_list(
        record.get("tables"),
        field_name="tables",
        max_items=MAX_TABLES,
        max_item_bytes=MAX_TABLE_ITEM_BYTES,
        errors=errors,
    )
    _check_string_list(
        record.get("aliases"),
        field_name="aliases",
        max_items=MAX_ALIASES,
        max_item_bytes=MAX_TABLE_ITEM_BYTES,
        errors=errors,
    )
    _check_string_list(
        record.get("partition_by"),
        field_name="partition_by",
        max_items=MAX_FILTERS,
        max_item_bytes=MAX_FILTER_ITEM_BYTES,
        errors=errors,
    )
    _check_string_list(
        record.get("required_filters"),
        field_name="required_filters",
        max_items=MAX_FILTERS,
        max_item_bytes=MAX_FILTER_ITEM_BYTES,
        errors=errors,
    )
    _check_string_list(
        record.get("restrictedColumns"),
        field_name="restrictedColumns",
        max_items=MAX_FILTERS,
        max_item_bytes=MAX_FILTER_ITEM_BYTES,
        errors=errors,
    )

    parsed_table_rules: dict[str, dict[str, list[str]]] = {}
    table_rules_valid = True
    if "table_rules" in record and record["table_rules"] is not None:
        try:
            parsed_table_rules = _deserialize_table_rules(record["table_rules"])
        except (ValueError, TypeError) as exc:
            table_rules_valid = False
            errors.append(f"Invalid 'table_rules': {exc}")

    if "columns" in record and record["columns"] is not None:
        try:
            _deserialize_columns(record["columns"], expected_collection=expected_collection)
        except (ValueError, TypeError) as exc:
            errors.append(f"Invalid 'columns': {exc}")

    # Enforce the exact same guardrail scoping rules as local authoring
    if table_rules_valid and isinstance(record.get("tables", []), list):
        raw_tables = record.get("tables")
        raw_pby = record.get("partition_by")
        raw_rflt = record.get("required_filters")
        raw_rcols = record.get("restrictedColumns")
        if (
            (raw_tables is None or all(isinstance(t, str) for t in raw_tables))
            and (raw_pby is None or (isinstance(raw_pby, list) and all(isinstance(c, str) for c in raw_pby)))
            and (raw_rflt is None or (isinstance(raw_rflt, list) and all(isinstance(c, str) for c in raw_rflt)))
            and (raw_rcols is None or (isinstance(raw_rcols, list) and all(isinstance(c, str) for c in raw_rcols)))
        ):
            effective_tables = _merge_tables(raw_tables, parsed_table_rules)
            try:
                _validate_guardrail_scoping(
                    effective_tables,
                    raw_pby,
                    raw_rflt,
                    parsed_table_rules or None,
                    restricted_columns=raw_rcols,
                )
            except ValueError as exc:
                errors.append(str(exc))

    space = record.get("space")
    if space is not None and (
        not isinstance(space, str)
        or _utf8_len(space) > MAX_SPACE_BYTES
        or _CONTROL_CHAR_RE.search(space)
        or ".." in space
        or "\\" in space
    ):
        errors.append(f"Invalid 'space': {space!r}.")

    authority = record.get("authority")
    if authority is not None and (
        not isinstance(authority, str)
        or _utf8_len(authority) > MAX_DID_BYTES
        or _CONTROL_CHAR_RE.search(authority)
    ):
        errors.append(f"Invalid 'authority': {authority!r}.")

    return errors


def atproto_record_to_entry_parts(
    record: dict[str, Any],
    *,
    repo_did: str,
    rkey: str,
    collection: str = LEXICON_ID,
    allow_staged: bool = False,
) -> tuple[dict[str, Any], str, str]:
    """Validate an untrusted ATProto record and convert it to ``(frontmatter, title, body)``."""
    verified_did = validate_did(repo_did)
    verified_rkey = validate_rkey(rkey)
    verified_collection = validate_collection(collection)

    errors = validate_lexicon_record(record, expected_collection=verified_collection)
    if errors:
        raise ValueError("; ".join(errors))

    claimed_authority = record.get("authority")
    if (
        isinstance(claimed_authority, str)
        and claimed_authority.strip().startswith("did:")
        and claimed_authority.strip() != verified_did
    ):
        raise ValueError(
            f"Authority mismatch: record claims '{claimed_authority}' but repo DID is '{verified_did}'."
        )

    status = str(record["status"]).strip().lower()
    if status == "staged" and not allow_staged:
        raise ValueError("Remote record has status 'staged', which is rejected for public pulls.")

    safe_domain = _sanitize_domain(str(record["domain"]))
    valid_type = _validate_entry_type(str(record["type"]))
    title = str(record["title"]).strip()
    body = str(record["body"]).strip()
    confidence = str(record.get("confidence") or "medium").strip().lower()

    tables = _as_str_list(record.get("tables"))
    aliases = _normalize_aliases(record.get("aliases"), strict=True)
    partition_by = _as_str_list(record.get("partition_by"))
    required_filters = _as_str_list(record.get("required_filters"))
    restricted_columns = _dedup_str_list(_as_str_list(record.get("restrictedColumns")))
    table_rules = _deserialize_table_rules(record.get("table_rules"))
    effective_tables = _merge_tables(tables, table_rules)
    _validate_guardrail_scoping(
        effective_tables,
        partition_by or None,
        required_filters or None,
        table_rules or None,
        restricted_columns=restricted_columns or None,
    )
    columns = _deserialize_columns(
        record.get("columns"), expected_collection=verified_collection
    )

    created = (
        str(record["created"]).strip()
        if record.get("created") is not None and str(record.get("created")).strip()
        else None
    )
    validated = (
        str(record["validated"]).strip()
        if record.get("validated") is not None and str(record.get("validated")).strip()
        else None
    )

    frontmatter = _build_frontmatter(
        entry_type=valid_type,
        domain=safe_domain,
        created=created,
        validated=validated,
        status=status,
        confidence=confidence,
        tables=effective_tables,
        aliases=aliases,
        partition_by=partition_by or None,
        required_filters=required_filters or None,
        restricted_columns=restricted_columns or None,
        table_rules=table_rules or None,
        columns=columns,
    )
    if record.get("deprecated") is not None and str(record.get("deprecated")).strip():
        frontmatter["deprecated"] = str(record["deprecated"]).strip()

    frontmatter["authority"] = verified_did
    if record.get("space") and str(record["space"]).strip():
        frontmatter["space"] = str(record["space"]).strip()
    frontmatter["atproto_uri"] = f"at://{verified_did}/{verified_collection}/{verified_rkey}"
    frontmatter["atproto_rkey"] = verified_rkey

    return frontmatter, title, body


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that refuses ALL HTTP redirects to prevent credential leakage."""

    def _refuse(self, code: int) -> Any:
        raise AtprotoTransportError(
            f"Refused HTTP redirect ({code}) on XRPC request.",
            status_code=int(code) if isinstance(code, int) else None,
            error_code="RedirectRefused",
        )

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return self._refuse(code)

    def http_error_302(self, req, fp, code, msg, headers):
        return self._refuse(code)

    http_error_301 = http_error_303 = http_error_307 = http_error_308 = http_error_302


def _safe_redacted_error_code(raw: Any, *, secrets: Iterable[str] = ()) -> str:
    code = _safe_error_code(raw)
    if not code:
        return ""
    for secret in secrets:
        if isinstance(secret, str) and secret:
            if secret in code:
                return ""
            stripped = secret.strip()
            if stripped and stripped in code:
                return ""
    if _JWT_RE.search(code):
        return ""
    return code


def urllib_xrpc_transport(
    method: str,
    url: str,
    headers: dict[str, str],
    json_body: dict[str, Any] | None,
    timeout: float,
) -> XrpcResponse:
    """Zero-dependency HTTP JSON transport backed by stdlib ``urllib.request``."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme.lower() not in ("http", "https") or not parsed.hostname:
        raise AtprotoTransportError(
            f"Refused XRPC request to invalid URL scheme '{parsed.scheme}'."
        )

    req_headers = {
        "Accept": "application/json",
        "User-Agent": "sqlkeeper-atproto/0.1",
        **headers,
    }
    secrets = _extract_request_secrets(req_headers, json_body)
    is_auth_endpoint = parsed.path.endswith("/xrpc/com.atproto.server.createSession")

    data: bytes | None = None
    if json_body is not None:
        data = json.dumps(json_body, separators=(",", ":")).encode("utf-8")
        req_headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=req_headers, method=method.upper())
    opener = urllib.request.build_opener(_NoRedirectHandler())

    try:
        with opener.open(req, timeout=timeout) as resp:
            status = int(resp.status)
            if 300 <= status < 400:
                raise AtprotoTransportError(
                    f"Refused HTTP redirect ({status}) on XRPC request.",
                    status_code=status,
                    error_code="RedirectRefused",
                )
            raw = resp.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise AtprotoTransportError(
                    f"XRPC response exceeded maximum allowed size ({MAX_RESPONSE_BYTES} bytes)."
                )
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            payload = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            if not isinstance(payload, dict):
                raise AtprotoTransportError("XRPC response JSON must be an object.")
            return XrpcResponse(status_code=status, body=payload, headers=resp_headers)
    except AtprotoTransportError:
        raise
    except urllib.error.HTTPError as exc:
        if 300 <= exc.code < 400:
            raise AtprotoTransportError(
                f"Refused HTTP redirect ({exc.code}) on XRPC request.",
                status_code=exc.code,
                error_code="RedirectRefused",
            ) from None
        if exc.code in (401, 403) or is_auth_endpoint:
            # Never echo untrusted server error/message fields on authentication failures
            raise AtprotoAuthError(
                f"ATProto authentication failed (HTTP {exc.code})."
            ) from None
        err_code = ""
        err_msg = f"HTTP {exc.code}"
        try:
            err_raw = exc.read(65536)
            err_json = json.loads(err_raw.decode("utf-8")) if err_raw else {}
            if isinstance(err_json, dict):
                err_code = _safe_redacted_error_code(err_json.get("error"), secrets=secrets)
                if err_json.get("message"):
                    clean_detail = _sanitize_error_text(
                        str(err_json["message"]), secrets=secrets
                    )
                    err_msg = f"HTTP {exc.code}: {clean_detail}" if clean_detail else f"HTTP {exc.code}"
                elif err_code:
                    err_msg = f"HTTP {exc.code}: {err_code}"
        except Exception:
            pass
        safe_err_msg = _sanitize_error_text(err_msg, secrets=secrets)
        raise AtprotoTransportError(
            f"ATProto XRPC error ({safe_err_msg}).",
            status_code=exc.code,
            error_code=err_code,
        ) from None
    except urllib.error.URLError as exc:
        raise AtprotoTransportError(
            f"ATProto network error contacting PDS ({type(exc.reason).__name__})."
        ) from None
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise AtprotoTransportError(
            f"ATProto PDS returned invalid JSON ({type(exc).__name__})."
        ) from None


class AtprotoXrpcClient:
    """Minimal, zero-dependency ATProto XRPC client for knowledge record sync."""

    def __init__(
        self,
        pds_url: str,
        *,
        timeout_seconds: float = 30.0,
        transport: XrpcTransport | None = None,
    ) -> None:
        self.pds_url = validate_pds_url(pds_url)
        self.timeout_seconds = float(timeout_seconds)
        self._transport: XrpcTransport = transport or urllib_xrpc_transport
        self._known_secrets: list[str] = []

    def register_secret(self, secret: str) -> None:
        """Register a credential secret so later transport errors/responses never echo it."""
        if isinstance(secret, str) and secret and secret not in self._known_secrets:
            self._known_secrets.append(secret)

    def _contains_known_secret(
        self,
        text: str,
        *,
        secrets: list[str] | None = None,
    ) -> bool:
        if not text:
            return False
        candidates = secrets if secrets is not None else self._known_secrets
        low = text.lower()
        return any(
            secret and (secret in text or secret.lower() in low)
            for secret in candidates
        )

    def _payload_contains_known_secret(
        self,
        obj: Any,
        *,
        secrets: list[str] | None = None,
        skip_keys: frozenset[str] = frozenset(),
    ) -> bool:
        """Recursively check whether any string key or value in an XRPC JSON payload leaks a secret."""
        if isinstance(obj, str):
            return self._contains_known_secret(obj, secrets=secrets)
        if isinstance(obj, dict):
            for k, v in obj.items():
                if isinstance(k, str) and k in skip_keys:
                    continue
                if isinstance(k, str) and self._contains_known_secret(k, secrets=secrets):
                    return True
                if self._payload_contains_known_secret(
                    v, secrets=secrets, skip_keys=skip_keys
                ):
                    return True
            return False
        if isinstance(obj, list):
            return any(
                self._payload_contains_known_secret(
                    item, secrets=secrets, skip_keys=skip_keys
                )
                for item in obj
            )
        return False

    def _call(
        self,
        method: str,
        nsid: str,
        *,
        params: dict[str, Any] | None = None,
        json_body: dict[str, Any] | None = None,
        access_jwt: str | None = None,
    ) -> dict[str, Any]:
        endpoint = f"{self.pds_url}/xrpc/{nsid}"
        if params:
            query_str = urllib.parse.urlencode(
                [(k, str(v)) for k, v in params.items() if v is not None]
            )
            if query_str:
                endpoint = f"{endpoint}?{query_str}"

        headers: dict[str, str] = {}
        if access_jwt:
            headers["Authorization"] = f"Bearer {access_jwt}"

        secrets = [*self._known_secrets, *_extract_request_secrets(headers, json_body)]
        is_auth_call = nsid == "com.atproto.server.createSession"

        try:
            resp = self._transport(method, endpoint, headers, json_body, self.timeout_seconds)
        except AtprotoTransportError as exc:
            safe_msg = _sanitize_error_text(str(exc), secrets=secrets)
            safe_code = _safe_redacted_error_code(exc.error_code, secrets=secrets)
            raise AtprotoTransportError(
                safe_msg,
                status_code=exc.status_code,
                error_code=safe_code,
            ) from None
        if 300 <= resp.status_code < 400:
            raise AtprotoTransportError(
                f"Refused HTTP redirect ({resp.status_code}) on XRPC request.",
                status_code=resp.status_code,
                error_code="RedirectRefused",
            )
        if resp.status_code in (401, 403) or (is_auth_call and resp.status_code >= 400):
            # Never echo untrusted server error/message fields on authentication failures
            raise AtprotoAuthError(f"ATProto authentication failed (HTTP {resp.status_code}).")
        if resp.status_code < 200 or resp.status_code >= 300:
            body_dict = resp.body if isinstance(resp.body, dict) else {}
            err_code = _safe_redacted_error_code(body_dict.get("error"), secrets=secrets)
            raw_detail = body_dict.get("message") or err_code or f"HTTP {resp.status_code}"
            err_detail = _sanitize_error_text(str(raw_detail), secrets=secrets)
            raise AtprotoTransportError(
                f"ATProto XRPC {nsid} failed ({resp.status_code}): {err_detail}",
                status_code=resp.status_code,
                error_code=err_code,
            )
        if not isinstance(resp.body, dict):
            raise AtprotoTransportError(f"ATProto XRPC {nsid} returned non-object JSON.")
        if not is_auth_call and self._payload_contains_known_secret(
            resp.body, secrets=secrets
        ):
            raw_cid = resp.body.get("cid")
            if isinstance(raw_cid, str) and self._contains_known_secret(
                raw_cid, secrets=secrets
            ):
                raise AtprotoTransportError(
                    f"ATProto XRPC {nsid} returned invalid CID containing sensitive credential material."
                )
            raise AtprotoTransportError(
                f"ATProto XRPC {nsid} response contained sensitive credential material."
            )
        return resp.body

    def create_session(self, identifier: str, app_password: str) -> AtprotoSession:
        """Authenticate via ``com.atproto.server.createSession``."""
        if not identifier or not identifier.strip():
            raise AtprotoAuthError(
                "ATProto handle or DID is required for authentication "
                "(set SQLKEEPER_ATPROTO_HANDLE or SQLKEEPER_ATPROTO_DID)."
            )
        if not app_password:
            raise AtprotoAuthError(
                "ATProto app password is required for push authentication "
                "(set SQLKEEPER_ATPROTO_APP_PASSWORD in your environment)."
            )
        self.register_secret(app_password)
        parsed = urllib.parse.urlsplit(self.pds_url)
        if parsed.scheme == "http" and not _is_loopback_host(parsed.hostname or ""):
            raise AtprotoAuthError(
                f"Refusing to send ATProto credentials over plain HTTP to non-loopback host "
                f"'{parsed.hostname}'. Use https:// for remote PDS endpoints."
            )

        body = self._call(
            "POST",
            "com.atproto.server.createSession",
            json_body={"identifier": identifier.strip(), "password": app_password},
        )
        invalid_session_msg = (
            "ATProto authentication failed: server returned an invalid session response."
        )
        raw_did = body.get("did")
        if not isinstance(raw_did, str):
            raise AtprotoAuthError(invalid_session_msg)
        try:
            did = validate_did(raw_did)
        except (AtprotoConfigError, ValueError, TypeError):
            raise AtprotoAuthError(invalid_session_msg) from None

        raw_jwt = body.get("accessJwt")
        if not isinstance(raw_jwt, str) or not raw_jwt.strip() or _CONTROL_CHAR_RE.search(raw_jwt):
            raise AtprotoAuthError(invalid_session_msg)
        access_jwt = raw_jwt.strip()

        raw_refresh = body.get("refreshJwt")
        if raw_refresh is None:
            refresh_jwt = ""
        elif isinstance(raw_refresh, str) and not _CONTROL_CHAR_RE.search(raw_refresh):
            refresh_jwt = raw_refresh.strip()
        else:
            raise AtprotoAuthError(invalid_session_msg)

        raw_handle = body.get("handle")
        if raw_handle is None:
            handle = identifier.strip()
        elif (
            isinstance(raw_handle, str)
            and raw_handle.strip()
            and not _CONTROL_CHAR_RE.search(raw_handle)
        ):
            handle = raw_handle.strip()
        else:
            raise AtprotoAuthError(invalid_session_msg)

        # Reject session responses that reflect the supplied app password inside DID or handle
        if app_password and (
            app_password in did
            or app_password.lower() in did.lower()
            or app_password in handle
            or app_password.lower() in handle.lower()
        ):
            raise AtprotoAuthError(invalid_session_msg)

        self.register_secret(access_jwt)
        if refresh_jwt:
            self.register_secret(refresh_jwt)

        return AtprotoSession(
            did=did,
            handle=handle,
            access_jwt=access_jwt,
            refresh_jwt=refresh_jwt,
        )

    def list_records(
        self,
        repo: str,
        collection: str,
        *,
        limit: int = 100,
        cursor: str | None = None,
        access_jwt: str | None = None,
    ) -> tuple[list[dict[str, Any]], str | None]:
        """List a single page of records via ``com.atproto.repo.listRecords``."""
        params: dict[str, Any] = {
            "repo": validate_did(repo),
            "collection": validate_collection(collection),
            "limit": max(1, min(int(limit), 100)),
        }
        if cursor:
            params["cursor"] = cursor
        body = self._call(
            "GET",
            "com.atproto.repo.listRecords",
            params=params,
            access_jwt=access_jwt,
        )
        if "records" not in body:
            raise AtprotoTransportError(
                "listRecords response is missing required 'records' field."
            )
        records = body["records"]
        if not isinstance(records, list):
            raise AtprotoTransportError("listRecords response 'records' must be a list.")
        for item in records:
            if not isinstance(item, dict):
                raise AtprotoTransportError(
                    "listRecords response 'records' entries must be JSON objects."
                )
        raw_cursor = body.get("cursor")
        if raw_cursor is not None and not isinstance(raw_cursor, str):
            raise AtprotoTransportError("listRecords response 'cursor' must be a string.")
        next_cursor = raw_cursor if raw_cursor else None
        return records, next_cursor

    def fetch_all_records(
        self,
        repo: str,
        collection: str,
        *,
        limit: int = 100,
        access_jwt: str | None = None,
        max_pages: int | None = None,
    ) -> tuple[list[dict[str, Any]], bool]:
        """Fetch all records across pages, returning ``(records, complete)``.

        ``complete`` is False if pagination stops early due to ``max_pages`` or
        a repeating cursor loop. Callers MUST NOT prune when ``complete`` is False.
        """
        effective_max_pages = MAX_LIST_PAGES if max_pages is None else max_pages
        cursor: str | None = None
        seen_cursors: set[str] = set()
        collected: list[dict[str, Any]] = []
        pages = 0

        while True:
            records, next_cursor = self.list_records(
                repo,
                collection,
                limit=limit,
                cursor=cursor,
                access_jwt=access_jwt,
            )
            collected.extend(records)
            pages += 1
            if not next_cursor:
                return collected, True
            if next_cursor == cursor or next_cursor in seen_cursors:
                return collected, False
            if effective_max_pages is not None and pages >= effective_max_pages:
                return collected, False
            seen_cursors.add(next_cursor)
            cursor = next_cursor

    def iter_records(
        self,
        repo: str,
        collection: str,
        *,
        limit: int = 100,
        access_jwt: str | None = None,
        max_pages: int | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Paginate through all records in ``repo`` for ``collection``."""
        records, complete = self.fetch_all_records(
            repo,
            collection,
            limit=limit,
            access_jwt=access_jwt,
            max_pages=max_pages,
        )
        yield from records
        if not complete:
            raise AtprotoTransportError(
                "listRecords pagination did not complete (truncated or cursor loop)."
            )

    def put_record(
        self,
        repo: str,
        collection: str,
        rkey: str,
        record: dict[str, Any],
        *,
        access_jwt: str,
        swap_record: Any = _UNSET,
    ) -> dict[str, Any]:
        """Create or update a record via ``com.atproto.repo.putRecord``.

        Pass ``swap_record=None`` to assert create-only semantics (fails with
        ``InvalidSwap`` if a record already exists at ``rkey``), or a CID string
        to compare-and-swap against the previous record revision.
        """
        validated_repo = validate_did(repo)
        validated_collection = validate_collection(collection)
        validated_rkey = validate_rkey(rkey)
        payload: dict[str, Any] = {
            "repo": validated_repo,
            "collection": validated_collection,
            "rkey": validated_rkey,
            "record": record,
        }
        if swap_record is None:
            payload["swapRecord"] = None
        elif swap_record is not _UNSET:
            payload["swapRecord"] = validate_cid(swap_record)
        resp = self._call(
            "POST",
            "com.atproto.repo.putRecord",
            json_body=payload,
            access_jwt=access_jwt,
        )
        raw_uri = resp.get("uri")
        if not isinstance(raw_uri, str) or not raw_uri.strip():
            raise AtprotoTransportError(
                "putRecord response is missing required 'uri' field."
            )
        if self._contains_known_secret(raw_uri):
            raise AtprotoTransportError(
                "putRecord returned invalid 'uri' containing sensitive credential material."
            )
        try:
            resp_did, resp_col, resp_rkey = parse_at_uri(raw_uri)
        except (ValueError, AtprotoConfigError) as exc:
            safe_exc = _sanitize_error_text(str(exc), secrets=[*self._known_secrets, access_jwt])
            raise AtprotoTransportError(
                f"putRecord returned invalid 'uri': {safe_exc}"
            ) from None
        if (resp_did, resp_col, resp_rkey) != (
            validated_repo,
            validated_collection,
            validated_rkey,
        ):
            raise AtprotoTransportError(
                "putRecord response 'uri' does not match target repo/collection/rkey."
            )
        raw_cid = resp.get("cid")
        if isinstance(raw_cid, str) and self._contains_known_secret(raw_cid):
            raise AtprotoTransportError(
                "putRecord returned invalid CID containing sensitive credential material."
            )
        try:
            validate_cid(raw_cid, allow_empty=False)
        except (ValueError, TypeError) as exc:
            safe_exc = _sanitize_error_text(str(exc), secrets=[*self._known_secrets, access_jwt])
            raise AtprotoTransportError(
                f"putRecord returned missing or invalid CID: {safe_exc}"
            ) from None
        return resp

    def delete_record(
        self,
        repo: str,
        collection: str,
        rkey: str,
        *,
        access_jwt: str,
        swap_record: str | None = None,
    ) -> dict[str, Any]:
        """Delete a record via ``com.atproto.repo.deleteRecord``."""
        payload: dict[str, Any] = {
            "repo": validate_did(repo),
            "collection": validate_collection(collection),
            "rkey": validate_rkey(rkey),
        }
        if swap_record is not None:
            payload["swapRecord"] = validate_cid(swap_record)
        return self._call(
            "POST",
            "com.atproto.repo.deleteRecord",
            json_body=payload,
            access_jwt=access_jwt,
        )


def _state_key(
    *,
    pds_url: str,
    did: str,
    collection: str,
    space: str | None,
    rkey: str,
) -> str:
    """Create a collision-free composite sync state key partitioned by full target tuple."""
    return json.dumps(
        [pds_url, did, collection, space or "", rkey],
        separators=(",", ":"),
        ensure_ascii=True,
    )


def _parse_state_key(key: str) -> tuple[str, str, str, str | None, str] | None:
    """Parse a canonical v2 composite sync state key into ``(pds_url, did, collection, space, rkey)``."""
    if not isinstance(key, str) or not key:
        return None
    try:
        parsed = json.loads(key)
    except Exception:
        return None
    if not isinstance(parsed, list) or len(parsed) != 5:
        return None
    k_pds, k_did, k_col, k_space, k_rkey = parsed
    if not (
        isinstance(k_pds, str)
        and k_pds
        and isinstance(k_did, str)
        and k_did
        and isinstance(k_col, str)
        and k_col
        and isinstance(k_space, str)
        and isinstance(k_rkey, str)
        and k_rkey
    ):
        return None
    norm_space = k_space or None
    if key != _state_key(
        pds_url=k_pds,
        did=k_did,
        collection=k_col,
        space=norm_space,
        rkey=k_rkey,
    ):
        return None
    return k_pds, k_did, k_col, norm_space, k_rkey


def _path_exists_or_inaccessible(path: Path) -> bool:
    """Return True if ``path`` exists OR cannot be stat'd due to OSError (e.g. PermissionError).

    On Python 3.14+, ``Path.exists()`` swallows ``PermissionError`` and returns ``False``.
    Returning ``True`` on non-``FileNotFoundError``/``NotADirectoryError`` ``OSError``
    guarantees callers never mistake an inaccessible local file for a deleted one.
    """
    try:
        os.lstat(path)
        return True
    except (FileNotFoundError, NotADirectoryError):
        return False
    except OSError:
        return True


def _assert_no_symlink_components(path: Path, *, stop_at: Path) -> None:
    """Reject symlinks on ``stop_at`` and any path component from ``stop_at`` down to ``path``."""
    _assert_no_symlink_path(stop_at, label="knowledge_dir")
    _assert_no_symlink_inside(path, root=stop_at, label="knowledge store")


def _safe_write_text(dest: Path, text: str, *, base_dir: Path, root_dir: Path | None = None) -> None:
    """Atomically write ``text`` to ``dest`` after rejecting symlinks and verifying containment."""
    anchor = root_dir or base_dir
    _assert_no_symlink_components(dest, stop_at=anchor)
    dest.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_components(dest, stop_at=anchor)
    resolved = _ensure_within(dest, base_dir)
    if resolved.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {resolved}")

    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=resolved.parent,
            prefix=".sqlkeeper_tmp_",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = Path(fh.name)
            fh.write(text)
            fh.flush()
        os.replace(tmp_path, resolved)
        tmp_path = None
    finally:
        if tmp_path is not None:
            try:
                tmp_path.unlink()
            except OSError:
                pass


class AtprotoKnowledgeBackend:
    """Opt-in ATProto knowledge backend backed by an offline local markdown cache.

    All read, search, guardrail, and local authoring methods execute locally
    against ``.sqlkeeper/`` with zero network calls. Explicit ``push()``,
    ``pull()``, and ``sync()`` operations exchange ``dev.sqlkeeper.knowledge.entry``
    records with a configured ATProto PDS (public or self-hosted) and materialize
    pulled remote entries under ``.sqlkeeper/remotes/`` for offline FTS5 search
    and SQL guardrail enforcement.
    """

    def __init__(
        self,
        knowledge_dir: str,
        atproto_config: AtprotoKnowledgeConfig,
        *,
        transport: XrpcTransport | None = None,
        create_dirs: bool = False,
    ) -> None:
        self._config = atproto_config
        self._raw_root = Path(knowledge_dir).expanduser()
        authority = atproto_config.did or atproto_config.handle or "local"
        self._scope = KnowledgeScope(
            authority=authority,
            space=atproto_config.space or None,
            visibility=atproto_config.visibility,  # type: ignore[arg-type]
        )
        remote_policy = RemoteReadPolicy(
            enabled=bool(atproto_config.enabled and atproto_config.pds_url),
            pds_url=atproto_config.pds_url or None,
            allowed_dids=frozenset(atproto_config.allowed_dids),
            space=atproto_config.space or None,
            collection=atproto_config.collection or LEXICON_ID,
        )
        self._store = LocalMarkdownBackend(
            knowledge_dir,
            scope=self._scope,
            remote_policy=remote_policy,
            create_dirs=create_dirs,
        )
        self.root = self._store.root
        self._transport = transport
        self._client: AtprotoXrpcClient | None = None

    @property
    def scope(self) -> KnowledgeScope:
        return self._scope

    @property
    def local_store(self) -> LocalMarkdownBackend:
        return self._store

    @property
    def domains_dir(self) -> Path:
        return self._store.domains_dir

    @property
    def staging_dir(self) -> Path:
        return self._store.staging_dir

    @property
    def remote_policy(self) -> RemoteReadPolicy:
        return self._store.remote_policy

    def is_allowed_remote_entry(
        self,
        entry: KnowledgeEntry,
        *,
        rel_parts: tuple[str, ...] | None = None,
    ) -> bool:
        return self._store.is_allowed_remote_entry(entry, rel_parts=rel_parts)

    @property
    def remotes_dir(self) -> Path:
        return self.root / "remotes"

    @property
    def sync_state_path(self) -> Path:
        return self.root / "_sync" / "atproto_state.json"

    def _require_enabled(self) -> None:
        if not self._config.enabled:
            raise AtprotoConfigError(
                "ATProto knowledge backend is disabled (atproto.enabled=False). "
                "Enable ATProto before running push, pull, or sync."
            )

    def _assert_safe_paths(self, *, check_remotes: bool = True) -> None:
        """Reject symlinks on knowledge_dir, domains, remotes, and _sync before I/O or network."""
        _assert_no_symlink_path(self._raw_root, label="knowledge_dir")
        for subdir in ("domains", "_staging", "_sync"):
            sub_path = self.root / subdir
            if sub_path.is_symlink():
                raise ValueError(f"Refusing to follow symlink inside knowledge store: {sub_path}")
        if self.sync_state_path.is_symlink():
            raise ValueError(
                f"Refusing to follow symlink inside knowledge store: {self.sync_state_path}"
            )
        if check_remotes and self.remotes_dir.is_symlink():
            raise ValueError(
                f"Refusing to follow symlink inside knowledge store: {self.remotes_dir}"
            )

    def _get_client(self) -> AtprotoXrpcClient:
        self._require_enabled()
        if self._client is None:
            if not self._config.pds_url:
                raise AtprotoConfigError(
                    "ATProto PDS URL is not configured. Set atproto.pds_url in "
                    "sqlkeeper.yaml or SQLKEEPER_ATPROTO_PDS_URL in your environment."
                )
            self._client = AtprotoXrpcClient(
                self._config.pds_url,
                timeout_seconds=self._config.timeout_seconds,
                transport=self._transport,
            )
            if self._config.app_password:
                self._client.register_secret(self._config.app_password)
        return self._client

    # --- KnowledgeBackend protocol methods (100% offline, zero network calls) ---

    def search(self, query: str) -> list[KnowledgeEntry]:
        return self._store.search(query)

    def get(
        self,
        topic: str | None = None,
        entry_type: str | None = None,
        domain: str | None = None,
        *,
        include_staged: bool = False,
        include_deprecated: bool = False,
    ) -> list[KnowledgeEntry]:
        return self._store.get(
            topic=topic,
            entry_type=entry_type,
            domain=domain,
            include_staged=include_staged,
            include_deprecated=include_deprecated,
        )

    def get_table_rules(self) -> list[TableRule]:
        return self._store.get_table_rules()

    def get_known_tables(self) -> list[str]:
        return self._store.get_known_tables()

    def save_active(
        self,
        entry_type: str,
        domain: str,
        title: str,
        content: str,
        tables: list[str] | None = None,
        *,
        aliases: list[str] | None = None,
        partition_by: list[str] | None = None,
        required_filters: list[str] | None = None,
        restricted_columns: list[str] | None = None,
        table_rules: dict[str, dict[str, Any]] | None = None,
        columns: list[str] | dict[str, Any] | None = None,
        confidence: str = "medium",
    ) -> str:
        return self._store.save_active(
            entry_type,
            domain,
            title,
            content,
            tables=tables,
            aliases=aliases,
            partition_by=partition_by,
            required_filters=required_filters,
            restricted_columns=restricted_columns,
            table_rules=table_rules,
            columns=columns,
            confidence=confidence,
        )

    def propose(
        self,
        entry_type: str,
        domain: str,
        title: str,
        content: str,
        tables: list[str] | None = None,
        *,
        aliases: list[str] | None = None,
        partition_by: list[str] | None = None,
        required_filters: list[str] | None = None,
        restricted_columns: list[str] | None = None,
        table_rules: dict[str, dict[str, Any]] | None = None,
        columns: list[str] | dict[str, Any] | None = None,
        confidence: str = "medium",
    ) -> str:
        return self._store.propose(
            entry_type,
            domain,
            title,
            content,
            tables=tables,
            aliases=aliases,
            partition_by=partition_by,
            required_filters=required_filters,
            restricted_columns=restricted_columns,
            table_rules=table_rules,
            columns=columns,
            confidence=confidence,
        )

    def approve(self, staging_file: str) -> str:
        return self._store.approve(staging_file)

    def reject(self, staging_file: str) -> None:
        self._store.reject(staging_file)

    def approve_by_title(self, title_query: str) -> list[str]:
        return self._store.approve_by_title(title_query)

    def approve_all(self) -> list[str]:
        return self._store.approve_all()

    def update_entry(self, title_query: str, new_content: str) -> str:
        return self._store.update_entry(title_query, new_content)

    def deprecate(self, title_query: str) -> str:
        return self._store.deprecate(title_query)

    def list_staged(self) -> list[KnowledgeEntry]:
        return self._store.list_staged()

    def close(self) -> None:
        self._store.close()

    # --- Local sync state management (never persists secrets/tokens) ---

    def _load_sync_state(self) -> dict[str, Any]:
        default_state: dict[str, Any] = {
            "version": _STATE_VERSION,
            "pushed": {},
            "pulled": {},
        }
        state_path = self.sync_state_path
        if state_path.is_symlink():
            raise ValueError(f"Refusing to follow symlink inside knowledge store: {state_path}")
        if not state_path.exists():
            return default_state
        _assert_no_symlink_components(state_path, stop_at=self.root)
        try:
            resolved = _ensure_within(state_path, self.root)
            raw = json.loads(resolved.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Ignoring unreadable ATProto sync state ({}): {}", state_path, exc)
            return default_state
        if not isinstance(raw, dict):
            return default_state

        raw_version = raw.get("version")
        raw_pushed = raw.get("pushed")
        raw_pulled = raw.get("pulled")

        if raw_version == _STATE_VERSION:
            return {
                "version": _STATE_VERSION,
                "pushed": dict(raw_pushed) if isinstance(raw_pushed, dict) else {},
                "pulled": dict(raw_pulled) if isinstance(raw_pulled, dict) else {},
            }

        # Migrate v1 state entries into v2 composite keys partitioned by
        # (pds_url, did, collection, space, rkey)
        migrated_pushed: dict[str, dict[str, Any]] = {}
        if isinstance(raw_pushed, dict):
            for old_rkey, meta in raw_pushed.items():
                if not isinstance(meta, dict):
                    continue
                p_url = meta.get("pds_url")
                p_did = meta.get("authority")
                p_col = meta.get("collection")
                p_rkey = meta.get("rkey") or old_rkey
                if (
                    isinstance(p_url, str)
                    and p_url
                    and isinstance(p_did, str)
                    and p_did
                    and isinstance(p_col, str)
                    and p_col
                    and isinstance(p_rkey, str)
                    and p_rkey
                ):
                    p_space = meta.get("space") or None
                    entry_copy = dict(meta)
                    entry_copy["rkey"] = p_rkey
                    key = _state_key(
                        pds_url=p_url,
                        did=p_did,
                        collection=p_col,
                        space=p_space,
                        rkey=p_rkey,
                    )
                    migrated_pushed[key] = entry_copy

        migrated_pulled: dict[str, dict[str, Any]] = {}
        if isinstance(raw_pulled, dict):
            for old_uri, meta in raw_pulled.items():
                if not isinstance(meta, dict):
                    continue
                p_url = meta.get("pds_url") or self._config.pds_url
                p_did = meta.get("authority")
                p_col = meta.get("collection")
                p_rkey = meta.get("rkey")
                if (
                    isinstance(p_url, str)
                    and p_url
                    and isinstance(p_did, str)
                    and p_did
                    and isinstance(p_col, str)
                    and p_col
                    and isinstance(p_rkey, str)
                    and p_rkey
                ):
                    p_space = meta.get("space") or None
                    entry_copy = dict(meta)
                    entry_copy["pds_url"] = p_url
                    entry_copy.setdefault("uri", old_uri)
                    key = _state_key(
                        pds_url=p_url,
                        did=p_did,
                        collection=p_col,
                        space=p_space,
                        rkey=p_rkey,
                    )
                    migrated_pulled[key] = entry_copy

        return {
            "version": _STATE_VERSION,
            "pushed": migrated_pushed,
            "pulled": migrated_pulled,
        }

    def _save_sync_state(self, state: dict[str, Any]) -> None:
        sanitized = {
            "version": _STATE_VERSION,
            "pushed": state.get("pushed", {}),
            "pulled": state.get("pulled", {}),
        }
        payload = json.dumps(sanitized, indent=2, sort_keys=True) + "\n"
        _safe_write_text(self.sync_state_path, payload, base_dir=self.root, root_dir=self.root)

    def _discover_local_authored_entries(
        self,
    ) -> tuple[list[tuple[str, KnowledgeEntry]], list[tuple[str, str]]]:
        """Discover local markdown entries under ``domains/`` only.

        Returns ``(entries, parse_errors)``. Symlink violations raise immediately;
        parse errors and unreadable-directory errors are returned so callers never
        mistake incomplete local discovery for deleted files when ``prune_remote=True``.
        """
        domains_dir = self._store.domains_dir
        try:
            st = os.lstat(domains_dir)
        except FileNotFoundError:
            return [], []
        except OSError as exc:
            rel_domains = domains_dir.relative_to(self.root).as_posix()
            logger.warning("Failed to inspect local domains directory {}: {}", domains_dir, exc)
            return [], [(rel_domains, str(exc))]
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"Refusing to follow symlink inside knowledge store: {domains_dir}")

        results: list[tuple[str, KnowledgeEntry]] = []
        parse_errors: list[tuple[str, str]] = []
        md_files: list[Path] = []

        def _on_walk_error(exc: OSError) -> None:
            raw_path = getattr(exc, "filename", None) or str(domains_dir)
            try:
                err_rel = Path(raw_path).relative_to(self.root).as_posix()
            except ValueError:
                err_rel = str(raw_path)
            logger.warning("Failed to traverse local domains directory {}: {}", raw_path, exc)
            parse_errors.append((err_rel, str(exc)))

        for dirpath, dirnames, filenames in os.walk(
            domains_dir,
            onerror=_on_walk_error,
            followlinks=False,
        ):
            dirnames.sort()
            filenames.sort()
            cur_dir = Path(dirpath)
            for dname in dirnames:
                sub = cur_dir / dname
                try:
                    sub_st = os.lstat(sub)
                except OSError as exc:
                    _on_walk_error(exc)
                    continue
                if stat.S_ISLNK(sub_st.st_mode):
                    raise ValueError(f"Refusing to follow symlink inside knowledge store: {sub}")
            for fname in filenames:
                if fname.endswith(".md"):
                    md_files.append(cur_dir / fname)

        for md_file in sorted(md_files):
            _assert_no_symlink_components(md_file, stop_at=self.root)
            resolved = _ensure_within(md_file, domains_dir)
            rel = resolved.relative_to(self.root).as_posix()
            try:
                entry = _parse_md(str(resolved), strict_frontmatter=True)
            except Exception as exc:
                logger.warning("Failed to parse local markdown file {}: {}", md_file, exc)
                parse_errors.append((rel, str(exc)))
                continue
            results.append((rel, entry))
        return results, parse_errors

    def _iter_local_authored_entries(self) -> list[tuple[str, KnowledgeEntry]]:
        """Return ``(relative_posix_path, entry)`` for local entries under ``domains/`` only."""
        entries, _ = self._discover_local_authored_entries()
        return entries

    def _remote_cache_scope_dir(
        self,
        *,
        pds_url: str,
        repo_did: str,
        collection: str,
        space: str | None = None,
    ) -> Path:
        safe_pds = pds_cache_key(pds_url)
        safe_did = _safe_fs_slug(repo_did, max_len=48, prefix="did")
        safe_col = _safe_fs_slug(collection, max_len=48, prefix="col")
        if space:
            safe_space = _safe_fs_slug(space, max_len=48, prefix="space")
            return self.remotes_dir / safe_pds / safe_did / safe_col / "spaces" / safe_space
        return self.remotes_dir / safe_pds / safe_did / safe_col

    def _remote_cache_path(
        self,
        *,
        pds_url: str,
        repo_did: str,
        collection: str,
        domain: str,
        rkey: str,
        space: str | None = None,
    ) -> Path:
        safe_pds = pds_cache_key(pds_url)
        safe_did = _safe_fs_slug(repo_did, max_len=48, prefix="did")
        safe_col = _safe_fs_slug(collection, max_len=48, prefix="col")
        safe_domain = _sanitize_domain(domain)
        safe_rkey = _safe_fs_slug(rkey, max_len=80, prefix="rec")
        parts: list[str] = [safe_pds, safe_did, safe_col]
        if space:
            safe_space = _safe_fs_slug(space, max_len=48, prefix="space")
            parts.extend(["spaces", safe_space])
        parts.extend([safe_domain, f"{safe_rkey}.md"])
        candidate = self.remotes_dir.joinpath(*parts)
        _assert_no_symlink_components(candidate, stop_at=self.root)
        return _ensure_within(candidate, self.remotes_dir)

    def _resolve_scope(self, space: str | None = None) -> KnowledgeScope:
        effective_space = space if space is not None else (self._config.space or None)
        return KnowledgeScope(
            authority=self._config.did or self._config.handle or "local",
            space=effective_space,
            visibility=self._config.visibility,  # type: ignore[arg-type]
        )

    def _public_pds_warning(self, pds_url: str, *, dry_run: bool = False) -> str:
        base = (
            f"WARNING: Publishing to public ATProto PDS ({pds_url}). "
            "Standard ATProto repo records are ALWAYS publicly readable on the network "
            "(even with visibility='private' or space metadata until private ATProto Spaces exist). "
            "Local _staging/ drafts are excluded. Avoid publishing sensitive or "
            "internal-only schema details unless you intend them to be public."
        )
        if dry_run:
            return (
                f"{base} Dry-run only; real push requires explicit confirmation "
                "(--yes / --allow-public or allow_public=True)."
            )
        return base

    def _validate_public_push_confirmation(
        self,
        *,
        pds_url: str,
        dry_run: bool,
        allow_public: bool | None,
        report: SyncReport | None = None,
    ) -> str:
        if allow_public is not None and not isinstance(allow_public, bool):
            raise TypeError(
                f"allow_public must be a bool or None (got {type(allow_public).__name__})."
            )
        if not isinstance(self._config.allow_public_push, bool):
            raise TypeError(
                "atproto.allow_public_push must be a bool "
                f"(got {type(self._config.allow_public_push).__name__})."
            )
        warning_msg = self._public_pds_warning(pds_url, dry_run=dry_run)
        if report is not None:
            report.warnings.append(warning_msg)
        logger.warning("{}", warning_msg)

        effective_allow_public = (
            self._config.allow_public_push is True
            if allow_public is None
            else allow_public is True
        )
        if not dry_run and not effective_allow_public:
            raise PublicPublishConfirmationRequired(
                f"{warning_msg} Re-run with --yes / --allow-public or allow_public=True "
                "(or --dry-run to preview)."
            )
        return warning_msg

    def _authenticate_push_session(self) -> tuple[AtprotoSession, str]:
        """Authenticate for push/sync and validate configured DID match."""
        client = self._get_client()
        identifier = self._config.handle or self._config.did
        configured_did = self._config.did.strip() if self._config.did else ""
        if configured_did:
            configured_did = validate_did(configured_did)
        session = client.create_session(identifier, self._config.app_password)
        if configured_did and session.did != configured_did:
            safe_did = _sanitize_error_text(
                session.did,
                secrets=[self._config.app_password, session.access_jwt, session.refresh_jwt],
            )
            raise AtprotoAuthError(
                f"Authenticated DID '{safe_did}' does not match configured DID '{configured_did}'."
            )
        return session, session.did

    def _is_valid_pulled_state_entry(self, key: str, pmeta: Any) -> bool:
        """Return True iff ``pmeta`` has complete identity fields matching its manifest ``key``."""
        if not isinstance(pmeta, dict):
            return False
        p_url = pmeta.get("pds_url")
        p_auth = pmeta.get("authority")
        p_col = pmeta.get("collection")
        p_rkey = pmeta.get("rkey")
        p_space = pmeta.get("space")
        if not (
            isinstance(p_url, str)
            and p_url
            and isinstance(p_auth, str)
            and p_auth
            and isinstance(p_col, str)
            and p_col
            and isinstance(p_rkey, str)
            and p_rkey
        ):
            return False
        if p_space is not None and not isinstance(p_space, str):
            return False
        expected_key = _state_key(
            pds_url=p_url,
            did=p_auth,
            collection=p_col,
            space=(p_space or None),
            rkey=p_rkey,
        )
        return key == expected_key

    def _validate_cached_path_for_record(
        self,
        rel_path: str,
        *,
        pds_url: str,
        repo_did: str,
        collection: str,
        rkey: str,
        space: str | None = None,
    ) -> Path:
        """Validate that ``rel_path`` belongs strictly to ``(pds_url, repo_did, collection, space, rkey)``.

        Prevents a corrupted manifest ``filepath`` or ``stale_filepaths`` value from
        referencing or unlinking a cached file belonging to another space, DID,
        collection, PDS, or record key.
        """
        if (
            not isinstance(rel_path, str)
            or not rel_path
            or Path(rel_path).is_absolute()
            or ".." in Path(rel_path).parts
        ):
            raise ValueError(f"Invalid cached remote path '{rel_path}': must be a relative path.")
        if (
            not isinstance(pds_url, str)
            or not pds_url
            or not isinstance(repo_did, str)
            or not repo_did
            or not isinstance(collection, str)
            or not collection
            or not isinstance(rkey, str)
            or not rkey
        ):
            raise ValueError("Cached remote entry is missing required record identity fields.")
        if space is not None and not isinstance(space, str):
            raise ValueError(
                f"Invalid space metadata for cached remote entry: {type(space).__name__}."
            )

        normalized_space = space if space else None
        expected_scope_dir = self._remote_cache_scope_dir(
            pds_url=pds_url,
            repo_did=repo_did,
            collection=collection,
            space=normalized_space,
        )
        expected_filename = f"{_safe_fs_slug(rkey, max_len=80, prefix='rec')}.md"

        _assert_no_symlink_components(expected_scope_dir, stop_at=self.root)
        resolved_scope_dir = _ensure_within(expected_scope_dir, self.remotes_dir)

        candidate = self.root / rel_path
        _assert_no_symlink_components(candidate, stop_at=self.root)
        resolved = _ensure_within(candidate, resolved_scope_dir)
        # Every valid cached record lives at <expected_scope_dir>/<domain>/<safe_rkey>.md
        # (exact depth 2). Checking depth == 2 also guarantees an unscoped entry
        # (space=None) cannot target files under <expected_scope_dir>/spaces/<space>/...
        rel_to_scope = resolved.relative_to(resolved_scope_dir)
        if len(rel_to_scope.parts) != 2 or rel_to_scope.parts[1] != expected_filename:
            raise ValueError(
                f"Cached remote path '{rel_path}' does not match record identity "
                f"({repo_did}/{collection}/{rkey}, space={normalized_space!r})."
            )
        return resolved

    def _unlink_pulled_state_entry(
        self,
        pmeta: dict[str, Any],
        *,
        key_identity: tuple[str, str, str, str | None, str] | None = None,
        skip_rel: str = "",
        report: SyncReport | None = None,
        handled_paths: set[Path] | None = None,
    ) -> tuple[bool, bool, list[str]]:
        """Unlink both the primary cached file and any pending ``stale_filepaths`` for ``pmeta``.

        Every manifest path is validated against the canonical ``(pds_url, authority,
        collection, space, rkey)`` identity (preferring ``key_identity`` parsed from the
        manifest key when available) before unlinking so a corrupted manifest can never
        delete a cached file belonging to another space or record.

        Returns ``(all_ok, primary_valid, fallback_unlinked)`` where ``all_ok`` is ``True``
        only when every valid tracked file for this entry has been removed (or skipped via
        ``skip_rel``), ``primary_valid`` is ``True`` iff the primary ``filepath`` passed
        identity validation, and ``fallback_unlinked`` lists any relative paths removed via
        in-scope rkey scan when the manifest ``filepath`` was missing or out-of-scope.
        """
        if key_identity is not None:
            p_url, p_auth, p_col, p_space, p_rkey = key_identity
        else:
            p_url = pmeta.get("pds_url")
            p_auth = pmeta.get("authority")
            p_col = pmeta.get("collection")
            p_rkey = pmeta.get("rkey")
            p_space = pmeta.get("space")

        primary_rel = str(pmeta.get("filepath", ""))
        primary_ok = True
        primary_valid = False
        primary_removed_file = False
        fallback_unlinked: list[str] = []
        if primary_rel and primary_rel != skip_rel:
            try:
                resolved_cached = self._validate_cached_path_for_record(
                    primary_rel,
                    pds_url=p_url,  # type: ignore[arg-type]
                    repo_did=p_auth,  # type: ignore[arg-type]
                    collection=p_col,  # type: ignore[arg-type]
                    rkey=p_rkey,  # type: ignore[arg-type]
                    space=p_space,  # type: ignore[arg-type]
                )
            except ValueError as exc:
                warn_msg = (
                    f"Refusing to unlink out-of-scope or mismatched cached path "
                    f"'{primary_rel}': {exc}"
                )
                if report is not None:
                    report.warnings.append(warn_msg)
                logger.warning("{}", warn_msg)
            except OSError as exc:
                primary_ok = False
                err_msg = f"Failed to remove cached remote file '{primary_rel}': {exc}"
                if report is not None:
                    report.errors.append(err_msg)
                logger.warning("{}", err_msg)
            else:
                primary_valid = True
                if handled_paths is not None:
                    handled_paths.add(self.root / primary_rel)
                    handled_paths.add(resolved_cached)
                try:
                    resolved_cached.unlink()
                except FileNotFoundError:
                    pass
                except OSError as exc:
                    primary_ok = False
                    err_msg = f"Failed to remove cached remote file '{primary_rel}': {exc}"
                    if report is not None:
                        report.errors.append(err_msg)
                    logger.warning("{}", err_msg)
                else:
                    primary_removed_file = True
                    self._store._invalidate_path(resolved_cached)

        # If the manifest entry's primary filepath was missing, pointed to a nonexistent
        # domain path (e.g. /ops/ instead of /sales/), or was corrupted out-of-scope,
        # check the record's own scope directory for <domain>/<expected_rkey>.md so its
        # real cached file is cleaned up without touching unrelated spaces or siblings.
        if (
            primary_ok
            and not primary_removed_file
            and key_identity is not None
            and isinstance(p_url, str)
            and isinstance(p_auth, str)
            and isinstance(p_col, str)
            and isinstance(p_rkey, str)
        ):
            expected_filename = f"{_safe_fs_slug(p_rkey, max_len=80, prefix='rec')}.md"
            expected_scope_dir = self._remote_cache_scope_dir(
                pds_url=p_url,
                repo_did=p_auth,
                collection=p_col,
                space=p_space,
            )
            try:
                _assert_no_symlink_components(expected_scope_dir, stop_at=self.root)
                resolved_scope = _ensure_within(expected_scope_dir, self.remotes_dir)
                try:
                    os.lstat(resolved_scope)
                    scope_exists = True
                except (FileNotFoundError, NotADirectoryError):
                    scope_exists = False
                if scope_exists:
                    with os.scandir(resolved_scope) as domain_entries:
                        for dom_entry in domain_entries:
                            if not dom_entry.is_dir(follow_symlinks=False):
                                continue
                            cand_path = Path(dom_entry.path) / expected_filename
                            cand_rel = cand_path.relative_to(self.root).as_posix()
                            if cand_rel == skip_rel:
                                continue
                            try:
                                cand_resolved = self._validate_cached_path_for_record(
                                    cand_rel,
                                    pds_url=p_url,
                                    repo_did=p_auth,
                                    collection=p_col,
                                    rkey=p_rkey,
                                    space=p_space,
                                )
                            except ValueError:
                                continue
                            except OSError as exc:
                                primary_ok = False
                                err_msg = (
                                    f"Failed to remove cached remote file '{cand_rel}': {exc}"
                                )
                                if report is not None:
                                    report.errors.append(err_msg)
                                logger.warning("{}", err_msg)
                                continue
                            try:
                                cand_resolved.unlink()
                            except FileNotFoundError:
                                pass
                            except OSError as exc:
                                primary_ok = False
                                err_msg = (
                                    f"Failed to remove cached remote file '{cand_rel}': {exc}"
                                )
                                if report is not None:
                                    report.errors.append(err_msg)
                                logger.warning("{}", err_msg)
                            else:
                                self._store._invalidate_path(cand_resolved)
                                fallback_unlinked.append(cand_rel)
                                if handled_paths is not None:
                                    handled_paths.add(cand_resolved)
            except ValueError:
                pass
            except OSError as exc:
                primary_ok = False
                err_msg = (
                    f"Failed to inspect cached scope directory '{expected_scope_dir}': {exc}"
                )
                if report is not None:
                    report.errors.append(err_msg)
                logger.warning("{}", err_msg)

        prior_stale = (
            list(pmeta.get("stale_filepaths", []))
            if isinstance(pmeta.get("stale_filepaths"), list)
            else []
        )
        remaining_stale: list[str] = []
        for stale_rel in prior_stale:
            stale_str = str(stale_rel)
            if not stale_str or stale_str == skip_rel or stale_str == primary_rel:
                continue
            try:
                stale_resolved = self._validate_cached_path_for_record(
                    stale_str,
                    pds_url=p_url,  # type: ignore[arg-type]
                    repo_did=p_auth,  # type: ignore[arg-type]
                    collection=p_col,  # type: ignore[arg-type]
                    rkey=p_rkey,  # type: ignore[arg-type]
                    space=p_space,  # type: ignore[arg-type]
                )
            except ValueError as exc:
                warn_msg = (
                    f"Refusing to unlink out-of-scope or mismatched superseded cached path "
                    f"'{stale_str}': {exc}"
                )
                if report is not None:
                    report.warnings.append(warn_msg)
                logger.warning("{}", warn_msg)
                continue
            except OSError as exc:
                remaining_stale.append(stale_str)
                err_msg = f"Failed to remove superseded cached file '{stale_str}': {exc}"
                if report is not None:
                    report.errors.append(err_msg)
                logger.warning("{}", err_msg)
                continue
            if handled_paths is not None:
                handled_paths.add(self.root / stale_str)
                handled_paths.add(stale_resolved)
            try:
                stale_resolved.unlink()
            except FileNotFoundError:
                pass
            except OSError as exc:
                remaining_stale.append(stale_str)
                err_msg = f"Failed to remove superseded cached file '{stale_str}': {exc}"
                if report is not None:
                    report.errors.append(err_msg)
                logger.warning("{}", err_msg)
            else:
                self._store._invalidate_path(stale_resolved)

        if remaining_stale:
            pmeta["stale_filepaths"] = remaining_stale
            if primary_ok and primary_rel and primary_rel != skip_rel:
                pmeta["filepath"] = ""
        else:
            pmeta.pop("stale_filepaths", None)

        return (primary_ok and not remaining_stale), primary_valid, fallback_unlinked

    def _remove_cached_remote_record(
        self,
        pulled_state: dict[str, dict[str, Any]],
        *,
        pds_url: str,
        repo_did: str,
        collection: str,
        rkey: str,
        domain: str = "",
        space: str | None = None,
        report: SyncReport | None = None,
    ) -> bool:
        """Remove any cached remote markdown file and pulled-state entry for a deleted record.

        Unlinks files BEFORE removing ``pulled_state`` entries so a failed deletion
        (e.g. ``PermissionError``) is never silently swallowed and remains tracked for retry.
        Returns ``True`` if all matching cache removals succeeded, ``False`` otherwise.
        """
        all_ok = True
        handled_paths: set[Path] = set()

        for pkey, pmeta in list(pulled_state.items()):
            if not isinstance(pmeta, dict):
                continue
            parsed_key = _parse_state_key(pkey)
            if parsed_key is None:
                continue
            k_pds, k_did, k_col, _k_space, k_rkey = parsed_key
            if (
                k_pds == pds_url
                and k_did == repo_did
                and k_col == collection
                and k_rkey == rkey
            ):
                removed_ok, _, _ = self._unlink_pulled_state_entry(
                    pmeta,
                    key_identity=parsed_key,
                    report=report,
                    handled_paths=handled_paths,
                )
                if removed_ok:
                    del pulled_state[pkey]
                else:
                    all_ok = False

        if domain:
            try:
                derived_path = self._remote_cache_path(
                    pds_url=pds_url,
                    repo_did=repo_did,
                    collection=collection,
                    domain=domain,
                    rkey=rkey,
                    space=space,
                )
            except ValueError:
                derived_path = None
            except OSError as exc:
                derived_path = None
                all_ok = False
                err_msg = (
                    f"Failed to remove cached remote file for '{repo_did}/{rkey}': {exc}"
                )
                if report is not None:
                    report.errors.append(err_msg)
                logger.warning("{}", err_msg)
            if derived_path is not None and derived_path not in handled_paths:
                try:
                    _assert_no_symlink_components(derived_path, stop_at=self.root)
                    resolved_cached = _ensure_within(derived_path, self.remotes_dir)
                    try:
                        resolved_cached.unlink()
                    except FileNotFoundError:
                        pass
                    else:
                        self._store._invalidate_path(resolved_cached)
                except (ValueError, OSError) as exc:
                    all_ok = False
                    err_msg = f"Failed to remove cached remote file '{derived_path}': {exc}"
                    if report is not None:
                        report.errors.append(err_msg)
                    logger.warning("{}", err_msg)

        return all_ok

    # --- Remote sync operations ---

    def push(
        self,
        *,
        dry_run: bool = False,
        allow_public: bool | None = None,
        include_staged: bool = False,
        include_deprecated: bool | None = None,
        prune_remote: bool = False,
        space: str | None = None,
        _exclude_paths: set[str] | None = None,
        _exclude_rkeys: set[str] | None = None,
        _session: AtprotoSession | None = None,
        _remote_cids: dict[str, str] | None = None,
        _remote_listing_complete: bool = False,
    ) -> SyncReport:
        """Push locally authored active knowledge entries from ``domains/`` to ATProto."""
        self._require_enabled()
        pds_url = validate_pds_url(self._config.pds_url)
        collection = validate_collection(self._config.collection or LEXICON_ID)
        effective_scope = self._resolve_scope(space=space)
        public_pds = is_public_pds(pds_url, scope=effective_scope)

        # Validate symlink safety (including remotes/) before any reads, writes, or network calls
        self._assert_safe_paths(check_remotes=True)

        if include_staged and public_pds:
            raise PublicDraftPublishError(
                f"Refusing to publish _staging/ drafts to public ATProto PDS ({pds_url}). "
                "Standard ATProto repositories are public; drafts in _staging/ cannot be published."
            )

        report = SyncReport(
            operation="push",
            pds_url=pds_url,
            scope=effective_scope,
            dry_run=dry_run,
        )

        if public_pds:
            self._validate_public_push_confirmation(
                pds_url=pds_url,
                dry_run=dry_run,
                allow_public=allow_public,
                report=report,
            )

        # Discover local entries & staged drafts before authenticating or writing
        local_entries, discovery_errors = self._discover_local_authored_entries()
        inventory_complete = len(discovery_errors) == 0

        for rel_err, err_msg in discovery_errors:
            report.errors.append(f"Failed to parse local file '{rel_err}': {err_msg}")
            report.skipped.append(
                SyncItem(
                    rkey="",
                    authority=effective_scope.authority,
                    space=effective_scope.space,
                    domain="",
                    title=Path(rel_err).stem,
                    filepath=rel_err,
                    action="skipped",
                    reason=f"parse failed: {err_msg}",
                )
            )

        # Fail fast if any entry under domains/ is staged before authenticating or writing
        for rel_path, entry in local_entries:
            status = entry.status.strip().lower()
            if (entry.is_staged or status == "staged") and public_pds:
                raise PublicDraftPublishError(
                    f"Refusing to publish staged entry '{rel_path}' to public PDS ({pds_url})."
                )

        # Record any _staging/ entries as explicitly excluded from public push
        for staged_entry in self._store.list_staged():
            report.skipped.append(
                SyncItem(
                    rkey="",
                    authority=effective_scope.authority,
                    space=effective_scope.space,
                    domain=staged_entry.domain or "",
                    title=staged_entry.title,
                    filepath=staged_entry.filepath,
                    action="skipped",
                    reason="staged draft in _staging/ is excluded from public PDS push",
                )
            )

        push_deprecated = (
            self._config.include_deprecated
            if include_deprecated is None
            else bool(include_deprecated)
        )

        state = self._load_sync_state()
        pushed_state: dict[str, dict[str, Any]] = state["pushed"]
        pulled_state: dict[str, dict[str, Any]] = state["pulled"]

        session: AtprotoSession | None = _session
        repo_did = self._config.did.strip() if self._config.did else ""
        if not dry_run:
            if session is None:
                session, repo_did = self._authenticate_push_session()
            else:
                if repo_did and session.did != validate_did(repo_did):
                    safe_did = _sanitize_error_text(
                        session.did,
                        secrets=[
                            self._config.app_password,
                            session.access_jwt,
                            session.refresh_jwt,
                        ],
                    )
                    raise AtprotoAuthError(
                        f"Authenticated DID '{safe_did}' does not match configured DID '{repo_did}'."
                    )
                repo_did = session.did
        elif repo_did:
            repo_did = validate_did(repo_did)

        effective_did = repo_did or effective_scope.authority
        push_scope = KnowledgeScope(
            authority=effective_did,
            space=effective_scope.space,
            visibility=effective_scope.visibility,
        )
        report.scope = push_scope

        # Partition existing_by_space_and_path strictly by (pds_url, did, collection, effective_space, filepath)
        existing_by_space_and_path: dict[tuple[str | None, str], str] = {}
        rkey_spaces_in_repo: dict[str, set[str | None]] = {}
        for meta in pushed_state.values():
            if not isinstance(meta, dict):
                continue
            if (
                meta.get("pds_url") == pds_url
                and meta.get("authority") == effective_did
                and meta.get("collection") == collection
            ):
                meta_rkey = str(meta.get("rkey", ""))
                meta_space = meta.get("space") or None
                if meta_rkey:
                    rkey_spaces_in_repo.setdefault(meta_rkey, set()).add(meta_space)
                if meta.get("filepath") and meta_rkey:
                    existing_by_space_and_path[(meta_space, str(meta["filepath"]))] = meta_rkey

        exclude_paths = _exclude_paths or set()
        exclude_rkeys = _exclude_rkeys or set()

        # Phase 1: Validate all entries and detect duplicate/colliding rkeys BEFORE writing anything
        planned_items: list[
            tuple[str, KnowledgeEntry, dict[str, Any], str, str | None, str, dict[str, Any] | None]
        ] = []
        present_local_paths: set[str] = {rel for rel, _ in local_entries}
        seen_rkeys: set[str] = set()
        rkey_to_path: dict[str, str] = {}

        for rel_path, entry in local_entries:
            status = entry.status.strip().lower()
            if status == "deprecated" and not push_deprecated:
                report.skipped.append(
                    SyncItem(
                        rkey="",
                        authority=push_scope.authority,
                        space=push_scope.space,
                        domain=entry.domain,
                        title=entry.title,
                        filepath=rel_path,
                        action="skipped",
                        reason="deprecated entry excluded (set include_deprecated to push)",
                    )
                )
                continue
            if status not in ("active", "deprecated"):
                inventory_complete = False
                report.errors.append(
                    f"Unsupported status '{status}' in local file '{rel_path}'."
                )
                report.skipped.append(
                    SyncItem(
                        rkey="",
                        authority=push_scope.authority,
                        space=push_scope.space,
                        domain=entry.domain,
                        title=entry.title,
                        filepath=rel_path,
                        action="skipped",
                        reason=f"unsupported status '{status}'",
                    )
                )
                continue

            # Respect explicit space partitioning on entries
            if push_scope.space and entry.space and entry.space != push_scope.space:
                report.skipped.append(
                    SyncItem(
                        rkey="",
                        authority=push_scope.authority,
                        space=entry.space,
                        domain=entry.domain,
                        title=entry.title,
                        filepath=rel_path,
                        action="skipped",
                        reason=f"entry belongs to space '{entry.space}' (target space '{push_scope.space}')",
                    )
                )
                continue

            try:
                record = entry_to_atproto_record(
                    entry, scope=push_scope, collection=collection
                )
            except (ValueError, TypeError) as exc:
                inventory_complete = False
                report.errors.append(f"Validation failed for '{rel_path}': {exc}")
                report.skipped.append(
                    SyncItem(
                        rkey="",
                        authority=push_scope.authority,
                        space=push_scope.space,
                        domain=entry.domain,
                        title=entry.title,
                        filepath=rel_path,
                        action="skipped",
                        reason=f"validation failed: {exc}",
                    )
                )
                continue

            record_space = (
                str(record["space"]).strip()
                if isinstance(record.get("space"), str) and record["space"].strip()
                else None
            )
            explicit_rkey = entry.metadata.get("atproto_rkey")
            raw_rkey = (
                explicit_rkey
                or existing_by_space_and_path.get((record_space, rel_path))
                or derive_rkey(rel_path, domain=record["domain"], space=record_space)
            )
            rkey = validate_rkey(str(raw_rkey))

            if rkey in rkey_to_path:
                raise ValueError(
                    f"Duplicate ATProto rkey '{rkey}' in push batch "
                    f"('{rkey_to_path[rkey]}' and '{rel_path}'); refusing to overwrite."
                )

            existing_spaces = rkey_spaces_in_repo.get(rkey, set())
            conflicting_spaces = {s for s in existing_spaces if s != record_space}
            if conflicting_spaces:
                raise ValueError(
                    f"ATProto rkey '{rkey}' for '{rel_path}' collides with another space "
                    f"({sorted(str(s) for s in conflicting_spaces)}) in repo '{effective_did}' "
                    f"collection '{collection}'; refusing to overwrite."
                )

            rkey_to_path[rkey] = rel_path
            seen_rkeys.add(rkey)

            if rel_path in exclude_paths or rkey in exclude_rkeys:
                report.skipped.append(
                    SyncItem(
                        rkey=rkey,
                        authority=push_scope.authority,
                        space=record_space,
                        domain=record["domain"],
                        title=record["title"],
                        filepath=rel_path,
                        action="skipped",
                        reason="skipped push due to unresolved sync conflict",
                    )
                )
                continue

            skey = _state_key(
                pds_url=pds_url,
                did=effective_did,
                collection=collection,
                space=record_space,
                rkey=rkey,
            )
            prev = pushed_state.get(skey)
            planned_items.append((rel_path, entry, record, rkey, record_space, skey, prev))

        # Phase 2: Execute push (or dry-run)
        for rel_path, _entry, record, rkey, record_space, skey, prev in planned_items:
            content_hash = record["contentHash"]
            is_tracked = (
                isinstance(prev, dict)
                and prev.get("pds_url") == pds_url
                and prev.get("authority") == effective_did
                and prev.get("collection") == collection
                and (prev.get("space") or None) == record_space
            )
            if (
                is_tracked
                and _remote_listing_complete
                and _remote_cids is not None
                and rkey not in _remote_cids
            ):
                assert isinstance(prev, dict)
                if prev.get("content_hash") == content_hash:
                    conflict_reason = (
                        "remote record was deleted externally while local file still exists (conflict)"
                    )
                else:
                    conflict_reason = (
                        "remote record was deleted externally while local file has "
                        "unpushed modifications (conflict)"
                    )
                conflict_msg = f"Sync conflict for '{rel_path}' ({rkey}): {conflict_reason}."
                report.warnings.append(conflict_msg)
                report.skipped.append(
                    SyncItem(
                        rkey=rkey,
                        uri=str(prev.get("uri", "")),
                        authority=push_scope.authority,
                        space=record_space,
                        domain=record["domain"],
                        title=record["title"],
                        filepath=rel_path,
                        action="skipped",
                        reason=conflict_reason,
                    )
                )
                continue

            if is_tracked and isinstance(prev, dict) and prev.get("content_hash") == content_hash:
                report.skipped.append(
                    SyncItem(
                        rkey=rkey,
                        uri=str(prev.get("uri", "")),
                        authority=push_scope.authority,
                        space=record_space,
                        domain=record["domain"],
                        title=record["title"],
                        filepath=rel_path,
                        action="unchanged",
                        reason="content hash unchanged since last push",
                    )
                )
                continue

            is_update = is_tracked
            if dry_run:
                planned_uri = f"at://{effective_did}/{collection}/{rkey}"
                report.pushed.append(
                    SyncItem(
                        rkey=rkey,
                        uri=planned_uri,
                        authority=push_scope.authority,
                        space=record_space,
                        domain=record["domain"],
                        title=record["title"],
                        filepath=rel_path,
                        action="dry_run_update" if is_update else "dry_run_create",
                    )
                )
                continue

            assert session is not None
            client = self._get_client()
            swap_cid: Any
            if is_update and isinstance(prev, dict):
                prev_cid = prev.get("cid")
                if not isinstance(prev_cid, str) or not prev_cid.strip():
                    conflict_msg = (
                        f"Skipped push for '{rel_path}' ({rkey}): missing synced CID "
                        "in local sync state (conflict). Pull before pushing."
                    )
                    report.warnings.append(conflict_msg)
                    report.skipped.append(
                        SyncItem(
                            rkey=rkey,
                            uri=str(prev.get("uri", "")),
                            authority=repo_did,
                            space=record_space,
                            domain=record["domain"],
                            title=record["title"],
                            filepath=rel_path,
                            action="skipped",
                            reason="missing synced CID in sync state (conflict)",
                        )
                    )
                    continue
                swap_cid = validate_cid(prev_cid)
            else:
                # Create-only CAS: swapRecord=null prevents silently overwriting an existing remote record
                swap_cid = None

            try:
                resp = client.put_record(
                    repo=repo_did,
                    collection=collection,
                    rkey=rkey,
                    record=record,
                    access_jwt=session.access_jwt,
                    swap_record=swap_cid,
                )
            except AtprotoTransportError as exc:
                if exc.error_code.lower() == "invalidswap":
                    conflict_msg = (
                        f"Skipped push for '{rel_path}' ({rkey}): remote record changed "
                        "or already exists (InvalidSwap conflict). Pull and resolve before pushing."
                    )
                    report.warnings.append(conflict_msg)
                    report.skipped.append(
                        SyncItem(
                            rkey=rkey,
                            uri=str(prev.get("uri", "")) if isinstance(prev, dict) else "",
                            authority=repo_did,
                            space=record_space,
                            domain=record["domain"],
                            title=record["title"],
                            filepath=rel_path,
                            action="skipped",
                            reason="remote record changed concurrently (InvalidSwap conflict)",
                        )
                    )
                    continue
                raise

            raw_resp_uri = resp.get("uri")
            if not isinstance(raw_resp_uri, str) or not raw_resp_uri.strip():
                raise AtprotoTransportError(
                    "putRecord response is missing required 'uri' field."
                )
            try:
                resp_did, resp_col, resp_rkey = parse_at_uri(raw_resp_uri)
            except (ValueError, AtprotoConfigError) as exc:
                safe_exc = _sanitize_error_text(str(exc), secrets=[session.access_jwt])
                raise AtprotoTransportError(
                    f"putRecord returned invalid 'uri': {safe_exc}"
                ) from None
            if (resp_did, resp_col, resp_rkey) != (repo_did, collection, rkey):
                raise AtprotoTransportError(
                    "putRecord response 'uri' does not match target repo/collection/rkey."
                )
            uri = raw_resp_uri

            try:
                cid = validate_cid(resp.get("cid"), allow_empty=False)
            except (ValueError, TypeError) as exc:
                raise AtprotoTransportError(
                    f"putRecord returned missing or invalid CID: {exc}"
                ) from None

            pushed_state[skey] = {
                "rkey": rkey,
                "filepath": rel_path,
                "content_hash": content_hash,
                "uri": uri,
                "cid": cid,
                "pds_url": pds_url,
                "collection": collection,
                "authority": repo_did,
                "space": record_space,
                "domain": record["domain"],
                "title": record["title"],
                "updated_at": record["updatedAt"],
            }
            report.pushed.append(
                SyncItem(
                    rkey=rkey,
                    uri=uri,
                    authority=repo_did,
                    space=record_space,
                    domain=record["domain"],
                    title=record["title"],
                    filepath=rel_path,
                    action="updated" if is_update else "created",
                )
            )

        if prune_remote:
            if not inventory_complete:
                prune_msg = (
                    "Skipped remote pruning because local discovery/validation encountered "
                    "errors (incomplete local inventory)."
                )
                report.warnings.append(prune_msg)
                logger.warning("{}", prune_msg)
            else:
                for skey, meta in list(pushed_state.items()):
                    if not isinstance(meta, dict):
                        continue
                    if (
                        meta.get("pds_url") != pds_url
                        or meta.get("authority") != effective_did
                        or meta.get("collection") != collection
                    ):
                        continue
                    if push_scope.space and (meta.get("space") or None) != push_scope.space:
                        continue
                    rkey = str(meta.get("rkey", ""))
                    meta_filepath = str(meta.get("filepath", ""))
                    if not rkey or rkey in seen_rkeys:
                        continue
                    # Never delete a remote record whose local file still exists on disk
                    # (e.g. status: deprecated, space-filtered, or conflict-excluded)
                    if (
                        meta_filepath in present_local_paths
                        or meta_filepath in exclude_paths
                        or rkey in exclude_rkeys
                        or (meta_filepath and _path_exists_or_inaccessible(self.root / meta_filepath))
                    ):
                        continue

                    raw_synced_cid = meta.get("cid")
                    try:
                        synced_cid = validate_cid(raw_synced_cid, allow_empty=False)
                    except (ValueError, TypeError):
                        conflict_msg = (
                            f"Skipped remote delete for '{meta_filepath or rkey}' ({rkey}): "
                            "missing synced CID in local sync state (conflict)."
                        )
                        report.warnings.append(conflict_msg)
                        report.skipped.append(
                            SyncItem(
                                rkey=rkey,
                                uri=str(meta.get("uri", "")),
                                authority=str(meta.get("authority", push_scope.authority)),
                                space=meta.get("space"),
                                domain=str(meta.get("domain", "")),
                                title=str(meta.get("title", rkey)),
                                filepath=meta_filepath,
                                action="skipped",
                                reason="missing synced CID; refusing unsafe remote delete (conflict)",
                            )
                        )
                        continue

                    if (
                        _remote_cids is not None
                        and rkey in _remote_cids
                        and _remote_cids[rkey] != synced_cid
                    ):
                        conflict_msg = (
                            f"Skipped remote delete for '{meta_filepath or rkey}' ({rkey}): "
                            "remote record changed concurrently (CID mismatch conflict)."
                        )
                        report.warnings.append(conflict_msg)
                        report.skipped.append(
                            SyncItem(
                                rkey=rkey,
                                uri=str(meta.get("uri", "")),
                                authority=str(meta.get("authority", push_scope.authority)),
                                space=meta.get("space"),
                                domain=str(meta.get("domain", "")),
                                title=str(meta.get("title", rkey)),
                                filepath=meta_filepath,
                                action="skipped",
                                reason="remote record changed concurrently (CID mismatch conflict)",
                            )
                        )
                        continue

                    if dry_run:
                        report.deleted.append(
                            SyncItem(
                                rkey=rkey,
                                uri=str(meta.get("uri", "")),
                                authority=str(meta.get("authority", push_scope.authority)),
                                space=meta.get("space"),
                                domain=str(meta.get("domain", "")),
                                title=str(meta.get("title", rkey)),
                                filepath=meta_filepath,
                                action="dry_run_delete",
                            )
                        )
                    else:
                        assert session is not None
                        client = self._get_client()
                        try:
                            client.delete_record(
                                repo=repo_did,
                                collection=collection,
                                rkey=rkey,
                                access_jwt=session.access_jwt,
                                swap_record=synced_cid,
                            )
                        except AtprotoTransportError as exc:
                            if exc.error_code.lower() == "invalidswap":
                                conflict_msg = (
                                    f"Skipped remote delete for '{meta_filepath or rkey}' ({rkey}): "
                                    "remote record changed concurrently (InvalidSwap conflict)."
                                )
                                report.warnings.append(conflict_msg)
                                report.skipped.append(
                                    SyncItem(
                                        rkey=rkey,
                                        uri=str(meta.get("uri", "")),
                                        authority=repo_did,
                                        space=meta.get("space"),
                                        domain=str(meta.get("domain", "")),
                                        title=str(meta.get("title", rkey)),
                                        filepath=meta_filepath,
                                        action="skipped",
                                        reason="remote record changed concurrently (InvalidSwap conflict)",
                                    )
                                )
                                continue
                            raise
                        del pushed_state[skey]
                        self._remove_cached_remote_record(
                            pulled_state,
                            pds_url=pds_url,
                            repo_did=repo_did,
                            collection=collection,
                            rkey=rkey,
                            domain=str(meta.get("domain", "")),
                            space=meta.get("space") or None,
                            report=report,
                        )
                        report.deleted.append(
                            SyncItem(
                                rkey=rkey,
                                uri=str(meta.get("uri", "")),
                                authority=repo_did,
                                space=meta.get("space"),
                                domain=str(meta.get("domain", "")),
                                title=str(meta.get("title", rkey)),
                                filepath=meta_filepath,
                                action="deleted",
                            )
                        )

        if not dry_run:
            self._save_sync_state(state)

        return report

    def _resolve_pull_dids(self, requested_dids: list[str] | None) -> list[str]:
        allowlist = [validate_did(d) for d in self._config.allowed_dids if d.strip()]
        allowset = set(allowlist)

        if requested_dids:
            targets = [validate_did(d) for d in requested_dids if d.strip()]
        elif self._config.authorities:
            targets = [validate_did(d) for d in self._config.authorities if d.strip()]
        elif allowlist:
            targets = list(allowlist)
        elif self._config.did:
            targets = [validate_did(self._config.did)]
        else:
            raise AtprotoConfigError(
                "No ATProto DID configured to pull from. Set atproto.allowed_dids, "
                "atproto.authorities, or atproto.did (or pass --did)."
            )

        if allowset:
            disallowed = [d for d in targets if d not in allowset]
            if disallowed:
                raise DidNotAllowedError(
                    f"DID(s) not in allowed_dids allowlist: {', '.join(disallowed)}."
                )

        # Deduplicate while preserving order
        seen: set[str] = set()
        unique: list[str] = []
        for did in targets:
            if did not in seen:
                seen.add(did)
                unique.append(did)
        return unique

    def _pull_internal(
        self,
        *,
        dids: list[str] | None = None,
        dry_run: bool = False,
        space: str | None = None,
        access_jwt: str | None = None,
        _own_did: str | None = None,
        _for_sync: bool = False,
    ) -> tuple[SyncReport, set[str], set[str], dict[str, dict[str, str]], set[str]]:
        """Pull remote records and return ``(report, conflict_paths, conflict_rkeys, remote_cids, complete_dids)``."""
        self._require_enabled()
        pds_url = validate_pds_url(self._config.pds_url)
        collection = validate_collection(self._config.collection or LEXICON_ID)
        effective_scope = self._resolve_scope(space=space)
        target_dids = self._resolve_pull_dids(dids)
        allowset = {validate_did(d) for d in self._config.allowed_dids if d.strip()}
        allow_staged = not is_public_pds(pds_url, scope=effective_scope)

        # Reject symlinks BEFORE making any network calls or touching disk
        self._assert_safe_paths(check_remotes=True)

        report = SyncReport(
            operation="pull",
            pds_url=pds_url,
            scope=effective_scope,
            dry_run=dry_run,
        )

        client = self._get_client()
        session_did: str | None = None
        if (
            access_jwt is None
            and effective_scope.is_private
            and self._config.app_password
            and (self._config.handle or self._config.did)
        ):
            session = client.create_session(
                self._config.handle or self._config.did,
                self._config.app_password,
            )
            access_jwt = session.access_jwt
            session_did = session.did

        state = self._load_sync_state()
        initial_state_json = json.dumps(state, sort_keys=True)
        completed = False
        try:
            result = self._pull_internal_with_state(
                state=state,
                report=report,
                client=client,
                pds_url=pds_url,
                collection=collection,
                effective_scope=effective_scope,
                target_dids=target_dids,
                allowset=allowset,
                allow_staged=allow_staged,
                dry_run=dry_run,
                access_jwt=access_jwt,
                own_did=_own_did,
                session_did=session_did,
            )
            completed = True
            return result
        finally:
            if not dry_run and (
                completed or json.dumps(state, sort_keys=True) != initial_state_json
            ):
                self._save_sync_state(state)

    def _pull_internal_with_state(
        self,
        *,
        state: dict[str, Any],
        report: SyncReport,
        client: AtprotoXrpcClient,
        pds_url: str,
        collection: str,
        effective_scope: KnowledgeScope,
        target_dids: list[str],
        allowset: set[str],
        allow_staged: bool,
        dry_run: bool,
        access_jwt: str | None,
        own_did: str | None,
        session_did: str | None,
    ) -> tuple[SyncReport, set[str], set[str], dict[str, dict[str, str]], set[str]]:
        pushed_state: dict[str, dict[str, Any]] = state["pushed"]
        pulled_state: dict[str, dict[str, Any]] = state["pulled"]

        if own_did is None and self._config.did and self._config.did.strip():
            own_did = validate_did(self._config.did)
        if own_did is None and session_did is not None:
            own_did = session_did

        # Build lookup of local authored files under domains/ by (space, rkey) AND bare rkey
        # for BOTH pull() and sync() so fresh checkouts without prior sync state never
        # create duplicate cached rules in .sqlkeeper/remotes/ or miss remote space moves.
        # Exclude files already tracked in pushed_state under a different (pds_url, did, collection)
        # so pulling a distinct collection with a colliding rkey caches cleanly into remotes/.
        tracked_elsewhere_paths: set[str] = {
            str(m.get("filepath", ""))
            for m in pushed_state.values()
            if isinstance(m, dict)
            and m.get("filepath")
            and (
                m.get("pds_url") != pds_url
                or m.get("authority") != own_did
                or m.get("collection") != collection
            )
        }
        tracked_here_paths: set[str] = {
            str(m.get("filepath", ""))
            for m in pushed_state.values()
            if isinstance(m, dict)
            and m.get("filepath")
            and m.get("pds_url") == pds_url
            and m.get("authority") == own_did
            and m.get("collection") == collection
        }
        local_by_rkey: dict[tuple[str | None, str], tuple[str, KnowledgeEntry]] = {}
        local_by_bare_rkey: dict[str, tuple[str | None, str, KnowledgeEntry]] = {}
        if own_did is not None and own_did in target_dids:
            local_entries, _ = self._discover_local_authored_entries()
            for rel_path, local_entry in local_entries:
                if rel_path in tracked_elsewhere_paths and rel_path not in tracked_here_paths:
                    continue
                local_space = local_entry.space if local_entry.space is not None else effective_scope.space
                explicit_rkey = local_entry.metadata.get("atproto_rkey")
                try:
                    if explicit_rkey:
                        derived = validate_rkey(str(explicit_rkey))
                    else:
                        local_domain = _sanitize_domain(local_entry.domain)
                        derived = derive_rkey(rel_path, domain=local_domain, space=local_space)
                except ValueError:
                    continue
                local_by_rkey[(local_space, derived)] = (rel_path, local_entry)
                local_by_bare_rkey.setdefault(derived, (local_space, rel_path, local_entry))

        conflict_paths: set[str] = set()
        conflict_rkeys: set[str] = set()
        remote_cids_by_did: dict[str, dict[str, str]] = {}
        complete_listing_dids: set[str] = set()

        for target_did in target_dids:
            raw_items, pagination_complete = client.fetch_all_records(
                target_did, collection, access_jwt=access_jwt
            )
            remote_cids_for_did = remote_cids_by_did.setdefault(target_did, {})

            # Pre-scan batch for duplicate rkeys BEFORE writing any files
            batch_rkeys: set[tuple[str, str, str]] = set()
            for item in raw_items:
                raw_uri_scan = item.get("uri")
                if not isinstance(raw_uri_scan, str):
                    continue
                try:
                    s_did, s_col, s_rkey = parse_at_uri(raw_uri_scan)
                except (ValueError, AtprotoConfigError):
                    continue
                if s_did == target_did and s_col == collection:
                    triple = (s_did, s_col, s_rkey)
                    if triple in batch_rkeys:
                        raise AtprotoTransportError(
                            f"Duplicate rkey '{s_rkey}' returned in listRecords batch for "
                            f"{target_did}/{collection}; refusing to write."
                        )
                    batch_rkeys.add(triple)

            seen_pulled_keys_for_did: set[str] = set()
            seen_dest_paths_for_did: set[Path] = set()
            malformed_items = 0
            for item in raw_items:
                raw_uri = item.get("uri")
                raw_cid_val = item.get("cid")
                raw_value = item.get("value")

                if not isinstance(raw_uri, str):
                    malformed_items += 1
                    report.errors.append(
                        f"Malformed listRecords item for {target_did}: invalid AT-URI (must be a string)."
                    )
                    report.skipped.append(
                        SyncItem(
                            rkey="",
                            uri="",
                            authority=target_did,
                            space=effective_scope.space,
                            domain="",
                            title="",
                            action="skipped",
                            reason="invalid AT-URI: must be a string",
                        )
                    )
                    continue

                try:
                    uri_did, uri_collection, rkey = parse_at_uri(raw_uri)
                except (ValueError, AtprotoConfigError) as exc:
                    malformed_items += 1
                    report.errors.append(
                        f"Malformed listRecords item for {target_did}: invalid AT-URI ({exc})."
                    )
                    report.skipped.append(
                        SyncItem(
                            rkey="",
                            uri="",
                            authority=target_did,
                            space=effective_scope.space,
                            domain="",
                            title="",
                            action="skipped",
                            reason=f"invalid AT-URI: {exc}",
                        )
                    )
                    continue

                if uri_did != target_did or (allowset and uri_did not in allowset):
                    malformed_items += 1
                    report.errors.append(
                        f"Mismatched listRecords item '{raw_uri}' for {target_did}: "
                        f"record DID '{uri_did}' rejected by authority/allowlist verification."
                    )
                    report.skipped.append(
                        SyncItem(
                            rkey=rkey,
                            uri=raw_uri,
                            authority=uri_did,
                            space=effective_scope.space,
                            domain="",
                            title="",
                            action="skipped",
                            reason="record DID rejected by allowlist/authority verification",
                        )
                    )
                    continue

                if uri_collection != collection:
                    malformed_items += 1
                    report.errors.append(
                        f"Mismatched listRecords item '{raw_uri}' for {target_did}: "
                        f"unexpected collection '{uri_collection}' (expected '{collection}')."
                    )
                    report.skipped.append(
                        SyncItem(
                            rkey=rkey,
                            uri=raw_uri,
                            authority=uri_did,
                            space=effective_scope.space,
                            domain="",
                            title="",
                            action="skipped",
                            reason=f"unexpected collection '{uri_collection}'",
                        )
                    )
                    continue

                try:
                    validated_cid = validate_cid(raw_cid_val, allow_empty=False)
                except (ValueError, TypeError) as exc:
                    malformed_items += 1
                    report.errors.append(
                        f"Malformed listRecords item '{raw_uri}' for {target_did}: invalid CID ({exc})."
                    )
                    report.skipped.append(
                        SyncItem(
                            rkey=rkey,
                            uri=raw_uri,
                            authority=uri_did,
                            space=effective_scope.space,
                            domain="",
                            title="",
                            action="skipped",
                            reason=f"invalid CID: {exc}",
                        )
                    )
                    continue

                if not isinstance(raw_value, dict):
                    malformed_items += 1
                    report.errors.append(
                        f"Malformed listRecords item '{raw_uri}' for {target_did}: record value is not an object."
                    )
                    report.skipped.append(
                        SyncItem(
                            rkey=rkey,
                            uri=raw_uri,
                            authority=uri_did,
                            space=effective_scope.space,
                            domain="",
                            title="",
                            action="skipped",
                            reason="record value is not an object",
                        )
                    )
                    continue

                remote_cids_for_did[rkey] = validated_cid

                # Validate record schema BEFORE space filtering so invalid/corrupted values
                # (e.g. value: {} or invalid timestamps) ALWAYS record an error and suppress
                # cache pruning even when scoped to a specific space.
                lex_errors = validate_lexicon_record(raw_value, expected_collection=collection)
                if lex_errors:
                    err_msg = "; ".join(lex_errors)
                    malformed_items += 1
                    report.errors.append(
                        f"Invalid listRecords item '{raw_uri}' for {target_did}: {err_msg}"
                    )
                    raw_space_val = raw_value.get("space")
                    err_space = (
                        raw_space_val.strip()
                        if isinstance(raw_space_val, str) and raw_space_val.strip()
                        else None
                    )
                    report.skipped.append(
                        SyncItem(
                            rkey=rkey,
                            uri=raw_uri,
                            authority=uri_did,
                            space=err_space,
                            domain=str(raw_value.get("domain", "")),
                            title=str(raw_value.get("title", "")),
                            action="skipped",
                            reason=f"invalid remote record: {err_msg}",
                        )
                    )
                    continue

                # Validate record authority matches URI DID BEFORE space filtering so an
                # invalid/forged authority in an excluded space still marks the listing
                # incomplete and suppresses unsafe cache pruning.
                raw_authority = raw_value.get("authority")
                if raw_authority is not None and (
                    not isinstance(raw_authority, str) or raw_authority.strip() != uri_did
                ):
                    err_msg = (
                        f"record authority {raw_authority!r} does not match "
                        f"repository DID '{uri_did}'"
                    )
                    malformed_items += 1
                    report.errors.append(
                        f"Invalid listRecords item '{raw_uri}' for {target_did}: {err_msg}"
                    )
                    raw_space_val = raw_value.get("space")
                    err_space = (
                        raw_space_val.strip()
                        if isinstance(raw_space_val, str) and raw_space_val.strip()
                        else None
                    )
                    report.skipped.append(
                        SyncItem(
                            rkey=rkey,
                            uri=raw_uri,
                            authority=uri_did,
                            space=err_space,
                            domain=str(raw_value.get("domain", "")),
                            title=str(raw_value.get("title", "")),
                            action="skipped",
                            reason=f"invalid remote record: {err_msg}",
                        )
                    )
                    continue

                # Space filter when scoped to a specific ATProto Space.
                # Before skipping a record in another space, check if this exact rkey is
                # locally tracked under our target space — if so, the remote record moved
                # spaces and MUST be reported as a conflict rather than silently skipped!
                record_space = (
                    str(raw_value["space"]).strip()
                    if isinstance(raw_value.get("space"), str)
                    and raw_value["space"].strip()
                    else None
                )
                if effective_scope.space and record_space != effective_scope.space:
                    target_skey = _state_key(
                        pds_url=pds_url,
                        did=uri_did,
                        collection=collection,
                        space=effective_scope.space,
                        rkey=rkey,
                    )
                    tracked_meta = pushed_state.get(target_skey)
                    tracked_rel: str | None = None
                    if (
                        isinstance(tracked_meta, dict)
                        and tracked_meta.get("filepath")
                        and _path_exists_or_inaccessible(self.root / str(tracked_meta["filepath"]))
                    ):
                        tracked_rel = str(tracked_meta["filepath"])
                    elif (
                        own_did is not None
                        and uri_did == own_did
                        and (effective_scope.space, rkey) in local_by_rkey
                    ):
                        tracked_rel = local_by_rkey[(effective_scope.space, rkey)][0]

                    if tracked_rel is not None:
                        if not dry_run:
                            self._remove_cached_remote_record(
                                pulled_state,
                                pds_url=pds_url,
                                repo_did=uri_did,
                                collection=collection,
                                rkey=rkey,
                                domain=str(raw_value.get("domain", "")),
                                space=effective_scope.space,
                                report=report,
                            )
                        conflict_paths.add(tracked_rel)
                        conflict_rkeys.add(rkey)
                        conflict_msg = (
                            f"Sync conflict for {raw_uri}: remote record moved space "
                            f"from {effective_scope.space!r} to {record_space!r} while local file "
                            f"{tracked_rel} is tracked under {effective_scope.space!r}."
                        )
                        report.warnings.append(conflict_msg)
                        report.skipped.append(
                            SyncItem(
                                rkey=rkey,
                                uri=raw_uri,
                                authority=uri_did,
                                space=record_space,
                                domain=str(raw_value.get("domain", "")),
                                title=str(raw_value.get("title", "")),
                                filepath=tracked_rel,
                                action="skipped",
                                reason=(
                                    f"remote record moved space from {effective_scope.space!r} "
                                    f"to {record_space!r} (conflict)"
                                ),
                            )
                        )
                        continue

                    report.skipped.append(
                        SyncItem(
                            rkey=rkey,
                            uri=raw_uri,
                            authority=uri_did,
                            space=record_space,
                            domain=str(raw_value.get("domain", "")),
                            title=str(raw_value.get("title", "")),
                            action="skipped",
                            reason=f"space mismatch (record space={record_space!r}, target={effective_scope.space!r})",
                        )
                    )
                    continue

                try:
                    frontmatter, title, body = atproto_record_to_entry_parts(
                        raw_value,
                        repo_did=uri_did,
                        rkey=rkey,
                        collection=collection,
                        allow_staged=allow_staged,
                    )
                except (ValueError, TypeError) as exc:
                    malformed_items += 1
                    report.errors.append(
                        f"Invalid listRecords item '{raw_uri}' for {target_did}: {exc}"
                    )
                    report.skipped.append(
                        SyncItem(
                            rkey=rkey,
                            uri=raw_uri,
                            authority=uri_did,
                            space=record_space,
                            domain=str(raw_value.get("domain", "")),
                            title=str(raw_value.get("title", "")),
                            action="skipped",
                            reason=f"invalid remote record: {exc}",
                        )
                    )
                    continue

                skey = _state_key(
                    pds_url=pds_url,
                    did=uri_did,
                    collection=collection,
                    space=record_space,
                    rkey=rkey,
                )
                try:
                    canonical_remote_record = entry_to_atproto_record(
                        KnowledgeEntry(
                            filepath="",
                            title=title,
                            body=body,
                            metadata=frontmatter,
                        ),
                        scope=KnowledgeScope(
                            authority=uri_did,
                            space=record_space,
                            visibility=effective_scope.visibility,
                        ),
                        collection=collection,
                    )
                    remote_hash = canonical_remote_record["contentHash"]
                except (ValueError, TypeError):
                    remote_hash = compute_content_hash(raw_value)
                safe_domain = frontmatter["domain"]

                # Check locally-authored entry matching (pds_url, did, collection, rkey).
                # Prefer exact space match; if the same rkey was previously tracked in a
                # DIFFERENT space, flag a conflict instead of writing a duplicate cache copy.
                local_meta = pushed_state.get(skey)
                cross_space_meta: dict[str, Any] | None = None
                if not isinstance(local_meta, dict):
                    for candidate_meta in pushed_state.values():
                        if (
                            isinstance(candidate_meta, dict)
                            and candidate_meta.get("pds_url") == pds_url
                            and candidate_meta.get("authority") == uri_did
                            and candidate_meta.get("collection") == collection
                            and str(candidate_meta.get("rkey", "")) == rkey
                            and candidate_meta.get("filepath")
                        ):
                            cross_space_meta = candidate_meta
                            break

                if cross_space_meta is not None:
                    local_rel = str(cross_space_meta["filepath"])
                    local_path = self.root / local_rel
                    if _path_exists_or_inaccessible(local_path):
                        if not dry_run:
                            self._remove_cached_remote_record(
                                pulled_state,
                                pds_url=pds_url,
                                repo_did=uri_did,
                                collection=collection,
                                rkey=rkey,
                                domain=safe_domain,
                                space=record_space,
                                report=report,
                            )
                        conflict_paths.add(local_rel)
                        conflict_rkeys.add(rkey)
                        old_space = cross_space_meta.get("space") or None
                        conflict_msg = (
                            f"Sync conflict for {raw_uri}: remote record moved space "
                            f"from {old_space!r} to {record_space!r} while local file "
                            f"{local_rel} is still tracked under {old_space!r}."
                        )
                        report.warnings.append(conflict_msg)
                        report.skipped.append(
                            SyncItem(
                                rkey=rkey,
                                uri=raw_uri,
                                authority=uri_did,
                                space=record_space,
                                domain=safe_domain,
                                title=title,
                                filepath=local_rel,
                                action="skipped",
                                reason=(
                                    f"remote space changed from {old_space!r} to "
                                    f"{record_space!r} (conflict)"
                                ),
                            )
                        )
                        continue

                if (
                    isinstance(local_meta, dict)
                    and local_meta.get("pds_url") == pds_url
                    and local_meta.get("authority") == uri_did
                    and local_meta.get("collection") == collection
                    and (local_meta.get("space") or None) == record_space
                    and local_meta.get("filepath")
                ):
                    local_rel = str(local_meta["filepath"])
                    local_path = self.root / local_rel
                    try:
                        os.lstat(local_path)
                        local_exists = True
                    except (FileNotFoundError, NotADirectoryError):
                        local_exists = False
                    except OSError as exc:
                        conflict_paths.add(local_rel)
                        conflict_rkeys.add(rkey)
                        err_msg = (
                            f"Failed to access local authored file '{local_rel}' "
                            f"for {raw_uri}: {exc}"
                        )
                        report.errors.append(err_msg)
                        logger.warning("{}", err_msg)
                        continue
                    if local_exists:
                        _assert_no_symlink_components(local_path, stop_at=self.root)
                        resolved_local = _ensure_within(local_path, self._store.domains_dir)
                        # Remove any stale cached copy in remotes/ (e.g. if local file was
                        # previously deleted, pulled into remotes/, and later restored)
                        if not dry_run:
                            self._remove_cached_remote_record(
                                pulled_state,
                                pds_url=pds_url,
                                repo_did=uri_did,
                                collection=collection,
                                rkey=rkey,
                                domain=safe_domain,
                                space=record_space,
                                report=report,
                            )
                        local_parse_ok = True
                        local_space_changed = False
                        try:
                            local_entry = _parse_md(
                                str(resolved_local), strict_frontmatter=True
                            )
                            local_effective_space = (
                                local_entry.space
                                if local_entry.space is not None
                                else effective_scope.space
                            )
                            if (
                                local_entry.space is not None
                                and local_entry.space != record_space
                            ):
                                local_space_changed = True
                            local_record = entry_to_atproto_record(
                                local_entry,
                                scope=KnowledgeScope(
                                    authority=uri_did,
                                    space=local_effective_space,
                                    visibility=effective_scope.visibility,
                                ),
                                collection=collection,
                            )
                            local_hash = local_record["contentHash"]
                        except Exception:
                            local_parse_ok = False
                            local_hash = ""

                        if local_parse_ok and not local_space_changed and local_hash == remote_hash:
                            if not dry_run:
                                local_meta["content_hash"] = remote_hash
                                local_meta["cid"] = validated_cid
                            report.skipped.append(
                                SyncItem(
                                    rkey=rkey,
                                    uri=raw_uri,
                                    authority=uri_did,
                                    space=record_space,
                                    domain=safe_domain,
                                    title=title,
                                    filepath=local_rel,
                                    action="unchanged",
                                    reason="matches locally authored file",
                                )
                            )
                            continue

                        synced_hash = local_meta.get("content_hash")
                        synced_cid = local_meta.get("cid")
                        local_changed = (
                            (not local_parse_ok)
                            or local_space_changed
                            or (local_hash != synced_hash)
                        )
                        if isinstance(synced_cid, str) and synced_cid:
                            remote_changed = (
                                validated_cid != synced_cid or remote_hash != synced_hash
                            )
                        else:
                            remote_changed = remote_hash != synced_hash

                        # Case A: ONLY local changed (remote unchanged since last sync) -> NOT a conflict!
                        # Preserve local edits so push() can publish them cleanly.
                        if local_changed and not remote_changed:
                            report.skipped.append(
                                SyncItem(
                                    rkey=rkey,
                                    uri=raw_uri,
                                    authority=uri_did,
                                    space=record_space,
                                    domain=safe_domain,
                                    title=title,
                                    filepath=local_rel,
                                    action="skipped",
                                    reason="remote unchanged since last sync; preserving local edits for push",
                                )
                            )
                            continue

                        # Case B: ONLY remote changed (local unchanged since last sync) -> update local cleanly
                        if not local_changed and remote_changed:
                            if dry_run:
                                report.pulled.append(
                                    SyncItem(
                                        rkey=rkey,
                                        uri=raw_uri,
                                        authority=uri_did,
                                        space=record_space,
                                        domain=safe_domain,
                                        title=title,
                                        filepath=local_rel,
                                        action="dry_run_update",
                                    )
                                )
                            else:
                                _safe_write_text(
                                    local_path,
                                    _render_md(frontmatter, title, body),
                                    base_dir=self._store.domains_dir,
                                    root_dir=self.root,
                                )
                                self._store._invalidate_path(local_path)
                                local_meta["content_hash"] = remote_hash
                                local_meta["cid"] = validated_cid
                                report.pulled.append(
                                    SyncItem(
                                        rkey=rkey,
                                        uri=raw_uri,
                                        authority=uri_did,
                                        space=record_space,
                                        domain=safe_domain,
                                        title=title,
                                        filepath=local_rel,
                                        action="updated",
                                    )
                                )
                            continue

                        # Case C: BOTH local and remote changed since last sync -> REAL conflict!
                        conflict_paths.add(local_rel)
                        conflict_rkeys.add(rkey)
                        conflict_msg = (
                            f"Skipped remote update for {raw_uri}: local file "
                            f"{local_rel} has unpushed modifications."
                        )
                        report.warnings.append(conflict_msg)
                        report.skipped.append(
                            SyncItem(
                                rkey=rkey,
                                uri=raw_uri,
                                authority=uri_did,
                                space=record_space,
                                domain=safe_domain,
                                title=title,
                                filepath=local_rel,
                                action="skipped",
                                reason="local file has unpushed modifications (conflict)",
                            )
                        )
                        continue

                # Fresh checkout with NO prior sync state: check if a local authored file in domains/
                # maps to this exact (own_did, collection, space, rkey) to prevent silently overwriting
                # a pre-existing remote record on first sync.
                if (
                    own_did is not None
                    and uri_did == own_did
                    and (record_space, rkey) in local_by_rkey
                ):
                    local_rel, local_entry = local_by_rkey[(record_space, rkey)]
                    if not dry_run:
                        self._remove_cached_remote_record(
                            pulled_state,
                            pds_url=pds_url,
                            repo_did=uri_did,
                            collection=collection,
                            rkey=rkey,
                            domain=safe_domain,
                            space=record_space,
                            report=report,
                        )
                    local_parse_ok = True
                    try:
                        local_effective_space = (
                            local_entry.space
                            if local_entry.space is not None
                            else effective_scope.space
                        )
                        local_record = entry_to_atproto_record(
                            local_entry,
                            scope=KnowledgeScope(
                                authority=uri_did,
                                space=local_effective_space,
                                visibility=effective_scope.visibility,
                            ),
                            collection=collection,
                        )
                        local_hash = local_record["contentHash"]
                    except Exception:
                        local_parse_ok = False
                        local_hash = ""

                    if local_parse_ok and local_hash == remote_hash:
                        if not dry_run:
                            pushed_state[skey] = {
                                "rkey": rkey,
                                "filepath": local_rel,
                                "content_hash": remote_hash,
                                "uri": raw_uri,
                                "cid": validated_cid,
                                "pds_url": pds_url,
                                "collection": collection,
                                "authority": uri_did,
                                "space": record_space,
                                "domain": safe_domain,
                                "title": title,
                                "updated_at": str(raw_value.get("updatedAt", "")),
                            }
                        report.skipped.append(
                            SyncItem(
                                rkey=rkey,
                                uri=raw_uri,
                                authority=uri_did,
                                space=record_space,
                                domain=safe_domain,
                                title=title,
                                filepath=local_rel,
                                action="unchanged",
                                reason="matches locally authored file",
                            )
                        )
                        continue

                    conflict_paths.add(local_rel)
                    conflict_rkeys.add(rkey)
                    conflict_msg = (
                        f"Sync conflict for {raw_uri}: remote record already exists and differs "
                        f"from untracked local file {local_rel}."
                    )
                    report.warnings.append(conflict_msg)
                    report.skipped.append(
                        SyncItem(
                            rkey=rkey,
                            uri=raw_uri,
                            authority=uri_did,
                            space=record_space,
                            domain=safe_domain,
                            title=title,
                            filepath=local_rel,
                            action="skipped",
                            reason="remote record already exists with different content (conflict)",
                        )
                    )
                    continue

                # Fresh checkout with NO prior sync state: check if a local authored file in
                # domains/ maps to this exact rkey in ANOTHER space (remote space move).
                if (
                    own_did is not None
                    and uri_did == own_did
                    and (record_space, rkey) not in local_by_rkey
                    and rkey in local_by_bare_rkey
                ):
                    local_space_other, local_rel_other, _ = local_by_bare_rkey[rkey]
                    if not dry_run:
                        self._remove_cached_remote_record(
                            pulled_state,
                            pds_url=pds_url,
                            repo_did=uri_did,
                            collection=collection,
                            rkey=rkey,
                            domain=safe_domain,
                            space=record_space,
                            report=report,
                        )
                    conflict_paths.add(local_rel_other)
                    conflict_rkeys.add(rkey)
                    conflict_msg = (
                        f"Sync conflict for {raw_uri}: remote record is in space "
                        f"{record_space!r} while local file {local_rel_other} uses space "
                        f"{local_space_other!r} for the same rkey."
                    )
                    report.warnings.append(conflict_msg)
                    report.skipped.append(
                        SyncItem(
                            rkey=rkey,
                            uri=raw_uri,
                            authority=uri_did,
                            space=record_space,
                            domain=safe_domain,
                            title=title,
                            filepath=local_rel_other,
                            action="skipped",
                            reason=(
                                f"remote space {record_space!r} conflicts with local space "
                                f"{local_space_other!r} (conflict)"
                            ),
                        )
                    )
                    continue

                seen_pulled_keys_for_did.add(skey)
                try:
                    dest = self._remote_cache_path(
                        pds_url=pds_url,
                        repo_did=uri_did,
                        collection=collection,
                        domain=safe_domain,
                        rkey=rkey,
                        space=record_space,
                    )
                    dest_resolved = dest.resolve()
                    try:
                        os.lstat(dest_resolved)
                        dest_exists = True
                    except (FileNotFoundError, NotADirectoryError):
                        dest_exists = False
                except OSError as exc:
                    err_msg = f"Failed to access cached remote path for '{raw_uri}': {exc}"
                    report.errors.append(err_msg)
                    logger.warning("{}", err_msg)
                    continue
                seen_dest_paths_for_did.add(dest_resolved)
                rel_dest = dest.relative_to(self.root).as_posix()
                prev_pulled = pulled_state.get(skey)

                # Retry any pending stale-file removals from earlier domain/space moves
                # BEFORE the unchanged early-return so temporary unlink errors always recover.
                remaining_stale_paths: list[str] = []
                if not dry_run:
                    prior_stale = (
                        list(prev_pulled.get("stale_filepaths", []))
                        if isinstance(prev_pulled, dict)
                        and isinstance(prev_pulled.get("stale_filepaths"), list)
                        else []
                    )
                    for stale_rel in prior_stale:
                        stale_str = str(stale_rel)
                        if not stale_str or stale_str == rel_dest:
                            continue
                        try:
                            stale_resolved = self._validate_cached_path_for_record(
                                stale_str,
                                pds_url=pds_url,
                                repo_did=uri_did,
                                collection=collection,
                                rkey=rkey,
                                space=record_space,
                            )
                        except ValueError as exc:
                            warn_msg = (
                                f"Refusing to unlink out-of-scope or mismatched superseded "
                                f"cached path '{stale_str}': {exc}"
                            )
                            report.warnings.append(warn_msg)
                            logger.warning("{}", warn_msg)
                            continue
                        except OSError as exc:
                            remaining_stale_paths.append(stale_str)
                            err_msg = (
                                f"Failed to remove superseded cached file '{stale_str}': {exc}"
                            )
                            report.errors.append(err_msg)
                            logger.warning("{}", err_msg)
                            continue
                        try:
                            stale_resolved.unlink()
                        except FileNotFoundError:
                            pass
                        except OSError as exc:
                            remaining_stale_paths.append(stale_str)
                            err_msg = (
                                f"Failed to remove superseded cached file '{stale_str}': {exc}"
                            )
                            report.errors.append(err_msg)
                            logger.warning("{}", err_msg)
                        else:
                            self._store._invalidate_path(stale_resolved)
                    if isinstance(prev_pulled, dict):
                        if remaining_stale_paths:
                            prev_pulled["stale_filepaths"] = remaining_stale_paths
                        else:
                            prev_pulled.pop("stale_filepaths", None)

                    # Also clean up any superseded pulled_state entry for the same
                    # (pds_url, did, collection, rkey) in a different space (even on retry
                    # or if metadata fields inside the old entry were corrupted!),
                    # validating paths strictly against the canonical manifest key.
                    for old_pkey, old_pmeta in list(pulled_state.items()):
                        if old_pkey == skey or not isinstance(old_pmeta, dict):
                            continue
                        parsed_old = _parse_state_key(old_pkey)
                        if parsed_old is None:
                            continue
                        old_pds, old_did, old_col, _old_space, old_rkey = parsed_old
                        if (
                            old_pds == pds_url
                            and old_did == uri_did
                            and old_col == collection
                            and old_rkey == rkey
                        ):
                            removed_ok, _, _ = self._unlink_pulled_state_entry(
                                old_pmeta,
                                key_identity=parsed_old,
                                skip_rel=rel_dest,
                                report=report,
                            )
                            if removed_ok:
                                del pulled_state[old_pkey]

                if (
                    isinstance(prev_pulled, dict)
                    and self._is_valid_pulled_state_entry(skey, prev_pulled)
                    and not prev_pulled.get("write_pending")
                    and prev_pulled.get("content_hash") == remote_hash
                    and prev_pulled.get("filepath") == rel_dest
                    and dest_exists
                ):
                    report.skipped.append(
                        SyncItem(
                            rkey=rkey,
                            uri=raw_uri,
                            authority=uri_did,
                            space=record_space,
                            domain=safe_domain,
                            title=title,
                            filepath=rel_dest,
                            action="unchanged",
                            reason="cached remote entry is already up to date",
                        )
                    )
                    continue

                is_update = isinstance(prev_pulled, dict) or dest_exists
                if dry_run:
                    report.pulled.append(
                        SyncItem(
                            rkey=rkey,
                            uri=raw_uri,
                            authority=uri_did,
                            space=record_space,
                            domain=safe_domain,
                            title=title,
                            filepath=rel_dest,
                            action="dry_run_update" if is_update else "dry_run_create",
                        )
                    )
                    continue

                # If domain changed for an existing key, clean up the old cached file
                # (recording it in remaining_stale_paths if unlink fails so retry cleans it up)
                if (
                    isinstance(prev_pulled, dict)
                    and prev_pulled.get("filepath")
                    and prev_pulled["filepath"] != rel_dest
                ):
                    old_rel = str(prev_pulled["filepath"])
                    try:
                        old_resolved = self._validate_cached_path_for_record(
                            old_rel,
                            pds_url=pds_url,
                            repo_did=uri_did,
                            collection=collection,
                            rkey=rkey,
                            space=record_space,
                        )
                    except ValueError as exc:
                        warn_msg = (
                            f"Refusing to unlink out-of-scope or mismatched superseded "
                            f"cached path '{old_rel}': {exc}"
                        )
                        report.warnings.append(warn_msg)
                        logger.warning("{}", warn_msg)
                    except OSError as exc:
                        if old_rel not in remaining_stale_paths:
                            remaining_stale_paths.append(old_rel)
                        err_msg = f"Failed to remove superseded cached file '{old_rel}': {exc}"
                        report.errors.append(err_msg)
                        logger.warning("{}", err_msg)
                    else:
                        try:
                            old_resolved.unlink()
                        except FileNotFoundError:
                            pass
                        except OSError as exc:
                            if old_rel not in remaining_stale_paths:
                                remaining_stale_paths.append(old_rel)
                            err_msg = f"Failed to remove superseded cached file '{old_rel}': {exc}"
                            report.errors.append(err_msg)
                            logger.warning("{}", err_msg)
                        else:
                            self._store._invalidate_path(old_resolved)

                new_pulled_entry: dict[str, Any] = {
                    "uri": raw_uri,
                    "pds_url": pds_url,
                    "filepath": rel_dest,
                    "content_hash": remote_hash,
                    "cid": validated_cid,
                    "rkey": rkey,
                    "authority": uri_did,
                    "collection": collection,
                    "space": record_space,
                    "domain": safe_domain,
                    "title": title,
                    "write_pending": True,
                }
                if remaining_stale_paths:
                    new_pulled_entry["stale_filepaths"] = remaining_stale_paths
                # Persist manifest intent (with write_pending=True) BEFORE publishing the
                # new cache file so: (1) a read-only `_sync` fails before writing any
                # active rules, and (2) a failed cache write cannot falsely mark the old
                # file as "unchanged" on retry.
                prev_entry_backup = pulled_state.get(skey)
                pulled_state[skey] = new_pulled_entry
                try:
                    self._save_sync_state(state)
                except Exception:
                    if prev_entry_backup is None:
                        pulled_state.pop(skey, None)
                    else:
                        pulled_state[skey] = prev_entry_backup
                    raise

                _safe_write_text(
                    dest,
                    _render_md(frontmatter, title, body),
                    base_dir=self.remotes_dir,
                    root_dir=self.root,
                )
                self._store._invalidate_path(dest)
                new_pulled_entry.pop("write_pending", None)
                report.pulled.append(
                    SyncItem(
                        rkey=rkey,
                        uri=raw_uri,
                        authority=uri_did,
                        space=record_space,
                        domain=safe_domain,
                        title=title,
                        filepath=rel_dest,
                        action="updated" if is_update else "created",
                    )
                )

            # Prune cached remote files ONLY when pagination completed cleanly AND zero
            # malformed, invalid, or mismatched items occurred.
            incomplete = (not pagination_complete) or (malformed_items > 0)
            if incomplete:
                if not pagination_complete:
                    incomplete_msg = (
                        f"Skipped remote cache pruning for {target_did}: remote listing "
                        "did not complete cleanly (truncated or cursor loop)."
                    )
                else:
                    incomplete_msg = (
                        f"Skipped remote cache pruning for {target_did}: encountered "
                        f"{malformed_items} malformed, invalid, or mismatched record item(s) "
                        "in listRecords response."
                    )
                report.warnings.append(incomplete_msg)
                logger.warning("{}", incomplete_msg)
                continue

            complete_listing_dids.add(target_did)

            for cached_key, meta in list(pulled_state.items()):
                parsed_key = _parse_state_key(cached_key)
                if parsed_key is None:
                    # Unparseable manifest key: never touch entries whose metadata
                    # explicitly names another DID or space.
                    if isinstance(meta, dict):
                        m_pds = meta.get("pds_url")
                        m_did = meta.get("authority")
                        m_col = meta.get("collection")
                        m_space = meta.get("space") or None
                        if isinstance(m_pds, str) and m_pds and m_pds != pds_url:
                            continue
                        if isinstance(m_did, str) and m_did and m_did != target_did:
                            continue
                        if isinstance(m_col, str) and m_col and m_col != collection:
                            continue
                        if (
                            effective_scope.space
                            and isinstance(m_space, str)
                            and m_space != effective_scope.space
                        ):
                            continue
                    if not dry_run:
                        warn_msg = (
                            f"Dropping corrupted pulled manifest entry '{cached_key}' "
                            "with invalid manifest key."
                        )
                        report.warnings.append(warn_msg)
                        logger.warning("{}", warn_msg)
                        del pulled_state[cached_key]
                    continue

                k_pds, k_did, k_col, k_space, k_rkey = parsed_key
                if k_pds != pds_url or k_did != target_did or k_col != collection:
                    continue
                if effective_scope.space and k_space != effective_scope.space:
                    continue
                if not isinstance(meta, dict):
                    if not dry_run:
                        warn_msg = (
                            f"Dropping corrupted pulled manifest entry '{cached_key}' "
                            "with non-object metadata."
                        )
                        report.warnings.append(warn_msg)
                        logger.warning("{}", warn_msg)
                        del pulled_state[cached_key]
                    continue
                if cached_key in seen_pulled_keys_for_did:
                    continue
                rel_cached = str(meta.get("filepath", ""))
                cached_uri = str(meta.get("uri", ""))
                if dry_run:
                    try:
                        self._validate_cached_path_for_record(
                            rel_cached,
                            pds_url=k_pds,
                            repo_did=k_did,
                            collection=k_col,
                            rkey=k_rkey,
                            space=k_space,
                        )
                    except ValueError as exc:
                        warn_msg = (
                            f"Skipping out-of-scope or mismatched cached path "
                            f"'{rel_cached}' during dry-run pruning: {exc}"
                        )
                        report.warnings.append(warn_msg)
                        logger.warning("{}", warn_msg)
                        continue
                    except OSError as exc:
                        err_msg = (
                            f"Failed to inspect cached remote file '{rel_cached}' "
                            f"during dry-run pruning: {exc}"
                        )
                        report.errors.append(err_msg)
                        logger.warning("{}", err_msg)
                        continue
                    report.deleted.append(
                        SyncItem(
                            rkey=k_rkey,
                            uri=cached_uri,
                            authority=target_did,
                            space=k_space,
                            domain=str(meta.get("domain", "")),
                            title=str(meta.get("title", "")),
                            filepath=rel_cached,
                            action="dry_run_delete",
                        )
                    )
                    continue
                removed_ok, primary_valid, fallback_unlinked = self._unlink_pulled_state_entry(
                    meta,
                    key_identity=parsed_key,
                    report=report,
                )
                if not removed_ok:
                    continue
                del pulled_state[cached_key]
                if fallback_unlinked:
                    for fb_rel in fallback_unlinked:
                        report.deleted.append(
                            SyncItem(
                                rkey=k_rkey,
                                uri=cached_uri,
                                authority=target_did,
                                space=k_space,
                                domain=Path(fb_rel).parent.name,
                                title=str(meta.get("title", "")),
                                filepath=fb_rel,
                                action="deleted",
                            )
                        )
                elif primary_valid:
                    report.deleted.append(
                        SyncItem(
                            rkey=k_rkey,
                            uri=cached_uri,
                            authority=target_did,
                            space=k_space,
                            domain=str(meta.get("domain", "")),
                            title=str(meta.get("title", "")),
                            filepath=rel_cached,
                            action="deleted",
                        )
                    )

            # Reconcile on-disk cache subtree for (pds_url, target_did, collection[, space])
            # so any orphaned `.md` files left behind by a previous crash or failed manifest
            # write are cleaned up once a complete remote listing succeeds.
            if not dry_run:
                scope_cache_dir = self._remote_cache_scope_dir(
                    pds_url=pds_url,
                    repo_did=target_did,
                    collection=collection,
                    space=effective_scope.space,
                )
                resolved_scope_dir: Path | None = None
                try:
                    _assert_no_symlink_components(scope_cache_dir, stop_at=self.root)
                    try:
                        os.lstat(scope_cache_dir)
                        scope_exists = True
                    except (FileNotFoundError, NotADirectoryError):
                        scope_exists = False
                    if scope_exists:
                        resolved_scope_dir = _ensure_within(scope_cache_dir, self.remotes_dir)
                except ValueError as exc:
                    warn_msg = (
                        f"Skipping orphan reconciliation for unsafe cache directory "
                        f"'{scope_cache_dir}': {exc}"
                    )
                    report.warnings.append(warn_msg)
                    logger.warning("{}", warn_msg)
                except OSError as exc:
                    err_msg = (
                        f"Failed to inspect cache directory '{scope_cache_dir}' "
                        f"for orphan reconciliation: {exc}"
                    )
                    report.errors.append(err_msg)
                    logger.warning("{}", err_msg)

                if resolved_scope_dir is not None:
                    # Protect canonical manifest entries belonging to this target scope
                    # (e.g. entries whose unlink failed this run), even if metadata fields
                    # inside the dict were corrupted — never discard pending retry entries.
                    tracked_pending_paths: set[Path] = set()
                    for pkey, pmeta in list(pulled_state.items()):
                        parsed_pk = _parse_state_key(pkey)
                        if parsed_pk is None:
                            continue
                        p_url, p_auth, p_col, p_space, p_rkey = parsed_pk
                        if p_url != pds_url or p_auth != target_did or p_col != collection:
                            continue
                        if effective_scope.space and p_space != effective_scope.space:
                            continue
                        if not isinstance(pmeta, dict):
                            del pulled_state[pkey]
                            continue
                        fp_rel = str(pmeta.get("filepath", ""))
                        if fp_rel:
                            try:
                                tracked_pending_paths.add(
                                    self._validate_cached_path_for_record(
                                        fp_rel,
                                        pds_url=p_url,
                                        repo_did=p_auth,
                                        collection=p_col,
                                        rkey=p_rkey,
                                        space=p_space,
                                    )
                                )
                            except (ValueError, OSError):
                                pass
                        for sp_rel in pmeta.get("stale_filepaths", []) or []:
                            if sp_rel:
                                try:
                                    tracked_pending_paths.add(
                                        self._validate_cached_path_for_record(
                                            str(sp_rel),
                                            pds_url=p_url,
                                            repo_did=p_auth,
                                            collection=p_col,
                                            rkey=p_rkey,
                                            space=p_space,
                                        )
                                    )
                                except (ValueError, OSError):
                                    pass
                    for orphan_md in sorted(resolved_scope_dir.rglob("*.md")):
                        try:
                            _assert_no_symlink_components(orphan_md, stop_at=self.root)
                            resolved_orphan = _ensure_within(orphan_md, resolved_scope_dir)
                        except (ValueError, OSError):
                            continue
                        if (
                            resolved_orphan in seen_dest_paths_for_did
                            or resolved_orphan in tracked_pending_paths
                        ):
                            continue
                        rel_orphan = resolved_orphan.relative_to(self.root).as_posix()
                        try:
                            resolved_orphan.unlink()
                            self._store._invalidate_path(resolved_orphan)
                        except OSError as exc:
                            err_msg = (
                                f"Failed to remove orphaned cached file '{rel_orphan}': {exc}"
                            )
                            report.errors.append(err_msg)
                            logger.warning("{}", err_msg)
                        else:
                            report.deleted.append(
                                SyncItem(
                                    rkey=resolved_orphan.stem,
                                    uri="",
                                    authority=target_did,
                                    space=effective_scope.space,
                                    domain=resolved_orphan.parent.name,
                                    title=resolved_orphan.stem,
                                    filepath=rel_orphan,
                                    action="deleted",
                                    reason="orphaned cache file reconciled",
                                )
                            )

        return report, conflict_paths, conflict_rkeys, remote_cids_by_did, complete_listing_dids

    def pull(
        self,
        *,
        dids: list[str] | None = None,
        dry_run: bool = False,
        space: str | None = None,
    ) -> SyncReport:
        """Pull ATProto knowledge records into the offline local ``.sqlkeeper/`` cache."""
        report, _, _, _, _ = self._pull_internal(dids=dids, dry_run=dry_run, space=space)
        return report

    def sync(
        self,
        *,
        dids: list[str] | None = None,
        dry_run: bool = False,
        allow_public: bool | None = None,
        pull_only: bool = False,
        push_only: bool = False,
        prune_remote: bool = False,
        space: str | None = None,
    ) -> SyncReport:
        """Bidirectional sync (pull then push), or pull-only / push-only."""
        if pull_only and push_only:
            raise ValueError("Cannot specify both pull_only=True and push_only=True.")
        self._require_enabled()
        pds_url = validate_pds_url(self._config.pds_url)
        validate_collection(self._config.collection or LEXICON_ID)
        effective_scope = self._resolve_scope(space=space)

        # Validate symlinks (including remotes/), confirmation, and push credentials BEFORE mutating local cache
        self._assert_safe_paths(check_remotes=True)

        session: AtprotoSession | None = None
        if not pull_only:
            if is_public_pds(pds_url, scope=effective_scope):
                self._validate_public_push_confirmation(
                    pds_url=pds_url,
                    dry_run=dry_run,
                    allow_public=allow_public,
                    report=None,
                )
            if not dry_run:
                session, _ = self._authenticate_push_session()

        combined = SyncReport(
            operation="sync",
            pds_url=pds_url,
            scope=effective_scope,
            dry_run=dry_run,
        )

        own_did: str | None = None
        if session is not None:
            own_did = session.did
        elif self._config.did and self._config.did.strip():
            own_did = validate_did(self._config.did)

        conflict_paths: set[str] = set()
        conflict_rkeys: set[str] = set()
        remote_cids_by_did: dict[str, dict[str, str]] = {}
        complete_listing_dids: set[str] = set()

        if not push_only:
            (
                pull_report,
                conflict_paths,
                conflict_rkeys,
                remote_cids_by_did,
                complete_listing_dids,
            ) = self._pull_internal(
                dids=dids,
                dry_run=dry_run,
                space=space,
                access_jwt=session.access_jwt if (session and effective_scope.is_private) else None,
                _own_did=own_did,
                _for_sync=not pull_only,
            )
            combined.pulled.extend(pull_report.pulled)
            combined.deleted.extend(pull_report.deleted)
            combined.skipped.extend(pull_report.skipped)
            combined.warnings.extend(pull_report.warnings)
            combined.errors.extend(pull_report.errors)

        if not pull_only:
            push_report = self.push(
                dry_run=dry_run,
                allow_public=allow_public,
                prune_remote=prune_remote,
                space=space,
                _exclude_paths=conflict_paths,
                _exclude_rkeys=conflict_rkeys,
                _session=session,
                _remote_cids=remote_cids_by_did.get(own_did) if own_did else None,
                _remote_listing_complete=bool(own_did and own_did in complete_listing_dids),
            )
            combined.scope = push_report.scope
            combined.pushed.extend(push_report.pushed)
            combined.deleted.extend(push_report.deleted)
            combined.skipped.extend(push_report.skipped)
            combined.warnings.extend(push_report.warnings)
            combined.errors.extend(push_report.errors)

        return combined


__all__ = [
    "LEXICON_ID",
    "AtprotoAuthError",
    "AtprotoConfigError",
    "AtprotoError",
    "AtprotoKnowledgeBackend",
    "AtprotoSession",
    "AtprotoTransportError",
    "AtprotoXrpcClient",
    "DidNotAllowedError",
    "PublicDraftPublishError",
    "PublicPublishConfirmationRequired",
    "XrpcResponse",
    "XrpcTransport",
    "atproto_record_to_entry_parts",
    "compute_content_hash",
    "derive_rkey",
    "entry_to_atproto_record",
    "is_known_public_pds_host",
    "is_public_pds",
    "load_lexicon_schema",
    "parse_at_uri",
    "urllib_xrpc_transport",
    "validate_cid",
    "validate_collection",
    "validate_did",
    "validate_lexicon_record",
    "validate_pds_url",
    "validate_rkey",
]
