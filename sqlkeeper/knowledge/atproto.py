"""Opt-in ATProto knowledge backend with offline cache and Spaces-ready scoping."""

from __future__ import annotations

import hashlib
import ipaddress
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field
from datetime import date, datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING, Any

from loguru import logger

from sqlkeeper.assumptions import TableRule
from sqlkeeper.knowledge.backend import (
    KnowledgeScope,
    LocalMarkdownBackend,
    SyncItem,
    SyncReport,
)
from sqlkeeper.knowledge.store import (
    VALID_ENTRY_TYPES,
    KnowledgeEntry,
    _as_str_list,
    _build_frontmatter,
    _ensure_within,
    _normalize_aliases,
    _normalize_table_rules,
    _parse_md,
    _render_md,
    _sanitize_domain,
    _validate_entry_type,
)

if TYPE_CHECKING:
    from sqlkeeper.config import AtprotoKnowledgeConfig

LEXICON_ID = "dev.sqlkeeper.knowledge.entry"
_LEXICON_PATH = Path(__file__).resolve().parent / "lexicons" / f"{LEXICON_ID}.json"

MAX_RECORD_BODY_CHARS = 100_000
MAX_RESPONSE_BYTES = 10 * 1024 * 1024  # 10 MiB safety cap for XRPC responses
MAX_LIST_PAGES = 100
MAX_TITLE_CHARS = 512
MAX_SPACE_CHARS = 256
MAX_DID_CHARS = 256
MAX_TABLES = 500
MAX_ALIASES = 200
MAX_FILTERS = 100
MAX_COLUMNS = 2000

_VALID_DID_RE = re.compile(r"^did:[a-z0-9]+:[A-Za-z0-9._:%-]+$")
_VALID_RKEY_RE = re.compile(r"^[A-Za-z0-9._:~-]{1,512}$")
_VALID_NSID_RE = re.compile(
    r"^[a-zA-Z]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?"
    r"(\.[a-zA-Z0-9]([a-zA-Z0-9-]{0,61}[a-zA-Z0-9])?)+$"
)
_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_VALID_STATUSES = frozenset({"active", "deprecated", "staged"})
_VALID_CONFIDENCES = frozenset({"high", "medium", "low"})

_KNOWN_PUBLIC_PDS_EXACT_HOSTS = frozenset({"bsky.social", "bsky.network"})
_KNOWN_PUBLIC_PDS_SUFFIXES = (".bsky.social", ".host.bsky.network", ".bsky.network")

_STATE_VERSION = 1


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

    Standard ATProto repo records are publicly readable on the network:
    - Known public PDS hosts (``bsky.social``, ``*.host.bsky.network``, etc.)
      are ALWAYS treated as public regardless of scope settings.
    - Any other PDS is also treated as public unless explicitly configured with
      both a ``space`` identifier and ``visibility="private"`` (future ATProto
      Spaces / private self-hosted PDS model).
    """
    if is_known_public_pds_host(pds_url):
        return True
    if scope is None:
        return True
    return not (scope.is_private and scope.is_space_scoped)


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
    digest = hashlib.sha256(raw.encode("utf-8")).hexdigest()[:8]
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
        items.append(rule_obj)
    return items


def _deserialize_table_rules(raw: Any) -> dict[str, dict[str, list[str]]]:
    if raw is None:
        return {}
    if isinstance(raw, dict):
        return _normalize_table_rules(raw, strict=True)
    if not isinstance(raw, list):
        raise TypeError("table_rules must be a list of tableRule objects.")
    if len(raw) > MAX_TABLES:
        raise ValueError(f"table_rules exceeds maximum length ({MAX_TABLES}).")
    mapping: dict[str, dict[str, Any]] = {}
    for item in raw:
        if not isinstance(item, dict):
            raise TypeError("Each item in table_rules must be an object.")
        tbl = item.get("table")
        if not isinstance(tbl, str) or not tbl.strip():
            raise ValueError("Each table_rules item must include a non-empty 'table' string.")
        cfg: dict[str, Any] = {}
        if "partition_by" in item and item["partition_by"] is not None:
            cfg["partition_by"] = item["partition_by"]
        if "required_filters" in item and item["required_filters"] is not None:
            cfg["required_filters"] = item["required_filters"]
        mapping[tbl.strip()] = cfg
    return _normalize_table_rules(mapping, strict=True)


def _serialize_columns(columns: Any) -> dict[str, Any] | None:
    if not columns:
        return None
    if isinstance(columns, list):
        cleaned = [str(c).strip() for c in columns if str(c).strip()]
        if not cleaned:
            return None
        return {
            "$type": f"{LEXICON_ID}#columnList",
            "items": cleaned,
        }
    if isinstance(columns, dict):
        table_entries: list[dict[str, Any]] = []
        for tbl in sorted(columns.keys()):
            tbl_name = str(tbl).strip()
            raw_cols = columns[tbl]
            if isinstance(raw_cols, list):
                cols = [str(c).strip() for c in raw_cols if str(c).strip()]
            elif isinstance(raw_cols, str) and raw_cols.strip():
                cols = [raw_cols.strip()]
            else:
                cols = []
            if tbl_name and cols:
                table_entries.append({"table": tbl_name, "columns": cols})
        if not table_entries:
            return None
        return {
            "$type": f"{LEXICON_ID}#tableColumnCatalog",
            "tables": table_entries,
        }
    return None


def _deserialize_columns(raw: Any) -> list[str] | dict[str, list[str]] | None:
    if raw is None:
        return None
    if isinstance(raw, list):
        if len(raw) > MAX_COLUMNS:
            raise ValueError(f"columns exceeds maximum length ({MAX_COLUMNS}).")
        cleaned: list[str] = []
        for item in raw:
            if not isinstance(item, str) or not item.strip():
                raise ValueError("columns items must be non-empty strings.")
            cleaned.append(item.strip())
        return cleaned or None
    if isinstance(raw, dict):
        union_type = raw.get("$type", "")
        if union_type == f"{LEXICON_ID}#columnList" or (
            not union_type and "items" in raw and isinstance(raw["items"], list)
        ):
            items = raw.get("items")
            if not isinstance(items, list) or len(items) > MAX_COLUMNS:
                raise ValueError("columns.items must be a bounded list of strings.")
            cleaned_items: list[str] = []
            for item in items:
                if not isinstance(item, str) or not item.strip():
                    raise ValueError("columns.items elements must be non-empty strings.")
                cleaned_items.append(item.strip())
            return cleaned_items or None
        if union_type == f"{LEXICON_ID}#tableColumnCatalog" or (
            not union_type and "tables" in raw and isinstance(raw["tables"], list)
        ):
            entries = raw.get("tables")
            if not isinstance(entries, list) or len(entries) > MAX_TABLES:
                raise ValueError("columns.tables must be a bounded list.")
            catalog: dict[str, list[str]] = {}
            for entry in entries:
                if not isinstance(entry, dict):
                    raise TypeError("columns.tables entries must be objects.")
                tbl = entry.get("table")
                cols = entry.get("columns")
                if not isinstance(tbl, str) or not tbl.strip():
                    raise ValueError("columns.tables[].table must be a non-empty string.")
                if not isinstance(cols, list) or len(cols) > MAX_COLUMNS:
                    raise ValueError("columns.tables[].columns must be a bounded list.")
                cleaned_cols: list[str] = []
                for c in cols:
                    if not isinstance(c, str) or not c.strip():
                        raise ValueError("columns.tables[].columns items must be strings.")
                    cleaned_cols.append(c.strip())
                catalog[tbl.strip()] = cleaned_cols
            return catalog or None
        # Fallback for plain per-table dict format
        if not union_type:
            catalog_fallback: dict[str, list[str]] = {}
            for tbl, cols in raw.items():
                if not isinstance(tbl, str) or not tbl.strip():
                    raise ValueError("columns mapping keys must be non-empty strings.")
                if not isinstance(cols, list):
                    raise TypeError("columns mapping values must be lists of strings.")
                cleaned_cols = []
                for c in cols:
                    if not isinstance(c, str) or not c.strip():
                        raise ValueError("columns entries must be non-empty strings.")
                    cleaned_cols.append(c.strip())
                catalog_fallback[tbl.strip()] = cleaned_cols
            return catalog_fallback or None
        raise ValueError(f"Unsupported columns union $type: '{union_type}'.")
    raise ValueError("columns must be a lexicon union object, list, or mapping.")


def compute_content_hash(payload: dict[str, Any]) -> str:
    """Compute a stable SHA-256 hex digest over canonical semantic entry fields."""
    canonical = {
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
    encoded = json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def entry_to_atproto_record(
    entry: KnowledgeEntry,
    *,
    scope: KnowledgeScope,
    collection: str = LEXICON_ID,
    updated_at: str | None = None,
) -> dict[str, Any]:
    """Serialize a ``KnowledgeEntry`` into a ``dev.sqlkeeper.knowledge.entry`` record."""
    valid_type = _validate_entry_type(entry.entry_type)
    safe_domain = _sanitize_domain(entry.domain)
    title = entry.title.strip()
    if not title or "\n" in title or "\r" in title or _CONTROL_CHAR_RE.search(title):
        raise ValueError(f"Invalid entry title for ATProto serialization: {entry.title!r}")
    if len(title) > MAX_TITLE_CHARS:
        raise ValueError(f"Entry title exceeds maximum length ({MAX_TITLE_CHARS}).")

    body = entry.body.strip()
    if "\x00" in body:
        raise ValueError("Entry body must not contain null bytes.")
    if len(body) > MAX_RECORD_BODY_CHARS:
        raise ValueError(f"Entry body exceeds maximum length ({MAX_RECORD_BODY_CHARS}).")

    status = entry.status.strip().lower() if entry.status else "active"
    if status not in _VALID_STATUSES:
        raise ValueError(f"Unsupported entry status: '{status}'.")

    confidence = str(entry.metadata.get("confidence", "medium")).strip().lower()
    if confidence not in _VALID_CONFIDENCES:
        confidence = "medium"

    record: dict[str, Any] = {
        "$type": validate_collection(collection),
        "type": valid_type,
        "domain": safe_domain,
        "title": title,
        "status": status,
        "confidence": confidence,
        "body": body,
    }

    if entry.tables:
        record["tables"] = list(entry.tables)
    if entry.aliases:
        record["aliases"] = list(entry.aliases)
    if entry.partition_by:
        record["partition_by"] = list(entry.partition_by)
    if entry.required_filters:
        record["required_filters"] = list(entry.required_filters)
    if entry.table_rules:
        record["table_rules"] = _serialize_table_rules(entry.table_rules)

    serialized_columns = _serialize_columns(entry.columns)
    if serialized_columns is not None:
        record["columns"] = serialized_columns

    for date_field in ("created", "validated", "deprecated"):
        raw_val = entry.metadata.get(date_field)
        if raw_val is not None and str(raw_val).strip():
            record[date_field] = str(raw_val).strip()

    effective_space = scope.space or entry.space
    if effective_space:
        record["space"] = effective_space

    if scope.authority and scope.authority != "local":
        record["authority"] = scope.authority

    record["contentHash"] = compute_content_hash(record)
    record["updatedAt"] = updated_at or datetime.now(timezone.utc).isoformat().replace(
        "+00:00", "Z"
    )
    return record


def _check_string_list(
    value: Any,
    *,
    field_name: str,
    max_items: int,
    max_item_len: int,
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
        if len(item) > max_item_len or _CONTROL_CHAR_RE.search(item):
            errors.append(f"'{field_name}[{idx}]' is invalid or exceeds {max_item_len} chars.")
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
    if rec_type is not None and rec_type != expected_collection:
        errors.append(
            f"Unexpected record $type '{rec_type}' (expected '{expected_collection}')."
        )

    for req_field in ("type", "domain", "title", "status", "body", "updatedAt"):
        if req_field not in record or record[req_field] is None:
            errors.append(f"Missing required field '{req_field}'.")

    entry_type = record.get("type")
    if not isinstance(entry_type, str) or entry_type.strip() not in VALID_ENTRY_TYPES:
        errors.append(f"Invalid 'type': {entry_type!r}.")

    domain = record.get("domain")
    if not isinstance(domain, str) or len(domain) > 128:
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
        or len(title) > MAX_TITLE_CHARS
        or "\n" in title
        or "\r" in title
        or _CONTROL_CHAR_RE.search(title)
    ):
        errors.append("Invalid 'title': must be a single-line non-empty string.")

    status = record.get("status")
    if not isinstance(status, str) or status.strip().lower() not in _VALID_STATUSES:
        errors.append(f"Invalid 'status': {status!r}.")

    confidence = record.get("confidence")
    if confidence is not None and (
        not isinstance(confidence, str) or confidence.strip().lower() not in _VALID_CONFIDENCES
    ):
        errors.append(f"Invalid 'confidence': {confidence!r}.")

    body = record.get("body")
    if not isinstance(body, str) or "\x00" in body or len(body) > MAX_RECORD_BODY_CHARS:
        errors.append(
            f"Invalid 'body': must be a string without null bytes (max {MAX_RECORD_BODY_CHARS} chars)."
        )

    updated_at = record.get("updatedAt")
    if not isinstance(updated_at, str) or not updated_at.strip() or len(updated_at) > 64:
        errors.append("Invalid 'updatedAt': must be an ISO/RFC 3339 datetime string.")

    _check_string_list(
        record.get("tables"),
        field_name="tables",
        max_items=MAX_TABLES,
        max_item_len=256,
        errors=errors,
    )
    _check_string_list(
        record.get("aliases"),
        field_name="aliases",
        max_items=MAX_ALIASES,
        max_item_len=256,
        errors=errors,
    )
    _check_string_list(
        record.get("partition_by"),
        field_name="partition_by",
        max_items=MAX_FILTERS,
        max_item_len=128,
        errors=errors,
    )
    _check_string_list(
        record.get("required_filters"),
        field_name="required_filters",
        max_items=MAX_FILTERS,
        max_item_len=128,
        errors=errors,
    )

    if "table_rules" in record and record["table_rules"] is not None:
        try:
            _deserialize_table_rules(record["table_rules"])
        except (ValueError, TypeError) as exc:
            errors.append(f"Invalid 'table_rules': {exc}")

    if "columns" in record and record["columns"] is not None:
        try:
            _deserialize_columns(record["columns"])
        except (ValueError, TypeError) as exc:
            errors.append(f"Invalid 'columns': {exc}")

    space = record.get("space")
    if space is not None and (
        not isinstance(space, str)
        or len(space) > MAX_SPACE_CHARS
        or _CONTROL_CHAR_RE.search(space)
        or ".." in space
        or "\\" in space
    ):
        errors.append(f"Invalid 'space': {space!r}.")

    authority = record.get("authority")
    if authority is not None and (
        not isinstance(authority, str)
        or len(authority) > MAX_DID_CHARS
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
    table_rules = _deserialize_table_rules(record.get("table_rules"))
    columns = _deserialize_columns(record.get("columns"))

    created = str(record.get("created") or date.today().isoformat()).strip()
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
        tables=tables,
        aliases=aliases,
        partition_by=partition_by or None,
        required_filters=required_filters or None,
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


class _HttpOnlyRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Redirect handler that refuses redirects to non-HTTP(S) schemes."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        parsed = urllib.parse.urlsplit(newurl)
        if parsed.scheme.lower() not in ("http", "https"):
            raise AtprotoTransportError(
                f"Refused redirect to unsupported URL scheme '{parsed.scheme}'."
            )
        return super().redirect_request(req, fp, code, msg, headers, newurl)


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
    data: bytes | None = None
    if json_body is not None:
        data = json.dumps(json_body, separators=(",", ":")).encode("utf-8")
        req_headers["Content-Type"] = "application/json"

    req = urllib.request.Request(url, data=data, headers=req_headers, method=method.upper())
    opener = urllib.request.build_opener(_HttpOnlyRedirectHandler())

    try:
        with opener.open(req, timeout=timeout) as resp:
            raw = resp.read(MAX_RESPONSE_BYTES + 1)
            if len(raw) > MAX_RESPONSE_BYTES:
                raise AtprotoTransportError(
                    f"XRPC response exceeded maximum allowed size ({MAX_RESPONSE_BYTES} bytes)."
                )
            status = int(resp.status)
            resp_headers = {k.lower(): v for k, v in resp.headers.items()}
            payload = json.loads(raw.decode("utf-8")) if raw.strip() else {}
            if not isinstance(payload, dict):
                raise AtprotoTransportError("XRPC response JSON must be an object.")
            return XrpcResponse(status_code=status, body=payload, headers=resp_headers)
    except urllib.error.HTTPError as exc:
        err_code = ""
        err_msg = f"HTTP {exc.code}"
        try:
            err_raw = exc.read(65536)
            err_json = json.loads(err_raw.decode("utf-8")) if err_raw else {}
            if isinstance(err_json, dict):
                err_code = str(err_json.get("error", ""))
                if err_json.get("message"):
                    err_msg = f"HTTP {exc.code}: {err_json['message']}"
                elif err_code:
                    err_msg = f"HTTP {exc.code}: {err_code}"
        except Exception:
            pass
        if exc.code in (401, 403):
            raise AtprotoAuthError(f"ATProto authentication failed ({err_msg}).") from None
        raise AtprotoTransportError(
            f"ATProto XRPC error ({err_msg}).",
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

        resp = self._transport(method, endpoint, headers, json_body, self.timeout_seconds)
        if resp.status_code in (401, 403):
            err_detail = str(resp.body.get("message") or resp.body.get("error") or resp.status_code)
            raise AtprotoAuthError(f"ATProto authentication failed: {err_detail}")
        if resp.status_code < 200 or resp.status_code >= 300:
            err_code = str(resp.body.get("error", ""))
            err_detail = str(resp.body.get("message") or err_code or f"HTTP {resp.status_code}")
            raise AtprotoTransportError(
                f"ATProto XRPC {nsid} failed ({resp.status_code}): {err_detail}",
                status_code=resp.status_code,
                error_code=err_code,
            )
        if not isinstance(resp.body, dict):
            raise AtprotoTransportError(f"ATProto XRPC {nsid} returned non-object JSON.")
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
        did = validate_did(str(body.get("did", "")))
        access_jwt = str(body.get("accessJwt", "")).strip()
        if not access_jwt:
            raise AtprotoAuthError("ATProto createSession response did not include accessJwt.")
        return AtprotoSession(
            did=did,
            handle=str(body.get("handle", identifier.strip())),
            access_jwt=access_jwt,
            refresh_jwt=str(body.get("refreshJwt", "")),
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
        records = body.get("records", [])
        if not isinstance(records, list):
            raise AtprotoTransportError("listRecords response 'records' must be a list.")
        next_cursor = body.get("cursor")
        return records, (str(next_cursor) if next_cursor else None)

    def iter_records(
        self,
        repo: str,
        collection: str,
        *,
        limit: int = 100,
        access_jwt: str | None = None,
    ) -> Iterator[dict[str, Any]]:
        """Paginate through all records in ``repo`` for ``collection``."""
        cursor: str | None = None
        seen_cursors: set[str] = set()
        for _ in range(MAX_LIST_PAGES):
            records, next_cursor = self.list_records(
                repo,
                collection,
                limit=limit,
                cursor=cursor,
                access_jwt=access_jwt,
            )
            for item in records:
                if isinstance(item, dict):
                    yield item
            if not next_cursor or next_cursor in seen_cursors:
                break
            seen_cursors.add(next_cursor)
            cursor = next_cursor

    def put_record(
        self,
        repo: str,
        collection: str,
        rkey: str,
        record: dict[str, Any],
        *,
        access_jwt: str,
        swap_record: str | None = None,
    ) -> dict[str, Any]:
        """Create or update a record via ``com.atproto.repo.putRecord``."""
        payload: dict[str, Any] = {
            "repo": validate_did(repo),
            "collection": validate_collection(collection),
            "rkey": validate_rkey(rkey),
            "record": record,
        }
        if swap_record:
            payload["swapRecord"] = swap_record
        return self._call(
            "POST",
            "com.atproto.repo.putRecord",
            json_body=payload,
            access_jwt=access_jwt,
        )

    def delete_record(
        self,
        repo: str,
        collection: str,
        rkey: str,
        *,
        access_jwt: str,
    ) -> dict[str, Any]:
        """Delete a record via ``com.atproto.repo.deleteRecord``."""
        return self._call(
            "POST",
            "com.atproto.repo.deleteRecord",
            json_body={
                "repo": validate_did(repo),
                "collection": validate_collection(collection),
                "rkey": validate_rkey(rkey),
            },
            access_jwt=access_jwt,
        )


def _assert_no_symlink_components(path: Path, *, stop_at: Path) -> None:
    """Reject symlinks on ``stop_at`` and any path component from ``stop_at`` down to ``path``."""
    if stop_at.is_symlink():
        raise ValueError(f"Symlinked knowledge directory is not allowed: {stop_at}")
    base = stop_at.resolve()
    try:
        rel = path.relative_to(stop_at)
    except ValueError:
        rel = path.resolve().relative_to(base)
    current = base
    for part in rel.parts:
        current = current / part
        if current.is_symlink():
            raise ValueError(f"Refusing to follow symlink inside knowledge store: {current}")


def _safe_write_text(dest: Path, text: str, *, base_dir: Path) -> None:
    """Write ``text`` to ``dest`` after rejecting symlinks and verifying containment."""
    _assert_no_symlink_components(dest, stop_at=base_dir)
    dest.parent.mkdir(parents=True, exist_ok=True)
    _assert_no_symlink_components(dest, stop_at=base_dir)
    resolved = _ensure_within(dest, base_dir)
    if resolved.is_symlink():
        raise ValueError(f"Refusing to overwrite symlink: {resolved}")
    resolved.write_text(text, encoding="utf-8")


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
    ) -> None:
        self._config = atproto_config
        authority = atproto_config.did or atproto_config.handle or "local"
        self._scope = KnowledgeScope(
            authority=authority,
            space=atproto_config.space or None,
            visibility=atproto_config.visibility,  # type: ignore[arg-type]
        )
        self._store = LocalMarkdownBackend(knowledge_dir, scope=self._scope)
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
    def remotes_dir(self) -> Path:
        return self.root / "remotes"

    @property
    def sync_state_path(self) -> Path:
        return self.root / "_sync" / "atproto_state.json"

    def _get_client(self) -> AtprotoXrpcClient:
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
        if not state_path.exists():
            return default_state
        try:
            _assert_no_symlink_components(state_path, stop_at=self.root)
            resolved = _ensure_within(state_path, self.root)
            raw = json.loads(resolved.read_text(encoding="utf-8"))
        except Exception as exc:
            logger.warning("Ignoring unreadable ATProto sync state ({}): {}", state_path, exc)
            return default_state
        if not isinstance(raw, dict):
            return default_state
        pushed = raw.get("pushed")
        pulled = raw.get("pulled")
        return {
            "version": _STATE_VERSION,
            "pushed": dict(pushed) if isinstance(pushed, dict) else {},
            "pulled": dict(pulled) if isinstance(pulled, dict) else {},
        }

    def _save_sync_state(self, state: dict[str, Any]) -> None:
        sanitized = {
            "version": _STATE_VERSION,
            "pushed": state.get("pushed", {}),
            "pulled": state.get("pulled", {}),
        }
        payload = json.dumps(sanitized, indent=2, sort_keys=True) + "\n"
        _safe_write_text(self.sync_state_path, payload, base_dir=self.root)

    def _iter_local_authored_entries(self) -> list[tuple[str, KnowledgeEntry]]:
        """Return ``(relative_posix_path, entry)`` for local entries under ``domains/`` only.

        Strictly excludes ``_staging/``, ``_validation/``, ``_sync/``, and ``remotes/``.
        """
        domains_dir = self._store.domains_dir
        if not domains_dir.exists():
            return []
        results: list[tuple[str, KnowledgeEntry]] = []
        for md_file in sorted(domains_dir.rglob("*.md")):
            try:
                _assert_no_symlink_components(md_file, stop_at=self.root)
                resolved = _ensure_within(md_file, domains_dir)
                rel = resolved.relative_to(self.root).as_posix()
                entry = _parse_md(str(resolved), strict_frontmatter=True)
            except Exception as exc:
                logger.warning("Skipping invalid local markdown file {}: {}", md_file, exc)
                continue
            results.append((rel, entry))
        return results

    def _remote_cache_path(
        self,
        *,
        repo_did: str,
        domain: str,
        rkey: str,
        space: str | None = None,
    ) -> Path:
        safe_did = _safe_fs_slug(repo_did, max_len=48, prefix="did")
        safe_domain = _sanitize_domain(domain)
        safe_rkey = _safe_fs_slug(rkey, max_len=80, prefix="rec")
        parts: list[str] = [safe_did]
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

    def _public_pds_warning(self, pds_url: str) -> str:
        return (
            f"WARNING: Publishing to public ATProto PDS ({pds_url}). "
            "Standard ATProto repo records are publicly readable on the network. "
            "Local _staging/ drafts are excluded. Avoid publishing sensitive or "
            "internal-only schema details unless you intend them to be public."
        )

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
    ) -> SyncReport:
        """Push locally authored active knowledge entries from ``domains/`` to ATProto."""
        pds_url = validate_pds_url(self._config.pds_url)
        collection = validate_collection(self._config.collection or LEXICON_ID)
        effective_scope = self._resolve_scope(space=space)
        public_pds = is_public_pds(pds_url, scope=effective_scope)

        if include_staged and public_pds:
            raise PublicDraftPublishError(
                f"Refusing to publish _staging/ drafts to public ATProto PDS ({pds_url}). "
                "Drafts in _staging/ may only be published to a private ATProto Space."
            )

        report = SyncReport(
            operation="push",
            pds_url=pds_url,
            scope=effective_scope,
            dry_run=dry_run,
        )

        if public_pds:
            warning_msg = self._public_pds_warning(pds_url)
            report.warnings.append(warning_msg)
            logger.warning("{}", warning_msg)

            effective_allow_public = (
                True if allow_public is None else bool(allow_public)
            )
            if not dry_run and not effective_allow_public:
                raise PublicPublishConfirmationRequired(
                    f"{warning_msg} Re-run with --yes / --allow-public (or --dry-run to preview)."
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
        existing_by_path: dict[str, str] = {
            str(meta.get("filepath", "")): rkey
            for rkey, meta in pushed_state.items()
            if isinstance(meta, dict) and meta.get("filepath")
        }

        session: AtprotoSession | None = None
        repo_did = self._config.did.strip() if self._config.did else ""
        if not dry_run:
            client = self._get_client()
            identifier = self._config.handle or self._config.did
            session = client.create_session(identifier, self._config.app_password)
            if repo_did and session.did != repo_did:
                raise AtprotoAuthError(
                    f"Authenticated DID '{session.did}' does not match configured DID '{repo_did}'."
                )
            repo_did = session.did
        elif repo_did:
            repo_did = validate_did(repo_did)

        push_scope = KnowledgeScope(
            authority=repo_did or effective_scope.authority,
            space=effective_scope.space,
            visibility=effective_scope.visibility,
        )
        report.scope = push_scope

        seen_rkeys: set[str] = set()
        for rel_path, entry in self._iter_local_authored_entries():
            status = entry.status.strip().lower()
            if entry.is_staged or status == "staged":
                if public_pds:
                    raise PublicDraftPublishError(
                        f"Refusing to publish staged entry '{rel_path}' to public PDS ({pds_url})."
                    )
                continue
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
            except ValueError as exc:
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

            rkey = (
                entry.metadata.get("atproto_rkey")
                or existing_by_path.get(rel_path)
                or derive_rkey(rel_path, domain=record["domain"], space=push_scope.space)
            )
            rkey = validate_rkey(str(rkey))
            seen_rkeys.add(rkey)

            prev = pushed_state.get(rkey)
            content_hash = record["contentHash"]
            if (
                isinstance(prev, dict)
                and prev.get("content_hash") == content_hash
                and prev.get("pds_url") == pds_url
                and prev.get("space") == push_scope.space
                and prev.get("collection") == collection
            ):
                report.skipped.append(
                    SyncItem(
                        rkey=rkey,
                        uri=str(prev.get("uri", "")),
                        authority=push_scope.authority,
                        space=push_scope.space,
                        domain=record["domain"],
                        title=record["title"],
                        filepath=rel_path,
                        action="unchanged",
                        reason="content hash unchanged since last push",
                    )
                )
                continue

            is_update = isinstance(prev, dict) and prev.get("pds_url") == pds_url
            if dry_run:
                planned_uri = (
                    f"at://{repo_did}/{collection}/{rkey}"
                    if repo_did
                    else f"at://{push_scope.authority}/{collection}/{rkey}"
                )
                report.pushed.append(
                    SyncItem(
                        rkey=rkey,
                        uri=planned_uri,
                        authority=push_scope.authority,
                        space=push_scope.space,
                        domain=record["domain"],
                        title=record["title"],
                        filepath=rel_path,
                        action="dry_run_update" if is_update else "dry_run_create",
                    )
                )
                continue

            assert session is not None
            client = self._get_client()
            resp = client.put_record(
                repo=repo_did,
                collection=collection,
                rkey=rkey,
                record=record,
                access_jwt=session.access_jwt,
            )
            uri = str(resp.get("uri") or f"at://{repo_did}/{collection}/{rkey}")
            cid = str(resp.get("cid", ""))
            pushed_state[rkey] = {
                "filepath": rel_path,
                "content_hash": content_hash,
                "uri": uri,
                "cid": cid,
                "pds_url": pds_url,
                "collection": collection,
                "authority": repo_did,
                "space": push_scope.space,
                "domain": record["domain"],
                "title": record["title"],
                "updated_at": record["updatedAt"],
            }
            report.pushed.append(
                SyncItem(
                    rkey=rkey,
                    uri=uri,
                    authority=repo_did,
                    space=push_scope.space,
                    domain=record["domain"],
                    title=record["title"],
                    filepath=rel_path,
                    action="updated" if is_update else "created",
                )
            )

        if prune_remote:
            for rkey, meta in list(pushed_state.items()):
                if not isinstance(meta, dict):
                    continue
                if (
                    meta.get("pds_url") != pds_url
                    or meta.get("collection") != collection
                    or meta.get("space") != push_scope.space
                ):
                    continue
                if rkey in seen_rkeys:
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
                            filepath=str(meta.get("filepath", "")),
                            action="dry_run_delete",
                        )
                    )
                else:
                    assert session is not None
                    client = self._get_client()
                    client.delete_record(
                        repo=repo_did,
                        collection=collection,
                        rkey=rkey,
                        access_jwt=session.access_jwt,
                    )
                    del pushed_state[rkey]
                    report.deleted.append(
                        SyncItem(
                            rkey=rkey,
                            uri=str(meta.get("uri", "")),
                            authority=repo_did,
                            space=meta.get("space"),
                            domain=str(meta.get("domain", "")),
                            title=str(meta.get("title", rkey)),
                            filepath=str(meta.get("filepath", "")),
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

    def pull(
        self,
        *,
        dids: list[str] | None = None,
        dry_run: bool = False,
        space: str | None = None,
    ) -> SyncReport:
        """Pull ATProto knowledge records into the offline local ``.sqlkeeper/`` cache."""
        pds_url = validate_pds_url(self._config.pds_url)
        collection = validate_collection(self._config.collection or LEXICON_ID)
        effective_scope = self._resolve_scope(space=space)
        target_dids = self._resolve_pull_dids(dids)
        allowset = {validate_did(d) for d in self._config.allowed_dids if d.strip()}
        allow_staged = not is_public_pds(pds_url, scope=effective_scope)

        report = SyncReport(
            operation="pull",
            pds_url=pds_url,
            scope=effective_scope,
            dry_run=dry_run,
        )

        client = self._get_client()
        access_jwt: str | None = None
        if (
            effective_scope.is_private
            and self._config.app_password
            and (self._config.handle or self._config.did)
        ):
            session = client.create_session(
                self._config.handle or self._config.did,
                self._config.app_password,
            )
            access_jwt = session.access_jwt

        state = self._load_sync_state()
        pushed_state: dict[str, dict[str, Any]] = state["pushed"]
        pulled_state: dict[str, dict[str, Any]] = state["pulled"]

        for target_did in target_dids:
            seen_uris_for_did: set[str] = set()
            for item in client.iter_records(
                target_did, collection, access_jwt=access_jwt
            ):
                raw_uri = str(item.get("uri", ""))
                raw_cid = str(item.get("cid", ""))
                raw_value = item.get("value")

                try:
                    uri_did, uri_collection, rkey = parse_at_uri(raw_uri)
                except (ValueError, AtprotoConfigError) as exc:
                    report.skipped.append(
                        SyncItem(
                            rkey="",
                            uri=raw_uri,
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

                if not isinstance(raw_value, dict):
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

                # Space filter when scoped to a specific ATProto Space
                record_space = (
                    str(raw_value["space"]).strip()
                    if isinstance(raw_value.get("space"), str)
                    and raw_value["space"].strip()
                    else None
                )
                if effective_scope.space and record_space != effective_scope.space:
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
                except ValueError as exc:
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

                seen_uris_for_did.add(raw_uri)
                remote_hash = compute_content_hash(raw_value)
                safe_domain = frontmatter["domain"]

                # Avoid duplicating locally-authored entries we pushed from this repo
                local_meta = pushed_state.get(rkey)
                if (
                    isinstance(local_meta, dict)
                    and local_meta.get("authority") == uri_did
                    and local_meta.get("filepath")
                ):
                    local_path = self.root / str(local_meta["filepath"])
                    if local_path.exists():
                        try:
                            _assert_no_symlink_components(local_path, stop_at=self.root)
                            resolved_local = _ensure_within(local_path, self.root)
                            local_entry = _parse_md(
                                str(resolved_local), strict_frontmatter=True
                            )
                            local_record = entry_to_atproto_record(
                                local_entry,
                                scope=KnowledgeScope(
                                    authority=uri_did,
                                    space=record_space,
                                    visibility=effective_scope.visibility,
                                ),
                                collection=collection,
                            )
                            local_hash = local_record["contentHash"]
                        except Exception:
                            local_hash = ""

                        if local_hash == remote_hash:
                            report.skipped.append(
                                SyncItem(
                                    rkey=rkey,
                                    uri=raw_uri,
                                    authority=uri_did,
                                    space=record_space,
                                    domain=safe_domain,
                                    title=title,
                                    filepath=str(local_meta["filepath"]),
                                    action="unchanged",
                                    reason="matches locally authored file",
                                )
                            )
                            continue
                        if local_hash == local_meta.get("content_hash"):
                            if dry_run:
                                report.pulled.append(
                                    SyncItem(
                                        rkey=rkey,
                                        uri=raw_uri,
                                        authority=uri_did,
                                        space=record_space,
                                        domain=safe_domain,
                                        title=title,
                                        filepath=str(local_meta["filepath"]),
                                        action="dry_run_update",
                                    )
                                )
                            else:
                                _safe_write_text(
                                    local_path,
                                    _render_md(frontmatter, title, body),
                                    base_dir=self.root,
                                )
                                self._store._invalidate_path(local_path)
                                local_meta["content_hash"] = remote_hash
                                local_meta["cid"] = raw_cid
                                report.pulled.append(
                                    SyncItem(
                                        rkey=rkey,
                                        uri=raw_uri,
                                        authority=uri_did,
                                        space=record_space,
                                        domain=safe_domain,
                                        title=title,
                                        filepath=str(local_meta["filepath"]),
                                        action="updated",
                                    )
                                )
                            continue
                        conflict_msg = (
                            f"Skipped remote update for {raw_uri}: local file "
                            f"{local_meta['filepath']} has unpushed modifications."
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
                                filepath=str(local_meta["filepath"]),
                                action="skipped",
                                reason="local file has unpushed modifications (conflict)",
                            )
                        )
                        continue

                dest = self._remote_cache_path(
                    repo_did=uri_did,
                    domain=safe_domain,
                    rkey=rkey,
                    space=record_space,
                )
                rel_dest = dest.relative_to(self.root).as_posix()
                prev_pulled = pulled_state.get(raw_uri)

                if (
                    isinstance(prev_pulled, dict)
                    and prev_pulled.get("content_hash") == remote_hash
                    and prev_pulled.get("filepath") == rel_dest
                    and dest.exists()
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

                is_update = isinstance(prev_pulled, dict) or dest.exists()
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

                # If domain or space changed for an existing URI, clean up the old cached file
                if (
                    isinstance(prev_pulled, dict)
                    and prev_pulled.get("filepath")
                    and prev_pulled["filepath"] != rel_dest
                ):
                    old_path = self.root / str(prev_pulled["filepath"])
                    try:
                        _assert_no_symlink_components(old_path, stop_at=self.root)
                        old_resolved = _ensure_within(old_path, self.remotes_dir)
                        if old_resolved.exists():
                            old_resolved.unlink()
                            self._store._invalidate_path(old_resolved)
                    except (ValueError, OSError):
                        pass

                _safe_write_text(
                    dest,
                    _render_md(frontmatter, title, body),
                    base_dir=self.remotes_dir,
                )
                self._store._invalidate_path(dest)
                pulled_state[raw_uri] = {
                    "filepath": rel_dest,
                    "content_hash": remote_hash,
                    "cid": raw_cid,
                    "rkey": rkey,
                    "authority": uri_did,
                    "collection": collection,
                    "space": record_space,
                    "domain": safe_domain,
                    "title": title,
                }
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

            # Prune cached remote files removed from the remote PDS for this DID & space
            for cached_uri, meta in list(pulled_state.items()):
                if not isinstance(meta, dict):
                    continue
                if meta.get("authority") != target_did or meta.get("collection") != collection:
                    continue
                if effective_scope.space and meta.get("space") != effective_scope.space:
                    continue
                if cached_uri in seen_uris_for_did:
                    continue
                rel_cached = str(meta.get("filepath", ""))
                if dry_run:
                    report.deleted.append(
                        SyncItem(
                            rkey=str(meta.get("rkey", "")),
                            uri=cached_uri,
                            authority=target_did,
                            space=meta.get("space"),
                            domain=str(meta.get("domain", "")),
                            title=str(meta.get("title", "")),
                            filepath=rel_cached,
                            action="dry_run_delete",
                        )
                    )
                    continue
                if rel_cached:
                    cached_path = self.root / rel_cached
                    try:
                        _assert_no_symlink_components(cached_path, stop_at=self.root)
                        resolved_cached = _ensure_within(cached_path, self.remotes_dir)
                        if resolved_cached.exists():
                            resolved_cached.unlink()
                            self._store._invalidate_path(resolved_cached)
                    except (ValueError, OSError):
                        pass
                del pulled_state[cached_uri]
                report.deleted.append(
                    SyncItem(
                        rkey=str(meta.get("rkey", "")),
                        uri=cached_uri,
                        authority=target_did,
                        space=meta.get("space"),
                        domain=str(meta.get("domain", "")),
                        title=str(meta.get("title", "")),
                        filepath=rel_cached,
                        action="deleted",
                    )
                )

        if not dry_run:
            self._save_sync_state(state)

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
        pds_url = validate_pds_url(self._config.pds_url)
        effective_scope = self._resolve_scope(space=space)
        combined = SyncReport(
            operation="sync",
            pds_url=pds_url,
            scope=effective_scope,
            dry_run=dry_run,
        )

        if not push_only:
            pull_report = self.pull(dids=dids, dry_run=dry_run, space=space)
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
    "validate_collection",
    "validate_did",
    "validate_lexicon_record",
    "validate_pds_url",
    "validate_rkey",
]
