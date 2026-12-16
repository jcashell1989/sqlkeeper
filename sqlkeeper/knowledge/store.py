"""Read/write/search git-backed knowledge markdown files with YAML frontmatter."""

from __future__ import annotations

import copy
import hashlib
import os
import re
import sqlite3
import stat
import threading
import urllib.parse
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Literal

import yaml

from sqlkeeper.assumptions import TableRule, rules_from_entries
from sqlkeeper.validator import normalize_table_name, table_matches

EntryType = Literal[
    "term_mapping",
    "join_pattern",
    "query_template",
    "gotcha",
    "column_semantic",
    "domain_catalog",
]

VALID_ENTRY_TYPES: frozenset[str] = frozenset(
    {
        "term_mapping",
        "join_pattern",
        "query_template",
        "gotcha",
        "column_semantic",
        "domain_catalog",
    }
)

_UNSAFE_DOMAIN_RE = re.compile(r"(\.\.|[/\\\x00])")
_QUOTED_PHRASE_RE = re.compile(r'"([^"]*)"')
_FTS_WORD_RE = re.compile(r"[^\W_]+", re.UNICODE)
_UNQUOTED_PART_RE = re.compile(r"[^\W_]+(?:[_-][^\W_]+)*", re.UNICODE)

# Column weights for SQLite FTS5 bm25():
# filepath (UNINDEXED), tables, aliases, title, domain, columns, body
_FTS_BM25_WEIGHTS: tuple[float, ...] = (0.0, 10.0, 8.0, 6.0, 4.0, 3.0, 1.0)


def _validate_entry_type(entry_type: str) -> str:
    cleaned = entry_type.strip()
    if cleaned not in VALID_ENTRY_TYPES:
        allowed = ", ".join(sorted(VALID_ENTRY_TYPES))
        raise ValueError(
            f"Unsupported entry_type '{entry_type}'. Must be one of: {allowed}"
        )
    return cleaned


def _sanitize_domain(domain: str) -> str:
    """Validate and normalize a domain name, rejecting path traversal attempts."""
    if not domain or not isinstance(domain, str):
        raise ValueError("Domain name must be a non-empty string")
    raw = domain.strip()
    if _UNSAFE_DOMAIN_RE.search(raw) or raw.startswith((".", "_")):
        raise ValueError(
            f"Invalid domain '{domain}': path traversal or reserved prefix is not allowed"
        )
    slug = re.sub(r"[^a-z0-9_-]+", "_", raw.lower()).strip("_-")
    if not slug or slug.startswith(("_", ".")):
        raise ValueError(f"Invalid domain '{domain}': cannot produce a safe directory name")
    return slug


def _slugify_title(title: str) -> str:
    """Produce a safe filesystem slug from an entry title."""
    if not title or not title.strip():
        raise ValueError("Entry title must be non-empty")
    slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
    return slug or "entry"


def _ensure_within(path: Path, base: Path) -> Path:
    """Verify that resolved ``path`` stays strictly inside resolved ``base``."""
    base_resolved = base.resolve()
    target_resolved = path.resolve()
    if target_resolved == base_resolved or not target_resolved.is_relative_to(base_resolved):
        raise ValueError(
            f"Path '{path}' escapes allowed directory '{base}'"
        )
    return target_resolved


def _assert_no_symlink_path(path: Path, *, label: str = "knowledge path") -> None:
    """Reject symlinks on ``path`` or any un-collapsed non-system path component."""
    raw = os.path.expanduser(str(path))
    if not raw:
        return
    if os.path.isabs(raw):
        p = Path(raw)
        cur = Path(p.anchor)
        segments = p.parts[1:]
    else:
        cur = Path.cwd()
        for anc in reversed((cur, *cur.parents)):
            if len(anc.parts) > 2 and anc.is_symlink():
                raise ValueError(f"Refusing to access symlinked {label}: {anc}")
        segments = Path(raw).parts

    for idx, part in enumerate(segments):
        if part in ("", "."):
            continue
        cur = cur / part
        is_final = idx == len(segments) - 1
        if part != ".." and (len(cur.parts) > 2 or is_final) and cur.is_symlink():
            raise ValueError(f"Refusing to access symlinked {label}: {cur}")


def _assert_no_symlink_inside(path: Path, *, root: Path, label: str = "knowledge store") -> None:
    """Reject symlinks on ``root`` or any component from ``root`` down to ``path``."""
    try:
        root_st = os.lstat(root)
    except (FileNotFoundError, NotADirectoryError):
        root_st = None
    if root_st is not None and stat.S_ISLNK(root_st.st_mode):
        raise ValueError(f"Refusing to access symlinked {label}: {root}")
    base = root.resolve()
    try:
        rel = path.relative_to(root)
    except ValueError:
        rel = path.relative_to(base)
    current = base
    for part in rel.parts:
        current = current / part
        try:
            st = os.lstat(current)
        except (FileNotFoundError, NotADirectoryError):
            break
        if stat.S_ISLNK(st.st_mode):
            raise ValueError(f"Refusing to follow symlink inside {label}: {current}")


def _unique_filepath(directory: Path, stem: str, suffix: str = ".md") -> Path:
    """Return a non-colliding filepath inside ``directory``."""
    candidate = directory / f"{stem}{suffix}"
    if not candidate.exists():
        return candidate
    counter = 2
    while True:
        candidate = directory / f"{stem}_{counter}{suffix}"
        if not candidate.exists():
            return candidate
        counter += 1


def _as_str_list(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, (list, tuple, set)):
        return [str(v) for v in value if str(v).strip()]
    return []


def _normalize_aliases(value: Any, *, strict: bool = False) -> list[str]:
    """Normalize optional alias strings, trimming whitespace and deduplicating.

    When ``strict=True``, rejects non-string values with ``ValueError`` (matching
    MCP tool schemas) while skipping blank/whitespace-only string entries.
    """
    if value is None:
        return []
    raw_items: list[str]
    if strict:
        if isinstance(value, str):
            raw_items = [value]
        elif isinstance(value, (list, tuple, set)):
            raw_items = []
            for item in value:
                if not isinstance(item, str):
                    raise TypeError(
                        f"aliases must be a list of strings (got {type(item).__name__})."
                    )
                raw_items.append(item)
        else:
            raise TypeError(
                f"aliases must be a list of strings (got {type(value).__name__})."
            )
    else:
        raw_items = _as_str_list(value)

    cleaned: list[str] = []
    seen: set[str] = set()
    for item in raw_items:
        text = item.strip()
        key = text.lower()
        if text and key not in seen:
            seen.add(key)
            cleaned.append(text)
    return cleaned


_ALLOWED_TABLE_RULE_KEYS: frozenset[str] = frozenset(
    {"partition_by", "required_filters", "restricted_columns", "pii_columns"}
)


def _dedup_str_list(*lists: list[str]) -> list[str]:
    """Merge string lists with case-insensitive deduplication, preserving order."""
    cleaned: list[str] = []
    seen: set[str] = set()
    for items in lists:
        for item in items:
            text = item.strip()
            key = text.lower()
            if text and key not in seen:
                seen.add(key)
                cleaned.append(text)
    return cleaned


def _normalize_entry_col_list(
    value: Any,
    *,
    field_name: str,
) -> list[str]:
    """Validate and normalize an entry-level column list (e.g. restricted_columns)."""
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{field_name} must contain non-empty column names.")
        return [cleaned]
    if isinstance(value, (list, tuple, set)):
        result: list[str] = []
        seen: set[str] = set()
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"{field_name} must be a list of non-empty strings."
                )
            text = item.strip()
            key = text.lower()
            if key not in seen:
                seen.add(key)
                result.append(text)
        return result
    raise ValueError(
        f"{field_name} must be a list of column names (got {type(value).__name__})."
    )


def _as_strict_str_list(value: Any, *, field_name: str, table: str) -> list[str]:
    """Validate and normalize a column list strictly (rejecting ints, dicts, booleans, etc.)."""
    if value is None:
        return []
    if isinstance(value, str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(
                f"table_rules['{table}']['{field_name}'] must contain non-empty column names."
            )
        return [cleaned]
    if isinstance(value, (list, tuple, set)):
        result: list[str] = []
        for item in value:
            if not isinstance(item, str) or not item.strip():
                raise ValueError(
                    f"table_rules['{table}']['{field_name}'] must be a list of non-empty strings."
                )
            result.append(item.strip())
        return result
    raise ValueError(
        f"table_rules['{table}']['{field_name}'] must be a list of column names (got {type(value).__name__})."
    )


def _normalize_table_rules(
    table_rules: dict[str, dict[str, Any]] | None,
    *,
    strict: bool = True,
) -> dict[str, dict[str, list[str]]]:
    """Validate and normalize per-table guardrail rules ({table: {partition_by, required_filters, restricted_columns}})."""
    if table_rules is None:
        return {}
    if not isinstance(table_rules, dict):
        if strict:
            raise ValueError(
                "table_rules must be a mapping of table name to "
                "{partition_by, required_filters, restricted_columns}."
            )
        return {}
    if not table_rules:
        return {}

    normalized: dict[str, dict[str, list[str]]] = {}
    for raw_table, raw_cfg in table_rules.items():
        if not isinstance(raw_table, str) or not raw_table.strip():
            if strict:
                raise ValueError("table_rules keys must be non-empty table names.")
            continue
        tbl = raw_table.strip()
        if not isinstance(raw_cfg, dict):
            if strict:
                raise ValueError(
                    f"table_rules['{tbl}'] must be a dict with 'partition_by', "
                    "'required_filters', and/or 'restricted_columns'."
                )
            continue
        unknown_keys = set(raw_cfg.keys()) - _ALLOWED_TABLE_RULE_KEYS
        if unknown_keys and strict:
            allowed = ", ".join(sorted(_ALLOWED_TABLE_RULE_KEYS))
            bad = ", ".join(sorted(str(k) for k in unknown_keys))
            raise ValueError(
                f"Unsupported key(s) in table_rules['{tbl}']: {bad}. Allowed keys: {allowed}"
            )
        entry_cfg: dict[str, list[str]] = {}
        if strict:
            p_by = _as_strict_str_list(
                raw_cfg.get("partition_by"), field_name="partition_by", table=tbl
            )
            r_flt = _as_strict_str_list(
                raw_cfg.get("required_filters"), field_name="required_filters", table=tbl
            )
            r_cols = _as_strict_str_list(
                raw_cfg.get("restricted_columns"), field_name="restricted_columns", table=tbl
            )
            p_cols = _as_strict_str_list(
                raw_cfg.get("pii_columns"), field_name="pii_columns", table=tbl
            )
        else:
            p_by = _as_str_list(raw_cfg.get("partition_by"))
            r_flt = _as_str_list(raw_cfg.get("required_filters"))
            r_cols = _as_str_list(raw_cfg.get("restricted_columns"))
            p_cols = _as_str_list(raw_cfg.get("pii_columns"))
        all_restricted = _dedup_str_list(r_cols, p_cols)
        if p_by:
            entry_cfg["partition_by"] = p_by
        if r_flt:
            entry_cfg["required_filters"] = r_flt
        if all_restricted:
            entry_cfg["restricted_columns"] = all_restricted
        if entry_cfg:
            normalized[tbl] = entry_cfg
        elif strict:
            raise ValueError(
                f"table_rules['{tbl}'] must specify at least one non-empty "
                "'partition_by', 'required_filters', or 'restricted_columns' column."
            )
    return normalized


def _merge_tables(
    tables: list[str] | None,
    table_rules: dict[str, dict[str, list[str]]],
) -> list[str]:
    """Combine explicit tables and table_rules keys with exact-normalized deduplication."""
    merged: list[str] = []
    seen: set[str] = set()
    for tbl in [*(tables or []), *table_rules.keys()]:
        cleaned = str(tbl).strip()
        norm = normalize_table_name(cleaned)
        if cleaned and norm and norm not in seen:
            seen.add(norm)
            merged.append(cleaned)
    return merged


def _validate_guardrail_scoping(
    tables: list[str],
    partition_by: list[str] | None,
    required_filters: list[str] | None,
    table_rules: dict[str, dict[str, list[str]]] | None = None,
    *,
    restricted_columns: list[str] | None = None,
) -> None:
    """Reject table-less, ambiguous entry-level, or unqualified per-table guardrails."""
    has_entry_guardrails = bool(
        _as_str_list(partition_by)
        or _as_str_list(required_filters)
        or _as_str_list(restricted_columns)
    )
    if has_entry_guardrails and len(tables) == 0:
        raise ValueError(
            "Entry-level partition_by/required_filters/restricted_columns require at least one "
            "table in `tables`; otherwise the guardrail rule would have no target table. "
            'Specify `tables=["<table_name>"]` or use `table_rules`.'
        )
    if has_entry_guardrails and len(tables) > 1:
        raise ValueError(
            "Entry-level partition_by/required_filters/restricted_columns cannot be applied when "
            "multiple tables are listed because they apply to every table in `tables`. Use "
            '`table_rules={"<table_name>": {"partition_by": [...], "required_filters": [...], '
            '"restricted_columns": [...]}}` to scope guardrails to specific tables.'
        )
    for rule_tbl in table_rules or {}:
        rule_norm = normalize_table_name(rule_tbl)
        matched_others = [
            t
            for t in tables
            if normalize_table_name(t) != rule_norm and table_matches(rule_tbl, t)
        ]
        if len(matched_others) > 1:
            matched_list = ", ".join(f"'{t}'" for t in matched_others)
            raise ValueError(
                f"Ambiguous table_rules key '{rule_tbl}' matches multiple listed tables "
                f"({matched_list}); qualify the key with its schema name."
            )


_CONTROL_CHAR_RE = re.compile(r"[\x00-\x1f\x7f]")
_VALID_VISIBILITIES: frozenset[str] = frozenset({"public", "private"})


@dataclass(frozen=True)
class KnowledgeScope:
    """Authority and optional space partition for knowledge storage and sync.

    Structured around authorities and spaces so ATProto Spaces can be layered
    in later for private personal drafts (``_staging/``) and permissioned
    team/org knowledge bases without breaking config or lexicon schemas.
    """

    authority: str = "local"
    space: str | None = None
    visibility: Literal["public", "private"] = "public"

    def __post_init__(self) -> None:
        if not isinstance(self.authority, str) or not self.authority.strip():
            raise ValueError("KnowledgeScope.authority must be a non-empty string.")
        cleaned_authority = self.authority.strip()
        if _CONTROL_CHAR_RE.search(cleaned_authority):
            raise ValueError("KnowledgeScope.authority must not contain control characters.")
        object.__setattr__(self, "authority", cleaned_authority)

        if self.space is not None:
            if not isinstance(self.space, str):
                raise TypeError(
                    f"KnowledgeScope.space must be a string or None (got {type(self.space).__name__})."
                )
            cleaned_space = self.space.strip()
            if not cleaned_space:
                object.__setattr__(self, "space", None)
            else:
                if _CONTROL_CHAR_RE.search(cleaned_space):
                    raise ValueError(
                        "KnowledgeScope.space must not contain control characters."
                    )
                if ".." in cleaned_space or "\\" in cleaned_space:
                    raise ValueError(
                        f"Invalid KnowledgeScope.space '{self.space}': path traversal is not allowed."
                    )
                object.__setattr__(self, "space", cleaned_space)

        cleaned_vis = str(self.visibility).strip().lower()
        if cleaned_vis not in _VALID_VISIBILITIES:
            allowed = ", ".join(sorted(_VALID_VISIBILITIES))
            raise ValueError(
                f"Invalid KnowledgeScope.visibility '{self.visibility}'. Must be one of: {allowed}"
            )
        object.__setattr__(self, "visibility", cleaned_vis)

    @property
    def is_private(self) -> bool:
        return self.visibility == "private"

    @property
    def is_space_scoped(self) -> bool:
        return self.space is not None

    def to_dict(self) -> dict[str, Any]:
        return {
            "authority": self.authority,
            "space": self.space,
            "visibility": self.visibility,
        }


@dataclass
class KnowledgeEntry:
    filepath: str
    title: str
    body: str
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def entry_type(self) -> str:
        return str(self.metadata.get("type", ""))

    @property
    def domain(self) -> str:
        return str(self.metadata.get("domain", ""))

    @property
    def tables(self) -> list[str]:
        return _as_str_list(self.metadata.get("tables"))

    @property
    def aliases(self) -> list[str]:
        return _normalize_aliases(self.metadata.get("aliases"))

    @property
    def partition_by(self) -> list[str]:
        return _as_str_list(self.metadata.get("partition_by"))

    @property
    def required_filters(self) -> list[str]:
        return _as_str_list(self.metadata.get("required_filters"))

    @property
    def restricted_columns(self) -> list[str]:
        return _dedup_str_list(
            _as_str_list(self.metadata.get("restricted_columns")),
            _as_str_list(self.metadata.get("pii_columns")),
        )

    @property
    def table_rules(self) -> dict[str, dict[str, list[str]]]:
        return _normalize_table_rules(self.metadata.get("table_rules"), strict=False)

    @property
    def columns(self) -> Any:
        return self.metadata.get("columns", [])

    @property
    def status(self) -> str:
        return str(self.metadata.get("status", "active"))

    @property
    def authority(self) -> str:
        raw = self.metadata.get("authority")
        return str(raw).strip() if raw is not None else ""

    @property
    def space(self) -> str | None:
        raw = self.metadata.get("space")
        if raw is None:
            return None
        cleaned = str(raw).strip()
        return cleaned or None

    @property
    def at_uri(self) -> str:
        raw = self.metadata.get("atproto_uri")
        return str(raw).strip() if raw is not None else ""

    @property
    def is_staged(self) -> bool:
        return "_staging" in Path(self.filepath).parts


def _normalize_pds_url_for_key(pds_url: str) -> str:
    """Normalize a PDS URL identically to ``validate_pds_url`` for cache-key derivation."""
    parsed = urllib.parse.urlsplit(pds_url.strip())
    scheme = parsed.scheme.lower()
    normalized_path = parsed.path.rstrip("/")
    return urllib.parse.urlunsplit((scheme, parsed.netloc, normalized_path, "", ""))


def pds_cache_key(pds_url: str) -> str:
    """Derive the deterministic ``remotes/<pds_key>/`` directory name for a PDS URL."""
    normalized = _normalize_pds_url_for_key(pds_url)
    digest = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    base = re.sub(r"[^a-z0-9-]+", "_", normalized.lower()).strip("_-")
    if not base or base[0] in (".", "_"):
        base = "pds"
    trimmed = base[:48].rstrip("_-") or "pds"
    return f"{trimmed}_{digest}"


@dataclass(frozen=True)
class RemoteReadPolicy:
    """Controls which cached entries under ``remotes/`` are visible on offline reads."""

    enabled: bool = False
    pds_url: str | None = None
    allowed_dids: frozenset[str] = frozenset()
    space: str | None = None
    collection: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "enabled", bool(self.enabled))
        cleaned_pds = (
            _normalize_pds_url_for_key(self.pds_url)
            if isinstance(self.pds_url, str) and self.pds_url.strip()
            else None
        )
        object.__setattr__(self, "pds_url", cleaned_pds)
        object.__setattr__(
            self,
            "allowed_dids",
            frozenset(str(d).strip() for d in self.allowed_dids if str(d).strip()),
        )
        cleaned_space = self.space.strip() if isinstance(self.space, str) and self.space.strip() else None
        object.__setattr__(self, "space", cleaned_space)
        cleaned_col = (
            self.collection.strip()
            if isinstance(self.collection, str) and self.collection.strip()
            else None
        )
        object.__setattr__(self, "collection", cleaned_col)

    @property
    def pds_key(self) -> str | None:
        """Normalized ``remotes/<pds_key>/`` directory segment for ``pds_url``."""
        return pds_cache_key(self.pds_url) if self.pds_url else None


def _parse_remote_at_uri(uri: str) -> tuple[str, str, str] | None:
    if not isinstance(uri, str) or not uri.startswith("at://"):
        return None
    parts = uri[len("at://") :].split("/")
    if len(parts) != 3 or not all(parts):
        return None
    return parts[0], parts[1], parts[2]


class KnowledgeStore:
    """Manages the git-backed knowledge directory (default local markdown backend)."""

    def __init__(
        self,
        knowledge_dir: str,
        *,
        scope: KnowledgeScope | None = None,
        remote_policy: RemoteReadPolicy | None = None,
        create_dirs: bool = True,
    ):
        self._raw_root = Path(knowledge_dir).expanduser()
        _assert_no_symlink_path(self._raw_root, label="knowledge_dir")
        self.root = self._raw_root.resolve()
        self._scope = scope or KnowledgeScope(
            authority="local", space=None, visibility="private"
        )
        self._remote_policy = remote_policy or RemoteReadPolicy(enabled=False)
        if create_dirs:
            self._ensure_dirs()
        self._fts_lock = threading.RLock()
        self._fts_conn: sqlite3.Connection | None = sqlite3.connect(
            ":memory:", check_same_thread=False
        )
        self._indexed_files: dict[str, tuple[int, int, int, int]] = {}
        self._entries_by_path: dict[str, KnowledgeEntry] = {}
        self._rowids_by_path: dict[str, int] = {}
        self._init_fts_schema()

    @property
    def scope(self) -> KnowledgeScope:
        return self._scope

    @property
    def remote_policy(self) -> RemoteReadPolicy:
        return self._remote_policy

    def _assert_safe_read_dirs(self) -> None:
        """Reject symlinks on knowledge_dir, domains/, and active remotes/ before reading."""
        _assert_no_symlink_path(self._raw_root, label="knowledge_dir")
        if self.domains_dir.is_symlink():
            raise ValueError(f"Refusing to access symlinked domains directory: {self.domains_dir}")
        remotes_dir = self.root / "remotes"
        if self._remote_policy.enabled and remotes_dir.is_symlink():
            raise ValueError(f"Refusing to access symlinked remotes directory: {remotes_dir}")

    def _is_remote_path(self, rel_parts: tuple[str, ...]) -> bool:
        return len(rel_parts) >= 2 and rel_parts[0] == "remotes"

    def _is_allowed_remote_entry(
        self,
        entry: KnowledgeEntry,
        *,
        rel_parts: tuple[str, ...] | None = None,
    ) -> bool:
        """Return True if a cached entry under ``remotes/`` matches the active RemoteReadPolicy."""
        if not self._remote_policy.enabled:
            return False
        if entry.status == "staged" or entry.is_staged:
            return False
        if rel_parts is None:
            try:
                resolved = _ensure_within(Path(entry.filepath), self.root)
                rel_parts = resolved.relative_to(self.root).parts
            except ValueError:
                return False
        if not self._is_remote_path(rel_parts):
            return False
        if self._remote_policy.pds_key is not None and (
            len(rel_parts) < 3 or rel_parts[1] != self._remote_policy.pds_key
        ):
            # Expected layout: remotes/<pds_key>/<did_key>/<col_key>/.../<file>.md
            return False
        entry_did = entry.authority
        if not entry_did or not entry_did.startswith("did:"):
            return False
        if entry.at_uri:
            parsed = _parse_remote_at_uri(entry.at_uri)
            if parsed is None:
                return False
            uri_did, uri_collection, _ = parsed
            if uri_did != entry_did:
                return False
            if self._remote_policy.collection and uri_collection != self._remote_policy.collection:
                return False
        if self._remote_policy.allowed_dids and entry_did not in self._remote_policy.allowed_dids:
            return False
        return self._remote_policy.space is None or entry.space == self._remote_policy.space

    def is_allowed_remote_entry(
        self,
        entry: KnowledgeEntry,
        *,
        rel_parts: tuple[str, ...] | None = None,
    ) -> bool:
        """Public wrapper for checking whether a cached remote entry matches ``remote_policy``."""
        return self._is_allowed_remote_entry(entry, rel_parts=rel_parts)

    def _init_fts_schema(self) -> None:
        with self._fts_lock:
            conn = self._ensure_fts_conn()
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
                    filepath UNINDEXED,
                    tables,
                    aliases,
                    title,
                    domain,
                    columns,
                    body,
                    tokenize = 'porter unicode61'
                )
                """
            )
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS phrase_probe USING fts5(
                    val,
                    tokenize = 'porter unicode61'
                )
                """
            )
            conn.commit()

    def _ensure_fts_conn(self) -> sqlite3.Connection:
        if self._fts_conn is None:
            self._fts_conn = sqlite3.connect(":memory:", check_same_thread=False)
            self._indexed_files.clear()
            self._entries_by_path.clear()
            self._rowids_by_path.clear()
            self._fts_conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS knowledge_fts USING fts5(
                    filepath UNINDEXED,
                    tables,
                    aliases,
                    title,
                    domain,
                    columns,
                    body,
                    tokenize = 'porter unicode61'
                )
                """
            )
            self._fts_conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS phrase_probe USING fts5(
                    val,
                    tokenize = 'porter unicode61'
                )
                """
            )
            self._fts_conn.commit()
        return self._fts_conn

    def close(self) -> None:
        """Close the in-memory SQLite FTS5 index connection."""
        with self._fts_lock:
            if self._fts_conn is not None:
                self._fts_conn.close()
                self._fts_conn = None
            self._indexed_files.clear()
            self._entries_by_path.clear()
            self._rowids_by_path.clear()

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass

    def _delete_fts_row(self, conn: sqlite3.Connection, path: str) -> bool:
        rowid = self._rowids_by_path.pop(path, None)
        if rowid is None:
            return False
        conn.execute("DELETE FROM knowledge_fts WHERE rowid = ?", (rowid,))
        return True

    def _invalidate_path(self, filepath: str | Path) -> None:
        resolved = str(Path(filepath).resolve())
        with self._fts_lock:
            self._indexed_files.pop(resolved, None)
            self._entries_by_path.pop(resolved, None)
            if self._fts_conn is not None and self._delete_fts_row(self._fts_conn, resolved):
                self._fts_conn.commit()

    def _sync_fts_index(self) -> None:
        """Synchronize the in-memory FTS5 index with active markdown files on disk."""
        with self._fts_lock:
            self._assert_safe_read_dirs()
            conn = self._ensure_fts_conn()
            disk_fingerprints: dict[str, tuple[int, int, int, int]] = {}
            is_remote_by_path: dict[str, bool] = {}
            rel_parts_by_path: dict[str, tuple[str, ...]] = {}

            if self.root.exists():
                for md_file in sorted(self.root.rglob("*.md")):
                    try:
                        _assert_no_symlink_inside(md_file, root=self.root)
                        resolved = _ensure_within(md_file, self.root)
                        rel_parts = resolved.relative_to(self.root).parts
                    except ValueError:
                        continue
                    dir_names = rel_parts[:-1]
                    # Skip _staging/, _validation/, and any other reserved _-prefixed directories
                    if any(part.startswith("_") for part in dir_names):
                        continue
                    is_remote = self._is_remote_path(rel_parts)
                    if is_remote and not self._remote_policy.enabled:
                        continue
                    if (
                        is_remote
                        and self._remote_policy.pds_key is not None
                        and (len(rel_parts) < 3 or rel_parts[1] != self._remote_policy.pds_key)
                    ):
                        continue
                    try:
                        st = resolved.stat()
                    except OSError:
                        continue
                    key = str(resolved)
                    disk_fingerprints[key] = (
                        st.st_mtime_ns,
                        st.st_ctime_ns,
                        st.st_size,
                        st.st_ino,
                    )
                    is_remote_by_path[key] = is_remote
                    rel_parts_by_path[key] = rel_parts

            dirty = False
            tracked_paths = (
                set(self._indexed_files.keys())
                | set(self._entries_by_path.keys())
                | set(self._rowids_by_path.keys())
            )
            removed = tracked_paths - set(disk_fingerprints.keys())
            for path in removed:
                if self._delete_fts_row(conn, path):
                    dirty = True
                self._indexed_files.pop(path, None)
                self._entries_by_path.pop(path, None)

            for path, fingerprint in disk_fingerprints.items():
                if self._indexed_files.get(path) == fingerprint:
                    continue
                if self._delete_fts_row(conn, path):
                    dirty = True
                try:
                    entry = _parse_md(path, strict_frontmatter=True)
                except Exception:
                    # Do not cache failed reads/parses so transient or malformed reads recover on next sync.
                    self._entries_by_path.pop(path, None)
                    self._indexed_files.pop(path, None)
                    continue

                allowed_entry = (
                    not is_remote_by_path.get(path, False)
                    or self._is_allowed_remote_entry(entry, rel_parts=rel_parts_by_path.get(path))
                )
                if allowed_entry and entry.status == "active" and not entry.is_staged:
                    cursor = conn.execute(
                        "INSERT INTO knowledge_fts "
                        "(filepath, tables, aliases, title, domain, columns, body) "
                        "VALUES (?, ?, ?, ?, ?, ?, ?)",
                        (
                            path,
                            _flatten_tables_text(entry),
                            " ".join(entry.aliases),
                            entry.title,
                            entry.domain,
                            _flatten_columns_text(entry.columns),
                            entry.body,
                        ),
                    )
                    assert cursor.lastrowid is not None
                    self._rowids_by_path[path] = int(cursor.lastrowid)
                    self._entries_by_path[path] = entry
                    dirty = True
                else:
                    self._entries_by_path.pop(path, None)

                self._indexed_files[path] = fingerprint

            if dirty:
                conn.commit()

    def _ensure_dirs(self) -> None:
        _assert_no_symlink_path(self._raw_root, label="knowledge_dir")
        for subdir in ("_staging", "_validation", "domains"):
            sub_path = self.root / subdir
            if sub_path.is_symlink():
                raise ValueError(f"Refusing to access symlinked {subdir} directory: {sub_path}")
            sub_path.mkdir(parents=True, exist_ok=True)

    @property
    def staging_dir(self) -> Path:
        return self.root / "_staging"

    @property
    def domains_dir(self) -> Path:
        return self.root / "domains"

    def search(self, query: str) -> list[KnowledgeEntry]:
        """SQLite FTS5 BM25 relevance search across active entries only.

        Scores matches across table identifiers, aliases, titles, domains, columns,
        and body, combining weighted BM25 scores with trailing table-segment and
        exact/phrase boosts. Automatically syncs with active markdown files on disk
        and excludes staged and deprecated entries.
        """
        query_stripped = query.strip()
        if not query_stripped:
            return []

        fts_query, required_phrases, or_terms = _parse_fts_query(query_stripped)
        if not fts_query:
            return []
        needs_boundary_check = bool(required_phrases) or any(" " in term for term in or_terms)

        with self._fts_lock:
            self._sync_fts_index()
            conn = self._ensure_fts_conn()
            weight_args = ", ".join(str(w) for w in _FTS_BM25_WEIGHTS)
            try:
                rows = conn.execute(
                    f"SELECT filepath, bm25(knowledge_fts, {weight_args}) "
                    "FROM knowledge_fts "
                    "WHERE knowledge_fts MATCH ?",
                    (fts_query,),
                ).fetchall()
            except sqlite3.OperationalError:
                return []

            results: list[tuple[float, str, str, KnowledgeEntry]] = []
            for filepath, raw_bm25 in rows:
                entry = self._entries_by_path.get(filepath)
                if entry is None:
                    continue
                if needs_boundary_check and not _entry_matches_query_clauses(
                    conn, entry, required_phrases, or_terms
                ):
                    continue
                bm25_score = -float(raw_bm25)
                boost = _compute_search_boost(entry, query_stripped)
                results.append(
                    (bm25_score + boost, entry.title.lower(), entry.filepath, entry)
                )

        results.sort(key=lambda item: (-item[0], item[1], item[2]))
        return [
            KnowledgeEntry(
                filepath=item[3].filepath,
                title=item[3].title,
                body=item[3].body,
                metadata=copy.deepcopy(item[3].metadata),
            )
            for item in results
        ]

    def get(
        self,
        topic: str | None = None,
        entry_type: str | None = None,
        domain: str | None = None,
        *,
        include_staged: bool = False,
        include_deprecated: bool = False,
    ) -> list[KnowledgeEntry]:
        """Filter knowledge entries by topic, entry_type, and domain.

        By default returns active entries only. Pass ``include_staged=True`` or
        ``include_deprecated=True`` to include other statuses.
        """
        entries = self._all_entries()
        filtered: list[KnowledgeEntry] = []
        for entry in entries:
            if entry.is_staged or entry.status == "staged":
                if not include_staged:
                    continue
            elif entry.status == "deprecated":
                if not include_deprecated:
                    continue
            elif entry.status != "active":
                continue

            if topic:
                topic_lower = topic.lower()
                if (
                    topic_lower not in entry.title.lower()
                    and topic_lower not in entry.body.lower()
                    and not any(topic_lower in alias.lower() for alias in entry.aliases)
                ):
                    continue
            if entry_type and entry.entry_type != entry_type:
                continue
            if domain and entry.domain != domain:
                continue
            filtered.append(entry)
        return filtered

    def get_table_rules(self) -> list[TableRule]:
        """Extract all guardrail TableRule entries from active knowledge files."""
        return rules_from_entries(self._active_entries())

    def get_known_tables(self) -> list[str]:
        """Return deduplicated list of all table names referenced in active knowledge."""
        tables: list[str] = []
        seen: set[str] = set()
        for entry in self._active_entries():
            for tbl in [*entry.tables, *entry.table_rules.keys()]:
                norm = normalize_table_name(tbl)
                if norm and norm not in seen:
                    seen.add(norm)
                    tables.append(tbl)
        return tables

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
        """Write a new active knowledge entry directly under domains/<domain>/."""
        valid_type = _validate_entry_type(entry_type)
        safe_domain = _sanitize_domain(domain)
        slug = _slugify_title(title)
        norm_aliases = _normalize_aliases(aliases, strict=True)
        norm_restricted = _normalize_entry_col_list(
            restricted_columns, field_name="restricted_columns"
        )
        norm_table_rules = _normalize_table_rules(table_rules, strict=True)
        effective_tables = _merge_tables(tables, norm_table_rules)
        _validate_guardrail_scoping(
            effective_tables,
            partition_by,
            required_filters,
            norm_table_rules,
            restricted_columns=norm_restricted,
        )
        timestamp = date.today().isoformat()

        _assert_no_symlink_path(self._raw_root, label="knowledge_dir")
        if self.domains_dir.is_symlink():
            raise ValueError(f"Refusing to access symlinked domains directory: {self.domains_dir}")
        domain_dir = _ensure_within(self.domains_dir / safe_domain, self.domains_dir)
        domain_dir.mkdir(parents=True, exist_ok=True)
        filepath = _ensure_within(_unique_filepath(domain_dir, f"{timestamp}_{slug}"), domain_dir)

        frontmatter = _build_frontmatter(
            entry_type=valid_type,
            domain=safe_domain,
            created=timestamp,
            validated=timestamp,
            status="active",
            confidence=confidence,
            tables=effective_tables,
            aliases=norm_aliases,
            partition_by=partition_by,
            required_filters=required_filters,
            restricted_columns=norm_restricted,
            table_rules=norm_table_rules,
            columns=columns,
        )

        filepath.write_text(_render_md(frontmatter, title, content))
        self._invalidate_path(filepath)
        return str(filepath)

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
        """Write a new entry to _staging/ for human review. Returns the filepath."""
        valid_type = _validate_entry_type(entry_type)
        safe_domain = _sanitize_domain(domain)
        slug = _slugify_title(title)
        norm_aliases = _normalize_aliases(aliases, strict=True)
        norm_restricted = _normalize_entry_col_list(
            restricted_columns, field_name="restricted_columns"
        )
        norm_table_rules = _normalize_table_rules(table_rules, strict=True)
        effective_tables = _merge_tables(tables, norm_table_rules)
        _validate_guardrail_scoping(
            effective_tables,
            partition_by,
            required_filters,
            norm_table_rules,
            restricted_columns=norm_restricted,
        )
        timestamp = date.today().isoformat()

        _assert_no_symlink_path(self._raw_root, label="knowledge_dir")
        if self.staging_dir.is_symlink():
            raise ValueError(f"Refusing to access symlinked _staging directory: {self.staging_dir}")
        self.staging_dir.mkdir(parents=True, exist_ok=True)
        filepath = _ensure_within(
            _unique_filepath(self.staging_dir, f"{timestamp}_{slug}"),
            self.staging_dir,
        )

        frontmatter = _build_frontmatter(
            entry_type=valid_type,
            domain=safe_domain,
            created=timestamp,
            validated=None,
            status="staged",
            confidence=confidence,
            tables=effective_tables,
            aliases=norm_aliases,
            partition_by=partition_by,
            required_filters=required_filters,
            restricted_columns=norm_restricted,
            table_rules=norm_table_rules,
            columns=columns,
        )

        filepath.write_text(_render_md(frontmatter, title, content))
        return str(filepath)

    def _resolve_staging_path(self, staging_file: str) -> Path:
        """Resolve a staged file path and guarantee it remains inside _staging/."""
        raw = Path(staging_file)
        if raw.is_absolute():
            candidate = raw
        elif raw.parent == Path("."):
            candidate = self.staging_dir / raw.name
        else:
            # Could be a relative path like ".sqlkeeper/_staging/foo.md" or "../evil"
            candidate = (self.staging_dir / raw) if not raw.exists() else raw
        return _ensure_within(candidate, self.staging_dir)

    def approve(self, staging_file: str) -> str:
        """Promote a staged entry from _staging/ into domains/<domain>/."""
        path = self._resolve_staging_path(staging_file)
        if not path.exists():
            raise FileNotFoundError(f"Staging file not found: {staging_file}")

        entry = _parse_md(str(path), strict_frontmatter=True)
        safe_domain = _sanitize_domain(entry.domain or "general")
        valid_type = _validate_entry_type(entry.entry_type or "term_mapping")
        norm_aliases = _normalize_aliases(entry.metadata.get("aliases"), strict=True)
        norm_restricted = _dedup_str_list(
            _normalize_entry_col_list(
                entry.metadata.get("restricted_columns"),
                field_name="restricted_columns",
            ),
            _normalize_entry_col_list(
                entry.metadata.get("pii_columns"),
                field_name="pii_columns",
            ),
        )
        norm_table_rules = _normalize_table_rules(
            entry.metadata.get("table_rules"), strict=True
        )
        effective_tables = _merge_tables(entry.tables, norm_table_rules)
        _validate_guardrail_scoping(
            effective_tables,
            entry.partition_by,
            entry.required_filters,
            norm_table_rules,
            restricted_columns=norm_restricted,
        )

        _assert_no_symlink_path(self._raw_root, label="knowledge_dir")
        if self.domains_dir.is_symlink():
            raise ValueError(f"Refusing to access symlinked domains directory: {self.domains_dir}")
        domain_dir = _ensure_within(self.domains_dir / safe_domain, self.domains_dir)
        domain_dir.mkdir(parents=True, exist_ok=True)
        dest = _ensure_within(_unique_filepath(domain_dir, path.stem, path.suffix), domain_dir)

        frontmatter = dict(entry.metadata)
        frontmatter.setdefault("created", date.today().isoformat())
        frontmatter["type"] = valid_type
        frontmatter["domain"] = safe_domain
        frontmatter["status"] = "active"
        frontmatter["validated"] = date.today().isoformat()
        frontmatter["confidence"] = entry.metadata.get("confidence", "medium")
        frontmatter["tables"] = effective_tables
        if norm_aliases:
            frontmatter["aliases"] = norm_aliases
        if norm_restricted:
            frontmatter.pop("pii_columns", None)
            frontmatter["restricted_columns"] = norm_restricted
        if norm_table_rules:
            frontmatter["table_rules"] = norm_table_rules

        dest.write_text(_render_md(frontmatter, entry.title, entry.body))
        path.unlink()
        self._invalidate_path(dest)
        return str(dest)

    def reject(self, staging_file: str) -> None:
        """Delete a staged entry (strictly contained within _staging/)."""
        path = self._resolve_staging_path(staging_file)
        if path.exists():
            path.unlink()

    def approve_by_title(self, title_query: str) -> list[str]:
        """Approve staged entries matching a title substring. Returns destination paths."""
        staged = self.list_staged()
        matches = [e for e in staged if title_query.lower() in e.title.lower()]
        if not matches:
            raise FileNotFoundError(f"No staged entries matching '{title_query}'")
        return [self.approve(entry.filepath) for entry in matches]

    def approve_all(self) -> list[str]:
        """Approve all staged entries. Returns list of destination paths."""
        staged = self.list_staged()
        if not staged:
            return []
        return [self.approve(entry.filepath) for entry in staged]

    def update_entry(self, title_query: str, new_content: str) -> str:
        """Update the body of an active knowledge entry matching title. Returns filepath."""
        matches = [
            e
            for e in self._active_entries()
            if title_query.lower() in e.title.lower()
        ]
        if not matches:
            raise FileNotFoundError(f"No active entries matching '{title_query}'")
        if len(matches) > 1:
            titles = [m.title for m in matches]
            raise ValueError(
                f"Multiple entries match '{title_query}': {titles}. Be more specific."
            )

        entry = matches[0]
        target = _ensure_within(Path(entry.filepath), self.root)
        norm_restricted = _dedup_str_list(
            _normalize_entry_col_list(
                entry.metadata.get("restricted_columns"),
                field_name="restricted_columns",
            ),
            _normalize_entry_col_list(
                entry.metadata.get("pii_columns"),
                field_name="pii_columns",
            ),
        )
        norm_table_rules = _normalize_table_rules(
            entry.metadata.get("table_rules"), strict=True
        )
        effective_tables = _merge_tables(entry.tables, norm_table_rules)
        _validate_guardrail_scoping(
            effective_tables,
            entry.partition_by,
            entry.required_filters,
            norm_table_rules,
            restricted_columns=norm_restricted,
        )
        entry.metadata["validated"] = date.today().isoformat()

        target.write_text(_render_md(dict(entry.metadata), entry.title, new_content))
        self._invalidate_path(target)
        return str(target)

    def deprecate(self, title_query: str) -> str:
        """Mark an active entry as deprecated. Returns filepath."""
        matches = [
            e
            for e in self._active_entries()
            if title_query.lower() in e.title.lower()
        ]
        if not matches:
            raise FileNotFoundError(f"No active entries matching '{title_query}'")
        if len(matches) > 1:
            titles = [m.title for m in matches]
            raise ValueError(
                f"Multiple entries match '{title_query}': {titles}. Be more specific."
            )

        entry = matches[0]
        target = _ensure_within(Path(entry.filepath), self.root)
        entry.metadata["status"] = "deprecated"
        entry.metadata["deprecated"] = date.today().isoformat()

        target.write_text(_render_md(dict(entry.metadata), entry.title, entry.body))
        self._invalidate_path(target)
        return str(target)

    def list_staged(self) -> list[KnowledgeEntry]:
        """List all entries in _staging/."""
        _assert_no_symlink_path(self._raw_root, label="knowledge_dir")
        if self.staging_dir.is_symlink():
            raise ValueError(f"Refusing to access symlinked _staging directory: {self.staging_dir}")
        entries = []
        if not self.staging_dir.exists():
            return entries
        for f in sorted(self.staging_dir.glob("*.md")):
            try:
                _assert_no_symlink_inside(f, root=self.root)
                _ensure_within(f, self.staging_dir)
                entries.append(_parse_md(str(f)))
            except Exception:
                continue
        return entries

    def _active_entries(self) -> list[KnowledgeEntry]:
        """Load only active, non-staged knowledge entries."""
        return [
            e
            for e in self._all_entries()
            if e.status == "active" and not e.is_staged
        ]

    def _all_entries(self) -> list[KnowledgeEntry]:
        """Load all knowledge entries inside self.root (skipping _validation/ etc.)."""
        self._assert_safe_read_dirs()
        if not self.root.exists():
            return []
        entries = []
        for md_file in sorted(self.root.rglob("*.md")):
            try:
                _assert_no_symlink_inside(md_file, root=self.root)
                resolved = _ensure_within(md_file, self.root)
                rel_parts = resolved.relative_to(self.root).parts
            except ValueError:
                continue
            dir_names = rel_parts[:-1]
            if any(part.startswith("_") and part != "_staging" for part in dir_names):
                continue
            is_remote = self._is_remote_path(rel_parts)
            if is_remote and not self._remote_policy.enabled:
                continue
            if (
                is_remote
                and self._remote_policy.pds_key is not None
                and (len(rel_parts) < 3 or rel_parts[1] != self._remote_policy.pds_key)
            ):
                continue
            try:
                entry = _parse_md(str(resolved), strict_frontmatter=is_remote)
            except Exception:
                continue
            if is_remote and not self._is_allowed_remote_entry(entry, rel_parts=rel_parts):
                continue
            entries.append(entry)
        return entries


def _iter_table_strings(entry: KnowledgeEntry) -> list[str]:
    names: list[str] = []
    seen: set[str] = set()
    for tbl in [*entry.tables, *entry.table_rules.keys()]:
        cleaned = str(tbl).strip()
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            names.append(cleaned)
    return names


def _iter_column_strings(columns: Any) -> list[str]:
    parts: list[str] = []
    if isinstance(columns, list):
        parts.extend(str(col).strip() for col in columns if str(col).strip())
    elif isinstance(columns, dict):
        for tbl_cols in columns.values():
            if isinstance(tbl_cols, list):
                parts.extend(str(col).strip() for col in tbl_cols if str(col).strip())
            elif isinstance(tbl_cols, str) and tbl_cols.strip():
                parts.append(tbl_cols.strip())
    elif isinstance(columns, str) and columns.strip():
        parts.append(columns.strip())
    return parts


def _flatten_tables_text(entry: KnowledgeEntry) -> str:
    """Flatten table names from entry.tables and entry.table_rules for FTS indexing."""
    return " ".join(_iter_table_strings(entry))


def _flatten_columns_text(columns: Any) -> str:
    """Flatten list or per-table dict column metadata into space-separated text."""
    return " ".join(_iter_column_strings(columns))


def _extract_quoted_phrase_clauses(query: str) -> list[str]:
    """Extract normalized FTS5 phrase clauses from balanced double-quoted spans."""
    phrases: list[str] = []
    seen: set[str] = set()
    for match in _QUOTED_PHRASE_RE.finditer(query):
        words = _FTS_WORD_RE.findall(match.group(1))
        if words:
            clause = '"' + " ".join(words) + '"'
            key = clause.lower()
            if key not in seen:
                seen.add(key)
                phrases.append(clause)
    return phrases


def _entry_matches_query_clauses(
    conn: sqlite3.Connection,
    entry: KnowledgeEntry,
    required_phrases: list[str],
    or_terms: list[str],
) -> bool:
    """Verify phrase and multi-word identifier clauses match within individual field values.

    - Every clause in ``required_phrases`` must match at least one single field value (AND).
    - When ``or_terms`` is non-empty, at least one clause in ``or_terms`` must match
      at least one single field value (OR).
    """
    field_values = [
        v
        for v in (
            entry.title,
            entry.domain,
            entry.body,
            *entry.aliases,
            *_iter_table_strings(entry),
            *_iter_column_strings(entry.columns),
        )
        if v and v.strip()
    ]
    if not field_values:
        return False
    conn.execute("DELETE FROM phrase_probe")
    conn.executemany("INSERT INTO phrase_probe(val) VALUES (?)", [(v,) for v in field_values])
    try:
        for clause in required_phrases:
            hit = conn.execute(
                "SELECT 1 FROM phrase_probe WHERE phrase_probe MATCH ? LIMIT 1",
                (clause,),
            ).fetchone()
            if hit is None:
                return False
        if or_terms:
            or_clause = " OR ".join(or_terms)
            hit = conn.execute(
                "SELECT 1 FROM phrase_probe WHERE phrase_probe MATCH ? LIMIT 1",
                (or_clause,),
            ).fetchone()
            if hit is None:
                return False
        return True
    finally:
        conn.execute("DELETE FROM phrase_probe")


def _parse_fts_query(query: str) -> tuple[str | None, list[str], list[str]]:
    """Parse arbitrary user text into ``(fts_match_expr, required_phrases, or_terms)``."""
    phrases = _extract_quoted_phrase_clauses(query)
    remainder = _QUOTED_PHRASE_RE.sub(" ", query).replace('"', " ")

    terms: list[str] = []
    seen_terms: set[str] = set()
    for part in _UNQUOTED_PART_RE.findall(remainder):
        words = _FTS_WORD_RE.findall(part)
        if not words:
            continue
        clause = '"' + " ".join(words) + '"'
        key = clause.lower()
        if key not in seen_terms:
            seen_terms.add(key)
            terms.append(clause)

    if not phrases and not terms:
        return None, [], []
    if phrases and not terms:
        return " AND ".join(phrases), phrases, []
    if terms and not phrases:
        return " OR ".join(terms), [], terms
    return f"({' AND '.join(phrases)}) AND ({' OR '.join(terms)})", phrases, terms


def _build_fts_query(query: str) -> str | None:
    """Build a safe SQLite FTS5 MATCH query from arbitrary user text."""
    fts_query, _, _ = _parse_fts_query(query)
    return fts_query


def _contains_phrase(haystack: str, needle: str) -> bool:
    """Return True if ``needle`` appears in ``haystack`` on alphanumeric boundaries."""
    if not haystack or not needle:
        return False
    pattern = rf"(?<![^\W_]){re.escape(needle)}(?![^\W_])"
    return bool(re.search(pattern, haystack))


def _compute_search_boost(entry: KnowledgeEntry, query: str) -> float:
    """Compute structural relevance boosts layered on top of SQLite FTS5 BM25.

    Boosts trailing table-segment matches (e.g. querying ``orders`` or
    ``sales.orders`` against ``analytics.sales.orders``), exact/phrase alias
    matches, exact/phrase title matches, exact domain matches, and multi-word
    body phrase matches.
    """
    boost = 0.0
    query_lower = query.strip().lower()
    clean_lower = query_lower
    if len(clean_lower) >= 2 and clean_lower[0] == '"' and clean_lower[-1] == '"':
        clean_lower = clean_lower[1:-1].strip()

    query_norm_table = normalize_table_name(clean_lower)
    raw_tokens = [
        tok.strip('"`[](),;:')
        for tok in clean_lower.split()
        if tok.strip('"`[](),;:')
    ]

    # 1. Trailing table-segment matching (highest structural signal)
    exact_table_match = False
    trailing_table_match = False
    token_qualified_table_match = False
    token_unqualified_table_match = False

    for tbl in [*entry.tables, *entry.table_rules.keys()]:
        norm = normalize_table_name(tbl)
        if not norm:
            continue
        if query_norm_table and query_norm_table == norm:
            exact_table_match = True
            trailing_table_match = True
            break
        if table_matches(clean_lower, norm):
            trailing_table_match = True
        elif len(raw_tokens) > 1:
            for tok in raw_tokens:
                if table_matches(tok, norm):
                    if "." in tok:
                        token_qualified_table_match = True
                    else:
                        token_unqualified_table_match = True

    if exact_table_match:
        boost += 24.0
    elif trailing_table_match:
        boost += 20.0
    elif token_qualified_table_match:
        boost += 12.0
    elif token_unqualified_table_match:
        boost += 6.0

    # 2. Alias matching
    alias_boost = 0.0
    for alias in entry.aliases:
        alias_lower = alias.lower()
        if not alias_lower:
            continue
        if clean_lower == alias_lower:
            alias_boost = max(alias_boost, 18.0)
        elif _contains_phrase(clean_lower, alias_lower):
            alias_boost = max(alias_boost, 10.0)
        elif len(clean_lower) >= 2 and _contains_phrase(alias_lower, clean_lower):
            alias_boost = max(alias_boost, 6.0)
    boost += alias_boost

    # 3. Title matching
    title_lower = entry.title.lower()
    if title_lower:
        if clean_lower == title_lower:
            boost += 16.0
        elif len(clean_lower) >= 2 and _contains_phrase(title_lower, clean_lower):
            boost += 8.0

    # 4. Exact domain matching
    domain_lower = entry.domain.lower()
    if domain_lower and clean_lower == domain_lower:
        boost += 8.0

    # 5. Multi-word phrase match in body
    if len(_FTS_WORD_RE.findall(clean_lower)) >= 2 and _contains_phrase(
        entry.body.lower(), clean_lower
    ):
        boost += 4.0

    return boost


def _build_frontmatter(
    *,
    entry_type: str,
    domain: str,
    created: str | None,
    validated: str | None,
    status: str,
    confidence: str,
    tables: list[str],
    aliases: list[str] | None = None,
    partition_by: list[str] | None = None,
    required_filters: list[str] | None = None,
    restricted_columns: list[str] | None = None,
    table_rules: dict[str, dict[str, list[str]]] | None = None,
    columns: list[str] | dict[str, Any] | None = None,
) -> dict[str, Any]:
    fm: dict[str, Any] = {
        "type": entry_type,
        "domain": domain,
    }
    if created is not None:
        fm["created"] = created
    fm["validated"] = validated
    fm["status"] = status
    fm["confidence"] = confidence
    fm["tables"] = list(tables)
    norm_aliases = _normalize_aliases(aliases)
    if norm_aliases:
        fm["aliases"] = norm_aliases
    if partition_by:
        fm["partition_by"] = list(partition_by)
    if required_filters:
        fm["required_filters"] = list(required_filters)
    if restricted_columns:
        fm["restricted_columns"] = list(restricted_columns)
    if table_rules:
        fm["table_rules"] = table_rules
    if columns:
        fm["columns"] = columns
    return fm


def _render_md(frontmatter: dict[str, Any], title: str, body: str) -> str:
    return (
        f"---\n{yaml.safe_dump(frontmatter, default_flow_style=False, sort_keys=False)}---\n"
        f"# {title}\n\n{body.strip()}\n"
    )


def _is_frontmatter_delimiter(line: str) -> bool:
    """Return True if ``line`` is a column-zero ``---`` YAML frontmatter delimiter."""
    return line.rstrip("\r\n").rstrip(" \t") == "---"


def _split_frontmatter_lines(text: str) -> tuple[str | None, str, bool]:
    """Split YAML frontmatter bounded by column-zero ``---`` lines from Markdown body.

    Returns ``(frontmatter_text, body_text, unterminated)``.
    """
    lines = text.splitlines(keepends=True)
    if not lines or not _is_frontmatter_delimiter(lines[0]):
        return None, text, False
    for idx in range(1, len(lines)):
        if _is_frontmatter_delimiter(lines[idx]):
            fm_text = "".join(lines[1:idx])
            body_text = "".join(lines[idx + 1 :])
            return fm_text, body_text, False
    return None, text, True


def _parse_md(filepath: str, *, strict_frontmatter: bool = False) -> KnowledgeEntry:
    """Parse a markdown file with optional YAML frontmatter."""
    text = Path(filepath).read_text(encoding="utf-8-sig")
    if strict_frontmatter:
        stripped_text = text.strip()
        if not stripped_text or stripped_text in {"-", "--"}:
            raise ValueError(f"Incomplete or empty knowledge file read: {filepath}")
        first_line = text.splitlines()[0].rstrip(" \t")
        if first_line in {"-", "--"}:
            raise ValueError(f"Truncated opening frontmatter delimiter in {filepath}")
    metadata: dict[str, Any] = {}
    body = text

    fm_text, body_text, unterminated = _split_frontmatter_lines(text)
    if unterminated and strict_frontmatter:
        raise ValueError(f"Unterminated YAML frontmatter in {filepath}")
    if fm_text is not None:
        try:
            loaded = yaml.safe_load(fm_text)
        except yaml.YAMLError:
            if strict_frontmatter:
                raise
            loaded = None
        if isinstance(loaded, dict):
            metadata = loaded
        elif strict_frontmatter and loaded is not None:
            raise ValueError(f"YAML frontmatter in {filepath} must be a mapping.")
        body = body_text.strip()

    title = ""
    for line in body.split("\n"):
        if line.startswith("# "):
            title = line[2:].strip()
            break

    if not title:
        title = Path(filepath).stem.replace("_", " ").title()

    return KnowledgeEntry(
        filepath=filepath,
        title=title,
        body=_strip_leading_h1(body, title),
        metadata=metadata,
    )


def _strip_leading_h1(body: str, title: str) -> str:
    """Remove a leading H1 heading that duplicates the entry title."""
    stripped = body.lstrip()
    pattern = rf"^#\s+{re.escape(title)}\s*\n"
    new_body = re.sub(pattern, "", stripped, count=1)
    return new_body.lstrip("\n")


LocalMarkdownBackend = KnowledgeStore
