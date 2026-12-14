"""Read/write/search git-backed knowledge markdown files with YAML frontmatter."""

from __future__ import annotations

import re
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

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_UNSAFE_DOMAIN_RE = re.compile(r"(\.\.|[/\\\x00])")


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


_ALLOWED_TABLE_RULE_KEYS: frozenset[str] = frozenset({"partition_by", "required_filters"})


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
    """Validate and normalize per-table guardrail rules ({table: {partition_by, required_filters}})."""
    if table_rules is None:
        return {}
    if not isinstance(table_rules, dict):
        if strict:
            raise ValueError(
                "table_rules must be a mapping of table name to {partition_by, required_filters}."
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
                    f"table_rules['{tbl}'] must be a dict with 'partition_by' and/or 'required_filters'."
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
        else:
            p_by = _as_str_list(raw_cfg.get("partition_by"))
            r_flt = _as_str_list(raw_cfg.get("required_filters"))
        if p_by:
            entry_cfg["partition_by"] = p_by
        if r_flt:
            entry_cfg["required_filters"] = r_flt
        if entry_cfg:
            normalized[tbl] = entry_cfg
        elif strict:
            raise ValueError(
                f"table_rules['{tbl}'] must specify at least one non-empty 'partition_by' or 'required_filters' column."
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
) -> None:
    """Reject ambiguous entry-level or unqualified per-table guardrails on multi-table entries."""
    has_entry_guardrails = bool(_as_str_list(partition_by) or _as_str_list(required_filters))
    if has_entry_guardrails and len(tables) > 1:
        raise ValueError(
            "Entry-level partition_by/required_filters cannot be applied when multiple tables "
            "are listed because they apply to every table in `tables`. Use "
            "`table_rules={\"<table_name>\": {\"partition_by\": [...], \"required_filters\": [...]}}` "
            "to scope guardrails to specific tables."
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
    def partition_by(self) -> list[str]:
        return _as_str_list(self.metadata.get("partition_by"))

    @property
    def required_filters(self) -> list[str]:
        return _as_str_list(self.metadata.get("required_filters"))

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
    def is_staged(self) -> bool:
        return "_staging" in Path(self.filepath).parts


class KnowledgeStore:
    """Manages the git-backed knowledge directory."""

    def __init__(self, knowledge_dir: str):
        self.root = Path(knowledge_dir).resolve()
        self._ensure_dirs()

    def _ensure_dirs(self) -> None:
        for subdir in ("_staging", "_validation", "domains"):
            (self.root / subdir).mkdir(parents=True, exist_ok=True)

    @property
    def staging_dir(self) -> Path:
        return self.root / "_staging"

    @property
    def domains_dir(self) -> Path:
        return self.root / "domains"

    def search(self, query: str) -> list[KnowledgeEntry]:
        """Tokenized relevance search across active entries only.

        Scores matches across table identifiers, titles, domains, columns, and body.
        Excludes staged and deprecated entries.
        """
        query_stripped = query.strip()
        if not query_stripped:
            return []

        query_lower = query_stripped.lower()
        query_tokens = _TOKEN_RE.findall(query_lower)
        if not query_tokens:
            return []

        results: list[tuple[int, str, str, KnowledgeEntry]] = []

        for entry in self._active_entries():
            score = _score_entry(entry, query_lower, query_tokens)
            if score > 0:
                results.append((score, entry.title.lower(), entry.filepath, entry))

        results.sort(key=lambda item: (-item[0], item[1], item[2]))
        return [item[3] for item in results]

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
                if topic_lower not in entry.title.lower() and topic_lower not in entry.body.lower():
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
        partition_by: list[str] | None = None,
        required_filters: list[str] | None = None,
        table_rules: dict[str, dict[str, Any]] | None = None,
        columns: list[str] | dict[str, Any] | None = None,
        confidence: str = "medium",
    ) -> str:
        """Write a new active knowledge entry directly under domains/<domain>/."""
        valid_type = _validate_entry_type(entry_type)
        safe_domain = _sanitize_domain(domain)
        slug = _slugify_title(title)
        norm_table_rules = _normalize_table_rules(table_rules, strict=True)
        effective_tables = _merge_tables(tables, norm_table_rules)
        _validate_guardrail_scoping(
            effective_tables, partition_by, required_filters, norm_table_rules
        )
        timestamp = date.today().isoformat()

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
            partition_by=partition_by,
            required_filters=required_filters,
            table_rules=norm_table_rules,
            columns=columns,
        )

        filepath.write_text(_render_md(frontmatter, title, content))
        return str(filepath)

    def propose(
        self,
        entry_type: str,
        domain: str,
        title: str,
        content: str,
        tables: list[str] | None = None,
        *,
        partition_by: list[str] | None = None,
        required_filters: list[str] | None = None,
        table_rules: dict[str, dict[str, Any]] | None = None,
        columns: list[str] | dict[str, Any] | None = None,
        confidence: str = "medium",
    ) -> str:
        """Write a new entry to _staging/ for human review. Returns the filepath."""
        valid_type = _validate_entry_type(entry_type)
        safe_domain = _sanitize_domain(domain)
        slug = _slugify_title(title)
        norm_table_rules = _normalize_table_rules(table_rules, strict=True)
        effective_tables = _merge_tables(tables, norm_table_rules)
        _validate_guardrail_scoping(
            effective_tables, partition_by, required_filters, norm_table_rules
        )
        timestamp = date.today().isoformat()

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
            partition_by=partition_by,
            required_filters=required_filters,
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

        entry = _parse_md(str(path))
        safe_domain = _sanitize_domain(entry.domain or "general")
        valid_type = _validate_entry_type(entry.entry_type or "term_mapping")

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
        frontmatter["tables"] = entry.tables

        dest.write_text(_render_md(frontmatter, entry.title, entry.body))
        path.unlink()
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
        entry.metadata["validated"] = date.today().isoformat()

        target.write_text(_render_md(dict(entry.metadata), entry.title, new_content))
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
        return str(target)

    def list_staged(self) -> list[KnowledgeEntry]:
        """List all entries in _staging/."""
        entries = []
        if not self.staging_dir.exists():
            return entries
        for f in sorted(self.staging_dir.glob("*.md")):
            try:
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
        entries = []
        for md_file in sorted(self.root.rglob("*.md")):
            try:
                resolved = _ensure_within(md_file, self.root)
                rel_parts = resolved.relative_to(self.root).parts
            except ValueError:
                continue
            dir_names = rel_parts[:-1]
            if any(part.startswith("_") and part != "_staging" for part in dir_names):
                continue
            try:
                entries.append(_parse_md(str(resolved)))
            except Exception:
                continue
        return entries


def _score_entry(
    entry: KnowledgeEntry,
    query_lower: str,
    query_tokens: list[str],
) -> int:
    """Compute tokenized relevance score across tables, title, domain, columns, and body."""
    score = 0
    unique_tokens = set(query_tokens)

    title_lower = entry.title.lower()
    title_tokens = set(_TOKEN_RE.findall(title_lower))

    domain_lower = entry.domain.lower()
    domain_tokens = set(_TOKEN_RE.findall(domain_lower))

    body_lower = entry.body.lower()
    body_tokens = set(_TOKEN_RE.findall(body_lower))

    # Table identifier matching (highest weight)
    table_tokens: set[str] = set()
    table_matched_exact = False
    for tbl in [*entry.tables, *entry.table_rules.keys()]:
        norm = normalize_table_name(tbl)
        table_tokens.update(_TOKEN_RE.findall(norm))
        if table_matches(query_lower, norm):
            table_matched_exact = True

    if table_matched_exact:
        score += 20

    # Domain matching
    if domain_lower and query_lower == domain_lower:
        score += 8

    # Column metadata tokens
    col_tokens: set[str] = set()
    if isinstance(entry.columns, list):
        for col in entry.columns:
            col_tokens.update(_TOKEN_RE.findall(str(col).lower()))
    elif isinstance(entry.columns, dict):
        for tbl_cols in entry.columns.values():
            if isinstance(tbl_cols, list):
                for col in tbl_cols:
                    col_tokens.update(_TOKEN_RE.findall(str(col).lower()))

    # Token-level scoring across fields
    for tok in unique_tokens:
        if tok in table_tokens:
            score += 6
        if tok in title_tokens:
            score += 5
        if tok in domain_tokens:
            score += 4
        if tok in col_tokens:
            score += 3
        if tok in body_tokens:
            score += 2
        elif tok in title_lower or tok in body_lower:
            score += 1

    # Phrase bonuses
    if score > 0:
        if query_lower in title_lower:
            score += 8
        if query_lower in body_lower:
            score += 3

    return score


def _build_frontmatter(
    *,
    entry_type: str,
    domain: str,
    created: str,
    validated: str | None,
    status: str,
    confidence: str,
    tables: list[str],
    partition_by: list[str] | None = None,
    required_filters: list[str] | None = None,
    table_rules: dict[str, dict[str, list[str]]] | None = None,
    columns: list[str] | dict[str, Any] | None = None,
) -> dict[str, Any]:
    fm: dict[str, Any] = {
        "type": entry_type,
        "domain": domain,
        "created": created,
        "validated": validated,
        "status": status,
        "confidence": confidence,
        "tables": list(tables),
    }
    if partition_by:
        fm["partition_by"] = list(partition_by)
    if required_filters:
        fm["required_filters"] = list(required_filters)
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


def _parse_md(filepath: str) -> KnowledgeEntry:
    """Parse a markdown file with optional YAML frontmatter."""
    text = Path(filepath).read_text()
    metadata: dict[str, Any] = {}
    body = text

    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            try:
                loaded = yaml.safe_load(parts[1])
                if isinstance(loaded, dict):
                    metadata = loaded
            except yaml.YAMLError:
                pass
            body = parts[2].strip()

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
