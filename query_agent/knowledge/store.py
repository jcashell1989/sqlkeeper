"""Read/write/search knowledge markdown files with YAML frontmatter."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import yaml


@dataclass
class KnowledgeEntry:
    filepath: str
    title: str
    body: str
    metadata: dict = field(default_factory=dict)

    @property
    def entry_type(self) -> str:
        return self.metadata.get("type", "")

    @property
    def domain(self) -> str:
        return self.metadata.get("domain", "")

    @property
    def tables(self) -> list[str]:
        return self.metadata.get("tables", [])

    @property
    def status(self) -> str:
        return self.metadata.get("status", "active")

    @property
    def is_staged(self) -> bool:
        return "/_staging/" in self.filepath


class KnowledgeStore:
    """Manages the .query_knowledge/ directory."""

    def __init__(self, knowledge_dir: str):
        self.root = Path(knowledge_dir)
        self._ensure_dirs()

    def _ensure_dirs(self):
        for subdir in ("_staging", "_validation", "domains"):
            (self.root / subdir).mkdir(parents=True, exist_ok=True)

    def search(self, query: str) -> list[KnowledgeEntry]:
        """Keyword search across titles, frontmatter, and body.

        Exact matches on table names and titles score higher than
        substring keyword hits to improve relevance.
        """
        keywords = query.lower().split()
        query_lower = query.lower()
        results = []

        for entry in self._active_entries():
            title_lower = entry.title.lower()
            tables_lower = [t.lower() for t in entry.tables]
            searchable = f"{title_lower} {entry.body.lower()} {' '.join(tables_lower)}"

            # Base score: keyword hits
            score = sum(1 for kw in keywords if kw in searchable)
            if score == 0:
                continue

            # Bonus: exact table name match (e.g. "sales.orders")
            if any(query_lower == t or query_lower.endswith(t) or t.endswith(query_lower) for t in tables_lower):
                score += 10

            # Bonus: exact title match
            if query_lower in title_lower:
                score += 5

            # Bonus: query appears as a whole phrase in the body
            if query_lower in searchable:
                score += 3

            results.append((score, entry))

        results.sort(key=lambda x: x[0], reverse=True)
        return [entry for _, entry in results]

    def get(self, topic: str | None = None, entry_type: str | None = None, domain: str | None = None) -> list[KnowledgeEntry]:
        """Filter entries by domain or type."""
        entries = self._all_entries()
        if topic:
            topic_lower = topic.lower()
            entries = [e for e in entries if topic_lower in e.title.lower() or topic_lower in e.body.lower()]
        if entry_type:
            entries = [e for e in entries if e.entry_type == entry_type]
        if domain:
            entries = [e for e in entries if e.domain == domain]
        return entries

    def propose(
        self,
        entry_type: str,
        domain: str,
        title: str,
        content: str,
        tables: list[str] | None = None,
    ) -> str:
        """Write a new entry to _staging/ for human review. Returns the filepath."""
        slug = re.sub(r"[^a-z0-9]+", "_", title.lower()).strip("_")
        timestamp = date.today().isoformat()
        filename = f"{timestamp}_{slug}.md"
        filepath = self.root / "_staging" / filename

        frontmatter = {
            "type": entry_type,
            "domain": domain,
            "created": timestamp,
            "validated": None,
            "status": "staged",
            "confidence": "medium",
            "tables": tables or [],
        }

        md = f"---\n{yaml.dump(frontmatter, default_flow_style=False)}---\n# {title}\n\n{content}\n"
        filepath.write_text(md)
        return str(filepath)

    def approve(self, staging_file: str) -> str:
        """Move a staged entry to the appropriate domain file."""
        path = Path(staging_file)
        if not path.exists():
            # Try relative to staging dir
            path = self.root / "_staging" / staging_file

        if not path.exists():
            raise FileNotFoundError(f"Staging file not found: {staging_file}")

        entry = _parse_md(str(path))
        domain = entry.domain or "general"

        # Update metadata
        entry.metadata["status"] = "active"
        entry.metadata["validated"] = date.today().isoformat()

        # Write as its own file under the domain directory, preserving frontmatter
        domain_dir = self.root / "domains" / domain
        domain_dir.mkdir(parents=True, exist_ok=True)
        dest = domain_dir / path.name

        # Build frontmatter from entry metadata, ensuring key fields are present
        frontmatter = dict(entry.metadata)
        frontmatter.setdefault("created", date.today().isoformat())
        frontmatter["type"] = entry.entry_type
        frontmatter["domain"] = domain
        frontmatter["status"] = "active"
        frontmatter["validated"] = entry.metadata.get("validated", date.today().isoformat())
        frontmatter["confidence"] = entry.metadata.get("confidence", "medium")
        frontmatter["tables"] = entry.tables

        md = f"---\n{yaml.dump(frontmatter, default_flow_style=False)}---\n# {entry.title}\n\n{entry.body}\n"
        dest.write_text(md)
        # Remove staging file
        path.unlink()
        return str(dest)

    def reject(self, staging_file: str):
        """Delete a staged entry."""
        path = Path(staging_file)
        if not path.exists():
            path = self.root / "_staging" / staging_file
        if path.exists():
            path.unlink()

    def approve_by_title(self, title_query: str) -> list[str]:
        """Approve staged entries matching a title substring. Returns list of destination paths."""
        staged = self.list_staged()
        matches = [e for e in staged if title_query.lower() in e.title.lower()]
        if not matches:
            raise FileNotFoundError(f"No staged entries matching '{title_query}'")
        destinations = []
        for entry in matches:
            dest = self.approve(entry.filepath)
            destinations.append(dest)
        return destinations

    def approve_all(self) -> list[str]:
        """Approve all staged entries. Returns list of destination paths."""
        staged = self.list_staged()
        if not staged:
            return []
        destinations = []
        for entry in staged:
            dest = self.approve(entry.filepath)
            destinations.append(dest)
        return destinations

    def update_entry(self, title_query: str, new_content: str) -> str:
        """Update the body of an active knowledge entry matching title. Returns filepath."""
        entries = self._all_entries()
        matches = [e for e in entries if title_query.lower() in e.title.lower() and not e.is_staged]
        if not matches:
            raise FileNotFoundError(f"No active entries matching '{title_query}'")
        if len(matches) > 1:
            titles = [m.title for m in matches]
            raise ValueError(f"Multiple entries match '{title_query}': {titles}. Be more specific.")

        entry = matches[0]
        entry.metadata["validated"] = date.today().isoformat()

        frontmatter = dict(entry.metadata)
        md = f"---\n{yaml.dump(frontmatter, default_flow_style=False)}---\n# {entry.title}\n\n{new_content}\n"
        Path(entry.filepath).write_text(md)
        return entry.filepath

    def deprecate(self, title_query: str) -> str:
        """Mark an active entry as deprecated. Returns filepath."""
        entries = self._all_entries()
        matches = [e for e in entries if title_query.lower() in e.title.lower() and not e.is_staged]
        if not matches:
            raise FileNotFoundError(f"No active entries matching '{title_query}'")
        if len(matches) > 1:
            titles = [m.title for m in matches]
            raise ValueError(f"Multiple entries match '{title_query}': {titles}. Be more specific.")

        entry = matches[0]
        entry.metadata["status"] = "deprecated"
        entry.metadata["deprecated"] = date.today().isoformat()

        frontmatter = dict(entry.metadata)
        md = f"---\n{yaml.dump(frontmatter, default_flow_style=False)}---\n# {entry.title}\n\n{entry.body}\n"
        Path(entry.filepath).write_text(md)
        return entry.filepath

    def list_staged(self) -> list[KnowledgeEntry]:
        """List all entries in _staging/."""
        staging = self.root / "_staging"
        entries = []
        for f in sorted(staging.glob("*.md")):
            try:
                entries.append(_parse_md(str(f)))
            except Exception:
                continue
        return entries

    def _active_entries(self) -> list[KnowledgeEntry]:
        """Load all non-deprecated knowledge entries."""
        return [e for e in self._all_entries() if e.status != "deprecated"]

    def _all_entries(self) -> list[KnowledgeEntry]:
        """Load all knowledge entries."""
        entries = []
        for md_file in self.root.rglob("*.md"):
            # Skip markdown files that live under "underscore" directories
            # (for example, "_validation/"), except for files under "_staging/"
            # which are part of the normal workflow.
            try:
                rel_parts = md_file.relative_to(self.root).parts
            except ValueError:
                # Fallback: use absolute parts if the path is unexpectedly
                # not relative to self.root.
                rel_parts = md_file.parts
            # All directory components (exclude the filename, which is last)
            dir_names = rel_parts[:-1]
            if any(part.startswith("_") and part != "_staging" for part in dir_names):
                continue
            try:
                entries.append(_parse_md(str(md_file)))
            except Exception:
                continue
        return entries


def _parse_md(filepath: str) -> KnowledgeEntry:
    """Parse a markdown file with optional YAML frontmatter."""
    text = Path(filepath).read_text()
    metadata = {}
    body = text

    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            try:
                metadata = yaml.safe_load(parts[1]) or {}
            except yaml.YAMLError:
                pass
            body = parts[2].strip()

    # Extract title from first H1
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
    """Remove a leading H1 heading that duplicates the entry title.

    ``_parse_md`` extracts the title from the first H1 in the body but leaves
    the heading line in place.  When we later rewrite a file we explicitly
    add ``# {title}`` before the body, so without stripping we'd end up with
    the heading duplicated.  This helper removes the leading H1 (plus any
    immediately following blank lines) so the body contains only the content
    below the heading.
    """
    stripped = body.lstrip()
    # Match a leading H1 that equals the extracted title
    pattern = rf"^#\s+{re.escape(title)}\s*\n"
    new_body = re.sub(pattern, "", stripped, count=1)
    return new_body.lstrip("\n")
