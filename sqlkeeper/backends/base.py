"""ExecutionBackend abstract interface and shared data models."""

from __future__ import annotations

import re
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from types import TracebackType

    from typing_extensions import Self


class BackendError(RuntimeError):
    """Actionable error raised when a backend fails to connect or execute."""


class BackendAuthError(BackendError):
    """Raised when the backend rejects credentials (e.g. 401/403)."""


class PassthroughConflictError(BackendError):
    """Raised when passthrough_tools exposes the upstream SQL execution tool."""


class BackendTimeoutError(BackendError):
    """Raised when a query exceeds the configured execution timeout and is cancelled."""


@dataclass
class ColumnInfo:
    name: str
    data_type: str
    comment: str = ""
    nullable: bool = True
    is_partition: bool = False


@dataclass
class TableInfo:
    name: str
    schema: str = ""
    catalog: str = ""
    comment: str = ""
    columns: list[ColumnInfo] = field(default_factory=list)

    @property
    def full_name(self) -> str:
        if self.schema:
            return f"{self.schema}.{self.name}"
        return self.name

    @property
    def qualified_name(self) -> str:
        parts = [p for p in (self.catalog, self.schema, self.name) if p]
        return ".".join(parts)


@dataclass
class PreflightEstimate:
    """Pre-flight query scan and cost estimate returned by an ExecutionBackend."""

    supported: bool
    engine: str = ""
    estimated_bytes: int | None = None
    estimated_rows: int | None = None
    estimated_cost: float | None = None
    summary: str = ""
    diagnostic: str = ""


@dataclass
class BackendExecutionResult:
    """Result from executing a validated SQL query on any ExecutionBackend.

    Supports both structured tabular results (``columns`` + ``rows``) and
    pre-formatted text returned by upstream MCP servers (``raw_text``).
    """

    columns: list[str] = field(default_factory=list)
    rows: list[list[Any]] = field(default_factory=list)
    row_count: int = 0
    truncated: bool = False
    raw_text: str | None = None
    execution_time_ms: int = 0

    @property
    def is_structured(self) -> bool:
        return bool(self.columns) or self.raw_text is None


class ExecutionBackend(ABC):
    """Pluggable backend interface for SQL execution and schema metadata."""

    async def connect(self) -> None:
        """Initialize any persistent backend resources (optional)."""

    @abstractmethod
    async def execute(self, sql: str, max_rows: int = 100) -> BackendExecutionResult:
        """Execute a validated SQL query and return bounded results."""

    @property
    def supports_preflight(self) -> bool:
        """Return True if this backend implements live pre-flight cost estimation."""
        return type(self).estimate_query_cost is not ExecutionBackend.estimate_query_cost

    async def estimate_query_cost(self, sql: str) -> PreflightEstimate:
        """Estimate query scan volume, row count, or planner cost without executing it.

        Backends that do not support dry-run or EXPLAIN cost estimation inherit
        this default implementation so execution degrades gracefully.
        """
        return PreflightEstimate(
            supported=False,
            diagnostic="Pre-flight cost estimation is not supported by this backend.",
        )

    @abstractmethod
    async def discover_tables(
        self, keywords: list[str], limit: int = 20
    ) -> list[TableInfo]:
        """Search for tables matching any of the given keywords."""

    @abstractmethod
    async def get_table_schema(self, table_name: str) -> TableInfo | None:
        """Retrieve column metadata for a 1-, 2-, or 3-part table name."""

    @abstractmethod
    async def list_tables(self) -> list[TableInfo]:
        """List accessible tables across schemas."""

    @abstractmethod
    async def close(self) -> None:
        """Release connections, pools, or child processes."""

    async def __aenter__(self) -> Self:
        await self.connect()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()


_STOP_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "what", "which",
        "where", "when", "how", "many", "much", "do", "does", "did",
        "can", "could", "would", "should", "will", "shall", "may",
        "might", "has", "have", "had", "been", "being", "be", "am",
        "to", "of", "in", "for", "on", "with", "at", "by", "from",
        "as", "into", "about", "between", "through", "after", "before",
        "all", "each", "every", "both", "few", "more", "most", "some",
        "any", "no", "not", "only", "same", "so", "than", "too", "very",
        "and", "but", "or", "if", "then", "else", "that", "this",
        "i", "me", "my", "we", "our", "you", "your", "it", "its",
        "they", "them", "their", "show", "find", "get", "list", "give",
        "tell", "count", "total", "number", "average", "sum", "per",
        "last", "first", "top", "bottom",
        # Generic schema/exploration meta-words that rarely identify specific tables
        "table", "tables", "database", "databases", "schema", "schemas",
        "overview", "available", "existing", "exist", "exists", "explore",
        "browse", "everything",
    }
)

_WILDCARD_QUERIES: frozenset[str] = frozenset({"", "*", "%", "all"})
_OVERVIEW_INTENT_WORDS: frozenset[str] = frozenset(
    {
        "table",
        "tables",
        "database",
        "databases",
        "db",
        "schema",
        "schemas",
        "domain",
        "domains",
        "overview",
        "catalog",
        "catalogs",
        "knowledge",
        "entries",
        "everything",
        "explore",
        "browse",
    }
)
_OVERVIEW_FILLER_WORDS: frozenset[str] = (
    _STOP_WORDS | _OVERVIEW_INTENT_WORDS | {"base", "summary"}
)
_QUERY_TOKEN_RE = re.compile(r"[^\W_]+", re.UNICODE)


def extract_keywords(question: str) -> list[str]:
    """Extract searchable keywords from a natural language question."""
    keywords: list[str] = []
    seen: set[str] = set()
    for word in question.lower().split():
        clean = "".join(c for c in word if c.isalnum() or c == "_")
        if clean and clean not in _STOP_WORDS and len(clean) > 2 and clean not in seen:
            seen.add(clean)
            keywords.append(clean)
    return keywords


def is_broad_query(query: str) -> bool:
    """Return True for empty, wildcard, or explicit cold-start overview queries.

    Avoids misclassifying short/specific topics (e.g. ``"HR"``, ``"Q4"``,
    ``"summary"``, ``"count"``) as broad overview requests.
    """
    stripped = query.strip().lower()
    if stripped in _WILDCARD_QUERIES:
        return True
    tokens = _QUERY_TOKEN_RE.findall(stripped)
    if not tokens:
        return True
    return all(tok in _OVERVIEW_FILLER_WORDS for tok in tokens) and any(
        tok in _OVERVIEW_INTENT_WORDS for tok in tokens
    )
