"""MCP proxy execution backend wrapping any upstream query MCP server."""

from __future__ import annotations

import json
import os
import re
import time
from contextlib import AsyncExitStack
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from loguru import logger
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from mcp.client.streamable_http import create_mcp_http_client, streamable_http_client

from sqlkeeper.backends.base import (
    BackendAuthError,
    BackendError,
    BackendExecutionResult,
    ColumnInfo,
    ExecutionBackend,
    PassthroughConflictError,
    TableInfo,
)
from sqlkeeper.validator import normalize_table_name

if TYPE_CHECKING:
    from mcp.types import Tool

    from sqlkeeper.config import BackendConfig


@dataclass(frozen=True)
class _PresetSpec:
    query_tools: tuple[str, ...]
    sql_args: tuple[str, ...]
    list_tables_tools: tuple[str, ...]
    schema_tools: tuple[str, ...]
    table_args: tuple[str, ...]


MCP_PRESETS: dict[str, _PresetSpec] = {
    "mcp-trino": _PresetSpec(
        query_tools=("execute_query", "run_query", "query"),
        sql_args=("query", "sql"),
        list_tables_tools=("list_tables", "show_tables"),
        schema_tools=("get_table_schema", "describe_table"),
        table_args=("table", "table_name"),
    ),
    "postgres-mcp": _PresetSpec(
        query_tools=("query", "execute_sql", "read_query"),
        sql_args=("sql", "query"),
        list_tables_tools=("list_tables", "list_objects"),
        schema_tools=("describe_table", "get_object_details"),
        table_args=("table_name", "table", "object_name"),
    ),
    "snowflake-mcp": _PresetSpec(
        query_tools=("read_query", "execute_query", "run_query"),
        sql_args=("query", "sql"),
        list_tables_tools=("list_tables",),
        schema_tools=("describe_table", "get_table_schema"),
        table_args=("table_name", "table"),
    ),
    "bigquery-mcp": _PresetSpec(
        query_tools=("execute_query", "query", "run_query"),
        sql_args=("query", "sql"),
        list_tables_tools=("list_tables",),
        schema_tools=("describe_table", "get_table_schema"),
        table_args=("table_name", "table", "table_id"),
    ),
    "duckdb-mcp": _PresetSpec(
        query_tools=("query", "read_query"),
        sql_args=("query", "sql"),
        list_tables_tools=("list_tables",),
        schema_tools=("describe_table",),
        table_args=("table_name", "table"),
    ),
    "sqlite-mcp": _PresetSpec(
        query_tools=("read_query", "query"),
        sql_args=("query", "sql"),
        list_tables_tools=("list_tables",),
        schema_tools=("describe_table",),
        table_args=("table_name", "table"),
    ),
}

_AUTO_QUERY_TOOL_NAMES: tuple[str, ...] = (
    "read_query",
    "execute_query",
    "run_query",
    "execute_sql",
    "run_sql",
    "sql_query",
    "query",
    "select_query",
)
_AUTO_SQL_ARG_NAMES: tuple[str, ...] = ("sql", "query", "statement", "sql_query")
_AUTO_LIST_TABLES_NAMES: tuple[str, ...] = ("list_tables", "show_tables", "get_tables")
_AUTO_SCHEMA_TOOL_NAMES: tuple[str, ...] = (
    "describe_table",
    "get_table_schema",
    "table_schema",
    "get_schema",
)
_AUTO_TABLE_ARG_NAMES: tuple[str, ...] = ("table_name", "table", "name", "table_id")
_DANGEROUS_TOOL_FRAGMENTS: tuple[str, ...] = (
    "write",
    "drop",
    "delete",
    "insert",
    "update",
    "create",
    "alter",
    "mutate",
    "ddl",
    "truncate",
)

_SAFE_SQL_LITERAL_RE = re.compile(r"^[A-Za-z0-9_.\-$]+$")


def validate_passthrough_conflict(
    query_tool: str,
    passthrough_tools: list[str] | set[str],
    *,
    resolution_source: str,
) -> None:
    """Reject passthrough allowlists that expose the upstream SQL execution tool."""
    if not query_tool or not passthrough_tools:
        return
    q_norm = query_tool.strip()
    q_low = q_norm.lower()
    for tool_name in passthrough_tools:
        if tool_name and tool_name.strip().lower() == q_low:
            raise PassthroughConflictError(
                f"Passthrough configuration conflict: upstream SQL tool '{q_norm}' "
                f"({resolution_source}) is also listed in backend.passthrough_tools. "
                f"Exposing '{q_norm}' directly would bypass run_query SQL validation, "
                f"outer LIMIT clamping, and knowledge filter guardrails. "
                f"To fix this, remove '{tool_name}' from backend.passthrough_tools "
                f"(keep only vetted read-only metadata tools) and run SQL through run_query."
            )


def validate_metadata_tool_conflicts(
    query_tool: str,
    *,
    schema_tool: str = "",
    list_tables_tool: str = "",
    resolution_source: str,
) -> None:
    """Reject schema_tool / list_tables_tool mappings that point at the upstream SQL tool."""
    if not query_tool:
        return
    q_norm = query_tool.strip()
    q_low = q_norm.lower()
    for field_name, mapped_tool in (
        ("backend.schema_tool", schema_tool),
        ("backend.list_tables_tool", list_tables_tool),
    ):
        if mapped_tool and mapped_tool.strip().lower() == q_low:
            raise PassthroughConflictError(
                f"Metadata tool configuration conflict: {field_name} ('{mapped_tool}') "
                f"points to the upstream SQL tool '{q_norm}' ({resolution_source}). "
                f"Routing metadata calls to the SQL execution tool would forward unvalidated "
                f"input to '{q_norm}'. Configure a dedicated read-only metadata tool or leave "
                f"{field_name} unset to use validated INFORMATION_SCHEMA fallback."
            )


def _is_auth_text(message: str) -> bool:
    low = message.lower()
    if any(
        marker in low
        for marker in (
            "conversion error:",
            "could not convert string",
            "invalid input syntax for type",
            "cannot cast",
            "failed to cast",
        )
    ):
        return False
    return (
        "401" in low
        or "unauthorized" in low
        or "authentication failed" in low
        or "invalid token" in low
        or "access denied" in low
    )


def _tool_properties(tool: Tool) -> dict[str, Any]:
    schema = getattr(tool, "input_schema", None)
    if not isinstance(schema, dict):
        schema = getattr(tool, "inputSchema", None)
    if isinstance(schema, dict):
        props = schema.get("properties")
        if isinstance(props, dict):
            return props
    return {}


def _pick_arg_name(tool: Tool, preferred: tuple[str, ...]) -> str:
    props = _tool_properties(tool)
    if not props:
        return preferred[0] if preferred else ""
    props_lower = {k.lower(): k for k in props}
    for cand in preferred:
        if cand.lower() in props_lower:
            return props_lower[cand.lower()]
    if len(props) == 1:
        return next(iter(props.keys()))
    return ""


class McpProxyBackend(ExecutionBackend):
    """ExecutionBackend that proxies validated SQL over a persistent MCP ClientSession.

    Supports both local stdio child servers (``command`` / ``args`` / ``env``)
    and remote Streamable HTTP MCP servers (``url`` / ``headers``).
    Never exposes upstream write/DDL tools unless explicitly listed in ``passthrough_tools``.
    """

    def __init__(
        self,
        backend_config: BackendConfig,
        *,
        cache_ttl_seconds: float = 300.0,
    ):
        if not backend_config.is_mcp_configured:
            raise BackendError(
                "McpProxyBackend requires either 'command' (stdio) or 'url' (Streamable HTTP)."
            )
        if backend_config.query_tool:
            validate_passthrough_conflict(
                backend_config.query_tool,
                backend_config.passthrough_tools,
                resolution_source="configured via backend.query_tool",
            )
            validate_metadata_tool_conflicts(
                backend_config.query_tool,
                schema_tool=backend_config.schema_tool,
                list_tables_tool=backend_config.list_tables_tool,
                resolution_source="configured via backend.query_tool",
            )
        self.config = backend_config
        self.cache_ttl_seconds = cache_ttl_seconds

        self._exit_stack: AsyncExitStack | None = None
        self._session: ClientSession | None = None
        self._upstream_tools: dict[str, Tool] = {}

        # Resolved tool mappings
        self._query_tool: str = ""
        self._sql_arg: str = ""
        self._list_tables_tool: str = ""
        self._schema_tool: str = ""
        self._table_arg: str = "table_name"
        self._allowed_passthrough: set[str] = set(backend_config.passthrough_tools)

        # In-memory TTL metadata caches
        self._tables_cache: tuple[float, list[TableInfo]] | None = None
        self._schema_cache: dict[str, tuple[float, TableInfo | None]] = {}

    @property
    def is_connected(self) -> bool:
        return self._session is not None

    @property
    def upstream_tool_names(self) -> list[str]:
        return sorted(self._upstream_tools.keys())

    @property
    def resolved_query_tool(self) -> tuple[str, str]:
        return self._query_tool, self._sql_arg

    async def connect(self) -> None:
        """Open a persistent MCP ClientSession and resolve upstream tool mappings."""
        if self._session is not None:
            return

        stack = AsyncExitStack()
        try:
            if self.config.transport == "http":
                http_client = None
                if self.config.headers:
                    http_client = await stack.enter_async_context(
                        create_mcp_http_client(headers=self.config.headers)
                    )
                read_stream, write_stream = await stack.enter_async_context(
                    streamable_http_client(
                        url=self.config.url,
                        http_client=http_client,
                    )
                )
            elif self.config.transport == "stdio":
                merged_env = (
                    {**os.environ, **self.config.env} if self.config.env else None
                )
                params = StdioServerParameters(
                    command=self.config.command,
                    args=list(self.config.args),
                    env=merged_env,
                )
                read_stream, write_stream = await stack.enter_async_context(
                    stdio_client(params)
                )
            else:
                raise BackendError(
                    "Invalid MCP proxy configuration: specify 'command' or 'url'."
                )

            session = await stack.enter_async_context(
                ClientSession(read_stream, write_stream)
            )
            await session.initialize()
            tools_resp = await session.list_tools()

            self._exit_stack = stack
            self._session = session
            self._upstream_tools = {t.name: t for t in tools_resp.tools}
            self._resolve_tool_mappings()
            logger.info(
                "Connected to upstream MCP server ({} transport, {} tools; query_tool={}({}))",
                self.config.transport,
                len(self._upstream_tools),
                self._query_tool,
                self._sql_arg,
            )
        except Exception as exc:
            await stack.aclose()
            self._exit_stack = None
            self._session = None
            self._upstream_tools = {}
            if isinstance(exc, BackendError):
                raise
            if _is_auth_text(str(exc)):
                raise BackendAuthError(f"Upstream MCP auth failed: {exc}") from exc
            raise BackendError(f"Failed to connect to upstream MCP server: {exc}") from exc

    def _resolve_tool_mappings(self) -> None:
        preset = MCP_PRESETS.get(self.config.preset.strip().lower()) if self.config.preset else None
        available = self._upstream_tools

        # 1. Resolve query_tool
        resolution_source = ""
        if self.config.query_tool:
            if self.config.query_tool not in available:
                raise BackendError(
                    f"Configured query_tool '{self.config.query_tool}' not found on upstream MCP. "
                    f"Available tools: {sorted(available)}"
                )
            self._query_tool = self.config.query_tool
            resolution_source = "configured via backend.query_tool"
        elif preset:
            for cand in preset.query_tools:
                if cand in available:
                    self._query_tool = cand
                    resolution_source = f"selected by preset '{self.config.preset}'"
                    break

        if not self._query_tool:
            self._query_tool = self._autodetect_query_tool()
            resolution_source = "auto-detected from upstream MCP"

        validate_passthrough_conflict(
            self._query_tool,
            self.config.passthrough_tools,
            resolution_source=resolution_source,
        )

        # 2. Resolve sql_arg
        q_tool_obj = available[self._query_tool]
        if self.config.sql_arg:
            self._sql_arg = self.config.sql_arg
        else:
            preferred = preset.sql_args if preset else _AUTO_SQL_ARG_NAMES
            arg = _pick_arg_name(q_tool_obj, preferred + _AUTO_SQL_ARG_NAMES)
            if not arg:
                raise BackendError(
                    f"Could not auto-detect SQL argument for upstream tool '{self._query_tool}'. "
                    f"Please configure backend.sql_arg explicitly."
                )
            self._sql_arg = arg

        # 3. Resolve optional list_tables_tool (must never alias self._query_tool)
        q_low = self._query_tool.lower()
        if self.config.list_tables_tool:
            if self.config.list_tables_tool not in available:
                raise BackendError(
                    f"Configured list_tables_tool '{self.config.list_tables_tool}' not found on upstream MCP."
                )
            validate_metadata_tool_conflicts(
                self._query_tool,
                list_tables_tool=self.config.list_tables_tool,
                resolution_source=resolution_source,
            )
            self._list_tables_tool = self.config.list_tables_tool
        else:
            cands = (preset.list_tables_tools if preset else ()) + _AUTO_LIST_TABLES_NAMES
            for cand in cands:
                if cand in available and cand.lower() != q_low:
                    self._list_tables_tool = cand
                    break

        # 4. Resolve optional schema_tool and its table argument (must never alias self._query_tool)
        if self.config.schema_tool:
            if self.config.schema_tool not in available:
                raise BackendError(
                    f"Configured schema_tool '{self.config.schema_tool}' not found on upstream MCP."
                )
            validate_metadata_tool_conflicts(
                self._query_tool,
                schema_tool=self.config.schema_tool,
                resolution_source=resolution_source,
            )
            self._schema_tool = self.config.schema_tool
        else:
            cands = (preset.schema_tools if preset else ()) + _AUTO_SCHEMA_TOOL_NAMES
            for cand in cands:
                if cand in available and cand.lower() != q_low:
                    self._schema_tool = cand
                    break

        if self._schema_tool:
            s_tool_obj = available[self._schema_tool]
            preferred_tbl_args = (
                preset.table_args if preset else ()
            ) + _AUTO_TABLE_ARG_NAMES
            self._table_arg = _pick_arg_name(s_tool_obj, preferred_tbl_args) or "table_name"

    def _autodetect_query_tool(self) -> str:
        safe_candidates: list[str] = []
        for name, tool in self._upstream_tools.items():
            low = name.lower()
            if any(frag in low for frag in _DANGEROUS_TOOL_FRAGMENTS):
                continue
            if low in _AUTO_QUERY_TOOL_NAMES:
                safe_candidates.append(name)
                continue
            props = {k.lower() for k in _tool_properties(tool)}
            if props & set(_AUTO_SQL_ARG_NAMES) and ("query" in low or "sql" in low):
                safe_candidates.append(name)

        if len(safe_candidates) == 1:
            return safe_candidates[0]

        if not safe_candidates:
            raise BackendError(
                f"Could not auto-detect a read-only query tool on upstream MCP. "
                f"Available tools: {sorted(self._upstream_tools)}. "
                f"Set backend.query_tool and backend.sql_arg explicitly."
            )

        raise BackendError(
            f"Ambiguous upstream query tools detected: {sorted(safe_candidates)}. "
            f"Set backend.query_tool and backend.sql_arg explicitly."
        )

    async def _ensure_session(self) -> ClientSession:
        if self._session is None:
            await self.connect()
        assert self._session is not None
        return self._session

    def get_passthrough_tools(self) -> list[Tool]:
        """Return ONLY vetted upstream tools explicitly permitted by passthrough_tools."""
        q_low = self._query_tool.lower() if self._query_tool else ""
        return [
            self._upstream_tools[name]
            for name in self.config.passthrough_tools
            if name in self._upstream_tools and name.lower() != q_low
        ]

    async def call_passthrough_tool(
        self, tool_name: str, arguments: dict[str, Any] | None = None
    ) -> str:
        """Invoke an explicitly allowlisted read-only upstream tool."""
        if tool_name not in self._allowed_passthrough:
            raise BackendError(
                f"Upstream tool '{tool_name}' is not in the passthrough_tools allowlist."
            )
        session = await self._ensure_session()
        if self._query_tool and tool_name.lower() == self._query_tool.lower():
            validate_passthrough_conflict(
                self._query_tool,
                [tool_name],
                resolution_source="resolved upstream SQL tool",
            )
        if tool_name not in self._upstream_tools:
            raise BackendError(f"Allowlisted tool '{tool_name}' is not exposed by upstream MCP.")
        raw_result = await session.call_tool(tool_name, arguments or {})
        return _extract_tool_text(raw_result)

    async def execute(self, sql: str, max_rows: int = 100) -> BackendExecutionResult:
        if max_rows <= 0:
            raise ValueError(f"max_rows must be positive, got {max_rows}")

        session = await self._ensure_session()
        start = time.monotonic()
        try:
            call_result = await session.call_tool(
                self._query_tool, {self._sql_arg: sql}
            )
        except Exception as exc:
            if _is_auth_text(str(exc)):
                raise BackendAuthError(f"Upstream MCP auth error: {exc}") from exc
            raise BackendError(f"Upstream tool '{self._query_tool}' failed: {exc}") from exc

        elapsed_ms = int((time.monotonic() - start) * 1000)
        return _parse_execution_result(call_result, max_rows=max_rows, elapsed_ms=elapsed_ms)

    async def list_tables(self) -> list[TableInfo]:
        now = time.monotonic()
        if self._tables_cache is not None:
            cached_at, cached = self._tables_cache
            if now - cached_at < self.cache_ttl_seconds:
                return list(cached)

        session = await self._ensure_session()
        tables: list[TableInfo] = []

        if self._list_tables_tool:
            try:
                resp = await session.call_tool(self._list_tables_tool, {})
                tables = _parse_table_list(resp)
            except Exception as exc:
                logger.warning(
                    "Upstream list_tables_tool '{}' failed ({}); falling back to INFORMATION_SCHEMA",
                    self._list_tables_tool,
                    exc,
                )

        if not tables:
            tables = await self._list_tables_via_information_schema()

        self._tables_cache = (time.monotonic(), list(tables))
        return tables

    async def _list_tables_via_information_schema(self) -> list[TableInfo]:
        sql = (
            "SELECT table_schema, table_name "
            "FROM information_schema.tables "
            "WHERE lower(table_schema) NOT IN ('information_schema', 'pg_catalog') "
            "ORDER BY table_schema, table_name "
            "LIMIT 500"
        )
        try:
            res = await self.execute(sql, max_rows=500)
        except Exception as exc:
            logger.warning("INFORMATION_SCHEMA table listing fallback failed: {}", exc)
            return []

        tables: list[TableInfo] = []
        if res.is_structured and res.rows:
            for row in res.rows:
                if len(row) >= 2:
                    tables.append(TableInfo(schema=str(row[0] or ""), name=str(row[1])))
                elif len(row) == 1 and row[0]:
                    tables.append(_table_info_from_name(str(row[0])))
        return tables

    async def discover_tables(
        self, keywords: list[str], limit: int = 20
    ) -> list[TableInfo]:
        all_tables = await self.list_tables()
        if not keywords:
            return all_tables[:limit]

        kw_lower = [kw.strip().lower() for kw in keywords if kw.strip()]
        if not kw_lower:
            return all_tables[:limit]

        scored: list[tuple[int, str, TableInfo]] = []
        for tbl in all_tables:
            name_l = tbl.name.lower()
            schema_l = tbl.schema.lower()
            qual_l = tbl.qualified_name.lower()
            score = 0
            for kw in kw_lower:
                if kw == name_l:
                    score += 10
                elif kw in name_l:
                    score += 5
                if kw in schema_l:
                    score += 3
                if kw in qual_l and score == 0:
                    score += 1
            if score > 0:
                scored.append((score, qual_l, tbl))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [item[2] for item in scored[:limit]]

    async def get_table_schema(self, table_name: str) -> TableInfo | None:
        cache_key = normalize_table_name(table_name)
        if not cache_key:
            return None

        now = time.monotonic()
        cached = self._schema_cache.get(cache_key)
        if cached is not None and (now - cached[0]) < self.cache_ttl_seconds:
            return cached[1]

        session = await self._ensure_session()
        info: TableInfo | None = None

        if self._schema_tool:
            try:
                resp = await session.call_tool(
                    self._schema_tool, {self._table_arg: table_name}
                )
                info = _parse_table_schema(resp, table_name)
            except Exception as exc:
                logger.warning(
                    "Upstream schema_tool '{}' failed for '{}' ({}); falling back to INFORMATION_SCHEMA",
                    self._schema_tool,
                    table_name,
                    exc,
                )

        if info is None:
            info = await self._get_schema_via_information_schema(table_name)

        self._schema_cache[cache_key] = (time.monotonic(), info)
        return info

    async def _get_schema_via_information_schema(
        self, table_name: str
    ) -> TableInfo | None:
        cleaned = table_name.strip().strip('"`[]')
        if not cleaned or not _SAFE_SQL_LITERAL_RE.match(cleaned):
            return None

        parts = cleaned.split(".")
        if len(parts) == 1:
            catalog, schema, name = "", "", parts[0]
        elif len(parts) == 2:
            catalog, schema, name = "", parts[0], parts[1]
        else:
            catalog, schema, name = parts[0], parts[1], parts[2]

        safe_name = name.replace("'", "''")
        where_parts = [f"lower(table_name) = lower('{safe_name}')"]
        if schema:
            safe_schema = schema.replace("'", "''")
            where_parts.append(f"lower(table_schema) = lower('{safe_schema}')")

        sql = (
            "SELECT table_schema, column_name, data_type, is_nullable "
            "FROM information_schema.columns "
            f"WHERE {' AND '.join(where_parts)} "
            "ORDER BY ordinal_position "
            "LIMIT 500"
        )
        try:
            res = await self.execute(sql, max_rows=500)
        except Exception as exc:
            logger.debug("INFORMATION_SCHEMA column lookup fallback failed: {}", exc)
            return None

        if not res.is_structured or not res.rows:
            return None

        resolved_schema = schema or str(res.rows[0][0] or "")
        columns = [
            ColumnInfo(
                name=str(r[1]),
                data_type=str(r[2]),
                nullable=str(r[3]).upper() != "NO" if len(r) > 3 else True,
            )
            for r in res.rows
            if len(r) >= 3
        ]
        if not columns:
            return None

        return TableInfo(
            catalog=catalog,
            schema=resolved_schema,
            name=name,
            columns=columns,
        )

    async def close(self) -> None:
        if self._exit_stack is not None:
            try:
                await self._exit_stack.aclose()
            except Exception as exc:
                logger.debug("Error closing upstream MCP session: {}", exc)
            finally:
                self._exit_stack = None
                self._session = None
                self._upstream_tools = {}
                self._tables_cache = None
                self._schema_cache.clear()


def _extract_tool_text(call_result: Any) -> str:
    """Extract combined text payload from an MCP CallToolResult, raising on is_error."""
    chunks: list[str] = []
    for item in getattr(call_result, "content", None) or []:
        text = getattr(item, "text", None)
        if text is not None:
            chunks.append(str(text))
    combined = "\n".join(chunks).strip()

    is_error = getattr(call_result, "is_error", False)
    if is_error:
        msg = combined or "Upstream MCP tool returned an error."
        if _is_auth_text(msg):
            raise BackendAuthError(msg)
        raise BackendError(msg)

    return combined


def _try_parse_json(text: str, call_result: Any) -> Any:
    structured = getattr(call_result, "structured_content", None)
    if structured is not None:
        # MCPServer wraps non-object / primitive / list return values as {"result": <value>}.
        if isinstance(structured, dict) and set(structured.keys()) == {"result"}:
            inner = structured["result"]
            if isinstance(inner, str):
                try:
                    return json.loads(inner)
                except (json.JSONDecodeError, TypeError):
                    return None
            if isinstance(inner, (list, dict)):
                return inner
        return structured
    if not text:
        return None
    try:
        return json.loads(text)
    except (json.JSONDecodeError, TypeError):
        return None


def _normalize_structured_row(row: Any, columns: list[str]) -> list[Any]:
    """Normalize a structured MCP row (list, tuple, or column-keyed dict) into positional cells."""
    if isinstance(row, (list, tuple)):
        return list(row)
    if isinstance(row, dict):
        lower_map = {str(k).lower(): v for k, v in row.items()}
        col_lowers = {c.lower() for c in columns}
        if len(columns) > 1 or bool(col_lowers & set(lower_map.keys())):
            lower_counts: dict[str, int] = {}
            for c in columns:
                cl = c.lower()
                lower_counts[cl] = lower_counts.get(cl, 0) + 1
            return [
                row[c]
                if c in row
                else (None if lower_counts[c.lower()] > 1 else lower_map.get(c.lower()))
                for c in columns
            ]
        return [row]
    return [row]


def _parse_execution_result(
    call_result: Any, *, max_rows: int, elapsed_ms: int
) -> BackendExecutionResult:
    text = _extract_tool_text(call_result)
    parsed = _try_parse_json(text, call_result)

    # Case 1: JSON object with explicit columns + rows
    if isinstance(parsed, dict) and "columns" in parsed and "rows" in parsed:
        raw_cols = parsed["columns"]
        raw_rows = parsed["rows"]
        if isinstance(raw_cols, list) and isinstance(raw_rows, list):
            columns = [str(c) for c in raw_cols]
            truncated = len(raw_rows) > max_rows
            sliced_rows = raw_rows[:max_rows]
            # When rows are dicts and `columns` contains exact duplicate names (e.g. `["id", "id"]`),
            # a JSON dict collapses duplicate keys to one entry; deduplicate exact duplicates only
            # so distinct case-variant keys like `["ID", "id"]` are preserved.
            if any(isinstance(r, dict) for r in sliced_rows):
                dedup_cols: list[str] = []
                seen_exact: set[str] = set()
                for c in columns:
                    if c not in seen_exact:
                        seen_exact.add(c)
                        dedup_cols.append(c)
                if len(dedup_cols) < len(columns):
                    columns = dedup_cols
            rows = [
                _normalize_structured_row(r, columns)
                for r in sliced_rows
            ]
            return BackendExecutionResult(
                columns=columns,
                rows=rows,
                row_count=len(rows),
                truncated=truncated,
                execution_time_ms=elapsed_ms,
            )

    # Case 2: JSON object wrapping a list under rows / results / data
    if isinstance(parsed, dict):
        for key in ("rows", "results", "data"):
            if isinstance(parsed.get(key), list):
                parsed = parsed[key]
                break

    # Case 3: JSON list of row dicts
    if isinstance(parsed, list):
        if not parsed:
            return BackendExecutionResult(
                columns=[],
                rows=[],
                row_count=0,
                truncated=False,
                execution_time_ms=elapsed_ms,
            )
        if all(isinstance(item, dict) for item in parsed):
            col_order: list[str] = []
            seen_cols: set[str] = set()
            for item in parsed[:max_rows]:
                for k in item:
                    sk = str(k)
                    if sk not in seen_cols:
                        seen_cols.add(sk)
                        col_order.append(sk)
            truncated = len(parsed) > max_rows
            rows = [
                [item.get(c) for c in col_order]
                for item in parsed[:max_rows]
            ]
            return BackendExecutionResult(
                columns=col_order,
                rows=rows,
                row_count=len(rows),
                truncated=truncated,
                execution_time_ms=elapsed_ms,
            )

    # Fallback: wrap upstream text cleanly
    return BackendExecutionResult(
        raw_text=text,
        row_count=0,
        execution_time_ms=elapsed_ms,
    )


def _table_info_from_name(raw_name: str) -> TableInfo:
    parts = [p.strip().strip('"`[]') for p in raw_name.strip().split(".") if p.strip()]
    if len(parts) == 1:
        return TableInfo(name=parts[0])
    if len(parts) == 2:
        return TableInfo(schema=parts[0], name=parts[1])
    if len(parts) >= 3:
        return TableInfo(catalog=parts[0], schema=parts[1], name=parts[2])
    return TableInfo(name=raw_name)


def _parse_table_list(call_result: Any) -> list[TableInfo]:
    text = _extract_tool_text(call_result)
    parsed = _try_parse_json(text, call_result)

    if isinstance(parsed, dict):
        for key in ("tables", "results", "data", "rows"):
            if isinstance(parsed.get(key), list):
                parsed = parsed[key]
                break

    tables: list[TableInfo] = []
    if isinstance(parsed, list):
        for item in parsed:
            if isinstance(item, str) and item.strip():
                tables.append(_table_info_from_name(item))
            elif isinstance(item, dict):
                name = str(item.get("name") or item.get("table_name") or item.get("table") or "")
                schema = str(item.get("schema") or item.get("table_schema") or "")
                catalog = str(item.get("catalog") or item.get("table_catalog") or "")
                comment = str(item.get("comment") or item.get("description") or "")
                if name:
                    if "." in name and not schema:
                        info = _table_info_from_name(name)
                        info.comment = comment
                        tables.append(info)
                    else:
                        tables.append(
                            TableInfo(
                                catalog=catalog,
                                schema=schema,
                                name=name,
                                comment=comment,
                            )
                        )
        return tables

    # Plain newline-separated table names fallback
    for line in text.splitlines():
        cleaned = line.strip().lstrip("-* ").strip("`")
        if cleaned and " " not in cleaned and _SAFE_SQL_LITERAL_RE.match(cleaned):
            tables.append(_table_info_from_name(cleaned))
    return tables


def _parse_table_schema(call_result: Any, table_name: str) -> TableInfo | None:
    text = _extract_tool_text(call_result)
    parsed = _try_parse_json(text, call_result)

    base = _table_info_from_name(table_name)
    raw_cols: Any = None
    comment = ""

    if isinstance(parsed, dict):
        comment = str(parsed.get("comment") or parsed.get("description") or "")
        for key in ("columns", "fields", "schema", "rows"):
            if isinstance(parsed.get(key), list):
                raw_cols = parsed[key]
                break
    elif isinstance(parsed, list):
        raw_cols = parsed

    if not isinstance(raw_cols, list) or not raw_cols:
        return None

    columns: list[ColumnInfo] = []
    for item in raw_cols:
        if isinstance(item, dict):
            col_name = str(item.get("name") or item.get("column_name") or item.get("column") or "")
            col_type = str(item.get("type") or item.get("data_type") or "")
            col_comment = str(item.get("comment") or item.get("description") or "")
            nullable = bool(item.get("nullable", True))
            if col_name:
                columns.append(
                    ColumnInfo(
                        name=col_name,
                        data_type=col_type,
                        comment=col_comment,
                        nullable=nullable,
                    )
                )

    if not columns:
        return None

    return TableInfo(
        catalog=base.catalog,
        schema=base.schema,
        name=base.name,
        comment=comment,
        columns=columns,
    )
