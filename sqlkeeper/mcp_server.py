"""MCP server exposing tribal knowledge and SQL guardrail tools via MCPServer."""

from __future__ import annotations

import copy
import re
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Any
from urllib.parse import quote

from loguru import logger
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ResourceNotFoundError
from mcp.server.mcpserver.resources import FunctionResource, Resource, ResourceManager
from mcp.server.mcpserver.resources.templates import DEFAULT_RESOURCE_SECURITY
from mcp.server.mcpserver.tools.base import Tool as ServerTool
from mcp.server.mcpserver.utilities.func_metadata import func_metadata
from mcp.shared.uri_template import DEFAULT_MAX_URI_LENGTH
from mcp.types import Tool as MCPTool
from pydantic import Field

from sqlkeeper.backends import (
    BackendAuthError,
    BackendError,
    ExecutionBackend,
    PassthroughConflictError,
    create_backend,
    extract_keywords,
    is_broad_query,
)
from sqlkeeper.backends.mcp_proxy import (
    McpProxyBackend,
    validate_metadata_tool_conflicts,
    validate_passthrough_conflict,
)
from sqlkeeper.config import Config, load_config
from sqlkeeper.executor import check_query, execute_query
from sqlkeeper.knowledge.backend import KnowledgeBackend, create_knowledge_backend
from sqlkeeper.knowledge.store import (
    EntryType,
    KnowledgeEntry,
    _ensure_within,
    _parse_md,
)
from sqlkeeper.knowledge.validator import validate_all_async, write_report
from sqlkeeper.validator import normalize_table_name, table_matches

_ENTRY_TYPE_DESCRIPTION = (
    "Category of tribal knowledge entry: "
    "'term_mapping' (business term/metric mapped to tables/filters), "
    "'join_pattern' (verified table join keys/logic), "
    "'query_template' (reusable validated SQL query), "
    "'gotcha' (caveats, data quirks, partition keys, or required filters), "
    "'column_semantic' (column meaning, units, or enum values), "
    "'domain_catalog' (domain-level table catalog, typically seeded)."
)


def _build_instructions(config: Config) -> str:
    dialect_note = f" (SQL dialect: {config.dialect})" if config.dialect else ""
    if config.require_approval:
        learning_note = (
            "Approval mode is enabled (`require_approval=true`): call `propose_learning` "
            "to stage new tribal knowledge in `_staging/` for human review via CLI or git PR."
        )
    else:
        learning_note = (
            "After successful queries, call `save_learning` to capture useful patterns, "
            "join logic, gotchas, or partition rules directly into the git-backed knowledge store. "
            "Use `update_learning` and `deprecate_learning` to keep entries fresh."
        )

    return (
        f"Git-backed Tribal Knowledge + SQL Guardrail MCP server{dialect_note}. "
        "Use `discover_tables` to find relevant tables, `get_table_schema` for column details "
        "and tribal context, `run_query` to run validated read-only SELECT queries with automatic "
        "outer LIMIT clamping and knowledge-driven partition/filter warnings, `get_knowledge` to "
        "search accumulated domain knowledge, and `validate_knowledge` to verify entries against "
        "live or seeded schemas. Active domain catalogs and entries are also exposed as read-only "
        "MCP resources (`sqlkeeper://domains`, `sqlkeeper://domains/{domain}`, "
        "`sqlkeeper://domains/{domain}/{slug}`), and reusable workflow prompts (`explore_domain`, "
        "`review_sql`, `capture_learning`) are available.\n\n"
        f"{learning_note}"
    )


def create_server(
    config: Config | None = None,
    *,
    backend: ExecutionBackend | None = None,
) -> MCPServer:
    """Create and wire an MCPServer instance for the given ``Config``."""
    cfg = config or load_config()
    if cfg.effective_backend_type == "mcp_proxy" and cfg.backend.query_tool:
        validate_passthrough_conflict(
            cfg.backend.query_tool,
            cfg.backend.passthrough_tools,
            resolution_source="configured via backend.query_tool",
        )
        validate_metadata_tool_conflicts(
            cfg.backend.query_tool,
            schema_tool=cfg.backend.schema_tool,
            list_tables_tool=cfg.backend.list_tables_tool,
            resolution_source="configured via backend.query_tool",
        )
    store = create_knowledge_backend(cfg)

    state: dict[str, Any] = {
        "backend": backend,
        "owns_backend": backend is None,
        "connect_error": None,
        "registered_passthrough": set(),
    }

    builtin_names = {
        "discover_tables",
        "get_table_schema",
        "run_query",
        "get_knowledge",
        "validate_knowledge",
        "save_learning",
        "update_learning",
        "deprecate_learning",
        "propose_learning",
    }

    def _sync_passthrough_tools(active: ExecutionBackend | None) -> None:
        if not isinstance(active, McpProxyBackend) or not active.is_connected:
            return
        for upstream_tool in active.get_passthrough_tools():
            tool_name = upstream_tool.name
            if not tool_name or tool_name in builtin_names:
                continue
            if tool_name in state["registered_passthrough"]:
                continue
            _register_passthrough_tool(mcp, upstream_tool, _get_backend)
            state["registered_passthrough"].add(tool_name)

    async def _get_backend() -> ExecutionBackend | None:
        if state["backend"] is not None:
            return state["backend"]
        if not cfg.is_backend_configured:
            return None
        try:
            created = create_backend(cfg)
            if created is not None:
                await created.connect()
                state["backend"] = created
                state["owns_backend"] = True
                state["connect_error"] = None
                _sync_passthrough_tools(created)
            return created
        except PassthroughConflictError:
            raise
        except (BackendAuthError, BackendError) as exc:
            state["connect_error"] = str(exc)
            raise

    @asynccontextmanager
    async def lifespan(_app: MCPServer) -> AsyncIterator[dict[str, Any]]:
        active_backend = state["backend"]
        if active_backend is None and cfg.is_backend_configured:
            try:
                active_backend = create_backend(cfg)
                if active_backend is not None:
                    await active_backend.connect()
                    state["backend"] = active_backend
                    state["owns_backend"] = True
                    _sync_passthrough_tools(active_backend)
            except PassthroughConflictError:
                raise
            except Exception as exc:
                state["connect_error"] = str(exc)
                logger.warning("Backend unavailable on startup (knowledge-only mode): {}", exc)
        elif active_backend is not None:
            try:
                await active_backend.connect()
                _sync_passthrough_tools(active_backend)
            except PassthroughConflictError:
                raise
            except Exception as exc:
                state["connect_error"] = str(exc)
                logger.warning("Provided backend failed to connect: {}", exc)

        try:
            yield {"config": cfg, "store": store, "backend": state["backend"]}
        finally:
            store.close()
            if state["backend"] is not None and state["owns_backend"]:
                try:
                    await state["backend"].close()
                except Exception as exc:
                    logger.debug("Error closing backend on shutdown: {}", exc)
                state["backend"] = None

    mcp = MCPServer("sqlkeeper", instructions=_build_instructions(cfg), lifespan=lifespan)

    def _read_domains_index() -> str:
        index = _load_active_knowledge_index(store)
        return _render_domains_index_markdown(index)

    def _read_domain_resource(domain: str) -> str:
        if not _is_safe_resource_domain(domain):
            raise ResourceNotFoundError(f"Unknown or invalid knowledge domain: {domain!r}")
        index = _load_active_knowledge_index(store)
        entries = index.get(domain)
        if not entries:
            raise ResourceNotFoundError(f"Unknown or inactive knowledge domain: {domain!r}")
        return _render_domain_markdown(domain, entries)

    def _read_entry_resource(domain: str, slug: str) -> str:
        if not _is_safe_resource_domain(domain) or not _is_safe_resource_slug(slug):
            raise ResourceNotFoundError(
                f"Unknown or invalid knowledge resource: {domain!r}/{slug!r}"
            )
        index = _load_active_knowledge_index(store)
        entries = index.get(domain)
        if not entries:
            raise ResourceNotFoundError(
                f"Unknown or inactive knowledge resource: {domain!r}/{slug!r}"
            )
        for item in entries:
            if item.slug == slug:
                return _render_entry_markdown(item)
        raise ResourceNotFoundError(
            f"Unknown or inactive knowledge resource: {domain!r}/{slug!r}"
        )

    def _build_dynamic_knowledge_resources() -> list[Resource]:
        index = _load_active_knowledge_index(store)
        resources: list[Resource] = []
        for domain, entries in index.items():
            count = len(entries)
            unit = "entry" if count == 1 else "entries"
            resources.append(
                FunctionResource(
                    uri=_build_domain_uri(domain),
                    name=f"domain:{domain}",
                    title=f"Domain: {domain}",
                    description=(
                        f"Active tribal knowledge catalog and entries for domain '{domain}' "
                        f"({count} {unit})."
                    ),
                    mime_type="text/markdown",
                    fn=lambda d=domain: _read_domain_resource(d),
                )
            )
            for item in entries:
                entry = item.entry
                type_label = entry.entry_type or "knowledge"
                tables_suffix = ""
                if entry.tables:
                    sample = ", ".join(entry.tables[:5])
                    more = f" (+{len(entry.tables) - 5} more)" if len(entry.tables) > 5 else ""
                    tables_suffix = f" — tables: {sample}{more}"
                resources.append(
                    FunctionResource(
                        uri=item.uri,
                        name=f"{domain}/{item.slug}",
                        title=entry.title,
                        description=f"[{type_label}] {entry.title} (domain: {domain}){tables_suffix}",
                        mime_type="text/markdown",
                        fn=lambda d=domain, s=item.slug: _read_entry_resource(d, s),
                    )
                )
        return resources

    mcp._resource_manager = _DynamicKnowledgeResourceManager(
        _build_dynamic_knowledge_resources,
        warn_on_duplicate_resources=mcp.settings.warn_on_duplicate_resources,
    )

    @mcp.resource(
        "sqlkeeper://domains",
        name="knowledge_domains",
        title="SQLKeeper Knowledge Domains",
        description="Index of all active tribal knowledge domains and entries.",
        mime_type="text/markdown",
    )
    def knowledge_domains_resource() -> str:
        """List all active knowledge domains and their entries."""
        return _read_domains_index()

    @mcp.resource(
        "sqlkeeper://domains/{domain}",
        name="domain_catalog",
        title="Domain Knowledge Catalog",
        description="Active domain catalog and tribal knowledge summary for a specific domain.",
        mime_type="text/markdown",
    )
    def domain_catalog_resource(domain: str) -> str:
        """Read active domain catalog and tribal knowledge entries for a domain."""
        return _read_domain_resource(domain)

    @mcp.resource(
        "sqlkeeper://domains/{domain}/{slug}",
        name="knowledge_entry",
        title="Knowledge Entry",
        description="Individual active tribal knowledge entry by domain and entry slug.",
        mime_type="text/markdown",
    )
    def knowledge_entry_resource(domain: str, slug: str) -> str:
        """Read an individual active tribal knowledge entry."""
        return _read_entry_resource(domain, slug)

    @mcp.prompt(
        title="Explore Domain",
        description="Guided workflow to explore tables, schemas, and tribal knowledge in a domain.",
    )
    def explore_domain(
        domain: Annotated[
            str,
            Field(description="Knowledge domain to explore (e.g. 'commerce', 'billing')."),
        ],
        question: Annotated[
            str,
            Field(description="Optional analytical question or goal within the domain."),
        ] = "",
    ) -> str:
        """Generate a guided workflow prompt for exploring a data domain."""
        domain_clean = domain.strip()
        domain_uri = (
            _build_domain_uri(domain_clean)
            if _is_safe_resource_domain(domain_clean)
            else "sqlkeeper://domains"
        )
        question_clean = question.strip()
        lines = [
            f"Explore the `{domain_clean or 'general'}` data domain in SQLKeeper.",
        ]
        if cfg.dialect:
            lines.append(f"Target SQL dialect: `{cfg.dialect}`.")
        if question_clean:
            lines.append(f"\nGoal / question: {question_clean}")

        lines.extend(
            [
                "",
                "Follow this workflow step by step:",
                f"1. Read the MCP resource `{domain_uri}` (and `sqlkeeper://domains` to check related domains) to inspect active domain catalogs and tribal knowledge entries.",
                (
                    f'2. Call `get_knowledge` for "{domain_clean or "*"}"'
                    + (f' and key terms from "{question_clean}"' if question_clean else "")
                    + " to retrieve relevant business definitions, aliases, join patterns, and gotchas."
                ),
                (
                    f'3. Call `discover_tables` (e.g. `question="{question_clean or domain_clean or "*"}"`) '
                    "to find relevant tables across both the knowledge base and the live database backend."
                ),
                "4. Call `get_table_schema` for each candidate table to check column names, types, `partition_by` keys, and `required_filters`.",
                "5. Summarize the key tables, join keys, caveats/required filters, and recommended next read-only SQL queries.",
            ]
        )
        return "\n".join(lines)

    @mcp.prompt(
        title="Review SQL",
        description=(
            "Guided workflow to review a SQL query against tribal knowledge, "
            "partition/filter guardrails, and schema metadata."
        ),
    )
    def review_sql(
        sql: Annotated[str, Field(description="SQL query to review.")],
        context: Annotated[
            str,
            Field(description="Optional business context or question the SQL is intended to answer."),
        ] = "",
    ) -> str:
        """Generate a guided workflow prompt for reviewing a SQL query."""
        dialect_tag = cfg.dialect if cfg.dialect else "sql"
        context_clean = context.strip()
        lines = ["Review the following SQL query using SQLKeeper's tribal knowledge and guardrails."]
        if cfg.dialect:
            lines.append(f"Configured SQL dialect: `{cfg.dialect}`.")
        lines.append(
            f"Guardrail settings: `default_limit={cfg.default_limit}`, "
            f"`max_limit={cfg.max_limit}`, "
            f"`filter_enforcement={cfg.filter_enforcement}`, "
            f"`partition_filter_enforcement={cfg.effective_partition_filter_enforcement}`, "
            f"`required_filter_enforcement={cfg.effective_required_filter_enforcement}`."
        )
        if context_clean:
            lines.append(f"\nBusiness context: {context_clean}")
        lines.extend(
            [
                "",
                f"```{dialect_tag}",
                sql.strip(),
                "```",
                "",
                "Follow this review checklist:",
                "1. Identify all referenced tables, CTEs, joins, filters, date/time predicates, and aggregations.",
                "2. Call `get_knowledge` for each referenced table and key business terms (and inspect relevant `sqlkeeper://domains` resources if needed) to check documented join patterns, gotchas, and metric definitions.",
                "3. Call `get_table_schema` for each referenced table to verify table/column names, types, `partition_by` keys, and `required_filters`.",
                "4. Check for read-only safety, outer `LIMIT` behavior, missing partition/required filters, join fanout risks, null/status edge cases, and dialect compatibility.",
                (
                    "5. Use `run_query` to validate or execute the query (when a backend is configured, "
                    "`run_query` executes read-only queries against it; when no outer `LIMIT` is present in the SQL, "
                    "`run_query` injects its `limit` parameter—default `100`, clamped to `max_limit`—while explicit "
                    "outer `LIMIT` clauses in the SQL are preserved up to `max_limit`). Report findings and provide "
                    "a revised SQL query if improvements are needed."
                ),
            ]
        )
        return "\n".join(lines)

    @mcp.prompt(
        title="Capture Learning",
        description=(
            "Guided workflow to stage a new tribal knowledge entry in `_staging/` for human review."
            if cfg.require_approval
            else "Guided workflow to capture or update a tribal knowledge entry in the knowledge store."
        ),
    )
    def capture_learning(
        topic: Annotated[
            str,
            Field(description="Business term, metric, join pattern, or gotcha to capture."),
        ],
        domain: Annotated[
            str,
            Field(description="Optional target domain name (e.g. 'sales', 'billing')."),
        ] = "",
        sql: Annotated[
            str,
            Field(description="Optional example SQL query illustrating the learning."),
        ] = "",
    ) -> str:
        """Generate a guided workflow prompt for capturing tribal knowledge."""
        topic_clean = topic.strip()
        domain_clean = domain.strip()
        sql_clean = sql.strip()
        domain_uri = (
            _build_domain_uri(domain_clean)
            if _is_safe_resource_domain(domain_clean)
            else "sqlkeeper://domains"
        )
        lines = [f"Capture tribal knowledge about: **{topic_clean}**"]
        if domain_clean:
            lines.append(f"Target domain: `{domain_clean}`")
        if cfg.dialect:
            lines.append(f"SQL dialect: `{cfg.dialect}`")
        if sql_clean:
            dialect_tag = cfg.dialect if cfg.dialect else "sql"
            lines.extend(["", "Reference SQL:", f"```{dialect_tag}", sql_clean, "```"])

        lines.extend(
            [
                "",
                "Follow this workflow:",
                (
                    f'1. Check existing knowledge first with `get_knowledge("{topic_clean}")` '
                    f"and read `{domain_uri}` (or `sqlkeeper://domains`) to avoid duplicating an existing entry."
                ),
                "2. Verify any referenced tables and columns with `get_table_schema` so table names, column names, and filter rules are accurate.",
                (
                    "3. Choose the best `entry_type`: `term_mapping`, `join_pattern`, "
                    "`query_template`, `gotcha`, `column_semantic`, or `domain_catalog`."
                ),
                (
                    "4. Populate structured metadata cleanly:\n"
                    "   - `tables`: referenced table names\n"
                    "   - `aliases`: synonyms, acronyms, or alternate business terms (e.g. `[\"ARR\", \"annual recurring revenue\"]`)\n"
                    "   - `partition_by` / `required_filters` for single-table entries, or `table_rules` "
                    '(`{"schema.table": {"partition_by": [...], "required_filters": [...]}}`) for multi-table entries.'
                ),
            ]
        )
        if cfg.require_approval:
            lines.append(
                "5. Approval mode is enabled (`require_approval=true`): call `propose_learning` to stage "
                "this draft entry in `_staging/` for human review (promoted later via `sqlkeeper knowledge approve` "
                "or git PR). Staged drafts remain hidden from active search and MCP resources until approved."
            )
        else:
            lines.append(
                "5. Call `save_learning` to save the new active entry directly into `.sqlkeeper/domains/`. "
                "If an active entry already covers this topic, call `update_learning` to refine it, "
                "or `deprecate_learning` to retire an outdated entry."
            )
        return "\n".join(lines)

    @mcp.tool()
    async def discover_tables(question: str = "*") -> str:
        """Search for relevant database tables given a natural language question.

        Supports broad/cold-start exploration via empty string, ``"*"``, or generic
        overview queries (e.g. ``"all tables in the database"``), and falls back to
        listing available domains/schemas when keyword matching returns zero hits.
        Merges knowledge-store hits with live backend metadata and degrades
        gracefully to knowledge-only when no backend is configured or reachable.
        """
        keywords = extract_keywords(question)
        broad = is_broad_query(question)

        backend_error: str | None = None
        active_backend: ExecutionBackend | None = None
        if cfg.is_backend_configured or state["backend"] is not None:
            try:
                active_backend = await _get_backend()
            except (BackendAuthError, BackendError) as exc:
                backend_error = str(exc)
            except Exception as exc:
                backend_error = str(exc)

        kb_lines: list[str] = []
        backend_lines: list[str] = []
        shown_unique_tables: set[str] = set()
        fallback_browse = False

        if not broad:
            knowledge_entries = store.search(question)
            knowledge_table_names: list[str] = []
            match_tokens = keywords or re.findall(r"[^\W_]+", question.lower())

            for entry in knowledge_entries[:5]:
                if not entry.tables:
                    continue
                if entry.entry_type == "domain_catalog":
                    matching = [
                        t for t in entry.tables if any(tok in t.lower() for tok in match_tokens)
                    ]
                    if not matching and (
                        not keywords
                        or any(
                            tok in entry.domain.lower()
                            or tok in entry.title.lower()
                            or any(tok in a.lower() for a in entry.aliases)
                            for tok in match_tokens
                        )
                    ):
                        matching = list(entry.tables)
                    if matching:
                        shown = matching[:15]
                        kb_lines.append(f"- **{entry.title}** ({entry.domain})")
                        kb_lines.append(
                            f"  Tables: {', '.join(f'`{t}`' for t in shown)}"
                        )
                        if len(matching) > 15:
                            kb_lines.append(f"  *...and {len(matching) - 15} more*")
                        knowledge_table_names.extend(shown)
                        shown_unique_tables.update(
                            norm for t in shown if (norm := normalize_table_name(t))
                        )
                else:
                    shown = entry.tables[:10]
                    kb_lines.append(f"- **{entry.title}** ({entry.domain})")
                    kb_lines.append(
                        f"  Tables: {', '.join(f'`{t}`' for t in shown)}"
                    )
                    if len(entry.tables) > 10:
                        kb_lines.append(f"  *...and {len(entry.tables) - 10} more*")
                    knowledge_table_names.extend(shown)
                    shown_unique_tables.update(
                        norm for t in shown if (norm := normalize_table_name(t))
                    )

            if active_backend is not None and match_tokens:
                try:
                    raw_backend = await active_backend.discover_tables(match_tokens, limit=20)
                    backend_only = _filter_unambiguous_backend_duplicates(
                        raw_backend, knowledge_table_names
                    )
                    for table in backend_only[:20]:
                        label = table.qualified_name or table.full_name or table.name
                        backend_lines.append(f"- `{label}`")
                        norm = normalize_table_name(label)
                        if norm:
                            shown_unique_tables.add(norm)
                except (BackendAuthError, BackendError) as exc:
                    backend_error = str(exc)
                except Exception as exc:
                    backend_error = str(exc)

        if broad or not shown_unique_tables:
            fallback_browse = not broad
            kb_lines = []
            backend_lines = []
            shown_unique_tables = set()
            browse_kb_tables: list[str] = []

            by_domain: dict[str, list[str]] = {}
            by_domain_seen: dict[str, set[str]] = {}
            for entry in store.get():
                if not entry.tables:
                    continue
                dom = entry.domain or "general"
                bucket = by_domain.setdefault(dom, [])
                seen_in_dom = by_domain_seen.setdefault(dom, set())
                for tbl in entry.tables:
                    norm = normalize_table_name(tbl)
                    if norm and norm not in seen_in_dom:
                        seen_in_dom.add(norm)
                        bucket.append(tbl)

            populated_domains = [
                (dom, tbls) for dom, tbls in sorted(by_domain.items()) if tbls
            ]
            for dom, dom_tables in populated_domains[:10]:
                shown = dom_tables[:10]
                kb_lines.append(f"- **Domain `{dom}`** ({len(dom_tables)} tables)")
                kb_lines.append(f"  Tables: {', '.join(f'`{t}`' for t in shown)}")
                if len(dom_tables) > 10:
                    kb_lines.append(f"  *...and {len(dom_tables) - 10} more*")
                browse_kb_tables.extend(shown)
                shown_unique_tables.update(
                    norm for t in shown if (norm := normalize_table_name(t))
                )
            if len(populated_domains) > 10:
                kb_lines.append(f"- *...and {len(populated_domains) - 10} more domains*")

            if active_backend is not None:
                try:
                    all_backend = await active_backend.list_tables()
                    backend_error = None
                    remaining = _filter_unambiguous_backend_duplicates(
                        all_backend, browse_kb_tables
                    )
                    by_schema: dict[str, list[str]] = {}
                    for table in remaining:
                        schema_label = (
                            ".".join(p for p in (table.catalog, table.schema) if p)
                            or "(default)"
                        )
                        label = table.qualified_name or table.full_name or table.name
                        by_schema.setdefault(schema_label, []).append(label)

                    for schema_label in sorted(by_schema)[:10]:
                        schema_tables = by_schema[schema_label]
                        shown = schema_tables[:10]
                        backend_lines.append(
                            f"- **Schema `{schema_label}`** ({len(schema_tables)} tables): "
                            + ", ".join(f"`{t}`" for t in shown)
                        )
                        if len(schema_tables) > 10:
                            backend_lines.append(
                                f"  *...and {len(schema_tables) - 10} more*"
                            )
                        shown_unique_tables.update(
                            norm for t in shown if (norm := normalize_table_name(t))
                        )
                    if len(by_schema) > 10:
                        backend_lines.append(
                            f"- *...and {len(by_schema) - 10} more schemas*"
                        )
                except (BackendAuthError, BackendError) as exc:
                    backend_error = str(exc)
                except Exception as exc:
                    backend_error = str(exc)

        total_shown = len(shown_unique_tables)

        lines: list[str] = []
        if kb_lines:
            lines.append("### From Knowledge Base")
            lines.extend(kb_lines)
            lines.append("")

        if backend_lines:
            lines.append("### From Database Backend")
            lines.extend(backend_lines)

        if backend_error:
            quoted = "\n".join(f"> {line}" for line in backend_error.splitlines())
            lines.insert(
                0,
                f"> ⚠️ **Backend unreachable** — showing knowledge base results only.\n{quoted}\n",
            )
        elif not cfg.is_backend_configured and state["backend"] is None:
            lines.insert(
                0,
                "> ℹ️ **Knowledge-only mode** — no database backend configured.\n",
            )

        if broad and total_shown > 0:
            header = f"Showing {total_shown} available tables across domains/schemas:\n"
        elif fallback_browse and total_shown > 0:
            header = (
                f"No direct keyword matches for '{question}'. "
                f"Showing {total_shown} available tables across domains/schemas:\n"
            )
        else:
            header = f"Found {total_shown} relevant tables:\n"

        lines.insert(0, header)
        return "\n".join(lines).rstrip()

    @mcp.tool()
    async def get_table_schema(table_name: str) -> str:
        """Get column metadata for a table merged with tribal knowledge context.

        Degrades gracefully to knowledge-store context when no backend is configured
        or the database is unreachable.
        """
        knowledge = store.search(table_name)
        matching_knowledge = [
            e
            for e in knowledge
            if any(table_matches(table_name, t) for t in [*e.tables, *e.table_rules.keys()])
        ] or knowledge[:3]

        backend_schema = None
        backend_error: str | None = None

        if cfg.is_backend_configured or state["backend"] is not None:
            try:
                active_backend = await _get_backend()
                if active_backend is not None:
                    backend_schema = await active_backend.get_table_schema(table_name)
            except (BackendAuthError, BackendError) as exc:
                backend_error = str(exc)
            except Exception as exc:
                backend_error = str(exc)

        lines: list[str] = []

        if backend_schema is not None:
            lines.append(f"# `{backend_schema.qualified_name}`")
            if backend_schema.comment:
                lines.append(f"\n{backend_schema.comment}")
            lines.append(f"\n## Columns ({len(backend_schema.columns)})\n")
            lines.append("| Column | Type | Description |")
            lines.append("|--------|------|-------------|")
            for col in backend_schema.columns:
                lines.append(f"| `{col.name}` | `{col.data_type}` | {col.comment} |")
        else:
            if backend_error:
                lines.append(
                    f"> ⚠️ **Backend unreachable** — showing knowledge base context only.\n> {backend_error}\n"
                )
            elif not cfg.is_backend_configured and state["backend"] is None:
                lines.append(
                    "> ℹ️ **Knowledge-only mode** — no database backend configured.\n"
                )

            if not matching_knowledge:
                if backend_error:
                    return "\n".join(
                        [
                            *lines,
                            f"No schema or knowledge found for table '{table_name}'.",
                        ]
                    )
                return f"Table '{table_name}' not found. Use `discover_tables` to search for tables."
            lines.append(f"# `{table_name}` (from Knowledge Base)")

        if matching_knowledge:
            target_table = (
                backend_schema.qualified_name
                if backend_schema is not None and backend_schema.qualified_name
                else table_name
            )
            lines.append("\n## Knowledge Base Context\n")
            for entry in matching_knowledge[:3]:
                lines.append(f"### {entry.title}")
                p_by = list(entry.partition_by)
                r_flt = list(entry.required_filters)
                r_cols = list(entry.restricted_columns)
                for rule_tbl, rule_cfg in entry.table_rules.items():
                    if table_matches(target_table, rule_tbl):
                        p_by.extend(rule_cfg.get("partition_by", []))
                        r_flt.extend(rule_cfg.get("required_filters", []))
                        r_cols.extend(rule_cfg.get("restricted_columns", []))
                p_by = list(dict.fromkeys(p_by))
                r_flt = list(dict.fromkeys(r_flt))
                r_cols = list(dict.fromkeys(r_cols))
                if p_by:
                    lines.append(
                        f"- **Partitioned by:** {', '.join(f'`{p}`' for p in p_by)}"
                    )
                if r_flt:
                    lines.append(
                        f"- **Required filters:** {', '.join(f'`{f}`' for f in r_flt)}"
                    )
                if r_cols:
                    lines.append(
                        f"- **Restricted columns:** {', '.join(f'`{c}`' for c in r_cols)}"
                    )
                body_to_render = entry.body
                if entry.entry_type == "domain_catalog":
                    subsection = _extract_table_subsection(entry.body, target_table)
                    if subsection is not None:
                        body_to_render = subsection
                lines.append(
                    _truncate_markdown(
                        body_to_render,
                        600,
                        inspect_hint=f'call `get_knowledge("{entry.title}", full=True)` for full entry',
                    )
                )
                lines.append("")

        return "\n".join(lines).rstrip()

    @mcp.tool()
    async def run_query(sql: str, limit: int = 100) -> str:
        """Execute a validated read-only SQL query with automatic outer LIMIT clamping.

        Validates via dialect-aware sqlglot AST allowlisting, clamps or injects outer LIMIT,
        checks knowledge-driven partition/filter rules, and executes on the configured backend.
        """
        knowledge_tables = store.get_known_tables()
        table_rules = store.get_table_rules()

        if not cfg.is_backend_configured and state["backend"] is None:
            checked = check_query(
                sql,
                cfg,
                limit=limit,
                knowledge_tables=knowledge_tables,
                table_rules=table_rules,
            )
            if checked.error:
                return f"**Error:** {checked.error}"
            parts = [
                (
                    "**Error:** No execution backend configured (running in knowledge-only mode). "
                    "Configure a DSN (`--dsn` / `dsn:`) or an upstream MCP proxy to execute queries."
                ),
            ]
            if checked.assumptions_text:
                parts.append(f"\n{checked.assumptions_text}")
            parts.append(f"\n**Validated SQL:**\n```sql\n{checked.sql_executed}\n```")
            return "\n".join(parts)

        try:
            active_backend = await _get_backend()
        except BackendAuthError as exc:
            return f"**Authentication Error:** {exc}"
        except BackendError as exc:
            return f"**Error:** Cannot connect to backend: {exc}"

        assert active_backend is not None

        try:
            result = await execute_query(
                active_backend,
                sql,
                cfg,
                limit=limit,
                knowledge_tables=knowledge_tables,
                table_rules=table_rules,
            )
        except BackendAuthError as exc:
            return f"**Authentication Error:** {exc}"

        if result.error:
            lines = [f"**Error:** {result.error}"]
            if result.preflight is not None:
                if result.preflight.summary:
                    lines.append(f"\n**Pre-flight estimate:** {result.preflight.summary}")
                if result.preflight.diagnostic:
                    lines.append(f"\n**Pre-flight note:** {result.preflight.diagnostic}")
            if result.preflight_warnings:
                lines.append("\n**Pre-flight warnings:**")
                for warning in result.preflight_warnings:
                    lines.append(f"- ⚠️ {warning}")
            if result.assumptions_text:
                lines.append(f"\n{result.assumptions_text}")
            return "\n".join(lines)

        lines: list[str] = []
        if result.assumptions_text:
            lines.append(result.assumptions_text)
            lines.append("")

        if result.preflight is not None:
            if result.preflight.summary:
                lines.append(f"**Pre-flight estimate:** {result.preflight.summary}")
            if result.preflight.diagnostic:
                lines.append(f"> ℹ️ **Pre-flight note:** {result.preflight.diagnostic}")
            for warning in result.preflight_warnings:
                lines.append(f"> ⚠️ **Pre-flight warning:** {warning}")
            lines.append("")

        if result.redacted_columns:
            mode = cfg.pii.redaction
            if result.redacted_columns == ["raw_text"]:
                lines.append(
                    f"> 🔒 **PII redaction (`{mode}`):** Unstructured text output suppressed to protect restricted columns."
                )
            else:
                cols_md = ", ".join(f"`{c}`" for c in result.redacted_columns)
                lines.append(
                    f"> 🔒 **PII redaction (`{mode}`):** Applied to column(s): {cols_md}."
                )
            lines.append("")

        if result.raw_text is not None and not result.columns:
            lines.append(f"**Executed in {result.execution_time_ms}ms**\n")
            lines.append(result.raw_text)
        else:
            lines.append(
                f"**{result.row_count} rows** returned in {result.execution_time_ms}ms"
            )
            if result.truncated:
                lines.append("*(Results truncated to LIMIT — there may be more rows)*")
            lines.append("")

            if result.columns and result.rows:
                lines.append("| " + " | ".join(result.columns) + " |")
                lines.append("| " + " | ".join("---" for _ in result.columns) + " |")
                for row in result.rows[:50]:
                    cells = [_format_cell(c) for c in row]
                    lines.append("| " + " | ".join(cells) + " |")
                if len(result.rows) > 50:
                    lines.append(f"\n*({len(result.rows) - 50} more rows not displayed)*")

        lines.append(f"\n**SQL executed:**\n```sql\n{result.sql_executed}\n```")

        if result.suggested_learnings:
            tool_hint = "propose_learning" if cfg.require_approval else "save_learning"
            lines.append(f"\n---\n**Suggested learnings** (call `{tool_hint}` to capture):")
            for learning in result.suggested_learnings:
                lines.append(f"- [{learning['type']}] {learning['suggestion']}")

        return "\n".join(lines)

    @mcp.tool()
    async def get_knowledge(topic: str = "*", full: bool = False) -> str:
        """Search accumulated tribal knowledge about tables, joins, gotchas, and terms.

        Pass ``"*"``, an empty string, or a broad overview query to list all available
        domains and entries in the knowledge base. Pass ``full=True`` to return full
        entry bodies without truncation.
        """
        if is_broad_query(topic):
            all_entries = store.get()
            if not all_entries:
                return (
                    "No knowledge entries found yet. "
                    "Use `discover_tables` or `get_table_schema` to explore the database."
                )
            by_domain: dict[str, list[Any]] = {}
            for entry in all_entries:
                by_domain.setdefault(entry.domain or "general", []).append(entry)

            lines = [
                (
                    f"Knowledge base overview ({len(all_entries)} active "
                    f"{'entry' if len(all_entries) == 1 else 'entries'} across "
                    f"{len(by_domain)} {'domain' if len(by_domain) == 1 else 'domains'}):\n"
                )
            ]
            for dom in sorted(by_domain):
                entries = by_domain[dom]
                lines.append(f"### Domain: `{dom}` ({len(entries)})")
                for entry in entries[:10]:
                    tbl_suffix = ""
                    if entry.tables:
                        sample = ", ".join(f"`{t}`" for t in entry.tables[:5])
                        more = f" (+{len(entry.tables) - 5} more)" if len(entry.tables) > 5 else ""
                        tbl_suffix = f" — tables: {sample}{more}"
                    lines.append(f"- **{entry.title}** (*{entry.entry_type}*){tbl_suffix}")
                if len(entries) > 10:
                    lines.append(f"- *...and {len(entries) - 10} more entries*")
                lines.append("")
            lines.append(
                'Call `get_knowledge("<domain or title>")` to inspect specific entries.'
            )
            return "\n".join(lines).rstrip()

        results = store.search(topic)
        if not results:
            active_domains = sorted({e.domain for e in store.get() if e.domain})
            if active_domains:
                dom_list = ", ".join(f"`{d}`" for d in active_domains[:15])
                return (
                    f"No knowledge found for '{topic}'. "
                    f"Available domains: {dom_list}. "
                    'Try `get_knowledge("*")` for an overview, or `discover_tables` / `get_table_schema`.'
                )
            return (
                f"No knowledge found for '{topic}'. "
                "Try `discover_tables` or `get_table_schema` instead."
            )

        topic_lower = topic.strip().lower()
        exact_title = [e for e in results if e.title.strip().lower() == topic_lower]
        if exact_title:
            others = [e for e in results if e not in exact_title]
            results = [*exact_title, *others]

        lines = [f"Found {len(results)} knowledge entries for '{topic}':\n"]
        for entry in results[:10]:
            lines.append(f"### {entry.title}")
            lines.append(
                f"*Type: {entry.entry_type} | Domain: {entry.domain} | Status: {entry.status}*"
            )
            if entry.aliases:
                lines.append(f"Aliases: {', '.join(f'`{a}`' for a in entry.aliases)}")
            if entry.tables:
                lines.append(f"Tables: {', '.join(f'`{t}`' for t in entry.tables)}")
            if entry.partition_by:
                lines.append(
                    f"Partitioned by: {', '.join(f'`{p}`' for p in entry.partition_by)}"
                )
            if entry.required_filters:
                lines.append(
                    f"Required filters: {', '.join(f'`{f}`' for f in entry.required_filters)}"
                )
            if entry.restricted_columns:
                lines.append(
                    f"Restricted columns: {', '.join(f'`{c}`' for c in entry.restricted_columns)}"
                )
            if entry.table_rules:
                rule_parts: list[str] = []
                for rule_tbl, rule_cfg in entry.table_rules.items():
                    details: list[str] = []
                    if rule_cfg.get("partition_by"):
                        details.append(
                            f"partition_by={', '.join(f'`{c}`' for c in rule_cfg['partition_by'])}"
                        )
                    if rule_cfg.get("required_filters"):
                        details.append(
                            f"required_filters={', '.join(f'`{c}`' for c in rule_cfg['required_filters'])}"
                        )
                    if rule_cfg.get("restricted_columns"):
                        details.append(
                            f"restricted_columns={', '.join(f'`{c}`' for c in rule_cfg['restricted_columns'])}"
                        )
                    if details:
                        rule_parts.append(f"`{rule_tbl}` ({'; '.join(details)})")
                if rule_parts:
                    lines.append(f"Table rules: {', '.join(rule_parts)}")
            if full:
                rendered_body = entry.body.rstrip()
            else:
                hint = (
                    f'call `get_knowledge("{entry.title}", full=True)` or '
                    '`get_table_schema("<table_name>")` for full details'
                    if entry.entry_type == "domain_catalog"
                    else f'call `get_knowledge("{entry.title}", full=True)` for full details'
                )
                rendered_body = _truncate_markdown(entry.body, 800, inspect_hint=hint)
            lines.append(f"\n{rendered_body}")
            lines.append("")

        if len(results) > 10:
            lines.append(f"*... ({len(results) - 10} more matching entries not shown)*")

        return "\n".join(lines).rstrip()

    @mcp.tool()
    async def validate_knowledge(domain: str | None = None) -> str:
        """Validate knowledge entries (tables, columns, SQL templates) live or offline."""
        active_backend: ExecutionBackend | None = None
        mode = "offline (seeded domain catalogs)"

        if cfg.is_backend_configured or state["backend"] is not None:
            try:
                active_backend = await _get_backend()
                if active_backend is not None:
                    mode = "live database backend"
            except Exception as exc:
                logger.warning("Live backend unreachable for validation; falling back offline: {}", exc)

        report = await validate_all_async(
            store,
            backend=active_backend,
            domain=domain,
            dialect=cfg.dialect or None,
        )
        report_path = write_report(report, cfg.knowledge_dir)

        lines = [
            "## Knowledge Validation Results",
            f"- Mode: {mode}",
            f"- Checked: {report.checked} entries",
            f"- Valid table references: {report.valid}",
            f"- Stale references (missing table): {report.stale}",
            f"- Broken references (missing column / invalid SQL): {report.broken}",
        ]
        if report.issues:
            lines.append("\n### Issues")
            for issue in report.issues:
                lines.append(f"- **[{issue.severity}]** `{issue.table}`: {issue.issue}")
        lines.append(f"\nFull report: `{report_path}`")
        return "\n".join(lines)

    # Gate knowledge-mutation tools by config.require_approval
    if cfg.require_approval:

        @mcp.tool()
        async def propose_learning(
            entry_type: Annotated[EntryType, Field(description=_ENTRY_TYPE_DESCRIPTION)],
            domain: str,
            title: str,
            content: str,
            tables: list[str] | None = None,
            aliases: list[str] | None = None,
            partition_by: list[str] | None = None,
            required_filters: list[str] | None = None,
            restricted_columns: list[str] | None = None,
            table_rules: dict[str, dict[str, list[str]]] | None = None,
            columns: list[str] | None = None,
        ) -> str:
            """Stage a new tribal knowledge entry in `_staging/` for human review.

            Approval is performed by a human via CLI (`knowledge approve`) or git PR.
            Pass optional ``aliases`` (e.g. ``["ARR", "annual recurring revenue"]``) for
            synonyms, acronyms, or alternate business terms used to retrieve this entry.
            For multi-table entries, scope partition/filter/PII guardrails per table using
            ``table_rules={"schema.table": {"partition_by": [...], "required_filters": [...], "restricted_columns": [...]}}``.

            Allowed ``entry_type`` values:
            - ``term_mapping``: business term or metric mapped to tables/columns/filters
            - ``join_pattern``: verified join relationship and keys between tables
            - ``query_template``: reusable validated SQL query pattern
            - ``gotcha``: caveats, edge cases, partition keys, or required filters
            - ``column_semantic``: column meaning, enum values, units, or formatting notes
            - ``domain_catalog``: domain-level table catalog (typically generated by seeding)
            """
            try:
                filepath = store.propose(
                    entry_type,
                    domain,
                    title,
                    content,
                    tables,
                    aliases=aliases,
                    partition_by=partition_by,
                    required_filters=required_filters,
                    restricted_columns=restricted_columns,
                    table_rules=table_rules,
                    columns=columns,
                )
            except (ValueError, TypeError) as exc:
                return f"**Error:** {exc}"
            return (
                f"Learning staged at `{filepath}` for human review. "
                "A human reviewer can promote it via CLI (`knowledge approve`) or git."
            )

    else:

        @mcp.tool()
        async def save_learning(
            entry_type: Annotated[EntryType, Field(description=_ENTRY_TYPE_DESCRIPTION)],
            domain: str,
            title: str,
            content: str,
            tables: list[str] | None = None,
            aliases: list[str] | None = None,
            partition_by: list[str] | None = None,
            required_filters: list[str] | None = None,
            restricted_columns: list[str] | None = None,
            table_rules: dict[str, dict[str, list[str]]] | None = None,
            columns: list[str] | None = None,
        ) -> str:
            """Save a new active tribal knowledge entry directly into the knowledge store.

            Pass optional ``aliases`` (e.g. ``["ARR", "annual recurring revenue"]``) for
            synonyms, acronyms, or alternate business terms used to retrieve this entry.
            For multi-table entries, scope partition/filter/PII guardrails per table using
            ``table_rules={"schema.table": {"partition_by": [...], "required_filters": [...], "restricted_columns": [...]}}``.

            Allowed ``entry_type`` values:
            - ``term_mapping``: business term or metric mapped to tables/columns/filters
            - ``join_pattern``: verified join relationship and keys between tables
            - ``query_template``: reusable validated SQL query pattern
            - ``gotcha``: caveats, edge cases, partition keys, or required filters
            - ``column_semantic``: column meaning, enum values, units, or formatting notes
            - ``domain_catalog``: domain-level table catalog (typically generated by seeding)
            """
            try:
                filepath = store.save_active(
                    entry_type,
                    domain,
                    title,
                    content,
                    tables,
                    aliases=aliases,
                    partition_by=partition_by,
                    required_filters=required_filters,
                    restricted_columns=restricted_columns,
                    table_rules=table_rules,
                    columns=columns,
                )
            except (ValueError, TypeError) as exc:
                return f"**Error:** {exc}"
            return f"Saved active learning at `{filepath}`."

        @mcp.tool()
        async def update_learning(title: str, new_content: str) -> str:
            """Update the body of an existing active knowledge entry."""
            try:
                filepath = store.update_entry(title, new_content)
                return f"Updated entry at `{filepath}`."
            except (FileNotFoundError, ValueError) as exc:
                return str(exc)

        @mcp.tool()
        async def deprecate_learning(title: str) -> str:
            """Mark an active knowledge entry as deprecated so it stops appearing in searches."""
            try:
                filepath = store.deprecate(title)
                return (
                    f"Deprecated entry at `{filepath}`. It will no longer appear in searches."
                )
            except (FileNotFoundError, ValueError) as exc:
                return str(exc)

    # Register explicitly allowlisted read-only upstream MCP passthrough tools
    if isinstance(backend, McpProxyBackend) and backend.is_connected:
        _sync_passthrough_tools(backend)

    return mcp


@dataclass(frozen=True)
class _IndexedKnowledgeEntry:
    """Active knowledge entry mapped to a deterministic domain, slug, and MCP URI."""

    domain: str
    slug: str
    uri: str
    entry: KnowledgeEntry


class _DynamicKnowledgeResourceManager(ResourceManager):
    """ResourceManager that dynamically enumerates active knowledge resources from disk."""

    def __init__(
        self,
        dynamic_provider: Callable[[], list[Resource]],
        *,
        warn_on_duplicate_resources: bool = True,
    ) -> None:
        super().__init__(warn_on_duplicate_resources=warn_on_duplicate_resources)
        self._dynamic_provider = dynamic_provider

    def list_resources(self) -> list[Resource]:
        static_resources = list(self._resources.values())
        seen_uris = {str(res.uri) for res in static_resources}
        dynamic_resources = [
            res for res in self._dynamic_provider() if str(res.uri) not in seen_uris
        ]
        return [*static_resources, *dynamic_resources]


def _encode_uri_segment(value: str) -> str:
    return quote(value, safe="-._~")


def _build_domain_uri(domain: str) -> str:
    return f"sqlkeeper://domains/{_encode_uri_segment(domain)}"


def _build_entry_uri(domain: str, slug: str) -> str:
    return f"sqlkeeper://domains/{_encode_uri_segment(domain)}/{_encode_uri_segment(slug)}"


def _is_valid_utf8_text(value: str) -> bool:
    try:
        value.encode("utf-8")
    except UnicodeEncodeError:
        return False
    return True


def _is_safe_resource_domain(domain: str) -> bool:
    if not domain or not domain.strip() or domain != domain.strip():
        return False
    if not _is_valid_utf8_text(domain):
        return False
    if domain.startswith((".", "_")):
        return False
    if any(ch in domain for ch in ("/", "\\", "\x00")):
        return False
    if domain in (".", ".."):
        return False
    return DEFAULT_RESOURCE_SECURITY.validate({"domain": domain}) is None


def _is_safe_resource_slug(slug: str) -> bool:
    if not slug or not slug.strip():
        return False
    if not _is_valid_utf8_text(slug):
        return False
    if "\\" in slug or "\x00" in slug:
        return False
    parts = slug.split("/")
    if any(not part or part in (".", "..") for part in parts):
        return False
    if any(part.startswith("_") for part in parts[:-1]):
        return False
    if "_staging" in parts or "_validation" in parts:
        return False
    return DEFAULT_RESOURCE_SECURITY.validate({"slug": slug}) is None


def _iter_safe_domain_markdown_files(domains_dir: Path) -> list[Path]:
    """Yield regular Markdown files strictly inside ``domains_dir``, rejecting symlinks."""
    if not domains_dir.exists() or domains_dir.is_symlink() or not domains_dir.is_dir():
        return []

    found: list[Path] = []
    seen_resolved: set[Path] = set()

    def _walk(current: Path) -> None:
        try:
            children = sorted(current.iterdir(), key=lambda p: p.name)
        except OSError:
            return
        for child in children:
            if child.is_symlink():
                continue
            if child.is_dir():
                if child.name.startswith("_"):
                    continue
                _walk(child)
                continue
            if not child.is_file() or child.suffix != ".md":
                continue
            try:
                resolved = _ensure_within(child, domains_dir)
            except ValueError:
                continue
            if resolved in seen_resolved:
                continue
            seen_resolved.add(resolved)
            found.append(resolved)

    _walk(domains_dir)
    return found


def _derive_stable_entry_slug(rel_to_domains: Path, domain: str) -> str:
    """Derive a permanent, collision-free URI slug from a file's path under ``domains/``."""
    parts = rel_to_domains.parts
    if len(parts) == 1:
        stem = rel_to_domains.stem
        return "~catalog" if stem == domain else f"~root/{stem}"
    if parts[0] == domain:
        inner = Path(*parts[1:]).with_suffix("").as_posix()
        return f"~entry/{inner}" if inner.startswith("~") else inner
    return f"~ext/{rel_to_domains.with_suffix('').as_posix()}"


def _load_active_knowledge_index(
    store: KnowledgeBackend,
) -> dict[str, list[_IndexedKnowledgeEntry]]:
    """Build a fresh, deterministic domain -> active entries index offline.

    Reads active entries from ``domains/``, and when ``store.remote_policy.enabled``
    is True, also includes policy-allowed active cached entries from ``remotes/``
    without performing any network calls or leaking entries across PDS/DID/space
    boundaries.
    """
    domains_resolved = store.domains_dir.resolve()
    by_domain: dict[str, list[_IndexedKnowledgeEntry]] = {}
    seen_uris: set[str] = set()

    def _index_entry(
        resolved: Path,
        entry: KnowledgeEntry,
        *,
        slug: str,
        inferred_domain: str,
    ) -> None:
        if entry.status != "active" or entry.is_staged:
            return
        if not _is_valid_utf8_text(entry.title) or not _is_valid_utf8_text(entry.body):
            return

        raw_domain = entry.domain or inferred_domain or "general"
        if not isinstance(raw_domain, str) or not _is_valid_utf8_text(raw_domain):
            return
        domain = raw_domain.strip()
        if not _is_safe_resource_domain(domain):
            return

        if not _is_safe_resource_slug(slug):
            return

        try:
            domain_uri = _build_domain_uri(domain)
            uri = _build_entry_uri(domain, slug)
        except Exception:
            return
        if len(domain_uri) > DEFAULT_MAX_URI_LENGTH or len(uri) > DEFAULT_MAX_URI_LENGTH:
            return
        if uri in seen_uris:
            return

        item = _IndexedKnowledgeEntry(
            domain=domain,
            slug=slug,
            uri=uri,
            entry=entry,
        )
        try:
            rendered_preview = _render_entry_markdown(item)
            if not _is_valid_utf8_text(rendered_preview):
                return
        except Exception:
            return

        seen_uris.add(uri)
        by_domain.setdefault(domain, []).append(item)

    for resolved in _iter_safe_domain_markdown_files(store.domains_dir):
        try:
            entry = _parse_md(str(resolved), strict_frontmatter=True)
        except Exception:
            continue
        try:
            rel_to_domains = resolved.relative_to(domains_resolved)
        except ValueError:
            continue

        inferred_domain = (
            rel_to_domains.parts[0] if len(rel_to_domains.parts) >= 2 else rel_to_domains.stem
        )
        raw_domain = entry.domain or inferred_domain or "general"
        domain_for_slug = raw_domain.strip() if isinstance(raw_domain, str) else "general"
        slug = _derive_stable_entry_slug(rel_to_domains, domain_for_slug)
        _index_entry(resolved, entry, slug=slug, inferred_domain=inferred_domain)

    remote_policy = getattr(store, "remote_policy", None)
    if remote_policy is not None and remote_policy.enabled:
        root_resolved = store.root.resolve()
        remotes_dir = store.root / "remotes"
        remotes_resolved = remotes_dir.resolve()
        for resolved in _iter_safe_domain_markdown_files(remotes_dir):
            try:
                rel_to_root = resolved.relative_to(root_resolved)
                rel_to_remotes = resolved.relative_to(remotes_resolved)
            except ValueError:
                continue
            if (
                remote_policy.pds_key is not None
                and (len(rel_to_root.parts) < 3 or rel_to_root.parts[1] != remote_policy.pds_key)
            ):
                continue
            try:
                entry = _parse_md(str(resolved), strict_frontmatter=True)
            except Exception:
                continue
            if not store.is_allowed_remote_entry(entry, rel_parts=rel_to_root.parts):
                continue
            inferred_domain = (
                rel_to_remotes.parts[-2] if len(rel_to_remotes.parts) >= 2 else rel_to_remotes.stem
            )
            slug = f"~remote/{rel_to_remotes.with_suffix('').as_posix()}"
            _index_entry(resolved, entry, slug=slug, inferred_domain=inferred_domain)

    for domain_entries in by_domain.values():
        domain_entries.sort(
            key=lambda item: (
                0 if item.entry.entry_type == "domain_catalog" else 1,
                item.slug,
            )
        )

    return dict(sorted(by_domain.items()))


def _format_table_rules_inline(table_rules: dict[str, dict[str, list[str]]]) -> str:
    rule_parts: list[str] = []
    for rule_tbl, rule_cfg in table_rules.items():
        details: list[str] = []
        if rule_cfg.get("partition_by"):
            details.append(
                f"partition_by={', '.join(f'`{c}`' for c in rule_cfg['partition_by'])}"
            )
        if rule_cfg.get("required_filters"):
            details.append(
                f"required_filters={', '.join(f'`{c}`' for c in rule_cfg['required_filters'])}"
            )
        if rule_cfg.get("restricted_columns"):
            details.append(
                f"restricted_columns={', '.join(f'`{c}`' for c in rule_cfg['restricted_columns'])}"
            )
        if details:
            rule_parts.append(f"`{rule_tbl}` ({'; '.join(details)})")
    return ", ".join(rule_parts)


def _render_entry_metadata_lines(
    item: _IndexedKnowledgeEntry,
    *,
    include_domain: bool = True,
) -> list[str]:
    entry = item.entry
    lines = [f"- **URI:** `{item.uri}`"]
    if include_domain:
        lines.append(f"- **Domain:** `{item.domain}`")
    if entry.entry_type:
        lines.append(f"- **Type:** `{entry.entry_type}`")
    lines.append(f"- **Status:** `{entry.status}`")
    confidence = entry.metadata.get("confidence")
    if confidence:
        lines.append(f"- **Confidence:** `{confidence}`")
    created = entry.metadata.get("created")
    if created:
        lines.append(f"- **Created:** `{created}`")
    validated = entry.metadata.get("validated")
    if validated:
        lines.append(f"- **Validated:** `{validated}`")
    if entry.aliases:
        lines.append(f"- **Aliases:** {', '.join(f'`{a}`' for a in entry.aliases)}")
    if entry.tables:
        lines.append(f"- **Tables:** {', '.join(f'`{t}`' for t in entry.tables)}")
    if isinstance(entry.columns, list) and entry.columns:
        cols = [str(c).strip() for c in entry.columns if str(c).strip()]
        if cols:
            lines.append(f"- **Columns:** {', '.join(f'`{c}`' for c in cols)}")
    elif isinstance(entry.columns, str) and entry.columns.strip():
        lines.append(f"- **Columns:** `{entry.columns.strip()}`")
    elif isinstance(entry.columns, dict) and entry.columns:
        col_parts: list[str] = []
        for tbl, cols in entry.columns.items():
            if isinstance(cols, list):
                cleaned = [str(c).strip() for c in cols if str(c).strip()]
                if cleaned:
                    col_parts.append(f"`{tbl}` ({', '.join(f'`{c}`' for c in cleaned)})")
            elif isinstance(cols, str) and cols.strip():
                col_parts.append(f"`{tbl}` (`{cols.strip()}`)")
        if col_parts:
            lines.append(f"- **Columns:** {', '.join(col_parts)}")
    if entry.partition_by:
        lines.append(f"- **Partitioned by:** {', '.join(f'`{p}`' for p in entry.partition_by)}")
    if entry.required_filters:
        lines.append(
            f"- **Required filters:** {', '.join(f'`{f}`' for f in entry.required_filters)}"
        )
    if entry.restricted_columns:
        lines.append(
            f"- **Restricted columns:** {', '.join(f'`{c}`' for c in entry.restricted_columns)}"
        )
    if entry.table_rules:
        rendered_rules = _format_table_rules_inline(entry.table_rules)
        if rendered_rules:
            lines.append(f"- **Table rules:** {rendered_rules}")
    return lines


def _render_domains_index_markdown(
    index: dict[str, list[_IndexedKnowledgeEntry]],
) -> str:
    if not index:
        return "# SQLKeeper Knowledge Domains\n\nNo active knowledge entries found yet."

    total_entries = sum(len(entries) for entries in index.values())
    lines = [
        "# SQLKeeper Knowledge Domains",
        "",
        f"Active domains: {len(index)} | Active entries: {total_entries}",
    ]
    for domain, entries in index.items():
        unit = "entry" if len(entries) == 1 else "entries"
        lines.extend(
            [
                "",
                f"## `{domain}` ({len(entries)} {unit})",
                "",
                f"Resource: `{_build_domain_uri(domain)}`",
                "",
            ]
        )
        for item in entries:
            entry = item.entry
            type_label = entry.entry_type or "knowledge"
            tbl_suffix = ""
            if entry.tables:
                sample = ", ".join(f"`{t}`" for t in entry.tables[:5])
                more = f" (+{len(entry.tables) - 5} more)" if len(entry.tables) > 5 else ""
                tbl_suffix = f" — tables: {sample}{more}"
            lines.append(f"- **{entry.title}** (*{type_label}*) — `{item.uri}`{tbl_suffix}")
    return "\n".join(lines).rstrip()


def _render_domain_markdown(
    domain: str,
    entries: list[_IndexedKnowledgeEntry],
) -> str:
    domain_tables: list[str] = []
    seen_tables: set[str] = set()
    for item in entries:
        for tbl in [*item.entry.tables, *item.entry.table_rules.keys()]:
            norm = normalize_table_name(tbl)
            if norm and norm not in seen_tables:
                seen_tables.add(norm)
                domain_tables.append(tbl)

    summary = f"Active entries: {len(entries)}"
    if domain_tables:
        summary += f" | Tables: {', '.join(f'`{t}`' for t in domain_tables)}"

    lines = [
        f"# Domain: `{domain}`",
        "",
        summary,
        "",
        "## Entries",
        "",
    ]
    for item in entries:
        type_label = item.entry.entry_type or "knowledge"
        lines.append(f"- **{item.entry.title}** (*{type_label}*) — `{item.uri}`")

    for item in entries:
        lines.extend(["", "---", "", f"## {item.entry.title}", ""])
        lines.extend(_render_entry_metadata_lines(item, include_domain=False))
        body = item.entry.body.strip()
        if body:
            lines.extend(["", body])

    return "\n".join(lines).rstrip()


def _render_entry_markdown(item: _IndexedKnowledgeEntry) -> str:
    lines = [f"# {item.entry.title}", ""]
    lines.extend(_render_entry_metadata_lines(item, include_domain=True))
    body = item.entry.body.strip()
    if body:
        lines.extend(["", body])
    return "\n".join(lines).rstrip()


class _PassthroughServerTool(ServerTool):
    """MCPServer Tool that preserves an upstream tool's JSON Schema and native argument shape."""

    async def run(
        self,
        arguments: dict[str, Any],
        context: Any = None,
        convert_result: bool = False,
    ) -> Any:
        raw_args = dict(arguments or {})
        props = self.parameters.get("properties") if isinstance(self.parameters, dict) else {}
        if (
            isinstance(props, dict)
            and "arguments" not in props
            and set(raw_args.keys()) == {"arguments"}
            and isinstance(raw_args["arguments"], dict)
        ):
            result: Any = (
                f"**Error:** Passthrough tool '{self.name}' now exposes its upstream input schema "
                "and accepts its native top-level parameters directly instead of the legacy "
                '`{"arguments": {...}}` wrapper. Pass the upstream tool\'s parameters at the top level.'
            )
        else:
            result = await self.fn(raw_args)
        if convert_result:
            return self.fn_metadata.convert_result(result)
        return result


def _register_passthrough_tool(
    mcp: MCPServer,
    upstream_tool: MCPTool,
    get_backend_fn: Any,
) -> None:
    upstream_tool_name = upstream_tool.name
    upstream_schema = getattr(upstream_tool, "input_schema", None)
    if not isinstance(upstream_schema, dict) or not upstream_schema:
        upstream_schema = {"type": "object", "properties": {}}
    else:
        upstream_schema = copy.deepcopy(upstream_schema)

    async def _passthrough(arguments: dict[str, Any]) -> str:
        active = await get_backend_fn()
        if not isinstance(active, McpProxyBackend):
            return f"**Error:** Passthrough tool '{upstream_tool_name}' requires an McpProxyBackend."
        try:
            return await active.call_passthrough_tool(upstream_tool_name, arguments)
        except (BackendAuthError, BackendError) as exc:
            return f"**Error:** {exc}"

    tool = _PassthroughServerTool(
        fn=_passthrough,
        name=upstream_tool_name,
        title=getattr(upstream_tool, "title", None),
        description=(
            upstream_tool.description
            or f"Allowlisted upstream MCP read-only tool '{upstream_tool_name}'."
        ),
        parameters=upstream_schema,
        fn_metadata=func_metadata(_passthrough, structured_output=False),
        is_async=True,
        annotations=getattr(upstream_tool, "annotations", None),
    )
    mcp._tool_manager._tools[upstream_tool_name] = tool


_MD_SUBSECTION_RE = re.compile(r"^###\s+`?([^`]+?)`?\s*$")
_MD_HEADING_STOP_RE = re.compile(r"^#{1,3}\s+")
_MD_TABLE_SEP_RE = re.compile(
    r"^(?:\|\s*:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)*\|?|:?-{2,}:?\s*(?:\|\s*:?-{2,}:?\s*)+\|?)$"
)
_MD_FENCE_RE = re.compile(r"^[ ]{0,3}(`{3,}|~{3,})(.*)$")


def _update_fence_state(
    line: str, open_fence: tuple[str, int] | None
) -> tuple[str, int] | None:
    """Track CommonMark fenced code blocks (backticks and tildes of length >= 3)."""
    match = _MD_FENCE_RE.match(line)
    if not match:
        return open_fence
    marker, rest = match.group(1), match.group(2)
    fence_char, fence_len = marker[0], len(marker)
    if open_fence is None:
        # Backtick info strings cannot contain backticks per CommonMark
        if fence_char == "`" and "`" in rest:
            return None
        return (fence_char, fence_len)
    open_char, open_len = open_fence
    if fence_char == open_char and fence_len >= open_len and not rest.strip():
        return None
    return open_fence


def _is_markdown_table_row(line: str, next_line: str | None = None) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if stripped.startswith("|") or _MD_TABLE_SEP_RE.match(stripped):
        return True
    return bool(
        "|" in stripped
        and next_line is not None
        and _MD_TABLE_SEP_RE.match(next_line.strip())
    )


def _extract_table_subsection(body: str, table_name: str) -> str | None:
    """Extract only the ``### `<table>` `` subsection(s) matching ``table_name`` from a catalog."""
    lines = body.splitlines()
    sections: list[str] = []
    capturing = False
    current: list[str] = []
    open_fence: tuple[str, int] | None = None

    for line in lines:
        stripped = line.strip()
        next_fence = _update_fence_state(line, open_fence)
        in_fence = open_fence is not None or next_fence is not None

        if open_fence is None and next_fence is None:
            sub_match = _MD_SUBSECTION_RE.match(stripped)
            if sub_match:
                if capturing and current:
                    sections.append("\n".join(current).rstrip())
                    current = []
                heading_table = sub_match.group(1).strip()
                capturing = table_matches(table_name, heading_table)
                if capturing:
                    current.append(line)
                continue

            if capturing and (
                _MD_HEADING_STOP_RE.match(stripped)
                or stripped.startswith("<!-- sqlkeeper:section:")
            ):
                if current:
                    sections.append("\n".join(current).rstrip())
                    current = []
                capturing = False
                continue

        if capturing:
            current.append(line)

        if in_fence:
            open_fence = next_fence

    if capturing and current:
        sections.append("\n".join(current).rstrip())

    if not sections:
        return None
    return "\n\n".join(s for s in sections if s).strip()


def _format_truncation_notice(
    omitted_lines: int,
    omitted_chars: int,
    inspect_hint: str | None,
) -> str:
    hint_part = f" — {inspect_hint}" if inspect_hint else ""
    if omitted_lines > 0:
        unit = "line" if omitted_lines == 1 else "lines"
        stats = f"{omitted_lines} more {unit}, {omitted_chars} chars omitted"
    else:
        stats = f"{omitted_chars} chars omitted"
    return f"*... (truncated: {stats}{hint_part})*"


def _truncate_markdown(
    body: str,
    max_chars: int,
    *,
    inspect_hint: str | None = None,
) -> str:
    """Truncate Markdown on a clean line boundary without splitting table rows."""
    text = body.rstrip()
    if len(text) <= max_chars:
        return text

    lines = text.splitlines()
    kept: list[str] = []
    total_chars = 0

    for idx, line in enumerate(lines):
        addition = len(line) + (1 if kept else 0)
        if kept and total_chars + addition > max_chars:
            break
        if not kept and len(line) > max_chars:
            next_line = lines[idx + 1] if idx + 1 < len(lines) else None
            if _is_markdown_table_row(line, next_line):
                # Never slice a Markdown table row mid-row; omit it and report full omission
                return _format_truncation_notice(len(lines), len(text), inspect_hint)
            cut = line[:max_chars]
            last_space = cut.rfind(" ")
            if last_space > max_chars // 2:
                cut = cut[:last_space]
            cut = cut.rstrip()
            omitted_chars = max(len(text) - len(cut), 1)
            omitted_lines = max(len(lines) - 1, 0)
            notice = _format_truncation_notice(omitted_lines, omitted_chars, inspect_hint)
            return f"{cut}...\n\n{notice}"
        kept.append(line)
        total_chars += addition

    # Trim dangling blank lines, header-only Markdown tables, or empty trailing headings
    while kept:
        last = kept[-1].strip()
        if not last:
            kept.pop()
            continue
        # Don't leave a Markdown table separator row with no data rows underneath
        if (
            _MD_TABLE_SEP_RE.match(last)
            and len(kept) >= 2
            and _is_markdown_table_row(kept[-2], kept[-1])
        ):
            kept.pop()
            kept.pop()
            continue
        # Don't leave a lone table header whose separator row was truncated
        next_idx = len(kept)
        if (
            next_idx < len(lines)
            and _MD_TABLE_SEP_RE.match(lines[next_idx].strip())
            and _is_markdown_table_row(kept[-1], lines[next_idx])
        ):
            kept.pop()
            continue
        # Don't leave a dangling heading right at the cut point (unless it's the only line)
        if len(kept) > 1 and last.startswith("#"):
            kept.pop()
            continue
        break

    kept_count = len(kept)
    omitted_lines = max(len(lines) - kept_count, 1)
    if not kept:
        return _format_truncation_notice(len(lines), len(text), inspect_hint)

    kept_text = "\n".join(kept).rstrip()
    omitted_chars = max(len(text) - len(kept_text), 1)

    # Close any open fenced code block (backticks or tildes of any length >= 3)
    open_fence: tuple[str, int] | None = None
    for line in kept:
        open_fence = _update_fence_state(line, open_fence)
    if open_fence is not None:
        fence_char, fence_len = open_fence
        kept_text = f"{kept_text}\n{fence_char * fence_len}"

    notice = _format_truncation_notice(omitted_lines, omitted_chars, inspect_hint)
    return f"{kept_text}\n\n{notice}"


def _filter_unambiguous_backend_duplicates(
    backend_tables: list[Any],
    knowledge_tables: list[str],
) -> list[Any]:
    """Remove backend tables already shown in knowledge unless a KB reference is ambiguous.

    An unqualified knowledge table like ``orders`` suppresses a live backend table only
    when it matches that exact normalized name or uniquely identifies a single live table.
    When multiple distinct qualified live tables (e.g. ``sales.orders`` and
    ``finance.orders``) match the same unqualified knowledge name, both are kept visible.
    """
    if not backend_tables or not knowledge_tables:
        return list(backend_tables)

    backend_labels = [
        (t, normalize_table_name(t.qualified_name or t.full_name or t.name))
        for t in backend_tables
    ]
    suppressed_norms: set[str] = set()
    for kt in knowledge_tables:
        kt_norm = normalize_table_name(kt)
        if not kt_norm:
            continue
        exact_matches = [norm for _, norm in backend_labels if norm == kt_norm]
        if exact_matches:
            suppressed_norms.update(exact_matches)
            continue
        suffix_matches = [norm for _, norm in backend_labels if norm and table_matches(norm, kt_norm)]
        if len(set(suffix_matches)) == 1:
            suppressed_norms.add(suffix_matches[0])

    return [t for t, norm in backend_labels if norm not in suppressed_norms]


def _format_cell(value: Any) -> str:
    """Format a cell value for markdown table display."""
    if value is None:
        return "*null*"
    s = str(value)
    if len(s) > 100:
        s = s[:97] + "..."
    return s.replace("|", "\\|")


def run_server(config: Config | None = None) -> None:
    """Start the MCP server over stdio using the provided ``Config``."""
    server = create_server(config)
    server.run(transport="stdio")
