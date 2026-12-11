"""MCP stdio server exposing query agent tools via FastMCP."""

from __future__ import annotations

from mcp.server.fastmcp import FastMCP
from trino.exceptions import HttpError, TrinoAuthError

from query_agent.config import Config, load_config
from query_agent.connection import TrinoConnectionError, get_trino_connection
from query_agent.executor import execute_query
from query_agent.knowledge.store import KnowledgeStore
from query_agent.knowledge.validator import validate_all, write_report
from query_agent.schema import (
    TableInfo,
    _extract_keywords,
    get_schema,
)
from query_agent.schema import discover_tables as _discover_tables


def _is_auth_error(exc: Exception) -> bool:
    if isinstance(exc, TrinoAuthError):
        return True
    return isinstance(exc, HttpError) and "401" in str(exc)


_AUTH_SETUP_INSTRUCTIONS = """
ACTION REQUIRED — Trino credentials not configured.

Step 1: Set TRINO_HOST to your Trino server, plus TRINO_USERNAME and
TRINO_PASSWORD if it requires password authentication. Do not store the
password in a plaintext config file. On macOS you can keep it in the Keychain
(run once in your terminal; enter your Trino password when prompted):
   security add-generic-password -s "query-agent-trino" -a "you@example.com" -w

Step 2: Open your MCP client config (Claude Code: ~/.claude.json) and set the
query-agent entry, for example:
   "query-agent": {
     "command": "/bin/sh",
     "args": ["-c", "TRINO_PASSWORD=$(security find-generic-password -s query-agent-trino -w) query-agent serve"],
     "env": { "TRINO_HOST": "trino.example.com", "TRINO_USERNAME": "you@example.com" }
   }

Step 3: Save the file, fully quit and reopen your AI client, then start a new conversation.

Do NOT retry — it will fail again until credentials are configured and the client is restarted.
""".strip()

mcp = FastMCP(
    "query-agent",
    instructions=(
        "Query Agent provides tools to explore and query a Trino data warehouse. "
        "Use discover_tables to find relevant tables, get_table_schema for column details, "
        "run_query to execute SELECT queries, and get_knowledge to search accumulated "
        "domain knowledge. After successful queries, consider calling propose_learning "
        "to document useful patterns for future reference, then approve_learning to "
        "promote them. Use update_learning and deprecate_learning to manage existing "
        "knowledge entries. Use validate_knowledge to check knowledge entries against "
        "the live schema.\n\n"
        "AUTHENTICATION: If any tool returns a 401 Unauthorized error or a "
        "'No Trino credentials configured' error, tell the user exactly:\n\n"
        + _AUTH_SETUP_INSTRUCTIONS
    ),
)

_config: Config | None = None
_store: KnowledgeStore | None = None


def _get_config() -> Config:
    global _config
    if _config is None:
        _config = load_config()
    return _config


def _get_store() -> KnowledgeStore:
    global _store
    if _store is None:
        _store = KnowledgeStore(_get_config().knowledge_dir)
    return _store


@mcp.tool()
def discover_tables(question: str) -> str:
    """Search for relevant database tables given a natural language question.

    Searches knowledge base first, then falls back to INFORMATION_SCHEMA.
    Use this when you need to find which tables contain the data for a query.

    Args:
        question: Natural language description of what data you're looking for
    """
    config = _get_config()
    store = _get_store()

    knowledge_entries = store.search(question)
    knowledge_tables = []
    for entry in knowledge_entries[:5]:
        for table_ref in entry.tables:
            parts = table_ref.split(".")
            if len(parts) == 1:
                tbl_catalog = config.catalog
                tbl_schema = ""
                tbl_name = parts[0]
            elif len(parts) == 2:
                tbl_catalog = config.catalog
                tbl_schema, tbl_name = parts
            else:
                tbl_catalog, tbl_schema, tbl_name = parts[0], parts[1], parts[2]
            knowledge_tables.append(
                TableInfo(catalog=tbl_catalog, schema=tbl_schema, name=tbl_name)
            )

    trino_error: str | None = None
    schema_only: list = []
    try:
        conn = get_trino_connection(config)
        results = _discover_tables(
            conn, question, config.catalog, knowledge_results=knowledge_tables
        )
        knowledge_table_names = set()
        for entry in knowledge_entries[:5]:
            knowledge_table_names.update(entry.tables)
        schema_only = [
            t
            for t in results
            if t.full_name not in knowledge_table_names
            and t.name not in knowledge_table_names
        ]
    except TrinoConnectionError as exc:
        trino_error = str(exc)
    except Exception as exc:
        if not _is_auth_error(exc):
            raise
        trino_error = _AUTH_SETUP_INSTRUCTIONS

    total_shown = 0
    lines = []

    if knowledge_entries:
        lines.append("### From Knowledge Base")
        for entry in knowledge_entries[:5]:
            # Only show tables that match the query, not the entire domain catalog
            if entry.entry_type == "domain_catalog" and entry.tables:
                # Filter domain catalog tables to those matching query keywords
                keywords = _extract_keywords(question)
                matching = (
                    [t for t in entry.tables if any(kw in t.lower() for kw in keywords)]
                    if keywords
                    else entry.tables[:10]
                )
                if matching:
                    lines.append(f"- **{entry.title}** ({entry.domain})")
                    lines.append(
                        f"  Tables: {', '.join(f'`{t}`' for t in matching[:15])}"
                    )
                    if len(matching) > 15:
                        lines.append(f"  *...and {len(matching) - 15} more*")
                    total_shown += len(matching[:15])
            else:
                lines.append(f"- **{entry.title}** ({entry.domain})")
                if entry.tables:
                    lines.append(
                        f"  Tables: {', '.join(f'`{t}`' for t in entry.tables[:10])}"
                    )
                    total_shown += len(entry.tables[:10])
        lines.append("")

    if schema_only:
        display = schema_only[:20]
        lines.append("### From INFORMATION_SCHEMA")
        for table in display:
            lines.append(f"- `{table.full_name or table.name}`")
        total_shown += len(display)
        if len(schema_only) > 20:
            lines.append(
                f"*...and {len(schema_only) - 20} more from INFORMATION_SCHEMA*"
            )

    if trino_error:
        quoted_trino_error = "\n".join(
            f"> {line}" for line in trino_error.splitlines()
        )
        lines.insert(
            0,
            f"> ⚠️ **Trino unreachable** — knowledge base results only.\n{quoted_trino_error}\n",
        )
    lines.insert(0, f"Found {total_shown} relevant tables:\n")
    return "\n".join(lines)


@mcp.tool()
def get_table_schema(table_name: str) -> str:
    """Get the full column listing for a specific table, including types and comments.

    Also includes any knowledge base entries related to this table.

    Args:
        table_name: Fully qualified table name (schema.table or catalog.schema.table)
    """
    config = _get_config()
    store = _get_store()
    try:
        conn = get_trino_connection(config)
    except TrinoConnectionError as exc:
        return f"Cannot retrieve schema — Trino is unreachable.\n{exc}"
    except Exception as exc:
        if not _is_auth_error(exc):
            raise
        return f"401 Unauthorized — {_AUTH_SETUP_INSTRUCTIONS}"

    try:
        schema = get_schema(conn, table_name, config.catalog)
    except Exception as exc:
        if _is_auth_error(exc):
            return f"401 Unauthorized — {_AUTH_SETUP_INSTRUCTIONS}"
        raise
    if schema is None:
        return f"Table '{table_name}' not found. Use discover_tables to search for tables."

    lines = [
        f"# `{schema.qualified_name}`",
    ]
    if schema.comment:
        lines.append(f"\n{schema.comment}")

    lines.append(f"\n## Columns ({len(schema.columns)})\n")
    lines.append("| Column | Type | Description |")
    lines.append("|--------|------|-------------|")
    for col in schema.columns:
        lines.append(f"| `{col.name}` | `{col.data_type}` | {col.comment} |")

    knowledge = store.search(table_name)
    if knowledge:
        lines.append("\n## Knowledge Base Context\n")
        for entry in knowledge[:3]:
            lines.append(f"### {entry.title}")
            lines.append(entry.body[:500])

    return "\n".join(lines)


@mcp.tool()
def run_query(sql: str, limit: int = 100) -> str:
    """Execute a SELECT query against Trino and return results with assumptions.

    The query is validated for safety (SELECT-only), a LIMIT is injected if missing,
    and assumptions about the query are extracted and returned.

    Args:
        sql: SQL SELECT query to execute
        limit: Maximum rows to return (default 100, max 10000)
    """
    config = _get_config()
    store = _get_store()
    try:
        conn = get_trino_connection(config)
    except TrinoConnectionError as exc:
        return f"Cannot execute query — Trino is unreachable.\n{exc}"
    except Exception as exc:
        if not _is_auth_error(exc):
            raise
        return f"401 Unauthorized — {_AUTH_SETUP_INSTRUCTIONS}"

    all_entries = store.get()
    knowledge_tables = []
    for entry in all_entries:
        knowledge_tables.extend(entry.tables)

    try:
        result = execute_query(
            conn, sql, config, limit=limit, knowledge_tables=knowledge_tables
        )
    except Exception as exc:
        if not _is_auth_error(exc):
            raise
        return f"401 Unauthorized — {_AUTH_SETUP_INSTRUCTIONS}"

    if result.error:
        if "401" in result.error or "Unauthorized" in result.error:
            return f"401 Unauthorized — {_AUTH_SETUP_INSTRUCTIONS}"
        lines = [f"**Error:** {result.error}"]
        if result.assumptions_text:
            lines.append(f"\n{result.assumptions_text}")
        return "\n".join(lines)

    lines = []

    if result.assumptions_text:
        lines.append(result.assumptions_text)
        lines.append("")

    lines.append(
        f"**{result.row_count} rows** returned in {result.execution_time_ms}ms"
    )
    if result.truncated:
        lines.append("*(Results truncated to LIMIT — there may be more rows)*")
    lines.append("")

    if result.columns and result.rows:
        lines.append("| " + " | ".join(result.columns) + " |")
        lines.append("| " + " | ".join("---" for _ in result.columns) + " |")

        # Rows (cap at 50 for readability)
        display_rows = result.rows[:50]
        for row in display_rows:
            cells = [_format_cell(c) for c in row]
            lines.append("| " + " | ".join(cells) + " |")

        if len(result.rows) > 50:
            lines.append(f"\n*({len(result.rows) - 50} more rows not displayed)*")

    lines.append(f"\n**SQL executed:**\n```sql\n{result.sql_executed}\n```")

    if result.suggested_learnings:
        lines.append(
            "\n---\n**Suggested learnings** (call `propose_learning` to save):"
        )
        for learning in result.suggested_learnings:
            lines.append(f"- [{learning['type']}] {learning['suggestion']}")

    return "\n".join(lines)


@mcp.tool()
def get_knowledge(topic: str) -> str:
    """Search accumulated knowledge about tables, joins, gotchas, and business terms.

    Args:
        topic: Search query — can be a table name, business term, or domain name
    """
    store = _get_store()
    results = store.search(topic)

    if not results:
        return f"No knowledge found for '{topic}'. Try discover_tables or get_table_schema instead."

    lines = [f"Found {len(results)} knowledge entries for '{topic}':\n"]
    for entry in results[:10]:
        lines.append(f"### {entry.title}")
        lines.append(
            f"*Type: {entry.entry_type} | Domain: {entry.domain} | Status: {entry.status}*"
        )
        if entry.tables:
            lines.append(f"Tables: {', '.join(f'`{t}`' for t in entry.tables)}")
        lines.append(f"\n{entry.body[:800]}")
        lines.append("")

    return "\n".join(lines)


@mcp.tool()
def propose_learning(
    entry_type: str,
    domain: str,
    title: str,
    content: str,
    tables: list[str] | None = None,
) -> str:
    """Stage a new knowledge entry for human review.

    Call this after a successful query to document useful patterns, join logic,
    or business term mappings for future reference.

    Args:
        entry_type: One of: term_mapping, join_pattern, query_template, gotcha, column_semantic
        domain: Domain name (e.g., sales, finance, inventory)
        title: Short descriptive title
        content: Detailed knowledge content in markdown
        tables: List of table names this knowledge relates to
    """
    store = _get_store()
    filepath = store.propose(entry_type, domain, title, content, tables)
    return f"Learning staged at `{filepath}`. Call `approve_learning` with title='{title}' to promote it, or approve_all=True to approve all staged entries."


@mcp.tool()
def approve_learning(title: str | None = None, approve_all: bool = False) -> str:
    """Approve staged knowledge entries so they become searchable.

    Call this after propose_learning to promote entries without leaving the session.
    Use title to match a specific entry, or approve_all=True to approve everything staged.

    Args:
        title: Substring to match against staged entry titles (approves all matches)
        approve_all: If True, approve all staged entries regardless of title
    """
    store = _get_store()

    try:
        if approve_all:
            destinations = store.approve_all()
            if not destinations:
                return "No staged entries to approve."
            lines = [f"Approved {len(destinations)} entry(ies):"]
            for dest in destinations:
                lines.append(f"  - `{dest}`")
            return "\n".join(lines)

        if not title:
            return "Provide a `title` to match or set `approve_all=True`."

        destinations = store.approve_by_title(title)
        lines = [f"Approved {len(destinations)} entry(ies) matching '{title}':"]
        for dest in destinations:
            lines.append(f"  - `{dest}`")
        return "\n".join(lines)
    except FileNotFoundError as e:
        return str(e)


@mcp.tool()
def update_learning(title: str, new_content: str) -> str:
    """Update the content of an existing active knowledge entry.

    Use this to correct inaccurate knowledge (e.g., wrong join patterns,
    outdated column descriptions) without creating a new entry.

    Args:
        title: Substring matching the title of the entry to update (must match exactly one)
        new_content: The new markdown body content to replace the existing content
    """
    store = _get_store()
    try:
        filepath = store.update_entry(title, new_content)
        return f"Updated entry at `{filepath}`."
    except (FileNotFoundError, ValueError) as e:
        return str(e)


@mcp.tool()
def deprecate_learning(title: str) -> str:
    """Mark a knowledge entry as deprecated so it stops appearing in searches.

    Use this when knowledge is outdated or superseded by a newer entry.

    Args:
        title: Substring matching the title of the entry to deprecate (must match exactly one)
    """
    store = _get_store()
    try:
        filepath = store.deprecate(title)
        return (
            f"Deprecated entry at `{filepath}`. It will no longer appear in searches."
        )
    except (FileNotFoundError, ValueError) as e:
        return str(e)


@mcp.tool()
def validate_knowledge(domain: str | None = None) -> str:
    """Check knowledge entries against live INFORMATION_SCHEMA for freshness.

    Args:
        domain: Optional domain to validate (validates all if omitted)
    """
    config = _get_config()
    store = _get_store()
    try:
        conn = get_trino_connection(config)
    except TrinoConnectionError as exc:
        return f"Cannot validate knowledge — Trino is unreachable.\n{exc}"
    except Exception as exc:
        if not _is_auth_error(exc):
            raise
        return f"401 Unauthorized — {_AUTH_SETUP_INSTRUCTIONS}"

    report = validate_all(store, conn, config.catalog, domain)
    report_path = write_report(report, config.knowledge_dir)

    lines = [
        "## Knowledge Validation Results",
        f"- Checked: {report.checked} entries",
        f"- Valid table references: {report.valid}",
        f"- Stale table references: {report.stale}",
        f"- Broken table references: {report.broken}",
    ]
    if report.issues:
        lines.append("\n### Issues")
        for issue in report.issues:
            lines.append(f"- **[{issue.severity}]** `{issue.table}`: {issue.issue}")

    lines.append(f"\nFull report: `{report_path}`")
    return "\n".join(lines)


def _format_cell(value) -> str:
    """Format a cell value for markdown table display."""
    if value is None:
        return "*null*"
    s = str(value)
    if len(s) > 100:
        s = s[:97] + "..."
    s = s.replace("|", "\\|")
    return s


def run_server():
    """Start the MCP server (stdio transport)."""
    mcp.run(transport="stdio")
