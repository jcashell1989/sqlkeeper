"""Tests for MCPServer wiring, tool gating, graceful degradation, and proxy passthrough."""

from __future__ import annotations

import sqlite3
import sys
import textwrap
from typing import Annotated
from unittest.mock import AsyncMock

import pytest
from pydantic import Field

from sqlkeeper.backends import BackendError, DirectBackend
from sqlkeeper.config import BackendConfig, Config
from sqlkeeper.knowledge.store import VALID_ENTRY_TYPES, KnowledgeStore
from sqlkeeper.mcp_server import create_server


def _extract_text(call_tool_result) -> str:
    """Extract text from MCPServer.call_tool() return value."""
    if hasattr(call_tool_result, "content"):
        content = call_tool_result.content
    elif isinstance(call_tool_result, tuple):
        content = call_tool_result[0]
    else:
        content = call_tool_result
    return "\n".join(getattr(c, "text", str(c)) for c in content)


@pytest.fixture
def sqlite_dsn(tmp_path):
    db_path = tmp_path / "mcp_test.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            amount REAL,
            order_date TEXT
        );
        CREATE TABLE products (
            product_id INTEGER PRIMARY KEY,
            sku TEXT
        );
        INSERT INTO orders VALUES
            (1, 25.0, '2026-03-01'),
            (2, 50.0, '2026-03-02');
        """
    )
    conn.commit()
    conn.close()
    return f"sqlite:///{db_path}"


class TestToolGatingByApprovalMode:
    @pytest.mark.asyncio
    async def test_default_mode_exposes_direct_write_tools(self, tmp_path):
        cfg = Config(knowledge_dir=str(tmp_path / "k"), require_approval=False)
        server = create_server(cfg)
        tool_names = {t.name for t in await server.list_tools()}

        assert {"save_learning", "update_learning", "deprecate_learning"} <= tool_names
        assert "propose_learning" not in tool_names
        assert "approve_learning" not in tool_names

        # Save, search, update, deprecate end-to-end
        save_out = _extract_text(
            await server.call_tool(
                "save_learning",
                {
                    "entry_type": "gotcha",
                    "domain": "sales",
                    "title": "Orders Partitioning",
                    "content": "Filter orders by order_date.",
                    "tables": ["orders"],
                    "partition_by": ["order_date"],
                },
            )
        )
        assert "Saved active learning" in save_out

        get_out = _extract_text(await server.call_tool("get_knowledge", {"topic": "orders"}))
        assert "Orders Partitioning" in get_out
        assert "order_date" in get_out

        upd_out = _extract_text(
            await server.call_tool(
                "update_learning",
                {"title": "Orders Partitioning", "new_content": "Always filter by order_date."},
            )
        )
        assert "Updated entry" in upd_out

        dep_out = _extract_text(
            await server.call_tool("deprecate_learning", {"title": "Orders Partitioning"})
        )
        assert "Deprecated entry" in dep_out

        after_dep = _extract_text(await server.call_tool("get_knowledge", {"topic": "orders"}))
        assert "No knowledge found" in after_dep

    @pytest.mark.asyncio
    async def test_approval_mode_exposes_only_propose_learning(self, tmp_path):
        cfg = Config(knowledge_dir=str(tmp_path / "k"), require_approval=True)
        server = create_server(cfg)
        tool_names = {t.name for t in await server.list_tools()}

        assert "propose_learning" in tool_names
        assert "save_learning" not in tool_names
        assert "update_learning" not in tool_names
        assert "deprecate_learning" not in tool_names
        assert "approve_learning" not in tool_names

        prop_out = _extract_text(
            await server.call_tool(
                "propose_learning",
                {
                    "entry_type": "term_mapping",
                    "domain": "sales",
                    "title": "Net Revenue",
                    "content": "Revenue after refunds.",
                    "tables": ["orders"],
                },
            )
        )
        assert "Learning staged" in prop_out

        # Must NOT appear in search until human approves via CLI/store
        search_before = _extract_text(
            await server.call_tool("get_knowledge", {"topic": "Net Revenue"})
        )
        assert "No knowledge found" in search_before

        store = KnowledgeStore(cfg.knowledge_dir)
        store.approve_all()
        search_after = _extract_text(
            await server.call_tool("get_knowledge", {"topic": "Net Revenue"})
        )
        assert "Net Revenue" in search_after

    @pytest.mark.asyncio
    async def test_save_and_propose_learning_per_table_rules_and_multi_table_rejection(
        self, tmp_path, sqlite_dsn
    ):
        cfg = Config(dsn=sqlite_dsn, knowledge_dir=str(tmp_path / "k"), require_approval=False)
        async with DirectBackend(sqlite_dsn) as backend:
            server = create_server(cfg, backend=backend)

            # Reject ambiguous entry-level partition_by on multi-table entry
            err_out = _extract_text(
                await server.call_tool(
                    "save_learning",
                    {
                        "entry_type": "gotcha",
                        "domain": "commerce",
                        "title": "Ambiguous Rule",
                        "content": "Filter orders by order_date.",
                        "tables": ["orders", "products"],
                        "partition_by": ["order_date"],
                    },
                )
            )
            assert "**Error:**" in err_out
            assert "table_rules" in err_out

            # Accept per-table scoped table_rules
            ok_out = _extract_text(
                await server.call_tool(
                    "save_learning",
                    {
                        "entry_type": "gotcha",
                        "domain": "commerce",
                        "title": "Orders And Products",
                        "content": "Filter orders by order_date; products is a small dimension.",
                        "tables": ["orders", "products"],
                        "table_rules": {"orders": {"partition_by": ["order_date"]}},
                    },
                )
            )
            assert "Saved active learning" in ok_out

            # Querying products must NOT emit a false-positive warning for order_date
            prod_out = _extract_text(
                await server.call_tool("run_query", {"sql": "SELECT sku FROM products"})
            )
            assert "order_date" not in prod_out

            # Querying orders without filter MUST warn on order_date
            ord_out = _extract_text(
                await server.call_tool("run_query", {"sql": "SELECT amount FROM orders"})
            )
            assert "order_date" in ord_out

            # get_table_schema surfaces per-table rule only on orders, not products
            ord_schema = _extract_text(
                await server.call_tool("get_table_schema", {"table_name": "orders"})
            )
            assert "Partitioned by:** `order_date`" in ord_schema

            prod_schema = _extract_text(
                await server.call_tool("get_table_schema", {"table_name": "products"})
            )
            assert "Partitioned by:" not in prod_schema

        # Also verify propose_learning accepts table_rules in approval mode
        cfg_appr = Config(knowledge_dir=str(tmp_path / "k_appr"), require_approval=True)
        server_appr = create_server(cfg_appr)
        prop_err = _extract_text(
            await server_appr.call_tool(
                "propose_learning",
                {
                    "entry_type": "gotcha",
                    "domain": "commerce",
                    "title": "Ambiguous Staged Rule",
                    "content": "Bad.",
                    "tables": ["orders", "products"],
                    "required_filters": ["order_date"],
                },
            )
        )
        assert "**Error:**" in prop_err
        prop_ok = _extract_text(
            await server_appr.call_tool(
                "propose_learning",
                {
                    "entry_type": "gotcha",
                    "domain": "commerce",
                    "title": "Scoped Staged Rule",
                    "content": "Good.",
                    "tables": ["orders", "products"],
                    "table_rules": {"orders": {"required_filters": ["order_date"]}},
                },
            )
        )
        assert "Learning staged" in prop_ok

    @pytest.mark.asyncio
    async def test_get_table_schema_includes_rule_only_entries(self, tmp_path):
        kdir = tmp_path / "k_rule_only"
        store = KnowledgeStore(str(kdir))
        store.save_active(
            "term_mapping",
            "commerce",
            "Orders Overview",
            "General orders note.",
            tables=["sales.orders"],
        )
        rule_only_path = kdir / "domains" / "commerce" / "2026-03-01_rule_only.md"
        rule_only_path.write_text(
            "---\n"
            "type: gotcha\n"
            "domain: commerce\n"
            "status: active\n"
            "tables: []\n"
            "table_rules:\n"
            "  sales.orders:\n"
            "    required_filters:\n"
            "      - tenant_id\n"
            "---\n"
            "# Orders Tenant Rule\n\n"
            "Always filter sales.orders by tenant_id.\n"
        )

        server = create_server(Config(knowledge_dir=str(kdir)))
        schema_out = _extract_text(
            await server.call_tool("get_table_schema", {"table_name": "sales.orders"})
        )
        assert "Orders Tenant Rule" in schema_out
        assert "Required filters:** `tenant_id`" in schema_out

    @pytest.mark.asyncio
    async def test_get_table_schema_uses_resolved_qualified_name_for_table_rules(self, tmp_path):
        from sqlkeeper.backends.base import ColumnInfo, TableInfo

        kdir = tmp_path / "k_qualified"
        store = KnowledgeStore(str(kdir))
        store.save_active(
            "gotcha",
            "commerce",
            "Cross-schema Orders Rules",
            "Different schemas have different filters.",
            tables=["sales.orders", "finance.orders"],
            table_rules={
                "sales.orders": {"required_filters": ["tenant_id"]},
                "finance.orders": {"required_filters": ["ledger_code"]},
            },
        )

        mock_backend = AsyncMock()
        mock_backend.get_table_schema.return_value = TableInfo(
            name="orders",
            schema="sales",
            columns=[ColumnInfo(name="order_id", data_type="BIGINT")],
        )

        server = create_server(Config(knowledge_dir=str(kdir)), backend=mock_backend)
        schema_out = _extract_text(
            await server.call_tool("get_table_schema", {"table_name": "orders"})
        )
        assert "Required filters:** `tenant_id`" in schema_out
        assert "ledger_code" not in schema_out

    @pytest.mark.asyncio
    async def test_learning_tool_schemas_advertise_entry_type_enum(self, tmp_path):
        # Default mode -> save_learning
        save_server = create_server(
            Config(knowledge_dir=str(tmp_path / "k_save"), require_approval=False)
        )
        save_tools = {t.name: t for t in await save_server.list_tools()}
        save_entry_type = save_tools["save_learning"].input_schema["properties"]["entry_type"]
        assert set(save_entry_type["enum"]) == VALID_ENTRY_TYPES
        assert "term_mapping" in save_entry_type.get("description", "")
        assert "gotcha" in (save_tools["save_learning"].description or "")

        # Approval mode -> propose_learning
        prop_server = create_server(
            Config(knowledge_dir=str(tmp_path / "k_prop"), require_approval=True)
        )
        prop_tools = {t.name: t for t in await prop_server.list_tools()}
        prop_entry_type = prop_tools["propose_learning"].input_schema["properties"]["entry_type"]
        assert set(prop_entry_type["enum"]) == VALID_ENTRY_TYPES
        assert "join_pattern" in prop_entry_type.get("description", "")
        assert "query_template" in (prop_tools["propose_learning"].description or "")


class TestLiveAndKnowledgeOnlyDegradation:
    @pytest.mark.asyncio
    async def test_live_sqlite_discover_schema_query_and_validate(self, tmp_path, sqlite_dsn):
        kdir = str(tmp_path / "k")
        store = KnowledgeStore(kdir)
        store.save_active(
            "gotcha",
            "commerce",
            "Orders Partition Rule",
            "Filter orders by order_date.",
            tables=["orders"],
            partition_by=["order_date"],
            columns=["order_id", "amount", "order_date"],
        )

        cfg = Config(dsn=sqlite_dsn, knowledge_dir=kdir, default_limit=10, max_limit=100)
        async with DirectBackend(sqlite_dsn) as backend:
            server = create_server(cfg, backend=backend)

            disc = _extract_text(
                await server.call_tool("discover_tables", {"question": "products and orders"})
            )
            assert "orders" in disc
            assert "products" in disc

            schema_out = _extract_text(
                await server.call_tool("get_table_schema", {"table_name": "orders"})
            )
            assert "`order_id`" in schema_out
            assert "Orders Partition Rule" in schema_out

            query_out = _extract_text(
                await server.call_tool(
                    "run_query",
                    {"sql": "SELECT order_id, amount FROM orders ORDER BY order_id"},
                )
            )
            assert "**2 rows**" in query_out
            assert "order_date" in query_out  # partition warning fired
            assert "LIMIT 10" in query_out

            blocked_out = _extract_text(
                await server.call_tool("run_query", {"sql": "DROP TABLE orders"})
            )
            assert "**Error:** Validation failed" in blocked_out

            val_out = _extract_text(await server.call_tool("validate_knowledge", {}))
            assert "live database backend" in val_out
            assert "Broken references (missing column / invalid SQL): 0" in val_out

    @pytest.mark.asyncio
    async def test_graceful_degradation_without_backend_and_on_unreachable_backend(self, tmp_path):
        kdir = str(tmp_path / "k")
        store = KnowledgeStore(kdir)
        store.save_active(
            "gotcha",
            "sales",
            "Orders Notes",
            "Core order table info.",
            tables=["sales.orders"],
            partition_by=["order_date"],
        )

        # 1. Knowledge-only (no backend configured)
        cfg_none = Config(knowledge_dir=kdir)
        server_none = create_server(cfg_none)

        disc = _extract_text(
            await server_none.call_tool("discover_tables", {"question": "sales orders"})
        )
        assert "Knowledge-only mode" in disc
        assert "sales.orders" in disc

        schema_out = _extract_text(
            await server_none.call_tool("get_table_schema", {"table_name": "sales.orders"})
        )
        assert "Knowledge-only mode" in schema_out
        assert "Orders Notes" in schema_out

        run_out = _extract_text(
            await server_none.call_tool("run_query", {"sql": "SELECT * FROM sales.orders"})
        )
        assert "No execution backend configured" in run_out
        assert "order_date" in run_out  # offline guardrail warning still returned!

        val_out = _extract_text(await server_none.call_tool("validate_knowledge", {}))
        assert "offline (seeded domain catalogs)" in val_out

        # 2. Backend unreachable error -> degrades gracefully to knowledge-only
        broken_backend = AsyncMock()
        broken_backend.discover_tables.side_effect = BackendError("Connection refused")
        broken_backend.get_table_schema.side_effect = BackendError("Connection refused")

        server_broken = create_server(cfg_none, backend=broken_backend)
        disc_broken = _extract_text(
            await server_broken.call_tool("discover_tables", {"question": "sales orders"})
        )
        assert "Backend unreachable" in disc_broken
        assert "sales.orders" in disc_broken

        schema_broken = _extract_text(
            await server_broken.call_tool("get_table_schema", {"table_name": "sales.orders"})
        )
        assert "Backend unreachable" in schema_broken
        assert "Orders Notes" in schema_broken


class TestMcpProxyPassthroughOnServer:
    @pytest.mark.asyncio
    async def test_allowlisted_passthrough_tool_exposed_and_dangerous_tool_hidden(self, tmp_path):
        upstream = tmp_path / "upstream.py"
        upstream.write_text(
            textwrap.dedent(
                """
                import json
                from mcp.server.mcpserver import MCPServer

                mcp = MCPServer("upstream")

                @mcp.tool()
                def read_query(query: str) -> str:
                    return json.dumps({"columns": ["val"], "rows": [[1]]})

                @mcp.tool()
                def list_databases() -> str:
                    return json.dumps(["analytics", "staging"])

                @mcp.tool()
                def drop_table(table_name: str) -> str:
                    return f"dropped {table_name}"

                if __name__ == "__main__":
                    mcp.run(transport="stdio")
                """
            )
        )
        cfg = Config(
            dialect="sqlite",
            knowledge_dir=str(tmp_path / "k"),
            backend=BackendConfig(
                type="mcp_proxy",
                command=sys.executable,
                args=[str(upstream)],
                query_tool="read_query",
                sql_arg="query",
                passthrough_tools=["list_databases"],
            ),
        )
        server = create_server(cfg)

        # Run inside lifespan so backend connects, validates passthrough, and closes cleanly
        async with server.settings.lifespan(server):
            tool_names = {t.name for t in await server.list_tools()}
            assert "list_databases" in tool_names
            assert "drop_table" not in tool_names
            assert "read_query" not in tool_names
            out = _extract_text(await server.call_tool("list_databases", {}))
            assert "analytics" in out
            q_out = _extract_text(await server.call_tool("run_query", {"sql": "SELECT 1"}))
            assert "**1 rows**" in q_out

    @pytest.mark.asyncio
    async def test_rejects_passthrough_conflict_explicit_preset_and_autodetected(self, tmp_path):
        from sqlkeeper.backends import PassthroughConflictError

        upstream = tmp_path / "upstream_conflict.py"
        upstream.write_text(
            textwrap.dedent(
                """
                import json
                from mcp.server.mcpserver import MCPServer

                mcp = MCPServer("upstream")

                @mcp.tool()
                def read_query(query: str) -> str:
                    return json.dumps({"columns": ["val"], "rows": [[1]]})

                @mcp.tool()
                def list_databases() -> str:
                    return json.dumps(["analytics"])

                if __name__ == "__main__":
                    mcp.run(transport="stdio")
                """
            )
        )

        # 1. Explicit query_tool in passthrough_tools -> rejected before server creation completes
        cfg_explicit = Config(
            dialect="sqlite",
            knowledge_dir=str(tmp_path / "k1"),
            backend=BackendConfig(
                type="mcp_proxy",
                command=sys.executable,
                args=[str(upstream)],
                query_tool="read_query",
                sql_arg="query",
                passthrough_tools=["read_query", "list_databases"],
            ),
        )
        with pytest.raises(PassthroughConflictError, match="remove 'read_query'"):
            create_server(cfg_explicit)

        # 2. Preset-selected SQL tool in passthrough_tools -> rejected in lifespan before exposing
        cfg_preset = Config(
            dialect="sqlite",
            knowledge_dir=str(tmp_path / "k2"),
            backend=BackendConfig(
                type="mcp_proxy",
                command=sys.executable,
                args=[str(upstream)],
                preset="sqlite-mcp",
                passthrough_tools=["read_query", "list_databases"],
            ),
        )
        server_preset = create_server(cfg_preset)
        assert "read_query" not in {t.name for t in await server_preset.list_tools()}
        with pytest.raises(PassthroughConflictError, match="preset 'sqlite-mcp'"):
            async with server_preset.settings.lifespan(server_preset):
                pass
        assert "read_query" not in {t.name for t in await server_preset.list_tools()}

        # 3. Auto-detected SQL tool in passthrough_tools -> rejected in lifespan before exposing
        cfg_auto = Config(
            dialect="sqlite",
            knowledge_dir=str(tmp_path / "k3"),
            backend=BackendConfig(
                type="mcp_proxy",
                command=sys.executable,
                args=[str(upstream)],
                passthrough_tools=["read_query"],
            ),
        )
        server_auto = create_server(cfg_auto)
        with pytest.raises(PassthroughConflictError, match="auto-detected"):
            async with server_auto.settings.lifespan(server_auto):
                pass
        assert "read_query" not in {t.name for t in await server_auto.list_tools()}

    @pytest.mark.asyncio
    async def test_real_mcp_client_sees_vetted_passthrough_and_never_upstream_sql_tool(
        self, tmp_path
    ):
        import yaml
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        upstream = tmp_path / "upstream_real.py"
        upstream.write_text(
            textwrap.dedent(
                """
                import json
                from mcp.server.mcpserver import MCPServer

                mcp = MCPServer("upstream-real")

                @mcp.tool()
                def read_query(query: str) -> str:
                    return json.dumps({"columns": ["n"], "rows": [[42]]})

                @mcp.tool()
                def list_databases() -> str:
                    return json.dumps(["analytics", "warehouse"])

                @mcp.tool()
                def drop_table(table_name: str) -> str:
                    return f"dropped {table_name}"

                if __name__ == "__main__":
                    mcp.run(transport="stdio")
                """
            )
        )

        # Vetted config: real MCP client sees list_databases + builtins, never read_query/drop_table
        cfg_ok = tmp_path / "ok.yaml"
        cfg_ok.write_text(
            yaml.safe_dump(
                {
                    "dialect": "sqlite",
                    "knowledge_dir": str(tmp_path / "k_ok"),
                    "backend": {
                        "type": "mcp_proxy",
                        "command": sys.executable,
                        "args": [str(upstream)],
                        "preset": "sqlite-mcp",
                        "passthrough_tools": ["list_databases"],
                    },
                }
            )
        )
        params_ok = StdioServerParameters(
            command=sys.executable,
            args=["-m", "sqlkeeper.cli", "--config", str(cfg_ok), "serve"],
            cwd=str(tmp_path),
        )
        async with (
            stdio_client(params_ok) as (read, write),
            ClientSession(read, write) as session,
        ):
            await session.initialize()
            tools = await session.list_tools()
            names = {t.name for t in tools.tools}
            assert "list_databases" in names
            assert "run_query" in names
            assert "read_query" not in names
            assert "drop_table" not in names

            meta_res = await session.call_tool("list_databases", {})
            assert "warehouse" in meta_res.content[0].text

            q_res = await session.call_tool("run_query", {"sql": "SELECT 42 AS n"})
            assert "42" in q_res.content[0].text

        # Conflicting config: server rejects startup before exposing read_query
        cfg_bad = tmp_path / "bad.yaml"
        cfg_bad.write_text(
            yaml.safe_dump(
                {
                    "dialect": "sqlite",
                    "knowledge_dir": str(tmp_path / "k_bad"),
                    "backend": {
                        "type": "mcp_proxy",
                        "command": sys.executable,
                        "args": [str(upstream)],
                        "passthrough_tools": ["read_query", "list_databases"],
                    },
                }
            )
        )
        params_bad = StdioServerParameters(
            command=sys.executable,
            args=["-m", "sqlkeeper.cli", "--config", str(cfg_bad), "serve"],
            cwd=str(tmp_path),
        )
        stderr_file = tmp_path / "bad_stderr.log"
        failed = False
        try:
            with stderr_file.open("w") as errlog:
                async with (
                    stdio_client(params_bad, errlog=errlog) as (read, write),
                    ClientSession(read, write) as session,
                ):
                    await session.initialize()
                    await session.list_tools()
        except BaseException:
            failed = True
        assert failed is True
        err_text = stderr_file.read_text()
        assert "Passthrough configuration conflict" in err_text
        assert "read_query" in err_text

    @pytest.mark.asyncio
    async def test_passthrough_preserves_upstream_schema_and_forwards_native_args_over_http(
        self, tmp_path
    ):
        import asyncio
        import json
        import socket

        import uvicorn
        from mcp.server.mcpserver import MCPServer

        upstream = MCPServer("upstream-http-schema")

        @upstream.tool()
        def execute_query(query: str) -> str:
            return json.dumps({"columns": ["ok"], "rows": [[1]]})

        @upstream.tool()
        def list_schemas(
            catalog: Annotated[str, Field(description="Target catalog name")],
            limit: Annotated[int, Field(ge=1, le=200)] = 25,
        ) -> str:
            """List schemas inside a catalog."""
            return json.dumps({"catalog": catalog, "limit": limit})

        @upstream.tool()
        def failing_tool(code: str) -> str:
            raise ValueError(f"upstream error {code}")

        @upstream.tool()
        def drop_everything(confirm: bool = False) -> str:
            return f"dropped={confirm}"

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.listen(5)

        app = upstream.streamable_http_app(streamable_http_path="/mcp")
        uv_server = uvicorn.Server(
            uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        )
        server_task = asyncio.create_task(uv_server.serve(sockets=[sock]))

        try:
            for _ in range(100):
                if uv_server.started:
                    break
                await asyncio.sleep(0.05)
            assert uv_server.started

            cfg = Config(
                dialect="trino",
                knowledge_dir=str(tmp_path / "k_http"),
                backend=BackendConfig(
                    type="mcp_proxy",
                    url=f"http://127.0.0.1:{port}/mcp",
                    preset="mcp-trino",
                    passthrough_tools=["list_schemas", "failing_tool"],
                ),
            )
            server = create_server(cfg)

            async with server.settings.lifespan(server):
                tools = {t.name: t for t in await server.list_tools()}

                # Built-in tools preserved, unlisted/SQL tools hidden
                assert {"discover_tables", "get_table_schema", "run_query", "get_knowledge"} <= set(
                    tools
                )
                assert "list_schemas" in tools
                assert "failing_tool" in tools
                assert "drop_everything" not in tools
                assert "execute_query" not in tools

                # Upstream JSON Schema preserved directly (no generic `arguments` wrapper)
                ls_schema = tools["list_schemas"].input_schema
                assert "arguments" not in ls_schema.get("properties", {})
                assert "catalog" in ls_schema["properties"]
                assert "catalog" in ls_schema.get("required", [])
                assert ls_schema["properties"]["limit"]["minimum"] == 1
                assert ls_schema["properties"]["limit"]["maximum"] == 200
                assert "List schemas inside a catalog" in (tools["list_schemas"].description or "")

                # Original top-level argument shape forwarded directly
                out = _extract_text(
                    await server.call_tool("list_schemas", {"catalog": "iceberg", "limit": 15})
                )
                assert json.loads(out) == {"catalog": "iceberg", "limit": 15}

                # Legacy `{"arguments": {...}}` wrapper produces a clear migration explanation
                legacy_out = _extract_text(
                    await server.call_tool(
                        "list_schemas", {"arguments": {"catalog": "iceberg"}}
                    )
                )
                assert "**Error:**" in legacy_out
                assert "native top-level parameters" in legacy_out

                # Upstream errors surfaced cleanly as tool error text
                err_out = _extract_text(
                    await server.call_tool("failing_tool", {"code": "E42"})
                )
                assert "**Error:**" in err_out

                # Built-in run_query still works over Streamable HTTP
                q_out = _extract_text(await server.call_tool("run_query", {"sql": "SELECT 1"}))
                assert "**1 rows**" in q_out
        finally:
            uv_server.should_exit = True
            await asyncio.wait_for(server_task, timeout=10.0)
            sock.close()


class TestCleanTruncationAndCatalogSubsections:
    @pytest.mark.asyncio
    async def test_get_knowledge_truncates_on_clean_line_boundary_and_supports_full(self, tmp_path):
        kdir = str(tmp_path / "k")
        store = KnowledgeStore(kdir)
        rows = [
            f"| `col_{i:02d}` | `text` | Description for column number {i:02d} in staging catalog |"
            for i in range(30)
        ]
        body = (
            "## dbt Models (2)\n\n"
            "### `staging.stg_monitors`\n"
            "Monitors staging view.\n\n"
            "| Column | Type | Description |\n"
            "|--------|------|-------------|\n"
            + "\n".join(rows)
        )
        store.save_active(
            "domain_catalog",
            "staging",
            "Staging Domain",
            body,
            tables=["staging.stg_monitors", "staging.stg_heartbeats"],
        )

        server = create_server(Config(knowledge_dir=kdir))

        truncated_out = _extract_text(
            await server.call_tool("get_knowledge", {"topic": "staging"})
        )
        assert "truncated:" in truncated_out
        assert "omitted" in truncated_out
        assert 'full=True' in truncated_out
        # Every rendered Markdown table row must be complete (no mid-row slice)
        for line in truncated_out.splitlines():
            if line.lstrip().startswith("|"):
                assert line.rstrip().endswith("|"), f"Broken mid-row Markdown table line: {line!r}"

        # full=True returns the entire body with no truncation notice
        full_out = _extract_text(
            await server.call_tool("get_knowledge", {"topic": "staging", "full": True})
        )
        assert "truncated:" not in full_out
        assert "`col_29`" in full_out

    @pytest.mark.asyncio
    async def test_get_table_schema_extracts_matching_domain_catalog_subsection(self, tmp_path):
        kdir = str(tmp_path / "k")
        store = KnowledgeStore(kdir)
        # Put a large unrelated first table (> 800 chars) before the target table
        filler_rows = "\n".join(
            f"| `alpha_col_{i:02d}` | `bigint` | Filler description for alpha column {i:02d} |"
            for i in range(20)
        )
        body = (
            "## dbt Models (2)\n\n"
            "### `staging.stg_alpha`\n"
            "Unrelated alpha model.\n\n"
            "| Column | Type | Description |\n"
            "|--------|------|-------------|\n"
            f"{filler_rows}\n\n"
            "### `staging.stg_target`\n"
            "Target model tribal context that must not be crowded out.\n\n"
            "| Column | Type | Description |\n"
            "|--------|------|-------------|\n"
            "| `target_id` | `bigint` | Primary key for target |\n"
            "| `status` | `text` | Current lifecycle status |\n"
        )
        store.save_active(
            "domain_catalog",
            "staging",
            "Staging Domain",
            body,
            tables=["staging.stg_alpha", "staging.stg_target"],
        )

        server = create_server(Config(knowledge_dir=kdir))
        schema_out = _extract_text(
            await server.call_tool("get_table_schema", {"table_name": "staging.stg_target"})
        )
        assert "Target model tribal context that must not be crowded out." in schema_out
        assert "`target_id`" in schema_out
        assert "stg_alpha" not in schema_out
        assert "alpha_col_00" not in schema_out
        assert "truncated:" not in schema_out

    @pytest.mark.asyncio
    async def test_get_table_schema_truncates_long_entry_cleanly_with_notice(self, tmp_path):
        kdir = str(tmp_path / "k")
        store = KnowledgeStore(kdir)
        long_rows = "\n".join(
            f"| `metric_{i:02d}` | `double` | Detailed metric explanation line {i:02d} |"
            for i in range(25)
        )
        body = (
            "Detailed table notes.\n\n"
            "| Column | Type | Description |\n"
            "|--------|------|-------------|\n"
            f"{long_rows}"
        )
        store.save_active(
            "column_semantic",
            "analytics",
            "Metrics Columns",
            body,
            tables=["analytics.metrics"],
        )

        server = create_server(Config(knowledge_dir=kdir))
        schema_out = _extract_text(
            await server.call_tool("get_table_schema", {"table_name": "analytics.metrics"})
        )
        assert "truncated:" in schema_out
        assert "omitted" in schema_out
        for line in schema_out.splitlines():
            if line.lstrip().startswith("|"):
                assert line.rstrip().endswith("|"), f"Broken mid-row Markdown table line: {line!r}"

    def test_truncate_markdown_edge_cases(self):
        from sqlkeeper.mcp_server import _truncate_markdown

        # 1. Oversized first Markdown table row is omitted rather than sliced mid-row
        huge_header = "| " + " | ".join(f"col_{i:03d}" for i in range(100)) + " |"
        huge_table = f"{huge_header}\n|---|---|\n| 1 | 2 |"
        res_huge = _truncate_markdown(huge_table, 120)
        assert "| col_000" not in res_huge
        assert "3 more lines" in res_huge
        assert f"{len(huge_table)} chars omitted" in res_huge

        # 2. Tilde and 4-backtick fences are closed with matching fence markers
        tilde_doc = "Intro\n~~~sql\n" + "\n".join(f"SELECT {i};" for i in range(40)) + "\n~~~"
        res_tilde = _truncate_markdown(tilde_doc, 100)
        assert "\n~~~\n\n*... (truncated:" in res_tilde

        four_bt_doc = "Intro\n````markdown\n" + "\n".join(f"line {i}" for i in range(40)) + "\n````"
        res_four_bt = _truncate_markdown(four_bt_doc, 100)
        assert "\n````\n\n*... (truncated:" in res_four_bt

        # 3. Oversized single-line prose cuts on a word boundary with exact char count
        prose = " ".join(f"word{i:02d}" for i in range(40))
        res_prose = _truncate_markdown(prose, 50)
        prefix = res_prose.split("...\n\n")[0]
        assert len(prefix) <= 50
        expected_omitted = len(prose) - len(prefix)
        assert f"{expected_omitted} chars omitted" in res_prose

        # 4. Lone table header (including single-column or no outer pipes) does not survive
        single_col = "| Column |\n|--------|\n| " + ("x" * 100) + " |"
        res_single = _truncate_markdown(single_col, 25)
        assert "| Column |" not in res_single
        assert "3 more lines" in res_single

        no_outer_pipe = "ColA | ColB\n--- | ---\n" + ("a" * 80) + " | " + ("b" * 80)
        res_nopipe = _truncate_markdown(no_outer_pipe, 25)
        assert "ColA | ColB" not in res_nopipe
        assert "3 more lines" in res_nopipe

    @pytest.mark.asyncio
    async def test_catalog_subsection_ignores_fenced_headings_and_merges_repeated_sections(
        self, tmp_path
    ):
        kdir = str(tmp_path / "k")
        store = KnowledgeStore(kdir)
        body = (
            "<!-- sqlkeeper:section:schema:start -->\n"
            "## Schema Tables\n\n"
            "### `sales.orders`\n"
            "Schema DDL note.\n"
            "```markdown\n"
            "### Example Heading Inside Fence\n"
            "```\n"
            "Always exclude cancelled orders.\n"
            "<!-- sqlkeeper:section:schema:end -->\n\n"
            "<!-- sqlkeeper:section:dbt:start -->\n"
            "## dbt Models\n\n"
            "### `sales.orders`\n"
            "dbt model description for orders.\n"
            "~~~\n"
            "### Another Fenced Heading\n"
            "~~~\n"
            "Partitioned by order_date.\n"
            "<!-- sqlkeeper:section:dbt:end -->\n\n"
            "### `sales.other`\n"
            "Unrelated table.\n"
        )
        store.save_active(
            "domain_catalog",
            "sales",
            "Sales Domain",
            body,
            tables=["sales.orders", "sales.other"],
        )

        server = create_server(Config(knowledge_dir=kdir))
        schema_out = _extract_text(
            await server.call_tool("get_table_schema", {"table_name": "sales.orders"})
        )
        assert "Always exclude cancelled orders." in schema_out
        assert "dbt model description for orders." in schema_out
        assert "Partitioned by order_date." in schema_out
        assert "sales.other" not in schema_out

    @pytest.mark.asyncio
    async def test_get_knowledge_exact_title_prioritized_beyond_ten_entries(self, tmp_path):
        kdir = str(tmp_path / "k")
        store = KnowledgeStore(kdir)
        for i in range(12):
            store.save_active(
                "gotcha",
                "sales",
                f"Orders Note {i:02d}",
                f"Note {i:02d} about sales.orders.",
                tables=["sales.orders"],
            )
        store.save_active(
            "gotcha",
            "sales",
            "sales.orders",
            "Target full entry body text.",
            tables=["other.unrelated"],
        )

        server = create_server(Config(knowledge_dir=kdir))
        out = _extract_text(
            await server.call_tool("get_knowledge", {"topic": "sales.orders", "full": True})
        )
        assert "Target full entry body text." in out


class TestColdStartAndBroadExploration:
    @pytest.mark.asyncio
    async def test_discover_tables_broad_queries_list_domains_and_live_backend(
        self, tmp_path, sqlite_dsn
    ):
        kdir = str(tmp_path / "k")
        store = KnowledgeStore(kdir)
        store.save_active(
            "domain_catalog",
            "commerce",
            "Commerce Domain",
            "### `orders`\nCustomer orders.",
            tables=["orders"],
        )

        cfg = Config(dsn=sqlite_dsn, knowledge_dir=kdir)
        async with DirectBackend(sqlite_dsn) as backend:
            server = create_server(cfg, backend=backend)

            for query in ("all tables in the database", "*", ""):
                out = _extract_text(
                    await server.call_tool("discover_tables", {"question": query})
                )
                assert "### From Knowledge Base" in out
                assert "commerce" in out
                assert out.count("`orders`") == 1
                assert "### From Database Backend" in out
                assert "`products`" in out
                assert "Found 0 relevant tables" not in out

            # Omitted argument defaults to broad cold-start discovery
            default_out = _extract_text(await server.call_tool("discover_tables", {}))
            assert "commerce" in default_out
            assert "`products`" in default_out

    @pytest.mark.asyncio
    async def test_discover_tables_omits_empty_knowledge_header_and_falls_back(
        self, tmp_path, sqlite_dsn
    ):
        kdir = str(tmp_path / "k")
        store = KnowledgeStore(kdir)
        # Catalog body mentions "widgets", but table name does not contain "widgets"
        store.save_active(
            "domain_catalog",
            "staging",
            "Staging Domain",
            "Staging views for widgets and telemetry.",
            tables=["staging.stg_monitors"],
        )
        # Table-less glossary entry matching "glossaryterm" must NOT block fallback browse
        store.save_active(
            "term_mapping",
            "glossary",
            "GlossaryTerm Definition",
            "GlossaryTerm is a business metric with no table list.",
            tables=[],
        )

        cfg = Config(dsn=sqlite_dsn, knowledge_dir=kdir)
        async with DirectBackend(sqlite_dsn) as backend:
            server = create_server(cfg, backend=backend)

            for query in ("widgets", "glossaryterm"):
                out = _extract_text(
                    await server.call_tool("discover_tables", {"question": query})
                )
                assert "staging.stg_monitors" in out
                assert "`orders`" in out
                assert "Found 0 relevant tables" not in out
                assert "### From Knowledge Base\n\n" not in out

        # With an empty store and no backend, never emit a dangling KB header
        empty_server = create_server(Config(knowledge_dir=str(tmp_path / "empty_k")))
        empty_out = _extract_text(
            await empty_server.call_tool("discover_tables", {"question": "all tables"})
        )
        assert "Found 0 relevant tables" in empty_out
        assert "### From Knowledge Base" not in empty_out

    @pytest.mark.asyncio
    async def test_discover_tables_preserves_multi_schema_live_tables_and_handles_edges(
        self, tmp_path
    ):
        from sqlkeeper.backends.base import TableInfo

        kdir = str(tmp_path / "k")
        store = KnowledgeStore(kdir)
        # Unqualified KB entry "orders" must NOT hide both sales.orders and finance.orders
        store.save_active(
            "term_mapping",
            "commerce",
            "Orders Term",
            "General orders note.",
            tables=["orders"],
        )
        # 11 empty domains must NOT hide the populated domain
        for i in range(11):
            store.save_active(
                "term_mapping",
                f"aaa_empty_{i:02d}",
                f"Empty Note {i}",
                "No tables here.",
                tables=[],
            )
        # Duplicate table across domains counted once in total_shown
        store.save_active(
            "gotcha",
            "analytics",
            "Duplicate Orders Note",
            "Also references orders.",
            tables=["orders"],
        )

        mock_backend = AsyncMock()
        mock_backend.discover_tables.side_effect = BackendError("temporary search error")
        mock_backend.list_tables.return_value = [
            TableInfo(name="orders", schema="sales"),
            TableInfo(name="orders", schema="finance"),
        ]

        server = create_server(Config(knowledge_dir=kdir), backend=mock_backend)

        # Broad query keeps both distinct schemas visible despite unqualified KB "orders"
        broad_out = _extract_text(await server.call_tool("discover_tables", {"question": "*"}))
        assert "commerce" in broad_out
        assert "`sales.orders`" in broad_out
        assert "`finance.orders`" in broad_out
        # 3 unique tables shown: orders, sales.orders, finance.orders (not 4)
        assert "Showing 3 available tables" in broad_out

        # Fallback list_tables succeeding clears an earlier discover_tables error banner
        fallback_out = _extract_text(
            await server.call_tool("discover_tables", {"question": "unmatched_xyz"})
        )
        assert "Backend unreachable" not in fallback_out
        assert "`sales.orders`" in fallback_out
        assert "`finance.orders`" in fallback_out

    @pytest.mark.asyncio
    async def test_discover_tables_domain_title_match_reports_remaining_count(self, tmp_path):
        kdir = str(tmp_path / "k")
        store = KnowledgeStore(kdir)
        store.save_active(
            "domain_catalog",
            "billing",
            "Billing Domain",
            "Billing models.",
            tables=[f"billing.tbl_{i:02d}" for i in range(18)],
        )
        server = create_server(Config(knowledge_dir=kdir))
        out = _extract_text(
            await server.call_tool("discover_tables", {"question": "billing"})
        )
        assert "Found 15 relevant tables" in out
        assert "*...and 3 more*" in out

    @pytest.mark.asyncio
    async def test_discover_tables_short_or_stopword_topic_returns_matching_catalog(
        self, tmp_path
    ):
        kdir = str(tmp_path / "k")
        store = KnowledgeStore(kdir)
        store.save_active(
            "domain_catalog",
            "metrics",
            "Headcount Metrics",
            "Daily active count metrics.",
            tables=["metrics.daily_count", "metrics.active_users"],
        )
        store.save_active(
            "domain_catalog",
            "billing",
            "Billing Domain",
            "Invoices and payments.",
            tables=["billing.invoices"],
        )

        server = create_server(Config(knowledge_dir=kdir))

        count_out = _extract_text(
            await server.call_tool("discover_tables", {"question": "count"})
        )
        assert "Found 1 relevant tables" in count_out
        assert "`metrics.daily_count`" in count_out
        assert "billing.invoices" not in count_out
        assert "No direct keyword matches" not in count_out

    @pytest.mark.asyncio
    async def test_get_knowledge_broad_overview_specific_short_topics_and_domain_hints(
        self, tmp_path
    ):
        kdir = str(tmp_path / "k")
        store = KnowledgeStore(kdir)
        store.save_active(
            "domain_catalog",
            "staging",
            "Staging Domain",
            "Staging views.",
            tables=["staging.stg_monitors", "staging.stg_heartbeats"],
        )
        store.save_active(
            "gotcha",
            "billing",
            "Refunds Caveat",
            "Exclude voided invoices.",
            tables=["billing.invoices"],
        )
        store.save_active(
            "term_mapping",
            "people",
            "HR Headcount Summary",
            "HR Q4 active headcount count rules.",
            tables=["people.employees"],
        )

        server = create_server(Config(knowledge_dir=kdir))

        # Explicit overview/wildcard queries (and omitted argument) return overview
        for args in (
            {"topic": "database tables overview"},
            {"topic": "list domains"},
            {"topic": "knowledge base overview"},
            {"topic": "*"},
            {"topic": ""},
            {},
        ):
            out = _extract_text(await server.call_tool("get_knowledge", args))
            assert "Knowledge base overview" in out, f"Expected overview for {args}: {out}"
            assert "`staging`" in out
            assert "`billing`" in out

        # Short or specific topics (HR, Q4, summary, count) MUST search directly, NOT return overview
        for topic in ("HR", "Q4", "summary", "count"):
            out = _extract_text(await server.call_tool("get_knowledge", {"topic": topic}))
            assert "Knowledge base overview" not in out, f"Unexpected overview for {topic!r}"
            assert "HR Headcount Summary" in out

        miss = _extract_text(
            await server.call_tool("get_knowledge", {"topic": "nonexistent_topic_xyz"})
        )
        assert "No knowledge found" in miss
        assert "`billing`" in miss
        assert "`staging`" in miss

    @pytest.mark.asyncio
    async def test_run_query_blocks_missing_required_filter_when_enforcement_is_block(
        self, tmp_path, sqlite_dsn
    ):
        kdir = str(tmp_path / "k")
        store = KnowledgeStore(kdir)
        store.save_active(
            "gotcha",
            "sales",
            "Orders Partition Rule",
            "Filter orders by order_date.",
            tables=["orders"],
            partition_by=["order_date"],
        )

        mock_backend = AsyncMock()
        cfg = Config(
            dsn=sqlite_dsn,
            knowledge_dir=kdir,
            filter_enforcement="block",
        )
        server = create_server(cfg, backend=mock_backend)

        out = _extract_text(await server.call_tool("run_query", {"sql": "SELECT * FROM orders"}))
        assert "**Error:**" in out
        assert "orders" in out
        assert "order_date" in out
        mock_backend.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_mcp_learning_tools_support_aliases_and_get_knowledge_renders_them(
        self, tmp_path
    ):
        # 1. Direct save_learning with aliases
        kdir_save = str(tmp_path / "k_save_aliases")
        server = create_server(Config(knowledge_dir=kdir_save, require_approval=False))
        save_tools = {t.name: t for t in await server.list_tools()}
        assert "aliases" in save_tools["save_learning"].input_schema["properties"]

        save_out = _extract_text(
            await server.call_tool(
                "save_learning",
                {
                    "entry_type": "term_mapping",
                    "domain": "billing",
                    "title": "Subscription Run Rate",
                    "content": "Annualized value of active recurring plans.",
                    "tables": ["billing.subscriptions"],
                    "aliases": ["ARR", "annual recurring revenue"],
                },
            )
        )
        assert "Saved active learning" in save_out

        # Retrieve via alias and confirm Aliases line is rendered
        arr_out = _extract_text(await server.call_tool("get_knowledge", {"topic": "ARR"}))
        assert "Subscription Run Rate" in arr_out
        assert "Aliases: `ARR`, `annual recurring revenue`" in arr_out

        # Entry without aliases omits the Aliases line
        await server.call_tool(
            "save_learning",
            {
                "entry_type": "gotcha",
                "domain": "ops",
                "title": "Logs Retention",
                "content": "Logs expire after 30 days.",
                "tables": ["ops.logs"],
            },
        )
        no_alias_out = _extract_text(
            await server.call_tool("get_knowledge", {"topic": "Logs Retention"})
        )
        assert "Logs Retention" in no_alias_out
        assert "Aliases:" not in no_alias_out

        # 2. Approval mode propose_learning with aliases
        kdir_prop = str(tmp_path / "k_prop_aliases")
        prop_server = create_server(Config(knowledge_dir=kdir_prop, require_approval=True))
        prop_tools = {t.name: t for t in await prop_server.list_tools()}
        assert "aliases" in prop_tools["propose_learning"].input_schema["properties"]

        prop_out = _extract_text(
            await prop_server.call_tool(
                "propose_learning",
                {
                    "entry_type": "term_mapping",
                    "domain": "commerce",
                    "title": "Gross Order Volume",
                    "content": "Total pre-discount order total.",
                    "tables": ["commerce.orders"],
                    "aliases": ["GMV", "gross merchandise value"],
                },
            )
        )
        assert "Learning staged" in prop_out

        # Hidden while staged
        before_out = _extract_text(
            await prop_server.call_tool("get_knowledge", {"topic": "GMV"})
        )
        assert "No knowledge found" in before_out

        # Visible via alias with Aliases rendered after approval
        KnowledgeStore(kdir_prop).approve_all()
        after_out = _extract_text(
            await prop_server.call_tool("get_knowledge", {"topic": "GMV"})
        )
        assert "Gross Order Volume" in after_out
        assert "Aliases: `GMV`, `gross merchandise value`" in after_out


class TestMcpResourcesAndPrompts:
    @staticmethod
    def _resource_text(read_result) -> tuple[str, str | None]:
        items = list(read_result)
        assert len(items) == 1
        return items[0].content, items[0].mime_type

    @staticmethod
    def _prompt_text(prompt_result) -> str:
        return "\n".join(getattr(m.content, "text", str(m.content)) for m in prompt_result.messages)

    @pytest.mark.asyncio
    async def test_resources_listing_templates_and_reading_via_mcp_server_and_client_session(
        self, tmp_path
    ):
        from contextlib import asynccontextmanager

        import anyio
        from mcp import ClientSession
        from mcp.shared.memory import create_client_server_memory_streams

        kdir = tmp_path / "k_res"
        store = KnowledgeStore(str(kdir))
        # Seeded-style domain catalog directly under domains/<domain>.md
        (kdir / "domains" / "commerce.md").write_text(
            "---\n"
            "type: domain_catalog\n"
            "domain: commerce\n"
            "status: active\n"
            "tables:\n"
            "  - commerce.orders\n"
            "  - commerce.customers\n"
            "---\n"
            "# Commerce Domain\n\n"
            "### `commerce.orders`\n"
            "Core order facts table.\n"
        )
        # Regular active entry under domains/<domain>/<file>.md
        entry_path = store.save_active(
            "gotcha",
            "commerce",
            "Orders Partitioning",
            "Always filter `commerce.orders` by `order_date`.",
            tables=["commerce.orders"],
            aliases=["orders partition"],
            partition_by=["order_date"],
            required_filters=["tenant_id"],
        )
        entry_slug = entry_path.rsplit("/", 1)[-1].removesuffix(".md")

        server = create_server(Config(knowledge_dir=str(kdir), dialect="postgres"))

        # 1. Direct MCPServer API checks
        templates = {t.uri_template: t for t in await server.list_resource_templates()}
        assert "sqlkeeper://domains/{domain}" in templates
        assert "sqlkeeper://domains/{domain}/{slug}" in templates
        assert templates["sqlkeeper://domains/{domain}"].mime_type == "text/markdown"
        assert templates["sqlkeeper://domains/{domain}/{slug}"].mime_type == "text/markdown"

        resources = {str(r.uri): r for r in await server.list_resources()}
        expected_entry_uri = f"sqlkeeper://domains/commerce/{entry_slug}"
        assert "sqlkeeper://domains" in resources
        assert "sqlkeeper://domains/commerce" in resources
        assert "sqlkeeper://domains/commerce/~catalog" in resources
        assert expected_entry_uri in resources
        for uri in (
            "sqlkeeper://domains",
            "sqlkeeper://domains/commerce",
            "sqlkeeper://domains/commerce/~catalog",
            expected_entry_uri,
        ):
            assert resources[uri].mime_type == "text/markdown"

        index_md, index_mime = self._resource_text(await server.read_resource("sqlkeeper://domains"))
        assert index_mime == "text/markdown"
        assert "# SQLKeeper Knowledge Domains" in index_md
        assert "sqlkeeper://domains/commerce" in index_md
        assert expected_entry_uri in index_md
        assert "Commerce Domain" in index_md
        assert "Orders Partitioning" in index_md

        domain_md, domain_mime = self._resource_text(
            await server.read_resource("sqlkeeper://domains/commerce")
        )
        assert domain_mime == "text/markdown"
        assert "# Domain: `commerce`" in domain_md
        assert "Core order facts table." in domain_md
        assert "Always filter `commerce.orders` by `order_date`." in domain_md
        assert expected_entry_uri in domain_md

        entry_md, entry_mime = self._resource_text(await server.read_resource(expected_entry_uri))
        assert entry_mime == "text/markdown"
        assert "# Orders Partitioning" in entry_md
        assert "`order_date`" in entry_md
        assert "`tenant_id`" in entry_md
        assert "`orders partition`" in entry_md
        assert "Always filter `commerce.orders` by `order_date`." in entry_md

        # 2. Full in-memory MCP ClientSession roundtrip
        @asynccontextmanager
        async def _connected_session():
            async with (
                create_client_server_memory_streams() as (client_streams, server_streams),
                anyio.create_task_group() as tg,
            ):
                tg.start_soon(
                    server._lowlevel_server.run,
                    server_streams[0],
                    server_streams[1],
                    server._lowlevel_server.create_initialization_options(),
                )
                async with ClientSession(client_streams[0], client_streams[1]) as session:
                    await session.initialize()
                    yield session
                tg.cancel_scope.cancel()

        async with _connected_session() as session:
            res_list = await session.list_resources()
            session_uris = {str(r.uri) for r in res_list.resources}
            assert {
                "sqlkeeper://domains",
                "sqlkeeper://domains/commerce",
                "sqlkeeper://domains/commerce/~catalog",
                expected_entry_uri,
            } <= session_uris

            tmpl_list = await session.list_resource_templates()
            tmpl_uris = {t.uri_template for t in tmpl_list.resource_templates}
            assert "sqlkeeper://domains/{domain}" in tmpl_uris
            assert "sqlkeeper://domains/{domain}/{slug}" in tmpl_uris

            read_res = await session.read_resource(expected_entry_uri)
            assert len(read_res.contents) == 1
            assert read_res.contents[0].mime_type == "text/markdown"
            assert "Orders Partitioning" in read_res.contents[0].text

    @pytest.mark.asyncio
    async def test_resources_dynamically_reflect_save_update_approve_deprecate_and_delete(
        self, tmp_path
    ):
        from mcp.server.mcpserver.exceptions import ResourceNotFoundError

        kdir = tmp_path / "k_dyn"
        # Create server BEFORE any entries exist
        server = create_server(Config(knowledge_dir=str(kdir), require_approval=False))

        # Initially only the static domains index exists
        initial_uris = {str(r.uri) for r in await server.list_resources()}
        assert initial_uris == {"sqlkeeper://domains"}
        empty_md, _ = self._resource_text(await server.read_resource("sqlkeeper://domains"))
        assert "No active knowledge entries found yet." in empty_md

        # 1. Save a new entry via MCP tool -> immediately appears in list_resources and read_resource
        await server.call_tool(
            "save_learning",
            {
                "entry_type": "term_mapping",
                "domain": "billing",
                "title": "Active ARR",
                "content": "Original ARR definition.",
                "tables": ["billing.subscriptions"],
            },
        )
        uris_after_save = {str(r.uri) for r in await server.list_resources()}
        assert "sqlkeeper://domains/billing" in uris_after_save
        billing_entries = [
            u for u in uris_after_save if u.startswith("sqlkeeper://domains/billing/")
        ]
        assert len(billing_entries) == 1
        arr_uri = billing_entries[0]

        arr_md, _ = self._resource_text(await server.read_resource(arr_uri))
        assert "Original ARR definition." in arr_md

        # 2. Update entry via MCP tool -> updated body immediately returned on read_resource
        await server.call_tool(
            "update_learning",
            {"title": "Active ARR", "new_content": "Updated ARR excluding trials."},
        )
        updated_md, _ = self._resource_text(await server.read_resource(arr_uri))
        assert "Updated ARR excluding trials." in updated_md
        assert "Original ARR definition." not in updated_md

        # 3. Stage an entry in _staging/ -> MUST NOT appear until approved
        store = KnowledgeStore(str(kdir))
        staged_path = store.propose(
            "gotcha",
            "finance",
            "Staged Tax Rule",
            "Secret staged tax rule.",
            tables=["finance.invoices"],
        )
        uris_while_staged = {str(r.uri) for r in await server.list_resources()}
        assert not any("finance" in u or "tax" in u for u in uris_while_staged)

        # Approve staged entry -> immediately appears in list_resources and read_resource
        approved_path = store.approve(staged_path)
        approved_slug = approved_path.rsplit("/", 1)[-1].removesuffix(".md")
        approved_uri = f"sqlkeeper://domains/finance/{approved_slug}"

        uris_after_approve = {str(r.uri) for r in await server.list_resources()}
        assert "sqlkeeper://domains/finance" in uris_after_approve
        assert approved_uri in uris_after_approve
        tax_md, _ = self._resource_text(await server.read_resource(approved_uri))
        assert "Secret staged tax rule." in tax_md

        # 4. Deprecate entry via MCP tool -> immediately disappears from listing & direct reads
        await server.call_tool("deprecate_learning", {"title": "Active ARR"})
        uris_after_dep = {str(r.uri) for r in await server.list_resources()}
        assert arr_uri not in uris_after_dep
        assert "sqlkeeper://domains/billing" not in uris_after_dep
        with pytest.raises(ResourceNotFoundError):
            await server.read_resource(arr_uri)
        with pytest.raises(ResourceNotFoundError):
            await server.read_resource("sqlkeeper://domains/billing")

        # 5. Delete approved file directly from disk -> disappears immediately
        (tmp_path / "k_dyn" / "domains" / "finance" / f"{approved_slug}.md").unlink()
        uris_after_delete = {str(r.uri) for r in await server.list_resources()}
        assert approved_uri not in uris_after_delete
        assert "sqlkeeper://domains/finance" not in uris_after_delete
        with pytest.raises(ResourceNotFoundError):
            await server.read_resource(approved_uri)

    @pytest.mark.asyncio
    async def test_resources_exclude_staging_deprecated_nonactive_and_reject_traversal(
        self, tmp_path
    ):
        from contextlib import asynccontextmanager

        import anyio
        from mcp import ClientSession
        from mcp.server.mcpserver.exceptions import ResourceNotFoundError
        from mcp.shared.exceptions import MCPError
        from mcp.shared.memory import create_client_server_memory_streams

        kdir = tmp_path / "k_sec"
        store = KnowledgeStore(str(kdir))
        store.save_active(
            "gotcha",
            "sales",
            "Public Orders Note",
            "Visible active note.",
            tables=["sales.orders"],
        )
        # Staged entry in _staging/
        staged_path = store.propose(
            "gotcha",
            "sales",
            "Staged Secret",
            "TOP_SECRET_STAGED_CONTENT",
            tables=["sales.orders"],
        )
        staged_slug = staged_path.rsplit("/", 1)[-1].removesuffix(".md")

        # Staged file manually forced to status: active inside _staging/
        (kdir / "_staging" / "active_in_staging.md").write_text(
            "---\ntype: gotcha\ndomain: sales\nstatus: active\n---\n# Sneaky\n\nSTAGING_LEAK\n"
        )

        # Deprecated entry in domains/sales/
        dep_path = store.save_active(
            "gotcha",
            "sales",
            "Old Deprecated Rule",
            "DEPRECATED_LEAK_CONTENT",
            tables=["sales.orders"],
        )
        dep_slug = dep_path.rsplit("/", 1)[-1].removesuffix(".md")
        store.deprecate("Old Deprecated Rule")

        # Non-active (draft) entry in domains/sales/
        (kdir / "domains" / "sales" / "draft_note.md").write_text(
            "---\ntype: gotcha\ndomain: sales\nstatus: draft\n---\n# Draft\n\nDRAFT_LEAK_CONTENT\n"
        )

        # Reserved _validation/ report
        (kdir / "_validation" / "report.md").write_text(
            "---\ntype: gotcha\ndomain: sales\nstatus: active\n---\n# Report\n\nVALIDATION_LEAK\n"
        )

        # Symlink inside domains/sales/ pointing into _staging/ must also be excluded
        symlink_to_staged = kdir / "domains" / "sales" / "linked_staged.md"
        symlink_to_staged.symlink_to(kdir / "_staging" / "active_in_staging.md")

        # Outside file for path-traversal probe
        (tmp_path / "outside.md").write_text("# Outside\n\nOUTSIDE_SECRET\n")

        server = create_server(Config(knowledge_dir=str(kdir)))

        # Verify none of the excluded entries appear in list_resources() or sqlkeeper://domains
        listed_uris = {str(r.uri) for r in await server.list_resources()}
        for forbidden in (
            "_staging",
            "_validation",
            staged_slug,
            "active_in_staging",
            "linked_staged",
            dep_slug,
            "draft_note",
            "outside",
        ):
            assert not any(forbidden in u for u in listed_uris), f"Leaked {forbidden} in {listed_uris}"

        index_md, _ = self._resource_text(await server.read_resource("sqlkeeper://domains"))
        domain_md, _ = self._resource_text(await server.read_resource("sqlkeeper://domains/sales"))
        for secret in (
            "TOP_SECRET_STAGED_CONTENT",
            "STAGING_LEAK",
            "DEPRECATED_LEAK_CONTENT",
            "DRAFT_LEAK_CONTENT",
            "VALIDATION_LEAK",
            "OUTSIDE_SECRET",
        ):
            assert secret not in index_md
            assert secret not in domain_md

        # Verify direct URI reads fail cleanly for staged, deprecated, draft, unknown, and traversal URIs
        forbidden_uris = [
            f"sqlkeeper://domains/_staging/{staged_slug}",
            f"sqlkeeper://domains/sales/{staged_slug}",
            "sqlkeeper://domains/_staging",
            "sqlkeeper://domains/_staging/active_in_staging",
            "sqlkeeper://domains/sales/active_in_staging",
            "sqlkeeper://domains/sales/linked_staged",
            f"sqlkeeper://domains/sales/{dep_slug}",
            "sqlkeeper://domains/sales/draft_note",
            "sqlkeeper://domains/_validation/report",
            "sqlkeeper://domains/nonexistent_domain",
            "sqlkeeper://domains/sales/nonexistent_slug",
            "sqlkeeper://domains/..",
            "sqlkeeper://domains/sales/..",
            "sqlkeeper://domains/..%2F_staging/active_in_staging",
            f"sqlkeeper://domains/sales/..%2F..%2F_staging%2F{staged_slug}",
            "sqlkeeper://domains/sales/a%2F..%2F..%2Foutside",
            "sqlkeeper://domains/sales/a%2F..%2Fb",
            "sqlkeeper://domains/sales/..%5Coutside",
            "sqlkeeper://domains/",
            "sqlkeeper://domains/sales/",
        ]
        for bad_uri in forbidden_uris:
            with pytest.raises(ResourceNotFoundError):
                await server.read_resource(bad_uri)

        # Verify the MCP protocol layer turns ResourceNotFoundError into clean MCPError without leaks
        @asynccontextmanager
        async def _connected_session():
            async with (
                create_client_server_memory_streams() as (client_streams, server_streams),
                anyio.create_task_group() as tg,
            ):
                tg.start_soon(
                    server._lowlevel_server.run,
                    server_streams[0],
                    server_streams[1],
                    server._lowlevel_server.create_initialization_options(),
                )
                async with ClientSession(client_streams[0], client_streams[1]) as session:
                    await session.initialize()
                    yield session
                tg.cancel_scope.cancel()

        async with _connected_session() as session:
            for bad_uri in (
                f"sqlkeeper://domains/sales/{dep_slug}",
                f"sqlkeeper://domains/_staging/{staged_slug}",
                "sqlkeeper://domains/sales/..%2F..%2Foutside",
            ):
                with pytest.raises(MCPError) as exc_info:
                    await session.read_resource(bad_uri)
                assert "DEPRECATED_LEAK_CONTENT" not in str(exc_info.value)
                assert "TOP_SECRET_STAGED_CONTENT" not in str(exc_info.value)
                assert "OUTSIDE_SECRET" not in str(exc_info.value)

    @pytest.mark.asyncio
    async def test_resources_handle_special_characters_nested_paths_and_duplicate_titles(
        self, tmp_path
    ):
        kdir = tmp_path / "k_special"
        store = KnowledgeStore(str(kdir))

        # Two entries with the exact same title in the same domain -> deterministic distinct URIs
        p1 = store.save_active(
            "gotcha", "sales", "Orders Rule", "First rule body.", tables=["sales.orders"]
        )
        p2 = store.save_active(
            "gotcha", "sales", "Orders Rule", "Second rule body.", tables=["sales.orders"]
        )
        assert p1 != p2

        # File with spaces and special characters
        special_file = kdir / "domains" / "sales" / "Q1 Notes & Caveats (2026).md"
        special_file.write_text(
            "---\ntype: gotcha\ndomain: sales\nstatus: active\n---\n"
            "# Q1 Notes & Caveats\n\nSpecial filename body.\n"
        )

        # Nested file inside domain directory
        nested_dir = kdir / "domains" / "sales" / "sub"
        nested_dir.mkdir(parents=True, exist_ok=True)
        (nested_dir / "nested_note.md").write_text(
            "---\ntype: term_mapping\ndomain: sales\nstatus: active\n---\n"
            "# Nested Metric\n\nNested directory body.\n"
        )

        # Colliding stem between domains/sales.md and domains/sales/sales.md
        (kdir / "domains" / "sales.md").write_text(
            "---\ntype: domain_catalog\ndomain: sales\nstatus: active\n---\n"
            "# Sales Catalog\n\nRoot domain catalog body.\n"
        )
        (kdir / "domains" / "sales" / "sales.md").write_text(
            "---\ntype: gotcha\ndomain: sales\nstatus: active\n---\n"
            "# Sales Extra\n\nColliding stem body.\n"
        )

        server = create_server(Config(knowledge_dir=str(kdir)))
        listed = await server.list_resources()
        entry_uris = [
            str(r.uri)
            for r in listed
            if str(r.uri).startswith("sqlkeeper://domains/sales/")
        ]
        # Every active file produces a unique URI (6 files total)
        assert len(entry_uris) == 6
        assert len(set(entry_uris)) == 6

        # Reading every listed URI succeeds and returns its exact content
        bodies: list[str] = []
        for uri in entry_uris:
            content, mime = self._resource_text(await server.read_resource(uri))
            assert mime == "text/markdown"
            bodies.append(content)

        joined = "\n".join(bodies)
        for expected in (
            "First rule body.",
            "Second rule body.",
            "Special filename body.",
            "Nested directory body.",
            "Root domain catalog body.",
            "Colliding stem body.",
        ):
            assert expected in joined

        # Verify URL-encoded URI for special characters roundtrips cleanly
        encoded_uri = "sqlkeeper://domains/sales/Q1%20Notes%20%26%20Caveats%20%282026%29"
        assert encoded_uri in entry_uris
        special_md, _ = self._resource_text(await server.read_resource(encoded_uri))
        assert "Special filename body." in special_md

        # Verify deterministic ordering across repeated calls
        listed_again = [str(r.uri) for r in await server.list_resources()]
        assert listed_again == [str(r.uri) for r in listed]

    @pytest.mark.asyncio
    async def test_prompts_list_and_render_for_both_approval_modes(self, tmp_path):
        from contextlib import asynccontextmanager

        import anyio
        from mcp import ClientSession
        from mcp.shared.memory import create_client_server_memory_streams

        # 1. Default mode: require_approval=False, with dialect configured
        cfg_direct = Config(
            knowledge_dir=str(tmp_path / "k_p_direct"),
            dialect="trino",
            require_approval=False,
        )
        server_direct = create_server(cfg_direct)

        prompts = {p.name: p for p in await server_direct.list_prompts()}
        assert {"explore_domain", "review_sql", "capture_learning"} <= set(prompts)

        # Check required vs optional arguments
        explore_args = {a.name: a for a in prompts["explore_domain"].arguments or []}
        assert explore_args["domain"].required is True
        assert explore_args["question"].required is False

        review_args = {a.name: a for a in prompts["review_sql"].arguments or []}
        assert review_args["sql"].required is True
        assert review_args["context"].required is False

        capture_args = {a.name: a for a in prompts["capture_learning"].arguments or []}
        assert capture_args["topic"].required is True
        assert capture_args["domain"].required is False
        assert capture_args["sql"].required is False

        # Render explore_domain
        explore_res = await server_direct.get_prompt(
            "explore_domain",
            {"domain": "commerce", "question": "How is net revenue calculated?"},
        )
        explore_text = self._prompt_text(explore_res)
        assert "sqlkeeper://domains/commerce" in explore_text
        assert "discover_tables" in explore_text
        assert "get_table_schema" in explore_text
        assert "get_knowledge" in explore_text
        assert "trino" in explore_text
        assert "How is net revenue calculated?" in explore_text

        # Render review_sql
        review_res = await server_direct.get_prompt(
            "review_sql",
            {
                "sql": "SELECT customer_id, SUM(amount) FROM commerce.orders GROUP BY 1",
                "context": "Monthly revenue by customer",
            },
        )
        review_text = self._prompt_text(review_res)
        assert "SELECT customer_id, SUM(amount) FROM commerce.orders GROUP BY 1" in review_text
        assert "Monthly revenue by customer" in review_text
        assert "get_knowledge" in review_text
        assert "get_table_schema" in review_text
        assert "run_query" in review_text
        assert "trino" in review_text

        # Render capture_learning with require_approval=False
        capture_direct_res = await server_direct.get_prompt(
            "capture_learning",
            {
                "topic": "Net Revenue",
                "domain": "commerce",
                "sql": "SELECT SUM(amount) FROM commerce.orders WHERE status != 'refunded'",
            },
        )
        capture_direct_text = self._prompt_text(capture_direct_res)
        assert "save_learning" in capture_direct_text
        assert "update_learning" in capture_direct_text
        assert "deprecate_learning" in capture_direct_text
        assert "aliases" in capture_direct_text
        assert "table_rules" in capture_direct_text
        assert "propose_learning" not in capture_direct_text

        # 2. Approval mode: require_approval=True (tested over real in-memory ClientSession)
        cfg_approval = Config(
            knowledge_dir=str(tmp_path / "k_p_approval"),
            dialect="postgres",
            require_approval=True,
        )
        server_approval = create_server(cfg_approval)

        @asynccontextmanager
        async def _connected_session():
            async with (
                create_client_server_memory_streams() as (client_streams, server_streams),
                anyio.create_task_group() as tg,
            ):
                tg.start_soon(
                    server_approval._lowlevel_server.run,
                    server_streams[0],
                    server_streams[1],
                    server_approval._lowlevel_server.create_initialization_options(),
                )
                async with ClientSession(client_streams[0], client_streams[1]) as session:
                    await session.initialize()
                    yield session
                tg.cancel_scope.cancel()

        async with _connected_session() as session:
            prompt_list = await session.list_prompts()
            prompt_names = {p.name for p in prompt_list.prompts}
            assert {"explore_domain", "review_sql", "capture_learning"} <= prompt_names

            capture_appr_res = await session.get_prompt(
                "capture_learning",
                {"topic": "Orders Partitioning", "domain": "commerce"},
            )
            capture_appr_text = self._prompt_text(capture_appr_res)
            assert "propose_learning" in capture_appr_text
            assert "_staging/" in capture_appr_text
            assert "human review" in capture_appr_text
            assert "aliases" in capture_appr_text
            assert "table_rules" in capture_appr_text
            assert "save_learning" not in capture_appr_text

            # Also verify optional arguments can be omitted over MCP protocol
            explore_min = await session.get_prompt("explore_domain", {"domain": "commerce"})
            assert "sqlkeeper://domains/commerce" in self._prompt_text(explore_min)

            review_min = await session.get_prompt(
                "review_sql", {"sql": "SELECT 1"}
            )
            assert "postgres" in self._prompt_text(review_min)

    @pytest.mark.asyncio
    async def test_resource_security_and_stability_regressions(self, tmp_path):
        from contextlib import asynccontextmanager

        import anyio
        from mcp import ClientSession
        from mcp.server.mcpserver.exceptions import ResourceNotFoundError
        from mcp.shared.memory import create_client_server_memory_streams

        kdir = tmp_path / "k_reg"
        store = KnowledgeStore(str(kdir))
        valid_path = store.save_active(
            "gotcha",
            "sales",
            "Valid Active Rule",
            "Always filter by tenant_id.",
            tables=["sales.orders"],
            columns=["tenant_id", "order_id"],
        )

        # 1. Malformed YAML on a deprecated entry and unterminated frontmatter on a draft
        (kdir / "domains" / "sales" / "malformed_dep.md").write_text(
            "---\ntype: gotcha\ndomain: sales\ntables: [unclosed\nstatus: deprecated\n---\n"
            "# Malformed Dep\n\nMALFORMED_DEP_SECRET\n"
        )
        (kdir / "domains" / "sales" / "unterminated_draft.md").write_text(
            "---\ntype: gotcha\ndomain: sales\nstatus: draft\n# Unterminated\n\nUNTERMINATED_SECRET\n"
        )

        # 2. Symlink in _staging/ pointing to non-MD root file + symlink to active entry
        (kdir / "scratch.txt").write_text("# Scratch\n\nROOT_SCRATCH_SECRET\n")
        (kdir / "_staging" / "link_scratch.md").symlink_to(kdir / "scratch.txt")
        (kdir / "domains" / "sales" / "dup_link.md").symlink_to(valid_path)

        # 3. SDK-rejected absolute-path-like filenames/domains (X:ref.md, domain A:B)
        (kdir / "domains" / "sales" / "X:ref.md").write_text(
            "---\ntype: gotcha\ndomain: sales\nstatus: active\n---\n# Colon File\n\nBody.\n"
        )
        (kdir / "domains" / "sales" / "bad_dom.md").write_text(
            "---\ntype: gotcha\ndomain: A:B\nstatus: active\n---\n# Colon Domain\n\nBody.\n"
        )

        # 4. Lone surrogate in YAML domain must not break listing/reading valid entries
        (kdir / "domains" / "sales" / "bad_surrogate.md").write_text(
            '---\ntype: gotcha\ndomain: "bad\\ud800dom"\nstatus: active\n---\n# Bad\n\nBody.\n'
        )

        # 5. Stable URIs across adding domains/sales.md and domains/sales/sales_2.md
        (kdir / "domains" / "sales" / "sales.md").write_text(
            "---\ntype: gotcha\ndomain: sales\nstatus: active\n---\n# Nested Sales\n\nNested body.\n"
        )
        server = create_server(Config(knowledge_dir=str(kdir)))
        uris_before = {str(r.uri) for r in await server.list_resources()}
        assert "sqlkeeper://domains/sales/sales" in uris_before

        (kdir / "domains" / "sales.md").write_text(
            "---\ntype: domain_catalog\ndomain: sales\nstatus: active\n---\n# Root Catalog\n\nRoot body.\n"
        )
        (kdir / "domains" / "sales" / "sales_2.md").write_text(
            "---\ntype: gotcha\ndomain: sales\nstatus: active\n---\n# Sales Two\n\nTwo body.\n"
        )

        @asynccontextmanager
        async def _connected_session():
            async with (
                create_client_server_memory_streams() as (client_streams, server_streams),
                anyio.create_task_group() as tg,
            ):
                tg.start_soon(
                    server._lowlevel_server.run,
                    server_streams[0],
                    server_streams[1],
                    server._lowlevel_server.create_initialization_options(),
                )
                async with ClientSession(client_streams[0], client_streams[1]) as session:
                    await session.initialize()
                    yield session
                tg.cancel_scope.cancel()

        async with _connected_session() as session:
            listed = (await session.list_resources()).resources
            listed_uris = [str(r.uri) for r in listed]
            # Every listed resource must be readable through ClientSession without -32602
            assert len(listed_uris) == len(set(listed_uris))
            assert "sqlkeeper://domains/sales/~catalog" in listed_uris
            assert "sqlkeeper://domains/sales/sales" in listed_uris
            assert "sqlkeeper://domains/sales/sales_2" in listed_uris
            for forbidden in (
                "malformed_dep",
                "unterminated_draft",
                "scratch",
                "dup_link",
                "X%3Aref",
                "A%3AB",
            ):
                assert not any(forbidden in u for u in listed_uris), (
                    f"Unexpected URI for {forbidden}: {listed_uris}"
                )

            for uri in listed_uris:
                res = await session.read_resource(uri)
                text = res.contents[0].text
                for secret in (
                    "MALFORMED_DEP_SECRET",
                    "UNTERMINATED_SECRET",
                    "ROOT_SCRATCH_SECRET",
                ):
                    assert secret not in text

            # Verify nested sales.md kept its exact URI and body after adding domains/sales.md
            nested_res = await session.read_resource("sqlkeeper://domains/sales/sales")
            assert "Nested body." in nested_res.contents[0].text
            root_res = await session.read_resource("sqlkeeper://domains/sales/~catalog")
            assert "Root body." in root_res.contents[0].text

            # Entry metadata includes columns, created, validated
            valid_slug = valid_path.rsplit("/", 1)[-1].removesuffix(".md")
            valid_res = await session.read_resource(f"sqlkeeper://domains/sales/{valid_slug}")
            valid_text = valid_res.contents[0].text
            assert "**Created:**" in valid_text
            assert "**Validated:**" in valid_text
            assert "**Columns:**" in valid_text
            assert "`tenant_id`" in valid_text

        for bad_uri in (
            "sqlkeeper://domains/sales/malformed_dep",
            "sqlkeeper://domains/sales/unterminated_draft",
            "sqlkeeper://domains/general/scratch",
            "sqlkeeper://domains/sales/dup_link",
        ):
            with pytest.raises(ResourceNotFoundError):
                await server.read_resource(bad_uri)

        # 6. review_sql prompt reflects effective partition/required filter enforcement accurately
        cfg_mixed = Config(
            knowledge_dir=str(kdir),
            default_limit=8,
            max_limit=500,
            filter_enforcement="warn",
            required_filter_enforcement="block",
        )
        srv_mixed = create_server(cfg_mixed)
        review_text = self._prompt_text(
            await srv_mixed.get_prompt(
                "review_sql", {"sql": "SELECT * FROM sales.orders LIMIT 500"}
            )
        )
        assert "partition_filter_enforcement=warn" in review_text
        assert "required_filter_enforcement=block" in review_text
        assert "preserved up to `max_limit`" in review_text

    @pytest.mark.asyncio
    async def test_resource_bom_case_extension_max_uri_length_and_scalar_columns(self, tmp_path):
        from contextlib import asynccontextmanager

        import anyio
        from mcp import ClientSession
        from mcp.server.mcpserver.exceptions import ResourceNotFoundError
        from mcp.shared.memory import create_client_server_memory_streams

        kdir = tmp_path / "k_reg2"
        KnowledgeStore(str(kdir))

        # 1. UTF-8 BOM before --- must still parse frontmatter so deprecated/draft stay hidden
        (kdir / "domains" / "sales").mkdir(parents=True, exist_ok=True)
        (kdir / "domains" / "sales" / "bom_deprecated.md").write_bytes(
            b"\xef\xbb\xbf---\ntype: gotcha\ndomain: sales\nstatus: deprecated\n---\n"
            b"# BOM Deprecated\n\nBOM_DEPRECATED_SECRET\n"
        )
        (kdir / "domains" / "sales" / "bom_draft.md").write_bytes(
            b"\xef\xbb\xbf---\ntype: gotcha\ndomain: sales\nstatus: draft\n---\n"
            b"# BOM Draft\n\nBOM_DRAFT_SECRET\n"
        )

        # 2. Uppercase .MD extension must not shadow lowercase .md
        (kdir / "domains" / "sales" / "sales.md").write_text(
            "---\ntype: gotcha\ndomain: sales\nstatus: active\n---\n# Lowercase\n\nLOWERCASE_BODY\n"
        )
        (kdir / "domains" / "sales" / "sales.MD").write_text(
            "---\ntype: gotcha\ndomain: sales\nstatus: active\n---\n# Uppercase\n\nUPPERCASE_BODY\n"
        )

        # 3. Oversized domain exceeding SDK 65536-char URI limit must be skipped
        huge_domain = "d" * 65_520
        (kdir / "domains" / "sales" / "huge_dom.md").write_text(
            f"---\ntype: gotcha\ndomain: {huge_domain}\nstatus: active\n---\n# Huge\n\nHuge body.\n"
        )

        # 4. Scalar column values (dict mapping table -> scalar string, and top-level scalar)
        (kdir / "domains" / "sales" / "scalar_cols.md").write_text(
            "---\n"
            "type: gotcha\n"
            "domain: sales\n"
            "status: active\n"
            "columns:\n"
            "  orders: tenant_id\n"
            "  users:\n"
            "    - email\n"
            "---\n"
            "# Scalar Columns\n\nScalar column body.\n"
        )

        server = create_server(Config(knowledge_dir=str(kdir)))

        @asynccontextmanager
        async def _connected_session():
            async with (
                create_client_server_memory_streams() as (client_streams, server_streams),
                anyio.create_task_group() as tg,
            ):
                tg.start_soon(
                    server._lowlevel_server.run,
                    server_streams[0],
                    server_streams[1],
                    server._lowlevel_server.create_initialization_options(),
                )
                async with ClientSession(client_streams[0], client_streams[1]) as session:
                    await session.initialize()
                    yield session
                tg.cancel_scope.cancel()

        async with _connected_session() as session:
            listed = (await session.list_resources()).resources
            listed_uris = [str(r.uri) for r in listed]
            assert "sqlkeeper://domains/sales/sales" in listed_uris
            assert "sqlkeeper://domains/sales/scalar_cols" in listed_uris
            assert not any("bom_deprecated" in u or "bom_draft" in u for u in listed_uris)
            assert not any(huge_domain in u for u in listed_uris)

            # Every listed resource must read cleanly without -32602
            for uri in listed_uris:
                res = await session.read_resource(uri)
                text = res.contents[0].text
                assert "BOM_DEPRECATED_SECRET" not in text
                assert "BOM_DRAFT_SECRET" not in text
                assert "UPPERCASE_BODY" not in text

            sales_text = (
                await session.read_resource("sqlkeeper://domains/sales/sales")
            ).contents[0].text
            assert "LOWERCASE_BODY" in sales_text
            assert "UPPERCASE_BODY" not in sales_text

            scalar_text = (
                await session.read_resource("sqlkeeper://domains/sales/scalar_cols")
            ).contents[0].text
            assert "**Columns:**" in scalar_text
            assert "`orders` (`tenant_id`)" in scalar_text
            assert "`users` (`email`)" in scalar_text

        for bad_uri in (
            "sqlkeeper://domains/sales/bom_deprecated",
            "sqlkeeper://domains/sales/bom_draft",
        ):
            with pytest.raises(ResourceNotFoundError):
                await server.read_resource(bad_uri)
