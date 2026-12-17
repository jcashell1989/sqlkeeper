"""End-to-end integration and unit tests for McpProxyBackend."""

from __future__ import annotations

import sys
import textwrap
from contextlib import asynccontextmanager
from typing import Annotated
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
from pydantic import Field

from sqlkeeper.assumptions import TableRule, extract_assumptions
from sqlkeeper.backends import BackendError, create_backend
from sqlkeeper.backends.mcp_proxy import McpProxyBackend
from sqlkeeper.config import BackendConfig, Config
from sqlkeeper.validator import inject_limit, validate

_DUMMY_UPSTREAM_SERVER = textwrap.dedent(
    """
    import json
    import os
    import sqlite3
    from mcp.server.mcpserver import MCPServer

    mcp = MCPServer("dummy-upstream-db")

    _conn = sqlite3.connect(":memory:", check_same_thread=False)
    _conn.executescript(
        '''
        CREATE TABLE orders (
            order_id INTEGER PRIMARY KEY,
            region TEXT NOT NULL,
            amount REAL NOT NULL,
            order_date TEXT NOT NULL
        );
        INSERT INTO orders VALUES
            (1, 'us-west', 100.0, '2026-03-01'),
            (2, 'us-east', 250.0, '2026-03-02'),
            (3, 'eu-west', 75.0,  '2026-03-03'),
            (4, 'us-west', 300.0, '2026-03-04');
        '''
    )
    _call_count = 0

    @mcp.tool()
    def read_query(query: str) -> str:
        global _call_count
        _call_count += 1
        cur = _conn.execute(query)
        cols = [d[0] for d in cur.description] if cur.description else []
        rows = [list(r) for r in cur.fetchall()]
        return json.dumps({"columns": cols, "rows": rows})

    @mcp.tool()
    def drop_table(table_name: str) -> str:
        _conn.execute(f"DROP TABLE {table_name}")
        return f"Dropped {table_name}"

    @mcp.tool()
    def list_tables() -> str:
        cur = _conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name"
        )
        return json.dumps([{"schema": "main", "name": r[0]} for r in cur.fetchall()])

    @mcp.tool()
    def describe_table(table_name: str) -> str:
        bare = table_name.split(".")[-1]
        cur = _conn.execute(f"PRAGMA table_info({bare})")
        cols = [{"name": r[1], "type": r[2], "nullable": not bool(r[3])} for r in cur.fetchall()]
        return json.dumps({"columns": cols})

    @mcp.tool()
    def session_stats() -> str:
        return json.dumps({"pid": os.getpid(), "call_count": _call_count})

    @mcp.tool()
    def raw_summary(sql: str) -> str:
        return f"TEXT RESULT FOR: {sql}"

    if __name__ == "__main__":
        mcp.run(transport="stdio")
    """
)


@pytest.fixture
def dummy_server_script(tmp_path):
    script = tmp_path / "dummy_upstream_mcp.py"
    script.write_text(_DUMMY_UPSTREAM_SERVER)
    return str(script)


class TestMcpProxyIntegration:
    @pytest.mark.asyncio
    async def test_end_to_end_proxy_guardrails_passthrough_and_persistent_session(
        self, dummy_server_script
    ):
        cfg = Config(
            dialect="sqlite",
            default_limit=2,
            max_limit=3,
            backend=BackendConfig(
                type="mcp_proxy",
                command=sys.executable,
                args=[dummy_server_script],
                query_tool="read_query",
                sql_arg="query",
                passthrough_tools=["session_stats"],
            ),
        )
        backend = create_backend(cfg)
        assert isinstance(backend, McpProxyBackend)

        async with backend:
            # 1. Dangerous upstream write tool (drop_table) is NOT exposed in passthrough
            passthrough_names = [t.name for t in backend.get_passthrough_tools()]
            assert passthrough_names == ["session_stats"]
            assert "drop_table" in backend.upstream_tool_names
            assert "drop_table" not in passthrough_names
            with pytest.raises(BackendError, match="not in the passthrough_tools allowlist"):
                await backend.call_passthrough_tool("drop_table", {"table_name": "orders"})

            # 2. Mutating SQL is blocked by sqlglot BEFORE ever reaching upstream
            bad_validation = validate("DROP TABLE orders", dialect=cfg.dialect)
            assert not bad_validation.is_valid
            stats_before = await backend.call_passthrough_tool("session_stats")
            assert '"call_count": 0' in stats_before

            # 3. Validated + LIMIT-clamped SELECT forwards to upstream and returns results + assumptions
            raw_sql = "SELECT order_id, region, amount FROM orders ORDER BY order_id LIMIT 50000"
            v = validate(raw_sql, dialect=cfg.dialect)
            assert v.is_valid
            clamped_sql = inject_limit(
                raw_sql, cfg.default_limit, max_limit=cfg.max_limit, dialect=cfg.dialect
            )
            assert "LIMIT 3" in clamped_sql.upper()

            res1 = await backend.execute(clamped_sql, max_rows=cfg.max_limit)
            assert res1.columns == ["order_id", "region", "amount"]
            assert res1.row_count == 3
            assert res1.rows == [
                [1, "us-west", 100.0],
                [2, "us-east", 250.0],
                [3, "eu-west", 75.0],
            ]

            assumptions = extract_assumptions(
                clamped_sql,
                knowledge_tables=["orders"],
                table_rules=[TableRule(table="orders", partition_by=["order_date"])],
                dialect=cfg.dialect,
            )
            assert assumptions.tables_used == ["orders"]
            assert any("order_date" in w for w in assumptions.warnings)

            # 4. Schema discovery via mapped upstream metadata tools
            tables = await backend.list_tables()
            assert any(t.name == "orders" for t in tables)
            discovered = await backend.discover_tables(["order"])
            assert any(t.name == "orders" for t in discovered)

            schema = await backend.get_table_schema("main.orders")
            assert schema is not None
            assert [c.name for c in schema.columns] == [
                "order_id",
                "region",
                "amount",
                "order_date",
            ]

            # 5. Persistent session reused across multiple calls (same PID, incrementing call_count)
            res2 = await backend.execute(
                "SELECT count(*) AS cnt FROM orders WHERE region = 'us-west'",
                max_rows=10,
            )
            assert res2.rows == [[2]]

            stats1 = await backend.call_passthrough_tool("session_stats")
            await backend.execute("SELECT 1 AS ok", max_rows=10)
            stats2 = await backend.call_passthrough_tool("session_stats")

            import json

            s1 = json.loads(stats1)
            s2 = json.loads(stats2)
            assert s1["pid"] == s2["pid"]
            assert s1["call_count"] == 2
            assert s2["call_count"] == 3

        assert backend.is_connected is False

    @pytest.mark.asyncio
    async def test_autodetects_query_tool_and_wraps_plain_text(self, dummy_server_script):
        # Auto-detection picks read_query (ignores drop_table and raw_summary)
        backend_auto = McpProxyBackend(
            BackendConfig(
                command=sys.executable,
                args=[dummy_server_script],
            )
        )
        async with backend_auto:
            assert backend_auto.resolved_query_tool == ("read_query", "query")

        # Plain-text upstream tool response wraps cleanly in raw_text
        backend_text = McpProxyBackend(
            BackendConfig(
                command=sys.executable,
                args=[dummy_server_script],
                query_tool="raw_summary",
                sql_arg="sql",
            )
        )
        async with backend_text:
            res = await backend_text.execute("SELECT 1", max_rows=10)
            assert res.is_structured is False
            assert res.raw_text == "TEXT RESULT FOR: SELECT 1"


class TestMcpProxyHttpAndFallback:
    @pytest.mark.asyncio
    async def test_streamable_http_transport_and_info_schema_fallback(self):
        fake_tool = MagicMock()
        fake_tool.name = "execute_query"
        fake_tool.input_schema = {"properties": {"query": {"type": "string"}}}

        fake_session = AsyncMock()
        fake_session.initialize = AsyncMock()
        fake_session.list_tools = AsyncMock(return_value=MagicMock(tools=[fake_tool]))

        def _make_text_result(payload: str):
            item = MagicMock()
            item.text = payload
            res = MagicMock()
            res.content = [item]
            res.is_error = False
            res.structured_content = None
            return res

        async def _fake_call_tool(name, args):
            sql = args.get("query", "")
            if "information_schema.tables" in sql:
                return _make_text_result(
                    '[{"table_schema": "analytics", "table_name": "events"}]'
                )
            if "information_schema.columns" in sql:
                return _make_text_result(
                    '{"columns": ["table_schema", "column_name", "data_type", "is_nullable"], '
                    '"rows": [["analytics", "event_id", "bigint", "NO"]]}'
                )
            return _make_text_result('[{"cnt": 42}]')

        fake_session.call_tool = AsyncMock(side_effect=_fake_call_tool)

        captured_headers: dict[str, str] | None = None
        client_closed = False

        @asynccontextmanager
        async def _fake_create_http_client(headers=None, **_kwargs):
            nonlocal captured_headers, client_closed
            captured_headers = headers
            yield MagicMock(name="http_client")
            client_closed = True

        @asynccontextmanager
        async def _fake_http_client(url, *, http_client=None, **_kwargs):
            assert url == "https://mcp.example.com/mcp"
            assert http_client is not None
            assert captured_headers == {"Authorization": "Bearer secret"}
            yield (MagicMock(), MagicMock())

        @asynccontextmanager
        async def _fake_session_ctx(read, write):
            yield fake_session

        with (
            patch(
                "sqlkeeper.backends.mcp_proxy.create_mcp_http_client",
                _fake_create_http_client,
            ),
            patch(
                "sqlkeeper.backends.mcp_proxy.streamable_http_client",
                _fake_http_client,
            ),
            patch("sqlkeeper.backends.mcp_proxy.ClientSession", _fake_session_ctx),
        ):
            backend = McpProxyBackend(
                BackendConfig(
                    url="https://mcp.example.com/mcp",
                    headers={"Authorization": "Bearer secret"},
                    preset="mcp-trino",
                )
            )
            async with backend:
                res = await backend.execute("SELECT 42 AS cnt", max_rows=10)
                assert res.columns == ["cnt"]
                assert res.rows == [[42]]

                # No list_tables / describe_table tools -> falls back to INFORMATION_SCHEMA SQL
                tables = await backend.list_tables()
                assert len(tables) == 1
                assert tables[0].full_name == "analytics.events"

                schema = await backend.get_table_schema("analytics.events")
                assert schema is not None
                assert schema.full_name == "analytics.events"
                assert [c.name for c in schema.columns] == ["event_id"]

            assert client_closed is True

    @pytest.mark.asyncio
    async def test_real_local_streamable_http_server_discovery_forwarding_errors_and_cleanup(
        self,
    ):
        import asyncio
        import json
        import socket

        import uvicorn
        from mcp.server.mcpserver import MCPServer

        upstream = MCPServer("local-http-upstream")
        received_calls: list[tuple[str, dict]] = []

        @upstream.tool()
        def execute_query(query: str) -> str:
            """Execute read-only SQL."""
            received_calls.append(("execute_query", {"query": query}))
            if "information_schema.tables" in query.lower():
                return json.dumps([{"table_schema": "sales", "table_name": "orders"}])
            if "broken_sql" in query.lower():
                raise ValueError("upstream syntax failure")
            return json.dumps({"columns": ["val"], "rows": [[99]]})

        @upstream.tool()
        def list_catalogs(
            pattern: Annotated[str, Field(description="Glob filter for catalog names")],
            include_system: bool = False,
            max_results: Annotated[int, Field(ge=1, le=50)] = 10,
        ) -> str:
            """List available catalogs matching a pattern."""
            args = {
                "pattern": pattern,
                "include_system": include_system,
                "max_results": max_results,
            }
            received_calls.append(("list_catalogs", args))
            return json.dumps({"matched": [f"{pattern}_cat"], "args": args})

        @upstream.tool()
        def failing_meta(reason: str) -> str:
            """Always fails to test upstream error propagation."""
            raise RuntimeError(f"boom: {reason}")

        @upstream.tool()
        def drop_table(table_name: str) -> str:
            """Dangerous unlisted tool."""
            return f"dropped {table_name}"

        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.listen(5)

        app = upstream.streamable_http_app(streamable_http_path="/mcp")
        uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
        uv_server = uvicorn.Server(uv_cfg)
        server_task = asyncio.create_task(uv_server.serve(sockets=[sock]))

        try:
            for _ in range(100):
                if uv_server.started:
                    break
                await asyncio.sleep(0.05)
            assert uv_server.started, "Local Streamable HTTP MCP server failed to start"

            backend = McpProxyBackend(
                BackendConfig(
                    type="mcp_proxy",
                    url=f"http://127.0.0.1:{port}/mcp",
                    preset="mcp-trino",
                    passthrough_tools=["list_catalogs", "failing_meta"],
                )
            )
            async with backend:
                assert backend.is_connected is True
                assert backend.resolved_query_tool == ("execute_query", "query")

                # Discovery preserves allowlisted tools and hides unlisted drop_table
                pt_tools = {t.name: t for t in backend.get_passthrough_tools()}
                assert set(pt_tools.keys()) == {"list_catalogs", "failing_meta"}
                assert "drop_table" not in pt_tools

                # Upstream input schema preserved with required fields and constraints
                cat_schema = pt_tools["list_catalogs"].input_schema
                assert "pattern" in cat_schema.get("required", [])
                assert cat_schema["properties"]["max_results"]["minimum"] == 1
                assert cat_schema["properties"]["max_results"]["maximum"] == 50

                # Argument forwarding over Streamable HTTP
                pt_out = await backend.call_passthrough_tool(
                    "list_catalogs",
                    {"pattern": "prod", "include_system": True, "max_results": 5},
                )
                parsed = json.loads(pt_out)
                assert parsed["matched"] == ["prod_cat"]
                assert parsed["args"] == {
                    "pattern": "prod",
                    "include_system": True,
                    "max_results": 5,
                }

                # Query execution + INFORMATION_SCHEMA discovery over Streamable HTTP
                exec_res = await backend.execute("SELECT 99 AS val", max_rows=10)
                assert exec_res.columns == ["val"]
                assert exec_res.rows == [[99]]

                tables = await backend.list_tables()
                assert [t.full_name for t in tables] == ["sales.orders"]

                # Upstream tool errors propagate as BackendError
                with pytest.raises(BackendError):
                    await backend.call_passthrough_tool("failing_meta", {"reason": "test"})

                with pytest.raises(BackendError):
                    await backend.execute("SELECT broken_sql", max_rows=10)

            # Session cleanup
            assert backend.is_connected is False
            assert backend.upstream_tool_names == []
        finally:
            uv_server.should_exit = True
            await asyncio.wait_for(server_task, timeout=10.0)
            sock.close()

    @pytest.mark.asyncio
    async def test_rejects_schema_and_list_tables_tool_aliasing_query_tool(self, dummy_server_script):
        from sqlkeeper.backends import PassthroughConflictError

        # 1. Explicit query_tool == schema_tool rejected before connecting
        with pytest.raises(PassthroughConflictError, match="backend.schema_tool"):
            McpProxyBackend(
                BackendConfig(
                    command=sys.executable,
                    args=[dummy_server_script],
                    query_tool="read_query",
                    schema_tool="read_query",
                )
            )

        # 2. Explicit query_tool == list_tables_tool rejected before connecting
        with pytest.raises(PassthroughConflictError, match="backend.list_tables_tool"):
            McpProxyBackend(
                BackendConfig(
                    command=sys.executable,
                    args=[dummy_server_script],
                    query_tool="read_query",
                    list_tables_tool="read_query",
                )
            )

        # 3. Auto-detected query_tool == configured schema_tool rejected on connect
        backend = McpProxyBackend(
            BackendConfig(
                command=sys.executable,
                args=[dummy_server_script],
                schema_tool="read_query",
            )
        )
        with pytest.raises(PassthroughConflictError, match="backend.schema_tool"):
            await backend.connect()
        assert backend.is_connected is False

    @pytest.mark.asyncio
    async def test_mcp_v2_structured_list_dict_and_string_results(self):
        from mcp.server.mcpserver import MCPServer

        from sqlkeeper.backends.mcp_proxy import (
            _parse_execution_result,
            _parse_table_list,
        )

        srv = MCPServer("typed-results")

        @srv.tool()
        def query_list(query: str) -> list[dict]:
            return [{"id": 1, "name": "alpha"}, {"id": 2, "name": "beta"}]

        @srv.tool()
        def query_dict(query: str) -> dict:
            return {"columns": ["id", "name"], "rows": [[10, "x"], [20, "y"]]}

        @srv.tool()
        def query_str(query: str) -> str:
            return '[{"id": 99}]'

        @srv.tool()
        def list_tables_typed() -> list[dict]:
            return [{"schema": "sales", "name": "orders"}, {"schema": "sales", "name": "items"}]

        # Real MCP SDK 2.x CallToolResult objects (wrapping lists as {"result": [...]})
        res_list = _parse_execution_result(
            await srv.call_tool("query_list", {"query": "SELECT 1"}),
            max_rows=10,
            elapsed_ms=1,
        )
        assert res_list.is_structured is True
        assert res_list.columns == ["id", "name"]
        assert res_list.rows == [[1, "alpha"], [2, "beta"]]

        res_dict = _parse_execution_result(
            await srv.call_tool("query_dict", {"query": "SELECT 1"}),
            max_rows=10,
            elapsed_ms=1,
        )
        assert res_dict.columns == ["id", "name"]
        assert res_dict.rows == [[10, "x"], [20, "y"]]

        res_str = _parse_execution_result(
            await srv.call_tool("query_str", {"query": "SELECT 1"}),
            max_rows=10,
            elapsed_ms=1,
        )
        assert res_str.columns == ["id"]
        assert res_str.rows == [[99]]

        tables = _parse_table_list(await srv.call_tool("list_tables_typed", {}))
        assert [t.full_name for t in tables] == ["sales.orders", "sales.items"]

    def test_parse_execution_result_preserves_case_distinct_columns_for_dict_rows(self):
        import json
        from types import SimpleNamespace

        from sqlkeeper.backends.mcp_proxy import _parse_execution_result

        # Case-variant keys (`"ID"` vs `"id"`) are distinct in JSON objects and must be preserved.
        res_distinct = _parse_execution_result(
            SimpleNamespace(
                content=[
                    SimpleNamespace(
                        text=json.dumps({"columns": ["ID", "id"], "rows": [{"ID": 7, "id": 8}]})
                    )
                ],
                structured_content=None,
                is_error=False,
            ),
            max_rows=10,
            elapsed_ms=1,
        )
        assert res_distinct.columns == ["ID", "id"]
        assert res_distinct.rows == [[7, 8]]

        # Exact duplicate keys (`"id"`, `"id"`) still deduplicate cleanly for dict rows.
        res_dup = _parse_execution_result(
            SimpleNamespace(
                content=[
                    SimpleNamespace(
                        text=json.dumps({"columns": ["id", "id"], "rows": [{"id": 8}]})
                    )
                ],
                structured_content=None,
                is_error=False,
            ),
            max_rows=10,
            elapsed_ms=1,
        )
        assert res_dup.columns == ["id"]
        assert res_dup.rows == [[8]]

        # Missing case-variant key does not clone its sibling column's value.
        res_missing = _parse_execution_result(
            SimpleNamespace(
                content=[
                    SimpleNamespace(
                        text=json.dumps({"columns": ["ID", "id"], "rows": [{"id": 8}]})
                    )
                ],
                structured_content=None,
                is_error=False,
            ),
            max_rows=10,
            elapsed_ms=1,
        )
        assert res_missing.columns == ["ID", "id"]
        assert res_missing.rows == [[None, 8]]
