"""Tests for pre-flight query scan and cost guardrails (Issue #14)."""

from __future__ import annotations

import json
import sqlite3
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

import pytest
import yaml
from click.testing import CliRunner

from sqlkeeper.backends import (
    BackendAuthError,
    BackendExecutionResult,
    DirectBackend,
    ExecutionBackend,
    PreflightEstimate,
)
from sqlkeeper.backends.direct import (
    parse_postgres_explain_json,
    parse_trino_explain_json,
    parse_trino_explain_text,
)
from sqlkeeper.backends.mcp_proxy import McpProxyBackend
from sqlkeeper.cli import cli
from sqlkeeper.config import (
    BackendConfig,
    Config,
    PreflightConfig,
    format_byte_size,
    load_config,
    parse_byte_size,
)
from sqlkeeper.executor import evaluate_preflight_estimate, execute_query
from sqlkeeper.mcp_server import create_server


def _extract_mcp_text(call_tool_result) -> str:
    if hasattr(call_tool_result, "content"):
        content = call_tool_result.content
    elif isinstance(call_tool_result, tuple):
        content = call_tool_result[0]
    else:
        content = call_tool_result
    return "\n".join(getattr(c, "text", str(c)) for c in content)


def _make_sqlite_db(tmp_path) -> str:
    db_path = tmp_path / "preflight_demo.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE orders (order_id INTEGER PRIMARY KEY, amount REAL, order_date TEXT);
        INSERT INTO orders VALUES (1, 25.0, '2026-03-01'), (2, 75.0, '2026-03-02');
        """
    )
    conn.commit()
    conn.close()
    return f"sqlite:///{db_path}"


def _make_mock_sa_engine(dialect_name: str, execute_fn):
    """Build a lightweight mock SQLAlchemy engine whose connect() returns a context manager."""
    mock_conn = MagicMock()
    mock_conn.execute.side_effect = execute_fn

    ctx = MagicMock()
    ctx.__enter__.return_value = mock_conn
    ctx.__exit__.return_value = False

    mock_engine = MagicMock()
    mock_engine.dialect = SimpleNamespace(name=dialect_name)
    mock_engine.connect.return_value = ctx
    return mock_engine, mock_conn


class TestPreflightConfig:
    def test_defaults_opt_in_disabled(self):
        cfg = Config()
        assert cfg.preflight.enabled is False
        assert cfg.preflight.has_thresholds is False
        assert cfg.preflight.warn_bytes is None
        assert cfg.preflight.block_bytes is None
        assert cfg.preflight.warn_rows is None
        assert cfg.preflight.block_rows is None
        assert cfg.preflight.warn_cost is None
        assert cfg.preflight.block_cost is None

    def test_auto_enabled_when_any_threshold_set_unless_explicitly_false(self):
        pf_auto = PreflightConfig(warn_bytes="500MB")
        assert pf_auto.enabled is True
        assert pf_auto.warn_bytes == 500_000_000

        pf_disabled = PreflightConfig(enabled=False, warn_bytes="500MB", block_bytes="2GB")
        assert pf_disabled.enabled is False
        assert pf_disabled.block_bytes == 2_000_000_000

        pf_observe = PreflightConfig(enabled=True)
        assert pf_observe.enabled is True
        assert pf_observe.has_thresholds is False

    @pytest.mark.parametrize(
        ("raw", "expected"),
        [
            (1024, 1024),
            ("512B", 512),
            ("1_000_000", 1_000_000),
            ("500MB", 500_000_000),
            ("1.5 GB", 1_500_000_000),
            ("2TB", 2_000_000_000_000),
            ("1KiB", 1024),
            ("2MiB", 2 * 1024**2),
            ("1GiB", 1024**3),
        ],
    )
    def test_parse_byte_size_valid(self, raw, expected):
        assert parse_byte_size(raw) == expected

    def test_format_byte_size(self):
        assert format_byte_size(512) == "512 B"
        assert format_byte_size(1_500_000_000) == "1.5 GB"
        assert format_byte_size(500_000_000) == "500 MB"

    def test_yaml_preflight_and_cost_guardrails_blocks(self, tmp_path):
        p1 = tmp_path / "preflight.yaml"
        p1.write_text(
            yaml.safe_dump(
                {
                    "preflight": {
                        "warn_bytes": "500MB",
                        "block_bytes": "5GB",
                        "warn_rows": 100_000,
                        "block_rows": 1_000_000,
                        "warn_cost": 5000.5,
                        "block_cost": 50_000,
                    }
                }
            )
        )
        cfg1 = load_config(str(p1))
        assert cfg1.preflight.enabled is True
        assert cfg1.preflight.warn_bytes == 500_000_000
        assert cfg1.preflight.block_bytes == 5_000_000_000
        assert cfg1.preflight.warn_rows == 100_000
        assert cfg1.preflight.block_rows == 1_000_000
        assert cfg1.preflight.warn_cost == 5000.5
        assert cfg1.preflight.block_cost == 50_000.0

        p2 = tmp_path / "cost_guardrails.yaml"
        p2.write_text(
            yaml.safe_dump(
                {
                    "cost_guardrails": {
                        "max_estimated_bytes_warn": "1GiB",
                        "max_estimated_bytes_block": "10GiB",
                    }
                }
            )
        )
        cfg2 = load_config(str(p2))
        assert cfg2.preflight.enabled is True
        assert cfg2.preflight.warn_bytes == 1024**3
        assert cfg2.preflight.block_bytes == 10 * 1024**3

        p3 = tmp_path / "toggle.yaml"
        p3.write_text(yaml.safe_dump({"preflight_cost_check": True}))
        cfg3 = load_config(str(p3))
        assert cfg3.preflight.enabled is True

    def test_env_var_overrides(self, tmp_path, monkeypatch):
        cfg_file = tmp_path / "cfg.yaml"
        cfg_file.write_text(yaml.safe_dump({"preflight": {"warn_bytes": "100MB"}}))

        monkeypatch.setenv("SQLKEEPER_MAX_ESTIMATED_BYTES_WARN", "250MB")
        monkeypatch.setenv("SQLKEEPER_MAX_ESTIMATED_BYTES_BLOCK", "2GB")
        monkeypatch.setenv("SQLKEEPER_MAX_ESTIMATED_ROWS_WARN", "50000")
        monkeypatch.setenv("SQLKEEPER_MAX_ESTIMATED_ROWS_BLOCK", "500000")
        monkeypatch.setenv("SQLKEEPER_MAX_ESTIMATED_COST_WARN", "1000.5")
        monkeypatch.setenv("SQLKEEPER_MAX_ESTIMATED_COST_BLOCK", "10000")

        cfg = load_config(str(cfg_file))
        assert cfg.preflight.enabled is True
        assert cfg.preflight.warn_bytes == 250_000_000
        assert cfg.preflight.block_bytes == 2_000_000_000
        assert cfg.preflight.warn_rows == 50_000
        assert cfg.preflight.block_rows == 500_000
        assert cfg.preflight.warn_cost == 1000.5
        assert cfg.preflight.block_cost == 10_000.0

        monkeypatch.setenv("SQLKEEPER_PREFLIGHT_ENABLED", "false")
        cfg_off = load_config(str(cfg_file))
        assert cfg_off.preflight.enabled is False

    def test_validation_errors(self, tmp_path):
        # warn > block rejected
        with pytest.raises(ValueError, match="warn_bytes"):
            PreflightConfig(warn_bytes="2GB", block_bytes="1GB")
        with pytest.raises(ValueError, match="warn_rows"):
            PreflightConfig(warn_rows=1000, block_rows=500)
        with pytest.raises(ValueError, match="warn_cost"):
            PreflightConfig(warn_cost=500.0, block_cost=100.0)

        # zero, negative, non-finite, overflow, bool, unknown unit, fractional rows
        for bad_bytes in (
            0,
            -100,
            "0MB",
            "-1GB",
            "10XB",
            "1e308GB",
            True,
            float("inf"),
            float("nan"),
        ):
            with pytest.raises(ValueError):
                PreflightConfig(warn_bytes=bad_bytes)  # type: ignore[arg-type]

        for bad_rows in (0, -5, 12.5, True, "abc"):
            with pytest.raises(ValueError):
                PreflightConfig(warn_rows=bad_rows)  # type: ignore[arg-type]

        for bad_cost in (0, -1.0, float("nan"), float("inf"), True, "nope"):
            with pytest.raises(ValueError):
                PreflightConfig(warn_cost=bad_cost)  # type: ignore[arg-type]

        # Unknown key in YAML rejected
        bad_yaml = tmp_path / "bad.yaml"
        bad_yaml.write_text(yaml.safe_dump({"preflight": {"warn_byte": "1GB"}}))
        with pytest.raises(ValueError, match="Unknown preflight config key"):
            load_config(str(bad_yaml))

        # Non-mapping block rejected
        bad_block = tmp_path / "bad_block.yaml"
        bad_block.write_text(yaml.safe_dump({"preflight": "yes"}))
        with pytest.raises(ValueError, match="must be a YAML mapping"):
            load_config(str(bad_block))


class TestPostgresPreflight:
    @pytest.mark.asyncio
    async def test_postgres_explain_json_parses_scan_rows_and_total_cost_beyond_limit(self):
        pg_plan = [
            {
                "Plan": {
                    "Node Type": "Limit",
                    "Startup Cost": 120000.0,
                    "Total Cost": 125432.75,
                    "Plan Rows": 100,
                    "Plan Width": 48,
                    "Plans": [
                        {
                            "Node Type": "Sort",
                            "Startup Cost": 120000.0,
                            "Total Cost": 125432.75,
                            "Plan Rows": 2500000,
                            "Plan Width": 48,
                            "Plans": [
                                {
                                    "Node Type": "Seq Scan",
                                    "Relation Name": "orders",
                                    "Startup Cost": 0.0,
                                    "Total Cost": 78000.0,
                                    "Plan Rows": 2500000,
                                    "Plan Width": 48,
                                }
                            ],
                        }
                    ],
                }
            }
        ]
        seen_sql: list[str] = []

        def fake_execute(stmt):
            sql_text = str(stmt)
            seen_sql.append(sql_text)
            res = MagicMock()
            if sql_text.upper().startswith("EXPLAIN"):
                res.fetchall.return_value = [(pg_plan,)]
            else:
                res.fetchall.return_value = []
            return res

        mock_engine, _ = _make_mock_sa_engine("postgresql", fake_execute)
        backend = DirectBackend(
            dsn="postgresql://user@localhost:5432/analytics",
            engine=mock_engine,
            query_timeout_seconds=15.0,
        )

        estimate = await backend.estimate_query_cost(
            "SELECT * FROM orders ORDER BY amount DESC LIMIT 100;"
        )
        assert estimate.supported is True
        assert estimate.engine == "postgres"
        assert estimate.estimated_rows == 2_500_000
        assert estimate.estimated_cost == pytest.approx(125432.75)
        assert "2,500,000 rows" in estimate.summary
        assert "125,432.75" in estimate.summary

        # Verify statement_timeout set and EXPLAIN (FORMAT JSON) used without ANALYZE
        assert any("SET LOCAL statement_timeout = 15000" in s for s in seen_sql)
        explain_calls = [s for s in seen_sql if s.upper().startswith("EXPLAIN")]
        assert len(explain_calls) == 1
        assert explain_calls[0].startswith("EXPLAIN (FORMAT JSON) SELECT ")
        assert "ANALYZE" not in explain_calls[0].upper()

        # Warn threshold
        warn_cfg = Config(preflight=PreflightConfig(warn_rows=1_000_000, warn_cost=50_000))
        warnings, block_reason = evaluate_preflight_estimate(estimate, warn_cfg)
        assert block_reason is None
        assert len(warnings) == 2
        assert any("2,500,000" in w for w in warnings)
        assert any("125,432.75" in w for w in warnings)

        # Block threshold
        block_cfg = Config(preflight=PreflightConfig(block_rows=1_000_000, block_cost=100_000))
        warnings, block_reason = evaluate_preflight_estimate(estimate, block_cfg)
        assert warnings == []
        assert block_reason is not None
        assert "Blocked by pre-flight cost guardrail" in block_reason
        assert "2,500,000" in block_reason
        assert "125,432.75" in block_reason

    def test_postgres_json_string_join_and_malformed_plan(self):
        join_json = json.dumps(
            [
                {
                    "Plan": {
                        "Node Type": "Hash Join",
                        "Total Cost": 4500.0,
                        "Plan Rows": 12000,
                        "Plans": [
                            {"Node Type": "Seq Scan", "Total Cost": 2000.0, "Plan Rows": 80000},
                            {
                                "Node Type": "Hash",
                                "Total Cost": 500.0,
                                "Plan Rows": 20000,
                                "Plans": [
                                    {
                                        "Node Type": "Seq Scan",
                                        "Total Cost": 500.0,
                                        "Plan Rows": 20000,
                                    }
                                ],
                            },
                        ],
                    }
                }
            ]
        )
        est = parse_postgres_explain_json(join_json)
        assert est.supported is True
        assert est.estimated_rows == 100_000  # sum of both Seq Scan leaves
        assert est.estimated_cost == 4500.0

        bad = parse_postgres_explain_json("{not valid json")
        assert bad.supported is False
        assert "Failed to parse" in bad.diagnostic


class TestTrinoPreflight:
    @pytest.mark.asyncio
    async def test_trino_explain_json_fragments_and_nan_handling(self):
        trino_json = json.dumps(
            {
                "0": {
                    "id": "10",
                    "name": "Output",
                    "estimates": [
                        {"outputRowCount": "NaN", "outputSizeInBytes": "NaN", "cpuCost": 0.0}
                    ],
                    "children": [
                        {
                            "id": "8",
                            "name": "Limit",
                            "estimates": [
                                {
                                    "outputRowCount": 100.0,
                                    "outputSizeInBytes": 6400.0,
                                    "cpuCost": 6400.0,
                                }
                            ],
                            "children": [],
                        }
                    ],
                },
                "1": {
                    "id": "3",
                    "name": "TableScan",
                    "estimates": [
                        {
                            "outputRowCount": 5_000_000.0,
                            "outputSizeInBytes": 1_500_000_000.0,
                            "cpuCost": 1_500_000_000.0,
                        }
                    ],
                    "children": [],
                },
            }
        )

        def fake_execute(stmt):
            res = MagicMock()
            res.fetchall.return_value = [(trino_json,)]
            return res

        mock_engine, _ = _make_mock_sa_engine("trino", fake_execute)
        backend = DirectBackend(dsn="trino://user@trino.local:8080/iceberg", engine=mock_engine)

        est = await backend.estimate_query_cost("SELECT * FROM iceberg.sales.orders LIMIT 100")
        assert est.supported is True
        assert est.engine == "trino"
        assert est.estimated_rows == 5_000_000
        assert est.estimated_bytes == 1_500_000_000
        assert "1.5 GB" in est.summary

        cfg = Config(preflight=PreflightConfig(warn_bytes="500MB", block_bytes="1GB"))
        _, block_reason = evaluate_preflight_estimate(est, cfg)
        assert block_reason is not None
        assert "1.5 GB" in block_reason

    @pytest.mark.asyncio
    async def test_trino_explain_text_fallback_and_unknown_stats(self):
        text_plan = """
Fragment 0 [SINGLE]
    - Output[columnNames = [order_id, amount]] => [order_id:bigint, amount:double]
            Estimates: {rows: 100 (4.80kB), cpu: 0, memory: 0B, network: 0B}
        - Limit[count = 100] => [order_id:bigint, amount:double]
                Estimates: {rows: 100 (4.80kB), cpu: 4.80k, memory: 0B, network: 0B}
            - TableScan[table = iceberg:sales.orders] => [order_id:bigint, amount:double]
                    Estimates: {rows: 2500000 (750MB), cpu: 750M, memory: 0B, network: 0B}
"""
        seen: list[str] = []

        def fake_execute(stmt):
            s = str(stmt)
            seen.append(s)
            if "FORMAT JSON" in s.upper():
                raise RuntimeError("FORMAT JSON not supported on this cluster")
            res = MagicMock()
            res.fetchall.return_value = [(text_plan,)]
            return res

        mock_engine, _ = _make_mock_sa_engine("trino", fake_execute)
        backend = DirectBackend(dsn="trino://user@trino.local:8080/iceberg", engine=mock_engine)

        est = await backend.estimate_query_cost("SELECT order_id, amount FROM sales.orders LIMIT 100")
        assert len(seen) == 2
        assert est.supported is True
        assert est.estimated_rows == 2_500_000
        assert est.estimated_bytes == 750_000_000
        assert est.estimated_cost == pytest.approx(750_004_800.0)

        # Unknown statistics (`?`) degrade gracefully with diagnostic
        unknown_plan = """
Fragment 0 [SINGLE]
    - TableScan[table = hive:sales.raw] => [id:bigint]
            Estimates: {rows: ? (?), cpu: ?, memory: ?, network: ?}
"""
        est_unknown = parse_trino_explain_text(unknown_plan)
        assert est_unknown.supported is False
        assert "table statistics may be unavailable" in est_unknown.diagnostic

        est_json_nan = parse_trino_explain_json(
            {"0": {"name": "TableScan", "estimates": [{"outputRowCount": "NaN"}], "children": []}}
        )
        assert est_json_nan.supported is False


class TestBigQueryPreflight:
    @staticmethod
    def _install_fake_bq(monkeypatch, *, job_config_cls=None, client_cls=None):
        import sys
        import types

        class _QueryJobConfig:
            def __init__(self, *, dry_run: bool = False, use_query_cache: bool = True):
                self.dry_run = dry_run
                self.use_query_cache = use_query_cache

        bq_mod = types.ModuleType("google.cloud.bigquery")
        bq_mod.QueryJobConfig = job_config_cls or _QueryJobConfig
        bq_mod.Client = client_cls or MagicMock(
            side_effect=AssertionError("Fallback bigquery.Client() must never be constructed")
        )
        cloud_mod = types.ModuleType("google.cloud")
        cloud_mod.bigquery = bq_mod
        google_mod = types.ModuleType("google")
        google_mod.cloud = cloud_mod
        monkeypatch.setitem(sys.modules, "google", google_mod)
        monkeypatch.setitem(sys.modules, "google.cloud", cloud_mod)
        monkeypatch.setitem(sys.modules, "google.cloud.bigquery", bq_mod)
        return bq_mod

    @pytest.mark.asyncio
    async def test_bigquery_dry_run_via_configured_client(self, monkeypatch):
        self._install_fake_bq(monkeypatch)
        fake_client = MagicMock()
        fake_client.query.return_value = SimpleNamespace(total_bytes_processed=3_200_000_000)

        mock_conn = MagicMock()
        mock_conn.connection = SimpleNamespace(
            dbapi_connection=SimpleNamespace(_client=fake_client)
        )
        ctx = MagicMock()
        ctx.__enter__.return_value = mock_conn
        ctx.__exit__.return_value = False

        mock_engine = MagicMock()
        mock_engine.dialect = SimpleNamespace(name="bigquery")
        mock_engine.connect.return_value = ctx

        backend = DirectBackend(dsn="bigquery://my-project/analytics", engine=mock_engine)
        est = await backend.estimate_query_cost("SELECT * FROM events LIMIT 100")

        assert est.supported is True
        assert est.engine == "bigquery"
        assert est.estimated_bytes == 3_200_000_000
        assert "3.2 GB" in est.summary
        fake_client.query.assert_called_once()
        _, kwargs = fake_client.query.call_args
        assert kwargs["job_config"].dry_run is True
        assert kwargs["job_config"].use_query_cache is False

        cfg = Config(preflight=PreflightConfig(warn_bytes="1GB", block_bytes="2GB"))
        _, block_reason = evaluate_preflight_estimate(est, cfg)
        assert block_reason is not None
        assert "3.2 GB" in block_reason

    @pytest.mark.asyncio
    async def test_bigquery_reuses_client_propagates_auth_and_rejects_unverified_paths(
        self, monkeypatch
    ):
        # 1. Connection with only cursor() (no configured BigQuery client) -> unsupported,
        # never runs cursor.execute and never constructs fallback bigquery.Client()
        self._install_fake_bq(monkeypatch)
        fake_cursor = MagicMock()
        raw_conn = MagicMock(spec=["cursor"])
        raw_conn.cursor.return_value = fake_cursor

        mock_conn = MagicMock()
        mock_conn.connection = SimpleNamespace(dbapi_connection=raw_conn)
        ctx = MagicMock()
        ctx.__enter__.return_value = mock_conn
        ctx.__exit__.return_value = False
        mock_engine = MagicMock()
        mock_engine.dialect = SimpleNamespace(name="bigquery")
        mock_engine.connect.return_value = ctx

        backend = DirectBackend(dsn="bigquery://my-project/analytics", engine=mock_engine)
        est = await backend.estimate_query_cost("SELECT * FROM events LIMIT 100")
        assert est.supported is False
        assert "BigQuery dry-run estimation unavailable" in est.diagnostic
        fake_cursor.execute.assert_not_called()

        # 2. Explicit BackendAuthError from configured client propagates (never swallowed)
        auth_client = MagicMock()
        auth_client.query.side_effect = BackendAuthError("Access denied")
        mock_conn_auth = MagicMock()
        mock_conn_auth.connection = SimpleNamespace(
            dbapi_connection=SimpleNamespace(_client=auth_client)
        )
        ctx_auth = MagicMock()
        ctx_auth.__enter__.return_value = mock_conn_auth
        ctx_auth.__exit__.return_value = False
        mock_engine_auth = MagicMock()
        mock_engine_auth.dialect = SimpleNamespace(name="bigquery")
        mock_engine_auth.connect.return_value = ctx_auth

        backend_auth = DirectBackend(
            dsn="bigquery://my-project/analytics", engine=mock_engine_auth
        )
        with pytest.raises(BackendAuthError, match="Access denied"):
            await backend_auth.estimate_query_cost("SELECT 1")

        # 3. Failed QueryJobConfig constructor makes zero engine calls
        def _bad_job_config(**_kwargs):
            raise RuntimeError("bad QueryJobConfig")

        self._install_fake_bq(monkeypatch, job_config_cls=_bad_job_config)
        untouched_engine = MagicMock()
        untouched_engine.dialect = SimpleNamespace(name="bigquery")
        backend_bad_cfg = DirectBackend(
            dsn="bigquery://my-project/analytics", engine=untouched_engine
        )
        est_bad = await backend_bad_cfg.estimate_query_cost("SELECT 1")
        assert est_bad.supported is False
        assert "QueryJobConfig" in est_bad.diagnostic
        untouched_engine.connect.assert_not_called()


class TestPreflightDegradationAndSafety:
    @pytest.mark.asyncio
    async def test_sqlite_duckdb_unsupported_and_mcp_proxy_degrade_gracefully(self, tmp_path):
        dsn = _make_sqlite_db(tmp_path)
        cfg = Config(dsn=dsn, preflight=PreflightConfig(warn_bytes="100MB", block_bytes="1GB"))

        async with DirectBackend(dsn) as sqlite_backend:
            est = await sqlite_backend.estimate_query_cost("SELECT * FROM orders LIMIT 10")
            assert est.supported is False
            assert est.engine == "sqlite"
            assert "SQLite EXPLAIN" in est.diagnostic

            # execute_query still succeeds and attaches non-blocking diagnostic
            res = await execute_query(sqlite_backend, "SELECT order_id FROM orders", cfg)
            assert res.error is None
            assert res.row_count == 2
            assert res.preflight is not None
            assert res.preflight.supported is False
            assert res.preflight_warnings == []

        duckdb_backend = DirectBackend(dsn="duckdb:///:memory:")
        duck_est = await duckdb_backend.estimate_query_cost("SELECT 1")
        assert duck_est.supported is False
        assert duck_est.engine == "duckdb"
        assert "DuckDB" in duck_est.diagnostic

        mysql_engine, _ = _make_mock_sa_engine("mysql", lambda _s: MagicMock())
        mysql_backend = DirectBackend(dsn="mysql://root@localhost/app", engine=mysql_engine)
        mysql_est = await mysql_backend.estimate_query_cost("SELECT 1")
        assert mysql_est.supported is False
        assert mysql_est.engine == "mysql"

        proxy = McpProxyBackend(BackendConfig(command="echo", args=["unused"]))
        proxy_est = await proxy.estimate_query_cost("SELECT 1")
        assert proxy_est.supported is False
        assert "not supported" in proxy_est.diagnostic

    @pytest.mark.asyncio
    async def test_default_disabled_skips_preflight_and_non_select_never_preflights(self):
        mock_backend = AsyncMock(spec=ExecutionBackend)
        mock_backend.execute.return_value = BackendExecutionResult(
            columns=["id"], rows=[[1]], row_count=1, execution_time_ms=2
        )

        # 1. Default config (preflight disabled) -> zero estimate calls
        default_cfg = Config(dialect="postgres")
        res = await execute_query(mock_backend, "SELECT id FROM orders", default_cfg)
        assert res.error is None
        assert res.preflight is None
        mock_backend.estimate_query_cost.assert_not_called()

        # 2. Enabled config + unvalidated SQL -> never reaches estimate_query_cost or execute
        enabled_cfg = Config(dialect="postgres", preflight=PreflightConfig(block_rows=100))
        bad_res = await execute_query(mock_backend, "DROP TABLE orders", enabled_cfg)
        assert bad_res.error is not None
        mock_backend.estimate_query_cost.assert_not_called()

        # 3. Enabled config + SHOW / DESCRIBE / EXPLAIN -> never reaches estimate_query_cost
        for non_select in ("SHOW TABLES", "DESCRIBE orders", "EXPLAIN SELECT * FROM orders"):
            res_ns = await execute_query(mock_backend, non_select, enabled_cfg)
            assert res_ns.error is None
            assert res_ns.preflight is None
        mock_backend.estimate_query_cost.assert_not_called()

    @pytest.mark.asyncio
    async def test_blocked_stops_before_execute_and_estimator_error_degrades(self):
        cfg = Config(
            dialect="postgres",
            preflight=PreflightConfig(warn_rows=10_000, block_rows=100_000),
        )
        mock_backend = AsyncMock(spec=ExecutionBackend)
        mock_backend.execute.return_value = BackendExecutionResult(
            columns=["id"], rows=[[1]], row_count=1, execution_time_ms=3
        )

        # Blocked -> execute never called
        mock_backend.estimate_query_cost.return_value = PreflightEstimate(
            supported=True,
            engine="postgres",
            estimated_rows=500_000,
            estimated_cost=9999.0,
            summary="PostgreSQL EXPLAIN: ~500,000 rows, cost 9,999.00",
        )
        blocked = await execute_query(mock_backend, "SELECT * FROM orders", cfg)
        assert blocked.error is not None
        assert "Blocked by pre-flight cost guardrail" in blocked.error
        assert blocked.preflight is not None
        mock_backend.execute.assert_not_called()

        # Warned -> executes and returns warnings
        mock_backend.estimate_query_cost.return_value = PreflightEstimate(
            supported=True,
            engine="postgres",
            estimated_rows=50_000,
            estimated_cost=200.0,
            summary="PostgreSQL EXPLAIN: ~50,000 rows, cost 200.00",
        )
        warned = await execute_query(mock_backend, "SELECT * FROM orders", cfg)
        assert warned.error is None
        assert warned.row_count == 1
        assert len(warned.preflight_warnings) == 1
        assert "50,000" in warned.preflight_warnings[0]
        mock_backend.execute.assert_awaited_once()

        # Estimator exception degrades gracefully; BackendAuthError propagates
        mock_backend.execute.reset_mock()
        mock_backend.estimate_query_cost.side_effect = RuntimeError("planner exploded")
        degraded = await execute_query(mock_backend, "SELECT * FROM orders", cfg)
        assert degraded.error is None
        assert degraded.preflight is not None
        assert degraded.preflight.supported is False
        assert "planner exploded" in degraded.preflight.diagnostic
        mock_backend.execute.assert_awaited_once()

        mock_backend.estimate_query_cost.side_effect = BackendAuthError("401 unauthorized")
        with pytest.raises(BackendAuthError):
            await execute_query(mock_backend, "SELECT * FROM orders", cfg)


class TestPreflightSurfacing:
    @pytest.mark.asyncio
    async def test_mcp_run_query_surfaces_blocked_warned_and_unsupported(self, tmp_path):
        cfg = Config(
            dialect="postgres",
            knowledge_dir=str(tmp_path / "k"),
            preflight=PreflightConfig(warn_bytes="500MB", block_bytes="2GB"),
        )
        mock_backend = AsyncMock(spec=ExecutionBackend)
        mock_backend.execute.return_value = BackendExecutionResult(
            columns=["order_id"], rows=[[101]], row_count=1, execution_time_ms=4
        )
        server = create_server(cfg, backend=mock_backend)

        # 1. Blocked
        mock_backend.estimate_query_cost.return_value = PreflightEstimate(
            supported=True,
            engine="bigquery",
            estimated_bytes=5_000_000_000,
            summary="BigQuery dry-run: 5 GB (5,000,000,000 bytes)",
        )
        blocked_out = _extract_mcp_text(
            await server.call_tool("run_query", {"sql": "SELECT order_id FROM orders"})
        )
        assert "Blocked by pre-flight cost guardrail" in blocked_out
        assert "Pre-flight estimate:" in blocked_out
        assert "5 GB" in blocked_out
        mock_backend.execute.assert_not_called()

        # 2. Warned
        mock_backend.estimate_query_cost.return_value = PreflightEstimate(
            supported=True,
            engine="bigquery",
            estimated_bytes=1_000_000_000,
            summary="BigQuery dry-run: 1 GB (1,000,000,000 bytes)",
        )
        warned_out = _extract_mcp_text(
            await server.call_tool("run_query", {"sql": "SELECT order_id FROM orders"})
        )
        assert "Pre-flight estimate:" in warned_out
        assert "Pre-flight warning:" in warned_out
        assert "101" in warned_out
        mock_backend.execute.assert_awaited_once()

        # 3. Unsupported diagnostic
        mock_backend.estimate_query_cost.return_value = PreflightEstimate(
            supported=False,
            engine="sqlite",
            diagnostic="SQLite EXPLAIN does not expose scanned bytes or row-count cost estimates.",
        )
        unsup_out = _extract_mcp_text(
            await server.call_tool("run_query", {"sql": "SELECT order_id FROM orders"})
        )
        assert "Pre-flight note:" in unsup_out
        assert "SQLite EXPLAIN" in unsup_out
        assert "101" in unsup_out

    def test_cli_query_surfaces_preflight_blocked_warned_and_sqlite_note(self, tmp_path):
        dsn = _make_sqlite_db(tmp_path)
        cfg_path = tmp_path / "sqlkeeper.yaml"
        cfg_path.write_text(
            yaml.safe_dump(
                {
                    "knowledge_dir": str(tmp_path / "k"),
                    "dsn": dsn,
                    "preflight": {"warn_rows": 1000, "block_rows": 10_000},
                }
            )
        )
        runner = CliRunner()

        # SQLite degrades gracefully with diagnostic note
        sqlite_res = runner.invoke(
            cli, ["--config", str(cfg_path), "query", "SELECT order_id FROM orders"]
        )
        assert sqlite_res.exit_code == 0, sqlite_res.output
        assert "Pre-flight note:" in sqlite_res.output
        assert "SQLite EXPLAIN" in sqlite_res.output

        # Mocked backend returning blocked & warned estimates
        mock_backend = AsyncMock(spec=ExecutionBackend)
        mock_backend.__aenter__.return_value = mock_backend
        mock_backend.__aexit__.return_value = False
        mock_backend.execute.return_value = BackendExecutionResult(
            columns=["order_id"], rows=[[1]], row_count=1, execution_time_ms=5
        )

        mock_backend.estimate_query_cost.return_value = PreflightEstimate(
            supported=True,
            engine="postgres",
            estimated_rows=50_000,
            summary="PostgreSQL EXPLAIN: ~50,000 rows",
        )
        with patch("sqlkeeper.backends.create_backend", return_value=mock_backend):
            blocked_res = runner.invoke(
                cli, ["--config", str(cfg_path), "query", "SELECT order_id FROM orders"]
            )
        assert blocked_res.exit_code == 1
        assert "Blocked by pre-flight cost guardrail" in blocked_res.output
        assert "50,000 rows" in blocked_res.output
        mock_backend.execute.assert_not_called()

        mock_backend.estimate_query_cost.return_value = PreflightEstimate(
            supported=True,
            engine="postgres",
            estimated_rows=5_000,
            summary="PostgreSQL EXPLAIN: ~5,000 rows",
        )
        with patch("sqlkeeper.backends.create_backend", return_value=mock_backend):
            warned_res = runner.invoke(
                cli, ["--config", str(cfg_path), "query", "SELECT order_id FROM orders"]
            )
        assert warned_res.exit_code == 0, warned_res.output
        assert "Pre-flight estimate:" in warned_res.output
        assert "Pre-flight warning:" in warned_res.output

    def test_cli_check_offline_unchanged_and_live_preflight_json_strict(self, tmp_path):
        runner = CliRunner()

        # 1. No backend configured -> 100% offline with zero behavior change
        offline_cfg = tmp_path / "offline.yaml"
        offline_cfg.write_text(
            yaml.safe_dump(
                {
                    "dialect": "postgres",
                    "knowledge_dir": str(tmp_path / "k_off"),
                    "preflight": {"warn_bytes": "500MB", "block_bytes": "2GB"},
                }
            )
        )
        off_res = runner.invoke(
            cli,
            [
                "--config",
                str(offline_cfg),
                "check",
                "SELECT * FROM sales.orders",
                "--strict",
                "--json",
            ],
        )
        assert off_res.exit_code == 0, off_res.output
        off_payload = json.loads(off_res.output)
        assert off_payload["ok"] is True
        assert off_payload["preflight"] is None

        # Explicit --preflight without backend stays offline with diagnostic note
        off_pf = runner.invoke(
            cli,
            [
                "--config",
                str(offline_cfg),
                "check",
                "SELECT * FROM sales.orders",
                "--preflight",
                "--json",
            ],
        )
        assert off_pf.exit_code == 0, off_pf.output
        off_pf_payload = json.loads(off_pf.output)
        assert off_pf_payload["preflight"]["supported"] is False
        assert "no execution backend configured" in off_pf_payload["preflight"]["diagnostic"]

        # 2. Backend configured + preflight thresholds -> warn, --strict fail, and block
        live_cfg = tmp_path / "live.yaml"
        live_cfg.write_text(
            yaml.safe_dump(
                {
                    "dialect": "postgres",
                    "dsn": "postgresql://user@localhost/db",
                    "knowledge_dir": str(tmp_path / "k_live"),
                    "preflight": {"warn_rows": 10_000, "block_rows": 100_000},
                }
            )
        )
        mock_backend = AsyncMock(spec=ExecutionBackend)
        mock_backend.__aenter__.return_value = mock_backend
        mock_backend.__aexit__.return_value = False

        # Warned: ok=True without --strict, ok=False with --strict
        mock_backend.estimate_query_cost.return_value = PreflightEstimate(
            supported=True,
            engine="postgres",
            estimated_rows=25_000,
            estimated_cost=300.0,
            summary="PostgreSQL EXPLAIN: ~25,000 rows, cost 300.00",
        )
        with patch("sqlkeeper.backends.create_backend", return_value=mock_backend):
            warn_res = runner.invoke(
                cli,
                ["--config", str(live_cfg), "check", "SELECT * FROM sales.orders", "--json"],
            )
            strict_res = runner.invoke(
                cli,
                [
                    "--config",
                    str(live_cfg),
                    "check",
                    "SELECT * FROM sales.orders",
                    "--strict",
                    "--json",
                ],
            )
        assert warn_res.exit_code == 0, warn_res.output
        warn_payload = json.loads(warn_res.output)
        assert warn_payload["ok"] is True
        assert warn_payload["preflight"]["estimated_rows"] == 25_000
        assert len(warn_payload["warnings"]) == 1
        assert len(warn_payload["preflight"]["warnings"]) == 1

        assert strict_res.exit_code == 1
        strict_payload = json.loads(strict_res.output)
        assert strict_payload["ok"] is False
        assert any("25,000" in w for w in strict_payload["warnings"])

        # Blocked: exit 1 even without --strict (human & JSON)
        mock_backend.estimate_query_cost.return_value = PreflightEstimate(
            supported=True,
            engine="postgres",
            estimated_rows=250_000,
            estimated_cost=8000.0,
            summary="PostgreSQL EXPLAIN: ~250,000 rows, cost 8,000.00",
        )
        with patch("sqlkeeper.backends.create_backend", return_value=mock_backend):
            blk_json = runner.invoke(
                cli,
                ["--config", str(live_cfg), "check", "SELECT * FROM sales.orders", "--json"],
            )
            blk_human = runner.invoke(
                cli,
                ["--config", str(live_cfg), "check", "SELECT * FROM sales.orders"],
            )
        assert blk_json.exit_code == 1
        blk_payload = json.loads(blk_json.output)
        assert blk_payload["ok"] is False
        assert "Blocked by pre-flight cost guardrail" in blk_payload["error"]
        assert blk_payload["preflight"]["estimated_rows"] == 250_000

        assert blk_human.exit_code == 1
        assert "BLOCKED:" in blk_human.output
        assert "250,000" in blk_human.output

        # 3. --preflight flag works even when preflight thresholds are not configured in YAML
        no_thresh_cfg = tmp_path / "no_thresh.yaml"
        no_thresh_cfg.write_text(
            yaml.safe_dump(
                {
                    "dsn": _make_sqlite_db(tmp_path),
                    "knowledge_dir": str(tmp_path / "k_sqlite"),
                }
            )
        )
        sqlite_pf = runner.invoke(
            cli,
            [
                "--config",
                str(no_thresh_cfg),
                "check",
                "SELECT * FROM orders",
                "--preflight",
                "--strict",
                "--json",
            ],
        )
        assert sqlite_pf.exit_code == 0, sqlite_pf.output
        sqlite_payload = json.loads(sqlite_pf.output)
        assert sqlite_payload["ok"] is True
        assert sqlite_payload["preflight"]["supported"] is False
        assert "SQLite EXPLAIN" in sqlite_payload["preflight"]["diagnostic"]


class TestPreflightReviewRegressions:
    @pytest.mark.asyncio
    async def test_direct_estimator_rejects_unvalidated_and_non_select_sql(self):
        mock_engine, mock_conn = _make_mock_sa_engine("trino", lambda _s: MagicMock())
        backend = DirectBackend(dsn="trino://user@trino.local:8080/iceberg", engine=mock_engine)

        for bad_sql in (
            "ANALYZE SELECT 1",
            "EXPLAIN ANALYZE SELECT 1",
            "DELETE FROM orders",
            "SELECT 1; DROP TABLE orders",
            "SHOW TABLES",
        ):
            est = await backend.estimate_query_cost(bad_sql)
            assert est.supported is False
            assert est.diagnostic

        mock_engine.connect.assert_not_called()
        mock_conn.execute.assert_not_called()

    def test_trino_scan_accounting_remote_source_and_scan_filter_project(self):
        cfg = Config(preflight=PreflightConfig(block_bytes="1GB"))

        # 1. TableScan (600 MB) + RemoteSource (600 MB) -> 600 MB, NOT 1.2 GB
        plan_remote = {
            "0": {
                "name": "Output",
                "estimates": [{"outputRowCount": 100.0, "outputSizeInBytes": 600_000_000.0}],
                "children": [
                    {
                        "name": "RemoteSource",
                        "estimates": [
                            {"outputRowCount": 1_000_000.0, "outputSizeInBytes": 600_000_000.0}
                        ],
                        "children": [],
                    }
                ],
            },
            "1": {
                "name": "TableScan",
                "estimates": [
                    {
                        "outputRowCount": 1_000_000.0,
                        "outputSizeInBytes": 600_000_000.0,
                        "cpuCost": 600_000_000.0,
                    }
                ],
                "children": [],
            },
        }
        est_remote = parse_trino_explain_json(plan_remote)
        assert est_remote.supported is True
        assert est_remote.estimated_bytes == 600_000_000
        _, blk_remote = evaluate_preflight_estimate(est_remote, cfg)
        assert blk_remote is None

        # 2. Combined ScanFilterProject JSON [scan=600MB, filter=500MB, project=400MB] -> 600 MB
        plan_sfp_json = {
            "0": {
                "name": "ScanFilterProject",
                "estimates": [
                    {
                        "outputRowCount": 2_000_000.0,
                        "outputSizeInBytes": 600_000_000.0,
                        "cpuCost": 600_000_000.0,
                    },
                    {
                        "outputRowCount": 1_500_000.0,
                        "outputSizeInBytes": 500_000_000.0,
                        "cpuCost": 500_000_000.0,
                    },
                    {
                        "outputRowCount": 1_000_000.0,
                        "outputSizeInBytes": 400_000_000.0,
                        "cpuCost": 400_000_000.0,
                    },
                ],
                "children": [],
            }
        }
        est_sfp_json = parse_trino_explain_json(plan_sfp_json)
        assert est_sfp_json.supported is True
        assert est_sfp_json.estimated_bytes == 600_000_000
        assert est_sfp_json.estimated_rows == 2_000_000
        _, blk_sfp_json = evaluate_preflight_estimate(est_sfp_json, cfg)
        assert blk_sfp_json is None

        # 3. Two ScanFilterProject nodes in text EXPLAIN (600 MB each) -> 1.2 GB, blocked at 1 GB
        text_two_sfp = """
Fragment 0 [SINGLE]
    - Output[id] => [id:bigint]
            Estimates: {rows: 100 (800B), cpu: 0, memory: 0B, network: 0B}
        - InnerJoin => [id:bigint]
                Estimates: {rows: 1000 (8kB), cpu: 10k, memory: 8kB, network: 0B}
            - ScanFilterProject[table = iceberg:sales.orders] => [id:bigint]
                    Estimates: {rows: 2000000 (600MB), cpu: 600M, memory: 0B, network: 0B}/{rows: 500000 (150MB), cpu: 150M, memory: 0B, network: 0B}/{rows: 500000 (150MB), cpu: 150M, memory: 0B, network: 0B}
            - ScanFilterProject[table = iceberg:sales.items] => [id:bigint]
                    Estimates: {rows: 3000000 (600MB), cpu: 600M, memory: 0B, network: 0B}
                              /{rows: 1000000 (200MB), cpu: 200M, memory: 0B, network: 0B}
"""
        est_two_sfp = parse_trino_explain_text(text_two_sfp)
        assert est_two_sfp.supported is True
        assert est_two_sfp.estimated_bytes == 1_200_000_000
        assert est_two_sfp.estimated_rows == 5_000_000
        _, blk_two_sfp = evaluate_preflight_estimate(est_two_sfp, cfg)
        assert blk_two_sfp is not None
        assert "1.2 GB" in blk_two_sfp

    def test_unknown_scan_stats_and_missing_threshold_diagnostics_across_interfaces(
        self, tmp_path
    ):
        import asyncio

        # 1. Trino plan with unknown scan stats + 100-byte Limit must NOT report 100-byte scan
        unknown_scan_with_limit = {
            "0": {
                "name": "Limit",
                "estimates": [
                    {"outputRowCount": 100.0, "outputSizeInBytes": 100.0, "cpuCost": 100.0}
                ],
                "children": [
                    {
                        "name": "TableScan",
                        "estimates": [
                            {
                                "outputRowCount": "NaN",
                                "outputSizeInBytes": "NaN",
                                "cpuCost": "NaN",
                            }
                        ],
                        "children": [],
                    }
                ],
            }
        }
        est_unk = parse_trino_explain_json(unknown_scan_with_limit)
        assert est_unk.supported is False
        assert est_unk.estimated_bytes is None
        assert est_unk.estimated_rows is None

        # 2. PostgreSQL with block_bytes configured surfaces missing-bytes diagnostic alongside summary
        pg_est = PreflightEstimate(
            supported=True,
            engine="postgres",
            estimated_rows=500,
            estimated_cost=42.5,
            summary="PostgreSQL EXPLAIN: ~500 rows, cost 42.50",
        )
        cfg = Config(
            dialect="postgres",
            dsn="postgresql://user@localhost/db",
            knowledge_dir=str(tmp_path / "k_diag"),
            preflight=PreflightConfig(block_bytes="1GB"),
        )
        mock_backend = AsyncMock(spec=ExecutionBackend)
        mock_backend.__aenter__.return_value = mock_backend
        mock_backend.__aexit__.return_value = False
        mock_backend.estimate_query_cost.side_effect = lambda _sql: PreflightEstimate(
            supported=pg_est.supported,
            engine=pg_est.engine,
            estimated_rows=pg_est.estimated_rows,
            estimated_cost=pg_est.estimated_cost,
            summary=pg_est.summary,
        )
        mock_backend.execute.return_value = BackendExecutionResult(
            columns=["id"], rows=[[1]], row_count=1, execution_time_ms=2
        )

        # MCP run_query
        server = create_server(cfg, backend=mock_backend)
        mcp_text = _extract_mcp_text(
            asyncio.run(server.call_tool("run_query", {"sql": "SELECT id FROM orders"}))
        )
        assert "Pre-flight estimate:" in mcp_text
        assert "Pre-flight note:" in mcp_text
        assert "estimated_bytes" in mcp_text

        # CLI check (human + JSON) and CLI query
        cfg_file = tmp_path / "pg_bytes.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "dialect": "postgres",
                    "dsn": "postgresql://user@localhost/db",
                    "knowledge_dir": str(tmp_path / "k_diag"),
                    "preflight": {"block_bytes": "1GB"},
                }
            )
        )
        runner = CliRunner()
        with patch("sqlkeeper.backends.create_backend", return_value=mock_backend):
            chk_human = runner.invoke(
                cli, ["--config", str(cfg_file), "check", "SELECT id FROM orders"]
            )
            chk_json = runner.invoke(
                cli, ["--config", str(cfg_file), "check", "SELECT id FROM orders", "--json"]
            )
            qry_human = runner.invoke(
                cli, ["--config", str(cfg_file), "query", "SELECT id FROM orders"]
            )
        assert chk_human.exit_code == 0, chk_human.output
        assert "Pre-flight estimate:" in chk_human.output
        assert "Pre-flight note:" in chk_human.output
        assert "estimated_bytes" in chk_human.output

        assert chk_json.exit_code == 0, chk_json.output
        chk_payload = json.loads(chk_json.output)
        assert "estimated_bytes" in chk_payload["preflight"]["diagnostic"]

        assert qry_human.exit_code == 0, qry_human.output
        assert "Pre-flight estimate:" in qry_human.output
        assert "Pre-flight note:" in qry_human.output
        assert "estimated_bytes" in qry_human.output

    @pytest.mark.asyncio
    async def test_trino_explain_timeout_cancels_and_does_not_retry(self):
        import threading

        calls: list[str] = []
        cancelled = threading.Event()

        class _SlowTrinoCursor:
            def execute(self, sql: str):
                calls.append(sql)
                cancelled.wait(timeout=2.0)
                raise RuntimeError("Query was cancelled")

            def fetchall(self):
                return []

            def cancel(self):
                cancelled.set()

            def close(self):
                pass

        from sqlalchemy.engine import Connection

        raw_conn = MagicMock()
        raw_conn.cursor.return_value = _SlowTrinoCursor()
        mock_conn = MagicMock(spec=Connection)
        mock_conn.connection = SimpleNamespace(dbapi_connection=raw_conn)
        ctx = MagicMock()
        ctx.__enter__.return_value = mock_conn
        ctx.__exit__.return_value = False
        mock_engine = MagicMock()
        mock_engine.dialect = SimpleNamespace(name="trino")
        mock_engine.connect.return_value = ctx

        backend = DirectBackend(
            dsn="trino://user@trino.local:8080/iceberg",
            engine=mock_engine,
            query_timeout_seconds=0.05,
        )
        est = await backend.estimate_query_cost("SELECT * FROM sales.orders LIMIT 10")
        assert est.supported is False
        assert "timed out" in est.diagnostic.lower()
        assert cancelled.is_set()
        assert len(calls) == 1  # Never retried plain EXPLAIN after timeout

    def test_cli_check_skips_unsupported_mcp_connect_and_preserves_json_on_bad_backend(
        self, tmp_path
    ):
        runner = CliRunner()

        # 1. Valid MCP proxy backend must NOT call connect() during check --preflight
        mcp_cfg = tmp_path / "mcp.yaml"
        mcp_cfg.write_text(
            yaml.safe_dump(
                {
                    "dialect": "postgres",
                    "knowledge_dir": str(tmp_path / "k_mcp"),
                    "backend": {"type": "mcp_proxy", "command": "nonexistent-mcp-server"},
                    "preflight": {"enabled": True},
                }
            )
        )
        with patch.object(
            McpProxyBackend,
            "connect",
            side_effect=AssertionError("connect() must not be called for unsupported backend"),
        ):
            res = runner.invoke(
                cli,
                ["--config", str(mcp_cfg), "check", "SELECT 1", "--json"],
            )
        assert res.exit_code == 0, res.output
        payload = json.loads(res.output)
        assert payload["ok"] is True
        assert payload["preflight"]["supported"] is False

        # 2. Incomplete proxy config stays inside error boundary and emits valid JSON
        bad_proxy_cfg = tmp_path / "bad_proxy.yaml"
        bad_proxy_cfg.write_text(
            yaml.safe_dump(
                {
                    "dialect": "postgres",
                    "knowledge_dir": str(tmp_path / "k_bad_proxy"),
                    "backend": {"type": "mcp_proxy"},
                    "preflight": {"enabled": True},
                }
            )
        )
        bad_res = runner.invoke(
            cli,
            ["--config", str(bad_proxy_cfg), "check", "SELECT 1", "--json"],
        )
        assert bad_res.exit_code == 0, bad_res.output
        bad_payload = json.loads(bad_res.output)
        assert bad_payload["ok"] is True
        assert bad_payload["preflight"]["supported"] is False
        assert "Pre-flight estimation failed" in bad_payload["preflight"]["diagnostic"]

    def test_auth_classification_ignores_sql_text_and_cli_query_handles_auth_error(
        self, tmp_path
    ):
        from sqlalchemy.exc import ProgrammingError

        from sqlkeeper.backends.direct import _is_auth_failure

        # Ordinary planner error whose SQL contains `SELECT 401` must NOT become BackendAuthError
        planner_err = ProgrammingError(
            "EXPLAIN (FORMAT JSON) SELECT 401 FROM missing_table",
            {},
            RuntimeError('relation "missing_table" does not exist'),
        )
        assert _is_auth_failure(planner_err) is False

        # Structured pgcode 28P01 IS classified as auth failure
        pg_auth_orig = RuntimeError("fatal error")
        pg_auth_orig.pgcode = "28P01"  # type: ignore[attr-defined]
        pg_auth_err = ProgrammingError("SELECT 1", {}, pg_auth_orig)
        assert _is_auth_failure(pg_auth_err) is True

        # sqlkeeper query handles BackendAuthError cleanly with exit 1 (no traceback)
        cfg_file = tmp_path / "q_auth.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "dialect": "postgres",
                    "dsn": "postgresql://user@localhost/db",
                    "knowledge_dir": str(tmp_path / "k_qauth"),
                    "preflight": {"block_rows": 1000},
                }
            )
        )
        mock_backend = AsyncMock(spec=ExecutionBackend)
        mock_backend.__aenter__.return_value = mock_backend
        mock_backend.__aexit__.return_value = False
        mock_backend.estimate_query_cost.side_effect = BackendAuthError("401 Unauthorized")

        runner = CliRunner()
        with patch("sqlkeeper.backends.create_backend", return_value=mock_backend):
            res = runner.invoke(cli, ["--config", str(cfg_file), "query", "SELECT 1"])
        assert res.exit_code == 1
        assert "Authentication Error:" in res.output
        assert res.exception is None or isinstance(res.exception, SystemExit)

    def test_yaml_preflight_aliases_normalized_before_env_and_duplicates_rejected(
        self, tmp_path, monkeypatch
    ):
        # 1. Duplicate canonical aliases in YAML are rejected
        dup_yaml = tmp_path / "dup.yaml"
        dup_yaml.write_text(
            yaml.safe_dump(
                {
                    "preflight": {
                        "block_bytes": "10GB",
                        "max_estimated_bytes_block": "20GB",
                    }
                }
            )
        )
        with pytest.raises(ValueError, match="Duplicate preflight config setting"):
            load_config(str(dup_yaml))

        # 2. Single YAML alias is cleanly overridden by env var
        alias_yaml = tmp_path / "alias.yaml"
        alias_yaml.write_text(
            yaml.safe_dump(
                {
                    "preflight": {
                        "max_estimated_bytes_block": "20GB",
                    }
                }
            )
        )
        monkeypatch.setenv("SQLKEEPER_MAX_ESTIMATED_BYTES_BLOCK", "2GB")
        cfg = load_config(str(alias_yaml))
        assert cfg.preflight.block_bytes == 2_000_000_000

        # 3. Repeated identical YAML keys (e.g. duplicate block_rows) are rejected at parse time
        # without echoing arbitrary key text (which could reference a credential via alias)
        repeated_yaml = tmp_path / "repeated.yaml"
        secret_marker = "SUPER_SECRET_SYNTHETIC_TOKEN_9876"
        repeated_yaml.write_text(
            f"x_anchor: &sec {secret_marker}\n"
            "preflight:\n"
            "  *sec: 1\n"
            "  *sec: 2\n"
        )
        with pytest.raises(ValueError, match="Duplicate YAML key") as exc_info:
            load_config(str(repeated_yaml))
        assert secret_marker not in str(exc_info.value)

        # 4. Valid YAML merge keys (`<<`) continue to load cleanly
        merge_yaml = tmp_path / "merge.yaml"
        merge_yaml.write_text(
            "backend:\n"
            "  type: direct\n"
            "  dsn: trino://user@trino.local:8443/iceberg\n"
            "  connect_args:\n"
            "    <<: {http_scheme: https, verify: true}\n"
            "    verify: false\n"
        )
        merged_cfg = load_config(str(merge_yaml))
        assert merged_cfg.backend.connect_args == {"http_scheme": "https", "verify": False}

        # 5. Duplicate keys inside a YAML merge source (`<<: {enabled: true, enabled: false}`)
        # and inside sequence merge sources are rejected
        dup_merge_yaml = tmp_path / "dup_merge.yaml"
        dup_merge_yaml.write_text(
            "preflight:\n"
            "  <<: {enabled: true, enabled: false}\n"
            "  block_rows: 10\n"
        )
        with pytest.raises(ValueError, match="Duplicate YAML key"):
            load_config(str(dup_merge_yaml))

        dup_seq_merge_yaml = tmp_path / "dup_seq_merge.yaml"
        dup_seq_merge_yaml.write_text(
            "preflight:\n"
            "  <<: [{warn_rows: 5}, {block_rows: 10, block_rows: 500}]\n"
        )
        with pytest.raises(ValueError, match="Duplicate YAML key"):
            load_config(str(dup_seq_merge_yaml))

        # 6. Repeated `<<` merge directives in the same mapping are rejected
        dup_merge_key_yaml = tmp_path / "dup_merge_key.yaml"
        dup_merge_key_yaml.write_text(
            "preflight:\n"
            "  <<: {enabled: true}\n"
            "  <<: {enabled: false}\n"
            "  block_rows: 10\n"
        )
        with pytest.raises(ValueError, match="Duplicate YAML key"):
            load_config(str(dup_merge_key_yaml))

        # 7. Reused anchor with legitimate merge override loads cleanly
        reused_anchor_yaml = tmp_path / "reused_anchor.yaml"
        reused_anchor_yaml.write_text(
            "<<: {preflight: &policy {<<: {enabled: false}, enabled: true}}\n"
            "preflight:\n"
            "  <<: *policy\n"
            "  block_rows: 10\n"
        )
        reused_cfg = load_config(str(reused_anchor_yaml))
        assert reused_cfg.preflight.enabled is True
        assert reused_cfg.preflight.block_rows == 10

    @pytest.mark.asyncio
    async def test_trino_http_401_403_errors_propagate_auth_and_block_execution(self, tmp_path):
        from sqlalchemy.exc import OperationalError

        class HttpError(Exception):
            pass

        for code, msg in (
            (401, "error 401"),
            (403, "error 403"),
            (401, "error 401: Session timed out"),
            (403, "error 403: Session timed out"),
        ):
            def _raise_http_err(_stmt, _msg=msg):
                raise OperationalError(
                    "EXPLAIN (FORMAT JSON) SELECT 1", {}, HttpError(_msg)
                )

            mock_engine, _ = _make_mock_sa_engine("trino", _raise_http_err)
            backend = DirectBackend(
                dsn="trino://user@trino.local:8080/iceberg",
                engine=mock_engine,
                query_timeout_seconds=1.0,
            )
            with pytest.raises(BackendAuthError):
                await backend.estimate_query_cost("SELECT 1")

            cfg = Config(
                dialect="trino",
                dsn="trino://user@trino.local:8080/iceberg",
                preflight=PreflightConfig(block_bytes="1GB"),
            )
            with (
                patch.object(
                    backend,
                    "execute",
                    side_effect=AssertionError("execute() must not run after auth error"),
                ),
                pytest.raises(BackendAuthError),
            ):
                await execute_query(backend, "SELECT 1", cfg)

    @pytest.mark.asyncio
    async def test_trino_delayed_checkout_and_initial_request_bounded_and_read_timeout_no_retry(
        self,
    ):
        import asyncio
        import time

        from sqlalchemy.engine import Connection

        # 0. Slow connection checkout must be bounded and must NOT submit EXPLAIN after deadline
        explain_submitted_after_checkout: list[str] = []

        def _slow_connect():
            time.sleep(0.30)
            mock_conn = MagicMock()
            mock_conn.execute.side_effect = lambda stmt: explain_submitted_after_checkout.append(
                str(stmt)
            )
            ctx_slow = MagicMock()
            ctx_slow.__enter__.return_value = mock_conn
            ctx_slow.__exit__.return_value = False
            return ctx_slow

        slow_engine = MagicMock()
        slow_engine.dialect = SimpleNamespace(name="trino")
        slow_engine.connect.side_effect = _slow_connect
        slow_backend = DirectBackend(
            dsn="trino://user@trino.local:8080/iceberg",
            engine=slow_engine,
            query_timeout_seconds=0.06,
        )
        t_checkout = time.monotonic()
        est_checkout = await slow_backend.estimate_query_cost("SELECT 1")
        elapsed_checkout = time.monotonic() - t_checkout
        assert est_checkout.supported is False
        assert "timed out" in est_checkout.diagnostic.lower()
        assert elapsed_checkout < 0.25, f"Expected bounded checkout (~0.06s), took {elapsed_checkout:.3f}s"
        await asyncio.sleep(0.32)
        assert explain_submitted_after_checkout == []

        # 0b. Boundary checkout equal to the deadline must also never submit EXPLAIN
        boundary_submitted: list[str] = []

        def _boundary_connect():
            time.sleep(0.055)
            mock_conn_b = MagicMock()
            mock_conn_b.execute.side_effect = lambda stmt: boundary_submitted.append(str(stmt))
            ctx_b = MagicMock()
            ctx_b.__enter__.return_value = mock_conn_b
            ctx_b.__exit__.return_value = False
            return ctx_b

        boundary_engine = MagicMock()
        boundary_engine.dialect = SimpleNamespace(name="trino")
        boundary_engine.connect.side_effect = _boundary_connect
        boundary_backend = DirectBackend(
            dsn="trino://user@trino.local:8080/iceberg",
            engine=boundary_engine,
            query_timeout_seconds=0.05,
        )
        est_boundary = await boundary_backend.estimate_query_cost("SELECT 1")
        assert est_boundary.supported is False
        assert "timed out" in est_boundary.diagnostic.lower()
        await asyncio.sleep(0.08)
        assert boundary_submitted == []

        # 1. Delayed initial HTTP response that ignores cancel() must still return near deadline
        calls_delayed: list[str] = []

        class _BlockingInitialCursor:
            def execute(self, sql: str):
                calls_delayed.append(sql)
                time.sleep(0.35)

            def fetchall(self):
                return []

            def cancel(self):
                # Simulates Trino cancel() having no queryId yet while initial HTTP POST blocks
                pass

            def close(self):
                pass

        raw_conn = MagicMock()
        raw_conn.cursor.return_value = _BlockingInitialCursor()
        mock_conn = MagicMock(spec=Connection)
        mock_conn.connection = SimpleNamespace(dbapi_connection=raw_conn)
        ctx = MagicMock()
        ctx.__enter__.return_value = mock_conn
        ctx.__exit__.return_value = False
        mock_engine = MagicMock()
        mock_engine.dialect = SimpleNamespace(name="trino")
        mock_engine.connect.return_value = ctx

        backend = DirectBackend(
            dsn="trino://user@trino.local:8080/iceberg",
            engine=mock_engine,
            query_timeout_seconds=0.05,
        )
        t0 = time.monotonic()
        est = await backend.estimate_query_cost("SELECT 1")
        elapsed = time.monotonic() - t0
        assert est.supported is False
        assert "timed out" in est.diagnostic.lower()
        assert elapsed < 0.25, f"Expected bounded deadline (~0.05s), took {elapsed:.3f}s"
        assert len(calls_delayed) == 1

        # 2. Transport ReadTimeout on FORMAT JSON must NOT retry plain EXPLAIN
        class ReadTimeout(Exception):
            pass

        seen_rt: list[str] = []

        def _raise_read_timeout(stmt):
            seen_rt.append(str(stmt))
            raise ReadTimeout("HTTPSConnectionPool(host='trino.local'): Read timed out.")

        rt_engine, _ = _make_mock_sa_engine("trino", _raise_read_timeout)
        rt_backend = DirectBackend(
            dsn="trino://user@trino.local:8080/iceberg",
            engine=rt_engine,
        )
        est_rt = await rt_backend.estimate_query_cost("SELECT 1")
        assert est_rt.supported is False
        assert "timed out" in est_rt.diagnostic.lower()
        assert len(seen_rt) == 1
