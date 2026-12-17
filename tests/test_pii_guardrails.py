"""Comprehensive tests for Issue #17: opt-in PII / restricted-column guardrails and redaction."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
import yaml
from click.testing import CliRunner
from loguru import logger

from sqlkeeper.assumptions import TableRule, extract_assumptions
from sqlkeeper.backends.base import (
    BackendAuthError,
    BackendError,
    BackendExecutionResult,
    ExecutionBackend,
    PreflightEstimate,
)
from sqlkeeper.backends.direct import DirectBackend, _is_auth_failure
from sqlkeeper.backends.mcp_proxy import _parse_execution_result
from sqlkeeper.cli import cli
from sqlkeeper.config import Config, PiiConfig, PreflightConfig, load_config
from sqlkeeper.executor import check_query, execute_query, run_preflight_check
from sqlkeeper.knowledge.store import KnowledgeStore
from sqlkeeper.knowledge.validator import validate_all_async
from sqlkeeper.mcp_server import create_server
from sqlkeeper.pii import analyze_sql_pii, apply_redaction


def _make_pii_sqlite_db(tmp_path) -> str:
    db_path = tmp_path / "pii_demo.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            name TEXT,
            email TEXT,
            ssn TEXT,
            phone TEXT
        );
        INSERT INTO users VALUES
            (1, 'Alice', 'alice@example.com', '123-45-6789', '555-0100'),
            (2, 'Bob', NULL, '987-65-4321', NULL);

        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            user_id INTEGER,
            amount REAL
        );
        INSERT INTO orders VALUES
            (10, 1, 49.99),
            (20, 2, 120.00);

        CREATE TABLE public_tbl (
            id INTEGER PRIMARY KEY,
            other TEXT
        );
        INSERT INTO public_tbl VALUES
            (100, 'public-note');
        """
    )
    conn.commit()
    conn.close()
    return f"sqlite:///{db_path}"


class _RawTextBackend(ExecutionBackend):
    """Minimal backend simulating an McpProxyBackend returning unstructured raw_text."""

    def __init__(self, raw_text: str) -> None:
        self._raw_text = raw_text
        self.execute_calls = 0

    async def execute(self, sql: str, max_rows: int = 100) -> BackendExecutionResult:
        self.execute_calls += 1
        return BackendExecutionResult(
            columns=[],
            rows=[],
            row_count=0,
            raw_text=self._raw_text,
            execution_time_ms=5,
        )

    async def list_tables(self, schema=None):
        return []

    async def discover_tables(self, keywords, limit: int = 20):
        return []

    async def get_table_schema(self, table_name: str):
        return None

    async def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# 1. Config & Environment Variables
# ---------------------------------------------------------------------------


class TestPiiConfig:
    def test_defaults_strictly_opt_in_disabled(self):
        cfg = Config()
        assert cfg.pii.enabled is False
        assert cfg.pii.enforcement == "warn"
        assert cfg.pii.redaction == "none"
        assert cfg.pii.restricted_columns == {}
        assert cfg.pii.redact_placeholder == "[REDACTED]"

    def test_yaml_list_and_mapping_and_aliases(self, tmp_path, monkeypatch):
        for var in (
            "SQLKEEPER_PII_ENABLED",
            "SQLKEEPER_PII_ENFORCEMENT",
            "SQLKEEPER_PII_REDACTION",
            "SQLKEEPER_PII_RESTRICTED_COLUMNS",
        ):
            monkeypatch.delenv(var, raising=False)

        # List syntax under pii:
        p1 = tmp_path / "list.yaml"
        p1.write_text(
            yaml.safe_dump(
                {
                    "pii": {
                        "restricted_columns": ["ssn", "email", "SSN"],
                        "enforcement": "block",
                        "redaction": "redact",
                        "redact_placeholder": "***",
                    }
                }
            )
        )
        cfg1 = load_config(str(p1))
        assert cfg1.pii.enabled is True
        assert cfg1.pii.enforcement == "block"
        assert cfg1.pii.redaction == "redact"
        assert cfg1.pii.redact_placeholder == "***"
        assert cfg1.pii.restricted_columns == {"*": ["ssn", "email"]}

        # Mapping syntax + pii_guardrails & pii_columns aliases
        p2 = tmp_path / "map.yaml"
        p2.write_text(
            yaml.safe_dump(
                {
                    "pii_guardrails": {
                        "pii_columns": {
                            "users": ["email", "phone"],
                            "*": ["ssn"],
                        },
                        "redaction": "hash",
                    }
                }
            )
        )
        cfg2 = load_config(str(p2))
        assert cfg2.pii.enabled is True
        assert cfg2.pii.enforcement == "warn"
        assert cfg2.pii.redaction == "hash"
        assert cfg2.pii.restricted_columns == {
            "users": ["email", "phone"],
            "*": ["ssn"],
        }

    def test_yaml_explicit_warn_auto_enables_unless_enabled_false(self, tmp_path, monkeypatch):
        for var in (
            "SQLKEEPER_PII_ENABLED",
            "SQLKEEPER_PII_ENFORCEMENT",
            "SQLKEEPER_PII_REDACTION",
            "SQLKEEPER_PII_RESTRICTED_COLUMNS",
        ):
            monkeypatch.delenv(var, raising=False)

        # Explicit pii setting with default value still opts in
        p_on = tmp_path / "on.yaml"
        p_on.write_text(yaml.safe_dump({"pii": {"enforcement": "warn"}}))
        assert load_config(str(p_on)).pii.enabled is True

        # Explicit enabled: false keeps it off even when restricted_columns is listed
        p_off = tmp_path / "off.yaml"
        p_off.write_text(
            yaml.safe_dump({"pii": {"enabled": False, "restricted_columns": ["email"]}})
        )
        cfg_off = load_config(str(p_off))
        assert cfg_off.pii.enabled is False
        assert cfg_off.pii.restricted_columns == {"*": ["email"]}

        # Empty pii: {} stays disabled
        p_empty = tmp_path / "empty.yaml"
        p_empty.write_text("pii: {}\n")
        assert load_config(str(p_empty)).pii.enabled is False

    @pytest.mark.parametrize(
        "yaml_content",
        [
            "pii:\n  unknown_option: true\n",
            "pii:\n  hash_salt: my-secret-salt\n",
            "pii:\n  pii_hash_salt: my-secret-salt\n",
            "pii:\n  salt: my-secret-salt\n",
            "pii:\n  restricted_columns: [ssn]\n  pii_columns: [email]\n",
            "pii:\n  enforcement: warn\npii_guardrails:\n  enforcement: block\n",
            "pii:\n  restricted_columns: [ssn]\npii_guardrails:\n  pii_columns: [email]\n",
            "pii: false\n",
            "pii: 0\n",
            "pii: []\n",
            "pii:\n  enforcement: deny\n",
            "pii:\n  enforcement: ''\n",
            "pii:\n  enforcement: false\n",
            "pii:\n  enforcement: 0\n",
            "pii:\n  enforcement: []\n",
            "pii:\n  redaction: mask\n",
            "pii:\n  redaction: ''\n",
            "pii:\n  redaction: false\n",
            "pii:\n  redaction: 0\n",
            "pii:\n  redact_placeholder: ''\n",
            "pii:\n  redact_placeholder: false\n",
            "pii:\n  redact_placeholder: 0\n",
            "pii:\n  enabled: 0\n",
            "pii:\n  enabled: 1\n",
            "pii:\n  enabled: ''\n",
            "pii:\n  enabled: []\n",
            "pii:\n  restricted_columns: false\n",
            "pii:\n  restricted_columns: 0\n",
            "pii:\n  restricted_columns: ''\n",
            "pii:\n  restricted_columns: [0]\n",
            "pii:\n  restricted_columns: [false]\n",
            "pii:\n  restricted_columns: ['']\n",
            "pii:\n  restricted_columns:\n    users: false\n",
            "pii:\n  restricted_columns:\n    users: 0\n",
            "pii:\n  restricted_columns:\n    0: [email]\n",
        ],
    )
    def test_yaml_rejects_invalid_keys_duplicates_secrets_and_types(
        self, tmp_path, yaml_content
    ):
        cfg_file = tmp_path / "bad.yaml"
        cfg_file.write_text(yaml_content)
        with pytest.raises((ValueError, TypeError)):
            load_config(str(cfg_file))

    def test_env_vars_configure_and_override_yaml(self, tmp_path, monkeypatch):
        cfg_file = tmp_path / "sqlkeeper.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "pii": {
                        "enforcement": "warn",
                        "redaction": "none",
                        "restricted_columns": {
                            "users": ["phone"],
                            "*": ["old_global"],
                        },
                    }
                }
            )
        )
        monkeypatch.setenv("SQLKEEPER_PII_ENABLED", "true")
        monkeypatch.setenv("SQLKEEPER_PII_ENFORCEMENT", "block")
        monkeypatch.setenv("SQLKEEPER_PII_REDACTION", "hash")
        monkeypatch.setenv("SQLKEEPER_PII_RESTRICTED_COLUMNS", "ssn, email")

        cfg = load_config(str(cfg_file))
        assert cfg.pii.enabled is True
        assert cfg.pii.enforcement == "block"
        assert cfg.pii.redaction == "hash"
        assert cfg.pii.restricted_columns == {
            "users": ["phone"],
            "*": ["ssn", "email"],
        }

        # Env SQLKEEPER_PII_ENABLED=false disables YAML-enabled config
        monkeypatch.setenv("SQLKEEPER_PII_ENABLED", "false")
        cfg_disabled = load_config(str(cfg_file))
        assert cfg_disabled.pii.enabled is False


# ---------------------------------------------------------------------------
# 2. Strictly Opt-In Default-Off + Knowledge Frontmatter
# ---------------------------------------------------------------------------


class TestPiiKnowledgeFrontmatterAndOptIn:
    @pytest.mark.asyncio
    async def test_frontmatter_alone_does_not_activate_without_opt_in(self, tmp_path):
        kdir = tmp_path / ".sqlkeeper"
        store = KnowledgeStore(str(kdir))
        store.save_active(
            "gotcha",
            "identity",
            "Users PII",
            "Users table contains sensitive PII columns.",
            tables=["users"],
            restricted_columns=["email", "ssn"],
        )

        # Default Config has pii.enabled=False -> NO violations and NO redaction
        default_cfg = Config(dialect="sqlite", knowledge_dir=str(kdir))
        assert default_cfg.pii.enabled is False

        rules = store.get_table_rules()
        assert len(rules) == 1
        assert rules[0].restricted_columns == ["email", "ssn"]

        checked = check_query("SELECT id, email, ssn FROM users", default_cfg, table_rules=rules)
        assert checked.error is None
        assert checked.pii_violations == []
        assert checked.assumptions is not None
        assert checked.assumptions.pii_violations == []
        assert checked.assumptions.warnings == []

        dsn = _make_pii_sqlite_db(tmp_path)
        backend = DirectBackend(dsn=dsn)
        async with backend:
            res = await execute_query(
                backend, "SELECT id, email FROM users WHERE id = 1", default_cfg, table_rules=rules
            )
        assert res.error is None
        assert res.rows == [[1, "alice@example.com"]]
        assert res.redacted_columns == []

        # Explicitly opting in activates the .sqlkeeper/ frontmatter rules
        opted_in_cfg = Config(
            dialect="sqlite",
            knowledge_dir=str(kdir),
            pii=PiiConfig(enabled=True, enforcement="warn"),
        )
        checked_on = check_query(
            "SELECT id, email, ssn FROM users", opted_in_cfg, table_rules=rules
        )
        assert checked_on.error is None
        assert len(checked_on.pii_violations) == 2
        assert {v.column for v in checked_on.pii_violations} == {"email", "ssn"}

    def test_frontmatter_lifecycle_aliases_and_scoping(self, tmp_path):
        kdir = tmp_path / ".sqlkeeper"
        store = KnowledgeStore(str(kdir))

        # Entry-level restricted_columns rejected on multi-table entries
        with pytest.raises(ValueError, match="table_rules"):
            store.save_active(
                "gotcha",
                "identity",
                "Multi Table Fail",
                "Cannot scope entry-level restricted_columns to multiple tables.",
                tables=["users", "orders"],
                restricted_columns=["email"],
            )

        with pytest.raises(ValueError, match="table_rules"):
            store.propose(
                "gotcha",
                "identity",
                "Multi Table Propose Fail",
                "Same rule for propose.",
                tables=["users", "orders"],
                restricted_columns=["email"],
            )

        # Single-table propose -> approve -> update_entry -> deprecate preserves restricted_columns
        staged = store.propose(
            "gotcha",
            "identity",
            "Customer Contact PII",
            "Original body.",
            tables=["public.users"],
            restricted_columns=["email", "phone"],
        )
        assert store.get_table_rules() == []  # staged not active yet

        approved = store.approve(staged)
        rules = store.get_table_rules()
        assert len(rules) == 1
        assert rules[0].table == "public.users"
        assert rules[0].restricted_columns == ["email", "phone"]

        store.update_entry("Customer Contact PII", "Updated body.")
        assert store.get_table_rules()[0].restricted_columns == ["email", "phone"]

        # Per-table table_rules with pii_columns alias normalized to restricted_columns
        store.save_active(
            "domain_catalog",
            "commerce",
            "Commerce Catalog",
            "Catalog with mixed rules.",
            tables=["public.orders", "public.customers"],
            table_rules={
                "public.orders": {"partition_by": ["order_date"]},
                "public.customers": {"pii_columns": ["ssn", "dob"]},
            },
        )
        rules_by_table = {r.table: r for r in store.get_table_rules()}
        assert rules_by_table["public.customers"].restricted_columns == ["ssn", "dob"]
        assert rules_by_table["public.orders"].partition_by == ["order_date"]
        assert rules_by_table["public.orders"].restricted_columns == []

        # Deprecate removes the first entry's rules while preserving metadata on disk
        dep_path = store.deprecate("Customer Contact PII")
        assert "restricted_columns" in Path(dep_path).read_text(encoding="utf-8")
        assert "public.users" not in {r.table for r in store.get_table_rules()}

        # Hand-written entry with frontmatter `pii_columns:` alias works seamlessly
        manual = kdir / "domains" / "identity" / "manual_pii.md"
        manual.parent.mkdir(parents=True, exist_ok=True)
        manual.write_text(
            "---\n"
            "type: gotcha\n"
            "domain: identity\n"
            "status: active\n"
            "tables:\n"
            "  - employees\n"
            "pii_columns:\n"
            "  - tax_id\n"
            "---\n"
            "# Manual PII\n\nEmployee tax_id is PII.\n"
        )
        active_rules = {r.table: r for r in store.get_table_rules()}
        assert active_rules["employees"].restricted_columns == ["tax_id"]
        assert approved

    @pytest.mark.asyncio
    async def test_knowledge_validator_checks_restricted_columns(self, tmp_path):
        kdir = tmp_path / ".sqlkeeper"
        store = KnowledgeStore(str(kdir))
        store.save_active(
            "domain_catalog",
            "identity",
            "Identity Catalog",
            "### `users`\n\n| Column | Type |\n|---|---|\n| id | INT |\n| email | TEXT |\n",
            tables=["users"],
            columns={"users": ["id", "email"]},
        )
        store.save_active(
            "gotcha",
            "identity",
            "Bad Restricted Column",
            "References a missing column.",
            tables=["users"],
            restricted_columns=["nonexistent_ssn"],
        )
        report = await validate_all_async(store, backend=None, dialect="sqlite")
        assert report.broken >= 1
        assert any("nonexistent_ssn" in issue.issue for issue in report.issues)

    def test_table_rule_backward_compatible_default(self):
        rule = TableRule(table="orders", partition_by=["dt"], required_filters=["tenant_id"])
        assert rule.restricted_columns == []


# ---------------------------------------------------------------------------
# 3. AST Detection & Lineage
# ---------------------------------------------------------------------------


class TestPiiAstDetection:
    def _cfg(self, restricted: dict[str, list[str]] | None = None, **kwargs) -> PiiConfig:
        return PiiConfig(
            enabled=True,
            restricted_columns=restricted or {"users": ["email", "ssn"]},
            **kwargs,
        )

    def test_direct_unqualified_qualified_aliased_and_expressions(self):
        cfg = self._cfg({"users": ["email", "ssn", "phone"]})

        # Unqualified
        a1 = analyze_sql_pii("SELECT id, email FROM users", pii_config=cfg)
        assert len(a1.violations) == 1
        assert a1.violations[0].table == "users"
        assert a1.violations[0].column == "email"
        assert a1.violations[0].output_column == "email"
        assert a1.violations[0].match_type == "direct"
        assert a1.redacted_output_indices == {1}

        # Qualified + alias
        a2 = analyze_sql_pii("SELECT u.id, u.email AS contact FROM users u", pii_config=cfg)
        assert len(a2.violations) == 1
        v = a2.violations[0]
        assert v.table == "users"
        assert v.alias == "u"
        assert v.column == "email"
        assert v.output_column == "contact"
        assert v.match_type == "direct"
        assert a2.redacted_output_indices == {1}
        assert "contact" in a2.redacted_output_names

        # Expressions: LOWER, CASE, COALESCE, unaliased
        a3 = analyze_sql_pii(
            "SELECT LOWER(u.email) AS e, "
            "CASE WHEN u.ssn IS NOT NULL THEN u.ssn ELSE 'x' END AS s, "
            "COALESCE(u.email, u.phone) AS c, "
            "UPPER(u.phone) "
            "FROM users u",
            pii_config=cfg,
        )
        assert a3.redacted_output_indices == {0, 1, 2, 3}
        assert {"e", "s", "c"}.issubset(a3.redacted_output_names)
        assert {v.column for v in a3.violations} == {"email", "ssn", "phone"}

        # Scalar subquery in projection
        a4 = analyze_sql_pii(
            "SELECT o.id, (SELECT u.email FROM users u WHERE u.id = o.user_id) AS buyer_email "
            "FROM orders o",
            pii_config=cfg,
        )
        assert len(a4.violations) == 1
        assert a4.violations[0].table == "users"
        assert a4.violations[0].column == "email"
        assert a4.violations[0].output_column == "buyer_email"
        assert a4.redacted_output_indices == {1}

        # Correlated FROM-less scalar subquery
        a5 = analyze_sql_pii("SELECT (SELECT u.email) AS e FROM users u", pii_config=cfg)
        assert len(a5.violations) == 1
        assert a5.violations[0].column == "email"
        assert a5.redacted_output_indices == {0}

    def test_clean_queries_not_flagged(self):
        cfg = self._cfg({"users": ["email", "ssn"]})

        for sql in [
            "SELECT id, name FROM users",
            "SELECT COUNT(*) FROM users",
            "SELECT id FROM users WHERE email = 'alice@example.com'",
            "WITH unused AS (SELECT email FROM users) SELECT id FROM orders",
            "WITH c AS (SELECT * FROM users) SELECT id FROM c",
            "WITH c AS (SELECT email FROM users) SELECT COUNT(*) FROM c",
            "SELECT d.id FROM (SELECT * FROM users) d",
            "SELECT o.id, o.amount FROM orders o JOIN users u ON o.user_id = u.id",
            "SELECT o.* FROM orders o JOIN users u ON o.user_id = u.id",
        ]:
            analysis = analyze_sql_pii(sql, pii_config=cfg)
            assert analysis.violations == [], f"Expected clean for: {sql}"

    def test_wildcards_and_exclude_except_replace_rename(self):
        cfg = self._cfg({"users": ["email", "ssn"]})

        # Plain SELECT *
        a_star = analyze_sql_pii("SELECT * FROM users", pii_config=cfg)
        assert len(a_star.violations) == 1
        assert a_star.violations[0].match_type == "wildcard"
        assert a_star.violations[0].table == "users"
        assert "email" in a_star.violations[0].column
        assert "ssn" in a_star.violations[0].column
        assert a_star.has_wildcard_exposure is True

        # Qualified u.*
        a_qual = analyze_sql_pii("SELECT u.* FROM users u", pii_config=cfg)
        assert len(a_qual.violations) == 1
        assert a_qual.violations[0].match_type == "wildcard"
        assert a_qual.violations[0].alias == "u"

        # Partial EXCLUDE only clears excluded column; still flags ssn!
        a_partial = analyze_sql_pii(
            "SELECT * EXCLUDE (email) FROM users", pii_config=cfg, dialect="duckdb"
        )
        assert len(a_partial.violations) == 1
        assert a_partial.violations[0].match_type == "wildcard"
        assert a_partial.violations[0].column == "ssn"

        # Full EXCLUDE (DuckDB) -> CLEAN!
        a_duck = analyze_sql_pii(
            "SELECT * EXCLUDE (email, ssn) FROM users", pii_config=cfg, dialect="duckdb"
        )
        assert a_duck.violations == []

        # Full EXCEPT (BigQuery) -> CLEAN!
        a_bq = analyze_sql_pii(
            "SELECT * EXCEPT (email, ssn) FROM users", pii_config=cfg, dialect="bigquery"
        )
        assert a_bq.violations == []

        # Qualified EXCLUDE (Snowflake) -> CLEAN!
        a_sf = analyze_sql_pii(
            "SELECT u.* EXCLUDE (email, ssn) FROM users u",
            pii_config=cfg,
            dialect="snowflake",
        )
        assert a_sf.violations == []

        # REPLACE with safe literals -> CLEAN!
        a_rep_safe = analyze_sql_pii(
            "SELECT * REPLACE ('redacted' AS email, 'redacted' AS ssn) FROM users",
            pii_config=cfg,
            dialect="duckdb",
        )
        assert a_rep_safe.violations == []

        # REPLACE that still uses restricted column -> flagged!
        a_rep_leak = analyze_sql_pii(
            "SELECT * REPLACE (LOWER(email) AS email, 'x' AS ssn) FROM users",
            pii_config=cfg,
            dialect="duckdb",
        )
        assert len(a_rep_leak.violations) == 1
        assert a_rep_leak.violations[0].match_type == "direct"
        assert a_rep_leak.violations[0].column == "email"
        assert "email" in a_rep_leak.redacted_output_names

        # RENAME tracks renamed output column name
        a_rename = analyze_sql_pii(
            "SELECT * RENAME (email AS contact) FROM users",
            pii_config=cfg,
            dialect="duckdb",
        )
        assert len(a_rename.violations) == 1
        assert "contact" in a_rename.redacted_output_names

    def test_cte_derived_table_and_set_operation_lineage(self):
        cfg = self._cfg({"users": ["email", "ssn"]})

        # CTE star -> select restricted column
        a1 = analyze_sql_pii(
            "WITH c AS (SELECT * FROM users) SELECT email FROM c", pii_config=cfg
        )
        assert len(a1.violations) == 1
        assert a1.violations[0].match_type == "direct"
        assert a1.violations[0].table == "users"
        assert a1.violations[0].column == "email"
        assert a1.redacted_output_indices == {0}

        # CTE star -> select *
        a2 = analyze_sql_pii(
            "WITH c AS (SELECT * FROM users) SELECT * FROM c", pii_config=cfg
        )
        assert len(a2.violations) == 1
        assert a2.violations[0].match_type == "wildcard"

        # CTE star -> outer EXCLUDE all restricted cols -> CLEAN
        a2_clean = analyze_sql_pii(
            "WITH c AS (SELECT * FROM users) SELECT * EXCLUDE (email, ssn) FROM c",
            pii_config=cfg,
            dialect="duckdb",
        )
        assert a2_clean.violations == []

        # CTE alias -> select alias -> flagged AND tracked for redaction
        a3 = analyze_sql_pii(
            "WITH c AS (SELECT u.email AS contact FROM users u) SELECT contact FROM c",
            pii_config=cfg,
        )
        assert len(a3.violations) == 1
        assert a3.violations[0].table == "users"
        assert a3.violations[0].column == "email"
        assert a3.violations[0].output_column == "contact"
        assert a3.redacted_output_indices == {0}
        assert "contact" in a3.redacted_output_names

        # CTE with explicit column list
        a4 = analyze_sql_pii(
            "WITH c(uid, contact) AS (SELECT id, email FROM users) SELECT contact FROM c",
            pii_config=cfg,
        )
        assert len(a4.violations) == 1
        assert a4.violations[0].column == "email"
        assert a4.violations[0].output_column == "contact"
        assert a4.redacted_output_indices == {0}

        # Derived table alias
        a5 = analyze_sql_pii(
            "SELECT d.contact FROM (SELECT u.email AS contact FROM users u) d",
            pii_config=cfg,
        )
        assert len(a5.violations) == 1
        assert a5.violations[0].column == "email"
        assert a5.violations[0].output_column == "contact"
        assert a5.redacted_output_indices == {0}

        # UNION ALL (PII in left branch)
        a6 = analyze_sql_pii(
            "SELECT id, email FROM users UNION ALL SELECT id, other FROM public_tbl",
            pii_config=cfg,
        )
        assert len(a6.violations) == 1
        assert a6.violations[0].column == "email"
        assert a6.violations[0].output_column == "email"
        assert a6.redacted_output_indices == {1}

        # UNION ALL (PII in right branch -> output column name comes from left branch!)
        a7 = analyze_sql_pii(
            "SELECT id, other AS contact FROM public_tbl UNION ALL SELECT id, email FROM users",
            pii_config=cfg,
        )
        assert len(a7.violations) == 1
        assert a7.violations[0].table == "users"
        assert a7.violations[0].column == "email"
        assert a7.violations[0].output_column == "contact"
        assert a7.redacted_output_indices == {1}
        assert "contact" in a7.redacted_output_names

        # INTERSECT & EXCEPT
        a8 = analyze_sql_pii(
            "SELECT id, email FROM users INTERSECT SELECT id, other FROM public_tbl",
            pii_config=cfg,
        )
        assert len(a8.violations) == 1
        assert a8.redacted_output_indices == {1}

        a9 = analyze_sql_pii(
            "SELECT id, email FROM users EXCEPT SELECT id, other FROM public_tbl",
            pii_config=cfg,
        )
        assert len(a9.violations) == 1
        assert a9.redacted_output_indices == {1}

        # Recursive CTE terminates cleanly without infinite recursion
        a_rec = analyze_sql_pii(
            "WITH RECURSIVE r AS ("
            "SELECT id, email FROM users "
            "UNION ALL "
            "SELECT id, email FROM r WHERE id < 0"
            ") SELECT id, email FROM r",
            pii_config=cfg,
        )
        assert len(a_rec.violations) == 1
        assert a_rec.redacted_output_indices == {1}

    def test_joins_unqualified_and_qualified(self):
        cfg_table = self._cfg({"users": ["email"]})
        # Unqualified email in multi-table join resolves to users (which defines it)
        a1 = analyze_sql_pii(
            "SELECT o.id, email FROM orders o JOIN users u ON o.user_id = u.id",
            pii_config=cfg_table,
        )
        assert len(a1.violations) == 1
        assert a1.violations[0].table == "users"
        assert a1.violations[0].column == "email"
        assert a1.redacted_output_indices == {1}

        # Qualified non-restricted table column is clean
        a2 = analyze_sql_pii(
            "SELECT o.id, o.amount FROM orders o JOIN users u ON o.user_id = u.id",
            pii_config=cfg_table,
        )
        assert a2.violations == []

        # Global "*" rule flags unqualified column across join conservatively
        cfg_global = self._cfg({"*": ["email"]})
        a3 = analyze_sql_pii(
            "SELECT o.id, email FROM orders o JOIN users u ON o.user_id = u.id",
            pii_config=cfg_global,
        )
        assert len(a3.violations) >= 1
        assert a3.redacted_output_indices == {1}

    def test_extract_assumptions_populates_pii_violations_and_warnings(self):
        cfg = self._cfg({"users": ["email"]})
        assumptions = extract_assumptions(
            "SELECT u.email AS contact FROM users u",
            pii_config=cfg,
        )
        assert len(assumptions.pii_violations) == 1
        assert any("email" in w and "contact" in w for w in assumptions.warnings)


# ---------------------------------------------------------------------------
# 4. Result Redaction / Hashing, Blocking, and Raw Text Safety
# ---------------------------------------------------------------------------


class TestPiiRedactionAndBlocking:
    @pytest.mark.asyncio
    async def test_block_mode_never_touches_backend(self, tmp_path):
        backend = _RawTextBackend("should never run")
        backend.execute = AsyncMock(wraps=backend.execute)
        cfg = Config(
            dialect="sqlite",
            knowledge_dir=str(tmp_path / "k"),
            pii=PiiConfig(
                enabled=True,
                enforcement="block",
                restricted_columns={"users": ["email", "ssn"]},
            ),
        )
        res = await execute_query(backend, "SELECT id, email FROM users", cfg)
        assert res.error is not None
        assert res.error.startswith("Blocked by PII / restricted-column policy:")
        assert "email" in res.error
        assert len(res.pii_violations) == 1
        backend.execute.assert_not_called()

    @pytest.mark.asyncio
    async def test_sqlite_redaction_direct_alias_expr_star_cte_and_union(self, tmp_path):
        dsn = _make_pii_sqlite_db(tmp_path)
        cfg = Config(
            dialect="sqlite",
            dsn=dsn,
            knowledge_dir=str(tmp_path / "k"),
            pii=PiiConfig(
                enabled=True,
                enforcement="warn",
                redaction="redact",
                restricted_columns={"users": ["email", "ssn"]},
            ),
        )
        backend = DirectBackend(dsn=dsn)
        async with backend:
            # 1. Direct column + NULL preservation
            r1 = await execute_query(
                backend, "SELECT id, email FROM users ORDER BY id", cfg
            )
            assert r1.error is None
            assert r1.rows == [[1, "[REDACTED]"], [2, None]]
            assert r1.redacted_columns == ["email"]

            # 2. Aliased column
            r2 = await execute_query(
                backend, "SELECT id, email AS contact FROM users ORDER BY id", cfg
            )
            assert r2.rows == [[1, "[REDACTED]"], [2, None]]
            assert r2.redacted_columns == ["contact"]

            # 3. Expression (aliased & unaliased)
            r3 = await execute_query(
                backend,
                "SELECT id, LOWER(email) AS e, UPPER(ssn) FROM users WHERE id = 1",
                cfg,
            )
            assert r3.rows == [[1, "[REDACTED]", "[REDACTED]"]]
            assert r3.redacted_columns == ["e", "UPPER(ssn)"]

            # 4. SELECT * (matched by runtime column names!)
            r4 = await execute_query(
                backend, "SELECT * FROM users ORDER BY id", cfg
            )
            assert r4.columns == ["id", "name", "email", "ssn", "phone"]
            assert r4.rows == [
                [1, "Alice", "[REDACTED]", "[REDACTED]", "555-0100"],
                [2, "Bob", None, "[REDACTED]", None],
            ]
            assert r4.redacted_columns == ["email", "ssn"]

            # 5. CTE rename
            r5 = await execute_query(
                backend,
                "WITH c AS (SELECT id, u.email AS contact FROM users u) "
                "SELECT id, contact FROM c ORDER BY id",
                cfg,
            )
            assert r5.rows == [[1, "[REDACTED]"], [2, None]]
            assert r5.redacted_columns == ["contact"]

            # 6. UNION ALL (both left-PII and right-PII orders)
            r6 = await execute_query(
                backend,
                "SELECT id, other AS val FROM public_tbl "
                "UNION ALL SELECT id, email FROM users ORDER BY id",
                cfg,
            )
            assert r6.columns == ["id", "val"]
            assert r6.rows == [
                [1, "[REDACTED]"],
                [2, None],
                [100, "[REDACTED]"],
            ]
            assert r6.redacted_columns == ["val"]

            # 7. Clean query has no redaction
            r7 = await execute_query(
                backend, "SELECT id, name FROM users ORDER BY id", cfg
            )
            assert r7.rows == [[1, "Alice"], [2, "Bob"]]
            assert r7.redacted_columns == []

    @pytest.mark.asyncio
    async def test_sqlite_hash_redaction_deterministic_and_salted(self, tmp_path, monkeypatch):
        dsn = _make_pii_sqlite_db(tmp_path)
        cfg = Config(
            dialect="sqlite",
            dsn=dsn,
            knowledge_dir=str(tmp_path / "k"),
            pii=PiiConfig(
                enabled=True,
                enforcement="warn",
                redaction="hash",
                restricted_columns={"users": ["email"]},
            ),
        )
        backend = DirectBackend(dsn=dsn)

        monkeypatch.delenv("SQLKEEPER_PII_HASH_SALT", raising=False)
        expected_unsalted = (
            "sha256:" + hashlib.sha256(b"alice@example.com").hexdigest()[:16]
        )
        async with backend:
            r_unsalted = await execute_query(
                backend, "SELECT id, email FROM users ORDER BY id", cfg
            )
        assert r_unsalted.rows == [[1, expected_unsalted], [2, None]]
        assert r_unsalted.redacted_columns == ["email"]

        monkeypatch.setenv("SQLKEEPER_PII_HASH_SALT", "my-secret-pepper:")
        expected_salted = (
            "sha256:"
            + hashlib.sha256(b"my-secret-pepper:alice@example.com").hexdigest()[:16]
        )
        assert expected_salted != expected_unsalted
        async with backend:
            r_salted = await execute_query(
                backend, "SELECT id, email FROM users ORDER BY id", cfg
            )
        assert r_salted.rows == [[1, expected_salted], [2, None]]

    @pytest.mark.asyncio
    async def test_unstructured_raw_text_suppressed_when_pii_redaction_active(self, tmp_path):
        secret_text = "Alice | alice@example.com | 123-45-6789"
        backend = _RawTextBackend(secret_text)
        cfg = Config(
            dialect="sqlite",
            knowledge_dir=str(tmp_path / "k"),
            pii=PiiConfig(
                enabled=True,
                enforcement="warn",
                redaction="redact",
                restricted_columns={"users": ["email", "ssn"]},
            ),
        )

        # Query exposing PII -> raw_text MUST NOT leak unredacted text
        res_leak = await execute_query(backend, "SELECT * FROM users", cfg)
        assert res_leak.error is None
        assert res_leak.raw_text is not None
        assert "alice@example.com" not in res_leak.raw_text
        assert "123-45-6789" not in res_leak.raw_text
        assert "REDACTED" in res_leak.raw_text
        assert res_leak.redacted_columns == ["raw_text"]

        # Clean query with no PII violations -> raw_text passes through untouched
        safe_backend = _RawTextBackend("id: 1, name: Alice")
        res_clean = await execute_query(safe_backend, "SELECT id, name FROM users", cfg)
        assert res_clean.raw_text == "id: 1, name: Alice"
        assert res_clean.redacted_columns == []

        # Also verify MCP run_query suppresses unstructured raw_text cleanly
        mcp_raw = create_server(cfg, backend=backend)
        mcp_raw_out = await mcp_raw._tool_manager._tools["run_query"].fn(
            sql="SELECT * FROM users"
        )
        assert "alice@example.com" not in mcp_raw_out
        assert "123-45-6789" not in mcp_raw_out
        assert "Unstructured text output suppressed" in mcp_raw_out


# ---------------------------------------------------------------------------
# 5. CLI (`check`, `query`) & MCP Server Integration
# ---------------------------------------------------------------------------


class TestPiiCliAndMcp:
    def test_cli_check_warn_strict_block_and_json(self, tmp_path):
        kdir = tmp_path / "k"
        store = KnowledgeStore(str(kdir))
        store.save_active(
            "gotcha",
            "identity",
            "Users PII",
            "Contains email and ssn.",
            tables=["users"],
            restricted_columns=["email", "ssn"],
        )

        cfg_warn = tmp_path / "warn.yaml"
        cfg_warn.write_text(
            yaml.safe_dump(
                {
                    "dialect": "sqlite",
                    "knowledge_dir": str(kdir),
                    "pii": {"enabled": True, "enforcement": "warn"},
                }
            )
        )
        runner = CliRunner()

        # Warn mode without --strict -> exit 0, JSON includes pii_violations
        res_warn = runner.invoke(
            cli,
            [
                "--config",
                str(cfg_warn),
                "check",
                "SELECT id, email AS contact FROM users",
                "--json",
            ],
        )
        assert res_warn.exit_code == 0, res_warn.output
        payload = json.loads(res_warn.output)
        assert payload["ok"] is True
        assert len(payload["pii_violations"]) == 1
        pv = payload["pii_violations"][0]
        assert pv["table"] == "users"
        assert pv["column"] == "email"
        assert pv["output_column"] == "contact"
        assert pv["match_type"] == "direct"
        assert pv["action"] == "warn"

        # Warn mode WITH --strict -> exit 1
        res_strict = runner.invoke(
            cli,
            [
                "--config",
                str(cfg_warn),
                "check",
                "SELECT id, email FROM users",
                "--strict",
                "--json",
            ],
        )
        assert res_strict.exit_code == 1
        strict_payload = json.loads(res_strict.output)
        assert strict_payload["ok"] is False
        assert len(strict_payload["pii_violations"]) == 1

        # Block mode -> exit 1 even without --strict (JSON + human)
        cfg_block = tmp_path / "block.yaml"
        cfg_block.write_text(
            yaml.safe_dump(
                {
                    "dialect": "sqlite",
                    "knowledge_dir": str(kdir),
                    "pii": {"enabled": True, "enforcement": "block"},
                }
            )
        )
        res_block_json = runner.invoke(
            cli,
            ["--config", str(cfg_block), "check", "SELECT * FROM users", "--json"],
        )
        assert res_block_json.exit_code == 1
        block_payload = json.loads(res_block_json.output)
        assert block_payload["ok"] is False
        assert "Blocked by PII / restricted-column policy:" in block_payload["error"]
        assert block_payload["pii_violations"][0]["action"] == "block"
        assert block_payload["pii_violations"][0]["match_type"] == "wildcard"

        res_block_human = runner.invoke(
            cli, ["--config", str(cfg_block), "check", "SELECT email FROM users"]
        )
        assert res_block_human.exit_code == 1
        assert "BLOCKED:" in res_block_human.output
        assert "email" in res_block_human.output

    def test_cli_query_redact_and_block(self, tmp_path):
        dsn = _make_pii_sqlite_db(tmp_path)
        kdir = tmp_path / "k"
        cfg_redact = tmp_path / "redact.yaml"
        cfg_redact.write_text(
            yaml.safe_dump(
                {
                    "dsn": dsn,
                    "knowledge_dir": str(kdir),
                    "pii": {
                        "enabled": True,
                        "enforcement": "warn",
                        "redaction": "redact",
                        "restricted_columns": {"users": ["email", "ssn"]},
                    },
                }
            )
        )
        runner = CliRunner()
        res = runner.invoke(
            cli,
            ["--config", str(cfg_redact), "query", "SELECT id, email FROM users ORDER BY id"],
        )
        assert res.exit_code == 0, res.output
        assert "[REDACTED]" in res.output
        assert "alice@example.com" not in res.output
        assert "PII redaction (redact)" in res.output

        cfg_block = tmp_path / "block_q.yaml"
        cfg_block.write_text(
            yaml.safe_dump(
                {
                    "dsn": dsn,
                    "knowledge_dir": str(kdir),
                    "pii": {
                        "enabled": True,
                        "enforcement": "block",
                        "restricted_columns": {"users": ["email"]},
                    },
                }
            )
        )
        res_blocked = runner.invoke(
            cli, ["--config", str(cfg_block), "query", "SELECT email FROM users"]
        )
        assert res_blocked.exit_code == 1
        assert "Blocked by PII / restricted-column policy:" in res_blocked.output

    @pytest.mark.asyncio
    async def test_mcp_server_run_query_save_learning_schema_and_resources(self, tmp_path):
        dsn = _make_pii_sqlite_db(tmp_path)
        kdir = tmp_path / "k"
        cfg = Config(
            dsn=dsn,
            dialect="sqlite",
            knowledge_dir=str(kdir),
            pii=PiiConfig(
                enabled=True,
                enforcement="warn",
                redaction="redact",
            ),
        )
        backend = DirectBackend(dsn=dsn)
        await backend.connect()
        try:
            mcp = create_server(cfg, backend=backend)
            tools = mcp._tool_manager._tools

            # 1. save_learning exposes restricted_columns
            save_out = await tools["save_learning"].fn(
                entry_type="gotcha",
                domain="identity",
                title="Users Restricted Columns",
                content="Email and SSN are restricted PII.",
                tables=["users"],
                restricted_columns=["email", "ssn"],
            )
            assert "Saved active learning" in save_out

            # 2. get_table_schema displays Restricted columns
            schema_out = await tools["get_table_schema"].fn(table_name="users")
            assert "**Restricted columns:**" in schema_out
            assert "`email`" in schema_out
            assert "`ssn`" in schema_out

            # 3. MCP resource rendering includes Restricted columns
            resources = mcp._resource_manager.list_resources()
            entry_res = [r for r in resources if "users_restricted_columns" in str(r.uri)]
            assert entry_res
            res_text = await entry_res[0].read()
            assert "**Restricted columns:**" in res_text
            assert "`email`" in res_text

            # 4. run_query applies warnings AND redaction without leaking raw PII
            query_out = await tools["run_query"].fn(
                sql="SELECT id, email AS contact FROM users ORDER BY id"
            )
            assert "alice@example.com" not in query_out
            assert "[REDACTED]" in query_out
            assert "PII redaction (`redact`)" in query_out
            assert "contact" in query_out

            # 5. Block mode in MCP run_query
            cfg_block = Config(
                dsn=dsn,
                dialect="sqlite",
                knowledge_dir=str(kdir),
                pii=PiiConfig(enabled=True, enforcement="block"),
            )
            mcp_block = create_server(cfg_block, backend=backend)
            block_out = await mcp_block._tool_manager._tools["run_query"].fn(
                sql="SELECT email FROM users"
            )
            assert "**Error:** Blocked by PII / restricted-column policy:" in block_out

            # 6. propose_learning with require_approval=True also accepts restricted_columns
            cfg_approval = Config(
                dsn=dsn,
                dialect="sqlite",
                knowledge_dir=str(kdir),
                require_approval=True,
                pii=PiiConfig(enabled=True),
            )
            mcp_approval = create_server(cfg_approval, backend=backend)
            prop_out = await mcp_approval._tool_manager._tools["propose_learning"].fn(
                entry_type="gotcha",
                domain="identity",
                title="Staged Phone PII",
                content="Phone is restricted.",
                tables=["users"],
                restricted_columns=["phone"],
            )
            assert "Learning staged at" in prop_out
        finally:
            await backend.close()


# ---------------------------------------------------------------------------
# 6. Round-1 Review Regression Tests (Findings 1-12)
# ---------------------------------------------------------------------------


class _FailingBackend(ExecutionBackend):
    """Minimal backend that raises a configured BackendError on execute."""

    def __init__(self, error: Exception) -> None:
        self._error = error

    async def execute(self, sql: str, max_rows: int = 100) -> BackendExecutionResult:
        raise self._error

    async def list_tables(self, schema=None):
        return []

    async def discover_tables(self, keywords, limit: int = 20):
        return []

    async def get_table_schema(self, table_name: str):
        return None

    async def close(self) -> None:
        return None


class _StructuredResultBackend(ExecutionBackend):
    """Minimal backend returning a caller-supplied BackendExecutionResult."""

    def __init__(self, result: BackendExecutionResult) -> None:
        self._result = result

    async def execute(self, sql: str, max_rows: int = 100) -> BackendExecutionResult:
        return self._result

    async def list_tables(self, schema=None):
        return []

    async def discover_tables(self, keywords, limit: int = 20):
        return []

    async def get_table_schema(self, table_name: str):
        return None

    async def close(self) -> None:
        return None


class TestPiiReviewRegressions:
    """Regression tests reproducing all 12 Codex round-1 review findings."""

    @staticmethod
    def _cfg(
        restricted: dict[str, list[str]],
        *,
        enforcement: str = "warn",
        redaction: str = "redact",
    ) -> PiiConfig:
        return PiiConfig(
            enabled=True,
            enforcement=enforcement,
            redaction=redaction,
            restricted_columns=restricted,
        )

    # Finding 1: Column resolution misses schema-qualified unaliased tables and correlated subqueries
    @pytest.mark.asyncio
    async def test_f1_schema_qualified_unaliased_table_and_correlated_subquery(self, tmp_path):
        pii = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")

        # 1a: Schema-qualified column referencing unqualified table in FROM
        a_qual = analyze_sql_pii(
            "SELECT main.users.email AS contact FROM users",
            pii_config=pii,
            dialect="sqlite",
        )
        assert len(a_qual.violations) == 1
        assert a_qual.violations[0].column == "email"
        assert a_qual.violations[0].output_column == "contact"
        assert a_qual.redacted_output_indices == {0}

        # 1b: Unqualified column inside correlated scalar subquery resolves to outer `users`
        a_corr = analyze_sql_pii(
            "SELECT (SELECT email FROM public_tbl LIMIT 1) AS contact FROM users",
            pii_config=pii,
            dialect="sqlite",
        )
        assert len(a_corr.violations) == 1
        assert a_corr.violations[0].table == "users"
        assert a_corr.violations[0].column == "email"
        assert a_corr.redacted_output_indices == {0}

        # Non-shadowing CTE still catches outer restricted column; shadowing CTE stays clean
        a_shadow = analyze_sql_pii(
            "WITH a AS (SELECT id, other AS email FROM public_tbl) "
            "SELECT (SELECT email FROM a LIMIT 1) AS contact FROM users",
            pii_config=pii,
        )
        assert a_shadow.violations == []

        # End-to-end execution on SQLite verifies redaction of both 1a and 1b
        dsn = _make_pii_sqlite_db(tmp_path)
        cfg = Config(dsn=dsn, dialect="sqlite", pii=pii)
        backend = DirectBackend(dsn=dsn)
        await backend.connect()
        try:
            res_qual = await execute_query(
                backend, "SELECT main.users.email AS contact FROM users ORDER BY id", cfg
            )
            assert res_qual.error is None
            assert res_qual.rows == [["[REDACTED]"], [None]]

            res_corr = await execute_query(
                backend,
                "SELECT (SELECT email FROM public_tbl LIMIT 1) AS contact FROM users ORDER BY id",
                cfg,
            )
            assert res_corr.error is None
            assert res_corr.rows == [["[REDACTED]"], [None]]
        finally:
            await backend.close()

    # Finding 2: Wildcard and explicit column aliases lose lineage
    @pytest.mark.asyncio
    async def test_f2_wildcard_partial_and_table_column_aliases(self, tmp_path):
        pii = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")

        # 2a: CTE with explicit column alias list over wildcard `SELECT *`
        a_wc_alias = analyze_sql_pii(
            "WITH x(k, c) AS (SELECT * FROM users) SELECT c FROM x", pii_config=pii
        )
        assert len(a_wc_alias.violations) == 1
        assert a_wc_alias.violations[0].column == "email"
        assert a_wc_alias.redacted_output_indices == {0}

        # 2b: Partial alias list on explicit CTE projection preserves positional mapping & remainder
        a_partial_hit = analyze_sql_pii(
            "WITH x(c) AS (SELECT email, id FROM users) SELECT c FROM x", pii_config=pii
        )
        assert len(a_partial_hit.violations) == 1
        assert a_partial_hit.violations[0].column == "email"
        assert a_partial_hit.redacted_output_indices == {0}

        a_partial_clean = analyze_sql_pii(
            "WITH x(c) AS (SELECT email, id FROM users) SELECT id FROM x", pii_config=pii
        )
        assert a_partial_clean.violations == []

        # 2c: Base table explicit column alias list `users AS u(k, c)`
        a_tbl_alias = analyze_sql_pii(
            "SELECT c FROM users AS u(k, c)", pii_config=pii, dialect="postgres"
        )
        assert len(a_tbl_alias.violations) == 1
        assert a_tbl_alias.violations[0].column == "email"
        assert a_tbl_alias.redacted_output_indices == {0}

        # Verify real SQLite redaction for CTE column alias list over `SELECT *`
        db_path = tmp_path / "f2.db"
        conn = sqlite3.connect(db_path)
        conn.executescript(
            "CREATE TABLE users (id INTEGER, email TEXT);"
            "INSERT INTO users VALUES (1, 'alice@example.com');"
        )
        conn.commit()
        conn.close()
        dsn = f"sqlite:///{db_path}"
        cfg = Config(dsn=dsn, pii=pii)
        backend = DirectBackend(dsn=dsn)
        await backend.connect()
        try:
            res = await execute_query(
                backend, "WITH x(k, c) AS (SELECT * FROM users) SELECT c FROM x", cfg
            )
            assert res.error is None
            assert res.rows == [["[REDACTED]"]]
        finally:
            await backend.close()

    # Finding 3: Trailing wildcard expressions and duplicate runtime column names leak
    @pytest.mark.asyncio
    async def test_f3_wildcard_trailing_expression_and_duplicate_join_columns(self, tmp_path):
        pii = self._cfg({"users": ["email", "ssn"]}, enforcement="warn", redaction="redact")

        # 3a: `SELECT *, LOWER(email) FROM users` redacts BOTH `email` and trailing `LOWER(email)`
        a_trail = analyze_sql_pii("SELECT *, LOWER(email) FROM users", pii_config=pii)
        assert -1 in a_trail.redacted_from_end_offsets
        assert "email" in a_trail.wildcard_restricted_names

        dsn = _make_pii_sqlite_db(tmp_path)
        cfg = Config(dsn=dsn, dialect="sqlite", pii=pii)
        backend = DirectBackend(dsn=dsn)
        await backend.connect()
        try:
            res_trail = await execute_query(
                backend, "SELECT *, LOWER(email) FROM users ORDER BY id", cfg
            )
            assert res_trail.error is None
            assert "alice@example.com" not in str(res_trail.rows)
            # First row: id=1, name='Alice', email=REDACTED, ssn=REDACTED, phone='555-0100', LOWER(email)=REDACTED
            assert res_trail.rows[0][0] == 1
            assert res_trail.rows[0][1] == "Alice"
            assert res_trail.rows[0][2] == "[REDACTED]"
            assert res_trail.rows[0][3] == "[REDACTED]"
            assert res_trail.rows[0][4] == "555-0100"
            assert res_trail.rows[0][-1] == "[REDACTED]"

            # 3b: Duplicate columns from self-join wildcard (`email`, `email:1` in SQLite)
            res_dup = await execute_query(
                backend,
                "SELECT * FROM (SELECT * FROM users u JOIN users v USING(id)) x ORDER BY id",
                cfg,
            )
            assert res_dup.error is None
            assert "alice@example.com" not in str(res_dup.rows)
            assert "123-45-6789" not in str(res_dup.rows)
            assert res_dup.rows[0][0] == 1
        finally:
            await backend.close()

        # Also verify DuckDB-style `_1`, `_2` deduplication suffixes under wildcard
        a_dup_duck = analyze_sql_pii(
            "SELECT * FROM (SELECT * FROM users u JOIN users v USING(id)) x",
            pii_config=pii,
            dialect="duckdb",
        )
        red_rows, _, red_cols = apply_redaction(
            ["id", "email", "email_1", "ssn", "ssn_1", "name_1"],
            [[1, "alice@example.com", "alice@example.com", "123-45-6789", "123-45-6789", "Alice"]],
            None,
            a_dup_duck,
            pii,
        )
        assert red_rows == [[1, "[REDACTED]", "[REDACTED]", "[REDACTED]", "[REDACTED]", "Alice"]]
        assert set(red_cols) == {"email", "email_1", "ssn", "ssn_1"}

    # Finding 4: Set operations lose positional lineage when a branch contains a wildcard,
    # and UNION BY NAME drops unaliased restricted expressions
    @pytest.mark.asyncio
    async def test_f4_set_operations_wildcard_taint_and_union_by_name(self, tmp_path):
        pii_block = self._cfg({"users": ["email"]}, enforcement="block", redaction="none")
        pii_redact = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")

        # 4a: Positional UNION ALL with wildcard branch flags and redacts all positional columns
        sql_union = "SELECT id, other FROM public_tbl UNION ALL SELECT * FROM users"
        a_u = analyze_sql_pii(sql_union, pii_config=pii_block)
        assert len(a_u.violations) >= 1
        assert {0, 1}.issubset(a_u.redacted_output_indices)

        # 4b: CTE wrapping wildcard UNION ALL -> selecting `other` must block & redact
        sql_cte_union = (
            "WITH x AS (SELECT id, other FROM public_tbl UNION ALL SELECT * FROM users) "
            "SELECT other FROM x"
        )
        a_cu = analyze_sql_pii(sql_cte_union, pii_config=pii_block)
        assert len(a_cu.violations) >= 1
        assert a_cu.redacted_output_indices == {0}
        checked_cu = check_query(sql_cte_union, Config(dialect="sqlite", pii=pii_block))
        assert checked_cu.error is not None
        assert "Blocked by PII / restricted-column policy:" in checked_cu.error

        # Real SQLite execution where users has 2 columns (id, email) matching public_tbl (id, other)
        db_path = tmp_path / "f4.db"
        conn = sqlite3.connect(db_path)
        conn.executescript(
            "CREATE TABLE public_tbl (id INTEGER, other TEXT);"
            "INSERT INTO public_tbl VALUES (1, 'safe');"
            "CREATE TABLE users (id INTEGER, email TEXT);"
            "INSERT INTO users VALUES (2, 'alice@example.com');"
        )
        conn.commit()
        conn.close()
        dsn = f"sqlite:///{db_path}"
        backend = DirectBackend(dsn=dsn)
        await backend.connect()
        try:
            cfg_r = Config(dsn=dsn, dialect="sqlite", pii=pii_redact)
            res_u = await execute_query(backend, sql_union, cfg_r)
            assert res_u.error is None
            assert "alice@example.com" not in str(res_u.rows)

            res_cu = await execute_query(backend, sql_cte_union, cfg_r)
            assert res_cu.error is None
            assert "alice@example.com" not in str(res_cu.rows)
            assert res_cu.rows == [["[REDACTED]"], ["[REDACTED]"]]
        finally:
            await backend.close()

        # 4c: DuckDB UNION ALL BY NAME preserves unaliased restricted expression
        sql_by_name = (
            "SELECT id, LOWER(email) FROM users "
            "UNION ALL BY NAME "
            "SELECT id, other FROM public_tbl"
        )
        a_bn = analyze_sql_pii(sql_by_name, pii_config=pii_redact, dialect="duckdb")
        assert len(a_bn.violations) == 1
        assert a_bn.violations[0].column == "email"
        assert a_bn.redacted_output_indices == {1}
        red_bn, _, _ = apply_redaction(
            ["id", "lower(email)", "other"],
            [[1, "alice@example.com", None], [100, None, "public-note"]],
            None,
            a_bn,
            pii_redact,
        )
        assert red_bn == [[1, "[REDACTED]", None], [100, None, "public-note"]]

    # Finding 5: Whole-row expressions and dynamic COLUMNS(...) bypass detection
    def test_f5_whole_row_expressions_and_dynamic_columns(self):
        pii = self._cfg({"users": ["email", "ssn"]}, enforcement="block", redaction="redact")

        for sql, dialect in [
            ("SELECT u AS customer FROM users u", "duckdb"),
            ("SELECT TO_JSON(u) AS profile FROM users u", "duckdb"),
            ("SELECT row_to_json(u) FROM users u", "postgres"),
            ("SELECT u::text FROM users u", "postgres"),
            ("SELECT CAST(u AS VARCHAR) FROM users u", "duckdb"),
            ("SELECT TO_JSON(x) FROM (SELECT email FROM users) x", "duckdb"),
        ]:
            a = analyze_sql_pii(sql, pii_config=pii, dialect=dialect)
            assert len(a.violations) >= 1, f"Expected violation for: {sql}"
            assert a.redacted_output_indices == {0}, f"Expected ordinal 0 redacted for: {sql}"

        # DuckDB COLUMNS(...) dynamic column selector
        a_cols = analyze_sql_pii(
            "SELECT COLUMNS('email') AS contact FROM users",
            pii_config=pii,
            dialect="duckdb",
        )
        assert len(a_cols.violations) >= 1
        red_rows, _, _ = apply_redaction(
            ["contact"], [["alice@example.com"]], None, a_cols, pii
        )
        assert red_rows == [["[REDACTED]"]]

        # Leading safe column before COLUMNS(...) is preserved while COLUMNS(...) output is redacted
        a_cols2 = analyze_sql_pii(
            "SELECT id, COLUMNS('email') AS contact FROM users",
            pii_config=pii,
            dialect="duckdb",
        )
        assert len(a_cols2.violations) >= 1
        red_rows2, _, _ = apply_redaction(
            ["id", "contact"], [[1, "alice@example.com"]], None, a_cols2, pii
        )
        assert red_rows2 == [[1, "[REDACTED]"]]

        # Whole-row on unrestricted table stays clean
        a_clean = analyze_sql_pii(
            "SELECT TO_JSON(p) AS obj FROM public_tbl p", pii_config=pii, dialect="duckdb"
        )
        assert a_clean.violations == []

    # Finding 6: Backend errors disclose restricted values in responses and logs
    @pytest.mark.asyncio
    async def test_f6_backend_errors_sanitized_in_response_and_logs(self):
        secret_val = "alice@example.com"
        raw_err = f"Conversion Error: Could not convert string '{secret_val}' to INT32"
        backend = _FailingBackend(BackendError(raw_err))
        cfg = Config(
            dialect="duckdb",
            pii=self._cfg({"users": ["email"]}, enforcement="warn", redaction="none"),
        )

        captured_logs: list[str] = []
        sink_id = logger.add(lambda msg: captured_logs.append(str(msg)), level="WARNING")
        try:
            # Projected restricted column causing backend error
            res1 = await execute_query(backend, "SELECT CAST(email AS INTEGER) FROM users", cfg)
            assert res1.error is not None
            assert secret_val not in res1.error
            assert "redacted" in res1.error.lower()

            # WHERE-clause restricted column error side-channel also sanitized
            res2 = await execute_query(
                backend, "SELECT id FROM users WHERE CAST(email AS INTEGER) = 1", cfg
            )
            assert res2.error is not None
            assert secret_val not in res2.error
            assert "redacted" in res2.error.lower()

            assert all(secret_val not in entry for entry in captured_logs)

            # Unrestricted table still surfaces normal error details
            res_public = await execute_query(
                backend, "SELECT CAST(other AS INTEGER) FROM public_tbl", cfg
            )
            assert res_public.error is not None
            assert "Conversion Error" in res_public.error
        finally:
            logger.remove(sink_id)

    # Finding 7: Structured MCP proxy dict rows and unaligned/dict cells cannot bypass redaction
    @pytest.mark.asyncio
    async def test_f7_mcp_proxy_dict_rows_and_apply_redaction_defense_in_depth(self):
        # 7a: `_parse_execution_result` normalizes dict rows against explicit `columns`
        payload = json.dumps(
            {
                "columns": ["id", "email"],
                "rows": [{"id": 1, "email": "alice@example.com"}],
            }
        )
        call_result = SimpleNamespace(
            content=[SimpleNamespace(text=payload)],
            structured_content=None,
            is_error=False,
        )
        parsed = _parse_execution_result(call_result, max_rows=100, elapsed_ms=4)
        assert parsed.columns == ["id", "email"]
        assert parsed.rows == [[1, "alice@example.com"]]

        pii = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")
        cfg = Config(dialect="sqlite", pii=pii)
        res = await execute_query(
            _StructuredResultBackend(parsed), "SELECT id, email FROM users", cfg
        )
        assert res.error is None
        assert res.rows == [[1, "[REDACTED]"]]

        # 7b: Defense-in-depth in `apply_redaction` refuses to leak unaligned or dict rows
        analysis = analyze_sql_pii("SELECT id, email FROM users", pii_config=pii)
        unaligned_rows = [[{"id": 1, "email": "alice@example.com"}]]
        red_unaligned, _, _ = apply_redaction(
            ["id", "email"], unaligned_rows, None, analysis, pii
        )
        assert "alice@example.com" not in str(red_unaligned)
        assert red_unaligned == [["[REDACTED]"]]

        dict_cell_rows = [[{"email": "alice@example.com"}, "alice@example.com"]]
        red_dict_cell, _, _ = apply_redaction(
            ["meta", "email"], dict_cell_rows, None, analysis, pii
        )
        assert "alice@example.com" not in str(red_dict_cell)
        assert red_dict_cell == [["[REDACTED]", "[REDACTED]"]]

    # Finding 8: Qualified EXCLUDE / EXCEPT only excludes the matching source
    def test_f8_qualified_exclude_scopes_to_matching_source_only(self):
        pii = self._cfg({"users": ["email"]}, enforcement="block", redaction="redact")

        # Excluding v.email leaves u.email exposed
        a_one = analyze_sql_pii(
            "SELECT * EXCLUDE (v.email) FROM users u JOIN users v USING(id)",
            pii_config=pii,
            dialect="duckdb",
        )
        assert len(a_one.violations) == 1
        assert a_one.violations[0].alias == "u"
        assert "email" in a_one.wildcard_restricted_names

        # Excluding both u.email and v.email clears the violation
        a_both = analyze_sql_pii(
            "SELECT * EXCLUDE (u.email, v.email) FROM users u JOIN users v USING(id)",
            pii_config=pii,
            dialect="duckdb",
        )
        assert a_both.violations == []

    # Finding 9: Recursive CTE fixed-point lineage across column transfers
    @pytest.mark.asyncio
    async def test_f9_recursive_cte_cross_column_transfer(self, tmp_path):
        pii = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")
        sql_rec = (
            "WITH RECURSIVE x(i, c, d) AS ("
            "  SELECT 1, email, '' FROM users "
            "  UNION ALL "
            "  SELECT i + 1, '', c FROM x WHERE i = 1"
            ") SELECT d FROM x"
        )
        a_rec = analyze_sql_pii(sql_rec, pii_config=pii, dialect="sqlite")
        assert len(a_rec.violations) == 1
        assert a_rec.violations[0].column == "email"
        assert a_rec.redacted_output_indices == {0}

        # Multi-hop transfer across 3 columns (email -> a -> b -> c)
        sql_multi = (
            "WITH RECURSIVE x(i, a, b, c) AS ("
            "  SELECT 1, email, '', '' FROM users "
            "  UNION ALL "
            "  SELECT i + 1, '', a, b FROM x WHERE i < 3"
            ") SELECT c FROM x"
        )
        a_multi = analyze_sql_pii(sql_multi, pii_config=pii, dialect="sqlite")
        assert len(a_multi.violations) == 1
        assert a_multi.violations[0].column == "email"
        assert a_multi.redacted_output_indices == {0}

        # End-to-end SQLite execution confirms `d` (which receives `email` on step 2) is redacted
        dsn = _make_pii_sqlite_db(tmp_path)
        cfg = Config(dsn=dsn, pii=pii)
        backend = DirectBackend(dsn=dsn)
        await backend.connect()
        try:
            res = await execute_query(backend, sql_rec, cfg)
            assert res.error is None
            assert "alice@example.com" not in str(res.rows)
            assert any(row == ["[REDACTED]"] for row in res.rows)
        finally:
            await backend.close()

    # Finding 10: Explicit YAML nulls in PII config must be rejected rather than silently falling back
    @pytest.mark.parametrize(
        "yaml_content",
        [
            "pii:\n  enabled: null\n",
            "pii:\n  enforcement: null\n",
            "pii:\n  redaction: null\n",
            "pii:\n  restricted_columns: null\n",
            "pii:\n  pii_columns: null\n",
            "pii:\n  redact_placeholder: null\n",
            "pii:\n  enabled: true\n  redaction: null\n  restricted_columns: [email]\n",
        ],
    )
    def test_f10_yaml_nulls_rejected(self, tmp_path, yaml_content):
        cfg_file = tmp_path / "null_pii.yaml"
        cfg_file.write_text(yaml_content)
        with pytest.raises((ValueError, TypeError)):
            load_config(str(cfg_file))

    def test_f10_from_dict_rejects_explicit_none(self):
        for key in (
            "enabled",
            "enforcement",
            "redaction",
            "restricted_columns",
            "pii_columns",
            "redact_placeholder",
        ):
            with pytest.raises((ValueError, TypeError)):
                PiiConfig.from_dict({key: None})

    # Finding 11: Knowledge approve() re-validates scoping & table-less entry-level guardrails rejected
    def test_f11_knowledge_approval_scoping_and_tableless_guardrails_rejected(self, tmp_path):
        store = KnowledgeStore(str(tmp_path / ".sqlkeeper"))

        # Empty `tables` with entry-level restricted_columns / partition_by / required_filters rejected
        with pytest.raises(ValueError, match="at least one table"):
            store.save_active(
                "gotcha",
                "identity",
                "Tableless PII",
                "Should fail",
                tables=[],
                restricted_columns=["email"],
            )
        with pytest.raises(ValueError, match="at least one table"):
            store.propose(
                "gotcha",
                "identity",
                "Tableless Staged PII",
                "Should fail",
                tables=[],
                restricted_columns=["email"],
            )
        with pytest.raises(ValueError, match="at least one table"):
            store.save_active(
                "gotcha",
                "identity",
                "Tableless Partition",
                "Should fail",
                tables=[],
                partition_by=["dt"],
            )
        with pytest.raises(ValueError, match="at least one table"):
            store.save_active(
                "gotcha",
                "identity",
                "Tableless Filter",
                "Should fail",
                tables=[],
                required_filters=["tenant_id"],
            )

        # Editing a staged file to add a second table with entry-level restricted_columns
        # must be rejected on approve() and leave the staged file untouched.
        staged_path = Path(
            store.propose(
                "gotcha",
                "identity",
                "Tampered Staged PII",
                "Email is PII.",
                tables=["users"],
                restricted_columns=["email"],
            )
        )
        tampered = staged_path.read_text().replace(
            "tables:\n- users\n", "tables:\n- users\n- orders\n"
        )
        staged_path.write_text(tampered)
        with pytest.raises(ValueError, match="multiple tables"):
            store.approve(str(staged_path))
        assert staged_path.exists()

        # Editing a staged file to clear `tables: []` with `pii_columns` also rejected on approve()
        staged_empty = store.staging_dir / "2026-01-01_tableless.md"
        staged_empty.write_text(
            "---\n"
            "type: gotcha\n"
            "domain: identity\n"
            "status: staged\n"
            "tables: []\n"
            "pii_columns:\n"
            "- email\n"
            "---\n"
            "# Tableless Staged\n\nBody.\n"
        )
        with pytest.raises(ValueError, match="at least one table"):
            store.approve(str(staged_empty))
        assert staged_empty.exists()

    # Finding 12: Duplicate output column aliases do not over-redact unrelated columns
    @pytest.mark.asyncio
    async def test_f12_duplicate_aliases_redact_only_restricted_ordinal(self, tmp_path):
        pii = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")
        sql = "SELECT public_tbl.id, u.email AS id FROM public_tbl JOIN users u ON public_tbl.id = u.id"

        a = analyze_sql_pii(sql, pii_config=pii, dialect="sqlite")
        assert len(a.violations) == 1
        assert a.redacted_output_indices == {1}
        assert a.unpositioned_redacted_names == set()
        assert a.wildcard_restricted_names == set()

        # Unit redaction check
        red_rows, _, red_cols = apply_redaction(
            ["id", "id"], [[1, "alice@example.com"]], None, a, pii
        )
        assert red_rows == [[1, "[REDACTED]"]]
        assert red_cols == ["id"]

        # Real SQLite execution check with USING(id)
        db_path = tmp_path / "f12.db"
        conn = sqlite3.connect(db_path)
        conn.executescript(
            "CREATE TABLE a (id INTEGER);"
            "INSERT INTO a VALUES (1);"
            "CREATE TABLE users (id INTEGER, email TEXT);"
            "INSERT INTO users VALUES (1, 'alice@example.com');"
        )
        conn.commit()
        conn.close()
        dsn = f"sqlite:///{db_path}"
        cfg = Config(dsn=dsn, dialect="sqlite", pii=pii)
        backend = DirectBackend(dsn=dsn)
        await backend.connect()
        try:
            res = await execute_query(
                backend, "SELECT a.id, u.email AS id FROM a JOIN users u USING(id)", cfg
            )
            assert res.error is None
            assert res.rows == [[1, "[REDACTED]"]]
        finally:
            await backend.close()


# ---------------------------------------------------------------------------
# 7. Round-2 Review Regression Tests (P1 Findings 1-6)
# ---------------------------------------------------------------------------


class _PreflightMockBackend(ExecutionBackend):
    """Minimal backend with configurable preflight estimate or exception and execute result."""

    def __init__(
        self,
        *,
        preflight_estimate: PreflightEstimate | None = None,
        preflight_error: Exception | None = None,
        execute_result: BackendExecutionResult | None = None,
        execute_error: Exception | None = None,
    ) -> None:
        self._preflight_estimate = preflight_estimate
        self._preflight_error = preflight_error
        self._execute_result = execute_result or BackendExecutionResult(
            columns=["id"], rows=[[1]], row_count=1, execution_time_ms=1
        )
        self._execute_error = execute_error

    async def estimate_query_cost(self, sql: str) -> PreflightEstimate:
        if self._preflight_error is not None:
            raise self._preflight_error
        assert self._preflight_estimate is not None
        return self._preflight_estimate

    async def execute(self, sql: str, max_rows: int = 100) -> BackendExecutionResult:
        if self._execute_error is not None:
            raise self._execute_error
        return self._execute_result

    async def list_tables(self, schema=None):
        return []

    async def discover_tables(self, keywords, limit: int = 20):
        return []

    async def get_table_schema(self, table_name: str):
        return None

    async def close(self) -> None:
        return None


class TestCodexRound2PiiFixes:
    """Regression tests for all 6 P1 findings from Codex round-2 review on PR #49."""

    @staticmethod
    def _cfg(
        restricted: dict[str, list[str]],
        *,
        enforcement: str = "warn",
        redaction: str = "redact",
    ) -> PiiConfig:
        return PiiConfig(
            enabled=True,
            enforcement=enforcement,
            redaction=redaction,
            restricted_columns=restricted,
        )

    @staticmethod
    def _make_r2_sqlite_db(tmp_path) -> str:
        db_path = tmp_path / "r2_pii.db"
        conn = sqlite3.connect(db_path)
        conn.executescript(
            """
            CREATE TABLE users (
                id INTEGER PRIMARY KEY,
                email TEXT
            );
            INSERT INTO users VALUES
                (1, 'alice@example.com');

            CREATE TABLE a (
                id INTEGER PRIMARY KEY,
                other TEXT
            );
            INSERT INTO a VALUES
                (1, 'public-note');
            """
        )
        conn.commit()
        conn.close()
        return f"sqlite:///{db_path}"

    # P1 Finding 1: Generated column names (`email:1`, `email_1`, `LOWER(email)`)
    @pytest.mark.asyncio
    async def test_r2_f1_generated_column_names_blocked_and_redacted(self, tmp_path):
        pii_block = self._cfg({"users": ["email"]}, enforcement="block", redaction="none")
        pii_redact = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")

        sql_sqlite_dedup = (
            'SELECT "email:1" AS contact FROM (SELECT * FROM users u JOIN users v USING(id)) x'
        )
        sql_duckdb_dedup = (
            "SELECT email_1 AS contact FROM (SELECT * FROM users u JOIN users v USING(id)) x"
        )
        sql_unaliased_expr = (
            'SELECT "LOWER(email)" AS contact FROM (SELECT LOWER(email) FROM users) x'
        )
        sql_explicit_dup = (
            'SELECT "email:1" AS contact FROM (SELECT u.email, v.email FROM users u JOIN users v USING(id)) x'
        )

        # AST + block mode checks
        for sql, dialect in [
            (sql_sqlite_dedup, "sqlite"),
            (sql_duckdb_dedup, "duckdb"),
            (sql_unaliased_expr, "sqlite"),
            (sql_explicit_dup, "sqlite"),
        ]:
            analysis = analyze_sql_pii(sql, pii_config=pii_block, dialect=dialect)
            assert len(analysis.violations) >= 1, f"Expected violation for: {sql}"
            assert analysis.redacted_output_indices == {0}, f"Expected ordinal 0 for: {sql}"

            checked = check_query(sql, Config(dialect=dialect, pii=pii_block))
            assert checked.error is not None
            assert "Blocked by PII / restricted-column policy:" in checked.error

        # DuckDB unit redaction check for `email_1`
        a_duck = analyze_sql_pii(sql_duckdb_dedup, pii_config=pii_redact, dialect="duckdb")
        red_duck, _, red_cols = apply_redaction(
            ["contact"], [["alice@example.com"]], None, a_duck, pii_redact
        )
        assert red_duck == [["[REDACTED]"]]
        assert red_cols == ["contact"]

        # Safe non-restricted dedup column remains clean
        a_safe = analyze_sql_pii(
            "SELECT name_1 FROM (SELECT * FROM users u JOIN users v USING(id)) x",
            pii_config=pii_block,
            dialect="duckdb",
        )
        assert a_safe.violations == []

        # Real SQLite end-to-end execution checks
        dsn = self._make_r2_sqlite_db(tmp_path)
        cfg = Config(dsn=dsn, dialect="sqlite", pii=pii_redact)
        backend = DirectBackend(dsn=dsn)
        await backend.connect()
        try:
            for sql in (sql_sqlite_dedup, sql_unaliased_expr):
                res = await execute_query(backend, sql, cfg)
                assert res.error is None, f"Unexpected error for {sql}: {res.error}"
                assert res.columns == ["contact"]
                assert res.rows == [["[REDACTED]"]]
                assert "alice@example.com" not in str(res.rows)
        finally:
            await backend.close()

    # P1 Finding 2: Sandwiched wildcard expressions & JOIN ... USING / NATURAL JOIN
    @pytest.mark.asyncio
    async def test_r2_f2_sandwiched_wildcards_and_using_natural_joins(self, tmp_path):
        pii = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")
        dsn = self._make_r2_sqlite_db(tmp_path)
        cfg = Config(dsn=dsn, dialect="sqlite", pii=pii)

        # 2a: Explicit restricted expression sandwiched between two wildcards `u.*` and `a.*`
        sql_sandwich = "SELECT u.*, u.email AS contact, a.* FROM users u CROSS JOIN a"
        a_sw = analyze_sql_pii(sql_sandwich, pii_config=pii, dialect="sqlite")
        assert a_sw.redacted_from_end_offsets == set()
        assert "contact" in a_sw.unpositioned_redacted_names
        assert "email" in a_sw.wildcard_restricted_names

        # Unaliased sandwiched expression handled conservatively
        sql_sandwich_unaliased = "SELECT u.*, LOWER(u.email), a.* FROM users u CROSS JOIN a"
        a_sw_u = analyze_sql_pii(sql_sandwich_unaliased, pii_config=pii, dialect="sqlite")
        assert a_sw_u.redacted_from_end_offsets == set()
        assert a_sw_u.unpositioned_spans != []

        # 2b: SELECT * over CTEs joined with USING(id) or NATURAL JOIN
        sql_using = (
            "WITH x AS (SELECT id FROM a), y AS (SELECT id, email FROM users) "
            "SELECT * FROM x JOIN y USING(id)"
        )
        a_using = analyze_sql_pii(sql_using, pii_config=pii, dialect="sqlite")
        assert a_using.redacted_output_indices == set()
        assert "email" in a_using.unpositioned_redacted_names

        sql_natural = (
            "WITH x AS (SELECT id FROM a), y AS (SELECT id, email FROM users) "
            "SELECT * FROM x NATURAL JOIN y"
        )
        a_nat = analyze_sql_pii(sql_natural, pii_config=pii, dialect="sqlite")
        assert a_nat.redacted_output_indices == set()
        assert "email" in a_nat.unpositioned_redacted_names

        # Real SQLite execution verifies exact cells redacted and unrelated columns preserved
        backend = DirectBackend(dsn=dsn)
        await backend.connect()
        try:
            res_sw = await execute_query(backend, sql_sandwich, cfg)
            assert res_sw.error is None
            assert res_sw.columns == ["id", "email", "contact", "id", "other"]
            assert res_sw.rows == [[1, "[REDACTED]", "[REDACTED]", 1, "public-note"]]
            assert "alice@example.com" not in str(res_sw.rows)

            res_sw_u = await execute_query(backend, sql_sandwich_unaliased, cfg)
            assert res_sw_u.error is None
            assert "alice@example.com" not in str(res_sw_u.rows)

            res_using = await execute_query(backend, sql_using, cfg)
            assert res_using.error is None
            assert res_using.columns == ["id", "email"]
            assert res_using.rows == [[1, "[REDACTED]"]]

            res_nat = await execute_query(backend, sql_natural, cfg)
            assert res_nat.error is None
            assert res_nat.columns == ["id", "email"]
            assert res_nat.rows == [[1, "[REDACTED]"]]
        finally:
            await backend.close()

    # P1 Finding 3: DuckDB LATERAL references and base-table alias list with EXCLUDE
    def test_r2_f3_lateral_references_and_aliased_table_exclude(self):
        pii_block = self._cfg({"users": ["email"]}, enforcement="block", redaction="none")
        pii_redact = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")

        # 3a: LATERAL subquery referencing sibling FROM alias `u.email`
        sql_lat = "SELECT x.c FROM users u CROSS JOIN LATERAL (SELECT u.email AS c) x"
        a_lat = analyze_sql_pii(sql_lat, pii_config=pii_block, dialect="duckdb")
        assert len(a_lat.violations) == 1
        assert a_lat.violations[0].table == "users"
        assert a_lat.violations[0].column == "email"
        assert a_lat.redacted_output_indices == {0}
        checked_lat = check_query(sql_lat, Config(dialect="duckdb", pii=pii_block))
        assert checked_lat.error is not None
        assert "Blocked by PII / restricted-column policy:" in checked_lat.error

        red_lat, _, _ = apply_redaction(
            ["c"], [["alice@example.com"]], None, a_lat, pii_redact
        )
        assert red_lat == [["[REDACTED]"]]

        # Additional LATERAL variants: unqualified ref, column alias list, CTE consumer alias, UNNEST
        for sql in [
            "SELECT x.c FROM users u CROSS JOIN LATERAL (SELECT email AS c) x",
            "SELECT x.d FROM users u CROSS JOIN LATERAL (SELECT u.email) AS x(d)",
            (
                "WITH cte AS (SELECT id, email FROM users) "
                "SELECT x.v FROM cte AS c(k, e) CROSS JOIN LATERAL (SELECT c.e AS v) x"
            ),
            "SELECT t.c FROM users u CROSS JOIN LATERAL UNNEST([u.email]) AS t(c)",
        ]:
            a_v = analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb")
            assert len(a_v.violations) >= 1, f"Expected LATERAL violation for: {sql}"
            assert a_v.redacted_output_indices == {0}

        # Safe LATERAL referencing only non-restricted column stays clean
        a_lat_safe = analyze_sql_pii(
            "SELECT x.c FROM users u CROSS JOIN LATERAL (SELECT u.id AS c) x",
            pii_config=pii_block,
            dialect="duckdb",
        )
        assert a_lat_safe.violations == []

        # 3b: EXCLUDE (email) on base table with explicit column alias list `users AS u(email, contact)`
        sql_alias_excl = "SELECT * EXCLUDE (email) FROM users AS u(email, contact)"
        a_ae = analyze_sql_pii(sql_alias_excl, pii_config=pii_block, dialect="duckdb")
        assert len(a_ae.violations) >= 1
        assert "contact" in a_ae.unpositioned_redacted_names
        checked_ae = check_query(sql_alias_excl, Config(dialect="duckdb", pii=pii_block))
        assert checked_ae.error is not None
        assert "Blocked by PII / restricted-column policy:" in checked_ae.error

        red_ae, _, red_cols_ae = apply_redaction(
            ["contact"], [["alice@example.com"]], None, a_ae, pii_redact
        )
        assert red_ae == [["[REDACTED]"]]
        assert red_cols_ae == ["contact"]

        # Control: EXCLUDE (email) WITHOUT explicit column alias list remains allowed
        a_excl_ok = analyze_sql_pii(
            "SELECT * EXCLUDE (email) FROM users u",
            pii_config=pii_block,
            dialect="duckdb",
        )
        assert a_excl_ok.violations == []

    # P1 Finding 4: Nested COLUMNS(...) and UNION ALL BY NAME with unaliased expression
    def test_r2_f4_nested_columns_and_union_all_by_name(self):
        pii_block = self._cfg({"users": ["email"]}, enforcement="block", redaction="none")
        pii_redact = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")

        # 4a: Nested COLUMNS('email') AS contact wrapped in outer SELECT *
        sql_nested_cols = "SELECT * FROM (SELECT COLUMNS('email') AS contact FROM users) x"
        a_nc = analyze_sql_pii(sql_nested_cols, pii_config=pii_block, dialect="duckdb")
        assert len(a_nc.violations) >= 1
        assert "contact" in a_nc.unpositioned_redacted_names
        assert "email" in a_nc.wildcard_restricted_names
        red_nc, _, _ = apply_redaction(
            ["contact"], [["alice@example.com"]], None, a_nc, pii_redact
        )
        assert red_nc == [["[REDACTED]"]]

        # Nested COLUMNS(...) after a leading safe column preserves `id` and redacts `contact`
        sql_nested_cols2 = (
            "SELECT * FROM (SELECT id, COLUMNS('email') AS contact FROM users) x"
        )
        a_nc2 = analyze_sql_pii(sql_nested_cols2, pii_config=pii_redact, dialect="duckdb")
        red_nc2, _, _ = apply_redaction(
            ["id", "contact"], [[1, "alice@example.com"]], None, a_nc2, pii_redact
        )
        assert red_nc2 == [[1, "[REDACTED]"]]

        # Nested unaliased dynamic expression `LOWER(COLUMNS('email'))` also redacted
        sql_nested_dyn = "SELECT * FROM (SELECT LOWER(COLUMNS('email')) FROM users) x"
        a_nd = analyze_sql_pii(sql_nested_dyn, pii_config=pii_redact, dialect="duckdb")
        red_nd, _, _ = apply_redaction(
            ["lower(email)"], [["alice@example.com"]], None, a_nd, pii_redact
        )
        assert red_nd == [["[REDACTED]"]]

        # 4b: UNION ALL BY NAME matching explicit alias to unaliased expression `LOWER(email)`
        sql_ubn = (
            'SELECT other AS "lower(email)" FROM a '
            "UNION ALL BY NAME "
            "SELECT LOWER(email) FROM users"
        )
        a_ubn = analyze_sql_pii(sql_ubn, pii_config=pii_redact, dialect="duckdb")
        assert len(a_ubn.violations) == 1
        assert a_ubn.redacted_output_indices == {0}
        assert "lower(email)" in a_ubn.redacted_output_names

        red_ubn, _, red_cols_ubn = apply_redaction(
            ["lower(email)"],
            [["public-note"], ["alice@example.com"]],
            None,
            a_ubn,
            pii_redact,
        )
        assert red_ubn == [["[REDACTED]"], ["[REDACTED]"]]
        assert red_cols_ubn == ["lower(email)"]

        # Reversed branch order and outer SELECT * wrapper also preserve redaction
        sql_ubn_rev = (
            "SELECT * FROM ("
            "SELECT LOWER(email) FROM users "
            "UNION ALL BY NAME "
            'SELECT other AS "lower(email)" FROM a'
            ") z"
        )
        a_ubn_rev = analyze_sql_pii(sql_ubn_rev, pii_config=pii_redact, dialect="duckdb")
        red_ubn_rev, _, _ = apply_redaction(
            ["lower(email)"],
            [["alice@example.com"], ["public-note"]],
            None,
            a_ubn_rev,
            pii_redact,
        )
        assert red_ubn_rev == [["[REDACTED]"], ["[REDACTED]"]]

    # P1 Finding 5: Structured MCP rows with reversed key order or collapsed duplicate aliases
    @pytest.mark.asyncio
    async def test_r2_f5_mcp_reordered_and_collapsed_dict_rows(self):
        pii = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")
        cfg = Config(dialect="sqlite", pii=pii)

        # 5a: Reversed key order in dict rows (`[{"email": ..., "id": 1}]`) for `SELECT id, email FROM users`
        call_reversed = SimpleNamespace(
            content=[
                SimpleNamespace(
                    text=json.dumps([{"email": "alice@example.com", "id": 1}])
                )
            ],
            structured_content=None,
            is_error=False,
        )
        parsed_rev = _parse_execution_result(call_reversed, max_rows=100, elapsed_ms=3)
        assert parsed_rev.columns == ["email", "id"]
        res_rev = await execute_query(
            _StructuredResultBackend(parsed_rev), "SELECT id, email FROM users", cfg
        )
        assert res_rev.error is None
        assert res_rev.columns == ["email", "id"]
        assert res_rev.rows == [["[REDACTED]", 1]]
        assert "alice@example.com" not in str(res_rev.rows)

        # 5b: Collapsed duplicate alias keys (`[{"id": "alice@example.com"}]`) for `SELECT a.id, u.email AS id`
        sql_dup = "SELECT a.id, u.email AS id FROM a JOIN users u USING(id)"
        call_collapsed = SimpleNamespace(
            content=[SimpleNamespace(text=json.dumps([{"id": "alice@example.com"}]))],
            structured_content=None,
            is_error=False,
        )
        parsed_col = _parse_execution_result(call_collapsed, max_rows=100, elapsed_ms=3)
        assert parsed_col.columns == ["id"]
        res_col = await execute_query(
            _StructuredResultBackend(parsed_col), sql_dup, cfg
        )
        assert res_col.error is None
        assert res_col.columns == ["id"]
        assert res_col.rows == [["[REDACTED]"]]

        # Case 1 JSON with explicit duplicate `columns: ["id", "id"]` + dict row must not leak either
        call_dup_case1 = SimpleNamespace(
            content=[
                SimpleNamespace(
                    text=json.dumps(
                        {"columns": ["id", "id"], "rows": [{"id": "alice@example.com"}]}
                    )
                )
            ],
            structured_content=None,
            is_error=False,
        )
        parsed_dup_c1 = _parse_execution_result(call_dup_case1, max_rows=100, elapsed_ms=3)
        res_dup_c1 = await execute_query(
            _StructuredResultBackend(parsed_dup_c1), sql_dup, cfg
        )
        assert res_dup_c1.error is None
        assert "alice@example.com" not in str(res_dup_c1.rows)
        assert res_dup_c1.rows == [["[REDACTED]"]]

        # Misaligned unaliased expression whose column name cannot be matched redacts conservatively
        a_unmatched = analyze_sql_pii(
            "SELECT id, LOWER(email) FROM users", pii_config=pii, dialect="sqlite"
        )
        red_unmatched, _, _ = apply_redaction(
            ["expr_0", "id"], [["alice@example.com", 1]], None, a_unmatched, pii
        )
        assert "alice@example.com" not in str(red_unmatched)
        assert red_unmatched == [["[REDACTED]", "[REDACTED]"]]

        # Control: properly aligned duplicate alias rows (`["id", "id"]`, `[[1, "alice@..."]]`)
        # still redact ONLY index 1
        a_dup = analyze_sql_pii(sql_dup, pii_config=pii, dialect="sqlite")
        red_aligned, _, _ = apply_redaction(
            ["id", "id"], [[1, "alice@example.com"]], None, a_dup, pii
        )
        assert red_aligned == [[1, "[REDACTED]"]]

    # P1 Finding 6: Auth-classified errors and preflight diagnostics sanitize restricted values
    @pytest.mark.asyncio
    async def test_r2_f6_auth_classification_and_preflight_sanitization(self):
        # 6a: Data / conversion errors containing "unauthorized" must NOT be classified as auth
        class ConversionException(Exception):
            pass

        class InvalidTextRepresentation(Exception):
            pgcode = "22P02"

        class DataError(Exception):
            pass

        conv_err = ConversionException(
            "Conversion Error: Could not convert string 'unauthorized@example.com' to INT32"
        )
        pg_cast_err = InvalidTextRepresentation(
            'invalid input syntax for type integer: "unauthorized@example.com"'
        )
        sa_data_err = DataError("Could not convert 'unauthorized@example.com'")
        wrapped_runtime_err = RuntimeError(
            "Conversion Error: Could not convert string 'unauthorized@example.com' to INT32"
        )

        assert _is_auth_failure(conv_err) is False
        assert _is_auth_failure(pg_cast_err) is False
        assert _is_auth_failure(sa_data_err) is False
        assert _is_auth_failure(wrapped_runtime_err) is False

        # Genuine auth errors remain classified as auth
        class AuthenticationError(Exception):
            pass

        assert _is_auth_failure(AuthenticationError("bad token")) is True
        assert _is_auth_failure(RuntimeError("HTTP 401 Unauthorized")) is True

        # BackendAuthError during execute_query is ALSO sanitized when restricted columns are referenced
        secret_auth = "unauthorized@example.com"
        pii = self._cfg({"users": ["email"]}, enforcement="warn", redaction="none")
        cfg = Config(dialect="duckdb", pii=pii)

        captured_logs: list[str] = []
        sink_id = logger.add(lambda msg: captured_logs.append(str(msg)), level="WARNING")
        try:
            auth_backend = _PreflightMockBackend(
                execute_error=BackendAuthError(
                    f"Conversion Error: Could not convert string '{secret_auth}' to INT32"
                )
            )
            for sql in (
                "SELECT CAST(email AS INTEGER) FROM users",
                "SELECT id FROM users WHERE CAST(email AS INTEGER) = 1",
            ):
                with pytest.raises(BackendAuthError) as exc_info:
                    await execute_query(auth_backend, sql, cfg)
                assert secret_auth not in str(exc_info.value)
                assert "redacted" in str(exc_info.value).lower()

            # 6b: Returned PreflightEstimate.diagnostic sanitized for projected AND WHERE-only queries
            cfg_pf = Config(
                dialect="postgres",
                pii=pii,
                preflight=PreflightConfig(enabled=True, warn_rows=1000),
            )
            secret_pf = "alice@example.com"
            pf_diag_backend = _PreflightMockBackend(
                preflight_estimate=PreflightEstimate(
                    supported=False,
                    engine="postgres",
                    diagnostic=(
                        "PostgreSQL pre-flight EXPLAIN failed and was skipped: "
                        f'invalid input syntax for type integer: "{secret_pf}"'
                    ),
                )
            )
            for sql in (
                "SELECT CAST(email AS INTEGER) FROM users",
                "SELECT id FROM users WHERE CAST(email AS INTEGER) = 1",
            ):
                res_pf = await execute_query(pf_diag_backend, sql, cfg_pf)
                assert res_pf.preflight is not None
                assert res_pf.preflight.supported is False
                assert secret_pf not in res_pf.preflight.diagnostic
                assert "redacted" in res_pf.preflight.diagnostic.lower()

            # Unrestricted table keeps original preflight diagnostic
            res_public_pf = await execute_query(
                pf_diag_backend, "SELECT id FROM public_tbl", cfg_pf
            )
            assert res_public_pf.preflight is not None
            assert secret_pf in res_public_pf.preflight.diagnostic

            # 6c: Raised preflight exceptions (regular AND BackendAuthError) on WHERE-only restricted query
            pf_raise_backend = _PreflightMockBackend(
                preflight_error=RuntimeError(
                    f'EXPLAIN failed for value "{secret_pf}"'
                )
            )
            checked_where = check_query(
                "SELECT id FROM users WHERE CAST(email AS INTEGER) = 1", cfg_pf
            )
            assert checked_where.pii_violations == []
            assert checked_where.assumptions is not None
            assert "email" in checked_where.assumptions.referenced_restricted_columns

            checked_after_pf = await run_preflight_check(
                pf_raise_backend, checked_where, cfg_pf
            )
            assert checked_after_pf.preflight is not None
            assert secret_pf not in checked_after_pf.preflight.diagnostic
            assert "redacted" in checked_after_pf.preflight.diagnostic.lower()

            pf_auth_backend = _PreflightMockBackend(
                preflight_error=BackendAuthError(
                    f'EXPLAIN failed with "{secret_auth}"'
                )
            )
            with pytest.raises(BackendAuthError) as pf_auth_exc:
                await run_preflight_check(pf_auth_backend, checked_where, cfg_pf)
            assert secret_auth not in str(pf_auth_exc.value)
            assert "redacted" in str(pf_auth_exc.value).lower()

            assert all(
                secret_auth not in entry and secret_pf not in entry
                for entry in captured_logs
            )
        finally:
            logger.remove(sink_id)


# ---------------------------------------------------------------------------
# 8. Round-3 Review Regression Tests (5 P1 + 1 P2 Findings)
# ---------------------------------------------------------------------------


class TestCodexRound3PiiFixes:
    """Regression tests for all 6 findings from Codex round-3 review on PR #49."""

    @staticmethod
    def _cfg(
        restricted: dict[str, list[str]],
        *,
        enforcement: str = "warn",
        redaction: str = "redact",
    ) -> PiiConfig:
        return PiiConfig(
            enabled=True,
            enforcement=enforcement,
            redaction=redaction,
            restricted_columns=restricted,
        )

    @staticmethod
    def _make_r3_sqlite_db(tmp_path) -> str:
        db_path = tmp_path / "r3_pii.db"
        conn = sqlite3.connect(db_path)
        conn.executescript(
            """
            CREATE TABLE users (
                id INTEGER PRIMARY KEY,
                name TEXT,
                email TEXT
            );
            INSERT INTO users VALUES
                (1, 'Alice', 'alice@example.com');

            CREATE TABLE a (
                id INTEGER PRIMARY KEY,
                other TEXT
            );
            INSERT INTO a VALUES
                (1, 'public-note');
            """
        )
        conn.commit()
        conn.close()
        return f"sqlite:///{db_path}"

    # P1 Finding 1: Positional UNION / INTERSECT / EXCEPT preserves generated column names
    @pytest.mark.asyncio
    async def test_r3_f1_positional_union_preserves_generated_names(self, tmp_path):
        pii_block = self._cfg({"users": ["email"]}, enforcement="block", redaction="none")
        pii_redact = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")

        sql_union = (
            'SELECT "LOWER(email)" AS c '
            "FROM (SELECT LOWER(email) FROM users UNION ALL SELECT other FROM a) z"
        )
        sql_union_right_pii = (
            'SELECT "other || \'\'" AS c '
            "FROM (SELECT other || '' FROM a UNION ALL SELECT email FROM users) z"
        )
        sql_intersect = (
            'SELECT "LOWER(email)" AS c '
            "FROM (SELECT LOWER(email) FROM users INTERSECT SELECT other FROM a) z"
        )
        sql_except = (
            'SELECT "LOWER(email)" AS c '
            "FROM (SELECT LOWER(email) FROM users EXCEPT SELECT other FROM a) z"
        )
        sql_pg_union = (
            "SELECT lower AS c "
            "FROM (SELECT LOWER(email) FROM users UNION ALL SELECT other FROM a) z"
        )

        for sql, dialect in [
            (sql_union, "sqlite"),
            (sql_union_right_pii, "sqlite"),
            (sql_intersect, "sqlite"),
            (sql_except, "sqlite"),
            (sql_pg_union, "postgres"),
        ]:
            analysis = analyze_sql_pii(sql, pii_config=pii_block, dialect=dialect)
            assert len(analysis.violations) >= 1, f"Expected violation for: {sql}"
            assert analysis.redacted_output_indices == {0}
            checked = check_query(sql, Config(dialect=dialect, pii=pii_block))
            assert checked.error is not None
            assert "Blocked by PII / restricted-column policy:" in checked.error

        # Safe control stays clean
        a_safe = analyze_sql_pii(
            'SELECT "LOWER(other)" AS c '
            "FROM (SELECT LOWER(other) FROM a UNION ALL SELECT name FROM users) z",
            pii_config=pii_block,
            dialect="sqlite",
        )
        assert a_safe.violations == []

        # Real SQLite end-to-end execution redacts the projected UNION output
        dsn = self._make_r3_sqlite_db(tmp_path)
        cfg = Config(dsn=dsn, dialect="sqlite", pii=pii_redact)
        backend = DirectBackend(dsn=dsn)
        await backend.connect()
        try:
            res = await execute_query(backend, sql_union, cfg)
            assert res.error is None
            assert res.columns == ["c"]
            assert res.rows == [["[REDACTED]"], ["[REDACTED]"]]
            assert "alice@example.com" not in str(res.rows)
        finally:
            await backend.close()

    # P1 Finding 2: PostgreSQL and engine-specific unaliased expression names
    def test_r3_f2_postgres_and_engine_unaliased_expression_names(self):
        pii_block = self._cfg({"users": ["email"]}, enforcement="block", redaction="none")
        pii_redact = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")

        cases = [
            ("SELECT lower AS c FROM (SELECT LOWER(email) FROM users) x", "postgres"),
            ("SELECT upper AS c FROM (SELECT UPPER(email) FROM users) x", "postgres"),
            ("SELECT coalesce AS c FROM (SELECT COALESCE(email, '') FROM users) x", "postgres"),
            ("SELECT concat AS c FROM (SELECT CONCAT(email, '') FROM users) x", "postgres"),
            ("SELECT substr AS c FROM (SELECT SUBSTR(email, 1, 3) FROM users) x", "postgres"),
            ("SELECT substring AS c FROM (SELECT SUBSTRING(email, 1, 3) FROM users) x", "postgres"),
            ("SELECT trim AS c FROM (SELECT TRIM(email) FROM users) x", "postgres"),
            ("SELECT left AS c FROM (SELECT LEFT(email, 3) FROM users) x", "postgres"),
            ("SELECT right AS c FROM (SELECT RIGHT(email, 3) FROM users) x", "postgres"),
            ("SELECT md5 AS c FROM (SELECT MD5(email) FROM users) x", "postgres"),
            ("SELECT to_json AS c FROM (SELECT TO_JSON(u) FROM users u) x", "postgres"),
            ("SELECT row_to_json AS c FROM (SELECT ROW_TO_JSON(u) FROM users u) x", "postgres"),
            ('SELECT "case" AS c FROM (SELECT CASE WHEN true THEN email END FROM users) x', "postgres"),
            ('SELECT "?column?" AS c FROM (SELECT email || \'\' FROM users) x', "postgres"),
            ("SELECT email AS c FROM (SELECT CAST(email AS TEXT) FROM users) x", "postgres"),
            ("SELECT email AS c FROM (SELECT email::varchar FROM users) x", "postgres"),
            ("SELECT text AS c FROM (SELECT CAST(email || '' AS TEXT) FROM users) x", "postgres"),
            ("SELECT varchar AS c FROM (SELECT (email || '')::varchar FROM users) x", "postgres"),
            ("SELECT lower AS c FROM (SELECT CAST(LOWER(email) AS TEXT) FROM users) x", "postgres"),
            ("SELECT \"(email || '')\" AS c FROM (SELECT email || '' FROM users) x", "duckdb"),
        ]

        for sql, dialect in cases:
            analysis = analyze_sql_pii(sql, pii_config=pii_block, dialect=dialect)
            assert len(analysis.violations) >= 1, f"Expected violation for: {sql}"
            assert analysis.redacted_output_indices == {0}, f"Expected ordinal 0 for: {sql}"
            checked = check_query(sql, Config(dialect=dialect, pii=pii_block))
            assert checked.error is not None
            assert "Blocked by PII / restricted-column policy:" in checked.error

            red_rows, _, red_cols = apply_redaction(
                ["c"], [["alice@example.com"]], None, analysis, pii_redact
            )
            assert red_rows == [["[REDACTED]"]]
            assert red_cols == ["c"]

        # Safe non-restricted expression remains clean
        a_safe = analyze_sql_pii(
            "SELECT lower AS c FROM (SELECT LOWER(name) FROM users) x",
            pii_config=pii_block,
            dialect="postgres",
        )
        assert a_safe.violations == []

    # P1 Finding 3: Correlated VALUES, UNNEST, and DuckDB implicit lateral derived tables
    def test_r3_f3_correlated_values_unnest_and_implicit_lateral(self):
        pii_block = self._cfg({"users": ["email"]}, enforcement="block", redaction="none")
        pii_redact = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")

        must_flag = [
            ("SELECT x.c FROM users u CROSS JOIN LATERAL (VALUES (u.email)) AS x(c)", "postgres"),
            ("SELECT x.column1 FROM users u CROSS JOIN LATERAL (VALUES (u.email)) AS x", "postgres"),
            ("SELECT x.c FROM users u, (VALUES (u.email)) AS x(c)", "duckdb"),
            ("SELECT x.c FROM (VALUES ((SELECT email FROM users LIMIT 1))) AS x(c)", "postgres"),
            ("SELECT t.c FROM users u CROSS JOIN UNNEST(ARRAY[u.email]) AS t(c)", "postgres"),
            ("SELECT t.c FROM users u, UNNEST([u.email]) AS t(c)", "duckdb"),
            ("SELECT c FROM users u CROSS JOIN UNNEST(ARRAY[u.email]) AS c", "postgres"),
            ("SELECT unnest FROM users u CROSS JOIN UNNEST(ARRAY[u.email])", "postgres"),
            ("SELECT t.c FROM users u LEFT JOIN UNNEST(ARRAY[u.email]) AS t(c) ON TRUE", "postgres"),
            ("SELECT x.c FROM users u, (SELECT u.email AS c) x", "duckdb"),
            ("SELECT x.c FROM users u, (SELECT email AS c) x", "duckdb"),
            ("SELECT x.c FROM users u, (SELECT y.c FROM (SELECT u.email AS c) y) x", "duckdb"),
            (
                "SELECT x.c FROM users u, (SELECT u.email AS c UNION ALL SELECT 'ok' AS c) x",
                "duckdb",
            ),
        ]
        for sql, dialect in must_flag:
            analysis = analyze_sql_pii(sql, pii_config=pii_block, dialect=dialect)
            assert len(analysis.violations) >= 1, f"Expected violation for: {sql}"
            assert analysis.redacted_output_indices == {0}, f"Expected ordinal 0 for: {sql}"
            checked = check_query(sql, Config(dialect=dialect, pii=pii_block))
            assert checked.error is not None
            assert "Blocked by PII / restricted-column policy:" in checked.error

        # Positional precision on multi-column VALUES: only the restricted slot is redacted
        a_multi = analyze_sql_pii(
            "SELECT x.k, x.c FROM users u CROSS JOIN LATERAL (VALUES (u.id, u.email)) AS x(k, c)",
            pii_config=pii_redact,
            dialect="postgres",
        )
        assert a_multi.redacted_output_indices == {1}
        red_multi, _, _ = apply_redaction(
            ["k", "c"], [[1, "alice@example.com"]], None, a_multi, pii_redact
        )
        assert red_multi == [[1, "[REDACTED]"]]

        # Safe controls must not false-positive (including CTE isolation from outer FROM)
        must_be_clean = [
            ("SELECT x.c FROM users u CROSS JOIN LATERAL (VALUES (u.id)) AS x(c)", "postgres"),
            ("SELECT x.k FROM users u CROSS JOIN LATERAL (VALUES (u.id, u.email)) AS x(k, c)", "postgres"),
            ("SELECT t.c FROM users u CROSS JOIN UNNEST(ARRAY[u.id]) AS t(c)", "postgres"),
            ("SELECT x.c FROM users u, (SELECT u.id AS c) x", "duckdb"),
            ("WITH cte AS (SELECT email FROM a) SELECT cte.email FROM users u JOIN cte ON 1=1", "duckdb"),
        ]
        for sql, dialect in must_be_clean:
            analysis = analyze_sql_pii(sql, pii_config=pii_block, dialect=dialect)
            assert analysis.violations == [], f"Unexpected violation for {sql}: {analysis.violations}"

    # P1 Finding 4: UNION BY NAME parenthesized generated names + conservative redaction fallback
    def test_r3_f4_union_by_name_parenthesized_and_conservative_fallback(self):
        pii = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")

        sql = "SELECT * FROM a UNION ALL BY NAME SELECT email || '' FROM users"
        analysis = analyze_sql_pii(sql, pii_config=pii, dialect="duckdb")
        assert len(analysis.violations) == 1
        assert "(email || '')" in analysis.unpositioned_redacted_names

        # DuckDB actual runtime column name `(email || '')` redacts precisely
        red_exact, _, red_cols_exact = apply_redaction(
            ["id", "other", "(email || '')"],
            [[1, "public-note", None], [None, None, "alice@example.com"]],
            None,
            analysis,
            pii,
        )
        assert red_exact == [[1, "public-note", None], [None, None, "[REDACTED]"]]
        assert red_cols_exact == ["(email || '')"]

        # Unexpected engine generated column name triggers conservative redaction (no plaintext leak)
        red_unknown, _, _ = apply_redaction(
            ["id", "other", "engine_expr_0"],
            [[1, "public-note", "alice@example.com"]],
            None,
            analysis,
            pii,
        )
        assert "alice@example.com" not in str(red_unknown)
        assert red_unknown == [["[REDACTED]", "[REDACTED]", "[REDACTED]"]]

        # Provably unrestricted explicit slots remain preserved while unknown columns are redacted
        sql_mixed = (
            "SELECT id, other FROM a "
            "UNION ALL BY NAME SELECT * FROM b "
            "UNION ALL BY NAME SELECT email || '' FROM users"
        )
        a_mixed = analyze_sql_pii(sql_mixed, pii_config=pii, dialect="duckdb")
        red_mixed, _, _ = apply_redaction(
            ["id", "other", "b_col", "engine_expr_0"],
            [[1, "public-note", "b-val", "alice@example.com"]],
            None,
            a_mixed,
            pii,
        )
        assert "alice@example.com" not in str(red_mixed)
        assert red_mixed == [[1, "public-note", "[REDACTED]", "[REDACTED]"]]

    # P1 Finding 5: Reordered MCP expressions and case-distinct aliases
    @pytest.mark.asyncio
    async def test_r3_f5_reordered_expressions_and_case_distinct_aliases(self):
        pii = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")

        # 5a: Reordered unaliased expressions `SELECT id + 1, LOWER(email) FROM users`
        sql_expr = "SELECT id + 1, LOWER(email) FROM users"
        a_expr = analyze_sql_pii(sql_expr, pii_config=pii, dialect="duckdb")
        red_rev_expr, _, red_cols_expr = apply_redaction(
            ["lower(email)", "id + 1"],
            [["alice@example.com", 2]],
            None,
            a_expr,
            pii,
        )
        assert red_rev_expr == [["[REDACTED]", 2]]
        assert red_cols_expr == ["lower(email)"]

        # Aligned unaliased expressions still redact only ordinal 1
        red_ok_expr, _, _ = apply_redaction(
            ["id + 1", "lower(email)"],
            [[2, "alice@example.com"]],
            None,
            a_expr,
            pii,
        )
        assert red_ok_expr == [[2, "[REDACTED]"]]

        # End-to-end through MCP proxy dict rows with reversed keys
        call_expr = SimpleNamespace(
            content=[
                SimpleNamespace(
                    text=json.dumps([{"lower(email)": "alice@example.com", "id + 1": 2}])
                )
            ],
            structured_content=None,
            is_error=False,
        )
        parsed_expr = _parse_execution_result(call_expr, max_rows=100, elapsed_ms=2)
        res_expr = await execute_query(
            _StructuredResultBackend(parsed_expr),
            sql_expr,
            Config(dialect="duckdb", pii=pii),
        )
        assert res_expr.error is None
        assert res_expr.columns == ["lower(email)", "id + 1"]
        assert res_expr.rows == [["[REDACTED]", 2]]

        # 5b: Reordered case-distinct aliases `SELECT a.id AS "ID", u.email AS "id"`
        sql_case = 'SELECT a.id AS "ID", u.email AS "id" FROM a JOIN users u USING(id)'
        a_case = analyze_sql_pii(sql_case, pii_config=pii, dialect="postgres")

        red_rev_case, _, red_cols_case = apply_redaction(
            ["id", "ID"],
            [["alice@example.com", 1]],
            None,
            a_case,
            pii,
        )
        assert red_rev_case == [["[REDACTED]", 1]]
        assert red_cols_case == ["id"]

        # Aligned case-distinct aliases redact only ordinal 1 (`"id"`) and preserve `"ID"`
        red_ok_case, _, _ = apply_redaction(
            ["ID", "id"],
            [[1, "alice@example.com"]],
            None,
            a_case,
            pii,
        )
        assert red_ok_case == [[1, "[REDACTED]"]]

        # End-to-end through MCP proxy Case-1 JSON with explicit columns + dict row
        call_case = SimpleNamespace(
            content=[
                SimpleNamespace(
                    text=json.dumps(
                        {
                            "columns": ["id", "ID"],
                            "rows": [{"id": "alice@example.com", "ID": 1}],
                        }
                    )
                )
            ],
            structured_content=None,
            is_error=False,
        )
        parsed_case = _parse_execution_result(call_case, max_rows=100, elapsed_ms=2)
        assert parsed_case.columns == ["id", "ID"]
        assert parsed_case.rows == [["alice@example.com", 1]]
        res_case = await execute_query(
            _StructuredResultBackend(parsed_case),
            sql_case,
            Config(dialect="postgres", pii=pii),
        )
        assert res_case.error is None
        assert res_case.columns == ["id", "ID"]
        assert res_case.rows == [["[REDACTED]", 1]]

    # P2 Finding 6: MCP preserves distinct case-variant columns even when PII is disabled
    @pytest.mark.asyncio
    async def test_r3_f6_mcp_preserves_case_distinct_columns_with_pii_disabled(self):
        call_case = SimpleNamespace(
            content=[
                SimpleNamespace(
                    text=json.dumps({"columns": ["ID", "id"], "rows": [{"ID": 7, "id": 8}]})
                )
            ],
            structured_content=None,
            is_error=False,
        )
        parsed = _parse_execution_result(call_case, max_rows=100, elapsed_ms=1)
        assert parsed.columns == ["ID", "id"]
        assert parsed.rows == [[7, 8]]

        res = await execute_query(
            _StructuredResultBackend(parsed),
            'SELECT a.id AS "ID", b.id AS "id" FROM a JOIN b USING(id)',
            Config(dialect="postgres"),  # PII disabled
        )
        assert res.error is None
        assert res.columns == ["ID", "id"]
        assert res.rows == [[7, 8]]


# ---------------------------------------------------------------------------
# 9. Round-4 Review Regression Tests (5 P1 Findings)
# ---------------------------------------------------------------------------


class TestCodexRound4PiiFixes:
    """Regression tests for all 5 P1 findings from Codex round-4 review on PR #49."""

    @staticmethod
    def _cfg(
        restricted: dict[str, list[str]],
        *,
        enforcement: str = "warn",
        redaction: str = "redact",
    ) -> PiiConfig:
        return PiiConfig(
            enabled=True,
            enforcement=enforcement,
            redaction=redaction,
            restricted_columns=restricted,
        )

    # P1 Finding 1: DuckDB quoted expression names bypass enforcement
    def test_r4_f1_duckdb_quoted_expression_names(self):
        pii_block = self._cfg({"users": ["email"]}, enforcement="block", redaction="none")
        pii_redact = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")

        cases = [
            (
                'SELECT "lower(email)" AS c '
                'FROM (SELECT lower("email") FROM users UNION ALL SELECT other FROM a) z'
            ),
            'SELECT "lower(email)" AS c FROM (SELECT lower("email") FROM users) z',
            'SELECT "(email || \'\')" AS c FROM (SELECT "email" || \'\' FROM users) z',
            'SELECT "cast(email as varchar)" AS c FROM (SELECT CAST("email" AS TEXT) FROM users) z',
            'SELECT "lower(u.email)" AS c FROM (SELECT lower("u"."email") FROM users u) z',
        ]
        for sql in cases:
            analysis = analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb")
            assert len(analysis.violations) >= 1, f"Expected violation for: {sql}"
            assert analysis.redacted_output_indices == {0}, f"Expected ordinal 0 for: {sql}"

            checked = check_query(sql, Config(dialect="duckdb", pii=pii_block))
            assert checked.error is not None
            assert "Blocked by PII / restricted-column policy:" in checked.error

            red_rows, _, red_cols = apply_redaction(
                ["c"], [["canary@example.com"]], None, analysis, pii_redact
            )
            assert red_rows == [["[REDACTED]"]]
            assert red_cols == ["c"]

        # Safe control stays clean
        a_safe = analyze_sql_pii(
            'SELECT "lower(name)" AS c '
            'FROM (SELECT lower("name") FROM users UNION ALL SELECT other FROM a) z',
            pii_config=pii_block,
            dialect="duckdb",
        )
        assert a_safe.violations == []

    # P1 Finding 2: PostgreSQL generated expression names (CASE ELSE, Window, Filter, Subquery, etc.)
    def test_r4_f2_postgres_generated_expression_names(self):
        pii_block = self._cfg({"users": ["email"]}, enforcement="block", redaction="none")
        pii_redact = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")

        must_flag = [
            "SELECT email AS c FROM (SELECT CASE WHEN false THEN name ELSE email END FROM users) x",
            "SELECT name AS c FROM (SELECT CASE WHEN true THEN email ELSE name END FROM users) x",
            "SELECT lower AS c FROM (SELECT CASE WHEN false THEN name ELSE LOWER(email) END FROM users) x",
            "SELECT max AS c FROM (SELECT MAX(email) OVER () FROM users) x",
            "SELECT lower AS c FROM (SELECT (SELECT LOWER(email)) FROM users) x",
            "SELECT lower AS c FROM (SELECT (SELECT LOWER(email) UNION ALL SELECT name) FROM users) x",
            "SELECT max AS c FROM (SELECT MAX(email) FILTER (WHERE id > 0) FROM users) x",
            "SELECT max AS c FROM (SELECT MAX(email) FILTER (WHERE id > 0) OVER () FROM users) x",
            "SELECT first_value AS c FROM (SELECT FIRST_VALUE(email) IGNORE NULLS OVER () FROM users) x",
            "SELECT percentile_disc AS c FROM (SELECT PERCENTILE_DISC(0.5) WITHIN GROUP (ORDER BY email) FROM users) x",
            'SELECT email AS c FROM (SELECT email COLLATE "C" FROM users) x',
            "SELECT array AS c FROM (SELECT (ARRAY[email])[1] FROM users) x",
            "SELECT \"?column?\" AS c FROM (SELECT to_jsonb(u) ->> 'email' FROM users u) x",
        ]
        for sql in must_flag:
            analysis = analyze_sql_pii(sql, pii_config=pii_block, dialect="postgres")
            assert len(analysis.violations) >= 1, f"Expected violation for: {sql}"
            assert analysis.redacted_output_indices == {0}, f"Expected ordinal 0 for: {sql}"

            checked = check_query(sql, Config(dialect="postgres", pii=pii_block))
            assert checked.error is not None
            assert "Blocked by PII / restricted-column policy:" in checked.error

            red_rows, _, red_cols = apply_redaction(
                ["c"], [["canary@example.com"]], None, analysis, pii_redact
            )
            assert red_rows == [["[REDACTED]"]]
            assert red_cols == ["c"]

        # Safe controls stay clean
        must_be_clean = [
            "SELECT name AS c FROM (SELECT CASE WHEN false THEN id ELSE name END FROM users) x",
            "SELECT max AS c FROM (SELECT MAX(name) OVER () FROM users) x",
            "SELECT lower AS c FROM (SELECT (SELECT LOWER(name)) FROM users) x",
            "SELECT max AS c FROM (SELECT MAX(name) FILTER (WHERE id > 0) FROM users) x",
        ]
        for sql in must_be_clean:
            a_safe = analyze_sql_pii(sql, pii_config=pii_block, dialect="postgres")
            assert a_safe.violations == [], f"Unexpected violation for {sql}: {a_safe.violations}"

    # P1 Finding 3: DuckDB implicit lateral correlation through nested CTEs
    def test_r4_f3_duckdb_implicit_lateral_nested_ctes(self):
        pii_block = self._cfg({"users": ["email"]}, enforcement="block", redaction="none")
        pii_redact = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")

        must_flag = [
            ("SELECT x.c FROM users u, (WITH t AS (SELECT u.email AS c) SELECT c FROM t) x", "duckdb"),
            ("SELECT x.c FROM users u, (WITH t AS (SELECT email AS c) SELECT c FROM t) x", "duckdb"),
            (
                (
                    "SELECT x.c FROM users u, "
                    "(WITH t1 AS (SELECT u.email AS c), t2 AS (SELECT c FROM t1) SELECT c FROM t2) x"
                ),
                "duckdb",
            ),
            (
                (
                    "SELECT x.c FROM users u, "
                    "(WITH t1 AS (WITH t0 AS (SELECT u.email AS c) SELECT c FROM t0) SELECT c FROM t1) x"
                ),
                "duckdb",
            ),
            (
                "SELECT (WITH t AS (SELECT u.email AS c) SELECT c FROM t) AS c FROM users u",
                "postgres",
            ),
            (
                (
                    "SELECT x.c FROM users u CROSS JOIN LATERAL "
                    "(WITH t AS (SELECT u.email AS c) SELECT c FROM t) x"
                ),
                "postgres",
            ),
            (
                (
                    "SELECT x.c FROM users u, "
                    "(WITH t AS (SELECT u.email AS c UNION ALL SELECT 'ok' AS c) SELECT c FROM t) x"
                ),
                "duckdb",
            ),
            (
                (
                    "SELECT x.c FROM users u, "
                    "(WITH t AS (SELECT (SELECT u.email) AS c) SELECT c FROM t) x"
                ),
                "duckdb",
            ),
            (
                (
                    "SELECT x.c FROM users u, "
                    "(WITH RECURSIVE t AS (SELECT u.email AS c UNION ALL SELECT c FROM t WHERE false) "
                    "SELECT c FROM t) x"
                ),
                "duckdb",
            ),
        ]
        for sql, dialect in must_flag:
            analysis = analyze_sql_pii(sql, pii_config=pii_block, dialect=dialect)
            assert len(analysis.violations) >= 1, f"Expected violation for: {sql}"
            assert analysis.redacted_output_indices == {0}, f"Expected ordinal 0 for: {sql}"

            checked = check_query(sql, Config(dialect=dialect, pii=pii_block))
            assert checked.error is not None
            assert "Blocked by PII / restricted-column policy:" in checked.error

            red_rows, _, red_cols = apply_redaction(
                ["c"], [["canary@example.com"]], None, analysis, pii_redact
            )
            assert red_rows == [["[REDACTED]"]]
            assert red_cols == ["c"]

        # Safe controls must not false-positive (top-level CTE isolation, owning FROM isolation, shadowing)
        must_be_clean = [
            ("WITH cte AS (SELECT email FROM a) SELECT cte.email FROM users u JOIN cte ON 1=1", "duckdb"),
            (
                (
                    "SELECT x.c FROM a, "
                    "(WITH t AS (SELECT email AS c FROM a) SELECT t.c FROM users u JOIN t ON 1=1) x"
                ),
                "duckdb",
            ),
            (
                (
                    "SELECT x.c FROM users u, "
                    "(WITH s AS (SELECT id AS email FROM a), t AS (SELECT email AS c FROM s) SELECT c FROM t) x"
                ),
                "duckdb",
            ),
            ("SELECT x.c FROM users u, (WITH t AS (SELECT u.id AS c) SELECT c FROM t) x", "duckdb"),
        ]
        for sql, dialect in must_be_clean:
            a_safe = analyze_sql_pii(sql, pii_config=pii_block, dialect=dialect)
            assert a_safe.violations == [], f"Unexpected violation for {sql}: {a_safe.violations}"

    # P1 Finding 4: DuckDB UNION BY NAME preserves distinct output columns (`lower` vs `lower(email)`)
    def test_r4_f4_union_by_name_preserves_distinct_columns(self):
        pii_block = self._cfg({"users": ["email"]}, enforcement="block", redaction="none")
        pii_redact = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")

        sql = "SELECT id AS lower FROM users UNION ALL BY NAME SELECT lower(email) FROM users"
        analysis = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        assert len(analysis.violations) == 1
        assert len(analysis.output_slots) == 2
        assert analysis.output_slots[0].output_name == "lower"
        assert analysis.output_slots[0].is_restricted is False
        assert analysis.output_slots[1].output_name is None
        assert analysis.output_slots[1].is_restricted is True
        assert analysis.redacted_output_indices == {1}

        # Aligned DuckDB result: preserves `lower`, redacts ONLY `lower(email)`
        red_aligned, _, red_cols_aligned = apply_redaction(
            ["lower", "lower(email)"],
            [[7, None], [None, "canary"]],
            None,
            analysis,
            pii_redact,
        )
        assert red_aligned == [[7, None], [None, "[REDACTED]"]]
        assert red_cols_aligned == ["lower(email)"]

        # Reordered MCP result: still preserves `lower`, redacts ONLY `lower(email)`
        red_reordered, _, red_cols_reordered = apply_redaction(
            ["lower(email)", "lower"],
            [["canary", None], [None, 7]],
            None,
            analysis,
            pii_redact,
        )
        assert red_reordered == [["[REDACTED]", None], [None, 7]]
        assert red_cols_reordered == ["lower(email)"]

        # Reversed branch order: `lower(email)` first, `id AS lower` second
        sql_rev = "SELECT lower(email) FROM users UNION ALL BY NAME SELECT id AS lower FROM users"
        a_rev = analyze_sql_pii(sql_rev, pii_config=pii_redact, dialect="duckdb")
        assert len(a_rev.output_slots) == 2
        assert a_rev.output_slots[0].is_restricted is True
        assert a_rev.output_slots[1].is_restricted is False
        red_rev_ok, _, _ = apply_redaction(
            ["lower(email)", "lower"],
            [["canary", None], [None, 7]],
            None,
            a_rev,
            pii_redact,
        )
        assert red_rev_ok == [["[REDACTED]", None], [None, 7]]
        red_rev_swap, _, _ = apply_redaction(
            ["lower", "lower(email)"],
            [[7, None], [None, "canary"]],
            None,
            a_rev,
            pii_redact,
        )
        assert red_rev_swap == [[7, None], [None, "[REDACTED]"]]

        # Two distinct unaliased `lower(...)` expressions remain two distinct slots
        sql_two = "SELECT lower(name) FROM users UNION ALL BY NAME SELECT lower(email) FROM users"
        a_two = analyze_sql_pii(sql_two, pii_config=pii_redact, dialect="duckdb")
        assert len(a_two.output_slots) == 2
        assert a_two.output_slots[0].is_restricted is False
        assert a_two.output_slots[1].is_restricted is True
        red_two, _, red_cols_two = apply_redaction(
            ["lower(name)", "lower(email)"],
            [["alice", None], [None, "canary"]],
            None,
            a_two,
            pii_redact,
        )
        assert red_two == [["alice", None], [None, "[REDACTED]"]]
        assert red_cols_two == ["lower(email)"]

        # Quoted expression inside UNION BY NAME stays distinct from `id AS lower`
        sql_quoted = 'SELECT id AS lower FROM users UNION ALL BY NAME SELECT lower("email") FROM users'
        a_q = analyze_sql_pii(sql_quoted, pii_config=pii_redact, dialect="duckdb")
        assert len(a_q.output_slots) == 2
        red_q, _, _ = apply_redaction(
            ["lower", "lower(email)"],
            [[7, None], [None, "canary"]],
            None,
            a_q,
            pii_redact,
        )
        assert red_q == [[7, None], [None, "[REDACTED]"]]

        # Explicit matching alias `"lower(email)"` still merges with `lower("email")`
        sql_match = (
            'SELECT other AS "lower(email)" FROM a '
            'UNION ALL BY NAME SELECT lower("email") FROM users'
        )
        a_m = analyze_sql_pii(sql_match, pii_config=pii_redact, dialect="duckdb")
        assert len(a_m.output_slots) == 1
        assert a_m.output_slots[0].is_restricted is True

        # Outer selection of `lower` stays clean while `"lower(email)"` is blocked
        a_outer_safe = analyze_sql_pii(
            f"SELECT lower FROM ({sql}) z", pii_config=pii_block, dialect="duckdb"
        )
        assert a_outer_safe.violations == []
        a_outer_pii = analyze_sql_pii(
            f'SELECT "lower(email)" FROM ({sql}) z', pii_config=pii_block, dialect="duckdb"
        )
        assert len(a_outer_pii.violations) == 1

    # P1 Finding 5: Reordered MCP aliases (quoted vs unquoted, whitespace-distinct, duplicate dedup)
    @pytest.mark.asyncio
    async def test_r4_f5_reordered_mcp_aliases_quoted_whitespace_and_dedup(self):
        pii = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")

        # 5a: Quoted vs unquoted case-folding (`SELECT id AS ID, email AS "ID" FROM users`)
        sql_q = 'SELECT id AS ID, email AS "ID" FROM users'
        a_q = analyze_sql_pii(sql_q, pii_config=pii, dialect="postgres")
        assert a_q.output_slots[0].quoted is False
        assert a_q.output_slots[1].quoted is True

        # Aligned PG result `["id", "ID"]` redacts ONLY index 1 (`"ID"`)
        red_q_aligned, _, red_q_cols = apply_redaction(
            ["id", "ID"], [[7, "canary"]], None, a_q, pii
        )
        assert red_q_aligned == [[7, "[REDACTED]"]]
        assert red_q_cols == ["ID"]

        # Reversed MCP dict row `[{"ID": "canary", "id": 7}]` redacts ONLY `"ID"`
        call_q_rev = SimpleNamespace(
            content=[SimpleNamespace(text=json.dumps([{"ID": "canary", "id": 7}]))],
            structured_content=None,
            is_error=False,
        )
        parsed_q_rev = _parse_execution_result(call_q_rev, max_rows=100, elapsed_ms=1)
        res_q_rev = await execute_query(
            _StructuredResultBackend(parsed_q_rev),
            sql_q,
            Config(dialect="postgres", pii=pii),
        )
        assert res_q_rev.error is None
        assert res_q_rev.columns == ["ID", "id"]
        assert res_q_rev.rows == [["[REDACTED]", 7]]

        # Mirror query `SELECT email AS ID, id AS "ID" FROM users`:
        # Aligned PG redacts only ordinal 0; reversed MCP fails closed (no leak!)
        sql_q_mirror = 'SELECT email AS ID, id AS "ID" FROM users'
        a_qm = analyze_sql_pii(sql_q_mirror, pii_config=pii, dialect="postgres")
        red_qm_ok, _, _ = apply_redaction(["id", "ID"], [["canary", 7]], None, a_qm, pii)
        assert red_qm_ok == [["[REDACTED]", 7]]
        red_qm_rev, _, _ = apply_redaction(["ID", "id"], [[7, "canary"]], None, a_qm, pii)
        assert "canary" not in str(red_qm_rev)
        assert red_qm_rev == [["[REDACTED]", "[REDACTED]"]]

        # SQLite/Snowflake deduped `["ID_1", "ID"]` fails closed (no leak!)
        red_q_dedup, _, _ = apply_redaction(["ID_1", "ID"], [["canary", 7]], None, a_q, pii)
        assert "canary" not in str(red_q_dedup)
        assert red_q_dedup == [["[REDACTED]", "[REDACTED]"]]

        # 5b: Whitespace-distinct aliases (`SELECT id AS "email", email AS " email " FROM users`)
        sql_ws = 'SELECT id AS "email", email AS " email " FROM users'
        a_ws = analyze_sql_pii(sql_ws, pii_config=pii, dialect="postgres")
        assert a_ws.output_slots[0].raw_name == "email"
        assert a_ws.output_slots[1].raw_name == " email "

        # Aligned `["email", " email "]` redacts ONLY index 1
        red_ws_ok, _, red_ws_cols = apply_redaction(
            ["email", " email "], [[7, "canary"]], None, a_ws, pii
        )
        assert red_ws_ok == [[7, "[REDACTED]"]]
        assert red_ws_cols == [" email "]

        # Reordered MCP `[{" email ": "canary", "email": 7}]` redacts ONLY `" email "`
        call_ws_rev = SimpleNamespace(
            content=[SimpleNamespace(text=json.dumps([{" email ": "canary", "email": 7}]))],
            structured_content=None,
            is_error=False,
        )
        parsed_ws_rev = _parse_execution_result(call_ws_rev, max_rows=100, elapsed_ms=1)
        res_ws_rev = await execute_query(
            _StructuredResultBackend(parsed_ws_rev),
            sql_ws,
            Config(dialect="postgres", pii=pii),
        )
        assert res_ws_rev.error is None
        assert res_ws_rev.columns == [" email ", "email"]
        assert res_ws_rev.rows == [["[REDACTED]", 7]]

        # Proxy-stripped whitespace falls back fail-closed (no leak!)
        red_ws_strip1, _, _ = apply_redaction(["email"], [["canary"]], None, a_ws, pii)
        assert red_ws_strip1 == [["[REDACTED]"]]
        red_ws_strip2, _, _ = apply_redaction(
            ["email", "email_1"], [[7, "canary"]], None, a_ws, pii
        )
        assert "canary" not in str(red_ws_strip2)
        assert red_ws_strip2 == [["[REDACTED]", "[REDACTED]"]]

        # Subquery wrapper preserves whitespace-distinct quoted aliases
        sql_ws_sub = 'SELECT * FROM (SELECT id AS "email", email AS " email " FROM users) x'
        a_ws_sub = analyze_sql_pii(sql_ws_sub, pii_config=pii, dialect="postgres")
        red_ws_sub, _, _ = apply_redaction(
            [" email ", "email"], [["canary", 7]], None, a_ws_sub, pii
        )
        assert red_ws_sub == [["[REDACTED]", 7]]

        # 5c: Reordered duplicate aliases with deduplication suffixes
        sql_dup = "SELECT id AS c, email AS c FROM users"
        a_dup = analyze_sql_pii(sql_dup, pii_config=pii, dialect="duckdb")

        # Aligned exact `["c", "c"]` still redacts ONLY ordinal 1
        red_dup_ok, _, _ = apply_redaction(["c", "c"], [[7, "canary"]], None, a_dup, pii)
        assert red_dup_ok == [[7, "[REDACTED]"]]

        # Reordered or dedup-suffixed MCP responses fail closed (no leak!)
        for mcp_row in [
            {"c_1": "canary", "c": 7},
            {"c": "canary", "c_1": 7},
            {"c:1": "canary", "c": 7},
            {"c": "canary", "c:1": 7},
            {"c (1)": "canary", "c": 7},
        ]:
            call_dup = SimpleNamespace(
                content=[SimpleNamespace(text=json.dumps([mcp_row]))],
                structured_content=None,
                is_error=False,
            )
            parsed_dup = _parse_execution_result(call_dup, max_rows=100, elapsed_ms=1)
            res_dup = await execute_query(
                _StructuredResultBackend(parsed_dup),
                sql_dup,
                Config(dialect="duckdb", pii=pii),
            )
            assert res_dup.error is None
            assert "canary" not in str(res_dup.rows), f"Leaked for {mcp_row}: {res_dup.rows}"
            assert res_dup.rows == [["[REDACTED]", "[REDACTED]"]]

        # Unrelated column alongside deduped duplicates remains preserved
        sql_dup_extra = "SELECT name, id AS c, email AS c FROM users"
        a_dup_extra = analyze_sql_pii(sql_dup_extra, pii_config=pii, dialect="duckdb")
        red_dup_extra, _, _ = apply_redaction(
            ["name", "c_1", "c"], [["Alice", "canary", 7]], None, a_dup_extra, pii
        )
        assert red_dup_extra == [["Alice", "[REDACTED]", "[REDACTED]"]]

        # Quoted duplicate aliases with dedup suffixes also fail closed
        sql_qdup = 'SELECT id AS "c", email AS "c" FROM users'
        a_qdup = analyze_sql_pii(sql_qdup, pii_config=pii, dialect="duckdb")
        red_qdup, _, _ = apply_redaction(["c_1", "c"], [["canary", 7]], None, a_qdup, pii)
        assert red_qdup == [["[REDACTED]", "[REDACTED]"]]


# ---------------------------------------------------------------------------
# 10. Round-5 Review Regression Tests (Findings #1, #2, #3)
# ---------------------------------------------------------------------------


class TestCodexRound5PiiFixes:
    """Regression tests for Codex round-5 P1 PII findings on PR #49."""

    @staticmethod
    def _cfg(
        restricted: dict[str, list[str]],
        *,
        enforcement: str = "block",
        redaction: str = "redact",
    ) -> PiiConfig:
        return PiiConfig(
            enabled=True,
            enforcement=enforcement,
            redaction=redaction,
            restricted_columns=restricted,
        )

    def test_r5_f1_duckdb_auto_quoted_generated_expression_names(self):
        pii_block = self._cfg({"users": ["email"]}, enforcement="block", redaction="none")
        pii_redact = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")

        # DuckDB auto-quotes reserved keyword identifiers like `"name"` in generated column names
        sql_duckdb = (
            'SELECT "COALESCE(email, ""name"")" AS c '
            "FROM (SELECT COALESCE(email, name) FROM users) x"
        )
        a_duck = analyze_sql_pii(sql_duckdb, pii_config=pii_block, dialect="duckdb")
        assert len(a_duck.violations) == 1
        assert a_duck.violations[0].column == "email"
        assert a_duck.violations[0].output_column == "c"
        assert a_duck.redacted_output_indices == {0}

        checked = check_query(sql_duckdb, Config(dialect="duckdb", pii=pii_block))
        assert checked.error is not None
        assert "Blocked by PII / restricted-column policy:" in checked.error

        red_rows, _, red_cols = apply_redaction(
            ["c"], [["alice@example.com"]], None, a_duck, pii_redact
        )
        assert red_rows == [["[REDACTED]"]]
        assert red_cols == ["c"]

        # Backtick-quoted identifier form (e.g. BigQuery/MySQL/SQLite; escaped `` inside backticks)
        sql_backtick = (
            "SELECT `COALESCE(email, ``name``)` AS c "
            "FROM (SELECT COALESCE(email, name) FROM users) x"
        )
        a_bt = analyze_sql_pii(sql_backtick, pii_config=pii_block, dialect="mysql")
        assert len(a_bt.violations) == 1
        assert a_bt.redacted_output_indices == {0}

        # Direct DuckDB runtime column name with auto-quoted `"name"` aligns cleanly on redaction
        sql_direct = "SELECT id, COALESCE(email, name) FROM users"
        a_direct = analyze_sql_pii(sql_direct, pii_config=pii_redact, dialect="duckdb")
        red_direct, _, red_direct_cols = apply_redaction(
            ["id", 'COALESCE(email, "name")'],
            [[1, "alice@example.com"]],
            None,
            a_direct,
            pii_redact,
        )
        assert red_direct == [[1, "[REDACTED]"]]
        assert red_direct_cols == ['COALESCE(email, "name")']

        # Safe control: unrestricted expression with auto-quoted keyword produces zero violations
        sql_safe = (
            'SELECT "COALESCE(id, ""name"")" AS c '
            "FROM (SELECT COALESCE(id, name) FROM users) x"
        )
        assert analyze_sql_pii(sql_safe, pii_config=pii_block, dialect="duckdb").violations == []

    def test_r5_f2_postgres_generated_function_names_and_fail_closed_fallback(self):
        pii_block = self._cfg({"users": ["email"]}, enforcement="block", redaction="none")
        pii_redact = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")

        # Standard PostgreSQL generated function output names
        pg_cases = [
            "SELECT btrim AS c FROM (SELECT TRIM(email) FROM users) x",
            "SELECT ltrim AS c FROM (SELECT TRIM(LEADING FROM email) FROM users) x",
            "SELECT rtrim AS c FROM (SELECT TRIM(TRAILING FROM email) FROM users) x",
            "SELECT substr AS c FROM (SELECT SUBSTRING(email FROM 1 FOR 3) FROM users) x",
            "SELECT date_part AS c FROM (SELECT EXTRACT(YEAR FROM email) FROM users) x",
            "SELECT strpos AS c FROM (SELECT POSITION('@' IN email) FROM users) x",
            "SELECT char_length AS c FROM (SELECT LENGTH(email) FROM users) x",
            "SELECT pg_typeof AS c FROM (SELECT TYPEOF(email) FROM users) x",
            "SELECT overlay AS c FROM (SELECT OVERLAY(email PLACING 'x' FROM 1 FOR 1) FROM users) x",
            "SELECT string_agg AS c FROM (SELECT STRING_AGG(email, ',') FROM users) x",
        ]
        for sql in pg_cases:
            a = analyze_sql_pii(sql, pii_config=pii_block, dialect="postgres")
            assert len(a.violations) == 1, f"Expected violation for: {sql}"
            assert a.violations[0].column == "email"
            assert a.redacted_output_indices == {0}
            checked = check_query(sql, Config(dialect="postgres", pii=pii_block))
            assert checked.error is not None
            red_rows, _, _ = apply_redaction(["c"], [["secret@example.com"]], None, a, pii_redact)
            assert red_rows == [["[REDACTED]"]]

        # Fail-closed fallback for unknown dialect-generated name on derived tables and CTEs
        for sql in (
            "SELECT mystery_output_col AS c FROM (SELECT id, EXOTIC_CUSTOM_FN(email) FROM users) x",
            "WITH cte AS (SELECT id, EXOTIC_CUSTOM_FN(email) FROM users) SELECT mystery_output_col FROM cte",
        ):
            a_fb = analyze_sql_pii(sql, pii_config=pii_block, dialect="postgres")
            assert len(a_fb.violations) == 1, f"Expected fail-closed violation for: {sql}"
            assert a_fb.violations[0].column == "email"
            assert a_fb.redacted_output_indices == {0}

        # Zero false positives when selecting known unrestricted columns (explicit or generated)
        safe_cases = [
            "SELECT id FROM (SELECT id, TRIM(email) FROM users) x",
            "SELECT btrim FROM (SELECT TRIM(name), LOWER(email) FROM users) x",
            "SELECT btrim FROM (SELECT TRIM(name), TRIM(LEADING FROM email) FROM users) x",
            "SELECT id FROM (SELECT id, EXOTIC_CUSTOM_FN(email) FROM users) x",
            (
                "SELECT order_id "
                "FROM (SELECT id, EXOTIC_CUSTOM_FN(email) FROM users) x "
                "JOIN (SELECT order_id, user_id FROM orders) y ON x.id = y.user_id"
            ),
            "WITH cte(k, e) AS (SELECT id, TRIM(email) FROM users) SELECT k FROM cte",
        ]
        for sql in safe_cases:
            a_safe = analyze_sql_pii(sql, pii_config=pii_block, dialect="postgres")
            assert a_safe.violations == [], f"Unexpected false positive for: {sql} -> {a_safe.violations}"

    def test_r5_f3_duckdb_union_by_name_preserves_distinct_whitespace_aliases(self):
        pii_block = self._cfg({"users": ["email"]}, enforcement="block", redaction="none")
        pii_redact = self._cfg({"users": ["email"]}, enforcement="warn", redaction="redact")

        # `cd` must stay its own restricted slot and NEVER merge into `"c d"`
        sql_cd = (
            "SELECT cd FROM ("
            '  SELECT id AS "c d" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT email AS cd FROM users"
            ") z"
        )
        a_cd = analyze_sql_pii(sql_cd, pii_config=pii_block, dialect="duckdb")
        assert len(a_cd.violations) == 1
        assert a_cd.violations[0].column == "email"
        assert a_cd.redacted_output_indices == {0}
        checked = check_query(sql_cd, Config(dialect="duckdb", pii=pii_block))
        assert checked.error is not None
        assert "Blocked by PII / restricted-column policy:" in checked.error

        # `"c d"` must stay its own unrestricted slot (zero false positive!)
        sql_c_d = (
            'SELECT "c d" FROM ('
            '  SELECT id AS "c d" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT email AS cd FROM users"
            ") z"
        )
        a_c_d = analyze_sql_pii(sql_c_d, pii_config=pii_block, dialect="duckdb")
        assert a_c_d.violations == []

        # `SELECT *` redacts ONLY `cd` and keeps `"c d"` intact (aligned AND reordered)
        sql_star = (
            "SELECT * FROM ("
            '  SELECT id AS "c d" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT email AS cd FROM users"
            ") z"
        )
        a_star = analyze_sql_pii(sql_star, pii_config=pii_redact, dialect="duckdb")
        assert a_star.redacted_output_indices == {1}

        red_aligned, _, cols_aligned = apply_redaction(
            ["c d", "cd"], [[1, "alice@example.com"]], None, a_star, pii_redact
        )
        assert red_aligned == [[1, "[REDACTED]"]]
        assert cols_aligned == ["cd"]

        red_reordered, _, cols_reordered = apply_redaction(
            ["cd", "c d"], [["alice@example.com", 1]], None, a_star, pii_redact
        )
        assert red_reordered == [["[REDACTED]", 1]]
        assert cols_reordered == ["cd"]

        # Same-whitespace case-insensitive aliases DO still merge in DuckDB UNION BY NAME
        sql_ci = (
            'SELECT "c d" FROM ('
            '  SELECT id AS "C D" FROM users '
            "  UNION ALL BY NAME "
            '  SELECT email AS "c d" FROM users'
            ") z"
        )
        a_ci = analyze_sql_pii(sql_ci, pii_config=pii_block, dialect="duckdb")
        assert len(a_ci.violations) == 1
        assert a_ci.violations[0].column == "email"


class TestCodexRound6PiiFixes:
    """Regression tests for Codex round-6 review findings on PR #49."""

    def test_r6_finding1_union_by_name_explicit_vs_generated_positional_aliases(self):
        """Distinct explicit and generated BY NAME columns keep separate positional slots."""
        pii_block = PiiConfig(
            enabled=True,
            enforcement="block",
            restricted_columns={"users": ["email"]},
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )

        # 1a. Explicit `"lower( email)"` vs unaliased `lower(email)` with positional z(a, b)
        sql_lower = (
            "SELECT b FROM ("
            '  SELECT id AS "lower( email)" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT lower(email) FROM users"
            ") z(a, b)"
        )
        a_block = analyze_sql_pii(sql_lower, pii_config=pii_block, dialect="duckdb")
        assert len(a_block.violations) == 1
        assert a_block.violations[0].column == "email"

        a_red = analyze_sql_pii(sql_lower, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, red_cols = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]
        assert red_cols == ["b"]

        a_hash = analyze_sql_pii(sql_lower, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[1][0]).startswith("sha256:")

        # Column `a` (id) stays unrestricted
        sql_lower_a = (
            "SELECT a FROM ("
            '  SELECT id AS "lower( email)" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT lower(email) FROM users"
            ") z(a, b)"
        )
        assert analyze_sql_pii(sql_lower_a, pii_config=pii_block, dialect="duckdb").violations == []

        # 1b. Equivalent COALESCE(email, name) case where DuckDB auto-quotes "name"
        sql_coal = (
            "SELECT b FROM ("
            '  SELECT id AS "COALESCE(email, name)" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT COALESCE(email, name) FROM users"
            ") z(a, b)"
        )
        a_coal = analyze_sql_pii(sql_coal, pii_config=pii_block, dialect="duckdb")
        assert len(a_coal.violations) == 1
        assert a_coal.violations[0].column == "email"

        # 1c. Exact match without positional aliases (DuckDB merges into 1 column) is STILL blocked
        sql_exact_merge = (
            'SELECT "lower(email)" FROM ('
            '  SELECT id AS "lower(email)" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT lower(email) FROM users"
            ") z"
        )
        a_exact = analyze_sql_pii(sql_exact_merge, pii_config=pii_block, dialect="duckdb")
        assert len(a_exact.violations) == 1
        assert a_exact.violations[0].column == "email"

    def test_r6_finding2_reordered_mcp_substr_substring_and_quoted_space_identifiers(self):
        """Reordered MCP results for substr/substring and quoted-space identifiers never leak."""
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )

        # 2a. PostgreSQL substr vs substring reversed MCP dict
        sql_pg = "SELECT substr(name, 1), substring(email FROM 1) FROM users"
        a_pg_red = analyze_sql_pii(sql_pg, pii_config=pii_redact, dialect="postgres")
        rows_red, _, cols_red = apply_redaction(
            ["substring", "substr"], [["canary", "public"]], None, a_pg_red, pii_redact
        )
        assert rows_red == [["[REDACTED]", "public"]]
        assert cols_red == ["substring"]

        a_pg_hash = analyze_sql_pii(sql_pg, pii_config=pii_hash, dialect="postgres")
        rows_hash, _, _ = apply_redaction(
            ["substring", "substr"], [["canary", "public"]], None, a_pg_hash, pii_hash
        )
        assert rows_hash[0][1] == "public"
        assert str(rows_hash[0][0]).startswith("sha256:")
        assert "canary" not in str(rows_hash)

        # Aligned order still redacts only index 1
        rows_aligned, _, _ = apply_redaction(
            ["substr", "substring"], [["public", "canary"]], None, a_pg_red, pii_redact
        )
        assert rows_aligned == [["public", "[REDACTED]"]]

        # 2b. SQLite/DuckDB upper("e mail"), upper(email) reversed MCP dict
        sql_sp = 'SELECT upper("e mail"), upper(email) FROM users'
        a_sp = analyze_sql_pii(sql_sp, pii_config=pii_redact, dialect="sqlite")
        rows_sp, _, cols_sp = apply_redaction(
            ["upper(email)", 'upper("e mail")'],
            [["canary", "public"]],
            None,
            a_sp,
            pii_redact,
        )
        assert rows_sp == [["[REDACTED]", "public"]]
        assert cols_sp == ["upper(email)"]

        # 2c. Cross-slot ambiguity guard fails closed even when two functions share aliases
        sql_len = "SELECT char_length(name), character_length(email) FROM users"
        a_len = analyze_sql_pii(sql_len, pii_config=pii_redact, dialect="postgres")
        rows_len, _, _ = apply_redaction(
            ["character_length", "char_length"],
            [["canary", "public"]],
            None,
            a_len,
            pii_redact,
        )
        assert "canary" not in str(rows_len)

    def test_r6_finding4_known_unrestricted_columns_not_falsely_blocked(self):
        """Known unrestricted explicit or distinct generated columns must not be blocked."""
        pii_block = PiiConfig(
            enabled=True,
            enforcement="block",
            restricted_columns={"users": ["email"]},
        )

        # Explicit alias `id AS btrim` must NOT be shadowed by unaliased `TRIM(email)`
        sql_btrim_ok = "SELECT btrim FROM (SELECT id AS btrim, TRIM(email) FROM users) x"
        assert analyze_sql_pii(sql_btrim_ok, pii_config=pii_block, dialect="duckdb").violations == []
        assert analyze_sql_pii(sql_btrim_ok, pii_config=pii_block, dialect="sqlite").violations == []

        # Control: without explicit `id AS btrim`, `SELECT btrim` IS still blocked
        sql_btrim_bad = "SELECT btrim FROM (SELECT id, TRIM(email) FROM users) x"
        assert len(analyze_sql_pii(sql_btrim_bad, pii_config=pii_block, dialect="postgres").violations) == 1

        # Distinct `substr(name, 1)` vs `substring(email FROM 1)` on PostgreSQL
        sql_substr_ok = (
            "SELECT substr FROM (SELECT substr(name, 1), substring(email FROM 1) FROM users) x"
        )
        assert analyze_sql_pii(sql_substr_ok, pii_config=pii_block, dialect="postgres").violations == []

        # Control: `SELECT substring` IS still blocked
        sql_substr_bad = (
            "SELECT substring FROM (SELECT substr(name, 1), substring(email FROM 1) FROM users) x"
        )
        assert len(analyze_sql_pii(sql_substr_bad, pii_config=pii_block, dialect="postgres").violations) == 1


class TestCodexRound7PiiFixes:
    """Regression tests for all 4 Codex round-7 review findings on PR #49."""

    @pytest.mark.asyncio
    async def test_r7_finding1_public_alias_cannot_override_restricted_primary_generated_name(
        self, tmp_path
    ):
        """A later public alias matching a restricted primary generated name must not bypass PII."""
        import sqlite3

        from sqlkeeper.backends.direct import DirectBackend
        from sqlkeeper.config import Config
        from sqlkeeper.executor import check_query, execute_query

        sql = 'SELECT "lower(email)" FROM (SELECT lower(email), id AS "lower(email)" FROM users) x'
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )

        # Block mode
        chk = check_query(sql, Config(dialect="sqlite", pii=pii_block))
        assert chk.error is not None
        assert "Blocked by PII / restricted-column policy:" in chk.error

        # Real SQLite redact & hash modes
        db_path = tmp_path / "r7_f1.db"
        conn = sqlite3.connect(db_path)
        conn.executescript(
            "CREATE TABLE users (id INTEGER, email TEXT); INSERT INTO users VALUES (1, 'canary');"
        )
        conn.commit()
        conn.close()

        backend = DirectBackend(dsn=f"sqlite:///{db_path}")
        try:
            res_red = await execute_query(backend, sql, Config(dialect="sqlite", pii=pii_redact))
            assert res_red.rows == [["[REDACTED]"]]
            res_hash = await execute_query(backend, sql, Config(dialect="sqlite", pii=pii_hash))
            assert "canary" not in str(res_hash.rows)
            assert str(res_hash.rows[0][0]).startswith("sha256:")
        finally:
            await backend.close()

    def test_r7_finding2_duckdb_union_by_name_auto_quoted_coalesce_merge(self):
        """Exact DuckDB UNION BY NAME merge with auto-quoted keyword identifier is blocked/redacted."""
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )

        sql = (
            'SELECT "COALESCE(email, ""name"")" FROM ('
            '  SELECT id AS "COALESCE(email, ""name"")" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT COALESCE(email, name) FROM users"
            ") z"
        )
        a_block = analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb")
        assert len(a_block.violations) == 1
        assert a_block.violations[0].column == "email"

        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(
            ['COALESCE(email, "name")'], [["1"], ["canary"]], None, a_red, pii_redact
        )
        assert "canary" not in str(red_rows)
        assert red_rows[1] == ["[REDACTED]"]

        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(
            ['COALESCE(email, "name")'], [["1"], ["canary"]], None, a_hash, pii_hash
        )
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r7_finding3_partial_positional_aliases_on_union_by_name(self):
        """Partial positional aliases z(a, b) on 3-column DuckDB UNION BY NAME never leak."""
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )

        sql = (
            "SELECT b FROM ("
            '  SELECT id AS "COALESCE(email, name)" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT COALESCE(email, name), name FROM users"
            ") z(a, b)"
        )
        a_block = analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb")
        assert len(a_block.violations) == 1
        assert a_block.violations[0].column == "email"

        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]

        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r7_finding4_postgres_substr_preserved_through_inject_limit_and_check_query(self):
        """PostgreSQL check_query + inject_limit preserves SUBSTR vs SUBSTRING without false block."""
        from sqlkeeper.config import Config
        from sqlkeeper.executor import check_query
        from sqlkeeper.validator import inject_limit

        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        cfg_pg = Config(dialect="postgres", pii=pii_block)

        sql_ok = (
            "SELECT substr FROM ("
            "  SELECT substr(name, 1), substring(email FROM 1) FROM users"
            ") x"
        )
        rewritten = inject_limit(sql_ok, 100, dialect="postgres")
        assert "SUBSTR(NAME, 1)" in rewritten.upper()
        assert "SUBSTRING(EMAIL FROM 1)" in rewritten.upper()
        # Fallback AST-emit path (when OFFSET forces re-emission) also preserves SUBSTR vs SUBSTRING.
        rewritten_emit = inject_limit(f"{sql_ok} OFFSET 0", 100, dialect="postgres")
        assert "SUBSTR(NAME, 1)" in rewritten_emit.upper()
        assert "SUBSTRING(EMAIL FROM 1)" in rewritten_emit.upper()

        chk_ok = check_query(sql_ok, cfg_pg)
        assert chk_ok.error is None
        assert chk_ok.assumptions is not None
        assert chk_ok.assumptions.pii_violations == []

        # Control: selecting restricted `substring` IS blocked through check_query
        sql_bad = (
            "SELECT substring FROM ("
            "  SELECT substr(name, 1), substring(email FROM 1) FROM users"
            ") x"
        )
        chk_bad = check_query(sql_bad, cfg_pg)
        assert chk_bad.error is not None
        assert "Blocked by PII / restricted-column policy:" in chk_bad.error


class TestCodexRound8PiiFixes:
    """Regression tests for all 3 Codex round-8 review findings on PR #49."""

    def test_r8_finding1_positional_alias_preserves_quoted_by_name_merge_restriction(self):
        """z(a) on quoted-name DuckDB UNION BY NAME merge must block/redact/hash `a`."""
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )

        sql = (
            "SELECT a FROM ("
            '  SELECT id AS "COALESCE(email, ""name"")" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT COALESCE(email, name) FROM users"
            ") z(a)"
        )
        a_block = analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb")
        assert len(a_block.violations) == 1
        assert a_block.violations[0].column == "email"

        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["a"], [["42"], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [["[REDACTED]"], ["[REDACTED]"]]

        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["a"], [["42"], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r8_finding2_mixed_by_name_column_merges_cover_intermediate_positional_slots(self):
        """Mixed BY NAME merges (e.g. abs(id) merges, lower(name) doesn't) cover all shifted ordinals."""
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )

        sql_d = (
            "SELECT d FROM ("
            '  SELECT id AS "abs(id)", id AS "lower(name)" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT abs(id), lower(name), email FROM users"
            ") z(a, b, c, d)"
        )
        a_block = analyze_sql_pii(sql_d, pii_config=pii_block, dialect="duckdb")
        assert len(a_block.violations) == 1
        assert a_block.violations[0].column == "email"

        a_red = analyze_sql_pii(sql_d, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["d"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]

        a_hash = analyze_sql_pii(sql_d, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["d"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[1][0]).startswith("sha256:")

        # Leading unrestricted columns `a` and `b` remain unrestricted
        sql_ab = (
            "SELECT a, b FROM ("
            '  SELECT id AS "abs(id)", id AS "lower(name)" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT abs(id), lower(name), email FROM users"
            ") z(a, b, c, d)"
        )
        assert analyze_sql_pii(sql_ab, pii_config=pii_block, dialect="duckdb").violations == []

    def test_r8_finding3_distinct_whitespace_public_alias_not_falsely_blocked(self):
        """Distinct public alias `"lower( email)"` must not be conflated with `lower(email)`."""
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )

        sql_pub = (
            'SELECT "lower( email)" FROM ('
            '  SELECT id AS "lower( email)" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT lower(email) FROM users"
            ") z"
        )
        a_pub = analyze_sql_pii(sql_pub, pii_config=pii_block, dialect="duckdb")
        assert a_pub.violations == []

        a_pub_red = analyze_sql_pii(sql_pub, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, red_cols = apply_redaction(
            ["lower( email)"], [[42], [None]], None, a_pub_red, pii_redact
        )
        assert red_rows == [[42], [None]]
        assert red_cols == []

        # Control: selecting the actual restricted `lower(email)` column IS still blocked
        sql_res = (
            'SELECT "lower(email)" FROM ('
            '  SELECT id AS "lower( email)" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT lower(email) FROM users"
            ") z"
        )
        assert len(analyze_sql_pii(sql_res, pii_config=pii_block, dialect="duckdb").violations) == 1


class TestCodexRound9PiiFixes:
    """Regression tests for all 3 Codex round-9 review findings on PR #49."""

    def test_r9_finding1_multiple_matching_aliases_both_receive_by_name_restriction(self):
        """When two explicit aliases match the same unquoted expression, BOTH must be restricted."""
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )

        # 1a. Outer positional alias `z(a, b)` selecting second matching column `b`
        sql_b = (
            "SELECT b FROM ("
            '  SELECT id AS "COALESCE(email, name)", '
            '         id AS "COALESCE(email, ""name"")" '
            "  FROM users "
            "  UNION ALL BY NAME "
            "  SELECT COALESCE(email, name) FROM users"
            ") z(a, b)"
        )
        a_block = analyze_sql_pii(sql_b, pii_config=pii_block, dialect="duckdb")
        assert len(a_block.violations) == 1
        assert a_block.violations[0].column == "email"

        a_red = analyze_sql_pii(sql_b, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [["42"], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [["[REDACTED]"], ["[REDACTED]"]]

        a_hash = analyze_sql_pii(sql_b, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [["42"], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[1][0]).startswith("sha256:")

        # 1b. Direct top-level UNION ALL BY NAME must also redact/hash column 1 (`canary`)
        sql_direct = (
            'SELECT id AS "COALESCE(email, name)", '
            '       id AS "COALESCE(email, ""name"")" '
            "FROM users "
            "UNION ALL BY NAME "
            "SELECT COALESCE(email, name) FROM users"
        )
        a_dir_red = analyze_sql_pii(sql_direct, pii_config=pii_redact, dialect="duckdb")
        dir_red, _, _ = apply_redaction(
            ["COALESCE(email, name)", 'COALESCE(email, "name")'],
            [["42", "42"], [None, "canary"]],
            None,
            a_dir_red,
            pii_redact,
        )
        assert "canary" not in str(dir_red)
        assert dir_red[1][1] == "[REDACTED]"

        a_dir_hash = analyze_sql_pii(sql_direct, pii_config=pii_hash, dialect="duckdb")
        dir_hash, _, _ = apply_redaction(
            ["COALESCE(email, name)", 'COALESCE(email, "name")'],
            [["42", "42"], [None, "canary"]],
            None,
            a_dir_hash,
            pii_hash,
        )
        assert "canary" not in str(dir_hash)
        assert str(dir_hash[1][1]).startswith("sha256:")

    def test_r9_finding2_cte_consumer_aliases_and_chained_union_by_name(self):
        """CTE consumer aliases `q AS z(a, b, c)` and chained BY NAME unions preserve positional taint."""
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )

        # 2a. CTE consumer alias `FROM q AS z(a, b, c)`
        sql_cte = (
            "WITH q AS ("
            '  SELECT id AS "abs(""id"")" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT abs(id), email FROM users"
            ") "
            "SELECT c FROM q AS z(a, b, c)"
        )
        a_cte = analyze_sql_pii(sql_cte, pii_config=pii_block, dialect="duckdb")
        assert len(a_cte.violations) == 1
        assert a_cte.violations[0].column == "email"

        a_cte_red = analyze_sql_pii(sql_cte, pii_config=pii_redact, dialect="duckdb")
        cte_red, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_cte_red, pii_redact)
        assert cte_red == [[None], ["[REDACTED]"]]

        a_cte_hash = analyze_sql_pii(sql_cte, pii_config=pii_hash, dialect="duckdb")
        cte_hash, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_cte_hash, pii_hash)
        assert "canary" not in str(cte_hash)
        assert str(cte_hash[1][0]).startswith("sha256:")

        # 2b. Chained 3-branch UNION ALL BY NAME with CTE consumer aliases
        sql_chain = (
            "WITH q AS ("
            '  SELECT id AS "abs(""id"")" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT abs(id) FROM users "
            "  UNION ALL BY NAME "
            "  SELECT email FROM users"
            ") "
            "SELECT c FROM q AS z(a, b, c)"
        )
        a_chain = analyze_sql_pii(sql_chain, pii_config=pii_block, dialect="duckdb")
        assert len(a_chain.violations) == 1
        assert a_chain.violations[0].column == "email"

    def test_r9_finding3_distinct_comma_whitespace_public_alias_not_falsely_blocked(self):
        """Distinct alias `"replace(email,'a','o')"` must not be blocked by `replace(email, 'a', 'o')`."""
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )

        sql_pub = (
            """SELECT "replace(email,'a','o')" FROM ("""
            """  SELECT id AS "replace(email,'a','o')" FROM users """
            "  UNION ALL BY NAME "
            "  SELECT replace(email, 'a', 'o') FROM users"
            ") z"
        )
        a_pub = analyze_sql_pii(sql_pub, pii_config=pii_block, dialect="duckdb")
        assert a_pub.violations == []

        a_pub_red = analyze_sql_pii(sql_pub, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, red_cols = apply_redaction(
            ["replace(email,'a','o')"], [[42], [None]], None, a_pub_red, pii_redact
        )
        assert red_rows == [[42], [None]]
        assert red_cols == []

        # Control: selecting the actual DuckDB-spaced restricted column IS still blocked
        sql_res = (
            """SELECT "replace(email, 'a', 'o')" FROM ("""
            """  SELECT id AS "replace(email,'a','o')" FROM users """
            "  UNION ALL BY NAME "
            "  SELECT replace(email, 'a', 'o') FROM users"
            ") z"
        )
        assert len(analyze_sql_pii(sql_res, pii_config=pii_block, dialect="duckdb").violations) == 1


class TestCodexRound10PiiFixes:
    """Regression tests for intervening SELECT * and positional UNION ALL over UNION BY NAME."""

    def test_r10_intervening_select_star_preserves_by_name_positional_restrictions(self):
        """Intervening SELECT * over UNION BY NAME preserves positional taint across block/redact/hash."""
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )

        # 1a. CTE + intervening SELECT * CTE + consumer positional alias list
        sql_star_cte = (
            "WITH q AS ("
            '  SELECT id AS "abs(""id"")" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT abs(id), email FROM users"
            "), "
            "q2 AS (SELECT * FROM q) "
            "SELECT c FROM q2 AS z(a, b, c)"
        )
        assert len(analyze_sql_pii(sql_star_cte, pii_config=pii_block, dialect="duckdb").violations) == 1

        a_red = analyze_sql_pii(sql_star_cte, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]

        a_hash = analyze_sql_pii(sql_star_cte, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[1][0]).startswith("sha256:")

        # 1b. Derived table SELECT * + leading constant `SELECT 1, * FROM q`
        sql_star_prefix = (
            "WITH q AS ("
            '  SELECT id AS "abs(""id"")" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT abs(id), email FROM users"
            ") "
            "SELECT d FROM (SELECT 1 AS k, * FROM q) z(k, a, b, d)"
        )
        assert len(analyze_sql_pii(sql_star_prefix, pii_config=pii_block, dialect="duckdb").violations) == 1

        # 1c. Nested SELECT * fed into another UNION ALL BY NAME
        sql_star_by_name = (
            "WITH q AS ("
            '  SELECT id AS "abs(""id"")" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT abs(id), email FROM users"
            ") "
            "SELECT c FROM ("
            "  SELECT * FROM q "
            "  UNION ALL BY NAME "
            "  SELECT 1 AS extra"
            ") z(a, b, c, d)"
        )
        assert len(analyze_sql_pii(sql_star_by_name, pii_config=pii_block, dialect="duckdb").violations) == 1

    def test_r10_positional_union_all_over_by_name_preserves_restrictions(self):
        """Positional UNION ALL wrapping a UNION BY NAME branch never leaks shifted columns."""
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )

        # 2a. Left named branch + right SELECT * FROM BY NAME CTE (no z(...) needed!)
        sql_right = (
            "WITH q AS ("
            '  SELECT id AS "abs(""id"")" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT abs(id), email FROM users"
            ") "
            "SELECT w FROM ("
            "  SELECT 1 AS x, 2 AS y, 3 AS w FROM users "
            "  UNION ALL "
            "  SELECT * FROM q"
            ") u"
        )
        assert len(analyze_sql_pii(sql_right, pii_config=pii_block, dialect="duckdb").violations) == 1

        a_red = analyze_sql_pii(sql_right, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["w"], [[3], [None], ["canary"]], None, a_red, pii_redact)
        assert "canary" not in str(red_rows)
        assert red_rows[2] == ["[REDACTED]"]

        a_hash = analyze_sql_pii(sql_right, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["w"], [[3], [None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[2][0]).startswith("sha256:")

        # Leading safe column `x` stays unrestricted
        sql_right_safe = (
            "WITH q AS ("
            '  SELECT id AS "abs(""id"")" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT abs(id), email FROM users"
            ") "
            "SELECT x FROM ("
            "  SELECT 1 AS x, 2 AS y, 3 AS w FROM users "
            "  UNION ALL "
            "  SELECT * FROM q"
            ") u"
        )
        assert analyze_sql_pii(sql_right_safe, pii_config=pii_block, dialect="duckdb").violations == []

        # 2b. Left BY NAME branch + right positional branch with z(a, b, c)
        sql_left = (
            "SELECT c FROM ("
            "  ("
            '    SELECT id AS "abs(""id"")" FROM users '
            "    UNION ALL BY NAME "
            "    SELECT abs(id), email FROM users"
            "  ) "
            "  UNION ALL "
            "  SELECT 1, 2, 3 FROM users"
            ") z(a, b, c)"
        )
        assert len(analyze_sql_pii(sql_left, pii_config=pii_block, dialect="duckdb").violations) == 1


class TestCodexRound11PiiFixes:
    """Regression tests for all 4 Codex round-11 review findings on PR #49."""

    def test_r11_finding1_restricted_column_following_by_name_star(self):
        """A restricted column after `q.*` where `q` has BY NAME width slack must cover `b`."""
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )

        sql = (
            "WITH q AS ("
            '  SELECT id AS "abs(id)" FROM users '
            "  UNION ALL BY NAME SELECT abs(id) FROM users"
            ") "
            "SELECT b FROM ("
            "  SELECT q.*, users.email FROM q CROSS JOIN users"
            ") z(a, b)"
        )
        assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1

        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [["canary"]], None, a_red, pii_redact)
        assert red_rows == [["[REDACTED]"]]

        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[0][0]).startswith("sha256:")

        # Leading safe column `a` remains unrestricted
        sql_a = (
            "WITH q AS ("
            '  SELECT id AS "abs(id)" FROM users '
            "  UNION ALL BY NAME SELECT abs(id) FROM users"
            ") "
            "SELECT a FROM ("
            "  SELECT q.*, users.email FROM q CROSS JOIN users"
            ") z(a, b)"
        )
        assert analyze_sql_pii(sql_a, pii_config=pii_block, dialect="duckdb").violations == []

    def test_r11_finding2_subsequent_union_by_name_inherits_inner_width_slack(self):
        """Outer UNION ALL BY NAME must inherit inner BY NAME width slack for later columns."""
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )

        sql = (
            "WITH q AS ("
            '  SELECT id AS "abs(id)" FROM users '
            "  UNION ALL BY NAME SELECT abs(id) FROM users"
            ") "
            "SELECT b FROM ("
            "  SELECT * FROM q "
            "  UNION ALL BY NAME SELECT email FROM users"
            ") z(a, b)"
        )
        assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1

        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]

        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r11_finding3_left_by_name_branch_aligns_merged_positional_sibling(self):
        """Left-hand BY NAME branch + right positional UNION ALL protects `name` (index 1)."""
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )

        sql_outer = (
            "SELECT name FROM ("
            "  ("
            '    SELECT id AS "abs(id)" FROM users '
            "    UNION ALL BY NAME SELECT abs(id), name FROM users"
            "  ) "
            "  UNION ALL SELECT id, email FROM users"
            ") z"
        )
        assert len(analyze_sql_pii(sql_outer, pii_config=pii_block, dialect="duckdb").violations) == 1

        a_red = analyze_sql_pii(sql_outer, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["name"], [[None], ["alice"], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"], ["[REDACTED]"]]

        # Direct union masks `name` (index 1) and leaves `abs(id)` (index 0) visible
        sql_direct = (
            "("
            '  SELECT id AS "abs(id)" FROM users '
            "  UNION ALL BY NAME SELECT abs(id), name FROM users"
            ") "
            "UNION ALL SELECT id, email FROM users"
        )
        a_dir_red = analyze_sql_pii(sql_direct, pii_config=pii_redact, dialect="duckdb")
        dir_red, _, dir_cols = apply_redaction(
            ["abs(id)", "name"],
            [[42, None], [42, "alice"], [42, "canary"]],
            None,
            a_dir_red,
            pii_redact,
        )
        assert dir_red == [[42, None], [42, "[REDACTED]"], [42, "[REDACTED]"]]
        assert dir_cols == ["name"]

        a_dir_hash = analyze_sql_pii(sql_direct, pii_config=pii_hash, dialect="duckdb")
        dir_hash, _, _ = apply_redaction(
            ["abs(id)", "name"],
            [[42, None], [42, "alice"], [42, "canary"]],
            None,
            a_dir_hash,
            pii_hash,
        )
        assert "canary" not in str(dir_hash)
        assert dir_hash[2][0] == 42

    def test_r11_finding4_unnamed_first_by_name_branch_preserves_right_positional_restriction(self):
        """Unnamed first projection in right BY NAME branch must not drop `email` alignment with `w`."""
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )

        sql_w = (
            "SELECT w FROM ("
            "  SELECT 1 AS x, 2 AS w "
            "  UNION ALL ("
            "    SELECT abs(id) FROM users "
            "    UNION ALL BY NAME SELECT email FROM users"
            "  )"
            ") z"
        )
        assert len(analyze_sql_pii(sql_w, pii_config=pii_block, dialect="duckdb").violations) == 1

        a_red = analyze_sql_pii(sql_w, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["w"], [[2], [None], ["canary"]], None, a_red, pii_redact)
        assert "canary" not in str(red_rows)
        assert red_rows[2] == ["[REDACTED]"]

        a_hash = analyze_sql_pii(sql_w, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["w"], [[2], [None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[2][0]).startswith("sha256:")

        # Safe first column `x` stays unrestricted
        sql_x = (
            "SELECT x FROM ("
            "  SELECT 1 AS x, 2 AS w "
            "  UNION ALL ("
            "    SELECT abs(id) FROM users "
            "    UNION ALL BY NAME SELECT email FROM users"
            "  )"
            ") z"
        )
        assert analyze_sql_pii(sql_x, pii_config=pii_block, dialect="duckdb").violations == []


class TestCodexRound12PiiFixes:
    """Regression tests for all 4 Codex round-12 review findings on PR #49."""

    def test_r12_finding1_positional_union_left_by_name_slack_aligns_third_column_email(self):
        """Left BY NAME branch with slack aligns `name` against right column index 2 (`email`)."""
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )

        sql = (
            "SELECT name FROM ("
            "  ("
            '    SELECT id AS "abs(""id"")" FROM users '
            "    UNION ALL BY NAME SELECT abs(id), name FROM users"
            "  ) "
            "  UNION ALL SELECT id, id, email FROM users"
            ") z"
        )
        assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1

        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["name"], [[None], ["alice"], ["canary"]], None, a_red, pii_redact)
        assert "canary" not in str(red_rows)
        assert red_rows[2] == ["[REDACTED]"]

        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["name"], [[None], ["alice"], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[2][0]).startswith("sha256:")

    def test_r12_finding2_unqualified_star_across_joined_sources_propagates_slack(self):
        """`SELECT * FROM q CROSS JOIN r` propagates `q`'s BY NAME width slack onto `r`'s columns."""
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )

        sql = (
            "WITH q AS ("
            '  SELECT id AS "abs(id)" FROM users '
            "  UNION ALL BY NAME SELECT abs(id) FROM users"
            ") "
            "SELECT b FROM ("
            "  SELECT * FROM q CROSS JOIN (SELECT email FROM users) r"
            ") z(a, b)"
        )
        assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1

        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [["canary"]], None, a_red, pii_redact)
        assert red_rows == [["[REDACTED]"]]

        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[0][0]).startswith("sha256:")

    def test_r12_finding3_explicit_cte_alias_preserves_by_name_width_slack(self):
        """`WITH q(s) AS (... UNION ALL BY NAME ...)` preserves `by_name_width_slack` for `q.*`."""
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )

        sql = (
            "WITH q(s) AS ("
            '  SELECT id AS "abs(id)" FROM users '
            "  UNION ALL BY NAME SELECT abs(id) FROM users"
            ") "
            "SELECT b FROM ("
            "  SELECT q.*, users.email FROM q CROSS JOIN users"
            ") z(a, b)"
        )
        assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1

        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [["canary"]], None, a_red, pii_redact)
        assert red_rows == [["[REDACTED]"]]

        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[0][0]).startswith("sha256:")

    def test_r12_finding4_nested_by_name_branch_counts_intra_branch_outer_merges(self):
        """Outer BY NAME merge inside a branch that also expands `q.*` shifts `users.email` to `c`."""
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )

        sql = (
            "WITH q AS ("
            '  SELECT id AS "abs(id)" FROM users '
            "  UNION ALL BY NAME SELECT abs(id) FROM users"
            ") "
            "SELECT c FROM ("
            '  SELECT id AS "abs(42)" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT q.*, abs(42), users.email FROM q CROSS JOIN users"
            ") z(a, b, c)"
        )
        assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1

        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]

        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[1][0]).startswith("sha256:")

        # Leading safe columns `a, b` remain unrestricted
        sql_ab = (
            "WITH q AS ("
            '  SELECT id AS "abs(id)" FROM users '
            "  UNION ALL BY NAME SELECT abs(id) FROM users"
            ") "
            "SELECT a, b FROM ("
            '  SELECT id AS "abs(42)" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT q.*, abs(42), users.email FROM q CROSS JOIN users"
            ") z(a, b, c)"
        )
        assert analyze_sql_pii(sql_ab, pii_config=pii_block, dialect="duckdb").violations == []


class TestCodexRound13PiiFixes:
    """Regression tests for Codex round-13 exact possible-layouts BY NAME tracking."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r13_finding1_positional_union_preserves_unmerged_by_name_generated_name(self):
        """Positional UNION over unmerged BY NAME keeps the 2nd column's generated name."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql = (
            'SELECT "abs(id)" FROM ('
            '  (SELECT id AS "abs(""id"")" FROM users '
            "   UNION ALL BY NAME SELECT abs(id) FROM users) "
            "  UNION ALL SELECT id, email FROM users"
            ") z"
        )
        assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1

        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["abs(id)"], [[1], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [["[REDACTED]"], ["[REDACTED]"]]

        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["abs(id)"], [[1], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[1][0]).startswith("sha256:")

        # First column `abs("id")` aligns with `id` and remains unrestricted
        sql_safe = (
            'SELECT "abs(""id"")" FROM ('
            '  (SELECT id AS "abs(""id"")" FROM users '
            "   UNION ALL BY NAME SELECT abs(id) FROM users) "
            "  UNION ALL SELECT id, email FROM users"
            ") z"
        )
        assert analyze_sql_pii(sql_safe, pii_config=pii_block, dialect="duckdb").violations == []
        a_safe_red = analyze_sql_pii(sql_safe, pii_config=pii_redact, dialect="duckdb")
        safe_rows, _, _ = apply_redaction(['abs("id")'], [[1], [2]], None, a_safe_red, pii_redact)
        assert safe_rows == [[1], [2]]

    def test_r13_finding2_partial_cte_aliases_align_positional_union(self):
        """Partial CTE alias `q(s)` preserves merged 2-col layout so `x` aligns with `email`."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql = (
            "WITH q(s) AS ("
            '  SELECT 1 AS "abs(1)" '
            "  UNION ALL BY NAME SELECT abs(1), 1 AS x"
            ") "
            "SELECT x FROM ("
            "  SELECT * FROM q "
            "  UNION ALL SELECT id, email FROM users"
            ") z"
        )
        assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1

        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["x"], [[1], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [["[REDACTED]"], ["[REDACTED]"]]

        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["x"], [[1], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[1][0]).startswith("sha256:")

        # Leading column `s` aligns with `id` and remains unrestricted
        sql_safe = (
            "WITH q(s) AS ("
            '  SELECT 1 AS "abs(1)" '
            "  UNION ALL BY NAME SELECT abs(1), 1 AS x"
            ") "
            "SELECT s FROM ("
            "  SELECT * FROM q "
            "  UNION ALL SELECT id, email FROM users"
            ") z"
        )
        assert analyze_sql_pii(sql_safe, pii_config=pii_block, dialect="duckdb").violations == []

    def test_r13_finding3_nested_by_name_preserves_inherited_layout_uncertainty(self):
        """Outer BY NAME preserves both 1-col and 2-col layouts inherited from `q(s)`."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql = (
            "WITH q(s) AS ("
            '  SELECT 1 AS "abs(1)" '
            "  UNION ALL BY NAME SELECT abs(1)"
            "), r AS ("
            "  SELECT * FROM q "
            "  UNION ALL BY NAME SELECT 1 AS s"
            ") "
            "SELECT b FROM ("
            "  SELECT r.*, email FROM r CROSS JOIN users"
            ") z(a, b)"
        )
        assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1

        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [["canary"]], None, a_red, pii_redact)
        assert red_rows == [["[REDACTED]"]]

        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[0][0]).startswith("sha256:")

        # Leading `a` is always `s` and remains unrestricted
        sql_safe = (
            "WITH q(s) AS ("
            '  SELECT 1 AS "abs(1)" '
            "  UNION ALL BY NAME SELECT abs(1)"
            "), r AS ("
            "  SELECT * FROM q "
            "  UNION ALL BY NAME SELECT 1 AS s"
            ") "
            "SELECT a FROM ("
            "  SELECT r.*, email FROM r CROSS JOIN users"
            ") z(a, b)"
        )
        assert analyze_sql_pii(sql_safe, pii_config=pii_block, dialect="duckdb").violations == []

    def test_r13_finding4_precision_fixed_leading_column_in_positional_union(self):
        """Leading column `name` before a trailing BY NAME ambiguity stays unrestricted."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql_safe = (
            "SELECT name FROM ("
            '  (SELECT id, name, id AS "abs(id)" FROM users '
            "   UNION ALL BY NAME SELECT abs(id) FROM users) "
            "  UNION ALL SELECT id, name, email FROM users"
            ") z"
        )
        assert analyze_sql_pii(sql_safe, pii_config=pii_block, dialect="duckdb").violations == []
        a_red = analyze_sql_pii(sql_safe, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["name"], [["alice"], ["bob"]], None, a_red, pii_redact)
        assert red_rows == [["alice"], ["bob"]]
        a_hash = analyze_sql_pii(sql_safe, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["name"], [["alice"], ["bob"]], None, a_hash, pii_hash)
        assert hash_rows == [["alice"], ["bob"]]

        # Third column `"abs(id)"` aligns with `email` and IS restricted
        sql_restricted = (
            'SELECT "abs(id)" FROM ('
            '  (SELECT id, name, id AS "abs(id)" FROM users '
            "   UNION ALL BY NAME SELECT abs(id) FROM users) "
            "  UNION ALL SELECT id, name, email FROM users"
            ") z"
        )
        assert (
            len(analyze_sql_pii(sql_restricted, pii_config=pii_block, dialect="duckdb").violations)
            == 1
        )

    def test_r13_finding5_precision_later_by_name_merge_does_not_taint_earlier_safe_col(self):
        """A later BY NAME merge (`abs(2)`) must not shift `email` onto earlier safe column `a`."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql_a = (
            "WITH q AS ("
            '  SELECT 1 AS "abs(1)" '
            "  UNION ALL BY NAME SELECT abs(1)"
            ") "
            "SELECT a FROM ("
            '  SELECT 1 AS "abs(2)" '
            "  UNION ALL BY NAME "
            "  SELECT email, q.*, abs(2) FROM q CROSS JOIN users"
            ") z(a, b, c)"
        )
        assert analyze_sql_pii(sql_a, pii_config=pii_block, dialect="duckdb").violations == []
        a_red = analyze_sql_pii(sql_a, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["a"], [[1], [2]], None, a_red, pii_redact)
        assert red_rows == [[1], [2]]
        a_hash = analyze_sql_pii(sql_a, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["a"], [[1], [2]], None, a_hash, pii_hash)
        assert hash_rows == [[1], [2]]

        # Column `c` is always `"abs(1)"` and also stays unrestricted, while `b` is `email`
        sql_c = sql_a.replace("SELECT a FROM", "SELECT c FROM")
        assert analyze_sql_pii(sql_c, pii_config=pii_block, dialect="duckdb").violations == []

        sql_b = sql_a.replace("SELECT a FROM", "SELECT b FROM")
        assert len(analyze_sql_pii(sql_b, pii_config=pii_block, dialect="duckdb").violations) == 1

    def test_r13_top_level_by_name_runtime_layout_selection_and_overflow_fail_closed(self):
        """Top-level BY NAME matches exact runtime layout width; >64 layouts fail closed."""
        pii_block, pii_redact, _ = self._configs()

        sql_top = (
            'SELECT id AS "abs(""id"")" FROM users '
            "UNION ALL BY NAME "
            "SELECT abs(id), email FROM users"
        )
        a_top = analyze_sql_pii(sql_top, pii_config=pii_redact, dialect="duckdb")
        assert len(a_top.violations) == 1
        # Unmerged 3-column DuckDB runtime output redacts only `email` at index 2
        red_unmerged, _, _ = apply_redaction(
            ['abs("id")', "abs(id)", "email"],
            [[1, 1, "canary"]],
            None,
            a_top,
            pii_redact,
        )
        assert red_unmerged == [[1, 1, "[REDACTED]"]]

        # Merged 2-column runtime output redacts only `email` at index 1
        red_merged, _, _ = apply_redaction(
            ['abs("id")', "email"],
            [[1, "canary"]],
            None,
            a_top,
            pii_redact,
        )
        assert red_merged == [[1, "[REDACTED]"]]

        # Overflow (>64 layouts: 8 independent ambiguous pairs = 256 layouts) fails closed
        left_cols = ", ".join(f'1 AS "abs({i})"' for i in range(1, 9))
        right_cols = ", ".join(f"abs({i})" for i in range(1, 9))
        sql_ov = (
            "SELECT j FROM ("
            f"  SELECT 0 AS safe_lead, {left_cols} "
            "  UNION ALL BY NAME "
            f"  SELECT {right_cols}, email FROM users"
            ") z(a, b, c, d, e, f, g, h, i, j)"
        )
        assert len(analyze_sql_pii(sql_ov, pii_config=pii_block, dialect="duckdb").violations) >= 1
        a_ov = analyze_sql_pii(sql_ov, pii_config=pii_redact, dialect="duckdb")
        red_ov, _, _ = apply_redaction(["j"], [["canary"]], None, a_ov, pii_redact)
        assert red_ov == [["[REDACTED]"]]

        # Nested `SELECT *` over an overflowed BY NAME CTE preserves opaque restricted origins
        sql_ov_nested = (
            "WITH ov AS ("
            f"  SELECT 0 AS safe_lead, {left_cols} "
            "  UNION ALL BY NAME "
            f"  SELECT {right_cols}, email FROM users"
            ") "
            "SELECT j FROM ("
            "  SELECT * FROM (SELECT * FROM ov) mid"
            ") z(a, b, c, d, e, f, g, h, i, j)"
        )
        assert (
            len(analyze_sql_pii(sql_ov_nested, pii_config=pii_block, dialect="duckdb").violations)
            >= 1
        )
        a_ov_nested = analyze_sql_pii(sql_ov_nested, pii_config=pii_redact, dialect="duckdb")
        red_ov_nested, _, _ = apply_redaction(["j"], [["canary"]], None, a_ov_nested, pii_redact)
        assert red_ov_nested == [["[REDACTED]"]]

        # Joined CTEs overflowing `_MAX_BY_NAME_LAYOUTS` fail closed without unpacking errors
        # or bogus common-prefix assumptions, including across nested star expansion
        q_ctes = ", ".join(
            f'q{i} AS (SELECT 1 AS "abs({i})" UNION ALL BY NAME SELECT abs({i}))'
            for i in range(2, 9)
        )
        q_stars = ", ".join(f"q{i}.*" for i in range(2, 9))
        q_joins = " CROSS JOIN ".join(f"q{i}" for i in range(2, 9))
        sql_joined_ov = (
            'WITH q1 AS (SELECT 1 AS "abs(""1"")" UNION ALL BY NAME SELECT abs(1)), '
            f"{q_ctes}, "
            f"joined AS (SELECT q1.*, email, {q_stars} FROM q1 CROSS JOIN users CROSS JOIN {q_joins}) "
            "SELECT c FROM ("
            "  SELECT * FROM (SELECT * FROM joined) inner_j"
            ") z(a, b, c)"
        )
        assert (
            len(analyze_sql_pii(sql_joined_ov, pii_config=pii_block, dialect="duckdb").violations)
            >= 1
        )
        a_joined_ov = analyze_sql_pii(sql_joined_ov, pii_config=pii_redact, dialect="duckdb")
        red_joined_ov, _, _ = apply_redaction(["c"], [["canary"]], None, a_joined_ov, pii_redact)
        assert red_joined_ov == [["[REDACTED]"]]


class TestCodexRound14bPiiFixes:
    """Regression tests for Codex round-14b findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r14b_finding1_self_joined_cte_consumer_aliases_preserve_alignment(self):
        """Self-joined CTE with consumer alias list on either side keeps full layout alignment."""
        pii_block, pii_redact, pii_hash = self._configs()

        for join_clause in (
            "FROM q l(x, y, z) CROSS JOIN q r CROSS JOIN users",
            "FROM q l CROSS JOIN q r(x, y, z) CROSS JOIN users",
        ):
            sql = (
                "WITH q AS ("
                '  SELECT 1 AS "(abs(1))", 2 AS "(abs(2))" '
                "  UNION ALL BY NAME SELECT abs(1), abs(2)"
                ") "
                "SELECT i FROM ("
                f"  SELECT l.*, r.*, email {join_clause}"
                ") d(a, b, c, d, e, f, g, h, i)"
            )
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["i"], [["canary"]], None, a_red, pii_redact)
            assert red_rows == [["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["i"], [["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[0][0]).startswith("sha256:")

    def test_r14b_finding2_positional_union_resolves_left_wildcard_trailing_slot(self):
        """Positional UNION with left wildcard + trailing restricted column resolves to exact slot."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql_b = (
            "WITH q(a, b) AS ("
            "  SELECT t.*, email FROM t CROSS JOIN users "
            "  UNION ALL SELECT id, name FROM users"
            ") "
            "SELECT b FROM q"
        )
        sql_star = (
            "WITH q(a, b) AS ("
            "  SELECT t.*, email FROM t CROSS JOIN users "
            "  UNION ALL SELECT id, name FROM users"
            ") "
            "SELECT * FROM q"
        )
        sql_a = (
            "WITH q(a, b) AS ("
            "  SELECT t.*, email FROM t CROSS JOIN users "
            "  UNION ALL SELECT id, name FROM users"
            ") "
            "SELECT a FROM q"
        )

        for dialect in ("duckdb", "sqlite", "postgres"):
            assert len(analyze_sql_pii(sql_b, pii_config=pii_block, dialect=dialect).violations) == 1
            a_red = analyze_sql_pii(sql_b, pii_config=pii_redact, dialect=dialect)
            red_b, _, _ = apply_redaction(["b"], [["canary"]], None, a_red, pii_redact)
            assert red_b == [["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql_b, pii_config=pii_hash, dialect=dialect)
            hash_b, _, _ = apply_redaction(["b"], [["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_b)

            assert (
                len(analyze_sql_pii(sql_star, pii_config=pii_block, dialect=dialect).violations)
                == 1
            )
            a_star_red = analyze_sql_pii(sql_star, pii_config=pii_redact, dialect=dialect)
            red_star, _, _ = apply_redaction(
                ["a", "b"], [[1, "canary"]], None, a_star_red, pii_redact
            )
            assert red_star == [[1, "[REDACTED]"]]
            a_star_hash = analyze_sql_pii(sql_star, pii_config=pii_hash, dialect=dialect)
            hash_star, _, _ = apply_redaction(
                ["a", "b"], [[1, "canary"]], None, a_star_hash, pii_hash
            )
            assert hash_star[0][0] == 1
            assert str(hash_star[0][1]).startswith("sha256:")

            # Leading column `a` (from unrestricted `t.*` / `users.id`) stays unrestricted
            assert analyze_sql_pii(sql_a, pii_config=pii_block, dialect=dialect).violations == []

    def test_r14b_finding3_duckdb_canonical_cast_and_count_star_names(self):
        """DuckDB canonical names `CAST(... AS INTEGER)` and `count_star()` merge in BY NAME."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                '  SELECT 1 AS "CAST(id AS INTEGER)" '
                "  UNION ALL BY NAME SELECT id::int, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT 1 AS "count_star()" '
                "  UNION ALL BY NAME SELECT count(*), email FROM users GROUP BY email"
                ") z(a, b)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [["canary"]], None, a_red, pii_redact)
            assert red_rows == [["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[0][0]).startswith("sha256:")

        sql_safe = (
            "SELECT a FROM ("
            '  SELECT 1 AS "CAST(id AS INTEGER)" '
            "  UNION ALL BY NAME SELECT id::int, email FROM users"
            ") z(a, b)"
        )
        assert analyze_sql_pii(sql_safe, pii_config=pii_block, dialect="duckdb").violations == []

    def test_r14b_finding4_repeated_by_name_branches_stay_linear(self):
        """Branch-by-branch state folding bounds repeated UNION ALL BY NAME branches."""
        import time

        pii_block, _, _ = self._configs()
        branches_14 = " UNION ALL BY NAME ".join(["SELECT * FROM q"] * 14)
        sql = (
            "WITH q AS ("
            '  SELECT 1 AS "abs(1)" '
            "  UNION ALL BY NAME SELECT abs(1)"
            ") "
            f"{branches_14}"
        )
        t0 = time.monotonic()
        analysis = analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb")
        elapsed = time.monotonic() - t0
        assert analysis.violations == []
        assert elapsed < 1.0


class TestCodexRound15PiiFixes:
    """Regression tests for Codex round-15 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r15_finding1_duckdb_unsigned_type_mapping_uint8_vs_ubigint_and_utinyint(self):
        """UINT8 maps to UTINYINT (not UBIGINT), keeping UINT8 vs UBIGINT distinct."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql_distinct = (
            "SELECT c FROM ("
            "  SELECT id::UINT8 FROM users "
            "  UNION ALL BY NAME "
            "  SELECT id::UBIGINT, email FROM users"
            ") z(a, b, c)"
        )
        assert (
            len(analyze_sql_pii(sql_distinct, pii_config=pii_block, dialect="duckdb").violations)
            == 1
        )
        a_red = analyze_sql_pii(sql_distinct, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]
        a_hash = analyze_sql_pii(sql_distinct, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[1][0]).startswith("sha256:")

        # UINT8 and UTINYINT DO merge in DuckDB, putting `email` at `b`
        sql_merged = (
            "SELECT b FROM ("
            "  SELECT id::UINT8 FROM users "
            "  UNION ALL BY NAME "
            "  SELECT id::UTINYINT, email FROM users"
            ") z(a, b)"
        )
        assert (
            len(analyze_sql_pii(sql_merged, pii_config=pii_block, dialect="duckdb").violations)
            == 1
        )

    def test_r15_finding2_canonicalization_never_rewrites_string_literals(self):
        """AST-level canonicalization keeps `'count(*)'` and `'count_star()'` literals distinct."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql = (
            "SELECT c FROM ("
            "  SELECT concat('count(*)', id) FROM users "
            "  UNION ALL BY NAME "
            "  SELECT concat('count_star()', id), email FROM users"
            ") z(a, b, c)"
        )
        assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]
        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[1][0]).startswith("sha256:")

        sql_ab = (
            "SELECT a, b FROM ("
            "  SELECT concat('count(*)', id) FROM users "
            "  UNION ALL BY NAME "
            "  SELECT concat('count_star()', id), email FROM users"
            ") z(a, b, c)"
        )
        assert analyze_sql_pii(sql_ab, pii_config=pii_block, dialect="duckdb").violations == []

    def test_r15_finding3_duckdb_decimal_paren_cast_and_window_count_names(self):
        """DuckDB DECIMAL(10,2), parenthesized CAST, and windowed count() OVER () merge cleanly."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "CAST(id AS DECIMAL(10,2))" '
                "  UNION ALL BY NAME "
                "  SELECT id::DECIMAL(10,2), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "CAST(id AS INTEGER)" '
                "  UNION ALL BY NAME "
                "  SELECT (id)::int, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "count() OVER ()" '
                "  UNION ALL BY NAME "
                "  SELECT count(*) OVER (), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "count() FILTER (WHERE (id > 0)) OVER ()" '
                "  UNION ALL BY NAME "
                "  SELECT count(*) FILTER (WHERE id > 0) OVER (), email FROM users"
                ") z(a, b)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r15_finding4_exclude_unnamed_wildcard_slot_preserves_shifted_lineage(self):
        """`SELECT * EXCLUDE(k)` over an unnamed leading wildcard slot marks later slots shifted."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql = (
            "WITH q AS ("
            "  SELECT t.*, email FROM t CROSS JOIN users "
            "  UNION ALL SELECT id, name FROM users"
            ") "
            "SELECT a FROM (SELECT * EXCLUDE(k) FROM q) d(a)"
        )
        assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["a"], [["canary"], ["alice"]], None, a_red, pii_redact)
        assert red_rows == [["[REDACTED]"], ["[REDACTED]"]]
        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["a"], [["canary"], ["alice"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[0][0]).startswith("sha256:")

        # Named leading column before the unnamed wildcard slot stays unrestricted
        sql_safe = (
            "WITH q AS ("
            "  SELECT id, t.*, email FROM t CROSS JOIN users "
            "  UNION ALL SELECT id, id, name FROM users"
            ") "
            "SELECT a FROM (SELECT * EXCLUDE(k) FROM q) d(a, b)"
        )
        assert analyze_sql_pii(sql_safe, pii_config=pii_block, dialect="duckdb").violations == []


class TestCodexRound16PiiFixes:
    """Regression tests for Codex round-16 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r16_finding1_literal_whitespace_keeps_by_name_columns_distinct(self):
        """Whitespace inside quoted string literals is preserved so BY NAME does not conflate them."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql = (
            "SELECT c FROM ("
            "  SELECT concat('a  b', id) FROM users "
            "  UNION ALL BY NAME "
            "  SELECT concat('a b', id), email FROM users"
            ") z(a, b, c)"
        )
        assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]
        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[1][0]).startswith("sha256:")

        sql_ab = (
            "SELECT a, b FROM ("
            "  SELECT concat('a  b', id) FROM users "
            "  UNION ALL BY NAME "
            "  SELECT concat('a b', id), email FROM users"
            ") z(a, b, c)"
        )
        assert analyze_sql_pii(sql_ab, pii_config=pii_block, dialect="duckdb").violations == []

    def test_r16_finding2_nested_binary_duckdb_canonical_names(self):
        """Bottom-up AST parenthesization preserves nested binary names like `((id + 1) > 0)`."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "count() FILTER (WHERE ((id + 1) > 0)) OVER ()" '
                "  UNION ALL BY NAME "
                "  SELECT count(*) FILTER (WHERE id + 1 > 0) OVER (), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "count() FILTER (WHERE (((id + 1) + 2) > 0)) OVER ()" '
                "  UNION ALL BY NAME "
                "  SELECT count(*) FILTER (WHERE id + 1 + 2 > 0) OVER (), email FROM users"
                ") z(a, b)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r16_finding3_exclude_unnamed_trailing_slot_invalidates_stale_offsets(self):
        """Excluding an unnamed trailing slot does not leave `email` with a stale `from_end_offset`."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql = (
            "SELECT b FROM ("
            '  SELECT * EXCLUDE ("(id + 1)") '
            "  FROM (SELECT t.*, email, id + 1 FROM t, users) q "
            "  UNION ALL SELECT id, name FROM users"
            ") d(a, b)"
        )
        assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [["canary"], ["alice"]], None, a_red, pii_redact)
        assert red_rows == [["[REDACTED]"], ["[REDACTED]"]]
        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [["canary"], ["alice"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[0][0]).startswith("sha256:")


class TestCodexRound17PiiFixes:
    """Regression tests for Codex round-17 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r17_finding1_redundant_parens_and_duckdb_operators_align_by_name(self):
        """Redundant parens around binary ops, `!=`, and DuckDB operator forms align in BY NAME."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "count() FILTER (WHERE ((id + 1) > 0)) OVER ()" '
                "  UNION ALL BY NAME "
                "  SELECT count(*) FILTER (WHERE ((id + 1)) > 0) OVER (), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(id != 1)" '
                "  UNION ALL BY NAME "
                "  SELECT id != 1, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(id != 1)" '
                "  UNION ALL BY NAME "
                "  SELECT id <> 1, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(""name"" ~~ \'a%\')" '
                "  UNION ALL BY NAME "
                "  SELECT name LIKE 'a%', email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(id <= 0)" '
                "  UNION ALL BY NAME "
                "  SELECT NOT (id > 0), email FROM users"
                ") z(a, b)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r17_finding2_unicode_case_folding_keeps_non_ascii_columns_distinct(self):
        """DuckDB ASCII-only case folding keeps `É` and `é` distinct in BY NAME."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT c FROM ("
                "  SELECT concat('É', id) FROM users "
                "  UNION ALL BY NAME "
                "  SELECT concat('é', id), email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT c FROM ("
                '  SELECT 1 AS "É" '
                "  UNION ALL BY NAME "
                '  SELECT 2 AS "é", email FROM users'
                ") z(a, b, c)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

        # Safe columns `a, b` remain unrestricted for distinct Unicode unaliased expressions
        sql_ab = (
            "SELECT a, b FROM ("
            "  SELECT concat('É', id) FROM users "
            "  UNION ALL BY NAME "
            "  SELECT concat('é', id), email FROM users"
            ") z(a, b, c)"
        )
        assert analyze_sql_pii(sql_ab, pii_config=pii_block, dialect="duckdb").violations == []

        # ASCII case differences (`'A'` vs `'a'`) still merge in DuckDB
        sql_ascii = (
            "SELECT b FROM ("
            "  SELECT concat('A', id) FROM users "
            "  UNION ALL BY NAME "
            "  SELECT concat('a', id), email FROM users"
            ") z(a, b)"
        )
        assert len(analyze_sql_pii(sql_ascii, pii_config=pii_block, dialect="duckdb").violations) == 1


class TestCodexRound18PiiFixes:
    """Regression tests for Codex round-18 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r18_finding1_unicode_column_lookup_preserves_ascii_folded_match(self):
        """Selecting `\"('É' || email)\"` matches the restricted expression despite `\"('é' || email)\"` alias."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql = (
            'SELECT "(\'É\' || email)" '
            "FROM ("
            '  SELECT (\'É\' || email), id AS "(\'é\' || email)" '
            "  FROM users"
            ") z"
        )
        for dialect in ("duckdb", "sqlite"):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect=dialect).violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect=dialect)
            red_rows, _, _ = apply_redaction(
                ["('É' || email)"], [["Écanary"]], None, a_red, pii_redact
            )
            assert red_rows == [["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect=dialect)
            hash_rows, _, _ = apply_redaction(
                ["('É' || email)"], [["Écanary"]], None, a_hash, pii_hash
            )
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[0][0]).startswith("sha256:")

        # Safe control: selecting the unrestricted `id AS "('é' || email)"` stays unrestricted
        sql_safe = (
            'SELECT "(\'é\' || email)" '
            "FROM ("
            '  SELECT (\'É\' || email), id AS "(\'é\' || email)" '
            "  FROM users"
            ") z"
        )
        assert analyze_sql_pii(sql_safe, pii_config=pii_block, dialect="duckdb").violations == []

    def test_r18_finding2_restricted_expressions_and_aliases_merge_in_by_name(self):
        """Restricted unaliased expressions and restricted explicit aliases align in BY NAME."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql_case = (
            "SELECT a FROM ("
            '  SELECT NULL AS "CASE  WHEN ((id = 1)) THEN (email) ELSE NULL END" '
            "  UNION ALL BY NAME "
            "  SELECT CASE WHEN id = 1 THEN email END FROM users"
            ") z(a)"
        )
        assert len(analyze_sql_pii(sql_case, pii_config=pii_block, dialect="duckdb").violations) == 1
        a_case_red = analyze_sql_pii(sql_case, pii_config=pii_redact, dialect="duckdb")
        red_case, _, _ = apply_redaction(["a"], [[None], ["canary"]], None, a_case_red, pii_redact)
        assert red_case == [[None], ["[REDACTED]"]]
        a_case_hash = analyze_sql_pii(sql_case, pii_config=pii_hash, dialect="duckdb")
        hash_case, _, _ = apply_redaction(["a"], [[None], ["canary"]], None, a_case_hash, pii_hash)
        assert "canary" not in str(hash_case)

        sql_restricted_alias = (
            "SELECT b FROM ("
            '  SELECT email AS "(id <= 0)" FROM users '
            "  UNION ALL BY NAME "
            "  SELECT NOT (id > 0), email FROM users"
            ") z(a, b)"
        )
        assert (
            len(
                analyze_sql_pii(
                    sql_restricted_alias, pii_config=pii_block, dialect="duckdb"
                ).violations
            )
            == 1
        )
        a_ra_red = analyze_sql_pii(sql_restricted_alias, pii_config=pii_redact, dialect="duckdb")
        red_ra, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_ra_red, pii_redact)
        assert red_ra == [[None], ["[REDACTED]"]]
        a_ra_hash = analyze_sql_pii(sql_restricted_alias, pii_config=pii_hash, dialect="duckdb")
        hash_ra, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_ra_hash, pii_hash)
        assert "canary" not in str(hash_ra)


class TestCodexRound19PiiFixes:
    """Regression tests for Codex round-19 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r19_finding1_unicode_fallback_and_nested_substr_exposure(self):
        """Distinct lowercase Unicode alias must not suppress restricted expression or fallback."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql = (
            'SELECT "(\'É\' || substr(email, 1))" '
            "FROM ("
            '  SELECT (\'É\' || substr(email, 1)), '
            '         id AS "(\'é\' || substr(email, 1))" '
            "  FROM users"
            ") z"
        )
        for dialect in ("duckdb", "sqlite"):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect=dialect).violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect=dialect)
            red_rows, _, _ = apply_redaction(
                ["('É' || substr(email, 1))"], [["Écanary"]], None, a_red, pii_redact
            )
            assert red_rows == [["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect=dialect)
            hash_rows, _, _ = apply_redaction(
                ["('É' || substr(email, 1))"], [["Écanary"]], None, a_hash, pii_hash
            )
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[0][0]).startswith("sha256:")

    def test_r19_finding2_unrelated_expression_aliases_stay_unrestricted(self):
        """Shared function name with distinct column arguments does not merge in BY NAME."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql, col in (
            (
                (
                    'SELECT "lower(name)" FROM ('
                    '  SELECT 1 AS "lower(name)" '
                    "  UNION ALL BY NAME "
                    "  SELECT lower(email) FROM users"
                    ") z"
                ),
                "lower(name)",
            ),
            (
                (
                    'SELECT "lower(name)" FROM ('
                    "  SELECT lower(email) FROM users "
                    "  UNION ALL BY NAME "
                    '  SELECT 1 AS "lower(name)"'
                    ") z"
                ),
                "lower(name)",
            ),
            (
                (
                    'SELECT "upper(email)" FROM ('
                    '  SELECT 1 AS "upper(email)" '
                    "  UNION ALL BY NAME "
                    "  SELECT lower(email) FROM users"
                    ") z"
                ),
                "upper(email)",
            ),
        ):
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([col], [[1], [None]], None, a_red, pii_redact)
            assert red_rows == [[1], [None]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction([col], [[1], [None]], None, a_hash, pii_hash)
            assert hash_rows == [[1], [None]]

    def test_r19_finding3_reverse_unicode_safe_control_stays_unrestricted(self):
        """Selecting explicit `\"('É' || email)\"` stays unrestricted when expression has `'é'`."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql = (
            'SELECT "(\'É\' || email)" '
            "FROM ("
            '  SELECT (\'é\' || email), id AS "(\'É\' || email)" '
            "  FROM users"
            ") z"
        )
        for dialect in ("duckdb", "sqlite"):
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect=dialect).violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect=dialect)
            red_rows, _, _ = apply_redaction(
                ["('É' || email)"], [[1]], None, a_red, pii_redact
            )
            assert red_rows == [[1]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect=dialect)
            hash_rows, _, _ = apply_redaction(
                ["('É' || email)"], [[1]], None, a_hash, pii_hash
            )
            assert hash_rows == [[1]]


class TestCodexRound20PiiFixes:
    """Regression tests for Codex round-20 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r20_finding1_literal_normalization_and_qualified_funcs_in_by_name(self):
        """DuckDB literal normalization (`01` -> `1`, `TRUE` -> `CAST('t' AS BOOLEAN)`) and `main."trim"` align."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql, col in (
            (
                (
                    "SELECT b FROM ("
                    '  SELECT NULL AS "(id + 1)" '
                    "  UNION ALL BY NAME "
                    "  SELECT id + 01, email FROM users"
                    ") z(a, b)"
                ),
                "b",
            ),
            (
                (
                    "SELECT a FROM ("
                    "  SELECT id + 01 FROM users "
                    "  UNION ALL BY NAME "
                    '  SELECT email AS "(id + 1)" FROM users'
                    ") z(a)"
                ),
                "a",
            ),
            (
                (
                    "SELECT a FROM ("
                    '  SELECT NULL AS "CASE  WHEN (CAST(\'t\' AS BOOLEAN)) THEN (email) ELSE NULL END" '
                    "  UNION ALL BY NAME "
                    "  SELECT CASE WHEN TRUE THEN email END FROM users"
                    ") z(a)"
                ),
                "a",
            ),
            (
                (
                    "SELECT a FROM ("
                    '  SELECT NULL AS "main.""trim""(email)" '
                    "  UNION ALL BY NAME "
                    "  SELECT TRIM(email) FROM users"
                    ") z(a)"
                ),
                "a",
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([col], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction([col], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r20_finding2_validator_preserves_nested_substr_across_dialects(self):
        """`inject_limit` preserves `SUBSTR(...)` spelling on DuckDB, SQLite, and PostgreSQL."""
        from sqlkeeper.validator import inject_limit

        sql = (
            'SELECT "(\'É\' || substr(email, 1))" '
            "FROM ("
            '  SELECT (\'É\' || substr(email, 1)), '
            '         id AS "(\'é\' || substr(email, 1))" '
            "  FROM users"
            ") z"
        )
        for dialect in ("duckdb", "sqlite", "postgres"):
            rewritten = inject_limit(sql, 100, dialect=dialect)
            assert "SUBSTRING(" not in rewritten.upper()
            assert "SUBSTR(" in rewritten.upper()

    def test_r20_finding3_explicit_unicode_aliases_do_not_conflate(self):
        """Explicit `\"É\"` (unrestricted) stays unrestricted alongside `\"é\"` (restricted)."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql_safe = 'SELECT "É" FROM (SELECT email AS "é", id AS "É" FROM users) z'
        sql_restricted = 'SELECT "é" FROM (SELECT email AS "é", id AS "É" FROM users) z'

        for dialect in ("duckdb", "sqlite", "postgres"):
            assert analyze_sql_pii(sql_safe, pii_config=pii_block, dialect=dialect).violations == []
            a_safe_red = analyze_sql_pii(sql_safe, pii_config=pii_redact, dialect=dialect)
            red_safe, _, _ = apply_redaction(["É"], [[1]], None, a_safe_red, pii_redact)
            assert red_safe == [[1]]

            assert (
                len(analyze_sql_pii(sql_restricted, pii_config=pii_block, dialect=dialect).violations)
                == 1
            )
            a_res_hash = analyze_sql_pii(sql_restricted, pii_config=pii_hash, dialect=dialect)
            hash_res, _, _ = apply_redaction(["é"], [["canary"]], None, a_res_hash, pii_hash)
            assert "canary" not in str(hash_res)


class TestCodexRound21PiiFixes:
    """Regression tests for Codex round-21 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r21_finding1_string_literal_only_and_scientific_notation_in_by_name(self):
        """String-literal-only expressions, qualified calls, and scientific notation align in BY NAME."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(\'x\' != \'y\')" '
                "  UNION ALL BY NAME "
                "  SELECT NOT ('x' = 'y'), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "main.""trim""(\'a\')" '
                "  UNION ALL BY NAME "
                "  SELECT TRIM('a'), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(id + 100.0)" '
                "  UNION ALL BY NAME "
                "  SELECT id + 1e2, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(id + 0.01)" '
                "  UNION ALL BY NAME "
                "  SELECT id + 1e-2, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "main.date_part(\'year\', CAST(\'2024-01-01\' AS DATE))" '
                "  UNION ALL BY NAME "
                "  SELECT EXTRACT(YEAR FROM DATE '2024-01-01'), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "to_days(CAST(trunc(CAST(1 AS DOUBLE)) AS INTEGER))" '
                "  UNION ALL BY NAME "
                "  SELECT INTERVAL 1 DAY, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "CASE  WHEN (CAST(\'t\' AS BOOLEAN)) THEN (NULL) ELSE NULL END" '
                "  UNION ALL BY NAME "
                "  SELECT CASE WHEN TRUE THEN NULL END, email FROM users"
                ") z(a, b)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r21_finding2_validator_mixed_substr_and_substring_across_dialects(self):
        """`inject_limit` handles queries containing both `substr(...)` and `substring(...)`."""
        from sqlkeeper.validator import inject_limit

        for sql in (
            "SELECT substr('ab', 1), substring('ab', 2)",
            "SELECT substr('ab', 1, 1), substring('ab' FROM 2 FOR 1)",
        ):
            for dialect in (None, "duckdb", "sqlite", "postgres"):
                rewritten = inject_limit(sql, 10, dialect=dialect)
                assert "SUBSTR(" in rewritten.upper()
                assert "SUBSTRING(" in rewritten.upper()
                assert "LIMIT 10" in rewritten.upper()

    def test_r21_finding3_distinct_literal_arguments_do_not_conflate_in_by_name(self):
        """`substr(email, 2)` and `substr(email, 1)` stay distinct in BY NAME (no false positive)."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql, col in (
            (
                (
                    'SELECT "substr(email, 2)" FROM ('
                    '  SELECT 1 AS "substr(email, 2)" '
                    "  UNION ALL BY NAME "
                    "  SELECT substr(email, 1) FROM users"
                    ") z"
                ),
                "substr(email, 2)",
            ),
            (
                (
                    'SELECT "replace(email, \'a\', \'b\')" FROM ('
                    '  SELECT 1 AS "replace(email, \'a\', \'b\')" '
                    "  UNION ALL BY NAME "
                    "  SELECT replace(email, 'x', 'y') FROM users"
                    ") z"
                ),
                "replace(email, 'a', 'b')",
            ),
        ):
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([col], [[1], [None]], None, a_red, pii_redact)
            assert red_rows == [[1], [None]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction([col], [[1], [None]], None, a_hash, pii_hash)
            assert hash_rows == [[1], [None]]


class TestCodexRound22PiiFixes:
    """Regression tests for Codex round-22 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r22_finding1_decimal_scale_interval_string_trailing_dot_and_null_trim(self):
        """DuckDB `DECIMAL(5)`->`DECIMAL(5,0)`, `INTERVAL '1' DAY`, `1.e2`, and `TRIM(NULL)` align."""
        from sqlkeeper.validator import inject_limit

        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "CAST(id AS DECIMAL(5,0))" '
                "  UNION ALL BY NAME "
                "  SELECT id::DECIMAL(5), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "to_days(CAST(trunc(CAST(\'1\' AS DOUBLE)) AS INTEGER))" '
                "  UNION ALL BY NAME "
                "  SELECT INTERVAL '1' DAY, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "to_days(CAST(trunc(CAST(\'1.5\' AS DOUBLE)) AS INTEGER))" '
                "  UNION ALL BY NAME "
                "  SELECT INTERVAL '1.5' DAY, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(id + 100.0)" '
                "  UNION ALL BY NAME "
                "  SELECT id + 1.e2, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "main.""trim""(NULL)" '
                "  UNION ALL BY NAME "
                "  SELECT TRIM(NULL), email FROM users"
                ") z(a, b)"
            ),
        ):
            for candidate_sql in (sql, inject_limit(sql, 100, dialect="duckdb")):
                assert (
                    len(
                        analyze_sql_pii(
                            candidate_sql, pii_config=pii_block, dialect="duckdb"
                        ).violations
                    )
                    == 1
                )
                a_red = analyze_sql_pii(candidate_sql, pii_config=pii_redact, dialect="duckdb")
                red_rows, _, _ = apply_redaction(
                    ["b"], [[None], ["canary"]], None, a_red, pii_redact
                )
                assert red_rows == [[None], ["[REDACTED]"]]
                a_hash = analyze_sql_pii(candidate_sql, pii_config=pii_hash, dialect="duckdb")
                hash_rows, _, _ = apply_redaction(
                    ["b"], [[None], ["canary"]], None, a_hash, pii_hash
                )
                assert "canary" not in str(hash_rows)
                assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r22_finding2_distinct_operators_and_reordered_arguments_stay_unrestricted(self):
        """Distinct operators (`=` vs `!=`, `+` vs `-`) and swapped literal args do not conflate."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql, col in (
            (
                (
                    "SELECT b FROM ("
                    '  SELECT NULL AS "(\'x\' != \'y\')" '
                    "  UNION ALL BY NAME "
                    "  SELECT 'x' = 'y', email FROM users"
                    ") z(a, b)"
                ),
                "b",
            ),
            (
                (
                    "SELECT b FROM ("
                    '  SELECT NULL AS "(id + 1)" '
                    "  UNION ALL BY NAME "
                    "  SELECT id - 1, email FROM users"
                    ") z(a, b)"
                ),
                "b",
            ),
            (
                (
                    'SELECT "replace(email, \'a\', \'b\')" FROM ('
                    '  SELECT 1 AS "replace(email, \'a\', \'b\')" '
                    "  UNION ALL BY NAME "
                    "  SELECT replace(email, 'b', 'a') FROM users"
                    ") z"
                ),
                "replace(email, 'a', 'b')",
            ),
            (
                (
                    'SELECT "substr(email, 1, 2)" FROM ('
                    '  SELECT 1 AS "substr(email, 1, 2)" '
                    "  UNION ALL BY NAME "
                    "  SELECT substr(email, 2, 1) FROM users"
                    ") z"
                ),
                "substr(email, 1, 2)",
            ),
        ):
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([col], [[None], [False]], None, a_red, pii_redact)
            assert red_rows == [[None], [False]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction([col], [[None], [False]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [False]]

    def test_r22_finding3_sqlite_inject_limit_preserves_unaliased_column_semantics(self):
        """`inject_limit` preserves verbatim SQLite expressions so outer column references keep working."""
        import sqlite3

        from sqlkeeper.validator import inject_limit

        sql = """SELECT "substring('abc',2)" FROM (SELECT substr('abc',1), substring('abc',2)) z"""
        con = sqlite3.connect(":memory:")
        orig_rows = con.execute(sql).fetchall()
        assert orig_rows == [("bc",)]

        rewritten = inject_limit(sql, 100, dialect="sqlite")
        assert con.execute(rewritten).fetchall() == [("bc",)]

        clamped = inject_limit(f"{sql} LIMIT 50000", 100, max_limit=25, dialect="sqlite")
        assert con.execute(clamped).fetchall() == [("bc",)]
        assert "LIMIT 25" in clamped.upper()

        # DuckDB INTERVAL 1 DAY is also preserved verbatim through inject_limit
        duck_sql = "SELECT INTERVAL 1 DAY, email FROM users"
        duck_rewritten = inject_limit(duck_sql, 100, dialect="duckdb")
        assert "INTERVAL 1 DAY" in duck_rewritten


class TestCodexRound23PiiFixes:
    """Regression tests for Codex round-23 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r23_finding1_power_glob_like_escape_unary_plus_and_simple_case_in_by_name(self):
        """DuckDB `**`, `GLOB`, `LIKE ... ESCAPE`, unary `+`, and multi-branch simple `CASE` align."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(id ** 2)" '
                "  UNION ALL BY NAME "
                "  SELECT id ** 2, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(""name"" ~~~ \'a*\')" '
                "  UNION ALL BY NAME "
                "  SELECT name GLOB 'a*', email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "main.like_escape(""name"", \'a%\', \'!\')" '
                "  UNION ALL BY NAME "
                "  SELECT name LIKE 'a%' ESCAPE '!', email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "+(id)" '
                "  UNION ALL BY NAME "
                "  SELECT +(id), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(id + +(1))" '
                "  UNION ALL BY NAME "
                "  SELECT id + +1, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "CASE  WHEN ((id = 1)) THEN (\'a\') WHEN ((id = 2)) THEN (\'b\') ELSE NULL END" '
                "  UNION ALL BY NAME "
                "  SELECT CASE id WHEN 1 THEN 'a' WHEN 2 THEN 'b' END, email FROM users"
                ") z(a, b)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r23_finding2_mixed_quoted_and_unquoted_intervals_in_by_name(self):
        """Mixed `INTERVAL '1' DAY + INTERVAL 2 DAY` aligns in BY NAME without conflating swapped order."""
        from sqlkeeper.validator import inject_limit

        pii_block, pii_redact, pii_hash = self._configs()

        sql = (
            "SELECT b FROM ("
            '  SELECT NULL AS "(to_days(CAST(trunc(CAST(\'1\' AS DOUBLE)) AS INTEGER)) '
            '+ to_days(CAST(trunc(CAST(2 AS DOUBLE)) AS INTEGER)))" '
            "  UNION ALL BY NAME "
            "  SELECT INTERVAL '1' DAY + INTERVAL 2 DAY, email FROM users"
            ") z(a, b)"
        )
        for candidate in (sql, inject_limit(sql, 100, dialect="duckdb")):
            assert (
                len(analyze_sql_pii(candidate, pii_config=pii_block, dialect="duckdb").violations)
                == 1
            )
            a_red = analyze_sql_pii(candidate, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(candidate, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

        # Precision control: swapped interval order (`2` + `1` vs `1` + `2`) stays unrestricted
        sql_swapped = (
            "SELECT b FROM ("
            '  SELECT NULL AS "(to_days(CAST(trunc(CAST(\'2\' AS DOUBLE)) AS INTEGER)) '
            '+ to_days(CAST(trunc(CAST(1 AS DOUBLE)) AS INTEGER)))" '
            "  UNION ALL BY NAME "
            "  SELECT INTERVAL '1' DAY + INTERVAL 2 DAY, email FROM users"
            ") z(a, b)"
        )
        assert analyze_sql_pii(sql_swapped, pii_config=pii_block, dialect="duckdb").violations == []

    def test_r23_finding3_unrelated_functions_do_not_match_renameable_functions(self):
        """`lower(NULL)` and `lower(email)` do not conflate with `TRIM(NULL)` / `TRIM(email)`."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql, col in (
            (
                (
                    "SELECT b FROM ("
                    '  SELECT NULL AS "lower(NULL)" '
                    "  UNION ALL BY NAME "
                    "  SELECT TRIM(NULL), email FROM users"
                    ") z(a, b)"
                ),
                "b",
            ),
            (
                (
                    'SELECT "lower(email)" FROM ('
                    '  SELECT 1 AS "lower(email)" '
                    "  UNION ALL BY NAME "
                    "  SELECT TRIM(email) FROM users"
                    ") z"
                ),
                "lower(email)",
            ),
        ):
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([col], [[None], [None]], None, a_red, pii_redact)
            assert red_rows == [[None], [None]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction([col], [[None], [None]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [None]]


class TestCodexRound24PiiFixes:
    """Regression tests for Codex round-24 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r24_finding1_function_aliases_and_compound_calls_in_by_name(self):
        """`ceiling(id) + 1`, `char_length(name) + 1`, and `len(name) + 1` align in BY NAME."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(ceiling(id) + 1)" '
                "  UNION ALL BY NAME "
                "  SELECT ceiling(id) + 1, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(char_length(""name"") + 1)" '
                "  UNION ALL BY NAME "
                "  SELECT char_length(name) + 1, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(len(""name"") + 1)" '
                "  UNION ALL BY NAME "
                "  SELECT len(name) + 1, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "ceiling(id)" '
                "  UNION ALL BY NAME "
                "  SELECT ceiling(id), email FROM users"
                ") z(a, b)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r24_finding2_bare_unary_plus_and_compound_power_in_by_name(self):
        """Bare `SELECT +id` and `abs(id) ** 2` keep lineage in BY NAME without conflating bare `id`."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "+(id)" '
                "  UNION ALL BY NAME "
                "  SELECT +id, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "+(users.id)" '
                "  UNION ALL BY NAME "
                "  SELECT +users.id, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(abs(id) ** 2)" '
                "  UNION ALL BY NAME "
                "  SELECT abs(id) ** 2, email FROM users"
                ") z(a, b)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

        # Precision control: bare `id` without unary `+` does NOT match `"+(id)"`
        sql_safe = (
            "SELECT b FROM ("
            '  SELECT NULL AS "+(id)" '
            "  UNION ALL BY NAME "
            "  SELECT id, email FROM users"
            ") z(a, b)"
        )
        assert analyze_sql_pii(sql_safe, pii_config=pii_block, dialect="duckdb").violations == []

    def test_r24_finding3_distinct_add_vs_mul_and_pow_stay_unrestricted(self):
        """`id * 2` and `id ** 2` do not falsely match explicit alias `"(id + 2)"`."""
        pii_block, pii_redact, pii_hash = self._configs()

        for expr_sql in ("id * 2", "id ** 2"):
            sql = (
                "SELECT b FROM ("
                '  SELECT NULL AS "(id + 2)" '
                "  UNION ALL BY NAME "
                f"  SELECT {expr_sql}, email FROM users"
                ") z(a, b)"
            )
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], [6]], None, a_red, pii_redact)
            assert red_rows == [[None], [6]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], [6]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [6]]

    def test_r24_finding4_nested_simple_case_expansion_is_bounded_and_conservative(self):
        """9-level nested simple CASE stays O(N) in AST size while preserving conservative lineage."""
        import sqlglot

        from sqlkeeper.pii import _canonicalize_duckdb_ast

        pii_block, pii_redact, pii_hash = self._configs()

        nested = "id + 1"
        for _ in range(9):
            nested = f"CASE {nested} WHEN 1 THEN 1 WHEN 2 THEN 2 END"

        node = sqlglot.parse_one(f"SELECT {nested} FROM users", read="duckdb").expressions[0]
        canon = _canonicalize_duckdb_ast(node)
        canon_nodes = sum(1 for _ in canon.walk())
        assert canon_nodes < 300

        # Build DuckDB's actual 9-level searched-CASE alias (matches 2-column BY NAME alignment)
        searched_alias = "(id + 1)"
        for _ in range(9):
            searched_alias = (
                f"CASE  WHEN (({searched_alias} = 1)) THEN (1) "
                f"WHEN (({searched_alias} = 2)) THEN (2) ELSE NULL END"
            )
        sql = (
            "SELECT b FROM ("
            f'  SELECT NULL AS "{searched_alias}" '
            "  UNION ALL BY NAME "
            f"  SELECT {nested}, email FROM users"
            ") z(a, b)"
        )
        assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]
        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[1][0]).startswith("sha256:")


class TestCodexRound25PiiFixes:
    """Regression tests for Codex round-25 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r25_finding1_ilike_and_not_ilike_do_not_misclassify_star_as_multiply(self):
        """`ILIKE` (`~~*`) and `NOT ILIKE` (`!~~*`) preserve restricted lineage without conflating."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(""name"" ~~* \'s%\')" '
                "  UNION ALL BY NAME "
                "  SELECT name ILIKE 's%', email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(""name"" !~~* \'s%\')" '
                "  UNION ALL BY NAME "
                "  SELECT name NOT ILIKE 's%', email FROM users"
                ") z(a, b)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

        # Precision control: `ILIKE` does not match `!~~*`
        sql_safe = (
            "SELECT b FROM ("
            '  SELECT NULL AS "(""name"" !~~* \'s%\')" '
            "  UNION ALL BY NAME "
            "  SELECT name ILIKE 's%', email FROM users"
            ") z(a, b)"
        )
        assert analyze_sql_pii(sql_safe, pii_config=pii_block, dialect="duckdb").violations == []

    def test_r25_finding2_bounded_nested_case_inside_function_preserves_lineage(self):
        """`abs(CASE ...)` preserves conservative lineage at both 3-level and 9-level nesting."""
        pii_block, pii_redact, pii_hash = self._configs()

        for depth in (3, 9):
            expr = "id + 1"
            alias_inner = "(id + 1)"
            for _ in range(depth):
                expr = f"CASE {expr} WHEN 1 THEN 1 WHEN 2 THEN 2 END"
                alias_inner = (
                    f"CASE  WHEN (({alias_inner} = 1)) THEN (1) "
                    f"WHEN (({alias_inner} = 2)) THEN (2) ELSE NULL END"
                )
            sql = (
                "SELECT b FROM ("
                f'  SELECT NULL AS "abs({alias_inner})" '
                "  UNION ALL BY NAME "
                f"  SELECT abs({expr}), email FROM users"
                ") z(a, b)"
            )
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r25_finding3_comments_between_unary_plus_and_column(self):
        """Block and line comments between unary `+` and a column preserve `+(id)` lineage."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "+(id)" '
                "  UNION ALL BY NAME "
                "  SELECT + /* note */ id, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "+(id)" '
                "  UNION ALL BY NAME "
                "  SELECT + -- note\n id, email FROM users"
                ") z(a, b)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r25_finding4_distinct_unaliased_function_spellings_keep_separate_by_name_slots(self):
        """`ceil(id)` vs `ceiling(id)` and `char_length(name)` vs `len(name)` keep 3 slots."""
        pii_block, pii_redact, pii_hash = self._configs()

        for fn_a, fn_b in (("ceil(id)", "ceiling(id)"), ("char_length(name)", "len(name)")):
            sql_c = (
                "SELECT c FROM ("
                f"  SELECT {fn_a} FROM users "
                "  UNION ALL BY NAME "
                f"  SELECT {fn_b}, email FROM users"
                ") z(a, b, c)"
            )
            assert (
                len(analyze_sql_pii(sql_c, pii_config=pii_block, dialect="duckdb").violations) == 1
            )
            a_red = analyze_sql_pii(sql_c, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql_c, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

            # Safe column `b` remains unrestricted
            sql_b = (
                "SELECT b FROM ("
                f"  SELECT {fn_a} FROM users "
                "  UNION ALL BY NAME "
                f"  SELECT {fn_b}, email FROM users"
                ") z(a, b, c)"
            )
            assert analyze_sql_pii(sql_b, pii_config=pii_block, dialect="duckdb").violations == []

    def test_r25_precision_abs_plus_one_does_not_conflate_with_ceiling_plus_one(self):
        """`abs(id) + 1` stays unrestricted against explicit alias `"(ceiling(id) + 1)"`."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql = (
            "SELECT b FROM ("
            '  SELECT NULL AS "(ceiling(id) + 1)" '
            "  UNION ALL BY NAME "
            "  SELECT abs(id) + 1, email FROM users"
            ") z(a, b)"
        )
        assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [[None], [4]], None, a_red, pii_redact)
        assert red_rows == [[None], [4]]
        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [[None], [4]], None, a_hash, pii_hash)
        assert hash_rows == [[None], [4]]


class TestCodexRound26PiiFixes:
    """Regression tests for Codex round-26 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r26_finding1_operator_to_function_rewrites_in_by_name(self):
        """DuckDB `ILIKE/LIKE ESCAPE`, `NOT` variants, `SIMILAR TO`, `^`, and `[id]` align in BY NAME."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "main.ilike_escape(""name"", \'s%\', \'#\')" '
                "  UNION ALL BY NAME "
                "  SELECT name ILIKE 's%' ESCAPE '#', email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "main.not_ilike_escape(""name"", \'s%\', \'#\')" '
                "  UNION ALL BY NAME "
                "  SELECT name NOT ILIKE 's%' ESCAPE '#', email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "main.not_like_escape(""name"", \'s%\', \'#\')" '
                "  UNION ALL BY NAME "
                "  SELECT name NOT LIKE 's%' ESCAPE '#', email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "regexp_full_match(""name"", \'s%\')" '
                "  UNION ALL BY NAME "
                "  SELECT name SIMILAR TO 's%', email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(id ^ 2)" '
                "  UNION ALL BY NAME "
                "  SELECT id ^ 2, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "main.list_value(id)" '
                "  UNION ALL BY NAME "
                "  SELECT [id], email FROM users"
                ") z(a, b)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r26_finding2_quoted_function_names_align_with_unquoted_in_by_name(self):
        """`\"ceiling\"(id)`, `\"len\"(name)`, and `\"char_length\"(name)` align with unquoted calls."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                "  SELECT ceiling(id) FROM users "
                "  UNION ALL BY NAME "
                '  SELECT "ceiling"(id), email FROM users'
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT len(name) FROM users "
                "  UNION ALL BY NAME "
                '  SELECT "len"(name), email FROM users'
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT char_length(name) FROM users "
                "  UNION ALL BY NAME "
                '  SELECT "char_length"(name), email FROM users'
                ") z(a, b)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r26_finding3_nested_function_spellings_stay_distinct_in_by_name(self):
        """`ceiling(ceil(id))` and `ceiling(ceiling(id))` stay distinct (email in `c`, safe `b`)."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql_c = (
            "SELECT c FROM ("
            "  SELECT ceiling(ceil(id)) FROM users "
            "  UNION ALL BY NAME "
            "  SELECT ceiling(ceiling(id)), email FROM users"
            ") z(a, b, c)"
        )
        assert len(analyze_sql_pii(sql_c, pii_config=pii_block, dialect="duckdb").violations) == 1
        a_red = analyze_sql_pii(sql_c, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]
        a_hash = analyze_sql_pii(sql_c, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[1][0]).startswith("sha256:")

        sql_b = (
            "SELECT b FROM ("
            "  SELECT ceiling(ceil(id)) FROM users "
            "  UNION ALL BY NAME "
            "  SELECT ceiling(ceiling(id)), email FROM users"
            ") z(a, b, c)"
        )
        assert analyze_sql_pii(sql_b, pii_config=pii_block, dialect="duckdb").violations == []

    def test_r26_finding4_reverse_ilike_control_stays_unrestricted(self):
        """`name NOT ILIKE 's%'` does not falsely match positive `(\"name\" ~~* 's%')`."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql = (
            "SELECT b FROM ("
            '  SELECT NULL AS "(""name"" ~~* \'s%\')" '
            "  UNION ALL BY NAME "
            "  SELECT name NOT ILIKE 's%', email FROM users"
            ") z(a, b)"
        )
        assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [[None], [False]], None, a_red, pii_redact)
        assert red_rows == [[None], [False]]
        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [[None], [False]], None, a_hash, pii_hash)
        assert hash_rows == [[None], [False]]


class TestCodexRound27PiiFixes:
    """Regression tests for Codex round-27 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r27_finding1_compound_not_ilike_and_not_like_with_is_not_null(self):
        """Compound `NOT ILIKE` / `NOT LIKE` + `IS NOT NULL` preserves lineage via `not_count`."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "((""name"" !~~* \'s%\') AND (id IS NOT NULL))" '
                "  UNION ALL BY NAME "
                "  SELECT name NOT ILIKE 's%' AND id IS NOT NULL, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "((""name"" !~~ \'s%\') AND (id IS NOT NULL))" '
                "  UNION ALL BY NAME "
                "  SELECT name NOT LIKE 's%' AND id IS NOT NULL, email FROM users"
                ") z(a, b)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

        # Safe control: positive `ILIKE` with `IS NOT NULL` does not match `!~~*`
        sql_safe = (
            "SELECT b FROM ("
            '  SELECT NULL AS "((""name"" !~~* \'s%\') AND (id IS NOT NULL))" '
            "  UNION ALL BY NAME "
            "  SELECT name ILIKE 's%' AND id IS NOT NULL, email FROM users"
            ") z(a, b, c)"
        )
        assert analyze_sql_pii(sql_safe, pii_config=pii_block, dialect="duckdb").violations == []

    def test_r27_finding2_power_pow_dstar_and_caret_stay_distinct_in_by_name(self):
        """`power(id, 2)`, `pow(id, 2)`, and `id ** 2` stay distinct from `\"(id ^ 2)\"`."""
        pii_block, pii_redact, pii_hash = self._configs()

        for expr_sql in ("power(id, 2)", "pow(id, 2)", "id ** 2"):
            sql = (
                "SELECT b FROM ("
                '  SELECT NULL AS "(id ^ 2)" '
                "  UNION ALL BY NAME "
                f"  SELECT {expr_sql}, email FROM users"
                ") z(a, b, c)"
            )
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], [9.0]], None, a_red, pii_redact)
            assert red_rows == [[None], [9.0]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], [9.0]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [9.0]]

    def test_r27_finding3_array_keyword_syntax_stays_distinct_from_list_value(self):
        """`ARRAY[id]` aligns with `\"(ARRAY[id])\"` and stays distinct from `main.list_value(id)`."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql_safe = (
            "SELECT b FROM ("
            '  SELECT NULL AS "main.list_value(id)" '
            "  UNION ALL BY NAME "
            "  SELECT ARRAY[id], email FROM users"
            ") z(a, b, c)"
        )
        assert analyze_sql_pii(sql_safe, pii_config=pii_block, dialect="duckdb").violations == []

        sql_restricted = (
            "SELECT b FROM ("
            '  SELECT NULL AS "(ARRAY[id])" '
            "  UNION ALL BY NAME "
            "  SELECT ARRAY[id], email FROM users"
            ") z(a, b)"
        )
        assert (
            len(analyze_sql_pii(sql_restricted, pii_config=pii_block, dialect="duckdb").violations)
            == 1
        )
        a_red = analyze_sql_pii(sql_restricted, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]
        a_hash = analyze_sql_pii(sql_restricted, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)

    def test_r27_finding4_outer_not_escape_stays_distinct_from_not_ilike_escape(self):
        """`NOT (name ILIKE 's%' ESCAPE '#')` stays distinct from `main.not_ilike_escape(...)`."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql_safe = (
            "SELECT b FROM ("
            '  SELECT NULL AS "main.not_ilike_escape(""name"", \'s%\', \'#\')" '
            "  UNION ALL BY NAME "
            "  SELECT NOT (name ILIKE 's%' ESCAPE '#'), email FROM users"
            ") z(a, b, c)"
        )
        assert analyze_sql_pii(sql_safe, pii_config=pii_block, dialect="duckdb").violations == []

        sql_restricted = (
            "SELECT b FROM ("
            '  SELECT NULL AS "(NOT main.ilike_escape(""name"", \'s%\', \'#\'))" '
            "  UNION ALL BY NAME "
            "  SELECT NOT (name ILIKE 's%' ESCAPE '#'), email FROM users"
            ") z(a, b)"
        )
        assert (
            len(analyze_sql_pii(sql_restricted, pii_config=pii_block, dialect="duckdb").violations)
            == 1
        )
        a_red = analyze_sql_pii(sql_restricted, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]
        a_hash = analyze_sql_pii(sql_restricted, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)


class TestCodexRound28PiiFixes:
    """Regression tests for Codex round-28 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r28_finding1_power_with_null_operands_preserves_lineage(self):
        """`id ^ NULL`, `NULL ** 2`, and `NULL ^ NULL` align in DuckDB BY NAME."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(id ^ NULL)" '
                "  UNION ALL BY NAME "
                "  SELECT id ^ NULL, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(NULL ** 2)" '
                "  UNION ALL BY NAME "
                "  SELECT NULL ** 2, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(NULL ^ NULL)" '
                "  UNION ALL BY NAME "
                "  SELECT NULL ^ NULL, email FROM users"
                ") z(a, b)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r28_finding2_compound_not_like_vs_not_ilike_do_not_conflate(self):
        """`!~~` (NOT LIKE) does not match `NOT ILIKE`, and `!~~*` does not match `NOT LIKE`."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "((""name"" !~~ \'s%\') AND (id IS NOT NULL))" '
                "  UNION ALL BY NAME "
                "  SELECT name NOT ILIKE 's%' AND id IS NOT NULL, email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "((""name"" !~~* \'s%\') AND (id IS NOT NULL))" '
                "  UNION ALL BY NAME "
                "  SELECT name NOT LIKE 's%' AND id IS NOT NULL, email FROM users"
                ") z(a, b, c)"
            ),
        ):
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], [False]], None, a_red, pii_redact)
            assert red_rows == [[None], [False]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], [False]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [False]]

    def test_r28_finding3_array_parens_and_prefix_not_escape_preserve_lineage(self):
        """`ARRAY[(id)]`, `ARRAY[NULL]`, and prefix `NOT name ILIKE ... ESCAPE` align cleanly."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(ARRAY[id])" '
                "  UNION ALL BY NAME "
                "  SELECT ARRAY[(id)], email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(ARRAY[NULL])" '
                "  UNION ALL BY NAME "
                "  SELECT ARRAY[NULL], email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                '  SELECT NULL AS "(NOT main.ilike_escape(""name"", \'s%\', \'#\'))" '
                "  UNION ALL BY NAME "
                "  SELECT NOT name ILIKE 's%' ESCAPE '#', email FROM users"
                ") z(a, b)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r28_finding4_distinct_unaliased_array_and_pow_spellings_keep_separate_slots(self):
        """`[id]` vs `ARRAY[id]` and `pow(id, 2)` vs `power(id, 2)` keep 3 BY NAME slots."""
        pii_block, pii_redact, pii_hash = self._configs()

        for expr_a, expr_b in (("[id]", "ARRAY[id]"), ("pow(id, 2)", "power(id, 2)")):
            sql_c = (
                "SELECT c FROM ("
                f"  SELECT {expr_a} FROM users "
                "  UNION ALL BY NAME "
                f"  SELECT {expr_b}, email FROM users"
                ") z(a, b, c)"
            )
            assert (
                len(analyze_sql_pii(sql_c, pii_config=pii_block, dialect="duckdb").violations) == 1
            )
            a_red = analyze_sql_pii(sql_c, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql_c, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

            # Safe column `b` remains unrestricted
            sql_b = (
                "SELECT b FROM ("
                f"  SELECT {expr_a} FROM users "
                "  UNION ALL BY NAME "
                f"  SELECT {expr_b}, email FROM users"
                ") z(a, b, c)"
            )
            assert analyze_sql_pii(sql_b, pii_config=pii_block, dialect="duckdb").violations == []


class TestCodexRound29PiiFixes:
    """Regression tests for Codex round-29 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r29_finding1_nested_not_around_not_ilike_escape_preserves_lineage(self):
        """`NOT (name NOT ILIKE 's%' ESCAPE '#')` aligns with `(NOT main.not_ilike_escape(...))`."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql = (
            "SELECT b FROM ("
            '  SELECT NULL AS "(NOT main.not_ilike_escape(""name"", \'s%\', \'#\'))" '
            "  UNION ALL BY NAME "
            "  SELECT NOT (name NOT ILIKE 's%' ESCAPE '#'), email FROM users"
            ") z(a, b)"
        )
        assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]
        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r29_finding2_comments_before_func_lparen_preserve_restoration(self):
        """`pow /* comment */ (id, 2)` aligns with `pow(id, 2)` in BY NAME."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql = (
            "SELECT b FROM ("
            "  SELECT pow(id, 2) FROM users "
            "  UNION ALL BY NAME "
            "  SELECT pow /* comment */ (id, 2), email FROM users"
            ") z(a, b)"
        )
        assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]
        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)

    def test_r29_finding3_array_null_distinction_and_unaliased_separation(self):
        """`ARRAY[NULL]` stays distinct from `main.list_value(NULL)` and `[NULL]`."""
        pii_block, pii_redact, pii_hash = self._configs()

        # Precision control: `ARRAY[NULL]` does not match `main.list_value(NULL)`
        sql_safe = (
            "SELECT b FROM ("
            '  SELECT NULL AS "main.list_value(NULL)" '
            "  UNION ALL BY NAME "
            "  SELECT ARRAY[NULL], email FROM users"
            ") z(a, b, c)"
        )
        assert analyze_sql_pii(sql_safe, pii_config=pii_block, dialect="duckdb").violations == []

        # Exposure check: `[NULL]` vs `ARRAY[NULL]` exposes restricted `email` in `c`
        sql_c = (
            "SELECT c FROM ("
            "  SELECT [NULL] "
            "  UNION ALL BY NAME "
            "  SELECT ARRAY[NULL], email FROM users"
            ") z(a, b, c)"
        )
        assert len(analyze_sql_pii(sql_c, pii_config=pii_block, dialect="duckdb").violations) == 1
        a_red = analyze_sql_pii(sql_c, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]
        a_hash = analyze_sql_pii(sql_c, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)

    def test_r29_finding4_ambiguous_null_powers_do_not_merge_unconditionally(self):
        """`SELECT NULL ^ NULL UNION ALL BY NAME SELECT NULL ** NULL, email` catches `email` in `c`."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql = (
            "SELECT c FROM ("
            "  SELECT NULL ^ NULL "
            "  UNION ALL BY NAME "
            "  SELECT NULL ** NULL, email FROM users"
            ") z(a, b, c)"
        )
        assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]
        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)

    def test_r29_finding5_unaliased_prefix_and_infix_not_escape_keep_separate_slots(self):
        """`NOT name ILIKE ... ESCAPE` and `name NOT ILIKE ... ESCAPE` stay in separate BY NAME slots."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql_c = (
            "SELECT c FROM ("
            "  SELECT NOT name ILIKE 's%' ESCAPE '#' FROM users "
            "  UNION ALL BY NAME "
            "  SELECT name NOT ILIKE 's%' ESCAPE '#', email FROM users"
            ") z(a, b, c)"
        )
        assert len(analyze_sql_pii(sql_c, pii_config=pii_block, dialect="duckdb").violations) == 1
        a_red = analyze_sql_pii(sql_c, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]
        a_hash = analyze_sql_pii(sql_c, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)

        # Safe column `b` remains unrestricted
        sql_b = (
            "SELECT b FROM ("
            "  SELECT NOT name ILIKE 's%' ESCAPE '#' FROM users "
            "  UNION ALL BY NAME "
            "  SELECT name NOT ILIKE 's%' ESCAPE '#', email FROM users"
            ") z(a, b, c)"
        )
        assert analyze_sql_pii(sql_b, pii_config=pii_block, dialect="duckdb").violations == []


class TestCodexRound30PiiFixes:
    """Regression tests for Codex round-30 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r30_finding1_prefix_not_with_null_pattern_aligns_in_by_name(self):
        """`NOT (name ILIKE NULL ESCAPE '#')` aligns with `NOT name ILIKE NULL ESCAPE '#'`."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql = (
            "SELECT b FROM ("
            "  SELECT NOT (name ILIKE NULL ESCAPE '#') FROM users "
            "  UNION ALL BY NAME "
            "  SELECT NOT name ILIKE NULL ESCAPE '#', email FROM users"
            ") z(a, b)"
        )
        assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]
        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r30_finding2_is_not_null_inside_subject_not_misclassified_as_infix_not(self):
        """`IS NOT NULL` inside a subject cast does not turn prefix `NOT` into infix `NOT ILIKE`."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql = (
            "SELECT b FROM ("
            "  SELECT NOT ((name IS NOT NULL)::VARCHAR ILIKE 's%' ESCAPE '#') FROM users "
            "  UNION ALL BY NAME "
            "  SELECT NOT (name IS NOT NULL)::VARCHAR ILIKE 's%' ESCAPE '#', email FROM users"
            ") z(a, b)"
        )
        assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]
        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)

    def test_r30_finding3_sibling_arrays_and_subqueries_do_not_corrupt_projection_boundaries(self):
        """Nested commas inside adjacent arrays do not mislead NULL-array or NULL-power slicing."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql, col in (
            (
                (
                    "SELECT c FROM ("
                    "  SELECT ARRAY[NULL] FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT ARRAY[NULL], [NULL, id], email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT NULL ^ NULL FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT NULL ^ NULL, [NULL ** NULL, id], email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT ARRAY[NULL] FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT [NULL, id], ARRAY[NULL], email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT d FROM ("
                    "  SELECT ARRAY[NULL] FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT (SELECT 1), ARRAY[NULL], [NULL, id], email FROM users"
                    ") z(a, b, c, d)"
                ),
                "d",
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([col], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction([col], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)

        # Safe control: `[NULL, id]` in `b` stays unrestricted
        sql_safe = (
            "SELECT b FROM ("
            "  SELECT ARRAY[NULL] FROM users "
            "  UNION ALL BY NAME "
            "  SELECT ARRAY[NULL], [NULL, id], email FROM users"
            ") z(a, b, c)"
        )
        assert analyze_sql_pii(sql_safe, pii_config=pii_block, dialect="duckdb").violations == []


class TestCodexRound31PiiFixes:
    """Regression tests for Codex round-31 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r31_finding1_infix_not_like_and_ilike_with_null_subject_keep_separate_slots(self):
        """`NOT (NULL ILIKE ...)` and `NULL NOT ILIKE ...` stay distinct in BY NAME."""
        pii_block, pii_redact, pii_hash = self._configs()

        for expr_a, expr_b in (
            ("NOT (NULL ILIKE 's%' ESCAPE '#')", "NULL NOT ILIKE 's%' ESCAPE '#'"),
            ("NOT (NULL LIKE 's%' ESCAPE '#')", "NULL NOT LIKE 's%' ESCAPE '#'"),
            (
                "NOT (NULL::VARCHAR ILIKE 's%' ESCAPE '#')",
                "NULL::VARCHAR NOT ILIKE 's%' ESCAPE '#'",
            ),
            ("NOT (NULL ILIKE NULL ESCAPE NULL)", "NULL NOT ILIKE NULL ESCAPE NULL"),
        ):
            sql_c = (
                "SELECT c FROM ("
                f"  SELECT {expr_a} FROM users "
                "  UNION ALL BY NAME "
                f"  SELECT {expr_b}, email FROM users"
                ") z(a, b, c)"
            )
            assert (
                len(analyze_sql_pii(sql_c, pii_config=pii_block, dialect="duckdb").violations) == 1
            )
            a_red = analyze_sql_pii(sql_c, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql_c, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

        sql_safe = (
            "SELECT b FROM ("
            "  SELECT NOT (NULL ILIKE 's%' ESCAPE '#') FROM users "
            "  UNION ALL BY NAME "
            "  SELECT NULL NOT ILIKE 's%' ESCAPE '#', email FROM users"
            ") z(a, b, c)"
        )
        assert analyze_sql_pii(sql_safe, pii_config=pii_block, dialect="duckdb").violations == []

    def test_r31_finding2_struct_literal_commas_do_not_corrupt_projection_boundaries(self):
        """Brace-depth tracking keeps struct literal commas from splitting adjacent projections."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT c FROM ("
                "  SELECT ARRAY[NULL] FROM users "
                "  UNION ALL BY NAME "
                "  SELECT {'x': id, 'y': id}, ARRAY[NULL], email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT c FROM ("
                "  SELECT ARRAY[NULL] FROM users "
                "  UNION ALL BY NAME "
                "  SELECT ARRAY[NULL], {'x': id, 'y': id}, email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT c FROM ("
                "  SELECT NULL ^ NULL FROM users "
                "  UNION ALL BY NAME "
                "  SELECT {'x': id, 'y': id}, NULL ^ NULL, email FROM users"
                ") z(a, b, c)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)

        sql_safe = (
            "SELECT b FROM ("
            "  SELECT ARRAY[NULL] FROM users "
            "  UNION ALL BY NAME "
            "  SELECT {'x': id, 'y': id}, ARRAY[NULL], email FROM users"
            ") z(a, b, c)"
        )
        assert analyze_sql_pii(sql_safe, pii_config=pii_block, dialect="duckdb").violations == []


class TestCodexRound32PiiFixes:
    """Regression tests for Codex round-32 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r32_finding1_unanchored_all_null_not_ilike_escape_preserves_both_forms(self):
        """Unanchored `SELECT NULL NOT ILIKE NULL ESCAPE NULL` emits both prefix and infix forms."""
        pii_block, pii_redact, pii_hash = self._configs()

        sql_b = (
            "SELECT b FROM ("
            "  SELECT NULL NOT ILIKE NULL ESCAPE NULL "
            "  UNION ALL BY NAME "
            "  SELECT NULL NOT ILIKE NULL ESCAPE NULL, email FROM users"
            ") z(a, b)"
        )
        assert len(analyze_sql_pii(sql_b, pii_config=pii_block, dialect="duckdb").violations) == 1
        a_red = analyze_sql_pii(sql_b, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
        assert red_rows == [[None], ["[REDACTED]"]]
        a_hash = analyze_sql_pii(sql_b, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
        assert "canary" not in str(hash_rows)
        assert str(hash_rows[1][0]).startswith("sha256:")

        sql_c = (
            "SELECT c FROM ("
            "  SELECT NOT (NULL ILIKE NULL ESCAPE NULL) "
            "  UNION ALL BY NAME "
            "  SELECT NULL NOT ILIKE NULL ESCAPE NULL, email FROM users"
            ") z(a, b, c)"
        )
        assert len(analyze_sql_pii(sql_c, pii_config=pii_block, dialect="duckdb").violations) == 1

    def test_r32_finding2_multiple_like_operators_in_projection_do_not_misclassify_escape(self):
        """Multiple LIKE/ILIKE operators in one projection classify each operator independently."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                "  SELECT NOT (NULL ILIKE NULL ESCAPE NULL) OR NULL NOT LIKE NULL FROM users "
                "  UNION ALL BY NAME "
                "  SELECT NOT NULL ILIKE NULL ESCAPE NULL OR NULL NOT LIKE NULL, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT NOT (NULL ILIKE NULL ESCAPE NULL) OR NULL NOT ILIKE NULL FROM users "
                "  UNION ALL BY NAME "
                "  SELECT NOT NULL ILIKE NULL ESCAPE NULL OR NULL NOT ILIKE NULL, email FROM users"
                ") z(a, b)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")


class TestCodexRound33PiiFixes:
    """Regression tests for Codex round-33 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r33_finding1_first_branch_ambiguity_preserved_in_by_name_state(self):
        """Ambiguity flag on the first BY NAME branch survives storage, merge, and nested wrappers."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT c FROM ("
                "  SELECT NULL NOT ILIKE NULL ESCAPE NULL OR NULL NOT LIKE NULL "
                "  UNION ALL BY NAME "
                "  SELECT NOT NULL ILIKE NULL ESCAPE NULL OR NULL NOT LIKE NULL, email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT c FROM ("
                "  SELECT * FROM (SELECT NULL NOT ILIKE NULL ESCAPE NULL OR NULL NOT LIKE NULL) s "
                "  UNION ALL BY NAME "
                "  SELECT NOT NULL ILIKE NULL ESCAPE NULL OR NULL NOT LIKE NULL, email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT c FROM ("
                "  (SELECT NULL NOT ILIKE NULL ESCAPE NULL OR NULL NOT LIKE NULL "
                "   UNION ALL SELECT NULL) "
                "  UNION ALL BY NAME "
                "  SELECT NOT NULL ILIKE NULL ESCAPE NULL OR NULL NOT LIKE NULL, email FROM users"
                ") z(a, b, c)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

        # Safe control: column `a` never holds `email`
        sql_safe = (
            "SELECT a FROM ("
            "  SELECT NULL NOT ILIKE NULL ESCAPE NULL OR NULL NOT LIKE NULL "
            "  UNION ALL BY NAME "
            "  SELECT NOT NULL ILIKE NULL ESCAPE NULL OR NULL NOT LIKE NULL, email FROM users"
            ") z(a, b, c)"
        )
        assert analyze_sql_pii(sql_safe, pii_config=pii_block, dialect="duckdb").violations == []

    def test_r33_finding2_multiple_ambiguous_not_escape_pow_array_mixed_combinations(self):
        """Multiple ambiguous NOT ... LIKE/ILIKE ESCAPE, Pow, and Array operators emit mixed forms."""
        pii_block, pii_redact, pii_hash = self._configs()

        # Two mixed ambiguous NOT ... LIKE/ILIKE ESCAPE (both identical -> b, and swapped -> c)
        sql_b = (
            "SELECT b FROM ("
            "  SELECT NULL NOT ILIKE NULL ESCAPE NULL OR NOT NULL LIKE NULL ESCAPE NULL "
            "  UNION ALL BY NAME "
            "  SELECT NULL NOT ILIKE NULL ESCAPE NULL OR NOT NULL LIKE NULL ESCAPE NULL, "
            "         email FROM users"
            ") z(a, b)"
        )
        sql_c = (
            "SELECT c FROM ("
            "  SELECT NULL NOT ILIKE NULL ESCAPE NULL OR NOT NULL LIKE NULL ESCAPE NULL "
            "  UNION ALL BY NAME "
            "  SELECT NOT NULL ILIKE NULL ESCAPE NULL OR NULL NOT LIKE NULL ESCAPE NULL, "
            "         email FROM users"
            ") z(a, b, c)"
        )
        # >4 ambiguous operators (k=5, exceeds bitmask cap, falls back conservatively without blowup)
        expr5 = (
            "NULL NOT ILIKE NULL ESCAPE NULL OR NOT NULL LIKE NULL ESCAPE NULL "
            "OR NULL NOT ILIKE NULL ESCAPE NULL OR NOT NULL LIKE NULL ESCAPE NULL "
            "OR NULL NOT ILIKE NULL ESCAPE NULL"
        )
        sql_k5_b = (
            f"SELECT b FROM (SELECT {expr5} UNION ALL BY NAME SELECT {expr5}, email FROM users) z(a, b)"
        )
        sql_k5_alias = (
            f"SELECT b FROM (SELECT {expr5} UNION ALL BY NAME "
            'SELECT NULL AS "(main.not_ilike_escape(NULL, NULL, NULL) OR (NOT main.like_escape(NULL, NULL, NULL)) '
            "OR main.not_ilike_escape(NULL, NULL, NULL) OR (NOT main.like_escape(NULL, NULL, NULL)) "
            'OR main.not_ilike_escape(NULL, NULL, NULL))", email FROM users) z(a, b)'
        )
        # Mixed ambiguous Pow and Array operators
        sql_pow_b = (
            "SELECT b FROM ("
            "  SELECT NULL ^ NULL + NULL ** NULL "
            "  UNION ALL BY NAME "
            "  SELECT NULL ^ NULL + NULL ** NULL, email FROM users"
            ") z(a, b)"
        )
        sql_arr_b = (
            "SELECT b FROM ("
            "  SELECT [NULL] || ARRAY[NULL] "
            "  UNION ALL BY NAME "
            "  SELECT [NULL] || ARRAY[NULL], email FROM users"
            ") z(a, b)"
        )
        # Chained NULL-only OR explicit alias
        sql_null_or = (
            "SELECT b FROM ("
            "  SELECT NULL = NULL OR NULL = NULL OR NULL = NULL "
            "  UNION ALL BY NAME "
            '  SELECT NULL AS "((NULL = NULL) OR (NULL = NULL) OR (NULL = NULL))", email FROM users'
            ") z(a, b)"
        )

        for col_name, sql in (
            ("b", sql_b),
            ("c", sql_c),
            ("b", sql_k5_b),
            ("b", sql_k5_alias),
            ("b", sql_pow_b),
            ("b", sql_arr_b),
            ("b", sql_null_or),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([col_name], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(
                [col_name], [[None], ["canary"]], None, a_hash, pii_hash
            )
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")


class TestCodexRound34PiiFixes:
    """Regression tests for Codex round-34 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r34_findings_1_to_4_arrays_empty_arrays_and_not_like_with_comp(self):
        """Mixed array syntax with FROM, empty ARRAY[] vs [], >4 mixed arrays, and >4 NOT LIKE + comp."""
        pii_block, pii_redact, pii_hash = self._configs()

        cases = (
            # Finding 1: mixed array syntax with FROM (proj_tokens present)
            (
                "c",
                (
                    "SELECT c FROM ("
                    "  SELECT [NULL] || ARRAY[NULL] FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT ARRAY[NULL] || [NULL], email FROM users"
                    ") z(a, b, c)"
                ),
            ),
            # Finding 2: empty ARRAY[] vs []
            (
                "c",
                (
                    "SELECT c FROM ("
                    "  SELECT ARRAY[] "
                    "  UNION ALL BY NAME "
                    "  SELECT [], email FROM users"
                    ") z(a, b, c)"
                ),
            ),
            (
                "c",
                (
                    "SELECT c FROM ("
                    "  SELECT ARRAY[] FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT [], email FROM users"
                    ") z(a, b, c)"
                ),
            ),
            # Finding 3: 5-array mixed fallback (both NULL and empty arrays)
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT [NULL] || ARRAY[NULL] || [NULL] || ARRAY[NULL] || [NULL] "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "((((main.list_value(NULL) || (ARRAY[NULL])) || main.list_value(NULL)) || (ARRAY[NULL])) || main.list_value(NULL))", '
                    "         email FROM users"
                    ") z(a, b)"
                ),
            ),
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT [] || ARRAY[] || [] || ARRAY[] || [] "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "((((main.list_value() || (ARRAY[])) || main.list_value()) || (ARRAY[])) || main.list_value())", '
                    "         email FROM users"
                    ") z(a, b)"
                ),
            ),
            # Finding 4: 5-NOT-LIKE-ESCAPE mixed fallback alongside ordinary equality comparison
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT NULL NOT LIKE NULL ESCAPE NULL "
                    "    OR NOT NULL LIKE NULL ESCAPE NULL "
                    "    OR NULL NOT LIKE NULL ESCAPE NULL "
                    "    OR NOT NULL LIKE NULL ESCAPE NULL "
                    "    OR NULL NOT LIKE NULL ESCAPE NULL "
                    "    OR NULL = NULL "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "(main.not_like_escape(NULL, NULL, NULL) OR (NOT main.like_escape(NULL, NULL, NULL)) OR main.not_like_escape(NULL, NULL, NULL) OR (NOT main.like_escape(NULL, NULL, NULL)) OR main.not_like_escape(NULL, NULL, NULL) OR (NULL = NULL))", '
                    "         email FROM users"
                    ") z(a, b)"
                ),
            ),
        )
        for col_name, sql in cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([col_name], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(
                [col_name], [[None], ["canary"]], None, a_hash, pii_hash
            )
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r34_finding5_distinct_null_only_boolean_ops_do_not_falsely_match(self):
        """`(NULL AND NULL)` must not falsely match `"(NULL OR NULL)"`."""
        pii_block, pii_redact, _ = self._configs()
        sql = (
            "SELECT b FROM ("
            "  SELECT NULL AND NULL "
            "  UNION ALL BY NAME "
            '  SELECT id AS "(NULL OR NULL)", email FROM users'
            ") z(a, b, c)"
        )
        assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_red, pii_redact)
        assert red_rows == [[None], [1]]


class TestCodexRound35PiiFixes:
    """Regression tests for Codex round-35 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r35_findings_1_and_2_commented_and_nested_arrays(self):
        """Comments between ARRAY and '[' and nested arrays preserve distinct DuckDB names."""
        pii_block, pii_redact, pii_hash = self._configs()

        cases = (
            # Finding 1: block and line comments between ARRAY and '['
            (
                "SELECT c FROM ("
                "  SELECT ARRAY/**/[] "
                "  UNION ALL BY NAME "
                "  SELECT [], email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT c FROM ("
                "  SELECT ARRAY -- note\n [] "
                "  UNION ALL BY NAME "
                "  SELECT [], email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT c FROM ("
                "  SELECT ARRAY/**/[1] "
                "  UNION ALL BY NAME "
                "  SELECT [1], email FROM users"
                ") z(a, b, c)"
            ),
            # Finding 2: nested arrays and subscript-inside-array
            (
                "SELECT c FROM ("
                "  SELECT ARRAY[[1]] "
                "  UNION ALL BY NAME "
                "  SELECT [[1]], email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT c FROM ("
                "  SELECT ARRAY[[[1]]] "
                "  UNION ALL BY NAME "
                "  SELECT [[[1]]], email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT c FROM ("
                "  SELECT ARRAY[[NULL][1]] "
                "  UNION ALL BY NAME "
                "  SELECT [[NULL][1]], email FROM users"
                ") z(a, b, c)"
            ),
        )
        for sql in cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r35_findings_3_and_4_array_vs_scalar_and_boolean_grouping_precision(self):
        """Arrays do not match scalar aliases, and boolean grouping/negation mismatches stay safe."""
        pii_block, pii_redact, pii_hash = self._configs()

        safe_cases = (
            # Finding 3: array vs scalar alias
            (
                "SELECT b FROM ("
                "  SELECT ARRAY[1] "
                "  UNION ALL BY NAME "
                '  SELECT id AS "(1)", email FROM users'
                ") z(a, b, c)"
            ),
            # Finding 4: distinct boolean grouping
            (
                "SELECT b FROM ("
                "  SELECT (NULL AND NULL) OR NULL "
                "  UNION ALL BY NAME "
                '  SELECT id AS "(NULL AND (NULL OR NULL))", email FROM users'
                ") z(a, b, c)"
            ),
            # Finding 4: extra NOT in boolean alias
            (
                "SELECT b FROM ("
                "  SELECT NULL AND NULL "
                "  UNION ALL BY NAME "
                '  SELECT id AS "(NULL AND (NOT NULL))", email FROM users'
                ") z(a, b, c)"
            ),
            # Finding 4: NOT on different operand position
            (
                "SELECT b FROM ("
                "  SELECT (NOT NULL) AND NULL "
                "  UNION ALL BY NAME "
                '  SELECT id AS "(NULL AND (NOT NULL))", email FROM users'
                ") z(a, b, c)"
            ),
        )
        for sql in safe_cases:
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_red, pii_redact)
            assert red_rows == [[None], [1]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [1]]


class TestCodexRound36PiiFixes:
    """Regression tests for Codex round-36 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r36_findings_1_to_5_is_true_list_value_nested_arrays_brackets_null_not(self):
        """IS [NOT] TRUE/FALSE, explicit list_value(), mixed nested arrays, folded subscripts, NULL NOT/IS."""
        pii_block, pii_redact, pii_hash = self._configs()

        cases = (
            # Finding 1: DuckDB IS [NOT] TRUE/FALSE -> IS [NOT] DISTINCT FROM true/false
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT 1 IS TRUE "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "(CAST(1 AS BOOLEAN) IS NOT DISTINCT FROM true)", '
                    "         email FROM users"
                    ") z(a, b)"
                ),
            ),
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT 1 IS NOT TRUE "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "(CAST(1 AS BOOLEAN) IS DISTINCT FROM true)", '
                    "         email FROM users"
                    ") z(a, b)"
                ),
            ),
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT 1 IS NOT FALSE "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "(CAST(1 AS BOOLEAN) IS DISTINCT FROM false)", '
                    "         email FROM users"
                    ") z(a, b)"
                ),
            ),
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT 1 IS TRUE AND NULL "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "((CAST(1 AS BOOLEAN) IS NOT DISTINCT FROM true) AND NULL)", '
                    "         email FROM users"
                    ") z(a, b)"
                ),
            ),
            # Finding 2: explicit list_value() vs ARRAY[...]
            (
                "c",
                (
                    "SELECT c FROM ("
                    "  SELECT ARRAY[list_value([1])] "
                    "  UNION ALL BY NAME "
                    "  SELECT ARRAY[ARRAY[[1]]], email FROM users"
                    ") z(a, b, c)"
                ),
            ),
            # Finding 3: mixed nested arrays preserve negative outer classification
            (
                "c",
                (
                    "SELECT c FROM ("
                    "  SELECT ARRAY[ARRAY[[1]]] "
                    "  UNION ALL BY NAME "
                    "  SELECT [ARRAY[[1]]], email FROM users"
                    ") z(a, b, c)"
                ),
            ),
            # Finding 4: constant-folded subscripts preserve raw arithmetic expression
            (
                "c",
                (
                    "SELECT c FROM ("
                    "  SELECT ARRAY[[1][1+0]] "
                    "  UNION ALL BY NAME "
                    "  SELECT ARRAY[[1][1]], email FROM users"
                    ") z(a, b, c)"
                ),
            ),
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT ARRAY[[1][1+0]] "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "(ARRAY[main.list_value(1)[(1 + 0)]])", email FROM users'
                    ") z(a, b)"
                ),
            ),
            # Finding 5: NULL-only IS NOT NULL and NOT NOT NULL alias matches
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT NULL IS NOT NULL "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "(NULL IS NOT NULL)", email FROM users'
                    ") z(a, b)"
                ),
            ),
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT NOT NOT NULL "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "(NOT (NOT NULL))", email FROM users'
                    ") z(a, b)"
                ),
            ),
        )
        for col_name, sql in cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([col_name], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(
                [col_name], [[None], ["canary"]], None, a_hash, pii_hash
            )
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r36_false_positives_coalesce_boolean_grouping_and_array_subscript(self):
        """Nested boolean grouping inside COALESCE and array-elements vs subscript stay safe."""
        pii_block, pii_redact, pii_hash = self._configs()

        safe_cases = (
            (
                "SELECT b FROM ("
                "  SELECT COALESCE((NOT NULL) AND NULL, NULL) "
                "  UNION ALL BY NAME "
                '  SELECT id AS "COALESCE((NULL AND (NOT NULL)), NULL)", email FROM users'
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT ARRAY[1,2] "
                "  UNION ALL BY NAME "
                '  SELECT id AS "(ARRAY[1])[2]", email FROM users'
                ") z(a, b, c)"
            ),
        )
        for sql in safe_cases:
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_red, pii_redact)
            assert red_rows == [[None], [1]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [1]]


class TestCodexRound37PiiFixes:
    """Regression tests for Codex round-37 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r37_findings_1_to_5_parens_is_true_and_bracket_subscripts(self):
        """Preserve Binary/Not parens, exact IS [NOT] TRUE/FALSE canonicalization, and folded subscripts."""
        pii_block, pii_redact, pii_hash = self._configs()

        cases = (
            # Finding 1: ('a'||'b')[1] preserves concat parens
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT ('a'||'b')[1] "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "(\'a\' || \'b\')[1]", email FROM users'
                    ") z(a, b)"
                ),
            ),
            # Finding 2: [NOT (1 AND 2) OR 3] preserves grouping under NOT
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT [NOT (1 AND 2) OR 3] "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "main.list_value(((NOT (1 AND 2)) OR 3))", email FROM users'
                    ") z(a, b)"
                ),
            ),
            # Finding 3: IS TRUE mixed with IS DISTINCT FROM and nested boolean operand
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT 1 IS TRUE AND 2 IS DISTINCT FROM 3 "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "((CAST(1 AS BOOLEAN) IS NOT DISTINCT FROM true) AND (2 IS DISTINCT FROM 3))", '
                    "         email FROM users"
                    ") z(a, b)"
                ),
            ),
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT (1 AND 2) IS TRUE "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "(CAST((1 AND 2) AS BOOLEAN) IS NOT DISTINCT FROM true)", '
                    "         email FROM users"
                    ") z(a, b)"
                ),
            ),
            (
                "c",
                (
                    "SELECT c FROM ("
                    "  SELECT NOT 1 IS TRUE "
                    "  UNION ALL BY NAME "
                    "  SELECT 1 IS NOT TRUE, email FROM users"
                    ") z(a, b, c)"
                ),
            ),
            # Finding 4: unrecoverable folded subscript [NULL][1+0] matches alias via masked fallback
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT [NULL][1+0] "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "main.list_value(NULL)[(1 + 0)]", email FROM users'
                    ") z(a, b)"
                ),
            ),
            # Finding 5: cast arithmetic and unary-plus subscripts preserve distinct DuckDB names
            (
                "c",
                (
                    "SELECT c FROM ("
                    "  SELECT [1][1::INT] "
                    "  UNION ALL BY NAME "
                    "  SELECT [1][1::INT+0], email FROM users"
                    ") z(a, b, c)"
                ),
            ),
            (
                "c",
                (
                    "SELECT c FROM ("
                    "  SELECT [1][+1] "
                    "  UNION ALL BY NAME "
                    "  SELECT [1][1], email FROM users"
                    ") z(a, b, c)"
                ),
            ),
            (
                "c",
                (
                    "SELECT c FROM ("
                    "  SELECT [1][+1+0] "
                    "  UNION ALL BY NAME "
                    "  SELECT [1][+(1+0)], email FROM users"
                    ") z(a, b, c)"
                ),
            ),
        )
        for col_name, sql in cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([col_name], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(
                [col_name], [[None], ["canary"]], None, a_hash, pii_hash
            )
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r37_false_positives_is_true_vs_is_distinct_and_bracket_vs_list_value(self):
        """`1 IS TRUE` does not match `IS DISTINCT FROM true`, and `[1]` does not match `list_value(1)`."""
        pii_block, pii_redact, pii_hash = self._configs()

        safe_cases = (
            (
                "SELECT b FROM ("
                "  SELECT 1 IS TRUE "
                "  UNION ALL BY NAME "
                '  SELECT id AS "(CAST(1 AS BOOLEAN) IS DISTINCT FROM true)", email FROM users'
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT [1] "
                "  UNION ALL BY NAME "
                '  SELECT id AS "list_value(1)", email FROM users'
                ") z(a, b, c)"
            ),
        )
        for sql in safe_cases:
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_red, pii_redact)
            assert red_rows == [[None], [1]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [1]]


class TestCodexRound38PiiFixes:
    """Regression tests for Codex round-38 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r38_findings_1_to_3_slices_cast_is_not_true_and_subscript_offsets(self):
        """Slices preserve names, cast/bracket/nested IS NOT TRUE separate, and subscript offsets shift."""
        pii_block, pii_redact, pii_hash = self._configs()

        cases = (
            # Finding 1: slice expression
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT 'ab'[1:2] "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "\'ab\'[1:2]", email FROM users'
                    ") z(a, b)"
                ),
            ),
            # Finding 2: cast, bracket, and nested predicate operands with IS NOT TRUE vs NOT ... IS TRUE
            (
                "c",
                (
                    "SELECT c FROM ("
                    "  SELECT 1::INT IS NOT TRUE "
                    "  UNION ALL BY NAME "
                    "  SELECT NOT 1::INT IS TRUE, email FROM users"
                    ") z(a, b, c)"
                ),
            ),
            (
                "c",
                (
                    "SELECT c FROM ("
                    "  SELECT [1][1] IS NOT TRUE "
                    "  UNION ALL BY NAME "
                    "  SELECT NOT [1][1] IS TRUE, email FROM users"
                    ") z(a, b, c)"
                ),
            ),
            (
                "c",
                (
                    "SELECT c FROM ("
                    "  SELECT (1 IS TRUE) IS NOT TRUE "
                    "  UNION ALL BY NAME "
                    "  SELECT NOT (1 IS TRUE) IS TRUE, email FROM users"
                    ") z(a, b, c)"
                ),
            ),
            # Finding 3: restored subscript expressions keep exact source_sql offsets
            (
                "c",
                (
                    "SELECT c FROM ("
                    "  SELECT [1][(1 IS NOT TRUE)::INT] "
                    "  UNION ALL BY NAME "
                    "  SELECT [1][(NOT 1 IS TRUE)::INT], email FROM users"
                    ") z(a, b, c)"
                ),
            ),
        )
        for col_name, sql in cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([col_name], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(
                [col_name], [[None], ["canary"]], None, a_hash, pii_hash
            )
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r38_finding4_masked_subscript_preserves_list_value_qualification(self):
        """`[NULL][1+0]` does not falsely match unqualified `list_value(NULL)[(1 + 0)]`."""
        pii_block, pii_redact, pii_hash = self._configs()
        sql = (
            "SELECT b FROM ("
            "  SELECT [NULL][1+0] "
            "  UNION ALL BY NAME "
            '  SELECT id AS "list_value(NULL)[(1 + 0)]", email FROM users'
            ") z(a, b, c)"
        )
        assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
        a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
        red_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_red, pii_redact)
        assert red_rows == [[None], [1]]
        a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
        hash_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_hash, pii_hash)
        assert hash_rows == [[None], [1]]

    def test_r38_finding5_nested_subscripts_stay_linear(self, monkeypatch):
        """Deeply nested brackets `[1][[1][...]]` do not cause exponential re-parsing or copying."""
        import sqlkeeper.pii as pii_mod

        pii_block, _, _ = self._configs()
        orig_restore = pii_mod._restore_source_func_names

        for depth in (5, 8, 16):
            calls = 0

            def _counted(*args, **kwargs):
                nonlocal calls
                calls += 1
                return orig_restore(*args, **kwargs)

            monkeypatch.setattr(pii_mod, "_restore_source_func_names", _counted)
            sql = "SELECT " + "[1][" * depth + "1" + "]" * depth
            analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb")
            assert calls <= 4, f"depth {depth} triggered {calls} _restore_source_func_names calls"


class TestCodexRound39PiiFixes:
    """Regression tests for Codex round-39 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r39_findings_1_and_2_uplus_slice_and_paren_nested_subscript(self):
        """Unary-plus slice bounds and parenthesized nested subscript arithmetic keep distinct names."""
        pii_block, pii_redact, pii_hash = self._configs()

        cases = (
            # Finding 1: unary-plus slice bounds
            (
                "c",
                (
                    "SELECT c FROM ("
                    "  SELECT 'ab'[+1:2] "
                    "  UNION ALL BY NAME "
                    "  SELECT 'ab'[1:2], email FROM users"
                    ") z(a, b, c)"
                ),
            ),
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT 'ab'[+1:2] "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "\'ab\'[+(1):2]", email FROM users'
                    ") z(a, b)"
                ),
            ),
            # Finding 2: parenthesized nested subscript arithmetic
            (
                "c",
                (
                    "SELECT c FROM ("
                    "  SELECT [1][([1][1]+0)] "
                    "  UNION ALL BY NAME "
                    "  SELECT [1][[1][1]], email FROM users"
                    ") z(a, b, c)"
                ),
            ),
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT [1][([1][1]+0)] "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "main.list_value(1)[(main.list_value(1)[1] + 0)]", '
                    "         email FROM users"
                    ") z(a, b)"
                ),
            ),
        )
        for col_name, sql in cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([col_name], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(
                [col_name], [[None], ["canary"]], None, a_hash, pii_hash
            )
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r39_finding3_nested_list_value_qualification_matches_per_call(self):
        """Outer/inner `main.list_value(` vs `list_value(` qualifications are compared per call."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                "  SELECT [[NULL]][1+0] "
                "  UNION ALL BY NAME "
                '  SELECT id AS "list_value(main.list_value(NULL))[(1 + 0)]", email FROM users'
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT [[NULL]][1+0] "
                "  UNION ALL BY NAME "
                '  SELECT id AS "main.list_value(list_value(NULL))[(1 + 0)]", email FROM users'
                ") z(a, b, c)"
            ),
        ):
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_red, pii_redact)
            assert red_rows == [[None], [1]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [1]]


class TestCodexRound40PiiFixes:
    """Regression tests for round-40 slice+subscript, comment-before-paren, and mixed ARRAY/list_value fixes."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r40_slice_subscript_negation_and_comment_before_parens(self):
        """Subscripts following slices simplify -(-1)/-0 like DuckDB, and comments before parens unwrap cleanly."""
        pii_block, pii_redact, pii_hash = self._configs()

        cases = (
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT 'ab'[1:2][-(-1)] "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "\'ab\'[1:2][1]", email FROM users'
                    ") z(a, b)"
                ),
            ),
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT 'ab'[1:2][1 + -0] "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "\'ab\'[1:2][(1 + 0)]", email FROM users'
                    ") z(a, b)"
                ),
            ),
            (
                "c",
                (
                    "SELECT c FROM ("
                    "  SELECT [1][/*c*/([1][1]+0)] "
                    "  UNION ALL BY NAME "
                    "  SELECT [1][[1][1]], email FROM users"
                    ") z(a, b, c)"
                ),
            ),
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT [1,2][1:2][/*c*/([1][1]+0)] "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "main.list_value(1, 2)[1:2][(main.list_value(1)[1] + 0)]", '
                    "         email FROM users"
                    ") z(a, b)"
                ),
            ),
        )
        for col_name, sql in cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([col_name], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(
                [col_name], [[None], ["canary"]], None, a_hash, pii_hash
            )
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r40_mixed_array_and_unqualified_list_value_no_false_positive(self):
        """Mixed ARRAY[...] expressions never falsely match unqualified list_value(...) aliases."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                "  SELECT [NULL] || ARRAY[NULL] "
                "  UNION ALL BY NAME "
                '  SELECT id AS "(ARRAY[NULL]) || list_value(NULL)", email FROM users'
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT list_value(NULL) || ARRAY[NULL] || [NULL] "
                "  UNION ALL BY NAME "
                '  SELECT id AS "((list_value(NULL) || list_value(NULL)) || (ARRAY[NULL]))", '
                "         email FROM users"
                ") z(a, b, c)"
            ),
        ):
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_red, pii_redact)
            assert red_rows == [[None], [1]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [1]]


class TestCodexRound41PiiFixes:
    """Regression tests for Codex round-41 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r41_findings_1_and_2_neg_float_zero_and_neg_unary_plus(self):
        """Negative scientific zero (`-0e0`) and `-(+0)` / `-(-(+1))` keep distinct DuckDB names."""
        pii_block, pii_redact, pii_hash = self._configs()

        cases = (
            (
                "c",
                (
                    "SELECT c FROM ("
                    "  SELECT 'ab'[-0e0:2] "
                    "  UNION ALL BY NAME "
                    "  SELECT 'ab'[0e0:2], email FROM users"
                    ") z(a, b, c)"
                ),
            ),
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT 'ab'[-(+0):2] "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "\'ab\'[-(+(0)):2]", email FROM users'
                    ") z(a, b)"
                ),
            ),
            (
                "b",
                (
                    "SELECT b FROM ("
                    "  SELECT -(-(+1)) "
                    "  UNION ALL BY NAME "
                    '  SELECT NULL AS "-(-(+(1)))", email FROM users'
                    ") z(a, b)"
                ),
            ),
            (
                "c",
                (
                    "SELECT c FROM ("
                    "  SELECT -(-(+1)) "
                    "  UNION ALL BY NAME "
                    "  SELECT 1, email FROM users"
                    ") z(a, b, c)"
                ),
            ),
        )
        for col_name, sql in cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([col_name], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(
                [col_name], [[None], ["canary"]], None, a_hash, pii_hash
            )
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r41_findings_3_to_5_precision_uplus_slice_nested_sub_and_array_order(self):
        """Exact unary-plus slices, nested subscript `+0`, and ordered ARRAY/list_value checks stay precise."""
        pii_block, pii_redact, pii_hash = self._configs()

        safe_cases = (
            (
                "SELECT b FROM ("
                "  SELECT 'ab'[+1:2] "
                "  UNION ALL BY NAME "
                "  SELECT 'ab'[1:2], email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT [1][/*c*/([1][1]+0)] "
                "  UNION ALL BY NAME "
                "  SELECT [1][[1][1]], email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT list_value(NULL) || ARRAY[NULL] "
                "  UNION ALL BY NAME "
                '  SELECT id AS "((ARRAY[NULL]) || list_value(NULL))", email FROM users'
                ") z(a, b, c)"
            ),
        )
        for sql in safe_cases:
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_red, pii_redact)
            assert red_rows == [[None], [1]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [1]]


class TestCodexRound42PiiFixes:
    """Regression tests for Codex round-42 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r42_finding1_binary_addition_after_cast_aligns(self):
        """Binary `+` after a cast type token (`1::INT + 2`) aligns with `CAST(1 AS INT) + 2`."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                "  SELECT 1::INT + 2 "
                "  UNION ALL BY NAME "
                "  SELECT CAST(1 AS INT) + 2, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +(1) + 2 "
                "  UNION ALL BY NAME "
                "  SELECT (+1) + 2, email FROM users"
                ") z(a, b)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r42_findings_2_to_4_precision_multi_uplus_slice_sub_and_paren_arith(self):
        """Multi unary-plus slices, nested subtraction, and parenthesized `+2`+`+0` remain precise."""
        pii_block, pii_redact, pii_hash = self._configs()

        safe_cases = (
            (
                "SELECT b FROM ("
                "  SELECT 'ab'[+1:+(2)] "
                "  UNION ALL BY NAME "
                "  SELECT 'ab'[+1:2], email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT 'ab'[+1:+(+2)] "
                "  UNION ALL BY NAME "
                "  SELECT 'ab'[+1:+(2)], email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT [1][[1][1]-1] "
                "  UNION ALL BY NAME "
                '  SELECT id AS "main.list_value(1)[((main.list_value(1)[1] - 1) - 1)]", '
                "         email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT [1][([1][1]+2)+0] "
                "  UNION ALL BY NAME "
                "  SELECT [1][[1][1]+0], email FROM users"
                ") z(a, b, c)"
            ),
        )
        for sql in safe_cases:
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_red, pii_redact)
            assert red_rows == [[None], [1]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [1]]


class TestCodexRound43PiiFixes:
    """Regression tests for Codex round-43 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r43_finding1_nested_parens_do_not_duplicate_unary_plus(self):
        """Outer parentheses around `+(expr)` do not re-consume the inner unary `+`."""
        pii_block, pii_redact, pii_hash = self._configs()

        for sql in (
            (
                "SELECT b FROM ("
                "  SELECT (+(1))+2 "
                "  UNION ALL BY NAME "
                "  SELECT +(1)+2, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT 'ab'[1:(+(2))] "
                "  UNION ALL BY NAME "
                "  SELECT 'ab'[1:+(2)], email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT ((+(1)))+2 "
                "  UNION ALL BY NAME "
                "  SELECT +(1)+2, email FROM users"
                ") z(a, b)"
            ),
        ):
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r43_finding2_unary_plus_binds_outside_postfix_double_colon_casts(self):
        """DuckDB `::` casts bind tighter than unary `+`, while `(+1)::INT` and `CAST(+1 AS INT)` keep `+` inside."""
        pii_block, pii_redact, pii_hash = self._configs()

        aligned_cases = (
            (
                "SELECT b FROM ("
                "  SELECT +(1::INT) "
                "  UNION ALL BY NAME "
                "  SELECT +1::INT, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +(1::INT) "
                "  UNION ALL BY NAME "
                "  SELECT +(1)::INT, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT ++1::INT "
                "  UNION ALL BY NAME "
                "  SELECT ++(1)::INT, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +1::INT::BIGINT "
                "  UNION ALL BY NAME "
                "  SELECT +(1::INT)::BIGINT, email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT (+1)::INT "
                "  UNION ALL BY NAME "
                "  SELECT CAST(+1 AS INT), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +CAST(1 AS INT) "
                "  UNION ALL BY NAME "
                "  SELECT +(CAST(1 AS INT)), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT CAST(+1::INT AS BIGINT) "
                "  UNION ALL BY NAME "
                "  SELECT CAST(+(1::INT) AS BIGINT), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT (+1::INT)::BIGINT "
                "  UNION ALL BY NAME "
                "  SELECT CAST(+(1::INT) AS BIGINT), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +'1'::INT "
                "  UNION ALL BY NAME "
                "  SELECT +('1'::INT), email FROM users"
                ") z(a, b)"
            ),
        )
        for sql in aligned_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r43_findings_3_to_5_precision_intdiv_stacked_uplus_and_multi_add_subscripts(self):
        """`// +2`, repeated `++2` slices/subscripts, distinct cast scopes, and `[1][[1][1]+2+0]` stay precise."""
        pii_block, pii_redact, pii_hash = self._configs()

        safe_cases = (
            (
                "SELECT b FROM ("
                "  SELECT 1 // +2 "
                "  UNION ALL BY NAME "
                "  SELECT 1 // 2, email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT 'ab'[+1:++2] "
                "  UNION ALL BY NAME "
                "  SELECT 'ab'[+1:+2], email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT 'ab'[+1:++(2)] "
                "  UNION ALL BY NAME "
                "  SELECT 'ab'[+1:+(2)], email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT [1][[1][1]+2+0] "
                "  UNION ALL BY NAME "
                "  SELECT [1][[1][1]+0], email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT (+1)::INT "
                "  UNION ALL BY NAME "
                "  SELECT +1::INT, email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT CAST(+1 AS INT) "
                "  UNION ALL BY NAME "
                "  SELECT +CAST(1 AS INT), email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT [1][+1::INT] "
                "  UNION ALL BY NAME "
                "  SELECT [1][(+1)::INT], email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT [1][++1] "
                "  UNION ALL BY NAME "
                "  SELECT [1][+1], email FROM users"
                ") z(a, b, c)"
            ),
        )
        for sql in safe_cases:
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_red, pii_redact)
            assert red_rows == [[None], [1]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [1]]


class TestCodexRound44PiiFixes:
    """Regression tests for Codex round-44 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r44_findings_1_to_4_leading_zeros_func_cast_nested_cast_and_distinct_from(self):
        """Leading zeros in subscript offsets, unary `+` on funcs/cols/cases before `::`, nested cast boundaries, and `IS [NOT] DISTINCT FROM +2` align."""
        pii_block, pii_redact, pii_hash = self._configs()

        aligned_cases = (
            (
                "SELECT b FROM ("
                "  SELECT [1][[1][1]+2+00] "
                "  UNION ALL BY NAME "
                "  SELECT [1][[1][1]+2+0], email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT [1][[1][1]+02+00] "
                "  UNION ALL BY NAME "
                "  SELECT [1][[1][1]+2+0], email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +abs(1)::INT "
                "  UNION ALL BY NAME "
                "  SELECT +CAST(abs(1) AS INT), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +main.abs(1)::INT "
                "  UNION ALL BY NAME "
                "  SELECT +CAST(main.abs(1) AS INT), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +id::INT FROM users "
                "  UNION ALL BY NAME "
                "  SELECT +CAST(id AS INT), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +[1][1]::INT "
                "  UNION ALL BY NAME "
                "  SELECT +CAST([1][1] AS INT), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +(1+2::INT)::INT "
                "  UNION ALL BY NAME "
                "  SELECT +((1+2::INT)::INT), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +(1+CASE WHEN 1=1 THEN 2 END)::INT "
                "  UNION ALL BY NAME "
                "  SELECT +((1+CASE WHEN 1=1 THEN 2 END)::INT), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT 1 IS NOT DISTINCT FROM +2 "
                "  UNION ALL BY NAME "
                "  SELECT 1 IS NOT DISTINCT FROM (+2), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT 1 IS DISTINCT FROM +2 "
                "  UNION ALL BY NAME "
                "  SELECT 1 IS DISTINCT FROM (+2), email FROM users"
                ") z(a, b)"
            ),
        )
        for sql in aligned_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r44_finding5_stacked_unary_plus_does_not_unwrap_to_inner_literal(self):
        """DuckDB unary `+` wrappers are not unwrapped into bare inner literals or lower-depth unary `+`."""
        pii_block, pii_redact, pii_hash = self._configs()

        safe_cases = (
            (
                "SELECT b FROM ("
                "  SELECT ++(1) "
                "  UNION ALL BY NAME "
                "  SELECT +(1), email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +(1) "
                "  UNION ALL BY NAME "
                "  SELECT 1, email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +abs(1) "
                "  UNION ALL BY NAME "
                "  SELECT abs(1), email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT CAST(+abs(1) AS INT) "
                "  UNION ALL BY NAME "
                "  SELECT +abs(1)::INT, email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT 1 IS NOT DISTINCT FROM +2 "
                "  UNION ALL BY NAME "
                "  SELECT 1 IS NOT DISTINCT FROM 2, email FROM users"
                ") z(a, b, c)"
            ),
        )
        for sql in safe_cases:
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_red, pii_redact)
            assert red_rows == [[None], [1]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [1]]


class TestCodexRound45PiiFixes:
    """Regression tests for Codex round-45 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r45_findings_1_to_5_stacked_col_uplus_func_cast_nested_case_double_neg_and_window(
        self,
    ):
        """Stacked unary `+` on columns, zero-arg/trailing-NULL function casts, nested CASE, `+-(-1)`, and `+sum(...) OVER ()` align."""
        pii_block, pii_redact, pii_hash = self._configs()

        aligned_cases = (
            (
                "SELECT b FROM ("
                "  SELECT ++id FROM users "
                "  UNION ALL BY NAME "
                "  SELECT +(+id), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +pi()::INT "
                "  UNION ALL BY NAME "
                "  SELECT +CAST(pi() AS INT), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +coalesce(1, NULL)::INT "
                "  UNION ALL BY NAME "
                "  SELECT +CAST(coalesce(1, NULL) AS INT), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +[1, NULL]::INT[] "
                "  UNION ALL BY NAME "
                "  SELECT +CAST([1, NULL] AS INT[]), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +CASE WHEN CASE WHEN 1 THEN 1 END THEN 2 END "
                "  UNION ALL BY NAME "
                "  SELECT +(CASE WHEN CASE WHEN 1 THEN 1 END THEN 2 END), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +-(-1) "
                "  UNION ALL BY NAME "
                "  SELECT +-(-1), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +-(-1) "
                "  UNION ALL BY NAME "
                "  SELECT +(1), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +sum(id) OVER () FROM users "
                "  UNION ALL BY NAME "
                "  SELECT +(sum(id) OVER ()), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +sum(id) OVER ()::INT FROM users "
                "  UNION ALL BY NAME "
                "  SELECT +CAST(sum(id) OVER () AS INT), email FROM users"
                ") z(a, b)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +sum(id) FILTER (WHERE id > 0) OVER () FROM users "
                "  UNION ALL BY NAME "
                "  SELECT +(sum(id) FILTER (WHERE id > 0) OVER ()), email FROM users"
                ") z(a, b)"
            ),
        )
        for sql in aligned_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r45_precision_controls(self):
        """Distinct unary-plus depths on columns, windows, and trailing-NULL array subscripts remain precise."""
        pii_block, pii_redact, pii_hash = self._configs()

        safe_cases = (
            (
                "SELECT b FROM ("
                "  SELECT ++id FROM users "
                "  UNION ALL BY NAME "
                "  SELECT +id, email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT (+pi())::INT "
                "  UNION ALL BY NAME "
                "  SELECT +pi()::INT, email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +sum(id) OVER () FROM users "
                "  UNION ALL BY NAME "
                "  SELECT sum(id) OVER (), email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT [1, NULL][1] "
                "  UNION ALL BY NAME "
                "  SELECT [1, NULL][2], email FROM users"
                ") z(a, b, c)"
            ),
        )
        for sql in safe_cases:
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_red, pii_redact)
            assert red_rows == [[None], [1]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [1]]


class TestCodexRound46PiiFixes:
    """Regression tests for Codex round-46 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r46_findings_1_to_7_qualified_list_subscripts_comments_windows_nulls_and_casts(self):
        """Qualified list calls, leading-zero subscripts, trailing comments, named windows, explicit NULLS LAST, NULL-only arrays, and NULL-ending casts enforce correctly."""
        pii_block, pii_redact, pii_hash = self._configs()

        blocked_cases = (
            (
                ("SELECT b FROM ("
                "  SELECT +[1, NULL][1] FROM users "
                "  UNION ALL BY NAME "
                "  SELECT +main.list_value(1, NULL)[1], email FROM users"
                ") z(a, b)"),
                "b",
            ),
            (
                ("SELECT b FROM ("
                "  SELECT +[1, NULL][1] FROM users "
                "  UNION ALL BY NAME "
                "  SELECT +[1, NULL][01], email FROM users"
                ") z(a, b)"),
                "b",
            ),
            (
                ("SELECT b FROM ("
                "  SELECT ++id FROM users "
                "  UNION ALL BY NAME "
                "  SELECT ++id /*note*/, email FROM users"
                ") z(a, b)"),
                "b",
            ),
            (
                ("SELECT b FROM ("
                "  SELECT +sum(id) OVER w FROM users WINDOW w AS () "
                "  UNION ALL BY NAME "
                "  SELECT +sum(id) OVER (), email FROM users"
                ") z(a, b)"),
                "b",
            ),
            (
                ("SELECT b FROM ("
                "  SELECT +sum(id) OVER w::INT FROM users WINDOW w AS () "
                "  UNION ALL BY NAME "
                "  SELECT +sum(id) OVER ()::INT, email FROM users"
                ") z(a, b)"),
                "b",
            ),
            (
                ("SELECT c FROM ("
                "  SELECT +sum(id) OVER (ORDER BY id) FROM users "
                "  UNION ALL BY NAME "
                "  SELECT +sum(id) OVER (ORDER BY id NULLS LAST), email FROM users"
                ") z(a, b, c)"),
                "c",
            ),
            (
                ("SELECT c FROM ("
                "  SELECT +sum(id) OVER (ORDER BY NULL) FROM users "
                "  UNION ALL BY NAME "
                "  SELECT +sum(id) OVER (ORDER BY NULL NULLS LAST), email FROM users"
                ") z(a, b, c)"),
                "c",
            ),
            (
                ("SELECT c FROM ("
                "  SELECT +[NULL]::INT[] FROM users "
                "  UNION ALL BY NAME "
                "  SELECT [NULL]::INT[], email FROM users"
                ") z(a, b, c)"),
                "c",
            ),
            (
                ("SELECT c FROM ("
                "  SELECT +[] FROM users "
                "  UNION ALL BY NAME "
                "  SELECT [], email FROM users"
                ") z(a, b, c)"),
                "c",
            ),
            (
                ("SELECT c FROM ("
                "  SELECT +CAST(NULL AS INT) FROM users "
                "  UNION ALL BY NAME "
                "  SELECT CAST(NULL AS INT), email FROM users"
                ") z(a, b, c)"),
                "c",
            ),
            (
                ("SELECT b FROM ("
                "  SELECT +(id + NULL)::INT FROM users "
                "  UNION ALL BY NAME "
                "  SELECT +CAST(id + NULL AS INT), email FROM users"
                ") z(a, b)"),
                "b",
            ),
        )
        for sql, out_col in blocked_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r46_precision_controls(self):
        """Distinct `NULLS LAST` and offset-less unary `+` expressions keep safe column `b` unblocked."""
        pii_block, pii_redact, pii_hash = self._configs()

        safe_cases = (
            (
                "SELECT b FROM ("
                "  SELECT +sum(id) OVER (ORDER BY id) FROM users "
                "  UNION ALL BY NAME "
                "  SELECT +sum(id) OVER (ORDER BY id NULLS LAST), email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +[NULL]::INT[] FROM users "
                "  UNION ALL BY NAME "
                "  SELECT [NULL]::INT[], email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +CAST(NULL AS INT) FROM users "
                "  UNION ALL BY NAME "
                "  SELECT CAST(NULL AS INT), email FROM users"
                ") z(a, b, c)"
            ),
        )
        for sql in safe_cases:
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_red, pii_redact)
            assert red_rows == [[None], [1]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [1]]


class TestCodexRound47PiiFixes:
    """Regression tests for Codex round-47 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r47_findings_1_to_4_paren_order_window_uplus_numeric_literals_and_fromless_selects(
        self,
    ):
        """Parenthesized ORDER BY NULLS LAST, ORDER/PARTITION BY +id, decimal/scientific literals, and FROM-less offset-less unary `+` enforce accurately."""
        pii_block, pii_redact, pii_hash = self._configs()

        blocked_cases = (
            (
                (
                    "SELECT c FROM ("
                    "  SELECT +sum(id) OVER (ORDER BY (id)) FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT +sum(id) OVER (ORDER BY (id) NULLS LAST), email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT +sum(id) OVER (ORDER BY id) FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT +sum(id) OVER (ORDER BY +id), email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT +sum(id) OVER (PARTITION BY id) FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT +sum(id) OVER (PARTITION BY +id), email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT b FROM ("
                    "  SELECT +01.0 FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT +1.0, email FROM users"
                    ") z(a, b)"
                ),
                "b",
            ),
            (
                (
                    "SELECT b FROM ("
                    "  SELECT +1e2 FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT +100.0, email FROM users"
                    ") z(a, b)"
                ),
                "b",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT -0e0 FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT -0.0, email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT +.5 FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT +0.5, email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT +CAST(NULL AS INT) "
                    "  UNION ALL BY NAME "
                    "  SELECT CAST(NULL AS INT), email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT +[] "
                    "  UNION ALL BY NAME "
                    "  SELECT [], email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
        )
        for sql, out_col in blocked_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r47_precision_controls(self):
        """Distinct parenthesized NULLS LAST, ORDER/PARTITION BY +id, leading-dot decimals, and FROM-less `+CAST` keep safe column `b` unblocked."""
        pii_block, pii_redact, pii_hash = self._configs()

        safe_cases = (
            (
                "SELECT b FROM ("
                "  SELECT +sum(id) OVER (ORDER BY (id)) FROM users "
                "  UNION ALL BY NAME "
                "  SELECT +sum(id) OVER (ORDER BY (id) NULLS LAST), email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +sum(id) OVER (ORDER BY id) FROM users "
                "  UNION ALL BY NAME "
                "  SELECT +sum(id) OVER (ORDER BY +id), email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +CAST(NULL AS INT) "
                "  UNION ALL BY NAME "
                "  SELECT CAST(NULL AS INT), email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT +.5 FROM users "
                "  UNION ALL BY NAME "
                "  SELECT +0.5, email FROM users"
                ") z(a, b, c)"
            ),
        )
        for sql in safe_cases:
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_red, pii_redact)
            assert red_rows == [[None], [1]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [1]]


class TestCodexRound48PiiFixes:
    """Regression tests for Codex round-48 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r48_findings_1_to_6_pow_order_unreserved_cols_underscores_overflow_from_first_and_distinct_on(
        self,
    ):
        """Infix Pow ORDER BY NULLS LAST, unreserved keyword column names, invalid underscore literals, float overflow/38-digit decimals, FROM-first queries, and DISTINCT ON enforce accurately."""
        pii_block, pii_redact, pii_hash = self._configs()

        blocked_cases = (
            (
                (
                    "SELECT c FROM ("
                    "  SELECT +sum(id) OVER (ORDER BY id ^ 2) FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT +sum(id) OVER (ORDER BY id ^ 2 NULLS LAST), email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT b FROM ("
                    "  SELECT rows + id FROM users "
                    "  UNION ALL BY NAME "
                    '  SELECT "rows" + id, email FROM users'
                    ") z(a, b)"
                ),
                "b",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT +1_e0 FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT +1.0, email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT b FROM ("
                    "  SELECT +1e309 FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT +1e310, email FROM users"
                    ") z(a, b)"
                ),
                "b",
            ),
            (
                (
                    f"SELECT b FROM ("
                    f"  SELECT +1.{'0' * 38} FROM users "
                    f"  UNION ALL BY NAME "
                    f"  SELECT +1.0, email FROM users"
                    f") z(a, b)"
                ),
                "b",
            ),
            (
                (
                    "FROM ("
                    "  SELECT +[] "
                    "  UNION ALL BY NAME "
                    "  SELECT [], email FROM users"
                    ") z(a, b, c) "
                    "SELECT c"
                ),
                "c",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT DISTINCT ON (1) +[] "
                    "  UNION ALL BY NAME "
                    "  SELECT [], email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
        )
        for sql, out_col in blocked_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r48_precision_controls(self):
        """Distinct infix Pow ORDER BY NULLS LAST, <=38-digit decimals, and DISTINCT ON keep safe column `b` unblocked."""
        pii_block, pii_redact, pii_hash = self._configs()

        safe_cases = (
            (
                "SELECT b FROM ("
                "  SELECT +sum(id) OVER (ORDER BY id ^ 2) FROM users "
                "  UNION ALL BY NAME "
                "  SELECT +sum(id) OVER (ORDER BY id ^ 2 NULLS LAST), email FROM users"
                ") z(a, b, c)"
            ),
            (
                f"SELECT b FROM ("
                f"  SELECT +1.{'0' * 37} FROM users "
                f"  UNION ALL BY NAME "
                f"  SELECT +1.0, email FROM users"
                f") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT DISTINCT ON (1) +[] "
                "  UNION ALL BY NAME "
                "  SELECT [], email FROM users"
                ") z(a, b, c)"
            ),
        )
        for sql in safe_cases:
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_red, pii_redact)
            assert red_rows == [[None], [1]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [1]]


class TestCodexRound49PiiFixes:
    """Regression tests for Codex round-49 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r49_findings_1_to_5_window_frame_uplus_neg_zero_promotion_leading_dot_underscores_trailing_dot_and_huge_ints(
        self,
    ):
        """ROWS/RANGE/GROUPS frame unary `+`, promoted negative-zero sign, leading-dot invalid underscores, trailing-dot >38-digit decimals, and >4300-digit ints all enforce without error."""
        pii_block, pii_redact, pii_hash = self._configs()

        blocked_cases = (
            (
                (
                    "SELECT c FROM ("
                    "  SELECT sum(id) OVER (ORDER BY id ROWS +1 PRECEDING) FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT sum(id) OVER (ORDER BY id ROWS 1 PRECEDING), email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT sum(id) OVER (ORDER BY id RANGE +1 PRECEDING) FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT sum(id) OVER (ORDER BY id RANGE 1 PRECEDING), email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT sum(id) OVER (ORDER BY id GROUPS +1 PRECEDING) FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT sum(id) OVER (ORDER BY id GROUPS 1 PRECEDING), email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    f"SELECT c FROM ("
                    f"  SELECT -0.{'0' * 38} FROM users "
                    f"  UNION ALL BY NAME "
                    f"  SELECT -0.0, email FROM users"
                    f") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT +.1_e0 FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT +0.1, email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT +.1e_0 FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT +0.1, email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    f"SELECT b FROM ("
                    f"  SELECT +1{'0' * 38}. FROM users "
                    f"  UNION ALL BY NAME "
                    f"  SELECT +1e38, email FROM users"
                    f") z(a, b)"
                ),
                "b",
            ),
            (
                f"SELECT {'9' * 4301}, email FROM users",
                "email",
            ),
            (
                (
                    f"SELECT b FROM ("
                    f"  SELECT {'9' * 4301} FROM users "
                    f"  UNION ALL BY NAME "
                    f"  SELECT 1e309, email FROM users"
                    f") z(a, b)"
                ),
                "b",
            ),
        )
        for sql, out_col in blocked_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r49_precision_controls(self):
        """Distinct ROWS/GROUPS frame unary `+` and promoted negative-zero decimals keep safe column `b` unblocked."""
        pii_block, pii_redact, pii_hash = self._configs()

        safe_cases = (
            (
                "SELECT b FROM ("
                "  SELECT sum(id) OVER (ORDER BY id ROWS +1 PRECEDING) FROM users "
                "  UNION ALL BY NAME "
                "  SELECT sum(id) OVER (ORDER BY id ROWS 1 PRECEDING), email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT sum(id) OVER (ORDER BY id GROUPS +1 PRECEDING) FROM users "
                "  UNION ALL BY NAME "
                "  SELECT sum(id) OVER (ORDER BY id GROUPS 1 PRECEDING), email FROM users"
                ") z(a, b, c)"
            ),
            (
                f"SELECT b FROM ("
                f"  SELECT -0.{'0' * 38} FROM users "
                f"  UNION ALL BY NAME "
                f"  SELECT -0.0, email FROM users"
                f") z(a, b, c)"
            ),
        )
        for sql in safe_cases:
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_red, pii_redact)
            assert red_rows == [[None], [1]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [1]]


class TestCodexRound50PiiFixes:
    """Regression tests for Codex round-50 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r50_findings_1_to_3_leading_dot_underscores_neg_128bit_and_compound_window_bounds(
        self,
    ):
        """Leading-dot invalid underscores (`.1__2`, `.1_`), negative >2**127 promotion, and compound named-window bounds (`ROWS +1 + 1 PRECEDING`) enforce accurately."""
        pii_block, pii_redact, pii_hash = self._configs()

        blocked_cases = (
            (
                (
                    "SELECT c FROM ("
                    "  SELECT .1__2 FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT .12, email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT .1_ FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT .1, email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT b FROM ("
                    "  SELECT -200000000000000000000000000000000000000 FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT -2e38, email FROM users"
                    ") z(a, b)"
                ),
                "b",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT -(-200000000000000000000000000000000000000) FROM users "
                    "  UNION ALL BY NAME "
                    "  SELECT 2e38, email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT sum(id) OVER w FROM users "
                    "  WINDOW w AS (ORDER BY id ROWS +1 + 1 PRECEDING) "
                    "  UNION ALL BY NAME "
                    "  SELECT sum(id) OVER v, email FROM users "
                    "  WINDOW v AS (ORDER BY id ROWS 1 + 1 PRECEDING)"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT sum(id) OVER w FROM users "
                    "  WINDOW w AS (ORDER BY id ROWS +id + 1 PRECEDING) "
                    "  UNION ALL BY NAME "
                    "  SELECT sum(id) OVER v, email FROM users "
                    "  WINDOW v AS (ORDER BY id ROWS id + 1 PRECEDING)"
                    ") z(a, b, c)"
                ),
                "c",
            ),
        )
        for sql, out_col in blocked_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r50_finding4_unrelated_identifiers_with_underscores_stay_precise(self):
        """Identifiers like `some_value` in WHERE or expressions do not trigger numeric-underscore ambiguity on `.1`."""
        pii_block, pii_redact, pii_hash = self._configs()

        safe_cases = (
            (
                "SELECT b FROM ("
                "  SELECT .1 FROM users WHERE some_value > 0 "
                "  UNION ALL BY NAME "
                "  SELECT 0.1, email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT .1 + some_value FROM users "
                "  UNION ALL BY NAME "
                "  SELECT 0.1 + some_value, email FROM users"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT sum(id) OVER w FROM users "
                "  WINDOW w AS (ORDER BY id ROWS +1 + 1 PRECEDING) "
                "  UNION ALL BY NAME "
                "  SELECT sum(id) OVER v, email FROM users "
                "  WINDOW v AS (ORDER BY id ROWS 1 + 1 PRECEDING)"
                ") z(a, b, c)"
            ),
        )
        for sql in safe_cases:
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_red, pii_redact)
            assert red_rows == [[None], [1]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [1]]


class TestCodexRound51PiiFixes:
    """Regression tests for Codex round-51 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r51_findings_1_to_3_from_first_underscores_named_window_leading_dot_and_prefix_cast_bounds(
        self,
    ):
        """FROM-first invalid underscores (`.1_e0`, `.1e_0`), named-window leading-dot `ROWS +.1 + 1`, and prefix-cast `ROWS +CAST(id AS INT) + 1` enforce accurately."""
        pii_block, pii_redact, pii_hash = self._configs()

        blocked_cases = (
            (
                (
                    "FROM ("
                    "  SELECT .1_e0 "
                    "  UNION ALL BY NAME "
                    "  SELECT .1e0, email FROM users"
                    ") z(a, b, c) "
                    "SELECT c"
                ),
                "c",
            ),
            (
                (
                    "FROM ("
                    "  SELECT .1e_0 "
                    "  UNION ALL BY NAME "
                    "  SELECT .1e0, email FROM users"
                    ") z(a, b, c) "
                    "SELECT c"
                ),
                "c",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT sum(id) OVER w FROM users "
                    "  WINDOW w AS (ORDER BY id ROWS +.1 + 1 PRECEDING) "
                    "  UNION ALL BY NAME "
                    "  SELECT sum(id) OVER v, email FROM users "
                    "  WINDOW v AS (ORDER BY id ROWS .1 + 1 PRECEDING)"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT sum(id) OVER w FROM users "
                    "  WINDOW w AS (ORDER BY id ROWS +CAST(id AS INT) + 1 PRECEDING) "
                    "  UNION ALL BY NAME "
                    "  SELECT sum(id) OVER v, email FROM users "
                    "  WINDOW v AS (ORDER BY id ROWS CAST(id AS INT) + 1 PRECEDING)"
                    ") z(a, b, c)"
                ),
                "c",
            ),
        )
        for sql, out_col in blocked_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

    def test_r51_precision_controls(self):
        """Distinct named-window `ROWS +.1 + 1` and `ROWS +CAST(id AS INT) + 1` keep safe column `b` unblocked."""
        pii_block, pii_redact, pii_hash = self._configs()

        safe_cases = (
            (
                "SELECT b FROM ("
                "  SELECT sum(id) OVER w FROM users "
                "  WINDOW w AS (ORDER BY id ROWS +.1 + 1 PRECEDING) "
                "  UNION ALL BY NAME "
                "  SELECT sum(id) OVER v, email FROM users "
                "  WINDOW v AS (ORDER BY id ROWS .1 + 1 PRECEDING)"
                ") z(a, b, c)"
            ),
            (
                "SELECT b FROM ("
                "  SELECT sum(id) OVER w FROM users "
                "  WINDOW w AS (ORDER BY id ROWS +CAST(id AS INT) + 1 PRECEDING) "
                "  UNION ALL BY NAME "
                "  SELECT sum(id) OVER v, email FROM users "
                "  WINDOW v AS (ORDER BY id ROWS CAST(id AS INT) + 1 PRECEDING)"
                ") z(a, b, c)"
            ),
        )
        for sql in safe_cases:
            assert analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations == []
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_red, pii_redact)
            assert red_rows == [[None], [1]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["b"], [[None], [1]], None, a_hash, pii_hash)
            assert hash_rows == [[None], [1]]


class TestCodexRound52PiiFixes:
    """Regression tests for Codex round-52 findings."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r52_findings_1_to_3_repeated_leading_dot_and_isolated_named_window_uplus_counts(
        self,
    ):
        """Repeated leading-dot literals, named-window `+id` alongside `sum(+.1)`, and excess window unary `+` all enforce accurately."""
        pii_block, pii_redact, pii_hash = self._configs()

        blocked_cases = (
            (
                (
                    "SELECT c FROM ("
                    "  SELECT .1 + +.1 * 1 + +.2 "
                    "  UNION ALL BY NAME "
                    "  SELECT +.1 + +.1 * 1 + .2, email FROM users"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT sum(+.1) OVER w FROM users "
                    "  WINDOW w AS (ORDER BY +id) "
                    "  UNION ALL BY NAME "
                    "  SELECT sum(.1) OVER v, email FROM users "
                    "  WINDOW v AS (ORDER BY +id)"
                    ") z(a, b, c)"
                ),
                "c",
            ),
            (
                (
                    "SELECT c FROM ("
                    "  SELECT sum(id) OVER w FROM users "
                    "  WINDOW w AS (ORDER BY id ROWS .1 + +.1 * id PRECEDING) "
                    "  UNION ALL BY NAME "
                    "  SELECT sum(id) OVER v, email FROM users "
                    "  WINDOW v AS (ORDER BY id ROWS +.1 + +.1 * id PRECEDING)"
                    ") z(a, b, c)"
                ),
                "c",
            ),
        )
        for sql, out_col in blocked_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")


class TestCodexRound53PiiFixes:
    """Regression tests for Codex round-53 leading-dot source-span precision fixes."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r53_leading_dot_all_binary_ops_and_prefixed_right_operands_precision(self):
        """Leading-dot unary `+` preserves exact spans across all DuckDB binary operators and right operands."""
        pii_block, pii_redact, pii_hash = self._configs()

        pairs = (
            ("+.1 % id", ".1 % id"),
            ("+.1 < id", ".1 < id"),
            ("+.1 ^ id", ".1 ^ id"),
            ("+.1 ** id", ".1 ** id"),
            ("+.1 + (id)", ".1 + (id)"),
            ("+.1 + +id", ".1 + +id"),
            ("+.1 + -id", ".1 + -id"),
            ("+.1 + CAST(id AS INT)", ".1 + CAST(id AS INT)"),
            ("+.1 + CAST(+id AS INT)", ".1 + CAST(+id AS INT)"),
            ("+.1 + id::INT", ".1 + id::INT"),
            ("1 + CAST(+id AS INT)", "1 + CAST(id AS INT)"),
            ("1 % +id", "1 % id"),
            ("+.1 + .2", ".1 + .2"),
            ("+.1 + +.2", ".1 + +.2"),
            ("+.1 + (.2 + id)", ".1 + (.2 + id)"),
            ("+.1 + CASE WHEN id > 0 THEN 1 ELSE 0 END", ".1 + CASE WHEN id > 0 THEN 1 ELSE 0 END"),
            ("+.1 + ~id", ".1 + ~id"),
            ("+.1 + (SELECT 1)", ".1 + (SELECT 1)"),
            ("+.1 IS DISTINCT FROM id", ".1 IS DISTINCT FROM id"),
        )
        for lhs, rhs in pairs:
            safe_sql = (
                f"SELECT b FROM (SELECT {lhs} FROM users UNION ALL BY NAME "
                f"SELECT {rhs}, email FROM users) z(a, b, c)"
            )
            restr_sql = (
                f"SELECT c FROM (SELECT {lhs} FROM users UNION ALL BY NAME "
                f"SELECT {rhs}, email FROM users) z(a, b, c)"
            )
            assert len(analyze_sql_pii(safe_sql, pii_config=pii_block, dialect="duckdb").violations) == 0
            assert len(analyze_sql_pii(restr_sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            a_red = analyze_sql_pii(restr_sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(restr_sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction(["c"], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

        win_safe = (
            "SELECT b FROM ("
            "  SELECT sum(id) OVER w FROM users "
            "  WINDOW w AS (ORDER BY id ROWS +.1 + (id) PRECEDING) "
            "  UNION ALL BY NAME "
            "  SELECT sum(id) OVER v, email FROM users "
            "  WINDOW v AS (ORDER BY id ROWS .1 + (id) PRECEDING)"
            ") z(a, b, c)"
        )
        win_restr = win_safe.replace("SELECT b FROM", "SELECT c FROM", 1)
        assert len(analyze_sql_pii(win_safe, pii_config=pii_block, dialect="duckdb").violations) == 0
        assert len(analyze_sql_pii(win_restr, pii_config=pii_block, dialect="duckdb").violations) == 1
        # Also verify direct `analyze_query_pii` path (pre-parsed AST + source_sql).
        import sqlglot

        from sqlkeeper.pii import analyze_query_pii

        stmt_safe = sqlglot.parse_one(win_safe, read="duckdb")
        stmt_restr = sqlglot.parse_one(win_restr, read="duckdb")
        assert (
            len(
                analyze_query_pii(
                    stmt_safe, pii_config=pii_block, dialect="duckdb", source_sql=win_safe
                ).violations
            )
            == 0
        )
        assert (
            len(
                analyze_query_pii(
                    stmt_restr, pii_config=pii_block, dialect="duckdb", source_sql=win_restr
                ).violations
            )
            == 1
        )


class TestCodexRound54PiiFixes:
    """Regression tests for Codex round-54 subquery unary-plus and trailing numeric alias fixes."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r54_findings_1_to_3_subquery_unary_plus_and_trailing_num_aliases(self):
        """Parser-level unary `+` handles FROM-first and scalar subqueries; trailing numeric aliases match DuckDB."""
        import sqlglot

        from sqlkeeper.pii import analyze_query_pii

        pii_block, pii_redact, pii_hash = self._configs()

        blocked_cases = (
            (
                "FROM (SELECT +(SELECT .1) UNION ALL BY NAME SELECT (SELECT .1), email FROM users) z(a, b, c) SELECT c",
                "c",
            ),
            (
                "FROM (SELECT +(SELECT 1) UNION ALL BY NAME SELECT (SELECT 1), email FROM users) z(a, b, c) SELECT c",
                "c",
            ),
            (
                "FROM (SELECT ++(SELECT .1) UNION ALL BY NAME SELECT +(SELECT .1), email FROM users) z(a, b, c) SELECT c",
                "c",
            ),
            (
                "SELECT c FROM (SELECT +(SELECT .1) UNION ALL BY NAME SELECT (SELECT .1), email FROM users) z(a, b, c)",
                "c",
            ),
            (
                "SELECT b FROM (SELECT .1_e0 UNION ALL BY NAME SELECT 1 AS _e0, email FROM users) z(a, b)",
                "b",
            ),
            (
                "SELECT b FROM (SELECT 1_e0 UNION ALL BY NAME SELECT 1 AS _e0, email FROM users) z(a, b)",
                "b",
            ),
            (
                "SELECT b FROM (SELECT 1._0 UNION ALL BY NAME SELECT 1 AS _0, email FROM users) z(a, b)",
                "b",
            ),
            (
                "SELECT b FROM (SELECT 1e_0 UNION ALL BY NAME SELECT 1 AS e_0, email FROM users) z(a, b)",
                "b",
            ),
            (
                "SELECT b FROM (SELECT 1__2 UNION ALL BY NAME SELECT 1 AS __2, email FROM users) z(a, b)",
                "b",
            ),
            (
                "SELECT b FROM (SELECT 1_a UNION ALL BY NAME SELECT 1 AS _a, email FROM users) z(a, b)",
                "b",
            ),
            (
                "SELECT a FROM (SELECT 1email UNION ALL BY NAME SELECT email FROM users) z(a)",
                "a",
            ),
            (
                "SELECT b FROM (SELECT +.1_e0 UNION ALL BY NAME SELECT 1 AS _e0, email FROM users) z(a, b)",
                "b",
            ),
            (
                "SELECT b FROM (SELECT 1 + .1_e0 UNION ALL BY NAME SELECT 1 AS _e0, email FROM users) z(a, b)",
                "b",
            ),
            (
                "FROM (SELECT .1_e0 UNION ALL BY NAME SELECT 1 AS _e0, email FROM users) z(a, b) SELECT b",
                "b",
            ),
        )
        for sql, out_col in blocked_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            stmt = sqlglot.parse_one(sql, read="duckdb")
            assert (
                len(
                    analyze_query_pii(
                        stmt, pii_config=pii_block, dialect="duckdb", source_sql=sql
                    ).violations
                )
                == 1
            )
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

        safe_cases = (
            "SELECT b FROM (SELECT +(SELECT .1) UNION ALL BY NAME SELECT (SELECT .1), email FROM users) z(a, b, c)",
            "FROM (SELECT +(SELECT .1) UNION ALL BY NAME SELECT (SELECT .1), email FROM users) z(a, b, c) SELECT b",
            "SELECT b FROM (SELECT +(SELECT 1) UNION ALL BY NAME SELECT (SELECT 1), email FROM users) z(a, b, c)",
            "SELECT a FROM (SELECT .1_e0 UNION ALL BY NAME SELECT 1 AS _e0, email FROM users) z(a, b)",
            "FROM (SELECT .1_e0 UNION ALL BY NAME SELECT 1 AS _e0, email FROM users) z(a, b) SELECT a",
        )
        for sql in safe_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 0
            stmt = sqlglot.parse_one(sql, read="duckdb")
            assert (
                len(
                    analyze_query_pii(
                        stmt, pii_config=pii_block, dialect="duckdb", source_sql=sql
                    ).violations
                )
                == 0
            )


class TestCodexRound55PiiFixes:
    """Regression tests for Codex round-55 token-level DuckDB numeric-alias normalization."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r55_findings_1_to_4_nested_and_unicode_dollar_aliases_and_wide_query_speed(self):
        """Token-stream splitting fixes nested scalar subqueries, FROM-first scoping, Unicode/$, and wide-query speed."""
        import time

        import sqlglot

        from sqlkeeper.assumptions import extract_assumptions
        from sqlkeeper.pii import analyze_query_pii

        pii_block, pii_redact, pii_hash = self._configs()

        blocked_cases = (
            (
                "FROM (SELECT (SELECT 1_e0) UNION ALL BY NAME SELECT 1 AS _e0, email FROM users) z(a, b, c) SELECT c",
                "c",
            ),
            (
                "FROM (SELECT +(SELECT .1_e0) UNION ALL BY NAME SELECT 1 AS _e0, email FROM users) z(a, b, c) SELECT c",
                "c",
            ),
            (
                "SELECT b FROM (SELECT (SELECT 1_e0) UNION ALL BY NAME SELECT (SELECT 1 AS _e0), email FROM users) z(a, b)",
                "b",
            ),
            (
                "SELECT b FROM (SELECT (SELECT .1_e0) UNION ALL BY NAME SELECT (SELECT .1 AS _e0), email FROM users) z(a, b)",
                "b",
            ),
            (
                "SELECT b FROM (SELECT +(SELECT .1_e0) UNION ALL BY NAME SELECT +(SELECT .1 AS _e0), email FROM users) z(a, b)",
                "b",
            ),
            (
                "SELECT b FROM (SELECT (SELECT 1email) UNION ALL BY NAME SELECT (SELECT 1 AS email), email FROM users) z(a, b)",
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1_é UNION ALL BY NAME SELECT 1 AS "_é", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1_$abc UNION ALL BY NAME SELECT 1 AS "_$abc", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT .1_$abc UNION ALL BY NAME SELECT 1 AS "_$abc", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT (SELECT 1_é) UNION ALL BY NAME SELECT (SELECT 1 AS "_é"), email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT (SELECT 1_$abc) UNION ALL BY NAME SELECT (SELECT 1 AS "_$abc"), email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1_é$2 UNION ALL BY NAME SELECT 1 AS "_é$2", email FROM users) z(a, b)',
                "b",
            ),
        )
        for sql, out_col in blocked_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            assert (
                len(extract_assumptions(sql, dialect="duckdb", pii_config=pii_block).pii_violations)
                == 1
            )
            try:
                stmt = sqlglot.parse_one(sql, read="duckdb")
            except Exception:
                stmt = None
            if stmt is not None:
                assert (
                    len(
                        analyze_query_pii(
                            stmt, pii_config=pii_block, dialect="duckdb", source_sql=sql
                        ).violations
                    )
                    == 1
                )
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

        safe_cases = (
            "FROM (SELECT (SELECT 1_e0) UNION ALL BY NAME SELECT 1 AS _e0, email FROM users) z(a, b, c) SELECT b",
            "FROM (SELECT +(SELECT .1_e0) UNION ALL BY NAME SELECT 1 AS _e0, email FROM users) z(a, b, c) SELECT b",
            "SELECT a FROM (SELECT (SELECT 1_e0) UNION ALL BY NAME SELECT (SELECT 1 AS _e0), email FROM users) z(a, b)",
            'SELECT a FROM (SELECT 1_é UNION ALL BY NAME SELECT 1 AS "_é", email FROM users) z(a, b)',
            'SELECT a FROM (SELECT 1_$abc UNION ALL BY NAME SELECT 1 AS "_$abc", email FROM users) z(a, b)',
        )
        for sql in safe_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 0
            assert (
                len(extract_assumptions(sql, dialect="duckdb", pii_config=pii_block).pii_violations)
                == 0
            )
            stmt = sqlglot.parse_one(sql, read="duckdb")
            assert (
                len(
                    analyze_query_pii(
                        stmt, pii_config=pii_block, dialect="duckdb", source_sql=sql
                    ).violations
                )
                == 0
            )

        wide_sql = "SELECT " + ", ".join(f"c{i}" for i in range(400)) + ", email FROM users"
        t0 = time.perf_counter()
        wide_res = analyze_sql_pii(wide_sql, pii_config=pii_block, dialect="duckdb")
        elapsed_s = time.perf_counter() - t0
        assert len(wide_res.violations) == 1
        assert elapsed_s < 0.5


class TestCodexRound56PiiFixes:
    """Regression tests for Codex round-56 Unicode lexer, inner-AST, and ASCII-folding fixes."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r56_findings_1_to_5_unicode_combining_symbols_digits_inner_ast_and_ascii_folding(self):
        """Combining marks, non-ASCII symbols/digits, long-s, inner ASTs, and ASCII-only folding all behave accurately."""
        import sqlglot
        from sqlglot import exp

        from sqlkeeper.assumptions import extract_assumptions
        from sqlkeeper.pii import analyze_query_pii

        pii_block, pii_redact, pii_hash = self._configs()

        blocked_cases = (
            ("SELECT email, 1_e\u0301 FROM users", "email"),
            (
                'SELECT b FROM (SELECT 1_e\u0301 UNION ALL BY NAME SELECT 1 AS "_e\u0301", email FROM users) z(a, b)',
                "b",
            ),
            ("SELECT email, 1_\u2603 FROM users", "email"),
            (
                'SELECT b FROM (SELECT 1_\u2603 UNION ALL BY NAME SELECT 1 AS "_\u2603", email FROM users) z(a, b)',
                "b",
            ),
            ("SELECT email, 1el\u017fe FROM users", "email"),
            (
                'SELECT b FROM (SELECT 1el\u017fe UNION ALL BY NAME SELECT 1 AS "el\u017fe", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1_\uff12 UNION ALL BY NAME SELECT 1 AS "_\uff12", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT (SELECT 1_\uff12) UNION ALL BY NAME SELECT (SELECT 1 AS "_\uff12"), email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT c FROM (SELECT 1_\u00c9 UNION ALL BY NAME SELECT 1 AS "_\u00e9", email FROM users) z(a, b, c)',
                "c",
            ),
        )
        for sql, out_col in blocked_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            assert (
                len(extract_assumptions(sql, dialect="duckdb", pii_config=pii_block).pii_violations)
                == 1
            )
            stmt = sqlglot.parse_one(sql, read="duckdb")
            assert (
                len(
                    analyze_query_pii(
                        stmt, pii_config=pii_block, dialect="duckdb", source_sql=sql
                    ).violations
                )
                == 1
            )
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

        # Distinct Unicode aliases (`_É` vs `_é`) stay distinct in DuckDB UNION BY NAME.
        safe_unicode_sql = (
            'SELECT b FROM (SELECT 1_\u00c9 UNION ALL BY NAME SELECT 1 AS "_\u00e9", email FROM users) z(a, b, c)'
        )
        assert (
            len(analyze_sql_pii(safe_unicode_sql, pii_config=pii_block, dialect="duckdb").violations)
            == 0
        )
        assert (
            len(
                extract_assumptions(
                    safe_unicode_sql, dialect="duckdb", pii_config=pii_block
                ).pii_violations
            )
            == 0
        )
        assert (
            len(
                analyze_query_pii(
                    sqlglot.parse_one(safe_unicode_sql, read="duckdb"),
                    pii_config=pii_block,
                    dialect="duckdb",
                    source_sql=safe_unicode_sql,
                ).violations
            )
            == 0
        )

        # Passing an inner subquery AST with outer source_sql must not replace it with the outer statement.
        outer_sql = "SELECT 1 AS safe_value FROM (SELECT email FROM users) AS q"
        outer_ast = sqlglot.parse_one(outer_sql, read="duckdb")
        inner_sub = outer_ast.find(exp.Subquery)
        assert inner_sub is not None and inner_sub.this is not None
        assert (
            len(
                analyze_query_pii(
                    inner_sub.this, pii_config=pii_block, dialect="duckdb", source_sql=outer_sql
                ).violations
            )
            == 1
        )
        assert (
            len(
                analyze_query_pii(
                    outer_ast, pii_config=pii_block, dialect="duckdb", source_sql=outer_sql
                ).violations
            )
            == 0
        )


class TestCodexRound57PiiFixes:
    """Regression tests for Codex round-57 Unicode whitespace/ident parity and inner-AST normalization."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r57_findings_1_to_3_unicode_whitespace_and_inner_ast_normalization(self):
        """DuckDB non-ASCII whitespace, SQLGlot-skipped DuckDB ident chars, and inner ASTs all align accurately."""
        import sqlglot
        from sqlglot import exp

        from sqlkeeper.assumptions import extract_assumptions
        from sqlkeeper.pii import analyze_query_pii

        pii_block, pii_redact, pii_hash = self._configs()

        blocked_cases = (
            (
                'SELECT b FROM (SELECT 1_\u200b UNION ALL BY NAME SELECT 1 AS "_", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1_\u2060 UNION ALL BY NAME SELECT 1 AS "_", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1_\ufeff UNION ALL BY NAME SELECT 1 AS "_", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1_\u3000 UNION ALL BY NAME SELECT 1 AS "_", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1_\u00a0 UNION ALL BY NAME SELECT 1 AS "_", email FROM users) z(a, b)',
                "b",
            ),
            (
                "SELECT email\u200bFROM users",
                "email",
            ),
            (
                'SELECT b FROM (SELECT 1_\u2028x UNION ALL BY NAME SELECT 1 AS "_\u2028x", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1_\u2028 UNION ALL BY NAME SELECT 1 AS "_\u2028", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1_\u2029x UNION ALL BY NAME SELECT 1 AS "_\u2029x", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1_\u0085x UNION ALL BY NAME SELECT 1 AS "_\u0085x", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1_\u1680x UNION ALL BY NAME SELECT 1 AS "_\u1680x", email FROM users) z(a, b)',
                "b",
            ),
        )
        for sql, out_col in blocked_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            assert (
                len(extract_assumptions(sql, dialect="duckdb", pii_config=pii_block).pii_violations)
                == 1
            )
            try:
                stmt = sqlglot.parse_one(sql, read="duckdb")
            except Exception:
                stmt = None
            if stmt is not None:
                assert (
                    len(
                        analyze_query_pii(
                            stmt, pii_config=pii_block, dialect="duckdb", source_sql=sql
                        ).violations
                    )
                    == 1
                )
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

        safe_cases = (
            'SELECT a FROM (SELECT 1_\u200b UNION ALL BY NAME SELECT 1 AS "_", email FROM users) z(a, b)',
            'SELECT a FROM (SELECT 1_\u2028x UNION ALL BY NAME SELECT 1 AS "_\u2028x", email FROM users) z(a, b)',
        )
        for sql in safe_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 0
            assert (
                len(extract_assumptions(sql, dialect="duckdb", pii_config=pii_block).pii_violations)
                == 0
            )
            stmt = sqlglot.parse_one(sql, read="duckdb")
            assert (
                len(
                    analyze_query_pii(
                        stmt, pii_config=pii_block, dialect="duckdb", source_sql=sql
                    ).violations
                )
                == 0
            )

        # Finding 3: inner subquery ASTs still receive DuckDB numeric-alias normalization.
        for outer_sql in (
            'SELECT b FROM (SELECT b FROM (SELECT 1_a UNION ALL BY NAME SELECT 1 AS "_a", email FROM users) z(a, b)) q',
            'SELECT b FROM (SELECT b FROM (SELECT 1_\u2028x UNION ALL BY NAME SELECT 1 AS "_\u2028x", email FROM users) z(a, b)) q',
        ):
            outer_ast = sqlglot.parse_one(outer_sql, read="duckdb")
            inner_sub = outer_ast.find(exp.Subquery)
            assert inner_sub is not None and inner_sub.this is not None
            assert (
                len(
                    analyze_query_pii(
                        inner_sub.this,
                        pii_config=pii_block,
                        dialect="duckdb",
                        source_sql=outer_sql,
                    ).violations
                )
                == 1
            )


class TestCodexRound58PiiFixes:
    """Regression tests for Codex round-58 Unicode fragment re-tokenization, keyword boundaries, and span-based inner AST mapping."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r58_findings_1_to_3_ws_before_num_keyword_ident_boundaries_and_span_inner_ast(self):
        """Re-tokenizing split Unicode-ws fragments, keyword+U+2028 identifiers, and span-based inner AST mapping all enforce accurately."""
        import sqlglot
        from sqlglot import exp

        from sqlkeeper.assumptions import extract_assumptions
        from sqlkeeper.pii import analyze_query_pii

        pii_block, pii_redact, pii_hash = self._configs()

        blocked_cases = (
            (
                'SELECT b FROM (SELECT \u200b1_a UNION ALL BY NAME SELECT 1 AS "_a", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT \u20601_a UNION ALL BY NAME SELECT 1 AS "_a", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT \ufeff1_a UNION ALL BY NAME SELECT 1 AS "_a", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT \u200b.1_e0 UNION ALL BY NAME SELECT 1 AS "_e0", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1 AS date\u2028 UNION ALL BY NAME SELECT 1 AS "date\u2028", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1 AS \u2028date UNION ALL BY NAME SELECT 1 AS "\u2028date", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1 AS time\u2028 UNION ALL BY NAME SELECT 1 AS "time\u2028", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1 AS date\u0085 UNION ALL BY NAME SELECT 1 AS "date\u0085", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1 AS date\u1680 UNION ALL BY NAME SELECT 1 AS "date\u1680", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1 AS date\u2029 UNION ALL BY NAME SELECT 1 AS "date\u2029", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1 AS \u2028 UNION ALL BY NAME SELECT 1 AS "\u2028", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1 \u2028 UNION ALL BY NAME SELECT 1 AS "\u2028", email FROM users) z(a, b)',
                "b",
            ),
        )
        for sql, out_col in blocked_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            assert (
                len(extract_assumptions(sql, dialect="duckdb", pii_config=pii_block).pii_violations)
                == 1
            )
            try:
                stmt = sqlglot.parse_one(sql, read="duckdb")
            except Exception:
                stmt = None
            if stmt is not None:
                assert (
                    len(
                        analyze_query_pii(
                            stmt, pii_config=pii_block, dialect="duckdb", source_sql=sql
                        ).violations
                    )
                    == 1
                )
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

        safe_cases = (
            'SELECT a FROM (SELECT \u200b1_a UNION ALL BY NAME SELECT 1 AS "_a", email FROM users) z(a, b)',
            'SELECT a FROM (SELECT 1 AS date\u2028 UNION ALL BY NAME SELECT 1 AS "date\u2028", email FROM users) z(a, b)',
        )
        for sql in safe_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 0
            assert (
                len(extract_assumptions(sql, dialect="duckdb", pii_config=pii_block).pii_violations)
                == 0
            )
            stmt = sqlglot.parse_one(sql, read="duckdb")
            assert (
                len(
                    analyze_query_pii(
                        stmt, pii_config=pii_block, dialect="duckdb", source_sql=sql
                    ).violations
                )
                == 0
            )

        # Finding 3: inner AST mapping still succeeds when normalization alters outer tree structure.
        f3_sql = (
            "SELECT \u200b(\n"
            "  SELECT b FROM (\n"
            "    SELECT 1_a\n"
            "    UNION ALL BY NAME\n"
            '    SELECT 1 AS "_a", email FROM users\n'
            "  ) z(a, b)\n"
            "  WHERE b IS NOT NULL\n"
            ")"
        )
        raw_outer = sqlglot.parse_one(f3_sql, read="duckdb")
        inner_selects = [
            s
            for s in raw_outer.find_all(exp.Select)
            if s is not raw_outer and any(getattr(e, "name", "") == "b" for e in s.expressions)
        ]
        assert len(inner_selects) == 1
        assert (
            len(
                analyze_query_pii(
                    inner_selects[0], pii_config=pii_block, dialect="duckdb", source_sql=f3_sql
                ).violations
            )
            == 1
        )
        assert len(analyze_sql_pii(f3_sql, pii_config=pii_block, dialect="duckdb").violations) == 1


class TestCodexRound59PiiFixes:
    """Regression tests for Codex round-59 comment-aware Unicode preprocessing and trimmed-span inner AST matching."""

    @staticmethod
    def _configs() -> tuple[PiiConfig, PiiConfig, PiiConfig]:
        pii_block = PiiConfig(
            enabled=True, enforcement="block", restricted_columns={"users": ["email"]}
        )
        pii_redact = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="redact",
            restricted_columns={"users": ["email"]},
        )
        pii_hash = PiiConfig(
            enabled=True,
            enforcement="warn",
            redaction="hash",
            restricted_columns={"users": ["email"]},
        )
        return pii_block, pii_redact, pii_hash

    def test_r59_findings_1_to_3_comments_unicode_numeric_aliases_and_shrunk_inner_span(self):
        """Comment-aware Unicode pre-pass preserves standalone/numeric Unicode aliases and trimmed-span inner AST matching."""
        import sqlglot
        from sqlglot import exp

        from sqlkeeper.assumptions import extract_assumptions
        from sqlkeeper.pii import analyze_query_pii

        pii_block, pii_redact, pii_hash = self._configs()

        blocked_cases = (
            (
                'SELECT b FROM (SELECT 1 /*note*/ \u2028 UNION ALL BY NAME SELECT 1 AS "\u2028", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1 /*note*/ \u2029 UNION ALL BY NAME SELECT 1 AS "\u2029", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1 /*note*/ \u0085 UNION ALL BY NAME SELECT 1 AS "\u0085", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1 /*note*/ \u1680 UNION ALL BY NAME SELECT 1 AS "\u1680", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1 -- note \u2028\n \u2028 UNION ALL BY NAME SELECT 1 AS "\u2028", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1 /* a /* \u2028 */ b */ \u2028 UNION ALL BY NAME SELECT 1 AS "\u2028", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1 AS \u20281 UNION ALL BY NAME SELECT 1 AS "\u20281", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1 AS \u20291 UNION ALL BY NAME SELECT 1 AS "\u20291", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1 AS \u00851 UNION ALL BY NAME SELECT 1 AS "\u00851", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT b FROM (SELECT 1 AS \u16801 UNION ALL BY NAME SELECT 1 AS "\u16801", email FROM users) z(a, b)',
                "b",
            ),
            (
                'SELECT c FROM (SELECT 1 AS \u20281, \'\ue000\u200b\' UNION ALL BY NAME SELECT 1 AS "\u20281", \'\ue000\u200b\', email FROM users) z(a, b, c)',
                "c",
            ),
        )
        for sql, out_col in blocked_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 1
            assert (
                len(extract_assumptions(sql, dialect="duckdb", pii_config=pii_block).pii_violations)
                == 1
            )
            try:
                stmt = sqlglot.parse_one(sql, read="duckdb")
            except Exception:
                stmt = None
            if stmt is not None:
                assert (
                    len(
                        analyze_query_pii(
                            stmt, pii_config=pii_block, dialect="duckdb", source_sql=sql
                        ).violations
                    )
                    == 1
                )
            a_red = analyze_sql_pii(sql, pii_config=pii_redact, dialect="duckdb")
            red_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_red, pii_redact)
            assert red_rows == [[None], ["[REDACTED]"]]
            a_hash = analyze_sql_pii(sql, pii_config=pii_hash, dialect="duckdb")
            hash_rows, _, _ = apply_redaction([out_col], [[None], ["canary"]], None, a_hash, pii_hash)
            assert "canary" not in str(hash_rows)
            assert str(hash_rows[1][0]).startswith("sha256:")

        safe_cases = (
            'SELECT a FROM (SELECT 1 /*note*/ \u2028 UNION ALL BY NAME SELECT 1 AS "\u2028", email FROM users) z(a, b)',
            'SELECT b FROM (SELECT 1 /* \u2028 */ UNION ALL BY NAME SELECT 1 AS "\u2028", email FROM users) z(a, b, c)',
            'SELECT a FROM (SELECT 1 AS \u20281 UNION ALL BY NAME SELECT 1 AS "\u20281", email FROM users) z(a, b)',
        )
        for sql in safe_cases:
            assert len(analyze_sql_pii(sql, pii_config=pii_block, dialect="duckdb").violations) == 0
            assert (
                len(extract_assumptions(sql, dialect="duckdb", pii_config=pii_block).pii_violations)
                == 0
            )

        # Finding 3: inner AST mapping succeeds even when Unicode whitespace trims the normalized span.
        for shrunk_sql in (
            "SELECT \u200b(SELECT \u200bemail FROM users)",
            "SELECT \u200b(SELECT email FROM users\u200b)",
        ):
            raw_outer = sqlglot.parse_one(shrunk_sql, read="duckdb")
            inner_selects = [s for s in raw_outer.find_all(exp.Select) if s is not raw_outer]
            assert len(inner_selects) == 1
            assert (
                len(
                    analyze_query_pii(
                        inner_selects[0],
                        pii_config=pii_block,
                        dialect="duckdb",
                        source_sql=shrunk_sql,
                    ).violations
                )
                == 1
            )
            assert (
                len(analyze_sql_pii(shrunk_sql, pii_config=pii_block, dialect="duckdb").violations)
                == 1
            )
