"""Comprehensive tests for Issue #17: opt-in PII / restricted-column guardrails and redaction."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from pathlib import Path
from unittest.mock import AsyncMock

import pytest
import yaml
from click.testing import CliRunner

from sqlkeeper.assumptions import TableRule, extract_assumptions
from sqlkeeper.backends.base import BackendExecutionResult, ExecutionBackend
from sqlkeeper.backends.direct import DirectBackend
from sqlkeeper.cli import cli
from sqlkeeper.config import Config, PiiConfig, load_config
from sqlkeeper.executor import check_query, execute_query
from sqlkeeper.knowledge.store import KnowledgeStore
from sqlkeeper.knowledge.validator import validate_all_async
from sqlkeeper.mcp_server import create_server
from sqlkeeper.pii import analyze_sql_pii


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
