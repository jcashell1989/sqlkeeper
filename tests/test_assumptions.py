"""Tests for assumption extraction and knowledge-driven table guardrails."""

from __future__ import annotations

from sqlkeeper.assumptions import (
    TableRule,
    extract_assumptions,
    format_assumptions_block,
)


class TestExtractAssumptions:
    def test_extracts_tables_unified_across_parts(self):
        sql = "SELECT * FROM iceberg.sales.orders WHERE order_date = '2026-03-10'"
        result = extract_assumptions(sql, dialect="trino")
        assert result.tables_used == ["iceberg.sales.orders"]

    def test_excludes_cte_aliases_from_tables_and_unknowns(self):
        sql = """
        WITH active_customers AS (
            SELECT customer_id FROM sales.customers WHERE active = true
        )
        SELECT c.customer_id, o.total
        FROM active_customers c
        JOIN sales.orders o ON c.customer_id = o.customer_id
        """
        result = extract_assumptions(
            sql,
            knowledge_tables=["sales.customers", "sales.orders"],
            dialect="postgres",
        )
        assert set(result.tables_used) == {"sales.customers", "sales.orders"}
        assert "active_customers" not in result.tables_used
        assert result.unknowns == []

    def test_extracts_full_compound_join_on_and_using(self):
        sql = """
        SELECT o.id, r.name, c.email
        FROM sales.orders o
        JOIN sales.regions r
          ON o.region_id = r.region_id AND o.country_code = r.country_code
        JOIN sales.customers c USING (customer_id)
        """
        result = extract_assumptions(sql, dialect="postgres")
        assert len(result.join_logic) == 2
        assert "o.region_id = r.region_id" in result.join_logic[0]
        assert "o.country_code = r.country_code" in result.join_logic[0]
        assert "USING (customer_id)" in result.join_logic[1]

    def test_extracts_filters(self):
        sql = "SELECT * FROM sales.orders WHERE order_date = '2026-03-10' AND status = 'paid'"
        result = extract_assumptions(sql, dialect="postgres")
        assert len(result.filters_applied) == 1
        assert "status = 'paid'" in result.filters_applied[0]

    def test_detects_date_filter(self):
        sql = "SELECT * FROM sales.orders WHERE order_date BETWEEN '2026-03-01' AND '2026-03-10'"
        result = extract_assumptions(sql, dialect="postgres")
        assert result.date_interpretation is not None
        assert "order_date" in result.date_interpretation

    def test_no_hardcoded_fact_dt_warning_without_rules(self):
        """Hardcoded fact_/dt heuristics are removed; rules come from knowledge metadata."""
        sql = "SELECT count(*) FROM sales.fact_orders"
        result = extract_assumptions(sql)
        assert result.warnings == []

    def test_knowledge_driven_partition_rule_warns_when_unfiltered(self):
        rules = [
            TableRule(table="sales.events", partition_by=["event_date"]),
        ]
        result = extract_assumptions(
            "SELECT count(*) FROM analytics.sales.events",
            knowledge_tables=["sales.events"],
            table_rules=rules,
            dialect="snowflake",
        )
        assert len(result.warnings) == 1
        assert "event_date" in result.warnings[0]
        assert "partitioned by" in result.warnings[0].lower()

    def test_knowledge_driven_partition_rule_passes_when_filtered(self):
        rules = [
            TableRule(table="sales.events", partition_by=["event_date"]),
        ]
        result = extract_assumptions(
            "SELECT count(*) FROM analytics.sales.events WHERE event_date >= '2026-01-01'",
            knowledge_tables=["sales.events"],
            table_rules=rules,
            dialect="snowflake",
        )
        assert result.warnings == []

    def test_knowledge_driven_required_filters_rule(self):
        rules = [
            TableRule(
                table="billing.invoices",
                partition_by=["invoice_month"],
                required_filters=["tenant_id"],
            ),
        ]
        result = extract_assumptions(
            "SELECT * FROM billing.invoices WHERE invoice_month = '2026-03'",
            knowledge_tables=["billing.invoices"],
            table_rules=rules,
            dialect="postgres",
        )
        assert len(result.warnings) == 1
        assert "tenant_id" in result.warnings[0]

    def test_unknown_tables_no_raw_substring_match(self):
        """'ord' in knowledge_tables must NOT satisfy 'sales.orders', nor 'finance.orders'."""
        result = extract_assumptions(
            "SELECT * FROM sales.orders",
            knowledge_tables=["sales.ord", "finance.orders"],
        )
        assert len(result.unknowns) == 1
        assert "sales.orders" in result.unknowns[0]

    def test_known_tables_match_across_1_2_3_parts(self):
        result = extract_assumptions(
            "SELECT * FROM iceberg.sales.orders",
            knowledge_tables=["sales.orders"],
            dialect="trino",
        )
        assert result.unknowns == []

    def test_bigquery_and_tsql_dialects(self):
        bq = extract_assumptions(
            "SELECT * FROM `proj.sales.events` WHERE event_date = '2026-03-01'",
            knowledge_tables=["sales.events"],
            dialect="bigquery",
        )
        assert bq.tables_used == ["proj.sales.events"]
        assert bq.unknowns == []

        tsql = extract_assumptions(
            "SELECT TOP 10 * FROM dbo.orders WHERE created_at >= '2026-01-01'",
            knowledge_tables=["dbo.orders"],
            dialect="tsql",
        )
        assert tsql.tables_used == ["dbo.orders"]
        assert tsql.unknowns == []

    def test_handles_invalid_sql(self):
        result = extract_assumptions("NOT VALID SQL !!!")
        assert isinstance(result.warnings, list)

    def test_suppresses_system_catalog_tables_from_unknowns(self):
        queries = [
            "SELECT table_name FROM information_schema.tables",
            "SELECT hypertable_name FROM timescaledb_information.hypertables",
            "SELECT * FROM _timescaledb_catalog.hypertable",
            "SELECT relname FROM pg_catalog.pg_class",
            "SELECT relname FROM pg_stat_user_tables",
            "SELECT viewname FROM pg_views",
            "SELECT name FROM sqlite_master WHERE type = 'table'",
            "SELECT name FROM sqlite_schema WHERE type = 'table'",
        ]
        for sql in queries:
            result = extract_assumptions(sql, knowledge_tables=["sales.orders"], dialect="postgres")
            assert result.unknowns == [], f"Unexpected unknowns for {sql}: {result.unknowns}"

    def test_user_tables_overlapping_system_names_still_flagged_as_unknown(self):
        user_queries = [
            ("SELECT * FROM analytics.pg_metrics", "analytics.pg_metrics"),
            ("SELECT * FROM pg_metrics", "pg_metrics"),
            ("SELECT * FROM analytics.duckdb_tables", "analytics.duckdb_tables"),
            ("SELECT * FROM metadata", "metadata"),
            ("SELECT * FROM system", "system"),
        ]
        for sql, expected_table in user_queries:
            result = extract_assumptions(
                sql,
                knowledge_tables=["sales.orders"],
                dialect="postgres",
            )
            assert len(result.unknowns) == 1, f"Expected unknown for {sql}: {result.unknowns}"
            assert expected_table in result.unknowns[0]


class TestFormatAssumptions:
    def test_formats_basic(self):
        sql = "SELECT * FROM sales.orders WHERE order_date = '2026-03-10'"
        assumptions = extract_assumptions(sql)
        text = format_assumptions_block(assumptions)
        assert "## Query Assumptions" in text
        assert "sales.orders" in text

    def test_includes_warnings(self):
        rules = [TableRule(table="sales.orders", partition_by=["order_date"])]
        assumptions = extract_assumptions("SELECT * FROM sales.orders", table_rules=rules)
        text = format_assumptions_block(assumptions)
        assert "Warning" in text
        assert "order_date" in text


class TestScopedFilterRules:
    def test_filter_on_other_table_does_not_silence_required_filter_warning(self):
        rules = [TableRule(table="orders", required_filters=["tenant_id"])]
        sql = """
        SELECT *
        FROM orders o JOIN customers c ON o.customer_id = c.id
        WHERE c.tenant_id = 7
        """
        res = extract_assumptions(sql, table_rules=rules, dialect="postgres")
        assert len(res.warnings) == 1
        assert "orders" in res.warnings[0]
        assert "tenant_id" in res.warnings[0]
        assert len(res.filter_violations) == 1
        assert res.filter_violations[0].table == "orders"
        assert res.filter_violations[0].alias == "o"
        assert res.filter_violations[0].column == "tenant_id"

    def test_filter_on_target_alias_passes_for_both_partition_and_required(self):
        rules = [
            TableRule(
                table="orders",
                partition_by=["order_date"],
                required_filters=["tenant_id"],
            )
        ]
        sql = """
        SELECT *
        FROM orders o JOIN customers c ON o.customer_id = c.id
        WHERE o.tenant_id = 7 AND o.order_date >= '2026-01-01'
        """
        res = extract_assumptions(sql, table_rules=rules, dialect="postgres")
        assert res.warnings == []
        assert res.filter_violations == []

    def test_partition_filter_on_other_table_still_warns(self):
        rules = [TableRule(table="orders", partition_by=["order_date"])]
        sql = """
        SELECT *
        FROM orders o JOIN shipments s ON o.id = s.order_id
        WHERE s.order_date = '2026-03-01'
        """
        res = extract_assumptions(sql, table_rules=rules, dialect="postgres")
        assert len(res.warnings) == 1
        assert "orders" in res.warnings[0]
        assert "order_date" in res.warnings[0]

    def test_ambiguous_unqualified_column_in_join_warns(self):
        rules = [TableRule(table="orders", required_filters=["tenant_id"])]
        sql = """
        SELECT *
        FROM orders o JOIN customers c ON o.customer_id = c.id
        WHERE tenant_id = 7
        """
        res = extract_assumptions(sql, table_rules=rules, dialect="postgres")
        assert len(res.warnings) == 1
        assert "ambiguous" in res.warnings[0].lower()
        assert "o.tenant_id" in res.warnings[0]

    def test_ambiguous_same_table_name_across_schemas_requires_schema_qualifier(self):
        rules = [
            TableRule(table="sales.orders", required_filters=["tenant_id"]),
            TableRule(table="finance.orders", required_filters=["tenant_id"]),
        ]
        ambiguous_sql = """
        SELECT *
        FROM sales.orders
        JOIN finance.orders ON sales.orders.id = finance.orders.id
        WHERE orders.tenant_id = 7
        """
        res_ambig = extract_assumptions(ambiguous_sql, table_rules=rules, dialect="postgres")
        assert len(res_ambig.warnings) == 2

        qualified_sql = """
        SELECT *
        FROM sales.orders
        JOIN finance.orders ON sales.orders.id = finance.orders.id
        WHERE sales.orders.tenant_id = 7 AND finance.orders.tenant_id = 7
        """
        res_ok = extract_assumptions(qualified_sql, table_rules=rules, dialect="postgres")
        assert res_ok.warnings == []

    def test_self_join_checks_each_table_reference_independently(self):
        rules = [TableRule(table="orders", required_filters=["tenant_id"])]
        only_one = """
        SELECT *
        FROM orders o1
        JOIN orders o2 ON o1.parent_id = o2.id
        WHERE o1.tenant_id = 7
        """
        res_one = extract_assumptions(only_one, table_rules=rules, dialect="postgres")
        assert len(res_one.warnings) == 1
        assert "o2" in res_one.warnings[0]

        both = """
        SELECT *
        FROM orders o1
        JOIN orders o2 ON o1.parent_id = o2.id
        WHERE o1.tenant_id = 7 AND o2.tenant_id = 7
        """
        res_both = extract_assumptions(both, table_rules=rules, dialect="postgres")
        assert res_both.warnings == []

    def test_cte_filtering_inside_outside_and_multi_use(self):
        rules = [TableRule(table="orders", required_filters=["tenant_id"])]

        # Filtered inside CTE -> passes
        inside = """
        WITH recent AS (
            SELECT * FROM orders WHERE tenant_id = 7
        )
        SELECT * FROM recent
        """
        assert extract_assumptions(inside, table_rules=rules, dialect="postgres").warnings == []

        # Filtered in sole outer consumer via pass-through projection -> passes
        outside_ok = """
        WITH recent AS (
            SELECT id, tenant_id AS tid FROM orders
        )
        SELECT * FROM recent WHERE tid = 7
        """
        assert extract_assumptions(outside_ok, table_rules=rules, dialect="postgres").warnings == []

        # Outer filter on customer.tenant_id instead of orders.tenant_id inside CTE -> warns
        wrong_lineage = """
        WITH joined AS (
            SELECT o.id, c.tenant_id
            FROM orders o JOIN customers c ON o.customer_id = c.id
        )
        SELECT * FROM joined WHERE tenant_id = 7
        """
        res_wrong = extract_assumptions(wrong_lineage, table_rules=rules, dialect="postgres")
        assert len(res_wrong.warnings) == 1
        assert "orders" in res_wrong.warnings[0]

        # CTE used twice, only one consumer filters -> warns
        partial_multi = """
        WITH all_orders AS (SELECT * FROM orders)
        SELECT *
        FROM all_orders a1
        JOIN all_orders a2 ON a1.id = a2.id
        WHERE a1.tenant_id = 7
        """
        res_partial = extract_assumptions(partial_multi, table_rules=rules, dialect="postgres")
        assert len(res_partial.warnings) == 1

        # CTE with LIMIT blocks outer pushdown -> warns
        with_limit = """
        WITH sample_orders AS (SELECT * FROM orders LIMIT 100)
        SELECT * FROM sample_orders WHERE tenant_id = 7
        """
        res_limit = extract_assumptions(with_limit, table_rules=rules, dialect="postgres")
        assert len(res_limit.warnings) == 1

    def test_nested_subqueries_derived_tables_and_union(self):
        rules = [TableRule(table="orders", required_filters=["tenant_id"])]

        # Inner subquery filter must NOT silence outer orders reference
        inner_only = """
        SELECT * FROM orders o_outer
        WHERE o_outer.customer_id IN (
            SELECT o_inner.customer_id FROM orders o_inner WHERE o_inner.tenant_id = 7
        )
        """
        res_inner = extract_assumptions(inner_only, table_rules=rules, dialect="postgres")
        assert len(res_inner.warnings) == 1
        assert "o_outer" in res_inner.warnings[0]

        # Unfiltered nested subquery warns even when outer table is filtered
        unfiltered_sub = """
        SELECT * FROM customers c
        WHERE c.tenant_id = 7
          AND c.id IN (SELECT o.customer_id FROM orders o)
        """
        res_sub = extract_assumptions(unfiltered_sub, table_rules=rules, dialect="postgres")
        assert len(res_sub.warnings) == 1
        assert "orders" in res_sub.warnings[0]

        # Derived table filtered by outer consumer passes
        derived_ok = "SELECT * FROM (SELECT * FROM orders) sub WHERE sub.tenant_id = 7"
        assert extract_assumptions(derived_ok, table_rules=rules, dialect="postgres").warnings == []

        # Correlated EXISTS referencing outer alias passes
        corr_ok = """
        SELECT * FROM orders o
        WHERE EXISTS (SELECT 1 FROM tenants t WHERE t.id = o.tenant_id AND t.active = true)
        """
        assert extract_assumptions(corr_ok, table_rules=rules, dialect="postgres").warnings == []

        # UNION ALL with one unfiltered branch warns
        union_bad = """
        SELECT * FROM orders WHERE tenant_id = 7
        UNION ALL
        SELECT * FROM orders
        """
        res_union = extract_assumptions(union_bad, table_rules=rules, dialect="postgres")
        assert len(res_union.warnings) == 1

        union_ok = """
        SELECT * FROM orders WHERE tenant_id = 7
        UNION ALL
        SELECT * FROM orders WHERE tenant_id = 8
        """
        assert extract_assumptions(union_ok, table_rules=rules, dialect="postgres").warnings == []

    def test_join_on_semantics_and_cross_table_equality(self):
        rules = [TableRule(table="orders", required_filters=["tenant_id"])]

        # Explicit literal filter in INNER JOIN ON passes
        inner_on = """
        SELECT * FROM customers c
        JOIN orders o ON c.id = o.customer_id AND o.tenant_id = 7
        """
        assert extract_assumptions(inner_on, table_rules=rules, dialect="postgres").warnings == []

        # Explicit filter in LEFT JOIN ON for the right (joined) table passes
        left_right = """
        SELECT * FROM customers c
        LEFT JOIN orders o ON c.id = o.customer_id AND o.tenant_id = 7
        """
        assert extract_assumptions(left_right, table_rules=rules, dialect="postgres").warnings == []

        # Filter in LEFT JOIN ON for the left (preserved) table does NOT filter scanned rows -> warns
        left_preserved = """
        SELECT * FROM orders o
        LEFT JOIN customers c ON o.customer_id = c.id AND o.tenant_id = 7
        """
        res_lp = extract_assumptions(left_preserved, table_rules=rules, dialect="postgres")
        assert len(res_lp.warnings) == 1

        # Bare cross-table column equality ON o.tenant_id = c.tenant_id is not a tenant filter -> warns
        bare_eq = """
        SELECT * FROM orders o
        JOIN customers c ON o.tenant_id = c.tenant_id
        """
        res_eq = extract_assumptions(bare_eq, table_rules=rules, dialect="postgres")
        assert len(res_eq.warnings) == 1

    def test_rejects_self_comparisons_and_unrestricted_or_disjunctions(self):
        rules = [TableRule(table="orders", required_filters=["tenant"])]

        # Trivial self-comparisons, mixed IN, correlated subqueries, nested Boolean, and ungrouped EXISTS bypasses
        for sql in (
            "SELECT * FROM orders WHERE tenant = tenant",
            "SELECT * FROM orders WHERE tenant >= tenant",
            "SELECT * FROM orders WHERE COALESCE(tenant, 0) = tenant",
            "SELECT * FROM orders WHERE tenant BETWEEN tenant AND tenant",
            "SELECT * FROM orders WHERE tenant IN (tenant)",
            "SELECT * FROM orders WHERE tenant IN (tenant, 1)",
            "SELECT * FROM orders WHERE tenant IN (SELECT tenant)",
            "SELECT * FROM orders WHERE (tenant = 1 OR TRUE) = TRUE",
            "SELECT * FROM orders o WHERE o.tenant = (SELECT o.tenant)",
            "SELECT * FROM orders o WHERE o.tenant - o.tenant = 0",
            "SELECT * FROM orders o WHERE o.tenant - (SELECT o.tenant) = 0",
            "SELECT * FROM orders o WHERE EXISTS (SELECT 1 WHERE o.tenant = o.tenant)",
            "SELECT * FROM orders o WHERE EXISTS (SELECT 1 WHERE o.tenant = (SELECT o.tenant))",
            "SELECT * FROM orders o WHERE EXISTS (SELECT 1 WHERE o.tenant - (SELECT o.tenant) = 0)",
            "SELECT * FROM orders o WHERE EXISTS (SELECT COUNT(*) WHERE o.tenant = 1)",
            "SELECT * FROM orders o WHERE EXISTS (SELECT COUNT(*) WHERE o.tenant = 1 GROUP BY ())",
        ):
            res = extract_assumptions(sql, table_rules=rules, dialect="postgres")
            assert len(res.filter_violations) == 1, f"Expected violation for: {sql}"

        # Legitimate equivalent predicates still pass
        for sql in (
            "SELECT * FROM orders WHERE tenant IN (1, 2)",
            "SELECT * FROM orders WHERE tenant IN (SELECT id FROM active_tenants)",
            "SELECT * FROM orders WHERE (tenant = 1 AND status = 'paid') = TRUE",
            "SELECT * FROM orders o WHERE EXISTS (SELECT 1 FROM tenants t WHERE t.id = o.tenant)",
        ):
            res = extract_assumptions(sql, table_rules=rules, dialect="postgres")
            assert res.filter_violations == [], f"Unexpected violation for: {sql}"

        # Disjunctions where any branch omits the required filter must NOT satisfy it
        for sql in (
            "SELECT * FROM orders WHERE tenant = 1 OR id > 0",
            "SELECT * FROM orders WHERE tenant = 1 OR TRUE",
            "SELECT * FROM orders WHERE (tenant = 1 AND status = 'paid') OR id = 5",
        ):
            res = extract_assumptions(sql, table_rules=rules, dialect="postgres")
            assert len(res.filter_violations) == 1, f"Expected violation for: {sql}"

        # Disjunction where EVERY branch restricts tenant DOES satisfy the rule
        for sql in (
            "SELECT * FROM orders WHERE tenant = 1 OR tenant = 2",
            "SELECT * FROM orders WHERE (tenant = 1 AND status = 'a') OR (tenant = 2 AND status = 'b')",
            "SELECT * FROM orders WHERE tenant IS NOT NULL",
        ):
            res = extract_assumptions(sql, table_rules=rules, dialect="postgres")
            assert res.filter_violations == [], f"Unexpected violation for: {sql}"

    def test_cte_explicit_column_list_union_ordinals_and_duckdb_star_modifiers(self):
        rules = [TableRule(table="orders", required_filters=["tenant"])]

        # CTE column list swaps (id, tenant) -> outer WHERE tenant = 1 filters orders.id, NOT orders.tenant
        cte_swapped = """
        WITH x(id, tenant) AS (
            SELECT tenant, id FROM orders
        )
        SELECT * FROM x WHERE tenant = 1
        """
        res_cte = extract_assumptions(cte_swapped, table_rules=rules, dialect="postgres")
        assert len(res_cte.filter_violations) == 1

        # Filtering x.id actually filters orders.tenant (ordinal 0)
        cte_correct = """
        WITH x(id, tenant) AS (
            SELECT tenant, id FROM orders
        )
        SELECT * FROM x WHERE id = 1
        """
        assert extract_assumptions(cte_correct, table_rules=rules, dialect="postgres").filter_violations == []

        # UNION positional mismatch: orders.tenant is at ordinal 1 (named 'id' by leftmost branch)
        union_swapped = """
        SELECT * FROM (
            SELECT tenant, id FROM other
            UNION ALL
            SELECT id, tenant FROM orders
        ) x WHERE tenant = 1
        """
        res_union = extract_assumptions(union_swapped, table_rules=rules, dialect="postgres")
        assert len(res_union.filter_violations) == 1

        # Filtering x.id (ordinal 1) filters orders.tenant
        union_correct = """
        SELECT * FROM (
            SELECT tenant, id FROM other
            UNION ALL
            SELECT id, tenant FROM orders
        ) x WHERE id = 1
        """
        assert extract_assumptions(union_correct, table_rules=rules, dialect="postgres").filter_violations == []

        # DuckDB UNION ALL BY NAME aligns by column name, NOT positional ordinal
        union_by_name_wrong = """
        SELECT * FROM (
            SELECT tenant, id FROM dim
            UNION ALL BY NAME
            SELECT id, tenant FROM orders
        ) x WHERE id = 1
        """
        assert (
            len(
                extract_assumptions(
                    union_by_name_wrong, table_rules=rules, dialect="duckdb"
                ).filter_violations
            )
            == 1
        )

        union_by_name_right = """
        SELECT * FROM (
            SELECT tenant, id FROM dim
            UNION ALL BY NAME
            SELECT id, tenant FROM orders
        ) x WHERE tenant = 1
        """
        assert (
            extract_assumptions(
                union_by_name_right, table_rules=rules, dialect="duckdb"
            ).filter_violations
            == []
        )

        # Mixed UNION ALL BY NAME + positional UNION ALL must NOT propagate BY NAME alignment
        mixed_union = """
        SELECT * FROM (
            SELECT 0 AS tenant, 0 AS id
            UNION ALL BY NAME
            SELECT 0 AS tenant, 0 AS id
            UNION ALL
            SELECT id, tenant FROM orders
        ) u WHERE tenant = 1
        """
        assert (
            len(
                extract_assumptions(
                    mixed_union, table_rules=rules, dialect="duckdb"
                ).filter_violations
            )
            == 1
        )

        # DuckDB SELECT * REPLACE / EXCLUDE / RENAME
        duck_replace = """
        WITH x AS (SELECT * REPLACE (0 AS tenant) FROM orders)
        SELECT * FROM x WHERE tenant = 1
        """
        assert len(extract_assumptions(duck_replace, table_rules=rules, dialect="duckdb").filter_violations) == 1

        duck_exclude = """
        WITH x AS (SELECT * EXCLUDE (tenant) FROM orders)
        SELECT * FROM x WHERE tenant = 1
        """
        assert len(extract_assumptions(duck_exclude, table_rules=rules, dialect="duckdb").filter_violations) == 1

        duck_rename_ok = """
        WITH x AS (SELECT * RENAME (tenant AS tid) FROM orders)
        SELECT * FROM x WHERE tid = 1
        """
        assert extract_assumptions(duck_rename_ok, table_rules=rules, dialect="duckdb").filter_violations == []

    def test_duckdb_semi_join_and_anti_join_sources_are_evaluated(self):
        rules = [TableRule(table="orders", required_filters=["tenant"])]

        semi_unfiltered = "SELECT * FROM dim SEMI JOIN orders ON dim.id = orders.id"
        res_semi = extract_assumptions(semi_unfiltered, table_rules=rules, dialect="duckdb")
        assert len(res_semi.filter_violations) == 1
        assert res_semi.filter_violations[0].table == "orders"

        anti_unfiltered = "SELECT * FROM dim ANTI JOIN orders ON dim.id = orders.id"
        res_anti = extract_assumptions(anti_unfiltered, table_rules=rules, dialect="duckdb")
        assert len(res_anti.filter_violations) == 1
        assert res_anti.filter_violations[0].table == "orders"

        semi_filtered = (
            "SELECT * FROM dim SEMI JOIN orders ON dim.id = orders.id AND orders.tenant = 7"
        )
        assert (
            extract_assumptions(semi_filtered, table_rules=rules, dialect="duckdb").filter_violations
            == []
        )

        # ANTI JOIN preserves non-matching rows from the LEFT table, so ON does NOT filter left `orders`
        anti_left_preserved = (
            "SELECT * FROM orders ANTI JOIN dim ON orders.id = dim.id AND orders.tenant = 1"
        )
        res_anti_left = extract_assumptions(
            anti_left_preserved, table_rules=rules, dialect="duckdb"
        )
        assert len(res_anti_left.filter_violations) == 1
        assert res_anti_left.filter_violations[0].table == "orders"
