"""Tests for assumption extraction."""

from query_agent.assumptions import extract_assumptions, format_assumptions_block


class TestExtractAssumptions:
    def test_extracts_tables(self):
        sql = "SELECT * FROM sales.fact_orders WHERE dt = '2026-03-10'"
        result = extract_assumptions(sql)
        assert "sales.fact_orders" in result.tables_used

    def test_extracts_joins(self):
        sql = """
        SELECT r.region_id, m.market
        FROM sales.fact_orders r
        JOIN sales.regions m ON r.region_id = m.region_id
        """
        result = extract_assumptions(sql)
        assert len(result.join_logic) >= 1

    def test_extracts_filters(self):
        sql = "SELECT * FROM sales.fact_orders WHERE dt = '2026-03-10' AND status = 4"
        result = extract_assumptions(sql)
        assert len(result.filters_applied) >= 1

    def test_detects_date_filter(self):
        sql = "SELECT * FROM sales.fact_orders WHERE dt BETWEEN '2026-03-01' AND '2026-03-10'"
        result = extract_assumptions(sql)
        assert result.date_interpretation is not None
        assert "dt" in result.date_interpretation

    def test_warns_no_date_filter_on_fact(self):
        sql = "SELECT count(*) FROM sales.fact_orders"
        result = extract_assumptions(sql)
        assert any("date filter" in w.lower() for w in result.warnings)

    def test_no_warning_for_dim_table(self):
        sql = "SELECT * FROM sales.regions"
        result = extract_assumptions(sql)
        assert not any("date filter" in w.lower() for w in result.warnings)

    def test_unknown_tables(self):
        sql = "SELECT * FROM sales.fact_orders WHERE dt = '2026-03-10'"
        result = extract_assumptions(sql, knowledge_tables=["sales.regions"])
        assert any("fact_orders" in u for u in result.unknowns)

    def test_known_tables_no_unknowns(self):
        sql = "SELECT * FROM sales.fact_orders WHERE dt = '2026-03-10'"
        result = extract_assumptions(sql, knowledge_tables=["sales.fact_orders"])
        assert not any("fact_orders" in u for u in result.unknowns)

    def test_handles_invalid_sql(self):
        result = extract_assumptions("NOT VALID SQL !!!")
        assert isinstance(result.warnings, list)


class TestFormatAssumptions:
    def test_formats_basic(self):
        sql = "SELECT * FROM sales.fact_orders WHERE dt = '2026-03-10'"
        assumptions = extract_assumptions(sql)
        text = format_assumptions_block(assumptions)
        assert "## Query Assumptions" in text
        assert "fact_orders" in text

    def test_includes_warnings(self):
        sql = "SELECT * FROM sales.fact_orders"
        assumptions = extract_assumptions(sql)
        text = format_assumptions_block(assumptions)
        assert "Warning" in text
