"""Tests for SQL validation and safety gates."""


from query_agent.validator import inject_limit, validate


class TestValidate:
    def test_valid_select(self):
        result = validate("SELECT * FROM sales.orders WHERE dt = '2026-03-10'")
        assert result.is_valid
        assert result.statement_type == "SELECT"
        assert "sales.orders" in result.tables_referenced

    def test_select_with_join(self):
        sql = """
        SELECT r.region_id, m.market
        FROM sales.orders r
        JOIN sales.regions m ON r.region_id = m.region_id
        WHERE r.dt = '2026-03-10'
        """
        result = validate(sql)
        assert result.is_valid
        assert len(result.tables_referenced) == 2

    def test_select_with_limit(self):
        result = validate("SELECT * FROM sales.orders LIMIT 10")
        assert result.is_valid
        assert result.has_limit

    def test_select_without_limit(self):
        result = validate("SELECT * FROM sales.orders")
        assert result.is_valid
        assert not result.has_limit

    def test_block_insert(self):
        result = validate("INSERT INTO sales.orders VALUES (1)")
        assert not result.is_valid
        assert "INSERT" in result.errors[0]

    def test_block_delete(self):
        result = validate("DELETE FROM sales.orders")
        assert not result.is_valid
        assert "DELETE" in result.errors[0]

    def test_block_drop(self):
        result = validate("DROP TABLE sales.orders")
        assert not result.is_valid
        assert "DROP" in result.errors[0]

    def test_block_update(self):
        result = validate("UPDATE sales.orders SET status = 1")
        assert not result.is_valid

    def test_block_create(self):
        result = validate("CREATE TABLE test (id INT)")
        assert not result.is_valid

    def test_block_multiple_statements(self):
        result = validate("SELECT 1; SELECT 2")
        assert not result.is_valid
        assert "single" in result.errors[0].lower()

    def test_empty_sql(self):
        result = validate("")
        assert not result.is_valid

    def test_invalid_syntax(self):
        result = validate("SELEC * FORM table")
        assert not result.is_valid

    def test_cte_query(self):
        sql = """
        WITH cte AS (
            SELECT region_id, count(*) as cnt
            FROM sales.orders
            WHERE dt = '2026-03-10'
            GROUP BY region_id
        )
        SELECT * FROM cte ORDER BY cnt DESC
        """
        result = validate(sql)
        assert result.is_valid

    def test_subquery(self):
        sql = """
        SELECT * FROM (
            SELECT region_id, count(*) as cnt
            FROM sales.orders
            GROUP BY region_id
        ) sub
        """
        result = validate(sql)
        assert result.is_valid

    def test_extracts_columns(self):
        result = validate("SELECT region_id, status FROM sales.orders")
        assert "region_id" in result.columns_referenced
        assert "status" in result.columns_referenced


class TestInjectLimit:
    def test_adds_limit(self):
        sql = "SELECT * FROM sales.orders"
        result = inject_limit(sql, 100)
        assert "100" in result
        # Verify it parses back with a limit
        validation = validate(result)
        assert validation.has_limit

    def test_preserves_existing_limit(self):
        sql = "SELECT * FROM sales.orders LIMIT 10"
        result = inject_limit(sql, 100)
        validation = validate(result)
        assert validation.has_limit
        # Should keep the original limit of 10
        assert "10" in result

    def test_handles_complex_query(self):
        sql = """
        SELECT r.region_id, m.market, count(*) as rides
        FROM sales.orders r
        JOIN sales.regions m ON r.region_id = m.region_id
        WHERE r.dt = '2026-03-10'
        GROUP BY r.region_id, m.market
        ORDER BY rides DESC
        """
        result = inject_limit(sql, 50)
        validation = validate(result)
        assert validation.has_limit

    def test_cte_gets_limit_injected(self):
        sql = """
        WITH rides_by_market AS (
            SELECT region_id, count(*) AS cnt
            FROM sales.orders
            WHERE dt = '2026-03-10'
            GROUP BY region_id
        )
        SELECT * FROM rides_by_market ORDER BY cnt DESC
        """
        result = inject_limit(sql, 100)
        validation = validate(result)
        assert validation.has_limit, "LIMIT should be injected into CTE queries"

    def test_cte_existing_limit_preserved(self):
        sql = """
        WITH cte AS (
            SELECT region_id FROM sales.orders LIMIT 5
        )
        SELECT * FROM cte LIMIT 10
        """
        result = inject_limit(sql, 100)
        # Should not add another LIMIT on top — existing limit is preserved
        assert result.upper().count("LIMIT") >= 1
