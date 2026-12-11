"""Tests for knowledge store."""

import os
import tempfile

import pytest

from query_agent.knowledge.store import KnowledgeStore


@pytest.fixture
def knowledge_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def store(knowledge_dir):
    return KnowledgeStore(knowledge_dir)


class TestKnowledgeStore:
    def test_init_creates_dirs(self, knowledge_dir):
        KnowledgeStore(knowledge_dir)
        assert os.path.isdir(os.path.join(knowledge_dir, "_staging"))
        assert os.path.isdir(os.path.join(knowledge_dir, "_validation"))
        assert os.path.isdir(os.path.join(knowledge_dir, "domains"))

    def test_propose_creates_file(self, store, knowledge_dir):
        filepath = store.propose(
            entry_type="term_mapping",
            domain="sales",
            title="rides table",
            content="The primary rides table is sales.orders.",
            tables=["sales.orders"],
        )
        assert os.path.exists(filepath)
        assert "_staging" in filepath
        assert filepath.endswith(".md")

    def test_propose_and_search(self, store):
        store.propose(
            entry_type="term_mapping",
            domain="sales",
            title="rides means orders",
            content="The primary rides table is sales.orders.",
            tables=["sales.orders"],
        )
        results = store.search("rides")
        assert len(results) >= 1
        assert any("rides" in r.title.lower() for r in results)

    def test_propose_and_approve(self, store, knowledge_dir):
        filepath = store.propose(
            entry_type="term_mapping",
            domain="sales",
            title="test entry",
            content="Test content.",
            tables=["test.table"],
        )
        dest = store.approve(filepath)
        assert os.path.exists(dest)
        assert "domains/sales/" in dest
        assert not os.path.exists(filepath)

    def test_propose_and_reject(self, store):
        filepath = store.propose(
            entry_type="term_mapping",
            domain="sales",
            title="bad entry",
            content="This should be rejected.",
        )
        assert os.path.exists(filepath)
        store.reject(filepath)
        assert not os.path.exists(filepath)

    def test_list_staged(self, store):
        store.propose("term_mapping", "sales", "entry 1", "Content 1")
        store.propose("gotcha", "vehicle", "entry 2", "Content 2")
        staged = store.list_staged()
        assert len(staged) == 2

    def test_search_empty(self, store):
        results = store.search("nonexistent")
        assert results == []

    def test_get_by_domain(self, store):
        store.propose("term_mapping", "sales", "market entry", "Content", ["t1"])
        store.propose("term_mapping", "vehicle", "vehicle entry", "Content", ["t2"])
        # Approve both
        staged = store.list_staged()
        for entry in staged:
            store.approve(entry.filepath)

        sales_entries = store.get(domain="sales")
        assert len(sales_entries) >= 1

    def test_get_by_type(self, store):
        store.propose("term_mapping", "sales", "mapping entry", "Content")
        store.propose("gotcha", "sales", "gotcha entry", "Content")
        # Both are staged, so they should be findable
        entries = store.get(entry_type="term_mapping")
        assert any(e.entry_type == "term_mapping" for e in entries)

    def test_approve_by_title(self, store):
        store.propose("term_mapping", "sales", "rides table info", "Content")
        store.propose("gotcha", "sales", "rides gotcha", "Content")
        destinations = store.approve_by_title("rides")
        assert len(destinations) == 2
        assert store.list_staged() == []

    def test_approve_by_title_no_match(self, store):
        store.propose("term_mapping", "sales", "rides table", "Content")
        with pytest.raises(FileNotFoundError):
            store.approve_by_title("nonexistent")

    def test_approve_all(self, store):
        store.propose("term_mapping", "sales", "entry 1", "Content")
        store.propose("gotcha", "vehicle", "entry 2", "Content")
        destinations = store.approve_all()
        assert len(destinations) == 2
        assert store.list_staged() == []

    def test_approve_all_empty(self, store):
        destinations = store.approve_all()
        assert destinations == []

    def test_update_entry(self, store):
        store.propose("term_mapping", "sales", "rides info", "Old content")
        store.approve_all()
        filepath = store.update_entry("rides info", "New updated content")
        assert os.path.exists(filepath)
        # Verify content was updated
        results = store.search("rides info")
        assert any("New updated content" in r.body for r in results)

    def test_update_entry_not_found(self, store):
        with pytest.raises(FileNotFoundError):
            store.update_entry("nonexistent", "Content")

    def test_update_entry_ambiguous(self, store):
        store.propose("term_mapping", "sales", "rides info A", "Content A")
        store.propose("term_mapping", "sales", "rides info B", "Content B")
        store.approve_all()
        with pytest.raises(ValueError, match="Multiple entries"):
            store.update_entry("rides info", "New content")

    def test_deprecate(self, store):
        store.propose("term_mapping", "sales", "old pattern", "Outdated content")
        store.approve_all()
        filepath = store.deprecate("old pattern")
        assert os.path.exists(filepath)
        # Deprecated entries should not appear in search
        results = store.search("old pattern")
        assert len(results) == 0

    def test_deprecate_not_found(self, store):
        with pytest.raises(FileNotFoundError):
            store.deprecate("nonexistent")

    def test_search_exact_table_scores_higher(self, store):
        store.propose("term_mapping", "sales", "general rides overview", "Rides info", ["sales.order_summary"])
        store.propose("column_semantic", "sales", "orders schema", "Schema details", ["sales.orders"])
        results = store.search("sales.orders")
        # The entry with exact table match should rank first
        assert results[0].title == "orders schema"
