"""Tests for KnowledgeStore security, search ranking, and approval workflow."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

import pytest

from sqlkeeper.assumptions import extract_assumptions
from sqlkeeper.knowledge.store import KnowledgeStore


@pytest.fixture
def knowledge_dir():
    with tempfile.TemporaryDirectory() as tmpdir:
        yield tmpdir


@pytest.fixture
def store(knowledge_dir):
    return KnowledgeStore(knowledge_dir)


class TestFilesystemSecurity:
    @pytest.mark.parametrize(
        "bad_domain",
        ["../../etc", "../outside", "/tmp/evil", "sales/nested", "a\\b", "_staging", ".hidden", ""],
    )
    def test_propose_rejects_path_traversal_domain(self, store, bad_domain):
        with pytest.raises(ValueError):
            store.propose("term_mapping", bad_domain, "bad", "content")

    @pytest.mark.parametrize("bad_domain", ["../../etc", "../outside", "/tmp/evil", "_validation"])
    def test_save_active_rejects_path_traversal_domain(self, store, bad_domain):
        with pytest.raises(ValueError):
            store.save_active("term_mapping", bad_domain, "bad", "content")

    def test_approve_rejects_paths_outside_staging(self, store, tmp_path):
        outside_file = tmp_path / "outside.md"
        outside_file.write_text("---\ntype: gotcha\ndomain: sales\n---\n# Outside\n\nSecret\n")

        with pytest.raises(ValueError, match="escapes allowed directory"):
            store.approve(str(outside_file))
        # Outside file must remain untouched
        assert outside_file.exists()

    def test_approve_rejects_relative_traversal(self, store):
        with pytest.raises(ValueError, match="escapes allowed directory"):
            store.approve("../../etc/passwd")

    def test_reject_refuses_paths_outside_staging(self, store, tmp_path):
        victim = tmp_path / "important.txt"
        victim.write_text("do not delete")

        with pytest.raises(ValueError, match="escapes allowed directory"):
            store.reject(str(victim))
        assert victim.exists()

    def test_reject_refuses_relative_traversal(self, store):
        with pytest.raises(ValueError, match="escapes allowed directory"):
            store.reject("../domains/something.md")

    def test_invalid_entry_type_rejected(self, store):
        with pytest.raises(ValueError, match="Unsupported entry_type"):
            store.save_active("not_a_real_type", "sales", "Bad type", "Content")
        with pytest.raises(ValueError, match="Unsupported entry_type"):
            store.propose("not_a_real_type", "sales", "Bad type", "Content")


class TestApprovalAndDirectWorkflows:
    def test_init_creates_dirs(self, knowledge_dir):
        KnowledgeStore(knowledge_dir)
        assert os.path.isdir(os.path.join(knowledge_dir, "_staging"))
        assert os.path.isdir(os.path.join(knowledge_dir, "_validation"))
        assert os.path.isdir(os.path.join(knowledge_dir, "domains"))

    def test_save_active_writes_directly_and_is_searchable(self, store):
        filepath = store.save_active(
            entry_type="term_mapping",
            domain="commerce",
            title="Gross Merchandise Value",
            content="GMV is SUM(order_total) from sales.orders.",
            tables=["sales.orders"],
        )
        assert os.path.exists(filepath)
        assert "/domains/commerce/" in filepath
        assert store.list_staged() == []

        results = store.search("Gross Merchandise Value")
        assert len(results) == 1
        assert results[0].status == "active"

    def test_staged_entries_do_not_leak_into_search_before_approval(self, store):
        filepath = store.propose(
            entry_type="term_mapping",
            domain="sales",
            title="Active Orders Definition",
            content="Orders with status = 'completed' in sales.orders.",
            tables=["sales.orders"],
        )
        assert os.path.exists(filepath)
        assert "_staging" in filepath

        # Must NOT appear in search or default get() while staged
        assert store.search("Active Orders") == []
        assert store.search("sales.orders") == []
        assert store.get() == []
        assert len(store.get(include_staged=True)) == 1
        assert len(store.list_staged()) == 1

        # Once approved, becomes searchable
        dest = store.approve(filepath)
        assert os.path.exists(dest)
        assert not os.path.exists(filepath)
        assert "/domains/sales/" in dest

        results = store.search("Active Orders")
        assert len(results) == 1
        assert results[0].title == "Active Orders Definition"
        assert results[0].status == "active"

    def test_same_day_slug_collision_does_not_overwrite(self, store):
        p1 = store.save_active("gotcha", "sales", "Orders Gotcha", "First note", ["sales.orders"])
        p2 = store.save_active("gotcha", "sales", "Orders Gotcha", "Second note", ["sales.orders"])
        assert p1 != p2
        assert Path(p1).exists()
        assert Path(p2).exists()
        assert "First note" in Path(p1).read_text()
        assert "Second note" in Path(p2).read_text()

        s1 = store.propose("gotcha", "sales", "Staged Note", "Draft 1")
        s2 = store.propose("gotcha", "sales", "Staged Note", "Draft 2")
        assert s1 != s2
        assert len(store.list_staged()) == 2

        approved = store.approve_all()
        assert len(approved) == 2
        assert len(set(approved)) == 2

    def test_propose_and_reject(self, store):
        filepath = store.propose("term_mapping", "sales", "Bad Entry", "Should be deleted")
        assert os.path.exists(filepath)
        store.reject(filepath)
        assert not os.path.exists(filepath)
        assert store.list_staged() == []

    def test_approve_by_title(self, store):
        store.propose("term_mapping", "sales", "orders table info", "Content 1")
        store.propose("gotcha", "sales", "orders gotcha", "Content 2")
        store.propose("gotcha", "billing", "invoice gotcha", "Content 3")

        destinations = store.approve_by_title("orders")
        assert len(destinations) == 2
        assert len(store.list_staged()) == 1

    def test_approve_by_title_no_match(self, store):
        store.propose("term_mapping", "sales", "orders table", "Content")
        with pytest.raises(FileNotFoundError):
            store.approve_by_title("nonexistent")

    def test_approve_all_empty(self, store):
        assert store.approve_all() == []

    def test_update_and_deprecate(self, store):
        store.save_active("term_mapping", "sales", "Orders Info", "Old content", ["sales.orders"])
        filepath = store.update_entry("Orders Info", "Updated content")
        assert os.path.exists(filepath)
        results = store.search("Updated content")
        assert len(results) == 1

        # Deprecate removes from search
        store.deprecate("Orders Info")
        assert store.search("Orders Info") == []
        assert len(store.get(include_deprecated=True)) == 1

    def test_update_entry_ambiguous_and_not_found(self, store):
        with pytest.raises(FileNotFoundError):
            store.update_entry("missing", "x")
        store.save_active("gotcha", "sales", "Order Rule A", "A")
        store.save_active("gotcha", "sales", "Order Rule B", "B")
        with pytest.raises(ValueError, match="Multiple entries"):
            store.update_entry("Order Rule", "C")


class TestGuardrailMetadataAndSearchRanking:
    def test_guardrail_frontmatter_roundtrip_and_assumptions_integration(self, store):
        staged = store.propose(
            entry_type="gotcha",
            domain="analytics",
            title="Events Partitioning",
            content="Always filter analytics.events by event_date and tenant_id.",
            tables=["analytics.events"],
            partition_by=["event_date"],
            required_filters=["tenant_id"],
            columns=["event_id", "event_date", "tenant_id"],
        )
        store.approve(staged)

        entries = store.get(domain="analytics")
        assert len(entries) == 1
        entry = entries[0]
        assert entry.partition_by == ["event_date"]
        assert entry.required_filters == ["tenant_id"]
        assert entry.columns == ["event_id", "event_date", "tenant_id"]

        rules = store.get_table_rules()
        assumptions = extract_assumptions(
            "SELECT count(*) FROM prod.analytics.events",
            knowledge_tables=store.get_known_tables(),
            table_rules=rules,
        )
        assert any("event_date" in w for w in assumptions.warnings)
        assert any("tenant_id" in w for w in assumptions.warnings)

    def test_search_ranking_prioritizes_table_and_title_matches(self, store):
        store.save_active(
            "term_mapping",
            "sales",
            "General Sales Overview",
            "Mentions orders casually in passing.",
            ["sales.order_summary"],
        )
        store.save_active(
            "column_semantic",
            "sales",
            "Orders Schema Details",
            "Core line-item details.",
            ["sales.orders"],
        )
        store.save_active(
            "gotcha",
            "billing",
            "Billing Refunds",
            "Refund logic for invoices.",
            ["billing.refunds"],
        )

        results = store.search("sales.orders")
        assert len(results) >= 1
        assert results[0].title == "Orders Schema Details"

        domain_results = store.search("billing")
        assert domain_results[0].domain == "billing"

    def test_search_empty(self, store):
        assert store.search("nonexistent") == []
        assert store.search("   ") == []

    def test_multi_table_entry_level_guardrails_rejected(self, store):
        with pytest.raises(ValueError, match="table_rules"):
            store.save_active(
                entry_type="gotcha",
                domain="infra",
                title="Beszel Stats",
                content="Filter system_stats by created_at and stat_type.",
                tables=["raw_beszel.system_stats", "raw_beszel.systems"],
                required_filters=["created_at", "stat_type"],
            )

        with pytest.raises(ValueError, match="table_rules"):
            store.propose(
                entry_type="gotcha",
                domain="infra",
                title="Kuma Heartbeats",
                content="Filter heartbeats by recorded_at.",
                tables=["raw_kuma.heartbeats", "raw_kuma.monitors"],
                partition_by=["recorded_at"],
            )

    def test_per_table_rules_roundtrip_and_no_false_positive_on_sibling_table(self, store):
        staged = store.propose(
            entry_type="gotcha",
            domain="infra",
            title="Beszel Stats Guardrails",
            content="Filter system_stats by created_at and stat_type.",
            tables=["raw_beszel.system_stats", "raw_beszel.systems"],
            table_rules={
                "raw_beszel.system_stats": {
                    "partition_by": ["created_at"],
                    "required_filters": ["stat_type"],
                }
            },
        )
        store.approve(staged)

        entries = store.get(domain="infra")
        assert len(entries) == 1
        assert entries[0].table_rules == {
            "raw_beszel.system_stats": {
                "partition_by": ["created_at"],
                "required_filters": ["stat_type"],
            }
        }

        rules = store.get_table_rules()
        # Querying sibling table raw_beszel.systems must NOT warn
        a_systems = extract_assumptions(
            "SELECT name FROM raw_beszel.systems",
            knowledge_tables=store.get_known_tables(),
            table_rules=rules,
        )
        assert a_systems.warnings == []

        # Querying raw_beszel.system_stats without filters MUST warn on both columns
        a_stats = extract_assumptions(
            "SELECT * FROM raw_beszel.system_stats",
            knowledge_tables=store.get_known_tables(),
            table_rules=rules,
        )
        assert any("created_at" in w for w in a_stats.warnings)
        assert any("stat_type" in w for w in a_stats.warnings)

    def test_table_rules_validation_rejects_unknown_keys(self, store):
        with pytest.raises(ValueError, match="Unsupported key"):
            store.save_active(
                entry_type="gotcha",
                domain="infra",
                title="Bad Rule Key",
                content="Oops.",
                table_rules={"raw_beszel.system_stats": {"bad_key": ["created_at"]}},
            )

    def test_table_rules_rejects_ambiguous_unqualified_key_across_schemas(self, store):
        with pytest.raises(ValueError, match="Ambiguous table_rules key 'orders'"):
            store.save_active(
                entry_type="gotcha",
                domain="commerce",
                title="Cross-schema Orders",
                content="Orders notes.",
                tables=["sales.orders", "finance.orders"],
                table_rules={"orders": {"required_filters": ["tenant_id"]}},
            )

        # Unqualified tables=["orders"] combined with multi-schema table_rules must not allow entry-level guardrails
        with pytest.raises(ValueError, match="table_rules"):
            store.save_active(
                entry_type="gotcha",
                domain="commerce",
                title="Unqualified Plus Multi-Schema Rules",
                content="Orders notes.",
                tables=["orders"],
                required_filters=["tenant_id"],
                table_rules={
                    "sales.orders": {"partition_by": ["order_date"]},
                    "finance.orders": {"partition_by": ["posted_at"]},
                },
            )

    @pytest.mark.parametrize("bad_top_level", [False, 0, [], ""])
    def test_table_rules_strict_validation_rejects_falsy_malformed_top_level(
        self, store, bad_top_level
    ):
        with pytest.raises(ValueError, match="table_rules must be a mapping"):
            store.save_active(
                entry_type="gotcha",
                domain="commerce",
                title="Malformed Top Level",
                content="Bad top-level table_rules.",
                tables=["sales.orders"],
                table_rules=bad_top_level,  # type: ignore[arg-type]
            )

    @pytest.mark.parametrize(
        "bad_cfg",
        [
            {"required_filters": 123},
            {"required_filters": {"col": "tenant_id"}},
            {"partition_by": [1, 2]},
            {"partition_by": ""},
            {},
        ],
    )
    def test_table_rules_strict_validation_rejects_malformed_values(self, store, bad_cfg):
        with pytest.raises(ValueError):
            store.save_active(
                entry_type="gotcha",
                domain="commerce",
                title="Malformed Rule Value",
                content="Bad rule value.",
                tables=["sales.orders"],
                table_rules={"sales.orders": bad_cfg},
            )


class TestAliasesAndFts5Search:
    def test_aliases_frontmatter_roundtrip_and_lifecycle_preservation(self, store):
        staged = store.propose(
            entry_type="term_mapping",
            domain="billing",
            title="Recurring Revenue Metric",
            content="Calculated as SUM(mrr_cents) * 12 / 100 for active contracts.",
            tables=["billing.subscriptions"],
            aliases=["ARR", "annual recurring revenue", "  arr  ", "", "churn"],
        )

        # Staged entry exposes normalized aliases but stays invisible to search
        staged_entries = store.list_staged()
        assert len(staged_entries) == 1
        assert staged_entries[0].aliases == ["ARR", "annual recurring revenue", "churn"]
        assert store.search("ARR") == []
        assert store.search("annual recurring revenue") == []

        # Approve preserves aliases and makes entry searchable via FTS5
        approved_path = store.approve(staged)
        approved_entries = store.get(domain="billing")
        assert len(approved_entries) == 1
        assert approved_entries[0].aliases == ["ARR", "annual recurring revenue", "churn"]
        assert len(store.search("ARR")) == 1
        assert store.search("annual recurring revenue")[0].title == "Recurring Revenue Metric"

        # update_entry preserves aliases and re-indexes updated body
        store.update_entry(
            "Recurring Revenue Metric",
            "Updated formula excludes trial contracts and paused seats.",
        )
        updated = store.get(domain="billing")[0]
        assert updated.aliases == ["ARR", "annual recurring revenue", "churn"]
        assert store.search("ARR")[0].title == "Recurring Revenue Metric"
        assert store.search("paused seats")[0].title == "Recurring Revenue Metric"
        assert store.search("mrr_cents") == []

        # deprecate preserves aliases in frontmatter while removing from FTS5 search
        store.deprecate("Recurring Revenue Metric")
        assert store.search("ARR") == []
        assert store.search("paused seats") == []
        deprecated_entries = store.get(domain="billing", include_deprecated=True)
        assert len(deprecated_entries) == 1
        assert deprecated_entries[0].status == "deprecated"
        assert deprecated_entries[0].aliases == ["ARR", "annual recurring revenue", "churn"]
        assert Path(approved_path).exists()

    def test_alias_retrieval_ranks_curated_alias_above_casual_body_mention(self, store):
        store.save_active(
            "term_mapping",
            "billing",
            "Subscription Contract Value",
            "Active contract run-rate computed from active monthly subscriptions.",
            tables=["billing.subscriptions"],
            aliases=["ARR", "annual recurring revenue"],
        )
        store.save_active(
            "gotcha",
            "finance",
            "Invoice Reconciliation Notes",
            "Finance teams reconcile invoices against ARR reports at quarter close.",
            tables=["finance.invoices"],
        )
        store.save_active(
            "term_mapping",
            "commerce",
            "Order Volume Definition",
            "Total gross order total before discounts and refunds.",
            tables=["commerce.orders"],
            aliases=["GMV", "gross merchandise value"],
        )
        store.save_active(
            "term_mapping",
            "retention",
            "Logo Attrition",
            "Accounts that cancelled before renewal.",
            tables=["retention.accounts"],
            aliases=["churn", "customer churn"],
        )

        # Exact acronym alias ranks curated entry #1 above casual body mention
        arr_results = store.search("ARR")
        assert len(arr_results) == 2
        assert arr_results[0].title == "Subscription Contract Value"

        # Multi-word alias lookup
        multi_results = store.search("annual recurring revenue")
        assert multi_results[0].title == "Subscription Contract Value"

        # Other synonyms (GMV, churn) retrieve entries even when absent from title/body
        assert store.search("GMV")[0].title == "Order Volume Definition"
        assert store.search("churn")[0].title == "Logo Attrition"
        assert store.search("customer churn")[0].title == "Logo Attrition"

    def test_phrase_queries_and_multi_term_bm25_relevance_ranking(self, store):
        store.save_active(
            "term_mapping",
            "billing",
            "Contract Metrics",
            "Net dollar retention measures expansion minus contraction on existing cohorts.",
            tables=["billing.cohorts"],
        )
        store.save_active(
            "gotcha",
            "billing",
            "Scattered Words Note",
            "Net revenue is reported in dollar units; user retention is tracked separately.",
            tables=["billing.summary"],
        )
        store.save_active(
            "gotcha",
            "billing",
            "Retention Only",
            "Basic retention notes.",
            tables=["billing.retention_basic"],
        )
        store.save_active(
            "gotcha",
            "ops",
            "Unrelated Ops Note",
            "Cluster health and queue latency metrics.",
            tables=["ops.health"],
        )

        # Quoted phrase query matches ONLY contiguous phrase
        phrase_results = store.search('"net dollar retention"')
        assert [e.title for e in phrase_results] == ["Contract Metrics"]

        # Unquoted multi-term query ranks full-coverage phrase match above partial matches
        multi_results = store.search("net dollar retention")
        assert len(multi_results) == 3
        assert multi_results[0].title == "Contract Metrics"
        assert multi_results[-1].title == "Retention Only"

    def test_bm25_term_frequency_and_column_weighting(self, store):
        store.save_active(
            "gotcha",
            "analytics",
            "General Analytics Notes",
            "Covers dashboards and mentions latency once.",
            tables=["analytics.dashboards"],
        )
        store.save_active(
            "gotcha",
            "infra",
            "Latency Spikes",
            "Query latency spikes happen when partitions are skipped. "
            "Monitor p95 latency and p99 latency per warehouse.",
            tables=["infra.query_logs"],
        )
        store.save_active(
            "gotcha",
            "ops",
            "Heartbeat Overview",
            "Uptime checks for endpoints.",
            tables=["ops.heartbeats"],
        )

        results = store.search("latency")
        assert [e.title for e in results] == ["Latency Spikes", "General Analytics Notes"]

    def test_automatic_index_sync_on_disk_create_edit_deprecate_and_delete(self, store):
        # Prime the index with an initial search
        assert store.search("warehouse") == []

        # 1. External file creation on disk
        domain_dir = Path(store.root) / "domains" / "finance"
        domain_dir.mkdir(parents=True, exist_ok=True)
        external_file = domain_dir / "2026-03-01_manual_note.md"
        external_file.write_text(
            "---\n"
            "type: term_mapping\n"
            "domain: finance\n"
            "status: active\n"
            "tables:\n"
            "  - finance.ledger\n"
            "aliases:\n"
            "  - EBITDA\n"
            "---\n"
            "# Manual Finance Note\n\n"
            "Initial warehouse ledger explanation.\n"
        )

        res_created = store.search("EBITDA")
        assert [e.title for e in res_created] == ["Manual Finance Note"]
        assert store.search("warehouse")[0].title == "Manual Finance Note"

        # 2. Direct disk edit updates content and aliases (bump mtime to guarantee stat change)
        external_file.write_text(
            "---\n"
            "type: term_mapping\n"
            "domain: finance\n"
            "status: active\n"
            "tables:\n"
            "  - finance.ledger\n"
            "aliases:\n"
            "  - operating income\n"
            "---\n"
            "# Manual Finance Note\n\n"
            "Revised accounting reconciliation rules.\n"
        )
        st = external_file.stat()
        os.utime(external_file, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000))

        assert store.search("EBITDA") == []
        assert store.search("warehouse") == []
        assert store.search("operating income")[0].title == "Manual Finance Note"
        assert store.search("reconciliation")[0].title == "Manual Finance Note"

        # 3. Direct disk status flip to deprecated removes entry from FTS5 index
        external_file.write_text(
            "---\n"
            "type: term_mapping\n"
            "domain: finance\n"
            "status: deprecated\n"
            "tables:\n"
            "  - finance.ledger\n"
            "aliases:\n"
            "  - operating income\n"
            "---\n"
            "# Manual Finance Note\n\n"
            "Revised accounting reconciliation rules.\n"
        )
        st2 = external_file.stat()
        os.utime(external_file, ns=(st2.st_atime_ns, st2.st_mtime_ns + 1_000_000))
        assert store.search("operating income") == []
        assert store.search("reconciliation") == []

        # 4. Flip back to active, verify searchable, then delete from disk
        external_file.write_text(
            "---\n"
            "type: term_mapping\n"
            "domain: finance\n"
            "status: active\n"
            "tables:\n"
            "  - finance.ledger\n"
            "---\n"
            "# Manual Finance Note\n\n"
            "Back online.\n"
        )
        st3 = external_file.stat()
        os.utime(external_file, ns=(st3.st_atime_ns, st3.st_mtime_ns + 1_000_000))
        assert len(store.search("Back online")) == 1

        external_file.unlink()
        assert store.search("Back online") == []

        # Verify zero SQLite/binary index files were written inside .sqlkeeper/
        non_md_files = [
            p for p in Path(store.root).rglob("*") if p.is_file() and p.suffix != ".md"
        ]
        assert non_md_files == []

    def test_trailing_table_segment_matching_boosts(self, store):
        store.save_active(
            "gotcha",
            "sales",
            "Order Summary Notes",
            "Summary rollup mentioning sales and orders repeatedly: orders, orders.",
            tables=["sales.order_summary"],
        )
        store.save_active(
            "gotcha",
            "billing",
            "Billing Orders",
            "Orders in the billing schema.",
            tables=["billing.orders"],
        )
        store.save_active(
            "column_semantic",
            "analytics",
            "Core Orders Fact",
            "Canonical orders fact table.",
            tables=["analytics.sales.orders"],
        )

        # Unqualified "orders" boosts both trailing-segment matches above order_summary
        unqual = store.search("orders")
        assert len(unqual) == 3
        assert unqual[-1].title == "Order Summary Notes"

        # Two-part "sales.orders" strongly boosts analytics.sales.orders #1
        two_part = store.search("sales.orders")
        assert two_part[0].title == "Core Orders Fact"

        # Exact three-part match ranks #1
        three_part = store.search("analytics.sales.orders")
        assert three_part[0].title == "Core Orders Fact"

    def test_special_characters_and_fts5_operators_are_safe(self, store):
        store.save_active(
            "gotcha",
            "commerce",
            "Foo-Bar Pipeline",
            'Handles "exact phrase" transforms for commerce.orders (NOT OR NEAR *).',
            tables=["commerce.orders"],
            aliases=["foo-bar"],
        )

        # None of these queries may raise sqlite3.OperationalError
        assert store.search("commerce.orders")[0].title == "Foo-Bar Pipeline"
        assert store.search('"exact phrase"')[0].title == "Foo-Bar Pipeline"
        assert store.search("foo-bar")[0].title == "Foo-Bar Pipeline"
        assert store.search("NOT OR *")[0].title == "Foo-Bar Pipeline"
        assert store.search("NEAR(foo, bar, 3)")[0].title == "Foo-Bar Pipeline"
        assert store.search("title:orders")[0].title == "Foo-Bar Pipeline"
        assert store.search('"unclosed quote foo')[0].title == "Foo-Bar Pipeline"
        assert store.search("orders*")[0].title == "Foo-Bar Pipeline"
        assert store.search("^orders")[0].title == "Foo-Bar Pipeline"
        assert store.search("*** --- ... \"\" () :") == []
        assert store.search('"""') == []

    def test_deprecate_then_delete_and_update_then_move_to_staging_evict_from_search(
        self, store
    ):
        p1 = Path(
            store.save_active(
                "term_mapping",
                "finance",
                "Temporary Metric",
                "Tracks quarterly bookings.",
                tables=["finance.bookings"],
                aliases=["QBK"],
            )
        )
        p2 = Path(
            store.save_active(
                "gotcha",
                "finance",
                "Movable Rule",
                "Tracks pipeline stage drift.",
                tables=["finance.pipeline"],
                aliases=["PIPE_DRIFT"],
            )
        )
        # Prime the index
        assert len(store.search("QBK")) == 1
        assert len(store.search("PIPE_DRIFT")) == 1

        # deprecate() followed by deletion before next search must evict completely
        store.deprecate("Temporary Metric")
        p1.unlink()
        assert store.search("QBK") == []
        assert store.search("Temporary Metric") == []

        # update_entry() followed by moving into _staging/ before next search must evict completely
        store.update_entry("Movable Rule", "Updated text before move.")
        staged_dest = store.staging_dir / p2.name
        p2.rename(staged_dest)
        assert store.search("PIPE_DRIFT") == []
        assert store.search("Movable Rule") == []

    def test_triple_dash_in_alias_preserves_frontmatter_and_guardrails(self, store):
        store.save_active(
            "gotcha",
            "finance",
            "Gross To Net Adjustment",
            "Always apply tenant filter.",
            tables=["finance.revenue"],
            aliases=["gross---net"],
            required_filters=["tenant_id"],
        )
        hits = store.search("gross---net")
        assert len(hits) == 1
        assert hits[0].aliases == ["gross---net"]
        assert hits[0].required_filters == ["tenant_id"]

        # Deprecated entry with '---' inside alias before status must stay excluded
        dep_file = store.domains_dir / "finance" / "2026-03-01_deprecated_dash.md"
        dep_file.write_text(
            "---\n"
            "type: gotcha\n"
            "domain: finance\n"
            "aliases:\n"
            "  - legacy---metric\n"
            "status: deprecated\n"
            "tables:\n"
            "  - finance.old_rev\n"
            "---\n"
            "# Deprecated Dash Entry\n\nDo not return this.\n"
        )
        assert store.search("legacy---metric") == []

    def test_quoted_phrases_do_not_match_across_distinct_metadata_values(self, store):
        store.save_active(
            "term_mapping",
            "growth",
            "Customer Metrics",
            "Customer lifecycle definitions.",
            tables=["sales.orders", "billing.invoices"],
            aliases=["new customers", "churn"],
            columns=["customer_name", "signup_date"],
        )

        # Phrases within a single alias still match
        assert len(store.search('"new customers"')) == 1
        # Cross-boundary phrases across distinct aliases/tables/columns must NOT match
        assert store.search('"customers churn"') == []
        assert store.search('"orders billing"') == []
        assert store.search('"name signup"') == []
        # Unquoted multi-word identifier phrases must also respect value boundaries,
        # while preserving OR semantics when another term matches.
        assert store.search("name_signup") == []
        assert len(store.search("name_signup orders")) == 1
        assert len(store.search("customer_name")) == 1

    def test_transient_read_failure_recovers_on_next_sync(self, store, monkeypatch):
        from sqlkeeper.knowledge import store as store_mod

        path = store.save_active(
            "gotcha",
            "ops",
            "Transient Entry",
            "Contains unique_transient_token.",
            tables=["ops.events"],
        )
        orig_parse = store_mod._parse_md
        failed_once = {"done": False}

        def flaky_parse(filepath: str, **kwargs):
            if filepath == str(Path(path).resolve()) and not failed_once["done"]:
                failed_once["done"] = True
                raise OSError("temporary I/O glitch")
            return orig_parse(filepath, **kwargs)

        monkeypatch.setattr(store_mod, "_parse_md", flaky_parse)
        # First search hits transient OSError
        assert store.search("unique_transient_token") == []
        # Next search retries and succeeds even though file mtime/size did not change
        recovered = store.search("unique_transient_token")
        assert len(recovered) == 1
        assert recovered[0].title == "Transient Entry"

    def test_strict_alias_validation_and_isolated_returned_entries(self, store):
        with pytest.raises(TypeError, match="aliases"):
            store.save_active(
                "term_mapping",
                "sales",
                "Bad Alias Type",
                "Body",
                aliases=[123],  # type: ignore[list-item]
            )
        with pytest.raises(TypeError, match="aliases"):
            store.propose(
                "term_mapping",
                "sales",
                "Bad Staged Alias Type",
                "Body",
                aliases={"k": "v"},  # type: ignore[arg-type]
            )

        store.save_active(
            "term_mapping",
            "sales",
            "Immutable Result Test",
            "Original body.",
            tables=["sales.orders"],
            aliases=["IMM"],
        )
        first = store.search("IMM")
        assert len(first) == 1
        first[0].metadata["aliases"] = ["MUTATED"]
        first[0].metadata["status"] = "deprecated"

        second = store.search("IMM")
        assert len(second) == 1
        assert second[0].aliases == ["IMM"]
        assert second[0].status == "active"

    def test_multiline_alias_with_indented_triple_dash_and_yaml_parse_retry(
        self, store, monkeypatch
    ):
        # Multiline alias containing an indented "---" line must preserve metadata & guardrails
        store.save_active(
            "gotcha",
            "finance",
            "Multiline Dash Alias",
            "Must keep required filters.",
            tables=["finance.ledger"],
            aliases=["gross\n---\nnet", "profit"],
            required_filters=["tenant_id"],
        )
        hits = store.search("Multiline Dash Alias")
        assert len(hits) == 1
        assert hits[0].aliases == ["gross\n---\nnet", "profit"]
        assert hits[0].required_filters == ["tenant_id"]

        # Deprecated entry with indented "---" in a YAML block scalar must NOT appear active
        dep_file = store.domains_dir / "finance" / "2026-03-02_dep_multiline.md"
        dep_file.write_text(
            "---\n"
            "type: gotcha\n"
            "domain: finance\n"
            "aliases:\n"
            "  - |\n"
            "    alpha\n"
            "    ---\n"
            "    beta_multiline_secret\n"
            "status: deprecated\n"
            "---\n"
            "# Deprecated Multiline\n\nHidden.\n"
        )
        assert store.search("beta_multiline_secret") == []

        # No synthetic sentinel token exists in the index (even stemmed plural)
        assert store.search('"net xsksep9q7zs profit"') == []
        assert store.search('"net profit"') == []

        # Simulated transient YAML parse error must not poison cache as active or permanently hide
        from sqlkeeper.knowledge import store as store_mod

        orig_load = store_mod.yaml.safe_load
        fail_once = {"done": False}

        def flaky_yaml_load(text):
            if "beta_multiline_secret" in text and not fail_once["done"]:
                fail_once["done"] = True
                raise store_mod.yaml.YAMLError("transient malformed read")
            return orig_load(text)

        monkeypatch.setattr(store_mod.yaml, "safe_load", flaky_yaml_load)
        dep_file.write_text(dep_file.read_text() + " ")
        assert store.search("beta_multiline_secret") == []
        # After recovery, still deprecated (never cached as active)
        assert store.search("beta_multiline_secret") == []

        # Truncated/unterminated, empty, and partial-delimiter ("-", "--") reads on a
        # deprecated entry must never cache it as active and must reread the intact file.
        orig_read_text = Path.read_text
        for truncated_payload in (
            "---\ntype: gotcha\naliases:\n  - beta_multiline_secret\n",
            "",
            "-",
            "--",
        ):
            # Force a fresh fingerprint BEFORE installing the flaky reader
            dep_file.write_text(orig_read_text(dep_file) + "\n")
            reads = {"count": 0}

            def flaky_read_text(
                self, *args, _payload=truncated_payload, _reads=reads, **kwargs
            ):
                if self.resolve() == dep_file.resolve():
                    _reads["count"] += 1
                    if _reads["count"] == 1:
                        return _payload
                return orig_read_text(self, *args, **kwargs)

            monkeypatch.setattr(Path, "read_text", flaky_read_text)
            assert store.search("dep_multiline") == []
            assert store.search("beta_multiline_secret") == []
            # Subsequent search rereads the intact deprecated file and still excludes it
            assert reads["count"] == 2
            monkeypatch.undo()
