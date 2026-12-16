"""Unit tests for KnowledgeBackend protocol and opt-in ATProto knowledge backend."""

from __future__ import annotations

import json
import urllib.parse
from pathlib import Path
from typing import Any
from unittest.mock import patch

import pytest
import yaml
from click.testing import CliRunner

from sqlkeeper.cli import cli
from sqlkeeper.config import AtprotoKnowledgeConfig, Config, load_config
from sqlkeeper.knowledge import (
    LEXICON_ID,
    AtprotoAuthError,
    AtprotoConfigError,
    AtprotoKnowledgeBackend,
    DidNotAllowedError,
    KnowledgeBackend,
    KnowledgeEntry,
    KnowledgeScope,
    KnowledgeStore,
    LocalMarkdownBackend,
    PublicDraftPublishError,
    PublicPublishConfirmationRequired,
    SyncableKnowledgeBackend,
    create_knowledge_backend,
)
from sqlkeeper.knowledge.atproto import (
    XrpcResponse,
    atproto_record_to_entry_parts,
    entry_to_atproto_record,
    is_public_pds,
    load_lexicon_schema,
    validate_lexicon_record,
    validate_pds_url,
)


class MockPdsServer:
    """In-memory mock ATProto PDS transport (zero network I/O)."""

    def __init__(
        self,
        *,
        valid_password: str = "app-pass-1234",
        handle_to_did: dict[str, str] | None = None,
        page_size: int = 100,
    ) -> None:
        self.valid_password = valid_password
        self.handle_to_did = handle_to_did or {
            "alice.example.org": "did:plc:alice123456",
            "bob.example.org": "did:plc:bob987654",
        }
        self.page_size = page_size
        # {(repo_did, collection): {rkey: {"uri": ..., "cid": ..., "value": ...}}}
        self.repos: dict[tuple[str, str], dict[str, dict[str, Any]]] = {}
        self.calls: list[tuple[str, str, dict[str, str], dict[str, Any] | None]] = []
        self._cid_counter = 0

    def seed_record(
        self,
        repo_did: str,
        rkey: str,
        value: dict[str, Any],
        *,
        collection: str = LEXICON_ID,
        uri_override: str | None = None,
    ) -> str:
        self._cid_counter += 1
        uri = uri_override or f"at://{repo_did}/{collection}/{rkey}"
        cid = f"bafyreimockcid{self._cid_counter:04d}"
        bucket = self.repos.setdefault((repo_did, collection), {})
        bucket[rkey] = {"uri": uri, "cid": cid, "value": value}
        return uri

    def transport(
        self,
        method: str,
        url: str,
        headers: dict[str, str],
        json_body: dict[str, Any] | None,
        timeout: float,
    ) -> XrpcResponse:
        self.calls.append((method, url, dict(headers), json_body))
        parsed = urllib.parse.urlsplit(url)
        qs = urllib.parse.parse_qs(parsed.query)

        if parsed.path.endswith("/xrpc/com.atproto.server.createSession"):
            assert json_body is not None
            identifier = json_body.get("identifier", "")
            password = json_body.get("password", "")
            if password != self.valid_password:
                return XrpcResponse(
                    401, {"error": "AuthenticationRequired", "message": "Invalid credentials"}
                )
            did = (
                identifier
                if identifier.startswith("did:")
                else self.handle_to_did.get(identifier, "did:plc:alice123456")
            )
            return XrpcResponse(
                200,
                {
                    "did": did,
                    "handle": identifier,
                    "accessJwt": "secret-access-jwt-token",
                    "refreshJwt": "secret-refresh-jwt-token",
                },
            )

        if parsed.path.endswith("/xrpc/com.atproto.repo.listRecords"):
            repo = qs.get("repo", [""])[0]
            collection = qs.get("collection", [""])[0]
            cursor = int(qs.get("cursor", ["0"])[0]) if "cursor" in qs else 0
            limit = min(int(qs.get("limit", ["100"])[0]), self.page_size)
            bucket = self.repos.get((repo, collection), {})
            items = [bucket[k] for k in sorted(bucket.keys())]
            page = items[cursor : cursor + limit]
            body: dict[str, Any] = {"records": page}
            if cursor + limit < len(items):
                body["cursor"] = str(cursor + limit)
            return XrpcResponse(200, body)

        if parsed.path.endswith("/xrpc/com.atproto.repo.putRecord"):
            if headers.get("Authorization") != "Bearer secret-access-jwt-token":
                return XrpcResponse(401, {"error": "AuthMissing", "message": "Missing bearer JWT"})
            assert json_body is not None
            repo = json_body["repo"]
            collection = json_body["collection"]
            rkey = json_body["rkey"]
            record = json_body["record"]
            uri = self.seed_record(repo, rkey, record, collection=collection)
            cid = self.repos[(repo, collection)][rkey]["cid"]
            return XrpcResponse(200, {"uri": uri, "cid": cid})

        if parsed.path.endswith("/xrpc/com.atproto.repo.deleteRecord"):
            if headers.get("Authorization") != "Bearer secret-access-jwt-token":
                return XrpcResponse(401, {"error": "AuthMissing", "message": "Missing bearer JWT"})
            assert json_body is not None
            repo = json_body["repo"]
            collection = json_body["collection"]
            rkey = json_body["rkey"]
            self.repos.get((repo, collection), {}).pop(rkey, None)
            return XrpcResponse(200, {})

        return XrpcResponse(404, {"error": "MethodNotImplemented", "message": parsed.path})


class TestKnowledgeBackendProtocol:
    def test_local_markdown_backend_conforms_to_protocol(self, tmp_path):
        store = LocalMarkdownBackend(str(tmp_path / "k"))
        assert isinstance(store, KnowledgeBackend)
        assert isinstance(store, KnowledgeStore)
        assert not isinstance(store, SyncableKnowledgeBackend)
        assert store.scope == KnowledgeScope(authority="local", space=None, visibility="private")
        store.close()

    def test_atproto_backend_conforms_to_protocols(self, tmp_path):
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did="did:plc:alice123456",
        )
        backend = AtprotoKnowledgeBackend(str(tmp_path / "k"), cfg)
        assert isinstance(backend, KnowledgeBackend)
        assert isinstance(backend, SyncableKnowledgeBackend)
        assert backend.scope == KnowledgeScope(
            authority="did:plc:alice123456", space=None, visibility="public"
        )
        backend.close()

    def test_factory_defaults_to_local_and_opts_in_to_atproto(self, tmp_path):
        local_cfg = Config(knowledge_dir=str(tmp_path / "local"))
        local_backend = create_knowledge_backend(local_cfg)
        assert isinstance(local_backend, LocalMarkdownBackend)
        local_backend.close()

        atproto_cfg = Config(
            knowledge_dir=str(tmp_path / "atp"),
            atproto=AtprotoKnowledgeConfig(
                enabled=True,
                pds_url="https://pds.example.org",
                did="did:plc:alice123456",
            ),
        )
        atp_backend = create_knowledge_backend(atproto_cfg)
        assert isinstance(atp_backend, AtprotoKnowledgeBackend)
        atp_backend.close()


class TestLexiconAndSerialization:
    def test_lexicon_schema_loads_and_matches_expected_structure(self):
        schema = load_lexicon_schema()
        assert schema["lexicon"] == 1
        assert schema["id"] == LEXICON_ID
        main_rec = schema["defs"]["main"]["record"]
        assert set(main_rec["required"]) == {
            "type",
            "domain",
            "title",
            "status",
            "body",
            "updatedAt",
        }
        props = main_rec["properties"]
        for expected_prop in (
            "type",
            "domain",
            "title",
            "tables",
            "aliases",
            "partition_by",
            "required_filters",
            "table_rules",
            "columns",
            "status",
            "confidence",
            "created",
            "validated",
            "deprecated",
            "space",
            "authority",
            "body",
            "contentHash",
            "updatedAt",
        ):
            assert expected_prop in props
        assert "tableRule" in schema["defs"]
        assert "columnList" in schema["defs"]
        assert "tableColumnCatalog" in schema["defs"]

    def test_roundtrip_single_table_entry_with_aliases_and_columns_list(self):
        entry = KnowledgeEntry(
            filepath="/tmp/k/domains/commerce/2026-03-01_orders.md",
            title="Orders Partition and GMV Definition",
            body="Always filter `commerce.orders` by `order_date` and `tenant_id`.",
            metadata={
                "type": "gotcha",
                "domain": "commerce",
                "tables": ["commerce.orders"],
                "aliases": ["GMV", "gross merchandise value"],
                "partition_by": ["order_date"],
                "required_filters": ["tenant_id"],
                "columns": ["order_id", "order_date", "tenant_id", "amount_cents"],
                "status": "active",
                "confidence": "high",
                "created": "2026-03-01",
                "validated": "2026-03-02",
            },
        )
        scope = KnowledgeScope(
            authority="did:plc:alice123456",
            space="space:data-platform",
            visibility="public",
        )
        record = entry_to_atproto_record(entry, scope=scope)
        assert validate_lexicon_record(record) == []
        assert record["$type"] == LEXICON_ID
        assert record["aliases"] == ["GMV", "gross merchandise value"]
        assert record["space"] == "space:data-platform"
        assert record["authority"] == "did:plc:alice123456"
        assert record["columns"] == {
            "$type": f"{LEXICON_ID}#columnList",
            "items": ["order_id", "order_date", "tenant_id", "amount_cents"],
        }
        assert len(record["contentHash"]) == 64

        fm, title, body = atproto_record_to_entry_parts(
            record, repo_did="did:plc:alice123456", rkey="commerce--orders"
        )
        assert title == entry.title
        assert body == entry.body
        assert fm["type"] == "gotcha"
        assert fm["domain"] == "commerce"
        assert fm["tables"] == ["commerce.orders"]
        assert fm["aliases"] == ["GMV", "gross merchandise value"]
        assert fm["partition_by"] == ["order_date"]
        assert fm["required_filters"] == ["tenant_id"]
        assert fm["columns"] == ["order_id", "order_date", "tenant_id", "amount_cents"]
        assert fm["space"] == "space:data-platform"
        assert fm["authority"] == "did:plc:alice123456"
        assert fm["atproto_uri"] == f"at://did:plc:alice123456/{LEXICON_ID}/commerce--orders"

    def test_roundtrip_domain_catalog_with_table_rules_and_column_catalog(self):
        entry = KnowledgeEntry(
            filepath="/tmp/k/domains/sales/sales.md",
            title="Sales Domain Catalog",
            body="Core sales tables and guardrails.",
            metadata={
                "type": "domain_catalog",
                "domain": "sales",
                "tables": ["sales.orders", "sales.line_items"],
                "table_rules": {
                    "sales.orders": {
                        "partition_by": ["order_date"],
                        "required_filters": ["org_id"],
                    },
                    "sales.line_items": {
                        "partition_by": ["created_date"],
                    },
                },
                "columns": {
                    "sales.orders": ["order_id", "order_date", "org_id"],
                    "sales.line_items": ["line_id", "order_id", "created_date"],
                },
                "status": "active",
                "confidence": "high",
                "created": "2026-03-01",
            },
        )
        scope = KnowledgeScope(authority="did:plc:alice123456")
        record = entry_to_atproto_record(entry, scope=scope)
        assert validate_lexicon_record(record) == []
        assert record["columns"]["$type"] == f"{LEXICON_ID}#tableColumnCatalog"
        assert len(record["table_rules"]) == 2

        fm, _, _ = atproto_record_to_entry_parts(
            record, repo_did="did:plc:alice123456", rkey="sales--catalog"
        )
        assert fm["table_rules"] == entry.metadata["table_rules"]
        assert fm["columns"] == entry.metadata["columns"]

    def test_validate_lexicon_record_rejects_invalid_payloads(self):
        assert validate_lexicon_record("not-a-dict")
        errors = validate_lexicon_record(
            {
                "$type": "wrong.collection",
                "type": "bogus_type",
                "domain": "../../etc",
                "title": "Line1\nLine2",
                "status": "unknown",
                "body": "ok\x00bad",
                "updatedAt": "",
            }
        )
        assert len(errors) >= 6


class TestAtprotoPushPullSync:
    def test_push_idempotent_update_and_prune_with_mocked_xrpc(self, tmp_path):
        pds = MockPdsServer()
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did="did:plc:alice123456",
            handle="alice.example.org",
            app_password="app-pass-1234",
        )
        backend = AtprotoKnowledgeBackend(str(tmp_path / "k"), cfg, transport=pds.transport)
        filepath = backend.save_active(
            "gotcha",
            "commerce",
            "Orders Partition Rule",
            "Filter orders by order_date.",
            tables=["commerce.orders"],
            aliases=["GMV"],
            partition_by=["order_date"],
        )

        # 1. First push creates record and warns about public PDS
        report1 = backend.push()
        assert len(report1.pushed) == 1
        assert report1.pushed[0].action == "created"
        assert any("public ATProto PDS" in w for w in report1.warnings)
        rkey = report1.pushed[0].rkey
        assert ("did:plc:alice123456", LEXICON_ID) in pds.repos
        assert rkey in pds.repos[("did:plc:alice123456", LEXICON_ID)]

        # Verify no secrets persisted in sync state file
        state_text = backend.sync_state_path.read_text(encoding="utf-8")
        assert "app-pass-1234" not in state_text
        assert "secret-access-jwt-token" not in state_text
        assert "secret-refresh-jwt-token" not in state_text

        # 2. Second push with no edits is a no-op (unchanged, zero putRecord calls)
        pds.calls.clear()
        report2 = backend.push()
        assert report2.pushed == []
        assert any(item.action == "unchanged" for item in report2.skipped)
        assert not any("putRecord" in url for _, url, _, _ in pds.calls)

        # 3. Updating entry pushes updated record under the same rkey
        backend.update_entry("Orders Partition Rule", "Filter by order_date and tenant_id.")
        report3 = backend.push()
        assert len(report3.pushed) == 1
        assert report3.pushed[0].action == "updated"
        assert report3.pushed[0].rkey == rkey

        # 4. Deleting local file and pushing with prune_remote deletes remote record
        Path(filepath).unlink()
        report4 = backend.push(prune_remote=True)
        assert len(report4.deleted) == 1
        assert report4.deleted[0].action == "deleted"
        assert rkey not in pds.repos[("did:plc:alice123456", LEXICON_ID)]
        backend.close()

    def test_pull_paginates_materializes_cache_and_prunes_remote_deletes(self, tmp_path):
        # Force small page size to exercise cursor pagination
        pds = MockPdsServer(page_size=1)
        bob_did = "did:plc:bob987654"
        for idx in range(3):
            pds.seed_record(
                bob_did,
                f"billing--entry-{idx}",
                {
                    "$type": LEXICON_ID,
                    "type": "term_mapping",
                    "domain": "billing",
                    "title": f"Billing Metric {idx}",
                    "tables": [f"billing.metric_{idx}"],
                    "aliases": [f"MRR_{idx}"],
                    "status": "active",
                    "confidence": "high",
                    "body": f"Definition for metric {idx}.",
                    "updatedAt": "2026-03-01T00:00:00Z",
                },
            )

        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            allowed_dids=[bob_did],
        )
        backend = AtprotoKnowledgeBackend(str(tmp_path / "k"), cfg, transport=pds.transport)

        # Dry run previews without writing files
        dry_report = backend.pull(dry_run=True)
        assert len(dry_report.pulled) == 3
        assert all(item.action == "dry_run_create" for item in dry_report.pulled)
        assert not backend.remotes_dir.exists()

        # Real pull caches all 3 across paginated requests
        pds.calls.clear()
        pull_report = backend.pull()
        assert len(pull_report.pulled) == 3
        assert all(item.action == "created" for item in pull_report.pulled)
        list_calls = [c for c in pds.calls if "listRecords" in c[1]]
        assert len(list_calls) == 3

        # Re-pull with no changes marks all unchanged
        pull_again = backend.pull()
        assert pull_again.pulled == []
        assert len([s for s in pull_again.skipped if s.action == "unchanged"]) == 3

        # Remote deletion prunes local cached file
        del pds.repos[(bob_did, LEXICON_ID)]["billing--entry-1"]
        prune_report = backend.pull()
        assert len(prune_report.deleted) == 1
        assert prune_report.deleted[0].rkey == "billing--entry-1"
        assert len(backend.get(domain="billing")) == 2
        backend.close()

    def test_sync_pulls_teammate_and_pushes_local_without_repushing_remotes(self, tmp_path):
        pds = MockPdsServer()
        alice_did = "did:plc:alice123456"
        bob_did = "did:plc:bob987654"
        pds.seed_record(
            bob_did,
            "growth--funnel",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "growth",
                "title": "Signup Funnel Caveat",
                "tables": ["growth.signups"],
                "partition_by": ["signup_date"],
                "status": "active",
                "body": "Always filter growth.signups by signup_date.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )

        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice_did,
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=[alice_did, bob_did],
        )
        backend = AtprotoKnowledgeBackend(str(tmp_path / "k"), cfg, transport=pds.transport)
        backend.save_active(
            "term_mapping",
            "finance",
            "Net Revenue",
            "Gross revenue minus refunds.",
            tables=["finance.invoices"],
            aliases=["ARR"],
        )

        report = backend.sync()
        assert report.operation == "sync"
        assert len(report.pulled) == 1
        assert len(report.pushed) == 1
        # Bob's pulled record MUST NOT be re-pushed to Alice's repo
        alice_records = pds.repos.get((alice_did, LEXICON_ID), {})
        assert len(alice_records) == 1
        assert next(iter(alice_records.values()))["value"]["title"] == "Net Revenue"

        # Second sync is completely idempotent (no duplicate cache of Alice's own pushed entry)
        report2 = backend.sync()
        assert report2.pulled == []
        assert report2.pushed == []
        assert len(backend.get()) == 2
        backend.close()

    def test_pull_protects_unpushed_local_modifications_on_conflict(self, tmp_path):
        pds = MockPdsServer()
        alice_did = "did:plc:alice123456"
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice_did,
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=[alice_did],
        )
        backend = AtprotoKnowledgeBackend(str(tmp_path / "k"), cfg, transport=pds.transport)
        backend.save_active("gotcha", "sales", "Conflict Entry", "Version 1", tables=["sales.a"])
        push_report = backend.push()
        rkey = push_report.pushed[0].rkey

        # Modify remotely AND modify locally without pushing
        remote_rec = dict(pds.repos[(alice_did, LEXICON_ID)][rkey]["value"])
        remote_rec["body"] = "Version 2 from remote"
        pds.seed_record(alice_did, rkey, remote_rec)

        backend.update_entry("Conflict Entry", "Version 2 from local")

        pull_report = backend.pull()
        assert pull_report.pulled == []
        assert any("conflict" in s.reason.lower() for s in pull_report.skipped)
        assert any("unpushed modifications" in w for w in pull_report.warnings)
        # Local version preserved
        entries = backend.get(topic="Conflict Entry")
        assert len(entries) == 1
        assert "Version 2 from local" in entries[0].body
        backend.close()


class TestOfflineCacheBehavior:
    def test_search_and_sqlkeeper_check_work_completely_offline_after_pull(self, tmp_path):
        pds = MockPdsServer()
        team_did = "did:plc:teamdata0001"
        pds.seed_record(
            team_did,
            "commerce--orders-rule",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "commerce",
                "title": "Orders Partition and Tenant Guardrail",
                "tables": ["commerce.orders"],
                "aliases": ["GMV", "gross merchandise value"],
                "partition_by": ["order_date"],
                "required_filters": ["tenant_id"],
                "status": "active",
                "confidence": "high",
                "body": "Filter commerce.orders by order_date and tenant_id.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        pds.seed_record(
            team_did,
            "commerce--deprecated-rule",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "commerce",
                "title": "Deprecated Orders Rule",
                "tables": ["commerce.legacy_orders"],
                "partition_by": ["legacy_date"],
                "status": "deprecated",
                "body": "No longer active.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )

        kdir = tmp_path / ".sqlkeeper"
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            allowed_dids=[team_did],
        )
        backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        pull_report = backend.pull()
        assert len(pull_report.pulled) == 2
        backend.close()

        # Now prove ZERO network calls happen on search, guardrails, and `sqlkeeper check`
        def _forbid_network(*args, **kwargs):
            raise AssertionError("Network call must never occur during offline reads or check")

        offline_backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=_forbid_network)
        hits = offline_backend.search("GMV")
        assert len(hits) == 1
        assert hits[0].title == "Orders Partition and Tenant Guardrail"
        assert hits[0].authority == team_did
        assert "commerce.orders" in offline_backend.get_known_tables()
        assert "commerce.legacy_orders" not in offline_backend.get_known_tables()
        rules = offline_backend.get_table_rules()
        assert any(
            r.table == "commerce.orders"
            and "order_date" in r.partition_by
            and "tenant_id" in r.required_filters
            for r in rules
        )
        offline_backend.close()

        # Verify `sqlkeeper check` CLI enforces pulled remote rules offline
        cfg_file = tmp_path / "sqlkeeper.yaml"
        cfg_file.write_text(
            yaml.safe_dump({"dialect": "postgres", "knowledge_dir": str(kdir)})
        )
        runner = CliRunner()
        res = runner.invoke(
            cli,
            [
                "--config",
                str(cfg_file),
                "check",
                "SELECT * FROM commerce.orders",
                "--strict",
                "--json",
            ],
        )
        assert res.exit_code == 1
        payload = json.loads(res.output)
        assert payload["ok"] is False
        assert any("order_date" in w for w in payload["warnings"])
        assert any("tenant_id" in w for w in payload["warnings"])


class TestSecurityAllowlistsAndPublicPdsGuards:
    @pytest.mark.parametrize(
        "bad_url",
        [
            "file:///etc/passwd",
            "ftp://pds.example.org",
            "javascript:alert(1)",
            "data:application/json,{}",
            "https://user:pass@pds.example.org",
            "https://pds.example.org?foo=bar",
            "https://pds.example.org#frag",
            "not-a-url",
            "",
        ],
    )
    def test_validate_pds_url_rejects_unsafe_schemes_and_forms(self, bad_url):
        with pytest.raises(AtprotoConfigError):
            validate_pds_url(bad_url)

    def test_custom_self_hosted_and_loopback_pds_urls_accepted(self):
        assert validate_pds_url("https://pds.example.org/") == "https://pds.example.org"
        assert validate_pds_url("http://localhost:2583/") == "http://localhost:2583"

    def test_plain_http_refused_for_remote_non_loopback_auth(self, tmp_path):
        pds = MockPdsServer()
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="http://pds.remote.example.org",
            did="did:plc:alice123456",
            handle="alice.example.org",
            app_password="app-pass-1234",
        )
        backend = AtprotoKnowledgeBackend(str(tmp_path / "k"), cfg, transport=pds.transport)
        backend.save_active("gotcha", "sales", "Test", "Body", tables=["sales.t"])
        with pytest.raises(AtprotoAuthError, match="plain HTTP"):
            backend.push()
        assert pds.calls == []
        backend.close()

    def test_did_allowlist_enforced_strictly_on_pull(self, tmp_path):
        pds = MockPdsServer()
        allowed_did = "did:plc:trusted111"
        evil_did = "did:plc:untrusted999"
        pds.seed_record(
            evil_did,
            "sales--evil",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Untrusted Rule",
                "status": "active",
                "body": "Injected.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            allowed_dids=[allowed_did],
        )
        backend = AtprotoKnowledgeBackend(str(tmp_path / "k"), cfg, transport=pds.transport)

        # Explicitly requesting a non-allowlisted DID fails before any network call
        with pytest.raises(DidNotAllowedError):
            backend.pull(dids=[evil_did])
        assert pds.calls == []

        # Even if a compromised PDS returns a record with another DID in its AT-URI or authority, it is skipped
        pds.seed_record(
            allowed_did,
            "spoofed-uri",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Spoofed URI",
                "status": "active",
                "body": "Bad.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
            uri_override=f"at://{evil_did}/{LEXICON_ID}/spoofed-uri",
        )
        pds.seed_record(
            allowed_did,
            "spoofed-authority",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Spoofed Authority",
                "authority": evil_did,
                "status": "active",
                "body": "Bad.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        report = backend.pull()
        assert report.pulled == []
        assert len(report.skipped) == 2
        assert backend.get() == []
        backend.close()

    @pytest.mark.parametrize(
        "pds_url",
        [
            "https://bsky.social",
            "https://mushroom.us-east.host.bsky.network",
            "https://pds.example.org",
        ],
    )
    def test_public_pds_warning_confirmation_and_staging_draft_refusal(self, tmp_path, pds_url):
        pds = MockPdsServer()
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url=pds_url,
            did="did:plc:alice123456",
            handle="alice.example.org",
            app_password="app-pass-1234",
        )
        backend = AtprotoKnowledgeBackend(str(tmp_path / "k"), cfg, transport=pds.transport)
        backend.save_active("gotcha", "sales", "Public Rule", "OK to publish.", tables=["sales.t"])
        backend.propose("gotcha", "sales", "Private Draft", "NEVER publish!", tables=["sales.secret"])

        # 1. Refuses include_staged=True on public PDS
        with pytest.raises(PublicDraftPublishError):
            backend.push(include_staged=True)

        # 2. Requires confirmation when allow_public=False (non-dry-run)
        with pytest.raises(PublicPublishConfirmationRequired):
            backend.push(allow_public=False)
        assert pds.calls == []

        # 3. Dry run warns clearly and makes zero network calls
        dry = backend.push(dry_run=True, allow_public=False)
        assert any("public ATProto PDS" in w for w in dry.warnings)
        assert len(dry.pushed) == 1
        assert dry.pushed[0].title == "Public Rule"
        assert pds.calls == []

        # 4. Normal push emits public warning, pushes active entry only, and excludes _staging/ draft
        report = backend.push(allow_public=True)
        assert any("public ATProto PDS" in w for w in report.warnings)
        assert len(report.pushed) == 1
        assert report.pushed[0].title == "Public Rule"
        assert any("Private Draft" == s.title and s.action == "skipped" for s in report.skipped)
        pushed_titles = [
            rec["value"]["title"] for rec in pds.repos[("did:plc:alice123456", LEXICON_ID)].values()
        ]
        assert pushed_titles == ["Public Rule"]
        backend.close()

    def test_untrusted_remote_records_sanitized_and_traversal_rejected(self, tmp_path):
        pds = MockPdsServer()
        did = "did:plc:remote0001"
        bad_records = [
            ("bad-domain-dotdot", {"type": "gotcha", "domain": "../../etc", "title": "T", "status": "active", "body": "B", "updatedAt": "2026-03-01T00:00:00Z"}),
            ("bad-domain-slash", {"type": "gotcha", "domain": "foo/bar", "title": "T", "status": "active", "body": "B", "updatedAt": "2026-03-01T00:00:00Z"}),
            ("bad-domain-staging", {"type": "gotcha", "domain": "_staging", "title": "T", "status": "active", "body": "B", "updatedAt": "2026-03-01T00:00:00Z"}),
            ("bad-type", {"type": "drop_table", "domain": "sales", "title": "T", "status": "active", "body": "B", "updatedAt": "2026-03-01T00:00:00Z"}),
            ("bad-title-newline", {"type": "gotcha", "domain": "sales", "title": "Bad\n---\nInjected", "status": "active", "body": "B", "updatedAt": "2026-03-01T00:00:00Z"}),
            ("bad-staged-public", {"type": "gotcha", "domain": "sales", "title": "Draft", "status": "staged", "body": "B", "updatedAt": "2026-03-01T00:00:00Z"}),
            ("bad-oversized", {"type": "gotcha", "domain": "sales", "title": "Huge", "status": "active", "body": "x" * 100_005, "updatedAt": "2026-03-01T00:00:00Z"}),
        ]
        for rkey, rec in bad_records:
            pds.seed_record(did, rkey, {"$type": LEXICON_ID, **rec})
        # Also seed a malicious rkey with traversal via uri_override
        pds.seed_record(
            did,
            "traversal",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Traversal",
                "status": "active",
                "body": "B",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
            uri_override=f"at://{did}/{LEXICON_ID}/..",
        )

        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            allowed_dids=[did],
        )
        backend = AtprotoKnowledgeBackend(str(tmp_path / "k"), cfg, transport=pds.transport)
        report = backend.pull()
        assert report.pulled == []
        assert len(report.skipped) == len(bad_records) + 1
        assert not backend.remotes_dir.exists()
        backend.close()

    def test_symlinked_remotes_directory_is_rejected(self, tmp_path):
        pds = MockPdsServer()
        did = "did:plc:remote0002"
        pds.seed_record(
            did,
            "sales--ok",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Safe Title",
                "status": "active",
                "body": "Safe body.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        kdir = tmp_path / "k"
        kdir.mkdir()
        outside = tmp_path / "outside"
        outside.mkdir()
        (kdir / "remotes").symlink_to(outside)

        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            allowed_dids=[did],
        )
        backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        with pytest.raises(ValueError, match="symlink"):
            backend.pull()
        assert list(outside.iterdir()) == []
        backend.close()


class TestScopeAndSpacesPartitioning:
    def test_bsky_social_always_public_even_with_private_space_scope(self):
        private_space = KnowledgeScope(
            authority="did:plc:alice123456",
            space="space:team-private",
            visibility="private",
        )
        assert is_public_pds("https://bsky.social", scope=private_space) is True
        assert (
            is_public_pds("https://shiitake.us-east.host.bsky.network", scope=private_space)
            is True
        )
        assert is_public_pds("https://pds.internal.corp", scope=private_space) is False
        assert (
            is_public_pds(
                "https://pds.internal.corp",
                scope=KnowledgeScope(authority="did:plc:alice123456", visibility="public"),
            )
            is True
        )

    def test_space_filtering_separates_team_and_personal_spaces(self, tmp_path):
        pds = MockPdsServer()
        did = "did:plc:alice123456"
        pds.seed_record(
            did,
            "team-a--orders",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "commerce",
                "title": "Team A Orders",
                "space": "space:team-a",
                "status": "active",
                "body": "Scoped to Team A.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        pds.seed_record(
            did,
            "team-b--orders",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "commerce",
                "title": "Team B Orders",
                "space": "space:team-b",
                "status": "active",
                "body": "Scoped to Team B.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )

        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.internal.example",
            did=did,
            allowed_dids=[did],
            space="space:team-a",
            visibility="private",
        )
        backend = AtprotoKnowledgeBackend(str(tmp_path / "k"), cfg, transport=pds.transport)
        report = backend.pull()
        assert len(report.pulled) == 1
        assert report.pulled[0].title == "Team A Orders"
        assert report.pulled[0].space == "space:team-a"
        assert "spaces/" in report.pulled[0].filepath
        assert any(s.title == "Team B Orders" and s.action == "skipped" for s in report.skipped)

        entries = backend.get()
        assert len(entries) == 1
        assert entries[0].space == "space:team-a"
        backend.close()


class TestAtprotoConfigAndCli:
    def test_config_disabled_by_default_and_loads_yaml_and_env(self, tmp_path, monkeypatch):
        default_cfg = Config(repo_root=str(tmp_path))
        assert default_cfg.effective_knowledge_backend == "local"
        assert default_cfg.atproto.enabled is False

        cfg_file = tmp_path / "sqlkeeper.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "dialect": "postgres",
                    "atproto": {
                        "pds_url": "https://pds.example.org",
                        "did": "did:plc:alice123456",
                        "handle": "alice.example.org",
                        "allowed_dids": ["did:plc:alice123456", "did:plc:bob987654"],
                        "space": "space:analytics",
                    },
                }
            )
        )
        monkeypatch.setenv("SQLKEEPER_ATPROTO_APP_PASSWORD", "env-only-secret")
        loaded = load_config(str(cfg_file))
        assert loaded.effective_knowledge_backend == "atproto"
        assert loaded.atproto.enabled is True
        assert loaded.atproto.pds_url == "https://pds.example.org"
        assert loaded.atproto.allowed_dids == ["did:plc:alice123456", "did:plc:bob987654"]
        assert loaded.atproto.space == "space:analytics"
        assert loaded.atproto.app_password == "env-only-secret"
        assert "env-only-secret" not in repr(loaded)

    def test_config_rejects_literal_app_password_and_tokens_in_yaml(self, tmp_path):
        cfg_file = tmp_path / "bad_pw.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "atproto": {
                        "pds_url": "https://pds.example.org",
                        "app_password": "hardcoded-password",
                    }
                }
            )
        )
        with pytest.raises(ValueError, match="Do not store ATProto app_password"):
            load_config(str(cfg_file))

        cfg_tok = tmp_path / "bad_tok.yaml"
        cfg_tok.write_text(
            yaml.safe_dump(
                {
                    "atproto": {
                        "pds_url": "https://pds.example.org",
                        "access_token": "jwt-123",
                    }
                }
            )
        )
        with pytest.raises(ValueError, match="session token"):
            load_config(str(cfg_tok))

    def test_config_supports_knowledge_backend_block_env_vars_and_placeholder(
        self, tmp_path, monkeypatch
    ):
        cfg_file = tmp_path / "kb_block.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "knowledge_backend": {
                        "type": "atproto",
                        "pds_url": "https://pds.example.org",
                        "app_password": "${MY_CUSTOM_ATPROTO_PW}",
                    }
                }
            )
        )
        monkeypatch.setenv("MY_CUSTOM_ATPROTO_PW", "from-placeholder")
        monkeypatch.setenv("SQLKEEPER_ATPROTO_DID", "did:plc:envdid123")
        monkeypatch.setenv("SQLKEEPER_ATPROTO_ALLOWED_DIDS", "did:plc:envdid123,did:plc:peer456")
        monkeypatch.setenv("SQLKEEPER_ATPROTO_SPACE", "space:env-space")

        loaded = load_config(str(cfg_file))
        assert loaded.effective_knowledge_backend == "atproto"
        assert loaded.atproto.app_password == "from-placeholder"
        assert loaded.atproto.did == "did:plc:envdid123"
        assert loaded.atproto.allowed_dids == ["did:plc:envdid123", "did:plc:peer456"]
        assert loaded.atproto.space == "space:env-space"

    def test_staged_entry_inside_domains_refused_on_public_pds(self, tmp_path):
        pds = MockPdsServer()
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://bsky.social",
            did="did:plc:alice123456",
            handle="alice.example.org",
            app_password="app-pass-1234",
        )
        backend = AtprotoKnowledgeBackend(str(tmp_path / "k"), cfg, transport=pds.transport)
        staged_in_domains = backend.root / "domains" / "sales" / "2026-03-01_draft.md"
        staged_in_domains.parent.mkdir(parents=True, exist_ok=True)
        staged_in_domains.write_text(
            "---\ntype: gotcha\ndomain: sales\nstatus: staged\n---\n# Secret Draft\n\nBody.\n",
            encoding="utf-8",
        )
        with pytest.raises(PublicDraftPublishError):
            backend.push(allow_public=True)
        backend.close()

    def test_cli_push_pull_sync_and_dry_run(self, tmp_path, monkeypatch):
        pds = MockPdsServer()
        alice_did = "did:plc:alice123456"
        bob_did = "did:plc:bob987654"
        pds.seed_record(
            bob_did,
            "sales--remote-rule",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Remote Sales Rule",
                "tables": ["sales.orders"],
                "partition_by": ["order_date"],
                "status": "active",
                "body": "Filter by order_date.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )

        kdir = tmp_path / ".sqlkeeper"
        store = KnowledgeStore(str(kdir))
        store.save_active(
            "term_mapping",
            "commerce",
            "Local Revenue Metric",
            "Net revenue definition.",
            tables=["commerce.revenue"],
        )
        store.close()

        cfg_file = tmp_path / "sqlkeeper.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "dialect": "postgres",
                    "knowledge_dir": str(kdir),
                    "atproto": {
                        "pds_url": "https://bsky.social",
                        "did": alice_did,
                        "handle": "alice.example.org",
                        "allowed_dids": [alice_did, bob_did],
                    },
                }
            )
        )
        monkeypatch.setenv("SQLKEEPER_ATPROTO_APP_PASSWORD", "app-pass-1234")

        runner = CliRunner()

        with patch("sqlkeeper.knowledge.atproto.urllib_xrpc_transport", side_effect=pds.transport):
            # 1. push without --yes on public PDS fails with warning
            res_blocked = runner.invoke(cli, ["--config", str(cfg_file), "knowledge", "push"])
            assert res_blocked.exit_code == 1
            assert "public ATProto PDS" in res_blocked.output

            # 2. push --dry-run succeeds with warning and makes zero network calls
            res_dry = runner.invoke(
                cli, ["--config", str(cfg_file), "knowledge", "push", "--dry-run", "--json"]
            )
            assert res_dry.exit_code == 0, res_dry.output
            dry_payload = json.loads(res_dry.output)
            assert dry_payload["dry_run"] is True
            assert len(dry_payload["pushed"]) == 1
            assert dry_payload["warnings"]
            assert pds.calls == []

            # 3. push --yes publishes to PDS
            res_push = runner.invoke(
                cli, ["--config", str(cfg_file), "knowledge", "push", "--yes", "--json"]
            )
            assert res_push.exit_code == 0, res_push.output
            push_payload = json.loads(res_push.output)
            assert len(push_payload["pushed"]) == 1
            assert push_payload["pushed"][0]["action"] == "created"

            # 4. pull caches remote entry
            res_pull = runner.invoke(
                cli, ["--config", str(cfg_file), "knowledge", "pull", "--json"]
            )
            assert res_pull.exit_code == 0, res_pull.output
            pull_payload = json.loads(res_pull.output)
            assert len(pull_payload["pulled"]) == 1
            assert pull_payload["pulled"][0]["title"] == "Remote Sales Rule"

            # 5. sync --pull-only and --push-only work cleanly
            res_sync = runner.invoke(
                cli, ["--config", str(cfg_file), "knowledge", "sync", "--yes", "--json"]
            )
            assert res_sync.exit_code == 0, res_sync.output
            sync_payload = json.loads(res_sync.output)
            assert sync_payload["operation"] == "sync"
            assert sync_payload["pulled"] == []
            assert sync_payload["pushed"] == []
