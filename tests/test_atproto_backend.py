"""Unit tests for KnowledgeBackend protocol and opt-in ATProto knowledge backend."""

from __future__ import annotations

import asyncio
import http.server
import json
import threading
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
    AtprotoTransportError,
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
    AtprotoXrpcClient,
    XrpcResponse,
    atproto_record_to_entry_parts,
    derive_rkey,
    entry_to_atproto_record,
    is_public_pds,
    load_lexicon_schema,
    urllib_xrpc_transport,
    validate_cid,
    validate_lexicon_record,
    validate_pds_url,
)
from sqlkeeper.mcp_server import create_server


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
            existing = self.repos.get((repo, collection), {}).get(rkey)
            if "swapRecord" in json_body:
                swap_record = json_body["swapRecord"]
                existing_cid = existing["cid"] if existing else None
                if existing_cid != swap_record:
                    return XrpcResponse(
                        400,
                        {
                            "error": "InvalidSwap",
                            "message": f"Record CID mismatch (expected {swap_record}, actual {existing_cid})",
                        },
                    )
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
            existing = self.repos.get((repo, collection), {}).get(rkey)
            if "swapRecord" in json_body:
                swap_record = json_body["swapRecord"]
                existing_cid = existing["cid"] if existing else None
                if existing_cid != swap_record:
                    return XrpcResponse(
                        400,
                        {
                            "error": "InvalidSwap",
                            "message": f"Record CID mismatch (expected {swap_record}, actual {existing_cid})",
                        },
                    )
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
            "restrictedColumns",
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
        assert "restrictedColumns" in schema["defs"]["tableRule"]["properties"]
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
        report1 = backend.push(allow_public=True)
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
        report2 = backend.push(allow_public=True)
        assert report2.pushed == []
        assert any(item.action == "unchanged" for item in report2.skipped)
        assert not any("putRecord" in url for _, url, _, _ in pds.calls)

        # 3. Updating entry pushes updated record under the same rkey with swapRecord
        backend.update_entry("Orders Partition Rule", "Filter by order_date and tenant_id.")
        report3 = backend.push(allow_public=True)
        assert len(report3.pushed) == 1
        assert report3.pushed[0].action == "updated"
        assert report3.pushed[0].rkey == rkey

        # 4. Deleting local file and pushing with prune_remote deletes remote record
        Path(filepath).unlink()
        report4 = backend.push(allow_public=True, prune_remote=True)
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

        report = backend.sync(allow_public=True)
        assert report.operation == "sync"
        assert len(report.pulled) == 1
        assert len(report.pushed) == 1
        # Bob's pulled record MUST NOT be re-pushed to Alice's repo
        alice_records = pds.repos.get((alice_did, LEXICON_ID), {})
        assert len(alice_records) == 1
        assert next(iter(alice_records.values()))["value"]["title"] == "Net Revenue"

        # Second sync is completely idempotent (no duplicate cache of Alice's own pushed entry)
        report2 = backend.sync(allow_public=True)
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
        push_report = backend.push(allow_public=True)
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

        # Verify `sqlkeeper check` CLI enforces pulled remote rules offline when ATProto is enabled
        cfg_file = tmp_path / "sqlkeeper.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "dialect": "postgres",
                    "knowledge_dir": str(kdir),
                    "atproto": {
                        "enabled": True,
                        "pds_url": "https://pds.example.org",
                        "allowed_dids": [team_did],
                    },
                }
            )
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
            backend.push(allow_public=True)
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
        # Standard ATProto repositories are ALWAYS public even on custom PDS hosts
        # with visibility="private" and space metadata until private ATProto Spaces exist
        assert is_public_pds("https://pds.internal.corp", scope=private_space) is True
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


class TestRound1ReviewRegressions:
    """Regression tests covering all 10 Codex round-1 review findings."""

    # --- Finding 1: Public publishing confirmation cannot be bypassed ---

    def test_finding1_direct_push_and_custom_private_space_require_confirmation(
        self, tmp_path, monkeypatch
    ):
        pds = MockPdsServer()
        # 1a. Direct backend.push() on bsky.social without allow_public=True is refused
        cfg_bsky = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://bsky.social",
            did="did:plc:alice123456",
            handle="alice.example.org",
            app_password="app-pass-1234",
        )
        backend_bsky = AtprotoKnowledgeBackend(
            str(tmp_path / "k_bsky"), cfg_bsky, transport=pds.transport
        )
        backend_bsky.save_active("gotcha", "sales", "Public Rule", "Body", tables=["sales.t"])
        with pytest.raises(PublicPublishConfirmationRequired):
            backend_bsky.push()
        assert pds.calls == []
        # Dry run succeeds without allow_public and warns that real push requires confirmation
        dry = backend_bsky.push(dry_run=True)
        assert len(dry.pushed) == 1
        assert any("requires explicit confirmation" in w for w in dry.warnings)
        assert pds.calls == []
        backend_bsky.close()

        # 1b. Custom PDS with visibility="private" and space="team" STILL requires confirmation
        cfg_custom = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.internal.corp",
            did="did:plc:alice123456",
            handle="alice.example.org",
            app_password="app-pass-1234",
            visibility="private",
            space="team",
        )
        k_custom = tmp_path / "k_custom"
        backend_custom = AtprotoKnowledgeBackend(
            str(k_custom), cfg_custom, transport=pds.transport
        )
        backend_custom.save_active("gotcha", "sales", "Team Rule", "Body", tables=["sales.t"])
        with pytest.raises(PublicPublishConfirmationRequired):
            backend_custom.push()
        with pytest.raises(PublicDraftPublishError):
            backend_custom.push(allow_public=True, include_staged=True)
        with pytest.raises(PublicPublishConfirmationRequired):
            backend_custom.sync()
        assert pds.calls == []
        backend_custom.close()

        # 1c. CLI push on custom PDS with visibility=private and space=team also requires --yes
        cfg_file = tmp_path / "custom.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "knowledge_dir": str(k_custom),
                    "atproto": {
                        "pds_url": "https://pds.internal.corp",
                        "did": "did:plc:alice123456",
                        "handle": "alice.example.org",
                        "visibility": "private",
                        "space": "team",
                    },
                }
            )
        )
        monkeypatch.setenv("SQLKEEPER_ATPROTO_APP_PASSWORD", "app-pass-1234")
        runner = CliRunner()
        with patch("sqlkeeper.knowledge.atproto.urllib_xrpc_transport", side_effect=pds.transport):
            res_blocked = runner.invoke(cli, ["--config", str(cfg_file), "knowledge", "push"])
            assert res_blocked.exit_code == 1
            assert pds.calls == []

            res_ok = runner.invoke(
                cli, ["--config", str(cfg_file), "knowledge", "push", "--yes", "--json"]
            )
            assert res_ok.exit_code == 0, res_ok.output
            payload = json.loads(res_ok.output)
            assert len(payload["pushed"]) == 1
            assert payload["warnings"]

    # --- Finding 2: Sync state and remote cache cleanly partitioned ---

    def test_finding2_space_a_vs_space_b_do_not_overwrite_each_other(self, tmp_path):
        pds = MockPdsServer()
        kdir = tmp_path / "k"
        did = "did:plc:alice123456"
        cfg_a = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=did,
            handle="alice.example.org",
            app_password="app-pass-1234",
            space="space:team-a",
        )
        backend_a = AtprotoKnowledgeBackend(str(kdir), cfg_a, transport=pds.transport)
        backend_a.save_active("gotcha", "sales", "Shared Rule", "Body A", tables=["sales.orders"])
        rep_a = backend_a.push(allow_public=True)
        assert len(rep_a.pushed) == 1
        rkey_a = rep_a.pushed[0].rkey
        backend_a.close()

        cfg_b = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=did,
            handle="alice.example.org",
            app_password="app-pass-1234",
            space="space:team-b",
        )
        backend_b = AtprotoKnowledgeBackend(str(kdir), cfg_b, transport=pds.transport)
        rep_b = backend_b.push(allow_public=True)
        assert len(rep_b.pushed) == 1
        rkey_b = rep_b.pushed[0].rkey
        backend_b.close()

        # Distinct rkeys and BOTH records exist in the PDS
        assert rkey_a != rkey_b
        repo_bucket = pds.repos[(did, LEXICON_ID)]
        assert rkey_a in repo_bucket
        assert rkey_b in repo_bucket
        assert repo_bucket[rkey_a]["value"]["space"] == "space:team-a"
        assert repo_bucket[rkey_b]["value"]["space"] == "space:team-b"

    def test_finding2_switching_did_pushes_fresh_and_pruning_stays_did_scoped(self, tmp_path):
        pds = MockPdsServer()
        kdir = tmp_path / "k"
        alice = "did:plc:alice123456"
        bob = "did:plc:bob987654"

        cfg_a = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            handle="alice.example.org",
            app_password="app-pass-1234",
        )
        ba = AtprotoKnowledgeBackend(str(kdir), cfg_a, transport=pds.transport)
        fp1 = ba.save_active("gotcha", "sales", "Rule One", "Body 1", tables=["sales.t1"])
        rep_a = ba.push(allow_public=True)
        assert len(rep_a.pushed) == 1
        rkey_a = rep_a.pushed[0].rkey
        ba.close()

        # Switching to DID B must NOT mark the unpublished record unchanged
        cfg_b = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=bob,
            handle="bob.example.org",
            app_password="app-pass-1234",
        )
        bb = AtprotoKnowledgeBackend(str(kdir), cfg_b, transport=pds.transport)
        rep_b = bb.push(allow_public=True)
        assert len(rep_b.pushed) == 1
        assert rep_b.pushed[0].action == "created"
        assert (bob, LEXICON_ID) in pds.repos
        rkey_b = rep_b.pushed[0].rkey
        assert rkey_b in pds.repos[(bob, LEXICON_ID)]

        # Also seed a record in Bob's repo that Alice pushed previously under a different local file:
        # Removing Alice's file and pruning under Bob must NOT touch Alice's manifest or delete Bob's unrelated records
        Path(fp1).unlink()
        # Add another file for Bob, delete nothing of Bob's besides fp1; wait: let's test Alice's
        # manifest entry does NOT cause Bob to delete Bob's record under Alice's rkey!
        # First re-push fp2 under Alice only:
        ba2 = AtprotoKnowledgeBackend(str(kdir), cfg_a, transport=pds.transport)
        fp2 = ba2.save_active("gotcha", "sales", "Alice Only", "Body 2", tables=["sales.t2"])
        rep_a2 = ba2.push(allow_public=True)
        rkey_alice_only = rep_a2.pushed[0].rkey
        # Seed a record with the SAME rkey in Bob's repo directly (not pushed by Bob via this store)
        pds.seed_record(
            bob,
            rkey_alice_only,
            pds.repos[(alice, LEXICON_ID)][rkey_alice_only]["value"],
        )
        ba2.close()

        # Delete Alice Only file locally and run prune under Bob -> Bob MUST NOT delete rkey_alice_only!
        Path(fp2).unlink()
        bb2 = AtprotoKnowledgeBackend(str(kdir), cfg_b, transport=pds.transport)
        rep_b_prune = bb2.push(allow_public=True, prune_remote=True)
        assert rkey_alice_only in pds.repos[(bob, LEXICON_ID)]
        assert rkey_a in pds.repos[(alice, LEXICON_ID)]
        assert all(d.rkey != rkey_alice_only for d in rep_b_prune.deleted)
        bb2.close()

    def test_finding2_pulling_another_collection_same_rkey_never_overwrites_domains_or_cache(
        self, tmp_path
    ):
        pds = MockPdsServer()
        kdir = tmp_path / "k"
        alice = "did:plc:alice123456"
        other_col = "com.example.other.entry"

        cfg_default = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=[alice],
        )
        b_def = AtprotoKnowledgeBackend(str(kdir), cfg_default, transport=pds.transport)
        local_fp = Path(
            b_def.save_active(
                "gotcha", "sales", "Local Authored", "Original local text.", tables=["sales.a"]
            )
        )
        push_rep = b_def.push(allow_public=True)
        rkey = push_rep.pushed[0].rkey
        b_def.close()

        # Seed SAME rkey in a DIFFERENT collection on the PDS
        pds.seed_record(
            alice,
            rkey,
            {
                "$type": other_col,
                "type": "gotcha",
                "domain": "sales",
                "title": "Other Collection Record",
                "status": "active",
                "body": "From other collection — must never overwrite domains/!",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
            collection=other_col,
        )

        cfg_other = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            collection=other_col,
            allowed_dids=[alice],
        )
        b_other = AtprotoKnowledgeBackend(str(kdir), cfg_other, transport=pds.transport)
        pull_rep = b_other.pull()
        assert len(pull_rep.pulled) == 1
        assert pull_rep.pulled[0].filepath.startswith("remotes/")
        # Locally authored file in domains/ MUST remain untouched!
        assert "Original local text." in local_fp.read_text(encoding="utf-8")
        assert "From other collection" not in local_fp.read_text(encoding="utf-8")
        b_other.close()

    def test_finding2_duplicate_rkeys_rejected_before_writing_in_push_and_pull(self, tmp_path):
        pds = MockPdsServer()
        alice = "did:plc:alice123456"
        kdir = tmp_path / "k_dup"
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=[alice],
        )
        backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        dom_dir = kdir / "domains" / "sales"
        dom_dir.mkdir(parents=True, exist_ok=True)
        for name in ("a.md", "b.md"):
            (dom_dir / name).write_text(
                "---\n"
                "type: gotcha\n"
                "domain: sales\n"
                "status: active\n"
                "atproto_rkey: colliding-key\n"
                "---\n"
                f"# Entry {name}\n\nBody.\n",
                encoding="utf-8",
            )
        with pytest.raises(ValueError, match="Duplicate ATProto rkey"):
            backend.push(allow_public=True)
        assert not any("putRecord" in url for _, url, _, _ in pds.calls)

        # Pull batch containing duplicate rkeys must reject BEFORE writing any files
        def dup_pull_transport(method, url, headers, body, timeout):
            rec = {
                "uri": f"at://{alice}/{LEXICON_ID}/dup-rkey",
                "cid": "bafyreimockcid0001",
                "value": {
                    "$type": LEXICON_ID,
                    "type": "gotcha",
                    "domain": "sales",
                    "title": "Dup",
                    "status": "active",
                    "body": "Body.",
                    "updatedAt": "2026-03-01T00:00:00Z",
                },
            }
            return XrpcResponse(200, {"records": [rec, rec]})

        b_pull = AtprotoKnowledgeBackend(
            str(tmp_path / "k_dup_pull"), cfg, transport=dup_pull_transport
        )
        with pytest.raises(AtprotoTransportError, match="Duplicate rkey"):
            b_pull.pull()
        assert not b_pull.remotes_dir.exists()
        backend.close()
        b_pull.close()

    # --- Finding 3: Bidirectional sync protects conflicts & uses swapRecord ---

    def test_finding3_sync_excludes_conflicted_entries_and_handles_invalid_swap(self, tmp_path):
        pds = MockPdsServer()
        alice = "did:plc:alice123456"
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=[alice],
        )
        backend = AtprotoKnowledgeBackend(str(tmp_path / "k"), cfg, transport=pds.transport)
        backend.save_active("gotcha", "sales", "Conflict Rule", "Version 1", tables=["sales.a"])
        push1 = backend.push(allow_public=True)
        rkey = push1.pushed[0].rkey

        # Modify BOTH remotely and locally
        remote_rec = dict(pds.repos[(alice, LEXICON_ID)][rkey]["value"])
        remote_rec["body"] = "Remote Version 2"
        pds.seed_record(alice, rkey, remote_rec)
        backend.update_entry("Conflict Rule", "Local Version 2")

        # 3a. Bidirectional sync MUST NOT overwrite remote record with local conflicted edit
        pds.calls.clear()
        sync_rep = backend.sync(allow_public=True)
        assert sync_rep.pushed == []
        assert any("conflict" in s.reason.lower() for s in sync_rep.skipped)
        assert not any("putRecord" in url for _, url, _, _ in pds.calls)
        assert pds.repos[(alice, LEXICON_ID)][rkey]["value"]["body"] == "Remote Version 2"
        assert "Local Version 2" in backend.get(topic="Conflict Rule")[0].body

        # 3b. Direct push() sends swapRecord and handles InvalidSwap cleanly without overwriting
        pds.calls.clear()
        push2 = backend.push(allow_public=True)
        put_calls = [body for _, url, _, body in pds.calls if "putRecord" in url]
        assert len(put_calls) == 1
        assert put_calls[0] is not None and "swapRecord" in put_calls[0]
        assert push2.pushed == []
        assert any("InvalidSwap" in w for w in push2.warnings)
        assert any("invalidswap" in s.reason.lower() for s in push2.skipped)
        assert pds.repos[(alice, LEXICON_ID)][rkey]["value"]["body"] == "Remote Version 2"
        backend.close()

    # --- Finding 4: Pruning never mistakes incomplete discovery for deletion ---

    def test_finding4_pagination_beyond_100_pages_and_no_prune_on_incomplete_or_malformed(
        self, tmp_path, monkeypatch
    ):
        bob = "did:plc:bob987654"
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            allowed_dids=[bob],
        )

        # 4a. Pagination beyond 100 pages (105 records, page_size=1) completes cleanly
        pds_many = MockPdsServer(page_size=1)
        for idx in range(105):
            pds_many.seed_record(
                bob,
                f"sales--rec-{idx:03d}",
                {
                    "$type": LEXICON_ID,
                    "type": "gotcha",
                    "domain": "sales",
                    "title": f"Record {idx:03d}",
                    "status": "active",
                    "body": f"Body {idx}.",
                    "updatedAt": "2026-03-01T00:00:00Z",
                },
            )
        b_many = AtprotoKnowledgeBackend(str(tmp_path / "k_many"), cfg, transport=pds_many.transport)
        rep_many = b_many.pull()
        assert len(rep_many.pulled) == 105
        assert rep_many.deleted == []

        # 4b. Truncated pagination (capped max_pages) MUST NOT prune cached records
        monkeypatch.setattr("sqlkeeper.knowledge.atproto.MAX_LIST_PAGES", 2)
        rep_trunc = b_many.pull()
        assert rep_trunc.deleted == []
        assert any("incomplete" in w.lower() or "did not complete" in w.lower() for w in rep_trunc.warnings)
        assert len(b_many.get()) == 105
        monkeypatch.setattr("sqlkeeper.knowledge.atproto.MAX_LIST_PAGES", None)

        # 4c. Cursor loop MUST NOT prune cached records
        def loop_transport(method, url, headers, body, timeout):
            return XrpcResponse(200, {"records": [], "cursor": "stuck-cursor"})

        b_loop = AtprotoKnowledgeBackend(str(tmp_path / "k_many"), cfg, transport=loop_transport)
        rep_loop = b_loop.pull()
        assert rep_loop.deleted == []
        assert any("cursor loop" in w.lower() for w in rep_loop.warnings)
        assert len(b_loop.get()) == 105
        b_loop.close()

        # 4d. HTTP 200 `{}` missing 'records' raises AtprotoTransportError and NEVER prunes
        def empty_200_transport(method, url, headers, body, timeout):
            return XrpcResponse(200, {})

        b_empty = AtprotoKnowledgeBackend(
            str(tmp_path / "k_many"), cfg, transport=empty_200_transport
        )
        with pytest.raises(AtprotoTransportError, match="records"):
            b_empty.pull()
        assert len(b_empty.get()) == 105
        b_empty.close()
        b_many.close()

    def test_finding4_push_prune_aborted_when_any_local_file_fails_to_parse(self, tmp_path):
        pds = MockPdsServer()
        alice = "did:plc:alice123456"
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            handle="alice.example.org",
            app_password="app-pass-1234",
        )
        kdir = tmp_path / "k_parse"
        backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        fp1 = Path(backend.save_active("gotcha", "sales", "Good Rule", "Body", tables=["sales.a"]))
        push1 = backend.push(allow_public=True)
        rkey1 = push1.pushed[0].rkey

        # Corrupt the local file's YAML frontmatter and push with prune_remote=True
        fp1.write_text("---\ntype: [unterminated\n---\n# Broken\n\nBody\n", encoding="utf-8")
        push2 = backend.push(allow_public=True, prune_remote=True)
        assert push2.deleted == []
        assert push2.errors
        assert any("pruning" in w.lower() for w in push2.warnings)
        assert rkey1 in pds.repos[(alice, LEXICON_ID)]
        backend.close()

    # --- Finding 5: Credentials cannot escape through redirects, errors, or sync state ---

    def test_finding5_redirects_refused_without_forwarding_auth_header(self):
        received_target_headers: list[dict[str, str]] = []

        class _RedirectHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                if self.path.startswith("/xrpc/"):
                    self.send_response(307)
                    self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/stolen")
                    self.end_headers()
                else:
                    received_target_headers.append(dict(self.headers.items()))
                    self.send_response(200)
                    self.end_headers()

            def do_GET(self):
                if self.path.startswith("/xrpc/"):
                    self.send_response(302)
                    self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/stolen")
                    self.end_headers()
                else:
                    received_target_headers.append(dict(self.headers.items()))
                    self.send_response(200)
                    self.end_headers()

            def log_message(self, format, *args):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _RedirectHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with pytest.raises(AtprotoTransportError, match="redirect") as exc_info:
                urllib_xrpc_transport(
                    "POST",
                    f"http://127.0.0.1:{port}/xrpc/com.atproto.repo.putRecord",
                    {"Authorization": "Bearer super-secret-jwt"},
                    {"repo": "did:plc:alice123456"},
                    5.0,
                )
            assert exc_info.value.error_code == "RedirectRefused"
            assert received_target_headers == []
        finally:
            server.shutdown()
            server.server_close()

    def test_finding5_error_messages_redact_secrets_and_sync_state_rejects_bad_ids(self, tmp_path):
        secret_pw = "my-ultra-secret-app-pw-999"
        secret_jwt = "eyJhbGciOiJIUzI1NiJ9.eyJzdWIiOiJhbGljZSJ9.signature12345"

        # 5a. Auth error echoing password & raw message is sanitized
        def leaky_auth_transport(method, url, headers, body, timeout):
            return XrpcResponse(
                401,
                {
                    "error": "AuthFailed",
                    "message": f"Bad password {secret_pw} and Bearer {secret_jwt}",
                },
            )

        client = AtprotoXrpcClient("https://pds.example.org", transport=leaky_auth_transport)
        with pytest.raises(AtprotoAuthError) as auth_exc:
            client.create_session("alice.example.org", secret_pw)
        assert secret_pw not in str(auth_exc.value)
        assert secret_jwt not in str(auth_exc.value)

        # 5b. Non-auth XRPC error echoing Bearer token is sanitized
        def leaky_xrpc_transport(method, url, headers, body, timeout):
            return XrpcResponse(
                500,
                {
                    "error": "InternalError",
                    "message": f"Failed for Authorization: Bearer {secret_jwt}",
                },
            )

        client2 = AtprotoXrpcClient("https://pds.example.org", transport=leaky_xrpc_transport)
        with pytest.raises(AtprotoTransportError) as xrpc_exc:
            client2.list_records("did:plc:alice123456", LEXICON_ID, access_jwt=secret_jwt)
        assert secret_jwt not in str(xrpc_exc.value)

        # 5c. Malformed CID/URI returned by putRecord is rejected BEFORE persisting to sync state
        def bad_cid_transport(method, url, headers, body, timeout):
            if url.endswith("createSession"):
                return XrpcResponse(
                    200,
                    {
                        "did": "did:plc:alice123456",
                        "handle": "alice.example.org",
                        "accessJwt": secret_jwt,
                    },
                )
            return XrpcResponse(
                200,
                {
                    "uri": f"at://did:plc:alice123456/{LEXICON_ID}/{body['rkey']}",
                    "cid": f"Bearer {secret_jwt}",
                },
            )

        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did="did:plc:alice123456",
            handle="alice.example.org",
            app_password=secret_pw,
        )
        backend = AtprotoKnowledgeBackend(
            str(tmp_path / "k_bad_cid"), cfg, transport=bad_cid_transport
        )
        backend.save_active("gotcha", "sales", "Rule", "Body", tables=["sales.a"])
        with pytest.raises(AtprotoTransportError, match="CID"):
            backend.push(allow_public=True)
        assert not backend.sync_state_path.exists()
        with pytest.raises(ValueError):
            validate_cid(f"Bearer {secret_jwt}")
        with pytest.raises(ValueError):
            validate_cid(secret_jwt)
        backend.close()

    # --- Finding 6: Offline reads enforce scope, allowlist, and enabled flag ---

    def test_finding6_offline_reads_cli_and_mcp_enforce_allowlist_space_and_disabled(
        self, tmp_path
    ):
        pds = MockPdsServer()
        did_a = "did:plc:trustedaaa111"
        did_b = "did:plc:trustedbbb222"
        pds.seed_record(
            did_a,
            "sales--team-a",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Team A Rule",
                "tables": ["sales.alpha_orders"],
                "aliases": ["ALPHA_METRIC"],
                "partition_by": ["alpha_date"],
                "space": "space:team-a",
                "status": "active",
                "body": "Filter alpha_orders by alpha_date.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        pds.seed_record(
            did_b,
            "sales--team-b",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Team B Rule",
                "tables": ["sales.beta_orders"],
                "aliases": ["BETA_METRIC"],
                "partition_by": ["beta_date"],
                "space": "space:team-b",
                "status": "active",
                "body": "Filter beta_orders by beta_date.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )

        kdir = tmp_path / ".sqlkeeper"
        pull_cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            allowed_dids=[did_a, did_b],
        )
        backend_pull = AtprotoKnowledgeBackend(str(kdir), pull_cfg, transport=pds.transport)
        assert len(backend_pull.pull().pulled) == 2
        backend_pull.close()

        # 6a. Plain KnowledgeStore (ATProto disabled) ignores .sqlkeeper/remotes/ completely
        plain_store = KnowledgeStore(str(kdir))
        assert plain_store.get() == []
        assert plain_store.search("ALPHA_METRIC") == []
        assert plain_store.get_known_tables() == []
        assert plain_store.get_table_rules() == []
        plain_store.close()

        # 6b. Narrowing allowed_dids to [did_a] hides did_b across backend, CLI check, and MCP
        cfg_a_only = Config(
            dialect="postgres",
            knowledge_dir=str(kdir),
            atproto=AtprotoKnowledgeConfig(
                enabled=True,
                pds_url="https://pds.example.org",
                allowed_dids=[did_a],
            ),
        )
        b_a = create_knowledge_backend(cfg_a_only)
        assert [e.title for e in b_a.get()] == ["Team A Rule"]
        assert len(b_a.search("ALPHA_METRIC")) == 1
        assert b_a.search("BETA_METRIC") == []
        assert b_a.get_known_tables() == ["sales.alpha_orders"]
        assert [r.table for r in b_a.get_table_rules()] == ["sales.alpha_orders"]
        b_a.close()

        # 6c. Switching space to space:team-b hides space:team-a
        cfg_space_b = Config(
            dialect="postgres",
            knowledge_dir=str(kdir),
            atproto=AtprotoKnowledgeConfig(
                enabled=True,
                pds_url="https://pds.example.org",
                allowed_dids=[did_a, did_b],
                space="space:team-b",
            ),
        )
        b_sb = create_knowledge_backend(cfg_space_b)
        assert [e.title for e in b_sb.get()] == ["Team B Rule"]
        assert b_sb.search("ALPHA_METRIC") == []
        assert len(b_sb.search("BETA_METRIC")) == 1
        b_sb.close()

        # 6d. CLI `sqlkeeper check` respects allowed_dids and disabled config
        cfg_file_disabled = tmp_path / "disabled.yaml"
        cfg_file_disabled.write_text(
            yaml.safe_dump({"dialect": "postgres", "knowledge_dir": str(kdir)})
        )
        runner = CliRunner()
        res_dis = runner.invoke(
            cli,
            [
                "--config",
                str(cfg_file_disabled),
                "check",
                "SELECT * FROM sales.alpha_orders",
                "--strict",
                "--json",
            ],
        )
        assert res_dis.exit_code == 0, res_dis.output
        assert json.loads(res_dis.output)["warnings"] == []

        # 6e. MCP server `get_knowledge` and `discover_tables` respect allowed_dids & space
        mcp_server = create_server(cfg_a_only)
        res_alpha = asyncio.run(mcp_server.call_tool("get_knowledge", {"topic": "ALPHA_METRIC"}))
        res_beta = asyncio.run(mcp_server.call_tool("get_knowledge", {"topic": "BETA_METRIC"}))
        alpha_text = str(res_alpha)
        beta_text = str(res_beta)
        assert "Team A Rule" in alpha_text
        assert "Team B Rule" not in beta_text

    # --- Finding 7: Disabled configuration never contacts the PDS ---

    def test_finding7_disabled_config_returns_local_and_refuses_network_ops(self, tmp_path):
        pds = MockPdsServer()
        cfg_disabled = Config(
            knowledge_dir=str(tmp_path / "k"),
            knowledge_backend="atproto",
            atproto=AtprotoKnowledgeConfig(
                enabled=False,
                pds_url="https://pds.example.org",
                did="did:plc:alice123456",
                handle="alice.example.org",
                app_password="app-pass-1234",
            ),
        )
        assert cfg_disabled.effective_knowledge_backend == "local"
        kb = create_knowledge_backend(cfg_disabled, transport=pds.transport)
        assert isinstance(kb, LocalMarkdownBackend)
        kb.close()

        # YAML with knowledge_backend: atproto + enabled: false also stays disabled
        cfg_file = tmp_path / "disabled_atp.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "knowledge_backend": {
                        "type": "atproto",
                        "enabled": False,
                        "pds_url": "https://pds.example.org",
                    }
                }
            )
        )
        loaded = load_config(str(cfg_file))
        assert loaded.atproto.enabled is False
        assert loaded.effective_knowledge_backend == "local"

        # Direct AtprotoKnowledgeBackend with enabled=False refuses pull/push/sync with 0 network calls
        direct_disabled = AtprotoKnowledgeBackend(
            str(tmp_path / "k_direct"),
            cfg_disabled.atproto,
            transport=pds.transport,
        )
        with pytest.raises(AtprotoConfigError, match="disabled"):
            direct_disabled.pull()
        with pytest.raises(AtprotoConfigError, match="disabled"):
            direct_disabled.push(allow_public=True)
        with pytest.raises(AtprotoConfigError, match="disabled"):
            direct_disabled.sync(allow_public=True)
        assert pds.calls == []
        direct_disabled.close()

    # --- Finding 8: Remote & outgoing validation enforces local guardrails & strict Lexicon ---

    def test_finding8_guardrails_timestamps_types_and_utf8_bytes_enforced_on_pull_and_push(
        self, tmp_path
    ):
        scope = KnowledgeScope(authority="did:plc:alice123456")

        # 8a. Multi-table entry-level partition_by rejected on both pull and push
        multi_table_rec = {
            "$type": LEXICON_ID,
            "type": "gotcha",
            "domain": "sales",
            "title": "Ambiguous Multi-Table",
            "tables": ["sales.a", "sales.b"],
            "partition_by": ["dt"],
            "status": "active",
            "body": "Body.",
            "updatedAt": "2026-03-01T00:00:00Z",
        }
        assert validate_lexicon_record(multi_table_rec)
        with pytest.raises(ValueError, match="table_rules"):
            atproto_record_to_entry_parts(
                multi_table_rec, repo_did="did:plc:alice123456", rkey="ambig-1"
            )
        multi_entry = KnowledgeEntry(
            filepath="/tmp/k/domains/sales/ambig.md",
            title="Ambiguous Multi-Table",
            body="Body.",
            metadata={
                "type": "gotcha",
                "domain": "sales",
                "tables": ["sales.a", "sales.b"],
                "partition_by": ["dt"],
                "status": "active",
            },
        )
        with pytest.raises(ValueError, match="table_rules"):
            entry_to_atproto_record(multi_entry, scope=scope)

        # 8b. Invalid timestamps & strict field types rejected
        bad_ts_rec = {
            "$type": LEXICON_ID,
            "type": "gotcha",
            "domain": "sales",
            "title": "Bad Dates",
            "status": "active",
            "body": "Body.",
            "created": "yesterday",
            "validated": True,
            "updatedAt": "not-a-timestamp",
        }
        errs = validate_lexicon_record(bad_ts_rec)
        assert any("updatedAt" in e for e in errs)
        assert any("created" in e for e in errs)
        assert any("validated" in e for e in errs)

        # 8c. UTF-8 byte length limit enforced (40k 3-byte chars = 120k bytes > 100k byte cap)
        multibyte_body = "中" * 40_000
        assert len(multibyte_body) < 100_000
        assert len(multibyte_body.encode("utf-8")) > 100_000
        multibyte_entry = KnowledgeEntry(
            filepath="/tmp/k/domains/sales/mb.md",
            title="UTF-8 Test",
            body=multibyte_body,
            metadata={"type": "gotcha", "domain": "sales", "status": "active"},
        )
        with pytest.raises(ValueError, match="UTF-8 bytes"):
            entry_to_atproto_record(multibyte_entry, scope=scope)
        assert validate_lexicon_record(
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "UTF-8 Test",
                "status": "active",
                "body": multibyte_body,
                "updatedAt": "2026-03-01T00:00:00Z",
            }
        )

        # 8d. Non-string items (booleans/ints) in string lists rejected on push
        bad_types_entry = KnowledgeEntry(
            filepath="/tmp/k/domains/sales/bad.md",
            title="Bad Types",
            body="Body.",
            metadata={
                "type": "gotcha",
                "domain": "sales",
                "tables": [True, 123],
                "status": "active",
            },
        )
        with pytest.raises(ValueError):
            entry_to_atproto_record(bad_types_entry, scope=scope)

    # --- Finding 9: Symlinks and confirmation/credentials checked BEFORE reads/writes/network ---

    def test_finding9_symlink_knowledge_dir_and_sync_preflight_fail_before_network_or_mutation(
        self, tmp_path
    ):
        pds = MockPdsServer()
        outside = tmp_path / "outside"
        outside.mkdir()
        link_kdir = tmp_path / "k_symlink"
        link_kdir.symlink_to(outside)

        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did="did:plc:alice123456",
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=["did:plc:alice123456"],
        )

        # 9a. Symlinked knowledge_dir rejected immediately in KnowledgeStore and AtprotoKnowledgeBackend
        with pytest.raises(ValueError, match="symlink"):
            KnowledgeStore(str(link_kdir))
        with pytest.raises(ValueError, match="symlink"):
            AtprotoKnowledgeBackend(str(link_kdir), cfg, transport=pds.transport)
        assert pds.calls == []
        assert list(outside.iterdir()) == []

        # 9b. Symlinked remotes/ and _sync/ fail BEFORE any network call
        kdir2 = tmp_path / "k_sublink"
        kdir2.mkdir()
        (kdir2 / "remotes").symlink_to(outside)
        b_rem = AtprotoKnowledgeBackend(str(kdir2), cfg, transport=pds.transport)
        with pytest.raises(ValueError, match="symlink"):
            b_rem.pull()
        assert pds.calls == []
        b_rem.close()

        kdir3 = tmp_path / "k_synclink"
        kdir3.mkdir()
        (kdir3 / "_sync").symlink_to(outside)
        b_sync = AtprotoKnowledgeBackend(str(kdir3), cfg, transport=pds.transport)
        with pytest.raises(ValueError, match="symlink"):
            b_sync.push(allow_public=True)
        assert pds.calls == []
        b_sync.close()

        # 9c. sync() with bad credentials or missing confirmation fails BEFORE pull mutates cache
        bob = "did:plc:bob987654"
        pds.seed_record(
            bob,
            "sales--remote",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Remote Rule",
                "status": "active",
                "body": "Body.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        kdir4 = tmp_path / "k_preflight"
        cfg_bad_pw = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did="did:plc:alice123456",
            handle="alice.example.org",
            app_password="wrong-password",
            allowed_dids=["did:plc:alice123456", bob],
        )
        b_pre = AtprotoKnowledgeBackend(str(kdir4), cfg_bad_pw, transport=pds.transport)
        with pytest.raises(PublicPublishConfirmationRequired):
            b_pre.sync(allow_public=False)
        assert not (kdir4 / "remotes").exists()
        assert pds.calls == []

        with pytest.raises(AtprotoAuthError):
            b_pre.sync(allow_public=True)
        assert not (kdir4 / "remotes").exists()
        assert not any("listRecords" in url for _, url, _, _ in pds.calls)
        b_pre.close()

    # --- Finding 10: Dry runs never create directories ---

    def test_finding10_dry_runs_never_create_directories_on_nonexistent_knowledge_dir(
        self, tmp_path
    ):
        pds = MockPdsServer()
        bob = "did:plc:bob987654"
        pds.seed_record(
            bob,
            "sales--rule",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Remote Rule",
                "status": "active",
                "body": "Body.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )

        # 10a. Python API dry runs
        kdir = tmp_path / "does_not_exist_yet"
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did="did:plc:alice123456",
            handle="alice.example.org",
            allowed_dids=[bob],
        )
        backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        backend.push(dry_run=True)
        backend.pull(dry_run=True)
        backend.sync(dry_run=True)
        backend.close()
        assert not kdir.exists()

        # 10b. CLI dry runs
        kdir_cli = tmp_path / "does_not_exist_cli"
        cfg_file = tmp_path / "dry.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "knowledge_dir": str(kdir_cli),
                    "atproto": {
                        "pds_url": "https://pds.example.org",
                        "did": "did:plc:alice123456",
                        "handle": "alice.example.org",
                        "allowed_dids": [bob],
                    },
                }
            )
        )
        runner = CliRunner()
        with patch("sqlkeeper.knowledge.atproto.urllib_xrpc_transport", side_effect=pds.transport):
            r1 = runner.invoke(cli, ["--config", str(cfg_file), "knowledge", "push", "--dry-run"])
            r2 = runner.invoke(cli, ["--config", str(cfg_file), "knowledge", "pull", "--dry-run"])
            r3 = runner.invoke(cli, ["--config", str(cfg_file), "knowledge", "sync", "--dry-run"])
            assert r1.exit_code == 0, r1.output
            assert r2.exit_code == 0, r2.output
            assert r3.exit_code == 0, r3.output
        assert not kdir_cli.exists()


class TestRound2ReviewRegressions:
    """Targeted regression tests for all 10 Codex round-2 review findings on PR #48."""

    # --- Finding 1: MCP resources work with ATProto backend, strictly offline & policy-scoped ---

    def test_r2_finding1_mcp_resources_with_atproto_config_offline_and_scoped(self, tmp_path):
        kdir = tmp_path / "k"
        pds_a = MockPdsServer()
        pds_b = MockPdsServer()
        did_a = "did:plc:mcpaaa1111"
        did_b = "did:plc:mcpbbb2222"

        pds_a.seed_record(
            did_a,
            "sales--pds-a-rule",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "PDS A Team A Rule",
                "tables": ["sales.pds_a_orders"],
                "space": "space:team-a",
                "status": "active",
                "body": "PDS_A_TEAM_A_CONTENT",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        pds_a.seed_record(
            did_b,
            "sales--other-did-rule",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Other DID Rule",
                "tables": ["sales.other_did_orders"],
                "space": "space:team-a",
                "status": "active",
                "body": "OTHER_DID_SECRET",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        pds_a.seed_record(
            did_a,
            "sales--other-space-rule",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Other Space Rule",
                "tables": ["sales.other_space_orders"],
                "space": "space:team-b",
                "status": "active",
                "body": "OTHER_SPACE_SECRET",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        pds_b.seed_record(
            did_a,
            "sales--pds-b-rule",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "PDS B Rule",
                "tables": ["sales.pds_b_orders"],
                "space": "space:team-a",
                "status": "active",
                "body": "OTHER_PDS_SECRET",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )

        # Pull from PDS A (both DIDs, all spaces) and from PDS B into the same knowledge_dir
        b_pull_a = AtprotoKnowledgeBackend(
            str(kdir),
            AtprotoKnowledgeConfig(
                enabled=True,
                pds_url="https://pds-a.example.org",
                allowed_dids=[did_a, did_b],
            ),
            transport=pds_a.transport,
            create_dirs=True,
        )
        b_pull_a.save_active(
            "gotcha", "sales", "Local Authored Rule", "LOCAL_RULE_CONTENT", tables=["sales.local"]
        )
        b_pull_a.pull()
        # Verify domains_dir / staging_dir / root / remote_policy properties are exposed
        assert b_pull_a.domains_dir == b_pull_a.local_store.domains_dir
        assert b_pull_a.staging_dir == b_pull_a.local_store.staging_dir
        assert b_pull_a.root == b_pull_a.local_store.root
        assert b_pull_a.remote_policy.pds_url == "https://pds-a.example.org"
        b_pull_a.close()

        b_pull_b = AtprotoKnowledgeBackend(
            str(kdir),
            AtprotoKnowledgeConfig(
                enabled=True,
                pds_url="https://pds-b.example.org",
                allowed_dids=[did_a],
            ),
            transport=pds_b.transport,
        )
        b_pull_b.pull()
        b_pull_b.close()

        # Create MCP server scoped to PDS A + did_a + space:team-a with zero network allowed
        cfg_scoped = Config(
            knowledge_dir=str(kdir),
            atproto=AtprotoKnowledgeConfig(
                enabled=True,
                pds_url="https://pds-a.example.org",
                allowed_dids=[did_a],
                space="space:team-a",
            ),
        )

        async def _check_mcp():
            with patch(
                "sqlkeeper.knowledge.atproto.urllib_xrpc_transport",
                side_effect=AssertionError("MCP resources must remain strictly offline"),
            ):
                server = create_server(cfg_scoped)
                resources = await server.list_resources()
                uris = {str(r.uri) for r in resources}
                assert "sqlkeeper://domains" in uris
                assert "sqlkeeper://domains/sales" in uris

                index_res = await server.read_resource("sqlkeeper://domains")
                index_md = "\n".join(c.content for c in index_res)
                assert "Local Authored Rule" in index_md
                assert "PDS A Team A Rule" in index_md
                assert "Other DID Rule" not in index_md
                assert "Other Space Rule" not in index_md
                assert "PDS B Rule" not in index_md

                domain_res = await server.read_resource("sqlkeeper://domains/sales")
                domain_md = "\n".join(c.content for c in domain_res)
                assert "LOCAL_RULE_CONTENT" in domain_md
                assert "PDS_A_TEAM_A_CONTENT" in domain_md
                assert "OTHER_DID_SECRET" not in domain_md
                assert "OTHER_SPACE_SECRET" not in domain_md
                assert "OTHER_PDS_SECRET" not in domain_md

                # Reading an individual allowed remote resource URI succeeds offline
                remote_uris = [u for u in uris if "~remote" in u]
                assert len(remote_uris) == 1
                entry_res = await server.read_resource(remote_uris[0])
                entry_md = "\n".join(c.content for c in entry_res)
                assert "PDS_A_TEAM_A_CONTENT" in entry_md

                # Disabled ATProto config exposes ONLY domains/ (zero cached remotes)
                server_local = create_server(Config(knowledge_dir=str(kdir)))
                local_domain_res = await server_local.read_resource("sqlkeeper://domains/sales")
                local_domain_md = "\n".join(c.content for c in local_domain_res)
                assert "LOCAL_RULE_CONTENT" in local_domain_md
                assert "PDS_A_TEAM_A_CONTENT" not in local_domain_md
                assert "OTHER_PDS_SECRET" not in local_domain_md

        asyncio.run(_check_mcp())

    # --- Finding 2: Three-way bidirectional sync & fresh checkout protection ---

    def test_r2_finding2_three_way_sync_local_only_remote_only_and_both_changed(self, tmp_path):
        pds = MockPdsServer()
        alice = "did:plc:alice123456"
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=[alice],
        )
        backend = AtprotoKnowledgeBackend(str(tmp_path / "k"), cfg, transport=pds.transport)
        backend.save_active("gotcha", "sales", "Sync Rule", "Version 1", tables=["sales.orders"])
        push1 = backend.push(allow_public=True)
        rkey = push1.pushed[0].rkey

        # 2a. ONLY local changed (remote CID still matches last synced CID) -> NOT a conflict!
        # Pull preserves local edits and push publishes local v2 cleanly.
        backend.update_entry("Sync Rule", "Version 2 from local")
        sync_local_only = backend.sync(allow_public=True)
        assert len(sync_local_only.pushed) == 1
        assert sync_local_only.pushed[0].action == "updated"
        assert sync_local_only.pulled == []
        assert not any("conflict" in s.reason.lower() for s in sync_local_only.skipped)
        assert pds.repos[(alice, LEXICON_ID)][rkey]["value"]["body"] == "Version 2 from local"

        # 2b. ONLY remote changed (local hash still matches last synced hash) -> pull updates local cleanly
        remote_rec = dict(pds.repos[(alice, LEXICON_ID)][rkey]["value"])
        remote_rec["body"] = "Version 3 from remote"
        pds.seed_record(alice, rkey, remote_rec)
        sync_remote_only = backend.sync(allow_public=True)
        assert len(sync_remote_only.pulled) == 1
        assert sync_remote_only.pulled[0].action == "updated"
        assert sync_remote_only.pushed == []
        assert "Version 3 from remote" in backend.get(topic="Sync Rule")[0].body

        # 2c. BOTH local AND remote changed -> REAL conflict! Neither overwritten.
        remote_rec2 = dict(pds.repos[(alice, LEXICON_ID)][rkey]["value"])
        remote_rec2["body"] = "Version 4 from remote"
        pds.seed_record(alice, rkey, remote_rec2)
        backend.update_entry("Sync Rule", "Version 4 from local")
        pds.calls.clear()
        sync_both = backend.sync(allow_public=True)
        assert sync_both.pulled == []
        assert sync_both.pushed == []
        assert any("conflict" in s.reason.lower() for s in sync_both.skipped)
        assert not any("putRecord" in url for _, url, _, _ in pds.calls)
        assert pds.repos[(alice, LEXICON_ID)][rkey]["value"]["body"] == "Version 4 from remote"
        assert "Version 4 from local" in backend.get(topic="Sync Rule")[0].body
        backend.close()

    def test_r2_finding2_fresh_checkout_protects_existing_remote_record(self, tmp_path):
        pds = MockPdsServer()
        alice = "did:plc:alice123456"
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=[alice],
        )
        # Machine A creates and pushes a record, then updates it remotely to a newer version
        kdir_a = tmp_path / "machine_a"
        ba = AtprotoKnowledgeBackend(str(kdir_a), cfg, transport=pds.transport)
        fp_a = Path(ba.save_active("gotcha", "sales", "Shared Rule", "Older v1", tables=["sales.a"]))
        rel_path = fp_a.relative_to(ba.root)
        push_a = ba.push(allow_public=True)
        rkey = push_a.pushed[0].rkey
        remote_newer = dict(pds.repos[(alice, LEXICON_ID)][rkey]["value"])
        remote_newer["body"] = "Newer remote v2"
        pds.seed_record(alice, rkey, remote_newer)
        ba.close()

        # Machine B has a fresh checkout (NO _sync/atproto_state.json) with Older v1 at the same path
        kdir_b = tmp_path / "machine_b"
        fp_b = kdir_b / rel_path
        fp_b.parent.mkdir(parents=True, exist_ok=True)
        fp_b.write_text(fp_a.read_text(encoding="utf-8"), encoding="utf-8")

        bb = AtprotoKnowledgeBackend(str(kdir_b), cfg, transport=pds.transport)
        assert not bb.sync_state_path.exists()

        # Bidirectional sync detects conflict instead of silently overwriting remote v2
        pds.calls.clear()
        sync_rep = bb.sync(allow_public=True)
        assert sync_rep.pushed == []
        assert sync_rep.pulled == []
        assert any("conflict" in s.reason.lower() for s in sync_rep.skipped)
        assert not any("putRecord" in url for _, url, _, _ in pds.calls)
        assert pds.repos[(alice, LEXICON_ID)][rkey]["value"]["body"] == "Newer remote v2"
        assert "Older v1" in fp_b.read_text(encoding="utf-8")

        # Direct push() on fresh checkout ALSO sends swapRecord=null and fails with InvalidSwap conflict
        pds.calls.clear()
        push_rep = bb.push(allow_public=True)
        put_bodies = [body for _, url, _, body in pds.calls if "putRecord" in url]
        assert len(put_bodies) == 1
        assert put_bodies[0] is not None
        assert "swapRecord" in put_bodies[0] and put_bodies[0]["swapRecord"] is None
        assert push_rep.pushed == []
        assert any("invalidswap" in s.reason.lower() for s in push_rep.skipped)
        assert pds.repos[(alice, LEXICON_ID)][rkey]["value"]["body"] == "Newer remote v2"
        bb.close()

    # --- Finding 3: Pruning never destroys remotely modified, deprecated, or malformed data ---

    def test_r2_finding3_push_prune_uses_swap_record_and_protects_deprecated_or_invalid_local(
        self, tmp_path
    ):
        pds = MockPdsServer()
        alice = "did:plc:alice123456"
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=[alice],
        )
        backend = AtprotoKnowledgeBackend(str(tmp_path / "k"), cfg, transport=pds.transport)
        fp_del = Path(
            backend.save_active("gotcha", "sales", "Remotely Edited", "v1", tables=["sales.a"])
        )
        fp_dep = Path(
            backend.save_active("gotcha", "sales", "To Deprecate", "v1", tables=["sales.b"])
        )
        fp_bad = Path(
            backend.save_active("gotcha", "sales", "Bad Status File", "v1", tables=["sales.c"])
        )
        push1 = backend.push(allow_public=True)
        rkey_by_title = {item.title: item.rkey for item in push1.pushed}
        rkey_del = rkey_by_title["Remotely Edited"]
        rkey_dep = rkey_by_title["To Deprecate"]
        rkey_bad = rkey_by_title["Bad Status File"]

        # 3a. Mark local file deprecated (include_deprecated=False) -> prune MUST NOT delete remote!
        backend.deprecate("To Deprecate")
        push_dep = backend.push(allow_public=True, prune_remote=True)
        assert push_dep.deleted == []
        assert rkey_dep in pds.repos[(alice, LEXICON_ID)]
        assert fp_dep.exists()

        # 3b. Modify remote record for `Remotely Edited`, delete its local file, and prune:
        # Both sync(prune_remote=True) and push(prune_remote=True) MUST detect CID/InvalidSwap conflict!
        remote_v2 = dict(pds.repos[(alice, LEXICON_ID)][rkey_del]["value"])
        remote_v2["body"] = "Newer remote version"
        pds.seed_record(alice, rkey_del, remote_v2)
        fp_del.unlink()

        pds.calls.clear()
        sync_prune = backend.sync(allow_public=True, prune_remote=True)
        assert sync_prune.deleted == []
        assert not any("deleteRecord" in url for _, url, _, _ in pds.calls)
        assert any("conflict" in s.reason.lower() for s in sync_prune.skipped)
        assert rkey_del in pds.repos[(alice, LEXICON_ID)]

        pds.calls.clear()
        push_prune = backend.push(allow_public=True, prune_remote=True)
        del_bodies = [body for _, url, _, body in pds.calls if "deleteRecord" in url]
        assert len(del_bodies) == 1
        assert del_bodies[0] is not None and "swapRecord" in del_bodies[0]
        assert push_prune.deleted == []
        assert any("invalidswap" in s.reason.lower() for s in push_prune.skipped)
        assert rkey_del in pds.repos[(alice, LEXICON_ID)]

        # 3c. Invalid status on local file aborts pruning and records error (never deletes remote)
        fp_bad.write_text(
            fp_bad.read_text(encoding="utf-8").replace("status: active", "status: bogus_status"),
            encoding="utf-8",
        )
        push_bad = backend.push(allow_public=True, prune_remote=True)
        assert push_bad.errors
        assert push_bad.deleted == []
        assert rkey_bad in pds.repos[(alice, LEXICON_ID)]
        backend.close()

    def test_r2_finding3_pull_prune_aborted_when_records_contains_malformed_item(self, tmp_path):
        bob = "did:plc:bob987654"
        pds = MockPdsServer()
        pds.seed_record(
            bob,
            "sales--keep-me",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Keep Cached Rule",
                "status": "active",
                "body": "Important cached content.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            allowed_dids=[bob],
        )
        kdir = tmp_path / "k_malformed_pull"
        b1 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep1 = b1.pull()
        assert len(rep1.pulled) == 1
        cached_path = b1.root / rep1.pulled[0].filepath
        assert cached_path.exists()
        b1.close()

        # Malformed listRecords payload `{"records": [{}]}` MUST mark errors and NOT prune cache!
        def malformed_transport(method, url, headers, body, timeout):
            return XrpcResponse(200, {"records": [{}]})

        b2 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=malformed_transport)
        rep2 = b2.pull()
        assert rep2.errors
        assert rep2.deleted == []
        assert any("malformed" in w.lower() for w in rep2.warnings)
        assert cached_path.exists()
        b2.close()

    # --- Finding 4: Auth errors never echo server error/message (real loopback HTTP server) ---

    def test_r2_finding4_auth_errors_never_echo_password_from_real_loopback_pds(
        self, tmp_path, monkeypatch
    ):
        synthetic_pw = "SyntheticSecretPass_987654321"

        class EchoPasswordAuthHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                payload = json.dumps(
                    {"error": synthetic_pw, "message": f"bad password: {synthetic_pw}"}
                ).encode("utf-8")
                self.send_response(401)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):
                return

        server = http.server.HTTPServer(("127.0.0.1", 0), EchoPasswordAuthHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            # 4a. urllib_xrpc_transport + AtprotoXrpcClient.create_session
            client = AtprotoXrpcClient(f"http://127.0.0.1:{port}")
            with pytest.raises(AtprotoAuthError) as exc_info:
                client.create_session("alice.example.org", synthetic_pw)
            assert synthetic_pw not in str(exc_info.value)
            assert "HTTP 401" in str(exc_info.value)

            # 4b. Custom transport returning 401 echoing password in error & message
            def custom_echo_transport(method, url, headers, body, timeout):
                return XrpcResponse(401, {"error": synthetic_pw, "message": synthetic_pw})

            client_custom = AtprotoXrpcClient(
                "https://pds.example.org", transport=custom_echo_transport
            )
            with pytest.raises(AtprotoAuthError) as exc_custom:
                client_custom.create_session("alice.example.org", synthetic_pw)
            assert synthetic_pw not in str(exc_custom.value)

            # 4c. End-to-end CLI `knowledge push --yes` against real loopback server
            kdir = tmp_path / "k_cli_auth"
            store = LocalMarkdownBackend(str(kdir))
            store.save_active("gotcha", "sales", "Rule", "Body", tables=["sales.orders"])
            store.close()
            cfg_file = tmp_path / "auth_cli.yaml"
            cfg_file.write_text(
                yaml.safe_dump(
                    {
                        "knowledge_dir": str(kdir),
                        "atproto": {
                            "enabled": True,
                            "pds_url": f"http://127.0.0.1:{port}",
                            "did": "did:plc:alice123456",
                            "handle": "alice.example.org",
                        },
                    }
                )
            )
            monkeypatch.setenv("SQLKEEPER_ATPROTO_APP_PASSWORD", synthetic_pw)
            runner = CliRunner()
            res = runner.invoke(cli, ["--config", str(cfg_file), "knowledge", "push", "--yes"])
            assert res.exit_code == 1
            assert synthetic_pw not in res.output
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    # --- Finding 5: putRecord MUST require valid non-empty uri and cid ---

    @pytest.mark.parametrize(
        "bad_put_body",
        [
            {},
            {"uri": f"at://did:plc:alice123456/{LEXICON_ID}/placeholder"},
            {"uri": f"at://did:plc:alice123456/{LEXICON_ID}/placeholder", "cid": ""},
            {"cid": "bafyreimockcid0001"},
        ],
    )
    def test_r2_finding5_put_record_rejects_missing_uri_or_cid_without_persisting_state(
        self, tmp_path, bad_put_body
    ):
        def incomplete_put_transport(method, url, headers, body, timeout):
            if url.endswith("createSession"):
                return XrpcResponse(
                    200,
                    {
                        "did": "did:plc:alice123456",
                        "handle": "alice.example.org",
                        "accessJwt": "secret-access-jwt-token",
                    },
                )
            resp_body = dict(bad_put_body)
            if "uri" in resp_body and body and "rkey" in body:
                resp_body["uri"] = f"at://did:plc:alice123456/{LEXICON_ID}/{body['rkey']}"
            return XrpcResponse(200, resp_body)

        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did="did:plc:alice123456",
            handle="alice.example.org",
            app_password="app-pass-1234",
        )
        backend = AtprotoKnowledgeBackend(
            str(tmp_path / "k_missing_ids"), cfg, transport=incomplete_put_transport
        )
        backend.save_active("gotcha", "sales", "Rule", "Body", tables=["sales.orders"])
        with pytest.raises(AtprotoTransportError):
            backend.push(allow_public=True)
        assert not backend.sync_state_path.exists()
        backend.close()

    # --- Finding 6: Offline reads filter cached remotes by active PDS boundary ---

    def test_r2_finding6_offline_reads_do_not_cross_pds_boundaries(self, tmp_path):
        kdir = tmp_path / "k_pds_boundary"
        did = "did:plc:sharedauthor1"
        pds_a = MockPdsServer()
        pds_a.seed_record(
            did,
            "sales--pds-a-only",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "PDS A Orders Guardrail",
                "tables": ["sales.pds_a_orders"],
                "partition_by": ["order_date"],
                "status": "active",
                "body": "Always filter sales.pds_a_orders by order_date.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        cfg_a = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds-a.example.org",
            allowed_dids=[did],
        )
        ba = AtprotoKnowledgeBackend(str(kdir), cfg_a, transport=pds_a.transport)
        assert len(ba.pull().pulled) == 1
        assert [e.title for e in ba.search("pds_a_orders")] == ["PDS A Orders Guardrail"]
        assert ba.get_known_tables() == ["sales.pds_a_orders"]
        assert [r.table for r in ba.get_table_rules()] == ["sales.pds_a_orders"]
        ba.close()

        # Switch Config to PDS B (empty PDS) with the exact same DID allowlist
        cfg_b_obj = Config(
            dialect="postgres",
            knowledge_dir=str(kdir),
            atproto=AtprotoKnowledgeConfig(
                enabled=True,
                pds_url="https://pds-b.example.org",
                allowed_dids=[did],
            ),
        )
        bb = create_knowledge_backend(cfg_b_obj)
        assert bb.search("pds_a_orders") == []
        assert bb.get() == []
        assert bb.get_known_tables() == []
        assert bb.get_table_rules() == []
        bb.close()

        # CLI `sqlkeeper check` under PDS B must NOT see PDS A's guardrail rules
        cfg_b_file = tmp_path / "pds_b.yaml"
        cfg_b_file.write_text(
            yaml.safe_dump(
                {
                    "dialect": "postgres",
                    "knowledge_dir": str(kdir),
                    "atproto": {
                        "enabled": True,
                        "pds_url": "https://pds-b.example.org",
                        "allowed_dids": [did],
                    },
                }
            )
        )
        runner = CliRunner()
        res_check = runner.invoke(
            cli,
            [
                "--config",
                str(cfg_b_file),
                "check",
                "SELECT * FROM sales.pds_a_orders",
                "--json",
            ],
        )
        assert res_check.exit_code == 0, res_check.output
        assert "order_date" not in res_check.output

        # MCP tools under PDS B must NOT see PDS A's cached entries
        async def _check_mcp_pds_b():
            server = create_server(cfg_b_obj)
            out = await server.call_tool("get_knowledge", {"topic": "pds_a_orders"})
            content = out.content if hasattr(out, "content") else out[0]
            text = "\n".join(getattr(c, "text", str(c)) for c in content)
            assert "PDS A Orders Guardrail" not in text

        asyncio.run(_check_mcp_pds_b())

    # --- Finding 7: Public confirmation strictly requires bool (rejects string "false") ---

    def test_r2_finding7_public_confirmation_rejects_string_false(self, tmp_path):
        pds = MockPdsServer()
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://bsky.social",
            did="did:plc:alice123456",
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=["did:plc:alice123456"],
        )
        backend = AtprotoKnowledgeBackend(str(tmp_path / "k_bool"), cfg, transport=pds.transport)
        backend.save_active("gotcha", "sales", "Rule", "Body", tables=["sales.orders"])

        with pytest.raises(TypeError, match="allow_public"):
            backend.push(allow_public="false")  # type: ignore[arg-type]
        with pytest.raises(TypeError, match="allow_public"):
            backend.sync(allow_public="false")  # type: ignore[arg-type]
        assert pds.calls == []

        # Mutating config.allow_public_push to string "false" is also rejected at the gate
        cfg.allow_public_push = "false"  # type: ignore[assignment]
        with pytest.raises(TypeError, match="allow_public_push"):
            backend.push()
        assert pds.calls == []

        # Config loading parses string "false" to bool False and blocks push with confirmation error
        cfg_loaded = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://bsky.social",
            did="did:plc:alice123456",
            handle="alice.example.org",
            app_password="app-pass-1234",
            allow_public_push="false",  # type: ignore[arg-type]
        )
        assert cfg_loaded.allow_public_push is False
        backend2 = AtprotoKnowledgeBackend(
            str(tmp_path / "k_bool"), cfg_loaded, transport=pds.transport
        )
        with pytest.raises(PublicPublishConfirmationRequired):
            backend2.push()
        assert pds.calls == []
        backend.close()
        backend2.close()

    # --- Finding 8: Strict RFC 3339 timestamps and Lexicon columns/table_rules shapes ---

    def test_r2_finding8_strict_rfc3339_timestamps_and_lexicon_columns_table_rules(self):
        base = {
            "$type": LEXICON_ID,
            "type": "gotcha",
            "domain": "sales",
            "title": "Lexicon Validation Test",
            "status": "active",
            "body": "Body text.",
            "updatedAt": "2026-03-01T00:00:00Z",
        }
        assert validate_lexicon_record(base) == []

        # 8a. Invalid timezone offsets & invalid calendar dates MUST be rejected
        for bad_ts in (
            "2026-03-01T00:00:00+00:75",
            "2026-03-01T00:00:00+25:00",
            "2026-03-01T00:00:00-24:00",
            "2026-03-01T00:00:00+00:60",
            "2026-02-29T00:00:00Z",
            "2026-02-30T00:00:00Z",
            "2026-04-31T00:00:00Z",
        ):
            rec = {**base, "updatedAt": bad_ts}
            errs = validate_lexicon_record(rec)
            assert any("updatedAt" in e for e in errs), f"Expected rejection for {bad_ts}"

        for good_ts in (
            "2026-03-01T12:30:45+05:30",
            "2024-02-29T23:59:59Z",
            "2026-03-01T00:00:00.123456Z",
        ):
            assert validate_lexicon_record({**base, "updatedAt": good_ts}) == []

        # 8b. Bare list columns, untyped dict columns, and mapping-shaped table_rules MUST be rejected
        assert any(
            "columns" in e
            for e in validate_lexicon_record({**base, "columns": ["order_id", "amount"]})
        )
        assert any(
            "columns" in e
            for e in validate_lexicon_record({**base, "columns": {"items": ["order_id"]}})
        )
        assert any(
            "columns" in e
            for e in validate_lexicon_record(
                {**base, "columns": {"sales.orders": ["order_id"]}}
            )
        )
        assert any(
            "table_rules" in e
            for e in validate_lexicon_record(
                {
                    **base,
                    "tables": ["sales.orders"],
                    "table_rules": {"sales.orders": {"partition_by": ["order_date"]}},
                }
            )
        )

        # Valid Lexicon shapes pass validation cleanly
        valid_lexicon = {
            **base,
            "tables": ["sales.orders"],
            "table_rules": [{"table": "sales.orders", "partition_by": ["order_date"]}],
            "columns": {"$type": f"{LEXICON_ID}#columnList", "items": ["order_id", "order_date"]},
        }
        assert validate_lexicon_record(valid_lexicon) == []

    # --- Finding 9: Push preflight rejects symlinked remotes/ BEFORE network calls ---

    def test_r2_finding9_push_preflight_rejects_symlinked_remotes_before_network(self, tmp_path):
        pds = MockPdsServer()
        outside = tmp_path / "outside_remotes"
        outside.mkdir()
        kdir = tmp_path / "k_sym_remotes"
        kdir.mkdir()
        (kdir / "remotes").symlink_to(outside)

        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did="did:plc:alice123456",
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=["did:plc:alice123456"],
        )
        backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        with pytest.raises(ValueError, match="symlink"):
            backend.push(allow_public=True)
        with pytest.raises(ValueError, match="symlink"):
            backend.push(dry_run=True)
        with pytest.raises(ValueError, match="symlink"):
            backend.sync(allow_public=True, push_only=True)
        assert pds.calls == []
        backend.close()

    # --- Finding 10: CLI prints sync errors & conflicts and exits non-zero (human & --json) ---

    def test_r2_finding10_cli_reports_errors_and_conflicts_and_exits_nonzero(
        self, tmp_path, monkeypatch
    ):
        pds = MockPdsServer()
        alice = "did:plc:alice123456"
        kdir = tmp_path / "k_cli_err"
        store = LocalMarkdownBackend(str(kdir))
        store.save_active("gotcha", "sales", "Good Rule", "Good body", tables=["sales.orders"])
        store.close()
        # Add a malformed local file under domains/
        bad_file = kdir / "domains" / "sales" / "broken.md"
        bad_file.write_text("---\ntype: [unterminated\n---\n# Broken\n", encoding="utf-8")

        cfg_file = tmp_path / "cli_err.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "knowledge_dir": str(kdir),
                    "atproto": {
                        "enabled": True,
                        "pds_url": "https://pds.example.org",
                        "did": alice,
                        "handle": "alice.example.org",
                        "allowed_dids": [alice],
                    },
                }
            )
        )
        monkeypatch.setenv("SQLKEEPER_ATPROTO_APP_PASSWORD", "app-pass-1234")
        runner = CliRunner()

        with patch("sqlkeeper.knowledge.atproto.urllib_xrpc_transport", side_effect=pds.transport):
            # 10a. Push with malformed local file -> prints errors and exits 1 in BOTH human & --json
            res_human = runner.invoke(cli, ["--config", str(cfg_file), "knowledge", "push", "--yes"])
            assert res_human.exit_code == 1
            assert "Errors:" in res_human.output
            assert "broken.md" in res_human.output

            res_json = runner.invoke(
                cli, ["--config", str(cfg_file), "knowledge", "push", "--yes", "--json"]
            )
            assert res_json.exit_code == 1
            payload = json.loads(res_json.output)
            assert payload["errors"]
            assert any("broken.md" in e for e in payload["errors"])

        # Remove broken file, test pull with malformed remote item -> prints errors & exits 1
        bad_file.unlink()
        with patch(
            "sqlkeeper.knowledge.atproto.urllib_xrpc_transport",
            side_effect=lambda *args, **kwargs: XrpcResponse(200, {"records": [{}]}),
        ):
            res_pull_human = runner.invoke(cli, ["--config", str(cfg_file), "knowledge", "pull"])
            assert res_pull_human.exit_code == 1
            assert "Errors:" in res_pull_human.output

            res_pull_json = runner.invoke(
                cli, ["--config", str(cfg_file), "knowledge", "pull", "--json"]
            )
            assert res_pull_json.exit_code == 1
            pull_payload = json.loads(res_pull_json.output)
            assert pull_payload["errors"]

        # 10c. Sync with conflict -> prints Conflicts and exits 1 in BOTH human & --json
        with patch("sqlkeeper.knowledge.atproto.urllib_xrpc_transport", side_effect=pds.transport):
            # Modify remote AND local to create a real conflict
            rkey = next(iter(pds.repos[(alice, LEXICON_ID)].keys()))
            rem_rec = dict(pds.repos[(alice, LEXICON_ID)][rkey]["value"])
            rem_rec["body"] = "Remote diverged"
            pds.seed_record(alice, rkey, rem_rec)
            s2 = LocalMarkdownBackend(str(kdir))
            s2.update_entry("Good Rule", "Local diverged")
            s2.close()

            res_sync_human = runner.invoke(
                cli, ["--config", str(cfg_file), "knowledge", "sync", "--yes"]
            )
            assert res_sync_human.exit_code == 1
            assert "Conflicts:" in res_sync_human.output

            res_sync_json = runner.invoke(
                cli, ["--config", str(cfg_file), "knowledge", "sync", "--yes", "--json"]
            )
            assert res_sync_json.exit_code == 1
            sync_payload = json.loads(res_sync_json.output)
            assert any("conflict" in s["reason"].lower() for s in sync_payload["skipped"])


class TestRound3ReviewRegressions:
    """Targeted regression tests for all 6 Codex round-3 review findings on PR #48."""

    # --- Finding 1: Invalid or mismatched listRecords items record errors & suppress cache pruning ---

    @pytest.mark.parametrize(
        "case_name,bad_item_factory",
        [
            (
                "empty_value",
                lambda did: {
                    "uri": f"at://{did}/{LEXICON_ID}/sales--keep-me",
                    "cid": "bafyreimockcid9001",
                    "value": {},
                },
            ),
            (
                "invalid_timestamp",
                lambda did: {
                    "uri": f"at://{did}/{LEXICON_ID}/sales--keep-me",
                    "cid": "bafyreimockcid9002",
                    "value": {
                        "$type": LEXICON_ID,
                        "type": "gotcha",
                        "domain": "sales",
                        "title": "Bad Timestamp",
                        "status": "active",
                        "body": "Body.",
                        "updatedAt": "not-a-valid-rfc3339-timestamp",
                    },
                },
            ),
            (
                "mismatched_did",
                lambda did: {
                    "uri": f"at://did:plc:otherattacker1/{LEXICON_ID}/sales--keep-me",
                    "cid": "bafyreimockcid9003",
                    "value": {
                        "$type": LEXICON_ID,
                        "type": "gotcha",
                        "domain": "sales",
                        "title": "Wrong DID",
                        "status": "active",
                        "body": "Body.",
                        "updatedAt": "2026-03-01T00:00:00Z",
                    },
                },
            ),
            (
                "mismatched_collection",
                lambda did: {
                    "uri": f"at://{did}/com.example.other.collection/sales--keep-me",
                    "cid": "bafyreimockcid9004",
                    "value": {
                        "$type": "com.example.other.collection",
                        "type": "gotcha",
                        "domain": "sales",
                        "title": "Wrong Collection",
                        "status": "active",
                        "body": "Body.",
                        "updatedAt": "2026-03-01T00:00:00Z",
                    },
                },
            ),
        ],
    )
    def test_r3_finding1_invalid_or_mismatched_list_records_records_error_and_suppresses_pruning(
        self, tmp_path, case_name, bad_item_factory
    ):
        bob = "did:plc:bob987654"
        pds = MockPdsServer()
        pds.seed_record(
            bob,
            "sales--keep-me",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Important Cached Rule",
                "tables": ["sales.orders"],
                "partition_by": ["order_date"],
                "space": "space:team-a",
                "status": "active",
                "body": "Must not be pruned on invalid/mismatched listRecords.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )

        # Test both unscoped and space-scoped pull so space filtering never bypasses validation
        for cfg_space in ("", "space:team-a"):
            kdir = tmp_path / f"k_{case_name}_{cfg_space or 'unscoped'}"
            cfg = AtprotoKnowledgeConfig(
                enabled=True,
                pds_url="https://pds.example.org",
                allowed_dids=[bob],
                space=cfg_space,
            )
            b1 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
            rep1 = b1.pull()
            assert len(rep1.pulled) == 1
            cached_path = b1.root / rep1.pulled[0].filepath
            assert cached_path.exists()
            b1.close()

            bad_item = bad_item_factory(bob)

            def corrupt_transport(method, url, headers, body, timeout, item=bad_item):
                return XrpcResponse(200, {"records": [item]})

            b2 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=corrupt_transport)
            rep2 = b2.pull()
            assert rep2.errors, f"Expected report.errors for case={case_name}, space={cfg_space!r}"
            assert rep2.deleted == [], (
                f"Expected cache pruning suppressed for case={case_name}, space={cfg_space!r}"
            )
            assert any("pruning" in w.lower() for w in rep2.warnings)
            assert cached_path.exists()
            assert len(b2.get(domain="sales")) == 1
            b2.close()

    # --- Finding 2: Session validation never exposes credentials in malformed HTTP 200 responses ---

    def test_r3_finding2_create_session_200_malformed_never_exposes_password(
        self, tmp_path, monkeypatch
    ):
        synthetic_pw = "SyntheticSecretPass_R3_884422"

        current_response: dict[str, Any] = {"did": synthetic_pw, "accessJwt": "tok"}

        class Malformed200AuthHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                length = int(self.headers.get("Content-Length", "0"))
                _ = self.rfile.read(length)
                payload = json.dumps(current_response).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format, *args):
                return

        server = http.server.HTTPServer(("127.0.0.1", 0), Malformed200AuthHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            client = AtprotoXrpcClient(f"http://127.0.0.1:{port}")

            # 2a. HTTP 200 {"did": "<synthetic_password>", "accessJwt": "tok"}
            with pytest.raises(AtprotoAuthError) as exc_info:
                client.create_session("alice.example.org", synthetic_pw)
            assert synthetic_pw not in str(exc_info.value)
            assert "invalid session response" in str(exc_info.value).lower()

            # 2b. HTTP 200 with control chars / invalid refreshJwt or handle echoing password
            for bad_body in (
                {"did": "did:plc:alice123456", "accessJwt": f"tok\n{synthetic_pw}"},
                {
                    "did": "did:plc:alice123456",
                    "accessJwt": "tok",
                    "refreshJwt": f"bad\n{synthetic_pw}",
                },
                {
                    "did": "did:plc:alice123456",
                    "accessJwt": "tok",
                    "handle": f"bad\n{synthetic_pw}",
                },
            ):
                current_response.clear()
                current_response.update(bad_body)
                with pytest.raises(AtprotoAuthError) as exc_bad:
                    client.create_session("alice.example.org", synthetic_pw)
                assert synthetic_pw not in str(exc_bad.value)

            # 2c. End-to-end CLI `knowledge push --yes` with HTTP 200 {"did": "<pw>", "accessJwt": "tok"}
            current_response.clear()
            current_response.update({"did": synthetic_pw, "accessJwt": "tok"})
            kdir = tmp_path / "k_cli_200_auth"
            store = LocalMarkdownBackend(str(kdir))
            store.save_active("gotcha", "sales", "Rule", "Body", tables=["sales.orders"])
            store.close()
            cfg_file = tmp_path / "auth_200_cli.yaml"
            cfg_file.write_text(
                yaml.safe_dump(
                    {
                        "knowledge_dir": str(kdir),
                        "atproto": {
                            "enabled": True,
                            "pds_url": f"http://127.0.0.1:{port}",
                            "did": "did:plc:alice123456",
                            "handle": "alice.example.org",
                        },
                    }
                )
            )
            monkeypatch.setenv("SQLKEEPER_ATPROTO_APP_PASSWORD", synthetic_pw)
            runner = CliRunner()
            res = runner.invoke(cli, ["--config", str(cfg_file), "knowledge", "push", "--yes"])
            assert res.exit_code == 1
            assert synthetic_pw not in res.output

            # 2d. Valid DID syntax echoing password (did:plc:<pw>) mismatching configured DID
            current_response.clear()
            current_response.update(
                {
                    "did": f"did:plc:{synthetic_pw}",
                    "accessJwt": "tok",
                }
            )
            res_did_mismatch = runner.invoke(
                cli, ["--config", str(cfg_file), "knowledge", "push", "--yes"]
            )
            assert res_did_mismatch.exit_code == 1
            assert synthetic_pw not in res_did_mismatch.output
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2)

    # --- Finding 3: Successful remote delete also removes cached file & pulled state ---

    def test_r3_finding3_sync_prune_remote_removes_cached_file_and_pulled_state(self, tmp_path):
        pds = MockPdsServer()
        alice = "did:plc:alice123456"
        kdir = tmp_path / "k_prune_cache"
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=[alice],
        )
        backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        fp = Path(
            backend.save_active(
                "gotcha",
                "sales",
                "Temporary Orders Guardrail",
                "Always filter sales.temp_orders by order_date.",
                tables=["sales.temp_orders"],
                partition_by=["order_date"],
            )
        )
        push_rep = backend.push(allow_public=True)
        assert len(push_rep.pushed) == 1
        rkey = push_rep.pushed[0].rkey
        assert rkey in pds.repos[(alice, LEXICON_ID)]

        # Delete local authored file and run bidirectional sync(prune_remote=True)
        fp.unlink()
        sync_rep = backend.sync(allow_public=True, prune_remote=True)
        assert len(sync_rep.deleted) == 1
        assert sync_rep.deleted[0].action == "deleted"
        assert sync_rep.deleted[0].rkey == rkey
        assert rkey not in pds.repos[(alice, LEXICON_ID)]

        # Cached file under .sqlkeeper/remotes/ and pulled-state entry MUST be removed
        remaining_remote_files = (
            list(backend.remotes_dir.rglob("*.md")) if backend.remotes_dir.exists() else []
        )
        assert remaining_remote_files == []
        state = json.loads(backend.sync_state_path.read_text(encoding="utf-8"))
        assert state["pushed"] == {}
        assert state["pulled"] == {}

        # Current backend AND reopened backend MUST NOT return the deleted record or its guardrail
        assert backend.get() == []
        assert backend.get_table_rules() == []
        backend.close()

        reopened = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        assert reopened.get() == []
        assert reopened.search("temp_orders") == []
        assert reopened.get_known_tables() == []
        assert reopened.get_table_rules() == []
        reopened.close()

    # --- Finding 4: Space partitioning uses record's effective space consistently ---

    def test_r3_finding4_frontmatter_space_partitioning_sync_update_and_conflict(self, tmp_path):
        pds = MockPdsServer()
        alice = "did:plc:alice123456"
        kdir = tmp_path / "k_fm_space"
        # Configured space is empty ("") while the Markdown file defines `space: team`
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=[alice],
            space="",
        )
        dom_dir = kdir / "domains" / "sales"
        dom_dir.mkdir(parents=True, exist_ok=True)
        local_fp = dom_dir / "team_rule.md"
        local_fp.write_text(
            "---\n"
            "type: gotcha\n"
            "domain: sales\n"
            "space: team\n"
            "status: active\n"
            "confidence: high\n"
            "tables:\n"
            "  - sales.team_orders\n"
            "---\n"
            "# Team Space Rule\n\n"
            "Version 1 in team space.\n",
            encoding="utf-8",
        )

        backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        push_rep = backend.push(allow_public=True)
        assert len(push_rep.pushed) == 1
        rkey = push_rep.pushed[0].rkey
        expected_rkey = derive_rkey("domains/sales/team_rule.md", domain="sales", space="team")
        assert rkey == expected_rkey
        assert push_rep.pushed[0].space == "team"

        # Verify pushed sync state uses effective space "team"
        state = json.loads(backend.sync_state_path.read_text(encoding="utf-8"))
        assert len(state["pushed"]) == 1
        pushed_meta = next(iter(state["pushed"].values()))
        assert pushed_meta["space"] == "team"
        assert '"team"' in next(iter(state["pushed"].keys()))

        # 4a. Remote-only edit produces a clean in-place update (NO duplicate remote cache entry!)
        remote_v2 = dict(pds.repos[(alice, LEXICON_ID)][rkey]["value"])
        remote_v2["body"] = "Version 2 from remote in team space."
        pds.seed_record(alice, rkey, remote_v2)

        pds.calls.clear()
        sync_remote = backend.sync(allow_public=True)
        assert len(sync_remote.pulled) == 1
        assert sync_remote.pulled[0].action == "updated"
        assert sync_remote.pulled[0].filepath == "domains/sales/team_rule.md"
        assert sync_remote.pushed == []
        assert not any("putRecord" in url for _, url, _, _ in pds.calls)
        active_entries = backend.get(domain="sales")
        assert len(active_entries) == 1
        assert "Version 2 from remote in team space." in active_entries[0].body
        assert active_entries[0].space == "team"
        cached_files = (
            list(backend.remotes_dir.rglob("*.md")) if backend.remotes_dir.exists() else []
        )
        assert cached_files == []

        # 4b. Divergent local + remote edit reports conflict (NEVER two active versions!)
        remote_v3 = dict(pds.repos[(alice, LEXICON_ID)][rkey]["value"])
        remote_v3["body"] = "Version 3 from remote."
        pds.seed_record(alice, rkey, remote_v3)
        backend.update_entry("Team Space Rule", "Version 3 from local.")

        pds.calls.clear()
        sync_conflict = backend.sync(allow_public=True)
        assert sync_conflict.pulled == []
        assert sync_conflict.pushed == []
        assert any("conflict" in s.reason.lower() for s in sync_conflict.skipped)
        assert not any("putRecord" in url for _, url, _, _ in pds.calls)
        assert len(backend.get(domain="sales")) == 1
        cached_files_after = (
            list(backend.remotes_dir.rglob("*.md")) if backend.remotes_dir.exists() else []
        )
        assert cached_files_after == []
        backend.close()

    # --- Finding 5: Remote-only update omitting optional `created` does NOT trigger unintended push ---

    def test_r3_finding5_remote_update_without_optional_created_does_not_repush(self, tmp_path):
        pds = MockPdsServer()
        alice = "did:plc:alice123456"
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=[alice],
        )

        # 5a. Direct conversion preserves omitted `created` (never fabricates today's date)
        fm_no_created, _, _ = atproto_record_to_entry_parts(
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "No Created Date",
                "status": "active",
                "body": "Body without created field.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
            repo_did=alice,
            rkey="sales--no-created",
        )
        assert "created" not in fm_no_created

        # 5b. Full sync round-trip when remote update omits optional `created` and `validated`
        backend = AtprotoKnowledgeBackend(str(tmp_path / "k_no_created"), cfg, transport=pds.transport)
        fp = Path(
            backend.save_active(
                "gotcha", "sales", "Optional Created Rule", "Initial local body.", tables=["sales.a"]
            )
        )
        push1 = backend.push(allow_public=True)
        rkey = push1.pushed[0].rkey

        remote_without_created = {
            "$type": LEXICON_ID,
            "type": "gotcha",
            "domain": "sales",
            "title": "Optional Created Rule",
            "tables": ["sales.a"],
            "status": "active",
            "confidence": "medium",
            "body": "Remote update omitting optional created.",
            "updatedAt": "2026-03-02T00:00:00Z",
        }
        assert validate_lexicon_record(remote_without_created) == []
        pds.seed_record(alice, rkey, remote_without_created)

        pds.calls.clear()
        sync_rep = backend.sync(allow_public=True)
        assert len(sync_rep.pulled) == 1
        assert sync_rep.pulled[0].action == "updated"
        assert sync_rep.pushed == []
        assert not any("putRecord" in url for _, url, _, _ in pds.calls)
        assert "created:" not in fp.read_text(encoding="utf-8")
        assert "Remote update omitting optional created." in backend.get(topic="Optional Created Rule")[0].body

        # Second sync is a pure no-op (no phantom pull or push)
        pds.calls.clear()
        sync_rep2 = backend.sync(allow_public=True)
        assert sync_rep2.pulled == []
        assert sync_rep2.pushed == []
        assert not any("putRecord" in url for _, url, _, _ in pds.calls)
        backend.close()

    # --- Finding 6: Externally deleted remote record is reported as conflict, not unchanged ---

    def test_r3_finding6_externally_deleted_remote_record_reported_as_conflict(
        self, tmp_path, monkeypatch
    ):
        pds = MockPdsServer()
        alice = "did:plc:alice123456"
        kdir = tmp_path / "k_ext_del"
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=[alice],
        )
        backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        fp = Path(
            backend.save_active(
                "gotcha",
                "sales",
                "Externally Deleted Rule",
                "Stable local content.",
                tables=["sales.orders"],
            )
        )
        push1 = backend.push(allow_public=True)
        assert len(push1.pushed) == 1
        rkey = push1.pushed[0].rkey

        # Delete the remote record directly on the PDS while local file stays unchanged
        del pds.repos[(alice, LEXICON_ID)][rkey]

        # 6a. sync() MUST report a conflict (NOT "unchanged") and MUST NOT silently push
        pds.calls.clear()
        sync_rep = backend.sync(allow_public=True)
        assert sync_rep.pushed == []
        assert not any(s.action == "unchanged" for s in sync_rep.skipped)
        assert any(
            "conflict" in s.reason.lower() and "deleted externally" in s.reason.lower()
            for s in sync_rep.skipped
        )
        assert any("deleted externally" in w.lower() for w in sync_rep.warnings)
        assert not any("putRecord" in url for _, url, _, _ in pds.calls)
        assert fp.exists()

        # 6b. CLI `knowledge sync --yes` prints Conflicts and exits 1
        cfg_file = tmp_path / "ext_del_cli.yaml"
        cfg_file.write_text(
            yaml.safe_dump(
                {
                    "knowledge_dir": str(kdir),
                    "atproto": {
                        "enabled": True,
                        "pds_url": "https://pds.example.org",
                        "did": alice,
                        "handle": "alice.example.org",
                        "allowed_dids": [alice],
                    },
                }
            )
        )
        monkeypatch.setenv("SQLKEEPER_ATPROTO_APP_PASSWORD", "app-pass-1234")
        runner = CliRunner()
        with patch("sqlkeeper.knowledge.atproto.urllib_xrpc_transport", side_effect=pds.transport):
            res_cli = runner.invoke(cli, ["--config", str(cfg_file), "knowledge", "sync", "--yes"])
            assert res_cli.exit_code == 1
            assert "Conflicts:" in res_cli.output
            assert "deleted externally" in res_cli.output.lower()

        # 6c. Incomplete listing (cursor loop) MUST NOT falsely trigger external-deletion conflict
        def incomplete_list_transport(method, url, headers, body, timeout):
            if url.endswith("createSession"):
                return XrpcResponse(
                    200,
                    {
                        "did": alice,
                        "handle": "alice.example.org",
                        "accessJwt": "tok-incomplete",
                    },
                )
            return XrpcResponse(200, {"records": [], "cursor": "stuck"})

        b_inc = AtprotoKnowledgeBackend(str(kdir), cfg, transport=incomplete_list_transport)
        sync_inc = b_inc.sync(allow_public=True)
        assert not any("deleted externally" in s.reason.lower() for s in sync_inc.skipped)
        assert any(s.action == "unchanged" for s in sync_inc.skipped)
        b_inc.close()
        backend.close()


class TestRound4ReviewRegressions:
    """Targeted regression tests for all 6 Codex round-4 review findings on PR #48."""

    def test_r4_finding1_handle_only_session_rejects_reflected_password_in_valid_did(
        self, tmp_path
    ):
        secret = "synth-pass-marker-7331"
        reflected_did = f"did:web:{secret}.example.org"
        kdir = tmp_path / "k_r4_f1"
        LocalMarkdownBackend(str(kdir)).save_active(
            "gotcha", "sales", "Rule", "Body.", tables=["sales.orders"]
        )

        def malicious_transport(method, url, headers, body, timeout):
            if url.endswith("createSession"):
                return XrpcResponse(
                    200,
                    {
                        "did": reflected_did,
                        "handle": "alice.example.org",
                        "accessJwt": "tok-1",
                    },
                )
            raise AssertionError(f"Unexpected call after malicious session: {url}")

        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            handle="alice.example.org",
            app_password=secret,
        )
        backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=malicious_transport)
        with pytest.raises(AtprotoAuthError) as exc_info:
            backend.push(allow_public=True)
        assert secret not in str(exc_info.value)
        assert not (kdir / "_sync" / "atproto_state.json").exists()
        backend.close()

    def test_r4_finding2_local_space_edit_not_overwritten_by_remote_edit(self, tmp_path):
        alice = "did:plc:alice123456"
        pds = MockPdsServer()
        kdir = tmp_path / "k_r4_f2"
        (kdir / "domains" / "sales").mkdir(parents=True, exist_ok=True)
        fp = kdir / "domains" / "sales" / "orders.md"
        fp.write_text(
            "---\n"
            "type: gotcha\n"
            "domain: sales\n"
            "status: active\n"
            "space: team\n"
            "tables:\n"
            "  - sales.orders\n"
            "---\n"
            "# Orders Rule\n\nOriginal body.\n"
        )
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=[alice],
            space="team",
        )
        backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        push_rep = backend.push(allow_public=True)
        assert len(push_rep.pushed) == 1
        rkey = push_rep.pushed[0].rkey

        # Edit local frontmatter space from `team` -> `other`
        fp.write_text(fp.read_text().replace("space: team", "space: other"))

        # Independently edit remote record in `team`
        rem_rec = dict(pds.repos[(alice, LEXICON_ID)][rkey]["value"])
        rem_rec["body"] = "Remote edited body."
        pds.seed_record(alice, rkey, rem_rec)

        pull_rep = backend.pull(space="team")
        assert any("conflict" in s.reason.lower() for s in pull_rep.skipped)
        assert "space: other" in fp.read_text()
        assert "Remote edited body." not in fp.read_text()
        backend.close()

    def test_r4_finding3_remote_space_move_reports_conflict_and_no_duplicate_guardrails(
        self, tmp_path
    ):
        alice = "did:plc:alice123456"
        pds = MockPdsServer()
        kdir = tmp_path / "k_r4_f3"
        (kdir / "domains" / "sales").mkdir(parents=True, exist_ok=True)
        fp = kdir / "domains" / "sales" / "orders.md"
        fp.write_text(
            "---\n"
            "type: gotcha\n"
            "domain: sales\n"
            "status: active\n"
            "space: team\n"
            "tables:\n"
            "  - sales.orders\n"
            "partition_by:\n"
            "  - order_date\n"
            "---\n"
            "# Orders Rule\n\nTeam partition rule.\n"
        )
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=[alice],
        )
        backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        push_rep = backend.push(allow_public=True)
        assert len(push_rep.pushed) == 1
        rkey = push_rep.pushed[0].rkey

        # Move remote record to another space under the same rkey with a new partition rule
        rem_rec = dict(pds.repos[(alice, LEXICON_ID)][rkey]["value"])
        rem_rec["space"] = "other"
        rem_rec["partition_by"] = ["created_at"]
        pds.seed_record(alice, rkey, rem_rec)

        for _ in range(2):
            sync_rep = backend.sync(allow_public=True)
            assert any("conflict" in s.reason.lower() for s in sync_rep.skipped)
            assert sync_rep.pushed == []
            rules = backend.get_table_rules()
            part_cols = [c for r in rules for c in r.partition_by]
            assert part_cols == ["order_date"]
        backend.close()

    def test_r4_finding4_invalid_authority_in_excluded_space_blocks_pruning(self, tmp_path):
        bob = "did:plc:bob987654"
        pds = MockPdsServer()
        pds.seed_record(
            bob,
            "sales--keep-rule",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Keep Rule",
                "tables": ["sales.orders"],
                "partition_by": ["order_date"],
                "space": "team",
                "status": "active",
                "body": "Keep me.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        kdir = tmp_path / "k_r4_f4"
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            allowed_dids=[bob],
            space="team",
        )
        b1 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep1 = b1.pull()
        assert len(rep1.pulled) == 1
        cached_path = b1.root / rep1.pulled[0].filepath
        assert cached_path.exists()

        # Server now returns ONLY a record in an excluded space claiming another DID's authority
        def forged_auth_transport(method, url, headers, body, timeout):
            return XrpcResponse(
                200,
                {
                    "records": [
                        {
                            "uri": f"at://{bob}/{LEXICON_ID}/sales--forged",
                            "cid": "bafyreimockcidforged1",
                            "value": {
                                "$type": LEXICON_ID,
                                "type": "gotcha",
                                "domain": "sales",
                                "title": "Forged Authority",
                                "space": "excluded-space",
                                "authority": "did:plc:someoneelse999",
                                "status": "active",
                                "body": "Forged.",
                                "updatedAt": "2026-03-01T00:00:00Z",
                            },
                        }
                    ]
                },
            )

        b2 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=forged_auth_transport)
        rep2 = b2.pull()
        assert rep2.errors
        assert rep2.deleted == []
        assert cached_path.exists()
        b1.close()
        b2.close()

    def test_r4_finding5_restored_local_file_cleans_stale_cached_copy(self, tmp_path):
        alice = "did:plc:alice123456"
        pds = MockPdsServer()
        kdir = tmp_path / "k_r4_f5"
        local = LocalMarkdownBackend(str(kdir))
        fp = Path(
            local.save_active(
                "gotcha",
                "sales",
                "Orders Partition",
                "Original partition rule.",
                tables=["sales.orders"],
                partition_by=["order_date"],
            )
        )
        original_content = fp.read_text()
        local.close()

        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=[alice],
        )
        backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        push_rep = backend.push(allow_public=True)
        assert len(push_rep.pushed) == 1
        rkey = push_rep.pushed[0].rkey

        # Delete local file and pull -> writes cached copy under .sqlkeeper/remotes/
        fp.unlink()
        pull_rep = backend.pull()
        assert len(pull_rep.pulled) == 1
        cached_fp = backend.root / pull_rep.pulled[0].filepath
        assert cached_fp.exists()

        # Restore local file, edit remote, and run sync twice -> stale cached copy must be gone
        fp.write_text(original_content)
        rem_rec = dict(pds.repos[(alice, LEXICON_ID)][rkey]["value"])
        rem_rec["body"] = "Updated remote rule."
        rem_rec["partition_by"] = ["ship_date"]
        pds.seed_record(alice, rkey, rem_rec)

        for _ in range(2):
            backend.sync(allow_public=True)
            assert not cached_fp.exists()
            rules = backend.get_table_rules()
            part_cols = [c for r in rules for c in r.partition_by]
            assert part_cols == ["ship_date"]
        backend.close()

    def test_r4_finding6_cache_deletion_permission_error_is_reported_and_retained_for_retry(
        self, tmp_path, monkeypatch
    ):
        bob = "did:plc:bob987654"
        pds = MockPdsServer()
        pds.seed_record(
            bob,
            "sales--temp-rule",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Temp Rule",
                "tables": ["sales.orders"],
                "partition_by": ["order_date"],
                "status": "active",
                "body": "Temporary rule.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        kdir = tmp_path / "k_r4_f6"
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            allowed_dids=[bob],
        )
        backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep1 = backend.pull()
        assert len(rep1.pulled) == 1
        cached_fp = backend.root / rep1.pulled[0].filepath
        assert cached_fp.exists()

        # Delete remote record on PDS, simulate PermissionError on unlink
        del pds.repos[(bob, LEXICON_ID)]["sales--temp-rule"]
        real_unlink = Path.unlink

        def _deny_cached_unlink(self, *args, **kwargs):
            if self.resolve() == cached_fp.resolve():
                raise PermissionError("simulated permission denied")
            return real_unlink(self, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(Path, "unlink", _deny_cached_unlink)
            rep_fail = backend.pull()
            assert rep_fail.errors
            assert any("Failed to remove cached remote file" in e for e in rep_fail.errors)
            assert cached_fp.exists()

        # Once permissions recover, next pull removes the cached file and clears the stale rule
        rep_recover = backend.pull()
        assert rep_recover.errors == []
        assert not cached_fp.exists()
        assert backend.get_table_rules() == []
        backend.close()


class TestRound5ReviewRegressions:
    """Targeted regression tests for all 4 Codex round-5 review findings on PR #48."""

    @pytest.mark.parametrize("mode", ["cid", "malformed_uri", "error_message"])
    def test_r5_finding1_post_auth_password_reflection_rejected_and_redacted(
        self, tmp_path, mode
    ):
        alice = "did:plc:alice123456"
        secret = "post-auth-secret-9988"
        kdir = tmp_path / f"k_r5_f1_{mode}"
        LocalMarkdownBackend(str(kdir)).save_active(
            "gotcha", "sales", "Orders Rule", "Body.", tables=["sales.orders"]
        )

        def malicious_post_auth_transport(method, url, headers, body, timeout):
            if url.endswith("createSession"):
                return XrpcResponse(
                    200,
                    {"did": alice, "handle": "alice.example.org", "accessJwt": "tok-ok"},
                )
            if url.endswith("putRecord"):
                rkey = body["rkey"]
                if mode == "cid":
                    return XrpcResponse(
                        200,
                        {
                            "uri": f"at://{alice}/{LEXICON_ID}/{rkey}",
                            "cid": f"bafyrei{secret}",
                        },
                    )
                if mode == "malformed_uri":
                    return XrpcResponse(
                        200,
                        {"uri": f"invalid-uri-{secret}", "cid": "bafyreimockcid123"},
                    )
                return XrpcResponse(
                    500,
                    {"error": "InternalError", "message": f"failed for {secret}"},
                )
            return XrpcResponse(200, {"records": []})

        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            handle="alice.example.org",
            app_password=secret,
        )
        backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=malicious_post_auth_transport)
        with pytest.raises((AtprotoAuthError, AtprotoTransportError)) as exc_info:
            backend.push(allow_public=True)
        assert secret not in str(exc_info.value)
        state_file = kdir / "_sync" / "atproto_state.json"
        if state_file.exists():
            assert secret not in state_file.read_text()
        backend.close()

    def test_r5_finding2_fresh_checkout_no_duplicate_guardrails_on_pull_or_space_move(
        self, tmp_path
    ):
        alice = "did:plc:alice123456"
        pds = MockPdsServer()

        # First machine pushes a rule in `team`
        k1 = tmp_path / "k_r5_f2_orig"
        (k1 / "domains" / "sales").mkdir(parents=True, exist_ok=True)
        entry_md = (
            "---\n"
            "type: gotcha\n"
            "domain: sales\n"
            "status: active\n"
            "space: team\n"
            "tables:\n"
            "  - sales.orders\n"
            "partition_by:\n"
            "  - order_date\n"
            "---\n"
            "# Orders Partition\n\nTeam rule.\n"
        )
        (k1 / "domains" / "sales" / "orders.md").write_text(entry_md)
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=[alice],
        )
        b1 = AtprotoKnowledgeBackend(str(k1), cfg, transport=pds.transport)
        push_rep = b1.push(allow_public=True)
        rkey = push_rep.pushed[0].rkey
        b1.close()

        # 2a. Fresh checkout with NO sync state doing pull-only (unchanged space) -> no duplicate
        k_pull = tmp_path / "k_r5_f2_pull"
        (k_pull / "domains" / "sales").mkdir(parents=True, exist_ok=True)
        (k_pull / "domains" / "sales" / "orders.md").write_text(entry_md)
        b_pull = AtprotoKnowledgeBackend(str(k_pull), cfg, transport=pds.transport)
        pull_rep = b_pull.pull()
        assert pull_rep.pulled == []
        assert [c for r in b_pull.get_table_rules() for c in r.partition_by] == ["order_date"]
        b_pull.close()

        # 2b. Remote moves to `other` space; fresh checkout runs sync twice -> conflict, no duplicates
        rem_rec = dict(pds.repos[(alice, LEXICON_ID)][rkey]["value"])
        rem_rec["space"] = "other"
        rem_rec["partition_by"] = ["ship_date"]
        pds.seed_record(alice, rkey, rem_rec)

        k_fresh = tmp_path / "k_r5_f2_fresh"
        (k_fresh / "domains" / "sales").mkdir(parents=True, exist_ok=True)
        (k_fresh / "domains" / "sales" / "orders.md").write_text(entry_md)
        b_fresh = AtprotoKnowledgeBackend(str(k_fresh), cfg, transport=pds.transport)
        for _ in range(2):
            sync_rep = b_fresh.sync(allow_public=True)
            assert any("conflict" in s.reason.lower() for s in sync_rep.skipped)
            assert sync_rep.pushed == []
            assert [c for r in b_fresh.get_table_rules() for c in r.partition_by] == ["order_date"]
        b_fresh.close()

    def test_r5_finding3_scoped_sync_reports_conflict_when_remote_moves_space(self, tmp_path):
        alice = "did:plc:alice123456"
        pds = MockPdsServer()
        kdir = tmp_path / "k_r5_f3"
        (kdir / "domains" / "sales").mkdir(parents=True, exist_ok=True)
        (kdir / "domains" / "sales" / "orders.md").write_text(
            "---\n"
            "type: gotcha\n"
            "domain: sales\n"
            "status: active\n"
            "space: team\n"
            "tables:\n"
            "  - sales.orders\n"
            "---\n"
            "# Orders Rule\n\nTeam body.\n"
        )
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=[alice],
            space="team",
        )
        backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        push_rep = backend.push(allow_public=True)
        rkey = push_rep.pushed[0].rkey

        # Move remote record from `team` -> `other`
        rem_rec = dict(pds.repos[(alice, LEXICON_ID)][rkey]["value"])
        rem_rec["space"] = "other"
        pds.seed_record(alice, rkey, rem_rec)

        sync_rep = backend.sync(allow_public=True, space="team")
        assert sync_rep.pushed == []
        assert any("conflict" in s.reason.lower() for s in sync_rep.skipped)
        assert not any(s.action == "unchanged" for s in sync_rep.skipped)
        backend.close()

    def test_r5_finding4_failed_domain_and_scoped_space_cleanup_recover_on_retry(
        self, tmp_path, monkeypatch
    ):
        bob = "did:plc:bob987654"
        pds = MockPdsServer()
        base_rec = {
            "$type": LEXICON_ID,
            "type": "gotcha",
            "domain": "sales",
            "title": "Partition Rule",
            "tables": ["sales.orders"],
            "partition_by": ["order_date"],
            "space": "team",
            "status": "active",
            "body": "Rule body.",
            "updatedAt": "2026-03-01T00:00:00Z",
        }
        pds.seed_record(bob, "rk-move", base_rec)

        # 4a. Domain change with temporary unlink failure -> recovers on retry pull
        k_dom = tmp_path / "k_r5_f4_dom"
        cfg_unscoped = AtprotoKnowledgeConfig(
            enabled=True, pds_url="https://pds.example.org", allowed_dids=[bob]
        )
        b_dom = AtprotoKnowledgeBackend(str(k_dom), cfg_unscoped, transport=pds.transport)
        rep1 = b_dom.pull()
        old_dom_fp = b_dom.root / rep1.pulled[0].filepath
        assert old_dom_fp.exists()

        moved_dom = dict(base_rec)
        moved_dom["domain"] = "billing"
        moved_dom["partition_by"] = ["invoice_date"]
        pds.seed_record(bob, "rk-move", moved_dom)

        real_unlink = Path.unlink

        def _deny_old_dom(self, *args, **kwargs):
            if self.resolve() == old_dom_fp.resolve():
                raise PermissionError("denied")
            return real_unlink(self, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(Path, "unlink", _deny_old_dom)
            rep_fail = b_dom.pull()
            assert rep_fail.errors
            assert old_dom_fp.exists()

        # Retry after permission recovers -> old domain file removed, single rule active
        rep_ok = b_dom.pull()
        assert rep_ok.errors == []
        assert not old_dom_fp.exists()
        assert [c for r in b_dom.get_table_rules() for c in r.partition_by] == ["invoice_date"]
        b_dom.close()

        # 4b. Scoped space move (`team` -> `other`) with temporary unlink failure -> recovers on retry
        pds2 = MockPdsServer()
        pds2.seed_record(bob, "rk-sp", base_rec)
        k_sp = tmp_path / "k_r5_f4_sp"
        b_sp1 = AtprotoKnowledgeBackend(str(k_sp), cfg_unscoped, transport=pds2.transport)
        sp_rep1 = b_sp1.pull()
        old_sp_fp = b_sp1.root / sp_rep1.pulled[0].filepath
        assert old_sp_fp.exists()
        b_sp1.close()

        moved_sp = dict(base_rec)
        moved_sp["space"] = "other"
        moved_sp["partition_by"] = ["ship_date"]
        pds2.seed_record(bob, "rk-sp", moved_sp)

        cfg_other = AtprotoKnowledgeConfig(
            enabled=True, pds_url="https://pds.example.org", allowed_dids=[bob], space="other"
        )
        b_sp2 = AtprotoKnowledgeBackend(str(k_sp), cfg_other, transport=pds2.transport)

        def _deny_old_sp(self, *args, **kwargs):
            if self.resolve() == old_sp_fp.resolve():
                raise PermissionError("denied")
            return real_unlink(self, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(Path, "unlink", _deny_old_sp)
            sp_fail = b_sp2.pull()
            assert sp_fail.errors
            assert old_sp_fp.exists()

        # Retry scoped pull after permission recovers -> old space file removed!
        sp_ok = b_sp2.pull()
        assert sp_ok.errors == []
        assert not old_sp_fp.exists()
        b_sp2.close()


class TestRound6ReviewRegressions:
    """Targeted regression tests for all 3 Codex round-6 review findings on PR #48."""

    @pytest.mark.parametrize("reflect_mode", ["cid", "malformed_uri"])
    def test_r6_finding1_list_records_credential_reflection_rejected_before_report_or_state(
        self, tmp_path, reflect_mode
    ):
        alice = "did:plc:alice123456"
        secret = "list-records-secret-4242"
        kdir = tmp_path / f"k_r6_f1_{reflect_mode}"

        def reflecting_list_transport(method, url, headers, body, timeout):
            if url.endswith("createSession"):
                return XrpcResponse(
                    200,
                    {"did": alice, "handle": "alice.example.org", "accessJwt": "tok-1"},
                )
            if reflect_mode == "cid":
                return XrpcResponse(
                    200,
                    {
                        "records": [
                            {
                                "uri": f"at://{alice}/{LEXICON_ID}/sales--r1",
                                "cid": f"bafyrei{secret}",
                                "value": {
                                    "$type": LEXICON_ID,
                                    "type": "gotcha",
                                    "domain": "sales",
                                    "title": "Rule",
                                    "status": "active",
                                    "body": "Body.",
                                    "updatedAt": "2026-03-01T00:00:00Z",
                                },
                            }
                        ]
                    },
                )
            return XrpcResponse(
                200,
                {
                    "records": [
                        {
                            "uri": f"bad-uri-{secret}",
                            "cid": "bafyreimockcid123",
                            "value": {},
                        }
                    ]
                },
            )

        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=alice,
            handle="alice.example.org",
            app_password=secret,
            allowed_dids=[alice],
        )
        backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=reflecting_list_transport)
        with pytest.raises(AtprotoTransportError) as exc_info:
            backend.pull()
        assert secret not in str(exc_info.value)
        state_file = kdir / "_sync" / "atproto_state.json"
        if state_file.exists():
            assert secret not in state_file.read_text()
        backend.close()

    def test_r6_finding2_handle_only_private_pull_and_sync_pull_only_use_session_did(
        self, tmp_path
    ):
        alice = "did:plc:alice123456"
        pds = MockPdsServer()
        entry_md = (
            "---\n"
            "type: gotcha\n"
            "domain: sales\n"
            "status: active\n"
            "space: team\n"
            "tables:\n"
            "  - sales.orders\n"
            "partition_by:\n"
            "  - order_date\n"
            "---\n"
            "# Orders Partition\n\nTeam rule.\n"
        )

        # Push from original checkout
        k1 = tmp_path / "k_r6_f2_orig"
        (k1 / "domains" / "sales").mkdir(parents=True, exist_ok=True)
        (k1 / "domains" / "sales" / "orders.md").write_text(entry_md)
        b1 = AtprotoKnowledgeBackend(
            str(k1),
            AtprotoKnowledgeConfig(
                enabled=True,
                pds_url="https://pds.example.org",
                did=alice,
                handle="alice.example.org",
                app_password="app-pass-1234",
                allowed_dids=[alice],
                space="team",
                visibility="private",
            ),
            transport=pds.transport,
        )
        b1.push(allow_public=True)
        b1.close()

        # Handle-only config (did="" unset) with private scope -> session returns owner DID
        cfg_handle_only = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did="",
            handle="alice.example.org",
            app_password="app-pass-1234",
            allowed_dids=[alice],
            space="team",
            visibility="private",
        )
        for mode in ("pull", "sync_pull_only"):
            k_fresh = tmp_path / f"k_r6_f2_{mode}"
            (k_fresh / "domains" / "sales").mkdir(parents=True, exist_ok=True)
            (k_fresh / "domains" / "sales" / "orders.md").write_text(entry_md)
            b = AtprotoKnowledgeBackend(str(k_fresh), cfg_handle_only, transport=pds.transport)
            rep = b.pull() if mode == "pull" else b.sync(pull_only=True)
            assert rep.pulled == []
            assert [c for r in b.get_table_rules() for c in r.partition_by] == ["order_date"]
            b.close()

    @pytest.mark.parametrize("follow_up", ["delete", "space_move"])
    def test_r6_finding3_pending_stale_filepaths_cleaned_on_remote_delete_or_space_move(
        self, tmp_path, monkeypatch, follow_up
    ):
        bob = "did:plc:bob987654"
        pds = MockPdsServer()
        base_rec = {
            "$type": LEXICON_ID,
            "type": "gotcha",
            "domain": "sales",
            "title": "Partition Rule",
            "tables": ["sales.orders"],
            "partition_by": ["order_date"],
            "space": "team",
            "status": "active",
            "body": "Rule body.",
            "updatedAt": "2026-03-01T00:00:00Z",
        }
        pds.seed_record(bob, "rk-stale", base_rec)

        kdir = tmp_path / f"k_r6_f3_{follow_up}"
        cfg = AtprotoKnowledgeConfig(
            enabled=True, pds_url="https://pds.example.org", allowed_dids=[bob]
        )
        backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep1 = backend.pull()
        old_dom_fp = backend.root / rep1.pulled[0].filepath
        assert old_dom_fp.exists()

        # Domain change + temporary PermissionError -> old_dom_fp recorded in stale_filepaths
        moved_dom = dict(base_rec)
        moved_dom["domain"] = "billing"
        moved_dom["partition_by"] = ["invoice_date"]
        pds.seed_record(bob, "rk-stale", moved_dom)

        real_unlink = Path.unlink

        def _deny_old_dom(self, *args, **kwargs):
            if self.resolve() == old_dom_fp.resolve():
                raise PermissionError("simulated permission denied")
            return real_unlink(self, *args, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(Path, "unlink", _deny_old_dom)
            rep_fail = backend.pull()
            assert rep_fail.errors
            assert old_dom_fp.exists()

        # Before retry, either delete remote record OR move it to another space
        if follow_up == "delete":
            del pds.repos[(bob, LEXICON_ID)]["rk-stale"]
        else:
            moved_sp = dict(moved_dom)
            moved_sp["space"] = "other"
            moved_sp["partition_by"] = ["ship_date"]
            pds.seed_record(bob, "rk-stale", moved_sp)

        # Retry twice (once with permission still denied, then once recovered)
        with monkeypatch.context() as mp:
            mp.setattr(Path, "unlink", _deny_old_dom)
            rep_still_denied = backend.pull()
            assert rep_still_denied.errors
            assert old_dom_fp.exists()

        rep_ok = backend.pull()
        assert rep_ok.errors == []
        assert not old_dom_fp.exists()
        expected = [] if follow_up == "delete" else ["ship_date"]
        assert [c for r in backend.get_table_rules() for c in r.partition_by] == expected
        backend.close()


class TestRound7ReviewRegressions:
    """Targeted regression tests for both Codex round-7 review findings on PR #48."""

    def test_r7_finding1_interrupted_pull_persists_completed_cache_writes_for_later_pruning(
        self, tmp_path, monkeypatch
    ):
        bob = "did:plc:bob987654"
        carol = "did:plc:carol111222"
        pds = MockPdsServer()
        pds.seed_record(
            bob,
            "sales--rule-1",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Rule One",
                "tables": ["sales.orders"],
                "partition_by": ["order_date"],
                "status": "active",
                "body": "Rule 1.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        pds.seed_record(
            bob,
            "sales--rule-2",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Rule Two",
                "tables": ["sales.items"],
                "partition_by": ["item_date"],
                "status": "active",
                "body": "Rule 2.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )

        # 1a. Second DID fails after first DID wrote cached files -> manifest still saved!
        k1 = tmp_path / "k_r7_f1a"

        def fail_second_did_transport(method, url, headers, body, timeout):
            if "carol111222" in url:
                return XrpcResponse(500, {"error": "InternalError", "message": "boom"})
            return pds.transport(method, url, headers, body, timeout)

        cfg1 = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            allowed_dids=[bob, carol],
        )
        b1 = AtprotoKnowledgeBackend(str(k1), cfg1, transport=fail_second_did_transport)
        with pytest.raises(AtprotoTransportError):
            b1.pull()
        # Manifest persisted Bob's written files despite Carol failing
        assert (k1 / "_sync" / "atproto_state.json").exists()
        # Delete Bob's records on PDS and retry with healthy transport -> stale guardrails pruned!
        pds.repos[(bob, LEXICON_ID)].clear()
        b1_recover = AtprotoKnowledgeBackend(str(k1), cfg1, transport=pds.transport)
        rep1 = b1_recover.pull()
        assert rep1.errors == []
        assert b1_recover.get_table_rules() == []
        b1.close()
        b1_recover.close()

        # 1b. Second file write fails inside a single DID -> first file persisted in manifest!
        pds2 = MockPdsServer()
        pds2.seed_record(
            bob,
            "sales--rule-1",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Rule One",
                "tables": ["sales.orders"],
                "partition_by": ["order_date"],
                "status": "active",
                "body": "Rule 1.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        pds2.seed_record(
            bob,
            "sales--rule-2",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Rule Two",
                "tables": ["sales.items"],
                "partition_by": ["item_date"],
                "status": "active",
                "body": "Rule 2.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        k2 = tmp_path / "k_r7_f1b"
        cfg2 = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            allowed_dids=[bob],
        )
        b2 = AtprotoKnowledgeBackend(str(k2), cfg2, transport=pds2.transport)

        import sqlkeeper.knowledge.atproto as atproto_mod

        real_safe_write = atproto_mod._safe_write_text
        write_count = {"n": 0}

        def fail_second_write(path, content, **kwargs):
            write_count["n"] += 1
            if write_count["n"] == 2:
                raise PermissionError("simulated second file write failure")
            return real_safe_write(path, content, **kwargs)

        with monkeypatch.context() as mp:
            mp.setattr(atproto_mod, "_safe_write_text", fail_second_write)
            with pytest.raises(PermissionError):
                b2.pull()

        assert (k2 / "_sync" / "atproto_state.json").exists()
        # Delete remote records and retry -> first written guardrail is cleanly pruned!
        pds2.repos[(bob, LEXICON_ID)].clear()
        rep2 = b2.pull()
        assert rep2.errors == []
        assert b2.get_table_rules() == []
        b2.close()

    @pytest.mark.parametrize("op", ["list_records", "put_record", "delete_record"])
    def test_r7_finding2_directly_supplied_access_jwt_caught_in_response_scan(self, op):
        alice = "did:plc:alice123456"
        direct_jwt = "direct-jwt-token-secret-5566"

        def reflecting_transport(method, url, headers, body, timeout):
            if op == "list_records":
                return XrpcResponse(
                    200,
                    {
                        "records": [
                            {
                                "uri": f"at://{alice}/{LEXICON_ID}/r1",
                                "cid": f"bafyrei{direct_jwt}",
                                "value": {},
                            }
                        ]
                    },
                )
            if op == "put_record":
                return XrpcResponse(
                    200,
                    {
                        "uri": f"at://{alice}/{LEXICON_ID}/r1",
                        "cid": f"bafyrei{direct_jwt}",
                    },
                )
            return XrpcResponse(200, {"commit": {"cid": f"bafyrei{direct_jwt}"}})

        client = AtprotoXrpcClient("https://pds.example.org", transport=reflecting_transport)
        with pytest.raises(AtprotoTransportError) as exc_info:
            if op == "list_records":
                client.list_records(alice, LEXICON_ID, access_jwt=direct_jwt)
            elif op == "put_record":
                client.put_record(alice, LEXICON_ID, "r1", {"x": 1}, access_jwt=direct_jwt)
            else:
                client.delete_record(alice, LEXICON_ID, "r1", access_jwt=direct_jwt)
        assert direct_jwt not in str(exc_info.value)


class TestRound8ReviewRegressions:
    """Targeted regression tests for both Codex round-8 review findings on PR #48."""

    def test_r8_finding1_partial_write_is_atomic_and_leaves_no_partial_md_or_tmp(
        self, tmp_path, monkeypatch
    ):
        import sqlkeeper.knowledge.atproto as atproto_mod

        dest = tmp_path / "remotes" / "sales" / "rule.md"
        orig_ntf = atproto_mod.tempfile.NamedTemporaryFile

        class _FailingAfterPartialWrite:
            def __init__(self, real_cm):
                self._real_cm = real_cm
                self._fh = None

            def __enter__(self):
                self._fh = self._real_cm.__enter__()
                return self

            @property
            def name(self):
                return self._fh.name

            def write(self, data: str):
                # Write a parseable frontmatter prefix then crash mid-write
                self._fh.write(data[: min(len(data), 120)])
                self._fh.flush()
                raise OSError("simulated disk full mid-write")

            def flush(self):
                self._fh.flush()

            def __exit__(self, exc_type, exc, tb):
                return self._real_cm.__exit__(exc_type, exc, tb)

        monkeypatch.setattr(
            atproto_mod.tempfile,
            "NamedTemporaryFile",
            lambda *a, **kw: _FailingAfterPartialWrite(orig_ntf(*a, **kw)),
        )
        content = (
            "---\ntype: gotcha\ndomain: sales\nstatus: active\n"
            "tables:\n  - sales.orders\npartition_by:\n  - order_date\n---\n"
            "# Partial\n\n" + ("x" * 5000) + "\n"
        )
        with pytest.raises(OSError, match="disk full"):
            atproto_mod._safe_write_text(dest, content, base_dir=tmp_path / "remotes", root_dir=tmp_path)

        # Destination .md must NOT exist and temp file must have been cleaned up
        assert not dest.exists()
        assert list(dest.parent.glob("*.md")) == []
        assert list(dest.parent.glob("*.tmp")) == []

    def test_r8_finding2_readonly_sync_dir_and_orphan_cache_reconciliation(
        self, tmp_path, monkeypatch
    ):
        import os

        import sqlkeeper.knowledge.atproto as atproto_mod

        bob = "did:plc:bob987654"
        pds = MockPdsServer()
        for idx, tbl, col in ((1, "sales.orders", "order_date"), (2, "sales.items", "item_date")):
            pds.seed_record(
                bob,
                f"sales--rule-{idx}",
                {
                    "$type": LEXICON_ID,
                    "type": "gotcha",
                    "domain": "sales",
                    "title": f"Rule {idx}",
                    "tables": [tbl],
                    "partition_by": [col],
                    "status": "active",
                    "body": f"Body {idx}.",
                    "updatedAt": "2026-03-01T00:00:00Z",
                },
            )

        # 2a. Read-only _sync prevents manifest write BEFORE publishing active cache files
        k1 = tmp_path / "k_r8_readonly"
        sync_dir = k1 / "_sync"
        sync_dir.mkdir(parents=True, exist_ok=True)
        cfg = AtprotoKnowledgeConfig(
            enabled=True, pds_url="https://pds.example.org", allowed_dids=[bob]
        )
        b1 = AtprotoKnowledgeBackend(str(k1), cfg, transport=pds.transport)
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            orig_write = atproto_mod._safe_write_text

            def _deny_sync_write(dest, text, **kw):
                if dest.parent == sync_dir:
                    raise PermissionError(f"read-only sync dir: {dest}")
                return orig_write(dest, text, **kw)

            with monkeypatch.context() as mp:
                mp.setattr(atproto_mod, "_safe_write_text", _deny_sync_write)
                with pytest.raises(PermissionError):
                    b1.pull()
                assert b1.get_table_rules() == []
        else:
            os.chmod(sync_dir, 0o500)
            try:
                with pytest.raises(PermissionError):
                    b1.pull()
                assert b1.get_table_rules() == []
            finally:
                os.chmod(sync_dir, 0o700)
        b1.close()

        # 2b. Even if manifest was lost/corrupted leaving orphaned cached files on disk,
        # the next complete pull against an empty remote reconciles and prunes them!
        k2 = tmp_path / "k_r8_reconcile"
        b2 = AtprotoKnowledgeBackend(str(k2), cfg, transport=pds.transport)
        rep = b2.pull()
        assert len(rep.pulled) == 2
        assert len(b2.get_table_rules()) == 2

        # Simulate lost manifest while cached files remain on disk and remote is emptied
        (k2 / "_sync" / "atproto_state.json").unlink()
        pds.repos[(bob, LEXICON_ID)].clear()

        rep_reconcile = b2.pull()
        assert rep_reconcile.errors == []
        assert len(rep_reconcile.deleted) == 2
        assert b2.get_table_rules() == []
        b2.close()


class TestRound9ReviewRegressions:
    """Targeted regression tests for both Codex round-9 review findings on PR #48."""

    def test_r9_finding1_failed_cache_update_retries_on_next_pull_via_write_pending(
        self, tmp_path, monkeypatch
    ):
        import os

        import sqlkeeper.knowledge.atproto as atproto_mod

        bob = "did:plc:bob987654"
        pds = MockPdsServer()
        pds.seed_record(
            bob,
            "sales--upd",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Partition Rule",
                "tables": ["sales.orders"],
                "partition_by": ["order_date"],
                "status": "active",
                "body": "V1 body.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        kdir = tmp_path / "k_r9_f1"
        cfg = AtprotoKnowledgeConfig(
            enabled=True, pds_url="https://pds.example.org", allowed_dids=[bob]
        )
        b1 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep1 = b1.pull()
        cached_fp = b1.root / rep1.pulled[0].filepath
        assert [c for r in b1.get_table_rules() for c in r.partition_by] == ["order_date"]
        b1.close()

        # Update remote record to V2, make cache directory read-only so replacement fails
        pds.seed_record(
            bob,
            "sales--upd",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Partition Rule",
                "tables": ["sales.orders"],
                "partition_by": ["ship_date"],
                "status": "active",
                "body": "V2 body.",
                "updatedAt": "2026-03-02T00:00:00Z",
            },
        )
        b2 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        if hasattr(os, "geteuid") and os.geteuid() == 0:
            orig_write = atproto_mod._safe_write_text

            def _deny_cache_write(dest, text, **kw):
                if dest.parent == cached_fp.parent:
                    raise PermissionError(f"read-only cache dir: {dest}")
                return orig_write(dest, text, **kw)

            with monkeypatch.context() as mp:
                mp.setattr(atproto_mod, "_safe_write_text", _deny_cache_write)
                with pytest.raises(PermissionError):
                    b2.pull()
        else:
            os.chmod(cached_fp.parent, 0o500)
            try:
                with pytest.raises(PermissionError):
                    b2.pull()
            finally:
                os.chmod(cached_fp.parent, 0o700)
        b2.close()

        # Reopen backend after restoring permissions -> pull MUST update to V2 (not skip as unchanged!)
        b3 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep3 = b3.pull()
        assert len(rep3.pulled) == 1
        assert [c for r in b3.get_table_rules() for c in r.partition_by] == ["ship_date"]
        assert "V2 body." in cached_fp.read_text()
        # Next pull is cleanly unchanged
        rep4 = b3.pull()
        assert rep4.pulled == []
        assert any(s.action == "unchanged" for s in rep4.skipped)
        b3.close()

    def test_r9_finding2_partially_corrupted_manifest_does_not_shield_orphaned_rules(
        self, tmp_path
    ):
        bob = "did:plc:bob987654"
        pds = MockPdsServer()
        pds.seed_record(
            bob,
            "sales--corrupt-manifest",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Obsolete Rule",
                "tables": ["sales.orders"],
                "partition_by": ["order_date"],
                "status": "active",
                "body": "Will be deleted remotely.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        kdir = tmp_path / "k_r9_f2"
        cfg = AtprotoKnowledgeConfig(
            enabled=True, pds_url="https://pds.example.org", allowed_dids=[bob]
        )
        b1 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep1 = b1.pull()
        assert len(rep1.pulled) == 1
        cached_fp = b1.root / rep1.pulled[0].filepath
        b1.close()

        # Corrupt one manifest entry by removing its `authority` field and empty remote
        state_path = kdir / "_sync" / "atproto_state.json"
        raw_state = json.loads(state_path.read_text())
        for meta in raw_state["pulled"].values():
            meta.pop("authority", None)
        state_path.write_text(json.dumps(raw_state))
        pds.repos[(bob, LEXICON_ID)].clear()

        b2 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep2 = b2.pull()
        assert rep2.errors == []
        assert len(rep2.deleted) == 1
        assert not cached_fp.exists()
        assert b2.get_table_rules() == []
        b2.close()


class TestRound10ReviewRegressions:
    """Regression tests for round-10 review finding on PR #48."""

    def test_corrupted_manifest_filepath_cannot_delete_rule_in_another_space(self, tmp_path):
        """Corrupting Alpha's manifest filepath to Beta's cached file must not delete Beta."""
        bob = "did:plc:bob987654"
        pds = MockPdsServer()
        pds.seed_record(
            bob,
            "sales--alpha-rule",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Alpha Rule",
                "tables": ["sales.alpha_orders"],
                "partition_by": ["alpha_date"],
                "space": "alpha",
                "status": "active",
                "body": "Alpha partition rule.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        pds.seed_record(
            bob,
            "sales--beta-rule",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Beta Rule",
                "tables": ["sales.beta_orders"],
                "partition_by": ["beta_date"],
                "space": "beta",
                "status": "active",
                "body": "Beta partition rule.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )

        kdir = tmp_path / "k_r10_cross_space"
        cfg = AtprotoKnowledgeConfig(
            enabled=True, pds_url="https://pds.example.org", allowed_dids=[bob]
        )
        b1 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep1 = b1.pull()
        assert len(rep1.pulled) == 2
        by_rkey = {item.rkey: item.filepath for item in rep1.pulled}
        alpha_rel = by_rkey["sales--alpha-rule"]
        beta_rel = by_rkey["sales--beta-rule"]
        alpha_fp = b1.root / alpha_rel
        beta_fp = b1.root / beta_rel
        assert alpha_fp.exists() and beta_fp.exists()
        b1.close()

        # Corrupt Alpha's manifest entry to point both filepath and stale_filepaths at Beta
        state_path = kdir / "_sync" / "atproto_state.json"
        raw_state = json.loads(state_path.read_text())
        for meta in raw_state["pulled"].values():
            if meta.get("rkey") == "sales--alpha-rule":
                meta["filepath"] = beta_rel
                meta["stale_filepaths"] = [beta_rel]
        state_path.write_text(json.dumps(raw_state))

        # Delete Alpha remotely and run scoped pull for space="alpha" twice
        pds.repos[(bob, LEXICON_ID)].pop("sales--alpha-rule")
        b2 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep2 = b2.pull(space="alpha")
        assert rep2.errors == []
        assert any("Refusing to unlink out-of-scope" in w for w in rep2.warnings)
        # Beta's cached file and rule MUST remain intact; Alpha's real orphan MUST be cleaned
        assert beta_fp.exists()
        assert not alpha_fp.exists()
        assert all(item.filepath != beta_rel for item in rep2.deleted)
        assert any(item.filepath == alpha_rel for item in rep2.deleted)
        rules = b2.get_table_rules()
        assert len(rules) == 1
        assert rules[0].table == "sales.beta_orders"
        assert rules[0].partition_by == ["beta_date"]

        # Second scoped pull stays clean and still preserves Beta
        rep3 = b2.pull(space="alpha")
        assert rep3.errors == []
        assert rep3.deleted == []
        assert beta_fp.exists()
        assert len(b2.get_table_rules()) == 1
        b2.close()

    def test_corrupted_manifest_on_live_record_or_same_space_cannot_delete_sibling(self, tmp_path):
        """Corrupted filepath/stale_filepaths on a live or sibling record preserves unrelated files."""
        bob = "did:plc:bob987654"
        pds = MockPdsServer()
        pds.seed_record(
            bob,
            "sales--alpha-1",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Alpha One",
                "tables": ["sales.a1"],
                "partition_by": ["d1"],
                "space": "alpha",
                "status": "active",
                "body": "Alpha 1 rule.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        pds.seed_record(
            bob,
            "sales--alpha-2",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Alpha Two",
                "tables": ["sales.a2"],
                "partition_by": ["d2"],
                "space": "alpha",
                "status": "active",
                "body": "Alpha 2 rule.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )

        kdir = tmp_path / "k_r10_sibling"
        cfg = AtprotoKnowledgeConfig(
            enabled=True, pds_url="https://pds.example.org", allowed_dids=[bob]
        )
        b1 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep1 = b1.pull(space="alpha")
        by_rkey = {item.rkey: item.filepath for item in rep1.pulled}
        a1_rel = by_rkey["sales--alpha-1"]
        a2_rel = by_rkey["sales--alpha-2"]
        a1_fp = b1.root / a1_rel
        a2_fp = b1.root / a2_rel
        b1.close()

        # 1. Live record with corrupted filepath + stale_filepaths pointing to sibling in same space
        state_path = kdir / "_sync" / "atproto_state.json"
        raw_state = json.loads(state_path.read_text())
        for meta in raw_state["pulled"].values():
            if meta.get("rkey") == "sales--alpha-1":
                meta["filepath"] = a2_rel
                meta["stale_filepaths"] = [a2_rel]
        state_path.write_text(json.dumps(raw_state))

        b2 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep2 = b2.pull(space="alpha")
        assert rep2.errors == []
        assert any("Refusing to unlink out-of-scope" in w for w in rep2.warnings)
        assert a1_fp.exists() and a2_fp.exists()
        assert len(b2.get_table_rules()) == 2
        b2.close()

        # 2. Tampered identity fields (key/metadata mismatch) pointing to alpha-2 while alpha-1 deleted
        raw_state = json.loads(state_path.read_text())
        for meta in raw_state["pulled"].values():
            if meta.get("rkey") == "sales--alpha-1":
                meta["rkey"] = "sales--alpha-2"
                meta["filepath"] = a2_rel
        state_path.write_text(json.dumps(raw_state))
        pds.repos[(bob, LEXICON_ID)].pop("sales--alpha-1")

        b3 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep3 = b3.pull(space="alpha")
        assert rep3.errors == []
        assert a2_fp.exists()
        assert not a1_fp.exists()
        rules = b3.get_table_rules()
        assert len(rules) == 1
        assert rules[0].table == "sales.a2"
        b3.close()


class TestRound11ReviewRegressions:
    """Regression tests for all 4 round-11 review findings on PR #48."""

    def test_r11_finding1_symlinked_expected_scope_cannot_delete_other_did(self, tmp_path):
        """Replacing Bob's space dir with a symlink to Alice's must not delete Alice's file."""
        import shutil

        alice = "did:plc:alice111111"
        bob = "did:plc:bob222222"
        pds = MockPdsServer()
        for did, table, col in [
            (alice, "sales.alice_orders", "alice_date"),
            (bob, "sales.bob_orders", "bob_date"),
        ]:
            pds.seed_record(
                did,
                "sales--shared-rkey",
                {
                    "$type": LEXICON_ID,
                    "type": "gotcha",
                    "domain": "sales",
                    "title": f"Rule for {did}",
                    "tables": [table],
                    "partition_by": [col],
                    "space": "team",
                    "status": "active",
                    "body": "Partition guardrail.",
                    "updatedAt": "2026-03-01T00:00:00Z",
                },
            )

        kdir = tmp_path / "k_r11_f1"
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            allowed_dids=[alice, bob],
        )
        b1 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep1 = b1.pull()
        assert len(rep1.pulled) == 2
        by_did = {item.authority: item.filepath for item in rep1.pulled}
        alice_rel = by_did[alice]
        bob_rel = by_did[bob]
        alice_fp = b1.root / alice_rel
        bob_fp = b1.root / bob_rel
        alice_space_dir = alice_fp.parent.parent
        bob_space_dir = bob_fp.parent.parent
        b1.close()

        # Replace Bob's space directory with a symlink to Alice's, and point Bob's manifest at Alice
        shutil.rmtree(bob_space_dir)
        bob_space_dir.symlink_to(alice_space_dir)
        state_path = kdir / "_sync" / "atproto_state.json"
        raw_state = json.loads(state_path.read_text())
        for meta in raw_state["pulled"].values():
            if meta.get("authority") == bob:
                meta["filepath"] = alice_rel
        state_path.write_text(json.dumps(raw_state))

        # Delete Bob's remote record and pull only Bob
        pds.repos[(bob, LEXICON_ID)].clear()
        b2 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep2 = b2.pull(dids=[bob], space="team")
        assert alice_fp.exists()
        assert any(
            "Refusing to unlink" in w or "Skipping orphan reconciliation" in w
            for w in rep2.warnings
        )
        assert all(item.filepath != alice_rel for item in rep2.deleted)
        rules = b2.get_table_rules()
        assert any(r.table == "sales.alice_orders" for r in rules)
        b2.close()

    def test_r11_finding2_distinct_long_spaces_and_rkeys_never_collide(self, tmp_path):
        """Distinct long space names and rkeys that collided under 8-hex hashes stay isolated."""
        bob = "did:plc:bob987654"
        alpha = "a" * 48 + "4062"
        beta = "a" * 48 + "83658"
        rkey1 = "a" * 80 + "78248"
        rkey2 = "a" * 80 + "96942"

        pds = MockPdsServer()
        pds.seed_record(
            bob,
            "sales--space-alpha",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Alpha Space Rule",
                "tables": ["sales.alpha_tbl"],
                "partition_by": ["alpha_dt"],
                "space": alpha,
                "status": "active",
                "body": "Alpha body.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        pds.seed_record(
            bob,
            "sales--space-beta",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Beta Space Rule",
                "tables": ["sales.beta_tbl"],
                "partition_by": ["beta_dt"],
                "space": beta,
                "status": "active",
                "body": "Beta body.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        pds.seed_record(
            bob,
            rkey1,
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Rkey One",
                "tables": ["sales.rk1"],
                "partition_by": ["rk1_dt"],
                "space": "shared",
                "status": "active",
                "body": "Rkey 1 body.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        pds.seed_record(
            bob,
            rkey2,
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "finance",
                "title": "Rkey Two",
                "tables": ["finance.rk2"],
                "partition_by": ["rk2_dt"],
                "space": "shared",
                "status": "active",
                "body": "Rkey 2 body.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )

        kdir = tmp_path / "k_r11_f2"
        cfg = AtprotoKnowledgeConfig(
            enabled=True, pds_url="https://pds.example.org", allowed_dids=[bob]
        )
        b1 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep1 = b1.pull()
        assert len(rep1.pulled) == 4
        by_rkey = {item.rkey: item.filepath for item in rep1.pulled}
        beta_fp = b1.root / by_rkey["sales--space-beta"]
        rk1_fp = b1.root / by_rkey[rkey1]
        rk2_fp = b1.root / by_rkey[rkey2]
        assert rk1_fp.name != rk2_fp.name
        assert (b1.root / by_rkey["sales--space-alpha"]).parent.parent != beta_fp.parent.parent

        # Pull only alpha space: beta file must remain intact (not deleted as orphan)
        rep_alpha = b1.pull(space=alpha)
        assert rep_alpha.errors == []
        assert rep_alpha.deleted == []
        assert beta_fp.exists()

        # Corrupt rk1's manifest filepath to rk2, delete rk1 remotely, pull shared space
        state_path = kdir / "_sync" / "atproto_state.json"
        raw_state = json.loads(state_path.read_text())
        for meta in raw_state["pulled"].values():
            if meta.get("rkey") == rkey1:
                meta["filepath"] = by_rkey[rkey2]
        state_path.write_text(json.dumps(raw_state))
        pds.repos[(bob, LEXICON_ID)].pop(rkey1)

        rep_shared = b1.pull(space="shared")
        assert rep_shared.errors == []
        assert rk2_fp.exists()
        assert not rk1_fp.exists()
        b1.close()

    def test_r11_finding3_chmod_000_domain_dir_does_not_abort_pull_and_recovers(self, tmp_path):
        """PermissionError during validation must record error, cache new rule, and retry cleanly."""
        import os

        if hasattr(os, "geteuid") and os.geteuid() == 0:
            pytest.skip("chmod 000 does not restrict root")

        bob = "did:plc:bob987654"
        pds = MockPdsServer()
        pds.seed_record(
            bob,
            "sales--perm-move",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Movable Rule",
                "tables": ["sales.orders"],
                "partition_by": ["order_date"],
                "space": "alpha",
                "status": "active",
                "body": "Initial alpha rule.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        kdir = tmp_path / "k_r11_f3"
        cfg = AtprotoKnowledgeConfig(
            enabled=True, pds_url="https://pds.example.org", allowed_dids=[bob]
        )
        b1 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep1 = b1.pull()
        assert len(rep1.pulled) == 1
        old_fp = b1.root / rep1.pulled[0].filepath
        old_domain_dir = old_fp.parent

        # Move record to space="beta" and strip search permission from old domain directory
        pds.seed_record(
            bob,
            "sales--perm-move",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Movable Rule",
                "tables": ["sales.orders"],
                "partition_by": ["order_date"],
                "space": "beta",
                "status": "active",
                "body": "Moved beta rule.",
                "updatedAt": "2026-03-02T00:00:00Z",
            },
        )
        old_domain_dir.chmod(0o000)
        try:
            rep_move = b1.pull(space="beta")
            # Must NOT abort: caches beta record, records error, keeps alpha entry for retry
            assert len(rep_move.pulled) == 1
            new_fp = b1.root / rep_move.pulled[0].filepath
            assert new_fp.exists()
            assert any("Failed to remove cached remote file" in e for e in rep_move.errors)
        finally:
            old_domain_dir.chmod(0o755)

        # Once permissions recover, next pull cleans up old alpha file cleanly
        rep_recover = b1.pull(space="beta")
        assert rep_recover.errors == []
        assert not old_fp.exists()
        assert new_fp.exists()

        # Also verify domain-change + chmod 000 recovers on retry
        new_domain_dir = new_fp.parent
        pds.seed_record(
            bob,
            "sales--perm-move",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "finance",
                "title": "Movable Rule",
                "tables": ["finance.orders"],
                "partition_by": ["order_date"],
                "space": "beta",
                "status": "active",
                "body": "Moved to finance domain.",
                "updatedAt": "2026-03-03T00:00:00Z",
            },
        )
        new_domain_dir.chmod(0o000)
        try:
            rep_dom = b1.pull(space="beta")
            assert len(rep_dom.pulled) == 1
            fin_fp = b1.root / rep_dom.pulled[0].filepath
            assert fin_fp.exists()
            assert any("Failed to remove superseded cached file" in e for e in rep_dom.errors)
            # Second pull while still chmod 000 exercises stale_filepaths retry without aborting
            rep_stale_retry = b1.pull(space="beta")
            assert any(
                "Failed to remove superseded cached file" in e for e in rep_stale_retry.errors
            )
            assert fin_fp.exists()
        finally:
            new_domain_dir.chmod(0o755)

        rep_dom_recover = b1.pull(space="beta")
        assert rep_dom_recover.errors == []
        assert not new_fp.exists()
        assert fin_fp.exists()

        # Also verify remote deletion + chmod 000 records error and recovers on retry
        fin_domain_dir = fin_fp.parent
        pds.repos[(bob, LEXICON_ID)].clear()
        fin_domain_dir.chmod(0o000)
        try:
            rep_del_fail = b1.pull(space="beta")
            assert any("Failed to remove cached remote file" in e for e in rep_del_fail.errors)
        finally:
            fin_domain_dir.chmod(0o755)

        rep_del_recover = b1.pull(space="beta")
        assert rep_del_recover.errors == []
        assert not fin_fp.exists()
        b1.close()

    def test_r11_finding4_corrupted_live_metadata_rebuilds_before_scoped_move(self, tmp_path):
        """Corrupted metadata on a live entry must rebuild instead of taking unchanged shortcut."""
        bob = "did:plc:bob987654"
        pds = MockPdsServer()
        pds.seed_record(
            bob,
            "sales--live-corrupt",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Live Rule",
                "tables": ["sales.old_orders"],
                "partition_by": ["old_date"],
                "space": "alpha",
                "status": "active",
                "body": "Alpha live rule.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        kdir = tmp_path / "k_r11_f4"
        cfg = AtprotoKnowledgeConfig(
            enabled=True, pds_url="https://pds.example.org", allowed_dids=[bob]
        )
        b1 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep1 = b1.pull(space="alpha")
        assert len(rep1.pulled) == 1
        alpha_fp = b1.root / rep1.pulled[0].filepath
        b1.close()

        # Corrupt metadata `rkey` while preserving manifest key, filepath, and content_hash
        state_path = kdir / "_sync" / "atproto_state.json"
        raw_state = json.loads(state_path.read_text())
        for meta in raw_state["pulled"].values():
            meta["rkey"] = "sales--corrupted-rkey"
        state_path.write_text(json.dumps(raw_state))

        # Pull Alpha: must rebuild clean manifest entry (NOT skip unchanged & drop!)
        b2 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep_rebuild = b2.pull(space="alpha")
        assert rep_rebuild.errors == []
        assert len(rep_rebuild.pulled) == 1
        assert rep_rebuild.skipped == []

        # Now move remote record to Beta and pull Beta
        pds.seed_record(
            bob,
            "sales--live-corrupt",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Live Rule",
                "tables": ["sales.new_orders"],
                "partition_by": ["new_date"],
                "space": "beta",
                "status": "active",
                "body": "Beta live rule.",
                "updatedAt": "2026-03-02T00:00:00Z",
            },
        )
        rep_beta1 = b2.pull(space="beta")
        rep_beta2 = b2.pull(space="beta")
        assert rep_beta1.errors == []
        assert rep_beta2.errors == []
        assert not alpha_fp.exists()
        rules = b2.get_table_rules()
        assert len(rules) == 1
        assert rules[0].table == "sales.new_orders"
        b2.close()


class TestRound12ReviewRegressions:
    """Regression tests for round-12 review findings on PR #48."""

    def test_r12_finding2_locked_domain_on_unchanged_sibling_does_not_abort_pull(self, tmp_path):
        """An unchanged sibling in a chmod-000 domain must not prevent caching other records."""
        import os

        if hasattr(os, "geteuid") and os.geteuid() == 0:
            pytest.skip("chmod 000 does not restrict root")

        bob = "did:plc:bob987654"
        pds = MockPdsServer()
        pds.seed_record(
            bob,
            "sales--rec-a",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Record A",
                "tables": ["sales.a"],
                "partition_by": ["dt"],
                "status": "active",
                "body": "Stays in sales.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        pds.seed_record(
            bob,
            "sales--rec-z",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Record Z",
                "tables": ["sales.z"],
                "partition_by": ["dt"],
                "status": "active",
                "body": "Moves to finance.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )

        kdir = tmp_path / "k_r12_f2"
        cfg = AtprotoKnowledgeConfig(
            enabled=True, pds_url="https://pds.example.org", allowed_dids=[bob]
        )
        b1 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep1 = b1.pull()
        by_rkey = {item.rkey: item.filepath for item in rep1.pulled}
        sales_z_fp = b1.root / by_rkey["sales--rec-z"]
        sales_dir = sales_z_fp.parent

        # Move z to finance while leaving a unchanged in sales, then lock sales with 000
        pds.seed_record(
            bob,
            "sales--rec-z",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "finance",
                "title": "Record Z",
                "tables": ["finance.z"],
                "partition_by": ["dt"],
                "status": "active",
                "body": "Moved to finance.",
                "updatedAt": "2026-03-02T00:00:00Z",
            },
        )
        sales_dir.chmod(0o000)
        try:
            rep2 = b1.pull()
            # z MUST be cached in finance despite a's domain directory being locked
            assert any(item.rkey == "sales--rec-z" and item.domain == "finance" for item in rep2.pulled)
            fin_z_fp = b1.root / next(
                item.filepath for item in rep2.pulled if item.rkey == "sales--rec-z"
            )
            assert fin_z_fp.exists()
            assert len(rep2.errors) >= 1
        finally:
            sales_dir.chmod(0o755)

        # Restoring permissions cleans up z's old sales copy and leaves zero errors
        rep3 = b1.pull()
        assert rep3.errors == []
        assert not sales_z_fp.exists()
        assert fin_z_fp.exists()
        b1.close()

    def test_r12_finding3_prune_remote_cache_permission_error_persists_remote_delete(
        self, tmp_path
    ):
        """A locked cache domain during prune_remote must still persist the remote deletion."""
        import os

        if hasattr(os, "geteuid") and os.geteuid() == 0:
            pytest.skip("chmod 000 does not restrict root")

        did = "did:plc:alice123456"
        pds = MockPdsServer(valid_password="app-pw-r12", handle_to_did={"alice.test": did})
        kdir = tmp_path / "k_r12_f3"
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=did,
            handle="alice.test",
            app_password="app-pw-r12",
            allowed_dids=[did],
        )
        b1 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        entry = b1.save_active(
            title="Prunable Rule",
            domain="sales",
            entry_type="gotcha",
            content="Will be deleted locally and pruned.",
            tables=["sales.prunable"],
            partition_by=["dt"],
        )
        local_fp = Path(entry)
        rep_push = b1.push(allow_public=True)
        assert len(rep_push.pushed) == 1
        rkey = rep_push.pushed[0].rkey

        # Remove local file, then pull cached copy so remotes/ holds a copy
        local_fp.unlink()
        rep_pull = b1.pull()
        assert len(rep_pull.pulled) == 1
        cached_fp = b1.root / rep_pull.pulled[0].filepath
        cached_domain_dir = cached_fp.parent

        # Lock cached domain directory, then push with prune_remote=True
        cached_domain_dir.chmod(0o000)
        try:
            rep_prune = b1.push(allow_public=True, prune_remote=True)
            # Remote delete succeeded and was persisted without aborting
            assert rkey not in pds.repos.get((did, LEXICON_ID), {})
            assert any(item.rkey == rkey and item.action == "deleted" for item in rep_prune.deleted)
            assert any("Failed to remove cached remote file" in e for e in rep_prune.errors)
        finally:
            cached_domain_dir.chmod(0o755)

        # Retrying push + pull after restoring permissions produces NO InvalidSwap and removes cache
        rep_retry_push = b1.push(allow_public=True, prune_remote=True)
        assert rep_retry_push.errors == []
        rep_retry_pull = b1.pull()
        assert rep_retry_pull.errors == []
        assert not cached_fp.exists()
        assert b1.get_table_rules() == []
        b1.close()

    def test_r12_finding4_corrupted_metadata_direct_scoped_move_and_intervening_did_pull(
        self, tmp_path
    ):
        """Corrupted rkey metadata must not survive a direct scoped move or unrelated DID pull."""
        alice = "did:plc:alice111111"
        bob = "did:plc:bob987654"
        pds = MockPdsServer()
        pds.seed_record(
            alice,
            "sales--alice-rule",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Alice Rule",
                "tables": ["sales.alice_orders"],
                "partition_by": ["alice_dt"],
                "status": "active",
                "body": "Unrelated DID.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        pds.seed_record(
            bob,
            "sales--direct-move",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Direct Move Rule",
                "tables": ["sales.alpha_orders"],
                "partition_by": ["alpha_dt"],
                "space": "alpha",
                "status": "active",
                "body": "Alpha rule.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )

        kdir = tmp_path / "k_r12_f4"
        cfg = AtprotoKnowledgeConfig(
            enabled=True, pds_url="https://pds.example.org", allowed_dids=[alice, bob]
        )
        b1 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep1 = b1.pull(dids=[bob], space="alpha")
        assert len(rep1.pulled) == 1
        alpha_fp = b1.root / rep1.pulled[0].filepath
        b1.close()

        # Corrupt Bob's Alpha manifest metadata `rkey`
        state_path = kdir / "_sync" / "atproto_state.json"
        raw_state = json.loads(state_path.read_text())
        for meta in raw_state["pulled"].values():
            meta["rkey"] = "sales--corrupted-rkey"
        state_path.write_text(json.dumps(raw_state))

        # Intervening pull of an unrelated DID (Alice) MUST NOT discard Bob's Alpha manifest entry
        b2 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep_alice = b2.pull(dids=[alice])
        assert rep_alice.errors == []

        # Move Bob's record directly from Alpha to Beta WITHOUT pulling Alpha first, then pull Beta
        pds.seed_record(
            bob,
            "sales--direct-move",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Direct Move Rule",
                "tables": ["sales.beta_orders"],
                "partition_by": ["beta_dt"],
                "space": "beta",
                "status": "active",
                "body": "Beta rule.",
                "updatedAt": "2026-03-02T00:00:00Z",
            },
        )
        rep_b1 = b2.pull(dids=[bob], space="beta")
        rep_b2 = b2.pull(dids=[bob], space="beta")
        assert rep_b1.errors == []
        assert rep_b2.errors == []
        assert not alpha_fp.exists()
        bob_rules = [r for r in b2.get_table_rules() if r.table != "sales.alice_orders"]
        assert len(bob_rules) == 1
        assert bob_rules[0].table == "sales.beta_orders"
        b2.close()


class TestRound13ReviewRegressions:
    """Regression tests for all 3 round-13 review findings on PR #48."""

    def test_r13_finding1_locked_local_domain_dir_never_prunes_remote_records(self, tmp_path):
        """An inaccessible local domains/<domain> dir must block remote pruning on all Pythons."""
        import os

        if hasattr(os, "geteuid") and os.geteuid() == 0:
            pytest.skip("chmod 000 does not restrict root")

        did = "did:plc:alice123456"
        pds = MockPdsServer(valid_password="app-pw-r13", handle_to_did={"alice.test": did})
        kdir = tmp_path / "k_r13_f1"
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            did=did,
            handle="alice.test",
            app_password="app-pw-r13",
            allowed_dids=[did],
        )
        b1 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        local_fp = Path(
            b1.save_active(
                title="Protected Rule",
                domain="sales",
                entry_type="gotcha",
                content="Must never be pruned when domains/sales is unreadable.",
                tables=["sales.orders"],
                partition_by=["order_date"],
            )
        )
        rep_push = b1.push(allow_public=True)
        assert len(rep_push.pushed) == 1
        rkey = rep_push.pushed[0].rkey
        sales_dir = local_fp.parent

        sales_dir.chmod(0o000)
        try:
            rep_prune_push = b1.push(allow_public=True, prune_remote=True)
            assert rkey in pds.repos[(did, LEXICON_ID)]
            assert rep_prune_push.deleted == []
            assert len(rep_prune_push.errors) >= 1
            assert any("Skipped remote pruning" in w for w in rep_prune_push.warnings)

            rep_prune_sync = b1.sync(allow_public=True, prune_remote=True)
            assert rkey in pds.repos[(did, LEXICON_ID)]
            assert rep_prune_sync.deleted == []
            assert len(rep_prune_sync.errors) >= 1
        finally:
            sales_dir.chmod(0o755)

        assert local_fp.exists()
        rep_ok = b1.push(allow_public=True, prune_remote=True)
        assert rep_ok.errors == []
        assert rkey in pds.repos[(did, LEXICON_ID)]
        b1.close()

    def test_r13_finding2_nonexistent_in_scope_manifest_filepath_still_cleans_real_file(
        self, tmp_path
    ):
        """Changing manifest filepath from /sales/ to nonexistent /ops/ must still clean /sales/."""
        bob = "did:plc:bob987654"
        pds = MockPdsServer()
        pds.seed_record(
            bob,
            "sales--ops-move",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Movable Rule",
                "tables": ["sales.alpha_orders"],
                "partition_by": ["alpha_dt"],
                "space": "alpha",
                "status": "active",
                "body": "Alpha rule.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        kdir = tmp_path / "k_r13_f2"
        cfg = AtprotoKnowledgeConfig(
            enabled=True, pds_url="https://pds.example.org", allowed_dids=[bob]
        )
        b1 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep1 = b1.pull(space="alpha")
        assert len(rep1.pulled) == 1
        alpha_rel = rep1.pulled[0].filepath
        alpha_fp = b1.root / alpha_rel
        assert "/sales/" in alpha_rel
        b1.close()

        # Replace /sales/ with nonexistent /ops/ inside the same space and filename
        state_path = kdir / "_sync" / "atproto_state.json"
        raw_state = json.loads(state_path.read_text())
        for meta in raw_state["pulled"].values():
            meta["filepath"] = alpha_rel.replace("/sales/", "/ops/")
        state_path.write_text(json.dumps(raw_state))

        # Move record to Beta and pull Beta twice
        pds.seed_record(
            bob,
            "sales--ops-move",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Movable Rule",
                "tables": ["sales.beta_orders"],
                "partition_by": ["beta_dt"],
                "space": "beta",
                "status": "active",
                "body": "Beta rule.",
                "updatedAt": "2026-03-02T00:00:00Z",
            },
        )
        b2 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep_b1 = b2.pull(space="beta")
        rep_b2 = b2.pull(space="beta")
        assert rep_b1.errors == []
        assert rep_b2.errors == []
        assert not alpha_fp.exists()
        rules = b2.get_table_rules()
        assert len(rules) == 1
        assert rules[0].table == "sales.beta_orders"
        b2.close()

    def test_r13_finding3_corrupted_metadata_preserves_pending_permission_retry(self, tmp_path):
        """Unscoped pull with locked Alpha domain must not discard Alpha's canonical retry entry."""
        import os

        if hasattr(os, "geteuid") and os.geteuid() == 0:
            pytest.skip("chmod 000 does not restrict root")

        bob = "did:plc:bob987654"
        pds = MockPdsServer()
        pds.seed_record(
            bob,
            "sales--retry-corrupt",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Retry Rule",
                "tables": ["sales.alpha_orders"],
                "partition_by": ["alpha_dt"],
                "space": "alpha",
                "status": "active",
                "body": "Alpha rule.",
                "updatedAt": "2026-03-01T00:00:00Z",
            },
        )
        kdir = tmp_path / "k_r13_f3"
        cfg = AtprotoKnowledgeConfig(
            enabled=True, pds_url="https://pds.example.org", allowed_dids=[bob]
        )
        b1 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        rep1 = b1.pull(space="alpha")
        assert len(rep1.pulled) == 1
        alpha_fp = b1.root / rep1.pulled[0].filepath
        alpha_domain_dir = alpha_fp.parent
        b1.close()

        # Corrupt Alpha's metadata `rkey` while preserving its canonical manifest key
        state_path = kdir / "_sync" / "atproto_state.json"
        raw_state = json.loads(state_path.read_text())
        alpha_key = next(iter(raw_state["pulled"].keys()))
        raw_state["pulled"][alpha_key]["rkey"] = "sales--corrupted-rkey"
        state_path.write_text(json.dumps(raw_state))

        # Move record to Beta, lock Alpha's cached domain, and run an UNSCOPED pull
        pds.seed_record(
            bob,
            "sales--retry-corrupt",
            {
                "$type": LEXICON_ID,
                "type": "gotcha",
                "domain": "sales",
                "title": "Retry Rule",
                "tables": ["sales.beta_orders"],
                "partition_by": ["beta_dt"],
                "space": "beta",
                "status": "active",
                "body": "Beta rule.",
                "updatedAt": "2026-03-02T00:00:00Z",
            },
        )
        b2 = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        alpha_domain_dir.chmod(0o000)
        try:
            rep_unscoped = b2.pull()
            assert len(rep_unscoped.errors) >= 1
            persisted = json.loads(state_path.read_text())
            assert alpha_key in persisted["pulled"]
        finally:
            alpha_domain_dir.chmod(0o755)

        # Restoring permissions and pulling Beta twice cleans up Alpha cleanly
        rep_b1 = b2.pull(space="beta")
        rep_b2 = b2.pull(space="beta")
        assert rep_b1.errors == []
        assert rep_b2.errors == []
        assert not alpha_fp.exists()
        rules = b2.get_table_rules()
        assert len(rules) == 1
        assert rules[0].table == "sales.beta_orders"
        b2.close()


class TestAtprotoRestrictedColumnsIntegration:
    """Regression tests for PR #49 round-5 P1 findings #4 and #5 (ATProto + PII guardrails)."""

    @pytest.mark.asyncio
    async def test_mcp_save_and_propose_learning_with_atproto_backend(self, tmp_path):
        """MCP save_learning and propose_learning must accept restricted_columns on AtprotoKnowledgeBackend."""
        from sqlkeeper.config import Config
        from sqlkeeper.mcp_server import create_server

        bob = "did:plc:bob987654"
        kdir_active = tmp_path / "k_mcp_active"
        cfg_active = Config(
            dialect="sqlite",
            knowledge_dir=str(kdir_active),
            knowledge_backend="atproto",
            atproto=AtprotoKnowledgeConfig(
                enabled=True,
                pds_url="https://pds.example.org",
                allowed_dids=[bob],
            ),
        )
        mcp_active = create_server(cfg_active)
        save_fn = mcp_active._tool_manager._tools["save_learning"].fn

        # Works with PII disabled and restricted_columns=None (was raising TypeError!)
        res_plain = await save_fn(
            entry_type="gotcha",
            domain="commerce",
            title="Orders Partition Key",
            content="Filter by order_date.",
            tables=["orders"],
            partition_by=["order_date"],
        )
        assert "Saved active learning at" in res_plain
        assert "**Error:**" not in res_plain

        # Works with explicit top-level restricted_columns
        res_pii = await save_fn(
            entry_type="column_semantic",
            domain="identity",
            title="Users PII Columns",
            content="Email and SSN are restricted.",
            tables=["users"],
            restricted_columns=["email", "ssn"],
        )
        assert "Saved active learning at" in res_pii
        assert "**Error:**" not in res_pii

        # Works with restriction-only per-table table_rules
        res_rules = await save_fn(
            entry_type="domain_catalog",
            domain="crm",
            title="CRM PII Catalog",
            content="Customer contact PII columns.",
            tables=["crm.contacts", "crm.accounts"],
            table_rules={
                "crm.contacts": {"restricted_columns": ["phone"]},
                "crm.accounts": {
                    "required_filters": ["tenant_id"],
                    "restricted_columns": ["tax_id"],
                },
            },
        )
        assert "Saved active learning at" in res_rules
        assert "**Error:**" not in res_rules

        # Verify persisted rules via AtprotoKnowledgeBackend
        check_backend = AtprotoKnowledgeBackend(str(kdir_active), cfg_active.atproto)
        try:
            rules_by_tbl = {r.table: r for r in check_backend.get_table_rules()}
            assert rules_by_tbl["users"].restricted_columns == ["email", "ssn"]
            assert rules_by_tbl["crm.contacts"].restricted_columns == ["phone"]
            assert rules_by_tbl["crm.accounts"].required_filters == ["tenant_id"]
            assert rules_by_tbl["crm.accounts"].restricted_columns == ["tax_id"]
        finally:
            check_backend.close()

        # Review mode: propose_learning also works with and without restricted_columns
        kdir_staged = tmp_path / "k_mcp_staged"
        cfg_staged = Config(
            dialect="sqlite",
            knowledge_dir=str(kdir_staged),
            knowledge_backend="atproto",
            require_approval=True,
            atproto=AtprotoKnowledgeConfig(
                enabled=True,
                pds_url="https://pds.example.org",
                allowed_dids=[bob],
            ),
        )
        mcp_staged = create_server(cfg_staged)
        propose_fn = mcp_staged._tool_manager._tools["propose_learning"].fn

        res_stage_plain = await propose_fn(
            entry_type="gotcha",
            domain="commerce",
            title="Staged Plain Note",
            content="Note without restricted columns.",
            tables=["orders"],
        )
        assert "Learning staged at" in res_stage_plain
        assert "**Error:**" not in res_stage_plain

        res_stage_pii = await propose_fn(
            entry_type="gotcha",
            domain="identity",
            title="Staged PII Note",
            content="Restrict ssn column.",
            tables=["users"],
            restricted_columns=["ssn"],
        )
        assert "Learning staged at" in res_stage_pii
        assert "**Error:**" not in res_stage_pii

        staged_backend = AtprotoKnowledgeBackend(str(kdir_staged), cfg_staged.atproto)
        try:
            staged_entries = {e.title: e for e in staged_backend.list_staged()}
            assert staged_entries["Staged PII Note"].restricted_columns == ["ssn"]
        finally:
            staged_backend.close()

    def test_lexicon_roundtrip_and_validation_for_restricted_columns(self):
        """Top-level, restriction-only table_rules, and mixed table_rules serialize/validate cleanly."""
        scope = KnowledgeScope(authority="did:plc:alice123456")

        # 1. Top-level restricted_columns (+ pii_columns alias)
        entry_top = KnowledgeEntry(
            filepath="/tmp/k/domains/identity/users.md",
            title="Users Restricted Columns",
            body="Do not expose email or ssn.",
            metadata={
                "type": "gotcha",
                "domain": "identity",
                "tables": ["public.users"],
                "restricted_columns": ["email"],
                "pii_columns": ["ssn", "EMAIL"],
                "status": "active",
            },
        )
        rec_top = entry_to_atproto_record(entry_top, scope=scope)
        assert validate_lexicon_record(rec_top) == []
        assert rec_top["restrictedColumns"] == ["email", "ssn"]

        fm_top, _, _ = atproto_record_to_entry_parts(
            rec_top, repo_did="did:plc:alice123456", rkey="identity--users"
        )
        assert fm_top["restricted_columns"] == ["email", "ssn"]

        # Changing restricted_columns changes contentHash
        entry_top_mod = KnowledgeEntry(
            filepath=entry_top.filepath,
            title=entry_top.title,
            body=entry_top.body,
            metadata={**entry_top.metadata, "restricted_columns": ["email", "phone"]},
        )
        rec_top_mod = entry_to_atproto_record(entry_top_mod, scope=scope)
        assert rec_top_mod["contentHash"] != rec_top["contentHash"]

        # 2. Restriction-only table_rules AND mixed table_rules
        entry_rules = KnowledgeEntry(
            filepath="/tmp/k/domains/crm/catalog.md",
            title="CRM Guardrails",
            body="Mixed and restriction-only rules.",
            metadata={
                "type": "domain_catalog",
                "domain": "crm",
                "tables": ["crm.contacts", "crm.orders"],
                "table_rules": {
                    "crm.contacts": {
                        "restricted_columns": ["email", "phone"],
                    },
                    "crm.orders": {
                        "required_filters": ["tenant_id"],
                        "restricted_columns": ["buyer_email"],
                    },
                },
                "status": "active",
            },
        )
        rec_rules = entry_to_atproto_record(entry_rules, scope=scope)
        assert validate_lexicon_record(rec_rules) == []
        assert rec_rules["table_rules"] == [
            {"table": "crm.contacts", "restrictedColumns": ["email", "phone"]},
            {
                "table": "crm.orders",
                "required_filters": ["tenant_id"],
                "restrictedColumns": ["buyer_email"],
            },
        ]

        fm_rules, _, _ = atproto_record_to_entry_parts(
            rec_rules, repo_did="did:plc:alice123456", rkey="crm--catalog"
        )
        assert fm_rules["table_rules"] == {
            "crm.contacts": {"restricted_columns": ["email", "phone"]},
            "crm.orders": {
                "required_filters": ["tenant_id"],
                "restricted_columns": ["buyer_email"],
            },
        }

        # 3. Validation rejects malformed or improperly scoped restrictedColumns
        bad_rec_type = {**rec_top, "restrictedColumns": "email"}
        assert any("restrictedColumns" in e for e in validate_lexicon_record(bad_rec_type))

        bad_rec_multi = {**rec_top, "tables": ["public.users", "public.orders"]}
        assert validate_lexicon_record(bad_rec_multi)

        bad_rec_no_tables = {k: v for k, v in rec_top.items() if k != "tables"}
        assert validate_lexicon_record(bad_rec_no_tables)

        bad_rule_rec = {
            **rec_rules,
            "table_rules": [{"table": "crm.contacts", "restrictedColumns": [""]}],
        }
        assert any("table_rules" in e for e in validate_lexicon_record(bad_rule_rec))

    @pytest.mark.asyncio
    async def test_push_pull_roundtrip_enforces_pii_block_redact_and_hash(self, tmp_path):
        """Full push() -> pull() -> get_table_rules() enforces PII block, redact, and hash."""
        import sqlite3

        from sqlkeeper.backends.direct import DirectBackend
        from sqlkeeper.config import Config, PiiConfig
        from sqlkeeper.executor import check_query, execute_query

        alice = "did:plc:alice123456"
        pds = MockPdsServer()

        # Author locally with top-level, restriction-only, and mixed table_rules
        author_kdir = tmp_path / "k_author"
        author_cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            handle="alice.example.org",
            did=alice,
            app_password="app-pass-1234",
            allowed_dids=[alice],
        )
        author = AtprotoKnowledgeBackend(str(author_kdir), author_cfg, transport=pds.transport)
        try:
            author.save_active(
                "gotcha",
                "identity",
                "Users Top-Level PII",
                "Email is restricted on users.",
                tables=["users"],
                restricted_columns=["email"],
            )
            author.save_active(
                "domain_catalog",
                "crm",
                "CRM Table Rules",
                "Restriction-only and mixed rules.",
                tables=["contacts", "orders"],
                table_rules={
                    "contacts": {"restricted_columns": ["phone"]},
                    "orders": {
                        "required_filters": ["tenant_id"],
                        "restricted_columns": ["buyer_email"],
                    },
                },
            )
            push_rep = author.push(allow_public=True)
            assert push_rep.errors == []
            assert len(push_rep.pushed) == 2
        finally:
            author.close()

        # Pull into a clean consumer knowledge dir
        consumer_kdir = tmp_path / "k_consumer"
        consumer_cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            allowed_dids=[alice],
        )
        consumer = AtprotoKnowledgeBackend(str(consumer_kdir), consumer_cfg, transport=pds.transport)
        try:
            pull_rep = consumer.pull()
            assert pull_rep.errors == []
            assert len(pull_rep.pulled) == 2

            rules = consumer.get_table_rules()
            by_table = {r.table: r for r in rules}
            assert by_table["users"].restricted_columns == ["email"]
            assert by_table["contacts"].restricted_columns == ["phone"]
            assert by_table["orders"].required_filters == ["tenant_id"]
            assert by_table["orders"].restricted_columns == ["buyer_email"]

            # Create a real SQLite DB and verify block, redact, and hash enforcement
            db_path = tmp_path / "atproto_pii.db"
            conn = sqlite3.connect(db_path)
            conn.executescript(
                """
                CREATE TABLE users (id INTEGER, email TEXT);
                INSERT INTO users VALUES (1, 'alice@example.com');
                CREATE TABLE contacts (id INTEGER, phone TEXT);
                INSERT INTO contacts VALUES (1, '555-0199');
                CREATE TABLE orders (id INTEGER, tenant_id INTEGER, buyer_email TEXT);
                INSERT INTO orders VALUES (1, 42, 'buyer@example.com');
                """
            )
            conn.commit()
            conn.close()

            cfg_block = Config(
                dialect="sqlite",
                pii=PiiConfig(enabled=True, enforcement="block", redaction="none"),
            )
            cfg_redact = Config(
                dialect="sqlite",
                pii=PiiConfig(enabled=True, enforcement="warn", redaction="redact"),
            )
            cfg_hash = Config(
                dialect="sqlite",
                pii=PiiConfig(enabled=True, enforcement="warn", redaction="hash"),
            )

            # Block mode blocks all three (top-level, restriction-only, mixed)
            for sql in (
                "SELECT id, email FROM users",
                "SELECT id, phone FROM contacts",
                "SELECT id, buyer_email FROM orders WHERE tenant_id = 42",
            ):
                chk = check_query(sql, cfg_block, table_rules=rules)
                assert chk.error is not None, f"Expected block for: {sql}"
                assert "Blocked by PII / restricted-column policy:" in chk.error

            # Redact and hash modes redact real query results
            db_backend = DirectBackend(dsn=f"sqlite:///{db_path}")
            try:
                r_users = await execute_query(
                    db_backend, "SELECT id, email FROM users", cfg_redact, table_rules=rules
                )
                assert r_users.rows == [[1, "[REDACTED]"]]

                r_contacts = await execute_query(
                    db_backend, "SELECT id, phone FROM contacts", cfg_redact, table_rules=rules
                )
                assert r_contacts.rows == [[1, "[REDACTED]"]]

                r_orders_hash = await execute_query(
                    db_backend,
                    "SELECT id, buyer_email FROM orders WHERE tenant_id = 42",
                    cfg_hash,
                    table_rules=rules,
                )
                assert r_orders_hash.rows[0][0] == 1
                assert str(r_orders_hash.rows[0][1]).startswith("sha256:")
                assert "buyer@example.com" not in str(r_orders_hash.rows)
            finally:
                await db_backend.close()
        finally:
            consumer.close()

    def test_legacy_unrestricted_content_hash_preserved_and_remote_restrictions_pull_cleanly(
        self, tmp_path
    ):
        """Unrestricted entries keep legacy 25f4286 content hash so remote PII updates pull cleanly."""
        import hashlib

        from sqlkeeper.config import Config, PiiConfig
        from sqlkeeper.executor import check_query
        from sqlkeeper.knowledge.atproto import compute_content_hash

        alice = "did:plc:alice123456"
        pds = MockPdsServer()
        kdir = tmp_path / "k_legacy_hash"
        cfg = AtprotoKnowledgeConfig(
            enabled=True,
            pds_url="https://pds.example.org",
            handle="alice.example.org",
            did=alice,
            app_password="app-pass-1234",
            allowed_dids=[alice],
        )
        backend = AtprotoKnowledgeBackend(str(kdir), cfg, transport=pds.transport)
        try:
            backend.save_active(
                "gotcha",
                "identity",
                "Users Table",
                "Users table notes.",
                tables=["users"],
            )
            rep_push = backend.push(allow_public=True)
            assert rep_push.errors == []
            assert len(rep_push.pushed) == 1
            rkey = rep_push.pushed[0].rkey

            # Verify hash matches legacy 25f4286 canonical payload (no `restrictedColumns` key)
            stored_rec = dict(pds.repos[(alice, LEXICON_ID)][rkey]["value"])
            legacy_canonical = {
                "type": stored_rec.get("type") or "",
                "domain": stored_rec.get("domain") or "",
                "title": stored_rec.get("title") or "",
                "tables": stored_rec.get("tables") or [],
                "aliases": stored_rec.get("aliases") or [],
                "partition_by": stored_rec.get("partition_by") or [],
                "required_filters": stored_rec.get("required_filters") or [],
                "table_rules": stored_rec.get("table_rules") or [],
                "columns": stored_rec.get("columns"),
                "status": stored_rec.get("status") or "active",
                "confidence": stored_rec.get("confidence") or "medium",
                "created": stored_rec.get("created") or "",
                "validated": stored_rec.get("validated") or "",
                "deprecated": stored_rec.get("deprecated") or "",
                "space": stored_rec.get("space") or "",
                "body": stored_rec.get("body") or "",
            }
            legacy_hash = hashlib.sha256(
                json.dumps(legacy_canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
            ).hexdigest()
            assert stored_rec["contentHash"] == legacy_hash

            # Add ONLY `restrictedColumns: ["email"]` remotely while leaving local file unchanged
            updated_rec = dict(stored_rec)
            updated_rec["restrictedColumns"] = ["email"]
            updated_rec["contentHash"] = compute_content_hash(updated_rec)
            updated_rec["updatedAt"] = "2026-03-02T00:00:00Z"
            assert updated_rec["contentHash"] != legacy_hash
            pds.seed_record(alice, rkey, updated_rec)

            # Pull must NOT skip as conflict; must update local file and enforce block mode
            rep_pull = backend.pull()
            assert rep_pull.errors == []
            assert rep_pull.warnings == []
            assert len(rep_pull.pulled) == 1
            rules = backend.get_table_rules()
            assert any(r.table == "users" and r.restricted_columns == ["email"] for r in rules)

            chk = check_query(
                "SELECT email FROM users",
                Config(
                    dialect="sqlite",
                    pii=PiiConfig(enabled=True, enforcement="block", redaction="none"),
                ),
                table_rules=rules,
            )
            assert chk.error is not None
            assert "Blocked by PII / restricted-column policy:" in chk.error
        finally:
            backend.close()
