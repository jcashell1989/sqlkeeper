"""Pluggable KnowledgeBackend protocol, sync report types, and factory."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Protocol, runtime_checkable

from sqlkeeper.assumptions import TableRule
from sqlkeeper.knowledge.store import (
    KnowledgeEntry,
    KnowledgeScope,
    KnowledgeStore,
    LocalMarkdownBackend,
    RemoteReadPolicy,
)

if TYPE_CHECKING:
    from sqlkeeper.config import Config

SyncAction = Literal[
    "created",
    "updated",
    "deleted",
    "unchanged",
    "skipped",
    "dry_run_create",
    "dry_run_update",
    "dry_run_delete",
]


@dataclass(frozen=True)
class SyncItem:
    """Result for a single entry processed during push, pull, or sync."""

    rkey: str
    authority: str
    domain: str
    title: str
    action: SyncAction
    uri: str = ""
    space: str | None = None
    filepath: str = ""
    reason: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "rkey": self.rkey,
            "uri": self.uri,
            "authority": self.authority,
            "space": self.space,
            "domain": self.domain,
            "title": self.title,
            "filepath": self.filepath,
            "action": self.action,
            "reason": self.reason,
        }


@dataclass
class SyncReport:
    """Summary of a remote knowledge push, pull, or bidirectional sync."""

    operation: Literal["push", "pull", "sync"]
    pds_url: str
    scope: KnowledgeScope
    dry_run: bool = False
    pushed: list[SyncItem] = field(default_factory=list)
    pulled: list[SyncItem] = field(default_factory=list)
    deleted: list[SyncItem] = field(default_factory=list)
    skipped: list[SyncItem] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "operation": self.operation,
            "pds_url": self.pds_url,
            "scope": self.scope.to_dict(),
            "dry_run": self.dry_run,
            "pushed": [item.to_dict() for item in self.pushed],
            "pulled": [item.to_dict() for item in self.pulled],
            "deleted": [item.to_dict() for item in self.deleted],
            "skipped": [item.to_dict() for item in self.skipped],
            "warnings": list(self.warnings),
            "errors": list(self.errors),
        }


@runtime_checkable
class KnowledgeBackend(Protocol):
    """Protocol implemented by all knowledge store backends.

    ``LocalMarkdownBackend`` (``KnowledgeStore``) is the default git-tracked
    local implementation. Remote-sync backends such as
    ``AtprotoKnowledgeBackend`` conform to this protocol and serve reads from
    an offline local cache so ``sqlkeeper check`` and MCP reads never require
    live network calls.
    """

    @property
    def scope(self) -> KnowledgeScope: ...

    @property
    def root(self) -> Path: ...

    @property
    def domains_dir(self) -> Path: ...

    @property
    def staging_dir(self) -> Path: ...

    @property
    def remote_policy(self) -> RemoteReadPolicy: ...

    def is_allowed_remote_entry(
        self,
        entry: KnowledgeEntry,
        *,
        rel_parts: tuple[str, ...] | None = None,
    ) -> bool: ...

    def search(self, query: str) -> list[KnowledgeEntry]: ...

    def get(
        self,
        topic: str | None = None,
        entry_type: str | None = None,
        domain: str | None = None,
        *,
        include_staged: bool = False,
        include_deprecated: bool = False,
    ) -> list[KnowledgeEntry]: ...

    def get_table_rules(self) -> list[TableRule]: ...

    def get_known_tables(self) -> list[str]: ...

    def save_active(
        self,
        entry_type: str,
        domain: str,
        title: str,
        content: str,
        tables: list[str] | None = None,
        *,
        aliases: list[str] | None = None,
        partition_by: list[str] | None = None,
        required_filters: list[str] | None = None,
        restricted_columns: list[str] | None = None,
        table_rules: dict[str, dict[str, Any]] | None = None,
        columns: list[str] | dict[str, Any] | None = None,
        confidence: str = "medium",
    ) -> str: ...

    def propose(
        self,
        entry_type: str,
        domain: str,
        title: str,
        content: str,
        tables: list[str] | None = None,
        *,
        aliases: list[str] | None = None,
        partition_by: list[str] | None = None,
        required_filters: list[str] | None = None,
        restricted_columns: list[str] | None = None,
        table_rules: dict[str, dict[str, Any]] | None = None,
        columns: list[str] | dict[str, Any] | None = None,
        confidence: str = "medium",
    ) -> str: ...

    def approve(self, staging_file: str) -> str: ...

    def reject(self, staging_file: str) -> None: ...

    def approve_by_title(self, title_query: str) -> list[str]: ...

    def approve_all(self) -> list[str]: ...

    def update_entry(self, title_query: str, new_content: str) -> str: ...

    def deprecate(self, title_query: str) -> str: ...

    def list_staged(self) -> list[KnowledgeEntry]: ...

    def close(self) -> None: ...


@runtime_checkable
class SyncableKnowledgeBackend(KnowledgeBackend, Protocol):
    """Extension protocol for backends supporting explicit remote sync."""

    def push(
        self,
        *,
        dry_run: bool = False,
        allow_public: bool | None = None,
        include_staged: bool = False,
        include_deprecated: bool | None = None,
        prune_remote: bool = False,
        space: str | None = None,
    ) -> SyncReport: ...

    def pull(
        self,
        *,
        dids: list[str] | None = None,
        dry_run: bool = False,
        space: str | None = None,
    ) -> SyncReport: ...

    def sync(
        self,
        *,
        dids: list[str] | None = None,
        dry_run: bool = False,
        allow_public: bool | None = None,
        pull_only: bool = False,
        push_only: bool = False,
        prune_remote: bool = False,
        space: str | None = None,
    ) -> SyncReport: ...


def remote_policy_from_config(config: Config) -> RemoteReadPolicy:
    """Derive the offline ``RemoteReadPolicy`` for ``.sqlkeeper/remotes/`` from ``Config``."""
    if not config.atproto.enabled or not config.atproto.pds_url:
        return RemoteReadPolicy(enabled=False)
    return RemoteReadPolicy(
        enabled=True,
        pds_url=config.atproto.pds_url,
        allowed_dids=frozenset(config.atproto.allowed_dids),
        space=config.atproto.space or None,
        collection=config.atproto.collection or None,
    )


def create_knowledge_backend(
    config: Config,
    *,
    transport: Any | None = None,
    create_dirs: bool = True,
) -> KnowledgeBackend:
    """Instantiate the configured knowledge backend (default: LocalMarkdownBackend)."""
    if config.effective_knowledge_backend == "atproto" and config.atproto.enabled:
        from sqlkeeper.knowledge.atproto import AtprotoKnowledgeBackend

        return AtprotoKnowledgeBackend(
            config.knowledge_dir,
            config.atproto,
            transport=transport,
            create_dirs=create_dirs,
        )
    return LocalMarkdownBackend(
        config.knowledge_dir,
        remote_policy=RemoteReadPolicy(enabled=False),
        create_dirs=create_dirs,
    )


__all__ = [
    "KnowledgeBackend",
    "KnowledgeEntry",
    "KnowledgeScope",
    "KnowledgeStore",
    "LocalMarkdownBackend",
    "RemoteReadPolicy",
    "SyncAction",
    "SyncItem",
    "SyncReport",
    "SyncableKnowledgeBackend",
    "create_knowledge_backend",
    "remote_policy_from_config",
]
