"""Configuration for Query Agent."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml


@dataclass
class Config:
    catalog: str = "iceberg"
    knowledge_dir: str = ""
    default_limit: int = 100
    max_limit: int = 10000
    repo_root: str = ""
    trino_host: str = ""
    trino_port: int = 0
    trino_user: str = ""
    trino_username: str = ""
    trino_password: str = ""
    trino_http_scheme: str = ""

    @property
    def has_ldap_auth(self) -> bool:
        return bool(self.trino_username and self.trino_password)

    def __post_init__(self):
        if not self.repo_root:
            self.repo_root = str(_find_repo_root())
        if not self.knowledge_dir:
            self.knowledge_dir = os.path.join(self.repo_root, ".query_knowledge")


def load_config(config_path: str | None = None) -> Config:
    """Load config from YAML file, env vars, or defaults."""
    data = {}

    if config_path and os.path.exists(config_path):
        with open(config_path) as f:
            data = yaml.safe_load(f) or {}
    else:
        default_path = os.path.join(_find_repo_root(), "query_agent.yaml")
        if os.path.exists(default_path):
            with open(default_path) as f:
                data = yaml.safe_load(f) or {}

    # Env var overrides
    env_map = {
        "QUERY_AGENT_CATALOG": "catalog",
        "QUERY_AGENT_KNOWLEDGE_DIR": "knowledge_dir",
        "QUERY_AGENT_DEFAULT_LIMIT": "default_limit",
        "QUERY_AGENT_MAX_LIMIT": "max_limit",
        "TRINO_HOST": "trino_host",
        "TRINO_PORT": "trino_port",
        "TRINO_USER": "trino_user",
        "TRINO_USERNAME": "trino_username",
        "TRINO_PASSWORD": "trino_password",
        "TRINO_HTTP_SCHEME": "trino_http_scheme",
    }
    for env_key, config_key in env_map.items():
        val = os.environ.get(env_key)
        if val is not None:
            if config_key in ("default_limit", "max_limit", "trino_port"):
                data[config_key] = int(val)
            else:
                data[config_key] = val

    return Config(**data)


def _find_repo_root() -> Path:
    """Find the repo root: first try walking up from the package directory,
    then fall back to CWD.  This ensures the config file is found even when
    the MCP launcher does not honour the ``cwd`` setting."""
    # Prefer the directory containing this package (i.e. the query-agent repo)
    pkg_dir = Path(__file__).resolve().parent.parent
    for base in (pkg_dir, Path.cwd()):
        for parent in [base, *base.parents]:
            if (parent / ".git").exists():
                return parent
        # If no .git found but query_agent.yaml lives next to the package,
        # treat that directory as the root.
        if (base / "query_agent.yaml").exists():
            return base
    return pkg_dir
