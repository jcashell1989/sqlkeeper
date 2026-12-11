"""OpenMetadata configuration (optional)."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass
class OpenMetadataConfig:
    endpoint: str
    token: str | None
    timeout_seconds: int


def load_om_config() -> OpenMetadataConfig | None:
    """Return OpenMetadata config, or None when OPENMETADATA_ENDPOINT is unset."""
    endpoint = os.environ.get("OPENMETADATA_ENDPOINT")
    if not endpoint:
        return None
    raw_timeout = os.environ.get("QUERY_AGENT_OM_TIMEOUT", "10")
    try:
        timeout_seconds = int(raw_timeout.rstrip("s"))
    except (ValueError, AttributeError):
        timeout_seconds = 10
    return OpenMetadataConfig(
        endpoint=endpoint,
        token=os.environ.get("OPENMETADATA_TOKEN"),
        timeout_seconds=timeout_seconds,
    )
