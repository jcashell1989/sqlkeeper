"""OpenMetadata MCP client for table metadata enrichment."""

from __future__ import annotations

from query_agent.openmetadata.client import OpenMetadataClient
from query_agent.openmetadata.config import OpenMetadataConfig, load_om_config

__all__ = ["OpenMetadataClient", "OpenMetadataConfig", "load_om_config"]
