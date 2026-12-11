"""OpenMetadata MCP client."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any

from loguru import logger

from query_agent.openmetadata.config import OpenMetadataConfig


class OpenMetadataClient:
    def __init__(self, config: OpenMetadataConfig) -> None:
        self._config = config
        self._base_url = config.endpoint.rstrip("/")

    def get_table_metadata(self, fqn: str) -> dict[str, Any] | None:
        url = f"{self._base_url}/tables/{fqn}"
        try:
            data = self._make_request(url)
            if data is None:
                return None
            owner_raw = data.get("owner")
            owner = owner_raw.get("name", "") if isinstance(owner_raw, dict) else ""
            return {
                "description": data.get("description", ""),
                "owner": owner,
                "dq_tags": data.get("tags", []),
            }
        except Exception as exc:
            logger.warning("Failed to fetch table metadata for {}: {}", fqn, exc)
            return None

    def get_column_metadata(self, fqn: str) -> dict[str, Any] | None:
        url = f"{self._base_url}/tables/{fqn}/columns"
        try:
            data = self._make_request(url)
            if data is None:
                return None
            columns = []
            for col in data.get("columns") or []:
                if not isinstance(col, dict):
                    continue
                columns.append(
                    {
                        "name": col.get("name", ""),
                        "description": col.get("description", ""),
                        "tags": col.get("tags", []),
                    }
                )
            return {"columns": columns}
        except Exception as exc:
            logger.warning("Failed to fetch column metadata for {}: {}", fqn, exc)
            return None

    def _make_request(self, url: str) -> dict[str, Any] | None:
        headers = {"Accept": "application/json"}
        if self._config.token:
            headers["Authorization"] = f"Bearer {self._config.token}"

        req = urllib.request.Request(url, headers=headers, method="GET")

        try:
            with urllib.request.urlopen(
                req, timeout=self._config.timeout_seconds
            ) as response:
                if response.status >= 400:
                    logger.warning(
                        "OpenMetadata request failed with status {}: {}",
                        response.status,
                        url,
                    )
                    return None
                body = response.read().decode("utf-8")
                return json.loads(body)
        except urllib.error.HTTPError as e:
            logger.warning(
                "OpenMetadata HTTP error {} for {}: {}",
                e.code,
                url,
                e.reason,
            )
            return None
        except urllib.error.URLError as e:
            logger.warning("OpenMetadata connection error for {}: {}", url, e.reason)
            return None
        except TimeoutError:
            logger.warning("OpenMetadata request timed out for {}", url)
            return None
