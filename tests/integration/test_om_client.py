"""Tests for OpenMetadata client."""

from __future__ import annotations

import json
import urllib.error
from io import BytesIO
from unittest.mock import MagicMock, patch

import pytest

from query_agent.openmetadata.client import OpenMetadataClient
from query_agent.openmetadata.config import OpenMetadataConfig


@pytest.fixture
def config():
    return OpenMetadataConfig(
        endpoint="https://openmetadata.example.com/mcp",
        token="test-token",
        timeout_seconds=10,
    )


@pytest.fixture
def client(config):
    return OpenMetadataClient(config)


def _mock_response(body: dict, status: int = 200) -> MagicMock:
    mock = MagicMock()
    mock.status = status
    mock.read.return_value = json.dumps(body).encode("utf-8")
    mock.__enter__ = MagicMock(return_value=mock)
    mock.__exit__ = MagicMock(return_value=False)
    return mock


def test_get_table_metadata(client):
    mock = _mock_response(
        {"description": "Test table", "owner": {"name": "data-team"}, "tags": ["pii"]}
    )
    with patch("urllib.request.urlopen", return_value=mock):
        result = client.get_table_metadata("iceberg.sales.orders")

    assert result is not None
    assert result["description"] == "Test table"
    assert result["owner"] == "data-team"
    assert result["dq_tags"] == ["pii"]


def test_get_table_metadata_null_owner(client):
    mock = _mock_response({"description": "No owner", "owner": None, "tags": []})
    with patch("urllib.request.urlopen", return_value=mock):
        result = client.get_table_metadata("iceberg.sales.orders")

    assert result is not None
    assert result["owner"] == ""


def test_timeout_graceful(client):
    with patch("urllib.request.urlopen", side_effect=TimeoutError("timed out")):
        result = client.get_table_metadata("iceberg.sales.orders")

    assert result is None


def test_http_error_graceful(client):
    http_error = urllib.error.HTTPError(
        url="https://openmetadata.example.com/mcp",
        code=500,
        msg="Internal Server Error",
        hdrs=None,
        fp=BytesIO(b"Internal Server Error"),
    )
    with patch("urllib.request.urlopen", side_effect=http_error):
        result = client.get_table_metadata("iceberg.sales.orders")

    assert result is None


def test_om_error_graceful_non_2xx(client):
    mock = _mock_response({}, status=500)
    with patch("urllib.request.urlopen", return_value=mock):
        result = client.get_table_metadata("iceberg.sales.orders")

    assert result is None


def test_get_column_metadata(client):
    mock = _mock_response(
        {
            "columns": [
                {
                    "name": "ride_id",
                    "description": "Unique ride identifier",
                    "tags": ["pk"],
                },
                {"name": "user_id", "description": "User identifier", "tags": ["fk"]},
            ]
        }
    )
    with patch("urllib.request.urlopen", return_value=mock):
        result = client.get_column_metadata("iceberg.sales.orders")

    assert result is not None
    assert len(result["columns"]) == 2
    assert result["columns"][0]["name"] == "ride_id"


def test_get_column_metadata_null_columns(client):
    mock = _mock_response({"columns": None})
    with patch("urllib.request.urlopen", return_value=mock):
        result = client.get_column_metadata("iceberg.sales.orders")

    assert result is not None
    assert result["columns"] == []
