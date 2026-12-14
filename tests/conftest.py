"""Shared pytest hooks for surfacing live database engine coverage in CI."""

from __future__ import annotations

import os
from typing import Any

_ENGINE_RESULTS: dict[str, dict[str, int]] = {
    "sqlite": {"passed": 0, "failed": 0, "skipped": 0},
    "duckdb": {"passed": 0, "failed": 0, "skipped": 0},
    "postgres": {"passed": 0, "failed": 0, "skipped": 0},
    "trino": {"passed": 0, "failed": 0, "skipped": 0},
}


def _classify_engine(nodeid: str) -> str | None:
    low = nodeid.lower()
    if "test_engines.py" in low:
        if "duckdb" in low:
            return "duckdb"
        if "postgres" in low:
            return "postgres"
        if "trino" in low:
            return "trino"
    if "test_direct_backend.py" in low:
        if "sqlite" in low:
            return "sqlite"
        if "duckdb" in low and "mocked" not in low and "dsn_defaults" not in low:
            return "duckdb"
    return None


def pytest_runtest_logreport(report: Any) -> None:
    engine = _classify_engine(report.nodeid)
    if engine is None:
        return
    if report.when == "call":
        if report.passed:
            _ENGINE_RESULTS[engine]["passed"] += 1
        elif report.failed:
            _ENGINE_RESULTS[engine]["failed"] += 1
        elif report.skipped:
            _ENGINE_RESULTS[engine]["skipped"] += 1
    elif report.when == "setup" and report.skipped:
        _ENGINE_RESULTS[engine]["skipped"] += 1


def pytest_terminal_summary(terminalreporter: Any, exitstatus: int, config: Any) -> None:
    terminalreporter.section("SQLKeeper Real Engine Coverage Summary", sep="-")
    notes = {
        "sqlite": "built-in stdlib driver",
        "duckdb": "requires optional extra `duckdb`",
        "postgres": (
            "SQLKEEPER_TEST_POSTGRES_DSN set"
            if os.environ.get("SQLKEEPER_TEST_POSTGRES_DSN")
            else "set SQLKEEPER_TEST_POSTGRES_DSN (see docs/testing.md)"
        ),
        "trino": (
            "SQLKEEPER_TEST_TRINO_DSN set"
            if os.environ.get("SQLKEEPER_TEST_TRINO_DSN")
            else "set SQLKEEPER_TEST_TRINO_DSN (see docs/testing.md)"
        ),
    }
    for engine, counts in _ENGINE_RESULTS.items():
        if counts["failed"] > 0:
            status = f"FAILED ({counts['failed']} failed, {counts['passed']} passed)"
        elif counts["passed"] > 0:
            status = f"TESTED ({counts['passed']} passed, {counts['skipped']} skipped)"
        else:
            status = f"NOT RUN ({counts['skipped']} skipped) — {notes[engine]}"
        terminalreporter.write_line(f"  {engine:<10} {status}")
