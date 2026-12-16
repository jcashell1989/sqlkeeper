"""End-to-end subprocess tests for Claude Code and Cursor offline SQL hook adapters."""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
import yaml

from sqlkeeper.knowledge.store import KnowledgeStore

REPO_ROOT = Path(__file__).resolve().parent.parent
HOOKS_DIR = REPO_ROOT / "examples" / "hooks"
CLAUDE_HOOK = HOOKS_DIR / "claude_code_sql_check.py"
CURSOR_HOOK = HOOKS_DIR / "cursor_sql_check.py"
CLAUDE_CONFIG_EXAMPLE = HOOKS_DIR / "claude_settings.json"
CURSOR_CONFIG_EXAMPLE = HOOKS_DIR / "cursor_hooks.json"


def _sqlkeeper_cmd() -> str:
    """Return a shell-safe command string invoking this environment's sqlkeeper CLI."""
    venv_bin = Path(sys.executable).parent / "sqlkeeper"
    if venv_bin.exists():
        return shlex.quote(str(venv_bin))
    return f"{shlex.quote(sys.executable)} -m sqlkeeper.cli"


@pytest.fixture()
def sqlkeeper_project(tmp_path: Path) -> Path:
    """Create a temporary project with sqlkeeper.yaml and .sqlkeeper/ filter rules."""
    project = tmp_path / "demo_project"
    project.mkdir()
    kdir = project / ".sqlkeeper"
    store = KnowledgeStore(str(kdir))
    store.save_active(
        "gotcha",
        "sales",
        "Orders Partition and Tenant Guardrail",
        "Always filter sales.orders by order_date and tenant_id.",
        tables=["sales.orders"],
        partition_by=["order_date"],
        required_filters=["tenant_id"],
    )
    (project / "sqlkeeper.yaml").write_text(
        yaml.safe_dump(
            {
                "dialect": "postgres",
                "knowledge_dir": str(kdir),
                "max_limit": 1000,
            }
        ),
        encoding="utf-8",
    )
    return project


def _run_hook(
    script: Path,
    payload: dict[str, Any] | str,
    *,
    extra_args: list[str] | None = None,
    env_overrides: dict[str, str] | None = None,
    cwd: Path | None = None,
    use_default_sqlkeeper_cmd: bool = True,
) -> tuple[subprocess.CompletedProcess[str], dict[str, Any]]:
    cmd = [sys.executable, str(script)]
    if use_default_sqlkeeper_cmd:
        cmd.extend(["--sqlkeeper-cmd", _sqlkeeper_cmd()])
    if extra_args:
        cmd.extend(extra_args)

    env = os.environ.copy()
    for key in list(env):
        if key.startswith("SQLKEEPER_"):
            env.pop(key)
    if env_overrides:
        env.update(env_overrides)

    stdin_text = payload if isinstance(payload, str) else json.dumps(payload)
    proc = subprocess.run(
        cmd,
        input=stdin_text,
        capture_output=True,
        text=True,
        cwd=str(cwd) if cwd else None,
        env=env,
        check=False,
        timeout=20,
    )
    assert proc.returncode == 0, (
        f"Hook should exit 0 with structured JSON, got {proc.returncode}. "
        f"stdout={proc.stdout!r} stderr={proc.stderr!r}"
    )
    parsed = json.loads(proc.stdout)
    assert isinstance(parsed, dict)
    return proc, parsed


def _write_fake_checker(tmp_path: Path, name: str, body: str) -> str:
    script = tmp_path / name
    script.write_text(body, encoding="utf-8")
    return f"{shlex.quote(sys.executable)} {shlex.quote(str(script))}"


class TestExampleHookConfigs:
    def test_shipped_example_json_configs_are_valid(self):
        claude_cfg = json.loads(CLAUDE_CONFIG_EXAMPLE.read_text(encoding="utf-8"))
        assert "hooks" in claude_cfg
        assert "PreToolUse" in claude_cfg["hooks"]
        entries = claude_cfg["hooks"]["PreToolUse"]
        assert len(entries) >= 1
        assert "claude_code_sql_check.py" in entries[0]["hooks"][0]["command"]

        cursor_cfg = json.loads(CURSOR_CONFIG_EXAMPLE.read_text(encoding="utf-8"))
        assert cursor_cfg["version"] == 1
        assert "beforeMCPExecution" in cursor_cfg["hooks"]
        assert "beforeShellExecution" in cursor_cfg["hooks"]
        for event in ("beforeMCPExecution", "beforeShellExecution"):
            hook_entry = cursor_cfg["hooks"][event][0]
            assert "cursor_sql_check.py" in hook_entry["command"]
            assert hook_entry["failClosed"] is True


class TestClaudeCodeHook:
    def test_allowed_sql_via_mcp_and_bash(self, sqlkeeper_project: Path):
        mcp_payload = {
            "hook_event_name": "PreToolUse",
            "tool_name": "mcp__postgres__query",
            "tool_input": {
                "sql": (
                    "SELECT order_id, amount FROM sales.orders "
                    "WHERE order_date = '2026-03-01' AND tenant_id = 42"
                )
            },
            "cwd": str(sqlkeeper_project),
        }
        _, out = _run_hook(CLAUDE_HOOK, mcp_payload)
        assert out == {}

        bash_payload = {
            "hook_event_name": "PreToolUse",
            "tool_name": "Bash",
            "tool_input": {
                "command": (
                    "PGSSLMODE=require psql -d analytics -c "
                    "\"SELECT order_id FROM sales.orders WHERE order_date = '2026-03-01' AND tenant_id = 42\""
                )
            },
            "cwd": str(sqlkeeper_project),
        }
        _, bash_out = _run_hook(CLAUDE_HOOK, bash_payload)
        assert bash_out == {}

    @pytest.mark.parametrize(
        "payload",
        [
            {
                "tool_name": "mcp__postgres__query",
                "tool_input": {"sql": "DELETE FROM sales.orders WHERE order_id = 1"},
            },
            {
                "tool_name": "mcp__postgres__execute_sql",
                "tool_input": {"query": "DROP TABLE sales.orders"},
            },
            {
                "tool_name": "mcp__postgres__query",
                "tool_input": {"sql": "SELECT 1; DROP TABLE sales.orders"},
            },
            {
                "tool_name": "Bash",
                "tool_input": {
                    "command": "psql -c \"SELECT 1\" -c \"DELETE FROM sales.orders\""
                },
            },
            {
                "tool_name": "Bash",
                "tool_input": {
                    "command": "echo checking && sqlite3 demo.db \"UPDATE sales_orders SET amount = 0\""
                },
            },
            {
                "tool_name": "Bash",
                "tool_input": {
                    "command": "duckdb analytics.db -c \"TRUNCATE TABLE sales.orders\""
                },
            },
        ],
    )
    def test_blocked_sql_returns_deny(self, sqlkeeper_project: Path, payload: dict[str, Any]):
        payload = {**payload, "cwd": str(sqlkeeper_project)}
        _, out = _run_hook(CLAUDE_HOOK, payload)
        hso = out["hookSpecificOutput"]
        assert hso["hookEventName"] == "PreToolUse"
        assert hso["permissionDecision"] == "deny"
        assert hso["permissionDecisionReason"]

    def test_missing_filter_warning_default_vs_strict(self, sqlkeeper_project: Path):
        payload = {
            "tool_name": "mcp__postgres__query",
            "tool_input": {"sql": "SELECT * FROM sales.orders"},
            "cwd": str(sqlkeeper_project),
        }

        # Default (warn) mode: allowed, with warnings surfaced in additionalContext.
        _, warn_out = _run_hook(CLAUDE_HOOK, payload)
        warn_hso = warn_out["hookSpecificOutput"]
        assert "permissionDecision" not in warn_hso
        assert "order_date" in warn_hso["additionalContext"]
        assert "tenant_id" in warn_hso["additionalContext"]

        # Strict mode via CLI flag: blocked.
        _, strict_flag_out = _run_hook(CLAUDE_HOOK, payload, extra_args=["--strict"])
        strict_hso = strict_flag_out["hookSpecificOutput"]
        assert strict_hso["permissionDecision"] == "deny"
        assert "order_date" in strict_hso["permissionDecisionReason"]
        assert "tenant_id" in strict_hso["permissionDecisionReason"]

        # Strict mode via environment variable: blocked.
        _, strict_env_out = _run_hook(
            CLAUDE_HOOK,
            payload,
            env_overrides={"SQLKEEPER_HOOK_STRICT": "1"},
        )
        assert strict_env_out["hookSpecificOutput"]["permissionDecision"] == "deny"

    def test_non_sql_tools_and_missing_sql_input_pass_cleanly(self, sqlkeeper_project: Path):
        cases = [
            {"tool_name": "Read", "tool_input": {"file_path": "README.md"}},
            {"tool_name": "Bash", "tool_input": {"command": "git status && ls -la"}},
            {"tool_name": "Bash", "tool_input": {"command": "sqlite3 demo.db \".tables\""}},
            {"tool_name": "mcp__github__search_issues", "tool_input": {"query": "sql hooks"}},
            {"tool_name": "mcp__sqlkeeper__get_knowledge", "tool_input": {"topic": "orders"}},
            {"tool_name": "mcp__postgres__query", "tool_input": {}},
        ]
        for case in cases:
            case["cwd"] = str(sqlkeeper_project)
            _, out = _run_hook(CLAUDE_HOOK, case)
            assert out == {}, f"Unexpected output for non-SQL case {case}: {out}"

    def test_failed_checker_invocations_fail_closed(self, sqlkeeper_project: Path, tmp_path: Path):
        payload = {
            "tool_name": "mcp__postgres__query",
            "tool_input": {
                "sql": "SELECT 1 FROM sales.orders WHERE order_date = '2026-03-01' AND tenant_id = 1"
            },
            "cwd": str(sqlkeeper_project),
        }

        # 1. Missing executable
        _, missing_out = _run_hook(
            CLAUDE_HOOK,
            payload,
            extra_args=["--sqlkeeper-cmd", "/nonexistent/sqlkeeper-does-not-exist"],
            use_default_sqlkeeper_cmd=False,
        )
        assert missing_out["hookSpecificOutput"]["permissionDecision"] == "deny"
        assert "not found" in missing_out["hookSpecificOutput"]["permissionDecisionReason"].lower()

        # 2. Broken checker exiting non-zero with non-JSON output
        broken_cmd = _write_fake_checker(
            tmp_path,
            "broken_checker.py",
            "import sys\nprint('not-json-output')\nprint('fatal crash', file=sys.stderr)\nsys.exit(2)\n",
        )
        _, broken_out = _run_hook(
            CLAUDE_HOOK,
            payload,
            extra_args=["--sqlkeeper-cmd", broken_cmd],
            use_default_sqlkeeper_cmd=False,
        )
        assert broken_out["hookSpecificOutput"]["permissionDecision"] == "deny"
        assert "invalid json" in broken_out["hookSpecificOutput"]["permissionDecisionReason"].lower()

        # 3. Checker returning empty stdout with non-zero exit
        empty_cmd = _write_fake_checker(
            tmp_path,
            "empty_checker.py",
            "import sys\nprint('segfault', file=sys.stderr)\nsys.exit(1)\n",
        )
        _, empty_out = _run_hook(
            CLAUDE_HOOK,
            payload,
            extra_args=["--sqlkeeper-cmd", empty_cmd],
            use_default_sqlkeeper_cmd=False,
        )
        assert empty_out["hookSpecificOutput"]["permissionDecision"] == "deny"
        assert "no json" in empty_out["hookSpecificOutput"]["permissionDecisionReason"].lower()

        # 4. Checker timing out
        slow_cmd = _write_fake_checker(
            tmp_path,
            "slow_checker.py",
            "import time\ntime.sleep(2)\n",
        )
        _, timeout_out = _run_hook(
            CLAUDE_HOOK,
            payload,
            extra_args=["--sqlkeeper-cmd", slow_cmd, "--timeout", "0.1"],
            use_default_sqlkeeper_cmd=False,
        )
        assert timeout_out["hookSpecificOutput"]["permissionDecision"] == "deny"
        assert "timed out" in timeout_out["hookSpecificOutput"]["permissionDecisionReason"].lower()

        # 5. Malformed stdin JSON
        _, bad_stdin_out = _run_hook(CLAUDE_HOOK, "{not valid json")
        assert bad_stdin_out["hookSpecificOutput"]["permissionDecision"] == "deny"
        assert "invalid json" in bad_stdin_out["hookSpecificOutput"]["permissionDecisionReason"].lower()

    def test_shell_metacharacters_and_leading_comment_are_safe(
        self, sqlkeeper_project: Path, tmp_path: Path
    ):
        marker = tmp_path / "pwned_claude"
        tricky_sql = (
            "-- leading SQL comment that starts with dashes\n"
            f"SELECT '$(touch {marker})' AS cmd_sub,\n"
            f"       '`touch {marker}`' AS backticks,\n"
            "       'it''s; safe \"quoted\"' AS txt\n"
            "FROM sales.orders\n"
            "WHERE order_date = '2026-03-01'\n"
            "  AND tenant_id = 7"
        )
        mcp_payload = {
            "tool_name": "mcp__postgres__query",
            "tool_input": {"sql": tricky_sql},
            "cwd": str(sqlkeeper_project),
        }
        _, out = _run_hook(CLAUDE_HOOK, mcp_payload)
        assert out == {}
        assert not marker.exists()

        # Also test via Bash with single-quoted SQL containing $(), backticks, and semicolons.
        bash_sql = (
            f"SELECT '$(touch {marker})' AS a, '`touch {marker}`' AS b, 'x; y' AS c "
            "FROM sales.orders WHERE order_date = '2026-03-01' AND tenant_id = 7"
        )
        bash_payload = {
            "tool_name": "Bash",
            "tool_input": {"command": f"psql -c {shlex.quote(bash_sql)}"},
            "cwd": str(sqlkeeper_project),
        }
        _, bash_out = _run_hook(CLAUDE_HOOK, bash_payload)
        assert bash_out == {}
        assert not marker.exists()

        # Unclosed quotes around a SQL CLI fail closed.
        _, unclosed_out = _run_hook(
            CLAUDE_HOOK,
            {
                "tool_name": "Bash",
                "tool_input": {"command": 'psql -c "SELECT 1'},
                "cwd": str(sqlkeeper_project),
            },
        )
        assert unclosed_out["hookSpecificOutput"]["permissionDecision"] == "deny"


class TestCursorHook:
    def test_allowed_sql_mcp_string_and_dict_and_shell(self, sqlkeeper_project: Path):
        valid_sql = (
            "SELECT order_id FROM sales.orders "
            "WHERE order_date = '2026-03-01' AND tenant_id = 9"
        )
        # Cursor beforeMCPExecution with JSON-encoded string tool_input (and launch command field)
        mcp_str_payload = {
            "hook_event_name": "beforeMCPExecution",
            "tool_name": "query",
            "tool_input": json.dumps({"sql": valid_sql}),
            "mcp_server_name": "postgres",
            "command": "uvx postgres-mcp",
            "workspace_roots": [str(sqlkeeper_project)],
        }
        _, out1 = _run_hook(CURSOR_HOOK, mcp_str_payload)
        assert out1 == {"permission": "allow"}

        # Cursor beforeMCPExecution with parsed dict tool_input
        mcp_dict_payload = {
            "hook_event_name": "beforeMCPExecution",
            "tool_name": "execute_sql",
            "tool_input": {"query": valid_sql},
            "workspace_roots": [str(sqlkeeper_project)],
        }
        _, out2 = _run_hook(CURSOR_HOOK, mcp_dict_payload)
        assert out2 == {"permission": "allow"}

        # Cursor beforeShellExecution with psql
        shell_payload = {
            "hook_event_name": "beforeShellExecution",
            "command": f"psql -d analytics --command={shlex.quote(valid_sql)}",
            "cwd": str(sqlkeeper_project),
        }
        _, out3 = _run_hook(CURSOR_HOOK, shell_payload)
        assert out3 == {"permission": "allow"}

        # Cursor preToolUse with MCP tool
        pre_payload = {
            "hook_event_name": "preToolUse",
            "tool_name": "run_query",
            "tool_input": {"sql": valid_sql},
            "cwd": str(sqlkeeper_project),
        }
        _, out4 = _run_hook(CURSOR_HOOK, pre_payload)
        assert out4 == {"permission": "allow"}

    @pytest.mark.parametrize(
        "payload",
        [
            {
                "hook_event_name": "beforeMCPExecution",
                "tool_name": "query",
                "tool_input": json.dumps({"sql": "DELETE FROM sales.orders"}),
            },
            {
                "hook_event_name": "beforeShellExecution",
                "command": "psql -c \"DROP TABLE sales.orders\"",
            },
            {
                "hook_event_name": "beforeShellExecution",
                "command": "bq query --use_legacy_sql=false \"DELETE FROM sales.orders WHERE true\"",
            },
            {
                "hook_event_name": "preToolUse",
                "tool_name": "shell",
                "tool_input": {"command": "duckdb analytics.db \"CREATE TABLE evil (id INT)\""},
            },
        ],
    )
    def test_blocked_sql_returns_deny(self, sqlkeeper_project: Path, payload: dict[str, Any]):
        payload = {**payload, "workspace_roots": [str(sqlkeeper_project)]}
        _, out = _run_hook(CURSOR_HOOK, payload)
        assert out["permission"] == "deny"
        assert out["user_message"]
        assert out["agent_message"]

    def test_missing_filter_warning_default_vs_strict(self, sqlkeeper_project: Path):
        payload = {
            "hook_event_name": "beforeMCPExecution",
            "tool_name": "query",
            "tool_input": json.dumps({"sql": "SELECT * FROM sales.orders"}),
            "workspace_roots": [str(sqlkeeper_project)],
        }

        # Default (warn) mode: allowed, warnings surfaced in user_message & agent_message.
        _, warn_out = _run_hook(CURSOR_HOOK, payload)
        assert warn_out["permission"] == "allow"
        assert "order_date" in warn_out["user_message"]
        assert "tenant_id" in warn_out["agent_message"]

        # Strict via CLI flag: blocked.
        _, strict_out = _run_hook(CURSOR_HOOK, payload, extra_args=["--strict"])
        assert strict_out["permission"] == "deny"
        assert "order_date" in strict_out["agent_message"]
        assert "tenant_id" in strict_out["user_message"]

        # Strict via env var: blocked.
        _, strict_env_out = _run_hook(
            CURSOR_HOOK,
            payload,
            env_overrides={"SQLKEEPER_HOOK_STRICT": "true"},
        )
        assert strict_env_out["permission"] == "deny"

    def test_non_sql_calls_pass_cleanly(self, sqlkeeper_project: Path):
        cases = [
            {
                "hook_event_name": "beforeShellExecution",
                "command": "uv run pytest -q",
                "cwd": str(sqlkeeper_project),
            },
            {
                "hook_event_name": "beforeMCPExecution",
                "tool_name": "web_search",
                "tool_input": json.dumps({"query": "cursor hooks documentation"}),
                "workspace_roots": [str(sqlkeeper_project)],
            },
            {
                "hook_event_name": "beforeMCPExecution",
                "tool_name": "query",
                "tool_input": "{}",
                "workspace_roots": [str(sqlkeeper_project)],
            },
        ]
        for case in cases:
            _, out = _run_hook(CURSOR_HOOK, case)
            assert out == {"permission": "allow"}

    def test_failed_checker_and_malformed_inputs_fail_closed(
        self, sqlkeeper_project: Path, tmp_path: Path
    ):
        valid_payload = {
            "hook_event_name": "beforeMCPExecution",
            "tool_name": "query",
            "tool_input": json.dumps(
                {
                    "sql": (
                        "SELECT 1 FROM sales.orders "
                        "WHERE order_date = '2026-03-01' AND tenant_id = 1"
                    )
                }
            ),
            "workspace_roots": [str(sqlkeeper_project)],
        }

        # 1. Missing binary
        _, missing_out = _run_hook(
            CURSOR_HOOK,
            valid_payload,
            extra_args=["--sqlkeeper-cmd", "/nonexistent/sqlkeeper-bin"],
            use_default_sqlkeeper_cmd=False,
        )
        assert missing_out["permission"] == "deny"
        assert "not found" in missing_out["agent_message"].lower()

        # 2. Broken executable outputting garbage JSON
        broken_cmd = _write_fake_checker(
            tmp_path,
            "cursor_broken.py",
            "import sys\nprint('<html>500</html>')\nsys.exit(1)\n",
        )
        _, broken_out = _run_hook(
            CURSOR_HOOK,
            valid_payload,
            extra_args=["--sqlkeeper-cmd", broken_cmd],
            use_default_sqlkeeper_cmd=False,
        )
        assert broken_out["permission"] == "deny"
        assert "invalid json" in broken_out["agent_message"].lower()

        # 3. Malformed tool_input JSON string on SQL MCP tool
        _, bad_tool_input = _run_hook(
            CURSOR_HOOK,
            {
                "hook_event_name": "beforeMCPExecution",
                "tool_name": "query",
                "tool_input": "{broken",
                "workspace_roots": [str(sqlkeeper_project)],
            },
        )
        assert bad_tool_input["permission"] == "deny"
        assert "tool_input" in bad_tool_input["agent_message"].lower()

        # 4. Malformed stdin JSON
        _, bad_stdin = _run_hook(CURSOR_HOOK, "")
        assert bad_stdin["permission"] == "deny"
        assert "empty stdin" in bad_stdin["agent_message"].lower()

    def test_shell_metacharacters_and_leading_comment_are_safe(
        self, sqlkeeper_project: Path, tmp_path: Path
    ):
        marker = tmp_path / "pwned_cursor"
        tricky_sql = (
            "-- comment with leading dashes\n"
            f"SELECT '$(touch {marker})' AS a,\n"
            f"       '`touch {marker}`' AS b,\n"
            "       'semi; colon \"quotes\"' AS c\n"
            "FROM sales.orders\n"
            "WHERE order_date = '2026-03-01' AND tenant_id = 3"
        )
        payload = {
            "hook_event_name": "beforeMCPExecution",
            "tool_name": "query",
            "tool_input": json.dumps({"sql": tricky_sql}),
            "workspace_roots": [str(sqlkeeper_project)],
        }
        _, out = _run_hook(CURSOR_HOOK, payload)
        assert out == {"permission": "allow"}
        assert not marker.exists()


class TestHookReviewRegressions:
    @pytest.mark.parametrize(
        "shell_cmd",
        [
            "echo checking &&\npsql -c 'DELETE FROM sales.orders'",
            "psql -Atc 'DELETE FROM sales.orders'",
            "env -u PGHOST psql -c 'DELETE FROM sales.orders'",
            "sqlite3 -separator '|' demo.db 'DELETE FROM sales.orders'",
            'echo "$(psql -c \'DELETE FROM sales.orders\')"',
            "echo `psql -c 'DELETE FROM sales.orders'`",
            "mysql -p -e 'DELETE FROM sales.orders'",
            "mysql -psecret_e -e 'DELETE FROM sales.orders'",
            "psql 2>&1 -c 'DELETE FROM sales.orders'",
            "10>&1 psql -c 'DELETE FROM sales.orders'",
        ],
    )
    def test_both_adapters_deny_tricky_shell_sql_invocations(
        self, sqlkeeper_project: Path, shell_cmd: str
    ):
        _, claude_out = _run_hook(
            CLAUDE_HOOK,
            {
                "tool_name": "Bash",
                "tool_input": {"command": shell_cmd},
                "cwd": str(sqlkeeper_project),
            },
        )
        assert claude_out["hookSpecificOutput"]["permissionDecision"] == "deny"

        _, cursor_out = _run_hook(
            CURSOR_HOOK,
            {
                "hook_event_name": "beforeShellExecution",
                "command": shell_cmd,
                "workspace_roots": [str(sqlkeeper_project)],
            },
        )
        assert cursor_out["permission"] == "deny"

    def test_psql_username_containing_c_does_not_false_positive(self, sqlkeeper_project: Path):
        _, claude_out = _run_hook(
            CLAUDE_HOOK,
            {
                "tool_name": "Bash",
                "tool_input": {
                    "command": (
                        "psql -Ualice -c \"SELECT 1 FROM sales.orders "
                        "WHERE order_date = '2026-03-01' AND tenant_id = 1\""
                    )
                },
                "cwd": str(sqlkeeper_project),
            },
        )
        assert claude_out == {}

    def test_nested_double_quoted_command_substitution_allows_valid_sql(
        self, sqlkeeper_project: Path
    ):
        nested_cmd = 'echo "$(echo "$(psql -c \'SELECT 1\')")"'
        _, claude_out = _run_hook(
            CLAUDE_HOOK,
            {
                "tool_name": "Bash",
                "tool_input": {"command": nested_cmd},
                "cwd": str(sqlkeeper_project),
            },
        )
        assert claude_out == {}

        _, cursor_out = _run_hook(
            CURSOR_HOOK,
            {
                "hook_event_name": "beforeShellExecution",
                "command": nested_cmd,
                "workspace_roots": [str(sqlkeeper_project)],
            },
        )
        assert cursor_out == {"permission": "allow"}

    def test_claude_settings_matcher_dispatches_documented_mcp_tools_and_sets_on_failure(
        self, sqlkeeper_project: Path
    ):
        import re

        settings_path = REPO_ROOT / "examples" / "hooks" / "claude_settings.json"
        settings = json.loads(settings_path.read_text())
        entry = settings["hooks"]["PreToolUse"][0]
        matcher = entry["matcher"]
        assert entry["hooks"][0]["onFailure"] == "block"

        cases = [
            ("mcp__db__custom_query", {"query": "DELETE FROM sales.orders"}),
            ("mcp__db__raw_sql", {"query": "DROP TABLE sales.orders"}),
            ("mcp__db__execute", {"sql": "DELETE FROM sales.orders"}),
        ]
        for tool_name, tool_input in cases:
            assert re.fullmatch(matcher, tool_name), f"Matcher {matcher!r} missed {tool_name}"
            _, out = _run_hook(
                CLAUDE_HOOK,
                {
                    "tool_name": tool_name,
                    "tool_input": tool_input,
                    "cwd": str(sqlkeeper_project),
                },
            )
            assert out["hookSpecificOutput"]["permissionDecision"] == "deny"

    def test_strict_enforcement_applies_when_cwd_is_outside_project_root(
        self, sqlkeeper_project: Path, tmp_path: Path
    ):
        unrelated_cwd = tmp_path / "elsewhere"
        unrelated_cwd.mkdir()
        unfiltered = "SELECT * FROM sales.orders"

        _, claude_out = _run_hook(
            CLAUDE_HOOK,
            {
                "tool_name": "mcp__postgres__query",
                "tool_input": {"sql": unfiltered},
                "cwd": str(unrelated_cwd),
            },
            extra_args=["--strict"],
            env_overrides={"CLAUDE_PROJECT_DIR": str(sqlkeeper_project)},
        )
        assert claude_out["hookSpecificOutput"]["permissionDecision"] == "deny"
        assert "tenant_id" in claude_out["hookSpecificOutput"]["permissionDecisionReason"]

        _, cursor_out = _run_hook(
            CURSOR_HOOK,
            {
                "hook_event_name": "beforeMCPExecution",
                "tool_name": "query",
                "tool_input": {"sql": unfiltered},
                "cwd": str(unrelated_cwd),
                "workspace_roots": [str(sqlkeeper_project)],
            },
            extra_args=["--strict"],
        )
        assert cursor_out["permission"] == "deny"
        assert "tenant_id" in cursor_out["agent_message"]

    def test_cursor_pre_tool_use_mcp_colon_prefix_and_additional_context(
        self, sqlkeeper_project: Path
    ):
        _, deny_out = _run_hook(
            CURSOR_HOOK,
            {
                "hook_event_name": "preToolUse",
                "tool_name": "MCP:query",
                "tool_input": {"query": "DELETE FROM sales.orders"},
                "workspace_roots": [str(sqlkeeper_project)],
            },
        )
        assert deny_out["permission"] == "deny"

        _, warn_out = _run_hook(
            CURSOR_HOOK,
            {
                "hook_event_name": "preToolUse",
                "tool_name": "MCP:query",
                "tool_input": {"query": "SELECT * FROM sales.orders"},
                "workspace_roots": [str(sqlkeeper_project)],
            },
        )
        assert warn_out["permission"] == "allow"
        assert "order_date" in warn_out["additional_context"]

    def test_multiple_sql_arguments_in_mcp_payload_are_all_validated(
        self, sqlkeeper_project: Path
    ):
        multi_input = {"sql": "SELECT 1", "query": "DELETE FROM sales.orders"}

        _, claude_out = _run_hook(
            CLAUDE_HOOK,
            {
                "tool_name": "mcp__postgres__query",
                "tool_input": multi_input,
                "cwd": str(sqlkeeper_project),
            },
        )
        assert claude_out["hookSpecificOutput"]["permissionDecision"] == "deny"

        _, cursor_out = _run_hook(
            CURSOR_HOOK,
            {
                "hook_event_name": "beforeMCPExecution",
                "tool_name": "query",
                "tool_input": multi_input,
                "workspace_roots": [str(sqlkeeper_project)],
            },
        )
        assert cursor_out["permission"] == "deny"
