"""Tests for release tag verification and packaging consistency."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

_SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "verify_release_tag.py"
_SPEC = importlib.util.spec_from_file_location("verify_release_tag", _SCRIPT_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MOD)


def _write_fake_repo(root: Path, pyproject_ver: str, init_ver: str) -> None:
    (root / "pyproject.toml").write_text(
        f'[project]\nname = "sqlkeeper"\nversion = "{pyproject_ver}"\n',
        encoding="utf-8",
    )
    pkg = root / "sqlkeeper"
    pkg.mkdir(parents=True, exist_ok=True)
    (pkg / "__init__.py").write_text(f'__version__ = "{init_ver}"\n', encoding="utf-8")


class TestReleaseTagVerification:
    def test_repo_pyproject_and_init_versions_match(self):
        repo_root = Path(__file__).resolve().parent.parent
        pyproject_ver = _MOD.read_pyproject_version(repo_root)
        init_ver = _MOD.read_init_version(repo_root)
        assert pyproject_ver == init_ver
        assert _MOD.verify_release_tag(f"v{pyproject_ver}", repo_root) == pyproject_ver
        assert _MOD.verify_release_tag(f"refs/tags/v{pyproject_ver}", repo_root) == pyproject_ver

    def test_rejects_mismatched_tag(self, tmp_path):
        _write_fake_repo(tmp_path, "0.2.0", "0.2.0")
        with pytest.raises(ValueError, match="does not match package version"):
            _MOD.verify_release_tag("v0.1.0", tmp_path)

    def test_rejects_missing_v_prefix(self, tmp_path):
        _write_fake_repo(tmp_path, "0.2.0", "0.2.0")
        with pytest.raises(ValueError, match="must start with 'v'"):
            _MOD.verify_release_tag("0.2.0", tmp_path)

    def test_rejects_pyproject_vs_init_mismatch(self, tmp_path):
        _write_fake_repo(tmp_path, "0.2.0", "0.1.0")
        with pytest.raises(ValueError, match="Package version mismatch"):
            _MOD.verify_release_tag("v0.2.0", tmp_path)
