"""Verify that a release Git tag matches pyproject.toml and sqlkeeper.__version__."""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

_INIT_VERSION_RE = re.compile(r'^__version__\s*=\s*["\']([^"\']+)["\']', re.MULTILINE)
_PYPROJECT_VERSION_RE = re.compile(r'^version\s*=\s*["\']([^"\']+)["\']', re.MULTILINE)


def read_pyproject_version(repo_root: Path) -> str:
    text = (repo_root / "pyproject.toml").read_text(encoding="utf-8")
    try:
        import tomllib

        data = tomllib.loads(text)
        version = data.get("project", {}).get("version")
    except ModuleNotFoundError:
        match = _PYPROJECT_VERSION_RE.search(text)
        version = match.group(1) if match else None
    if not isinstance(version, str) or not version.strip():
        raise ValueError("Missing [project].version in pyproject.toml")
    return version.strip()


def read_init_version(repo_root: Path) -> str:
    text = (repo_root / "sqlkeeper" / "__init__.py").read_text(encoding="utf-8")
    match = _INIT_VERSION_RE.search(text)
    if not match:
        raise ValueError("Missing __version__ in sqlkeeper/__init__.py")
    return match.group(1).strip()


def normalize_tag(raw_tag: str) -> str:
    return raw_tag.strip().removeprefix("refs/tags/")


def verify_release_tag(raw_tag: str, repo_root: Path) -> str:
    """Validate tag format and exact match with package metadata. Returns normalized version."""
    tag = normalize_tag(raw_tag)
    if not tag.startswith("v") or len(tag) < 2:
        raise ValueError(f"Release tag must start with 'v' (e.g. v0.1.0), got {raw_tag!r}")

    tag_version = tag[1:]
    pyproject_version = read_pyproject_version(repo_root)
    init_version = read_init_version(repo_root)

    if pyproject_version != init_version:
        raise ValueError(
            f"Package version mismatch: pyproject.toml has {pyproject_version!r} "
            f"but sqlkeeper/__init__.py has {init_version!r}"
        )

    if tag_version != pyproject_version:
        raise ValueError(
            f"Git tag {tag!r} (version {tag_version!r}) does not match package version "
            f"{pyproject_version!r} in pyproject.toml"
        )

    return pyproject_version


def main(argv: list[str] | None = None) -> int:
    args = argv if argv is not None else sys.argv[1:]
    raw_tag = (
        args[0]
        if args
        else os.environ.get("RELEASE_TAG")
        or os.environ.get("GIT_REF_NAME")
        or os.environ.get("TANGLED_REF")
        or ""
    )
    repo_root = Path(__file__).resolve().parent.parent
    if not raw_tag:
        print(
            "Error: no release tag provided. Pass tag as an argument or set RELEASE_TAG.",
            file=sys.stderr,
        )
        return 1
    try:
        version = verify_release_tag(raw_tag, repo_root)
    except ValueError as exc:
        print(f"Release tag check failed: {exc}", file=sys.stderr)
        return 1
    print(f"Release tag verified: v{version}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
