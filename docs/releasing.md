# Releasing SQLKeeper to PyPI

SQLKeeper publishes source (`sdist`) and wheel (`bdist_wheel`) distributions to PyPI automatically when a version tag (`vX.Y.Z`) is pushed to Tangled.

## One-Time Secret Setup

Keep publication credentials out of Git, config files, and command output:

1. Create a PyPI API token scoped to the `sqlkeeper` project at <https://pypi.org/manage/account/token/> (for the initial release before the project exists on PyPI, use an account-scoped token, then replace it with a project-scoped token immediately after `0.1.0` is live).
2. In Tangled repository settings (**Pipelines → Secrets**), add a secret named `UV_PUBLISH_TOKEN` containing the `pypi-...` token value.
3. Never commit `.pypirc` or echo `UV_PUBLISH_TOKEN` in scripts or CI logs. The release workflow explicitly runs with `set +x` and relies on `uv publish` reading `UV_PUBLISH_TOKEN` from the environment.

## Cutting a Release

1. Update the version in **both**:
   - `pyproject.toml` (`[project].version`)
   - `sqlkeeper/__init__.py` (`__version__`)
2. Refresh `uv.lock` (`uv lock`) and verify locally:
   ```bash
   uv sync --extra duckdb
   uv run ruff check .
   uv run pytest -rs
   python3 scripts/verify_release_tag.py "v$(python3 -c 'import sqlkeeper; print(sqlkeeper.__version__)')"
   ```
3. Merge the version-bump PR to `main` and confirm CI is green.
4. Create an annotated Git tag matching the package version and push it:
   ```bash
   git checkout main && git pull origin main
   git tag -a v0.1.0 -m "Release v0.1.0"
   git push origin v0.1.0
   ```

Spindle runs `.tangled/workflows/release.yml`, which:
1. Verifies the Git tag matches `pyproject.toml` and `sqlkeeper.__version__`.
2. Runs `ruff check .` and `uv run pytest -rs` with DuckDB installed.
3. Builds the wheel and sdist (`uv build`) and validates package metadata (`uvx twine check dist/*`).
4. Smoke-tests the built wheel in a clean temporary directory outside the repository checkout (testing offline `sqlkeeper check` and live SQLite `sqlkeeper query`).
5. Publishes `dist/*` to PyPI via `uv publish`.

## Testing Against TestPyPI First

To dry-run publication without touching production PyPI:

```bash
rm -rf dist && uv build && uvx twine check dist/*
UV_PUBLISH_URL="https://test.pypi.org/legacy/" \
UV_PUBLISH_TOKEN="<testpypi-token>" \
uv publish dist/*
```

## Post-Release Clean-Environment Verification

From a fresh directory outside the Git checkout, verify the documented `uvx` quickstart commands against PyPI:

```bash
TMPDIR="$(mktemp -d)" && cd "$TMPDIR"
python3 -c "import sqlite3; c=sqlite3.connect('demo.db'); c.execute('CREATE TABLE orders (id INT, total REAL)'); c.execute('INSERT INTO orders VALUES (1, 42.5)'); c.commit(); c.close()"

# Offline SQL check example
uvx --refresh sqlkeeper --dialect postgres check "SELECT * FROM sales.orders"

# Live SQLite query example
uvx sqlkeeper --dsn "sqlite:///$TMPDIR/demo.db" query "SELECT id, total FROM orders"
```

## Handling a Failed Release

### Failure Before Upload (tag mismatch, lint/test failure, metadata or smoke-test failure)

Nothing has been published to PyPI yet:

1. Delete the bad tag locally and remotely:
   ```bash
   git tag -d vX.Y.Z
   git push origin :refs/tags/vX.Y.Z
   ```
2. Fix the issue on a feature branch and merge a PR into `main`.
3. Recreate and push `vX.Y.Z`.

### Failure During or After Upload (partial upload or broken published release)

PyPI filenames are immutable—**never** delete a release on PyPI expecting to re-upload the same version number (PyPI permanently rejects reused filenames):

1. If the published version is broken or unsafe, **yank** it on PyPI (<https://pypi.org/manage/project/sqlkeeper/releases/>) with a short explanation so new installs avoid it while existing pinned lockfiles do not break.
2. Fix the problem on a feature branch and merge into `main`.
3. Bump the version to the next patch release (`vX.Y.(Z+1)`) in `pyproject.toml` and `sqlkeeper/__init__.py` (or `vX.Y.Z.post1` for metadata-only fixes), merge, and push the new tag.
