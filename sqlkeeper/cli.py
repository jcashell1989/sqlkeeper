"""CLI interface for sqlkeeper."""

from __future__ import annotations

import asyncio
import getpass
import json
import shlex
from pathlib import Path

import click
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.table import Table

from sqlkeeper.config import Config, infer_dialect_from_dsn, load_config
from sqlkeeper.knowledge.backend import create_knowledge_backend

console = Console()


def _apply_cli_overrides(
    config: Config,
    *,
    dialect: str | None = None,
    dsn: str | None = None,
) -> Config:
    if dsn:
        config.dsn = dsn
        config.backend.dsn = dsn
        config.backend.type = "direct"
        if not dialect and not config.dialect:
            config.dialect = infer_dialect_from_dsn(dsn)
    if dialect:
        config.dialect = dialect.strip().lower()
    return config


@click.group()
@click.option("--config", "config_path", default=None, help="Path to sqlkeeper.yaml")
@click.option(
    "--dialect",
    default=None,
    help="Override SQL dialect (e.g., sqlite, duckdb, postgres, trino, snowflake, bigquery)",
)
@click.option(
    "--dsn",
    default=None,
    help="Override direct database DSN (e.g., sqlite:///demo.db, postgresql://...)",
)
@click.option(
    "--prompt-password",
    is_flag=True,
    default=False,
    help=(
        "Prompt for TRINO_PASSWORD securely (no echo). "
        "Use with TRINO_USERNAME set to enable password auth without writing credentials to disk."
    ),
)
@click.pass_context
def cli(ctx, config_path, dialect, dsn, prompt_password):
    """sqlkeeper — Git-backed tribal knowledge + SQL guardrail MCP server."""
    ctx.ensure_object(dict)
    ctx.obj["config_path"] = config_path
    ctx.obj["cli_dialect"] = dialect
    ctx.obj["cli_dsn"] = dsn

    if ctx.invoked_subcommand == "init" and not prompt_password:
        ctx.obj["config"] = None
        return

    try:
        config = load_config(config_path)
        config = _apply_cli_overrides(config, dialect=dialect, dsn=dsn)
    except (ValueError, TypeError) as exc:
        raise click.ClickException(str(exc)) from exc

    if prompt_password:
        if not config.trino_username:
            raise click.UsageError(
                "--prompt-password requires TRINO_USERNAME to be set (e.g. you@example.com)"
            )
        password = getpass.getpass(
            f"Trino password for {config.trino_username}: "
        ).rstrip("\r\n")
        if not password:
            raise click.UsageError(
                "--prompt-password requires a non-empty Trino password"
            )
        config.trino_password = password
    ctx.obj["config"] = config


@cli.command()
@click.argument("path", required=False, default=None)
@click.option(
    "--dialect",
    "init_dialect",
    default=None,
    help="SQL dialect to write into sqlkeeper.yaml (e.g., postgres, sqlite, duckdb, trino)",
)
@click.option(
    "--dsn",
    "init_dsn",
    default=None,
    help="Optional DSN template to write into sqlkeeper.yaml (inline credentials are replaced with ${ENV_VAR})",
)
@click.option(
    "--schema-dir",
    default=None,
    help="DDL schema directory to seed from during initialization",
)
@click.option(
    "--dbt-dir",
    default=None,
    help="dbt project directory to seed from during initialization",
)
@click.option(
    "--sqlmesh-dir",
    default=None,
    help="SQLMesh models directory to seed from during initialization",
)
@click.option(
    "--seed/--no-seed",
    default=None,
    help="Auto-seed detected sources on fresh init (default), force re-seeding (--seed), or skip (--no-seed)",
)
@click.pass_context
def init(
    ctx,
    path,
    init_dialect,
    init_dsn,
    schema_dir,
    dbt_dir,
    sqlmesh_dir,
    seed,
):
    """Scaffold sqlkeeper.yaml and .sqlkeeper/ in the project root."""
    from sqlkeeper.init import init_project

    dialect = init_dialect or ctx.obj.get("cli_dialect") or ""
    dsn = init_dsn or ctx.obj.get("cli_dsn") or ""
    config_path = ctx.obj.get("config_path")

    try:
        result = init_project(
            path,
            config_path=config_path,
            dialect=dialect,
            dsn=dsn,
            schema_dir=schema_dir,
            dbt_dir=dbt_dir,
            sqlmesh_dir=sqlmesh_dir,
            seed=seed,
        )
    except (ValueError, TypeError) as exc:
        console.print(f"[red]Initialization failed:[/red] {exc}")
        raise SystemExit(1) from exc

    console.print(
        f"[bold]Initialized sqlkeeper in {rich_escape(str(result.project_root))}[/bold]\n",
        soft_wrap=True,
    )

    cfg_status = (
        "[green]created[/green]"
        if result.config_created
        else "[dim]preserved (already exists)[/dim]"
    )
    kdir_status = (
        "[green]created[/green]"
        if result.knowledge_dir_created
        else "[dim]preserved (existing knowledge kept)[/dim]"
    )
    console.print(
        f"  Config:    {rich_escape(str(result.config_path))} ({cfg_status})",
        soft_wrap=True,
    )
    console.print(
        f"  Knowledge: {rich_escape(str(result.knowledge_dir))} ({kdir_status})",
        soft_wrap=True,
    )

    if result.credentials_redacted:
        console.print(
            "\n[yellow]Note:[/yellow] Inline credentials in --dsn were replaced with "
            "${...} environment variable placeholders so secrets are not stored in sqlkeeper.yaml."
        )

    sources = result.detected_sources
    if result.seeding_ran:
        console.print("\n[bold]Seeded detected sources:[/bold]")
        if sources.schema_dir is not None:
            console.print(
                f"  DDL ({rich_escape(str(sources.schema_dir))}): "
                f"[green]{result.seeded_schema_domains} domain(s)[/green]",
                soft_wrap=True,
            )
        if sources.dbt_dir is not None:
            console.print(
                f"  dbt ({rich_escape(str(sources.dbt_dir))}): "
                f"[green]{result.seeded_dbt_models} model(s)[/green]",
                soft_wrap=True,
            )
        if sources.sqlmesh_dir is not None:
            console.print(
                f"  SQLMesh ({rich_escape(str(sources.sqlmesh_dir))}): "
                f"[green]{result.seeded_sqlmesh_models} model(s)[/green]",
                soft_wrap=True,
            )
    elif result.seeding_skipped_existing:
        console.print(
            "\n[dim]Existing knowledge preserved; pass --seed or run `sqlkeeper knowledge seed` to refresh catalogs.[/dim]"
        )
    elif sources.any_found:
        console.print(
            "\n[dim]Detected local schema sources (skipped because --no-seed was set).[/dim]"
        )

    needs_config_flag = config_path is not None or result.project_root != Path.cwd().resolve()
    cfg_prefix = (
        f"--config {shlex.quote(str(result.config_path))} " if needs_config_flag else ""
    )
    seed_flags: list[str] = []
    if schema_dir:
        seed_flags.append(f"--schema-dir {shlex.quote(str(schema_dir))}")
    if dbt_dir:
        seed_flags.append(f"--dbt-dir {shlex.quote(str(dbt_dir))}")
    if sqlmesh_dir:
        seed_flags.append(f"--sqlmesh-dir {shlex.quote(str(sqlmesh_dir))}")
    seed_flags_str = (" " + " ".join(seed_flags)) if seed_flags else ""

    console.print("\n[bold]Next steps:[/bold]")
    if not result.seeding_ran:
        console.print(
            "  1. Seed your knowledge catalog:\n"
            f"     sqlkeeper {cfg_prefix}knowledge seed{seed_flags_str or ' [--schema-dir ./schema] [--dbt-dir ./dbt] [--sqlmesh-dir ./sqlmesh/models]'}\n"
            f"     sqlkeeper {cfg_prefix}--dsn <DSN> knowledge seed --from-db --dry-run",
            markup=False,
            soft_wrap=True,
        )
    else:
        console.print(
            "  1. Re-seed anytime after schema changes or validate offline:\n"
            f"     sqlkeeper {cfg_prefix}knowledge seed{seed_flags_str}\n"
            f"     sqlkeeper {cfg_prefix}knowledge validate --offline",
            markup=False,
            soft_wrap=True,
        )

    dialect_flag = f"--dialect {shlex.quote(result.dialect)} " if result.dialect else ""
    console.print(
        f"  2. Check SQL offline against guardrails:\n"
        f'     sqlkeeper {cfg_prefix}{dialect_flag}check "SELECT 1" --json',
        markup=False,
        soft_wrap=True,
    )
    console.print(
        "  3. Start the MCP server for your coding agent:\n"
        f"     sqlkeeper {cfg_prefix}serve",
        markup=False,
        soft_wrap=True,
    )


@cli.command()
@click.argument("sql")
@click.option("--limit", "-l", default=None, type=int, help="Target row limit")
@click.option(
    "--strict",
    is_flag=True,
    default=False,
    help="Fail with non-zero exit code if guardrail warnings are present",
)
@click.option(
    "--preflight",
    is_flag=True,
    default=False,
    help="Run backend pre-flight scan/cost estimation when a backend is configured",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit machine-readable JSON output (ideal for CI and PreToolUse hooks)",
)
@click.pass_context
def check(ctx, sql, limit, strict, preflight, as_json):
    """Check SQL offline against sqlglot safety gates and knowledge guardrails."""
    from sqlkeeper.backends import BackendAuthError, PreflightEstimate, create_backend
    from sqlkeeper.executor import (
        check_query,
        is_blocking_violation,
        is_preflight_eligible,
        run_preflight_check,
    )

    config: Config = ctx.obj["config"]
    store = create_knowledge_backend(config, create_dirs=False)
    try:
        result = check_query(
            sql,
            config,
            limit=limit,
            knowledge_tables=store.get_known_tables(),
            table_rules=store.get_table_rules(),
        )
    finally:
        store.close()

    should_preflight = (
        result.error is None
        and (config.preflight.enabled or preflight)
        and is_preflight_eligible(result.validation)
    )
    if should_preflight:
        if config.is_backend_configured:
            try:
                backend = create_backend(config)
            except BackendAuthError as exc:
                result.error = f"Authentication error during pre-flight: {exc}"
                backend = None
            except Exception as exc:
                result.preflight = PreflightEstimate(
                    supported=False,
                    engine=config.effective_backend_type,
                    diagnostic=f"Pre-flight estimation failed and was skipped: {exc}",
                )
                backend = None

            if backend is not None:
                if not backend.supports_preflight:

                    async def _run_preflight_unsupported():
                        return await run_preflight_check(backend, result, config)

                    try:
                        result = asyncio.run(_run_preflight_unsupported())
                    except Exception as exc:
                        result.preflight = PreflightEstimate(
                            supported=False,
                            engine=config.effective_backend_type,
                            diagnostic=f"Pre-flight estimation failed and was skipped: {exc}",
                        )
                else:

                    async def _run_preflight():
                        async with backend:
                            return await run_preflight_check(backend, result, config)

                    try:
                        result = asyncio.run(_run_preflight())
                    except BackendAuthError as exc:
                        result.error = f"Authentication error during pre-flight: {exc}"
                    except Exception as exc:
                        result.preflight = PreflightEstimate(
                            supported=False,
                            engine=config.effective_backend_type,
                            diagnostic=f"Pre-flight estimation failed and was skipped: {exc}",
                        )
        elif preflight:
            result.preflight = PreflightEstimate(
                supported=False,
                diagnostic="Pre-flight cost estimation skipped: no execution backend configured.",
            )

    assumption_warnings = result.assumptions.warnings if result.assumptions else []
    preflight_warnings = list(result.preflight_warnings)
    warnings = [*assumption_warnings, *preflight_warnings]
    unknowns = result.assumptions.unknowns if result.assumptions else []
    violations = result.assumptions.filter_violations if result.assumptions else []
    pii_violations = (
        result.assumptions.pii_violations
        if result.assumptions
        else result.pii_violations
    )
    ok = result.error is None and (not strict or not warnings)

    if as_json:
        preflight_payload = (
            {
                "supported": result.preflight.supported,
                "engine": result.preflight.engine,
                "estimated_bytes": result.preflight.estimated_bytes,
                "estimated_rows": result.preflight.estimated_rows,
                "estimated_cost": result.preflight.estimated_cost,
                "summary": result.preflight.summary,
                "diagnostic": result.preflight.diagnostic,
                "warnings": preflight_warnings,
            }
            if result.preflight is not None
            else None
        )
        payload = {
            "ok": ok,
            "error": result.error,
            "sql_rewritten": result.sql_executed,
            "dialect": config.dialect,
            "filter_enforcement": config.filter_enforcement,
            "tables": result.validation.tables_referenced if result.validation else [],
            "warnings": warnings,
            "filter_violations": [
                {
                    "table": v.table,
                    "alias": v.alias,
                    "column": v.column,
                    "rule_type": v.rule_type,
                    "action": "block" if is_blocking_violation(v, config) else "warn",
                    "message": v.message,
                }
                for v in violations
            ],
            "pii_violations": [
                {
                    "table": v.table,
                    "alias": v.alias,
                    "column": v.column,
                    "output_column": v.output_column,
                    "match_type": v.match_type,
                    "action": (
                        "block"
                        if config.pii.enabled and config.pii.enforcement == "block"
                        else "warn"
                    ),
                    "message": v.message,
                }
                for v in pii_violations
            ],
            "unknowns": unknowns,
            "preflight": preflight_payload,
        }
        click.echo(json.dumps(payload, indent=2))
    elif result.error:
        console.print(f"[red]BLOCKED:[/red] {result.error}")
        if result.preflight is not None:
            if result.preflight.summary:
                console.print(f"[dim]Pre-flight estimate: {result.preflight.summary}[/dim]")
            if result.preflight.diagnostic:
                console.print(f"[dim]Pre-flight note: {result.preflight.diagnostic}[/dim]")
        for warning in preflight_warnings:
            console.print(f"[yellow]Pre-flight warning:[/yellow] {warning}")
    else:
        console.print("[green]VALID[/green]")
        if result.assumptions_text:
            console.print(f"\n{result.assumptions_text}")
        if result.preflight is not None:
            if result.preflight.summary:
                console.print(
                    f"\n[bold]Pre-flight estimate:[/bold] {result.preflight.summary}"
                )
            if result.preflight.diagnostic:
                console.print(
                    f"\n[dim]Pre-flight note: {result.preflight.diagnostic}[/dim]"
                )
        for warning in preflight_warnings:
            console.print(f"[yellow]Pre-flight warning:[/yellow] {warning}")
        console.print(f"\n[bold]Rewritten SQL:[/bold]\n{result.sql_executed}")
        if strict and warnings:
            console.print("\n[red]Failed --strict check due to guardrail warnings.[/red]")

    if not ok:
        raise SystemExit(1)


@cli.command()
@click.argument("table_name")
@click.pass_context
def schema(ctx, table_name):
    """Get the full schema for a table via the configured backend."""
    from sqlkeeper.backends import create_backend

    config: Config = ctx.obj["config"]
    backend = create_backend(config)
    if backend is None:
        console.print(
            "[red]No backend configured.[/red] Pass --dsn or configure a backend in sqlkeeper.yaml."
        )
        raise SystemExit(1)

    async def _run():
        async with backend:
            return await backend.get_table_schema(table_name)

    result = asyncio.run(_run())
    if result is None:
        console.print(f"[red]Table '{table_name}' not found[/red]")
        raise SystemExit(1)

    console.print(f"\n[bold]{result.qualified_name}[/bold]")
    if result.comment:
        console.print(f"[dim]{result.comment}[/dim]")

    table = Table(show_header=True, header_style="bold")
    table.add_column("Column")
    table.add_column("Type")
    table.add_column("Comment")
    for col in result.columns:
        table.add_row(col.name, col.data_type, col.comment)
    console.print(table)


@cli.group()
def knowledge():
    """Manage the git-backed knowledge base."""


@knowledge.command("list")
@click.option("--staged", is_flag=True, help="Show only staged entries")
@click.pass_context
def knowledge_list(ctx, staged):
    """List knowledge entries."""
    config: Config = ctx.obj["config"]
    store = create_knowledge_backend(config, create_dirs=False)
    try:
        if staged:
            entries = store.list_staged()
            title = "Staged Knowledge Entries"
        else:
            entries = store.get()
            title = "Knowledge Entries"
    finally:
        store.close()

    if not entries:
        console.print(f"[dim]No {title.lower()} found.[/dim]")
        return

    console.print(f"\n[bold]{title}[/bold] ({len(entries)})\n")
    for entry in entries:
        status_color = {"active": "green", "staged": "yellow", "stale": "red"}.get(
            entry.status, "white"
        )
        console.print(
            f"  [{status_color}]{entry.status:8s}[/{status_color}] "
            f"[bold]{entry.title}[/bold] "
            f"[dim]({entry.entry_type}, {entry.domain})[/dim]"
        )
        if entry.is_staged:
            console.print(f"           [dim]{entry.filepath}[/dim]")


@knowledge.command("approve")
@click.argument("file", required=False)
@click.option("--all", "approve_all", is_flag=True, help="Approve all staged entries")
@click.pass_context
def knowledge_approve(ctx, file, approve_all):
    """Approve staged knowledge entries."""
    config: Config = ctx.obj["config"]
    store = create_knowledge_backend(config)
    try:
        if approve_all:
            destinations = store.approve_all()
            if not destinations:
                console.print("[dim]No staged entries to approve.[/dim]")
                return
            for dest in destinations:
                console.print(f"[green]Approved![/green] {dest}")
            console.print(f"\n[bold]{len(destinations)}[/bold] entries approved.")
            return

        if not file:
            console.print("[red]Provide a filename or use --all[/red]")
            raise SystemExit(1)

        try:
            dest = store.approve(file)
            console.print(f"[green]Approved![/green] Moved to {dest}")
        except (FileNotFoundError, ValueError) as exc:
            console.print(f"[red]{exc}[/red]")
            raise SystemExit(1)
    finally:
        store.close()


@knowledge.command("reject")
@click.argument("file")
@click.pass_context
def knowledge_reject(ctx, file):
    """Reject a staged knowledge entry."""
    config: Config = ctx.obj["config"]
    store = create_knowledge_backend(config)
    try:
        store.reject(file)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise SystemExit(1)
    finally:
        store.close()
    console.print("[yellow]Rejected and removed.[/yellow]")


@knowledge.command("validate")
@click.option("--domain", default=None, help="Validate specific domain only")
@click.option(
    "--offline",
    is_flag=True,
    default=False,
    help="Validate offline against seeded domain catalogs (no DB connection required)",
)
@click.option(
    "--fail-on-issues",
    is_flag=True,
    default=False,
    help="Exit with code 1 if any stale or broken references are detected",
)
@click.pass_context
def knowledge_validate(ctx, domain, offline, fail_on_issues):
    """Validate knowledge entries against a live backend or offline seeded catalogs."""
    from sqlkeeper.backends import create_backend
    from sqlkeeper.knowledge.validator import validate_all_async, write_report

    config: Config = ctx.obj["config"]
    store = create_knowledge_backend(config)
    backend = None if offline else create_backend(config)

    async def _run():
        if backend is not None:
            async with backend:
                return await validate_all_async(
                    store,
                    backend=backend,
                    domain=domain,
                    dialect=config.dialect or None,
                )
        return await validate_all_async(
            store,
            backend=None,
            domain=domain,
            dialect=config.dialect or None,
        )

    try:
        report = asyncio.run(_run())
    finally:
        store.close()
    report_path = write_report(report, config.knowledge_dir)

    mode = "offline" if backend is None else "live"
    console.print(f"\n[bold]Validation Results ({mode})[/bold]")
    console.print(f"  Checked: {report.checked}")
    console.print(f"  Valid:   [green]{report.valid}[/green]")
    console.print(f"  Stale:   [yellow]{report.stale}[/yellow]")
    console.print(f"  Broken:  [red]{report.broken}[/red]")

    if report.issues:
        console.print("\n[bold]Issues:[/bold]")
        for issue in report.issues:
            color = "yellow" if issue.severity == "stale" else "red"
            console.print(
                f"  [{color}][{issue.severity}][/{color}] {issue.table}: {issue.issue}"
            )

    console.print(f"\nFull report: {report_path}")
    if fail_on_issues and (report.stale or report.broken):
        raise SystemExit(1)


@knowledge.command("seed")
@click.option(
    "--schema-dir",
    default=None,
    help="Directory containing CREATE TABLE DDL .sql files (default: <repo_root>/schema)",
)
@click.option(
    "--dbt-dir",
    default=None,
    help="dbt project directory (target/manifest.json and/or models/**/*.yml)",
)
@click.option(
    "--sqlmesh-dir",
    default=None,
    help="Directory containing SQLMesh model .sql files (default: <repo_root>/sqlmesh/models)",
)
@click.option(
    "--from-db",
    is_flag=True,
    default=False,
    help="Introspect schemas, tables, columns, and comments from the configured ExecutionBackend",
)
@click.option(
    "--schema",
    "schemas",
    multiple=True,
    help="Filter --from-db seeding to specific schema name(s) (repeatable)",
)
@click.option(
    "--include",
    "include_patterns",
    multiple=True,
    help="Glob pattern(s) of table names to include with --from-db (repeatable)",
)
@click.option(
    "--exclude",
    "exclude_patterns",
    multiple=True,
    help="Glob pattern(s) of table names to exclude with --from-db (repeatable)",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Preview --from-db domain catalogs without writing files",
)
@click.pass_context
def knowledge_seed(
    ctx,
    schema_dir,
    dbt_dir,
    sqlmesh_dir,
    from_db,
    schemas,
    include_patterns,
    exclude_patterns,
    dry_run,
):
    """Bootstrap knowledge idempotently from DDL schemas, dbt, SQLMesh, or a live backend."""
    from sqlkeeper.knowledge.seeder import (
        seed_from_backend,
        seed_from_dbt,
        seed_from_schema,
        seed_from_sqlmesh,
    )

    config: Config = ctx.obj["config"]
    repo_root = Path(config.repo_root)
    dialect = config.dialect or None

    if dry_run:
        if not from_db:
            raise click.UsageError(
                "--dry-run is currently supported only with --from-db."
            )
        if any((schema_dir, dbt_dir, sqlmesh_dir)):
            raise click.UsageError(
                "--dry-run cannot be combined with --schema-dir, --dbt-dir, or --sqlmesh-dir "
                "because local source seeders do not support dry-run preview."
            )

    if from_db:
        from sqlkeeper.backends import BackendError, create_backend

        backend = create_backend(config)
        if backend is None:
            console.print(
                "[red]No backend configured for --from-db.[/red] "
                "Pass --dsn or configure a direct/mcp_proxy backend in sqlkeeper.yaml."
            )
            raise SystemExit(1)

        async def _seed_live():
            async with backend:
                return await seed_from_backend(
                    backend,
                    config.knowledge_dir,
                    schemas=schemas,
                    include=include_patterns,
                    exclude=exclude_patterns,
                    dry_run=dry_run,
                )

        try:
            db_result = asyncio.run(_seed_live())
        except BackendError as exc:
            console.print(f"[red]Database seeding failed:[/red] {exc}")
            raise SystemExit(1) from exc

        header = (
            "[bold]Dry run — would seed from live backend:[/bold]\n"
            if dry_run
            else "[bold]Seeded from live backend:[/bold]\n"
        )
        console.print(header)
        console.print(
            f"  Database: [green]{db_result.tables_seeded} tables[/green] across "
            f"[green]{len(db_result.domains)} domains[/green] "
            f"({db_result.tables_skipped} skipped)"
        )
        for item in db_result.domains:
            action = "create" if item.created else "update"
            console.print(
                f"    - [{action}] {item.domain} ({len(item.tables)} tables): {item.filepath}"
            )

        # If no local source flags were also explicitly passed, stop here
        if not any((schema_dir, dbt_dir, sqlmesh_dir)):
            console.print(f"\nKnowledge base: {config.knowledge_dir}")
            return

    from sqlkeeper.init import detect_local_sources

    detected = detect_local_sources(repo_root)
    resolved_schema = schema_dir or str(detected.schema_dir or (repo_root / "schema"))
    resolved_sqlmesh = sqlmesh_dir or str(
        detected.sqlmesh_dir or (repo_root / "sqlmesh" / "models")
    )
    resolved_dbt = dbt_dir or (str(detected.dbt_dir) if detected.dbt_dir else None)

    console.print("[bold]Seeding knowledge base...[/bold]\n")

    try:
        domains = seed_from_schema(resolved_schema, config.knowledge_dir, dialect=dialect)
        console.print(f"  Schema:  [green]{domains} domains[/green] seeded")

        if resolved_dbt:
            dbt_models = seed_from_dbt(resolved_dbt, config.knowledge_dir)
            console.print(f"  dbt:     [green]{dbt_models} models[/green] processed")
        else:
            console.print("  dbt:     [dim]not detected (use --dbt-dir to specify)[/dim]")

        models = seed_from_sqlmesh(resolved_sqlmesh, config.knowledge_dir, dialect=dialect)
        console.print(f"  SQLMesh: [green]{models} models[/green] processed")
    except ValueError as exc:
        console.print(f"[red]Seeding failed:[/red] {exc}")
        raise SystemExit(1) from exc

    console.print(f"\nKnowledge base: {config.knowledge_dir}")


def _build_atproto_backend(config: Config, *, create_dirs: bool = False):
    """Build an AtprotoKnowledgeBackend from CLI config or exit with guidance."""
    from sqlkeeper.knowledge.atproto import AtprotoError, AtprotoKnowledgeBackend

    if not config.atproto.is_configured:
        console.print(
            "[red]ATProto knowledge backend is not enabled/configured.[/red]\n"
            "Configure an `atproto:` block in sqlkeeper.yaml or set "
            "SQLKEEPER_ATPROTO_PDS_URL (and SQLKEEPER_ATPROTO_DID / "
            "SQLKEEPER_ATPROTO_ALLOWED_DIDS) in your environment."
        )
        raise SystemExit(1)
    try:
        return AtprotoKnowledgeBackend(
            config.knowledge_dir,
            config.atproto,
            create_dirs=create_dirs,
        )
    except (AtprotoError, ValueError) as exc:
        console.print(f"[red]ATProto backend error:[/red] {rich_escape(str(exc))}", soft_wrap=True)
        raise SystemExit(1) from exc


def _has_sync_conflicts(report) -> bool:
    return any(
        "conflict" in item.reason.lower() or "invalidswap" in item.reason.lower()
        for item in report.skipped
    )


def _render_sync_report(report, *, as_json: bool) -> None:
    has_conflicts = _has_sync_conflicts(report)
    if as_json:
        click.echo(json.dumps(report.to_dict(), indent=2))
        if report.errors or has_conflicts:
            raise SystemExit(1)
        return

    for warning in report.warnings:
        console.print(f"[bold yellow]{rich_escape(warning)}[/bold yellow]", soft_wrap=True)

    prefix = "Dry run — " if report.dry_run else ""
    console.print(
        f"\n[bold]{prefix}ATProto {report.operation}[/bold] "
        f"[dim]({rich_escape(report.pds_url)})[/dim]",
        soft_wrap=True,
    )
    space_part = f", space={report.scope.space}" if report.scope.space else ""
    console.print(
        f"  Scope:   authority={rich_escape(report.scope.authority)}"
        f"{rich_escape(space_part)}, visibility={rich_escape(report.scope.visibility)}",
        soft_wrap=True,
    )
    console.print(f"  Pulled:  [green]{len(report.pulled)}[/green]")
    console.print(f"  Pushed:  [green]{len(report.pushed)}[/green]")
    console.print(f"  Deleted: [yellow]{len(report.deleted)}[/yellow]")
    console.print(f"  Skipped: [dim]{len(report.skipped)}[/dim]")
    if report.errors:
        console.print(f"  Errors:  [bold red]{len(report.errors)}[/bold red]")

    for item in [*report.pulled, *report.pushed, *report.deleted]:
        console.print(
            f"    - [{rich_escape(item.action)}] "
            f"{rich_escape(item.domain)}: {rich_escape(item.title)}",
            soft_wrap=True,
        )

    conflict_items = [
        item
        for item in report.skipped
        if "conflict" in item.reason.lower() or "invalidswap" in item.reason.lower()
    ]
    if conflict_items:
        console.print("\n[bold yellow]Conflicts:[/bold yellow]")
        for item in conflict_items:
            label = item.filepath or item.rkey or item.title
            console.print(
                f"    - [conflict] {rich_escape(label)}: {rich_escape(item.reason)}",
                soft_wrap=True,
            )

    if report.errors:
        console.print("\n[bold red]Errors:[/bold red]")
        for error in report.errors:
            console.print(f"    - {rich_escape(error)}", soft_wrap=True)

    if report.errors or has_conflicts:
        raise SystemExit(1)


@knowledge.command("push")
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Preview records that would be pushed without authenticating or writing to the PDS",
)
@click.option(
    "--yes",
    "--allow-public",
    "allow_public",
    is_flag=True,
    default=False,
    help="Confirm publishing active local knowledge entries to a public ATProto PDS",
)
@click.option(
    "--space",
    default=None,
    help="Optional ATProto Space identifier override",
)
@click.option(
    "--prune",
    "prune_remote",
    is_flag=True,
    default=False,
    help="Delete previously pushed remote records whose local markdown files were removed",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit machine-readable JSON output",
)
@click.pass_context
def knowledge_push(ctx, dry_run, allow_public, space, prune_remote, as_json):
    """Push active local knowledge entries to the configured ATProto PDS."""
    from sqlkeeper.knowledge.atproto import (
        AtprotoError,
        PublicPublishConfirmationRequired,
    )

    config: Config = ctx.obj["config"]
    backend = _build_atproto_backend(config)
    effective_allow_public = (allow_public is True) or (config.atproto.allow_public_push is True)

    try:
        report = backend.push(
            dry_run=dry_run,
            allow_public=effective_allow_public,
            prune_remote=prune_remote,
            space=space,
        )
    except PublicPublishConfirmationRequired as exc:
        console.print(f"[bold yellow]{rich_escape(str(exc))}[/bold yellow]", soft_wrap=True)
        raise SystemExit(1) from exc
    except (AtprotoError, ValueError, TypeError) as exc:
        console.print(f"[red]ATProto push failed:[/red] {rich_escape(str(exc))}", soft_wrap=True)
        raise SystemExit(1) from exc
    finally:
        backend.close()

    _render_sync_report(report, as_json=as_json)


@knowledge.command("pull")
@click.option(
    "--did",
    "dids",
    multiple=True,
    help="Specific ATProto DID(s) to pull from (enforced against allowed_dids when configured)",
)
@click.option(
    "--space",
    default=None,
    help="Optional ATProto Space identifier filter",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Preview remote records that would be cached without modifying local files",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit machine-readable JSON output",
)
@click.pass_context
def knowledge_pull(ctx, dids, space, dry_run, as_json):
    """Pull ATProto knowledge records into the offline local .sqlkeeper/ cache."""
    from sqlkeeper.knowledge.atproto import AtprotoError

    config: Config = ctx.obj["config"]
    backend = _build_atproto_backend(config)

    try:
        report = backend.pull(
            dids=list(dids) if dids else None,
            dry_run=dry_run,
            space=space,
        )
    except (AtprotoError, ValueError) as exc:
        console.print(f"[red]ATProto pull failed:[/red] {rich_escape(str(exc))}", soft_wrap=True)
        raise SystemExit(1) from exc
    finally:
        backend.close()

    _render_sync_report(report, as_json=as_json)


@knowledge.command("sync")
@click.option(
    "--did",
    "dids",
    multiple=True,
    help="Specific ATProto DID(s) to pull from (enforced against allowed_dids when configured)",
)
@click.option(
    "--space",
    default=None,
    help="Optional ATProto Space identifier override",
)
@click.option(
    "--pull-only",
    is_flag=True,
    default=False,
    help="Only pull remote records into the local offline cache",
)
@click.option(
    "--push-only",
    is_flag=True,
    default=False,
    help="Only push local active records to the configured PDS",
)
@click.option(
    "--prune",
    "prune_remote",
    is_flag=True,
    default=False,
    help="Delete previously pushed remote records whose local markdown files were removed",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Preview sync operations without modifying remote or local files",
)
@click.option(
    "--yes",
    "--allow-public",
    "allow_public",
    is_flag=True,
    default=False,
    help="Confirm publishing active local knowledge entries to a public ATProto PDS",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit machine-readable JSON output",
)
@click.pass_context
def knowledge_sync(
    ctx,
    dids,
    space,
    pull_only,
    push_only,
    prune_remote,
    dry_run,
    allow_public,
    as_json,
):
    """Synchronize local knowledge with the configured ATProto PDS (pull then push)."""
    from sqlkeeper.knowledge.atproto import (
        AtprotoError,
        PublicPublishConfirmationRequired,
    )

    if pull_only and push_only:
        raise click.UsageError("Cannot combine --pull-only and --push-only.")

    config: Config = ctx.obj["config"]
    backend = _build_atproto_backend(config)
    effective_allow_public = (allow_public is True) or (config.atproto.allow_public_push is True)

    try:
        report = backend.sync(
            dids=list(dids) if dids else None,
            dry_run=dry_run,
            allow_public=effective_allow_public,
            pull_only=pull_only,
            push_only=push_only,
            prune_remote=prune_remote,
            space=space,
        )
    except PublicPublishConfirmationRequired as exc:
        console.print(f"[bold yellow]{rich_escape(str(exc))}[/bold yellow]", soft_wrap=True)
        raise SystemExit(1) from exc
    except (AtprotoError, ValueError, TypeError) as exc:
        console.print(f"[red]ATProto sync failed:[/red] {rich_escape(str(exc))}", soft_wrap=True)
        raise SystemExit(1) from exc
    finally:
        backend.close()

    _render_sync_report(report, as_json=as_json)


@cli.command()
@click.pass_context
def serve(ctx):
    """Start the MCP server (stdio transport) using the resolved CLI configuration."""
    from sqlkeeper.mcp_server import run_server

    config: Config = ctx.obj["config"]
    run_server(config)


@cli.command()
@click.argument("question")
@click.pass_context
def discover(ctx, question):
    """Discover tables relevant to a natural language question."""
    from sqlkeeper.backends import TableInfo, create_backend
    from sqlkeeper.schema import discover_tables

    config: Config = ctx.obj["config"]
    store = create_knowledge_backend(config, create_dirs=False)
    try:
        knowledge_hits = [
            TableInfo(name=tbl)
            for entry in store.search(question)[:5]
            for tbl in entry.tables
        ]
    finally:
        store.close()

    backend = create_backend(config)
    if backend is None:
        results = knowledge_hits
    else:

        async def _run():
            async with backend:
                return await discover_tables(
                    backend, question, knowledge_results=knowledge_hits
                )

        results = asyncio.run(_run())

    if not results:
        console.print("[dim]No tables found matching your question.[/dim]")
        return

    console.print(f"\n[bold]Found {len(results)} table(s)[/bold]\n")
    table = Table(show_header=True, header_style="bold")
    table.add_column("Catalog")
    table.add_column("Schema")
    table.add_column("Name")
    table.add_column("Qualified Name")
    for result in results:
        table.add_row(result.catalog, result.schema, result.name, result.qualified_name)
    console.print(table)


@cli.command()
@click.argument("sql")
@click.option("--limit", "-l", default=None, type=int, help="Maximum rows to return")
@click.pass_context
def query(ctx, sql, limit):
    """Execute a SQL query with validation, LIMIT clamping, and knowledge guardrails."""
    from sqlkeeper.backends import BackendAuthError, BackendError, create_backend
    from sqlkeeper.executor import execute_query

    config: Config = ctx.obj["config"]
    try:
        backend = create_backend(config)
    except BackendAuthError as exc:
        console.print(f"[red]Authentication Error:[/red] {exc}")
        raise SystemExit(1) from None
    except BackendError as exc:
        console.print(f"[red]Backend Error:[/red] {exc}")
        raise SystemExit(1) from None
    if backend is None:
        console.print(
            "[red]No backend configured.[/red] Pass --dsn or configure a backend in sqlkeeper.yaml."
        )
        raise SystemExit(1)

    store = create_knowledge_backend(config, create_dirs=False)
    try:
        known_tables = store.get_known_tables()
        table_rules = store.get_table_rules()
    finally:
        store.close()

    async def _run():
        async with backend:
            return await execute_query(
                backend,
                sql,
                config,
                limit=limit,
                knowledge_tables=known_tables,
                table_rules=table_rules,
            )

    try:
        result = asyncio.run(_run())
    except BackendAuthError as exc:
        console.print(f"[red]Authentication Error:[/red] {exc}")
        raise SystemExit(1) from None
    except BackendError as exc:
        console.print(f"[red]Backend Error:[/red] {exc}")
        raise SystemExit(1) from None
    if result.error:
        console.print(f"[red]Error:[/red] {result.error}")
        if result.preflight is not None:
            if result.preflight.summary:
                console.print(f"[dim]Pre-flight estimate: {result.preflight.summary}[/dim]")
            if result.preflight.diagnostic:
                console.print(f"[dim]Pre-flight note: {result.preflight.diagnostic}[/dim]")
        for warning in result.preflight_warnings:
            console.print(f"[yellow]Pre-flight warning:[/yellow] {warning}")
        if result.validation and result.validation.errors:
            console.print(
                f"[dim]Validation errors: {'; '.join(result.validation.errors)}[/dim]"
            )
        raise SystemExit(1)

    console.print(f"\n[bold]Query executed in {result.execution_time_ms}ms[/bold]")
    if result.validation:
        console.print(
            f"[dim]Validated: {len(result.validation.tables_referenced)} table(s) referenced[/dim]"
        )
    if result.preflight is not None:
        if result.preflight.summary:
            console.print(f"[dim]Pre-flight estimate: {result.preflight.summary}[/dim]")
        if result.preflight.diagnostic:
            console.print(f"[dim]Pre-flight note: {result.preflight.diagnostic}[/dim]")
    for warning in result.preflight_warnings:
        console.print(f"[yellow]Pre-flight warning:[/yellow] {warning}")
    if result.assumptions_text:
        console.print(f"\n[dim]{result.assumptions_text}[/dim]")
    if result.redacted_columns:
        mode = config.pii.redaction
        if result.redacted_columns == ["raw_text"]:
            console.print(
                f"[yellow]PII redaction ({mode}):[/yellow] "
                "Unstructured text output suppressed to protect restricted columns."
            )
        else:
            cols_str = ", ".join(result.redacted_columns)
            console.print(
                f"[yellow]PII redaction ({mode}):[/yellow] Applied to column(s): {cols_str}"
            )

    if result.raw_text is not None and not result.columns:
        console.print(result.raw_text)
    elif result.columns:
        table = Table(show_header=True, header_style="bold")
        for col in result.columns:
            table.add_column(col)
        for row in result.rows:
            table.add_row(*[str(val) if val is not None else "NULL" for val in row])
        console.print(table)

    console.print(f"\n[bold]{result.row_count}[/bold] row(s) returned")
    if result.truncated:
        console.print(
            "[yellow]Note: Results were truncated. Use --limit to increase.[/yellow]"
        )


@cli.command()
@click.argument("topic")
@click.pass_context
def get_knowledge(ctx, topic):
    """Search the knowledge base for a topic."""
    config: Config = ctx.obj["config"]
    store = create_knowledge_backend(config, create_dirs=False)
    try:
        results = store.search(topic)
    finally:
        store.close()
    if not results:
        console.print(f"[dim]No knowledge found for topic: '{topic}'[/dim]")
        return

    console.print(
        f"\n[bold]Search results for '{topic}'[/bold] ({len(results)} found)\n"
    )
    for i, entry in enumerate(results, 1):
        console.print(f"[bold]{i}. {entry.title}[/bold]")
        console.print(
            f"   Type: {entry.entry_type} | Domain: {entry.domain} | Status: {entry.status}"
        )
        console.print(f"   [dim]{entry.filepath}[/dim]")
        if entry.body:
            preview = entry.body[:200].strip()
            if len(entry.body) > 200:
                preview += "..."
            console.print(f"   {preview}")
        console.print()


if __name__ == "__main__":
    cli()
