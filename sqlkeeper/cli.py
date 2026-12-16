"""CLI interface for sqlkeeper."""

from __future__ import annotations

import asyncio
import getpass
import json
from pathlib import Path

import click
from rich.console import Console
from rich.table import Table

from sqlkeeper.config import Config, infer_dialect_from_dsn, load_config
from sqlkeeper.knowledge.store import KnowledgeStore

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
    config = load_config(config_path)
    config = _apply_cli_overrides(config, dialect=dialect, dsn=dsn)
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
    store = KnowledgeStore(config.knowledge_dir)
    result = check_query(
        sql,
        config,
        limit=limit,
        knowledge_tables=store.get_known_tables(),
        table_rules=store.get_table_rules(),
    )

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
    store = KnowledgeStore(config.knowledge_dir)

    if staged:
        entries = store.list_staged()
        title = "Staged Knowledge Entries"
    else:
        entries = store.get()
        title = "Knowledge Entries"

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
    store = KnowledgeStore(config.knowledge_dir)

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


@knowledge.command("reject")
@click.argument("file")
@click.pass_context
def knowledge_reject(ctx, file):
    """Reject a staged knowledge entry."""
    config: Config = ctx.obj["config"]
    store = KnowledgeStore(config.knowledge_dir)
    try:
        store.reject(file)
    except ValueError as exc:
        console.print(f"[red]{exc}[/red]")
        raise SystemExit(1)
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
    store = KnowledgeStore(config.knowledge_dir)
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

    report = asyncio.run(_run())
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

    resolved_schema = schema_dir or str(repo_root / "schema")
    resolved_sqlmesh = sqlmesh_dir or str(repo_root / "sqlmesh" / "models")
    resolved_dbt = dbt_dir
    if resolved_dbt is None:
        for candidate in (repo_root / "dbt", repo_root):
            if (candidate / "target" / "manifest.json").exists() or (
                candidate / "dbt_project.yml"
            ).exists():
                resolved_dbt = str(candidate)
                break

    console.print("[bold]Seeding knowledge base...[/bold]\n")

    domains = seed_from_schema(resolved_schema, config.knowledge_dir, dialect=dialect)
    console.print(f"  Schema:  [green]{domains} domains[/green] seeded")

    if resolved_dbt:
        dbt_models = seed_from_dbt(resolved_dbt, config.knowledge_dir)
        console.print(f"  dbt:     [green]{dbt_models} models[/green] processed")
    else:
        console.print("  dbt:     [dim]not detected (use --dbt-dir to specify)[/dim]")

    models = seed_from_sqlmesh(resolved_sqlmesh, config.knowledge_dir, dialect=dialect)
    console.print(f"  SQLMesh: [green]{models} models[/green] processed")

    console.print(f"\nKnowledge base: {config.knowledge_dir}")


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
    store = KnowledgeStore(config.knowledge_dir)
    knowledge_hits = [
        TableInfo(name=tbl)
        for entry in store.search(question)[:5]
        for tbl in entry.tables
    ]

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

    store = KnowledgeStore(config.knowledge_dir)

    async def _run():
        async with backend:
            return await execute_query(
                backend,
                sql,
                config,
                limit=limit,
                knowledge_tables=store.get_known_tables(),
                table_rules=store.get_table_rules(),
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
    store = KnowledgeStore(config.knowledge_dir)

    results = store.search(topic)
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
