"""CLI interface for query-agent."""

from __future__ import annotations

import getpass

import click
from rich.console import Console
from rich.table import Table

from query_agent.config import load_config
from query_agent.knowledge.store import KnowledgeStore

console = Console()


@click.group()
@click.option("--config", "config_path", default=None, help="Path to query_agent.yaml")
@click.option(
    "--prompt-password",
    is_flag=True,
    default=False,
    help=(
        "Prompt for TRINO_PASSWORD securely (no echo). "
        "Use with TRINO_USERNAME set to enable username/password auth without writing credentials to disk."
    ),
)
@click.pass_context
def cli(ctx, config_path, prompt_password):
    """Query Agent — MCP server for conversational warehouse querying."""
    ctx.ensure_object(dict)
    config = load_config(config_path)
    if prompt_password:
        if not config.trino_username:
            raise click.UsageError(
                "--prompt-password requires TRINO_USERNAME to be set "
                "(e.g. you@example.com)"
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
@click.argument("table_name")
@click.pass_context
def schema(ctx, table_name):
    """Get the full schema for a table."""
    from query_agent.connection import get_trino_connection
    from query_agent.schema import get_schema

    config = ctx.obj["config"]
    conn = get_trino_connection(config)
    result = get_schema(conn, table_name, config.catalog)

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
    """Manage the knowledge base."""


@knowledge.command("list")
@click.option("--staged", is_flag=True, help="Show only staged entries")
@click.pass_context
def knowledge_list(ctx, staged):
    """List knowledge entries."""
    config = ctx.obj["config"]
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
    config = ctx.obj["config"]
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
    except FileNotFoundError as e:
        console.print(f"[red]{e}[/red]")
        raise SystemExit(1)


@knowledge.command("reject")
@click.argument("file")
@click.pass_context
def knowledge_reject(ctx, file):
    """Reject a staged knowledge entry."""
    config = ctx.obj["config"]
    store = KnowledgeStore(config.knowledge_dir)
    store.reject(file)
    console.print("[yellow]Rejected and removed.[/yellow]")


@knowledge.command("validate")
@click.option("--domain", default=None, help="Validate specific domain only")
@click.pass_context
def knowledge_validate(ctx, domain):
    """Validate knowledge against live INFORMATION_SCHEMA."""
    from query_agent.connection import get_trino_connection
    from query_agent.knowledge.validator import validate_all, write_report

    config = ctx.obj["config"]
    conn = get_trino_connection(config)
    store = KnowledgeStore(config.knowledge_dir)

    report = validate_all(store, conn, config.catalog, domain)
    report_path = write_report(report, config.knowledge_dir)

    console.print("\n[bold]Validation Results[/bold]")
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


@knowledge.command("seed")
@click.pass_context
def knowledge_seed(ctx):
    """Bootstrap knowledge from schema/ and sqlmesh/models/."""
    from query_agent.knowledge.seeder import seed_from_schema, seed_from_sqlmesh

    config = ctx.obj["config"]
    repo_root = config.repo_root

    console.print("[bold]Seeding knowledge base...[/bold]\n")

    schema_dir = f"{repo_root}/schema"
    models_dir = f"{repo_root}/sqlmesh/models"

    domains = seed_from_schema(schema_dir, config.knowledge_dir)
    console.print(f"  Schema: [green]{domains} domains[/green] seeded")

    models = seed_from_sqlmesh(models_dir, config.knowledge_dir)
    console.print(f"  SQLMesh: [green]{models} models[/green] processed")

    console.print(f"\nKnowledge base: {config.knowledge_dir}")


@cli.command()
def serve():
    """Start the MCP server (stdio transport)."""
    from query_agent.mcp_server import run_server

    run_server()


@cli.command()
@click.argument("question")
@click.pass_context
def discover(ctx, question):
    """Discover tables relevant to a natural language question."""
    from query_agent.connection import get_trino_connection
    from query_agent.schema import discover_tables

    config = ctx.obj["config"]
    conn = get_trino_connection(config)

    results = discover_tables(conn, question, config.catalog)

    if not results:
        console.print("[dim]No tables found matching your question.[/dim]")
        return

    console.print(f"\n[bold]Found {len(results)} table(s)[/bold]\n")
    table = Table(show_header=True, header_style="bold")
    table.add_column("Catalog")
    table.add_column("Schema")
    table.add_column("Name")
    table.add_column("Full Name")

    for result in results:
        table.add_row(result.catalog, result.schema, result.name, result.full_name)

    console.print(table)


@cli.command()
@click.argument("sql")
@click.option("--limit", "-l", default=None, type=int, help="Maximum rows to return")
@click.pass_context
def query(ctx, sql, limit):
    """Execute a SQL query with validation and automatic LIMIT enforcement."""
    from query_agent.connection import get_trino_connection
    from query_agent.executor import execute_query

    config = ctx.obj["config"]
    conn = get_trino_connection(config)

    result = execute_query(conn, sql, config, limit=limit)

    if result.error:
        console.print(f"[red]Error:[/red] {result.error}")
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
    if result.assumptions_text:
        console.print(f"\n[dim]{result.assumptions_text}[/dim]")

    if result.columns:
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
    config = ctx.obj["config"]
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
