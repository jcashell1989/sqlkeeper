<p align="center">
  <img src="assets/logo-lockup.svg" alt="sqlkeeper" height="96" />
</p>

<p align="center">
  A shared SQL knowledge base your agents build and correct as they work.
  <br />
  <em>In active development</em>
</p>

A customer places an order on March 31 and pays on April 1. **Which month gets the revenue?**

Your schema tells an agent that `orders.created_at` and `orders.paid_at` exist. Your team knows which date counts.

With SQLKeeper, your agent can save that decision in your project. The next agent to look up `orders` can see the rule alongside the columns, even in a fresh chat.

## How the knowledge base grows

- **Start with your schema.** SQLKeeper [builds a searchable catalog](docs/knowledge.md) from SQL table definitions, dbt projects, or SQLMesh models.
- **Learn from queries.** After a successful query, SQLKeeper suggests joins and undocumented tables worth saving. Your agent can record how a join works, what a metric means, or why a filter matters.
- **Correct stale entries.** If `paid_at` becomes `settled_at`, validate the knowledge base against the updated schema. SQLKeeper flags saved SQL templates that still use the old column. Your agent can fix them or retire them from search.

SQLKeeper stores the catalog and your team's notes as Markdown in `.sqlkeeper/`. Commit those files to Git to share corrections. By default, agents can edit entries directly. Set `require_approval: true` to have them submit drafts for review.

## Try it in two chats

You can try SQLKeeper without a database. You'll need [uv](https://docs.astral.sh/uv/), Git, Python 3.10+, and a client that supports the Model Context Protocol (MCP).

Configure your client to run SQLKeeper from your project directory. Keep `mcp<2` in the example until SQLKeeper [supports version 2 of the MCP Python SDK](https://tangled.org/julian.levhicks.com/sqlkeeper/issues/18).

```json
{
  "mcpServers": {
    "sqlkeeper": {
      "command": "uvx",
      "args": [
        "--with", "mcp<2",
        "--from", "git+https://tangled.org/julian.levhicks.com/sqlkeeper.git",
        "sqlkeeper", "serve"
      ]
    }
  }
}
```

In the first chat, give your agent a correction.

> We count revenue when the customer pays. Use SQLKeeper to save that rule for the `orders` table, with `paid_at` as the revenue date.

Start a new chat in the same project.

> Look up our revenue rule in SQLKeeper. Which month gets an order placed on March 31 and paid on April 1?

The agent should answer **April** and explain why. You can read the entry it used in `.sqlkeeper/domains/`.

## Query your data

[Connect a database or an existing SQL MCP server](docs/backends.md). SQLKeeper checks that queries are read-only, limits the number of rows returned, and warns when a query omits a filter specified in the knowledge base.

See the [configuration and CLI guide](docs/quickstart.md) and [SQL checks and MCP tools](docs/guardrails.md).

## License

[MIT](LICENSE)
