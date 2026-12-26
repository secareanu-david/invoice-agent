"""Give the agent its real tools: the MCP server and the contract search of this supplier."""

from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager

import httpx2
from fastmcp import Client
from langchain_core._api import suppress_langchain_beta_warning
from mcp import MCPError
from psycopg_pool import AsyncConnectionPool

from invoice_agent.agent.investigator import Investigate, Investigation, investigate
from invoice_agent.config import Settings
from invoice_agent.domain.invoice import Invoice
from invoice_agent.domain.records import Records
from invoice_agent.llm import chat_model
from invoice_agent.matching.match import Discrepancy
from invoice_agent.rag.embed import load_embedder
from invoice_agent.rag.tool import make_search_tool

with suppress_langchain_beta_warning():  # it would be printed by every command
    from langchain.mcp import MCPAdapter


class ToolsUnavailable(Exception):
    """The MCP server did not answer. This says nothing about the invoice."""


@asynccontextmanager
async def open_investigator(settings: Settings) -> AsyncIterator[Investigate]:
    async with AsyncConnectionPool(
        settings.reader_url, min_size=1, max_size=4, timeout=5, open=False
    ) as pool:
        embed = load_embedder(settings.embed_model, settings.embed_cache)
        model = chat_model("agent", check_model=False)
        url = f"http://127.0.0.1:{settings.mcp_port}/mcp"
        client = Client(url, auth=settings.mcp_token.get_secret_value(), timeout=30)

        async def run(
            invoice: Invoice, records: Records, discrepancies: Sequence[Discrepancy]
        ) -> Investigation:
            try:
                tools = await MCPAdapter(client).list_tools()
            except (MCPError, RuntimeError, httpx2.HTTPError) as error:
                raise ToolsUnavailable(
                    f"the MCP server at {url} did not answer; "
                    "start it with: invoice-agent serve-mcp"
                ) from error
            supplier_id = records.supplier.supplier_id if records.supplier else None
            tools.append(make_search_tool(pool, embed, supplier_id))
            return await investigate(
                invoice, records, discrepancies, model=model, tools=tools, pool=pool
            )

        yield run
