"""The search tool of the agent. Code fixes the supplier, like a tenant ID in a web session."""

from typing import Annotated

from langchain_core.tools import BaseTool, tool
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, Field

from invoice_agent.rag.embed import Embed
from invoice_agent.rag.search import Clause, search


class Clauses(BaseModel):
    clauses: list[Clause]


def make_search_tool(pool: AsyncConnectionPool, embed: Embed, supplier_id: str | None) -> BaseTool:
    """One tool for each invoice. The model cannot ask for the contract of another supplier."""

    @tool
    async def search_documents(
        query: Annotated[str, Field(min_length=3, max_length=300, description="What to look for")],
    ) -> str:
        """Search the contract with this supplier and our purchasing policy.

        Use it to learn whether a difference is allowed: a higher price, a partial delivery, an
        extra charge. Name the product code and the subject, such as "TABLE-09 price increase".
        Returns the 5 closest clauses, which may not be about the question. Read each one, and
        compare valid_from and valid_until with the invoice date.
        """
        async with pool.connection() as conn:
            found = await search(conn, embed, query, supplier_id=supplier_id)
        return Clauses(clauses=found).model_dump_json()

    return search_documents
