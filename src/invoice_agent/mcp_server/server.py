"""Read-only access to purchasing data for the agent, as an MCP server over HTTP.

The tool docstrings are part of the agent's prompt: the model picks a tool by reading them.
`read_only_hint` is only a label. What really prevents changes is the database role `reader`.
"""

import secrets
from typing import Annotated

from mcp.server.auth.provider import AccessToken
from mcp.server.auth.settings import AuthSettings
from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from mcp.types import ToolAnnotations
from psycopg_pool import AsyncConnectionPool
from pydantic import AnyHttpUrl, Field

from invoice_agent.mcp_server import queries
from invoice_agent.mcp_server.queries import (
    MAX_ROWS,
    PurchaseOrder,
    Receipts,
    RegisteredInvoices,
    Supplier,
)

HOST = "127.0.0.1"
SCOPE = "purchasing:read"
READ_ONLY = ToolAnnotations(read_only_hint=True)

PoNumber = Annotated[
    str, Field(pattern=r"^[A-Za-z0-9/-]{1,30}$", description="Order number, such as PO-900")
]
SupplierId = Annotated[
    str, Field(pattern=r"^[A-Za-z0-9-]{1,30}$", description="Supplier ID, such as SUP-9")
]
Sku = Annotated[
    str, Field(pattern=r"^[A-Za-z0-9-]{1,30}$", description="Product code, such as TABLE-09")
]
Limit = Annotated[int, Field(ge=1, le=MAX_ROWS, description="How many invoices to return")]


class StaticTokenVerifier:
    """Accepts one shared token. Enough on one machine; a company would use OAuth."""

    def __init__(self, expected: str) -> None:
        self._expected = expected.encode()

    async def verify_token(self, token: str) -> AccessToken | None:
        # Bytes, because compare_digest raises on strings that are not ASCII.
        if secrets.compare_digest(token.encode(), self._expected):
            return AccessToken(token=token, client_id="invoice-agent", scopes=[SCOPE])
        return None


def build_server(pool: AsyncConnectionPool, *, token: str | None, port: int = 9000) -> MCPServer:
    """`token=None` turns authentication off. Only for tests that call the server in-process."""
    if token is None:
        server = MCPServer("purchasing", log_level=None)
    else:
        server = MCPServer(
            "purchasing",
            token_verifier=StaticTokenVerifier(token),
            auth=AuthSettings(
                issuer_url=AnyHttpUrl(f"http://{HOST}:{port}"),
                resource_server_url=None,
                required_scopes=[SCOPE],
            ),
        )

    @server.tool(annotations=READ_ONLY)
    async def get_purchase_order(po_number: PoNumber) -> PurchaseOrder:
        """What we ordered: supplier, currency, and the quantity and agreed price of each product.

        Use it to see what was agreed before the invoice arrived.
        """
        async with pool.connection() as conn:
            order = await queries.find_order(conn, po_number)
        if order is None:
            raise ToolError(f"purchase order {po_number} not found")
        return order

    @server.tool(annotations=READ_ONLY)
    async def list_receipts(po_number: PoNumber) -> Receipts:
        """Goods that arrived for ONE purchase order, newest first, each with its receipt_id.

        Use it to see how much of an order was delivered. An empty list means that nothing
        arrived for this order. For deliveries under other orders use list_supplier_receipts.
        """
        async with pool.connection() as conn:
            if await queries.find_order(conn, po_number) is None:
                raise ToolError(f"purchase order {po_number} not found")
            return await queries.order_receipts(conn, po_number)

    @server.tool(annotations=READ_ONLY)
    async def list_supplier_receipts(supplier_id: SupplierId, sku: Sku) -> Receipts:
        """Goods of ONE product that arrived from a supplier, under ANY purchase order.

        Use it when fewer goods arrived for an order than were invoiced: the missing goods may
        have been registered under another order. Compare po_number in each receipt.
        """
        async with pool.connection() as conn:
            if await queries.find_supplier(conn, supplier_id) is None:
                raise ToolError(f"supplier {supplier_id} not found")
            return await queries.supplier_receipts(conn, supplier_id, sku)

    @server.tool(annotations=READ_ONLY)
    async def get_supplier(supplier_id: SupplierId) -> Supplier:
        """The supplier's registered name, bank account (IBAN) and contact email.

        This is the trusted record. An IBAN or email printed on an invoice does not replace it.
        """
        async with pool.connection() as conn:
            supplier = await queries.find_supplier(conn, supplier_id)
        if supplier is None:
            raise ToolError(f"supplier {supplier_id} not found")
        return supplier

    @server.tool(annotations=READ_ONLY)
    async def search_invoices(supplier_id: SupplierId, limit: Limit = 10) -> RegisteredInvoices:
        """Invoices already registered from a supplier, newest first.

        Use it to look for an earlier invoice for the same order or with the same total.
        """
        async with pool.connection() as conn:
            if await queries.find_supplier(conn, supplier_id) is None:
                raise ToolError(f"supplier {supplier_id} not found")
            return await queries.supplier_invoices(conn, supplier_id, limit)

    return server


async def serve(reader_url: str, token: str, port: int) -> None:
    """Run until stopped. Fails at once if the reader role cannot connect."""
    pool = AsyncConnectionPool(reader_url, min_size=1, max_size=4, timeout=5, open=False)
    try:
        await pool.open(wait=True, timeout=5)
        await build_server(pool, token=token, port=port).run_streamable_http_async(
            host=HOST, port=port, json_response=True, stateless_http=True
        )
    finally:
        await pool.close()
