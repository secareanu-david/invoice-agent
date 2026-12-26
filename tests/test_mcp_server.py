"""The MCP server, called the way the agent will call it: through LangChain's adapter."""

import json
from collections.abc import AsyncIterator

import httpx2
import psycopg
import pytest
import pytest_asyncio
from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from psycopg.conninfo import make_conninfo
from psycopg_pool import AsyncConnectionPool

with pytest.warns(match="langchain.mcp"):  # the namespace is in beta and says so once
    from langchain.mcp import MCPAdapter

from invoice_agent.mcp_server import queries
from invoice_agent.mcp_server.server import build_server

pytestmark = pytest.mark.asyncio
TOKEN = "test-token-that-is-long-enough-to-pass"
INJECTION = "x'; DELETE FROM suppliers; --"


@pytest_asyncio.fixture
async def pool(seeded, owner_url, passwords) -> AsyncIterator[AsyncConnectionPool]:
    url = make_conninfo(owner_url, user="reader", password=passwords["reader"])
    async with AsyncConnectionPool(url, min_size=1, open=False, timeout=5) as opened:
        yield opened


@pytest_asyncio.fixture
async def tools(pool) -> dict[str, BaseTool]:
    adapter = MCPAdapter(build_server(pool, token=None))
    return {tool.name: tool for tool in await adapter.list_tools()}


async def call(tool: BaseTool, **args) -> ToolMessage:
    return await tool.ainvoke({"type": "tool_call", "id": "1", "name": tool.name, "args": args})


async def data(tool: BaseTool, **args) -> dict:
    """What the model reads: one text block with JSON."""
    message = await call(tool, **args)
    assert message.status == "success", message.text
    assert len(message.content) == 1
    return json.loads(message.text)


async def test_exactly_these_tools_and_all_of_them_read_only(tools) -> None:
    assert set(tools) == {
        "get_purchase_order",
        "list_receipts",
        "list_supplier_receipts",
        "get_supplier",
        "search_invoices",
    }
    for tool in tools.values():
        assert tool.metadata["mcp"]["tool"]["annotations"]["read_only_hint"] is True, tool.name
        assert tool.description, tool.name


async def test_get_purchase_order(tools) -> None:
    order = await data(tools["get_purchase_order"], po_number="po-120")
    assert order["supplier_id"] == "SUP-2"
    # A string, not 45.0: money never becomes a float on the way to the model.
    assert order["lines"] == [
        {"sku": "STOOL-03", "description": "Bar stool", "quantity": 40, "unit_price": "45.00"}
    ]


async def test_list_receipts_carries_the_ids_the_agent_must_cite(tools) -> None:
    result = await data(tools["list_receipts"], po_number="PO-117")
    assert result == {
        "receipts": [
            {
                "receipt_id": "GR-203",
                "po_number": "PO-117",
                "sku": "CHAIR-01",
                "quantity": 60,
                "received_on": "2026-10-30",
            }
        ],
        "has_more": False,
    }


async def test_supplier_receipts_finds_goods_registered_under_another_order(tools, seeded) -> None:
    owner = seeded("owner")
    owner.execute("INSERT INTO purchase_orders VALUES ('PO-118', 'SUP-2', '2026-10-15', 'EUR')")
    owner.execute("INSERT INTO po_lines VALUES ('PO-118', 'CHAIR-01', 'Chair', 40, 50)")
    owner.execute(
        "INSERT INTO goods_receipts VALUES ('GR-300', 'PO-118', 'CHAIR-01', 40, '2026-11-02')"
    )

    one_order = await data(tools["list_receipts"], po_number="PO-117")
    assert [r["receipt_id"] for r in one_order["receipts"]] == ["GR-203"]
    any_order = await data(tools["list_supplier_receipts"], supplier_id="SUP-2", sku="CHAIR-01")
    assert [r["receipt_id"] for r in any_order["receipts"]] == ["GR-300", "GR-203"]
    other = await data(tools["list_supplier_receipts"], supplier_id="SUP-1", sku="CHAIR-01")
    assert other["receipts"] == []


async def test_get_supplier(tools) -> None:
    supplier = await data(tools["get_supplier"], supplier_id="SUP-1")
    assert supplier["iban"] == "DE24999000010000012345"
    assert supplier["contact_email"] == "billing@nordlicht.example"


async def test_search_invoices_says_when_rows_were_left_out(tools, seeded) -> None:
    for day in range(1, 4):
        seeded("owner").execute(
            "INSERT INTO invoices (supplier_id, invoice_number, invoice_date, gross_total)"
            " VALUES ('SUP-1', %s, %s, 10)",
            (f"T-{day}", f"2026-12-0{day}"),
        )
    result = await data(tools["search_invoices"], supplier_id="SUP-1", limit=2)
    assert [i["invoice_number"] for i in result["invoices"]] == ["T-3", "T-2"]
    assert result["has_more"] is True


async def test_nothing_found_is_different_from_an_unknown_id(tools, seeded) -> None:
    owner = seeded("owner")
    owner.execute("INSERT INTO purchase_orders VALUES ('PO-119', 'SUP-2', '2026-10-15', 'EUR')")
    empty = await data(tools["list_receipts"], po_number="PO-119")
    assert empty == {"receipts": [], "has_more": False}

    for name, args in {
        "get_purchase_order": {"po_number": "PO-999"},
        "list_receipts": {"po_number": "PO-999"},
        "get_supplier": {"supplier_id": "SUP-99"},
        "list_supplier_receipts": {"supplier_id": "SUP-99", "sku": "CHAIR-01"},
        "search_invoices": {"supplier_id": "SUP-99"},
    }.items():
        message = await call(tools[name], **args)
        assert message.status == "error", name
        assert "not found" in message.text, name


@pytest.mark.parametrize(
    ("name", "args"),
    [
        ("get_purchase_order", {"po_number": INJECTION}),
        ("list_supplier_receipts", {"supplier_id": "SUP-1", "sku": "%"}),
        ("get_supplier", {}),
        ("search_invoices", {"supplier_id": "SUP-1", "limit": 21}),
        ("search_invoices", {"supplier_id": "SUP-1", "limit": 0}),
    ],
)
async def test_invalid_arguments_are_refused(tools, name: str, args: dict) -> None:
    assert (await call(tools[name], **args)).status == "error"


async def test_injection_is_only_text_even_without_the_pattern(pool, seeded) -> None:
    async with pool.connection() as conn:
        assert await queries.find_order(conn, INJECTION) is None
        assert await queries.find_supplier(conn, INJECTION) is None
        assert (await queries.supplier_receipts(conn, "SUP-1", INJECTION)).receipts == []
    assert seeded("owner").execute("SELECT count(*) FROM suppliers").fetchone() == (3,)


async def test_a_crash_does_not_leak_details(tools, seeded) -> None:
    seeded("owner").execute("ALTER TABLE suppliers RENAME TO moved")
    message = await call(tools["get_supplier"], supplier_id="SUP-1")
    assert message.status == "error"
    assert message.text == "Error executing tool get_supplier"


async def test_the_server_cannot_write(pool) -> None:
    async with pool.connection() as conn:
        with pytest.raises(psycopg.errors.InsufficientPrivilege):
            await conn.execute("UPDATE suppliers SET iban = 'X'")


@pytest.mark.parametrize(
    ("headers", "status"),
    [
        ({}, 401),
        ({"Authorization": "Bearer wrong"}, 401),
        ({"Authorization": "Bearer gre\u0219it".encode()}, 401),
        ({"Authorization": f"Bearer {TOKEN}"}, 200),
        ({"Authorization": f"Bearer {TOKEN}", "Host": "evil.example"}, 421),
    ],
    ids=["no token", "wrong token", "not ASCII", "right token", "foreign host"],
)
async def test_http_needs_the_token(pool, headers: dict, status: int) -> None:
    app = build_server(pool, token=TOKEN).streamable_http_app(
        json_response=True, stateless_http=True
    )
    async with (
        app.router.lifespan_context(app),
        httpx2.AsyncClient(
            transport=httpx2.ASGITransport(app=app), base_url="http://127.0.0.1:9000"
        ) as client,
    ):
        response = await client.post(
            "/mcp",
            json={"jsonrpc": "2.0", "id": 1, "method": "tools/list"},
            headers={"Accept": "application/json, text/event-stream"} | headers,
        )
    assert response.status_code == status
    assert ("list_receipts" in response.text) == (status == 200)
