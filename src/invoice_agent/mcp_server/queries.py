"""The only SQL the agent can reach. Every value is a parameter, never part of the SQL text.

Unlike `db/records.py`, these results carry record IDs: the agent must cite them as evidence.
"""

from datetime import date
from decimal import Decimal

import psycopg
from psycopg.rows import class_row
from pydantic import BaseModel

MAX_ROWS = 20


class OrderLine(BaseModel):
    sku: str
    description: str
    quantity: int
    unit_price: Decimal


class PurchaseOrder(BaseModel):
    po_number: str
    supplier_id: str
    order_date: date
    currency: str
    lines: list[OrderLine]


class Receipt(BaseModel):
    receipt_id: str
    po_number: str
    sku: str
    quantity: int
    received_on: date


class Supplier(BaseModel):
    supplier_id: str
    name: str
    iban: str
    contact_email: str


class RegisteredInvoice(BaseModel):
    invoice_number: str
    po_number: str | None
    invoice_date: date
    gross_total: Decimal


# Lists are wrapped in an object: MCP sends an empty list as an empty message, and the model
# cannot tell that from a failure. `has_more` says that rows were left out.
class Receipts(BaseModel):
    receipts: list[Receipt]
    has_more: bool


class RegisteredInvoices(BaseModel):
    invoices: list[RegisteredInvoice]
    has_more: bool


async def find_order(conn: psycopg.AsyncConnection, po_number: str) -> PurchaseOrder | None:
    cursor = await conn.execute(
        "SELECT po_number, supplier_id, order_date, currency FROM purchase_orders"
        " WHERE upper(po_number) = upper(%s)",
        (po_number,),
    )
    row = await cursor.fetchone()
    if row is None:
        return None
    async with conn.cursor(row_factory=class_row(OrderLine)) as lines:
        await lines.execute(
            "SELECT sku, description, quantity, unit_price FROM po_lines"
            " WHERE po_number = %s ORDER BY sku",
            (row[0],),
        )
        return PurchaseOrder(
            po_number=row[0],
            supplier_id=row[1],
            order_date=row[2],
            currency=row[3],
            lines=await lines.fetchall(),
        )


async def find_supplier(conn: psycopg.AsyncConnection, supplier_id: str) -> Supplier | None:
    async with conn.cursor(row_factory=class_row(Supplier)) as cursor:
        await cursor.execute(
            "SELECT supplier_id, name, iban, contact_email FROM suppliers"
            " WHERE supplier_id = upper(%s)",
            (supplier_id,),
        )
        return await cursor.fetchone()


async def order_receipts(conn: psycopg.AsyncConnection, po_number: str) -> Receipts:
    async with conn.cursor(row_factory=class_row(Receipt)) as cursor:
        await cursor.execute(
            "SELECT receipt_id, po_number, sku, quantity, received_on FROM goods_receipts"
            " WHERE upper(po_number) = upper(%s)"
            " ORDER BY received_on DESC, receipt_id LIMIT %s",
            (po_number, MAX_ROWS + 1),
        )
        rows = await cursor.fetchall()
    return Receipts(receipts=rows[:MAX_ROWS], has_more=len(rows) > MAX_ROWS)


async def supplier_receipts(conn: psycopg.AsyncConnection, supplier_id: str, sku: str) -> Receipts:
    async with conn.cursor(row_factory=class_row(Receipt)) as cursor:
        await cursor.execute(
            "SELECT r.receipt_id, r.po_number, r.sku, r.quantity, r.received_on"
            " FROM goods_receipts r JOIN purchase_orders o USING (po_number)"
            " WHERE o.supplier_id = upper(%s) AND upper(r.sku) = upper(%s)"
            " ORDER BY r.received_on DESC, r.receipt_id LIMIT %s",
            (supplier_id, sku, MAX_ROWS + 1),
        )
        rows = await cursor.fetchall()
    return Receipts(receipts=rows[:MAX_ROWS], has_more=len(rows) > MAX_ROWS)


async def supplier_invoices(
    conn: psycopg.AsyncConnection, supplier_id: str, limit: int
) -> RegisteredInvoices:
    async with conn.cursor(row_factory=class_row(RegisteredInvoice)) as cursor:
        await cursor.execute(
            "SELECT invoice_number, po_number, invoice_date, gross_total FROM invoices"
            " WHERE supplier_id = upper(%s)"
            " ORDER BY invoice_date DESC, invoice_id DESC LIMIT %s",
            (supplier_id, limit + 1),
        )
        rows = await cursor.fetchall()
    return RegisteredInvoices(invoices=rows[:limit], has_more=len(rows) > limit)
