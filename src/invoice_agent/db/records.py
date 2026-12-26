"""Load the records for one invoice. Runs with the reader role, so it cannot change anything."""

import psycopg

from invoice_agent.domain.invoice import Invoice
from invoice_agent.domain.records import (
    EarlierInvoice,
    OrderLine,
    PurchaseOrder,
    Receipt,
    Records,
    Supplier,
)


async def load_records(conn: psycopg.AsyncConnection, invoice: Invoice) -> Records:
    order = await _order(conn, invoice.po_number) if invoice.po_number else None
    supplier = await _supplier(conn, order, invoice.supplier_name)
    return Records(
        order=order,
        supplier=supplier,
        receipts=await _receipts(conn, order.po_number) if order else (),
        earlier_invoices=await _earlier_invoices(conn, supplier.supplier_id) if supplier else (),
    )


async def _supplier(
    conn: psycopg.AsyncConnection, order: PurchaseOrder | None, printed_name: str
) -> Supplier | None:
    """Trust the order first. The printed name is used only when there is no order."""
    if order:
        cursor = await conn.execute(
            "SELECT supplier_id, name, iban, contact_email FROM suppliers WHERE supplier_id = %s",
            (order.supplier_id,),
        )
    else:
        cursor = await conn.execute(
            "SELECT supplier_id, name, iban, contact_email FROM suppliers"
            " WHERE lower(name) = lower(%s)",
            (printed_name,),
        )
    row = await cursor.fetchone()
    return Supplier(*row) if row else None


async def _order(conn: psycopg.AsyncConnection, po_number: str) -> PurchaseOrder | None:
    cursor = await conn.execute(
        "SELECT po_number, supplier_id, currency FROM purchase_orders"
        " WHERE upper(po_number) = upper(%s)",
        (po_number,),
    )
    row = await cursor.fetchone()
    if row is None:
        return None
    lines = await conn.execute(
        "SELECT sku, quantity, unit_price FROM po_lines WHERE po_number = %s ORDER BY sku",
        (row[0],),
    )
    order_lines = tuple(OrderLine(*line) for line in await lines.fetchall())
    return PurchaseOrder(row[0], row[1], row[2], order_lines)


async def _receipts(conn: psycopg.AsyncConnection, po_number: str) -> tuple[Receipt, ...]:
    cursor = await conn.execute(
        "SELECT sku, quantity FROM goods_receipts WHERE po_number = %s ORDER BY receipt_id",
        (po_number,),
    )
    return tuple(Receipt(*row) for row in await cursor.fetchall())


async def _earlier_invoices(
    conn: psycopg.AsyncConnection, supplier_id: str
) -> tuple[EarlierInvoice, ...]:
    cursor = await conn.execute(
        "SELECT invoice_number, po_number, invoice_date, gross_total FROM invoices"
        " WHERE supplier_id = %s ORDER BY invoice_id",
        (supplier_id,),
    )
    return tuple(EarlierInvoice(*row) for row in await cursor.fetchall())
