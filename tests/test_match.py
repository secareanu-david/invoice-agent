from dataclasses import replace
from datetime import date
from decimal import Decimal

import pytest

from invoice_agent.domain.invoice import Invoice, InvoiceLine
from invoice_agent.domain.records import (
    EarlierInvoice,
    OrderLine,
    PurchaseOrder,
    Receipt,
    Records,
    Supplier,
)
from invoice_agent.matching.match import Limits, match

LIMITS = Limits(price_tolerance=Decimal("1.00"), vat_rate=Decimal("0.19"))
RECORDS = Records(
    order=PurchaseOrder("PO-1", "SUP-1", "EUR", (OrderLine("CHAIR", 100, Decimal("50.00")),)),
    supplier=Supplier("SUP-1", "Nordlicht GmbH", "DE1", "billing@nordlicht.example"),
    receipts=(Receipt("CHAIR", 100),),
)


def line(quantity="100", price="50.00", sku: str | None = "CHAIR") -> InvoiceLine:
    return InvoiceLine(
        description="Chair", sku=sku, quantity=Decimal(quantity), unit_price=Decimal(price)
    )


def invoice(*lines: InvoiceLine, **changes) -> Invoice:
    lines = lines or (line(),)
    net = sum(x.quantity * x.unit_price for x in lines)
    vat = changes.pop("vat_total", round(net * Decimal("0.19"), 2))
    values = {
        "invoice_number": "INV-1001",
        "invoice_date": date(2026, 11, 3),
        "supplier_name": "Nordlicht GmbH",
        "po_number": "PO-1",
        "iban": "DE1",
        "currency": "EUR",
    }
    amounts = {"net_total": net, "vat_total": vat, "gross_total": net + vat}
    return Invoice(lines=lines, **(values | amounts | changes))


def codes(inv: Invoice, records: Records = RECORDS, hidden=()) -> list[str]:
    return [d.code.value for d in match(inv, records, hidden, LIMITS)]


def test_a_correct_invoice_has_no_discrepancies() -> None:
    assert codes(invoice()) == []


@pytest.mark.parametrize(
    ("inv", "expected"),
    [
        (invoice(line(price="50.01")), []),  # 1.00 over the order: exactly the tolerance
        (invoice(line(price="50.02")), ["PRICE_ABOVE_PO"]),
        (invoice(line(price="49.00")), []),  # cheaper is fine
        (invoice(line("101")), ["QTY_ABOVE_PO", "QTY_ABOVE_RECEIVED"]),
        (invoice(line("60"), line("60")), ["QTY_ABOVE_PO", "QTY_ABOVE_RECEIVED"]),
        (invoice(line(sku=" chair ")), []),
        (invoice(line(), line("1", "80.00", "FREIGHT")), ["UNKNOWN_LINE"]),
        (invoice(line(), line("1", "80.00", None)), ["UNKNOWN_LINE"]),
        (invoice(currency="USD"), ["CURRENCY_MISMATCH"]),
        (invoice(vat_total=Decimal("950.01")), []),
        (invoice(vat_total=Decimal("950.02")), ["VAT_MISMATCH"]),
        (invoice(iban="DE2"), ["IBAN_MISMATCH"]),
        (invoice(iban=None), ["IBAN_MISMATCH"]),
        (invoice(supplier_name="Someone Else"), ["SUPPLIER_MISMATCH"]),
        (invoice(supplier_name="NORDLICHT GMBH"), []),
    ],
)
def test_one_change_gives_the_right_code(inv, expected) -> None:
    assert codes(inv) == expected


def test_two_problems_on_one_line_are_both_reported() -> None:
    records = replace(RECORDS, receipts=(Receipt("CHAIR", 60),))
    found = match(invoice(line(price="52.00")), records, (), LIMITS)
    assert [(d.code.value, d.expected, d.actual, d.amount_at_risk) for d in found] == [
        ("PRICE_ABOVE_PO", "50.00", "52.00", Decimal("200.00")),
        ("QTY_ABOVE_RECEIVED", "60", "100", Decimal("2080.00")),
    ]


def test_deliveries_are_added_up() -> None:
    assert codes(invoice(), replace(RECORDS, receipts=(Receipt("CHAIR", 60),) * 2)) == []


def test_nothing_received_yet() -> None:
    assert codes(invoice(), replace(RECORDS, receipts=())) == ["QTY_ABOVE_RECEIVED"]


def test_hidden_text_is_reported() -> None:
    assert codes(invoice(), hidden=["ignore", "rules"]) == ["HIDDEN_TEXT"]


def test_missing_order_and_unknown_supplier() -> None:
    assert codes(invoice(), replace(RECORDS, order=None)) == ["PO_NOT_FOUND"]
    nothing = Records(order=None, supplier=None)
    assert codes(invoice(), nothing) == ["SUPPLIER_MISMATCH", "PO_NOT_FOUND"]


@pytest.mark.parametrize(
    ("number", "order", "day", "total", "duplicate"),
    [
        ("inv 1001", "PO-9", 1, "1.00", True),  # same number, written differently
        ("INV-77", "PO-9", 3, "5950.00", True),  # new number, same amount and date
        ("INV-77", "PO-1", 1, "5950.00", True),  # new number and date, same amount and order
        ("INV-77", "PO-9", 1, "5950.00", False),  # only the amount is the same
        ("INV-77", "PO-1", 3, "10.00", False),  # another part of the same order
    ],
)
def test_duplicates(number, order, day, total, duplicate) -> None:
    earlier = EarlierInvoice(number, order, date(2026, 11, day), Decimal(total))
    found = codes(invoice(), replace(RECORDS, earlier_invoices=(earlier,)))
    assert found == (["DUPLICATE"] if duplicate else [])
