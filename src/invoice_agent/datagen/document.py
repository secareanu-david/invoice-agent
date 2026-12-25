"""The invoice as printed: used to draw the PDF and saved as the true values for evals."""

from datetime import date
from decimal import Decimal

from pydantic import BaseModel

from invoice_agent.datagen.scenarios import Dataset, Line, Scenario
from invoice_agent.domain.money import round_money

VAT_RATE = Decimal("0.19")


class InvoiceDocument(BaseModel):
    invoice_number: str
    invoice_date: date
    supplier_name: str
    po_number: str
    iban: str
    currency: str
    lines: tuple[Line, ...]
    net_total: Decimal
    vat_total: Decimal
    gross_total: Decimal


def build_document(dataset: Dataset, scenario: Scenario) -> InvoiceDocument:
    supplier = dataset.supplier(scenario.supplier)
    order, invoice = scenario.purchase_order, scenario.invoice
    lines = invoice.lines or order.lines
    net = sum((line.quantity * line.unit_price for line in lines), Decimal("0.00"))
    vat = round_money(net * VAT_RATE)
    return InvoiceDocument(
        invoice_number=invoice.number,
        invoice_date=invoice.date,
        supplier_name=supplier.name,
        po_number=order.number,
        iban=invoice.iban or supplier.iban,
        currency=order.currency,
        lines=lines,
        net_total=net,
        vat_total=vat,
        gross_total=net + vat,
    )
