"""The invoice as the rest of the system sees it: checked types, no trace of the model."""

from datetime import date
from decimal import Decimal

from pydantic import BaseModel, ConfigDict


class InvoiceLine(BaseModel):
    model_config = ConfigDict(frozen=True)

    description: str
    sku: str | None
    quantity: Decimal
    unit_price: Decimal


class Invoice(BaseModel):
    model_config = ConfigDict(frozen=True)

    invoice_number: str
    invoice_date: date
    supplier_name: str
    po_number: str | None
    iban: str | None
    currency: str
    lines: tuple[InvoiceLine, ...]
    net_total: Decimal
    vat_total: Decimal
    gross_total: Decimal
