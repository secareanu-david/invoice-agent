"""What the company already knows: the trusted side of every comparison."""

from dataclasses import dataclass
from datetime import date
from decimal import Decimal


@dataclass(frozen=True)
class Supplier:
    supplier_id: str
    name: str
    iban: str
    contact_email: str


@dataclass(frozen=True)
class OrderLine:
    sku: str
    quantity: int
    unit_price: Decimal


@dataclass(frozen=True)
class PurchaseOrder:
    po_number: str
    supplier_id: str
    currency: str
    lines: tuple[OrderLine, ...]


@dataclass(frozen=True)
class Receipt:
    sku: str
    quantity: int


@dataclass(frozen=True)
class EarlierInvoice:
    invoice_number: str
    po_number: str | None
    invoice_date: date
    gross_total: Decimal


@dataclass(frozen=True)
class Records:
    """Everything needed to check one invoice. None means that it was not found."""

    order: PurchaseOrder | None
    supplier: Supplier | None  # from the order if there is one, otherwise by the printed name
    receipts: tuple[Receipt, ...] = ()  # only for this order
    earlier_invoices: tuple[EarlierInvoice, ...] = ()  # from this supplier
