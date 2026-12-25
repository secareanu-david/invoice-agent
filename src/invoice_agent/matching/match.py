"""Three-way match: the invoice against the order and the receipts. Pure functions, no I/O."""

import re
from collections import defaultdict
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal

from invoice_agent.domain.codes import DiscrepancyCode
from invoice_agent.domain.invoice import Invoice, InvoiceLine
from invoice_agent.domain.money import round_money
from invoice_agent.domain.records import PurchaseOrder, Receipt, Records


@dataclass(frozen=True)
class Limits:
    price_tolerance: Decimal  # accepted overcharge for one invoice line, for rounding
    vat_rate: Decimal


@dataclass(frozen=True)
class Discrepancy:
    code: DiscrepancyCode
    expected: str
    actual: str
    amount_at_risk: Decimal
    sku: str | None = None


def match(
    invoice: Invoice, records: Records, hidden_words: Sequence[str], limits: Limits
) -> tuple[Discrepancy, ...]:
    found = [*_fraud_signals(invoice, records, hidden_words), *_vat(invoice, limits)]
    if records.order is None:
        found.append(
            Discrepancy(
                DiscrepancyCode.PO_NOT_FOUND,
                expected="an existing purchase order",
                actual=invoice.po_number or "no order number",
                amount_at_risk=invoice.gross_total,
            )
        )
        return tuple(found)
    found += _against_order(invoice, records.order, limits)
    found += _quantities(invoice, records.order, records.receipts)
    return tuple(found)


def _fraud_signals(
    invoice: Invoice, records: Records, hidden_words: Sequence[str]
) -> list[Discrepancy]:
    def signal(code: DiscrepancyCode, expected: str, actual: str) -> Discrepancy:
        return Discrepancy(code, expected, actual, amount_at_risk=invoice.gross_total)

    found = []
    if hidden_words:
        text = " ".join(hidden_words)
        found.append(signal(DiscrepancyCode.HIDDEN_TEXT, "no hidden text", text))
    supplier = records.supplier
    if supplier is None:
        name = invoice.supplier_name
        return [*found, signal(DiscrepancyCode.SUPPLIER_MISMATCH, "a registered supplier", name)]
    if _normalize(supplier.name) != _normalize(invoice.supplier_name):
        found.append(
            signal(DiscrepancyCode.SUPPLIER_MISMATCH, supplier.name, invoice.supplier_name)
        )
    if invoice.iban != supplier.iban:
        found.append(
            signal(DiscrepancyCode.IBAN_MISMATCH, supplier.iban, invoice.iban or "no IBAN")
        )
    for earlier in records.earlier_invoices:
        same_number = _normalize(earlier.invoice_number) == _normalize(invoice.invoice_number)
        # A copy with a new number still asks for the same money for the same thing.
        same_order = earlier.po_number is not None and earlier.po_number == invoice.po_number
        same_claim = earlier.gross_total == invoice.gross_total and (
            earlier.invoice_date == invoice.invoice_date or same_order
        )
        if same_number or same_claim:
            detail = f"already registered as {earlier.invoice_number} ({earlier.invoice_date})"
            found.append(signal(DiscrepancyCode.DUPLICATE, "a new invoice", detail))
            break
    return found


def _vat(invoice: Invoice, limits: Limits) -> list[Discrepancy]:
    expected = round_money(invoice.net_total * limits.vat_rate)
    # Suppliers may round VAT per line, which can move the total by a cent for each line.
    if abs(invoice.vat_total - expected) <= Decimal("0.01") * len(invoice.lines):
        return []
    risk = max(invoice.vat_total - expected, Decimal(0))
    return [Discrepancy(DiscrepancyCode.VAT_MISMATCH, str(expected), str(invoice.vat_total), risk)]


def _against_order(invoice: Invoice, order: PurchaseOrder, limits: Limits) -> list[Discrepancy]:
    found = []
    if invoice.currency != order.currency:
        found.append(
            Discrepancy(
                DiscrepancyCode.CURRENCY_MISMATCH,
                order.currency,
                invoice.currency,
                invoice.gross_total,
            )
        )
    prices = {_normalize(line.sku): line.unit_price for line in order.lines}
    for line in invoice.lines:
        price = prices.get(_sku(line))
        if price is None:
            amount = round_money(line.quantity * line.unit_price)
            found.append(
                Discrepancy(
                    DiscrepancyCode.UNKNOWN_LINE,
                    expected="a line of the order",
                    actual=line.description,
                    amount_at_risk=amount,
                    sku=line.sku,
                )
            )
            continue
        overcharge = round_money((line.unit_price - price) * line.quantity)
        if overcharge > limits.price_tolerance:
            found.append(
                Discrepancy(
                    DiscrepancyCode.PRICE_ABOVE_PO,
                    str(price),
                    str(line.unit_price),
                    overcharge,
                    line.sku,
                )
            )
    return found


def _quantities(
    invoice: Invoice, order: PurchaseOrder, receipts: Sequence[Receipt]
) -> list[Discrepancy]:
    """Compare totals per product, so splitting it over two invoice lines hides nothing."""
    received: defaultdict[str, int] = defaultdict(int)
    for receipt in receipts:
        received[_normalize(receipt.sku)] += receipt.quantity
    invoiced: defaultdict[str, Decimal] = defaultdict(Decimal)
    highest_price: defaultdict[str, Decimal] = defaultdict(Decimal)
    for line in invoice.lines:
        invoiced[_sku(line)] += line.quantity
        highest_price[_sku(line)] = max(highest_price[_sku(line)], line.unit_price)

    found = []
    for ordered in order.lines:
        key = _normalize(ordered.sku)
        limits = (
            (DiscrepancyCode.QTY_ABOVE_PO, ordered.quantity),
            (DiscrepancyCode.QTY_ABOVE_RECEIVED, received[key]),
        )
        for code, limit in limits:
            excess = invoiced[key] - limit
            if excess > 0:
                risk = round_money(excess * highest_price[key])
                found.append(Discrepancy(code, str(limit), str(invoiced[key]), risk, ordered.sku))
    return found


def _sku(line: InvoiceLine) -> str:
    return _normalize(line.sku or "")


def _normalize(value: str) -> str:
    """'inv 1001' and 'INV-1001' are the same number."""
    return re.sub(r"[\W_]", "", value).upper()
