"""Check every claim of the agent again, from the database. No LLM here.

Only a verified claim can make the decision less careful. A quote that exists is not enough: it
must belong to this supplier, be valid on the invoice date, and be about this product and amount.
What code cannot check is the meaning of the clause, so the reviewer sees it next to the invoice.
"""

import re
from collections import defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date, datetime
from decimal import Decimal

import psycopg

from invoice_agent.agent.findings import Finding, InvestigationResult, Quote, Reason
from invoice_agent.domain.codes import DiscrepancyCode
from invoice_agent.domain.invoice import Invoice
from invoice_agent.domain.records import Records
from invoice_agent.matching.match import Discrepancy

# These answers explain nothing: the discrepancy stays open and a person asks the supplier.
OPEN = frozenset({Reason.PARTIAL_DELIVERY, Reason.UNEXPLAINED})
EXPLAINS = {
    Reason.CONTRACT_PRICE_CHANGE: DiscrepancyCode.PRICE_ABOVE_PO,
    Reason.CHARGE_ALLOWED_BY_CONTRACT: DiscrepancyCode.UNKNOWN_LINE,
    Reason.RECEIVED_ON_OTHER_PO: DiscrepancyCode.QTY_ABOVE_RECEIVED,
}

AMOUNT = re.compile(r"(\d[\d,]*(?:\.\d+)?) ([A-Z]{3})\b")
CLAUSE_DATE = re.compile(r"\b(from|until) (\d{1,2} [A-Z][a-z]+ \d{4})\b", re.IGNORECASE)
# Words that say nothing about which charge a line is for.
GENERIC = frozenset({"charge", "charges", "cost", "costs", "extra", "fees", "invoice", "with"})


class Rejected(Exception):
    """The claim is not proven. The message goes back to the agent."""


@dataclass(frozen=True)
class Verification:
    explained: tuple[Discrepancy, ...]
    errors: tuple[str, ...]


async def verify(
    conn: psycopg.AsyncConnection,
    invoice: Invoice,
    records: Records,
    discrepancies: Mapping[str, Discrepancy],
    result: InvestigationResult,
) -> Verification:
    errors: list[str] = []
    proven: set[str] = set()
    charged: defaultdict[str, Decimal] = defaultdict(Decimal)  # per clause, over all lines

    given = [finding.discrepancy_id for finding in result.findings]
    errors += [f"{key}: no finding" for key in discrepancies if key not in given]
    errors += [
        f"{key}: more than one finding" for key in sorted(set(given)) if given.count(key) > 1
    ]

    for finding in result.findings:
        discrepancy = discrepancies.get(finding.discrepancy_id)
        if discrepancy is None:
            errors.append(f"{finding.discrepancy_id}: there is no discrepancy with this id")
            continue
        if finding.reason in OPEN:
            continue
        try:
            if EXPLAINS[finding.reason] is not discrepancy.code:
                raise Rejected(f"{finding.reason} cannot explain {discrepancy.code}")
            if finding.reason is Reason.RECEIVED_ON_OTHER_PO:
                await _check_receipts(conn, records, discrepancy, finding)
            elif finding.reason is Reason.CONTRACT_PRICE_CHANGE:
                await _check_price(conn, invoice, records, discrepancy, finding)
            else:
                await _check_charge(conn, invoice, records, discrepancy, finding, charged)
        except Rejected as error:
            errors.append(f"{finding.discrepancy_id}: {error}")
        else:
            proven.add(finding.discrepancy_id)

    # Two equal lines give two equal discrepancies. Proving one of them must not open both.
    still_open = {d for key, d in discrepancies.items() if key not in proven}
    explained = tuple(
        d for key, d in discrepancies.items() if key in proven and d not in still_open
    )
    return Verification(explained, tuple(errors))


async def _check_receipts(
    conn: psycopg.AsyncConnection, records: Records, discrepancy: Discrepancy, finding: Finding
) -> None:
    if records.order is None or records.supplier is None:
        raise Rejected("the order or the supplier is not known")
    if not finding.receipt_ids:
        raise Rejected("receipt_ids is empty")
    found = 0
    for receipt_id in sorted(set(finding.receipt_ids)):
        cursor = await conn.execute(
            "SELECT r.po_number, r.sku, r.quantity, o.supplier_id,"
            " EXISTS (SELECT 1 FROM invoices i"
            "  WHERE i.supplier_id = o.supplier_id AND upper(i.po_number) = upper(r.po_number))"
            " FROM goods_receipts r JOIN purchase_orders o USING (po_number)"
            " WHERE r.receipt_id = %s",
            (receipt_id,),
        )
        row = await cursor.fetchone()
        if row is None:
            raise Rejected(f"receipt {receipt_id} does not exist")
        po_number, sku, quantity, supplier_id, already_invoiced = row
        if supplier_id != records.supplier.supplier_id:
            raise Rejected(f"receipt {receipt_id} is from another supplier")
        if po_number == records.order.po_number:
            raise Rejected(f"receipt {receipt_id} is on this order and was already counted")
        if sku != discrepancy.sku:
            raise Rejected(f"receipt {receipt_id} is for {sku}, not for {discrepancy.sku}")
        if already_invoiced:
            raise Rejected(f"the goods of {receipt_id} belong to {po_number}, already invoiced")
        found += quantity
    missing = Decimal(discrepancy.actual) - Decimal(discrepancy.expected)
    if found < missing:
        raise Rejected(f"the receipts add up to {found}, but {missing} are missing")


async def _check_price(
    conn: psycopg.AsyncConnection,
    invoice: Invoice,
    records: Records,
    discrepancy: Discrepancy,
    finding: Finding,
) -> None:
    quote = await _check_quote(conn, invoice, records, finding)
    if not discrepancy.sku or not _mentions(quote, discrepancy.sku):
        raise Rejected(f"the quote does not contain the product code {discrepancy.sku}")
    if Decimal(discrepancy.actual) not in _amounts(quote, invoice.currency):
        raise Rejected(
            f"the quote does not contain the price {discrepancy.actual} {invoice.currency}"
        )


async def _check_charge(
    conn: psycopg.AsyncConnection,
    invoice: Invoice,
    records: Records,
    discrepancy: Discrepancy,
    finding: Finding,
    charged: defaultdict[str, Decimal],
) -> None:
    quote = await _check_quote(conn, invoice, records, finding)
    words = {word.lower() for word in re.findall(r"[^\W\d_]{4,}", discrepancy.actual)} - GENERIC
    if not any(_mentions(quote, word) for word in words):
        raise Rejected(f"the quote is not about {discrepancy.actual!r}")
    limits = _amounts(quote, invoice.currency)
    if len(limits) != 1:
        raise Rejected(f"the quote must contain exactly one limit in {invoice.currency}")
    [limit] = limits
    clause = finding.quotes[0].chunk_id
    charged[clause] += discrepancy.amount_at_risk
    if charged[clause] > limit:
        raise Rejected(f"{charged[clause]} is charged under {clause}, but the limit is {limit}")


async def _check_quote(
    conn: psycopg.AsyncConnection, invoice: Invoice, records: Records, finding: Finding
) -> str:
    """The quote is in a clause of this supplier that is valid on the invoice date."""
    if len(finding.quotes) != 1:
        raise Rejected("give exactly one quote")
    [quote] = finding.quotes
    cursor = await conn.execute(
        "SELECT content, supplier_id, valid_from, valid_until FROM doc_chunks WHERE chunk_id = %s",
        (quote.chunk_id,),
    )
    row = await cursor.fetchone()
    if row is None:
        raise Rejected(f"clause {quote.chunk_id} does not exist")
    content, supplier_id, valid_from, valid_until = row
    if supplier_id is None:
        raise Rejected(f"{quote.chunk_id} is our policy, not a contract")
    if records.supplier is None or supplier_id != records.supplier.supplier_id:
        raise Rejected(f"{quote.chunk_id} is from the contract of another supplier")
    text = _find(quote, content)
    day = invoice.invoice_date
    if day < valid_from or (valid_until is not None and day > valid_until):
        raise Rejected(f"{quote.chunk_id} is not valid on {day}")
    # Some clauses start or end later than their contract, so read the whole clause, not the quote.
    for word, printed in CLAUSE_DATE.findall(content):
        limit = _parse_day(printed)
        if limit is None or (day < limit if word.lower() == "from" else day > limit):
            raise Rejected(f"{quote.chunk_id} applies {word.lower()} {printed}, not on {day}")
    return text


def _find(quote: Quote, content: str) -> str:
    """Line breaks and the quotation marks around the text may differ. The words may not."""
    text = " ".join(quote.text.split()).strip("\"'\u201c\u201d ")
    if not text or text not in " ".join(content.split()):
        raise Rejected(f"the quote is not in {quote.chunk_id}, copy it exactly")
    return text


def _parse_day(printed: str) -> date | None:
    try:
        return datetime.strptime(printed, "%d %B %Y").date()
    except ValueError:
        return None


def _mentions(text: str, term: str) -> bool:
    """As a whole word: STOOL-03 is not in STOOL-031."""
    return re.search(rf"(?<![\w-]){re.escape(term)}(?![\w-])", text, re.IGNORECASE) is not None


def _amounts(text: str, currency: str) -> set[Decimal]:
    return {
        Decimal(number.replace(",", ""))
        for number, unit in AMOUNT.findall(text)
        if unit == currency
    }
