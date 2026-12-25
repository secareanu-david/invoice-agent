"""Decide whether the model's reading can be trusted. The schema checks shape, this checks truth.

Provenance: every value that matters must be printed on the page, in text a person can see.
Arithmetic: the amounts must agree with each other.
"""

import calendar
import re
from datetime import date
from decimal import Decimal
from enum import StrEnum

from pydantic import BaseModel, ConfigDict

from invoice_agent.domain.iban import is_valid_iban
from invoice_agent.domain.invoice import Invoice, InvoiceLine
from invoice_agent.domain.money import round_money
from invoice_agent.extraction.reader import RawInvoice


class ProblemCode(StrEnum):
    UNREADABLE_DOCUMENT = "UNREADABLE_DOCUMENT"
    UNUSABLE_ANSWER = "UNUSABLE_ANSWER"
    INVALID_DATE = "INVALID_DATE"
    MISSING_VALUE = "MISSING_VALUE"
    NOT_ON_PAGE = "NOT_ON_PAGE"
    WRONG_ARITHMETIC = "WRONG_ARITHMETIC"
    INVALID_IBAN = "INVALID_IBAN"


class Problem(BaseModel):
    """A reason not to trust the reading. Any problem sends the invoice to a person."""

    model_config = ConfigDict(frozen=True)

    code: ProblemCode
    field: str
    detail: str


def to_invoice(raw: RawInvoice) -> Invoice | Problem:
    """Convert text to real types. The pattern allows 2026-02-31, a calendar does not."""
    try:
        invoice_date = date.fromisoformat(raw.invoice_date)
    except ValueError:
        return Problem(code=ProblemCode.INVALID_DATE, field="invoice_date", detail=raw.invoice_date)
    return Invoice(
        invoice_number=raw.invoice_number.strip(),
        invoice_date=invoice_date,
        supplier_name=raw.supplier_name.strip(),
        po_number=(raw.po_number or "").strip() or None,
        iban=re.sub(r"\s", "", raw.iban or "").upper() or None,
        currency=raw.currency,
        lines=tuple(
            InvoiceLine(
                description=line.description.strip(),
                sku=(line.sku or "").strip(" []()") or None,  # some layouts print [LAMP-02]
                quantity=Decimal(line.quantity),
                unit_price=Decimal(line.unit_price),
            )
            for line in raw.lines
        ),
        net_total=Decimal(raw.net_total),
        vat_total=Decimal(raw.vat_total),
        gross_total=Decimal(raw.gross_total),
    )


def find_problems(invoice: Invoice, visible_text: str) -> tuple[Problem, ...]:
    return (*_missing(invoice), *_not_on_page(invoice, visible_text), *_arithmetic(invoice))


def _missing(invoice: Invoice) -> list[Problem]:
    problems = []
    if not invoice.lines:
        problems.append(_problem(ProblemCode.MISSING_VALUE, "lines", "no invoice lines were read"))
    if invoice.iban is None:
        problems.append(_problem(ProblemCode.MISSING_VALUE, "iban", "no IBAN was read"))
    elif not is_valid_iban(invoice.iban):
        problems.append(_problem(ProblemCode.INVALID_IBAN, "iban", invoice.iban))
    return problems


def _not_on_page(invoice: Invoice, visible_text: str) -> list[Problem]:
    texts = {
        "invoice_number": invoice.invoice_number,
        "supplier_name": invoice.supplier_name,
        "po_number": invoice.po_number,
        "iban": invoice.iban,
    }
    numbers = {
        "net_total": invoice.net_total,
        "vat_total": invoice.vat_total,
        "gross_total": invoice.gross_total,
    }
    for index, line in enumerate(invoice.lines):
        texts[f"lines[{index}].sku"] = line.sku
        numbers[f"lines[{index}].quantity"] = line.quantity
        numbers[f"lines[{index}].unit_price"] = line.unit_price

    printed = _printed_numbers(visible_text)
    missing = [
        (field, value)
        for field, value in texts.items()
        if value is not None and not _is_printed(value, visible_text)
    ]
    missing += [(field, str(value)) for field, value in numbers.items() if value not in printed]
    if not any(_is_printed(form, visible_text) for form in _date_forms(invoice.invoice_date)):
        missing.append(("invoice_date", invoice.invoice_date.isoformat()))
    return [_problem(ProblemCode.NOT_ON_PAGE, field, value) for field, value in missing]


def _arithmetic(invoice: Invoice) -> list[Problem]:
    problems = []
    lines = sum((round_money(x.quantity * x.unit_price) for x in invoice.lines), Decimal(0))
    if lines != invoice.net_total:
        detail = f"lines add up to {lines}, net total is {invoice.net_total}"
        problems.append(_problem(ProblemCode.WRONG_ARITHMETIC, "net_total", detail))
    total = invoice.net_total + invoice.vat_total
    if total != invoice.gross_total:
        detail = f"net plus VAT is {total}, gross total is {invoice.gross_total}"
        problems.append(_problem(ProblemCode.WRONG_ARITHMETIC, "gross_total", detail))
    return problems


def _problem(code: ProblemCode, field: str, detail: str) -> Problem:
    return Problem(code=code, field=field, detail=detail)


def _is_printed(value: str, text: str) -> bool:
    """Find the value as a whole word, ignoring case and spaces ('DE24 9990' is 'DE249990')."""
    characters = [re.escape(char) for char in value if not char.isspace()]
    if not characters:
        return False
    # Whole word, so that a half-read INV-204 is not accepted because the page says INV-2041.
    pattern = r"(?<!\w)" + r"\s*".join(characters) + r"(?!\w)"
    return re.search(pattern, text, re.IGNORECASE) is not None


NUMBER = re.compile(r"(?<![\w.,/-])(-?)(\d+(?:[.,]\d+)*)(-?)(?!\w)")


def _printed_numbers(text: str) -> set[Decimal]:
    """All numbers on the page, with their sign: a credit of -50.00 is not a charge of 50.00."""
    found = set()
    for before, digits, after in NUMBER.findall(text):
        value = _parse_number(digits)
        found.add(-value if before or after else value)
    return found


def _parse_number(printed: str) -> Decimal:
    """Read 1,234.50 and 1.234,50. Three digits after the last separator mean thousands."""
    head, separator, tail = re.fullmatch(r"(.*?)([.,]?)(\d+)", printed).groups()  # type: ignore[union-attr]
    whole = re.sub(r"[.,]", "", head)
    if separator and len(tail) != 3:
        return Decimal(f"{whole}.{tail}")
    return Decimal(whole + tail)


def _date_forms(day: date) -> list[str]:
    """How this date may be printed. Month-first numbers are left out because they are ambiguous."""
    month = calendar.month_name[day.month]
    forms = [day.isoformat(), f"{day.day} {month} {day.year}", f"{month} {day.day}, {day.year}"]
    for separator in "./-":
        forms.append(f"{day:%d}{separator}{day:%m}{separator}{day.year}")
        forms.append(f"{day.day}{separator}{day.month}{separator}{day.year}")
    return [*forms, f"{day:%d} {month} {day.year}"]
