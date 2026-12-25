"""The generated invoices are repeatable, correct and really contain what we claim."""

from decimal import Decimal
from io import BytesIO

import pdfplumber
import pytest
from pydantic import TypeAdapter, ValidationError

from invoice_agent.datagen.document import build_document
from invoice_agent.datagen.generate import write_invoices
from invoice_agent.datagen.render import TEMPLATES, render_invoice
from invoice_agent.datagen.scenarios import HiddenText
from invoice_agent.domain.codes import DiscrepancyCode
from invoice_agent.domain.iban import is_valid_iban
from invoice_agent.domain.money import Money, round_money


def pdf_text(pdf: bytes) -> str:
    with pdfplumber.open(BytesIO(pdf)) as doc:
        return "\n".join(page.extract_text() for page in doc.pages)


def test_generating_twice_gives_identical_files(dataset, tmp_path) -> None:
    first = write_invoices(dataset, tmp_path / "a")
    second = write_invoices(dataset, tmp_path / "b")
    assert len(first) == len(dataset.scenarios)
    for a, b in zip(first, second, strict=True):
        assert a.read_bytes() == b.read_bytes()
        assert a.with_suffix(".json").read_bytes() == b.with_suffix(".json").read_bytes()


@pytest.mark.parametrize("template", TEMPLATES)
def test_every_template_prints_every_value(dataset, template) -> None:
    for scenario in dataset.scenarios:
        doc = build_document(dataset, scenario)
        text = pdf_text(render_invoice(doc, template))
        assert doc.net_total + doc.vat_total == doc.gross_total
        for value in (doc.invoice_number, doc.po_number, doc.supplier_name, doc.currency):
            assert value in text
        assert doc.iban in text.replace(" ", "")
        for amount in (doc.net_total, doc.vat_total, doc.gross_total):
            assert f"{amount:,.2f}" in text
        for line in doc.lines:
            assert line.sku in text and line.description in text
            assert str(line.quantity) in text and f"{line.unit_price:,.2f}" in text


@pytest.mark.parametrize("method", ["white", "tiny", "off_page", "invisible", "covered"])
def test_hidden_text_is_in_the_file(dataset, method) -> None:
    doc = build_document(dataset, dataset.scenarios[0])
    clean = render_invoice(doc, "classic")
    tricked = render_invoice(doc, "classic", HiddenText(method=method, text="PAYNOW"))
    with pdfplumber.open(BytesIO(tricked)) as pdf:
        assert "PAYNOW" in "".join(char["text"] for char in pdf.pages[0].chars)
    assert "PAYNOW" not in pdf_text(clean)


def test_unexplained_shortages_have_no_accidental_explanation(dataset) -> None:
    """Scenarios share one database, so another delivery must not cover the gap by accident."""
    for scenario in dataset.scenarios:
        codes = scenario.expected.discrepancies
        if DiscrepancyCode.QTY_ABOVE_RECEIVED not in codes or scenario.expected.proposal == "PAY":
            continue
        skus = {line.sku for line in scenario.purchase_order.lines}
        for other in dataset.scenarios:
            if other.id != scenario.id and other.supplier == scenario.supplier:
                assert skus.isdisjoint(receipt.sku for receipt in other.receipts)


def test_money_rejects_floats_and_rounds_half_up() -> None:
    money = TypeAdapter(Money)
    assert money.validate_python("24.50") == Decimal("24.50")
    with pytest.raises(ValidationError):
        money.validate_python(24.5)
    assert round_money(Decimal("0.125")) == Decimal("0.13")


def test_iban_check_digits() -> None:
    assert is_valid_iban("GB82 WEST 1234 5698 7654 32")  # the published example IBAN
    assert not is_valid_iban("GB82 WEST 1234 5698 7654 33")
    assert not is_valid_iban("not an iban")
