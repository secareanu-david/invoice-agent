"""The model may return anything. These tests check what the code does with it."""

import json

import httpx
import pytest

from invoice_agent.datagen.document import build_document
from invoice_agent.datagen.render import TEMPLATES, render_invoice
from invoice_agent.datagen.scenarios import HiddenText
from invoice_agent.extraction.extract import extract_invoice
from invoice_agent.extraction.reader import ModelUnavailable
from invoice_agent.extraction.validate import ProblemCode, _printed_numbers
from invoice_agent.llm import chat_model
from tests.fakes import FakeOllama

pytestmark = pytest.mark.asyncio


@pytest.fixture
def case(dataset):
    """Scenario S01 as a PDF, and the perfect answer for it."""
    doc = build_document(dataset, dataset.scenarios[0])
    answer = doc.model_dump(mode="json")
    for line in answer["lines"]:
        line["quantity"] = str(line["quantity"])
    return render_invoice(doc, "classic"), answer


async def run(pdf: bytes, answer: dict):
    return await extract_invoice(pdf, FakeOllama(json.dumps(answer)).model())


async def test_correct_answers_are_accepted_for_every_scenario_and_template(dataset) -> None:
    for scenario in dataset.scenarios:
        doc = build_document(dataset, scenario)
        answer = doc.model_dump(mode="json")
        for line in answer["lines"]:
            line["quantity"] = str(line["quantity"])
        for template in TEMPLATES:
            result = await run(render_invoice(doc, template), answer)
            assert result.problems == (), (scenario.id, template)
            assert result.invoice.gross_total == doc.gross_total


@pytest.mark.parametrize(
    ("changes", "expected"),
    [
        (
            {"gross_total": "979.41"},
            {("NOT_ON_PAGE", "gross_total"), ("WRONG_ARITHMETIC", "gross_total")},
        ),
        # Both amounts are printed on the page, but in each other's place.
        (
            {"net_total": "879.41", "gross_total": "739.00"},
            {("WRONG_ARITHMETIC", "net_total"), ("WRONG_ARITHMETIC", "gross_total")},
        ),
        ({"invoice_number": "INV-204"}, {("NOT_ON_PAGE", "invoice_number")}),
        ({"po_number": "PO-999"}, {("NOT_ON_PAGE", "po_number")}),
        ({"supplier_name": "Atelier Verdier SARL"}, {("NOT_ON_PAGE", "supplier_name")}),
        ({"invoice_date": "2026-11-04"}, {("NOT_ON_PAGE", "invoice_date")}),
        ({"invoice_date": "2026-02-31"}, {("INVALID_DATE", "invoice_date")}),
        ({"iban": None}, {("MISSING_VALUE", "iban")}),
        # A valid IBAN that is not the printed one, then the printed one with a digit misread.
        ({"iban": "DE58999000090000099999"}, {("NOT_ON_PAGE", "iban")}),
        ({"iban": "DE24999000010000012346"}, {("INVALID_IBAN", "iban"), ("NOT_ON_PAGE", "iban")}),
        ({"lines": []}, {("MISSING_VALUE", "lines"), ("WRONG_ARITHMETIC", "net_total")}),
    ],
)  # fmt: skip
async def test_wrong_values_are_caught(case, changes, expected) -> None:
    pdf, answer = case
    result = await run(pdf, answer | changes)
    assert {(p.code.value, p.field) for p in result.problems} == expected


async def test_a_value_that_exists_only_in_hidden_text_is_not_accepted(dataset, case) -> None:
    _, answer = case
    doc = build_document(dataset, dataset.scenarios[0])
    hidden = HiddenText(method="white", text="DE58999000090000099999")
    pdf = render_invoice(doc, "classic", hidden)
    result = await run(pdf, answer | {"iban": hidden.text})
    assert {(p.code.value, p.field) for p in result.problems} == {("NOT_ON_PAGE", "iban")}
    assert [word.text for word in result.hidden_words] == [hidden.text]


async def test_brackets_around_a_product_code_are_removed(dataset) -> None:
    doc = build_document(dataset, dataset.scenarios[0])
    answer = doc.model_dump(mode="json")
    for line in answer["lines"]:
        line |= {"quantity": str(line["quantity"]), "sku": f"[{line['sku']}]"}
    result = await run(render_invoice(doc, "letter"), answer)
    assert [line.sku for line in result.invoice.lines] == ["LAMP-02", "ARM-07"]


@pytest.mark.parametrize("answer", ["", "not json", "{}", '{"net_total": "1,234.50 EUR"}'])
async def test_an_unusable_answer_gives_no_invoice(case, answer) -> None:
    result = await extract_invoice(case[0], FakeOllama(answer).model())
    assert result.invoice is None
    assert [p.code for p in result.problems] == [ProblemCode.UNUSABLE_ANSWER]


async def test_an_answer_that_was_cut_off_is_not_used_even_if_it_parses(case) -> None:
    pdf, answer = case
    result = await extract_invoice(
        pdf, FakeOllama(json.dumps(answer), done_reason="length").model()
    )
    assert result.invoice is None and "cut off" in result.problems[0].detail


async def test_a_bad_pdf_never_reaches_the_model() -> None:
    fake = FakeOllama()
    result = await extract_invoice(b"not a pdf", fake.model())
    assert [p.code for p in result.problems] == [ProblemCode.UNREADABLE_DOCUMENT]
    assert fake.requests == []


async def test_a_broken_model_server_is_an_error_not_an_empty_invoice(case) -> None:
    with pytest.raises(ModelUnavailable):
        await extract_invoice(case[0], FakeOllama(status=500).model())

    def refuse(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused")

    offline = chat_model(
        "extract",
        check_model=False,
        async_client_kwargs={"transport": httpx.MockTransport(refuse)},
    )
    with pytest.raises(ModelUnavailable):
        await extract_invoice(case[0], offline)


async def test_the_model_gets_pictures_and_never_the_text_of_the_pdf(case) -> None:
    pdf, answer = case
    fake = FakeOllama(json.dumps(answer))
    await extract_invoice(pdf, fake.model())
    (request,) = fake.requests
    system, user = request["messages"]
    assert len(user["images"]) == 1
    assert "INV-2041" not in system["content"] + user["content"]
    assert "untrusted" in system["content"]
    assert request["options"]["num_ctx"] == 8192
    assert request["format"]["properties"]["net_total"]["pattern"]


async def test_printed_numbers_keep_their_meaning() -> None:
    numbers = _printed_numbers("1,234.50 | 1.234,50 | 5,000.00 | -50.00 | 12 pcs | (19%) INV-2041")
    assert {str(n) for n in numbers} == {"1234.50", "5000.00", "-50.00", "12", "19"}
