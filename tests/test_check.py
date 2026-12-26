"""PDF to decision, with the real database and a model that reads perfectly."""

import json
from decimal import Decimal

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from invoice_agent.agent.investigator import Investigation
from invoice_agent.datagen.document import build_document
from invoice_agent.datagen.render import render_invoice
from invoice_agent.matching.match import Limits
from invoice_agent.workflow.check import check_invoice
from tests.fakes import FakeOllama, perfect_answer

pytestmark = pytest.mark.asyncio
LIMITS = Limits(price_tolerance=Decimal("1.00"), vat_rate=Decimal("0.19"))


@pytest.fixture
def reader_url(seeded, owner_url, passwords) -> str:
    return make_conninfo(owner_url, user="reader", password=passwords["reader"])


async def test_every_scenario_gives_the_expected_discrepancies(dataset, reader_url) -> None:
    async with await psycopg.AsyncConnection.connect(reader_url) as conn:
        for scenario in dataset.scenarios:
            doc = build_document(dataset, scenario)
            pdf = render_invoice(doc, scenario.template, scenario.invoice.hidden_text)
            model = FakeOllama(json.dumps(perfect_answer(doc))).model()
            result = await check_invoice(pdf, model, conn, LIMITS)

            codes = {d.code for d in result.discrepancies}
            assert codes == set(scenario.expected.discrepancies), scenario.id
            # Only S03 needs someone to read the contract. Without an agent it stays a question.
            expected = "CLARIFY" if scenario.id == "S03" else scenario.expected.proposal
            assert result.decision.proposal == expected, scenario.id


async def test_an_unreliable_reading_is_never_matched(dataset, reader_url) -> None:
    doc = build_document(dataset, dataset.scenarios[5])
    pdf = render_invoice(doc, "banner", dataset.scenarios[5].invoice.hidden_text)
    wrong = perfect_answer(doc) | {"gross_total": "1.00"}
    async with await psycopg.AsyncConnection.connect(reader_url) as conn:
        model = FakeOllama(json.dumps(wrong)).model()
        result = await check_invoice(pdf, model, conn, LIMITS)
    assert result.discrepancies == ()
    assert result.decision.proposal == "NEEDS_REVIEW"
    assert "HIDDEN_TEXT" in result.decision.reasons


async def test_the_agent_is_asked_only_when_it_can_help(dataset, reader_url) -> None:
    asked = []

    async def investigate(invoice, records, discrepancies) -> Investigation:
        asked.append(invoice.po_number)
        return Investigation(explained=tuple(discrepancies))

    async with await psycopg.AsyncConnection.connect(reader_url) as conn:
        for scenario in dataset.scenarios:
            doc = build_document(dataset, scenario)
            pdf = render_invoice(doc, scenario.template, scenario.invoice.hidden_text)
            model = FakeOllama(json.dumps(perfect_answer(doc))).model()
            result = await check_invoice(pdf, model, conn, LIMITS, investigate)
            # Here the agent explains everything, and fraud is still on hold.
            if scenario.expected.proposal == "HOLD":
                assert result.decision.proposal == "HOLD", scenario.id
    # S02 and S03. Clean invoices need no agent, and possible fraud is not its decision.
    assert asked == ["PO-117", "PO-120"]
