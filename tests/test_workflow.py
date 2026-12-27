"""PDF to action, with the real graph and database, and a model that reads perfectly."""

import asyncio
import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from decimal import Decimal
from pathlib import Path

import pytest
import pytest_asyncio
from psycopg.conninfo import make_conninfo
from psycopg.errors import InsufficientPrivilege
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from invoice_agent.agent.investigator import Investigation
from invoice_agent.datagen.document import build_document
from invoice_agent.datagen.render import render_invoice
from invoice_agent.llm import ModelUnavailable
from invoice_agent.matching.match import Limits
from invoice_agent.workflow.approval import ReviewDecision, proposal_hash
from invoice_agent.workflow.graph import Graph, Services, build_graph
from invoice_agent.workflow.runs import (
    DecisionRefused,
    NotWaiting,
    Run,
    RunNotFound,
    checkpointer,
    continue_run,
    get_run,
    start_run,
    submit_decision,
)
from tests.fakes import FakeOllama, perfect_answer

pytestmark = pytest.mark.asyncio
LIMITS = Limits(price_tolerance=Decimal("1.00"), vat_rate=Decimal("0.19"))


class App:
    """Builds the graph from zero each time, like a process that was just started."""

    def __init__(self, dataset, owner_url: str, passwords: dict[str, str]) -> None:
        self.scenarios = {scenario.id: scenario for scenario in dataset.scenarios}
        self.dataset = dataset
        self.urls = {
            role: make_conninfo(owner_url, user=role, password=password)
            for role, password in passwords.items()
        }

    @asynccontextmanager
    async def graph(self, model: FakeOllama | None = None, investigate=None) -> AsyncIterator:
        saver_options = {"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row}
        async with (
            AsyncConnectionPool(self.urls["reader"], min_size=1, open=False) as reader,
            AsyncConnectionPool(self.urls["writer"], min_size=1, open=False) as writer,
            AsyncConnectionPool(
                self.urls["writer"], min_size=1, open=False, kwargs=saver_options
            ) as saved,
        ):
            fake = model or FakeOllama(status=500)  # a resumed run must not read the PDF again
            services = Services(fake.model(), reader, writer, LIMITS, investigate)
            yield build_graph(services, checkpointer(saved))

    def files(self, scenario_id: str, **changes) -> tuple[bytes, FakeOllama]:
        scenario = self.scenarios[scenario_id]
        doc = build_document(self.dataset, scenario)
        pdf = render_invoice(doc, scenario.template, scenario.invoice.hidden_text)
        return pdf, FakeOllama(json.dumps(perfect_answer(doc) | changes))

    async def start(self, scenario_id: str, investigate=None, **changes) -> Run:
        pdf, model = self.files(scenario_id, **changes)
        async with self.graph(model, investigate) as graph:
            return await start_run(graph, pdf)

    async def decide(self, run: Run, action: str, reason: str = "", **changes) -> Run:
        async with self.graph() as graph:
            return await submit_decision(graph, run.run_id, answer(run, action, reason, **changes))


def answer(run: Run, action: str, reason: str = "", **changes) -> ReviewDecision:
    fields = {"action": action, "reviewer": "ana", "reason": reason}
    return ReviewDecision(**(fields | {"proposal_hash": run.proposal["hash"]} | changes))


@pytest_asyncio.fixture
async def app(seeded, dataset, owner_url, passwords) -> App:
    return App(dataset, owner_url, passwords)


def count(connect, table: str) -> int:
    return connect("owner").execute(f"SELECT count(*) FROM {table}").fetchone()[0]


async def explain_all(invoice, records, discrepancies) -> Investigation:
    return Investigation(explained=tuple(discrepancies))


# Before the pause


async def test_every_scenario_stops_for_a_person(app, seeded) -> None:
    for scenario in app.scenarios.values():
        run = await app.start(scenario.id)
        assert run.status == "waiting", scenario.id
        found = {d["code"] for d in run.proposal["discrepancies"]}
        assert found == set(scenario.expected.discrepancies), scenario.id
        # Only S03 needs someone to read the contract. Without an agent it stays a question.
        expected = "CLARIFY" if scenario.id == "S03" else scenario.expected.proposal
        assert run.proposal["proposal"] == expected, scenario.id
    for table in ("payments", "email_drafts", "audit_log", "decisions"):
        assert count(seeded, table) == 0, table


async def test_the_agent_is_asked_only_when_it_can_help(app) -> None:
    asked = []

    async def investigate(invoice, records, discrepancies) -> Investigation:
        asked.append(invoice.po_number)
        return Investigation(explained=tuple(discrepancies))

    for scenario in app.scenarios.values():
        run = await app.start(scenario.id, investigate)
        # Here the agent explains everything, and fraud is still on hold.
        if scenario.expected.proposal == "HOLD":
            assert run.proposal["proposal"] == "HOLD", scenario.id
    # S02 and S03. Clean invoices need no agent, and possible fraud is not its decision.
    assert asked == ["PO-117", "PO-120"]


async def test_an_unreliable_reading_is_never_matched_or_paid(app) -> None:
    run = await app.start("S06", gross_total="1.00")
    assert run.proposal["discrepancies"] == []
    assert run.proposal["proposal"] == "NEEDS_REVIEW"
    assert "HIDDEN_TEXT" in run.proposal["reasons"]
    assert run.proposal["allowed_actions"] == ["HOLD"]


async def test_a_failed_run_continues_where_it_stopped(app) -> None:
    pdf, reads_well = app.files("S03")

    async def model_is_down(*_) -> Investigation:
        raise ModelUnavailable("down")

    async with app.graph(reads_well, model_is_down) as graph:
        with pytest.raises(ModelUnavailable):
            await start_run(graph, pdf, "run-1")
        assert (await get_run(graph, "run-1")).status == "interrupted"
    async with app.graph(investigate=explain_all) as graph:  # cannot read a PDF
        run = await continue_run(graph, "run-1")
    assert (run.status, run.proposal["proposal"]) == ("waiting", "PAY")
    assert len(reads_well.requests) == 1


# The decision


async def test_a_payment_after_a_restart(app, seeded) -> None:
    run = await app.decide(await app.start("S01"), "PAY")
    assert (run.status, run.outcome["status"]) == ("done", "PAID")
    rows = seeded("owner").execute("SELECT amount, currency, iban, approved_by FROM payments")
    total = Decimal(run.proposal["invoice"]["gross_total"])
    assert rows.fetchall() == [(total, "EUR", "DE24999000010000012345", "ana")]
    log = seeded("owner").execute("SELECT actor, action, details FROM audit_log").fetchone()
    assert log[:2] == ("ana", "PAY")
    assert log[2]["proposal_hash"] == run.proposal["hash"]


async def test_clarify_saves_a_draft_and_hold_only_records(app, seeded) -> None:
    clarified = await app.decide(await app.start("S02"), "CLARIFY")
    held = await app.decide(await app.start("S05"), "HOLD")
    assert clarified.outcome["status"] == "DRAFT_SAVED"
    assert held.outcome == {"status": "ON_HOLD"}
    drafts = seeded("owner").execute("SELECT recipient, body FROM email_drafts").fetchall()
    assert [recipient for recipient, _ in drafts] == ["comptes@verdier.example"]
    assert "CHAIR-01" in drafts[0][1]
    assert (count(seeded, "payments"), count(seeded, "audit_log")) == (0, 2)


@pytest.mark.parametrize(
    ("scenario", "action", "reason", "changes", "message"),
    [
        ("S01", "PAY", "", {"proposal_hash": "0" * 64}, "open it again"),
        ("S01", "HOLD", "", {}, "a reason is required"),
        ("S01", "HOLD", "   ", {}, "a reason is required"),
        ("S04", "PAY", "the supplier called", {}, "not allowed"),  # duplicate
        ("S05", "PAY", "the supplier called", {}, "not allowed"),  # changed IBAN
        ("S06", "PAY", "the supplier called", {}, "not allowed"),  # hidden text, changed IBAN
    ],
)
async def test_a_refused_decision_changes_nothing(
    app, seeded, scenario, action, reason, changes, message
) -> None:
    run = await app.start(scenario)
    with pytest.raises(DecisionRefused, match=message):
        await app.decide(run, action, reason, **changes)
    assert (count(seeded, "payments"), count(seeded, "audit_log")) == (0, 0)
    # The run still waits, and a valid decision is accepted.
    done = await app.decide(run, "HOLD", "checked by phone")
    assert done.outcome == {"status": "ON_HOLD"}


async def test_a_person_can_overrule_with_a_reason(app, seeded) -> None:
    run = await app.decide(await app.start("S02"), "PAY", "the rest arrived this morning")
    assert run.outcome["status"] == "PAID"
    details = seeded("owner").execute("SELECT details FROM audit_log").fetchone()[0]
    assert (details["proposal"], details["reason"]) == ("CLARIFY", "the rest arrived this morning")


async def test_an_unknown_run_is_reported(app) -> None:
    async with app.graph() as graph:
        with pytest.raises(RunNotFound):
            await get_run(graph, "missing")


# At most one payment


async def test_deciding_twice_pays_once(app, seeded) -> None:
    run = await app.start("S01")
    await app.decide(run, "PAY")
    with pytest.raises(NotWaiting):
        await app.decide(run, "PAY")
    assert count(seeded, "payments") == 1


async def test_two_decisions_at_the_same_moment_pay_once(app, seeded) -> None:
    run = await app.start("S01")
    async with app.graph() as one, app.graph() as two:
        await asyncio.gather(
            *(submit_decision(graph, run.run_id, answer(run, "PAY")) for graph in (one, two)),
            return_exceptions=True,
        )
    assert (count(seeded, "payments"), count(seeded, "audit_log")) == (1, 1)


async def test_repeating_the_last_step_gives_the_first_result(app, seeded) -> None:
    """The process can die after the payment is saved and before the graph saves its state."""
    run = await app.start("S01")
    done = await app.decide(run, "PAY")
    async with app.graph() as graph:
        config = {"configurable": {"thread_id": run.run_id}}
        before_act = [s async for s in graph.aget_state_history(config) if s.next == ("act",)][0]
        again = await graph.ainvoke(None, before_act.config)
    assert again["outcome"] == done.outcome
    assert (count(seeded, "payments"), count(seeded, "audit_log")) == (1, 1)


async def test_the_same_invoice_in_two_runs_is_paid_once(app, seeded) -> None:
    first, second = await app.start("S01"), await app.start("S01")
    assert (await app.decide(first, "PAY")).outcome["status"] == "PAID"
    assert (await app.decide(second, "PAY")).outcome["status"] == "REFUSED"
    assert count(seeded, "payments") == 1


async def test_a_bank_account_changed_during_the_wait_stops_the_payment(app, seeded) -> None:
    run = await app.start("S01")
    seeded("owner").execute("UPDATE suppliers SET iban = 'DE61999000020000067890'")
    assert (await app.decide(run, "PAY")).outcome["status"] == "REFUSED"
    assert count(seeded, "payments") == 0


# The state and the diagram


async def test_the_hash_covers_every_field(app) -> None:
    proposal = (await app.start("S03", explain_all)).proposal
    assert proposal["hash"] == proposal_hash(proposal)
    for field in proposal.keys() - {"hash"}:
        assert proposal_hash(proposal | {field: "changed"}) != proposal["hash"], field


async def test_the_reader_cannot_open_saved_runs(app, seeded) -> None:
    await app.start("S01")
    for table in ("checkpoints", "checkpoint_blobs", "checkpoint_writes", "decisions"):
        with pytest.raises(InsufficientPrivilege):
            seeded("reader").execute(f"SELECT * FROM {table}")


async def test_the_diagram_in_the_docs_is_current(app) -> None:
    async with app.graph() as graph:
        compiled: Graph = graph
        drawn = compiled.get_graph().draw_mermaid()
    assert Path("docs/workflow.mmd").read_text(encoding="utf-8") == drawn
