"""The whole process as a graph that can stop, wait days for a person, and continue.

After each node the state is saved in PostgreSQL. It holds only plain JSON and the PDF, so that it
can be read back by another process, or by a later version of the code.
"""

from dataclasses import dataclass
from typing import Any, Literal, TypedDict

from langchain_ollama import ChatOllama
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import interrupt
from psycopg_pool import AsyncConnectionPool
from pydantic import TypeAdapter, ValidationError

from invoice_agent.actions.execute import execute
from invoice_agent.agent.investigator import Investigate, Investigation
from invoice_agent.db.records import load_records
from invoice_agent.decision.policy import decide
from invoice_agent.domain.codes import BLOCKING, DiscrepancyCode
from invoice_agent.domain.records import Records
from invoice_agent.extraction.extract import Extraction, extract_invoice
from invoice_agent.matching.match import Discrepancy, Limits, match
from invoice_agent.workflow.approval import ReviewDecision, build_proposal, why_refused

EXTRACTION = TypeAdapter(Extraction)
RECORDS = TypeAdapter(Records)
DISCREPANCIES = TypeAdapter(tuple[Discrepancy, ...])
INVESTIGATION = TypeAdapter(Investigation)

Graph = CompiledStateGraph[Any, Any, Any, Any]


class InvoiceState(TypedDict, total=False):
    run_id: str
    pdf: bytes
    extraction: dict[str, Any]
    records: dict[str, Any]
    discrepancies: list[dict[str, Any]]
    investigation: dict[str, Any]
    proposal: dict[str, Any]
    decision: dict[str, Any]
    outcome: dict[str, Any]


@dataclass(frozen=True)
class Services:
    model: ChatOllama  # reads the PDF
    reader: AsyncConnectionPool
    writer: AsyncConnectionPool
    limits: Limits
    investigate: Investigate | None  # None: only the rules, nothing can be explained


def build_graph(services: Services, checkpointer: BaseCheckpointSaver[Any] | None) -> Graph:
    async def extract(state: InvoiceState) -> InvoiceState:
        extraction = await extract_invoice(state["pdf"], services.model)
        return {"extraction": EXTRACTION.dump_python(extraction, mode="json")}

    async def compare(extraction: Extraction) -> tuple[Records, tuple[Discrepancy, ...]]:
        assert extraction.invoice is not None
        async with services.reader.connection() as conn:
            records = await load_records(conn, extraction.invoice)
        hidden = [word.text for word in extraction.hidden_words]
        return records, match(extraction.invoice, records, hidden, services.limits)

    async def match_records(state: InvoiceState) -> InvoiceState:
        records, found = await compare(EXTRACTION.validate_python(state["extraction"]))
        return {
            "records": RECORDS.dump_python(records, mode="json"),
            "discrepancies": DISCREPANCIES.dump_python(found, mode="json"),
        }

    async def investigate(state: InvoiceState) -> InvoiceState:
        invoice = EXTRACTION.validate_python(state["extraction"]).invoice
        assert services.investigate is not None and invoice is not None
        result = await services.investigate(
            invoice,
            RECORDS.validate_python(state["records"]),
            DISCREPANCIES.validate_python(state["discrepancies"]),
        )
        return {"investigation": INVESTIGATION.dump_python(result, mode="json")}

    async def propose(state: InvoiceState) -> InvoiceState:
        extraction = EXTRACTION.validate_python(state["extraction"])
        records = RECORDS.validate_python(state["records"]) if "records" in state else None
        found = DISCREPANCIES.validate_python(state.get("discrepancies", []))
        result = (
            INVESTIGATION.validate_python(state["investigation"])
            if "investigation" in state
            else None
        )
        failures = [f"{problem.code.value}: {problem.field}" for problem in extraction.problems]
        if extraction.problems and extraction.hidden_words:
            failures.append(DiscrepancyCode.HIDDEN_TEXT.value)
        decision = decide(
            found,
            failures=[*failures, *(result.failures if result else ())],
            explained=result.explained if result else (),
            suspicious=result is not None and result.instruction is not None,
        )
        proposal = build_proposal(state["run_id"], extraction, records, found, result, decision)
        return {"proposal": proposal}

    async def human_review(state: InvoiceState) -> InvoiceState:
        # This node starts again from the top each time a person answers: no side effects here.
        # A refused answer does not end the run, it asks again.
        proposal = state["proposal"]
        error: str | None = None
        while True:
            answer = interrupt({"proposal": proposal, "error": error})
            try:
                decision = ReviewDecision.model_validate(answer)
            except ValidationError as invalid:
                fields = sorted({str(e["loc"][0]) if e["loc"] else "" for e in invalid.errors()})
                error = f"invalid decision: {', '.join(fields)}"
                continue
            error = why_refused(decision, proposal)
            if error is None:
                return {"decision": decision.model_dump(mode="json")}

    async def act(state: InvoiceState) -> InvoiceState:
        async def still_matches() -> bool:
            """Days may pass before the approval. Compare the invoice with our records again."""
            _, found = await compare(EXTRACTION.validate_python(state["extraction"]))
            return found == DISCREPANCIES.validate_python(state["discrepancies"])

        decision = ReviewDecision.model_validate(state["decision"])
        return {
            "outcome": await execute(services.writer, decision, state["proposal"], still_matches)
        }

    def after_extract(state: InvoiceState) -> Literal["match", "propose"]:
        # Comparing values we do not trust would only produce misleading differences.
        extraction = state["extraction"]
        return "propose" if extraction["problems"] or not extraction["invoice"] else "match"

    def after_match(state: InvoiceState) -> Literal["investigate", "propose"]:
        # A clean invoice needs no agent, and possible fraud is not its decision.
        codes = {d["code"] for d in state["discrepancies"]}
        if services.investigate is None or not codes or codes & BLOCKING:
            return "propose"
        return "investigate"

    graph = StateGraph(InvoiceState)
    graph.add_node("extract", extract)
    graph.add_node("match", match_records)
    graph.add_node("investigate", investigate)
    graph.add_node("propose", propose)
    graph.add_node("human_review", human_review)
    graph.add_node("act", act)
    graph.add_edge(START, "extract")
    graph.add_conditional_edges("extract", after_extract)
    graph.add_conditional_edges("match", after_match)
    graph.add_edge("investigate", "propose")
    graph.add_edge("propose", "human_review")
    graph.add_edge("human_review", "act")
    graph.add_edge("act", END)
    return graph.compile(checkpointer=checkpointer)
