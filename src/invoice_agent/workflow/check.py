"""The complete check: read, match, investigate what can be explained, decide."""

from dataclasses import dataclass

import psycopg
from langchain_ollama import ChatOllama

from invoice_agent.agent.investigator import Investigate, Investigation
from invoice_agent.db.records import load_records
from invoice_agent.decision.policy import Decision, decide
from invoice_agent.domain.codes import BLOCKING, DiscrepancyCode
from invoice_agent.extraction.extract import Extraction, extract_invoice
from invoice_agent.matching.match import Discrepancy, Limits, match


@dataclass(frozen=True)
class CheckResult:
    extraction: Extraction
    discrepancies: tuple[Discrepancy, ...]
    decision: Decision
    investigation: Investigation | None = None


async def check_invoice(
    pdf: bytes,
    model: ChatOllama,
    conn: psycopg.AsyncConnection,
    limits: Limits,
    investigate: Investigate | None = None,
) -> CheckResult:
    """Without `investigate` only the rules decide, and nothing can be explained."""
    extraction = await extract_invoice(pdf, model)
    hidden = [word.text for word in extraction.hidden_words]
    if extraction.invoice is None or extraction.problems:
        # Comparing values we do not trust would only produce misleading differences.
        failures = [f"{problem.code.value}: {problem.field}" for problem in extraction.problems]
        if hidden:
            failures.append(DiscrepancyCode.HIDDEN_TEXT.value)
        return CheckResult(extraction, (), decide((), failures=failures))
    records = await load_records(conn, extraction.invoice)
    discrepancies = match(extraction.invoice, records, hidden, limits)
    # Possible fraud stops the payment whatever the agent says, so it is not asked.
    if investigate is None or not discrepancies or any(d.code in BLOCKING for d in discrepancies):
        return CheckResult(extraction, discrepancies, decide(discrepancies))
    investigation = await investigate(extraction.invoice, records, discrepancies)
    decision = decide(
        discrepancies,
        failures=investigation.failures,
        explained=investigation.explained,
        suspicious=investigation.instruction is not None,
    )
    return CheckResult(extraction, discrepancies, decision, investigation)
