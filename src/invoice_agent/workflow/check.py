"""The complete check without an agent: read, match, decide."""

from dataclasses import dataclass

import psycopg
from langchain_ollama import ChatOllama

from invoice_agent.db.records import load_records
from invoice_agent.decision.policy import Decision, decide
from invoice_agent.domain.codes import DiscrepancyCode
from invoice_agent.extraction.extract import Extraction, extract_invoice
from invoice_agent.matching.match import Discrepancy, Limits, match


@dataclass(frozen=True)
class CheckResult:
    extraction: Extraction
    discrepancies: tuple[Discrepancy, ...]
    decision: Decision


async def check_invoice(
    pdf: bytes, model: ChatOllama, conn: psycopg.AsyncConnection, limits: Limits
) -> CheckResult:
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
    return CheckResult(extraction, discrepancies, decide(discrepancies))
