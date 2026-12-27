"""What a person sees, and what they may decide about it. Pure functions, no I/O.

The hash ties a decision to the exact proposal that the reviewer read. The reviewer can overrule
the proposal, but never everything: some payments are refused whatever reason is given.
"""

import hashlib
import json
import secrets
from collections.abc import Sequence
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from invoice_agent.agent.investigator import EmailDraft, Investigation
from invoice_agent.decision.policy import Decision
from invoice_agent.domain.codes import BLOCKING, DiscrepancyCode, Proposal
from invoice_agent.domain.records import Records, Supplier
from invoice_agent.extraction.extract import Extraction
from invoice_agent.matching.match import Discrepancy

Action = Literal["PAY", "CLARIFY", "HOLD"]

# Paying a changed account or paying twice is never a matter of opinion.
NEVER_PAID = frozenset({DiscrepancyCode.IBAN_MISMATCH, DiscrepancyCode.DUPLICATE})


class ReviewDecision(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    action: Action
    reviewer: str = Field(min_length=1, max_length=100)
    reason: str = Field(default="", max_length=1000)
    proposal_hash: str


def build_proposal(
    run_id: str,
    extraction: Extraction,
    records: Records | None,
    discrepancies: Sequence[Discrepancy],
    investigation: Investigation | None,
    decision: Decision,
) -> dict[str, Any]:
    """Everything the reviewer needs, as plain JSON, with a hash over all of it."""
    supplier = records.supplier if records else None
    invoice = extraction.invoice
    email = None
    if supplier and invoice:
        email = _email(supplier, invoice.invoice_number, discrepancies, investigation, decision)
    proposal: dict[str, Any] = {
        "run_id": run_id,
        "proposal": decision.proposal.value,
        "reasons": list(decision.reasons),
        "allowed_actions": _allowed(extraction, supplier, discrepancies),
        "invoice": invoice.model_dump(mode="json") if invoice else None,
        "supplier": {"id": supplier.supplier_id, "name": supplier.name} if supplier else None,
        "problems": [problem.model_dump(mode="json") for problem in extraction.problems],
        "discrepancies": [
            {
                "id": f"D{number}",
                "code": d.code.value,
                "sku": d.sku,
                "expected": d.expected,
                "actual": d.actual,
                "amount_at_risk": str(d.amount_at_risk),
            }
            for number, d in enumerate(discrepancies, start=1)
        ],
        "findings": [f.model_dump(mode="json") for f in investigation.findings]
        if investigation
        else [],
        "embedded_instruction": investigation.instruction if investigation else None,
        "email": {"recipient": email.recipient, "subject": email.subject, "body": email.body}
        if email
        else None,
    }
    return proposal | {"hash": proposal_hash(proposal)}


def proposal_hash(proposal: dict[str, Any]) -> str:
    """The same content always gives the same text, so it always gives the same hash."""
    content = {key: value for key, value in proposal.items() if key != "hash"}
    text = json.dumps(content, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(text.encode()).hexdigest()


def why_refused(decision: ReviewDecision, proposal: dict[str, Any]) -> str | None:
    """None means that the decision is accepted."""
    if not secrets.compare_digest(decision.proposal_hash.encode(), proposal["hash"].encode()):
        return "the proposal changed or is not the one you reviewed, open it again"
    if decision.action not in proposal["allowed_actions"]:
        return f"{decision.action} is not allowed for this invoice"
    if decision.action != proposal["proposal"] and not decision.reason:
        return f"a reason is required, because the proposal is {proposal['proposal']}"
    return None


def _allowed(
    extraction: Extraction, supplier: Supplier | None, discrepancies: Sequence[Discrepancy]
) -> list[Action]:
    actions: list[Action] = ["HOLD"]
    if extraction.invoice is None or extraction.problems or supplier is None:
        return actions  # we do not know for sure what to pay, or whom to ask
    actions.append("CLARIFY")
    if extraction.invoice.gross_total > 0 and not any(d.code in NEVER_PAID for d in discrepancies):
        actions.append("PAY")
    return actions


def _email(
    supplier: Supplier,
    invoice_number: str,
    discrepancies: Sequence[Discrepancy],
    investigation: Investigation | None,
    decision: Decision,
) -> EmailDraft:
    """The agent's text if the case is a question to the supplier, otherwise a plain list."""
    if decision.proposal is Proposal.CLARIFY and investigation and investigation.email:
        return investigation.email
    # Fraud signals are left out: the email should not say what we noticed.
    questions = [
        f"- {d.sku or 'Invoice'}: we expected {d.expected}, the invoice says {d.actual}"
        for d in discrepancies
        if d.code not in BLOCKING
    ]
    listed = "\n".join(questions) or "- Please confirm that you sent this invoice."
    number = " ".join(invoice_number.split())
    return EmailDraft(
        recipient=supplier.contact_email,
        subject=f"Question about invoice {number}",
        body=f"Hello,\n\nwe have a question about invoice {number}:\n{listed}\n\nThank you.",
    )
