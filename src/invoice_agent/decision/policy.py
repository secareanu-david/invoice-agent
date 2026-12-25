"""The only place that decides PAY, CLARIFY, HOLD or NEEDS_REVIEW. No LLM and no I/O.

Asymmetric rule: a claim from the agent is enough to make the result more careful (suspicious).
To make it less careful (explained), code must have verified the evidence first.
"""

from collections.abc import Collection, Sequence
from dataclasses import dataclass

from invoice_agent.domain.codes import BLOCKING, EXPLAINABLE, Proposal
from invoice_agent.matching.match import Discrepancy


@dataclass(frozen=True)
class Decision:
    proposal: Proposal
    reasons: tuple[str, ...]


def decide(
    discrepancies: Sequence[Discrepancy],
    *,
    failures: Sequence[str] = (),
    explained: Collection[Discrepancy] = (),
    suspicious: bool = False,
) -> Decision:
    """The order of the rules matters: the first one that applies wins.

    failures: why the check could not be completed, for example an unreliable reading.
    explained: discrepancies whose evidence was verified by code.
    suspicious: the agent reported suspicious content.
    """
    blocking = [d.code.value for d in discrepancies if d.code in BLOCKING]
    if suspicious:
        blocking.append("SUSPICIOUS_CONTENT")
    if failures:
        # Fraud signals are listed too, so the reviewer does not miss them.
        return Decision(Proposal.NEEDS_REVIEW, (*failures, *blocking))
    if blocking:
        return Decision(Proposal.HOLD, tuple(blocking))
    open_codes = [
        d.code.value for d in discrepancies if d.code not in EXPLAINABLE or d not in explained
    ]
    if open_codes:
        return Decision(Proposal.CLARIFY, tuple(open_codes))
    return Decision(Proposal.PAY, tuple(f"{d.code.value} explained" for d in discrepancies))
