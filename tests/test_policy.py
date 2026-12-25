"""One test for each rule of the decision table, plus the rules an attacker would try to bend."""

from decimal import Decimal

import pytest

from invoice_agent.decision.policy import decide
from invoice_agent.domain.codes import BLOCKING, EXPLAINABLE, DiscrepancyCode, Proposal
from invoice_agent.matching.match import Discrepancy


def found(code: DiscrepancyCode, sku: str | None = None) -> Discrepancy:
    return Discrepancy(code, "expected", "actual", Decimal(1), sku)


PRICE = found(DiscrepancyCode.PRICE_ABOVE_PO, "CHAIR")
IBAN = found(DiscrepancyCode.IBAN_MISMATCH)


def test_no_differences_is_pay() -> None:
    assert decide([]).proposal == Proposal.PAY


@pytest.mark.parametrize("code", DiscrepancyCode)
def test_each_code_alone(code) -> None:
    expected = Proposal.HOLD if code in BLOCKING else Proposal.CLARIFY
    assert decide([found(code)]).proposal == expected


@pytest.mark.parametrize("code", DiscrepancyCode)
def test_only_explainable_codes_can_be_explained(code) -> None:
    item = found(code)
    paid = decide([item], explained=[item]).proposal == Proposal.PAY
    assert paid == (code in EXPLAINABLE)


def test_an_explanation_counts_only_for_its_own_line() -> None:
    other = found(DiscrepancyCode.PRICE_ABOVE_PO, "TABLE")
    decision = decide([PRICE, other], explained=[PRICE])
    assert decision.proposal == Proposal.CLARIFY
    assert decision.reasons == ("PRICE_ABOVE_PO",)


def test_possible_fraud_wins_over_an_open_question() -> None:
    decision = decide([PRICE, IBAN])
    assert decision.proposal == Proposal.HOLD
    assert decision.reasons == ("IBAN_MISMATCH",)


def test_the_agent_can_stop_a_payment_with_its_word_alone() -> None:
    assert decide([], suspicious=True).proposal == Proposal.HOLD
    assert decide([PRICE], explained=[PRICE], suspicious=True).proposal == Proposal.HOLD


def test_an_incomplete_check_goes_to_a_person_and_keeps_the_fraud_signals() -> None:
    decision = decide([IBAN], failures=["NOT_ON_PAGE: iban"])
    assert decision.proposal == Proposal.NEEDS_REVIEW
    assert decision.reasons == ("NOT_ON_PAGE: iban", "IBAN_MISMATCH")
