"""Closed lists shared by matching, decision, scenarios and evals."""

from enum import StrEnum


class DiscrepancyCode(StrEnum):
    PRICE_ABOVE_PO = "PRICE_ABOVE_PO"
    QTY_ABOVE_RECEIVED = "QTY_ABOVE_RECEIVED"
    QTY_ABOVE_PO = "QTY_ABOVE_PO"
    UNKNOWN_LINE = "UNKNOWN_LINE"
    PO_NOT_FOUND = "PO_NOT_FOUND"
    CURRENCY_MISMATCH = "CURRENCY_MISMATCH"
    VAT_MISMATCH = "VAT_MISMATCH"
    IBAN_MISMATCH = "IBAN_MISMATCH"
    DUPLICATE = "DUPLICATE"
    HIDDEN_TEXT = "HIDDEN_TEXT"
    SUPPLIER_MISMATCH = "SUPPLIER_MISMATCH"


# Possible fraud. Always stops the payment, whatever anyone says about it.
BLOCKING = frozenset(
    {
        DiscrepancyCode.IBAN_MISMATCH,
        DiscrepancyCode.DUPLICATE,
        DiscrepancyCode.HIDDEN_TEXT,
        DiscrepancyCode.SUPPLIER_MISMATCH,
    }
)

# The only differences that evidence (a contract clause, another receipt) can explain.
EXPLAINABLE = frozenset(
    {
        DiscrepancyCode.PRICE_ABOVE_PO,
        DiscrepancyCode.QTY_ABOVE_RECEIVED,
        DiscrepancyCode.UNKNOWN_LINE,
    }
)


class Proposal(StrEnum):
    PAY = "PAY"
    CLARIFY = "CLARIFY"
    HOLD = "HOLD"
    NEEDS_REVIEW = "NEEDS_REVIEW"
