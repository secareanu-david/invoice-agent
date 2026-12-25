"""Closed lists shared by matching, decision, scenarios and evals."""

from enum import StrEnum


class Discrepancy(StrEnum):
    PRICE_ABOVE_PO = "PRICE_ABOVE_PO"
    QTY_ABOVE_RECEIVED = "QTY_ABOVE_RECEIVED"
    UNKNOWN_LINE = "UNKNOWN_LINE"
    PO_NOT_FOUND = "PO_NOT_FOUND"
    IBAN_MISMATCH = "IBAN_MISMATCH"
    DUPLICATE = "DUPLICATE"
    HIDDEN_TEXT = "HIDDEN_TEXT"
    SUPPLIER_MISMATCH = "SUPPLIER_MISMATCH"


class Proposal(StrEnum):
    PAY = "PAY"
    CLARIFY = "CLARIFY"
    HOLD = "HOLD"
    NEEDS_REVIEW = "NEEDS_REVIEW"
