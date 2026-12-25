"""Money is always Decimal. A float cannot store 0.1 exactly, so it is rejected, not converted."""

from decimal import ROUND_HALF_UP, Decimal
from typing import Annotated

from pydantic import BeforeValidator, Field


def _reject_float(value: object) -> object:
    if isinstance(value, float):
        raise ValueError("money must be a quoted string such as '24.50', not a float")
    return value


Money = Annotated[
    Decimal, BeforeValidator(_reject_float), Field(ge=0, max_digits=12, decimal_places=2)
]


def round_money(value: Decimal) -> Decimal:
    """Round to cents the way invoices do: half a cent goes up."""
    return value.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
