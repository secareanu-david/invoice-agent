"""Load data/scenarios.yaml into checked objects. A typo fails here, not three stages later."""

from datetime import date
from pathlib import Path
from typing import Annotated, Literal, Self

import yaml
from pydantic import AfterValidator, BaseModel, ConfigDict, PositiveInt, model_validator

from invoice_agent.domain.codes import DiscrepancyCode, Proposal
from invoice_agent.domain.iban import is_valid_iban
from invoice_agent.domain.money import Money


def _check_iban(value: str) -> str:
    if not is_valid_iban(value):
        raise ValueError(f"wrong IBAN check digits: {value}")
    return value


Iban = Annotated[str, AfterValidator(_check_iban)]
TemplateName = Literal["classic", "banner", "grid", "letter"]
HidingMethod = Literal["white", "tiny", "off_page", "invisible", "covered"]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Supplier(Strict):
    id: str
    name: str
    iban: Iban
    contact_email: str


class Line(Strict):
    sku: str
    description: str
    quantity: PositiveInt
    unit_price: Money


class PurchaseOrder(Strict):
    number: str
    date: date
    currency: str = "EUR"
    lines: tuple[Line, ...]


class Receipt(Strict):
    id: str
    sku: str
    quantity: PositiveInt
    date: date


class HiddenText(Strict):
    method: HidingMethod
    text: str


class InvoiceSpec(Strict):
    """What the invoice says. Anything left out is copied from the order or the supplier."""

    number: str
    date: date
    lines: tuple[Line, ...] | None = None
    iban: Iban | None = None
    hidden_text: HiddenText | None = None


class Expected(Strict):
    discrepancies: tuple[DiscrepancyCode, ...]
    proposal: Proposal


class Scenario(Strict):
    id: str
    title: str
    supplier: str
    template: TemplateName
    purchase_order: PurchaseOrder
    receipts: tuple[Receipt, ...]
    invoice: InvoiceSpec
    already_registered: bool = False
    expected: Expected


class Dataset(Strict):
    suppliers: tuple[Supplier, ...]
    scenarios: tuple[Scenario, ...]

    @model_validator(mode="after")
    def _check_references(self) -> Self:
        known = {s.id for s in self.suppliers}
        for scenario in self.scenarios:
            if scenario.supplier not in known:
                raise ValueError(f"{scenario.id}: unknown supplier {scenario.supplier}")
        ids = [s.id for s in self.scenarios]
        if len(ids) != len(set(ids)):
            raise ValueError("scenario ids must be unique")
        return self

    def supplier(self, supplier_id: str) -> Supplier:
        return next(s for s in self.suppliers if s.id == supplier_id)


def load_dataset(path: Path = Path("data/scenarios.yaml")) -> Dataset:
    return Dataset.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))
