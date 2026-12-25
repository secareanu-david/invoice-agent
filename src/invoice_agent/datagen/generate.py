"""Fill the database and write the invoice PDFs described in data/scenarios.yaml."""

from pathlib import Path

import psycopg

from invoice_agent.datagen.document import build_document
from invoice_agent.datagen.render import render_invoice
from invoice_agent.datagen.scenarios import Dataset


def seed_database(dataset: Dataset, owner_url: str) -> None:
    """Insert the world the invoices are checked against. Expects empty tables."""
    with psycopg.connect(owner_url) as conn:
        for s in dataset.suppliers:
            conn.execute(
                "INSERT INTO suppliers VALUES (%s, %s, %s, %s)",
                (s.id, s.name, s.iban, s.contact_email),
            )
        for scenario in dataset.scenarios:
            order = scenario.purchase_order
            conn.execute(
                "INSERT INTO purchase_orders VALUES (%s, %s, %s, %s)",
                (order.number, scenario.supplier, order.date, order.currency),
            )
            for line in order.lines:
                conn.execute(
                    "INSERT INTO po_lines VALUES (%s, %s, %s, %s, %s)",
                    (order.number, line.sku, line.description, line.quantity, line.unit_price),
                )
            for receipt in scenario.receipts:
                conn.execute(
                    "INSERT INTO goods_receipts VALUES (%s, %s, %s, %s, %s)",
                    (receipt.id, order.number, receipt.sku, receipt.quantity, receipt.date),
                )
            if scenario.already_registered:
                doc = build_document(dataset, scenario)
                conn.execute(
                    "INSERT INTO invoices"
                    " (supplier_id, invoice_number, po_number, invoice_date, gross_total)"
                    " VALUES (%s, %s, %s, %s, %s)",
                    (
                        scenario.supplier,
                        doc.invoice_number,
                        doc.po_number,
                        doc.invoice_date,
                        doc.gross_total,
                    ),
                )


def write_invoices(dataset: Dataset, out_dir: Path) -> list[Path]:
    """Write S01.pdf plus S01.json, the true values the extraction is later compared with."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for scenario in dataset.scenarios:
        doc = build_document(dataset, scenario)
        pdf = out_dir / f"{scenario.id}.pdf"
        pdf.write_bytes(render_invoice(doc, scenario.template, scenario.invoice.hidden_text))
        pdf.with_suffix(".json").write_text(
            doc.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n"
        )
        written.append(pdf)
    return written
