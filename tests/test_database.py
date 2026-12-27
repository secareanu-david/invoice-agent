"""The database enforces the safety rules by itself, even if our code or the agent is wrong."""

import psycopg
import pytest
from psycopg.errors import InsufficientPrivilege, UniqueViolation

from invoice_agent.db.setup import reset_database

TABLES = ["suppliers", "purchase_orders", "po_lines", "goods_receipts", "invoices"]
NEW_INVOICE = (
    "INSERT INTO invoices (supplier_id, invoice_number, invoice_date, gross_total)"
    " VALUES ('SUP-3', %s, '2026-12-01', 10) RETURNING invoice_id"
)
PAY = (
    "INSERT INTO payments (invoice_id, amount, currency, iban, approved_by)"
    " VALUES (%s, 10, 'EUR', 'X', 'test')"
)


@pytest.mark.parametrize("table", TABLES)
def test_reader_can_read_but_not_change_anything(seeded, table: str) -> None:
    conn = seeded("reader")
    assert conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0] > 0
    column = conn.execute(f"SELECT * FROM {table} LIMIT 0").description[-1].name
    for statement in (
        f"INSERT INTO {table} DEFAULT VALUES",
        f"UPDATE {table} SET {column} = {column}",
        f"DELETE FROM {table}",
        f"TRUNCATE {table}",
        f"DROP TABLE {table}",
    ):
        with pytest.raises(InsufficientPrivilege):
            conn.execute(statement)


def test_reader_cannot_see_results(seeded) -> None:
    for table in ("payments", "email_drafts", "audit_log"):
        with pytest.raises(InsufficientPrivilege):
            seeded("reader").execute(f"SELECT * FROM {table}")


def test_writer_cannot_change_a_supplier_iban_or_rewrite_the_audit_log(seeded) -> None:
    conn = seeded("writer")
    conn.execute("INSERT INTO audit_log (run_id, actor, action) VALUES ('r1', 'test', 'pay')")
    for statement in ("UPDATE suppliers SET iban = 'X'", "DELETE FROM audit_log"):
        with pytest.raises(InsufficientPrivilege):
            conn.execute(statement)


def test_the_same_invoice_cannot_be_paid_twice(seeded) -> None:
    conn = seeded("writer")
    invoice_id = conn.execute(NEW_INVOICE, ("B-9000",)).fetchone()[0]
    conn.execute(PAY, (invoice_id,))
    with pytest.raises(UniqueViolation):
        conn.execute(PAY, (invoice_id,))


@pytest.mark.parametrize("number", ["B-7710", "b 7710", "B/7710"])
def test_a_rewritten_invoice_number_is_still_the_same_invoice(seeded, number: str) -> None:
    with pytest.raises(UniqueViolation):
        seeded("writer").execute(NEW_INVOICE, (number,))


def test_reset_refuses_a_remote_database() -> None:
    with pytest.raises(RuntimeError, match="only runs locally"):
        reset_database(
            "postgresql://owner@db.example.com/prod", reader_password="x", writer_password="x"
        )


def test_seeding_twice_gives_the_same_data(refill, seeded) -> None:
    def snapshot(conn: psycopg.Connection) -> list:
        return [conn.execute(f"SELECT * FROM {t} ORDER BY 1, 2").fetchall() for t in TABLES]

    before = snapshot(seeded("owner"))
    refill()
    assert snapshot(seeded("owner")) == before
