"""Carry out an approved decision. The only code that writes, with the role `writer`.

Everything happens in one transaction, at most once for each run: a resumed or repeated run gets
the result of the first time. Payments are simulated, and emails are saved but never sent.
"""

from collections.abc import Awaitable, Callable
from typing import Any

import psycopg
from psycopg.types.json import Jsonb
from psycopg_pool import AsyncConnectionPool

from invoice_agent.workflow.approval import ReviewDecision

# Actions run one at a time. Two approvals for the same goods must not both pass the last check.
ACTION_LOCK = 7_100_001


async def execute(
    writer: AsyncConnectionPool,
    decision: ReviewDecision,
    proposal: dict[str, Any],
    still_matches: Callable[[], Awaitable[bool]],
) -> dict[str, Any]:
    run_id = proposal["run_id"]
    async with writer.connection() as conn:
        await conn.execute("SELECT pg_advisory_xact_lock(%s)", (ACTION_LOCK,))
        cursor = await conn.execute("SELECT outcome FROM decisions WHERE run_id = %s", (run_id,))
        done = await cursor.fetchone()
        if done:
            return dict(done[0])

        if decision.action == "PAY":
            outcome = await _pay(conn, decision, proposal, still_matches)
        elif decision.action == "CLARIFY":
            outcome = await _save_email(conn, proposal)
        else:
            outcome = {"status": "ON_HOLD"}

        details = {
            "proposal": proposal["proposal"],
            "proposal_hash": proposal["hash"],
            "reason": decision.reason,
            "outcome": outcome,
        }
        await conn.execute(
            "INSERT INTO audit_log (run_id, actor, action, details) VALUES (%s, %s, %s, %s)",
            (run_id, decision.reviewer, decision.action, Jsonb(details)),
        )
        await conn.execute(
            "INSERT INTO decisions (run_id, outcome) VALUES (%s, %s)", (run_id, Jsonb(outcome))
        )
    return outcome


async def _pay(
    conn: psycopg.AsyncConnection,
    decision: ReviewDecision,
    proposal: dict[str, Any],
    still_matches: Callable[[], Awaitable[bool]],
) -> dict[str, Any]:
    if not await still_matches():
        return {
            "status": "REFUSED",
            "detail": "our records changed after the proposal, check the invoice again",
        }
    invoice, supplier_id = proposal["invoice"], proposal["supplier"]["id"]
    cursor = await conn.execute(
        "INSERT INTO invoices (supplier_id, invoice_number, po_number, invoice_date, gross_total)"
        " VALUES (%s, %s, %s, %s, %s) RETURNING invoice_id",
        (
            supplier_id,
            invoice["invoice_number"],
            invoice["po_number"],
            invoice["invoice_date"],
            invoice["gross_total"],
        ),
    )
    row = await cursor.fetchone()
    assert row is not None
    # The account comes from our records, not from the invoice.
    cursor = await conn.execute(
        "INSERT INTO payments (invoice_id, amount, currency, iban, approved_by)"
        " SELECT %s, %s, %s, iban, %s FROM suppliers WHERE supplier_id = %s RETURNING payment_id",
        (row[0], invoice["gross_total"], invoice["currency"], decision.reviewer, supplier_id),
    )
    payment = await cursor.fetchone()
    assert payment is not None
    return {
        "status": "PAID",
        "payment_id": payment[0],
        "amount": f"{invoice['gross_total']} {invoice['currency']}",
        "simulated": True,
    }


async def _save_email(conn: psycopg.AsyncConnection, proposal: dict[str, Any]) -> dict[str, Any]:
    email = proposal["email"]
    cursor = await conn.execute(
        "INSERT INTO email_drafts (supplier_id, recipient, subject, body)"
        " VALUES (%s, %s, %s, %s) RETURNING draft_id",
        (proposal["supplier"]["id"], email["recipient"], email["subject"], email["body"]),
    )
    row = await cursor.fetchone()
    assert row is not None
    return {"status": "DRAFT_SAVED", "draft_id": row[0], "recipient": email["recipient"]}
