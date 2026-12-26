"""Command line: uv run invoice-agent <command>."""

import argparse
import asyncio
import sys
from pathlib import Path

import psycopg

from invoice_agent.agent.connect import ToolsUnavailable, open_investigator
from invoice_agent.agent.investigator import Investigation
from invoice_agent.config import get_settings
from invoice_agent.datagen.generate import seed_database, write_invoices
from invoice_agent.datagen.scenarios import load_dataset
from invoice_agent.db.setup import reset_database
from invoice_agent.extraction.extract import extract_invoice
from invoice_agent.llm import ModelUnavailable, chat_model
from invoice_agent.loop import selector_loop
from invoice_agent.matching.match import Limits
from invoice_agent.mcp_server.server import serve
from invoice_agent.rag.embed import load_embedder
from invoice_agent.rag.ingest import DocumentRejected, index_documents
from invoice_agent.workflow.check import check_invoice


def main() -> None:
    parser = argparse.ArgumentParser(prog="invoice-agent")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("reset-data", help="recreate the local database and the invoice PDFs")
    commands.add_parser("index-documents", help="index new or changed contracts for search")
    extract = commands.add_parser("extract", help="read one invoice PDF with the local model")
    extract.add_argument("pdf", type=Path)
    check = commands.add_parser("check", help="read, match, investigate and decide")
    check.add_argument("pdf", type=Path)
    check.add_argument("--no-agent", action="store_true", help="only the rules, no investigation")
    commands.add_parser("serve-mcp", help="serve purchasing data to the agent, read-only")
    args = parser.parse_args()
    if args.command in ("reset-data", "index-documents"):
        try:
            if args.command == "reset-data":
                _reset_data()
            _index_documents()
        except (DocumentRejected, psycopg.OperationalError) as error:
            sys.exit(f"error: {error}")
    else:
        try:
            asyncio.run(_run(args), loop_factory=selector_loop)
        except KeyboardInterrupt:
            pass
        except (
            ModelUnavailable,
            ToolsUnavailable,
            FileNotFoundError,
            psycopg.OperationalError,
        ) as error:
            sys.exit(f"error: {error}")


async def _run(args: argparse.Namespace) -> None:
    if args.command == "extract":
        await _extract(args.pdf)
    elif args.command == "check":
        await _check(args.pdf, use_agent=not args.no_agent)
    else:
        settings = get_settings()
        await serve(settings.reader_url, settings.mcp_token.get_secret_value(), settings.mcp_port)


def _reset_data() -> None:
    settings = get_settings()
    owner_url = settings.database_url.get_secret_value()
    dataset = load_dataset()
    reset_database(
        owner_url,
        reader_password=settings.reader_password.get_secret_value(),
        writer_password=settings.writer_password.get_secret_value(),
    )
    seed_database(dataset, owner_url)
    for pdf in write_invoices(dataset, Path("data/generated")):
        print(pdf)


def _index_documents() -> None:
    settings = get_settings()
    embed = load_embedder(settings.embed_model, settings.embed_cache)
    with psycopg.connect(settings.database_url.get_secret_value()) as conn:
        indexed = index_documents(conn, Path("data/contracts"), embed)
    print(f"indexed documents: {', '.join(indexed) or 'nothing changed'}")


async def _extract(pdf: Path) -> None:
    result = await extract_invoice(pdf.read_bytes(), chat_model("extract", check_model=False))
    print(result.invoice.model_dump_json(indent=2) if result.invoice else "no invoice")
    for problem in result.problems:
        print(f"problem: {problem.code} {problem.field}: {problem.detail}")
    if result.hidden_words:
        reasons = sorted({word.reason.value for word in result.hidden_words})
        text = " ".join(word.text for word in result.hidden_words)
        print(f"hidden text ({', '.join(reasons)}): {text}")
    print(f"tokens: {result.input_tokens} in, {result.output_tokens} out, {result.seconds:.1f} s")


async def _check(pdf: Path, *, use_agent: bool) -> None:
    settings = get_settings()
    limits = Limits(settings.price_tolerance, settings.vat_rate)
    model = chat_model("extract", check_model=False)
    async with await psycopg.AsyncConnection.connect(settings.reader_url) as conn:
        if use_agent:
            async with open_investigator(settings) as investigate:
                result = await check_invoice(pdf.read_bytes(), model, conn, limits, investigate)
        else:
            result = await check_invoice(pdf.read_bytes(), model, conn, limits)
    for d in result.discrepancies:
        product = f" {d.sku}" if d.sku else ""
        print(f"{d.code}{product}: expected {d.expected}, got {d.actual}, risk {d.amount_at_risk}")
    if result.investigation:
        _print_investigation(result.investigation)
    reasons = ", ".join(result.decision.reasons) or "everything matches"
    print(f"{result.decision.proposal} ({reasons})")


def _print_investigation(investigation: Investigation) -> None:
    for finding in investigation.findings:
        print(f"agent: {finding.discrepancy_id} {finding.reason}: {finding.summary}")
        for quote in finding.quotes:
            print(f'  {quote.chunk_id}: "{quote.text}"')
        if finding.receipt_ids:
            print(f"  receipts: {', '.join(finding.receipt_ids)}")
    if investigation.instruction:
        print(f"agent found an instruction in the data: {investigation.instruction!r}")
    if investigation.email:
        print(f"draft to {investigation.email.recipient}: {investigation.email.subject}")
        print(investigation.email.body)
    print(
        f"agent used {len(investigation.tool_calls)} calls, {investigation.attempts} attempt(s),"
        f" {investigation.seconds:.1f} s: {', '.join(investigation.tool_calls)}"
    )
