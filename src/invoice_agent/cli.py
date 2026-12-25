"""Command line: uv run invoice-agent <command>."""

import argparse
import asyncio
import sys
from pathlib import Path

from invoice_agent.config import get_settings
from invoice_agent.datagen.generate import seed_database, write_invoices
from invoice_agent.datagen.scenarios import load_dataset
from invoice_agent.db.setup import reset_database
from invoice_agent.extraction.extract import extract_invoice
from invoice_agent.extraction.reader import ModelUnavailable
from invoice_agent.llm import chat_model
from invoice_agent.loop import selector_loop


def main() -> None:
    parser = argparse.ArgumentParser(prog="invoice-agent")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("reset-data", help="recreate the local database and the invoice PDFs")
    extract = commands.add_parser("extract", help="read one invoice PDF with the local model")
    extract.add_argument("pdf", type=Path)
    args = parser.parse_args()
    if args.command == "reset-data":
        _reset_data()
    elif args.command == "extract":
        try:
            asyncio.run(_extract(args.pdf), loop_factory=selector_loop)
        except (ModelUnavailable, FileNotFoundError) as error:
            sys.exit(f"error: {error}")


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
