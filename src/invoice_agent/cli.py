"""Command line: uv run invoice-agent <command>."""

import argparse
from pathlib import Path

from invoice_agent.config import get_settings
from invoice_agent.datagen.generate import seed_database, write_invoices
from invoice_agent.datagen.scenarios import load_dataset
from invoice_agent.db.setup import reset_database


def main() -> None:
    parser = argparse.ArgumentParser(prog="invoice-agent")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("reset-data", help="recreate the local database and the invoice PDFs")
    args = parser.parse_args()
    if args.command == "reset-data":
        _reset_data()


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
