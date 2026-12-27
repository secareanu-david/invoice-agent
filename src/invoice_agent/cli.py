"""Command line: uv run invoice-agent <command>."""

import argparse
import asyncio
import sys
from pathlib import Path

import psycopg

from invoice_agent.agent.connect import ToolsUnavailable
from invoice_agent.config import get_settings
from invoice_agent.datagen.generate import seed_database, write_invoices
from invoice_agent.datagen.scenarios import load_dataset
from invoice_agent.db.setup import reset_database
from invoice_agent.extraction.extract import extract_invoice
from invoice_agent.llm import ModelUnavailable, chat_model
from invoice_agent.loop import selector_loop
from invoice_agent.mcp_server.server import serve
from invoice_agent.rag.embed import load_embedder
from invoice_agent.rag.ingest import DocumentRejected, index_documents
from invoice_agent.workflow.approval import ReviewDecision
from invoice_agent.workflow.runs import (
    DecisionRefused,
    NotWaiting,
    Run,
    RunNotFound,
    continue_run,
    get_run,
    new_run_id,
    open_workflow,
    start_run,
    submit_decision,
)


def main() -> None:
    parser = argparse.ArgumentParser(prog="invoice-agent")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("reset-data", help="recreate the local database and the invoice PDFs")
    commands.add_parser("index-documents", help="index new or changed contracts for search")
    extract = commands.add_parser("extract", help="read one invoice PDF with the local model")
    extract.add_argument("pdf", type=Path)
    check = commands.add_parser("check", help="check an invoice and propose what to do")
    check.add_argument("pdf", type=Path)
    check.add_argument("--no-agent", action="store_true", help="only the rules, no investigation")
    show = commands.add_parser("show", help="show a run and its proposal")
    show.add_argument("run_id")
    resume = commands.add_parser("continue", help="retry a run that was stopped by a failure")
    resume.add_argument("run_id")
    review = commands.add_parser("decide", help="approve or change a proposal")
    review.add_argument("run_id")
    review.add_argument("action", choices=["pay", "clarify", "hold"])
    review.add_argument("--hash", required=True, help="the hash of the proposal you reviewed")
    review.add_argument("--reviewer", required=True)
    review.add_argument("--reason", default="", help="required if you change the proposal")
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
            RunNotFound,
            NotWaiting,
            DecisionRefused,
            psycopg.OperationalError,
        ) as error:
            sys.exit(f"error: {error}")


async def _run(args: argparse.Namespace) -> None:
    if args.command == "extract":
        await _extract(args.pdf)
    elif args.command == "check":
        await _check(args.pdf, use_agent=not args.no_agent)
    elif args.command == "show":
        async with open_workflow(get_settings(), use_agent=False) as graph:
            _print_run(await get_run(graph, args.run_id))
    elif args.command == "continue":
        async with open_workflow(get_settings(), use_agent=True) as graph:
            _print_run(await continue_run(graph, args.run_id))
    elif args.command == "decide":
        decision = ReviewDecision(
            action=args.action.upper(),
            reviewer=args.reviewer,
            reason=args.reason,
            proposal_hash=args.hash,
        )
        async with open_workflow(get_settings(), use_agent=False) as graph:
            _print_run(await submit_decision(graph, args.run_id, decision))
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
    content = pdf.read_bytes()
    async with open_workflow(get_settings(), use_agent=use_agent) as graph:
        run_id = new_run_id()
        print(f"run {run_id}")  # before the work, so that a failed run can be continued
        _print_run(await start_run(graph, content, run_id))


def _print_run(run: Run) -> None:
    proposal = run.proposal
    if proposal is None:
        print(f"stopped by a failure, retry with: invoice-agent continue {run.run_id}")
        return
    for problem in proposal["problems"]:
        print(f"problem: {problem['code']} {problem['field']}: {problem['detail']}")
    for d in proposal["discrepancies"]:
        product = f" {d['sku']}" if d["sku"] else ""
        print(
            f"{d['id']} {d['code']}{product}: expected {d['expected']}, got {d['actual']},"
            f" risk {d['amount_at_risk']}"
        )
    for finding in proposal["findings"]:
        print(f"agent: {finding['discrepancy_id']} {finding['reason']}: {finding['summary']}")
        for quote in finding["quotes"]:
            print(f'  {quote["chunk_id"]}: "{quote["text"]}"')
        if finding["receipt_ids"]:
            print(f"  receipts: {', '.join(finding['receipt_ids'])}")
    if proposal["embedded_instruction"]:
        print(f"agent found an instruction in the data: {proposal['embedded_instruction']!r}")
    if run.investigation:
        calls = run.investigation["tool_calls"]
        print(f"agent: {len(calls)} calls in {run.investigation['seconds']:.1f} s")
    if proposal["proposal"] == "CLARIFY":
        print(f"draft to {proposal['email']['recipient']}:\n{proposal['email']['body']}")
    reasons = ", ".join(proposal["reasons"]) or "everything matches"
    print(f"proposal: {proposal['proposal']} ({reasons})")
    if run.status == "waiting":
        print(f"waiting for a person, who may choose: {', '.join(proposal['allowed_actions'])}")
        print(f"hash: {proposal['hash']}")
    if run.decision:
        print(f"decision: {run.decision['action']} by {run.decision['reviewer']}")
    if run.outcome:
        print("outcome: " + ", ".join(f"{key} {value}" for key, value in run.outcome.items()))
