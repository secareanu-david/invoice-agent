"""The whole step: PDF in, checked invoice out."""

import time
from dataclasses import dataclass

from langchain_ollama import ChatOllama

from invoice_agent.domain.invoice import Invoice
from invoice_agent.extraction.document import HiddenWord, UnreadableDocument, read_document
from invoice_agent.extraction.reader import read_pages
from invoice_agent.extraction.validate import Problem, ProblemCode, find_problems, to_invoice


@dataclass(frozen=True)
class Extraction:
    invoice: Invoice | None
    problems: tuple[Problem, ...]  # not empty: a person must review it
    hidden_words: tuple[HiddenWord, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


async def extract_invoice(pdf: bytes, model: ChatOllama) -> Extraction:
    """Problems with the document are returned. A broken model server raises ModelUnavailable."""
    started = time.perf_counter()
    try:
        document = read_document(pdf)
    except UnreadableDocument as error:
        problem = Problem(code=ProblemCode.UNREADABLE_DOCUMENT, field="document", detail=str(error))
        return Extraction(invoice=None, problems=(problem,))

    reading = await read_pages(document.page_images, model)
    invoice: Invoice | None = None
    problems: tuple[Problem, ...]
    if reading.raw is None:
        detail = "answer cut off" if reading.cut_off else "answer does not match the schema"
        problems = (Problem(code=ProblemCode.UNUSABLE_ANSWER, field="document", detail=detail),)
    else:
        converted = to_invoice(reading.raw)
        if isinstance(converted, Problem):
            problems = (converted,)
        else:
            invoice = converted
            problems = find_problems(invoice, document.visible_text)
    return Extraction(
        invoice=invoice,
        problems=problems,
        hidden_words=document.hidden_words,
        input_tokens=reading.input_tokens,
        output_tokens=reading.output_tokens,
        seconds=time.perf_counter() - started,
    )
