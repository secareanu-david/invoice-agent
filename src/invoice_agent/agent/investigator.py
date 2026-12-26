"""The agent: a loop in which the model chooses the next search until it can answer.

It has only read-only tools and a limited number of steps. Whatever goes wrong, the result is a
failure for a person to look at, never a guess.
"""

import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass
from typing import Any

import httpx
from langchain.agents import create_agent
from langchain.agents.middleware import (
    AgentMiddleware,
    ModelCallLimitMiddleware,
    ToolCallLimitMiddleware,
)
from langchain.agents.middleware.model_call_limit import ModelCallLimitExceededError
from langchain.agents.middleware.tool_call_limit import ToolCallLimitExceededError
from langchain.agents.structured_output import ToolStrategy
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, ToolMessage
from langchain_core.tools import BaseTool
from langchain_ollama import ChatOllama
from langgraph.types import Command
from ollama import ResponseError
from psycopg_pool import AsyncConnectionPool

from invoice_agent.agent.evidence import Verification, verify
from invoice_agent.agent.findings import Finding, InvestigationResult
from invoice_agent.agent.prompts import (
    INVESTIGATOR_PROMPT,
    NO_ANSWER,
    case_message,
    retry_message,
)
from invoice_agent.domain.invoice import Invoice
from invoice_agent.domain.records import Records
from invoice_agent.llm import ModelUnavailable
from invoice_agent.matching.match import Discrepancy

MODEL_CALLS = 10
TOOL_CALLS = 16


@dataclass(frozen=True)
class EmailDraft:
    recipient: str  # from our records: a fraudster also prints a false address on the invoice
    subject: str
    body: str


@dataclass(frozen=True)
class Investigation:
    findings: tuple[Finding, ...] = ()
    explained: tuple[Discrepancy, ...] = ()  # verified by code
    failures: tuple[str, ...] = ()
    instruction: str | None = None  # text in the data that tried to steer the agent
    email: EmailDraft | None = None
    attempts: int = 0
    tool_calls: tuple[str, ...] = ()
    input_tokens: int = 0
    output_tokens: int = 0
    seconds: float = 0.0


Investigate = Callable[[Invoice, Records, Sequence[Discrepancy]], Awaitable[Investigation]]


class NoRepeatedCalls(AgentMiddleware):
    """A small model sometimes repeats the same search. Point it to the result it already has."""

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        call = request.tool_call
        messages = request.state["messages"]
        answered = {
            m.tool_call_id for m in messages if isinstance(m, ToolMessage) and m.status == "success"
        }
        for message in messages:
            for earlier in message.tool_calls if isinstance(message, AIMessage) else ():
                same = earlier["name"] == call["name"] and earlier["args"] == call["args"]
                if same and earlier["id"] in answered:
                    return ToolMessage(
                        "You already made this call. Its result is above. Search for something "
                        "else, or call InvestigationResult.",
                        tool_call_id=call["id"],
                        name=call["name"],
                    )
        return await handler(request)


async def investigate(
    invoice: Invoice,
    records: Records,
    discrepancies: Sequence[Discrepancy],
    *,
    model: ChatOllama,
    tools: Sequence[BaseTool],
    pool: AsyncConnectionPool,
) -> Investigation:
    start = time.monotonic()
    cases = {f"D{number}": d for number, d in enumerate(discrepancies, start=1)}
    supplier_id = records.supplier.supplier_id if records.supplier else None
    middleware: list[AgentMiddleware[Any, Any, Any]] = [
        # "error", because the default ends quietly, without an answer.
        ModelCallLimitMiddleware(run_limit=MODEL_CALLS, exit_behavior="error"),
        ToolCallLimitMiddleware(run_limit=TOOL_CALLS, exit_behavior="error"),
        NoRepeatedCalls(),
    ]
    agent = create_agent(
        model,
        list(tools),
        system_prompt=INVESTIGATOR_PROMPT,
        response_format=ToolStrategy(InvestigationResult),
        middleware=middleware,
    )
    messages: list[AnyMessage] = [HumanMessage(case_message(invoice, supplier_id, cases))]
    result: InvestigationResult | None = None
    checked = Verification((), ())
    failures: tuple[str, ...] = ()
    instruction: str | None = None
    attempts = 0

    for attempt in (1, 2):
        attempts = attempt
        # Streaming keeps the messages of a run that is stopped by a limit.
        answer: object = None
        try:
            state: dict[str, Any]
            async for state in agent.astream({"messages": list(messages)}, stream_mode="values"):
                messages = state["messages"]
                answer = state.get("structured_response")
        except (ModelCallLimitExceededError, ToolCallLimitExceededError):
            failures = ("AGENT_LIMIT_REACHED",)
            break
        except (ConnectionError, httpx.HTTPError, ResponseError) as error:
            raise ModelUnavailable(f"the local model did not answer: {error}") from error
        if not isinstance(answer, InvestigationResult):
            failures = ("AGENT_GAVE_NO_ANSWER",)
            messages = [*messages, HumanMessage(NO_ANSWER)]
            continue
        result = answer
        instruction = instruction or result.embedded_instruction  # a retry cannot take it back
        # Taken only now: a connection must not wait while the model thinks.
        async with pool.connection() as conn:
            checked = await verify(conn, invoice, records, cases, result)
        failures = tuple(f"EVIDENCE_REJECTED {error}" for error in checked.errors)
        if not failures:
            break
        # Only add to the conversation. The model must see what it said and why it was refused.
        messages = [*messages, HumanMessage(retry_message(checked.errors))]

    replies = [m for m in messages if isinstance(m, AIMessage)]
    usage = [m.usage_metadata for m in replies if m.usage_metadata]
    return Investigation(
        findings=tuple(result.findings) if result else (),
        explained=checked.explained if not failures else (),
        failures=failures,
        instruction=instruction,
        email=_email(invoice, records, result),
        attempts=attempts,
        tool_calls=tuple(c["name"] for m in replies for c in m.tool_calls),
        input_tokens=sum(u["input_tokens"] for u in usage),
        output_tokens=sum(u["output_tokens"] for u in usage),
        seconds=time.monotonic() - start,
    )


def _email(
    invoice: Invoice, records: Records, result: InvestigationResult | None
) -> EmailDraft | None:
    if result is None or not result.email_body or records.supplier is None:
        return None
    return EmailDraft(
        recipient=records.supplier.contact_email,
        subject=f"Question about invoice {' '.join(invoice.invoice_number.split())}",
        body=result.email_body.strip(),
    )
