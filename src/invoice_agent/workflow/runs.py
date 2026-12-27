"""Start a run, look at it, and answer it. The CLI and later the API use only these functions."""

import uuid
from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass
from typing import Any, Literal

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.types import Command
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from invoice_agent.agent.connect import open_investigator
from invoice_agent.config import Settings
from invoice_agent.llm import chat_model
from invoice_agent.matching.match import Limits
from invoice_agent.workflow.approval import ReviewDecision
from invoice_agent.workflow.graph import Graph, Services, build_graph


class RunNotFound(Exception):
    pass


class NotWaiting(Exception):
    """The run is not waiting for a person: it is still working, or already decided."""


class DecisionRefused(Exception):
    """The decision was not accepted. The run still waits for a valid one."""


@dataclass(frozen=True)
class Run:
    run_id: str
    status: Literal["waiting", "done", "interrupted"]  # interrupted: stopped by a failure
    proposal: dict[str, Any] | None
    decision: dict[str, Any] | None
    outcome: dict[str, Any] | None
    investigation: dict[str, Any] | None


async def start_run(graph: Graph, pdf: bytes, run_id: str | None = None) -> Run:
    run_id = run_id or new_run_id()
    # "sync": the state is saved before the next node starts, so a crash loses at most one node.
    await graph.ainvoke({"run_id": run_id, "pdf": pdf}, _config(run_id), durability="sync")
    return await get_run(graph, run_id)


async def continue_run(graph: Graph, run_id: str) -> Run:
    """Try again from the node that failed, for example after the model server was down."""
    if (await get_run(graph, run_id)).status == "interrupted":
        await graph.ainvoke(None, _config(run_id), durability="sync")
    return await get_run(graph, run_id)


async def submit_decision(graph: Graph, run_id: str, decision: ReviewDecision) -> Run:
    if (await get_run(graph, run_id)).status != "waiting":
        raise NotWaiting(f"run {run_id} is not waiting for a decision")
    answer = Command[Any](resume=decision.model_dump(mode="json"))
    await graph.ainvoke(answer, _config(run_id), durability="sync")
    state = await graph.aget_state(_config(run_id))
    if state.interrupts:
        raise DecisionRefused(state.interrupts[0].value["error"])
    return await get_run(graph, run_id)


async def get_run(graph: Graph, run_id: str) -> Run:
    state = await graph.aget_state(_config(run_id))
    if not state.values:
        raise RunNotFound(f"there is no run {run_id}")
    status: Literal["waiting", "done", "interrupted"] = "interrupted"
    if state.interrupts:
        status = "waiting"
    elif not state.next:
        status = "done"
    values = state.values
    return Run(
        run_id=run_id,
        status=status,
        proposal=values.get("proposal"),
        decision=values.get("decision"),
        outcome=values.get("outcome"),
        investigation=values.get("investigation"),
    )


def new_run_id() -> str:
    return uuid.uuid4().hex


def _config(run_id: str) -> RunnableConfig:
    return {"configurable": {"thread_id": run_id}}


def checkpointer(pool: AsyncConnectionPool[Any]) -> AsyncPostgresSaver:
    # Only basic types may be read back: a changed row must not be able to create other objects.
    return AsyncPostgresSaver(pool, serde=JsonPlusSerializer(allowed_msgpack_modules=None))


@asynccontextmanager
async def open_workflow(settings: Settings, *, use_agent: bool) -> AsyncIterator[Graph]:
    async with AsyncExitStack() as stack:

        async def pool(url: str, **kwargs: Any) -> AsyncConnectionPool[Any]:
            return await stack.enter_async_context(
                AsyncConnectionPool(
                    url, min_size=1, max_size=4, timeout=5, open=False, kwargs=kwargs
                )
            )

        saver = checkpointer(
            await pool(
                settings.writer_url, autocommit=True, prepare_threshold=0, row_factory=dict_row
            )
        )
        services = Services(
            model=chat_model("extract", check_model=False),
            reader=await pool(settings.reader_url),
            writer=await pool(settings.writer_url),
            limits=Limits(settings.price_tolerance, settings.vat_rate),
            investigate=await stack.enter_async_context(open_investigator(settings))
            if use_agent
            else None,
        )
        yield build_graph(services, saver)
