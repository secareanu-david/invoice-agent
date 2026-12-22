"""Smoke tests: the database is reachable and has the pgvector extension available."""

import psycopg
import pytest

from invoice_agent.config import get_settings


@pytest.mark.asyncio
async def test_database_answers_and_offers_pgvector() -> None:
    url = get_settings().database_url.get_secret_value()
    async with await psycopg.AsyncConnection.connect(url) as conn:
        cur = await conn.execute(
            "SELECT count(*) FROM pg_available_extensions WHERE name = 'vector'"
        )
        row = await cur.fetchone()
    assert row == (1,)


def test_llm_settings_are_explicit() -> None:
    from invoice_agent.llm import chat_model

    extract = chat_model("extract", check_model=False)
    agent = chat_model("agent", check_model=False)
    assert extract.num_ctx == 8192 and extract.reasoning is False
    assert agent.num_ctx == 16384 and agent.reasoning is True
