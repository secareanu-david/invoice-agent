"""Find the clauses that may answer a question, by meaning and by words.

There is no vector index: with a few dozen clauses PostgreSQL compares all of them at once.
"""

import asyncio
from datetime import date
from typing import Literal

import psycopg
from pgvector import Vector
from psycopg.rows import class_row
from pydantic import BaseModel

from invoice_agent.rag.embed import Embed

Mode = Literal["hybrid", "vector", "keyword"]

# The two scores cannot be compared, but the positions can. Each clause gets 1/(60 + position)
# from each ranking (Reciprocal Rank Fusion), so a clause that is good in both goes up.
# The words are joined with OR: a question rarely has only words that appear in the clause.
SEARCH = """
WITH allowed AS (
    SELECT * FROM doc_chunks WHERE supplier_id = %(supplier)s OR supplier_id IS NULL
), by_meaning AS (
    SELECT chunk_id,
        row_number() OVER (ORDER BY embedding <=> %(vector)s::vector, chunk_id) AS place
    FROM allowed WHERE %(mode)s <> 'keyword'
    ORDER BY place LIMIT 20
), by_words AS (
    SELECT chunk_id, row_number() OVER (ORDER BY ts_rank_cd(words, q) DESC, chunk_id) AS place
    FROM allowed,
        CAST(replace(plainto_tsquery('english', %(query)s)::text, '&', '|') AS tsquery) AS q
    WHERE words @@ q AND %(mode)s <> 'vector'
    ORDER BY place LIMIT 20
)
SELECT chunk_id, title, content, valid_from, valid_until
FROM by_meaning FULL JOIN by_words USING (chunk_id) JOIN allowed USING (chunk_id)
ORDER BY coalesce(1.0 / (60 + by_meaning.place), 0) + coalesce(1.0 / (60 + by_words.place), 0) DESC,
    chunk_id
LIMIT %(limit)s
"""


class Clause(BaseModel):
    chunk_id: str
    title: str
    content: str
    valid_from: date
    valid_until: date | None


async def search(
    conn: psycopg.AsyncConnection,
    embed: Embed,
    query: str,
    *,
    supplier_id: str | None,
    limit: int = 5,
    mode: Mode = "hybrid",
) -> list[Clause]:
    """Expired clauses are returned too, with their dates: "it expired" is also an answer."""
    [vector] = await asyncio.to_thread(embed, [query])
    async with conn.cursor(row_factory=class_row(Clause)) as cursor:
        await cursor.execute(
            SEARCH,
            {
                "supplier": supplier_id,
                "query": query,
                "vector": Vector(vector).to_text(),
                "mode": mode,
                "limit": limit,
            },
        )
        return await cursor.fetchall()
