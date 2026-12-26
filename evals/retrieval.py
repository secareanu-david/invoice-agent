"""How often does the contract search find the right clause? Run: uv run python evals/retrieval.py

Needs the database filled by `invoice-agent reset-data`. Writes evals/results/retrieval.json.
"""

import asyncio
import json
from datetime import date
from pathlib import Path
from typing import get_args

import psycopg
import yaml

from invoice_agent.config import get_settings
from invoice_agent.loop import selector_loop
from invoice_agent.rag.embed import load_embedder
from invoice_agent.rag.search import Mode, search

QUESTIONS = Path("data/retrieval_questions.yaml")
RESULTS = Path("evals/results/retrieval.json")


async def main() -> None:
    settings = get_settings()
    embed = load_embedder(settings.embed_model, settings.embed_cache)
    questions = yaml.safe_load(QUESTIONS.read_text(encoding="utf-8"))
    places: dict[str, list[int | None]] = {}
    async with await psycopg.AsyncConnection.connect(settings.reader_url) as conn:
        for mode in get_args(Mode):
            places[mode] = []
            for q in questions:
                found = await search(
                    conn, embed, q["question"], supplier_id=q["supplier"], limit=50, mode=mode
                )
                ids = [clause.chunk_id for clause in found]
                expected = q["expected"]
                places[mode].append(ids.index(expected) + 1 if expected in ids else None)

    def found_in_first(mode: str, k: int) -> int:
        return sum(place is not None and place <= k for place in places[mode])

    summary = {mode: {f"top_{k}": found_in_first(mode, k) for k in (1, 3, 5)} for mode in places}
    result = {
        "date": date.today().isoformat(),
        "embed_model": settings.embed_model,
        "questions": len(questions),
        "found": summary,
        "place_of_the_right_clause": [
            q | {mode: places[mode][i] for mode in places} for i, q in enumerate(questions)
        ],
    }
    RESULTS.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8", newline="\n")

    print("| Search | Right clause first | In the first 3 | In the first 5 |\n|---|---|---|---|")
    for mode, counts in summary.items():
        cells = " | ".join(f"{n}/{len(questions)}" for n in counts.values())
        print(f"| {mode} | {cells} |")


if __name__ == "__main__":
    asyncio.run(main(), loop_factory=selector_loop)
