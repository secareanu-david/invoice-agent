"""Split the approved documents into clauses and store them with their vectors.

A contract can justify a payment, so a planted or edited file is as dangerous as a fake invoice.
Only files listed in manifest.json with the same hash are accepted.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import psycopg
import yaml
from pgvector import Vector
from pydantic import BaseModel, ConfigDict

from invoice_agent.rag.embed import Embed

CLAUSE = re.compile(r"(\d+)\. \S")


class DocumentRejected(Exception):
    """A document that nobody approved, or that cannot be read. Nothing is indexed."""


class Header(BaseModel):
    model_config = ConfigDict(extra="forbid")

    supplier_id: str | None
    title: str
    valid_from: date
    valid_until: date | None


@dataclass(frozen=True)
class Document:
    source: str
    sha256: str
    header: Header
    clauses: dict[str, str]  # chunk_id -> exact text


def read_documents(folder: Path) -> list[Document]:
    approved: dict[str, str] = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    found = {path.name: path for path in folder.iterdir() if path.name != "manifest.json"}
    if unlisted := sorted(found.keys() - approved.keys()):
        raise DocumentRejected(f"not in manifest.json: {', '.join(unlisted)}")
    if missing := sorted(approved.keys() - found.keys()):
        raise DocumentRejected(f"listed in manifest.json but missing: {', '.join(missing)}")

    documents = []
    for name, expected in sorted(approved.items()):
        raw = found[name].read_bytes()  # hash and parse the same bytes
        actual = hashlib.sha256(raw).hexdigest()
        if actual != expected:
            raise DocumentRejected(f"{name} changed after approval, its hash is now {actual}")
        documents.append(_parse(found[name].stem, actual, raw.decode("utf-8")))
    return documents


def _parse(source: str, sha256: str, text: str) -> Document:
    """One chunk for each numbered clause: a clause answers one question."""
    try:
        _, front_matter, body = text.split("---\n", 2)
        header = Header.model_validate(yaml.safe_load(front_matter))
    except (ValueError, yaml.YAMLError) as error:
        raise DocumentRejected(f"{source}: invalid header") from error

    clauses: dict[str, str] = {}
    for paragraph in body.strip().split("\n\n"):
        match = CLAUSE.match(paragraph)
        if match is None:
            raise DocumentRejected(f"{source}: not a numbered clause: {paragraph[:40]!r}")
        chunk_id = f"{source}#{match[1]}"
        if chunk_id in clauses:
            raise DocumentRejected(f"{source}: clause {match[1]} appears twice")
        clauses[chunk_id] = paragraph.strip()
    return Document(source, sha256, header, clauses)


def index_documents(conn: psycopg.Connection, folder: Path, embed: Embed) -> list[str]:
    """Index what changed and remove what is no longer approved. Returns the indexed sources."""
    documents = read_documents(folder)
    with conn.transaction():  # a search never sees half of a document
        conn.execute(
            "DELETE FROM doc_chunks WHERE source <> ALL(%s)", ([d.source for d in documents],)
        )
        stored: dict[str, str] = dict(
            conn.execute("SELECT DISTINCT source, document_sha256 FROM doc_chunks").fetchall()
        )
        changed = [d for d in documents if stored.get(d.source) != d.sha256]
        for document in changed:
            conn.execute("DELETE FROM doc_chunks WHERE source = %s", (document.source,))
            header = document.header
            vectors = embed(list(document.clauses.values()))
            for (chunk_id, content), vector in zip(document.clauses.items(), vectors, strict=True):
                conn.execute(
                    "INSERT INTO doc_chunks (chunk_id, source, title, content, supplier_id,"
                    " valid_from, valid_until, document_sha256, embedding)"
                    " VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector)",
                    (
                        chunk_id,
                        document.source,
                        header.title,
                        content,
                        header.supplier_id,
                        header.valid_from,
                        header.valid_until,
                        document.sha256,
                        Vector(vector).to_text(),
                    ),
                )
    return [d.source for d in changed]
