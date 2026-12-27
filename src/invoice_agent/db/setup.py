"""Create the database from scratch: tables, roles and rights. For local development only."""

from importlib.resources import files

import psycopg
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg import sql
from psycopg.conninfo import conninfo_to_dict

LOCAL_HOSTS = {"localhost", "127.0.0.1", "::1"}


def reset_database(owner_url: str, *, reader_password: str, writer_password: str) -> None:
    """Drop everything and recreate it. Refuses to run against a remote server."""
    host = conninfo_to_dict(owner_url).get("host")
    if host not in LOCAL_HOSTS:
        raise RuntimeError(
            f"reset_database deletes all data and only runs locally, not on {host!r}"
        )

    package = files("invoice_agent.db")
    with psycopg.connect(owner_url) as conn:
        conn.execute("DROP SCHEMA public CASCADE")
        conn.execute("CREATE SCHEMA public")
        conn.execute(package.joinpath("schema.sql").read_bytes())
    with PostgresSaver.from_conn_string(owner_url) as saver:
        saver.setup()  # the workflow itself has no right to create tables
    with psycopg.connect(owner_url) as conn:
        _ensure_role(conn, "reader", reader_password)
        _ensure_role(conn, "writer", writer_password)
        conn.execute(package.joinpath("roles.sql").read_bytes())


def _ensure_role(conn: psycopg.Connection, name: str, password: str) -> None:
    exists = conn.execute("SELECT 1 FROM pg_roles WHERE rolname = %s", (name,)).fetchone()
    verb = sql.SQL("ALTER" if exists else "CREATE")
    conn.execute(
        sql.SQL("{} ROLE {} LOGIN PASSWORD {}").format(
            verb, sql.Identifier(name), sql.Literal(password)
        )
    )
