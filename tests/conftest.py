from collections.abc import Callable, Iterator

import psycopg
import pytest
from psycopg.conninfo import make_conninfo

from invoice_agent.config import get_settings
from invoice_agent.datagen.generate import seed_database
from invoice_agent.datagen.scenarios import Dataset, load_dataset
from invoice_agent.db.setup import reset_database
from invoice_agent.loop import selector_loop

TEST_DB = "invoice_agent_test"
Connect = Callable[[str], psycopg.Connection]


def pytest_asyncio_loop_factories(config, item):
    """Run every async test on the SelectorEventLoop that psycopg needs on Windows."""
    return {"selector": selector_loop}


@pytest.fixture(scope="session")
def dataset() -> Dataset:
    return load_dataset()


@pytest.fixture(scope="session")
def owner_url() -> str:
    """A separate database, so that tests never delete the development data."""
    url = get_settings().database_url.get_secret_value()
    with psycopg.connect(url, autocommit=True) as conn:
        found = conn.execute("SELECT 1 FROM pg_database WHERE datname = %s", (TEST_DB,)).fetchone()
        if not found:
            conn.execute(f"CREATE DATABASE {TEST_DB}")
    return make_conninfo(url, dbname=TEST_DB)


@pytest.fixture(scope="session")
def passwords() -> dict[str, str]:
    """The real ones, because roles are shared by every database on the server."""
    settings = get_settings()
    return {
        "reader": settings.reader_password.get_secret_value(),
        "writer": settings.writer_password.get_secret_value(),
    }


@pytest.fixture
def refill(owner_url: str, dataset: Dataset, passwords: dict[str, str]) -> Callable[[], None]:
    def run() -> None:
        reset_database(
            owner_url, reader_password=passwords["reader"], writer_password=passwords["writer"]
        )
        seed_database(dataset, owner_url)

    return run


@pytest.fixture
def seeded(
    owner_url: str, passwords: dict[str, str], refill: Callable[[], None]
) -> Iterator[Connect]:
    """A freshly filled database. Yields a function that connects as owner, reader or writer."""
    refill()
    opened: list[psycopg.Connection] = []

    def connect(role: str) -> psycopg.Connection:
        url = owner_url
        if role != "owner":
            url = make_conninfo(owner_url, user=role, password=passwords[role])
        opened.append(psycopg.connect(url, autocommit=True))
        return opened[-1]

    yield connect
    for conn in opened:
        conn.close()
