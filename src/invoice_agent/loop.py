"""Event loop factory for Windows.

Async psycopg cannot use Windows' default ProactorEventLoop, so every entry point
(scripts, tests, uvicorn) creates its loop through this function instead.
"""

import asyncio
import selectors


def selector_loop() -> asyncio.AbstractEventLoop:
    return asyncio.SelectorEventLoop(selectors.SelectSelector())
