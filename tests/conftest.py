from invoice_agent.loop import selector_loop


def pytest_asyncio_loop_factories(config, item):
    """Run every async test on the SelectorEventLoop that psycopg needs on Windows."""
    return {"selector": selector_loop}
