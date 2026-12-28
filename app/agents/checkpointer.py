import atexit

import logfire
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver

from app.config import get_settings


def build_checkpointer() -> BaseCheckpointSaver:
    """
    Where conversation state is kept, per thread_id.

    With CHAT_DATABASE_URL set, state goes to Postgres, so it survives page
    refreshes and API restarts. Without it, state is in memory and is lost on restart.
    """
    url = get_settings().chat_database_url
    if url is None or not url.get_secret_value():
        logfire.warn("CHAT_DATABASE_URL not set: chat history is in memory and lost on restart")
        return MemorySaver()

    # Imported here so the in-memory path works without the Postgres driver installed.
    from langgraph.checkpoint.postgres import PostgresSaver
    from psycopg.rows import dict_row
    from psycopg_pool import ConnectionPool

    # PostgresSaver needs autocommit and dict rows on every pooled connection.
    pool = ConnectionPool(
        conninfo=url.get_secret_value(),
        max_size=10,
        kwargs={"autocommit": True, "prepare_threshold": 0, "row_factory": dict_row},
        open=True,
    )
    atexit.register(pool.close)  # close pooled connections cleanly on exit
    saver = PostgresSaver(pool)
    saver.setup()  # creates the checkpoint tables if missing; safe to run on every start
    logfire.info("Chat history: Postgres checkpointer ready")
    return saver
