"""Database engine: serverless deployments hold no idle connections."""

from __future__ import annotations

from pydantic import SecretStr
from sqlalchemy.pool import NullPool, QueuePool

from vball_core.db.session import create_engine
from vball_core.settings import Settings

URL = "postgresql+psycopg://u:p@localhost:5432/db"


def test_pool_size_zero_means_no_pool() -> None:
    # Vercel runs many short-lived copies of the API; a pool in each filled Supabase's pooler.
    engine = create_engine(Settings(database_url=SecretStr(URL), db_pool_size=0))
    assert isinstance(engine.pool, NullPool)


def test_default_keeps_a_pool() -> None:
    pool = create_engine(Settings(database_url=SecretStr(URL))).pool
    assert isinstance(pool, QueuePool)  # the async-adapted pool is a QueuePool
    assert pool.size() == 5
