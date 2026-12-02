"""Async engine and session factory."""

from __future__ import annotations

from collections.abc import AsyncIterator

from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.pool import NullPool

from vball_core.settings import Settings


def create_engine(settings: Settings) -> AsyncEngine:
    """``db_pool_size`` 0: no pool, a connection per session, closed when it ends. Serverless
    hosts (Vercel) run many short-lived copies of the API; pooled connections there sit idle in
    each copy and filled Supabase's 15-connection pooler on 2026-12-01 (site down)."""
    connect_args = {"connect_timeout": settings.db_connect_timeout_s}
    if settings.db_pool_size == 0:
        return create_async_engine(
            settings.database_dsn(), poolclass=NullPool, connect_args=connect_args
        )
    return create_async_engine(
        settings.database_dsn(),
        pool_size=settings.db_pool_size,
        pool_pre_ping=True,
        connect_args=connect_args,
    )


def create_sessionmaker(engine: AsyncEngine) -> async_sessionmaker[AsyncSession]:
    return async_sessionmaker(engine, expire_on_commit=False)


async def session_scope(maker: async_sessionmaker[AsyncSession]) -> AsyncIterator[AsyncSession]:
    async with maker() as session:
        yield session
