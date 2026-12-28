import os

from contextlib import asynccontextmanager

from sqlalchemy import URL, text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine
from collections.abc import AsyncIterator


class Postgres:
    @staticmethod
    @asynccontextmanager
    async def create_engine() -> AsyncIterator[AsyncEngine]:
        url = URL.create(
            "postgresql+asyncpg",
            host=os.environ["POSTGRES_HOST"],
            port=int(os.environ["POSTGRES_PORT"]),
            username=os.environ["POSTGRES_USER"],
            password=os.environ["POSTGRES_PASSWORD"],
            database=os.environ["POSTGRES_DB"],
        )
        engine = create_async_engine(url, pool_size=10, max_overflow=40)
        try:
            async with engine.connect() as conn:
                await conn.execute(text("SELECT 1"))
            yield engine
        finally:
            await engine.dispose()
