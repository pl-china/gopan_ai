import os

import asyncpg


class Postgres:
    @staticmethod
    def create_pool() -> asyncpg.Pool:
        """Return an async context manager that opens and closes the shared pool."""
        return asyncpg.create_pool(
            host=os.environ["POSTGRES_HOST"],
            port=int(os.environ["POSTGRES_PORT"]),
            user=os.environ["POSTGRES_USER"],
            password=os.environ["POSTGRES_PASSWORD"],
            database=os.environ["POSTGRES_DB"],
            min_size=10,
            max_size=50,
        )
