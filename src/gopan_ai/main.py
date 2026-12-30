import asyncio
from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import FastAPI
from prompt_shield import PromptScanner
from sqlalchemy.ext.asyncio import async_sessionmaker

from gopan_ai.api.v1.router import v1_router
from gopan_ai.core import milvus_client
from gopan_ai.core.init_agent import (
    init_agent,
    init_llm,
    init_rewrite_agent,
    init_reranker_model,
)
from gopan_ai.repositories.postgres import Postgres


@asynccontextmanager
async def lifespan(a: FastAPI):
    async with AsyncExitStack() as stack:
        async with asyncio.TaskGroup() as tasks:
            pg = tasks.create_task(stack.enter_async_context(Postgres.create_engine()))
            milvus = tasks.create_task(
                stack.enter_async_context(milvus_client.open_milvus_client())
            )
            embedding = tasks.create_task(asyncio.to_thread(milvus_client.init_embedding))
            reranker=tasks.create_task(asyncio.to_thread(init_reranker_model))

        a.state.pg_sessions = async_sessionmaker(pg.result())
        a.state.milvus_client = milvus.result()
        a.state.embedding = embedding.result()
        a.state.reranker=reranker
        a.state.prompt_scanner = PromptScanner(threshold="MEDIUM")
        a.state.llm = init_llm()
        a.state.agent = init_agent(a.state.llm)
        a.state.rewrite_agent=init_rewrite_agent(a.state.llm)
        yield


app = FastAPI(lifespan=lifespan)
app.include_router(v1_router, prefix="/gopan/ai", tags=["gopan"])
