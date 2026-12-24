import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from concurrent.futures import ThreadPoolExecutor

from prompt_shield import PromptScanner
from asyncpg import Pool

from gopan_ai.models.chat_entities import ChatSummary
from gopan_ai.services.rag.vector_service import VectorService
from gopan_ai.repositories.chat_repo import (
    ChatMessageRepository,
    ChatSummaryRepository,
)
from langgraph.graph.state import CompiledStateGraph
from langchain_core.messages import (
    SystemMessage,
    HumanMessage,
    AIMessage,
    AIMessageChunk,
)
from gopan_ai.models.chat import ChatReq, ChatResponse
from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
    HumanMessagePromptTemplate,
)
EXECUTE = ThreadPoolExecutor(max_workers=20)
SUMMARY = HumanMessagePromptTemplate.from_template([
    """
    历史摘要
    {summary}
    """,
])
DOCUMENT = HumanMessagePromptTemplate.from_template([
    """
    文档内容
    {documents}
    """,
])
RECENT_HISTORY = HumanMessagePromptTemplate.from_template([
    """
    最近历史
    {recent_history}
    """,
])
PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    MessagesPlaceholder("summary", optional=True),
    MessagesPlaceholder("recent_history", optional=True),
    MessagesPlaceholder("documents", optional=True),
    (
        HumanMessage, """
    {question}
    """,
    ),
])


class ChatService:
    def __init__(
        self,
        llm: CompiledStateGraph,
        pg_pool: Pool,
        scanner: PromptScanner,
        vector_service: VectorService,
    ):
        self.llm_chat = llm
        self.pg_pool = pg_pool
        self.scanner = scanner
        self.vector_service = vector_service

    def _safe_guard(self, chat_req: ChatReq) -> bool:
        result = self.scanner.scan(chat_req.message)
        if not result.is_safe:
            return False
        else:
            #再过一次小模型 后期添加 可能会使用injection-sentry-xlmr
            pass
        return True


    async def _rewrite_query(self, chat_req: ChatReq):
        uid = chat_req.uid
        session_id = chat_req.session_id
        histories, summaries, vector = await asyncio.gather(
            self.query_history(uid, session_id, size=40),
            self.query_summary(uid, session_id, size=5),
            asyncio.to_thread(self.vector_service.encode_query,chat_req.message),
            return_exceptions=True,
        )
        memories ,summaries_milvus= await asyncio.gather(
            self.query_memory(uid,  vector, size=5),
            self.query_summary_milvus(uid, session_id, vector, size=3),
            return_exceptions=True,)
        if isinstance(histories, BaseException):
            raise histories
        if isinstance(summaries, BaseException):
            raise summaries
        if isinstance(memories, Exception):
            memories = []
        if isinstance(summaries_milvus, Exception):
            summaries_milvus = []
        #对结果去重




    async def chat(self, chat_req: ChatReq) -> AsyncIterator[ChatResponse]:

        # safe guard
        if not self._safe_guard(chat_req):
            yield ChatResponse(
                type="text",
                data="抱歉，您的请求未通过安全检查，请尝试重新表述您的问题。",
            )
            return
        #问题重写
        await self._rewrite_query(chat_req)
        # 查询调用rag获取数据
        # 组装提示词
        query = ""
        summary = await PROMPT_TEMPLATE.aformat_messages(summary="") if query else []
        recent_history = (
            await PROMPT_TEMPLATE.aformat_messages(recent_history="") if query else []
        )
        documents = (
            await PROMPT_TEMPLATE.aformat_messages(documents="") if query else []
        )
        messages = await PROMPT_TEMPLATE.aformat_messages(
            question=chat_req.message,
            summary=summary,
            recent_history=recent_history,
            documents=documents,
        )
        results = self.llm_chat.astream(
            input={"messages": messages},
            stream_mode="messages",
            version="v2",
        )
        async for result in results:
            if result["type"] == "messages":
                message_chunk, meta_data = result["data"]
                if isinstance(message_chunk, AIMessageChunk):
                    content = message_chunk.content
                    if content:
                        yield ChatResponse(type="text", data=content)
                    if message_chunk.usage_metadata:
                        yield ChatResponse(
                            type="usage",
                            data=message_chunk.usage_metadata,
                        )

    async def query_history(self, uid, session_id, size):
        return await ChatMessageRepository(self.pg_pool).query_history(uid, session_id, size)


    async def query_summary(self, uid, session_id, size)->list[ChatSummary]:
        return await ChatSummaryRepository(self.pg_pool).query_summary(uid, session_id, size)

    async def query_memory(self, uid, vector, size):
        pass

    async def query_summary_milvus(self,uid, session_id,vector, size)->list[ChatSummary]:
        pass



