import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from concurrent.futures import ThreadPoolExecutor

from prompt_shield import PromptScanner
from asyncpg import Pool
from gopan_ai.repositories.chat_repo import (
    ChatMessageRepository,
    ChatSessionRepository,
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
        session_repo: ChatSessionRepository,
        message_repo: ChatMessageRepository,
        summary_repo: ChatSummaryRepository,
    ):
        self.llm_chat = llm
        self.pg_pool = pg_pool
        self.scanner = scanner
        self.session_repo = session_repo
        self.message_repo = message_repo
        self.summary_repo = summary_repo

    def _safe_guard(self, chat_req: ChatReq) -> bool:
        result = self.scanner.scan(chat_req.message)
        if not result.is_safe:
            return False
        else:
            #再过一次小模型 后期添加 可能会使用injection-sentry-xlmr
            pass
        return True


    def _rewrite_query(self, chat_req: ChatReq):
        # query origin
        # query summary
        # query milvus
        asyncio.gather()
        return




    async def chat(self, chat_req: ChatReq) -> AsyncIterator[ChatResponse]:

        # safe guard
        if not self._safe_guard(chat_req):
            yield ChatResponse(
                type="text",
                data="抱歉，您的请求未通过安全检查，请尝试重新表述您的问题。",
            )
            return
        # query history
        history = self.message_repo.query_history(
            chat_req.uid,
            chat_req.session_id,
            20
        )
        # modify query
        self._rewrite_query(chat_req)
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



