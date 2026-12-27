import asyncio
from collections.abc import AsyncGenerator, AsyncIterator
from concurrent.futures import ThreadPoolExecutor

from prompt_shield import PromptScanner
from asyncpg import Pool


from gopan_ai.models.chat_entities import ChatSummary, UserMemory,ChatContext
from gopan_ai.services.rag.vector_service import VectorService
from gopan_ai.repositories.chat_repo import (
    ChatMessageRepository,
    ChatSummaryRepository,
    UserMemoryRepository
)
from langgraph.graph.state import CompiledStateGraph
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    AIMessageChunk,
)
from gopan_ai.models.chat_entities import ChatReq, ChatResponse
from gopan_ai.constants import DOCUMENT, MEMORY, PROMPT_TEMPLATE, SUMMARY


EXECUTE = ThreadPoolExecutor(max_workers=20)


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
            # 再过一次小模型 后期添加 可能会使用injection-sentry-xlmr
            pass
        return True

    async def _rewrite_query(self, context: ChatContext):
        pass

    async def _load_vector_context(self, context: ChatContext) -> None:
        req = context.request
        try:
            vector = await asyncio.to_thread(
                self.vector_service.encode_query, req.message,
            )
            context.instructions, context.ordinary_memories, context.related_summaries = await asyncio.gather(
                self.query_memory_milvus(req.uid, ["instruction"], vector, size=10),
                self.query_memory_milvus(req.uid, ["profile", "preference", "fact"], vector, size=10),
                self.query_summary_milvus(req.uid, req.session_id, vector, size=10),
            )
            context.vector = vector
        except Exception as exc:
            print(f"向量化或 Milvus 检索失败：{exc}")

    async def chat(self, chat_req: ChatReq) -> AsyncIterator[ChatResponse]:

        # safe guard
        if not self._safe_guard(chat_req):
            yield ChatResponse(
                type="text",
                data="抱歉，您的请求未通过安全检查，请尝试重新表述您的问题。",
            )
            return
        context = ChatContext(request=chat_req)
        uid = chat_req.uid
        session_id = chat_req.session_id

        # PG 按时间倒序取最近消息，改写和回答统一使用对话正序。
        context.histories, context.recent_summaries, context.global_instructions, _ = await asyncio.gather(
            self.query_history(uid, session_id, size=40),
            self.query_summary(uid, session_id, size=5),
            self.query_global_memory(uid,size=30),
            self._load_vector_context(context),
        )
        context.histories.reverse()

        await self._rewrite_query(context)

        references = []
        # if context.merged_summaries:
        #     summary_text = "\n".join(item.content for item in context.merged_summaries)
        #     references.append(SUMMARY.format(summary=summary_text))
        # if context.memories:
        #     references.append(MEMORY.format(memories="\n".join(context.memories)))

        recent_history = []
        for item in context.histories:
            if item.role_type == "user":
                recent_history.append(HumanMessage(content=item.content))
            elif item.role_type == "assistant":
                recent_history.append(AIMessage(content=item.content))

        messages = PROMPT_TEMPLATE.format_messages(
            question=context.request.message,
            summary=references,
            recent_history=recent_history,
            documents=(
                [DOCUMENT.format(documents="\n\n".join(context.documents))]
                if context.documents else []
            ),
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
        return await ChatMessageRepository(self.pg_pool).query_history(
            uid,
            session_id,
            size,
        )


    async def query_summary(self, uid, session_id, size) -> list[ChatSummary]:
        return await ChatSummaryRepository(self.pg_pool).query_summary(
            uid,
            session_id,
            size,
        )


    async def query_memory_milvus(self, uid, categories: list[str], vector, size) -> list[UserMemory]:
        return await self.vector_service.query_memory(uid, categories, vector, size)


    async def query_summary_milvus(self, uid, session_id, vector, size) -> list[ChatSummary]:
        return await self.vector_service.query_summary(uid, session_id, vector, size)

    async def query_global_memory(self, uid, size)-> list[UserMemory]:
        return await UserMemoryRepository(self.pg_pool).query_memory(uid,["global_instruction"],size)
