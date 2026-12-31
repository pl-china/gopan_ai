import asyncio

import time
import uuid
from collections.abc import AsyncIterator
from concurrent.futures import ThreadPoolExecutor

import pysbd
import tiktoken
from prompt_shield import PromptScanner
from pydantic import UUID7
from sentence_transformers import CrossEncoder
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from gopan_ai.models.chat_entities import (
    ChatSummary,
    UserMemory,
    ChatContext,
    ChatMessage,
)
from gopan_ai.models.file_entities import DocumentChunk
from gopan_ai.services.rag import vector_service
from gopan_ai.services.rag.vector_service import VectorService
from gopan_ai.repositories.chat_repo import (
    ChatMessageRepository,
    ChatSummaryRepository,
    UserMemoryRepository,
)
from langgraph.graph.state import CompiledStateGraph
from langchain_core.messages import (
    HumanMessage,
    AIMessage,
    AIMessageChunk,
    BaseMessage,
)
from gopan_ai.models.chat_entities import ChatReq, ChatResponse, RewriteResult
from gopan_ai.constants import (
    DEFAULT_MEMORY_HALF_LIFE_DAYS,
    DOCUMENT,
    MEMORY,
    MEMORY_HALF_LIFE_DAYS,
    PROMPT_TEMPLATE,
    SUMMARY,
)

EXECUTE = ThreadPoolExecutor(max_workers=20)


def _score_memory(memory: UserMemory, now_ms: int) -> float:

    age_days = max(0.0, (now_ms - memory.updated_at) / 86_400_000)
    half_life_days = MEMORY_HALF_LIFE_DAYS.get(
        memory.category, DEFAULT_MEMORY_HALF_LIFE_DAYS
    )
    recency = 0.5 ** (age_days / half_life_days)
    similarity = memory.similarity if memory.similarity is not None else 0.0
    return (
            similarity * 0.60
            + memory.importance * 0.15
            + memory.confidence * 0.15
            + recency * 0.10
    )


class ChatService:
    def __init__(
        self,
        llm: CompiledStateGraph,
        pg_sessions: async_sessionmaker[AsyncSession],
        scanner: PromptScanner,
        vector_service: VectorService,
        rewrite_agent: CompiledStateGraph,
        reranker:CrossEncoder
    ):
        self.rewrite_agent = rewrite_agent
        self.llm_chat = llm
        self.pg_sessions = pg_sessions
        self.scanner = scanner
        self.vector_service = vector_service
        self.reranker=reranker

    def _safe_guard(self, chat_req: ChatReq) -> bool:
        result = self.scanner.scan(chat_req.message)
        if not result.is_safe:
            return False
        else:
            # 再过一次小模型 后期添加 可能会使用injection-sentry-xlmr
            pass
        return True

    async def _rewrite_query(
        self, context: ChatContext, recent_history: list[BaseMessage],
    ) -> RewriteResult:
        context_sections = []
        for title, records in (
                ("全局指令", context.global_instructions),
                ("场景指令", context.instructions),
                ("普通记忆", context.ordinary_memories),
                ("相关历史摘要", context.related_summaries),
                ("最近会话摘要", context.recent_summaries),
        ):
            content = "\n".join(
                record.content.strip()
                    for record in records
                    if record.content and record.content.strip()
            )
            if content:
                context_sections.append(f"[{title}]\n{content}")

        rewrite_messages: list[BaseMessage] = []
        if context_sections:
            rewrite_messages.append(HumanMessage(content="\n\n".join(context_sections)))

        rewrite_messages.extend(recent_history)
        rewrite_messages.append(HumanMessage(content=context.request.message))
        agent_result = await self.rewrite_agent.ainvoke({"messages": rewrite_messages})
        print(f"改写结果{agent_result}")
        return agent_result["structured_response"]

    async def _load_vector_context(self, context: ChatContext) -> None:
        req = context.request
        try:
            vector = await asyncio.to_thread(
                self.vector_service.encode_query, req.message,
            )
            (
                context.instructions, context.ordinary_memories,
                context.related_summaries,
            ) = await asyncio.gather(
                self.query_memory_milvus(req.uid, ["instruction"], vector, size=10),
                self.query_memory_milvus(
                    req.uid,
                    ["profile", "preference", "fact"],
                    vector,
                    size=10,
                ),
                self.query_summary_milvus(req.uid, req.session_id, vector, size=10),
            )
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
        chat_req.id=await self.save_message(chat_req,role_type="user")

        context = ChatContext(request=chat_req)
        uid = chat_req.uid
        session_id = chat_req.session_id

        # PG 按时间倒序取最近消息，改写和回答统一使用对话正序。
        (
            context.histories, context.recent_summaries, context.global_instructions,
            _,
        ) = await asyncio.gather(
            self.query_history(chat_req, size=40),
            self.query_summary(uid, session_id, size=5),
            self.query_global_memory(uid, size=30),
            self._load_vector_context(context),
        )
        context.histories.reverse()
        context.recent_summaries.reverse()

        self._build_chat_context(context)

        recent_history = []
        for item in context.histories:
            if item.role_type == "user":
                recent_history.append(HumanMessage(content=item.content))
            elif item.role_type == "assistant":
                recent_history.append(AIMessage(content=item.content))

        rewrite_result = await self._rewrite_query(context, recent_history)

        if rewrite_result.need_clarification:
            yield ChatResponse(
                type="clarification",
                data=rewrite_result.model_dump(mode="json"),
            )
            return
        context.rewritten_query = rewrite_result.rewritten_query
        self._recall_from_rag(context)
        self._build_llm_prompt(context)
        references = []
        # if context.merged_summaries:
        #     summary_text = "\n".join(item.content for item in
        #     context.merged_summaries)
        #     references.append(SUMMARY.format(summary=summary_text))
        # if context.memories:
        #     references.append(MEMORY.format(memories="\n".join(context.memories)))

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
            stream_mode=["messages", "updates"],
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

    async def query_history(self,chat_req:ChatReq, size):
        async with self.pg_sessions() as session:
            return await ChatMessageRepository(session).query_history(
                chat_req,
                size,
            )

    async def query_summary(self, uid, session_id, size) -> list[ChatSummary]:
        async with self.pg_sessions() as session:
            return await ChatSummaryRepository(session).query_summary(
                uid,
                session_id,
                size,
            )

    async def query_memory_milvus(
        self,
        uid,
        categories: list[str],
        vector,
        size,
    ) -> list[UserMemory]:
        memories = await self.vector_service.query_memory(uid, categories, vector, size)
        return [memory for memory in memories if
            memory.similarity is not None and memory.similarity >= 0]

    async def query_summary_milvus(self, uid, session_id, vector, size) -> list[
        ChatSummary
    ]:
        summaries = await self.vector_service.query_summary(
            uid,
            session_id,
            vector,
            size,
        )
        return [summary for summary in summaries if
            summary.similarity is not None and summary.similarity >= 0]

    async def query_global_memory(self, uid, size) -> list[UserMemory]:
        async with self.pg_sessions() as session:
            return await UserMemoryRepository(session).query_memory(
                uid, ["global_instruction"], size,
            )

    def _calculate_score(self, record):
        pass

    def _build_chat_context(self, context: ChatContext):
        encoding = tiktoken.get_encoding("cl100k_base")
        remaining_tokens = 300
        global_instructions: list[UserMemory] = []
        for instruction in context.global_instructions:
            if not instruction.content:
                continue
            tokens = len(encoding.encode_ordinary(instruction.content))
            if tokens > remaining_tokens:
                continue
            global_instructions.append(instruction)
            remaining_tokens -= tokens
        context.global_instructions = global_instructions

        now_ms =int( time.time() * 1000)

        context.instructions = sorted(
            context.instructions,
            key=lambda memory: _score_memory(memory, now_ms),
            reverse=True,
        )[:5]
        context.ordinary_memories = sorted(
            context.ordinary_memories,
            key=lambda memory: _score_memory(memory, now_ms),
            reverse=True,
        )[:5]

        recent_summary_ids = {summary.id for summary in context.recent_summaries}
        context.related_summaries = [
            summary
            for summary in context.related_summaries
            if summary.id not in recent_summary_ids
        ]

    async def save_message(self, chat_req:ChatReq,role_type:str)->UUID7:
        async with self.pg_sessions.begin() as session:
            data=ChatMessage(id=uuid.uuid7(),user_id=chat_req.uid,role_type=role_type,content=chat_req.message,
            session_id=chat_req.session_id,token_count=0,created_at=int(time.time() * 1000))
            await ChatMessageRepository(session).insert(data)
            return data.id

    def _build_llm_prompt(self, context):
        pass
    def char_4gram(self,text:str)->set[str]:
        if not text:
            return set()
        if len(text) < 4:
            return {text}
        return {text[i:i+3] for i in range(len(text)-3)}

    async def _recall_from_rag(self, context:ChatContext):

        document_chunks=await self.vector_service.query_docs(uid=context.request.uid,doc= context.rewritten_query,size=50)


        seen: set[str] = set()
        grams = []
        chunk_unique:list[DocumentChunk]=[]
        for chunk in document_chunks:
            doc=chunk.text
            # 精确去重
            if doc in seen:
                continue
            seen.add(doc)
            # 4gram Jaccard去重
            left_gram=self.char_4gram(doc)
            repeat=False
            for right_gram in grams:
                score=len(left_gram & right_gram) / len(left_gram | right_gram)
                if score>=0.95:
                    repeat=True
                    break
            if not repeat:
                chunk_unique.append(chunk)
                grams.append(left_gram)


        #文档块重新打分
        pairs = [[context.rewritten_query, d] for d in chunk_unique]
        scores=self.reranker.predict(pairs)
        ranked = sorted(zip(chunk_unique, scores), key=lambda pair: pair[1], reverse=True)
        top=[ doc for doc,_ in ranked[:10]]
        #句级压缩
        segmenter = pysbd.Segmenter(language="zh", clean=False,char_span=True)

        for doc_chunk in top:
            #拆句
            spans=segmenter.segment(doc_chunk.text)
            if not spans:
                continue
            pairs = [[context.rewritten_query, span.sent] for span in spans]
            scores = self.reranker.predict(pairs)
            #分数排序后取前5的下标
            top_index = sorted(
                range(len(spans)),
                key=lambda i: scores[i],
                reverse=True,
            )[:5]
            #每个下标取前一句+本句+下一句
            sentence_index:set[int]=set()
            for index in top_index:
                start=max(0,index-1)
                end=min(len(spans),index+2)
                sentence_index.update(range(start,end))

            #根据排序好的下标从原文中抽出原句和在块中的开始位置和结束位置
            doc_chunk.compressed_spans=([spans[i] for i in sorted(sentence_index)])
        pass
