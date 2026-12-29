from uuid import UUID

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from gopan_ai.db_models.chat import chat_message, chat_session, chat_summary, user_memory
from gopan_ai.models.chat_entities import (
    ChatMessage,
    ChatSession,
    ChatSummary,
    UserMemory,
    ChatReq,
)


class ChatSessionRepository:
    def __init__(self, db: AsyncSession):
        self._db = db

    async def insert(self, session: ChatSession) -> None:
        stmt = chat_session.insert().values(**session.model_dump())
        await self._db.execute(stmt)


class ChatMessageRepository:
    def __init__(self, db: AsyncSession):
        self._db = db

    async def insert(self, message: ChatMessage) -> None:
        stmt = chat_message.insert().values(**message.model_dump())
        await self._db.execute(stmt)

    async def query_history(self, chat_req:ChatReq, count: int = 20) -> list[ChatMessage]:
        stmt = (
            select(chat_message)
            .where(chat_message.c.user_id == chat_req.uid,
                chat_message.c.session_id == chat_req.session_id,chat_message.c.summary_id.is_(None),
            chat_message.c.id!=chat_req.id)
            .order_by(chat_message.c.created_at.desc(), chat_message.c.id.desc())
            .limit(count)
        )
        result = await self._db.execute(stmt)
        return [ChatMessage.model_validate(row) for row in result.mappings()]


class ChatSummaryRepository:
    def __init__(self, db: AsyncSession):
        self._db = db

    async def insert(self, summary: ChatSummary) -> None:
        stmt = (
            chat_summary.insert()
            .values(**summary.model_dump(exclude={"similarity"}))
            .returning(chat_summary.c.id)
        )
        await self._db.execute(stmt)


    async def query_summary(self, uid: str, session_id: UUID, count: int = 20) -> list[ChatSummary]:
        stmt = (
            select(chat_summary)
            .where(chat_summary.c.user_id == uid, chat_summary.c.session_id == session_id)
            .order_by(chat_summary.c.created_at.desc(), chat_summary.c.id.desc())
            .limit(count)
        )
        result = await self._db.execute(stmt)
        return [ChatSummary.model_validate(row) for row in result.mappings()]


class UserMemoryRepository:
    def __init__(self, db: AsyncSession):
        self._db = db

    async def query_memory(self, uid: str, categories: list[str], size: int) -> list[UserMemory]:
        stmt = (
            select(user_memory)
            .where(user_memory.c.user_id == uid, user_memory.c.category.in_(categories))
            .order_by(user_memory.c.updated_at.desc())
            .limit(size)
        )
        result = await self._db.execute(stmt)
        return [UserMemory.model_validate(row) for row in result.mappings()]
