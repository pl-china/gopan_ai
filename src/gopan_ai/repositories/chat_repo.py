from uuid import UUID

from asyncpg import Connection, Pool

from gopan_ai.models.chat_entities import (
    ChatMessage,
    ChatSession,
    ChatSummary,
    UserMemory,
)


class ChatSessionRepository:
    def __init__(self, db: Connection | Pool):
        self._db = db

    async def insert(self, session: ChatSession) -> UUID:
        return await self._db.fetchval(
            """
            INSERT INTO gopan_core.chat_session (id, user_id, title, status, created_at, 
            updated_at)
            VALUES ($1, $2, $3, $4, $5, $6)
            """,
            session.id, session.user_id, session.title, session.status,
            session.created_at, session.updated_at,
        )


class ChatMessageRepository:
    def __init__(self, db: Connection | Pool):
        self._db = db

    async def insert(self, message: ChatMessage) -> UUID:
        return await self._db.fetchval(
            """
            INSERT INTO gopan_core.chat_message (
                id, user_id, session_id, role, content, summary_id, token_count, 
                model, created_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            """,
            message.id, message.user_id, message.session_id, message.role,
            message.content, message.summary_id, message.token_count,
            message.model, message.created_at,
        )

    async def query_history(self, uid: str, session_id: str, count=20) -> list[ChatMessage]:
        rows = await self._db.fetch(
            "select * from gopan_core.chat_message where user_id=$1 and session_id=$2 order by "
            "created_at desc,id desc limit $3",
            uid,
            session_id,
            count
        )
        return [ChatMessage(**row) for row in rows]



class ChatSummaryRepository:
    def __init__(self, db: Connection | Pool):
        self._db = db

    async def insert(self, summary: ChatSummary) -> UUID:
        return await self._db.fetchval(
            """
            INSERT INTO gopan_core.chat_summary (
                id, user_id, session_id, content, status, original_tokens,
                summary_tokens, created_at, updated_at
            )
            VALUES ($1, $2, $3, $4, $5, $6, $7, $8, $9)
            """,
            summary.id, summary.user_id, summary.session_id, summary.content,
            summary.status, summary.original_tokens, summary.summary_tokens,
            summary.created_at, summary.updated_at,
        )
    async def query_summary(self, uid: str, session_id: str, count=20) -> list[ChatSummary]:
        rows = await self._db.fetch(
            "select * from gopan_core.chat_summary where user_id=$1 and session_id=$2 order by "
            "created_at desc,id desc limit $3",
            uid,
            session_id,
            count
        )
        return [ChatSummary(**row) for row in rows]

class UserMemoryRepository:
    def __init__(self, db: Connection | Pool):
        self._db = db

    async def query_memory(self, uid, categories:list[str], size:int):
        placeholders = ", ".join(
            f"${index}" for index in range(3, 3 + len(categories))
        )
        rows=await self._db.fetch(f"select * from gopan_core.user_memory where user_id=$1 and category in ({placeholders})  order by updated_at desc limit $2"
            ,uid,size,*categories,)
        return [UserMemory(**row) for row in rows]