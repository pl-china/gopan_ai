from pymilvus import AsyncMilvusClient
from sentence_transformers import SentenceTransformer

from gopan_ai.constants import MEMERY_COLLECTION_NAME, CHAT_SUMMARY_COLLECTION_NAME
from gopan_ai.models.chat_entities import UserMemory, ChatSummary


class VectorService:
    def __init__(
        self,
        model: SentenceTransformer,
        vector_client: AsyncMilvusClient,
    ) -> None:
        self.model = model
        self.vector_client = vector_client

    def encode_document(self, text: str):
        return self.model.encode_document(text).astype("float32", copy=False)

    def encode_query(self, query: str):
        return self.model.encode_query(query).astype("float32", copy=False)

    async def query_memory(self, uid, categories: list[str], vector, size) -> list[UserMemory]:
        # user_id == "10001" and category in ["profile", "preference", "fact"]
        result=await self.vector_client.search(
            collection_name=MEMERY_COLLECTION_NAME,
            filter="user_id=={uid} and category in {categories}",
            filter_params={"uid": uid, "categories": categories},
            limit=size,
            data=[vector],
            output_fields=[
                "user_id",
                "category",
                "confidence",
                "importance",
                "created_at",
                "updated_at",
                "content",
            ],
        )
        return [UserMemory (id=rs["id"],similarity=rs["distance"],**rs["entity"]) for rs in result[0]]

    async def query_summary(self,uid,session_id,vector,size)->list[ChatSummary]:
        result = await self.vector_client.search(
            collection_name=CHAT_SUMMARY_COLLECTION_NAME,
            filter="user_id=={uid} and session_id=={session_id}",
            filter_params={"uid": uid, "session_id": str(session_id)},
            limit=size,
            data=[vector],
            output_fields=[
                "user_id",
                "session_id",
                "content",
                "created_at",
                "updated_at",
            ],
        )
        return [ChatSummary(id=rs["id"],similarity= rs["distance"],**rs["entity"]) for rs in result[0]]
