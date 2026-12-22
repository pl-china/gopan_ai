from fastapi import APIRouter

from gopan_ai.api.v1.endpoints import embeddings
from gopan_ai.api.v1.endpoints import chat

v1_router = APIRouter(prefix="/v1")
v1_router.include_router(embeddings.router)
v1_router.include_router(chat.router)