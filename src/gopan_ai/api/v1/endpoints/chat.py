import uuid
from collections.abc import   AsyncIterator
from typing import Annotated, Any

from fastapi import APIRouter, Depends
from fastapi.sse import EventSourceResponse

from gopan_ai.models.chat_entities import ChatReq, ChatResponse
from gopan_ai.services.ai.chat_service import ChatService
from gopan_ai.services.dependencies.file_dependency import get_chat_service

router = APIRouter(prefix="/chat", tags=["chat"])
ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]


@router.post("/message", response_class=EventSourceResponse)
async def chat(chat_service: ChatServiceDep, chat_req: ChatReq)->AsyncIterator[ChatResponse]:
    if chat_req.session_id is None:
        chat_req.session_id= uuid.uuid7()
    async for data in chat_service.chat(chat_req):
        yield data
