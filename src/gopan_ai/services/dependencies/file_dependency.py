from fastapi import Request

from gopan_ai.services.ai.chat_service import ChatService
from gopan_ai.services.rag.fileservice import FileService


def get_file_service(req: Request) -> FileService:
    model = req.app.state.embedding
    client = req.app.state.milvus_client
    return FileService(model=model, vector_client=client)


def get_chat_service(req: Request) -> ChatService:
    return ChatService(
        llm=req.app.state.agent,
        pg_pool=req.app.state.pg_pool,
        scanner=req.app.state.prompt_scanner,
    )
