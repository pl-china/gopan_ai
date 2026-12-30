from fastapi import Depends, Request

from gopan_ai.services.ai.chat_service import ChatService
from gopan_ai.services.rag.fileservice import FileService
from gopan_ai.services.rag.vector_service import VectorService


def get_vector_service(req: Request) -> VectorService:
    return VectorService(req.app.state.embedding,req.app.state.milvus_client)


def get_file_service(
    req: Request,
    vector_service: VectorService = Depends(get_vector_service),
) -> FileService:
    return FileService(
        vector_service=vector_service,
        vector_client=req.app.state.milvus_client,
    )


def get_chat_service(
    req: Request,
    vector_service: VectorService = Depends(get_vector_service),
) -> ChatService:
    return ChatService(
        vector_service=vector_service,
        llm=req.app.state.agent,
        pg_sessions=req.app.state.pg_sessions,
        scanner=req.app.state.prompt_scanner,rewrite_agent=req.app.state.rewrite_agent,
        reranker=req.app.state.reranker
    )
