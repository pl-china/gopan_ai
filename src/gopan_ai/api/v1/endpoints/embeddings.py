from fastapi import APIRouter, Body, Depends
from gopan_ai.services.rag.fileservice import FileService
from gopan_ai.services.dependencies.file_dependency import get_file_service
from typing import Annotated
from gopan_ai.models.file_entities import FileReq

router = APIRouter(prefix="/embeddings", tags=["embeddings"])

FileServiceDep = Annotated[FileService, Depends(get_file_service)]


@router.post("/fileembedding")
async def add_file(file_service: FileServiceDep, file_req: FileReq):
    await file_service.add_file_to_vector_database(file_req=file_req)
    return {"message": "hello"}


@router.post("/testsearch")
async def testsearch(file_service: FileServiceDep, uid: str,query: str):
    await file_service.search_document(uid,query)
    return {"message": "hello"}