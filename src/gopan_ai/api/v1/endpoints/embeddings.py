from fastapi import APIRouter, Body, Depends
from gopan_ai.services.rag.fileservice import FileService
from gopan_ai.services.dependencies.file_dependency import get_file_service
from typing import Annotated
from gopan_ai.models.files import FileReq

router = APIRouter(prefix="/embeddings", tags=["embeddings"])

FileServiceDep = Annotated[FileService, Depends(get_file_service)]


@router.post("/fileembedding")
async def addFileToVectorDatabase(file_service: FileServiceDep, file_req: FileReq):
    await file_service.addFileToVectorDatabase(file_req=file_req)
    return {"message": "hello"}


