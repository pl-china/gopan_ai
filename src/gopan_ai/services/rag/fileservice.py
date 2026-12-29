from langchain_community.document_loaders import (
    TextLoader,
    CSVLoader,
    JSONLoader,
    UnstructuredMarkdownLoader,
    UnstructuredWordDocumentLoader,
)
from langchain_text_splitters import RecursiveCharacterTextSplitter
from charset_normalizer import from_path
from pymilvus import AsyncMilvusClient
from gopan_ai.services.rag.vector_service import VectorService
import hashlib
import re
from gopan_ai.models.file_entities import FileReq

from gopan_ai.constants import BLOCK_SIZE, DOCUMENT_COLLECTION_NAME, SEPARATORS



class FileService:
    def __init__(
        self,
        vector_service: VectorService,
        vector_client: AsyncMilvusClient,
    ) -> None:
        self.vector_service = vector_service
        self.vector_client = vector_client
        pass

    async def add_file_to_vector_database(self, file_req: FileReq):
        await self.load_document(file_req)
        return

    def detect_file_encoding(self, file_path: str) -> str:
        best_match = from_path(file_path).best()
        if best_match is None:
            return "utf-8"
        return best_match.encoding

    def clean_text(self, text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = text.replace("\u3000", " ").replace("\u00a0", " ")
        text = text.replace("\u200b", "").replace("\ufeff", "")

        # 只清理行尾空白，保留首行及后续各行的代码缩进。
        text = "\n".join(line.rstrip() for line in text.split("\n"))
        return re.sub(r"\n{3,}", "\n\n", text).strip("\n")

    async def milvus_upsert_batch(self, data: list[dict]):
        if not data:
            return
        await self.vector_client.upsert(collection_name=DOCUMENT_COLLECTION_NAME, data=data)

    async def embed_and_upsert(
        self,
        text: str,
        splitter: RecursiveCharacterTextSplitter,
        file_req: FileReq,
        start_index: int,
    ) -> int:
        parts = splitter.split_text(self.clean_text(text))
        data: list[dict] = []
        for index, part in enumerate(parts, start=start_index + 1):
            vector = self.vector_service.encode_document(part)
            data.append(
                {
                    "contentid_uid": f"{file_req.content_id}_{file_req.uid}_{index}",
                    "vector": vector,
                    "text": part,
                    "uid": file_req.uid,
                }
            )
        await self.milvus_upsert_batch(data)
        return start_index + len(parts)

    async def load_txt_document(self, file_req: FileReq, encoding: str):
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=512,
            chunk_overlap=64,
            separators=SEPARATORS,
        )
        i = 0
        with open(file=file_req.file_path, mode="r", encoding=encoding) as f:
            buffer = ""
            while True:
                block = f.read(BLOCK_SIZE)
                if not block:
                    break
                end = ""
                buffer += block
                if len(block) >= BLOCK_SIZE:
                    for sep in SEPARATORS:
                        index = buffer.rfind(sep)
                        if index != -1:
                            end = buffer[index:]
                            buffer = buffer[:index]
                            break
                i = await self.embed_and_upsert(buffer, splitter, file_req, i)
                buffer = end
            if buffer:
                i = await self.embed_and_upsert(buffer, splitter, file_req, i)

    async def load_document(self, file_req: FileReq):
        file_path = file_req.file_path
        encoding = self.detect_file_encoding(file_path)

        match file_req.file_type.casefold():
            case "txt":
                await self.load_txt_document(file_req=file_req, encoding=encoding)
            case "csv":
                loader = CSVLoader(file_path=file_path, encoding=encoding)
                docs = loader.lazy_load()
                for doc in docs:
                    print(doc)
            case "json":
                loader = JSONLoader(
                    file_path=file_path,
                    jq_schema=".",
                    text_content=False,
                )
                docs = loader.lazy_load()
                for doc in docs:
                    print(doc)
            case "md":
                loader = UnstructuredMarkdownLoader(
                    file_path=file_path, encoding=encoding
                )
                docs = loader.lazy_load()
                for doc in docs:
                    print(doc)
            case "docx" | "doc":
                loader = UnstructuredWordDocumentLoader(
                    file_path=file_path, mode="single"
                )
                docs = loader.lazy_load()
                for doc in docs:
                    print(doc)


    async  def search_document(self, uid:str,query: str):
        vector = self.vector_service.encode_query(query)
        res = await self.vector_client.search(
            collection_name=DOCUMENT_COLLECTION_NAME,
            filter=f"uid == '{uid}'",
            limit=50,
            data=[vector],
            anns_field="vector",
            output_fields=[  "text", "uid"],
        )
        print(res )

    def clean_document(self, uid:str,data: list[str]):
        return
