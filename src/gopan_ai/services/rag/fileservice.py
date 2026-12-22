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
from sentence_transformers import SentenceTransformer
import hashlib
import re
from gopan_ai.models.files import FileReq

path = ""
COLLECTION_NAME = "gopan_collection"
BLOCK_SIZE = 16384
SEPARATORS = [
    "\n\n",
    "\n",
    "。",
    "！",
    "？",
    ".",
    "!",
    "?",
    "；",
    ";",
    "，",
    ",",
    " ",
    "",
]


class FileService:
    def __init__(
        self,
        model: SentenceTransformer,
        vector_client: AsyncMilvusClient,
    ) -> None:
        self.model = model
        self.vector_client = vector_client
        pass

    async def addFileToVectorDatabase(self, file_req: FileReq):
        await self.load_document(file_req)
        return

    def detect_file_encoding(self, file_path: str) -> str:
        best_match = from_path(file_path).best()
        if best_match is None:
            return "utf-8"
        return best_match.encoding

    def clean_text(self, text: str) -> str:
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        text = re.sub(r"\n{2,}", "\n", text)
        text = "\n".join(line.strip() for line in text.split("\n"))

        return text.strip()

    async def milvus_upsert_batch(self, data: list[dict]):
        if not data:
            return
        await self.vector_client.upsert(collection_name=COLLECTION_NAME, data=data)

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
            vector = self.model.encode_document(part).astype("float32", copy=False)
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


    def search_document(self, uid:str,query: str):
        vector = self.model.encode_query(query).astype("float32", copy=False)
        res = self.vector_client.search(
            collection_name=COLLECTION_NAME,
            filter=f"uid = '{uid}'",
            limit=50,
            data=[vector],
            output_fields=["contentid_uid", "text", "uid"],
        )
        print(res[0])
    def clean_document(self, uid:str,data: list[str]):
        return
