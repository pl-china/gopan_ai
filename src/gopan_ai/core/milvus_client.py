from pymilvus import AsyncMilvusClient, DataType, Function, FunctionType
from sentence_transformers import SentenceTransformer
import asyncio
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from gopan_ai.constants import (
    CHAT_SUMMARY_COLLECTION_NAME,
    EMBEDDING_DIM,
    MEMERY_COLLECTION_NAME, DOCUMENT_COLLECTION_NAME,
)


def init_embedding() -> SentenceTransformer:
    print("init_embedding........")
    model_name_or_path = os.getenv("model_name_or_path")
    model = SentenceTransformer(
        local_files_only=True,
        model_name_or_path=model_name_or_path,
        model_kwargs={"dtype": "float32"},
    )
    embeddings = model.encode(["测试文本"])
    print(f"init_embedding end........{model.get_embedding_dimension()},{embeddings.dtype}")
    return model


async def _init_gopan_collection(client: AsyncMilvusClient) -> None:
    name = DOCUMENT_COLLECTION_NAME
    if not await client.has_collection(name):
        schema = AsyncMilvusClient.create_schema(auto_id=False, enable_dynamic_field=True)
        schema.add_field("contentid_uid", DataType.VARCHAR, max_length=120, is_primary=True)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM)
        schema.add_field("text", DataType.VARCHAR, max_length=65535,enable_analyzer=True,analyzer_params={"tokenizer":"icu"})
        schema.add_field("uid", DataType.VARCHAR, max_length=100, is_partition_key=True)
        schema.add_field("text_bm25", DataType.SPARSE_FLOAT_VECTOR)

        bm25_function=Function(name="text_bm25",function_type=FunctionType.BM25,input_field_names=["text"],output_field_names=["text_bm25"])
        schema.add_function(bm25_function)
        await client.create_collection(name, schema=schema)

    index_fields = {
        "vector": {"index_type": "AUTOINDEX", "metric_type": "COSINE"},
        "uid": {"index_type": "INVERTED"},
        "text_bm25": {
            "index_type": "SPARSE_INVERTED_INDEX",
            "metric_type": "BM25",
        }
    }
    for field_name, config in index_fields.items():
        if await client.list_indexes(name, field_name=field_name):
            continue
        params = client.prepare_index_params()
        params.add_index(field_name=field_name, **config)
        await client.create_index(name, params)
    await client.load_collection(name)


async def _init_memery_collection(client: AsyncMilvusClient) -> None:
    name = MEMERY_COLLECTION_NAME
    if not await client.has_collection(name):
        schema = AsyncMilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.VARCHAR, max_length=36, is_primary=True)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM)
        schema.add_field("user_id", DataType.VARCHAR, max_length=50, is_partition_key=True)
        schema.add_field("created_at", DataType.INT64)
        schema.add_field("updated_at", DataType.INT64)
        schema.add_field("confidence", DataType.FLOAT)
        schema.add_field("importance", DataType.FLOAT)
        schema.add_field("category", DataType.VARCHAR, max_length=100)
        schema.add_field("content", DataType.VARCHAR, max_length=65535)
        await client.create_collection(name, schema=schema)

    index_fields = {
        "vector": {"index_type": "AUTOINDEX", "metric_type": "COSINE"},
        "user_id": {"index_type": "INVERTED"},
        "created_at": {"index_type": "STL_SORT"},
        "confidence": {"index_type": "STL_SORT"},
        "category": {"index_type": "INVERTED"},
    }
    for field_name, config in index_fields.items():
        if await client.list_indexes(name, field_name=field_name):
            continue
        params = client.prepare_index_params()
        params.add_index(field_name=field_name, **config)
        await client.create_index(name, params)
    await client.load_collection(name)


async def _init_chat_summary_collection(client: AsyncMilvusClient) -> None:
    name = CHAT_SUMMARY_COLLECTION_NAME
    if not await client.has_collection(name):
        schema = AsyncMilvusClient.create_schema(auto_id=False, enable_dynamic_field=False)
        schema.add_field("id", DataType.VARCHAR, max_length=36, is_primary=True)
        schema.add_field("user_id", DataType.VARCHAR, max_length=50, is_partition_key=True)
        schema.add_field("session_id", DataType.VARCHAR, max_length=36)
        schema.add_field("vector", DataType.FLOAT_VECTOR, dim=EMBEDDING_DIM)
        schema.add_field("content", DataType.VARCHAR, max_length=65535)
        schema.add_field("created_at", DataType.INT64)
        schema.add_field("updated_at", DataType.INT64)
        await client.create_collection(name, schema=schema)

    index_fields = {
        "vector": {"index_type": "AUTOINDEX", "metric_type": "COSINE"},
        "user_id": {"index_type": "INVERTED"},
        "session_id": {"index_type": "INVERTED"},
        "created_at": {"index_type": "STL_SORT"},
        "updated_at": {"index_type": "STL_SORT"},
    }
    for field_name, config in index_fields.items():
        if await client.list_indexes(name, field_name=field_name):
            continue
        params = client.prepare_index_params()
        params.add_index(field_name=field_name, **config)
        await client.create_index(name, params)
    await client.load_collection(name)


async def init_remote_milvus_client(uri: str, token: str) -> AsyncMilvusClient:
    print("init_remote_milvus_client.....")
    client = AsyncMilvusClient(uri=uri, token=token, timeout=20)
    try:
        await _init_gopan_collection(client)
        await _init_memery_collection(client)
        await _init_chat_summary_collection(client)
    except BaseException:
        await close_milvus_client(client)
        raise
    return client


async def init_milvus_client() -> AsyncMilvusClient:
    uri = os.getenv("uri")
    if not uri:
        raise RuntimeError(
            "Environment variable 'uri' is not set; cannot initialize Milvus client"
        )
    token = os.getenv("token")
    if not token:
        raise RuntimeError(
            "Environment variable 'token' is not set; required for remote Milvus"
        )
    return await init_remote_milvus_client(uri, token)


async def close_milvus_client(client: AsyncMilvusClient) -> None:
    result = client.close()
    if asyncio.iscoroutine(result):
        await result


@asynccontextmanager
async def open_milvus_client() -> AsyncIterator[AsyncMilvusClient]:
    client = await init_milvus_client()
    try:
        yield client
    finally:
        await close_milvus_client(client)
