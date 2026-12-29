import os

from langchain_core.prompts import (
    ChatPromptTemplate,
    MessagesPlaceholder,
    HumanMessagePromptTemplate,
)

# 模型配置
MODEL = os.getenv("MODEL")
MODEL_KEY = os.getenv("API_KEY")
BASE_URL = os.getenv("BASE_URL")

# Milvus 集合与向量维度
DOCUMENT_COLLECTION_NAME = "gopan_doc_collection"
MEMERY_COLLECTION_NAME = "memery_collection"
CHAT_SUMMARY_COLLECTION_NAME = "chat_summary_collection"
EMBEDDING_DIM = 768

# 文件分块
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

# 聊天提示词
SUMMARY = HumanMessagePromptTemplate.from_template([
    """
    历史摘要
    {summary}
    """,
])
MEMORY = HumanMessagePromptTemplate.from_template("相关记忆\n{memories}")
DOCUMENT = HumanMessagePromptTemplate.from_template([
    """
    文档内容
    {documents}
    """,
])

PROMPT_TEMPLATE = ChatPromptTemplate.from_messages([
    MessagesPlaceholder("summary", optional=True),
    MessagesPlaceholder("recent_history", optional=True),
    MessagesPlaceholder("documents", optional=True),
    HumanMessagePromptTemplate.from_template("{question}"),
])
# 长期记忆的新鲜度半衰期，单位为天。
MEMORY_HALF_LIFE_DAYS = {
    "instruction": 180,
    "profile": 180,
    "preference": 365,
    "fact": 180,
}
DEFAULT_MEMORY_HALF_LIFE_DAYS = 90
