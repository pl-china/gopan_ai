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
COLLECTION_NAME = "gopan_collection"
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
# time分类半衰期
TIME_STAGES = [
            (10, 1.0),
            (30, 0.8),
            (90, 0.5),
            (180,0.3),
            (float('inf'), 0.1)
        ]