import numpy as np
from numpy.typing import NDArray
from pydantic import BaseModel, ConfigDict, Field

from gopan_ai.models.chat import ChatReq
from gopan_ai.models.chat_entities import ChatMessage, ChatSummary


class ChatContext(BaseModel):
    """一次聊天请求的上下文，供问题改写、检索和回答复用。"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    request: ChatReq
    vector: NDArray[np.float32] | None = None
    histories: list[ChatMessage] = []
    summaries: list[ChatSummary] = []
    related_summaries: list[ChatSummary] = []
    merged_summaries: list[ChatSummary] = []
    memories: list[str] = []
    documents: list[str] = []
    rewritten_query: str | None = None

