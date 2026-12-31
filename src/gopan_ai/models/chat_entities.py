from typing import Any, Optional

from pydantic import UUID7, BaseModel, ConfigDict

from gopan_ai.models.file_entities import DocumentChunk


class ChatReq(BaseModel):
    session_id: Optional[UUID7] = None
    uid:str
    message:str
    id:Optional[UUID7] = None # message_id
class ChatResponse(BaseModel):
    type:str
    data:Any=None
class ChatSession(BaseModel):
    id: UUID7
    user_id: str
    title: str | None = None  # None 表示尚未生成会话标题
    status: int = 0  # 会话状态：0 正常，1 已归档，2 已逻辑删除
    created_at: int
    updated_at: int


class ChatMessage(BaseModel):
    id: UUID7
    user_id: str
    session_id: UUID7
    role_type: str  # user 用户，assistant 助手，system 系统，tool 工具调用结果
    content: str
    summary_id: UUID7 | None = None  # None 表示未压缩，非空值为压缩后的摘要 ID
    token_count: int = 0  # 消息正文的 Token 数，0 表示尚未统计或无内容
    model: str | None = None  # 生成消息的模型名称，非模型生成的消息填 None
    created_at: int


class ChatSummary(BaseModel):
    id: UUID7
    user_id: str
    session_id: UUID7
    content: str
    status: int = 0  # 向量写入状态：0 待写入或写入失败，1 已成功写入 Milvus
    original_tokens: int = 0  # 压缩前原始消息的 Token 总数，0 表示尚未统计或无内容
    summary_tokens: int = 0  # 压缩后摘要正文的 Token 数，0 表示尚未统计或无内容
    created_at: int
    updated_at: int
    similarity: float | None = None

class UserMemory(BaseModel):
    id: UUID7
    user_id: str
    content: str | None = None  # 记忆正文，仅 PostgreSQL 保存
    category: str # global_instruction 全局指令，instruction 场景指令，profile 用户画像， preference 偏好与习惯，fact 长期事实
    confidence: float  # 可信度，0.1～1.0，共 10 档
    importance: float  # 重要性，0.1～1.0，共 10 档
    status: int = 0  # 0 正常，1 失效，2 逻辑删除
    vector_status: int = 0  # 0 待同步，1 已同步
    created_at: int  # 创建时间，毫秒时间戳
    updated_at: int | None = None  # 更新时间，毫秒时间戳
    last_confirmed_at: int | None = None  # 最后确认时间，毫秒时间戳，None 表示暂无确认记录
    similarity: float | None = None  # Milvus 检索相似度，不持久化

class RewriteResult(BaseModel):
    need_clarification: bool
    rewritten_query: str | None
    clarification_question: str | None


class ChatContext(BaseModel):
    """一次聊天请求的上下文，供问题改写、检索和回答复用。"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    request: ChatReq
    histories: list[ChatMessage] = []
    related_summaries: list[ChatSummary] = []
    recent_summaries: list[ChatSummary] = []
    global_instructions: list[UserMemory] = []
    instructions: list[UserMemory] = []
    ordinary_memories: list[UserMemory] = []
    documents: list[DocumentChunk] = []
    rewritten_query: str | None = None
